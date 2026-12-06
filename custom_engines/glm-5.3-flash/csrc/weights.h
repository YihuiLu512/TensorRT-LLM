// Per-rank (tensor-parallel shard) device weights.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "common.h"
#include "config.h"
#include "kernels/moe.h"
#include "safetensors.h"

namespace glm {

// Rank layout (TRT-LLM Mapping semantics). tp ranks in total. Attention, dense MLP and LM head
// are tensor-parallel over all ranks, or replicated with attention data parallelism (each rank
// runs its own requests). MoE layers are moe_tp-way tensor-parallel x moe_ep-way expert-parallel
// (moe_tp * moe_ep = tp; moe_tp_rank = rank / moe_ep, moe_ep_rank = rank % moe_ep).
struct ParallelConfig {
  int tp = 1;
  int rank = 0;
  bool adp = false;  // attention data parallelism
  int moe_tp = 1, moe_ep = 1;
  int attn_tp() const { return adp ? 1 : tp; }
  int attn_rank() const { return adp ? 0 : rank; }
  int moe_tp_rank() const { return rank / moe_ep; }
  int moe_ep_rank() const { return rank % moe_ep; }
};


struct Bf16W {
  bf16* w = nullptr;  // [n, k] row-major
  int n = 0, k = 0;
};

struct Fp8W {
  fp8* w = nullptr;     // [n, k] row-major
  float* s = nullptr;   // [cdiv(n,128), cdiv(k,128)]
  int n = 0, k = 0;
};

// Storage of a linear layer's weights, as the checkpoint has them: FP8 128x128 block-scaled
// (zai-org FP8 checkpoint), NVFP4 (ModelOpt: e2m1 + e4m3 scale per 16 + fp32 global scales) or
// BF16 (layers a quantized checkpoint leaves unquantized).
enum class WFmt { kFp8, kNvfp4, kBf16 };

// NVFP4 linear [n, k]: packed e2m1 rows, scales in the CUTLASS SM100 layout (k::nvfp4_sf_off)
struct Fp4W {
  uint8_t* w = nullptr;   // [n, k/2]
  uint8_t* sf = nullptr;  // nvfp4_sf_bytes(n, k)
  float alpha = 0.f;      // input_scale * weight_scale_2: the GEMM's output scale
  float gs = 0.f;         // input_scale: global scale of the activation's quantization
  int n = 0, k = 0;
};

struct HcW {
  bf16* fn = nullptr;    // [mix(24), hc*hidden] bf16 (exact in fp32 accumulation)
  float* base = nullptr; // [24]
  float* scale = nullptr;// [3]
};

struct KdaW {
  Bf16W in_proj;  // rows: q | k | v (local heads) | beta (local heads) | f_a | g_a
  Bf16W f_b, g_b; // [Hl*D, D]
  bf16* conv = nullptr;    // [3*Hl*D, W] (q|k|v channels)
  float* a_log = nullptr;  // [Hl]
  float* dt_bias = nullptr;// [Hl*D]
  bf16* o_norm = nullptr;  // [D]
  Bf16W o_proj;            // [hidden, Hl*D]
};

struct MlaW {
  WFmt fmt = WFmt::kFp8;   // of qkv_a / q_b / o_proj (kFp8: the Fp8W, kBf16: the Bf16W)
  Fp8W qkv_a;              // [q_lora + kv_lora, hidden]
  Bf16W qkv_a16, q_b16, o_proj16;
  bf16* q_a_norm = nullptr;
  bf16* kv_a_norm = nullptr;
  Fp8W q_b;                // [Hl*nope, q_lora]
  bf16* w_kc = nullptr;    // [Hl, nope, kv_lora]
  bf16* w_vc = nullptr;    // [Hl, v, kv_lora]
  // all heads' (tensor parallelism with GLM_MLA_TS: the token-split prefill attention); w_kc /
  // w_vc then point at this rank's heads inside them
  bf16* w_kc_all = nullptr;  // [H, nope, kv_lora]
  bf16* w_vc_all = nullptr;  // [H, v, kv_lora]
  bf16* q_b16_all = nullptr;  // [H nope, q_lora] (GLM_MLA_TS_QB: q of every head for the rank's rows)
  bf16* o_proj16_all = nullptr;  // [hidden, H v] (GLM_MLA_TS_OPROJ: the rows' sum on their owner)
  bf16* w_kcT = nullptr;   // [Hl, kv_lora, nope]: w_kc transposed (decode absorb, head-batched GEMV)
  Fp8W o_proj;             // [hidden, Hl*v]
  Bf16W idx_wq;            // [idx_heads*idx_hd, q_lora]
  Bf16W idx_kgw;           // [idx_hd (k) + idx_hd (gate) + idx_heads (w), hidden]
  bf16* idx_kn_w = nullptr;
  bf16* idx_kn_b = nullptr;
  bf16* idx_ape = nullptr; // [kpool, idx_hd]
};

struct MlpW {
  WFmt fmt = WFmt::kFp8;
  Fp8W gate_up;  // [2*Il, hidden]: gate rows then up rows
  Fp8W down;     // [hidden, Il]
  // fmt kNvfp4: gate_up4 rows interleaved by 64 (kGu64: [gate f..f+63 | up f..f+63] per 128-row
  // block, as the experts' w13; the fused decode kernel's tiles); alpha4 (device): the two
  // GEMMs' output scales [gate_up4.alpha, down4.alpha]
  Fp4W gate_up4, down4;
  float* alpha4 = nullptr;
  int inter_local = 0;
};

// The rank's routed experts plus the shared expert stored as the last group (routed to every
// token with weight 1), so one grouped GEMM covers both (FP8 checkpoint). With NVFP4 or BF16
// routed experts (fmt), the groups are the routed experts only and the shared expert is a
// separate BF16 MLP (sh_*): split over the ranks with tensor parallelism (each rank's partial
// output is a row of the MoE combine, summed by the all-reduce), whole on every rank with
// attention data parallelism (added to the rank's own tokens).
struct MoeW {
  bf16* router = nullptr;  // [E, hidden]
  float* bias = nullptr;   // [E]
  WFmt fmt = WFmt::kFp8;   // routed experts
  fp8* w13 = nullptr;      // [n+1, 2*Il, hidden] (n = local.n routed experts + shared)
  float* s13 = nullptr;    // [n+1, 2*Il/128, hidden/128]
  fp8* w2 = nullptr;       // [n+1, hidden, Il]
  float* s2 = nullptr;     // [n+1, hidden/128, Il/128]
  // fmt kNvfp4: [n] groups
  uint8_t* w13_4 = nullptr;  // [n, 2*Il, hidden/2], gate / up rows interleaved by 64 (kGu64)
  uint8_t* sf13 = nullptr;   // [n] x nvfp4_sf_bytes(2*Il, hidden)
  float* alpha13 = nullptr;  // [n] device: input_scale * weight_scale_2 per expert
  uint8_t* w2_4 = nullptr;   // [n, hidden, Il/2]
  uint8_t* sf2 = nullptr;    // [n] x nvfp4_sf_bytes(hidden, Il)
  float* alpha2 = nullptr;   // [n] device
  float gs13 = 0.f, gs2 = 0.f;  // activation global scales (input_scale, shared by the experts)
  // fmt kBf16: [n] groups
  bf16* w13_16 = nullptr;  // [n, 2*Il, hidden], gate / up rows interleaved by 64 (kGu64)
  bf16* w2_16 = nullptr;   // [n, hidden, Il]
  // separate shared expert (fmt != kFp8)
  Bf16W sh_gate_up;        // [2*Ils, hidden], gate / up rows interleaved by 64 (kGu64)
  Bf16W sh_down;           // [hidden, Ils]
  int sh_inter = 0;        // Ils
  int inter_local = 0;
  int num_experts = 0;     // routed experts E (router width)
  k::MoeGroupMap local;    // experts held by this rank (groups: local routed experts + shared)
};

struct LayerW {
  AttnType attn = AttnType::kKDA;
  bool moe = false;
  HcW hc_attn, hc_ffn;
  bf16* in_norm = nullptr;
  bf16* post_norm = nullptr;
  KdaW kda;
  MlaW mla;
  MlpW mlp;
  MoeW moe_w;
};

struct MtpW {
  bool present = false;
  bf16* enorm = nullptr;
  bf16* hnorm = nullptr;
  Bf16W eh_proj;           // [hidden, 2*hidden] (replicated)
  bf16* in_norm = nullptr;
  bf16* post_norm = nullptr;
  MlaW mla;
  MoeW moe;
  bf16* head_norm = nullptr;
};

struct ModelW {
  bf16* embed = nullptr;   // [V, hidden] (replicated)
  bf16* final_norm = nullptr;
  Bf16W lm_head;           // [V/attn_tp, hidden] vocab shard (replicated with attention DP)
  std::vector<LayerW> layers;
  MtpW mtp;
};


// Owns device allocations and fills ModelW for one rank.
class WeightLoader {
 public:
  // Device allocations are appended to `allocs` (owned and freed by the caller).
  WeightLoader(const Checkpoint& ck, const ModelConfig& cfg, ParallelConfig pc, int device,
               bool load_mtp, std::vector<void*>& allocs);
  ~WeightLoader();
  ModelW load();
  size_t bytes_allocated() const { return bytes_; }
  // the MTP layer's routed experts tensor-parallel over all ranks (moe_tp = tp) whatever the main layers' layout
  // (ModelRunner::mtp_moe_tp_)
  bool mtp_moe_tp = false;

 private:
  template <typename T>
  T* alloc(size_t n);
  // Copy rows [r0, r1) and cols [c0, c1) of a checkpoint tensor (viewed as 2-D
  // [dim0, row_elems]) into dst (device) as a dense block, converting dtype if
  // dst_dtype differs (bf16 -> f32 only).
  void upload(const std::string& name, void* dst, DType dst_dtype, int64_t r0 = 0,
              int64_t r1 = -1, int64_t c0 = 0, int64_t c1 = -1);
  bf16* load_bf16(const std::string& name);
  float* load_f32(const std::string& name);
  void load_fp8_rows(const std::string& prefix, fp8* w, float* s, int64_t r0, int64_t r1,
                     int64_t c0 = 0, int64_t c1 = -1);
  // NVFP4 rows [r0, r1) x columns [c0, c1) (elements) of prefix.weight into w ([r1-r0, (c1-c0)/2]
  // bytes) and its scales into sf, the CUTLASS layout of an operand with k = c1 - c0 columns,
  // starting at operand row dst_row (a multiple of 128). Returns {weight_scale_2, input_scale}.
  std::pair<float, float> load_fp4_rows(const std::string& prefix, uint8_t* w, uint8_t* sf,
                                        int dst_row, int64_t r0, int64_t r1, int64_t c0 = 0,
                                        int64_t c1 = -1);
  // NVFP4 rows [r0, r1) (all columns) of prefix.weight as the gate (il 0) or up (il 64) half of an
  // expert's w13 with gate / up rows interleaved by 64 (k::kGu64): source row i at operand row
  // (i / 64) * 128 + il + i % 64; scales into the host image sf_host of the [2 (r1 - r0), K]
  // operand's CUTLASS layout. Returns {weight_scale_2, input_scale}.
  std::pair<float, float> load_fp4_il(const std::string& prefix, uint8_t* w, uint8_t* sf_host,
                                      int il, int64_t r0, int64_t r1);
  // BF16 rows [r0, r1) of a gate (il 0) or up (il 64) projection into w13 with gate / up rows
  // interleaved by 64 (as load_fp4_il): source row i at row (i / 64) * 128 + il + i % 64 of w
  void upload_il(const std::string& name, bf16* w, int il, int64_t r0, int64_t r1);
  float load_scalar(const std::string& name);
  WFmt fmt_of(const std::string& prefix) const;
  Fp8W load_fp8(const std::string& prefix, int64_t r0 = 0, int64_t r1 = -1, int64_t c0 = 0,
                int64_t c1 = -1);
  HcW load_hc(const std::string& prefix);
  KdaW load_kda(const std::string& prefix);
  MlaW load_mla(const std::string& prefix);
  MlpW load_mlp(const std::string& prefix, int inter);
  MoeW load_moe(const std::string& prefix);
  void load_moe_fp4(const std::string& prefix, MoeW& m, int Il);
  void load_moe_bf16(const std::string& prefix, MoeW& m, int Il);
  void flush();

  const Checkpoint& ck_;
  const ModelConfig& cfg_;
  ParallelConfig pc_;
  int device_;
  bool load_mtp_;
  std::vector<void*>& allocs_;
  cudaStream_t stream_;
  static constexpr size_t kStageBytes = 64ull << 20;
  void* stage_[2] = {nullptr, nullptr};
  cudaEvent_t stage_ev_[2];
  int stage_idx_ = 0;
  size_t bytes_ = 0;
};

}  // namespace glm
