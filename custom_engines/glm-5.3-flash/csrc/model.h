// Per-rank model execution: workspace, caches and the forward pass of one engine step.
#pragma once

#include <nccl.h>

#include <map>
#include <tuple>
#include <memory>
#include <vector>

#include "config.h"
#include "gemm.h"
#include "kernels/allreduce.h"
#include "kernels/dp_comm.h"
#include "kernels/dp_xchg.h"
#include "kernels/gemv_pre.h"
#include "kernels/host_io.h"
#include "kernels/sp_comm.h"
#include "kernels/mla_ts.h"
#include "kernels/kda.h"
#include "kernels/kda_shard.h"
#include "kernels/mla.h"
#include "kernels/moe.h"
#include "kernels/nvfp4.h"
#include "kernels/sampling.h"
#include "weights.h"

namespace glm {

struct RunnerConfig {
  int max_num_tokens = 8192;   // tokens per step
  int max_batch = 256;         // sequences per step (= state slots)
  int max_seq_len = 32768;
  int num_pages = 0;           // latent/indexer cache pages (filled by plan_memory)
  int max_blocks_per_seq = 0;
  int num_snapshots = 0;       // KDA state snapshot slots (prefix reuse)
  int dp = 1;                  // attention-DP ranks exchanging MoE tokens (1: tensor parallel)
};

struct BlockTableUpdate {
  int slot = 0;
  int start = 0;            // first block index written
  std::vector<int> pages;   // page ids for blocks [start, start + pages.size())
};

// Save of the KDA state of prefill sequence `seq` after its first `offset` tokens of this step
// (offset a multiple of the 64-token KDA chunk, or all of its tokens) into snapshot slot `snap`.
struct SnapSave {
  int seq = 0, offset = 0, snap = 0;
};

// Host-side description of one engine step (identical on all ranks of a DP group).
struct StepInput {
  std::vector<int> token_ids;      // [T]
  std::vector<int> positions;      // [T]
  std::vector<int> token_slot;     // [T] state slot (and block-table row) of each token
  std::vector<int> cu_seqlens;     // [B + 1]
  std::vector<int> slots;          // [B]
  std::vector<int> kda_slots;      // [B] KDA state slot
  std::vector<int> kda_replay;     // [B] decode: accepted drafts of the previous step to re-apply
  std::vector<int> has_state;      // [B]
  // The first num_decode sequences are decode steps of decode_tokens tokens each (with MTP:
  // the last accepted token and the drafts); they use the fused KDA decode kernel.
  int num_decode = 0;
  int decode_tokens = 1;
  // MTP inputs per token (position p pairs the target hidden state at p with the token at
  // p + 1): mtp_ids[t] if mtp_src[t] < 0, else the token sampled in this step at row mtp_src[t].
  std::vector<int> mtp_ids;        // [T]
  std::vector<int> mtp_src;        // [T]
  // MTP: sequences with sampled rows, in row order: first sample row and number of rows
  // (1 + drafts fed). Drafts for the next step are produced for each of them.
  std::vector<int> spec_row0;      // [Bs]
  std::vector<int> spec_nrows;     // [Bs]
  std::vector<BlockTableUpdate> bt_updates;  // changes to the persistent slot block tables
  // prefix reuse: snapshot -> state slot loads before the step, saves during it
  std::vector<std::pair<int, int>> kda_restore;  // (snapshot slot, state slot)
  std::vector<SnapSave> kda_save;
  // prefix cache host tier: copies before the step (GPU -> host first): (GPU page, host page)
  // and (GPU snapshot slot, host snapshot slot)
  std::vector<std::pair<int, int>> page_out, page_in, snap_out, snap_in;
  // attention DP: tokens / MTP draft sequences / sampled rows of every DP rank in this step (MoE
  // exchange, vocabulary-parallel LM head), and every rank's sample parameters (rank-major)
  std::vector<int> dp_tokens, dp_spec, dp_samples;
  std::vector<k::SampleParams> dp_sample_params;
  // attention DP, KDA prefill split (identical on all ranks): every rank's prefill rows (first row
  // dp_pf_row0[r] = its decode rows, dp_pf_tokens[r] rows), its prefill sequences in rank order
  // (owner rank, tokens, KDA state slot, has_state) and their snapshot saves (seq = index into
  // these sequences)
  std::vector<int> dp_pf_row0, dp_pf_tokens;
  std::vector<int> dp_pf_rank, dp_pf_len, dp_pf_slot, dp_pf_has;
  std::vector<SnapSave> dp_pf_saves;
  // attention DP, indexer split: position of each of those prefill sequences' first token
  std::vector<int> dp_pf_pos0;
  // attention DP, sequence-parallel prefill: every rank's prefill token ids in rank order (the
  // other ranks embed their shards of a one-owner step's prefill rows)
  std::vector<int> dp_pf_ids;
  std::vector<int> sample_idx;     // [S] token index whose logits are sampled
  std::vector<k::SampleParams> sample_params;  // [S]
  // min_tokens: (sample row, token id) pairs whose logits are -inf in this step (min_tokens.h);
  // attention DP: every rank's, rows numbered across the ranks' sampled rows in rank order (the
  // vocabulary-parallel head). Steps with any run eagerly (Engine::pad_for_graph).
  std::vector<int> bans, dp_bans;
  int max_kv_len = 0;              // longest visible length in the step
  bool greedy_only = false;        // every sampled row is greedy without logprobs
  // every sampled row is greedy or plain temperature sampling (no top-p / top-k / min-p), without
  // logprobs: sampled by the vocab-parallel Gumbel-max argmax (no logits all-gather)
  bool vocab_sample = false;
  bool use_graph = false;          // decode-only step padded to a captured batch size
};

struct StepOutput {
  std::vector<int> tokens;                 // [S]
  std::vector<int> drafts;                 // [Bs * N] MTP drafts for the next step
  std::vector<int> accepted;               // [Bs] drafts accepted in this step
  std::vector<float> logprobs;             // [S * (1 + kMaxLogprobs)]
  std::vector<int> logprob_ids;            // [S * kMaxLogprobs]
};

// Overlapped decode steps (GLM_OVERLAP): the next step of the in-flight CUDA-graph decode step's batch, derived on
// the device from that step's outputs (k::step_advance): its first nseq sequences (the real ones; graph padding
// after them) and the block-table entries the host allocated for it. nseq = 0: no next step (drain).
struct StepNext {
  int nseq = 0;
  std::vector<int3> bt;  // (slot, block, page)
};

class ModelRunner {
 public:
  // mtp_drafts > 0: load the next-token-prediction layer and draft that many tokens per step
  // (speculative decoding).
  ModelRunner(const ModelConfig& cfg, const ParallelConfig& pc, int device, ncclComm_t comm,
              int mtp_drafts = 0);
  ~ModelRunner();
  void load_weights(const Checkpoint& ck);
  // Bytes needed per cache page and per state slot (all layers, this rank).
  size_t page_bytes() const;
  size_t slot_bytes() const;
  size_t snapshot_bytes() const;  // one KDA state snapshot (all layers)
  size_t workspace_bytes(const RunnerConfig& rc) const;
  // Allocate the workspace and caches.
  void allocate(const RunnerConfig& rc);
  // Prefix cache host tier: pinned host memory for this many cache pages and KDA snapshots.
  void alloc_host(int num_pages, int num_snaps);
  // Run one step; on rank 0 the sampled tokens are copied into `out` (if non-null). launch_only (a CUDA-graph decode
  // step that overlap_ok accepts): launch it and return; it stays in flight until forward_next.
  void forward(const StepInput& in, StepOutput* out, bool launch_only = false);
  // Overlapped decode steps: the in-flight step's outputs into `out` (out_rank); with nx.nseq > 0 the next step of
  // its batch is derived from them on the device and launched first (then in flight), else none is (drained).
  void forward_next(const StepNext& nx, StepOutput* out);
  // whether a step can run overlapped: a CUDA-graph decode step whose outputs every rank holds (greedy / vocab-
  // parallel heads, or MTP), published by the output kernel, without logprobs
  bool overlap_ok(const StepInput& in) const;
  int device() const { return device_; }
  // Custom all-reduce: allocate this rank's receive buffers, then install all ranks' pointers.
  void alloc_custom_allreduce(size_t max_elems, int max_blocks, bf16** buf, uint32_t** flags,
                              unsigned long long** keys);
  void set_ar_peers(const k::ArPeers& peers) {
    ar_peers_ = peers;
    ar_enabled_ = true;
  }
  // Attention DP: allocate this rank's MoE exchange receive buffers, then install all ranks'.
  std::pair<uint8_t*, bf16*> alloc_dp_exchange();
  // Attention DP, KDA prefill split: this rank's KDA state / conv-state pools (layer 0), then
  // every rank's for the head-slice transfers
  std::pair<float*, bf16*> kda_pools() const { return {kda_state_[0], kda_conv_[0]}; }
  void set_kda_peers(const k::KdaPoolPeers& peers) { kda_peers_ = peers; }
  void set_dp_peers(const k::DpPeers& peers) { dp_peers_ = peers; }
  // Attention DP, decode: this rank's receive rows of the sharded KDA in_proj (null: off), then
  // every rank's (kda_shard.h)
  bf16* kpx_buf() const { return kpx_recv_; }
  void set_kpx_peers(const k::KpxPeers& peers) { kpx_peers_ = peers; }
  // Attention DP, large-step exchanges over peer memory: this rank's arrival counters and buffers
  // into xp (rank r), then every rank's
  void xchg_bufs(k::XPeers& xp, int r);
  void set_x_peers(const k::XPeers& peers) {
    x_peers_ = peers;
    x_on_ = true;
  }
  // Tensor parallelism: this rank's sequence-parallel boundary buffers (b.out, b.x) and arrival
  // flags for the peer-memory reduce-scatter / all-gather, then every rank's
  std::tuple<bf16*, bf16*, uint32_t*> alloc_sp_p2p();
  // ... and the FP8 1x128 layer-input buffers (b.xq / b.xs) the fused boundary all-gathers
  std::pair<fp8*, float*> sp_q_bufs() const;
  void set_sp_peers(const k::SpPeers& peers) {
    sp_peers_ = peers;
    sp_p2p_ = true;
  }
  // Tensor parallelism, token-split MLA prefill attention: this rank's arrival counters, then
  // every rank's (with the sequence-parallel boundary buffers)
  uint32_t* alloc_ts_flags();
  void set_ts_peers(const k::TsPeers& peers) {
    ts_peers_ = peers;
    ts_p2p_ = true;
  }
  // the largest MoE exchange row of the weight formats present (attention DP)
  size_t dp_row_bytes_max() const;
  // ... and the attention-DP Lamport gather's rows (the MoE rows or the sharded KDA in_proj's input rows)
  size_t dp_lamport_row_bytes() const;
  // Reserved state slot / cache page used to pad CUDA-graph batches.
  int dummy_slot() const { return rc_.max_batch; }
  // This rank produces its group's step outputs (rank 0, or every rank with attention DP).
  bool out_rank() const { return pc_.adp || pc_.rank == 0; }
  size_t weight_bytes() const { return weight_bytes_; }

 private:
  struct Buffers;
  void upload_metadata(const StepInput& in);
  void host_copies(const StepInput& in);  // the step's host tier copies (before its kernels)
  void layer_kda(int li, const LayerW& L, int T, int B, int nd, int dt);
  // attention DP: the prefill tokens of every rank's prefill sequences through this KDA layer, this
  // rank computing heads [16 rank, 16 rank + 16) of all of them (ks_on_ steps); each owner gets its
  // rows' o_proj sums into b.out
  void kda_split(int li, const LayerW& L, int td);
  // attention DP, decode steps (kshard_): this rank's rows' in_proj (b.proj) from every rank's head
  // slice of KDA layer ki: the layer input rows all-gathered, this rank's slice for all of them,
  // each owner's columns pushed to it
  void kda_shard_in(int ki);
  // attention DP: the parts of one rank's (the owner's) prefill rows that the other ranks score
  // and select for it (is_on_ steps): its staged pool keys broadcast, each part's indexer queries
  // and head weights to the part's rank (select false), the parts' selections back to the owner
  // (select true)
  // ms: also the MLA split's inputs (send: latent rows, q_resid rows) / no selections returned
  void idx_split(int mi, int kgw_ld, int stride, bool select, bool ms);
  int is_part(int r) const;  // the split part of rank r (the owner: 0)
  // MLA split: q_b, absorb, FlashMLA, v_up and o_proj of n rows (BF16 weights, 64 local heads)
  void mla_tail(const MlaW& W, int n, const bf16* qr, const int* sel, const k::MlaTokMeta& m,
                const bf16* cache, int64_t crows, bf16* out);
  // tok_slot / positions: per-token metadata (null: the step's)
  void layer_mla(int li, int mla_idx, const MlaW& W, int T, bool need_sel,
                 const int* tok_slot = nullptr, const int* positions = nullptr,
                 bool share = false);
  // attention DP, sequence-parallel prefill (spa_on_ steps): a decoder MLA layer over this rank's
  // decode rows and its shard of the owner's prefill rows (BF16 MLA weights)
  void layer_mla_spa(int mla_idx, const MlaW& W, bool need_sel);
  void ms_prebroadcast();
  void ms_push(int mla_idx);
  // All GPU work of a step after the metadata upload; depends only on these host scalars,
  // so it can be captured into a CUDA graph.
  // head: 0 greedy, 1 vocab-parallel sampling (greedy / Gumbel-max rows), 2 full sampler
  void forward_impl(int T, int B, int S, bool need_sel, int nd, int dt, int Bs, int head);
  // One pass of the MTP layer over T tokens: input token ids[t] (or the sampled token at row
  // src[t] when src[t] >= 0), position, state slot and hidden state per token; writes the
  // normalized MTP hidden state of S draft rows (rows: token indices, null = all) to g and their
  // greedy draft keys (max all-reduced over ranks) to keys.
  struct MtpPass {
    int T = 0;
    const int* ids = nullptr;
    const int* src = nullptr;
    const int* positions = nullptr;
    const int* token_slot = nullptr;
    const bf16* hidden = nullptr;
    int S = 0;
    const int* rows = nullptr;
    bf16* g = nullptr;
    unsigned long long* keys = nullptr;
    const k::DpCounts* head_cnt = nullptr;  // attention DP: every rank's draft rows (S)
    bool share = false;  // the MLA attends the draft loop's shared selection (mtp_sel / vis)
    bool eh_ready = false;  // b.eh_in already holds the pass's input rows (mtp_accept / mtp_next)
    // the input rows built by the input projection itself (k::GemvEhArgs; set only where mtp_eh_cp(T))
    const k::GemvEhArgs* ehf = nullptr;
    // the head's tokens (argmax_key_token of the keys) also to tok_out[s * tok_ld] (the drafts)
    int* tok_out = nullptr;
    int tok_ld = 1;
    bool pf_next = false;  // the head requests the drafts' embedding rows into L2 (a chained pass with built rows next)
    // (pass 1) mtp_accept's bookkeeping by the attention's consumer (k::MtpPickArgs); book_sel: with the chained
    // passes' shared selection
    bool book = false, book_sel = false;
    // >= 0 (pass 1): the MoE and the draft head run at each of the pick sampled sequences' last
    // accepted row only (k::mtp_pick); the keys / g rows are then per sequence. pick_cnt (attention
    // DP): every rank's drafting sequences, the MoE exchange's and the head's row counts
    int pick = -1;
    const k::DpCounts* pick_cnt = nullptr;
  };
  // (returns whether the attention's consumer did the bookkeeping p.book asked for)
  bool mtp_pass(const MtpPass& p, bool need_sel, const k::DpCounts& dpc);
  // All MTP work of a step: pass over the step's tokens, acceptance, chained draft passes.
  void mtp_forward(int T, int S, int Bs, bool need_sel);
  void layer_mlp(const MlpW& W, int T);
  bool dense_fused(const MlpW& W, int T) const;  // (layer_mlp on the fused NVFP4 kernel)
  void layer_moe(const MoeW& W, int T);  // expert outputs in b.y (combined below)
  // b.topk_ids / b.topk_w of the step's tokens; tok_slot (attention DP): tokens on the dummy slot
  // get no expert
  void moe_route(const MoeW& W, int T, const int* tok_slot = nullptr);
  // route: b.router_logits hold the step's router logits; the routing (b.topk_ids / b.topk_w)
  // is computed by the dispatch (decode) or right before the experts
  void moe_experts(const MoeW& W, int T, const fp8* xq, const float* xs, const int* ids, int t0,
                   int T_real = -1, bool route = false);
  // NVFP4 / BF16 routed experts (W.fmt) of T tokens: xq / xs their rows (NVFP4: packed values and
  // row-major scales; BF16: bf16 rows, xs null), ids [T, K1]; expert outputs in b.y, pair rows in
  // b.pair_pos. shared_mode (MoeGroupMap): 1 = the shared-slot pairs point at rows
  // T * top_k + t of b.y (moe_shared's output), 2 = the shared expert is computed elsewhere.
  // ra: decode, the routing of the tokens (router logits) done by the dispatch kernel
  // x_rows: allocated rows of xq / xs. sh_y: the shared expert of the sh_T tokens of b.x into
  // sh_y [sh_T, H] in the same launch where the fused decode kernel runs; returns whether it did
  // (else the caller runs moe_shared)
  // route_k: ra's routing inside the fused tall kernel (no dispatch kernel)
  bool moe_experts_q(const MoeW& W, int T, const void* xq, const void* xs, int x_rows,
                     const int* ids, int t0, int shared_mode, const k::MoeRouteArgs* ra = nullptr,
                     int sh_T = 0, bf16* sh_y = nullptr, bool route_k = false);
  // the separate BF16 shared expert of the step's T tokens (b.x) into out [T, H]: this rank's
  // share of its intermediate features with tensor parallelism (a partial sum), whole with
  // attention DP
  void moe_shared(const MoeW& W, int T, bf16* out);
  // the shared expert of T >= moe_sh_fork_min_t() tokens on the side stream (forked from stream_ now,
  // joined by moe_shared_join): it reads b.x only and writes its own rows; false: not forked
  bool moe_shared_fork(const MoeW& W, int T, bf16* out);
  void moe_shared_join();
  // attention DP: b.out = MoE output; tok_slot: the tokens' state slots (padding tokens skipped)
  void moe_dp(const MoeW& W, int T, const k::DpCounts& c, const int* tok_slot);
  void moe_dp_q(const MoeW& W, int T, const k::DpCounts& c, const int* tok_slot);
  // b.out = all-reduce of the MoE combine (fused into the all-reduce when possible)
  void moe_combine_allreduce(int T);
  void allreduce(bf16* x, size_t n);
  // FP8 block-scaled dense GEMM D[M, W.n] = A[M, W.k] x W^T, picking the small-M kernel or
  // CUTLASS by M.
  void fp8_dense(const fp8* A, const float* sa, const Fp8W& W, bf16* D, int ldd, int M);
  // the decode-sized per-head MLA absorb: the head-batched gemv_pre; false: the caller runs
  // cuBLASLt's batched GEMM
  bool head_gemv(const bf16* A, int lda, int sA, const bf16* W, int ldw, long long sW, bf16* D,
                 int ldd, int sD, int M, int N, int K, int batch, bool late = true, int ctas_call = 0,
                 int carveout = -1);
  // BF16 dense GEMM D[M, N] = A[M, K] x W[N, K]^T: the small-M kernel for few rows (PDL-chained),
  // cuBLASLt otherwise.
  // (pre_ctas > 0: the CTA budget of the weights-in-shared-memory GEMV for this call; stream_ctas >
  // 0: the streamed GEMV's CTA limit for this call, beyond its one-wave default)
  // (lean: gemv_pre_lean where it fits, M <= 8 and K = 2048)
  void bf16_dense(const bf16* A, int lda, const bf16* W, int ldw, void* D, int ldd, bool d_f32,
                  int M, int N, int K, bool pipe_ok = true, int pre_ctas = 0, int stream_ctas = 0,
                  bool lean = false, bool ep = false);
  template <typename T>
  T* dalloc(size_t n);

  ModelConfig cfg_;
  ParallelConfig pc_;
  bool x4_ready_ = false;  // b.x4 / b.x4s already hold b.x's NVFP4 (written by the mHC boundary)
  // RF (GLM_ROUTER_RF): the tensor-core router's x copies (two sets by layer parity, each kRouterRfGroups x
  // [kRouterRfT][hidden] bf16, the sentinel where no rows are pending); rf_next_: the set the next attention-side
  // boundary may write (requested by the layer loop where rf_layer_ok); rf_set_: the set it did write (rf_ready_: the
  // router of this MoE layer reads it, moe_router_mma_ks_rf)
  bf16* rf_x_ = nullptr;
  bf16* rf_next_ = nullptr;
  bf16* rf_set_ = nullptr;
  bool rf_ready_ = false;
  unsigned long long* rf_chk_ks_ = nullptr;  // (GLM_ROUTER_RF_CHECK: the reference router's words, counters)
  unsigned* rf_chk_ctr_ = nullptr;
  long long rf_chk_fwd_ = 0;
  void rf_check_report();
  bool rf_layer_ok(const MoeW& W, int T) const;
  int device_;
  bool mtp_ = false;
  int mtp_n_ = 0;          // drafts per step

  ncclComm_t comm_;
  // attention DP, sequence-parallel prefill (GLM_ADP_MS_PREBCAST): the owner's cached context pages of
  // its prefill sequences (pool keys + latent rows of every MLA layer, the pages before this step's new
  // rows) stored into the other ranks' staging buffers by a push kernel on ms_stream_ (the first
  // layers' at the step's start, layer m + ahead's when the owner reaches MLA layer m: ev_ms_lay_),
  // each layer's push followed by a flag (ms_flags_[layer] = ms_epoch_) in every receiver's memory;
  // each MLA layer then broadcasts only its pages with new rows, the receivers wait for their flag (a
  // one-CTA kernel), the owner for its event
  cudaStream_t ms_stream_ = nullptr;
  cudaEvent_t ev_ms_up_ = nullptr, ev_ms_lay_ = nullptr;
  std::vector<cudaEvent_t> ev_ms_;
  uint32_t* ms_flags_ = nullptr;
  uint32_t ms_epoch_ = 0;
  // receivers' copies kept across a sequence's chunks: steps counted on every rank; the owner's last
  // push (step, sequence slot, its end position, pages); this step's single prefill sequence
  long long ms_step_ = 0;
  struct MsSeq {
    long long step = -2;
    int slot = -1, pos0 = -1, end = -1, p0 = -1, np = -1;
  } ms_last_, ms_cand_;
  bool ms_skip_pre_ = false;
  cudaStream_t stream_;
  std::unique_ptr<Gemm> gemm_;
  // MLA decode passes (GLM_MLA_FORK): the indexer branch on a side stream with its own cuBLASLt
  // workspace, forked and joined with events (captured into the step graphs)
  cudaStream_t side_stream_ = nullptr;
  std::unique_ptr<Gemm> gemm2_;
  cudaEvent_t ev_fork_ = nullptr, ev_q_ = nullptr, ev_sel_ = nullptr, ev_qi_ = nullptr;
  cudaEvent_t ev_score_ = nullptr;  // (MLA fork: the indexer's scoring done, before its top-k)
  // L2 prefetches of upcoming weights (GLM_L2PF_*): a third stream, forked before latency-bound
  // kernels and joined after the layer loop
  cudaStream_t pf_stream_ = nullptr;
  cudaEvent_t ev_pf_ = nullptr, ev_pf_join_ = nullptr;
  // (prefill-sized MoE layers: the shared expert on the side stream, moe_shared_fork)
  cudaEvent_t ev_sh_fork_ = nullptr, ev_sh_join_ = nullptr;
  // attention-DP large steps: the KDA split's state slices on side_stream_
  cudaEvent_t ev_side_[4] = {};
  bool pf_ok_ = false, pf_forked_ = false;  // (the decoder layer loop of a prefetching step)
  // bulk L2 prefetch of [p, p + bytes) on pf_stream_ from the current point of stream_ (while pf_ok_)
  void l2pf_async(const void* p, size_t bytes);
  // decode MoE layers: the fused kernel records its local experts per layer (moe_hist_cur_: this
  // layer's history row while set), and the next step prefetches them into L2 on pf_stream_
  // during the boundary before the layer (GLM_MOE_PF*)
  int* moe_hist_cur_ = nullptr;
  void moe_pf_async(const MoeW& W, const int* hist);
  ModelW w_;
  RunnerConfig rc_;
  std::vector<void*> allocs_;
  size_t weight_bytes_ = 0;
  std::unique_ptr<Buffers> b_;
  std::unique_ptr<k::MoeGroupedGemm> moe_g1_, moe_g2_;
  std::unique_ptr<k::Nvfp4GroupedGemm> fp4_g1_, fp4_g2_;  // NVFP4 routed experts
  std::unique_ptr<k::Bf16GroupedGemm> bf_g1_, bf_g2_;     // BF16 routed experts
  // expert parallelism: the MTP layer's experts tensor-parallel (load_weights), with grouped GEMMs of their shapes
  bool mtp_moe_tp_ = false;
  std::unique_ptr<k::Nvfp4GroupedGemm> fp4_g1m_, fp4_g2m_;
  std::unique_ptr<k::Bf16GroupedGemm> bf_g1m_, bf_g2m_;
  // weight formats present (set by load_weights): MoE layers' routed experts, dense MLPs
  bool moe_fp8_ = false, moe_fp4_ = false, moe_bf16_ = false, mlp_fp4_ = false;

  // caches. KDA state slots: [0, max_batch) requests, max_batch the dummy (graph padding), then
  // the prefix-reuse snapshots; all layers in one allocation (layer strides below)
  // attention DP, KDA prefill split: per KDA layer this rank's head slice of in_proj ([q | k | v
  // of its heads | beta of its heads | f_a | g_a] x hidden, the tensor-parallel layout) and of the
  // conv weights; every rank's pools; whether this step splits
  std::vector<bf16*> ks_in_proj_, ks_conv_w_;
  int ks_heads_ = 0, ks_h0_ = 0, ks_nin_ = 0;
  k::KdaPoolPeers kda_peers_{};
  bool ks_on_ = false;
  // attention DP, decode: the sharded KDA in_proj's receive rows, call state, every rank's receive
  // rows, whether this step shards (CUDA-graph decode steps: every rank the same rows)
  bf16* kpx_recv_ = nullptr;
  uint32_t* kpx_state_ = nullptr;
  k::KpxPeers kpx_peers_{};
  bool kshard_ = false;
  bool moe_late_last_ = false;  // the last MoE launch was a late-triggering kernel (MoeFp4Args)
  // token-major MoE outputs (moe_fp4's y_tm): requested for the next MoE launch by the step's layer loop (its consumer
  // is a fused boundary that can read them, k::mhc_moe_tm_ok), and written by the last one (mhc_fused's moe_tm)
  bool moe_tm_req_ = false, moe_tm_out_ = false;
  bool is_on_ = false;  // attention DP: this step splits the owner's indexer selection (idx_split)
  bool ms_on_ = false;  // ... and the MLA attention of those rows (BF16 MLA layers)
  // attention DP, sequence-parallel prefill (spa_on_ steps: one rank, the owner b.is_owner, holds
  // all of the step's prefill rows; the others decode or run an idle rank's dummy token): the
  // owner's prefill rows are sharded by token over the ranks (rank r: shard is_part(r), the MLA
  // split's part), each rank running the decoder layers on its sp_td_[r] own rows (the owner: its
  // decode rows; the others: all of their step's rows) followed by its sp_n_[r] shard rows (prefill
  // rows sp_lo_[r] ...); the residual streams of a shard live on its rank, so the mHC boundaries,
  // the shared expert and the routing run on a quarter of the rows each and the exchanges are
  // balanced
  bool spa_on_ = false;
  int sp_td_[k::kXMax] = {}, sp_n_[k::kXMax] = {}, sp_lo_[k::kXMax] = {};
  int sp_T_ = 0;          // this rank's rows in the decoder layers
  int sp_ko_ = 0;         // the owner's first prefill row among every rank's (kda_split)
  k::DpCounts dp_spa_{};  // every rank's rows in the decoder layers (MoE exchange)
  std::vector<float*> kda_state_;   // per KDA layer: [slots, Hl, D, D]
  std::vector<bf16*> kda_conv_;     // per KDA layer: [slots, 3*Hl*D, W-1]
  size_t kda_state_ls_ = 0, kda_conv_ls_ = 0;
  int snap_base_ = 0;               // state slot of snapshot 0
  // MTP: replay records of the unverified drafts (rollback = not re-applying rejected ones)
  std::vector<float*> kda_rec_;     // per KDA layer: [slots, N, Hl, kKdaRec]
  std::vector<bf16*> kda_crec_;     // per KDA layer: [slots, N, 3*Hl*D]
  // (LP, layer_kda) the TP in_proj's Lamport copies of the projections at one sequence: [2][4][N_in_] bf16, copy ki % 2
  // for KDA layer ki, the sentinel 0xFFFF wherever no in_proj has written since the words' last reader reset them
  bf16* kda_lp_ = nullptr;
  std::vector<bf16*> mla_latent_;   // per MLA layer (+ the MTP layer last): [pages*64, 512]
  std::vector<bf16*> mla_pool_;     // per MLA layer (+ the MTP layer last): [pages*16, 128] pool keys
  std::vector<bf16*> mla_kg_ring_;  // per MLA layer: [slots, kKgRing, 256] latest [k | gate]
  std::vector<int> kda_index_, mla_index_;  // layer -> per-type index
  // prefix cache host tier (mapped pinned memory): pages [page][MLA layer][latent rows | pool
  // keys], snapshots [snapshot][KDA layer][state | conv state]
  uint8_t* host_pages_ = nullptr;
  uint8_t* host_snaps_ = nullptr;
  uint8_t* host_pages_dev_ = nullptr;  // (device view of host_pages_)
  bf16** cache_ptrs_ = nullptr;        // [2 * MLA layers]: latent arrays, then pool-key arrays
  int2* xfer_ = nullptr;               // page pairs of a step: [2 * kXferCap] (out, in)
  int2* h_xfer_ = nullptr;
  std::map<std::tuple<int, bool, int>, cudaGraphExec_t> graphs_;  // (T, need_sel, head)
  // derived sizes
  int Hl_kda_ = 0, Hl_mla_ = 0, N_in_ = 0;
  int sm_count_ = 0;
  int attn_ws_ctas_ = 0;  // split-KV partial buffers of the per-token sparse attention (CTAs)
  int dec_seqs_ = 0;      // the step's sequences when it is decode-only with 4 tokens each, else 0
  k::ArPeers ar_peers_{};
  k::DpPeers dp_peers_{};
  k::XPeers x_peers_{};                // attention-DP large-step exchanges (dp_xchg.h)
  bool x_on_ = false;
  uint32_t x_ag_ep_ = 0, x_rs_ep_ = 0;  // their epochs (the same calls on every rank)
  uint32_t x_relay_ep_[k::kXMax] = {};   // relays of each source's all-gather segments
  uint32_t* dp_state_ = nullptr;      // [gather | reduce-scatter] state, k::kDpStateWords each
  k::SpPeers sp_peers_{};             // sequence-parallel boundaries over peer memory
  bool sp_p2p_ = false;
  k::TsPeers ts_peers_{};             // token-split MLA prefill attention exchanges
  bool ts_p2p_ = false;
  uint32_t* ts_state_ = nullptr;
  bool ts_on_ = false;                // this step's MLA layers split the attention by tokens
  bool ts_step_ = false;              // ... and its MTP layer's pass over the step's tokens
  bool ts_summed_ = false;            // the last MLA layer left this rank's rows summed in b.out
  uint32_t* sp_state_ = nullptr;      // [rs epoch, ag epoch, block counters]
  k::DpCounts dp_tok_{}, dp_spec_{};  // tokens / MTP draft sequences of every DP rank (step)
  k::DpCounts dp_samp_{};             // sampled rows of every DP rank (step)
  // min_tokens (StepInput::bans / dp_bans): this step's (row, token id) pairs on the device and
  // their counts. Allocated for kBanIdsPerRow ids per sampled row (the OpenEngine server's 64 stop
  // conditions plus EOS ids); grow_bans replaces a buffer that is too small (freed with the runner)
  static constexpr size_t kBanIdsPerRow = 72;
  void grow_bans(int*& dev, size_t& cap, size_t ints);
  int* ban_dev_ = nullptr;
  int* dp_ban_dev_ = nullptr;
  size_t ban_cap_ = 0, dp_ban_cap_ = 0;  // ints
  int ban_n_ = 0, dp_ban_n_ = 0;
  // attention DP: LM head over this rank's vocabulary share for every rank's S_tot rows
  bool adp_head_tp(int S_tot, int head) const;
  bool head_keys(const bf16* rows, int S, const k::SampleParams* params, unsigned long long* keys, int* tokens,
                 int tokens_ld = 1, const bf16* pf_rows = nullptr, unsigned* ready = nullptr);
  bool head_keys_ok(int S) const;  // (head_keys would run S rows)
  bool mtp_eh_cp(int T) const;     // (the MTP input projection of T rows runs column-parallel on gemv_tma, pushed)
  // bans / nbans: the min_tokens (row, token id) pairs over all ranks' rows (the target head; the
  // MTP drafts pass none)
  void adp_head(const bf16* rows, int S, const k::DpCounts& cnt, const k::SampleParams* params,
                unsigned long long* keys_out, int* tokens_out, const int* bans = nullptr,
                int nbans = 0);
  bool ar_enabled_ = false;
  size_t ar_max_elems_ = 0;
  int ar_max_blocks_ = 0;
  uint32_t* ar_epochs_ = nullptr;
  // producer push of the next boundary's fused all-reduce (GLM_AR_PUSH, default on): set around
  // the attention layers of a fused-all-reduce step (the T rows of b.out), taken by bf16_dense when
  // its GEMV kernel can push; ar_pushed_: b.out was pushed, the next boundary only polls
  bool ar_push_req_ = false;
  int ar_push_T_ = 0;
  bool ar_pushed_ = false;
  // the MTP layer's pushed o_proj on gemv_stream / gemv_pipe instead of gemv_tma (GLM_MTP_OPROJ_TMA=0)
  bool push_no_tma_ = false;
  // a chained MTP pass whose input projection builds its rows (gemv_tma, late trigger): its attention may take the
  // PRE instance (k::sparse_mla_attn_cl's pre; GLM_MTP_ATT_PRE)
  bool att_pre_ = false;
  // (the same passes) their device-built positions / slots are final when the pass's kernels start: read before the
  // PDL waits as the step's uploaded ones (MlaTokMeta::pre; GLM_MTP_META_PRE)
  bool mtp_meta_pre_ = false;
  // the MTP layer's pushed o_proj: its PACE depth (GLM_MTP_OPROJ_PACE; < 0: the decoder's GLM_OPROJ_PACE)
  int mtp_pace_ = -1;
  // GN (GLM_MTP_GN): a chained pass's input projection exchange + norm left to layer_mla's qkv_a (k::mtp_gn_qkv)
  bool gn_pend_ = false;
  bool gn_late_ = false;
  k::MtpGnArgs gn_args_{};
  // SR (GLM_MTP_SR): a chained pass's summing form (o_proj all-reduce + residual add + post-attention norm) left to
  // layer_moe's router (k::mtp_sr_router), or launched there (sr_late_: its late flag) when that router does not run
  bool sr_pend_ = false;
  bool sr_late_ = false;
  k::MtpGnArgs sr_args_{};
  // diagnostic routing statistics (GLM_MOE_STATS): [256][k::kMoeStatCols], printed every
  // GLM_MOE_STATS_EVERY steps and at exit
  unsigned long long* moe_stats_ = nullptr;
  long long n_fwd_ = 0;
  // diagnostics (GLM_MOE_TRACE=<call>[:<every>]): the per-CTA trace of the step's <call>-th fused
  // MoE launch, written by rank 0 every <every> steps to GLM_MOE_TRACE_OUT
  unsigned long long* moe_trace_ = nullptr;
  int moe_trace_call_ = -1, moe_call_ = 0, dense_call_ = 0;
  long long moe_trace_every_ = 0, n_trace_fwd_ = 0;
  void moe_trace_dump();
  void print_moe_stats();
  // packed step uploads (GLM_PACK_UPLOAD, default on): the step's small host -> device arrays are
  // packed into one pinned staging buffer, moved with one DMA and scattered to their device buffers
  // by one kernel, instead of one DMA each; GLM_PACK_OUTPUT (default on): tokens / drafts / accepted
  // counts written by one kernel into mapped pinned host memory instead of three device -> host copies
  bool pk_on_ = false, pub_on_ = false;
  unsigned char *pk_host_ = nullptr, *pk_stage_ = nullptr;  // the pinned staging buffer, its device copy
  size_t pk_cap_ = 0, pk_used_ = 0, pk_start_ = 0;  // pk_start_: where the step's next flush starts
  std::vector<k::PackItem> pk_items_;
  int *pub_host_ = nullptr, *pub_dev_ = nullptr;
  void up_bytes(void* dst, const void* src, size_t bytes);  // packed when on (else cudaMemcpyAsync)
  void pk_flush();                                          // copy and scatter what is packed
  // overlapped decode steps: the in-flight graph step (its graph, sampled rows, sequences, MTP sequences, tokens per
  // sequence) and the event after its outputs were published
  bool ov_live_ = false;
  cudaGraphExec_t ov_graph_ = nullptr;
  int ov_S_ = 0, ov_B_ = 0, ov_Bs_ = 0, ov_dt_ = 0;  // (Bs: MTP draft sequences, 0 without MTP)
  cudaEvent_t ov_ev_ = nullptr;
  int head_mode(const StepInput& in) const;
  // GLM_HOST_TIMING for overlapped steps: events before / after step_advance and after the graph (two sets)
  struct OvTiming {
    cudaEvent_t ev[2][3] = {};
    int par = 0, n = 0;
    bool prev = false;
    double launch = 0, wait = 0, turn = 0, h_prev = 0, g_gap = 0, g_adv = 0, g_graph = 0, g_period = 0;
  } ot_;
  // diagnostic step-boundary timing (GLM_HOST_TIMING=N: means over every N graph steps, printed per
  // rank): host time of the uploads / graph launch / output copies / stream sync, and GPU time
  // between events recorded around them (no CUPTI involved)
  struct HostTiming {
    cudaEvent_t ev[2][4] = {};
    int par = 0;
    bool prev = false;  // the previous step was a timed graph step (its ev[par ^ 1][3] is valid)
    int n = 0, ngap = 0;
    double up = 0, launch = 0, d2h = 0, sync = 0, g_up = 0, g_graph = 0, g_d2h = 0, g_gap = 0;
    double h4_prev = 0, turn = 0;  // host: previous step's sync return -> this step's forward entry
  } ht_;
};

}  // namespace glm
