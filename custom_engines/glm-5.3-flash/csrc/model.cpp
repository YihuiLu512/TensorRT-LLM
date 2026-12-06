#include "model.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <iterator>
#include <tuple>
#include <mutex>

#include "kernels/bf16_small.h"
#include "kernels/fp8_gemm.h"
#include "kernels/fp8_small.h"
#include "kernels/fp8_gemv_pre.h"
#include "kernels/moe_fp4.h"
#include "kernels/moe_fp4_prefill.h"
#include "kernels/gemv_pre.h"
#include "kernels/kernels.h"
#include "kernels/moe_fused.h"

namespace glm {

#define NCCL_CHECK(expr)                                                                \
  do {                                                                                  \
    ncclResult_t _r = (expr);                                                           \
    if (_r != ncclSuccess) {                                                            \
      fprintf(stderr, "NCCL error %s at %s:%d\n", ncclGetErrorString(_r), __FILE__, __LINE__); \
      throw std::runtime_error("NCCL error");                                           \
    }                                                                                   \
  } while (0)

namespace {
constexpr size_t kFp8GemmWorkspace = 32ull << 20;
constexpr size_t kScoreBudget = 256ull << 20;  // bytes for the pool-score scratch
constexpr int kFusedHcMaxTokens = 256;          // steps up to this size use the fused mHC kernel
constexpr int kSmallGemmMaxTokens = 64;         // steps up to this size use the small-M FP8 GEMM
constexpr int kSmallMoeMaxTokens = 512;         // MoE steps up to this size use it per expert
// small-GEMM split-K workspace: kSplitKRows x the widest N floats, holding [splits, rows, N]
// partials. Split-K is only picked for few tiles (dense steps of <= 64 rows, MoE steps of at most
// kSplitKRows grouped rows); fp8_small_gemm checks that the partials fit
constexpr int kSplitKRows = 256 * 9;
constexpr size_t kBf16SmallWs = 4ull << 20;     // floats of bf16 small-GEMM split-K partials
constexpr int kBf16SmallCounters = 4096;
int env_int(const char* name, int dflt) {
  const char* e = getenv(name);
  return e && *e ? atoi(e) : dflt;
}
// RF (GLM_ROUTER_RF, default 1): a 4-token MoE layer's tensor-core router (moe_router_mma_ks_rf) takes its x rows from
// the attention-side boundary's copies by the Lamport protocol (k::ar_rf_x) instead of after that boundary's grid has
// completed; 0 off; 2 its key / score stores without the grid wait. GLM_ROUTER_RF_CHECK=1 (diagnostic): every RF router
// also checked against moe_router_mma_ks of b.x (the counts printed by rank 0 every 64 forwards)
static int rf_mode() {
  static const int v = env_int("GLM_ROUTER_RF", 1);
  return v;
}
static bool rf_check() {
  static const bool v = env_int("GLM_ROUTER_RF_CHECK", 0) != 0;
  return v;
}
// steps up to this size use the fused (cluster / tiled) mHC boundary
int fused_hc_max_tokens() {
  static const int v = env_int("GLM_HC_FUSED_MAX_T", kFusedHcMaxTokens);
  return v;
}
// decode-sized MoE steps up to this many tokens run the fused expert kernel (moe_fused.cu, the
// warp-specialized TMA form): GLM_MOE_FUSED_MAX_T, 0 = off. Decode step A/B (110K context, TP4 +
// EP4, MTP 3, temperature 1) vs the separate w13 / SwiGLU / w2 kernels: B1 -2.6%, B2 -7.8%,
// B5 -5.5%, B6 -5.6%, B7 -5.4%, B8 -3.75%
int moe_fused_max_tokens() {
  static const int v = env_int("GLM_MOE_FUSED_MAX_T", 32);
  return v;
}
// MLA passes of up to this many tokens fork the indexer branch onto the side stream (0: off).
// Decode step A/B (64K context, TP4 + EP4, MTP 3, temperature 1, 3 rounds): B1 -1.52%, B2 -1.08%,
// B3 -0.92%, B4 -0.38%, B6 -1.12%, B8 -1.27%
int mla_fork_max_t() {
  static const int v = [] {
    const char* e = getenv("GLM_MLA_FORK_MAX_T");
    return e ? atoi(e) : 64;
  }();
  return v;
}

// With the MLA fork: the indexer query projection (idx_wq) on the main stream right after the norms,
// concurrent with the side stream's cache update (both only need the norms' outputs); the scoring
// waits for both. GLM_MLA_IDXQ_MAIN=0: idx_wq on the side stream after the cache update.
bool mla_idxq_main() {
  static const bool v = env_int("GLM_MLA_IDXQ_MAIN", 1) != 0;
  return v;
}
// With the MLA fork: the main stream's q_b projection and absorb start after the indexer's scoring
// kernel (GLM_MLA_QB_AFTER_SCORE, default 1; 0: right after the indexer queries). The scoring
// kernel takes one CTA per SM (shared memory); started next to the q_b GEMV it waited for the GEMV's
// CTAs to leave their SMs (~4 us at 4 sequences), while q_b and absorb fit beside the top-k (one
// CTA per token) before the attention needs them
bool mla_qb_after_score() {
  static const bool v = env_int("GLM_MLA_QB_AFTER_SCORE", 1) != 0;
  return v;
}

// q_b and the absorb in one launch (k::mla_qba: one 4-CTA cluster per local head, bitwise the two
// gemv_pre launches) for decode-sized tensor-parallel passes of up to 8 tokens (GLM_MLA_QBA=0: the two
// GEMVs)
bool mla_qba_on() {
  static const bool v = env_int("GLM_MLA_QBA", 1) != 0;
  return v;
}

// With the MLA fork (decode-sized passes of at most 16 tokens): the fused cache update right after
// the indexer key projection on the side stream, for the indexer's part only (pool keys, rings:
// they need only that projection), the norms writing the latent rows into the cache themselves; the
// scoring no longer waits for norms -> cache update (GLM_MLA_EARLY_IDX=0: after the norms)
bool mla_early_idx() {
  static const bool v = env_int("GLM_MLA_EARLY_IDX", 1) != 0;
  return v;
}

// The chained MTP draft passes reuse the indexer selection of the first pass (the checkpoint's
// index_share_for_mtp_iteration semantics; GLM_MTP_IDX_SHARE=0: they select themselves)
bool mtp_idx_share() {
  static const bool v = env_int("GLM_MTP_IDX_SHARE", 1) != 0;
  return v;
}

bool mla_meta_pre() {
  static const bool v = env_int("GLM_MLA_META_PRE", 1) != 0;
  return v;
}

int moe_fused_min_tokens() {  // GLM_MOE_FUSED_MIN_T: and from this many tokens
  static const int v = env_int("GLM_MOE_FUSED_MIN_T", 0);
  return v;
}
// MoE steps up to this size use the small-M grouped kernel (TP experts; half with EP)
int small_moe_max_tokens() {
  static const int v = env_int("GLM_MOE_SMALL_MAX_T", kSmallMoeMaxTokens);
  return v;
}
int kda_pre_gates_min() {  // decode tokens from which the KDA gate projections run as GEMMs
  static const int v = [] {
    const char* e = getenv("GLM_KDA_PRE_GATES_MIN");
    return e ? atoi(e) : 256;
  }();
  return v;
}
// BF16 GEMVs of up to 8 rows whose weights fit the shared memory of GLM_GEMV_PRE_CTAS CTAs
// take gemv_pre: the weights are preloaded during the previous kernel (GLM_GEMV_PRE=0: off).
// Default CTAs: the SMs minus 52, left to the previous kernel and to the next one's early start
// (the mHC boundary's 32 CTAs at 4 tokens stage their weights before the GEMV ends).
int gemv_pre_ctas(int sm_count) {
  static const int v = [] {
    const char* e = getenv("GLM_GEMV_PRE");
    return e && e[0] == '0' ? 0 : 1;
  }();
  static const int ctas = [] {
    const char* e = getenv("GLM_GEMV_PRE_CTAS");
    return e ? atoi(e) : 0;
  }();
  return v ? (ctas > 0 ? ctas : sm_count - 52) : 0;
}
// FP8 dense GEMVs of up to 16 rows whose weights fit the shared memory of GLM_FP8_PRE_CTAS CTAs
// (default: the SMs minus 20) take fp8_gemv_pre: the weights are preloaded during the previous
// kernel (GLM_FP8_PRE=0: off; GLM_FP8_PRE_LATE=0: trigger dependents at the start). TP4 + EP4,
// MTP 3, 64K context: 1-4-session decode steps -2.3 / -2.8 / -3.3 / -3.1% (MLA qkv_a / q_b / o_proj
// at 12 tokens: 9.0 / 9.2 / 11.6 us with fp8_small); 96 CTAs or an early trigger gain less
int fp8_pre_ctas(int sm_count) {
  static const int v = [] {
    const char* e = getenv("GLM_FP8_PRE");
    return e && e[0] == '0' ? 0 : 1;
  }();
  static const int ctas = [] {
    const char* e = getenv("GLM_FP8_PRE_CTAS");
    return e ? atoi(e) : 0;
  }();
  return v ? (ctas > 0 ? ctas : sm_count - 20) : 0;
}
// BF16 GEMVs of up to GLM_GEMV_STREAM_MAX_M rows (default 4) too large for gemv_pre (KDA in_proj,
// 52.6 MB per GPU) take gemv_stream with up to GLM_GEMV_STREAM_CTAS CTAs (default: the SMs minus
// 32; GLM_GEMV_STREAM=0: off): the first k-chunks are preloaded during the previous kernel (the
// after-MoE boundary). Decode A/B (64K, TP4 + EP4, MTP 3, temperature 1, logs/sol2/ab/x7_gstream):
// B1 -1.3..-1.5%; up to 16 rows B2 -0.5..+0.4%, B3-B6 +0.2..+1.2% (2-buffer ring at 9-16 rows).
int gemv_stream_max_m() {
  static const int v = env_int("GLM_GEMV_STREAM_MAX_M", 4);
  return v;
}
int gemv_stream_ctas(int sm_count) {
  static const int v = [] {
    const char* e = getenv("GLM_GEMV_STREAM");
    return e && e[0] == '0' ? 0 : 1;
  }();
  static const int ctas = [] {
    const char* e = getenv("GLM_GEMV_STREAM_CTAS");
    return e ? atoi(e) : 0;
  }();
  return v ? (ctas > 0 ? ctas : sm_count - 32) : 0;
}
// BF16 GEMVs of 9-16 rows (GLM_GEMV_PRE16=1): gemv_pre with up to GLM_GEMV_PRE16_CTAS CTAs
// (default: the SMs minus 20; the activations of 16 rows need more shared memory per CTA)
int gemv_pre16_ctas(int sm_count) {
  static const int v = [] {
    const char* e = getenv("GLM_GEMV_PRE16");
    return e && e[0] == '1' ? 1 : 0;
  }();
  static const int ctas = [] {
    const char* e = getenv("GLM_GEMV_PRE16_CTAS");
    return e ? atoi(e) : 0;
  }();
  return v ? (ctas > 0 ? ctas : sm_count - 20) : 0;
}
// BF16 GEMVs of GLM_GEMV_PIPE_MIN_M (default 5) .. 16 rows that gemv_pre does not take: the
// pipelined GEMV (GLM_GEMV_PIPE, default on) on at most GLM_GEMV_PIPE_CTAS CTAs (all SMs). Decode
// 64K TP4+EP4 MTP3, 3 rounds vs cuBLASLt (autotuned): B2 -2.2%, B3 -1.2%, B4 -0.3%. In isolation it
// wins at K = 4096, N <= 4096 (MLA qkv_a 7.7 -> 5.7 us, o_proj 9.4 -> 8.1 cold) and loses at KDA
// in_proj / eh_proj with warm weights, but in the step every shape gains
// (GLM_GEMV_PIPE_ANY=0: only K = 4096, N <= 4096).
int gemv_pipe_min_m() {
  static const int v = [] {
    if (env_int("GLM_GEMV_PIPE", 1) == 0) return 1 << 30;
    return env_int("GLM_GEMV_PIPE_MIN_M", 5);
  }();
  return v;
}
bool gemv_pipe_shape(int N, int K) {
  static const bool any = env_int("GLM_GEMV_PIPE_ANY", 1) != 0;
  return any || (K == 4096 && N <= 4096);
}
int gemv_pipe_ctas(int sm_count) {
  static const int v = env_int("GLM_GEMV_PIPE_CTAS", 0);
  return v > 0 ? v : sm_count;
}
int bf16_small_max_rows() {  // rows up to which BF16 GEMMs use the small-M kernel
  static const int v = [] {
    const char* e = getenv("GLM_BF16_SMALL_MAX_ROWS");
    return e ? atoi(e) : 0;
  }();
  return v;
}
// Benchmark mode, as TRT-LLM's TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS: MTP accepts
// floor(v) drafts per step plus one with probability frac(v), regardless of the drafts (the
// emitted text is not a valid continuation). Unset: -1, real acceptance.
float force_accept() {
  static const float v = [] {
    const char* e = getenv("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS");
    if (!e || !*e) return -1.f;
    const float f = (float)atof(e);
    if (f >= 0.f) LOG_WARN("MTP acceptance forced to %.3f drafts per step (benchmark mode)", f);
    return f >= 0.f ? f : -1.f;
  }();
  return v;
}
}  // namespace

struct ModelRunner::Buffers {
  // metadata
  int *ids, *positions, *token_slot, *cu_seqlens, *slots, *kda_slots, *kda_replay, *has_state,
      *block_tables,
      *sample_idx;
  k::SampleParams* sample_params;
  // residual streams and sublayer IO
  bf16* streams;
  float *mixes, *post, *comb;
  float* hc_rs;  // [T] (mhc_pre_apply: rs of the streams for its Sinkhorn kernel)
  float* hc_partial;
  int* hc_counter;
  bf16 *x, *out;
  fp8* xq;
  float* xs;
  // KDA
  bf16 *proj, *g1, *g2, *conv_out, *core, *core_n;
  float* kda_scratch;
  int2* kda_chunks;
  int* kda_seq_chunks;
  int kda_max_chunks;
  int num_chunks;
  // prefix reuse: snapshot loads / saves of the step
  int2* kda_restore;
  int n_restore;
  k::KdaSnap* kda_snaps;
  int n_snaps, max_snaps;
  std::vector<int2> h_restore;
  std::vector<k::KdaSnap> h_snaps;
  // attention DP, KDA prefill split (kda_split): every rank's prefill rows of the layer input
  // (gathered), this rank's head slice of their projections, conv output, gates, core output and
  // its o_proj partial sums ([ks_rows_cap] rows each); the slice state / conv pools (the step's
  // prefill sequences, then the snapshot staging slots); the step's layout (device; host copies)
  bf16 *ks_x, *ks_proj, *ks_conv_out, *ks_g1, *ks_g2, *ks_core, *ks_core_n, *ks_out;
  float* ks_scratch;
  float* ks_state;
  bf16* ks_conv;
  int *ks_cu, *ks_slots, *ks_has, *ks_seq_chunks;
  int2* ks_chunks;
  k::KdaSnap* ks_snaps;
  k::KdaXfer *ks_xg, *ks_xs;
  int ks_rows_cap, ks_seq_cap, ks_chunk_cap, ks_snap_cap;
  int ks_P, ks_B, ks_nchunks, ks_nsnaps, ks_nxg, ks_nxs;
  std::vector<int> ks_rows, ks_row0, ks_po;  // per rank: prefill rows, first row, gathered offset
  std::vector<int> h_ks_cu, h_ks_slots, h_ks_has, h_ks_seq_chunks;
  std::vector<int2> h_ks_chunks;
  std::vector<k::KdaSnap> h_ks_snaps;
  std::vector<k::KdaXfer> h_ks_xg, h_ks_xs;
  // attention DP, indexer split (is_on_ steps, idx_split): the owner's prefill rows [is_row0,
  // is_row0 + is_P) of its step in parts of is_C rows, part r selected by rank r. The owner stages
  // the pool keys of its prefill sequences contiguously (is_pool, is_pages pages; gather list
  // is_stage: block-table row, pages, first staging page) and packs their head weights (is_w); the
  // pool keys are broadcast, a part's queries / head weights go to its rank, which selects into
  // is_sel with its part's tiles, positions and staging base per row (is_tiles / is_pos / is_slot;
  // block table is_bt = iota with row stride 1), the selections back to the owner
  bf16* is_pool;
  bf16* is_q;
  float* is_w;
  int* is_sel;
  int2* is_tiles;
  int *is_pos, *is_slot, *is_bt;
  int4* is_stage;
  int is_rows_cap = 0, is_pages_cap = 0, is_seq_cap = 0, is_wrows_cap = 0;
  int is_owner = -1, is_row0 = 0, is_P = 0, is_C = 0, is_pages = 0, is_nseq = 0, is_stride = 0;
  // MLA split (ms_on_ steps): the owner's staged latent rows (ms_pages_cap pages), a part's q_resid
  // rows (is_qr) and its output rows (is_out)
  bf16 *is_lat = nullptr, *is_qr = nullptr, *is_out = nullptr;
  int ms_pages_cap = 0;
  // GLM_ADP_MS_PREBCAST: per MLA layer staging buffers (pool keys, latent rows); this step's page
  // ranges of the owner's prefill sequences before (ms_pre) and from (ms_tail) the page holding the
  // first new row; per sequence {first staging page, first page with new rows, pages} (all ranks)
  std::vector<bf16*> ms_pool_l, ms_lat_l;
  int4 *ms_pre = nullptr, *ms_tail = nullptr;
  std::vector<int4> h_ms_pre, h_ms_tail;
  std::vector<int3> h_ms_reg;
  int ms_pre_max = 0, ms_tail_max = 0;
  bool ms_pb = false;  // this step pre-broadcasts
  std::vector<int> h_is_pos, h_is_slot;
  std::vector<int2> h_is_tiles;
  std::vector<int4> h_is_stage;
  int idx_tiles_T = -1;  // the step's T when h_idx_tiles were built for its tokens
  // GLM_ADP_IDX_SPLIT_CHECK=1 (owner): the unsplit selection of its prefill rows too (is_ref_tiles,
  // into is_ref_sel), compared with the assembled one as sorted sets per row
  int2* is_ref_tiles = nullptr;
  int* is_ref_sel = nullptr;
  bf16* is_ref_out = nullptr;  // (MLA split) the owner's unsplit output rows of its prefill
  std::vector<int2> h_is_ref_tiles;
  std::vector<int> h_is_ref_pos;
  float* attn_ws;    // split-KV partials of the per-token sparse attention
  int attn_ws_blocks;  // its 16 x 514-float blocks (>= attn_ws_ctas_; 4 x SMs for the query-tiled decode)
  int2* attn_tiles;  // query tiles of the step's multi-token sequences (tiled sparse attention)
  int num_attn_tiles;
  // indexer query tiles (<= 8 consecutive tokens of a sequence, every step) and the score-row
  // length of this step (eager steps: the longest context; CUDA graphs: max_pools)
  int2* idx_tiles;
  std::vector<int2> h_idx_tiles;
  // > 0: the step's indexer selection is split over the attention-TP ranks, rank r scoring and
  // selecting rows [r * idx_split, (r + 1) * idx_split) (tiles end at those boundaries), then the
  // selected pools of all rows are all-gathered
  int idx_split;
  int2* unit_tiles;  // {i, 1}: one-token tiles (the chained MTP passes' tokens)
  int max_unit_tiles;
  int2* dec_tiles;   // {4 i, 4}: a decode step's 4-token sequences (sparse_mla_attn_umma_split)
  bf16* kg_step;  // [T, 256] indexer [k | gate] of the step's tokens (pool keys of this step)
  int score_stride;
  unsigned* selk_cnt;  // (sparse_mla_attn_sel) [MLA layers + MTP][2]: mla_qba's CTAs done, the attention's past them
  unsigned* head_rdy;  // (GLM_MTP_HEAD_RDY) the MTP head's rows-ready count (k::HeadKeysArgs::ready), zero between calls
  // MLA
  bf16 *qkva, *q_resid, *latent, *q_idx, *q, *q_lat, *o_lat, *o;
  float* kgw;
  int* sel;
  float* scores;
  size_t scores_bytes;  // its size: the scoring budget, or FlashMLA's prefill workspace (fmla_ws_bytes)
  int score_rows, max_pools;
  fp8 *qrq, *oq;
  float *qrs, *os;
  // MLP / MoE
  bf16 *gu, *h13, *y;
  fp8 *hq, *xp;
  float *hs, *sp, *router_logits, *topk_w;
  int *topk_ids, *pair_pos, *counts, *offsets, *active, *num_active, *row_src;
  int* mf_ctr;   // FP8 fused MoE kernel: work queue and per-item counters (kept zero between launches)
  int* mf4_ctr;  // NVFP4 / BF16 fused kernels: a header and two counter buffers (k::kMoeFp4CtrAlloc)
  int* moe_hist;  // [MoE layers][k::kMoeFp4HistStride]: the fused kernel's routing history per layer
  // NVFP4 / BF16 checkpoints (allocated when such weights are present)
  uint8_t *x4, *x4s, *x4sw;  // NVFP4 of b.x: packed values, row-major scales, CUTLASS-layout scales
  uint8_t *h4, *h4s;         // dense MLP: NVFP4 SwiGLU output (CUTLASS-layout scales)
  uint8_t *xp4, *sfp4, *hq4, *hs4;  // grouped NVFP4 expert rows and their per-group scales
  uint8_t* hsa4;             // fused decode kernel: hidden-row scales, a 128-row layout per expert
  uint8_t* hsa_pf;           // fused prefill kernel: hidden-row scales, a 128-row layout per work item
  int hsa_pf_items;          // its capacity in work items
  int* pf_ctr;               // fused prefill kernel: work queue and per-item counters (kept zero)
  int xp4_rows;              // allocated rows of xp4
  int* pad;                  // [G + 1] rows of the groups padded to 128 (per-group scale bases)
  int x4_rows, h4_rows;      // allocated rows of x4 / hq4 (tensor maps of the fused kernel)
  bf16 *xp16, *h16;          // BF16 experts: permuted rows, SwiGLU output
  bf16 *sh_gu, *sh_h, *sh_out;  // separate shared expert
  float* sh_part;               // fused decode kernel: the shared gate / up split-K partials
  int h16_rows;                 // allocated rows of h16
  // attention DP: gathered MoE inputs of all ranks, NCCL exchange buffers
  fp8* g_xq;
  float *g_xs, *g_w;
  int* g_ids;
  uint8_t *dp_send, *dp_recv;
  bf16* moe_partial;
  float* sg_ws;  // small-GEMM split-K workspace
  size_t sg_ws_floats;
  int* sg_counters;
  float* bs_ws;  // bf16 small-GEMM split-K partials
  int* bs_counters;
  // MTP
  bf16 *hfin, *eh_in, *mtp_h;
  int *mtp_ids, *mtp_src;
  unsigned long long *draft_keys, *draft_keys2;
  unsigned long long* sample_keys;  // greedy target sampling
  int *spec_row0, *spec_nrows, *accepted, *drafts;
  int *next_ids, *next_pos, *next_slot;
  int *mtp_sel, *mtp_vis;  // the draft loop's shared indexer selection (GLM_MTP_IDX_SHARE)
  bf16 *next_hidden, *mtp_g;
  // pass 1's MoE input / residual (and FP8 input) at each sequence's last accepted row (mtp_pick)
  bf16 *mtp_xp, *mtp_hp;
  fp8* mtp_xqp;
  float* mtp_xsp;
  int* mtp_slotp;
  int *h_drafts, *h_accepted;
  // head
  bf16 *last_streams, *head;
  float *logits_local, *logits_all;
  void* head_scratch;  // head_keys' per-CTA partials and counter (zeroed once)
  // attention DP vocabulary-parallel head: every rank's sampled rows, keys, sample parameters
  bf16* g_head;
  unsigned long long* g_keys;
  k::SampleParams* g_params;
  int* out_tokens;
  float* out_lp;
  int* out_lp_ids;
  void* fp8_ws;
  // pinned host staging
  int* h_tokens;
  float* h_lp;
  int* h_lp_ids;
};

ModelRunner::ModelRunner(const ModelConfig& cfg, const ParallelConfig& pc, int device,
                         ncclComm_t comm, int mtp_drafts)
    : cfg_(cfg),
      pc_(pc),
      device_(device),
      mtp_(mtp_drafts > 0),
      mtp_n_(mtp_drafts),
      comm_(comm) {
  CUDA_CHECK(cudaSetDevice(device_));
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  gemm_ = std::make_unique<Gemm>();
  CUDA_CHECK(cudaStreamCreateWithFlags(&side_stream_, cudaStreamNonBlocking));
  gemm2_ = std::make_unique<Gemm>();
  for (cudaEvent_t* e : {&ev_fork_, &ev_q_, &ev_sel_, &ev_qi_, &ev_score_, &ev_pf_, &ev_pf_join_,
                         &ev_sh_fork_, &ev_sh_join_})
    CUDA_CHECK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
  for (cudaEvent_t& e : ev_side_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  CUDA_CHECK(cudaStreamCreateWithFlags(&pf_stream_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaDeviceGetAttribute(&sm_count_, cudaDevAttrMultiProcessorCount, device_));
  // split-KV partials of the sparse decode attention: 2 x SMs CTAs; attention DP (64 local heads,
  // 4 CTAs per token) 4 x SMs, so that 20 tokens still get several splits (GLM_ATTN_SPLIT_WS_MULT)
  attn_ws_ctas_ = [&] {
    const char* e = getenv("GLM_ATTN_SPLIT_WS_MULT");
    return (e ? std::max(1, atoi(e)) : (pc_.adp ? 4 : 2)) * sm_count_;
  }();
  Hl_kda_ = cfg_.kda_heads / pc_.attn_tp();
  Hl_mla_ = cfg_.num_heads / pc_.attn_tp();
  N_in_ = 3 * Hl_kda_ * cfg_.kda_head_dim + Hl_kda_ + 2 * cfg_.kda_head_dim;
  int nk = 0, nm = 0;
  for (int i = 0; i < cfg_.num_layers; ++i) {
    kda_index_.push_back(cfg_.attn_types[i] == AttnType::kKDA ? nk++ : -1);
    mla_index_.push_back(cfg_.attn_types[i] == AttnType::kMLA ? nm++ : -1);
  }
}

ModelRunner::~ModelRunner() {
  cudaSetDevice(device_);
  cudaStreamSynchronize(stream_);
  if (moe_stats_) print_moe_stats();
  for (auto& [k_, g] : graphs_) cudaGraphExecDestroy(g);
  moe_g1_.reset();
  moe_g2_.reset();
  fp4_g1_.reset();
  fp4_g2_.reset();
  bf_g1_.reset();
  bf_g2_.reset();
  gemm_.reset();
  if (b_) {
    cudaFreeHost(b_->h_tokens);
    cudaFreeHost(b_->h_lp);
    cudaFreeHost(b_->h_lp_ids);
    cudaFreeHost(b_->h_drafts);
    cudaFreeHost(b_->h_accepted);
  }
  if (host_pages_) cudaFreeHost(host_pages_);
  if (host_snaps_) cudaFreeHost(host_snaps_);
  if (h_xfer_) cudaFreeHost(h_xfer_);
  for (void* h : {(void*)pk_host_, (void*)pub_host_})
    if (h) cudaFreeHost(h);
  for (cudaEvent_t* row : ht_.ev)
    for (int i = 0; i < 4; ++i)
      if (row[i]) cudaEventDestroy(row[i]);
  for (cudaEvent_t* row : ot_.ev)
    for (int i = 0; i < 3; ++i)
      if (row[i]) cudaEventDestroy(row[i]);
  if (ov_ev_) cudaEventDestroy(ov_ev_);
  for (void* p : allocs_) cudaFree(p);
  for (int* p : {ban_dev_, dp_ban_dev_})
    if (p) cudaFree(p);
  for (cudaEvent_t e : {ev_fork_, ev_q_, ev_sel_, ev_qi_, ev_score_, ev_pf_, ev_pf_join_, ev_sh_fork_,
                        ev_sh_join_})
    if (e) cudaEventDestroy(e);
  if (pf_stream_) cudaStreamDestroy(pf_stream_);
  for (cudaEvent_t e : ev_ms_)
    if (e) cudaEventDestroy(e);
  for (cudaEvent_t e : {ev_ms_up_, ev_ms_lay_})
    if (e) cudaEventDestroy(e);
  if (ms_stream_) cudaStreamDestroy(ms_stream_);
  gemm2_.reset();
  if (side_stream_) cudaStreamDestroy(side_stream_);
  cudaStreamDestroy(stream_);
}

template <typename T>
T* ModelRunner::dalloc(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  allocs_.push_back(p);
  return static_cast<T*>(p);
}

// Attention DP: a step's KDA prefill (every rank's prefill sequences) runs split over the ranks
// by heads once its prefill tokens over all ranks reach GLM_ADP_KDA_SPLIT tokens (0: off): a
// one-rank prefill chunk otherwise runs all 64 heads' in_proj / chunked recurrence / o_proj on that
// rank while the others wait at the next MoE exchange.
static int adp_kda_split_min() {
  static const int v = env_int("GLM_ADP_KDA_SPLIT", 512);
  return v;
}
// ... and when one rank holds at least this share of them (GLM_ADP_KDA_SPLIT_FRAC, percent): with
// every rank prefilling alike the split only adds the exchanges (DEP4, 19 x 110K prompts prefilled
// 4 ranks at a time: 26.8 s without, 28.1 s with the split)
// Attention-DP large-step exchanges over peer memory (dp_xchg.h) instead of NCCL broadcasts /
// reduces (GLM_ADP_XCHG=0: NCCL)
static bool adp_xchg_env() {
  static const bool v = env_int("GLM_ADP_XCHG", 1) != 0;
  return v;
}

// Attention DP, CUDA-graph decode steps: the KDA in_proj sharded over the ranks by heads (kda_shard.h;
// GLM_ADP_KDA_SHARD=0: every rank streams the whole in_proj for its own rows)
static bool adp_kda_shard() {
  static const bool v = env_int("GLM_ADP_KDA_SHARD", 1) != 0;
  return v;
}

static int adp_kda_split_frac() {
  static const int v = env_int("GLM_ADP_KDA_SPLIT_FRAC", 50);
  return v;
}
// Attention DP: the indexer selection (pool scoring + top-k) of one rank's prefill rows split over
// the ranks once that rank holds at least GLM_ADP_IDX_SPLIT prefill tokens (0: off) and at least
// GLM_ADP_IDX_SPLIT_FRAC percent of the step's prefill tokens (every rank takes an equal part)
static int adp_idx_split_min() {
  static const int v = env_int("GLM_ADP_IDX_SPLIT", 1024);
  return v;
}
static int adp_idx_split_frac() {
  static const int v = env_int("GLM_ADP_IDX_SPLIT_FRAC", 75);
  return v;
}
// capacities: rows of one part, staged pages (GLM_ADP_IDX_SPLIT_PAGES; default one sequence of
// max_seq_len), owner prefill sequences
static int is_rows_cap(const RunnerConfig& rc) { return (int)cdiv(rc.max_num_tokens, rc.dp) + 8; }
static int is_pages_cap(const RunnerConfig& rc) {
  static const int v = env_int("GLM_ADP_IDX_SPLIT_PAGES", 0);
  return v > 0 ? v : rc.max_blocks_per_seq + 64;
}
constexpr int kIsSeqCap = 16;
// (the context pre-copy: every rank's per-layer staging buffers and flags, by rank; the ranks' runners
// share a process)
struct MsPeerReg {
  std::vector<bf16*> pool[8], lat[8];
  uint32_t* flags[8] = {};
};
static MsPeerReg g_ms_peers;
// ... and, with BF16 MLA weights, the MLA attention of those rows with its projections (q_b, absorb,
// FlashMLA, v_up, o_proj) in the same parts: the owner's latent rows of those sequences staged and
// broadcast with the pool keys, each part's q_resid rows to its rank, the parts' output rows back
// (GLM_ADP_MLA_SPLIT=0: off; at most GLM_ADP_MLA_SPLIT_PAGES staged pages of 64 tokens)
static int adp_mla_split() {
  static const int v = env_int("GLM_ADP_MLA_SPLIT", 1);
  return v;
}
// sequence-parallel prefill steps: the owner's cached context pages of every MLA layer copied to the
// other ranks ahead of their layer on a second stream (GLM_ADP_MS_PREBCAST=0: off)
static int adp_ms_prebcast() {
  static const int v = env_int("GLM_ADP_MS_PREBCAST", 1);
  return v;
}
static int ms_pages_cap(const RunnerConfig& rc) {
  static const int v = env_int("GLM_ADP_MLA_SPLIT_PAGES", 4096);
  return std::min(v, is_pages_cap(rc));
}
// MLA split steps: the other ranks get only q_resid rows and run the indexer query projection
// (idx_wq) for their part themselves instead of receiving its 2.7x wider output (GLM_ADP_SPLIT_QR)
static bool adp_split_qr() {
  static const bool v = env_int("GLM_ADP_SPLIT_QR", 1) != 0;
  return v;
}
// Sequence-parallel prefill (spa_on_ steps): when one rank holds all of the step's prefill rows,
// at least GLM_ADP_SPA_MIN_T of them, with the indexer / MLA / KDA splits and the peer-memory
// exchanges on, its prefill rows are sharded by token over the ranks for the decoder layers
// (GLM_ADP_SPA=0: off). C32 step harness, one-rank prefill steps of 4096 rows 85.9 -> 66.4 ms,
// 2048 rows 57.0 -> 47.3, 1536 rows 49.3 -> 41.8 (the indexer split's threshold, 1024 rows, is
// the lower bound)
static int adp_spa_min() {
  static const int v = env_int("GLM_ADP_SPA", 1) != 0 ? env_int("GLM_ADP_SPA_MIN_T", 1024) : 0;
  return v;
}
static bool adp_idx_split_check() {
  static const bool v = env_int("GLM_ADP_IDX_SPLIT_CHECK", 0) != 0;
  return v;
}

void ModelRunner::load_weights(const Checkpoint& ck) {
  CUDA_CHECK(cudaSetDevice(device_));
  WeightLoader wl(ck, cfg_, pc_, device_, mtp_, allocs_);
  // Expert parallelism (TP4 + EP4): the MTP layer's experts tensor-parallel instead (GLM_MTP_MOE_TP=0: by expert, as
  // the main layers). Its three passes per step route few tokens each (16-64 at 16 sessions), so the rank with the
  // most experts set the pass's time: EP4 B16 per rank mean / max 384 / 416, 194 / 220, 190 / 218 us (int9). Sliced,
  // every rank streams its quarter of each active expert: the mean, whatever the routing.
  mtp_moe_tp_ = mtp_ && pc_.moe_ep > 1 && !pc_.adp && env_int("GLM_MTP_MOE_TP", 1) != 0;
  wl.mtp_moe_tp = mtp_moe_tp_;
  w_ = wl.load();
  CHECK(!mtp_ || w_.mtp.present, "MTP requested but the checkpoint has no MTP layer");
  weight_bytes_ = wl.bytes_allocated();
  if (pc_.adp && pc_.tp > 1 && adp_kda_split_min() > 0 && cfg_.kda_heads % pc_.tp == 0 &&
      pc_.tp <= k::kKdaMaxPeers) {
    // this rank's head slice of every KDA layer's in_proj (q | k | v of its heads, beta of its
    // heads, f_a, g_a: the tensor-parallel row layout) and of the conv weights (q | k | v)
    const int H = cfg_.kda_heads, D = cfg_.kda_head_dim, Wc = cfg_.kda_conv;
    ks_heads_ = H / pc_.tp;
    ks_h0_ = pc_.rank * ks_heads_;
    const size_t hid = cfg_.hidden, HDf = (size_t)H * D, HDs = (size_t)ks_heads_ * D;
    ks_nin_ = (int)(3 * HDs + ks_heads_ + 2 * D);
    for (const auto& L : w_.layers) {
      if (L.attn != AttnType::kKDA) continue;
      const KdaW& W = L.kda;
      bf16* wp = dalloc<bf16>((size_t)ks_nin_ * hid);
      for (int part = 0; part < 3; ++part)
        CUDA_CHECK(cudaMemcpy(wp + part * HDs * hid, W.in_proj.w + (part * HDf + ks_h0_ * D) * hid,
                              HDs * hid * sizeof(bf16), cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaMemcpy(wp + 3 * HDs * hid, W.in_proj.w + (3 * HDf + ks_h0_) * hid,
                            ks_heads_ * hid * sizeof(bf16), cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaMemcpy(wp + (3 * HDs + ks_heads_) * hid, W.in_proj.w + (3 * HDf + H) * hid,
                            2 * D * hid * sizeof(bf16), cudaMemcpyDeviceToDevice));
      ks_in_proj_.push_back(wp);
      bf16* cw = dalloc<bf16>(3 * HDs * Wc);
      for (int part = 0; part < 3; ++part)
        CUDA_CHECK(cudaMemcpy(cw + part * HDs * Wc, W.conv + (part * HDf + ks_h0_ * D) * Wc,
                              HDs * Wc * sizeof(bf16), cudaMemcpyDeviceToDevice));
      ks_conv_w_.push_back(cw);
      weight_bytes_ += ((size_t)ks_nin_ * hid + 3 * HDs * Wc) * sizeof(bf16);
    }
  }
  auto note_moe = [&](const MoeW& m) {
    moe_fp8_ |= m.fmt == WFmt::kFp8;
    moe_fp4_ |= m.fmt == WFmt::kNvfp4;
    moe_bf16_ |= m.fmt == WFmt::kBf16;
  };
  for (const auto& L : w_.layers) {
    if (L.moe)
      note_moe(L.moe_w);
    else
      mlp_fp4_ |= L.mlp.fmt == WFmt::kNvfp4;
  }
  if (w_.mtp.present) note_moe(w_.mtp.moe);
}

size_t ModelRunner::dp_row_bytes_max() const {
  const int H = cfg_.hidden, K1 = cfg_.top_k + 1;
  size_t m = 0;
  if (moe_fp8_) m = std::max(m, k::dp_row_bytes(k::dp_fmt_fp8(H), K1));
  if (moe_fp4_) m = std::max(m, k::dp_row_bytes(k::dp_fmt_nvfp4(H), K1));
  if (moe_bf16_) m = std::max(m, k::dp_row_bytes(k::dp_fmt_bf16(H), K1));
  return m;
}

size_t ModelRunner::dp_lamport_row_bytes() const {
  // (+ the sharded KDA in_proj's BF16 layer-input rows, K1 = 0, gathered through the same buffers: wider
  // than the MoE rows without a BF16 MoE, e.g. without the MTP layer)
  size_t m = dp_row_bytes_max();
  if (ks_heads_ > 0 && adp_kda_shard() && ks_heads_ % 8 == 0)
    m = std::max(m, k::dp_row_bytes(k::dp_fmt_bf16(cfg_.hidden), 0));
  return m;
}

size_t ModelRunner::page_bytes() const {  // latent rows + pool keys of every MLA layer
  return (size_t)(cfg_.num_mla_layers() + (mtp_ ? 1 : 0)) *
         (k::kMlaBlock * k::kLatent + k::kPoolsPerPage * k::kIdxDim) * sizeof(bf16);
}

size_t ModelRunner::slot_bytes() const {
  const size_t D = cfg_.kda_head_dim;
  return snapshot_bytes() +
         (size_t)cfg_.num_kda_layers() * mtp_n_ *
             (Hl_kda_ * k::kKdaRec * sizeof(float) + 3 * Hl_kda_ * D * sizeof(bf16));
}

size_t ModelRunner::snapshot_bytes() const {
  const size_t D = cfg_.kda_head_dim;
  return (size_t)cfg_.num_kda_layers() *
         (Hl_kda_ * D * D * sizeof(float) + 3 * Hl_kda_ * D * (cfg_.kda_conv - 1) * sizeof(bf16));
}

// The pool-score scratch is also FlashMLA's prefill workspace (sparse_mla_attn_fmla*): per-token row
// lists with 64 local heads (attention DP), per-tile pool unions of 64 / Hm tokens with fewer (tensor
// parallel), for every token of a max_num_tokens step. (At the scoring budget alone, one-step prefills
// above ~58K tokens (TP4) / ~30K (attention DP) fell back to the tiled kernel: a 61K-token prompt
// 1.12 s to its first token at max_num_tokens 65536, 0.76 s in 16K chunks.)
static size_t fmla_ws_bytes(size_t T, int Hm, int max_batch) {
  if (Hm == 64) return k::sparse_mla_fmla_ws_bytes((int)T, Hm);
  if (Hm >= 8 && 64 % Hm == 0)  // (a tile never spans two sequences)
    return ((size_t)cdiv(T, 64 / Hm) + max_batch + 1) * k::sparse_mla_union_ws_bytes(Hm);
  return 0;
}

size_t ModelRunner::workspace_bytes(const RunnerConfig& rc) const {
  // Conservative estimate of allocate()'s workspace (see there); rounded up.
  const size_t T = rc.max_num_tokens, H = cfg_.hidden, K1 = cfg_.top_k + 1, R = T * K1;
  const int Il = cfg_.moe_inter / pc_.moe_tp, atp = pc_.attn_tp();
  size_t b = 0;
  // KDA chunked-prefill scratch, sparse-attention split-KV partials
  b += k::kda_chunk_scratch_floats((int)(T / 64 + 64), Hl_kda_) * sizeof(float);
  b += k::sparse_mla_ws_floats(attn_ws_ctas_, 2, 16) / 2 * sizeof(float);
  if (pc_.adp) {  // gathered MoE inputs of all ranks and the NCCL exchange buffers
    const size_t G = (size_t)rc.dp * T, rb = dp_row_bytes_max();
    b += G * (2 * rb + 8 * K1 + 2 * H) + T * rb;
  }
  {  // NVFP4 / BF16 checkpoints
    const size_t Rx = pc_.adp ? 2 * R : R, Gp = 128 * (size_t)(cfg_.n_experts + 1);
    if (moe_fp4_ || mlp_fp4_) b += T * (H / 2 + H / 8 + 128) + T * (cfg_.inter / atp) + (64 << 20);
    if (moe_fp4_) b += Rx * (H / 2 + Il / 2) + (Rx + Gp) * (H / 16 + Il / 16);
    if (moe_bf16_) b += Rx * (2 * H + 2 * Il);
    if (moe_fp4_ || moe_bf16_)
      b += T * (3 * 2 * Il + 2 * H) + Il * k::kMoeFp4WideSplit * 256 * k::kMoeFp4MaxTokens / 32;
  }
  b += T * 4 * H * 2 + T * H * 2 * 2 + T * H + T * 64 * 4;
  b += T * (N_in_ + 6 * Hl_kda_ * cfg_.kda_head_dim) * 2;
  b += T * (2048 + 1536 + 512 + 4096 + Hl_mla_ * (256 * 2 + 512 * 2)) * 2 + T * 288 * 4 + T * 512 * 4;
  b += std::max<size_t>(kScoreBudget, fmla_ws_bytes(T, Hl_mla_, rc.max_batch));
  b += T * (k::kKgRow * 2 + 8);  // indexer [k | gate] of the step, query tiles
  b += T * (2 * cfg_.inter / atp) * 2;
  // expert rows: attention DP runs the experts over up to 2 x max_num_tokens gathered tokens
  const size_t Rx = pc_.adp ? 2 * R : R;
  b += Rx * (H + 2 * Il * 2 + Il + H * 2) + T * cfg_.n_experts * 4 + T * H * 2;
  const size_t Smax = (size_t)(rc.max_batch + 1) * (mtp_ ? mtp_n_ + 1 : 1);
  b += Smax * (4 * H * 2 + H * 2 + (size_t)cfg_.vocab / atp * 4 * (1 + atp));
  if (pc_.adp) b += (size_t)rc.dp * Smax * (H * 2 + 8 + sizeof(k::SampleParams));
  if (mtp_) b += T * H * 2 * 4 + T * 8 + Smax * H * 2 * 2;
  b += (size_t)kSplitKRows * std::max<size_t>(std::max(2 * cfg_.inter / atp, 2 * Il), 2 * H) *
       4;  // small-GEMM split-K workspace
  b += kFp8GemmWorkspace + (64ull << 20);
  if (ks_heads_ > 0) {  // attention DP, KDA prefill split (see allocate)
    const size_t rows = (size_t)rc.dp * T, HDs = (size_t)ks_heads_ * cfg_.kda_head_dim,
                 D = cfg_.kda_head_dim, seqs = (size_t)rc.dp * (rc.max_batch + 2);
    b += rows * (2 * H + ks_nin_ + 7 * HDs) * 2;
    b += k::kda_chunk_scratch_floats((int)(rows / 64 + seqs), ks_heads_) * sizeof(float);
    b += (seqs + 64) * HDs * (D * 4 + 3 * (cfg_.kda_conv - 1) * 2);
  }
  if (pc_.adp && rc.dp > 1 && adp_idx_split_min() > 0) {  // attention DP, indexer split (allocate)
    const size_t rows = is_rows_cap(rc), pages = is_pages_cap(rc);
    b += pages * k::kPoolsPerPage * k::kIdxDim * 2;
    b += rows * ((size_t)cfg_.idx_heads * cfg_.idx_head_dim * 2 + k::kSelPools * 4 + 16);
    b += (size_t)rc.max_num_tokens * cfg_.idx_heads * 4;
    b += (pages + rc.max_blocks_per_seq) * 4 + kIsSeqCap * 16;
    if (adp_mla_split())
      b += (size_t)ms_pages_cap(rc) * k::kMlaBlock * k::kLatent * 2 +
           rows * ((size_t)cfg_.q_lora + cfg_.hidden) * 2;
    if (adp_mla_split() && adp_ms_prebcast() && rc.dp <= 4)  // (per MLA layer staging)
      b += (size_t)cfg_.num_mla_layers() *
           ((size_t)ms_pages_cap(rc) * k::kMlaBlock * k::kLatent + pages * k::kPoolsPerPage * k::kIdxDim) * 2 +
           (size_t)4 * kIsSeqCap * 16;
  }
  return b;
}

// The fused NVFP4 prefill MoE (moe_fp4_prefill) instead of grouped GEMM + SwiGLU + grouped GEMM while
// the expected rows per expert (T x top_k / E) are at most GLM_MOE_PF_MAX_ROWS (default 240: every
// attention-DP chunk of up to 8192 tokens; 0: off). EP4 rank, 72 experts, per layer (gate / up +
// SwiGLU + down), uniform routing: 100 tokens 196 -> 143 us, 2048 221 -> 166, 4096 245 -> 189, 6144
// 304 -> 250, 8192 320 -> 313; skewed routing 4096 288 -> 224, 8192 359 -> 297.
static int moe_pf_max_rows() {
  static const int v = env_int("GLM_MOE_PF_MAX_ROWS", 240);
  return v;
}

// expert-side tokens of the largest step the fused prefill MoE takes (T x top_k / E <= moe_pf_max_rows())
static size_t moe_pf_max_tokens(int E, int top_k) {
  return moe_pf_max_rows() > 0 ? ((size_t)(moe_pf_max_rows() + 1) * E - 1) / top_k : 0;
}

void ModelRunner::allocate(const RunnerConfig& rc) {
  CUDA_CHECK(cudaSetDevice(device_));
  rc_ = rc;
  b_ = std::make_unique<Buffers>();
  Buffers& b = *b_;
  if (getenv("GLM_MOE_STATS") && !moe_stats_) {
    moe_stats_ = dalloc<unsigned long long>(256 * k::kMoeStatCols);
    CUDA_CHECK(cudaMemset(moe_stats_, 0, 256 * k::kMoeStatCols * sizeof(unsigned long long)));
  }
  if (const char* e = getenv("GLM_MOE_TRACE"); e && !moe_trace_) {
    moe_trace_call_ = atoi(e);
    const char* c = strchr(e, ':');
    moe_trace_every_ = c ? atoll(c + 1) : 200;
    const size_t n = (size_t)sm_count_ * k::kMoeFp4TraceSlots;
    moe_trace_ = dalloc<unsigned long long>(n);
    CUDA_CHECK(cudaMemset(moe_trace_, 0, n * sizeof(unsigned long long)));
  }
  const size_t T = rc.max_num_tokens, Bm = rc.max_batch, H = cfg_.hidden;
  const size_t HDk = (size_t)Hl_kda_ * cfg_.kda_head_dim;
  b.ids = dalloc<int>(T);
  b.positions = dalloc<int>(T);
  b.token_slot = dalloc<int>(T);
  const size_t Bs = Bm + 1;  // incl. the dummy slot used to pad CUDA-graph batches
  b.cu_seqlens = dalloc<int>(Bs + 1);
  b.slots = dalloc<int>(Bs);
  b.kda_slots = dalloc<int>(Bs);
  b.kda_replay = dalloc<int>(Bs);
  CUDA_CHECK(cudaMemset(b.kda_replay, 0, Bs * sizeof(int)));
  b.has_state = dalloc<int>(Bs);
  b.block_tables = dalloc<int>(Bs * rc.max_blocks_per_seq);
  {
    // every block of the dummy slot points to the dummy page (rc.num_pages)
    std::vector<int> bt(Bs * rc.max_blocks_per_seq, 0);
    for (int i = 0; i < rc.max_blocks_per_seq; ++i)
      bt[(size_t)Bm * rc.max_blocks_per_seq + i] = rc.num_pages;
    CUDA_CHECK(cudaMemcpy(b.block_tables, bt.data(), bt.size() * sizeof(int),
                          cudaMemcpyHostToDevice));
  }
  const size_t Smax = Bs * (mtp_ ? mtp_n_ + 1 : 1);  // sampled rows per step
  b.sample_idx = dalloc<int>(Smax);
  b.sample_params = dalloc<k::SampleParams>(Smax);
  b.streams = dalloc<bf16>(T * cfg_.hc_mult * H);
  b.mixes = dalloc<float>(T * (2 + cfg_.hc_mult) * cfg_.hc_mult);
  b.hc_rs = dalloc<float>(T);
  b.post = dalloc<float>(T * cfg_.hc_mult);
  const size_t hc_rows = std::max<size_t>(kFusedHcMaxTokens, std::min<size_t>(T, fused_hc_max_tokens()));
  b.hc_partial = dalloc<float>(hc_rows * 16 * 32);
  b.hc_counter = dalloc<int>(hc_rows);
  CUDA_CHECK(cudaMemset(b.hc_counter, 0, hc_rows * sizeof(int)));
  b.comb = dalloc<float>(T * cfg_.hc_mult * cfg_.hc_mult);
  b.x = dalloc<bf16>(T * H);
  b.out = dalloc<bf16>(T * H);
  b.xq = dalloc<fp8>(T * H);
  b.xs = dalloc<float>(T * H / 128);
  // KDA
  b.proj = dalloc<bf16>(T * N_in_);
  b.g1 = dalloc<bf16>(T * HDk);
  b.g2 = dalloc<bf16>(T * HDk);
  b.conv_out = dalloc<bf16>(T * 3 * HDk);
  b.core = dalloc<bf16>(T * HDk);
  b.core_n = dalloc<bf16>(T * HDk);
  b.kda_max_chunks = (int)(T / 64 + 64);
  b.kda_scratch = dalloc<float>(k::kda_chunk_scratch_floats(b.kda_max_chunks, Hl_kda_));
  b.kda_chunks = dalloc<int2>(b.kda_max_chunks);
  b.kda_seq_chunks = dalloc<int>(Bs + 1);
  b.num_chunks = 0;
  b.kda_restore = dalloc<int2>(Bs);
  b.max_snaps = (int)std::max<size_t>(256, 4 * Bs);
  b.kda_snaps = dalloc<k::KdaSnap>(b.max_snaps);
  b.n_restore = b.n_snaps = 0;
  // attention DP, KDA prefill split: rows of every rank's prefill tokens (all ranks may prefill a
  // whole max_num_tokens chunk in one step), this rank's head slice of them
  b.ks_rows_cap = b.ks_seq_cap = b.ks_chunk_cap = b.ks_snap_cap = 0;
  b.ks_P = b.ks_B = b.ks_nchunks = b.ks_nsnaps = b.ks_nxg = b.ks_nxs = 0;
  if (ks_heads_ > 0) {
    const size_t rows = (size_t)rc.dp * T, HDs = (size_t)ks_heads_ * cfg_.kda_head_dim;
    b.ks_rows_cap = (int)rows;
    b.ks_seq_cap = (int)((size_t)rc.dp * Bs);
    b.ks_chunk_cap = (int)(rows / 64 + b.ks_seq_cap);
    b.ks_snap_cap = 64;
    b.ks_x = dalloc<bf16>(rows * H);
    b.ks_proj = dalloc<bf16>(rows * ks_nin_);
    b.ks_conv_out = dalloc<bf16>(rows * 3 * HDs);
    b.ks_g1 = dalloc<bf16>(rows * HDs);
    b.ks_g2 = dalloc<bf16>(rows * HDs);
    b.ks_core = dalloc<bf16>(rows * HDs);
    b.ks_core_n = dalloc<bf16>(rows * HDs);
    b.ks_out = dalloc<bf16>(rows * H);
    b.ks_scratch = dalloc<float>(k::kda_chunk_scratch_floats(b.ks_chunk_cap, ks_heads_));
    const size_t lslots = (size_t)b.ks_seq_cap + b.ks_snap_cap, D = cfg_.kda_head_dim;
    b.ks_state = dalloc<float>(lslots * HDs * D);
    b.ks_conv = dalloc<bf16>(lslots * 3 * HDs * (cfg_.kda_conv - 1));
    b.ks_cu = dalloc<int>(b.ks_seq_cap + 1);
    b.ks_slots = dalloc<int>(b.ks_seq_cap);
    b.ks_has = dalloc<int>(b.ks_seq_cap);
    b.ks_seq_chunks = dalloc<int>(b.ks_seq_cap + 1);
    b.ks_chunks = dalloc<int2>(b.ks_chunk_cap);
    b.ks_snaps = dalloc<k::KdaSnap>(b.ks_snap_cap);
    b.ks_xg = dalloc<k::KdaXfer>(b.ks_seq_cap);
    b.ks_xs = dalloc<k::KdaXfer>(b.ks_seq_cap + b.ks_snap_cap);
    std::vector<int> iota(b.ks_seq_cap);
    for (int i = 0; i < b.ks_seq_cap; ++i) iota[i] = i;
    CUDA_CHECK(cudaMemcpy(b.ks_slots, iota.data(), iota.size() * sizeof(int), cudaMemcpyHostToDevice));
  }
  if (pc_.adp && rc.dp > 1 && adp_idx_split_min() > 0) {  // attention DP, indexer split
    b.is_rows_cap = is_rows_cap(rc);
    b.is_pages_cap = is_pages_cap(rc);
    b.is_seq_cap = kIsSeqCap;
    b.is_wrows_cap = (int)T;
    b.is_pool = dalloc<bf16>((size_t)b.is_pages_cap * k::kPoolsPerPage * k::kIdxDim);
    b.is_q = dalloc<bf16>((size_t)b.is_rows_cap * cfg_.idx_heads * cfg_.idx_head_dim);
    b.is_w = dalloc<float>(T * cfg_.idx_heads);
    b.is_sel = dalloc<int>((size_t)b.is_rows_cap * k::kSelPools);
    b.is_tiles = dalloc<int2>(b.is_rows_cap);
    b.is_pos = dalloc<int>(b.is_rows_cap);
    b.is_slot = dalloc<int>(b.is_rows_cap);
    b.is_stage = dalloc<int4>(b.is_seq_cap);
    const size_t nbt = (size_t)b.is_pages_cap + rc.max_blocks_per_seq;
    b.is_bt = dalloc<int>(nbt);
    std::vector<int> iota(nbt);
    for (size_t i = 0; i < nbt; ++i) iota[i] = (int)i;
    CUDA_CHECK(cudaMemcpy(b.is_bt, iota.data(), nbt * sizeof(int), cudaMemcpyHostToDevice));
    if (adp_mla_split()) {
      b.ms_pages_cap = ms_pages_cap(rc);
      b.is_lat = dalloc<bf16>((size_t)b.ms_pages_cap * k::kMlaBlock * k::kLatent);
      b.is_qr = dalloc<bf16>((size_t)b.is_rows_cap * cfg_.q_lora);
      b.is_out = dalloc<bf16>((size_t)b.is_rows_cap * cfg_.hidden);
      if (adp_ms_prebcast() && rc.dp <= 4) {  // (the push stores into at most 3 other ranks)
        const int nm = cfg_.num_mla_layers();
        for (int mi = 0; mi < nm; ++mi) {
          b.ms_pool_l.push_back(dalloc<bf16>((size_t)b.is_pages_cap * k::kPoolsPerPage * k::kIdxDim));
          b.ms_lat_l.push_back(dalloc<bf16>((size_t)b.ms_pages_cap * k::kMlaBlock * k::kLatent));
        }
        b.ms_pre = dalloc<int4>(b.is_seq_cap);
        b.ms_tail = dalloc<int4>(b.is_seq_cap);
        ms_flags_ = dalloc<uint32_t>(2 * nm);  // (the pre-copies' flags, then the tails')
        CUDA_CHECK(cudaMemset(ms_flags_, 0, 2 * nm * sizeof(uint32_t)));
        g_ms_peers.pool[pc_.rank] = b.ms_pool_l;
        g_ms_peers.lat[pc_.rank] = b.ms_lat_l;
        g_ms_peers.flags[pc_.rank] = ms_flags_;
        CUDA_CHECK(cudaStreamCreateWithFlags(&ms_stream_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_ms_up_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_ms_lay_, cudaEventDisableTiming));
        if (env_int("GLM_ADP_MS_WARM", 1)) {
          CUDA_CHECK(cudaMemset(b.ms_tail, 0, sizeof(int4)));
          k::ms_warm(b.ms_tail, ms_flags_, ms_stream_);
          CUDA_CHECK(cudaStreamSynchronize(ms_stream_));
        }
        ev_ms_.resize(nm);
        for (auto& e : ev_ms_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
      }
    }
    // the splits' point-to-point connections now (every rank allocates at once), not lazily in the
    // first split step (~40 ms there)
    int* one = b.is_slot;
    NCCL_CHECK(ncclGroupStart());
    for (int r = 0; r < rc.dp; ++r) {
      if (r == pc_.rank) continue;
      NCCL_CHECK(ncclSend(one, 1, ncclInt32, r, comm_, stream_));
      NCCL_CHECK(ncclRecv(one + 1 + r, 1, ncclInt32, r, comm_, stream_));
    }
    NCCL_CHECK(ncclGroupEnd());
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (adp_idx_split_check()) {
      b.is_ref_tiles = dalloc<int2>(T + 1);  // (the last: one-row re-scores of mismatched rows)
      b.is_ref_sel = dalloc<int>((T + 8) * k::kSelPools);
      b.is_ref_out = dalloc<bf16>(T * H);
    }
  }
  b.attn_tiles = dalloc<int2>(T);
  b.idx_tiles = dalloc<int2>(T);
  {
    b.max_unit_tiles = (int)Bm + 1;
    std::vector<int2> unit(b.max_unit_tiles);
    for (int i = 0; i < b.max_unit_tiles; ++i) unit[i] = make_int2(i, 1);
    b.unit_tiles = dalloc<int2>(unit.size());
    CUDA_CHECK(cudaMemcpy(b.unit_tiles, unit.data(), unit.size() * sizeof(int2),
                          cudaMemcpyHostToDevice));
    for (int i = 0; i < b.max_unit_tiles; ++i) unit[i] = make_int2(4 * i, 4);
    b.dec_tiles = dalloc<int2>(unit.size());
    CUDA_CHECK(cudaMemcpy(b.dec_tiles, unit.data(), unit.size() * sizeof(int2),
                          cudaMemcpyHostToDevice));
  }
  b.kg_step = dalloc<bf16>(T * k::kKgRow);
  b.score_stride = 0;
  // split-KV partials: sparse_mla_splits keeps T * nsplit <= 2 * SMs
  // (attention DP: 64 local heads = 4 CTAs per token; 4 x SMs of partials and budget, GLM_ATTN_SPLIT_WS_MULT)
  b.attn_ws_blocks = std::max(attn_ws_ctas_, 4 * sm_count_);
  b.attn_ws = dalloc<float>(k::sparse_mla_ws_floats(b.attn_ws_blocks, 2, 16) / 2);
  b.num_attn_tiles = 0;
  // MLA
  const size_t Hm = Hl_mla_;
  b.qkva = dalloc<bf16>(T * (cfg_.q_lora + cfg_.kv_lora));
  b.q_resid = dalloc<bf16>(T * cfg_.q_lora);
  b.latent = dalloc<bf16>(T * cfg_.kv_lora);
  b.kgw = dalloc<float>(T * (2 * cfg_.idx_head_dim + cfg_.idx_heads));
  b.q_idx = dalloc<bf16>(T * cfg_.idx_heads * cfg_.idx_head_dim);
  b.sel = dalloc<int>((T + 8) * k::kSelPools);  // (split indexer: all-gather of 4 ceil(T / 4) rows)
  b.selk_cnt = dalloc<unsigned>(2 * (size_t)(cfg_.num_mla_layers() + 2));
  CUDA_CHECK(cudaMemset(b.selk_cnt, 0, 2 * (size_t)(cfg_.num_mla_layers() + 2) * sizeof(unsigned)));
  b.head_rdy = dalloc<unsigned>(1);
  CUDA_CHECK(cudaMemset(b.head_rdy, 0, sizeof(unsigned)));
  b.idx_split = 0;
  b.max_pools = rc.max_seq_len / k::kKpool + 1;
  b.score_rows = (int)std::max<size_t>(
      1, std::min<size_t>(T, kScoreBudget / ((size_t)b.max_pools * sizeof(float))));
  b.scores_bytes = std::max((size_t)b.score_rows * b.max_pools * sizeof(float),
                            fmla_ws_bytes(T, (int)Hm, rc.max_batch));
  b.scores = dalloc<float>(cdiv(b.scores_bytes, sizeof(float)));
  b.q = dalloc<bf16>(T * Hm * cfg_.qk_nope);
  b.q_lat = dalloc<bf16>(T * Hm * cfg_.kv_lora);
  b.o_lat = dalloc<bf16>(T * Hm * cfg_.kv_lora);
  b.o = dalloc<bf16>(T * Hm * cfg_.v_head);
  b.qrq = dalloc<fp8>(T * cfg_.q_lora);
  b.qrs = dalloc<float>(T * cfg_.q_lora / 128);
  b.oq = dalloc<fp8>(T * Hm * cfg_.v_head);
  b.os = dalloc<float>(T * Hm * cfg_.v_head / 128);
  // MLP / MoE
  const size_t Ild = cfg_.inter / pc_.attn_tp(), Il = cfg_.moe_inter / pc_.moe_tp;
  const size_t R = T * (cfg_.top_k + 1);  // routed slots + the shared expert
  // expert-side rows (pairs of the tokens one expert pass takes): attention DP runs the experts
  // over all ranks' real tokens of a step at once, up to 2 x max_num_tokens (moe_dp)
  const size_t Rx = pc_.adp ? 2 * R : R;
  b.gu = dalloc<bf16>(T * 2 * Ild);
  b.hq = dalloc<fp8>(std::max(T * Ild, Rx * Il));
  b.hs = dalloc<float>(std::max(T * Ild, Rx * Il) / 128);
  b.router_logits = dalloc<float>(T * cfg_.n_experts);
  b.topk_ids = dalloc<int>(R);
  b.topk_w = dalloc<float>(R);
  b.pair_pos = dalloc<int>(Rx);
  b.counts = dalloc<int>(cfg_.n_experts + 1);
  b.offsets = dalloc<int>(cfg_.n_experts + 2);
  b.active = dalloc<int>(cfg_.n_experts + 1 + Rx);
  b.row_src = dalloc<int>(Rx);
  b.num_active = dalloc<int>(1);
  {  // (the FP8 and the NVFP4 / BF16 fused kernels' counters)
    const size_t nc = 2 + k::kMoeFusedMaxItems;
    b.mf_ctr = dalloc<int>(nc);
    CUDA_CHECK(cudaMemset(b.mf_ctr, 0, nc * sizeof(int)));
    b.mf4_ctr = dalloc<int>(k::kMoeFp4CtrAlloc);
    CUDA_CHECK(cudaMemset(b.mf4_ctr, 0, k::kMoeFp4CtrAlloc * sizeof(int)));
    const size_t nh = (size_t)cfg_.num_layers * k::kMoeFp4HistStride;  // (rows by layer index)
    b.moe_hist = dalloc<int>(nh);
    CUDA_CHECK(cudaMemset(b.moe_hist, 0, nh * sizeof(int)));
  }
  {
    const size_t rows = kSplitKRows;
    const size_t maxN = std::max({(size_t)2 * Ild, (size_t)H, (size_t)(cfg_.q_lora + cfg_.kv_lora),
                                  (size_t)Hm * cfg_.qk_nope, (size_t)2 * Il});
    b.sg_ws = dalloc<float>(rows * maxN);
    b.sg_ws_floats = rows * maxN;
    CUDA_CHECK(cudaMemset(b.sg_ws, 0, rows * maxN * sizeof(float)));
    const size_t nctr = (size_t)(cfg_.n_experts + 1) * k::kFp8SmallMaxMTiles * cdiv(maxN, 128);
    b.sg_counters = dalloc<int>(nctr);
    CUDA_CHECK(cudaMemset(b.sg_counters, 0, nctr * sizeof(int)));
  }
  b.bs_ws = dalloc<float>(kBf16SmallWs);
  b.bs_counters = dalloc<int>(kBf16SmallCounters);
  CUDA_CHECK(cudaMemset(b.bs_counters, 0, kBf16SmallCounters * sizeof(int)));
  b.xp = dalloc<fp8>(moe_fp8_ ? Rx * H : 1);
  b.sp = dalloc<float>(moe_fp8_ ? Rx * H / 128 : 1);
  b.h13 = dalloc<bf16>(Rx * 2 * Il);
  b.y = dalloc<bf16>(Rx * H);
  {
    const size_t Gp = 128 * (size_t)(cfg_.n_experts + 1);  // per-group padding of scale rows
    const bool f4 = moe_fp4_ || mlp_fp4_;
    b.x4 = f4 ? dalloc<uint8_t>(T * H / 2) : nullptr;
    b.x4s = f4 ? dalloc<uint8_t>(k::nvfp4_sf_bytes((int)T, (int)H)) : nullptr;
    b.x4sw = f4 ? dalloc<uint8_t>(k::nvfp4_sf_bytes((int)T, (int)H)) : nullptr;
    b.h4 = mlp_fp4_ ? dalloc<uint8_t>(T * Ild / 2) : nullptr;
    b.h4s = mlp_fp4_ ? dalloc<uint8_t>(k::nvfp4_sf_bytes((int)T, (int)Ild)) : nullptr;
    b.xp4 = moe_fp4_ ? dalloc<uint8_t>(Rx * H / 2) : nullptr;
    b.sfp4 = moe_fp4_ ? dalloc<uint8_t>((Rx + Gp) * H / 16) : nullptr;
    b.hq4 = moe_fp4_ ? dalloc<uint8_t>((Rx + 128) * Il / 2) : nullptr;
    b.hs4 = moe_fp4_ ? dalloc<uint8_t>((Rx + Gp) * Il / 16) : nullptr;
    b.hsa4 = moe_fp4_ ? dalloc<uint8_t>((size_t)(cfg_.n_experts + 1) * k::nvfp4_sf_bytes(128, (int)Il))
                      : nullptr;
    b.pad = dalloc<int>(cfg_.n_experts + 2);
    b.x4_rows = (int)T;
    b.h4_rows = (int)Rx + 128;
    b.xp4_rows = (int)Rx;
    // the fused prefill kernel (moe_fp4_prefill): hidden-row scales per work item ([kMoePfHsRows, Il]
    // layout) for the steps it takes (moe_pf_max_tokens), at most its counters' kMoePfMaxItems (a
    // larger step takes the grouped GEMMs)
    const size_t Rpf = std::min(Rx, moe_pf_max_tokens(cfg_.n_experts, cfg_.top_k) * (cfg_.top_k + 1));
    b.hsa_pf_items = moe_fp4_ && Rpf > 0 ? std::min(k::kMoePfMaxItems,
                                                    k::moe_fp4_prefill_items((int)Rpf, cfg_.n_experts + 1))
                                         : 0;
    b.hsa_pf = b.hsa_pf_items > 0
                   ? dalloc<uint8_t>((size_t)b.hsa_pf_items * k::nvfp4_sf_bytes(k::kMoePfHsRows, (int)Il))
                   : nullptr;
    b.pf_ctr = moe_fp4_ ? dalloc<int>(k::kMoePfCtrSize) : nullptr;
    if (b.pf_ctr) CUDA_CHECK(cudaMemset(b.pf_ctr, 0, k::kMoePfCtrSize * sizeof(int)));
    b.xp16 = moe_bf16_ ? dalloc<bf16>(Rx * H) : nullptr;
    b.h16 = moe_bf16_ ? dalloc<bf16>(Rx * Il) : nullptr;
    b.h16_rows = (int)Rx;
    const bool sep = moe_fp4_ || moe_bf16_;
    const size_t Ils = cfg_.moe_inter / pc_.attn_tp();
    b.sh_gu = sep ? dalloc<bf16>(T * 2 * Ils) : nullptr;
    b.sh_h = sep ? dalloc<bf16>(T * Ils) : nullptr;
    b.sh_out = sep && pc_.adp ? dalloc<bf16>(T * H) : nullptr;
    // (the fused kernels' split-K partials: tall Ils / 64 x 4 parts x 128 rows x 128 tokens, wide
    // Ils / 128 x 8 parts x 128 tokens x 256 columns)
    b.sh_part = sep ? dalloc<float>(std::max(Ils / 64 * k::kMoeFp4ShSplit * 128,
                                             Ils / 128 * k::kMoeFp4WideSplit * 256) *
                                    k::kMoeFp4MaxTokens)
                    : nullptr;
  }
  if (pc_.adp) {
    const size_t G = (size_t)rc.dp * T, K1 = cfg_.top_k + 1;  // gathered tokens
    // activation and scale rows of the largest format present (FP8, NVFP4 or BF16)
    const size_t z = 0;
    const size_t qb = std::max({moe_fp8_ ? (size_t)H : z, moe_fp4_ ? (size_t)H / 2 : z,
                                moe_bf16_ ? (size_t)2 * H : z});
    const size_t sb = std::max({moe_fp8_ ? (size_t)H / 32 : z, moe_fp4_ ? (size_t)H / 16 : z,
                                (size_t)4});
    b.g_xq = reinterpret_cast<fp8*>(dalloc<uint8_t>(G * qb));
    // (NVFP4 scales in the CUTLASS layout: rows padded to 128)
    b.g_xs = reinterpret_cast<float*>(dalloc<uint8_t>((G + 128) * sb));
    b.g_ids = dalloc<int>(G * K1);
    b.g_w = dalloc<float>(G * K1);
    const size_t rb = dp_row_bytes_max();
    b.dp_send = dalloc<uint8_t>(T * rb);
    b.dp_recv = dalloc<uint8_t>(G * rb);
    b.moe_partial = dalloc<bf16>(G * H);
  } else {
    b.g_xq = nullptr;
    b.g_xs = b.g_w = nullptr;
    b.g_ids = nullptr;
    b.dp_send = b.dp_recv = nullptr;
    b.moe_partial = nullptr;
  }
  // MTP
  if (mtp_) {
    b.hfin = dalloc<bf16>(T * H);
    b.eh_in = dalloc<bf16>(T * 2 * H);
    b.mtp_h = dalloc<bf16>(T * H);
    b.mtp_ids = dalloc<int>(T);
    b.mtp_src = dalloc<int>(T);
    b.draft_keys = dalloc<unsigned long long>(Smax);
    b.draft_keys2 = dalloc<unsigned long long>(Bs);
    b.spec_row0 = dalloc<int>(Bs);
    b.spec_nrows = dalloc<int>(Bs);
    b.accepted = dalloc<int>(Bs);
    b.drafts = dalloc<int>(Bs * mtp_n_);
    b.next_ids = dalloc<int>(Bs);
    b.next_pos = dalloc<int>(Bs * std::max(1, mtp_n_ - 1));  // (GLM_MTP_HOP: every chained pass's positions)
    b.next_slot = dalloc<int>(Bs);
    b.mtp_sel = dalloc<int>((size_t)Bs * k::kSelPools);
    b.mtp_vis = dalloc<int>(Bs);
    b.next_hidden = dalloc<bf16>(Bs * H);
    b.mtp_g = dalloc<bf16>(Bs * H);
    b.mtp_xp = dalloc<bf16>(Bs * H);
    b.mtp_hp = dalloc<bf16>(Bs * H);
    b.mtp_xqp = dalloc<fp8>(Bs * H);
    b.mtp_xsp = dalloc<float>(Bs * (H / 128));
    b.mtp_slotp = dalloc<int>(Bs);
    CUDA_CHECK(cudaMallocHost(&b.h_drafts, Bs * mtp_n_ * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&b.h_accepted, Bs * sizeof(int)));
  } else {
    b.hfin = b.eh_in = b.mtp_h = b.next_hidden = b.mtp_g = nullptr;
    b.mtp_xp = b.mtp_hp = nullptr;
    b.mtp_xqp = nullptr;
    b.mtp_xsp = nullptr;
    b.mtp_slotp = nullptr;
    b.mtp_ids = b.mtp_src = b.spec_row0 = b.spec_nrows = b.accepted = b.drafts = nullptr;
    b.next_ids = b.next_pos = b.next_slot = nullptr;
    b.mtp_sel = b.mtp_vis = nullptr;
    b.draft_keys = b.draft_keys2 = nullptr;
    b.h_drafts = b.h_accepted = nullptr;
  }
  // head
  const size_t Vl = cfg_.vocab / pc_.attn_tp();
  b.last_streams = mtp_ ? nullptr : dalloc<bf16>(Smax * cfg_.hc_mult * H);
  b.head = dalloc<bf16>(Smax * H);
  b.logits_local = dalloc<float>(Smax * Vl);
  b.logits_all = pc_.attn_tp() > 1 ? dalloc<float>(Smax * Vl * pc_.attn_tp()) : b.logits_local;
  if (pc_.adp) {
    b.g_head = dalloc<bf16>((size_t)rc.dp * Smax * H);
    b.g_keys = dalloc<unsigned long long>((size_t)rc.dp * Smax);
    b.g_params = dalloc<k::SampleParams>((size_t)rc.dp * Smax);
  } else {
    b.g_head = nullptr;
    b.g_keys = nullptr;
    b.g_params = nullptr;
  }
  b.out_tokens = dalloc<int>(Smax);
  b.sample_keys = dalloc<unsigned long long>(Smax);
  b.head_scratch = dalloc<uint8_t>(k::head_keys_scratch_bytes());
  CUDA_CHECK(cudaMemset(b.head_scratch, 0, k::head_keys_scratch_bytes()));
  b.out_lp = dalloc<float>(Smax * (1 + k::kMaxLogprobs));
  // min_tokens bans: room for kBanIdsPerRow ids on every sampled row (this rank's rows; with attention DP also all
  // ranks' rows); a step with more grows the buffer (upload_metadata)
  grow_bans(ban_dev_, ban_cap_, Smax * kBanIdsPerRow * 2);
  if (pc_.adp) grow_bans(dp_ban_dev_, dp_ban_cap_, (size_t)rc.dp * Smax * kBanIdsPerRow * 2);
  b.out_lp_ids = dalloc<int>(Smax * k::kMaxLogprobs);
  b.fp8_ws = dalloc<uint8_t>(kFp8GemmWorkspace);
  CUDA_CHECK(cudaMallocHost(&b.h_tokens, Smax * sizeof(int)));
  CUDA_CHECK(cudaMallocHost(&b.h_lp, Smax * (1 + k::kMaxLogprobs) * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&b.h_lp_ids, Smax * k::kMaxLogprobs * sizeof(int)));
  pk_on_ = env_int("GLM_PACK_UPLOAD", 1) != 0;
  pub_on_ = env_int("GLM_PACK_OUTPUT", 1) != 0;
  if (pk_on_) {  // (a step that does not fit falls back to plain copies for the rest)
    pk_cap_ = (size_t)env_int("GLM_PACK_UPLOAD_MB", 8) << 20;
    CUDA_CHECK(cudaMallocHost((void**)&pk_host_, pk_cap_));
    pk_stage_ = dalloc<unsigned char>(pk_cap_);
  }
  if (pub_on_) {
    const size_t n = Smax + (mtp_ ? Bs * mtp_n_ + Bs : 0);
    CUDA_CHECK(cudaHostAlloc((void**)&pub_host_, n * sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&pub_dev_, pub_host_, 0));
  }
  const int G = cfg_.n_experts / pc_.moe_ep + 1;  // local routed experts + the shared expert
  if (moe_fp8_) {
    moe_g1_ = std::make_unique<k::MoeGroupedGemm>(G, 2 * Il, H, R, device_);
    moe_g2_ = std::make_unique<k::MoeGroupedGemm>(G, H, Il, R, device_);
  }
  if (moe_fp4_) {  // groups: the routed experts only (the shared expert is separate)
    fp4_g1_ = std::make_unique<k::Nvfp4GroupedGemm>(G - 1, 2 * Il, H, device_);
    fp4_g2_ = std::make_unique<k::Nvfp4GroupedGemm>(G - 1, H, Il, device_);
  }
  if (moe_bf16_) {
    bf_g1_ = std::make_unique<k::Bf16GroupedGemm>(G - 1, 2 * Il, H, device_);
    bf_g2_ = std::make_unique<k::Bf16GroupedGemm>(G - 1, H, Il, device_);
  }
  if (mtp_moe_tp_ && w_.mtp.present) {  // (the tensor-parallel MTP experts: all of them, a slice each)
    const MoeW& M = w_.mtp.moe;
    if (M.fmt == WFmt::kNvfp4) {
      fp4_g1m_ = std::make_unique<k::Nvfp4GroupedGemm>(M.local.n, 2 * M.inter_local, H, device_);
      fp4_g2m_ = std::make_unique<k::Nvfp4GroupedGemm>(M.local.n, H, M.inter_local, device_);
    } else if (M.fmt == WFmt::kBf16) {
      bf_g1m_ = std::make_unique<k::Bf16GroupedGemm>(M.local.n, 2 * M.inter_local, H, device_);
      bf_g2m_ = std::make_unique<k::Bf16GroupedGemm>(M.local.n, H, M.inter_local, device_);
    }
  }
  // caches
  const size_t D = cfg_.kda_head_dim, slots = rc.max_batch + 1;
  snap_base_ = (int)slots;
  const size_t all_slots = slots + rc.num_snapshots;
  kda_state_ls_ = all_slots * Hl_kda_ * D * D;
  kda_conv_ls_ = all_slots * 3 * HDk * (cfg_.kda_conv - 1);
  float* state_all = dalloc<float>(kda_state_ls_ * cfg_.num_kda_layers());
  bf16* conv_all = dalloc<bf16>(kda_conv_ls_ * cfg_.num_kda_layers());
  for (int i = 0; i < cfg_.num_kda_layers(); ++i) {
    kda_state_.push_back(state_all + i * kda_state_ls_);
    kda_conv_.push_back(conv_all + i * kda_conv_ls_);
    if (mtp_) {
      kda_rec_.push_back(dalloc<float>(slots * mtp_n_ * Hl_kda_ * k::kKdaRec));
      kda_crec_.push_back(dalloc<bf16>(slots * mtp_n_ * 3 * HDk));
    } else {
      kda_rec_.push_back(nullptr);
      kda_crec_.push_back(nullptr);
    }
  }
  // (LP: the two Lamport copies, all sentinel; an even number of KDA layers, so that the copies alternate across steps too)
  if (cfg_.num_kda_layers() > 0 && cfg_.num_kda_layers() % 2 == 0) {
    kda_lp_ = dalloc<bf16>(2 * 4 * (size_t)N_in_);
    CUDA_CHECK(cudaMemset(kda_lp_, 0xff, 2 * 4 * (size_t)N_in_ * sizeof(bf16)));
  }
  const size_t rows = (size_t)(rc.num_pages + 1) * k::kMlaBlock;
  for (int i = 0; i < cfg_.num_mla_layers() + (mtp_ ? 1 : 0); ++i) {
    mla_latent_.push_back(dalloc<bf16>(rows * k::kLatent));
    mla_pool_.push_back(dalloc<bf16>((size_t)(rc.num_pages + 1) * k::kPoolsPerPage * k::kIdxDim));
    mla_kg_ring_.push_back(dalloc<bf16>(slots * k::kKgRing * k::kKgRow));
  }
  CUDA_CHECK(cudaDeviceSynchronize());
}

// indexer / MLA split: the owner takes part 0 (the rows right after its decode rows), the other
// ranks parts 1.. in rank order
int ModelRunner::is_part(int r) const {
  const int o = b_->is_owner;
  return r == o ? 0 : (r < o ? r + 1 : r);
}

void ModelRunner::up_bytes(void* dst, const void* src, size_t bytes) {
  if (bytes == 0) return;
  if (pk_on_ && bytes % 4 == 0) {
    const size_t off = (pk_used_ + 15) & ~(size_t)15, words = bytes / 4;
    const size_t items = pk_items_.size() + (words + k::kPackItemWords - 1) / k::kPackItemWords;
    if (((off + bytes + 15) & ~(size_t)15) + items * sizeof(k::PackItem) <= pk_cap_) {  // (+ the item list)
      memcpy(pk_host_ + off, src, bytes);
      for (size_t w = 0; w < words; w += k::kPackItemWords)
        pk_items_.push_back({(unsigned long long)((char*)dst + w * 4), (unsigned int)(off + w * 4),
                             (unsigned int)std::min<size_t>(k::kPackItemWords, words - w)});
      pk_used_ = off + bytes;
      return;
    }
  }
  pk_flush();  // what is packed goes first: uploads to the same buffer keep their order
  CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_));
}

// the item list after the packed data, one DMA of both, one scatter kernel. The step's next flush
// (only when the buffer filled up) packs after this one's DMA source: the stream sync at the end of
// forward() is what frees the buffer for the next step.
void ModelRunner::pk_flush() {
  if (pk_items_.empty()) return;
  const size_t ioff = (pk_used_ + 15) & ~(size_t)15, ib = pk_items_.size() * sizeof(k::PackItem);
  memcpy(pk_host_ + ioff, pk_items_.data(), ib);
  CUDA_CHECK(cudaMemcpyAsync(pk_stage_ + pk_start_, pk_host_ + pk_start_, ioff + ib - pk_start_,
                             cudaMemcpyHostToDevice, stream_));
  k::pack_scatter(reinterpret_cast<const k::PackItem*>(pk_stage_ + ioff), (int)pk_items_.size(), pk_stage_,
                  stream_);
  pk_items_.clear();
  pk_used_ = pk_start_ = ioff + ib;
}

void ModelRunner::upload_metadata(const StepInput& in) {
  ++ms_step_;
  ms_skip_pre_ = false;
  ms_cand_ = MsSeq{};
  Buffers& b = *b_;
  auto up = [&](int* dst, const std::vector<int>& v) { up_bytes(dst, v.data(), v.size() * sizeof(int)); };
  up(b.ids, in.token_ids);
  up(b.positions, in.positions);
  up(b.token_slot, in.token_slot);
  up(b.cu_seqlens, in.cu_seqlens);
  up(b.slots, in.slots);
  up(b.kda_slots, in.kda_slots.empty() ? in.slots : in.kda_slots);
  if (!in.kda_replay.empty()) up(b.kda_replay, in.kda_replay);
  up(b.has_state, in.has_state);
  up(b.sample_idx, in.sample_idx);
  // min_tokens bans (eager steps only: a captured graph would not see them)
  auto up_bans = [&](int*& dev, size_t& cap, int& n, const std::vector<int>& v) {
    n = (int)(v.size() / 2);
    if (n == 0) return;
    CHECK(!in.use_graph, "min_tokens bans in a CUDA-graph step");
    grow_bans(dev, cap, v.size());
    up(dev, v);
  };
  up_bans(ban_dev_, ban_cap_, ban_n_, in.bans);
  if (pc_.adp)
    up_bans(dp_ban_dev_, dp_ban_cap_, dp_ban_n_, in.dp_bans);
  else
    dp_ban_n_ = 0;
  if (mtp_) {
    up(b.mtp_ids, in.mtp_ids);
    up(b.mtp_src, in.mtp_src);
    up(b.spec_row0, in.spec_row0);
    up(b.spec_nrows, in.spec_nrows);
  }
  for (const auto& u : in.bt_updates)
    up_bytes(b.block_tables + (size_t)u.slot * rc_.max_blocks_per_seq + u.start, u.pages.data(),
             u.pages.size() * sizeof(int));
  // indexer query tiles: every sequence in tiles of <= 8 consecutive tokens (a decode step's
  // tiles depend on its batch and tokens per sequence only, as CUDA graphs need). Prefill-sized
  // eager steps split the selection over the attention-TP ranks (every rank would otherwise score
  // and select all of the step's tokens): tiles also end at multiples of ceil(T / tp)
  static const int idx_split_min = [] {
    const char* e = getenv("GLM_IDX_SPLIT_MIN_T");
    return e ? atoi(e) : 1024;
  }();
  const int T = (int)in.token_ids.size(), ntp = pc_.attn_tp();
  b.idx_split = (ntp > 1 && !in.use_graph && idx_split_min > 0 && T >= idx_split_min)
                    ? (int)cdiv(T, ntp) : 0;
  // attention DP, indexer split: the rank with the most prefill tokens (the owner) when it holds
  // enough of them and some of its rows need a selection; part r = its prefill rows [r C, r C + C)
  // (relative to its first prefill row), selected by rank r. The decision uses only what every rank
  // knows of every rank's prefill sequences (dp_pf_*), so all ranks agree.
  is_on_ = false;
  ms_on_ = false;
  b.is_owner = -1;
  if (b.is_rows_cap > 0 && pc_.adp && !in.use_graph && (int)in.dp_pf_tokens.size() == rc_.dp &&
      in.dp_pf_pos0.size() == in.dp_pf_len.size()) {
    const int dp = rc_.dp;
    int P = 0, o = 0;
    for (int r = 0; r < dp; ++r) {
      P += in.dp_pf_tokens[r];
      if (in.dp_pf_tokens[r] > in.dp_pf_tokens[o]) o = r;
    }
    const int Po = in.dp_pf_tokens[o], C = (int)cdiv(Po, dp);
    int s0 = -1, ns = 0, end_max = 0, pages = 0;
    for (int i = 0; i < (int)in.dp_pf_rank.size(); ++i)
      if (in.dp_pf_rank[i] == o) {
        if (s0 < 0) s0 = i;
        ++ns;
        const int end = in.dp_pf_pos0[i] + in.dp_pf_len[i];
        end_max = std::max(end_max, end);
        pages += (int)cdiv(end, k::kMlaBlock);
      }
    const bool need = (end_max + 2 * mtp_n_) / k::kKpool > k::kSelPools;
    if (Po >= adp_idx_split_min() && 100LL * Po >= (long long)adp_idx_split_frac() * P && need &&
        ns <= b.is_seq_cap && pages <= b.is_pages_cap && C <= b.is_rows_cap &&
        Po <= b.is_wrows_cap) {
      is_on_ = true;
      b.is_owner = o;
      const int me = pc_.rank, lo = std::min(Po, is_part(me) * C), hi = std::min(Po, lo + C);
      b.is_row0 = in.dp_pf_row0[o];
      b.is_P = Po;
      b.is_C = C;
      b.is_nseq = ns;
      b.is_pages = pages;
      b.is_stride = std::min(b.max_pools, (int)cdiv(end_max + 2 * mtp_n_, k::kKpool) + 8);
      ms_on_ = b.is_lat && pages <= b.ms_pages_cap && k::sparse_mla_fmla_on(Hl_mla_);
      static const bool log = env_int("GLM_ADP_IDX_SPLIT_LOG", 0) != 0;
      if (log && me == 0)
        fprintf(stderr, "ADP_SPLIT owner %d rows %d of %d prefill, part %d, %d sequences, %d pages, ctx %d%s\n",
                o, Po, P, C, ns, pages, end_max, ms_on_ ? ", MLA split" : "");
      b.h_is_stage.clear();
      b.h_is_tiles.clear();
      b.h_is_pos.clear();
      b.h_is_slot.clear();
      b.h_ms_pre.clear();
      b.h_ms_tail.clear();
      b.h_ms_reg.clear();
      b.ms_pre_max = b.ms_tail_max = 0;
      for (int j = 0, row = 0, base = 0; j < ns; ++j) {
        const int i = s0 + j, len = in.dp_pf_len[i], pos0 = in.dp_pf_pos0[i];
        const int np = (int)cdiv(pos0 + len, k::kMlaBlock);
        const int p0 = std::min(np, pos0 / k::kMlaBlock);  // (pages before it hold only cached rows)
        b.h_ms_reg.push_back(make_int3(base, p0, np));
        b.ms_pre_max = std::max(b.ms_pre_max, p0);
        b.ms_tail_max = std::max(b.ms_tail_max, np - p0);
        if (me == o) {  // the owner's j-th prefill sequence: its block-table row
          const int lseq = in.num_decode + j;
          CHECK(lseq + 1 < (int)in.cu_seqlens.size() &&
                    in.cu_seqlens[lseq + 1] - in.cu_seqlens[lseq] == len,
                "attention DP indexer split: prefill sequences disagree");
          const int slot = in.token_slot[in.cu_seqlens[lseq]];
          b.h_is_stage.push_back(make_int4(slot, np, base, 0));
          b.h_ms_pre.push_back(make_int4(slot, 0, p0, base));
          b.h_ms_tail.push_back(make_int4(slot, p0, np, base));
          if (ns == 1) ms_cand_ = MsSeq{ms_step_, slot, pos0, pos0 + len, p0, np};
        }
        // this rank's part rows of the sequence: tiles of <= 8 tokens (relative to the part)
        for (int t = std::max(row, lo), e = std::min(row + len, hi); t < e;) {
          const int n = std::min(8, e - t);
          b.h_is_tiles.push_back(make_int2(t - lo, n));
          for (int q = t; q < t + n; ++q) {
            b.h_is_pos.push_back(pos0 + (q - row));
            b.h_is_slot.push_back(base);  // (block table: iota with row stride 1)
          }
          t += n;
        }
        row += len;
        base += np;
      }
      auto upv = [&](auto* dst, const auto& v) { up_bytes(dst, v.data(), v.size() * sizeof(v[0])); };
      if (me == o) {
        upv(b.is_stage, b.h_is_stage);
        if (b.ms_pre) {
          upv(b.ms_pre, b.h_ms_pre);
          upv(b.ms_tail, b.h_ms_tail);
        }
        if (b.is_ref_tiles) {  // the unsplit tiles of its prefill rows (step rows)
          b.h_is_ref_tiles.clear();
          b.h_is_ref_pos.clear();
          for (int j = 0; j < ns; ++j) {
            const int lseq = in.num_decode + j;
            for (int t = in.cu_seqlens[lseq], e = in.cu_seqlens[lseq + 1]; t < e;) {
              const int nt = std::min(8, e - t);
              b.h_is_ref_tiles.push_back(make_int2(t, nt));
              t += nt;
            }
          }
          for (int t = b.is_row0; t < b.is_row0 + Po; ++t) b.h_is_ref_pos.push_back(in.positions[t]);
          upv(b.is_ref_tiles, b.h_is_ref_tiles);
        }
      } else {
        upv(b.is_tiles, b.h_is_tiles);
        upv(b.is_pos, b.h_is_pos);
        upv(b.is_slot, b.h_is_slot);
      }
    }
  }
  b.h_idx_tiles.clear();
  // (indexer split, the owner: of its prefill rows only its own part, the part's tiles)
  const bool is_own = is_on_ && pc_.rank == b.is_owner;
  for (size_t i = 0; i + 1 < in.cu_seqlens.size(); ++i)
    for (int t = in.cu_seqlens[i], e = in.cu_seqlens[i + 1]; t < e;) {
      if (is_own && t >= b.is_row0) {
        const int lo = b.is_row0 + std::min(b.is_P, is_part(pc_.rank) * b.is_C),
                  hi = b.is_row0 + std::min(b.is_P, is_part(pc_.rank) * b.is_C + b.is_C);
        t = std::max(t, lo);
        e = std::min(e, hi);
        if (t >= e) break;
      }
      int n = std::min(8, e - t);
      if (b.idx_split) n = std::min(n, (t / b.idx_split + 1) * b.idx_split - t);
      b.h_idx_tiles.push_back(make_int2(t, n));
      t += n;
    }
  b.idx_tiles_T = T;
  up_bytes(b.idx_tiles, b.h_idx_tiles.data(), b.h_idx_tiles.size() * sizeof(int2));
  // query tiles for the tiled sparse attention when some sequence has several tokens
  b.num_attn_tiles = 0;
  static const bool tiled_attn = [] {
    const char* e = getenv("GLM_ATTN_TILED");
    return !(e && e[0] == '0');
  }();
  // with all heads local (attention DP: 64) a tile is one token whose heads share every cache
  // row read (vs one pass per 16-head group): worth it from 64 tokens, decode included (the tile
  // list then depends on T only, as CUDA graphs need)
  const bool wide = Hl_mla_ >= 64;
  if (tiled_attn && (wide || in.token_ids.size() > in.slots.size())) {
    const int qt = k::sparse_mla_tile_tokens(Hl_mla_);
    std::vector<int2> tiles;
    for (size_t i = 0; i + 1 < in.cu_seqlens.size(); ++i)
      for (int t = in.cu_seqlens[i]; t < in.cu_seqlens[i + 1]; t += qt)
        tiles.push_back(make_int2(t, std::min(qt, in.cu_seqlens[i + 1] - t)));
    // tiling trades parallelism (one CTA per tile) for less cache traffic: worth it only with
    // enough tiles to fill the GPU (long prefill chunks), not for decode / MTP verification
    // (tensor parallel, 16 heads: 4-token tiles; tests/bench_mixed.py at 64K context: tiled is
    // faster from ~130 tiles = 512 prefill tokens, slower at 33 tiles = 128 tokens)
    static const int tiled_min = env_int("GLM_ATTN_TILED_MIN", 64);
    if ((int)tiles.size() >= tiled_min) {
      b.num_attn_tiles = (int)tiles.size();
      up_bytes(b.attn_tiles, tiles.data(), tiles.size() * sizeof(int2));
      if (!pk_on_) CUDA_CHECK(cudaStreamSynchronize(stream_));  // host vector goes out of scope
    }
  }
  // KDA chunk list of the prefill sequences (after the num_decode decode sequences): 64-token
  // chunks per sequence
  b.num_chunks = 0;
  static const bool recurrent_prefill = getenv("GLM_KDA_RECURRENT_PREFILL") != nullptr;
  if ((int)in.slots.size() > in.num_decode && !recurrent_prefill) {
    std::vector<int2> chunks;
    std::vector<int> seq_chunks{0};
    for (size_t i = in.num_decode; i + 1 < in.cu_seqlens.size(); ++i) {
      for (int t = in.cu_seqlens[i]; t < in.cu_seqlens[i + 1]; t += 64)
        chunks.push_back(make_int2(t, std::min(64, in.cu_seqlens[i + 1] - t)));
      seq_chunks.push_back((int)chunks.size());
    }
    if ((int)chunks.size() <= b.kda_max_chunks) {
      b.num_chunks = (int)chunks.size();
      up_bytes(b.kda_chunks, chunks.data(), chunks.size() * sizeof(int2));
      up_bytes(b.kda_seq_chunks, seq_chunks.data(), seq_chunks.size() * sizeof(int));
      if (!pk_on_) CUDA_CHECK(cudaStreamSynchronize(stream_));  // host vectors go out of scope
    }
  }
  up_bytes(b.sample_params, in.sample_params.data(), in.sample_params.size() * sizeof(k::SampleParams));
  // prefix reuse: snapshot loads (before the step) and saves (inside each KDA layer)
  b.n_restore = (int)in.kda_restore.size();
  if (b.n_restore > 0) {
    b.h_restore.clear();
    for (const auto& [snap, slot] : in.kda_restore)
      b.h_restore.push_back(make_int2(snap_base_ + snap, slot));
    up_bytes(b.kda_restore, b.h_restore.data(), b.n_restore * sizeof(int2));
  }
  b.n_snaps = (int)in.kda_save.size();
  if (b.n_snaps > 0) {
    CHECK(b.n_snaps <= b.max_snaps, "too many KDA snapshots in one step");
    b.h_snaps.clear();
    for (const SnapSave& sv : in.kda_save) {
      CHECK(sv.seq >= in.num_decode && sv.seq < (int)in.slots.size(),
            "KDA snapshots are taken in prefill sequences");
      const int t0 = in.cu_seqlens[sv.seq], n = in.cu_seqlens[sv.seq + 1] - t0;
      k::KdaSnap e;
      e.slot = in.kda_slots[sv.seq];
      e.dst = snap_base_ + sv.snap;
      if (sv.offset >= n) {  // end of the sequence's tokens: the slot's state after the step
        CHECK(sv.offset == n, "snapshot past the sequence's tokens");
        e.chunk = -1;
        e.conv_row = -1;
      } else {  // a chunk boundary inside: that chunk's initial state
        CHECK(sv.offset % 64 == 0 && sv.offset >= 64 && b.num_chunks > 0,
              "interior KDA snapshots need 64-aligned offsets and the chunked prefill");
        int c0 = 0;  // first chunk of this sequence (chunks are listed per prefill sequence)
        for (int i = in.num_decode; i < sv.seq; ++i)
          c0 += (int)cdiv(in.cu_seqlens[i + 1] - in.cu_seqlens[i], 64);
        e.chunk = c0 + sv.offset / 64;
        e.conv_row = t0 + sv.offset - (cfg_.kda_conv - 1);
      }
      b.h_snaps.push_back(e);
    }
    up_bytes(b.kda_snaps, b.h_snaps.data(), b.n_snaps * sizeof(k::KdaSnap));
  }
  // attention DP, KDA prefill split: every rank's prefill sequences in rank order (the same layout
  // on all ranks), their 64-token chunks, the state / conv-state slices to fetch from the owners
  // (sequences with an earlier state) and to return (all, and the snapshot staging slots after
  // the sequences' slots, returned to the owners' snapshot slots). Idle ranks' dummy tokens take
  // part with nothing kept.
  ks_on_ = false;
  if (ks_heads_ > 0 && pc_.adp && !in.use_graph && (int)in.dp_pf_tokens.size() == rc_.dp) {
    const int dp = rc_.dp, nseq = (int)in.dp_pf_len.size(), nsv = (int)in.dp_pf_saves.size();
    int P = 0, Pmax = 0;
    for (int r = 0; r < dp; ++r) {
      P += in.dp_pf_tokens[r];
      Pmax = std::max(Pmax, in.dp_pf_tokens[r]);
    }
    if (P >= adp_kda_split_min() && 100LL * Pmax >= (long long)adp_kda_split_frac() * P &&
        P <= b.ks_rows_cap && nseq <= b.ks_seq_cap && nsv <= b.ks_snap_cap) {
      b.h_ks_cu.assign(1, 0);
      b.h_ks_has.clear();
      b.h_ks_chunks.clear();
      b.h_ks_seq_chunks.assign(1, 0);
      for (int i = 0; i < nseq; ++i) {
        const int t0 = b.h_ks_cu.back(), n = in.dp_pf_len[i];
        b.h_ks_cu.push_back(t0 + n);
        b.h_ks_has.push_back(in.dp_pf_has[i]);
        for (int t = t0; t < t0 + n; t += 64)
          b.h_ks_chunks.push_back(make_int2(t, std::min(64, t0 + n - t)));
        b.h_ks_seq_chunks.push_back((int)b.h_ks_chunks.size());
      }
      CHECK(b.h_ks_cu.back() == P, "attention DP: prefill rows and sequence lengths disagree");
      ks_on_ = (int)b.h_ks_chunks.size() <= b.ks_chunk_cap;
    }
    if (ks_on_) {
      b.ks_P = P;
      b.ks_B = nseq;
      b.ks_nchunks = (int)b.h_ks_chunks.size();
      b.ks_rows.assign(in.dp_pf_tokens.begin(), in.dp_pf_tokens.end());
      b.ks_row0.assign(in.dp_pf_row0.begin(), in.dp_pf_row0.end());
      b.ks_po.assign(dp, 0);
      for (int r = 1; r < dp; ++r) b.ks_po[r] = b.ks_po[r - 1] + b.ks_rows[r - 1];
      const int dummy = rc_.max_batch;
      b.h_ks_xg.clear();
      b.h_ks_xs.clear();
      for (int i = 0; i < nseq; ++i) {
        if (in.dp_pf_slot[i] == dummy) continue;
        const k::KdaXfer x{in.dp_pf_rank[i], in.dp_pf_slot[i], i};
        if (in.dp_pf_has[i]) b.h_ks_xg.push_back(x);
        b.h_ks_xs.push_back(x);
      }
      b.h_ks_snaps.clear();
      for (int j = 0; j < nsv; ++j) {
        const SnapSave& sv = in.dp_pf_saves[j];
        CHECK(sv.seq >= 0 && sv.seq < nseq, "attention DP: snapshot of an unknown prefill sequence");
        const int i = sv.seq, t0 = b.h_ks_cu[i], n = b.h_ks_cu[i + 1] - t0;
        k::KdaSnap e;
        e.slot = i;
        e.dst = nseq + j;
        if (sv.offset == n) {
          e.chunk = -1;
          e.conv_row = -1;
        } else {
          CHECK(sv.offset % 64 == 0 && sv.offset >= 64 && sv.offset < n,
                "interior KDA snapshots need 64-aligned offsets inside the sequence");
          e.chunk = b.h_ks_seq_chunks[i] + sv.offset / 64;
          e.conv_row = t0 + sv.offset - (cfg_.kda_conv - 1);
        }
        b.h_ks_snaps.push_back(e);
        b.h_ks_xs.push_back(k::KdaXfer{in.dp_pf_rank[i], snap_base_ + sv.snap, nseq + j});
      }
      b.ks_nsnaps = nsv;
      b.ks_nxg = (int)b.h_ks_xg.size();
      b.ks_nxs = (int)b.h_ks_xs.size();
      auto upv = [&](auto* dst, const auto& v) { up_bytes(dst, v.data(), v.size() * sizeof(v[0])); };
      upv(b.ks_cu, b.h_ks_cu);
      upv(b.ks_has, b.h_ks_has);
      upv(b.ks_chunks, b.h_ks_chunks);
      upv(b.ks_seq_chunks, b.h_ks_seq_chunks);
      upv(b.ks_snaps, b.h_ks_snaps);
      upv(b.ks_xg, b.h_ks_xg);
      upv(b.ks_xs, b.h_ks_xs);
    }
  }
  // attention DP, sequence-parallel prefill: the indexer split's owner holds all of the step's
  // prefill rows (other ranks decode, or idle ranks run their dummy token); rank r takes shard
  // is_part(r) of them (the MLA split's part r): the owner after its decode rows (its shard is its
  // first prefill rows), the others after all of their step's rows. Decided from what every rank
  // knows (dp_*), so all ranks agree.
  pk_flush();
  spa_on_ = false;
  b.ms_pb = false;
  if (adp_spa_min() > 0 && is_on_ && ms_on_ && ks_on_ && x_on_ && adp_xchg_env() &&
      !b.is_ref_tiles && !b.is_ref_out && b.is_P >= adp_spa_min() &&
      (int)in.dp_pf_ids.size() == b.ks_P && (int)in.dp_tokens.size() == rc_.dp) {
    const int dp = rc_.dp, o = b.is_owner, P = b.is_P, C = b.is_C;
    bool ok = true;
    for (int li = 0; li < cfg_.num_layers; ++li)
      ok &= w_.layers[li].attn != AttnType::kMLA || w_.layers[li].mla.fmt == WFmt::kBf16;
    for (size_t i = 0; i < in.dp_pf_rank.size(); ++i)  // (other ranks: dummy tokens only)
      ok &= in.dp_pf_rank[i] == o || in.dp_pf_slot[i] == rc_.max_batch;
    for (int r = 0; r < dp && ok; ++r) {
      sp_lo_[r] = std::min(P, is_part(r) * C);
      sp_n_[r] = std::min(P, sp_lo_[r] + C) - sp_lo_[r];
      sp_td_[r] = r == o ? in.dp_pf_row0[r] : in.dp_tokens[r];
      ok = sp_td_[r] + sp_n_[r] <= rc_.max_num_tokens;
    }
    if (ok) {
      spa_on_ = true;
      b.ms_pb = ms_stream_ && b.ms_pre && b.ms_pre_max > 0;
      // a continuation chunk of the sequence the owner pushed in the step just before: the receivers'
      // copies of every MLA layer already hold its pages before the tail (the previous step's pre-copy
      // and tail broadcast), unchanged since (no other step in between; the sequence's block-table
      // row grows only at its end): no pre-copy, only the flags (GLM_ADP_MS_REUSE=0: always copied)
      static const bool reuse_env = env_int("GLM_ADP_MS_REUSE", 1) != 0;
      if (b.ms_pb && pc_.rank == o) {
        const MsSeq& c = ms_cand_;
        bool reuse = reuse_env && c.slot >= 0 && ms_last_.step == ms_step_ - 1 &&
                     ms_last_.slot == c.slot && ms_last_.end == c.pos0 && c.p0 <= ms_last_.np;
        for (const auto& u : in.bt_updates)
          reuse &= !(u.slot == c.slot && u.start < c.p0);
        ms_skip_pre_ = reuse;
        ms_last_ = c;  // (slot -1 unless a single prefill sequence: never matches)
        ms_last_.step = ms_step_;
        static const bool log = env_int("GLM_ADP_MS_LOG", 0) != 0;
        if (log)
          fprintf(stderr, "ADP_MS step %lld owner %d slot %d pos0 %d end %d pages %d..%d reuse %d\n",
                  ms_step_, o, c.slot, c.pos0, c.end, c.p0, c.np, (int)reuse);
      }
      const int me = pc_.rank;
      sp_T_ = sp_td_[me] + sp_n_[me];
      sp_ko_ = b.ks_po[o];
      dp_spa_.dp = dp;
      for (int r = 0; r < dp; ++r) dp_spa_.n[r] = sp_td_[r] + sp_n_[r];
      if (me != o && sp_n_[me] > 0) {
        // the shard's token ids after this rank's rows, on a slot that is not the dummy (the MoE
        // routing skips the dummy slot's tokens)
        CUDA_CHECK(cudaMemcpyAsync(b.ids + sp_td_[me], in.dp_pf_ids.data() + sp_ko_ + sp_lo_[me],
                                   sp_n_[me] * sizeof(int), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemsetAsync(b.token_slot + sp_td_[me], 0, sp_n_[me] * sizeof(int), stream_));
      }
      static const bool log = env_int("GLM_ADP_SPA_LOG", 0) != 0;
      if (log && me == 0)
        fprintf(stderr, "ADP_SPA owner %d prefill rows %d of %d, shards of %d, rows per rank %d %d %d %d\n",
                o, P, b.ks_P, C, dp_spa_.n[0], dp > 1 ? dp_spa_.n[1] : 0,
                dp > 2 ? dp_spa_.n[2] : 0, dp > 3 ? dp_spa_.n[3] : 0);
    }
  }
}

void ModelRunner::alloc_custom_allreduce(size_t max_elems, int max_blocks, bf16** buf,
                                         uint32_t** flags, unsigned long long** keys) {
  CUDA_CHECK(cudaSetDevice(device_));
  ar_max_elems_ = max_elems;
  ar_max_blocks_ = max_blocks;
  *buf = dalloc<bf16>(k::allreduce_buf_elems(pc_.tp, max_elems));
  k::allreduce_lamport_init(*buf, pc_.tp, max_elems, stream_);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  *flags = dalloc<uint32_t>(4 * (size_t)pc_.tp * max_blocks);
  ar_epochs_ = dalloc<uint32_t>(max_blocks + 8);  // + Lamport state, + key max-reduce state
  *keys = dalloc<unsigned long long>((size_t)3 * pc_.tp * k::kMaxKeyRows);
  CUDA_CHECK(cudaMemset(*keys, 0, (size_t)3 * pc_.tp * k::kMaxKeyRows * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemset(*flags, 0, 4 * (size_t)pc_.tp * max_blocks * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(ar_epochs_, 0, (max_blocks + 8) * sizeof(uint32_t)));
  // RF (GLM_ROUTER_RF): the tensor-core router's x copies, written by a 4-token MoE layer's attention-side boundary
  // (rf_layer_ok), the sentinel in between
  if (rf_mode() > 0 && pc_.tp == 4 && cfg_.n_experts == k::kRouterRfGroups * 16 && !rf_x_) {
    const size_t n = (size_t)2 * k::kRouterRfGroups * k::kRouterRfT * cfg_.hidden;
    rf_x_ = dalloc<bf16>(n);
    k::moe_router_rf_init(rf_x_, n, stream_);
    if (rf_check()) {
      rf_chk_ks_ = dalloc<unsigned long long>((size_t)k::kRouterRfT * cfg_.n_experts);
      rf_chk_ctr_ = dalloc<unsigned>(2);
      CUDA_CHECK(cudaMemset(rf_chk_ctr_, 0, 2 * sizeof(unsigned)));
    }
  }
  CUDA_CHECK(cudaDeviceSynchronize());
}

std::tuple<bf16*, bf16*, uint32_t*> ModelRunner::alloc_sp_p2p() {
  CUDA_CHECK(cudaSetDevice(device_));
  sp_state_ = dalloc<uint32_t>(k::kSpStateWords);
  CUDA_CHECK(cudaMemset(sp_state_, 0, k::kSpStateWords * sizeof(uint32_t)));
  uint32_t* flags = dalloc<uint32_t>(k::kSpFlagWords);
  CUDA_CHECK(cudaMemset(flags, 0, k::kSpFlagWords * sizeof(uint32_t)));
  CUDA_CHECK(cudaDeviceSynchronize());
  return {b_->out, b_->x, flags};
}

uint32_t* ModelRunner::alloc_ts_flags() {
  CUDA_CHECK(cudaSetDevice(device_));
  ts_state_ = dalloc<uint32_t>(k::kTsStateWords);
  CUDA_CHECK(cudaMemset(ts_state_, 0, k::kTsStateWords * sizeof(uint32_t)));
  uint32_t* flags = dalloc<uint32_t>(k::kTsFlagWords);
  CUDA_CHECK(cudaMemset(flags, 0, k::kTsFlagWords * sizeof(uint32_t)));
  CUDA_CHECK(cudaDeviceSynchronize());
  return flags;
}
std::pair<fp8*, float*> ModelRunner::sp_q_bufs() const { return {b_->xq, b_->xs}; }

void ModelRunner::xchg_bufs(k::XPeers& xp, int r) {
  CUDA_CHECK(cudaSetDevice(device_));
  uint32_t* f = dalloc<uint32_t>(k::kXFlagWords);
  CUDA_CHECK(cudaMemset(f, 0, k::kXFlagWords * sizeof(uint32_t)));
  CUDA_CHECK(cudaDeviceSynchronize());
  const Buffers& b = *b_;
  xp.flags[r] = f;
  xp.dp_recv[r] = b.dp_recv;
  xp.moe_partial[r] = b.moe_partial;
  xp.out[r] = b.out;
  xp.ks_x[r] = ks_heads_ > 0 ? b.ks_x : nullptr;
  xp.ks_out[r] = ks_heads_ > 0 ? b.ks_out : nullptr;
}

std::pair<uint8_t*, bf16*> ModelRunner::alloc_dp_exchange() {
  CUDA_CHECK(cudaSetDevice(device_));
  const int K1 = cfg_.top_k + 1;
  (void)K1;
  uint8_t* g = dalloc<uint8_t>(k::dp_gather_buf_bytes(dp_lamport_row_bytes()));
  bf16* rs = dalloc<bf16>(k::dp_rs_buf_elems(cfg_.hidden));
  dp_state_ = dalloc<uint32_t>(2 * k::kDpStateWords);
  CUDA_CHECK(cudaMemset(dp_state_, 0, 2 * k::kDpStateWords * sizeof(uint32_t)));
  k::dp_lamport_init(g, rs, cfg_.hidden, dp_lamport_row_bytes(), stream_);
  if (ks_heads_ > 0 && adp_kda_shard() && ks_heads_ % 8 == 0) {
    kpx_recv_ = dalloc<bf16>(k::kpx_recv_elems(N_in_));
    k::kpx_init(kpx_recv_, N_in_, stream_);
    kpx_state_ = dalloc<uint32_t>(k::kDpStateWords);
    CUDA_CHECK(cudaMemset(kpx_state_, 0, k::kDpStateWords * sizeof(uint32_t)));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  return {g, rs};
}

void ModelRunner::allreduce(bf16* x, size_t n) {
  if (pc_.tp == 1) return;
  if (ar_enabled_ && k::custom_allreduce(x, n, ar_peers_, ar_epochs_, pc_.rank, pc_.tp,
                                         ar_max_elems_, ar_max_blocks_, stream_))
    return;
  NCCL_CHECK(ncclAllReduce(x, x, n, ncclBfloat16, ncclSum, comm_, stream_));
}

void ModelRunner::fp8_dense(const fp8* A, const float* sa, const Fp8W& W, bf16* D, int ldd,
                            int M) {
  const int pre_ctas = fp8_pre_ctas(sm_count_);
  if (pre_ctas > 0 && k::fp8_gemv_pre_fits(M, W.n, W.k, pre_ctas)) {
    k::Fp8GemvPreArgs a;
    a.A = A;
    a.lda = W.k;
    a.sa = sa;
    a.lds = W.k / 128;
    a.W = W.w;
    a.sw = W.s;
    a.D = D;
    a.ldd = ldd;
    a.M = M;
    a.N = W.n;
    a.K = W.k;
    static const bool late = [] {
      const char* e = getenv("GLM_FP8_PRE_LATE");
      return !(e && e[0] == '0');
    }();
    a.late_trigger = late;
    k::fp8_gemv_pre(a, pre_ctas, stream_);
    return;
  }
  if (M <= kSmallGemmMaxTokens) {
    k::SmallGemmArgs a;
    a.A = A;
    a.sa = sa;
    a.W = W.w;
    a.sw = W.s;
    a.D = D;
    a.ldd = ldd;
    a.M = M;
    a.N = W.n;
    a.K = W.k;
    a.splits = k::fp8_small_splits(W.n, W.k, 1, sm_count_);
    a.deep = k::fp8_small_deep(W.n, a.splits, 1, sm_count_);
    a.ws = b_->sg_ws;
    a.ws_floats = b_->sg_ws_floats;
    a.counters = b_->sg_counters;
    k::fp8_small_gemm(a, 1, M, stream_);
    return;
  }
  k::fp8_gemm(A, sa, W.w, W.s, D, ldd, M, W.n, W.k, b_->fp8_ws, kFp8GemmWorkspace, stream_);
}

// Decode-sized per-head projection of the MLA's absorb (q -> q_lat over w_kc^T, kept transposed as
// w_kcT): one gemv_pre launch over the Hm heads (grid rows = heads), its weight rows staged before
// the PDL wait, instead of cuBLASLt's batched GEMM, which reads them after its wait (TP4, 4 tokens:
// 4.3 us after q_b, and the attention waited ~2 us for it past the top-k; in-engine q_b + absorb
// 9.25 -> 8.03 us after the scoring, decode step -0.7..-0.9% in every round of 4 interleaved sets).
// Not bitwise cuBLASLt (the 8 warps' k-slice partials are summed in warp order). Takes up to 16
// tokens of 16 local heads; GLM_MLA_HEAD_GEMV=0: cuBLASLt.
bool ModelRunner::head_gemv(const bf16* A, int lda, int sA, const bf16* W, int ldw, long long sW,
                            bf16* D, int ldd, int sD, int M, int N, int K, int batch, bool late, int ctas_call,
                            int carveout) {
  static const bool on = env_int("GLM_MLA_HEAD_GEMV", 1) != 0;
  static const int ctas_env = env_int("GLM_MLA_HEAD_GEMV_CTAS", 0);
  const int ctas = ctas_call > 0 ? std::min(ctas_call, sm_count_) : ctas_env > 0 ? ctas_env : sm_count_;
  if (!on || !W || !k::gemv_pre_fits(M, N, K, ctas, batch)) return false;
  k::GemvPreArgs a;
  a.A = A;
  a.lda = lda;
  a.W = W;
  a.ldw = ldw;
  a.D = D;
  a.ldd = ldd;
  a.d_f32 = false;
  a.M = M;
  a.N = N;
  a.K = K;
  a.batch = batch;
  a.sA = sA;
  a.sW = sW;
  a.sD = sD;
  a.late_trigger = late;
  k::gemv_pre(a, ctas, stream_, carveout);
  return true;
}

void ModelRunner::bf16_dense(const bf16* A, int lda, const bf16* W, int ldw, void* D, int ldd,
                             bool d_f32, int M, int N, int K, bool pipe_ok, int pre_ctas_call,
                             int stream_cap, bool lean, bool ep) {
  // the attention's o_proj into b.out ahead of a fused all-reduce boundary: the GEMV kernels push
  // their outputs into every rank's buffer themselves (ar_push_req_)
  const bool push = ar_push_req_ && !d_f32 && D == b_->out && ldd == cfg_.hidden && N == ldd &&
                    M == ar_push_T_ && pc_.tp == 4;
  // (the GEMV must trigger the boundary only after its own wait: the boundary may then read the
  // outputs of every earlier kernel before its wait, ArFuse.pushed >= 2)
  auto set_push = [&](k::GemvPreArgs& a) {
    if (!push || !a.late_trigger) return;
    for (int q = 0; q < 4; ++q) a.push.buf[q] = ar_peers_.buf[q];
    a.push.state = ar_epochs_ + ar_max_blocks_;
    a.push.rank = pc_.rank;
    a.push.max_elems = ar_max_elems_;
    ar_pushed_ = true;
  };
  if (lean && !d_f32 && k::gemv_pre_lean_fits(M, N, K)) {
    k::GemvPreArgs a;
    a.A = A;
    a.lda = lda;
    a.W = W;
    a.ldw = ldw;
    a.D = D;
    a.ldd = ldd;
    a.M = M;
    a.N = N;
    a.K = K;
    a.late_trigger = true;  // (as gemv_pre)
    set_push(a);
    k::gemv_pre_lean(a, stream_);
    return;
  }
  const int pre_ctas = M <= 8 ? (pre_ctas_call > 0 ? std::min(pre_ctas_call, sm_count_)
                                                    : gemv_pre_ctas(sm_count_))
                              : gemv_pre16_ctas(sm_count_);
  if (pre_ctas > 0 && k::gemv_pre_fits(M, N, K, pre_ctas)) {
    k::GemvPreArgs a;
    a.A = A;
    a.lda = lda;
    a.W = W;
    a.ldw = ldw;
    a.D = D;
    a.ldd = ldd;
    a.d_f32 = d_f32;
    a.M = M;
    a.N = N;
    a.K = K;
    // the next kernel launches once this one's wait is over: launched at its start, it would stay
    // resident through the whole previous kernel (measured: the following mHC boundary 1.6 us
    // slower); launched after the wait it still stages its weights before this GEMV ends
    static const bool late = [] {
      const char* e = getenv("GLM_GEMV_PRE_LATE");
      return !(e && e[0] == '0');
    }();
    a.late_trigger = late;
    set_push(a);
    k::gemv_pre(a, pre_ctas, stream_);
    return;
  }
  // the attention's pushed o_proj too large for gemv_pre (MLA: 33.5 MB per rank) of up to
  // GLM_OPROJ_TMA_MAX_T rows: gemv_tma's ring on up to GLM_OPROJ_TMA_CTAS CTAs (whole 16-row tiles each)
  // instead of gemv_stream (0: off)
  static const int oproj_tma_max_t = env_int("GLM_OPROJ_TMA_MAX_T", 4);
  static const int oproj_tma_ctas = env_int("GLM_OPROJ_TMA_CTAS", 128);
  if (push && M <= oproj_tma_max_t && !push_no_tma_ && k::gemv_tma_fits(M, N, K)) {
    k::GemvPreArgs a;
    a.A = A;
    a.lda = lda;
    a.W = W;
    a.ldw = ldw;
    a.D = D;
    a.ldd = ldd;
    a.M = M;
    a.N = N;
    a.K = K;
    a.late_trigger = true;
    set_push(a);
    // (GLM_OPROJ_PACE, default 3: before its PDL wait each CTA keeps at most that many ring stages in flight, the rest
    // issued once the wait has passed, the activation rows at the wait; 0: the whole ring at the CTA's start. Decode
    // steps at one session, TP4 + MoE TP, 110K, MTP 3 at 2.384, same binary vs 0: 3 -0.52%, 2 -0.26% (every round of
    // 4), 1 -0.14%)
    static const int pace = env_int("GLM_OPROJ_PACE", 3);
    k::gemv_tma(a, std::min(oproj_tma_ctas, sm_count_), stream_, 4, nullptr, 16, mtp_pace_ >= 0 ? mtp_pace_ : pace);
    return;
  }
  const int stream_ctas = stream_cap > 0 ? std::min(stream_cap, sm_count_) : gemv_stream_ctas(sm_count_);
  if (stream_ctas > 0 && M <= gemv_stream_max_m() &&
      k::gemv_stream_fits(M, N, K, stream_ctas, stream_cap)) {
    k::GemvPreArgs a;
    a.A = A;
    a.lda = lda;
    a.W = W;
    a.ldw = ldw;
    a.D = D;
    a.ldd = ldd;
    a.d_f32 = d_f32;
    a.M = M;
    a.N = N;
    a.K = K;
    static const bool late = [] {  // (as gemv_pre)
      const char* e = getenv("GLM_GEMV_STREAM_LATE");
      return !(e && e[0] == '0');
    }();
    a.late_trigger = late;
    set_push(a);
    k::gemv_stream(a, stream_ctas, stream_, stream_cap);
    return;
  }
  // rows the pipelined GEMV takes (gemv_pipe_min_m, gemv_pipe_shape; one wave of at most
  // GLM_GEMV_PIPE_CTAS CTAs, default all SMs); pipe_ok = false: the call site opts out
  if (pipe_ok && M >= gemv_pipe_min_m() && M <= k::kGemvPreMaxRows && gemv_pipe_shape(N, K) &&
      k::gemv_pipe_fits(M, N, K, gemv_pipe_ctas(sm_count_))) {
    k::GemvPreArgs a;
    a.A = A;
    a.lda = lda;
    a.W = W;
    a.ldw = ldw;
    a.D = D;
    a.ldd = ldd;
    a.d_f32 = d_f32;
    a.M = M;
    a.N = N;
    a.K = K;
    a.late_trigger = true;  // (as gemv_pre)
    set_push(a);
    if (ep && a.push.state)
      k::gemv_pipe_ep(a, gemv_pipe_ctas(sm_count_), stream_);
    else
      k::gemv_pipe(a, gemv_pipe_ctas(sm_count_), stream_);
    return;
  }
  if (M <= bf16_small_max_rows() && M <= k::kBf16SmallMaxRows && K % 64 == 0) {
    k::Bf16SmallArgs a;
    a.A = A;
    a.lda = lda;
    a.W = W;
    a.ldw = ldw;
    a.D = D;
    a.ldd = ldd;
    a.d_f32 = d_f32;
    a.M = M;
    a.N = N;
    a.K = K;
    a.splits = k::bf16_small_splits(M, N, K, sm_count_);
    if (k::bf16_small_ws_floats(M, N, a.splits) <= kBf16SmallWs &&
        k::bf16_small_counters(M, N) <= kBf16SmallCounters) {
      a.ws = b_->bs_ws;
      a.counters = b_->bs_counters;
      k::bf16_small_gemm(a, stream_);
      return;
    }
  }
  gemm_->mm_bf16(A, lda, W, ldw, D, ldd, d_f32, M, N, K, stream_);
}

// L2 prefetch of a KDA layer's in_proj weights (52.6 MB per GPU at TP4) during the attention
// boundary before it (latency-bound: the fused all-reduce and the mHC mixing leave HBM idle), so
// that the in_proj GEMM streams them from L2: steps of GLM_L2PF_KDA_MIN_T .. GLM_L2PF_KDA_MAX_T
// tokens (default 13 .. 32; GLM_L2PF_KDA=0: off), GLM_L2PF_CTAS CTAs (default 64) of 32 threads,
// GLM_L2PF_CHUNK_KB per bulk prefetch (default 32). From 13 tokens: with the prefetch off, decode
// steps at 64K (TP4 + EP4, MTP 3) took -0.9% at 8 tokens and -0.3% at 12, +0.5 / +1.2 / +0.5% at
// 16 / 24 / 32 (5-6 paired rounds; the C8 build alone: -1.9% at 8, -1.3% at 12)
struct L2pfCfg {
  int on, min_t, max_t, ctas;
  size_t chunk;
};
static const L2pfCfg& l2pf_cfg() {
  static const L2pfCfg c = [] {
    L2pfCfg v;
    v.on = env_int("GLM_L2PF_KDA", 1);
    v.min_t = env_int("GLM_L2PF_KDA_MIN_T", 13);
    v.max_t = env_int("GLM_L2PF_KDA_MAX_T", 32);
    v.ctas = env_int("GLM_L2PF_CTAS", 64);
    v.chunk = (size_t)env_int("GLM_L2PF_CHUNK_KB", 32) * 1024;
    return v;
  }();
  return c;
}

void ModelRunner::layer_kda(int li, const LayerW& L, int T, int B, int nd, int dt) {
  Buffers& b = *b_;
  const KdaW& W = L.kda;
  const int D = cfg_.kda_head_dim, HD = Hl_kda_ * D, H = cfg_.hidden;
  const int ki = kda_index_[li];
  // attention DP split steps (ks_on_): the prefill sequences go through kda_split on every rank;
  // this rank's full-head projections only for its decode rows
  const bool split = ks_on_;
  const int Tin = split ? nd * dt : T;
  // the streamed in_proj GEMV on up to GLM_KDA_INPROJ_STREAM_CTAS = 148 CTAs (48 rows each instead of
  // 64 on 101) for steps of up to GLM_KDA_INPROJ_WIDE_MAX_T = 4 tokens (TP4 + MoE TP, one session:
  // decode step -0.6%, every round; 0: the one-wave default of 116)
  static const int inproj_cap = env_int("GLM_KDA_INPROJ_STREAM_CTAS", 148);
  static const int inproj_max_t = env_int("GLM_KDA_INPROJ_WIDE_MAX_T", 4);
  // attention DP: every rank streams the whole in_proj (24896 x 4096 BF16, 204 MB) for its few decode rows;
  // from GLM_KDA_INPROJ_TMA_MIN to GLM_KDA_INPROJ_TMA rows (default 4 .. 8 = 1-2 sessions; 0: off) it is
  // streamed with TMA bulk copies (gemv_tma) instead of cuBLASLt (DEP4 decode -1.8% at one session per
  // rank with the ADP MoE prefetch from 5 rows, -2.3% at two, every round; from 9 rows cuBLASLt is as fast)
  static const int inproj_tma = env_int("GLM_KDA_INPROJ_TMA", 8);
  static const int inproj_tma_min = env_int("GLM_KDA_INPROJ_TMA_MIN", 4);
  static const bool tma_late = env_int("GLM_GEMV_TMA_LATE", 1) != 0;
  // tensor parallel (52.6 MB per rank): gemv_tma up to GLM_KDA_INPROJ_TMA_TP rows (0: gemv_stream /
  // gemv_pipe as before)
  static const int inproj_tma_tp = env_int("GLM_KDA_INPROJ_TMA_TP", 4);
  // tensor parallel, 5-8 rows (two sessions): the in_proj on gemv_pipe8 (the 48-row gemv_pipe with 8-row activation
  // stages: 4 ring stages instead of 3; bitwise; GLM_KDA_INPROJ_PIPE8=0: gemv_pipe through bf16_dense)
  static const bool inproj_pipe8 = env_int("GLM_KDA_INPROJ_PIPE8", 1) != 0;
  // (LP, GLM_KDA_LP, default 1: at one decode sequence of <= 4 tokens under tensor parallelism the in_proj GEMV (gemv_tma)
  // writes its rows into the Lamport copy kda_lp_ of this layer's parity instead of b.proj, and the KDA decode (its late co
  // instance's G8 form, kda_split_body.inc LP) polls the words it reads there instead of waiting for the in_proj grid's
  // completion (it waits for it only before its first global store) and resets them; the f_a / g_a columns of the other
  // copy -- read by every CTA of the previous KDA layer -- are reset by this layer's decode. The sentinel 0xFFFF is a NaN
  // the GEMV's bf16 conversions never write. Bitwise; 0: off)
  static const bool lp_on = env_int("GLM_KDA_LP", 1) != 0;
  const bool lp_tma = !kshard_ && Tin > 0 && !pc_.adp && Tin <= inproj_tma_tp && k::gemv_tma_fits(Tin, N_in_, H);
  bf16* const lp_copy = kda_lp_ ? kda_lp_ + (size_t)(ki & 1) * 4 * N_in_ : nullptr;
  const bool lp = lp_on && lp_copy && lp_tma && !split && nd == 1 && B == 1 && Tin == dt && dt <= 4 &&
                  nd * dt < kda_pre_gates_min() &&
                  k::kda_decode_lp_path(1, Hl_kda_, D, dt, N_in_, lp_copy, pc_.adp, false);
  if (kshard_ && Tin > 0 && !split) {
    kda_shard_in(ki);
  } else if (Tin > 0 &&
             (pc_.adp ? Tin >= inproj_tma_min && Tin <= inproj_tma : Tin <= inproj_tma_tp) &&
             k::gemv_tma_fits(Tin, N_in_, H)) {
    k::GemvPreArgs a;
    a.A = b.x;
    a.lda = H;
    a.W = W.in_proj.w;
    a.ldw = H;
    a.D = lp ? lp_copy : b.proj;
    a.ldd = N_in_;
    a.M = Tin;
    a.N = N_in_;
    a.K = H;
    a.late_trigger = tma_late;
    // tensor parallel: the last GLM_KDA_INPROJ_LATE_CTAS (default 32 = the MoE-side boundary's CTAs at <= 4 tokens,
    // whose SMs they get only after it) take GLM_KDA_INPROJ_LATE_ROWS rows each (default 32: two 16-row tiles instead of
    // three; 0 CTAs: equal ranges)
    static const int late_ctas = env_int("GLM_KDA_INPROJ_LATE_CTAS", 32);
    static const int late_rows = env_int("GLM_KDA_INPROJ_LATE_ROWS", 32);
    // (c1r12pk: behind a boundary that launched this in_proj early -- GLM_PK_ET, k::mhc_et_used() -- its weights stage
    // while the boundary runs: GLM_PK_INPROJ_RW 3-5 (default 4) = the register-staged form (gemv_tma_kernel's RW: rw + 5
    // stages on chip at the PDL wait), its ring paced at 3 with GLM_PK_INPROJ_PD 1-3 (default 3; 12 / 13: every pre-wait
    // stage paced at 2 / 3); RW 0 with PD 1-5: the paced 5-stage ring alone; both 0: the IPP form above. Launched after the
    // boundary's post-poll barrier these forms lost 0.7-1.0%, hence only behind an early launch)
    static const int pk_pd = env_int("GLM_PK_INPROJ_PD", 3);
    static const int pk_rw = env_int("GLM_PK_INPROJ_RW", 4);
    const bool staged = Tin <= 4 && k::mhc_et_used() != 0;
    if (!pc_.adp && late_ctas > 0 && late_ctas < sm_count_)
      k::gemv_tma_uneven(a, sm_count_, late_ctas, late_rows, stream_, staged ? pk_pd : 0, staged ? pk_rw : 0);
    else
      k::gemv_tma(a, sm_count_, stream_);
  } else if (Tin > 0 && !pc_.adp && Tin <= 8 && inproj_pipe8 && Tin >= gemv_pipe_min_m() &&
             gemv_pipe_shape(N_in_, H) && k::gemv_pipe8_fits(Tin, N_in_, H, gemv_pipe_ctas(sm_count_))) {
    // (tensor parallel, 5-8 rows: what bf16_dense picks -- gemv_pipe -- with 8-row activation stages and 4 ring stages)
    k::GemvPreArgs a;
    a.A = b.x;
    a.lda = H;
    a.W = W.in_proj.w;
    a.ldw = H;
    a.D = b.proj;
    a.ldd = N_in_;
    a.M = Tin;
    a.N = N_in_;
    a.K = H;
    a.late_trigger = true;  // (as gemv_pipe in bf16_dense)
    k::gemv_pipe8(a, gemv_pipe_ctas(sm_count_), stream_);
  } else if (Tin > 0) {
    bf16_dense(b.x, H, W.in_proj.w, H, b.proj, N_in_, false, Tin, N_in_, H, true, 0,
               Tin <= inproj_max_t ? inproj_cap : 0);
  }
  // decode sequences (the first nd, dt tokens each): one fused kernel; for many decode tokens the
  // gate projections run as two GEMMs first (tensor cores instead of per-CTA dot products)
  if (nd > 0) {
    k::KdaSeqMeta meta{b.cu_seqlens, b.kda_slots, b.has_state, mtp_ ? b.kda_replay : nullptr};
    const int Td = nd * dt;
    const bool pre = Td >= kda_pre_gates_min();
    if (pre) {
      const bf16* fa = b.proj + 3 * HD + Hl_kda_;
      gemm_->mm_bf16(fa, N_in_, W.f_b.w, D, b.g1, HD, false, Td, HD, D, stream_);
      gemm_->mm_bf16(fa + D, N_in_, W.g_b.w, D, b.g2, HD, false, Td, HD, D, stream_);
    }
    CHECK(!lp || !pre, "KDA LP: the precomputed gates read b.proj");
    k::kda_decode_fused(b.core_n, lp ? lp_copy : b.proj, N_in_, W.conv, kda_conv_[ki], W.f_b.w, W.g_b.w, W.a_log,
                        W.dt_bias, W.o_norm, kda_state_[ki], meta, nd, Hl_kda_, D,
                        cfg_.kda_lower_bound, cfg_.rms_eps, stream_, dt, kda_rec_[ki],
                        kda_crec_[ki], mtp_n_, pre ? b.g1 : nullptr, pre ? b.g2 : nullptr,
                        pc_.adp,
                        lp ? kda_lp_ + (size_t)((ki + 1) & 1) * 4 * N_in_ + 3 * HD + Hl_kda_ : nullptr);
  }
  // prefill sequences: tokens [td, T)
  if (split) {
    kda_split(li, L, nd * dt);
  } else if (B > nd) {
    const int td = nd * dt, tp = T - td;
    const bf16* fa = b.proj + (size_t)td * N_in_ + 3 * HD + Hl_kda_;
    gemm_->mm_bf16(fa, N_in_, W.f_b.w, D, b.g1 + (size_t)td * HD, HD, false, tp, HD, D, stream_);
    gemm_->mm_bf16(fa + D, N_in_, W.g_b.w, D, b.g2 + (size_t)td * HD, HD, false, tp, HD, D,
                   stream_);
    k::KdaSeqMeta meta{b.cu_seqlens + nd, b.kda_slots + nd, b.has_state + nd};
    k::kda_conv(b.conv_out, b.proj, N_in_, W.conv, kda_conv_[ki], meta, B - nd, 3 * HD,
                cfg_.kda_conv, stream_, tp, td);
    if (b.num_chunks > 0)
      k::kda_chunked(b.core, b.conv_out, b.proj + 3 * HD, N_in_, b.g1, W.a_log, W.dt_bias,
                     kda_state_[ki], meta, b.kda_chunks, b.kda_seq_chunks, b.num_chunks,
                     b.kda_scratch, B - nd, Hl_kda_, D, cfg_.kda_lower_bound, stream_,
                     b.kda_snaps, b.n_snaps);
    else
      k::kda_recurrent(b.core, b.conv_out, b.proj + 3 * HD, N_in_, b.g1, W.a_log, W.dt_bias,
                       kda_state_[ki], meta, B - nd, Hl_kda_, D, cfg_.kda_lower_bound, stream_);
    if (b.n_snaps > 0)  // prefix-reuse snapshots of this layer's state at page boundaries
      k::kda_snapshot(kda_state_[ki], kda_conv_[ki],
                      k::kda_chunk_states(b.kda_scratch, b.num_chunks, Hl_kda_), b.proj, N_in_,
                      b.kda_snaps, b.n_snaps, Hl_kda_, D, 3 * HD, cfg_.kda_conv, stream_);
    k::kda_out_norm(b.core_n + (size_t)td * HD, b.core + (size_t)td * HD, b.g2 + (size_t)td * HD,
                    W.o_norm, tp, Hl_kda_, D, cfg_.rms_eps, stream_);
  }
  // tensor parallel: the o_proj at up to GLM_KDA_OPROJ_LEAN_MAX_T rows (default 4) on gemv_pre_lean: 128 CTAs of 32 rows (TMA
  // staged) instead of gemv_pre's 86 CTAs of 48 rows, of which 2 found no SM beside the KDA's 64 and staged their
  // 192 KB after the first KDA CTAs exited (0: gemv_pre)
  static const int oproj_lean_max_t = env_int("GLM_KDA_OPROJ_LEAN_MAX_T", 4);
  // (above that, on gemv_pipe: its push epoch loaded before the PDL wait, gemv_pipe_ep; GLM_KDA_OPROJ_EP=0: after the products)
  static const bool oproj_ep = env_int("GLM_KDA_OPROJ_EP", 1) != 0;
  if (Tin > 0)
    bf16_dense(b.core_n, HD, W.o_proj.w, HD, b.out, H, false, Tin, H, HD, true, 0, 0,
               !pc_.adp && Tin <= oproj_lean_max_t, oproj_ep);
}

// Attention DP, decode: every rank's rows of the layer input (b.x) gathered to every rank (Lamport,
// the MoE gather's buffers and state), this rank's head slice of in_proj for all of them (the
// prefill split's ks_ weights, 52.6 MB instead of the whole 204 MB), each owner's columns pushed
// into its b.proj rows.
void ModelRunner::kda_shard_in(int ki) {
  Buffers& b = *b_;
  const int H = cfg_.hidden, M = dp_tok_.total();
  k::dp_gather_lamport(b.ks_x, nullptr, nullptr, nullptr, b.x, nullptr, nullptr, nullptr,
                       k::dp_fmt_bf16(H), 0, dp_tok_, dp_peers_, dp_state_, pc_.rank, stream_);
  gemm_->mm_bf16(b.ks_x, H, ks_in_proj_[ki], H, b.ks_proj, ks_nin_, false, M, ks_nin_, H, stream_);
  k::KpxGeom g;
  g.heads = Hl_kda_;
  g.head_dim = cfg_.kda_head_dim;
  g.hs = ks_heads_;
  g.n_in = N_in_;
  g.nin = ks_nin_;
  k::kpx_exchange(b.proj, b.ks_proj, g, dp_tok_, kpx_peers_, kpx_state_, pc_.rank, stream_);
}

// Attention DP: every rank's prefill sequences through KDA layer li, this rank computing heads
// [h0, h0 + Hs) of all of them; td = this rank's decode rows (its prefill rows follow).
// 1) every rank's prefill rows of the layer input to every rank (a broadcast per prefilling rank);
// 2) this rank's head slice of in_proj (the tensor-parallel row layout) and of the gate projections
//    for all of them; 3) the owners' state / conv-state slices of the sequences with an earlier
//    state into the local slice pools (peer reads: the per-layer broadcast above orders them after
//    the owners' earlier writes), the short conv, the chunked recurrence, the snapshots (staged
//    locally), the slices back to the owners (peer writes; read again only in later steps);
// 4) this rank's heads' share of o_proj for every rank's rows, summed into each owner's b.out by a
//    reduce per prefilling rank (the tensor-parallel all-reduce's arithmetic).
void ModelRunner::kda_split(int li, const LayerW& L, int td) {
  Buffers& b = *b_;
  const KdaW& W = L.kda;
  const int ki = kda_index_[li];
  const int H = cfg_.hidden, D = cfg_.kda_head_dim, Hs = ks_heads_, HDs = Hs * D, nin = ks_nin_;
  const int dp = rc_.dp, me = pc_.rank, P = b.ks_P, B = b.ks_B, Wm1 = cfg_.kda_conv - 1;
  CHECK(b.ks_row0[me] == td, "attention DP split: this rank's prefill rows start after its decode rows");
  const bool xg = x_on_ && adp_xchg_env();
  // (sequence-parallel prefill: the gathered rows come from every rank's shard of the owner's
  // prefill rows, and every rank gets its shard's sums: a balanced all-gather / reduce-scatter)
  k::XSeg seg;
  seg.dp = dp;
  for (int r = 0; r < dp; ++r) {
    seg.n[r] = spa_on_ ? sp_n_[r] : b.ks_rows[r];
    seg.off[r] = spa_on_ ? sp_ko_ + sp_lo_[r] : b.ks_po[r];
  }
  CHECK(xg || !spa_on_, "sequence-parallel prefill needs the peer-memory exchanges");
  // (b.ks_out is rewritten only by the next split layer's o_proj, after its input all-gather)
  seg.reuse_after_xchg = true;
  // the state slices in (from the owner's pools) and out (after the scan) on side_stream_, beside
  // the input all-gather + projections and beside the output norm + o_proj (GLM_ADP_KS_SIDE=0:
  // in line); the out transfer joins before the output reduce, whose count-ins order it for the
  // owners like the in-line transfer
  static const bool ks_side = env_int("GLM_ADP_KS_SIDE", 1) != 0;
  const size_t soff = (size_t)ki * kda_state_ls_, coff = (size_t)ki * kda_conv_ls_;
  if (ks_side) {
    CUDA_CHECK(cudaEventRecord(ev_side_[0], stream_));
    CUDA_CHECK(cudaStreamWaitEvent(side_stream_, ev_side_[0], 0));
    k::kda_slice_xfer(kda_peers_, soff, coff, b.ks_state, b.ks_conv, b.ks_xg, b.ks_nxg, 0, ks_h0_,
                      Hl_kda_, Hs, D, Wm1, side_stream_);
    CUDA_CHECK(cudaEventRecord(ev_side_[1], side_stream_));
  }
  if (xg) {
    void* dst[k::kXMax];
    for (int r = 0; r < dp; ++r) dst[r] = x_peers_.ks_x[r];
    k::x_allgather(x_peers_, me, seg, b.x + (size_t)(spa_on_ ? sp_td_[me] : td) * H, dst,
                   (size_t)H * sizeof(bf16), ++x_ag_ep_, x_relay_ep_, stream_);
  } else {
    NCCL_CHECK(ncclGroupStart());
    for (int r = 0; r < dp; ++r)
      if (b.ks_rows[r] > 0) {
        bf16* dst = b.ks_x + (size_t)b.ks_po[r] * H;
        NCCL_CHECK(ncclBroadcast(r == me ? b.x + (size_t)td * H : dst, dst,
                                 (size_t)b.ks_rows[r] * H, ncclBfloat16, r, comm_, stream_));
      }
    NCCL_CHECK(ncclGroupEnd());
  }
  gemm_->mm_bf16(b.ks_x, H, ks_in_proj_[ki], H, b.ks_proj, nin, false, P, nin, H, stream_);
  const bf16* fa = b.ks_proj + 3 * HDs + Hs;
  gemm_->mm_bf16(fa, nin, W.f_b.w + (size_t)ks_h0_ * D * D, D, b.ks_g1, HDs, false, P, HDs, D,
                 stream_);
  gemm_->mm_bf16(fa + D, nin, W.g_b.w + (size_t)ks_h0_ * D * D, D, b.ks_g2, HDs, false, P, HDs, D,
                 stream_);
  if (ks_side)
    CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_side_[1], 0));
  else
    k::kda_slice_xfer(kda_peers_, soff, coff, b.ks_state, b.ks_conv, b.ks_xg, b.ks_nxg, 0, ks_h0_,
                      Hl_kda_, Hs, D, Wm1, stream_);
  const k::KdaSeqMeta meta{b.ks_cu, b.ks_slots, b.ks_has};
  k::kda_conv(b.ks_conv_out, b.ks_proj, nin, ks_conv_w_[ki], b.ks_conv, meta, B, 3 * HDs,
              cfg_.kda_conv, stream_, P, 0);
  // sequences of more than two chunks (the idle ranks' one-token dummies take one)
  int b_long = 0;
  for (int i = 0; i + 1 < (int)b.h_ks_seq_chunks.size(); ++i)
    b_long += b.h_ks_seq_chunks[i + 1] - b.h_ks_seq_chunks[i] > 2;
  k::kda_chunked(b.ks_core, b.ks_conv_out, b.ks_proj + 3 * HDs, nin, b.ks_g1, W.a_log + ks_h0_,
                 W.dt_bias + (size_t)ks_h0_ * D, b.ks_state, meta, b.ks_chunks, b.ks_seq_chunks,
                 b.ks_nchunks, b.ks_scratch, B, Hs, D, cfg_.kda_lower_bound, stream_, b.ks_snaps,
                 b.ks_nsnaps, -1, std::max(1, b_long));
  if (b.ks_nsnaps > 0)
    k::kda_snapshot(b.ks_state, b.ks_conv, k::kda_chunk_states(b.ks_scratch, b.ks_nchunks, Hs),
                    b.ks_proj, nin, b.ks_snaps, b.ks_nsnaps, Hs, D, 3 * HDs, cfg_.kda_conv, stream_);
  if (ks_side) {
    CUDA_CHECK(cudaEventRecord(ev_side_[2], stream_));
    CUDA_CHECK(cudaStreamWaitEvent(side_stream_, ev_side_[2], 0));
    k::kda_slice_xfer(kda_peers_, soff, coff, b.ks_state, b.ks_conv, b.ks_xs, b.ks_nxs, 1, ks_h0_,
                      Hl_kda_, Hs, D, Wm1, side_stream_);
    CUDA_CHECK(cudaEventRecord(ev_side_[3], side_stream_));
  } else {
    k::kda_slice_xfer(kda_peers_, soff, coff, b.ks_state, b.ks_conv, b.ks_xs, b.ks_nxs, 1, ks_h0_,
                      Hl_kda_, Hs, D, Wm1, stream_);
  }
  k::kda_out_norm(b.ks_core_n, b.ks_core, b.ks_g2, W.o_norm, P, Hs, D, cfg_.rms_eps, stream_);
  gemm_->mm_bf16(b.ks_core_n, HDs, W.o_proj.w + (size_t)ks_h0_ * D, Hl_kda_ * D, b.ks_out, H,
                 false, P, H, HDs, stream_);
  if (ks_side) CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_side_[3], 0));
  if (xg) {
    int oo[k::kXMax] = {};  // each owner's prefill rows follow its decode rows in its b.out
    for (int r = 0; r < dp; ++r) oo[r] = spa_on_ ? sp_td_[r] : b.ks_row0[r];
    k::x_reduce(x_peers_, me, seg, x_peers_.ks_out, x_peers_.out, oo, H, ++x_rs_ep_, stream_);
    return;
  }
  NCCL_CHECK(ncclGroupStart());
  for (int r = 0; r < dp; ++r)
    if (b.ks_rows[r] > 0) {
      bf16* src = b.ks_out + (size_t)b.ks_po[r] * H;
      NCCL_CHECK(ncclReduce(src, r == me ? b.out + (size_t)td * H : src, (size_t)b.ks_rows[r] * H,
                            ncclBfloat16, ncclSum, r, comm_, stream_));
    }
  NCCL_CHECK(ncclGroupEnd());
}

// Attention DP indexer split (is_on_ steps), called by every rank at the same layers. Send half
// (after the layer's cache update and indexer queries, before the local selection): the owner
// stages its prefill sequences' pool keys of MLA layer mi and packs their head weights; one group
// broadcasts the pool keys and sends each part's queries / head weights to its rank. Select half
// (after the local selection, where the owner did its own part): every other rank selects its
// part, a second group returns the selections into the owner's b.sel rows.
void ModelRunner::idx_split(int mi, int kgw_ld, int stride, bool select, bool ms) {
  Buffers& b = *b_;
  const int dp = rc_.dp, me = pc_.rank, o = b.is_owner, C = b.is_C, H = cfg_.idx_heads;
  const size_t qrow = (size_t)H * cfg_.idx_head_dim;
  auto part = [&](int r, int& lo, int& n) {
    lo = std::min(b.is_P, is_part(r) * C);
    n = std::min(b.is_P, lo + C) - lo;
  };
  int lo = 0, n = 0;
  if (!select) {
    if (me == o) {
      k::cache_stage(b.is_pool, mla_pool_[mi], (size_t)k::kPoolsPerPage * k::kIdxDim,
                     b.block_tables, rc_.max_blocks_per_seq, b.is_stage, b.is_nseq, b.is_pages,
                     stream_);
      CUDA_CHECK(cudaMemcpy2DAsync(b.is_w, H * sizeof(float),
                                   b.kgw + (size_t)b.is_row0 * kgw_ld + 2 * cfg_.idx_head_dim,
                                   kgw_ld * sizeof(float), H * sizeof(float), b.is_P,
                                   cudaMemcpyDeviceToDevice, stream_));
      if (ms)
        k::cache_stage(b.is_lat, mla_latent_[mi], (size_t)k::kMlaBlock * k::kLatent,
                       b.block_tables, rc_.max_blocks_per_seq, b.is_stage, b.is_nseq, b.is_pages,
                       stream_);
    }
    const int ql = cfg_.q_lora;
    NCCL_CHECK(ncclGroupStart());
    NCCL_CHECK(ncclBroadcast(b.is_pool, b.is_pool,
                             (size_t)b.is_pages * k::kPoolsPerPage * k::kIdxDim, ncclBfloat16, o,
                             comm_, stream_));
    if (ms)
      NCCL_CHECK(ncclBroadcast(b.is_lat, b.is_lat, (size_t)b.is_pages * k::kMlaBlock * k::kLatent,
                               ncclBfloat16, o, comm_, stream_));
    if (me == o) {
      for (int r = 0; r < dp; ++r) {
        part(r, lo, n);
        if (r == o || n <= 0) continue;
        if (!(ms && adp_split_qr()))
          NCCL_CHECK(ncclSend(b.q_idx + (size_t)(b.is_row0 + lo) * qrow, n * qrow, ncclBfloat16,
                              r, comm_, stream_));
        NCCL_CHECK(ncclSend(b.is_w + (size_t)lo * H, (size_t)n * H, ncclFloat32, r, comm_,
                            stream_));
        if (ms)
          NCCL_CHECK(ncclSend(b.q_resid + (size_t)(b.is_row0 + lo) * ql, (size_t)n * ql,
                              ncclBfloat16, r, comm_, stream_));
      }
    } else {
      part(me, lo, n);
      if (n > 0) {
        if (!(ms && adp_split_qr()))
          NCCL_CHECK(ncclRecv(b.is_q, n * qrow, ncclBfloat16, o, comm_, stream_));
        NCCL_CHECK(ncclRecv(b.is_w, (size_t)n * H, ncclFloat32, o, comm_, stream_));
        if (ms) NCCL_CHECK(ncclRecv(b.is_qr, (size_t)n * ql, ncclBfloat16, o, comm_, stream_));
      }
    }
    NCCL_CHECK(ncclGroupEnd());
    return;
  }
  part(me, lo, n);
  if (me != o && n > 0) {
    // this rank's part: tiles relative to it, positions and staging base per row; runs of whole
    // tiles whose score rows fit the scratch (as the local selection)
    k::MlaTokMeta m{b.is_slot, b.is_pos, b.is_bt, 1};
    const auto& tiles = b.h_is_tiles;
    const int rows_cap = (int)(((size_t)b.score_rows * b.max_pools) / stride);
    for (size_t i0 = 0; i0 < tiles.size();) {
      const int row0 = tiles[i0].x;
      size_t i1 = i0 + 1;
      while (i1 < tiles.size() && tiles[i1].x + tiles[i1].y - row0 <= rows_cap) ++i1;
      const int ntok = tiles[i1 - 1].x + tiles[i1 - 1].y - row0;
      k::kpool_select_tiled(b.is_sel, b.scores, b.is_q, b.is_w, H, b.is_pool, m, b.is_tiles + i0,
                            (int)(i1 - i0), row0, ntok, stride, H, stream_,
                            (int64_t)b.is_rows_cap * H,
                            (int64_t)b.is_pages_cap * k::kPoolsPerPage);
      i0 = i1;
    }
  }
  // (MLA split: every rank attends its part with its own selections; the check compares them all)
  if (ms && !b.is_ref_tiles) return;
  NCCL_CHECK(ncclGroupStart());
  if (me == o) {
    for (int r = 0; r < dp; ++r) {
      part(r, lo, n);
      if (r == o || n <= 0) continue;
      NCCL_CHECK(ncclRecv(b.sel + (size_t)(b.is_row0 + lo) * k::kSelPools,
                          (size_t)n * k::kSelPools, ncclInt32, r, comm_, stream_));
    }
  } else if (n > 0) {
    NCCL_CHECK(ncclSend(b.is_sel, (size_t)n * k::kSelPools, ncclInt32, o, comm_, stream_));
  }
  NCCL_CHECK(ncclGroupEnd());
}

void ModelRunner::mla_tail(const MlaW& W, int n, const bf16* qr, const int* sel,
                           const k::MlaTokMeta& m, const bf16* cache, int64_t crows, bf16* out) {
  Buffers& b = *b_;
  if (n <= 0) return;
  const int H = cfg_.hidden, ql = cfg_.q_lora, kl = cfg_.kv_lora, Hm = Hl_mla_;
  const int nope = cfg_.qk_nope, vh = cfg_.v_head;
  bf16_dense(qr, ql, W.q_b16.w, ql, b.q, Hm * nope, false, n, Hm * nope, ql);
  gemm_->mm_bf16_batched(b.q, Hm * nope, nope, W.w_kc, kl, (long long)nope * kl, false, b.q_lat,
                         Hm * kl, kl, n, kl, nope, Hm, stream_);
  const size_t wsb = b.scores_bytes;
  CHECK(k::sparse_mla_attn_fmla(b.o_lat, b.q_lat, cache, crows, sel, m, n, Hm,
                                1.f / sqrtf((float)nope), b.scores, wsb, sm_count_, stream_),
        "MLA split: FlashMLA sparse attention unavailable");
  gemm_->mm_bf16_batched(b.o_lat, Hm * kl, kl, W.w_vc, kl, (long long)vh * kl, true, b.o, Hm * vh,
                         vh, n, vh, kl, Hm, stream_);
  bf16_dense(b.o, Hm * vh, W.o_proj16.w, Hm * vh, out, H, false, n, H, Hm * vh);
}

// GLM_IDXQ_SPLIT_ROWS (default 1): with the selection split over the tensor-parallel ranks, the
// indexer queries of this rank's rows only
static bool idxq_split_rows() {
  static const bool on = env_int("GLM_IDXQ_SPLIT_ROWS", 1) != 0;
  return on;
}

void ModelRunner::layer_mla(int li, int mi, const MlaW& W, int T, bool need_sel,
                            const int* tok_slot, const int* positions, bool share) {
  Buffers& b = *b_;
  const int H = cfg_.hidden, ql = cfg_.q_lora, kl = cfg_.kv_lora, Hm = Hl_mla_;
  const int nope = cfg_.qk_nope, vh = cfg_.v_head;
  const int kgw_ld = 2 * cfg_.idx_head_dim + cfg_.idx_heads;
  (void)li;
  // decode-sized passes (GLM_MLA_FORK): the indexer branch (idx_kgw, cache update, idx_wq,
  // selection) on the side stream, overlapping qkv_a / norms and q_b / absorb; joined before the
  // attention. Same kernels and inputs: bitwise the serial order's results.
  const bool fork =
      mla_fork_max_t() > 0 && T <= mla_fork_max_t() && need_sel && b.idx_split == 0 && !is_on_;
  // run f on the side stream (with its own cuBLASLt workspace)
  auto on_side = [&](auto&& f) {
    std::swap(stream_, side_stream_);
    std::swap(gemm_, gemm2_);
    f();
    std::swap(gemm_, gemm2_);
    std::swap(stream_, side_stream_);
  };
  if (!tok_slot) tok_slot = b.token_slot;
  if (!positions) positions = b.positions;
  k::MlaTokMeta meta{tok_slot, positions, b.block_tables, rc_.max_blocks_per_seq};
  // the step's uploaded positions / slots, and the chained MTP passes' device-built ones when final at the pass's
  // start (mtp_meta_pre_): decode kernels may read them before their PDL wait (GLM_MLA_META_PRE=0: never)
  meta.pre = mla_meta_pre() && ((positions == b.positions && tok_slot == b.token_slot) || mtp_meta_pre_);
  // the indexer's cache update right after its key projection (mla_early_idx)
  const bool early = fork && mla_early_idx() && T <= k::kCacheFuseMaxT;
  // token-split attention (ts_on_: the decoder's MLA layers of a sequence-parallel step): this
  // rank attends its rows [ts_q0, ts_q0 + ts_tr) with every head, one CTA per token (the TP4
  // query tiles of 4 tokens x 16 heads attend the union of the 4 tokens' pools: ~2x the rows of
  // one token's selection at 110K); the selection split's rows are the same rows (no all-gather)
  const int ts_tq = cdiv(T, pc_.tp), ts_q0 = pc_.rank * ts_tq;
  const int ts_tr = std::max(0, std::min(ts_tq, T - ts_q0));
  const bool ts = (li >= 0 ? ts_on_ : ts_step_) && !share && positions == b.positions &&
                  tok_slot == b.token_slot && b.num_attn_tiles > 0 && W.w_kc_all != nullptr &&
                  W.w_vc_all != nullptr && b.idx_split == ts_tq &&
                  k::sparse_mla_fmla_on(cfg_.num_heads) &&
                  k::sparse_mla_fmla_ws_bytes(ts_tq, cfg_.num_heads) <= b.scores_bytes;
  auto fork_side = [&] {
    CUDA_CHECK(cudaEventRecord(ev_fork_, stream_));
    CUDA_CHECK(cudaStreamWaitEvent(side_stream_, ev_fork_, 0));
    on_side([&] {
      bf16_dense(b.x, H, W.idx_kgw.w, H, b.kgw, kgw_ld, true, T, kgw_ld, H);
      if (early)
        CHECK(k::mla_cache_update(mla_latent_[mi], mla_pool_[mi], mla_kg_ring_[mi], nullptr, b.kgw,
                                  kgw_ld, W.idx_kn_w, W.idx_kn_b, W.idx_ape, meta, T, stream_),
              "fused cache update");
    });
  };
  // BF16 projections (NVFP4 checkpoint: attention unquantized) or FP8 ones
  const bool w16 = W.fmt == WFmt::kBf16;
  // qkv_a's weights all in shared memory (gemv_pre on up to GLM_MLA_QKVA_PRE_CTAS = 136 CTAs, staged
  // during the boundary before the PDL wait) instead of the streamed GEMV, for steps of up to
  // GLM_MLA_QKVA_PRE_MAX_T = 4 tokens (one session, MTP 3: TP4 + MoE TP decode step -0.7%, every round
  // of 5; at 8 tokens +0.4%; 0: off)
  static const int qkva_pre = env_int("GLM_MLA_QKVA_PRE_CTAS", 136);
  static const int qkva_max_t = env_int("GLM_MLA_QKVA_PRE_MAX_T", 4);
  // GN (a chained MTP pass with the shared selection, gn_pend_ set by mtp_pass, which then skipped the input projection's
  // exchange + norm): that work inside qkv_a's GEMV (k::mtp_gn_qkv); the side stream's indexer key projection, which
  // reads its x, forks after it, and the attention -- which reads none of the side stream's outputs in such a pass --
  // joins the side stream only after its launch (before the w_vc). Else (or if this pass cannot take it) as before.
  const bool gn = gn_pend_ && fork && early && share && w16 && T <= qkva_max_t && qkva_pre > 0 &&
                  k::mtp_gn_ok(T, H, pc_.tp, ar_max_elems_, ql + kl, H);
  if (gn_pend_ && !gn)  // (the gathering form, skipped by mtp_pass)
    k::mtp_lamport_norm(T, H, true, ar_peers_, ar_epochs_, pc_.rank, pc_.tp, ar_max_elems_, ar_max_blocks_,
                        gn_args_.resid, true, gn_args_.w, gn_args_.out, nullptr, nullptr, gn_args_.eps, gn_late_,
                        stream_);
  gn_pend_ = false;
  if (fork && !gn) fork_side();
  if (gn) {
    k::GemvPreArgs a;
    a.A = nullptr;
    a.W = W.qkv_a16.w;
    a.ldw = H;
    a.D = b.qkva;
    a.ldd = ql + kl;
    a.M = T;
    a.N = ql + kl;
    a.K = H;
    a.late_trigger = env_int("GLM_GEMV_PRE_LATE", 1) != 0;
    k::mtp_gn_qkv(a, gn_args_, stream_);
    fork_side();
  } else if (w16) {
    bf16_dense(b.x, H, W.qkv_a16.w, H, b.qkva, ql + kl, false, T, ql + kl, H, true,
               T <= qkva_max_t ? qkva_pre : 0);
  } else {
    fp8_dense(b.xq, b.xs, W.qkv_a, b.qkva, ql + kl, T);  // b.xq/b.xs from the mHC boundary
  }
  // q / latent norms and the FP8 quantization of q for q_b (q_resid also feeds the indexer); early:
  // the latent rows straight into the cache
  // (GLM_MTP_QN, default 1: a pass with the shared selection -- q_resid then feeds only mla_qba -- runs both norms in
  // mla_qba's NQ instance instead (k::QbaNorm: the q rows normalized by every CTA, the latent rows into the cache by one;
  // bitwise mla_qkv_norm), one dependent hop fewer)
  static const bool qn_env = env_int("GLM_MTP_QN", 1) != 0;
  const bool qn = qn_env && share && w16 && early && !ts && W.w_kcT != nullptr && Hm == 16 &&
                  !pc_.adp && mla_qba_on() && k::mla_qba_sig_ok() && k::mla_qba_fits(T, Hm, ql, nope, kl);
  if (!qn)
    k::mla_qkv_norm(b.q_resid, ql, w16 ? nullptr : b.qrq, w16 ? nullptr : b.qrs, b.latent, kl,
                    b.qkva, ql + kl, W.q_a_norm, W.kv_a_norm, T, ql, kl, cfg_.rms_eps, stream_,
                    early ? mla_latent_[mi] : nullptr, early ? &meta : nullptr);
  if (!fork) bf16_dense(b.x, H, W.idx_kgw.w, H, b.kgw, kgw_ld, true, T, kgw_ld, H);
  // share (chained MTP passes, GLM_MTP_IDX_SHARE): the selection of the draft loop's first pass is
  // reused, so neither the indexer query nor the selection runs (the cache update still does)
  const bool sel_here = need_sel && !share;
  const bool idxq_main = fork && sel_here && mla_idxq_main();
  if (fork) {
    CUDA_CHECK(cudaEventRecord(ev_q_, stream_));
    CUDA_CHECK(cudaStreamWaitEvent(side_stream_, ev_q_, 0));
    if (idxq_main) {
      bf16_dense(b.q_resid, ql, W.idx_wq.w, ql, b.q_idx, W.idx_wq.n, false, T, W.idx_wq.n, ql);
      CUDA_CHECK(cudaEventRecord(ev_qi_, stream_));
    }
    std::swap(stream_, side_stream_);
    std::swap(gemm_, gemm2_);
  }
  // the step's latent rows and indexer keys into the caches (one launch for decode-sized steps)
  if (early) {
  } else if (!k::mla_cache_update(mla_latent_[mi], mla_pool_[mi], mla_kg_ring_[mi], b.latent,
                                  b.kgw, kgw_ld, W.idx_kn_w, W.idx_kn_b, W.idx_ape, meta, T,
                                  stream_)) {
    k::mla_append(mla_latent_[mi], b.kg_step, b.latent, b.kgw, kgw_ld, W.idx_kn_w, W.idx_kn_b,
                  meta, T, stream_);
    k::kpool_update(mla_pool_[mi], mla_kg_ring_[mi], b.kg_step, W.idx_ape, meta, T, stream_);
    k::kg_ring_store(mla_kg_ring_[mi], b.kg_step, meta, T, stream_);
  }
  // attention DP indexer split steps: this call of the step's own tokens takes part (idx_split)
  const bool is_here = is_on_ && positions == b.positions && tok_slot == b.token_slot && !share;
  const bool ms_here = is_here && ms_on_ && W.fmt == WFmt::kBf16;
  // (the scoring kernel's completion as an event for the main stream's q_b: fork + tiled selection)
  const bool score_ev_on = fork && mla_qb_after_score();
  bool score_ev = false;
  // the decode top-k folded into the attention's 16-CTA clusters (k::sparse_mla_attn_sel, GLM_MLA_SELK, default 1;
  // 0: kpool_topk + the CLW attention): for the fork's tensor-parallel decode passes of <= GLM_MLA_SELK_MAX_T (4)
  // tokens with mla_qba (whose SIG instance it waits for), launched on the side stream right after the scoring in the
  // top-k's place: its clusters take the scoring's SMs before mla_qba launches, select and gather while q_b streams,
  // and the main stream's w_vc keeps a programmatic edge (ev_sel_ recorded as the launch's programmatic event)
  static const int selk_env = env_int("GLM_MLA_SELK", 1);
  static const int selk_max_t = env_int("GLM_MLA_SELK_MAX_T", 4);
  const bool selk_ok = selk_env > 0 && fork && sel_here && T <= selk_max_t && !ts && !pc_.adp && Hm == 16 &&
                       W.fmt == WFmt::kBf16 && W.w_kcT != nullptr && mla_qba_on() && k::mla_qba_sig_ok() &&
                       k::mla_qba_fits(T, Hm, ql, nope, kl) && b.idx_split == 0 && !is_here &&
                       k::sparse_mla_sel_fits(T, Hm, b.max_pools) && mla_meta_pre() &&
                       positions == b.positions && tok_slot == b.token_slot;
  bool selk = false;                 // (launched)
  cudaEvent_t selk_pev = ev_sel_;    // (nullptr once recorded by the launch)
  unsigned* selk_cnt = b.selk_cnt + 2 * (size_t)mi;
  auto selk_launch = [&](int stride, bool one_run) {
    if (!one_run) return false;
    const int sm_stride = stride;
    return k::sparse_mla_attn_sel(b.o_lat, b.q_lat, mla_latent_[mi], b.sel, meta, T, Hm, 1.f / sqrtf((float)nope),
                                  stream_, b.scores, sm_stride, b.max_pools, selk_cnt, 4 * Hm, &selk_pev);
  };
  // indexer selection is only needed once some token sees more than 512 complete pools
  if (sel_here) {
    // (MLA split with peers projecting their parts' queries: the owner's rows end with part 0)
    const int Tq = ms_here && adp_split_qr() && pc_.rank == b.is_owner && !b.is_ref_tiles
                       ? b.is_row0 + std::min(b.is_P, b.is_C) : T;
    // (tensor parallelism, split selection: only this rank's rows are scored here)
    const int Cs = b.idx_split, rs = pc_.attn_rank();
    const bool split_rows = !pc_.adp && Cs > 0 && positions == b.positions &&
                            b.idx_tiles_T == T && !b.h_idx_tiles.empty() && idxq_split_rows();
    if (idxq_main) {
      CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_qi_, 0));
    } else if (split_rows) {
      const int r0 = std::min(T, rs * Cs), n = std::min(T, r0 + Cs) - r0;
      if (n > 0)
        bf16_dense(b.q_resid + (size_t)r0 * ql, ql, W.idx_wq.w, ql, b.q_idx + (size_t)r0 * W.idx_wq.n,
                   W.idx_wq.n, false, n, W.idx_wq.n, ql);
    } else {
      bf16_dense(b.q_resid, ql, W.idx_wq.w, ql, b.q_idx, W.idx_wq.n, false, Tq, W.idx_wq.n, ql);
    }
  }
  if (is_here) idx_split(mi, kgw_ld, b.is_stride, false, ms_here);
  if (ms_here && adp_split_qr() && pc_.rank != b.is_owner) {  // this part's indexer queries
    const int lo = std::min(b.is_P, is_part(pc_.rank) * b.is_C), n = std::min(b.is_P, lo + b.is_C) - lo;
    if (n > 0)
      bf16_dense(b.is_qr, ql, W.idx_wq.w, ql, b.is_q, W.idx_wq.n, false, n, W.idx_wq.n, ql);
  }
  if (sel_here) {
    const int ihd = cfg_.idx_heads * cfg_.idx_head_dim;
    const auto& tiles = b.h_idx_tiles;
    if (positions == b.positions && b.idx_tiles_T == T && (!tiles.empty() || is_here)) {
      // the step's own tokens: query-tiled scoring (pool keys streamed once per tile), in runs
      // of whole tiles whose score rows fit the scratch
      const int stride = b.score_stride > 0 ? b.score_stride : b.max_pools;
      const int rows_cap = (int)(((size_t)b.score_rows * b.max_pools) / stride);
      size_t ia = 0, ib = tiles.size();
      const int C = b.idx_split, r = pc_.attn_rank();
      if (C > 0) {  // this rank's tiles: those starting in [r C, (r + 1) C)
        auto first_at = [&](int row) {
          return (size_t)(std::lower_bound(tiles.begin(), tiles.end(), row,
                                           [](const int2& a, int v) { return a.x < v; }) -
                          tiles.begin());
        };
        ia = first_at(r * C);
        ib = first_at((r + 1) * C);
      }
      for (size_t i0 = ia; i0 < ib;) {
        const int row0 = tiles[i0].x;
        size_t i1 = i0 + 1;
        while (i1 < ib && tiles[i1].x + tiles[i1].y - row0 <= rows_cap) ++i1;
        const int ntok = tiles[i1 - 1].x + tiles[i1 - 1].y - row0;
        // (SEL: one run of every token)
        const bool one_run = selk_ok && C == 0 && i0 == ia && i1 == ib && row0 == 0 && ntok == T;
        k::kpool_select_tiled(b.sel, b.scores, b.q_idx, b.kgw + 2 * cfg_.idx_head_dim, kgw_ld,
                              mla_pool_[mi], meta, b.idx_tiles + i0, (int)(i1 - i0), row0, ntok,
                              stride, cfg_.idx_heads, stream_,
                              (int64_t)rc_.max_num_tokens * cfg_.idx_heads,
                              (int64_t)(rc_.num_pages + 1) * k::kPoolsPerPage,
                              score_ev_on ? ev_score_ : nullptr, one_run);
        if (one_run) {
          selk = selk_launch(stride, true);
          CHECK(selk, "sparse_mla_attn_sel: not launched after a score-only selection");
        }
        score_ev = score_ev_on;
        i0 = i1;
      }
      // every rank's rows to every rank (in place: rank r's block at r C); with the token-split
      // attention each rank reads only its own rows (the MTP layer's selections also seed the
      // chained passes' shared selection: gathered)
      if (C > 0 && (!ts || li < 0))
        NCCL_CHECK(ncclAllGather(b.sel + (size_t)r * C * k::kSelPools, b.sel,
                                 (size_t)C * k::kSelPools, ncclInt32, comm_, stream_));
    } else if (T <= b.max_unit_tiles && T <= b.score_rows) {
      // other tokens (the chained MTP passes: one per sequence): one-token tiles
      k::kpool_select_tiled(b.sel, b.scores, b.q_idx, b.kgw + 2 * cfg_.idx_head_dim, kgw_ld,
                            mla_pool_[mi], meta, b.unit_tiles, T, 0, T,
                            b.score_stride > 0 ? b.score_stride : b.max_pools, cfg_.idx_heads,
                            stream_, (int64_t)rc_.max_num_tokens * cfg_.idx_heads,
                            (int64_t)(rc_.num_pages + 1) * k::kPoolsPerPage,
                            score_ev_on ? ev_score_ : nullptr);
      score_ev = score_ev_on;
    } else {
      for (int t0 = 0; t0 < T; t0 += b.score_rows) {
        const int n = std::min(b.score_rows, T - t0);
        k::MlaTokMeta m2{tok_slot + t0, positions + t0, b.block_tables,
                         rc_.max_blocks_per_seq};
        k::kpool_select(b.sel + (size_t)t0 * k::kSelPools, b.scores, b.q_idx + (size_t)t0 * ihd,
                        b.kgw + (size_t)t0 * kgw_ld + 2 * cfg_.idx_head_dim, kgw_ld, mla_pool_[mi],
                        m2, n, b.max_pools, cfg_.idx_heads, stream_);
      }
    }
  }
  if (is_here) idx_split(mi, kgw_ld, b.is_stride, true, ms_here);
  if (is_here && b.is_ref_tiles && pc_.rank == b.is_owner) {
    // (check) the unsplit selection of the owner's prefill rows, compared as sorted sets
    const auto& tiles = b.h_is_ref_tiles;
    const int stride = b.score_stride > 0 ? b.score_stride : b.max_pools;
    const int rows_cap = (int)(((size_t)b.score_rows * b.max_pools) / stride);
    for (size_t i0 = 0; i0 < tiles.size();) {
      const int row0 = tiles[i0].x;
      size_t i1 = i0 + 1;
      while (i1 < tiles.size() && tiles[i1].x + tiles[i1].y - row0 <= rows_cap) ++i1;
      const int ntok = tiles[i1 - 1].x + tiles[i1 - 1].y - row0;
      k::kpool_select_tiled(b.is_ref_sel, b.scores, b.q_idx, b.kgw + 2 * cfg_.idx_head_dim, kgw_ld,
                            mla_pool_[mi], meta, b.is_ref_tiles + i0, (int)(i1 - i0), row0, ntok,
                            stride, cfg_.idx_heads, stream_,
                            (int64_t)rc_.max_num_tokens * cfg_.idx_heads,
                            (int64_t)(rc_.num_pages + 1) * k::kPoolsPerPage);
      i0 = i1;
    }
    const size_t nr = (size_t)b.is_P * k::kSelPools, off = (size_t)b.is_row0 * k::kSelPools;
    std::vector<int> a(nr), r(nr);
    CUDA_CHECK(cudaMemcpyAsync(a.data(), b.sel + off, nr * sizeof(int), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(r.data(), b.is_ref_sel + off, nr * sizeof(int),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    int rows = 0, bad = 0, first_bad = -1, ties = 0;
    for (int t = 0; t < b.is_P; ++t) {
      if ((b.h_is_ref_pos[t] + 1) / k::kKpool <= k::kSelPools) continue;
      ++rows;
      auto ab = a.begin() + (size_t)t * k::kSelPools, ae = ab + k::kSelPools;
      auto rb = r.begin() + (size_t)t * k::kSelPools, re = rb + k::kSelPools;
      std::sort(ab, ae);
      std::sort(rb, re);
      if (std::equal(ab, ae, rb)) continue;
      ++bad;
      if (first_bad < 0) first_bad = t;
      // the row's scores again (one one-token tile into score row 0): a mismatch is a tie if every
      // pool in only one of the two sets scores exactly the 512th largest score
      const int2 one = make_int2(b.is_row0 + t, 1);
      int2* one_d = b.is_ref_tiles + rc_.max_num_tokens;
      CUDA_CHECK(cudaMemcpyAsync(one_d, &one, sizeof(int2), cudaMemcpyHostToDevice, stream_));
      k::kpool_select_tiled(b.is_ref_sel, b.scores, b.q_idx, b.kgw + 2 * cfg_.idx_head_dim, kgw_ld,
                            mla_pool_[mi], meta, one_d, 1, b.is_row0 + t, 1, stride,
                            cfg_.idx_heads, stream_, (int64_t)rc_.max_num_tokens * cfg_.idx_heads,
                            (int64_t)(rc_.num_pages + 1) * k::kPoolsPerPage);
      const int np = (b.h_is_ref_pos[t] + 1) / k::kKpool;
      std::vector<float> sc(np);
      CUDA_CHECK(cudaMemcpyAsync(sc.data(), b.scores, np * sizeof(float), cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      std::vector<float> srt(sc);
      std::nth_element(srt.begin(), srt.begin() + (k::kSelPools - 1), srt.end(), std::greater<float>());
      const float thr = srt[k::kSelPools - 1];
      std::vector<int> d;
      std::set_symmetric_difference(ab, ae, rb, re, std::back_inserter(d));
      bool tie = true;
      for (int pidx : d) tie &= pidx >= 0 && pidx < np && sc[pidx] == thr;
      ties += tie;
      if (!tie)
        fprintf(stderr, "IDX_SPLIT_CHECK row %d: %zu pools differ, not a tie (thr %.9g)\n", t, d.size(), thr);
    }
    fprintf(stderr, "IDX_SPLIT_CHECK rank %d layer %d rows %d selected %d mismatched %d (ties %d, first %d)\n",
            pc_.rank, mi, b.is_P, rows, bad, ties, first_bad);
  }
  if (fork) {  // back on the main stream; the side stream's work joins before the attention
    std::swap(gemm_, gemm2_);
    std::swap(stream_, side_stream_);
    // (SEL: ev_sel_ recorded by the attention's launch as its programmatic event, unless PDL is off)
    if (!selk || selk_pev) CUDA_CHECK(cudaEventRecord(ev_sel_, side_stream_));
  }
  const int ms_lo = ms_here ? std::min(b.is_P, is_part(pc_.rank) * b.is_C) : 0;
  const int ms_n = ms_here ? std::min(b.is_P, ms_lo + b.is_C) - ms_lo : 0;
  if (ms_here && pc_.rank == b.is_owner) {
    // MLA split, the owner: its decode rows and its own part; the other parts' output rows from
    // their ranks
    const int64_t crows = (int64_t)(rc_.num_pages + 1) * k::kMlaBlock;
    auto rows = [&](int r0, int n) {
      k::MlaTokMeta m = meta;
      m.token_seq += r0;
      m.positions += r0;
      mla_tail(W, n, b.q_resid + (size_t)r0 * ql, b.sel + (size_t)r0 * k::kSelPools, m,
               mla_latent_[mi], crows, b.out + (size_t)r0 * H);
    };
    rows(0, b.is_row0 + ms_n);  // (its decode rows, then part 0)
    NCCL_CHECK(ncclGroupStart());
    for (int r = 0; r < rc_.dp; ++r) {
      const int lo = std::min(b.is_P, is_part(r) * b.is_C), n = std::min(b.is_P, lo + b.is_C) - lo;
      if (r == pc_.rank || n <= 0) continue;
      NCCL_CHECK(ncclRecv(b.out + (size_t)(b.is_row0 + lo) * H, (size_t)n * H, ncclBfloat16, r,
                          comm_, stream_));
    }
    NCCL_CHECK(ncclGroupEnd());
    if (b.is_ref_out) {
      // (check) the unsplit tail of all its prefill rows vs the assembled rows: relative error
      k::MlaTokMeta m = meta;
      m.token_seq += b.is_row0;
      m.positions += b.is_row0;
      mla_tail(W, b.is_P, b.q_resid + (size_t)b.is_row0 * ql, b.sel + (size_t)b.is_row0 * k::kSelPools,
               m, mla_latent_[mi], crows, b.is_ref_out);
      const size_t ne = (size_t)b.is_P * H;
      std::vector<bf16> a(ne), r(ne);
      CUDA_CHECK(cudaMemcpyAsync(a.data(), b.out + (size_t)b.is_row0 * H, ne * sizeof(bf16),
                                 cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaMemcpyAsync(r.data(), b.is_ref_out, ne * sizeof(bf16), cudaMemcpyDeviceToHost,
                                 stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      std::vector<double> pmax(rc_.dp, 0.0), pdiff(rc_.dp, 0.0), psum(rc_.dp, 0.0);
      for (size_t i = 0; i < ne; ++i) {
        const int part = std::min(rc_.dp - 1, (int)(i / H) / b.is_C);
        const double x = __bfloat162float(a[i]), y = __bfloat162float(r[i]);
        pmax[part] = std::max(pmax[part], std::fabs(y));
        pdiff[part] = std::max(pdiff[part], std::fabs(x - y));
        psum[part] += std::fabs(x - y);
      }
      for (int p = 0; p < rc_.dp; ++p)
        fprintf(stderr, "MLA_SPLIT_CHECK rank %d layer %d part %d: max |diff| %.4g (max |ref| %.4g), "
                "mean |diff| %.3g\n", pc_.rank, mi, p, pdiff[p], pmax[p],
                psum[p] / std::max<double>(1.0, (double)std::min(b.is_C, b.is_P - p * b.is_C) * H));
    }
    return;
  }
  if (score_ev) CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_score_, 0));
  // (token-split with every head's q_b: q of every head for this rank's rows only, below)
  const bool ts_qb = ts && w16 && W.q_b16_all != nullptr;
  // (q_b and the absorb in one launch, below)
  const bool qba = !ts && w16 && W.w_kcT != nullptr && Hm == 16 && !pc_.adp && mla_qba_on() &&
                   k::mla_qba_fits(T, Hm, ql, nope, kl);
  CHECK(!qn || qba, "MLA: the NQ norms without mla_qba");
  if (ts_qb || qba) {
  } else if (w16) {
    bf16_dense(b.q_resid, ql, W.q_b16.w, ql, b.q, Hm * nope, false, T, Hm * nope, ql);
  } else {
    fp8_dense(b.qrq, b.qrs, W.q_b, b.q, Hm * nope, T);
  }
  if (ts) {
    const int Hf = cfg_.num_heads;
    if (ts_qb) {
      // this rank's x is consumed (the peers' output rows may land in it), then q of every head
      k::mla_ts_ready(ts_peers_, pc_.tp, pc_.rank, ts_state_, stream_);
      if (ts_tr > 0)
        bf16_dense(b.q_resid + (size_t)ts_q0 * ql, ql, W.q_b16_all, ql, b.q, Hf * nope, false, ts_tr,
                   Hf * nope, ql);
    } else {
      // every rank's heads of this rank's rows (b.out: [ts_tq][Hf nope], free until o_proj)
      k::mla_ts_q_push(ts_peers_, pc_.tp, pc_.rank, b.q, T, ts_tq, Hm * nope, ts_state_, stream_);
    }
    if (ts_tr > 0) {
      gemm_->mm_bf16_batched(ts_qb ? b.q : b.out, Hf * nope, nope, W.w_kc_all, kl,
                             (long long)nope * kl, false, b.q_lat, Hf * kl, kl, ts_tr, kl, nope, Hf,
                             stream_);
      k::MlaTokMeta mq = meta;
      mq.token_seq += ts_q0;
      mq.positions += ts_q0;
      CHECK(k::sparse_mla_attn_fmla(b.o_lat, b.q_lat, mla_latent_[mi],
                                    (int64_t)(rc_.num_pages + 1) * k::kMlaBlock,
                                    b.sel + (size_t)ts_q0 * k::kSelPools, mq, ts_tr, Hf,
                                    1.f / sqrtf((float)nope), b.scores, b.scores_bytes, sm_count_,
                                    stream_),
            "token-split MLA attention");
      gemm_->mm_bf16_batched(b.o_lat, Hf * kl, kl, W.w_vc_all, kl, (long long)vh * kl, true, b.o,
                             Hf * vh, vh, ts_tr, vh, kl, Hf, stream_);
    }
    if (ts_qb && li >= 0 && W.o_proj16_all != nullptr) {
      // (GLM_MLA_TS_OPROJ) every head's o_proj on this rank's rows: their b.out rows hold the
      // sublayer's sum (no reduce-scatter at the boundary); every rank's projections must be done
      // before the boundary's all-gather stores into its x
      if (ts_tr > 0)
        bf16_dense(b.o, Hf * vh, W.o_proj16_all, Hf * vh, b.out + (size_t)ts_q0 * H, H, false, ts_tr,
                   H, Hf * vh);
      k::mla_ts_wait_ready(ts_peers_, pc_.tp, pc_.rank, ts_state_, stream_);
      ts_summed_ = true;
      return;
    }
    // each rank's head columns of these rows back: b.x = this rank's heads' output, every row
    k::mla_ts_o_push(ts_peers_, pc_.tp, pc_.rank, b.o, ts_tr, ts_tq, Hm * vh, ts_state_, stream_,
                     ts_qb);
    static const bool ts_check = getenv("GLM_MLA_TS_CHECK") != nullptr;
    if (ts_check && need_sel && b.idx_split > 0) {
      // (check) this rank's heads through the query-tiled union kernel for every row vs b.x
      const int C = b.idx_split, r = pc_.attn_rank();
      if (idxq_split_rows()) {  // (check) the split rows' indexer queries vs the all-rows GEMM's
        const int r0 = std::min(T, r * C), n = std::min(T, r0 + C) - r0, iw = W.idx_wq.n;
        bf16_dense(b.q_resid, ql, W.idx_wq.w, ql, b.q_lat, iw, false, T, iw, ql);
        std::vector<uint16_t> qa((size_t)n * iw), qb((size_t)n * iw);
        CUDA_CHECK(cudaMemcpyAsync(qa.data(), b.q_idx + (size_t)r0 * iw, qa.size() * 2,
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(qb.data(), b.q_lat + (size_t)r0 * iw, qb.size() * 2,
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        size_t bad = 0;
        for (size_t i = 0; i < qa.size(); ++i) bad += qa[i] != qb[i];
        fprintf(stderr, "IDXQ_CHECK rank %d layer %d rows %d: %zu of %zu values differ\n", pc_.rank,
                mi, n, bad, qa.size());
      }
      NCCL_CHECK(ncclAllGather(b.sel + (size_t)r * C * k::kSelPools, b.sel,
                               (size_t)C * k::kSelPools, ncclInt32, comm_, stream_));
      if (ts_qb) bf16_dense(b.q_resid, ql, W.q_b16.w, ql, b.q, Hm * nope, false, T, Hm * nope, ql);
      gemm_->mm_bf16_batched(b.q, Hm * nope, nope, W.w_kc, kl, (long long)nope * kl, false,
                             b.q_lat, Hm * kl, kl, T, kl, nope, Hm, stream_);
      const int64_t crows = (int64_t)(rc_.num_pages + 1) * k::kMlaBlock;
      CHECK(k::sparse_mla_attn_fmla_tiled(b.o_lat, b.q_lat, (int64_t)rc_.max_num_tokens * Hm,
                                          mla_latent_[mi], crows, b.sel, meta, b.attn_tiles,
                                          b.num_attn_tiles, Hm, b.max_pools + 8,
                                          1.f / sqrtf((float)nope), b.scores, b.scores_bytes,
                                          stream_),
            "check: union kernel");
      gemm_->mm_bf16_batched(b.o_lat, Hm * kl, kl, W.w_vc, kl, (long long)vh * kl, true, b.o,
                             Hm * vh, vh, T, vh, kl, Hm, stream_);
      const size_t ne = (size_t)T * Hm * vh;
      std::vector<bf16> a(ne), ref(ne);
      CUDA_CHECK(cudaMemcpyAsync(a.data(), b.x, ne * sizeof(bf16), cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaMemcpyAsync(ref.data(), b.o, ne * sizeof(bf16), cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      double mx = 0, md = 0, sd = 0;
      for (size_t i = 0; i < ne; ++i) {
        const double x = __bfloat162float(a[i]), y = __bfloat162float(ref[i]);
        mx = std::max(mx, std::fabs(y));
        md = std::max(md, std::fabs(x - y));
        sd += std::fabs(x - y);
      }
      fprintf(stderr, "MLA_TS_CHECK rank %d layer %d T %d: max |diff| %.4g (max |ref| %.4g), mean |diff| %.3g\n",
              pc_.rank, mi, T, md, mx, sd / (double)ne);
    }
    if (w16) {
      bf16_dense(b.x, Hm * vh, W.o_proj16.w, Hm * vh, b.out, H, false, T, H, Hm * vh);
    } else {
      k::quant_fp8_1x128(b.oq, b.os, b.x, Hm * vh, T, Hm * vh, false, stream_);
      fp8_dense(b.oq, b.os, W.o_proj, b.out, H, T);
    }
    return;
  }
  // absorb: q_lat[t, h] = q[t, h] @ w_kc[h]  (w_kc[h] is [nope, kv_lora])
  CHECK(!selk || qba, "sparse_mla_attn_sel without mla_qba");
  if (qba) {
    // (GLM_MTP_QBA_EARLY, default 0: before the PRE attention of a chained MTP pass, the attention launched at mla_qba's
    // start instead of after its wait: longer for its row table and gathers before its own wait)
    static const bool qba_early_mtp = env_int("GLM_MTP_QBA_EARLY", 0) != 0;
    k::QbaNorm nqa;
    if (qn) {
      nqa.wq = W.q_a_norm;
      nqa.x_kv = b.qkva + ql;
      nqa.wkv = W.kv_a_norm;
      nqa.kv_cache = mla_latent_[mi];
      nqa.cm = meta;
      nqa.eps = cfg_.rms_eps;
    }
    CHECK(k::mla_qba(qn ? b.qkva : b.q_resid, qn ? ql + kl : ql, W.q_b16.w, W.w_kcT, b.q_lat, Hm * kl, T, Hm, stream_,
                     selk ? selk_cnt : nullptr, qba_early_mtp && share && att_pre_, qn ? &nqa : nullptr),
          "mla_qba");
  } else if (!head_gemv(b.q, Hm * nope, nope, W.w_kcT, nope, (long long)kl * nope, b.q_lat, Hm * kl, kl,
                        T, kl, nope, Hm))
    gemm_->mm_bf16_batched(b.q, Hm * nope, nope, W.w_kc, kl, (long long)nope * kl, false, b.q_lat,
                           Hm * kl, kl, T, kl, nope, Hm, stream_);
  if (fork && !gn) CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_sel_, 0));
  if (selk) {  // (the attention ran in the selection's launch)
  } else if (b.num_attn_tiles > 0 && positions == b.positions) {  // the step's own tokens
    // all 64 heads local (attention DP): FlashMLA's sparse prefill kernel, one CTA per token
    // (GLM_MLA_FMLA=0: the engine's tiled kernel)
    const int64_t crows = (int64_t)(rc_.num_pages + 1) * k::kMlaBlock;
    const size_t wsb = b.scores_bytes;
    // fewer local heads (tensor parallel): FlashMLA's kernel on the query tiles (64 / Hm tokens per CTA,
    // the union of their pools)
    const float sc = 1.f / sqrtf((float)nope);
    const int64_t qrows = (int64_t)rc_.max_num_tokens * Hm;
    if (!k::sparse_mla_attn_fmla(b.o_lat, b.q_lat, mla_latent_[mi], crows, b.sel, meta, T, Hm, sc,
                                 b.scores, wsb, sm_count_, stream_) &&
        !k::sparse_mla_attn_fmla_tiled(b.o_lat, b.q_lat, qrows, mla_latent_[mi], crows, b.sel, meta,
                                       b.attn_tiles, b.num_attn_tiles, Hm, b.max_pools + 8, sc,
                                       b.scores, wsb, stream_))
      k::sparse_mla_attn_tiled(b.o_lat, b.q_lat, mla_latent_[mi], b.sel, meta, b.attn_tiles,
                               b.num_attn_tiles, Hm, b.max_pools + 8, sc, stream_, qrows, crows,
                               b.scores, wsb);
  } else if (!(Hm == 64 &&
               k::sparse_mla_attn_fmla_decode(
                   b.o_lat, b.q_lat, mla_latent_[mi], (int64_t)(rc_.num_pages + 1) * k::kMlaBlock,
                   share ? b.mtp_sel : b.sel, meta, share ? b.mtp_vis : nullptr, T, Hm,
                   1.f / sqrtf((float)nope), k::sparse_mla_fmla_dec_splits(T, sm_count_), b.attn_ws,
                   (size_t)attn_ws_ctas_, b.scores, b.scores_bytes,
                   stream_))) {
    // (attention DP decode: FlashMLA's kernel split-KV over 64 heads per CTA above, GLM_MLA_FMLA_DEC)
    // decode steps of >= GLM_MLA_FMLA_SPLIT_MIN (8) sequences of 4 tokens (MTP 3 verification, 16
    // local heads): FlashMLA's kernel on a 64-row query tile per sequence over the union of its tokens'
    // pools, split-KV (GLM_MLA_FMLA_SPLIT). Chain bench at 110K, us per layer (attention + combine):
    // 8 sequences 26.0 vs 32.6, 16: 34.5 vs 55.8; slower below (4: 20.5 vs 17.4, 1: 18.5 vs 13.8)
    static const int split_min = env_int("GLM_MLA_FMLA_SPLIT_MIN", 8);
    const int ut = dec_seqs_ >= split_min && T == 4 * dec_seqs_ && !share &&
                           positions == b.positions && Hm == 16 && dec_seqs_ <= b.max_unit_tiles
                       ? dec_seqs_
                       : 0;
    if (!(ut > 0 &&
          k::sparse_mla_attn_fmla_split(
              b.o_lat, b.q_lat, (int64_t)rc_.max_num_tokens * Hm, mla_latent_[mi],
              (int64_t)(rc_.num_pages + 1) * k::kMlaBlock, b.sel, meta, b.dec_tiles, ut, T, Hm,
              b.max_pools + 8, 1.f / sqrtf((float)nope), b.scores, b.scores_bytes, b.attn_ws,
              (size_t)b.attn_ws_blocks,
              k::sparse_mla_fmla_split_splits(ut, T, sm_count_, b.attn_ws_blocks), stream_))) {
      // split-KV for few tokens (decode, MTP); depends only on (T, need_sel) for CUDA graphs
      const int hgroups = (int)cdiv(Hm, 16);  // CTAs of 16 heads
      const int nsplit = k::sparse_mla_splits(T * hgroups, sm_count_, need_sel ? k::kMaxRows : 2048,
                                              attn_ws_ctas_, pc_.adp ? attn_ws_ctas_ : 0);
      // tensor parallel, up to GLM_MLA_ATTN_CL_MAX_T tokens (default 12; 0: off): the splits of each
      // token in one thread-block cluster that combines its partials itself (one launch fewer), when
      // the T clusters fit at once (16-CTA clusters: 7 on a B200, i.e. a one-session verification
      // pass and the chained MTP passes of up to 7 sessions; 8 / 12 tokens, two / three sessions'
      // verification: 10- / 9-CTA clusters, GLM_MLA_ATTN_CLW)
      static const int cl_max_t = env_int("GLM_MLA_ATTN_CL_MAX_T", 12);
      if (!(T <= cl_max_t && Hm == 16 && !pc_.adp &&
            k::sparse_mla_attn_cl(b.o_lat, b.q_lat, mla_latent_[mi], share ? b.mtp_sel : b.sel, meta,
                                  T, Hm, 1.f / sqrtf((float)nope), stream_, nsplit,
                                  share ? b.mtp_vis : nullptr, share && att_pre_)))
        k::sparse_mla_attn(b.o_lat, b.q_lat, mla_latent_[mi], share ? b.mtp_sel : b.sel, meta, T,
                           Hm, 1.f / sqrtf((float)nope), stream_, nsplit, b.attn_ws,
                           share ? b.mtp_vis : nullptr);
    }
  }
  if (fork && gn) CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_sel_, 0));  // (GN: the side stream joins here)
  // o[t, h] = o_lat[t, h] @ w_vc[h]^T  (w_vc[h] is [v, kv_lora])
  // tensor parallel: w_vc as one head-batched gemv_pre (weights staged before its PDL wait) up to
  // GLM_MLA_VC_HEAD_GEMV_MAX_T (7) tokens, the o_proj launched at its start so that the o_proj GEMV's
  // CTAs settle and preload beside the (cluster) attention (GLM_MLA_VC_HEAD_GEMV: 1 default, 2 the
  // o_proj only after its wait, 0 cuBLASLt's batched GEMM). TP4 + MoE TP decode at 110K with the
  // cluster attention (3 rounds, two A/Bs): B1 -0.9..-1.1%, EP4 B4 -0.8% (every round)
  static const int vc_head = env_int("GLM_MLA_VC_HEAD_GEMV", 1);
  static const int vc_head_max_t = env_int("GLM_MLA_VC_HEAD_GEMV_MAX_T", 7);
  // VW (GLM_MLA_VC_W, default 1): the head-batched w_vc in GLM_MLA_VC_CTAS (96) CTAs of 48 rows (53 KB) at the largest
  // shared-memory carveout, so that each SM the attention leaves free hosts at most one w_vc CTA (84 SMs for 96 CTAs:
  // 72 alone) and an o_proj CTA (165 KB) lands beside it at the w_vc's start: its ring then streams before the o_proj's
  // PDL wait. In 128 CTAs of 32 rows at the default carveout (VW 0) no o_proj CTA landed beside a w_vc CTA (64 of 128
  // landed 1.3 us after the w_vc CTAs on their SMs exited, ~0.2 us before the wait: their whole 256 KB streamed after
  // it; c1int17 stamps). The same products and sums per row (rows per CTA do not enter a sum): bitwise
  static const int vc_w = env_int("GLM_MLA_VC_W", 1);
  static const int vc_ctas = env_int("GLM_MLA_VC_CTAS", 96);
  if (!(vc_head > 0 && T <= vc_head_max_t && Hm == 16 && !pc_.adp &&
        head_gemv(b.o_lat, Hm * kl, kl, W.w_vc, kl, (long long)vh * kl, b.o, Hm * vh, vh, T, vh, kl, Hm,
                  vc_head == 2, vc_w > 0 ? vc_ctas : 0, vc_w > 0 ? 100 : -1))) {
    gemm_->mm_bf16_batched(b.o_lat, Hm * kl, kl, W.w_vc, kl, (long long)vh * kl, true, b.o,
                           Hm * vh, vh, T, vh, kl, Hm, stream_);
  }
  if (w16) {
    bf16_dense(b.o, Hm * vh, W.o_proj16.w, Hm * vh, b.out, H, false, T, H, Hm * vh);
  } else {
    k::quant_fp8_1x128(b.oq, b.os, b.o, Hm * vh, T, Hm * vh, false, stream_);
    fp8_dense(b.oq, b.os, W.o_proj, b.out, H, T);
  }
  if (ms_here && ms_n > 0) {
    // MLA split, the other ranks: after their own rows, their part of the owner's prefill rows
    // (its selections, positions and staging bases; the staged latent rows), output rows to it
    const k::MlaTokMeta m{b.is_slot, b.is_pos, b.is_bt, 1};
    mla_tail(W, ms_n, b.is_qr, b.is_sel, m, b.is_lat, (int64_t)b.ms_pages_cap * k::kMlaBlock,
             b.is_out);
    NCCL_CHECK(ncclGroupStart());
    NCCL_CHECK(ncclSend(b.is_out, (size_t)ms_n * H, ncclBfloat16, b.is_owner, comm_, stream_));
    NCCL_CHECK(ncclGroupEnd());
  }
}

// Sequence-parallel prefill steps with GLM_ADP_MS_PREBCAST: the owner's cached context pages of its
// prefill sequences (pages before the one holding the first new row: unchanged by this step) of every
// MLA layer, stored straight into the other ranks' per-layer staging buffers by a push kernel on
// ms_stream_ (only loads and peer stores: nothing on the side stream waits on another GPU), then a
// release flag in each receiver's memory and an event for the owner: the first layer's from the
// step's start, MLA layer m + 1's from the owner's MLA layer m (one push at a time, spread over the
// step); layer_mla_spa broadcasts the remaining pages and waits for its flag / event. (Rejected forms: NCCL
// broadcasts on a second communicator deadlocked against the spinning exchange kernels; copies by
// cudaMemcpyPeerAsync blocked the owner's thread while the receivers' wait kernels ran.)
static int ms_push_ahead() {  // (GLM_ADP_MS_AHEAD: MLA layers pushed ahead of the owner's position)
  static const int v = std::max(1, env_int("GLM_ADP_MS_AHEAD", 1));
  return v;
}
void ModelRunner::ms_prebroadcast() {
  Buffers& b = *b_;
  ++ms_epoch_;  // (every rank, every pre-copy step: the flags' value of this step)
  if (pc_.rank != b.is_owner) return;
  CUDA_CHECK(cudaEventRecord(ev_ms_up_, stream_));  // (the step's uploads and earlier work)
  CUDA_CHECK(cudaStreamWaitEvent(ms_stream_, ev_ms_up_, 0));
  for (int mi = 0; mi < std::min(ms_push_ahead(), (int)b.ms_lat_l.size()); ++mi) ms_push(mi);
}
// (the owner, on ms_stream_) MLA layer mi's push, then the receivers' flags and the owner's event
void ModelRunner::ms_push(int mi) {
  Buffers& b = *b_;
  const int o = b.is_owner, dp = rc_.dp;
  static const int ctas = env_int("GLM_ADP_MS_PUSH_CTAS", 8);
  bf16 *pd[3], *ld[3];
  uint32_t* fl[3];
  int nd = 0;
  for (int r = 0; r < dp && nd < 3; ++r) {
    if (r == o) continue;
    pd[nd] = g_ms_peers.pool[r][mi];
    ld[nd] = g_ms_peers.lat[r][mi];
    fl[nd] = g_ms_peers.flags[r] + mi;
    ++nd;
  }
  if (!ms_skip_pre_)
    k::ms_push_layer(pd, ld, nd, mla_pool_[mi], mla_latent_[mi], b.block_tables, rc_.max_blocks_per_seq,
                     b.ms_pre, b.is_nseq, b.ms_pre_max, ctas, ms_stream_);
  k::ms_flag_set(fl, nd, ms_epoch_, ms_stream_);
  CUDA_CHECK(cudaEventRecord(ev_ms_[mi], ms_stream_));
}

// Sequence-parallel prefill (spa_on_ steps): MLA layer mi over this rank's rows, its decode rows and
// then its shard of the owner's prefill rows. Every rank projects its own rows (qkv_a, norms, the
// indexer's [k | gate | head weights] and queries); the shards' latent and [k | gate | weights] rows
// go to the owner, which writes all of its rows into its caches, then stages and broadcasts its
// prefill sequences' pool keys and latent rows (as the MLA split). The rows of a rank's own
// sequences (its decode rows; the owner's also its shard) select and attend on its caches, the other
// shards on the staged copies; every rank's output rows stay in its b.out.
void ModelRunner::layer_mla_spa(int mi, const MlaW& W, bool need_sel) {
  Buffers& b = *b_;
  const int H = cfg_.hidden, ql = cfg_.q_lora, kl = cfg_.kv_lora, Hm = Hl_mla_;
  const int nope = cfg_.qk_nope, vh = cfg_.v_head;
  const int kgw_ld = 2 * cfg_.idx_head_dim + cfg_.idx_heads;
  const int ihd = cfg_.idx_heads * cfg_.idx_head_dim;
  const int dp = rc_.dp, me = pc_.rank, o = b.is_owner;
  const bool own = me == o;
  const int td = sp_td_[me], n = sp_n_[me], Tl = sp_T_;
  const int Tn = own ? Tl : td;  // rows of this rank's own sequences
  CHECK(W.fmt == WFmt::kBf16, "sequence-parallel prefill: BF16 MLA weights");
  k::MlaTokMeta meta{b.token_slot, b.positions, b.block_tables, rc_.max_blocks_per_seq};
  meta.pre = mla_meta_pre();
  if (b.ms_pb && own && mi + ms_push_ahead() < (int)b.ms_lat_l.size()) {  // (a later layer's push)
    CUDA_CHECK(cudaEventRecord(ev_ms_lay_, stream_));
    CUDA_CHECK(cudaStreamWaitEvent(ms_stream_, ev_ms_lay_, 0));
    ms_push(mi + ms_push_ahead());
  }
  bf16_dense(b.x, H, W.qkv_a16.w, H, b.qkva, ql + kl, false, Tl, ql + kl, H);
  k::mla_qkv_norm(b.q_resid, ql, nullptr, nullptr, b.latent, kl, b.qkva, ql + kl, W.q_a_norm,
                  W.kv_a_norm, Tl, ql, kl, cfg_.rms_eps, stream_);
  bf16_dense(b.x, H, W.idx_kgw.w, H, b.kgw, kgw_ld, true, Tl, kgw_ld, H);
  NCCL_CHECK(ncclGroupStart());
  if (own) {
    for (int r = 0; r < dp; ++r) {
      if (r == o || sp_n_[r] == 0) continue;
      const size_t row = (size_t)td + sp_lo_[r];
      NCCL_CHECK(ncclRecv(b.latent + row * kl, (size_t)sp_n_[r] * kl, ncclBfloat16, r, comm_,
                          stream_));
      NCCL_CHECK(ncclRecv(b.kgw + row * kgw_ld, (size_t)sp_n_[r] * kgw_ld, ncclFloat32, r, comm_,
                          stream_));
    }
  } else if (n > 0) {
    NCCL_CHECK(ncclSend(b.latent + (size_t)td * kl, (size_t)n * kl, ncclBfloat16, o, comm_,
                        stream_));
    NCCL_CHECK(ncclSend(b.kgw + (size_t)td * kgw_ld, (size_t)n * kgw_ld, ncclFloat32, o, comm_,
                        stream_));
  }
  NCCL_CHECK(ncclGroupEnd());
  // the caches: the owner all of its rows (decode rows, then every shard), the others their decode
  // rows
  const int Tc = own ? td + b.is_P : td;
  if (Tc > 0 && !k::mla_cache_update(mla_latent_[mi], mla_pool_[mi], mla_kg_ring_[mi], b.latent,
                                     b.kgw, kgw_ld, W.idx_kn_w, W.idx_kn_b, W.idx_ape, meta, Tc,
                                     stream_)) {
    k::mla_append(mla_latent_[mi], b.kg_step, b.latent, b.kgw, kgw_ld, W.idx_kn_w, W.idx_kn_b,
                  meta, Tc, stream_);
    k::kpool_update(mla_pool_[mi], mla_kg_ring_[mi], b.kg_step, W.idx_ape, meta, Tc, stream_);
    k::kg_ring_store(mla_kg_ring_[mi], b.kg_step, meta, Tc, stream_);
  }
  bf16_dense(b.q_resid, ql, W.idx_wq.w, ql, b.q_idx, W.idx_wq.n, false, Tl, W.idx_wq.n, ql);
  // the staged pool keys and latent rows of the owner's prefill sequences (this layer's buffers when
  // the cached pages were pre-broadcast: then only the pages from the one with the first new row)
  bf16* const is_pool = b.ms_pb ? b.ms_pool_l[mi] : b.is_pool;
  bf16* const is_lat = b.ms_pb ? b.ms_lat_l[mi] : b.is_lat;
  if (b.ms_pb) {
    const size_t pe = (size_t)k::kPoolsPerPage * k::kIdxDim, le = (size_t)k::kMlaBlock * k::kLatent;
    static const bool chk = env_int("GLM_ADP_MS_CHECK", 0) != 0;
    // the tail pages (from the one with the first new row): stored by the owner from its caches
    // straight into the receivers' staging, then their tail flags (the owner attends on its caches,
    // not on staging); GLM_ADP_MS_TAIL_PUSH=0: staged by the owner and NCCL-broadcast
    static const bool tail_push = env_int("GLM_ADP_MS_TAIL_PUSH", 1) != 0;
    const int nm = cfg_.num_mla_layers();
    if (tail_push) {
      if (own) {
        bf16 *pd[3], *ld[3];
        uint32_t* fl[3];
        int nd = 0;
        for (int r = 0; r < dp && nd < 3; ++r) {
          if (r == o) continue;
          pd[nd] = g_ms_peers.pool[r][mi];
          ld[nd] = g_ms_peers.lat[r][mi];
          fl[nd] = g_ms_peers.flags[r] + nm + mi;
          ++nd;
        }
        static const int tctas = env_int("GLM_ADP_MS_TAIL_CTAS", 96);
        k::ms_push_layer(pd, ld, nd, mla_pool_[mi], mla_latent_[mi], b.block_tables,
                         rc_.max_blocks_per_seq, b.ms_tail, b.is_nseq, b.ms_tail_max, tctas, stream_);
        k::ms_flag_set(fl, nd, ms_epoch_, stream_);
        if (chk) {  // (the check compares the owner's staging too)
          k::cache_stage_range(is_pool, mla_pool_[mi], pe, b.block_tables, rc_.max_blocks_per_seq,
                               b.ms_tail, b.is_nseq, b.ms_tail_max, stream_);
          k::cache_stage_range(is_lat, mla_latent_[mi], le, b.block_tables, rc_.max_blocks_per_seq,
                               b.ms_tail, b.is_nseq, b.ms_tail_max, stream_);
        }
      } else {
        k::ms_flag_wait(ms_flags_ + nm + mi, ms_epoch_, stream_);
      }
    } else {
      if (own) {
        k::cache_stage_range(is_pool, mla_pool_[mi], pe, b.block_tables, rc_.max_blocks_per_seq,
                             b.ms_tail, b.is_nseq, b.ms_tail_max, stream_);
        k::cache_stage_range(is_lat, mla_latent_[mi], le, b.block_tables, rc_.max_blocks_per_seq,
                             b.ms_tail, b.is_nseq, b.ms_tail_max, stream_);
      }
      NCCL_CHECK(ncclGroupStart());
      for (const int3& r : b.h_ms_reg) {
        if (r.z <= r.y) continue;
        bf16* pp = is_pool + (size_t)(r.x + r.y) * pe;
        bf16* lp = is_lat + (size_t)(r.x + r.y) * le;
        NCCL_CHECK(ncclBroadcast(pp, pp, (size_t)(r.z - r.y) * pe, ncclBfloat16, o, comm_, stream_));
        NCCL_CHECK(ncclBroadcast(lp, lp, (size_t)(r.z - r.y) * le, ncclBfloat16, o, comm_, stream_));
      }
      NCCL_CHECK(ncclGroupEnd());
    }
    // the pre-copied pages: the owner waits for its copies (it must not run ahead of them into the
    // next exchanges, which wait for the receivers), the receivers for their flag
    if (own)
      CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_ms_[mi], 0));
    else
      k::ms_flag_wait(ms_flags_ + mi, ms_epoch_, stream_);
    // GLM_ADP_MS_CHECK=1: also the whole staging and broadcast into the unsplit buffers, compared
    // with the pre-broadcast + tail word by word on every rank (prints the differing 16-byte words;
    // the owner's own staging holds the pre-copied pages only when pushed to itself: compare receivers)
    if (chk) {
      if (own) {
        k::cache_stage(b.is_pool, mla_pool_[mi], pe, b.block_tables, rc_.max_blocks_per_seq, b.is_stage,
                       b.is_nseq, b.is_pages, stream_);
        k::cache_stage(b.is_lat, mla_latent_[mi], le, b.block_tables, rc_.max_blocks_per_seq, b.is_stage,
                       b.is_nseq, b.is_pages, stream_);
      }
      NCCL_CHECK(ncclGroupStart());
      NCCL_CHECK(ncclBroadcast(b.is_pool, b.is_pool, (size_t)b.is_pages * pe, ncclBfloat16, o, comm_, stream_));
      NCCL_CHECK(ncclBroadcast(b.is_lat, b.is_lat, (size_t)b.is_pages * le, ncclBfloat16, o, comm_, stream_));
      NCCL_CHECK(ncclGroupEnd());
      unsigned long long* cnt = nullptr;  // (diagnostic: per call, on this rank's device)
      CUDA_CHECK(cudaMalloc(&cnt, 2 * sizeof(unsigned long long)));
      CUDA_CHECK(cudaMemsetAsync(cnt, 0, 2 * sizeof(unsigned long long), stream_));
      k::count_diff16(b.is_pool, is_pool, (size_t)b.is_pages * pe, cnt, stream_);
      k::count_diff16(b.is_lat, is_lat, (size_t)b.is_pages * le, cnt + 1, stream_);
      unsigned long long h[2];
      CUDA_CHECK(cudaMemcpyAsync(h, cnt, sizeof(h), cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      CUDA_CHECK(cudaFree(cnt));
      fprintf(stderr, "ADP_MS_CHECK rank %d layer %d pages %d (pre-broadcast %d max) diff words pool %llu latent %llu\n",
              me, mi, b.is_pages, b.ms_pre_max, h[0], h[1]);
    }
  } else {
    if (own) {
      k::cache_stage(is_pool, mla_pool_[mi], (size_t)k::kPoolsPerPage * k::kIdxDim, b.block_tables,
                     rc_.max_blocks_per_seq, b.is_stage, b.is_nseq, b.is_pages, stream_);
      k::cache_stage(is_lat, mla_latent_[mi], (size_t)k::kMlaBlock * k::kLatent, b.block_tables,
                     rc_.max_blocks_per_seq, b.is_stage, b.is_nseq, b.is_pages, stream_);
    }
    NCCL_CHECK(ncclGroupStart());
    NCCL_CHECK(ncclBroadcast(is_pool, is_pool, (size_t)b.is_pages * k::kPoolsPerPage * k::kIdxDim,
                             ncclBfloat16, o, comm_, stream_));
    NCCL_CHECK(ncclBroadcast(is_lat, is_lat, (size_t)b.is_pages * k::kMlaBlock * k::kLatent,
                             ncclBfloat16, o, comm_, stream_));
    NCCL_CHECK(ncclGroupEnd());
  }
  // selections: this rank's own sequences' rows on its pool keys (tiles of upload_metadata: the
  // owner's cover its decode rows and its shard), the shard of another rank's sequences on the
  // staged ones (tiles, positions and staging bases relative to the shard)
  if (need_sel && Tn > 0) {
    const auto& tiles = b.h_idx_tiles;
    const int stride = b.score_stride > 0 ? b.score_stride : b.max_pools;
    const int rows_cap = (int)(((size_t)b.score_rows * b.max_pools) / stride);
    for (size_t i0 = 0; i0 < tiles.size();) {
      const int row0 = tiles[i0].x;
      size_t i1 = i0 + 1;
      while (i1 < tiles.size() && tiles[i1].x + tiles[i1].y - row0 <= rows_cap) ++i1;
      const int ntok = tiles[i1 - 1].x + tiles[i1 - 1].y - row0;
      k::kpool_select_tiled(b.sel, b.scores, b.q_idx, b.kgw + 2 * cfg_.idx_head_dim, kgw_ld,
                            mla_pool_[mi], meta, b.idx_tiles + i0, (int)(i1 - i0), row0, ntok,
                            stride, cfg_.idx_heads, stream_,
                            (int64_t)rc_.max_num_tokens * cfg_.idx_heads,
                            (int64_t)(rc_.num_pages + 1) * k::kPoolsPerPage);
      i0 = i1;
    }
  }
  const k::MlaTokMeta ms{b.is_slot, b.is_pos, b.is_bt, 1};
  if (!own && n > 0) {
    const auto& tiles = b.h_is_tiles;
    const int stride = b.is_stride;
    const int rows_cap = (int)(((size_t)b.score_rows * b.max_pools) / stride);
    for (size_t i0 = 0; i0 < tiles.size();) {
      const int row0 = tiles[i0].x;
      size_t i1 = i0 + 1;
      while (i1 < tiles.size() && tiles[i1].x + tiles[i1].y - row0 <= rows_cap) ++i1;
      const int ntok = tiles[i1 - 1].x + tiles[i1 - 1].y - row0;
      k::kpool_select_tiled(b.is_sel, b.scores, b.q_idx + (size_t)td * ihd,
                            b.kgw + (size_t)td * kgw_ld + 2 * cfg_.idx_head_dim, kgw_ld, is_pool,
                            ms, b.is_tiles + i0, (int)(i1 - i0), row0, ntok, stride,
                            cfg_.idx_heads, stream_,
                            (int64_t)(rc_.max_num_tokens - td) * cfg_.idx_heads,
                            (int64_t)b.is_pages_cap * k::kPoolsPerPage);
      i0 = i1;
    }
  }
  // attention, v_up and o_proj: the owner's rows in one pass (as the MLA split's owner part); the
  // other ranks' decode rows as in layer_mla, then their shard on the staged latent rows
  const int64_t crows = (int64_t)(rc_.num_pages + 1) * k::kMlaBlock;
  if (own) {
    mla_tail(W, Tn, b.q_resid, b.sel, meta, mla_latent_[mi], crows, b.out);
    return;
  }
  if (td > 0) {
    bf16_dense(b.q_resid, ql, W.q_b16.w, ql, b.q, Hm * nope, false, td, Hm * nope, ql);
    gemm_->mm_bf16_batched(b.q, Hm * nope, nope, W.w_kc, kl, (long long)nope * kl, false, b.q_lat,
                           Hm * kl, kl, td, kl, nope, Hm, stream_);
    const float sc = 1.f / sqrtf((float)nope);
    const size_t wsb = b.scores_bytes;
    if (b.num_attn_tiles > 0) {
      const int64_t qrows = (int64_t)rc_.max_num_tokens * Hm;
      if (!k::sparse_mla_attn_fmla(b.o_lat, b.q_lat, mla_latent_[mi], crows, b.sel, meta, td, Hm,
                                   sc, b.scores, wsb, sm_count_, stream_) &&
          !k::sparse_mla_attn_fmla_tiled(b.o_lat, b.q_lat, qrows, mla_latent_[mi], crows, b.sel,
                                         meta, b.attn_tiles, b.num_attn_tiles, Hm, b.max_pools + 8,
                                         sc, b.scores, wsb, stream_))
        k::sparse_mla_attn_tiled(b.o_lat, b.q_lat, mla_latent_[mi], b.sel, meta, b.attn_tiles,
                                 b.num_attn_tiles, Hm, b.max_pools + 8, sc, stream_, qrows, crows,
                                 b.scores, wsb);
    } else if (!(Hm == 64 && k::sparse_mla_attn_fmla_decode(
                                 b.o_lat, b.q_lat, mla_latent_[mi], crows, b.sel, meta, nullptr,
                                 td, Hm, sc, k::sparse_mla_fmla_dec_splits(td, sm_count_),
                                 b.attn_ws, (size_t)attn_ws_ctas_, b.scores, wsb, stream_))) {
      const int hgroups = (int)cdiv(Hm, 16);
      const int nsplit = k::sparse_mla_splits(td * hgroups, sm_count_,
                                              need_sel ? k::kMaxRows : 2048, attn_ws_ctas_,
                                              attn_ws_ctas_);
      k::sparse_mla_attn(b.o_lat, b.q_lat, mla_latent_[mi], b.sel, meta, td, Hm, sc, stream_,
                         nsplit, b.attn_ws, nullptr);
    }
    gemm_->mm_bf16_batched(b.o_lat, Hm * kl, kl, W.w_vc, kl, (long long)vh * kl, true, b.o,
                           Hm * vh, vh, td, vh, kl, Hm, stream_);
    bf16_dense(b.o, Hm * vh, W.o_proj16.w, Hm * vh, b.out, H, false, td, H, Hm * vh);
  }
  if (n > 0)
    mla_tail(W, n, b.q_resid + (size_t)td * ql, b.is_sel, ms, is_lat,
             (int64_t)b.ms_pages_cap * k::kMlaBlock, b.out + (size_t)td * H);
}

// Dense NVFP4 MLP steps of up to GLM_DENSE_FUSED_MAX_T tokens (default 16, at most 16; 0: off): the
// whole MLP in one launch of the fused NVFP4 kernel as one always-selected expert (k::moe_fp4_dense:
// gate / up, SwiGLU + NVFP4, down; bitwise the GEMM path) instead of quantization + CUTLASS GEMM +
// SwiGLU + CUTLASS GEMM; its input quantized by the boundary before it. Not with attention DP (the
// whole intermediate per rank: more units than SMs) or the IEEE SwiGLU division (GLM_SWIGLU_FASTDIV=0).
bool ModelRunner::dense_fused(const MlpW& W, int T) const {
  static const int max_t = std::min(16, env_int("GLM_DENSE_FUSED_MAX_T", 16));
  static const bool fastdiv = [] {
    const char* e = getenv("GLM_SWIGLU_FASTDIV");
    return !(e && e[0] == '0');
  }();
  const int H = cfg_.hidden, Il = W.inter_local;
  return W.fmt == WFmt::kNvfp4 && W.alpha4 && T >= 1 && T <= max_t && fastdiv && !pc_.adp &&
         H % 512 == 0 && Il % 512 == 0 && Il / 64 + H / 128 <= sm_count_ && b_->x4_rows >= (T <= 8 ? 8 : 16);
}

void ModelRunner::layer_mlp(const MlpW& W, int T) {
  Buffers& b = *b_;
  const int H = cfg_.hidden, Il = W.inter_local;
  if (W.fmt == WFmt::kNvfp4) {  // W4A4: the input and the SwiGLU output quantized to NVFP4
    const Fp4W &gu = W.gate_up4, &dn = W.down4;
    if (dense_fused(W, T)) {
      // (the cluster boundary before this layer may already have quantized b.x: x4_ready_)
      if (!x4_ready_) k::nvfp4_quant(b.x4, b.x4s, b.x, H, T, H, gu.gs, /*swz=*/true, stream_);
      x4_ready_ = false;
      k::MoeFp4Args fa;
      fa.xq = b.x4;
      fa.xs = b.x4s;
      fa.x_rows = b.x4_rows;
      fa.w13 = gu.w;
      fa.sf13 = gu.sf;
      fa.alpha13 = W.alpha4;
      fa.w2 = dn.w;
      fa.sf2 = dn.sf;
      fa.alpha2 = W.alpha4 + 1;
      fa.hq = b.h4;
      fa.hsa = b.h4s;
      fa.h_rows = b.x4_rows;  // (b.h4: as many rows as b.x4)
      fa.y = b.out;
      fa.ctr = b.mf4_ctr;
      fa.H = H;
      fa.Il = Il;
      fa.G = 1;
      fa.limit = cfg_.swiglu_limit;
      fa.gs2 = dn.gs;
      // (diagnostics: GLM_MOE_TRACE=-n traces the step's n-th dense layer)
      if (moe_trace_ && moe_trace_call_ < 0 && ++dense_call_ == -moe_trace_call_) fa.trace = moe_trace_;
      k::moe_fp4_dense(fa, T, stream_);
      return;
    }
    x4_ready_ = false;
    k::nvfp4_quant(b.x4, b.x4sw, b.x, H, T, H, gu.gs, /*swz=*/true, stream_);
    k::nvfp4_gemm(b.x4, b.x4sw, gu.w, gu.sf, b.gu, 2 * Il, T, 2 * Il, H, gu.alpha, b.fp8_ws,
                  kFp8GemmWorkspace, stream_);
    // (gate / up columns interleaved by 64, as the weights' rows)
    k::swiglu_quant_nvfp4(b.h4, b.h4s, b.gu, T, Il, cfg_.swiglu_limit, dn.gs, stream_, nullptr,
                          nullptr, 0, nullptr, /*gu64=*/true);
    k::nvfp4_gemm(b.h4, b.h4s, dn.w, dn.sf, b.out, H, T, H, Il, dn.alpha, b.fp8_ws,
                  kFp8GemmWorkspace, stream_);
    return;
  }
  fp8_dense(b.xq, b.xs, W.gate_up, b.gu, 2 * Il, T);  // b.xq/b.xs from the mHC boundary
  k::swiglu_quant_fp8(b.hq, b.hs, b.gu, T, Il, cfg_.swiglu_limit, false, stream_);
  fp8_dense(b.hq, b.hs, W.down, b.out, H, T);
}

// Steps of up to GLM_ROUTER_FAST_MAX_T tokens (default 4: measured faster at 4, slower from 8,
// logs/sol/ab/a7_rt): router logits by moe_router_logits (weights read before the PDL wait,
// deterministic sums) instead of the cuBLASLt GEMM (GLM_ROUTER_FAST=0: always the GEMM path).
static bool router_fast(int T) {
  static const int max_t = [] {
    const char* e = getenv("GLM_ROUTER_FAST");
    if (e && e[0] == '0') return 0;
    const char* m = getenv("GLM_ROUTER_FAST_MAX_T");
    return m ? atoi(m) : 4;
  }();
  return T <= max_t;
}

// Router logits of GLM_ROUTER_MMA_MIN_T .. GLM_ROUTER_MMA_MAX_T tokens (default 9 .. 16) by the
// tensor-core kernel moe_router_mma (weights in registers before the PDL wait, small enough that
// the fused MoE kernel it launches early fits beside it) instead of cuBLASLt (GLM_ROUTER_MMA_MAX_T=0:
// off). TP4 + EP4 decode A/B (64K, MTP 3, 3 rounds) with 5-16 tokens: B3 -2.18%, B4 -2.95%, but B2
// (8 tokens, gemv_pre otherwise) +0.90%; at 32 tokens the MoE ends 4.4 us later per layer in nsys
// (the router ends at +10.6 us beside the fused MoE's larger shared-expert work): 9-16 by default.
// FP8 checkpoint: cuBLASLt (its MoE path has no fused kernel to launch beside the router; with the
// tensor-core router its decode steps measured +1.4% at 12 tokens and +0.7% at 16, 3 rounds).
static bool router_mma(int T) {
  static const int lo = env_int("GLM_ROUTER_MMA_MIN_T", 9);
  static const int hi = env_int("GLM_ROUTER_MMA_MAX_T", 16);
  return T >= lo && T <= hi;
}

// layer_moe's in-kernel-routing path (the fused MoE's route_k) also takes moe_router_mma at
// GLM_ROUTER_MMA_IN_MIN_T .. GLM_ROUTER_MMA_IN_MAX_T tokens (default 4 .. 8): in place of the cluster
// FMA router at 4 tokens, whose CTAs leave the MoE kernel room to launch early as the tensor-core
// router's do. TP4 + MoE TP decode vs the FMA router (110K, MTP 3 at 2.384, 3 rounds): B1 3.8315 ->
// 3.7770 ms (-1.42%), TP4 + EP4 B1 -2.14%, B4 -0.71% (its chained MTP passes route 4 tokens), every
// round; B2 / B3 / B4 -0.10..-0.20%. At 5-8 tokens bf16_dense's GEMV router measured +0.85% at B2
// against it before the RF router and the boundaries' later changes; on 078fdb7 (same binary, 6
// rounds) the tensor-core router takes B2 3.6770 -> 3.6315 ms (-1.24%, every round), B1 / B3 / B4
// untouched (GLM_ROUTER_MMA_IN_MAX_T=4: the GEMV). Not bitwise: the 4- and 5-8-token logits' fp32 sums
// run in the tensor-core router's order (as at 9-16 tokens); GSM8K at 2 and 4 sessions within the
// same build's run-to-run scatter (McNemar p >= 0.44), needles of 2 / 3 requests decoding together
// 24/24 and 36/36.
static bool router_mma_in(int T) {
  static const int lo = env_int("GLM_ROUTER_MMA_IN_MIN_T", 4);
  static const int hi = env_int("GLM_ROUTER_MMA_IN_MAX_T", 8);
  return router_mma(T) || (T >= lo && T <= hi);
}

void ModelRunner::moe_route(const MoeW& W, int T, const int* tok_slot) {
  Buffers& b = *b_;
  const int H = cfg_.hidden, E = cfg_.n_experts;
  if (T == 0) return;
  const int skip = rc_.max_batch;  // the engine's dummy slot
  if ((router_mma(T) && W.fmt != WFmt::kFp8 &&
       k::moe_router_mma(b.router_logits, b.x, W.router, T, E, H, stream_)) ||
      (router_fast(T) && k::moe_router_logits(b.router_logits, b.x, W.router, T, E, H, stream_))) {
    k::moe_route_warp(b.topk_ids, b.topk_w, b.router_logits, W.bias, T, E, cfg_.top_k,
                      cfg_.routed_scale, stream_, /*shared_id=*/E, tok_slot, skip);
    return;
  }
  bf16_dense(b.x, H, W.router, H, b.router_logits, E, true, T, E, H, /*pipe_ok=*/false);
  // one warp per token (bitwise the rank kernel's selection and weights): the rank kernel's
  // E^2 shared-memory compares per token cost ~130 us at 8K tokens, and at decode sizes the warp
  // kernel is faster too (TP4 + EP4, 64K context: 2-4-session steps -1.1..-1.3%)
  static const int warp_min_t = [] {
    const char* e = getenv("GLM_ROUTE_WARP_MIN_T");
    return e ? atoi(e) : 1;
  }();
  if (T >= warp_min_t)
    k::moe_route_warp(b.topk_ids, b.topk_w, b.router_logits, W.bias, T, E, cfg_.top_k,
                      cfg_.routed_scale, stream_, /*shared_id=*/E, tok_slot, skip);
  else
    k::moe_route(b.topk_ids, b.topk_w, b.router_logits, W.bias, T, E, cfg_.top_k,
                 cfg_.routed_scale, stream_, /*shared_id=*/E, tok_slot, skip);
}

// This rank's expert share for T tokens (xq / xs FP8 rows, routing ids / weights [T, K1]; t0:
// index of the first one among the gathered tokens): expert outputs in b.y, the grouped row of
// every (token, slot) pair in b.pair_pos (-1: not computed here).
void ModelRunner::moe_experts(const MoeW& W, int T, const fp8* xq, const float* xs,
                              const int* ids, int t0, int T_real, bool route) {
  Buffers& b = *b_;
  if (T == 0) return;
  // CUTLASS tile rows by the real token count (attention DP pads every rank to the largest one;
  // tests/bench_moe_tiles.py ep4: 64-row tiles up to 2K gathered tokens)
  const int Tk = T_real >= 0 ? std::min(T, T_real) : T;
  const int H = cfg_.hidden, K = cfg_.top_k, Il = W.inter_local;
  const int K1 = K + 1;  // + shared expert (routing id E, weight 1)
  const int G = W.local.groups(), R = T * K1;
  k::MoeGroupMap map = W.local;
  map.t0 = t0;
  // groups with rows (split-K heuristics): with expert parallelism ~1 / ep of the pairs are local
  const int est_groups = std::min(G, W.local.ep == 1 ? R : (int)cdiv(R, W.local.ep) + 1);
  // per-expert GEMMs (measured, tests/bench_moe_tiles.py): the small-M kernel up to 512 tokens
  // (TP experts) / 256 (EP experts, 8x wider), then CUTLASS with 64-row tiles, 128 from 2K tokens
  const bool small = T <= (W.local.ep == 1 ? small_moe_max_tokens() : small_moe_max_tokens() / 2);
  if (small) {
    const int mt_rows = k::fp8_small_tile(T, /*grouped=*/true);
    static const bool shared_dyn = [] {
      const char* e = getenv("GLM_MOE_SHARED_DYN");
      return !(e && e[0] == '0');
    }();
    map.shared_dyn = shared_dyn ? 1 : 0;
    k::MoeRouteArgs ra{b.router_logits, W.bias, K, cfg_.routed_scale, b.topk_ids, b.topk_w};
    k::moe_dispatch_small(b.pair_pos, b.row_src, b.offsets, b.active, b.num_active, ids, T, K1,
                          map, mt_rows, stream_, route ? &ra : nullptr);
    if (moe_stats_)
      k::moe_route_stats(route ? b.topk_ids : ids, T, K1, cfg_.n_experts, W.local.ep, moe_stats_,
                         stream_);
    const int groups_y = std::min(G, R) + (int)cdiv(R, mt_rows);  // upper bound of work items
    // attention DP uses the fused kernel up to 128 gathered tokens by default (decode steps of up to
    // 8 sequences per rank with MTP 3; AgentX 32 sessions, tests/bench_c32.py: decode step -2.9% at
    // 9 sequences, -1.8% at 18), tensor parallelism up to 32 tokens; GLM_MOE_FUSED_MAX_T sets both
    const int fused_max = (pc_.adp && !getenv("GLM_MOE_FUSED_MAX_T")) ? 128 : moe_fused_max_tokens();
    if (T <= fused_max && T >= moe_fused_min_tokens() && groups_y <= k::kMoeFusedMaxItems) {
      k::MoeFusedArgs fa;
      fa.active = b.active;
      fa.num_active = b.num_active;
      fa.offsets = b.offsets;
      fa.a_rows = b.row_src;
      fa.xq = xq;
      fa.xs = xs;
      fa.w13 = W.w13;
      fa.s13 = W.s13;
      fa.w2 = W.w2;
      fa.s2 = W.s2;
      fa.hq = b.hq;
      fa.hs = b.hs;
      fa.y = b.y;
      fa.ctr = b.mf_ctr;
      fa.H = H;
      fa.Il = Il;
      fa.G = G;
      fa.limit = cfg_.swiglu_limit;
      k::moe_fused_small(fa, mt_rows, sm_count_, stream_);
      return;
    }
    k::SmallGemmArgs a;
    a.offsets = b.offsets;
    a.active = b.active;
    a.num_active = b.num_active;
    a.ws = b.sg_ws;
    a.ws_floats = b.sg_ws_floats;
    a.counters = b.sg_counters;
    a.A = xq;
    a.sa = xs;
    a.a_rows = b.row_src;
    a.W = W.w13;
    a.sw = W.s13;
    a.D = b.h13;
    a.ldd = 2 * Il;
    a.M = R;
    a.N = 2 * Il;
    a.K = H;
    a.splits = R <= kSplitKRows ? k::fp8_small_splits(a.N, a.K, est_groups, sm_count_) : 1;
    a.deep = k::fp8_small_deep(a.N, a.splits, est_groups, sm_count_);
    k::fp8_small_gemm(a, groups_y, T, stream_);
    // (rows past offsets[G], the local pairs, hold nothing: expert parallelism)
    k::swiglu_quant_fp8(b.hq, b.hs, b.h13, R, Il, cfg_.swiglu_limit, false, stream_,
                        b.offsets + G);
    a.A = b.hq;
    a.sa = b.hs;
    a.a_rows = nullptr;
    a.W = W.w2;
    a.sw = W.s2;
    a.D = b.y;
    a.ldd = H;
    a.N = H;
    a.K = Il;
    a.splits = R <= kSplitKRows ? k::fp8_small_splits(a.N, a.K, est_groups, sm_count_) : 1;
    a.deep = k::fp8_small_deep(a.N, a.splits, est_groups, sm_count_);
    k::fp8_small_gemm(a, groups_y, T, stream_);
  } else {
    if (route)
      k::moe_route_warp(b.topk_ids, b.topk_w, b.router_logits, W.bias, T, cfg_.n_experts, K,
                        cfg_.routed_scale, stream_, /*shared_id=*/cfg_.n_experts);
    if (moe_stats_)
      k::moe_route_stats(ids, T, K1, cfg_.n_experts, W.local.ep, moe_stats_, stream_);
    k::moe_permute(b.xp, b.sp, b.pair_pos, b.counts, b.offsets, xq, xs, ids, T, K1, map, H,
                   stream_);
    const int tile = Tk <= 2048 ? 64 : 128;
    // large steps: the tcgen05 grouped GEMM (eight promotion warps) instead of CUTLASS's
    static const int umma_min = [] {
      const char* e = getenv("GLM_MOE_UMMA_MIN_T");
      return e ? atoi(e) : 512;
    }();
    const size_t rows_cap = (size_t)rc_.max_num_tokens * K1;  // (allocated rows of xp / hq)
    const bool umma = Tk > umma_min;
    if (!umma || !k::moe_gemm_umma(b.xp, rows_cap, b.sp, W.w13, W.s13, b.h13, b.offsets, G,
                                   2 * Il, H, stream_))
      moe_g1_->run(b.xp, b.sp, W.w13, W.s13, b.h13, b.offsets, stream_, tile);
    k::swiglu_quant_fp8(b.hq, b.hs, b.h13, R, Il, cfg_.swiglu_limit, false, stream_,
                        b.offsets + G);
    if (!umma || !k::moe_gemm_umma(b.hq, rows_cap, b.hs, W.w2, W.s2, b.y, b.offsets, G, H, Il,
                                   stream_))
      moe_g2_->run(b.hq, b.hs, W.w2, W.s2, b.y, b.offsets, stream_, tile);
  }
}

// NVFP4 experts of decode-sized steps: the fused tensor-core kernel (moe_fp4.cu) up to this many
// tokens (GLM_FP4_FUSED_MAX_T; 0: always the grouped CUTLASS GEMMs). TP4 + EP4 decode at 64K
// (bench_steps, T=1): B16 = 64 tokens 16.77 -> 13.52 ms with the fused kernel.
static int fp4_fused_max_tokens(bool adp) {
  static const int t = [] {
    const char* e = getenv("GLM_FP4_FUSED_MAX_T");
    return e ? atoi(e) : 128;
  }();
  (void)adp;
  return t;
}

static bool env_on(const char* name) {
  const char* e = getenv(name);
  return !(e && e[0] == '0');
}

// the fused decode kernel for this MoE's routed experts at T tokens: NVFP4, or BF16 (the MTP
// layer's experts; GLM_BF16_FUSED=0: the grouped CUTLASS GEMMs)
static bool fused_moe(const MoeW& W, int T) {
  static const bool bf16_fused = env_on("GLM_BF16_FUSED");
  return T <= std::min(fp4_fused_max_tokens(false), k::kMoeFp4MaxTokens) &&
         (W.fmt == WFmt::kNvfp4 || (W.fmt == WFmt::kBf16 && bf16_fused));
}

// Decode MoE steps of up to GLM_MOE_ROUTE_IN_MAX_T tokens (0: off; at most 64): the routing and the
// dispatch tables inside the fused kernel (its epilogue warps route while the shared expert's first
// units stream; bitwise the dispatch kernel's ids, weights and expert outputs) instead of
// moe_dispatch_small (and moe_route_warp) before it. TP4 + EP4 decode at 64K (bench_steps, MTP 3):
// B1 (4 tokens) -5.9%, B2 (8) -5.2%, B8 (32) -2.3%; 12-16 tokens -0.5..+0.3% and 48-64 tokens
// -0.6..+0.2% (so the limit stays at 32)
static int moe_route_in_max_t() {
  static const int v = env_int("GLM_MOE_ROUTE_IN_MAX_T", 32);
  return v;
}

bool ModelRunner::moe_experts_q(const MoeW& W, int T, const void* xq, const void* xs, int x_rows,
                                const int* ids, int t0, int shared_mode, const k::MoeRouteArgs* ra,
                                int sh_T, bf16* sh_y, bool route_k) {
  Buffers& b = *b_;
  moe_late_last_ = false;
  if (T == 0) return false;
  const int H = cfg_.hidden, K1 = cfg_.top_k + 1, Il = W.inter_local, G = W.local.n;
  const int R = T * K1;
  k::MoeGroupMap map = W.local;
  map.t0 = t0;
  map.shared_mode = shared_mode;
  map.shared_rows = T * cfg_.top_k;  // (routed pairs take at most T * top_k rows)
  const bool fp4 = W.fmt == WFmt::kNvfp4;
  if (fused_moe(W, T)) {
    // NVFP4 from GLM_FP4_WIDE_MIN_T tokens: the wide kernel (256 weight rows per MMA, half the
    // tensor-pipe instructions per weight byte, but units twice the size and one accumulator).
    // TP4 + EP4 64K decode (bench_steps, AgentX-like routing): tall / wide B4 (16 tokens) 8.01 /
    // 8.73, B8 10.39 / 10.61, B16 13.88 / 13.96, B32 (128 tokens) 17.94 / 17.48 ms
    static const int wide_min_t = [] {
      const char* e = getenv("GLM_FP4_WIDE_MIN_T");
      return e ? atoi(e) : 96;
    }();
    const bool wide = fp4 && T >= wide_min_t;
    // route_k: the routing (ra: its logits) inside the tall kernel
    const bool rtk = route_k && ra && !wide;
    // one work item per expert (all of an expert's rows: the kernel takes every token as N)
    if (!rtk) {
      k::moe_dispatch_small(b.pair_pos, b.row_src, b.offsets, b.active, b.num_active, ids, T, K1,
                            map, 1 << 20, stream_, ra);
      if (moe_stats_)
        k::moe_route_stats(ra ? b.topk_ids : ids, T, K1, cfg_.n_experts, W.local.ep, moe_stats_,
                           stream_);
    }
    k::MoeFp4Args fa;
    CHECK(!(ra && ra->ks) || rtk, "moe_experts_q: the router's {key, score} words need the in-kernel routing");
    if (rtk) {
      fa.rt_logits = ra->logits;
      fa.rt_ks = ra->ks;
      fa.rt_bias = ra->bias;
      fa.rt_T = T;
      fa.rt_E = cfg_.n_experts;
      fa.rt_topk = ra->top_k;
      fa.rt_lo = W.local.lo;
      fa.rt_scale = ra->scale;
      fa.rt_ids = ra->ids_out;
      fa.rt_w = ra->w_out;
      fa.rt_pos = b.pair_pos;
    }
    fa.rt_hist = moe_hist_cur_;  // (in-kernel routing or the dispatch's tables)
    fa.active = b.active;
    fa.num_active = b.num_active;
    fa.offsets = b.offsets;
    fa.a_rows = b.row_src;
    fa.routed_bf16 = !fp4;
    fa.xq = xq;
    fa.xs = static_cast<const uint8_t*>(xs);
    fa.x_rows = x_rows;
    fa.w13 = fp4 ? static_cast<const void*>(W.w13_4) : W.w13_16;
    fa.sf13 = W.sf13;
    fa.alpha13 = W.alpha13;
    fa.w2 = fp4 ? static_cast<const void*>(W.w2_4) : W.w2_16;
    fa.sf2 = W.sf2;
    fa.alpha2 = W.alpha2;
    fa.hq = fp4 ? static_cast<void*>(b.hq4) : b.h16;
    fa.hsa = b.hsa4;
    fa.h_rows = fp4 ? b.h4_rows : b.h16_rows;
    fa.y = b.y;
    // the BF16 shared expert in the same launch (GLM_FUSE_SHARED=0: separately)
    static const bool fuse_shared = env_on("GLM_FUSE_SHARED");
    const bool sh = fuse_shared && sh_y && sh_T > 0 && W.sh_inter > 0;
    if (sh) {
      fa.sh_inter = W.sh_inter;
      fa.sh_x = b.x;
      fa.sh_x_rows = b.x4_rows;
      fa.sh_T = sh_T;
      fa.sh_gu = W.sh_gate_up.w;
      fa.sh_dn = W.sh_down.w;
      fa.sh_h = b.sh_h;
      fa.sh_h_rows = b.x4_rows;
      fa.sh_part = b.sh_part;
      fa.sh_y = sh_y;
      fa.sh_ldy = H;
      // its weights into L2 before the kernel's dependency wait (GLM_MOE_SHPF: 0 off, 1 gate / up,
      // 2 gate / up and down; default 2) up to GLM_MOE_SHPF_T tokens (default 8): the CTAs resident
      // before the wait request them while HBM idles under the boundary and the router, so that the
      // shared expert's later loads (the gate / up stages past the ones issued before the wait, and the
      // down units) hit L2 instead of competing with the routed experts' first wave. TP4 + MoE TP
      // decode at 110K, MTP 3 (c1r10moe, base c1int11): B1 -0.4..-0.7%, B2 -0.3..-1.0%; B1 trace (one
      // layer) end -0.6 us, last gate / up flag -0.7 us. (Round 1, before S2_EARLY / t0: -0.30% at 4
      // tokens and +0.15 / +0.16 / +0.33% at 8 / 12 / 16, 131K context, TP4 + EP4)
      static const int sh_pf = env_int("GLM_MOE_SHPF", 2);
      static const int sh_pf_t = env_int("GLM_MOE_SHPF_T", 8);
      fa.sh_pf = T <= sh_pf_t ? sh_pf : 0;
      // requested by the last GLM_MOE_SHPF_CTAS CTAs (0: all): resident as the router before the kernel exits, past
      // its post-wait chain (the first CTAs land while it runs: their requests slowed it by ~0.2 us per layer)
      static const int sh_pf_ctas = env_int("GLM_MOE_SHPF_CTAS", 64);
      fa.sh_pf_ctas = sh_pf_ctas;
    }
    // token-major outputs for the boundary after this layer (moe_tm_req_: its kTm instances), under MoE tensor
    // parallelism (every pair on this rank) with the in-kernel routing and the fused shared expert: routed pair s of
    // token t at row t K1 + s (moe_fp4's y_tm), the shared expert's row of token t at slot top_k of the token's rows
    moe_tm_out_ = moe_tm_req_ && rtk && !wide && sh && W.local.ep == 1 && G == cfg_.n_experts && W.local.lo == 0;
    if (moe_tm_out_) {
      fa.y_tm = true;
      fa.sh_y = b.y + (size_t)cfg_.top_k * H;
      fa.sh_ldy = K1 * H;
    }
    // the kernel's first claim and the tables at once (GLM_MOE_TAB_EARLY=0: after the item count)
    static const bool tab_early = env_int("GLM_MOE_TAB_EARLY", 1) != 0;
    fa.tab_early = tab_early;
    // attention DP: the combine after this kernel reads the dispatch's pair positions and the gather's
    // weights before its own wait (dp_combine_rs_lamport pre; GLM_ADP_COMBINE_PRE=0: off)
    static const bool combine_pre = env_int("GLM_ADP_COMBINE_PRE", 1) != 0;
    fa.late_trigger = pc_.adp && combine_pre;
    fa.ctr = b.mf4_ctr;
    fa.H = H;
    fa.Il = Il;
    fa.G = G;
    fa.limit = cfg_.swiglu_limit;
    fa.gs2 = W.gs2;
    if (moe_trace_ && moe_call_++ == moe_trace_call_) fa.trace = moe_trace_;
    if (wide)
      k::moe_fp4_wide(fa, T, sm_count_, stream_);
    else
      k::moe_fp4_fused(fa, T, sm_count_, stream_);
    if (rtk && moe_stats_)
      k::moe_route_stats(b.topk_ids, T, K1, cfg_.n_experts, W.local.ep, moe_stats_, stream_);
    moe_late_last_ = fa.late_trigger && !(rtk && moe_stats_);
    return sh;
  }
  CHECK(ra == nullptr, "moe_experts_q: routing in the dispatch only on the fused path");
  moe_tm_out_ = false;
  const bool mtp_grp = mtp_moe_tp_ && &W == &w_.mtp.moe;  // (the tensor-parallel MTP experts' grouped GEMMs)
  k::moe_permute_rows(fp4 ? b.xp4 : reinterpret_cast<uint8_t*>(b.xp16), b.sfp4, b.pair_pos,
                      b.counts, b.offsets, b.pad, static_cast<const uint8_t*>(xq),
                      static_cast<const uint8_t*>(xs), ids, T, K1, map, G, H, fp4, stream_);
  if (fp4) {
    // (the expected rows per expert pick the grouped GEMMs' tile shape)
    const int rows_hint = (int)((int64_t)T * cfg_.top_k / cfg_.n_experts);
    // (its work items, at most ceil(R / 128) + G, within the hidden-row scale blocks and counters)
    if (moe_pf_max_rows() > 0 && rows_hint <= moe_pf_max_rows() && G <= k::kMoePfMaxGroups &&
        k::moe_fp4_prefill_items(R, G) <= b.hsa_pf_items) {
      // gate / up GEMM, SwiGLU + NVFP4 and down GEMM in one launch (outputs bitwise the separate
      // path's on the test shapes)
      k::MoePrefillArgs pa;
      pa.offsets = b.offsets;
      pa.pad = b.pad;
      pa.xq = b.xp4;
      pa.xs = b.sfp4;
      pa.x_rows = b.xp4_rows;
      pa.w13 = W.w13_4;
      pa.sf13 = W.sf13;
      pa.alpha13 = W.alpha13;
      pa.w2 = W.w2_4;
      pa.sf2 = W.sf2;
      pa.alpha2 = W.alpha2;
      pa.hq = b.hq4;
      pa.hsa = b.hsa_pf;
      pa.h_rows = b.h4_rows;
      pa.rows = R;
      pa.hs_items = b.hsa_pf_items;
      pa.y = b.y;
      pa.ctr = b.pf_ctr;
      pa.H = H;
      pa.Il = Il;
      pa.G = G;
      pa.limit = cfg_.swiglu_limit;
      pa.gs2 = W.gs2;
      k::moe_fp4_prefill(pa, sm_count_, stream_);
      return false;
    }
    (mtp_grp ? fp4_g1m_ : fp4_g1_)->run(b.xp4, b.sfp4, W.w13_4, W.sf13, W.alpha13, b.h13, b.offsets, b.pad,
                                      stream_, rows_hint);
    k::swiglu_quant_nvfp4(b.hq4, b.hs4, b.h13, R, Il, cfg_.swiglu_limit, W.gs2, stream_,
                          b.offsets, b.pad, G, b.offsets + G, /*gu64=*/true);
    (mtp_grp ? fp4_g2m_ : fp4_g2_)->run(b.hq4, b.hs4, W.w2_4, W.sf2, W.alpha2, b.y, b.offsets, b.pad, stream_,
                                      rows_hint);
  } else {
    (mtp_grp ? bf_g1m_ : bf_g1_)->run(b.xp16, W.w13_16, b.h13, b.offsets, stream_);
    k::swiglu_bf16(b.h16, b.h13, R, Il, cfg_.swiglu_limit, stream_, b.offsets + G,
                   /*gu64=*/true);
    (mtp_grp ? bf_g2m_ : bf_g2_)->run(b.h16, W.w2_16, b.y, b.offsets, stream_);
  }
  return false;
}

void ModelRunner::moe_shared(const MoeW& W, int T, bf16* out) {
  Buffers& b = *b_;
  if (T == 0) return;
  const int H = cfg_.hidden, Is = W.sh_inter;
  bf16_dense(b.x, H, W.sh_gate_up.w, H, b.sh_gu, 2 * Is, false, T, 2 * Is, H);
  k::swiglu_bf16(b.sh_h, b.sh_gu, T, Is, cfg_.swiglu_limit, stream_, nullptr, /*gu64=*/true);
  bf16_dense(b.sh_h, Is, W.sh_down.w, Is, out, H, false, T, H, Is);
}

// Prefill-sized MoE layers: the shared expert (cuBLASLt GEMMs + SwiGLU, compute-bound) runs on the
// side stream while the routing, the NVFP4 quantization, the row permutation and the routed experts
// (latency- / memory-bound) run on stream_; same kernels and inputs, bitwise the serial order's
// outputs. GLM_MOE_SH_FORK=0: in stream order; GLM_MOE_SH_FORK_MIN_T: smallest step (tokens).
static int moe_sh_fork_min_t() {
  static const int v = env_int("GLM_MOE_SH_FORK", 1) != 0 ? env_int("GLM_MOE_SH_FORK_MIN_T", 512) : 0;
  return v;
}

bool ModelRunner::moe_shared_fork(const MoeW& W, int T, bf16* out) {
  if (moe_sh_fork_min_t() <= 0 || T < moe_sh_fork_min_t() || W.sh_inter <= 0) return false;
  CUDA_CHECK(cudaEventRecord(ev_sh_fork_, stream_));
  CUDA_CHECK(cudaStreamWaitEvent(side_stream_, ev_sh_fork_, 0));
  std::swap(stream_, side_stream_);
  std::swap(gemm_, gemm2_);
  moe_shared(W, T, out);
  std::swap(gemm_, gemm2_);
  std::swap(stream_, side_stream_);
  CUDA_CHECK(cudaEventRecord(ev_sh_join_, side_stream_));
  return true;
}

void ModelRunner::moe_shared_join() { CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_sh_join_, 0)); }

// RF: whether a main layer's MoE of T tokens takes moe_router_mma_ks (layer_moe's route_ks below) at the RF form's size,
// so that its attention-side boundary may write the router's copies (the layer loop asks the boundary for them)
bool ModelRunner::rf_layer_ok(const MoeW& W, int T) const {
  const int E = cfg_.n_experts, H = cfg_.hidden;
  return rf_x_ && T == k::kRouterRfT && !pc_.adp && pc_.tp == 4 && W.fmt == WFmt::kNvfp4 &&
         E == k::kRouterRfGroups * 16 && H == 4096 && fused_moe(W, T) && T <= moe_route_in_max_t() &&
         W.local.shared_dyn == 0 && k::moe_fp4_route_in_ok(T, E, cfg_.top_k, W.local.n) && router_mma_in(T) &&
         k::moe_fp4_route_ks_ok(T, H, W.inter_local, W.sh_inter, false);
}

void ModelRunner::layer_moe(const MoeW& W, int T) {
  // (RF: the attention-side boundary just wrote this router's x copies: rf_set_)
  const bool rf = rf_ready_;
  rf_ready_ = false;
  // (SR pending: a chained MTP pass's summing form, folded into the tensor-core router below when that router runs)
  bool sr = false;
  if (sr_pend_) {
    sr_pend_ = false;
    const int E = cfg_.n_experts;
    static const bool mtp_rmma = env_int("GLM_MTP_ROUTER_MMA", 1) != 0;
    sr = &W == &w_.mtp.moe && W.fmt != WFmt::kFp8 && fused_moe(W, T) && T <= moe_route_in_max_t() &&
         W.local.shared_dyn == 0 && k::moe_fp4_route_in_ok(T, E, cfg_.top_k, W.local.n) &&
         (router_mma_in(T) || (mtp_rmma && T <= 3)) &&
         !(router_mma_in(T) && W.fmt == WFmt::kNvfp4 &&
           k::moe_fp4_route_ks_ok(T, cfg_.hidden, W.inter_local, W.sh_inter, false)) &&
         k::mtp_sr_ok(T, cfg_.hidden, pc_.tp, sr_args_.max_elems, E);
    if (!sr)
      k::mtp_lamport_norm(T, cfg_.hidden, false, sr_args_.peers, ar_epochs_, pc_.rank, pc_.tp, ar_max_elems_,
                          ar_max_blocks_, sr_args_.resid, true, sr_args_.w, sr_args_.out, nullptr, nullptr,
                          sr_args_.eps, sr_late_, stream_, nullptr);
  }
  if (W.fmt != WFmt::kFp8) {
    // NVFP4 / BF16 routed experts on the grouped GEMMs; the shared expert's partial (this rank's
    // share of its features) in the rows its routing slot points at, summed by the all-reduce
    Buffers& b = *b_;
    const int H = cfg_.hidden;
    const void* xq = b.x;
    const void* xs = nullptr;
    // decode: the router logits here, the routing inside the fused kernel (moe_route_in_max_t) or
    // in the fused path's dispatch kernel
    const int E = cfg_.n_experts;
    const bool route_k = fused_moe(W, T) && T <= moe_route_in_max_t() && W.local.shared_dyn == 0 &&
                         k::moe_fp4_route_in_ok(T, E, cfg_.top_k, W.local.n);
    CHECK(!sr || route_k, "SR: the in-kernel routing's conditions");
    CHECK(!rf || route_k, "RF: the in-kernel routing's conditions (rf_layer_ok)");
    bf16* sh_y = b.y + (size_t)T * cfg_.top_k * H;
    // prefill-sized steps: the shared expert concurrently on the side stream
    const bool sh_fork = !fused_moe(W, T) && moe_shared_fork(W, T, sh_y);
    bool route_in = false, route_ks = false;
    if (route_k) {
      route_in = true;
      // (GLM_MTP_ROUTER_MMA, default 1: the MTP layer's router at 1-3 tokens (the chained passes, pass 1's picked rows)
      // on the tensor cores as at 4: the cluster FMA router's CTAs keep the fused MoE kernel from launching beside
      // them; the logits' fp32 sums in the tensor-core router's order, the drafts' path only)
      static const bool mtp_rmma = env_int("GLM_MTP_ROUTER_MMA", 1) != 0;
      const bool rmma = router_mma_in(T) || (mtp_rmma && &W == &w_.mtp.moe && T <= 3);
      // the tensor-core router hands the in-kernel routing (moe_fp4's in-CTA routing under MoE TP, <= 4 tokens here)
      // each pair's routing key and score instead of its logit (moe_router_mma_ks: the exp / reciprocal / bias of
      // every score made by 16 threads per router CTA, off the MoE kernel's routing chain; bitwise the same ids and
      // weights; GLM_MOE_RT_KS=0: logits)
      // (SR: the summing form's x and these logits from one kernel, bitwise the norm + moe_router_mma)
      if (sr) {
        CHECK(rmma, "SR: the tensor-core router's conditions");
        k::mtp_sr_router(b.router_logits, W.router, T, E, H, sr_args_, stream_);
      }
      // (RF: the same words from the boundary's copies, polled instead of after its grid; rf_layer_ok held when the
      // boundary was asked for them)
      unsigned long long* const ksw = reinterpret_cast<unsigned long long*>(b.router_logits);
      if (rf) {
        CHECK(!sr && router_mma_in(T) && W.fmt == WFmt::kNvfp4 &&
                  k::moe_fp4_route_ks_ok(T, H, W.inter_local, W.sh_inter, false) &&
                  k::moe_router_mma_ks_rf(ksw, rf_set_, W.router, W.bias, T, E, H, stream_, rf_mode()),
              "RF: the boundary wrote the router's copies, the RF router must read them");
        route_ks = true;
        if (rf_chk_ks_) {  // (diagnostic: the same words from b.x)
          CHECK(k::moe_router_mma_ks(rf_chk_ks_, b.x, W.router, W.bias, T, E, H, stream_), "RF check");
          k::moe_ks_check(ksw, rf_chk_ks_, T * E, rf_chk_ctr_, stream_);
        }
      } else {
        route_ks = !sr && router_mma_in(T) && W.fmt == WFmt::kNvfp4 &&
                   k::moe_fp4_route_ks_ok(T, H, W.inter_local, W.sh_inter, false) &&
                   k::moe_router_mma_ks(ksw, b.x, W.router, W.bias, T, E, H, stream_);
      }
      if (!sr && !route_ks && !(rmma && k::moe_router_mma(b.router_logits, b.x, W.router, T, E, H, stream_)) &&
          !(router_fast(T) && T <= k::kRouterMaxT &&
            k::moe_router_logits(b.router_logits, b.x, W.router, T, E, H, stream_)))
        bf16_dense(b.x, H, W.router, H, b.router_logits, E, true, T, E, H, /*pipe_ok=*/false);
    } else {
      route_in = fused_moe(W, T) && router_fast(T) && T <= k::kRouterMaxT &&
                 k::moe_router_logits(b.router_logits, b.x, W.router, T, E, H, stream_);
      if (!route_in) moe_route(W, T);
    }
    if (W.fmt == WFmt::kNvfp4) {
      // (the cluster boundary before this layer may already have quantized b.x: x4_ready_)
      if (!x4_ready_) k::nvfp4_quant(b.x4, b.x4s, b.x, H, T, H, W.gs13, /*swz=*/true, stream_);
      xq = b.x4;
      xs = b.x4s;
    }
    x4_ready_ = false;
    const k::MoeRouteArgs ra{b.router_logits, W.bias, cfg_.top_k, cfg_.routed_scale, b.topk_ids,
                             b.topk_w, route_ks};
    if (!moe_experts_q(W, T, xq, xs, b.x4_rows, b.topk_ids, 0, /*shared_mode=*/1,
                       route_in ? &ra : nullptr, T, sh_y, route_k) &&
        !sh_fork)
      moe_shared(W, T, sh_y);
    if (sh_fork) moe_shared_join();
    return;
  }
  // decode: the router logits here, the routing inside the experts' dispatch kernel
  if (router_fast(T) && T <= k::kRouterMaxT &&
      k::moe_router_logits(b_->router_logits, b_->x, W.router, T, cfg_.n_experts, cfg_.hidden,
                           stream_)) {
    moe_experts(W, T, b_->xq, b_->xs, b_->topk_ids, 0, -1, /*route=*/true);
    return;
  }
  moe_route(W, T);
  moe_experts(W, T, b_->xq, b_->xs, b_->topk_ids, 0);
}

// Attention DP: the MoE of this rank's T tokens (c: tokens of every rank). Routing is local; the
// routed tokens of all ranks are gathered, this rank's experts process all of them, and the
// combined outputs are reduce-scattered back -> b.out [T, hidden].
void ModelRunner::moe_dp(const MoeW& W, int T, const k::DpCounts& c, const int* tok_slot) {
  if (W.fmt != WFmt::kFp8) {
    moe_dp_q(W, T, c, tok_slot);
    return;
  }
  Buffers& b = *b_;
  const int H = cfg_.hidden, K1 = cfg_.top_k + 1;
  CHECK(c.n[pc_.rank] == T, "attention DP token counts disagree with the step");
  // padding tokens (CUDA-graph batch padding, idle ranks' dummy sequences) skip the experts: they
  // only cost expert weight reads (GLM_ADP_SKIP_DUMMY=0: route them like real tokens)
  static const bool skip_dummy = [] {
    const char* e = getenv("GLM_ADP_SKIP_DUMMY");
    return !(e && e[0] == '0');
  }();
  moe_route(W, T, skip_dummy ? tok_slot : nullptr);
  if (c.max() <= k::kDpLamportTokens && c.total() <= rc_.max_num_tokens) {
    // decode-sized: Lamport exchange over peer memory, compact gathered layout
    k::dp_gather_lamport(b.g_xq, b.g_xs, b.g_ids, b.g_w, b.xq, b.xs, b.topk_ids, b.topk_w, H, K1,
                         c, dp_peers_, dp_state_, pc_.rank, stream_);
    const int Tg = c.total();
    moe_experts(W, Tg, b.g_xq, b.g_xs, b.g_ids, 0);
    k::dp_combine_rs_lamport(b.out, b.y, b.g_w, b.pair_pos, K1, H, c, dp_peers_,
                             dp_state_ + k::kDpStateWords, pc_.rank, stream_);
    return;
  }
  const size_t rb = k::dp_row_bytes(H, K1);
  // Large steps are mostly one rank's prefill chunk and the others' few decode tokens: the
  // exchange runs per rank on the compact layout (rank q's rows at c.offset(q)), a broadcast from
  // every rank of its rows and a reduce of every rank's rows' partial outputs to it, in one NCCL
  // group. The chain-pipelined broadcast / reduce carry the large segment over each link about
  // once; the rank-padded all-gather / reduce-scatter carried every rank's padding too and the
  // reduce-scatter (n-1)/n of all of it (GLM_ADP_COLL=0: the padded collectives).
  static const bool per_rank_coll = [] {
    const char* e = getenv("GLM_ADP_COLL");
    return !(e && e[0] == '0');
  }();
  static const bool compact_env = [] {
    const char* e = getenv("GLM_ADP_COMPACT");
    return !(e && e[0] == '0');
  }();
  if (per_rank_coll && compact_env) {
    const int total = c.total(), C = 2 * rc_.max_num_tokens;
    k::dp_pack(b.dp_send, b.xq, b.xs, b.topk_ids, b.topk_w, T, H, K1, stream_);
    NCCL_CHECK(ncclGroupStart());
    for (int q = 0; q < c.dp; ++q)
      if (c.n[q] > 0)
        NCCL_CHECK(ncclBroadcast(b.dp_send, b.dp_recv + (size_t)c.offset(q) * rb,
                                 (size_t)c.n[q] * rb, ncclUint8, q, comm_, stream_));
    NCCL_CHECK(ncclGroupEnd());
    // (compact rows: the padded unpack with one segment of `total` rows)
    k::DpCounts one;
    one.dp = 1;
    one.n[0] = total;
    k::dp_unpack(b.g_xq, b.g_xs, b.g_ids, b.g_w, b.dp_recv, total, H, K1, one, stream_);
    for (int r0 = 0; r0 < total; r0 += C) {
      const int n = std::min(C, total - r0);
      moe_experts(W, n, b.g_xq + (size_t)r0 * H, b.g_xs + (size_t)r0 * (H / 128),
                  b.g_ids + (size_t)r0 * K1, r0, n);
      k::moe_combine(b.moe_partial + (size_t)r0 * H, b.y, b.g_w + (size_t)r0 * K1, b.pair_pos,
                     nullptr, n, K1, H, stream_);
    }
    NCCL_CHECK(ncclGroupStart());
    for (int q = 0; q < c.dp; ++q)
      if (c.n[q] > 0)
        NCCL_CHECK(ncclReduce(b.moe_partial + (size_t)c.offset(q) * H, b.out, (size_t)c.n[q] * H,
                              ncclBfloat16, ncclSum, q, comm_, stream_));
    NCCL_CHECK(ncclGroupEnd());
    return;
  }
  // large steps: NCCL all-gather / reduce-scatter on the rank-padded layout ([dp][T_cap] rows)
  const int T_cap = c.max(), rows = c.dp * T_cap;
  k::dp_pack(b.dp_send, b.xq, b.xs, b.topk_ids, b.topk_w, T, H, K1, stream_);
  NCCL_CHECK(ncclAllGather(b.dp_send, b.dp_recv, (size_t)T_cap * rb, ncclUint8, comm_, stream_));
  // The experts read every routed expert's weights once per pass: the real tokens of all ranks
  // go through them together (typically one rank's prefill chunk and the others' decode tokens:
  // one pass), not rank segment by rank segment of the padded layout, where every rank's few
  // decode tokens re-read most experts' weights (GLM_ADP_COMPACT=0: the padded passes).
  static const bool compact = [] {
    const char* e = getenv("GLM_ADP_COMPACT");
    return !(e && e[0] == '0');
  }();
  if (compact) {
    k::dp_unpack_compact(b.g_xq, b.g_xs, b.g_ids, b.g_w, b.dp_recv, T_cap, H, K1, c, stream_);
    const int total = c.total(), C = 2 * rc_.max_num_tokens;
    for (int r0 = 0; r0 < total; r0 += C) {
      const int n = std::min(C, total - r0);
      moe_experts(W, n, b.g_xq + (size_t)r0 * H, b.g_xs + (size_t)r0 * (H / 128),
                  b.g_ids + (size_t)r0 * K1, r0, n);
      k::dp_combine_padded(b.moe_partial, b.y, b.g_w + (size_t)r0 * K1, b.pair_pos, n, K1, H, c,
                           T_cap, r0, stream_);
    }
    NCCL_CHECK(ncclReduceScatter(b.moe_partial, b.out, (size_t)T_cap * H, ncclBfloat16, ncclSum,
                                 comm_, stream_));
    return;
  }
  k::dp_unpack(b.g_xq, b.g_xs, b.g_ids, b.g_w, b.dp_recv, T_cap, H, K1, c, stream_);
  const int C = rc_.max_num_tokens;
  for (int r0 = 0; r0 < rows; r0 += C) {
    const int n = std::min(C, rows - r0);
    int real = 0;  // tokens in this chunk (the rest is padding up to T_cap per rank)
    for (int r = 0; r < c.dp; ++r)
      real += std::max(0, std::min(r0 + n, r * T_cap + c.n[r]) - std::max(r0, r * T_cap));
    moe_experts(W, n, b.g_xq + (size_t)r0 * H, b.g_xs + (size_t)r0 * (H / 128),
                b.g_ids + (size_t)r0 * K1, r0, real);
    k::moe_combine(b.moe_partial + (size_t)r0 * H, b.y, b.g_w + (size_t)r0 * K1, b.pair_pos,
                   nullptr, n, K1, H, stream_);
  }
  NCCL_CHECK(ncclReduceScatter(b.moe_partial, b.out, (size_t)T_cap * H, ncclBfloat16, ncclSum,
                               comm_, stream_));
}

// Attention DP with NVFP4 / BF16 routed experts: the exchange carries the tokens' NVFP4 (or BF16)
// rows; the shared expert runs on every rank for its own tokens, added after the combine.
void ModelRunner::moe_dp_q(const MoeW& W, int T, const k::DpCounts& c, const int* tok_slot) {
  Buffers& b = *b_;
  const int H = cfg_.hidden, K1 = cfg_.top_k + 1;
  CHECK(c.n[pc_.rank] == T, "attention DP token counts disagree with the step");
  static const bool skip_dummy = [] {
    const char* e = getenv("GLM_ADP_SKIP_DUMMY");
    return !(e && e[0] == '0');
  }();
  const bool lamport = c.max() <= k::kDpLamportTokens && c.total() <= rc_.max_num_tokens;
  // large steps: this rank's shared expert concurrently on the side stream (joined before its add)
  const bool sh_fork = !lamport && T > 0 && moe_shared_fork(W, T, b.sh_out);
  moe_route(W, T, skip_dummy ? tok_slot : nullptr);
  const bool fp4 = W.fmt == WFmt::kNvfp4;
  const k::DpRowFmt f = fp4 ? k::dp_fmt_nvfp4(H) : k::dp_fmt_bf16(H);
  // NVFP4 rows over the Lamport exchange: quantized in the gather's pushes with GLM_DP_QX=1
  const bool qx = fp4 && lamport && k::dp_gather_quantizes();
  const void* xq = b.x;
  const void* xs = nullptr;
  if (fp4 && !qx) {
    k::nvfp4_quant(b.x4, b.x4s, b.x, H, T, H, W.gs13, /*swz=*/true, stream_);
    xq = b.x4;
    xs = b.x4s;
  }
  uint8_t* gq = reinterpret_cast<uint8_t*>(b.g_xq);
  uint8_t* gs = reinterpret_cast<uint8_t*>(b.g_xs);
  bool sh_done = false;  // the shared expert ran in the experts' launch
  bool sh_added = false;  // and the combine added its rows
  if (lamport) {
    if (qx)
      k::dp_gather_lamport_nvfp4(gq, gs, b.g_ids, b.g_w, b.x, H, W.gs13, b.topk_ids, b.topk_w, H,
                                 K1, c, dp_peers_, dp_state_, pc_.rank, stream_);
    else
      k::dp_gather_lamport(gq, gs, b.g_ids, b.g_w, xq, xs, b.topk_ids, b.topk_w, f, K1, c,
                           dp_peers_, dp_state_, pc_.rank, stream_);
    sh_done = moe_experts_q(W, c.total(), gq, gs, rc_.dp * rc_.max_num_tokens, b.g_ids, 0,
                            /*shared_mode=*/2, nullptr, T, b.sh_out);
    // (the shared expert's rows, when they ran in the experts' launch, added by the combine)
    k::dp_combine_rs_lamport(b.out, b.y, b.g_w, b.pair_pos, K1, H, c, dp_peers_,
                             dp_state_ + k::kDpStateWords, pc_.rank, stream_,
                             sh_done ? b.sh_out : nullptr, moe_late_last_);
    sh_added = sh_done;
  } else {  // per-rank broadcasts / reduces on the compact layout (as the FP8 path's default)
    const size_t rb = k::dp_row_bytes(f, K1);
    const int total = c.total(), C = 2 * rc_.max_num_tokens;
    k::dp_pack(b.dp_send, xq, xs, b.topk_ids, b.topk_w, T, f, K1, stream_);
    const bool xg = x_on_ && adp_xchg_env();
    k::XSeg seg;
    seg.dp = c.dp;
    for (int q = 0; q < c.dp; ++q) {
      seg.n[q] = c.n[q];
      seg.off[q] = c.offset(q);
    }
    seg.reuse_after_xchg = true;  // (b.moe_partial: rewritten after the next dispatch all-gather)
    if (xg) {
      void* dst[k::kXMax];
      for (int q = 0; q < c.dp; ++q) dst[q] = x_peers_.dp_recv[q];
      k::x_allgather(x_peers_, pc_.rank, seg, b.dp_send, dst, rb, ++x_ag_ep_, x_relay_ep_,
                     stream_);
    } else {
      NCCL_CHECK(ncclGroupStart());
      for (int q = 0; q < c.dp; ++q)
        if (c.n[q] > 0)
          NCCL_CHECK(ncclBroadcast(b.dp_send, b.dp_recv + (size_t)c.offset(q) * rb,
                                   (size_t)c.n[q] * rb, ncclUint8, q, comm_, stream_));
      NCCL_CHECK(ncclGroupEnd());
    }
    k::DpCounts one;
    one.dp = 1;
    one.n[0] = total;
    k::dp_unpack(gq, gs, b.g_ids, b.g_w, b.dp_recv, total, f, K1, one, stream_);
    // (chunks start at multiples of 128 rows: NVFP4 scale blocks of 128 rows are contiguous)
    CHECK(C % 128 == 0, "attention-DP expert chunks must be multiples of 128 rows");
    for (int r0 = 0; r0 < total; r0 += C) {
      const int n = std::min(C, total - r0);
      moe_experts_q(W, n, gq + (size_t)r0 * f.qb, gs + (size_t)r0 * f.sw * 4,
                    rc_.dp * rc_.max_num_tokens - r0, b.g_ids + (size_t)r0 * K1, r0,
                    /*shared_mode=*/2);
      k::moe_combine(b.moe_partial + (size_t)r0 * H, b.y, b.g_w + (size_t)r0 * K1, b.pair_pos,
                     nullptr, n, K1, H, stream_);
    }
    if (xg) {
      const int oo[k::kXMax] = {};  // every owner's rows start at row 0 of its b.out
      k::x_reduce(x_peers_, pc_.rank, seg, x_peers_.moe_partial, x_peers_.out, oo, H, ++x_rs_ep_,
                  stream_);
    } else {
      NCCL_CHECK(ncclGroupStart());
      for (int q = 0; q < c.dp; ++q)
        if (c.n[q] > 0)
          NCCL_CHECK(ncclReduce(b.moe_partial + (size_t)c.offset(q) * H, b.out, (size_t)c.n[q] * H,
                                ncclBfloat16, ncclSum, q, comm_, stream_));
      NCCL_CHECK(ncclGroupEnd());
    }
  }
  if (T > 0 && !sh_added) {
    if (sh_fork)
      moe_shared_join();
    else if (!sh_done)
      moe_shared(W, T, b.sh_out);
    k::add_rows_bf16(b.out, b.sh_out, T, H, stream_);
  }
}

void ModelRunner::moe_combine_allreduce(int T) {
  Buffers& b = *b_;
  const int H = cfg_.hidden, K1 = cfg_.top_k + 1;
  CHECK(!moe_tm_out_, "moe_combine_allreduce: token-major MoE outputs (only the kTm boundary reads them)");
  if (pc_.tp > 1 && ar_enabled_) {
    k::MoeCombineArgs cm;
    cm.y = b.y;
    cm.w = b.topk_w;
    cm.pair_pos = b.pair_pos;
    cm.K1 = K1;
    cm.hidden = H;
    if (k::custom_allreduce_moe(b.out, cm, (size_t)T * H, ar_peers_, ar_epochs_, pc_.rank, pc_.tp,
                                ar_max_elems_, ar_max_blocks_, stream_))
      return;
  }
  k::moe_combine(b.out, b.y, b.topk_w, b.pair_pos, nullptr, T, K1, H, stream_);
  allreduce(b.out, (size_t)T * H);
}

// L2 prefetch of a decode MoE layer's experts of the previous step (their weights' four segments,
// by descending token count) on pf_stream_ during the boundary before the layer, while HBM idles:
// steps of GLM_MOE_PF_MIN_T .. GLM_MOE_PF_MAX_T tokens (default 17 .. 64; GLM_MOE_PF=0: off, and no
// history), GLM_MOE_PF_MB MB at most (default 48), GLM_MOE_PF_CTAS CTAs of 128 threads (default
// 32); with expert parallelism (whole experts per rank, ~16 MB each: 48 MB held 3 of them)
// GLM_MOE_PF_MB_EP / GLM_MOE_PF_CTAS_EP (default 96 / 96: TP4 + EP4 decode at 32-64 tokens -0.9 to
// -1.8%, every round; 128 MB overruns the boundary's window: +2.7% at 32 tokens; with MoE TP 96 MB
// measured within noise, so 48 stays there), GLM_MOE_PF_CHUNK_KB per bulk prefetch (default 32),
// GLM_MOE_PF_PHASE2=0: per expert all four
// segments (else every expert's gate / up before the downs). Prefetches change no arithmetic. The
// fused kernel records the history from GLM_MOE_PF_HIST_MIN_T tokens (default 17: at 4 tokens the
// recording alone measured +0.35%).
// From 17 tokens the attention's o_proj is a cuBLAS GEMM (no PDL edge into the boundary), so the
// fork costs nothing; at 4-16 tokens it breaks the GEMV -> boundary PDL chain (TP4 + MoE TP, 110K,
// a fork with nothing prefetched: +1.8% at 4 tokens, +1.1% at 8, +2.0% at 16).
struct MoePfCfg {
  int on, min_t, max_t, hist_min_t, ctas, ctas_ep;
  size_t cap, cap_ep, chunk;
  bool two_phase;
  // attention DP (GLM_MOE_PF_ADP=0: off): the experts' launch takes every rank's tokens, so the step's
  // experts come from all ranks' routing; GLM_MOE_PF_ADP_MB (cap, default 64), GLM_MOE_PF_ADP_ORDER
  // (1, default: by token count as under TP; 0: the kernel's work item order), GLM_MOE_PF_ADP_MIN_T
  // (this rank's tokens from which the history / prefetch run, default 5: at one session per rank it gains
  // nothing and, once gemv_tma shortens the attention half, still streams when the MoE starts: +2% there),
  // GLM_MOE_PF_ADP_FORK=1: the
  // fork after the FFN boundary instead of before it. DEP4 decode at 110K (bench_c32, MTP 3 at 2.384,
  // 2 rounds): 2 sessions per rank 9.787 / 9.749 -> 9.544 / 9.513 ms (-2.4%), 1 per rank 8.820 /
  // 8.805 -> 8.811 / 8.763; item order -1.2..-2.1% / +0.7%, 96 / 128 MB less (128 MB: +5.6% at 1
  // per rank); the fork after the boundary +1.2..+1.7% at 3 per rank
  int adp, adp_order;
  size_t adp_cap;
  int adp_min_t, adp_fork_after;
};
static const MoePfCfg& moe_pf_cfg() {
  static const MoePfCfg c = [] {
    MoePfCfg v;
    v.on = env_int("GLM_MOE_PF", 1);
    v.min_t = env_int("GLM_MOE_PF_MIN_T", 17);
    v.max_t = env_int("GLM_MOE_PF_MAX_T", 64);
    v.hist_min_t = env_int("GLM_MOE_PF_HIST_MIN_T", 17);
    v.ctas = env_int("GLM_MOE_PF_CTAS", 32);
    v.cap = (size_t)env_int("GLM_MOE_PF_MB", 48) << 20;
    v.ctas_ep = env_int("GLM_MOE_PF_CTAS_EP", 96);
    v.cap_ep = (size_t)env_int("GLM_MOE_PF_MB_EP", 96) << 20;
    v.chunk = (size_t)env_int("GLM_MOE_PF_CHUNK_KB", 32) * 1024;
    v.two_phase = env_int("GLM_MOE_PF_PHASE2", 1) != 0;
    v.adp = env_int("GLM_MOE_PF_ADP", 1);
    v.adp_order = env_int("GLM_MOE_PF_ADP_ORDER", 1);
    v.adp_cap = (size_t)env_int("GLM_MOE_PF_ADP_MB", 64) << 20;
    v.adp_min_t = env_int("GLM_MOE_PF_ADP_MIN_T", 5);
    v.adp_fork_after = env_int("GLM_MOE_PF_ADP_FORK", 0);
    return v;
  }();
  return c;
}

void ModelRunner::moe_pf_async(const MoeW& W, const int* hist) {
  const MoePfCfg& c = moe_pf_cfg();
  if (W.fmt != WFmt::kNvfp4 || !W.w13_4 || !W.w2_4) return;
  const int H = cfg_.hidden, Il = W.inter_local;
  k::MoeL2pf a;
  a.hist = hist;
  a.hist_max = k::kMoeFp4HistMax;
  a.n_groups = W.local.n;
  a.seg[0] = W.w13_4;
  a.stride[0] = (size_t)2 * Il * (H / 2);
  a.seg[1] = W.sf13;
  a.stride[1] = k::nvfp4_sf_bytes(2 * Il, H);
  a.seg[2] = W.w2_4;
  a.stride[2] = (size_t)H * (Il / 2);
  a.seg[3] = W.sf2;
  a.stride[3] = k::nvfp4_sf_bytes(H, Il);
  // (expert parallelism under tensor-parallel attention: whole experts, a share of them per rank;
  // attention DP keeps its own cap, GLM_MOE_PF_ADP_MB, and the default CTA count)
  const bool ep = W.local.ep > 1 && !pc_.adp;
  a.cap = pc_.adp ? c.adp_cap : ep ? c.cap_ep : c.cap;
  a.two_phase = c.two_phase;
  a.by_count = !pc_.adp || c.adp_order != 0;
  CUDA_CHECK(cudaEventRecord(ev_pf_, stream_));
  CUDA_CHECK(cudaStreamWaitEvent(pf_stream_, ev_pf_, 0));
  k::moe_l2_prefetch(a, ep ? c.ctas_ep : c.ctas, c.chunk, pf_stream_);
  pf_forked_ = true;
}

void ModelRunner::l2pf_async(const void* p, size_t bytes) {
  if (!pf_ok_) return;
  const L2pfCfg& pf = l2pf_cfg();
  CUDA_CHECK(cudaEventRecord(ev_pf_, stream_));
  CUDA_CHECK(cudaStreamWaitEvent(pf_stream_, ev_pf_, 0));
  k::l2_prefetch(p, bytes, pf.ctas, pf.chunk, pf_stream_);
  pf_forked_ = true;
}

void ModelRunner::forward_impl(int T_step, int B, int S, bool need_sel, int nd, int dt, int Bs,
                               int head) {
  Buffers& b = *b_;
  moe_call_ = 0;
  dense_call_ = 0;
  const int H = cfg_.hidden, hc = cfg_.hc_mult, mix = (2 + hc) * hc;
  // rows of the decoder layers: the step's, or with sequence-parallel prefill this rank's decode
  // rows and its shard of the owner's prefill rows (the owner's other rows return before the head)
  const int T = spa_on_ ? sp_T_ : T_step;
  // decode-only steps of 4-token sequences: their count (the decode attention's query tiles)
  dec_seqs_ = nd == B && dt == 4 && nd * dt == T_step && T == T_step ? nd : 0;
  if (b.ms_pb) ms_prebroadcast();
  k::embed_streams(b.streams, w_.embed, b.ids, T, H, hc, stream_);
  const bool fused_hc = T <= std::max(kFusedHcMaxTokens, fused_hc_max_tokens());
  // Tensor parallelism: the all-reduce of the last sublayer's partial output (b.out, or the MoE
  // combine of the expert outputs) is owed until the next boundary, which does it itself when
  // it runs the cluster kernel (one fewer kernel and no round trip of the sums through memory)
  static const bool ar_fuse_env = [] {
    const char* e = getenv("GLM_AR_FUSE");
    return !(e && e[0] == '0');
  }();
  // (GLM_AR_PUSH=0: the boundary pushes the attention's o_proj sums itself instead of the GEMV)
  static const bool ar_push_env = env_int("GLM_AR_PUSH", 1) != 0;
  // (GLM_AR_PUSH_HOIST: 0 the pushed boundary waits for the GEMV first; 1 the fast form loads its
  // inputs and polls before the PDL wait, which moves to its first store; 2 no wait)
  static const int ar_push_level = 1 + env_int("GLM_AR_PUSH_HOIST", 1);
  const bool fuse_ar = ar_fuse_env && !pc_.adp && pc_.tp > 1 && ar_enabled_ && fused_hc &&
                       k::mhc_fused_cluster(T, H) &&
                       k::allreduce_fusable((size_t)T * H, pc_.tp, ar_max_elems_);
  bool pend_ar = false, pend_moe = false;
  // Deferred Sinkhorn (GLM_MHC_SK=0: off): a fused-all-reduce cluster boundary's Sinkhorn (comb for
  // the next boundary's post-mapping, one warp after the cluster sum: the CTAs' tail, on every
  // boundary's critical path) runs in the next boundary's spare warp while that one's all-reduce is
  // in flight; comb carries the logits in between. Never across the last boundary (mhc_post reads
  // comb).
  static const bool sk_env = env_int("GLM_MHC_SK", 1) != 0;
  const bool sk_on = sk_env && fuse_ar && k::mhc_sk_ok(T, H);
  bool sk_pending = false, hc_last = false;
  auto flush_ar = [&] {
    if (!pend_ar) return;
    if (pend_moe)
      moe_combine_allreduce(T);
    else
      allreduce(b.out, (size_t)T * H);
    pend_ar = false;
  };
  // Sequence-parallel boundaries (tensor parallelism, steps of >= GLM_SP_MIN_T tokens): the
  // replicated large-step boundary reads the 4-stream residual three times on every rank (post-
  // mapping, the mixes GEMM, the pre-mapping: ~220 us per boundary for 8K tokens). Here the
  // sublayer's partial output is reduce-scattered instead of all-reduced, the boundary runs on
  // this rank's quarter of the rows and its output rows are all-gathered (the same traffic as the
  // all-reduce's two halves). The residual streams of the other quarters are left stale: every
  // boundary and the final norm read only this rank's rows.
  static const int sp_min_t = env_int("GLM_SP_MIN_T", 2048);
  const int tpn = pc_.tp;
  const bool sp = !fused_hc && !pc_.adp && tpn > 1 && sp_min_t > 0 && T >= sp_min_t &&
                  rc_.max_num_tokens % tpn == 0;
  const int Tq = sp ? (T + tpn - 1) / tpn : T;          // rows per rank (the last may hold fewer)
  const int q0 = sp ? pc_.rank * Tq : 0;                // this rank's first row
  const int Tr = sp ? std::max(0, std::min(Tq, T - q0)) : T;
  // (GLM_SP_P2P=0: the reduce-scatter / all-gather as NCCL ring collectives instead of pulls of
  // the peers' rows over NVLink: 4K-token mixed step ~73-90 us each at ~0.34 TB/s bus bandwidth)
  static const bool sp_p2p_env = env_int("GLM_SP_P2P", 1) != 0;
  // (GLM_SP_AG_PUSH=0: the all-gather as loads of the peers' rows instead of stores into theirs)
  static const bool sp_ag_push_env = env_int("GLM_SP_AG_PUSH", 1) != 0;
  const bool sp_pull = sp && sp_p2p_ && sp_p2p_env;
  // token-split MLA prefill attention (GLM_MLA_TS, default on): the step's MLA layers attend this
  // rank's rows with every head (layer_mla)
  static const bool ts_env = env_int("GLM_MLA_TS", 1) != 0;
  ts_on_ = ts_step_ = sp_pull && ts_env && ts_p2p_ && b.idx_split == Tq;
  // (GLM_SP_FUSE=0: the boundary as separate kernels: reduce-scatter, post-mapping, mixes GEMM,
  // pre-mapping, all-gather and the FP8 input's NCCL all-gathers)
  static const bool sp_fuse_env = env_int("GLM_SP_FUSE", 1) != 0;
  const bool sp_fuse = sp_pull && sp_ag_push_env && sp_fuse_env && H == 4096 && hc == 4 &&
                       sp_peers_.xq[0] != nullptr;
  // the owed sublayer sum (the MoE combine first) fused with the post-mapping of this rank's rows
  auto sp_reduce_post = [&](bf16* sq) {
    if (pend_moe)
      k::moe_combine(b.out, b.y, b.topk_w, b.pair_pos, nullptr, T, cfg_.top_k + 1, H, stream_);
    k::sp_rs_post(sp_peers_, tpn, pc_.rank, q0, Tr, H, sq, b.post + (size_t)q0 * hc,
                  b.comb + (size_t)q0 * hc * hc, sp_state_, stream_);
    pend_ar = false;
  };
  auto sp_reduce = [&] {  // the owed sublayer sum, this rank's rows only
    if (!pend_ar) return;
    if (pend_moe)
      k::moe_combine(b.out, b.y, b.topk_w, b.pair_pos, nullptr, T, cfg_.top_k + 1, H, stream_);
    if (sp_pull)
      k::sp_rs_pull(sp_peers_, tpn, pc_.rank, q0, Tr, H, sp_state_, stream_);
    else
      NCCL_CHECK(ncclReduceScatter(b.out, b.out + (size_t)q0 * H, (size_t)Tq * H, ncclBfloat16,
                                   ncclSum, comm_, stream_));
    pend_ar = false;
  };
  // Sublayer boundary: post-mapping of the previous sublayer output (b.out) unless first, then
  // the pre-mapping of the next sublayer into b.x.
  // want_q: also emit the FP8 1x128 quantized input (b.xq / b.xs) for FP8 consumers.
  // q4_gs > 0: also the NVFP4 input of an NVFP4 MoE (b.x4 / b.x4s, its global scale q4_gs) when
  // the cluster kernel runs (x4_ready_; GLM_HC_Q4=0: the MoE quantizes b.x itself).
  static const bool hc_q4 = [] {
    const char* e = getenv("GLM_HC_Q4");
    return !(e && e[0] == '0');
  }();
  auto boundary = [&](const HcW& hcw, const bf16* norm_w, bool has_prev, bool want_q,
                      float q4_gs = 0.f) {
    fp8* xq = want_q ? b.xq : nullptr;
    float* xs = want_q ? b.xs : nullptr;
    if (fused_hc) {
      k::ArFuse ar;
      const k::ArFuse* arp = nullptr;
      if (has_prev && pend_ar && fuse_ar) {
        ar.pushed = ar_pushed_ && !pend_moe ? ar_push_level : 0;
        ar_pushed_ = false;
        ar.peers = ar_peers_;
        ar.state = ar_epochs_ + ar_max_blocks_;
        ar.rank = pc_.rank;
        ar.tp = pc_.tp;
        ar.max_elems = ar_max_elems_;
        if (pend_moe) {
          ar.cm.y = b.y;
          ar.cm.w = b.topk_w;
          ar.cm.pair_pos = b.pair_pos;
          ar.cm.K1 = cfg_.top_k + 1;
          ar.cm.hidden = H;
        }
        ar.sk = (sk_pending ? 2 : 0) | (sk_on && !hc_last ? 1 : 0);
        sk_pending = (ar.sk & 1) != 0;
        if (rf_next_) {  // (RF: the router's copies, where the layer loop asked for them; ar_rf_x)
          CHECK(!pend_moe, "RF: an attention-side boundary");
          ar.cm.w = reinterpret_cast<const float*>(rf_next_);
        }
        arp = &ar;
        pend_ar = false;
      } else {
        CHECK(!ar_pushed_, "producer-pushed all-reduce without a fused boundary");
        CHECK(!sk_pending, "deferred Sinkhorn: the next boundary must take it");
        flush_ar();
      }
      const bool q4 = hc_q4 && q4_gs > 0.f;
      // (the MoE combine's rows token-major: moe_tm_out_ of the MoE launch before)
      const bool tm = arp && arp->cm.y && moe_tm_out_;
      moe_tm_out_ = false;
      bool rf_done = false;
      x4_ready_ = k::mhc_fused(b.streams, has_prev ? b.out : nullptr, b.post, b.comb, b.x, xq, xs,
                               hcw.fn, hcw.base, hcw.scale, norm_w, b.hc_partial, b.hc_counter, T,
                               H, hc, cfg_.rms_eps, cfg_.hc_eps, cfg_.hc_iters, cfg_.hc_post_mult,
                               cfg_.rms_eps, stream_, arp, q4 ? b.x4 : nullptr,
                               q4 ? b.x4s : nullptr, q4_gs, tm, &rf_done);
      rf_ready_ = rf_done;
      rf_set_ = rf_done ? rf_next_ : nullptr;
      return;
    }
    x4_ready_ = false;
    if (sp && sp_fuse) {
      // three separable parts: (1) the owed sum of the previous sublayer's partial outputs fused
      // with the post-mapping of this rank's rows (sp_reduce_post: after MoE the combine, then
      // the pulls of the peers' rows); a sublayer whose output is already this rank's rows in
      // b.out rows [q0, q0 + Tr) leaves pend_ar false and gets the post-mapping alone; (2) the
      // mixes GEMM; (3) the pre-mapping fused with the all-gather (x and the FP8 input as stores
      // into the peers, row by row: sp_pre_push)
      bf16* const sq = b.streams + (size_t)q0 * hc * H;
      if (pend_ar) {
        sp_reduce_post(sq);
      } else if (has_prev && Tr > 0) {
        k::mhc_post(sq, b.out + (size_t)q0 * H, b.post + (size_t)q0 * hc,
                    b.comb + (size_t)q0 * hc * hc, Tr, H, hc, stream_);
      }
      if (Tr > 0)
        gemm_->mm_bf16(sq, hc * H, hcw.fn, hc * H, b.mixes + (size_t)q0 * mix, mix, true, Tr, mix,
                       hc * H, stream_);
      k::sp_pre_push(sp_peers_, tpn, pc_.rank, q0, Tr, H, b.post + (size_t)q0 * hc,
                     b.comb + (size_t)q0 * hc * hc, b.x, xq, xs, sq, b.mixes + (size_t)q0 * mix,
                     hcw.base, hcw.scale, norm_w, cfg_.rms_eps, cfg_.hc_eps, cfg_.hc_iters,
                     cfg_.hc_post_mult, cfg_.rms_eps, b.hc_rs + q0, sp_state_, stream_);
      return;
    }
    if (sp) {
      sp_reduce();
      bf16* const sq = b.streams + (size_t)q0 * hc * H;
      if (Tr > 0) {
        if (has_prev)
          k::mhc_post(sq, b.out + (size_t)q0 * H, b.post + (size_t)q0 * hc,
                      b.comb + (size_t)q0 * hc * hc, Tr, H, hc, stream_);
        gemm_->mm_bf16(sq, hc * H, hcw.fn, hc * H, b.mixes + (size_t)q0 * mix, mix, true, Tr, mix,
                       hc * H, stream_);
        k::mhc_pre_apply(b.post + (size_t)q0 * hc, b.comb + (size_t)q0 * hc * hc,
                         b.x + (size_t)q0 * H, xq ? xq + (size_t)q0 * H : nullptr,
                         xs ? xs + (size_t)q0 * (H / 128) : nullptr, sq, b.mixes + (size_t)q0 * mix,
                         hcw.base, hcw.scale, norm_w, Tr, H, hc, cfg_.rms_eps, cfg_.hc_eps,
                         cfg_.hc_iters, cfg_.hc_post_mult, cfg_.rms_eps, stream_, b.hc_rs + q0);
      }
      if (sp_pull && sp_ag_push_env)
        k::sp_ag_push(sp_peers_, tpn, pc_.rank, Tq, T, H, sp_state_, stream_);
      else if (sp_pull)
        k::sp_ag_pull(sp_peers_, tpn, pc_.rank, Tq, T, H, sp_state_, stream_);
      else
        NCCL_CHECK(ncclAllGather(b.x + (size_t)q0 * H, b.x, (size_t)Tq * H, ncclBfloat16, comm_,
                                 stream_));
      if (xq) {
        NCCL_CHECK(ncclAllGather(xq + (size_t)q0 * H, xq, (size_t)Tq * H, ncclUint8, comm_,
                                 stream_));
        NCCL_CHECK(ncclAllGather(xs + (size_t)q0 * (H / 128), xs, (size_t)Tq * (H / 128),
                                 ncclFloat32, comm_, stream_));
      }
      return;
    }
    flush_ar();
    if (has_prev) k::mhc_post(b.streams, b.out, b.post, b.comb, T, H, hc, stream_);
    gemm_->mm_bf16(b.streams, hc * H, hcw.fn, hc * H, b.mixes, mix, true, T, mix, hc * H,
                   stream_);
    k::mhc_pre_apply(b.post, b.comb, b.x, xq, xs, b.streams, b.mixes, hcw.base, hcw.scale,
                     norm_w, T, H, hc, cfg_.rms_eps, cfg_.hc_eps, cfg_.hc_iters,
                     cfg_.hc_post_mult, cfg_.rms_eps, stream_, b.hc_rs);
  };
  const L2pfCfg& pf = l2pf_cfg();
  // (attention DP: off; at 20 tokens per rank the prefetch stream costs +1.9% on the decode step,
  // bench_c32 3-round A/B 14.565 -> 14.842 ms; GLM_L2PF_KDA=2 forces it on)
  pf_ok_ = pf.on && T >= pf.min_t && T <= pf.max_t && (!pc_.adp || pf.on > 1);
  pf_forked_ = false;
  const MoePfCfg& mpf = moe_pf_cfg();
  const int pf_min_t = pc_.adp ? mpf.adp_min_t : mpf.min_t;
  const bool moe_hist_on = mpf.on && (!pc_.adp || mpf.adp) && !spa_on_ &&
                           T >= (pc_.adp ? mpf.adp_min_t : mpf.hist_min_t);
  const bool moe_pf_on = moe_hist_on && T >= pf_min_t && T <= mpf.max_t;
  const bool moe_pf_after = pc_.adp && mpf.adp_fork_after;
  for (int li = 0; li < cfg_.num_layers; ++li) {
    const LayerW& L = w_.layers[li];
    if (L.attn == AttnType::kKDA)  // during the boundary below
      l2pf_async(L.kda.in_proj.w, (size_t)N_in_ * H * sizeof(bf16));
    // (c1r12pk: GLM_PK_ET (default 3) -- the MoE-side boundary before a KDA layer at <= GLM_PK_ET_T tokens (default 4)
    // launches the in_proj early: 1 at its start, 2 right after its PDL wait (the MoE kernel has completed), 3 after its
    // all-reduce push; the in_proj's CTAs stage their weights during the boundary's push / poll (GLM_PK_INPROJ_RW / _PD in
    // layer_kda). GLM_PK_ET_MLA (default 3 while GLM_PK_ET is on): the same before an MLA layer -- its first GEMVs (qkv_a /
    // idx_wq on gemv_pre) stage their slices during the boundary. GLM_PK_ET=0: every pk form off. GLM_PK_ET_T 8 reaches
    // B2's MoE-side boundary (the kMp form at 8 tokens, c1r12-bnd's WT8): no B2 gain (+0.48% vs off, within the band of
    // the arms without B2 code), hence 4)
    static const int pk_et = env_int("GLM_PK_ET", 3);
    static const int pk_et_mla = env_int("GLM_PK_ET_MLA", pk_et ? 3 : 0);
    static const int pk_et_t = env_int("GLM_PK_ET_T", 4);
    k::mhc_set_et(li > 0 && T <= pk_et_t && !pc_.adp ? (L.attn == AttnType::kKDA ? pk_et : pk_et_mla) : 0);
    boundary(L.hc_attn, L.in_norm, li > 0,
             L.attn == AttnType::kMLA && L.mla.fmt == WFmt::kFp8);
    k::mhc_set_et(0);
    ar_push_req_ = ar_push_env && fuse_ar && !spa_on_;
    ar_push_T_ = T;
    if (L.attn == AttnType::kKDA)
      layer_kda(li, L, T, B, nd, dt);
    else if (spa_on_)
      layer_mla_spa(mla_index_[li], L.mla, need_sel);
    else
      layer_mla(li, mla_index_[li], L.mla, T, need_sel);
    ar_push_req_ = false;
    if (!pc_.adp) {  // attention DP: full heads, nothing to reduce
      pend_ar = !ts_summed_;  // (token-split with every head's o_proj: this rank's rows are summed)
      pend_moe = false;
    }
    ts_summed_ = false;
    int* const hist = b.moe_hist + (size_t)li * k::kMoeFp4HistStride;
    if (L.moe && moe_pf_on && !moe_pf_after) moe_pf_async(L.moe_w, hist);  // (during the boundary)
    hc_last = li == cfg_.num_layers - 1;  // (the last boundary: mhc_post reads its comb)
    // (the NVFP4 input of an NVFP4 MoE, or of a dense MLP on the fused kernel)
    // (RF: the router's copies of this layer parity's set, where layer_moe takes moe_router_mma_ks at its RF size)
    rf_next_ = L.moe && rf_layer_ok(L.moe_w, T)
                   ? rf_x_ + (size_t)(li & 1) * k::kRouterRfGroups * k::kRouterRfT * H
                   : nullptr;
    boundary(L.hc_ffn, L.post_norm, true,
             L.moe ? L.moe_w.fmt == WFmt::kFp8 : L.mlp.fmt == WFmt::kFp8,
             L.moe ? (!pc_.adp && L.moe_w.fmt == WFmt::kNvfp4 ? L.moe_w.gs13 : 0.f)
                   : (dense_fused(L.mlp, T) ? L.mlp.gate_up4.gs : 0.f));
    rf_next_ = nullptr;
    if (L.moe) {
      if (pc_.adp) {
        if (moe_pf_on && moe_pf_after) moe_pf_async(L.moe_w, hist);  // (during routing / the gather)
        moe_hist_cur_ = moe_hist_on ? hist : nullptr;
        moe_dp(L.moe_w, T, spa_on_ ? dp_spa_ : dp_tok_, b.token_slot);
        moe_hist_cur_ = nullptr;
      } else {
        moe_hist_cur_ = moe_hist_on ? hist : nullptr;
        // (its consumer: the next layer's attention-side boundary, a fused one with the deferred Sinkhorn's input)
        moe_tm_req_ = fuse_ar && sk_on && li + 1 < cfg_.num_layers && k::mhc_moe_tm_ok(T, H, pc_.tp, cfg_.top_k + 1);
        layer_moe(L.moe_w, T);
        moe_tm_req_ = false;
        moe_hist_cur_ = nullptr;
        pend_ar = true;
        pend_moe = true;
      }
    } else {
      layer_mlp(L.mlp, T);
      if (!pc_.adp) {
        pend_ar = true;
        pend_moe = false;
      }
    }
  }
  ts_on_ = false;  // (the MTP layer's pass over the step's tokens: ts_step_)
  if (pf_forked_) {  // (the prefetches ended long before; only the capture needs the join)
    CUDA_CHECK(cudaEventRecord(ev_pf_join_, pf_stream_));
    CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_pf_join_, 0));
  }
  pf_ok_ = pf_forked_ = false;
  // attention DP: every rank takes part in the vocabulary-parallel head when any rank samples
  const int S_all = pc_.adp ? dp_samp_.total() : S;
  const bool adp_tp_head = pc_.adp && adp_head_tp(S_all, head);
  if (spa_on_) {
    // sequence-parallel prefill: the last post-mapping and the final norm of this rank's rows, the
    // shards' normalized rows into the owner's rows (the MTP layer's input, or b.x as scratch for
    // the sampled rows); then every rank continues with its own step's rows
    bf16* const fin = mtp_ ? b.hfin : b.x;
    k::mhc_post(b.streams, b.out, b.post, b.comb, T, H, hc, stream_);
    k::hc_head_norm(fin, b.streams, w_.final_norm, T, H, hc, cfg_.rms_eps, stream_);
    const int me = pc_.rank, o = b.is_owner;
    NCCL_CHECK(ncclGroupStart());
    if (me == o) {
      for (int r = 0; r < rc_.dp; ++r)
        if (r != o && sp_n_[r] > 0)
          NCCL_CHECK(ncclRecv(fin + (size_t)(sp_td_[o] + sp_lo_[r]) * H, (size_t)sp_n_[r] * H,
                              ncclBfloat16, r, comm_, stream_));
    } else if (sp_n_[me] > 0) {
      NCCL_CHECK(ncclSend(fin + (size_t)sp_td_[me] * H, (size_t)sp_n_[me] * H, ncclBfloat16, o,
                          comm_, stream_));
    }
    NCCL_CHECK(ncclGroupEnd());
    if (S > 0) k::gather_rows(b.head, fin, b.sample_idx, S, H, stream_);
    else if (!mtp_ && !adp_tp_head) return;
  } else if (sp) {
    // sequence-parallel: the last post-mapping and the final norm on this rank's rows, then every
    // rank's normalized rows (the MTP layer's input, or b.x as scratch for the sampled rows)
    bf16* const sq = b.streams + (size_t)q0 * hc * H;
    bf16* const fin = mtp_ ? b.hfin : b.x;
    if (sp_fuse && pend_ar) {
      sp_reduce_post(sq);
    } else {
      sp_reduce();
      if (Tr > 0)
        k::mhc_post(sq, b.out + (size_t)q0 * H, b.post + (size_t)q0 * hc,
                    b.comb + (size_t)q0 * hc * hc, Tr, H, hc, stream_);
    }
    if (Tr > 0) {
      k::hc_head_norm(fin + (size_t)q0 * H, sq, w_.final_norm, Tr, H, hc, cfg_.rms_eps, stream_);
    }
    NCCL_CHECK(ncclAllGather(fin + (size_t)q0 * H, fin, (size_t)Tq * H, ncclBfloat16, comm_,
                             stream_));
    if (S > 0) k::gather_rows(b.head, fin, b.sample_idx, S, H, stream_);
    else if (!mtp_) return;
  } else {
    flush_ar();
    k::mhc_post(b.streams, b.out, b.post, b.comb, T, H, hc, stream_);
    if (mtp_) {
      // the MTP layer consumes the final hidden state of every token
      k::hc_head_norm(b.hfin, b.streams, w_.final_norm, T, H, hc, cfg_.rms_eps, stream_);
      k::gather_rows(b.head, b.hfin, b.sample_idx, S, H, stream_);
    } else {
      if (S == 0 && !adp_tp_head) return;
      if (S > 0) {
        k::gather_rows(b.last_streams, b.streams, b.sample_idx, S, hc * H, stream_);
        k::hc_head_norm(b.head, b.last_streams, w_.final_norm, S, H, hc, cfg_.rms_eps, stream_);
      }
    }
  }
  // LM head: vocab-parallel over the attention ranks; with attention DP over all ranks for every
  // rank's rows (adp_head), or replicated
  const int vtp = pc_.attn_tp();
  if (adp_tp_head) {
    adp_head(b.head, S, dp_samp_, head == 1 ? b.g_params : nullptr, nullptr, b.out_tokens, dp_ban_dev_,
             dp_ban_n_);
  } else if (S > 0 && head <= 1 && (vtp == 1 || ar_enabled_) && S <= k::kMaxKeyRows &&
             w_.lm_head.n % 4 == 0) {
    // greedy / plain temperature rows without logprobs: vocab-parallel argmax (sampling rows:
    // Gumbel-max with noise keyed by the row's seed and step), no logits all-gather; every rank
    // gets the tokens
    const int Vl = w_.lm_head.n;
    // (GLM_MTP_EMB_PF: with MTP, the sampled tokens' embedding rows, MTP pass 1's input rows, requested into L2)
    static const bool emb_pf = env_int("GLM_MTP_EMB_PF", 0) != 0;
    // (min_tokens bans: the logits are stored and masked; the fused head keeps none)
    if (ban_n_ > 0 || !head_keys(b.head, S, head == 1 ? b.sample_params : nullptr, b.sample_keys, b.out_tokens, 1,
                                 emb_pf && mtp_ ? w_.embed : nullptr)) {
      gemm_->mm_bf16(b.head, H, w_.lm_head.w, H, b.logits_local, Vl, true, S, Vl, H, stream_);
      k::ban_logits(b.logits_local, Vl, pc_.attn_rank() * Vl, Vl, ban_dev_, ban_n_, stream_);
      k::argmax_keys(b.sample_keys, b.logits_local, S, Vl, pc_.attn_rank() * Vl, stream_,
                     head == 1 ? b.sample_params : nullptr);
      if (vtp > 1)
        k::custom_max_u64(b.sample_keys, S, ar_peers_, ar_epochs_ + ar_max_blocks_ + 4, pc_.rank,
                          pc_.tp, stream_, b.out_tokens);
      else
        k::keys_to_tokens(b.out_tokens, b.sample_keys, S, stream_);
    }
  } else if (S > 0) {
    const int Vl = w_.lm_head.n;
    gemm_->mm_bf16(b.head, H, w_.lm_head.w, H, b.logits_local, Vl, true, S, Vl, H, stream_);
    k::ban_logits(b.logits_local, Vl, pc_.attn_rank() * Vl, Vl, ban_dev_, ban_n_, stream_);
    if (vtp > 1)  // (with vtp == 1, logits_all aliases logits_local)
      NCCL_CHECK(ncclAllGather(b.logits_local, b.logits_all, (size_t)S * Vl, ncclFloat32, comm_,
                               stream_));
    // with MTP every rank samples (deterministically identical): the MTP layer's inputs
    if (out_rank() || mtp_)
      k::sample(b.out_tokens, b.out_lp, b.out_lp_ids, b.logits_all, vtp, Vl, S,
                b.sample_params, stream_, /*want_logprobs=*/out_rank());
  }
  if (mtp_) mtp_forward(T_step, S, Bs, need_sel);
}

// min_tokens: make the bans buffer hold at least `ints` ints. A larger one replaces it (a step whose masked requests
// have more ids than kBanIdsPerRow per sampled row; up to kMaxMinTokensBanIds each): cudaFree waits for the device,
// and no step in flight reads it (steps with bans are eager, not overlapped; the previous step's forward ended with a
// stream sync).
void ModelRunner::grow_bans(int*& dev, size_t& cap, size_t ints) {
  if (ints <= cap) return;
  const size_t new_cap = std::max(ints, 2 * cap);
  if (dev) {
    int* old_dev = dev;
    dev = nullptr;
    cap = 0;
    CUDA_CHECK(cudaFree(old_dev));
  }
  cap = 0;
  CUDA_CHECK(cudaMalloc(&dev, new_cap * sizeof(int)));
  cap = new_cap;
}

// The vocab-parallel head of few rows as one kernel (k::head_keys: the weight slice streamed with TMA bulk copies,
// the argmax keys taken in its epilogue, the cross-rank max in its last CTA) instead of cuBLAS (split-K + its reduce
// kernel), argmax_keys and custom_max_u64 -- for rows <= GLM_HEAD_KEYS_MAX (default 8; 0: off). Callers check that
// the cross-rank max may use the custom all-reduce's key slots (attention TP 1, or ar_enabled_). Returns whether it ran.
bool ModelRunner::head_keys_ok(int S) const {
  static const int max_rows = env_int("GLM_HEAD_KEYS_MAX", 8);
  const int H = cfg_.hidden, Vl = w_.lm_head.n, vtp = pc_.attn_tp();
  return S >= 1 && S <= max_rows && k::head_keys_fits(S, Vl, H) && Vl % 4 == 0 && vtp <= k::kMaxTp;
}

bool ModelRunner::head_keys(const bf16* rows, int S, const k::SampleParams* params, unsigned long long* keys,
                            int* tokens, int tokens_ld, const bf16* pf_rows, unsigned* ready) {
  static const bool late = env_int("GLM_HEAD_KEYS_LATE", 1) != 0;
  const int H = cfg_.hidden, Vl = w_.lm_head.n, vtp = pc_.attn_tp();
  if (!head_keys_ok(S)) return false;
  Buffers& b = *b_;
  k::HeadKeysArgs a;
  a.A = rows;
  a.lda = H;
  a.W = w_.lm_head.w;
  a.ldw = H;
  a.M = S;
  a.N = Vl;
  a.K = H;
  a.vocab_offset = pc_.attn_rank() * Vl;
  a.params = params;
  a.keys = keys;
  a.tokens = tokens;
  a.tokens_ld = tokens_ld;
  a.part = static_cast<unsigned long long*>(b.head_scratch);
  a.count = reinterpret_cast<unsigned int*>(static_cast<uint8_t*>(b.head_scratch) +
                                            (size_t)k::kHeadKeysMaxCtas * k::kHeadKeysMaxRows * 8);
  if (vtp > 1) {
    a.peers = ar_peers_;
    a.state = ar_epochs_ + ar_max_blocks_ + 4;
    a.rank = pc_.rank;
    a.tp = pc_.tp;
  }
  a.late_trigger = late;
  a.pf_rows = pf_rows;
  a.ready = ready;
  a.ready_target = ready ? (unsigned)S : 0u;
  k::head_keys(a, sm_count_, stream_);
  return true;
}

// Attention DP keeps the whole LM head on every rank; its sampled rows are few (decode: the
// graph batch x (1 + drafts) per rank), so reading the 1.27 GB head for them on every rank (main
// head + every MTP pass) is mostly weight traffic. The head runs vocabulary-parallel instead, as
// with tensor parallelism: every rank's rows are gathered (each rank writes its rows into a zeroed
// [S_tot, hidden] buffer and the one-shot all-reduce sums them: exact), each rank scores its
// quarter of the vocabulary for all rows (argmax / Gumbel-max keys with the rows' sample
// parameters, noise keyed by the global token index), the keys are max-reduced across ranks and
// every rank keeps its own rows'. GLM_ADP_HEAD_TP=0: the replicated head.
bool ModelRunner::adp_head_tp(int S_tot, int head) const {
  static const bool on = [] {
    const char* e = getenv("GLM_ADP_HEAD_TP");
    return !(e && e[0] == '0');
  }();
  const int V = w_.lm_head.n;
  return on && pc_.adp && ar_enabled_ && head <= 1 && S_tot > 0 && S_tot <= k::kMaxKeyRows &&
         V % rc_.dp == 0 && (V / rc_.dp) % 4 == 0 &&
         (size_t)S_tot * cfg_.hidden <= (size_t)ar_max_elems_;
}

void ModelRunner::adp_head(const bf16* rows, int S, const k::DpCounts& cnt,
                           const k::SampleParams* params, unsigned long long* keys_out,
                           int* tokens_out, const int* bans, int nbans) {
  Buffers& b = *b_;
  const int H = cfg_.hidden, S_tot = cnt.total(), off = cnt.offset(pc_.rank);
  const int Vq = w_.lm_head.n / rc_.dp;
  CUDA_CHECK(cudaMemsetAsync(b.g_head, 0, (size_t)S_tot * H * sizeof(bf16), stream_));
  if (S > 0)
    CUDA_CHECK(cudaMemcpyAsync(b.g_head + (size_t)off * H, rows, (size_t)S * H * sizeof(bf16),
                               cudaMemcpyDeviceToDevice, stream_));
  allreduce(b.g_head, (size_t)S_tot * H);
  gemm_->mm_bf16(b.g_head, H, w_.lm_head.w + (size_t)pc_.rank * Vq * H, H, b.logits_local, Vq,
                 true, S_tot, Vq, H, stream_);
  k::ban_logits(b.logits_local, Vq, pc_.rank * Vq, Vq, bans, nbans, stream_);
  k::argmax_keys(b.g_keys, b.logits_local, S_tot, Vq, pc_.rank * Vq, stream_, params);
  k::custom_max_u64(b.g_keys, S_tot, ar_peers_, ar_epochs_ + ar_max_blocks_ + 4, pc_.rank,
                    pc_.tp, stream_);
  if (S > 0) {
    if (keys_out)
      CUDA_CHECK(cudaMemcpyAsync(keys_out, b.g_keys + off, (size_t)S * sizeof(unsigned long long),
                                 cudaMemcpyDeviceToDevice, stream_));
    if (tokens_out) k::keys_to_tokens(tokens_out, b.g_keys + off, S, stream_);
  }
}

bool ModelRunner::mtp_eh_cp(int T) const {
  static const int eh_tma = env_int("GLM_MTP_EH_TMA", 8);
  static const bool eh_cp_env = env_int("GLM_MTP_EH_CP", 1) != 0;
  const int H = cfg_.hidden;
  return eh_cp_env && !pc_.adp && pc_.tp == 4 && ar_enabled_ && k::mtp_lamport_norm_ok(T, H, pc_.tp, ar_max_elems_) &&
         T <= eh_tma && k::gemv_tma_fits(T, H / 4, 2 * H);
}

bool ModelRunner::mtp_pass(const MtpPass& p, bool need_sel, const k::DpCounts& dpc) {
  Buffers& b = *b_;
  const MtpW& M = w_.mtp;
  const int H = cfg_.hidden, T = p.T;
  const float eps = cfg_.rms_eps;
  // (attention DP: a rank without tokens still takes part in the MoE exchange)
  bool picked = false;  // (pass 1: the attention's consumer did mtp_pick's copies)
  bool booked = false;  // (and mtp_accept's bookkeeping)
  CHECK(!p.ehf || (T > 0 && mtp_eh_cp(T)), "MTP: built input rows without the column-parallel input projection");
  if (T > 0) {
    if (!p.eh_ready && !p.ehf)
      k::mtp_eh_norm(b.eh_in, w_.embed, p.ids, p.src, b.out_tokens, p.positions, p.hidden, M.enorm,
                     M.hnorm, T, H, eps, stream_);
    // the input projection streams its 64 MiB (replicated) with TMA bulk copies at <= GLM_MTP_EH_TMA rows (default 8;
    // 0: off): 11.7-12.0 us at 1-4 rows, 14.3 at 8, where the streamed GEMV takes 15.3-15.9
    static const int eh_tma = env_int("GLM_MTP_EH_TMA", 8);
    // Tensor parallel (TP 4, one-shot Lamport sizes): the input projection column-parallel (GLM_MTP_EH_CP, default
    // 1): rank q computes output columns [q H / 4, (q + 1) H / 4) (16 MiB of the replicated 64 MiB weight; gemv_tma's
    // sums per column do not depend on the rows a CTA owns: the same bits) and pushes them into every rank's Lamport
    // buffer (GemvArPush); k::mtp_lamport_norm polls the gathered rows and runs the input norm (the residual's other
    // columns stored by it). GLM_MTP_LN_LATE (bit 0 this exchange, bit 1 the attention's, bit 2 the MoE's; default 8,
    // below): the next kernel launches after the rows instead of at the consumer's start (after the MoE: the head,
    // whose weight stream beside the exchange slows it).
    static const int ln_late = env_int("GLM_MTP_LN_LATE", 8);
    const bool lam = !pc_.adp && pc_.tp == 4 && ar_enabled_ &&
                     k::mtp_lamport_norm_ok(T, H, pc_.tp, ar_max_elems_);
    const int Hc = H / 4;
    const bool q_attn = M.mla.fmt == WFmt::kFp8, q_moe = M.moe.fmt == WFmt::kFp8;
    if (mtp_eh_cp(T)) {  // (= eh_cp_env && lam && T <= eh_tma && gemv_tma_fits(T, Hc, 2 H))
      k::GemvPreArgs a;
      a.A = p.ehf ? nullptr : b.eh_in;
      a.lda = 2 * H;
      a.W = M.eh_proj.w + (size_t)pc_.rank * Hc * 2 * H;
      a.ldw = 2 * H;
      a.D = b.mtp_h + (size_t)pc_.rank * Hc;
      a.ldd = H;
      a.M = T;
      a.N = Hc;
      a.K = 2 * H;
      a.late_trigger = true;  // (the consumer polls before its wait)
      for (int q = 0; q < 4; ++q) a.push.buf[q] = ar_peers_.buf[q] + (size_t)pc_.rank * Hc;
      a.push.state = ar_epochs_ + ar_max_blocks_;
      a.push.rank = pc_.rank;
      a.push.max_elems = ar_max_elems_;
      // (GLM_MTP_EH_NS, default 6: the ring's stages at most: 6 of a CTA's 8 k-chunks loaded before the wait at 1 row,
      // 5 at 2-3 rows; nsys B1 passes 2-3: the projection 5.5-5.7 -> 4.5-4.8 us after its predecessor)
      static const int eh_ns = env_int("GLM_MTP_EH_NS", 6);
      // (GLM_MTP_EH_RT8, default 4: from that many rows on (pass 1), tiles of 8 weight rows: 128 CTAs with 4-8 half-size
      // stages loaded before the wait instead of 64 with 2-4 (the activations' rows fill the shared memory); 0: off)
      static const int rt8 = env_int("GLM_MTP_EH_RT8", 4);
      // (GLM_MTP_EH_R8B, default 4: the chained passes' built rows in 8-row tiles up to that many rows (at most 4):
      // 128 CTAs with all 8 k-chunks loaded before the wait instead of 64 with 6 of 8; 0: off)
      static const int r8b = std::min(4, env_int("GLM_MTP_EH_R8B", 4));
      const bool built = p.ehf && p.ehf->mode == 1;
      const int rt = (rt8 > 0 && T >= rt8 && !built) || (built && T <= r8b) ? 8 : 16;
      k::gemv_tma(a, sm_count_, stream_, eh_ns, p.ehf, rt);
      // (GLM_MTP_GN, default 0: a chained pass with built rows and the shared selection, BF16 attention: the exchange +
      // input norm inside the attention's qkv_a GEMV (layer_mla, k::mtp_gn_qkv; it launches the gathering form
      // itself if the pass cannot take it). Off: the side stream's indexer key work, forked after the fold, then
      // overlaps the attention (same-node nsys B1: qba ends 0.7 us sooner, the attention 1.5 us later, each chained
      // pass's head +2.3..+3.5 us); 1: on)
      static const bool gn_env = env_int("GLM_MTP_GN", 0) != 0;
      if (gn_env && p.ehf != nullptr && p.share && !q_attn &&
          k::mtp_gn_ok(T, H, pc_.tp, ar_max_elems_, cfg_.q_lora + cfg_.kv_lora, H)) {
        gn_args_ = k::MtpGnArgs{};
        gn_args_.peers = ar_peers_;
        gn_args_.state = ar_epochs_ + ar_max_blocks_;
        gn_args_.rank = pc_.rank;
        gn_args_.max_elems = ar_max_elems_;
        gn_args_.resid = b.mtp_h;
        gn_args_.w = M.in_norm;
        gn_args_.out = b.x;
        gn_args_.eps = eps;
        gn_late_ = (ln_late & 1) != 0;
        gn_pend_ = true;
      } else {
        k::mtp_lamport_norm(T, H, true, ar_peers_, ar_epochs_, pc_.rank, pc_.tp, ar_max_elems_, ar_max_blocks_,
                            b.mtp_h, true, M.in_norm, b.x, q_attn ? b.xq : nullptr, q_attn ? b.xs : nullptr, eps,
                            (ln_late & 1) != 0, stream_);
      }
    } else if (T <= eh_tma && k::gemv_tma_fits(T, H, 2 * H)) {
      k::GemvPreArgs a;
      a.A = b.eh_in;
      a.lda = 2 * H;
      a.W = M.eh_proj.w;
      a.ldw = 2 * H;
      a.D = b.mtp_h;
      a.ldd = H;
      a.M = T;
      a.N = H;
      a.K = 2 * H;
      a.late_trigger = env_int("GLM_GEMV_TMA_LATE", 1) != 0;
      k::gemv_tma(a, sm_count_, stream_);
      k::add_rmsnorm(b.mtp_h, nullptr, nullptr, M.in_norm, b.x, q_attn ? b.xq : nullptr,
                     q_attn ? b.xs : nullptr, T, H, eps, false, stream_);
    } else {
      bf16_dense(b.eh_in, 2 * H, M.eh_proj.w, 2 * H, b.mtp_h, H, false, T, H, 2 * H);
      k::add_rmsnorm(b.mtp_h, nullptr, nullptr, M.in_norm, b.x, q_attn ? b.xq : nullptr,
                     q_attn ? b.xs : nullptr, T, H, eps, false, stream_);
    }
    // attention sub-block (plain residual; MLA cache index after the decoder's MLA layers). Tensor parallel (as
    // above; GLM_MTP_OPROJ_PUSH, default 1): the o_proj GEMV pushes its partial sums into every rank's Lamport buffer
    // itself (as before the decoder's fused boundaries) and k::mtp_lamport_norm sums them in rank order with the
    // residual add + post-attention norm (bitwise the all-reduce + add_rmsnorm kernels it replaces); GLM_MTP_OPROJ_TMA
    // (default 1): the pushed o_proj on gemv_tma up to GLM_OPROJ_TMA_MAX_T rows as the decoder's (0: gemv_stream)
    static const bool op_push_env = env_int("GLM_MTP_OPROJ_PUSH", 1) != 0;
    static const bool op_tma = env_int("GLM_MTP_OPROJ_TMA", 1) != 0;
    const bool op_push = op_push_env && lam;
    ar_push_req_ = op_push;
    ar_push_T_ = T;
    push_no_tma_ = !op_tma;
    // (GLM_MTP_OPROJ_PACE, default -1 = the decoder's depth: the MTP layer's pushed o_proj PACE depth, 0 the whole ring
    // before the wait)
    static const int mtp_pace_env = env_int("GLM_MTP_OPROJ_PACE", -1);
    mtp_pace_ = mtp_pace_env;
    // (GLM_MTP_ATT_PRE, default 1: a chained pass with built input rows -- its input projection is gemv_tma with the
    // late trigger, so no later kernel of the pass launches before every earlier pass has completed -- runs the shared
    // selection's attention on the PRE instance: its row table and gathers before its PDL wait, the own row after it;
    // bitwise. 0: off)
    static const bool att_pre_env = env_int("GLM_MTP_ATT_PRE", 1) != 0;
    att_pre_ = att_pre_env && p.ehf != nullptr && p.share;
    // (GLM_MTP_META_PRE, default 1: the same passes' positions / slots -- the first pass's consumer's outputs, final by
    // the same argument -- read before the PDL waits like the step's uploaded ones: the norms' cache row, the cache
    // update's metadata and ring rows; bitwise. 0: off)
    static const bool meta_pre_env = env_int("GLM_MTP_META_PRE", 1) != 0;
    mtp_meta_pre_ = meta_pre_env && p.ehf != nullptr;
    layer_mla(-1, cfg_.num_mla_layers(), M.mla, T, need_sel, p.token_slot, p.positions,
              p.share);
    att_pre_ = false;
    mtp_meta_pre_ = false;
    mtp_pace_ = -1;
    ar_push_req_ = false;
    push_no_tma_ = false;
    if (op_push && ar_pushed_) {
      ar_pushed_ = false;
      // (pass 1, GLM_MTP_LN_PICK default 1: the consumer also copies each sequence's last accepted row, mtp_pick's job)
      static const bool ln_pick = env_int("GLM_MTP_LN_PICK", 1) != 0;
      k::MtpPickArgs pk;
      if (ln_pick && p.pick > 0) {
        pk.xp = b.mtp_xp;
        pk.hp = b.mtp_hp;
        pk.xqp = q_moe ? b.mtp_xqp : nullptr;
        pk.xsp = q_moe ? b.mtp_xsp : nullptr;
        pk.force_accept = force_accept();
        pk.row0 = b.spec_row0;
        pk.nrows = b.spec_nrows;
        pk.sampled = b.out_tokens;
        pk.ids = b.ids;
        pk.sample_idx = b.sample_idx;
        pk.positions = b.positions;
        pk.token_slot = b.token_slot;
        pk.B = p.pick;
        picked = true;
        if (p.book) {
          pk.accepted = b.accepted;
          pk.next_pos = b.next_pos;
          pk.npos = mtp_n_ - 1;
          pk.next_slot = b.next_slot;
          if (p.book_sel) {
            pk.sel_src = b.sel;
            pk.sel_dst = b.mtp_sel;
            pk.vis_dst = b.mtp_vis;
            pk.sel_n = k::kSelPools;
            pk.kpool = k::kKpool;
          }
          booked = true;
        }
      }
      // (GLM_MTP_SR, default 1: a chained pass's summing form folded into the MoE router -- layer_moe launches
      // k::mtp_sr_router in place of the tensor-core router, or this norm when another router runs; bitwise)
      static const bool sr_env = env_int("GLM_MTP_SR", 1) != 0;
      if (sr_env && p.pick < 0 && !picked && p.ehf != nullptr && p.share && !q_moe &&
          k::mtp_sr_ok(T, H, pc_.tp, ar_max_elems_, cfg_.n_experts)) {
        sr_args_ = k::MtpGnArgs{};
        sr_args_.peers = ar_peers_;
        sr_args_.state = ar_epochs_ + ar_max_blocks_;
        sr_args_.rank = pc_.rank;
        sr_args_.max_elems = ar_max_elems_;
        sr_args_.resid = b.mtp_h;
        sr_args_.w = M.post_norm;
        sr_args_.out = b.x;
        sr_args_.eps = eps;
        sr_late_ = (ln_late & 2) != 0;
        sr_pend_ = true;
      } else {
        k::mtp_lamport_norm(T, H, false, ar_peers_, ar_epochs_, pc_.rank, pc_.tp, ar_max_elems_, ar_max_blocks_,
                            b.mtp_h, true, M.post_norm, b.x, q_moe ? b.xq : nullptr, q_moe ? b.xs : nullptr, eps,
                            (ln_late & 2) != 0, stream_, picked ? &pk : nullptr);
      }
    } else {
      CHECK(!ar_pushed_, "MTP: pushed o_proj without its consumer");
      if (!pc_.adp) allreduce(b.out, (size_t)T * H);
      k::add_rmsnorm(b.mtp_h, b.out, nullptr, M.post_norm, b.x, q_moe ? b.xq : nullptr,
                     q_moe ? b.xs : nullptr, T, H, eps, true, stream_);
    }
  }
  // pick >= 0 (pass 1): the MoE, the head norm and the draft head at each sequence's last accepted
  // row only (mtp_pick copies those rows; the other rows' MoE outputs feed nothing). b.x / b.xq /
  // b.xs point at the picked rows while the MoE runs. Attention DP: every rank's drafting sequences
  // (pick_cnt) are the MoE exchange's and the head's rows (a rank without any still takes part).
  const bool pick = p.pick >= 0;
  // Tensor parallel (TP 4, one-shot Lamport sizes; GLM_MTP_MOE_LN, default 1): the MoE combine's all-reduce and the
  // head norm of the same rows as one kernel (k::mtp_lamport_combine_norm: the combine chunks pushed by all its CTAs,
  // each row polled, summed in rank order and normalized: bitwise the two kernels); GLM_MTP_LN_LATE bit 2 or 3
  // (default 8): the head launches after the rows
  static const bool moe_ln_env = env_int("GLM_MTP_MOE_LN", 1) != 0;
  static const int ln_late2 = env_int("GLM_MTP_LN_LATE", 8);
  const int moe_rows = pick ? p.pick : T;
  const bool moe_ln = moe_ln_env && !pc_.adp && pc_.tp == 4 && ar_enabled_ && moe_rows > 0 &&
                      (pick || p.rows == nullptr) && (pick ? p.pick : p.S) == moe_rows &&
                      cfg_.top_k + 1 <= k::kArMaxK1 && k::mtp_lamport_norm_ok(moe_rows, H, pc_.tp, ar_max_elems_);
  bool moe_normed = false;
  // (GLM_MTP_HEAD_RDY, default 1: the head after the combine norm polls the norm's rows-ready count instead of its PDL
  // wait -- the rows ~1-2 us sooner than the norm grid's completion and the wait's release; bitwise)
  static const bool head_rdy_env = env_int("GLM_MTP_HEAD_RDY", 1) != 0;
  const bool head_rdy = head_rdy_env && moe_ln && (pc_.attn_tp() == 1 || ar_enabled_) && head_keys_ok(moe_rows);
  auto moe_out = [&](int rows) {
    if (moe_ln) {
      k::MoeCombineArgs cm;
      cm.y = b.y;
      cm.w = b.topk_w;
      cm.pair_pos = b.pair_pos;
      cm.K1 = cfg_.top_k + 1;
      cm.hidden = H;
      // (GLM_MTP_LN_LATE bit 3, default: the head launches once the rows have arrived, before the head norm's
      // arithmetic -- its CTAs land as the norm ends, ~1 us sooner than after the rows; bit 2 alone: after the rows)
      k::mtp_lamport_combine_norm(rows, H, cm, ar_peers_, ar_epochs_, pc_.rank, pc_.tp, ar_max_elems_,
                                  ar_max_blocks_, pick ? b.mtp_hp : b.mtp_h, M.head_norm, p.g, eps,
                                  (ln_late2 & 8) ? 2 : (ln_late2 & 4) ? 1 : 0, stream_,
                                  head_rdy ? b.head_rdy : nullptr);
      moe_normed = true;
    } else {
      moe_combine_allreduce(rows);
    }
  };
  if (pick) {
    const bool q_moe = M.moe.fmt == WFmt::kFp8;
    if (p.pick > 0 && !picked)
      k::mtp_pick(b.mtp_xp, b.mtp_hp, q_moe ? b.mtp_xqp : nullptr, q_moe ? b.mtp_xsp : nullptr,
                  pc_.adp ? b.mtp_slotp : nullptr, b.x, b.mtp_h, b.xq, b.xs, force_accept(),
                  b.spec_row0, b.spec_nrows, b.out_tokens, b.ids, b.sample_idx, b.positions,
                  b.token_slot, p.pick, H, stream_);
    auto swap_in = [&] {
      std::swap(b.x, b.mtp_xp);
      if (q_moe) {
        std::swap(b.xq, b.mtp_xqp);
        std::swap(b.xs, b.mtp_xsp);
      }
    };
    if (pc_.adp) {
      swap_in();
      moe_dp(M.moe, p.pick, *p.pick_cnt, b.mtp_slotp);
      swap_in();  // (back)
    } else if (p.pick > 0) {
      swap_in();
      layer_moe(M.moe, p.pick);
      moe_out(p.pick);
      swap_in();
    }
  } else if (pc_.adp) {
    moe_dp(M.moe, T, dpc, p.token_slot);
  } else {
    layer_moe(M.moe, T);
    moe_out(T);
  }
  CHECK(!sr_pend_, "MTP: the summing norm left pending (SR) without the MoE");
  // drafts: greedy over the shared head at the draft rows (attention DP: every rank takes part in
  // the vocabulary-parallel head when any rank drafts)
  const int S = pick ? p.pick : p.S;
  const k::DpCounts* hc = pc_.adp ? (pick ? p.pick_cnt : p.head_cnt) : nullptr;
  const int S_all = hc ? hc->total() : S;
  if (S_all == 0) return booked;
  if (S > 0 && !moe_normed)
    k::add_rmsnorm(pick ? b.mtp_hp : b.mtp_h, b.out, pick ? nullptr : p.rows, M.head_norm, p.g,
                   nullptr, nullptr, S, H, eps, false, stream_);
  if (hc && adp_head_tp(S_all, 0)) {
    adp_head(p.g, S, *hc, nullptr, p.keys, nullptr);
    return booked;
  }
  if (S == 0) return booked;
  if ((pc_.attn_tp() == 1 || ar_enabled_) &&
      head_keys(p.g, S, nullptr, p.keys, p.tok_out, p.tok_ld, p.pf_next ? w_.embed : nullptr,
                moe_normed && head_rdy ? b.head_rdy : nullptr))
    return booked;
  CHECK(!(moe_normed && head_rdy), "MTP: the combine norm signalled rows-ready for a head that did not run");
  CHECK(!p.tok_out, "MTP: the drafts' tokens need the fused head");
  const int Vl = w_.lm_head.n;
  gemm_->mm_bf16(p.g, H, w_.lm_head.w, H, b.logits_local, Vl, true, S, Vl, H, stream_);
  k::argmax_keys(p.keys, b.logits_local, S, Vl, pc_.attn_rank() * Vl, stream_);
  if (pc_.attn_tp() > 1) {
    if (ar_enabled_ && S <= k::kMaxKeyRows)
      k::custom_max_u64(p.keys, S, ar_peers_, ar_epochs_ + ar_max_blocks_ + 4, pc_.rank, pc_.tp,
                        stream_);
    else
      NCCL_CHECK(ncclAllReduce(p.keys, p.keys, S, ncclUint64, ncclMax, comm_, stream_));
  }
  return booked;
}

void ModelRunner::mtp_forward(int T, int S, int Bs, bool need_sel) {
  Buffers& b = *b_;
  const int H = cfg_.hidden;
  // pass 1 over the step's tokens: position p pairs the target hidden state at p with the token
  // at p + 1 (known context or sampled now); drafts at every sampled row
  MtpPass p1;
  p1.T = T;
  p1.ids = b.mtp_ids;
  p1.src = b.mtp_src;
  p1.positions = b.positions;
  p1.token_slot = b.token_slot;
  p1.hidden = b.hfin;
  p1.S = S;
  p1.rows = b.sample_idx;
  p1.g = b.head;
  p1.keys = b.draft_keys;
  p1.head_cnt = &dp_samp_;
  // (GLM_MTP_PICK=0: pass 1's MoE and draft head over every row of the step)
  static const bool pick_env = env_int("GLM_MTP_PICK", 1) != 0;
  p1.pick = pick_env ? Bs : -1;
  p1.pick_cnt = &dp_spec_;
  // index share (the checkpoint's index_share_for_mtp_iteration, as TRT-LLM's draft loop): the
  // chained passes reuse the MTP layer's selection of each sequence's last accepted token in pass
  // 1 and attend every row since; GLM_MTP_IDX_SHARE=0: they run the indexer
  const bool share = mtp_idx_share() && need_sel && !pc_.adp && mtp_n_ > 1;
  // the next pass's input rows (mtp_eh_norm) written by mtp_accept / mtp_next themselves
  // (GLM_MTP_EH_FUSE=0: by the pass's own mtp_eh_norm, from next_hidden)
  static const bool eh_fuse = env_int("GLM_MTP_EH_FUSE", 1) != 0 && H % 512 == 0 && H / 16 <= 1024;
  // No kernels between the passes (GLM_MTP_HOP; tensor parallel 4, the fused heads, the column-parallel
  // input projection): pass 1's attention consumer also does mtp_accept's bookkeeping (accepted drafts, the chained
  // passes' positions and slots, the shared selection: its clearing CTAs, one sequence each), every head writes its
  // drafts' tokens itself (head_keys), and each chained pass's input projection builds its input rows from the
  // previous pass's keys and head-norm rows (gemv_tma's built rows: mtp_next's rows, bitwise) -- mtp_accept and both
  // mtp_next go. (Pass 1 keeps mtp_eh_norm: its rows built by every eh_proj CTA measured no gain at 4 rows and +2.9 us
  // at 8.)
  // (GLM_MTP_HOP: at most that many draft sequences, default 8; 0: off)
  static const int hop_max = env_int("GLM_MTP_HOP", 8);
  const bool hop = Bs <= hop_max && eh_fuse && H == 4096 && !pc_.adp && pc_.tp == 4 && ar_enabled_ && pick_env &&
                   Bs >= 1 && head_keys_ok(Bs) && (mtp_n_ == 1 || mtp_eh_cp(Bs));
  // (GLM_MTP_EMB_PF, default 0: each head followed by a chained pass requests the drafts' embedding rows into L2)
  static const bool emb_pf = env_int("GLM_MTP_EMB_PF", 0) != 0;
  if (hop) {
    p1.book = true;
    p1.book_sel = share;
    p1.tok_out = b.drafts;
    p1.tok_ld = mtp_n_;
    p1.pf_next = emb_pf && mtp_n_ > 1;
  }
  const bool booked = mtp_pass(p1, need_sel, dp_tok_);
  // (attention DP: the chained passes run while any rank has draft sequences)
  if ((pc_.adp ? dp_spec_.total() : Bs) == 0) return;
  if (hop && booked) {
    k::GemvEhArgs en;
    en.mode = 1;
    en.embed = w_.embed;
    en.enorm = w_.mtp.enorm;
    en.hnorm = w_.mtp.hnorm;
    en.eps = cfg_.rms_eps;
    for (int j = 2; j <= mtp_n_; ++j) {
      // (the previous pass's keys and head-norm rows: pass 1's per sequence, compact)
      en.keys = j == 2 ? b.draft_keys : b.draft_keys2;
      en.hid = j == 2 ? b.head : b.mtp_g;
      MtpPass pj;
      pj.T = Bs;
      pj.positions = b.next_pos + (size_t)(j - 2) * Bs;
      pj.token_slot = b.next_slot;
      pj.S = Bs;
      pj.g = b.mtp_g;
      pj.keys = b.draft_keys2;
      pj.head_cnt = &dp_spec_;
      pj.share = share;
      pj.ehf = &en;
      pj.tok_out = b.drafts + (j - 1);
      pj.tok_ld = mtp_n_;
      pj.pf_next = emb_pf && j < mtp_n_;
      mtp_pass(pj, need_sel, dp_spec_);
    }
    return;
  }
  k::MtpEhArgs eh;
  eh.out = b.eh_in;
  eh.embed = w_.embed;
  eh.enorm = w_.mtp.enorm;
  eh.hnorm = w_.mtp.hnorm;
  eh.eps = cfg_.rms_eps;
  const bool fuse2 = eh_fuse && mtp_n_ > 1;
  // accepted drafts and the first new draft of every sampled sequence
  if (Bs > 0)
    k::mtp_accept(b.accepted, b.drafts, mtp_n_, b.next_ids, b.next_pos, b.next_slot,
                  mtp_n_ > 1 && !fuse2 ? b.next_hidden : nullptr, b.draft_keys, b.head,
                  b.spec_row0, b.spec_nrows, b.out_tokens, b.ids, b.sample_idx, b.positions,
                  b.token_slot, Bs, H, stream_, force_accept(), share ? b.sel : nullptr,
                  share ? b.mtp_sel : nullptr, share ? b.mtp_vis : nullptr, k::kSelPools,
                  k::kKpool, fuse2 ? &eh : nullptr, p1.pick >= 0);
  // chained passes: the MTP layer re-applied to its own hidden state and draft
  for (int j = 2; j <= mtp_n_; ++j) {
    MtpPass pj;
    pj.T = Bs;
    pj.ids = b.next_ids;
    pj.positions = b.next_pos;
    pj.token_slot = b.next_slot;
    pj.hidden = b.next_hidden;
    pj.S = Bs;
    pj.g = b.mtp_g;
    pj.keys = b.draft_keys2;
    pj.head_cnt = &dp_spec_;
    pj.share = share;
    pj.eh_ready = fuse2;  // (written by mtp_accept / the previous mtp_next)
    mtp_pass(pj, need_sel, dp_spec_);
    const bool fuse_next = eh_fuse && j < mtp_n_;
    if (Bs > 0)
      k::mtp_next(b.drafts, mtp_n_, j, b.next_ids, b.next_pos,
                  j < mtp_n_ && !fuse_next ? b.next_hidden : nullptr, b.draft_keys2, b.mtp_g, Bs,
                  H, stream_, fuse_next ? &eh : nullptr);
  }
}

namespace {
constexpr int kXferCap = 1 << 16;  // page copies per launch
}

void ModelRunner::alloc_host(int num_pages, int num_snaps) {
  CUDA_CHECK(cudaSetDevice(device_));
  if (num_pages > 0) {
    CUDA_CHECK(cudaHostAlloc((void**)&host_pages_, (size_t)num_pages * page_bytes(),
                             cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&host_pages_dev_, host_pages_, 0));
  }
  if (num_snaps > 0)
    CUDA_CHECK(cudaHostAlloc((void**)&host_snaps_, (size_t)num_snaps * snapshot_bytes(),
                             cudaHostAllocDefault));
  std::vector<bf16*> ptrs(mla_latent_.begin(), mla_latent_.end());
  ptrs.insert(ptrs.end(), mla_pool_.begin(), mla_pool_.end());
  cache_ptrs_ = dalloc<bf16*>(ptrs.size());
  CUDA_CHECK(cudaMemcpy(cache_ptrs_, ptrs.data(), ptrs.size() * sizeof(bf16*), cudaMemcpyHostToDevice));
  xfer_ = dalloc<int2>(2 * kXferCap);
  CUDA_CHECK(cudaMallocHost((void**)&h_xfer_, 2 * kXferCap * sizeof(int2)));
}

// Host tier copies of a step, GPU -> host first: a GPU page or snapshot slot evicted and reused
// in the same step is saved before anything overwrites it.
void ModelRunner::host_copies(const StepInput& in) {
  const int L = (int)mla_latent_.size();
  auto pages = [&](const std::vector<std::pair<int, int>>& v, int half, bool to_host) {
    for (size_t i0 = 0; i0 < v.size(); i0 += kXferCap) {
      if (i0 > 0) CUDA_CHECK(cudaStreamSynchronize(stream_));  // (staging reused)
      const int n = (int)std::min<size_t>(kXferCap, v.size() - i0);
      int2* h = h_xfer_ + (size_t)half * kXferCap;
      for (int i = 0; i < n; ++i) h[i] = make_int2(v[i0 + i].first, v[i0 + i].second);
      int2* d = xfer_ + (size_t)half * kXferCap;
      CUDA_CHECK(cudaMemcpyAsync(d, h, n * sizeof(int2), cudaMemcpyHostToDevice, stream_));
      k::kv_page_xfer(d, n, cache_ptrs_, L, host_pages_dev_, page_bytes(), to_host, stream_);
    }
  };
  auto snaps = [&](const std::vector<std::pair<int, int>>& v, bool to_host) {
    const size_t D = cfg_.kda_head_dim, st_n = (size_t)Hl_kda_ * D * D,
                 cv_n = (size_t)3 * Hl_kda_ * D * (cfg_.kda_conv - 1);
    const size_t st_b = st_n * sizeof(float), cv_b = cv_n * sizeof(bf16);
    for (const auto& [s, hs] : v) {
      uint8_t* h = host_snaps_ + (size_t)hs * snapshot_bytes();
      for (int l = 0; l < cfg_.num_kda_layers(); ++l, h += st_b + cv_b) {
        void* st = kda_state_[l] + (size_t)(snap_base_ + s) * st_n;
        void* cv = kda_conv_[l] + (size_t)(snap_base_ + s) * cv_n;
        CUDA_CHECK(cudaMemcpyAsync(to_host ? h : st, to_host ? st : h, st_b, cudaMemcpyDefault, stream_));
        CUDA_CHECK(cudaMemcpyAsync(to_host ? h + st_b : cv, to_host ? cv : h + st_b, cv_b,
                                   cudaMemcpyDefault, stream_));
      }
    }
  };
  CHECK((in.page_out.empty() && in.page_in.empty()) || host_pages_, "host tier pages not allocated");
  CHECK((in.snap_out.empty() && in.snap_in.empty()) || host_snaps_, "host tier snapshots not allocated");
  pages(in.page_out, 0, true);
  snaps(in.snap_out, true);
  pages(in.page_in, 1, false);
  snaps(in.snap_in, false);
}

void ModelRunner::print_moe_stats() {
  std::vector<unsigned long long> h(256 * k::kMoeStatCols);
  cudaStreamSynchronize(stream_);
  cudaMemcpy(h.data(), moe_stats_, h.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
  for (int t = 0; t < 256; ++t) {
    const unsigned long long* r = h.data() + (size_t)t * k::kMoeStatCols;
    if (!r[0]) continue;
    const double n = (double)r[0];
    fprintf(stderr, "MOE_STATS rank %d step %lld T %d calls %llu distinct %.2f local %.2f %.2f %.2f %.2f "
            "maxlocal %.2f\n", pc_.rank, n_fwd_, t, r[0], r[1] / n, r[2] / n, r[3] / n, r[4] / n,
            r[5] / n, r[10] / n);
  }
  fflush(stderr);
}

int ModelRunner::head_mode(const StepInput& in) const {
  // (GLM_VOCAB_SAMPLE=0: sampled rows take the full sampler)
  static const bool vocab_sample_on = [] {
    const char* e = getenv("GLM_VOCAB_SAMPLE");
    return !(e && e[0] == '0');
  }();
  return in.greedy_only ? 0 : (in.vocab_sample && vocab_sample_on ? 1 : 2);
}

bool ModelRunner::overlap_ok(const StepInput& in) const {
  if (!in.use_graph || !pub_on_ || !pk_on_ || pc_.adp || in.slots.size() > 256 || in.decode_tokens > 4) return false;
  for (const auto& p : in.sample_params)
    if (p.num_logprobs >= 0) return false;
  // without MTP only the vocab-parallel argmax gives every rank the tokens (the full sampler runs on rank 0)
  const int S = (int)in.sample_idx.size(), vtp = pc_.attn_tp();
  return mtp_ || (head_mode(in) <= 1 && (vtp == 1 || ar_enabled_) && S <= k::kMaxKeyRows &&
                  w_.lm_head.n % 4 == 0);
}

void ModelRunner::moe_trace_dump() {
  // (the stream's last step, complete: its trace of the <call>-th fused MoE launch)
  std::vector<unsigned long long> h((size_t)sm_count_ * k::kMoeFp4TraceSlots);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  CUDA_CHECK(cudaMemcpy(h.data(), moe_trace_, h.size() * sizeof(unsigned long long),
                        cudaMemcpyDeviceToHost));
  const char* o = getenv("GLM_MOE_TRACE_OUT");
  const std::string path = std::string(o ? o : "moe_trace") + "." +
                           std::to_string(n_trace_fwd_ / moe_trace_every_) + ".bin";
  if (FILE* f = fopen(path.c_str(), "wb")) {
    fwrite(h.data(), sizeof(unsigned long long), h.size(), f);
    fclose(f);
  }
}

void ModelRunner::rf_check_report() {  // (GLM_ROUTER_RF_CHECK: the RF routers checked so far, mismatched words)
  unsigned h[2] = {0, 0};
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  CUDA_CHECK(cudaMemcpy(h, rf_chk_ctr_, sizeof(h), cudaMemcpyDeviceToHost));
  fprintf(stderr, "RF_CHECK routers %u mismatched words %u\n", h[0], h[1]);
}

void ModelRunner::forward(const StepInput& in, StepOutput* out, bool launch_only) {
  CUDA_CHECK(cudaSetDevice(device_));
  CHECK(!ov_live_, "a step is in flight (overlapped decode steps)");
  if (moe_trace_ && pc_.rank == 0 && ++n_trace_fwd_ % moe_trace_every_ == 0) moe_trace_dump();
  if (rf_chk_ctr_ && pc_.rank == 0 && ++rf_chk_fwd_ % 64 == 0) rf_check_report();
  if (moe_stats_) {
    static const long long every = [] {
      const char* e = getenv("GLM_MOE_STATS_EVERY");
      return e ? atoll(e) : 20000LL;
    }();
    if (++n_fwd_ % every == 0) print_moe_stats();
  }
  Buffers& b = *b_;
  const int T = (int)in.token_ids.size();
  const int B = (int)in.slots.size();
  const int S = (int)in.sample_idx.size();
  CHECK(T <= rc_.max_num_tokens && B <= rc_.max_batch + 1, "step exceeds runner capacity");
  // MTP draft passes look up to 2N positions beyond the step's tokens
  const bool need_sel = (in.max_kv_len + 2 * mtp_n_) / k::kKpool > k::kSelPools;
  const int nd = in.num_decode, dt = in.decode_tokens;
  const int Bs = (int)in.spec_row0.size();
  const int head = head_mode(in);
  CHECK(nd <= B && nd * dt <= T, "bad decode split");
  CHECK(!launch_only || (in.use_graph && overlap_ok(in)), "launch-only steps are overlapped graph steps");
  CHECK(!mtp_ || ((int)in.mtp_ids.size() == T && (int)in.mtp_src.size() == T &&
                   (int)in.spec_nrows.size() == Bs && Bs <= rc_.max_batch + 1),
        "MTP inputs missing");
  static const int ht_every = env_int("GLM_HOST_TIMING", 0);
  HostTiming& H = ht_;
  const bool ht = ht_every > 0 && in.use_graph && !launch_only && graphs_.count(std::make_tuple(T, need_sel, head));
  double h0 = 0, h1 = 0, h2 = 0, h3 = 0;
  if (ht) {
    if (!H.ev[0][0])
      for (auto& row : H.ev)
        for (auto& e : row) CUDA_CHECK(cudaEventCreate(&e));
    h0 = now_sec();
    if (H.prev) H.turn += (h0 - H.h4_prev) * 1e6;
    CUDA_CHECK(cudaEventRecord(H.ev[H.par][0], stream_));
  } else {
    H.prev = false;
  }
  pk_items_.clear();
  pk_used_ = pk_start_ = 0;
  if (pc_.adp) {
    CHECK((int)in.dp_tokens.size() == rc_.dp && (int)in.dp_spec.size() == rc_.dp,
          "attention DP steps need every rank's token counts");
    dp_tok_.dp = dp_spec_.dp = dp_samp_.dp = rc_.dp;
    for (int r = 0; r < rc_.dp; ++r) {
      dp_tok_.n[r] = in.dp_tokens[r];
      dp_spec_.n[r] = in.dp_spec[r];
      dp_samp_.n[r] = (int)in.dp_samples.size() == rc_.dp ? in.dp_samples[r] : (r == pc_.rank ? S : 0);
    }
    CHECK(dp_samp_.n[pc_.rank] == S, "attention DP sampled-row counts disagree with the step");
    // (graph steps: every rank decode-only with the same rows, the same kernels on every rank)
    kshard_ = kpx_peers_.recv[pc_.rank] != nullptr && in.use_graph && dp_tok_.max() <= k::kKpxRows &&
              dp_peers_.row_bytes_max >= k::dp_row_bytes(k::dp_fmt_bf16(cfg_.hidden), 0);
    up_bytes(b.g_params, in.dp_sample_params.data(), in.dp_sample_params.size() * sizeof(k::SampleParams));
  }
  upload_metadata(in);
  // indexer score rows: as long as the step's longest context needs (more rows per launch for
  // long-context prefill chunks); CUDA graphs bake in max_pools
  b.score_stride = in.use_graph ? b.max_pools
                                : std::min(b.max_pools, (int)cdiv(in.max_kv_len + 2 * mtp_n_, k::kKpool) + 8);
  host_copies(in);  // (before the snapshot loads and the step's cache writes)
  if (b.n_restore > 0)  // prefix reuse: load the snapshots of the reused prefixes
    k::kda_state_copy(kda_state_[0], kda_state_ls_, kda_conv_[0], kda_conv_ls_,
                      cfg_.num_kda_layers(), b.kda_restore, b.n_restore, Hl_kda_,
                      cfg_.kda_head_dim, 3 * Hl_kda_ * cfg_.kda_head_dim, stream_);
  if (in.use_graph) {
    // graphs are only used for decode-only steps: (T, need_sel) determines B = nd = T / dt
    CHECK(nd == B && nd * dt == T && S == T && (!mtp_ || Bs == B),
          "graph steps must be decode-only");
    const auto key = std::make_tuple(T, need_sel, head);
    auto it = graphs_.find(key);
    if (it != graphs_.end()) {
      if (ht) {
        h1 = now_sec();
        CUDA_CHECK(cudaEventRecord(H.ev[H.par][1], stream_));
      }
      CUDA_CHECK(cudaGraphLaunch(it->second, stream_));
      if (ht) {
        h2 = now_sec();
        CUDA_CHECK(cudaEventRecord(H.ev[H.par][2], stream_));
      }
    } else {
      // run eagerly (this step's real work), then capture the same sequence for later steps;
      // the eager run picks the decode shapes' cuBLASLt algorithms (Gemm::set_tune)
      gemm_->set_tune(true);
      gemm2_->set_tune(true);
      forward_impl(T, B, S, need_sel, nd, dt, Bs, head);
      gemm_->set_tune(false);
      gemm2_->set_tune(false);
      // GLM_SERIAL_CAPTURE=1 captures one rank at a time (capture issues no GPU work); lets
      // profilers that trace graph nodes cope with the per-rank capture threads
      static std::mutex capture_mu;
      static const bool serial = getenv("GLM_SERIAL_CAPTURE") != nullptr;
      std::unique_lock<std::mutex> lk(capture_mu, std::defer_lock);
      if (serial) lk.lock();
      cudaGraph_t g;
      CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
      forward_impl(T, B, S, need_sel, nd, dt, Bs, head);
      CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
      cudaGraphExec_t exec;
      CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
      CUDA_CHECK(cudaGraphDestroy(g));
      graphs_[key] = exec;
    }
    if (launch_only) {  // (overlapped decode steps: forward_next publishes its outputs)
      ov_graph_ = graphs_.at(key);
      ov_S_ = S;
      ov_B_ = B;
      ov_Bs_ = Bs;
      ov_dt_ = dt;
      ov_live_ = true;
      ot_.prev = false;
      return;
    }
  } else {
    forward_impl(T, B, S, need_sel, nd, dt, Bs, head);
  }
  // (timed steps) before the stream sync: h3 / ev3; after it: accumulate and print
  auto ht_pre_sync = [&] {
    if (!ht) return;
    h3 = now_sec();
    CUDA_CHECK(cudaEventRecord(H.ev[H.par][3], stream_));
  };
  auto ht_post_sync = [&] {
    if (!ht) return;
    const double h4 = now_sec();
    auto el = [&](cudaEvent_t a, cudaEvent_t b2) {
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, a, b2));
      return (double)ms * 1e3;
    };
    cudaEvent_t* e = H.ev[H.par];
    H.up += (h1 - h0) * 1e6;
    H.launch += (h2 - h1) * 1e6;
    H.d2h += (h3 - h2) * 1e6;
    H.sync += (h4 - h3) * 1e6;
    H.g_up += el(e[0], e[1]);
    H.g_graph += el(e[1], e[2]);
    H.g_d2h += el(e[2], e[3]);
    if (H.prev) {
      H.g_gap += el(H.ev[H.par ^ 1][3], e[0]);
      ++H.ngap;
    }
    H.prev = true;
    H.h4_prev = now_sec();  // (after the elapsed-time queries: they are this timer's own cost)
    H.par ^= 1;
    if (++H.n == ht_every) {
      const double n = H.n, ng = std::max(1, H.ngap);
      fprintf(stderr,
              "HOST_TIMING rank %d T %d n %d (us/step): host upload %.1f launch %.1f d2h-issue %.1f "
              "sync-wait %.1f host-turnaround %.1f | gpu upload %.1f graph %.1f d2h %.1f idle-before-step %.1f\n",
              pc_.rank, T, H.n, H.up / n, H.launch / n, H.d2h / n, H.sync / n, H.turn / ng, H.g_up / n,
              H.g_graph / n, H.g_d2h / n, H.g_gap / ng);
      H.n = H.ngap = 0;
      H.up = H.launch = H.d2h = H.sync = H.g_up = H.g_graph = H.g_d2h = H.g_gap = H.turn = 0;
    }
  };
  if (out_rank() && out && S > 0) {
    bool want_lp = false;
    for (const auto& p : in.sample_params) want_lp |= p.num_logprobs >= 0;
    const int nd_out = mtp_ && Bs > 0 ? Bs * mtp_n_ : 0, na_out = mtp_ && Bs > 0 ? Bs : 0;
    const bool pub = pub_on_ && !want_lp;
    if (pub) {
      k::publish_outputs(b.out_tokens, S, b.drafts, nd_out, b.accepted, na_out, pub_dev_, stream_);
    } else {
      CUDA_CHECK(cudaMemcpyAsync(b.h_tokens, b.out_tokens, S * sizeof(int), cudaMemcpyDeviceToHost,
                                 stream_));
      if (mtp_ && Bs > 0) {
        CUDA_CHECK(cudaMemcpyAsync(b.h_drafts, b.drafts, (size_t)Bs * mtp_n_ * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(b.h_accepted, b.accepted, Bs * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream_));
      }
    }
    if (want_lp) {
      CUDA_CHECK(cudaMemcpyAsync(b.h_lp, b.out_lp, S * (1 + k::kMaxLogprobs) * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaMemcpyAsync(b.h_lp_ids, b.out_lp_ids, S * k::kMaxLogprobs * sizeof(int),
                                 cudaMemcpyDeviceToHost, stream_));
    }
    ht_pre_sync();
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    ht_post_sync();
    const int* h_tok = pub ? pub_host_ : b.h_tokens;
    const int* h_dr = pub ? pub_host_ + S : b.h_drafts;
    const int* h_acc = pub ? pub_host_ + S + nd_out : b.h_accepted;
    out->tokens.assign(h_tok, h_tok + S);
    out->drafts.clear();
    out->accepted.clear();
    if (mtp_ && Bs > 0) {
      out->drafts.assign(h_dr, h_dr + (size_t)Bs * mtp_n_);
      out->accepted.assign(h_acc, h_acc + Bs);
    }
    if (want_lp) {
      out->logprobs.assign(b.h_lp, b.h_lp + S * (1 + k::kMaxLogprobs));
      out->logprob_ids.assign(b.h_lp_ids, b.h_lp_ids + S * k::kMaxLogprobs);
    } else {
      out->logprobs.clear();
      out->logprob_ids.clear();
    }
    return;
  }
  ht_pre_sync();
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  ht_post_sync();
}

// Overlapped decode steps: one kernel publishes the in-flight step's outputs and (nx.nseq > 0) writes the next
// step's inputs from them (k::step_advance), then the same graph is launched again before this thread waits for
// the published outputs: the GPU runs the next step while the host processes this one's.
void ModelRunner::forward_next(const StepNext& nx, StepOutput* out) {
  CUDA_CHECK(cudaSetDevice(device_));
  CHECK(ov_live_, "overlapped decode steps: no step in flight");
  CHECK((int)nx.bt.size() <= k::kAdvMaxBt && nx.nseq <= ov_B_ && ov_dt_ * ov_B_ == ov_S_,
        "overlapped decode steps: bad next step");
  Buffers& b = *b_;
  static const int ht_every = env_int("GLM_HOST_TIMING", 0);
  OvTiming& O = ot_;
  const bool ht = ht_every > 0;
  double h0 = 0, h1 = 0;
  if (ht) {
    if (!O.ev[0][0])
      for (auto& row : O.ev)
        for (auto& e : row) CUDA_CHECK(cudaEventCreate(&e));
    h0 = now_sec();
    if (O.prev) O.turn += (h0 - O.h_prev) * 1e6;
    CUDA_CHECK(cudaEventRecord(O.ev[O.par][0], stream_));
  }
  // (diagnostics: overlapped decode steps are traced too; the dump waits for the step in flight)
  if (moe_trace_ && pc_.rank == 0 && ++n_trace_fwd_ % moe_trace_every_ == 0) moe_trace_dump();
  if (rf_chk_ctr_ && pc_.rank == 0 && ++rf_chk_fwd_ % 64 == 0) rf_check_report();
  if (!ov_ev_) CUDA_CHECK(cudaEventCreateWithFlags(&ov_ev_, cudaEventDisableTiming));
  const int S = ov_S_, Bs = ov_Bs_;
  k::StepAdvance a;
  a.tokens = b.out_tokens;
  a.drafts = b.drafts;
  a.accepted = b.accepted;
  a.S = S;
  a.nd = mtp_ ? Bs * mtp_n_ : 0;
  a.na = mtp_ ? Bs : 0;
  a.pub = out_rank() ? pub_dev_ : nullptr;  // (the other ranks only advance)
  a.nseq = nx.nseq;
  a.dt = ov_dt_;
  a.ndraft = mtp_n_;
  a.ids = b.ids;
  a.positions = b.positions;
  a.kda_replay = b.kda_replay;
  a.sp = b.sample_params;
  a.block_tables = b.block_tables;
  a.max_blocks = rc_.max_blocks_per_seq;
  a.nbt = (int)nx.bt.size();
  for (int i = 0; i < a.nbt; ++i) a.bt[i] = nx.bt[i];
  k::step_advance(a, stream_);
  if (ht) CUDA_CHECK(cudaEventRecord(O.ev[O.par][1], stream_));  // (before ov_ev_: complete when it is)
  CUDA_CHECK(cudaEventRecord(ov_ev_, stream_));
  if (nx.nseq > 0) {
    CUDA_CHECK(cudaGraphLaunch(ov_graph_, stream_));
    if (ht) CUDA_CHECK(cudaEventRecord(O.ev[O.par][2], stream_));
  } else {
    ov_live_ = false;
  }
  if (ht) h1 = now_sec();
  CUDA_CHECK(cudaEventSynchronize(ov_ev_));
  if (ht) {
    const double h2 = now_sec();
    auto el = [&](cudaEvent_t x, cudaEvent_t y) {
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, x, y));
      return (double)ms * 1e3;
    };
    O.launch += (h1 - h0) * 1e6;
    O.wait += (h2 - h1) * 1e6;
    cudaEvent_t* e = O.ev[O.par];
    O.g_adv += el(e[0], e[1]);
    if (O.prev) {  // the previous call's graph (complete before this step_advance ran) and the gap after it
      cudaEvent_t* p = O.ev[O.par ^ 1];
      O.g_graph += el(p[1], p[2]);
      O.g_gap += el(p[2], e[0]);
      O.g_period += el(p[0], e[0]);
      ++O.n;
    }
    O.prev = nx.nseq > 0;
    O.par ^= 1;
    O.h_prev = now_sec();
    if (O.n == ht_every) {
      const double n = O.n;
      fprintf(stderr,
              "HOST_TIMING_OV rank %d S %d n %d (us/step): host launch %.1f wait %.1f turnaround %.1f | gpu "
              "idle-before-advance %.1f advance %.1f graph %.1f period %.1f\n",
              pc_.rank, S, O.n, O.launch / n, O.wait / n, O.turn / n, O.g_gap / n, O.g_adv / n, O.g_graph / n,
              O.g_period / n);
      O.n = 0;
      O.launch = O.wait = O.turn = O.g_gap = O.g_adv = O.g_graph = O.g_period = 0;
    }
  }
  if (out_rank() && out) {
    const int nd_out = mtp_ ? Bs * mtp_n_ : 0;
    out->tokens.assign(pub_host_, pub_host_ + S);
    out->drafts.clear();
    out->accepted.clear();
    if (mtp_ && Bs > 0) {
      out->drafts.assign(pub_host_ + S, pub_host_ + S + nd_out);
      out->accepted.assign(pub_host_ + S + nd_out, pub_host_ + S + nd_out + Bs);
    }
    out->logprobs.clear();
    out->logprob_ids.clear();
  }
}

}  // namespace glm
