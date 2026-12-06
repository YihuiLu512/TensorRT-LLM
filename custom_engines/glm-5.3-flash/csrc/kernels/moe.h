// Mixture-of-experts: routing, token permutation, grouped FP8 GEMMs and combine.
#pragma once

#include <memory>

#include "../common.h"

namespace glm {
namespace k {

// Routing id -> group of this rank's grouped expert GEMMs (-1: not computed here). Routed experts
// [lo, lo + n) are groups 0..n-1; routing id E (the shared expert) is group n, computed for
// (gathered) token t where t % ep == ep_rank. ep = 1, lo = 0, n = E: every expert is local.
struct MoeGroupMap {
  int E = 0, lo = 0, n = 0, ep = 1, ep_rank = 0;
  int t0 = 0;  // index of the first token of this batch among the gathered tokens
  // moe_dispatch_small only: the shared expert's tokens all go to the rank with the fewest
  // distinct routed experts in this batch (every rank sees the same routing ids, so all agree)
  // instead of round-robin by token: the slowest rank no longer streams the shared expert.
  int shared_dyn = 0;
  // the shared expert (routing id E): 0: group n here, as above; 1: computed apart from the
  // grouped GEMMs into rows shared_rows + t (moe_permute_rows sets those pair rows; every rank
  // holds a partial of it); 2: not computed by this call
  int shared_mode = 0;
  int shared_rows = 0;
  __host__ __device__ __forceinline__ int operator()(int id, int t) const {
    if (id < 0) return -1;
    if (id >= E) return shared_mode == 0 && (t + t0) % ep == ep_rank ? n : -1;
    const int g = id - lo;
    return g >= 0 && g < n ? g : -1;
  }
  __host__ __device__ int groups() const { return n + 1; }
};

// noaux_tc sigmoid routing (n_group = 1): per token pick top_k experts by
// sigmoid(logit) + bias, weights = normalized sigmoid scores * routed_scale.
// With shared_id >= 0 every token gets an extra slot (index top_k) = (shared_id, weight 1).
// tok_slot / skip_slot (optional): tokens whose state slot is skip_slot (CUDA-graph padding and
// idle attention-DP ranks' dummy sequences) get no expert: ids -1, weights 0 in every slot.
void moe_route(int* topk_ids, float* topk_w, const float* logits, const float* bias, int T,
               int E, int top_k, float routed_scale, cudaStream_t st, int shared_id = -1,
               const int* tok_slot = nullptr, int skip_slot = -1);

// Decode-sized router logits: logits[T, E] (fp32) = x[T, H] (bf16) . W[E, H]^T (bf16), fp32 sums
// in a fixed order (deterministic). Returns false (nothing launched) unless T <= kRouterMaxT and
// H / 1024 is 2, 4 or 8.
constexpr int kRouterMaxT = 32;
bool moe_router_logits(float* logits, const bf16* x, const bf16* W, int T, int E, int H,
                       cudaStream_t st);
// The same logits on the tensor cores (clusters of 8 CTAs of 128 threads, 8 KB of shared memory):
// returns false unless 1 <= T <= kRouterMaxT, H == 4096 and E % 16 == 0.
bool moe_router_mma(float* logits, const bf16* x, const bf16* W, int T, int E, int H,
                    cudaStream_t st, int xb = -1);  // (xb: the partials' exchange, -1 GLM_ROUTER_XB)
// The same sums handed to the fused MoE kernel's in-kernel routing (MoeFp4Args::rt_ks): per (token, expert) the
// routing choice key and score (route_key_score with bias[e]) as a 64-bit word {key, score bits} at ks[t * E + e];
// 1 <= T <= 8 (one 8-token n-tile), else false (nothing launched)
bool moe_router_mma_ks(unsigned long long* ks, const bf16* x, const bf16* W, const float* bias, int T, int E,
                       int H, cudaStream_t st, int xb = -1);
// RF (GLM_ROUTER_RF): moe_router_mma_ks (XB) with its x rows polled in xr, the attention-side boundary's copies
// (ar_rf_x: kRouterRfGroups x [kRouterRfT][H] bf16, the sentinel -0.0 where no rows are pending; -0.0 written as
// +0.0) instead of read after the PDL wait; every lane resets what it read. Bitwise the same words as
// moe_router_mma_ks. mode 1: the key / score stores after griddepcontrol.wait; 2: without a grid wait. False (nothing
// launched) unless 1 <= T <= kRouterRfT, H == 4096 and E == kRouterRfGroups * 16.
bool moe_router_mma_ks_rf(unsigned long long* ks, bf16* xr, const bf16* W, const float* bias, int T, int E, int H,
                          cudaStream_t st, int mode = 1);
// fills n bf16 (n % 8 == 0) of RF copies with the sentinel -0.0
void moe_router_rf_init(bf16* xr, size_t n, cudaStream_t st);
// (diagnostic, GLM_ROUTER_RF_CHECK) one launch: ctr[0] += 1, ctr[1] += the words of a[0, n) and b[0, n) that differ
void moe_ks_check(const unsigned long long* a, const unsigned long long* b, int n, unsigned* ctr, cudaStream_t st);
// moe_route with one warp per token (bitwise the same ids and weights); E <= 512, top_k <= 31.
void moe_route_warp(int* topk_ids, float* topk_w, const float* logits, const float* bias, int T,
                    int E, int top_k, float routed_scale, cudaStream_t st, int shared_id = -1,
                    const int* tok_slot = nullptr, int skip_slot = -1);
// Routing done by moe_dispatch_small itself (T <= kRouterMaxT): moe_route of the logits with
// shared_id = map.E, written to ids_out / w_out [T, top_k + 1].
struct MoeRouteArgs {
  const float* logits = nullptr;  // [T, E]
  const float* bias = nullptr;    // [E]
  int top_k = 0;
  float scale = 1.f;
  int* ids_out = nullptr;
  float* w_out = nullptr;
  bool ks = false;  // logits holds moe_router_mma_ks's {key, score} words (the fused kernel's routing only)
};

// Counting sort of (token, slot) pairs by group (map(id, token); E = map.groups()), gathering the
// token's FP8 row and scales.
//   counts: [E] int (scratch, zeroed inside), offsets: [E + 1] int (exclusive prefix sums),
//   x_perm: [T*top_k, K] fp8, s_perm: [T*top_k, K/128] f32, pair_pos: [T*top_k] int (row of
//   pair (t, s) in the permuted layout, -1 for pairs not computed on this rank).
//   active / num_active (optional): compacted ids of experts with rows, and their count.
void moe_permute(fp8* x_perm, float* s_perm, int* pair_pos, int* counts, int* offsets,
                 const fp8* x, const float* sx, const int* topk_ids, int T, int top_k,
                 const MoeGroupMap& map, int K, cudaStream_t st, int* active = nullptr,
                 int* num_active = nullptr);

// Diagnostic (GLM_MOE_STATS): per MoE call, the distinct routed experts over all ranks and per
// expert-parallel rank range, accumulated by token count into acc [256][kMoeStatCols] (calls,
// distinct, per-rank distinct 0..7, the largest rank's distinct).
constexpr int kMoeStatCols = 11;
void moe_route_stats(const int* ids, int T, int K1, int E, int ep, unsigned long long* acc,
                     cudaStream_t st);

// Small-batch dispatch (T * K1 <= 4096 pairs): counting sort of the (token, slot) pairs by group
// (map(id, token), G = map.groups() groups). Outputs: pair_pos [T*K1] (grouped row of each pair,
// -1 if not computed on this rank), row_src [T*K1] (token of each grouped row, for the GEMM's A
// gather), offsets [G + 1], and the GEMM work items: active[i] = group | (m-tile << 16) for every
// mt_rows-row m-tile of every non-empty group, num_active = item count
// (<= min(G, T*K1) + T*K1 / mt_rows).
// route: compute the ids (ignoring `ids`) from route->logits first (see MoeRouteArgs).
void moe_dispatch_small(int* pair_pos, int* row_src, int* offsets, int* active,
                        int* num_active, const int* ids, int T, int K1, const MoeGroupMap& map,
                        int mt_rows, cudaStream_t st, const MoeRouteArgs* route = nullptr);

// out[t, :] = bf16(sum_s w[t, s] * y[pair_pos[t*top_k + s], :] + shared[t, :]) over the pairs
// with pair_pos >= 0
void moe_combine(bf16* out, const bf16* y, const float* topk_w, const int* pair_pos,
                 const bf16* shared, int T, int top_k, int hidden, cudaStream_t st);

// The same grouped GEMM on the SM100 tensor cores with eight promotion warps (moe_umma.cu), for
// prefill-sized steps: A [a_rows (allocated), K], W [G, N, K]; N % 256 == 0, K % 128 == 0.
// Returns false (nothing launched) when it does not apply (GLM_MOE_UMMA=0 turns it off).
bool moe_gemm_umma(const fp8* A, int64_t a_rows, const float* sa, const fp8* W, const float* sw,
                   bf16* D, const int* offsets, int G, int N, int K, cudaStream_t st);

// Grouped FP8 block-scaled GEMM over experts: for each expert e with rows
// [offsets[e], offsets[e+1]): D[r, :N] = A[r, :K] * W_e[N, K]^T.
class MoeGroupedGemm {
 public:
  MoeGroupedGemm(int num_experts, int N, int K, int max_rows, int device);
  ~MoeGroupedGemm();
  // A: [rows, K] fp8, sa: [rows, K/128]; W: [E, N, K] fp8, sw: [E, N/128, K/128];
  // D: [rows, N] bf16. offsets: device [E + 1].
  // tile_m: rows per CTA tile (128, or 64 for groups of few rows)
  void run(const fp8* A, const float* sa, const fp8* W, const float* sw, bf16* D,
           const int* offsets, cudaStream_t st, int tile_m = 128);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace k
}  // namespace glm
