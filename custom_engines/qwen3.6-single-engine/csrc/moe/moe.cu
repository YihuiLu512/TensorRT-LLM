// Device kernels of the routed-expert path that are not FlashInfer's (launched by crates/q36k/src/moe.rs and
// src/moe/forward/autotune.rs; see include/q36k/moe.h): L2 prefetch of a layer's previous experts, standalone
// routing, and the router logits of startup autotuning.
#include <cuda_bf16.h>

#include "q36k/moe.h"

namespace {

// ---- L2 prefetch of a layer's previous experts ----------------------------------------------------------------------
// CTA b: hist entries 1 + b, 1 + b + grid, ... (q36k::moe::prefetch_hist; the grid is sized for the coming call's
// tiles instead of every possible entry: runs/router-lat), each its expert's w13 + scales, one prefetch.global.L2 per
// 128-byte line (cp.async.bulk.prefetch.L2 drained at ~2 TB/s on GR100 and held the kernel open; runs/fc1-small-t;
// w2 as well cost more than it saved: runs/router-lat). hist may be rewritten concurrently by the same layer's router:
// entries are range-checked, the duplicate check (an expert's further tiles) only saves requests.
constexpr int kHistThreads = 128;
constexpr int64_t kHistLine = 128;

[[maybe_unused]]
__global__ void __launch_bounds__(kHistThreads)
    prefetch_hist_kernel(const int32_t* hist, int ne, const char* w13, const char* w13_sf, int64_t w13_bytes,
                         int64_t sf_bytes) {
  const int n = min(__ldcg(hist), Q36K_MOE_HIST_INTS - 1);
  for (int b = static_cast<int>(blockIdx.x); b < n; b += static_cast<int>(gridDim.x)) {
    const int e = __ldcg(hist + 1 + b);
    if (e < 0 || e >= ne || (b > 0 && __ldcg(hist + b) == e)) continue;
    const char* w = w13 + e * w13_bytes;
    for (int64_t off = threadIdx.x * kHistLine; off < w13_bytes; off += kHistThreads * kHistLine)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w + off) : "memory");
    const char* sf = w13_sf + e * sf_bytes;
    for (int64_t off = threadIdx.x * kHistLine; off < sf_bytes; off += kHistThreads * kHistLine)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(sf + off) : "memory");
  }
}

// ---- Standalone routing ---------------------------------------------------------------------------------------------
// One warp per token: fp32 logits, top-k by repeated warp arg-max (ties -> lower expert id),
// weights = softmax over the selected logits (== softmax over all experts renormalized on top-k).
template <int kMaxPerLane>
__global__ void route_kernel(int32_t* ids, float* weights, const __nv_bfloat16* logits, int64_t t, int e, int k) {
  const int lane = threadIdx.x & 31;
  const int64_t tok = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (tok >= t) return;
  float v[kMaxPerLane];
#pragma unroll
  for (int j = 0; j < kMaxPerLane; ++j) {
    const int ex = lane + 32 * j;
    v[j] = ex < e ? __bfloat162float(logits[tok * e + ex]) : -INFINITY;
  }
  float sel_val[8];
  int sel_idx[8];
  for (int r = 0; r < k; ++r) {
    float best = -INFINITY;
    int best_idx = 0x7fffffff;
#pragma unroll
    for (int j = 0; j < kMaxPerLane; ++j) {
      const int ex = lane + 32 * j;
      if (ex < e && (v[j] > best || (v[j] == best && ex < best_idx))) {
        best = v[j];
        best_idx = ex;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ob = __shfl_xor_sync(0xffffffffu, best, o);
      const int oi = __shfl_xor_sync(0xffffffffu, best_idx, o);
      if (ob > best || (ob == best && oi < best_idx)) {
        best = ob;
        best_idx = oi;
      }
    }
    sel_val[r] = best;
    sel_idx[r] = best_idx;
    if ((best_idx & 31) == lane) {
#pragma unroll
      for (int j = 0; j < kMaxPerLane; ++j)
        if (j == (best_idx >> 5)) v[j] = -INFINITY;
    }
  }
  if (lane == 0) {
    const float top = sel_val[0];
    float sum = 0.f;
    for (int r = 0; r < k; ++r) {
      sel_val[r] = expf(sel_val[r] - top);
      sum += sel_val[r];
    }
    for (int r = 0; r < k; ++r) {
      ids[tok * k + r] = sel_idx[r];
      weights[tok * k + r] = sel_val[r] / sum;
    }
  }
}

template __global__ void route_kernel<8>(int32_t*, float*, const __nv_bfloat16*, int64_t, int, int);
template __global__ void route_kernel<16>(int32_t*, float*, const __nv_bfloat16*, int64_t, int, int);

// ---- Startup autotuning ---------------------------------------------------------------------------------------------
constexpr int kLogitSets = 8;  // distinct router-logit sets rotated over a segment's calls
// Tuning router logits: N(0, 1) noise plus a per-call expert-popularity term and a per-sequence term shared by one
// decoder's verify rows, so tactics are timed under skewed rather than uniform routing (uniform logits touch more
// experts at small T and spread rows evenly over the experts):
// logit[r][e] = z[r][e] + kSkewExpert * b[e] + kSkewSeq * s[r / kSeqRows][e], all N(0, 1); b = per-call expert
// popularity, s = per-sequence part. Fixed constants: the same model for every T, load and concurrency.
constexpr float kSkewExpert = 0.5f, kSkewSeq = 0.5f;
constexpr int kSeqRows = 6;

__device__ __forceinline__ uint64_t tune_mix(uint64_t z) {  // splitmix64 finalizer
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

__device__ __forceinline__ float tune_gauss(uint64_t i, uint64_t seed) {
  const uint64_t h = tune_mix(i * 0x9e3779b97f4a7c15ull + seed);
  const float u1 = (static_cast<float>(static_cast<uint32_t>(h >> 40)) + 0.5f) * (1.0f / 16777216.0f);
  const float u2 = static_cast<float>(static_cast<uint32_t>(h) >> 8) * (1.0f / 16777216.0f);
  return sqrtf(-2.0f * logf(u1)) * cospif(2.0f * u2);
}

// kLogitSets x [t, e] bf16 logits, set c at c * t * e (see kSkewExpert).
[[maybe_unused]]
__global__ void tune_logits_kernel(__nv_bfloat16* p, int64_t t, int64_t e, uint64_t seed) {
  const int64_t n = kLogitSets * t * e;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t c = i / (t * e), r = i / e % t, x = i % e;
    const float v = tune_gauss(static_cast<uint64_t>(i), seed) +
                    kSkewExpert * tune_gauss(static_cast<uint64_t>(c * e + x), seed + 1) +
                    kSkewSeq * tune_gauss(static_cast<uint64_t>((c * t + r / kSeqRows) * e + x), seed + 2);
    p[i] = __float2bfloat16(v);
  }
}

}  // namespace
