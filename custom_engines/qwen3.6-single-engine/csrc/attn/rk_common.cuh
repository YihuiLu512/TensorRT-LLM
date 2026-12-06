#pragma once
// RubiKV rkn-n4 device helpers of the write path (attn_rk.cu): e4m3 conversions, the window start ws(p), the MX block
// encoder of Stanley Phoong's kv_emulation.py (vllm-megadecode wip/UNION4B-STACK-ALL-opus 8e96832f: rk_mx,
// rk_tree_sum, _rk_e2m3 / _rk_e2m1) and the E2M3 / E2M1 codes of the compressed slab (rkformat.py e2m3_codes /
// e2m1_codes). See include/q36k/attn.h.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

#include "q36k/attn.h"

namespace q36k::rk {

constexpr int kUnit = 64;         // encode unit (positions)
constexpr int kWindowUnits = 16;  // FP8 window: the newest 16 units (plus the partial one)
constexpr int kSink = Q36K_ATTN_RK_SINKS;
constexpr float kE4m3Max = 448.f;

__device__ __forceinline__ float e4m3_value(uint8_t c) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(c, __NV_E4M3)));
}
__device__ __forceinline__ uint8_t e4m3_sat(float x) { return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); }

// First position a step whose first row is at p reads from the FP8 window (serve.wstart).
__host__ __device__ __forceinline__ int wstart(int p) { return kUnit * max(0, (p + 1) / kUnit - kWindowUnits); }

// E2M3 (fp6) / E2M1 grid of v: RN (ties to even) with step 2^(max(floor(log2 |v|), 0) - mantissa bits), saturating at
// 7.5 / 6; a zero result is +0 (_rk_e2m3 / _rk_e2m1).
__device__ __forceinline__ float grid(float v, bool fp6) {
  const float a = fabsf(v);
  int ex;
  frexpf(fmaxf(a, 0x1p-100f), &ex);
  const int mb = fp6 ? 3 : 1;
  const int e = max(ex - 1, 0);
  const float r = fminf(ldexpf(rintf(ldexpf(a, mb - e)), e - mb), fp6 ? 7.5f : 6.f);
  return r == 0.f ? 0.f : copysignf(r, v);
}

// 2^n for n in [-126, 127] (exact) and floor(log2 v) of a normal positive v.
__device__ __forceinline__ float pow2i(int n) { return __int_as_float((n + 127) << 23); }
__device__ __forceinline__ int ilog2n(float v) { return static_cast<int>(__float_as_uint(v) >> 23) - 127; }

// ---- rk_mx of a block held by one thread (the unit encoder: a thread per MX block) ----------------------------------
// x[j] = element j. rk_mx: the grid value g and the exponent E of the dequantized value g * 2^E, E in {E0 - 1, E0,
// E0 + 1}, E0 = floor(log2 amax) - 2; the least squared error summed as rk_tree_sum (adjacent pairs, then pairs of
// pairs), ties keep the smaller E.

__device__ __forceinline__ float tree_sum32(const float (&e)[32]) {
  float s[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) s[i] = __fadd_rn(e[2 * i], e[2 * i + 1]);
#pragma unroll
  for (int n = 8; n >= 1; n >>= 1) {
#pragma unroll
    for (int i = 0; i < n; ++i) s[i] = __fadd_rn(s[2 * i], s[2 * i + 1]);
  }
  return s[0];
}

// rk_mx on one thread's block: the grid values g[j] and the exponent E (returned).
__device__ __noinline__ int mx_block(const float (&x)[32], bool fp6, float (&g)[32]) {
  float m = fabsf(x[0]);
#pragma unroll
  for (int j = 1; j < 32; ++j) m = fmaxf(m, fabsf(x[j]));
  int ex;
  frexpf(fmaxf(m, 0x1p-100f), &ex);
  const int e0 = ex - 3;
  float best_err = 0.f;
  int best_e = e0 - 1;
#pragma unroll 1
  for (int de = -1; de <= 1; ++de) {
    const int E = e0 + de;
    float err[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const float df = __fsub_rn(ldexpf(grid(ldexpf(x[j], -E), fp6), E), x[j]);
      err[j] = __fmul_rn(df, df);
    }
    const float s = tree_sum32(err);
    if (de == -1 || s < best_err) {
      best_err = s;
      best_e = E;
    }
  }
#pragma unroll
  for (int j = 0; j < 32; ++j) g[j] = grid(ldexpf(x[j], -best_e), fp6);
  return best_e;
}

// |grid(|x| 2^-E) 2^E| of a = |x| on the unit encoder's fast range (attn_rk.cu encode_part: every element of the block
// 0 or normal with |x| >= 2^(ex - 101), ex <= 100, ex = frexpf exponent of max(amax, 2^-100), E in ex - 3 + {-1, 0,
// 1}; then |x| 2^-E is 0 or in [2^-99, 16] and every power of two below is a normal float): grid() rounds |x| 2^-E to
// a multiple of 2^(e - mb), e = max(floor(log2(|x| 2^-E)), 0), i.e. |x| to a multiple of 2^(K - mb), K =
// max(floor(log2 |x|), E) (powers of two scale exactly there), ties to even; then min(., M 2^E). The rounding adds and
// subtracts C = 1.5 2^(23 + K - mb): |x| < 2^(K + 1), so |x| + C stays in C's binade, whose ulp is 2^(K - mb), and C /
// ulp is even (RN's ties to even = rintf's). The bits of C, ((K + 127 + 23 - mb) << 23) | 0x400000, are monotone in K:
// max(cj, c0) of the element's (biased exponent field fb of a, 0 for a = 0, then the result is 0) and the candidate's
// (E + 127) terms.
__device__ __forceinline__ uint32_t mx_cbits(uint32_t kb, int mb) { return ((kb + 23 - mb) << 23) | 0x400000u; }
__device__ __forceinline__ float mx_round(float a, uint32_t cj, uint32_t c0, float mq) {
  const float c = __uint_as_float(max(cj, c0));
  return fminf(__fsub_rn(__fadd_rn(a, c), c), mq);
}

// e2m3_code / e2m1_code of a grid value from its bits: for |g| >= 1 the exponent field and the top mantissa bits are
// floor(log2 |g|) and (|g| 2^-e - 1) 8 (resp. 2) exactly, since a grid value has at most 3 (1) mantissa bits.
__device__ __forceinline__ uint32_t e2m3_code_bits(float g) {
  const float a = fabsf(g);
  const uint32_t b = __float_as_uint(a);
  const uint32_t mag = a < 1.f ? static_cast<uint32_t>(a * 8.f) : ((b >> 23) - 126) * 8 + ((b >> 20) & 7);
  return mag | (signbit(g) ? 32u : 0u);
}
__device__ __forceinline__ uint32_t e2m1_code_bits(float g) {
  const float a = fabsf(g);
  const uint32_t b = __float_as_uint(a);
  const uint32_t mag = a < 1.f ? static_cast<uint32_t>(a * 2.f) : ((b >> 23) - 126) * 2 + ((b >> 22) & 1);
  return mag | (signbit(g) ? 8u : 0u);
}

// Byte (r, k) of a canonical no-swizzle K-major [R][kb] image (rkformat.canon).
__host__ __device__ __forceinline__ int canon(int r, int k, int kb) {
  return (r >> 3) * (kb >> 4) * 128 + (k >> 4) * 128 + (r & 7) * 16 + (k & 15);
}
// Byte (n, b) of a 512 B scale image of [128 n][4 b] UE8M0 bytes (rkformat.scale_image).
__host__ __device__ __forceinline__ int scale_img(int n, int b) { return (n & 31) * 16 + (n >> 5) * 4 + b; }

}  // namespace q36k::rk
