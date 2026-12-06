#pragma once
// Shared constants, state/checkpoint layouts, and device helpers for the Gated DeltaNet (GDN) area
// (see include/q36k/gdn.h).
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstddef>
#include <cstdint>

#include "../common/ptx.cuh"
#include "q36k/gdn.h"

namespace q36k::gdn {

#ifdef __CUDACC__
using q36k::ldsm_x4;
using q36k::ldsm_x4_t;
using q36k::mma_bf16;
using q36k::smem_u32;
using q36k::stsm_x4;
#endif
constexpr int kHK = Q36K_GDN_HK;
constexpr int kHV = Q36K_GDN_HV;
constexpr int kD = 128;  // head dim (K and V)
constexpr int kConvDim = Q36K_GDN_CONV_DIM;
constexpr int kMaxQ = Q36K_GDN_MAX_Q;
constexpr int kConvRows = Q36K_GDN_CONV_ROWS;
constexpr int kCkptEvery = Q36K_GDN_CKPT_EVERY;
constexpr int kZCol = kConvDim;                  // z columns of qkvz
constexpr float kQScale = 0.08838834764831845f;  // 128^-0.5
constexpr float kEps = 1e-6f;
static_assert(kConvRows == 3 + kMaxQ - 1, "conv window rows");

// Layer params (q36k::gdn::prepare_layer), byte offsets.
constexpr size_t kParConvW = 0;                            // bf16 [4][8192] tap-major (tap 3 = newest input)
constexpr size_t kParNegA = kParConvW + 4 * kConvDim * 2;  // f32 [32] = -exp(A_log)
constexpr size_t kParDtb = kParNegA + kHV * 4;             // f32 [32]
constexpr size_t kParNormW = kParDtb + kHV * 4;            // f32 [128]
constexpr size_t kParBytes = kParNormW + kD * 4;

// Pending record of one v head (per slot): the inputs of the last verify step's tokens.
constexpr int kPendK = 0;  // f32 [kMaxQ][128] normalized key k^ (written in the record of v head 2 kh only)
constexpr int kPendV = kPendK + kMaxQ * kD * 4;    // bf16 [kMaxQ][128] value
constexpr int kPendDec = kPendV + kMaxQ * kD * 2;  // f32 [kMaxQ] exp(g)
constexpr int kPendBeta = kPendDec + 32;           // f32 [kMaxQ] beta
// decode reads the 64 bytes kPendDec .. kPendDec + 63 (exp(g), beta) in one copy
static_assert(kMaxQ <= 8 && kPendDec + 64 <= Q36K_GDN_PEND_HEAD_BYTES, "pending record");
static_assert(Q36K_GDN_PEND_HEAD_BYTES % 16 == 0, "pending record alignment");

#ifdef __CUDACC__
__device__ __forceinline__ float bf2f(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ float round_bf(float x) { return q36k::bf16_round(x); }
__device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
// x * sigmoid(x) with the fast exp / divide (|rel err| ~1e-6; outputs are rounded to bf16)
__device__ __forceinline__ float silu_f(float x) { return __fdividef(x, 1.0f + __expf(-x)); }
#endif

#ifdef __CUDACC__
__device__ __forceinline__ int ckpt_dst_of(const q36k_gdn_batch& b, int seq, int k = 0) {
  if (b.ckpt_dst == nullptr || b.ckpt_start == nullptr) return -1;
  return b.ckpt_dst[b.ckpt_start[seq] + k];
}

// Boundary crossed while committing the n tokens at positions [p - n, p): local index j in 1..n such that
// p - n + j is a multiple of kCkptEvery, else 0 (n < kCkptEvery).
__device__ __forceinline__ int crossed_boundary(int p, int n) {
  if (n <= 0) return 0;
  const int b = p - (p % kCkptEvery);
  return b > p - n ? b - (p - n) : 0;
}

// ---- Tensor-core & async copy helpers (mma.sync m16n8k16 bf16, fp32 accumulate) -------------------------------------

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  mma_bf16(d, a, b0, b1);
}
// 16-B async copy global -> shared; zero-fills when !valid.
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_u32(dst)), "l"(src), "r"(valid ? 16 : 0)
               : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
}
#endif
}  // namespace q36k::gdn
