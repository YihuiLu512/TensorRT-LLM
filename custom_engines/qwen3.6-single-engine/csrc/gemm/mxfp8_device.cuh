#pragma once
// Device helpers of the MXFP8 activation format (scale layouts, E8M0 conversion), shared by the gemm area's
// quantizers and fused producers in other areas (see crates/q36k/src/gemm/mxfp8.rs).
//
// Adapted from FlashInfer 0.7.4, unchanged since 0.6.18.post1 (Apache-2.0: float_to_ue8m0_fast,
// ue8m0_to_inv_scale_fast, SfLayout, shuffle_matrix_a, reorder_rows_for_gated_act_gemm) and CentML vLLM d48687fdee
// (_shuffle_mxfp8_moe_weights, Apache-2.0).
#include <cuda_runtime.h>

#include <cstdint>
#include "mxfp8.h"

namespace q36k::mxfp8 {

// Byte offset of scale (row r, 32-block c) in a buffer of kb = k / 32 blocks per row.
template <SfLayout L>
__device__ __forceinline__ int64_t sf_offset(int64_t r, int64_t c, int64_t kb) {
  if constexpr (L == SfLayout::Linear) {
    return r * kb + c;
  } else if constexpr (L == SfLayout::R8c4) {
    const int64_t kt = (kb + 3) / 4;
    return ((r >> 3) * kt + (c >> 2)) * 32 + (r & 7) * 4 + (c & 3);
  } else {
    const int64_t kt = (kb + 3) / 4;
    return ((r >> 7) * kt + (c >> 2)) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (c & 3);
  }
}

// FlashInfer float_to_ue8m0_fast: exponent rounded towards +inf, clamped to [0, 254].
__device__ __forceinline__ uint32_t float_to_ue8m0(float v) {
  if (!(v > 0.f)) return 0;
  const uint32_t bits = __float_as_uint(v);
  const uint32_t e = (bits >> 23) & 255u;
  const uint32_t mant = bits & 0x7FFFFFu;
  uint32_t bump = mant != 0;
  if (e == 0 && mant <= 0x400000u) bump = 0;
  const uint32_t r = e + bump;
  return r > 254u ? 254u : r;
}

// FlashInfer ue8m0_to_inv_scale_fast: 2^(127 - s) built from bits; 0 for s == 0.
__device__ __forceinline__ float ue8m0_to_inv_scale(uint32_t s) {
  if (s == 0) return 0.f;
  const int e = 254 - static_cast<int>(s);
  return __uint_as_float(static_cast<uint32_t>(e > 0 ? e : 0) << 23);
}

// Row maps of the trtllm-gen "A" (weight) layouts (FlashInfer shuffle_matrix_a with epilogue tile 128 and
// reorder_rows_for_gated_act_gemm), shared by the MXFP8 and MXFP4 weight preparation. They permute whole
// rows, so they apply unchanged to packed FP4 rows and to the rows of the scale matrix.
// shuffle_matrix_a: dst row (b*32 + j) takes src row (b*32 + (j % 8) * 4 + j / 8).
__device__ __forceinline__ int64_t shuffle_src_row(int64_t d) {
  const int64_t j = d & 31;
  return (d & ~int64_t{31}) + (j & 7) * 4 + (j >> 3);
}

// MoE FC1: HF [gate; up] (rows each) -> [up; gate] -> gated-act interleave (out[2i] = in[i],
// out[2i+1] = in[rows/2 + i]) -> shuffle_matrix_a; returns the HF source row of dst row d.
__device__ __forceinline__ int64_t w13_gated_src_row(int64_t d, int64_t rows) {
  const int64_t p = shuffle_src_row(d);
  const int64_t half = rows / 2;
  const int64_t q = (p & 1) ? half + (p >> 1) : (p >> 1);
  return q < half ? q + half : q - half;
}

}  // namespace q36k::mxfp8
