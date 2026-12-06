// MXFP4 weight preparation kernel for the trtllm-gen MxE2m1 x MxE4m3 fused-MoE kernels (launched by
// crates/q36k/src/moe/mxfp4.rs; see include/q36k/moe.h).
//
// Adapted from CentML vLLM d48687fdee vllm/model_executor/layers/fused_moe/oracle/mxfp4.py and FlashInfer
// get_w2_permute_indices_with_cache / _maybe_get_cached_w3_w1_permute_indices / nvfp4_block_scale_interleave
// (Apache-2.0) for the MXFP4 weight and scale layout, with a new two-scale MSE RTN quantizer.
//
// Format (OCP MX FP4): E2M1 elements (+-{0, 0.5, 1, 1.5, 2, 3, 4, 6}), two per byte, element 2j in the low
// nibble; one E8M0 scale per 32 consecutive K elements. Elements are rounded to nearest even
// (cvt.rn.satfinite.e2m1x2). Scale choice per 32-block, from the block alone (plain RTN, no calibration
// data): s_hi = ceil(log2(amax / 6)) (no element saturates) or s_hi - 1 (the top elements saturate at 6),
// whichever gives the smaller squared error over the block (tie -> s_hi). The OCP v1.0 rule
// (floor(log2 amax) - 2) always picks one of these two, so the block error is never larger than OCP's.
// Layout: the MXFP8 weight layout of the gemm area applied to packed rows (row maps of mxfp8_device.cuh,
// 128x4-interleaved scales), as vLLM's MXFP4 path builds it with FlashInfer's
// `get_w2_permute_indices_with_cache` / `_maybe_get_cached_w3_w1_permute_indices` and
// `nvfp4_block_scale_interleave`.
#include <cuda_bf16.h>
#include <cuda_fp4.h>

#include "../gemm/mxfp8_device.cuh"

namespace q36k::mxfp4 {
namespace {

using mxfp8::SfLayout;

struct Params {
  const __nv_bfloat16* x;  // [batches][rows][k]
  uint8_t* q;              // [batches][rows][k / 2]
  uint8_t* sf;             // R128c4 per batch, batch stride sf_batch bytes
  int64_t sf_batch;
  int64_t rows, k, batches;
};

// |E2M1| of code c in [0, 7].
__device__ __forceinline__ float e2m1_abs(uint32_t c) {
  const uint32_t e = c >> 1, m = c & 1;
  return e == 0 ? 0.5f * static_cast<float>(m) : static_cast<float>(2u + m) * static_cast<float>(1u << e) * 0.25f;
}

// 8 values -> 8 nibbles (value j in bits 4j..4j+3).
__device__ __forceinline__ uint32_t pack8(const float* v, float inv) {
  uint32_t out = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_fp4x2_storage_t b =
        __nv_cvt_float2_to_fp4x2(make_float2(v[2 * i] * inv, v[2 * i + 1] * inv), __NV_E2M1, cudaRoundNearest);
    out |= static_cast<uint32_t>(b) << (8 * i);
  }
  return out;
}

__device__ __forceinline__ float sse8(const float* v, uint32_t packed, float scale) {
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t c = (packed >> (4 * j)) & 15u;
    const float d = e2m1_abs(c & 7u) * scale;
    const float e = v[j] - ((c & 8u) ? -d : d);
    s = fmaf(e, e, s);
  }
  return s;
}

__device__ __forceinline__ float ue8m0_scale(uint32_t s) { return __uint_as_float(s << 23); }

// One thread = 8 consecutive elements (16 B in, 4 B out); 4 adjacent lanes = one 32-block.
template <bool W13>
__global__ void __launch_bounds__(256) prep_kernel(Params p) {
  const int64_t chunks_per_row = p.k / 8;
  const int64_t kb = p.k / 32;
  const int64_t total = p.batches * p.rows * chunks_per_row;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int lane = threadIdx.x & 31;
  const int64_t warp_base0 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) - lane;
  // total is a multiple of 4, so a 32-block never straddles the end; the loop bound is warp-uniform.
  for (int64_t base = warp_base0; base < total; base += stride) {
    const int64_t t = base + lane;
    const bool valid = t < total;
    float vals[8] = {};
    float amax = 0.f;
    int64_t out_row = 0, batch = 0, chunk = 0;
    if (valid) {
      chunk = t % chunks_per_row;
      const int64_t rr = t / chunks_per_row;
      out_row = rr % p.rows;
      batch = rr / p.rows;
      const int64_t srow = W13 ? mxfp8::w13_gated_src_row(out_row, p.rows) : mxfp8::shuffle_src_row(out_row);
      const uint4 raw = *reinterpret_cast<const uint4*>(p.x + (batch * p.rows + srow) * p.k + chunk * 8);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        vals[2 * i] = f.x;
        vals[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
      }
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t s_hi = mxfp8::float_to_ue8m0(amax / 6.0f);
    const uint32_t s_lo = s_hi > 1 ? s_hi - 1 : s_hi;
    const uint32_t q_hi = pack8(vals, mxfp8::ue8m0_to_inv_scale(s_hi));
    const uint32_t q_lo = pack8(vals, mxfp8::ue8m0_to_inv_scale(s_lo));
    float e_hi = sse8(vals, q_hi, ue8m0_scale(s_hi));
    float e_lo = sse8(vals, q_lo, ue8m0_scale(s_lo));
    // Butterfly sums: every lane of the 4-lane group ends with the same bits (commutative pairs).
    e_hi += __shfl_xor_sync(0xffffffffu, e_hi, 1);
    e_lo += __shfl_xor_sync(0xffffffffu, e_lo, 1);
    e_hi += __shfl_xor_sync(0xffffffffu, e_hi, 2);
    e_lo += __shfl_xor_sync(0xffffffffu, e_lo, 2);
    if (valid) {
      const bool lo = e_lo < e_hi;
      *reinterpret_cast<uint32_t*>(p.q + (batch * p.rows + out_row) * (p.k / 2) + chunk * 4) = lo ? q_lo : q_hi;
      if ((lane & 3) == 0)
        p.sf[batch * p.sf_batch + mxfp8::sf_offset<SfLayout::R128c4>(out_row, chunk / 4, kb)] =
            static_cast<uint8_t>(lo ? s_lo : s_hi);
    }
  }
}

template __global__ void prep_kernel<true>(Params);
template __global__ void prep_kernel<false>(Params);

}  // namespace
}  // namespace q36k::mxfp4
