// MXFP8 quantization (activations) and weight preparation kernels for the trtllm-gen MXFP8 kernels (launched by
// crates/q36k/src/gemm/mxfp8.rs).
//
// Adapted from FlashInfer CuTe DSL mxfp8_quantize (Apache-2.0) for activation quantizer numerics, and from CentML
// vLLM d48687fdee _shuffle_mxfp8_moe_weights and FlashInfer shuffle_matrix_a / reorder_rows_for_gated_act_gemm /
// block_scale_interleave (Apache-2.0) for weight preparation layouts.
//
// Numerics follow the vLLM recipe on sm10x, i.e. FlashInfer 0.6.18 `mxfp8_quantize(backend=
// "cute-dsl")` (flashinfer/quantization/kernels/mxfp8_quantize.py + quantization_cute_dsl_utils.py):
//   amax = max |x| over 32 elements (bf16 -> fp32), v = amax * fp32(1/448)
//   s    = ue8m0 of v rounded towards +inf (exact ceil(log2 v) + 127), clamped to [0, 254]
//   q    = cvt.rn.satfinite.e4m3(x * 2^(127 - s))      (s == 0 -> q = 0, as FlashInfer)
// Weight layouts follow vLLM `_shuffle_mxfp8_moe_weights` / FlashInfer `shuffle_matrix_a`,
// `shuffle_matrix_sf_a`, `reorder_rows_for_gated_act_gemm` and the 128x4 scale interleave.
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "../common/pdl.cuh"
#include "mxfp8_device.cuh"

namespace q36k::mxfp8 {
namespace {

enum class Map { Identity, Shuffle, W13 };

struct Params {
  const __nv_bfloat16* x;  // source, row stride ldx, batch stride x_batch (elements)
  int64_t ldx;
  int64_t x_batch;
  uint8_t* q;   // e4m3 out [batches][rows][k]
  uint8_t* sf;  // scales out, batch stride sf_batch bytes
  int64_t sf_batch;
  int64_t rows;       // rows per batch of the full output matrix
  int64_t row_begin;  // first output row written
  int64_t num_rows;   // output rows written per batch
  int64_t k;
  int64_t batches;
  int64_t pad_rows;  // rows [rows, rows + pad_rows) get zero scales (activations only)
};

template <Map M>
__device__ __forceinline__ int64_t src_row(int64_t d, int64_t rows) {
  if constexpr (M == Map::Identity) {
    return d;
  } else if constexpr (M == Map::Shuffle) {
    return shuffle_src_row(d);
  } else {
    return w13_gated_src_row(d, rows);
  }
}

// One thread = 8 consecutive elements (16 B in, 8 B out); 4 adjacent lanes = one 32-block.
template <SfLayout L, Map M>
__global__ void __launch_bounds__(256) quant_kernel(Params p) {
  const int64_t chunks_per_row = p.k / 8;
  const int64_t kb = p.k / 32;
  const int64_t total = p.batches * p.num_rows * chunks_per_row;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int lane = threadIdx.x & 31;
  // Loop bound is warp-uniform so that every lane takes part in the shuffles.
  const int64_t warp_base0 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) - lane;

  q36k::pdl_wait();
  for (int64_t base = warp_base0; base < total; base += stride) {
    const int64_t t = base + lane;
    const bool valid = t < total;
    float vals[8];
    float amax = 0.f;
    int64_t out_row = 0, batch = 0, chunk = 0;
    if (valid) {
      chunk = t % chunks_per_row;
      const int64_t rr = t / chunks_per_row;
      out_row = p.row_begin + rr % p.num_rows;
      batch = rr / p.num_rows;
      const int64_t srow = src_row<M>(out_row, p.rows) - p.row_begin;
      const uint4 raw = *reinterpret_cast<const uint4*>(p.x + batch * p.x_batch + srow * p.ldx + chunk * 8);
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
    if (valid) {
      const uint32_t s = float_to_ue8m0(amax * (1.0f / 448.0f));
      const float inv = ue8m0_to_inv_scale(s);
      uint32_t packed[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const __nv_fp8x2_storage_t lo =
            __nv_cvt_float2_to_fp8x2(make_float2(vals[4 * i] * inv, vals[4 * i + 1] * inv), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
            make_float2(vals[4 * i + 2] * inv, vals[4 * i + 3] * inv), __NV_SATFINITE, __NV_E4M3);
        packed[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
      }
      if (p.q != nullptr) {
        *reinterpret_cast<uint2*>(p.q + (batch * p.rows + out_row) * p.k + chunk * 8) =
            make_uint2(packed[0], packed[1]);
      }
      if ((lane & 3) == 0) {
        p.sf[batch * p.sf_batch + sf_offset<L>(out_row, chunk / 4, kb)] = static_cast<uint8_t>(s);
      }
    }
  }
  if constexpr (L != SfLayout::Linear) {
    const int64_t kbp = (kb + 3) / 4 * 4;
    const int64_t pad = p.pad_rows * kbp;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < pad; i += stride) {
      p.sf[sf_offset<L>(p.rows + i / kbp, i % kbp, kb)] = 0;
    }
  }
  q36k::pdl_trigger();
}

// ---- Activation path ------------------------------------------------------------------------------------------------
// Same numerics as quant_kernel, tuned for activations: 32-bit indexing, U independent 16-byte loads
// in flight per thread, PDL trigger right after the dependency wait (the consumer GEMM waits for our
// completion anyway, so its prologue may start early).

struct ActParams {
  uint8_t* q;   // e4m3 [m, k]
  uint8_t* sf;  // scales
  uint32_t m, k, pad_rows;
};

// Source of the bf16 values to quantize: a plain bf16 matrix (row stride ld).
struct SrcBf16 {
  const __nv_bfloat16* x;
  uint32_t ld;
  __device__ __forceinline__ void load(uint32_t row, uint32_t col8, float (&v)[8]) const {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ld + col8 * 8));
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(h[i]);
      v[2 * i] = f.x;
      v[2 * i + 1] = f.y;
    }
  }
};

// SiLU(gate) * up from a [rows, 2k] = [gate | up] matrix, with vLLM SiluAndMul rounding:
// bf16(bf16(g / (1 + exp(-g))) * u).
struct SrcSiluMul {
  const __nv_bfloat16* x;
  uint32_t ld, k;
  __device__ __forceinline__ void load(uint32_t row, uint32_t col8, float (&v)[8]) const {
    const __nv_bfloat16* p = x + static_cast<size_t>(row) * ld + col8 * 8;
    const uint4 graw = __ldg(reinterpret_cast<const uint4*>(p));
    const uint4 uraw = __ldg(reinterpret_cast<const uint4*>(p + k));
    const __nv_bfloat16* g = reinterpret_cast<const __nv_bfloat16*>(&graw);
    const __nv_bfloat16* u = reinterpret_cast<const __nv_bfloat16*>(&uraw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float gf = __bfloat162float(g[i]);
      const float s = __bfloat162float(__float2bfloat16(gf / (1.0f + expf(-gf))));
      v[i] = __bfloat162float(__float2bfloat16(s * __bfloat162float(u[i])));
    }
  }
};

// Attention output gate (q36k::attn::gate): bf16(o / (1 + exp(-g))) with o = x[row, c] and the gate
// g = gate[row, (c / hd) * 2 * hd + hd + c % hd] (per head [q | gate] column blocks of width hd).
struct SrcAttnGate {
  const __nv_bfloat16* x;
  const __nv_bfloat16* gate;
  uint32_t ld, ld_gate, hd;
  __device__ __forceinline__ void load(uint32_t row, uint32_t col8, float (&v)[8]) const {
    const uint32_t c = col8 * 8, h = c / hd, d = c - h * hd;
    const uint4 oraw = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ld + c));
    const uint4 graw =
        __ldg(reinterpret_cast<const uint4*>(gate + static_cast<size_t>(row) * ld_gate + h * 2 * hd + hd + d));
    const __nv_bfloat16* o = reinterpret_cast<const __nv_bfloat16*>(&oraw);
    const __nv_bfloat16* g = reinterpret_cast<const __nv_bfloat16*>(&graw);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      v[i] = __bfloat162float(__float2bfloat16_rn(__bfloat162float(o[i]) / (1.0f + __expf(-__bfloat162float(g[i])))));
  }
};

// Quantizes 8 values (one thread's share of a 32-block; the 4 lanes of a block are adjacent) and
// stores 8 e4m3 bytes + (lane % 4 == 0) the scale. All 32 lanes must call it.
template <SfLayout L>
__device__ __forceinline__ void quant8_store(const float (&v)[8], bool valid, uint8_t* q, uint8_t* sf, uint32_t row,
                                             uint32_t col8, uint32_t k) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  if (!valid) return;
  const uint32_t s = float_to_ue8m0(amax * (1.0f / 448.0f));
  const float inv = ue8m0_to_inv_scale(s);
  uint32_t packed[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const __nv_fp8x2_storage_t lo =
        __nv_cvt_float2_to_fp8x2(make_float2(v[4 * i] * inv, v[4 * i + 1] * inv), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi =
        __nv_cvt_float2_to_fp8x2(make_float2(v[4 * i + 2] * inv, v[4 * i + 3] * inv), __NV_SATFINITE, __NV_E4M3);
    packed[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
  *reinterpret_cast<uint2*>(q + static_cast<size_t>(row) * k + col8 * 8) = make_uint2(packed[0], packed[1]);
  if ((threadIdx.x & 3) == 0) sf[sf_offset<L>(row, col8 / 4, k / 32)] = static_cast<uint8_t>(s);
}

template <SfLayout L>
__device__ __forceinline__ void zero_pad_sf(uint8_t* sf, uint32_t m, uint32_t k, uint32_t pad_rows, uint32_t tid,
                                            uint32_t nthreads) {
  if constexpr (L != SfLayout::Linear) {
    const uint32_t kb = k / 32, kbp = (kb + 3) / 4 * 4;
    for (uint32_t i = tid; i < pad_rows * kbp; i += nthreads) sf[sf_offset<L>(m + i / kbp, i % kbp, kb)] = 0;
  }
}

template <SfLayout L, int U, class Src>
__global__ void __launch_bounds__(256) act_quant_kernel(ActParams p, Src src) {
  q36k::pdl_wait_trigger();
  const uint32_t cpr = p.k / 8;
  const uint32_t total = p.m * cpr;
  const uint32_t base = blockIdx.x * (256u * U) + threadIdx.x;
  float v[U][8];
  uint32_t row[U], col[U];
#pragma unroll
  for (int j = 0; j < U; ++j) {
    const uint32_t idx = base + 256u * j;
    row[j] = idx / cpr;
    col[j] = idx - row[j] * cpr;
    if (idx < total) {
      src.load(row[j], col[j], v[j]);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) v[j][i] = 0.f;
    }
  }
#pragma unroll
  for (int j = 0; j < U; ++j) quant8_store<L>(v[j], base + 256u * j < total, p.q, p.sf, row[j], col[j], p.k);
  zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, blockIdx.x * 256 + threadIdx.x, gridDim.x * 256);
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// ---- Add + Gemma RMSNorm + quant ------------------------------------------------------------------------------------
// One CTA (k / 8 threads) per row, MiscSample's op order: s = x + r (fp32), r_out = bf16(s),
// rstd = rsqrtf(sum(s^2) / k + eps), y = bf16((s * rstd) * (w + 1)); then MXFP8 of y.

// sum(s^2) of a row whose 16-byte vector i is thread i's (ss = its 8 squares summed in order), the same value in every
// thread. With a residual: warp sums, then the sum of the warp sums (as the fused add+norm always did). Without one:
// q36k::misc::rmsnorm's canonical order (misc.cu row_sum: for each lane l, the partials of vectors 32 j + l as a
// pairwise tree over j from the highest bit down, then the warp xor tree over l), so that y and its MXFP8 are bitwise
// q36k::misc::rmsnorm + q36k::gemm::quant_mxfp8 (the MTP fc output norm). red: blockDim.x floats, not read by any
// thread when the call starts.
__device__ __forceinline__ float norm_row_sum(float ss, bool canonical, float* red) {
  const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
  if (canonical) {
    red[threadIdx.x] = ss;
    uint32_t span = 1;
    while (span < nwarps) span <<= 1;
    for (uint32_t h = span >> 1; h > 0; h >>= 1) {
      __syncthreads();
      if (warp < h && warp + h < nwarps) red[threadIdx.x] += red[threadIdx.x + 32 * h];
    }
    __syncthreads();
    return q36k::warp_sum(red[lane]);
  }
  ss = q36k::warp_sum(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  return q36k::warp_sum(lane < nwarps ? red[lane] : 0.f);
}

struct NormParams {
  uint8_t* q;
  uint8_t* sf;
  __nv_bfloat16* y;         // optional bf16 normalized output
  __nv_bfloat16* residual;  // optional, in: r, out: bf16(x + r)
  const __nv_bfloat16* x;
  const __nv_bfloat16* w;
  float eps;
  uint32_t m, k, pad_rows;
};

// PDL rider (common/pdl.cuh): the residual row (last written by the previous layer's combine / the embedding / the
// MTP fc, at least two launches back: the mixer's GEMMs come in between) and the norm weights are loaded before
// griddepcontrol.wait; the mixer output x after it.
template <SfLayout L>
__global__ void __launch_bounds__(1024) add_rmsnorm_quant_kernel(NormParams p) {
  if (blockIdx.x >= p.m) {  // the extra CTA zeroes the scale padding
    q36k::pdl_wait_trigger();
    zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    return;
  }
  const uint32_t row = blockIdx.x, col8 = threadIdx.x;
  const size_t off = static_cast<size_t>(row) * p.k + col8 * 8;
  const uint4 wr = *reinterpret_cast<const uint4*>(p.w + col8 * 8);
  uint4 rr = make_uint4(0, 0, 0, 0);
  if (p.residual) rr = __ldcg(reinterpret_cast<const uint4*>(p.residual + off));
  q36k::pdl_wait_trigger();
  float s[8];
  {
    const uint4 xr = *reinterpret_cast<const uint4*>(p.x + off);
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xr);
    if (p.residual) {
      const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rr);
      uint4 out;
      __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s[i] = __bfloat162float(xb[i]) + __bfloat162float(rb[i]);
        ob[i] = __float2bfloat16(s[i]);
      }
      *reinterpret_cast<uint4*>(p.residual + off) = out;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) s[i] = __bfloat162float(xb[i]);
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += s[i] * s[i];
  __shared__ float red[1024];
  const float rstd = rsqrtf(norm_row_sum(ss, !p.residual, red) / static_cast<float>(p.k) + p.eps);
  const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wr);
  float v[8];
  uint4 yo;
  __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(&yo);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    yb[i] = __float2bfloat16((s[i] * rstd) * (__bfloat162float(wb[i]) + 1.0f));
    v[i] = __bfloat162float(yb[i]);
  }
  if (p.y) *reinterpret_cast<uint4*>(p.y + off) = yo;
  quant8_store<L>(v, true, p.q, p.sf, row, col8, p.k);
}

// Large-m variant (k == 2048, prefill / mixed-step rows). The one-row-per-CTA kernel keeps 32 B per thread in flight
// and runs each CTA's load -> reduce -> store phases back to back (~23% of HBM at m = 3.6K in isolation, ncu). Here
// kNormRingCtas CTAs per SM walk contiguous row ranges with a kNormRingStages-deep cp.async ring of (x, residual)
// rows: each thread copies its own 16-byte chunks and reads back only what it copied itself (cp.async.wait_group
// orders it; no barrier). The residual rows of the prologue are copied before griddepcontrol.wait (written two
// launches back; cp.async.cg goes through L2). Per-row math and reduction order are add_rmsnorm_quant_kernel's
// (thread -> column mapping, warp sums, the cross-warp sum): bitwise identical outputs.
constexpr int kNormRingStages = 2;
constexpr int kNormRingCtas = 4;
template <SfLayout L>
__global__ void __launch_bounds__(256, kNormRingCtas) add_rmsnorm_quant_ring_kernel(NormParams p, uint32_t ctas) {
  constexpr int S = kNormRingStages;
  if (blockIdx.x >= ctas) {  // the extra CTA zeroes the scale padding
    q36k::pdl_wait_trigger();
    zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    return;
  }
  __shared__ uint4 xs[S][256], rs[S][256];
  __shared__ float red[256];
  const uint32_t col8 = threadIdx.x;
  const uint32_t r0 = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x) * p.m / ctas);
  const uint32_t n = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x + 1) * p.m / ctas) - r0;
  const uint4 wr = *reinterpret_cast<const uint4*>(p.w + col8 * 8);
  const auto off = [&](uint32_t i) { return static_cast<size_t>(r0 + i) * p.k + col8 * 8; };
  // Before the wait: the residual rows of the prologue (written two launches back; cp.async.cg = L2).
  if (p.residual)
    for (uint32_t i = 0; i < S - 1 && i < n; ++i) cp_async16(q36k::smem_u32(&rs[i % S][col8]), p.residual + off(i));
  q36k::pdl_wait_trigger();
#pragma unroll
  for (uint32_t i = 0; i < S - 1; ++i) {
    if (i < n) cp_async16(q36k::smem_u32(&xs[i % S][col8]), p.x + off(i));
    cp_async_commit();
  }
  const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wr);
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t j = i + S - 1;
    if (j < n) {
      if (p.residual) cp_async16(q36k::smem_u32(&rs[j % S][col8]), p.residual + off(j));
      cp_async16(q36k::smem_u32(&xs[j % S][col8]), p.x + off(j));
    }
    cp_async_commit();
    cp_async_wait<S - 1>();
    float s[8];
    {
      const uint4 xr = xs[i % S][col8];
      const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xr);
      if (p.residual) {
        const uint4 rr = rs[i % S][col8];
        const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rr);
        uint4 out;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          s[e] = __bfloat162float(xb[e]) + __bfloat162float(rb[e]);
          ob[e] = __float2bfloat16(s[e]);
        }
        *reinterpret_cast<uint4*>(p.residual + off(i)) = out;
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) s[e] = __bfloat162float(xb[e]);
      }
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += s[e] * s[e];
    __syncthreads();  // red of the previous row has been read
    const float rstd = rsqrtf(norm_row_sum(ss, !p.residual, red) / static_cast<float>(p.k) + p.eps);
    float v[8];
    uint4 yo;
    __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(&yo);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      yb[e] = __float2bfloat16((s[e] * rstd) * (__bfloat162float(wb[e]) + 1.0f));
      v[e] = __bfloat162float(yb[e]);
    }
    if (p.y) *reinterpret_cast<uint4*>(p.y + off(i)) = yo;
    quant8_store<L>(v, true, p.q, p.sf, r0 + i, col8, p.k);
  }
}

// ---- MoE finalize + shared-expert combine + add + Gemma RMSNorm (+ quant) -------------------------------------------
// One CTA (k / 8 threads) per row. Same op order as trtllm finalize (fp32 sum over top-k in
// expanded order of w * row, rounded to bf16) followed by misc's shared_combine_add_rmsnorm
// (sigmoid(bf16(x . w_gate)), m = routed + sg * shared, s = m + r, r_out = bf16(s), y = norm(s)),
// then MXFP8 of bf16(y) as add_rmsnorm_quant_kernel.
struct CombineParams {
  uint8_t* q;  // nullptr: no quantization
  uint8_t* sf;
  __nv_bfloat16* y;  // optional bf16 normalized output
  __nv_bfloat16* residual;
  MoeCombineSrc src;
  const __nv_bfloat16* w;
  float eps;
  uint32_t m, k, pad_rows;
};

// Sum over the CTA (blockDim.x <= 1024, multiple of 32); `red` holds >= 32 floats.
__device__ __forceinline__ float cta_sum(float v, float* red) {
  v = q36k::warp_sum(v);
  const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
  __syncthreads();  // red may still be read by a previous call
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float t = lane < nwarps ? red[lane] : 0.f;
  return q36k::warp_sum(t);
}

__device__ __forceinline__ void unpack8f(const uint4& raw, float (&v)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

// Shared-expert gate of a row: sigmoid(bf16(x . w_gate)) (CTA reduction).
__device__ __forceinline__ float combine_gate(const uint4& x_raw, const uint4& wg_raw, float* red) {
  float a[8], b[8];
  unpack8f(x_raw, a);
  unpack8f(wg_raw, b);
  float d = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) d = fmaf(a[i], b[i], d);
  const float g = q36k::bf16_round(cta_sum(d, red));
  return 1.0f / (1.0f + expf(-g));
}

// Rest of a row once its data is in registers: routed sum (rows[j] for pi[j] >= 0, in expanded order), shared add,
// residual add and store, norm, optional bf16 y, optional MXFP8.
template <SfLayout L, bool Q, int kMaxTopK>
__device__ __forceinline__ void combine_finish(const CombineParams& p, uint32_t row, uint32_t col8, size_t off,
                                               float sg, const int32_t (&pi)[kMaxTopK], const float (&wt)[kMaxTopK],
                                               const uint4 (&rows)[kMaxTopK], const uint4& sh_raw, const uint4& r_raw,
                                               const uint4& wn_raw, float* red) {
  float b[8];
  unpack8f(sh_raw, b);
  // routed: weighted sum of the token's FC2 rows in expanded order (trtllm finalize)
  float acc[8] = {};
#pragma unroll
  for (int j = 0; j < kMaxTopK; ++j) {
    if (pi[j] < 0) continue;
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&rows[j]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(h[i]);
      acc[2 * i] += wt[j] * f.x;
      acc[2 * i + 1] += wt[j] * f.y;
    }
  }
  float v[8];
  {
    const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&r_raw);
    uint4 out;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float routed = q36k::bf16_round(acc[i]);
      v[i] = routed + sg * b[i];
      v[i] += __bfloat162float(rb[i]);
      ob[i] = __float2bfloat16(v[i]);
    }
    *reinterpret_cast<uint4*>(p.residual + off) = out;
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += v[i] * v[i];
  const float rstd = rsqrtf(cta_sum(ss, red) / static_cast<float>(p.k) + p.eps);
  unpack8f(wn_raw, b);
  uint4 yo;
  __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(&yo);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    yb[i] = __float2bfloat16((v[i] * rstd) * (b[i] + 1.0f));
    v[i] = __bfloat162float(yb[i]);
  }
  if (p.y) *reinterpret_cast<uint4*>(p.y + off) = yo;
  if constexpr (Q) quant8_store<L>(v, true, p.q, p.sf, row, col8, p.k);
}

// PDL rider (common/pdl.cuh, "two launches back"): the routing entries (router / routing kernel), the MoE input x
// (post-mixer norm) and the residual are written at least two launches before this kernel (FC1 and FC2 come in
// between), so they are loaded and the shared-expert gate (x . w_gate, a CTA reduction) is computed before
// griddepcontrol.wait, overlapping FC2. After the wait only the FC2 rows (a folded shared expert's too: the last
// expanded entry of the row, its index known early) and the side stream's shared-expert row remain: one memory
// round trip.
template <SfLayout L, bool Q>
__global__ void __launch_bounds__(512) moe_combine_norm_kernel(CombineParams p) {
  const MoeCombineSrc& s = p.src;
  const uint32_t row = blockIdx.x, col8 = threadIdx.x;
  const uint4 wg_raw = *reinterpret_cast<const uint4*>(s.w_gate + col8 * 8);
  const uint4 wn_raw = *reinterpret_cast<const uint4*>(p.w + col8 * 8);
  if (blockIdx.x >= p.m) {  // the extra CTA zeroes the scale padding
    q36k::pdl_wait_trigger();
    if constexpr (Q) zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    return;
  }
  __shared__ float red[32];
  const size_t off = static_cast<size_t>(row) * p.k + col8 * 8;
  // Before the wait (L2 loads, common/pdl.cuh): routing entries (top_k <= kMaxTopK), x, residual, the gate.
  constexpr int kMaxTopK = 8;
  const uint32_t stride = s.top_k + (s.shared ? 0u : 1u);
  int32_t pi[kMaxTopK];
  float wt[kMaxTopK];
#pragma unroll
  for (int j = 0; j < kMaxTopK; ++j) {
    pi[j] = -1;
    if (static_cast<uint32_t>(j) < s.top_k) {
      const uint32_t e = row * stride + j;
      pi[j] = __ldcg(s.exp2perm + e);
      wt[j] = __bfloat162float(__ldcg(s.expw + e));
    }
  }
  const int32_t psh = s.shared ? -1 : __ldcg(s.exp2perm + row * stride + s.top_k);
  const uint4 x_raw = __ldcg(reinterpret_cast<const uint4*>(s.x + off));
  const uint4 r_raw = __ldcg(reinterpret_cast<const uint4*>(p.residual + off));
  const float sg = combine_gate(x_raw, wg_raw, red);
  q36k::pdl_wait_trigger();
  // FC2 rows of the row (and its shared-expert row), all in flight together.
  uint4 rows[kMaxTopK];
#pragma unroll
  for (int j = 0; j < kMaxTopK; ++j)
    if (pi[j] >= 0) rows[j] = *reinterpret_cast<const uint4*>(s.fc2 + static_cast<size_t>(pi[j]) * p.k + col8 * 8);
  const uint4 sh_raw =
      *reinterpret_cast<const uint4*>(s.shared ? s.shared + off : s.fc2 + static_cast<size_t>(psh) * p.k + col8 * 8);
  combine_finish<L, Q, kMaxTopK>(p, row, col8, off, sg, pi, wt, rows, sh_raw, r_raw, wn_raw, red);
}

// ---- Large-m combine: persistent CTAs with a cp.async ring ----------------------------------------------------------
// At prefill / mixed-step m the one-row-per-CTA kernel is latency bound: 81 registers allow 2 CTAs (16 warps) per SM,
// ~73 KB in flight, and each CTA runs its load -> reduce -> store phases back to back (~41% of HBM at m = 3.6K, ncu).
// Here kCbCtas CTAs per SM (k / 8 = 256 threads each) walk contiguous row ranges; the rows in flight per SM bound the
// bandwidth (1 CTA per SM runs at half the speed of 2), so the ring holds only the FC2 rows (32 KB per row) and
// 3 CTAs fit per SM. Before griddepcontrol.wait (all written two launches back, L2 loads) a CTA stages its routing
// entries in shared memory, loads its first residual row and computes the shared-expert gates of all its rows
// (x . w_gate, x rows loaded 4 at a time with the next 4 in flight; per-row warp sums, then one barrier per 32 rows
// for the cross-warp sums). After the wait each thread copies its own 16-byte column chunk of a row's FC2 rows with
// cp.async.cg into a kCbStages-deep ring, one row ahead, and reads back only what it copied itself
// (cp.async.wait_group orders it; no barrier); the same row's shared-expert row and residual go to registers (plain
// loads issued with the copies). One CTA reduction (the norm) per row remains after the wait. The per-row math and
// reduction order are moe_combine_norm_kernel's (combine_gate's dot, warp sums and cross-warp sum; combine_finish;
// same thread -> column mapping): bitwise identical outputs. Tried on VR200 (runs/GlueMixed): the gates after the
// wait under the first two rows' copies with row i + 2 issued after row i, 1.05..1.24x slower per call.
constexpr int kCbTopK = 8;  // routed entries per row (top_k <= kCbTopK); ring chunks per row
constexpr int kCbStages = 2;
constexpr int kCbCtas = 3;       // CTAs per SM (shared memory: 3 x ~69 KB)
constexpr uint32_t kCbK = 2048;  // hidden size of this path (k / 8 threads)
constexpr uint32_t kCbThreads = kCbK / 8;
constexpr uint32_t kCbWarps = kCbThreads / 32;
constexpr uint32_t kCbMaxRows = 64;  // rows per CTA (routing entries and gates staged in shared memory)
constexpr uint32_t kCbMaxStride = kCbTopK + 1;
constexpr uint32_t kCbGateRows = 32;  // rows per cross-warp gate reduction round
struct CbSmem {
  uint4 d[kCbStages][kCbTopK][kCbThreads];
  int32_t pi[kCbMaxRows * kCbMaxStride];
  __nv_bfloat16 wt[kCbMaxRows * kCbMaxStride];
  float sg[kCbMaxRows];
  float gred[kCbGateRows][kCbWarps];
  float red[32];
};

template <SfLayout L, bool Q>
__global__ void __launch_bounds__(kCbThreads, kCbCtas) moe_combine_norm_ring_kernel(CombineParams p, uint32_t ctas) {
  constexpr int S = kCbStages;
  static_assert(S == 2, "the register-held shared / residual rows are one row ahead");
  extern __shared__ __align__(16) unsigned char cb_raw[];
  CbSmem& sm = *reinterpret_cast<CbSmem*>(cb_raw);
  const MoeCombineSrc& s = p.src;
  const uint32_t col8 = threadIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint4 wg_raw = *reinterpret_cast<const uint4*>(s.w_gate + col8 * 8);
  const uint4 wn_raw = *reinterpret_cast<const uint4*>(p.w + col8 * 8);
  if (blockIdx.x >= ctas) {  // the extra CTA zeroes the scale padding
    q36k::pdl_wait_trigger();
    if constexpr (Q) zero_pad_sf<L>(p.sf, p.m, p.k, p.pad_rows, threadIdx.x, blockDim.x);
    return;
  }
  const uint32_t r0 = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x) * p.m / ctas);
  const uint32_t n = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x + 1) * p.m / ctas) - r0;
  const uint32_t stride = s.top_k + (s.shared ? 0u : 1u);
  const uint32_t base = q36k::smem_u32(&sm.d[0][0][col8]);
  constexpr uint32_t kChunkBytes = kCbThreads * 16, kStageBytes = kCbTopK * kChunkBytes;
  const auto off = [&](uint32_t i) { return static_cast<size_t>(r0 + i) * kCbK + col8 * 8; };
  const auto ld = [](const __nv_bfloat16* ptr) { return __ldcg(reinterpret_cast<const uint4*>(ptr)); };
  // Before the wait (L2 loads): the first residual row, this CTA's routing entries and its rows' gates.
  constexpr uint32_t kU = 4;  // x rows per gate batch
  static_assert(kCbGateRows % kU == 0, "gate batches stay inside a reduction round");
  uint4 xr[kU];
  const auto load_x = [&](uint32_t i) {
#pragma unroll
    for (uint32_t u = 0; u < kU; ++u)
      if (i + u < n) xr[u] = ld(s.x + off(i + u));
  };
  uint4 res_n = make_uint4(0, 0, 0, 0), sh_n = res_n;
  if (n > 0) res_n = ld(p.residual + off(0));
  load_x(0);
  for (uint32_t i = threadIdx.x; i < n * stride; i += kCbThreads) {
    sm.pi[i] = __ldcg(s.exp2perm + r0 * stride + i);
    sm.wt[i] = __ldcg(s.expw + r0 * stride + i);
  }
  {
    float b[8];
    unpack8f(wg_raw, b);
    for (uint32_t g0 = 0; g0 < n; g0 += kCbGateRows) {
      const uint32_t gn = min(kCbGateRows, n - g0);
      for (uint32_t i = 0; i < gn; i += kU) {
        uint4 cur[kU];
#pragma unroll
        for (uint32_t u = 0; u < kU; ++u) cur[u] = xr[u];
        load_x(g0 + i + kU);
#pragma unroll
        for (uint32_t u = 0; u < kU; ++u) {
          if (i + u >= gn) break;
          float a[8];
          unpack8f(cur[u], a);
          float d = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) d = fmaf(a[e], b[e], d);
          d = q36k::warp_sum(d);
          if (lane == 0) sm.gred[i + u][warp] = d;
        }
      }
      __syncthreads();
      for (uint32_t i = warp; i < gn; i += kCbWarps) {
        const float g = q36k::bf16_round(q36k::warp_sum(lane < kCbWarps ? sm.gred[i][lane] : 0.f));
        if (lane == 0) sm.sg[g0 + i] = 1.0f / (1.0f + expf(-g));
      }
      __syncthreads();  // gred is reused by the next round; sg is read after the loop
    }
  }
  q36k::pdl_wait_trigger();
  __syncthreads();
  // Row i's FC2 rows into ring slot i % S; its shared-expert row into sh_n.
  const auto issue = [&](uint32_t i) {
    const uint32_t st = base + (i % S) * kStageBytes;
#pragma unroll
    for (int j = 0; j < kCbTopK; ++j) {
      const int32_t pj = static_cast<uint32_t>(j) < s.top_k ? sm.pi[i * stride + j] : -1;
      if (pj >= 0) cp_async16(st + j * kChunkBytes, s.fc2 + static_cast<size_t>(pj) * kCbK + col8 * 8);
    }
    sh_n = ld(s.shared ? s.shared + off(i) : s.fc2 + static_cast<size_t>(sm.pi[i * stride + s.top_k]) * kCbK + col8 * 8);
  };
  if (n > 0) issue(0);
  cp_async_commit();
  for (uint32_t i = 0; i < n; ++i) {
    const uint4 sh_raw = sh_n, r_raw = res_n;
    // The ring slot of row i + 1 held row i - 1, which this thread finished with.
    if (i + 1 < n) {
      issue(i + 1);
      res_n = ld(p.residual + off(i + 1));
    }
    cp_async_commit();
    cp_async_wait<S - 1>();  // row i's copies (this thread's) have landed
    const uint4(&d)[kCbTopK][kCbThreads] = sm.d[i % S];
    int32_t pi[kCbTopK];
    float wt[kCbTopK];
    uint4 rows[kCbTopK];
#pragma unroll
    for (int j = 0; j < kCbTopK; ++j) {
      pi[j] = -1;
      if (static_cast<uint32_t>(j) < s.top_k) {
        pi[j] = sm.pi[i * stride + j];
        wt[j] = __bfloat162float(sm.wt[i * stride + j]);
      }
      if (pi[j] >= 0) rows[j] = d[j][col8];
    }
    combine_finish<L, Q, kCbTopK>(p, r0 + i, col8, off(i), sm.sg[i], pi, wt, rows, sh_raw, r_raw, wn_raw, sm.red);
  }
}

// ---- Instantiations (the variants the launchers dispatch) -----------------------------------------------------------

// Weight preparation: R128c4 scales, rows in shuffled / natural / gated-interleave order.
template __global__ void quant_kernel<SfLayout::R128c4, Map::Identity>(Params);
template __global__ void quant_kernel<SfLayout::R128c4, Map::Shuffle>(Params);
template __global__ void quant_kernel<SfLayout::R128c4, Map::W13>(Params);

// Activations: every scale layout, U = 1 / 4 loads per thread, the three sources.
#define Q36K_ACT_QUANT(L)                                                                \
  template __global__ void act_quant_kernel<L, 1, SrcBf16>(ActParams, SrcBf16);         \
  template __global__ void act_quant_kernel<L, 4, SrcBf16>(ActParams, SrcBf16);         \
  template __global__ void act_quant_kernel<L, 1, SrcSiluMul>(ActParams, SrcSiluMul);   \
  template __global__ void act_quant_kernel<L, 4, SrcSiluMul>(ActParams, SrcSiluMul);   \
  template __global__ void act_quant_kernel<L, 1, SrcAttnGate>(ActParams, SrcAttnGate); \
  template __global__ void act_quant_kernel<L, 4, SrcAttnGate>(ActParams, SrcAttnGate); \
  template __global__ void add_rmsnorm_quant_kernel<L>(NormParams);                     \
  template __global__ void add_rmsnorm_quant_ring_kernel<L>(NormParams, uint32_t);      \
  template __global__ void moe_combine_norm_kernel<L, true>(CombineParams);             \
  template __global__ void moe_combine_norm_ring_kernel<L, true>(CombineParams, uint32_t);
Q36K_ACT_QUANT(SfLayout::Linear)
Q36K_ACT_QUANT(SfLayout::R8c4)
Q36K_ACT_QUANT(SfLayout::R128c4)
#undef Q36K_ACT_QUANT
// Combine without quantization (bf16 output only).
template __global__ void moe_combine_norm_kernel<SfLayout::Linear, false>(CombineParams);
template __global__ void moe_combine_norm_ring_kernel<SfLayout::Linear, false>(CombineParams, uint32_t);

}  // namespace
}  // namespace q36k::mxfp8
