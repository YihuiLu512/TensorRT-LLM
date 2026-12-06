// NVFP4 small-M GEMM for the MTP draft lm_head (draft-only precision) (launched by crates/q36k/src/gemm/nvfp4.rs).
//
// Weights (prepared at load from the BF16 lm_head): e2m1 elements, an e4m3 scale per 16 consecutive K elements of a
// row and an fp32 scale per row (row amax / (6 * 448), so every block scale fits e4m3 with full precision), stored in
// mma.sync fragment order: per 16-row block and 64-wide K chunk 512 bytes of elements, lane L's 16 bytes = its A
// fragments of the chunk's four m16n8k16 K steps (one 32-bit word per step: bytes (row g, k 2t..2t+1), (row g+8,
// k 2t..), (row g, k 2t+8..), (row g+8, k 2t+8..), g = L / 4, t = L % 4, low nibble first), and 64 bytes of scales
// (g-major: per K step the scales of rows g and g + 8).
//
// Kernel (memory bound: M <= 32 tokens against a 248320 x 2048 matrix):
//  - persistent grid, one CTA of 16 warps per SM; the activations (bf16, converted to f16 with saturation) are
//    staged once per CTA in shared memory in B fragment order (two conflict-free 16-byte loads per 8 tokens and chunk);
//  - S consecutive warps form a group that owns one 16-row block at a time, each warp a K slice of K / S; groups
//    stride over the row blocks; S in {1, 2, 4} is chosen per launch so the last round is fullest;
//  - each warp streams its weight chunks through its own ring of shared-memory stages (as many as fit next to the
//    activations): lane 0 fills a stage (kStageChunks chunks: one bulk copy of elements, one of scales, L2
//    evict-first) on the stage's mbarrier and refills it as soon as the warp consumed it; no producer warp, no
//    cross-warp ordering. The stage size sets the streaming rate (4.5 KB stages ~12.4 TB/s marginal at M <= 8,
//    2.3 KB ~10% slower, 1.2 KB ~25% slower; runs/draft-head2);
//  - PDL: one stage per warp is filled before griddepcontrol.wait (weights are constant), the rest only after the
//    activation loads are issued: a deeper prefill queues the activation loads (the post-wait critical path) behind
//    tens of MB of weight misses;
//  - dequantization in registers (cvt e2m1x2 -> f16x2, exact; times the e4m3 block scale, exact in f16: <= 5
//    significant bits, range [2^-10, 2688]), mma.sync m16n8k16 f16 with fp32 accumulation, weight rows as the MMA M
//    side;
//  - the S partial tiles are added in slice order through shared memory, scaled by the row scale and rounded once
//    to bf16. Deterministic. The summation order is a function of the K split only (the register-pipelined kernel
//    this replaced gives bitwise-equal logits for the same split, e.g. always at M <= 8).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

#include "../common/pdl.cuh"
#include "mxfp8.h"

namespace {

constexpr int kChunkK = 64;        // K elements per chunk
constexpr int kChunkBytes = 512;   // 16 rows x 64 e2m1
constexpr int kChunkSfBytes = 64;  // 16 rows x 4 e4m3
constexpr int kWarps = 16;
constexpr int kThreads = 32 * kWarps;
constexpr int kPrefillStages = 1;  // ring stages per warp filled before the PDL wait (see the kernel)

struct Params {
  __nv_bfloat16* y;
  int64_t ldy;
  const __nv_bfloat16* x;
  int64_t ldx;
  const uint8_t* wq;
  const uint8_t* wsf;
  const float* rs;
  int32_t m, nrb, kc;  // tokens, 16-row blocks, K chunks
  int32_t stages;      // ring stages per warp
};

__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
// 4 bytes of e2m1 pairs -> 4 f16x2 (low nibble -> low half).
__device__ __forceinline__ void e2m1x8_to_h2(uint32_t w, uint32_t (&o)[4]) {
  asm("{ .reg .b8 a, b, c, d;\n mov.b32 {a, b, c, d}, %4;\n"
      " cvt.rn.f16x2.e2m1x2 %0, a;\n cvt.rn.f16x2.e2m1x2 %1, b;\n"
      " cvt.rn.f16x2.e2m1x2 %2, c;\n cvt.rn.f16x2.e2m1x2 %3, d;}"
      : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3])
      : "r"(w));
}
// Low two bytes of e4m3 -> f16x2 (byte 0 -> low half).
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t w) {
  uint32_t o;
  asm("{ .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(o) : "r"(w));
  return o;
}
__device__ __forceinline__ __half2 u2h(uint32_t v) { return *reinterpret_cast<__half2*>(&v); }
__device__ __forceinline__ uint32_t h2u(__half2 v) { return *reinterpret_cast<uint32_t*>(&v); }
__device__ __forceinline__ uint32_t f2_to_h2_sat(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.satfinite.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

// Shared memory: activations [NT][kc][2][32 lanes][16 B], the split-K partials [2][groups][S - 1][32][NT] float4,
// the rings [warps][stages][kStageBytes] (per stage: elements, then scales), the ring mbarriers [warps][stages].
__host__ __device__ constexpr uint32_t x_bytes(int nt, int kc) { return static_cast<uint32_t>(nt) * kc * 2 * 32 * 16; }
__host__ __device__ constexpr uint32_t red_bytes(int nt, int s) {
  return s > 1 ? 2u * (kWarps / s) * (s - 1) * 32 * nt * 16 : 0u;
}
__host__ __device__ constexpr uint32_t ring_offset(int nt, int s, int kc) { return x_bytes(nt, kc) + red_bytes(nt, s); }
__host__ __device__ constexpr int stage_bytes(int c) { return c * (kChunkBytes + kChunkSfBytes); }

template <int NT, int S, int kStageChunks>
__global__ void __launch_bounds__(kThreads, 1) nvfp4_head_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int kStageBytes = stage_bytes(kStageChunks);
  constexpr int kG = kWarps / S;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int grp = warp / S, ks = warp % S;
  const int cps = p.kc / S;            // chunks per K slice (a multiple of kStageChunks)
  const int spu = cps / kStageChunks;  // ring stages per row block
  const int ngroups = static_cast<int>(gridDim.x) * kG;
  const int rb0 = static_cast<int>(blockIdx.x) * kG + grp;
  const int nunits = rb0 < p.nrb ? (p.nrb - 1 - rb0) / ngroups + 1 : 0;
  const int nst = nunits * spu;  // stages this warp streams
  const int nring = p.stages;
  const uint32_t ring = q36k::smem_u32(smem) + ring_offset(NT, S, p.kc) + warp * nring * kStageBytes;
  const uint32_t bars =
      q36k::smem_u32(smem) + ring_offset(NT, S, p.kc) + kWarps * nring * kStageBytes + warp * nring * 8;

  // Lane 0 fills the ring in stream order: stage f goes to slot f % nring; it covers kStageChunks chunks of the
  // warp's K slice of row block rb0 + (f / spu) * ngroups (elements and scales are each contiguous).
  int fslot = 0, fq = 0, nfill = 0;
  int64_t fc = static_cast<int64_t>(rb0) * p.kc + ks * cps;  // first chunk of the next stage
  uint64_t pol = 0;
  auto fill = [&]() {
    const uint32_t dst = ring + fslot * kStageBytes, bar = bars + fslot * 8;
    q36k::mbar_arrive_tx(bar, kStageBytes);
    q36k::bulk_load(dst, p.wq + fc * kChunkBytes, kStageChunks * kChunkBytes, bar, pol);
    q36k::bulk_load(dst + kStageChunks * kChunkBytes, p.wsf + fc * kChunkSfBytes, kStageChunks * kChunkSfBytes, bar,
                    pol);
    ++nfill;
    if (++fslot == nring) fslot = 0;
    if (++fq == spu) {
      fq = 0;
      fc += static_cast<int64_t>(ngroups) * p.kc - (spu - 1) * kStageChunks;
    } else {
      fc += kStageChunks;
    }
  };
  if (lane == 0) {
    pol = q36k::evict_first_policy();
    for (int s = 0; s < nring; ++s) q36k::mbar_init(bars + s * 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    while (nfill < kPrefillStages && nfill < nring && nfill < nst) fill();
  }
  __syncwarp();

  q36k::pdl_wait();
  // Stage the activations: word (nt, c, h, lane, w) = tokens nt * 8 + g, k = 64 c + 16 (2 h + w / 2) + 8 (w % 2) + 2t.
  // Thread: one (h, lane, w) position, chunks c = j0, j0 + kJStep, ...; all loads of a round are issued before the
  // stores (one L2 round trip per round: one round for K <= 2048 at M <= 16).
  {
    static_assert(kThreads % 256 == 0, "staging: whole 256-word chunk halves per thread row");
    constexpr int kJStep = kThreads / 256;
    constexpr int kPer = (NT <= 2 ? 32 : 16) / kJStep;  // chunks per thread and round (<= 32 loads in flight)
    uint32_t* xs = reinterpret_cast<uint32_t*>(smem);
    const int r = static_cast<int>(threadIdx.x) & 255, j0 = static_cast<int>(threadIdx.x) >> 8;
    const int w = r & 3, l = (r >> 2) & 31, h = r >> 7;
    const int koff = 16 * (2 * h + w / 2) + 8 * (w & 1) + 2 * (l & 3);
    for (int c0 = j0; c0 < p.kc; c0 += kJStep * kPer) {
      uint32_t v[NT][kPer];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int n = nt * 8 + l / 4;
        const uint32_t* src =
            reinterpret_cast<const uint32_t*>(p.x + static_cast<int64_t>(n < p.m ? n : 0) * p.ldx + koff);
#pragma unroll
        for (int b = 0; b < kPer; ++b) {
          const int c = c0 + b * kJStep;
          v[nt][b] = n < p.m && c < p.kc ? src[c * (kChunkK / 2)] : 0u;
        }
      }
      if (c0 == j0 && lane == 0)  // the rest of the ring, queued behind the activation loads
        while (nfill < nring && nfill < nst) fill();
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int b = 0; b < kPer; ++b) {
          const int c = c0 + b * kJStep;
          if (c < p.kc) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v[nt][b]));
            xs[(nt * p.kc + c) * 256 + r] = f2_to_h2_sat(f.x, f.y);
          }
        }
      }
    }
  }
  __syncthreads();
  q36k::pdl_trigger();

  const uint32_t xs0 = q36k::smem_u32(smem) + lane * 16;
  float4* red = reinterpret_cast<float4*>(smem + x_bytes(NT, p.kc));
  const int g = lane / 4, t = lane % 4;

  int slot = 0;
  uint32_t phase = 0;
#pragma unroll 1
  for (int u = 0; u < nunits; ++u) {
    const int rb = rb0 + u * ngroups;
    const int r0 = rb * 16 + g;
    const float rs0 = __ldg(p.rs + r0), rs1 = __ldg(p.rs + r0 + 8);  // early: off the epilogue's path
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll 1
    for (int q = 0; q < spu; ++q) {
      const uint32_t st = ring + slot * kStageBytes;
      q36k::mbar_wait(bars + slot * 8, phase);
#pragma unroll
      for (int j = 0; j < kStageChunks; ++j) {
        const uint4 wv = lds128(st + j * kChunkBytes + lane * 16);
        const uint2 sv = lds64(st + kStageChunks * kChunkBytes + j * kChunkSfBytes + g * 8);
        const int c = ks * cps + q * kStageChunks + j;
        uint4 xv[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const uint32_t a = xs0 + static_cast<uint32_t>((nt * p.kc + c) * 2) * 512;
          xv[nt][0] = lds128(a);
          xv[nt][1] = lds128(a + 512);
        }
        const uint32_t wk[4] = {wv.x, wv.y, wv.z, wv.w};
        const uint32_t sk[2] = {sv.x, sv.y};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          // {s_g, s_g8}; the broadcasts fold into HMUL2 operand selects (no PRMT).
          const __half2 hs = u2h(e4m3x2_to_h2(sk[s / 2] >> (16 * (s & 1))));
          const __half2 s0 = __low2half2(hs), s1 = __high2half2(hs);
          uint32_t a[4];
          e2m1x8_to_h2(wk[s], a);
          const uint32_t a0 = h2u(__hmul2(u2h(a[0]), s0)), a1 = h2u(__hmul2(u2h(a[1]), s1));
          const uint32_t a2 = h2u(__hmul2(u2h(a[2]), s0)), a3 = h2u(__hmul2(u2h(a[3]), s1));
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const uint4& xq = xv[nt][s / 2];
            const uint32_t b0 = (s & 1) ? xq.z : xq.x, b1 = (s & 1) ? xq.w : xq.y;
            q36k::mma_f16(acc[nt], a0, a1, a2, a3, b0, b1);
          }
        }
      }
      // Every lane has read the stage: refill its slot.
      __syncwarp();
      if (lane == 0 && nfill < nst) fill();
      if (++slot == nring) slot = 0, phase ^= 1;
    }
    if constexpr (S > 1) {
      float4* sl = red + ((u & 1) * kG + grp) * (S - 1) * 32 * NT;
      if (ks > 0) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
          sl[((ks - 1) * 32 + lane) * NT + nt] = make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
      }
      q36k::bar_sync(grp + 1, 32 * S);
      if (ks > 0) continue;
#pragma unroll
      for (int r = 0; r < S - 1; ++r) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const float4 v = sl[(r * 32 + lane) * NT + nt];
          acc[nt][0] += v.x;
          acc[nt][1] += v.y;
          acc[nt][2] += v.z;
          acc[nt][3] += v.w;
        }
      }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int n0 = nt * 8 + 2 * t;
      if (n0 < p.m) {
        p.y[static_cast<int64_t>(n0) * p.ldy + r0] = __float2bfloat16(acc[nt][0] * rs0);
        p.y[static_cast<int64_t>(n0) * p.ldy + r0 + 8] = __float2bfloat16(acc[nt][2] * rs1);
      }
      if (n0 + 1 < p.m) {
        p.y[static_cast<int64_t>(n0 + 1) * p.ldy + r0] = __float2bfloat16(acc[nt][1] * rs0);
        p.y[static_cast<int64_t>(n0 + 1) * p.ldy + r0 + 8] = __float2bfloat16(acc[nt][3] * rs1);
      }
    }
  }
}

#define Q36K_NVFP4_HEAD(NT)                                                               \
  template __global__ void nvfp4_head_kernel<NT, 1, 4>(const __grid_constant__ Params); \
  template __global__ void nvfp4_head_kernel<NT, 1, 8>(const __grid_constant__ Params); \
  template __global__ void nvfp4_head_kernel<NT, 2, 4>(const __grid_constant__ Params); \
  template __global__ void nvfp4_head_kernel<NT, 2, 8>(const __grid_constant__ Params); \
  template __global__ void nvfp4_head_kernel<NT, 4, 4>(const __grid_constant__ Params); \
  template __global__ void nvfp4_head_kernel<NT, 4, 8>(const __grid_constant__ Params);
Q36K_NVFP4_HEAD(1)
Q36K_NVFP4_HEAD(2)
Q36K_NVFP4_HEAD(3)
Q36K_NVFP4_HEAD(4)
#undef Q36K_NVFP4_HEAD

// ---- Weight preparation ---------------------------------------------------------------------------------------------

// e2m1 code of v (round to nearest, ties to even code, saturating at 6).
__device__ __forceinline__ uint32_t e2m1_rn(float v) {
  const float a = fabsf(v);
  uint32_t c = a <= 0.25f   ? 0u
               : a < 0.75f  ? 1u
               : a <= 1.25f ? 2u
               : a < 1.75f  ? 3u
               : a <= 2.5f  ? 4u
               : a < 3.5f   ? 5u
               : a <= 5.f   ? 6u
                            : 7u;
  return c | (v < 0.f && c ? 8u : 0u);
}

// One warp per source row: row amax -> row scale, then per 16-element block an e4m3 scale and e2m1 elements.
[[maybe_unused]]
__global__ void __launch_bounds__(256)
    nvfp4_head_prep_kernel(uint8_t* wq, uint8_t* wsf, float* rs, const __nv_bfloat16* src, int64_t k, int64_t row_begin,
                           int64_t rows) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (row >= rows) return;
  const __nv_bfloat16* s = src + row * k;
  float amax = 0.f;
  for (int64_t i = lane * 8; i < k; i += 256) {
    const uint4 v = *reinterpret_cast<const uint4*>(s + i);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(b[e]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  amax = q36k::warp_max(amax);
  const float rsc = amax > 0.f ? amax / (6.f * 448.f) : 1.f;
  const int64_t r = row_begin + row;
  if (lane == 0) rs[r] = rsc;
  const int64_t rb = r / 16;
  const int r16 = static_cast<int>(r % 16), g = r16 % 8, hi = r16 / 8;
  const int64_t kc = k / kChunkK;
  for (int64_t blk = lane; blk < k / 16; blk += 32) {
    float f[16];
    float bmax = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      f[e] = __bfloat162float(s[blk * 16 + e]);
      bmax = fmaxf(bmax, fabsf(f[e]));
    }
    const __nv_fp8_e4m3 sc(bmax / 6.f / rsc);
    const float sd = static_cast<float>(sc);
    const float inv = sd > 0.f ? 1.f / (sd * rsc) : 0.f;
    const int64_t c = blk / 4;
    const int step = static_cast<int>(blk % 4);
    uint8_t* chunk = wq + (rb * kc + c) * kChunkBytes;
#pragma unroll
    for (int pr = 0; pr < 8; ++pr) {  // element pair (2 pr, 2 pr + 1) of the block
      const int tt = pr % 4, khi = pr / 4;
      const uint32_t b = e2m1_rn(f[2 * pr] * inv) | (e2m1_rn(f[2 * pr + 1] * inv) << 4);
      chunk[(g * 4 + tt) * 16 + step * 4 + khi * 2 + hi] = static_cast<uint8_t>(b);
    }
    wsf[(rb * kc + c) * kChunkSfBytes + g * 8 + step * 2 + hi] = sc.__x;
  }
}

}  // namespace
