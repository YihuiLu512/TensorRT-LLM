// Small-M ("skinny") MXFP8 dense GEMM Y[m, n] = Xq[m, k] Wq[n, k]^T for decode-size M (m <= 32) (launched by
// crates/q36k/src/gemm/mxskinny.rs, which owns the tactics and the shared-memory plan).
//
// Memory bound: the weight is read once, the activations are a few KB. Design (after the NVFP4 draft head,
// nvfp4_head.cu / runs/draft-head2):
//  - one CTA of 8 warps per 128 weight rows and K slice; the S K slices of a 128-row tile are the S CTAs of a cluster;
//  - each warp streams its 16 rows x K slice through its own ring of shared-memory stages (16 rows x 256 B: one 3-D
//    TMA box, 128B-swizzled, L2 evict-first, issued by lane 0) and refills a slot as soon as it consumed it: no
//    producer warp, no cross-warp ordering (per-row 1-D bulk copies issue one lane at a time and cost ~0.5 us);
//  - PDL: the weights and weight scales are constants, so `prefill` stages per warp and the scales are requested
//    before griddepcontrol.wait; the rest of the ring only after the activation loads are issued (they are on the
//    post-wait critical path and would queue behind the weight misses);
//  - math: sm_107 runs mma.sync e4m3 as f16 HMMA plus per-call operand conversions, so the kernel converts itself:
//    the activations once per CTA into f16 B fragments, scaled per token by 2^(block scale - the token's largest
//    block scale in the slice) (exact down to 2^-15 of it); the weights per 16 x 32 block in registers (cvt e4m3x2 ->
//    f16x2, exact); two m16n8k16 HMMA per block and 8 tokens, then acc += block * 2^(sw - 127) in fp32 and finally
//    acc *= 2^(token max - 127): the block-scaled product up to fp32 summation order;
//  - split K (S > 1): every warp of the non-owning ranks pushes its fp32 fragment tile into the owning rank's shared
//    memory (st.async, completing on the owner warp's mbarrier); the owner adds the S partials in rank order
//    (deterministic), rounds once to bf16 and writes its rows in source order (the shuffle_matrix_a map puts source
//    rows 4 j .. 4 j + 3 of a 32-row block in dst rows j, j + 8, j + 16, j + 24, so lane (g, t) owns bf16 pairs);
//  - no split (S = 1, the sm_103a tactics of mxskinny.rs): one CTA streams a tile's whole K through a deeper ring
//    (up to 227 KiB of shared memory), for GPUs whose SMs do not hold N / 128 x 2 CTAs (in_proj_qkvz on GB300).
#include <cuda.h>
#include <cuda_bf16.h>

#include "../common/pdl.cuh"
#include "mxfp8.h"

namespace q36k::mxskinny {
namespace {

constexpr int kWarps = 8;
constexpr int kThreads = 32 * kWarps;
constexpr int kRows = 16 * kWarps;         // weight rows per CTA
constexpr int kStageK = 256;               // K bytes (= e4m3 elements) per stage and row
constexpr int kStageBytes = 16 * kStageK;  // one warp's 16 rows: [kStageK / 128 slabs][16 rows][128 B], 128B-swizzled
constexpr int kPairs = 4;  // activation (token, 32-block) pairs staged per thread

struct Params {
  __nv_bfloat16* y;
  const uint8_t* xq;
  const uint8_t* xsf;
  const uint8_t* wq;
  const uint8_t* wsf;
  int32_t m, n, k;
  int32_t ks;        // K slice per rank (elements = bytes)
  int32_t nring;     // ring stages per warp
  int32_t prefill;   // stages per warp requested before the PDL wait
  uint32_t off_sw;   // weight scales: (ks / 128) R128c4 blocks of 512 B
  uint32_t off_xh;   // activations as f16 B fragments: [ks / 32][NT][32 lanes] uint4
  uint32_t off_sxm;  // per-token max activation scale over the slice: int [8 NT]
  uint32_t off_red;  // split-K partials received: [kWarps / S owned warps][S ranks][32 lanes][NT] float4
  uint32_t off_bar;  // mbarriers: ring [kWarps][nring], scales, red [kWarps / S]
};

__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}

// Two e4m3 (byte 0 -> low half) of the low / high 16 bits of w -> f16x2 (exact).
__device__ __forceinline__ uint32_t e4m3x2_lo(uint32_t w) {
  uint32_t o;
  asm("{ .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(o) : "r"(w));
  return o;
}
__device__ __forceinline__ uint32_t e4m3x2_hi(uint32_t w) {
  uint32_t o;
  asm("{ .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, hi;}" : "=r"(o) : "r"(w));
  return o;
}

// d = A B + c, m16n8k16 f16 -> fp32.
__device__ __forceinline__ void hmma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                     uint32_t b1, const float (&c)[4]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// f16x2 (2^e, 2^e) for e in [-24, 0]; 0 below (e <= 0 always: e = block scale - the token's max scale).
__device__ __forceinline__ uint32_t pow2_h2(int e) {
  const uint32_t h = e >= -14 ? static_cast<uint32_t>(e + 15) << 10 : e >= -24 ? 1u << (e + 24) : 0u;
  return h | h << 16;
}

__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

// E8M0 byte j of w as the fp32 power of two 2^(e - 127).
__device__ __forceinline__ float e8m0_byte(uint32_t w, int j) { return __uint_as_float(((w >> (8 * j)) & 255u) << 23); }

__device__ __forceinline__ uint32_t cluster_addr(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}

template <int NT, int S>
__global__ void __launch_bounds__(kThreads, 1)
    skinny_mxfp8_kernel(const __grid_constant__ CUtensorMap wmap, const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  constexpr int kTok = 8 * NT;
  constexpr int kOwn = kWarps / S;  // warps (16-row groups) whose output rows this rank adds up and writes
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = S > 1 ? static_cast<int>(blockIdx.x % S) : 0;
  const int64_t row0 = static_cast<int64_t>(blockIdx.x / S) * kRows;
  const int ks = p.ks, nst = ks / kStageK, nring = p.nring;
  const int64_t k0 = static_cast<int64_t>(rank) * ks;
  // 128B-swizzled TMA destinations need 1024-byte alignment (the plan reserves the slack).
  const uint32_t sbase = (q36k::smem_u32(smem_raw) + 1023u) & ~1023u;
  uint8_t* const smem = smem_raw + (sbase - q36k::smem_u32(smem_raw));
  const uint32_t ring = sbase + static_cast<uint32_t>(warp * nring * kStageBytes);
  const uint32_t wbar = sbase + p.off_bar + static_cast<uint32_t>(warp * nring * 8);
  const uint32_t bar_sw = sbase + p.off_bar + static_cast<uint32_t>(kWarps * nring * 8), bar_red = bar_sw + 8;
  int* const sxm = reinterpret_cast<int*>(smem + p.off_sxm);

  if (lane == 0) {
    for (int s = 0; s < nring; ++s) q36k::mbar_init(wbar + s * 8, 1);
    if (warp == 0) {
      q36k::mbar_init(bar_sw, 1);
      for (int i = 0; i < kOwn; ++i) q36k::mbar_init(bar_red + i * 8, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid < kTok) sxm[tid] = 0;
  __syncthreads();

  // Stage f of this warp's slice into slot f % nring: one 3-D TMA box (128 B x 16 rows x kStageK / 128 slabs).
  const uint64_t pol = q36k::evict_first_policy();
  const int wr = static_cast<int>(row0) + 16 * warp, wk = static_cast<int>(k0 / 128);
  auto fill = [&](int f) {
    if (lane == 0) {
      const int slot = f % nring;
      const uint32_t bar = wbar + slot * 8;
      q36k::mbar_arrive_tx(bar, kStageBytes);
      asm volatile(
          "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, "
          "{%2, %3, %4}], [%5], %6;" ::"r"(ring + slot * kStageBytes),
          "l"(reinterpret_cast<uint64_t>(&wmap)), "r"(0), "r"(wr), "r"(wk + f * (kStageK / 128)), "r"(bar), "l"(pol)
          : "memory");
    }
  };
  // Before the PDL wait: weight scales, then weights (constants).
  if (tid == 32) {
    const uint32_t bytes = static_cast<uint32_t>(ks / 128 * 512);
    q36k::mbar_arrive_tx(bar_sw, bytes);
    q36k::bulk_load(sbase + p.off_sw, p.wsf + (static_cast<int64_t>(blockIdx.x / S) * (p.k / 128) + k0 / 128) * 512,
                    bytes, bar_sw);
  }
  for (int f = 0; f < p.prefill; ++f) fill(f);
  if constexpr (S > 1) {
    if (tid == 0) {
      for (int i = 0; i < kOwn; ++i) q36k::mbar_arrive_tx(bar_red + i * 8, (S - 1) * 32 * NT * 16);
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }

  q36k::pdl_wait();
  // Activations -> f16 B fragments of m16n8k16, scaled per token so that the token's largest block scale in the slice
  // is 1: entry (kb, nt, lane = 4 g + t) = token 8 nt + g, bytes 32 kb + 4 t .. + 3 (K step 0) and 32 kb + 16 + 4 t ..
  // + 3 (step 1), each as {k 2t, 2t + 1}, {k 2t + 8, 2t + 9} of its step; the A side reads the same permutation of the
  // 32-element block. e4m3 x 2^(block scale - max) is exact in f16 for blocks down to 2^-15 of the largest one.
  // A thread converts whole 32-element blocks (token fastest across threads, at most kPairs per thread); its block
  // loads and scale bytes go out together (one L2 round trip), then the per-token max (shared atomics, one barrier).
  const int m = p.m, nkb = ks / 32, npair = kTok * nkb;
  uint4 xv[kPairs][2];
  int sb[kPairs];
#pragma unroll
  for (int c = 0; c < kPairs; ++c) {
    const int i = tid + c * kThreads, tk = i % kTok, kb = i / kTok, kg = static_cast<int>(k0 / 32) + kb;
    xv[c][0] = xv[c][1] = make_uint4(0, 0, 0, 0);
    sb[c] = 0;
    if (i < npair && tk < m) {
      const uint4* const src = reinterpret_cast<const uint4*>(p.xq + static_cast<int64_t>(tk) * p.k + 32 * kg);
      xv[c][0] = __ldcg(src);
      xv[c][1] = __ldcg(src + 1);
      sb[c] =
          __ldcg(p.xsf + ((static_cast<int64_t>(tk >> 3) * (p.k / 128) + (kg >> 2)) * 32 + (tk & 7) * 4 + (kg & 3)));
    }
  }
  for (int f = p.prefill; f < nring; ++f) fill(f);  // the rest of the ring, queued behind the activation loads
#pragma unroll
  for (int c = 0; c < kPairs; ++c) {
    const int i = tid + c * kThreads;
    if (i < npair && sb[c] > 0) atomicMax(sxm + i % kTok, sb[c]);
  }
  __syncthreads();
#pragma unroll
  for (int c = 0; c < kPairs; ++c) {
    const int i = tid + c * kThreads, tk = i % kTok, kb = i / kTok;
    if (i < npair) {
      const uint32_t f = pow2_h2(sb[c] - sxm[tk]);
      const uint32_t w[8] = {xv[c][0].x, xv[c][0].y, xv[c][0].z, xv[c][0].w,
                             xv[c][1].x, xv[c][1].y, xv[c][1].z, xv[c][1].w};
      uint4* const dst = reinterpret_cast<uint4*>(smem + p.off_xh) + (kb * NT + (tk >> 3)) * 32 + 4 * (tk & 7);
#pragma unroll
      for (int u = 0; u < 4; ++u)
        dst[u] = make_uint4(hmul2(e4m3x2_lo(w[u]), f), hmul2(e4m3x2_hi(w[u]), f), hmul2(e4m3x2_lo(w[4 + u]), f),
                            hmul2(e4m3x2_hi(w[4 + u]), f));
    }
  }
  q36k::pdl_trigger();
  __syncthreads();
  q36k::mbar_wait(bar_sw, 0);

  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  // ldmatrix rows of A (16 rows x 32 B of a block): row (lane & 7) + 8 ((lane >> 3) & 1), byte 16 (lane >> 4):
  // r0 / r1 = rows g / g + 8 at bytes 4t .. 4t + 3 (K step 0), r2 / r3 the same at byte 16 + 4t (step 1).
  // Swizzled: 16-byte chunk c of row r sits at chunk c ^ (r & 7) of its 128-byte row; r & 7 = lane & 7.
  uint32_t a_off[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    a_off[j] =
        static_cast<uint32_t>(((lane & 7) + ((lane >> 3) & 1) * 8) * 128 + (((2 * j + (lane >> 4)) ^ (lane & 7)) << 4));
  const uint32_t xh = sbase + p.off_xh + static_cast<uint32_t>(lane * 16);
  // Weight-scale words (4 blocks each) of rows d0 = 16 warp + g and d0 + 8 of the tile (R128c4).
  const int d0 = 16 * warp + g, d1 = d0 + 8;
  const uint32_t sw0 = sbase + p.off_sw + static_cast<uint32_t>((d0 & 31) * 16 + (d0 >> 5) * 4);
  const uint32_t sw1 = sbase + p.off_sw + static_cast<uint32_t>((d1 & 31) * 16 + (d1 >> 5) * 4);
  const float zero[4] = {0.f, 0.f, 0.f, 0.f};

  int slot = 0;
  uint32_t phase = 0;
#pragma unroll 1
  for (int f = 0; f < nst; ++f) {
    q36k::mbar_wait(wbar + slot * 8, phase);
    const uint32_t st = ring + slot * kStageBytes;
#pragma unroll
    for (int h = 0; h < kStageK / 128; ++h) {  // 4-block scale groups of the stage
      const int q = f * (kStageK / 128) + h;
      const uint32_t w0 = lds32(sw0 + q * 512), w1 = lds32(sw1 + q * 512);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t r[4];
        q36k::ldsm_x4(r, st + h * 2048 + a_off[j]);
        const uint32_t a00 = e4m3x2_lo(r[0]), a01 = e4m3x2_lo(r[1]), a02 = e4m3x2_hi(r[0]), a03 = e4m3x2_hi(r[1]);
        const uint32_t a10 = e4m3x2_lo(r[2]), a11 = e4m3x2_lo(r[3]), a12 = e4m3x2_hi(r[2]), a13 = e4m3x2_hi(r[3]);
        const float fw0 = e8m0_byte(w0, j), fw1 = e8m0_byte(w1, j);
        const int kb = 4 * q + j;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const uint4 b = lds128(xh + static_cast<uint32_t>((kb * NT + nt) * 512));
          float d[4];
          hmma(d, a00, a01, a02, a03, b.x, b.y, zero);
          hmma(d, a10, a11, a12, a13, b.z, b.w, d);
          acc[nt][0] = fmaf(d[0], fw0, acc[nt][0]);
          acc[nt][1] = fmaf(d[1], fw0, acc[nt][1]);
          acc[nt][2] = fmaf(d[2], fw1, acc[nt][2]);
          acc[nt][3] = fmaf(d[3], fw1, acc[nt][3]);
        }
      }
    }
    __syncwarp();  // every lane has read the slot
    if (f + nring < nst) fill(f + nring);
    if (++slot == nring) slot = 0, phase ^= 1;
  }
  // The per-token activation scale 2^(max - 127) (exact; pad tokens: max 0).
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const float s0 = __uint_as_float(static_cast<uint32_t>(sxm[8 * nt + 2 * t]) << 23);
    const float s1 = __uint_as_float(static_cast<uint32_t>(sxm[8 * nt + 2 * t + 1]) << 23);
    acc[nt][0] *= s0, acc[nt][1] *= s1, acc[nt][2] *= s0, acc[nt][3] *= s1;
  }

  if constexpr (S > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every rank initialized its mbarriers
    const int owner = warp / kOwn, oi = warp - owner * kOwn;
    if (owner != rank) {
      const uint32_t dst =
          cluster_addr(sbase + p.off_red + static_cast<uint32_t>(((oi * S + rank) * 32 + lane) * NT * 16), owner);
      const uint32_t bar = cluster_addr(bar_red + oi * 8, owner);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(
                         dst + nt * 16),
                     "f"(acc[nt][0]), "f"(acc[nt][1]), "f"(acc[nt][2]), "f"(acc[nt][3]), "r"(bar)
                     : "memory");
      return;
    }
    q36k::mbar_wait(bar_red + oi * 8, 0);
    const float4* const red = reinterpret_cast<const float4*>(smem + p.off_red) + (oi * S * 32 + lane) * NT;
    float sum[NT][4];
#pragma unroll
    for (int r = 0; r < S; ++r) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        float v[4];
        if (r == rank) {
          v[0] = acc[nt][0], v[1] = acc[nt][1], v[2] = acc[nt][2], v[3] = acc[nt][3];
        } else {
          const float4 q = red[r * 32 * NT + nt];
          v[0] = q.x, v[1] = q.y, v[2] = q.z, v[3] = q.w;
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) sum[nt][e] = r == 0 ? v[e] : sum[nt][e] + v[e];
      }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[nt][e] = sum[nt][e];
  }

  // Dst rows d0, d0 + 8 = source rows src, src + 1 of the 32-row block (shuffle_matrix_a).
  const int64_t src = row0 + 32 * (warp >> 1) + 4 * g + 2 * (warp & 1);
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int r0 = 8 * nt + 2 * t;
    if (r0 < m)
      *reinterpret_cast<__nv_bfloat162*>(p.y + static_cast<int64_t>(r0) * p.n + src) =
          __floats2bfloat162_rn(acc[nt][0], acc[nt][2]);
    if (r0 + 1 < m)
      *reinterpret_cast<__nv_bfloat162*>(p.y + static_cast<int64_t>(r0 + 1) * p.n + src) =
          __floats2bfloat162_rn(acc[nt][1], acc[nt][3]);
  }
}

#define Q36K_MXSKINNY(NT)                                                                                         \
  template __global__ void skinny_mxfp8_kernel<NT, 2>(const __grid_constant__ CUtensorMap,                        \
                                                      const __grid_constant__ Params);                            \
  template __global__ void skinny_mxfp8_kernel<NT, 4>(const __grid_constant__ CUtensorMap,                        \
                                                      const __grid_constant__ Params);                            \
  template __global__ void skinny_mxfp8_kernel<NT, 8>(const __grid_constant__ CUtensorMap,                        \
                                                      const __grid_constant__ Params);
Q36K_MXSKINNY(1)
Q36K_MXSKINNY(2)
Q36K_MXSKINNY(3)
Q36K_MXSKINNY(4)
#undef Q36K_MXSKINNY
// No K split (S = 1, no cluster) for the sm_103a tactics (GB300: N / 128 CTAs only), at most 16 tokens (the
// activation staging of an unsplit K = 2048 slice).
template __global__ void skinny_mxfp8_kernel<1, 1>(const __grid_constant__ CUtensorMap, const __grid_constant__ Params);
template __global__ void skinny_mxfp8_kernel<2, 1>(const __grid_constant__ CUtensorMap, const __grid_constant__ Params);

}  // namespace
}  // namespace q36k::mxskinny
