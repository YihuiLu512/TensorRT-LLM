// Fused MoE experts for decode-sized steps: one persistent launch per MoE layer runs every expert
// of the step (gate/up GEMV -> SwiGLU -> FP8 1x128 quantization -> down GEMV) on the work items of
// moe_dispatch_small. CTAs (one per SM) take units from a queue:
//   phase 1, unit (item, 128-feature block): the block's 128 gate and 128 up weight rows over the
//     whole hidden size, then SwiGLU + quantization of those 128 features of the item's rows;
//   phase 2, unit (item, 256 output features): down-projection rows over the expert's
//     intermediate size, started once all phase-1 units of the item have finished (per-item
//     counters).
// Units are handed out in order (all phase-1 units first), so a CTA waiting for an item's hidden
// rows only waits for units already running. The weights stream through a 6-stage cp.async ring
// of 256 x 128-byte tiles. Same arithmetic as fp8_small (w13) + swiglu_quant_fp8 + fp8_small (w2)
// without split-K: bitwise the same outputs.
#include <cuda.h>
#include <cudaTypedefs.h>

#include <map>
#include <mutex>
#include <tuple>

#include "cute/arch/copy_sm90_tma.hpp"
#include "cutlass/arch/barrier.h"
#include "moe_fused.h"
#include "pdl.cuh"
#include "reduce.cuh"

namespace glm {
namespace k {

namespace {
constexpr int kFThreads = 256;  // 8 warps x 32 weight rows
constexpr int kFRows = 256;     // weight rows per stage
constexpr int kFKB = 128;       // k-block (scale block)
constexpr int kFStages = 6;

__device__ __forceinline__ uint32_t f_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void f_cp_async16(void* dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(f_smem_u32(dst)),
               "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void f_cp_async4(void* dst, const void* src, bool valid) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(f_smem_u32(dst)),
               "l"(src), "r"(valid ? 4 : 0));
}
__device__ __forceinline__ void f_ldsm_x4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(f_smem_u32(p)));
}
__device__ __forceinline__ void f_ldsm_x2(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(f_smem_u32(p)));
}
__device__ __forceinline__ void f_mma_fp8(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// byte offset of 16B chunk c (0..7) of row r in a swizzled [rows, 128 B] tile
__device__ __forceinline__ int f_swz(int r, int c) { return r * kFKB + ((c ^ (r & 7)) << 4); }

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// as swiglu_quant_fp8 (elementwise.cu): clamp, SiLU, product rounded to bf16
__device__ __forceinline__ float f_swiglu1(float g, float u, float limit) {
  g = fminf(g, limit);
  u = fminf(fmaxf(u, -limit), limit);
  return bf16r(g / (1.f + __expf(-g)) * u);
}

template <int MT>
struct FusedSmem {
  uint8_t w[kFStages][kFRows * kFKB];  // weight tiles (32 KB per stage)
  uint8_t a[kFStages][MT * kFKB];      // activation rows
  float sa[kFStages][MT];              // activation scales
  float sw[kFStages][2];               // weight scales of the two 128-row halves
};
}  // namespace

template <int MT>
__global__ void __launch_bounds__(kFThreads, 1) moe_fused_kernel(const MoeFusedArgs p) {
  pdl_trigger();
  extern __shared__ __align__(128) uint8_t smem_raw[];
  FusedSmem<MT>& sm = *reinterpret_cast<FusedSmem<MT>*>(smem_raw);
  __shared__ int s_unit;
  // phase 2: the item's activation scales [row][k-block], read from L2 after the item's hidden
  // rows are complete (a 4-byte cp.async goes through L1, which may hold a line of this buffer
  // from before another CTA wrote it)
  __shared__ float s_hs[16][16];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  pdl_wait();
  const int n_items = *p.num_active;
  const int H = p.H, Il = p.Il;
  const int nb1 = Il / 128;      // phase-1 units per item
  const int nb2 = H / kFRows;    // phase-2 units per item
  const int n1 = n_items * nb1, n_all = n1 + n_items * nb2;
  int* const queue = p.ctr;
  int* const finished = p.ctr + 1;
  int* const done1 = p.ctr + 2;  // [n_items] phase-1 units finished per item
  for (;;) {
    __syncthreads();  // smem of the previous unit is free (and s_unit is read)
    if (tid == 0) s_unit = atomicAdd(queue, 1);
    __syncthreads();
    const int u = s_unit;
    if (u >= n_all) break;
    const bool ph1 = u < n1;
    const int ii = ph1 ? u / nb1 : (u - n1) / nb2;
    const int blk = ph1 ? u % nb1 : (u - n1) % nb2;
    const int item = p.active[ii];
    const int g = item & 0xffff, mt = item >> 16;
    const int r0 = p.offsets[g];
    const int rb = r0 + mt * MT;
    const int mrows = min(MT, p.offsets[g + 1] - r0 - mt * MT);
    const int K = ph1 ? H : Il;
    const int KB = K / kFKB;
    const uint8_t* W;
    const float* swa;  // scale rows of the two 128-row halves: [KB] each
    const float* swb;
    const uint8_t* A;
    const float* sa;
    if (ph1) {
      // rows 0..127: gate features blk*128.., rows 128..255: the matching up features
      W = reinterpret_cast<const uint8_t*>(p.w13) + (size_t)g * 2 * Il * H;
      const float* s = p.s13 + (size_t)g * (2 * Il / 128) * (H / 128);
      swa = s + (size_t)blk * (H / 128);
      swb = s + (size_t)(Il / 128 + blk) * (H / 128);
      A = reinterpret_cast<const uint8_t*>(p.xq);
      sa = p.xs;
    } else {
      if (tid == 0)
        while (ld_acquire(done1 + ii) < nb1) __nanosleep(100);
      __syncthreads();
      W = reinterpret_cast<const uint8_t*>(p.w2) + (size_t)g * H * Il;
      const float* s = p.s2 + (size_t)g * (H / 128) * (Il / 128);
      swa = s + (size_t)(2 * blk) * (Il / 128);
      swb = s + (size_t)(2 * blk + 1) * (Il / 128);
      A = reinterpret_cast<const uint8_t*>(p.hq);
      sa = p.hs;
    }
    // this thread's weight rows (8 x 16 B per stage) and activation row
    const uint8_t* wsrc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (tid + i * kFThreads) >> 3;
      const size_t wrow = ph1 ? (r < 128 ? (size_t)blk * 128 + r : (size_t)Il + blk * 128 + r - 128)
                              : (size_t)blk * kFRows + r;
      wsrc[i] = W + wrow * K + (tid & 7) * 16;
    }
    const int ar = tid >> 3;  // activation row of this thread's 16 B chunk (tid < MT * 8)
    const bool a_ok = tid < MT * 8 && ar < mrows;
    const size_t arow = a_ok ? (ph1 ? (size_t)p.a_rows[rb + ar] : (size_t)(rb + ar)) : 0;
    const uint8_t* asrc = A + arow * K + (tid & 7) * 16;
    const bool sa_ok = tid < mrows;
    const size_t sarow = sa_ok ? (ph1 ? (size_t)p.a_rows[rb + tid] : (size_t)(rb + tid)) : 0;
    const float* sasrc = sa + sarow * KB;
    if (!ph1)
      for (int i = tid; i < MT * KB; i += kFThreads) {
        const int t = i / KB, kb = i % KB;
        s_hs[t][kb] = t < mrows ? __ldcg(p.hs + (size_t)(rb + t) * KB + kb) : 0.f;
      }
    auto load = [&](int kb, int stage) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int idx = tid + i * kFThreads, r = idx >> 3, c = idx & 7;
        f_cp_async16(&sm.w[stage][f_swz(r, c)], wsrc[i] + kb * kFKB, true);
      }
      if (tid < MT * 8) f_cp_async16(&sm.a[stage][f_swz(ar, tid & 7)], asrc + kb * kFKB, a_ok);
      if (ph1 && tid < MT) f_cp_async4(&sm.sa[stage][tid], sasrc + kb, sa_ok);
      if (tid == 0) f_cp_async4(&sm.sw[stage][0], swa + kb, true);
      if (tid == 32) f_cp_async4(&sm.sw[stage][1], swb + kb, true);
    };
    float acc[2][MT / 8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < MT / 8; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
#pragma unroll
    for (int st = 0; st < kFStages - 1; ++st) {
      if (st < KB) load(st, st);
      asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int it = 0; it < KB; ++it) {
      const int stage = it % kFStages;
      asm volatile("cp.async.wait_group %0;\n" ::"n"(kFStages - 2));
      __syncthreads();
      if (it + kFStages - 1 < KB) load(it + kFStages - 1, (it + kFStages - 1) % kFStages);
      asm volatile("cp.async.commit_group;\n" ::);
      float blkacc[2][MT / 8][4];
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < MT / 8; ++j)
          blkacc[i][j][0] = blkacc[i][j][1] = blkacc[i][j][2] = blkacc[i][j][3] = 0.f;
      const uint8_t* ws = sm.w[stage];
      const uint8_t* as = sm.a[stage];
#pragma unroll
      for (int ks = 0; ks < kFKB / 32; ++ks) {
        uint32_t af[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const int r = warp * 32 + mi * 16 + (lane & 15);
          f_ldsm_x4(af[mi], ws + f_swz(r, ks * 2 + (lane >> 4)));
        }
#pragma unroll
        for (int nj = 0; nj < MT / 8; ++nj) {
          uint32_t bfr[2];
          const int r = nj * 8 + (lane & 7);
          f_ldsm_x2(bfr, as + f_swz(r, ks * 2 + ((lane >> 3) & 1)));
          f_mma_fp8(blkacc[0][nj], af[0], bfr);
          f_mma_fp8(blkacc[1][nj], af[1], bfr);
        }
      }
      const float swv = sm.sw[stage][warp >> 2];
#pragma unroll
      for (int nj = 0; nj < MT / 8; ++nj) {
        const int t0 = nj * 8 + (lane & 3) * 2;
        const float a0 = ph1 ? sm.sa[stage][t0] : s_hs[t0][it];
        const float a1 = ph1 ? sm.sa[stage][t0 + 1] : s_hs[t0 + 1][it];
        const float s0 = a0 * swv, s1 = a1 * swv;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          acc[mi][nj][0] += blkacc[mi][nj][0] * s0;
          acc[mi][nj][1] += blkacc[mi][nj][1] * s1;
          acc[mi][nj][2] += blkacc[mi][nj][2] * s0;
          acc[mi][nj][3] += blkacc[mi][nj][3] * s1;
        }
      }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();  // the ring is free: the epilogue reuses it
    if (!ph1) {
      // down projection: y[rb + t, blk * 256 + feature] (bf16)
      const int nbase = blk * kFRows + warp * 32;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < MT / 8; ++nj) {
          const int n = nbase + mi * 16 + (lane >> 2);
          const int t = nj * 8 + (lane & 3) * 2;
          if (t < mrows) {
            p.y[(size_t)(rb + t) * H + n] = __float2bfloat16(acc[mi][nj][0]);
            p.y[(size_t)(rb + t) * H + n + 8] = __float2bfloat16(acc[mi][nj][2]);
          }
          if (t + 1 < mrows) {
            p.y[(size_t)(rb + t + 1) * H + n] = __float2bfloat16(acc[mi][nj][1]);
            p.y[(size_t)(rb + t + 1) * H + n + 8] = __float2bfloat16(acc[mi][nj][3]);
          }
        }
      continue;
    }
    // gate/up -> bf16 (as the separate GEMM writes them) -> SwiGLU -> FP8 1x128 of the 128 features
    float* up_s = reinterpret_cast<float*>(sm.w[0]);           // [128][MT]
    float* v_s = reinterpret_cast<float*>(sm.w[0]) + 128 * MT;  // [MT][128]
    const int fb = (warp & 3) * 32;
    if (warp >= 4) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < MT / 8; ++nj) {
          const int f = fb + mi * 16 + (lane >> 2);
          const int t = nj * 8 + (lane & 3) * 2;
          up_s[f * MT + t] = bf16r(acc[mi][nj][0]);
          up_s[f * MT + t + 1] = bf16r(acc[mi][nj][1]);
          up_s[(f + 8) * MT + t] = bf16r(acc[mi][nj][2]);
          up_s[(f + 8) * MT + t + 1] = bf16r(acc[mi][nj][3]);
        }
    }
    __syncthreads();
    if (warp < 4) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < MT / 8; ++nj) {
          const int f = fb + mi * 16 + (lane >> 2);
          const int t = nj * 8 + (lane & 3) * 2;
          v_s[t * 128 + f] = f_swiglu1(bf16r(acc[mi][nj][0]), up_s[f * MT + t], p.limit);
          v_s[(t + 1) * 128 + f] = f_swiglu1(bf16r(acc[mi][nj][1]), up_s[f * MT + t + 1], p.limit);
          v_s[t * 128 + f + 8] = f_swiglu1(bf16r(acc[mi][nj][2]), up_s[(f + 8) * MT + t], p.limit);
          v_s[(t + 1) * 128 + f + 8] =
              f_swiglu1(bf16r(acc[mi][nj][3]), up_s[(f + 8) * MT + t + 1], p.limit);
        }
    }
    __syncthreads();
    // one warp per row: lane holds features lane*4 .. +3 (quant_block_store's layout)
    for (int t = warp; t < mrows; t += kFThreads / 32) {
      const float4 v4 = *reinterpret_cast<const float4*>(v_s + t * 128 + lane * 4);
      const float v[4] = {v4.x, v4.y, v4.z, v4.w};
      float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
      amax = warp_max(amax);
      const float scale = fmaxf(amax, 1e-12f) * (1.f / 448.f);
      const float ys = __frcp_rn(scale);
      __nv_fp8x4_e4m3 packed(make_float4(div_rn(v[0], scale, ys), div_rn(v[1], scale, ys),
                                         div_rn(v[2], scale, ys), div_rn(v[3], scale, ys)));
      reinterpret_cast<__nv_fp8x4_e4m3*>(p.hq + (size_t)(rb + t) * Il + blk * 128)[lane] = packed;
      if (lane == 0) p.hs[(size_t)(rb + t) * (Il / 128) + blk] = scale;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) atomicAdd(done1 + ii, 1);
  }
  // the last CTA out restores the counters for the next launch
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(finished, 1) == (int)gridDim.x - 1) {
      for (int i = 0; i < n_items; ++i) done1[i] = 0;
      *queue = 0;
      *finished = 0;
      __threadfence();
    }
  }
}

// ---- warp-specialized form: a producer warp streams the weight tiles with TMA into an mbarrier
// ring (and the gate/up units' activation rows with cp.async), 8 consumer warps compute; the
// memory pipe does not wait for the consumers' barriers or epilogues. Same units, arithmetic and
// results as moe_fused_kernel.
namespace {
constexpr int kTConsumers = 8;
constexpr int kTThreads = (kTConsumers + 1) * 32;
constexpr int kFMaxIl = 2048;  // expert intermediate size per rank (EP: 2048)
using Barrier = cutlass::arch::ClusterBarrier;
using TxBarrier = cutlass::arch::ClusterTransactionBarrier;

struct FusedUnit {
  int ph1, ii, blk, g, rb, mrows;
#ifdef GLM_MOE_STAMPS
  int u;
#endif
};

#ifdef GLM_MOE_STAMPS
// diagnostic: per unit [cta, unit start, unit end, unit end after epilogue] (globaltimer ns, low 32 bits)
// at ctr + 2 + kMoeFusedMaxItems + 4 * u; per CTA [kernel entry, after PDL wait, exit] after the units
__device__ __forceinline__ unsigned gtimer_lo() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return (unsigned)t;
}
#endif

// Down units' hidden rows: with 16-row m-tiles (kSH) they stream through the ring with the weight
// tiles (the producer waits for the item's gate/up units), which frees the shared memory of a
// sixth stage; 8-row m-tiles stage all of them at the start of the unit (measured faster there).
template <int MT>
constexpr bool kSH = MT == 16;

template <int MT, int ST>
struct TmaSmem {
  uint8_t w[ST][kFRows * kFKB];  // weight tiles, 128-byte swizzle (1024-byte aligned)
  // the stage's k-block of the unit's input rows: activations (gate/up units), or with kSH the
  // hidden rows (down units)
  uint8_t a[ST][MT * kFKB];
  // !kSH: the down unit's hidden rows (every k-block), also the gate/up epilogue's scratch;
  // kSH: the gate/up epilogue's scratch only
  uint8_t a2[kSH<MT> ? 1 : kFMaxIl / kFKB][MT * kFKB];
  float scr[kSH<MT> ? 2 * 128 * MT : 1];
  float sa[ST][MT];              // gate/up units: the stage's activation scales
  float sw[ST][2];
  float hs2[kSH<MT> ? 1 : MT][kFMaxIl / kFKB];  // !kSH: the down unit's hidden-row scales
  // kSH: the down units' hidden-row scales (by unit parity; 16-byte cp.async destinations)
  alignas(16) float hsu[kSH<MT> ? 2 : 1][MT][kFMaxIl / kFKB];
  uint64_t full[ST], empty[ST];
  FusedUnit u[8];  // units by sequence number (written by the producer before their first stage)
};

__device__ __forceinline__ void cons_sync() {  // the consumer warps only
  asm volatile("bar.sync 1, %0;\n" ::"n"(kTConsumers * 32));
}
}  // namespace

template <int MT, int ST>
__global__ void __launch_bounds__(kTThreads, 1)
    moe_fused_tma_kernel(const MoeFusedArgs p, const __grid_constant__ CUtensorMap tm13,
                         const __grid_constant__ CUtensorMap tm2) {
  pdl_trigger();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t pad = (1024u - (f_smem_u32(smem_raw) & 1023u)) & 1023u;
  TmaSmem<MT, ST>& sm = *reinterpret_cast<TmaSmem<MT, ST>*>(smem_raw + pad);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) {
      Barrier::init(&sm.full[s], 33);  // the producer's expect-tx arrival + 32 cp.async arrivals
      Barrier::init(&sm.empty[s], kTConsumers);
    }
    cutlass::arch::fence_barrier_init();
  }
#ifdef GLM_MOE_STAMPS
  if (tid == 0) p.ctr[2 + 5 * kMoeFusedMaxItems + 4 * blockIdx.x] = (int)gtimer_lo();
#endif
  __syncthreads();
  pdl_wait();
#ifdef GLM_MOE_STAMPS
  if (tid == 0) p.ctr[2 + 5 * kMoeFusedMaxItems + 4 * blockIdx.x + 1] = (int)gtimer_lo();
#endif
  const int n_items = *p.num_active;
  const int H = p.H, Il = p.Il;
  const int nb1 = Il / 128;
  const int nb2 = H / kFRows;
  const int n1 = n_items * nb1, n_all = n1 + n_items * nb2;
  int* const queue = p.ctr;
  int* const finished = p.ctr + 1;
  int* const done1 = p.ctr + 2;
  if (warp == kTConsumers) {
    // ---- producer
    constexpr uint64_t kHint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST);
    int s = 0, ph = 0;
    for (int seq = 0;; ++seq) {
      int u = 0;
      if (lane == 0) u = atomicAdd(queue, 1);
      u = __shfl_sync(0xffffffff, u, 0);
      const bool end = u >= n_all;
      int ph1 = 0, ii = 0, blk = 0, g = 0, rb = 0, mrows = 0;
      if (!end) {
        ph1 = u < n1;
        ii = ph1 ? u / nb1 : (u - n1) / nb2;
        blk = ph1 ? u % nb1 : (u - n1) % nb2;
        const int item = p.active[ii];
        g = item & 0xffff;
        const int mt = item >> 16;
        const int r0 = p.offsets[g];
        rb = r0 + mt * MT;
        mrows = min(MT, p.offsets[g + 1] - r0 - mt * MT);
      }
      // this lane's input rows: chunk i = lane + 32 j -> row i / 8 (gate/up units: the token's
      // activation row; down units: the grouped hidden row)
      constexpr int kAJ = (MT * 8) / 32;
      size_t arow[kAJ];
#pragma unroll
      for (int j = 0; j < kAJ; ++j) {
        const int r = (lane + 32 * j) >> 3;
        arow[j] = (!end && r < mrows && (ph1 || kSH<MT>)) ? (ph1 ? (size_t)p.a_rows[rb + r] : (size_t)(rb + r)) : 0;
      }
      const size_t sarow = (!end && ph1 && lane < mrows) ? (size_t)p.a_rows[rb + lane] : 0;
      const float* swa = nullptr;
      const float* swb = nullptr;
      if (!end) {
        if (ph1) {
          const float* sc = p.s13 + (size_t)g * (2 * Il / 128) * (H / 128);
          swa = sc + (size_t)blk * (H / 128);
          swb = sc + (size_t)(Il / 128 + blk) * (H / 128);
        } else {
          const float* sc = p.s2 + (size_t)g * (H / 128) * (Il / 128);
          swa = sc + (size_t)(2 * blk) * (Il / 128);
          swb = sc + (size_t)(2 * blk + 1) * (Il / 128);
        }
      }
      const int KB = end ? 1 : (ph1 ? H : Il) / kFKB;
      for (int kb = 0; kb < KB; ++kb) {
        Barrier::wait(&sm.empty[s], ph ^ 1);
        if (kb == 0 && lane == 0) {
          FusedUnit& e = sm.u[seq & 7];
          e.ph1 = end ? -1 : ph1;
          e.ii = ii;
          e.blk = blk;
          e.g = g;
          e.rb = rb;
          e.mrows = mrows;
#ifdef GLM_MOE_STAMPS
          e.u = u;
#endif
        }
        __syncwarp();
        if (!end) {
          if (lane == 0) {
            TxBarrier::arrive_and_expect_tx(&sm.full[s], kFRows * kFKB);

            if (ph1) {
              const int row = g * 2 * Il + blk * 128;
              cute::SM90_TMA_LOAD_2D::copy(&tm13, &sm.full[s], kHint, sm.w[s], kb * kFKB, row);
              cute::SM90_TMA_LOAD_2D::copy(&tm13, &sm.full[s], kHint, sm.w[s] + 128 * kFKB, kb * kFKB,
                                           row + Il);
            } else {
              cute::SM90_TMA_LOAD_2D::copy(&tm2, &sm.full[s], kHint, sm.w[s], kb * kFKB,
                                           g * H + blk * kFRows);
            }
            f_cp_async4(&sm.sw[s][0], swa + kb, true);
          }
          if (lane == 1) f_cp_async4(&sm.sw[s][1], swb + kb, true);
          if (ph1) {
#pragma unroll
            for (int j = 0; j < kAJ; ++j) {
              const int i = lane + 32 * j, r = i >> 3, c = i & 7;
              f_cp_async16(&sm.a[s][f_swz(r, c)],
                           reinterpret_cast<const uint8_t*>(p.xq) + arow[j] * H + kb * kFKB + c * 16,
                           r < mrows);
            }
            if (lane < MT) f_cp_async4(&sm.sa[s][lane], p.xs + sarow * (H / 128) + kb, lane < mrows);
          } else if constexpr (kSH<MT>) {
            const int KB2 = Il / kFKB;
            if (kb == 0) {
              // the item's hidden rows are complete once all its gate/up units have counted in
              if (lane == 0)
                while (ld_acquire(done1 + ii) < nb1) __nanosleep(32);
              __syncwarp();
              // their scales [MT][KB2] (16-byte copies through L2: lines of this buffer may sit in
              // L1 from before other CTAs wrote them)
              constexpr int kHs = kFMaxIl / kFKB;  // hsu row stride
              float* hsu = &sm.hsu[seq & 1][0][0];
              for (int i = lane; i < MT * (KB2 / 4); i += 32) {
                const int t = i / (KB2 / 4), q = (i % (KB2 / 4)) * 4;
                f_cp_async16(hsu + t * kHs + q, p.hs + (size_t)(rb + (t < mrows ? t : 0)) * KB2 + q,
                             t < mrows);
              }
            }
#pragma unroll
            for (int j = 0; j < kAJ; ++j) {
              const int i = lane + 32 * j, r = i >> 3, c = i & 7;
              f_cp_async16(&sm.a[s][f_swz(r, c)],
                           reinterpret_cast<const uint8_t*>(p.hq) + arow[j] * Il + kb * kFKB + c * 16,
                           r < mrows);
            }
          }
        } else if (lane == 0) {
          TxBarrier::arrive_and_expect_tx(&sm.full[s], 0);
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(
                         f_smem_u32(&sm.full[s])));
        if (++s == ST) {
          s = 0;
          ph ^= 1;
        }
      }
      if (end) break;
    }
  } else {
    // ---- consumers
    int s = 0, ph = 0, seq = 0, ckb = 0, KB = 1;
    FusedUnit cu{};
    float acc[2][MT / 8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < MT / 8; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    for (;;) {
      Barrier::wait(&sm.full[s], ph);
      if (ckb == 0) {
        cu = sm.u[seq & 7];
        if (cu.ph1 < 0) break;
#ifdef GLM_MOE_STAMPS
        if (tid == 0) {
          int* st = p.ctr + 2 + kMoeFusedMaxItems + 4 * cu.u;
          st[0] = blockIdx.x;
          st[1] = (int)gtimer_lo();
        }
#endif
        KB = (cu.ph1 ? H : Il) / kFKB;
        if (!kSH<MT> && !cu.ph1) {
          if (tid == 0)
            while (ld_acquire(done1 + cu.ii) < nb1) __nanosleep(64);
          cons_sync();
          const int KB2 = Il / kFKB;
          for (int i = tid; i < MT * KB2 * 8; i += kTConsumers * 32) {
            const int c = i & 7, r = (i >> 3) % MT, kb = (i >> 3) / MT;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r < cu.mrows)
              v = __ldcg(reinterpret_cast<const uint4*>(p.hq + (size_t)(cu.rb + r) * Il + kb * kFKB + c * 16));
            *reinterpret_cast<uint4*>(&sm.a2[kSH<MT> ? 0 : kb][f_swz(r, c)]) = v;
          }
          for (int i = tid; i < MT * KB2; i += kTConsumers * 32) {
            const int t = i / KB2, kb = i % KB2;
            sm.hs2[kSH<MT> ? 0 : t][kb] = t < cu.mrows ? __ldcg(p.hs + (size_t)(cu.rb + t) * KB2 + kb) : 0.f;
          }
          cons_sync();
        }
      }
      float blkacc[2][MT / 8][4];
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < MT / 8; ++j)
          blkacc[i][j][0] = blkacc[i][j][1] = blkacc[i][j][2] = blkacc[i][j][3] = 0.f;
      const uint8_t* ws = sm.w[s];
      const uint8_t* as = (kSH<MT> || cu.ph1) ? sm.a[s] : sm.a2[kSH<MT> ? 0 : ckb];
#pragma unroll
      for (int ks = 0; ks < kFKB / 32; ++ks) {
        uint32_t af[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const int r = warp * 32 + mi * 16 + (lane & 15);
          f_ldsm_x4(af[mi], ws + f_swz(r, ks * 2 + (lane >> 4)));
        }
#pragma unroll
        for (int nj = 0; nj < MT / 8; ++nj) {
          uint32_t bfr[2];
          const int r = nj * 8 + (lane & 7);
          f_ldsm_x2(bfr, as + f_swz(r, ks * 2 + ((lane >> 3) & 1)));
          f_mma_fp8(blkacc[0][nj], af[0], bfr);
          f_mma_fp8(blkacc[1][nj], af[1], bfr);
        }
      }
      const float swv = sm.sw[s][warp >> 2];
      float sa0[MT / 8], sa1[MT / 8];
#pragma unroll
      for (int nj = 0; nj < MT / 8; ++nj) {
        const int t0 = nj * 8 + (lane & 3) * 2;
        sa0[nj] = cu.ph1 ? sm.sa[s][t0]
                         : (kSH<MT> ? sm.hsu[kSH<MT> ? seq & 1 : 0][t0][ckb] : sm.hs2[kSH<MT> ? 0 : t0][ckb]);
        sa1[nj] = cu.ph1 ? sm.sa[s][t0 + 1]
                         : (kSH<MT> ? sm.hsu[kSH<MT> ? seq & 1 : 0][t0 + 1][ckb]
                                    : sm.hs2[kSH<MT> ? 0 : t0 + 1][ckb]);
      }
      __syncwarp();
      if (lane == 0) Barrier::arrive(&sm.empty[s]);  // the stage's tiles have been read
#pragma unroll
      for (int nj = 0; nj < MT / 8; ++nj) {
        const float s0 = sa0[nj] * swv, s1 = sa1[nj] * swv;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          acc[mi][nj][0] += blkacc[mi][nj][0] * s0;
          acc[mi][nj][1] += blkacc[mi][nj][1] * s1;
          acc[mi][nj][2] += blkacc[mi][nj][2] * s0;
          acc[mi][nj][3] += blkacc[mi][nj][3] * s1;
        }
      }
      if (++s == ST) {
        s = 0;
        ph ^= 1;
      }
      if (++ckb < KB) continue;
      // ---- end of the unit
#ifdef GLM_MOE_STAMPS
      if (tid == 0) p.ctr[2 + kMoeFusedMaxItems + 4 * cu.u + 2] = (int)gtimer_lo();
#endif
      const int mrows = cu.mrows, rb = cu.rb, blk = cu.blk;
      if (!cu.ph1) {
        const int nbase = blk * kFRows + warp * 32;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
          for (int nj = 0; nj < MT / 8; ++nj) {
            const int n = nbase + mi * 16 + (lane >> 2);
            const int t = nj * 8 + (lane & 3) * 2;
            if (t < mrows) {
              p.y[(size_t)(rb + t) * H + n] = __float2bfloat16(acc[mi][nj][0]);
              p.y[(size_t)(rb + t) * H + n + 8] = __float2bfloat16(acc[mi][nj][2]);
            }
            if (t + 1 < mrows) {
              p.y[(size_t)(rb + t + 1) * H + n] = __float2bfloat16(acc[mi][nj][1]);
              p.y[(size_t)(rb + t + 1) * H + n + 8] = __float2bfloat16(acc[mi][nj][3]);
            }
          }
      } else {
        cons_sync();  // (!kSH: the previous down unit's reads of a2 are done)
        float* up_s = kSH<MT> ? sm.scr : reinterpret_cast<float*>(&sm.a2[0][0]);  // [128][MT]
        float* v_s = up_s + 128 * MT;                          // [MT][128]
        const int fb = (warp & 3) * 32;
        if (warp >= 4) {
#pragma unroll
          for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nj = 0; nj < MT / 8; ++nj) {
              const int f = fb + mi * 16 + (lane >> 2);
              const int t = nj * 8 + (lane & 3) * 2;
              up_s[f * MT + t] = bf16r(acc[mi][nj][0]);
              up_s[f * MT + t + 1] = bf16r(acc[mi][nj][1]);
              up_s[(f + 8) * MT + t] = bf16r(acc[mi][nj][2]);
              up_s[(f + 8) * MT + t + 1] = bf16r(acc[mi][nj][3]);
            }
        }
        cons_sync();
        if (warp < 4) {
#pragma unroll
          for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nj = 0; nj < MT / 8; ++nj) {
              const int f = fb + mi * 16 + (lane >> 2);
              const int t = nj * 8 + (lane & 3) * 2;
              v_s[t * 128 + f] = f_swiglu1(bf16r(acc[mi][nj][0]), up_s[f * MT + t], p.limit);
              v_s[(t + 1) * 128 + f] = f_swiglu1(bf16r(acc[mi][nj][1]), up_s[f * MT + t + 1], p.limit);
              v_s[t * 128 + f + 8] = f_swiglu1(bf16r(acc[mi][nj][2]), up_s[(f + 8) * MT + t], p.limit);
              v_s[(t + 1) * 128 + f + 8] =
                  f_swiglu1(bf16r(acc[mi][nj][3]), up_s[(f + 8) * MT + t + 1], p.limit);
            }
        }
        cons_sync();
        for (int t = warp; t < mrows; t += kTConsumers) {
          const float4 v4 = *reinterpret_cast<const float4*>(v_s + t * 128 + lane * 4);
          const float v[4] = {v4.x, v4.y, v4.z, v4.w};
          float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
          amax = warp_max(amax);
          const float scale = fmaxf(amax, 1e-12f) * (1.f / 448.f);
          const float ys = __frcp_rn(scale);
          __nv_fp8x4_e4m3 packed(make_float4(div_rn(v[0], scale, ys), div_rn(v[1], scale, ys),
                                             div_rn(v[2], scale, ys), div_rn(v[3], scale, ys)));
          reinterpret_cast<__nv_fp8x4_e4m3*>(p.hq + (size_t)(rb + t) * Il + blk * 128)[lane] = packed;
          if (lane == 0) p.hs[(size_t)(rb + t) * (Il / 128) + blk] = scale;
        }
        // publish the item's hidden rows: the consumers' stores are ordered before thread 0's
        // GPU-scope release by the barrier (cumulativity), as CUTLASS's split-K semaphores do;
        // the other threads go on to the next unit without waiting for their stores
        cons_sync();
        if (tid == 0) {
          __threadfence();
          atomicAdd(done1 + cu.ii, 1);
        }
      }
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < MT / 8; ++j)
          acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
#ifdef GLM_MOE_STAMPS
      if (tid == 0) p.ctr[2 + kMoeFusedMaxItems + 4 * cu.u + 3] = (int)gtimer_lo();
#endif
      ckb = 0;
      ++seq;
    }
  }
#ifdef GLM_MOE_STAMPS
  if (tid == 0) p.ctr[2 + 5 * kMoeFusedMaxItems + 4 * blockIdx.x + 2] = (int)gtimer_lo();
#endif
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(finished, 1) == (int)gridDim.x - 1) {
      for (int i = 0; i < n_items; ++i) done1[i] = 0;
      *queue = 0;
      *finished = 0;
      __threadfence();
    }
  }
}

namespace {
// 2-D uint8 tensor map over [rows, cols] (row-major), boxes of 128 bytes x box_rows rows, 128-byte
// swizzle
CUtensorMap make_u8_map(const void* base, int64_t rows, int64_t cols, int box_rows) {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = [] {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000,
                                                cudaEnableDefault, &q));
    CHECK(fn != nullptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled not found");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }();
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols};
  cuuint32_t box[2] = {128, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  const CUresult r = encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dims,
                            strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: " + std::to_string((int)r));
  return m;
}

const CUtensorMap& u8_map(const void* base, int64_t rows, int64_t cols, int box_rows) {
  static std::mutex mu;
  static std::map<std::tuple<const void*, int64_t, int64_t, int>, CUtensorMap> maps;
  std::lock_guard<std::mutex> lk(mu);
  const auto key = std::make_tuple(base, rows, cols, box_rows);
  auto it = maps.find(key);
  if (it == maps.end()) it = maps.emplace(key, make_u8_map(base, rows, cols, box_rows)).first;
  return it->second;
}
}  // namespace

template <int MT, int ST>
static void launch_fused_tma(const MoeFusedArgs& a, int ctas, cudaStream_t st) {
  const int smem = sizeof(TmaSmem<MT, ST>) + 1024;
  static bool configured[64] = {};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  if (!configured[dev]) {
    CUDA_CHECK(cudaFuncSetAttribute(moe_fused_tma_kernel<MT, ST>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    configured[dev] = true;
  }
  const CUtensorMap t13 = u8_map(a.w13, (int64_t)a.G * 2 * a.Il, a.H, 128);
  const CUtensorMap t2 = u8_map(a.w2, (int64_t)a.G * a.H, a.Il, kFRows);
  launch_pdl(moe_fused_tma_kernel<MT, ST>, dim3(ctas), dim3(kTThreads), smem, st, a, t13, t2);
}

template <int MT>
static void launch_fused(const MoeFusedArgs& a, int ctas, cudaStream_t st) {
  const int smem = sizeof(FusedSmem<MT>);
  static bool configured[64] = {};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  if (!configured[dev]) {
    CUDA_CHECK(cudaFuncSetAttribute(moe_fused_kernel<MT>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    configured[dev] = true;
  }
  launch_pdl(moe_fused_kernel<MT>, dim3(ctas), dim3(kFThreads), smem, st, a);
}

void moe_fused_small(const MoeFusedArgs& a, int mt_rows, int ctas, cudaStream_t st) {
  CHECK(a.H % kFRows == 0 && a.Il % 128 == 0 && a.H % 128 == 0, "moe_fused: unsupported sizes");
  CHECK(mt_rows == 8 || mt_rows == 16, "moe_fused: m-tiles of 8 or 16 rows");
  static const bool tma = [] {
    const char* e = getenv("GLM_MOE_FUSED_TMA");
    return !(e && e[0] == '0');
  }();
  if (tma && a.G > 0 && a.Il <= kFMaxIl) {
    if (mt_rows == 8)
      launch_fused_tma<8, 6>(a, ctas, st);
    else
    {
      static const int st16 = [] {
        const char* e = getenv("GLM_MOE_FUSED_ST16");
        return e && atoi(e) == 5 ? 5 : 6;
      }();
      if (st16 == 5)
        launch_fused_tma<16, 5>(a, ctas, st);
      else
        launch_fused_tma<16, 6>(a, ctas, st);
    }
    return;
  }
  if (mt_rows == 8)
    launch_fused<8>(a, ctas, st);
  else
    launch_fused<16>(a, ctas, st);
}

}  // namespace k
}  // namespace glm
