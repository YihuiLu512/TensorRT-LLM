// Probe of the NVFP4 tensor-core path (fp4_umma.cuh) for the unit tests: one CTA computes
// D[128, N] = sum_k A[r, k] B[n, k] (block scales applied, global scales not) for
//   A: 128 rows of packed e2m1 [128][K/2], scales in the CUTLASS layout of a [128, K] operand,
//   B: N rows [N][K/2], row-major scales [N][K/16].
// It stages every 256-value k-tile through shared memory with plain copies, then one thread copies
// the scale atoms into tensor memory and issues the four K = 64 MMAs.
#include <cuda.h>
#include <cudaTypedefs.h>

#include <algorithm>

#include "cute/arch/copy_sm90_tma.hpp"
#include "fp4_umma.cuh"
#include "nvfp4.h"

namespace glm {
namespace k {

namespace {
using namespace fp4mma;
using Barrier = cutlass::arch::ClusterBarrier;
constexpr int kAccCol = 0, kSfaCol = 32, kSfbCol = 48, kTmemCols = 64;

template <int N>
struct ProbeSmem {
  uint8_t a[128 * 128];      // one k-tile of A, 128-byte swizzle
  uint8_t b[(N + 7) / 8 * 1024];  // N rows (whole 8-row swizzle groups)
  uint8_t sfa[4][512];
  uint8_t sfb[4][512];
  uint64_t bar;
  uint32_t tmem;
};

template <int N>
__global__ void __launch_bounds__(128, 1) fp4_probe_kernel(const uint8_t* __restrict__ A,
                                                           const uint8_t* __restrict__ sfa,
                                                           const uint8_t* __restrict__ B,
                                                           const uint8_t* __restrict__ sfb,
                                                           float* __restrict__ D, int K,
                                                           int mode) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t pad = (1024u - (smem_u32(smem_raw) & 1023u)) & 1023u;
  ProbeSmem<N>& sm = *reinterpret_cast<ProbeSmem<N>*>(smem_raw + pad);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    Barrier::init(&sm.bar, 1);
    cutlass::arch::fence_barrier_init();
  }
  const bool dbg = mode & 16;
  if (dbg && tid == 0) printf("probe: start\n");
  cute::TMEM::Allocator1Sm alloc{};
  if (warp == 0) alloc.allocate(kTmemCols, &sm.tmem);
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const uint32_t tmem = sm.tmem;
  if (dbg && tid == 0) printf("probe: tmem %x\n", tmem);
  const int KT = K / 256, nb = K / 16;
  for (int kt = 0; kt < KT; ++kt) {
    for (int i = tid; i < 128 * 8; i += 128) {
      const int r = i >> 3, c = i & 7;
      *reinterpret_cast<uint4*>(sm.a + swz128(r, c)) =
          *reinterpret_cast<const uint4*>(A + (size_t)r * (K / 2) + kt * 128 + c * 16);
    }
    for (int i = tid; i < N * 8; i += 128) {
      const int r = i >> 3, c = i & 7;
      *reinterpret_cast<uint4*>(sm.b + swz128(r, c)) =
          *reinterpret_cast<const uint4*>(B + (size_t)r * (K / 2) + kt * 128 + c * 16);
    }
    for (int i = tid; i < 4 * 512 / 16; i += 128)  // the 128-row tile's 4 atoms: contiguous
      reinterpret_cast<uint4*>(sm.sfa[0])[i] =
          reinterpret_cast<const uint4*>(sfa + (size_t)(kt * 4) * 512)[i];
    for (int i = tid; i < 4 * 512 / 16; i += 128)
      reinterpret_cast<uint4*>(sm.sfb[0])[i] = make_uint4(0, 0, 0, 0);
    __syncthreads();
    for (int i = tid; i < N * 4; i += 128) {  // token n, atom j: its 4 scales at n * 16
      const int n = i >> 2, j = i & 3;
      // mode 64: one buffer, row n = its 16 scales of the k-tile
      uint8_t* dst = (mode & 64) ? sm.sfb[0] + n * 16 + j * 4 : sm.sfb[j] + n * 16;
      *reinterpret_cast<uint32_t*>(dst) =
          *reinterpret_cast<const uint32_t*>(sfb + (size_t)n * nb + kt * 16 + j * 4);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (warp == 0) {
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      if ((mode & 1) && cute::elect_one_sync()) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sf_copy(tmem + kSfaCol + 4 * j, smem_u32(sm.sfa[j]));
          if (!(mode & 64) || j == 0) sf_copy(tmem + kSfbCol + 4 * j, smem_u32(sm.sfb[j]));
        }
      }
      __syncwarp();
      if (mode & 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          mma<N>(desc_k_sw128(smem_u32(sm.a) + 32 * j), desc_k_sw128(smem_u32(sm.b) + 32 * j),
                 tmem + kAccCol + ((mode & 32) ? 8 : 0), kt > 0 || j > 0, tmem + kSfaCol + 4 * j,
                 tmem + kSfbCol + ((mode & 64) ? j : 4 * j));
      }
      if (dbg && lane == 0) printf("probe: kt %d issued\n", kt);
      cutlass::arch::umma_arrive(&sm.bar);
      __syncwarp();
      if (dbg && lane == 0) printf("probe: kt %d committed\n", kt);
    }
    if (!(mode & 4)) Barrier::wait(&sm.bar, kt & 1);
    if (dbg && tid == 0) printf("probe: kt %d waited\n", kt);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  }
  // row 32 w + lane of the tile: its N outputs
  float v[16];
  const uint32_t taddr = tmem + ((uint32_t)(32 * warp) << 16) + kAccCol + ((mode & 32) ? 8 : 0);
  if constexpr (N == 8)
    tmem_ld8(taddr, v);
  else
    tmem_ld16(taddr, v);
  tmem_wait_ld();
#pragma unroll
  for (int n = 0; n < N; ++n) D[(size_t)(32 * warp + lane) * N + n] = v[n];
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (warp == 0) {
    alloc.release_allocation_lock();
    alloc.free(tmem, kTmemCols);
  }
}
int probe_mode() {  // diagnostic (GLM_PROBE_MODE): 1 = scale copies, 2 = MMAs, 3 = both
  const char* e = getenv("GLM_PROBE_MODE");
  return e ? atoi(e) : 3;
}
// MMA issue microbenchmark: every CTA issues `iters` k-tiles (four K-steps each) on shared-memory
// operands (no global traffic) through a 4-stage commit ring, as the fused MoE kernel's MMA warp
// does. mode bits: 1 scale-atom copies (8 tcgen05.cp per k-tile; with 64 only the 4 A atoms after
// the first k-tile), 2 MMAs, 8 BF16 kind::f16 MMAs
// (else NVFP4 block-scaled). out[cta] = ns for the whole loop.
__global__ void __launch_bounds__(128, 1) mma_bench_kernel(int N, int iters, int mode,
                                                           unsigned long long* out) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t pad = (1024u - (smem_u32(smem_raw) & 1023u)) & 1023u;
  uint8_t* base = smem_raw + pad;
  constexpr int S = 4, kA = 128 * 128, kB = 256 * 128, kSf = 4096;
  uint8_t* a = base;                    // [S][kA]
  uint8_t* b = a + S * kA;              // [S][kB]
  uint8_t* sf = b + S * kB;             // [S][kSf]
  uint64_t* bar = reinterpret_cast<uint64_t*>(sf + S * kSf);
  uint32_t* tm = reinterpret_cast<uint32_t*>(bar + S);
  const int tid = threadIdx.x, warp = tid >> 5;
  for (int i = tid; i < (S * (kA + kB + kSf)) / 16; i += 128)
    reinterpret_cast<uint4*>(base)[i] = make_uint4(0x22222222u, 0x22222222u, 0x22222222u, 0x22222222u);
  if (tid == 0) {
    for (int i = 0; i < S; ++i) Barrier::init(&bar[i], 1);
    cutlass::arch::fence_barrier_init();
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  cute::TMEM::Allocator1Sm alloc{};
  if (warp == 0) alloc.allocate(512, tm);
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const uint32_t tmem = *tm;
  unsigned long long t0 = 0, t1 = 0;
  if (warp == 0) {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    // mode 128: the scale atoms of k-tile i + 1 are copied (into the other parity's columns)
    // before the MMAs of k-tile i, so no MMA waits on a copy issued just before it.
    // mode 256 / 512: the scale atoms of 2 / 4 k-tiles copied in one burst, then their MMAs (one
    // switch of the tensor pipe between copies and MMAs per group instead of per k-tile)
    const bool ahead = mode & 128;
    const int grp = (mode & 512) ? 4 : ((mode & 256) ? 2 : 1);
    if (mode & 1024) {
      // lean issue: descriptors precomputed (stage / K-step offsets added to the start address
      // field, in 16-byte units), one elected thread issues the k-tile's copies and MMAs
      const uint32_t sfa = tmem + 256, sfb = tmem + 256 + 16;
      const uint64_t da0 = desc_k_sw128(smem_u32(a)), db0 = desc_k_sw128(smem_u32(b));
      const uint64_t ds0 = desc_sf_atom(smem_u32(sf));
      cute::UMMA::InstrDescriptorBlockScaled d = cute::UMMA::make_instr_desc_block_scaled<
          cutlass::float_e2m1_t, cutlass::float_e2m1_t, float, cutlass::float_ue4m3_t, 128, 8,
          cute::UMMA::Major::K, cute::UMMA::Major::K>();
      d.n_dim_ = N >> 3;
      const uint32_t idh = uint32_t(cute::UMMA::make_runtime_instr_desc_block_scaled(d, sfa, sfb) >> 32);
      for (int i = 0; i < iters; ++i) {
        const int s = i % S;
        if (i >= S) Barrier::wait(&bar[s], ((i / S) - 1) & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if (cute::elect_one_sync()) {
          if (mode & 1) {
            const uint64_t ds = ds0 + (uint64_t)((s * kSf) >> 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n" ::"r"(sfa + 4 * j),
                           "l"(ds + (uint64_t)((512 * j) >> 4)));
              asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n" ::"r"(sfb + 4 * j),
                           "l"(ds + (uint64_t)((2048 + 512 * j) >> 4)));
            }
          }
          const uint64_t da = da0 + (uint64_t)((s * kA) >> 4), db = db0 + (uint64_t)((s * kB) >> 4);
#pragma unroll
          for (int j = 0; j < 4; ++j)
            asm volatile(
                "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
                "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, "
                "[%5], [%6], p;\n}\n" ::"r"(tmem),
                "l"(da + 2 * j), "l"(db + 2 * j), "r"(idh), "r"((i > 0 || j > 0) ? 1u : 0u),
                "r"(sfa + 4 * j), "r"(sfb + 4 * j));
        }
        __syncwarp();
        cutlass::arch::umma_arrive(&bar[s]);
      }
    } else if (grp > 1) {
      // groups double-buffered (barrier and columns of group gi & 1); stage contents never change
      for (int i = 0, gi = 0; i < iters; i += grp, ++gi) {
        const int gb = gi & 1;
        if (gi >= 2) Barrier::wait(&bar[gb], ((gi >> 1) - 1) & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if ((mode & 1) && cute::elect_one_sync()) {
          for (int g = 0; g < grp; ++g) {
            const int s = (i + g) % S;
            const uint32_t fa = tmem + 256 + 128 * gb + 32 * g, fb = fa + 16;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              sf_copy(fa + 4 * j, smem_u32(sf + s * kSf + 512 * j));
              if (!(mode & 64) || gi < 2) sf_copy(fb + 4 * j, smem_u32(sf + s * kSf + 2048 + 512 * j));
            }
          }
        }
        __syncwarp();
        for (int g = 0; g < grp; ++g) {
          const int s = (i + g) % S;
          const uint32_t a0 = smem_u32(a + s * kA), b0 = smem_u32(b + s * kB);
          const uint32_t fa = tmem + 256 + 128 * gb + 32 * g, fb = fa + 16;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            cute::UMMA::InstrDescriptorBlockScaled d = cute::UMMA::make_instr_desc_block_scaled<
                cutlass::float_e2m1_t, cutlass::float_e2m1_t, float, cutlass::float_ue4m3_t, 128,
                8, cute::UMMA::Major::K, cute::UMMA::Major::K>();
            d.n_dim_ = N >> 3;
            const uint64_t id = cute::UMMA::make_runtime_instr_desc_block_scaled(d, fa + 4 * j, fb + 4 * j);
            if (cute::elect_one_sync())
              asm volatile(
                  "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
                  "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, "
                  "[%5], [%6], p;\n}\n" ::"r"(tmem),
                  "l"(desc_k_sw128(a0 + 32 * j)), "l"(desc_k_sw128(b0 + 32 * j)),
                  "r"(uint32_t(id >> 32)), "r"((i > 0 || g > 0 || j > 0) ? 1u : 0u), "r"(fa + 4 * j),
                  "r"(fb + 4 * j));
          }
        }
        cutlass::arch::umma_arrive(&bar[gb]);
      }
      const int ng = iters / grp;
      for (int gi = std::max(0, ng - 2); gi < ng; ++gi) Barrier::wait(&bar[gi & 1], (gi >> 1) & 1);
    }
    for (int i = 0; i < ((grp > 1 || (mode & 1024)) ? 0 : iters); ++i) {
      const int s = i % S;
      const uint32_t sfa = tmem + 256 + (ahead ? 32 * (i & 1) : 0), sfb = sfa + 16;
      if (i >= S) Barrier::wait(&bar[s], ((i / S) - 1) & 1);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      const uint32_t a0 = smem_u32(a + s * kA), b0 = smem_u32(b + s * kB);
      if (ahead && (mode & 1)) {
        if (cute::elect_one_sync()) {
          for (int kk = (i == 0 ? 0 : 1); kk <= 1; ++kk) {
            if (i + kk >= iters) break;
            const int s2 = (i + kk) % S;
            const uint32_t fa = tmem + 256 + 32 * ((i + kk) & 1), fb = fa + 16;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              sf_copy(fa + 4 * j, smem_u32(sf + s2 * kSf + 512 * j));
              if (!(mode & 64) || i + kk == 0) sf_copy(fb + 4 * j, smem_u32(sf + s2 * kSf + 2048 + 512 * j));
            }
          }
        }
      } else if ((mode & 1) && cute::elect_one_sync()) {
        if (mode & 32) {  // (timing) 128x256b copies: 2 atoms' columns per instruction
#pragma unroll
          for (int j = 0; j < 4; j += 2) {
            asm volatile("tcgen05.cp.cta_group::1.128x256b [%0], %1;\n" ::"r"(sfa + 4 * j),
                         "l"(desc_sf_atom(smem_u32(sf + s * kSf + 512 * j))));
            asm volatile("tcgen05.cp.cta_group::1.128x256b [%0], %1;\n" ::"r"(sfb + 4 * j),
                         "l"(desc_sf_atom(smem_u32(sf + s * kSf + 2048 + 512 * j))));
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            sf_copy(sfa + 4 * j, smem_u32(sf + s * kSf + 512 * j));
            // mode 64: the B operand's atoms stay in tensor memory (copied once, as for an
            // operand shared by every unit): only the A atoms per k-tile
            if (!(mode & 64) || i == 0) sf_copy(sfb + 4 * j, smem_u32(sf + s * kSf + 2048 + 512 * j));
          }
        }
      }
      __syncwarp();
      if (mode & 2) {
        if (mode & 8) {
          cute::UMMA::InstrDescriptor d =
              cute::UMMA::make_instr_desc<cutlass::bfloat16_t, cutlass::bfloat16_t, float, 128, 16,
                                          cute::UMMA::Major::K, cute::UMMA::Major::K>();
          d.n_dim_ = N >> 3;
          const uint32_t id = static_cast<uint32_t>(d);
#pragma unroll
          for (int j = 0; j < 4; ++j)
            if (cute::elect_one_sync())
              asm volatile(
                  "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
                  "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::"r"(tmem),
                  "l"(desc_k_sw128(a0 + 32 * j)), "l"(desc_k_sw128(b0 + 32 * j)), "r"(id),
                  "r"((i > 0 || j > 0) ? 1u : 0u));
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            cute::UMMA::InstrDescriptorBlockScaled d = cute::UMMA::make_instr_desc_block_scaled<
                cutlass::float_e2m1_t, cutlass::float_e2m1_t, float, cutlass::float_ue4m3_t, 128,
                8, cute::UMMA::Major::K, cute::UMMA::Major::K>();
            d.n_dim_ = N >> 3;
            const uint64_t id =
                cute::UMMA::make_runtime_instr_desc_block_scaled(d, sfa + 4 * j, sfb + 4 * j);
            if (cute::elect_one_sync())
              asm volatile(
                  "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
                  "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, "
                  "[%5], [%6], p;\n}\n" ::"r"(tmem),
                  "l"(desc_k_sw128(a0 + 32 * j)), "l"(desc_k_sw128(b0 + 32 * j)),
                  "r"(uint32_t(id >> 32)), "r"((i > 0 || j > 0) ? 1u : 0u), "r"(sfa + 4 * j),
                  "r"(sfb + 4 * j));
          }
        }
      }
      cutlass::arch::umma_arrive(&bar[s]);
    }
    if (grp == 1)
      for (int i = std::max(0, iters - S); i < iters; ++i) Barrier::wait(&bar[i % S], (i / S) & 1);
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    if (cute::elect_one_sync()) out[blockIdx.x] = t1 - t0;
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (warp == 0) {
    alloc.release_allocation_lock();
    alloc.free(tmem, 512);
  }
}
// mma_bench2: the NVFP4 MMA issue rate with variants (k-tiles of four K = 64 MMAs, no global
// traffic, 4-stage commit ring): mode bit 1 scale copies (8 per k-tile), 2 MMAs, 4 A operand from
// tensor memory (columns 320..351; else shared memory), 16 the four MMAs of a k-tile into four
// different accumulators (else one), 64 M = 64 kind::f16 (else block-scaled M = 128 fp4).
// out[cta] = ns for the loop.
__global__ void __launch_bounds__(128, 1) mma_bench2_kernel(int N, int iters, int mode,
                                                            unsigned long long* out) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t pad = (1024u - (smem_u32(smem_raw) & 1023u)) & 1023u;
  uint8_t* base = smem_raw + pad;
  constexpr int S = 4, kA = 128 * 128, kB = 256 * 128, kSf = 4096;
  uint8_t* a = base;
  uint8_t* b = a + S * kA;
  uint8_t* sf = b + S * kB;
  uint64_t* bar = reinterpret_cast<uint64_t*>(sf + S * kSf);  // [4 warps][S]
  uint32_t* tm = reinterpret_cast<uint32_t*>(bar + 4 * S);
  const int tid = threadIdx.x, warp = tid >> 5;
  // mode bit 128: warps 0..nw-1 (nw = mode >> 8, default 4) each issue their own MMA stream (own
  // accumulator columns 64 w.., own commit ring), iters k-tiles split between them
  const int nw = (mode & 128) ? ((mode >> 8) ? (mode >> 8) : 4) : 1;
  for (int i = tid; i < (S * (kA + kB + kSf)) / 16; i += 128)
    reinterpret_cast<uint4*>(base)[i] = make_uint4(0x22222222u, 0x22222222u, 0x22222222u, 0x22222222u);
  if (tid == 0) {
    for (int i = 0; i < 4 * S; ++i) Barrier::init(&bar[i], 1);
    cutlass::arch::fence_barrier_init();
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  cute::TMEM::Allocator1Sm alloc{};
  if (warp == 0) alloc.allocate(512, tm);
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const uint32_t tmem = *tm;
  __shared__ unsigned long long t_beg, t_end[4];
  if (tid == 0) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_beg));
  __syncthreads();
  if (warp < nw) {
    uint64_t* wb = bar + warp * S;
    const uint32_t sfa = tmem + 256, sfb = tmem + 256 + 16, ta = tmem + 320;
    const uint32_t dbase = tmem + (nw > 1 ? 64u * warp : 0u);
    const int my = iters / nw;
    for (int i = 0; i < my; ++i) {
      const int s = i % S;
      if (i >= S) Barrier::wait(&wb[s], ((i / S) - 1) & 1);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      const uint32_t a0 = smem_u32(a + s * kA), b0 = smem_u32(b + s * kB);
      if ((mode & 1) && cute::elect_one_sync()) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sf_copy(sfa + 4 * j, smem_u32(sf + s * kSf + 512 * j));
          sf_copy(sfb + 4 * j, smem_u32(sf + s * kSf + 2048 + 512 * j));
        }
      }
      __syncwarp();
      if (mode & 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t d = dbase + ((mode & 16) ? (uint32_t)(j * 16) : 0u);
          const uint32_t acc = (mode & 16) ? (i > 0 ? 1u : 0u) : ((i > 0 || j > 0) ? 1u : 0u);
          if (mode & 64) {
            cute::UMMA::InstrDescriptor dd =
                cute::UMMA::make_instr_desc<cutlass::bfloat16_t, cutlass::bfloat16_t, float, 128, 16,
                                            cute::UMMA::Major::K, cute::UMMA::Major::K>();
            dd.n_dim_ = N >> 3;
            const uint32_t id = static_cast<uint32_t>(dd);
            if (cute::elect_one_sync())
              asm volatile(
                  "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
                  "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::"r"(d),
                  "l"(desc_k_sw128(a0 + 32 * j)), "l"(desc_k_sw128(b0 + 32 * j)), "r"(id), "r"(acc));
            continue;
          }
          cute::UMMA::InstrDescriptorBlockScaled dsc = cute::UMMA::make_instr_desc_block_scaled<
              cutlass::float_e2m1_t, cutlass::float_e2m1_t, float, cutlass::float_ue4m3_t, 128, 8,
              cute::UMMA::Major::K, cute::UMMA::Major::K>();
          dsc.n_dim_ = N >> 3;
          const uint64_t id =
              cute::UMMA::make_runtime_instr_desc_block_scaled(dsc, sfa + 4 * j, sfb + 4 * j);
          if (mode & 4) {
            if (cute::elect_one_sync())
              asm volatile(
                  "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
                  "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], [%1], %2, %3, "
                  "[%5], [%6], p;\n}\n" ::"r"(d),
                  "r"(ta + 8 * j), "l"(desc_k_sw128(b0 + 32 * j)), "r"(uint32_t(id >> 32)), "r"(acc),
                  "r"(sfa + 4 * j), "r"(sfb + 4 * j));
          } else {
            if (cute::elect_one_sync())
              asm volatile(
                  "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
                  "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, "
                  "[%5], [%6], p;\n}\n" ::"r"(d),
                  "l"(desc_k_sw128(a0 + 32 * j)), "l"(desc_k_sw128(b0 + 32 * j)),
                  "r"(uint32_t(id >> 32)), "r"(acc), "r"(sfa + 4 * j), "r"(sfb + 4 * j));
          }
        }
      }
      cutlass::arch::umma_arrive(&wb[s]);
    }
    for (int i = (my > S ? my - S : 0); i < my; ++i) Barrier::wait(&wb[i % S], (i / S) & 1);
    if (cute::elect_one_sync()) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_end[warp]));
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (tid == 0) {
    unsigned long long te = 0;
    for (int w = 0; w < nw; ++w) te = te > t_end[w] ? te : t_end[w];
    out[blockIdx.x] = te - t_beg;
  }
  if (warp == 0) {
    alloc.release_allocation_lock();
    alloc.free(tmem, 512);
  }
}
}  // namespace

// TMA streaming microbenchmark: CTA c streams `units` row blocks (box_rows rows of a [rows, cols]
// uint8 matrix, 128-byte k-tiles over all cols) through `stages` stage buffers of box_rows x 128 B,
// a consumer warp releasing each stage as soon as it lands. out[cta] = ns.
__global__ void __launch_bounds__(64, 1) tma_bench_kernel(const __grid_constant__ CUtensorMap tm,
                                                          int box_rows, int kt_per_unit, int units,
                                                          int stages, int unit_stride,
                                                          unsigned long long* out) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t pad = (1024u - (smem_u32(smem_raw) & 1023u)) & 1023u;
  uint8_t* buf = smem_raw + pad;
  const int sb = box_rows * 128;
  uint64_t* full = reinterpret_cast<uint64_t*>(buf + stages * sb);
  uint64_t* empty = full + 16;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int i = 0; i < stages; ++i) {
      Barrier::init(&full[i], 1);
      Barrier::init(&empty[i], 1);
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  unsigned long long t0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  const int total = units * kt_per_unit;
  if (warp == 0 && lane == 0) {
    int s = 0, ph = 0;
    for (int i = 0; i < total; ++i) {
      const int u = i / kt_per_unit, kt = i % kt_per_unit;
      Barrier::wait(&empty[s], ph ^ 1);
      cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(&full[s], sb);
      const int row = (blockIdx.x * unit_stride + u) * box_rows;
      cute::SM90_TMA_LOAD_2D::copy(&tm, &full[s],
                                   static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST),
                                   buf + s * sb, kt * 128, row);
      if (++s == stages) {
        s = 0;
        ph ^= 1;
      }
    }
  } else if (warp == 1 && lane == 0) {
    int s = 0, ph = 0;
    for (int i = 0; i < total; ++i) {
      Barrier::wait(&full[s], ph);
      Barrier::arrive(&empty[s]);
      if (++s == stages) {
        s = 0;
        ph ^= 1;
      }
    }
    unsigned long long t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    out[blockIdx.x] = t1 - t0;
  }
}

void tma_bench(const void* base, int64_t rows, int64_t cols, int box_rows, int units, int stages,
               int ctas, unsigned long long* out, cudaStream_t st) {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = [] {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult qr;
    CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000,
                                                cudaEnableDefault, &qr));
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }();
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols};
  cuuint32_t box[2] = {128, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CHECK(encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dims, strides, box,
               es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
               CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
        "encode");
  const int smem = stages * box_rows * 128 + 2 * 16 * 8 + 1024;
  CUDA_CHECK(cudaFuncSetAttribute(tma_bench_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  smem));
  tma_bench_kernel<<<ctas, 64, smem, st>>>(m, box_rows, (int)(cols / 128), units, stages, units,
                                           out);
  CUDA_CHECK(cudaGetLastError());
}

void mma_bench(int N, int iters, int mode, int ctas, unsigned long long* out, cudaStream_t st) {
  const int smem = 4 * (128 * 128 + 256 * 128 + 4096) + 4 * 8 + 16 + 1024;
  CUDA_CHECK(cudaFuncSetAttribute(mma_bench_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  smem));
  mma_bench_kernel<<<ctas, 128, smem, st>>>(N, iters, mode, out);
  CUDA_CHECK(cudaGetLastError());
}

void mma_bench2(int N, int iters, int mode, int ctas, unsigned long long* out, cudaStream_t st) {
  const int smem = 4 * (128 * 128 + 256 * 128 + 4096) + 16 * 8 + 16 + 1024;
  CUDA_CHECK(cudaFuncSetAttribute(mma_bench2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  smem));
  mma_bench2_kernel<<<ctas, 128, smem, st>>>(N, iters, mode, out);
  CUDA_CHECK(cudaGetLastError());
}

void fp4_probe(const uint8_t* A, const uint8_t* sfa, const uint8_t* B, const uint8_t* sfb,
               float* D, int N, int K, cudaStream_t st) {
  CHECK(K % 256 == 0 && (N == 8 || N == 16), "fp4_probe: K % 256, N 8 or 16");
  if (N == 8) {
    const size_t smem = sizeof(ProbeSmem<8>) + 1024;
    CUDA_CHECK(cudaFuncSetAttribute(fp4_probe_kernel<8>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    fp4_probe_kernel<8><<<1, 128, smem, st>>>(A, sfa, B, sfb, D, K, probe_mode());
  } else {
    const size_t smem = sizeof(ProbeSmem<16>) + 1024;
    CUDA_CHECK(cudaFuncSetAttribute(fp4_probe_kernel<16>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    fp4_probe_kernel<16><<<1, 128, smem, st>>>(A, sfa, B, sfb, D, K, probe_mode());
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace k
}  // namespace glm
