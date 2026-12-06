// FP8 block-scaled GEMM for few rows (decode): D[r, n] = sum_k A[r, k] W[n, k] with 1x128
// activation scales and 128x128 weight scales. "Swap-AB" tensor-core mapping: weight rows are
// the MMA M dimension (16), rows of A (tokens) the MMA N dimension (8). One CTA computes 128
// output features for all rows of one group (expert); optional split-K over k-blocks with an
// fp32 workspace of per-split partials and a last-CTA epilogue that sums them in split order
// (deterministic). Grouped (MoE) and dense (one group) variants.
#include "pdl.cuh"
#include "fp8_small.h"
#include "reduce.cuh"

namespace glm {
namespace k {

namespace {
constexpr int kNT = 128;      // output features per CTA
constexpr int kKB = 128;      // k-block (scale block)
// cp.async ring depth: 3 stages fit 4 CTAs per SM, 6 stages 2 (more bytes in flight per CTA);
// fp8_small_deep picks
constexpr int kStages = 3;
constexpr int kStagesDeep = 6;
constexpr int kThreads = 128; // 4 warps x 32 feature rows
constexpr int kMaxMTiles = kFp8SmallMaxMTiles;  // m-tiles per group

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)),
               "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src, bool valid) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_u32(dst)),
               "l"(src), "r"(valid ? 4 : 0));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma_fp8(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// byte offset of 16B chunk c (0..7) of row r in a swizzled [rows, 128 B] tile
__device__ __forceinline__ int swz(int r, int c) { return r * kKB + ((c ^ (r & 7)) << 4); }

template <int MT, int ST>
struct Smem {
  uint8_t w[ST][kNT * kKB];
  uint8_t a[ST][MT * kKB];
  float sa[ST][MT];
  float sw[ST];
};
}  // namespace

template <int MT, int kStages>
__global__ void __launch_bounds__(kThreads) fp8_small_kernel(const SmallGemmArgs p) {
  pdl_trigger();
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Smem<MT, kStages>& sm = *reinterpret_cast<Smem<MT, kStages>*>(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int ntiles = p.N / kNT;
  const int ntile = blockIdx.x / p.splits, split = blockIdx.x % p.splits;
  // dense calls (one group, rows known on the host): the weight tiles (and their scales) of the
  // first ring stages are requested before the PDL wait -- weights never depend on earlier
  // kernels -- as one cp.async group ahead of the prologue's groups
  int wpre = 0;
  if (p.wpre && !p.offsets && !p.active && !p.num_active && p.M > 0) {
    const int KB = p.K / kKB, kb_per = (KB + p.splits - 1) / p.splits;
    const int kb0 = split * kb_per, nkb = min(KB, kb0 + kb_per) - kb0;
    const uint8_t* W = reinterpret_cast<const uint8_t*>(p.W) +
                       (size_t)blockIdx.y * p.N * p.K + (size_t)ntile * kNT * p.K;
    const float* sw = p.sw + (size_t)blockIdx.y * ntiles * KB + (size_t)ntile * KB;
    wpre = max(0, min(kStages - 1, nkb));
    for (int st = 0; st < wpre; ++st) {
#pragma unroll
      for (int i = 0; i < kNT * 8 / kThreads; ++i) {
        const int idx = tid + i * kThreads, r = idx >> 3, c = idx & 7;
        cp_async16(&sm.w[st][swz(r, c)], W + (size_t)r * p.K + (kb0 + st) * kKB + c * 16, true);
      }
      if (tid == 0) cp_async4(&sm.sw[st], sw + kb0 + st, true);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  }
  pdl_wait();
  int g = blockIdx.y, mt_item = -1;
  if (p.num_active && g >= *p.num_active) return;
  if (p.active) {
    const int item = p.active[g];
    g = item & 0xffff;
    mt_item = item >> 16;
  }
  const int r0 = p.offsets ? p.offsets[g] : 0;
  const int rows = p.offsets ? p.offsets[g + 1] - r0 : p.M;
  if (rows <= 0) return;
  const int m_first = mt_item >= 0 ? mt_item * MT : 0;
  const int m_end = mt_item >= 0 ? min(rows, m_first + MT) : rows;
  const int KB = p.K / kKB;
  const int kb_per = (KB + p.splits - 1) / p.splits;
  const int kb0 = split * kb_per, kb1 = min(KB, kb0 + kb_per);
  const uint8_t* W = reinterpret_cast<const uint8_t*>(p.W) + (size_t)g * p.N * p.K +
                     (size_t)ntile * kNT * p.K;
  const float* sw = p.sw + (size_t)g * ntiles * KB + (size_t)ntile * KB;
  const int nkb = kb1 - kb0;
  for (int m0 = m_first, mt = max(mt_item, 0); m0 < m_end; m0 += MT, ++mt) {
    const int mrows = min(MT, rows - m0);
    const int rb = r0 + m0;  // first global row of this m-tile
    const uint8_t* A = reinterpret_cast<const uint8_t*>(p.A);
    const float* sa = p.sa;
    auto arow = [&](int r) -> size_t { return p.a_rows ? p.a_rows[rb + r] : (size_t)(rb + r); };
    // this thread's A rows and scale row, resolved once per m-tile; every load of a stage
    // (weights, activations and both scales) is a cp.async of its group: no thread waits on a
    // global load inside the k loop
    constexpr int kAIt = (MT * 8 + kThreads - 1) / kThreads;
    const uint8_t* asrc[kAIt];
#pragma unroll
    for (int i = 0; i < kAIt; ++i) {
      const int r = (tid + i * kThreads) >> 3;
      asrc[i] = r < mrows ? A + arow(r) * p.K + (tid & 7) * 16 : nullptr;
    }
    const float* sasrc = tid < mrows ? sa + arow(tid) * KB : sa;
    // with_w = false: the stage's weight tile and scale are already in flight (wpre)
    auto load = [&](int kb, int stage, bool with_w = true) {
      if (with_w) {
#pragma unroll
        for (int i = 0; i < kNT * 8 / kThreads; ++i) {
          const int idx = tid + i * kThreads, r = idx >> 3, c = idx & 7;
          cp_async16(&sm.w[stage][swz(r, c)], W + (size_t)r * p.K + kb * kKB + c * 16, true);
        }
        if (tid == 0) cp_async4(&sm.sw[stage], sw + kb, true);
      }
#pragma unroll
      for (int i = 0; i < kAIt; ++i) {
        const int idx = tid + i * kThreads;
        if (idx < MT * 8)
          cp_async16(&sm.a[stage][swz(idx >> 3, idx & 7)], asrc[i] ? asrc[i] + kb * kKB : A,
                     asrc[i] != nullptr);
      }
      if (tid < MT) cp_async4(&sm.sa[stage][tid], sasrc + kb, tid < mrows);
    };
    float acc[2][MT / 8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < MT / 8; ++j)
        acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    __syncthreads();  // previous m-tile finished with the stages
    const int pre = m0 == m_first ? wpre : 0;
#pragma unroll
    for (int st = 0; st < kStages - 1; ++st) {
      if (st < nkb) load(kb0 + st, st, st >= pre);
      asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int it = 0; it < nkb; ++it) {
      const int stage = it % kStages;
      asm volatile("cp.async.wait_group %0;\n" ::"n"(kStages - 2));
      __syncthreads();
      if (it + kStages - 1 < nkb) load(kb0 + it + kStages - 1, (it + kStages - 1) % kStages);
      asm volatile("cp.async.commit_group;\n" ::);
      float blk[2][MT / 8][4];
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < MT / 8; ++j)
          blk[i][j][0] = blk[i][j][1] = blk[i][j][2] = blk[i][j][3] = 0.f;
      const uint8_t* ws = sm.w[stage];
      const uint8_t* as = sm.a[stage];
#pragma unroll
      for (int ks = 0; ks < kKB / 32; ++ks) {
        uint32_t af[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const int r = warp * 32 + mi * 16 + (lane & 15);
          ldsm_x4(af[mi], ws + swz(r, ks * 2 + (lane >> 4)));
        }
#pragma unroll
        for (int nj = 0; nj < MT / 8; ++nj) {
          uint32_t bfr[2];
          const int r = nj * 8 + (lane & 7);
          ldsm_x2(bfr, as + swz(r, ks * 2 + ((lane >> 3) & 1)));
          mma_fp8(blk[0][nj], af[0], bfr);
          mma_fp8(blk[1][nj], af[1], bfr);
        }
      }
      const float swv = sm.sw[stage];
#pragma unroll
      for (int nj = 0; nj < MT / 8; ++nj) {
        const int t0 = nj * 8 + (lane & 3) * 2;
        const float s0 = sm.sa[stage][t0] * swv, s1 = sm.sa[stage][t0 + 1] * swv;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          acc[mi][nj][0] += blk[mi][nj][0] * s0;
          acc[mi][nj][1] += blk[mi][nj][1] * s1;
          acc[mi][nj][2] += blk[mi][nj][2] * s0;
          acc[mi][nj][3] += blk[mi][nj][3] * s1;
        }
      }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    // epilogue: element (feature n, token t) -> D[rb + t, ntile*128 + n]
    const int nbase = ntile * kNT + warp * 32;
    if (p.splits == 1) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < MT / 8; ++nj) {
          const int n = nbase + mi * 16 + (lane >> 2);
          const int t = nj * 8 + (lane & 3) * 2;
          if (t < mrows) {
            p.D[(size_t)(rb + t) * p.ldd + n] = __float2bfloat16(acc[mi][nj][0]);
            p.D[(size_t)(rb + t) * p.ldd + n + 8] = __float2bfloat16(acc[mi][nj][2]);
          }
          if (t + 1 < mrows) {
            p.D[(size_t)(rb + t + 1) * p.ldd + n] = __float2bfloat16(acc[mi][nj][1]);
            p.D[(size_t)(rb + t + 1) * p.ldd + n + 8] = __float2bfloat16(acc[mi][nj][3]);
          }
        }
      continue;
    }
    // split-K: this split's fp32 partials; the last CTA of the tile sums the splits in split
    // order (not in arrival order, as float atomics would: the same inputs give the same bits),
    // writes bf16 and restores the partials / counter to zero.
    float* wsf = p.ws + ((size_t)split * p.M + rb) * p.N;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int nj = 0; nj < MT / 8; ++nj) {
        const int n = nbase + mi * 16 + (lane >> 2);
        const int t = nj * 8 + (lane & 3) * 2;
        if (t < mrows) {
          wsf[(size_t)t * p.N + n] = acc[mi][nj][0];
          wsf[(size_t)t * p.N + n + 8] = acc[mi][nj][2];
        }
        if (t + 1 < mrows) {
          wsf[(size_t)(t + 1) * p.N + n] = acc[mi][nj][1];
          wsf[(size_t)(t + 1) * p.N + n + 8] = acc[mi][nj][3];
        }
      }
    __threadfence();
    __syncthreads();
    __shared__ bool last;
    int* counter = p.counters + ((size_t)blockIdx.y * kMaxMTiles + mt) * ntiles + ntile;
    if (tid == 0) last = atomicAdd(counter, 1) == p.splits - 1;
    __syncthreads();
    if (last) {
      __threadfence();
      // 4 features per thread (float4); the loads of up to 8 splits are issued before their sums
      // (in split order) and the zero stores, which would otherwise serialize them
      const size_t vstride = (size_t)p.M * p.N / 4;
      const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int i = tid; i < mrows * (kNT / 4); i += kThreads) {
        const int t = i / (kNT / 4), n = ntile * kNT + (i % (kNT / 4)) * 4;
        float4* src = reinterpret_cast<float4*>(p.ws + (size_t)(rb + t) * p.N + n);
        float4 v = zero;
        for (int s0 = 0; s0 < p.splits; s0 += 8) {
          float4 x[8];
#pragma unroll
          for (int j = 0; j < 8; ++j)
            if (s0 + j < p.splits) x[j] = __ldcg(src + (s0 + j) * vstride);
#pragma unroll
          for (int j = 0; j < 8; ++j)
            if (s0 + j < p.splits) {
              v.x += x[j].x;
              v.y += x[j].y;
              v.z += x[j].z;
              v.w += x[j].w;
              src[(s0 + j) * vstride] = zero;
            }
        }
        bf16* d = p.D + (size_t)(rb + t) * p.ldd + n;
        d[0] = __float2bfloat16(v.x);
        d[1] = __float2bfloat16(v.y);
        d[2] = __float2bfloat16(v.z);
        d[3] = __float2bfloat16(v.w);
      }
      if (tid == 0) *counter = 0;
    }
  }
}

template <int MT, int ST>
static void launch(const SmallGemmArgs& a, int groups_y, cudaStream_t st) {
  const int smem = sizeof(Smem<MT, ST>);
  static bool configured[64] = {};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  if (!configured[dev]) {
    CUDA_CHECK(cudaFuncSetAttribute(fp8_small_kernel<MT, ST>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    configured[dev] = true;
  }
  dim3 grid((a.N / kNT) * a.splits, groups_y);
  launch_pdl(fp8_small_kernel<MT, ST>, dim3(grid), dim3(kThreads), smem, st, a);
}

template <int MT>
static void launch_st(const SmallGemmArgs& a, int groups_y, cudaStream_t st) {
  if (a.deep)
    launch<MT, kStagesDeep>(a, groups_y, st);
  else
    launch<MT, kStages>(a, groups_y, st);
}

// Rows per m-tile: groups with more rows loop over several m-tiles.
int fp8_small_tile(int max_rows, bool grouped) {
  if (grouped) return max_rows <= 8 ? 8 : 16;
  return max_rows <= 8 ? 8 : (max_rows <= 16 ? 16 : (max_rows <= 32 ? 32 : 64));
}

void fp8_small_gemm(const SmallGemmArgs& args, int groups_y, int max_rows, cudaStream_t st) {
  static const bool wpre = [] {
    const char* e = getenv("GLM_FP8_WPRE");
    return !(e && e[0] == '0');
  }();
  SmallGemmArgs a = args;
  a.wpre = wpre;
  CHECK(a.N % kNT == 0 && a.K % kKB == 0, "fp8_small: N and K must be multiples of 128");
  CHECK(a.splits == 1 || (a.ws && a.counters), "fp8_small: split-K needs a workspace");
  CHECK(a.splits == 1 || a.ws_floats == 0 || (size_t)a.splits * a.M * a.N <= a.ws_floats,
        "fp8_small: split-K partials do not fit the workspace");
  CHECK(a.splits == 1 || reinterpret_cast<uintptr_t>(a.ws) % 16 == 0,
        "fp8_small: split-K workspace must be 16-byte aligned");
  CHECK(cdiv(max_rows, fp8_small_tile(max_rows, a.offsets != nullptr)) <= kMaxMTiles,
        "fp8_small: too many rows per group");
  switch (fp8_small_tile(max_rows, a.offsets != nullptr)) {
    case 8: launch_st<8>(a, groups_y, st); break;
    case 16: launch_st<16>(a, groups_y, st); break;
    case 32: launch_st<32>(a, groups_y, st); break;
    default: launch_st<64>(a, groups_y, st); break;
  }
}

bool fp8_small_deep(int N, int splits, int groups, int sm_count) {
  // tests/bench_fp8_small_deep.py (EP4 experts): 6 stages win with up to 2 CTAs per SM (one wave
  // at the 2 CTAs per SM their shared memory allows) and with many waves; in between, the 4 CTAs
  // per SM of the 3-stage ring finish in fewer waves
  const long ctas = (long)(N / kNT) * splits * groups;
  return ctas <= 2L * sm_count || ctas >= 12L * sm_count;
}

int fp8_small_splits(int N, int K, int groups, int sm_count) {
  // at most 8 splits: the last CTA's in-order sum grows with the splits; on a B200, 16 splits ran
  // no faster than 8 at 1-8 rows and slower at 16-64 rows
  const int tiles = (N / kNT) * groups;
  const int KB = K / kKB;
  int s = 1;
  while (tiles * s * 2 <= sm_count && s * 2 <= KB / 2 && s * 2 <= 8) s *= 2;
  return s;
}

}  // namespace k
}  // namespace glm
