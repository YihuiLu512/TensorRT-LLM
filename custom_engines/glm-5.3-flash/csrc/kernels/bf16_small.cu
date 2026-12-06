// BF16 GEMM for few rows (decode): D[r, n] = sum_k A[r, k] W[n, k]. "Swap-AB" tensor-core
// mapping: weight rows are the MMA M dimension (16), rows of A (tokens) the MMA N dimension (8).
// 64-element k-blocks stream through a 4-stage cp.async pipeline; one CTA computes 128 output
// features (any N: the tail is masked) for all rows, looping over m-tiles. Optional split-K
// with a deterministic reduction: every split writes fp32 partials and the last CTA of a tile
// sums them in split order.
#include "pdl.cuh"
#include "bf16_small.h"

namespace glm {
namespace k {

namespace {
constexpr int kNT = 128;      // output features per CTA
constexpr int kKE = 64;       // k elements per stage
constexpr int kRowB = 128;    // bytes per smem tile row (64 bf16)
constexpr int kStages = 4;
constexpr int kThreads = 128; // 4 warps x 32 feature rows
constexpr int kMaxMTiles = 8;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)),
               "l"(src), "r"(valid ? 16 : 0));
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
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// byte offset of 16B chunk c (0..7) of row r in a swizzled [rows, 128 B] tile
__device__ __forceinline__ int swz(int r, int c) { return r * kRowB + ((c ^ (r & 7)) << 4); }

template <int MT>
struct Smem {
  uint8_t w[kStages][kNT * kRowB];
  uint8_t a[kStages][MT * kRowB];
};
}  // namespace

template <int MT>
__global__ void __launch_bounds__(kThreads) bf16_small_kernel(const Bf16SmallArgs p) {
  pdl_entry();
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Smem<MT>& sm = *reinterpret_cast<Smem<MT>*>(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int ntiles = cdiv(p.N, kNT);
  const int ntile = blockIdx.x / p.splits, split = blockIdx.x % p.splits;
  const int KB = p.K / kKE;
  const int kb_per = cdiv(KB, p.splits);
  const int kb0 = split * kb_per, kb1 = min(KB, kb0 + kb_per);
  const int nkb = max(0, kb1 - kb0);
  const int n0 = ntile * kNT;
  const bf16* W = p.W + (size_t)n0 * p.ldw;
  auto store = [&](int row, int n, float v) {
    if (p.d_f32)
      static_cast<float*>(p.D)[(size_t)row * p.ldd + n] = v;
    else
      static_cast<bf16*>(p.D)[(size_t)row * p.ldd + n] = __float2bfloat16(v);
  };
  for (int m0 = 0, mt = 0; m0 < p.M; m0 += MT, ++mt) {
    const int mrows = min(MT, p.M - m0);
    const bf16* A = p.A + (size_t)m0 * p.lda;
    auto load = [&](int kb, int stage) {
#pragma unroll
      for (int i = 0; i < kNT * 8 / kThreads; ++i) {
        const int idx = tid + i * kThreads, r = idx >> 3, c = idx & 7;
        const bool ok = n0 + r < p.N;
        cp_async16(&sm.w[stage][swz(r, c)],
                   ok ? W + (size_t)r * p.ldw + kb * kKE + c * 8 : p.W, ok);
      }
#pragma unroll
      for (int i = 0; i < (MT * 8 + kThreads - 1) / kThreads; ++i) {
        const int idx = tid + i * kThreads;
        if (idx < MT * 8) {
          const int r = idx >> 3, c = idx & 7;
          const bool ok = r < mrows;
          cp_async16(&sm.a[stage][swz(r, c)],
                     ok ? A + (size_t)r * p.lda + kb * kKE + c * 8 : p.A, ok);
        }
      }
    };
    float acc[2][MT / 8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < MT / 8; ++j)
        acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    __syncthreads();  // previous m-tile finished with the stages
#pragma unroll
    for (int st = 0; st < kStages - 1; ++st) {
      if (st < nkb) load(kb0 + st, st);
      asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int it = 0; it < nkb; ++it) {
      const int stage = it % kStages;
      asm volatile("cp.async.wait_group %0;\n" ::"n"(kStages - 2));
      __syncthreads();
      if (it + kStages - 1 < nkb) load(kb0 + it + kStages - 1, (it + kStages - 1) % kStages);
      asm volatile("cp.async.commit_group;\n" ::);
      const uint8_t* ws = sm.w[stage];
      const uint8_t* as = sm.a[stage];
#pragma unroll
      for (int ks = 0; ks < kRowB / 32; ++ks) {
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
          mma_bf16(acc[0][nj], af[0], bfr);
          mma_bf16(acc[1][nj], af[1], bfr);
        }
      }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    // fragment element (feature n, token t): c0 (n, t), c1 (n, t + 1), c2 (n + 8, t),
    // c3 (n + 8, t + 1)
    const int nbase = n0 + warp * 32;
    if (p.splits == 1) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < MT / 8; ++nj) {
          const int n = nbase + mi * 16 + (lane >> 2);
          const int t = nj * 8 + (lane & 3) * 2;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int tt = t + (e & 1), nn = n + (e >> 1) * 8;
            if (tt < mrows && nn < p.N) store(m0 + tt, nn, acc[mi][nj][e]);
          }
        }
      continue;
    }
    // split-K: fp32 partials of this split; the last CTA of the tile reduces in split order
    float* part = p.ws + ((size_t)split * p.M + m0) * p.N;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int nj = 0; nj < MT / 8; ++nj) {
        const int n = nbase + mi * 16 + (lane >> 2);
        const int t = nj * 8 + (lane & 3) * 2;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int tt = t + (e & 1), nn = n + (e >> 1) * 8;
          if (tt < mrows && nn < p.N) part[(size_t)tt * p.N + nn] = acc[mi][nj][e];
        }
      }
    __threadfence();
    __syncthreads();
    __shared__ bool last;
    int* counter = p.counters + (size_t)mt * ntiles + ntile;
    if (tid == 0) last = atomicAdd(counter, 1) == p.splits - 1;
    __syncthreads();
    if (last) {
      __threadfence();
      for (int i = tid; i < mrows * kNT; i += kThreads) {
        const int t = i / kNT, n = n0 + i % kNT;
        if (n >= p.N) continue;
        float v = 0.f;
        for (int s = 0; s < p.splits; ++s)
          v += __ldcg(p.ws + ((size_t)s * p.M + m0 + t) * p.N + n);
        store(m0 + t, n, v);
      }
      if (tid == 0) *counter = 0;
    }
  }
}

template <int MT>
static void launch(const Bf16SmallArgs& a, cudaStream_t st) {
  const int smem = sizeof(Smem<MT>);
  static bool configured[64] = {};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  if (!configured[dev]) {
    CUDA_CHECK(cudaFuncSetAttribute(bf16_small_kernel<MT>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    configured[dev] = true;
  }
  launch_pdl(bf16_small_kernel<MT>, dim3(cdiv(a.N, kNT) * a.splits), dim3(kThreads), smem, st, a);
}

static int tile_rows(int M) { return M <= 8 ? 8 : (M <= 16 ? 16 : (M <= 32 ? 32 : 64)); }

size_t bf16_small_ws_floats(int M, int N, int splits) {
  return splits > 1 ? (size_t)splits * M * N : 0;
}
int bf16_small_counters(int M, int N) {
  return (int)cdiv(M, tile_rows(M)) * (int)cdiv(N, kNT);
}

int bf16_small_splits(int M, int N, int K, int sm_count) {
  // enough CTAs to stream the weights with every SM; few splits for many rows (the in-order
  // reduction of the partials grows with splits x rows)
  const int tiles = (int)cdiv(N, kNT);
  const int KB = K / kKE;
  int s = 1;
  while (tiles * s * 2 <= 2 * sm_count && s * 2 <= KB / 2 && s * 2 * M <= 128) s *= 2;
  return s;
}

void bf16_small_gemm(const Bf16SmallArgs& a, cudaStream_t st) {
  if (a.M == 0) return;
  CHECK(a.M <= kBf16SmallMaxRows, "bf16_small: at most 64 rows");
  CHECK(a.K % kKE == 0 && a.lda % 8 == 0 && a.ldw % 8 == 0, "bf16_small: K / strides alignment");
  CHECK(a.splits == 1 || (a.ws && a.counters), "bf16_small: split-K needs a workspace");
  CHECK(cdiv(a.M, tile_rows(a.M)) <= kMaxMTiles, "bf16_small: too many m-tiles");
  switch (tile_rows(a.M)) {
    case 8: launch<8>(a, st); break;
    case 16: launch<16>(a, st); break;
    case 32: launch<32>(a, st); break;
    default: launch<64>(a, st); break;
  }
}

}  // namespace k
}  // namespace glm
