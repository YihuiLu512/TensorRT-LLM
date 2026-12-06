// FP8 block-scaled GEMV for few rows (decode): D[M, N] = A[M, K] x W[N, K]^T with M <= 16. Every
// CTA owns ROWS consecutive weight rows and copies all of them (ROWS x K bytes, in 128-byte k-block
// tiles) and their 128x128 scales into shared memory before the PDL wait: weights never depend on
// earlier kernels, and a CTA that becomes resident while the previous kernel runs streams its
// slice during that kernel. After the wait it loads the activations and their 1x128 scales; warp w
// takes the k-blocks kb = w (mod 8) of all rows ("swap-AB" FP8 MMAs as fp8_small: weight rows are
// the M dimension, tokens the N dimension), each k-block's product scaled by activation x weight
// scale as fp8_small does; the 8 warps' partial sums are added in warp order (deterministic).
#include <algorithm>

#include "pdl.cuh"
#include "fp8_gemv_pre.h"

namespace glm {
namespace k {

namespace {
constexpr int kThreads = 256;  // 8 warps
constexpr int kWarps = kThreads / 32;
constexpr int kKB = 128;
constexpr int kSmemMax = 220 * 1024;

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
// byte offset of 16-byte chunk c (0..7) of row r in a [rows, 128 B] tile (XOR swizzle by row)
__device__ __forceinline__ int swz(int r, int c) { return r * kKB + ((c ^ (r & 7)) << 4); }

// weights [KB][rows][128 B] (the warps' partials reuse this space), activations [KB][mt][128 B],
// activation scales [mt][KB], weight scales of the (at most) two 128-row blocks [2][KB]
__host__ __device__ __forceinline__ size_t wbytes(int rows, int K, int mt) {
  const size_t w = (size_t)rows * K, r = (size_t)kWarps * rows * mt * sizeof(float);
  return w > r ? w : r;
}
size_t smem_bytes(int rows, int K, int mt) {
  const int KB = K / kKB;
  return wbytes(rows, K, mt) + (size_t)mt * K + (size_t)mt * KB * 4 + (size_t)2 * KB * 4;
}
}  // namespace

template <int ROWS, int MT>
__global__ void __launch_bounds__(kThreads, 1) fp8_gemv_pre_kernel(const Fp8GemvPreArgs p) {
  if (!p.late_trigger) pdl_trigger();
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int K = p.K, KB = K / kKB;
  const int n0 = blockIdx.x * ROWS;
  uint8_t* sw8 = sm;
  uint8_t* sx = sm + wbytes(ROWS, K, MT);
  float* ssa = reinterpret_cast<float*>(sx + (size_t)MT * K);
  float* ssw = ssa + MT * KB;
  float* red = reinterpret_cast<float*>(sm);
  // ---- before the wait: the CTA's weight rows (rows past N zero-filled) and their scales
  for (int i = tid; i < ROWS * KB * 8; i += kThreads) {
    const int c = i & 7, r = (i >> 3) % ROWS, kb = (i >> 3) / ROWS;
    const bool ok = n0 + r < p.N;
    cp_async16(sw8 + (size_t)kb * ROWS * kKB + swz(r, c),
               ok ? p.W + (size_t)(n0 + r) * K + kb * kKB + c * 16 : p.W, ok);
  }
  const int rb0 = n0 / 128;
  for (int i = tid; i < 2 * KB; i += kThreads) {
    const int blk = rb0 + i / KB, kb = i % KB;
    const bool ok = blk * 128 < p.N;
    cp_async4(ssw + i, ok ? p.sw + (size_t)blk * KB + kb : p.sw, ok);
  }
  asm volatile("cp.async.commit_group;\n" ::);
  pdl_wait();
  if (p.late_trigger) pdl_trigger();
  // ---- activations (rows past M zero-filled) and their scales
  for (int i = tid; i < MT * KB * 8; i += kThreads) {
    const int c = i & 7, r = (i >> 3) % MT, kb = (i >> 3) / MT;
    const bool ok = r < p.M;
    cp_async16(sx + (size_t)kb * MT * kKB + swz(r, c),
               ok ? p.A + (size_t)r * p.lda + kb * kKB + c * 16 : p.A, ok);
  }
  for (int i = tid; i < MT * KB; i += kThreads) {
    const int r = i / KB, kb = i % KB;
    cp_async4(ssa + i, r < p.M ? p.sa + (size_t)r * p.lds + kb : p.sa, r < p.M);
  }
  asm volatile("cp.async.commit_group;\n" ::);
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();
  constexpr int MI = ROWS / 16, NJ = MT / 8;
  float acc[MI][NJ][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) acc[mi][nj][0] = acc[mi][nj][1] = acc[mi][nj][2] = acc[mi][nj][3] = 0.f;
  for (int kb = warp; kb < KB; kb += kWarps) {
    float blk[MI][NJ][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) blk[mi][nj][0] = blk[mi][nj][1] = blk[mi][nj][2] = blk[mi][nj][3] = 0.f;
    const uint8_t* ws = sw8 + (size_t)kb * ROWS * kKB;
    const uint8_t* as = sx + (size_t)kb * MT * kKB;
#pragma unroll
    for (int ks = 0; ks < kKB / 32; ++ks) {
      uint32_t af[MI][4];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) ldsm_x4(af[mi], ws + swz(mi * 16 + (lane & 15), ks * 2 + (lane >> 4)));
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        uint32_t bfr[2];
        ldsm_x2(bfr, as + swz(nj * 8 + (lane & 7), ks * 2 + ((lane >> 3) & 1)));
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) mma_fp8(blk[mi][nj], af[mi], bfr);
      }
    }
    // fragment element e: weight row mi * 16 + lane / 4 (+ 8 for e >= 2), token 2 * (lane % 4)
    // (+ 1 for odd e)
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      const int ra = n0 + mi * 16 + (lane >> 2);
      const float swa = ssw[(ra / 128 - rb0) * KB + kb], swb = ssw[((ra + 8) / 128 - rb0) * KB + kb];
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        const int t0 = nj * 8 + (lane & 3) * 2;
        const float sa0 = ssa[t0 * KB + kb], sa1 = ssa[(t0 + 1) * KB + kb];
        acc[mi][nj][0] += blk[mi][nj][0] * (sa0 * swa);
        acc[mi][nj][1] += blk[mi][nj][1] * (sa1 * swa);
        acc[mi][nj][2] += blk[mi][nj][2] * (sa0 * swb);
        acc[mi][nj][3] += blk[mi][nj][3] * (sa1 * swb);
      }
    }
  }
  __syncthreads();  // every warp is done with the weights (their space holds the partials)
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int row = mi * 16 + (lane >> 2) + (e >> 1) * 8, tok = nj * 8 + (lane & 3) * 2 + (e & 1);
        red[((size_t)warp * ROWS + row) * MT + tok] = acc[mi][nj][e];
      }
  __syncthreads();
  for (int i = tid; i < ROWS * p.M; i += kThreads) {
    const int row = i / p.M, tok = i % p.M;
    if (n0 + row >= p.N) continue;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) v += red[((size_t)w * ROWS + row) * MT + tok];
    p.D[(size_t)tok * p.ldd + n0 + row] = __float2bfloat16(v);
  }
}

// rows per CTA: the fewest (16, 32, 48 or 64) that keep the grid within max_ctas and fit
static int pick_rows(int N, int K, int mt, int max_ctas) {
  for (int rows = 16; rows <= 64; rows += 16)
    if ((int)cdiv(N, rows) <= max_ctas && smem_bytes(rows, K, mt) <= (size_t)kSmemMax) return rows;
  return 0;
}

bool fp8_gemv_pre_fits(int M, int N, int K, int max_ctas) {
  if (M < 1 || M > kFp8GemvPreMaxRows || K % kKB != 0 || N % 128 != 0 || N < 1 || max_ctas < 1)
    return false;
  return pick_rows(N, K, M <= 8 ? 8 : 16, max_ctas) > 0;
}

template <int ROWS, int MT>
static void launch(const Fp8GemvPreArgs& a, cudaStream_t st) {
  const size_t smem = smem_bytes(ROWS, a.K, MT);
  static bool configured[64] = {};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  if (!configured[dev]) {
    CUDA_CHECK(cudaFuncSetAttribute(fp8_gemv_pre_kernel<ROWS, MT>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemMax));
    configured[dev] = true;
  }
  launch_pdl(fp8_gemv_pre_kernel<ROWS, MT>, dim3(cdiv(a.N, ROWS)), dim3(kThreads), smem, st, a);
}

template <int MT>
static void launch_mt(const Fp8GemvPreArgs& a, int rows, cudaStream_t st) {
  switch (rows) {
    case 16: launch<16, MT>(a, st); break;
    case 32: launch<32, MT>(a, st); break;
    case 48: launch<48, MT>(a, st); break;
    default: launch<64, MT>(a, st); break;
  }
}

void fp8_gemv_pre(const Fp8GemvPreArgs& a, int max_ctas, cudaStream_t st) {
  CHECK(fp8_gemv_pre_fits(a.M, a.N, a.K, max_ctas), "fp8_gemv_pre: shapes not supported");
  CHECK(a.lda % 16 == 0, "fp8_gemv_pre: 16-byte aligned activation rows needed");
  const int mt = a.M <= 8 ? 8 : 16;
  const int rows = pick_rows(a.N, a.K, mt, max_ctas);
  if (mt == 8)
    launch_mt<8>(a, rows, st);
  else
    launch_mt<16>(a, rows, st);
}

}  // namespace k
}  // namespace glm
