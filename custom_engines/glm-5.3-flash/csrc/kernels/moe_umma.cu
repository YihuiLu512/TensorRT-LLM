// Grouped FP8 GEMM with 1x128 activation / 128x128 weight block scales on the SM100 tensor cores
// (tcgen05), for the MoE experts of prefill-sized steps:
//   D[r, n] = sum_kb sa[r, kb] sw[g, n / 128, kb] sum_{k in kb} A[r, k] W[g, n, k]
// for the rows r of group g (offsets[g] .. offsets[g + 1]).
//
// Persistent CTAs walk the tiles (group, 256 columns, 128 rows; rows fastest). Per 128-deep
// k-block the MMA warp writes a fresh 128 x 256 fp32 product into one of two tensor-memory
// buffers (four f8f6f4 MMAs of K = 32), and eight promotion warps add it, scaled by the k-block's
// activation x weight scales, into fp32 sums kept in registers: warp w reads tensor-memory lanes
// 32 (w % 4) .. + 31 (one row per thread) and columns 128 h .. + 128 of the buffer, h = w / 4
// within the promotion warps. After the last k-block the tile is stored as bf16 by the same
// threads. (CUTLASS's blockwise kernel promotes with four warps: ~1.0 PFLOPS grouped, 1.35 dense,
// at these shapes.)
// Warps: 0 TMA producer (A: 128 x 128 B, B: 256 x 128 B per stage, 128-byte swizzle), 1 MMA
// issuer, 2-3 idle, 4-11 promotion / epilogue.
#include <cuda.h>
#include <cudaTypedefs.h>

#include <map>
#include <mutex>
#include <tuple>

#include "cute/arch/copy_sm100.hpp"
#include "cute/arch/copy_sm90_tma.hpp"
#include "cute/arch/mma_sm100_desc.hpp"
#include "cute/arch/mma_sm100_umma.hpp"
#include "cute/arch/tmem_allocator_sm100.hpp"
#include "cutlass/arch/barrier.h"
#include "cutlass/arch/reg_reconfig.h"
#include "moe.h"
#include "pdl.cuh"

namespace glm {
namespace k {

namespace {
constexpr int kBM = 128, kBN = 256, kBK = 128;  // tile rows, columns, k-block (= scale block)
constexpr int kStages = 4;
constexpr int kATile = kBM * kBK;  // 16 KB
constexpr int kBTile = kBN * kBK;  // 32 KB
constexpr int kThreads = 384;
constexpr int kProducerWarp = 0, kMmaWarp = 1, kPromoWarp0 = 4;
constexpr int kPromoThreads = 256;
constexpr int kMaxGroups = 512;

struct Smem {
  uint8_t a[kStages][kATile];
  uint8_t b[kStages][kBTile];
  uint64_t full[kStages], empty[kStages], accf[2], acce[2];
  uint32_t tmem;
  int ngroups;
  int tile_start[kMaxGroups + 1];  // first tile of each group (prefix over the groups)
  int mtiles[kMaxGroups];
};

using Barrier = cutlass::arch::ClusterBarrier;
using TxBarrier = cutlass::arch::ClusterTransactionBarrier;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// K-major operand with the 128-byte swizzle (rows 128 B apart, 8-row groups 1024 B apart)
__device__ __forceinline__ uint64_t desc_k_sw128(uint32_t smem_addr) {
  cute::UMMA::SmemDescriptor d;
  d.start_address_ = static_cast<uint16_t>((smem_addr >> 4) & 0x3FFF);
  d.leading_byte_offset_ = 1;
  d.stride_byte_offset_ = 1024 >> 4;
  d.version_ = 1;
  d.base_offset_ = 0;
  d.lbo_mode_ = 0;
  d.layout_type_ = static_cast<uint8_t>(cute::UMMA::LayoutType::SWIZZLE_128B);
  return d.desc_;
}

__device__ __forceinline__ void tmem_wait() {
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

// tile t -> (group, row tile, column tile); rows fastest within a group's column tile
__device__ __forceinline__ void decode_tile(const Smem& sm, int t, int& g, int& m, int& n) {
  int lo = 0, hi = sm.ngroups - 1;  // last group with tile_start <= t
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (sm.tile_start[mid] <= t) lo = mid; else hi = mid - 1;
  }
  g = lo;
  const int local = t - sm.tile_start[g], mt = sm.mtiles[g];
  n = local / mt;
  m = local - n * mt;
}
}  // namespace

__global__ void __launch_bounds__(kThreads, 1) moe_umma_kernel(
    const float* __restrict__ sa, const float* __restrict__ sw, bf16* __restrict__ D,
    const int* __restrict__ offsets, int G, int N, int K,
    const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_b) {
  pdl_entry();  // (the offsets and A come from earlier kernels)
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t pad = (1024u - (smem_u32(smem_raw) & 1023u)) & 1023u;
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw + pad);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int KB = K / kBK, NT = N / kBN;
  if (tid == 0) {
    for (int s = 0; s < kStages; ++s) {
      Barrier::init(&sm.full[s], 1);
      Barrier::init(&sm.empty[s], 1);
    }
    for (int a = 0; a < 2; ++a) {
      Barrier::init(&sm.accf[a], 1);
      Barrier::init(&sm.acce[a], kPromoThreads);
    }
    cutlass::arch::fence_barrier_init();
  }
  cute::TMEM::Allocator1Sm tmem_alloc{};
  if (warp == kMmaWarp) tmem_alloc.allocate(2 * kBN, &sm.tmem);
  // tiles per group: warp 2 scans the offsets (32 groups per pass)
  if (warp == 2) {
    int carry = 0;
    for (int g0 = 0; g0 < G; g0 += 32) {
      const int g = g0 + lane;
      int mt = 0;
      if (g < G) mt = (offsets[g + 1] - offsets[g] + kBM - 1) / kBM;
      int incl = mt * NT;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffff, incl, o);
        if (lane >= o) incl += v;
      }
      if (g < G) {
        sm.tile_start[g] = carry + incl - mt * NT;
        sm.mtiles[g] = max(mt, 1);
      }
      carry += __shfl_sync(0xffffffff, incl, 31);
    }
    if (lane == 0) {
      sm.tile_start[G] = carry;
      sm.ngroups = G;
    }
  }
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const uint32_t tmem = sm.tmem;
  const int total = sm.tile_start[G];
  constexpr uint64_t kHintA = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
  constexpr uint64_t kHintB = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);

  if (warp < kPromoWarp0) {
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if (warp == kProducerWarp) {
      if (lane == 0) {
        int s = 0, ph = 0;
        for (int t = blockIdx.x; t < total; t += gridDim.x) {
          int g, m, n;
          decode_tile(sm, t, g, m, n);
          const int row0 = offsets[g] + m * kBM, brow = g * N + n * kBN;
          for (int kb = 0; kb < KB; ++kb) {
            Barrier::wait(&sm.empty[s], ph ^ 1);
            TxBarrier::arrive_and_expect_tx(&sm.full[s], kATile + kBTile);
            cute::SM90_TMA_LOAD_2D::copy(&tm_a, &sm.full[s], kHintA, sm.a[s], kb * kBK, row0);
            cute::SM90_TMA_LOAD_2D::copy(&tm_b, &sm.full[s], kHintB, sm.b[s], kb * kBK, brow);
            if (++s == kStages) {
              s = 0;
              ph ^= 1;
            }
          }
        }
      }
    } else if (warp == kMmaWarp) {
      const uint64_t idesc = cute::UMMA::make_runtime_instr_desc<
          cute::float_e4m3_t, cute::float_e4m3_t, float, kBM, kBN, cute::UMMA::Major::K,
          cute::UMMA::Major::K>();
      int s = 0, ph = 0, buf = 0, aph = 0;
      for (int t = blockIdx.x; t < total; t += gridDim.x) {
        for (int kb = 0; kb < KB; ++kb) {
          Barrier::wait(&sm.acce[buf], aph ^ 1);  // the promotion warps have read this buffer
          Barrier::wait(&sm.full[s], ph);
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
          const uint32_t a_addr = smem_u32(sm.a[s]), b_addr = smem_u32(sm.b[s]);
#pragma unroll
          for (int kk = 0; kk < kBK / 32; ++kk)
            cute::SM100_MMA_F8F6F4_SS<cute::float_e4m3_t, cute::float_e4m3_t, float, kBM, kBN,
                                      cute::UMMA::Major::K, cute::UMMA::Major::K>::fma(
                desc_k_sw128(a_addr + kk * 32),
                desc_k_sw128(b_addr + kk * 32), tmem + buf * kBN, kk > 0 ? 1u : 0u, idesc);
          cutlass::arch::umma_arrive(&sm.empty[s]);  // the stage is free once these complete
          cutlass::arch::umma_arrive(&sm.accf[buf]);
          if (++s == kStages) {
            s = 0;
            ph ^= 1;
          }
          if (++buf == 2) {
            buf = 0;
            aph ^= 1;
          }
        }
      }
    }
  } else {
    cutlass::arch::warpgroup_reg_alloc<232>();
    const int pw = warp - kPromoWarp0, quarter = warp & 3, half = pw >> 2;
    const int trow = quarter * 32 + lane;  // the thread's row within the tile
    int buf = 0, aph = 0;
    const uint32_t lane_base = tmem + ((uint32_t)(quarter * 32) << 16) + half * 128;
    // a tile's group rows, the thread's scale rows and first scales; the next tile's are fetched
    // before this tile's stores (their dependent loads overlap the epilogue)
    struct TileRow {
      int r0, rows, m, n;
      const float *sap, *swp;
      float s_a, s_w;
    };
    // (g, m, n, r0, rows of tile t: decoded and loaded a tile ahead; the scales at the boundary)
    struct TileHead {
      int g, m, n, r0, r1;
    };
    auto tile_head = [&](int t) {
      TileHead h;
      decode_tile(sm, t, h.g, h.m, h.n);
      h.r0 = offsets[h.g];
      h.r1 = offsets[h.g + 1];
      return h;
    };
    auto tile_row = [&](const TileHead& h) {
      TileRow r;
      const int g = h.g;
      r.m = h.m;
      r.n = h.n;
      r.r0 = h.r0;
      r.rows = h.r1 - h.r0;
      const int row = r.m * kBM + trow;
      const int grow = r.r0 + (row < r.rows ? row : 0);  // (rows past the group: a valid row)
      r.sap = sa + (size_t)grow * KB;
      r.swp = sw + ((size_t)g * (N / 128) + (size_t)r.n * (kBN / 128) + half) * KB;
      r.s_a = __ldg(r.sap);
      r.s_w = __ldg(r.swp);
      return r;
    };
    TileRow nxt = tile_row(tile_head(blockIdx.x < total ? blockIdx.x : 0));
    for (int t = blockIdx.x; t < total; t += gridDim.x) {
      const TileRow cur = nxt;
      TileHead nh;
      const bool more = t + (int)gridDim.x < total;
      if (more) nh = tile_head(t + gridDim.x);
      const float *sap = cur.sap, *swp = cur.swp;
      float2 acc[64];
#pragma unroll
      for (int i = 0; i < 64; ++i) acc[i] = make_float2(0.f, 0.f);
      float s_a = cur.s_a, s_w = cur.s_w;
      for (int kb = 0; kb < KB; ++kb) {
        const float s_a_n = kb + 1 < KB ? __ldg(sap + kb + 1) : 0.f;
        const float s_w_n = kb + 1 < KB ? __ldg(swp + kb + 1) : 0.f;
        const float sc = s_a * s_w;
        const float2 sc2 = make_float2(sc, sc);
        Barrier::wait(&sm.accf[buf], aph);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const uint32_t taddr = lane_base + buf * kBN;
#pragma unroll
        for (int c = 0; c < 4; c += 2) {
          uint32_t d[64];
          cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b32x::copy(
              taddr + c * 32, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], d[10],
              d[11], d[12], d[13], d[14], d[15], d[16], d[17], d[18], d[19], d[20], d[21], d[22],
              d[23], d[24], d[25], d[26], d[27], d[28], d[29], d[30], d[31]);
          cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b32x::copy(
              taddr + c * 32 + 32, d[32], d[33], d[34], d[35], d[36], d[37], d[38], d[39], d[40],
              d[41], d[42], d[43], d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
              d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61], d[62], d[63]);
          tmem_wait();
#pragma unroll
          for (int i = 0; i < 32; ++i)
            acc[c * 16 + i] = __ffma2_rn(
                make_float2(__uint_as_float(d[2 * i]), __uint_as_float(d[2 * i + 1])), sc2,
                acc[c * 16 + i]);
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        Barrier::arrive(&sm.acce[buf]);
        if (++buf == 2) {
          buf = 0;
          aph ^= 1;
        }
        s_a = s_a_n;
        s_w = s_w_n;
      }
      if (more) nxt = tile_row(nh);
      // ---- the row's 128 columns as bf16, in 8 elements of 16 columns (32 bytes). Lane = row
      //      would make every store instruction touch 32 rows (cache lines); the 4 lanes of a
      //      quad (rows 4q .. 4q + 3) transpose each group of 4 elements, so that a store writes
      //      128 contiguous bytes of one row per quad (8 lines per instruction)
      uint32_t e[8][8];
#pragma unroll
      for (int c = 0; c < 8; ++c)
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const __nv_bfloat162 h = __float22bfloat162_rn(acc[8 * c + k]);
          e[c][k] = *reinterpret_cast<const uint32_t*>(&h);
        }
      const int qi = lane & 3;
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int sb = 1; sb <= 2; sb <<= 1)
#pragma unroll
          for (int c0 = 0; c0 < 4; ++c0) {
            if (c0 & sb) continue;
            const int c1 = c0 | sb;
            const bool hi = (qi & sb) != 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              const uint32_t send = hi ? e[4 * a + c0][k] : e[4 * a + c1][k];
              const uint32_t recv = __shfl_xor_sync(0xffffffff, send, sb);
              if (hi)
                e[4 * a + c0][k] = recv;
              else
                e[4 * a + c1][k] = recv;
            }
          }
      // e[4 a + c]: row 4 q + c of the quad, element 4 a + qi
      const int qrow = cur.m * kBM + quarter * 32 + (lane & ~3);
      bf16* const dbase = D + (size_t)cur.r0 * N + (size_t)cur.n * kBN + half * 128 + qi * 16;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        if (qrow + c >= cur.rows) continue;
        bf16* d = dbase + (size_t)(qrow + c) * N;
#pragma unroll
        for (int a = 0; a < 2; ++a) {
          const uint32_t* v = e[4 * a + c];
          asm volatile(
              "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n" ::"l"(d + a * 64),
              "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]),
              "r"(v[7])
              : "memory");
        }
      }
    }
  }
  __syncthreads();
  if (warp == kMmaWarp) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    tmem_alloc.release_allocation_lock();
    tmem_alloc.free(tmem, 2 * kBN);
  }
}

namespace {
// 2-D fp8 tensor map: rows of K bytes, boxes of 128 bytes x box_rows rows, 128-byte swizzle
CUtensorMap make_map(const void* base, int64_t rows, int K, int box_rows) {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = [] {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000,
                                                cudaEnableDefault, &q));
    CHECK(fn != nullptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled not found");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }();
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)K};
  cuuint32_t box[2] = {128, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  const CUresult r = encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dims,
                            strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: " + std::to_string((int)r));
  return m;
}

const CUtensorMap& cached(const void* base, int64_t rows, int K, int box_rows) {
  static std::mutex mu;
  static std::map<std::tuple<const void*, int64_t, int, int>, CUtensorMap> maps;
  std::lock_guard<std::mutex> lk(mu);
  auto key = std::make_tuple(base, rows, K, box_rows);
  auto it = maps.find(key);
  if (it == maps.end()) it = maps.emplace(key, make_map(base, rows, K, box_rows)).first;
  return it->second;
}
}  // namespace

bool moe_gemm_umma(const fp8* A, int64_t a_rows, const float* sa, const fp8* W, const float* sw,
                   bf16* D, const int* offsets, int G, int N, int K, cudaStream_t st) {
  static const bool on = [] {
    const char* e = getenv("GLM_MOE_UMMA");
    return !(e && e[0] == '0');
  }();
  if (!on || G > kMaxGroups || N % kBN != 0 || K % kBK != 0 || a_rows <= 0) return false;
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  static int sms[64] = {};
  static bool configured[64] = {};
  const int smem = (int)sizeof(Smem) + 1024;
  if (!configured[dev]) {
    CUDA_CHECK(cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaFuncSetAttribute(moe_umma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    smem));
    configured[dev] = true;
  }
  const CUtensorMap& ta = cached(A, a_rows, K, kBM);
  const CUtensorMap& tb = cached(W, (int64_t)G * N, K, kBN);
  launch_pdl(moe_umma_kernel, dim3(sms[dev]), dim3(kThreads), smem, st, sa, sw, D, offsets, G, N,
             K, ta, tb);
  return true;
}

}  // namespace k
}  // namespace glm
