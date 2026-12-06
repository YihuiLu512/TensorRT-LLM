// Fused MoE router: router GEMM (bf16 x [T, H] . gate [E, H]^T, fp32 accumulation) + top-k + softmax over
// the selected logits + MXFP8 quantization of x, one kernel (launched by crates/q36k/src/moe/router.rs; see
// include/q36k/moe.h).
//
// Adapted from FlashInfer 0.7.2.post1 include/flashinfer/trtllm/fused_moe/{RoutingKernelTopK.cuh,RoutingKernel.cuh}
// (routingCustom RenormalizeNaive path: TopKRedType selection keys and calcSoftmax numerics, Apache-2.0).
//
// Replaces the router GEMM -> q36k MXFP8 quant -> trtllm routing score kernel(s) on the decode path; the trtllm
// post-top-k permutation kernels (FlashInfer routingCustom runPostTopKPipeline) consume the packed top-k unchanged.
//
// Layout: one thread block cluster of CL CTAs per tile of TT tokens; CTA r computes the logits of experts
// [r * E / CL, (r + 1) * E / CL) over all of H with mma.sync m16n8k16 (A = gate rows = experts, B = x rows =
// tokens). Each lane loads 16 contiguous bytes of a row per 32-element K chunk and the 4 lanes of a quad cover
// the chunk, so the fragments come straight from global memory: the same permutation of the 16 K positions of
// an MMA is applied to A and B, which leaves the dot products unchanged. The warps of a CTA split K; their fp32
// partials are summed in shared memory (fixed order), rounded to bf16 (the router GEMM's output type) and the
// cluster's CTAs then select the top-k of whole tokens from the distributed shared memory of the cluster.
//
// Selection and weights are FlashInfer routingCustom's (RenormalizeNaive -> TopK on the bf16 logits, then
// calcSoftmax over the selected ones): 32-bit keys (cub-twiddled bf16 bits << 16 | 65535 - expert) reduced with
// redux.sync.max (ties -> lower expert id), w = bf16(expf(s - max) / sum) with the cooperative-groups reductions'
// arithmetic, so equal logits give bitwise equal packed entries. The gate rows (weights) are loaded before
// griddepcontrol.wait: with PDL they overlap the tail of the kernel producing x.
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>

#include "../common/pdl.cuh"
#include "../common/ptx.cuh"
#include "../gemm/mxfp8_device.cuh"

namespace cg = cooperative_groups;

namespace q36k::moe {
namespace {

constexpr int kE = 256;       // experts (compiled for the Qwen3.6 router)
constexpr int kRound = 2048;  // K per round: the CTA's warps split it, 4 chunks of 32 per warp batch
constexpr int64_t kRouteLogitsMaxTiles = 256;  // route_topk CTAs at most (one histogram row each)

struct Params {
  const __nv_bfloat16* x;
  const __nv_bfloat16* w;
  uint32_t* packed;
  __nv_bfloat16* logits;
  uint8_t* xq;
  uint8_t* xsf;
  int t, h, k;
  // Routing mode (router_permute; hist != nullptr): per cluster (token tile) the expert histogram row (uint16 counts,
  // route_topk_kernel's format) and per expanded entry the routing weight and (expert << 24 | slot in the tile).
  // ns = 1: the folded shared expert as every token's k + 1-th entry (packed / expw stride k + ns).
  uint4* hist;
  __nv_bfloat16* expw;
  int32_t* exp2perm;
  int ns;
};

__device__ __forceinline__ uint4 ld_weight(const __nv_bfloat16* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }

// cub::Traits<bf16>::TwiddleIn / TwiddleOut (unsigned order == float order).
__device__ __forceinline__ uint32_t twiddle_in(uint32_t b) { return (b & 0x8000u) ? (~b & 0xFFFFu) : (b ^ 0x8000u); }
__device__ __forceinline__ uint32_t twiddle_out(uint32_t b) { return (b & 0x8000u) ? (b ^ 0x8000u) : (~b & 0xFFFFu); }

// MXFP8 (q36k gemm-area numerics, mxfp8_quant.cu) of the 8 bf16 values in `raw` (k positions col .. col + 7 of
// row `row`; the quad's 4 lanes hold one 32-block). All 32 lanes call it.
__device__ __forceinline__ void quant8(const uint4& raw, bool valid, uint8_t* xq, uint8_t* xsf, int row, int col, int h,
                                       int q) {
  const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float v[8];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(hv[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  if (!valid) return;
  const uint32_t s = mxfp8::float_to_ue8m0(amax * (1.0f / 448.0f));
  const float inv = mxfp8::ue8m0_to_inv_scale(s);
  uint32_t packed[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const __nv_fp8x2_storage_t lo =
        __nv_cvt_float2_to_fp8x2(make_float2(v[4 * i] * inv, v[4 * i + 1] * inv), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi =
        __nv_cvt_float2_to_fp8x2(make_float2(v[4 * i + 2] * inv, v[4 * i + 3] * inv), __NV_SATFINITE, __NV_E4M3);
    packed[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
  *reinterpret_cast<uint2*>(xq + static_cast<size_t>(row) * h + col) = make_uint2(packed[0], packed[1]);
  if (q == 0) xsf[static_cast<size_t>(row) * (h / 32) + col / 32] = static_cast<uint8_t>(s);
}

// Top-k of one token's 256 bf16 logits (lane l holds experts 8l .. 8l + 7 in `raw`) and the softmax over the
// selected ones. Returns lane r's packed entry (r < k): bf16 bits of w | expert << 16, descending.
// Selection: each lane sorts its 8 (distinct) keys once; per round the warp max of the lanes' heads (redux) is the
// next entry and its lane pops it (runs/router-lat: shorter than re-reducing 8 keys per round).
__device__ __forceinline__ uint32_t topk_softmax(const uint4 raw, int lane, int k) {
  const uint32_t w4[4] = {raw.x, raw.y, raw.z, raw.w};
  uint32_t key[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t bits = (w4[i / 2] >> (16 * (i & 1))) & 0xFFFFu;
    key[i] = (twiddle_in(bits) << 16) | static_cast<uint32_t>(65535 - (8 * lane + i));
  }
  // Batcher's odd-even merge sort of 8, descending.
  constexpr int kNet[19][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {1, 2}, {5, 6},
                               {0, 4}, {1, 5}, {2, 6}, {3, 7}, {2, 4}, {3, 5}, {1, 2}, {3, 4}, {5, 6}};
#pragma unroll
  for (int c = 0; c < 19; ++c) {
    const uint32_t a = key[kNet[c][0]], b = key[kNet[c][1]];
    key[kNet[c][0]] = max(a, b);
    key[kNet[c][1]] = min(a, b);
  }
  uint32_t sel = 0;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    if (r >= k) break;
    uint32_t best;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(best) : "r"(key[0]));
    const bool pop = key[0] == best;
#pragma unroll
    for (int i = 0; i < 7; ++i) key[i] = pop ? key[i + 1] : key[i];
    key[7] = pop ? 0u : key[7];
    if (lane == r) sel = best;
  }
  // FlashInfer calcSoftmax(warp, score, lane, topK) (RoutingKernel.cuh), bf16 DataType. Its max over the selected
  // scores is lane 0's (descending order); its sum, cg::reduce's xor butterfly over the warp, only adds zeros outside
  // lanes 0 .. 7 (k <= 8), so its xor 4, 2, 1 steps give the same bits (attempts/topk_bench.cu in runs/router-lat:
  // all variants bitwise equal, 1523 -> 878 cycles per call).
  __nv_bfloat16 score = __float2bfloat16(-INFINITY);
  if (lane < k) score = __ushort_as_bfloat16(static_cast<unsigned short>(twiddle_out(sel >> 16)));
  const float maxScore = __shfl_sync(0xffffffffu, static_cast<float>(score), 0);
  float sumScore = 0.f;
  float newScore = 0.f;
  if (lane < k) {
    newScore = static_cast<float>(score) - maxScore;
    newScore = expf(newScore);
    sumScore += newScore;
  }
#pragma unroll
  for (int m = 4; m > 0; m >>= 1) sumScore += __shfl_xor_sync(0xffffffffu, sumScore, m);
  score = static_cast<__nv_bfloat16>(newScore / sumScore);
  const uint32_t expert = 65535u - (sel & 0xFFFFu);
  return static_cast<uint32_t>(__bfloat16_as_ushort(score)) | (expert << 16);
}

template <int TT, int CL, int NW>
__global__ void __launch_bounds__(NW * 32) router_topk_kernel(Params p) {
  constexpr int kEb = kE / CL;      // experts per CTA
  constexpr int kMt = kEb / 16;     // m16 tiles (experts)
  constexpr int kNt = TT / 8;       // n8 tiles (tokens)
  constexpr int kKw = kRound / NW;  // K per warp per round
  constexpr int kNb = kKw / 128;    // batches of 4 chunks per warp per round
  static_assert(kEb % 16 == 0 && TT % 8 == 0 && kKw % 128 == 0, "router tile");
  // lg rows are XOR-swizzled by 4-byte word (expert pair): logical word w of token row tk sits at w ^ swz(tk). The
  // sum loop's warp stores one or two words into each of up to 16 token rows (kEb / 2 words long); unswizzled they
  // fall into 2 (kEb 32) or 4 (kEb 16) bank groups, 8- / 2-way conflicted (runs/audit-moe-gemm §2.2). swz spreads
  // the rows that share banks over distinct words; the top-k's 16-byte chunk reads stay aligned (runs/right-things).
  constexpr int kRw = kEb / 2;                    // 4-byte words per lg row
  constexpr int kRpb = kEb >= 64 ? 1 : 64 / kEb;  // lg rows per 32 banks
  constexpr int kWpw = TT >= 16 ? 1 : 16 / TT;    // words per row one warp stores in the sum loop
  const auto swz = [](int tk) { return ((tk / kRpb) * kWpw) % kRw; };
  extern __shared__ __align__(16) float part[];         // [NW][kEb][TT] per-warp partial logits
  __shared__ __align__(16) __nv_bfloat16 lg[TT * kEb];  // bf16 logits [token][expert] of this CTA, swizzled (swz)
  __shared__ int32_t cnt[kE];                           // routing mode, rank 0's: the tile's expert histogram

  const cg::cluster_group cluster = cg::this_cluster();
  const int rank = static_cast<int>(cluster.block_rank());
  const int tile0 = static_cast<int>(blockIdx.y) * TT;
  const int warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31);
  const int g = lane >> 2, q = lane & 3;
  const int e0 = rank * kEb;
  const int h = p.h;

  float acc[kMt][kNt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.f;

  const __nv_bfloat16* wrow = p.w + static_cast<size_t>(e0 + g) * h + q * 8;
  // The 8-warp variants run kNb = 2 batches per round: every batch's gate rows are loaded at the top of the round
  // (before griddepcontrol.wait in the first), so the second batch's weights no longer wait for the first batch's x
  // loads and MMAs. Same fragments and MMA order: bitwise the per-batch loads' logits.
  bool waited = false;
  for (int r0 = 0; r0 < h; r0 += kRound) {
    uint4 wall[kNb][4][kMt][2];
#pragma unroll
    for (int b = 0; b < kNb; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          const int kb = r0 + warp * kKw + b * 128;
          wall[b][c][mt][0] = ld_weight(wrow + static_cast<size_t>(mt * 16) * h + kb + c * 32);
          wall[b][c][mt][1] = ld_weight(wrow + static_cast<size_t>(mt * 16 + 8) * h + kb + c * 32);
        }
#pragma unroll
    for (int b = 0; b < kNb; ++b) {
      const int kb = r0 + warp * kKw + b * 128;
      const uint4(&wa)[4][kMt][2] = wall[b];
      if (!waited) q36k::pdl_wait();
      uint4 xb[4][kNt];
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          const int tok = tile0 + nt * 8 + g;
          xb[c][nt] = tok < p.t
                          ? *reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(tok) * h + kb + c * 32 + q * 8)
                          : make_uint4(0, 0, 0, 0);
        }
      if (!waited) {
        q36k::pdl_trigger();
        waited = true;
      }
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
          for (int nt = 0; nt < kNt; ++nt) {
            const uint4& a = wa[c][mt][0];
            const uint4& a8 = wa[c][mt][1];
            const uint4& bx = xb[c][nt];
            q36k::mma_bf16(acc[mt][nt], a.x, a8.x, a.y, a8.y, bx.x, bx.y);
            q36k::mma_bf16(acc[mt][nt], a.z, a8.z, a.w, a8.w, bx.z, bx.w);
          }
    }
  }

  // Sum the warps' partials (fixed order), round to bf16.
  float* mine = part + warp * (kEb * TT);
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      const int r = mt * 16 + g, col = nt * 8 + 2 * q;
      mine[r * TT + col] = acc[mt][nt][0];
      mine[r * TT + col + 1] = acc[mt][nt][1];
      mine[(r + 8) * TT + col] = acc[mt][nt][2];
      mine[(r + 8) * TT + col + 1] = acc[mt][nt][3];
    }
  __syncthreads();
  for (int idx = static_cast<int>(threadIdx.x); idx < kEb * TT; idx += NW * 32) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) s += part[w * (kEb * TT) + idx];
    const int el = idx / TT, tk = idx % TT;
    const __nv_bfloat16 v = __float2bfloat16(s);
    lg[tk * kEb + 2 * ((el >> 1) ^ swz(tk)) + (el & 1)] = v;
    if (p.logits && tile0 + tk < p.t) p.logits[static_cast<size_t>(tile0 + tk) * kE + e0 + el] = v;
  }
  if (p.hist && rank == 0)
    for (int i = static_cast<int>(threadIdx.x); i < kE; i += NW * 32) cnt[i] = 0;
  cluster.sync();

  // Top-k: token j of the tile is selected by warp j / CL of CTA j % CL; lane l holds experts 8l .. 8l + 7.
  constexpr int kTpc = (TT + CL - 1) / CL;
  const int j = warp * CL + rank;
  if (warp < kTpc && j < TT && tile0 + j < p.t) {
    const __nv_bfloat16* src = cluster.map_shared_rank(lg, (8 * lane) / kEb);
    // Logical words w0 .. w0 + 3 (w0 = this lane's chunk) sit in the chunk w0 ^ (s & ~3), word i at i ^ (s & 3).
    const int s = swz(j), w0 = ((8 * lane) % kEb) / 2;
    uint4 raw = *reinterpret_cast<const uint4*>(src + j * kEb + 2 * (w0 ^ (s & ~3)));
    if (s & 1) raw = make_uint4(raw.y, raw.x, raw.w, raw.z);
    if (s & 2) raw = make_uint4(raw.z, raw.w, raw.x, raw.y);
    const uint32_t pk = topk_softmax(raw, lane, p.k);
    const size_t i = static_cast<size_t>(tile0 + j) * (p.k + p.ns) + lane;
    if (lane < p.k) {
      p.packed[i] = pk;
      if (p.hist) {
        const uint32_t e = pk >> 16;
        const int slot = atomicAdd(cluster.map_shared_rank(cnt, 0) + e, 1);
        p.expw[i] = __ushort_as_bfloat16(static_cast<unsigned short>(pk & 0xFFFFu));
        p.exp2perm[i] = static_cast<int32_t>((e << 24) | static_cast<uint32_t>(slot));
      }
    } else if (p.ns && lane == p.k) {
      // Folded shared expert: weight 1 (its sigmoid gate is the combine's); exp2perm from route_permute.
      p.packed[i] = (static_cast<uint32_t>(kE) << 16) | 0x3F80u;
      p.expw[i] = __float2bfloat16(1.0f);
    }
  }
  if (p.xq) {
    // MXFP8 of x: every CTA of the cluster loaded the tile, one of them (by 32-block) stores each block. Done
    // after the cluster barrier, whose release would otherwise wait for these stores; the reloads hit L1.
    for (int r0 = 0; r0 < h; r0 += kRound)
#pragma unroll
      for (int b = 0; b < kNb; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
          for (int nt = 0; nt < kNt; ++nt) {
            const int col = r0 + warp * kKw + b * 128 + c * 32;
            if (((col / 32) * kNt + nt) % CL == rank) {
              const int tok = tile0 + nt * 8 + g;
              const uint4 raw = tok < p.t
                                    ? *reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(tok) * h + col + q * 8)
                                    : make_uint4(0, 0, 0, 0);
              quant8(raw, tok < p.t, p.xq, p.xsf, tok, col + q * 8, h, q);
            }
          }
  }
  if (p.hist) {
    // Every slot atomic on rank 0's histogram is done (release / acquire): rank 0 writes the tile's row.
    cluster.sync();
    if (rank == 0 && threadIdx.x < kE / 2)
      reinterpret_cast<uint32_t*>(p.hist + static_cast<size_t>(blockIdx.y) * (kE / 8))[threadIdx.x] =
          static_cast<uint32_t>(cnt[2 * threadIdx.x]) | (static_cast<uint32_t>(cnt[2 * threadIdx.x + 1]) << 16);
    return;
  }
  // Keep this CTA's logits alive until the cluster's readers are done (their DSMEM loads completed before they
  // arrive: the values were consumed), so the arrive needs no release.
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
}

// ---- Router + routing in one cluster (small T) ----------------------------------------------------------------------
// For T <= kRouteMaxT one 16-CTA cluster does the router GEMM, the top-k and FlashInfer routingCustom's post-top-k
// pipeline (expert histogram, CTA tiles of the routed GEMMs, permutation), so the routed FC1 follows directly.
// GEMM split (h == 2048) as router_topk_kernel's 16-warp variants (the one picked for T <= 56): CTA r owns experts
// 16r .. 16r + 15, warp w the K slice [128 w, 128 w + 128) of every token, fragments straight from global memory (gate
// rows in registers before griddepcontrol.wait, x rows after it); the warps' fp32 partials are summed in shared memory
// in warp order. Same fragments, same mma order per slice, same slice order: the logits, the selection and the MXFP8
// bytes are bitwise router_topk's. Each CTA pushes its bf16 logits into CTA 0's shared memory with st.async, which
// completes on an mbarrier of CTA 0 (no cluster barrier on the path: the one cluster barrier phase only publishes that
// mbarrier's initialization, long before). The other CTAs then quantize their share of x to MXFP8 from the fragments
// they hold and exit. CTA 0 selects every token (warp j: tokens j, j + 16; the lanes holding a selected entry take
// its slot in the expert's histogram right there), and its warp 0 builds the routing metadata. Slot order within an
// expert follows shared-memory atomics as in FlashInfer's cluster kernel; the routed GEMMs and the finalize/combine
// read it through the maps, so the MoE output does not depend on it. The router's mma.sync work all lands on the
// cluster's SMs, which is why the fused kernel only pays off at small T (runs/low-batch). runs/router-lat: this layout
// replaced a K split over the CTAs (two cluster syncs for the slice reduction, a third for the top-k entries).
// Folded shared expert (ns = 1): every token gets one more expanded entry, the last of its k + 1, for expert kE (the
// shared expert stored after the routed ones) with routing weight 1 (its sigmoid gate is applied by the combine); its
// rows occupy the routed GEMMs' last CTA tiles, token j at slot j (runs/shared-expert-fold).
struct RouteParams {
  const __nv_bfloat16* x;
  const __nv_bfloat16* w;
  uint32_t* packed;
  __nv_bfloat16* logits;
  uint8_t* xq;
  uint8_t* xsf;
  __nv_bfloat16* expw;
  int32_t* exp2perm;
  int32_t* perm2tok;
  int32_t* cta_batch;
  int32_t* cta_limit;
  int32_t* total_padded;
  int32_t* non_exiting;
  int t, k, ns, tile_log2;
  int32_t* hist;
};

constexpr int kRouteCl = 16;    // CTAs per cluster, kE / kRouteCl experts each (8-CTA clusters: slower, runs/router-lat)
constexpr int kRouteWarps = 16;  // K slices of 128 (router_topk's 16-warp split)
constexpr int kRouteThreads = kRouteWarps * 32;
constexpr int kRouteEb = kE / kRouteCl;  // one m16 expert tile per CTA
static_assert(kRound == kRouteWarps * 128 && kRouteEb == 16, "route split");

// Shared::cluster address of this CTA's shared-memory object `p` in CTA `rank` of the cluster.
__device__ __forceinline__ uint32_t cluster_addr(const void* p, int rank) {
  uint32_t a;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(q36k::smem_u32(p)), "r"(rank));
  return a;
}

template <int NT>
__global__ void __launch_bounds__(kRouteThreads, 1) router_route_kernel(RouteParams p) {
  constexpr int kTt = NT * 8;
  constexpr int kRounds = (kTt + kRouteWarps - 1) / kRouteWarps;  // CTA 0's tokens per warp
  static_assert(kRounds <= 2 && (kTt * kRouteEb) % 32 == 0, "route tile");
  extern __shared__ __align__(16) float part[];         // [warp][token][expert] partials of the K slices
  __shared__ __align__(16) __nv_bfloat16 lg[kTt * kE];  // CTA 0: bf16 logits [token][expert] from every CTA
  __shared__ __align__(8) uint64_t lg_bar;              // CTA 0: completes when every CTA's logits landed
  __shared__ __align__(16) int32_t cnt[kE];             // CTA 0: expert histogram
  __shared__ int32_t offs[kE + 1], ent[kTt * 9];        // CTA 0: first CTA tile per expert, expert << 16 | slot

  const cg::cluster_group cluster = cg::this_cluster();
  const int rank = static_cast<int>(cluster.block_rank());
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int t = p.t;
  const int e0 = rank * kRouteEb, k0 = warp * 128;
  const uint32_t bar = q36k::smem_u32(&lg_bar);

  if (rank == 0) {
    for (int i = tid; i < kE; i += kRouteThreads) cnt[i] = 0;
    if (tid == 0) {
      q36k::mbar_init(bar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      q36k::mbar_arrive_tx(bar, static_cast<uint32_t>(kE * 2 * t));
    }
  }
  // Phase 0 of the cluster barrier publishes CTA 0's mbarrier; waited on right before the logits are pushed (long
  // complete by then).
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");

  const __nv_bfloat16* wrow = p.w + static_cast<size_t>(e0 + g) * kRound + k0 + q * 8;
  uint4 wa[4][2];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    wa[c][0] = ld_weight(wrow + c * 32);
    wa[c][1] = ld_weight(wrow + size_t{8} * kRound + c * 32);
  }
  q36k::pdl_wait();
  uint4 xb[4][NT];
#pragma unroll
  for (int c = 0; c < 4; ++c)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int tok = nt * 8 + g;
      xb[c][nt] = tok < t
                      ? *reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(tok) * kRound + k0 + c * 32 + q * 8)
                      : make_uint4(0, 0, 0, 0);
    }
  q36k::pdl_trigger();
  {
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[nt][i] = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        q36k::mma_bf16(acc[nt], wa[c][0].x, wa[c][1].x, wa[c][0].y, wa[c][1].y, xb[c][nt].x, xb[c][nt].y);
        q36k::mma_bf16(acc[nt], wa[c][0].z, wa[c][1].z, wa[c][0].w, wa[c][1].w, xb[c][nt].z, xb[c][nt].w);
      }
    float* mine = part + warp * (kTt * kRouteEb);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int col = nt * 8 + 2 * q;
      mine[col * kRouteEb + g] = acc[nt][0];
      mine[(col + 1) * kRouteEb + g] = acc[nt][1];
      mine[col * kRouteEb + g + 8] = acc[nt][2];
      mine[(col + 1) * kRouteEb + g + 8] = acc[nt][3];
    }
  }
  __syncthreads();
  // Sum the warps' partials (fixed order), round to bf16; even lanes push expert pairs into CTA 0's logits
  // (st.async: completes on CTA 0's mbarrier, nothing to wait for here).
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  const uint32_t lg0 = cluster_addr(lg, 0), bar0 = cluster_addr(&lg_bar, 0);
  for (int idx = tid; idx < kTt * kRouteEb; idx += kRouteThreads) {  // warp-uniform trip count
    const int tk = idx / kRouteEb, el = idx % kRouteEb;
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < kRouteWarps; ++w) s += part[w * (kTt * kRouteEb) + idx];
    const float s1 = __shfl_xor_sync(0xffffffffu, s, 1);
    if ((el & 1) == 0 && tk < t) {
      const __nv_bfloat162 v = __halves2bfloat162(__float2bfloat16(s), __float2bfloat16(s1));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(
                       lg0 + static_cast<uint32_t>(tk * kE + e0 + el) * 2),
                   "r"(*reinterpret_cast<const uint32_t*>(&v)), "r"(bar0)
                   : "memory");
      if (p.logits) *reinterpret_cast<__nv_bfloat162*>(p.logits + static_cast<size_t>(tk) * kE + e0 + el) = v;
    }
  }

  if (rank != 0) {
    // MXFP8 of x from the fragments: 32-block c of warp w for token tile nt is stored by CTA 1 + ((4 w + c) NT + nt)
    // % (CL - 1).
    if (p.xq) {
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
          if (((warp * 4 + c) * NT + nt) % (kRouteCl - 1) == rank - 1) {
            const int tok = nt * 8 + g;
            quant8(xb[c][nt], tok < t, p.xq, p.xsf, tok, k0 + c * 32 + q * 8, kRound, q);
          }
    }
    return;
  }

  // CTA 0: top-k of token j = warp + 16 i once every CTA's logits landed; lane r < k + ns of the token's warp owns
  // expanded entry j * (k + ns) + r and takes its slot in the expert's histogram.
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
      "@!p bra WAIT_%=;\n}" ::"r"(bar)
      : "memory");
  const int ke = p.k + p.ns;
#pragma unroll
  for (int i = 0; i < kRounds; ++i) {
    const int j = warp + kRouteWarps * i;
    if (j < t) {
      uint32_t pk = topk_softmax(*reinterpret_cast<const uint4*>(lg + j * kE + 8 * lane), lane, p.k);
      if (lane < ke) {
        if (lane >= p.k) pk = (uint32_t{kE} << 16) | 0x3F80u;  // shared entry: expert kE, weight bf16(1)
        const int e = static_cast<int>(pk >> 16);
        const int slot = lane < p.k ? atomicAdd(&cnt[e], 1) : j;
        const int idx = j * ke + lane;
        ent[idx] = (e << 16) | slot;
        p.expw[idx] = __ushort_as_bfloat16(static_cast<unsigned short>(pk & 0xFFFFu));
        if (p.packed) p.packed[idx] = pk;
      }
    }
  }
  __syncthreads();

  // FlashInfer routingPermutation (routing_custom cluster path). Warp 0 scans the experts' CTA tiles into offs (first
  // tile of each expert; lane l: experts 8l .. 8l + 7; the shared expert's tiles, at offs[kE], follow the routed
  // ones); then thread e writes expert e's tiles and thread i expanded entry i's permuted row. (A third phase with
  // coalesced tile / padding stores was slower: runs/router-lat.)
  const int lg2 = p.tile_log2, tile = 1 << lg2;
  const int ncta_sh = p.ns ? (t + tile - 1) >> lg2 : 0;
  if (warp == 0) {
    const int4 ca = reinterpret_cast<const int4*>(cnt)[2 * lane], cb = reinterpret_cast<const int4*>(cnt)[2 * lane + 1];
    const int c8[8] = {ca.x, ca.y, ca.z, ca.w, cb.x, cb.y, cb.z, cb.w};
    int nc[8], sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      nc[i] = (c8[i] + tile - 1) >> lg2;
      sum += nc[i];
    }
    int incl = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    int cta = incl - sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      offs[8 * lane + i] = cta;
      cta += nc[i];
    }
    if (lane == 31) {
      offs[kE] = incl;
      *p.total_padded = (incl + ncta_sh) << lg2;
      *p.non_exiting = incl + ncta_sh;
      if (p.hist) p.hist[0] = incl + ncta_sh;
    }
  }
  __syncthreads();
  if (tid <= kE) {
    const int cta0 = offs[tid];
    const int n = tid < kE ? offs[tid + 1] - cta0 : ncta_sh;
    const int count = tid < kE ? cnt[tid] : t;
    for (int c = 0; c < n; ++c) {
      p.cta_batch[cta0 + c] = tid;
      if (p.hist) p.hist[1 + cta0 + c] = tid;
      const int lim1 = (cta0 + c + 1) << lg2;
      const int lim = min(lim1, (cta0 << lg2) + count);
      p.cta_limit[cta0 + c] = lim;
      for (int r = lim; r < lim1; ++r) p.perm2tok[r] = -1;
    }
  }
  if (tid < t * ke) {
    const int v = ent[tid];
    const int perm = (offs[v >> 16] << lg2) + (v & 0xFFFF);
    p.exp2perm[tid] = perm;
    p.perm2tok[perm] = tid / ke;
  }
}

// (tokens per cluster, CTAs per cluster, warps per CTA) of the router_topk variants.
template __global__ void router_topk_kernel<8, 16, 16>(Params);
template __global__ void router_topk_kernel<8, 16, 8>(Params);
template __global__ void router_topk_kernel<16, 8, 16>(Params);
template __global__ void router_topk_kernel<16, 8, 8>(Params);
// Token tiles of 8 (t <= 32).
template __global__ void router_route_kernel<1>(RouteParams);
template __global__ void router_route_kernel<2>(RouteParams);
template __global__ void router_route_kernel<3>(RouteParams);
template __global__ void router_route_kernel<4>(RouteParams);

// ---- Routing from router logits (large T) ---------------------------------------------------------------------------
// Replaces q36k MXFP8 quant -> FlashInfer routingIndicesHistogramScoresKernel -> routingIndicesCoopKernel (latency
// bound at prefill T: ~18 us at T = 4096 on 208 SMs, runs/prefill-moe) by two kernels:
//   route_topk_kernel, nb CTAs (one per SM, one wave) of `tpb` tokens. Its warps take work units in turn, each warp
//     issuing its next unit's loads before it processes the current one: a token's top-k + softmax of the bf16
//     logits (one warp; topk_softmax: FlashInfer's packed entries and weights, bitwise), or 1024 elements of a
//     token's x to MXFP8 (Linear; quant32, one 32-block per lane: quant8's numerics). The CTA's expert histogram
//     gives each expanded entry its slot (shared-memory atomics); writes the histogram row (uint16 counts) and
//     (expert << 24 | slot) into exp2perm.
//   route_permute_kernel, one CTA per kRpGroup topk CTAs: sums the histogram rows (all of them per expert, and those
//     of the CTAs before its group; all rows and the group's first exp2perm entries in flight at once), scans the
//     experts' token tiles as router_route's CTA 0 does (same cta_batch, cta_limit, padding, total_padded,
//     non_exiting; the tiles and padding rows are spread over all CTAs), and rewrites its group's exp2perm entries
//     to permuted rows (+ perm2tok).
// Folded shared expert (ns = 1, as router_route): every token's k + 1-th expanded entry is expert kE with routing
// weight 1; its rows follow the routed experts' tiles, token j at slot j (route_permute writes their maps).
// Slot order within an expert follows the atomics (as FlashInfer's kernels); the routed GEMMs and the combine read
// it through the maps. No state survives a call (no counters to reset), so the workspace needs no initialization.
// runs/prefill-tail/moe: the previous layout (512-thread CTAs, one warp per token pair doing its top-k and then all
// of its x, permute CTAs of 8 topk CTAs summing int32 rows 4 at a time, one thread writing an expert's tiles and
// padding) was bound by per-warp instruction and load-latency chains: 8.5 + 5.9 us at T = 2048, 9.5 + 8.0 us at
// T = 4096 (216 SMs, ncu). perm2tok's scattered stores cost about a cycle each on the storing SM, hence groups of 4.
constexpr int kRlThreads = 1024;  // route_topk_kernel (64 registers: one CTA per SM)
constexpr int kRlWarps = kRlThreads / 32;
constexpr int kQu = 1024;         // x elements per quant unit (32 lanes x one 32-block)
constexpr int kRpThreads = 1024;  // route_permute_kernel
constexpr int kRpWarps = kRpThreads / 32;
constexpr int kRpGroup = 4;
constexpr int kRpRows = kRouteLogitsMaxTiles / kRpWarps;  // histogram rows per permute warp
static_assert(kRpRows * kRpWarps == kRouteLogitsMaxTiles && kRpGroup <= kRpWarps, "route_permute split");

struct LogitsParams {
  const __nv_bfloat16* logits;
  const __nv_bfloat16* x;
  uint32_t* packed;
  __nv_bfloat16* expw;
  uint8_t* xq;
  uint8_t* xsf;
  uint4* hist;  // [nb][kE] uint16 counts: 32 uint4 per row
  int32_t* exp2perm;
  int32_t* perm2tok;
  int32_t* cta_batch;
  int32_t* cta_limit;
  int32_t* total_padded;
  int32_t* non_exiting;
  int t, k, ns, h, tpb, nb, tile_log2;
};

// MXFP8 of one 32-element block of bf16 (raw: k positions col .. col + 31 of a row) by one lane: quant8's numerics
// (the same block max, scale and per-element conversions; the max is order independent).
__device__ __forceinline__ void quant32(const uint4 (&raw)[4], uint8_t* q, uint8_t* sf) {
  const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(raw);
  float m[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float2 f = __bfloat1622float2(hv[i]);
    m[i] = fmaxf(fabsf(f.x), fabsf(f.y));
  }
#pragma unroll
  for (int s = 8; s > 0; s >>= 1)
#pragma unroll
    for (int i = 0; i < s; ++i) m[i] = fmaxf(m[i], m[i + s]);
  const uint32_t s = mxfp8::float_to_ue8m0(fmaxf(m[0], 0.f) * (1.0f / 448.0f));
  const float inv = mxfp8::ue8m0_to_inv_scale(s);
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 a = __bfloat1622float2(hv[2 * i]), b = __bfloat1622float2(hv[2 * i + 1]);
    const __nv_fp8x2_storage_t lo =
        __nv_cvt_float2_to_fp8x2(make_float2(a.x * inv, a.y * inv), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi =
        __nv_cvt_float2_to_fp8x2(make_float2(b.x * inv, b.y * inv), __NV_SATFINITE, __NV_E4M3);
    o[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
  reinterpret_cast<uint4*>(q)[0] = make_uint4(o[0], o[1], o[2], o[3]);
  reinterpret_cast<uint4*>(q)[1] = make_uint4(o[4], o[5], o[6], o[7]);
  *sf = static_cast<uint8_t>(s);
}

[[maybe_unused]]
__global__ void __launch_bounds__(kRlThreads, 1) route_topk_kernel(LogitsParams p) {
  __shared__ int32_t cnt[kE];  // this CTA's expert histogram
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  if (tid < kE) cnt[tid] = 0;
  q36k::pdl_wait_trigger();
  __syncthreads();
  const int tok0 = static_cast<int>(blockIdx.x) * p.tpb;
  const int n = min(p.t, tok0 + p.tpb) - tok0;
  const int qpt = p.h / kQu;  // quant units per token
  const int nu = n * (1 + qpt);
  // Units u = warp, warp + kRlWarps, ..: u < n the top-k of token tok0 + u, then the quant units (token, 1024-slice).
  // The next unit's loads are issued before the current unit is processed.
  auto load = [&](int u, uint4(&b)[4]) {
    if (u < n) {
      b[0] = *reinterpret_cast<const uint4*>(p.logits + static_cast<size_t>(tok0 + u) * kE + 8 * lane);
    } else {
      const int v = u - n;
      const uint4* src = reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(tok0 + v / qpt) * p.h +
                                                        static_cast<size_t>(v % qpt) * kQu + lane * 32);
#pragma unroll
      for (int j = 0; j < 4; ++j) b[j] = src[j];
    }
  };
  uint4 next[4];
  if (warp < nu) load(warp, next);
  for (int u = warp; u < nu; u += kRlWarps) {
    const uint4 cur[4] = {next[0], next[1], next[2], next[3]};
    if (u + kRlWarps < nu) load(u + kRlWarps, next);
    if (u < n) {
      const int tok = tok0 + u;
      const uint32_t pk = topk_softmax(cur[0], lane, p.k);
      if (p.ns && lane == p.k) {
        // Folded shared expert: weight 1 (its sigmoid gate is the combine's); exp2perm from route_permute.
        const int i = tok * (p.k + 1) + p.k;
        p.packed[i] = (static_cast<uint32_t>(kE) << 16) | 0x3F80u;
        p.expw[i] = __float2bfloat16(1.0f);
      }
      if (lane < p.k) {
        const int i = tok * (p.k + p.ns) + lane;
        const uint32_t e = pk >> 16;
        const int slot = atomicAdd(&cnt[e], 1);
        p.packed[i] = pk;
        p.expw[i] = __ushort_as_bfloat16(static_cast<unsigned short>(pk & 0xFFFFu));
        p.exp2perm[i] = static_cast<int32_t>((e << 24) | static_cast<uint32_t>(slot));
      }
    } else {
      const int v = u - n;
      const size_t off = static_cast<size_t>(tok0 + v / qpt) * p.h + static_cast<size_t>(v % qpt) * kQu + lane * 32;
      quant32(cur, p.xq + off, p.xsf + off / 32);
    }
  }
  __syncthreads();
  if (tid < kE / 2)
    reinterpret_cast<uint32_t*>(p.hist + static_cast<size_t>(blockIdx.x) * (kE / 8))[tid] =
        static_cast<uint32_t>(cnt[2 * tid]) | (static_cast<uint32_t>(cnt[2 * tid + 1]) << 16);
}

// Packed uint16 pairs: the per-expert sums stay <= T <= 32768, so word adds never carry between the halves.
__device__ __forceinline__ void add4(uint4& a, const uint4& v) { a.x += v.x, a.y += v.y, a.z += v.z, a.w += v.w; }

// One CTA per kRpGroup consecutive route_topk CTAs (p.nb of them).
[[maybe_unused]]
__global__ void __launch_bounds__(kRpThreads, 1) route_permute_kernel(LogitsParams p) {
  constexpr int kWords = kE / 2;  // uint16 pairs per histogram row

  // Per-warp partial sums of the rows (all, before the group).
  __shared__ uint32_t part_all[kRpWarps][kWords], part_before[kRpWarps][kWords];
  // The group's counts, then the first permuted row of expert e for the group's CTA m.
  __shared__ int32_t gpre[kRpGroup][kE];
  __shared__ int32_t count[kE], cstart[kE + 1];  // tokens and first token tile per expert
  __shared__ int32_t wsum[kE / 32];
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int g = static_cast<int>(blockIdx.x), r0 = g * kRpGroup;
  const int tile = 1 << p.tile_log2;
  const int tok0 = r0 * p.tpb;
  const int kk = p.k + p.ns;                                              // expanded entries per token
  const int i0 = tok0 * kk, i1 = min(p.t, tok0 + kRpGroup * p.tpb) * kk;  // the group's expanded entries
  q36k::pdl_wait_trigger();
  // The group's first 2 x kRpThreads exp2perm entries (expert << 24 | slot) load together with the histogram rows.
  uint32_t e2p[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int i = i0 + tid + j * kRpThreads;
    e2p[j] = i < i1 ? static_cast<uint32_t>(p.exp2perm[i]) : 0u;
  }
  {
    // Warp w: rows w, w + 32, ..; lane l: experts 8l .. 8l + 7. Every load before the first add.
    uint4 v[kRpRows];
#pragma unroll
    for (int j = 0; j < kRpRows; ++j) {
      const int r = warp + j * kRpWarps;
      v[j] = r < p.nb ? p.hist[static_cast<size_t>(r) * (kE / 8) + lane] : make_uint4(0, 0, 0, 0);
    }
    uint4 own = make_uint4(0, 0, 0, 0);
    if (warp < kRpGroup && r0 + warp < p.nb) own = p.hist[static_cast<size_t>(r0 + warp) * (kE / 8) + lane];
    uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int j = 0; j < kRpRows; ++j) {
      add4(a, v[j]);
      if (warp + j * kRpWarps < r0) add4(b, v[j]);
    }
    reinterpret_cast<uint4*>(part_all[warp])[lane] = a;
    reinterpret_cast<uint4*>(part_before[warp])[lane] = b;
    if (warp < kRpGroup) {
      const uint32_t w4[4] = {own.x, own.y, own.z, own.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        gpre[warp][8 * lane + 2 * i] = static_cast<int32_t>(w4[i] & 0xFFFFu);
        gpre[warp][8 * lane + 2 * i + 1] = static_cast<int32_t>(w4[i] >> 16);
      }
    }
  }
  __syncthreads();
  if (tid < 2 * kWords) {
    // Thread (half, word): the word's sum over the 32 warps (all rows for half 0, the rows before the group for 1).
    const int wd = tid % kWords;
    const uint32_t(*part)[kWords] = tid < kWords ? part_all : part_before;
    uint32_t s = 0;
#pragma unroll
    for (int w = 0; w < kRpWarps; ++w) s += part[w][wd];
    int32_t* dst = tid < kWords ? count : cstart;  // cstart: tokens before the group until the scan below
    dst[2 * wd] = static_cast<int32_t>(s & 0xFFFFu);
    dst[2 * wd + 1] = static_cast<int32_t>(s >> 16);
  }
  __syncthreads();
  int ncta = 0, incl = 0, before = 0;
  if (tid < kE) {
    before = cstart[tid];
    ncta = (count[tid] + tile - 1) >> p.tile_log2;
    incl = ncta;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    if (lane == 31) wsum[warp] = incl;
  }
  __syncthreads();
  if (tid < kE) {
    int cbase = 0, total = 0;
#pragma unroll
    for (int w = 0; w < kE / 32; ++w) {
      cbase += w < warp ? wsum[w] : 0;
      total += wsum[w];
    }
    const int cta0 = cbase + incl - ncta;
    cstart[tid] = cta0;
    if (tid == kE - 1) cstart[kE] = total;  // routed tiles; the folded shared expert's follow
    int run = (cta0 << p.tile_log2) + before;
#pragma unroll
    for (int m = 0; m < kRpGroup; ++m) {
      const int c = gpre[m][tid];
      gpre[m][tid] = run;
      run += c;
    }
    if (g == 0 && tid == 0) {
      const int all = total + (p.ns ? (p.t + tile - 1) >> p.tile_log2 : 0);
      *p.total_padded = all << p.tile_log2;
      *p.non_exiting = all;
    }
  }
  __syncthreads();
  const int sh0 = cstart[kE] << p.tile_log2;  // first row of the folded shared expert
  auto rewrite = [&](int i, uint32_t v) {
    const int tok = i / kk;
    const int perm =
        p.ns && i - tok * kk == p.k ? sh0 + tok : gpre[(tok - tok0) / p.tpb][v >> 24] + static_cast<int>(v & 0xFFFFFFu);
    p.exp2perm[i] = perm;
    p.perm2tok[perm] = tok;
  };
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int i = i0 + tid + j * kRpThreads;
    if (i < i1) rewrite(i, e2p[j]);
  }
  for (int i = i0 + tid + 2 * kRpThreads; i < i1; i += kRpThreads) rewrite(i, static_cast<uint32_t>(p.exp2perm[i]));
  const int total = cstart[kE];
  const int sh_tiles = p.ns ? (p.t + tile - 1) >> p.tile_log2 : 0;
  // Routed-GEMM tiles c = g * kRpThreads + tid, .. (expert: the last e with cstart[e] <= c; then the shared expert's).
  for (int c = g * kRpThreads + tid; c < total + sh_tiles; c += static_cast<int>(gridDim.x) * kRpThreads) {
    if (c >= total) {
      p.cta_batch[c] = kE;
      p.cta_limit[c] = min((c + 1) << p.tile_log2, sh0 + p.t);
      continue;
    }
    int lo = 0;
#pragma unroll
    for (int st = kE / 2; st > 0; st >>= 1)
      if (cstart[lo + st] <= c) lo += st;
    p.cta_batch[c] = lo;
    p.cta_limit[c] = min((c + 1) << p.tile_log2, (cstart[lo] << p.tile_log2) + count[lo]);
  }
  // Padding rows of the experts' last tiles: expert e by warp (e / gridDim) % 32 of CTA e % gridDim.
  for (int e = g + static_cast<int>(gridDim.x) * warp; e < kE; e += static_cast<int>(gridDim.x) * kRpWarps) {
    const int lim1 = cstart[e + 1] << p.tile_log2;
    for (int r = (cstart[e] << p.tile_log2) + count[e] + lane; r < lim1; r += 32) p.perm2tok[r] = -1;
  }
  if (g == 0)
    for (int r = sh0 + p.t + tid; r < ((total + sh_tiles) << p.tile_log2); r += kRpThreads) p.perm2tok[r] = -1;
}

}  // namespace
}  // namespace q36k::moe
