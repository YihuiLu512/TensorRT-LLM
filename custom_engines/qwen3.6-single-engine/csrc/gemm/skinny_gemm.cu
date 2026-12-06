// Small-M ("skinny") BF16 GEMM Y[m, n] = X[m, k] W[n, k]^T for decode-size M (m <= 64) (launched by
// crates/q36k/src/gemm/skinny.rs).
//
// One kernel instead of a split-K GEMM + reduce pair at these sizes:
//  - grid = n / 64 weight-row tiles x S K slices; the S CTAs of a tile form a cluster and add their fp32 partial
//    tiles through distributed shared memory in rank order (deterministic; no workspace, no atomics);
//  - each CTA bulk-copies its weight slice (64 rows x k / S) and its activation slice (m rows) into shared memory
//    (with PDL the weight copy is issued before griddepcontrol.wait: weights are never written by a predecessor);
//  - mma.sync m16n8k16 bf16 with fp32 accumulation, the weight rows as the MMA M side (16 rows per warp) and the
//    tokens as N (8-token tiles); 8 warps = 4 row groups x 2 K groups, added in K-group order; one bf16 rounding of
//    the sum, so the result equals a BF16 GEMM's up to fp32 summation order;
//  - inside every 16-element K step each lane loads 4 contiguous elements per row and uses them as the fragment's
//    (k, k + 8) register pair; the same permutation of K applies to both operands, so the dot products are
//    unchanged and every fragment is one 64-bit shared-memory load (row pitch = slice bytes + 32: conflict-free).
#include <cooperative_groups.h>
#include <cuda_bf16.h>

#include "../common/pdl.cuh"
#include "mxfp8.h"

namespace {

constexpr int kTileN = 64;   // weight rows per CTA
constexpr int kKGroups = 2;  // warp groups splitting the CTA's K slice
constexpr int kThreads = 32 * 4 * kKGroups;
constexpr int kHdr = 128;  // two mbarriers, padded

struct Params {
  __nv_bfloat16* y;
  int64_t ldy;
  const uint8_t* x;
  int64_t ldx_bytes;
  const uint8_t* w;
  int64_t w_row_bytes;
  int32_t m;
  int32_t splits, ks, pitch;  // cluster size, slice bytes, smem row pitch (bytes)
  uint32_t off_x, off_t;
};

template <int NT>
__global__ void __launch_bounds__(kThreads, 1) skinny_bf16_kernel(Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr int kTok = 8 * NT;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tq = lane & 3;
  const int splits = p.splits, rank = static_cast<int>(blockIdx.x % static_cast<unsigned>(splits));
  const int64_t n0 = static_cast<int64_t>(blockIdx.x / static_cast<unsigned>(splits)) * kTileN;
  const int ks = p.ks, pitch = p.pitch;
  const int64_t kof = static_cast<int64_t>(rank) * ks;
  const uint32_t bar_w = q36k::smem_u32(smem), bar_x = bar_w + 8;
  uint8_t* const sw = smem + kHdr;
  uint8_t* const sx = smem + p.off_x;
  float* const st = reinterpret_cast<float*>(smem + p.off_t);

  if (tid == 0) {
    q36k::mbar_init(bar_w, 1);
    q36k::mbar_init(bar_x, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // Before the PDL wait: the weight slice only.
  if (warp == 0) {
    if (lane == 0) q36k::mbar_arrive_tx(bar_w, static_cast<uint32_t>(kTileN * ks));
    __syncwarp();
    for (int r = lane; r < kTileN; r += 32)
      q36k::bulk_load(q36k::smem_u32(sw + r * pitch), p.w + (n0 + r) * p.w_row_bytes + kof, static_cast<uint32_t>(ks),
                      bar_w);
  }
  q36k::pdl_wait();
  q36k::pdl_trigger();
  if (warp == 0) {
    if (lane == 0) q36k::mbar_arrive_tx(bar_x, static_cast<uint32_t>(p.m * ks));
    __syncwarp();
    for (int t = lane; t < p.m; t += 32)
      q36k::bulk_load(q36k::smem_u32(sx + t * pitch), p.x + t * p.ldx_bytes + kof, static_cast<uint32_t>(ks), bar_x);
  }
  q36k::mbar_wait(bar_w, 0);
  q36k::mbar_wait(bar_x, 0);
  // Rows 16 rg + {g, g + 8} of the tile, K group kg's steps; token tiles beyond m read stale smem and are dropped.
  const int rg = warp & 3, kg = warp >> 2, steps = ks / 32 / kKGroups;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const uint8_t* const wa = sw + (16 * rg + g) * pitch + 8 * tq + kg * steps * 32;
  const uint8_t* const xa = sx + g * pitch + 8 * tq + kg * steps * 32;
#pragma unroll 4
  for (int s = 0; s < steps; ++s) {
    const uint2 ra = *reinterpret_cast<const uint2*>(wa + s * 32);
    const uint2 rb = *reinterpret_cast<const uint2*>(wa + 8 * pitch + s * 32);
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const uint2 xb = *reinterpret_cast<const uint2*>(xa + 8 * j * pitch + s * 32);
      q36k::mma_bf16(acc[j], ra.x, rb.x, ra.y, rb.y, xb.x, xb.y);
    }
  }

  // K groups in order -> this CTA's partial tile st[row][token].
  __syncthreads();  // every warp is done with sw (red aliases it)
  float* const red = reinterpret_cast<float*>(sw);
  constexpr int kPlane = kTileN * kTok;
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    const int o = (kg * kTileN + 16 * rg + g) * kTok + 8 * j + 2 * tq;
    *reinterpret_cast<float2*>(red + o) = make_float2(acc[j][0], acc[j][1]);
    *reinterpret_cast<float2*>(red + o + 8 * kTok) = make_float2(acc[j][2], acc[j][3]);
  }
  __syncthreads();
  for (int i = tid; i < kPlane; i += kThreads) {
    float v = red[i];
#pragma unroll
    for (int q = 1; q < kKGroups; ++q) v += red[q * kPlane + i];
    st[i] = v;
  }
  // Cluster: rank r adds every rank's partial (rank order) for columns [r, r + 1) * 64 / splits.
  namespace cg = cooperative_groups;
  if (splits > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  } else {
    __syncthreads();
  }
  const int nc = kTileN / splits;
  for (int i = tid; i < p.m * nc; i += kThreads) {
    const int t = i / nc, c = rank * nc + (i - t * nc);
    const int o = c * kTok + t;
    float v;
    if (splits > 1) {
      cg::cluster_group cl = cg::this_cluster();
      v = *cl.map_shared_rank(st + o, 0);
      for (int q = 1; q < splits; ++q) v += *cl.map_shared_rank(st + o, q);
    } else {
      v = st[o];
    }
    p.y[static_cast<int64_t>(t) * p.ldy + n0 + c] = __float2bfloat16(v);
  }
  // Keep this CTA's partial alive until every rank has read it.
  if (splits > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
}

template __global__ void skinny_bf16_kernel<1>(Params);
template __global__ void skinny_bf16_kernel<2>(Params);
template __global__ void skinny_bf16_kernel<3>(Params);
template __global__ void skinny_bf16_kernel<4>(Params);
template __global__ void skinny_bf16_kernel<6>(Params);
template __global__ void skinny_bf16_kernel<8>(Params);

}  // namespace
