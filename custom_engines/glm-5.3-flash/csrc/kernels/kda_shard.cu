// Attention DP, decode: the KDA in_proj sharded over the ranks by heads (see kda_shard.h).
#include "kda_shard.h"

#include <algorithm>

#include "pdl.cuh"

namespace glm {
namespace k {

namespace {
constexpr uint32_t kSentinelBf2 = 0x80008000u;  // two bf16 -0.0
constexpr int kThreads = 512;

__device__ __forceinline__ uint4 ld_volatile16(const void* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t clear_neg_zero(uint32_t w) {
  const uint32_t lo = (w & 0xffffu) == 0x8000u ? 0u : (w & 0xffffu);
  const uint32_t hi = (w >> 16) == 0x8000u ? 0u : (w & 0xffff0000u);
  return lo | hi;
}
__device__ __forceinline__ bool has_sentinel(uint32_t w) {
  return (w & 0xffffu) == 0x8000u || (w >> 16) == 0x8000u;
}
__device__ __forceinline__ bool has_sentinel4(const uint4& u) {
  return has_sentinel(u.x) || has_sentinel(u.y) || has_sentinel(u.z) || has_sentinel(u.w);
}

// per-block call state {epoch, chunks of the previous call} (as dp_comm's v2 kernels): block b reads
// slot b and writes slots b, b + G, b + 2G, ...
__device__ __forceinline__ uint2 slot_load(const uint32_t* state) {
  return __ldcg(reinterpret_cast<const uint2*>(state) + blockIdx.x);
}
__device__ __forceinline__ void slot_store(uint32_t* state, uint32_t epoch, uint32_t chunks) {
  __syncthreads();
  for (int s = blockIdx.x + threadIdx.x * gridDim.x; s < kDpSlots; s += blockDim.x * gridDim.x)
    reinterpret_cast<uint2*>(state)[s] = make_uint2(epoch, chunks);
}

__global__ void fill_kernel(uint4* p, size_t n) {
  const uint4 s = make_uint4(kSentinelBf2, kSentinelBf2, kSentinelBf2, kSentinelBf2);
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x)
    p[i] = s;
}

// 1) push: slice chunk cc (8 columns) of gathered row i -> owner q's row j: q | k | v chunks of
//    head slice h0 to columns part * H D + h0 D + .., beta chunks to 3 H D + h0 + .., f_a | g_a
//    chunks (own rows only) to 3 H D + H + ..; 2) clear the previous call's chunks of this rank's
//    buffer `old`; 3) poll this rank's rows of buffer `cur` (every chunk written by some rank) and
//    copy them into proj.
__global__ void __launch_bounds__(kThreads) kpx_exchange_kernel(
    bf16* __restrict__ proj, const bf16* slice, const KpxGeom g, const DpCounts c,
    const KpxPeers peers, uint32_t* state, int rank) {
  pdl_entry();
  const uint2 st = slot_load(state);
  const uint32_t epoch = st.x + 1;
  const size_t prev_chunks = st.y;
  const int cur = epoch % 3, old = (epoch + 2) % 3;
  const size_t buf = (size_t)kKpxRows * g.n_in;
  const int hds8 = g.hs * g.head_dim / 8, hdf = g.heads * g.head_dim;
  const int h0 = rank * g.hs;
  const int CQ = 3 * hds8, CP = CQ + g.hs / 8, CS = g.nin / 8, NC = g.n_in / 8;
  const int total = c.total(), T = c.n[rank];
  const size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const size_t nth = (size_t)gridDim.x * blockDim.x;
  for (size_t idx = tid; idx < (size_t)total * CS; idx += nth) {
    const int i = (int)(idx / CS), cc = (int)(idx % CS);
    int q = 0, j = i;
    while (j >= c.n[q]) j -= c.n[q++];
    if (cc >= CP && q != rank) continue;
    uint4 v = __ldcg(reinterpret_cast<const uint4*>(slice + (size_t)i * g.nin) + cc);
    v.x = clear_neg_zero(v.x);
    v.y = clear_neg_zero(v.y);
    v.z = clear_neg_zero(v.z);
    v.w = clear_neg_zero(v.w);
    const int col = cc < CQ ? (cc / hds8) * hdf + h0 * g.head_dim + (cc % hds8) * 8
                    : cc < CP ? 3 * hdf + h0 + (cc - CQ) * 8
                              : 3 * hdf + g.heads + (cc - CP) * 8;
    *reinterpret_cast<uint4*>(peers.recv[q] + cur * buf + (size_t)j * g.n_in + col) = v;
  }
  const uint4 sent = make_uint4(kSentinelBf2, kSentinelBf2, kSentinelBf2, kSentinelBf2);
  uint4* clr = reinterpret_cast<uint4*>(peers.recv[rank] + old * buf);
  for (size_t idx = tid; idx < prev_chunks; idx += nth) clr[idx] = sent;
  const bf16* mine = peers.recv[rank] + cur * buf;
  for (size_t idx = tid; idx < (size_t)T * NC; idx += nth) {
    uint4 u;
    do {
      u = ld_volatile16(mine + idx * 8);
    } while (has_sentinel4(u));
    reinterpret_cast<uint4*>(proj)[idx] = u;
  }
  slot_store(state, epoch, (uint32_t)((size_t)T * NC));
}

// co-resident blocks (they wait on the peers' pushes, which wait on nothing): one per SM
int max_blocks() {
  static const int n = [] {
    int dev = 0, sms = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return std::min(sms, kDpSlots);
  }();
  return n;
}
}  // namespace

size_t kpx_recv_elems(int n_in) { return (size_t)3 * kKpxRows * n_in; }

void kpx_init(bf16* recv, int n_in, cudaStream_t st) {
  fill_kernel<<<256, 256, 0, st>>>(reinterpret_cast<uint4*>(recv), kpx_recv_elems(n_in) / 8);
  CUDA_CHECK(cudaGetLastError());
}

void kpx_exchange(bf16* proj, const bf16* slice, const KpxGeom& g, const DpCounts& c,
                  const KpxPeers& peers, uint32_t* state, int rank, cudaStream_t st) {
  CHECK(c.max() <= kKpxRows && c.dp <= kDpMax && g.hs % 8 == 0 && g.heads % 8 == 0 &&
            g.n_in % 8 == 0 && g.nin % 8 == 0 && g.hs * c.dp == g.heads &&
            g.nin == 3 * g.hs * g.head_dim + g.hs + 2 * g.head_dim &&
            g.n_in == 3 * g.heads * g.head_dim + g.heads + 2 * g.head_dim,
        "kpx_exchange: shapes");
  const size_t work = std::max((size_t)c.total() * (g.nin / 8), (size_t)c.n[rank] * (g.n_in / 8));
  const int blocks = (int)std::max<size_t>(1, std::min<size_t>(max_blocks(), cdiv(work, kThreads)));
  launch_pdl(kpx_exchange_kernel, dim3(blocks), dim3(kThreads), 0, st, proj, slice, g, c, peers,
             state, rank);
}

}  // namespace k
}  // namespace glm
