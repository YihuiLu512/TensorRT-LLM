// Attention-DP large-step exchanges over peer memory (see dp_xchg.h).
//
// Protocol: every block of every rank, after a phase, adds 1 to each peer's arrival counter of
// that phase (source = this rank) after a system fence; waits compare a peer's counter with
// blocks x epoch. A phase's stores into a peer are complete once the peer's wait for it returns.
// Relayed all-gather segments are sent in chunks with counters of their own (per source and
// chunk) that the forwarding ranks wait for chunk by chunk, compared with lane blocks x the
// source's relay epoch. Every rank runs the same exchanges with the same segments in the same
// order (the step's per-rank counts are the same on every rank), so epochs agree; the counters
// wrap with the epochs.
// Buffer reuse: a rank stores into a peer's destination or staging rows only after both finished
// the previous exchange, whose last wait every rank reaches after consuming what it needed;
// partials are rewritten only after the reduce's last wait, reached after every peer's last load,
// or, for a reduce whose caller says so (XSeg::reuse_after_xchg), after the next exchange's first
// wait, reached after every peer finished this reduce.
// A phase with nothing to wait for in a call (the forwarding of an all-gather without relayed
// segments, the last phase of such a reduce) only counts its blocks in (relaxed adds, so that the
// counters stay at blocks x epoch for the calls that wait): no fence, no wait.
// Count-ins are release adds by one thread per peer after a block barrier: the release is
// cumulative over the block's stores (GLM_XCHG_FENCE=1: the former system fence before each;
// four 1044-row segments of 4096 bf16: all-gather 72 -> 53 us, reduce 78 -> 63 us).
#include "dp_xchg.h"

#include <algorithm>
#include <cstdlib>
#include "pdl.cuh"

namespace glm {
namespace k {

namespace {
constexpr int kThreads = 512;
constexpr int kBlocks = 132;  // all co-resident: blocks wait for other ranks' blocks
// Blocks per call (the same on every rank): an all-gather's peer stores reach the link rate from
// few SMs (four 1044-row segments of 8192 bytes: 132 blocks 52.8 us, 32 48.7, 16 48.0; 2384-byte
// rows 26.4 / 22.2 / 22.3), leaving the others to concurrent work; a reduce's peer loads need
// them all (132 62.2 us, 64 62.7, 32 91.9). GLM_XCHG_AG_BLOCKS / GLM_XCHG_RS_BLOCKS override.
int env_blocks(const char* name, int dflt) {
  const char* e = getenv(name);
  return e ? std::max(1, std::min(kBlocks, atoi(e))) : dflt;
}
int ag_blocks() {
  static const int v = env_blocks("GLM_XCHG_AG_BLOCKS", 32);
  return v;
}
int rs_blocks() {
  static const int v = env_blocks("GLM_XCHG_RS_BLOCKS", kBlocks);
  return v;
}
// counter words: [kind][source] for the phases, then [source][chunk] for relayed chunks
constexpr int kAgP1 = 0, kAgP2 = 1, kRsA = 2, kRsB = 3, kChunkBase = 4 * kXMax;
static_assert(kChunkBase + kXMax * kXChunks <= kXFlagWords, "counter words");

struct XArgs {
  uint8_t* dst[kXMax];         // all-gather: destination bases; reduce: owners' output bases
  const uint8_t* part[kXMax];  // reduce: partial bases
  uint32_t* flags[kXMax];
  const uint8_t* src;          // all-gather: this rank's segment
  int n[kXMax], off[kXMax], out_off[kXMax];
  uint32_t rep[kXMax];         // all-gather: relay epochs by source
  int dp, me;
  uint32_t vrow;               // 16-byte vectors per row
  uint32_t epoch;
  int relays;                  // segments relayed
  int last_wait;               // reduce: the last phase waits (relayed segments, or partials reused right after)
  int fence;                   // GLM_XCHG_FENCE=1: a system fence before each count-in
  int dbg;                     // GLM_XCHG_DBG: block 0 prints its phase times
};

__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void red_release_sys_add(uint32_t* p, uint32_t v) {
  asm volatile("red.release.sys.global.add.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void red_relaxed_sys_add(uint32_t* p, uint32_t v) {
  asm volatile("red.relaxed.sys.global.add.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void spin_until(const uint32_t* p, uint32_t want) {
  while ((int)(ld_acquire_sys(p) - want) < 0) {
  }
}

// this block's stores of the phase are done: count them in at every peer
__device__ __forceinline__ void signal(const XArgs& a, int kind) {
  __syncthreads();
  const int t = threadIdx.x;
  if (t < a.dp && t != a.me) {
    if (a.fence) __threadfence_system();
    red_release_sys_add(a.flags[t] + kind * kXMax + a.me, 1u);
  }
}
// a phase this call does not wait for: its count only
__device__ __forceinline__ void count_only(const XArgs& a, int kind) {
  const int t = threadIdx.x;
  if (t < a.dp && t != a.me) red_relaxed_sys_add(a.flags[t] + kind * kXMax + a.me, 1u);
}
// every peer's blocks counted in their stores of the phase
__device__ __forceinline__ void wait_all(const XArgs& a, int kind) {
  const int t = threadIdx.x;
  if (t < a.dp && t != a.me) spin_until(a.flags[a.me] + kind * kXMax + t, gridDim.x * a.epoch);
  __syncthreads();
}

__device__ __forceinline__ void acc8(float* acc, const uint4& u) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 f = __bfloat1622float2(h[e]);
    acc[2 * e] += f.x;
    acc[2 * e + 1] += f.y;
  }
}
__device__ __forceinline__ uint4 pack8(const float* acc) {
  uint4 w;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
  for (int e = 0; e < 4; ++e) h[e] = __floats2bfloat162_rn(acc[2 * e], acc[2 * e + 1]);
  return w;
}

// Segments of at least kXSplitRows rows are relayed (all-gather: sent in parts to the other ranks,
// which forward them; reduce: summed in parts by the other ranks) when at most kXSplitMax of them
// are large: with every rank's segment large, each rank's links already carry its own segment's
// traffic and a relay only adds a phase (four 4096-row segments: reduce 305 us relayed vs 183
// direct).
__device__ __forceinline__ bool relayed(const XArgs& a, int s) {
  int large = 0;
  for (int r = 0; r < a.dp; ++r) large += a.n[r] >= kXSplitRows;
  return a.n[s] >= kXSplitRows && large <= kXSplitMax;
}
// part j (of np) of an n-row segment: rows [r0, r1)
__device__ __forceinline__ void part_rows(int n, int np, int j, int& r0, int& r1) {
  const int rows = (n + np - 1) / np;
  r0 = min(n, j * rows);
  r1 = min(n, r0 + rows);
}

// All-gather. Phase 1, this rank's segment: relayed, part j goes to rank me + 1 + j in kXChunks
// chunks (lanes of blocks, one per part, and one for the own copy), each chunk counted in at that
// rank, which forwards it as soon as it is complete (phase 2); not relayed, every rank directly.
__global__ void __launch_bounds__(kThreads) x_ag_kernel(const XArgs a) {
  pdl_entry();
  const unsigned long long t0 = a.dbg ? gtime() : 0;
  const int dp = a.dp, me = a.me, np = dp - 1;
  const size_t V = a.vrow;
  const int n = a.n[me];
  if (n > 0) {
    const uint4* src = reinterpret_cast<const uint4*>(a.src);
    const size_t base = (size_t)a.off[me] * V;
    uint4* own = reinterpret_cast<uint4*>(a.dst[me]) + base;
    const bool copy_own = reinterpret_cast<const void*>(own) != reinterpret_cast<const void*>(src);
    if (relayed(a, me)) {
      // every block: warp w stores part j = w % np (to rank me + 1 + j) and the own copy of it, so
      // that every SM's stores go out to all the peers together; chunk by chunk, each counted in
      // at every forwarding rank once every block finished it
      constexpr int kWarps = kThreads / 32;
      const int w = threadIdx.x / 32, l = threadIdx.x % 32, j = w % np, wb = w / np;
      const int wpp = (kWarps - j + np - 1) / np;  // warps of part j per block
      const int d = (me + 1 + j) % dp;
      int r0, r1;
      part_rows(n, np, j, r0, r1);
      const int cr = (r1 - r0 + kXChunks - 1) / kXChunks;
      uint4* to = reinterpret_cast<uint4*>(a.dst[d]) + base;
      const size_t stride = (size_t)gridDim.x * wpp * 32;
      for (int c = 0; c < kXChunks; ++c) {
        const size_t v0 = (size_t)min(r1, r0 + c * cr) * V;
        const size_t v1 = (size_t)min(r1, r0 + (c + 1) * cr) * V;
        for (size_t i = v0 + ((size_t)blockIdx.x * wpp + wb) * 32 + l; i < v1; i += stride) {
          const uint4 v = __ldcg(src + i);
          to[i] = v;
          if (copy_own) own[i] = v;
        }
        __syncthreads();
        if (threadIdx.x < np) {
          __threadfence_system();
          red_release_sys_add(a.flags[(me + 1 + threadIdx.x) % dp] + kChunkBase + me * kXChunks + c, 1u);
        }
      }
    } else {
      for (size_t i = blockIdx.x * (size_t)kThreads + threadIdx.x; i < (size_t)n * V;
           i += (size_t)gridDim.x * kThreads) {
        const uint4 v = __ldcg(src + i);
        for (int k = 1; k < dp; ++k) reinterpret_cast<uint4*>(a.dst[(me + k) % dp])[base + i] = v;
        if (copy_own) own[i] = v;
      }
    }
  }
  signal(a, kAgP1);
  const unsigned long long t1 = a.dbg ? gtime() : 0;
  // phase 2: this rank's part of every other rank's relayed segment, chunk by chunk as it arrives,
  // to the ranks other than its source and this rank
  for (int s = 0; s < dp && a.relays; ++s) {
    if (s == me || !relayed(a, s)) continue;
    const int j = (me - s - 1 + dp) % dp, nbl = gridDim.x;
    int r0, r1;
    part_rows(a.n[s], np, j, r0, r1);
    const int cr = (r1 - r0 + kXChunks - 1) / kXChunks;
    const size_t base = (size_t)a.off[s] * V;
    const uint4* from = reinterpret_cast<const uint4*>(a.dst[me]) + base;
    for (int c = 0; c < kXChunks; ++c) {
      if (threadIdx.x == 0)
        spin_until(a.flags[me] + kChunkBase + s * kXChunks + c, (uint32_t)nbl * a.rep[s]);
      __syncthreads();
      const size_t v0 = (size_t)min(r1, r0 + c * cr) * V;
      const size_t v1 = (size_t)min(r1, r0 + (c + 1) * cr) * V;
      for (size_t i = v0 + blockIdx.x * (size_t)kThreads + threadIdx.x; i < v1;
           i += (size_t)gridDim.x * kThreads) {
        const uint4 v = __ldcg(from + i);
        for (int k = 0; k < dp; ++k)
          if (k != s && k != me) reinterpret_cast<uint4*>(a.dst[k])[base + i] = v;
      }
    }
  }
  if (a.relays)
    signal(a, kAgP2);
  else
    count_only(a, kAgP2);
  const unsigned long long t2 = a.dbg ? gtime() : 0;
  wait_all(a, kAgP1);
  if (a.relays) wait_all(a, kAgP2);
  if (a.dbg && blockIdx.x == 0 && threadIdx.x == 0)
    printf("XDBG ag ep %u me %d n %d %d %d %d entry %llu p1 %llu p2 %llu end %llu\n", a.epoch, me,
           a.n[0], a.n[1], a.n[2], a.n[3], t0, t1 - t0, t2 - t0, gtime() - t0);
}

// Reduce, after every rank's partials are complete (a wait for every rank): the ranks other than
// a relayed segment's owner each sum a part of it (loads of the part's rows from every rank at once,
// rank order, fp32, one rounding) and store the sum into the owner's rows, so that the owner's
// inbound carries its rows once (1-segment microbenchmark: 92 us vs 159 NCCL; staging the parts by
// stores first and summing locally took 124: two transfer phases instead of one); owners of
// segments that are not relayed sum them themselves.
__global__ void __launch_bounds__(kThreads) x_rs_kernel(const XArgs a) {
  pdl_entry();
  const unsigned long long t0 = a.dbg ? gtime() : 0;
  signal(a, kRsA);
  wait_all(a, kRsA);
  const unsigned long long t1 = a.dbg ? gtime() : 0;
  const int dp = a.dp, me = a.me, np = dp - 1;
  const size_t V = a.vrow;
  for (int s = 0; s < dp; ++s) {
    const int ns = a.n[s];
    if (ns == 0) continue;
    int r0 = 0, r1 = ns;
    if (relayed(a, s)) {
      if (s == me) continue;
      part_rows(ns, np, (me - s - 1 + dp) % dp, r0, r1);
    } else if (s != me) {
      continue;
    }
    const size_t pbase = (size_t)a.off[s] * V;
    uint4* o = reinterpret_cast<uint4*>(a.dst[s]) + (size_t)a.out_off[s] * V;
    for (size_t i = (size_t)r0 * V + blockIdx.x * (size_t)kThreads + threadIdx.x;
         i < (size_t)r1 * V; i += (size_t)gridDim.x * kThreads) {
      uint4 u[kXMax];
#pragma unroll
      for (int r = 0; r < kXMax; ++r)
        if (r < dp) u[r] = __ldcg(reinterpret_cast<const uint4*>(a.part[r]) + pbase + i);
      float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int r = 0; r < kXMax; ++r)
        if (r < dp) acc8(acc, u[r]);
      o[i] = pack8(acc);
    }
  }
  if (a.last_wait)
    signal(a, kRsB);
  else
    count_only(a, kRsB);
  const unsigned long long t2 = a.dbg ? gtime() : 0;
  // every owner's rows are complete; nobody reads this rank's partials any more
  if (a.last_wait) wait_all(a, kRsB);
  if (a.dbg && blockIdx.x == 0 && threadIdx.x == 0)
    printf("XDBG rs ep %u me %d n %d %d %d %d entry %llu a %llu b %llu end %llu\n", a.epoch, me,
           a.n[0], a.n[1], a.n[2], a.n[3], t0, t1 - t0, t2 - t0, gtime() - t0);
}

XArgs make_args(const XPeers& peers, int me, const XSeg& seg, uint32_t epoch) {
  CHECK(seg.dp >= 2 && seg.dp <= kXMax && me >= 0 && me < seg.dp, "x exchange: ranks");
  XArgs a{};
  for (int r = 0; r < seg.dp; ++r) {
    a.flags[r] = peers.flags[r];
    a.n[r] = seg.n[r];
    a.off[r] = seg.off[r];
  }
  a.dp = seg.dp;
  a.me = me;
  a.epoch = epoch;
  static const int dbg = [] {
    const char* e = getenv("GLM_XCHG_DBG");
    return e && e[0] == '1' ? 1 : 0;
  }();
  static const int fence = [] {
    const char* e = getenv("GLM_XCHG_FENCE");
    return e && e[0] == '1' ? 1 : 0;
  }();
  a.dbg = dbg;
  a.fence = fence;
  int large = 0;
  for (int r = 0; r < seg.dp; ++r) large += seg.n[r] >= kXSplitRows;
  for (int r = 0; r < seg.dp; ++r) a.relays += seg.n[r] >= kXSplitRows && large <= kXSplitMax;
  // (GLM_XCHG_REUSE=0: every reduce waits for its last phase)
  static const bool reuse = [] {
    const char* e = getenv("GLM_XCHG_REUSE");
    return !(e && e[0] == '0');
  }();
  a.last_wait = a.relays > 0 || !(seg.reuse_after_xchg && reuse);
  return a;
}

int large_segments(const XSeg& seg) {
  int large = 0;
  for (int r = 0; r < seg.dp; ++r) large += seg.n[r] >= kXSplitRows;
  return large;
}
}  // namespace

void x_allgather(const XPeers& peers, int me, const XSeg& seg, const void* src, void* const* dst,
                 size_t row_bytes, uint32_t epoch, uint32_t* relay_epochs, cudaStream_t st) {
  CHECK(row_bytes % 16 == 0, "x_allgather: rows of 16-byte vectors");
  XArgs a = make_args(peers, me, seg, epoch);
  const bool relay = large_segments(seg) <= kXSplitMax;
  for (int r = 0; r < seg.dp; ++r) {
    a.dst[r] = static_cast<uint8_t*>(dst[r]);
    if (relay && seg.n[r] >= kXSplitRows) ++relay_epochs[r];  // (the same calls on every rank)
    a.rep[r] = relay_epochs[r];
  }
  a.src = static_cast<const uint8_t*>(src);
  a.vrow = (uint32_t)(row_bytes / 16);
  launch_pdl(x_ag_kernel, dim3(ag_blocks()), dim3(kThreads), 0, st, a);
}

void x_reduce(const XPeers& peers, int me, const XSeg& seg, bf16* const* part, bf16* const* out,
              const int* out_off, int H, uint32_t epoch, cudaStream_t st) {
  CHECK(H % 8 == 0, "x_reduce: rows of 16-byte vectors");
  XArgs a = make_args(peers, me, seg, epoch);
  for (int r = 0; r < seg.dp; ++r) {
    a.dst[r] = reinterpret_cast<uint8_t*>(out[r]);
    a.part[r] = reinterpret_cast<const uint8_t*>(part[r]);
    a.out_off[r] = out_off[r];
  }
  a.vrow = (uint32_t)(H / 8);
  launch_pdl(x_rs_kernel, dim3(rs_blocks()), dim3(kThreads), 0, st, a);
}

}  // namespace k
}  // namespace glm
