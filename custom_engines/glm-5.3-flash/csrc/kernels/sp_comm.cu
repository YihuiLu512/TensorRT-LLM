// Sequence-parallel boundary collectives over peer memory (see sp_comm.h).
//
// Protocol: block 0 of each call signals every rank (one epoch flag per source rank, after a
// system fence) that this rank's input rows are complete; every block waits for every rank's
// signal, then pulls. The pulled rows are not overwritten before every reader finished: a rank
// rewrites its out rows only after its next all-gather, and its x rows only after its next
// reduce-scatter, both of which wait for every rank's signal of a later call.
#include "pdl.cuh"
#include "reduce.cuh"
#include "sp_comm.h"
#include "sp_sync.cuh"

namespace glm {
namespace k {

namespace {
constexpr int kThreads = 512;
constexpr int kBlocks = 132;

__device__ __forceinline__ void st_release_sys(uint32_t* p, uint32_t v) { sp_st_release_sys(p, v); }
__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* p) { return sp_ld_acquire_sys(p); }
__device__ __forceinline__ void red_release_sys_add(uint32_t* p, uint32_t v) {
  sp_red_release_sys_add(p, v);
}

// signal (block 0) and wait for every rank's flag of kind `kind` at the call's epoch
__device__ __forceinline__ void sp_barrier(const SpPeers& p, int tp, int rank, int kind,
                                           uint32_t epoch) {
  if (blockIdx.x == 0 && threadIdx.x < tp) {
    __threadfence_system();
    st_release_sys(p.flags[threadIdx.x] + kind * kSpMaxTp + rank, epoch);
  }
  if (threadIdx.x < tp)
    while (ld_acquire_sys(p.flags[rank] + kind * kSpMaxTp + threadIdx.x) < epoch) {
    }
  __syncthreads();
}

// the last block to finish records the call's epoch
__device__ __forceinline__ void finish(uint32_t* state, int which, uint32_t epoch) {
  __shared__ bool last;
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(&state[2 + which], 1u) == gridDim.x - 1;
  __syncthreads();
  if (last && threadIdx.x == 0) {
    state[which] = epoch;
    state[2 + which] = 0;
    __threadfence();
  }
}
}  // namespace

__global__ void __launch_bounds__(kThreads) sp_rs_pull_kernel(const SpPeers p, int tp, int rank,
                                                              int q0, int nrows, int H,
                                                              uint32_t* state) {
  pdl_entry();
  const uint32_t epoch = state[0] + 1;  // (state[0] changes after every block counted in)
  sp_barrier(p, tp, rank, 0, epoch);
  const int V = H / 8;
  const size_t n = (size_t)nrows * V;
  const size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const size_t nth = (size_t)gridDim.x * blockDim.x;
  bf16* const mine = p.out[rank];
  for (size_t idx = tid; idx < n; idx += nth) {
    const size_t off = ((size_t)q0 + idx / V) * H + (idx % V) * 8;
    uint4 u[kSpMaxTp];
#pragma unroll
    for (int r = 0; r < kSpMaxTp; ++r)
      if (r < tp) u[r] = __ldcg(reinterpret_cast<const uint4*>(p.out[r] + off));
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int r = 0; r < kSpMaxTp; ++r) {
      if (r >= tp) break;
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u[r]);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(h[e]);
        acc[2 * e] += f.x;
        acc[2 * e + 1] += f.y;
      }
    }
    store8(mine + off, acc);
  }
  finish(state, 0, epoch);
}

// sp_rs_pull_kernel's sum (rank order, fp32, one bf16 rounding) feeding mhc_post_kernel's
// arithmetic for the same 8 elements of every stream (the same expressions, so bitwise both):
// kU vectors per thread and iteration, every load of them issued before the first use.
template <int kU>
__global__ void __launch_bounds__(kThreads) sp_rs_post_kernel(const SpPeers p, int tp, int rank,
                                                              int q0, int nrows, int H,
                                                              bf16* __restrict__ sq,
                                                              const float* __restrict__ post,
                                                              const float* __restrict__ comb,
                                                              uint32_t* state) {
  pdl_entry();
  constexpr int hc = 4;
  const uint32_t epoch = state[0] + 1;
  sp_barrier(p, tp, rank, 0, epoch);
  const int V = H / 8;
  const size_t n = (size_t)nrows * V;
  const size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const size_t nth = (size_t)gridDim.x * blockDim.x;
  for (size_t idx0 = tid; idx0 < n; idx0 += kU * nth) {
    uint4 u[kU][kSpMaxTp], sv[kU][hc];
    size_t row[kU];
    int d8[kU];
    bool ok[kU];
#pragma unroll
    for (int w = 0; w < kU; ++w) {
      const size_t idx = idx0 + w * nth;
      ok[w] = idx < n;
      row[w] = ok[w] ? idx / V : 0;
      d8[w] = ok[w] ? (int)(idx % V) : 0;
      const size_t off = ((size_t)q0 + row[w]) * H + d8[w] * 8;
      if (ok[w]) {
#pragma unroll
        for (int r = 0; r < kSpMaxTp; ++r)
          if (r < tp) u[w][r] = __ldcg(reinterpret_cast<const uint4*>(p.out[r] + off));
        const bf16* s = sq + row[w] * hc * H + d8[w] * 8;
#pragma unroll
        for (int i = 0; i < hc; ++i)
          sv[w][i] = __ldcg(reinterpret_cast<const uint4*>(s + (size_t)i * H));
      }
    }
#pragma unroll
    for (int w = 0; w < kU; ++w) {
      if (!ok[w]) continue;
      float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int r = 0; r < kSpMaxTp; ++r) {
        if (r >= tp) break;
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u[w][r]);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(h[e]);
          acc[2 * e] += f.x;
          acc[2 * e + 1] += f.y;
        }
      }
      // mhc_post_kernel with x = bf16(acc)
      const size_t t = row[w];
      float c[hc][hc], pp[hc];
#pragma unroll
      for (int i = 0; i < hc; ++i) {
        pp[i] = post[t * hc + i];
#pragma unroll
        for (int j = 0; j < hc; ++j) c[i][j] = comb[t * hc * hc + i * hc + j];
      }
      float r[hc][8], xv[8];
#pragma unroll
      for (int i = 0; i < hc; ++i) load8(reinterpret_cast<const bf16*>(&sv[w][i]), r[i]);
#pragma unroll
      for (int e = 0; e < 8; ++e) xv[e] = bf16r(acc[e]);
      bf16* s = sq + t * hc * H + d8[w] * 8;
#pragma unroll
      for (int j = 0; j < hc; ++j) {
        float o[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float a = 0.f;
#pragma unroll
          for (int i = 0; i < hc; ++i) a += c[i][j] * r[i][e];
          o[e] = a + pp[j] * xv[e];
        }
        store8(s + (size_t)j * H, o);
      }
    }
  }
  finish(state, 0, epoch);
}

__global__ void __launch_bounds__(kThreads) sp_ag_pull_kernel(const SpPeers p, int tp, int rank,
                                                              int Tq, int T, int H,
                                                              uint32_t* state) {
  pdl_entry();
  const uint32_t epoch = state[1] + 1;
  sp_barrier(p, tp, rank, 1, epoch);
  const int V = H / 8;
  const size_t per = (size_t)Tq * V;  // 16-byte vectors of one rank's rows
  const size_t n = per * (tp - 1);
  const size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const size_t nth = (size_t)gridDim.x * blockDim.x;
  uint4* const mine = reinterpret_cast<uint4*>(p.x[rank]);
  size_t idx = tid;
  // two vectors per thread and iteration (their loads in flight together)
  for (; idx + nth < n; idx += 2 * nth) {
    uint4 v[2];
    size_t o[2];
    bool ok[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const size_t i = idx + u * nth;
      const int k = (int)(i / per), src = k < rank ? k : k + 1;
      const size_t row = (size_t)src * Tq + (i % per) / V;
      ok[u] = row < (size_t)T;
      o[u] = row * V + (i % per) % V;
      if (ok[u]) v[u] = __ldcg(reinterpret_cast<const uint4*>(p.x[src]) + o[u]);
    }
#pragma unroll
    for (int u = 0; u < 2; ++u)
      if (ok[u]) mine[o[u]] = v[u];
  }
  for (; idx < n; idx += nth) {
    const int k = (int)(idx / per), src = k < rank ? k : k + 1;
    const size_t row = (size_t)src * Tq + (idx % per) / V;
    if (row < (size_t)T) {
      const size_t o = row * V + (idx % per) % V;
      mine[o] = __ldcg(reinterpret_cast<const uint4*>(p.x[src]) + o);
    }
  }
  finish(state, 1, epoch);
}

// The peers' rows are free to overwrite: every peer read its x for the last time in the sublayer
// before this boundary's reduce-scatter, which this rank passed only after every peer arrived in it.
__global__ void __launch_bounds__(kThreads) sp_ag_push_kernel(const SpPeers p, int tp, int rank,
                                                              int Tq, int T, int H,
                                                              uint32_t* state) {
  pdl_entry();
  const uint32_t epoch = state[1] + 1;
  const int V = H / 8;
  const int r0 = min(T, rank * Tq), r1 = min(T, r0 + Tq);
  const size_t n = (size_t)(r1 - r0) * V, base = (size_t)r0 * V;
  const size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const size_t nth = (size_t)gridDim.x * blockDim.x;
  const uint4* const src = reinterpret_cast<const uint4*>(p.x[rank]) + base;
  for (size_t i = tid; i < n; i += nth) {
    const uint4 v = __ldcg(src + i);
#pragma unroll
    for (int k = 1; k < kSpMaxTp; ++k) {
      if (k >= tp) break;
      reinterpret_cast<uint4*>(p.x[(rank + k) % tp])[base + i] = v;
    }
  }
  // this block's stores, counted in at every peer; then every peer's blocks, counted in here
  __syncthreads();
  if (threadIdx.x < tp && threadIdx.x != rank) {
    __threadfence_system();
    red_release_sys_add(p.flags[threadIdx.x] + 2 * kSpMaxTp + rank, 1u);
    const uint32_t want = gridDim.x * epoch;
    while ((int)(ld_acquire_sys(p.flags[rank] + 2 * kSpMaxTp + threadIdx.x) - want) < 0) {
    }
  }
  finish(state, 1, epoch);
}

void sp_rs_pull(const SpPeers& peers, int tp, int rank, int q0, int nrows, int H, uint32_t* state,
                cudaStream_t st) {
  CHECK(H % 8 == 0 && tp <= kSpMaxTp, "sp_rs_pull: shape");
  launch_pdl(sp_rs_pull_kernel, dim3(kBlocks), dim3(kThreads), 0, st, peers, tp, rank, q0,
             std::max(nrows, 0), H, state);
}

void sp_rs_post(const SpPeers& peers, int tp, int rank, int q0, int nrows, int H, bf16* sq,
                const float* post, const float* comb, uint32_t* state, cudaStream_t st) {
  CHECK(H % 8 == 0 && tp <= kSpMaxTp, "sp_rs_post: shape");
  // (4-GPU harness, T 8200: one vector per thread and two 512-thread blocks per SM 91.3 us; two
  // vectors 92.8, 132 blocks 93.6 / 98.4; four vectors ~126)
  static const int unroll = [] {
    const char* e = getenv("GLM_SP_RS_U");
    return e ? atoi(e) : 1;
  }();
  static const int blocks = [] {
    const char* e = getenv("GLM_SP_RS_BLOCKS");
    return e ? atoi(e) : 2 * kBlocks;
  }();
  if (unroll == 2)
    launch_pdl(sp_rs_post_kernel<2>, dim3(blocks), dim3(kThreads), 0, st, peers, tp, rank, q0,
               std::max(nrows, 0), H, sq, post, comb, state);
  else
    launch_pdl(sp_rs_post_kernel<1>, dim3(blocks), dim3(kThreads), 0, st, peers, tp, rank, q0,
               std::max(nrows, 0), H, sq, post, comb, state);
}

void sp_ag_pull(const SpPeers& peers, int tp, int rank, int Tq, int T, int H, uint32_t* state,
                cudaStream_t st) {
  CHECK(H % 8 == 0 && tp <= kSpMaxTp, "sp_ag_pull: shape");
  launch_pdl(sp_ag_pull_kernel, dim3(kBlocks), dim3(kThreads), 0, st, peers, tp, rank, Tq, T, H,
             state);
}

void sp_ag_push(const SpPeers& peers, int tp, int rank, int Tq, int T, int H, uint32_t* state,
                cudaStream_t st) {
  CHECK(H % 8 == 0 && tp <= kSpMaxTp, "sp_ag_push: shape");
  launch_pdl(sp_ag_push_kernel, dim3(kBlocks), dim3(kThreads), 0, st, peers, tp, rank, Tq, T, H,
             state);
}

}  // namespace k
}  // namespace glm
