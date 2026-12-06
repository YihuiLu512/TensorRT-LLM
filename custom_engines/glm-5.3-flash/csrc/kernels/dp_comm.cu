// MoE token exchange for attention data parallelism (see dp_comm.h).
#include <algorithm>

#include "dp_comm.h"
#include "nvfp4.h"
#include "nvfp4_q.cuh"
#include "pdl.cuh"
#include "reduce.cuh"

namespace glm {
namespace k {

namespace {
constexpr uint32_t kSentinelWord = 0x80808080u;  // never a valid packed word (see dp_row_word)
constexpr uint32_t kSentinelBf2 = 0x80008000u;   // two bf16 -0.0
constexpr int kThreads = 256;
constexpr int kMaxBlocks = 128;  // all blocks co-resident (they wait on each other's pushes)

struct RowLayout {
  int qb, sw, K1;  // activation bytes, scale words per row
  int swz_k;       // > 0: NVFP4 scales in the CUTLASS layout of [rows, swz_k]
  int w_s, w_ids, w_w, w_end, words;  // word offsets of the segments, total words (x4 = 16 B)
};

__host__ __device__ inline RowLayout row_layout(const DpRowFmt& f, int K1) {
  RowLayout L;
  L.qb = f.qb;
  L.sw = f.sw;
  L.K1 = K1;
  L.swz_k = f.sf_swz_k;
  L.w_s = f.qb / 4;
  L.w_ids = L.w_s + f.sw;
  L.w_w = L.w_ids + K1;
  L.w_end = L.w_w + K1;
  L.words = (L.w_end + 3) / 4 * 4;
  return L;
}

// Word k of token row j's packed MoE input. Packed words never equal kSentinelWord: fp8 words of
// four -0.0 are sent as +0.0, scales and weights are >= 0 (sign bit clear), ids >= -1.
__device__ __forceinline__ uint32_t dp_row_word(const RowLayout& L, const uint8_t* xq,
                                                const uint32_t* xs, const int* ids,
                                                const float* w, int j, int k) {
  uint32_t v;
  if (k < L.w_s)
    v = reinterpret_cast<const uint32_t*>(xq + (size_t)j * L.qb)[k];
  else if (k < L.w_ids)
    v = L.swz_k ? *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(xs) +
                                                      nvfp4_sf_off(j, 4 * (k - L.w_s), L.swz_k))
                : xs[(size_t)j * L.sw + (k - L.w_s)];
  else if (k < L.w_w)
    v = (uint32_t)ids[(size_t)j * L.K1 + (k - L.w_ids)];
  else if (k < L.w_end)
    v = __float_as_uint(w[(size_t)j * L.K1 + (k - L.w_w)]);
  else
    v = 0u;
  return v == kSentinelWord ? 0u : v;
}

__device__ __forceinline__ void dp_put_word(const RowLayout& L, uint8_t* xq, uint32_t* xs,
                                            int* ids, float* w, size_t i, int k, uint32_t v) {
  if (k < L.w_s)
    reinterpret_cast<uint32_t*>(xq + i * L.qb)[k] = v;
  else if (k < L.w_ids) {
    if (L.swz_k)
      *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(xs) +
                                   nvfp4_sf_off((int)i, 4 * (k - L.w_s), L.swz_k)) = v;
    else
      xs[i * L.sw + (k - L.w_s)] = v;
  }
  else if (k < L.w_w)
    ids[i * L.K1 + (k - L.w_ids)] = (int)v;
  else if (k < L.w_end)
    w[i * L.K1 + (k - L.w_w)] = __uint_as_float(v);
}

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
__device__ __forceinline__ bool has_bf16_sentinel(uint32_t w) {
  return (w & 0xffffu) == 0x8000u || (w >> 16) == 0x8000u;
}

// The last block to finish records the call (epoch, rows or 16-byte chunks to clear) for the
// next one.
__device__ __forceinline__ void finish_call(uint32_t* state, uint32_t epoch, int rows) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(&state[2], 1u) == gridDim.x - 1) {
      state[0] = epoch;
      state[1] = (uint32_t)rows;
      state[2] = 0;
      __threadfence();
    }
  }
}

// One 16-byte item per thread and phase (GLM_DP_ITEMS overrides): the exchange kernels are
// latency-bound (pushes, polls and clears of small rows), more threads in flight finish sooner
// (AgentX 32-session decode step: 4 items 15.77 ms, 2 items 15.61, 1 item 15.46).
int blocks_for(size_t work) {
  static const int items = [] {
    const char* e = getenv("GLM_DP_ITEMS");
    return e && atoi(e) > 0 ? atoi(e) : 1;
  }();
  return (int)std::max<size_t>(1, std::min<size_t>(kMaxBlocks, cdiv(work, (size_t)kThreads * items)));
}

// v2 loads of predecessor outputs and of the call state: through L2 (ld.global.cg); diagnostic
// build -DGLM_DP_PLAIN_LD: plain loads (never the non-coherent path: the pointers are not restrict)
template <class T>
__device__ __forceinline__ T dp_ld(const T* p) {
#ifdef GLM_DP_PLAIN_LD
  return *p;
#else
  return __ldcg(p);
#endif
}

// v2 kernels keep the call state in per-block slots {epoch, rows}: block b of a G-block call reads
// slot b and writes slots b, b + G, b + 2G, ...: every slot then holds this call's state for the
// next call whatever its grid, and no block reads a slot another block of the same call writes
// (v1: a fence and an atomic per block at the end, the last block records the call).
__device__ __forceinline__ uint2 slot_load(const uint32_t* state) {
  return dp_ld(reinterpret_cast<const uint2*>(state) + blockIdx.x);
}
__device__ __forceinline__ void slot_store(uint32_t* state, uint32_t epoch, int rows) {
  __syncthreads();  // every thread of the block has read slot blockIdx.x
  for (int s = blockIdx.x + threadIdx.x * gridDim.x; s < kDpSlots; s += blockDim.x * gridDim.x)
    reinterpret_cast<uint2*>(state)[s] = make_uint2(epoch, (uint32_t)rows);
}

constexpr int kThreads2 = 512;  // v2 combine: one 16-byte item per thread for 4 x 32 rows

// Co-resident blocks of a v2 kernel: one per SM (they wait on each other's pushes; other
// streams' kernels may hold part of an SM).
int v2_max_blocks() {
  static const int n = [] {
    int dev = 0, sms = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return std::min(sms, kDpSlots);
  }();
  return n;
}
}  // namespace

size_t dp_row_bytes(const DpRowFmt& f, int K1) { return (size_t)row_layout(f, K1).words * 4; }
size_t dp_row_bytes(int hidden, int K1) { return dp_row_bytes(dp_fmt_fp8(hidden), K1); }

size_t dp_gather_buf_bytes(size_t row_bytes_max) {
  return (size_t)3 * kDpMax * kDpLamportTokens * row_bytes_max;
}

size_t dp_rs_buf_elems(int hidden) { return (size_t)3 * kDpMax * kDpLamportTokens * hidden; }

__global__ void fill_u32_kernel(uint32_t* p, size_t n, uint32_t v) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x)
    p[i] = v;
}

void dp_lamport_init(uint8_t* gather, bf16* rs, int hidden, size_t row_bytes_max,
                     cudaStream_t st) {
  fill_u32_kernel<<<256, 256, 0, st>>>(reinterpret_cast<uint32_t*>(gather),
                                       dp_gather_buf_bytes(row_bytes_max) / 4, kSentinelWord);
  fill_u32_kernel<<<256, 256, 0, st>>>(reinterpret_cast<uint32_t*>(rs),
                                       dp_rs_buf_elems(hidden) / 2, kSentinelBf2);
  CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------ v2 (GLM_DP_V2=0: v1)
// The same exchanges with less latency after the predecessor: per-block call state (no fence or
// atomic at the end), the previous call's buffer cleared before this call polls, predecessor
// outputs read through L2 (__ldcg); the combine loads a gathered row's pair positions and weights
// in one batch and all its expert outputs at once (v1: a dependent chain per expert) and polls
// every source's contribution at once.
__device__ __forceinline__ void load16_bf16_cg(const bf16* p, float* v) {
  const uint4 a = dp_ld(reinterpret_cast<const uint4*>(p));
  const uint4 b = dp_ld(reinterpret_cast<const uint4*>(p + 8));
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&a);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
  h = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    v[8 + 2 * i] = f.x;
    v[8 + 2 * i + 1] = f.y;
  }
}

// QX: NVFP4 rows quantized here from the BF16 rows x (ldx, sfs = 1 / gs; nvfp4_quant's
// arithmetic); otherwise the rows are packed from xq / xs / ids / w
template <bool QX>
__global__ void __launch_bounds__(kThreads) dp_gather_lamport2_kernel(
    uint8_t* __restrict__ xq_g, uint32_t* __restrict__ xs_g, int* __restrict__ ids_g,
    float* __restrict__ w_g, const uint8_t* xq, const uint32_t* xs, const int* ids,
    const float* w, const bf16* x, int ldx, float sfs, const RowLayout L, const DpCounts c,
    const DpPeers peers, uint32_t* state, int rank) {
  pdl_entry();
  const uint2 st = slot_load(state);
  const uint32_t epoch = st.x + 1;
  const size_t prev_chunks = st.y;  // the previous call's rows as 16-byte chunks
  const int cur = epoch % 3, old = (epoch + 2) % 3;
  const size_t rb = (size_t)L.words * 4;
  const size_t buf = (size_t)kDpMax * kDpLamportTokens * peers.row_bytes_max;
  const int C = L.words / 4;
  const int T = c.n[rank], off = c.offset(rank), total = c.total();
  const size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const size_t nth = (size_t)gridDim.x * blockDim.x;
  // 1) push this rank's rows into every rank's buffer `cur`
  if (QX) {
    // 8 threads per 16-block group of a row (its 8 activation chunks; the group's scale chunk from
    // their scales by shuffles, pushed by the first) and 8 for the ids / weights chunks: a row is
    // 8 x (H / 256 + 1) items, the 8-thread segments aligned in the warps
    const int G16 = L.qb / 128, S = 8 * (G16 + 1), q_tail = L.w_ids / 4, n_tail = C - q_tail;
    const int lane = threadIdx.x & 31, l8 = lane & 7;
    for (size_t base = tid - lane; base < (size_t)T * S; base += nth) {  // (warp-uniform)
      const size_t idx = base + lane;
      const bool valid = idx < (size_t)T * S;
      const int j = valid ? (int)(idx / S) : 0, seg = valid ? (int)(idx % S) / 8 : G16;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      uint32_t pair = 0;  // this thread's two scale bytes
      int q = -1;
      if (seg < G16) {
        q = 8 * seg + l8;
        float f[16];
        uint2 o0, o1;
        load16_bf16_cg(x + (size_t)j * ldx + 32 * q, f);
        pair = nvq::quant16(f, sfs, o0);
        load16_bf16_cg(x + (size_t)j * ldx + 32 * q + 16, f);
        pair |= (uint32_t)nvq::quant16(f, sfs, o1) << 8;
        v = make_uint4(o0.x == kSentinelWord ? 0u : o0.x, o0.y == kSentinelWord ? 0u : o0.y,
                       o1.x == kSentinelWord ? 0u : o1.x, o1.y == kSentinelWord ? 0u : o1.y);
      } else if (valid && l8 < n_tail) {
        q = q_tail + l8;
        v.x = dp_row_word(L, xq, xs, ids, w, j, 4 * q);
        v.y = dp_row_word(L, xq, xs, ids, w, j, 4 * q + 1);
        v.z = dp_row_word(L, xq, xs, ids, w, j, 4 * q + 2);
        v.w = dp_row_word(L, xq, xs, ids, w, j, 4 * q + 3);
      }
      // scale word t of the group = the pairs of threads 2t, 2t + 1 (blocks 4t .. 4t + 3)
      const uint32_t word = pair | __shfl_xor_sync(0xffffffffu, pair, 1) << 16;
      const uint32_t w1 = __shfl_down_sync(0xffffffffu, word, 2);
      const uint32_t w2 = __shfl_down_sync(0xffffffffu, word, 4);
      const uint32_t w3 = __shfl_down_sync(0xffffffffu, word, 6);
      const size_t row = (size_t)cur * buf + (size_t)(off + j) * rb;
      if (q >= 0)
        for (int r = 0; r < c.dp; ++r)
          *reinterpret_cast<uint4*>(peers.gather[r] + row + 16 * q) = v;
      if (seg < G16 && l8 == 0) {
        const uint4 sv =
            make_uint4(word == kSentinelWord ? 0u : word, w1 == kSentinelWord ? 0u : w1,
                       w2 == kSentinelWord ? 0u : w2, w3 == kSentinelWord ? 0u : w3);
        const int qs = L.w_s / 4 + seg;
        for (int r = 0; r < c.dp; ++r)
          *reinterpret_cast<uint4*>(peers.gather[r] + row + 16 * qs) = sv;
      }
    }
  } else {
    for (size_t idx = tid; idx < (size_t)T * C; idx += nth) {
      const int j = (int)(idx / C), q = (int)(idx % C);
      uint4 v;
      if (4 * q + 3 < L.w_s) {
        v = dp_ld(reinterpret_cast<const uint4*>(xq + (size_t)j * L.qb) + q);
        v.x = v.x == kSentinelWord ? 0u : v.x;
        v.y = v.y == kSentinelWord ? 0u : v.y;
        v.z = v.z == kSentinelWord ? 0u : v.z;
        v.w = v.w == kSentinelWord ? 0u : v.w;
      } else {
        v.x = dp_row_word(L, xq, xs, ids, w, j, 4 * q);
        v.y = dp_row_word(L, xq, xs, ids, w, j, 4 * q + 1);
        v.z = dp_row_word(L, xq, xs, ids, w, j, 4 * q + 2);
        v.w = dp_row_word(L, xq, xs, ids, w, j, 4 * q + 3);
      }
      const size_t row = (size_t)cur * buf + (size_t)(off + j) * rb;
      for (int r = 0; r < c.dp; ++r) *reinterpret_cast<uint4*>(peers.gather[r] + row + 16 * q) = v;
    }
  }
  // 2) reset the previous call's rows of buffer `old` (while the peers' pushes are in flight)
  const uint4 sent = make_uint4(kSentinelWord, kSentinelWord, kSentinelWord, kSentinelWord);
  uint4* clr = reinterpret_cast<uint4*>(peers.gather[rank] + old * buf);
  for (size_t idx = tid; idx < prev_chunks; idx += nth) clr[idx] = sent;
  // 3) poll every row of buffer `cur` and unpack it
  const uint8_t* mine = peers.gather[rank] + cur * buf;
  for (size_t idx = tid; idx < (size_t)total * C; idx += nth) {
    const size_t i = idx / C;
    const int q = (int)(idx % C);
    uint4 u;
    do {
      u = ld_volatile16(mine + i * rb + 16 * q);
    } while (u.x == kSentinelWord || u.y == kSentinelWord || u.z == kSentinelWord ||
             u.w == kSentinelWord);
    if (4 * q + 3 < L.w_s) {
      reinterpret_cast<uint4*>(xq_g + i * L.qb)[q] = u;
    } else {
      dp_put_word(L, xq_g, xs_g, ids_g, w_g, i, 4 * q, u.x);
      dp_put_word(L, xq_g, xs_g, ids_g, w_g, i, 4 * q + 1, u.y);
      dp_put_word(L, xq_g, xs_g, ids_g, w_g, i, 4 * q + 2, u.z);
      dp_put_word(L, xq_g, xs_g, ids_g, w_g, i, 4 * q + 3, u.w);
    }
  }
  slot_store(state, epoch, total * C);
}

__device__ __forceinline__ bool has_bf16_sentinel4(const uint4& u) {
  return has_bf16_sentinel(u.x) || has_bf16_sentinel(u.y) || has_bf16_sentinel(u.z) ||
         has_bf16_sentinel(u.w);
}

// pre: the predecessor (the MoE kernel) lets this kernel launch only after its own grid dependency
// wait, so everything the kernels before it wrote is complete when this one starts: the call state and
// the first item's pair positions / weights are loaded before this kernel's wait (one round trip
// fewer after the MoE ends, two with the expert-output loads that depend on them)
template <int KMAX>
__global__ void __launch_bounds__(kThreads2) dp_combine_rs_lamport2_kernel(
    bf16* __restrict__ out, const bf16* y, const float* w_g, const int* pair_pos, const bf16* add,
    int K1, int H, const DpCounts c, const DpPeers peers, uint32_t* state, int rank, int pre) {
  pdl_trigger();
  const int V = H / 8;
  const int total = c.total(), T = c.n[rank];
  const size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const size_t nth = (size_t)gridDim.x * blockDim.x;
  uint2 st = make_uint2(0u, 0u);
  int pp0[KMAX];
  float ws0[KMAX];
  if (pre) {
    st = slot_load(state);
    if (tid < (size_t)total * V) {
      const int i = (int)(tid / V);
#pragma unroll
      for (int s = 0; s < KMAX; ++s) {
        pp0[s] = s < K1 ? dp_ld(pair_pos + (size_t)i * K1 + s) : -1;
        ws0[s] = s < K1 ? dp_ld(w_g + (size_t)i * K1 + s) : 0.f;
      }
    }
  }
  pdl_wait();
  if (!pre) st = slot_load(state);
  const uint32_t epoch = st.x + 1;
  const int prev_rows = (int)st.y;
  const int cur = epoch % 3, old = (epoch + 2) % 3;
  const size_t buf = (size_t)kDpMax * kDpLamportTokens * H;
  // 1) combine this rank's expert outputs of every gathered row; push to the token's owner
  for (size_t idx = tid; idx < (size_t)total * V; idx += nth) {
    const int i = (int)(idx / V), d = (int)(idx % V) * 8;
    int pp[KMAX];
    float ws[KMAX];
    if (pre && idx == tid) {
#pragma unroll
      for (int s = 0; s < KMAX; ++s) {
        pp[s] = pp0[s];
        ws[s] = ws0[s];
      }
    } else {
#pragma unroll
      for (int s = 0; s < KMAX; ++s) {
        pp[s] = s < K1 ? dp_ld(pair_pos + (size_t)i * K1 + s) : -1;
        ws[s] = s < K1 ? dp_ld(w_g + (size_t)i * K1 + s) : 0.f;
      }
    }
    uint4 u[KMAX];
#pragma unroll
    for (int s = 0; s < KMAX; ++s)
      u[s] = pp[s] >= 0 ? dp_ld(reinterpret_cast<const uint4*>(y + (size_t)pp[s] * H + d))
                        : make_uint4(0u, 0u, 0u, 0u);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < KMAX; ++s) {
      if (pp[s] < 0) continue;
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u[s]);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(h[e]);
        acc[2 * e] += ws[s] * f.x;
        acc[2 * e + 1] += ws[s] * f.y;
      }
    }
    int q = 0, j = i;
    while (j >= c.n[q]) j -= c.n[q++];
    uint4 v;
    __nv_bfloat162* hv = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
    for (int e = 0; e < 4; ++e) hv[e] = __floats2bfloat162_rn(acc[2 * e], acc[2 * e + 1]);
    v.x = clear_neg_zero(v.x);
    v.y = clear_neg_zero(v.y);
    v.z = clear_neg_zero(v.z);
    v.w = clear_neg_zero(v.w);
    *reinterpret_cast<uint4*>(peers.rs[q] + cur * buf +
                              ((size_t)rank * kDpLamportTokens + j) * H + d) = v;
  }
  // 2) reset the previous call's rows (every source) of buffer `old`
  const uint4 sent = make_uint4(kSentinelBf2, kSentinelBf2, kSentinelBf2, kSentinelBf2);
  bf16* clr = peers.rs[rank] + old * buf;
  for (size_t idx = tid; idx < (size_t)c.dp * prev_rows * V; idx += nth) {
    const size_t r = idx / ((size_t)prev_rows * V), rem = idx % ((size_t)prev_rows * V);
    const size_t j = rem / V, d = (rem % V) * 8;
    *reinterpret_cast<uint4*>(clr + (r * kDpLamportTokens + j) * H + d) = sent;
  }
  // 3) sum the contributions of every rank (rank order) to this rank's tokens
  const bf16* mine = peers.rs[rank] + cur * buf;
  for (size_t idx = tid; idx < (size_t)T * V; idx += nth) {
    const int j = (int)(idx / V), d = (int)(idx % V) * 8;
    // (the row of `add` loaded first: its round trip under the polls)
    const uint4 au = add ? dp_ld(reinterpret_cast<const uint4*>(add + (size_t)j * H + d))
                         : make_uint4(0u, 0u, 0u, 0u);
    uint4 u[kDpMax];
#pragma unroll
    for (int r = 0; r < kDpMax; ++r)
      if (r < c.dp) u[r] = ld_volatile16(mine + ((size_t)r * kDpLamportTokens + j) * H + d);
#pragma unroll
    for (int r = 0; r < kDpMax; ++r)
      if (r < c.dp)
        while (has_bf16_sentinel4(u[r]))
          u[r] = ld_volatile16(mine + ((size_t)r * kDpLamportTokens + j) * H + d);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int r = 0; r < kDpMax; ++r) {
      if (r >= c.dp) break;
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u[r]);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(h[e]);
        acc[2 * e] += f.x;
        acc[2 * e + 1] += f.y;
      }
    }
    if (add) {  // + the row of `add`, rounded as a separate bf16 add of the rounded sum would be
      const __nv_bfloat162* ah = reinterpret_cast<const __nv_bfloat162*>(&au);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(ah[e]);
        acc[2 * e] = __bfloat162float(__float2bfloat16_rn(acc[2 * e])) + f.x;
        acc[2 * e + 1] = __bfloat162float(__float2bfloat16_rn(acc[2 * e + 1])) + f.y;
      }
    }
    store8(out + (size_t)j * H + d, acc);
  }
  slot_store(state, epoch, T);
}

// ------------------------------------------------------------------ all-gather (Lamport)
__global__ void __launch_bounds__(kThreads) dp_gather_lamport_kernel(
    uint8_t* __restrict__ xq_g, uint32_t* __restrict__ xs_g, int* __restrict__ ids_g,
    float* __restrict__ w_g, const uint8_t* __restrict__ xq, const uint32_t* __restrict__ xs,
    const int* __restrict__ ids, const float* __restrict__ w, const RowLayout L,
    const DpCounts c, const DpPeers peers, uint32_t* state, int rank) {
  pdl_entry();
  const uint32_t epoch = state[0] + 1;
  // the previous call's rows as 16-byte chunks (its rows may have had another format)
  const size_t prev_chunks = state[1];
  const int cur = epoch % 3, old = (epoch + 2) % 3;
  const size_t rb = (size_t)L.words * 4;  // row bytes
  // (buffers of the largest row format: calls of different formats share them)
  const size_t buf = (size_t)kDpMax * kDpLamportTokens * peers.row_bytes_max;
  const int C = L.words / 4;  // 16-byte chunks per row
  const int T = c.n[rank], off = c.offset(rank), total = c.total();
  const size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const size_t nth = (size_t)gridDim.x * blockDim.x;
  // 1) push this rank's rows into every rank's buffer `cur` (rows off .. off + T - 1)
  for (size_t idx = tid; idx < (size_t)T * C; idx += nth) {
    const int j = (int)(idx / C), q = (int)(idx % C);
    uint4 v;
    if (4 * q + 3 < L.w_s) {  // activation bytes: one 16-byte load
      v = reinterpret_cast<const uint4*>(xq + (size_t)j * L.qb)[q];
      v.x = v.x == kSentinelWord ? 0u : v.x;
      v.y = v.y == kSentinelWord ? 0u : v.y;
      v.z = v.z == kSentinelWord ? 0u : v.z;
      v.w = v.w == kSentinelWord ? 0u : v.w;
    } else {
      v.x = dp_row_word(L, xq, xs, ids, w, j, 4 * q);
      v.y = dp_row_word(L, xq, xs, ids, w, j, 4 * q + 1);
      v.z = dp_row_word(L, xq, xs, ids, w, j, 4 * q + 2);
      v.w = dp_row_word(L, xq, xs, ids, w, j, 4 * q + 3);
    }
    for (int r = 0; r < c.dp; ++r)
      *reinterpret_cast<uint4*>(peers.gather[r] + cur * buf + (size_t)(off + j) * rb + 16 * q) = v;
  }
  // 2) poll every row of buffer `cur` and unpack it
  const uint8_t* mine = peers.gather[rank] + cur * buf;
  for (size_t idx = tid; idx < (size_t)total * C; idx += nth) {
    const size_t i = idx / C;
    const int q = (int)(idx % C);
    uint4 u;
    do {
      u = ld_volatile16(mine + i * rb + 16 * q);
    } while (u.x == kSentinelWord || u.y == kSentinelWord || u.z == kSentinelWord ||
             u.w == kSentinelWord);
    if (4 * q + 3 < L.w_s) {
      reinterpret_cast<uint4*>(xq_g + i * L.qb)[q] = u;
    } else {
      dp_put_word(L, xq_g, xs_g, ids_g, w_g, i, 4 * q, u.x);
      dp_put_word(L, xq_g, xs_g, ids_g, w_g, i, 4 * q + 1, u.y);
      dp_put_word(L, xq_g, xs_g, ids_g, w_g, i, 4 * q + 2, u.z);
      dp_put_word(L, xq_g, xs_g, ids_g, w_g, i, 4 * q + 3, u.w);
    }
  }
  // 3) reset the previous call's rows of buffer `old`; record this call
  const uint4 sent = make_uint4(kSentinelWord, kSentinelWord, kSentinelWord, kSentinelWord);
  uint4* clr = reinterpret_cast<uint4*>(peers.gather[rank] + old * buf);
  for (size_t idx = tid; idx < prev_chunks; idx += nth) clr[idx] = sent;
  finish_call(state, epoch, total * C);
}

bool dp_v2() {
  static const bool on = [] {
    const char* e = getenv("GLM_DP_V2");
    return !(e && e[0] == '0');
  }();
  return on;
}

void dp_gather_lamport_v(int v, void* xq_g, void* xs_g, int* ids_g, float* w_g, const void* xq,
                         const void* xs, const int* ids, const float* w, const DpRowFmt& f,
                         int K1, const DpCounts& c, const DpPeers& peers, uint32_t* state,
                         int rank, cudaStream_t st) {
  CHECK(c.max() <= kDpLamportTokens && c.dp <= kDpMax, "dp_gather_lamport: too many tokens");
  const RowLayout L = row_layout(f, K1);
  CHECK((size_t)L.words * 4 <= peers.row_bytes_max && f.qb % 16 == 0,
        "dp_gather_lamport: row format larger than the exchange buffers");
  const size_t work = (size_t)std::max(c.total(), 1) * (L.words / 4);
  if (v == 2) {
    const int blocks = (int)std::min<size_t>(v2_max_blocks(), cdiv(work, (size_t)kThreads));
    launch_pdl(dp_gather_lamport2_kernel<false>, dim3(blocks), dim3(kThreads), 0, st,
               static_cast<uint8_t*>(xq_g), static_cast<uint32_t*>(xs_g), ids_g, w_g,
               static_cast<const uint8_t*>(xq), static_cast<const uint32_t*>(xs), ids, w,
               (const bf16*)nullptr, 0, 0.f, L, c, peers, state, rank);
    return;
  }
  launch_pdl(dp_gather_lamport_kernel, dim3(blocks_for(work)), dim3(kThreads), 0, st,
             static_cast<uint8_t*>(xq_g), static_cast<uint32_t*>(xs_g), ids_g, w_g,
             static_cast<const uint8_t*>(xq), static_cast<const uint32_t*>(xs), ids, w, L, c,
             peers, state, rank);
}

void dp_gather_lamport(void* xq_g, void* xs_g, int* ids_g, float* w_g, const void* xq,
                       const void* xs, const int* ids, const float* w, const DpRowFmt& f,
                       int K1, const DpCounts& c, const DpPeers& peers, uint32_t* state,
                       int rank, cudaStream_t st) {
  dp_gather_lamport_v(dp_v2() ? 2 : 1, xq_g, xs_g, ids_g, w_g, xq, xs, ids, w, f, K1, c, peers,
                      state, rank, st);
}

// Off by default: DEP4 harness, quantizing gather vs nvfp4_quant + gather (v2 kernels): 18
// sessions (20 tokens per rank) -0.7%, 32 sessions (32 per rank) +2.5% (cause open)
bool dp_gather_quantizes() {
  static const bool on = [] {
    const char* e = getenv("GLM_DP_QX");
    return dp_v2() && e && e[0] == '1';
  }();
  return on;
}

void dp_gather_lamport_nvfp4(void* xq_g, void* xs_g, int* ids_g, float* w_g, const bf16* x,
                             int ldx, float gs, const int* ids, const float* w, int H, int K1,
                             const DpCounts& c, const DpPeers& peers, uint32_t* state, int rank,
                             cudaStream_t st) {
  CHECK(c.max() <= kDpLamportTokens && c.dp <= kDpMax, "dp_gather_lamport: too many tokens");
  const DpRowFmt f = dp_fmt_nvfp4(H);
  const RowLayout L = row_layout(f, K1);
  CHECK((size_t)L.words * 4 <= peers.row_bytes_max && H % 256 == 0 && L.w_ids % 4 == 0 &&
            L.words / 4 - L.w_ids / 4 <= 8,
        "dp_gather_lamport_nvfp4: row format");
  const size_t work = (size_t)std::max(c.total(), 1) * (L.words / 4);
  const int blocks = (int)std::min<size_t>(v2_max_blocks(), cdiv(work, (size_t)kThreads));
  launch_pdl(dp_gather_lamport2_kernel<true>, dim3(blocks), dim3(kThreads), 0, st,
             static_cast<uint8_t*>(xq_g), static_cast<uint32_t*>(xs_g), ids_g, w_g,
             (const uint8_t*)nullptr, (const uint32_t*)nullptr, ids, w, x, ldx, 1.f / gs, L, c,
             peers, state, rank);
}

void dp_gather_lamport(fp8* xq_g, float* xs_g, int* ids_g, float* w_g, const fp8* xq,
                       const float* xs, const int* ids, const float* w, int H, int K1,
                       const DpCounts& c, const DpPeers& peers, uint32_t* state, int rank,
                       cudaStream_t st) {
  dp_gather_lamport((void*)xq_g, (void*)xs_g, ids_g, w_g, (const void*)xq, (const void*)xs, ids,
                    w, dp_fmt_fp8(H), K1, c, peers, state, rank, st);
}

// ------------------------------------------------------------------ combine + reduce-scatter
__global__ void __launch_bounds__(kThreads) dp_combine_rs_lamport_kernel(
    bf16* __restrict__ out, const bf16* __restrict__ y, const float* __restrict__ w_g,
    const int* __restrict__ pair_pos, int K1, int H, const DpCounts c, const DpPeers peers,
    uint32_t* state, int rank) {
  pdl_entry();
  const uint32_t epoch = state[0] + 1;
  const int prev_rows = (int)state[1];
  const int cur = epoch % 3, old = (epoch + 2) % 3;
  const size_t buf = (size_t)kDpMax * kDpLamportTokens * H;
  const int V = H / 8;  // 8-element vectors per row
  const int total = c.total(), T = c.n[rank];
  const size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const size_t nth = (size_t)gridDim.x * blockDim.x;
  // 1) combine this rank's expert outputs of every gathered row; push to the token's owner
  for (size_t idx = tid; idx < (size_t)total * V; idx += nth) {
    const int i = (int)(idx / V), d = (int)(idx % V) * 8;
    int q = 0, j = i;
    while (j >= c.n[q]) j -= c.n[q++];
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int s = 0; s < K1; ++s) {
      const int pp = pair_pos[(size_t)i * K1 + s];
      if (pp < 0) continue;
      const float ws = w_g[(size_t)i * K1 + s];
      float f[8];
      load8(y + (size_t)pp * H + d, f);
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[e] += ws * f[e];
    }
    uint4 v;
    __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
    for (int e = 0; e < 4; ++e) h[e] = __floats2bfloat162_rn(acc[2 * e], acc[2 * e + 1]);
    v.x = clear_neg_zero(v.x);
    v.y = clear_neg_zero(v.y);
    v.z = clear_neg_zero(v.z);
    v.w = clear_neg_zero(v.w);
    *reinterpret_cast<uint4*>(peers.rs[q] + cur * buf +
                              ((size_t)rank * kDpLamportTokens + j) * H + d) = v;
  }
  // 2) sum the contributions of every rank (rank order) to this rank's tokens
  const bf16* mine = peers.rs[rank] + cur * buf;
  for (size_t idx = tid; idx < (size_t)T * V; idx += nth) {
    const int j = (int)(idx / V), d = (int)(idx % V) * 8;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int r = 0; r < c.dp; ++r) {
      uint4 u;
      do {
        u = ld_volatile16(mine + ((size_t)r * kDpLamportTokens + j) * H + d);
      } while (has_bf16_sentinel(u.x) || has_bf16_sentinel(u.y) || has_bf16_sentinel(u.z) ||
               has_bf16_sentinel(u.w));
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(h[e]);
        acc[2 * e] += f.x;
        acc[2 * e + 1] += f.y;
      }
    }
    store8(out + (size_t)j * H + d, acc);
  }
  // 3) reset the previous call's rows (every source) of buffer `old`; record this call
  const uint4 sent = make_uint4(kSentinelBf2, kSentinelBf2, kSentinelBf2, kSentinelBf2);
  bf16* clr = peers.rs[rank] + old * buf;
  for (size_t idx = tid; idx < (size_t)c.dp * prev_rows * V; idx += nth) {
    const size_t r = idx / ((size_t)prev_rows * V), rem = idx % ((size_t)prev_rows * V);
    const size_t j = rem / V, d = (rem % V) * 8;
    *reinterpret_cast<uint4*>(clr + (r * kDpLamportTokens + j) * H + d) = sent;
  }
  finish_call(state, epoch, T);
}

void dp_combine_rs_lamport_v(int v, bf16* out, const bf16* y, const float* w_g,
                             const int* pair_pos, int K1, int H, const DpCounts& c,
                             const DpPeers& peers, uint32_t* state, int rank, cudaStream_t st,
                             const bf16* add, bool pre) {
  CHECK(c.max() <= kDpLamportTokens && c.dp <= kDpMax && H % 8 == 0,
        "dp_combine_rs_lamport: too many tokens");
  const size_t work = (size_t)std::max(c.total(), 1) * (H / 8);
  if (v == 2 && K1 <= 16) {
    const int blocks = (int)std::min<size_t>(v2_max_blocks(), cdiv(work, (size_t)kThreads2));
    if (K1 <= 9)
      launch_pdl(dp_combine_rs_lamport2_kernel<9>, dim3(blocks), dim3(kThreads2), 0, st, out, y,
                 w_g, pair_pos, add, K1, H, c, peers, state, rank, pre ? 1 : 0);
    else
      launch_pdl(dp_combine_rs_lamport2_kernel<16>, dim3(blocks), dim3(kThreads2), 0, st, out, y,
                 w_g, pair_pos, add, K1, H, c, peers, state, rank, pre ? 1 : 0);
    return;
  }
  CHECK(v == 1, "dp_combine_rs_lamport: v2 takes K1 <= 16");
  launch_pdl(dp_combine_rs_lamport_kernel, dim3(blocks_for(work)), dim3(kThreads), 0, st, out, y,
             w_g, pair_pos, K1, H, c, peers, state, rank);
  if (add) add_rows_bf16(out, add, c.n[rank], H, st);
}

void dp_combine_rs_lamport(bf16* out, const bf16* y, const float* w_g, const int* pair_pos,
                           int K1, int H, const DpCounts& c, const DpPeers& peers,
                           uint32_t* state, int rank, cudaStream_t st, const bf16* add, bool pre) {
  dp_combine_rs_lamport_v(dp_v2() ? 2 : 1, out, y, w_g, pair_pos, K1, H, c, peers, state, rank,
                          st, add, pre);
}

// ------------------------------------------------------------------ NCCL path helpers
__global__ void dp_pack_kernel(uint8_t* __restrict__ buf, const uint8_t* __restrict__ xq,
                               const uint32_t* __restrict__ xs, const int* __restrict__ ids,
                               const float* __restrict__ w, int T, const RowLayout L) {
  pdl_entry();
  const size_t n = (size_t)T * L.words;
  for (size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x; idx < n;
       idx += (size_t)gridDim.x * blockDim.x) {
    const int j = (int)(idx / L.words), k = (int)(idx % L.words);
    reinterpret_cast<uint32_t*>(buf)[idx] = dp_row_word(L, xq, xs, ids, w, j, k);
  }
}

__global__ void dp_unpack_kernel(uint8_t* __restrict__ xq_g, uint32_t* __restrict__ xs_g,
                                 int* __restrict__ ids_g, float* __restrict__ w_g,
                                 const uint8_t* __restrict__ buf, int T_cap, const RowLayout L,
                                 const DpCounts c) {
  pdl_entry();
  const size_t n = (size_t)c.dp * T_cap * L.words;
  for (size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x; idx < n;
       idx += (size_t)gridDim.x * blockDim.x) {
    const size_t i = idx / L.words;
    const int k = (int)(idx % L.words);
    const int q = (int)(i / T_cap), j = (int)(i % T_cap);
    if (j < c.n[q])
      dp_put_word(L, xq_g, xs_g, ids_g, w_g, i, k, reinterpret_cast<const uint32_t*>(buf)[idx]);
    else if (k >= L.w_ids && k < L.w_w)  // padding row: no expert
      ids_g[i * L.K1 + (k - L.w_ids)] = -1;
  }
}

// Compact unpack: rank q's real row j goes to row c.offset(q) + j (padding rows are dropped).
__global__ void dp_unpack_compact_kernel(uint8_t* __restrict__ xq_g, uint32_t* __restrict__ xs_g,
                                         int* __restrict__ ids_g, float* __restrict__ w_g,
                                         const uint8_t* __restrict__ buf, int T_cap,
                                         const RowLayout L, const DpCounts c) {
  pdl_entry();
  const size_t n = (size_t)c.dp * T_cap * L.words;
  for (size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x; idx < n;
       idx += (size_t)gridDim.x * blockDim.x) {
    const size_t i = idx / L.words;
    const int k = (int)(idx % L.words);
    const int q = (int)(i / T_cap), j = (int)(i % T_cap);
    if (j < c.n[q])
      dp_put_word(L, xq_g, xs_g, ids_g, w_g, (size_t)c.offset(q) + j, k,
                  reinterpret_cast<const uint32_t*>(buf)[idx]);
  }
}

// Combine of compact rows [r0, r0 + n) into the rank-padded layout [dp][T_cap] (row of rank q's
// token j: q * T_cap + j) that the NCCL reduce-scatter takes; padding rows are not written.
__global__ void dp_combine_padded_kernel(bf16* __restrict__ out, const bf16* __restrict__ y,
                                         const float* __restrict__ w,
                                         const int* __restrict__ pair_pos, int K1, int H,
                                         const DpCounts c, int T_cap, int r0) {
  pdl_entry();
  const int t = blockIdx.x;
  __shared__ int pos[32];
  __shared__ float ws[32];
  if (threadIdx.x < K1) {
    pos[threadIdx.x] = pair_pos[(size_t)t * K1 + threadIdx.x];
    ws[threadIdx.x] = w[(size_t)t * K1 + threadIdx.x];
  }
  int q = 0, j = r0 + t;
  while (q < c.dp - 1 && j >= c.n[q]) j -= c.n[q++];
  __syncthreads();
  bf16* o = out + ((size_t)q * T_cap + j) * H;
  for (int d8 = threadIdx.x; d8 < H / 8; d8 += blockDim.x) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int s = 0; s < K1; ++s) {
      if (pos[s] < 0) continue;
      float f[8];
      load8(y + (size_t)pos[s] * H + d8 * 8, f);
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[e] += ws[s] * f[e];
    }
    store8(o + d8 * 8, acc);
  }
}

void dp_pack(uint8_t* buf, const void* xq, const void* xs, const int* ids, const float* w,
             int T, const DpRowFmt& f, int K1, cudaStream_t st) {
  if (T == 0) return;
  const RowLayout L = row_layout(f, K1);
  const int blocks = (int)std::min<size_t>(1024, cdiv((size_t)T * L.words, 256));
  launch_pdl(dp_pack_kernel, dim3(blocks), dim3(256), 0, st, buf,
             static_cast<const uint8_t*>(xq), static_cast<const uint32_t*>(xs), ids, w, T, L);
}

void dp_pack(uint8_t* buf, const fp8* xq, const float* xs, const int* ids, const float* w, int T,
             int H, int K1, cudaStream_t st) {
  dp_pack(buf, (const void*)xq, (const void*)xs, ids, w, T, dp_fmt_fp8(H), K1, st);
}

void dp_unpack_compact(void* xq_g, void* xs_g, int* ids_g, float* w_g, const uint8_t* buf,
                       int T_cap, const DpRowFmt& f, int K1, const DpCounts& c, cudaStream_t st) {
  const RowLayout L = row_layout(f, K1);
  const int blocks = (int)std::min<size_t>(2048, cdiv((size_t)c.dp * T_cap * L.words, 256));
  launch_pdl(dp_unpack_compact_kernel, dim3(blocks), dim3(256), 0, st,
             static_cast<uint8_t*>(xq_g), static_cast<uint32_t*>(xs_g), ids_g, w_g, buf, T_cap,
             L, c);
}

void dp_unpack_compact(fp8* xq_g, float* xs_g, int* ids_g, float* w_g, const uint8_t* buf,
                       int T_cap, int H, int K1, const DpCounts& c, cudaStream_t st) {
  dp_unpack_compact((void*)xq_g, (void*)xs_g, ids_g, w_g, buf, T_cap, dp_fmt_fp8(H), K1, c, st);
}

void dp_combine_padded(bf16* out, const bf16* y, const float* w, const int* pair_pos, int n,
                       int K1, int H, const DpCounts& c, int T_cap, int r0, cudaStream_t st) {
  if (n == 0) return;
  CHECK(K1 <= 32 && H % 8 == 0, "dp_combine_padded limits");
  launch_pdl(dp_combine_padded_kernel, dim3(n), dim3(256), 0, st, out, y, w, pair_pos, K1, H, c,
             T_cap, r0);
}

void dp_unpack(void* xq_g, void* xs_g, int* ids_g, float* w_g, const uint8_t* buf, int T_cap,
               const DpRowFmt& f, int K1, const DpCounts& c, cudaStream_t st) {
  const RowLayout L = row_layout(f, K1);
  const int blocks = (int)std::min<size_t>(2048, cdiv((size_t)c.dp * T_cap * L.words, 256));
  launch_pdl(dp_unpack_kernel, dim3(blocks), dim3(256), 0, st, static_cast<uint8_t*>(xq_g),
             static_cast<uint32_t*>(xs_g), ids_g, w_g, buf, T_cap, L, c);
}

void dp_unpack(fp8* xq_g, float* xs_g, int* ids_g, float* w_g, const uint8_t* buf, int T_cap,
               int H, int K1, const DpCounts& c, cudaStream_t st) {
  dp_unpack((void*)xq_g, (void*)xs_g, ids_g, w_g, buf, T_cap, dp_fmt_fp8(H), K1, c, st);
}

}  // namespace k
}  // namespace glm
