// Miscellaneous elementwise, normalization, gather, batched copy, and L2 prefetch kernels (launched by
// crates/q36k/src/misc.rs and misc/norm.rs; see include/q36k/misc.h).
//
// Numerics for Gemma (1 + w) RMSNorm, fused residual-add RMSNorm, SiluAndMul, shared-expert combine, and MTP pre-fc
// norm follow CentML vLLM d48687fdee (Apache-2.0).
//
// Row kernels are templated on a layout Cfg<G, VPT, R>: a group of G threads owns one token row, thread j of the
// group holds the row's 16-byte vectors (8 bf16) j + i*G for i < VPT in registers, and a CTA holds R rows. Every
// row is read once and written once. Each kernel issues all of its global loads (activations and weights) before
// the first store: the compiler cannot move a load above a store to a possibly aliasing pointer, so loads placed
// after stores turn into one dependent memory round trip per vector. Every kernel launches with PDL
// (common/pdl.cuh): weight vectors are loaded before griddepcontrol.wait, everything else after it.
//
// Row reductions are fp32 in a canonical order (row_sum) that depends only on the row's vector count G * VPT, not on
// how the row is split over threads, warps and CTAs. The launcher fixes G * VPT = 256 vectors at hidden <= 2048 and
// picks G and R by token count, so the small-T and large-T paths of an op give bitwise identical results.
#include <cuda_bf16.h>

#include "../common/pdl.cuh"
#include "../common/ptx.cuh"
#include "q36k/misc.h"

namespace {

constexpr int kSiluThreads = 256;
constexpr int kCopyThreads = 256;
constexpr int kCopyUnroll = 4;                                                // uint4 loads in flight per thread
constexpr int64_t kCopyPiece = int64_t(kCopyThreads) * kCopyUnroll * 16 * 4;  // 64 KiB: 4 rounds
constexpr int kPrefetchThreads = 32;
constexpr int64_t kPrefetchChunk = 16 << 10;    // bytes per prefetch instruction

using bf = __nv_bfloat16;
// 8 bf16 (16 bytes). uint4 compiles to LDG.E.128 / STG.E.128; an alignas(16) struct of four __nv_bfloat162 compiled
// to four 32-bit accesses (nvcc 13.4, sm_107a).
using Raw = uint4;

// ---- Vector load/store & row layout helpers -------------------------------------------------------------------------

__device__ __forceinline__ Raw ld8(const bf* p) { return *reinterpret_cast<const Raw*>(p); }
__device__ __forceinline__ void st8(bf* p, Raw v) { *reinterpret_cast<Raw*>(p) = v; }

__device__ __forceinline__ void unpack(Raw v, float (&f)[8]) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}

__device__ __forceinline__ Raw pack(const float (&f)[8]) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
    w[i] = *reinterpret_cast<const uint32_t*>(&h);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ void load8(const bf* p, float (&f)[8]) { unpack(ld8(p), f); }
__device__ __forceinline__ void store8(bf* p, const float (&f)[8]) { st8(p, pack(f)); }

// Row layout: G threads per row (power of two), VPT vectors per thread, R rows per CTA.
template <int G_, int VPT_, int R_>
struct Cfg {
  static constexpr int G = G_, VPT = VPT_, R = R_, kThreads = G_ * R_;
  static_assert(G_ >= 1 && (G_ & (G_ - 1)) == 0 && VPT_ >= 1 && kThreads % 32 == 0 && kThreads <= 1024);
};

// This thread's token row and its index j within the row's group. Threads of rows >= num_rows (last CTA) stay
// alive for the group reductions but neither load nor store.
template <class C>
struct Pos {
  int64_t row;
  int j;
  bool valid;
  __device__ __forceinline__ explicit Pos(int64_t num_rows)
      : row(int64_t(blockIdx.x) * C::R + threadIdx.x / C::G), j(int(threadIdx.x % C::G)), valid(row < num_rows) {}
  __device__ __forceinline__ int vec(int i) const { return j + i * C::G; }
  __device__ __forceinline__ bool owns(int i, int nvec) const { return valid && vec(i) < nvec; }
};

// Row sum of per-vector partials: p[n][i] is this thread's partial of its vector i (zero if not owned). Canonical
// order, independent of the layout for a given G * VPT: with vector v = 32 * k + l (k < K = G * VPT / 32), column l
// sums its K partials as a pairwise tree over the bits of k from the highest down (k with k + K/2 first), then the
// 32 column sums are combined by a warp xor tree. Thread j = 32 w + l of a group holds k = w + i * (G / 32), so the
// high bits of k (i) are reduced in registers and the low bits (w) through shared memory. The result is broadcast
// to every thread of the group; every thread of the CTA must call it (G > 32 synchronizes the CTA).
template <class C, int N>
__device__ __forceinline__ void row_sum(float (&p)[N][C::VPT], float (&out)[N]) {
  static_assert(C::G % 32 == 0, "row_sum needs whole warps per row");
  constexpr int kW = C::G / 32;  // warps per row
#pragma unroll
  for (int n = 0; n < N; ++n) {
#pragma unroll
    for (int h = C::VPT / 2; h > 0; h >>= 1) {
#pragma unroll
      for (int i = 0; i < h; ++i) p[n][i] += p[n][i + h];
    }
  }
  if constexpr (kW > 1) {
    __shared__ float red[N][C::R * kW][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();  // red[] may still be read by a previous call
#pragma unroll
    for (int n = 0; n < N; ++n) red[n][warp][lane] = p[n][0];
    __syncthreads();
    const int first = warp - warp % kW;
#pragma unroll
    for (int n = 0; n < N; ++n) {
      float q[kW];
#pragma unroll
      for (int k = 0; k < kW; ++k) q[k] = red[n][first + k][lane];
#pragma unroll
      for (int h = kW / 2; h > 0; h >>= 1) {
#pragma unroll
        for (int k = 0; k < h; ++k) q[k] += q[k + h];
      }
      p[n][0] = q[0];
    }
  }
#pragma unroll
  for (int n = 0; n < N; ++n) out[n] = q36k::warp_sum(p[n][0]);
}

// This thread's slice of a row: raw bf16 vectors (Vecs) or fp32 (Row). Vectors it does not own are zero.
template <class C>
struct Vecs {
  static constexpr int kVpt = C::VPT;
  Raw v[C::VPT];
};
template <class C>
struct Row {
  static constexpr int kVpt = C::VPT;
  float x[C::VPT][8];
};

template <class C>
__device__ __forceinline__ void get(const Vecs<C>& r, int i, float (&f)[8]) {
  unpack(r.v[i], f);
}
template <class C>
__device__ __forceinline__ void get(const Row<C>& r, int i, float (&f)[8]) {
#pragma unroll
  for (int e = 0; e < 8; ++e) f[e] = r.x[i][e];
}

// Loads the slice of row `src` (or of the weight vector `src`; the guard only skips rows past num_rows).
template <class C>
__device__ __forceinline__ void load_vecs(Vecs<C>& r, const Pos<C>& p, int nvec, const bf* src) {
#pragma unroll
  for (int i = 0; i < C::VPT; ++i) r.v[i] = p.owns(i, nvec) ? ld8(src + p.vec(i) * 8) : make_uint4(0, 0, 0, 0);
}

template <class C>
__device__ __forceinline__ void store_vecs(const Vecs<C>& r, const Pos<C>& p, int nvec, bf* dst) {
#pragma unroll
  for (int i = 0; i < C::VPT; ++i)
    if (p.owns(i, nvec)) st8(dst + p.vec(i) * 8, r.v[i]);
}

template <class C>
__device__ __forceinline__ void store_row(const Row<C>& r, const Pos<C>& p, int nvec, bf* dst) {
#pragma unroll
  for (int i = 0; i < C::VPT; ++i)
    if (p.owns(i, nvec)) store8(dst + p.vec(i) * 8, r.x[i]);
}

// p[i] = sum of squares of this thread's vector i.
template <class S>
__device__ __forceinline__ void sq_partials(const S& r, float (&p)[S::kVpt]) {
#pragma unroll
  for (int i = 0; i < S::kVpt; ++i) {
    float f[8];
    get(r, i, f);
    float s = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) s += f[e] * f[e];
    p[i] = s;
  }
}

template <class C, class S>
__device__ __forceinline__ float row_sumsq(const S& r) {
  float p[1][C::VPT], s[1];
  sq_partials(r, p[0]);
  row_sum<C>(p, s);
  return s[0];
}

__device__ __forceinline__ float rstd_of(float sum_sq, int hidden, float eps) {
  return rsqrtf(sum_sq / float(hidden) + eps);
}

// out = bf16((x * rstd) * (1 + w)).
template <class C, class S>
__device__ __forceinline__ void norm_store(const S& r, const Vecs<C>& w, const Pos<C>& p, int nvec, float rstd,
                                           bf* out) {
#pragma unroll
  for (int i = 0; i < C::VPT; ++i) {
    if (p.owns(i, nvec)) {
      float x[8], wf[8], y[8];
      get(r, i, x);
      unpack(w.v[i], wf);
#pragma unroll
      for (int e = 0; e < 8; ++e) y[e] = (x[e] * rstd) * (wf[e] + 1.0f);
      store8(out + p.vec(i) * 8, y);
    }
  }
}

// ---- Gather, embedding, RMSNorm, SiLU-mul, combine & MTP prep kernels -----------------------------------------------

// Gathers of one launch (q36k::misc::gather_rows_batch; by value in the params): gather j = blockIdx.y.
struct GatherArgs {
  bf* out[Q36K_GATHER_BATCH_MAX];
  const bf* in[Q36K_GATHER_BATCH_MAX];
  int64_t ld_out[Q36K_GATHER_BATCH_MAX], ld_in[Q36K_GATHER_BATCH_MAX], cols[Q36K_GATHER_BATCH_MAX];
};

// out_j[r, :cols_j] = in_j[idx[r], :cols_j]; all loads of a chunk are issued before its stores.
template <class C>
__global__ void __launch_bounds__(C::kThreads)
    gather_kernel(const __grid_constant__ GatherArgs a, const int32_t* idx, int64_t num_rows) {
  q36k::pdl_wait_trigger();
  const Pos<C> p(num_rows);
  if (!p.valid) return;
  const int g = blockIdx.y;
  const bf* src = a.in[g] + int64_t(idx[p.row]) * a.ld_in[g];
  bf* dst = a.out[g] + p.row * a.ld_out[g];
  const int64_t nvec = a.cols[g] / 8;
  for (int64_t base = 0; base < nvec; base += C::G * C::VPT) {
    Raw v[C::VPT];
#pragma unroll
    for (int i = 0; i < C::VPT; ++i)
      if (base + p.vec(i) < nvec) v[i] = ld8(src + (base + p.vec(i)) * 8);
#pragma unroll
    for (int i = 0; i < C::VPT; ++i)
      if (base + p.vec(i) < nvec) st8(dst + (base + p.vec(i)) * 8, v[i]);
  }
}

template <class C>
__global__ void __launch_bounds__(C::kThreads)
    embedding_rmsnorm_kernel(bf* out, int64_t ld_out, bf* res, int64_t ld_res, const bf* table, const int32_t* ids,
                             const bf* w, int64_t num_rows, int hidden, float eps) {
  const Pos<C> p(num_rows);
  const int nvec = hidden / 8;
  Vecs<C> x, wv;
  load_vecs(wv, p, nvec, w);
  q36k::pdl_wait_trigger();
  load_vecs(x, p, nvec, p.valid ? table + int64_t(ids[p.row]) * hidden : table);
  store_vecs(x, p, nvec, res + p.row * ld_res);
  const float ss = row_sumsq<C>(x);
  norm_store(x, wv, p, nvec, rstd_of(ss, hidden, eps), out + p.row * ld_out);
}

template <class C>
__global__ void __launch_bounds__(C::kThreads) rmsnorm_kernel(bf* out, int64_t ld_out, const bf* x, int64_t ld_x,
                                                              const bf* w, int64_t num_rows, int hidden, float eps) {
  const Pos<C> p(num_rows);
  const int nvec = hidden / 8;
  Vecs<C> xv, wv;
  load_vecs(wv, p, nvec, w);
  q36k::pdl_wait_trigger();
  load_vecs(xv, p, nvec, x + p.row * ld_x);
  const float ss = row_sumsq<C>(xv);
  norm_store(xv, wv, p, nvec, rstd_of(ss, hidden, eps), out + p.row * ld_out);
}

template <class C>
__global__ void __launch_bounds__(C::kThreads)
    add_rmsnorm_kernel(bf* out, int64_t ld_out, bf* res, int64_t ld_res, const bf* x, int64_t ld_x, const bf* w,
                       int64_t num_rows, int hidden, float eps) {
  const Pos<C> p(num_rows);
  const int nvec = hidden / 8;
  Vecs<C> xv, rv, wv;
  load_vecs(wv, p, nvec, w);
  q36k::pdl_wait_trigger();
  load_vecs(xv, p, nvec, x + p.row * ld_x);
  load_vecs(rv, p, nvec, res + p.row * ld_res);
  Row<C> r;
#pragma unroll
  for (int i = 0; i < C::VPT; ++i) {
    float a[8], b[8];
    unpack(xv.v[i], a);
    unpack(rv.v[i], b);
#pragma unroll
    for (int e = 0; e < 8; ++e) r.x[i][e] = a[e] + b[e];
  }
  store_row(r, p, nvec, res + p.row * ld_res);
  const float ss = row_sumsq<C>(r);
  norm_store(r, wv, p, nvec, rstd_of(ss, hidden, eps), out + p.row * ld_out);
}

[[maybe_unused]]
__global__ void __launch_bounds__(kSiluThreads)
    silu_mul_kernel(bf* out, int64_t ld_out, const bf* in, int64_t ld_in, int64_t inter, int64_t total_vec) {
  q36k::pdl_wait_trigger();
  const int64_t i = int64_t(blockIdx.x) * kSiluThreads + threadIdx.x;
  if (i >= total_vec) return;
  const int64_t t = i / (inter / 8), v = i % (inter / 8);
  float g[8], u[8], y[8];
  load8(in + t * ld_in + v * 8, g);
  load8(in + t * ld_in + inter + v * 8, u);
#pragma unroll
  for (int e = 0; e < 8; ++e) y[e] = q36k::bf16_round(g[e] / (1.0f + expf(-g[e]))) * u[e];
  store8(out + t * ld_out + v * 8, y);
}

// Shared gate: g = bf16(dot(x, w_gate)); returns sigmoid(g), uniform over the row's group.
template <class C>
__device__ __forceinline__ float shared_gate(const Vecs<C>& x, const Vecs<C>& wg) {
  float d[1][C::VPT], g[1];
#pragma unroll
  for (int i = 0; i < C::VPT; ++i) {
    float a[8], b[8];
    unpack(x.v[i], a);
    unpack(wg.v[i], b);
    d[0][i] = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) d[0][i] = fmaf(a[e], b[e], d[0][i]);
  }
  row_sum<C>(d, g);
  return 1.0f / (1.0f + expf(-q36k::bf16_round(g[0])));
}

// r = routed + sg * shared (fp32).
template <class C>
__device__ __forceinline__ void combine(Row<C>& r, const Vecs<C>& routed, const Vecs<C>& shared, float sg) {
#pragma unroll
  for (int i = 0; i < C::VPT; ++i) {
    float a[8], b[8];
    unpack(routed.v[i], a);
    unpack(shared.v[i], b);
#pragma unroll
    for (int e = 0; e < 8; ++e) r.x[i][e] = a[e] + sg * b[e];
  }
}

// Each thread reads and writes only its own vectors of a row, so out may alias routed or x.
template <class C>
__global__ void __launch_bounds__(C::kThreads)
    shared_combine_kernel(bf* out, int64_t ld_out, const bf* routed, int64_t ld_routed, const bf* shared,
                          int64_t ld_shared, const bf* x, int64_t ld_x, const bf* wg, int64_t num_rows, int hidden) {
  const Pos<C> p(num_rows);
  const int nvec = hidden / 8;
  Vecs<C> xv, gv, rv, sv;
  load_vecs(gv, p, nvec, wg);
  q36k::pdl_wait_trigger();
  load_vecs(xv, p, nvec, x + p.row * ld_x);
  load_vecs(rv, p, nvec, routed + p.row * ld_routed);
  load_vecs(sv, p, nvec, shared + p.row * ld_shared);
  const float sg = shared_gate(xv, gv);
  Row<C> r;
  combine(r, rv, sv, sg);
  store_row(r, p, nvec, out + p.row * ld_out);
}

template <class C>
__global__ void __launch_bounds__(C::kThreads)
    shared_combine_add_rmsnorm_kernel(bf* out, int64_t ld_out, bf* res, int64_t ld_res, const bf* routed,
                                      int64_t ld_routed, const bf* shared, int64_t ld_shared, const bf* x, int64_t ld_x,
                                      const bf* wg, const bf* wn, int64_t num_rows, int hidden, float eps) {
  const Pos<C> p(num_rows);
  const int nvec = hidden / 8;
  Vecs<C> xv, gv, rv, sv, resv, wv;
  load_vecs(gv, p, nvec, wg);
  load_vecs(wv, p, nvec, wn);
  q36k::pdl_wait_trigger();
  load_vecs(xv, p, nvec, x + p.row * ld_x);
  load_vecs(rv, p, nvec, routed + p.row * ld_routed);
  load_vecs(sv, p, nvec, shared + p.row * ld_shared);
  load_vecs(resv, p, nvec, res + p.row * ld_res);
  const float sg = shared_gate(xv, gv);
  Row<C> r;
  combine(r, rv, sv, sg);
#pragma unroll
  for (int i = 0; i < C::VPT; ++i) {
    float b[8];
    unpack(resv.v[i], b);
#pragma unroll
    for (int e = 0; e < 8; ++e) r.x[i][e] += b[e];
  }
  store_row(r, p, nvec, res + p.row * ld_res);
  const float ss = row_sumsq<C>(r);
  norm_store(r, wv, p, nvec, rstd_of(ss, hidden, eps), out + p.row * ld_out);
}

// Both rows are reduced together; each sum keeps the single-norm order. h row = h_rows[row] (NULL: row).
template <class C>
__global__ void __launch_bounds__(C::kThreads)
    mtp_prep_kernel(bf* out, int64_t ld_out, const bf* table, const int32_t* ids, const bf* h, int64_t ld_h,
                    const int32_t* h_rows, const bf* w_emb, const bf* w_hid, int64_t num_rows, int hidden, float eps) {
  const Pos<C> p(num_rows);
  const int nvec = hidden / 8;
  Vecs<C> ev, hv, wev, whv;
  load_vecs(wev, p, nvec, w_emb);
  load_vecs(whv, p, nvec, w_hid);
  q36k::pdl_wait_trigger();
  const int64_t id = p.valid ? ids[p.row] : 0;
  const int64_t hr = p.valid && h_rows ? h_rows[p.row] : p.row;
  load_vecs(ev, p, nvec, table + id * hidden);
  load_vecs(hv, p, nvec, h + hr * ld_h);
  float sq[2][C::VPT], s[2];
  sq_partials(ev, sq[0]);
  sq_partials(hv, sq[1]);
  row_sum<C>(sq, s);
  bf* o = out + p.row * ld_out;
  norm_store(ev, wev, p, nvec, rstd_of(s[0], hidden, eps), o);
  norm_store(hv, whv, p, nvec, rstd_of(s[1], hidden, eps), o + hidden);
}

// ---- Instantiations (the layouts the launcher dispatches) -----------------------------------------------------------

template __global__ void gather_kernel<Cfg<128, 2, 1>>(const __grid_constant__ GatherArgs, const int32_t*, int64_t);
template __global__ void gather_kernel<Cfg<32, 8, 2>>(const __grid_constant__ GatherArgs, const int32_t*, int64_t);

#define Q36K_ROW_KERNELS(G, VPT)                                                                                      \
  template __global__ void embedding_rmsnorm_kernel<Cfg<G, VPT, 1>>(bf*, int64_t, bf*, int64_t, const bf*,           \
                                                                    const int32_t*, const bf*, int64_t, int, float); \
  template __global__ void rmsnorm_kernel<Cfg<G, VPT, 1>>(bf*, int64_t, const bf*, int64_t, const bf*, int64_t, int,  \
                                                          float);                                                    \
  template __global__ void add_rmsnorm_kernel<Cfg<G, VPT, 1>>(bf*, int64_t, bf*, int64_t, const bf*, int64_t,         \
                                                              const bf*, int64_t, int, float);                       \
  template __global__ void shared_combine_kernel<Cfg<G, VPT, 1>>(bf*, int64_t, const bf*, int64_t, const bf*,         \
                                                                 int64_t, const bf*, int64_t, const bf*, int64_t,     \
                                                                 int);                                                \
  template __global__ void shared_combine_add_rmsnorm_kernel<Cfg<G, VPT, 1>>(                                         \
      bf*, int64_t, bf*, int64_t, const bf*, int64_t, const bf*, int64_t, const bf*, int64_t, const bf*, const bf*,  \
      int64_t, int, float);
#define Q36K_MTP_PREP(G, VPT)                                                                                         \
  template __global__ void mtp_prep_kernel<Cfg<G, VPT, 1>>(bf*, int64_t, const bf*, const int32_t*, const bf*,        \
                                                           int64_t, const int32_t*, const bf*, const bf*, int64_t,   \
                                                           int, float);
Q36K_ROW_KERNELS(64, 4)
Q36K_ROW_KERNELS(128, 2)
Q36K_ROW_KERNELS(256, 2)
Q36K_ROW_KERNELS(256, 4)
Q36K_MTP_PREP(128, 2)
Q36K_MTP_PREP(256, 2)
Q36K_MTP_PREP(256, 4)
#undef Q36K_ROW_KERNELS
#undef Q36K_MTP_PREP

// ---- Batched copies & L2 prefetch kernels ---------------------------------------------------------------------------

// Each CTA moves one kCopyPiece-byte piece of one region (regions by value in the params).
struct CopyArgs {
  const uint4* src[Q36K_COPY_BATCH_MAX];
  uint4* dst[Q36K_COPY_BATCH_MAX];
  int64_t n16[Q36K_COPY_BATCH_MAX];
  int32_t first[Q36K_COPY_BATCH_MAX + 1];  // first CTA of each region; first[n] = grid
  int32_t n;
};

[[maybe_unused]]
__global__ void __launch_bounds__(kCopyThreads) copy_batch_kernel(const __grid_constant__ CopyArgs a) {
  q36k::pdl_wait_trigger();
  const int b = blockIdx.x;
  int lo = 0, hi = a.n - 1;  // last region with first[r] <= b
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (a.first[mid] <= b)
      lo = mid;
    else
      hi = mid - 1;
  }
  const int64_t base = int64_t(b - a.first[lo]) * (kCopyPiece / 16);
  const int64_t end = min(base + kCopyPiece / 16, a.n16[lo]);
  const uint4* s = a.src[lo];
  uint4* d = a.dst[lo];
  for (int64_t i0 = base + threadIdx.x; i0 < end; i0 += int64_t(kCopyThreads) * kCopyUnroll) {
    uint4 v[kCopyUnroll];
#pragma unroll
    for (int u = 0; u < kCopyUnroll; ++u) {
      const int64_t i = i0 + int64_t(u) * kCopyThreads;
      if (i < end) v[u] = __ldcs(s + i);
    }
#pragma unroll
    for (int u = 0; u < kCopyUnroll; ++u) {
      const int64_t i = i0 + int64_t(u) * kCopyThreads;
      if (i < end) d[i] = v[u];
    }
  }
}

struct PrefetchArgs {
  const char* p[Q36K_PREFETCH_MAX];
  int64_t bytes[Q36K_PREFETCH_MAX];
  int32_t n;
};

// Chunk c of the concatenated regions; lanes of all CTAs stride over the chunks.
[[maybe_unused]]
__global__ void __launch_bounds__(kPrefetchThreads) prefetch_l2_kernel(PrefetchArgs a) {
  int64_t total = 0;
  for (int i = 0; i < a.n; ++i) total += q36k::div_up(a.bytes[i], kPrefetchChunk);
  for (int64_t c = int64_t(blockIdx.x) * kPrefetchThreads + threadIdx.x; c < total;
       c += int64_t(gridDim.x) * kPrefetchThreads) {
    int64_t r = c;
    int i = 0;
    for (; i < a.n; ++i) {
      const int64_t chunks = q36k::div_up(a.bytes[i], kPrefetchChunk);
      if (r < chunks) break;
      r -= chunks;
    }
    const int64_t off = r * kPrefetchChunk;
    const uint32_t len = uint32_t(min(kPrefetchChunk, a.bytes[i] - off));
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a.p[i] + off), "r"(len) : "memory");
  }
}

}  // namespace
