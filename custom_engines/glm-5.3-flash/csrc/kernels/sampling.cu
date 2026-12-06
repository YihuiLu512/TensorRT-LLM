// Sampling: greedy / temperature with top-k, top-p, min-p; raw logprobs with top-N.
// One 1024-thread CTA per sequence; logits are re-read from L2 in a few passes.
#include "pdl.cuh"
#include <cooperative_groups.h>
#include <curand_kernel.h>

#include "reduce.cuh"
#include "sampling.h"
#include "sampling_dev.cuh"

namespace glm {
namespace k {

namespace {
constexpr int kThreads = 1024;
constexpr int kHistBins = 4096;
constexpr float kHistRange = 40.f;  // scaled-logit range below the max covered by the histogram

struct ArgMax {
  float v;
  int i;
};

__device__ __forceinline__ ArgMax better(ArgMax a, ArgMax b) {
  return (b.v > a.v || (b.v == a.v && b.i < a.i)) ? b : a;
}

__device__ ArgMax block_argmax(ArgMax x, ArgMax* sh) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    ArgMax y{__shfl_xor_sync(0xffffffff, x.v, o), __shfl_xor_sync(0xffffffff, x.i, o)};
    x = better(x, y);
  }
  __syncthreads();
  if (lane == 0) sh[wid] = x;
  __syncthreads();
  x = lane < (blockDim.x >> 5) ? sh[lane] : ArgMax{-INFINITY, 0x7fffffff};
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    ArgMax y{__shfl_xor_sync(0xffffffff, x.v, o), __shfl_xor_sync(0xffffffff, x.i, o)};
    x = better(x, y);
  }
  return x;
}

__device__ __forceinline__ uint32_t f2key(float f) {
  uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float key2f(uint32_t k) {
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}
}  // namespace

// Deterministic for identical inputs (integer histograms, fixed reduction orders), so every
// tensor-parallel rank samples the same tokens from the same all-gathered logits.
__global__ void __launch_bounds__(kThreads) sample_kernel(int* __restrict__ out_tokens,
                                                          float* __restrict__ out_lp,
                                                          int* __restrict__ out_lp_ids,
                                                          const float* __restrict__ logits,
                                                          int shards, int Vl, int B,
                                                          const SampleParams* __restrict__ params,
                                                          bool want_logprobs) {
  pdl_entry();
  const int b = blockIdx.x, tid = threadIdx.x;
  const SampleParams p = params[b];
  const int V = shards * Vl;
  __shared__ ArgMax sh_am[32];
  __shared__ float sh_f[32];
  __shared__ int hist_i[256];
  __shared__ unsigned long long hist_m[kHistBins];  // fixed point 2^-40 (order-independent)
  __shared__ float s_thr;
  __shared__ int s_choice;
  auto L = [&](int i) -> float {
    const int s = i / Vl;
    return logits[((size_t)s * B + b) * Vl + (i - s * Vl)];
  };
  // ---- pass: max / argmax
  ArgMax am{-INFINITY, 0x7fffffff};
  for (int s = 0; s < shards; ++s) {
    const float* row = logits + ((size_t)s * B + b) * Vl;
    for (int j = tid; j < Vl; j += kThreads) am = better(am, ArgMax{row[j], s * Vl + j});
  }
  am = block_argmax(am, sh_am);
  // A row whose every logit is NaN (no comparison succeeds) keeps the initial index 0x7fffffff, which callers use as a
  // token id (MTP pass 1 reads its embedding row: a fault 16 TB past the table). It takes token 0 instead -- what the
  // vocabulary-parallel argmax keys (head modes 0 / 1, the drafts) give a row of canonical NaN (argmax_key_of orders NaN
  // above every number, ties to the lowest index). Rows with any orderable logit are unchanged.
  if (am.i >= V) am.i = 0;
  const float mx = am.v;
  int token = am.i;
  const bool greedy = p.temperature <= 0.f || p.top_k == 1;
  // ---- sampling path
  if (!greedy) {
    const float invT = 1.f / p.temperature;
    // top-k threshold on raw logits via 4-pass radix select
    float lo_thr = -INFINITY;
    if (p.top_k > 0 && p.top_k < V) {
      uint32_t prefix = 0, mask = 0;
      int need = p.top_k;
      for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += kThreads) hist_i[i] = 0;
        __syncthreads();
        for (int i = tid; i < V; i += kThreads) {
          const uint32_t key = f2key(L(i));
          if ((key & mask) == prefix) atomicAdd(&hist_i[(key >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
          int cum = 0, bin = 255;
          for (; bin >= 0; --bin) {
            if (cum + hist_i[bin] >= need) break;
            cum += hist_i[bin];
          }
          hist_i[0] = need - cum;  // stash
          s_thr = __uint_as_float(prefix | ((uint32_t)bin << shift));
        }
        __syncthreads();
        need = hist_i[0];
        prefix = __float_as_uint(s_thr);
        mask |= 255u << shift;
        __syncthreads();
      }
      lo_thr = key2f(prefix);
    }
    if (p.min_p > 0.f) lo_thr = fmaxf(lo_thr, mx + logf(p.min_p) * p.temperature);
    // mass histogram of kept tokens over scaled logits in [-kHistRange, 0]
    for (int i = tid; i < kHistBins; i += kThreads) hist_m[i] = 0ull;
    __syncthreads();
    float z = 0.f;
    for (int i = tid; i < V; i += kThreads) {
      const float l = L(i);
      if (l < lo_thr) continue;
      const float sc = (l - mx) * invT;
      const float e = __expf(sc);
      z += e;
      if (p.top_p < 1.f && sc > -kHistRange) {
        int bin = (int)((-sc) * (kHistBins / kHistRange));
        bin = min(bin, kHistBins - 1);
        atomicAdd(&hist_m[bin], (unsigned long long)(e * 0x1p40f));
      }
    }
    z = block_sum(z, sh_f);
    float sc_thr = -INFINITY;  // scaled-logit threshold from top-p
    if (p.top_p < 1.f) {
      __syncthreads();
      if (tid == 0) {
        const float target = p.top_p * z;
        float cum = 0.f;
        int bin = 0;
        for (; bin < kHistBins; ++bin) {
          cum += (float)((double)hist_m[bin] * 0x1p-40);
          if (cum >= target) break;
        }
        s_thr = -(float)(bin + 1) * (kHistRange / kHistBins);
      }
      __syncthreads();
      sc_thr = s_thr;
    }
    // kept mass with both thresholds, per contiguous chunk, then inverse-CDF sample. Ids masked for min_tokens
    // (-inf) are never kept: without top-k / min-p / top-p both thresholds are -inf too, and a walk that rounding
    // leaves short of u ends at its chunk's last kept id
    const int chunk = (V + kThreads - 1) / kThreads;
    const int i0 = tid * chunk, i1 = min(V, i0 + chunk);
    float local = 0.f;
    for (int i = i0; i < i1; ++i) {
      const float l = L(i);
      const float sc = (l - mx) * invT;
      if (l > -INFINITY && l >= lo_thr && sc >= sc_thr) local += __expf(sc);
    }
    // inclusive scan over threads
    __shared__ float scan[kThreads];
    scan[tid] = local;
    __syncthreads();
    for (int o = 1; o < kThreads; o <<= 1) {
      const float v = tid >= o ? scan[tid - o] : 0.f;
      __syncthreads();
      scan[tid] += v;
      __syncthreads();
    }
    const float total = scan[kThreads - 1];
    curandStatePhilox4_32_10_t rng;
    curand_init(p.seed, p.step, 0, &rng);
    __shared__ float s_u;
    if (tid == 0) {
      s_u = curand_uniform(&rng) * total;  // (0, total]
      s_choice = -1;
    }
    __syncthreads();
    const float u = s_u;
    const float before = scan[tid] - local;
    if (local > 0.f && u > before && u <= scan[tid]) {
      float acc = before;
      int pick = -1;
      for (int i = i0; i < i1; ++i) {
        const float l = L(i);
        const float sc = (l - mx) * invT;
        if (l > -INFINITY && l >= lo_thr && sc >= sc_thr) {
          acc += __expf(sc);
          pick = i;
          if (acc >= u) break;
        }
      }
      s_choice = pick;
    }
    __syncthreads();
    if (s_choice >= 0) token = s_choice;
  }
  if (tid == 0) out_tokens[b] = token;
  // ---- logprobs at temperature 1 without the top-k / top-p / min-p filters (raw logits, except that min_tokens
  // masks (k::ban_logits) are already applied: masked ids get -inf, the others are normalized over the rest)
  if (want_logprobs && p.num_logprobs >= 0) {
    float z1 = 0.f;
    for (int i = tid; i < V; i += kThreads) z1 += __expf(L(i) - mx);
    z1 = block_sum(z1, sh_f);
    const float lse = mx + logf(z1);
    if (tid == 0) out_lp[(size_t)b * (1 + kMaxLogprobs)] = L(token) - lse;
    // top-N by repeated argmax over values strictly "after" the previous pick in order
    ArgMax prev{INFINITY, -1};
    const int n = min(p.num_logprobs, kMaxLogprobs);
    for (int r = 0; r < n; ++r) {
      ArgMax best{-INFINITY, 0x7fffffff};
      for (int i = tid; i < V; i += kThreads) {
        const float v = L(i);
        // strictly worse than prev in (value desc, index asc) order
        if (v < prev.v || (v == prev.v && i > prev.i)) best = better(best, ArgMax{v, i});
      }
      best = block_argmax(best, sh_am);
      if (tid == 0) {
        out_lp[(size_t)b * (1 + kMaxLogprobs) + 1 + r] = best.v - lse;
        out_lp_ids[(size_t)b * kMaxLogprobs + r] = best.i < V ? best.i : 0;  // (no orderable logit left: NaN rows)
      }
      prev = best;
    }
  }
}

void sample(int* out_tokens, float* out_lp, int* out_lp_ids, const float* logits, int shards,
            int shard_vocab, int B, const SampleParams* params, cudaStream_t st,
            bool want_logprobs) {
  if (B == 0) return;
  launch_pdl(sample_kernel, dim3(B), dim3(kThreads), 0, st, out_tokens, out_lp, out_lp_ids,
             logits, shards, shard_vocab, B, params, want_logprobs);
}

// (an ordinary launch: it starts after the LM head's GEMM completes, and the PDL-launched sampler
// after it waits for its stores)
__global__ void ban_logits_kernel(float* __restrict__ logits, int ld, int vocab_offset,
                                  int shard_vocab, const int* __restrict__ bans, int n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)n) return;
  const int row = bans[2 * i], id = bans[2 * i + 1] - vocab_offset;
  if (id >= 0 && id < shard_vocab) logits[(size_t)row * ld + id] = -INFINITY;
}

void ban_logits(float* logits, int ld, int vocab_offset, int shard_vocab, const int* bans, int n,
                cudaStream_t st) {
  if (n <= 0) return;
  ban_logits_kernel<<<(n + 255) / 256, 256, 0, st>>>(logits, ld, vocab_offset, shard_vocab, bans, n);
  CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------ vocab-parallel argmax
// key = orderable(max value) << 32 | ~global index: a max-reduction of keys over the ranks gives
// the global argmax with the lowest index among ties. A cluster of CL CTAs per row, each
// over a contiguous range of 4-element groups; partials combined through distributed shared
// memory (the order is irrelevant: (value desc, index asc) is a total order).
// Sampling rows (params, temperature > 0 and top_k != 1): value = logit / T + Gumbel noise, the
// noise of global vocab index i drawn from (seed, step, i) by a counter-based Philox-4x32-10 --
// every rank perturbs its shard identically, so the max over the ranks samples
// softmax(logits / T) exactly (Gumbel-max) with one pass and no logits all-gather.

template <bool SAMPLE, int CL>
__global__ void __launch_bounds__(1024) argmax_key_kernel(unsigned long long* __restrict__ keys,
                                                          const float* __restrict__ logits,
                                                          int Vl, int vocab_offset,
                                                          const SampleParams* __restrict__ params) {
  pdl_entry();
  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();
  __shared__ ArgMax sh[32];
  __shared__ ArgMax part;
  const int r = blockIdx.x / CL, c = (int)cluster.block_rank(), tid = threadIdx.x;
  const float4* row = reinterpret_cast<const float4*>(logits + (size_t)r * Vl);
  bool noise = false;
  float invT = 1.f;
  uint2 key = make_uint2(0, 0);
  uint32_t st_lo = 0, st_hi = 0;
  if (SAMPLE) {
    const SampleParams p = params[r];
    noise = p.temperature > 0.f && p.top_k != 1;
    invT = noise ? 1.f / p.temperature : 1.f;
    key = make_uint2((uint32_t)p.seed, (uint32_t)(p.seed >> 32));
    st_lo = (uint32_t)p.step;
    st_hi = (uint32_t)(p.step >> 32);
  }
  const int ng = Vl / 4, per = (ng + CL - 1) / CL;
  const int g0 = c * per, g1 = min(ng, g0 + per);
  ArgMax am{-INFINITY, 0x7fffffff};
  for (int g = g0 + tid; g < g1; g += blockDim.x) {
    float4 v = row[g];
    if (SAMPLE && noise) {
      const uint4 rn = philox4x32_10(gumbel_counter((uint32_t)(vocab_offset / 4 + g), st_lo, st_hi), key);
      v.x = fmaf(v.x, invT, gumbel_of(rn.x));
      v.y = fmaf(v.y, invT, gumbel_of(rn.y));
      v.z = fmaf(v.z, invT, gumbel_of(rn.z));
      v.w = fmaf(v.w, invT, gumbel_of(rn.w));
    }
    am = better(am, ArgMax{v.x, 4 * g});
    am = better(am, ArgMax{v.y, 4 * g + 1});
    am = better(am, ArgMax{v.z, 4 * g + 2});
    am = better(am, ArgMax{v.w, 4 * g + 3});
  }
  am = block_argmax(am, sh);
  if (tid == 0) part = am;
  cluster.sync();
  if (c == 0 && tid == 0) {
    ArgMax best = part;
    for (int q = 1; q < CL; ++q) best = better(best, *cluster.map_shared_rank(&part, q));
    // (a shard whose every value is NaN keeps the initial index 0x7fffffff: vocab_offset + it overflowed and the max
    // over the ranks decoded token 0x7fffffff, which MTP pass 1 / the next draft pass embed -- the top-p crash's read
    // 16 TB past the table, for greedy / temperature rows and the MTP drafts whenever the fused head (k::head_keys)
    // does not run: more than GLM_HEAD_KEYS_MAX rows, attention DP. Such a shard's key is its first index at -inf:
    // another shard's finite argmax wins, an all-NaN row gives token 0, as k::head_keys and k::sample give it)
    keys[r] = argmax_key_of(best.v, vocab_offset + (best.i < Vl ? best.i : 0));
  }
  cluster.sync();  // the other CTAs' partials are read
}

// the MTP input row (mtp_eh_norm's arithmetic and thread mapping: 16 columns per thread, blockDim
// = H / 16): [rmsnorm(e) * enorm, rmsnorm(h) * hnorm]
__device__ __forceinline__ void mtp_eh_row(bf16* out, const bf16* e_row, const bf16* h_row,
                                           const MtpEhArgs& eh, int H, float* sh) {
  const int c0 = threadIdx.x * 16;
  float e[16], h[16], w[16];
  load8(e_row + c0, e);
  load8(e_row + c0 + 8, e + 8);
  load8(h_row + c0, h);
  load8(h_row + c0 + 8, h + 8);
  float se = 0.f, shh = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    se += e[i] * e[i];
    shh += h[i] * h[i];
  }
  se = block_sum(se, sh);
  shh = block_sum(shh, sh);
  const float re = rsqrtf(se / H + eh.eps), rh = rsqrtf(shh / H + eh.eps);
  load8(eh.enorm + c0, w);
  load8(eh.enorm + c0 + 8, w + 8);
#pragma unroll
  for (int i = 0; i < 16; ++i) e[i] = e[i] * re * w[i];
  store8(out + c0, e);
  store8(out + c0 + 8, e + 8);
  load8(eh.hnorm + c0, w);
  load8(eh.hnorm + c0 + 8, w + 8);
#pragma unroll
  for (int i = 0; i < 16; ++i) h[i] = h[i] * rh * w[i];
  store8(out + H + c0, h);
  store8(out + H + c0 + 8, h + 8);
}

__device__ __forceinline__ void copy_row(bf16* dst, const bf16* src, int n) {
  for (int i = threadIdx.x * 8; i < n; i += blockDim.x * 8)
    *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(src + i);
}

__global__ void mtp_accept_kernel(int* __restrict__ accepted, int* __restrict__ drafts,
                                  int ndraft, float force_accept, int* __restrict__ next_ids,
                                  int* __restrict__ next_pos, int* __restrict__ next_slot,
                                  bf16* __restrict__ next_hidden,
                                  const unsigned long long* __restrict__ keys,
                                  const bf16* __restrict__ g, const int* __restrict__ row0,
                                  const int* __restrict__ nrows, const int* __restrict__ sampled,
                                  const int* __restrict__ ids, const int* __restrict__ sample_idx,
                                  const int* __restrict__ positions,
                                  const int* __restrict__ token_slot, int hidden,
                                  const int* __restrict__ sel_src, int* __restrict__ sel_dst,
                                  int* __restrict__ vis_dst, int sel_n, int kpool,
                                  const MtpEhArgs eh, int compact) {
  pdl_entry();
  __shared__ float sh_eh[32];
  const int s = blockIdx.x;
  const int r0 = row0[s];
  const int a = mtp_accept_count(force_accept, r0, nrows[s], sampled, ids, sample_idx, positions,
                                 token_slot);
  const int r = r0 + a;
  // (compact: pass 1 ran its head at each sequence's last accepted row only, row s of keys / g)
  const int kr = compact ? s : r;
  const int d = argmax_key_token(keys[kr]);
  if (threadIdx.x == 0) {
    const int t = sample_idx[r];
    accepted[s] = a;
    drafts[(size_t)s * ndraft] = d;
    next_ids[s] = d;
    next_pos[s] = positions[t] + 1;
    next_slot[s] = token_slot[t];
  }
  if (next_hidden) copy_row(next_hidden + (size_t)s * hidden, g + (size_t)kr * hidden, hidden);
  if (eh.out)  // (the next position is >= 1: mtp_eh_norm reads the embedding)
    mtp_eh_row(eh.out + (size_t)s * 2 * hidden, eh.embed + (size_t)d * hidden,
               g + (size_t)kr * hidden, eh, hidden, sh_eh);
  if (sel_dst) {  // the last accepted token's selection, for the chained passes
    const int t = sample_idx[r];
    for (int i = threadIdx.x; i < sel_n; i += blockDim.x)
      sel_dst[(size_t)s * sel_n + i] = sel_src[(size_t)t * sel_n + i];
    if (threadIdx.x == 0) vis_dst[s] = (positions[t] + 1) / kpool;
  }
}

void mtp_accept(int* accepted, int* drafts, int ndraft, int* next_ids, int* next_pos,
                int* next_slot, bf16* next_hidden, const unsigned long long* keys, const bf16* g,
                const int* row0, const int* nrows, const int* sampled, const int* ids,
                const int* sample_idx, const int* positions, const int* token_slot, int B,
                int hidden, cudaStream_t st, float force_accept, const int* sel_src,
                int* sel_dst, int* vis_dst, int sel_n, int kpool, const MtpEhArgs* eh,
                bool compact) {
  if (B == 0) return;
  const MtpEhArgs e = eh ? *eh : MtpEhArgs{};
  CHECK(!e.out || (hidden % 512 == 0 && hidden / 16 <= 1024), "mtp_accept: eh hidden size");
  launch_pdl(mtp_accept_kernel, dim3(B), dim3(e.out ? hidden / 16 : 128), 0, st, accepted, drafts,
             ndraft, force_accept, next_ids, next_pos, next_slot, next_hidden, keys, g, row0, nrows,
             sampled, ids, sample_idx, positions, token_slot, hidden, sel_src, sel_dst, vis_dst,
             sel_n, kpool, e, compact ? 1 : 0);
}

// One CTA per sequence s: its last accepted row t (mtp_accept_count) and rows t of x / h (and of the
// FP8 input xq / xs) copied to rows s of xp / hp (xqp / xsp). The rows are the previous kernel's
// outputs: L2 loads after the wait.
__global__ void mtp_pick_kernel(bf16* __restrict__ xp, bf16* __restrict__ hp, fp8* __restrict__ xqp,
                                float* __restrict__ xsp, int* __restrict__ slotp, const bf16* x,
                                const bf16* h, const fp8* xq, const float* xs, float force_accept,
                                const int* __restrict__ row0, const int* __restrict__ nrows,
                                const int* __restrict__ sampled, const int* __restrict__ ids,
                                const int* __restrict__ sample_idx,
                                const int* __restrict__ positions,
                                const int* __restrict__ token_slot, int hidden) {
  pdl_entry();
  const int s = blockIdx.x;
  const int r0 = row0[s];
  const int a = mtp_accept_count(force_accept, r0, nrows[s], sampled, ids, sample_idx, positions,
                                 token_slot);
  const size_t t = (size_t)sample_idx[r0 + a];
  if (slotp && threadIdx.x == 0) slotp[s] = token_slot[t];
  const int n16 = hidden / 8;  // 16-byte chunks of a bf16 row
  const uint4* xs4 = reinterpret_cast<const uint4*>(x + t * hidden);
  const uint4* hs4 = reinterpret_cast<const uint4*>(h + t * hidden);
  uint4* xd4 = reinterpret_cast<uint4*>(xp + (size_t)s * hidden);
  uint4* hd4 = reinterpret_cast<uint4*>(hp + (size_t)s * hidden);
  for (int i = threadIdx.x; i < n16; i += blockDim.x) {
    const uint4 vx = __ldcg(xs4 + i), vh = __ldcg(hs4 + i);
    xd4[i] = vx;
    hd4[i] = vh;
  }
  if (xqp) {
    const uint4* q4 = reinterpret_cast<const uint4*>(xq + t * hidden);
    uint4* qd4 = reinterpret_cast<uint4*>(xqp + (size_t)s * hidden);
    for (int i = threadIdx.x; i < hidden / 16; i += blockDim.x) qd4[i] = __ldcg(q4 + i);
    for (int i = threadIdx.x; i < hidden / 128; i += blockDim.x)
      xsp[(size_t)s * (hidden / 128) + i] = __ldcg(xs + t * (hidden / 128) + i);
  }
}

void mtp_pick(bf16* xp, bf16* hp, fp8* xqp, float* xsp, int* slotp, const bf16* x, const bf16* h,
              const fp8* xq, const float* xs, float force_accept, const int* row0,
              const int* nrows, const int* sampled, const int* ids, const int* sample_idx,
              const int* positions, const int* token_slot, int B, int hidden, cudaStream_t st) {
  if (B == 0) return;
  CHECK(hidden % 128 == 0, "mtp_pick: hidden size");
  launch_pdl(mtp_pick_kernel, dim3(B), dim3(256), 0, st, xp, hp, xqp, xsp, slotp, x, h, xq, xs,
             force_accept, row0, nrows, sampled, ids, sample_idx, positions, token_slot, hidden);
}

__global__ void mtp_next_kernel(int* __restrict__ drafts, int ndraft, int j,
                                int* __restrict__ next_ids, int* __restrict__ next_pos,
                                bf16* __restrict__ next_hidden,
                                const unsigned long long* __restrict__ keys,
                                const bf16* __restrict__ g, int hidden, const MtpEhArgs eh) {
  pdl_entry();
  __shared__ float sh_eh[32];
  const int s = blockIdx.x;
  const int d = argmax_key_token(keys[s]);
  if (threadIdx.x == 0) {
    drafts[(size_t)s * ndraft + j - 1] = d;
    next_ids[s] = d;
    next_pos[s] += 1;
  }
  if (next_hidden) copy_row(next_hidden + (size_t)s * hidden, g + (size_t)s * hidden, hidden);
  if (eh.out)  // (the next position is >= 1: mtp_eh_norm reads the embedding)
    mtp_eh_row(eh.out + (size_t)s * 2 * hidden, eh.embed + (size_t)d * hidden,
               g + (size_t)s * hidden, eh, hidden, sh_eh);
}

void mtp_next(int* drafts, int ndraft, int j, int* next_ids, int* next_pos, bf16* next_hidden,
              const unsigned long long* keys, const bf16* g, int B, int hidden, cudaStream_t st,
              const MtpEhArgs* eh) {
  if (B == 0) return;
  const MtpEhArgs e = eh ? *eh : MtpEhArgs{};
  CHECK(!e.out || (hidden % 512 == 0 && hidden / 16 <= 1024), "mtp_next: eh hidden size");
  launch_pdl(mtp_next_kernel, dim3(B), dim3(e.out ? hidden / 16 : 128), 0, st, drafts, ndraft, j,
             next_ids, next_pos, next_hidden, keys, g, hidden, e);
}

__global__ void keys_to_tokens_kernel(int* __restrict__ tokens,
                                      const unsigned long long* __restrict__ keys, int n) {
  pdl_entry();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    tokens[i] = argmax_key_token(keys[i]);
}

void keys_to_tokens(int* tokens, const unsigned long long* keys, int n, cudaStream_t st) {
  if (n == 0) return;
  launch_pdl(keys_to_tokens_kernel, dim3(cdiv(n, 256)), dim3(256), 0, st, tokens, keys, n);
}

template <int CL>
static void launch_ak(unsigned long long* keys, const float* logits, int rows, int shard_vocab, int vocab_offset,
                      cudaStream_t st, const SampleParams* params) {
  const dim3 grid(rows * CL);
  if (params)
    launch_pdl_cluster(argmax_key_kernel<true, CL>, grid, dim3(1024), 0, st, CL, keys, logits, shard_vocab,
                       vocab_offset, params);
  else
    launch_pdl_cluster(argmax_key_kernel<false, CL>, grid, dim3(1024), 0, st, CL, keys, logits, shard_vocab,
                       vocab_offset, params);
}

void argmax_keys(unsigned long long* keys, const float* logits, int rows, int shard_vocab,
                 int vocab_offset, cudaStream_t st, const SampleParams* params) {
  if (rows == 0) return;
  CHECK(shard_vocab % 4 == 0 && vocab_offset % 4 == 0, "argmax_keys: vocab shards of 4k tokens");
  // a cluster of CL CTAs per row: 8 for few rows (a row over 8 SMs), fewer from 16 rows (one wave of fatter CTAs:
  // 64 rows took 9.1 us on 8-CTA clusters, 512 CTAs of 1024 threads)
  if (rows >= 32)
    launch_ak<2>(keys, logits, rows, shard_vocab, vocab_offset, st, params);
  else if (rows >= 16)
    launch_ak<4>(keys, logits, rows, shard_vocab, vocab_offset, st, params);
  else
    launch_ak<8>(keys, logits, rows, shard_vocab, vocab_offset, st, params);
}

}  // namespace k
}  // namespace glm
