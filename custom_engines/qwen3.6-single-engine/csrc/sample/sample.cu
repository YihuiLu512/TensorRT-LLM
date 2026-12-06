// Per-request sampling state, penalties, temperature, top-k/top-p, sampling, and MTP rejection verification kernels
// (launched by crates/q36k/src/sample.rs and sample/select.rs; see include/q36k/sample.h).
//
// Semantics for penalty order, Gumbel-max sampling (murmur3 hash), Philox4x32-10 RNG (matching Triton tl.rand), and
// speculative rejection verification adapted from CentML vLLM d48687fdee (vllm/v1/sample/{penalties.py,gumbel.py} and
// vllm/v1/worker/gpu/spec_decode/fused_rejection.py, Apache-2.0).
//
// q36k::sample::verify = 4 launches:
//   1. prep     grid (8192-token chunk, request, row in request), one warp per 1024-token slice, no block barriers.
//               Reads every logits row once, applies penalties and writes either the per 32-token sub-block max and
//               per 512-token group max (1 <= top_k <= 4096), or the per-slice (max, argmax) and, without top-k
//               (T > 0), the slice sum of exp.
//   2. select   grid (request, row), 256 threads.
//               Greedy: argmax.
//               1 <= top_k <= 256 (default parameters): theta = k-th largest group max, rounded down to a bf16
//               bucket; every top-k token has value >= theta (the k groups attaining the k largest maxima hold k
//               distinct tokens >= theta), so the candidates are the tokens >= theta in the sub-blocks whose max >=
//               theta (typically ~k..3k tokens);
//               exact top-k by (value desc, id asc) over them, then top-p and logsumexp.
//               On candidate overflow (ties, flat rows) and for 256 < top_k <= 4096, exact_topk: theta = k-th largest
//               sub-block max (bisection); the tokens > theta lie in < k sub-blocks and are gathered; ties at theta
//               are taken in id order by a chunked block scan (one chunk on flat rows). Top-p over > 256 survivors
//               sums fixed-point masses exactly.
//               No top-k (full vocab, or top-p only): row max and per-slice softmax masses from prep; one inverse-CDF
//               proposal per warp (full vocab: the row's sample; top-p: 4 or 8 proposals, checked by pass 3).
//               top_k > 4096, or > 4096 tokens strictly above theta: one-CTA full-row histogram cut (general_cut).
//               Also the Philox draft acceptance bit of top-k rows.
//   3. pass     persistent grid over a work list appended by select (one counter load per CTA when empty, i.e. on
//               the default path). Items (row, 8192-token chunk): top-p rows: per-slice softmax mass in total and
//               above each proposal key; general_cut rows: Gumbel-max partials over the survivors of the request's
//               final row. Tokens more than 25.82 nat below the row max cannot win (noise in [-2.812, 22.87]).
//   4. finalize grid (request): accepted prefix, final token, outputs, n_commit, output-token bitmap update. A top-p
//               row takes its first proposal whose mass above is < top_p * total (exact rejection sampling); if every
//               proposal fails (probability <= (1-p)^m), further one-CTA rounds propose among the tokens above the
//               highest rejected proposal, which still contain the whole top-p set.
//   Rows without top-k sample every row (x_j) and accept draft d iff x_j == d (same law as Philox acceptance, see
//   sample.h); their cost does not depend on the shape of the logits.
//
// q36k::sample::draft = 2 launches: prep (as above, one row per request) and select_kernel<true>: greedy rows merge the
// slices in one warp; top-k rows (top_k <= 32) take the same candidates as above in two round trips and two block
// barriers (draft_topk), then top-p, draw and law record in one warp; the block path above only on list overflow.
#include <cuda_bf16.h>

#include "../common/pdl.cuh"
#include "../common/ptx.cuh"
#include "q36k/sample.h"

namespace {

constexpr int kMaxRows = Q36K_SAMPLE_MAX_ROWS_PER_REQ;
constexpr int kFastK = Q36K_SAMPLE_FAST_TOP_K;
constexpr int kExactK = Q36K_SAMPLE_EXACT_TOP_K;
constexpr int kChunk = 8192;  // tokens per prep CTA (8 warps x 1 slice) and per pass item
constexpr int kSlice = 1024;  // tokens per prep warp
constexpr int kPrepThreads = 256;
constexpr int kPassThreads = 256;
constexpr int kPassPerSM = 4;  // Rubin: 1024 threads/SM
constexpr int kSub = 32;       // sub-block (submax granularity)
constexpr int kGrp = 512;      // group (gmax granularity) = 16 sub-blocks
constexpr int kSubPerGrp = kGrp / kSub;
constexpr int kSelThreads = 256;
constexpr int kArgmaxMergeThreads = 256;
constexpr int kMaxVocab = 1 << 18;
constexpr int kMaxGrp = kMaxVocab / kGrp;       // 512
constexpr int kMaxSlices = kMaxVocab / kSlice;  // 256
constexpr int kIdBits = 18;
constexpr uint32_t kIdMask = (1u << kIdBits) - 1;
constexpr int kCandCap = 4096;       // candidate keys in shared memory
constexpr int kRankMax = 256;        // candidates sorted by rank counting up to this many, bitonic above
constexpr int kBins = 1024;          // histogram / radix bins
constexpr float kHistScale = 25.6f;  // histogram bins per nat below the row max (last bin: >= 40 nat)
constexpr int kRadixBits = 10;
constexpr int kLevels = 5;  // 50-bit radix keys
constexpr int kRadixCap = 2048;
constexpr float kMassScale = 1099511627776.0f;    // 2^40 fixed-point mass
constexpr float kM31 = 2147483648.0f;             // 2^31 fixed-point mass
constexpr float kGumbelSkip = 25.82f;             // max noise 22.87 - min noise -2.812, rounded up
constexpr int kProp = 8;                          // max top-p proposals per row and round
constexpr int kMaxRounds = 64;                    // max top-p proposal rounds
constexpr uint32_t kOrdNegInf = 0x007FFFFFu;      // ord32(-inf)
constexpr int kDraftK = Q36K_SAMPLE_DRAFT_TOP_K;  // support cap of a sampled draft's law

// Dynamic shared memory layout of select_kernel (the radix fallback reuses it from offset 0).
constexpr size_t kDynCand = 0;                                // uint64 cand[kCandCap]
constexpr size_t kDynHist = kDynCand + size_t(kCandCap) * 8;  // uint32 cnt[kBins], u64 mass[kBins]
constexpr size_t kDynGrp = kDynHist + size_t(kBins) * 12;     // float gm[kMaxGrp], int glist[kMaxGrp]
constexpr size_t kSelDynSmem = kDynGrp + size_t(kMaxGrp) * 8;

static_assert(kExactK <= kCandCap, "exact top-k fits the candidate buffer");
static_assert(kDraftK == 32, "draft sampling: one survivor per lane of one warp");
static_assert(kPrepThreads / 32 == kProp, "finalize: one proposal per warp");
static_assert(kSelDynSmem >= size_t(kBins) * 12 + size_t(kRadixCap) * 16, "radix smem");
// exact_topk: uint32 ord(submax)[nsub] in the cand region during the bisection; int list[< kExactK] from kDynHist.
static_assert(size_t(kCandCap) * 8 >= size_t(kMaxVocab / kSub) * 4, "submax ords fit");
static_assert(kSelDynSmem - kDynHist >= size_t(kExactK) * 4, "sub-block list fits");
// kFast: 1 <= top_k <= kExactK (compact survivors); kAll: full vocab; kTopP: top-p only; kGeneral: full-row cut.
enum Mode : int { kGreedy = 0, kFast = 1, kAll = 2, kGeneral = 3, kTopP = 4 };

struct RowInfo {
  uint64_t thr;    // survivor iff key50 >= thr (kFast: key of the last survivor; kGeneral: cut)
  float lse;       // logsumexp of the survivors (kFast, kGeneral)
  float rowmax;    // max processed logit
  float rowmax_u;  // max penalized logit before temperature (kAll, kTopP)
  int32_t token;   // argmax (ties -> lowest id); -1: not known
  int32_t nsurv;   // kFast: number of compact survivors
  int32_t accept;  // draft verified by this row accepted (Philox; greedy and top-k rows)
  int32_t mode;    // mode actually used (kFast falls back to kGeneral)
  int32_t sample;  // kAll: the row's sample; kAll/kTopP: -1 if the row has no valid token
  int32_t nprop;   // kTopP: proposals in prop[row]
  int32_t qn;      // sampled-draft law used for this row's draft (record count), 0: one-hot
};

struct Params {
  float temp, top_p, pres, rep, inv_rep;
  int top_k, mode;
  uint64_t seed;
  bool use_pen, use_rep;
};

struct Args {
  const __nv_bfloat16* logits;
  int64_t ld;
  int vocab, num_reqs, max_rows, nch, nsl, nsub, ngrp;
  const int32_t* cu_rows;
  const int32_t* req_seq;
  const int32_t* slots;
  const int32_t* kv_lens;
  const int32_t* drafts;
  int64_t ld_drafts;
  int64_t ld_dstep;  // stride between d_j and d_{j+1} of one sequence (verify: 1)
  int draft_pass;    // >= 0: q36k::sample::draft pass i (request r = row r); -1: verify
  q36k_sample_draft_q dq;
  int32_t* draft_out;
  q36k_sample_state st;
  float* wmax;
  int32_t* warg;
  float* wsum;
  float* submax;
  float* gmax;
  RowInfo* rinfo;
  float* surv_val;
  int32_t* surv_id;
  float* pval;  // [row][chunk] Gumbel partials (kGeneral)
  int32_t* pid;
  float* rsum;     // [row][slice][1 + kProp] kTopP masses: total, above proposal i
  uint64_t* prop;  // [row][kProp] kTopP proposal keys (key50 of the penalized logit before temperature)
  int2* work;      // pass work list: (request, row in request), (request, -1): full-row-cut final row
  int32_t* work_count;
  int32_t* gflag;  // [request] full-row-cut request already listed
  int32_t* out_tokens;
  int64_t ld_out;
  int32_t* num_out;
  int32_t* n_commit;
};

struct Req {
  int start, n, slot, seq, pos0;
  int drafts[kMaxRows - 1];
  Params p;
};

// ---- Device helpers -------------------------------------------------------------------------------------------------

// Request metadata (host-written step metadata, per-slot sampling state set when the slot started, drafts written at
// least two launches back) is read with L2 loads: the kernels load it before griddepcontrol.wait (common/pdl.cuh).
__device__ __forceinline__ Params load_params(const q36k_sample_state& st, int slot, int vocab, bool draft) {
  Params p;
  p.temp = fmaxf(__ldcg(st.temperature + slot), 0.0f);
  p.top_k = __ldcg(st.top_k + slot);
  p.top_p = __ldcg(st.top_p + slot);
  p.pres = __ldcg(st.presence_penalty + slot);
  p.rep = __ldcg(st.repetition_penalty + slot);
  p.seed = __ldcg(st.seed + slot);
  p.use_rep = p.rep != 1.0f;
  p.inv_rep = 1.0f / p.rep;
  p.use_pen = p.use_rep || p.pres != 0.0f;
  bool k_on = p.top_k > 0 && p.top_k < vocab;
  if (!k_on && p.top_p <= 0.0f) {  // top-p keeps only the first token: same set as top_k = 1
    p.top_k = 1;
    k_on = true;
  }
  if (!(p.temp > 0.0f))
    p.mode = kGreedy;
  else if (k_on && p.top_k <= kExactK)
    p.mode = kFast;
  else if (k_on)
    p.mode = kGeneral;
  else
    p.mode = p.top_p < 1.0f ? kTopP : kAll;
  // Draft passes: top-k rows draw from the top min(k, kDraftK) of the draft transform; the rest take the argmax of
  // the penalized logits (temperature is monotone).
  if (draft) {
    if (p.mode == kFast || p.mode == kGeneral) {
      p.mode = kFast;
      p.top_k = min(p.top_k, kDraftK);
    } else {
      p.mode = kGreedy;
    }
  }
  return p;
}

__device__ __forceinline__ bool load_req(const Args& a, int r, Req& q) {
  if (a.draft_pass >= 0) {  // one logits row r, drafts d_1..d_i of this step as the history of virtual row i
    q.n = a.draft_pass + 1;
    q.start = r - a.draft_pass;
    q.seq = r;
    q.slot = __ldcg(a.slots + r);
    if (q.slot < 0) return false;
    q.pos0 = __ldcg(a.kv_lens + r) - a.draft_pass;  // kv_lens = positions: pos0 + i = pos_i
  } else {
    q.start = __ldcg(a.cu_rows + r);
    q.n = min(__ldcg(a.cu_rows + r + 1) - q.start, a.max_rows);
    q.seq = a.req_seq ? __ldcg(a.req_seq + r) : r;
    q.slot = __ldcg(a.slots + q.seq);
    if (q.slot < 0 || q.n <= 0) return false;
    q.pos0 = __ldcg(a.kv_lens + q.seq) - q.n;
  }
  for (int j = 0; j < q.n - 1; ++j)
    q.drafts[j] = __ldcg(a.drafts + int64_t(q.seq) * a.ld_drafts + int64_t(j) * a.ld_dstep);
  q.p = load_params(a.st, q.slot, a.vocab, a.draft_pass >= 0);
  return true;
}

// Sampled-draft record (slot, j) of request q: count (0: one-hot) and its id / log q arrays.
__device__ __forceinline__ int draft_rec(const Args& a, const Req& q, int j, const int32_t*& ids, const float*& lq) {
  if (!a.dq.n || j >= a.dq.max_drafts || q.slot >= a.dq.num_slots) return 0;
  const int64_t rec = int64_t(q.slot) * a.dq.max_drafts + j;
  const int n = a.dq.n[rec];
  ids = a.dq.id + rec * kDraftK;
  lq = a.dq.logq + rec * kDraftK;
  return (n > 0 && n <= kDraftK) ? n : 0;
}

// Residual log-weight of a survivor in the support of q: v + log(1 - q/p) with p = exp(v - lse), q = exp(lq);
// -inf if q >= p (normalize(max(0, p - q)) up to the common factor exp(lse)).
__device__ __forceinline__ float resid(float v, float lse, float lq) {
  const float ratio = expf(lq - (v - lse));
  return ratio < 1.0f ? v + log1pf(-ratio) : -INFINITY;
}

// Penalties in vLLM order: repetition (prompt|output), presence (output). NaN stays NaN.
__device__ __forceinline__ float penalize(float x, bool in_out, bool in_prompt, const Params& p) {
  if (p.use_pen) {
    if (p.use_rep) {
      const bool hit = in_out || in_prompt;
      x *= x > 0.0f ? (hit ? p.inv_rep : 1.0f) : (hit ? p.rep : 1.0f);
    }
    x -= p.pres * (in_out ? 1.0f : 0.0f);
  }
  return x;
}
// Temperature (skipped for T in {0, 1}). Monotone, so max(temper(x)) == temper(max(x)).
__device__ __forceinline__ float temper(float x, const Params& p) {
  return (p.temp != 0.0f && p.temp != 1.0f) ? __fdiv_rn(x, p.temp) : x;
}
// Processed logit: penalties, temperature; NaN -> -inf.
__device__ __forceinline__ float process(float x, bool in_out, bool in_prompt, const Params& p) {
  if (!(x == x)) x = -INFINITY;
  return temper(penalize(x, in_out, in_prompt, p), p);
}

__device__ __forceinline__ bool bit_of(const uint32_t* bits, int id) { return (bits[id >> 5] >> (id & 31)) & 1u; }

// Processed logit of one token for row j (drafts d_1..d_j count as output tokens).
__device__ __forceinline__ float process_one(const Args& a, const Req& q, int j, int id) {
  const float x = __bfloat162float(a.logits[int64_t(q.start + j) * a.ld + id]);
  bool in_out = false, in_prompt = false;
  if (q.p.use_pen) {
    in_out = bit_of(a.st.output_bits + int64_t(q.slot) * a.st.bits_stride, id);
    for (int i = 0; i < j; ++i) in_out |= q.drafts[i] == id;
    if (q.p.use_rep) in_prompt = bit_of(a.st.prompt_bits + int64_t(q.slot) * a.st.bits_stride, id);
  }
  return process(x, in_out, in_prompt, q.p);
}

// Penalty bits of the 8 tokens [t0, t0 + 8) for row j: bit e of *out_m / *pr_m.
__device__ __forceinline__ void bits8(const Args& a, const Req& q, int j, int t0, uint32_t& out_m, uint32_t& pr_m) {
  out_m = pr_m = 0;
  if (!q.p.use_pen) return;
  out_m = (a.st.output_bits[int64_t(q.slot) * a.st.bits_stride + (t0 >> 5)] >> (t0 & 31)) & 0xFFu;
  if (q.p.use_rep) pr_m = (a.st.prompt_bits[int64_t(q.slot) * a.st.bits_stride + (t0 >> 5)] >> (t0 & 31)) & 0xFFu;
  for (int i = 0; i < j; ++i) {
    const uint32_t off = uint32_t(q.drafts[i] - t0);
    if (off < 8) out_m |= 1u << off;
  }
}

// Order-preserving uint32 of a float (-0 folded into +0): negatives -> ~b, others -> b | sign bit.
__device__ __forceinline__ uint32_t ord32(float v) {
  const uint32_t b = __float_as_uint(v + 0.0f);
  return b ^ (uint32_t(int32_t(b) >> 31) | 0x80000000u);
}
// 2^x (MUFU.EX2, flush-to-zero; -inf -> 0).
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float unord32(uint32_t o) {
  return __uint_as_float((o & 0x80000000u) ? (o & 0x7fffffffu) : ~o);
}
// 50-bit key: value desc, then id asc (vocab <= 2^18). Every real key is > 0.
__device__ __forceinline__ uint64_t key50(float v, int id) {
  return (uint64_t(ord32(v)) << kIdBits) | uint32_t(kIdMask - uint32_t(id));
}
__device__ __forceinline__ float key_val(uint64_t k) { return unord32(uint32_t(k >> kIdBits)); }
__device__ __forceinline__ int key_id(uint64_t k) { return int(kIdMask - uint32_t(k & kIdMask)); }
__device__ __forceinline__ unsigned long long mass_fp(float v, float rowmax) {
  return __float2ull_rn(__expf(v - rowmax) * kMassScale);
}
__device__ __forceinline__ int hist_bin(float v, float rowmax) {
  const float d = (rowmax - v) * kHistScale;
  return d < float(kBins - 1) ? int(d) : kBins - 1;
}

__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

// Philox4x32-10 on the counter (offset lo, offset hi, c2, c3) with key seed (Triton tl.rand's generator).
__device__ __forceinline__ uint4 philox4(uint64_t seed, int64_t offset, uint32_t c2, uint32_t c3) {
  uint32_t c0 = uint32_t(uint64_t(offset)), c1 = uint32_t(uint64_t(offset) >> 32);
  uint32_t k0 = uint32_t(seed), k1 = uint32_t(seed >> 32);
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    const uint32_t a0 = c0, a2 = c2;
    c0 = __umulhi(0xCD9E8D57u, a2) ^ c1 ^ k0;
    c2 = __umulhi(0xD2511F53u, a0) ^ c3 ^ k1;
    c1 = 0xCD9E8D57u * a2;
    c3 = 0xD2511F53u * a0;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return make_uint4(c0, c1, c2, c3);
}

// Triton tl.rand(seed, offset) with a 64-bit offset (counter (lo, hi, 0, 0)), then vLLM tl_rand32
// includes_zero=False.
__device__ __forceinline__ float philox_uniform(uint64_t seed, int64_t offset) {
  int32_t x = int32_t(philox4(seed, offset, 0, 0).x);
  if (x < 0) x = ~x;
  return fmaxf(float(x) * 4.6566127342e-10f, 4.6566127342e-10f);
}

// Uniform in (0, 1) for top-p proposal w of round c2 >= 1 (stream (seed, offset, c2, w / 4), word w % 4), 24 bits.
__device__ __forceinline__ float prop_uniform(uint64_t seed, int64_t offset, uint32_t c2, int w) {
  const uint4 r = philox4(seed, offset, c2, uint32_t(w >> 2));
  const uint32_t x = (w & 3) == 0 ? r.x : (w & 3) == 1 ? r.y : (w & 3) == 2 ? r.z : r.w;
  return (float(x >> 8) + 0.5f) * 5.9604644775390625e-08f;
}

__device__ __forceinline__ uint32_t rotl32(uint32_t v, int s) { return (v << s) | (v >> (32 - s)); }
__device__ __forceinline__ uint32_t mm_mix(uint32_t h, uint32_t k) {
  k *= 0xCC9E2D51u;
  k = rotl32(k, 15);
  k *= 0x1B873593u;
  h ^= k;
  h = rotl32(h, 13);
  return h * 5u + 0xE6546B64u;
}
__device__ __forceinline__ uint32_t mm_fmix(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return h ^ (h >> 16);
}
// vLLM murmur3_hash32(seed, pos, token): prefix over (seed lo, seed hi, pos lo) is per row.
__device__ __forceinline__ uint32_t mm_prefix(uint64_t seed, int64_t pos) {
  uint32_t h = 0;
  h = mm_mix(h, uint32_t(seed));
  h = mm_mix(h, uint32_t(seed >> 32));
  return mm_mix(h, uint32_t(uint64_t(pos)));
}
// Gumbel noise (vLLM gumbel_noised_logits, fp32 path); range [-2.8116, 22.87].
__device__ __forceinline__ float gumbel(uint32_t prefix, int token) {
  const uint32_t r = mm_fmix(mm_mix(prefix, uint32_t(token)) ^ 16u);
  const float u = float(r >> 16) * 1.52587890625e-05f + (float(r & 0xFFFFu) + 0.5f) * 2.3283064365386963e-10f;
  float l;
  if (u < 0.25f) {
    float p = float(1.0 / 8.0);
    p = fmaf(u, p, float(1.0 / 7.0));
    p = fmaf(u, p, float(1.0 / 6.0));
    p = fmaf(u, p, float(1.0 / 5.0));
    p = fmaf(u, p, float(1.0 / 4.0));
    p = fmaf(u, p, float(1.0 / 3.0));
    p = fmaf(u, p, float(1.0 / 2.0));
    p = fmaf(u, p, 1.0f);
    l = -u * p;
  } else {
    l = logf(fmaxf(1.0f - u, 5.960464477539063e-08f));
  }
  return -logf(-l);
}

__device__ __forceinline__ void warp_argmax(float& v, int& i) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (better(ov, oi, v, i)) {
      v = ov;
      i = oi;
    }
  }
}

// Block argmax (value desc, index asc), result broadcast.
__device__ __forceinline__ void block_argmax(float& v, int& i, float* redv, int* redi) {
  warp_argmax(v, i);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  __syncthreads();
  if (lane == 0) {
    redv[warp] = v;
    redi[warp] = i;
  }
  __syncthreads();
  v = lane < nw ? redv[lane] : -INFINITY;
  i = lane < nw ? redi[lane] : INT_MAX;
  warp_argmax(v, i);
}

__device__ __forceinline__ void unpack8(const uint4& raw, float (&f)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 t = __bfloat1622float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

__device__ __forceinline__ void load8(const __nv_bfloat16* p, float (&f)[8]) {
  unpack8(*reinterpret_cast<const uint4*>(p), f);
}

// The 32 tokens [t0, t0 + 32) of row j (t0 % 32 == 0): raw BF16 (4 x 16-byte loads) and penalty bits. Values are
// unpacked 8 at a time (sub8) to keep register use low.
struct Sub32 {
  uint4 raw[4];
  uint32_t om, pm;
  int ng;  // 8-token groups inside the vocab
};

__device__ __forceinline__ void load_sub(const Args& a, const Req& q, int j, int t0, Sub32& s) {
  const __nv_bfloat16* L = a.logits + int64_t(q.start + j) * a.ld + t0;
  s.ng = min(4, max(0, (a.vocab - t0) / 8));
#pragma unroll
  for (int k = 0; k < 4; ++k)
    if (k < s.ng) s.raw[k] = *reinterpret_cast<const uint4*>(L + 8 * k);
  s.om = s.pm = 0;
  if (q.p.use_pen && s.ng > 0) {
    s.om = a.st.output_bits[int64_t(q.slot) * a.st.bits_stride + (t0 >> 5)];
    if (q.p.use_rep) s.pm = a.st.prompt_bits[int64_t(q.slot) * a.st.bits_stride + (t0 >> 5)];
    for (int i = 0; i < j; ++i) {
      const uint32_t off = uint32_t(q.drafts[i] - t0);
      if (off < 32) s.om |= 1u << off;
    }
  }
}

// Penalized logits (before temperature) of tokens t0 + 8k + [0, 8); NaN and tokens past the vocab -> -inf.
__device__ __forceinline__ void sub8(const Sub32& s, int k, const Params& p, float (&f)[8]) {
  if (k < s.ng) {
    unpack8(s.raw[k], f);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float v = penalize(f[e], (s.om >> (8 * k + e)) & 1u, (s.pm >> (8 * k + e)) & 1u, p);
      f[e] = fmaxf(v, -INFINITY);  // NaN -> -inf
    }
  } else {
#pragma unroll
    for (int e = 0; e < 8; ++e) f[e] = -INFINITY;
  }
}

// ---- 1. prep kernel -------------------------------------------------------------------------------------------------

// grid (vocab chunk, request, row in request): one logits row per CTA; warp w covers the 1024-token slice
// chunk*8 + w, lane l the 32-token sub-block slice*32 + l (4 contiguous 16-byte loads, one penalty-bit word), so
// the sub-block max needs no shuffles. Per token only the penalties and a max (fmaxf drops NaN); temperature is
// applied to maxima only, which is exact because division by T > 0 is monotone.
// PDL rider (common/pdl.cuh): the request metadata, penalty bits and drafts (all at least two launches old; the
// verify call over prompt-finishing rows follows the decode call's finalize, which writes only other slots' bits)
// are loaded before griddepcontrol.wait, so after it only the logits row (one round trip) remains.
//   kFast: submax per sub-block and gmax per 512-token group (16 lanes) only.
//   others: slice max (before temperature) and first argmax; kAll/kTopP also the slice sum of exp((v - max) / T).
[[maybe_unused]]
__global__ void __launch_bounds__(kPrepThreads) prep_kernel(const __grid_constant__ Args a) {
  const bool draft = a.draft_pass >= 0;
  const int r = blockIdx.y, jr = draft ? a.draft_pass : int(blockIdx.z);
  const int start = draft ? r - jr : __ldcg(a.cu_rows + r);
  const int n = draft ? jr + 1 : min(__ldcg(a.cu_rows + r + 1) - start, a.max_rows);
  const int slice = blockIdx.x * (kChunk / kSlice) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const int t0 = slice * kSlice + lane * kSub;
  // warps are independent: a warp past the vocabulary or a row past the request has nothing to do
  const int seq = a.req_seq ? __ldcg(a.req_seq + r) : r;
  const int slot = (jr < n && slice * kSlice < a.vocab) ? __ldcg(a.slots + seq) : -1;
  // Output bits and drafts are loaded alongside the parameters (presence penalty is the common case); the prompt
  // bits (repetition penalty) only when needed.
  uint32_t om = 0, dm = 0, pm = 0;  // dm: drafts d_1..d_jr
  Params p{};
  if (slot >= 0) {
    om = t0 < a.vocab ? __ldcg(a.st.output_bits + int64_t(slot) * a.st.bits_stride + (t0 >> 5)) : 0u;
    for (int i = 0; i < jr; ++i) {
      const uint32_t off = uint32_t(__ldcg(a.drafts + int64_t(seq) * a.ld_drafts + int64_t(i) * a.ld_dstep) - t0);
      if (off < 32) dm |= 1u << off;
    }
    p = load_params(a.st, slot, a.vocab, draft);
    om = p.use_pen ? om | dm : 0u;
    if (p.use_rep && t0 < a.vocab) pm = __ldcg(a.st.prompt_bits + int64_t(slot) * a.st.bits_stride + (t0 >> 5));
  }
  q36k::pdl_wait_trigger();
  if ((blockIdx.x | blockIdx.y | blockIdx.z | threadIdx.x) == 0) *a.work_count = 0;  // pass work list of this call
  if ((blockIdx.x | blockIdx.z | threadIdx.x) == 0) a.gflag[blockIdx.y] = 0;
  if (slot < 0) return;
  const int row = start + jr;
  uint4 raw[4];
  const __nv_bfloat16* L = a.logits + int64_t(row) * a.ld + t0;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    if (t0 + 8 * j < a.vocab) raw[j] = __ldcs(reinterpret_cast<const uint4*>(L + 8 * j));
  float x[32];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (t0 + 8 * j < a.vocab) {
      float f[8];
      unpack8(raw[j], f);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[8 * j + e] = penalize(f[e], (om >> (8 * j + e)) & 1u, (pm >> (8 * j + e)) & 1u, p);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) x[8 * j + e] = -INFINITY;
    }
  }
  float sm = -INFINITY;
#pragma unroll
  for (int e = 0; e < 32; ++e) sm = fmaxf(sm, x[e]);
  if (p.mode == kFast) {
    if (t0 < a.vocab) a.submax[int64_t(row) * a.nsub + (t0 >> 5)] = temper(sm, p);
    float g = sm;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) g = fmaxf(g, __shfl_xor_sync(0xffffffffu, g, o));
    if ((lane & 15) == 0 && t0 < a.vocab) a.gmax[int64_t(row) * a.ngrp + t0 / kGrp] = temper(g, p);
    return;
  }
  const float w = q36k::warp_max(sm);
  int arg = INT_MAX;
  if (sm == w) {
#pragma unroll
    for (int e = 31; e >= 0; --e)
      if (x[e] == w) arg = t0 + e;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) arg = min(arg, __shfl_xor_sync(0xffffffffu, arg, o));
  if (lane == 0) {
    a.wmax[int64_t(row) * a.nsl + slice] = w;
    a.warg[int64_t(row) * a.nsl + slice] = arg;
  }
  if (p.mode == kAll || p.mode == kTopP) {
    // sum exp((v - w) / T) = 2^(v * c - w * c), c = log2(e) / T; NaN -> -inf -> 0
    const float c = (p.temp != 1.0f ? 1.0f / p.temp : 1.0f) * 1.4426950408889634f, off = -w * c;
    float s = 0.0f;
    if (w > -INFINITY) {
#pragma unroll
      for (int e = 0; e < 32; ++e) s += ex2(fmaf(fmaxf(x[e], -INFINITY), c, off));
    }
    s = q36k::warp_sum(s);
    if (lane == 0) a.wsum[int64_t(row) * a.nsl + slice] = s;
  }
}

// ---- 2. select kernel -----------------------------------------------------------------------------------------------

struct SelShared {
  float redv[kSelThreads / 32];
  int redi[kSelThreads / 32];
  int part[2][kSelThreads / 32];
  unsigned long long partl[kSelThreads / 32];
  unsigned long long partl2[2][kSelThreads / 32];
  uint64_t cut;
  uint64_t sorted[kFastK];
  int count, ngroups, nsubs, sel_bin, i0;
  float theta, f0, f1;
  unsigned long long above_cnt, above_mass, bin_mass, total_mass;
};

__device__ void bitonic_sort_desc(uint64_t* keys, int n) {
  for (int k = 2; k <= n; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int ixj = i ^ j;
        if (ixj > i) {
          const uint64_t x = keys[i], y = keys[ixj];
          const bool desc = (i & k) == 0;
          if (desc ? (x < y) : (x > y)) {
            keys[i] = y;
            keys[ixj] = x;
          }
        }
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ int pow2_ceil(int n) {
  int p = 1;
  while (p < n) p <<= 1;
  return p;
}

// Sort n distinct keys of cand[] descending in place (n <= kCandCap). Callers synchronize before.
__device__ void sort_cand(uint64_t* cand, int n, SelShared& sh) {
  if (n <= 1) return;
  if (n <= kRankMax) {
    // rank counting: keys are distinct, rank = #larger keys; write through registers (<= 2 per thread)
    uint64_t mine[kRankMax / kSelThreads];
    int rank[kRankMax / kSelThreads];
#pragma unroll
    for (int t = 0; t < kRankMax / kSelThreads; ++t) {
      const int i = threadIdx.x + t * kSelThreads;
      rank[t] = -1;
      if (i < n) {
        const uint64_t k = cand[i];
        int r = 0;
        for (int l = 0; l < n; ++l) r += cand[l] > k;
        mine[t] = k;
        rank[t] = r;
      }
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < kRankMax / kSelThreads; ++t)
      if (rank[t] >= 0) cand[rank[t]] = mine[t];
    __syncthreads();
    (void)sh;
    return;
  }
  const int p = pow2_ceil(n);
  for (int i = n + threadIdx.x; i < p; i += blockDim.x) cand[i] = 0;
  __syncthreads();
  bitonic_sort_desc(cand, p);
}

// Warp 0: first index i < n with base + sum_{l<=i} mass(cand[l]) >= target (n-1 if none); writes sh.i0 and the
// inclusive mass at i to sh.bin_mass. target < 0 means "inclusive mass through index n-1".
__device__ void warp_mass_cross(const uint64_t* cand, int n, double base, double target, float rowmax, SelShared& sh) {
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x, per = (n + 31) / 32;
  const int b = min(lane * per, n), e = min(b + per, n);
  unsigned long long ls = 0;
  for (int i = b; i < e; ++i) ls += mass_fp(key_val(cand[i]), rowmax);
  unsigned long long incl = ls;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned long long t = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += t;
  }
  unsigned long long run = incl - ls;
  int hit = -1;
  unsigned long long hit_m = 0;
  if (target >= 0.0) {
    for (int i = b; i < e && hit < 0; ++i) {
      run += mass_fp(key_val(cand[i]), rowmax);
      if (base + double(run) >= target) {
        hit = i;
        hit_m = run;
      }
    }
  }
  const unsigned hits = __ballot_sync(0xffffffffu, hit >= 0);
  const unsigned long long total = __shfl_sync(0xffffffffu, incl, 31);
  if (hits) {
    if (lane == __ffs(hits) - 1) {
      sh.i0 = hit;
      sh.bin_mass = hit_m;
    }
  } else if (lane == 0) {
    sh.i0 = n - 1;
    sh.bin_mass = total;
  }
}

// Warp 0: walk bins in value order (radix: descending index; histogram: ascending index) and pick the first
// non-empty bin where the cumulative weight (count or fixed-point mass) reaches target; none -> the last non-empty
// bin. Bins after `lim` (walk order) are excluded; bin `lim` uses lim_cnt/lim_mass. frac_of_total: target *= total
// mass of the (limited) set. Results: sh.sel_bin (-1: empty), sh.above_cnt/above_mass (bins before it),
// sh.bin_mass, sh.total_mass.
__device__ void bin_scan(const uint32_t* cnt, const unsigned long long* mass, bool desc_index, bool mass_mode,
                         double target, bool frac_of_total, unsigned long long acc_cnt, unsigned long long acc_mass,
                         int lim, uint32_t lim_cnt, unsigned long long lim_mass, SelShared& sh) {
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
  auto bin_at = [&](int pos) { return desc_index ? kBins - 1 - pos : pos; };
  auto get = [&](int pos, uint32_t& c, unsigned long long& m) {
    if (lim >= 0 && pos > lim) {
      c = 0;
      m = 0;
      return;
    }
    if (pos == lim) {
      c = lim_cnt;
      m = lim_mass;
      return;
    }
    c = cnt[bin_at(pos)];
    m = mass[bin_at(pos)];
  };
  unsigned long long lc = 0, lm = 0;
  for (int b = 0; b < 32; ++b) {
    uint32_t c;
    unsigned long long m;
    get(lane * 32 + b, c, m);
    lc += c;
    lm += m;
  }
  unsigned long long ec = lc, em = lm;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned long long tc = __shfl_up_sync(0xffffffffu, ec, o);
    const unsigned long long tm = __shfl_up_sync(0xffffffffu, em, o);
    if (lane >= o) {
      ec += tc;
      em += tm;
    }
  }
  const unsigned long long tot_m = __shfl_sync(0xffffffffu, em, 31);
  ec -= lc;
  em -= lm;
  if (frac_of_total) target *= double(tot_m);
  int hit = -1, last = -1;
  unsigned long long hc = 0, hm = 0, hb = 0, lastc = 0, lastm = 0, lastb = 0;
  unsigned long long rc = ec, rm = em;
  for (int b = 0; b < 32; ++b) {
    uint32_t c;
    unsigned long long m;
    get(lane * 32 + b, c, m);
    if (c > 0) {
      const double w = mass_mode ? double(acc_mass + rm + m) : double(acc_cnt + rc + c);
      if (hit < 0 && w >= target) {
        hit = lane * 32 + b;
        hc = rc;
        hm = rm;
        hb = m;
      }
      last = lane * 32 + b;
      lastc = rc;
      lastm = rm;
      lastb = m;
    }
    rc += c;
    rm += m;
  }
  const unsigned hit_lanes = __ballot_sync(0xffffffffu, hit >= 0);
  const unsigned any_lanes = __ballot_sync(0xffffffffu, last >= 0);
  int src;
  if (hit_lanes)
    src = __ffs(hit_lanes) - 1;
  else
    src = any_lanes ? 31 - __clz(any_lanes) : -1;
  if (src < 0) {
    if (lane == 0) {
      sh.sel_bin = -1;
      sh.total_mass = tot_m;
    }
    return;
  }
  if (lane == src) {
    const bool h = hit_lanes != 0;
    sh.sel_bin = bin_at(h ? hit : last);
    sh.i0 = h ? hit : last;  // walk position
    sh.above_cnt = h ? hc : lastc;
    sh.above_mass = h ? hm : lastm;
    sh.bin_mass = h ? hb : lastb;
    sh.total_mass = tot_m;
  }
}

// Warp-aggregated histogram update: one atomic pair per distinct bin per warp.
__device__ __forceinline__ void hist_add(uint32_t* cnt, unsigned long long* mass, int bin, unsigned long long m) {
  const unsigned grp = __match_any_sync(__activemask(), bin);
  const uint32_t shi = __reduce_add_sync(grp, uint32_t(m >> 20));
  const uint32_t slo = __reduce_add_sync(grp, uint32_t(m & 0xFFFFFu));
  if ((threadIdx.x & 31) == __ffs(grp) - 1) {
    atomicAdd(&cnt[bin], uint32_t(__popc(grp)));
    atomicAdd(&mass[bin], (static_cast<unsigned long long>(shi) << 20) + slo);
  }
}

struct Cut {
  uint64_t key;                // survivors: key50 >= key; ~0 if the set is empty
  unsigned long long mass_ge;  // fixed-point mass of keys >= cut
};

// Visit every valid processed element (value, id) of row j. Block-strided over 8-token vectors.
template <typename F>
__device__ __forceinline__ void for_each_row_elem(const Args& a, const Req& q, int j, F&& f) {
  const __nv_bfloat16* L = a.logits + int64_t(q.start + j) * a.ld;
  for (int vi = threadIdx.x; vi < a.vocab / 8; vi += blockDim.x) {
    const int t0 = vi * 8;
    float x[8];
    load8(L + t0, x);
    uint32_t om, pm;
    bits8(a, q, j, t0, om, pm);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float v = process(x[e], (om >> e) & 1u, (pm >> e) & 1u, q.p);
      if (v != -INFINITY) f(v, t0 + e);
    }
  }
}

// Visit every valid penalized (not yet temperature-scaled) element (value, id) of row j; each thread takes whole
// 32-token sub-blocks (4 contiguous 16-byte loads, one penalty-bit word).
template <typename F>
__device__ __forceinline__ void for_each_row_raw(const Args& a, const Req& q, int j, F&& f) {
  const __nv_bfloat16* L = a.logits + int64_t(q.start + j) * a.ld;
  uint32_t dm = 0;
  for (int s = threadIdx.x; s < a.nsub; s += blockDim.x) {
    const int t0 = s * kSub;
    uint4 raw[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (t0 + 8 * k < a.vocab) raw[k] = *reinterpret_cast<const uint4*>(L + t0 + 8 * k);
    uint32_t om = 0, pm = 0;
    if (q.p.use_pen) {
      om = a.st.output_bits[int64_t(q.slot) * a.st.bits_stride + s];
      if (q.p.use_rep) pm = a.st.prompt_bits[int64_t(q.slot) * a.st.bits_stride + s];
      dm = 0;
      for (int i = 0; i < j; ++i) {
        const uint32_t off = uint32_t(q.drafts[i] - t0);
        if (off < 32) dm |= 1u << off;
      }
      om |= dm;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (t0 + 8 * k >= a.vocab) break;
      float x[8];
      unpack8(raw[k], x);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int b = 8 * k + e;
        const float v = penalize(x[e], (om >> b) & 1u, (pm >> b) & 1u, q.p);
        if (v == v && v != -INFINITY) f(v, t0 + b);
      }
    }
  }
}

// Histogram coordinates use v * (1/T) (cheaper than the exact division of the keys); bins only need to be a
// monotone function of the value, identical in the histogram and compaction passes.
__device__ __forceinline__ float inv_temp(const Params& p) {
  return (p.temp != 0.0f && p.temp != 1.0f) ? 1.0f / p.temp : 1.0f;
}

// Exact cut on the 50-bit key order restricted to key >= restrict_key (rare fallback; one global pass per 10-bit
// digit until the bucket fits kRadixCap, then shared-memory passes):
//   count mode: the target-th largest key (all if fewer); mass mode: first key whose inclusive cumulative mass
//   reaches target_frac * total (>= 1 key).
__device__ Cut radix_cut(const Args& a, const Req& q, int j, uint64_t restrict_key, bool mass_mode, double target,
                         float rowmax, SelShared& sh, uint8_t* dyn) {
  uint32_t* cnt = reinterpret_cast<uint32_t*>(dyn);
  unsigned long long* mass = reinterpret_cast<unsigned long long*>(dyn + kBins * 4);
  uint64_t* ckey = reinterpret_cast<uint64_t*>(dyn + kBins * 12);
  unsigned long long* cmass = reinterpret_cast<unsigned long long*>(dyn + kBins * 12 + kRadixCap * 8);
  uint64_t prefix = 0;
  unsigned long long acc_cnt = 0, acc_mass = 0, sel_cnt = 0;
  bool compacted = false;
  for (int level = 0; level < kLevels; ++level) {
    const int shift = (kLevels - 1 - level) * kRadixBits;
    const uint64_t hmask = level == 0 ? 0 : ~((uint64_t(1) << (shift + kRadixBits)) - 1);
    const bool compact_now = !compacted && level > 0 && sel_cnt <= kRadixCap;
    __syncthreads();
    for (int i = threadIdx.x; i < kBins; i += blockDim.x) {
      cnt[i] = 0;
      mass[i] = 0;
    }
    if (threadIdx.x == 0 && compact_now) sh.count = 0;
    __syncthreads();
    if (!compacted) {
      for_each_row_elem(a, q, j, [&](float v, int id) {
        const uint64_t key = key50(v, id);
        if (key < restrict_key || (key & hmask) != (prefix & hmask)) return;
        const unsigned long long m = mass_fp(v, rowmax);
        if (compact_now) {
          const int pos = atomicAdd(&sh.count, 1);
          ckey[pos] = key;
          cmass[pos] = m;
        }
        hist_add(cnt, mass, int((key >> shift) & (kBins - 1)), m);
      });
    } else {
      for (int i = threadIdx.x; i < sh.count; i += blockDim.x) {
        const uint64_t key = ckey[i];
        if ((key & hmask) != (prefix & hmask)) continue;
        hist_add(cnt, mass, int((key >> shift) & (kBins - 1)), cmass[i]);
      }
    }
    __syncthreads();
    if (compact_now) compacted = true;
    bin_scan(cnt, mass, true, mass_mode, target, mass_mode && level == 0, acc_cnt, acc_mass, -1, 0, 0, sh);
    __syncthreads();
    const int sb = sh.sel_bin;
    if (sb < 0) return Cut{~uint64_t(0), 0ull};
    if (mass_mode && level == 0) target *= double(sh.total_mass);
    acc_cnt += sh.above_cnt;
    acc_mass += sh.above_mass;
    sel_cnt = cnt[sb];
    prefix |= uint64_t(sb) << shift;
  }
  __syncthreads();
  return Cut{prefix, acc_mass + sh.bin_mass};
}

// Compact the tokens of histogram bin `bin` (exact keys) into cand[]; returns count (block-uniform).
__device__ int compact_bin(const Args& a, const Req& q, int j, int bin, float rowmax, uint64_t* cand, SelShared& sh) {
  __syncthreads();
  if (threadIdx.x == 0) sh.count = 0;
  __syncthreads();
  const float it = inv_temp(q.p);
  for_each_row_raw(a, q, j, [&](float v, int id) {
    if (hist_bin(v * it, rowmax) != bin) return;
    const int pos = atomicAdd(&sh.count, 1);
    if (pos < kCandCap) cand[pos] = key50(temper(v, q.p), id);
  });
  __syncthreads();
  return sh.count;
}

// top-k (k_on) then top-p (p_on) cut over the full row. Returns the cut key and the fixed-point survivor mass.
__device__ __noinline__ Cut general_cut(const Args& a, const Req& q, int j, bool k_on, int k, bool p_on, float top_p,
                                        float rowmax, SelShared& sh, uint8_t* dyn) {
  uint64_t* cand = reinterpret_cast<uint64_t*>(dyn + kDynCand);
  uint32_t* cnt = reinterpret_cast<uint32_t*>(dyn + kDynHist);
  unsigned long long* mass = reinterpret_cast<unsigned long long*>(dyn + kDynHist + kBins * 4);
  // 64-bit shared atomics are CAS loops on this GPU: accumulate the 2^40 fixed-point mass as three 14-bit parts in
  // u32 bins (no overflow for <= 2^18 tokens), then combine. Uses the hist + group regions (16 KB).
  uint32_t* part = reinterpret_cast<uint32_t*>(dyn + kDynHist + kBins * 4);  // [3][kBins]
  static_assert(kDynGrp + size_t(kMaxGrp) * 8 >= kDynHist + size_t(kBins) * 16, "hist parts fit");
  __syncthreads();
  for (int i = threadIdx.x; i < 4 * kBins; i += blockDim.x) cnt[i] = 0;
  __syncthreads();
  const float it = inv_temp(q.p);
  for_each_row_raw(a, q, j, [&](float v, int) {
    const float vt = v * it;
    const int b = hist_bin(vt, rowmax);
    const unsigned long long m = mass_fp(vt, rowmax);
    atomicAdd(&cnt[b], 1u);
    atomicAdd(&part[b], uint32_t(m & 0x3FFFu));
    atomicAdd(&part[kBins + b], uint32_t((m >> 14) & 0x3FFFu));
    atomicAdd(&part[2 * kBins + b], uint32_t(m >> 28));
  });
  __syncthreads();
  {
    constexpr int kPerT = kBins / kSelThreads;
    unsigned long long mv[kPerT];
#pragma unroll
    for (int t = 0; t < kPerT; ++t) {
      const int b = threadIdx.x + t * kSelThreads;
      mv[t] = part[b] + (static_cast<unsigned long long>(part[kBins + b]) << 14) +
              (static_cast<unsigned long long>(part[2 * kBins + b]) << 28);
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < kPerT; ++t) mass[threadIdx.x + t * kSelThreads] = mv[t];
    __syncthreads();
  }
  // --- top-k
  uint64_t thr = 0;  // 0: every valid token
  int bk = -1, idx_k = -1, cand_bin = -1, cand_n = 0;
  unsigned long long zk, bk_mass = 0;
  bin_scan(cnt, mass, false, false, double(k_on ? k : 0x7fffffff), false, 0, 0, -1, 0, 0, sh);
  __syncthreads();
  if (sh.sel_bin < 0) return Cut{~uint64_t(0), 0ull};  // no valid token
  zk = sh.total_mass;
  const unsigned long long tot_cnt_before = sh.above_cnt;
  if (k_on && tot_cnt_before + cnt[sh.sel_bin] >= unsigned(k)) {
    bk = sh.sel_bin;
    const unsigned long long above_m = sh.above_mass;
    const int need = k - int(tot_cnt_before);  // 1..cnt[bk]
    if (cnt[bk] > kCandCap) {
      const Cut ck = radix_cut(a, q, j, 0, false, double(k), rowmax, sh, dyn);
      if (!p_on) return ck;
      return radix_cut(a, q, j, ck.key, true, double(top_p), rowmax, sh, dyn);
    }
    cand_n = compact_bin(a, q, j, bk, rowmax, cand, sh);
    sort_cand(cand, cand_n, sh);
    cand_bin = bk;
    idx_k = need - 1;
    thr = cand[idx_k];
    warp_mass_cross(cand, idx_k + 1, 0.0, -1.0, rowmax, sh);
    __syncthreads();
    bk_mass = sh.bin_mass;
    zk = above_m + bk_mass;
  }
  if (!p_on) return Cut{thr, zk};
  // --- top-p over keys >= thr
  bin_scan(cnt, mass, false, true, double(top_p) * double(zk), false, 0, 0, bk, bk >= 0 ? idx_k + 1 : 0, bk_mass, sh);
  __syncthreads();
  const int bp = sh.sel_bin;
  const unsigned long long above_mp = sh.above_mass;
  int lim_n;
  if (bp == cand_bin) {
    lim_n = idx_k + 1;
  } else {
    if (cnt[bp] > kCandCap) return radix_cut(a, q, j, thr, true, double(top_p), rowmax, sh, dyn);
    cand_n = compact_bin(a, q, j, bp, rowmax, cand, sh);
    sort_cand(cand, cand_n, sh);
    lim_n = cand_n;
  }
  warp_mass_cross(cand, lim_n, double(above_mp), double(top_p) * double(zk), rowmax, sh);
  __syncthreads();
  return Cut{cand[sh.i0], above_mp + sh.bin_mass};
}

// Fast path (1 <= top_k <= 256). Fills sh.sorted[0..nv) with the top-k keys; false on candidate overflow.
__device__ bool fast_topk(const Args& a, const Req& q, int j, SelShared& sh, uint8_t* dyn, int& nv) {
  const int row = q.start + j, k = q.p.top_k;
  uint64_t* cand = reinterpret_cast<uint64_t*>(dyn + kDynCand);
  float* gm = reinterpret_cast<float*>(dyn + kDynGrp);
  int* glist = reinterpret_cast<int*>(dyn + kDynGrp + kMaxGrp * 4);
  for (int i = threadIdx.x; i < a.ngrp; i += blockDim.x) gm[i] = a.gmax[int64_t(row) * a.ngrp + i];
  if (threadIdx.x == 0) {
    sh.theta = -INFINITY;
    sh.count = 0;
    sh.ngroups = 0;
    sh.nsubs = 0;
  }
  __syncthreads();
  // theta = the k-th largest group max rounded down to its upper 16 order bits (a bf16-precision bucket): still <= the
  // k-th largest token value, so the candidate set below keeps every top-k token (it only gains the tokens of the
  // bucket under the exact k-th group max). Warp 0 bisects 2 bits per step with the three counts packed into one
  // 32-bit warp reduction (each count <= 512).
  if (k < a.ngrp && threadIdx.x < 32) {
    uint32_t h[kMaxGrp / 32];
#pragma unroll
    for (int t = 0; t < kMaxGrp / 32; ++t) {
      const int i = threadIdx.x + 32 * t;
      h[t] = i < a.ngrp ? ord32(gm[i]) >> 16 : 0u;
    }
    uint32_t thr = 0;
#pragma unroll
    for (int b = 14; b >= 0; b -= 2) {
      const uint32_t c1 = thr | (1u << b), c2 = thr | (2u << b), c3 = thr | (3u << b);
      uint32_t n[4] = {0u, 0u, 0u, 0u};
#pragma unroll
      for (int t = 0; t < kMaxGrp / 32; ++t)
        n[t & 3] += uint32_t(h[t] >= c1) | (uint32_t(h[t] >= c2) << 10) | (uint32_t(h[t] >= c3) << 20);
      const uint32_t s = __reduce_add_sync(0xffffffffu, (n[0] + n[1]) + (n[2] + n[3]));
      const int s1 = int(s & 1023u), s2 = int((s >> 10) & 1023u), s3 = int(s >> 20);
      thr = s3 >= k ? c3 : s2 >= k ? c2 : s1 >= k ? c1 : thr;
    }
    if (threadIdx.x == 0) sh.theta = (thr << 16) <= kOrdNegInf ? -INFINITY : unord32(thr << 16);
  }
  __syncthreads();
  const float theta = sh.theta;
  for (int i = threadIdx.x; i < a.ngrp; i += blockDim.x)
    if (gm[i] >= theta && gm[i] > -INFINITY) glist[atomicAdd(&sh.ngroups, 1)] = i;
  __syncthreads();
  // Sub-blocks of the selected groups with max >= theta (one level of loads), into slist (hist region).
  int* slist = reinterpret_cast<int*>(dyn + kDynHist);
  constexpr int kSubCap = kBins * 12 / 4;
  const int ng = sh.ngroups;
  if (ng * kSubPerGrp > kSubCap) return false;  // ties / flat rows: exact_topk scans the sub-block maxima instead
  for (int i = threadIdx.x; i < ng * kSubPerGrp; i += blockDim.x) {
    const int s = glist[i / kSubPerGrp] * kSubPerGrp + i % kSubPerGrp;
    if (s < a.nsub) {
      const float sm = a.submax[int64_t(row) * a.nsub + s];
      if (sm >= theta && sm > -INFINITY) {
        const int pos = atomicAdd(&sh.nsubs, 1);
        if (pos < kSubCap) slist[pos] = s;
      }
    }
  }
  __syncthreads();
  const int ns = sh.nsubs;
  if (ns > kSubCap) return false;
  // Their tokens >= theta (one level of loads: 4 tokens per thread in flight).
  const __nv_bfloat16* L = a.logits + int64_t(row) * a.ld;
  const uint32_t* obits = a.st.output_bits + int64_t(q.slot) * a.st.bits_stride;
  const uint32_t* pbits = a.st.prompt_bits + int64_t(q.slot) * a.st.bits_stride;
  for (int base = 0; base < ns * kSub; base += 4 * kSelThreads) {
    int id[4];
    float x[4];
    uint32_t ow[4], pw[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int i = base + t * kSelThreads + threadIdx.x;
      id[t] = i < ns * kSub ? slist[i / kSub] * kSub + i % kSub : a.vocab;
      const bool in = id[t] < a.vocab;
      x[t] = in ? __bfloat162float(L[id[t]]) : -INFINITY;
      ow[t] = in && q.p.use_pen ? obits[id[t] >> 5] : 0u;
      pw[t] = in && q.p.use_rep ? pbits[id[t] >> 5] : 0u;
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (id[t] >= a.vocab) continue;
      bool in_out = (ow[t] >> (id[t] & 31)) & 1u;
      for (int d = 0; d < j; ++d) in_out |= q.drafts[d] == id[t];
      const float v = process(x[t], in_out, (pw[t] >> (id[t] & 31)) & 1u, q.p);
      if (v >= theta && v > -INFINITY) {
        const int pos = atomicAdd(&sh.count, 1);
        if (pos < kCandCap) cand[pos] = key50(v, id[t]);
      }
    }
  }
  __syncthreads();
  const int n = sh.count;
  if (n > kCandCap) return false;
  sort_cand(cand, n, sh);
  nv = min(k, n);
  for (int i = threadIdx.x; i < nv; i += blockDim.x) sh.sorted[i] = cand[i];
  __syncthreads();
  return true;
}

// Top-p + logsumexp over sh.sorted[0..nv) (warp 0, float32 like vLLM). Writes sh.i0 = keep, sh.f0 = lse.
// Draft rows (nv <= kDraftK = 32) take one survivor per lane: the same cut (keep the shortest prefix whose cumulative
// probability reaches top_p) with the sums in warp-scan order, a third of the dependent steps of the general loop.
__device__ void fast_topp(int nv, float top_p, SelShared& sh, bool draft) {
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
  const float vmax = nv > 0 ? key_val(sh.sorted[0]) : -INFINITY;
  if (draft && nv <= 32) {
    const float e = lane < nv ? __expf(key_val(sh.sorted[lane]) - vmax) : 0.0f;
    const float z = q36k::warp_sum(e);
    int keep = nv;
    if (top_p < 1.0f && nv > 0) {
      float incl = e / z;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float t = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += t;
      }
      keep = min(__popc(__ballot_sync(0xffffffffu, lane < nv - 1 && incl < top_p)) + 1, nv);
    }
    const float ks = q36k::warp_sum(lane < keep ? e : 0.0f);
    if (lane == 0) {
      sh.i0 = keep;
      sh.f0 = keep > 0 ? vmax + logf(ks) : -INFINITY;
    }
    return;
  }
  constexpr int kPer = kFastK / 32;
  float e[kPer];
  float ls = 0.0f;
#pragma unroll
  for (int t = 0; t < kPer; ++t) {
    const int i = lane * kPer + t;
    e[t] = i < nv ? __expf(key_val(sh.sorted[i]) - vmax) : 0.0f;
    ls += e[t];
  }
  const float z = q36k::warp_sum(ls);
  int keep = nv;
  if (top_p < 1.0f && nv > 0) {
    float lp = 0.0f;
#pragma unroll
    for (int t = 0; t < kPer; ++t) lp += e[t] / z;
    float incl = lp;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float t = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += t;
    }
    float cum = incl - lp;
    int below = 0;
#pragma unroll
    for (int t = 0; t < kPer; ++t) {
      cum += e[t] / z;
      below += (lane * kPer + t < nv - 1 && cum < top_p) ? 1 : 0;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) below += __shfl_xor_sync(0xffffffffu, below, o);
    keep = min(below + 1, nv);
  }
  float ks = 0.0f;
#pragma unroll
  for (int t = 0; t < kPer; ++t) ks += (lane * kPer + t < keep) ? e[t] : 0.0f;
  ks = q36k::warp_sum(ks);
  if (lane == 0) {
    sh.i0 = keep;
    sh.f0 = keep > 0 ? vmax + logf(ks) : -INFINITY;
  }
}

// Block scans / reductions over kSelThreads threads (every thread calls; results broadcast).
__device__ __forceinline__ int block_excl_scan(int v, int* part, int& total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += t;
  }
  __syncthreads();
  if (lane == 31) part[warp] = incl;
  __syncthreads();
  int base = 0, tot = 0;
#pragma unroll
  for (int w = 0; w < kSelThreads / 32; ++w) {
    const int pv = part[w];
    base += w < warp ? pv : 0;
    tot += pv;
  }
  total = tot;
  return base + incl - v;
}

__device__ __forceinline__ unsigned long long block_excl_scan64(unsigned long long v, unsigned long long* part,
                                                                unsigned long long& total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  unsigned long long incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned long long t = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += t;
  }
  __syncthreads();
  if (lane == 31) part[warp] = incl;
  __syncthreads();
  unsigned long long base = 0, tot = 0;
#pragma unroll
  for (int w = 0; w < kSelThreads / 32; ++w) {
    const unsigned long long pv = part[w];
    base += w < warp ? pv : 0;
    tot += pv;
  }
  total = tot;
  return base + incl - v;
}

// Block min / max of keys[0..n) with key >= floor (lo > hi if none).
__device__ void block_minmax64(const uint64_t* keys, int n, uint64_t floor, SelShared& sh, uint64_t& lo, uint64_t& hi) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  unsigned long long l = ~0ull, h = 0;
  for (int i = threadIdx.x; i < n; i += kSelThreads) {
    const unsigned long long key = keys[i];
    if (key >= floor) {
      l = min(l, key);
      h = max(h, key);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    l = min(l, __shfl_xor_sync(0xffffffffu, l, o));
    h = max(h, __shfl_xor_sync(0xffffffffu, h, o));
  }
  __syncthreads();
  if (lane == 0) {
    sh.partl2[0][warp] = l;
    sh.partl2[1][warp] = h;
  }
  __syncthreads();
  l = ~0ull;
  h = 0;
#pragma unroll
  for (int w = 0; w < kSelThreads / 32; ++w) {
    l = min(l, sh.partl2[0][w]);
    h = max(h, sh.partl2[1][w]);
  }
  __syncthreads();
  lo = l;
  hi = h;
}

// Fixed-point mass of a key: round(2^31 exp(v - vmax)) (<= 2^31; exact integer sums).
__device__ __forceinline__ uint32_t mass31(uint64_t key, float vmax) {
  return __float2uint_rn(__expf(key_val(key) - vmax) * kM31);
}

// Largest t in [lo, hi] with w(t) >= target, where w(t) = number (kMass: sum of mass31) of keys[i] >= t with
// keys[i] >= floor, i < n, and w(lo) >= target. Radix select over 8-bit digits below the common prefix of lo and hi
// (<= 7 rounds for 50-bit keys, 4 for 32-bit), digit histograms per warp in smem bins[8][512] (16 KB; masses as two
// u32 halves). Since w only changes at key values, t is one of the keys.
template <typename T, bool kMass>
__device__ T radix_select(const T* keys, int n, T lo, T hi, T floor, unsigned long long target, float vmax,
                          uint32_t* bins, SelShared& sh) {
  constexpr int kW = kSelThreads / 32;
  if (lo >= hi) return lo;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int top = 64 - __clzll(static_cast<unsigned long long>(lo ^ hi));  // low bits to resolve
  unsigned long long prefix = static_cast<unsigned long long>(hi) & ~((1ull << top) - 1), acc = 0;
  uint32_t* wb = bins + warp * 512;
  for (int sb = (top - 1) / 8 * 8; sb >= 0; sb -= 8) {
    for (int i = threadIdx.x; i < kW * 512; i += kSelThreads) bins[i] = 0;
    __syncthreads();
    const unsigned long long hmask = ~((256ull << sb) - 1);
#pragma unroll 4
    for (int i = threadIdx.x; i < n; i += kSelThreads) {
      const unsigned long long key = static_cast<unsigned long long>(keys[i]);
      if (key >= static_cast<unsigned long long>(floor) && (key & hmask) == (prefix & hmask)) {
        const int dg = int((key >> sb) & 255);
        if (kMass) {
          const uint32_t m = mass31(key, vmax);
          atomicAdd(&wb[dg], m & 0xFFFFu);
          atomicAdd(&wb[256 + dg], m >> 16);
        } else {
          atomicAdd(&wb[dg], 1u);
        }
      }
    }
    __syncthreads();
    if (warp == 0) {
      // lane l owns digits [8l, 8l + 8): the largest digit D with acc + w(digits >= D) >= target
      unsigned long long v[8], s = 0;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int dg = 8 * lane + u;
        uint32_t c = 0, chi = 0;
#pragma unroll
        for (int w = 0; w < kW; ++w) {
          c += bins[w * 512 + dg];
          if (kMass) chi += bins[w * 512 + 256 + dg];
        }
        v[u] = kMass ? c + (static_cast<unsigned long long>(chi) << 16) : c;
        s += v[u];
      }
      unsigned long long suf = s;  // inclusive suffix over lanes >= lane
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long t = __shfl_down_sync(0xffffffffu, suf, o);
        if (lane + o < 32) suf += t;
      }
      unsigned long long run = acc + suf - s, above = 0;
      int best = -1;
#pragma unroll
      for (int u = 7; u >= 0; --u) {
        const unsigned long long before = run;
        run += v[u];
        if (best < 0 && run >= target) {
          best = 8 * lane + u;
          above = before;
        }
      }
      const unsigned hits = __ballot_sync(0xffffffffu, best >= 0);
      if (hits && lane == 31 - __clz(hits)) {
        sh.cut = prefix | (static_cast<unsigned long long>(best) << sb);
        sh.partl[0] = above;
      }
    }
    __syncthreads();
    prefix = sh.cut;
    acc = sh.partl[0];
  }
  __syncthreads();
  return T(prefix);
}

// Exact top-k (1 <= k <= kExactK) of row j by (value desc, id asc) from the sub-block maxima of prep, for any logit
// shape. theta = k-th largest sub-block max, so >= k tokens are >= theta and the tokens > theta lie in the < k
// sub-blocks whose max > theta: they are gathered into cand. If more than k, the k-th largest key K comes from a key
// bisection; if fewer, the rest of the top-k are the lowest-id tokens equal to theta, found by a block scan over
// 256-sub-block chunks in id order (every sub-block whose max equals theta holds one, so a flat row needs a single
// chunk). Result: cand[0..n) unsorted, top-k = {key >= K} (nv keys). False if more than kCandCap tokens are > theta
// (the caller then uses the full-row cut).
__device__ __noinline__ bool exact_topk(const Args& a, const Req& q, int j, SelShared& sh, uint8_t* dyn, int& n,
                                        uint64_t& K, int& nv) {
  const int row = q.start + j, k = q.p.top_k, nsub = a.nsub;
  const float* smx = a.submax + int64_t(row) * nsub;
  uint32_t* so = reinterpret_cast<uint32_t*>(dyn + kDynCand);
  uint64_t* cand = reinterpret_cast<uint64_t*>(dyn + kDynCand);
  int* list = reinterpret_cast<int*>(dyn + kDynHist);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __syncthreads();  // the dynamic smem may still be read (fast_topk overflow)
  // ord32(submax) into smem (8 independent loads per thread in flight) with the min / max ord
  uint32_t lo = 0xFFFFFFFFu, hi = 0;
  for (int s0 = threadIdx.x; s0 < nsub; s0 += 8 * kSelThreads) {
    float v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int s = s0 + u * kSelThreads;
      v[u] = s < nsub ? smx[s] : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int s = s0 + u * kSelThreads;
      if (s < nsub) {
        const uint32_t o = ord32(v[u]);
        so[s] = o;
        lo = min(lo, o);
        hi = max(hi, o);
      }
    }
  }
  lo = __reduce_min_sync(0xffffffffu, lo);
  hi = __reduce_max_sync(0xffffffffu, hi);
  if (lane == 0) sh.partl[warp] = (static_cast<unsigned long long>(hi) << 32) | lo;
  if (threadIdx.x == 0) {
    sh.count = 0;
    sh.nsubs = 0;
  }
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kSelThreads / 32; ++w) {
    lo = min(lo, uint32_t(sh.partl[w]));
    hi = max(hi, uint32_t(sh.partl[w] >> 32));
  }
  uint32_t* bins = reinterpret_cast<uint32_t*>(dyn + kDynHist);  // radix bins, then the sub-block list
  // ord32(theta) = k-th largest submax ord (radix select; nothing to do on flat rows); k >= nsub: theta = -inf
  const uint32_t th =
      k < nsub ? radix_select<uint32_t, false>(so, nsub, lo, hi, 0u, unsigned(k), 0.0f, bins, sh) : kOrdNegInf;
  const float theta = unord32(th);
  for (int s = threadIdx.x; s < nsub; s += blockDim.x)
    if (so[s] > th) list[atomicAdd(&sh.nsubs, 1)] = s;
  __syncthreads();
  const int nl = sh.nsubs;
  // Tokens > theta of those sub-blocks: one 8-token (16-byte) task per thread and slot, 8 loads in flight per thread.
  const __nv_bfloat16* L = a.logits + int64_t(row) * a.ld;
  const uint32_t* obits = a.st.output_bits + int64_t(q.slot) * a.st.bits_stride;
  const uint32_t* pbits = a.st.prompt_bits + int64_t(q.slot) * a.st.bits_stride;
  const int ntask = nl * 4;
  for (int base = 0; base < ntask; base += 8 * kSelThreads) {
    uint4 raw[8];
    uint32_t ow[8];
    int tt[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int ti = base + u * kSelThreads + threadIdx.x;
      tt[u] = ti < ntask ? list[ti >> 2] * kSub + (ti & 3) * 8 : a.vocab;
      ow[u] = 0;
      if (tt[u] < a.vocab) {
        raw[u] = *reinterpret_cast<const uint4*>(L + tt[u]);
        if (q.p.use_pen) ow[u] = obits[tt[u] >> 5];
      }
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      if (tt[u] >= a.vocab) continue;
      const int t0 = tt[u];
      uint32_t om = (ow[u] >> (t0 & 31)) & 0xFFu;
      const uint32_t pm = q.p.use_rep ? (pbits[t0 >> 5] >> (t0 & 31)) & 0xFFu : 0u;
      if (q.p.use_pen)
        for (int i = 0; i < j; ++i) {
          const uint32_t off = uint32_t(q.drafts[i] - t0);
          if (off < 8) om |= 1u << off;
        }
      float f[8];
      unpack8(raw[u], f);
      uint32_t m = 0;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        f[e] = temper(fmaxf(penalize(f[e], (om >> e) & 1u, (pm >> e) & 1u, q.p), -INFINITY), q.p);
        m |= uint32_t(f[e] > theta) << e;
      }
      if (m) {  // cand order is irrelevant
        int pos = atomicAdd(&sh.count, __popc(m));
#pragma unroll
        for (int e = 0; e < 8; ++e)
          if ((m >> e) & 1u) {
            if (pos < kCandCap) cand[pos] = key50(f[e], t0 + e);
            ++pos;
          }
      }
    }
  }
  __syncthreads();
  const int cgt = sh.count;
  if (cgt > kCandCap) return false;
  K = 0;
  if (cgt >= k || th == kOrdNegInf) {
    n = cgt;
    nv = min(cgt, k);
    if (cgt > k) {
      uint64_t lo, hi;
      block_minmax64(cand, cgt, 0, sh, lo, hi);
      K = radix_select<uint64_t, false>(cand, cgt, lo, hi, uint64_t(0), unsigned(k), 0.0f, bins, sh);
    }
    return true;
  }
  const int need = k - cgt;
  int cum = 0;
  for (int c = 0; c * kSelThreads < nsub && cum < need; ++c) {
    const int s = c * kSelThreads + threadIdx.x;
    const bool flag = s < nsub && ord32(smx[s]) >= th;
    if (!__syncthreads_or(flag)) continue;
    uint32_t tm = 0;
    if (flag) {
      Sub32 sb;
      load_sub(a, q, j, s * kSub, sb);
#pragma unroll
      for (int k8 = 0; k8 < 4; ++k8) {
        float f[8];
        sub8(sb, k8, q.p, f);
#pragma unroll
        for (int e = 0; e < 8; ++e) tm |= uint32_t(temper(f[e], q.p) == theta) << (8 * k8 + e);
      }
    }
    int tot;
    int rk = cum + block_excl_scan(__popc(tm), sh.part[0], tot);
    for (; tm && rk < need; tm &= tm - 1, ++rk) cand[cgt + rk] = key50(theta, s * kSub + __ffs(tm) - 1);
    cum += tot;
  }
  __syncthreads();
  n = nv = cgt + min(cum, need);
  return true;
}

// keys >= K of cand[0..n) into dst in cand order (positions from a block scan; deterministic). Returns the count.
__device__ int compact_ge(const uint64_t* cand, int n, uint64_t K, uint64_t* dst, SelShared& sh) {
  constexpr int kPer = kCandCap / kSelThreads;
  const int b = threadIdx.x * kPer;
  int c = 0;
#pragma unroll
  for (int t = 0; t < kPer; ++t) c += (b + t < n && cand[b + t] >= K) ? 1 : 0;
  int tot;
  int pos = block_excl_scan(c, sh.part[0], tot);
#pragma unroll
  for (int t = 0; t < kPer; ++t)
    if (b + t < n && cand[b + t] >= K) dst[pos++] = cand[b + t];
  __syncthreads();
  return tot;
}

// Top-p over the top-k set {cand[i] >= K} (k > kFastK) without sorting: fixed-point masses mass31 (exact integer
// sums), and the last survivor P = the largest key t with mass(keys >= t) >= p * total (the shortest prefix in key
// order whose mass reaches top_p), by radix select. Writes the survivors of row `row` (keys >= P, cand order) and
// sh.i0 = count, sh.f0 = logsumexp, sh.cut = P, sh.theta = max value, sh.count = argmax id.
__device__ __noinline__ void topp_large(const Args& a, int row, const uint64_t* cand, int n, uint64_t K, float top_p,
                                        SelShared& sh, uint8_t* dyn) {
  uint32_t* bins = reinterpret_cast<uint32_t*>(dyn + kDynHist);
  uint64_t lo, hi;
  block_minmax64(cand, n, K, sh, lo, hi);
  if (lo > hi) {  // no valid token
    if (threadIdx.x == 0) {
      sh.i0 = 0;
      sh.f0 = -INFINITY;
      sh.cut = ~uint64_t(0);
    }
    __syncthreads();
    return;
  }
  const float vmax = key_val(hi);
  uint64_t P = lo;
  if (!(top_p > 0.0f)) {
    P = hi;
  } else if (top_p < 1.0f) {
    unsigned long long z = 0, tot;
    for (int i = threadIdx.x; i < n; i += kSelThreads)
      if (cand[i] >= K) z += mass31(cand[i], vmax);
    block_excl_scan64(z, sh.partl, tot);
    P = radix_select<uint64_t, true>(
        cand, n, lo, hi, K, static_cast<unsigned long long>(ceil(double(top_p) * double(tot))), vmax, bins, sh);
  }
  // survivors: keys >= P
  constexpr int kPer = kCandCap / kSelThreads;
  const int b = threadIdx.x * kPer;
  int c = 0;
  unsigned long long ms = 0;
#pragma unroll
  for (int t = 0; t < kPer; ++t)
    if (b + t < n && cand[b + t] >= P) {
      ++c;
      ms += mass31(cand[b + t], vmax);
    }
  int cnt;
  int pos = block_excl_scan(c, sh.part[0], cnt);
  unsigned long long mass;
  block_excl_scan64(ms, sh.partl, mass);
#pragma unroll
  for (int t = 0; t < kPer; ++t)
    if (b + t < n && cand[b + t] >= P) {
      a.surv_val[int64_t(row) * kExactK + pos] = key_val(cand[b + t]);
      a.surv_id[int64_t(row) * kExactK + pos] = key_id(cand[b + t]);
      ++pos;
    }
  if (threadIdx.x == 0) {
    sh.i0 = cnt;
    sh.f0 = vmax + float(log(double(mass) / double(kM31)));
    sh.cut = P;
    sh.theta = vmax;
    sh.count = key_id(hi);
  }
  __syncthreads();
}

// Warp 0: inclusive prefix cw[0..n) of w[0..n) (n <= kMaxSlices).
__device__ __forceinline__ void warp_prefix(const float* w, float* cw, int n) {
  constexpr int kPer = kMaxSlices / 32;
  const int lane = threadIdx.x & 31;
  float v[kPer], s = 0.0f;
#pragma unroll
  for (int t = 0; t < kPer; ++t) {
    const int i = lane * kPer + t;
    s += i < n ? w[i] : 0.0f;
    v[t] = s;
  }
  float incl = s;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const float t = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += t;
  }
  const float off = incl - s;
#pragma unroll
  for (int t = 0; t < kPer; ++t)
    if (lane * kPer + t < n) cw[lane * kPer + t] = off + v[t];
}

// Inverse-CDF draw for row j (one warp, uniform u in (0, 1)): slice s with probability w[s] / cw[n - 1], then a token
// of slice s with probability proportional to exp((x - ref) / T) among the tokens with key50(x, id) > pivot (x:
// penalized logit before temperature; ref: row max; pivot 0: every valid token). The lane whose 32 tokens hold the
// target is found by a warp scan, then its tokens are spread over the warp (one per lane) for a second scan. Returns
// the token's key (warp-uniform), 0 if none.
__device__ uint64_t draw_one(const Args& a, const Req& q, int j, const float* w, const float* cw, int n, uint64_t pivot,
                             float ref, float u) {
  const int lane = threadIdx.x & 31;
  const float t = u * cw[n - 1];
  int s = -1;
  for (int b = 0; b < n; b += 32) {
    const unsigned h = __ballot_sync(0xffffffffu, b + lane < n && cw[b + lane] > t);
    if (h) {
      s = b + __ffs(h) - 1;
      break;
    }
  }
  for (int b = (n - 1) & ~31; s < 0 && b >= 0; b -= 32) {  // t rounded up to the total: last slice with mass
    const unsigned h = __ballot_sync(0xffffffffu, b + lane < n && w[b + lane] > 0.0f);
    if (h) s = b + 31 - __clz(h);
  }
  if (s < 0) return 0;
  const float frac = fminf(fmaxf((t - (s > 0 ? cw[s - 1] : 0.0f)) / w[s], 0.0f), 1.0f);
  const float sc = inv_temp(q.p) * 1.4426950408889634f, off = -ref * sc;
  const int t0 = s * kSlice + lane * kSub;
  Sub32 sb;
  load_sub(a, q, j, t0, sb);
  float ls = 0.0f;
#pragma unroll
  for (int k8 = 0; k8 < 4; ++k8) {
    float f[8];
    sub8(sb, k8, q.p, f);
#pragma unroll
    for (int e = 0; e < 8; ++e) ls += key50(f[e], t0 + 8 * k8 + e) > pivot ? ex2(fmaf(f[e], sc, off)) : 0.0f;
  }
  float incl = ls;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const float v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  const float target = frac * __shfl_sync(0xffffffffu, incl, 31);
  unsigned h = __ballot_sync(0xffffffffu, incl > target);
  bool last = h == 0;  // rounding: the last token with mass
  if (last) h = __ballot_sync(0xffffffffu, ls > 0.0f);
  if (!h) return 0;
  const int src = last ? 31 - __clz(h) : __ffs(h) - 1;
  const float tl = target - __shfl_sync(0xffffffffu, incl - ls, src);
  // the 32 tokens of lane src, one per lane
  const uint32_t om = __shfl_sync(0xffffffffu, sb.om, src), pm = __shfl_sync(0xffffffffu, sb.pm, src);
  const int id = s * kSlice + src * kSub + lane;
  float x = -INFINITY;
  if (id < a.vocab) {
    x = penalize(__bfloat162float(a.logits[int64_t(q.start + j) * a.ld + id]), (om >> lane) & 1u, (pm >> lane) & 1u,
                 q.p);
    x = fmaxf(x, -INFINITY);
  }
  const uint64_t key = key50(x, id);
  const float ev = key > pivot ? ex2(fmaf(x, sc, off)) : 0.0f;
  float run = ev;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const float v = __shfl_up_sync(0xffffffffu, run, o);
    if (lane >= o) run += v;
  }
  const unsigned pos = __ballot_sync(0xffffffffu, ev > 0.0f);
  if (!pos) return 0;
  const unsigned hit = last ? 0u : __ballot_sync(0xffffffffu, ev > 0.0f && run > tl);
  const int pick = hit ? __ffs(hit) - 1 : 31 - __clz(pos);
  return __shfl_sync(0xffffffffu, key, pick);
}

// Masses of slice s of row j (one warp): e = 2^((x - ref) * log2(e) / T) over the tokens (0 for -inf); tot = sum e,
// above[i] = sum of e over keys > pk[i] (i < np <= M). Lane 0 writes out[0] = tot (kTot) and out[kTot + i] = above[i].
// Branch-free, sweeps of 4 proposals over the register-resident sub-block (about 13 + 3 * 4 instructions per token
// and sweep).
template <int M, bool kTot>
__device__ __forceinline__ void topp_slice(const Args& a, const Req& q, int j, int s, const uint64_t* pk, int np,
                                           float ref, float it, float* out) {
  static_assert(M % 4 == 0, "sweeps of 4 proposals");
  const int lane = threadIdx.x & 31, t0 = s * kSlice + lane * kSub;
  Sub32 sb;
  load_sub(a, q, j, t0, sb);
  const float sc = it * 1.4426950408889634f, off = -ref * sc;
  float tot = 0.0f;
#pragma unroll
  for (int h = 0; h < M; h += 4) {
    uint64_t kk[4];
    float ab[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      kk[i] = h + i < np ? pk[h + i] : ~uint64_t(0);
      ab[i] = 0.0f;
    }
#pragma unroll
    for (int k8 = 0; k8 < 4; ++k8) {
      float f[8];
      sub8(sb, k8, q.p, f);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float ev = ex2(fmaf(f[e], sc, off));
        const uint64_t key = key50(f[e], t0 + 8 * k8 + e);
        if (kTot && h == 0) tot += ev;
#pragma unroll
        for (int i = 0; i < 4; ++i) ab[i] += key > kk[i] ? ev : 0.0f;
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) ab[i] = q36k::warp_sum(ab[i]);
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (h + i < np) out[kTot + h + i] = ab[i];
    }
  }
  if (kTot) {
    tot = q36k::warp_sum(tot);
    if (lane == 0) out[0] = tot;
  }
}

// Draft pass output of request (= draft row) r, virtual row j = pass: warp 0 draws d_{j+1} from the survivors in
// sh.sorted[0..nsurv) (top <= kDraftK, one per lane) by Gumbel-max with the draft noise, and records log q of every
// survivor; argmax rows (and the impossible top-k overflow, mode kGeneral) give a one-hot law.
__device__ void draft_emit(const Args& a, const Req& q, int j, int r, int mode, int arg, int nsurv, float lse,
                           const SelShared& sh) {
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
  const bool rec = a.dq.n && j < a.dq.max_drafts && q.slot < a.dq.num_slots;
  const int64_t ri = int64_t(q.slot) * a.dq.max_drafts + j;
  int tok = mode == kGreedy ? max(arg, 0) : 0, qn = 0;
  if (mode == kFast && nsurv > 0) {
    qn = nsurv;
    const uint32_t hp = mm_prefix(q.p.seed ^ Q36K_SAMPLE_DRAFT_SALT, q.pos0 + j);
    float g = -INFINITY;
    int id = INT_MAX;
    if (lane < nsurv) {
      const float v = key_val(sh.sorted[lane]);
      id = key_id(sh.sorted[lane]);
      g = v + gumbel(hp, id);
      if (rec) {
        a.dq.id[ri * kDraftK + lane] = id;
        a.dq.logq[ri * kDraftK + lane] = v - lse;
      }
    }
    warp_argmax(g, id);
    tok = id;
  }
  if (lane == 0) {
    a.draft_out[r] = tok;
    if (rec) a.dq.n[ri] = qn;
  }
}

// ---- select, draft rows ---------------------------------------------------------------------------------------------
// select_kernel<true> (q36k::sample::draft), one CTA per row:
//   greedy rows: warp 0 merges the prep slices' (max, argmax); the other warps exit.
//   top-k rows (draft_topk), two dependent round trips and two block barriers: every thread loads 32 sub-block
//   maxima while warp 0 loads the group maxima and computes fast_topk's theta (draft_theta); barrier; each warp takes
//   its sub-blocks with max >= theta (their group max is >= theta too: fast_topk's sub-blocks), loads their tokens and
//   adds the tokens >= theta (fast_topk's candidates) to shared memory; barrier; warp 0 ranks the candidates by
//   counting, then fast_topp and draft_emit. Same top-k keys, survivors, lse, draw and law record as the block path
//   below, which runs instead when a list exceeds its cap (ties, flat rows) or the submax rows are not float4-aligned
//   (nsub % 4, small vocabularies).
constexpr int kWarpSubCap = 256;    // sub-blocks >= theta per warp (list in the kDynHist region)
constexpr int kWarpSubBatch = 64;   // sub-blocks per batch of logits loads (8 sub-blocks per warp load)
constexpr int kDraftCandCap = 128;  // candidates (rank counting by warp 0, <= 4 per lane)
constexpr int kSmPer = kMaxVocab / kSub / 4 / kSelThreads;  // float4 sub-block maxima per thread
static_assert(kSmPer == 8, "32 sub-block maxima per thread: one mask bit each");
static_assert(size_t(kSelThreads / 32) * kWarpSubCap * 4 <= kDynGrp - kDynHist, "per-warp lists fit");
static_assert(size_t(kDraftCandCap) * 8 <= kDynHist - kDynCand, "candidates fit the cand region");
static_assert(kWarpSubBatch % 8 == 0, "whole warp loads per batch");

// Exclusive warp prefix sum of v; total = the warp sum.
__device__ __forceinline__ int warp_excl_scan(int v, int& total) {
  const int lane = threadIdx.x & 31;
  int incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += t;
  }
  total = __shfl_sync(0xffffffffu, incl, 31);
  return incl - v;
}

// Greedy draft row (warp 0): argmax of the penalized logits from the prep slices (ties -> lowest id).
__device__ void draft_greedy(const Args& a, const Req& q, int j, int r, const SelShared& sh) {
  const int lane = threadIdx.x, row = q.start + j;
  float m = -INFINITY;
  int i0 = INT_MAX;
#pragma unroll
  for (int t = 0; t < kMaxSlices / 32; ++t) {
    const int s = lane + 32 * t;
    if (s < a.nsl) {
      const float v = a.wmax[int64_t(row) * a.nsl + s];
      const int i = a.warg[int64_t(row) * a.nsl + s];
      if (better(v, i, m, i0)) {
        m = v;
        i0 = i;
      }
    }
  }
  warp_argmax(m, i0);
  draft_emit(a, q, j, r, kGreedy, m > -INFINITY ? i0 : 0, 0, -INFINITY, sh);
}

// fast_topk's theta for a draft row (one warp, k <= kDraftK): fast_topk's bisection finds the k-th largest h, which
// lies between the k-th largest of the 32 lane maxima (k distinct groups are >= it) and the largest h, so the same
// 2-bit bisection runs over that range only (typically a few steps instead of 8).
__device__ float draft_theta(const Args& a, int row, int k) {
  if (k >= a.ngrp) return -INFINITY;
  const int lane = threadIdx.x & 31;
  constexpr int kG = kMaxGrp / 32;
  uint32_t h[kG], lm = 0;
#pragma unroll
  for (int t = 0; t < kG; ++t) {
    const int i = lane + 32 * t;
    h[t] = i < a.ngrp ? ord32(a.gmax[int64_t(row) * a.ngrp + i]) >> 16 : 0u;
    lm = max(lm, h[t]);
  }
  const uint32_t hi = __reduce_max_sync(0xffffffffu, lm);
  int gt = 0, ge = 0;
#pragma unroll
  for (int l = 0; l < 32; ++l) {
    const uint32_t x = __shfl_sync(0xffffffffu, lm, l);
    gt += x > lm;
    ge += x >= lm;
  }
  const uint32_t lo = __shfl_sync(0xffffffffu, lm, __ffs(__ballot_sync(0xffffffffu, gt < k && k <= ge)) - 1);
  // the largest offset o <= hi - lo with #(h >= lo + o) >= k (o = 0 qualifies)
  const uint32_t span = hi - lo;
  uint32_t o = 0;
  for (int b = span ? (31 - __clz(span)) & ~1 : -2; b >= 0; b -= 2) {
    const uint32_t c1 = lo + (o | (1u << b)), c2 = lo + (o | (2u << b)), c3 = lo + (o | (3u << b));
    uint32_t n[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int t = 0; t < kG; ++t)
      n[t & 3] += uint32_t(h[t] >= c1) | (uint32_t(h[t] >= c2) << 10) | (uint32_t(h[t] >= c3) << 20);
    const uint32_t s = __reduce_add_sync(0xffffffffu, (n[0] + n[1]) + (n[2] + n[3]));
    const int s1 = int(s & 1023u), s2 = int((s >> 10) & 1023u), s3 = int(s >> 20);
    o |= (s3 >= k ? 3u : s2 >= k ? 2u : s1 >= k ? 1u : 0u) << b;
  }
  const uint32_t thr = lo + o;
  return (thr << 16) <= kOrdNegInf ? -INFINITY : unord32(thr << 16);
}

// Top-k draft row (every thread of select_kernel<true>, request (= row) r, virtual row j): true when the draft is
// written; false leaves the row to the block path. Block-uniform.
__device__ bool draft_topk(const Args& a, const Req& q, int j, int r, SelShared& sh, uint8_t* dyn) {
  if (a.nsub & 3) return false;
  const int row = q.start + j, k = q.p.top_k, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  // 1. One round trip: the sub-block maxima 4 f + c of f = tid + 256 i, and in warp 0 the group maxima and theta.
  const float4* sm4 = reinterpret_cast<const float4*>(a.submax + int64_t(row) * a.nsub);
  float4 sv[kSmPer];
#pragma unroll
  for (int i = 0; i < kSmPer; ++i) {
    const int f = threadIdx.x + kSelThreads * i;
    sv[i] = 4 * f < a.nsub ? sm4[f] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
  }
  if (warp == 0) {
    const float th = draft_theta(a, row, k);
    if (lane == 0) {
      sh.theta = th;
      sh.count = 0;
    }
  }
  __syncthreads();
  const float theta = sh.theta;
  // 2. This thread's sub-blocks with max >= theta, as a per-warp list.
  uint32_t m = 0;
#pragma unroll
  for (int i = 0; i < kSmPer; ++i) {
    const float v[4] = {sv[i].x, sv[i].y, sv[i].z, sv[i].w};
#pragma unroll
    for (int c = 0; c < 4; ++c) m |= uint32_t(v[c] >= theta && v[c] > -INFINITY) << (4 * i + c);
  }
  int* slist = reinterpret_cast<int*>(dyn + kDynHist) + warp * kWarpSubCap;
  uint64_t* cand = reinterpret_cast<uint64_t*>(dyn + kDynCand);
  int ns;
  int pos = warp_excl_scan(__popc(m), ns);
  bool over = ns > kWarpSubCap;
  if (!over)
    for (uint32_t b = m; b; b &= b - 1) {
      const int e = __ffs(b) - 1;
      slist[pos++] = 4 * (threadIdx.x + kSelThreads * (e >> 2)) + (e & 3);
    }
  __syncwarp();
  // 3. Their tokens >= theta: lane l loads 8 tokens (one 16-byte load) of sub-block 8u + l / 4 of the batch, and the
  // sub-block's penalty-bit words. Raw pre-filter: a token without a penalty bit has v = temper(x) (NaN: -inf), and
  // temper(x) >= theta implies x >= x_lo (T == 1: theta; else RD(pred(theta) * T), as RN(x / T) >= theta needs
  // x / T > pred(theta)), so only the tokens >= x_lo and the penalized ones are processed, exactly as in fast_topk.
  const float x_lo = q.p.temp == 1.0f    ? theta
                     : theta > -INFINITY ? __fmul_rd(nextafterf(theta, -INFINITY), q.p.temp)
                                         : -INFINITY;
  const __nv_bfloat16* L = a.logits + int64_t(row) * a.ld;
  const uint32_t* obits = a.st.output_bits + int64_t(q.slot) * a.st.bits_stride;
  const uint32_t* pbits = a.st.prompt_bits + int64_t(q.slot) * a.st.bits_stride;
  // token e of an 8-token load (bf16 -> fp32 is exact: the bits shifted up)
  auto tok = [](const uint4& w, int e) {
    const uint32_t x = (e & 4) ? ((e & 2) ? w.w : w.z) : ((e & 2) ? w.y : w.x);
    return __uint_as_float((e & 1) ? (x & 0xffff0000u) : (x << 16));
  };
  for (int b0 = 0; !over && b0 < ns; b0 += kWarpSubBatch) {
    constexpr int kU = kWarpSubBatch / 8;
    int t0[kU];
    uint4 raw[kU];
    uint32_t ow[kU], pw[kU];
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      const int si = b0 + 8 * u + (lane >> 2);
      t0[u] = si < ns ? slist[si] * kSub + (lane & 3) * 8 : a.vocab;
      const bool in = t0[u] < a.vocab;  // vocab % 8 == 0: all 8 tokens
      raw[u] = in ? *reinterpret_cast<const uint4*>(L + t0[u]) : make_uint4(0u, 0u, 0u, 0u);
      ow[u] = in && q.p.use_pen ? obits[t0[u] >> 5] : 0u;
      pw[u] = in && q.p.use_rep ? pbits[t0[u] >> 5] : 0u;
    }
    // penalty bits of the 8 tokens (drafts d_1..d_j count as output tokens)
    uint32_t om[kU], pm[kU], hit[kU];
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      om[u] = (ow[u] >> (t0[u] & 31)) & 0xFFu;
      pm[u] = (pw[u] >> (t0[u] & 31)) & 0xFFu;
    }
    for (int d = 0; d < j; ++d) {
      const int dv = q.drafts[d];
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const uint32_t off = uint32_t(dv - t0[u]);
        if (off < 8) om[u] |= 1u << off;
      }
    }
    int cnt = 0;
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      uint32_t pass = 0;
      if (t0[u] < a.vocab) {
        const uint32_t w[4] = {raw[u].x, raw[u].y, raw[u].z, raw[u].w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
          pass |= (uint32_t(__uint_as_float(w[i] << 16) >= x_lo) |
                   (uint32_t(__uint_as_float(w[i] & 0xffff0000u) >= x_lo) << 1))
                  << (2 * i);
        pass |= om[u] | pm[u];
      }
      hit[u] = 0;
      for (uint32_t b = pass; b; b &= b - 1) {
        const int e = __ffs(b) - 1;
        const float v = process(tok(raw[u], e), (om[u] >> e) & 1u, (pm[u] >> e) & 1u, q.p);
        if (v >= theta && v > -INFINITY) hit[u] |= 1u << e;
      }
      cnt += __popc(hit[u]);
    }
    int tot;
    pos = warp_excl_scan(cnt, tot);
    int base = 0;
    if (lane == 0 && tot > 0) base = atomicAdd(&sh.count, tot);
    base = __shfl_sync(0xffffffffu, base, 0);
    over = base + tot > kDraftCandCap;
    if (over) break;
    pos += base;
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      for (uint32_t b = hit[u]; b; b &= b - 1) {
        const int e = __ffs(b) - 1;
        cand[pos++] = key50(process(tok(raw[u], e), (om[u] >> e) & 1u, (pm[u] >> e) & 1u, q.p), t0[u] + e);
      }
    }
  }
  if (__syncthreads_or(over)) return false;
  if (warp != 0) return true;
  // 4. The top min(k, n) keys in order (keys are distinct: rank = number of larger keys), top-p, draw, law record.
  const int n = sh.count;
  for (int i = lane; i < n; i += 32) {
    const uint64_t key = cand[i];
    int rk = 0;
    for (int l = 0; l < n; ++l) rk += cand[l] > key;
    if (rk < k) sh.sorted[rk] = key;
  }
  __syncwarp();
  fast_topp(min(k, n), q.p.top_p, sh, true);
  __syncwarp();
  draft_emit(a, q, j, r, kFast, 0, sh.i0, sh.f0, sh);
  return true;
}

// Verify (kDraft false): grid (request, row in request). Draft passes (kDraft): grid (row); draft_greedy or
// draft_topk, the block path only when draft_topk hands the row back.
template <bool kDraft>
__global__ void __launch_bounds__(kSelThreads, kDraft ? 1 : 4) select_kernel(const __grid_constant__ Args a) {
  extern __shared__ __align__(16) uint8_t dyn[];
  __shared__ SelShared sh;
  constexpr bool draft = kDraft;
  const int r = blockIdx.x, j = draft ? a.draft_pass : int(blockIdx.y);
  // PDL rider: the request (metadata, parameters, drafts) before griddepcontrol.wait (see load_params).
  Req q;
  const bool ok = load_req(a, r, q);
  q36k::pdl_wait_trigger();
  if (!draft && j >= __ldcg(a.cu_rows + r + 1) - __ldcg(a.cu_rows + r)) return;
  if (!ok || j >= q.n) {
    if (draft && threadIdx.x == 0) a.draft_out[r] = 0;
    return;
  }
  if (draft) {
    if (q.p.mode != kFast) {  // draft rows are kFast (top_k <= kDraftK) or greedy
      if (threadIdx.x < 32) draft_greedy(a, q, j, r, sh);
      return;
    }
    if (draft_topk(a, q, j, r, sh, dyn)) return;
  }
  const int row = q.start + j;
  int mode = q.p.mode;
  float rowmax = -INFINITY, rowmax_u = -INFINITY, lse = -INFINITY;
  int arg = -1;  // -1: argmax not known (top-k overflow)
  uint64_t thr = 0;
  int nsurv = 0, sample = -1, nprop = 0;
  if (mode == kFast) {
    const bool small = q.p.top_k <= kFastK;
    uint64_t* cand = reinterpret_cast<uint64_t*>(dyn + kDynCand);
    int nv = 0, n = 0;
    uint64_t K = 0;
    bool ok = small && fast_topk(a, q, j, sh, dyn, nv);  // sh.sorted[0..nv) sorted
    const bool sorted = ok;
    if (!ok) ok = exact_topk(a, q, j, sh, dyn, n, K, nv);
    if (ok && small) {
      if (!sorted) {
        compact_ge(cand, n, K, sh.sorted, sh);
        sort_cand(sh.sorted, nv, sh);
      }
      fast_topp(nv, q.p.top_p, sh, draft);
      __syncthreads();
      nsurv = sh.i0;
      lse = sh.f0;
      for (int i = threadIdx.x; i < nsurv; i += blockDim.x) {
        a.surv_val[int64_t(row) * kExactK + i] = key_val(sh.sorted[i]);
        a.surv_id[int64_t(row) * kExactK + i] = key_id(sh.sorted[i]);
      }
      thr = nsurv > 0 ? sh.sorted[nsurv - 1] : ~uint64_t(0);
      if (nsurv > 0) {
        rowmax = key_val(sh.sorted[0]);
        arg = key_id(sh.sorted[0]);
      }
    } else if (ok) {
      topp_large(a, row, cand, n, K, q.p.top_p, sh, dyn);
      nsurv = sh.i0;
      lse = sh.f0;
      thr = sh.cut;
      if (nsurv > 0) {
        rowmax = sh.theta;
        arg = sh.count;
      }
    } else {  // > kCandCap tokens above theta: full-row cut; the row max is the max group max
      mode = kGeneral;
      float m = -INFINITY;
      int i0 = INT_MAX;
      for (int g = threadIdx.x; g < a.ngrp; g += blockDim.x) m = fmaxf(m, a.gmax[int64_t(row) * a.ngrp + g]);
      block_argmax(m, i0, sh.redv, sh.redi);
      rowmax = m;
    }
  } else {
    // Merge the prep slices: argmax and row max (before temperature, which is monotone).
    float m = -INFINITY;
    int i0 = INT_MAX;
    for (int s = threadIdx.x; s < a.nsl; s += blockDim.x) {
      const float v = a.wmax[int64_t(row) * a.nsl + s];
      const int i = a.warg[int64_t(row) * a.nsl + s];
      if (better(v, i, m, i0)) {
        m = v;
        i0 = i;
      }
    }
    block_argmax(m, i0, sh.redv, sh.redi);
    rowmax_u = m;
    rowmax = temper(m, q.p);
    arg = m > -INFINITY ? i0 : 0;
  }
  if (draft) {
    draft_emit(a, q, j, r, mode, arg, nsurv, lse, sh);
    return;
  }
  if (mode == kGeneral) {
    const bool k_on = q.p.top_k > 0 && q.p.top_k < a.vocab;
    const Cut c = general_cut(a, q, j, k_on, q.p.top_k, q.p.top_p < 1.0f, q.p.top_p, rowmax, sh, dyn);
    thr = c.key;
    lse = c.mass_ge > 0 ? rowmax + float(log(double(c.mass_ge) / double(kMassScale))) : -INFINITY;
  } else if ((mode == kAll || mode == kTopP) && rowmax_u > -INFINITY) {
    // Slice masses exp((v - rowmax) / T) from prep, then one proposal per warp.
    float* w = reinterpret_cast<float*>(dyn);
    float* cw = w + kMaxSlices;
    const float it = inv_temp(q.p);
    for (int s = threadIdx.x; s < a.nsl; s += blockDim.x) {
      const float wm = a.wmax[int64_t(row) * a.nsl + s];
      w[s] = wm > -INFINITY ? a.wsum[int64_t(row) * a.nsl + s] * __expf((wm - rowmax_u) * it) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < 32) warp_prefix(w, cw, a.nsl);
    __syncthreads();
    nprop = mode == kAll ? 1 : (q.p.top_p >= 0.9f ? 4 : kProp);
    const int warp = threadIdx.x >> 5;
    if (warp < nprop) {
      const uint64_t key = draw_one(a, q, j, w, cw, a.nsl, 0, rowmax_u, prop_uniform(q.p.seed, q.pos0 + j, 1, warp));
      if ((threadIdx.x & 31) == 0) a.prop[int64_t(row) * kProp + warp] = key;
      sample = key ? key_id(key) : -1;  // thread 0: proposal 0
    }
    if (mode == kAll) nprop = 0;
  }
  if (threadIdx.x == 0) {
    int acc = 0, qn = 0;
    if (j < q.n - 1 && (mode == kGreedy || mode == kFast || mode == kGeneral)) {
      const int d = q.drafts[j];
      if (mode == kGreedy) {
        acc = arg == d;
      } else if (d >= 0 && d < a.vocab) {
        // Sampled draft: accept with probability min(1, p(d) / q(d)); a record without d is treated as one-hot.
        const int32_t* qid = nullptr;
        const float* qlq = nullptr;
        float lqd = 0.0f;
        qn = draft_rec(a, q, j, qid, qlq);
        int hit = -1;
        for (int i = 0; i < qn; ++i)
          if (qid[i] == d) hit = i;
        if (hit >= 0)
          lqd = qlq[hit];
        else
          qn = 0;
        const float v = process_one(a, q, j, d);
        if (v > -INFINITY && key50(v, d) >= thr) {
          const float u = philox_uniform(q.p.seed, q.pos0 + j);
          acc = (v - lse) - lqd > logf(u) + 0.0f;
        }
      }
    }
    RowInfo& ri = a.rinfo[row];
    ri.thr = thr;
    ri.lse = lse;
    ri.rowmax = rowmax;
    ri.rowmax_u = rowmax_u;
    ri.token = rowmax > -INFINITY ? arg : 0;
    ri.nsurv = nsurv;
    ri.accept = acc;
    ri.mode = mode;
    ri.sample = sample;
    ri.nprop = nprop;
    ri.qn = qn;
    // work list: top-p rows as (request, row); full-row-cut requests once as (request, -1) (the final row is known
    // only after every row's acceptance bit)
    if (nprop > 0) {
      a.work[atomicAdd(a.work_count, 1)] = make_int2(r, j);
    } else if (mode == kGeneral && atomicExch(&a.gflag[r], 1) == 0) {
      a.work[atomicAdd(a.work_count, 1)] = make_int2(r, -1);
    }
  }
}

// ---- 3. pass & 4. finalize kernels ----------------------------------------------------------------------------------

// Accepted draft count of request q from the Philox acceptance bits (stop at the first rejection or invalid draft).
__device__ __forceinline__ int accepted_count(const Args& a, const Req& q) {
  uint32_t acc = 0;  // all flags loaded before the dependent scan
#pragma unroll
  for (int i = 0; i < kMaxRows - 1; ++i)
    if (i < q.n - 1 && a.rinfo[q.start + i].accept) acc |= 1u << i;
  int n = 0;
  while (n < q.n - 1 && q.drafts[n] >= 0 && ((acc >> n) & 1u)) ++n;
  return n;
}

// Gumbel-max partial over chunk c of the request's final row j (full-row cut survivors, minus the rejected draft;
// with a sampled-draft law q: minus the support S of q, whose residual weights finalize adds).
__device__ void gumbel_chunk(const Args& a, const Req& q, int j, int c, float* redv, int* redi) {
  const int row = q.start + j;
  const RowInfo ri = a.rinfo[row];
  const int32_t* sid = nullptr;
  const float* slq = nullptr;
  const int qn = (j < q.n - 1 && ri.qn > 0) ? draft_rec(a, q, j, sid, slq) : 0;
  const int excl = (j < q.n - 1 && qn == 0) ? q.drafts[j] : -1;
  // S is tested only for tokens that would improve the thread's best (rare), not per token.
  auto in_s = [&](int id) {
    bool hit = false;
    for (int i = 0; i < qn; ++i) hit |= sid[i] == id;
    return hit;
  };
  // Tokens below `floor` cannot beat the (surviving, not excluded) argmax token after noise; no pruning when the
  // argmax is excluded or unknown (token < 0).
  const float floor = (ri.token < 0 || excl == ri.token || in_s(ri.token)) ? -INFINITY : ri.rowmax - kGumbelSkip;
  const uint32_t hp = mm_prefix(q.p.seed, q.pos0 + j);
  const __nv_bfloat16* L = a.logits + int64_t(row) * a.ld;
  float best = -INFINITY;
  int barg = INT_MAX;
  for (int vi = threadIdx.x; vi < kChunk / 8; vi += blockDim.x) {
    const int t0 = c * kChunk + vi * 8;
    if (t0 >= a.vocab) break;
    float x[8];
    load8(L + t0, x);
    uint32_t om, pm;
    bits8(a, q, j, t0, om, pm);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int id = t0 + e;
      const float v = process(x[e], (om >> e) & 1u, (pm >> e) & 1u, q.p);
      if (v == -INFINITY || v < floor || id == excl || key50(v, id) < ri.thr) continue;
      const float g = v + gumbel(hp, id);
      if (better(g, id, best, barg) && !(qn > 0 && in_s(id))) {
        best = g;
        barg = id;
      }
    }
  }
  block_argmax(best, barg, redv, redi);
  if (threadIdx.x == 0) {
    a.pval[int64_t(row) * a.nch + c] = best;
    a.pid[int64_t(row) * a.nch + c] = barg;
  }
}

// Persistent grid over the work list (entry x 8192-token chunk); each CTA takes a contiguous item range, so the
// request metadata is reloaded only when the entry changes.
[[maybe_unused]]
__global__ void __launch_bounds__(kPassThreads, kPassPerSM) pass_kernel(const __grid_constant__ Args a) {
  __shared__ float redv[kPassThreads / 32];
  __shared__ int redi[kPassThreads / 32];
  q36k::pdl_wait_trigger();
  const int total = *a.work_count * a.nch;
  if (total == 0) return;
  const int per = (total + gridDim.x - 1) / gridDim.x;
  const int i0 = blockIdx.x * per, i1 = min(total, i0 + per);
  int cur = -1;
  Req q;
  int j = 0;
  bool valid = false;
  for (int item = i0; item < i1; ++item) {
    const int wi = item / a.nch, c = item - wi * a.nch;
    if (wi != cur) {
      cur = wi;
      const int2 w = a.work[wi];
      valid = load_req(a, w.x, q);
      j = w.y;
      if (valid && j < 0) {  // full-row cut: Gumbel partials of the final row, if that row used the cut
        j = accepted_count(a, q);
        valid = a.rinfo[q.start + j].mode == kGeneral;
      }
    }
    if (!valid) continue;
    const int row = q.start + j;
    const RowInfo& ri = a.rinfo[row];
    if (ri.mode == kTopP) {
      const int s = c * (kChunk / kSlice) + (threadIdx.x >> 5);
      if (s < a.nsl) {
        const float it = inv_temp(q.p);
        const uint64_t* pk = a.prop + int64_t(row) * kProp;
        float* out = a.rsum + (int64_t(row) * a.nsl + s) * (kProp + 1);
        if (ri.nprop <= 4)
          topp_slice<4, true>(a, q, j, s, pk, ri.nprop, ri.rowmax_u, it, out);
        else
          topp_slice<kProp, true>(a, q, j, s, pk, ri.nprop, ri.rowmax_u, it, out);
      }
    } else {
      gumbel_chunk(a, q, j, c, redv, redi);
    }
  }
}

struct FinShared {
  float redv[kPrepThreads / 32];
  int redi[kPrepThreads / 32];
  int xs[kMaxRows];    // rows without top-k: sample x_j; -1: no valid token; -2: every proposal rejected
  double z[kMaxRows];  // top-p rows: total mass
  int ipiv[kMaxRows];  // top-p rows: proposal with the largest key
  float w[kMaxSlices], cw[kMaxSlices];
  float rn[kMaxSlices * kProp];
  uint64_t pk[kProp];
  double above[kProp];
};

// One warp: x_j of row jj (full vocab: select's sample; top-p: the first proposal, in draw order, whose mass above is
// < top_p * total, i.e. which lies in the top-p set).
__device__ void row_sample(const Args& a, const Req& q, int jj, FinShared& fs) {
  const int lane = threadIdx.x & 31, row = q.start + jj;
  const int np = a.rinfo[row].nprop;
  int x = a.rinfo[row].sample;
  if (np > 0) {
    double acc[kProp + 1];
#pragma unroll
    for (int i = 0; i <= kProp; ++i) acc[i] = 0.0;
    for (int s = lane; s < a.nsl; s += 32) {
      const float* o = a.rsum + (int64_t(row) * a.nsl + s) * (kProp + 1);
#pragma unroll
      for (int i = 0; i <= kProp; ++i)
        if (i <= np) acc[i] += o[i];
    }
#pragma unroll
    for (int i = 0; i <= kProp; ++i)
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], o);
    const double target = double(q.p.top_p) * acc[0];
    const uint64_t* pk = a.prop + int64_t(row) * kProp;
    int pick = -1, ip = 0;
#pragma unroll
    for (int i = 0; i < kProp; ++i) {
      if (i < np && pick < 0 && acc[1 + i] < target) pick = i;
      if (i < np && pk[i] > pk[ip]) ip = i;
    }
    x = pick >= 0 ? key_id(pk[pick]) : -2;
    if (lane == 0) {
      fs.z[jj] = acc[0];
      fs.ipiv[jj] = ip;
    }
  }
  if (lane == 0) fs.xs[jj] = x;
}

// Block: further proposal rounds for top-p row j after every proposal was rejected. A rejected proposal and every
// key below it lie outside the top-p set, so the next round draws among the keys above the highest rejected one
// (per-slice masses of that region come from the previous round), one proposal per warp, and one pass over the row
// gives each proposal's mass above. Exact rejection sampling: the region always contains the top-p set.
// Not inlined (rare): inlined, it made finalize_kernel 4.5 MiB of SASS at 242 registers (runs/audit-attn). The same
// holds for the select kernels' cold paths general_cut, exact_topk and topp_large: out of line, the hot path is compact.
__device__ __noinline__ void topp_rounds(const Args& a, const Req& q, int j, FinShared& fs) {
  const int row = q.start + j, nsl = a.nsl, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float ref = a.rinfo[row].rowmax_u, it = inv_temp(q.p);
  const double target = double(q.p.top_p) * fs.z[j];
  uint64_t pivot = a.prop[int64_t(row) * kProp + fs.ipiv[j]];
  for (int s = threadIdx.x; s < nsl; s += blockDim.x)
    fs.w[s] = a.rsum[(int64_t(row) * nsl + s) * (kProp + 1) + 1 + fs.ipiv[j]];
  for (int round = 2;; ++round) {
    __syncthreads();
    if (threadIdx.x < 32) warp_prefix(fs.w, fs.cw, nsl);
    __syncthreads();
    const uint64_t key =
        draw_one(a, q, j, fs.w, fs.cw, nsl, pivot, ref, prop_uniform(q.p.seed, q.pos0 + j, uint32_t(round), warp));
    if (lane == 0) fs.pk[warp] = key;
    __syncthreads();
    for (int s = warp; s < nsl; s += kPrepThreads / 32)
      topp_slice<kProp, false>(a, q, j, s, fs.pk, kProp, ref, it, fs.rn + s * kProp);
    __syncthreads();
    double sacc = 0.0;
    for (int s = lane; s < nsl; s += 32) sacc += fs.rn[s * kProp + warp];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sacc += __shfl_xor_sync(0xffffffffu, sacc, o);
    if (lane == 0) fs.above[warp] = sacc;
    __syncthreads();
    int pick = -1, im = 0;
    for (int i = 0; i < kProp; ++i) {
      if (pick < 0 && fs.pk[i] > pivot && fs.above[i] < target) pick = i;
      if (fs.pk[i] > fs.pk[im]) im = i;
    }
    // kMaxRounds is a safety bound only (each round raises the pivot and accepts with probability >= the top-p
    // mass share of the region); the argmax token always belongs to the top-p set.
    if (pick >= 0 || round >= kMaxRounds) {
      if (threadIdx.x == 0) fs.xs[j] = pick >= 0 ? key_id(fs.pk[pick]) : max(a.rinfo[row].token, 0);
      __syncthreads();
      return;
    }
    if (fs.pk[im] > pivot) pivot = fs.pk[im];
    for (int s = threadIdx.x; s < nsl; s += blockDim.x) fs.w[s] = fs.rn[s * kProp + im];
  }
}

[[maybe_unused]]
__global__ void __launch_bounds__(kPrepThreads) finalize_kernel(const __grid_constant__ Args a) {
  __shared__ FinShared fs;
  const int r = blockIdx.x;
  Req q;
  const bool ok = load_req(a, r, q);  // PDL rider: before griddepcontrol.wait (see load_params)
  q36k::pdl_wait_trigger();
  if (!ok) {
    if (threadIdx.x == 0) a.num_out[r] = 0;
    return;
  }
  int f, token;
  if (q.p.mode == kAll || q.p.mode == kTopP) {
    for (int jj = threadIdx.x >> 5; jj < q.n; jj += kPrepThreads / 32) row_sample(a, q, jj, fs);
    __syncthreads();
    for (f = 0;; ++f) {
      if (fs.xs[f] == -2) topp_rounds(a, q, f, fs);
      const int x = fs.xs[f];
      if (!(f < q.n - 1 && x >= 0 && x == q.drafts[f])) break;
    }
    token = max(fs.xs[f], 0);
  } else {
    f = accepted_count(a, q);
    const int row = q.start + f;
    const int32_t* sid = nullptr;
    const float* slq = nullptr;
    const int qn = (f < q.n - 1 && a.rinfo[row].qn > 0) ? draft_rec(a, q, f, sid, slq) : 0;
    const int excl = (f < q.n - 1 && qn == 0) ? q.drafts[f] : -1;
    const int mode = q.p.mode == kGreedy ? kGreedy : a.rinfo[row].mode;
    if (mode == kGreedy) {
      token = a.rinfo[row].token;
    } else {
      float best = -INFINITY;
      int barg = INT_MAX;
      const float lse = a.rinfo[row].lse;
      const uint32_t hp = mm_prefix(q.p.seed, q.pos0 + f);
      if (mode == kFast) {
        const int ns = a.rinfo[row].nsurv;
        for (int i = threadIdx.x; i < ns; i += blockDim.x) {
          const int id = a.surv_id[int64_t(row) * kExactK + i];
          if (id == excl) continue;
          float v = a.surv_val[int64_t(row) * kExactK + i];
          for (int s = 0; s < qn; ++s)
            if (sid[s] == id) v = resid(v, lse, slq[s]);
          if (v == -INFINITY) continue;
          const float g = v + gumbel(hp, id);
          if (better(g, id, best, barg)) {
            best = g;
            barg = id;
          }
        }
      } else {
        for (int c = threadIdx.x; c < a.nch; c += blockDim.x) {
          const float v = a.pval[int64_t(row) * a.nch + c];
          const int id = a.pid[int64_t(row) * a.nch + c];
          if (better(v, id, best, barg)) {
            best = v;
            barg = id;
          }
        }
        // The support of q (left out of the pass partials): survivors with their residual weights.
        if (int(threadIdx.x) < qn) {
          const int id = sid[threadIdx.x];
          if (id >= 0 && id < a.vocab) {
            float v = process_one(a, q, f, id);
            if (v > -INFINITY && key50(v, id) >= a.rinfo[row].thr) {
              v = resid(v, lse, slq[threadIdx.x]);
              const float g = v + gumbel(hp, id);
              if (v > -INFINITY && better(g, id, best, barg)) {
                best = g;
                barg = id;
              }
            }
          }
        }
      }
      block_argmax(best, barg, fs.redv, fs.redi);
      // Empty residual only by rounding (a rejection implies p > q somewhere): the row's argmax survivor.
      token = best > -INFINITY ? barg : max(a.rinfo[row].token, 0);
    }
  }
  if (threadIdx.x == 0) {
    int32_t* out = a.out_tokens + int64_t(r) * a.ld_out;
    uint32_t* obits = a.st.output_bits + int64_t(q.slot) * a.st.bits_stride;
    for (int i = 0; i <= f; ++i) {
      const int t = i < f ? q.drafts[i] : token;
      out[i] = t;
      atomicOr(&obits[t >> 5], 1u << (t & 31));
    }
    a.num_out[r] = f + 1;
    if (a.n_commit) a.n_commit[q.slot] = f + 1;
  }
}

// ---- Greedy argmax kernels (MTP drafts) -----------------------------------------------------------------------------

// One warp per 1024-token slice, all loads issued up front.
[[maybe_unused]]
__global__ void __launch_bounds__(kPrepThreads)
    argmax_slice_kernel(const __nv_bfloat16* logits, int64_t ld, int vocab, int nsl, float* wmax, int32_t* warg) {
  q36k::pdl_wait_trigger();
  const int slice = blockIdx.x * (kPrepThreads / 32) + (threadIdx.x >> 5), row = blockIdx.y, lane = threadIdx.x & 31;
  if (slice * kSlice >= vocab) return;
  const __nv_bfloat16* L = logits + int64_t(row) * ld;
  uint4 raw[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int t0 = slice * kSlice + j * 256 + lane * 8;
    if (t0 < vocab) raw[j] = __ldcs(reinterpret_cast<const uint4*>(L + t0));
  }
  float best = -INFINITY;
  int barg = INT_MAX;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int t0 = slice * kSlice + j * 256 + lane * 8;
    if (t0 < vocab) {
      float x[8];
      unpack8(raw[j], x);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float v = x[e] == x[e] ? x[e] : -INFINITY;
        if (better(v, t0 + e, best, barg)) {
          best = v;
          barg = t0 + e;
        }
      }
    }
  }
  warp_argmax(best, barg);
  if (lane == 0) {
    wmax[int64_t(row) * nsl + slice] = best;
    warg[int64_t(row) * nsl + slice] = barg;
  }
}

[[maybe_unused]]
__global__ void __launch_bounds__(kArgmaxMergeThreads)
    argmax_merge_kernel(const float* wmax, const int32_t* warg, int nsl, int split, int split_base, int32_t* out) {
  __shared__ float redv[8];
  __shared__ int redi[8];
  q36k::pdl_wait_trigger();
  const int row = blockIdx.x;
  float m = -INFINITY;
  int i = INT_MAX;
  for (int s = threadIdx.x; s < nsl; s += blockDim.x) {
    const float v = wmax[int64_t(row) * nsl + s];
    const int id = warg[int64_t(row) * nsl + s];
    if (better(v, id, m, i)) {
      m = v;
      i = id;
    }
  }
  block_argmax(m, i, redv, redi);
  if (threadIdx.x == 0) out[row] = m > -INFINITY ? (i < split ? i : split_base + (i - split)) : 0;
}

// ---- Slot initialization kernels ------------------------------------------------------------------------------------

[[maybe_unused]]
__global__ void slot_init_kernel(q36k_sample_state st, const int32_t* slots, const q36k_sample_slot_params* prm) {
  q36k::pdl_wait_trigger();
  const int i = blockIdx.x;
  const int s = slots[i];
  if (s < 0 || s >= st.num_slots) return;
  if (threadIdx.x == 0) {
    const q36k_sample_slot_params p = prm[i];
    st.temperature[s] = p.temperature;
    st.top_k[s] = p.top_k;
    st.top_p[s] = p.top_p;
    st.presence_penalty[s] = p.presence_penalty;
    st.repetition_penalty[s] = p.repetition_penalty;
    st.seed[s] = p.seed;
  }
  uint4* pb = reinterpret_cast<uint4*>(st.prompt_bits + int64_t(s) * st.bits_stride);
  uint4* ob = reinterpret_cast<uint4*>(st.output_bits + int64_t(s) * st.bits_stride);
  for (int64_t w = threadIdx.x; w < st.bits_stride / 4; w += blockDim.x) {
    pb[w] = make_uint4(0, 0, 0, 0);
    ob[w] = make_uint4(0, 0, 0, 0);
  }
}

[[maybe_unused]]
__global__ void slot_bits_kernel(q36k_sample_state st, const int32_t* slots, const int32_t* cu_prompt,
                                 const int32_t* prompt_ids, const int32_t* cu_output, const int32_t* output_ids) {
  q36k::pdl_wait_trigger();
  const int i = blockIdx.x;
  const int s = slots[i];
  if (s < 0 || s >= st.num_slots) return;
  const bool out = blockIdx.y == 1;
  const int32_t* cu = out ? cu_output : cu_prompt;
  const int32_t* ids = out ? output_ids : prompt_ids;
  if (!cu) return;
  uint32_t* bits = (out ? st.output_bits : st.prompt_bits) + int64_t(s) * st.bits_stride;
  const int b = cu[i], e = cu[i + 1];
  for (int t = b + blockIdx.z * blockDim.x + threadIdx.x; t < e; t += gridDim.z * blockDim.x) {
    const int id = ids[t];
    if (id >= 0 && id < st.vocab) atomicOr(&bits[id >> 5], 1u << (id & 31));
  }
}

// select_kernel<false>: verify pass; select_kernel<true>: draft pass.
template __global__ void select_kernel<false>(const __grid_constant__ Args);
template __global__ void select_kernel<true>(const __grid_constant__ Args);

}  // namespace
