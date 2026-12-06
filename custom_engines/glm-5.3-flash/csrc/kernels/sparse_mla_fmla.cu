// Sparse MLA attention of the step's own tokens through FlashMLA's SM100 sparse prefill kernel
// (fmla_fwd.cu): every token's visible cache rows are expanded to a row-id list (the dense prefix
// [0, position] while the token sees at most 512 complete pools, else the 512 selected pools' rows
// and the rows of its incomplete tail pool), then one CTA per token attends with all 64 heads.
#include <cstdlib>

#include "fmla.h"
#include "mla.h"
#include "pdl.cuh"

namespace glm {
namespace k {

namespace {
constexpr int kExpThreads = 256;

__device__ __forceinline__ int cache_row(const int* bt, int pos) {
  return bt[pos / kMlaBlock] * kMlaBlock + pos % kMlaBlock;
}
}  // namespace

// grid (T): token t's row ids -> idx[t][0, width) (valid prefix len[t], -1 after it)
__global__ void __launch_bounds__(kExpThreads) mla_expand_rows_kernel(
    int* __restrict__ idx, int* __restrict__ len, const int* __restrict__ sel, const MlaTokMeta meta,
    int width) {
  pdl_entry();
  const int t = blockIdx.x, tid = threadIdx.x;
  const int pos = meta.positions[t];
  const int* bt = meta.block_tables + (size_t)meta.token_seq[t] * meta.max_blocks;
  const int nc = (pos + 1) / kKpool;
  int* out = idx + (size_t)t * width;
  if (nc <= kSelPools) {  // dense: positions [0, pos]
    const int n = pos + 1;
    for (int r = tid; r < width; r += kExpThreads) out[r] = r < n ? cache_row(bt, r) : -1;
    if (tid == 0) len[t] = n;
    return;
  }
  // the selected (complete) pools: 4 consecutive rows each (a pool never straddles a page)
  const int* ts = sel + (size_t)t * kSelPools;
  for (int i = tid; i < kSelPools; i += kExpThreads) {
    const int r0 = cache_row(bt, ts[i] * kKpool);
    *reinterpret_cast<int4*>(out + kKpool * i) = make_int4(r0, r0 + 1, r0 + 2, r0 + 3);
  }
  // the incomplete tail pool nc: positions [4 nc, pos]
  const int tail = pos + 1 - nc * kKpool;
  for (int r = kSelPools * kKpool + tid; r < width; r += kExpThreads) {
    const int q = r - kSelPools * kKpool;
    out[r] = q < tail ? cache_row(bt, nc * kKpool + q) : -1;
  }
  if (tid == 0) len[t] = kSelPools * kKpool + tail;
}

// grid (T x nsplit): split s of token t (CTA t nsplit + s) -> idx[v][0, width) (len[v] valid): the
// token's rows [s base, (s + 1) base), the last split [s base, nrows), in sparse_mla_attn_kernel's
// order (row_of): the selected pools' rows (vis: the shared selection's visible pools), then the
// incomplete tail; the dense prefix while the token sees at most kSelPools complete pools. Groups
// of 4 rows (one pool, or 4 consecutive positions: never across a page) per thread step.
__global__ void __launch_bounds__(kExpThreads) mla_expand_split_kernel(
    int* __restrict__ idx, int* __restrict__ len, const int* __restrict__ sel, const MlaTokMeta meta,
    const int* __restrict__ vis, int nsplit, int base, int width) {
  pdl_entry();
  const int v = blockIdx.x, t = v / nsplit, s = v % nsplit, tid = threadIdx.x;
  const int pos = meta.positions[t];
  const int* bt = meta.block_tables + (size_t)meta.token_seq[t] * meta.max_blocks;
  const int ncand = vis ? vis[t] : (pos + 1) / kKpool;
  const bool sparse = ncand > kSelPools;
  const int nrows = sparse ? kSelPools * kKpool + (pos + 1 - ncand * kKpool) : pos + 1;
  const int r0 = s * base, r1 = s == nsplit - 1 ? nrows : min(nrows, r0 + base);
  const int n = max(0, r1 - r0);
  const int* ts = sel + (size_t)t * kSelPools;
  int* out = idx + (size_t)v * width;
  for (int g = tid; g < width / kKpool; g += kExpThreads) {
    const int r = r0 + g * kKpool;  // (r0 and base are multiples of 64)
    int4 q = make_int4(-1, -1, -1, -1);
    if (g * kKpool < n) {
      int p;
      if (!sparse)
        p = r;
      else if (r < kSelPools * kKpool)
        p = ts[r / kKpool] * kKpool;
      else
        p = ncand * kKpool + (r - kSelPools * kKpool);
      const int c = cache_row(bt, p);
      const int lim = n - g * kKpool;  // valid rows of this group
      q = make_int4(c, lim > 1 ? c + 1 : -1, lim > 2 ? c + 2 : -1, lim > 3 ? c + 3 : -1);
    }
    *reinterpret_cast<int4*>(out + kKpool * g) = q;
  }
  if (tid == 0) len[v] = n;
}

void mla_expand_rows(int* idx, int* len, const int* sel, const MlaTokMeta& meta, int T, int width,
                     cudaStream_t st) {
  if (T <= 0) return;
  launch_pdl(mla_expand_rows_kernel, dim3(T), dim3(kExpThreads), 0, st, idx, len, sel, meta, width);
}

size_t sparse_mla_fmla_ws_bytes(int T, int H) {
  const size_t idx = (size_t)T * kFmlaRows * sizeof(int);
  return idx + (size_t)T * sizeof(int) + 2 * (size_t)T * H * sizeof(float) + 1024;
}

// GLM_MLA_FMLA: 0 off; 1 attention DP only (64 local heads: rows expanded per token); 2 (default) also
// the query-tiled union kernel for fewer local heads (tensor parallel)
static int fmla_mode() {
  static const int mode = [] {
    const char* e = getenv("GLM_MLA_FMLA");
    return e ? atoi(e) : 2;
  }();
  return mode;
}

bool sparse_mla_fmla_on(int H) { return fmla_mode() > 0 && H == 64; }

// GLM_MLA_FMLA_DEC: 1 (default) the split-KV FlashMLA decode attention for 64 local heads, 0 off
static bool fmla_dec_on() {
  static const bool on = [] {
    const char* e = getenv("GLM_MLA_FMLA_DEC");
    return !(e && e[0] == '0');
  }();
  return on;
}

// row groups of 64 (FlashMLA's k-block) of the kSelPools x kKpool selected rows a split takes
static int dec_base(int nsplit) {
  const int nblk = kSelPools * kKpool / 64;
  return (nblk + nsplit - 1) / nsplit * 64;
}

int sparse_mla_fmla_dec_splits(int T, int sm_count) {
  static const int cap = [] {  // GLM_MLA_FMLA_DEC_SPLITS: at most this many splits
    const char* e = getenv("GLM_MLA_FMLA_DEC_SPLITS");
    return e ? std::max(1, std::min(kMaxAttnSplits, atoi(e))) : kMaxAttnSplits;
  }();
  int s = std::max(1, std::min(cap, sm_count / std::max(T, 1)));
  // no split left without a full block range: base rounds up, so recount
  return (kSelPools * kKpool + dec_base(s) - 1) / dec_base(s);
}

size_t sparse_mla_fmla_dec_ws_bytes(int T, int nsplit) {
  const size_t width = (size_t)dec_base(nsplit) + 64;  // (+ the tail pool's rows in the last split)
  return (size_t)T * nsplit * width * sizeof(int) + ((size_t)T * nsplit * sizeof(int) + 255) / 256 * 256;
}

bool sparse_mla_attn_fmla_decode(bf16* out, const bf16* q, const bf16* cache, int64_t cache_rows,
                                 const int* sel, const MlaTokMeta& meta, const int* vis, int T, int H,
                                 float scale, int nsplit, float* partial_ws, size_t partial_blocks,
                                 void* ws, size_t ws_bytes, cudaStream_t st) {
  // GLM_MLA_FMLA_DEC_MIN_T (default 4): fewer tokens stay on the engine's kernel (the chained MTP
  // passes' 1-3 tokens: its 64-192 CTAs in one wave take 13.7-15.3 us per call, this path ~19-21)
  static const int min_t = [] {
    const char* e = getenv("GLM_MLA_FMLA_DEC_MIN_T");
    return e ? std::max(1, atoi(e)) : 4;
  }();
  if (!fmla_dec_on() || H != 64 || T < min_t || nsplit < 1 || nsplit > kMaxAttnSplits ||
      ws == nullptr || partial_ws == nullptr || cache_rows <= 0 || cache_rows > (int64_t)0x7fffffff ||
      (size_t)T * (H / 16) * nsplit > partial_blocks || sparse_mla_fmla_dec_ws_bytes(T, nsplit) > ws_bytes)
    return false;
  const int base = dec_base(nsplit), width = base + 64, V = T * nsplit;
  int* idx = static_cast<int*>(ws);
  int* len = reinterpret_cast<int*>(static_cast<uint8_t*>(ws) + (size_t)V * width * sizeof(int));
  launch_pdl(mla_expand_split_kernel, dim3(V), dim3(kExpThreads), 0, st, idx, len, sel, meta, vis,
             nsplit, base, width);
  FmlaFwdArgs a;
  a.s_q = V;
  a.s_kv = (int)cache_rows;
  a.h_q = H;
  a.topk = width;
  a.sm_scale = scale;
  a.q = q;
  a.stride_q_s_q = H * kLatent;
  a.stride_q_h_q = kLatent;
  a.kv = cache;
  a.stride_kv_s_kv = kLatent;
  a.indices = idx;
  a.stride_indices_s_q = width;
  a.topk_length = len;
  a.q_div = nsplit;
  a.partial_ws = partial_ws;
  a.stream = st;
  fmla_sparse_fwd_split(a);
  mla_attn_combine(out, partial_ws, T, H, nsplit, st);
  return true;
}

bool sparse_mla_attn_fmla_tiled(bf16* out, const bf16* q, int64_t q_rows, const bf16* cache,
                                int64_t cache_rows, const int* sel, const MlaTokMeta& meta,
                                const int2* tiles, int ntiles, int H, int max_pools, float scale,
                                void* ws, size_t ws_bytes, cudaStream_t st) {
  if (fmla_mode() < 2 || H < 8 || 64 % H != 0 || ntiles <= 0 || q_rows <= 0 || cache_rows <= 0 ||
      cache_rows > (int64_t)0x7fffffff || ws == nullptr ||
      (size_t)ntiles * sparse_mla_union_ws_bytes(H) > ws_bytes)
    return false;
  sparse_mla_union(ws, sel, meta, tiles, ntiles, H, max_pools, st);
  FmlaUnionArgs a;
  a.tiles = tiles;
  a.ntiles = ntiles;
  a.H = H;
  a.sm_scale = scale;
  a.q = q;
  a.q_rows = q_rows;
  a.kv = cache;
  a.kv_rows = cache_rows;
  a.ws = ws;
  a.union_bytes = (int)sparse_mla_union_ws_bytes(H);
  a.union_cap = sparse_mla_union_capacity(H);
  a.positions = meta.positions;
  a.out = out;
  a.stream = st;
  fmla_sparse_union_fwd(a);
  return true;
}

// GLM_MLA_FMLA_SPLIT: 0 off (decode stays on sparse_mla_attn's per-token split-KV kernel)
bool sparse_mla_fmla_split_on() {
  static const bool on = [] {
    const char* e = getenv("GLM_MLA_FMLA_SPLIT");
    return !(e && e[0] == '0');
  }();
  return on;
}

int sparse_mla_fmla_split_splits(int ntiles, int T, int sm_count, int partial_blocks) {
  static const int cap = [] {  // GLM_MLA_FMLA_SPLIT_MAX: at most this many splits
    const char* e = getenv("GLM_MLA_FMLA_SPLIT_MAX");
    return e ? std::max(1, std::min(kMaxAttnSplits, atoi(e))) : kMaxAttnSplits;
  }();
  int s = std::min(cap, sm_count / std::max(ntiles, 1));
  if (partial_blocks > 0) s = std::min(s, partial_blocks / std::max(T, 1));
  return std::max(1, s);
}

bool sparse_mla_attn_fmla_split(bf16* out, const bf16* q, int64_t q_rows, const bf16* cache,
                                int64_t cache_rows, const int* sel, const MlaTokMeta& meta,
                                const int2* tiles, int ntiles, int T, int H, int max_pools,
                                float scale, void* ws, size_t ws_bytes, float* partial_ws,
                                size_t partial_blocks, int nsplit, cudaStream_t st) {
  if (!sparse_mla_fmla_split_on() || H != 16 || ntiles <= 0 || nsplit < 2 ||
      nsplit > kMaxAttnSplits || q_rows <= 0 || cache_rows <= 0 ||
      cache_rows > (int64_t)0x7fffffff || ws == nullptr || partial_ws == nullptr ||
      (size_t)ntiles * sparse_mla_union_ws_bytes(H) > ws_bytes ||
      (size_t)T * nsplit > partial_blocks)
    return false;
  // GLM_MLA_UNION_PRE (default 1): the attention's prologue before its PDL wait when the pre-pass
  // triggers it after its own wait
  static const bool upre = [] {
    const char* e = getenv("GLM_MLA_UNION_PRE");
    return !(e && e[0] == '0');
  }();
  const bool late = sparse_mla_union_dec(ws, sel, meta, tiles, ntiles, H, max_pools, st);
  FmlaUnionArgs a;
  a.pre = late && upre;
  a.tiles = tiles;
  a.ntiles = ntiles;
  a.H = H;
  a.sm_scale = scale;
  a.q = q;
  a.q_rows = q_rows;
  a.kv = cache;
  a.kv_rows = cache_rows;
  a.ws = ws;
  a.union_bytes = (int)sparse_mla_union_ws_bytes(H);
  a.union_cap = sparse_mla_union_capacity(H);
  a.positions = meta.positions;
  a.out = out;
  a.stream = st;
  a.nsplit = nsplit;
  a.partial_ws = partial_ws;
  fmla_sparse_union_fwd(a);
  mla_attn_combine(out, partial_ws, T, H, nsplit, st);
  return true;
}

bool sparse_mla_attn_fmla(bf16* out, const bf16* q, const bf16* cache, int64_t cache_rows,
                          const int* sel, const MlaTokMeta& meta, int T, int H, float scale,
                          void* ws, size_t ws_bytes, int num_sm, cudaStream_t st) {
  if (!sparse_mla_fmla_on(H) || T <= 0 || ws == nullptr || cache_rows <= 0 ||
      cache_rows > (int64_t)0x7fffffff || sparse_mla_fmla_ws_bytes(T, H) > ws_bytes)
    return false;
  uint8_t* w = static_cast<uint8_t*>(ws);
  int* idx = reinterpret_cast<int*>(w);
  w += (size_t)T * kFmlaRows * sizeof(int);
  int* len = reinterpret_cast<int*>(w);
  w += ((size_t)T * sizeof(int) + 255) / 256 * 256;
  float* mlog = reinterpret_cast<float*>(w);
  float* lse = mlog + (size_t)T * H;
  mla_expand_rows(idx, len, sel, meta, T, kFmlaRows, st);
  FmlaFwdArgs a;
  a.s_q = T;
  a.s_kv = (int)cache_rows;
  a.h_q = H;
  a.topk = kFmlaRows;
  a.sm_scale = scale;
  a.q = q;
  a.stride_q_s_q = H * kLatent;
  a.stride_q_h_q = kLatent;
  a.kv = cache;
  a.stride_kv_s_kv = kLatent;
  a.indices = idx;
  a.stride_indices_s_q = kFmlaRows;
  a.topk_length = len;
  a.out = out;
  a.max_logits = mlog;
  a.lse = lse;
  a.num_sm = num_sm;
  a.stream = st;
  fmla_sparse_fwd(a);
  return true;
}

}  // namespace k
}  // namespace glm
