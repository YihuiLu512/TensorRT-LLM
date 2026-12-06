// Sparse MLA (DSA with a pool-compressed indexer) kernels over a paged latent cache.
#pragma once

#include "../common.h"

namespace glm {
namespace k {

// Paged cache geometry shared by all MLA layers.
constexpr int kMlaBlock = 64;    // tokens per cache page
constexpr int kLatent = 512;     // kv_lora_rank
constexpr int kIdxDim = 128;     // indexer head dim
constexpr int kKpool = 4;
constexpr int kPoolsPerPage = kMlaBlock / kKpool;  // pool keys per cache page
constexpr int kKgRow = 2 * kIdxDim;               // indexer [k | gate] of one token
constexpr int kKgRing = 16;  // per-sequence ring of the latest positions' [k | gate] (>= 4 + 2 MTP drafts span)
constexpr int kSelPools = 512;   // index_topk / kpool
constexpr int kIdxHeads = 32;    // indexer heads
// selected rows incl. the tail of the incomplete pool; + 4: the chained MTP passes attend a
// selection shared from an earlier position plus every row since (sparse_mla_attn vis)
constexpr int kMaxRows = kSelPools * kKpool + kKpool - 1 + 4;
constexpr int kMaxAttnSplits = 16;

// Per-token metadata of a packed batch (device pointers, T tokens).
struct MlaTokMeta {
  const int* token_seq;     // [T] sequence index of each token
  const int* positions;     // [T] cache position of each token
  const int* block_tables;  // [B, max_blocks] page ids
  int max_blocks;
  // nonzero: token_seq / positions / block_tables were written before the step (host uploads),
  // so decode kernels may read them (and earlier steps' cache rows) before their PDL wait
  int pre = 0;
};

// Cache layout per MLA layer: latent rows [pages * 64, 512] and pool keys [pages * 16, 128] (the
// indexer key of pool j, tokens [4j, 4j + 4), is computed once the pool is complete). A token's
// indexer [k | gate] is only needed until its pool completes: the step's rows go to kg_step
// [T, 256] and the latest positions of every sequence to kg_ring [slots, kKgRing, 256].
// Per step and layer: mla_append, kpool_update, kg_ring_store.
// Write the step's latent rows and its indexer [k | gate] rows (kg_step).
// latent: [T, 512] bf16 (normalized); kgw: [T, ld_kgw] fp32 indexer projection whose columns
// [0, 128) are k (LayerNorm applied here) and [128, 256) the pool-compression gate.
void mla_append(bf16* latent_cache, bf16* kg_step, const bf16* latent, const float* kgw,
                int ld_kgw, const bf16* kn_w, const bf16* kn_b, const MlaTokMeta& meta, int T,
                cudaStream_t st);

// Compute the pool key of every pool completed by a token of this step (its tokens' [k | gate]
// from kg_step, or from the ring for positions of earlier steps).
// mla_append + kpool_update + kg_ring_store in one single-CTA launch for steps of at most 16
// tokens (bitwise the three kernels; returns false, nothing launched, for more tokens); latent
// nullptr: only the indexer's part (the norms wrote the latent rows into the cache)
constexpr int kCacheFuseMaxT = 32;  // (decode with MTP 3: up to 8 sequences)
bool mla_cache_update(bf16* latent_cache, bf16* pool_cache, bf16* kg_ring, const bf16* latent,
                      const float* kgw, int ld_kgw, const bf16* kn_w, const bf16* kn_b,
                      const bf16* ape, const MlaTokMeta& meta, int T, cudaStream_t st);
void kpool_update(bf16* pool_cache, const bf16* kg_ring, const bf16* kg_step, const bf16* ape,
                  const MlaTokMeta& meta, int T, cudaStream_t st);
// Then keep the latest positions' [k | gate] of every sequence in its ring.
void kg_ring_store(bf16* kg_ring, const bf16* kg_step, const MlaTokMeta& meta, int T,
                   cudaStream_t st);

// For tokens with more than 512 complete pools, score the pools and select the top 512.
// q_idx: [T, 32, 128] bf16; w: head weights (fp32, row stride ld_w); scores: [T, max_pools]
// scratch; sel: [T, 512] selected pool ids. Tokens with <= 512 pools are skipped (dense).
void kpool_select(int* sel, float* scores, const bf16* q_idx, const float* w, int ld_w,
                  const bf16* pool_cache, const MlaTokMeta& meta, int T, int max_pools,
                  int idx_heads, cudaStream_t st);
// The top-k selection alone over precomputed score rows ([T, stride] floats, token t's first
// (positions[t] + 1) / kKpool entries valid): what kpool_select / kpool_select_tiled launch after scoring.
void kpool_topk(int* sel, const float* scores, const MlaTokMeta& meta, int T, int stride,
                cudaStream_t st);
// The same with query tiles (tiles[i] = {first token, count}: <= 8 consecutive tokens of one
// sequence, e.g. a decode sequence's token and MTP drafts) so that pool keys are streamed once per
// tile, for the tokens [row0, row0 + ntok) that the tiles cover. meta, q_idx, w, sel and tiles use
// absolute token indices; score rows are relative to row0 with row length stride (>= the pools of
// every covered token), ntok * stride floats of scratch.
// q_rows / pool_rows: rows (of 128 values) of the q_idx and pool_cache buffers; with both known the
// scoring runs on the tcgen05 tensor cores (kpool_score_umma; GLM_KPOOL_UMMA=0 turns it off)
std::vector<unsigned long long> kpool_stamps();  // (GLM_KP_STAMPS diag builds)
std::vector<unsigned long long> mla_stamps();   // (GLM_MLA_STAMPS diag builds: attention / top-k CTA records)
void kpool_select_tiled(int* sel, float* scores, const bf16* q_idx, const float* w, int ld_w,
                        const bf16* pool_cache, const MlaTokMeta& meta, const int2* tiles,
                        int ntiles, int row0, int ntok, int stride, int idx_heads,
                        cudaStream_t st, int64_t q_rows = 0, int64_t pool_rows = 0,
                        cudaEvent_t score_done = nullptr,  // (recorded between scoring and top-k)
                        bool score_only = false);          // (no top-k: sparse_mla_attn_sel selects)
// Attention DP prefill split: whole cache pages (page_elems bf16 each: pool keys or latent rows),
// contiguous in staging order. stages[s] = {block-table row, pages, first staging page} (ascending
// first staging page): page p of the row's block table goes to staging page stages[s].z + p;
// pages = all staged pages.
void cache_stage(bf16* dst, const bf16* cache, size_t page_elems, const int* block_tables,
                 int max_blocks, const int4* stages, int nstages, int pages, cudaStream_t st);
// The same for page ranges: ranges[s] = {block-table row, first page, end page, first staging page of
// the row}: pages [first, end) of the row go to staging pages base + p; max_pages >= end - first.
void cache_stage_range(bf16* dst, const bf16* cache, size_t page_elems, const int* block_tables,
                       int max_blocks, const int4* ranges, int nranges, int max_pages, cudaStream_t st);
// Attention DP prefill context pre-copy: pages [y, z) of block-table row x (ranges[s] = {row, first,
// end, first staging page w}) of one MLA layer's pool-key and latent caches stored straight into up to
// 3 other GPUs' staging buffers (pool_dst[i] / lat_dst[i] at staging page w + page; peer access) by
// `ctas` CTAs, one page per CTA iteration with all of its loads in flight before the stores; each CTA
// ends with a system-scope fence. No waiting: only loads and peer stores.
void ms_push_layer(bf16* const* pool_dst, bf16* const* lat_dst, int ndst, const bf16* pool_cache,
                   const bf16* lat_cache, const int* block_tables, int max_blocks, const int4* ranges, int nranges,
                   int max_pages, int ctas, cudaStream_t st);
// Launches the context pre-copy's kernels (ms_push_layer, cache_stage_range, ms_flag_set / _wait) once
// with no work (zero_range: a device {0, 0, 0, 0}; flag0: a flag holding 0), so that none is loaded
// lazily inside a step.
void ms_warm(const int4* zero_range, uint32_t* flag0, cudaStream_t st);
// (tests) PDL predecessor writing late: dependents launch at its start, dst <- src (bytes % 16 == 0) after spin_ns;
// count (optional): then add to *count (fenced for the generic and async proxies: a rows-ready count)
void pdl_late_copy(void* dst, const void* src, size_t bytes, unsigned spin_ns, cudaStream_t st,
                   unsigned* count = nullptr, unsigned add = 0);
// Cross-GPU flags (attention DP prefill context copies): ms_flag_set stores v to each of n flags
// (other GPUs' memory, peer access) with release semantics at system scope; ms_flag_wait is a one-CTA
// kernel that returns once *flag >= v (acquire), so the stream's later kernels see what preceded the
// store on the writer's stream.
void ms_flag_set(uint32_t* const* flags, int n, uint32_t v, cudaStream_t st);
void ms_flag_wait(const uint32_t* flag, uint32_t v, cudaStream_t st);
// Diagnostic: adds to *count the 16-byte words of a and b (n bf16, n % 8 == 0) that differ.
void count_diff16(const bf16* a, const bf16* b, size_t n, unsigned long long* count, cudaStream_t st);
// The decode query path in one launch (mla_qba.cu): q_nope = q_resid x W_qb^T (bf16, [M, H x nope]) and
// q_lat[t, h] = q_nope[t, h] x w_kc[h] over w_kcT ([H][kl][nope]) into q_lat ([M, ldo], head h at h x kl),
// bitwise gemv_pre(q_b) + the head-batched gemv_pre(absorb); M <= 8, q_lora 1536, nope 256, kv_lora 512.
// false (nothing launched) for other shapes.
bool mla_qba_fits(int M, int H, int ql, int nope, int kl);
std::vector<unsigned long long> qba_stamps();  // (GLM_QBA_STAMPS diag builds: per-CTA records + count)
// NQ (the chained MTP passes with the shared selection, whose q_resid feeds nothing else; GLM_MTP_QN): mla_qba takes
// qkv_a's raw rows (q_resid = the rows' q_a part at stride ldq) and normalizes them itself, and one of its CTAs writes
// the latent rows into the cache: both as mla_qkv_norm computes them (its thread mapping at 256 threads, its block
// sums and arithmetic: bitwise), so that mla_qkv_norm does not run (one dependent hop fewer)
struct QbaNorm {
  const bf16* wq = nullptr;    // [q_lora] q_a_norm
  const bf16* x_kv = nullptr;  // the rows' kv_a part (stride ldq)
  const bf16* wkv = nullptr;   // [kv_lora] kv_a_norm
  bf16* kv_cache = nullptr;    // the latent cache: each row's position
  MlaTokMeta cm{};
  float eps = 0.f;
};
bool mla_qba(const bf16* q_resid, int ldq, const bf16* w_qb, const bf16* w_kcT, bf16* q_lat, int ldo,
             int M, int H, cudaStream_t st, unsigned* done = nullptr, bool early = false,
             const QbaNorm* nq = nullptr);
// early: the next kernel launched at this one's start (as GLM_MLA_QBA_EARLY=1, for this launch)
// done (the SIG instance, for sparse_mla_attn_sel): every CTA adds 1 to *done once its q_lat stores are visible (4 x H
// CTAs); only with the default forms (GLM_MLA_QBA_QX / _TMAP on): mla_qba_sig_ok()
bool mla_qba_sig_ok();
void mla_qba_preload();  // (every instance configured and loaded: before a launch that waits for one)
// Query-tiled scoring on SM100 (tcgen05.mma, TMA): false if off or the buffer sizes are unknown.
bool kpool_score_umma(float* scores, const bf16* q_idx, int64_t q_rows, const float* w, int ld_w,
                      const bf16* pool_cache, int64_t pool_rows, const MlaTokMeta& meta,
                      const int2* tiles, int ntiles, int row0, int stride, cudaStream_t st);
// (tests) the PQ instance of the decode scoring on / off (default: GLM_KPOOL_PQ, on)
void set_kpool_pq(int on);
// (tests) the decode range top-k's LONG instance on / off (GLM_TOPK_LONG; default on): rows of 32,768 < n <= 131,072
// pools by the range select (on) or the radix select (off)
void set_topk_long(int on);

// Sparse attention over the selected latent rows (or all rows when the token sees <= 512
// complete pools). q: [T, H, 512] absorbed queries; out: [T, H, 512] bf16. H <= 64 (CTAs of 16
// heads). nsplit > 1: split-KV over each token's rows (flash-decoding) with a combine pass; ws
// holds sparse_mla_ws_floats(T, nsplit, H) floats. sparse_mla_splits picks nsplit for T tokens
// (x head groups) with at most max_rows visible rows.
int sparse_mla_splits(int T, int sm_count, int max_rows, int ws_ctas = 0, int budget_dflt = 0);
size_t sparse_mla_ws_floats(int T, int nsplit, int H);
// vis (optional, [T]): the complete pools a shared selection was taken over (index-share of the MTP
// draft loop): rows sel x 4 + every row from vis x 4 to the token's position (no selection:
// vis <= kSelPools, all rows); null: vis = (position + 1) / kKpool
void sparse_mla_attn(bf16* out, const bf16* q, const bf16* latent_cache, const int* sel,
                     const MlaTokMeta& meta, int T, int H, float scale, cudaStream_t st,
                     int nsplit = 1, float* ws = nullptr, const int* vis = nullptr);
// The same split-KV attention in thread-block clusters of the nsplit CTAs of each (token, head group):
// the partials are combined inside the cluster (bitwise sparse_mla_attn's split + combine with the
// same nsplit; no workspace, no combine launch). False (nothing launched) unless 2 <= nsplit <= 16
// and T x head-group clusters of nsplit CTAs fit on the GPU at once.
// pre (with vis; the CLW instance, mode >= 2): the chained MTP passes' PRE instance (the row table and the gathers
// before the PDL wait, the own row after it: see mla.cu; the caller guarantees that the pass's earlier kernels'
// inputs of the row table are final when the grid starts); bitwise the CLW instance.
bool sparse_mla_attn_cl(bf16* out, const bf16* q, const bf16* latent_cache, const int* sel,
                        const MlaTokMeta& meta, int T, int H, float scale, cudaStream_t st, int nsplit,
                        const int* vis = nullptr, bool pre = false);
// The decode top-k and the CLW attention (16 splits) in one launch of T 16-CTA clusters (decode steps of <= 7 tokens
// of 16 local heads, max_pools - 1 <= 32768): launched after kpool_select_tiled(score_only) on the scoring's stream;
// the cluster selects the top 512 of each token's score row (scores [T, stride]; the set of every select, ties by
// pool index, ascending pool order into sel [T, 512]) and gathers the rows, then waits until cnt[0] reaches
// cnt_target (mla_qba's SIG instance: q of every head in q) and attends: bitwise sparse_mla_attn_cl (mode 3) on that
// sel. cnt [2] zeroed before the first launch (each launch leaves it zeroed). *pev: see mla.cu. False: nothing launched.
// race_ns (tests only: tests/test_sel_race.py): the radix select's last CTA of every cluster reads the last round's
// histograms that many ns late.
bool sparse_mla_sel_fits(int T, int H, int max_pools);
bool sparse_mla_attn_sel(bf16* out, const bf16* q, const bf16* latent_cache, int* sel, const MlaTokMeta& meta,
                         int T, int H, float scale, cudaStream_t st, const float* scores, int stride, int max_pools,
                         unsigned* cnt, int cnt_target, cudaEvent_t* pev = nullptr, int race_ns = 0);
// both: the rows as one bulk copy each (TMA forms, GLM_MLA_ATTN_TMA, default 1; 0: cp.async); the cluster
// form's scores by rows per warp (FA, GLM_MLA_ATTN_FA, default 1, with TMA): bitwise the same;
// set_attn_tma(form: 0, 1 TMA, 3 TMA + FA) overrides the environment (tests)
void set_attn_tma(int form);
// set_attn_clw(mode: 0 off, 1 default, 2 always at the given split count, 3 always at the largest fitting count): the FA
// cluster form at split counts that need not divide the 16 heads (GLM_MLA_ATTN_CLW; tests)
void set_attn_clw(int mode);

// Query-tiled variant for steps with several consecutive tokens per sequence (prefill chunks, MTP
// verification): tiles[i] = {first token, count} with count <= sparse_mla_tile_tokens(H)
// consecutive tokens of one sequence; the union of their visible rows is streamed once.
// max_pools: upper bound of pool ids (max_seq_len / kKpool + 1).
int sparse_mla_tile_tokens(int H);
// q_rows / cache_rows: rows (of 512 values) of the q and latent cache buffers, ws: scratch of
// ws_bytes for the tiles' pool unions; with them (and H dividing 64, H >= 8) the attention runs
// on the tcgen05 tensor cores (sparse_mla_attn_umma; GLM_MLA_UMMA=0 turns it off).
void sparse_mla_attn_tiled(bf16* out, const bf16* q, const bf16* latent_cache, const int* sel,
                           const MlaTokMeta& meta, const int2* tiles, int ntiles, int H,
                           int max_pools, float scale, cudaStream_t st, int64_t q_rows = 0,
                           int64_t cache_rows = 0, void* ws = nullptr, size_t ws_bytes = 0);
bool sparse_mla_attn_umma(bf16* out, const bf16* q, int64_t q_rows, const bf16* cache,
                          int64_t cache_rows, const int* sel, const MlaTokMeta& meta,
                          const int2* tiles, int ntiles, int H, int max_pools, float scale,
                          void* ws, size_t ws_bytes, cudaStream_t st);
// The same over FlashMLA's SM100 sparse prefill kernel (sparse_mla_fmla.cu; 64 local heads, one CTA
// per token): each token's visible rows are expanded to a list of kFmlaRows cache row ids (the 512
// selected pools' rows + <= 3 rows of its incomplete pool, or the dense prefix), -1 padded, into
// ws (sparse_mla_fmla_ws_bytes). False (nothing launched) when off (GLM_MLA_FMLA=0), H != 64 or
// ws is too small.
constexpr int kFmlaRows = 2112;  // >= kSelPools * kKpool + kKpool - 1, a multiple of 64
void mla_expand_rows(int* idx, int* len, const int* sel, const MlaTokMeta& meta, int T, int width,
                     cudaStream_t st);
size_t sparse_mla_fmla_ws_bytes(int T, int H);
bool sparse_mla_fmla_on(int H);
// Decode (attention DP, 64 local heads, few tokens): FlashMLA's kernel split-KV over the token's
// rows as sparse_mla_attn orders them (vis: the chained MTP passes' shared selection, as there):
// T x nsplit CTAs, split s of a token takes rows [s base, (s + 1) base) (the last one the rest), the
// partials into partial_ws (sparse_mla_attn's layout, T x 4 x nsplit blocks of 16 x 514 floats)
// and mla_attn_combine. nsplit 0: picked to fill one wave of sm_count CTAs (<= kMaxAttnSplits).
// Row lists in ws (sparse_mla_fmla_dec_ws_bytes). False (nothing launched) when off
// (GLM_MLA_FMLA_DEC=0), H != 64, T < GLM_MLA_FMLA_DEC_MIN_T (4), or a buffer is short.
int sparse_mla_fmla_dec_splits(int T, int sm_count);
size_t sparse_mla_fmla_dec_ws_bytes(int T, int nsplit);
bool sparse_mla_attn_fmla_decode(bf16* out, const bf16* q, const bf16* cache, int64_t cache_rows,
                                 const int* sel, const MlaTokMeta& meta, const int* vis, int T, int H,
                                 float scale, int nsplit, float* partial_ws, size_t partial_blocks,
                                 void* ws, size_t ws_bytes, cudaStream_t st);
// out[t, h] = the splits' partials (sparse_mla_attn's split-KV layout) combined
void mla_attn_combine(bf16* out, const float* ws, int T, int H, int nsplit, cudaStream_t st);
// Decode (tensor parallel, 16 local heads, the step's sequences of 4 tokens): FlashMLA's union kernel
// (fmla_union.cu) on one query tile per sequence (its tokens x heads = 64 rows, the union of their
// pools streamed once), split-KV: CTA (tile, s) takes the s-th of nsplit ranges of the union's 64-row
// blocks, partials into partial_ws (T x nsplit blocks of 16 x 514 floats, partial_blocks of them),
// then mla_attn_combine. The union in ws (ntiles x sparse_mla_union_ws_bytes(16)) by
// sparse_mla_union_dec (sparse_mla_union's layout for tiles of <= 4 tokens: short dependency chains).
// False (nothing launched) when off (GLM_MLA_FMLA_SPLIT=0), H != 16, nsplit < 2 or a buffer is short.
bool sparse_mla_union_dec(void* ws, const int* sel, const MlaTokMeta& meta, const int2* tiles,
                          int ntiles, int H, int max_pools, cudaStream_t st);
bool sparse_mla_fmla_split_on();
int sparse_mla_fmla_split_splits(int ntiles, int T, int sm_count, int partial_blocks);
bool sparse_mla_attn_fmla_split(bf16* out, const bf16* q, int64_t q_rows, const bf16* cache,
                                int64_t cache_rows, const int* sel, const MlaTokMeta& meta,
                                const int2* tiles, int ntiles, int T, int H, int max_pools,
                                float scale, void* ws, size_t ws_bytes, float* partial_ws,
                                size_t partial_blocks, int nsplit, cudaStream_t st);
// sparse_mla_attn_umma's union pre-pass alone (its workspace layout is read by the FlashMLA tiled path)
size_t sparse_mla_union_ws_bytes(int H);
int sparse_mla_union_capacity(int H);
void sparse_mla_union(void* ws, const int* sel, const MlaTokMeta& meta, const int2* tiles,
                      int ntiles, int H, int max_pools, cudaStream_t st);
// FlashMLA's kernel on the query tiles (64 / H tokens x H heads per CTA, the tiles' pool unions):
// the tensor-parallel case (H = 16); false (nothing launched) when off (GLM_MLA_FMLA < 2) or ws is short
bool sparse_mla_attn_fmla_tiled(bf16* out, const bf16* q, int64_t q_rows, const bf16* cache,
                                int64_t cache_rows, const int* sel, const MlaTokMeta& meta,
                                const int2* tiles, int ntiles, int H, int max_pools, float scale,
                                void* ws, size_t ws_bytes, cudaStream_t st);
bool sparse_mla_attn_fmla(bf16* out, const bf16* q, const bf16* cache, int64_t cache_rows,
                          const int* sel, const MlaTokMeta& meta, int T, int H, float scale,
                          void* ws, size_t ws_bytes, int num_sm, cudaStream_t st);

// Prefix cache host tier: copy whole cache pages (latent rows and pool keys of each of the L MLA
// layers; ptrs: L latent arrays, then L pool-key arrays) between the GPU cache and mapped pinned
// host memory laid out [page][layer][latent rows | pool keys]. pairs: n (GPU page, host page).
void kv_page_xfer(const int2* pairs, int n, bf16* const* ptrs, int L, uint8_t* host,
                  size_t page_bytes, bool to_host, cudaStream_t st);

}  // namespace k
}  // namespace glm
