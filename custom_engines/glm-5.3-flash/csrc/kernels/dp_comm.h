// MoE token exchange for attention data parallelism (one process, NVLink peer memory).
//
// Every attention-DP rank runs its own tokens through attention; each MoE layer gathers the
// tokens of all ranks (FP8 activations, block scales, routing ids and weights), every rank
// computes its experts' share for all gathered tokens, and the combined expert outputs are
// reduce-scattered back to the ranks owning the tokens.
//
// Small exchanges (every rank <= kDpLamportTokens tokens, i.e. decode / MTP steps) use Lamport
// kernels: receive buffers are pre-filled with a sentinel word and the data itself is the
// synchronization; three buffers rotate with a per-rank call epoch and each call clears the
// previous call's region. Larger exchanges use NCCL all-gather / reduce-scatter on rank-padded
// layouts.
#pragma once

#include "../common.h"

namespace glm {
namespace k {

constexpr int kDpMax = 8;
// Call state of one exchange (gather or combine), zero-initialized words: the v1 kernels use the
// first three (epoch, rows, block counter), the v2 kernels (default; GLM_DP_V2=0: v1) one
// {epoch, rows} slot per block.
constexpr int kDpSlots = 1024;
constexpr int kDpStateWords = 2 * kDpSlots;
constexpr int kDpLamportTokens = 1024;  // per-rank tokens up to which the Lamport kernels run

// Tokens of every DP rank in one exchange.
struct DpCounts {
  int n[kDpMax] = {};
  int dp = 1;
  __host__ __device__ int total() const {
    int t = 0;
    for (int i = 0; i < dp; ++i) t += n[i];
    return t;
  }
  __host__ __device__ int max() const {
    int m = 0;
    for (int i = 0; i < dp; ++i) m = n[i] > m ? n[i] : m;
    return m;
  }
  __host__ __device__ int offset(int r) const {
    int t = 0;
    for (int i = 0; i < r; ++i) t += n[i];
    return t;
  }
};

// Packed MoE input row of one token: [activation bytes | scale words | K1 int ids | K1 f32
// weights], 16-byte aligned. The activation format: FP8 (hidden bytes, hidden/128 f32 scales),
// NVFP4 (hidden/2 bytes, hidden/16 e4m3 scales) or BF16 (2 hidden bytes, no scales).
struct DpRowFmt {
  int qb = 0;  // activation bytes per row (a multiple of 16)
  int sw = 0;  // scale words (4 bytes) per row
  // NVFP4: the scales of the source / destination rows are in the CUTLASS layout of [rows, K]
  // (k::nvfp4_sf_off; word w of a row = its 16-value blocks 4w .. 4w + 3), not row-major
  int sf_swz_k = 0;
};
inline DpRowFmt dp_fmt_fp8(int hidden) { return {hidden, hidden / 128, 0}; }
inline DpRowFmt dp_fmt_nvfp4(int hidden) { return {hidden / 2, hidden / 64, hidden}; }
inline DpRowFmt dp_fmt_bf16(int hidden) { return {2 * hidden, 0, 0}; }
size_t dp_row_bytes(const DpRowFmt& f, int K1);
size_t dp_row_bytes(int hidden, int K1);  // FP8 rows

// Peer pointers of every rank's Lamport receive buffers.
struct DpPeers {
  uint8_t* gather[kDpMax];  // 3 x [kDpMax * kDpLamportTokens rows of row_bytes_max]
  bf16* rs[kDpMax];         // 3 x [kDpMax sources][kDpLamportTokens][hidden]
  size_t row_bytes_max = 0; // the largest row format exchanged (sets the gather buffer strides)
};
size_t dp_gather_buf_bytes(size_t row_bytes_max);
size_t dp_rs_buf_elems(int hidden);
void dp_lamport_init(uint8_t* gather, bf16* rs, int hidden, size_t row_bytes_max,
                     cudaStream_t st);

// Lamport all-gather: this rank's T = c.n[rank] tokens (xq [T, H], xs [T, H/128], ids / w
// [T, K1]) go to every rank; the gathered rows (rank-major, compact: rank q's token j is row
// c.offset(q) + j) are written to xq_g / xs_g / ids_g / w_g. state: this rank's kDpStateWords
// (zero-initialized).
void dp_gather_lamport(fp8* xq_g, float* xs_g, int* ids_g, float* w_g, const fp8* xq,
                       const float* xs, const int* ids, const float* w, int H, int K1,
                       const DpCounts& c, const DpPeers& peers, uint32_t* state, int rank,
                       cudaStream_t st);
// any row format (xq: activation rows of f.qb bytes, xs: scale rows of f.sw words)
void dp_gather_lamport(void* xq_g, void* xs_g, int* ids_g, float* w_g, const void* xq,
                       const void* xs, const int* ids, const float* w, const DpRowFmt& f,
                       int K1, const DpCounts& c, const DpPeers& peers, uint32_t* state,
                       int rank, cudaStream_t st);

// Lamport combine + reduce-scatter: for every gathered row i, the weighted sum of this rank's
// expert outputs (y rows pair_pos[i * K1 + s] >= 0, weights w_g) is pushed to the owner of the
// token, which sums the contributions of all ranks (rank order) into out [c.n[rank], H]; add
// (optional, [c.n[rank], H]) is added to the rounded sums as a separate add_rows_bf16 would.
// pre: the kernel before this one (the MoE kernel, MoeFp4Args::late_trigger) lets it launch only after
// its own grid dependency wait: the call state and pair positions / weights are loaded before this
// kernel's wait (v2 kernels)
void dp_combine_rs_lamport(bf16* out, const bf16* y, const float* w_g, const int* pair_pos,
                           int K1, int H, const DpCounts& c, const DpPeers& peers,
                           uint32_t* state, int rank, cudaStream_t st,
                           const bf16* add = nullptr, bool pre = false);
// NVFP4 rows (dp_fmt_nvfp4(H), swizzled scales) quantized in the gather's pushes from the BF16 rows
// x [c.n[rank], ldx] with global scale gs: as nvfp4_quant then dp_gather_lamport (v2 kernels;
// dp_gather_quantizes(): v2 and GLM_DP_QX=1)
bool dp_gather_quantizes();
void dp_gather_lamport_nvfp4(void* xq_g, void* xs_g, int* ids_g, float* w_g, const bf16* x,
                             int ldx, float gs, const int* ids, const float* w, int H, int K1,
                             const DpCounts& c, const DpPeers& peers, uint32_t* state, int rank,
                             cudaStream_t st);
// the kernels of version v (1 or 2) whatever GLM_DP_V2 says (tests)
bool dp_v2();
void dp_gather_lamport_v(int v, void* xq_g, void* xs_g, int* ids_g, float* w_g, const void* xq,
                         const void* xs, const int* ids, const float* w, const DpRowFmt& f,
                         int K1, const DpCounts& c, const DpPeers& peers, uint32_t* state,
                         int rank, cudaStream_t st);
void dp_combine_rs_lamport_v(int v, bf16* out, const bf16* y, const float* w_g,
                             const int* pair_pos, int K1, int H, const DpCounts& c,
                             const DpPeers& peers, uint32_t* state, int rank, cudaStream_t st,
                             const bf16* add = nullptr, bool pre = false);

// NCCL path helpers: pack this rank's T tokens into T_cap rows (the rest unused), and unpack the
// all-gathered [dp][T_cap] rows; rows j >= c.n[q] of rank q get ids -1 (no expert).
void dp_pack(uint8_t* buf, const fp8* xq, const float* xs, const int* ids, const float* w, int T,
             int H, int K1, cudaStream_t st);
void dp_unpack(fp8* xq_g, float* xs_g, int* ids_g, float* w_g, const uint8_t* buf, int T_cap,
               int H, int K1, const DpCounts& c, cudaStream_t st);
// Compact variant: only real rows, rank q's token j at row c.offset(q) + j (the Lamport layout).
void dp_unpack_compact(fp8* xq_g, float* xs_g, int* ids_g, float* w_g, const uint8_t* buf,
                       int T_cap, int H, int K1, const DpCounts& c, cudaStream_t st);
// any row format
void dp_pack(uint8_t* buf, const void* xq, const void* xs, const int* ids, const float* w,
             int T, const DpRowFmt& f, int K1, cudaStream_t st);
void dp_unpack(void* xq_g, void* xs_g, int* ids_g, float* w_g, const uint8_t* buf, int T_cap,
               const DpRowFmt& f, int K1, const DpCounts& c, cudaStream_t st);
void dp_unpack_compact(void* xq_g, void* xs_g, int* ids_g, float* w_g, const uint8_t* buf,
                       int T_cap, const DpRowFmt& f, int K1, const DpCounts& c, cudaStream_t st);
// MoE combine of compact gathered rows [r0, r0 + n) (expert outputs y at pair_pos, weights w of
// those rows) into out, the rank-padded [dp][T_cap][H] layout of the NCCL reduce-scatter.
void dp_combine_padded(bf16* out, const bf16* y, const float* w, const int* pair_pos, int n,
                       int K1, int H, const DpCounts& c, int T_cap, int r0, cudaStream_t st);

}  // namespace k
}  // namespace glm
