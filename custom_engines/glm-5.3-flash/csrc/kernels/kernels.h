// Launchers for the engine's CUDA kernels. All take an explicit stream and only
// device pointers for per-step data, so they are CUDA-graph capturable.
#pragma once

#include "allreduce.h"

#include "../common.h"

namespace glm {
namespace k {

// ---------------------------------------------------------------- elementwise / norms
// streams[t, i, :] = embed[ids[t], :] for i < hc
void embed_streams(bf16* streams, const bf16* embed, const int* ids, int T, int hidden, int hc,
                   cudaStream_t st);
// out = bf16(x * rsqrt(mean(x^2) + eps) * w); rows of length D with row stride ld_in/ld_out.
void rmsnorm(bf16* out, int ld_out, const bf16* x, int ld_in, const bf16* w, int rows, int D,
             float eps, cudaStream_t st);
// fp32 input variant
void rmsnorm_f32in(bf16* out, int ld_out, const float* x, int ld_in, const bf16* w, int rows,
                   int D, float eps, cudaStream_t st);
// h = rmsnorm(mean_i streams[t, i, :], w)
void hc_head_norm(bf16* out, const bf16* streams, const bf16* w, int T, int hidden, int hc,
                  float eps, cudaStream_t st);
// Dynamic 1x128 FP8 quantization of a bf16 [M, K] matrix (row stride ld). Scales are written
// token-major [M, K/128] (scale_mn_major=false) or [K/128, M] (true).
// MLA: rmsnorm of q (columns [0, Dq) of x) into q_out with its FP8 1x128 quantization (qq / qs,
// optional) and of the latent (columns [Dq, Dq + Dkv)) into kv_out, in one launch (bitwise the
// separate rmsnorm and quant_fp8_1x128 calls; 512 <= Dq, Dkv < 2048)
// kv_cache (decode, with cache_meta): the latent rows written to the tokens' rows of that paged
// latent cache instead of kv_out
struct MlaTokMeta;
void mla_qkv_norm(bf16* q_out, int ldq, fp8* qq, float* qs, bf16* kv_out, int ldkv, const bf16* x,
                  int ldx, const bf16* wq, const bf16* wkv, int T, int Dq, int Dkv, float eps,
                  cudaStream_t st, bf16* kv_cache = nullptr, const MlaTokMeta* cache_meta = nullptr);
void quant_fp8_1x128(fp8* q, float* s, const bf16* x, int ld, int M, int K, bool scale_mn_major,
                     cudaStream_t st);
// h = clamp-SwiGLU(gu[:, :I], gu[:, I:]) (bf16-rounded) then FP8 1x128 quantized.
// m_dev (optional): device-side row count <= M; rows past it are skipped
void swiglu_quant_fp8(fp8* q, float* s, const bf16* gu, int M, int I, float limit,
                      bool scale_mn_major, cudaStream_t st, const int* m_dev = nullptr);
// bf16 output variant (no quantization); m_dev as above; gu64: gate / up columns interleaved by
// 64 (kGu64: [gate 0..63 | up 0..63 | gate 64..127 | ...], the fused MoE kernel's weight layout)
void swiglu_bf16(bf16* out, const bf16* gu, int M, int I, float limit, cudaStream_t st,
                 const int* m_dev = nullptr, bool gu64 = false);

// dst[i, :] = src[idx[i], :] for rows of `row_elems` bf16 values (row_elems % 8 == 0)
void gather_rows(bf16* dst, const bf16* src, const int* idx, int n, int row_elems,
                 cudaStream_t st);
// bulk L2 prefetch of [p, p + bytes) in chunks of `chunk` bytes (16 B .. 512 KB) from up to ctas
// CTAs of 32 threads (plain launch on st)
void l2_prefetch(const void* p, size_t bytes, int ctas, size_t chunk, cudaStream_t st);
// bulk L2 prefetch of a MoE layer's expert weights recorded at the previous step: hist = the fused
// kernel's routing history (moe_fp4.h rt_hist: count, local experts, token counts); the experts by
// descending token count, each expert's 4 segments seg[s] + g * stride[s] (w13, sf13, w2, sf2);
// two_phase: every expert's gate / up segments (0, 1) first, then the down ones (2, 3); at most
// cap bytes, whole segments of whole experts (plain launch on st, ctas CTAs of 128 threads)
struct MoeL2pf {
  const int* hist = nullptr;
  int hist_max = 0;
  int n_groups = 0;  // (recorded experts outside [0, n_groups) are skipped)
  const uint8_t* seg[4] = {};
  size_t stride[4] = {};
  size_t cap = 0;
  bool two_phase = true;
  bool by_count = true;  // (false: the recorded order, i.e. the fused kernel's work item order)
};
void moe_l2_prefetch(const MoeL2pf& a, int ctas, size_t chunk, cudaStream_t st);
// reads [p, p + bytes) to evict the L2 (timing); sink: one float of device memory
void l2_flush(const void* p, size_t bytes, float* sink, cudaStream_t st);
// dst[b][c][r] = src[b][r][c] (rows x cols bf16 matrices, batch of them; weight layouts at load)
void transpose_bf16(bf16* dst, const bf16* src, int rows, int cols, int batch, cudaStream_t st);

// ---------------------------------------------------------------- MTP layer
// out[t] = [rmsnorm(e_t) * enorm | rmsnorm(hidden[t]) * hnorm] ([T, 2 * hidden]) where e_t is
// the embedding of id_t = src[t] >= 0 ? sampled[src[t]] : ids[t] (src may be null), zeroed at
// position 0.
void mtp_eh_norm(bf16* out, const bf16* embed, const int* ids, const int* src, const int* sampled,
                 const int* positions, const bf16* hidden, const bf16* enorm, const bf16* hnorm,
                 int T, int hidden_size, float eps, cudaStream_t st);
// For n rows (row r uses residual row rows ? rows[r] : r): v = resid (+ delta, bf16-rounded,
// written back when write_resid); out[r] = bf16(rmsnorm(v) * w); xq / xs (optional): FP8 1x128
// quantization of out (token-major scales).
void add_rmsnorm(bf16* resid, const bf16* delta, const int* rows, const bf16* w, bf16* out,
                 fp8* xq, float* xs, int n, int hidden, float eps, bool write_resid,
                 cudaStream_t st);

// ---------------------------------------------------------------- mHC
// Given mixes = streams_flat @ fn^T (fp32 [T, 24]), compute post [T, hc], comb [T, hc, hc] and
// x = rmsnorm(sum_i pre_i * streams[t, i, :], norm_w).
// xq / xs (optional, may be null): FP8 1x128 quantization of x (token-major scales).
// rs_scratch (optional, [T] f32): one read of the streams, Sinkhorn in a second small kernel
// (bitwise the same outputs; hidden 4096).
void mhc_pre_apply(float* post, float* comb, bf16* x, fp8* xq, float* xs, const bf16* streams,
                   const float* mixes, const float* base, const float* scale, const bf16* norm_w,
                   int T, int hidden, int hc, float rms_eps, float hc_eps, int iters,
                   float post_mult, float norm_eps, cudaStream_t st, float* rs_scratch = nullptr);
// Fused sublayer boundary: optional post-mapping of the previous sublayer output x_prev (in
// place on streams, using post/comb), then the pre-mapping of the next sublayer (post/comb
// overwritten, x_out = rmsnorm(sum_i pre_i * streams_i)). xq / xs (optional): FP8 1x128
// quantization of x_out. Few tokens: mhc_fused_groups(T) CTAs per token with a last-CTA
// finish (partial: [T * groups * 32] f32 scratch, counter: [T] ints, zero-initialized, reset by
// the kernel); many tokens: one 8-CTA cluster per token (hidden 4096).
int mhc_fused_groups(int T);
// ar (optional, cluster path only: mhc_fused_cluster(T, hidden)): x_prev is this rank's partial
// sum and the boundary all-reduces it itself (ArFuse), instead of a separate all-reduce kernel.
// x4 / x4s / q4_gs (optional, cluster path only): also x_out's NVFP4 quantization with global scale
// q4_gs (nvfp4_quant swz layout, bitwise its output); returns whether it was written.
// moe_tm (with ar's MoE combine, where mhc_moe_tm_ok): its rows are token-major (pair s of token t at ar->cm.y row
// t K1 + s, moe_fp4's y_tm), read by the kTm instances without the pair positions
// rf_done (with ar_rf_x(*ar), an attention-side boundary): set to true when the boundary wrote the tensor-core router's
// RF copies there, i.e. the RF router (moe_router_mma_ks_rf) may read them; untouched otherwise
bool mhc_fused(bf16* streams, const bf16* x_prev, float* post, float* comb, bf16* x_out,
               fp8* xq, float* xs, const bf16* fn, const float* base, const float* scale,
               const bf16* norm_w, float* partial, int* counter, int T, int hidden, int hc,
               float rms_eps, float hc_eps, int iters, float post_mult, float norm_eps,
               cudaStream_t st, const ArFuse* ar = nullptr, uint8_t* x4 = nullptr,
               uint8_t* x4s = nullptr, float q4_gs = 0.f, bool moe_tm = false, bool* rf_done = nullptr);
bool mhc_fused_cluster(int T, int hidden);
// c1r12pk (GLM_PK_ET): the next call's MoE-side boundary at <= 4 tokens (the kMp form) launches its dependents at its start
// (1) or right after its PDL wait (2); 0: after its post-poll barrier
void mhc_set_et(int mode);
// the kEt mode the last mhc_fused call launched (0: none)
int mhc_et_used();
// whether the cluster boundary of T tokens has the deferred Sinkhorn (ArFuse.sk)
bool mhc_sk_ok(int T, int hidden);
// whether the cluster boundary of T tokens after a MoE (tp ranks, K1 pairs per token) reads the MoE's outputs
// token-major (mhc_fused moe_tm: its kTm instances; GLM_MHC_MOE_TM=0 off), given the deferred Sinkhorn's input
// (ArFuse.sk & 2)
bool mhc_moe_tm_ok(int T, int hidden, int tp, int K1);
int mhc_stamps_read(unsigned* host, int max_rows);  // diagnostic (GLM_MHC_STAMPS builds)
// streams[t, j, :] = sum_i comb[t, i, j] * streams[t, i, :] + post[t, j] * x[t, :]  (in place)
void mhc_post(bf16* streams, const bf16* x, const float* post, const float* comb, int T,
              int hidden, int hc, cudaStream_t st);

}  // namespace k
}  // namespace glm
