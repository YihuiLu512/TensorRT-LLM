#pragma once
// Types and constants of the Gated DeltaNet (GDN) kernels of Qwen3.6-35B-A3B (csrc/gdn, launched by
// crates/q36k/src/gdn, which documents the operations, the deferred-commit and checkpoint protocol and the batch
// metadata). Spec: notes/model-and-recipe.md §2.3-2.5b.
//
// Shapes (fixed by the model): HK=16 key heads, HV=32 value heads (v-head h uses k-head h/2), head dims 128,
// conv over 8192 channels [q 2048 | k 2048 | v 4096], kernel 4, no bias.
//
// Activations (BF16, row-major, absolute token rows of the step; row strides in elements):
//   qkvz [rows, 12288] = q 2048 | k 2048 | v 4096 | z 4096   (pre-conv; z is the output gate)
//   ba   [rows, 64]    = b 32 | a 32                         (beta logits | decay logits)
//   out  [rows, 4096]  = gated-RMSNorm'd core output, input of out_proj
// Math (per token, v-head h, fp32): x = silu(conv4(qkv)); q,k,v = split(x); q^ = q*rsqrt(|q|^2+1e-6)*128^-0.5,
// k^ = k*rsqrt(|k|^2+1e-6); g = -exp(A_log)*softplus(a+dt_bias) (threshold 20); beta = sigmoid(b);
// S = exp(g)*S; S += k^ (x) beta*(v - S k^)  (S[v][k], rank-1 on the v side); o = S q^;
// out = bf16(rmsnorm(bf16(o)) * w * silu(z))   (plain weight, eps 1e-6).
//
// State (per layer, per sequence slot; the caller owns the pools, one slot per live sequence):
//   ssm  bf16 [32 (v head)][128 (V)][128 (K)]  = 1 MiB          S, rounded to bf16 when stored
//   conv bf16 [Q36K_GDN_CONV_ROWS = 9][8192]    = 144 KiB       window of pre-conv inputs (oldest row first)
//   pend bytes [Q36K_GDN_PEND_BYTES]           = 170 KiB       the last verify step's per-token recurrence
//                                                               inputs (k^ fp32, v bf16, exp(g), beta per head)
#include <stdint.h>

#define Q36K_GDN_HK 16
#define Q36K_GDN_HV 32
#define Q36K_GDN_CONV_DIM 8192
#define Q36K_GDN_BA_DIM 64
#define Q36K_GDN_MAX_Q 7      // max tokens per sequence of a decode / verify launch (1 + 6 MTP drafts)
#define Q36K_GDN_CONV_ROWS 9  // 3 + (Q36K_GDN_MAX_Q - 1)
#define Q36K_GDN_CKPT_EVERY 128
#define Q36K_GDN_SSM_ELEMS (32 * 128 * 128)                  // bf16 elements per slot
#define Q36K_GDN_CONV_ELEMS (Q36K_GDN_CONV_ROWS * 8192)      // bf16 elements per slot
#define Q36K_GDN_PEND_HEAD_BYTES 5440                        // per v head, see csrc/gdn/gdn_common.cuh
#define Q36K_GDN_PEND_BYTES (32 * Q36K_GDN_PEND_HEAD_BYTES)  // per slot
// Pending counts a decode launch with bound max_q folds: n_commit[slot] <= Q36K_GDN_PEND_BOUND(max_q) (6 for max_q
// <= 6, else max_q). A caller whose steps may verify 7 tokens therefore passes max_q 7 to every decode launch.
#define Q36K_GDN_PEND_BOUND(max_q) ((max_q) > 6 ? (max_q) : 6)

// State pools of one layer. Slot s: ssm + s * ssm_stride (bf16 elements, multiple of 8, 16-B aligned base),
// conv + s * conv_stride (bf16 elements, multiple of 8), pend + s * pend_stride (bytes, multiple of 16).
typedef struct {
  void* ssm;
  int64_t ssm_stride;
  void* conv;
  int64_t conv_stride;
  void* pend;
  int64_t pend_stride;
} q36k_gdn_state;

// Checkpoint pool of one layer (only conv rows 0..2 of a checkpoint slot are written).
typedef struct {
  void* ssm;
  int64_t ssm_stride;
  void* conv;
  int64_t conv_stride;
} q36k_gdn_ckpt;

// Batch metadata (device pointers). ckpt_start/ckpt_dst may be NULL (no checkpoints).
typedef struct {
  const int32_t* cu_seqlens;  // [n + 1]
  const int32_t* positions;   // [rows]
  const int32_t* slots;       // [n]
  const int32_t* ckpt_start;  // [n]
  const int32_t* ckpt_dst;    // [sum of boundaries crossed]
} q36k_gdn_batch;

// Optional MXFP8 copy of the output (gated-norm result) for the out_proj GEMM (fused producer): xq e4m3 [m, 4096]
// contiguous (16-B aligned), xsf scales in the layout the gemm area's quantizer writes for a GEMM of output width n.
// xq == NULL: off.
typedef struct {
  void* xq;
  void* xsf;
  int64_t m;
  int64_t n;
} q36k_gdn_mxfp8;
