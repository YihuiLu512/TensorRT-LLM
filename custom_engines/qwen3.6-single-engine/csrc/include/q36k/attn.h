#pragma once
// Types and constants of the full-attention kernels of Qwen3.6-35B-A3B (csrc/attn, launched by crates/q36k/src/attn,
// which documents the operations, batch metadata and workspace).
//
// FP8 decode and context/generation prefill use trtllm-gen FMHA cubins from FlashInfer 0.7.4 (Apache-2.0);
// long-KV prefill uses the Kernel Factory CuTe DSL kernel (candidate 511e91b9) and host planner from CentML vLLM
// d48687fdee (Apache-2.0); die-aware tcgen05 decode adapts Kernel Factory decode candidate 34c2c89d (Apache-2.0);
// pre-attention RMSNorm/RoPE/KV-write follows CentML vLLM d48687fdee fused_qk_norm_rope.py. See
// csrc/third_party/README.md.
//
// Geometry (fixed): 16 q heads, 2 kv heads (GQA 8), head_dim 256, partial NeoX RoPE on the first 64 dims (theta 1e7),
// Gemma (1+w) q/k RMSNorm (eps 1e-6), softmax scale 1/16, sigmoid output gate.
//
// Layouts:
//   qkv        bf16 [T, 9216] row-major: per q head h (0..15) columns [h*512, h*512+256) are q and [h*512+256,
//              h*512+512) the output gate (checkpoint q_proj row order); then k [8192, 8704) (kv head j at
//              8192 + j*256), v [8704, 9216).
//   q_fp8      e4m3 [T, 16, 256] (scale 1.0, saturating) = post-norm post-RoPE q.
//   out        bf16 [T, 16*256].
//   kv_cache   per layer e4m3 [num_pages, 2 (kv head), 128 (token in page), 512]: per token K (256, post-norm
//              post-RoPE) then V (256); scale 1.0 (RN, saturating). 128 KiB per page.
//   page_table int32 [B][page_table_stride]: page ids of each sequence (row b, entry p = page holding tokens
//              [128p, 128p+128) of sequence b).
#include <stdint.h>

#define Q36K_ATTN_NUM_Q_HEADS 16
#define Q36K_ATTN_NUM_KV_HEADS 2
#define Q36K_ATTN_HEAD_DIM 256
#define Q36K_ATTN_ROTARY_DIM 64
#define Q36K_ATTN_PAGE_SIZE 128
#define Q36K_ATTN_QKV_DIM 9216
#define Q36K_ATTN_OUT_DIM 4096
#define Q36K_ATTN_MAX_SEQS 1024

// ---- Die-aware decode (csrc/attn/attn_dl.cu) -------------------------------------------------------------------------
#define Q36K_ATTN_DL_MAX_Q_LEN 8
// Self-resetting counters of the die-aware decode in the attention workspace header (chunk queues, exit counter,
// per-stream piece counters, merge list): [offset, +bytes), all zero between launches (engine pool audits check it).
#define Q36K_ATTN_DL_COUNTER_OFFSET (3584u * 1024u)
#define Q36K_ATTN_DL_COUNTER_BYTES ((32 + 4 * Q36K_ATTN_MAX_SEQS) * 4)

// ---- FP8-K / FP4-V KV cache (--kv-dtype fp8_k8v4pt; attn_prep writes, attn_dl reads) -------------------------------
// The FP8 pool keeps its layout (prefill attention and trtllm-gen decode read K and V there); a side pool per target
// layer holds V again as e2m1 with one fp32 scale per (token, kv head), read by the die-aware decode / verify kernel
// instead of the FP8 V. Side pool: page p at byte p * Q36K_ATTN_V4PT_PAGE_BYTES, kv head j's block at
// + j * Q36K_ATTN_V4PT_HEAD_BYTES:
//   V^T [256 dims][64 B] | scales fp32 [128 tokens]
// V^T row n (dim n): byte i = token 2i (low nibble) and token 2i + 1 (high nibble) of the page; its 16-byte chunk c is
// stored at chunk c ^ ((n >> 1) & 3) (the SW64 K-major layout of the PV MMA's B operand: one bulk copy per head block).
// Values (per token t and kv head, v = fp32 of the bf16 V row): s = amax(|v|) / 6 (IEEE fp32 divide), stored as is;
// element d = e2m1(v[d] * rcp_rn(s)) RN ties-to-even, saturating at 6; s = 0: all elements 0. Decoded V = e2m1 * s.
#define Q36K_ATTN_V4PT_HEAD_BYTES 16896
#define Q36K_ATTN_V4PT_PAGE_BYTES (2 * Q36K_ATTN_V4PT_HEAD_BYTES)
#define Q36K_ATTN_V4PT_SCALE_OFFSET 16384
// Single store (--kv-dtype fp8_k8v4pt_single; attn_prep writes, attn_dl reads): the target pool holds K only, e4m3
// [num_pages, 2 (kv head), 128 (token in page), 256] (Q36K_ATTN_K8_PAGE_BYTES per page; K as in kv_cache), and V lives
// only in the side pool above (same page ids). Prefill attention reads an FP8 image in step scratch, pages in the
// kv_cache layout listed by the image page table (row b of sequence b, as the batch page table): keys [0, p0) of a
// prefill sequence (p0 = kv_len - q_len) assembled from the pools by attn_image_k8v4_kernel (K copied, V =
// e4m3_RN(fp32(e2m1) * s) saturating; rows [p0, 128) of the page holding p0 zeroed), keys [p0, kv_len) written by the
// prep kernel as e4m3 of the step's values (the same bytes kv_cache would hold).
#define Q36K_ATTN_K8_PAGE_BYTES (Q36K_ATTN_NUM_KV_HEADS * Q36K_ATTN_PAGE_SIZE * Q36K_ATTN_HEAD_DIM)

// ---- Draft-only NVFP4 KV attention (MTP layer; csrc/attn/attn_kv4.cu) -----------------------------------------------
// Pool layout: page p at byte p * page_bytes (page_bytes >= 2 * Q36K_ATTN_KV4_HEAD_BYTES, multiple of 16), kv head
// j's block at + j * Q36K_ATTN_KV4_HEAD_BYTES:
//   K rows [128 tokens][128 B] | V pair rows [64][256 B] | K scales [128][16 B] | V scales [128][16 B]
// K row t: 256 e2m1 values of token t, element 2i in the low nibble of byte i; its 16-byte chunk c is stored at chunk
// c ^ (t & 7). V pair row p: byte i = element i of token 2p (low nibble) and of token 2p+1 (high nibble); chunk c
// stored at c ^ h(p & 3), h(x) = (x & 1) | (x & 2) << 1. (Both make the decode kernel's MMA fragment loads
// bank-conflict free; a V byte is one f16x2 A register.) Scales: e4m3, scale byte i of token t covers its elements
// [16i, 16i+16); value = e2m1 * scale (NVFP4 without a global scale: scale = e4m3(amax / 6) RN of the block, elements
// e2m1(x / scale) RN saturating).
#define Q36K_ATTN_KV4_HEAD_BYTES 36864
// Self-resetting arrival counters of the NVFP4 decode in the attention workspace header (one per (sequence, kv head)
// and two per SM for merge groups, up to 1024 SMs): [offset, +bytes), all zero between launches.
#define Q36K_ATTN_KV4_COUNTER_OFFSET (3072u * 1024u)
#define Q36K_ATTN_KV4_COUNTER_BYTES ((2 * Q36K_ATTN_MAX_SEQS + 2 * 1024) * 4)

// ---- Prefill plan ---------------------------------------------------------------------------------------------------
// Kernel choice for one prefill launch, mirrored by crate::attn::PrefillPlan (layout checked by
// csrc/cubins/abi_attn.cu).
typedef struct {
  int32_t kernel;      // crate::attn::PrefillTactic (Rust field: tactic)
  int32_t sm_count;    // generation kernel: SM count its KV-split heuristic sees
  int64_t first_row;   // KF: row of the launch's first token (= cu_seqlens_q of its first seq)
  int64_t num_seqs;    // KF: sequences the work list was planned for
  int32_t kf_variant;  // KF: tactic and work-list sizes (Rust fields: kf_tactic, kf_num_work_rows, kf_num_cta_bins,
  int32_t kf_nwork, kf_nbins, kf_nmrg, kf_nmbin, kf_nslot;  // kf_num_merge_rows, kf_num_merge_bins, kf_num_slots)
} q36k_attn_prefill_plan;

// ---- FP4 KV-cache simulation (debug; csrc/attn/attn_prep.cu) --------------------------------------------------------
// The FP8 cache keeps its layout; values of the simulated parts are rounded to an FP4 grid, which e4m3 holds exactly
// for the MXFP4 formats (a deployable FP4 cache with these scales would hold the same numbers):
//   MXFP4_2D: e2m1 x 2^j, one power of two per 32 positions x 32 dims (positions [32i, 32i+32) of a sequence),
//             2^j = 2^(floor(log2 amax) - 2); amax over the block's positions written so far (an unfinished block is
//             re-quantized from the originals, kept in `staging`, whenever it grows, as a staging buffer would do).
//   MXFP4_1D: the same scale rule per token and 32 dims.
//   NVFP4:    e2m1 x e4m3(amax / 6) per token and 16 dims (no global scale), the product rounded to e4m3 (not exact).
// Elements e2m1(x / scale) RN (ties to even), saturating at 6.
#define Q36K_ATTN_KV_SIM_MXFP4_2D 1
#define Q36K_ATTN_KV_SIM_MXFP4_1D 2
#define Q36K_ATTN_KV_SIM_NVFP4 3
// Parts (bit mask).
#define Q36K_ATTN_KV_SIM_K 1
#define Q36K_ATTN_KV_SIM_V 2

// ---- RubiKV compressed target KV (q36-engine --kv-format rubikv; csrc/attn/attn_rk.cu, attn_dl.cu decode_dl_rk; ----
// launched by crates/q36k/src/attn/rk.rs, which documents the operations)
// Per target layer, kv head h and side s (K, V) the recipe holds an orthogonal R (rows = stored dims e, columns = model
// dims), a mean mu and power-of-two scales d, d8 per stored dim; stored dims [0, 128) are MXFP6 E2M3, [128, 256) MXFP4
// E2M1 (32-blocks with a UE8M0 scale: K per token, V per channel over 32 tokens). Window codes c = e4m3(R (x - mu) d8).
// Diagnostic counters (uint64, accumulated by the kernels; expected 0): saturated window codes of K / V, saturated
// q' = e4m3(R_k q), saturated q'', saturated encoded values.
#define Q36K_ATTN_RUBIKV_CNT_K_SAT 0
#define Q36K_ATTN_RUBIKV_CNT_V_SAT 1
#define Q36K_ATTN_RUBIKV_CNT_Q_SAT 2
#define Q36K_ATTN_RUBIKV_CNT_QPRE_SAT 3
#define Q36K_ATTN_RUBIKV_CNT_DEMOTE_SAT 4
#define Q36K_ATTN_RUBIKV_COUNTERS 5
// Compressed pool page p (a scheduler page: tokens [128p, 128p+128)) = [2 kv head][Q36K_ATTN_RK_SLAB_BYTES slab]; unit
// u (64 tokens) = page u / 2, half u % 2. Slab of one head (offsets below):
//   KF K E2M3 plane canon([128 tok][96 B]) | KX its scales | KC K E2M1 plane canon([128 tok][64 B]) | KS its scales |
//   VF V E2M3 plane canon([128 ch][96 B]) | VX | VC V E2M1 plane canon([128 ch][64 B]) | VY
// canon: byte (r, k) of an [R][Kb] matrix at (r/8)*(Kb/16)*128 + (k/16)*128 + (r%8)*16 + k%16; pack6: value i at bits
// [6i, 6i+6) LSB-first; pack4: value 2i in the low nibble of byte i; scale_image: byte (n, b) at (n%32)*16 + (n/32)*4
// + b. Scale bytes are UE8M0 in window-code units: K byte = 127 + E, V byte = 127 + E + log2(d8_v / d_v); a decoded
// value grid(code) * 2^(byte - 127) is kv_emulation.py's demoted e4m3 window code exactly.
#define Q36K_ATTN_RK_SLAB_BYTES 43008
#define Q36K_ATTN_RK_PAGE_BYTES (2 * Q36K_ATTN_RK_SLAB_BYTES)
#define Q36K_ATTN_RK_SLAB_KF 0
#define Q36K_ATTN_RK_SLAB_KX 12288
#define Q36K_ATTN_RK_SLAB_KC 12800
#define Q36K_ATTN_RK_SLAB_KS 20992
#define Q36K_ATTN_RK_SLAB_VF 21504
#define Q36K_ATTN_RK_SLAB_VX 33792
#define Q36K_ATTN_RK_SLAB_VC 34304
#define Q36K_ATTN_RK_SLAB_VY 42496
// FP8 window: per target layer a pool of window pages in today's page format ([2 kv head][128 tok][512] e4m3 window
// codes; die halves like the target pools); block k of batch sequence b in window page win_pt[b * pt_stride + k] (the
// scheduler's window page table, rows and stride of the batch page table; -1 where a block has none). Sinks: per
// sequence slot [2 kv head][16 tok][512] e4m3 window codes of positions < 16; a GDN checkpoint record carries a copy per
// target layer (Q36K_ATTN_RK_SINK_BYTES) for restores.
#define Q36K_ATTN_RK_SINKS 16
#define Q36K_ATTN_RK_SINK_BYTES (Q36K_ATTN_NUM_KV_HEADS * Q36K_ATTN_RK_SINKS * 512)
