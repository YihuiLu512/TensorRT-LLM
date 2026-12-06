// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Full-attention layers of Qwen3.6-35B-A3B (10 target layers + the MTP layer): pre-attention op, decode / verify and
//! prefill attention over a paged KV cache, output gate; and the alternative KV formats (NVFP4 KV of the MTP layer,
//! FP4-V side pool, FP4 KV simulation, RubiKV compressed KV).
//!
//! Kernels:
//! - family `trtllm`: cubin `attn_fmha` (`csrc/attn/attn_fmha.cu`) and the trtllm-gen FMHA cubins (runner: the
//!   vendored port `fmha`): [`decode`], [`decode_splits`], [`prefill`], [`prefill_plan_make`]
//! - family `kf`: CuTe DSL kernel set `kf` (`crate::cute::kf`, `python/cutedsl/attn/kf_prefill/kernel.py`; work-list
//!   planner `kf/planner.rs`): [`prefill`] with a [`PrefillTactic::Kf`] plan, [`prefill_plan_upload`]
//! - family `dl`: cubin `attn_dl` (`csrc/attn/attn_dl.cu`): [`decode_dl`], [`decode_dl_rk`]
//! - family `kv4`: cubin `attn_kv4` (`csrc/attn/attn_kv4.cu`): [`decode_kv4`]
//! - family `prep`: cubin `attn_prep` (`csrc/attn/attn_prep.cu`): [`prep()`], [`prep_kv4`], [`prep_rto`], [`gate`],
//!   [`kv_sim`]
//! - family `rk`: cubin `attn_rk` (`csrc/attn/attn_rk.cu`): [`prep_rk`], [`out_rk`], [`commit_rk`]
//!
//! Derived from FlashInfer 0.7.4 (Apache-2.0): `trtllm`, `fmha`; from CentML vLLM d48687fdee (Apache-2.0): the `kf`
//! planner, `prep` (fused_qk_norm_rope.py); from Kernel Factory candidates 511e91b9 and 34c2c89d (Apache-2.0): `kf`,
//! `dl` (details: csrc/third_party/README.md).
//!
//! Numerics: Gemma (1 + w) q / k RMSNorm (eps 1e-6), partial NeoX RoPE on the first 64 dims of each head (theta 1e7),
//! FP8 q / k / v with scale 1.0, softmax scale [`SOFTMAX_SCALE`], sigmoid output gate. RubiKV (Stanley Phoong's
//! recipe for 4-bit KV, vllm-megadecode; [`prep_rk`], [`out_rk`], [`commit_rk`], [`decode_dl_rk`]): per target layer,
//! kv head h and side s (K, V) the recipe holds an orthogonal R (rows = stored dims e, columns = model dims), a mean mu
//! (model dims; zero for K) and power-of-two scales d, d8 per stored dim. Stored dims [0, 128) are MXFP6 E2M3,
//! [128, 256) MXFP4 E2M1 once a 64-token unit is encoded (32-blocks with a UE8M0 scale: K per token, V per channel
//! over 32 tokens).
//! - Window code c = e4m3(R (x - mu) d8) (x = post-norm post-RoPE k or v; RN, saturating), for the keys a step reads
//!   from the FP8 window: positions < 16 (sinks) and >= ws(p0) = 64 max(0, floor((p0 + 1) / 64) - 16), p0 = the
//!   position of the step's first row of the sequence (the newest ~1024 tokens).
//! - Encoded c = grid(code) 2^E in window-code units: zs = c / d8 d per element; per block of 32, E in {E0 - 1, E0,
//!   E0 + 1}, E0 = floor(log2 amax) - 2, least squared error (pairwise tree sum), ties to the smaller E; elements RN
//!   (ties to even), saturating at 7.5 (E2M3) / 6 (E2M1). Keys [16, ws(p0)).
//! - Queries q'' = e4m3(e4m3(R_k q) d_max / d_k) per q head (heads 8h..8h+7 use kv head h); d_max = the layer's
//!   largest d_k, so the attention runs with softmax scale (1/16) / d_max ([`RkLayer::softmax_scale`]).
//! - Output (rotated V space, d8 units) back to the model: out = bf16(mu_v + R_v^T (o / d8_v)).
//! - Rotations run on tensor cores (z = R x - R mu: bf16 x, R in three exact bf16 parts, fp32 accumulation): tcgen05
//!   kind::f16 MMAs M256 (output dims, R in TMEM) x N64 (head rows) x K16 over a CTA pair (cluster of 2,
//!   cta_group::2: each CTA holds 128 output dims and stages 32 of the 64 head rows, so each row is loaded and
//!   normalized once), per K16 step the parts in order, the arithmetic and order of the former mma.sync m16n8k16
//!   kernel (bit-identical outputs). A rotation pair owns one side and kv head; each CTA holds 512 TMEM columns; at
//!   most one per SM.
//!
//! Layouts:
//! - Per-step flow for one attention layer (T = tokens of the step, B = sequences):
//!   ```text
//!     qkv  = x @ Wqkv^T                     (gemm area)  bf16 [T, QKV_DIM]
//!     attn::prep(qkv, ...)                  q_fp8 [T, NUM_Q_HEADS, HEAD_DIM]; K/V of the step -> KV cache
//!     attn::decode(... seqs [0, Bd) ...)    decode / verify sequences (q_len 1..=DECODE_MAX_Q_LEN)
//!     attn::prefill(... seqs [Bd, B) ...)   prefill chunks (q_len >= 1)
//!     attn::gate(out, qkv, ...)             out *= sigmoid(gate), in place
//!     y    = out @ Wo^T                     (gemm area)
//!   ```
//! - `qkv`: bf16 [T, [`QKV_DIM`]] row-major: per q head h columns [h*512, h*512+256) are q and [h*512+256, h*512+512)
//!   the output gate (checkpoint q_proj row order); then k [8192, 8704) (kv head j at 8192 + j*256), v [8704, 9216).
//! - `q_fp8`: e4m3 [T, [`NUM_Q_HEADS`], [`HEAD_DIM`]] (scale 1.0, saturating) = post-norm post-RoPE q.
//! - `out`: bf16 [T, [`OUT_DIM`]].
//! - `kv_cache` (FP8): per layer [num_pages, [`PAGE_BYTES`]] u8 = e4m3 [num_pages][[`NUM_KV_HEADS`]][[`PAGE_TOKENS`]
//!   (token in page)][512]: per token K (256, post-norm post-RoPE) then V (256); scale 1.0 (RN, saturating).
//! - `page_table`: i32 [B][page_table_stride]: page ids of each sequence (row b, entry p = page holding tokens
//!   [128p, 128p+128) of sequence b).
//! - NVFP4 KV ([`KV4_PAGE_BYTES`]) and FP4-V side pool ([`V4PT_PAGE_BYTES`]): [`prep_kv4`], [`prep()`].
//! - RubiKV compressed storage of one target layer ([`RkKv`]; layouts in include/q36k/attn.h):
//!   - compressed pool: page p (a scheduler page: tokens [128p, 128p+128)) = [2 kv head][[`RK_SLAB_BYTES`] slab];
//!     unit u = page u / 2, half u % 2. Only complete units are encoded, by [`out_rk`] in the step that writes their
//!     last row (last write wins after rejected drafts).
//!   - window pages: the FP8 window in today's page format ([2][128][512] e4m3 window codes per page), one page per
//!     block, in a pool of window pages (die halves like the compressed pool); block k of batch sequence b in window
//!     page `win_page_table[b * page_table_stride + k]` (the scheduler's window page table; -1 where none). Pages are
//!     shared by reference between a sequence and the GDN checkpoints whose hits read them (q36-sched cache.rs).
//!   - sinks: per slot [2 kv head][16 tok][512] e4m3 window codes of positions < 16; a GDN checkpoint record carries a
//!     copy per target layer ([`RK_SINK_BYTES`]).
//!   - Keys a step reads for a sequence whose first row is p0 (q_len T, L = p0 + T), ws = ws(p0): ws > 0: [0, 16) the
//!     sinks, [16, ws) the compressed units (every unit u < ws / 64 was encoded before the step: its last row was
//!     written at least 16 units earlier), [ws, L) the window pages (rows [p0, L) written by this step's [`prep_rk`]);
//!     ws = 0: every key [0, L) from the window pages. Prefill chunks read an FP8 image of keys [0, L)
//!     ([`RkScratch`]) that [`prep_rk`] assembles.
//! - Batch metadata (i32 device buffers, rewritten every step; host arguments are per-graph-bucket sizes):
//!   `positions[T]`: absolute position of each token (its index in its sequence); `cu_seqlens_q[B+1]`: packed token
//!   offsets (absolute row indices into qkv / q / out), decode / verify sequences first, then prefill chunks, rows >=
//!   cu_seqlens_q[B] are padding; `kv_lens[B]`: KV length after this step's writes (cached prefix + this step's
//!   tokens), so the tokens of sequence b occupy positions [kv_lens[b] - q_len_b, kv_lens[b]).
//! - Mixed batches: call decode on sequences [0, Bd) and prefill on [Bd, B) by offsetting the sequence-indexed
//!   pointers (cu_seqlens_q + Bd, kv_lens + Bd, page_table + Bd * stride); q / out stay the batch base pointers because
//!   cu_seqlens_q values are absolute row indices.
//! - Workspace: one buffer per stream, sized by [`workspace_bytes`] (and [`decode_kv4_workspace_bytes`] /
//!   [`decode_dl_workspace_bytes`] where those run), zeroed once by [`workspace_init`]. Layout: split-KV semaphores
//!   (64 KiB, self-resetting after every launch) | cumulative KV lengths (64 KiB) | KF work list | KV4 counters
//!   ([`KV4_COUNTER_OFFSET`]) | DL counters ([`DL_COUNTER_OFFSET`]) | scratch (from 4 MiB: split partials, used only
//!   within a launch).
//!
//! Signatures: outputs; inputs (the KV pool followed by its extent, `num_pages` or `page_bytes`); weights; metadata
//! arrays (`positions`, `page_table` with `page_table_stride`, `kv_lens`, `cu_seqlens_q`, `slots`; operations that
//! attend over a page table take `page_table`, `kv_lens` and `cu_seqlens_q` as a [`PagedSeqs`]); dimensions in the
//! order `num_seqs`, `num_decode_seqs`, `num_tokens`, `max_q_len`, `max_kv_len`; option scalars; `workspace,
//! workspace_bytes`; `stream`.
//!
//! Graph capture: Every operation is CUDA-graph capturable except [`init`] (loads modules), the host-only
//! [`decode_splits`] and [`prefill_plan_make`], and [`prefill`] with a KF plan replayed with other lengths (its work
//! list is made for one set of lengths). No operation allocates or synchronizes.

pub(crate) mod dl;
pub(crate) mod fmha;
pub(crate) mod kf;
pub(crate) mod kv4;
pub(crate) mod prep;
pub(crate) mod rk;
pub(crate) mod trtllm;

use std::sync::Arc;

use crate::common::{context, cuda, current_device, ensure, sm_count, PerDevice};
use crate::cubins::{FuncAttr, Kernel, CUBINS, KERNELS};
use crate::ffi::*;
use crate::{DevPtr, Error, Result, Stream};

pub use dl::{
    decode_dl, decode_dl_k8v4, decode_dl_rk, decode_dl_workspace_bytes, die_attn_pays, DecodeDlArgs, DecodeDlRkArgs,
};
pub use kf::{prefill_plan_host_bytes, prefill_plan_upload};
pub use kv4::{decode_kv4, decode_kv4_workspace_bytes};
pub use prep::{
    gate, image_k8v4, kv_sim, kv_sim_staging_bytes, prep, prep_k8v4, prep_kv4, prep_rto, ImageK8v4Args, K8v4Image,
    KvParts, KvSimFormat, PrepArgs,
};
pub use rk::{commit_rk, out_rk, prep_rk, rot_part_offset, CommitRkArgs, PrepRkArgs, RkKv, RkLayer, RkScratch};
pub use trtllm::{decode, decode_splits, prefill, prefill_plan_make, DecodeArgs, PrefillArgs};

// ---- Fixed dimensions and bounds ------------------------------------------------------------------------------------
// Checked against the kernels' names for them (csrc/include/q36k/attn.h, the kernels' constexprs) by the ABI probes
// csrc/cubins/abi_attn*.cu, unless noted.

/// Query heads (device: `Q36K_ATTN_NUM_Q_HEADS`).
pub const NUM_Q_HEADS: i64 = 16;
/// KV heads (device: `Q36K_ATTN_NUM_KV_HEADS`).
pub const NUM_KV_HEADS: i64 = 2;
/// Query heads per KV head (GQA group; kv head j serves q heads [GROUP j, GROUP j + GROUP)) (device: `kGroup`).
pub const GROUP: i64 = NUM_Q_HEADS / NUM_KV_HEADS;
/// Head dimension of q, k, v and the output (device: `Q36K_ATTN_HEAD_DIM`).
pub const HEAD_DIM: i64 = 256;
/// Columns of `qkv`: q and gate of each q head, then k and v (area doc: Layouts) (device: `Q36K_ATTN_QKV_DIM`,
/// `kQkvDim`).
pub const QKV_DIM: i64 = 9216;
/// Columns of the attention output (device: `Q36K_ATTN_OUT_DIM`).
pub const OUT_DIM: i64 = NUM_Q_HEADS * HEAD_DIM;
/// Tokens per KV page (device: `Q36K_ATTN_PAGE_SIZE`, `kPageSize`).
pub const PAGE_TOKENS: i64 = 128;
/// Bytes of one FP8 KV page: [NUM_KV_HEADS][PAGE_TOKENS][K HEAD_DIM | V HEAD_DIM] e4m3 (host only).
pub const PAGE_BYTES: usize = (NUM_KV_HEADS * PAGE_TOKENS * 2 * HEAD_DIM) as usize;
/// The model's softmax scale 1/sqrt(HEAD_DIM) (q / k / v FP8 scales are 1.0): the `softmax_scale` of [`decode`],
/// [`prefill`] and [`decode_dl`] on FP8 KV (RubiKV's prescaled queries need the recipe's, [`RkLayer`]) (host only:
/// attn_kv4.cu folds it into a float constant).
pub const SOFTMAX_SCALE: f32 = 0.0625;
/// NVFP4 KV pool ([`prep_kv4`]): bytes of one kv head's block in a page (device: `Q36K_ATTN_KV4_HEAD_BYTES`,
/// `kHeadBytes`).
pub const KV4_HEAD_BYTES: usize = 36864;
/// NVFP4 KV pool: smallest page stride (host only).
pub const KV4_PAGE_BYTES: usize = NUM_KV_HEADS as usize * KV4_HEAD_BYTES;
/// FP4-V side pool of `--kv-dtype fp8_k8v4pt` (written by [`prep()`] with a `v4_cache`, read by [`decode_dl`] with
/// `v4`): bytes of one kv head's block in a page (V^T e2m1 [256][64 B] SW64 + fp32 scales [128]) (device:
/// `Q36K_ATTN_V4PT_HEAD_BYTES`).
pub const V4PT_HEAD_BYTES: usize = 16896;
/// FP4-V side pool: page stride (both kv heads) (device: `Q36K_ATTN_V4PT_PAGE_BYTES`).
pub const V4PT_PAGE_BYTES: usize = NUM_KV_HEADS as usize * V4PT_HEAD_BYTES;
/// Single-store K pool of `--kv-dtype fp8_k8v4pt_single` (written by [`prep_k8v4`], read by [`decode_dl_k8v4`] and
/// [`image_k8v4`]): bytes of one page, e4m3 K [NUM_KV_HEADS][PAGE_TOKENS][HEAD_DIM] (V only in the FP4-V side pool)
/// (device: `Q36K_ATTN_K8_PAGE_BYTES`).
pub const K8_PAGE_BYTES: usize = (NUM_KV_HEADS * PAGE_TOKENS * HEAD_DIM) as usize;
/// RubiKV: bytes of one kv head's slab in a compressed page (device: `Q36K_ATTN_RK_SLAB_BYTES`, `kSlab`).
pub const RK_SLAB_BYTES: usize = 43008;
/// RubiKV: bytes of one compressed page (both kv heads) (device: `Q36K_ATTN_RK_PAGE_BYTES`).
pub const RK_PAGE_BYTES: usize = NUM_KV_HEADS as usize * RK_SLAB_BYTES;
/// RubiKV: sink positions per sequence (kept as FP8 window codes) (device: `Q36K_ATTN_RK_SINKS`).
pub const RK_SINKS: i64 = 16;
/// RubiKV: bytes of one slot's sinks (and of one checkpoint's copy per target layer): [NUM_KV_HEADS][RK_SINKS][512]
/// (device: `Q36K_ATTN_RK_SINK_BYTES`).
pub const RK_SINK_BYTES: usize = (NUM_KV_HEADS * RK_SINKS * 512) as usize;
/// RubiKV: entries of the u64 diagnostic counter buffer of [`prep_rk`] / [`out_rk`] / [`commit_rk`] (a host array
/// length) (device: `Q36K_ATTN_RUBIKV_COUNTERS`).
pub const RK_COUNTERS: usize = 5;
/// RubiKV counter: saturated window codes of K (expected 0) (device: `Q36K_ATTN_RUBIKV_CNT_K_SAT`).
pub const RK_CNT_K_SAT: usize = 0;
/// RubiKV counter: saturated window codes of V (device: `Q36K_ATTN_RUBIKV_CNT_V_SAT`).
pub const RK_CNT_V_SAT: usize = 1;
/// RubiKV counter: saturated q' = e4m3(R_k q) (device: `Q36K_ATTN_RUBIKV_CNT_Q_SAT`).
pub const RK_CNT_Q_SAT: usize = 2;
/// RubiKV counter: saturated q'' (device: `Q36K_ATTN_RUBIKV_CNT_QPRE_SAT`).
pub const RK_CNT_QPRE_SAT: usize = 3;
/// RubiKV counter: saturated encoded values (device: `Q36K_ATTN_RUBIKV_CNT_DEMOTE_SAT`).
pub const RK_CNT_DEMOTE_SAT: usize = 4;

/// Most sequences of one launch (device: `Q36K_ATTN_MAX_SEQS`).
pub const MAX_SEQS: i64 = 1024;
/// Largest `max_q_len` of [`decode`] (a trtllm-gen generation-kernel limit) (host only).
pub const DECODE_MAX_Q_LEN: i64 = 16;
/// Largest `max_q_len` of [`decode_dl`] / [`decode_dl_rk`] (device: `Q36K_ATTN_DL_MAX_Q_LEN`, `kMaxQ`).
pub const DECODE_DL_MAX_Q_LEN: i64 = 8;
/// Largest `chunks_per_sm` of [`decode_dl`] / [`decode_dl_rk`] (a runtime parameter of the kernel) (host only).
pub const DECODE_DL_MAX_CHUNKS_PER_SM: i64 = 4;
/// Largest `num_tokens` of [`decode_dl`] / [`decode_dl_rk`] (host only: the kernel packs a sequence's first row in 28
/// bits, row0 | q_len << 28).
pub const DECODE_DL_MAX_TOKENS: i64 = (1 << 28) - 1;
/// Largest `num_tokens` of [`prep_rk`] (host only: GROUP + 1 head rows per token in i32 tile arithmetic).
pub const PREP_RK_MAX_TOKENS: i64 = i32::MAX as i64 / (GROUP + 1);
/// Largest `m` of [`out_rk`] (host only: GROUP head rows per row in i32 tile arithmetic).
pub const OUT_RK_MAX_ROWS: i64 = i32::MAX as i64 / GROUP;

// Workspace layout (area doc: Layouts).

/// Split-KV semaphores at the start of the workspace: 16384 u32, zeroed once, self-resetting (device:
/// `kCounterBytes`).
pub(crate) const COUNTER_BYTES: usize = 64 * 1024;
const COUNTER_SLOTS: i64 = (COUNTER_BYTES / 4) as i64;
/// Cumulative KV lengths of a context prefill ([MAX_SEQS + 1] i32) (device: `kCumKvOffset`).
pub(crate) const CUM_KV_OFFSET: usize = COUNTER_BYTES;
/// The KF work list ([`kf`]) (device: `kKfPlanOffset`).
pub(crate) const KF_PLAN_OFFSET: usize = 128 * 1024;
/// Self-resetting arrival counters of [`decode_kv4`] (one per (sequence, kv head) and two per SM for merge groups, up
/// to 1024 SMs): [offset, +bytes), all zero between launches. Zeroed by [`workspace_init`] (device:
/// `Q36K_ATTN_KV4_COUNTER_OFFSET`).
pub const KV4_COUNTER_OFFSET: usize = 3072 * 1024;
/// See [`KV4_COUNTER_OFFSET`] (device: `Q36K_ATTN_KV4_COUNTER_BYTES`).
pub const KV4_COUNTER_BYTES: usize = (2 * MAX_SEQS as usize + 2 * 1024) * 4;
/// Self-resetting counters of [`decode_dl`] (chunk queues, exit counter, per-stream piece counters, merge list):
/// [offset, +bytes), all zero between launches (engine pool audits check it). Zeroed by [`workspace_init`] (device:
/// `Q36K_ATTN_DL_COUNTER_OFFSET`).
pub const DL_COUNTER_OFFSET: usize = 3584 * 1024;
/// See [`DL_COUNTER_OFFSET`] (device: `Q36K_ATTN_DL_COUNTER_BYTES`).
pub const DL_COUNTER_BYTES: usize = (32 + 4 * MAX_SEQS as usize) * 4;
/// Start of the scratch (split partials of every decode / prefill kernel, used only within a launch) (device:
/// `kScratchOffset`).
pub(crate) const SCRATCH_OFFSET: usize = 4 * 1024 * 1024;
const _: () = assert!((MAX_SEQS as usize + 1) * 4 <= KF_PLAN_OFFSET - CUM_KV_OFFSET);
const _: () = assert!(
    KF_PLAN_OFFSET + kf::STAGING_BYTES <= KV4_COUNTER_OFFSET
        && KV4_COUNTER_OFFSET + KV4_COUNTER_BYTES <= DL_COUNTER_OFFSET
        && DL_COUNTER_OFFSET + DL_COUNTER_BYTES <= SCRATCH_OFFSET
);
const _: () = assert!(MAX_SEQS * NUM_Q_HEADS <= COUNTER_SLOTS);

// ---- Public types ---------------------------------------------------------------------------------------------------

/// The page table and per-sequence metadata of one launch that attends over a paged KV pool ([`decode`], [`prefill`],
/// [`decode_dl`], [`decode_dl_rk`], [`decode_kv4`], [`commit_rk`]); the launch's `num_seqs` and `num_tokens` are
/// arguments of the operation.
///
/// # Shapes
/// - `page_table`: `[num_seqs, page_table_stride]` i32 (area doc: Layouts), `page_table_stride` in `1..=i32::MAX`
/// - `kv_lens`: `[num_seqs]` i32
/// - `cu_seqlens_q`: `[num_seqs + 1]` i32, values in `0..=num_tokens`
#[derive(Clone, Copy, Debug)]
pub struct PagedSeqs {
    pub page_table: DevPtr,
    pub page_table_stride: i64,
    pub kv_lens: DevPtr,
    pub cu_seqlens_q: DevPtr,
}

impl PagedSeqs {
    /// The arrays of a launch with sequences: `page_table`, `kv_lens`, `cu_seqlens_q` non-null, `page_table_stride` in
    /// 1..=i32::MAX.
    fn check(&self, op: &'static str) -> Result<()> {
        ensure!(
            !self.page_table.is_null()
                && !self.kv_lens.is_null()
                && !self.cu_seqlens_q.is_null()
                && (1..=i64::from(i32::MAX)).contains(&self.page_table_stride),
            Error::invalid_arg(
                op,
                "page_table, kv_lens and cu_seqlens_q non-null, page_table_stride in 1..=i32::MAX"
            )
        );
        Ok(())
    }
}

/// The dimensions of an operation over [`PagedSeqs`]: `num_seqs` in 0..=MAX_SEQS, `num_tokens` in 0..=max_tokens,
/// `max_q_len` in 1..=max_q_len_bound.
fn check_seq_dims(
    op: &'static str,
    num_seqs: i64,
    num_tokens: i64,
    max_q_len: i64,
    max_tokens: i64,
    max_q_len_bound: i64,
) -> Result<()> {
    ensure!(
        (0..=MAX_SEQS).contains(&num_seqs)
            && (0..=max_tokens).contains(&num_tokens)
            && (1..=max_q_len_bound).contains(&max_q_len),
        Error::invalid_arg(
            op,
            format!("num_seqs in 0..={MAX_SEQS}, num_tokens in 0..={max_tokens}, max_q_len in 1..={max_q_len_bound}")
        )
    );
    Ok(())
}

/// The tactic of one prefill launch ([`PrefillPlan::tactic`]): its backend and that backend's choice. The plan mirrors
/// a C struct, so the backends' own tactics are fields of the plan: [`PrefillPlan::sm_count`] for `Generation`, the
/// `kf_*` fields for `Kf`. The trtllm-gen tactics' launch parameters: `trtllm::FMHA_TACTICS`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrefillTactic {
    /// trtllm-gen context kernel (128-token x 1-head tiles).
    #[default]
    Context = 0,
    /// trtllm-gen generation kernel (16-token x 8-head tiles, KV split across CTAs).
    Generation = 1,
    /// Kernel Factory CuTe DSL kernel (AOT, host work list).
    Kf = 2,
}

/// Tactic of one prefill launch ([`prefill_plan_make`]). Default = context kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefillPlan {
    pub tactic: PrefillTactic,
    /// Generation: SM count its KV-split heuristic sees.
    pub sm_count: i32,
    /// KF: row of the launch's first token (= cu_seqlens_q of its first sequence).
    pub first_row: i64,
    /// KF: sequences the work list was planned for.
    pub num_seqs: i64,
    /// KF: the kernel set's tactic (`crate::cute::kf`) and the work list's sizes: work rows, CTA bins, merge rows,
    /// merge bins, partial slots (written by [`prefill_plan_make`], read by [`prefill_plan_upload`] and [`prefill`]).
    pub kf_tactic: i32,
    pub kf_num_work_rows: i32,
    pub kf_num_cta_bins: i32,
    pub kf_num_merge_rows: i32,
    pub kf_num_merge_bins: i32,
    pub kf_num_slots: i32,
}

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// Cubins that hold only kernels of the RubiKV KV format ([`kv_format_kernel`]).
pub(crate) const KV_FORMAT_CUBINS: [&str; 1] = ["attn_rk"];

/// `kernel` serves only a KV layout other than the default FP8 one (`--kv-format rubikv`, `--kv-dtype fp8_k8v4pt*`):
/// the [`KV_FORMAT_CUBINS`], the [`decode_dl`] tactics of those layouts and the single-store kernels of [`prep_k8v4`]
/// / [`image_k8v4`]. Default FP8 KV engines leave these unloaded ([`crate::preload_kernels`]).
pub(crate) fn kv_format_kernel(kernel: Kernel) -> bool {
    KV_FORMAT_CUBINS.contains(&CUBINS[KERNELS[kernel.0].cubin].0)
        || dl::DECODE_DL_TACTICS
            .iter()
            .any(|t| t.kernel == kernel && t.kv_format())
        || prep::k8v4_kernel(kernel)
}

/// Pushes the function attributes of this area's kernels (applied once per kernel and device at load,
/// cubins::func_attrs), from each family's tactic tables: required before the first launch of [`decode_kv4`] /
/// [`decode_dl`] / [`decode_dl_rk`] / [`prep_rk`] / [`out_rk`].
pub(crate) fn func_attrs(out: &mut Vec<FuncAttr>) {
    kv4::func_attrs(out);
    dl::func_attrs(out);
    rk::func_attrs(out);
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Loads the attention cubins into the current device's context (and, once per process, the KF kernel set). Call once
/// per device before the first attention launch (and before any CUDA-graph capture). Not graph capturable.
/// [`Error::Unsupported`]: the library has CuTe DSL kernel sets, none for this GPU's SM count (`gdn::init` and
/// `gemm::init` likewise; see [`crate::cute::cute_select`], Q36_ALLOW_SM_MISMATCH=1).
pub fn init() -> Result<()> {
    const OP: &str = "attn::init";
    // cudaGetDevice + cudaFree(nullptr): the runtime's primary context current (driver loads need one).
    let dev = current_device().map_err(|r| Error::cuda(OP, r))?;
    let mut created = false;
    DEVICES.get_or_try_init(dev, || {
        created = true;
        let runner = fmha::Runner::new().map_err(|e| e.into_error(OP))?;
        Ok(DeviceState {
            runner,
            sm_count: sm_count().map_err(|r| Error::cuda(OP, r))?,
        })
    })?;
    if !created {
        return Ok(());
    }
    crate::cute::kf::load().result(OP)
}

/// Per device ([`init`]): the trtllm-gen runner and the SM count.
pub(crate) struct DeviceState {
    runner: fmha::Runner,
    sm_count: i32,
}

static DEVICES: PerDevice<DeviceState> = PerDevice::new();

/// The current device's state, None before [`init`].
fn device_state() -> Option<Arc<DeviceState>> {
    DEVICES.get(current_device().unwrap_or(0))
}

const NOT_INITIALIZED: &str = "attn::init not called on this device";

/// Bytes of the workspace's scratch.
fn scratch_bytes(workspace_bytes: usize) -> usize {
    workspace_bytes.saturating_sub(SCRATCH_OFFSET)
}

/// `softmax_scale * log2(e)` in double, rounded once: the exp2 scale every attention kernel takes (1/16 gives the
/// kernels' former constant bit for bit).
fn scale_log2(softmax_scale: f32) -> f32 {
    (f64::from(softmax_scale) * std::f64::consts::LOG2_E) as f32
}

/// Workspace bytes for the shapes of [`decode`] and [`decode_dl`] on the current device with up to `max_seqs`
/// sequences (clamped to >= 1), q_len <= `max_q_len` (clamped to `1..=`[`DECODE_MAX_Q_LEN`]) and kv_lens <=
/// `max_kv_len` (the host max_kv_len you will pass, e.g. the model max for graph buckets). Prefill launches use
/// whatever workspace is available (their KV-split choice is capped by it); [`decode_kv4`] needs
/// [`decode_kv4_workspace_bytes`].
pub fn workspace_bytes(max_seqs: i64, max_q_len: i64, max_kv_len: i64) -> usize {
    let max_seqs = max_seqs.max(1);
    let max_q_len = max_q_len.clamp(1, DECODE_MAX_Q_LEN);
    let sms = sm_count().unwrap_or(0);
    let ws = SCRATCH_OFFSET + trtllm::scratch_need(max_seqs, max_q_len, max_kv_len, sms).max(kf::scratch_need());
    // The die-aware decode kernel ([`decode_dl`]) shares the workspace.
    ws.max(decode_dl_workspace_bytes(max_seqs))
}

/// Zeroes the workspace's split-KV semaphores and arrival counters (FP8, DL and KV4 kernels). Once after allocation
/// (stream-ordered memset).
///
/// # Shapes
/// - `workspace`: `[workspace_bytes]` u8, `workspace_bytes` >= 4 MiB (area doc: Layouts)
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn workspace_init(workspace: DevPtr, workspace_bytes: usize, stream: Stream) -> Result<()> {
    const OP: &str = "attn::workspace_init";
    ensure!(
        !workspace.is_null() && workspace_bytes >= SCRATCH_OFFSET,
        Error::workspace(OP, format!("a workspace of at least {SCRATCH_OFFSET} bytes"))
    );
    context(OP)?;
    let ws = workspace.addr();
    cuda(OP, cuMemsetD8Async(ws, 0, COUNTER_BYTES, stream.as_raw()))?;
    cuda(
        OP,
        cuMemsetD8Async(
            ws + KV4_COUNTER_OFFSET as CUdeviceptr,
            0,
            KV4_COUNTER_BYTES,
            stream.as_raw(),
        ),
    )?;
    cuda(
        OP,
        cuMemsetD8Async(
            ws + DL_COUNTER_OFFSET as CUdeviceptr,
            0,
            DL_COUNTER_BYTES,
            stream.as_raw(),
        ),
    )
}
