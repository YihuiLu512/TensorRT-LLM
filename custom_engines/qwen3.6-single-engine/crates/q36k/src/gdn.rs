// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Gated DeltaNet (GDN) layers of Qwen3.6-35B-A3B: everything between the in_proj_qkvz / in_proj_ba outputs and the
//! out_proj input. Spec: notes/model-and-recipe.md §2.3-2.5b.
//!
//! Kernels:
//! - family `decode.rs`: cubin `gdn_decode` (`csrc/gdn/gdn_decode.cu`): [`decode()`], [`decode_small`], [`decode_mid`],
//!   [`decode_mid3`], [`commit`], [`prefetch_state`]
//! - family `prefill.rs`: cubin `gdn_prefill` (`csrc/gdn/gdn_prefill.cu`): [`prefill()`] (conv, chunk passes,
//!   context-parallel prep / combine)
//! - family `prefill.rs`: CuTe DSL set `gdn_fi1` / `gdn_fi2` (`crate::cute::gdn`): the FlashInfer tactics of
//!   [`prefill()`]
//! - family `gdn.rs`: cubin `gdn_misc` (`csrc/gdn/gdn_misc.cu`): [`prepare_layer`], [`gated_norm`] (also the last step
//!   of [`prefill()`])
//!
//! Derived from CentML vLLM d48687fdee (Apache-2.0; multi-token WY recurrence of
//! vllm/model_executor/layers/mamba/ops/gdn_mtp_cuda.py, conv1d of gdn_conv_cuda.py), flash-linear-attention (MIT;
//! chunk algorithm) and FlashInfer gated_delta_net_chunked (BSD-3-Clause, with vLLM's v_split patch): `decode.rs`,
//! `prefill.rs`.
//!
//! Numerics: per token, value head h, f32: x = silu(conv4(qkv)); q,k,v = split(x); q^ = q*rsqrt(|q|^2+1e-6)*128^-0.5,
//! k^ = k*rsqrt(|k|^2+1e-6); g = -exp(A_log)*softplus(a+dt_bias) (threshold 20); beta = sigmoid(b);
//! S = exp(g)*S; S += k^ (x) beta*(v - S k^) (S[v][k], rank-1 on the v side); o = S q^;
//! out = bf16(rmsnorm(bf16(o)) * w * silu(z)) (plain weight, eps 1e-6). Value head h uses key head h / 2. The decode
//! operations agree up to rounding ([`decode_mid`], [`decode_mid3`]: bitwise with [`decode()`]); so do the prefill
//! tactics.
//!
//! Layouts (absolute token rows of the step; row strides in elements):
//! - qkvz `[num_rows, CONV_DIM + NUM_V_HEADS * HEAD_DIM]` bf16 = q 2048 | k 2048 | v 4096 | z 4096 (pre-conv; z is
//!   the output gate, from column [`CONV_DIM`])
//! - ba `[num_rows, BA_DIM]` bf16 = b 32 | a 32 (beta logits | decay logits)
//! - out `[num_rows, NUM_V_HEADS * HEAD_DIM]` bf16 = gated-RMSNorm'd core output, input of out_proj
//! - layer parameters (`params`, `[LAYER_PARAMS_BYTES]` u8, 16-byte aligned, written by [`prepare_layer`]): conv
//!   weight tap-major bf16 `[4][CONV_DIM]`, -exp(A_log) f32 `[NUM_V_HEADS]`, dt_bias f32 `[NUM_V_HEADS]`, norm weight
//!   f32 `[HEAD_DIM]`
//! - state (per layer, per sequence slot; the caller owns the pools, one slot per live sequence; [`State`]): ssm bf16
//!   `[NUM_V_HEADS][HEAD_DIM (V)][HEAD_DIM (K)]` ([`SSM_BYTES`] = 1 MiB): S, rounded to bf16 when stored; conv bf16
//!   `[CONV_ROWS][CONV_DIM]` ([`CONV_BYTES`] = 144 KiB): window of pre-conv inputs (oldest row first); pend u8
//!   `[PEND_BYTES]` (170 KiB): the last verify step's per-token recurrence inputs (k^ f32, v bf16, exp(g), beta per
//!   head)
//! - batch metadata ([`Batch`], device i32), shared by decode / verify sequences (1..[`MAX_Q_LEN`] tokens each) and
//!   prefill chunks: cu_seqlens `[num_seqs + 1]` = absolute token rows of sequence i are cu_seqlens[i] ..
//!   cu_seqlens[i+1]-1 (rows index qkvz / ba / out; a sequence with 0 tokens is skipped); positions `[num_rows]` =
//!   absolute position of each token row; slots `[num_seqs]` = state slot of sequence i. Pass sub-array pointers for
//!   a mixed batch (e.g. cu_seqlens + num_decode_seqs for the prefill part).
//!
//! Signatures: dimension scalars in this order: `num_seqs`, `row0`, `num_rows` (prefill), `max_q_len` (decode). They
//! are sizes fixed per CUDA-graph bucket; per-request values are read from device memory.
//!
//! Graph capture: Every operation is CUDA-graph capturable except [`init`] (it loads the CuTe DSL modules) and a first
//! [`prefill()`] call that takes a FlashInfer tactic before [`init`] ran (it loads them then). No operation allocates
//! or synchronizes.
//!
//! # State and checkpoint protocol
//!
//! "Committed" state of a slot = what the sequence's next token needs. Its representation depends on the slot's
//! pending count n = num_commit[slot] (i32, owned by the caller, indexed by slot):
//! - n == 0: canonical. ssm = S after the last token; conv rows 0..2 = the last 3 pre-conv inputs.
//! - n >= 1: the slot's last GDN op was a verify step ([`decode()`]) of T >= n tokens, of which the first n are
//!   committed (n = 1 + accepted drafts = tokens emitted by the sampler). ssm = S BEFORE those T tokens; pend holds
//!   their inputs; conv rows n-1 .. n+1 are the last 3 committed inputs.
//!
//! Commit protocol (deferred commit; no per-position state snapshots):
//! - [`decode()`] reads S once, first folds the n pending tokens of the previous step into it (writes the folded S back
//!   to the slot if n > 0), then runs this step's tokens in registers (outputs only) and stores their inputs to pend.
//!   State traffic per (layer, request, step): 1 read + 1 write of S (vs 1 + 5 writes for per-position snapshots).
//!   The caller then sets num_commit[slot] = accepted + 1 (sampler output).
//! - [`prefill()`] requires n == 0 for its slots and writes num_commit[slot] = 0. [`commit`] folds pending tokens into
//!   a canonical state (use before a prefill chunk, a copy/offload/swap of the slot, or when a finishing request still
//!   needs a checkpoint); like decode it only reads num_commit (num_commit is shared by all layers): the caller sets
//!   num_commit[slot] = 0 after committing every layer.
//! - The sampler must write num_commit only for verify rows (not for prefill-finishing rows), after this layer stack
//!   ran (i.e. at the end of the step).
//!
//! Checkpoints (prefix cache): the state "at boundary B" (B a multiple of [`CKPT_EVERY`] = 128, absolute position) =
//! canonical state after the tokens at positions < B: ssm + conv rows 0..2 (inputs at positions B-3..B-1; zeros before
//! position 0). It is written into checkpoint slots ([`Ckpt`]; separate pool pointers, may alias the state pools) by
//! whichever kernel commits token B-1: prefill (boundaries B with pos0 < B <= pos0 + len of a chunk), decode (when
//! folding pending tokens: B in (p - n, p], p = position of the step's first token) or commit. Destinations: per
//! sequence i, the boundaries it crosses in increasing order are numbered k = 0, 1, ... and go to checkpoint slot
//! ckpt_dst[ckpt_start[i] + k] (skipped if < 0). The number crossed is floor(end/128) - floor(start/128); the caller
//! sizes ckpt_dst accordingly (decode: <= 1). To resume from a checkpoint: copy its ssm and conv rows 0..2 into the
//! sequence's slot, set num_commit = 0 and prefill from position B (a slot whose first prefill token has position 0
//! starts from a zero state; its ssm and conv contents are ignored).

use crate::common::{cuda, ensure, ld_ok, ld_ok_msg};
use crate::cubins::k::gdn_misc;
use crate::cubins::{FuncAttr, Kernel};
use crate::launch::{dim1, launch, LaunchConfig};
use crate::{div_up, DevPtr, Error, Result, Stream};

pub(crate) mod decode;
pub(crate) mod prefill;

pub use decode::{commit, decode, decode_mid, decode_mid3, decode_small, prefetch_state, DecodeArgs};
pub use prefill::{prefill, prefill_force_tactic, prefill_workspace_bytes, PrefillArgs, PrefillTactic};

// ---- Fixed dimensions and bounds ------------------------------------------------------------------------------------

// Checked against the device by csrc/cubins/abi_gdn_decode.cu.

/// Key heads (device: `kHK`).
pub const NUM_K_HEADS: i64 = 16;
/// Value heads; value head h uses key head h / 2 (device: `kHV`).
pub const NUM_V_HEADS: i64 = 32;
/// Head dim of keys and values (device: `kD`).
pub const HEAD_DIM: i64 = 128;
/// Conv channels, q 2048 | k 2048 | v 4096 (device: `kConvDim`).
pub const CONV_DIM: i64 = 8192;
/// Columns of ba, b 32 | a 32 (device: `Q36K_GDN_BA_DIM`).
pub const BA_DIM: i64 = 64;
/// Checkpoint boundary spacing in positions (device: `kCkptEvery`).
pub const CKPT_EVERY: i64 = 128;
/// Conv window rows per slot, 3 + ([`MAX_Q_LEN`] - 1) (device: `kConvRows`).
pub const CONV_ROWS: i64 = 9;
/// Largest `max_q_len` of the decode operations, 1 + 6 MTP drafts (device: `kMaxQ`).
pub const MAX_Q_LEN: i64 = 7;
/// ssm bytes per slot: bf16 `[NUM_V_HEADS][HEAD_DIM][HEAD_DIM]` (device: `Q36K_GDN_SSM_ELEMS * 2`).
pub const SSM_BYTES: usize = (NUM_V_HEADS * HEAD_DIM * HEAD_DIM * 2) as usize;
/// conv bytes per slot: bf16 `[CONV_ROWS][CONV_DIM]` (device: `Q36K_GDN_CONV_ELEMS * 2`).
pub const CONV_BYTES: usize = (CONV_ROWS * CONV_DIM * 2) as usize;
/// Pending-token bytes per value head (device: `Q36K_GDN_PEND_HEAD_BYTES`).
pub const PEND_HEAD_BYTES: usize = 5440;
/// Pending-token bytes per slot, `[NUM_V_HEADS][PEND_HEAD_BYTES]` (device: `Q36K_GDN_PEND_BYTES`).
pub const PEND_BYTES: usize = NUM_V_HEADS as usize * PEND_HEAD_BYTES;
/// Bytes of one layer's kernel-ready parameters; layout: module doc (device: `kParBytes`).
pub const LAYER_PARAMS_BYTES: usize = (4 * CONV_DIM * 2 + NUM_V_HEADS * 4 * 2 + HEAD_DIM * 4) as usize;
/// First z column of qkvz (device: `kZCol`).
pub(crate) const Z_COL: i64 = CONV_DIM;

/// Sequence bound of [`decode()`] and [`commit`] (host only).
pub const MAX_SEQS: i64 = 1 << 24;
/// Sequence bound of [`decode_small`] and [`prefetch_state`] (host only).
pub const DECODE_SMALL_MAX_SEQS: i64 = 256;
/// Sequence bound of [`decode_mid`] and [`decode_mid3`] (host only).
pub const DECODE_MID_MAX_SEQS: i64 = 1 << 20;
/// Largest `max_q_len` of [`decode_mid3`]: its largest instantiation (host only).
pub const DECODE_MID3_MAX_Q_LEN: i64 = 6;

/// Pending counts a decode call with bound `max_q_len` folds: `num_commit[slot] <= pend_bound(max_q_len)` (6 for
/// max_q_len <= 6, else max_q_len; device: `Q36K_GDN_PEND_BOUND`). A caller whose steps may verify 7 tokens therefore
/// passes max_q_len 7 to every decode call.
pub const fn pend_bound(max_q_len: i64) -> i64 {
    if max_q_len > 6 {
        max_q_len
    } else {
        6
    }
}

// ---- Public types ---------------------------------------------------------------------------------------------------

/// State pools of one layer. Slot s: ssm + s * ssm_stride (bf16 elements, multiple of 8, 16-byte aligned base),
/// conv + s * conv_stride (bf16 elements, multiple of 8, 16-byte aligned base), pend + s * pend_stride (bytes,
/// multiple of 16, 16-byte aligned base); per-slot layouts: module doc.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub ssm: DevPtr,
    pub ssm_stride: i64,
    pub conv: DevPtr,
    pub conv_stride: i64,
    pub pend: DevPtr,
    pub pend_stride: i64,
}

impl State {
    /// The pools an operation uses are non-null, 16-byte aligned and their strides multiples of 8 (ssm, conv) / 16
    /// (pend; checked when `pend`: decode, commit, prefetch).
    fn check(&self, op: &'static str, pend: bool) -> Result<()> {
        let pool = |p: DevPtr| !p.is_null() && p.is_aligned(16);
        ensure!(
            pool(self.ssm)
                && self.ssm_stride % 8 == 0
                && pool(self.conv)
                && self.conv_stride % 8 == 0
                && (!pend || (pool(self.pend) && self.pend_stride % 16 == 0)),
            Error::invalid_arg(
                op,
                "state: non-null 16-byte aligned pools, ssm / conv strides multiples of 8, pend_stride of 16"
            )
        );
        Ok(())
    }
}

/// Checkpoint pools of one layer (only conv rows 0..2 of a checkpoint slot are written). Slot s: ssm + s *
/// ssm_stride, conv + s * conv_stride (bf16 elements, multiples of 8, 16-byte aligned bases).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ckpt {
    pub ssm: DevPtr,
    pub ssm_stride: i64,
    pub conv: DevPtr,
    pub conv_stride: i64,
}

impl Ckpt {
    /// With checkpoints on (`batch.ckpt_dst` non-null): `batch.ckpt_start` non-null and the pools as [`State`]'s.
    fn check(&self, op: &'static str, batch: &Batch) -> Result<()> {
        let pool = |p: DevPtr| !p.is_null() && p.is_aligned(16);
        ensure!(
            batch.ckpt_dst.is_null()
                || (!batch.ckpt_start.is_null()
                    && pool(self.ssm)
                    && self.ssm_stride % 8 == 0
                    && pool(self.conv)
                    && self.conv_stride % 8 == 0),
            Error::invalid_arg(
                op,
                "ckpt: with ckpt_dst, ckpt_start and non-null 16-byte aligned pools, strides multiples of 8"
            )
        );
        Ok(())
    }
}

/// Batch metadata (device i32 arrays). ckpt_start / ckpt_dst may be null (no checkpoints).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Batch {
    /// `[num_seqs + 1]`.
    pub cu_seqlens: DevPtr,
    /// `[num_rows]` (commit: `[num_seqs]`).
    pub positions: DevPtr,
    /// `[num_seqs]`.
    pub slots: DevPtr,
    /// `[num_seqs]`.
    pub ckpt_start: DevPtr,
    /// `[sum of boundaries crossed]`.
    pub ckpt_dst: DevPtr,
}

impl Batch {
    /// positions and slots are non-null, and cu_seqlens when `cu_seqlens` (every operation but commit).
    fn check(&self, op: &'static str, cu_seqlens: bool) -> Result<()> {
        ensure!(
            !(self.positions.is_null() || self.slots.is_null() || (cu_seqlens && self.cu_seqlens.is_null())),
            Error::invalid_arg(
                op,
                "batch: cu_seqlens (except for commit), positions and slots must be non-null"
            )
        );
        Ok(())
    }
}

/// MXFP8 copy of the output (gated-norm result) for the out_proj GEMM (fused producer, [`crate::gemm`]): xq e4m3
/// `[m, NUM_V_HEADS * HEAD_DIM]` contiguous (16-byte aligned), xsf ue8m0 scales in the layout the gemm area's MXFP8
/// quantization writes for (m, n, 4096), i.e. for a GEMM of output width n. A call quantizes exactly the output rows
/// it produces (bitwise what that quantization makes of its bf16 output rows) and zeroes the scale padding rows >= m.
/// Operations take `Option<Mxfp8>`: None (or a null xq) = off.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mxfp8 {
    pub xq: DevPtr,
    pub xsf: DevPtr,
    pub m: i64,
    pub n: i64,
}

/// Output format of an operation with an `Option<Mxfp8>` target: the kernels' QL template argument, the index of a
/// tactic's per-output kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuantLayout {
    /// bf16 out only.
    Off = 0,
    /// MXFP8 with R8c4 scales.
    R8c4 = 1,
    /// MXFP8 with R128c4 scales.
    R128c4 = 2,
}

impl Mxfp8 {
    /// The output format of target `quant` (the layout is the gemm area's act_sf_layout(m, n, 4096)); an
    /// invalid-argument error unless xsf is non-null, m, n >= 1 and xq 16-byte aligned.
    fn layout(quant: Option<Mxfp8>, op: &'static str) -> Result<QuantLayout> {
        let Some(q) = quant.filter(|q| !q.xq.is_null()) else {
            return Ok(QuantLayout::Off);
        };
        ensure!(
            !(q.xsf.is_null() || q.m < 1 || q.n < 1 || !q.xq.is_aligned(16)),
            Error::invalid_arg(op, "quant: xsf must be non-null, m and n >= 1, xq 16-byte aligned")
        );
        Ok(
            if crate::gemm::act_sf_layout(q.m, q.n, NUM_V_HEADS * HEAD_DIM) == crate::gemm::ActSfLayout::R8c4 {
                QuantLayout::R8c4
            } else {
                QuantLayout::R128c4
            },
        )
    }
}

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// prepare_kernel threads (host only).
const PREPARE_THREADS: u32 = 256;
/// gated_norm_kernel threads (host only: the kernel's `__launch_bounds__(256)`).
const GATED_NORM_THREADS: u32 = 256;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// A gated RMSNorm instantiation gated_norm_kernel<QL, U>: U row units per half-warp.
#[derive(Debug)]
struct GatedNormTactic {
    /// Stable name (tests).
    #[cfg_attr(not(test), allow(dead_code))]
    name: &'static str,
    /// Per output format ([`QuantLayout`] index).
    kernels: [Kernel; 3],
    threads: u32,
    /// Row units per half-warp (U).
    units: i64,
    /// Smallest `num_rows` it is selected for.
    min_rows: i64,
}

/// Gated RMSNorm instantiations: 4 units per half-warp from 2048 rows (>= 1024 blocks), 1 below.
const GATED_NORM_TACTICS: &[GatedNormTactic] = &[
    GatedNormTactic {
        name: "gated_norm_u1",
        kernels: [
            gdn_misc::Q36K_GDN_GATED_NORM_KERNEL_0_1,
            gdn_misc::Q36K_GDN_GATED_NORM_KERNEL_1_1,
            gdn_misc::Q36K_GDN_GATED_NORM_KERNEL_2_1,
        ],
        threads: GATED_NORM_THREADS,
        units: 1,
        min_rows: 0,
    },
    GatedNormTactic {
        name: "gated_norm_u4",
        kernels: [
            gdn_misc::Q36K_GDN_GATED_NORM_KERNEL_0_4,
            gdn_misc::Q36K_GDN_GATED_NORM_KERNEL_1_4,
            gdn_misc::Q36K_GDN_GATED_NORM_KERNEL_2_4,
        ],
        threads: GATED_NORM_THREADS,
        units: 4,
        min_rows: 2048,
    },
];

/// The gated RMSNorm tactic of `num_rows` (>= 0): the last whose `min_rows` it reaches.
fn select_gated_norm(num_rows: i64) -> &'static GatedNormTactic {
    let i = GATED_NORM_TACTICS
        .iter()
        .rposition(|t| num_rows >= t.min_rows)
        .unwrap_or(0);
    &GATED_NORM_TACTICS[i]
}

/// Pushes the function attributes of this area's kernels (applied once per kernel and device at load,
/// cubins::func_attrs), derived from the tactic tables: opt-in dynamic shared memory (and the full carveout of the mid
/// decode kernels).
pub(crate) fn func_attrs(out: &mut Vec<FuncAttr>) {
    decode::func_attrs(out);
    prefill::func_attrs(out);
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Loads the CuTe DSL kernel modules of the FlashInfer tactics of [`prefill()`] (the set of this GPU's SM count).
/// Optional: call once before capturing CUDA graphs that contain [`prefill()`] (otherwise the first eager prefill call
/// loads them). [`Error::Unsupported`]: no set for this SM count; [`Error::Cuda`]: a module of the set failed to load
/// (its CUresult).
pub fn init() -> Result<()> {
    const OP: &str = "gdn::init";
    crate::cute::gdn::load().result(OP)
}

/// Writes one layer's kernel-ready parameters from its BF16 HF tensors (conv1d.weight, A_log, dt_bias, norm.weight).
///
/// # Shapes
/// - `params`: `[LAYER_PARAMS_BYTES]` u8, 16-byte aligned (layout: area doc)
/// - `conv1d_weight`: `[CONV_DIM, 1, 4]` bf16
/// - `a_log`, `dt_bias`: `[NUM_V_HEADS]` bf16
/// - `norm_weight`: `[HEAD_DIM]` bf16
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn prepare_layer(
    params: DevPtr,
    conv1d_weight: DevPtr,
    a_log: DevPtr,
    dt_bias: DevPtr,
    norm_weight: DevPtr,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "gdn::prepare_layer";
    ensure!(
        !(params.is_null() || conv1d_weight.is_null() || a_log.is_null() || dt_bias.is_null() || norm_weight.is_null()),
        Error::invalid_arg(
            OP,
            "params, conv1d_weight, a_log, dt_bias and norm_weight must be non-null"
        )
    );
    ensure!(
        params.is_aligned(16),
        Error::invalid_arg(OP, "params must be 16-byte aligned")
    );
    let grid = (CONV_DIM / i64::from(PREPARE_THREADS)) as u32;
    // No PDL: prepare_kernel does not wait on griddepcontrol.
    let cfg = LaunchConfig::plain(dim1(grid), dim1(PREPARE_THREADS), 0, stream);
    cuda(
        OP,
        launch!(gdn_misc::Q36K_GDN_PREPARE_KERNEL, &cfg; params, conv1d_weight, a_log, dt_bias, norm_weight),
    )
}

/// Standalone gated RMSNorm: `out[r, h*128 + d] = bf16(o_n * w[d] * silu(z[r, h*128 + d]))`, o_n = rmsnorm over the
/// 128 values of head h of bf16 o (f32 math, eps 1e-6). `out` may alias `o`.
///
/// # Shapes
/// - `out`: `[num_rows, NUM_V_HEADS * HEAD_DIM]` bf16, row stride `ld_out` (a multiple of 8,
///   `>= NUM_V_HEADS * HEAD_DIM`), 16-byte aligned
/// - `o`: `[num_rows, NUM_V_HEADS * HEAD_DIM]` bf16, row stride `ld_o` (a multiple of 8, `>= NUM_V_HEADS * HEAD_DIM`),
///   16-byte aligned
/// - `z`: `[num_rows, NUM_V_HEADS * HEAD_DIM]` bf16, row stride `ld_z` (a multiple of 8, `>= NUM_V_HEADS * HEAD_DIM`),
///   16-byte aligned: qkvz + [`CONV_DIM`] columns with `ld_z` = `ld_qkvz`
/// - `params`: `[LAYER_PARAMS_BYTES]` u8 ([`prepare_layer`])
/// - `num_rows >= 0`
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gated_norm(
    out: DevPtr,
    ld_out: i64,
    o: DevPtr,
    ld_o: i64,
    z: DevPtr,
    ld_z: i64,
    params: DevPtr,
    num_rows: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "gdn::gated_norm";
    ensure!(num_rows >= 0, Error::invalid_arg(OP, "num_rows must be >= 0"));
    if num_rows == 0 {
        return Ok(());
    }
    ensure!(
        !(out.is_null() || o.is_null() || z.is_null() || params.is_null()),
        Error::invalid_arg(OP, "out, o, z and params must be non-null")
    );
    const WIDTH: i64 = NUM_V_HEADS * HEAD_DIM;
    ensure!(
        ld_ok(ld_out, WIDTH, 8) && ld_ok(ld_o, WIDTH, 8) && ld_ok(ld_z, WIDTH, 8),
        Error::invalid_arg(
            OP,
            ["ld_out", "ld_o", "ld_z"]
                .map(|ld| ld_ok_msg(ld, "NUM_V_HEADS * HEAD_DIM", 8))
                .join("; ")
        )
    );
    ensure!(
        out.is_aligned(16) && o.is_aligned(16) && z.is_aligned(16),
        Error::invalid_arg(OP, "out, o and z must be 16-byte aligned")
    );
    let rows = GatedNormRows {
        out,
        ld_out,
        o,
        ld_o,
        z,
        ld_z,
        num_rows,
        omap: DevPtr::NULL,
    };
    launch_gated_norm(OP, &rows, params, QuantLayout::Off, None, 0, stream)
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// The rows of a gated RMSNorm launch: out row r <- o row omap[r] (omap null: r), gate z row r.
#[derive(Clone, Copy)]
struct GatedNormRows {
    out: DevPtr,
    ld_out: i64,
    o: DevPtr,
    ld_o: i64,
    z: DevPtr,
    ld_z: i64,
    num_rows: i64,
    omap: DevPtr,
}

/// Gated RMSNorm launch over `rows`; with `ql` on (the layout of `quant`) MXFP8 rows row0 + r of `quant` instead of
/// bf16 out rows.
///
/// # Safety
/// As [`gated_norm`]: every device array is valid for its shapes in the current context, and `stream` is a valid stream
/// of that context.
unsafe fn launch_gated_norm(
    op: &'static str,
    rows: &GatedNormRows,
    params: DevPtr,
    ql: QuantLayout,
    quant: Option<Mxfp8>,
    row0: i64,
    stream: Stream,
) -> Result<()> {
    let tactic = select_gated_norm(rows.num_rows);
    let kernel = tactic.kernels[ql as usize];
    let q = quant.unwrap_or_default();
    let (xq, xsf) = (q.xq, q.xsf);
    let (q_m, q_row0) = if ql == QuantLayout::Off {
        (0i64, 0i64)
    } else {
        (q.m, row0)
    };
    let GatedNormRows {
        out,
        ld_out,
        o,
        ld_o,
        z,
        ld_z,
        num_rows,
        omap,
    } = *rows;
    let grid = div_up(num_rows * NUM_V_HEADS, 16 * tactic.units) as u32;
    // No PDL: gated_norm_kernel does not wait on griddepcontrol.
    let cfg = LaunchConfig::plain(dim1(grid), dim1(tactic.threads), 0, stream);
    cuda(
        op,
        launch!(kernel, &cfg; out, ld_out, o, ld_o, z, ld_z, params, num_rows, omap, xq, xsf, q_m, q_row0),
    )
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cubins::k::{gdn_decode, gdn_prefill};
    use crate::cubins::FuncValue;

    /// The function attributes as listed by hand before they were derived from the tactic tables (smem sizes as the
    /// device constants they mirror).
    fn reference_func_attrs() -> Vec<FuncAttr> {
        let smem = FuncAttr::max_dynamic_smem;
        vec![
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_0_5_6_FALSE, 195904),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_1_5_6_FALSE, 195904),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_2_5_6_FALSE, 195904),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_0_5_6_TRUE, 195904),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_1_5_6_TRUE, 195904),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_2_5_6_TRUE, 195904),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_0_6_6_FALSE, 216896),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_1_6_6_FALSE, 216896),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_2_6_6_FALSE, 216896),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_0_6_6_TRUE, 216896),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_1_6_6_TRUE, 216896),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_2_6_6_TRUE, 216896),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_0_7_7_FALSE, 226592),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_1_7_7_FALSE, 226592),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_2_7_7_FALSE, 226592),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_0_7_7_TRUE, 226592),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_1_7_7_TRUE, 226592),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_2_7_7_TRUE, 226592),
            smem(gdn_decode::Q36K_GDN_DECODE_KERNEL_0_1_7_FALSE, 178272),
            smem(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_0_5_6, 100224),
            FuncAttr::preferred_carveout(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_0_5_6, 100),
            smem(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_1_5_6, 100224),
            FuncAttr::preferred_carveout(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_1_5_6, 100),
            smem(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_2_5_6, 100224),
            FuncAttr::preferred_carveout(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_2_5_6, 100),
            smem(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_0_6_6, 106896),
            FuncAttr::preferred_carveout(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_0_6_6, 100),
            smem(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_1_6_6, 106896),
            FuncAttr::preferred_carveout(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_1_6_6, 100),
            smem(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_2_6_6, 106896),
            FuncAttr::preferred_carveout(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_2_6_6, 100),
            smem(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_0_7_7, 110128),
            FuncAttr::preferred_carveout(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_0_7_7, 100),
            smem(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_1_7_7, 110128),
            FuncAttr::preferred_carveout(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_1_7_7, 100),
            smem(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_2_7_7, 110128),
            FuncAttr::preferred_carveout(gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_2_7_7, 100),
            smem(gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_0_5_6, 67456),
            FuncAttr::preferred_carveout(gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_0_5_6, 100),
            smem(gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_1_5_6, 67456),
            FuncAttr::preferred_carveout(gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_1_5_6, 100),
            smem(gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_2_5_6, 67456),
            FuncAttr::preferred_carveout(gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_2_5_6, 100),
            smem(gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_0_6_6, 74128),
            FuncAttr::preferred_carveout(gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_0_6_6, 100),
            smem(gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_1_6_6, 74128),
            FuncAttr::preferred_carveout(gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_1_6_6, 100),
            smem(gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_2_6_6, 74128),
            FuncAttr::preferred_carveout(gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_2_6_6, 100),
            smem(gdn_prefill::Q36K_GDN_PREFILL_CONV_KERNEL_FALSE_6, 24576),
            smem(gdn_prefill::Q36K_GDN_PREFILL_CONV_KERNEL_FALSE_12, 36864),
            smem(gdn_prefill::Q36K_GDN_PREFILL_CONV_KERNEL_TRUE_6, 24576),
            smem(gdn_prefill::Q36K_GDN_PREFILL_CONV_KERNEL_TRUE_12, 36864),
            smem(gdn_prefill::Q36K_GDN_CHUNK_PREP_KERNEL, 112640),
            smem(gdn_prefill::Q36K_GDN_CHUNK_STATE_KERNEL_32_1, 109572),
            smem(gdn_prefill::Q36K_GDN_CHUNK_STATE_KERNEL_32_2, 141828),
            smem(gdn_prefill::Q36K_GDN_CP_COMBINE_KERNEL, 73728),
        ]
    }

    /// Per kernel: its attributes (attr, value) in application order.
    fn by_kernel(attrs: &[FuncAttr]) -> std::collections::BTreeMap<usize, Vec<(i32, FuncValue)>> {
        let mut m = std::collections::BTreeMap::<usize, Vec<_>>::new();
        for a in attrs {
            m.entry(a.kernel.0).or_default().push((a.attr, a.value));
        }
        m
    }

    #[test]
    fn gated_norm_tactics_names_unique() {
        let names: std::collections::BTreeSet<_> = GATED_NORM_TACTICS.iter().map(|t| t.name).collect();
        assert_eq!(names.len(), GATED_NORM_TACTICS.len());
    }

    #[test]
    fn gated_norm_tactics_covers_domain() {
        for num_rows in [0, 1, 2047, 2048, 1 << 20, i64::MAX] {
            assert!(num_rows >= select_gated_norm(num_rows).min_rows, "{num_rows}");
        }
    }

    #[test]
    fn gated_norm_tactics_boundaries() {
        assert_eq!(select_gated_norm(0).name, "gated_norm_u1");
        assert_eq!(select_gated_norm(2047).name, "gated_norm_u1");
        assert_eq!(select_gated_norm(2048).name, "gated_norm_u4");
        assert_eq!(select_gated_norm(i64::MAX).units, 4);
    }

    #[test]
    fn gated_norm_tactics_reachable() {
        for t in GATED_NORM_TACTICS {
            assert_eq!(select_gated_norm(t.min_rows).name, t.name);
        }
    }

    #[test]
    fn fixed_dimensions() {
        assert_eq!(SSM_BYTES, 1 << 20);
        assert_eq!(CONV_BYTES, 9 * 8192 * 2);
        assert_eq!(PEND_BYTES, 32 * 5440);
        assert_eq!(LAYER_PARAMS_BYTES, 4 * 8192 * 2 + 32 * 4 + 32 * 4 + 128 * 4);
        assert_eq!(Z_COL, CONV_DIM);
        assert_eq!(CONV_ROWS, 3 + MAX_Q_LEN - 1);
    }

    #[test]
    fn func_attrs_match_reference() {
        let mut got = Vec::new();
        func_attrs(&mut got);
        let want = reference_func_attrs();
        assert_eq!(got.len(), want.len());
        assert_eq!(by_kernel(&got), by_kernel(&want));
    }
}
