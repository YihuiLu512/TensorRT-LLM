// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! RubiKV compressed target KV (q36-engine `--kv-format rubikv:<recipe>`; numerics and storage: area doc): the write
//! path [`prep_rk`], [`out_rk`], [`commit_rk`]. The decode / verify reader over the compressed storage is
//! [`decode_dl_rk`](super::decode_dl_rk).
//!
//! Kernels: cubin `attn_rk` (`csrc/attn/attn_rk.cu`).
use std::ffi::c_int;
use std::sync::atomic::{AtomicI32, Ordering};

use super::{PagedSeqs, GROUP, MAX_SEQS, NUM_KV_HEADS, OUT_DIM, OUT_RK_MAX_ROWS, PREP_RK_MAX_TOKENS, RK_SLAB_BYTES};
use crate::common::{cuda, current_device, ensure, ld_ok, ld_ok_msg, sm_count, PerDevice};
use crate::cubins::k::attn_rk;
use crate::cubins::{function, FuncAttr, Kernel};
use crate::ffi::cuOccupancyMaxActiveClusters;
use crate::gemm::mxfp8::SfLayout;
use crate::launch::{dim1, launch, LaunchConfig};
use crate::{div_up, DevPtr, Error, Result, Stream};

// ---- Public types ---------------------------------------------------------------------------------------------------

/// Element offset in a rotation part of [`RkLayer`] of the row-major element `i` = (h 256 + row) 256 + col of the
/// bf16 matrix [2 h][256 row][256 col]. Piece layout: each kv head's 128-row half nb is 16 pieces of 4 KiB (piece j:
/// bytes [32 j, +32) of every 512 B row), at ((2 h + nb) 16 + j) 4096 bytes; a piece is the no-swizzle K-major UMMA
/// core-matrix image of its 128 x 32 B (row r's bytes [16 s, +16) at (r / 8) 256 + 128 s + (r % 8) 16). prep_rk /
/// out_rk load a row per lane (a warp's 16 B loads then read 4 whole 128 B lines instead of 32) and prep_rk copies
/// whole pieces into its UMMA images (csrc/attn/attn_rk.cu rot_setup).
pub const fn rot_part_offset(i: usize) -> usize {
    let (h, row, col) = (i >> 16, (i >> 8) & 255, i & 255);
    let (nb, r, j, s, e) = (row >> 7, row & 127, col >> 4, (col >> 3) & 1, col & 7);
    (((2 * h + nb) * 16 + j) << 11) + ((r >> 3) << 7) + (s << 6) + ((r & 7) << 3) + e
}

/// Device recipe of one target layer (built at load from the recipe file; R = B0 + B1 + B2 in bf16 parts, RN-even
/// remainders, exact to fp32). All pointers 16-byte aligned device memory.
#[derive(Clone, Copy, Debug, Default)]
pub struct RkLayer {
    /// bf16 [2 h][256 e][256 d]: R_k parts (B images of z = R x, K-major), in the piece layout ([`rot_part_offset`]).
    pub rk: [DevPtr; 3],
    /// bf16 [2 h][256 e][256 d]: R_v parts, piece layout.
    pub rv: [DevPtr; 3],
    /// bf16 [2 h][256 d][256 e]: (R_v^T / d8_v) parts (output de-rotation), piece layout.
    pub rvt: [DevPtr; 3],
    /// f32 [2][256] R_k mu_k.
    pub rmu_k: DevPtr,
    /// f32 [2][256] R_v mu_v.
    pub rmu_v: DevPtr,
    /// f32 [2][256] storage scales d (MX encode), K.
    pub d_k: DevPtr,
    /// f32 [2][256] storage scales d, V.
    pub d_v: DevPtr,
    /// f32 [2][256] window scales d8, K (= d_k).
    pub d8_k: DevPtr,
    /// f32 [2][256] window scales d8, V (d8_v / d_v in {1, 2}).
    pub d8_v: DevPtr,
    /// f32 [2][256] D / d_k, D = max d_k of the layer.
    pub qpre: DevPtr,
    /// f32 [2][256] mu_v.
    pub mu_v: DevPtr,
    /// (1/16) / D: the attention's softmax scale on q''.
    pub softmax_scale: f32,
}

impl RkLayer {
    /// Every pointer non-null, the rotation parts 16-byte aligned.
    fn check(&self, op: &'static str) -> Result<()> {
        ensure!(
            self.rk
                .iter()
                .chain(&self.rv)
                .chain(&self.rvt)
                .all(|p| !p.is_null() && p.is_aligned(16))
                && [self.rmu_k, self.rmu_v, self.d_k, self.d_v, self.d8_k, self.d8_v, self.qpre, self.mu_v,]
                    .iter()
                    .all(|p| !p.is_null()),
            Error::invalid_arg(op, "a complete recipe layer (rotation parts 16-byte aligned)")
        );
        Ok(())
    }
}

/// Compressed storage of one target layer and the step's window page table (area doc: Layouts).
#[derive(Clone, Copy, Debug, Default)]
pub struct RkKv {
    /// Compressed pool [num_pages][2][RK_SLAB_BYTES] (die-localized halves like the FP8 pools).
    pub pages: DevPtr,
    pub num_pages: i64,
    /// Window page pool [num_win_pages][2][128][512].
    pub window: DevPtr,
    pub num_win_pages: i64,
    /// i32 window page of block k of batch sequence b at [b * page_table_stride + k] (-1: none); the rows and stride
    /// of the batch page table the launch takes.
    pub win_page_table: DevPtr,
    /// [num_slots][2][16][512].
    pub sinks: DevPtr,
    pub num_slots: i64,
}

impl RkKv {
    /// The write path's requirements: every pool and the window page table non-null and 16-byte aligned, num_slots
    /// and num_win_pages > 0.
    fn check(&self, op: &'static str) -> Result<()> {
        ensure!(
            !self.pages.is_null()
                && !self.window.is_null()
                && !self.win_page_table.is_null()
                && !self.sinks.is_null()
                && self.num_slots > 0
                && self.num_win_pages > 0
                && self.pages.is_aligned(16)
                && self.window.is_aligned(16)
                && self.sinks.is_aligned(16),
            Error::invalid_arg(
                op,
                "compressed storage: kv pages / window pages / sinks (16-byte aligned), a window page table, \
                 num_slots and num_win_pages > 0"
            )
        );
        Ok(())
    }
}

/// FP8 image of keys [0, L) of the step's imaged sequences (today's FP8 page format, one image per sequence), for the
/// FP8 prefill kernels (KF / trtllm-gen). Sequences b in [first_seq, num_seqs) have an image: block k in scratch page
/// page_table[b * page_table_stride + k] (rows b < first_seq unused; same row indexing as the batch page table, so the
/// attention launches offset it the same way).
#[derive(Clone, Copy, Debug, Default)]
pub struct RkScratch {
    pub pages: DevPtr,
    pub num_pages: i64,
    pub page_table: DevPtr,
    pub page_table_stride: i64,
    pub first_seq: i64,
    /// NULL, or i32 per batch row b >= first_seq: -1 = b's image is assembled whole; kw >= 0 = the image is kept from
    /// b's previous chunk in this layer: rows [0, kw) hold their decoded keys and [kw, p0) the window rows, so only
    /// rows [kw, ws(p0)) are decoded (no sinks or window rows copied). kw is ws of that chunk's first row.
    pub keep: DevPtr,
    /// Some image is assembled whole and has rows below p0 (prep_rk's assembly copies sinks / window rows).
    pub fresh_rows: bool,
    /// Rows to decode ([max(kw, 16), ws(p0)) of each image) summed over the images: 0 = none (no MX assembly). Steps
    /// whose launches must not depend on it (graph-replayed) or that do not count pass `i64::MAX`.
    pub decode_rows: i64,
}

/// Arguments of [`prep_rk`].
#[derive(Clone, Copy, Debug)]
pub struct PrepRkArgs {
    pub q_fp8: DevPtr,
    pub kv: RkKv,
    pub pf: Option<RkScratch>,
    pub counters: DevPtr,
    pub qkv: DevPtr,
    pub q_norm_w: DevPtr,
    pub k_norm_w: DevPtr,
    pub rk: RkLayer,
    pub positions: DevPtr,
    pub page_table: Option<DevPtr>,
    pub page_table_stride: i64,
    pub cu_seqlens_q: DevPtr,
    pub slots: DevPtr,
    pub num_seqs: i64,
    pub num_decode_seqs: i64,
    pub num_tokens: i64,
}

/// Arguments of [`commit_rk`] (and of [`out_rk`]'s commit): the commit work of a target layer's step beyond the
/// device-derived units.
#[derive(Clone, Copy, Debug)]
pub struct CommitRkArgs {
    /// The layer's compressed storage (encoded units, sinks written).
    pub kv: RkKv,
    /// The step's image scratch; None: no imaged sequences.
    pub pf: Option<RkScratch>,
    /// This layer's sinks copy of checkpoint c at ckpt_snap_base + c * ckpt_bytes.
    pub ckpt_snap_base: DevPtr,
    pub ckpt_bytes: usize,
    /// [`RK_COUNTERS`](super::RK_COUNTERS): DEMOTE_SAT of encoded values.
    pub counters: DevPtr,
    /// `page_table`: the compressed pages (the batch page table); `kv_lens`: L after the step.
    pub seqs: PagedSeqs,
    /// [num_seqs] sink slot of each sequence.
    pub slots: DevPtr,
    /// [num_snap][3] (sequence b, block-aligned position L, checkpoint id): this step's prefill GDN saves; their
    /// checkpoint records get the sinks, copied from b's image (the window blocks are shared window pages).
    pub snap: DevPtr,
    pub num_seqs: i64,
    /// Rows of sequences b < num_decode_seqs are in their window pages, the others in `pf`'s image.
    pub num_decode_seqs: i64,
    pub num_snap: i64,
    /// Commit tasks (graphs: fixed; eager: from the step's unit count): rk_commit_kernel's CTAs, capped at
    /// [`COMMIT_CTAS_PER_SM`] per SM ([`COMMIT_CTAS_PER_SM_DECODE`] in decode-only steps; a CTA loops over its tasks).
    pub enc_ctas: i64,
}

impl CommitRkArgs {
    /// The commit's dimension checks.
    fn check_dims(&self, op: &'static str) -> Result<()> {
        ensure!(
            (0..=MAX_SEQS).contains(&self.num_seqs)
                && (0..=self.num_seqs).contains(&self.num_decode_seqs)
                && self.enc_ctas >= 0,
            Error::invalid_arg(
                op,
                format!("commit: num_decode_seqs <= num_seqs <= {MAX_SEQS}, enc_ctas >= 0")
            )
        );
        Ok(())
    }

    /// The commit's pointer checks (commit work to do).
    fn check_arrays(&self, op: &'static str) -> Result<()> {
        self.kv.check(op)?;
        self.seqs.check(op)?;
        ensure!(
            !self.slots.is_null()
                && !self.counters.is_null()
                && (self.num_seqs == self.num_decode_seqs || self.pf.is_some())
                && self.pf.is_none_or(|pf| {
                    !pf.page_table.is_null() && !pf.pages.is_null() && pf.first_seq <= self.num_decode_seqs
                })
                && (self.num_snap == 0
                    || (!self.snap.is_null() && !self.ckpt_snap_base.is_null() && self.ckpt_bytes > 0)),
            Error::invalid_arg(
                op,
                "commit: slots, counters, an image scratch for prefill sequences, checkpoint saves with their base \
                 and stride"
            )
        );
        Ok(())
    }

    /// Nothing to commit.
    fn is_empty(&self) -> bool {
        self.num_seqs == 0 || self.enc_ctas == 0
    }
}

// ---- Kernel parameters ----------------------------------------------------------------------------------------------
// Mirrors of attn_rk.cu, checked by csrc/cubins/abi_attn_rk.cu.

/// Threads of prep_rk_kernel: 8 epilogue, 8 producer and 1 MMA warps (device: `kThreads<false>`).
pub(crate) const PREP_RK_THREADS: u32 = 544;
/// Threads of prep_rk_fused_kernel: prep_rk_kernel's plus 7 image-assembly warps (device: `kPrepThreads<true>`).
pub(crate) const PREP_RK_FUSED_THREADS: u32 = PREP_RK_THREADS + 7 * 32;
/// Threads of out_rk_kernel: 16 epilogue, 4 producer and 1 MMA warps (device: `kThreads<true>`).
pub(crate) const OUT_RK_THREADS: u32 = 672;
/// Threads of rk_commit_kernel: a thread per MX block of an encode task, 128 blocks (device: `kCommitThreads`).
pub(crate) const RK_COMMIT_THREADS: u32 = 128;
/// Rotation CTA shared memory (attn_rk.cu RotSmem): staged outputs 2 x [64][144] and 1024 B of alignment slack, plus
/// prep: 6 stages of 32 B rows [32][256] bf16, row metadata [2][64] x 32 B, RoPE tables 8 x 2 x 32 x 8 B, cu_seqlens
/// [MAX_SEQS + 1] i32 (16 B rounded), raw-row staging 8 warps x 3 x 4 x 512 B, per-tile RoPE tables 32 tiles x 5 tokens
/// x 32 x 8 B, 22 mbarriers and the TMEM address; out: 4 stages of 32 B rows and gate rows [64][128] bf16, 16 mbarriers
/// and the TMEM address.
const ROT_SM_BASE: usize = 2 * 64 * 144 + 1024;
/// Dynamic shared memory of prep_rk_kernel: the rotation CTA (device: `kSmemPrep`).
pub(crate) const PREP_RK_SMEM_BYTES: u32 = (ROT_SM_BASE
    + 6 * 32 * 512
    + 2 * 64 * 32
    + 8 * 2 * 32 * 8
    + ((MAX_SEQS as usize + 1) * 4).div_ceil(16) * 16
    + 8 * 3 * 4 * 512
    + 32 * 5 * 32 * 8
    + 8 * (3 * 6 + 4)
    + 16) as u32;
/// Image-assembly group control of prep_rk_fused_kernel (mbarriers and task records of up to 4 slab buffers) and tables
/// (p0, kept rows and task prefix of [MAX_SEQS] sequences, the scan's 32 warp sums).
const ASM_CTL: usize = 4 * (16 + 48);
const ASM_TABS: usize = ((3 * MAX_SEQS as usize + 1 + 32) * 4).div_ceil(16) * 16;
/// Dynamic shared memory of prep_rk_fused_kernel: the rotation CTA (group A's 2 slabs, then RotSmem with 3 stages, 2
/// staging buffers per producer warp, 12 RoPE tiles, the norm weights 2 x 256 f32 and 13 mbarriers, then group A's
/// control and tables), or the assembly-only CTA (4 slabs, control, tables, 1024 B of alignment slack) (device:
/// `kSmemPrepF`).
pub(crate) const PREP_RK_FUSED_SMEM_BYTES: u32 = max_usize(
    2 * RK_SLAB_BYTES
        + ROT_SM_BASE
        + 3 * 32 * 512
        + 2 * 64 * 32
        + 8 * 2 * 32 * 8
        + ((MAX_SEQS as usize + 1) * 4).div_ceil(16) * 16
        + 8 * 2 * 4 * 512
        + 12 * 5 * 32 * 8
        + 2 * 256 * 4
        + 8 * (3 * 3 + 4)
        + 16
        + ASM_CTL
        + ASM_TABS,
    1024 + 4 * RK_SLAB_BYTES + ASM_CTL + ASM_TABS,
) as u32;
/// Dynamic shared memory of out_rk_kernel: the rotation CTA (device: `kSmemOut`).
pub(crate) const OUT_RK_SMEM_BYTES: u32 = (ROT_SM_BASE + 4 * 32 * 512 + 4 * 64 * 128 * 2 + 8 * (3 * 4 + 4) + 16) as u32;

const fn max_usize(a: usize, b: usize) -> usize {
    if a > b {
        a
    } else {
        b
    }
}

/// prep_rk_kernel's `PrepRkParams`.
#[repr(C)]
pub(crate) struct PrepRkParams {
    pub qkv: DevPtr,
    pub q_w: DevPtr,
    pub k_w: DevPtr,
    pub positions: DevPtr,
    pub cu: DevPtr,
    pub num_seqs: c_int,
    pub num_decode_seqs: c_int,
    pub slots: DevPtr,
    pub r: [[DevPtr; 3]; 2],
    pub rmu: [DevPtr; 2],
    pub d8: [DevPtr; 2],
    pub qpre: DevPtr,
    pub page_table: DevPtr,
    pub pt_stride: i64,
    pub cpages: DevPtr,
    pub window: DevPtr,
    pub sinks: DevPtr,
    pub win_pt: DevPtr,
    pub img: DevPtr,
    pub img_pt: DevPtr,
    pub img_stride: i64,
    pub img_keep: DevPtr,
    pub first_img: c_int,
    pub q_out: DevPtr,
    pub num_tokens: c_int,
    pub ntiles: [c_int; 2],
    pub gemm_x: [c_int; 2],
    pub counters: DevPtr,
}

/// out_rk_kernel's `OutRkParams`.
#[repr(C)]
pub(crate) struct OutRkParams {
    pub o: DevPtr,
    pub gate: DevPtr,
    pub ld_gate: i64,
    pub rvt: [DevPtr; 3],
    pub mu_v: DevPtr,
    pub xq: DevPtr,
    pub xsf: DevPtr,
    pub m: c_int,
    pub ntiles: c_int,
    pub pad_rows: u32,
    pub gemm_x: c_int,
}

/// rk_commit_kernel's `RkCommitParams`.
#[repr(C)]
pub(crate) struct CommitRkParams {
    pub d: [DevPtr; 2],
    pub d8: [DevPtr; 2],
    pub cpages: DevPtr,
    pub window: DevPtr,
    pub sinks: DevPtr,
    pub win_pt: DevPtr,
    pub page_table: DevPtr,
    pub pt_stride: i64,
    pub slots: DevPtr,
    pub cu: DevPtr,
    pub kv_lens: DevPtr,
    pub num_seqs: c_int,
    pub num_decode_seqs: c_int,
    pub img: DevPtr,
    pub img_pt: DevPtr,
    pub img_stride: i64,
    pub snap: DevPtr,
    pub num_snap: c_int,
    pub snap_base: DevPtr,
    pub snap_stride: i64,
    pub counters: DevPtr,
}

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// One kernel of [`prep_rk`].
#[derive(Debug)]
pub(crate) struct PrepRkTactic {
    /// Stable name (tests, Debug).
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    pub kernel: Kernel,
    pub threads: u32,
    /// Dynamic shared memory.
    pub smem_bytes: u32,
    /// prep_rk_fused_kernel: every rotation CTA also assembles prefill images (7 extra warps beside the rotation,
    /// then the rotation warps), plus assembly-only CTAs on the SMs the rotation leaves, at most as many as are
    /// resident with it (a CTA that starts late would run its static first task after the rest finished).
    pub assembles: bool,
    /// prep_rk_fused_kernel<true>: images kept from the previous chunk ([`RkScratch::keep`]).
    pub keep: bool,
}

/// The kernels of [`prep_rk`].
pub(crate) const PREP_RK_TACTICS: &[PrepRkTactic] = &[
    PrepRkTactic {
        name: "rotate",
        kernel: attn_rk::PREP_RK_KERNEL,
        threads: PREP_RK_THREADS,
        smem_bytes: PREP_RK_SMEM_BYTES,
        assembles: false,
        keep: false,
    },
    PrepRkTactic {
        name: "fused",
        kernel: attn_rk::PREP_RK_FUSED_KERNEL_FALSE,
        threads: PREP_RK_FUSED_THREADS,
        smem_bytes: PREP_RK_FUSED_SMEM_BYTES,
        assembles: true,
        keep: false,
    },
    PrepRkTactic {
        name: "fused_keep",
        kernel: attn_rk::PREP_RK_FUSED_KERNEL_TRUE,
        threads: PREP_RK_FUSED_THREADS,
        smem_bytes: PREP_RK_FUSED_SMEM_BYTES,
        assembles: true,
        keep: true,
    },
];

/// The kernel of a launch that assembles images (`assemble`) with or without kept images (`keep`); without assembly
/// the rotation kernel whatever `keep`.
fn select_prep_rk(assemble: bool, keep: bool) -> &'static PrepRkTactic {
    PREP_RK_TACTICS
        .iter()
        .find(|t| t.assembles == assemble && (!assemble || t.keep == keep))
        .expect("a prep_rk tactic")
}

/// One out_rk_kernel<SfLayout> instantiation.
#[derive(Debug)]
pub(crate) struct OutRkTactic {
    /// Stable name (tests, Debug).
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    pub kernel: Kernel,
    pub threads: u32,
    /// Dynamic shared memory.
    pub smem_bytes: u32,
    /// The MXFP8 scale layout o_proj reads (`gemm::mxfp8::layout_for`).
    pub layout: SfLayout,
    /// Rows the scale layout pads m to.
    pub pad_rows_to: i64,
}

/// The kernels of [`out_rk`].
pub(crate) const OUT_RK_TACTICS: &[OutRkTactic] = &[
    OutRkTactic {
        name: "linear",
        kernel: attn_rk::OUT_RK_KERNEL_Q36K_MXFP8_SFLAYOUT_0,
        threads: OUT_RK_THREADS,
        smem_bytes: OUT_RK_SMEM_BYTES,
        layout: SfLayout::Linear,
        pad_rows_to: 1,
    },
    OutRkTactic {
        name: "r8c4",
        kernel: attn_rk::OUT_RK_KERNEL_Q36K_MXFP8_SFLAYOUT_1,
        threads: OUT_RK_THREADS,
        smem_bytes: OUT_RK_SMEM_BYTES,
        layout: SfLayout::R8c4,
        pad_rows_to: 8,
    },
    OutRkTactic {
        name: "r128c4",
        kernel: attn_rk::OUT_RK_KERNEL_Q36K_MXFP8_SFLAYOUT_2,
        threads: OUT_RK_THREADS,
        smem_bytes: OUT_RK_SMEM_BYTES,
        layout: SfLayout::R128c4,
        pad_rows_to: 128,
    },
];

/// The instantiation for o_proj's scale layout `layout`.
fn select_out_rk(layout: SfLayout) -> &'static OutRkTactic {
    OUT_RK_TACTICS
        .iter()
        .find(|t| t.layout == layout)
        .expect("every SfLayout")
}

/// rk_commit_kernel CTAs per SM at most (static shared memory only; 4 resident per SM by __launch_bounds__(128, 4)).
/// Steps with prefill rows: 8 (two waves) rather than one resident wave of 4: 4 was faster on one 8k chunk (out_rk +
/// commit MX 68.2 -> 66.6 us) but slower on the 16-prompt prefill path (+0.53 us per rk_commit launch).
const COMMIT_CTAS_PER_SM: i64 = 8;
/// Decode-only steps: one wave (4 CTAs per SM, all resident on an otherwise idle GPU; forked onto a side stream they
/// share the SMs with o_proj and the MoE): at 1024 decoders with 16 tasks each, -30 us per launch vs 8 per SM on the
/// main stream, -43 together with the fork.
const COMMIT_CTAS_PER_SM_DECODE: i64 = 4;

/// Pushes the maximum dynamic shared memory of every [`PREP_RK_TACTICS`] and [`OUT_RK_TACTICS`] kernel.
pub(super) fn func_attrs(out: &mut Vec<FuncAttr>) {
    for t in PREP_RK_TACTICS {
        out.push(FuncAttr::max_dynamic_smem(t.kernel, t.smem_bytes));
    }
    for t in OUT_RK_TACTICS {
        out.push(FuncAttr::max_dynamic_smem(t.kernel, t.smem_bytes));
    }
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Head rows per rotation tile (the pair MMA's N; each CTA of a pair stages 32 of them).
const TILE_ROWS: i64 = 64;
/// CTAs per rotation pair (a cluster: CTA rank nb owns output dims [128 nb, +128) of one kv head and side).
const PAIR: i64 = 2;

/// Pre-attention op of a target layer (replaces [`prep`](fn@super::prep)): per row the QK-norm / RoPE of `prep`, then
/// z = R (x - mu) on tensor cores; window codes c = e4m3(z d8) of K and V for rows t < cu_seqlens_q[num_seqs];
/// q_fp8 = q'' = e4m3(e4m3(R_k q) qpre) for rows t < num_tokens. `counters` [`RK_COUNTERS`](super::RK_COUNTERS):
/// K_SAT, V_SAT, Q_SAT, QPRE_SAT. Rows of sequences b < num_decode_seqs go into their window pages (and the sinks of
/// slots[b] for positions < 16); rows of imaged sequences (`pf`, b >= pf.first_seq) into their image, whose keys
/// [0, p0) the same launch assembles: sinks, MX units [16, ws(p0)) decoded from the compressed pages page_table[b]
/// (e4m3 of the c value, exact), window rows [ws(p0), p0) (p0 = positions[cu_seqlens_q[b]]). Every prefill sequence
/// (b >= num_decode_seqs) needs an image. Launches with images to assemble run the fused kernel (`PREP_RK_TACTICS`).
///
/// PDL rider: before griddepcontrol.wait only the recipe, the norm weights and step metadata (positions, cu_seqlens,
/// page tables, slots) are read; the image-assembly groups wait first (the previous layer's attention reads the images).
///
/// # Shapes
/// - `q_fp8`: `[num_tokens, NUM_Q_HEADS, HEAD_DIM]` e4m3, 16-byte aligned
/// - `kv`: [`RkKv`]: `pages`, `window`, `sinks` 16-byte aligned; `kv.num_win_pages` and `kv.num_slots` >= 1
/// - `pf`: [`RkScratch`] (`pages` 32-byte aligned: whole-sector image stores; `page_table_stride` >= 1; `first_seq` in
///   `0..=num_decode_seqs`), required when `num_decode_seqs` < `num_seqs`
/// - `counters`: `[RK_COUNTERS]` u64
/// - `qkv`: `[num_tokens, QKV_DIM]` bf16; `q_norm_w`, `k_norm_w`: `[HEAD_DIM]` bf16; all 16-byte aligned
/// - `rk`: [`RkLayer`] (every pointer non-null; `rk`, `rv`, `rvt` 16-byte aligned)
/// - `positions`: `[num_tokens]` i32; `page_table`: `[num_seqs, page_table_stride]` i32, `page_table_stride` >= 1
///   (required when `num_seqs` >= 1); `cu_seqlens_q`: `[num_seqs + 1]` i32; `slots`: `[num_seqs]` i32
/// - `num_seqs` in `0..=`[`MAX_SEQS`]; `num_decode_seqs` in `0..=num_seqs`; `num_tokens` in
///   `0..=`[`PREP_RK_MAX_TOKENS`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
/// Launches that assemble MX images (prep_rk_fused_kernel) share two task counters per context: at most one of them
/// runs at a time per context, so all of them go to one stream (the engine: its lane's main stream; RubiKV storage
/// formats refuse the prefill overlap lane and `--mixed-attn-fork`, q36-model `Executor::new`).
pub unsafe fn prep_rk(args: &PrepRkArgs, stream: Stream) -> Result<()> {
    const OP: &str = "attn::prep_rk";
    let a = args;
    ensure!(
        (0..=MAX_SEQS).contains(&a.num_seqs)
            && (0..=a.num_seqs).contains(&a.num_decode_seqs)
            && (0..=PREP_RK_MAX_TOKENS).contains(&a.num_tokens),
        Error::invalid_arg(
            OP,
            format!("num_decode_seqs <= num_seqs <= {MAX_SEQS}, num_tokens in 0..={PREP_RK_MAX_TOKENS}")
        )
    );
    if a.num_tokens == 0 {
        return Ok(());
    }
    ensure!(
        !a.qkv.is_null()
            && !a.q_norm_w.is_null()
            && !a.k_norm_w.is_null()
            && !a.positions.is_null()
            && !a.cu_seqlens_q.is_null()
            && !a.q_fp8.is_null()
            && !a.counters.is_null()
            && !a.slots.is_null()
            && a.qkv.is_aligned(16)
            && a.q_norm_w.is_aligned(16)
            && a.k_norm_w.is_aligned(16)
            && a.q_fp8.is_aligned(16)
            && (a.num_seqs == 0 || (a.page_table.is_some() && a.page_table_stride > 0)),
        Error::invalid_arg(
            OP,
            "qkv, q_norm_w, k_norm_w, q_fp8 (16-byte aligned), positions, cu_seqlens_q, counters, slots non-null, \
             page_table and page_table_stride > 0 for num_seqs > 0"
        )
    );
    a.rk.check(OP)?;
    a.kv.check(OP)?;
    ensure!(
        (a.num_seqs == a.num_decode_seqs || a.pf.is_some())
            && a.pf.is_none_or(|pf| {
                !pf.pages.is_null()
                    && !pf.page_table.is_null()
                    && pf.page_table_stride > 0
                    && (0..=a.num_decode_seqs).contains(&pf.first_seq)
                    && pf.pages.is_aligned(32)
            }),
        Error::invalid_arg(
            OP,
            "an image scratch (pf, 32-byte aligned: whole-sector image stores) for prefill sequences with first_seq \
             <= num_decode_seqs"
        )
    );
    let sms = sms(OP)?;
    let first_img = a.pf.map_or(a.num_seqs, |p| p.first_seq);
    let ntiles = [
        div_up(a.num_tokens * (GROUP + 1), TILE_ROWS),
        div_up(a.num_tokens, TILE_ROWS),
    ];
    let gemm_x = rot_pairs(ntiles, sms);
    let rows = NUM_KV_HEADS * PAIR;
    let pfs = a.pf.unwrap_or_default();
    let (rk, kv) = (&a.rk, &a.kv);
    let p = PrepRkParams {
        qkv: a.qkv,
        q_w: a.q_norm_w,
        k_w: a.k_norm_w,
        positions: a.positions,
        cu: a.cu_seqlens_q,
        num_seqs: a.num_seqs as c_int,
        num_decode_seqs: a.num_decode_seqs as c_int,
        slots: a.slots,
        r: [rk.rk, rk.rv],
        rmu: [rk.rmu_k, rk.rmu_v],
        d8: [rk.d8_k, rk.d8_v],
        qpre: rk.qpre,
        page_table: DevPtr::from(a.page_table),
        pt_stride: a.page_table_stride,
        cpages: kv.pages,
        window: kv.window,
        sinks: kv.sinks,
        win_pt: kv.win_page_table,
        img: pfs.pages,
        img_pt: pfs.page_table,
        img_stride: pfs.page_table_stride,
        img_keep: pfs.keep,
        first_img: first_img as c_int,
        q_out: a.q_fp8,
        num_tokens: a.num_tokens as c_int,
        ntiles: [ntiles[0] as c_int, ntiles[1] as c_int],
        gemm_x: [gemm_x[0] as c_int, gemm_x[1] as c_int],
        counters: a.counters,
    };
    // Image assembly: none when every image is kept and has no rows to decode here.
    let assemble = first_img < a.num_seqs && (pfs.fresh_rows || pfs.decode_rows > 0);
    let tactic = select_prep_rk(assemble, !pfs.keep.is_null());
    let rot_ctas = rows * (gemm_x[0] + gemm_x[1]);
    let grid = if tactic.assembles {
        let resident = PAIR * fused_clusters(OP, tactic)?;
        rot_ctas + (resident - rot_ctas).max(0) / PAIR * PAIR
    } else {
        rot_ctas
    };
    let cfg = LaunchConfig::pdl(dim1(grid as u32), dim1(tactic.threads), tactic.smem_bytes, stream);
    cuda(OP, launch!(tactic.kernel, &cfg; p))
}

/// Post-attention op of a target layer (replaces [`gemm::attn_gate_quant_mxfp8`](crate::gemm::attn_gate_quant_mxfp8)):
/// o (attention output in rotated window-code units) -> out = bf16(mu_v + R_v^T (o / d8_v)) per q head (tensor cores,
/// fp32 accumulation), x = bf16(out * sigmoid(gate)), gate = gate[t * ld_gate + h * 512 + 256 + d], quantized to MXFP8
/// for o_proj (xq, xsf as `attn_gate_quant_mxfp8` with head_dim 256, n = o_proj's output rows, k = OUT_DIM; the scale
/// layout selects the kernel, `OUT_RK_TACTICS`).
///
/// `commit` Some: [`commit_rk`] right after it on `stream` (PDL after the de-rotation, so after the attention); with
/// `m` = 0 only the commit runs.
///
/// # Shapes
/// - `xq`: `[m, OUT_DIM]` e4m3, 16-byte aligned; `xsf`: the MXFP8 scales of `xq` for o_proj (ue8m0, the layout of
///   `gemm::mxfp8::layout_for(m, n, OUT_DIM)`)
/// - `o`: `[m, OUT_DIM]` bf16, 16-byte aligned
/// - `gate`: `[m, ld_gate]` bf16 (the qkv rows), row stride `ld_gate` (a multiple of 8, `>= 2 * OUT_DIM`), 16-byte
///   aligned
/// - `rk`: [`RkLayer`] (every pointer non-null; `rk`, `rv`, `rvt` 16-byte aligned)
/// - `m` in `0..=`[`OUT_RK_MAX_ROWS`]; `n` >= 1
/// - `commit`: [`CommitRkArgs`] as [`commit_rk`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn out_rk(
    xq: DevPtr,
    xsf: DevPtr,
    o: DevPtr,
    gate: DevPtr,
    ld_gate: i64,
    rk: RkLayer,
    m: i64,
    n: i64,
    commit: Option<CommitRkArgs>,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "attn::out_rk";
    ensure!(
        (0..=OUT_RK_MAX_ROWS).contains(&m) && n >= 1,
        Error::invalid_arg(OP, format!("m in 0..={OUT_RK_MAX_ROWS}, n >= 1"))
    );
    if let Some(c) = &commit {
        c.check_dims(OP)?;
    }
    let commit = commit.filter(|c| !c.is_empty());
    if m == 0 {
        // No rows: only the commit work.
        return match &commit {
            Some(c) => {
                c.check_arrays(OP)?;
                launch_commit(OP, &rk, c, stream)
            }
            None => Ok(()),
        };
    }
    ensure!(
        !xq.is_null() && !xsf.is_null() && o.is_aligned(16) && gate.is_aligned(16) && xq.is_aligned(16),
        Error::invalid_arg(OP, "xq, xsf non-null, o, gate, xq 16-byte aligned")
    );
    ensure!(
        ld_ok(ld_gate, 2 * OUT_DIM, 8),
        Error::invalid_arg(OP, ld_ok_msg("ld_gate", "2 * OUT_DIM", 8))
    );
    rk.check(OP)?;
    if let Some(c) = &commit {
        c.check_arrays(OP)?;
    }
    let tactic = select_out_rk(crate::gemm::mxfp8::layout_for(OP, m, n, OUT_DIM)?);
    let ntiles = div_up(m * GROUP, TILE_ROWS);
    let rows = NUM_KV_HEADS * PAIR;
    let [gemm_x] = rot_pairs([ntiles], sms(OP)?);
    let pad_to = tactic.pad_rows_to;
    let p = OutRkParams {
        o,
        gate,
        ld_gate,
        rvt: rk.rvt,
        mu_v: rk.mu_v,
        xq,
        xsf,
        m: m as c_int,
        ntiles: ntiles as c_int,
        pad_rows: (div_up(m, pad_to) * pad_to - m) as u32,
        gemm_x: gemm_x as c_int,
    };
    let cfg = LaunchConfig::pdl(
        dim1((rows * gemm_x) as u32),
        dim1(tactic.threads),
        tactic.smem_bytes,
        stream,
    );
    cuda(OP, launch!(tactic.kernel, &cfg; p))?;
    match &commit {
        Some(c) => launch_commit(OP, &rk, c, stream),
        None => Ok(()),
    }
}

/// The commit of a target layer's step (rk_commit_kernel, PDL-launched; after [`out_rk`], whose de-rotation follows the
/// attention): encodes every unit whose last row this step wrote (window page rows for decode sequences, image rows
/// for imaged ones) into the compressed pages, a thread per MX block, and for imaged sequences (prefill chunks, b >=
/// num_decode_seqs) copies the image blocks [p0 / 128, ceil(L / 128)) that have a window page into it, positions < 16
/// into the sinks and into the checkpoint records of `snap`. Reads only the step's storage, image and metadata (not
/// out_rk's outputs), so it may run on another stream forked after the attention, joined before the next layer's
/// prep_rk reuses the image scratch (prefill steps, and decode-only steps).
///
/// # Shapes
/// - `rk`: [`RkLayer`] (every pointer non-null; `rk`, `rv`, `rvt` 16-byte aligned)
/// - `args`: [`CommitRkArgs`]: `kv` an [`RkKv`] as [`prep_rk`]'s; `pf` an [`RkScratch`] (`first_seq` <=
///   `num_decode_seqs`), required when `num_decode_seqs` < `num_seqs`; checkpoint sinks `[*, ckpt_bytes]` u8 from
///   `ckpt_snap_base`, `ckpt_bytes` >= 1 (required when `num_snap` >= 1); `counters`: `[RK_COUNTERS]` u64; `seqs`:
///   [`PagedSeqs`]; `slots`: `[num_seqs]` i32; `snap`: `[num_snap, 3]` i32
/// - `num_seqs` in `0..=`[`MAX_SEQS`]; `num_decode_seqs` in `0..=num_seqs`; `enc_ctas` >= 0
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn commit_rk(rk: RkLayer, args: &CommitRkArgs, stream: Stream) -> Result<()> {
    const OP: &str = "attn::commit_rk";
    args.check_dims(OP)?;
    if args.is_empty() {
        return Ok(());
    }
    args.check_arrays(OP)?;
    launch_commit(OP, &rk, args, stream)
}

/// Rotation pairs per kv head of each of `tiles.len()` sides: one CTA per SM at most in total (each holds 512 TMEM
/// columns), shared among the sides in proportion to their tiles; every side gets at least one pair per kv head and
/// at most its tiles (more tiles loop in the pair, reusing its rotation rows).
fn rot_pairs<const N: usize>(tiles: [i64; N], sms: i64) -> [i64; N] {
    let budget = (sms / (NUM_KV_HEADS * PAIR)).max(N as i64);
    let total: i64 = tiles.iter().sum();
    let mut out = [1i64; N];
    for (o, &t) in out.iter_mut().zip(&tiles) {
        *o = ((budget * t) / total.max(1)).clamp(1, t.max(1));
    }
    out
}

/// The device's SM count; a failed query is `op`'s [`Error::Cuda`].
fn sms(op: &'static str) -> Result<i64> {
    Ok(i64::from(sm_count().map_err(|r| Error::cuda(op, r))?))
}

/// Clusters of the fused prep_rk `tactic` resident at once on the current device (cuOccupancyMaxActiveClusters at its
/// block and shared memory sizes), read once per device and tactic ([`prime`] reads them in
/// [`crate::preload_kernels`] with the KV-format kernels, before any graph capture).
fn fused_clusters(op: &'static str, tactic: &PrepRkTactic) -> Result<i64> {
    static CLUSTERS: PerDevice<[AtomicI32; 2]> = PerDevice::new();
    let slot = CLUSTERS.get_or_init(current_device().unwrap_or(0), Default::default);
    let n = &slot[tactic.keep as usize];
    if n.load(Ordering::Relaxed) == 0 {
        let f = function(tactic.kernel).map_err(|r| Error::cuda(op, r))?;
        // Not a launch: the configuration of the occupancy query.
        let cfg = LaunchConfig::plain(dim1(PAIR as u32), dim1(tactic.threads), tactic.smem_bytes, Stream::NULL);
        let mut clusters: c_int = 0;
        cuda(op, unsafe {
            cuOccupancyMaxActiveClusters(&mut clusters, f, &cfg.as_cu())
        })?;
        n.store(clusters, Ordering::Relaxed);
    }
    Ok(i64::from(n.load(Ordering::Relaxed)))
}

/// Reads [`fused_clusters`] of both fused tactics on the current device.
pub(crate) fn prime() -> Result<()> {
    const OP: &str = "preload_kernels";
    for t in PREP_RK_TACTICS.iter().filter(|t| t.assembles) {
        fused_clusters(OP, t)?;
    }
    Ok(())
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// rk_commit_kernel over the checked, non-empty commit `c`.
///
/// # Safety
/// As [`commit_rk`]: every device array is valid for its shapes in the current context, and `stream` is a valid
/// stream of that context.
unsafe fn launch_commit(op: &'static str, rk: &RkLayer, c: &CommitRkArgs, stream: Stream) -> Result<()> {
    let (img, img_pt, img_stride) = c.pf.map_or((DevPtr::NULL, DevPtr::NULL, 0), |pf| {
        (pf.pages, pf.page_table, pf.page_table_stride)
    });
    let p = CommitRkParams {
        d: [rk.d_k, rk.d_v],
        d8: [rk.d8_k, rk.d8_v],
        cpages: c.kv.pages,
        window: c.kv.window,
        sinks: c.kv.sinks,
        win_pt: c.kv.win_page_table,
        page_table: c.seqs.page_table,
        pt_stride: c.seqs.page_table_stride,
        slots: c.slots,
        cu: c.seqs.cu_seqlens_q,
        kv_lens: c.seqs.kv_lens,
        num_seqs: c.num_seqs as c_int,
        num_decode_seqs: c.num_decode_seqs as c_int,
        img,
        img_pt,
        img_stride,
        snap: c.snap,
        num_snap: c.num_snap as c_int,
        snap_base: c.ckpt_snap_base,
        snap_stride: c.ckpt_bytes as i64,
        counters: c.counters,
    };
    let ctas_per_sm = if c.num_seqs == c.num_decode_seqs {
        COMMIT_CTAS_PER_SM_DECODE
    } else {
        COMMIT_CTAS_PER_SM
    };
    let ctas = c.enc_ctas.min(ctas_per_sm * sms(op)?) as u32;
    let cfg = LaunchConfig::pdl(dim1(ctas), dim1(RK_COMMIT_THREADS), 0, stream);
    cuda(op, launch!(attn_rk::RK_COMMIT_KERNEL, &cfg; p))
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const LAYOUTS: [SfLayout; 3] = [SfLayout::Linear, SfLayout::R8c4, SfLayout::R128c4];

    #[test]
    fn rot_part_offset_is_the_piece_image() {
        let n = 2 * 256 * 256;
        let mut seen = vec![false; n];
        for i in 0..n {
            let o = rot_part_offset(i);
            assert!(o < n && !seen[o], "element {i}");
            seen[o] = true;
        }
        // h 1, row 137 (half 1, r 9), col 29 (piece 1, second 16 B, element 5): byte
        // ((2 + 1) 16 + 1) 4096 + 256 + 128 + 16 + 10.
        assert_eq!(
            2 * rot_part_offset((256 + 137) * 256 + 29),
            49 * 4096 + 256 + 128 + 16 + 10
        );
    }

    #[test]
    fn prep_rk_tactics_names_unique() {
        for (i, t) in PREP_RK_TACTICS.iter().enumerate() {
            assert!(PREP_RK_TACTICS[..i].iter().all(|u| u.name != t.name), "{}", t.name);
        }
    }

    #[test]
    fn prep_rk_tactics_covers_domain() {
        for assemble in [false, true] {
            for keep in [false, true] {
                assert_eq!(select_prep_rk(assemble, keep).assembles, assemble);
            }
        }
    }

    #[test]
    fn prep_rk_tactics_boundaries() {
        assert_eq!(select_prep_rk(false, false).name, "rotate");
        assert_eq!(select_prep_rk(false, true).name, "rotate");
        assert_eq!(select_prep_rk(true, false).name, "fused");
        assert_eq!(select_prep_rk(true, true).name, "fused_keep");
    }

    #[test]
    fn prep_rk_tactics_reachable() {
        for t in PREP_RK_TACTICS {
            assert_eq!(select_prep_rk(t.assembles, t.keep).name, t.name);
        }
    }

    #[test]
    fn out_rk_tactics_names_unique() {
        for (i, t) in OUT_RK_TACTICS.iter().enumerate() {
            assert!(OUT_RK_TACTICS[..i].iter().all(|u| u.name != t.name), "{}", t.name);
        }
    }

    #[test]
    fn out_rk_tactics_covers_domain() {
        for layout in LAYOUTS {
            assert_eq!(select_out_rk(layout).layout, layout);
        }
    }

    #[test]
    fn out_rk_tactics_boundaries() {
        assert_eq!(select_out_rk(SfLayout::Linear).pad_rows_to, 1);
        assert_eq!(select_out_rk(SfLayout::R8c4).pad_rows_to, 8);
        assert_eq!(select_out_rk(SfLayout::R128c4).pad_rows_to, 128);
    }

    #[test]
    fn out_rk_tactics_reachable() {
        for t in OUT_RK_TACTICS {
            assert_eq!(select_out_rk(t.layout).name, t.name);
        }
    }
}
