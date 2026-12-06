// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! MXFP8 producers: activation quantization ([`quant_mxfp8`]), the fused producers (add, RMSNorm and quant; SiLU-mul
//! and quant; attention gate and quant), weight preparation, and (in [`combine`]) the moe area's MoE finalize,
//! shared-expert combine and RMSNorm (and quant).
//!
//! Kernels: cubin `gemm_quant` (`csrc/gemm/mxfp8_quant.cu`; q36k, numerics of FlashInfer mxfp8_quantize, weight
//! shuffles of CentML vLLM d48687fdee): `quant_kernel<L, M>` (weights), `act_quant_kernel<L, U, Src>`,
//! `add_rmsnorm_quant(_ring)_kernel<L>`, `moe_combine_norm(_ring)_kernel<L, Q>`.

pub(crate) mod combine;

pub(crate) use super::dense::layout_for;
pub(crate) use combine::{moe_combine_add_rmsnorm_quant, MoeCombineSrc};

use super::dense::{nk_msg, nk_ok};
use super::{push_max_smem, MXFP8_ACT_K_ALIGN, MXFP8_NORM_K_ALIGN, MXFP8_NORM_MAX_K, MXFP8_WEIGHT_ROW_ALIGN};
use crate::attn::HEAD_DIM;
use crate::common::{cuda, ensure, ld_ok, ld_ok_msg, sm_count, Error, Result};
use crate::cubins::k::gemm_quant;
use crate::cubins::{FuncAttr, Kernel};
use crate::launch::{dim1, launch, LaunchConfig};
use crate::{div_up, round_up, DevPtr, Stream, HIDDEN};

// ---- Public types ---------------------------------------------------------------------------------------------------

/// Scale-factor layouts understood by the trtllm-gen kernels (trtllm::gen::SfLayout).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SfLayout {
    Linear,
    R8c4,
    R128c4,
}

impl SfLayout {
    /// Index of the layout in the kernel tables (the kernels' template argument L).
    const fn index(self) -> usize {
        match self {
            SfLayout::Linear => 0,
            SfLayout::R8c4 => 1,
            SfLayout::R128c4 => 2,
        }
    }
}

/// Row permutation applied while preparing trtllm-gen "A" (weight) matrices.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RowMap {
    /// shuffle_matrix_a (epilogue tile 128): dense GEMM, MoE FC2.
    Shuffle,
    /// [gate; up] -> [up; gate] -> gated-act interleave -> shuffle: MoE FC1.
    W13GatedShuffle,
    /// Natural row order (dense GEMM: the CuTe DSL kernels' weight scales).
    Identity,
}

/// Bytes of a ue8m0 scale buffer for `rows` x (k / 32) scales in `layout` (rows / columns padded).
pub(crate) fn sf_bytes(layout: SfLayout, rows: i64, k: i64) -> i64 {
    let kb = k / 32;
    match layout {
        SfLayout::Linear => rows.wrapping_mul(kb),
        SfLayout::R8c4 => round_up(rows, 8).wrapping_mul(round_up(kb, 4)),
        SfLayout::R128c4 => round_up(rows, 128).wrapping_mul(round_up(kb, 4)),
    }
}

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// quant_kernel parameters (weights).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Params {
    pub x: DevPtr,
    pub ldx: i64,
    pub x_batch: i64,
    pub q: DevPtr,
    pub sf: DevPtr,
    pub sf_batch: i64,
    pub rows: i64,
    pub row_begin: i64,
    pub num_rows: i64,
    pub k: i64,
    pub batches: i64,
    pub pad_rows: i64,
}

/// act_quant_kernel parameters.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ActParams {
    pub q: DevPtr,
    pub sf: DevPtr,
    pub m: u32,
    pub k: u32,
    pub pad_rows: u32,
}

/// Source: a plain bf16 matrix (row stride ld).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SrcBf16 {
    pub x: DevPtr,
    pub ld: u32,
}

/// Source: SiLU(gate) * up of a [gate | up] row (row stride ld, k columns each).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SrcSiluMul {
    pub x: DevPtr,
    pub ld: u32,
    pub k: u32,
}

/// Source: attention output times sigmoid of the per-head gate columns.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SrcAttnGate {
    pub x: DevPtr,
    pub gate: DevPtr,
    pub ld: u32,
    pub ld_gate: u32,
    pub hd: u32,
}

/// add_rmsnorm_quant(_ring)_kernel parameters.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NormParams {
    pub q: DevPtr,
    pub sf: DevPtr,
    pub y: DevPtr,
    pub residual: DevPtr,
    pub x: DevPtr,
    pub w: DevPtr,
    pub eps: f32,
    pub m: u32,
    pub k: u32,
    pub pad_rows: u32,
}

/// quant_kernel threads (host only: its `__launch_bounds__`).
const QUANT_THREADS: u32 = 256;
/// act_quant_kernel threads (host only: its `__launch_bounds__`).
const ACT_QUANT_THREADS: u32 = 256;
/// add_rmsnorm_quant_ring_kernel threads: k = [`HIDDEN`] in groups of 8 columns (host only: its `__launch_bounds__`).
const ADD_RMSNORM_QUANT_RING_THREADS: u32 = 256;
/// add_rmsnorm_quant_ring_kernel CTAs per SM (device: `kNormRingCtas`).
pub(crate) const ADD_RMSNORM_QUANT_RING_CTAS: i64 = 4;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// An act_quant_kernel<L, U, Src> instantiation of one source: one CTA of `threads` threads per `threads * units`
/// groups of 8 columns.
#[derive(Debug)]
pub(crate) struct ActQuantTactic {
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    /// Per output format (the layout index).
    pub kernels: [Kernel; 3],
    pub threads: u32,
    /// Groups of 8 columns per thread (U).
    pub units: i64,
    /// Full waves of its CTAs (one per SM each) from which it is selected.
    pub min_waves: i64,
}

/// The launch plan of an [`ActQuantTactic`]: one CTA per `threads * units` groups of 8 columns, at least one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ActQuantPlan {
    pub ctas: u32,
}

/// The act_quant_kernel tactics of one source: U = 1, and U = 4 from `$u4_waves` full waves of U = 4 CTAs; kernels
/// per layout.
macro_rules! act_quant_tactics {
    ($op:literal, $u4_waves:literal, [$($u1:ident),*], [$($u4:ident),*]) => {
        &[
            ActQuantTactic {
                name: concat!($op, "_u1"),
                kernels: [$(gemm_quant::$u1),*],
                threads: ACT_QUANT_THREADS,
                units: 1,
                min_waves: 0,
            },
            ActQuantTactic {
                name: concat!($op, "_u4"),
                kernels: [$(gemm_quant::$u4),*],
                threads: ACT_QUANT_THREADS,
                units: 4,
                min_waves: $u4_waves,
            },
        ]
    };
}

/// [`quant_mxfp8`] (source [`SrcBf16`]). U = 4 from one wave: at k 4096 on VR200 U = 1 is slower from T 640 (T 2048:
/// 5.0 vs 3.7 us).
const QUANT_MXFP8_TACTICS: &[ActQuantTactic] = act_quant_tactics!(
    "quant_mxfp8",
    1,
    [
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_0_1_Q36K_MXFP8_SRCBF16,
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_1_1_Q36K_MXFP8_SRCBF16,
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_2_1_Q36K_MXFP8_SRCBF16
    ],
    [
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_0_4_Q36K_MXFP8_SRCBF16,
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_1_4_Q36K_MXFP8_SRCBF16,
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_2_4_Q36K_MXFP8_SRCBF16
    ]
);

/// [`silu_mul_quant_mxfp8`] (source [`SrcSiluMul`]). U = 4 from one wave. Alone U = 1 is faster at k 512 up to T 8400
/// (T 4400 3.4 vs 5.1 us), but on the side stream next to the routed experts its 4x CTAs cost the step more (VR200 31
/// decoders + 4200-token prefills: +0.4%).
const SILU_MUL_QUANT_MXFP8_TACTICS: &[ActQuantTactic] = act_quant_tactics!(
    "silu_mul_quant_mxfp8",
    1,
    [
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_0_1_Q36K_MXFP8_SRCSILUMUL,
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_1_1_Q36K_MXFP8_SRCSILUMUL,
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_2_1_Q36K_MXFP8_SRCSILUMUL
    ],
    [
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_0_4_Q36K_MXFP8_SRCSILUMUL,
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_1_4_Q36K_MXFP8_SRCSILUMUL,
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_2_4_Q36K_MXFP8_SRCSILUMUL
    ]
);

/// [`attn_gate_quant_mxfp8`] (source [`SrcAttnGate`]). U = 4 from 8 waves (k 4096: T >= 3392); below, U = 1 is faster
/// (T 512 3.3 vs 5.1 us, T 2048 8.7 vs 10.1, T 3000 12.2 vs 13.3; T 4400 and 6000 even).
const ATTN_GATE_QUANT_MXFP8_TACTICS: &[ActQuantTactic] = act_quant_tactics!(
    "attn_gate_quant_mxfp8",
    8,
    [
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_0_1_Q36K_MXFP8_SRCATTNGATE,
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_1_1_Q36K_MXFP8_SRCATTNGATE,
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_2_1_Q36K_MXFP8_SRCATTNGATE
    ],
    [
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_0_4_Q36K_MXFP8_SRCATTNGATE,
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_1_4_Q36K_MXFP8_SRCATTNGATE,
        Q36K_MXFP8_ACT_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_2_4_Q36K_MXFP8_SRCATTNGATE
    ]
);

/// An act_quant_kernel source (`Src`) and its tactic table.
trait ActSrc: Copy {
    const TACTICS: &'static [ActQuantTactic];
}

impl ActSrc for SrcBf16 {
    const TACTICS: &'static [ActQuantTactic] = QUANT_MXFP8_TACTICS;
}

impl ActSrc for SrcSiluMul {
    const TACTICS: &'static [ActQuantTactic] = SILU_MUL_QUANT_MXFP8_TACTICS;
}

impl ActSrc for SrcAttnGate {
    const TACTICS: &'static [ActQuantTactic] = ATTN_GATE_QUANT_MXFP8_TACTICS;
}

/// The tactic row of the row-wise producer kernels: one CTA of k / 8 threads per row (`threads` None), or a ring kernel
/// (`threads` Some: a few CTAs per SM walking row ranges, k = [`HIDDEN`] only).
pub(crate) struct RingTactic<const N: usize> {
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    /// Per output format (the layout index; the combine adds the unquantized format first).
    pub kernels: [Kernel; N],
    /// Threads per CTA; None: k / 8.
    pub threads: Option<u32>,
    /// Dynamic shared memory.
    pub smem_bytes: u32,
    /// Rows from which it is selected.
    pub min_m: i64,
}

/// The launch plan of a [`RingTactic`]: the CTAs walking the rows (one per row without a ring); the launch adds one
/// CTA zeroing the scale padding if there is any.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RingPlan {
    pub ctas: u32,
}

/// add_rmsnorm_quant: one CTA (k / 8 threads) per row, or the ring kernel ([`select_add_rmsnorm_quant`]); kernels per
/// layout.
pub(crate) const ADD_RMSNORM_QUANT_TACTICS: [RingTactic<3>; 2] = [
    RingTactic {
        name: "add_rmsnorm_quant_row",
        kernels: [
            gemm_quant::Q36K_MXFP8_ADD_RMSNORM_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_0,
            gemm_quant::Q36K_MXFP8_ADD_RMSNORM_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_1,
            gemm_quant::Q36K_MXFP8_ADD_RMSNORM_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_2,
        ],
        threads: None,
        smem_bytes: 0,
        min_m: 0,
    },
    RingTactic {
        name: "add_rmsnorm_quant_ring",
        kernels: [
            gemm_quant::Q36K_MXFP8_ADD_RMSNORM_QUANT_RING_KERNEL_Q36K_MXFP8_SFLAYOUT_0,
            gemm_quant::Q36K_MXFP8_ADD_RMSNORM_QUANT_RING_KERNEL_Q36K_MXFP8_SFLAYOUT_1,
            gemm_quant::Q36K_MXFP8_ADD_RMSNORM_QUANT_RING_KERNEL_Q36K_MXFP8_SFLAYOUT_2,
        ],
        threads: Some(ADD_RMSNORM_QUANT_RING_THREADS),
        smem_bytes: 0,
        min_m: 2048,
    },
];

/// Scale rows the layout pads to (None: Linear, no padding).
const fn sf_row_align(layout: SfLayout) -> Option<i64> {
    match layout {
        SfLayout::Linear => None,
        SfLayout::R8c4 => Some(8),
        SfLayout::R128c4 => Some(128),
    }
}

/// The act_quant tactic of `tactics` for `m` rows of `k` columns on `sms` SMs: the last whose `min_waves` full waves of
/// its CTAs (`sms * threads * units` groups each) the m k / 8 groups of 8 columns reach, and its CTAs.
fn select_act_quant(
    tactics: &'static [ActQuantTactic],
    m: i64,
    k: i64,
    sms: i32,
) -> (&'static ActQuantTactic, ActQuantPlan) {
    let groups = m.wrapping_mul(k / 8);
    let per_cta = |t: &ActQuantTactic| i64::from(t.threads) * t.units;
    let i = tactics
        .iter()
        .rposition(|t| groups >= i64::from(sms) * per_cta(t) * t.min_waves)
        .unwrap_or(0);
    let tactic = &tactics[i];
    let ctas = div_up(groups, per_cta(tactic)).max(1);
    (tactic, ActQuantPlan { ctas: ctas as u32 })
}

/// add_rmsnorm_quant: the ring kernel with [`ADD_RMSNORM_QUANT_RING_CTAS`] CTAs per SM (at most one per row) for
/// k = [`HIDDEN`] from its `min_m` rows, else one CTA per row.
fn select_add_rmsnorm_quant(m: i64, k: i64, sms: i32) -> (&'static RingTactic<3>, RingPlan) {
    let [row, ring] = &ADD_RMSNORM_QUANT_TACTICS;
    if k == HIDDEN && m >= ring.min_m {
        let ctas = m.min(ADD_RMSNORM_QUANT_RING_CTAS * i64::from(sms));
        return (ring, RingPlan { ctas: ctas as u32 });
    }
    (row, RingPlan { ctas: m as u32 })
}

/// The output pair of every activation producer: non-null 16-byte aligned `xq`, non-null `xsf`.
fn quant_out_ok(xq: DevPtr, xsf: DevPtr) -> bool {
    !xq.is_null() && xq.is_aligned(16) && !xsf.is_null()
}

/// The message of a failed [`quant_out_ok`].
const QUANT_OUT_MSG: &str = "non-null 16-byte aligned xq; non-null xsf";

/// The max dynamic shared memory of the tactics that need more than the default (also the combine's).
pub(super) fn func_attrs(out: &mut Vec<FuncAttr>) {
    for t in ADD_RMSNORM_QUANT_TACTICS.iter().filter(|t| t.smem_bytes > 0) {
        for &kernel in &t.kernels {
            push_max_smem(out, kernel, t.smem_bytes);
        }
    }
    combine::func_attrs(out);
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Bytes of the activation scale buffer [`quant_mxfp8`] (and the fused producers) write for the GEMM (m, n, k), for the
/// shapes of [`quant_mxfp8`]: in the layout the GEMM reads. A `Result` (unlike the other size functions) because the
/// layout depends on the loaded tactics (`layout_for`).
pub fn mxfp8_act_sf_bytes(m: i64, n: i64, k: i64) -> Result<usize> {
    const OP: &str = "gemm::mxfp8_act_sf_bytes";
    Ok(sf_bytes(layout_for(OP, m, n, k)?, m, k) as usize)
}

/// Activation scale bytes enough for every m <= max_m and every n, for the shapes of [`quant_mxfp8`] (the layout
/// follows the tactic chosen for (m, n, k), so [`mxfp8_act_sf_bytes`] is not monotonic in m): size shared buffers by
/// this.
pub fn mxfp8_act_sf_max_bytes(max_m: i64, k: i64) -> usize {
    sf_bytes(SfLayout::R8c4, max_m, k).max(sf_bytes(SfLayout::R128c4, max_m, k)) as usize
}

/// Bytes of the e4m3 weight elements of an `[n, k]` weight (n k), for the shapes of [`prepare_mxfp8_weight`].
pub fn mxfp8_weight_bytes(n: i64, k: i64) -> usize {
    n.wrapping_mul(k) as usize
}

/// Bytes of an `[n, k]` weight's scales, for the shapes of [`prepare_mxfp8_weight`]: the shuffled R128c4 copy the
/// trtllm-gen kernels read, then a natural-row-order R128c4 copy for the CuTe DSL kernels.
pub fn mxfp8_weight_sf_bytes(n: i64, k: i64) -> usize {
    sf_bytes(SfLayout::R128c4, n, k).wrapping_mul(2) as usize
}

/// MXFP8 activation quantization `(xq, xsf) = mxfp8(x)` for the dense GEMM (m, n, k) that reads it.
///
/// # Shapes
/// - `xq`: `[m, k]` e4m3, contiguous, 16-byte aligned
/// - `xsf`: `[mxfp8_act_sf_bytes(m, n, k)]` ue8m0 (layout: area doc)
/// - `x`: `[m, k]` bf16, row stride `ld_x` (a multiple of 8, `>= k`), 16-byte aligned
/// - `m >= 0`; `n >= 1`; `k` a positive multiple of [`MXFP8_ACT_K_ALIGN`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn quant_mxfp8(
    xq: DevPtr,
    xsf: DevPtr,
    x: DevPtr,
    ld_x: i64,
    m: i64,
    n: i64,
    k: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "gemm::quant_mxfp8";
    ensure!(
        m >= 0 && n >= 1 && k > 0 && k % MXFP8_ACT_K_ALIGN == 0,
        Error::invalid_arg(OP, format!("m >= 0; n >= 1; k > 0, k % {MXFP8_ACT_K_ALIGN} == 0"))
    );
    if m == 0 {
        return Ok(());
    }
    ensure!(ld_ok(ld_x, k, 8), Error::invalid_arg(OP, ld_ok_msg("ld_x", "k", 8)));
    ensure!(
        quant_out_ok(xq, xsf) && x.is_aligned(16),
        Error::invalid_arg(OP, format!("{QUANT_OUT_MSG}; 16-byte aligned x"))
    );
    let layout = layout_for(OP, m, n, k)?;
    quantize(OP, xq, xsf, x, ld_x, m, k, layout, stream)
}

/// Fused producer: add + Gemma RMSNorm -> MXFP8, the same result as the unfused misc op followed by
/// [`quant_mxfp8`]`(m, n, k)` in one kernel. `s = x + residual` (fp32; residual None: `s = x`), `residual <- bf16(s)`,
/// `y = bf16((s * rsqrtf(sum(s^2) / k + eps)) * (1 + w))`; writes y (optional) and its MXFP8 quantization for the GEMM
/// of width n. Without a residual `s^2` is summed in [`crate::misc::rmsnorm`]'s order: y and its quantization are then
/// bitwise those of misc::rmsnorm + quant_mxfp8 (with a residual, y may differ from misc::add_rmsnorm's in the last
/// bit on rare rows: fp32 summation order).
///
/// # Shapes
/// - `xq`, `xsf`: as [`quant_mxfp8`]
/// - `y` (optional), `residual` (optional), `x`: `[m, k]` bf16, contiguous, 16-byte aligned
/// - `w`: `[k]` bf16
/// - `m >= 0`; `n >= 1`; `k` a positive multiple of [`MXFP8_NORM_K_ALIGN`], `<= `[`MXFP8_NORM_MAX_K`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn add_rmsnorm_quant_mxfp8(
    xq: DevPtr,
    xsf: DevPtr,
    y: Option<DevPtr>,
    residual: Option<DevPtr>,
    x: DevPtr,
    w: DevPtr,
    m: i64,
    n: i64,
    k: i64,
    eps: f32,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "gemm::add_rmsnorm_quant_mxfp8";
    ensure!(
        m >= 0 && n >= 1 && k > 0 && k % MXFP8_NORM_K_ALIGN == 0 && k <= MXFP8_NORM_MAX_K,
        Error::invalid_arg(
            OP,
            format!("m >= 0; n >= 1; k > 0, k % {MXFP8_NORM_K_ALIGN} == 0, k <= {MXFP8_NORM_MAX_K}")
        )
    );
    if m == 0 {
        return Ok(());
    }
    let aligned = |p: Option<DevPtr>| p.is_none_or(|p| p.is_aligned(16));
    ensure!(
        quant_out_ok(xq, xsf) && !x.is_null() && !w.is_null() && x.is_aligned(16) && aligned(y) && aligned(residual),
        Error::invalid_arg(
            OP,
            format!("{QUANT_OUT_MSG}; non-null x, w; 16-byte aligned x, y, residual")
        )
    );
    let layout = layout_for(OP, m, n, k)?;
    let sms = sm_count().map_err(|r| Error::cuda(OP, r))?;
    let (tactic, plan) = select_add_rmsnorm_quant(m, k, sms);
    let p = NormParams {
        q: xq,
        sf: xsf,
        y: DevPtr::from(y),
        residual: DevPtr::from(residual),
        x,
        w,
        eps,
        m: m as u32,
        k: k as u32,
        pad_rows: 0,
    };
    launch_add_rmsnorm_quant(OP, tactic, plan, p, layout, stream)
}

/// Fused producer: SiLU-mul -> MXFP8: `a = bf16(bf16(silu(gate)) * up)` (vLLM SiluAndMul rounding), quantized for the
/// GEMM of width n (as [`quant_mxfp8`]).
///
/// # Shapes
/// - `xq`, `xsf`: as [`quant_mxfp8`]
/// - `gate_up`: `[m, 2 k]` bf16 holding `[gate (k) | up (k)]` per row, row stride `ld_gate_up` (a multiple of 8,
///   `>= 2 k`), 16-byte aligned
/// - `m >= 0`; `n >= 1`; `k` a positive multiple of [`MXFP8_ACT_K_ALIGN`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn silu_mul_quant_mxfp8(
    xq: DevPtr,
    xsf: DevPtr,
    gate_up: DevPtr,
    ld_gate_up: i64,
    m: i64,
    n: i64,
    k: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "gemm::silu_mul_quant_mxfp8";
    ensure!(
        m >= 0 && n >= 1 && k > 0 && k % MXFP8_ACT_K_ALIGN == 0,
        Error::invalid_arg(OP, format!("m >= 0; n >= 1; k > 0, k % {MXFP8_ACT_K_ALIGN} == 0"))
    );
    if m == 0 {
        return Ok(());
    }
    ensure!(
        ld_ok(ld_gate_up, k.wrapping_mul(2), 8),
        Error::invalid_arg(OP, ld_ok_msg("ld_gate_up", "2 k", 8))
    );
    ensure!(
        quant_out_ok(xq, xsf) && gate_up.is_aligned(16),
        Error::invalid_arg(OP, format!("{QUANT_OUT_MSG}; 16-byte aligned gate_up"))
    );
    let layout = layout_for(OP, m, n, k)?;
    let src = SrcSiluMul {
        x: gate_up,
        ld: ld_gate_up as u32,
        k: k as u32,
    };
    launch_act_quant(OP, xq, xsf, m, k, layout, src, stream)
}

/// Fused producer: attention output gate -> MXFP8 (the attention gate followed by [`quant_mxfp8`]):
/// `a[t, c] = bf16(x[t, c] / (1 + exp(-g)))`, `g = gate[t, (c / HEAD_DIM) * 2 * HEAD_DIM + HEAD_DIM + c % HEAD_DIM]`.
///
/// # Shapes
/// - `xq`, `xsf`: as [`quant_mxfp8`]
/// - `x`: `[m, k]` bf16, contiguous, 16-byte aligned
/// - `gate`: `[m, 2 k]` bf16 (the qkv_proj output), row stride `ld_gate` (a multiple of 8, `>= 2 k`), 16-byte aligned
/// - `m >= 0`; `n >= 1`; `k` a positive multiple of [`MXFP8_ACT_K_ALIGN`] and of
///   [`HEAD_DIM`](crate::attn::HEAD_DIM)
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn attn_gate_quant_mxfp8(
    xq: DevPtr,
    xsf: DevPtr,
    x: DevPtr,
    gate: DevPtr,
    ld_gate: i64,
    m: i64,
    n: i64,
    k: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "gemm::attn_gate_quant_mxfp8";
    ensure!(
        m >= 0 && n >= 1 && k > 0 && k % MXFP8_ACT_K_ALIGN == 0 && k % HEAD_DIM == 0,
        Error::invalid_arg(
            OP,
            format!("m >= 0; n >= 1; k > 0, k % {MXFP8_ACT_K_ALIGN} == 0, k % {HEAD_DIM} == 0")
        )
    );
    if m == 0 {
        return Ok(());
    }
    ensure!(
        ld_ok(ld_gate, k.wrapping_mul(2), 8),
        Error::invalid_arg(OP, ld_ok_msg("ld_gate", "2 k", 8))
    );
    ensure!(
        quant_out_ok(xq, xsf) && x.is_aligned(16) && gate.is_aligned(16),
        Error::invalid_arg(OP, format!("{QUANT_OUT_MSG}; 16-byte aligned x, gate"))
    );
    let layout = layout_for(OP, m, n, k)?;
    let src = SrcAttnGate {
        x,
        gate,
        ld: k as u32,
        ld_gate: ld_gate as u32,
        hd: HEAD_DIM as u32,
    };
    launch_act_quant(OP, xq, xsf, m, k, layout, src, stream)
}

/// MXFP8 weight preparation (load time): `(wq, wsf) = mxfp8(w)` in kernel row order (layout: area doc).
///
/// # Shapes
/// - `wq`: `[n, k]` e4m3 ([`mxfp8_weight_bytes`]), 16-byte aligned
/// - `wsf`: `[mxfp8_weight_sf_bytes(n, k)]` ue8m0
/// - `w`: `[n, k]` bf16, contiguous, 16-byte aligned (the HF tensor)
/// - `n` a positive multiple of [`MXFP8_N_ALIGN`](super::MXFP8_N_ALIGN); `k` a positive multiple of
///   [`MXFP8_K_ALIGN`](super::MXFP8_K_ALIGN) (the dense GEMM's)
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn prepare_mxfp8_weight(wq: DevPtr, wsf: DevPtr, w: DevPtr, n: i64, k: i64, stream: Stream) -> Result<()> {
    prepare_rows_impl("gemm::prepare_mxfp8_weight", wq, wsf, w, n, k, 0, n, stream)
}

/// MXFP8 weight preparation (load time) of one row block of a fused weight (e.g. fused q|k|v or gate|up halves):
/// `w_rows` is the bf16 source of output rows `[row_begin, row_begin + num_rows)` of the n-row matrix whose `wq` / `wsf`
/// are sized for n.
///
/// # Shapes
/// - `wq`, `wsf`: as [`prepare_mxfp8_weight`]
/// - `w_rows`: `[num_rows, k]` bf16, contiguous, 16-byte aligned
/// - `n`, `k`: as [`prepare_mxfp8_weight`]; `row_begin >= 0`, `num_rows >= 0`, both multiples of
///   [`MXFP8_WEIGHT_ROW_ALIGN`], `row_begin + num_rows <= n`
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn prepare_mxfp8_weight_rows(
    wq: DevPtr,
    wsf: DevPtr,
    w_rows: DevPtr,
    n: i64,
    k: i64,
    row_begin: i64,
    num_rows: i64,
    stream: Stream,
) -> Result<()> {
    prepare_rows_impl(
        "gemm::prepare_mxfp8_weight_rows",
        wq,
        wsf,
        w_rows,
        n,
        k,
        row_begin,
        num_rows,
        stream,
    )
}

/// [`prepare_mxfp8_weight_rows`] as `op`: the shuffled scales (and elements), then the natural-order scale copy.
///
/// # Safety
/// As [`prepare_mxfp8_weight_rows`]: every device array is valid for its shapes in the current context, and `stream`
/// is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
unsafe fn prepare_rows_impl(
    op: &'static str,
    wq: DevPtr,
    wsf: DevPtr,
    w_rows: DevPtr,
    n: i64,
    k: i64,
    row_begin: i64,
    num_rows: i64,
    stream: Stream,
) -> Result<()> {
    const ALIGN: i64 = MXFP8_WEIGHT_ROW_ALIGN;
    ensure!(
        nk_ok(n, k)
            && row_begin >= 0
            && num_rows >= 0
            && row_begin % ALIGN == 0
            && num_rows % ALIGN == 0
            && row_begin.wrapping_add(num_rows) <= n,
        Error::invalid_arg(
            op,
            format!(
                "{}; row_begin >= 0, num_rows >= 0, both multiples of {ALIGN}, row_begin + num_rows <= n",
                nk_msg()
            )
        )
    );
    if num_rows == 0 {
        return Ok(());
    }
    ensure!(
        w_rows.is_aligned(16) && wq.is_aligned(16) && !wsf.is_null(),
        Error::invalid_arg(op, "16-byte aligned w_rows, wq; non-null wsf")
    );
    let wsf_natural = wsf.add(sf_bytes(SfLayout::R128c4, n, k) as usize);
    prepare_weight(
        op,
        wq,
        wsf,
        w_rows,
        1,
        n,
        k,
        row_begin,
        num_rows,
        RowMap::Shuffle,
        stream,
    )?;
    prepare_weight(
        op,
        DevPtr::NULL,
        wsf_natural,
        w_rows,
        1,
        n,
        k,
        row_begin,
        num_rows,
        RowMap::Identity,
        stream,
    )
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// `x` bf16 `[m, k]` (row stride `ld_x`) -> `xq` e4m3 `[m, k]` contiguous + scales in `layout` (the moe area's
/// activation quantization). Requires k % [`MXFP8_ACT_K_ALIGN`] == 0.
///
/// # Safety
/// As [`quant_mxfp8`]: every device array is valid for its shapes in the current context, and `stream` is a valid
/// stream of that context.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn quantize(
    op: &'static str,
    xq: DevPtr,
    xsf: DevPtr,
    x: DevPtr,
    ld_x: i64,
    m: i64,
    k: i64,
    layout: SfLayout,
    stream: Stream,
) -> Result<()> {
    let src = SrcBf16 { x, ld: ld_x as u32 };
    launch_act_quant(op, xq, xsf, m, k, layout, src, stream)
}

/// For `batches` matrices of `rows` x k bf16 (batch stride rows k elements): writes the e4m3 rows
/// `[row_begin, row_begin + num_rows)` of each batch (batch stride rows k bytes) and their scales (R128c4 per batch,
/// batch stride sf_bytes(R128c4, rows, k)). Output row r takes source row map(r) - row_begin of `w` (row_begin != 0
/// only with RowMap::Shuffle / Identity, whose maps stay inside 32-row blocks; RowMap::W13GatedShuffle needs the full
/// matrix). `wq` null: scales only. Grid min(ceil(max(elements / 8, pad scales) / 256), 8 SMs), at least 1.
///
/// # Safety
/// As [`prepare_mxfp8_weight`]: every device array is valid for its shapes in the current context, and `stream` is a
/// valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn prepare_weight(
    op: &'static str,
    wq: DevPtr,
    wsf: DevPtr,
    w: DevPtr,
    batches: i64,
    rows: i64,
    k: i64,
    row_begin: i64,
    num_rows: i64,
    map: RowMap,
    stream: Stream,
) -> Result<()> {
    let p = Params {
        x: w,
        ldx: k,
        x_batch: rows.wrapping_mul(k),
        q: wq,
        sf: wsf,
        sf_batch: sf_bytes(SfLayout::R128c4, rows, k),
        rows,
        row_begin,
        num_rows,
        k,
        batches,
        pad_rows: 0,
    };
    let kernel = match map {
        RowMap::Shuffle => gemm_quant::Q36K_MXFP8_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_2_Q36K_MXFP8_MAP_1,
        RowMap::Identity => gemm_quant::Q36K_MXFP8_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_2_Q36K_MXFP8_MAP_0,
        RowMap::W13GatedShuffle => gemm_quant::Q36K_MXFP8_QUANT_KERNEL_Q36K_MXFP8_SFLAYOUT_2_Q36K_MXFP8_MAP_2,
    };
    let total = p.batches.wrapping_mul(p.num_rows).wrapping_mul(p.k / 8);
    let need = (total.max(p.pad_rows.wrapping_mul(p.k) / 32).wrapping_add(255)) / 256;
    let sms = sm_count().map_err(|r| Error::cuda(op, r))?;
    let cap = i64::from(sms) * 8;
    let grid = need.min(cap).max(1) as u32;
    let cfg = LaunchConfig::pdl(dim1(grid), dim1(QUANT_THREADS), 0, stream);
    cuda(op, launch!(kernel, &cfg; p))
}

/// act_quant_kernel of source `S` (pad rows of the padded layouts get zero scales).
///
/// # Safety
/// As [`quant_mxfp8`]: every device array is valid for its shapes in the current context, and `stream` is a valid
/// stream of that context.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_act_quant<S: ActSrc>(
    op: &'static str,
    xq: DevPtr,
    xsf: DevPtr,
    m: i64,
    k: i64,
    layout: SfLayout,
    src: S,
    stream: Stream,
) -> Result<()> {
    let pad_rows = sf_row_align(layout).map_or(0, |a| round_up(m, a).wrapping_sub(m) as u32);
    let p = ActParams {
        q: xq,
        sf: xsf,
        m: m as u32,
        k: k as u32,
        pad_rows,
    };
    let sms = sm_count().map_err(|r| Error::cuda(op, r))?;
    let (tactic, plan) = select_act_quant(S::TACTICS, m, k, sms);
    let kernel = tactic.kernels[layout.index()];
    let cfg = LaunchConfig::pdl(dim1(plan.ctas), dim1(tactic.threads), 0, stream);
    cuda(op, launch!(kernel, &cfg; p, src))
}

/// add_rmsnorm_quant(_ring)_kernel `tactic` in `layout`, plus one CTA zeroing the scale padding if there is any.
///
/// # Safety
/// As [`add_rmsnorm_quant_mxfp8`]: every device array is valid for its shapes in the current context, and `stream` is
/// a valid stream of that context.
unsafe fn launch_add_rmsnorm_quant(
    op: &'static str,
    tactic: &RingTactic<3>,
    plan: RingPlan,
    mut p: NormParams,
    layout: SfLayout,
    stream: Stream,
) -> Result<()> {
    let pad_ctas = match sf_row_align(layout) {
        None => 0,
        Some(a) => {
            let m = i64::from(p.m);
            p.pad_rows = round_up(m, a).wrapping_sub(m) as u32;
            u32::from(p.pad_rows != 0)
        }
    };
    let kernel = tactic.kernels[layout.index()];
    let ctas = plan.ctas;
    let grid = dim1(ctas.wrapping_add(pad_ctas));
    let cfg = LaunchConfig::pdl(grid, dim1(tactic.threads.unwrap_or(p.k / 8)), tactic.smem_bytes, stream);
    if tactic.threads.is_some() {
        return cuda(op, launch!(kernel, &cfg; p, ctas));
    }
    cuda(op, launch!(kernel, &cfg; p))
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const ACT_QUANT_TABLES: [&[ActQuantTactic]; 3] = [
        QUANT_MXFP8_TACTICS,
        SILU_MUL_QUANT_MXFP8_TACTICS,
        ATTN_GATE_QUANT_MXFP8_TACTICS,
    ];

    #[test]
    fn act_quant_tactics_names_unique() {
        let names: std::collections::BTreeSet<_> =
            ACT_QUANT_TABLES.iter().flat_map(|t| t.iter().map(|u| u.name)).collect();
        assert_eq!(names.len(), ACT_QUANT_TABLES.iter().map(|t| t.len()).sum::<usize>());
    }

    #[test]
    fn act_quant_tactics_covers_domain() {
        for tactics in ACT_QUANT_TABLES {
            assert_eq!(tactics[0].min_waves, 0, "{}", tactics[0].name);
            for sms in [148, 152, 208, 212] {
                for k in [128, 512, HIDDEN, 4096, 8192] {
                    for m in [1, 7, 423, 424, 3391, 3392, 32768] {
                        let (t, plan) = select_act_quant(tactics, m, k, sms);
                        // Every group of 8 columns has a CTA; no CTA is empty.
                        let per_cta = i64::from(t.threads) * t.units;
                        let groups = m * (k / 8);
                        let ctas = i64::from(plan.ctas);
                        assert!(
                            ctas * per_cta >= groups && (ctas - 1) * per_cta < groups,
                            "m {m} k {k}: {}",
                            t.name
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn act_quant_tactics_boundaries() {
        // 212 SMs, k 4096 (512 groups of 8 per row): one wave of U = 4 CTAs is 212 * 1024 groups = 424 rows.
        let sel = |tactics, m| {
            let (t, plan): (&ActQuantTactic, _) = select_act_quant(tactics, m, 4096, 212);
            (t.name, plan.ctas)
        };
        assert_eq!(sel(QUANT_MXFP8_TACTICS, 423), ("quant_mxfp8_u1", 846));
        assert_eq!(sel(QUANT_MXFP8_TACTICS, 424), ("quant_mxfp8_u4", 212));
        assert_eq!(sel(SILU_MUL_QUANT_MXFP8_TACTICS, 423).0, "silu_mul_quant_mxfp8_u1");
        assert_eq!(sel(SILU_MUL_QUANT_MXFP8_TACTICS, 424).0, "silu_mul_quant_mxfp8_u4");
        assert_eq!(
            sel(ATTN_GATE_QUANT_MXFP8_TACTICS, 424 * 8 - 1).0,
            "attn_gate_quant_mxfp8_u1"
        );
        assert_eq!(
            sel(ATTN_GATE_QUANT_MXFP8_TACTICS, 424 * 8).0,
            "attn_gate_quant_mxfp8_u4"
        );
        let (t, plan) = select_act_quant(QUANT_MXFP8_TACTICS, 1, 128, 212);
        assert_eq!((t.name, plan.ctas), ("quant_mxfp8_u1", 1));
    }

    #[test]
    fn act_quant_tactics_reachable() {
        for tactics in ACT_QUANT_TABLES {
            for t in tactics {
                // The first m (k 4096 on 212 SMs) whose groups fill `min_waves` waves of the tactic's CTAs.
                let m = (212 * i64::from(t.threads) * t.units * t.min_waves / 512).max(1);
                assert_eq!(select_act_quant(tactics, m, 4096, 212).0.name, t.name);
            }
        }
    }

    #[test]
    fn add_rmsnorm_quant_tactics_names_unique() {
        let [row, ring] = &ADD_RMSNORM_QUANT_TACTICS;
        assert_ne!(row.name, ring.name);
    }

    #[test]
    fn add_rmsnorm_quant_tactics_covers_domain() {
        for m in [1, 2047, 2048, 32768] {
            for k in [256, HIDDEN, 4096, MXFP8_NORM_MAX_K] {
                let (t, plan) = select_add_rmsnorm_quant(m, k, 212);
                assert!(plan.ctas >= 1 && i64::from(plan.ctas) <= m, "m {m} k {k}: {}", t.name);
            }
        }
    }

    #[test]
    fn add_rmsnorm_quant_tactics_boundaries() {
        let [row, ring] = &ADD_RMSNORM_QUANT_TACTICS;
        let sel = |m: i64, k: i64, sms: i32| {
            let (t, plan) = select_add_rmsnorm_quant(m, k, sms);
            (t.name, plan.ctas)
        };
        assert_eq!(sel(ring.min_m - 1, HIDDEN, 212), (row.name, 2047));
        // 4 CTAs per SM, at most one per row.
        assert_eq!(sel(ring.min_m, HIDDEN, 212), (ring.name, 4 * 212));
        assert_eq!(sel(ring.min_m, HIDDEN, 1024), (ring.name, 2048));
        assert_eq!(sel(32768, HIDDEN, 212), (ring.name, 4 * 212));
        assert_eq!(sel(32768, 4096, 212), (row.name, 32768));
    }

    #[test]
    fn add_rmsnorm_quant_tactics_reachable() {
        for t in &ADD_RMSNORM_QUANT_TACTICS {
            assert_eq!(select_add_rmsnorm_quant(t.min_m.max(1), HIDDEN, 212).0.name, t.name);
        }
    }

    #[test]
    fn layout_tables() {
        assert_eq!(sf_bytes(SfLayout::R8c4, 9, 256), 16 * 8);
        assert_eq!(sf_bytes(SfLayout::R128c4, 1, 256), 128 * 8);
        assert_eq!(sf_row_align(SfLayout::Linear), None);
        for (l, i) in [(SfLayout::Linear, 0), (SfLayout::R8c4, 1), (SfLayout::R128c4, 2)] {
            assert_eq!(l.index(), i);
        }
    }
}
