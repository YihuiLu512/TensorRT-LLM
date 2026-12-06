// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The moe area's MoE finalize + shared-expert combine + add + RMSNorm (+ MXFP8 quant) ([`moe_combine_add_rmsnorm_quant`]).
//!
//! Kernels: cubin `gemm_quant` (`csrc/gemm/mxfp8_quant.cu`; q36k): `moe_combine_norm_kernel<L, Q>` (one CTA per row) and
//! `moe_combine_norm_ring_kernel<L, Q>` (a few CTAs per SM walking row ranges through a shared-memory ring).

use super::{sf_row_align, RingPlan, RingTactic, SfLayout};
use crate::common::{cuda, sm_count, Error, Result};
use crate::cubins::k::gemm_quant;
use crate::cubins::FuncAttr;
use crate::gemm::push_max_smem;
use crate::launch::{dim1, launch, LaunchConfig};
use crate::{div_up, round_up, DevPtr, Stream, HIDDEN};

// ---- Public types ---------------------------------------------------------------------------------------------------

/// Routed-expert finalize inputs + shared-expert combine inputs of [`moe_combine_add_rmsnorm_quant`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeCombineSrc {
    /// FC2 output rows [permuted, k] bf16 (row stride k).
    pub fc2: DevPtr,
    /// [m * (top_k + folded)] expanded -> permuted row (-1: skip).
    pub exp2perm: DevPtr,
    /// [m * (top_k + folded)] bf16 routing weights.
    pub expw: DevPtr,
    /// Routed experts per row.
    pub top_k: u32,
    /// Shared-expert output bf16 [m, k]; null: folded (the shared expert's output is the FC2 row of the row's last
    /// expanded entry; top_k + 1 entries per row, its routing weight is not used).
    pub shared: DevPtr,
    /// MoE input bf16 [m, k] (shared_expert_gate input).
    pub x: DevPtr,
    /// shared_expert_gate weight bf16 `[k]`.
    pub w_gate: DevPtr,
}

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// moe_combine_norm(_ring)_kernel parameters.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CombineParams {
    pub q: DevPtr,
    pub sf: DevPtr,
    pub y: DevPtr,
    pub residual: DevPtr,
    pub src: MoeCombineSrc,
    pub w: DevPtr,
    pub eps: f32,
    pub m: u32,
    pub k: u32,
    pub pad_rows: u32,
}

/// Routed entries per row of moe_combine_norm_ring_kernel (device: `kCbTopK`). This and the other `usize` constants
/// below are array lengths of [`CbSmem`].
pub(crate) const CB_TOP_K: usize = 8;
/// moe_combine_norm_ring_kernel ring stages (device: `kCbStages`).
pub(crate) const CB_STAGES: usize = 2;
/// moe_combine_norm_ring_kernel CTAs per SM (device: `kCbCtas`).
pub(crate) const CB_CTAS: i64 = 3;
/// moe_combine_norm_ring_kernel threads (device: `kCbThreads`).
pub(crate) const MOE_COMBINE_NORM_RING_THREADS: usize = 256;
/// moe_combine_norm_ring_kernel rows per CTA (device: `kCbMaxRows`).
pub(crate) const CB_MAX_ROWS: usize = 64;
/// moe_combine_norm_ring_kernel routing entries staged per row (device: `kCbMaxStride`).
pub(crate) const CB_MAX_STRIDE: usize = 9;
/// moe_combine_norm_ring_kernel rows per cross-warp gate reduction round (device: `kCbGateRows`).
pub(crate) const CB_GATE_ROWS: usize = 32;

/// Shared memory of moe_combine_norm_ring_kernel (only its size is used: the ring launch's dynamic shared memory).
#[repr(C, align(16))]
pub(crate) struct CbSmem {
    pub d: [[[[u32; 4]; MOE_COMBINE_NORM_RING_THREADS]; CB_TOP_K]; CB_STAGES],
    pub pi: [i32; CB_MAX_ROWS * CB_MAX_STRIDE],
    pub wt: [u16; CB_MAX_ROWS * CB_MAX_STRIDE],
    pub sg: [f32; CB_MAX_ROWS],
    pub gred: [[f32; MOE_COMBINE_NORM_RING_THREADS / 32]; CB_GATE_ROWS],
    pub red: [f32; 32],
}

/// sizeof(CbSmem): moe_combine_norm_ring_kernel's dynamic shared memory (and its max dynamic smem function attribute)
/// (host only).
const MOE_COMBINE_NORM_RING_SMEM_BYTES: u32 = std::mem::size_of::<CbSmem>() as u32;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// One CTA (k / 8 threads) per row, or the ring kernel ([`select_moe_combine`]); kernels per output format
/// 0 = (Linear, unquantized), 1 = Linear, 2 = R8c4, 3 = R128c4.
pub(crate) const MOE_COMBINE_TACTICS: [RingTactic<4>; 2] = [
    RingTactic {
        name: "moe_combine_norm_row",
        kernels: [
            gemm_quant::Q36K_MXFP8_MOE_COMBINE_NORM_KERNEL_Q36K_MXFP8_SFLAYOUT_0_FALSE,
            gemm_quant::Q36K_MXFP8_MOE_COMBINE_NORM_KERNEL_Q36K_MXFP8_SFLAYOUT_0_TRUE,
            gemm_quant::Q36K_MXFP8_MOE_COMBINE_NORM_KERNEL_Q36K_MXFP8_SFLAYOUT_1_TRUE,
            gemm_quant::Q36K_MXFP8_MOE_COMBINE_NORM_KERNEL_Q36K_MXFP8_SFLAYOUT_2_TRUE,
        ],
        threads: None,
        smem_bytes: 0,
        min_m: 0,
    },
    RingTactic {
        name: "moe_combine_norm_ring",
        kernels: [
            gemm_quant::Q36K_MXFP8_MOE_COMBINE_NORM_RING_KERNEL_Q36K_MXFP8_SFLAYOUT_0_FALSE,
            gemm_quant::Q36K_MXFP8_MOE_COMBINE_NORM_RING_KERNEL_Q36K_MXFP8_SFLAYOUT_0_TRUE,
            gemm_quant::Q36K_MXFP8_MOE_COMBINE_NORM_RING_KERNEL_Q36K_MXFP8_SFLAYOUT_1_TRUE,
            gemm_quant::Q36K_MXFP8_MOE_COMBINE_NORM_RING_KERNEL_Q36K_MXFP8_SFLAYOUT_2_TRUE,
        ],
        threads: Some(MOE_COMBINE_NORM_RING_THREADS as u32),
        smem_bytes: MOE_COMBINE_NORM_RING_SMEM_BYTES,
        min_m: 512,
    },
];

/// The ring kernel for k = [`HIDDEN`], top_k <= [`CB_TOP_K`] from its `min_m` rows, with at most [`CB_MAX_ROWS`] rows
/// per CTA and else [`CB_CTAS`] CTAs per SM (at most one per row); else one CTA per row.
fn select_moe_combine(m: i64, k: i64, top_k: i64, sms: i32) -> (&'static RingTactic<4>, RingPlan) {
    let [row, ring] = &MOE_COMBINE_TACTICS;
    if k == HIDDEN && top_k <= CB_TOP_K as i64 && m >= ring.min_m {
        let ctas = m.min(CB_CTAS * i64::from(sms)).max(div_up(m, CB_MAX_ROWS as i64));
        return (ring, RingPlan { ctas: ctas as u32 });
    }
    (row, RingPlan { ctas: m as u32 })
}

/// The max dynamic shared memory of the tactics that need more than the default.
pub(super) fn func_attrs(out: &mut Vec<FuncAttr>) {
    for t in MOE_COMBINE_TACTICS.iter().filter(|t| t.smem_bytes > 0) {
        for &kernel in &t.kernels {
            push_max_smem(out, kernel, t.smem_bytes);
        }
    }
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// `residual[m, k] += finalize(fc2) + sigmoid(x . w_gate) * shared`; `y = GemmaNorm(residual; w)` (optional output),
/// `(xq, xsf) = mxfp8(y)` in `layout` (skipped when `xq` is null). k % 256 == 0, k <=
/// [`MOE_COMBINE_MAX_HIDDEN`](crate::gemm::MOE_COMBINE_MAX_HIDDEN).
///
/// # Safety
/// As [`crate::moe::combine_add_rmsnorm_quant_mxfp8`]: every device array is valid for its shapes in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn moe_combine_add_rmsnorm_quant(
    op: &'static str,
    xq: DevPtr,
    xsf: DevPtr,
    y: DevPtr,
    residual: DevPtr,
    src: &MoeCombineSrc,
    w: DevPtr,
    eps: f32,
    m: i64,
    k: i64,
    layout: SfLayout,
    stream: Stream,
) -> Result<()> {
    let mut p = CombineParams {
        q: xq,
        sf: xsf,
        y,
        residual,
        src: *src,
        w,
        eps,
        m: m as u32,
        k: k as u32,
        pad_rows: 0,
    };
    // Output format: 0 = unquantized, else 1 + the layout index; one extra CTA zeroes the scale padding.
    let (fmt, pad_ctas) = if p.q.is_null() {
        (0, 0)
    } else {
        match sf_row_align(layout) {
            None => (1, 0),
            Some(a) => {
                let m = i64::from(p.m);
                p.pad_rows = round_up(m, a).wrapping_sub(m) as u32;
                (1 + layout.index(), u32::from(p.pad_rows != 0))
            }
        }
    };
    let sms = sm_count().map_err(|r| Error::cuda(op, r))?;
    let (tactic, plan) = select_moe_combine(m, k, i64::from(p.src.top_k), sms);
    let kernel = tactic.kernels[fmt];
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

    fn sel(m: i64, k: i64, top_k: i64) -> (&'static str, u32) {
        let (t, plan) = select_moe_combine(m, k, top_k, 212);
        (t.name, plan.ctas)
    }

    #[test]
    fn moe_combine_tactics_names_unique() {
        let [row, ring] = &MOE_COMBINE_TACTICS;
        assert_ne!(row.name, ring.name);
    }

    #[test]
    fn moe_combine_tactics_covers_domain() {
        for m in [1, 511, 512, 4096, 100_000] {
            for k in [256, HIDDEN, crate::gemm::MOE_COMBINE_MAX_HIDDEN] {
                for top_k in [1, 8, 9] {
                    let (name, ctas) = sel(m, k, top_k);
                    assert!(ctas >= 1 && i64::from(ctas) <= m, "m {m} k {k} top_k {top_k}: {name}");
                }
            }
        }
    }

    #[test]
    fn moe_combine_tactics_boundaries() {
        let [row, ring] = &MOE_COMBINE_TACTICS;
        let min = ring.min_m;
        assert_eq!(sel(min - 1, HIDDEN, 8), (row.name, 511));
        assert_eq!(sel(min, HIDDEN, 9), (row.name, 512));
        assert_eq!(sel(min, 4096, 8), (row.name, 512));
        assert_eq!(sel(min, HIDDEN, 8), (ring.name, 512));
        assert_eq!(sel(4096, HIDDEN, 8), (ring.name, 3 * 212));
        // At most CB_MAX_ROWS rows per CTA.
        assert_eq!(sel(100_000, HIDDEN, 8), (ring.name, 100_000u32.div_ceil(64)));
    }

    #[test]
    fn moe_combine_tactics_reachable() {
        for t in &MOE_COMBINE_TACTICS {
            assert_eq!(sel(t.min_m.max(1), HIDDEN, 8).0, t.name);
        }
    }
}
