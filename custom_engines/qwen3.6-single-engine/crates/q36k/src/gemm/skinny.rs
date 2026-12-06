// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Small-M BF16 GEMM `y = x w^T` for m <= [`BF16_SKINNY_MAX_M`] ([`bf16_skinny`]).
//!
//! Kernels: cubin `gemm_skinny` (`csrc/gemm/skinny_gemm.cu`; q36k): `skinny_bf16_kernel<NT>`, one instantiation per
//! token-tile count NT ([`BF16_SKINNY_TACTICS`]).

use super::{push_max_smem, BF16_SKINNY_K_ALIGN, BF16_SKINNY_MAX_M, BF16_SKINNY_N_ALIGN};
use crate::common::{cuda, ensure, ld_ok, ld_ok_msg, Error, Result};
use crate::cubins::k::gemm_skinny;
use crate::cubins::{FuncAttr, Kernel};
use crate::launch::{dim1, launch, LaunchAttr, LaunchConfig};
use crate::{round_up, DevPtr, Stream};

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// skinny_bf16_kernel parameters (by value).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Params {
    pub y: DevPtr,
    pub ldy: i64,
    pub x: DevPtr,
    pub ldx_bytes: i64,
    pub w: DevPtr,
    pub w_row_bytes: i64,
    pub m: i32,
    pub splits: i32,
    pub ks: i32,
    pub pitch: i32,
    pub off_x: u32,
    pub off_t: u32,
}

/// Warp groups splitting the CTA's K slice (device: `kKGroups`).
pub(crate) const SKINNY_BF16_K_GROUPS: i64 = 2;
/// skinny_bf16_kernel threads (device: `kThreads`).
pub(crate) const SKINNY_BF16_THREADS: u32 = 256;
/// Shared-memory header: two mbarriers, padded (device: `kHdr`).
pub(crate) const SKINNY_BF16_HDR_BYTES: usize = 128;
/// Max dynamic shared memory of every tactic (also their function attribute, [`func_attrs`]) (host only).
pub(crate) const SKINNY_BF16_MAX_SMEM_BYTES: u32 = 227 * 1024;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// Shared-memory row pitch = K slice bytes + this (host only: the host plans the layout).
const PAD_BYTES: usize = 32;
/// mbarrier transaction-count limit (bytes of one bulk copy).
const MAX_TX_BYTES: usize = (1 << 20) - 1;
/// K splits (cluster sizes), tried in this order.
const SPLITS: [i32; 4] = [1, 2, 4, 8];
/// The smallest split whose weight slice is at most this many bytes per CTA wins (else the largest valid one).
const SPLIT_TARGET_BYTES: usize = 32 * 1024;

/// One instantiation of skinny_bf16_kernel.
pub(crate) struct Bf16SkinnyTactic {
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    pub kernel: Kernel,
    pub threads: u32,
    /// Token tiles of 8 rows (NT).
    pub token_tiles: i64,
    /// Most rows it serves; the first tactic with m <= max_m is selected.
    pub max_m: i64,
}

macro_rules! tactic {
    ($nt:literal, $kernel:ident) => {
        Bf16SkinnyTactic {
            name: concat!("skinny_bf16_nt", $nt),
            kernel: gemm_skinny::$kernel,
            threads: SKINNY_BF16_THREADS,
            token_tiles: $nt,
            max_m: 8 * $nt,
        }
    };
}

pub(crate) const BF16_SKINNY_TACTICS: &[Bf16SkinnyTactic] = &[
    tactic!(1, SKINNY_BF16_KERNEL_1),
    tactic!(2, SKINNY_BF16_KERNEL_2),
    tactic!(3, SKINNY_BF16_KERNEL_3),
    tactic!(4, SKINNY_BF16_KERNEL_4),
    tactic!(6, SKINNY_BF16_KERNEL_6),
    tactic!(8, SKINNY_BF16_KERNEL_8),
];

/// Launch plan of one (tactic, K split): the split and the shared-memory layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bf16SkinnyPlan {
    splits: i32,
    /// K slice bytes per CTA.
    ks: i32,
    pitch: i32,
    off_x: u32,
    off_t: u32,
    smem_bytes: u32,
}

/// The plan of `tactic` with K split `splits`; None if it does not apply.
fn make_plan(tactic: &Bf16SkinnyTactic, splits: i32, m: i64, n: i64, k: i64) -> Option<Bf16SkinnyPlan> {
    let row_bytes = k.wrapping_mul(2);
    if !(1..=BF16_SKINNY_MAX_M).contains(&m)
        || n <= 0
        || n % BF16_SKINNY_N_ALIGN != 0
        || k <= 0
        || row_bytes % i64::from(splits) != 0
    {
        return None;
    }
    let ks = row_bytes / i64::from(splits);
    let max_tx = MAX_TX_BYTES as i64;
    if ks % 128 != 0 || BF16_SKINNY_N_ALIGN.wrapping_mul(ks) > max_tx || m.wrapping_mul(ks) > max_tx {
        return None;
    }
    let tok = 8 * tactic.token_tiles;
    let pitch = ks + PAD_BYTES as i64;
    let red = SKINNY_BF16_K_GROUPS * BF16_SKINNY_N_ALIGN * tok * 4;
    let off_x = round_up(
        SKINNY_BF16_HDR_BYTES as i64 + (BF16_SKINNY_N_ALIGN * pitch).max(red),
        128,
    );
    let off_t = round_up(off_x + tok * pitch, 128);
    let end = off_t + BF16_SKINNY_N_ALIGN * tok * 4;
    if end > i64::from(SKINNY_BF16_MAX_SMEM_BYTES) {
        return None;
    }
    Some(Bf16SkinnyPlan {
        splits,
        ks: ks as i32,
        pitch: pitch as i32,
        off_x: off_x as u32,
        off_t: off_t as u32,
        smem_bytes: end as u32,
    })
}

/// The tactic for m rows (the fewest token tiles that hold them) and its plan: the smallest K split whose weight
/// slice is at most [`SPLIT_TARGET_BYTES`] per CTA, else the largest valid one. None: no tactic serves (m, n, k).
fn select_bf16_skinny(m: i64, n: i64, k: i64) -> Option<(&'static Bf16SkinnyTactic, Bf16SkinnyPlan)> {
    let tactic = BF16_SKINNY_TACTICS.iter().find(|t| m <= t.max_m)?;
    let mut chosen = None;
    for splits in SPLITS {
        let Some(plan) = make_plan(tactic, splits, m, n, k) else {
            continue;
        };
        chosen = Some(plan);
        if BF16_SKINNY_N_ALIGN * i64::from(plan.ks) <= SPLIT_TARGET_BYTES as i64 {
            break;
        }
    }
    chosen.map(|plan| (tactic, plan))
}

/// The max dynamic shared memory of every tactic's kernel.
pub(super) fn func_attrs(out: &mut Vec<FuncAttr>) {
    for t in BF16_SKINNY_TACTICS {
        push_max_smem(out, t.kernel, SKINNY_BF16_MAX_SMEM_BYTES);
    }
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Small-M BF16 GEMM `y = bf16(x w^T)` (own kernel, no workspace): fp32 accumulation, one bf16 rounding
/// ([`bf16`](fn@super::bf16)'s result up to the summation order), deterministic. For the decode chain's tiny projections
/// (in_proj_ba): one kernel instead of a split-K GEMM + reduce, K split over a cluster of up to 8 CTAs per 64 output
/// columns, each CTA copying its weight slice to shared memory with one bulk copy.
///
/// `pdl`: launched with programmatic dependent launch (when [`crate::pdl_enabled`]), the weight slice copied to shared
/// memory before the wait; false for a side-stream branch that should start only once its predecessor completed (an
/// early launch takes SMs from a concurrent persistent kernel). Kept as a parameter because the engine passes both.
///
/// # Shapes
/// - `y`: `[m, n]` bf16, row stride `ld_y` (`>= n`)
/// - `x`: `[m, k]` bf16, row stride `ld_x` (a multiple of 8, `>= k`), 16-byte aligned
/// - `w`: `[n, k]` bf16, contiguous, 16-byte aligned
/// - `m` in `0..=`[`BF16_SKINNY_MAX_M`]; `n` a positive multiple of [`BF16_SKINNY_N_ALIGN`]; `k` a positive multiple
///   of [`BF16_SKINNY_K_ALIGN`]; [`Error::Unsupported`] where no K split fits a bulk copy and shared memory
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn bf16_skinny(
    y: DevPtr,
    ld_y: i64,
    x: DevPtr,
    ld_x: i64,
    w: DevPtr,
    m: i64,
    n: i64,
    k: i64,
    pdl: bool,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "gemm::bf16_skinny";
    ensure!(
        (0..=BF16_SKINNY_MAX_M).contains(&m)
            && n > 0
            && n % BF16_SKINNY_N_ALIGN == 0
            && k > 0
            && k % BF16_SKINNY_K_ALIGN == 0,
        Error::invalid_arg(
            OP,
            format!(
                "m in 0..={BF16_SKINNY_MAX_M}; n > 0, n % {BF16_SKINNY_N_ALIGN} == 0; k > 0, \
                 k % {BF16_SKINNY_K_ALIGN} == 0"
            )
        )
    );
    if m == 0 {
        return Ok(());
    }
    ensure!(
        ld_ok(ld_x, k, 8) && ld_ok(ld_y, n, 1),
        Error::invalid_arg(
            OP,
            format!("{}; {}", ld_ok_msg("ld_x", "k", 8), ld_ok_msg("ld_y", "n", 1))
        )
    );
    ensure!(
        !y.is_null() && !x.is_null() && !w.is_null() && x.is_aligned(16) && w.is_aligned(16),
        Error::invalid_arg(OP, "non-null y, x, w; 16-byte aligned x, w")
    );
    let (tactic, plan) = select_bf16_skinny(m, n, k)
        .ok_or_else(|| Error::unsupported(OP, "no K split fits (weight slice per bulk copy, shared memory)"))?;
    let p = Params {
        y,
        ldy: ld_y,
        x,
        ldx_bytes: ld_x.wrapping_mul(2),
        w,
        w_row_bytes: k.wrapping_mul(2),
        m: m as i32,
        splits: plan.splits,
        ks: plan.ks,
        pitch: plan.pitch,
        off_x: plan.off_x,
        off_t: plan.off_t,
    };
    launch_skinny(OP, tactic, &plan, p, n, pdl, stream)
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// Grid n / [`BF16_SKINNY_N_ALIGN`] x splits, cluster (splits, 1, 1) when splits > 1. The PDL attribute is always
/// present, with value `pdl && pdl_enabled()` (a `pdl` false launch starts once its predecessor completed). Max dynamic
/// shared memory is set at load ([`func_attrs`]).
///
/// # Safety
/// As [`bf16_skinny`]: every device array is valid for its shapes in the current context, and `stream` is a valid
/// stream of that context.
unsafe fn launch_skinny(
    op: &'static str,
    tactic: &Bf16SkinnyTactic,
    plan: &Bf16SkinnyPlan,
    p: Params,
    n: i64,
    pdl: bool,
    stream: Stream,
) -> Result<()> {
    let grid = dim1((n / BF16_SKINNY_N_ALIGN).wrapping_mul(i64::from(plan.splits)) as u32);
    let mut cfg = LaunchConfig::pdl_if(pdl, grid, dim1(tactic.threads), plan.smem_bytes, stream);
    if plan.splits > 1 {
        cfg.add(LaunchAttr::ClusterDim([plan.splits as u32, 1, 1]));
    }
    cuda(op, launch!(tactic.kernel, &cfg; p))
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_skinny_tactics_names_unique() {
        for (i, t) in BF16_SKINNY_TACTICS.iter().enumerate() {
            assert!(BF16_SKINNY_TACTICS[..i].iter().all(|u| u.name != t.name), "{}", t.name);
        }
    }

    #[test]
    fn bf16_skinny_tactics_covers_domain() {
        assert!(BF16_SKINNY_TACTICS.windows(2).all(|p| p[0].max_m < p[1].max_m));
        assert_eq!(BF16_SKINNY_TACTICS.last().unwrap().max_m, BF16_SKINNY_MAX_M);
        for m in 1..=BF16_SKINNY_MAX_M {
            let (t, _) = select_bf16_skinny(m, 64, 2048).expect("in_proj_ba shape");
            // The fewest 8-row tiles that hold m.
            assert!(8 * t.token_tiles >= m, "m {m}: {}", t.name);
            let smaller = BF16_SKINNY_TACTICS.iter().take_while(|u| u.max_m < t.max_m).last();
            assert!(smaller.is_none_or(|u| 8 * u.token_tiles < m), "m {m}: {}", t.name);
        }
        assert!(select_bf16_skinny(BF16_SKINNY_MAX_M + 1, 64, 2048).is_none());
        assert!(select_bf16_skinny(8, 48, 2048).is_none());
    }

    #[test]
    fn bf16_skinny_tactics_boundaries() {
        for p in BF16_SKINNY_TACTICS.windows(2) {
            assert_eq!(select_bf16_skinny(p[0].max_m, 64, 2048).unwrap().0.name, p[0].name);
            assert_eq!(select_bf16_skinny(p[0].max_m + 1, 64, 2048).unwrap().0.name, p[1].name);
        }
        // The K split: in_proj_ba (k 2048, 4 KiB rows): 64 rows x 4 KiB = 256 KiB per tile; split 8 is the first
        // <= 32 KiB.
        assert_eq!(select_bf16_skinny(4, 64, 2048).unwrap().1.splits, 8);
        // k 64 (128-byte rows): split 1.
        assert_eq!(select_bf16_skinny(4, 64, 64).unwrap().1.splits, 1);
        // mtp.fc (k 4096): no split reaches 32 KiB, the largest valid one (8) wins.
        assert_eq!(select_bf16_skinny(16, 2048, 4096).unwrap().1.splits, 8);
    }

    #[test]
    fn bf16_skinny_tactics_reachable() {
        for t in BF16_SKINNY_TACTICS {
            assert_eq!(select_bf16_skinny(t.max_m, 64, 2048).unwrap().0.name, t.name);
        }
    }
}
