// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Small-M ("skinny") MXFP8 dense GEMM tactics `y = xq wq^T` for m <= [`MXSKINNY_MAX_M`], offered by the dense MXFP8
//! GEMM ([`super::dense`]) after the trtllm-gen configs and the CuTe DSL tactics.
//!
//! Kernels: cubin `gemm_mxskinny` (`csrc/gemm/mxfp8_skinny.cu`; q36k): `skinny_mxfp8_kernel<NT, S>`.

use std::ffi::{CStr, CString};
use std::sync::LazyLock;

use super::push_max_smem;
use crate::common::{cuda, Error, Result};
use crate::cubins::k::gemm_mxskinny;
use crate::cubins::{FuncAttr, Kernel};
use crate::ffi::*;
use crate::launch::{dim1, launch, LaunchAttr, LaunchConfig};
use crate::{div_up, round_up, DevPtr, Stream};

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// skinny_mxfp8_kernel parameters (the second `__grid_constant__` argument, after the weight `CUtensorMap`).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Params {
    pub y: DevPtr,
    pub xq: DevPtr,
    pub xsf: DevPtr,
    pub wq: DevPtr,
    pub wsf: DevPtr,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub ks: i32,
    pub nring: i32,
    pub prefill: i32,
    pub off_sw: u32,
    pub off_xh: u32,
    pub off_sxm: u32,
    pub off_red: u32,
    pub off_bar: u32,
}

/// skinny_mxfp8_kernel warps (device: `kWarps`).
pub(crate) const SKINNY_MXFP8_WARPS: i64 = 8;
/// skinny_mxfp8_kernel threads (device: `kThreads`).
pub(crate) const SKINNY_MXFP8_THREADS: u32 = 256;
/// Weight rows per CTA (device: `kRows`).
pub(crate) const SKINNY_MXFP8_ROWS: i64 = 128;
/// K bytes (= e4m3 elements) per stage and row (device: `kStageK`).
pub(crate) const SKINNY_MXFP8_STAGE_K: i64 = 256;
/// Stage bytes of one warp's 16 rows (device: `kStageBytes`).
pub(crate) const SKINNY_MXFP8_STAGE_BYTES: usize = 4096;
/// Activation (token, 32-block) pairs staged per thread (device: `kPairs`).
pub(crate) const SKINNY_MXFP8_PAIRS: i64 = 4;
/// Max dynamic shared memory of the K-split kernels (S >= 2; also their function attribute, [`func_attrs`]) (host
/// only).
const SKINNY_MXFP8_SPLIT_MAX_SMEM_BYTES: u32 = 113 * 1024;
/// Max dynamic shared memory of the unsplit kernels (S = 1; [`func_attrs`]): the SM's opt-in maximum (host only).
const SKINNY_MXFP8_UNSPLIT_MAX_SMEM_BYTES: u32 = 227 * 1024;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// Most rows of a skinny tactic (host only: the largest instantiated token-tile count times 8).
pub(crate) const MXSKINNY_MAX_M: i64 = 32;

/// One skinny tactic: a K split with its kernels per token-tile count, and the ring stages requested before the PDL
/// wait. Operands: `wq` in shuffle_matrix_a row order, `wsf` the shuffled R128c4 weight scales, `xsf` R8c4 activation
/// scales.
pub(crate) struct MxskinnyTactic {
    /// Stable name (tuning caches).
    pub name: &'static str,
    /// skinny_mxfp8_kernel<NT, S> for NT = 1..=4 (None: not instantiated): m <= 8 * (the instantiated count).
    pub kernels: [Option<Kernel>; 4],
    pub threads: u32,
    /// Max dynamic shared memory (the function attribute; a plan's is at most this).
    pub smem_bytes: u32,
    /// K split S = cluster size.
    pub splits: i64,
    /// Ring stages per warp filled before the PDL wait (at most the ring).
    pub prefill: i64,
    /// Ring stages per warp.
    pub ring: i64,
}

/// skinny_mxfp8_kernel<NT, S> for NT = 1, 2, ... of each K split S.
const KERNELS_S2: [Option<Kernel>; 4] = [
    Some(gemm_mxskinny::Q36K_MXSKINNY_SKINNY_MXFP8_KERNEL_1_2),
    Some(gemm_mxskinny::Q36K_MXSKINNY_SKINNY_MXFP8_KERNEL_2_2),
    Some(gemm_mxskinny::Q36K_MXSKINNY_SKINNY_MXFP8_KERNEL_3_2),
    Some(gemm_mxskinny::Q36K_MXSKINNY_SKINNY_MXFP8_KERNEL_4_2),
];
const KERNELS_S4: [Option<Kernel>; 4] = [
    Some(gemm_mxskinny::Q36K_MXSKINNY_SKINNY_MXFP8_KERNEL_1_4),
    Some(gemm_mxskinny::Q36K_MXSKINNY_SKINNY_MXFP8_KERNEL_2_4),
    Some(gemm_mxskinny::Q36K_MXSKINNY_SKINNY_MXFP8_KERNEL_3_4),
    Some(gemm_mxskinny::Q36K_MXSKINNY_SKINNY_MXFP8_KERNEL_4_4),
];
const KERNELS_S8: [Option<Kernel>; 4] = [
    Some(gemm_mxskinny::Q36K_MXSKINNY_SKINNY_MXFP8_KERNEL_1_8),
    Some(gemm_mxskinny::Q36K_MXSKINNY_SKINNY_MXFP8_KERNEL_2_8),
    Some(gemm_mxskinny::Q36K_MXSKINNY_SKINNY_MXFP8_KERNEL_3_8),
    Some(gemm_mxskinny::Q36K_MXSKINNY_SKINNY_MXFP8_KERNEL_4_8),
];
const KERNELS_S1: [Option<Kernel>; 4] = [
    Some(gemm_mxskinny::Q36K_MXSKINNY_SKINNY_MXFP8_KERNEL_1_1),
    Some(gemm_mxskinny::Q36K_MXSKINNY_SKINNY_MXFP8_KERNEL_2_1),
    None,
    None,
];

macro_rules! tactic {
    ($name:literal, $splits:literal, $prefill:literal, $kernels:ident) => {
        MxskinnyTactic {
            name: $name,
            kernels: $kernels,
            threads: SKINNY_MXFP8_THREADS,
            smem_bytes: if $splits > 1 {
                SKINNY_MXFP8_SPLIT_MAX_SMEM_BYTES
            } else {
                SKINNY_MXFP8_UNSPLIT_MAX_SMEM_BYTES
            },
            splits: $splits,
            prefill: $prefill,
            ring: if $splits > 1 { 2 } else { 4 },
        }
    };
}

/// Every skinny tactic; the first [`count`] are offered (tactic id = index). Every tactic keeps to one CTA per SM
/// (n / 128 x S CTAs). sm_107a offers the K splits S = 2, 4, 8; sm_103a adds S = 1 (no cluster, a deeper ring in up to
/// 227 KiB, m <= 16): GB300's 152 SMs do not hold in_proj_qkvz's 96 x 2.
pub(crate) const MXSKINNY_TACTICS: &[MxskinnyTactic] = &[
    tactic!("skinny_mxfp8_s2_p1", 2, 1, KERNELS_S2),
    tactic!("skinny_mxfp8_s2_p2", 2, 2, KERNELS_S2),
    tactic!("skinny_mxfp8_s4_p1", 4, 1, KERNELS_S4),
    tactic!("skinny_mxfp8_s4_p2", 4, 2, KERNELS_S4),
    tactic!("skinny_mxfp8_s8_p1", 8, 1, KERNELS_S8),
    tactic!("skinny_mxfp8_s8_p2", 8, 2, KERNELS_S8),
    // sm_103a only (NUM_TACTICS): no K split; a 128-row tile's whole K streams through one CTA.
    tactic!("skinny_mxfp8_s1_p2", 1, 2, KERNELS_S1),
];

/// Tactics offered: the K-split six on sm_107a (its list and tuning-cache key as before the S = 1 tactic), all seven on
/// sm_103a.
const NUM_TACTICS: i32 = if crate::cubins::BUNDLE_SM == 103 {
    MXSKINNY_TACTICS.len() as i32
} else {
    6
};

/// The tactic names as C strings (the tactic-name hooks return `&CStr`).
static C_NAMES: LazyLock<Vec<CString>> =
    LazyLock::new(|| MXSKINNY_TACTICS.iter().map(|t| CString::new(t.name).unwrap()).collect());

/// Shared-memory plan of one tactic and shape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MxskinnyPlan {
    nring: i32,
    prefill: i32,
    off_sw: u32,
    off_xh: u32,
    off_sxm: u32,
    off_red: u32,
    off_bar: u32,
    smem_bytes: u32,
}

/// The plan of tactic `t` for (m, n, k) on `sms` SMs, or None if it does not apply.
fn make_plan(t: &MxskinnyTactic, m: i64, n: i64, k: i64, sms: i32) -> Option<MxskinnyPlan> {
    let s = t.splits;
    if !(1..=MXSKINNY_MAX_M).contains(&m)
        || n < SKINNY_MXFP8_ROWS
        || n % SKINNY_MXFP8_ROWS != 0
        || k < SKINNY_MXFP8_STAGE_K * s
        || k % (SKINNY_MXFP8_STAGE_K * s) != 0
    {
        return None;
    }
    if n / SKINNY_MXFP8_ROWS * s > i64::from(sms) {
        return None; // one CTA per SM
    }
    let ks = k / s;
    let num_stages = ks / SKINNY_MXFP8_STAGE_K;
    let nt = div_up(m, 8);
    let tok = nt * 8;
    let num_kernels = t.kernels.iter().flatten().count() as i64;
    if tok * (ks / 32) > SKINNY_MXFP8_PAIRS * i64::from(SKINNY_MXFP8_THREADS) || nt > num_kernels {
        return None;
    }
    let fixed_sw = ks / 128 * 512;
    let fixed_xh = ks * nt * 16;
    let fixed_sxm = tok * 4;
    let fixed_red = if s > 1 { SKINNY_MXFP8_WARPS * 32 * nt * 16 } else { 0 };
    let nr = t.ring.min(num_stages);
    let warps = SKINNY_MXFP8_WARPS;
    let ring_bytes = warps * nr * SKINNY_MXFP8_STAGE_BYTES as i64;
    let bar_bytes = (warps * nr + 1 + warps) * 8;
    let total = ring_bytes + fixed_sw + fixed_xh + fixed_sxm + fixed_red + bar_bytes + 64 + 1024;
    if total > i64::from(t.smem_bytes) {
        return None;
    }
    let nring = nr as i32;
    let off_sw = round_up(ring_bytes, 16);
    let off_xh = round_up(off_sw + fixed_sw, 16);
    let off_sxm = round_up(off_xh + fixed_xh, 16);
    let off_red = round_up(off_sxm + fixed_sxm, 16);
    let off_bar = round_up(off_red + fixed_red, 16);
    Some(MxskinnyPlan {
        nring,
        prefill: t.prefill.min(nr) as i32,
        off_sw: off_sw as u32,
        off_xh: off_xh as u32,
        off_sxm: off_sxm as u32,
        off_red: off_red as u32,
        off_bar: off_bar as u32,
        smem_bytes: (off_bar + bar_bytes + 1024) as u32,
    })
}

/// Number of tactics offered.
pub(crate) fn count() -> i32 {
    NUM_TACTICS
}

/// Tactic name (stable; used in tuning caches), None if out of range.
pub(crate) fn name(tactic: i32) -> Option<&'static CStr> {
    (0..NUM_TACTICS)
        .contains(&tactic)
        .then(|| C_NAMES[tactic as usize].as_c_str())
}

/// Whether tactic `tactic` runs (m, n, k) on `sms` SMs: 1 <= m <= [`MXSKINNY_MAX_M`], n % 128 == 0, its K split
/// divides k into whole 256-element stages, and its shared-memory plan fits.
pub(crate) fn valid(tactic: i32, m: i64, n: i64, k: i64, sms: i32) -> bool {
    (0..NUM_TACTICS).contains(&tactic)
        && n <= i64::from(i32::MAX) / MXSKINNY_MAX_M
        && k <= i64::from(i32::MAX) / MXSKINNY_MAX_M
        && make_plan(&MXSKINNY_TACTICS[tactic as usize], m, n, k, sms).is_some()
}

/// The pointer alignment every skinny tactic needs: 16-byte aligned xq, wq, wsf; 4-byte aligned xsf, y.
pub(crate) fn aligned(y: DevPtr, xq: DevPtr, xsf: DevPtr, wq: DevPtr, wsf: DevPtr) -> bool {
    xq.is_aligned(16) && wq.is_aligned(16) && wsf.is_aligned(16) && xsf.is_aligned(4) && y.is_aligned(4)
}

/// The message of a failed [`aligned`].
pub(crate) const ALIGNED_MSG: &str = "skinny MXFP8 tactics: 16-byte aligned xq, wq, wsf; 4-byte aligned xsf, y";

/// The max dynamic shared memory of every tactic's kernels.
pub(super) fn func_attrs(out: &mut Vec<FuncAttr>) {
    for t in MXSKINNY_TACTICS {
        for &kernel in t.kernels.iter().flatten() {
            push_max_smem(out, kernel, t.smem_bytes);
        }
    }
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// Runs tactic `tactic` (valid for the shape: [`valid`]; pointers [`aligned`]): y bf16 `[m, n]` contiguous. Grid
/// n / 128 x S, cluster (S, 1, 1) for S >= 2; max dynamic shared memory is set at load ([`func_attrs`]).
///
/// # Safety
/// As [`mxfp8`](fn@super::mxfp8): every device array is valid for its shapes in the current context, and `stream` is a
/// valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn launch(
    op: &'static str,
    tactic: i32,
    y: DevPtr,
    xq: DevPtr,
    xsf: DevPtr,
    wq: DevPtr,
    wsf: DevPtr,
    m: i64,
    n: i64,
    k: i64,
    sms: i32,
    stream: Stream,
) -> Result<()> {
    let t = &MXSKINNY_TACTICS[tactic as usize];
    let kernel = t.kernels.get((div_up(m, 8) - 1) as usize).copied().flatten();
    let (Some(plan), Some(kernel)) = (make_plan(t, m, n, k, sms), kernel) else {
        return Err(Error::unsupported(op, "no skinny MXFP8 kernel for the shape"));
    };
    let p = Params {
        y,
        xq,
        xsf,
        wq,
        wsf,
        m: m as i32,
        n: n as i32,
        k: k as i32,
        ks: (k / t.splits) as i32,
        nring: plan.nring,
        prefill: plan.prefill,
        off_sw: plan.off_sw,
        off_xh: plan.off_xh,
        off_sxm: plan.off_sxm,
        off_red: plan.off_red,
        off_bar: plan.off_bar,
    };
    // The weight as a 3-D tensor [k / 128][n rows][128 B] (row stride k, slab stride 128 B): one box = a warp's stage.
    let mut wmap = CUtensorMap::default();
    let dims: [u64; 3] = [128, n as u64, (k / 128) as u64];
    let strides: [u64; 2] = [k as u64, 128];
    let box_dim: [u32; 3] = [128, 16, (SKINNY_MXFP8_STAGE_K / 128) as u32];
    let elem_strides: [u32; 3] = [1, 1, 1];
    cuda(
        op,
        cuTensorMapEncodeTiled(
            &mut wmap,
            CU_TENSOR_MAP_DATA_TYPE_UINT8,
            3,
            wq.as_ptr(),
            dims.as_ptr(),
            strides.as_ptr(),
            box_dim.as_ptr(),
            elem_strides.as_ptr(),
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        ),
    )?;
    let grid = (i64::from(p.n) / SKINNY_MXFP8_ROWS * t.splits) as u32;
    let mut cfg = LaunchConfig::pdl(dim1(grid), dim1(t.threads), plan.smem_bytes, stream);
    if t.splits > 1 {
        cfg.add(LaunchAttr::ClusterDim([t.splits as u32, 1, 1]));
    }
    cuda(op, launch!(kernel, &cfg; wmap, p))
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mxskinny_tactics_names_unique() {
        for (i, t) in MXSKINNY_TACTICS.iter().enumerate() {
            assert!(MXSKINNY_TACTICS[..i].iter().all(|u| u.name != t.name), "{}", t.name);
        }
        assert_eq!(name(0).unwrap().to_str().unwrap(), MXSKINNY_TACTICS[0].name);
    }

    #[test]
    fn mxskinny_tactics_covers_domain() {
        assert!(NUM_TACTICS as usize <= MXSKINNY_TACTICS.len());
        for t in MXSKINNY_TACTICS {
            assert_eq!(
                t.kernels.iter().flatten().count() as i64 * 8,
                if t.splits > 1 { MXSKINNY_MAX_M } else { 16 }
            );
        }
        assert_eq!(name(NUM_TACTICS), None);
        // Every m up to MXSKINNY_MAX_M has an offered tactic (shared_expert gate_up: n 1024, k 2048, on 212 SMs).
        for m in 1..=MXSKINNY_MAX_M {
            assert!((0..NUM_TACTICS).any(|t| valid(t, m, 1024, 2048, 212)), "m {m}");
        }
    }

    #[test]
    fn mxskinny_tactics_boundaries() {
        // in_proj_qkvz (n 12288, k 2048) on 212 SMs: 96 tiles x S <= 212 holds S = 2 only.
        let ok = |i: usize, m: i64| make_plan(&MXSKINNY_TACTICS[i], m, 12288, 2048, 212).is_some();
        assert!(ok(0, 1) && ok(1, 16) && !ok(1, 17) && !ok(2, 1) && !ok(4, 1));
        assert!(!ok(0, MXSKINNY_MAX_M + 1) && !ok(0, 0));
        // The unsplit tactic: m <= 16, k 2048 fits; on 152 SMs (GB300) 96 x 1 CTAs fit where 96 x 2 do not.
        let s1 = &MXSKINNY_TACTICS[6];
        assert!(make_plan(s1, 16, 12288, 2048, 152).is_some());
        assert!(make_plan(s1, 17, 12288, 2048, 152).is_none());
        assert!(make_plan(&MXSKINNY_TACTICS[0], 16, 12288, 2048, 152).is_none());
    }

    #[test]
    fn mxskinny_tactics_reachable() {
        for t in MXSKINNY_TACTICS {
            assert!(make_plan(t, 8, 1024, 2048, 212).is_some(), "{}", t.name);
        }
    }
}
