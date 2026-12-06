// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Launches FlashInfer 0.7.2.post1's Sm107BlockScaledPersistentDenseGemmKernel (flashinfer/gemm/kernels/
// dense_blockscaled_gemm_sm107.py, https://github.com/flashinfer-ai/flashinfer, Copyright (c) 2025 NVIDIA CORPORATION &
// AFFILIATES, BSD-3-Clause), AOT-compiled to cubins; the parameter packing below reproduces the launcher the CuTe DSL
// generates for it.

//! SM107 CuTe DSL MXFP8 dense GEMM tactics: FlashInfer 0.7.2.post1's
//! Sm107BlockScaledPersistentDenseGemmKernel, AOT-compiled for the bundle's tactics, every tactic in
//! a PDL form (`mx107_t<i>`) and a non-PDL form (`mx107_n<i>`). They run only with the set of the device's exact SM
//! count (the persistent grid caps are the exporting board's); sm_103a sets have none (sm_107a FP8 MMA instructions).
//!
//! Kernel parameters (21; 23 for the tile_m 512 forms, whose two extra tiled MMAs shift every later index by 2), as
//! the CuTe DSL launcher fills them: zero tiled MMAs, then
//! (descriptor, coordinate extents) for A, B, SFA, SFB, C, the CTA tile counts, fast_divmod of the cluster counts
//! (all four twice), and the alpha pointer.
use std::ffi::{c_int, CStr, CString};
use std::sync::LazyLock;

use super::{gemm_form, launch_form, load_gemm_forms, FormDesc, Kern, Load, Loader, ParamBuf, CUTE};
use crate::ffi::*;
use crate::launch::Dim3;
use crate::{div_up, DevPtr, Error, Result, Stream};

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// One GEMM launch: Y[m, n] = Xq[m, k] Wq[n, k]^T. `wq`: shuffle_matrix_a row order; `wsf`: natural-order R128c4
/// weight scales; `xsf`: R128c4 activation scales ([`build`] applies the tactic's swap_ab).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mx107Args {
    pub y: DevPtr,
    pub xq: DevPtr,
    pub xsf: DevPtr,
    pub wq: DevPtr,
    pub wsf: DevPtr,
    pub m: i64,
    pub n: i64,
    pub k: i64,
}

// Parameter indices of the 21-parameter forms (+ shift for the enable_breuse forms).
const P_TMA_A: usize = 2;
const P_A: usize = 3;
const P_TMA_B: usize = 4;
const P_B: usize = 5;
const P_TMA_SFA: usize = 6;
const P_SFA: usize = 7;
const P_TMA_SFB: usize = 8;
const P_SFB: usize = 9;
const P_TMA_C: usize = 10;
const P_C: usize = 11;
const P_TM: usize = 12;
const P_ALPHA: usize = 20;
const P_COUNT: usize = 21;

/// Parameter index shift of a form (0, or 2 for the tile_m 512 forms with enable_breuse), checking that the form has
/// the layout these rules are written for.
pub(crate) fn shift(d: &FormDesc) -> Result<usize, String> {
    let sh = d.params.len().checked_sub(P_COUNT).filter(|&s| s == 0 || s == 2);
    let sh = sh.ok_or_else(|| format!("{} parameters (expected 21 or 23)", d.params.len()))?;
    let tma: Vec<usize> = d.tma.iter().map(|t| t.param).collect();
    let want: Vec<usize> = [P_TMA_A, P_TMA_B, P_TMA_SFA, P_TMA_SFB, P_TMA_C]
        .iter()
        .map(|p| p + sh)
        .collect();
    if tma != want || d.gemm.is_none() {
        return Err(format!("descriptor parameters {tma:?} (expected {want:?})"));
    }
    Ok(sh)
}

/// The grid and parameter block of one launch of the form.
pub(crate) fn build(d: &FormDesc, max_ctas: i64, c: &Mx107Args, alpha: DevPtr) -> Result<(Dim3, ParamBuf), CUresult> {
    let sh = shift(d).map_err(|_| CUDA_ERROR_INVALID_VALUE)?;
    let g = d.gemm.as_ref().ok_or(CUDA_ERROR_INVALID_VALUE)?;
    let off = |i: usize| d.params[i + sh].0;
    let mut p = ParamBuf::new(d);
    let (xq, xsf, wq, wsf) = (c.xq.addr(), c.xsf.addr(), c.wq.addr(), c.wsf.addr());
    // Kernel A / B are both K-major; with swap_ab the weight is A and C is column-major in kernel terms.
    let (km, kn) = if g.swap { (c.n, c.m) } else { (c.m, c.n) };
    let (a, b) = if g.swap { (wq, xq) } else { (xq, wq) };
    let (asf, bsf) = if g.swap { (wsf, xsf) } else { (xsf, wsf) };
    let k = c.k;
    // The weight is read in shuffle_matrix_a row order: rank-4 view (k, 4, 8, rows / 32), byte strides (8k, k, 32k);
    // the activations: (k, rows), stride k. Coordinate extents: (rows / 32, k) resp. (rows, k).
    let operand = |p: &mut ParamBuf, tma: usize, coord: usize, ptr: u64, rows: i64, shuffled: bool| {
        let t = &d.tma[(tma - P_TMA_A) / 2];
        if shuffled {
            let (dims, st) = (
                [k as u64, 4, 8, (rows / 32) as u64],
                [(8 * k) as u64, k as u64, (32 * k) as u64],
            );
            p.tma(off(tma), t, ptr, &dims, &st)?;
            p.i32(off(coord), (rows / 32) as i32);
        } else {
            p.tma(off(tma), t, ptr, &[k as u64, rows as u64], &[k as u64])?;
            p.i32(off(coord), rows as i32);
        }
        p.i32(off(coord) + 4, k as i32);
        Ok::<(), CUresult>(())
    };
    operand(&mut p, P_TMA_A, P_A, a, km, g.swap)?;
    operand(&mut p, P_TMA_B, P_B, b, kn, !g.swap)?;
    // Scale factors (R128c4 atoms of 128 rows x 4 k-blocks = 512 B) as u16: (256, row blocks, k blocks), byte
    // strides (512 k blocks, 512).
    let sfk = div_up(k, 128);
    for (tma, coord, ptr, rows) in [(P_TMA_SFA, P_SFA, asf, km), (P_TMA_SFB, P_SFB, bsf, kn)] {
        let t = &d.tma[(tma - P_TMA_A) / 2];
        let blocks = div_up(rows, 128);
        p.tma(
            off(tma),
            t,
            ptr,
            &[256, blocks as u64, sfk as u64],
            &[(512 * sfk) as u64, 512],
        )?;
        // tile_n 192: the SFB TMA tensor is regrouped as ((Atom_N, ((2, 2), ceil(Rest_N / 4))), ...)
        let e = if tma == P_TMA_SFB && g.tile_n == 192 {
            div_up(blocks, 4)
        } else {
            blocks
        };
        p.i32(off(coord), e as i32);
        p.i32(off(coord) + 4, sfk as i32);
    }
    // C bf16: swap -> (km, kn) km contiguous, else (kn, km) kn contiguous.
    let (c0, c1) = if g.swap { (km, kn) } else { (kn, km) };
    p.tma(
        off(P_TMA_C),
        &d.tma[4],
        c.y.addr(),
        &[c0 as u64, c1 as u64],
        &[(c0 * 2) as u64],
    )?;
    p.i32(off(P_C), km as i32);
    p.i32(off(P_C) + 4, kn as i32);
    // Persistent tile scheduler: CTA tiles per mode and fast_divmod of the cluster counts, all passed twice.
    let cta_m = g.tile_m / if g.inst_m == 256 { 2 } else { 1 };
    let (tm, tn) = (div_up(km, cta_m), div_up(kn, g.tile_n));
    let (cm, cn) = (div_up(tm, g.cluster_m), div_up(tn, g.cluster_n));
    for rep in [0, 4] {
        p.i32(off(P_TM + rep), tm as i32);
        p.i32(off(P_TM + rep + 1), tn as i32);
        p.fast_divmod(off(P_TM + rep + 2), cm as i32);
        p.fast_divmod(off(P_TM + rep + 3), cn as i32);
    }
    p.u64(off(P_ALPHA), alpha.addr());
    // P_MMA (and the enable_breuse tiled MMAs): zero.
    let csz = g.cluster_m * g.cluster_n;
    let ctas = (cm * g.cluster_m * cn * g.cluster_n).min(max_ctas);
    Ok(([g.cluster_m as u32, g.cluster_n as u32, (ctas / csz) as u32], p))
}

/// Bytes of parameter `i` the CuTe DSL launcher leaves uninitialized: (start, end) within the parameter.
#[cfg(test)]
pub(crate) fn pad(d: &FormDesc, i: usize) -> Option<(usize, usize)> {
    let sh = shift(d).ok()?;
    match d.params[i].1 {
        12 if i >= P_TM + sh => Some((10, 12)),
        _ => None,
    }
}

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// Tactic names (every set has the same tactic list).
static NAMES: LazyLock<Vec<CString>> = LazyLock::new(|| super::tactic_names(|s| &s.gemm));

/// Number of tactics usable on the current device (0 when the build has none, when the device's SM count differs
/// from the one the persistent grids were exported for, or before [`load`]).
pub fn count() -> c_int {
    LOADER.get().map_or(0, |s| s.kerns.len() as c_int)
}

/// Tactic name (stable; used in tuning caches); None if out of range.
pub fn name(i: c_int) -> Option<&'static CStr> {
    super::tactic_name(&NAMES, i)
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// The loaded tactics of the device's set.
struct State {
    set: usize,
    /// Device f32 1.0, the kernels' alpha.
    alpha: DevPtr,
    /// (PDL form, non-PDL form) per tactic of the set.
    kerns: Vec<(Kern, Kern)>,
}

static LOADER: Loader<State> = Loader::new();

/// Loads every tactic's module into all devices and the constant alpha = 1 (once; the outcome of the first call is
/// returned afterwards). Call with the engine's context current, before any graph capture.
pub fn load() -> Load {
    LOADER.load(load_inner)
}

fn load_inner() -> (Load, Option<State>) {
    let sms = match crate::common::sm_count() {
        Ok(sms) => sms,
        Err(r) => return (Load::Failed(r), None),
    };
    if super::unknown_sm() {
        return (Load::NoSet, None);
    }
    let Some(set) = super::device_set() else {
        return (Load::Ok, None);
    };
    let tactics = &CUTE.sets[set].gemm;
    if tactics.is_empty() {
        return (Load::Ok, None);
    }
    if sms != CUTE.sets[set].nsm {
        eprintln!(
            "q36k: CuTe DSL MXFP8 GEMM tactics were exported for {} SMs, device has {sms}: using trtllm-gen kernels \
             only (add a set exported on this board to enable them)",
            CUTE.sets[set].nsm
        );
        return (Load::Ok, None);
    }
    let mut alpha: CUdeviceptr = 0;
    let one = 1.0f32;
    let r = unsafe {
        match cuMemAlloc(&mut alpha, 4) {
            CUDA_SUCCESS => cuMemcpyHtoD(alpha, (&raw const one).cast(), 4),
            r => r,
        }
    };
    if r != CUDA_SUCCESS {
        return (Load::Failed(r), None);
    }
    match load_gemm_forms(tactics) {
        Ok(kerns) => (
            Load::Ok,
            Some(State {
                set,
                alpha: DevPtr::new(alpha),
                kerns,
            }),
        ),
        Err(r) => (Load::Failed(r), None),
    }
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// Y[m, n] = Xq[m, k] Wq[n, k]^T with tactic `tactic` (< [`count`]) as `op`. No workspace. Launched with PDL iff
/// [`crate::pdl_enabled`] (the `t` form, else the `n` form).
///
/// # Safety
/// The device arrays of `args` are valid for the problem in the current context, and `stream` is a valid stream of
/// that context.
pub(crate) unsafe fn launch(op: &'static str, tactic: c_int, args: &Mx107Args, stream: Stream) -> Result<()> {
    let loaded = LOADER.get().zip(usize::try_from(tactic).ok());
    let Some((s, i)) = loaded.filter(|(s, i)| *i < s.kerns.len()) else {
        return Err(Error::invalid_arg(op, "CuTe DSL tactic loaded and below count()"));
    };
    let t = &CUTE.sets[s.set].gemm[i];
    let (kern, d) = gemm_form(t, s.kerns[i]);
    let (grid, p) = build(d, t.max_ctas, args, s.alpha).map_err(|r| Error::cuda(op, r))?;
    launch_form(op, kern, d, grid, &p, stream)
}
