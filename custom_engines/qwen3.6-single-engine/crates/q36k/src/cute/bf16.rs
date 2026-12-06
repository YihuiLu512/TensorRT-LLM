// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Launches CUTLASS v4.8.0's PersistentDenseGemmKernel (examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/
// dense_gemm_persistent.py, https://github.com/NVIDIA/cutlass, Copyright (c) 2025 - 2026 NVIDIA CORPORATION &
// AFFILIATES, BSD-3-Clause), AOT-compiled to cubins; the parameter packing below reproduces the launcher the CuTe DSL
// generates for it.

//! CuTe DSL BF16 dense GEMM tactics: CUTLASS v4.8.0's PersistentDenseGemmKernel (SM100 tcgen05, runs on SM107 and
//! SM103) with a pointer entry point and PDL (python/cutedsl/gemm/sm107_bf16), AOT-compiled for the bundle's
//! tactics, every tactic in a PDL form (`bf16_t<i>`) and a non-PDL form (`bf16_n<i>`). The set of the device's SM
//! count is used (super::cute_select; with Q36_ALLOW_SM_MISMATCH=1 a set of fewer SMs, whose smaller persistent
//! grids are correct on this device too).
//!
//! Kernel parameters (15), as the CuTe DSL launcher fills them: the zero tiled MMA, then (descriptor, coordinate
//! extents) for A, B and C, the CTA tile counts (m, n) and fast_divmod of the cluster counts (major raster mode
//! first), all four twice.
use std::ffi::{c_int, CStr, CString};
use std::sync::LazyLock;

use super::{gemm_form, launch_form, load_gemm_forms, Bf16Tactic, FormDesc, Kern, Load, Loader, ParamBuf, CUTE};
use crate::ffi::*;
use crate::launch::Dim3;
use crate::{div_up, DevPtr, Error, Result, Stream};

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// One GEMM launch: Y[m, n] (row stride ld_y) = X[m, k] (row stride ld_x) W[n, k]^T (row stride k) ([`build`]
/// applies the tactic's swap_ab).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bf16Args {
    pub y: DevPtr,
    pub x: DevPtr,
    pub w: DevPtr,
    pub m: i64,
    pub n: i64,
    pub k: i64,
    pub ld_x: i64,
    pub ld_y: i64,
}

// Parameter indices.
const P_TMA_A: usize = 1;
const P_A: usize = 2;
const P_TMA_B: usize = 3;
const P_B: usize = 4;
const P_TMA_C: usize = 5;
const P_C: usize = 6;
const P_TM: usize = 7;
const P_COUNT: usize = 15;

/// The form's tactic, checking that the form has the parameter layout these rules are written for.
pub(crate) fn tactic(d: &FormDesc) -> Result<&Bf16Tactic, String> {
    if d.params.len() != P_COUNT {
        return Err(format!("{} parameters (expected {P_COUNT})", d.params.len()));
    }
    let tma: Vec<usize> = d.tma.iter().map(|t| t.param).collect();
    if tma != [P_TMA_A, P_TMA_B, P_TMA_C] {
        return Err(format!(
            "descriptor parameters {tma:?} (expected {:?})",
            [P_TMA_A, P_TMA_B, P_TMA_C]
        ));
    }
    d.bf16.as_ref().ok_or_else(|| "no BF16 tactic".to_string())
}

/// The grid and parameter block of one launch of the form.
pub(crate) fn build(d: &FormDesc, max_ctas: i64, c: &Bf16Args) -> Result<(Dim3, ParamBuf), CUresult> {
    let g = tactic(d).map_err(|_| CUDA_ERROR_INVALID_VALUE)?;
    let off = |i: usize| d.params[i].0;
    let mut p = ParamBuf::new(d);
    // Kernel A / B are both K-major; with swap_ab the weight is A, and C (= Y^T) is column-major in kernel terms.
    let (km, kn) = if g.swap { (c.n, c.m) } else { (c.m, c.n) };
    let (a, lda, b, ldb) = if g.swap {
        (c.w.addr(), c.k, c.x.addr(), c.ld_x)
    } else {
        (c.x.addr(), c.ld_x, c.w.addr(), c.k)
    };
    // bf16 operands: dims (k, rows), byte stride of a row; coordinate extents (rows, k).
    for (tma, coord, ptr, rows, ld, t) in [(P_TMA_A, P_A, a, km, lda, 0), (P_TMA_B, P_B, b, kn, ldb, 1)] {
        p.tma(off(tma), &d.tma[t], ptr, &[c.k as u64, rows as u64], &[(ld * 2) as u64])?;
        p.i32(off(coord), rows as i32);
        p.i32(off(coord) + 4, c.k as i32);
    }
    // C bf16: swap -> (km, kn) km contiguous, else (kn, km) kn contiguous; row stride ld_y either way.
    let (c0, c1) = if g.swap { (km, kn) } else { (kn, km) };
    p.tma(
        off(P_TMA_C),
        &d.tma[2],
        c.y.addr(),
        &[c0 as u64, c1 as u64],
        &[(c.ld_y * 2) as u64],
    )?;
    p.i32(off(P_C), km as i32);
    p.i32(off(P_C) + 4, kn as i32);
    // Persistent tile scheduler: CTA tiles per mode and fast_divmod of the cluster counts (the raster order's major
    // mode first), all passed twice.
    let cta_m = g.tile_m / if g.two_cta { 2 } else { 1 };
    let (tm, tn) = (div_up(km, cta_m), div_up(kn, g.tile_n));
    let (cm, cn) = (div_up(tm, g.cluster_m), div_up(tn, g.cluster_n));
    let (d0, d1) = if g.raster == "m" { (cm, cn) } else { (cn, cm) };
    for rep in [0, 4] {
        p.i32(off(P_TM + rep), tm as i32);
        p.i32(off(P_TM + rep + 1), tn as i32);
        p.fast_divmod(off(P_TM + rep + 2), d0 as i32);
        p.fast_divmod(off(P_TM + rep + 3), d1 as i32);
    }
    // Parameter 0 (tiled MMA): zero.
    // Grid (cluster_m, cluster_n, clusters x split_k): the split_k CTAs of a cluster (consecutive in z) share its tiles;
    // max_ctas already counts them.
    let csz = g.cluster_m * g.cluster_n;
    let ctas = (cm * g.cluster_m * cn * g.cluster_n * g.split_k).min(max_ctas);
    Ok(([g.cluster_m as u32, g.cluster_n as u32, (ctas / csz) as u32], p))
}

/// Bytes of parameter `i` the CuTe DSL launcher leaves uninitialized: (start, end) within the parameter.
#[cfg(test)]
pub(crate) fn pad(d: &FormDesc, i: usize) -> Option<(usize, usize)> {
    tactic(d).ok()?;
    match d.params[i].1 {
        12 if i >= P_TM => Some((10, 12)),
        _ => None,
    }
}

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// Tactic names (every set has the same tactic list).
static NAMES: LazyLock<Vec<CString>> = LazyLock::new(|| super::tactic_names(|s| &s.bf16));

/// Number of tactics usable on the current device (0 without a set for it, or before [`load`]).
pub fn count() -> c_int {
    LOADER.get().map_or(0, |s| s.kerns.len() as c_int)
}

/// Tactic name (stable); None if out of range.
pub fn name(i: c_int) -> Option<&'static CStr> {
    super::tactic_name(&NAMES, i)
}

/// Index of the tactic named `name`.
pub(crate) fn index(name: &str) -> Option<c_int> {
    NAMES
        .iter()
        .position(|s| s.to_bytes() == name.as_bytes())
        .map(|i| i as c_int)
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// The loaded tactics of the device's set.
struct State {
    set: usize,
    /// (PDL form, non-PDL form) per tactic of the set.
    kerns: Vec<(Kern, Kern)>,
}

static LOADER: Loader<State> = Loader::new();

/// Loads every tactic's modules (once; the outcome of the first call is returned afterwards). Call with the engine's
/// context current, before any graph capture.
pub fn load() -> Load {
    LOADER.load(load_inner)
}

fn load_inner() -> (Load, Option<State>) {
    if super::unknown_sm() {
        return (Load::NoSet, None);
    }
    let Some(set) = super::device_set() else {
        return (Load::Ok, None);
    };
    match load_gemm_forms(&CUTE.sets[set].bf16) {
        Ok(kerns) => (Load::Ok, Some(State { set, kerns })),
        Err(r) => (Load::Failed(r), None),
    }
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// Y[m, n] (row stride ld_y) = X[m, k] (row stride ld_x) W[n, k]^T (contiguous) with tactic `tactic` (< [`count`]) as
/// `op`. No workspace. Launched with PDL iff [`crate::pdl_enabled`] (the `t` form, else the `n` form).
///
/// # Safety
/// The device arrays of `args` are valid for the problem in the current context and 16-byte aligned; k, ld_x, ld_y
/// multiples of 8; `stream` is a valid stream of that context.
pub(crate) unsafe fn launch(op: &'static str, tactic: c_int, args: &Bf16Args, stream: Stream) -> Result<()> {
    let loaded = LOADER.get().zip(usize::try_from(tactic).ok());
    let Some((s, i)) = loaded.filter(|(s, i)| *i < s.kerns.len()) else {
        return Err(Error::invalid_arg(op, "CuTe DSL BF16 tactic loaded and below count()"));
    };
    let t = &CUTE.sets[s.set].bf16[i];
    let (kern, d) = gemm_form(t, s.kerns[i]);
    let (grid, p) = build(d, t.max_ctas, args).map_err(|r| Error::cuda(op, r))?;
    launch_form(op, kern, d, grid, &p, stream)
}
