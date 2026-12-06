// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Launches FlashInfer 0.6.18.post1's Blackwell chunked GDN kernel (flashinfer/gdn_kernels/blackwell/
// gated_delta_net_chunked.py, https://github.com/flashinfer-ai/flashinfer, Copyright (c) 2025-2026 NVIDIA CORPORATION &
// AFFILIATES, BSD-3-Clause) with V-split and q36k patches, AOT-compiled to cubins; the parameter packing below
// reproduces the launcher the CuTe DSL generates for it.

//! The AOT-exported chunked GDN prefill kernel, v_split 1 and 2: FlashInfer
//! 0.6.18.post1's Blackwell chunked GDN with a V-split patch and the q36k checkpoint-slot / row-range /
//! state-slot patches (the bundle's forms `gdn_fi1`, `gdn_fi2`). The set of the device's SM count
//! is used (super::cute_select).
//!
//! Kernel parameters (33): six zero tiled MMAs, descriptors of
//! q, k (bf16 (128, T, 16)) and v, o (bf16 (128, T, 2, 16)) each followed by T, gate / beta / cu_seqlens / slot /
//! checkpoint-table views {ptr, extent}, the three state pools {ptr, 1 << 20, slot stride}, ck_every, scale, n,
//! n * 32 * v_split, fast_divmod(n), fast_divmod(32 * v_split), raw q / k / v / o views, the workspace pointer.
use std::ffi::c_int;

use super::{device_set, launch_form, FormDesc, Load, Loader, ParamBuf, CUTE};
use crate::ffi::*;
use crate::launch::Dim3;
use crate::{DevPtr, Error, Result, Stream};

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// Arguments of one GDN prefill launch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GdnArgs {
    /// bf16 [num_rows][16][128] (l2-normalized, scale folded in)
    pub q: DevPtr,
    /// bf16 [num_rows][16][128]
    pub k: DevPtr,
    /// bf16 [num_rows][32][128]
    pub v: DevPtr,
    /// fp32 [num_rows][32] decay factor exp(g)
    pub alpha: DevPtr,
    /// fp32 [num_rows][32]
    pub beta: DevPtr,
    /// bf16 [num_rows][32][128]
    pub o: DevPtr,
    /// rows of the tensors above (extent)
    pub num_rows: i32,
    /// i32 [2n]: start rows of the n sequences, then their end rows (ranges may overlap)
    pub bounds: DevPtr,
    pub n: i32,
    /// bf16 state pools, [32][128][128] per slot, slot strides in elements: sequence b starts from slot slots[b] of
    /// in_pool and its final state goes to slot slots[n + b] of out_pool (not stored if negative).
    pub in_pool: DevPtr,
    pub in_stride: i64,
    pub out_pool: DevPtr,
    pub out_stride: i64,
    /// i32 [2n]
    pub slots: DevPtr,
    /// In-kernel checkpoints: after every ck_every tokens of sequence b (counted from its first row), the state goes
    /// to slot ck_idx[ck_idx[b] + i] (i-th such point; skipped if negative) of the bf16 pool ck_pool (slot stride
    /// ck_stride elements). ck_idx_len: extent of ck_idx (i32).
    pub ck_pool: DevPtr,
    pub ck_stride: i64,
    pub ck_idx: DevPtr,
    pub ck_idx_len: i32,
    pub ck_every: i32,
    /// [`workspace_bytes`] (persistent schedule: SM count only; shared by both v_split)
    pub tensormap_ws: DevPtr,
}

const POOL_SLOTS: i32 = 1 << 20; // extent of the slot mode (indexing only; never iterated)
const HV: i32 = 32;

// Parameter indices (one layout for both forms).
const G_TMA_Q: usize = 6;
const G_Q_T: usize = 7;
const G_TMA_K: usize = 8;
const G_K_T: usize = 9;
const G_TMA_V: usize = 10;
const G_V_T: usize = 11;
const G_GATE: usize = 12;
const G_BETA: usize = 13;
const G_TMA_O: usize = 14;
const G_O_T: usize = 15;
const G_CU: usize = 16;
const G_S_IN: usize = 17;
const G_S_OUT: usize = 18;
const G_S_IDX: usize = 19;
const G_S_CK: usize = 20;
const G_CK_IDX: usize = 21;
const G_CK_EVERY: usize = 22;
const G_SCALE: usize = 23;
const G_NSEQ: usize = 24;
const G_WORK: usize = 25;
const G_FDM_N: usize = 26;
const G_FDM_H: usize = 27;
const G_Q: usize = 28;
const G_WS: usize = 32;
const G_COUNT: usize = 33;

/// Checks that a form has the layout these rules are written for.
pub(crate) fn check_layout(d: &FormDesc) -> Result<(), String> {
    let tma: Vec<usize> = d.tma.iter().map(|t| t.param).collect();
    if d.params.len() != G_COUNT || tma != [G_TMA_Q, G_TMA_K, G_TMA_V, G_TMA_O] {
        return Err(format!("{} parameters, descriptors {tma:?}", d.params.len()));
    }
    Ok(())
}

/// The grid and parameter block of one launch (scale 1.0).
pub(crate) fn build(d: &FormDesc, grid_cap: u32, a: &GdnArgs, v_split: c_int) -> Result<(Dim3, ParamBuf), CUresult> {
    check_layout(d).map_err(|_| CUDA_ERROR_INVALID_VALUE)?;
    let off = |i: usize| d.params[i].0;
    let mut p = ParamBuf::new(d);
    let t = a.num_rows as u64;
    // q, k [T][16][128]: (d, token, q head), byte strides (16*128*2, 128*2); the h_r = 2 broadcast mode (stride 0) is
    // not part of the descriptor.
    let qk = ([128, t, 16], [4096, 256]);
    p.tma(off(G_TMA_Q), &d.tma[0], a.q.addr(), &qk.0, &qk.1)?;
    p.tma(off(G_TMA_K), &d.tma[1], a.k.addr(), &qk.0, &qk.1)?;
    // v, o [T][32][128]: (d, token, h_r = 2, q head = 16), byte strides (32*128*2, 128*2, 2*128*2)
    let vo = ([128, t, 2, 16], [8192, 256, 512]);
    p.tma(off(G_TMA_V), &d.tma[2], a.v.addr(), &vo.0, &vo.1)?;
    p.tma(off(G_TMA_O), &d.tma[3], a.o.addr(), &vo.0, &vo.1)?;
    for i in [G_Q_T, G_K_T, G_V_T, G_O_T] {
        p.i32(off(i), a.num_rows);
    }
    p.view(off(G_GATE), a.alpha.addr(), a.num_rows);
    p.view(off(G_BETA), a.beta.addr(), a.num_rows);
    p.view(off(G_CU), a.bounds.addr(), 2 * a.n);
    for (i, ptr, stride) in [
        (G_S_IN, a.in_pool.addr(), a.in_stride),
        (G_S_OUT, a.out_pool.addr(), a.out_stride),
        (G_S_CK, a.ck_pool.addr(), a.ck_stride),
    ] {
        // {ptr, i32 slots extent, 4 pad bytes, i64 slot stride}
        p.view(off(i), ptr, POOL_SLOTS);
        p.put(off(i) + 16, &stride.to_le_bytes());
    }
    p.view(off(G_S_IDX), a.slots.addr(), 2 * a.n);
    p.view(off(G_CK_IDX), a.ck_idx.addr(), a.ck_idx_len);
    p.i32(off(G_CK_EVERY), a.ck_every);
    p.f32(off(G_SCALE), 1.0);
    let heads = HV * v_split;
    let work = a.n * heads;
    p.i32(off(G_NSEQ), a.n);
    p.i32(off(G_WORK), work);
    p.fast_divmod(off(G_FDM_N), a.n);
    p.fast_divmod(off(G_FDM_H), heads);
    for (i, ptr) in [
        (G_Q, a.q.addr()),
        (G_Q + 1, a.k.addr()),
        (G_Q + 2, a.v.addr()),
        (G_Q + 3, a.o.addr()),
    ] {
        p.view(off(i), ptr, a.num_rows);
    }
    p.u64(off(G_WS), a.tensormap_ws.addr());
    // persistent grid: one CTA per work item up to the export's num_sm
    Ok(([(work.max(0) as u32).min(grid_cap), 1, 1], p))
}

/// Bytes of parameter `i` the CuTe DSL launcher leaves uninitialized: (start, end) within the parameter.
#[cfg(test)]
pub(crate) fn pad(d: &FormDesc, i: usize) -> Option<(usize, usize)> {
    match d.params[i].1 {
        12 if i == G_FDM_N || i == G_FDM_H => Some((10, 12)),
        16 if i >= G_GATE => Some((12, 16)),
        24 => Some((12, 16)),
        _ => None,
    }
}

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// The device has a set (with the GDN forms).
pub fn available() -> bool {
    device_set().is_some()
}

// ---- Operations -----------------------------------------------------------------------------------------------------

static LOADER: Loader<()> = Loader::new();

/// Load both kernel modules (once; the outcome of the first call is returned afterwards).
pub fn load() -> Load {
    LOADER.load(|| {
        if super::unknown_sm() {
            return (Load::NoSet, None);
        }
        if device_set().is_none() {
            return (Load::Ok, None);
        }
        match ["gdn_fi1", "gdn_fi2"].iter().try_for_each(|f| CUTE.load(f).map(|_| ())) {
            Ok(()) => (Load::Ok, Some(())),
            Err(r) => (Load::Failed(r), None),
        }
    })
}

/// Tensormap workspace bytes of the device's set (0 without one).
pub fn workspace_bytes() -> usize {
    device_set().map_or(0, |s| CUTE.sets[s].gdn.ws_bytes)
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// The chunked GDN prefill with v_split `v_split` (1 or 2) as `op`; loads the modules on the first call ([`load`]).
/// Unsupported without a set for the device.
///
/// # Safety
/// The device arrays of `args` are valid for the shapes they document in the current context, and `stream` is a
/// valid stream of that context.
pub(crate) unsafe fn launch(op: &'static str, v_split: c_int, args: &GdnArgs, stream: Stream) -> Result<()> {
    let form = match v_split {
        1 => "gdn_fi1",
        2 => "gdn_fi2",
        _ => return Err(Error::invalid_arg(op, "v_split 1 or 2")),
    };
    load().result(op)?;
    let set = device_set().ok_or_else(|| Error::unsupported(op, super::NO_SET))?;
    let (Some(k), Some(d)) = (CUTE.loaded(form), CUTE.form(form)) else {
        return Err(Error::unsupported(op, "the CuTe DSL GDN prefill forms are not loaded"));
    };
    let cap = CUTE.sets[set]
        .gdn
        .grid_cap
        .get(&v_split.to_string())
        .copied()
        .unwrap_or(0);
    let (grid, p) = build(d, cap, args, v_split).map_err(|r| Error::cuda(op, r))?;
    launch_form(op, k, d, grid, &p, stream)
}
