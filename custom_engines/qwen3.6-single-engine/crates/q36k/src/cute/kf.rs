// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Launches the Kernel Factory `kf` paged-FP8 prefill attention kernel (a CuTe DSL kernel), AOT-compiled to cubins; the
// parameter packing below reproduces the launcher the CuTe DSL generates for it.

//! The AOT-exported `kf` paged-FP8 prefill attention, one form per tactic (the bundle's forms `kf_v<id>`, `id` the
//! tactic the planner of `attn/kf.rs` selects). The set of the device's SM count is used (super::cute_select).
//!
//! Kernel parameters (25 for every tactic; the 2-CTA tactics carry 64-byte instead of 32-byte tiled MMAs, so offsets
//! come from the manifest): six zero tiled MMAs, descriptors of
//! q (e4m3 (256, 8, num_tokens, 2)) and k / v (e4m3 (256, 128, 2, num_pages) at kv_cache and kv_cache + 256) each
//! followed by its token / page extent, views {ptr, extent} of the page table, out, q, work rows, partials, merge rows,
//! the CTA bins / merge bins pointers, the counters, scale_log2, out_scale, num_work_rows. The grid is the export's
//! constant.
use super::{device_set, launch_form, FormDesc, KfSet, Load, Loader, ParamBuf, CUTE};
use crate::attn::{GROUP, HEAD_DIM, NUM_KV_HEADS, NUM_Q_HEADS, PAGE_BYTES, PAGE_TOKENS};
use crate::ffi::*;
use crate::launch::Dim3;
use crate::{DevPtr, Error, Result, Stream};

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// Arguments of one `kf` prefill launch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KfArgs {
    /// e4m3 [num_tokens, NUM_Q_HEADS, HEAD_DIM], first row = the launch's first token
    pub q: DevPtr,
    /// e4m3 [num_pages, PAGE_BYTES] (attn area doc: Layouts)
    pub kv_cache: DevPtr,
    /// i32 [num_seqs, the set's page_table_stride]
    pub page_table: DevPtr,
    /// bf16 [num_tokens, NUM_Q_HEADS, HEAD_DIM]
    pub out: DevPtr,
    /// i32 [num_work_rows, WORK_ROW_FIELDS] (attn/kf.rs)
    pub work_rows: DevPtr,
    /// i32 [CTAs + 1]
    pub cta_bins: DevPtr,
    /// f32 [num_slots, HEAD_DIM, slot_rows]
    pub partial_o: DevPtr,
    /// f32 [num_slots, 2, slot_rows]
    pub partial_ml: DevPtr,
    /// i32 [num_merge_rows, MERGE_ROW_FIELDS]
    pub merge_rows: DevPtr,
    /// i32 [CTAs + 1]
    pub merge_bins: DevPtr,
    pub num_tokens: i64,
    pub num_pages: i64,
    pub num_seqs: i64,
    pub num_work_rows: i64,
    pub num_slots: i64,
    pub num_merge_rows: i64,
    /// zeroed self-resetting i32 counters
    pub counters: DevPtr,
    pub scale_log2: f32,
    pub out_scale: f32,
}

// Parameter indices.
const P_TMA_Q: usize = 6;
const P_Q_N: usize = 7;
const P_TMA_K: usize = 8;
const P_K_N: usize = 9;
const P_TMA_V: usize = 10;
const P_V_N: usize = 11;
const P_PAGE_TABLE: usize = 12;
const P_OUT: usize = 13;
const P_Q: usize = 14;
const P_WORK_ROWS: usize = 15;
const P_CTA_BINS: usize = 16;
const P_PARTIAL_O: usize = 17;
const P_PARTIAL_ML: usize = 18;
const P_MERGE_ROWS: usize = 19;
const P_MERGE_BINS: usize = 20;
const P_COUNTERS: usize = 21;
const P_SCALE: usize = 22;
const P_OUT_SCALE: usize = 23;
const P_NUM_WORK_ROWS: usize = 24;
const P_COUNT: usize = 25;

/// Checks that a form has the layout these rules are written for.
pub(crate) fn check_layout(d: &FormDesc) -> Result<(), String> {
    let tma: Vec<usize> = d.tma.iter().map(|t| t.param).collect();
    if d.params.len() != P_COUNT || tma != [P_TMA_Q, P_TMA_K, P_TMA_V] {
        return Err(format!("{} parameters, descriptors {tma:?}", d.params.len()));
    }
    Ok(())
}

/// The grid and parameter block of one launch of a tactic's form.
pub(crate) fn build(d: &FormDesc, grid: u32, a: &KfArgs) -> Result<(Dim3, ParamBuf), CUresult> {
    const D: u64 = HEAD_DIM as u64;
    check_layout(d).map_err(|_| CUDA_ERROR_INVALID_VALUE)?;
    let off = |i: usize| d.params[i].0;
    let num_tokens = a.num_tokens as i32;
    let num_pages = a.num_pages as i32;
    let mut p = ParamBuf::new(d);
    // q e4m3 [num_tokens][NUM_Q_HEADS][HEAD_DIM]: (d, grouped q head, token, kv head), byte strides (HEAD_DIM,
    // NUM_Q_HEADS * HEAD_DIM, GROUP * HEAD_DIM)
    p.tma(
        off(P_TMA_Q),
        &d.tma[0],
        a.q.addr(),
        &[D, GROUP as u64, num_tokens as u64, NUM_KV_HEADS as u64],
        &[D, NUM_Q_HEADS as u64 * D, GROUP as u64 * D],
    )?;
    // kv e4m3 [num_pages][NUM_KV_HEADS][PAGE_TOKENS][2 * HEAD_DIM] (K | V halves): (d, page row, kv head, page), byte
    // strides (2 * HEAD_DIM, PAGE_TOKENS * 2 * HEAD_DIM, PAGE_BYTES); V starts HEAD_DIM bytes in
    let (kv_dims, kv_strides) = (
        [D, PAGE_TOKENS as u64, NUM_KV_HEADS as u64, num_pages as u64],
        [2 * D, PAGE_TOKENS as u64 * 2 * D, PAGE_BYTES as u64],
    );
    p.tma(off(P_TMA_K), &d.tma[1], a.kv_cache.addr(), &kv_dims, &kv_strides)?;
    p.tma(off(P_TMA_V), &d.tma[2], a.kv_cache.addr() + D, &kv_dims, &kv_strides)?;
    p.i32(off(P_Q_N), num_tokens);
    p.i32(off(P_K_N), num_pages);
    p.i32(off(P_V_N), num_pages);
    p.view(off(P_PAGE_TABLE), a.page_table.addr(), a.num_seqs as i32);
    p.view(off(P_OUT), a.out.addr(), num_tokens);
    p.view(off(P_Q), a.q.addr(), num_tokens);
    p.view(off(P_WORK_ROWS), a.work_rows.addr(), a.num_work_rows as i32);
    p.u64(off(P_CTA_BINS), a.cta_bins.addr());
    p.view(off(P_PARTIAL_O), a.partial_o.addr(), a.num_slots as i32);
    p.view(off(P_PARTIAL_ML), a.partial_ml.addr(), a.num_slots as i32);
    p.view(off(P_MERGE_ROWS), a.merge_rows.addr(), a.num_merge_rows as i32);
    p.u64(off(P_MERGE_BINS), a.merge_bins.addr());
    p.u64(off(P_COUNTERS), a.counters.addr());
    p.f32(off(P_SCALE), a.scale_log2);
    p.f32(off(P_OUT_SCALE), a.out_scale);
    p.i32(off(P_NUM_WORK_ROWS), a.num_work_rows as i32);
    Ok(([grid, 1, 1], p))
}

/// Bytes of parameter `i` the CuTe DSL launcher leaves uninitialized: (start, end) within the parameter.
#[cfg(test)]
pub(crate) fn pad(d: &FormDesc, i: usize) -> Option<(usize, usize)> {
    match d.params[i].1 {
        16 if i >= P_PAGE_TABLE => Some((12, 16)),
        _ => None,
    }
}

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// (form, grid) of `tactic` in the device's set.
fn find(tactic: i32) -> Option<(&'static str, u32)> {
    let t = CUTE.sets[device_set()?].kf.tactics.iter().find(|t| t.id == tactic)?;
    Some((t.form.as_str(), t.grid))
}

/// The KF set of the device's SM count; None without a set or when it has no KF tactics.
pub(crate) fn set() -> Option<&'static KfSet> {
    let set = &CUTE.sets[device_set()?].kf;
    if set.tactics.is_empty() {
        return None;
    }
    Some(set)
}

/// The device's set has `tactic`.
pub fn has_tactic(tactic: i32) -> bool {
    find(tactic).is_some()
}

// ---- Operations -----------------------------------------------------------------------------------------------------

static LOADER: Loader<()> = Loader::new();

/// Load every tactic's form of the device's set into all devices (once; the outcome of the first call is returned
/// afterwards). A failure leaves the other tactics loaded; `launch` runs those.
pub fn load() -> Load {
    LOADER.load(|| {
        if super::unknown_sm() {
            return (Load::NoSet, None);
        }
        let Some(set) = device_set() else {
            return (Load::Ok, None);
        };
        let mut first_err = CUDA_SUCCESS;
        for t in &CUTE.sets[set].kf.tactics {
            if let Err(r) = CUTE.load(&t.form) {
                if first_err == CUDA_SUCCESS {
                    first_err = r;
                }
            }
        }
        if first_err == CUDA_SUCCESS {
            (Load::Ok, Some(()))
        } else {
            (Load::Failed(first_err), None)
        }
    })
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// The `kf` prefill with `tactic` as `op`. Unsupported without `tactic` in the device's set or when its form was never
/// loaded ([`load`]).
///
/// # Safety
/// The device arrays of `args` are valid for the shapes they document in the current context, and `stream` is a
/// valid stream of that context.
pub(crate) unsafe fn launch(op: &'static str, tactic: i32, args: &KfArgs, stream: Stream) -> Result<()> {
    let (form, grid) =
        find(tactic).ok_or_else(|| Error::unsupported(op, format!("no KF tactic {tactic} in the device's set")))?;
    let (Some(kernel), Some(d)) = (CUTE.loaded(form), CUTE.form(form)) else {
        return Err(Error::unsupported(
            op,
            format!("KF tactic {tactic} not loaded (attn::init)"),
        ));
    };
    let (grid, p) = build(d, grid, args).map_err(|r| Error::cuda(op, r))?;
    launch_form(op, kernel, d, grid, &p, stream)
}
