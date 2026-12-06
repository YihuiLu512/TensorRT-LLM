// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions derived from FlashInfer 0.7.2.post1 mm_mxfp8(backend="trtllm") (flashinfer/gemm/gemm_base.py and
// csrc/trtllm_gemm_runner.cu; https://github.com/flashinfer-ai/flashinfer, Copyright (c) 2024 by FlashInfer team and
// Copyright (c) 2020-2025, NVIDIA CORPORATION, Apache-2.0): translated from Python / C++ to Rust and modified.

//! MXFP8 dense GEMM `y = bf16(dequant(xq) dequant(wq)^T)` ([`mxfp8`](fn@mxfp8)) on the bundle's arch (sm_107a or
//! sm_103a), its tuning / testing hooks and its startup autotuning ([`autotune`]).
//!
//! Kernels: the trtllm-gen GEMM cubins ([`crate::trtllm::gemm`] over the fimoe/gemm blobs;
//! `csrc/third_party/flashinfer_moe`, FlashInfer 0.7.4, Apache-2.0), the CuTe DSL `mx107` set ([`crate::cute::mx107`];
//! `python/cutedsl/gemm/sm107_mxfp8`, FlashInfer 0.7.2.post1, Apache-2.0 / BSD-3-Clause) and cubin `gemm_mxskinny`
//! ([`super::mxskinny`]).

mod autotune;
mod shipped;

pub use autotune::{mxfp8_autotune, mxfp8_autotune_reset, Mxfp8TuneShape};

use std::collections::{BTreeMap, HashMap};
use std::ffi::CStr;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard};

use super::mxfp8::{sf_bytes, SfLayout};
use super::{mxskinny, MXFP8_K_ALIGN, MXFP8_MAX_M, MXFP8_N_ALIGN};
use crate::common::{cuda, current_device, ensure, sm_count, Error, Result};
use crate::cute::mx107::{self, Mx107Args};
use crate::ffi::*;
use crate::trtllm::gemm::{self as tg, GemmConfig, GemmData, ModuleCache};
use crate::trtllm::gen::SfLayout as TgSfLayout;
use crate::{div_up, round_up, trtllm, DevPtr, Stream};

// ---- Public types ---------------------------------------------------------------------------------------------------

/// An activation scale layout of the dense MXFP8 GEMM (tuning / testing hooks).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActSfLayout {
    /// 8x4 tiles.
    R8c4 = 1,
    /// 128x4 tiles.
    R128c4 = 2,
}

impl From<SfLayout> for ActSfLayout {
    fn from(l: SfLayout) -> Self {
        if l == SfLayout::R8c4 {
            ActSfLayout::R8c4
        } else {
            ActSfLayout::R128c4
        }
    }
}

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// Rows up to which the GEMM reads R8c4 activation scales when no tactic decides (no valid tactic, or the state could
/// not be loaded).
const R8C4_MAX_M: i64 = 128;

/// The loaded tactic tables and the selection state (one process-wide instance, behind [`lock`]).
///
/// Tactics (backends):
/// - the trtllm-gen GEMM cubins, run with transposeMmaOutput: the weight is the MMA "A" operand (shuffled rows,
///   R128c4 scales), the tokens are "B" (R8c4 scales for token tiles <= 64, R128c4 for the 2-CTA 128/256-token tiles);
/// - the SM107 CuTe DSL tactics (sm_107a bundles only): shuffled weight rows, natural-order weight scales, R128c4
///   token scales;
/// - q36k's small-M weight-streaming kernel ([`super::mxskinny`], m <= 32): R8c4 token scales.
///
/// Tactic ids: [0, #trtllm-gen configs) are trtllm-gen kernels, the CuTe DSL tactics usable on this device follow,
/// then the skinny ones ([`super::mxskinny::MXSKINNY_TACTICS`]). The trtllm-gen and CuTe DSL tactic tables are loaded
/// (the blobs' config list, the CuTe DSL set of this SM count), so the id space is known after [`load`]. Errors of the
/// vendored trtllm-gen code are `Err(trtllm::Error)`; the entry points turn them into their op's error with
/// [`trtllm::Error::into_error`].
struct State {
    cache: ModuleCache,
    sms: i32,
    /// Device of the successful load; -1 before.
    device: i32,
    /// Tactics reading R8c4 token scales (incl. the skinny ones).
    r8c4: Vec<i32>,
    /// Tactics reading R128c4 token scales (incl. the CuTe DSL ones).
    r128c4: Vec<i32>,
    /// pack(m, n, k) -> selected tactic (None: no valid tactic).
    chosen: HashMap<u64, Option<i32>>,
    /// Autotuned tactics per (n, k): (grid m, tactic) sorted by m; m bucket (previous grid m, grid m].
    tuned: BTreeMap<(i64, i64), Vec<(i64, i32)>>,
}

// The module handles in the cache are used under the mutex only.
unsafe impl Send for State {}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(|| {
    Mutex::new(State {
        cache: ModuleCache::default(),
        sms: 0,
        device: -1,
        r8c4: Vec::new(),
        r128c4: Vec::new(),
        chosen: HashMap::new(),
        tuned: BTreeMap::new(),
    })
});

/// The number of CuTe DSL tactics usable on this device (set by [`load_locked`]); read without the lock.
static NUM_CUTE: AtomicI32 = AtomicI32::new(0);

fn lock() -> MutexGuard<'static, State> {
    crate::common::lock(&STATE)
}

/// m <= 65535 (16 bits), n <= 16777215 (24 bits), k <= 16777215 (24 bits).
fn pack(m: i64, n: i64, k: i64) -> u64 {
    (m as u64) | (n as u64) << 16 | (k as u64) << 40
}

fn configs() -> &'static [GemmConfig] {
    tg::configs().unwrap_or(&[])
}

/// trtllm-gen config count = first CuTe DSL tactic id.
fn num_trtllm() -> i32 {
    configs().len() as i32
}
fn num_cute() -> i32 {
    NUM_CUTE.load(Ordering::Relaxed)
}
/// First skinny tactic id (after the CuTe DSL tactics usable on this device).
fn skinny_base() -> i32 {
    num_trtllm() + num_cute()
}
fn is_cute(t: i32) -> bool {
    t >= num_trtllm() && t < skinny_base()
}
fn is_skinny(t: i32) -> bool {
    t >= skinny_base() && t < skinny_base() + mxskinny::count()
}
fn num_tactics() -> i32 {
    skinny_base() + mxskinny::count()
}

/// Natural-order weight scales follow the shuffled ones ([`super::mxfp8_weight_sf_bytes`]).
fn natural_wsf(wsf: DevPtr, n: i64, k: i64) -> DevPtr {
    wsf.add(sf_bytes(SfLayout::R128c4, n, k) as usize)
}

fn make_data(m: i64, n: i64, k: i64) -> GemmData {
    let mut d = GemmData::default();
    // transposeMmaOutput: MMA M = weight rows (n), MMA N = tokens (m).
    d.problem.m = n as i32;
    d.problem.n = m as i32;
    d.problem.k = k as i32;
    d.problem.valid_m = d.problem.m;
    d.problem.valid_n = d.problem.n;
    d.problem.valid_k = d.problem.k;
    d.problem.rank = 0;
    d.problem.world_size = 1;
    d
}

/// Loads the tactic tables once (the trtllm-gen modules into the current context, the CuTe DSL set). Err: getCubin's
/// error (a missing cubin blob); Ok(Err): a failed load as `op`'s error.
fn load_locked(s: &mut State, op: &'static str) -> Result<Result<()>, trtllm::Error> {
    if s.device >= 0 {
        return Ok(Ok(()));
    }
    let dev = match current_device() {
        Ok(dev) => dev,
        Err(r) => return Ok(Err(Error::cuda(op, r))),
    };
    let (mut major, mut minor) = (0, 0);
    unsafe {
        cuDeviceGetAttribute(&mut major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        cuDeviceGetAttribute(&mut minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    }
    if major * 10 + minor != crate::BUNDLE_SM {
        let b = crate::BUNDLE_SM;
        return Ok(Err(Error::unsupported(
            op,
            format!("compute capability {major}.{minor}, not {}.{}", b / 10, b % 10),
        )));
    }
    s.sms = match sm_count() {
        Ok(sms) => sms,
        Err(r) => return Ok(Err(Error::cuda(op, r))),
    };
    // A missing fimoe/gemm config table is a load failure.
    let cfgs = match tg::configs() {
        Ok(cfgs) => cfgs,
        Err(e) => return Ok(Err(e.into_error(op))),
    };
    s.r8c4.clear(); // (a failed earlier attempt may have filled them)
    s.r128c4.clear();
    for (i, c) in cfgs.iter().enumerate() {
        // Same key as trtllm::gemm::run so that a launch never loads a module lazily.
        let r = unsafe { tg::load_module(&mut s.cache, c) }?;
        if let Err(e) = cuda(op, r) {
            return Ok(Err(e));
        }
        if c.options.sf_layout_b == TgSfLayout::R8c4 {
            s.r8c4.push(i as i32);
        } else {
            s.r128c4.push(i as i32);
        }
    }
    if let Err(e) = mx107::load().result(op) {
        return Ok(Err(e));
    }
    let num_cute = mx107::count();
    NUM_CUTE.store(num_cute, Ordering::Relaxed);
    for i in 0..num_cute {
        s.r128c4.push(num_trtllm() + i);
    }
    for i in 0..mxskinny::count() {
        s.r8c4.push(skinny_base() + i);
    }
    s.device = dev;
    Ok(Ok(()))
}

/// [`load_locked`] with a trtllm-gen error as `op`'s.
fn load_op(s: &mut State, op: &'static str) -> Result<()> {
    load_locked(s, op).map_err(|e| e.into_error(op))?
}

/// Loads the tactic tables ([`super::init`]); errors as `op`'s.
pub(super) fn load(op: &'static str) -> Result<()> {
    load_op(&mut lock(), op)
}

fn split_k_fits(c: &GemmConfig, d: &GemmData, sms: i32) -> bool {
    let o = &c.options;
    if o.num_slices_for_split_k <= 1 {
        return true;
    }
    let tm = div_up(d.problem.m as i64, o.tile_m as i64);
    let tn = div_up(d.problem.n as i64, o.tile_n as i64);
    tm * tn < sms as i64 // GemmInterface::run requirement for gmem split-K
}

fn tactic_layout(t: i32) -> SfLayout {
    if is_cute(t) {
        return SfLayout::R128c4;
    }
    if is_skinny(t) {
        return SfLayout::R8c4;
    }
    if configs()[t as usize].options.sf_layout_b == TgSfLayout::R8c4 {
        SfLayout::R8c4
    } else {
        SfLayout::R128c4
    }
}

fn default_layout(m: i64) -> SfLayout {
    if m <= R8C4_MAX_M {
        SfLayout::R8c4
    } else {
        SfLayout::R128c4
    }
}

/// Whether tactic `t` (any id) runs (m, n, k): the CuTe DSL tactics run every shape [`mxfp8`](fn@mxfp8) accepts,
/// the skinny ones m <= 32.
fn tactic_valid(s: &State, t: i32, m: i64, n: i64, k: i64) -> Result<bool, trtllm::Error> {
    if t < 0 || t >= num_tactics() {
        return Ok(false);
    }
    if is_cute(t) {
        return Ok(true);
    }
    if is_skinny(t) {
        return Ok(mxskinny::valid(t - skinny_base(), m, n, k, s.sms));
    }
    let d = make_data(m, n, k);
    let c = &configs()[t as usize];
    Ok(tg::is_valid_config(c, &d)? && split_k_fits(c, &d, s.sms))
}

/// Workspace bytes of tactic `t` for (m, n, k) (the trtllm-gen split-K buffers; 0 for the other backends).
fn tactic_workspace_bytes(t: i32, m: i64, n: i64, k: i64) -> usize {
    if is_cute(t) || is_skinny(t) {
        return 0;
    }
    tg::workspace_size_in_bytes(&configs()[t as usize], &make_data(m, n, k))
}

/// The name of tactic `t` (any id); None for an unknown one.
fn tactic_name(t: i32) -> Option<&'static CStr> {
    if t < 0 {
        None
    } else if is_cute(t) {
        mx107::name(t - num_trtllm())
    } else if is_skinny(t) {
        mxskinny::name(t - skinny_base())
    } else if t < num_trtllm() {
        Some(configs()[t as usize].function_name.as_c_str())
    } else {
        None
    }
}

/// Valid tactics for (m, n, k) reading activation scales in `layout`, or in either layout (any = true: tuning hooks;
/// the caller then builds matching scales).
fn valid_tactics(s: &State, m: i64, n: i64, k: i64, layout: SfLayout, any: bool) -> Result<Vec<i32>, trtllm::Error> {
    let mut pool: Vec<i32> = Vec::new();
    if any || layout == SfLayout::R8c4 {
        pool.extend_from_slice(&s.r8c4);
    }
    if any || layout != SfLayout::R8c4 {
        pool.extend_from_slice(&s.r128c4);
    }
    let mut out = Vec::new();
    for t in pool {
        if tactic_valid(s, t, m, n, k)? {
            out.push(t);
        }
    }
    Ok(out)
}

/// The tactic named `name`: a trtllm-gen kernel, a CuTe DSL or skinny tactic, or the trtllm-gen twin of another
/// arch's kernel name (shipped table and tuning-cache names; crate::trtllm::twin_names).
fn find_by_name(name: &[u8]) -> Option<i32> {
    if let Some(i) = configs().iter().position(|c| c.function_name.as_bytes() == name) {
        return Some(i as i32);
    }
    for i in 0..num_cute() {
        let Some(cute_name) = mx107::name(i) else { break };
        if cute_name.to_bytes() == name {
            return Some(num_trtllm() + i);
        }
    }
    if let Some(i) = (0..mxskinny::count()).find(|&i| mxskinny::name(i).is_some_and(|nm| nm.to_bytes() == name)) {
        return Some(skinny_base() + i);
    }
    configs()
        .iter()
        .position(|c| crate::trtllm::twin_names(c.function_name.as_bytes(), name))
        .map(|i| i as i32)
}

/// The autotuned tactic for (m, n, k): the one of the first grid m >= m, if valid for the shape.
fn tuned_mxfp8(s: &State, m: i64, n: i64, k: i64) -> Result<Option<i32>, trtllm::Error> {
    let Some(v) = s.tuned.get(&(n, k)) else {
        return Ok(None);
    };
    let Some(&(_, t)) = v.get(v.partition_point(|a| a.0 < m)) else {
        return Ok(None);
    };
    Ok(tactic_valid(s, t, m, n, k)?.then_some(t))
}

/// The shipped table's tactic for (m, n, k) ([`shipped::shipped_mxfp8_row`]) in the loaded tables, if valid for the
/// shape.
fn shipped_mxfp8(s: &State, m: i64, n: i64, k: i64) -> Result<Option<i32>, trtllm::Error> {
    let Some(t) = shipped::shipped_mxfp8_row(m, n, k).and_then(|row| find_by_name(row.tactic.as_bytes())) else {
        return Ok(None);
    };
    Ok(tactic_valid(s, t, m, n, k)?.then_some(t))
}

/// A size heuristic over the trtllm-gen kernels for (m, n, k): largest token tile that does not exceed m (least
/// padding waste), then no split-K, then deeper K tiles; the first on ties. None: no trtllm-gen kernel is valid.
fn heuristic_mxfp8(s: &State, m: i64, n: i64, k: i64) -> Result<Option<i32>, trtllm::Error> {
    let mut valid = valid_tactics(s, m, n, k, default_layout(m), false)?;
    valid.retain(|&t| t < num_trtllm());
    let cfgs = configs();
    let score = |t: i32| {
        let o = &cfgs[t as usize].options;
        let tile_n = o.tile_n as i64; // token tile
        let waste = round_up(m, tile_n) - m;
        (
            waste,
            -tile_n,
            o.num_slices_for_split_k,
            -(o.tile_k as i64),
            -(o.use_unroll_loop_2x_for_mma as i64),
        )
    };
    Ok(valid.into_iter().min_by(|&a, &b| score(a).cmp(&score(b))))
}

/// The tactic for (m, n, k), the same three stages as every runtime-loaded set: [`tuned_mxfp8`], [`shipped_mxfp8`],
/// [`heuristic_mxfp8`]. None: no tactic is valid. Pure over the loaded state (no driver calls, no caching). The
/// activation-scale layout the producers write follows the selected tactic.
fn select_mxfp8(s: &State, m: i64, n: i64, k: i64) -> Result<Option<i32>, trtllm::Error> {
    if let Some(t) = tuned_mxfp8(s, m, n, k)? {
        return Ok(Some(t));
    }
    if let Some(t) = shipped_mxfp8(s, m, n, k)? {
        return Ok(Some(t));
    }
    heuristic_mxfp8(s, m, n, k)
}

/// [`select_mxfp8`] behind the per-shape cache (lock held, state loaded).
fn chosen_mxfp8(s: &mut State, m: i64, n: i64, k: i64) -> Result<Option<i32>, trtllm::Error> {
    let key = pack(m, n, k);
    if let Some(&t) = s.chosen.get(&key) {
        return Ok(t);
    }
    let t = select_mxfp8(s, m, n, k)?;
    s.chosen.insert(key, t);
    Ok(t)
}

/// The activation scale layout [`mxfp8`](fn@mxfp8) reads for (m, n, k) (the chosen tactic's), the default layout
/// for m if the tactic tables cannot be loaded or no tactic is valid. Errors of the trtllm-gen option checker (and
/// getCubin) as `op`'s.
pub(crate) fn layout_for(op: &'static str, m: i64, n: i64, k: i64) -> Result<SfLayout> {
    let exc = |e: trtllm::Error| e.into_error(op);
    let mut s = lock();
    if load_locked(&mut s, op).map_err(exc)?.is_err() {
        return Ok(default_layout(m));
    }
    Ok(chosen_mxfp8(&mut s, m, n, k)
        .map_err(exc)?
        .map_or(default_layout(m), tactic_layout))
}

/// Max over the trtllm-gen configs of the workspace for (max(max_m, 1), n, k). Err: the config table is missing.
fn workspace_bytes(op: &'static str, max_m: i64, n: i64, k: i64) -> Result<usize> {
    let cfgs = tg::configs().map_err(|e| e.into_error(op))?;
    let d = make_data(max_m.max(1), n, k);
    Ok(cfgs
        .iter()
        .map(|c| tg::workspace_size_in_bytes(c, &d))
        .max()
        .unwrap_or(0))
}

/// The dimension scalars of every dense MXFP8 entry point: `m` in `min_m..=`[`MXFP8_MAX_M`] (0 for the operations, 1
/// for the hooks: an empty GEMM has no tactic) and [`nk_ok`].
fn check_dims(op: &'static str, min_m: i64, m: i64, n: i64, k: i64) -> Result<()> {
    ensure!(
        (min_m..=MXFP8_MAX_M).contains(&m) && nk_ok(n, k),
        Error::invalid_arg(op, format!("m in {min_m}..={MXFP8_MAX_M}; {}", nk_msg()))
    );
    Ok(())
}

/// The (n, k) of a dense MXFP8 GEMM (also of its weights and tuning shapes).
pub(crate) fn nk_ok(n: i64, k: i64) -> bool {
    n > 0 && n % MXFP8_N_ALIGN == 0 && k > 0 && k % MXFP8_K_ALIGN == 0
}

/// The message of a failed [`nk_ok`].
pub(crate) fn nk_msg() -> String {
    format!("n > 0, n % {MXFP8_N_ALIGN} == 0; k > 0, k % {MXFP8_K_ALIGN} == 0")
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Workspace bytes of [`mxfp8`] enough for every m <= max_m, for the shapes of [`mxfp8`] (0 is a valid answer;
/// workspace may then be null). One workspace may be shared by all GEMMs that run on the same stream. A `Result`
/// (unlike the other size functions) because the answer depends on the loaded trtllm-gen config table:
/// [`Error::Unsupported`] without it.
pub fn mxfp8_workspace_bytes(max_m: i64, n: i64, k: i64) -> Result<usize> {
    workspace_bytes("gemm::mxfp8_workspace_bytes", max_m, n, k)
}

/// MXFP8 dense GEMM `y = bf16(dequant(xq, xsf) dequant(wq, wsf)^T)`, fp32 accumulation. No allocation or
/// synchronization; CUDA-graph capturable after [`super::init`] (without it the first call loads the tactics).
///
/// # Shapes
/// - `y`: `[m, n]` bf16, contiguous (4-byte aligned when a skinny tactic runs)
/// - `xq`, `xsf`: `[m, k]` e4m3 and its ue8m0 scales from [`super::quant_mxfp8`] (or a fused producer) with the same
///   m, n, k (layout: area doc) (when a skinny tactic runs: `xq` 16-byte aligned, `xsf` 4-byte aligned)
/// - `wq`, `wsf`: an `[n, k]` weight of [`super::prepare_mxfp8_weight`] (16-byte aligned when a skinny tactic runs)
/// - `workspace`: `[workspace_bytes]` u8, at least [`mxfp8_workspace_bytes`]`(m, n, k)`
/// - `m` in `0..=`[`MXFP8_MAX_M`]; `n` a positive multiple of [`MXFP8_N_ALIGN`]; `k` a positive multiple of
///   [`MXFP8_K_ALIGN`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn mxfp8(
    y: DevPtr,
    xq: DevPtr,
    xsf: DevPtr,
    wq: DevPtr,
    wsf: DevPtr,
    m: i64,
    n: i64,
    k: i64,
    workspace: DevPtr,
    workspace_bytes: usize,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "gemm::mxfp8";
    mxfp8_impl(
        OP,
        None,
        y,
        xq,
        xsf,
        wq,
        wsf,
        m,
        n,
        k,
        workspace,
        workspace_bytes,
        stream,
    )
}

/// Tuning / testing hook: the tactic ids [`mxfp8_with_tactic`] accepts for (m, n, k), m >= 1, for the shapes of
/// [`mxfp8`] (in either activation-scale layout: [`mxfp8_tactic_act_sf_layout`]).
pub fn mxfp8_tactics(m: i64, n: i64, k: i64) -> Result<Vec<i32>> {
    const OP: &str = "gemm::mxfp8_tactics";
    check_dims(OP, 1, m, n, k)?;
    let mut s = lock();
    load_op(&mut s, OP)?;
    valid_tactics(&s, m, n, k, SfLayout::R8c4, true).map_err(|e| e.into_error(OP))
}

/// Tuning / testing hook: the tactic [`mxfp8`] runs for (m, n, k), m >= 1, for the shapes of [`mxfp8`]; None if no
/// tactic is valid for the shape.
pub fn mxfp8_default_tactic(m: i64, n: i64, k: i64) -> Result<Option<i32>> {
    const OP: &str = "gemm::mxfp8_default_tactic";
    check_dims(OP, 1, m, n, k)?;
    let mut s = lock();
    load_op(&mut s, OP)?;
    chosen_mxfp8(&mut s, m, n, k).map_err(|e| e.into_error(OP))
}

/// Tuning / testing hook: a tactic's name (None for an unknown id).
pub fn mxfp8_tactic_name(tactic: i32) -> Option<&'static CStr> {
    tactic_name(tactic)
}

/// Tuning / testing hook: the activation-scale layout [`super::quant_mxfp8`] writes for (m, n, k), for the shapes of
/// [`mxfp8`].
pub fn mxfp8_act_sf_layout(m: i64, n: i64, k: i64) -> Result<ActSfLayout> {
    layout_for("gemm::mxfp8_act_sf_layout", m, n, k).map(ActSfLayout::from)
}

/// Tuning / testing hook: the activation-scale layout tactic `tactic` reads (the tuning caller builds such scales
/// itself when it differs from [`mxfp8_act_sf_layout`]); None for an unknown id.
pub fn mxfp8_tactic_act_sf_layout(tactic: i32) -> Option<ActSfLayout> {
    (0..num_tactics())
        .contains(&tactic)
        .then(|| tactic_layout(tactic).into())
}

/// Tuning / testing hook: [`mxfp8`] with tactic `tactic` (an id of [`mxfp8_tactics`]: [`Error::InvalidArg`] for an
/// unknown id, [`Error::Unsupported`] for one not valid for the shape).
///
/// # Shapes
/// As [`mxfp8`], with `xsf` in the layout of [`mxfp8_tactic_act_sf_layout`]`(tactic)`.
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn mxfp8_with_tactic(
    tactic: i32,
    y: DevPtr,
    xq: DevPtr,
    xsf: DevPtr,
    wq: DevPtr,
    wsf: DevPtr,
    m: i64,
    n: i64,
    k: i64,
    workspace: DevPtr,
    workspace_bytes: usize,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "gemm::mxfp8_with_tactic";
    mxfp8_impl(
        OP,
        Some(tactic),
        y,
        xq,
        xsf,
        wq,
        wsf,
        m,
        n,
        k,
        workspace,
        workspace_bytes,
        stream,
    )
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// [`mxfp8`] with tactic `forced` (None: the selected one); errors as `op`'s.
///
/// # Safety
/// As [`mxfp8`]: every device array is valid for its shapes in the current context, and `stream` is a valid stream of
/// that context.
#[allow(clippy::too_many_arguments)]
unsafe fn mxfp8_impl(
    op: &'static str,
    forced: Option<i32>,
    y: DevPtr,
    xq: DevPtr,
    xsf: DevPtr,
    wq: DevPtr,
    wsf: DevPtr,
    m: i64,
    n: i64,
    k: i64,
    workspace: DevPtr,
    workspace_bytes: usize,
    stream: Stream,
) -> Result<()> {
    check_dims(op, 0, m, n, k)?;
    if m == 0 {
        return Ok(());
    }
    ensure!(
        !y.is_null() && !xq.is_null() && !xsf.is_null() && !wq.is_null() && !wsf.is_null(),
        Error::invalid_arg(op, "non-null y, xq, xsf, wq, wsf")
    );
    let exc = |e: trtllm::Error| e.into_error(op);
    let mut guard = lock();
    let s = &mut *guard;
    load_op(s, op)?;
    let tactic = match forced {
        None => chosen_mxfp8(s, m, n, k).map_err(exc)?,
        Some(t) => {
            ensure!(
                (0..num_tactics()).contains(&t),
                Error::invalid_arg(op, "tactic: an id of mxfp8_tactics")
            );
            tactic_valid(s, t, m, n, k).map_err(exc)?.then_some(t)
        }
    };
    let tactic = tactic.ok_or_else(|| Error::unsupported(op, "no valid tactic for the shape"))?;
    if is_cute(tactic) {
        let args = Mx107Args {
            y,
            xq,
            xsf,
            wq,
            wsf: natural_wsf(wsf, n, k),
            m,
            n,
            k,
        };
        return mx107::launch(op, tactic - num_trtllm(), &args, stream);
    }
    if is_skinny(tactic) {
        ensure!(
            mxskinny::aligned(y, xq, xsf, wq, wsf),
            Error::invalid_arg(op, mxskinny::ALIGNED_MSG)
        );
        let t = tactic - skinny_base();
        return mxskinny::launch(op, t, y, xq, xsf, wq, wsf, m, n, k, s.sms, stream);
    }
    launch_trtllm(
        op,
        s,
        tactic,
        y,
        xq,
        xsf,
        wq,
        wsf,
        m,
        n,
        k,
        workspace,
        workspace_bytes,
        stream,
    )
}

/// Runs trtllm-gen config `tactic` (lock held, state loaded): the workspace check, then trtllm::gemm::run.
///
/// # Safety
/// As [`mxfp8`]: every device array is valid for its shapes in the current context, and `stream` is a valid stream of
/// that context.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_trtllm(
    op: &'static str,
    s: &mut State,
    tactic: i32,
    y: DevPtr,
    xq: DevPtr,
    xsf: DevPtr,
    wq: DevPtr,
    wsf: DevPtr,
    m: i64,
    n: i64,
    k: i64,
    workspace: DevPtr,
    workspace_bytes: usize,
    stream: Stream,
) -> Result<()> {
    let config = &configs()[tactic as usize];
    let mut d = make_data(m, n, k);
    let need = tg::workspace_size_in_bytes(config, &d);
    ensure!(
        need <= workspace_bytes,
        Error::workspace(op, format!("{need} bytes needed, {workspace_bytes} given"))
    );
    d.input.ptr_a = wq.as_ptr();
    d.input.ptr_sf_a = wsf.as_ptr();
    d.input.ptr_b = xq.as_ptr();
    d.input.ptr_sf_b = xsf.as_ptr();
    d.output.ptr_c = y.as_ptr();
    let sms = s.sms;
    let r = tg::run(
        config,
        workspace.as_ptr(),
        &d,
        stream.as_raw(),
        sms,
        crate::pdl_enabled(),
        Some(&mut s.cache),
    )
    .map_err(|e| e.into_error(op))?;
    // run() returns the launch's CUresult (upstream's codes 1 / 2 for a failed split-K memset / too many split-K
    // tiles; the latter cannot happen past tactic_valid).
    cuda(op, r)
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The tactic name of the shipped row for (m, n, k).
    fn shipped_name(m: i64, n: i64, k: i64) -> Option<&'static str> {
        shipped::shipped_mxfp8_row(m, n, k).map(|row| row.tactic)
    }

    #[test]
    fn mxfp8_shipped_keys_unique() {
        for (i, e) in shipped::MXFP8_SHIPPED.iter().enumerate() {
            assert!(
                shipped::MXFP8_SHIPPED[..i]
                    .iter()
                    .all(|p| (p.n, p.k, p.max_m) != (e.n, e.k, e.max_m)),
                "n {} k {} max_m {}",
                e.n,
                e.k,
                e.max_m
            );
        }
    }
    #[test]
    fn mxfp8_shipped_covers_domain() {
        // Entries of one (n, k) in increasing max_m, so that the first with m <= max_m is the tightest.
        for (i, e) in shipped::MXFP8_SHIPPED.iter().enumerate() {
            let earlier = shipped::MXFP8_SHIPPED[..i].iter().filter(|p| p.n == e.n && p.k == e.k);
            assert!(
                earlier.clone().all(|p| p.max_m < e.max_m),
                "n {} k {} max_m {}",
                e.n,
                e.k,
                e.max_m
            );
            assert!(nk_ok(e.n, e.k) && e.max_m <= MXFP8_MAX_M);
        }
    }

    #[test]
    fn mxfp8_shipped_boundaries() {
        let mut lo = (0, 0, 1);
        for e in shipped::MXFP8_SHIPPED {
            if (lo.0, lo.1) != (e.n, e.k) {
                lo = (e.n, e.k, 1);
            }
            for m in [lo.2, e.max_m] {
                assert_eq!(shipped_name(m, e.n, e.k), Some(e.tactic), "n {} k {} m {m}", e.n, e.k);
            }
            lo.2 = e.max_m + 1;
            let last = shipped::MXFP8_SHIPPED
                .iter()
                .rfind(|p| p.n == e.n && p.k == e.k)
                .unwrap();
            assert_eq!(shipped_name(last.max_m + 1, e.n, e.k), None);
        }
        assert_eq!(shipped_name(1, 256, 256), None);
    }

    #[test]
    fn mxfp8_shipped_reachable() {
        for (i, e) in shipped::MXFP8_SHIPPED.iter().enumerate() {
            let first = shipped::MXFP8_SHIPPED
                .iter()
                .position(|p| p.n == e.n && p.k == e.k && e.max_m <= p.max_m);
            assert_eq!(first, Some(i), "n {} k {} max_m {}", e.n, e.k, e.max_m);
        }
    }

    #[test]
    fn default_layout_bound() {
        assert_eq!(default_layout(R8C4_MAX_M), SfLayout::R8c4);
        assert_eq!(default_layout(R8C4_MAX_M + 1), SfLayout::R128c4);
        assert_eq!(pack(1, 2, 3), 1 | 2 << 16 | 3 << 40);
    }
}
