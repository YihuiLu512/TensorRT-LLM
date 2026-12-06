// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions derived from FlashInfer 0.7.4 csrc/trtllm_fused_moe_kernel_launcher.cu (Fp8BlockScaleLauncher,
// FP4BlockScaleLauncher; https://github.com/flashinfer-ai/flashinfer, Apache-2.0): translated from C++ to Rust and
// modified.

//! The fused routed-expert forward ([`forward`]): routing (FlashInfer's routing kernels or the fused router), the FC1
//! and FC2 batched GEMMs of the trtllm-gen fused-MoE runner and its finalize; the finalize fused with the
//! shared-expert combine and the next layer's norm ([`combine_add_rmsnorm_quant_mxfp8`]); its tactic selection
//! (autotuned, else the shipped table, else FlashInfer's heuristic) and hooks.
//!
//! Kernels: cubins `fimoe/bmm` and `fimoe_*` (`csrc/third_party/flashinfer_moe`; FlashInfer 0.7.4 batched-GEMM pack
//! 8ee50456, whose sm_107a kernels use Rubin's 2x MMA-K; run by the ports `moe/runner.rs`, `moe/fimoe/**`), with the
//! routing of `moe/router.rs` and the combine of `crate::gemm::mxfp8`.

pub(crate) mod autotune; // crate-visible for the ABI assertions (abi.rs)
mod shipped;
mod workspace;

pub use autotune::{forward_autotune, forward_autotune_reset, ForwardTuneShape};
pub use workspace::workspace_bytes;

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::ffi::CStr;
use std::sync::{LazyLock, Mutex, MutexGuard};

use super::router::{self, RouteOut};
use super::runner::{self, MoeRunner};
use super::{fimoe, Mxfp8Out, Quant, MAX_TOKENS, MAX_TOP_K, ROUTER_NUM_EXPERTS};
use crate::common::{cuda, current_device, ensure};
use crate::ffi::*;
use crate::gemm::mxfp8::{self, SfLayout};
use crate::gemm::MOE_COMBINE_MAX_HIDDEN;
use crate::trtllm;
use crate::trtllm::gen::Dtype;
use crate::{DevPtr, Error, Result, Stream, HIDDEN};
use shipped::shipped_forward_row;
use workspace::{fc_workspace, head_layout, logits_from_gemm, make_args, make_layout, Layout, Shape};

// ---- Public types ---------------------------------------------------------------------------------------------------

/// The routing source of a [`forward`]. Routing: p = softmax(fp32(logits)) over the experts, top-k (ties -> lower
/// expert id), w = p_topk / sum(p_topk); the same selection and weights on every path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteSrc {
    /// Router logits `[num_tokens, num_experts]` bf16: FlashInfer's fused routing kernel; above
    /// [`ROUTER_FUSED_MAX_TOKENS`](super::ROUTER_FUSED_MAX_TOKENS) with the fused router's shape
    /// ([`ROUTER_NUM_EXPERTS`] experts, `hidden` a multiple of [`HIDDEN`]) q36k's two-kernel routing (top-k +
    /// MXFP8 of x + permutation).
    Logits(DevPtr),
    /// The router weight `[num_experts, hidden]` bf16: logits = bf16(x @ gate^T) (fp32 accumulation), then routed as
    /// [`Logits`](Self::Logits). Up to `ROUTER_FUSED_MAX_TOKENS` with the fused router's shape one kernel does the
    /// router GEMM, top-k, softmax and the MXFP8 quantization of x ([`super::router_topk`]) and feeds a permutation
    /// kernel (for at most [`HIST_MAX_TOKENS`](super::HIST_MAX_TOKENS) tokens and `hidden` = `HIDDEN` the router
    /// kernel builds the permutation itself, one launch less; same output bits); above that the router GEMM
    /// [`crate::gemm::bf16()`] (logits inside the workspace; `num_experts` and `hidden` multiples of 8), then as
    /// `Logits`.
    Gate(DevPtr),
    /// Precomputed top-k: `ids` `[num_tokens, top_k]` i32, `weights` `[num_tokens, top_k]` f32. Needs `out`.
    TopK { ids: DevPtr, weights: DevPtr },
    /// As [`Gate`](Self::Gate) with the shared expert folded in as one more expert of every token (the routing
    /// appends it to every token's list): the weights hold it at index `num_experts` (area doc); each token runs its
    /// `top_k` routed experts and the shared one through FC1 / FC2. No finalize (`out` None):
    /// [`combine_add_rmsnorm_quant_mxfp8`] (`shared` None) weights the shared FC2 row by its sigmoid gate. Only the
    /// fused router's shape ([`Error::Unsupported`] otherwise). `hist` (optional): the layer's expert history (area
    /// doc), written by calls of at most `HIST_MAX_TOKENS` tokens (larger ones leave it unchanged) for
    /// [`super::prefetch_hist`].
    GateShared { gate: DevPtr, hist: Option<DevPtr> },
}

/// Arguments of [`forward`] / [`forward_with_tactic`].
#[derive(Clone, Copy, Debug)]
pub struct ForwardArgs {
    pub out: Option<DevPtr>,
    pub x: DevPtr,
    pub route: RouteSrc,
    pub w13: DevPtr,
    pub w13_sf: DevPtr,
    pub w2: DevPtr,
    pub w2_sf: DevPtr,
    pub num_tokens: i64,
    pub num_experts: i64,
    pub top_k: i64,
    pub hidden: i64,
    pub inter: i64,
    pub quant: Quant,
    pub workspace: DevPtr,
    pub workspace_bytes: usize,
}

/// Arguments of [`combine_add_rmsnorm_quant_mxfp8`].
#[derive(Clone, Copy, Debug)]
pub struct CombineAddRmsnormQuantMxfp8Args {
    pub xq: Option<Mxfp8Out>,
    pub y: Option<DevPtr>,
    pub residual: DevPtr,
    pub shared: Option<DevPtr>,
    pub x: DevPtr,
    pub w_gate: DevPtr,
    pub w_norm: DevPtr,
    pub num_tokens: i64,
    pub num_experts: i64,
    pub top_k: i64,
    pub hidden: i64,
    pub inter: i64,
    pub n_next: i64,
    pub eps: f32,
    pub workspace: DevPtr,
    pub workspace_bytes: usize,
}

/// A tactic of [`forward`]: the token tile and the index of a config of that tile's fused-MoE runner (a pair of FC1 /
/// FC2 batched-GEMM kernels) for the weight format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ForwardTactic {
    pub tile: i32,
    pub cfg: i32,
}

/// The batched GEMM of a [`ForwardTactic`]: FC1 (gate/up projection) or FC2 (down projection).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Fc {
    Fc1 = 1,
    Fc2 = 2,
}

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// Token tiles of the fused-MoE runners.
const TILES: [i32; 6] = [8, 16, 32, 64, 128, 256];

/// A forward's selection key in [`State::chosen`]: (format, num_tokens, num_experts, top_k, hidden, inter).
type ChosenKey = (Quant, i64, i64, i64, i64, i64);
/// A tuned table's key in [`State::tuned`]: (format, num_experts, top_k, hidden, inter).
type TunedKey = (Quant, i64, i64, i64, i64);

/// An autotuned tactic, valid from `num_tokens` to the next tuned grid point.
#[derive(Clone, Copy)]
struct Tuned {
    num_tokens: i64,
    tactic: ForwardTactic,
}

/// Process-wide state: the fused-MoE runners per (format, tile), cached selections, autotuned tactics.
#[derive(Default)]
struct State {
    loaded: bool,
    runners: BTreeMap<(Quant, i32), MoeRunner>,
    chosen: HashMap<ChosenKey, ForwardTactic>,
    tuned: BTreeMap<TunedKey, Vec<Tuned>>,
}

fn state() -> MutexGuard<'static, State> {
    static S: LazyLock<Mutex<State>> = LazyLock::new(|| Mutex::new(State::default()));
    crate::common::lock(&S)
}

/// Constructs the fused-MoE runner of every (format, tile) not yet built (FusedMoeLauncher::prepare_moe_runner's
/// MxE4m3 x {MxE4m3, MxE2m1}).
fn build_runners(s: &mut State) -> std::result::Result<(), trtllm::Error> {
    for quant in [Quant::Mxfp8, Quant::Mxfp4] {
        for tile in TILES {
            if let Entry::Vacant(e) = s.runners.entry((quant, tile)) {
                let weights = match quant {
                    Quant::Mxfp4 => Dtype::MxE2m1,
                    Quant::Mxfp8 => Dtype::MxE4m3,
                };
                e.insert(MoeRunner::new(Dtype::MxE4m3, weights, tile)?);
            }
        }
    }
    Ok(())
}

/// The fused-MoE runner of format `quant` and token tile `tile` ([`build_runners`]).
fn runner(s: &State, quant: Quant, tile: i32) -> std::result::Result<&MoeRunner, trtllm::Error> {
    s.runners
        .get(&(quant, tile))
        .ok_or_else(|| trtllm::Error::new(format!("no fused-MoE runner for tile {tile}")))
}

/// Loads the batched-GEMM cubins and constructs every runner (once).
fn init_locked(s: &mut State, op: &'static str) -> Result<()> {
    if s.loaded {
        return Ok(());
    }
    let dev = current_device().map_err(|r| Error::cuda(op, r))?;
    let (mut major, mut minor) = (0, 0);
    unsafe {
        cuDeviceGetAttribute(&mut major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        cuDeviceGetAttribute(&mut minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    }
    let b = crate::BUNDLE_SM;
    ensure!(
        major * 10 + minor == b,
        Error::unsupported(
            op,
            format!("the MoE kernels need compute capability {}.{}", b / 10, b % 10)
        )
    );
    cuda(op, crate::trtllm::bmm::preload())?;
    build_runners(s).map_err(|e| e.into_error(op))?;
    s.loaded = true;
    Ok(())
}

/// [`super::init`]'s part: loads the batched-GEMM cubins (once).
pub(super) fn load(op: &'static str) -> Result<()> {
    init_locked(&mut state(), op)
}

/// FlashInfer's tile heuristic: the smallest tile from 8 (doubling, at most 256) that holds the average tokens per
/// expert.
fn heuristic_tile(sh: &Shape, num_tokens: i64) -> i32 {
    let avg = num_tokens as f64 * sh.top_k as f64 / sh.num_experts as f64;
    let mut tile = 8;
    while f64::from(tile) < avg && tile < 256 {
        tile *= 2;
    }
    tile
}

/// The name of batched-GEMM kernel `idx` ("" past the table).
fn bmm_name(idx: i64) -> &'static str {
    crate::trtllm::bmm::kernel_name(idx).to_str().unwrap_or("")
}

/// The valid configs of the `quant` / `tile` runner for kernel shape `sh` over `num_tokens`, in index order.
fn valid_configs(
    s: &State,
    quant: Quant,
    tile: i32,
    sh: &Shape,
    num_tokens: i64,
) -> std::result::Result<Vec<i64>, trtllm::Error> {
    let (k, h, i, e) = (
        sh.top_k as i32,
        sh.hidden as i32,
        sh.inter as i32,
        sh.num_experts as i32,
    );
    Ok(runner(s, quant, tile)?.get_valid_config_indices(k, h, i, e, num_tokens as i32))
}

/// FlashInfer's default config of the `quant` / `tile` runner for kernel shape `sh` over `num_tokens`.
fn default_config(
    s: &State,
    quant: Quant,
    tile: i32,
    sh: &Shape,
    num_tokens: i64,
) -> std::result::Result<i64, trtllm::Error> {
    let (k, h, i, e) = (
        sh.top_k as i32,
        sh.hidden as i32,
        sh.inter as i32,
        sh.num_experts as i32,
    );
    runner(s, quant, tile)?.get_default_valid_config_index(k, h, i, e, num_tokens as i32)
}

/// The shipped stage: [`shipped_forward_row`]'s row as a config of its tile (its FC1 / FC2 kernels by exact name,
/// then by arch twin, crate::trtllm::twin_names, of the table's sm_107a names); None without a row or a matching
/// config.
fn shipped_forward(
    s: &State,
    sh: &Shape,
    num_tokens: i64,
) -> std::result::Result<Option<ForwardTactic>, trtllm::Error> {
    let Some(row) = shipped_forward_row(sh, num_tokens) else {
        return Ok(None);
    };
    let twin = |n: &str, m: &str| crate::trtllm::twin_names(n.as_bytes(), m.as_bytes());
    for exact in [true, false] {
        for c in valid_configs(s, sh.quant, row.tile, sh, num_tokens)? {
            let comp = runner(s, sh.quant, row.tile)?.get_config_components(c)?;
            let (n1, n2) = (bmm_name(comp.gemm1_config), bmm_name(comp.gemm2_config));
            let hit = if exact {
                n1 == row.fc1 && n2 == row.fc2
            } else {
                twin(n1, row.fc1) && twin(n2, row.fc2)
            };
            if hit {
                return Ok(Some(ForwardTactic {
                    tile: row.tile,
                    cfg: c as i32,
                }));
            }
        }
    }
    Ok(None)
}

/// The tuned stage: the autotuned tactic of the nearest tuned `num_tokens` (the nearer neighbour first, then the
/// other; a tactic invalid for the call is skipped); None without tuned tactics for the shape or above the largest
/// tuned point.
fn tuned_forward(s: &State, sh: &Shape, num_tokens: i64) -> std::result::Result<Option<ForwardTactic>, trtllm::Error> {
    let key = (sh.quant, sh.num_experts, sh.top_k, sh.hidden, sh.inter);
    let Some(v) = s.tuned.get(&key) else {
        return Ok(None);
    };
    let hi = v.partition_point(|a| a.num_tokens < num_tokens);
    if hi == v.len() {
        return Ok(None);
    }
    let (mut hi, mut lo) = (hi, hi.saturating_sub(1));
    if num_tokens - v[lo].num_tokens < v[hi].num_tokens - num_tokens {
        std::mem::swap(&mut lo, &mut hi);
    }
    let (k, h, i, e) = (
        sh.top_k as i32,
        sh.hidden as i32,
        sh.inter as i32,
        sh.num_experts as i32,
    );
    for p in [v[hi], v[lo]] {
        let cfg = i64::from(p.tactic.cfg);
        if runner(s, sh.quant, p.tactic.tile)?.is_valid_config_index(cfg, k, h, i, e, num_tokens as i32) {
            return Ok(Some(p.tactic));
        }
    }
    Ok(None)
}

/// The heuristic stage: FlashInfer's tile ([`heuristic_tile`]) with its default config.
fn heuristic_forward(
    s: &State,
    sh: &Shape,
    num_tokens: i64,
) -> std::result::Result<Option<ForwardTactic>, trtllm::Error> {
    let tile = heuristic_tile(sh, num_tokens);
    let cfg = default_config(s, sh.quant, tile, sh, num_tokens)? as i32;
    Ok(Some(ForwardTactic { tile, cfg }))
}

/// The shipped stage, else the heuristic stage: the autotuner's baseline.
fn untuned_forward(
    s: &State,
    sh: &Shape,
    num_tokens: i64,
) -> std::result::Result<Option<ForwardTactic>, trtllm::Error> {
    match shipped_forward(s, sh, num_tokens)? {
        Some(tactic) => Ok(Some(tactic)),
        None => heuristic_forward(s, sh, num_tokens),
    }
}

/// The forward's tactic for the call: [`tuned_forward`], else [`shipped_forward`], else [`heuristic_forward`]. Pure
/// over the loaded state (no driver calls, no caching).
fn select_forward(s: &State, sh: &Shape, num_tokens: i64) -> std::result::Result<Option<ForwardTactic>, trtllm::Error> {
    match tuned_forward(s, sh, num_tokens)? {
        Some(tactic) => Ok(Some(tactic)),
        None => untuned_forward(s, sh, num_tokens),
    }
}

/// [`select_forward`] behind the per-shape cache [`State::chosen`] (lock held, state loaded).
fn chosen_forward(
    s: &mut State,
    sh: &Shape,
    num_tokens: i64,
) -> std::result::Result<Option<ForwardTactic>, trtllm::Error> {
    let key = (sh.quant, num_tokens, sh.num_experts, sh.top_k, sh.hidden, sh.inter);
    if let Some(&tactic) = s.chosen.get(&key) {
        return Ok(Some(tactic));
    }
    let tactic = select_forward(s, sh, num_tokens)?;
    if let Some(tactic) = tactic {
        s.chosen.insert(key, tactic);
    }
    Ok(tactic)
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// The routed experts: `out = sum_j w[t, j] * FC2(e[t, j], silu(FC1_gate(x[t])) * FC1_up(x[t]))` over the routing of
/// `route` (module doc), on the selected tactic (autotuned, else shipped, else FlashInfer's heuristic). With `out`
/// None the final weighted sum is skipped and the per-expert FC2 rows stay in the workspace for
/// [`combine_add_rmsnorm_quant_mxfp8`] (call it before the workspace is reused).
///
/// # Shapes
/// - `out`: `[num_tokens, hidden]` bf16 (overwritten)
/// - `x`: `[num_tokens, hidden]` bf16
/// - `route`: as [`RouteSrc`]
/// - `w13`, `w13_sf`, `w2`, `w2_sf`: prepared in format `quant` for `num_experts` experts (+ 1 with
///   [`RouteSrc::GateShared`]; layouts: area doc)
/// - `workspace`: `[workspace_bytes]` u8 ([`workspace_bytes`]), 16-byte aligned on the fused router's two-kernel
///   paths
/// - `num_tokens` in `0..=`[`MAX_TOKENS`]; `num_experts`, `top_k`, `hidden`, `inter` bounded as the area doc says
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn forward(args: &ForwardArgs, stream: Stream) -> Result<()> {
    const OP: &str = "moe::forward";
    forward_impl(OP, args, None, stream)
}

/// [`forward`] on a given tactic (a valid config of its tile for the shape and `num_tokens`, else
/// [`Error::InvalidArg`] / [`Error::Unsupported`]; with [`RouteSrc::GateShared`] an invalid config falls back to the
/// tile's default config).
///
/// # Shapes
/// As [`forward`].
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn forward_with_tactic(tactic: ForwardTactic, args: &ForwardArgs, stream: Stream) -> Result<()> {
    const OP: &str = "moe::forward_with_tactic";
    forward_impl(OP, args, Some(tactic), stream)
}

/// The MoE finalize fused with the shared-expert combine, the next residual add and Gemma RMSNorm, and the MXFP8
/// quantization of the normalized row for the next layer's GEMM, reading the workspace of the preceding [`forward`]
/// (`out` None, same `num_tokens` and shape, either weight format):
///
/// ```text
/// routed[t] = bf16( sum_j w[t,j] * FC2_row(t, j) )                 (trtllm finalize, fp32 sum)
/// g = bf16(dot(x[t], w_gate));  s = routed[t] + sigmoid(g) * shared[t] + residual[t]  (fp32)
/// residual[t] = bf16(s);  y[t] = bf16(norm(s) * (1 + w_norm))
/// (xq, xsf) = MXFP8(y) laid out for gemm::mxfp8(m = num_tokens, n = n_next, k = hidden)
/// ```
///
/// = [`forward`] (`out`) + misc::shared_combine_add_rmsnorm + gemm::quant_mxfp8 in one kernel. `y` None: quantized
/// output only; `xq` None: bf16 output only (`n_next` ignored); at least one of them. `shared` None after a
/// [`RouteSrc::GateShared`] forward: `shared[t]` is the shared expert's FC2 row of that call.
///
/// # Shapes
/// - `xq.xq`: `[num_tokens, hidden]` e4m3, `xq.xsf`: ue8m0 in the dense MXFP8 GEMM's activation layout for
///   (`num_tokens`, `n_next`, `hidden`)
/// - `y`, `residual` (in place), `shared`, `x`: `[num_tokens, hidden]` bf16
/// - `w_gate`, `w_norm`: `[hidden]` bf16
/// - `workspace`: the preceding forward's, `[workspace_bytes]` u8
/// - `num_tokens` in `0..=`[`MAX_TOKENS`]; `num_experts`, `top_k`, `inter` as [`forward`]; `hidden` as [`forward`]
///   and `<=` [`MOE_COMBINE_MAX_HIDDEN`]; `n_next >= 1` with `xq`
/// - every array 16-byte aligned
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn combine_add_rmsnorm_quant_mxfp8(args: &CombineAddRmsnormQuantMxfp8Args, stream: Stream) -> Result<()> {
    const OP: &str = "moe::combine_add_rmsnorm_quant_mxfp8";
    let a = args;
    let (t, h) = (a.num_tokens, a.hidden);
    let sh = Shape {
        fold_shared: a.shared.is_none(),
        ..Shape::new(a.num_experts, a.top_k, h, a.inter, Quant::Mxfp8)
    };
    let shared = DevPtr::from(a.shared);
    let y = DevPtr::from(a.y);
    sh.check(OP)?;
    ensure!(
        (0..=MAX_TOKENS).contains(&t) && h <= MOE_COMBINE_MAX_HIDDEN,
        Error::invalid_arg(
            OP,
            format!("num_tokens in 0..={MAX_TOKENS}, hidden <= {MOE_COMBINE_MAX_HIDDEN}")
        )
    );
    if t == 0 {
        return Ok(());
    }
    ensure!(
        !a.residual.is_null() && !a.x.is_null() && !a.w_gate.is_null() && !a.w_norm.is_null() && !a.workspace.is_null(),
        Error::invalid_arg(OP, "residual, x, w_gate, w_norm and workspace are required")
    );
    ensure!(
        a.xq.is_some() || !y.is_null(),
        Error::invalid_arg(OP, "neither xq nor y")
    );
    ensure!(
        a.xq.is_none_or(|q| !q.xsf.is_null() && a.n_next >= 1),
        Error::invalid_arg(OP, "xq needs its scales and n_next >= 1")
    );
    ensure!(
        [a.residual, shared, a.x, a.w_gate, a.w_norm, y]
            .iter()
            .all(|p| p.is_aligned(16))
            && a.xq.is_none_or(|q| q.xq.is_aligned(16)),
        Error::invalid_arg(OP, "pointers 16-byte aligned")
    );
    let mut l = Layout::default();
    let mut off = 0i64;
    head_layout(&mut l, &sh.kernel(), t, &mut off);
    ensure!(
        off as u64 <= a.workspace_bytes as u64,
        Error::workspace(OP, format!("{off} bytes needed"))
    );
    let src = mxfp8::MoeCombineSrc {
        fc2: a.workspace.add(l.g2 as usize),
        exp2perm: a.workspace.add(l.exp2perm as usize),
        expw: a.workspace.add(l.expw as usize),
        top_k: a.top_k as u32,
        shared,
        x: a.x,
        w_gate: a.w_gate,
    };
    let layout = match a.xq {
        None => SfLayout::Linear,
        Some(_) => mxfp8::layout_for(OP, t, a.n_next, h)?,
    };
    let q = a.xq.unwrap_or_default();
    mxfp8::moe_combine_add_rmsnorm_quant(
        OP, q.xq, q.xsf, y, a.residual, &src, a.w_norm, a.eps, t, h, layout, stream,
    )
}

/// The valid tactics of [`forward`] for the shapes of [`forward`] (`num_tokens >= 1`): every tile, each tile's
/// configs in index order. Loads the kernels ([`super::init`]).
pub fn forward_tactics(
    num_tokens: i64,
    num_experts: i64,
    top_k: i64,
    hidden: i64,
    inter: i64,
    quant: Quant,
) -> Result<Vec<ForwardTactic>> {
    const OP: &str = "moe::forward_tactics";
    let sh = Shape::new(num_experts, top_k, hidden, inter, quant);
    sh.check(OP)?;
    ensure!(num_tokens >= 1, Error::invalid_arg(OP, "num_tokens >= 1"));
    let mut guard = state();
    let s = &mut *guard;
    init_locked(s, OP)?;
    let mut v = Vec::new();
    for tile in TILES {
        for c in valid_configs(s, quant, tile, &sh, num_tokens).map_err(|e| e.into_error(OP))? {
            v.push(ForwardTactic { tile, cfg: c as i32 });
        }
    }
    Ok(v)
}

/// The tactic [`forward`] runs for the shapes of [`forward`] (`num_tokens >= 1`): autotuned, else the shipped table,
/// else FlashInfer's heuristic. Loads the kernels ([`super::init`]).
pub fn forward_default_tactic(
    num_tokens: i64,
    num_experts: i64,
    top_k: i64,
    hidden: i64,
    inter: i64,
    quant: Quant,
) -> Result<Option<ForwardTactic>> {
    const OP: &str = "moe::forward_default_tactic";
    let sh = Shape::new(num_experts, top_k, hidden, inter, quant);
    sh.check(OP)?;
    ensure!(num_tokens >= 1, Error::invalid_arg(OP, "num_tokens >= 1"));
    let mut guard = state();
    let s = &mut *guard;
    init_locked(s, OP)?;
    chosen_forward(s, &sh, num_tokens).map_err(|e| e.into_error(OP))
}

/// The name of the FC1 or FC2 batched-GEMM kernel of `tactic` for weight format `quant`; None for an invalid tactic.
pub fn forward_tactic_name(tactic: ForwardTactic, fc: Fc, quant: Quant) -> Option<&'static CStr> {
    let mut guard = state();
    let s = &mut *guard;
    if !TILES.contains(&tactic.tile) {
        return None;
    }
    build_runners(s).ok()?;
    let comp = runner(s, quant, tactic.tile)
        .and_then(|r| r.get_config_components(i64::from(tactic.cfg)))
        .ok()?;
    Some(crate::trtllm::bmm::kernel_name(match fc {
        Fc::Fc1 => comp.gemm1_config,
        Fc::Fc2 => comp.gemm2_config,
    }))
}

/// [`forward`] / [`forward_with_tactic`] (and the tuner's timed calls): `tactic` None = the selected one.
///
/// # Safety
/// As [`forward`]: every device array is valid for its shapes in the current context, and `stream` is a valid stream
/// of that context.
unsafe fn forward_impl(op: &'static str, a: &ForwardArgs, tactic: Option<ForwardTactic>, stream: Stream) -> Result<()> {
    let exc = |e: trtllm::Error| e.into_error(op);
    let (gate, logits_src, topk_ids, topk_weights, hist, fold_shared) = match a.route {
        RouteSrc::Logits(p) => (None, Some(p), DevPtr::NULL, DevPtr::NULL, None, false),
        RouteSrc::Gate(g) => (Some(g), None, DevPtr::NULL, DevPtr::NULL, None, false),
        RouteSrc::TopK { ids, weights } => (None, None, ids, weights, None, false),
        RouteSrc::GateShared { gate, hist } => (Some(gate), None, DevPtr::NULL, DevPtr::NULL, hist, true),
    };
    let sh = Shape {
        fold_shared,
        ..Shape::new(a.num_experts, a.top_k, a.hidden, a.inter, a.quant)
    };
    let (t, e, k, h) = (a.num_tokens, a.num_experts, a.top_k, a.hidden);
    let out = DevPtr::from(a.out);
    sh.check(op)?;
    ensure!(
        (0..=MAX_TOKENS).contains(&t),
        Error::invalid_arg(op, format!("num_tokens in 0..={MAX_TOKENS}"))
    );
    ensure!(
        !fold_shared || router::fused_router_ok(e, k, h),
        Error::unsupported(
            op,
            format!(
                "the folded shared expert needs num_experts {ROUTER_NUM_EXPERTS}, hidden a multiple of \
                 {HIDDEN}, top_k <= {MAX_TOP_K}"
            )
        )
    );
    ensure!(
        tactic.is_none_or(|x| x.tile >= 0 && x.cfg >= 0),
        Error::invalid_arg(op, "negative tactic")
    );
    if t == 0 {
        return Ok(());
    }
    ensure!(
        !a.x.is_null() && !a.w13.is_null() && !a.w13_sf.is_null() && !a.w2.is_null() && !a.w2_sf.is_null(),
        Error::invalid_arg(op, "x and the expert weights are required")
    );
    ensure!(
        gate.is_none_or(|g| !g.is_null()),
        Error::invalid_arg(op, "gate is required")
    );
    ensure!(
        logits_src.is_none_or(|p| !p.is_null()),
        Error::invalid_arg(op, "the router logits are required")
    );
    if let RouteSrc::TopK { ids, weights } = a.route {
        ensure!(
            !ids.is_null() && !weights.is_null(),
            Error::invalid_arg(op, "topk ids and weights are required")
        );
        ensure!(!out.is_null(), Error::invalid_arg(op, "out is required with topk ids"));
    }
    ensure!(
        !fold_shared || out.is_null(),
        Error::invalid_arg(op, "the folded shared expert has no out (no finalize)")
    );
    let gate = DevPtr::from(gate);
    let fused_shape = router::fused_router_ok(e, k, h);
    let router_gemm = !gate.is_null() && (logits_from_gemm(t) || !fused_shape);
    let fused_router = !gate.is_null() && !router_gemm;
    let route_one_cluster = fused_router && router::router_route_ok(t, e, k, h);
    // Fused-router calls above router_route's tokens: router_topk with the permutation outputs, then route_permute
    // (grid over the token tiles). It replaced router_topk + FlashInfer's single-cluster routing kernel (8 CTAs):
    // bitwise the same routing, and VR200 decode steps of 32-48 decoders ran 1.1-1.5% faster.
    let permute = fused_router && !route_one_cluster;
    ensure!(
        !permute || router::router_permute_ok(t, e, k, h),
        Error::unsupported(op, "no permutation kernel for this num_tokens")
    );
    let logits_path = (router_gemm || logits_src.is_some()) && fused_shape;
    let route_from_logits = logits_path && logits_from_gemm(t);
    let ks = sh.kernel();
    let mut guard = state();
    let s = &mut *guard;
    init_locked(s, op)?;
    let tactic = match tactic {
        Some(x) => x,
        None => chosen_forward(s, &sh, t)
            .map_err(exc)?
            .ok_or_else(|| Error::unsupported(op, "no tactic for this shape and num_tokens"))?,
    };
    let tile = tactic.tile;
    ensure!(
        TILES.contains(&tile),
        Error::invalid_arg(op, format!("tile not one of {TILES:?}"))
    );
    let mut cfg = i64::from(tactic.cfg);
    let r = runner(s, a.quant, tile).map_err(exc)?;
    let (kk, kh, ki, ke) = (
        ks.top_k as i32,
        ks.hidden as i32,
        ks.inter as i32,
        ks.num_experts as i32,
    );
    if !r.is_valid_config_index(cfg, kk, kh, ki, ke, t as i32) {
        ensure!(
            fold_shared,
            Error::unsupported(op, "the tactic's config is not valid for this shape and num_tokens")
        );
        cfg = r
            .get_default_valid_config_index(kk, kh, ki, ke, t as i32)
            .map_err(exc)?;
    }
    let (ws1, ws2) = fc_workspace(r, &ks, t, cfg).map_err(exc)?;
    let l: Layout = make_layout(&ks, t, tile, ws1, ws2, router_gemm);
    ensure!(
        l.total as u64 <= a.workspace_bytes as u64 && !a.workspace.is_null(),
        Error::workspace(op, format!("{} bytes needed", l.total))
    );
    // The two-kernel routings' tile histogram (in the workspace) is read as uint4.
    ensure!(
        !(permute || route_from_logits) || a.workspace.is_aligned(16),
        Error::invalid_arg(op, "workspace 16-byte aligned")
    );
    let at = |off: i64| a.workspace.add(off as usize);
    let pdl = crate::pdl_enabled();
    let raw = stream.as_raw();
    let ws_weights = !matches!(a.route, RouteSrc::TopK { .. });
    let expw = if ws_weights { at(l.expw) } else { topk_weights };
    let o = RouteOut {
        packed: at(l.packed),
        xq: at(l.xq),
        xsf: at(l.xsf),
        expw: at(l.expw),
        exp2perm: at(l.exp2perm),
        perm2tok: at(l.perm2tok),
        cta_batch: at(l.cta_batch),
        cta_limit: at(l.cta_limit),
        total_padded: at(l.total_padded),
        non_exiting: at(l.non_exiting),
    };
    if route_one_cluster {
        router::router_route(op, &o, hist, a.x, gate, t, k, tile, fold_shared, stream)?;
    } else {
        let mut logits = DevPtr::from(logits_src);
        if router_gemm {
            crate::gemm::bf16(at(l.logits), e, a.x, h, gate, t, e, h, stream)?;
            logits = at(l.logits);
        }
        if permute {
            router::router_permute(op, &o, at(l.tile_hist), a.x, gate, t, k, h, tile, fold_shared, stream)?;
        } else if route_from_logits {
            router::route_logits(op, &o, at(l.tile_hist), logits, a.x, t, k, h, tile, fold_shared, stream)?;
        } else {
            mxfp8::quantize(op, at(l.xq), at(l.xsf), a.x, h, t, h, SfLayout::Linear, stream)?;
            fimoe::routing::run(&fimoe::routing::RunArgs {
                tile_tokens_dim: tile,
                routing_logits: logits.as_ptr(),
                routing_bias: std::ptr::null_mut(),
                num_tokens: t as i32,
                num_experts: e as i32,
                top_k: k as i32,
                num_fused_shared_expert: 0,
                n_group: 0,
                topk_group: 0,
                local_expert_offset: 0,
                local_num_experts: e as i32,
                routed_scaling_factor: 1.0,
                routing_expert_indexes: at(l.packed).as_ptr(),
                expert_count_histogram: at(l.hist).as_ptr(),
                permuted_idx_size: at(l.total_padded).as_ptr(),
                expanded_idx_to_permuted_idx: at(l.exp2perm).as_ptr(),
                permuted_idx_to_expanded_idx: std::ptr::null_mut(),
                permuted_idx_to_token_idx: at(l.perm2tok).as_ptr(),
                expert_ids: topk_ids.as_ptr(),
                expert_weights: expw.as_ptr(),
                num_tokens_per_expert: at(l.tok_per_exp).as_ptr(),
                cta_idx_xy_to_batch_idx: at(l.cta_batch).as_ptr(),
                cta_idx_xy_to_mn_limit: at(l.cta_limit).as_ptr(),
                num_non_exiting_ctas: at(l.non_exiting).as_ptr(),
                dtype_elt: Dtype::E4m3,
                dtype_bias: Dtype::Bfloat16,
                use_routing_scales_on_input: false,
                use_deep_seek_fp8: false,
                routing_method_type: fimoe::routing::RoutingMethodType::RenormalizeNaive,
                stream: raw,
                dtype_logits: Dtype::Bfloat16,
                norm_topk_prob: true,
                routing_replay_out: std::ptr::null_mut(),
                enable_pdl: pdl,
            })
            .map_err(exc)?;
        }
    }

    let mut args = make_args(&ks, t);
    args.hidden_states = at(l.xq).as_ptr();
    args.hidden_states_scale = at(l.xsf).as_ptr();
    args.gemm1_weights = a.w13.as_ptr();
    args.gemm1_weights_scale = a.w13_sf.as_ptr();
    args.gemm2_weights = a.w2.as_ptr();
    args.gemm2_weights_scale = a.w2_sf.as_ptr();
    args.dtype_exp_w = if ws_weights { Dtype::Bfloat16 } else { Dtype::Fp32 };
    args.output = out.as_ptr();
    args.do_finalize = !out.is_null();

    let w = runner::MoeWorkspace {
        routing_expert_indexes: at(l.packed).as_ptr(),
        total_num_padded_tokens: at(l.total_padded).as_ptr(),
        permuted_idx_size: at(l.total_padded).as_ptr(),
        total_max_padded_tokens: l.max_padded as i32,
        proj_up_tile_n: tile,
        expanded_idx_to_permuted_idx: at(l.exp2perm).as_ptr(),
        permuted_idx_to_token_idx: at(l.perm2tok).as_ptr(),
        expert_weights: expw.as_ptr(),
        cta_idx_xy_to_batch_idx: at(l.cta_batch).as_ptr(),
        cta_idx_xy_to_mn_limit: at(l.cta_limit).as_ptr(),
        num_non_exiting_ctas: at(l.non_exiting).as_ptr(),
        gemm1_output: at(l.g1).as_ptr(),
        gemm1_output_scale: at(l.g1_sf).as_ptr(),
        gemm2_output: at(l.g2).as_ptr(),
        bmm1_workspace: if ws1 != 0 {
            at(l.ws1).as_ptr()
        } else {
            std::ptr::null_mut()
        },
        bmm2_workspace: if ws2 != 0 {
            at(l.ws2).as_ptr()
        } else {
            std::ptr::null_mut()
        },
    };
    r.run(&args, &w, current_device().unwrap_or(0), raw, cfg, pdl)
        .map_err(exc)
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// FlashInfer's heuristic: the smallest power-of-two tile in 8..=256 holding num_tokens * top_k / num_experts.
    #[test]
    fn heuristic_tiles() {
        let sh = Shape::new(256, 8, 2048, 512, Quant::Mxfp8);
        for (t, tile) in [(1, 8), (256, 8), (257, 16), (1024, 32), (8192, 256), (MAX_TOKENS, 256)] {
            assert_eq!(heuristic_tile(&sh, t), tile, "t = {t}");
        }
    }
}
