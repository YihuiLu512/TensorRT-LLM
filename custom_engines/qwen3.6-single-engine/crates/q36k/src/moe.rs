// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions derived from FlashInfer 0.7.4 csrc/trtllm_fused_moe_kernel_launcher.cu (Fp8BlockScaleLauncher,
// FP4BlockScaleLauncher; https://github.com/flashinfer-ai/flashinfer, Apache-2.0): translated from C++ to Rust and
// modified.

//! Routed-expert MoE: the fused routed-expert forward, its fused router, standalone routing and expert weight
//! preparation.
//!
//! ```text
//! out[t, :] = sum_{j<top_k} w[t,j] * W2[e[t,j]] @ (silu(Wg[e[t,j]] @ x[t]) * (Wu[e[t,j]] @ x[t]))
//! ```
//!
//! Kernels:
//! - family `moe/forward.rs`: cubins `fimoe/bmm` and `fimoe_*` (`csrc/third_party/flashinfer_moe`): [`forward()`],
//!   [`forward_with_tactic`]
//! - family `moe/router.rs`: cubin `moe_router` (`csrc/moe/router.cu`): [`router_topk`]
//! - family `moe/mxfp4.rs`: cubin `moe_mxfp4` (`csrc/moe/mxfp4_prep.cu`): [`prepare_w13`], [`prepare_w2`]
//! - family `moe.rs`: cubin `moe` (`csrc/moe/moe.cu`): [`route`], [`prefetch_hist`]
//!
//! Derived from FlashInfer 0.7.4 (Apache-2.0): `moe/forward.rs` (with the ports `moe/runner.rs`, `moe/fimoe/**`),
//! `moe/router.rs` (routingCustom), and with CentML vLLM d48687fdee (Apache-2.0) the weight shuffle layouts of
//! `moe.rs`, `moe/mxfp4.rs`.
//!
//! Numerics: x is quantized to MXFP8 inside (the gemm area's quantizer); the FC1 output is re-quantized to MXFP8 inside
//! the FC1 kernel with the same scale rule (E8M0 of amax / 448 rounded up). Routing: p = softmax(fp32(logits)) over the
//! experts, top-k (ties -> lower expert id), w = p_topk / sum(p_topk). The shared expert is not included (compose it
//! from gemm calls) unless it is folded in ([`RouteSrc::GateShared`]). Expert weight formats ([`Quant`]; the
//! activations are MXFP8 in both):
//! - [`Quant::Mxfp8`]: e4m3 weights, E8M0 scale per 32 K elements (the vLLM recipe; MxE4m3 x MxE4m3 kernels,
//!   `trtllm_fp8_block_scale_moe(MxFp8)`).
//! - [`Quant::Mxfp4`]: OCP MX FP4: e2m1 weights, E8M0 scale per 32 K elements, RTN from bf16 with a per-block MSE
//!   choice between the two candidate scales; MxE2m1 x MxE4m3 kernels (`trtllm_fp4_block_scale_moe` with MXFP8 hidden
//!   states).
//!
//! Layouts:
//! - Prepared expert weights `w13` / `w13_sf` (FC1: gate and up projections) and `w2` / `w2_sf` (FC2: down
//!   projection): opaque kernel layouts of the format, `[.., W13_BYTES] u8` etc. sized by [`w13_bytes`],
//!   [`w13_sf_bytes`], [`w2_bytes`], [`w2_sf_bytes`]. Prepared from HF `mlp.experts.gate_up_proj` bf16
//!   `[num_experts, 2 * inter, hidden]` (rows `0..inter` = gate, `inter..2 * inter` = up) and `mlp.experts.down_proj`
//!   bf16 `[num_experts, hidden, inter]`. With the shared expert folded in they hold it as one more expert, at index
//!   `num_experts` after the routed ones (gate_up rows `[gate_proj; up_proj]`, down_proj; same shapes as a routed
//!   expert).
//! - Expert history `hist`: `[HIST_INTS]` i32 of one layer: `[0]` = n, `[1..=n]` = the expert of each routed-GEMM tile
//!   in tile order. Written by folded forwards of at most [`HIST_MAX_TOKENS`] tokens, read by [`prefetch_hist`].
//! - Forward workspace: `[workspace_bytes]` u8, sized by [`workspace_bytes`]. A forward with `out` None leaves the
//!   per-expert FC2 rows there for [`combine_add_rmsnorm_quant_mxfp8`].
//!
//! Signatures: the dimensions in the order `num_tokens`, `num_experts`, `top_k`, `hidden`, `inter` (the expert FFN
//! width), then the weight format `quant`. The trtllm-gen forward takes them as bounded parameters (`num_tokens` in
//! `0..=`[`MAX_TOKENS`], `num_experts` in `1..=`[`MAX_EXPERTS`] and a multiple of [`NUM_EXPERTS_ALIGN`], `top_k` in
//! `1..=`[`MAX_TOP_K`] and below `num_experts`, `hidden` a multiple of [`FORWARD_HIDDEN_ALIGN`], `inter` a multiple
//! of [`FORWARD_INTER_ALIGN`]); the fused router is compiled for [`ROUTER_NUM_EXPERTS`] experts and `hidden` a multiple
//! of [`HIDDEN`](crate::HIDDEN). The shipped kernels and tactics are validated for Qwen3.6-35B-A3B (num_experts 256,
//! top_k 8, hidden 2048, inter 512); other shapes fail with [`Error::Unsupported`] unless the kernel set happens to
//! cover them.
//!
//! Graph capture: Every operation is CUDA-graph capturable except [`init`], [`workspace_bytes`], [`forward_tactics`],
//! [`forward_default_tactic`] and [`forward_tactic_name`] (they load the batched-GEMM kernels on first use) and
//! [`forward_autotune`] (it also allocates and synchronizes); [`forward()`] and [`forward_with_tactic`] load the
//! kernels on first use too, so call [`init`] before capturing them. No other operation allocates or synchronizes.

// STYLE.md allows up to 12 parameters before an argument struct; clippy's limit is 7.
#![allow(clippy::too_many_arguments)]

#[allow(clippy::manual_div_ceil)] // vendored port: upstream's arithmetic
pub(crate) mod fimoe;
pub(crate) mod forward; // crate-visible for the ABI assertions (abi.rs)
pub(crate) mod mxfp4; // crate-visible for the ABI assertions (abi.rs)
pub(crate) mod router; // crate-visible for the ABI assertions (abi.rs)
mod runner;

use crate::common::{cuda, ensure};
use crate::cubins::k::moe;
use crate::cubins::{FuncAttr, Kernel};
use crate::gemm::mxfp8::{self, SfLayout};
use crate::launch::{dim1, launch, LaunchConfig};
use crate::{DevPtr, Error, Result, Stream};

pub use forward::{
    combine_add_rmsnorm_quant_mxfp8, forward, forward_autotune, forward_autotune_reset, forward_default_tactic,
    forward_tactic_name, forward_tactics, forward_with_tactic, workspace_bytes, CombineAddRmsnormQuantMxfp8Args, Fc,
    ForwardArgs, ForwardTactic, ForwardTuneShape, RouteSrc,
};
pub use router::{router_topk, router_topk_tactic_name, router_topk_tactics, router_topk_with_tactic};

// ---- Fixed dimensions and bounds ------------------------------------------------------------------------------------

/// Experts the fused router kernels are compiled for (device: `kE`).
pub const ROUTER_NUM_EXPERTS: i64 = 256;
/// Largest `num_tokens` of a folded forward that writes the expert history (device: `Q36K_MOE_HIST_MAX_T`).
pub const HIST_MAX_TOKENS: i64 = 32;
/// Length (i32 entries) of the expert history (device: `Q36K_MOE_HIST_INTS`).
pub const HIST_INTS: i64 = 1 + HIST_MAX_TOKENS * 9;
/// Largest `num_tokens` of the forwards, the fused router and autotuning (host only).
pub const MAX_TOKENS: i64 = 32768;
/// Largest `num_experts` (the standalone routing kernel holds 16 experts per lane; host only).
pub const MAX_EXPERTS: i64 = 512;
/// Largest `top_k` (host only).
pub const MAX_TOP_K: i64 = 8;
/// `num_experts` of the forwards and of [`route`] is a multiple of this (host only).
pub const NUM_EXPERTS_ALIGN: i64 = 4;
/// `hidden` of the forwards is a multiple of this (the batched-GEMM K tiles; host only).
pub const FORWARD_HIDDEN_ALIGN: i64 = 256;
/// `inter` of the forwards is a multiple of this (the batched-GEMM N tiles; host only).
pub const FORWARD_INTER_ALIGN: i64 = 128;
/// `hidden` of [`prepare_w13`] is a multiple of this (host only).
pub const PREPARE_W13_HIDDEN_ALIGN: i64 = 256;
/// `inter` of [`prepare_w13`] is a multiple of this (host only).
pub const PREPARE_W13_INTER_ALIGN: i64 = 64;
/// `hidden` of [`prepare_w2`] is a multiple of this (host only).
pub const PREPARE_W2_HIDDEN_ALIGN: i64 = 128;
/// `inter` of [`prepare_w2`] is a multiple of this (host only).
pub const PREPARE_W2_INTER_ALIGN: i64 = 128;
/// Largest `num_tokens` for which a forward from the router weight computes the router logits in the fused router
/// kernel; above it they come from [`crate::gemm::bf16()`] (n = num_experts, k = hidden). A host policy (host only).
pub const ROUTER_FUSED_MAX_TOKENS: i64 = 768;

// ---- Public types ---------------------------------------------------------------------------------------------------

/// Routed-expert weight format (see the module documentation).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(i32)]
pub enum Quant {
    Mxfp8 = 0,
    Mxfp4 = 1,
}

/// MXFP8 activations: e4m3 data `xq` and E8M0 scale factors `xsf` (layout as the operation states).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mxfp8Out {
    pub xq: DevPtr,
    pub xsf: DevPtr,
}

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// Tokens (one warp each) of a route_kernel CTA (host only).
const ROUTE_TOKENS_PER_CTA: i64 = 8;
/// Threads of a route_kernel CTA (host only).
const ROUTE_THREADS: u32 = ROUTE_TOKENS_PER_CTA as u32 * 32;
/// Threads of a prefetch_hist_kernel CTA (device: `kHistThreads`).
pub(crate) const PREFETCH_HIST_THREADS: u32 = 128;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// One route_kernel<kMaxPerLane> instantiation: one warp per token, up to `max_experts / 32` experts per lane.
pub(crate) struct RouteTactic {
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    pub kernel: Kernel,
    pub threads: u32,
    /// Largest `num_experts` (32 lanes x kMaxPerLane).
    pub max_experts: i64,
}

/// The route_kernel instantiations: the smallest that holds the experts.
const ROUTE_TACTICS: &[RouteTactic] = &[
    RouteTactic {
        name: "lane8",
        kernel: moe::ROUTE_KERNEL_8,
        threads: ROUTE_THREADS,
        max_experts: 8 * 32,
    },
    RouteTactic {
        name: "lane16",
        kernel: moe::ROUTE_KERNEL_16,
        threads: ROUTE_THREADS,
        max_experts: 16 * 32,
    },
];
const _: () = assert!(ROUTE_TACTICS[ROUTE_TACTICS.len() - 1].max_experts == MAX_EXPERTS);

/// The route_kernel tactic for `num_experts` in `1..=MAX_EXPERTS`: the first that holds it.
const fn select_route(num_experts: i64) -> &'static RouteTactic {
    let mut i = 0;
    while i + 1 < ROUTE_TACTICS.len() && num_experts > ROUTE_TACTICS[i].max_experts {
        i += 1;
    }
    &ROUTE_TACTICS[i]
}

/// Pushes the function attributes of this area's kernels (applied once per kernel and device at load,
/// `cubins::func_attrs`): the fused router's (route_kernel, prefetch_hist_kernel, prep_kernel and tune_logits_kernel
/// need none; the FlashInfer routing kernels of `moe/fimoe` set theirs per launch).
pub(crate) fn func_attrs(out: &mut Vec<FuncAttr>) {
    router::func_attrs(out);
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Loads the trtllm-gen batched-GEMM cubins into the current CUDA context (and [`crate::gemm::init`]). Call once per
/// process before any CUDA-graph capture. Idempotent and thread-safe.
pub fn init() -> Result<()> {
    const OP: &str = "moe::init";
    crate::gemm::init()?;
    forward::load(OP)
}

/// Bytes of the prepared FC1 weights (gate and up projections) of `num_experts` experts in format `quant`, for the
/// shapes of [`prepare_w13`].
pub fn w13_bytes(num_experts: i64, hidden: i64, inter: i64, quant: Quant) -> usize {
    weight_bytes(num_experts * 2 * inter * hidden, quant) as usize
}

/// Bytes of the E8M0 scale factors of the prepared FC1 weights of `num_experts` experts (either format), for the
/// shapes of [`prepare_w13`].
pub fn w13_sf_bytes(num_experts: i64, hidden: i64, inter: i64) -> usize {
    (num_experts * mxfp8::sf_bytes(SfLayout::R128c4, 2 * inter, hidden)) as usize
}

/// Bytes of the prepared FC2 weights (down projection) of `num_experts` experts in format `quant`, for the shapes of
/// [`prepare_w2`].
pub fn w2_bytes(num_experts: i64, hidden: i64, inter: i64, quant: Quant) -> usize {
    weight_bytes(num_experts * hidden * inter, quant) as usize
}

/// Bytes of the E8M0 scale factors of the prepared FC2 weights of `num_experts` experts (either format), for the
/// shapes of [`prepare_w2`].
pub fn w2_sf_bytes(num_experts: i64, hidden: i64, inter: i64) -> usize {
    (num_experts * mxfp8::sf_bytes(SfLayout::R128c4, hidden, inter)) as usize
}

/// Bytes of `elems` weights of format `quant`.
fn weight_bytes(elems: i64, quant: Quant) -> i64 {
    match quant {
        Quant::Mxfp4 => elems / 2,
        Quant::Mxfp8 => elems,
    }
}

/// Prepares the FC1 weights `w13` / scales `w13_sf` of format `quant` from HF `gate_up`.
///
/// # Shapes
/// - `w13`: `[.., W13_BYTES]` u8, `w13_sf`: `[.., W13_SF_BYTES]` u8 (layouts: area doc; [`w13_bytes`],
///   [`w13_sf_bytes`])
/// - `gate_up`: `[num_experts, 2 * inter, hidden]` bf16
/// - `num_experts >= 0`; `hidden` a positive multiple of [`PREPARE_W13_HIDDEN_ALIGN`]; `inter` a positive multiple
///   of [`PREPARE_W13_INTER_ALIGN`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn prepare_w13(
    w13: DevPtr,
    w13_sf: DevPtr,
    gate_up: DevPtr,
    num_experts: i64,
    hidden: i64,
    inter: i64,
    quant: Quant,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "moe::prepare_w13";
    ensure!(
        num_experts >= 0
            && hidden > 0
            && hidden % PREPARE_W13_HIDDEN_ALIGN == 0
            && inter > 0
            && inter % PREPARE_W13_INTER_ALIGN == 0,
        Error::invalid_arg(
            OP,
            format!(
                "num_experts >= 0; hidden a positive multiple of {PREPARE_W13_HIDDEN_ALIGN}, inter of \
                 {PREPARE_W13_INTER_ALIGN}"
            )
        )
    );
    if num_experts == 0 {
        return Ok(());
    }
    ensure!(
        !w13.is_null() && !w13_sf.is_null() && !gate_up.is_null(),
        Error::invalid_arg(OP, "w13, w13_sf and gate_up are required")
    );
    match quant {
        Quant::Mxfp4 => mxfp4::prepare_weight(OP, w13, w13_sf, gate_up, num_experts, 2 * inter, hidden, true, stream),
        Quant::Mxfp8 => {
            let map = mxfp8::RowMap::W13GatedShuffle;
            mxfp8::prepare_weight(
                OP,
                w13,
                w13_sf,
                gate_up,
                num_experts,
                2 * inter,
                hidden,
                0,
                2 * inter,
                map,
                stream,
            )
        }
    }
}

/// Prepares the FC2 weights `w2` / scales `w2_sf` of format `quant` from HF `down`.
///
/// # Shapes
/// - `w2`: `[.., W2_BYTES]` u8, `w2_sf`: `[.., W2_SF_BYTES]` u8 (layouts: area doc; [`w2_bytes`], [`w2_sf_bytes`])
/// - `down`: `[num_experts, hidden, inter]` bf16
/// - `num_experts >= 0`; `hidden` a positive multiple of [`PREPARE_W2_HIDDEN_ALIGN`]; `inter` a positive multiple of
///   [`PREPARE_W2_INTER_ALIGN`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn prepare_w2(
    w2: DevPtr,
    w2_sf: DevPtr,
    down: DevPtr,
    num_experts: i64,
    hidden: i64,
    inter: i64,
    quant: Quant,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "moe::prepare_w2";
    ensure!(
        num_experts >= 0
            && hidden > 0
            && hidden % PREPARE_W2_HIDDEN_ALIGN == 0
            && inter > 0
            && inter % PREPARE_W2_INTER_ALIGN == 0,
        Error::invalid_arg(
            OP,
            format!(
                "num_experts >= 0; hidden a positive multiple of {PREPARE_W2_HIDDEN_ALIGN}, inter of \
                 {PREPARE_W2_INTER_ALIGN}"
            )
        )
    );
    if num_experts == 0 {
        return Ok(());
    }
    ensure!(
        !w2.is_null() && !w2_sf.is_null() && !down.is_null(),
        Error::invalid_arg(OP, "w2, w2_sf and down are required")
    );
    match quant {
        Quant::Mxfp4 => mxfp4::prepare_weight(OP, w2, w2_sf, down, num_experts, hidden, inter, false, stream),
        Quant::Mxfp8 => {
            let map = mxfp8::RowMap::Shuffle;
            mxfp8::prepare_weight(OP, w2, w2_sf, down, num_experts, hidden, inter, 0, hidden, map, stream)
        }
    }
}

/// Standalone top-k routing from router logits: `topk_ids`, `topk_weights` = the selected experts in descending
/// probability and their renormalized softmax weights.
///
/// # Shapes
/// - `topk_ids`: `[num_tokens, top_k]` i32; `topk_weights`: `[num_tokens, top_k]` f32
/// - `logits`: `[num_tokens, num_experts]` bf16
/// - `num_tokens >= 0`; `num_experts` in `1..=`[`MAX_EXPERTS`], a multiple of [`NUM_EXPERTS_ALIGN`]; `top_k` in
///   `1..=`[`MAX_TOP_K`], `<= num_experts`
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn route(
    topk_ids: DevPtr,
    topk_weights: DevPtr,
    logits: DevPtr,
    num_tokens: i64,
    num_experts: i64,
    top_k: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "moe::route";
    ensure!(num_tokens >= 0, Error::invalid_arg(OP, "num_tokens >= 0"));
    ensure!(
        (1..=MAX_EXPERTS).contains(&num_experts) && num_experts % NUM_EXPERTS_ALIGN == 0,
        Error::invalid_arg(
            OP,
            format!("num_experts in {NUM_EXPERTS_ALIGN}..={MAX_EXPERTS}, a multiple of {NUM_EXPERTS_ALIGN}")
        )
    );
    ensure!(
        (1..=MAX_TOP_K).contains(&top_k) && top_k <= num_experts,
        Error::invalid_arg(OP, format!("top_k in 1..={MAX_TOP_K}, <= num_experts"))
    );
    if num_tokens == 0 {
        return Ok(());
    }
    ensure!(
        !topk_ids.is_null() && !topk_weights.is_null() && !logits.is_null(),
        Error::invalid_arg(OP, "topk_ids, topk_weights and logits are required")
    );
    let tactic = select_route(num_experts);
    let grid = crate::div_up(num_tokens, ROUTE_TOKENS_PER_CTA) as u32;
    // No PDL: route_kernel does not wait on griddepcontrol.
    let cfg = LaunchConfig::plain(dim1(grid), dim1(tactic.threads), 0, stream);
    let (ne, top_k) = (num_experts as i32, top_k as i32);
    cuda(
        OP,
        launch!(tactic.kernel, &cfg; topk_ids, topk_weights, logits, num_tokens, ne, top_k),
    )
}

/// L2 prefetch of the FC1 weights (`w13` + scales) of the experts a layer's previous folded forward used (`hist` as
/// written there). For a side stream forked before the layer's next folded forward over `num_tokens` rows with `top_k`
/// routed experts (the grid is sized for that call's routed-GEMM tiles; further hist entries are strided over it), so
/// that the weights of the experts it is likely to reuse load before its FC1. A hint: nothing is written and no result
/// depends on it; it may run while the router rewrites `hist` (zero-initialize `hist` once; every entry read is
/// range-checked).
///
/// # Shapes
/// - `hist`: `[HIST_INTS]` i32 (layout: area doc)
/// - `w13`, `w13_sf`: as [`prepare_w13`] for `num_experts` experts (the shared one included)
/// - `num_tokens >= 0`; `num_experts` in `1..=`[`MAX_EXPERTS`]; `top_k >= 1`; `hidden`, `inter > 0`
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn prefetch_hist(
    hist: DevPtr,
    w13: DevPtr,
    w13_sf: DevPtr,
    num_tokens: i64,
    num_experts: i64,
    top_k: i64,
    hidden: i64,
    inter: i64,
    quant: Quant,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "moe::prefetch_hist";
    ensure!(
        num_tokens >= 0 && (1..=MAX_EXPERTS).contains(&num_experts) && top_k >= 1 && hidden > 0 && inter > 0,
        Error::invalid_arg(
            OP,
            format!("num_tokens >= 0, num_experts in 1..={MAX_EXPERTS}, top_k >= 1, hidden, inter > 0")
        )
    );
    if num_tokens == 0 {
        return Ok(());
    }
    ensure!(
        !hist.is_null() && !w13.is_null() && !w13_sf.is_null(),
        Error::invalid_arg(OP, "hist, w13 and w13_sf are required")
    );
    let ctas = (HIST_INTS - 1).min(num_tokens * top_k + 1) as u32;
    // No PDL: prefetch_hist_kernel does not wait on griddepcontrol (it only reads weights the side stream may load
    // early).
    let cfg = LaunchConfig::plain(dim1(ctas), dim1(PREFETCH_HIST_THREADS), 0, stream);
    let ne = num_experts as i32;
    let w13_bytes = w13_bytes(1, hidden, inter, quant) as i64;
    let sf_bytes = w13_sf_bytes(1, hidden, inter) as i64;
    cuda(
        OP,
        launch!(moe::PREFETCH_HIST_KERNEL, &cfg; hist, ne, w13, w13_sf, w13_bytes, sf_bytes),
    )
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_tactics_names_unique() {
        let mut names: Vec<_> = ROUTE_TACTICS.iter().map(|t| t.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), ROUTE_TACTICS.len());
    }

    /// Every valid `num_experts` gets an instantiation that holds it.
    #[test]
    fn route_tactics_covers_domain() {
        for e in (NUM_EXPERTS_ALIGN..=MAX_EXPERTS).step_by(NUM_EXPERTS_ALIGN as usize) {
            assert!(e <= select_route(e).max_experts, "num_experts = {e}");
        }
    }

    /// Former `num_experts <= 256 ? route_kernel<8> : route_kernel<16>`.
    #[test]
    fn route_tactics_boundaries() {
        for (e, name) in [(1, "lane8"), (256, "lane8"), (257, "lane16"), (MAX_EXPERTS, "lane16")] {
            assert_eq!(select_route(e).name, name, "num_experts = {e}");
        }
    }

    #[test]
    fn route_tactics_reachable() {
        for t in ROUTE_TACTICS {
            assert_eq!(select_route(t.max_experts).name, t.name);
        }
    }
}
