// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The fused MoE router ([`router_topk`]) and the routing kernels the forward builds on it, with the selection and
//! weights of FlashInfer routingCustom's RenormalizeNaive.
//!
//! Kernels: cubin `moe_router` (`csrc/moe/router.cu`; q36k, adapted from FlashInfer routingCustom).

use std::ffi::{CStr, CString};
use std::sync::LazyLock;

use super::{Mxfp8Out, HIST_MAX_TOKENS, MAX_TOKENS, MAX_TOP_K, ROUTER_NUM_EXPERTS};
use crate::common::{cuda, ensure};
use crate::cubins::k::moe_router;
use crate::cubins::{FuncAttr, Kernel};
use crate::launch::{dim1, launch_struct, LaunchAttr, LaunchConfig};
use crate::{div_up, DevPtr, Error, Result, Stream, HIDDEN};

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// CTAs per cluster of router_route_kernel, `ROUTER_ROUTE_EXPERTS_PER_CTA` experts each (device: `kRouteCl`).
pub(crate) const ROUTER_ROUTE_CLUSTER: u32 = 16;
/// Threads of a router_route_kernel CTA: 16 warps, K slices of 128, router_topk_kernel's 16-warp split (device:
/// `kRouteThreads`).
pub(crate) const ROUTER_ROUTE_THREADS: u32 = 512;
/// Experts of a router_route_kernel CTA (device: `kRouteEb`).
pub(crate) const ROUTER_ROUTE_EXPERTS_PER_CTA: i64 = ROUTER_NUM_EXPERTS / ROUTER_ROUTE_CLUSTER as i64;
/// Most route_topk_kernel CTAs, one histogram row each (device: `kRouteLogitsMaxTiles`).
pub(crate) const ROUTE_LOGITS_MAX_TILES: i64 = 256;
/// Threads of a route_topk_kernel CTA (device: `kRlThreads`).
pub(crate) const ROUTE_TOPK_THREADS: u32 = 1024;
/// Threads of a route_permute_kernel CTA (device: `kRpThreads`).
pub(crate) const ROUTE_PERMUTE_THREADS: u32 = 1024;
/// Token tiles per route_permute_kernel CTA (device: `kRpGroup`).
pub(crate) const ROUTE_PERMUTE_GROUP: i64 = 4;

/// router_topk_kernel's `Params`.
#[repr(C)]
pub(crate) struct RouterTopkParams {
    pub x: DevPtr,
    pub w: DevPtr,
    pub packed: DevPtr,
    pub logits: DevPtr,
    pub xq: DevPtr,
    pub xsf: DevPtr,
    pub t: i32,
    pub h: i32,
    pub k: i32,
    pub hist: DevPtr,
    pub expw: DevPtr,
    pub exp2perm: DevPtr,
    pub ns: i32,
}

/// router_route_kernel's `RouteParams`.
#[repr(C)]
pub(crate) struct RouterRouteParams {
    pub x: DevPtr,
    pub w: DevPtr,
    pub packed: DevPtr,
    pub logits: DevPtr,
    pub xq: DevPtr,
    pub xsf: DevPtr,
    pub expw: DevPtr,
    pub exp2perm: DevPtr,
    pub perm2tok: DevPtr,
    pub cta_batch: DevPtr,
    pub cta_limit: DevPtr,
    pub total_padded: DevPtr,
    pub non_exiting: DevPtr,
    pub t: i32,
    pub k: i32,
    pub ns: i32,
    pub tile_log2: i32,
    pub hist: DevPtr,
}

/// route_topk_kernel's and route_permute_kernel's `LogitsParams` (one struct for the two kernels, named as in the
/// device code).
#[repr(C)]
pub(crate) struct LogitsParams {
    pub logits: DevPtr,
    pub x: DevPtr,
    pub packed: DevPtr,
    pub expw: DevPtr,
    pub xq: DevPtr,
    pub xsf: DevPtr,
    pub hist: DevPtr,
    pub exp2perm: DevPtr,
    pub perm2tok: DevPtr,
    pub cta_batch: DevPtr,
    pub cta_limit: DevPtr,
    pub total_padded: DevPtr,
    pub non_exiting: DevPtr,
    pub t: i32,
    pub k: i32,
    pub ns: i32,
    pub h: i32,
    pub tpb: i32,
    pub nb: i32,
    pub tile_log2: i32,
}

/// The routing outputs of the forward's workspace (the FlashInfer routing's arrays, read by the fused-MoE runner).
#[derive(Clone, Copy)]
pub(super) struct RouteOut {
    pub packed: DevPtr,
    pub xq: DevPtr,
    pub xsf: DevPtr,
    pub expw: DevPtr,
    pub exp2perm: DevPtr,
    pub perm2tok: DevPtr,
    pub cta_batch: DevPtr,
    pub cta_limit: DevPtr,
    pub total_padded: DevPtr,
    pub non_exiting: DevPtr,
}

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// One router_topk_kernel<TT, CL, NW> instantiation: a cluster of `cluster` CTAs (each `ROUTER_NUM_EXPERTS / cluster`
/// experts over all of `hidden`) per tile of `tokens` tokens, `threads / 32` warps per CTA splitting K.
#[derive(Debug)]
pub(crate) struct RouterTopkTactic {
    /// Stable name: `tt<tokens>_cl<cluster>_nw<warps>`.
    pub name: &'static str,
    pub kernel: Kernel,
    /// Threads per CTA (NW * 32).
    pub threads: u32,
    /// CTAs per cluster (CL).
    pub cluster: u32,
    pub smem_bytes: u32,
    /// Tokens per cluster (TT).
    pub tokens: i64,
    /// Largest `num_tokens` the default selection runs on it.
    pub max_tokens: i64,
}

const fn topk_tactic(
    name: &'static str,
    kernel: Kernel,
    tokens: i64,
    cluster: u32,
    warps: u32,
    max_tokens: i64,
) -> RouterTopkTactic {
    RouterTopkTactic {
        name,
        kernel,
        threads: warps * 32,
        cluster,
        smem_bytes: warps * (ROUTER_NUM_EXPERTS as u32 / cluster) * tokens as u32 * 4,
        tokens,
        max_tokens,
    }
}

/// The router_topk_kernel instantiations. Selection bounds measured on VR200 with the router after its producer in a
/// CUDA graph: T 192 tt8_cl16_nw8 5.45 / tt16_cl8_nw16 4.88 us, T 384 tt16_cl8_nw16 8.95 / tt16_cl8_nw8 6.41 us;
/// elsewhere in T 20..768 the table's choice is within 0.4 us of the best.
const ROUTER_TOPK_TACTICS: &[RouterTopkTactic] = &[
    topk_tactic(
        "tt8_cl16_nw16",
        moe_router::Q36K_MOE_ROUTER_TOPK_KERNEL_8_16_16,
        8,
        16,
        16,
        56,
    ),
    topk_tactic(
        "tt8_cl16_nw8",
        moe_router::Q36K_MOE_ROUTER_TOPK_KERNEL_8_16_8,
        8,
        16,
        8,
        176,
    ),
    topk_tactic(
        "tt16_cl8_nw16",
        moe_router::Q36K_MOE_ROUTER_TOPK_KERNEL_16_8_16,
        16,
        8,
        16,
        320,
    ),
    topk_tactic(
        "tt16_cl8_nw8",
        moe_router::Q36K_MOE_ROUTER_TOPK_KERNEL_16_8_8,
        16,
        8,
        8,
        MAX_TOKENS,
    ),
];

/// One router_route_kernel<NT> instantiation: `token_tiles` tiles of 8 tokens on one cluster of
/// [`ROUTER_ROUTE_CLUSTER`] CTAs of [`ROUTER_ROUTE_THREADS`] threads.
pub(super) struct RouterRouteTactic {
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    pub kernel: Kernel,
    pub threads: u32,
    pub cluster: u32,
    pub smem_bytes: u32,
    /// Token tiles of 8 (NT).
    #[cfg_attr(not(test), allow(dead_code))]
    pub token_tiles: i64,
    pub max_tokens: i64,
}

const fn route_tactic(name: &'static str, kernel: Kernel, token_tiles: i64) -> RouterRouteTactic {
    RouterRouteTactic {
        name,
        kernel,
        threads: ROUTER_ROUTE_THREADS,
        cluster: ROUTER_ROUTE_CLUSTER,
        smem_bytes: ROUTER_ROUTE_THREADS / 32 * ROUTER_ROUTE_EXPERTS_PER_CTA as u32 * token_tiles as u32 * 8 * 4,
        token_tiles,
        max_tokens: 8 * token_tiles,
    }
}

/// The router_route_kernel instantiations: the smallest that holds the tokens.
const ROUTER_ROUTE_TACTICS: &[RouterRouteTactic] = &[
    route_tactic("nt1", moe_router::Q36K_MOE_ROUTER_ROUTE_KERNEL_1, 1),
    route_tactic("nt2", moe_router::Q36K_MOE_ROUTER_ROUTE_KERNEL_2, 2),
    route_tactic("nt3", moe_router::Q36K_MOE_ROUTER_ROUTE_KERNEL_3, 3),
    route_tactic("nt4", moe_router::Q36K_MOE_ROUTER_ROUTE_KERNEL_4, 4),
];

/// Largest `num_tokens` of router_route_kernel.
const ROUTER_ROUTE_MAX_TOKENS: i64 = ROUTER_ROUTE_TACTICS[ROUTER_ROUTE_TACTICS.len() - 1].max_tokens;
const _: () = assert!(ROUTER_ROUTE_MAX_TOKENS == HIST_MAX_TOKENS);
// router_route_kernel reproduces the GEMM split of the router_topk_kernel tactic the default selection runs at its
// token counts (same routing bits): that tactic has ROUTER_ROUTE_THREADS threads.
const _: () = assert!(
    ROUTER_TOPK_TACTICS[0].max_tokens >= ROUTER_ROUTE_MAX_TOKENS
        && ROUTER_TOPK_TACTICS[0].threads == ROUTER_ROUTE_THREADS
);

/// The router_topk_kernel tactic for `num_tokens`: the first whose bound holds it (the last above every bound).
const fn select_router_topk(num_tokens: i64) -> &'static RouterTopkTactic {
    let mut i = 0;
    while i + 1 < ROUTER_TOPK_TACTICS.len() && num_tokens > ROUTER_TOPK_TACTICS[i].max_tokens {
        i += 1;
    }
    &ROUTER_TOPK_TACTICS[i]
}

/// The router_route_kernel tactic for `num_tokens` in `1..=ROUTER_ROUTE_MAX_TOKENS`: the smallest that holds it.
const fn select_router_route(num_tokens: i64) -> &'static RouterRouteTactic {
    let mut i = 0;
    while i + 1 < ROUTER_ROUTE_TACTICS.len() && num_tokens > ROUTER_ROUTE_TACTICS[i].max_tokens {
        i += 1;
    }
    &ROUTER_ROUTE_TACTICS[i]
}

/// Whether the fused router kernels cover the shape: [`ROUTER_NUM_EXPERTS`] experts, `top_k` in
/// `1..=`[`MAX_TOP_K`], `hidden` a positive multiple of [`HIDDEN`].
pub(super) fn fused_router_ok(num_experts: i64, top_k: i64, hidden: i64) -> bool {
    num_experts == ROUTER_NUM_EXPERTS && (1..=MAX_TOP_K).contains(&top_k) && hidden > 0 && hidden % HIDDEN == 0
}

/// Whether router_route_kernel covers the call: the fused router's shape with `hidden` = [`HIDDEN`] and at most
/// `ROUTER_ROUTE_MAX_TOKENS` tokens.
pub(super) fn router_route_ok(num_tokens: i64, num_experts: i64, top_k: i64, hidden: i64) -> bool {
    (1..=ROUTER_ROUTE_MAX_TOKENS).contains(&num_tokens)
        && hidden == HIDDEN
        && fused_router_ok(num_experts, top_k, hidden)
}

/// Whether router_topk_kernel in routing mode + route_permute_kernel cover the call: the fused router's shape and at
/// most [`ROUTE_LOGITS_MAX_TILES`] token tiles of the selected tactic.
pub(super) fn router_permute_ok(num_tokens: i64, num_experts: i64, top_k: i64, hidden: i64) -> bool {
    let tokens = select_router_topk(num_tokens).tokens;
    (1..=MAX_TOKENS).contains(&num_tokens)
        && fused_router_ok(num_experts, top_k, hidden)
        && div_up(num_tokens, tokens) <= ROUTE_LOGITS_MAX_TILES
}

/// Bytes of the route histogram scratch of [`route_logits`] / [`router_permute`].
pub(super) fn route_hist_bytes(num_tokens: i64) -> usize {
    (num_tokens.min(ROUTE_LOGITS_MAX_TILES) * ROUTER_NUM_EXPERTS * 2) as usize
}

/// Pushes the function attributes of the router kernels (set once per kernel at load), from the tactic tables: the
/// dynamic shared memory of each tactic, and non-portable cluster sizes for clusters above 8 CTAs.
pub(super) fn func_attrs(out: &mut Vec<FuncAttr>) {
    for t in ROUTER_TOPK_TACTICS {
        out.push(FuncAttr::max_dynamic_smem(t.kernel, t.smem_bytes));
        if t.cluster > 8 {
            out.push(FuncAttr::non_portable_cluster_size(t.kernel));
        }
    }
    for t in ROUTER_ROUTE_TACTICS {
        out.push(FuncAttr::max_dynamic_smem(t.kernel, t.smem_bytes));
        if t.cluster > 8 {
            out.push(FuncAttr::non_portable_cluster_size(t.kernel));
        }
    }
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// The fused router of the forward from the router weight, alone (tests, benchmarks): `logits = bf16(x @ gate^T)`
/// (fp32 accumulation), then `packed` = the top-k in descending order: bf16 bits of the routing weight
/// | expert id << 16 (the trtllm `PackedScoreIdx<bf16>` the post-top-k routing reads). Optional: `logits` (the rounded
/// router GEMM output the selection used); `xq` = the MXFP8 quantization of x with Linear E8M0 scales.
///
/// # Shapes
/// - `packed`: `[num_tokens, top_k]` u32
/// - `logits`: `[num_tokens, ROUTER_NUM_EXPERTS]` bf16 ([`ROUTER_NUM_EXPERTS`])
/// - `xq.xq`: `[num_tokens, hidden]` e4m3; `xq.xsf`: `[num_tokens, hidden / 32]` ue8m0
/// - `x`: `[num_tokens, hidden]` bf16; `gate`: `[ROUTER_NUM_EXPERTS, hidden]` bf16
/// - `num_tokens` in `0..=`[`MAX_TOKENS`]; `top_k` in `1..=`[`MAX_TOP_K`]; `hidden` a positive multiple of
///   [`HIDDEN`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn router_topk(
    packed: DevPtr,
    logits: Option<DevPtr>,
    xq: Option<Mxfp8Out>,
    x: DevPtr,
    gate: DevPtr,
    num_tokens: i64,
    top_k: i64,
    hidden: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "moe::router_topk";
    router_topk_impl(OP, None, packed, logits, xq, x, gate, num_tokens, top_k, hidden, stream)
}

/// [`router_topk`] on the given tactic (one of [`router_topk_tactics`]).
///
/// # Shapes
/// As [`router_topk`].
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn router_topk_with_tactic(
    tactic: i32,
    packed: DevPtr,
    logits: Option<DevPtr>,
    xq: Option<Mxfp8Out>,
    x: DevPtr,
    gate: DevPtr,
    num_tokens: i64,
    top_k: i64,
    hidden: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "moe::router_topk_with_tactic";
    router_topk_impl(
        OP,
        Some(tactic),
        packed,
        logits,
        xq,
        x,
        gate,
        num_tokens,
        top_k,
        hidden,
        stream,
    )
}

/// The tactics of [`router_topk`] for the shapes of [`router_topk`]: every router_topk_kernel instantiation (each
/// serves every valid shape), as ids for [`router_topk_with_tactic`].
pub fn router_topk_tactics(num_tokens: i64, top_k: i64, hidden: i64) -> Result<Vec<i32>> {
    const OP: &str = "moe::router_topk_tactics";
    check_router_topk(OP, num_tokens, top_k, hidden)?;
    Ok((0..ROUTER_TOPK_TACTICS.len() as i32).collect())
}

/// The name of router_topk tactic `tactic` (`tt<tokens>_cl<cluster>_nw<warps>`); None for an id not of
/// [`router_topk_tactics`].
pub fn router_topk_tactic_name(tactic: i32) -> Option<&'static CStr> {
    static NAMES: LazyLock<Vec<CString>> = LazyLock::new(|| {
        ROUTER_TOPK_TACTICS
            .iter()
            .map(|t| CString::new(t.name).expect("no NUL in a tactic name"))
            .collect()
    });
    NAMES.get(usize::try_from(tactic).ok()?).map(CString::as_c_str)
}

/// The dimension checks of [`router_topk`] and its hooks.
fn check_router_topk(op: &'static str, num_tokens: i64, top_k: i64, hidden: i64) -> Result<()> {
    ensure!(
        (0..=MAX_TOKENS).contains(&num_tokens),
        Error::invalid_arg(op, format!("num_tokens in 0..={MAX_TOKENS}"))
    );
    ensure!(
        fused_router_ok(ROUTER_NUM_EXPERTS, top_k, hidden),
        Error::invalid_arg(
            op,
            format!("top_k in 1..={MAX_TOP_K}, hidden a positive multiple of {HIDDEN}")
        )
    );
    Ok(())
}

/// [`router_topk`] / [`router_topk_with_tactic`]: `tactic` None = the default selection.
///
/// # Safety
/// As [`router_topk`]: every device array is valid for its shapes in the current context, and `stream` is a valid
/// stream of that context.
unsafe fn router_topk_impl(
    op: &'static str,
    tactic: Option<i32>,
    packed: DevPtr,
    logits: Option<DevPtr>,
    xq: Option<Mxfp8Out>,
    x: DevPtr,
    gate: DevPtr,
    num_tokens: i64,
    top_k: i64,
    hidden: i64,
    stream: Stream,
) -> Result<()> {
    check_router_topk(op, num_tokens, top_k, hidden)?;
    let tactic = match tactic {
        None => select_router_topk(num_tokens),
        Some(i) => {
            let row = usize::try_from(i).ok().and_then(|i| ROUTER_TOPK_TACTICS.get(i));
            ensure!(
                row.is_some(),
                Error::invalid_arg(op, "tactic not one of router_topk_tactics()")
            );
            row.unwrap()
        }
    };
    if num_tokens == 0 {
        return Ok(());
    }
    ensure!(
        !packed.is_null() && !x.is_null() && !gate.is_null(),
        Error::invalid_arg(op, "packed, x and gate are required")
    );
    ensure!(
        xq.is_none_or(|q| !q.xq.is_null() && !q.xsf.is_null()),
        Error::invalid_arg(op, "xq and its scales are both required")
    );
    let q = xq.unwrap_or_default();
    let p = RouterTopkParams {
        x,
        w: gate,
        packed,
        logits: DevPtr::from(logits),
        xq: q.xq,
        xsf: q.xsf,
        t: num_tokens as i32,
        h: hidden as i32,
        k: top_k as i32,
        hist: DevPtr::NULL,
        expw: DevPtr::NULL,
        exp2perm: DevPtr::NULL,
        ns: 0,
    };
    launch_topk(op, tactic, &p, stream)
}

// ---- Launchers ------------------------------------------------------------------------------------------------------
//
// The forward's routing: arguments checked by the calling operation (moe::forward): the shape by the matching
// `*_ok` above, `tile` a power of two, every RouteOut array and `x` / `gate` / `logits` non-null, `tile_hist`
// 16-byte aligned.

/// router_route_kernel: router GEMM, top-k, MXFP8 of x into `o` and the post-top-k permutation for the token tile
/// `tile`, one cluster; `hist` (optional): the expert history (area doc). `fold_shared`: the shared expert as every
/// token's `top_k + 1`-th entry.
///
/// # Safety
/// As [`super::forward()`]: every device array is valid for its shapes in the current context, and `stream` is a valid
/// stream of that context.
pub(super) unsafe fn router_route(
    op: &'static str,
    o: &RouteOut,
    hist: Option<DevPtr>,
    x: DevPtr,
    gate: DevPtr,
    num_tokens: i64,
    top_k: i64,
    tile: i32,
    fold_shared: bool,
    stream: Stream,
) -> Result<()> {
    let p = RouterRouteParams {
        x,
        w: gate,
        packed: o.packed,
        logits: DevPtr::NULL,
        xq: o.xq,
        xsf: o.xsf,
        expw: o.expw,
        exp2perm: o.exp2perm,
        perm2tok: o.perm2tok,
        cta_batch: o.cta_batch,
        cta_limit: o.cta_limit,
        total_padded: o.total_padded,
        non_exiting: o.non_exiting,
        t: num_tokens as i32,
        k: top_k as i32,
        ns: i32::from(fold_shared),
        tile_log2: tile.trailing_zeros() as i32,
        hist: DevPtr::from(hist),
    };
    let tactic = select_router_route(num_tokens);
    let cfg = LaunchConfig::pdl(dim1(tactic.cluster), dim1(tactic.threads), tactic.smem_bytes, stream)
        .with(LaunchAttr::ClusterDim(dim1(tactic.cluster)));
    cuda(op, launch_struct(tactic.kernel, &cfg, &p))
}

/// route_topk_kernel + route_permute_kernel: top-k, MXFP8 of x into `o` and the post-top-k permutation for the token
/// tile `tile`, from router `logits`; `tile_hist`: [`route_hist_bytes`] of scratch.
///
/// # Safety
/// As [`super::forward()`]: every device array is valid for its shapes in the current context, and `stream` is a valid
/// stream of that context.
pub(super) unsafe fn route_logits(
    op: &'static str,
    o: &RouteOut,
    tile_hist: DevPtr,
    logits: DevPtr,
    x: DevPtr,
    num_tokens: i64,
    top_k: i64,
    hidden: i64,
    tile: i32,
    fold_shared: bool,
    stream: Stream,
) -> Result<()> {
    let tpb = route_logits_tpb(op, num_tokens)?;
    let nb = div_up(num_tokens, i64::from(tpb)) as i32;
    let p = LogitsParams {
        logits,
        x,
        packed: o.packed,
        expw: o.expw,
        xq: o.xq,
        xsf: o.xsf,
        hist: tile_hist,
        exp2perm: o.exp2perm,
        perm2tok: o.perm2tok,
        cta_batch: o.cta_batch,
        cta_limit: o.cta_limit,
        total_padded: o.total_padded,
        non_exiting: o.non_exiting,
        t: num_tokens as i32,
        k: top_k as i32,
        ns: i32::from(fold_shared),
        h: hidden as i32,
        tpb,
        nb,
        tile_log2: tile.trailing_zeros() as i32,
    };
    let cfg = LaunchConfig::pdl(dim1(nb as u32), dim1(ROUTE_TOPK_THREADS), 0, stream);
    cuda(op, launch_struct(moe_router::Q36K_MOE_ROUTE_TOPK_KERNEL, &cfg, &p))?;
    launch_permute(op, &p, stream)
}

/// router_topk_kernel in routing mode + route_permute_kernel: router GEMM, top-k, MXFP8 of x into `o` and the
/// post-top-k permutation for the token tile `tile`; `tile_hist`: [`route_hist_bytes`] of scratch.
///
/// # Safety
/// As [`super::forward()`]: every device array is valid for its shapes in the current context, and `stream` is a valid
/// stream of that context.
pub(super) unsafe fn router_permute(
    op: &'static str,
    o: &RouteOut,
    tile_hist: DevPtr,
    x: DevPtr,
    gate: DevPtr,
    num_tokens: i64,
    top_k: i64,
    hidden: i64,
    tile: i32,
    fold_shared: bool,
    stream: Stream,
) -> Result<()> {
    let tactic = select_router_topk(num_tokens);
    let nb = div_up(num_tokens, tactic.tokens) as i32;
    let topk = RouterTopkParams {
        x,
        w: gate,
        packed: o.packed,
        logits: DevPtr::NULL,
        xq: o.xq,
        xsf: o.xsf,
        t: num_tokens as i32,
        h: hidden as i32,
        k: top_k as i32,
        hist: tile_hist,
        expw: o.expw,
        exp2perm: o.exp2perm,
        ns: i32::from(fold_shared),
    };
    let permute = LogitsParams {
        logits: DevPtr::NULL,
        x,
        packed: o.packed,
        expw: o.expw,
        xq: o.xq,
        xsf: o.xsf,
        hist: tile_hist,
        exp2perm: o.exp2perm,
        perm2tok: o.perm2tok,
        cta_batch: o.cta_batch,
        cta_limit: o.cta_limit,
        total_padded: o.total_padded,
        non_exiting: o.non_exiting,
        t: num_tokens as i32,
        k: top_k as i32,
        ns: i32::from(fold_shared),
        h: hidden as i32,
        tpb: tactic.tokens as i32,
        nb,
        tile_log2: tile.trailing_zeros() as i32,
    };
    launch_topk(op, tactic, &topk, stream)?;
    launch_permute(op, &permute, stream)
}

/// Tokens per route_topk_kernel CTA: the tokens spread over the SMs, at most [`ROUTE_LOGITS_MAX_TILES`] CTAs.
fn route_logits_tpb(op: &'static str, num_tokens: i64) -> Result<i32> {
    let sms = i64::from(crate::common::sm_count().map_err(|r| Error::cuda(op, r))?);
    Ok(div_up(num_tokens, sms).max(div_up(num_tokens, ROUTE_LOGITS_MAX_TILES)) as i32)
}

/// router_topk_kernel on `tactic`: one cluster per tile of `tactic.tokens` tokens.
///
/// # Safety
/// As [`router_topk`]: every device array is valid for its shapes in the current context, and `stream` is a valid
/// stream of that context.
unsafe fn launch_topk(op: &'static str, tactic: &RouterTopkTactic, p: &RouterTopkParams, stream: Stream) -> Result<()> {
    let grid = [tactic.cluster, div_up(i64::from(p.t), tactic.tokens) as u32, 1];
    let cfg = LaunchConfig::pdl(grid, dim1(tactic.threads), tactic.smem_bytes, stream)
        .with(LaunchAttr::ClusterDim(dim1(tactic.cluster)));
    cuda(op, launch_struct(tactic.kernel, &cfg, p))
}

/// route_permute_kernel over the `p.nb` token tiles, [`ROUTE_PERMUTE_GROUP`] per CTA.
///
/// # Safety
/// As [`super::forward()`]: every device array is valid for its shapes in the current context, and `stream` is a valid
/// stream of that context.
unsafe fn launch_permute(op: &'static str, p: &LogitsParams, stream: Stream) -> Result<()> {
    let grid = div_up(i64::from(p.nb), ROUTE_PERMUTE_GROUP) as u32;
    let cfg = LaunchConfig::pdl(dim1(grid), dim1(ROUTE_PERMUTE_THREADS), 0, stream);
    cuda(op, launch_struct(moe_router::Q36K_MOE_ROUTE_PERMUTE_KERNEL, &cfg, p))
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The attribute list derived from the tactic tables is the hand-written list it replaced, in the same order.
    #[test]
    fn func_attrs_match_the_former_list() {
        let smem = |kernel: Kernel, b: u32| FuncAttr::max_dynamic_smem(kernel, b);
        let npc = FuncAttr::non_portable_cluster_size;
        use moe_router::*;
        // Former VARIANTS / ROUTE_KERNELS list: topk smem = NW * (256 / CL) * TT * 4, route smem = 16 * 16 * NT * 32.
        let former = [
            smem(Q36K_MOE_ROUTER_TOPK_KERNEL_8_16_16, 16 * 16 * 8 * 4),
            npc(Q36K_MOE_ROUTER_TOPK_KERNEL_8_16_16),
            smem(Q36K_MOE_ROUTER_TOPK_KERNEL_8_16_8, 8 * 16 * 8 * 4),
            npc(Q36K_MOE_ROUTER_TOPK_KERNEL_8_16_8),
            smem(Q36K_MOE_ROUTER_TOPK_KERNEL_16_8_16, 16 * 32 * 16 * 4),
            smem(Q36K_MOE_ROUTER_TOPK_KERNEL_16_8_8, 8 * 32 * 16 * 4),
            smem(Q36K_MOE_ROUTER_ROUTE_KERNEL_1, 16 * 16 * 32),
            npc(Q36K_MOE_ROUTER_ROUTE_KERNEL_1),
            smem(Q36K_MOE_ROUTER_ROUTE_KERNEL_2, 16 * 16 * 2 * 32),
            npc(Q36K_MOE_ROUTER_ROUTE_KERNEL_2),
            smem(Q36K_MOE_ROUTER_ROUTE_KERNEL_3, 16 * 16 * 3 * 32),
            npc(Q36K_MOE_ROUTER_ROUTE_KERNEL_3),
            smem(Q36K_MOE_ROUTER_ROUTE_KERNEL_4, 16 * 16 * 4 * 32),
            npc(Q36K_MOE_ROUTER_ROUTE_KERNEL_4),
        ];
        let mut derived = Vec::new();
        func_attrs(&mut derived);
        assert_eq!(derived.len(), former.len());
        for (d, f) in derived.iter().zip(&former) {
            assert!(
                d.kernel == f.kernel && d.attr == f.attr && d.value == f.value,
                "{d:?} != {f:?}"
            );
        }
    }

    /// The former pick_variant: T <= 56 -> 0, <= 176 -> 1, <= 320 -> 2, else 3.
    fn former_topk(t: i64) -> usize {
        match t {
            ..=56 => 0,
            57..=176 => 1,
            177..=320 => 2,
            _ => 3,
        }
    }

    #[test]
    fn router_topk_tactics_names_unique() {
        let mut names: Vec<_> = ROUTER_TOPK_TACTICS.iter().map(|t| t.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), ROUTER_TOPK_TACTICS.len());
        for (i, t) in ROUTER_TOPK_TACTICS.iter().enumerate() {
            assert_eq!(router_topk_tactic_name(i as i32).unwrap().to_str().unwrap(), t.name);
        }
        assert!(router_topk_tactic_name(-1).is_none());
        assert!(router_topk_tactic_name(ROUTER_TOPK_TACTICS.len() as i32).is_none());
    }

    /// Every num_tokens in 1..=MAX_TOKENS gets the former choice, within its bound.
    #[test]
    fn router_topk_tactics_covers_domain() {
        for t in 1..=MAX_TOKENS {
            let tactic = select_router_topk(t);
            assert_eq!(tactic.name, ROUTER_TOPK_TACTICS[former_topk(t)].name, "t = {t}");
            assert!(t <= tactic.max_tokens);
        }
    }

    #[test]
    fn router_topk_tactics_boundaries() {
        for (t, i) in [
            (56, 0),
            (57, 1),
            (176, 1),
            (177, 2),
            (320, 2),
            (321, 3),
            (MAX_TOKENS, 3),
        ] {
            assert_eq!(select_router_topk(t).name, ROUTER_TOPK_TACTICS[i].name, "t = {t}");
        }
    }

    #[test]
    fn router_topk_tactics_reachable() {
        for t in ROUTER_TOPK_TACTICS {
            assert_eq!(select_router_topk(t.max_tokens).name, t.name);
        }
    }

    #[test]
    fn router_route_tactics_names_unique() {
        let names: Vec<_> = ROUTER_ROUTE_TACTICS.iter().map(|t| t.name).collect();
        assert_eq!(names, ["nt1", "nt2", "nt3", "nt4"]);
    }

    /// Former route_launcher((t + 7) / 8): the smallest instantiation that holds the tokens, on the GEMM split of the
    /// router_topk tactic the default selection runs there.
    #[test]
    fn router_route_tactics_covers_domain() {
        for t in 1..=ROUTER_ROUTE_MAX_TOKENS {
            let tactic = select_router_route(t);
            assert_eq!(tactic.token_tiles, (t + 7) / 8, "t = {t}");
            assert_eq!(select_router_topk(t).threads, ROUTER_ROUTE_THREADS);
        }
    }

    #[test]
    fn router_route_tactics_boundaries() {
        for (t, name) in [
            (1, "nt1"),
            (8, "nt1"),
            (9, "nt2"),
            (24, "nt3"),
            (25, "nt4"),
            (32, "nt4"),
        ] {
            assert_eq!(select_router_route(t).name, name, "t = {t}");
        }
    }

    #[test]
    fn router_route_tactics_reachable() {
        for t in ROUTER_ROUTE_TACTICS {
            assert_eq!(select_router_route(t.max_tokens).name, t.name);
        }
    }
}
