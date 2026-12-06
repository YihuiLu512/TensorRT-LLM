// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions derived from FlashInfer 0.7.4 csrc/trtllm_fused_moe_kernel_launcher.cu (https://github.com/flashinfer-ai/
// flashinfer, Apache-2.0): translated from C++ to Rust and modified.

//! The forward family's workspace: the shape of a fused-MoE call, the carve-up of the forward workspace (FlashInfer's
//! MoE workspace plus the fused router's arrays) and [`workspace_bytes`].
//!
//! Kernels: none of its own (sizes the workspace of the cubins of `moe/forward.rs`).

use super::{init_locked, runner, state, valid_configs, TILES};
use crate::common::ensure;
use crate::moe::runner::{
    get_max_num_ctas_in_batch_dim, maybe_get_min_token_count, ActivationType, MoeRunner, MoeRunnerArgs,
};
use crate::moe::{
    router, Quant, FORWARD_HIDDEN_ALIGN, FORWARD_INTER_ALIGN, MAX_EXPERTS, MAX_TOP_K, NUM_EXPERTS_ALIGN,
    ROUTER_FUSED_MAX_TOKENS,
};
use crate::trtllm;
use crate::trtllm::gen::Dtype;
use crate::{Error, Result};

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// The expert shape of a fused-MoE call: the routed experts, and whether the shared expert is folded in as one more.
#[derive(Clone, Copy, Debug)]
pub(super) struct Shape {
    pub num_experts: i64,
    pub top_k: i64,
    pub hidden: i64,
    pub inter: i64,
    pub quant: Quant,
    pub fold_shared: bool,
}

impl Shape {
    pub fn new(num_experts: i64, top_k: i64, hidden: i64, inter: i64, quant: Quant) -> Self {
        Shape {
            num_experts,
            top_k,
            hidden,
            inter,
            quant,
            fold_shared: false,
        }
    }

    /// Whether the trtllm-gen fused MoE takes the shape (area doc).
    pub fn ok(&self) -> bool {
        (1..=MAX_EXPERTS).contains(&self.num_experts)
            && self.num_experts % NUM_EXPERTS_ALIGN == 0
            && (1..=MAX_TOP_K).contains(&self.top_k)
            && self.top_k < self.num_experts
            && self.hidden > 0
            && self.hidden % FORWARD_HIDDEN_ALIGN == 0
            && self.inter > 0
            && self.inter % FORWARD_INTER_ALIGN == 0
    }

    /// [`Error::InvalidArg`] of `op` unless [`ok`](Self::ok).
    pub fn check(&self, op: &'static str) -> Result<()> {
        ensure!(
            self.ok(),
            Error::invalid_arg(
                op,
                format!(
                    "num_experts in 1..={MAX_EXPERTS} (a multiple of {NUM_EXPERTS_ALIGN}), top_k in \
                     1..={MAX_TOP_K} (< num_experts), hidden a positive multiple of {FORWARD_HIDDEN_ALIGN}, inter a \
                     positive multiple of {FORWARD_INTER_ALIGN}"
                )
            )
        );
        Ok(())
    }

    /// The shape the fused-MoE kernels run: with the shared expert folded in, one more expert and one more entry per
    /// token.
    pub fn kernel(&self) -> Shape {
        let n = i64::from(self.fold_shared);
        Shape {
            num_experts: self.num_experts + n,
            top_k: self.top_k + n,
            fold_shared: false,
            ..*self
        }
    }
}

/// Whether a forward from the router weight computes the logits with the router GEMM (above
/// [`ROUTER_FUSED_MAX_TOKENS`]) rather than in the fused router.
pub(super) fn logits_from_gemm(num_tokens: i64) -> bool {
    num_tokens > ROUTER_FUSED_MAX_TOKENS
}

/// Byte offsets of the forward workspace's arrays.
#[derive(Default, Clone, Copy)]
pub(super) struct Layout {
    pub max_padded: i64,
    pub max_ctas: i64,
    pub padded_g1: i64,
    pub exp2perm: i64,
    pub expw: i64,
    pub g2: i64,
    pub xq: i64,
    pub xsf: i64,
    pub packed: i64,
    pub hist: i64,
    pub total_padded: i64,
    pub perm2tok: i64,
    pub tok_per_exp: i64,
    pub cta_batch: i64,
    pub cta_limit: i64,
    pub non_exiting: i64,
    pub g1: i64,
    pub g1_sf: i64,
    pub ws1: i64,
    pub ws2: i64,
    pub logits: i64,
    pub tile_hist: i64,
    pub total: i64,
}

/// Rows of the FC2 output over every tile.
fn max_padded_g2(sh: &Shape, num_tokens: i64) -> i64 {
    let mut rows = 0i64;
    for tile in TILES {
        let ctas = get_max_num_ctas_in_batch_dim(num_tokens as i32, sh.top_k as i32, sh.num_experts as i32, tile);
        let padded = i64::from(ctas) * i64::from(tile);
        rows = rows.max(i64::from(maybe_get_min_token_count(
            padded as i32,
            sh.hidden as i32,
            16,
        )));
    }
    rows
}

/// The next array at `off` (bytes, at least 1), advancing `off` to the next 256-byte boundary.
fn take_at(off: &mut i64, bytes: i64) -> i64 {
    let at = *off;
    *off = crate::round_up(*off + bytes.max(1), 256);
    at
}

/// The head of the layout that [`super::combine_add_rmsnorm_quant_mxfp8`] reads after the forward: expanded ->
/// permuted index, expert weights and the FC2 rows; `off` advanced past it.
pub(super) fn head_layout(l: &mut Layout, sh: &Shape, num_tokens: i64, off: &mut i64) {
    l.exp2perm = take_at(off, num_tokens * sh.top_k * 4);
    l.expw = take_at(off, num_tokens * sh.top_k * 2);
    l.g2 = take_at(off, max_padded_g2(sh, num_tokens) * sh.hidden * 2);
}

/// The layout of a forward of kernel shape `sh` over `num_tokens` on token tile `tile` with batched-GEMM workspaces
/// of `ws1` / `ws2` bytes; `logits_gemm`: room for the router GEMM's logits.
pub(super) fn make_layout(sh: &Shape, num_tokens: i64, tile: i32, ws1: i64, ws2: i64, logits_gemm: bool) -> Layout {
    let t = num_tokens;
    let mut l = Layout {
        max_ctas: i64::from(get_max_num_ctas_in_batch_dim(
            t as i32,
            sh.top_k as i32,
            sh.num_experts as i32,
            tile,
        )),
        ..Layout::default()
    };
    l.max_padded = l.max_ctas * i64::from(tile);
    l.padded_g1 = i64::from(maybe_get_min_token_count(l.max_padded as i32, sh.inter as i32, 8));
    let mut off = 0i64;
    head_layout(&mut l, sh, t, &mut off);
    let o = &mut off;
    l.xq = take_at(o, t * sh.hidden);
    l.xsf = take_at(o, t * sh.hidden / 32);
    l.packed = take_at(o, t * sh.top_k * 8);
    l.hist = take_at(o, (2 * sh.num_experts).max(512) * 4);
    l.total_padded = take_at(o, 4);
    l.perm2tok = take_at(o, (l.max_padded + 1) * 4);
    l.tok_per_exp = take_at(o, sh.num_experts * 4);
    l.cta_batch = take_at(o, l.max_ctas * 4);
    l.cta_limit = take_at(o, l.max_ctas * 4);
    l.non_exiting = take_at(o, 4);
    l.g1 = take_at(o, l.padded_g1 * sh.inter);
    l.g1_sf = take_at(o, crate::round_up(l.padded_g1, 128) * crate::round_up(sh.inter / 32, 4));
    l.ws1 = take_at(o, ws1);
    l.ws2 = take_at(o, ws2);
    l.logits = if logits_gemm {
        take_at(o, t * sh.num_experts * 2)
    } else {
        0
    };
    l.tile_hist = take_at(o, router::route_hist_bytes(t) as i64);
    l.total = off;
    l
}

/// The fused-MoE runner arguments of kernel shape `sh` over `num_tokens` (pointers unset).
pub(super) fn make_args(sh: &Shape, num_tokens: i64) -> MoeRunnerArgs {
    MoeRunnerArgs {
        num_tokens: num_tokens as i32,
        num_experts: sh.num_experts as i32,
        hidden_size: sh.hidden as i32,
        hidden_size_output: Some(sh.hidden as i32),
        top_k: sh.top_k as i32,
        intermediate_size: sh.inter as i32,
        local_expert_offset: 0,
        local_num_experts: sh.num_experts as i32,
        routed_scaling_factor: 1.0,
        activation_type: ActivationType::Swiglu,
        dtype_elt: Dtype::E4m3,
        dtype_out: Dtype::Bfloat16,
        use_deep_seek_fp8: false,
        do_finalize: true,
        ..MoeRunnerArgs::default()
    }
}

/// The FC1 / FC2 batched-GEMM workspace bytes of config `cfg`.
pub(super) fn fc_workspace(
    r: &MoeRunner,
    sh: &Shape,
    num_tokens: i64,
    cfg: i64,
) -> std::result::Result<(i64, i64), trtllm::Error> {
    let (w1, w2) = r.get_workspace_size_in_bytes(&make_args(sh, num_tokens), cfg)?;
    Ok((i64::from(w1), i64::from(w2)))
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Workspace bytes of the forwards for the shapes of [`super::forward`] with `num_tokens <= max_tokens`
/// (`max_tokens >= 1`): covers both weight formats, every routing source and the folded shared expert. Loads the
/// kernels ([`crate::moe::init`]).
pub fn workspace_bytes(max_tokens: i64, num_experts: i64, top_k: i64, hidden: i64, inter: i64) -> Result<usize> {
    const OP: &str = "moe::workspace_bytes";
    Shape::new(num_experts, top_k, hidden, inter, Quant::Mxfp8).check(OP)?;
    ensure!(max_tokens >= 1, Error::invalid_arg(OP, "max_tokens >= 1"));
    let exc = |e: trtllm::Error| e.into_error(OP);
    let mut guard = state();
    let s = &mut *guard;
    init_locked(s, OP)?;
    let t = max_tokens;
    let mut best = 0i64;
    for quant in [Quant::Mxfp8, Quant::Mxfp4] {
        for fold_shared in [false, true] {
            let ks = Shape {
                fold_shared,
                ..Shape::new(num_experts, top_k, hidden, inter, quant)
            }
            .kernel();
            for tile in TILES {
                let (mut w1, mut w2) = (0i64, 0i64);
                for c in valid_configs(s, quant, tile, &ks, t).map_err(exc)? {
                    let (a, b) = runner(s, quant, tile)
                        .and_then(|r| fc_workspace(r, &ks, t, c))
                        .map_err(exc)?;
                    w1 = w1.max(a);
                    w2 = w2.max(b);
                }
                best = best.max(make_layout(&ks, t, tile, w1, w2, logits_from_gemm(t)).total);
            }
        }
    }
    Ok(best as usize)
}
