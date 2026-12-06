// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! GEMMs `y = x w^T` (nn.Linear: every matrix row-major, fp32 accumulation): the MXFP8 dense GEMM with its activation
//! quantizers, fused producers and weight preparation, the BF16 GEMM, a small-M BF16 GEMM and the NVFP4 small-M GEMM.
//!
//! Kernels:
//! - family `dense`: the trtllm-gen GEMM cubins (`csrc/third_party/flashinfer_moe`; runner: the vendored port
//!   `trtllm::gemm`) and CuTe DSL kernel set `mx107` (`python/cutedsl/gemm/sm107_mxfp8`): [`mxfp8`](fn@mxfp8),
//!   [`mxfp8_autotune`]
//! - family `mxskinny`: cubin `gemm_mxskinny` (`csrc/gemm/mxfp8_skinny.cu`): the small-M tactics of
//!   [`mxfp8`](fn@mxfp8)
//! - family `mxfp8`: cubin `gemm_quant` (`csrc/gemm/mxfp8_quant.cu`): [`quant_mxfp8`], [`add_rmsnorm_quant_mxfp8`],
//!   [`silu_mul_quant_mxfp8`], [`attn_gate_quant_mxfp8`], [`prepare_mxfp8_weight`], [`prepare_mxfp8_weight_rows`],
//!   [`moe::combine_add_rmsnorm_quant_mxfp8`](crate::moe::combine_add_rmsnorm_quant_mxfp8)
//! - family `bf16`: CuTe DSL kernel set `bf16` (`python/cutedsl/gemm/sm107_bf16`): [`bf16`](fn@bf16)
//! - family `skinny`: cubin `gemm_skinny` (`csrc/gemm/skinny_gemm.cu`): [`bf16_skinny`]
//! - family `nvfp4`: cubin `gemm_nvfp4` (`csrc/gemm/nvfp4_head.cu`): [`nvfp4_head`], [`prepare_nvfp4_head_rows`]
//!
//! Derived from FlashInfer 0.7.4 (Apache-2.0): `dense` (cubin pack 7b1fc253, bit-identical to 0.6.18.post1's); from
//! FlashInfer 0.7.2.post1 (Apache-2.0 / BSD-3-Clause): `dense` (`mx107`, mm_mxfp8 host code); from FlashInfer
//! 0.6.18 (Apache-2.0): `mxfp8` (mxfp8_quantize numerics); from CentML vLLM d48687fdee (Apache-2.0): `mxfp8` (weight
//! shuffles); from CUTLASS v4.8.0 (BSD-3-Clause): `bf16` (persistent dense GEMM) (details:
//! csrc/third_party/README.md).
//!
//! Numerics: MXFP8 = e4m3 elements + one ue8m0 scale per 32 consecutive k elements, matching the vLLM recipe on sm10x
//! (FlashInfer mxfp8_quantize): `s = clamp(ceil(log2(amax * (1/448))) + 127, 0, 254)`,
//! `q = e4m3_rn_satfinite(x * 2^(127-s))`. Every GEMM accumulates in fp32 and rounds its bf16 output once (round to
//! nearest even); [`bf16_skinny`] and [`nvfp4_head`] are deterministic.
//!
//! Layouts: the MXFP8 scale buffers and the prepared weights (MXFP8 and NVFP4) are owned by this area and opaque to
//! callers: size them with the `*_bytes` functions and pass them between the matching quant / prepare and GEMM calls
//! only. The activation scale layout depends on the consuming GEMM's (m, n, k) (it follows the GEMM's tactic), so
//! quantize with the same m, n, k as the GEMM that reads the result; pad rows of the padded layouts get zero scales.
//! The NVFP4 head weight is e2m1 elements `wq` ([`nvfp4_head_weight_bytes`]), an e4m3 scale per 16 k elements `wsf`
//! ([`nvfp4_head_sf_bytes`]) and an f32 scale per row `row_scale` (row amax / 2688), in kernel order.
//!
//! Signatures: outputs; inputs (each followed by its row stride `ld_<array>`); weights; the dimensions `m, n, k` (the
//! GEMM's: m rows, n output columns, depth k); option scalars; `workspace, workspace_bytes`; `stream`.
//!
//! Graph capture: Every operation is CUDA-graph capturable except [`mxfp8_autotune`] (allocates device memory and
//! synchronizes) and [`init`] (loads modules). Without [`init`], [`mxfp8`](fn@mxfp8), [`bf16`](fn@bf16), the MXFP8
//! producers and the size functions that depend on the tactics load them on first use (eager use only).

pub(crate) mod bf16;
pub(crate) mod dense;
pub(crate) mod mxfp8;
pub(crate) mod mxskinny;
pub(crate) mod nvfp4;
pub(crate) mod skinny;

use crate::common::Result;
use crate::cubins::{FuncAttr, Kernel};

pub use bf16::{bf16, bf16_default_tactic, bf16_tactic_name, bf16_tactics, bf16_with_tactic};
pub use dense::{
    mxfp8, mxfp8_act_sf_layout, mxfp8_autotune, mxfp8_autotune_reset, mxfp8_default_tactic, mxfp8_tactic_act_sf_layout,
    mxfp8_tactic_name, mxfp8_tactics, mxfp8_with_tactic, mxfp8_workspace_bytes, ActSfLayout, Mxfp8TuneShape,
};
pub use mxfp8::{
    add_rmsnorm_quant_mxfp8, attn_gate_quant_mxfp8, mxfp8_act_sf_bytes, mxfp8_act_sf_max_bytes, mxfp8_weight_bytes,
    mxfp8_weight_sf_bytes, prepare_mxfp8_weight, prepare_mxfp8_weight_rows, quant_mxfp8, silu_mul_quant_mxfp8,
};
pub use nvfp4::{nvfp4_head, nvfp4_head_sf_bytes, nvfp4_head_weight_bytes, prepare_nvfp4_head_rows};
pub use skinny::bf16_skinny;

// ---- Fixed dimensions and bounds ------------------------------------------------------------------------------------

/// Largest `m`, `n`, `k` of [`bf16`](fn@bf16) (the kernels' 32-bit problem shape) (host only).
pub const BF16_MAX_DIM: i64 = i32::MAX as i64;
/// `k`, `ld_x` and `ld_y` of [`bf16`](fn@bf16) are multiples of this (16-byte rows) (host only).
pub const BF16_ALIGN: i64 = 8;
/// Most rows of [`bf16_skinny`] (host only: the largest instantiated token-tile count times 8).
pub const BF16_SKINNY_MAX_M: i64 = 64;
/// `n` of [`bf16_skinny`] is a multiple of this: the output columns (weight rows) per CTA (device: `kTileN`).
pub const BF16_SKINNY_N_ALIGN: i64 = 64;
/// `k` of [`bf16_skinny`] is a multiple of this: 128-byte weight-row slices for the bulk copies (host only).
pub const BF16_SKINNY_K_ALIGN: i64 = 64;
/// Most rows of [`mxfp8`](fn@mxfp8) (host only).
pub const MXFP8_MAX_M: i64 = 32768;
/// `n` of [`mxfp8`](fn@mxfp8) (and of its weights) is a positive multiple of this: the weight's 128-row tiles (host
/// only).
pub const MXFP8_N_ALIGN: i64 = 128;
/// `k` of [`mxfp8`](fn@mxfp8) (and of its weights) is a positive multiple of this (host only).
pub const MXFP8_K_ALIGN: i64 = 256;
/// `k` of [`quant_mxfp8`], [`silu_mul_quant_mxfp8`] and [`attn_gate_quant_mxfp8`] is a positive multiple of this: 16
/// lanes x 8 columns (host only).
pub const MXFP8_ACT_K_ALIGN: i64 = 128;
/// `k` of [`add_rmsnorm_quant_mxfp8`] is a positive multiple of this (host only).
pub const MXFP8_NORM_K_ALIGN: i64 = 256;
/// Largest `k` of [`add_rmsnorm_quant_mxfp8`]: one CTA of k / 8 threads per row (host only).
pub const MXFP8_NORM_MAX_K: i64 = 8192;
/// `row_begin` and `num_rows` of [`prepare_mxfp8_weight_rows`] are multiples of this: the weight row maps stay inside
/// 32-row blocks (host only).
pub const MXFP8_WEIGHT_ROW_ALIGN: i64 = 32;
/// Largest `hidden` of [`moe::combine_add_rmsnorm_quant_mxfp8`](crate::moe::combine_add_rmsnorm_quant_mxfp8):
/// moe_combine_norm_kernel runs k / 8 threads per row, at most 512 (host only: its `__launch_bounds__`).
pub const MOE_COMBINE_MAX_HIDDEN: i64 = 4096;
/// Most rows of [`nvfp4_head`] (host only: the largest instantiated token-tile count times 8).
pub const NVFP4_HEAD_MAX_M: i64 = 32;
/// `n` of [`nvfp4_head`] and [`prepare_nvfp4_head_rows`] is a positive multiple of this: the weight row blocks (host
/// only).
pub const NVFP4_HEAD_N_ALIGN: i64 = 16;
/// Largest `n` of [`nvfp4_head`]: the kernel's 32-bit row-block count (host only).
pub const NVFP4_HEAD_MAX_N: i64 = NVFP4_HEAD_N_ALIGN * i32::MAX as i64;
/// K elements per chunk; `k` of [`prepare_nvfp4_head_rows`] is a positive multiple of this (device: `kChunkK`).
pub const NVFP4_HEAD_CHUNK_K: i64 = 64;
/// `k` of [`nvfp4_head`] is a multiple of this: 8 chunks (host only).
pub const NVFP4_HEAD_K_ALIGN: i64 = 512;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// Pushes the max dynamic shared memory attribute of `kernel` unless an earlier tactic of the same kernel did (tactics
/// that differ in launch parameters only share their kernel).
pub(super) fn push_max_smem(out: &mut Vec<FuncAttr>, kernel: Kernel, bytes: u32) {
    if !out.iter().any(|a| a.kernel == kernel) {
        out.push(FuncAttr::max_dynamic_smem(kernel, bytes));
    }
}

/// Pushes the function attributes of this area's own kernels (applied once per kernel and device when the cubins
/// load, cubins::func_attrs): the max dynamic shared memory of every tactic that needs more than the default, read from
/// the families' tactic tables.
pub(crate) fn func_attrs(out: &mut Vec<FuncAttr>) {
    mxfp8::func_attrs(out);
    skinny::func_attrs(out);
    mxskinny::func_attrs(out);
    nvfp4::func_attrs(out);
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Loads the dense MXFP8 GEMM's tactic tables (the trtllm-gen cubins into the current CUDA context, the CuTe DSL MXFP8
/// set) and the CuTe DSL BF16 tactics of this GPU's SM count. Call once per process with the engine's context current,
/// before any CUDA-graph capture. Idempotent and thread-safe. Without it the operations load what they need on first
/// use (eager use only). [`Error::Unsupported`](crate::Error::Unsupported): no CuTe DSL set for this SM count.
pub fn init() -> Result<()> {
    const OP: &str = "gemm::init";
    dense::load(OP)?;
    crate::cute::bf16::load().result(OP)
}

/// [`mxfp8_act_sf_layout`] for other areas (gdn); panics on a trtllm-gen option-checker error (a broken invariant: the
/// tactics are loaded and their options valid by then).
pub(crate) fn act_sf_layout(m: i64, n: i64, k: i64) -> ActSfLayout {
    let layout = mxfp8::layout_for("gemm::act_sf_layout", m, n, k).unwrap_or_else(|e| panic!("q36k: {e}"));
    ActSfLayout::from(layout)
}
