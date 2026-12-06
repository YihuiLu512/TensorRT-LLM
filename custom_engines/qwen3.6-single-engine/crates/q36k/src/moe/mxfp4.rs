// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! MXFP4 expert weight preparation for the MxE2m1 x MxE4m3 fused-MoE kernels (scale rule and layout documented in the
//! kernel source).
//!
//! Kernels: cubin `moe_mxfp4` (`csrc/moe/mxfp4_prep.cu`; q36k): `prep_kernel<W13>`.

use crate::common::cuda;
use crate::cubins::k::moe_mxfp4;
use crate::gemm::mxfp8::{sf_bytes, SfLayout};
use crate::launch::{dim1, launch_struct, LaunchConfig};
use crate::{DevPtr, Result, Stream};

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// Threads of a prep_kernel CTA (its `__launch_bounds__`; host only).
const PREP_THREADS: u32 = 256;
/// Most prep_kernel CTAs (grid-stride beyond; host only).
const PREP_MAX_CTAS: i64 = 16384;

/// prep_kernel's `Params`.
#[repr(C)]
pub(crate) struct Params {
    pub x: DevPtr,
    pub q: DevPtr,
    pub sf: DevPtr,
    pub sf_batch: i64,
    pub rows: i64,
    pub k: i64,
    pub batches: i64,
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// Prepares `batches` expert weights `x` of `rows` x `k` as MXFP4 data `q` and R128c4 scale factors `sf`, with the
/// gated FC1 row shuffle (`w13`) or the plain one (FC2). Arguments checked by the calling operation (`rows`, `k`
/// positive multiples of 128, `batches >= 1`).
///
/// # Safety
/// As [`super::prepare_w13`] / [`super::prepare_w2`]: every device array is valid for its shapes in the current
/// context, and `stream` is a valid stream of that context.
pub(crate) unsafe fn prepare_weight(
    op: &'static str,
    q: DevPtr,
    sf: DevPtr,
    x: DevPtr,
    batches: i64,
    rows: i64,
    k: i64,
    w13: bool,
    stream: Stream,
) -> Result<()> {
    let p = Params {
        x,
        q,
        sf,
        sf_batch: sf_bytes(SfLayout::R128c4, rows, k),
        rows,
        k,
        batches,
    };
    let threads = batches * rows * (k / 8);
    let grid = crate::div_up(threads, i64::from(PREP_THREADS)).min(PREP_MAX_CTAS) as u32;
    // No PDL: prep_kernel does not wait on griddepcontrol (load time).
    let cfg = LaunchConfig::plain(dim1(grid), dim1(PREP_THREADS), 0, stream);
    let kernel = if w13 {
        moe_mxfp4::Q36K_MXFP4_PREP_KERNEL_TRUE
    } else {
        moe_mxfp4::Q36K_MXFP4_PREP_KERNEL_FALSE
    };
    cuda(op, launch_struct(kernel, &cfg, &p))
}
