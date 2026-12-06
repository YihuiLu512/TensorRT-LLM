// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kernel host crate: embeds the kernel cubins of the prebuilt bundle (build.rs), loads them with the CUDA driver and
//! launches them; argument checks, dispatch, workspace layouts, planners, tactic selection and autotuning (no CUDA
//! runtime, no fatbin registration).
//!
//! # API
//!
//! One module per area: [`engine`], [`die`], [`misc`], [`sample`], [`attn`], [`gdn`], [`gemm`], [`moe`]; crate level:
//! [`set_pdl`] / [`pdl_enabled`], [`check_device`] / [`BUNDLE_SM`], [`preload_kernels`], the model-wide [`HIDDEN`] and
//! the shared types [`Error`] / [`Result`], [`DevPtr`] (an untyped device address) and [`Stream`]. Operations that take
//! device memory or launch are `unsafe fn` whose `# Safety` sections state what the caller guarantees; launches
//! allocate nothing, do not synchronize and are CUDA-graph capturable unless their documentation says otherwise.
//! Parameter structs that cross into kernels are `#[repr(C)]`, checked at compile time against the device code's
//! layouts, and the constants the kernel sources name against their values (abi.rs, generated from the bundle's
//! abi.tsv). The conventions every area follows (layers, files, naming, signatures, shapes, tactics, launches, errors,
//! state) are in [STYLE.md](../STYLE.md) at the crate root.
//!
//! # Infrastructure
//!
//! - [`cubins`]: embedded cubins, the kernel table `cubins::k::<cubin>::<KEY>`, loader and preload; the function
//!   attributes ([`cubins::FuncAttr`]) of each area's `func_attrs`, applied at load.
//! - [`launch`](mod@launch): `cuLaunchKernelEx` with [`launch::LaunchConfig`] (PDL, cluster dims, ...): `launch!` and
//!   `launch_struct` for own kernels, [`launch::launch_raw`] / [`launch::launch_packed`] for foreign ones.
//! - [`common`]: the shared types, the device helpers (current device, SM count, per-device state, poison-tolerant
//!   locks), the PDL switch and preload.
//! - [`blobs`]: foreign blobs (trtllm-gen cubins, metainfo JSON, CuTe DSL forms) by name. [`ffi`]: CUDA driver API.
//! - [`cute`]: the CuTe DSL AOT kernels of attn / gdn / gemm; [`trtllm`]: the trtllm-gen runner ports shared by attn /
//!   gemm / moe; [`tune`]: the startup autotuning helpers of gemm and moe ([`tune::TuneReport`]).
//!
//! The kernels this crate launches are listed with their parameter sizes in kernels/<group>.tsv, one file per cubin
//! group (attn, gdn, gemm, misc, moe, sample; the engine and die cubins in common.tsv); build.rs checks them against
//! the bundle.
//!
//! Stderr messages go through this crate's `eprintln!`, which ignores write errors.

/// `eprintln!` that ignores write errors. Shadows std's macro in this crate (textual scope: defined before the
/// modules): std's panics when stderr is closed or full (EPIPE, ENOSPC; Rust programs ignore SIGPIPE); a failed
/// diagnostic write is not an error.
macro_rules! eprintln {
    ($($t:tt)*) => {{
        use ::std::io::Write as _;
        let _ = ::std::writeln!(::std::io::stderr(), $($t)*);
    }};
}

pub mod attn;
pub mod blobs;
pub mod common;
pub mod cubins;
pub mod cute;
pub mod die;
pub mod engine;
pub mod ffi;
pub mod gdn;
pub mod gemm;
pub mod launch;
pub mod misc;
pub mod moe;
pub mod sample;
pub mod trtllm;
pub mod tune;

#[cfg(test)]
mod gpu_tests;

pub use common::{check_device, pdl_enabled, preload_kernels, set_pdl, DevPtr, Error, Result, Stream};
pub use cubins::BUNDLE_SM;

#[allow(unused_imports, dead_code)]
mod abi {
    //! Compile-time checks of the #[repr(C)] parameter structs against the device code's layouts and of the checked
    //! constants against the device values (the bundle's abi.tsv, see build.rs; none with Q36K_CHECK_ONLY=1).
    use std::mem::{align_of, offset_of, size_of};

    /// Size of a struct field: `field_size(|s: &T| &s.f)`.
    const fn field_size<T, F>(_: fn(&T) -> &F) -> usize {
        size_of::<F>()
    }

    include!(concat!(env!("OUT_DIR"), "/abi.rs"));
}

/// ceil(a / b) for non-negative a, positive b.
#[inline]
pub(crate) const fn div_up(a: i64, b: i64) -> i64 {
    (a + b - 1) / b
}

/// `a` rounded up to a multiple of `b` (non-negative a, positive b; wrapping).
#[inline]
pub(crate) const fn round_up(a: i64, b: i64) -> i64 {
    a.wrapping_add(b).wrapping_sub(1).wrapping_div(b).wrapping_mul(b)
}

// ---- Fixed dimensions and bounds ------------------------------------------------------------------------------------

/// The model's hidden size (device: `kBaK` gdn_decode.cu, `kRound` moe router.cu, `kCbK` mxfp8_quant.cu).
pub const HIDDEN: i64 = 2048;
