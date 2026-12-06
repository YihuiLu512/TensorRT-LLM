// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from FlashInfer 0.7.4 csrc/fused_moe/trtllm_backend/{trtllm_fused_moe_routing_runner.cu,
// trtllm_fused_moe_dev_kernel.cu} (https://github.com/flashinfer-ai/flashinfer, Copyright (c) 2022-2025, NVIDIA
// CORPORATION, Apache-2.0): translated from C++ to Rust and modified.

//! Host side of the vendored FlashInfer MoE routing and finalize launchers over the
//! fimoe_routing_* / fimoe_dev cubins:
//! - [`routing`]: `Routing::Runner::run` (trtllm_fused_moe_routing_runner.cu) -> `routingCustom::run`
//!   (trtllm_fused_moe_routing_custom.cuh) and `runPostTopKPipeline` (trtllm_fused_moe_routing_common.cu).
//! - [`finalize`]: `moe::dev::finalize::run` (trtllm_fused_moe_dev_kernel.cu).
//!
//! Kernels are template instances; they are resolved by their manifest key (the demangled template instance name),
//! memoized per instance.
use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::{LazyLock, Mutex, OnceLock};

use crate::common::{current_device, lock};
use crate::cubins::{function, Kernel, KERNELS};
use crate::ffi::*;
use crate::launch::{launch_struct, LaunchAttr, LaunchConfig};
use crate::trtllm::Error;

pub(crate) mod finalize;
pub(crate) mod routing;

/// Root of the vendored FlashInfer MoE sources in error and warning locations.
const FI: &str = "flashinfer_moe";

/// flashinfer::Error(func, file, line, message).what().
fn fi_error(func: &str, file: &str, line: u32, msg: &str) -> Error {
    Error::new(format!("Error in function '{func}' at {FI}/{file}:{line}: {msg}"))
}

/// FLASHINFER_WARN: flashinfer::Warning(...).emit() (std::cerr, endl).
fn fi_warn(func: &str, file: &str, line: u32, msg: &str) {
    eprintln!("Warning in function '{func}' at {FI}/{file}:{line}: {msg}");
}

/// TVM_FFI_ICHECK failure: flashinfer::Error("check", file, line, "Check failed: <cond> " + message).
fn icheck_error(file: &str, line: u32, cond: &str, msg: &str) -> Error {
    fi_error("check", file, line, &format!("Check failed: {cond} {msg}"))
}

/// A function-local `static const T x = f();` whose initializer may throw (then the next call retries).
fn static_once<T: Copy>(cell: &OnceLock<T>, f: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
    if let Some(v) = cell.get() {
        return Ok(*v);
    }
    let v = f()?;
    Ok(*cell.get_or_init(|| v))
}

const CUDA_UTILS: &str = "include/flashinfer/trtllm/common/cudaUtils.h";

/// tensorrt_llm::common::getSMVersion (flashinfer/trtllm/common/cudaUtils.h).
fn get_sm_version() -> Result<i32, Error> {
    let f = "getSMVersion";
    let dev = current_device().map_err(|_| fi_error(f, CUDA_UTILS, 285, "cudaGetDevice failed"))?;
    let (mut major, mut minor) = (0, 0);
    if unsafe { cuDeviceGetAttribute(&mut major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) } != CUDA_SUCCESS {
        return Err(fi_error(
            f,
            CUDA_UTILS,
            288,
            "cudaDeviceGetAttribute(ComputeCapabilityMajor) failed",
        ));
    }
    if unsafe { cuDeviceGetAttribute(&mut minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) } != CUDA_SUCCESS {
        return Err(fi_error(
            f,
            CUDA_UTILS,
            291,
            "cudaDeviceGetAttribute(ComputeCapabilityMinor) failed",
        ));
    }
    Ok(major * 10 + minor)
}

/// tensorrt_llm::common::getMultiProcessorCount.
fn get_multi_processor_count() -> Result<i32, Error> {
    let f = "getMultiProcessorCount";
    let dev = current_device().map_err(|_| fi_error(f, CUDA_UTILS, 299, "cudaGetDevice failed"))?;
    let mut n = 0;
    if unsafe { cuDeviceGetAttribute(&mut n, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) } != CUDA_SUCCESS {
        return Err(fi_error(
            f,
            CUDA_UTILS,
            301,
            "cudaDeviceGetAttribute(MultiProcessorCount) failed",
        ));
    }
    Ok(n)
}

/// The embedded kernel with manifest key `key` (memoized: the key is formatted once per template instance).
fn kernel_by_key<I: Eq + std::hash::Hash + Copy + Send + 'static>(
    cache: &Mutex<HashMap<I, Option<Kernel>>>,
    inst: I,
    key: impl FnOnce() -> String,
) -> Result<Kernel, Error> {
    static BY_KEY: LazyLock<HashMap<&'static str, Kernel>> =
        LazyLock::new(|| KERNELS.iter().enumerate().map(|(i, d)| (d.key, Kernel(i))).collect());
    let mut c = lock(cache);
    if let Some(k) = c.get(&inst) {
        return k.ok_or_else(|| Error::new(format!("q36k: kernel instance missing from the cubins: {}", key())));
    }
    let name = key();
    let k = BY_KEY.get(name.as_str()).copied();
    c.insert(inst, k);
    k.ok_or_else(|| Error::new(format!("q36k: kernel instance missing from the cubins: {name}")))
}

/// The LAUNCH_PDL / LAUNCH_PDL_ROUTING / launchClusterKernelInstance launch: attributes
/// {programmatic stream serialization = usePdl, cooperative = coop}, optional cudaFuncSetAttribute(max dynamic smem)
/// when smem > 48 KiB, then cudaLaunchKernelEx with the single by-value KernelParams, both under CHECK_CUDA_ERROR
/// (`site` = the launching function and its macro invocation line).
#[allow(clippy::too_many_arguments)]
fn launch_params<P>(
    k: Kernel,
    grid: [u32; 3],
    block: [u32; 3],
    smem: i32,
    stream: CUstream,
    use_pdl: bool,
    coop: bool,
    params: &P,
    (func, file, line): Site,
) -> Result<(), Error> {
    let cfg = LaunchConfig::plain(grid, block, smem as u32, stream)
        .with(LaunchAttr::ProgrammaticStreamSerialization(use_pdl))
        .with(LaunchAttr::Cooperative(coop));
    if smem > 48 * 1024 {
        let r = match function(k) {
            Ok(f) => unsafe { cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem) },
            Err(e) => e,
        };
        check_cuda(
            r,
            "cudaFuncSetAttribute( kernelTyped, cudaFuncAttributeMaxDynamicSharedMemorySize, smemSize)",
            (func, file, line),
        )?;
    }
    let r = unsafe { launch_struct(k, &cfg, params) };
    check_cuda(
        r,
        "cudaLaunchKernelEx(&config, kernelTyped, params)",
        (func, file, line),
    )
}

/// A FlashInfer source location: (__FUNCTION__, file under [`FI`], __LINE__).
type Site = (&'static str, &'static str, u32);

/// CHECK_CUDA_ERROR (DevKernel.h): print to std::cout, then FLASHINFER_CHECK(e == cudaSuccess, ...); the error carries
/// the CUresult.
fn check_cuda(r: CUresult, cmd: &str, (func, file, line): Site) -> Result<(), Error> {
    if r == CUDA_SUCCESS {
        return Ok(());
    }
    let mut s: *const std::ffi::c_char = std::ptr::null();
    let msg = if unsafe { cuGetErrorString(r, &mut s) } == CUDA_SUCCESS && !s.is_null() {
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    } else {
        format!("CUresult {r}")
    };
    // std::cout: a write error is ignored (print! would panic).
    let _ = std::io::Write::write_fmt(
        &mut std::io::stdout(),
        format_args!("CUDA error in {FI}/{file}:{line} executing '{cmd}': {msg}"),
    );
    Err(Error::cuda(
        r,
        fi_error(func, file, line, "Got CUDA error. See above for details.").what,
    ))
}
