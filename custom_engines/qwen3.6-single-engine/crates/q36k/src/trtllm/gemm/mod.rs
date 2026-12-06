// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from trtllmGen_gemm_export/GemmInterface.h and trtllm/gen/CudaKernelLauncher.h, export headers distributed
// with FlashInfer 0.7.4's prebuilt cubins (flashinfer-cubin, https://github.com/flashinfer-ai/flashinfer;
// Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0): translated from C++ to Rust and modified (only
// the code paths this engine reaches).

//! The trtllm-gen dense GEMM export (trtllmGen_gemm_export) as the dense MXFP8 GEMM uses it
//! (TLLM_GEN_EXPORT_INTERFACE + TLLM_GEN_EXPORT_FLASHINFER, TLLM_GEN_GEMM_CUBIN_PATH "gemm", NDEBUG): GemmInterface.h
//! (GemmData, isValidConfig, getWorkspaceSizeInBytes, run, the module cache) and trtllm/gen/CudaKernelLauncher.h
//! (launchKernel) here;
//! GemmOptions.h in [`options`], KernelParams(Decl).h in [`params`], Enums.h in [`enums`]. The kernel table is
//! tllmGenGemmList as metainfo.json (`fimoe/gemm/metainfo.json`, crate::blobs), in list order (= tactic ids). The
//! cubins are the `fimoe/gemm/*.cubin` blobs.
//!
//! Not included (unreachable from the dense GEMM): runInitBeforeWorldSync (all-reduce setup), the JIT paths
//! (`#ifndef TLLM_GEN_EXPORT_INTERFACE`), launchKernelFlexibleCgaSizes, and the KernelTraits computation of
//! checkAndUpdateGemmOptions(updateOptions = true) (see [`options::KernelTraits`]).

pub mod enums;
pub mod options;
pub mod params;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::LazyLock;

pub use enums::*;
pub use options::{check_and_update_gemm_options, load_cubin_data, GemmConfig, GemmOptions, KernelTraits};
pub use params::{set_kernel_params, KernelParams};

use crate::ffi::*;
use crate::launch::{launch_raw, LaunchAttr, LaunchConfig};
use crate::trtllm::Error;

/// GemmData::ProblemDimensions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProblemDimensions {
    pub m: i32,
    pub valid_m: i32,
    pub n: i32,
    pub valid_n: i32,
    pub k: i32,
    pub valid_k: i32,
    pub rank: i32,
    pub world_size: i32,
}

/// GemmData::InputBuffers.
#[derive(Clone, Copy, Debug)]
pub struct InputBuffers {
    pub ptr_a: *const c_void,
    pub ptr_sf_a: *const c_void,
    pub ptr_per_token_sf_a: *const c_void,
    pub ptr_sparsity_info_a: *const c_void,
    pub ptr_b: *const c_void,
    pub ptr_sf_b: *const c_void,
    pub ptr_per_token_sf_b: *const c_void,
    pub ptr_bias: *const c_void,
    pub ptr_scale_c: *mut c_void,
    pub ptr_scale_act: *mut c_void,
}

impl Default for InputBuffers {
    fn default() -> Self {
        let n = std::ptr::null::<c_void>();
        InputBuffers {
            ptr_a: n,
            ptr_sf_a: n,
            ptr_per_token_sf_a: n,
            ptr_sparsity_info_a: n,
            ptr_b: n,
            ptr_sf_b: n,
            ptr_per_token_sf_b: n,
            ptr_bias: n,
            ptr_scale_c: n.cast_mut(),
            ptr_scale_act: n.cast_mut(),
        }
    }
}

/// GemmData::OutputBuffers.
#[derive(Clone, Copy, Debug)]
pub struct OutputBuffers {
    pub ptr_c: *mut c_void,
    pub ptr_multi_mem_c: *mut c_void,
    pub ptr_sf_c: *mut c_void,
}

impl Default for OutputBuffers {
    fn default() -> Self {
        let n = std::ptr::null_mut::<c_void>();
        OutputBuffers {
            ptr_c: n,
            ptr_multi_mem_c: n,
            ptr_sf_c: n,
        }
    }
}

/// GemmData::AllReduceBuffers.
#[derive(Clone, Copy, Debug)]
pub struct AllReduceBuffers {
    pub ptr_tile_bars: *mut c_void,
    pub ptr_multi_mem_tile_bars: *mut c_void,
    pub ptr_completion_bars: *mut c_void,
    pub ptr_multi_mem_completion_bars: *mut c_void,
}

impl Default for AllReduceBuffers {
    fn default() -> Self {
        let n = std::ptr::null_mut::<c_void>();
        AllReduceBuffers {
            ptr_tile_bars: n,
            ptr_multi_mem_tile_bars: n,
            ptr_completion_bars: n,
            ptr_multi_mem_completion_bars: n,
        }
    }
}

/// gemm::gemm::GemmData (all members default to 0 / null).
#[derive(Clone, Copy, Debug, Default)]
pub struct GemmData {
    pub problem: ProblemDimensions,
    pub input: InputBuffers,
    pub output: OutputBuffers,
    pub all_reduce: AllReduceBuffers,
}

/// The fimoe/gemm metainfo.json blob (only the entries are used).
#[derive(serde::Deserialize)]
struct Meta {
    entries: Vec<GemmConfig>,
}

static CONFIGS: LazyLock<Result<Vec<GemmConfig>, Error>> = LazyLock::new(|| {
    crate::blobs::json::<Meta>("fimoe/gemm/metainfo.json")
        .map(|m| m.entries)
        .map_err(Error::new)
});

/// GemmInterface::getGemmConfigs / getNumGemmConfigs: tllmGenGemmList in list order (the index is the tactic id).
/// Err if the metainfo blob is missing or malformed (a build without foreign blobs).
pub fn configs() -> Result<&'static [GemmConfig], Error> {
    match &*CONFIGS {
        Ok(v) => Ok(v),
        Err(e) => Err(e.clone()),
    }
}

/// GemmInterface::getOptionsFromConfigAndData.
pub fn options_from_config_and_data(c: &GemmConfig, d: &GemmData) -> GemmOptions {
    let mut o = c.options.clone();
    o.m = d.problem.m;
    o.n = d.problem.n;
    o.k = d.problem.k;
    o.valid_m = d.problem.valid_m;
    o.valid_n = d.problem.valid_n;
    o.valid_k = d.problem.valid_k;
    o
}

/// GemmInterface::isValidConfig. Never fails, so this is always Ok.
pub fn is_valid_config(c: &GemmConfig, d: &GemmData) -> Result<bool, Error> {
    let mut o = options_from_config_and_data(c, d);
    if uses_fused_bias_reorder(o.fused_bias_shuffle_mode) {
        return Ok(false);
    }
    Ok(check_and_update_gemm_options(&mut o, c.sm, d.problem.world_size, false))
}

/// GemmInterface::getGridSize: (numTilesM, numTilesN, numSlicesForSplitK), int arithmetic.
pub fn grid_size(m: i32, n: i32, tile_m: i32, tile_n: i32, cdx: i32, cdy: i32, slices: i32) -> (i32, i32, i32) {
    let tiles_m = options::div_up_mul(options::div_up(m, tile_m), cdx);
    let tiles_n = options::div_up_mul(options::div_up(n, tile_n), cdy);
    (tiles_m, tiles_n, slices)
}

/// GemmInterface::getFixedGridSize (StaticPersistent / PersistentSm90 schedulers).
pub fn fixed_grid_size(cdx: i32, cdy: i32, slices: i32, sms: i32) -> (i32, i32, i32) {
    let cluster_size_xy = cdx.wrapping_mul(cdy);
    let mut num_ctas_xy = sms / slices;
    num_ctas_xy = (num_ctas_xy / cluster_size_xy).wrapping_mul(cluster_size_xy);
    (num_ctas_xy, 1, slices)
}

/// getSizePaddedToAlignment.
fn padded_to_alignment(size: usize, alignment: usize) -> usize {
    size.wrapping_add(alignment - 1) & !(alignment - 1)
}

/// GemmInterface::getWorkspaceSizesInBytes (the config's options, the data's M / N): empty without GMEM split-K,
/// else [split-K partial sums, split-K completion barriers], each padded to 1024 bytes. int arithmetic.
pub fn workspace_sizes_in_bytes(c: &GemmConfig, d: &GemmData) -> Vec<usize> {
    let o = &c.options;
    let (tiles_m, tiles_n, _) = grid_size(
        d.problem.m,
        d.problem.n,
        o.tile_m,
        o.tile_n,
        o.cluster_dim_x,
        o.cluster_dim_y,
        o.num_slices_for_split_k,
    );
    let mut sizes = Vec::new();
    if does_split_k_use_gmem(o.split_k) {
        let num_elts_split_k = o
            .num_slices_for_split_k
            .wrapping_mul(tiles_m)
            .wrapping_mul(tiles_n)
            .wrapping_mul(o.tile_m)
            .wrapping_mul(o.tile_n);
        // int * int (dtypeGetNumBits(Fp32) = 32) / 8, widened to int64_t.
        let num_bytes_split_k =
            i64::from(num_elts_split_k.wrapping_mul(crate::trtllm::gen::Dtype::Fp32.num_bits()) / 8);
        // int * sizeof(uint32_t): the int converts to size_t.
        let mut num_bytes_split_k_bars = (tiles_m.wrapping_mul(tiles_n) as i64 as u64).wrapping_mul(4) as i64;
        if o.use_deep_seek_fp8 {
            num_bytes_split_k_bars = num_bytes_split_k_bars.wrapping_mul(2);
        }
        sizes.push(padded_to_alignment(num_bytes_split_k as usize, 1024));
        sizes.push(padded_to_alignment(num_bytes_split_k_bars as usize, 1024));
    }
    sizes
}

/// GemmInterface::getWorkspaceSizeInBytes, including its `std::accumulate(..., 0)`: the sum is kept in an int
/// (each `int + size_t` truncated back to int), and `size + 1023` is int arithmetic converted to size_t.
pub fn workspace_size_in_bytes(c: &GemmConfig, d: &GemmData) -> usize {
    let mut size: i32 = 0;
    for w in workspace_sizes_in_bytes(c, d) {
        size = (size as i64 as u64).wrapping_add(w as u64) as i32;
    }
    if size > 0 {
        size.wrapping_add(1023) as i64 as usize
    } else {
        0
    }
}

/// GemmInterface::ModuleCache: (CUmodule, CUfunction) per key = the 8 bytes of the current context's id
/// (cuCtxGetId) followed by the kernel's function name.
#[derive(Default)]
pub struct ModuleCache {
    map: HashMap<Vec<u8>, (CUmodule, CUfunction)>,
}

// SAFETY: the handles are driver objects usable from any thread (the cache is used under the gemm state mutex).
unsafe impl Send for ModuleCache {}

impl ModuleCache {
    /// Number of cached modules.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// The cache key of `c` in context id `ctx_id`.
fn module_key(ctx_id: u64, c: &GemmConfig) -> Vec<u8> {
    let mut key = ctx_id.to_ne_bytes().to_vec();
    key.extend_from_slice(c.function_name.to_bytes());
    key
}

/// Per-config step of the dense GEMM's init: if the current context has no module of `c` in the cache,
/// loadCubinData + cuModuleGetFunction and insert it (the key run() uses, so run() never loads lazily).
/// Ok(CUresult): the first failing driver call (cuCtxGetCurrent / cuCtxGetId, CUDA_ERROR_INVALID_CONTEXT if no
/// context is current, cuModuleLoadData, cuModuleGetFunction; gemm init reports each as a CUDA error) or
/// CUDA_SUCCESS. Err: getCubin's exception (blob missing).
///
/// # Safety
/// Calls the driver in the current context.
pub unsafe fn load_module(cache: &mut ModuleCache, c: &GemmConfig) -> Result<CUresult, Error> {
    let mut ctx: CUcontext = std::ptr::null_mut();
    let r = cuCtxGetCurrent(&mut ctx);
    if r != CUDA_SUCCESS {
        return Ok(r);
    }
    if ctx.is_null() {
        return Ok(CUDA_ERROR_INVALID_CONTEXT);
    }
    let mut ctx_id = 0u64;
    let r = cuCtxGetId(ctx, &mut ctx_id);
    if r != CUDA_SUCCESS {
        return Ok(r);
    }
    let key = module_key(ctx_id, c);
    if cache.map.contains_key(&key) {
        return Ok(CUDA_SUCCESS);
    }
    let mut module: CUmodule = std::ptr::null_mut();
    let r = load_cubin_data(&mut module, c)?;
    if r != CUDA_SUCCESS {
        return Ok(r);
    }
    let mut function: CUfunction = std::ptr::null_mut();
    let r = cuModuleGetFunction(&mut function, module, c.function_name.as_ptr());
    if r != CUDA_SUCCESS {
        return Ok(r);
    }
    cache.map.insert(key, (module, function));
    Ok(CUDA_SUCCESS)
}

/// alignPtr.
fn align_ptr(p: *mut c_void, alignment: usize) -> *mut c_void {
    ((p as usize).wrapping_add(alignment - 1) & !(alignment - 1)) as *mut c_void
}

/// trtllm::gen::launchKernel (CudaKernelLauncher.h, without TLLM_TEST): cuFuncSetAttribute(max dynamic smem) when
/// smem > 48 KiB, the three launch attributes {cluster dimension, cluster scheduling policy (spread for clusters >
/// 1), programmatic stream serialization = enables_pdl}, cuFuncSetAttribute(non-portable cluster size) when the
/// cluster has more than 8 CTAs, then cuLaunchKernelEx with kernelParams = {kernel_params}.
///
/// # Safety
/// `kernel` a valid function; `kernel_params` points at the kernel's parameter.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_kernel(
    kernel_params: *mut c_void,
    stream: CUstream,
    smem_size: i32,
    kernel: CUfunction,
    block3: [u32; 3],
    grid3: [u32; 3],
    cluster3: [u32; 3],
    enables_pdl: bool,
) -> CUresult {
    if smem_size > 48 * 1024 {
        let r = cuFuncSetAttribute(kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_size);
        if r != CUDA_SUCCESS {
            return r;
        }
    }

    let cluster_dim = cluster3[0].wrapping_mul(cluster3[1]).wrapping_mul(cluster3[2]);

    let cfg = LaunchConfig::plain(grid3, block3, smem_size as u32, stream)
        .with(LaunchAttr::ClusterDim(cluster3))
        .with(LaunchAttr::ClusterSchedulingPolicy(if cluster_dim > 1 {
            CU_CLUSTER_SCHEDULING_POLICY_SPREAD
        } else {
            CU_CLUSTER_SCHEDULING_POLICY_DEFAULT
        }))
        .with(LaunchAttr::ProgrammaticStreamSerialization(enables_pdl));

    if cluster_dim > 8 {
        let r = cuFuncSetAttribute(kernel, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1);
        if r != CUDA_SUCCESS {
            return r;
        }
    }

    let mut params = [kernel_params];
    launch_raw(kernel, &cfg, &mut params)
}

/// GemmInterface::run(config, workspace, data, stream, multiProcessorCount, usePdl, moduleCache). Ok: 0 on success,
/// 1 if the split-K barrier memset failed, 2 if GMEM split-K has as many MN tiles as SMs, else the launch's CUresult.
/// Err: an exception from setKernelParams (TMA encode, SF layout) or getCubin.
///
/// # Safety
/// Driver calls in the current context; the data's device pointers and `workspace` (getWorkspaceSizeInBytes bytes)
/// must be valid for the kernel.
pub unsafe fn run(
    c: &GemmConfig,
    workspace: *mut c_void,
    d: &GemmData,
    stream: CUstream,
    sms: i32,
    use_pdl: bool,
    cache: Option<&mut ModuleCache>,
) -> Result<i32, Error> {
    let o = options_from_config_and_data(c, d);

    let workspace_sizes = workspace_sizes_in_bytes(c, d);
    let mut d_split_k_slices = std::ptr::null_mut::<c_void>();
    let mut d_ptr_split_k_completion_bars = std::ptr::null_mut::<c_void>();

    // Set the completion barriers to 0 if needed (cudaMemsetAsync).
    if does_split_k_use_gmem(o.split_k) {
        d_split_k_slices = align_ptr(workspace, 1024);
        d_ptr_split_k_completion_bars = align_ptr(
            d_split_k_slices.cast::<u8>().wrapping_add(workspace_sizes[0]).cast(),
            1024,
        );
        let err = cuMemsetD8Async(
            d_ptr_split_k_completion_bars as CUdeviceptr,
            0,
            workspace_sizes[1],
            stream,
        );
        if err != CUDA_SUCCESS {
            return Ok(1);
        }
    }

    let is_fixed_grid_dim =
        o.tile_scheduler == TileScheduler::StaticPersistent || o.tile_scheduler == TileScheduler::PersistentSm90;
    let (grid_x, grid_y, grid_z) = if is_fixed_grid_dim {
        fixed_grid_size(o.cluster_dim_x, o.cluster_dim_y, o.num_slices_for_split_k, sms)
    } else {
        grid_size(
            o.m,
            o.n,
            o.tile_m,
            o.tile_n,
            o.cluster_dim_x,
            o.cluster_dim_y,
            o.num_slices_for_split_k,
        )
    };

    let mut kernel_params = set_kernel_params(
        &o,
        d.input.ptr_a,
        d.input.ptr_sf_a,
        d.input.ptr_per_token_sf_a,
        d.input.ptr_b,
        d.input.ptr_sf_b,
        d.input.ptr_per_token_sf_b,
        d.input.ptr_sparsity_info_a,
        d.input.ptr_bias,
        d.output.ptr_c,
        d.output.ptr_sf_c,
        d.output.ptr_multi_mem_c,
        d.input.ptr_scale_c.cast(),
        d.input.ptr_scale_act.cast(),
        d_split_k_slices,
        d.all_reduce.ptr_tile_bars,
        d.all_reduce.ptr_multi_mem_tile_bars,
        d.all_reduce.ptr_completion_bars,
        d.all_reduce.ptr_multi_mem_completion_bars,
        d_ptr_split_k_completion_bars,
        std::ptr::null_mut(),
        d.problem.rank,
        d.problem.world_size,
    )?;

    // Forward progress of GMEM split-K: fewer MN tiles than SMs.
    if does_split_k_use_gmem(o.split_k) && grid_x.wrapping_mul(grid_y) >= sms {
        return Ok(2);
    }

    // Load from cubin (the export build always has the cubin).
    let mut module: CUmodule = std::ptr::null_mut();
    let mut function: CUfunction = std::ptr::null_mut();
    let cached = cache.is_some();
    if let Some(cache) = cache {
        // Modules belong to a context, so its id is part of the key (both results are ignored here).
        let mut ctx: CUcontext = std::ptr::null_mut();
        let mut ctx_id = 0u64;
        cuCtxGetCurrent(&mut ctx);
        cuCtxGetId(ctx, &mut ctx_id);
        let key = module_key(ctx_id, c);
        if let Some(&(_, f)) = cache.map.get(&key) {
            function = f;
        } else {
            // The load / lookup results are not checked; a failure surfaces at the launch.
            load_cubin_data(&mut module, c)?;
            cuModuleGetFunction(&mut function, module, c.function_name.as_ptr());
            cache.map.insert(key, (module, function));
        }
    } else {
        load_cubin_data(&mut module, c)?;
        cuModuleGetFunction(&mut function, module, c.function_name.as_ptr());
    }

    let block3 = [c.num_threads_per_cta as u32, 1, 1];
    let grid3 = [grid_x as u32, grid_y as u32, grid_z as u32];
    let cluster3 = [o.cluster_dim_x as u32, o.cluster_dim_y as u32, o.cluster_dim_z as u32];

    // Whether PDL can safely be enabled.
    let pdl_safe = c.options.grid_wait_for_primary_early_exit
        || c.options.grid_wait_for_primary_a
        || c.options.grid_wait_for_primary_b;

    let result = launch_kernel(
        (&raw mut kernel_params).cast(),
        stream,
        c.shared_mem_size,
        function,
        block3,
        grid3,
        cluster3,
        use_pdl && pdl_safe,
    );
    // Without a module cache, unload the module to avoid leaking it.
    if !cached {
        cuModuleUnload(module);
    }
    if result != CUDA_SUCCESS {
        return Ok(result);
    }
    Ok(0)
}
