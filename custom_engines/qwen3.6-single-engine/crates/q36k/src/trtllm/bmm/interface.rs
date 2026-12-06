// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from trtllmGen_bmm_export/BatchedGemmInterface.h and trtllm/gen/CudaKernelLauncher.h, export headers
// distributed with FlashInfer 0.7.4's prebuilt cubins (flashinfer-cubin, batched-GEMM pack
// 8ee504560a86b6c72b8c941d3003e8fb1804b1b6/batched_gemm-fdba669-16ba8ed, https://github.com/flashinfer-ai/flashinfer;
// Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0): translated from C++ to Rust and modified.

//! trtllmGen_bmm_export BatchedGemmInterface.h (BatchedGemmData, BatchedGemmInterface), trtllm/gen/
//! CudaKernelLauncher.h (`launchKernel`), the config table (flashinferMetaInfo.h as blob fimoe/bmm/metainfo.json)
//! and the kernel loading in place of the context-keyed ModuleCache: each config's cubin blob is loaded once per
//! process (cuLibraryLoadData + cuLibraryGetKernel) and resolved per launch in the current context
//! (cuKernelGetFunction).
use std::ffi::{c_void, CStr, CString};
use std::sync::{LazyLock, Mutex};

use super::options::{check_and_update_batched_gemm_options, parse_sm, BatchMode, BatchedGemmOptions, TileScheduler};
use super::params::{set_kernel_params, SetupArgs, MAX_NUM_CTAS};
use crate::ffi::*;
use crate::launch::{launch_raw, LaunchAttr, LaunchConfig};
use crate::trtllm::gen::CudaArch;
use crate::trtllm::Error;

/// BatchedGemmConfig (the members the export reads; mData / mHash / mGenCfg* / mCudaRunner are unused).
#[derive(Clone, Debug)]
pub struct BatchedGemmConfig {
    pub function_name: CString,
    pub shared_mem_size: u32,
    pub num_threads_per_cta: u32,
    pub options: BatchedGemmOptions,
    pub sm: CudaArch,
    /// crate::blobs name of the cubin.
    pub blob: String,
}

const METAINFO: &str = "fimoe/bmm/metainfo.json";

fn load_configs() -> Result<Vec<BatchedGemmConfig>, String> {
    let v: serde_json::Value = crate::blobs::json(METAINFO)?;
    let entries = v["entries"].as_array().ok_or(format!("{METAINFO}: no entries"))?;
    entries
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let err = |what: &str| format!("{METAINFO}[{i}]: {what}");
            let u32_of = |k: &str| {
                e[k].as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .ok_or_else(|| err(&format!("bad {k}")))
            };
            Ok(BatchedGemmConfig {
                function_name: CString::new(e["mFunctionName"].as_str().ok_or_else(|| err("bad mFunctionName"))?)
                    .map_err(|_| err("NUL in mFunctionName"))?,
                shared_mem_size: u32_of("mSharedMemSize")?,
                num_threads_per_cta: u32_of("mNumThreadsPerCTA")?,
                options: BatchedGemmOptions::from_json(&e["mOptions"]).map_err(|x| err(&x))?,
                sm: parse_sm(e["mSm"].as_str().ok_or_else(|| err("bad mSm"))?).map_err(|x| err(&x))?,
                blob: e["blob"].as_str().ok_or_else(|| err("bad blob"))?.to_string(),
            })
        })
        .collect()
}

static CONFIGS: LazyLock<Result<Vec<BatchedGemmConfig>, String>> = LazyLock::new(load_configs);

/// getBatchedGemmConfigs() in table order (tllmGenBatchedGemmList). Err if the metainfo blob is not embedded.
pub fn configs() -> Result<&'static [BatchedGemmConfig], Error> {
    CONFIGS
        .as_ref()
        .map(|v| v.as_slice())
        .map_err(|e| Error::new(e.clone()))
}

/// q36kBatchedGemmKernelName: the config's function name, "" if out of range.
pub fn kernel_name(idx: i64) -> &'static CStr {
    match configs() {
        Ok(c) if idx >= 0 && (idx as u64) < c.len() as u64 => c[idx as usize].function_name.as_c_str(),
        _ => c"",
    }
}

/// Per-config CUkernel (process-wide, context independent) once loaded.
static KERNELS: LazyLock<Mutex<Vec<usize>>> = LazyLock::new(|| Mutex::new(Vec::new()));

/// Why a config's kernel is unavailable: (q36kPreloadBatchedGemmKernels code, CUresult).
fn kernel_of(idx: usize) -> Result<CUkernel, (i32, CUresult)> {
    let cfgs = configs().map_err(|_| (2, CUDA_ERROR_NOT_FOUND))?;
    let mut ks = crate::common::lock(&KERNELS);
    if ks.len() < cfgs.len() {
        ks.resize(cfgs.len(), 0);
    }
    if ks[idx] != 0 {
        return Ok(ks[idx] as CUkernel);
    }
    let cfg = &cfgs[idx];
    let data = crate::blobs::blob(&cfg.blob).ok_or((2, CUDA_ERROR_NOT_FOUND))?;
    let mut lib: CUlibrary = std::ptr::null_mut();
    let np = std::ptr::null_mut();
    let nv = std::ptr::null_mut();
    // SAFETY: `data` is a complete cubin image in .rodata.
    let r = unsafe { cuLibraryLoadData(&mut lib, data.as_ptr().cast(), np, nv, 0, np, nv, 0) };
    if r != CUDA_SUCCESS {
        return Err((2, r));
    }
    let mut k: CUkernel = std::ptr::null_mut();
    // SAFETY: valid library and NUL-terminated name.
    let r = unsafe { cuLibraryGetKernel(&mut k, lib, cfg.function_name.as_ptr()) };
    if r != CUDA_SUCCESS {
        unsafe { cuLibraryUnload(lib) };
        return Err((3, r));
    }
    ks[idx] = k as usize;
    Ok(k)
}

/// The config's CUfunction in the current context.
fn function_of(idx: usize) -> Result<CUfunction, CUresult> {
    let k = kernel_of(idx).map_err(|(_, r)| r)?;
    let mut f: CUfunction = std::ptr::null_mut();
    // SAFETY: valid kernel handle.
    let r = unsafe { cuKernelGetFunction(&mut f, k) };
    if r != CUDA_SUCCESS {
        return Err(r);
    }
    Ok(f)
}

/// q36kPreloadBatchedGemmKernels: 1 if there is no current context, 2 if a cubin fails to load, 3 if a kernel is not
/// found; else every kernel is loaded into the current context (cuKernelGetFunction + cuFuncLoad; a failure there
/// reports 3 / 2) and 0 is returned.
pub(crate) fn preload() -> i32 {
    let mut ctx: CUcontext = std::ptr::null_mut();
    // SAFETY: out-pointers to locals.
    if unsafe { cuCtxGetCurrent(&mut ctx) } != CUDA_SUCCESS || ctx.is_null() {
        return 1;
    }
    let mut id = 0u64;
    if unsafe { cuCtxGetId(ctx, &mut id) } != CUDA_SUCCESS {
        return 1;
    }
    let n = match configs() {
        Ok(c) => c.len(),
        Err(_) => return 2,
    };
    for i in 0..n {
        let k = match kernel_of(i) {
            Ok(k) => k,
            Err((code, _)) => return code,
        };
        let mut f: CUfunction = std::ptr::null_mut();
        if unsafe { cuKernelGetFunction(&mut f, k) } != CUDA_SUCCESS {
            return 3;
        }
        if unsafe { cuFuncLoad(f) } != CUDA_SUCCESS {
            return 2;
        }
    }
    0
}

/// BatchedGemmData::ProblemDimensions.
#[derive(Clone, Debug, Default)]
pub struct ProblemDimensions {
    pub num_batches: i32,
    pub num_tokens: i32,
    pub batch_m: bool,
    pub max_num_ctas_in_token_dim: i32,
    pub batched_m: Vec<i32>,
    pub batched_n: Vec<i32>,
    pub m: i32,
    pub valid_m: i32,
    pub n: i32,
    pub valid_n: i32,
    pub k: i32,
    pub valid_k: i32,
    pub rank: i32,
    pub world_size: i32,
}

/// BatchedGemmData::InputBuffers (null where upstream has nullptr; the members upstream leaves uninitialized are null).
#[derive(Clone, Copy, Debug)]
pub struct InputBuffers {
    pub ptr_a: *const c_void,
    pub ptr_sf_a: *const c_void,
    pub ptr_per_token_sf_a: *const c_void,
    pub ptr_b: *const c_void,
    pub ptr_sf_b: *const c_void,
    pub ptr_per_token_sf_b: *const c_void,
    pub ptr_sparsity_info_a: *const c_void,
    pub ptr_bias: *const c_void,
    pub ptr_permuted_idx_to_bias_row_idx: *const i32,
    pub ptr_scale_c: *const f32,
    pub ptr_scale_act: *const f32,
    pub ptr_scale_gate: *const f32,
    pub ptr_clamp_limit: *const f32,
    pub ptr_gated_act_alpha: *const f32,
    pub ptr_gated_act_beta: *const f32,
    pub ptr_route_map: *const i32,
    pub ptr_num_non_exiting_ctas: *const i32,
    pub ptr_total_num_padded_tokens: *const i32,
    pub ptr_cta_idx_xy_to_batch_idx: *const i32,
    pub ptr_cta_idx_xy_to_mn_limit: *const i32,
    pub ptr_permuted_idx_to_expanded_idx: *const i32,
    pub ptr_multicast_completion_bar_uc: *mut u32,
    pub ptr_multicast_completion_bar_mc: *mut u32,
    pub ptr_expert_weights_ptr: *const c_void,
    pub ptr_dynamic_tile_counter: *mut u32,
}

impl Default for InputBuffers {
    fn default() -> Self {
        let n = std::ptr::null();
        let nm = std::ptr::null_mut();
        InputBuffers {
            ptr_a: n,
            ptr_sf_a: n,
            ptr_per_token_sf_a: n,
            ptr_b: n,
            ptr_sf_b: n,
            ptr_per_token_sf_b: n,
            ptr_sparsity_info_a: n,
            ptr_bias: n,
            ptr_permuted_idx_to_bias_row_idx: n.cast(),
            ptr_scale_c: n.cast(),
            ptr_scale_act: n.cast(),
            ptr_scale_gate: n.cast(),
            ptr_clamp_limit: n.cast(),
            ptr_gated_act_alpha: n.cast(),
            ptr_gated_act_beta: n.cast(),
            ptr_route_map: n.cast(),
            ptr_num_non_exiting_ctas: n.cast(),
            ptr_total_num_padded_tokens: n.cast(),
            ptr_cta_idx_xy_to_batch_idx: n.cast(),
            ptr_cta_idx_xy_to_mn_limit: n.cast(),
            ptr_permuted_idx_to_expanded_idx: n.cast(),
            ptr_multicast_completion_bar_uc: nm,
            ptr_multicast_completion_bar_mc: nm,
            ptr_expert_weights_ptr: n,
            ptr_dynamic_tile_counter: nm,
        }
    }
}

/// BatchedGemmData::OutputBuffers.
#[derive(Clone, Copy, Debug)]
pub struct OutputBuffers {
    pub ptr_c: *mut c_void,
    pub ptr_sf_c: *mut c_void,
}

impl Default for OutputBuffers {
    fn default() -> Self {
        OutputBuffers {
            ptr_c: std::ptr::null_mut(),
            ptr_sf_c: std::ptr::null_mut(),
        }
    }
}

/// BatchedGemmData (value-initialized as `BatchedGemmData gemmData{}` by the runner: mBatchM = true, mWorldSize = 1).
#[derive(Clone, Debug)]
pub struct BatchedGemmData {
    pub problem_dimensions: ProblemDimensions,
    pub input_buffers: InputBuffers,
    pub output_buffers: OutputBuffers,
}

impl Default for BatchedGemmData {
    fn default() -> Self {
        BatchedGemmData {
            problem_dimensions: ProblemDimensions {
                batch_m: true,
                world_size: 1,
                ..Default::default()
            },
            input_buffers: InputBuffers::default(),
            output_buffers: OutputBuffers::default(),
        }
    }
}

/// getOptionsFromConfigAndData.
pub fn get_options_from_config_and_data(config: &BatchedGemmConfig, data: &BatchedGemmData) -> BatchedGemmOptions {
    let d = &data.problem_dimensions;
    let mut options = config.options.clone();
    options.m = d.m;
    options.n = d.n;
    options.k = d.k;
    options.valid_m = d.valid_m;
    options.valid_n = d.valid_n;
    options.valid_k = d.valid_k;
    options.batched_m = d.batched_m.clone();
    options.batched_n = d.batched_n.clone();
    options.batch_mode = if d.batch_m {
        BatchMode::BatchM
    } else {
        BatchMode::BatchN
    };
    options.num_batches = d.num_batches;
    options.num_tokens = d.num_tokens;
    options
}

/// isValidConfig: checkAndUpdateBatchedGemmOptions(options, config.mSm, 1, false).
pub fn is_valid_config(config: &BatchedGemmConfig, data: &BatchedGemmData) -> bool {
    let mut options = get_options_from_config_and_data(config, data);
    check_and_update_batched_gemm_options(&mut options, config.sm, 1, false)
}

/// getFixedGridDim (multiProcessorOccupancy = 1).
pub fn get_fixed_grid_dim(options: &BatchedGemmOptions, multi_processor_count: i32) -> (i32, i32, i32) {
    let cluster_size_xy = options.cluster_dim_x * options.cluster_dim_y;
    let mut num_ctas_xy = multi_processor_count / options.num_slices_for_split_k;
    num_ctas_xy = (num_ctas_xy / cluster_size_xy) * cluster_size_xy;
    num_ctas_xy *= 1;
    (num_ctas_xy, 1, options.num_slices_for_split_k)
}

/// getGridDim (std::invalid_argument / std::bad_optional_access -> Err).
pub fn get_grid_dim(
    options: &BatchedGemmOptions,
    max_num_ctas_in_batch_dim: Option<i32>,
) -> Result<(i32, i32, i32), Error> {
    let batch_m = options.batch_mode == BatchMode::BatchM;
    let cluster_dim_in_batch_dim = if batch_m {
        options.cluster_dim_x
    } else {
        options.cluster_dim_y
    };

    let mut num_ctas_batch = 0i32;
    if options.is_static_batch {
        for bi in 0..options.num_batches as usize {
            num_ctas_batch += if batch_m {
                super::options::div_up(options.batched_m[bi], options.tile_m * options.cluster_dim_x)
                    * options.cluster_dim_x
            } else {
                super::options::div_up(options.batched_n[bi], options.tile_n * options.cluster_dim_y)
                    * options.cluster_dim_y
            };
        }
    } else if (options.enables_early_exit || options.enables_delayed_early_exit) && options.num_tokens != 0 {
        let v = max_num_ctas_in_batch_dim.ok_or_else(|| Error::new("bad optional access".into()))?;
        num_ctas_batch = v * cluster_dim_in_batch_dim;
    } else {
        return Err(Error::new("Invalid combination of options".into()));
    }

    let mut num_ctas_tile = if batch_m {
        super::options::div_up(options.n, options.tile_n)
    } else {
        super::options::div_up(options.m, options.tile_m)
    };
    if batch_m {
        num_ctas_tile = super::options::div_up_mul(num_ctas_tile, options.cluster_dim_y);
    } else {
        num_ctas_tile = super::options::div_up_mul(num_ctas_tile, options.cluster_dim_x);
    }
    let num_ctas_inner = options.num_slices_for_split_k;
    Ok((num_ctas_batch, num_ctas_tile, num_ctas_inner))
}

/// getLaunchGrid.
pub fn get_launch_grid(
    options: &BatchedGemmOptions,
    max_num_ctas_in_batch_dim: Option<i32>,
    multi_processor_count: i32,
) -> Result<[i32; 3], Error> {
    let batch_m = options.batch_mode == BatchMode::BatchM;
    let is_fixed_grid_dim = options.tile_scheduler == TileScheduler::StaticPersistent
        || options.tile_scheduler == TileScheduler::PersistentSm90;
    let (b, t, i) = if is_fixed_grid_dim {
        get_fixed_grid_dim(options, multi_processor_count)
    } else {
        get_grid_dim(options, max_num_ctas_in_batch_dim)?
    };
    Ok(if is_fixed_grid_dim || batch_m {
        [b, t, i]
    } else {
        [t, b, i]
    })
}

/// getNumCtas.
pub fn get_num_ctas(options: &BatchedGemmOptions, max_num_ctas_in_batch_dim: Option<i32>) -> Result<i32, Error> {
    let (d0, d1, d2) = get_grid_dim(options, max_num_ctas_in_batch_dim)?;
    Ok(d0 * d1 * d2)
}

/// getSizePaddedToAlignment.
fn get_size_padded_to_alignment(size: usize, alignment: usize) -> usize {
    (size.wrapping_add(alignment - 1)) & !(alignment - 1)
}

/// getWorkspaceSizesInBytes (int intermediate arithmetic, then size_t).
pub fn get_workspace_sizes_in_bytes(config: &BatchedGemmConfig, data: &BatchedGemmData) -> Vec<usize> {
    let mut workspace_sizes = Vec::new();
    let options = get_options_from_config_and_data(config, data);

    if options.use_deep_seek_fp8 && options.fused_act {
        let mut total_num_padded_tokens = 0i32;
        let batch_m = options.batch_mode == BatchMode::BatchM;
        if !options.enables_early_exit || options.num_tokens == 0 {
            for bi in 0..options.num_batches as usize {
                total_num_padded_tokens += if batch_m {
                    super::options::div_up_mul(options.batched_m[bi], options.tile_m * options.cluster_dim_x)
                } else {
                    super::options::div_up_mul(options.batched_n[bi], options.tile_n * options.cluster_dim_y)
                };
            }
        } else {
            let tile_tokens_dim = if batch_m {
                options.tile_m * options.cluster_dim_x
            } else {
                options.tile_n * options.cluster_dim_y
            };
            total_num_padded_tokens = data.problem_dimensions.max_num_ctas_in_token_dim * tile_tokens_dim;
        }
        // Get options from config.
        let options = &config.options;

        let token_tile = if batch_m {
            options.tile_m * options.cluster_dim_x
        } else {
            options.tile_n * options.cluster_dim_y
        };

        let num_tokens = total_num_padded_tokens;
        let intermediate_dim = if batch_m { options.n } else { options.m };
        let intermediate_tile = if batch_m { options.tile_n } else { options.tile_m };

        let num_bytes_row_max =
            (intermediate_dim.wrapping_mul(total_num_padded_tokens) / 128) as i64 as usize * std::mem::size_of::<f32>();

        let num_tiles_token = num_tokens / token_tile;
        let num_tiles_int = intermediate_dim / intermediate_tile;
        let num_bytes_row_max_bars =
            (num_tiles_token.wrapping_mul(num_tiles_int) / 2) as i64 as usize * std::mem::size_of::<u32>();

        workspace_sizes.push(get_size_padded_to_alignment(num_bytes_row_max, 1024));
        workspace_sizes.push(get_size_padded_to_alignment(num_bytes_row_max_bars, 1024));
    }

    if options.tile_scheduler == TileScheduler::PersistentSm90 {
        workspace_sizes.push(std::mem::size_of::<u32>());
    }
    workspace_sizes
}

/// getWorkspaceSizeInBytes: std::accumulate with an `int` init (each partial sum truncated to int).
pub fn get_workspace_size_in_bytes(config: &BatchedGemmConfig, data: &BatchedGemmData) -> usize {
    let sizes = get_workspace_sizes_in_bytes(config, data);
    let size = sizes
        .iter()
        .fold(0i32, |acc, &x| (acc as i64 as usize).wrapping_add(x) as i32);
    if size > 0 {
        (size + 1023) as i64 as usize
    } else {
        0
    }
}

/// alignPtr.
fn align_ptr(p: usize, alignment: usize) -> usize {
    (p.wrapping_add(alignment - 1)) & !(alignment - 1)
}

/// trtllm::gen::launchKernel (bmm CudaKernelLauncher.h, no TLLM_TEST): the CUresult.
///
/// # Safety
/// `f` is a valid function of the current context and `params` matches its single parameter.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_kernel(
    params: *mut c_void,
    stream: CUstream,
    smem_size: i32,
    f: CUfunction,
    block3: [u32; 3],
    grid3: [u32; 3],
    cluster3: [u32; 3],
    enables_pdl: bool,
) -> CUresult {
    if smem_size > 48 * 1024 {
        let r = cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_size);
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
        let r = cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1);
        if r != CUDA_SUCCESS {
            return r;
        }
    }
    let mut kernel_params = [params];
    launch_raw(f, &cfg, &mut kernel_params)
}

/// Pinned host word of the dynamic tile counter (upstream's function-local static `pinnedCounterValue_`).
static PINNED_COUNTER: Mutex<usize> = Mutex::new(0);

/// BatchedGemmInterface::run with the module cache (`config_index` selects the loaded kernel). Ok(status): 0, 1 for
/// a failed memset / pinned alloc / copy, or the launch CUresult; Err for an upstream exception.
///
/// # Safety
/// The data pointers must be valid for the kernel; `workspace` must hold getWorkspaceSizeInBytes bytes.
pub unsafe fn run(
    config_index: usize,
    workspace: *mut c_void,
    data: &BatchedGemmData,
    stream: CUstream,
    multi_processor_count: i32,
    use_pdl: bool,
    pinned_host_buffer: *mut c_void,
) -> Result<i32, Error> {
    let config = &configs()?[config_index];
    let options = get_options_from_config_and_data(config, data);
    let ib = &data.input_buffers;
    let pd = &data.problem_dimensions;

    let batch_m = options.batch_mode == BatchMode::BatchM;
    let use_deep_seek_fp8 = options.use_deep_seek_fp8
        && options.dtype_a == crate::trtllm::gen::Dtype::E4m3
        && options.dtype_b == crate::trtllm::gen::Dtype::E4m3;
    let (num_cta_batch, _num_cta_tile, _num_cta_inner) = get_grid_dim(&options, Some(pd.max_num_ctas_in_token_dim))?;
    let workspace_sizes = get_workspace_sizes_in_bytes(config, data);
    let mut d_ptr_row_max: *mut f32 = std::ptr::null_mut();
    let mut d_ptr_row_max_bars: *mut u32 = std::ptr::null_mut();

    if use_deep_seek_fp8 && options.fused_act {
        d_ptr_row_max = align_ptr(workspace as usize, 1024) as *mut f32;
        d_ptr_row_max_bars = align_ptr((d_ptr_row_max as usize).wrapping_add(workspace_sizes[0]), 1024) as *mut u32;
        let err = cuMemsetD8Async(d_ptr_row_max_bars as CUdeviceptr, 0, workspace_sizes[1], stream);
        if err != CUDA_SUCCESS {
            return Ok(1);
        }
    }

    if !ib.ptr_dynamic_tile_counter.is_null() {
        let (b, t, _) = get_fixed_grid_dim(&options, multi_processor_count);
        let mut pinned = crate::common::lock(&PINNED_COUNTER);
        if !pinned_host_buffer.is_null() {
            *pinned = pinned_host_buffer as usize;
        }
        if pinned_host_buffer.is_null() && *pinned == 0 {
            let mut p: *mut c_void = std::ptr::null_mut();
            let err = cuMemAllocHost(&mut p, std::mem::size_of::<u32>());
            if err != CUDA_SUCCESS {
                return Ok(1);
            }
            *pinned = p as usize;
        }
        *(*pinned as *mut u32) = (b * t) as u32;
        let err = cuMemcpyHtoDAsync(
            ib.ptr_dynamic_tile_counter as CUdeviceptr,
            *pinned as *const c_void,
            std::mem::size_of::<u32>(),
            stream,
        );
        if err != CUDA_SUCCESS {
            return Ok(1);
        }
    }

    let mut kernel_params = set_kernel_params(
        &options,
        batch_m,
        &SetupArgs {
            ptr_a: ib.ptr_a,
            ptr_b: ib.ptr_b,
            ptr_c: data.output_buffers.ptr_c,
            d_sf_a: ib.ptr_sf_a,
            d_sf_b: ib.ptr_sf_b,
            ptr_per_token_sf_a: ib.ptr_per_token_sf_a,
            ptr_per_token_sf_b: ib.ptr_per_token_sf_b,
            ptr_sparsity_info_a: ib.ptr_sparsity_info_a,
            ptr_bias: ib.ptr_bias,
            ptr_permuted_idx_to_bias_row_idx: ib.ptr_permuted_idx_to_bias_row_idx,
            d_sf_c: data.output_buffers.ptr_sf_c,
            ptr_scale_c: ib.ptr_scale_c,
            ptr_scale_act: ib.ptr_scale_act,
            ptr_scale_gate: ib.ptr_scale_gate,
            ptr_clamp_limit: ib.ptr_clamp_limit,
            ptr_gated_act_alpha: ib.ptr_gated_act_alpha,
            ptr_gated_act_beta: ib.ptr_gated_act_beta,
            route_map: ib.ptr_route_map,
            row_max: d_ptr_row_max,
            row_max_bars: d_ptr_row_max_bars,
            rank: pd.rank,
            world_size: pd.world_size,
            ptr_multicast_completion_bar_uc: ib.ptr_multicast_completion_bar_uc,
            ptr_multicast_completion_bar_mc: ib.ptr_multicast_completion_bar_mc,
            permuted_idx_to_expanded_idx: ib.ptr_permuted_idx_to_expanded_idx,
            expert_weights_ptr: ib.ptr_expert_weights_ptr,
            ptr_num_non_exiting_ctas: ib.ptr_num_non_exiting_ctas,
            ptr_total_num_padded_tokens: ib.ptr_total_num_padded_tokens,
            ptr_cta_idx_xy_to_batch_idx: ib.ptr_cta_idx_xy_to_batch_idx,
            ptr_cta_idx_xy_to_mn_limit: ib.ptr_cta_idx_xy_to_mn_limit,
            max_num_ctas: num_cta_batch,
            ptr_dynamic_tile_counter: ib.ptr_dynamic_tile_counter,
        },
    )?;
    let _ = MAX_NUM_CTAS;

    let grid = get_launch_grid(&options, Some(pd.max_num_ctas_in_token_dim), multi_processor_count)?;

    // Module cache: the config's kernel in the current context. A load error is not reported separately; the
    // failing CUresult is the launch result.
    let f = match function_of(config_index) {
        Ok(f) => f,
        Err(r) => return Ok(r),
    };

    let block3 = [config.num_threads_per_cta, 1, 1];
    let grid3 = [grid[0] as u32, grid[1] as u32, grid[2] as u32];
    let cluster3 = [
        options.cluster_dim_x as u32,
        options.cluster_dim_y as u32,
        options.cluster_dim_z as u32,
    ];

    let pdl_safe = config.options.grid_wait_for_primary_routing
        || config.options.grid_wait_for_primary_early_exit
        || config.options.grid_wait_for_primary_a
        || config.options.grid_wait_for_primary_b
        || config.options.fine_grained_consumer_a
        || config.options.fine_grained_consumer_b;

    let result = launch_kernel(
        (&mut *kernel_params as *mut super::params::KernelParams).cast(),
        stream,
        config.shared_mem_size as i32,
        f,
        block3,
        grid3,
        cluster3,
        use_pdl && pdl_safe,
    );
    if result != CUDA_SUCCESS {
        return Ok(result);
    }
    Ok(0)
}
