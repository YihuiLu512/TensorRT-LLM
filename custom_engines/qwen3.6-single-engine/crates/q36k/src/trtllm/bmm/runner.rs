// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from FlashInfer 0.7.4 include/flashinfer/trtllm/batched_gemm/KernelRunner.h and
// csrc/trtllm_batched_gemm_runner.cu (https://github.com/flashinfer-ai/flashinfer, Copyright (c) 2020-2025, NVIDIA
// CORPORATION, Apache-2.0): translated from C++ to Rust and modified.

//! batched_gemm/KernelRunner.h + src/trtllm_batched_gemm_runner.cu (TrtllmGenBatchedGemmRunner), compiled with
//! TLLM_RUBIN_FEATURES (Sm107a cubins run on sm107). FLASHINFER_CHECK / FLASHINFER_ERROR failures return the
//! flashinfer::Error what() text: "Error in function '<func>' at <file>:<line>: <message>".
use std::cell::RefCell;
use std::cmp::Ordering;
use std::ffi::c_void;

use super::interface::{self, configs, BatchedGemmConfig, BatchedGemmData};
use super::options::{BiasType, FusedBiasShuffleMode, MatrixLayout, RouteImpl, TileScheduler};
use crate::ffi::*;
use crate::trtllm::gen::{CudaArch, Dtype, SfLayout};
use crate::trtllm::Error;

/// tensorrt_llm::kernels::ActType (KernelRunner.h).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(i32)]
pub enum ActType {
    SwiGlu = 0,
    GeGlu = 1,
    SiTuGlu = 2,
    None = 3,
    SwiGluStep = 4,
}

/// tensorrt_llm::kernels::EltwiseActType (KernelRunner.h).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(i32)]
pub enum EltwiseActType {
    None = 0,
    Gelu = 1,
    Relu2 = 2,
}

/// TrtllmGenBatchedGemmRunnerOptions.
#[derive(Clone, Copy, Debug)]
pub struct RunnerOptions {
    pub dtype_a: Dtype,
    pub dtype_b: Dtype,
    pub dtype_c: Dtype,
    pub act_type: ActType,
    pub eltwise_act_type: EltwiseActType,
    pub deep_seek_fp8: bool,
    pub fused_act: bool,
    pub route_act: bool,
    pub static_batch: bool,
    pub transpose_mma_output: bool,
    pub tile_size: i32,
    pub epilogue_tile_m: i32,
    pub use_shuffled_matrix: bool,
    pub weight_layout: MatrixLayout,
    pub bias_type: BiasType,
    pub fused_bias_shuffle_mode: FusedBiasShuffleMode,
    pub bias_dtype: Dtype,
    pub use_per_token_scaling: bool,
    pub per_token_sf_dtype: Dtype,
    pub use_per_channel_scaling: bool,
}

/// The arguments of the generic TrtllmGenBatchedGemmRunner::run, in upstream order.
#[derive(Clone, Copy, Debug)]
pub struct RunArgs<'a> {
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub batched_tokens: &'a [i32],
    pub num_tokens: i32,
    pub num_batches: i32,
    pub max_num_ctas_in_batch_dim: i32,
    pub a: *const c_void,
    pub sf_a: *const c_void,
    pub b: *const c_void,
    pub sf_b: *const c_void,
    pub per_tokens_sf_a: *const c_void,
    pub per_tokens_sf_b: *const c_void,
    pub scale_c: *const f32,
    pub scale_gate_c: *const f32,
    pub bias: *const f32,
    pub gated_act_alpha: *const f32,
    pub gated_act_beta: *const f32,
    pub clamp_limit: *const f32,
    pub c: *mut c_void,
    pub out_sf_c: *mut c_void,
    pub route_map: *const i32,
    pub total_num_padded_tokens: *const i32,
    pub cta_idx_xy_to_batch_idx: *const i32,
    pub cta_idx_xy_to_mn_limit: *const i32,
    pub num_non_exiting_ctas: *const i32,
    pub permuted_idx_to_bias_row_idx: *const i32,
    pub workspace: *mut c_void,
    pub stream: CUstream,
    pub device: i32,
    pub config_index: i32,
    pub enable_pdl: bool,
    pub valid_m: i32,
    pub valid_n: i32,
    pub valid_k: i32,
}

/// Location of the runner checks in error texts (the vendored FlashInfer MoE runner source).
const RUNNER_FILE: &str = "flashinfer_moe/src/trtllm_batched_gemm_runner.cu";

/// flashinfer::Error(func, __FILE__, line, message).what().
fn fi_error(func: &str, line: u32, msg: impl std::fmt::Display) -> Error {
    Error::new(format!("Error in function '{func}' at {RUNNER_FILE}:{line}: {msg}"))
}

/// isArchCompatible (TLLM_RUBIN_FEATURES).
fn is_arch_compatible(sm_version: i32, cubin_arch: CudaArch) -> bool {
    match cubin_arch {
        CudaArch::Sm100a => sm_version == 100,
        CudaArch::Sm100f => sm_version == 100 || sm_version == 103,
        CudaArch::Sm103a => sm_version == 103,
        CudaArch::Sm107a => sm_version == 107,
        _ => false,
    }
}

/// checkPassingConfigIndex.
fn check_passing_config_index(passing: &[i64], config_index: i32) -> Result<(), Error> {
    if !passing.contains(&i64::from(config_index)) {
        return Err(fi_error(
            "checkPassingConfigIndex",
            77,
            format!(
                "Config index {config_index} is not in this runner's compatible config set (device architecture or \
                 GEMM options mismatch)"
            ),
        ));
    }
    Ok(())
}

fn device_attr(attr: i32, dev: CUdevice) -> i32 {
    let mut v = 0;
    // SAFETY: out-pointer.
    unsafe { cuDeviceGetAttribute(&mut v, attr, dev) };
    v
}

/// getSMVersion.
fn get_sm_version() -> i32 {
    let d = crate::common::current_device().unwrap_or(0);
    device_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, d) * 10
        + device_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, d)
}

/// tensorrt_llm::common::getMultiProcessorCount.
fn get_multi_processor_count() -> i32 {
    crate::common::sm_count().unwrap_or(0)
}

/// prioritizePredefinedConfigs.
pub fn prioritize_predefined_configs(
    _m: i32,
    n: i32,
    k: i32,
    sorted_indices: &[i64],
    configs: &[BatchedGemmConfig],
) -> Vec<i64> {
    if n == 0 && k == 0 {
        let pred = |c: &BatchedGemmConfig| {
            let o = &c.options;
            o.num_stages_a == 4
                && o.num_stages_b == 4
                && o.num_stages_mma == 2
                && o.tile_k == 256
                && o.tile_scheduler == TileScheduler::Persistent
        };
        let mut out: Vec<i64> = sorted_indices
            .iter()
            .copied()
            .filter(|&i| pred(&configs[i as usize]))
            .collect();
        for &i in sorted_indices {
            if !out.contains(&i) {
                out.push(i);
            }
        }
        out
    } else {
        sorted_indices.to_vec()
    }
}

/// TrtllmGenBatchedGemmRunner.
#[derive(Clone, Debug)]
pub struct BatchedGemmRunner {
    options: RunnerOptions,
    passing_config_indices: Vec<i64>,
}

impl BatchedGemmRunner {
    /// The constructor: filters the config table by the options and the current device's SM version.
    pub fn new(o: RunnerOptions) -> Result<Self, Error> {
        let configs = configs()?;
        let mut passing = Vec::new();
        let sm_version = get_sm_version();

        for (i, config) in configs.iter().enumerate() {
            let options = &config.options;
            let tile_size = if o.transpose_mma_output {
                options.tile_n
            } else {
                options.tile_m
            };
            if options.dtype_a == o.dtype_a
                && options.dtype_b == o.dtype_b
                && options.dtype_c == o.dtype_c
                && options.use_deep_seek_fp8 == o.deep_seek_fp8
                && options.transpose_mma_output == o.transpose_mma_output
                && (options.route_impl != RouteImpl::NoRoute) == o.route_act
                && options.fused_act == o.fused_act
                && options.is_static_batch == o.static_batch
                && tile_size == o.tile_size
                && options.use_shuffled_matrix == o.use_shuffled_matrix
                && options.layout_a == o.weight_layout
            {
                if o.bias_type == BiasType::None && options.bias_type == BiasType::Mn {
                    continue;
                }
                if o.bias_type != BiasType::None {
                    if options.bias_type != o.bias_type {
                        continue;
                    }
                    if options.fused_bias_shuffle_mode != o.fused_bias_shuffle_mode {
                        continue;
                    }
                    if options.bias_dtype != o.bias_dtype {
                        continue;
                    }
                }
                let uses_per_token_scaling = if options.transpose_mma_output {
                    options.use_per_token_sf_b
                } else {
                    options.use_per_token_sf_a
                };
                if o.use_per_token_scaling {
                    if !uses_per_token_scaling {
                        continue;
                    }
                    if options.per_token_sf_dtype != o.per_token_sf_dtype {
                        continue;
                    }
                }
                // strstr(mFunctionName, "E2m1xFp32").
                if config.function_name.to_bytes().windows(9).any(|w| w == b"E2m1xFp32") {
                    continue;
                }
                let uses_per_channel_scaling = if options.transpose_mma_output {
                    options.use_per_token_sf_a
                } else {
                    options.use_per_token_sf_b
                };
                if uses_per_channel_scaling != o.use_per_channel_scaling {
                    continue;
                }
                if options.fused_act && options.act_type as i32 != o.act_type as i32 {
                    continue;
                }
                if options.eltwise_act_type as i64 != o.eltwise_act_type as i64 {
                    continue;
                }
                if !is_arch_compatible(sm_version, config.sm) {
                    continue;
                }
                if sm_version == 103 && options.patch_f2fp && config.sm != CudaArch::Sm103a {
                    continue;
                }
                if o.transpose_mma_output && options.epilogue_tile_m == o.epilogue_tile_m {
                    passing.push(i as i64);
                }
            }
        }

        if passing.is_empty() {
            let any_arch_compatible = configs.iter().any(|c| is_arch_compatible(sm_version, c.sm));
            if !any_arch_compatible {
                return Err(fi_error(
                    "TrtllmGenBatchedGemmRunner",
                    218,
                    format!(
                        "The trtllm-gen batched GEMM cubin manifest contains no kernels runnable on sm{sm_version}; \
                         this backend currently ships cubins for sm100, sm103 and sm107."
                    ),
                ));
            }
            if o.fused_act && o.act_type == ActType::SwiGluStep {
                let any_step_compatible = configs.iter().any(|c| {
                    c.options.fused_act
                        && c.options.act_type as i32 == ActType::SwiGluStep as i32
                        && is_arch_compatible(sm_version, c.sm)
                });
                if !any_step_compatible {
                    return Err(fi_error(
                        "TrtllmGenBatchedGemmRunner",
                        230,
                        "SwiGLUStep requires trtllm-gen batched-GEMM cubins with the StepFun epilogue (export \
                         7.0.5.0.4.0 or later); the current artifact contains no StepFun kernels.",
                    ));
                }
            }
            let b = |x: bool| i32::from(x);
            return Err(fi_error(
                "TrtllmGenBatchedGemmRunner",
                254,
                format!(
                    "No kernel found for the given options: mDtypeA: {}, mDtypeB: {}, mDtypeC: {}, mUseDeepSeekFp8: {}, \
                     mActType: {}, mEltwiseActType: {}, mTransposeMmaOutput: {}, mRouteAct: {}, mFusedAct: {}, \
                     mIsStaticBatch: {}, mTileSize: {}, mBiasType: {}, mFusedBiasShuffleMode: {}, mBiasDtype: {}, \
                     mUsePerTokenScaling: {}, mPerTokenSfDtype: {}, mUsePerChannelScaling: {}",
                    o.dtype_a.to_str(),
                    o.dtype_b.to_str(),
                    o.dtype_c.to_str(),
                    b(o.deep_seek_fp8),
                    o.act_type as i64,
                    o.eltwise_act_type as i64,
                    b(o.transpose_mma_output),
                    b(o.route_act),
                    b(o.fused_act),
                    b(o.static_batch),
                    o.tile_size,
                    o.bias_type as i64,
                    o.fused_bias_shuffle_mode as i64,
                    o.bias_dtype.to_str(),
                    b(o.use_per_token_scaling),
                    o.per_token_sf_dtype.to_str(),
                    b(o.use_per_channel_scaling)
                ),
            ));
        }
        Ok(BatchedGemmRunner {
            options: o,
            passing_config_indices: passing,
        })
    }

    /// getPassingConfigIndices.
    pub fn passing_config_indices(&self) -> &[i64] {
        &self.passing_config_indices
    }

    /// The BatchedGemmData the query functions build (dims only).
    #[allow(clippy::too_many_arguments)]
    fn query_data(
        &self,
        m: i32,
        n: i32,
        k: i32,
        batched_tokens: &[i32],
        num_tokens: i32,
        num_batches: i32,
        max_num_ctas_in_batch_dim: i32,
    ) -> BatchedGemmData {
        let t = self.options.transpose_mma_output;
        let mut d = BatchedGemmData::default();
        let p = &mut d.problem_dimensions;
        p.num_batches = num_batches;
        p.num_tokens = num_tokens;
        p.batch_m = !t;
        p.batched_m = if t { Vec::new() } else { batched_tokens.to_vec() };
        p.batched_n = if t { batched_tokens.to_vec() } else { Vec::new() };
        p.m = if t { n } else { m };
        p.n = if t { m } else { n };
        p.k = k;
        p.rank = 0;
        p.world_size = 1;
        p.max_num_ctas_in_token_dim = max_num_ctas_in_batch_dim;
        p.valid_m = p.m;
        p.valid_n = p.n;
        p.valid_k = p.k;
        d
    }

    /// getSfLayoutB.
    pub fn get_sf_layout_b(&self, config_index: i32) -> Result<SfLayout, Error> {
        check_passing_config_index(&self.passing_config_indices, config_index)?;
        Ok(configs()?[config_index as usize].options.sf_layout_b)
    }

    /// getWorkspaceSizeInBytes.
    #[allow(clippy::too_many_arguments)]
    pub fn get_workspace_size_in_bytes(
        &self,
        m: i32,
        n: i32,
        k: i32,
        batched_tokens: &[i32],
        num_tokens: i32,
        num_batches: i32,
        max_num_ctas_in_batch_dim: i32,
        config_index: i32,
    ) -> Result<usize, Error> {
        check_passing_config_index(&self.passing_config_indices, config_index)?;
        let d = self.query_data(
            m,
            n,
            k,
            batched_tokens,
            num_tokens,
            num_batches,
            max_num_ctas_in_batch_dim,
        );
        Ok(interface::get_workspace_size_in_bytes(
            &configs()?[config_index as usize],
            &d,
        ))
    }

    /// The generic run().
    pub fn run(&self, a: &RunArgs) -> Result<(), Error> {
        let configs = configs()?;
        let num_configs = configs.len();
        let t = self.options.transpose_mma_output;

        if !(a.config_index >= 0 && (a.config_index as usize) < num_configs) {
            return Err(fi_error(
                "run",
                313,
                format!(
                    "Config index{}is out of range; the manifest has{}configs",
                    a.config_index, num_configs
                ),
            ));
        }
        check_passing_config_index(&self.passing_config_indices, a.config_index)?;
        let config_index = a.config_index as usize;
        let config = &configs[config_index];

        if a.num_batches <= 0 {
            return Err(fi_error("run", 320, "Batched GEMM requires numBatches > 0"));
        }
        if !self.options.static_batch {
            if a.total_num_padded_tokens.is_null() {
                return Err(fi_error(
                    "run",
                    322,
                    "Batched GEMM with dynamic batching requires totalNumPaddedTokens",
                ));
            }
            if a.cta_idx_xy_to_batch_idx.is_null() {
                return Err(fi_error(
                    "run",
                    324,
                    "Batched GEMM with dynamic batching requires ctaIdxXyToBatchIdx",
                ));
            }
            if a.cta_idx_xy_to_mn_limit.is_null() {
                return Err(fi_error(
                    "run",
                    326,
                    "Batched GEMM with dynamic batching requires ctaIdxXyToMnLimit",
                ));
            }
            if a.num_non_exiting_ctas.is_null() {
                return Err(fi_error(
                    "run",
                    328,
                    "Batched GEMM with dynamic batching requires numNonExitingCtas",
                ));
            }
        }
        if !self.options.static_batch && a.num_tokens != 0 && a.max_num_ctas_in_batch_dim <= 0 {
            return Err(fi_error(
                "run",
                333,
                "Batched GEMM with dynamic batching requires maxNumCtasInBatchDim > 0",
            ));
        }
        if self.options.route_act {
            if a.route_map.is_null() {
                return Err(fi_error("run", 338, "Batched GEMM with routeAct requires routeMap"));
            }
            if a.num_tokens <= 0 {
                return Err(fi_error(
                    "run",
                    339,
                    "Batched GEMM with routeAct requires numTokens > 0",
                ));
            }
        }

        let mut d = BatchedGemmData::default();
        {
            let p = &mut d.problem_dimensions;
            p.num_batches = a.num_batches;
            p.num_tokens = a.num_tokens;
            p.batch_m = !t;
            p.batched_m = if t { Vec::new() } else { a.batched_tokens.to_vec() };
            p.batched_n = if t { a.batched_tokens.to_vec() } else { Vec::new() };
            p.m = if t { a.n } else { a.m };
            p.n = if t { a.m } else { a.n };
            p.k = a.k;
            p.valid_m = p.m;
            p.valid_n = p.n;
            p.valid_k = p.k;
            p.rank = 0;
            p.world_size = 1;
        }
        {
            let ib = &mut d.input_buffers;
            ib.ptr_a = if t { a.b } else { a.a };
            ib.ptr_sf_a = if t { a.sf_b } else { a.sf_a };
            ib.ptr_b = if t { a.a } else { a.b };
            ib.ptr_sf_b = if t { a.sf_a } else { a.sf_b };
            ib.ptr_scale_c = a.scale_c;
            ib.ptr_scale_gate = a.scale_gate_c;
            ib.ptr_scale_act = a.scale_gate_c;
            ib.ptr_per_token_sf_a = if t { a.per_tokens_sf_b } else { a.per_tokens_sf_a };
            ib.ptr_per_token_sf_b = if t { a.per_tokens_sf_a } else { a.per_tokens_sf_b };
            ib.ptr_bias = a.bias.cast();
            ib.ptr_gated_act_alpha = a.gated_act_alpha;
            ib.ptr_gated_act_beta = a.gated_act_beta;
            ib.ptr_clamp_limit = a.clamp_limit;
            ib.ptr_route_map = a.route_map;
            ib.ptr_total_num_padded_tokens = a.total_num_padded_tokens;
            ib.ptr_cta_idx_xy_to_batch_idx = a.cta_idx_xy_to_batch_idx;
            ib.ptr_cta_idx_xy_to_mn_limit = a.cta_idx_xy_to_mn_limit;
            ib.ptr_num_non_exiting_ctas = a.num_non_exiting_ctas;
            ib.ptr_permuted_idx_to_bias_row_idx = a.permuted_idx_to_bias_row_idx;
        }
        d.problem_dimensions.max_num_ctas_in_token_dim = a.max_num_ctas_in_batch_dim;
        d.output_buffers.ptr_c = a.c;
        d.output_buffers.ptr_sf_c = a.out_sf_c;

        let multi_processor_count = device_attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, a.device);

        let logical_valid_m = if a.valid_m >= 0 { a.valid_m } else { a.m };
        let logical_valid_n = if a.valid_n >= 0 { a.valid_n } else { a.n };
        let logical_valid_k = if a.valid_k >= 0 { a.valid_k } else { a.k };
        if !(logical_valid_m >= 0 && logical_valid_m <= a.m) {
            return Err(fi_error(
                "run",
                403,
                format!("validM ({logical_valid_m}) must be in [0, m={}]", a.m),
            ));
        }
        if !(logical_valid_n >= 0 && logical_valid_n <= a.n) {
            return Err(fi_error(
                "run",
                405,
                format!("validN ({logical_valid_n}) must be in [0, n={}]", a.n),
            ));
        }
        if !(logical_valid_k >= 0 && logical_valid_k <= a.k) {
            return Err(fi_error(
                "run",
                407,
                format!("validK ({logical_valid_k}) must be in [0, k={}]", a.k),
            ));
        }
        d.problem_dimensions.valid_m = if t { logical_valid_n } else { logical_valid_m };
        d.problem_dimensions.valid_n = if t { logical_valid_m } else { logical_valid_n };
        d.problem_dimensions.valid_k = logical_valid_k;

        // runInitBeforeWorldSync: no-op.
        // SAFETY: the caller's buffers.
        let err = unsafe {
            interface::run(
                config_index,
                a.workspace,
                &d,
                a.stream,
                multi_processor_count,
                a.enable_pdl,
                std::ptr::null_mut(),
            )?
        };
        if err != 0 {
            return Err(fi_error(
                "run",
                421,
                format!(
                    "Error occurred when running GEMM! (numBatches: {}, GemmMNK: {} {} {}, Kernel: {})",
                    a.num_batches,
                    a.m,
                    a.n,
                    a.k,
                    config.function_name.to_string_lossy()
                ),
            ));
        }
        Ok(())
    }

    /// getValidConfigIndices.
    #[allow(clippy::too_many_arguments)]
    pub fn get_valid_config_indices(
        &self,
        m: i32,
        n: i32,
        k: i32,
        batched_tokens: &[i32],
        num_tokens: i32,
        num_batches: i32,
        max_num_ctas_in_batch_dim: i32,
    ) -> Result<Vec<i64>, Error> {
        let configs = configs()?;
        let multi_processor_count = get_multi_processor_count();
        let d = self.query_data(
            m,
            n,
            k,
            batched_tokens,
            num_tokens,
            num_batches,
            max_num_ctas_in_batch_dim,
        );

        // A throw inside the comparator (getNumCtas -> getGridDim) leaves std::sort through the exception.
        let thrown: RefCell<Option<Error>> = RefCell::new(None);
        let less = |idx0: i64, idx1: i64| -> bool {
            let oa = &configs[idx0 as usize].options;
            let ob = &configs[idx1 as usize].options;
            let size_k = d.problem_dimensions.k;

            if oa.tile_k != ob.tile_k {
                if size_k <= oa.tile_k && size_k <= ob.tile_k {
                    let eff_a = size_k as f64 / oa.tile_k as f64;
                    let eff_b = size_k as f64 / ob.tile_k as f64;
                    return eff_a > eff_b;
                } else {
                    return oa.tile_k > ob.tile_k;
                }
            }
            if oa.use_unroll_loop2x_for_mma != ob.use_unroll_loop2x_for_mma {
                return oa.use_unroll_loop2x_for_mma;
            }
            if oa.tile_m != ob.tile_m {
                return oa.tile_m > ob.tile_m;
            }
            if oa.tile_n != ob.tile_n {
                return oa.tile_n > ob.tile_n;
            }
            if oa.num_slices_for_split_k != ob.num_slices_for_split_k {
                return oa.num_slices_for_split_k < ob.num_slices_for_split_k;
            }
            let persistent_a = oa.tile_scheduler == TileScheduler::Persistent;
            let persistent_b = ob.tile_scheduler == TileScheduler::Persistent;
            if persistent_a != persistent_b {
                let mut options = interface::get_options_from_config_and_data(&configs[idx0 as usize], &d);
                options.num_slices_for_split_k = 1;
                options.cluster_dim_x = 1;
                options.cluster_dim_y = 1;
                options.cluster_dim_z = 1;
                return match interface::get_num_ctas(&options, Some(d.problem_dimensions.max_num_ctas_in_token_dim)) {
                    Ok(num_ctas) => {
                        if num_ctas > multi_processor_count {
                            persistent_a
                        } else {
                            persistent_b
                        }
                    }
                    Err(e) => {
                        thrown.borrow_mut().get_or_insert(e);
                        false
                    }
                };
            }
            if oa.num_stages_a != ob.num_stages_a {
                return oa.num_stages_a > ob.num_stages_a;
            }
            if oa.num_stages_b != ob.num_stages_b {
                return oa.num_stages_b > ob.num_stages_b;
            }
            configs[idx0 as usize].function_name.as_bytes() < configs[idx1 as usize].function_name.as_bytes()
        };

        let mut sorted_indices = self.passing_config_indices.clone();
        sorted_indices.sort_by(|&x, &y| {
            if less(x, y) {
                Ordering::Less
            } else if less(y, x) {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        });
        if let Some(e) = thrown.into_inner() {
            return Err(e);
        }

        let prioritized = prioritize_predefined_configs(m, n, k, &sorted_indices, configs);

        let valid: Vec<i64> = prioritized
            .into_iter()
            .filter(|&i| interface::is_valid_config(&configs[i as usize], &d))
            .collect();

        if valid.is_empty() {
            return Err(fi_error(
                "getValidConfigIndices",
                605,
                "No valid config found for the given problem shape",
            ));
        }
        Ok(valid)
    }

    /// getDefaultValidConfigIndex.
    #[allow(clippy::too_many_arguments)]
    pub fn get_default_valid_config_index(
        &self,
        m: i32,
        n: i32,
        k: i32,
        batched_tokens: &[i32],
        num_tokens: i32,
        num_batches: i32,
        max_num_ctas_in_batch_dim: i32,
    ) -> Result<i64, Error> {
        Ok(self.get_valid_config_indices(
            m,
            n,
            k,
            batched_tokens,
            num_tokens,
            num_batches,
            max_num_ctas_in_batch_dim,
        )?[0])
    }

    /// isValidConfigIndex (no passing-set check; an index outside the table is false).
    #[allow(clippy::too_many_arguments)]
    pub fn is_valid_config_index(
        &self,
        config_index: i32,
        m: i32,
        n: i32,
        k: i32,
        batched_tokens: &[i32],
        num_tokens: i32,
        num_batches: i32,
        max_num_ctas_in_batch_dim: i32,
    ) -> bool {
        let Ok(configs) = configs() else { return false };
        let Some(config) = usize::try_from(config_index).ok().and_then(|i| configs.get(i)) else {
            return false;
        };
        let d = self.query_data(
            m,
            n,
            k,
            batched_tokens,
            num_tokens,
            num_batches,
            max_num_ctas_in_batch_dim,
        );
        interface::is_valid_config(config, &d)
    }
}
