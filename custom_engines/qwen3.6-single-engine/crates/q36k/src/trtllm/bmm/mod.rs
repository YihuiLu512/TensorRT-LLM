// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The trtllm-gen batched GEMM export (trtllmGen_bmm_export interface, options and kernel parameters, and the
//! TrtllmGenBatchedGemmRunner) over the fimoe/bmm blobs. Used by the moe area.

mod interface;
mod options;
mod params;
mod runner;

pub use interface::{
    configs, get_fixed_grid_dim, get_grid_dim, get_launch_grid, get_num_ctas, get_options_from_config_and_data,
    get_workspace_size_in_bytes, get_workspace_sizes_in_bytes, is_valid_config, launch_kernel, run, BatchedGemmConfig,
    BatchedGemmData, InputBuffers, OutputBuffers, ProblemDimensions,
};
pub(crate) use interface::{kernel_name, preload};
pub use options::{
    check_and_update_batched_gemm_options, check_and_update_gemm_gated_act_options, check_and_update_gemm_options,
    AllReduceAlgo, BatchMode, BatchedGemmOptions, BiasType, CtaSwizzleType, FusedBiasShuffleMode, GatedActType,
    MatrixLayout, RouteImpl, SchedHostTask, SplitK, TileScheduler,
};
pub use params::{
    make_tma_shape_stride_abc, make_tma_shape_stride_sf_ab, make_tma_shape_stride_sparsity_info_a, set_kernel_params,
    KernelParams, MatrixType, SetupArgs, MAX_NUM_CTAS,
};
pub use runner::{prioritize_predefined_configs, ActType, BatchedGemmRunner, EltwiseActType, RunArgs, RunnerOptions};

#[cfg(test)]
mod tests;
