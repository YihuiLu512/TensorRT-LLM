// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from FlashInfer 0.7.4 csrc/trtllm_fused_moe_runner.cu and include/flashinfer/trtllm/fused_moe/runner.h
// (https://github.com/flashinfer-ai/flashinfer, Copyright (c) 2022-2025, NVIDIA CORPORATION, Apache-2.0): translated
// from C++ to Rust and modified (only the configurations this engine runs).

//! The FlashInfer fused-MoE runner (src/trtllm_fused_moe_runner.cu, include/flashinfer/trtllm/fused_moe/runner.h):
//! MoE::Runner over its Gemm1Runner (PermuteGemm1::Runner) / Gemm2Runner (Gemm2::Runner) batched-GEMM runners and
//! the finalize kernel, for the configurations the fused MoE forward uses (MxE4m3 activations, MxE4m3 / MxE2m1
//! weights, SwiGLU, shuffled MajorK weights, no bias, no per-token / per-channel scaling, no DeepSeek FP8).
use std::ffi::c_void;

use crate::ffi::*;
use crate::moe::fimoe::finalize;
use crate::trtllm::bmm::{
    ActType, BatchedGemmRunner, BiasType, EltwiseActType, FusedBiasShuffleMode, MatrixLayout, RunArgs, RunnerOptions,
};
use crate::trtllm::gen::Dtype;
use crate::trtllm::Error;

macro_rules! check {
    ($cond:expr, $($msg:expr),+) => {
        if !($cond) {
            return Err(Error::new([$(($msg).to_string()),+].concat()));
        }
    };
}

/// Routing::getMaxNumCtasInBatchDim (int32 arithmetic).
pub(crate) fn get_max_num_ctas_in_batch_dim(
    num_tokens: i32,
    top_k: i32,
    num_experts: i32,
    tile_tokens_dim: i32,
) -> i32 {
    let mut remaining = num_tokens.wrapping_mul(top_k);
    let mut ctas = 0i32;
    let filled = num_experts.min(remaining);
    ctas += filled;
    remaining -= filled;
    if remaining > 0 {
        ctas += remaining / tile_tokens_dim;
    }
    ctas
}

/// Routing::maybeGetMinTokenCount.
pub(crate) fn maybe_get_min_token_count(num_padded_tokens: i32, hidden_size: i32, dtype_size_bits: i32) -> i32 {
    let denom = hidden_size * dtype_size_bits;
    let min_required = (128 * 1024 * 8 + denom - 1) / denom; // common::divUp
    num_padded_tokens.max(min_required)
}

/// MoE::ActivationType (runner.h); the fused MoE forward uses only Swiglu.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(i64)]
pub(crate) enum ActivationType {
    Swiglu = 3,
}

fn is_gated_activation(a: ActivationType) -> bool {
    matches!(a, ActivationType::Swiglu)
}

#[allow(dead_code)] // full MoE::MoERunnerArgs field set: fields the vendored runner does not read here stay
/// MoE::MoERunnerArgs (the fields the forward sets; valid dims and hidden_size_output are never set: None).
pub(crate) struct MoeRunnerArgs {
    pub hidden_states: *mut c_void,
    pub hidden_states_scale: *mut c_void,
    pub gemm1_weights: *mut c_void,
    pub gemm1_weights_scale: *mut c_void,
    pub gemm2_weights: *mut c_void,
    pub gemm2_weights_scale: *mut c_void,
    pub activation_type: ActivationType,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub num_fused_shared_experts: i32,
    pub hidden_size: i32,
    pub hidden_size_output: Option<i32>,
    pub top_k: i32,
    pub intermediate_size: i32,
    pub local_expert_offset: i32,
    pub local_num_experts: i32,
    pub routed_scaling_factor: f32,
    pub dtype_elt: Dtype,
    pub dtype_exp_w: Dtype,
    pub dtype_out: Dtype,
    pub use_routing_scales_on_input: bool,
    pub use_deep_seek_fp8: bool,
    pub output: *mut c_void,
    pub output_scale: *mut f32,
    pub do_finalize: bool,
}

impl Default for MoeRunnerArgs {
    fn default() -> Self {
        let n = std::ptr::null_mut();
        MoeRunnerArgs {
            hidden_states: n,
            hidden_states_scale: n,
            gemm1_weights: n,
            gemm1_weights_scale: n,
            gemm2_weights: n,
            gemm2_weights_scale: n,
            activation_type: ActivationType::Swiglu,
            num_tokens: 0,
            num_experts: 0,
            num_fused_shared_experts: 0,
            hidden_size: 0,
            hidden_size_output: None,
            top_k: 0,
            intermediate_size: 0,
            local_expert_offset: 0,
            local_num_experts: 0,
            routed_scaling_factor: 0.0,
            dtype_elt: Dtype::Void,
            dtype_exp_w: Dtype::Bfloat16,
            dtype_out: Dtype::Bfloat16,
            use_routing_scales_on_input: false,
            use_deep_seek_fp8: false,
            output: std::ptr::null_mut(),
            output_scale: std::ptr::null_mut(),
            do_finalize: true,
        }
    }
}

#[allow(dead_code)] // full MoE::MoEWorkspace field set
/// MoE::MoEWorkspace (the fields the forward sets; the others stay null).
pub(crate) struct MoeWorkspace {
    pub routing_expert_indexes: *mut i32,
    pub permuted_idx_size: *mut i32,
    pub total_num_padded_tokens: *mut i32,
    pub total_max_padded_tokens: i32,
    pub expanded_idx_to_permuted_idx: *mut i32,
    pub permuted_idx_to_token_idx: *mut i32,
    pub expert_weights: *mut c_void,
    pub cta_idx_xy_to_batch_idx: *mut i32,
    pub cta_idx_xy_to_mn_limit: *mut i32,
    pub num_non_exiting_ctas: *mut i32,
    pub proj_up_tile_n: i32,
    pub gemm1_output: *mut c_void,
    pub gemm1_output_scale: *mut f32,
    pub gemm2_output: *mut c_void,
    pub bmm1_workspace: *mut c_void,
    pub bmm2_workspace: *mut c_void,
}

/// MoE::MoEConfig.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct MoeConfig {
    pub gemm1_config: i64,
    pub gemm2_config: i64,
}

/// alignValidDim: -1 (no valid dim) stays -1. The forward never passes valid dims, so this is always -1.
fn align_valid_dim(valid_dim: i32, padded_dim: i32) -> i32 {
    if valid_dim < 0 {
        return -1;
    }
    let aligned = (valid_dim + 127) / 128 * 128;
    aligned.min(padded_dim)
}

/// getPerTokenScaleDtype.
fn per_token_scale_dtype(dtype_act: Dtype, use_per_token: bool, use_per_channel: bool) -> Dtype {
    if use_per_channel {
        return Dtype::Fp32;
    }
    if !use_per_token {
        return Dtype::Void;
    }
    if dtype_act == Dtype::E4m3 {
        Dtype::Bfloat16
    } else {
        Dtype::Fp32
    }
}

/// PermuteGemm1::Runner.
struct PermuteGemm1 {
    tile_tokens_dim: i32,
    runner: BatchedGemmRunner,
    act_type: ActivationType,
}

impl PermuteGemm1 {
    fn new(
        dtype_act: Dtype,
        dtype_weights: Dtype,
        dtype_output: Dtype,
        tile: i32,
        act: ActivationType,
    ) -> Result<Self, Error> {
        // getOptions, gated branch (BiasType::None: no Mn checks; useDeepSeekFp8 = false).
        let options = RunnerOptions {
            dtype_a: dtype_weights,
            dtype_b: dtype_act,
            dtype_c: dtype_output,
            act_type: ActType::SwiGlu,
            eltwise_act_type: EltwiseActType::None,
            deep_seek_fp8: false,
            fused_act: true,
            route_act: true,
            static_batch: false,
            transpose_mma_output: true,
            tile_size: tile,
            epilogue_tile_m: 128,
            use_shuffled_matrix: true,
            weight_layout: MatrixLayout::MajorK,
            bias_type: BiasType::None,
            fused_bias_shuffle_mode: FusedBiasShuffleMode::None,
            bias_dtype: Dtype::Bfloat16,
            use_per_token_scaling: false,
            per_token_sf_dtype: per_token_scale_dtype(dtype_act, false, false),
            use_per_channel_scaling: false,
        };
        Ok(PermuteGemm1 {
            tile_tokens_dim: tile,
            runner: BatchedGemmRunner::new(options)?,
            act_type: act,
        })
    }

    fn factor(&self) -> i32 {
        if is_gated_activation(self.act_type) {
            2
        } else {
            1
        }
    }

    fn workspace(&self, top_k: i32, hidden: i32, inter: i32, ne: i32, nt: i32, cfg: i32) -> Result<usize, Error> {
        let ctas = get_max_num_ctas_in_batch_dim(nt, top_k, ne, self.tile_tokens_dim);
        self.runner
            .get_workspace_size_in_bytes(nt, self.factor() * inter, hidden, &[], nt, ne, ctas, cfg)
    }

    fn default_cfg(&self, top_k: i32, hidden: i32, inter: i32, ne: i32, nt: i32) -> Result<i32, Error> {
        let ctas = get_max_num_ctas_in_batch_dim(nt, top_k, ne, self.tile_tokens_dim);
        // int64 -> int32 return.
        Ok(self
            .runner
            .get_default_valid_config_index(nt, self.factor() * inter, hidden, &[], nt, ne, ctas)? as i32)
    }

    fn is_valid(&self, cfg: i32, top_k: i32, hidden: i32, inter: i32, ne: i32, nt: i32) -> bool {
        let ctas = get_max_num_ctas_in_batch_dim(nt, top_k, ne, self.tile_tokens_dim);
        self.runner
            .is_valid_config_index(cfg, nt, self.factor() * inter, hidden, &[], nt, ne, ctas)
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        hidden_state: *mut c_void,
        hidden_state_scale: *mut c_void,
        weights: *mut c_void,
        weights_scale: *mut c_void,
        per_token_scales: *mut c_void,
        output: *mut c_void,
        output_scale: *mut c_void,
        top_k: i32,
        hidden: i32,
        inter: i32,
        ne: i32,
        nt: i32,
        ws: &MoeWorkspace,
        stream: CUstream,
        device: i32,
        cfg: i32,
        pdl: bool,
    ) -> Result<(), Error> {
        let ctas = get_max_num_ctas_in_batch_dim(nt, top_k, ne, self.tile_tokens_dim);
        let factor = self.factor();
        let aligned_inter = align_valid_dim(-1, inter);
        let valid_n = if aligned_inter >= 0 { factor * aligned_inter } else { -1 };
        let valid_k = align_valid_dim(-1, hidden);
        self.runner.run(&RunArgs {
            m: nt,
            n: factor * inter,
            k: hidden,
            batched_tokens: &[],
            num_tokens: nt,
            num_batches: ne,
            max_num_ctas_in_batch_dim: ctas,
            a: hidden_state,
            sf_a: hidden_state_scale,
            b: weights,
            sf_b: weights_scale,
            per_tokens_sf_a: per_token_scales.cast_const(),
            per_tokens_sf_b: std::ptr::null(),
            scale_c: std::ptr::null(),
            scale_gate_c: std::ptr::null(),
            bias: std::ptr::null(),
            gated_act_alpha: std::ptr::null(),
            gated_act_beta: std::ptr::null(),
            clamp_limit: std::ptr::null(),
            c: output,
            out_sf_c: output_scale,
            route_map: ws.permuted_idx_to_token_idx,
            total_num_padded_tokens: ws.total_num_padded_tokens,
            cta_idx_xy_to_batch_idx: ws.cta_idx_xy_to_batch_idx,
            cta_idx_xy_to_mn_limit: ws.cta_idx_xy_to_mn_limit,
            num_non_exiting_ctas: ws.num_non_exiting_ctas,
            permuted_idx_to_bias_row_idx: std::ptr::null(),
            workspace: ws.bmm1_workspace,
            stream,
            device,
            config_index: cfg,
            enable_pdl: pdl,
            valid_m: -1,
            valid_n,
            valid_k,
        })
    }
}

/// Gemm2::Runner.
struct Gemm2 {
    tile_tokens_dim: i32,
    runner: BatchedGemmRunner,
}

impl Gemm2 {
    fn new(dtype_act: Dtype, dtype_weights: Dtype, dtype_out: Dtype, tile: i32) -> Result<Self, Error> {
        let options = RunnerOptions {
            dtype_a: dtype_weights,
            dtype_b: dtype_act,
            dtype_c: dtype_out,
            act_type: ActType::SwiGlu, // TrtllmGenBatchedGemmRunnerOptions default
            eltwise_act_type: EltwiseActType::None,
            deep_seek_fp8: false,
            fused_act: false,
            route_act: false,
            static_batch: false,
            transpose_mma_output: true,
            tile_size: tile,
            epilogue_tile_m: 128,
            use_shuffled_matrix: true,
            weight_layout: MatrixLayout::MajorK,
            bias_type: BiasType::None,
            fused_bias_shuffle_mode: FusedBiasShuffleMode::None,
            bias_dtype: Dtype::Fp32,
            use_per_token_scaling: false,
            per_token_sf_dtype: per_token_scale_dtype(dtype_act, false, false),
            use_per_channel_scaling: false,
        };
        Ok(Gemm2 {
            tile_tokens_dim: tile,
            runner: BatchedGemmRunner::new(options)?,
        })
    }

    fn workspace(&self, top_k: i32, hidden: i32, inter: i32, ne: i32, nt: i32, cfg: i32) -> Result<usize, Error> {
        let ctas = get_max_num_ctas_in_batch_dim(nt, top_k, ne, self.tile_tokens_dim);
        self.runner
            .get_workspace_size_in_bytes(nt, hidden, inter, &[], nt, ne, ctas, cfg)
    }

    fn default_cfg(&self, top_k: i32, hidden: i32, inter: i32, ne: i32, nt: i32) -> Result<i32, Error> {
        let ctas = get_max_num_ctas_in_batch_dim(nt, top_k, ne, self.tile_tokens_dim);
        Ok(self
            .runner
            .get_default_valid_config_index(nt, hidden, inter, &[], nt, ne, ctas)? as i32)
    }

    fn is_valid(&self, cfg: i32, top_k: i32, hidden: i32, inter: i32, ne: i32, nt: i32) -> bool {
        let ctas = get_max_num_ctas_in_batch_dim(nt, top_k, ne, self.tile_tokens_dim);
        self.runner
            .is_valid_config_index(cfg, nt, hidden, inter, &[], nt, ne, ctas)
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        input: *mut c_void,
        input_scale: *mut c_void,
        weights: *mut c_void,
        weights_scale: *mut c_void,
        per_token_scales: *mut c_void,
        output: *mut c_void,
        output_scale: *mut c_void,
        top_k: i32,
        hidden: i32,
        inter: i32,
        ne: i32,
        nt: i32,
        ws: &MoeWorkspace,
        stream: CUstream,
        device: i32,
        cfg: i32,
        pdl: bool,
    ) -> Result<(), Error> {
        let ctas = get_max_num_ctas_in_batch_dim(nt, top_k, ne, self.tile_tokens_dim);
        let valid_n = align_valid_dim(-1, hidden);
        let valid_k = align_valid_dim(-1, inter);
        self.runner.run(&RunArgs {
            m: nt,
            n: hidden,
            k: inter,
            batched_tokens: &[],
            num_tokens: nt,
            num_batches: ne,
            max_num_ctas_in_batch_dim: ctas,
            a: input,
            sf_a: input_scale,
            b: weights,
            sf_b: weights_scale,
            per_tokens_sf_a: per_token_scales.cast_const(),
            per_tokens_sf_b: std::ptr::null(),
            scale_c: std::ptr::null(),
            scale_gate_c: std::ptr::null(),
            bias: std::ptr::null(),
            gated_act_alpha: std::ptr::null(),
            gated_act_beta: std::ptr::null(),
            clamp_limit: std::ptr::null(),
            c: output,
            out_sf_c: output_scale,
            route_map: std::ptr::null(),
            total_num_padded_tokens: ws.total_num_padded_tokens,
            cta_idx_xy_to_batch_idx: ws.cta_idx_xy_to_batch_idx,
            cta_idx_xy_to_mn_limit: ws.cta_idx_xy_to_mn_limit,
            num_non_exiting_ctas: ws.num_non_exiting_ctas,
            permuted_idx_to_bias_row_idx: std::ptr::null(),
            workspace: ws.bmm2_workspace,
            stream,
            device,
            config_index: cfg,
            enable_pdl: pdl,
            valid_m: -1,
            valid_n,
            valid_k,
        })
    }
}

/// getGemm2OutputHiddenSize (valid_hidden_size is never set by the forward).
fn gemm2_output_hidden_size(args: &MoeRunnerArgs) -> i32 {
    args.hidden_size
}

/// MoE::Runner(dtypeAct, dtypeWeights, useDeepSeekFp8 = false, tile, Swiglu, useShuffledMatrix = true, MajorK,
/// BiasType::None) (all per-token / per-channel flags false).
pub(crate) struct MoeRunner {
    permute_gemm1: PermuteGemm1,
    gemm2: Gemm2,
    passing_configs: Vec<MoeConfig>,
}

impl MoeRunner {
    pub(crate) fn new(dtype_act: Dtype, dtype_weights: Dtype, tile: i32) -> Result<Self, Error> {
        let permute_gemm1 = PermuteGemm1::new(dtype_act, dtype_weights, dtype_act, tile, ActivationType::Swiglu)?;
        let gemm2 = Gemm2::new(dtype_act, dtype_weights, Dtype::Bfloat16, tile)?;
        let mut passing_configs = Vec::new();
        for &g1 in permute_gemm1.runner.passing_config_indices() {
            for &g2 in gemm2.runner.passing_config_indices() {
                passing_configs.push(MoeConfig {
                    gemm1_config: g1,
                    gemm2_config: g2,
                });
            }
        }
        check!(
            !passing_configs.is_empty(),
            "No compatible configs found for the fp8 block scale MoE runner."
        );
        Ok(MoeRunner {
            permute_gemm1,
            gemm2,
            passing_configs,
        })
    }

    fn check_index(&self, cfg: i64) -> Result<MoeConfig, Error> {
        let n = self.passing_configs.len() as i64;
        check!(
            cfg >= 0 && cfg < n,
            "Invalid MoE config index ",
            cfg,
            ", valid range is [0, ",
            n - 1,
            "]."
        );
        Ok(self.passing_configs[cfg as usize])
    }

    /// getWorkspaceSizeInBytes -> (fc1, fc2) (int32 truncation of the size_t sizes).
    pub(crate) fn get_workspace_size_in_bytes(&self, args: &MoeRunnerArgs, cfg: i64) -> Result<(i32, i32), Error> {
        let config = self.check_index(cfg)?;
        let total_local = args.local_num_experts + args.num_fused_shared_experts;
        let total_k = args.top_k + args.num_fused_shared_experts;
        let w1 = self.permute_gemm1.workspace(
            total_k,
            args.hidden_size,
            args.intermediate_size,
            total_local,
            args.num_tokens,
            config.gemm1_config as i32,
        )? as i32;
        let w2 = self.gemm2.workspace(
            total_k,
            gemm2_output_hidden_size(args),
            args.intermediate_size,
            total_local,
            args.num_tokens,
            config.gemm2_config as i32,
        )? as i32;
        Ok((w1, w2))
    }

    pub(crate) fn get_valid_config_indices(&self, top_k: i32, hidden: i32, inter: i32, ne: i32, nt: i32) -> Vec<i64> {
        let hidden_out = hidden; // hiddenSizeOutput = -1 -> hiddenSize
        let mut v = Vec::new();
        for (i, c) in self.passing_configs.iter().enumerate() {
            if self
                .permute_gemm1
                .is_valid(c.gemm1_config as i32, top_k, hidden, inter, ne, nt)
                && self
                    .gemm2
                    .is_valid(c.gemm2_config as i32, top_k, hidden_out, inter, ne, nt)
            {
                v.push(i as i64);
            }
        }
        v
    }

    pub(crate) fn get_config_components(&self, cfg: i64) -> Result<MoeConfig, Error> {
        self.check_index(cfg)
    }

    pub(crate) fn is_valid_config_index(
        &self,
        cfg: i64,
        top_k: i32,
        hidden: i32,
        inter: i32,
        ne: i32,
        nt: i32,
    ) -> bool {
        if cfg < 0 || cfg >= self.passing_configs.len() as i64 {
            return false;
        }
        let c = self.passing_configs[cfg as usize];
        self.permute_gemm1
            .is_valid(c.gemm1_config as i32, top_k, hidden, inter, ne, nt)
            && self.gemm2.is_valid(c.gemm2_config as i32, top_k, hidden, inter, ne, nt)
    }

    pub(crate) fn get_default_valid_config_index(
        &self,
        top_k: i32,
        hidden: i32,
        inter: i32,
        ne: i32,
        nt: i32,
    ) -> Result<i64, Error> {
        let g1 = self.permute_gemm1.default_cfg(top_k, hidden, inter, ne, nt)?;
        let g2 = self.gemm2.default_cfg(top_k, hidden, inter, ne, nt)?;
        let pos = self
            .passing_configs
            .iter()
            .position(|c| c.gemm1_config == i64::from(g1) && c.gemm2_config == i64::from(g2));
        check!(
            pos.is_some(),
            "No compatible configs found for the block scale MoE runner."
        );
        Ok(pos.unwrap() as i64)
    }

    /// Runner::run.
    pub(crate) fn run(
        &self,
        args: &MoeRunnerArgs,
        ws: &MoeWorkspace,
        device: i32,
        stream: CUstream,
        cfg: i64,
        pdl: bool,
    ) -> Result<(), Error> {
        let config = self.check_index(cfg)?;
        sync_check_cuda_error(stream)?;
        // setOpsData: only the finalize data is used (activation runs only for DeepSeek FP8, convertsf never).
        let total_local = args.local_num_experts + args.num_fused_shared_experts;
        let total_k = args.top_k + args.num_fused_shared_experts;
        let mut fin = finalize::Data::default();
        if args.do_finalize {
            fin.dtype_elt = args.dtype_out;
            fin.dtype_exp_w = args.dtype_exp_w;
            fin.use_pdl = pdl;
            fin.use_deep_seek_fp8 = false;
            fin.in_ptr = ws.gemm2_output;
            fin.out_ptr = args.output;
            fin.in_dq_sfs_ptr = std::ptr::null_mut(); // workspace.gemm2_output_scale (never set)
            fin.out_dq_sfs_ptr = args.output_scale;
            fin.expert_weights_ptr = if args.use_routing_scales_on_input {
                std::ptr::null_mut()
            } else {
                ws.expert_weights
            };
            fin.expanded_idx_to_permuted_idx = ws.expanded_idx_to_permuted_idx;
            fin.num_tokens = args.num_tokens;
            fin.num_experts = args.num_experts + args.num_fused_shared_experts;
            fin.top_k = total_k;
            fin.hidden_dim = args.hidden_size_output.unwrap_or(args.hidden_size);
            fin.hidden_dim_padded = gemm2_output_hidden_size(args);
            check!(
                fin.hidden_dim <= fin.hidden_dim_padded,
                "Finalize output width ",
                fin.hidden_dim,
                " exceeds the GEMM2 output row stride ",
                fin.hidden_dim_padded,
                "."
            );
            fin.total_num_padded_tokens = ws.total_num_padded_tokens;
        }
        // useUnfusedActivation = (mDtypeElt == E4m3 && mUseDeepSeekFp8): false (the forward never uses DeepSeek FP8).
        // gemm1_per_channel_weight_scale == nullptr -> perTokenScales = workspace.token_scales (nullptr).
        self.permute_gemm1.run(
            args.hidden_states,
            args.hidden_states_scale,
            args.gemm1_weights,
            args.gemm1_weights_scale,
            std::ptr::null_mut(),
            ws.gemm1_output,
            ws.gemm1_output_scale.cast(),
            total_k,
            args.hidden_size,
            args.intermediate_size,
            total_local,
            args.num_tokens,
            ws,
            stream,
            device,
            config.gemm1_config as i32,
            pdl,
        )?;
        self.gemm2.run(
            ws.gemm1_output,
            ws.gemm1_output_scale.cast(),
            args.gemm2_weights,
            args.gemm2_weights_scale,
            std::ptr::null_mut(),
            ws.gemm2_output,
            std::ptr::null_mut(),
            total_k,
            gemm2_output_hidden_size(args),
            args.intermediate_size,
            total_local,
            args.num_tokens,
            ws,
            stream,
            device,
            config.gemm2_config as i32,
            pdl,
        )?;
        if args.do_finalize {
            finalize::run(&fin, stream)?;
            sync_check_cuda_error(stream)?;
        }
        Ok(())
    }
}

/// tensorrt_llm::common::syncAndCheck (flashinfer/trtllm/common/cudaUtils.h, NDEBUG): only with
/// CUDA_LAUNCH_BLOCKING=1 (read once per thread) and the stream not capturing: synchronize and fail on an error.
fn sync_check_cuda_error(stream: CUstream) -> Result<(), Error> {
    thread_local! {
        static BLOCKING: bool = std::env::var("CUDA_LAUNCH_BLOCKING").is_ok_and(|v| v == "1");
    }
    if !BLOCKING.with(|b| *b) {
        return Ok(());
    }
    let mut status = 0;
    check!(
        unsafe { cuStreamIsCapturing(stream, &mut status) } == CUDA_SUCCESS,
        "CUDA error in cudaStreamIsCapturing"
    );
    if status == CU_STREAM_CAPTURE_STATUS_ACTIVE {
        return Ok(());
    }
    let e = unsafe { cuStreamSynchronize(stream) };
    check!(e == CUDA_SUCCESS, "CUDA error in %s: %s");
    Ok(())
}
