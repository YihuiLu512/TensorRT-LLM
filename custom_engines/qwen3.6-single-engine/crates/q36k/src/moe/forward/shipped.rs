// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The shipped tactic table of the fused-MoE forward ([`FORWARD_SHIPPED`]), the second stage of
//! [`super::select_forward`].
//!
//! Kernels: cubins `fimoe/bmm` (named by the rows). The table was tuned on the MMA-K 32 builds of the batched-GEMM
//! pack 8ec29a98; the names are those of the same configs in pack 8ee50456, whose sm_107a kernels use Rubin's 2x MMA-K
//! (`_m<M>x<N>x64_`; the configs differ in nothing else).

use super::workspace::Shape;
use crate::moe::Quant::{self, Mxfp8};

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// A shipped forward tactic: for the expert shape and `num_tokens` up to `max_tokens` (above the previous row's of the
/// shape), the token tile and the FC1 / FC2 batched-GEMM kernels by name (their config index in the tile's runner is
/// known only once the kernels are loaded: [`super::shipped_forward`]).
pub(super) struct ForwardShipped {
    pub quant: Quant,
    pub num_experts: i64,
    pub top_k: i64,
    pub hidden: i64,
    pub inter: i64,
    pub max_tokens: i64,
    pub tile: i32,
    pub fc1: &'static str,
    pub fc2: &'static str,
}

/// The shipped forward tactics, sorted by `max_tokens` within each expert shape: Qwen3.6-35B-A3B routed experts,
/// MXFP8 (the other format starts from the heuristic).
#[rustfmt::skip]
pub(super) const FORWARD_SHIPPED: &[ForwardShipped] = &[
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 1, tile: 8,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x8x512u2_s3_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schedS_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x8x256u2_s4_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schedS_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 2, tile: 8,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x8x512_s3_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schedS_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x8x256u2_s3_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 4, tile: 8,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x8x256_s6_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x8x256u2_s4_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 8, tile: 8,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x8x256_s6_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x8x256_s6_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 16, tile: 8,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x8x256_s6_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x8x256u2_s6_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 24, tile: 8,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x8x256_s6_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x8x512_s3_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 32, tile: 16,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x16x256u2_s5_et128x16_m128x16x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x16x256_s5_et128x16_m128x16x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 48, tile: 16,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x16x256_s5_et128x16_m128x16x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x16x256u2_s4_et128x16_m128x16x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 64, tile: 8,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x8x256_s6_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x8x256_s6_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 96, tile: 8,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x8x256_s5_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x8x256_s5_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 128, tile: 16,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x16x256_s5_et128x16_m256x16x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x16x256u2_s4_et128x16_m128x16x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 160, tile: 16,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x16x256_s5_et128x16_m256x16x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x16x256_s4_et128x16_m128x16x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 192, tile: 16,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x16x256u2_s4_et128x16_m128x16x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x16x256_s4_et128x16_m128x16x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 256, tile: 16,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x16x256_s4_et128x16_m128x16x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x16x256u2_s5_et128x16_m128x16x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 320, tile: 16,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x16x256_s5_et128x16_m128x16x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x16x256_s4_et128x16_m256x16x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 384, tile: 32,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x32x256u2_s4_et128x32_m256x32x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x32x256_s4_et128x32_m256x32x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 448, tile: 32,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x32x256_s4_et128x32_m256x32x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x32x256u2_s4_et128x32_m256x32x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 512, tile: 32,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x32x256_s4_et128x32_m256x32x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x32x256_s4_et128x32_m128x32x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 640, tile: 32,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x32x256_s4_et128x32_m256x32x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x32x256_s4_et128x32_m256x32x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 768, tile: 32,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x32x256_s4_et128x32_m256x32x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x32x256u2_s4_et128x32_m128x32x64_c1x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 1024, tile: 64,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x64x256_s4_et128x64_m256x64x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_lbW1_lsfbW1_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x64x256u2_s4_et128x64_m256x64x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 1536, tile: 64,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x64x256u2_s4_et128x64_m256x64x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_lbW1_lsfbW1_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x64x256_s4_et128x64_m256x64x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 2048, tile: 128,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x128x256_s4_et128x32_m256x128x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_lbW8_lsfbW4_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x256u2_s4_et128x64_m256x128x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 3072, tile: 128,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x128x256_s4_et128x32_m256x128x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_lbW8_lsfbW4_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x128u2_s7_et128x64_m256x128x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 4096, tile: 128,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x128x256_s4x4x4x4x1x4_et128x32_m256x128x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_fCp_bN_ldgsts_ldgstsSf_rgTma_clmp_swiGlu_lbW4_lsfbW4_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x256u2_s4_et128x64_m256x128x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 8192, tile: 128,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x128x256_s4x4x4x4x1x4_et128x32_m256x128x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_fCp_bN_ldgsts_ldgstsSf_rgTma_clmp_swiGlu_lbW4_lsfbW4_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x256_s4_et128x64_m256x128x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 12288, tile: 128,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x128x128_s7_et128x32_m256x128x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_lbW8_lsfbW4_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x256_s4_et128x64_m256x128x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 16384, tile: 128,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x128x256_s4x4x4x4x1x4_et128x32_m256x128x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_fCp_bN_ldgsts_ldgstsSf_rgTma_clmp_swiGlu_lbW4_lsfbW4_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x256u2_s4_et128x64_m256x128x64_c2x1x1_rM_TN_transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a" },
    ForwardShipped { quant: Mxfp8, num_experts: 256, top_k: 8, hidden: 2048, inter: 512, max_tokens: 32768, tile: 256,
        fc1: "bmm_MxE4m3_MxE4m3MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x256x256_s3x3x3x3x1x3_et128x64_m256x256x64_c2x1x1_rM_TN_transOut_schPdx3_biasFp32M_fCp_tmOv_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_lbW8_lsfbW4_dynB_sm107a",
        fc2: "bmm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x256x128_s5x5x5x5x1x1_et128x64_m256x256x64_c2x1x1_rM_TN_transOut_schPdx3_biasFp32M_fCp_tmOv_bN_rgTma_clmp_dynB_sm107a" },
];

/// The shipped row of the call: the first row of the call's format and expert shape that holds `num_tokens`.
pub(super) fn shipped_forward_row(sh: &Shape, num_tokens: i64) -> Option<&'static ForwardShipped> {
    FORWARD_SHIPPED.iter().find(|r| {
        r.quant == sh.quant
            && r.num_experts == sh.num_experts
            && r.top_k == sh.top_k
            && r.hidden == sh.hidden
            && r.inter == sh.inter
            && num_tokens <= r.max_tokens
    })
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe::MAX_TOKENS;

    fn qwen36(quant: Quant) -> Shape {
        Shape::new(256, 8, 2048, 512, quant)
    }

    /// The (format, expert shape, max_tokens) of a row.
    fn key(r: &ForwardShipped) -> (Quant, i64, i64, i64, i64, i64) {
        (r.quant, r.num_experts, r.top_k, r.hidden, r.inter, r.max_tokens)
    }

    /// The table has no names: its rows are identified by their keys and bound.
    #[test]
    fn forward_shipped_keys_unique() {
        let mut keys: Vec<_> = FORWARD_SHIPPED.iter().map(key).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), FORWARD_SHIPPED.len());
    }

    /// Every shape's rows are sorted and end at MAX_TOKENS: every num_tokens of a shipped shape gets a row; other
    /// formats and shapes get none.
    #[test]
    fn forward_shipped_covers_domain() {
        let shape = |r: &ForwardShipped| (r.quant, r.num_experts, r.top_k, r.hidden, r.inter);
        for (i, r) in FORWARD_SHIPPED.iter().enumerate() {
            match FORWARD_SHIPPED.get(i + 1) {
                Some(next) if shape(next) == shape(r) => assert!(r.max_tokens < next.max_tokens, "unsorted"),
                _ => assert_eq!(r.max_tokens, MAX_TOKENS),
            }
        }
        let sh = qwen36(Quant::Mxfp8);
        for t in 1..=MAX_TOKENS {
            assert!(shipped_forward_row(&sh, t).is_some(), "t = {t}");
        }
        assert!(shipped_forward_row(&sh, MAX_TOKENS + 1).is_none());
        assert!(shipped_forward_row(&qwen36(Quant::Mxfp4), 1).is_none());
        assert!(shipped_forward_row(&Shape::new(128, 8, 2048, 512, Quant::Mxfp8), 1).is_none());
    }

    /// A row's bound picks it; one more picks the next row of its shape.
    #[test]
    fn forward_shipped_boundaries() {
        let sh = qwen36(Quant::Mxfp8);
        for (i, r) in FORWARD_SHIPPED.iter().enumerate() {
            assert_eq!(key(shipped_forward_row(&sh, r.max_tokens).unwrap()), key(r));
            if let Some(next) = FORWARD_SHIPPED.get(i + 1).filter(|n| n.max_tokens > r.max_tokens) {
                assert_eq!(key(shipped_forward_row(&sh, r.max_tokens + 1).unwrap()), key(next));
            }
        }
    }

    #[test]
    fn forward_shipped_reachable() {
        let sh = qwen36(Quant::Mxfp8);
        let mut reached = vec![false; FORWARD_SHIPPED.len()];
        for t in 1..=MAX_TOKENS {
            let r = key(shipped_forward_row(&sh, t).unwrap());
            reached[FORWARD_SHIPPED.iter().position(|x| key(x) == r).unwrap()] = true;
        }
        assert!(reached.iter().all(|&r| r));
    }

    /// Every shipped kernel is in the bundle's batched-GEMM table: by name (sm_107a) or as its arch twin
    /// (crate::trtllm::twin_names; the sm_103a bundle's `_sm100f` builds).
    #[test]
    fn shipped_kernels_in_bundle() {
        let Ok(cs) = crate::trtllm::bmm::configs() else {
            eprintln!("fimoe/bmm/metainfo.json not collected, skipped");
            return;
        };
        for r in FORWARD_SHIPPED {
            for k in [r.fc1, r.fc2] {
                let found = cs.iter().any(|c| {
                    let n = c.function_name.to_bytes();
                    if crate::BUNDLE_SM == 107 {
                        n == k.as_bytes()
                    } else {
                        crate::trtllm::twin_names(n, k.as_bytes())
                    }
                });
                assert!(found, "{k}");
            }
        }
    }
}
