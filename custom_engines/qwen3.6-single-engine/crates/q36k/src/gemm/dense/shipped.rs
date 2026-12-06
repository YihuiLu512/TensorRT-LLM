// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The shipped tactic table of the dense MXFP8 GEMM ([`MXFP8_SHIPPED`], [`shipped_mxfp8_row`]).

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// One shipped table row: the tactic of (n, k) for m up to max_m.
pub(crate) struct Mxfp8Shipped {
    pub n: i64,
    pub k: i64,
    pub max_m: i64,
    /// The tactic's name (a trtllm-gen kernel; another arch's twin name resolves to this arch's kernel).
    pub tactic: &'static str,
}

/// The shipped tactic (a trtllm-gen kernel name) per (n, k) and m bucket, tuned on one board. Rows of one (n, k) are
/// sorted by max_m; the first row with m <= max_m wins. Shapes and ms not covered fall back to the size heuristic
/// ([`super::heuristic_mxfp8`]); autotuned tactics take precedence up to the tuned max_m.
#[rustfmt::skip]
pub(crate) const MXFP8_SHIPPED: &[Mxfp8Shipped] = &[
    Mxfp8Shipped { n: 12288, k: 2048, max_m: 16, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x16x256_s5_et128x16_m128x16x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // in_proj_qkvz
    Mxfp8Shipped { n: 12288, k: 2048, max_m: 64, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x32x256_s5_et128x32_m128x32x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // in_proj_qkvz
    Mxfp8Shipped { n: 12288, k: 2048, max_m: 128, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x64x128_s8_et128x64_m128x64x32_c1x1x1_rM_TN_transOut_schPdx3_sm107a" }, // in_proj_qkvz
    Mxfp8Shipped { n: 12288, k: 2048, max_m: 256, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x128u2_s4_et128x64_m256x128x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // in_proj_qkvz
    Mxfp8Shipped { n: 12288, k: 2048, max_m: 512, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x256x128u2_s5_et128x128_m256x256x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // in_proj_qkvz
    Mxfp8Shipped { n: 12288, k: 2048, max_m: 640, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x128u2_s4_et128x64_m256x128x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // in_proj_qkvz
    Mxfp8Shipped { n: 12288, k: 2048, max_m: 32768, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x256x128u2_s5_et128x128_m256x256x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // in_proj_qkvz
    Mxfp8Shipped { n: 2048, k: 4096, max_m: 32, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x8x128_s7_et128x8_m128x8x32_c1x1x3_rM_splitK3_TN_transOut_schedS_sm107a" }, // out_proj/o_proj
    Mxfp8Shipped { n: 2048, k: 4096, max_m: 48, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x8x256_s4_et128x8_m128x8x32_c1x1x2_rM_splitK2_TN_transOut_schedS_sm107a" }, // out_proj/o_proj
    Mxfp8Shipped { n: 2048, k: 4096, max_m: 64, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x16x256_s5_et128x16_m128x16x32_c1x1x3_rM_splitK3_TN_transOut_schedS_sm107a" }, // out_proj/o_proj
    Mxfp8Shipped { n: 2048, k: 4096, max_m: 96, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x16x256_s5_et128x16_m128x16x32_c1x1x2_rM_splitK2_TN_transOut_schedS_sm107a" }, // out_proj/o_proj
    Mxfp8Shipped { n: 2048, k: 4096, max_m: 192, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x16x256_s5_et128x16_m128x16x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // out_proj/o_proj
    Mxfp8Shipped { n: 2048, k: 4096, max_m: 384, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x32x256_s5_et128x32_m128x32x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // out_proj/o_proj
    Mxfp8Shipped { n: 2048, k: 4096, max_m: 512, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x64x128_s8_et128x64_m128x64x32_c1x1x1_rM_TN_transOut_schPdx3_sm107a" }, // out_proj/o_proj
    Mxfp8Shipped { n: 2048, k: 4096, max_m: 640, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x64x256_s4_et128x64_m128x64x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // out_proj/o_proj
    Mxfp8Shipped { n: 2048, k: 4096, max_m: 768, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x64x256_s4_et128x32_m128x64x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // out_proj/o_proj
    Mxfp8Shipped { n: 2048, k: 4096, max_m: 1536, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x128u2_s4_et128x64_m256x128x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // out_proj/o_proj
    Mxfp8Shipped { n: 2048, k: 4096, max_m: 2048, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x256x128u2_s5_et128x128_m256x256x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // out_proj/o_proj
    Mxfp8Shipped { n: 2048, k: 4096, max_m: 4096, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x128u2_s4_et128x64_m256x128x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // out_proj/o_proj
    Mxfp8Shipped { n: 2048, k: 4096, max_m: 32768, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x256x128u2_s5_et128x128_m256x256x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // out_proj/o_proj
    Mxfp8Shipped { n: 9216, k: 2048, max_m: 1, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x32x256_s5_et128x32_m128x32x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // qkv_proj
    Mxfp8Shipped { n: 9216, k: 2048, max_m: 32, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x16x256_s5_et128x16_m128x16x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // qkv_proj
    Mxfp8Shipped { n: 9216, k: 2048, max_m: 64, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x32x256_s5_et128x32_m128x32x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // qkv_proj
    Mxfp8Shipped { n: 9216, k: 2048, max_m: 128, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x64x128_s8_et128x64_m128x64x32_c1x1x1_rM_TN_transOut_schPdx3_sm107a" }, // qkv_proj
    Mxfp8Shipped { n: 9216, k: 2048, max_m: 256, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x128u2_s4_et128x64_m256x128x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // qkv_proj
    Mxfp8Shipped { n: 9216, k: 2048, max_m: 320, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x64x128_s8_et128x64_m128x64x32_c1x1x1_rM_TN_transOut_schPdx3_sm107a" }, // qkv_proj
    Mxfp8Shipped { n: 9216, k: 2048, max_m: 512, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x256x128u2_s5_et128x128_m256x256x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // qkv_proj
    Mxfp8Shipped { n: 9216, k: 2048, max_m: 1024, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x128u2_s4_et128x64_m256x128x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // qkv_proj
    Mxfp8Shipped { n: 9216, k: 2048, max_m: 32768, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x256x128u2_s5_et128x128_m256x256x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // qkv_proj
    Mxfp8Shipped { n: 1024, k: 2048, max_m: 64, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x8x256_s4_et128x8_m128x8x32_c1x1x3_rM_splitK3_TN_transOut_schedS_sm107a" }, // shared gate_up
    Mxfp8Shipped { n: 1024, k: 2048, max_m: 96, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x8x256_s4_et128x8_m128x8x32_c1x1x2_rM_splitK2_TN_transOut_schedS_sm107a" }, // shared gate_up
    Mxfp8Shipped { n: 1024, k: 2048, max_m: 128, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x16x256_s5_et128x16_m128x16x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // shared gate_up
    Mxfp8Shipped { n: 1024, k: 2048, max_m: 256, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x32x256_s5_et128x32_m128x32x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // shared gate_up
    Mxfp8Shipped { n: 1024, k: 2048, max_m: 320, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x16x256_s5_et128x16_m128x16x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // shared gate_up
    Mxfp8Shipped { n: 1024, k: 2048, max_m: 768, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x32x256_s5_et128x32_m128x32x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // shared gate_up
    Mxfp8Shipped { n: 1024, k: 2048, max_m: 1024, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x64x256_s4_et128x64_m128x64x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // shared gate_up
    Mxfp8Shipped { n: 1024, k: 2048, max_m: 1536, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x64x128_s8_et128x64_m128x64x32_c1x1x1_rM_TN_transOut_schPdx3_sm107a" }, // shared gate_up
    Mxfp8Shipped { n: 1024, k: 2048, max_m: 2048, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x128u2_s4_et128x64_m256x128x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // shared gate_up
    Mxfp8Shipped { n: 1024, k: 2048, max_m: 4096, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x256x128u2_s5_et128x128_m256x256x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // shared gate_up
    Mxfp8Shipped { n: 1024, k: 2048, max_m: 8192, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x128u2_s4_et128x64_m256x128x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // shared gate_up
    Mxfp8Shipped { n: 1024, k: 2048, max_m: 32768, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x256x128u2_s5_et128x128_m256x256x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // shared gate_up
    Mxfp8Shipped { n: 2048, k: 512, max_m: 64, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x16x256_s5_et128x16_m128x16x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // shared down
    Mxfp8Shipped { n: 2048, k: 512, max_m: 256, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x32x256_s5_et128x32_m128x32x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // shared down
    Mxfp8Shipped { n: 2048, k: 512, max_m: 768, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x64x128_s8_et128x64_m128x64x32_c1x1x1_rM_TN_transOut_schPdx3_sm107a" }, // shared down
    Mxfp8Shipped { n: 2048, k: 512, max_m: 1536, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x128u2_s4_et128x64_m256x128x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // shared down
    Mxfp8Shipped { n: 2048, k: 512, max_m: 2048, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x256x128u2_s5_et128x128_m256x256x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // shared down
    Mxfp8Shipped { n: 2048, k: 512, max_m: 4096, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x64x128_s8_et128x64_m128x64x32_c1x1x1_rM_TN_transOut_schPdx3_sm107a" }, // shared down
    Mxfp8Shipped { n: 2048, k: 512, max_m: 8192, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x128u2_s4_et128x64_m256x128x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // shared down
    Mxfp8Shipped { n: 2048, k: 512, max_m: 32768, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x256x128u2_s5_et128x128_m256x256x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // shared down
    Mxfp8Shipped { n: 248320, k: 2048, max_m: 8, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x8x256_s4_et128x8_m128x8x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // lm_head (mxfp8 draft)
    Mxfp8Shipped { n: 248320, k: 2048, max_m: 16, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x16x256_s5_et128x16_m128x16x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // lm_head (mxfp8 draft)
    Mxfp8Shipped { n: 248320, k: 2048, max_m: 32, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x32x256_s5_et128x32_m128x32x32_c1x1x1_rM_TN_transOut_schedS_sm107a" }, // lm_head (mxfp8 draft)
    Mxfp8Shipped { n: 248320, k: 2048, max_m: 64, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x64x128_s8_et128x64_m128x64x32_c1x1x1_rM_TN_transOut_schPdx3_sm107a" }, // lm_head (mxfp8 draft)
    Mxfp8Shipped { n: 248320, k: 2048, max_m: 96, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x256x128u2_s5_et128x128_m256x256x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // lm_head (mxfp8 draft)
    Mxfp8Shipped { n: 248320, k: 2048, max_m: 128, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x128x128u2_s4_et128x64_m256x128x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // lm_head (mxfp8 draft)
    Mxfp8Shipped { n: 248320, k: 2048, max_m: 640, tactic: "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x256x128u2_s5_et128x128_m256x256x32_c2x1x1_rM_TN_transOut_schPdx3_sm107a" }, // lm_head (mxfp8 draft)
];

/// The shipped row for (m, n, k): the first row of (n, k) with m <= max_m; None if no row covers it.
pub(crate) fn shipped_mxfp8_row(m: i64, n: i64, k: i64) -> Option<&'static Mxfp8Shipped> {
    MXFP8_SHIPPED.iter().find(|e| e.n == n && e.k == k && m <= e.max_m)
}
