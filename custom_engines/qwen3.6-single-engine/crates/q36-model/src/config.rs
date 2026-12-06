// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed model dimensions of Qwen3.6-35B-A3B (rev 995ad96e).

pub const HIDDEN: usize = q36k::HIDDEN as usize;
pub const LAYERS: usize = 40;
pub const VOCAB: usize = 248320;
pub const RMS_EPS: f32 = 1e-6;

/// Layer `i` is full attention iff `i % 4 == 3`.
pub const fn is_attn_layer(i: usize) -> bool {
    i % 4 == 3
}
pub const ATTN_LAYERS: usize = 10;
pub const GDN_LAYERS: usize = 30;

// Full attention (q36k::attn's fixed dimensions)
pub const Q_HEADS: usize = q36k::attn::NUM_Q_HEADS as usize;
pub const KV_HEADS: usize = q36k::attn::NUM_KV_HEADS as usize;
pub const HEAD_DIM: usize = q36k::attn::HEAD_DIM as usize;
/// Attention softmax scale 1 / sqrt(HEAD_DIM).
pub const SOFTMAX_SCALE: f32 = q36k::attn::SOFTMAX_SCALE;
/// q_proj output: per head [q 256 | gate 256].
pub const Q_PROJ: usize = Q_HEADS * HEAD_DIM * 2;
pub const KV_PROJ: usize = KV_HEADS * HEAD_DIM;
/// Fused qkv projection rows: [q_proj 8192; k 512; v 512].
pub const QKV_PROJ: usize = q36k::attn::QKV_DIM as usize;
const _: () = assert!(QKV_PROJ == Q_PROJ + 2 * KV_PROJ);
pub const ATTN_OUT_IN: usize = q36k::attn::OUT_DIM as usize; // o_proj K = 4096
pub const ROPE_DIM: usize = 64;
pub const ROPE_THETA: f32 = 1e7;

// Gated DeltaNet (the fixed dimensions of q36k::gdn, as usize)
pub const GDN_K_HEADS: usize = q36k::gdn::NUM_K_HEADS as usize;
pub const GDN_V_HEADS: usize = q36k::gdn::NUM_V_HEADS as usize;
pub const GDN_HEAD_DIM: usize = q36k::gdn::HEAD_DIM as usize;
pub const GDN_KEY_DIM: usize = GDN_K_HEADS * GDN_HEAD_DIM; // 2048
pub const GDN_VALUE_DIM: usize = GDN_V_HEADS * GDN_HEAD_DIM; // 4096
pub const GDN_CONV_DIM: usize = q36k::gdn::CONV_DIM as usize; // 8192 = 2 GDN_KEY_DIM + GDN_VALUE_DIM
pub const GDN_CONV_K: usize = 4;
/// Fused in_proj_qkvz rows: [q 2048 | k 2048 | v 4096 | z 4096].
pub const GDN_QKVZ: usize = GDN_CONV_DIM + GDN_VALUE_DIM; // 12288
/// in_proj_ba rows: [b 32; a 32].
pub const GDN_BA: usize = q36k::gdn::BA_DIM as usize;
/// SSM state per (layer, slot): [Hv][V][K] bf16.
pub const GDN_SSM_STATE_BYTES: usize = q36k::gdn::SSM_BYTES;

// MoE
pub const EXPERTS: usize = 256;
pub const TOP_K: usize = 8;
pub const EXPERT_INTER: usize = 512;
pub const SHARED_INTER: usize = 512;

// KV cache
pub const PAGE_TOKENS: usize = q36k::attn::PAGE_TOKENS as usize;
/// Bytes per page per attention layer: [Hkv=2][128][K 256 | V 256] fp8.
pub const KV_PAGE_BYTES: usize = q36k::attn::PAGE_BYTES;

// MTP / stop tokens
pub const NUM_SPEC: usize = 4;
pub const EOS_IM_END: u32 = 248046;
pub const EOS_ENDOFTEXT: u32 = 248044;

/// Checkpoint tensor name for target layer `i`.
pub fn layer_prefix(i: usize) -> String {
    format!("model.language_model.layers.{i}.")
}
pub const MTP_LAYER_PREFIX: &str = "mtp.layers.0.";
