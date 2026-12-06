// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust `trtllm.engine.v1` (v1.1) gRPC adaptor for `qwen3.6-single-engine`.

pub mod pb {
    #![allow(clippy::all)]
    tonic::include_proto!("trtllm.engine.v1");
}

pub mod capabilities;
pub mod control;
pub mod engine_loop;
pub mod frame;
pub mod mock;
pub mod server;
pub mod session;
pub mod sha256;
pub mod validate;

/// Fixed Qwen3.6-35B-A3B model constants mirrored for host-only builds (kept in sync with `q36-model::config`).
pub const MODEL_VOCAB_SIZE: u32 = 248_320;
pub const MODEL_PAGE_TOKENS: u32 = 128;
pub const MODEL_EOS_IM_END: i32 = 248_046;
pub const MODEL_EOS_ENDOFTEXT: i32 = 248_044;

pub const ENGINE_NAME: &str = "qwen3.6-single-engine";
pub const PROTOCOL_MAJOR: u32 = 1;
pub const PROTOCOL_MINOR: u32 = 1;
pub const MAX_REQUEST_ID_BYTES: usize = 128;
pub const MAX_STOP_SEQUENCES: u32 = 64;
pub const MAX_STOP_SEQUENCE_LEN: u32 = 32;
pub const ITERATION_STATS_MAX: usize = 1000;
pub const MAX_GRPC_MESSAGE_BYTES: usize = 64 << 20;

#[cfg(feature = "gpu")]
const _: () = {
    assert!(MODEL_VOCAB_SIZE as usize == q36_model::config::VOCAB);
    assert!(MODEL_PAGE_TOKENS as usize == q36_model::config::PAGE_TOKENS);
    assert!(MODEL_EOS_IM_END as u32 == q36_model::config::EOS_IM_END);
    assert!(MODEL_EOS_ENDOFTEXT as u32 == q36_model::config::EOS_ENDOFTEXT);
};
