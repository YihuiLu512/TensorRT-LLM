// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! GPU-free scheduling and cache management for the q36 engine.
//!
//! * [`plan`]: the step-plan interface consumed by the executor (`q36-model`).
//! * `cache`: paged-KV block manager, content-addressed prefix tree over 128-token blocks, GDN state
//!   checkpoints, host offload tier, eviction policies.
//! * [`Scheduler`]: continuous batching with MTP verify, chunked prefill interleaving, admission control,
//!   preemption, checkpoint placement.

mod cache;
pub mod hash;
pub mod plan;
mod sched;

pub use cache::{window_start, CacheStats, WIN_NONE};
pub use plan::{
    CacheConfig, CacheOp, EvictOrder, Event, FinishReason, GdnInit, ReqId, Request, SamplingParams,
    SchedPolicy, SeqResult, SeqWork, SlotInit, StepPlan, StepResult, WorkKind,
};
pub use sched::{prompt_fits_kv, AuditReport, SchedMetrics, Scheduler};

#[cfg(test)]
mod tests;
