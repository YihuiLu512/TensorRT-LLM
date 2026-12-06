// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared core runtime state, `SessionService.Stream` state machine, step router, and slow-consumer flow control.

use std::collections::{BTreeSet, VecDeque};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use foldhash::HashMap as FastHashMap;
use foldhash::HashMapExt;
use futures_util::Stream;
use prost::Message;
use q36_sched::{FinishReason as SchedFinish, SchedMetrics};
use tokio::sync::{mpsc, oneshot, Notify};
use tonic::{Request, Response, Status, Streaming};
use tonic_health::server::HealthReporter;
use tonic_health::ServingStatus;

use crate::capabilities::{build_capabilities, default_session_limits, EngineStaticInfo};
use crate::engine_loop::{EngineHandle, EngineOutput, StepBatch};
use crate::frame::{
    encode_frame_reuse, merge_row_into, FrameRow, RowTokens, NO_STOP_INDEX, ROW_FLAG_FIRST_ROW,
    ROW_FLAG_HAS_EXTRA, ROW_FLAG_REQUEST_DONE, ROW_FLAG_SEQ_FINAL,
};
use crate::pb;
use crate::validate::{validate_request, ValidatedRequest};
use crate::{ITERATION_STATS_MAX, PROTOCOL_MAJOR, PROTOCOL_MINOR};

/// Standard P-1 health service names required by `ControlClient`.
pub const HEALTH_SERVICES: [&str; 4] = ["", "liveness", "readiness", "inference"];

pub struct ServerRuntimeOptions {
    pub session_limits: pb::SessionLimits,
    pub model_dir: Option<std::path::PathBuf>,
    pub tokenizer_dir: Option<std::path::PathBuf>,
    pub served_model_name: String,
    pub max_seq_len: u32,
}

impl Default for ServerRuntimeOptions {
    fn default() -> Self {
        Self {
            session_limits: default_session_limits(),
            model_dir: None,
            tokenizer_dir: None,
            served_model_name: "Qwen/Qwen3.6-35B-A3B".to_string(),
            max_seq_len: 262_144,
        }
    }
}

pub fn wall_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn wall_now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

/// Compact raw per-step statistics stored in the 1000-entry ring buffer; converted to
/// `pb::IterationStats` on demand by `ControlService.GetIterationStats` (or directly for the
/// subscribed session when `want_iteration_stats` is true).
#[derive(Clone, Debug)]
pub struct RawIterStats {
    pub iter: u64,
    pub timestamp_ns: u64,
    pub wall_time_unix_ms: u64,
    pub iter_latency_ms: f64,
    pub host_step_ms: f64,
    pub gpu_forward_ms: Option<f64>,
    pub ctx_requests: u32,
    pub gen_requests: u32,
    pub ctx_tokens: u32,
    pub gen_tokens: u32,
    pub num_draft_tokens: u64,
    pub num_accepted_tokens: u64,
    pub num_requests_with_drafts: u64,
    pub overlap_mode: bool,
    pub gpu_mem_usage_bytes: u64,
    pub sched: SchedMetrics,
}

impl RawIterStats {
    pub fn to_proto(&self, info: &EngineStaticInfo) -> pb::IterationStats {
        let m = &self.sched;
        let total_blocks = m.kv_pages_total;
        let free_blocks = m.kv_pages_free.saturating_add(m.kv_pages_cached);
        let used_blocks = total_blocks.saturating_sub(free_blocks);
        let hit_rate = if m.prompt_tokens > 0 {
            (m.prefix_hit_tokens as f64 / m.prompt_tokens as f64) as f32
        } else {
            0.0
        };

        let kv = pb::KvCacheStats {
            max_num_blocks: total_blocks,
            free_num_blocks: free_blocks,
            used_num_blocks: used_blocks,
            tokens_per_block: info.tokens_per_block,
            alloc_total_blocks: used_blocks,
            alloc_new_blocks: 0,
            reused_blocks: (m.prefix_hit_tokens / info.tokens_per_block.max(1) as u64) as u32,
            missed_blocks: (m.prompt_tokens.saturating_sub(m.prefix_hit_tokens)
                / info.tokens_per_block.max(1) as u64) as u32,
            cache_hit_rate: hit_rate,
        };

        let avg_dec = if self.gen_requests > 0 {
            (self.gen_requests as f64 + self.num_accepted_tokens as f64) as f32
                / self.gen_requests as f32
        } else {
            0.0
        };

        let inflight_batching = pb::InflightBatchingStats {
            num_scheduled_requests: self.ctx_requests + self.gen_requests,
            num_context_requests: self.ctx_requests,
            num_gen_requests: self.gen_requests,
            num_paused_requests: 0,
            num_ctx_tokens: self.ctx_tokens,
            micro_batch_id: 0,
            avg_num_decoded_tokens_per_iter: avg_dec,
            num_ctx_kv_tokens: 0,
            num_gen_kv_tokens: 0,
            num_queued_context_requests: m.waiting,
            num_queued_ctx_tokens: 0,
            num_queued_gen_requests: 0,
            num_queued_gen_kv_tokens: 0,
            num_paused_kv_tokens: 0,
        };

        let spec_decoding = if self.num_draft_tokens > 0 {
            Some(pb::IterSpecDecodingStats {
                num_draft_tokens: self.num_draft_tokens,
                num_accepted_tokens: self.num_accepted_tokens,
                num_requests_with_draft_tokens: self.num_requests_with_drafts,
                acceptance_length: if self.num_requests_with_drafts > 0 {
                    (self.num_requests_with_drafts + self.num_accepted_tokens) as f64
                        / self.num_requests_with_drafts as f64
                } else {
                    0.0
                },
                iter_latency_ms: 0.0,
                draft_overhead: 0.0,
            })
        } else {
            None
        };

        let pinned_mem = (m.host_kv_pages_used as u64).saturating_mul(m.kv_page_bytes)
            + (m.host_ckpts_used as u64).saturating_mul(m.ckpt_bytes);

        pb::IterationStats {
            iter: self.iter,
            timestamp_ns: self.timestamp_ns,
            wall_time_unix_ms: self.wall_time_unix_ms,
            iter_latency_ms: self.iter_latency_ms,
            new_active_requests_queue_latency_ms: 0.0,
            num_new_active_requests: self.ctx_requests,
            num_active_requests: m.running,
            num_queued_requests: m.waiting,
            num_completed_requests: m.requests_finished as u32,
            max_num_active_requests: info.max_batch_size,
            max_batch_size_static: info.max_batch_size,
            max_batch_size_tuner_recommended: info.max_batch_size,
            max_batch_size_runtime: info.max_batch_size,
            max_num_tokens_static: info.max_num_tokens,
            max_num_tokens_tuner_recommended: info.max_num_tokens,
            max_num_tokens_runtime: info.max_num_tokens,
            gpu_mem_usage_bytes: self.gpu_mem_usage_bytes,
            cpu_mem_usage_bytes: 0,
            pinned_mem_usage_bytes: pinned_mem,
            kv: Some(kv),
            cross_kv: None,
            static_batching: None,
            inflight_batching: Some(inflight_batching),
            spec_decoding,
            host_step_ms: Some(self.host_step_ms),
            prev_device_step_ms: None,
            gpu_forward_ms: self.gpu_forward_ms,
            scheduler_mode: if self.overlap_mode {
                pb::SchedulerMode::Overlap as i32
            } else {
                pb::SchedulerMode::NonOverlap as i32
            },
            rank: None,
            request_stats: Vec::new(),
            kv_iter_stats_json: None,
        }
    }
}

#[derive(Clone, Debug)]
pub enum OutboxUnit {
    Rows {
        rows: Vec<FrameRow>,
        iter_no: u64,
        approx_bytes: usize,
    },
    Ack {
        ack: pb::SubmitAck,
        approx_bytes: usize,
    },
    Notice {
        notice: pb::SessionNotice,
        approx_bytes: usize,
    },
    IterStats {
        stats: pb::IterationStats,
        approx_bytes: usize,
    },
}

impl OutboxUnit {
    #[inline]
    fn approx_bytes(&self) -> usize {
        match self {
            OutboxUnit::Rows { approx_bytes, .. }
            | OutboxUnit::Ack { approx_bytes, .. }
            | OutboxUnit::Notice { approx_bytes, .. }
            | OutboxUnit::IterStats { approx_bytes, .. } => *approx_bytes,
        }
    }
}

/// Cold per-request metadata accessed only on first row, stop-sequence matching, non-streaming
/// accumulation, or final row (boxed off the hot `InflightRequest` cache line).
pub struct InflightCold {
    pub prompt_len: u32,
    pub effective_max_tokens: u32,
    pub max_tokens_clamped: bool,
    pub end_id: i32,
    pub ignore_eos: bool,
    pub stop_sequences: Vec<Vec<i32>>,
    pub max_stop_seq_len: usize,
    pub want_perf: bool,
    pub accept_ns: u64,
    pub first_token_ns: u64,
    pub last_token_ns: u64,
    pub first_iter: u64,
    pub cancel_reason: i32,
    pub last_emitted_token: i32,
    pub has_emitted_token: bool,
    pub cached_tokens: u32,
    /// Full output buffer for non-streaming requests; rolling tail window of length
    /// `<= max_stop_seq_len` for streaming requests with `stop_sequences`; empty (0 bytes)
    /// for streaming requests without `stop_sequences`.
    pub output_tokens: Vec<i32>,
}

/// Compact 48-byte hot per-request state touched on every steady-state decode step:
/// fits inside a single 64-byte CPU cache line, eliminating the 3-4 cache-line misses per row
/// incurred when `ValidatedRequest` / `EngineRequest` lived inline.
pub struct InflightRequest {
    pub session_id: u64,
    pub handle: u64,
    pub engine_id: u64,
    pub decoding_iter: u32,
    pub completion_tokens: u32,
    /// Packed hot flags: bit 0 = streaming, bit 1 = has_stops, bit 2 = want_decoding_stats,
    /// bit 3 = want_perf, bit 4 = first_row_emitted, bit 5 = done.
    pub flags: u8,
    pub cold: Box<InflightCold>,
}

const INF_STREAMING: u8 = 1 << 0;
const INF_HAS_STOPS: u8 = 1 << 1;
const INF_WANT_DEC_STATS: u8 = 1 << 2;
const INF_WANT_PERF: u8 = 1 << 3;
const INF_FIRST_EMITTED: u8 = 1 << 4;
const INF_DONE: u8 = 1 << 5;

impl InflightRequest {
    #[inline]
    fn from_validated(session_id: u64, engine_id: u64, accept_ns: u64, vr: ValidatedRequest) -> Self {
        let mut flags = 0u8;
        if vr.streaming {
            flags |= INF_STREAMING;
        }
        if !vr.stop_sequences.is_empty() {
            flags |= INF_HAS_STOPS;
        }
        if vr.want_decoding_stats {
            flags |= INF_WANT_DEC_STATS;
        }
        if vr.want_perf {
            flags |= INF_WANT_PERF;
        }
        Self {
            session_id,
            handle: vr.handle,
            engine_id,
            decoding_iter: 0,
            completion_tokens: 0,
            flags,
            cold: Box::new(InflightCold {
                prompt_len: vr.prompt_len,
                effective_max_tokens: vr.effective_max_tokens,
                max_tokens_clamped: vr.max_tokens_clamped,
                end_id: vr.end_id,
                ignore_eos: vr.ignore_eos,
                stop_sequences: vr.stop_sequences,
                max_stop_seq_len: vr.max_stop_seq_len,
                want_perf: vr.want_perf,
                accept_ns,
                first_token_ns: 0,
                last_token_ns: 0,
                first_iter: 0,
                cancel_reason: pb::CancelReason::Unspecified as i32,
                last_emitted_token: 0,
                has_emitted_token: false,
                cached_tokens: 0,
                output_tokens: Vec::new(),
            }),
        }
    }
}

/// Dense direct-indexed ring table mapping monotonic `engine_id -> InflightRequest` with O(1)
/// array indexing (no hash function, no probing, no bucket pointer chase), falling back to a
/// `FastHashMap` only if an active span ever exceeds the 16K ring window.
pub struct EngineSlotTable {
    ring: Vec<Option<InflightRequest>>,
    overflow: FastHashMap<u64, InflightRequest>,
    len: usize,
}

const ENGINE_RING_BITS: usize = 14;
const ENGINE_RING_LEN: usize = 1 << ENGINE_RING_BITS; // 16,384 slots
const ENGINE_RING_MASK: usize = ENGINE_RING_LEN - 1;

impl EngineSlotTable {
    fn new() -> Self {
        let mut ring = Vec::with_capacity(ENGINE_RING_LEN);
        ring.resize_with(ENGINE_RING_LEN, || None);
        Self {
            ring,
            overflow: FastHashMap::new(),
            len: 0,
        }
    }

    #[inline]
    fn insert(&mut self, engine_id: u64, req: InflightRequest) {
        let idx = (engine_id as usize) & ENGINE_RING_MASK;
        let slot = unsafe { self.ring.get_unchecked_mut(idx) };
        if slot.is_none() {
            *slot = Some(req);
            self.len += 1;
        } else if slot.as_ref().unwrap().engine_id == engine_id {
            *slot = Some(req);
        } else if self.overflow.insert(engine_id, req).is_none() {
            self.len += 1;
        }
    }

    #[inline]
    fn get_mut(&mut self, engine_id: u64) -> Option<&mut InflightRequest> {
        let idx = (engine_id as usize) & ENGINE_RING_MASK;
        let slot = unsafe { self.ring.get_unchecked_mut(idx) };
        if let Some(ref mut inf) = slot {
            if inf.engine_id == engine_id {
                return Some(inf);
            }
        }
        if self.overflow.is_empty() {
            return None;
        }
        self.overflow.get_mut(&engine_id)
    }

    #[inline]
    fn remove(&mut self, engine_id: u64) -> Option<InflightRequest> {
        let idx = (engine_id as usize) & ENGINE_RING_MASK;
        let slot = unsafe { self.ring.get_unchecked_mut(idx) };
        if let Some(ref inf) = slot {
            if inf.engine_id == engine_id {
                self.len = self.len.saturating_sub(1);
                return slot.take();
            }
        }
        if !self.overflow.is_empty() {
            if let Some(inf) = self.overflow.remove(&engine_id) {
                self.len = self.len.saturating_sub(1);
                return Some(inf);
            }
        }
        None
    }

    fn drain_all(&mut self) -> Vec<InflightRequest> {
        let mut out = Vec::with_capacity(self.len);
        if self.len == 0 {
            return out;
        }
        for slot in &mut self.ring {
            if let Some(inf) = slot.take() {
                out.push(inf);
            }
        }
        for (_, inf) in self.overflow.drain() {
            out.push(inf);
        }
        self.len = 0;
        out
    }

    fn clear_and_collect_ids(&mut self) -> Vec<u64> {
        let mut ids = Vec::with_capacity(self.len);
        if self.len == 0 {
            return ids;
        }
        for slot in &mut self.ring {
            if let Some(inf) = slot.take() {
                ids.push(inf.engine_id);
            }
        }
        for (eid, _) in self.overflow.drain() {
            ids.push(eid);
        }
        self.len = 0;
        ids
    }
}

/// Compact session-lifetime handle registry enforcing `request.proto`'s non-reuse invariant
/// (handles are unique across the entire session, never reused after REQUEST_DONE or rejection).
///
/// Tracks a dense contiguous watermark `[base, watermark_end)` plus sparse out-of-order handles
/// in a `BTreeSet` (coalescing upward into the watermark whenever gaps close) and any handles
/// below `base`, keeping steady-state memory O(1) for monotonic frontend handle allocation.
#[derive(Default)]
pub struct UsedHandleSet {
    initialized: bool,
    base: u64,
    /// Exclusive upper bound of the contiguous used interval `[base, watermark_end)`.
    /// `None` only if the contiguous interval reached `u64::MAX` inclusively.
    watermark_end: Option<u64>,
    above: BTreeSet<u64>,
    below: BTreeSet<u64>,
}

impl UsedHandleSet {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn contains(&self, handle: u64) -> bool {
        if !self.initialized {
            return false;
        }
        if handle < self.base {
            return self.below.contains(&handle);
        }
        match self.watermark_end {
            Some(end) => handle < end || self.above.contains(&handle),
            None => true,
        }
    }

    /// Inserts `handle`. Returns `true` if newly inserted, `false` if already seen in this session.
    pub fn insert(&mut self, handle: u64) -> bool {
        if !self.initialized {
            self.initialized = true;
            self.base = handle;
            self.watermark_end = handle.checked_add(1);
            return true;
        }
        if handle < self.base {
            if handle.checked_add(1) == Some(self.base) {
                self.base = handle;
                while self.base > 0 && self.below.remove(&(self.base - 1)) {
                    self.base -= 1;
                }
                return true;
            }
            return self.below.insert(handle);
        }
        match self.watermark_end {
            None => false,
            Some(end) if handle < end => false,
            Some(end) if handle == end => {
                let mut next = end.checked_add(1);
                while let Some(n) = next {
                    if self.above.remove(&n) {
                        next = n.checked_add(1);
                    } else {
                        break;
                    }
                }
                self.watermark_end = next;
                true
            }
            Some(_) => self.above.insert(handle),
        }
    }
}

pub struct SessionInner {
    pub next_batch_seq: u64,
    pub inflight: FastHashMap<u64, u64>, // handle -> engine_id
    pub used_handles: UsedHandleSet,
    pub outbox: VecDeque<OutboxUnit>,
    pub outbox_rows_units: usize, // O(1) count of Rows units in outbox
    pub submit_in_progress: bool,
    pub staged_during_submit: VecDeque<OutboxUnit>,
    pub outbox_bytes: usize,
    pub encoding_bytes: usize, // in-flight frame currently being encoded off-lock
    pub emitted_frame_seq: u64,
    pub consumed_frame_seq: u64,
    pub unacked_frames: VecDeque<(u64, usize)>,
    pub unacked_bytes: usize,
    pub stall_since_ns: u64,
    pub dead_notice_emitted: bool,
    pub closing: bool,
    pub abort_status: Option<Status>,
    /// Recycled `Vec<FrameRow>` capacity returned by the writer after encoding, avoiding per-step
    /// heap alloc/free churn on the steady-state hot path.
    pub recycled_rows: Vec<FrameRow>,
}

pub struct SessionCtx {
    pub session_id: u64,
    pub frontend_label: String,
    pub effective_minor: u32,
    pub requested_iteration_stats: bool,
    pub want_iteration_stats: AtomicBool,
    pub inner: Mutex<SessionInner>,
    pub notify: Notify,
}

impl SessionCtx {
    fn new(
        session_id: u64,
        frontend_label: String,
        effective_minor: u32,
        requested_iteration_stats: bool,
        grant_iteration_stats: bool,
    ) -> Self {
        Self {
            session_id,
            frontend_label,
            effective_minor,
            requested_iteration_stats,
            want_iteration_stats: AtomicBool::new(grant_iteration_stats),
            inner: Mutex::new(SessionInner {
                next_batch_seq: 1,
                inflight: FastHashMap::new(),
                used_handles: UsedHandleSet::new(),
                outbox: VecDeque::new(),
                outbox_rows_units: 0,
                submit_in_progress: false,
                staged_during_submit: VecDeque::new(),
                outbox_bytes: 0,
                encoding_bytes: 0,
                emitted_frame_seq: 0,
                consumed_frame_seq: 0,
                unacked_frames: VecDeque::new(),
                unacked_bytes: 0,
                stall_since_ns: 0,
                dead_notice_emitted: false,
                closing: false,
                abort_status: None,
                recycled_rows: Vec::new(),
            }),
            notify: Notify::new(),
        }
    }
}

pub struct MutableCore {
    pub health: pb::HealthState,
    pub fatal_reason: String,
    pub draining: bool,
    pub stopping: bool,
    pub static_info: Option<Arc<EngineStaticInfo>>,
    pub caps: Arc<pb::Capabilities>,
    pub next_session_id: u64,
    pub sessions: FastHashMap<u64, Arc<SessionCtx>>,
    pub by_engine_id: EngineSlotTable,
    pub stats_subscriber_session_id: u64,
    pub iter_stats_ring: VecDeque<RawIterStats>,
    pub pending_probes: FastHashMap<u64, oneshot::Sender<Result<(), String>>>,
}

/// Cumulative adaptor stage timings (nanoseconds) updated via Relaxed atomics for profiling.
#[derive(Default)]
pub struct AdaptorStageMetrics {
    pub steps: AtomicU64,
    pub s1_stats_and_prep_ns: AtomicU64,
    pub s2_lookup_and_row_build_ns: AtomicU64,
    pub s3_outbox_enqueue_ns: AtomicU64,
    pub s4_pop_and_encode_ns: AtomicU64,
    pub s4_encode_only_ns: AtomicU64,
    pub s4_frames: AtomicU64,
}

pub struct CoreState {
    pub engine: EngineHandle,
    pub opts: ServerRuntimeOptions,
    pub started_at_unix_ms: u64,
    pub epoch: Instant,
    pub health_reporter: HealthReporter,
    pub ready_notify: Notify,
    pub coalesced_frames: AtomicU64,
    pub dropped_rows: AtomicU64,
    pub accepted_aggregated: AtomicU64,
    pub stage_metrics: AdaptorStageMetrics,
    pub mu: Mutex<MutableCore>,
}

impl CoreState {
    pub fn new(
        engine: EngineHandle,
        opts: ServerRuntimeOptions,
        health_reporter: HealthReporter,
    ) -> Arc<Self> {
        Arc::new(Self {
            engine,
            opts,
            started_at_unix_ms: wall_now_ms(),
            epoch: Instant::now(),
            health_reporter,
            ready_notify: Notify::new(),
            coalesced_frames: AtomicU64::new(0),
            dropped_rows: AtomicU64::new(0),
            accepted_aggregated: AtomicU64::new(0),
            stage_metrics: AdaptorStageMetrics::default(),
            mu: Mutex::new(MutableCore {
                health: pb::HealthState::Starting,
                fatal_reason: String::new(),
                draining: false,
                stopping: false,
                static_info: None,
                caps: Arc::new(pb::Capabilities::default()),
                next_session_id: 1,
                sessions: FastHashMap::new(),
                by_engine_id: EngineSlotTable::new(),
                stats_subscriber_session_id: 0,
                iter_stats_ring: VecDeque::with_capacity(ITERATION_STATS_MAX + 1),
                pending_probes: FastHashMap::new(),
            }),
        })
    }

    #[inline]
    pub fn mono_ns(&self) -> u64 {
        self.epoch.elapsed().as_nanos() as u64
    }

    pub async fn sync_grpc_health(&self, state: pb::HealthState) {
        let live = if state != pb::HealthState::Dead {
            ServingStatus::Serving
        } else {
            ServingStatus::NotServing
        };
        let ready = if matches!(state, pb::HealthState::Serving | pb::HealthState::Degraded) {
            ServingStatus::Serving
        } else {
            ServingStatus::NotServing
        };
        self.health_reporter.set_service_status("liveness", live).await;
        self.health_reporter.set_service_status("", ready).await;
        self.health_reporter.set_service_status("readiness", ready).await;
        self.health_reporter.set_service_status("inference", ready).await;
    }

    pub async fn wait_ready(&self) -> Result<(), String> {
        loop {
            let notified = self.ready_notify.notified();
            {
                let g = self.mu.lock().unwrap();
                match g.health {
                    pb::HealthState::Serving | pb::HealthState::Degraded => return Ok(()),
                    pb::HealthState::Dead => {
                        return Err(if g.fatal_reason.is_empty() {
                            "engine dead".into()
                        } else {
                            g.fatal_reason.clone()
                        });
                    }
                    _ => {}
                }
            }
            notified.await;
        }
    }

    /// Initiate graceful draining (emits `SESSION_NOTICE_KIND_DRAINING` to active sessions).
    pub async fn begin_drain(&self) {
        let sessions_to_notify: Vec<Arc<SessionCtx>> = {
            let mut g = self.mu.lock().unwrap();
            if g.draining {
                return;
            }
            g.draining = true;
            if g.health == pb::HealthState::Serving {
                g.health = pb::HealthState::NotServing;
            }
            g.sessions.values().cloned().collect()
        };
        self.sync_grpc_health(pb::HealthState::NotServing).await;

        let notice = pb::SessionNotice {
            kind: pb::SessionNoticeKind::Draining as i32,
            capabilities: None,
            message: "server is draining".to_string(),
        };
        let approx = notice.encoded_len() + 16;
        for sess in sessions_to_notify {
            let mut si = sess.inner.lock().unwrap();
            if !si.closing {
                let unit = OutboxUnit::Notice {
                    notice: notice.clone(),
                    approx_bytes: approx,
                };
                si.outbox_bytes += approx;
                if si.submit_in_progress {
                    si.staged_during_submit.push_back(unit);
                } else {
                    si.outbox.push_back(unit);
                }
                drop(si);
                sess.notify.notify_one();
            }
        }
    }

    /// Cancel all remaining in-flight requests and stop sessions cleanly.
    pub async fn shutdown(&self) {
        self.begin_drain().await;
        let to_abort: Vec<u64>;
        let sessions: Vec<Arc<SessionCtx>>;
        {
            let mut g = self.mu.lock().unwrap();
            g.stopping = true;
            to_abort = g.by_engine_id.clear_and_collect_ids();
            for (_, tx) in g.pending_probes.drain() {
                let _ = tx.send(Err("server shutting down".to_string()));
            }
            sessions = g.sessions.values().cloned().collect();
        }
        self.engine.abort_batch(to_abort);
        for sess in sessions {
            let mut si = sess.inner.lock().unwrap();
            si.closing = true;
            if si.abort_status.is_none() {
                si.abort_status = Some(Status::unavailable("server shutting down"));
            }
            si.inflight.clear();
            drop(si);
            sess.notify.notify_one();
        }
        self.engine.shutdown();
    }
}

/// Checks slow-consumer hard watermark (FC-22) and stall timeout (FC-23) under `sess.inner`.
/// Returns `true` iff this call newly tripped slow-consumer termination.
fn check_slow_consumer_locked(
    si: &mut SessionInner,
    lim: &pb::SessionLimits,
    now_ns: u64,
) -> bool {
    if si.abort_status.is_some() {
        return false;
    }
    let unconsumed = (si.outbox_bytes + si.encoding_bytes + si.unacked_bytes) as u64;
    if lim.session_hard_unconsumed_bytes > 0 && unconsumed > lim.session_hard_unconsumed_bytes {
        si.closing = true;
        si.abort_status = Some(Status::unavailable(
            "slow consumer: session hard unconsumed bytes exceeded",
        ));
        si.outbox.clear();
        si.outbox_rows_units = 0;
        si.staged_during_submit.clear();
        si.outbox_bytes = 0;
        return true;
    }

    let has_unacked = si.emitted_frame_seq > si.consumed_frame_seq;
    let has_backlog = !si.outbox.is_empty()
        || !si.staged_during_submit.is_empty()
        || (lim.merge_unconsumed_bytes > 0 && unconsumed > lim.merge_unconsumed_bytes);
    if !has_unacked || !has_backlog {
        si.stall_since_ns = 0;
        return false;
    }

    if si.stall_since_ns == 0 {
        si.stall_since_ns = now_ns;
        return false;
    }
    let elapsed_ms = now_ns.saturating_sub(si.stall_since_ns) / 1_000_000;
    if lim.session_stall_timeout_ms > 0 && elapsed_ms >= lim.session_stall_timeout_ms as u64 {
        si.closing = true;
        si.abort_status = Some(Status::unavailable(
            "slow consumer: session stall timeout exceeded",
        ));
        si.outbox.clear();
        si.outbox_rows_units = 0;
        si.staged_during_submit.clear();
        si.outbox_bytes = 0;
        return true;
    }
    false
}

/// Returns the smallest matching index in `stop_sequences` whose tokens are a suffix of `output_tokens`.
#[inline]
pub fn match_stop_sequence(output_tokens: &[i32], stop_sequences: &[Vec<i32>]) -> i32 {
    let n = output_tokens.len();
    if n == 0 || stop_sequences.is_empty() {
        return NO_STOP_INDEX;
    }
    let last_tok = output_tokens[n - 1];
    for (idx, seq) in stop_sequences.iter().enumerate() {
        let slen = seq.len();
        if slen > 0 && slen <= n && seq[slen - 1] == last_tok {
            if slen == 1 || output_tokens[n - slen..n - 1] == seq[..slen - 1] {
                return idx as i32;
            }
        }
    }
    NO_STOP_INDEX
}

#[inline]
fn push_outbox_locked(si: &mut SessionInner, unit: OutboxUnit) -> bool {
    let is_rows = matches!(unit, OutboxUnit::Rows { .. });
    si.outbox_bytes += unit.approx_bytes();
    if si.submit_in_progress {
        si.staged_during_submit.push_back(unit);
        false
    } else {
        if is_rows {
            si.outbox_rows_units += 1;
        }
        si.outbox.push_back(unit);
        true
    }
}

#[inline]
fn pop_outbox_locked(si: &mut SessionInner) -> Option<OutboxUnit> {
    let u = si.outbox.pop_front()?;
    if matches!(u, OutboxUnit::Rows { .. }) {
        si.outbox_rows_units = si.outbox_rows_units.saturating_sub(1);
    }
    si.outbox_bytes = si.outbox_bytes.saturating_sub(u.approx_bytes());
    Some(u)
}

/// Reusable scratch buffers for the single `run_engine_router` task (zero per-step container allocs).
struct RouterScratch {
    rows_by_session: FastHashMap<u64, Vec<FrameRow>>,
    finished_by_session: FastHashMap<u64, Vec<u64>>,
    sessions_lookup: FastHashMap<u64, Arc<SessionCtx>>,
    extra_aborts: Vec<u64>,
    completed_probes: Vec<(oneshot::Sender<Result<(), String>>, Result<(), String>)>,
    slow_sessions: Vec<Arc<SessionCtx>>,
    /// Single-session fast-path buffer (avoids `rows_by_session` HashMap entirely when 1 session active).
    single_session_rows: Vec<FrameRow>,
    single_session_finished: Vec<u64>,
}

impl RouterScratch {
    fn new() -> Self {
        Self {
            rows_by_session: FastHashMap::new(),
            finished_by_session: FastHashMap::new(),
            sessions_lookup: FastHashMap::new(),
            extra_aborts: Vec::new(),
            completed_probes: Vec::new(),
            slow_sessions: Vec::new(),
            single_session_rows: Vec::with_capacity(256),
            single_session_finished: Vec::new(),
        }
    }
}

/// Runs the background router task that consumes step-batched `EngineOutput` directly from the
/// `q36-engine` thread and routes columnar rows per session (no per-request channel fan-out).
pub async fn run_engine_router(
    state: Arc<CoreState>,
    mut rx: mpsc::UnboundedReceiver<EngineOutput>,
) {
    let mut stall_ticker = tokio::time::interval(Duration::from_millis(250));
    stall_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut scratch = RouterScratch::new();

    loop {
        tokio::select! {
            maybe_out = rx.recv() => {
                let Some(out) = maybe_out else {
                    break;
                };
                match out {
                    EngineOutput::Ready { cache_cfg, policy, load_ms } => {
                        let info = Arc::new(EngineStaticInfo::from_runtime(
                            state.opts.model_dir.clone(),
                            state.opts.tokenizer_dir.clone(),
                            state.opts.served_model_name.clone(),
                            state.opts.max_seq_len,
                            cache_cfg,
                            policy,
                            load_ms,
                        ));
                        let caps = Arc::new(build_capabilities(&info));
                        {
                            let mut g = state.mu.lock().unwrap();
                            g.static_info = Some(info);
                            g.caps = caps;
                            if !g.draining && !g.stopping && g.health == pb::HealthState::Starting {
                                g.health = pb::HealthState::Serving;
                            }
                        }
                        state.sync_grpc_health(pb::HealthState::Serving).await;
                        state.ready_notify.notify_waiters();
                        tracing::info!("q36-serve-grpc engine ready ({load_ms:.1} ms)");
                    }
                    EngineOutput::Step(batch) => {
                        handle_step_batch(&state, batch, &mut scratch);
                    }
                    EngineOutput::Fatal(reason) => {
                        handle_engine_dead(&state, reason).await;
                        break;
                    }
                }
            }
            _ = stall_ticker.tick() => {
                sweep_slow_consumers(&state);
            }
        }
    }
}

fn handle_step_batch(state: &Arc<CoreState>, batch: StepBatch, sc: &mut RouterScratch) {
    let t_s0 = Instant::now();
    let now_ns = state.mono_ns();
    let iter_no = batch.iter;
    let ev_len = batch.events.len();

    sc.extra_aborts.clear();
    sc.completed_probes.clear();
    sc.slow_sessions.clear();
    sc.sessions_lookup.clear();
    sc.rows_by_session.clear();
    sc.finished_by_session.clear();
    sc.single_session_rows.clear();
    sc.single_session_finished.clear();

    let mut stats_target: Option<(Arc<SessionCtx>, pb::IterationStats)> = None;
    let mut fast_single_sid: u64 = 0;
    let mut fast_single_sess: Option<Arc<SessionCtx>> = None;
    let mut single_session_approx_bytes: usize = 64;
    let t_s1_end;

    {
        let mut g = state.mu.lock().unwrap();

        // Store compact RawIterStats in the ring buffer (zero protobuf alloc unless a session
        // actively subscribed to IterationStats).
        let raw_stats = RawIterStats {
            iter: batch.iter,
            timestamp_ns: now_ns,
            wall_time_unix_ms: wall_now_ms(),
            iter_latency_ms: batch.iter_latency_ms,
            host_step_ms: batch.host_step_ms,
            gpu_forward_ms: batch.gpu_forward_ms,
            ctx_requests: batch.ctx_requests,
            gen_requests: batch.gen_requests,
            ctx_tokens: batch.ctx_tokens,
            gen_tokens: batch.gen_tokens,
            num_draft_tokens: batch.num_draft_tokens,
            num_accepted_tokens: batch.num_accepted_tokens,
            num_requests_with_drafts: batch.num_requests_with_drafts,
            overlap_mode: batch.overlap_mode,
            gpu_mem_usage_bytes: batch.gpu_mem_usage_bytes,
            sched: batch.sched_metrics,
        };
        if g.stats_subscriber_session_id != 0 {
            if let Some(sub) = g.sessions.get(&g.stats_subscriber_session_id) {
                if sub.want_iteration_stats.load(Ordering::Acquire) {
                    if let Some(ref info) = g.static_info {
                        stats_target = Some((sub.clone(), raw_stats.to_proto(info)));
                    }
                }
            }
        }
        if g.iter_stats_ring.len() >= ITERATION_STATS_MAX {
            g.iter_stats_ring.pop_front();
        }
        g.iter_stats_ring.push_back(raw_stats);

        // Single-session fast path (typical single-frontend deployment): avoids per-row HashMap
        // lookup on session_id and borrows recycled row Vec capacity.
        if g.sessions.len() == 1 {
            if let Some((&sid, s)) = g.sessions.iter().next() {
                fast_single_sid = sid;
                fast_single_sess = Some(s.clone());
                if sc.single_session_rows.capacity() < ev_len {
                    sc.single_session_rows.reserve(ev_len - sc.single_session_rows.capacity());
                }
            }
        }

        let has_probes = !g.pending_probes.is_empty();
        t_s1_end = Instant::now();

        let flat = batch.events;
        let ids = &flat.ids;
        let tok_offsets = &flat.tok_offsets;
        let all_tokens = &flat.tokens;
        let finish_tags = &flat.finish_tag;
        let mut cached_cursor = 0usize;

        for idx in 0..ids.len() {
            let eid = ids[idx];
            let t0 = tok_offsets[idx] as usize;
            let t1 = tok_offsets[idx + 1] as usize;
            let new_tokens = &all_tokens[t0..t1];
            let ftag = finish_tags[idx];
            let finished_info: Option<(SchedFinish, u32)> = if ftag == 0 {
                None
            } else {
                let reason = match ftag {
                    1 => SchedFinish::Stop,
                    2 => SchedFinish::Length,
                    _ => SchedFinish::Abort,
                };
                let mut cached = 0u32;
                if cached_cursor < flat.finished_cached.len()
                    && flat.finished_cached[cached_cursor].0 == idx as u32
                {
                    cached = flat.finished_cached[cached_cursor].1;
                    cached_cursor += 1;
                }
                Some((reason, cached))
            };

            if has_probes && g.pending_probes.contains_key(&eid) {
                if let Some((reason, _)) = finished_info {
                    if let Some(tx) = g.pending_probes.remove(&eid) {
                        let res = match reason {
                            SchedFinish::Abort => Err("health probe aborted".to_string()),
                            SchedFinish::Stop | SchedFinish::Length => Ok(()),
                        };
                        sc.completed_probes.push((tx, res));
                    }
                }
                continue;
            }

            let Some(inf) = g.by_engine_id.get_mut(eid) else {
                state.dropped_rows.fetch_add(1, Ordering::Relaxed);
                continue;
            };
            let flags = inf.flags;
            if (flags & INF_DONE) != 0 {
                continue;
            }

            // Ultra-fast steady-state decode path:
            //   - already emitted first row (INF_FIRST_EMITTED)
            //   - streaming without stop_sequences (INF_STREAMING, !INF_HAS_STOPS)
            //   - non-final event (finished_info.is_none())
            //   - no perf timing requested (!INF_WANT_PERF)
            // Touches ONLY the single 64-byte hot cache line of `InflightRequest` (never derefs `inf.cold`).
            if finished_info.is_none()
                && (flags & (INF_STREAMING | INF_HAS_STOPS | INF_WANT_PERF | INF_FIRST_EMITTED))
                    == (INF_STREAMING | INF_FIRST_EMITTED)
            {
                let n_new = new_tokens.len();
                if n_new > 0 {
                    inf.decoding_iter += 1;
                    inf.completion_tokens = inf.completion_tokens.saturating_add(n_new as u32);
                }
                let row_tokens = if n_new == 1 {
                    RowTokens::from_one(new_tokens[0] as i32)
                } else {
                    RowTokens::from_u32_slice(new_tokens)
                };
                let mut row = FrameRow::with_tokens(inf.handle, row_tokens);
                if (flags & INF_WANT_DEC_STATS) != 0 {
                    row.decoding_iter = inf.decoding_iter;
                }
                let sid = inf.session_id;
                if sid == fast_single_sid && fast_single_sess.is_some() {
                    single_session_approx_bytes += 24 + n_new * 4;
                    sc.single_session_rows.push(row);
                } else {
                    sc.rows_by_session.entry(sid).or_default().push(row);
                }
                continue;
            }

            // General path (first row, final row, stop_sequences, non-streaming, or want_perf).
            let streaming = (flags & INF_STREAMING) != 0;
            let has_stops = (flags & INF_HAS_STOPS) != 0;
            let want_dec_stats = (flags & INF_WANT_DEC_STATS) != 0;
            let cold = &mut *inf.cold;

            if !new_tokens.is_empty() {
                if cold.first_token_ns == 0 {
                    cold.first_token_ns = now_ns;
                }
                cold.last_token_ns = now_ns;
                if cold.first_iter == 0 {
                    cold.first_iter = iter_no;
                }
                inf.decoding_iter += 1;
            }

            if let Some((_, cached)) = finished_info {
                cold.cached_tokens = cached;
            }

            let mut matched_stop_idx = NO_STOP_INDEX;

            let emit_tokens: RowTokens = if streaming && !has_stops {
                let n_new = new_tokens.len();
                if n_new > 0 {
                    inf.completion_tokens = inf.completion_tokens.saturating_add(n_new as u32);
                    cold.last_emitted_token = new_tokens[n_new - 1] as i32;
                    cold.has_emitted_token = true;
                }
                if n_new == 1 {
                    RowTokens::from_one(new_tokens[0] as i32)
                } else {
                    RowTokens::from_u32_slice(new_tokens)
                }
            } else if streaming {
                // Streaming with stop_sequences: bounded rolling tail window `<= max_stop_seq_len`.
                let mut emit = RowTokens::new();
                let max_win = cold.max_stop_seq_len;
                for &t_u32 in new_tokens {
                    let tid = t_u32 as i32;
                    inf.completion_tokens = inf.completion_tokens.saturating_add(1);
                    cold.last_emitted_token = tid;
                    cold.has_emitted_token = true;
                    cold.output_tokens.push(tid);
                    emit.push(tid);
                    let sidx = match_stop_sequence(&cold.output_tokens, &cold.stop_sequences);
                    if sidx != NO_STOP_INDEX {
                        matched_stop_idx = sidx;
                        if finished_info.is_none() {
                            sc.extra_aborts.push(eid);
                        }
                        break;
                    }
                    if max_win > 0 && cold.output_tokens.len() > max_win * 2 {
                        let keep_from = cold.output_tokens.len() - max_win;
                        cold.output_tokens.copy_within(keep_from.., 0);
                        cold.output_tokens.truncate(max_win);
                    }
                }
                emit
            } else {
                // Non-streaming: retain full output until final row.
                for &t_u32 in new_tokens {
                    let tid = t_u32 as i32;
                    inf.completion_tokens = inf.completion_tokens.saturating_add(1);
                    cold.last_emitted_token = tid;
                    cold.has_emitted_token = true;
                    cold.output_tokens.push(tid);
                    if has_stops {
                        let sidx = match_stop_sequence(&cold.output_tokens, &cold.stop_sequences);
                        if sidx != NO_STOP_INDEX {
                            matched_stop_idx = sidx;
                            if finished_info.is_none() {
                                sc.extra_aborts.push(eid);
                            }
                            break;
                        }
                    }
                }
                RowTokens::new()
            };

            let is_final = finished_info.is_some() || matched_stop_idx != NO_STOP_INDEX;
            if !streaming && !is_final {
                continue;
            }

            let finish_reason = if !is_final {
                pb::FinishReason::NotFinished
            } else if matched_stop_idx != NO_STOP_INDEX {
                pb::FinishReason::StopSequence
            } else if let Some((sched_reason, _)) = finished_info {
                match sched_reason {
                    SchedFinish::Stop => {
                        if !cold.ignore_eos
                            && cold.has_emitted_token
                            && cold.last_emitted_token == cold.end_id
                        {
                            pb::FinishReason::EndId
                        } else if has_stops {
                            let sidx =
                                match_stop_sequence(&cold.output_tokens, &cold.stop_sequences);
                            if sidx != NO_STOP_INDEX {
                                matched_stop_idx = sidx;
                                pb::FinishReason::StopSequence
                            } else {
                                pb::FinishReason::EndId
                            }
                        } else {
                            pb::FinishReason::EndId
                        }
                    }
                    SchedFinish::Length => pb::FinishReason::Length,
                    SchedFinish::Abort => pb::FinishReason::Cancelled,
                }
            } else {
                pb::FinishReason::Length
            };

            let row_tokens = if streaming {
                emit_tokens
            } else {
                RowTokens::from_vec(std::mem::take(&mut cold.output_tokens))
            };

            let mut row = FrameRow::with_tokens(inf.handle, row_tokens);
            row.finish = finish_reason as u8;
            row.stop_index = matched_stop_idx;
            if want_dec_stats {
                row.decoding_iter = inf.decoding_iter;
            }
            row.cached_tokens = cold.cached_tokens;

            // Only allocate `Box<pb::RowExtra>` on first or final row.
            let need_first = (flags & INF_FIRST_EMITTED) == 0;
            if need_first || is_final {
                let mut extra = Box::new(pb::RowExtra::default());
                if need_first {
                    inf.flags |= INF_FIRST_EMITTED;
                    row.row_flags |= ROW_FLAG_FIRST_ROW;
                    extra.prompt_info = Some(pb::PromptInfo {
                        engine_request_id: inf.engine_id,
                        prompt_len: cold.prompt_len,
                        expanded_prompt_tokens: Vec::new(),
                        max_tokens: cold.effective_max_tokens,
                        max_tokens_clamped: cold.max_tokens_clamped,
                        prompt_logprobs: None,
                        prefill_usage: None,
                        tensors: Vec::new(),
                        ctx_chunks: None,
                    });
                }

                if is_final {
                    inf.flags |= INF_DONE;
                    row.row_flags |= ROW_FLAG_SEQ_FINAL | ROW_FLAG_REQUEST_DONE;
                    let comp_tokens = inf.completion_tokens;
                    let avg_toks = if inf.decoding_iter > 0 {
                        comp_tokens as f32 / inf.decoding_iter as f32
                    } else {
                        0.0
                    };
                    let timing = if cold.want_perf {
                        Some(pb::RequestTiming {
                            host_accept_ns: cold.accept_ns,
                            first_scheduled_us: Some(0),
                            first_token_us: (cold.first_token_ns > 0
                                && cold.first_token_ns >= cold.accept_ns)
                                .then(|| (cold.first_token_ns - cold.accept_ns) / 1000),
                            last_token_us: (cold.last_token_ns > 0
                                && cold.last_token_ns >= cold.accept_ns)
                                .then(|| (cold.last_token_ns - cold.accept_ns) / 1000),
                            kv_transfer_start_us: None,
                            kv_transfer_end_us: None,
                            kv_transfer_bytes: None,
                            kv_blocks: None,
                            kv_cache_hit_rate: if cold.prompt_len > 0 {
                                cold.cached_tokens as f32 / cold.prompt_len as f32
                            } else {
                                0.0
                            },
                            first_iter: if cold.first_iter > 0 {
                                cold.first_iter
                            } else {
                                iter_no
                            },
                            last_iter: iter_no,
                            kv_transfer_local_bytes: None,
                            kv_transfer_local_duration_s: None,
                        })
                    } else {
                        None
                    };
                    let cancel_reason = if finish_reason == pb::FinishReason::Cancelled {
                        if cold.cancel_reason != pb::CancelReason::Unspecified as i32 {
                            cold.cancel_reason
                        } else {
                            pb::CancelReason::ClientDisconnected as i32
                        }
                    } else {
                        pb::CancelReason::Unspecified as i32
                    };

                    extra.final_info = Some(pb::FinalInfo {
                        usage: Some(pb::Usage {
                            prompt_tokens: cold.prompt_len,
                            completion_tokens: comp_tokens,
                            cached_tokens: cold.cached_tokens,
                        }),
                        prefill_usage: None,
                        decoding: Some(pb::DecodingStats {
                            decoding_iter: inf.decoding_iter,
                            avg_decoded_tokens_per_iter: avg_toks,
                        }),
                        spec: None,
                        timing,
                        time_breakdown: None,
                        tensors: Vec::new(),
                        cancel_reason,
                        diag: None,
                        ctx_chunks: None,
                    });
                }
                row.row_flags |= ROW_FLAG_HAS_EXTRA;
                row.extra = Some(extra);
            }

            let sid = inf.session_id;
            let handle = inf.handle;
            if sid == fast_single_sid && fast_single_sess.is_some() {
                single_session_approx_bytes += row.estimated_bytes();
                sc.single_session_rows.push(row);
                if is_final {
                    sc.single_session_finished.push(handle);
                }
            } else {
                sc.rows_by_session.entry(sid).or_default().push(row);
                if is_final {
                    sc.finished_by_session.entry(sid).or_default().push(handle);
                }
            }

            if is_final {
                g.by_engine_id.remove(eid);
            }
        }

        if !sc.rows_by_session.is_empty() || !sc.finished_by_session.is_empty() {
            for &sid in sc.rows_by_session.keys() {
                if let Some(s) = g.sessions.get(&sid) {
                    sc.sessions_lookup.insert(sid, s.clone());
                }
            }
            for &sid in sc.finished_by_session.keys() {
                if !sc.sessions_lookup.contains_key(&sid) {
                    if let Some(s) = g.sessions.get(&sid) {
                        sc.sessions_lookup.insert(sid, s.clone());
                    }
                }
            }
        }
        drop(g);
        drop(flat);
    }
    let t_s2_end = Instant::now();

    for (tx, res) in sc.completed_probes.drain(..) {
        let _ = tx.send(res);
    }

    if !sc.extra_aborts.is_empty() {
        let aborts = std::mem::take(&mut sc.extra_aborts);
        state.engine.abort_batch(aborts);
    }

    // Fast single-session enqueue + batched inflight removal in ONE `sess.inner` lock acquisition.
    if let Some(sess) = fast_single_sess {
        if !sc.single_session_rows.is_empty() || !sc.single_session_finished.is_empty() {
            let approx = if sc.single_session_rows.is_empty() {
                0
            } else {
                single_session_approx_bytes
            };
            let mut should_notify = false;
            let tripped = {
                let mut si = sess.inner.lock().unwrap();
                for &h in &sc.single_session_finished {
                    si.inflight.remove(&h);
                }
                if si.closing {
                    false
                } else {
                    if !sc.single_session_rows.is_empty() {
                        // Swap with session's recycled buffer so steady-state avoids heap allocs.
                        let mut rows = std::mem::take(&mut si.recycled_rows);
                        std::mem::swap(&mut rows, &mut sc.single_session_rows);
                        sc.single_session_rows.clear();
                        let unit = OutboxUnit::Rows {
                            rows,
                            iter_no,
                            approx_bytes: approx,
                        };
                        should_notify = push_outbox_locked(&mut si, unit);
                    }
                    check_slow_consumer_locked(&mut si, &state.opts.session_limits, now_ns)
                }
            };
            if tripped {
                sc.slow_sessions.push(sess);
            } else if should_notify {
                sess.notify.notify_one();
            }
        }
    }

    // Multi-session path: batch inflight removals + row enqueue per session (1 lock per session).
    if !sc.rows_by_session.is_empty() || !sc.finished_by_session.is_empty() {
        for (sid, rows) in sc.rows_by_session.drain() {
            let Some(sess) = sc.sessions_lookup.get(&sid) else {
                continue;
            };
            let fin_handles = sc.finished_by_session.remove(&sid);
            let approx = 64 + rows.iter().map(FrameRow::estimated_bytes).sum::<usize>();
            let mut should_notify = false;
            let tripped = {
                let mut si = sess.inner.lock().unwrap();
                if let Some(ref hs) = fin_handles {
                    for &h in hs {
                        si.inflight.remove(&h);
                    }
                }
                if si.closing {
                    false
                } else {
                    let unit = OutboxUnit::Rows {
                        rows,
                        iter_no,
                        approx_bytes: approx,
                    };
                    should_notify = push_outbox_locked(&mut si, unit);
                    check_slow_consumer_locked(&mut si, &state.opts.session_limits, now_ns)
                }
            };
            if tripped {
                sc.slow_sessions.push(sess.clone());
            } else if should_notify {
                sess.notify.notify_one();
            }
        }
        // Any sessions that only had finished handles (unlikely, defensive).
        for (sid, hs) in sc.finished_by_session.drain() {
            if let Some(sess) = sc.sessions_lookup.get(&sid) {
                let mut si = sess.inner.lock().unwrap();
                for h in hs {
                    si.inflight.remove(&h);
                }
            }
        }
    }

    // Push IterationStats to the single subscribed session.
    if let Some((sub, st_proto)) = stats_target {
        let approx = st_proto.encoded_len() + 16;
        let notify = {
            let mut si = sub.inner.lock().unwrap();
            if !si.closing {
                let unit = OutboxUnit::IterStats {
                    stats: st_proto,
                    approx_bytes: approx,
                };
                push_outbox_locked(&mut si, unit)
            } else {
                false
            }
        };
        if notify {
            sub.notify.notify_one();
        }
    }

    for sess in sc.slow_sessions.drain(..) {
        abort_slow_consumer_inflight(state, &sess);
        sess.notify.notify_one();
    }

    let t_s3_end = Instant::now();
    state.stage_metrics.steps.fetch_add(1, Ordering::Relaxed);
    state.stage_metrics.s1_stats_and_prep_ns.fetch_add(
        t_s1_end.saturating_duration_since(t_s0).as_nanos() as u64,
        Ordering::Relaxed,
    );
    state.stage_metrics.s2_lookup_and_row_build_ns.fetch_add(
        t_s2_end.saturating_duration_since(t_s1_end).as_nanos() as u64,
        Ordering::Relaxed,
    );
    state.stage_metrics.s3_outbox_enqueue_ns.fetch_add(
        t_s3_end.saturating_duration_since(t_s2_end).as_nanos() as u64,
        Ordering::Relaxed,
    );
}

fn sweep_slow_consumers(state: &Arc<CoreState>) {
    let now_ns = state.mono_ns();
    let sessions: Vec<Arc<SessionCtx>> = {
        let g = state.mu.lock().unwrap();
        g.sessions.values().cloned().collect()
    };
    for sess in sessions {
        let tripped = {
            let mut si = sess.inner.lock().unwrap();
            if si.closing {
                false
            } else {
                check_slow_consumer_locked(&mut si, &state.opts.session_limits, now_ns)
            }
        };
        if tripped {
            abort_slow_consumer_inflight(state, &sess);
            sess.notify.notify_one();
        }
    }
}

fn abort_slow_consumer_inflight(state: &Arc<CoreState>, sess: &Arc<SessionCtx>) {
    let eids: Vec<u64> = {
        let mut si = sess.inner.lock().unwrap();
        si.inflight.drain().map(|(_, eid)| eid).collect()
    };
    if !eids.is_empty() {
        {
            let mut g = state.mu.lock().unwrap();
            for &eid in &eids {
                g.by_engine_id.remove(eid);
            }
        }
        state.engine.abort_batch(eids);
    }
}

async fn handle_engine_dead(state: &Arc<CoreState>, reason: String) {
    let sessions: Vec<Arc<SessionCtx>>;
    let mut rows_by_session: FastHashMap<u64, Vec<FrameRow>> = FastHashMap::new();
    let probes: Vec<oneshot::Sender<Result<(), String>>>;

    {
        let mut g = state.mu.lock().unwrap();
        g.health = pb::HealthState::Dead;
        g.fatal_reason = reason.clone();
        probes = g.pending_probes.drain().map(|(_, tx)| tx).collect();
        sessions = g.sessions.values().cloned().collect();

        for mut inf in g.by_engine_id.drain_all() {
            if (inf.flags & INF_DONE) != 0 {
                continue;
            }
            inf.flags |= INF_DONE;
            let cold = &*inf.cold;
            let mut row = FrameRow::new(inf.handle);
            row.finish = pb::FinishReason::Error as u8;
            row.row_flags = ROW_FLAG_SEQ_FINAL | ROW_FLAG_REQUEST_DONE | ROW_FLAG_HAS_EXTRA;
            let mut extra = Box::new(pb::RowExtra::default());
            if (inf.flags & INF_FIRST_EMITTED) == 0 {
                row.row_flags |= ROW_FLAG_FIRST_ROW;
                extra.prompt_info = Some(pb::PromptInfo {
                    engine_request_id: inf.engine_id,
                    prompt_len: cold.prompt_len,
                    expanded_prompt_tokens: Vec::new(),
                    max_tokens: cold.effective_max_tokens,
                    max_tokens_clamped: cold.max_tokens_clamped,
                    prompt_logprobs: None,
                    prefill_usage: None,
                    tensors: Vec::new(),
                    ctx_chunks: None,
                });
            }
            extra.final_info = Some(pb::FinalInfo {
                usage: Some(pb::Usage {
                    prompt_tokens: cold.prompt_len,
                    completion_tokens: inf.completion_tokens,
                    cached_tokens: cold.cached_tokens,
                }),
                decoding: Some(pb::DecodingStats {
                    decoding_iter: inf.decoding_iter,
                    avg_decoded_tokens_per_iter: 0.0,
                }),
                ..Default::default()
            });
            extra.error = Some(pb::ErrorInfo {
                code: pb::ErrorCode::EngineDead as i32,
                retry_scope: pb::RetryScope::SameRequest as i32,
                field: None,
                message: reason.clone(),
                engine_fatal: true,
            });
            row.extra = Some(extra);
            rows_by_session.entry(inf.session_id).or_default().push(row);
        }
    }

    state.sync_grpc_health(pb::HealthState::Dead).await;
    state.ready_notify.notify_waiters();

    for tx in probes {
        let _ = tx.send(Err(reason.clone()));
    }

    let notice = pb::SessionNotice {
        kind: pb::SessionNoticeKind::EngineDead as i32,
        capabilities: None,
        message: reason,
    };
    let notice_bytes = notice.encoded_len() + 16;

    for sess in sessions {
        let rows = rows_by_session.remove(&sess.session_id).unwrap_or_default();
        {
            let mut si = sess.inner.lock().unwrap();
            si.inflight.clear();
            si.dead_notice_emitted = true;
            if !si.closing {
                if !rows.is_empty() {
                    let approx = 64 + rows.iter().map(FrameRow::estimated_bytes).sum::<usize>();
                    let unit = OutboxUnit::Rows {
                        rows,
                        iter_no: 0,
                        approx_bytes: approx,
                    };
                    push_outbox_locked(&mut si, unit);
                }
                let nunit = OutboxUnit::Notice {
                    notice: notice.clone(),
                    approx_bytes: notice_bytes,
                };
                push_outbox_locked(&mut si, nunit);
            }
        }
        sess.notify.notify_one();
    }
}

#[inline]
fn handle_progress_locked(si: &mut SessionInner, consumed_seq: u64) {
    if consumed_seq == 0 || consumed_seq <= si.consumed_frame_seq {
        return;
    }
    si.consumed_frame_seq = consumed_seq.min(si.emitted_frame_seq);
    while let Some(&(fseq, sz)) = si.unacked_frames.front() {
        if fseq <= si.consumed_frame_seq {
            si.unacked_frames.pop_front();
            si.unacked_bytes = si.unacked_bytes.saturating_sub(sz);
        } else {
            break;
        }
    }
    si.stall_since_ns = 0;
}

fn handle_progress(sess: &SessionCtx, consumed_seq: u64) {
    if consumed_seq == 0 {
        return;
    }
    let mut si = sess.inner.lock().unwrap();
    handle_progress_locked(&mut si, consumed_seq);
}

fn handle_cancel_batch(state: &Arc<CoreState>, sess: &SessionCtx, batch: pb::CancelBatch) {
    let targets: Vec<(u64, i32)> = {
        let mut si = sess.inner.lock().unwrap();
        if batch.consumed_frame_seq > 0 {
            handle_progress_locked(&mut si, batch.consumed_frame_seq);
        }
        if batch.all {
            let reason = if batch.all_reason != pb::CancelReason::Unspecified as i32 {
                batch.all_reason
            } else {
                pb::CancelReason::ClientDisconnected as i32
            };
            si.inflight.values().map(|&eid| (eid, reason)).collect()
        } else {
            batch
                .cancels
                .iter()
                .filter_map(|item| {
                    si.inflight.get(&item.handle).map(|&eid| {
                        let reason = if item.reason != pb::CancelReason::Unspecified as i32 {
                            item.reason
                        } else {
                            pb::CancelReason::ClientDisconnected as i32
                        };
                        (eid, reason)
                    })
                })
                .collect()
        }
    };

    if targets.is_empty() {
        return;
    }
    let mut eids = Vec::with_capacity(targets.len());
    {
        let mut g = state.mu.lock().unwrap();
        for &(eid, reason) in &targets {
            if let Some(inf) = g.by_engine_id.get_mut(eid) {
                if (inf.flags & INF_DONE) == 0 {
                    inf.cold.cancel_reason = reason;
                }
            }
            eids.push(eid);
        }
    }
    state.engine.abort_batch(eids);
}

/// Four-pass lock-batched `SubmitBatch` handler:
/// - Pass 1 (1x `sess.inner` lock): apply `Progress`, raise O1 fence, check soft watermark & batch dupes
/// - Pass 2 (1x `state.mu` lock): O(1) `Arc::clone` of `static_info` & `caps` (zero deep copy!)
/// - Pass 3 (unlocked): validate every request & compute block hashes off-lock
/// - Pass 4 (1x `state.mu` + 1x `sess.inner` + 1x `Cmd::SubmitBatch`): batch register & release O1 fence
fn handle_submit_batch(
    state: &Arc<CoreState>,
    sess: &Arc<SessionCtx>,
    batch: pb::SubmitBatch,
) -> Result<(), Status> {
    let lim = &state.opts.session_limits;
    let n_reqs = batch.requests.len();
    if lim.max_submit_batch > 0 && n_reqs as u32 > lim.max_submit_batch {
        return Err(Status::invalid_argument("SubmitBatch exceeds max_submit_batch"));
    }
    if lim.max_submit_bytes > 0 && batch.encoded_len() as u64 > lim.max_submit_bytes {
        return Err(Status::invalid_argument("SubmitBatch exceeds max_submit_bytes"));
    }

    // Pass 1: single `sess.inner` lock — progress + O1 fence + session-lifetime handle check & reservation.
    let mut dup_handle_flags: Vec<bool> = Vec::with_capacity(n_reqs);
    let (batch_seq, soft_overloaded, closing, base_inflight) = {
        let mut si = sess.inner.lock().unwrap();
        if batch.consumed_frame_seq > 0 {
            handle_progress_locked(&mut si, batch.consumed_frame_seq);
        }
        if si.closing {
            (0, false, true, 0)
        } else {
            si.submit_in_progress = true;
            let bseq = si.next_batch_seq;
            si.next_batch_seq += 1;
            let unconsumed = (si.outbox_bytes + si.encoding_bytes + si.unacked_bytes) as u64;
            let soft = lim.session_soft_unconsumed_bytes > 0
                && unconsumed > lim.session_soft_unconsumed_bytes;
            for req in &batch.requests {
                let is_dup = match req.handle {
                    Some(h) => {
                        let already_inflight = si.inflight.contains_key(&h);
                        let newly_inserted = si.used_handles.insert(h);
                        already_inflight || !newly_inserted
                    }
                    None => false,
                };
                dup_handle_flags.push(is_dup);
            }
            (bseq, soft, false, si.inflight.len())
        }
    };
    if closing {
        return Ok(());
    }

    // Pass 2: single `state.mu` lock — O(1) Arc clones instead of cloning Capabilities/EngineStaticInfo.
    let (engine_dead, draining, dead_reason, info_opt, caps_snapshot) = {
        let g = state.mu.lock().unwrap();
        (
            g.health == pb::HealthState::Dead,
            g.draining,
            if g.health == pb::HealthState::Dead {
                g.fatal_reason.clone()
            } else {
                String::new()
            },
            g.static_info.clone(),
            g.caps.clone(),
        )
    };

    let mut ack = pb::SubmitAck {
        batch_seq,
        rejected: Vec::new(),
    };
    let mut to_submit: Vec<(u32, ValidatedRequest)> = Vec::with_capacity(n_reqs);

    let push_rej = |ack: &mut pb::SubmitAck,
                    index: u32,
                    handle: u64,
                    code: pb::ErrorCode,
                    retry_scope: pb::RetryScope,
                    field: Option<&str>,
                    msg: String,
                    engine_fatal: bool| {
        ack.rejected.push(pb::RejectedRequest {
            index,
            handle,
            error: Some(pb::ErrorInfo {
                code: code as i32,
                retry_scope: retry_scope as i32,
                field: field.map(ToString::to_string),
                message: msg,
                engine_fatal,
            }),
        });
    };

    // Pass 3: unlocked validation and off-engine-thread block hashing.
    for (idx_usize, req) in batch.requests.iter().enumerate() {
        let idx = idx_usize as u32;
        let Some(h) = req.handle else {
            push_rej(
                &mut ack,
                idx,
                0,
                pb::ErrorCode::InvalidArgument,
                pb::RetryScope::None,
                Some("handle"),
                "request.handle is required".into(),
                false,
            );
            continue;
        };
        if dup_handle_flags[idx_usize] {
            push_rej(
                &mut ack,
                idx,
                h,
                pb::ErrorCode::DuplicateHandle,
                pb::RetryScope::None,
                Some("handle"),
                format!("duplicate handle {h} in session"),
                false,
            );
            continue;
        }
        if engine_dead {
            push_rej(
                &mut ack,
                idx,
                h,
                pb::ErrorCode::EngineDead,
                pb::RetryScope::SameRequest,
                None,
                if dead_reason.is_empty() {
                    "engine dead".into()
                } else {
                    dead_reason.clone()
                },
                true,
            );
            continue;
        }
        if draining {
            push_rej(
                &mut ack,
                idx,
                h,
                pb::ErrorCode::Draining,
                pb::RetryScope::SameRequest,
                None,
                "server is draining".into(),
                false,
            );
            continue;
        }
        if soft_overloaded {
            push_rej(
                &mut ack,
                idx,
                h,
                pb::ErrorCode::Overloaded,
                pb::RetryScope::SameRequest,
                None,
                "session soft backpressure threshold exceeded".into(),
                false,
            );
            continue;
        }
        if lim.max_request_bytes > 0 && req.encoded_len() as u64 > lim.max_request_bytes {
            push_rej(
                &mut ack,
                idx,
                h,
                pb::ErrorCode::InvalidArgument,
                pb::RetryScope::None,
                None,
                "request exceeds max_request_bytes".into(),
                false,
            );
            continue;
        }
        let Some(ref info) = info_opt else {
            push_rej(
                &mut ack,
                idx,
                h,
                pb::ErrorCode::Overloaded,
                pb::RetryScope::SameRequest,
                None,
                "engine is still initializing".into(),
                false,
            );
            continue;
        };
        let vr = match validate_request(req, info, &caps_snapshot) {
            Ok(vr) => vr,
            Err(rerr) => {
                ack.rejected.push(pb::RejectedRequest {
                    index: idx,
                    handle: h,
                    error: Some(rerr.to_proto()),
                });
                continue;
            }
        };

        if lim.max_inflight_requests > 0
            && (base_inflight + to_submit.len()) as u32 >= lim.max_inflight_requests
        {
            push_rej(
                &mut ack,
                idx,
                h,
                pb::ErrorCode::Overloaded,
                pb::RetryScope::SameRequest,
                None,
                "max_inflight_requests reached".into(),
                false,
            );
            continue;
        }
        to_submit.push((idx, vr));
    }

    // Pass 4: batched registration under 1x `state.mu` + 1x `Cmd::SubmitBatch` + 1x `sess.inner`.
    let n_acc = to_submit.len();
    let mut accepted_pairs: Vec<(u64, u64)> = Vec::with_capacity(n_acc);
    if n_acc > 0 {
        let base_eid = state.engine.alloc_engine_id_block(n_acc as u64);
        let accept_ns = state.mono_ns();
        let mut engine_reqs: Vec<q36_sched::Request> = Vec::with_capacity(n_acc);
        let mut submitted_meta: Vec<(u32, u64, u64)> = Vec::with_capacity(n_acc);

        let batch_err: Option<(pb::ErrorCode, String, bool)> = {
            let mut g = state.mu.lock().unwrap();
            if g.health == pb::HealthState::Dead {
                for (idx, vr) in to_submit {
                    submitted_meta.push((idx, vr.handle, 0));
                }
                Some((pb::ErrorCode::EngineDead, g.fatal_reason.clone(), true))
            } else if g.draining {
                for (idx, vr) in to_submit {
                    submitted_meta.push((idx, vr.handle, 0));
                }
                Some((pb::ErrorCode::Draining, "server is draining".to_string(), false))
            } else {
                for (i, (idx, mut vr)) in to_submit.into_iter().enumerate() {
                    let handle = vr.handle;
                    let engine_id = base_eid + i as u64;
                    let mut engine_req = std::mem::replace(
                        &mut vr.engine_request,
                        q36_sched::Request {
                            id: 0,
                            prompt: Vec::new(),
                            max_tokens: 0,
                            sampling: Default::default(),
                            stop_token_ids: Vec::new(),
                            ignore_eos: true,
                            block_hashes: Vec::new(),
                        },
                    );
                    engine_req.id = engine_id;
                    engine_reqs.push(engine_req);
                    submitted_meta.push((idx, handle, engine_id));
                    g.by_engine_id.insert(
                        engine_id,
                        InflightRequest::from_validated(sess.session_id, engine_id, accept_ns, vr),
                    );
                }
                None
            }
        };

        if let Some((code, msg, fatal)) = batch_err {
            // Engine became dead/draining between Pass 2 and Pass 4.
            for (idx, vr) in submitted_meta
                .into_iter()
                .map(|(i, h, _)| (i, h))
            {
                push_rej(
                    &mut ack,
                    idx,
                    vr,
                    code,
                    pb::RetryScope::SameRequest,
                    None,
                    if msg.is_empty() { "engine unavailable".into() } else { msg.clone() },
                    fatal,
                );
            }
        } else if let Err(err_msg) = state.engine.submit_batch(engine_reqs) {
            {
                let mut g = state.mu.lock().unwrap();
                for &(_, _, eid) in &submitted_meta {
                    g.by_engine_id.remove(eid);
                }
            }
            for (idx, handle, _) in submitted_meta {
                push_rej(
                    &mut ack,
                    idx,
                    handle,
                    pb::ErrorCode::EngineDead,
                    pb::RetryScope::SameRequest,
                    None,
                    err_msg.clone(),
                    true,
                );
            }
        } else {
            state
                .accepted_aggregated
                .fetch_add(submitted_meta.len() as u64, Ordering::Relaxed);
            for (_, handle, eid) in submitted_meta {
                accepted_pairs.push((handle, eid));
            }
        }
    }

    // Release O1 fence + register accepted handles into `sess.inflight` + enqueue `SubmitAck`
    // in a SINGLE `sess.inner` lock acquisition.
    let mut orphan_eids: Vec<u64> = Vec::new();
    {
        let mut si = sess.inner.lock().unwrap();
        if !si.closing && !si.dead_notice_emitted {
            si.inflight.reserve(accepted_pairs.len());
            for (h, eid) in accepted_pairs {
                si.inflight.insert(h, eid);
            }
            let approx = ack.encoded_len() + 16;
            si.outbox_bytes += approx;
            si.outbox.push_back(OutboxUnit::Ack {
                ack,
                approx_bytes: approx,
            });
            while let Some(u) = si.staged_during_submit.pop_front() {
                if matches!(u, OutboxUnit::Rows { .. }) {
                    si.outbox_rows_units += 1;
                }
                si.outbox.push_back(u);
            }
        } else {
            orphan_eids = accepted_pairs.into_iter().map(|(_, eid)| eid).collect();
            si.staged_during_submit.clear();
        }
        si.submit_in_progress = false;
    }

    if !orphan_eids.is_empty() {
        {
            let mut g = state.mu.lock().unwrap();
            for &eid in &orphan_eids {
                g.by_engine_id.remove(eid);
            }
        }
        state.engine.abort_batch(orphan_eids);
    }

    sess.notify.notify_one();
    Ok(())
}

/// Three-stage writer frame preparation (mirrors GLM-5.3-Flash P0–P3 lock-off encoding):
/// - Stage 1 (under `sess.inner`): O(1) unit pop / non-backlog bulk move, reserve `encoding_bytes`,
///   and assign `frame_seq`.
/// - Stage 2 (UNLOCKED): columnar `encode_frame` + `encoded_len` computation.
/// - Stage 3 (under `sess.inner`): release `encoding_bytes`, record exact `unacked_bytes`, and
///   return empty `Vec<FrameRow>` capacity to `recycled_rows`.
fn pop_next_server_message(
    state: &Arc<CoreState>,
    sess: &Arc<SessionCtx>,
    merge_map: &mut FastHashMap<u64, usize>,
) -> Option<Result<(pb::ServerMessage, bool), Status>> {
    let t_pop0 = Instant::now();
    let lim = &state.opts.session_limits;
    let now_ns = state.mono_ns();
    let mut tripped_sc = false;

    enum Stage1Plan {
        Immediate(Result<(pb::ServerMessage, bool), Status>),
        EncodeFrame {
            fseq: u64,
            iter_first: u64,
            iter_last: u64,
            rows: Vec<FrameRow>,
            acks: Vec<pb::SubmitAck>,
            stats: Vec<pb::IterationStats>,
            reserved_bytes: usize,
        },
    }

    let plan: Option<Stage1Plan> = {
        let mut si = sess.inner.lock().unwrap();
        if check_slow_consumer_locked(&mut si, lim, now_ns) {
            tripped_sc = true;
        }
        if si.outbox.is_empty() {
            if let Some(st) = si.abort_status.take() {
                Some(Stage1Plan::Immediate(Err(st)))
            } else {
                None
            }
        } else if matches!(si.outbox.front(), Some(OutboxUnit::Notice { .. })) {
            // Front barrier SessionNotice is emitted standalone.
            let Some(OutboxUnit::Notice { notice, .. }) = pop_outbox_locked(&mut si) else {
                unreachable!()
            };
            let is_dead = notice.kind == pb::SessionNoticeKind::EngineDead as i32;
            let msg = pb::ServerMessage {
                payload: Some(pb::server_message::Payload::Notice(notice)),
            };
            Some(Stage1Plan::Immediate(Ok((msg, is_dead))))
        } else {
            // O(1) fast check via `outbox_rows_units`; only scan prefix if rows exist and a Notice might precede them.
            let has_rows_before_barrier = if si.outbox_rows_units == 0 {
                false
            } else if matches!(si.outbox.front(), Some(OutboxUnit::Rows { .. })) {
                true
            } else {
                si.outbox
                    .iter()
                    .take_while(|u| !matches!(u, OutboxUnit::Notice { .. }))
                    .any(|u| matches!(u, OutboxUnit::Rows { .. }))
            };

            if !has_rows_before_barrier {
                let u = pop_outbox_locked(&mut si).unwrap();
                let payload = match u {
                    OutboxUnit::Ack { ack, .. } => pb::server_message::Payload::SubmitAck(ack),
                    OutboxUnit::IterStats { stats, .. } => {
                        pb::server_message::Payload::IterationStats(stats)
                    }
                    _ => unreachable!(),
                };
                Some(Stage1Plan::Immediate(Ok((
                    pb::ServerMessage {
                        payload: Some(payload),
                    },
                    false,
                ))))
            } else {
                let max_rows = lim.max_rows_per_frame as usize;
                let max_bytes = lim.max_frame_bytes as usize;
                let unconsumed = (si.outbox_bytes + si.encoding_bytes + si.unacked_bytes) as u64;
                let unconsumed_frames = si.emitted_frame_seq.saturating_sub(si.consumed_frame_seq);
                let backlog_merge = (lim.merge_unconsumed_frames > 0
                    && unconsumed_frames >= lim.merge_unconsumed_frames as u64)
                    || (lim.merge_unconsumed_bytes > 0 && unconsumed >= lim.merge_unconsumed_bytes);

                // Non-backlog O(1) bulk-move fast path: front is a single Rows unit that fits limits.
                let fast_single_rows = !backlog_merge
                    && matches!(
                        si.outbox.front(),
                        Some(OutboxUnit::Rows { rows, approx_bytes, .. })
                            if (max_rows == 0 || rows.len() <= max_rows)
                                && (max_bytes == 0 || *approx_bytes <= max_bytes)
                    );

                if fast_single_rows {
                    let Some(OutboxUnit::Rows {
                        rows,
                        iter_no,
                        approx_bytes,
                    }) = pop_outbox_locked(&mut si)
                    else {
                        unreachable!()
                    };
                    let mut stats = Vec::new();
                    let mut est_bytes = approx_bytes;
                    let mut units_merged = 1u64;
                    // Piggyback immediately following IterStats if present and within byte budget.
                    while matches!(si.outbox.front(), Some(OutboxUnit::IterStats { .. })) {
                        let next_b = si.outbox.front().unwrap().approx_bytes();
                        if max_bytes > 0 && est_bytes + next_b > max_bytes {
                            break;
                        }
                        if let Some(OutboxUnit::IterStats { stats: s, .. }) =
                            pop_outbox_locked(&mut si)
                        {
                            stats.push(s);
                            est_bytes += next_b;
                            units_merged += 1;
                        }
                    }
                    if units_merged > 1 {
                        state
                            .coalesced_frames
                            .fetch_add(units_merged - 1, Ordering::Relaxed);
                    }
                    si.emitted_frame_seq += 1;
                    let fseq = si.emitted_frame_seq;
                    si.encoding_bytes += est_bytes;
                    Some(Stage1Plan::EncodeFrame {
                        fseq,
                        iter_first: iter_no,
                        iter_last: iter_no,
                        rows,
                        acks: Vec::new(),
                        stats,
                        reserved_bytes: est_bytes,
                    })
                } else {
                    // General path: leading Ack piggyback, oversized frame splitting, or backlog merge.
                    let mut rows: Vec<FrameRow> = Vec::new();
                    merge_map.clear();
                    let mut acks: Vec<pb::SubmitAck> = Vec::new();
                    let mut stats: Vec<pb::IterationStats> = Vec::new();
                    let mut iter_first = u64::MAX;
                    let mut iter_last = 0u64;
                    let mut est_bytes = 64usize;
                    let mut units_merged = 0u64;
                    let mut row_units_taken = 0u64;

                    while let Some(front) = si.outbox.front_mut() {
                        match front {
                            OutboxUnit::Notice { .. } => break,
                            OutboxUnit::Ack { .. } if !rows.is_empty() => break,
                            OutboxUnit::Rows {
                                rows: unit_rows,
                                iter_no,
                                approx_bytes,
                            } => {
                                if row_units_taken > 0 && !backlog_merge {
                                    break;
                                }
                                let unit_iter = *iter_no;
                                let fits_whole = rows.is_empty()
                                    && !backlog_merge
                                    && (max_rows == 0 || unit_rows.len() <= max_rows)
                                    && (max_bytes == 0 || est_bytes + *approx_bytes <= max_bytes);

                                if fits_whole {
                                    let Some(OutboxUnit::Rows {
                                        rows: drained,
                                        approx_bytes: ub,
                                        ..
                                    }) = pop_outbox_locked(&mut si)
                                    else {
                                        unreachable!()
                                    };
                                    est_bytes += ub;
                                    if unit_iter > 0 {
                                        iter_first = iter_first.min(unit_iter);
                                        iter_last = iter_last.max(unit_iter);
                                    }
                                    units_merged += 1;
                                    row_units_taken += 1;
                                    rows = drained;
                                    continue;
                                }

                                let mut taken = 0usize;
                                let mut consumed_row_bytes = 0usize;
                                for r in unit_rows.iter() {
                                    let rb = r.estimated_bytes();
                                    let merges_existing =
                                        backlog_merge && merge_map.contains_key(&r.handle);
                                    let next_rows = if merges_existing {
                                        rows.len()
                                    } else {
                                        rows.len() + 1
                                    };
                                    if !rows.is_empty()
                                        && ((max_rows > 0 && next_rows > max_rows)
                                            || (max_bytes > 0 && est_bytes + rb > max_bytes))
                                    {
                                        break;
                                    }
                                    est_bytes += rb;
                                    consumed_row_bytes += rb;
                                    taken += 1;
                                }
                                if taken == 0 {
                                    break;
                                }

                                if unit_iter > 0 {
                                    iter_first = iter_first.min(unit_iter);
                                    iter_last = iter_last.max(unit_iter);
                                }
                                units_merged += 1;
                                row_units_taken += 1;

                                if taken == unit_rows.len() {
                                    let Some(OutboxUnit::Rows { rows: drained, .. }) =
                                        pop_outbox_locked(&mut si)
                                    else {
                                        unreachable!()
                                    };
                                    if backlog_merge {
                                        if rows.is_empty() {
                                            merge_map.reserve(drained.len());
                                            for (idx, r) in drained.iter().enumerate() {
                                                merge_map.insert(r.handle, idx);
                                            }
                                            rows = drained;
                                        } else {
                                            for r in drained {
                                                if let Some(&pos) = merge_map.get(&r.handle) {
                                                    merge_row_into(&mut rows[pos], r);
                                                } else {
                                                    merge_map.insert(r.handle, rows.len());
                                                    rows.push(r);
                                                }
                                            }
                                        }
                                    } else if rows.is_empty() {
                                        rows = drained;
                                    } else {
                                        rows.extend(drained);
                                    }
                                } else {
                                    let split_rows: Vec<FrameRow> =
                                        unit_rows.drain(..taken).collect();
                                    let new_approx =
                                        approx_bytes.saturating_sub(consumed_row_bytes).max(64);
                                    let delta = approx_bytes.saturating_sub(new_approx);
                                    *approx_bytes = new_approx;
                                    si.outbox_bytes = si.outbox_bytes.saturating_sub(delta);
                                    for r in split_rows {
                                        if backlog_merge {
                                            if let Some(&pos) = merge_map.get(&r.handle) {
                                                merge_row_into(&mut rows[pos], r);
                                                continue;
                                            }
                                            merge_map.insert(r.handle, rows.len());
                                        }
                                        rows.push(r);
                                    }
                                    break;
                                }
                            }
                            OutboxUnit::Ack { approx_bytes, .. }
                            | OutboxUnit::IterStats { approx_bytes, .. } => {
                                if units_merged > 0
                                    && max_bytes > 0
                                    && est_bytes + *approx_bytes > max_bytes
                                {
                                    break;
                                }
                                let ub = *approx_bytes;
                                let u = pop_outbox_locked(&mut si).unwrap();
                                est_bytes += ub;
                                units_merged += 1;
                                match u {
                                    OutboxUnit::Ack { ack, .. } => acks.push(ack),
                                    OutboxUnit::IterStats { stats: s, .. } => stats.push(s),
                                    _ => unreachable!(),
                                }
                            }
                        }
                    }

                    if units_merged > 1 {
                        state
                            .coalesced_frames
                            .fetch_add(units_merged - 1, Ordering::Relaxed);
                    }
                    if iter_first == u64::MAX {
                        iter_first = iter_last;
                    }
                    si.emitted_frame_seq += 1;
                    let fseq = si.emitted_frame_seq;
                    si.encoding_bytes += est_bytes;
                    Some(Stage1Plan::EncodeFrame {
                        fseq,
                        iter_first,
                        iter_last,
                        rows,
                        acks,
                        stats,
                        reserved_bytes: est_bytes,
                    })
                }
            }
        }
    };

    if tripped_sc {
        abort_slow_consumer_inflight(state, sess);
    }

    match plan? {
        Stage1Plan::Immediate(res) => Some(res),
        Stage1Plan::EncodeFrame {
            fseq,
            iter_first,
            iter_last,
            mut rows,
            acks,
            stats,
            reserved_bytes,
        } => {
            // Stage 2 (UNLOCKED): columnar frame encoding + exact wire size calculation,
            // draining `rows` in place so its heap allocation can be recycled verbatim.
            let t_enc0 = Instant::now();
            let frame = encode_frame_reuse(fseq, iter_first, iter_last, now_ns, &mut rows, acks, stats);
            let msg = pb::ServerMessage {
                payload: Some(pb::server_message::Payload::Frame(frame)),
            };
            let enc_sz = msg.encoded_len();
            let enc_ns = t_enc0.elapsed().as_nanos() as u64;

            // Stage 3 (under `sess.inner`): reconcile reserved `encoding_bytes` -> `unacked_bytes`
            // and return the empty `rows` buffer for zero-alloc reuse by the router.
            {
                let mut si = sess.inner.lock().unwrap();
                si.encoding_bytes = si.encoding_bytes.saturating_sub(reserved_bytes);
                if !si.closing {
                    if fseq > si.consumed_frame_seq {
                        si.unacked_frames.push_back((fseq, enc_sz));
                        si.unacked_bytes += enc_sz;
                    }
                    if rows.capacity() > si.recycled_rows.capacity() && rows.capacity() <= 4096 {
                        si.recycled_rows = rows;
                    }
                }
            }
            state.stage_metrics.s4_frames.fetch_add(1, Ordering::Relaxed);
            state
                .stage_metrics
                .s4_encode_only_ns
                .fetch_add(enc_ns, Ordering::Relaxed);
            state
                .stage_metrics
                .s4_pop_and_encode_ns
                .fetch_add(t_pop0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            Some(Ok((msg, false)))
        }
    }
}

fn cleanup_session(state: &Arc<CoreState>, sess: &Arc<SessionCtx>) {
    let to_abort: Vec<u64> = {
        let mut si = sess.inner.lock().unwrap();
        si.closing = true;
        si.inflight.drain().map(|(_, eid)| eid).collect()
    };
    {
        let mut g = state.mu.lock().unwrap();
        g.sessions.remove(&sess.session_id);
        // Promote earliest surviving session that asked for iteration stats.
        if g.stats_subscriber_session_id == sess.session_id {
            g.stats_subscriber_session_id = 0;
            let mut best: Option<(u64, Arc<SessionCtx>)> = None;
            for (&other_sid, other_sess) in &g.sessions {
                if other_sess.requested_iteration_stats
                    && !other_sess.inner.lock().unwrap().closing
                {
                    if best.as_ref().is_none_or(|(bid, _)| other_sid < *bid) {
                        best = Some((other_sid, other_sess.clone()));
                    }
                }
            }
            if let Some((best_sid, promoted)) = best {
                g.stats_subscriber_session_id = best_sid;
                promoted.want_iteration_stats.store(true, Ordering::Release);
            }
        }
        for &eid in &to_abort {
            g.by_engine_id.remove(eid);
        }
    }
    state.engine.abort_batch(to_abort);
}

/// Drop guard ensuring session cleanup and in-flight cancellation even if the gRPC client drops abruptly.
struct SessionDropGuard {
    state: Arc<CoreState>,
    sess: Arc<SessionCtx>,
}

impl Drop for SessionDropGuard {
    fn drop(&mut self) {
        cleanup_session(&self.state, &self.sess);
        self.sess.notify.notify_one();
    }
}

#[derive(Clone)]
pub struct SessionServiceImpl {
    pub state: Arc<CoreState>,
}

#[tonic::async_trait]
impl pb::session_service_server::SessionService for SessionServiceImpl {
    type StreamStream =
        Pin<Box<dyn Stream<Item = Result<pb::ServerMessage, Status>> + Send + 'static>>;

    async fn stream(
        &self,
        request: Request<Streaming<pb::ClientMessage>>,
    ) -> Result<Response<Self::StreamStream>, Status> {
        let mut inbound = request.into_inner();
        let state = self.state.clone();
        let (tx, rx) = mpsc::channel::<Result<pb::ServerMessage, Status>>(256);

        tokio::spawn(async move {
            // 1. Handshake: first message MUST be SessionOpen with major == 1.
            let first = match inbound.message().await {
                Ok(Some(msg)) => msg,
                Ok(None) => return,
                Err(_) => return,
            };
            let open = match first.payload {
                Some(pb::client_message::Payload::Open(o)) => o,
                _ => {
                    let _ = tx
                        .send(Err(Status::invalid_argument(
                            "first ClientMessage must be SessionOpen",
                        )))
                        .await;
                    return;
                }
            };
            let client_ver = open.version.unwrap_or_default();
            if client_ver.major != PROTOCOL_MAJOR {
                let _ = tx
                    .send(Err(Status::failed_precondition(format!(
                        "unsupported protocol major version {} (expected {PROTOCOL_MAJOR})",
                        client_ver.major
                    ))))
                    .await;
                return;
            }
            let eff_minor = client_ver.minor.min(PROTOCOL_MINOR);
            let req_stats = open.want.as_ref().is_some_and(|w| w.want_iteration_stats);

            let open_res: Result<(Arc<SessionCtx>, Arc<pb::Capabilities>), Status> = {
                let mut g = state.mu.lock().unwrap();
                if g.stopping {
                    Err(Status::unavailable("server shutting down"))
                } else if g.health == pb::HealthState::Dead {
                    Err(Status::unavailable(format!(
                        "engine dead: {}",
                        g.fatal_reason
                    )))
                } else {
                    let sid = g.next_session_id;
                    g.next_session_id += 1;
                    let grant_stats = if req_stats && g.stats_subscriber_session_id == 0 {
                        g.stats_subscriber_session_id = sid;
                        true
                    } else {
                        false
                    };
                    let sess = Arc::new(SessionCtx::new(
                        sid,
                        open.frontend_label.clone(),
                        eff_minor,
                        req_stats,
                        grant_stats,
                    ));
                    g.sessions.insert(sid, sess.clone());
                    Ok((sess, g.caps.clone()))
                }
            };
            let (sess, caps_snapshot) = match open_res {
                Ok(v) => v,
                Err(st) => {
                    let _ = tx.send(Err(st)).await;
                    return;
                }
            };

            let _drop_guard = SessionDropGuard {
                state: state.clone(),
                sess: sess.clone(),
            };

            let accepted = pb::ServerMessage {
                payload: Some(pb::server_message::Payload::Accepted(pb::SessionAccepted {
                    version: Some(pb::ProtocolVersion {
                        major: PROTOCOL_MAJOR,
                        minor: eff_minor,
                    }),
                    session_id: sess.session_id,
                    capabilities: Some((*caps_snapshot).clone()),
                    limits: Some(state.opts.session_limits.clone()),
                    host_clock_ns: state.mono_ns(),
                })),
            };
            if tx.send(Ok(accepted)).await.is_err() {
                return;
            }

            // 2. Spawn dedicated single-writer task for this session; reader runs here.
            let writer_state = state.clone();
            let writer_sess = sess.clone();
            let writer_tx = tx;
            let (writer_done_tx, mut writer_done_rx) = oneshot::channel::<()>();
            let writer_task = tokio::spawn(async move {
                let _done_signal = writer_done_tx;
                let mut merge_map: FastHashMap<u64, usize> = FastHashMap::new();
                loop {
                    let notified = writer_sess.notify.notified();
                    while let Some(item) =
                        pop_next_server_message(&writer_state, &writer_sess, &mut merge_map)
                    {
                        match item {
                            Ok((msg, is_dead)) => {
                                if writer_tx.send(Ok(msg)).await.is_err() {
                                    return;
                                }
                                if is_dead {
                                    return;
                                }
                            }
                            Err(st) => {
                                let _ = writer_tx.send(Err(st)).await;
                                return;
                            }
                        }
                    }
                    let done = {
                        let si = writer_sess.inner.lock().unwrap();
                        si.closing && si.outbox.is_empty() && si.abort_status.is_none()
                    };
                    if done {
                        return;
                    }
                    notified.await;
                }
            });

            // 3. Reader loop (also exits promptly when the writer terminates on ENGINE_DEAD / slow consumer).
            loop {
                let msg = tokio::select! {
                    _ = &mut writer_done_rx => break,
                    res = inbound.message() => match res {
                        Ok(Some(m)) => m,
                        Ok(None) | Err(_) => break,
                    }
                };
                if sess.inner.lock().unwrap().closing {
                    break;
                }
                match msg.payload {
                    Some(pb::client_message::Payload::Open(_)) => {
                        let mut si = sess.inner.lock().unwrap();
                        si.closing = true;
                        si.outbox.clear();
                        si.outbox_rows_units = 0;
                        si.outbox_bytes = 0;
                        si.abort_status = Some(Status::invalid_argument("duplicate SessionOpen"));
                        drop(si);
                        sess.notify.notify_one();
                        break;
                    }
                    Some(pb::client_message::Payload::SubmitBatch(batch)) => {
                        if let Err(st) = handle_submit_batch(&state, &sess, batch) {
                            let mut si = sess.inner.lock().unwrap();
                            si.closing = true;
                            si.outbox.clear();
                            si.outbox_rows_units = 0;
                            si.outbox_bytes = 0;
                            si.abort_status = Some(st);
                            drop(si);
                            sess.notify.notify_one();
                            break;
                        }
                    }
                    Some(pb::client_message::Payload::CancelBatch(batch)) => {
                        handle_cancel_batch(&state, &sess, batch);
                    }
                    Some(pb::client_message::Payload::Progress(p)) => {
                        handle_progress(&sess, p.consumed_frame_seq);
                    }
                    None => {}
                }
            }

            {
                let mut si = sess.inner.lock().unwrap();
                si.closing = true;
            }
            sess.notify.notify_one();
            let _ = writer_task.await;
        });

        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        Ok(Response::new(Box::pin(stream)))
    }
}
