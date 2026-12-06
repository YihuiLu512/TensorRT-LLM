// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine execution trait, step-batch engine loop (bypassing per-request channels), and live stats snapshots.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc as std_mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use q36_sched::{CacheConfig, Event, Request, SchedMetrics, SchedPolicy, Scheduler, StepPlan, StepResult, WorkKind};

/// Host time split and GPU idle gap of the last executed step (mirrors `q36_model::executor::StepTiming`).
#[derive(Clone, Copy, Debug, Default)]
pub struct LoopStepTiming {
    pub prepare_s: f64,
    pub launch_s: f64,
    pub sync_s: f64,
    pub gpu_idle_s: f64,
    pub prev_tail_s: f64,
}

/// Unified executor trait bridging pure-CPU `MockExec` (Mode 1) and GPU `q36_model::executor::ModelExecutor` (Mode 2).
///
/// The executor is constructed and exclusively used on the dedicated `q36-engine` OS thread, so it
/// does not need to be `Send`.
pub trait EngineExec {
    fn cache_config(&self) -> CacheConfig;
    fn execute(&mut self, plan: &StepPlan) -> anyhow::Result<StepResult>;
    fn step_timing(&self) -> LoopStepTiming {
        LoopStepTiming::default()
    }
    fn audit(&mut self) -> anyhow::Result<Vec<String>> {
        Ok(Vec::new())
    }
    fn prefill_launch(&mut self, _plan: &StepPlan) -> anyhow::Result<()> {
        anyhow::bail!("this executor has no overlap lane")
    }
    fn prefill_poll(&mut self, _plan: &StepPlan, _wait: bool) -> anyhow::Result<Option<StepResult>> {
        anyhow::bail!("this executor has no overlap lane")
    }
    fn prefill_gpu_ms(&self) -> f64 {
        0.0
    }
    fn gpu_mem_usage_bytes(&self) -> u64 {
        0
    }
}

#[cfg(feature = "gpu")]
pub struct ModelExecutorAdapter {
    inner: q36_model::executor::ModelExecutor,
}

#[cfg(feature = "gpu")]
impl ModelExecutorAdapter {
    pub fn new(cfg: &q36_model::executor::EngineConfig) -> anyhow::Result<Self> {
        Ok(Self {
            inner: q36_model::executor::ModelExecutor::new(cfg)?,
        })
    }
}

#[cfg(feature = "gpu")]
impl EngineExec for ModelExecutorAdapter {
    fn cache_config(&self) -> CacheConfig {
        use q36_model::executor::Executor as _;
        self.inner.cache_config()
    }

    fn execute(&mut self, plan: &StepPlan) -> anyhow::Result<StepResult> {
        use q36_model::executor::Executor as _;
        self.inner.execute(plan)
    }

    fn step_timing(&self) -> LoopStepTiming {
        use q36_model::executor::Executor as _;
        let t = self.inner.step_timing();
        LoopStepTiming {
            prepare_s: t.prepare,
            launch_s: t.launch,
            sync_s: t.sync,
            gpu_idle_s: t.gpu_idle,
            prev_tail_s: t.prev_tail,
        }
    }

    fn audit(&mut self) -> anyhow::Result<Vec<String>> {
        use q36_model::executor::Executor as _;
        self.inner.audit()
    }

    fn prefill_launch(&mut self, plan: &StepPlan) -> anyhow::Result<()> {
        use q36_model::executor::Executor as _;
        self.inner.prefill_launch(plan)
    }

    fn prefill_poll(&mut self, plan: &StepPlan, wait: bool) -> anyhow::Result<Option<StepResult>> {
        use q36_model::executor::Executor as _;
        self.inner.prefill_poll(plan, wait)
    }

    fn prefill_gpu_ms(&self) -> f64 {
        use q36_model::executor::Executor as _;
        self.inner.prefill_gpu_ms()
    }

    fn gpu_mem_usage_bytes(&self) -> u64 {
        q36_cuda::mem_info()
            .map(|(free, total)| total.saturating_sub(free) as u64)
            .unwrap_or(0)
    }
}

/// Flattened step event buffer eliminating `O(B)` cross-thread `Vec<u32>` heap frees.
/// All committed tokens for a step are packed into one contiguous `tokens: Vec<u32>` slab on the
/// `q36-engine` thread (whose malloc thread-cache immediately reclaims the per-event `Vec<u32>`
/// buffers on the SAME thread where `q36-sched` allocated them — zero cross-thread glibc arena
/// lock contention on the tokio router thread!).
#[derive(Clone, Debug, Default)]
pub struct FlatStepEvents {
    pub ids: Vec<u64>,
    pub tok_offsets: Vec<u32>,
    pub tokens: Vec<u32>,
    /// 0 = running (`Event::Tokens`), 1 = Stop, 2 = Length, 3 = Abort.
    pub finish_tag: Vec<u8>,
    /// Sparse `(row_idx, cached_tokens)` entries only for `Event::Finished` rows with `cached_tokens > 0`.
    pub finished_cached: Vec<(u32, u32)>,
}

impl FlatStepEvents {
    pub fn from_events(events: Vec<Event>) -> (Self, u64) {
        let n = events.len();
        let mut ids = Vec::with_capacity(n);
        let mut tok_offsets = Vec::with_capacity(n + 1);
        let mut tokens = Vec::with_capacity(n);
        let mut finish_tag = Vec::with_capacity(n);
        let mut finished_cached = Vec::new();
        tok_offsets.push(0u32);
        let mut total_toks = 0u64;
        for (idx, ev) in events.into_iter().enumerate() {
            match ev {
                Event::Tokens { id, tokens: ts } => {
                    ids.push(id);
                    total_toks += ts.len() as u64;
                    tokens.extend_from_slice(&ts);
                    tok_offsets.push(tokens.len() as u32);
                    finish_tag.push(0);
                }
                Event::Finished {
                    id,
                    tokens: ts,
                    reason,
                    cached_tokens,
                    ..
                } => {
                    ids.push(id);
                    total_toks += ts.len() as u64;
                    tokens.extend_from_slice(&ts);
                    tok_offsets.push(tokens.len() as u32);
                    let tag = match reason {
                        q36_sched::FinishReason::Stop => 1,
                        q36_sched::FinishReason::Length => 2,
                        q36_sched::FinishReason::Abort => 3,
                    };
                    finish_tag.push(tag);
                    if cached_tokens > 0 {
                        finished_cached.push((idx as u32, cached_tokens));
                    }
                }
            }
        }
        (
            Self {
                ids,
                tok_offsets,
                tokens,
                finish_tag,
                finished_cached,
            },
            total_toks,
        )
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// Summary of one executed engine step (pushed directly to the gRPC step router).
#[derive(Clone, Debug)]
pub struct StepBatch {
    pub iter: u64,
    pub events: FlatStepEvents,
    pub sched_metrics: SchedMetrics,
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
}

/// Events emitted by the engine thread to the `trtllm.engine.v1` router.
#[derive(Clone, Debug)]
pub enum EngineOutput {
    Ready {
        cache_cfg: CacheConfig,
        policy: SchedPolicy,
        load_ms: f64,
    },
    Step(StepBatch),
    Fatal(String),
}

/// Latest control-plane load / metrics snapshot (lock-protected, cheap to read from `GetLoad`).
#[derive(Clone, Debug, Default)]
pub struct EngineStatsSnapshot {
    pub steps: u64,
    pub step_tokens: u64,
    pub generation_tokens: u64,
    pub last_ctx_requests: u32,
    pub last_gen_requests: u32,
    pub last_ctx_tokens: u32,
    pub last_gen_tokens: u32,
    pub gpu_mem_usage_bytes: u64,
    pub sched: SchedMetrics,
    pub sampled_at_unix_ns: u64,
}

enum Cmd {
    Submit(Request),
    SubmitBatch(Vec<Request>),
    Abort(u64),
    AbortBatch(Vec<u64>),
    Shutdown,
}

#[derive(Clone)]
pub struct EngineHandle {
    tx: std_mpsc::Sender<Cmd>,
    next_id: Arc<AtomicU64>,
    alive: Arc<AtomicBool>,
    fatal: Arc<Mutex<Option<String>>>,
    stats: Arc<Mutex<EngineStatsSnapshot>>,
    cache_cfg: Arc<Mutex<Option<CacheConfig>>>,
    policy: Arc<Mutex<Option<SchedPolicy>>>,
}

impl EngineHandle {
    pub fn alloc_engine_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    pub fn alloc_engine_id_block(&self, count: u64) -> u64 {
        self.next_id.fetch_add(count, Ordering::Relaxed)
    }

    pub fn submit_with_id(&self, mut req: Request, id: u64) -> Result<(), String> {
        req.id = id;
        self.tx
            .send(Cmd::Submit(req))
            .map_err(|_| "engine loop channel closed".to_string())
    }

    pub fn submit_batch(&self, reqs: Vec<Request>) -> Result<(), String> {
        if reqs.is_empty() {
            return Ok(());
        }
        self.tx
            .send(Cmd::SubmitBatch(reqs))
            .map_err(|_| "engine loop channel closed".to_string())
    }

    pub fn abort(&self, id: u64) {
        let _ = self.tx.send(Cmd::Abort(id));
    }

    pub fn abort_batch(&self, ids: Vec<u64>) {
        if !ids.is_empty() {
            let _ = self.tx.send(Cmd::AbortBatch(ids));
        }
    }

    pub fn shutdown(&self) {
        let _ = self.tx.send(Cmd::Shutdown);
    }

    pub fn alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }

    pub fn fatal_error(&self) -> Option<String> {
        self.fatal.lock().unwrap().clone()
    }

    pub fn stats_snapshot(&self) -> EngineStatsSnapshot {
        self.stats.lock().unwrap().clone()
    }

    pub fn cache_config(&self) -> Option<CacheConfig> {
        self.cache_cfg.lock().unwrap().clone()
    }

    pub fn policy(&self) -> Option<SchedPolicy> {
        self.policy.lock().unwrap().clone()
    }
}

fn unix_ns_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

#[cfg(feature = "gpu")]
struct NvtxGuard(q36_model::executor::Nvtx);
#[cfg(feature = "gpu")]
impl NvtxGuard {
    fn push(name: &std::ffi::CStr) -> Self {
        Self(q36_model::executor::Nvtx::push(name))
    }
}

#[cfg(not(feature = "gpu"))]
struct NvtxGuard;
#[cfg(not(feature = "gpu"))]
impl NvtxGuard {
    fn push(_name: &std::ffi::CStr) -> Self {
        Self
    }
}

const IDLE_AUDIT_INTERVAL: Duration = Duration::from_secs(10);
const GPU_MEM_POLL_INTERVAL: Duration = Duration::from_secs(1);

struct StepTrace {
    out: std::fs::File,
    buf: String,
    epoch: f64,
    t0: Instant,
    lines: u64,
}

impl StepTrace {
    fn create(p: &std::path::Path) -> std::io::Result<Self> {
        use std::io::Write;
        let mut out = std::fs::File::create(p)?;
        out.write_all(
            b"t,exec_ms,decode,prefill_chunks,prefill_tokens,running,waiting,sched_ms,update_ms,post_ms,prep_ms,\
              launch_ms,sync_ms,gpu_idle_ms,prev_tail_ms,lane,overlap,lane_gpu_ms\n",
        )?;
        let epoch = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64());
        Ok(Self {
            out,
            buf: String::with_capacity(1 << 16),
            epoch,
            t0: Instant::now(),
            lines: 0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        start: Instant,
        sched_s: f64,
        exec_s: f64,
        upd_s: f64,
        post_s: f64,
        running: usize,
        waiting: usize,
        et: &LoopStepTiming,
        plan: &StepPlan,
        lane: u8,
        overlap: bool,
        lane_gpu_ms: f64,
    ) {
        use std::fmt::Write as _;
        use std::io::Write as _;
        let (mut dec, mut chunks, mut ptok) = (0usize, 0usize, 0usize);
        for w in &plan.seqs {
            match w.kind {
                WorkKind::Decode => dec += 1,
                WorkKind::Prefill { .. } => {
                    chunks += 1;
                    ptok += w.tokens.len();
                }
            }
        }
        let _ = writeln!(
            self.buf,
            "{:.6},{:.3},{dec},{chunks},{ptok},{running},{waiting},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{lane},{},{lane_gpu_ms:.3}",
            self.epoch + start.duration_since(self.t0).as_secs_f64(),
            exec_s * 1e3,
            sched_s * 1e3,
            upd_s * 1e3,
            post_s * 1e3,
            et.prepare_s * 1e3,
            et.launch_s * 1e3,
            et.sync_s * 1e3,
            et.gpu_idle_s * 1e3,
            et.prev_tail_s * 1e3,
            u8::from(overlap),
        );
        self.lines += 1;
        if self.lines % 64 == 0 {
            let _ = self.out.write_all(self.buf.as_bytes());
            self.buf.clear();
        }
    }
}

/// Spawn the `q36` engine loop thread directly feeding `EngineOutput` batches into `out_tx`.
pub fn spawn<F>(
    make: F,
    out_tx: tokio::sync::mpsc::UnboundedSender<EngineOutput>,
    step_trace: Option<PathBuf>,
) -> (EngineHandle, std::thread::JoinHandle<()>)
where
    F: FnOnce() -> anyhow::Result<(Box<dyn EngineExec>, Scheduler)> + Send + 'static,
{
    let (tx, rx) = std_mpsc::channel::<Cmd>();
    let alive = Arc::new(AtomicBool::new(false));
    let fatal = Arc::new(Mutex::new(None));
    let stats = Arc::new(Mutex::new(EngineStatsSnapshot::default()));
    let cache_cfg = Arc::new(Mutex::new(None));
    let policy = Arc::new(Mutex::new(None));

    let handle = EngineHandle {
        tx,
        next_id: Arc::new(AtomicU64::new(1)),
        alive: alive.clone(),
        fatal: fatal.clone(),
        stats: stats.clone(),
        cache_cfg: cache_cfg.clone(),
        policy: policy.clone(),
    };

    let jh = std::thread::Builder::new()
        .name("q36-engine".into())
        .spawn(move || {
            let t_load = Instant::now();
            let (exec, sched) = match make() {
                Ok(x) => x,
                Err(e) => {
                    let msg = format!("engine init failed: {e:#}");
                    tracing::error!("{msg}");
                    *fatal.lock().unwrap() = Some(msg.clone());
                    let _ = out_tx.send(EngineOutput::Fatal(msg));
                    return;
                }
            };
            let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
            let cfg = sched.config().clone();
            let pol = sched.policy().clone();
            let trace = step_trace.and_then(|p| match StepTrace::create(&p) {
                Ok(t) => Some(t),
                Err(e) => {
                    tracing::warn!("step trace {} failed: {e}", p.display());
                    None
                }
            });
            {
                let mut s = stats.lock().unwrap();
                s.sched = sched.metrics();
                s.gpu_mem_usage_bytes = exec.gpu_mem_usage_bytes();
                s.sampled_at_unix_ns = unix_ns_now();
            }
            *cache_cfg.lock().unwrap() = Some(cfg.clone());
            *policy.lock().unwrap() = Some(pol.clone());
            alive.store(true, Ordering::Release);
            let _ = out_tx.send(EngineOutput::Ready {
                cache_cfg: cfg,
                policy: pol,
                load_ms,
            });

            if let Err(err_msg) = run_loop(exec, sched, rx, &out_tx, &stats, trace) {
                tracing::error!("engine loop fatal error: {err_msg}");
                alive.store(false, Ordering::Release);
                *fatal.lock().unwrap() = Some(err_msg.clone());
                let _ = out_tx.send(EngineOutput::Fatal(err_msg));
            } else {
                alive.store(false, Ordering::Release);
            }
        })
        .expect("spawn q36-engine thread");

    (handle, jh)
}

fn plan_counts(plan: &StepPlan) -> (u32, u32, u32, u32) {
    let (mut ctx_reqs, mut gen_reqs, mut ctx_toks, mut gen_toks) = (0u32, 0u32, 0u32, 0u32);
    for w in &plan.seqs {
        match w.kind {
            WorkKind::Prefill { .. } => {
                ctx_reqs += 1;
                ctx_toks += w.tokens.len() as u32;
            }
            WorkKind::Decode => {
                gen_reqs += 1;
                gen_toks += w.tokens.len() as u32;
            }
        }
    }
    (ctx_reqs, gen_reqs, ctx_toks, gen_toks)
}

fn spec_step_counts(plan: &StepPlan, res: &StepResult) -> (u64, u64, u64) {
    let (mut drafted, mut accepted, mut with_drafts) = (0u64, 0u64, 0u64);
    for (w, r) in plan.seqs.iter().zip(&res.seqs) {
        if w.kind == WorkKind::Decode && w.tokens.len() > 1 {
            with_drafts += 1;
            drafted += (w.tokens.len() - 1) as u64;
            accepted += r.tokens.len().saturating_sub(1) as u64;
        }
    }
    (drafted, accepted, with_drafts)
}

fn run_loop(
    mut exec: Box<dyn EngineExec>,
    mut sched: Scheduler,
    rx: std_mpsc::Receiver<Cmd>,
    out_tx: &tokio::sync::mpsc::UnboundedSender<EngineOutput>,
    stats: &Mutex<EngineStatsSnapshot>,
    mut trace: Option<StepTrace>,
) -> Result<(), String> {
    let mut stalled = false;
    let mut steps_since_audit = 0u64;
    let mut last_idle_audit: Option<Instant> = None;
    let mut overlapped: Option<(StepPlan, Instant)> = None;
    let mut iter_no: u64 = 0;
    let mut cached_gpu_mem = exec.gpu_mem_usage_bytes();
    let mut last_gpu_mem_poll = Instant::now();

    loop {
        let tc = Instant::now();
        let _cmd_range = NvtxGuard::push(c"commands");
        let mut should_stop = false;
        while let Ok(c) = rx.try_recv() {
            match c {
                Cmd::Submit(r) => sched.add_request(r),
                Cmd::SubmitBatch(rs) => {
                    for r in rs {
                        sched.add_request(r);
                    }
                }
                Cmd::Abort(id) => {
                    sched.abort(id);
                }
                Cmd::AbortBatch(ids) => {
                    for id in ids {
                        sched.abort(id);
                    }
                }
                Cmd::Shutdown => {
                    should_stop = true;
                }
            }
        }
        if should_stop {
            return Ok(());
        }

        let mut pending_events = sched.drain_events();
        drop(_cmd_range);

        if let Some((pp, t)) = &overlapped {
            match exec.prefill_poll(pp, false) {
                Ok(Some(res)) => {
                    let evs = sched.update_prefill(pp, &res);
                    if let Some(tr) = trace.as_mut() {
                        tr.record(
                            *t,
                            0.0,
                            t.elapsed().as_secs_f64(),
                            0.0,
                            0.0,
                            sched.num_running(),
                            sched.num_waiting(),
                            &LoopStepTiming::default(),
                            pp,
                            1,
                            false,
                            exec.prefill_gpu_ms(),
                        );
                    }
                    pending_events.extend(evs);
                    overlapped = None;
                }
                Ok(None) => {}
                Err(e) => return Err(format!("overlap prefill poll failed: {e:#}")),
            }
        }

        let ts = Instant::now();
        let t_cmds = (ts - tc).as_secs_f64();
        let _sched_range = NvtxGuard::push(c"schedule");
        if overlapped.is_none() {
            if let Some(pp) = sched.schedule_prefill() {
                if let Err(e) = exec.prefill_launch(&pp) {
                    return Err(format!("overlap prefill launch failed: {e:#}"));
                }
                overlapped = Some((pp, Instant::now()));
            }
        }
        let planned = sched.schedule();
        drop(_sched_range);
        let t_sched = ts.elapsed().as_secs_f64();
        if planned.is_some() {
            stalled = false;
        }

        let Some(plan) = planned else {
            if let Some((pp, t)) = overlapped.take() {
                let res = match exec.prefill_poll(&pp, true) {
                    Ok(Some(r)) => r,
                    Ok(None) => return Err("prefill_poll(wait=true) returned None".into()),
                    Err(e) => return Err(format!("overlap prefill wait failed: {e:#}")),
                };
                let wall = t.elapsed().as_secs_f64();
                let evs = sched.update_prefill(&pp, &res);
                if let Some(tr) = trace.as_mut() {
                    tr.record(
                        t,
                        0.0,
                        wall,
                        0.0,
                        0.0,
                        sched.num_running(),
                        sched.num_waiting(),
                        &LoopStepTiming::default(),
                        &pp,
                        1,
                        false,
                        exec.prefill_gpu_ms(),
                    );
                }
                pending_events.extend(evs);
                iter_no += 1;
                let (ctx_reqs, gen_reqs, ctx_toks, gen_toks) = plan_counts(&pp);
                let m = sched.metrics();
                let (flat_events, gen_committed) = FlatStepEvents::from_events(pending_events);
                let gpu_mem = cached_gpu_mem;
                {
                    let mut s = stats.lock().unwrap();
                    s.steps += 1;
                    s.step_tokens += pp.num_tokens() as u64;
                    s.generation_tokens += gen_committed;
                    s.last_ctx_requests = ctx_reqs;
                    s.last_gen_requests = gen_reqs;
                    s.last_ctx_tokens = ctx_toks;
                    s.last_gen_tokens = gen_toks;
                    s.gpu_mem_usage_bytes = gpu_mem;
                    s.sched = m.clone();
                    s.sampled_at_unix_ns = unix_ns_now();
                }
                let _ = out_tx.send(EngineOutput::Step(StepBatch {
                    iter: iter_no,
                    events: flat_events,
                    sched_metrics: m,
                    iter_latency_ms: wall * 1e3,
                    host_step_ms: 0.0,
                    gpu_forward_ms: Some(exec.prefill_gpu_ms()),
                    ctx_requests: ctx_reqs,
                    gen_requests: gen_reqs,
                    ctx_tokens: ctx_toks,
                    gen_tokens: gen_toks,
                    num_draft_tokens: 0,
                    num_accepted_tokens: 0,
                    num_requests_with_drafts: 0,
                    overlap_mode: true,
                    gpu_mem_usage_bytes: gpu_mem,
                }));
                continue;
            }

            // Flush any command-phase events (e.g. abort of waiting request) immediately.
            if !pending_events.is_empty() {
                iter_no += 1;
                let m = sched.metrics();
                let (flat_events, gen_committed) = FlatStepEvents::from_events(pending_events);
                let gpu_mem = cached_gpu_mem;
                {
                    let mut s = stats.lock().unwrap();
                    s.generation_tokens += gen_committed;
                    s.last_ctx_requests = 0;
                    s.last_gen_requests = 0;
                    s.last_ctx_tokens = 0;
                    s.last_gen_tokens = 0;
                    s.gpu_mem_usage_bytes = gpu_mem;
                    s.sched = m.clone();
                    s.sampled_at_unix_ns = unix_ns_now();
                }
                let _ = out_tx.send(EngineOutput::Step(StepBatch {
                    iter: iter_no,
                    events: flat_events,
                    sched_metrics: m,
                    iter_latency_ms: t_cmds * 1e3,
                    host_step_ms: t_cmds * 1e3,
                    gpu_forward_ms: None,
                    ctx_requests: 0,
                    gen_requests: 0,
                    ctx_tokens: 0,
                    gen_tokens: 0,
                    num_draft_tokens: 0,
                    num_accepted_tokens: 0,
                    num_requests_with_drafts: 0,
                    overlap_mode: false,
                    gpu_mem_usage_bytes: gpu_mem,
                }));
            } else {
                let m = sched.metrics();
                let mut s = stats.lock().unwrap();
                s.last_ctx_requests = 0;
                s.last_gen_requests = 0;
                s.last_ctx_tokens = 0;
                s.last_gen_tokens = 0;
                s.sched = m;
                s.sampled_at_unix_ns = unix_ns_now();
            }

            if sched.has_work() && !stalled {
                let m = sched.metrics();
                tracing::error!(
                    "scheduler returned no plan with work pending (running {}, waiting {}, kv free {}/{})",
                    m.running,
                    m.waiting,
                    m.kv_pages_free,
                    m.kv_pages_total
                );
                stalled = true;
            }

            if !sched.has_work()
                && steps_since_audit > 0
                && last_idle_audit.is_none_or(|t| t.elapsed() >= IDLE_AUDIT_INTERVAL)
            {
                let r = sched.audit();
                let mut issues = r.issues;
                if let Ok(ei) = exec.audit() {
                    issues.extend(ei);
                }
                if !issues.is_empty() {
                    tracing::error!("idle audit failed ({} issues): {}", issues.len(), issues.join("; "));
                }
                steps_since_audit = 0;
                last_idle_audit = Some(Instant::now());
            }

            match rx.recv() {
                Ok(Cmd::Submit(r)) => sched.add_request(r),
                Ok(Cmd::SubmitBatch(rs)) => {
                    for r in rs {
                        sched.add_request(r);
                    }
                }
                Ok(Cmd::Abort(id)) => {
                    sched.abort(id);
                }
                Ok(Cmd::AbortBatch(ids)) => {
                    for id in ids {
                        sched.abort(id);
                    }
                }
                Ok(Cmd::Shutdown) | Err(_) => return Ok(()),
            }
            continue;
        };

        let (running, waiting) = (sched.num_running(), sched.num_waiting());
        let overlap = overlapped.is_some();
        let (ctx_reqs, gen_reqs, ctx_toks, gen_toks) = plan_counts(&plan);

        let t0 = Instant::now();
        let res = match exec.execute(&plan) {
            Ok(r) => r,
            Err(e) => {
                return Err(format!("engine step failed: {e:#}\nscheduler: {}", sched.state_dump()));
            }
        };
        steps_since_audit += 1;
        let dt = t0.elapsed().as_secs_f64();
        let ntok = plan.num_tokens();
        let (step_drafted, step_accepted, step_with_drafts) = spec_step_counts(&plan, &res);

        let tu = Instant::now();
        let _upd_range = NvtxGuard::push(c"update");
        let events = sched.update(&plan, &res);
        drop(_upd_range);
        let tp = Instant::now();
        let t_upd = (tp - tu).as_secs_f64();

        if pending_events.is_empty() {
            pending_events = events;
        } else {
            pending_events.extend(events);
        }
        let (flat_events, gen_committed) = FlatStepEvents::from_events(pending_events);
        iter_no += 1;

        let m = sched.metrics();
        let et = exec.step_timing();
        if last_gpu_mem_poll.elapsed() >= GPU_MEM_POLL_INTERVAL {
            cached_gpu_mem = exec.gpu_mem_usage_bytes();
            last_gpu_mem_poll = Instant::now();
        }
        let gpu_mem = cached_gpu_mem;
        let t_post = t_cmds + tp.elapsed().as_secs_f64();

        {
            let mut s = stats.lock().unwrap();
            s.steps += 1;
            s.step_tokens += ntok as u64;
            s.generation_tokens += gen_committed;
            s.last_ctx_requests = ctx_reqs;
            s.last_gen_requests = gen_reqs;
            s.last_ctx_tokens = ctx_toks;
            s.last_gen_tokens = gen_toks;
            s.gpu_mem_usage_bytes = gpu_mem;
            s.sched = m.clone();
            s.sampled_at_unix_ns = unix_ns_now();
        }

        if let Some(tr) = trace.as_mut() {
            tr.record(
                ts,
                t_sched,
                dt,
                t_upd,
                t_post,
                running,
                waiting,
                &et,
                &plan,
                0,
                overlap,
                0.0,
            );
        }

        let host_step_ms = (t_sched + t_upd + t_post) * 1e3;
        let _ = out_tx.send(EngineOutput::Step(StepBatch {
            iter: iter_no,
            events: flat_events,
            sched_metrics: m,
            iter_latency_ms: (t_sched + dt + t_upd + t_post) * 1e3,
            host_step_ms,
            gpu_forward_ms: if et.sync_s > 0.0 || et.launch_s > 0.0 {
                Some((et.launch_s + et.sync_s) * 1e3)
            } else {
                None
            },
            ctx_requests: ctx_reqs,
            gen_requests: gen_reqs,
            ctx_tokens: ctx_toks,
            gen_tokens: gen_toks,
            num_draft_tokens: step_drafted,
            num_accepted_tokens: step_accepted,
            num_requests_with_drafts: step_with_drafts,
            overlap_mode: overlap || sched.config().num_spec > 0,
            gpu_mem_usage_bytes: gpu_mem,
        }));
    }
}

/// Optional scripted lookup helper retained for mock mode diagnostics.
pub type PromptRecordMap = HashMap<u64, u32>;
