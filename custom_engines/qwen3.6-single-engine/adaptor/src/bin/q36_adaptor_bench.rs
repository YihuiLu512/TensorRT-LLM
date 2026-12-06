// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure-CPU benchmark suite for `q36-serve-grpc` (`trtllm.engine.v1` v1.1 Rust adaptor).
//!
//! Measures:
//! 1. Microbenchmarks: `validate_request` (short/2K prompt), `encode_frame` (B=64/256/512/1024),
//!    `merge_rows_same_handle` / backlog merge, and `match_stop_sequence`.
//! 2. NullEngine saturation benchmark (zero-delay fixed-beat executor bypassing scheduler overhead
//!    at B=64/256/512/1024, T=512 steps) + real-scheduler `MockExec(step_delay=0)` at B=64/192/256,
//!    reporting wall time, us/step, wire P50/P99, throughput, and process/thread CPU (ms) via
//!    `getrusage` / `/proc/self/task/*/stat`.
//! 3. E2E MockExec stress scenarios (high concurrency, 4-stop-seq streaming, large 2K prompt,
//!    MTP=5 multi-token burst, non-streaming batch) with median-of-N runs.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use anyhow::Result;
use clap::Parser;
use q36_sched::{CacheConfig, SchedPolicy, Scheduler, SeqResult, StepPlan, StepResult, WorkKind};
use q36_serve_grpc::capabilities::{build_capabilities, default_session_limits, EngineStaticInfo};
use q36_serve_grpc::engine_loop::EngineExec;
use q36_serve_grpc::frame::{
    encode_frame, merge_rows_same_handle, FrameRow, RowTokens, ROW_FLAG_REQUEST_DONE,
};
use q36_serve_grpc::pb;
use q36_serve_grpc::pb::session_service_client::SessionServiceClient;
use q36_serve_grpc::server::start_server;
use q36_serve_grpc::session::{match_stop_sequence, ServerRuntimeOptions};
use q36_serve_grpc::validate::validate_request;
use q36_serve_grpc::{MODEL_EOS_IM_END, MODEL_PAGE_TOKENS, PROTOCOL_MAJOR, PROTOCOL_MINOR};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::transport::{Channel, Endpoint};

#[derive(Parser, Debug)]
#[command(about = "CPU microbench + NullEngine + MockExec E2E benchmark for q36-serve-grpc")]
struct Args {
    /// Label printed in JSON/table output (e.g. BASE, P0-P2, P3).
    #[arg(long, default_value = "BASE")]
    label: String,

    /// Number of repetitions per E2E scenario (reports median).
    #[arg(long, default_value_t = 3)]
    runs: usize,

    /// Number of decode steps for NullEngine saturation benchmark.
    #[arg(long, default_value_t = 256)]
    null_steps: u32,

    /// Number of gRPC tokio worker threads.
    #[arg(long, default_value_t = 4)]
    workers: usize,

    /// Optional output JSON path for structured results.
    #[arg(long)]
    json_out: Option<std::path::PathBuf>,
}

/// Zero-delay lightweight executor for pure Adaptor + Scheduler + gRPC saturation testing.
/// Skips KV page read/write hashmap overhead that `MockExec` incurs for functional tests.
struct FastNullExec {
    num_kv_pages: u32,
    num_slots: u32,
    num_spec: u32,
    max_seqs: u32,
    step_delay: Duration,
    tokens_per_step: u32,
}

impl EngineExec for FastNullExec {
    fn cache_config(&self) -> CacheConfig {
        CacheConfig {
            page_size: MODEL_PAGE_TOKENS,
            num_kv_pages: self.num_kv_pages,
            die_split_page: 0,
            num_slots: self.num_slots,
            num_ckpts: 64,
            num_host_kv_pages: 0,
            num_host_ckpts: 0,
            num_spec: self.num_spec,
            max_step_tokens: 65536,
            max_seqs: self.max_seqs,
            kv_page_bytes: 1,
            ckpt_bytes: 1,
            image_scratch_pages: 0,
            num_win_pages: 0,
            win_die_split: 0,
        }
    }

    fn execute(&mut self, plan: &StepPlan) -> Result<StepResult> {
        if !plan.seqs.is_empty() && !self.step_delay.is_zero() {
            std::thread::sleep(self.step_delay);
        }
        let mut out = Vec::with_capacity(plan.seqs.len());
        let fixed_tok = 42u32;
        for w in &plan.seqs {
            match w.kind {
                WorkKind::Prefill { last: false } => out.push(SeqResult {
                    tokens: Vec::new(),
                    drafts: Vec::new(),
                }),
                WorkKind::Prefill { last: true } => {
                    let drafts = if plan.num_draft > 0 {
                        vec![fixed_tok; plan.num_draft as usize]
                    } else {
                        Vec::new()
                    };
                    out.push(SeqResult {
                        tokens: vec![fixed_tok],
                        drafts,
                    });
                }
                WorkKind::Decode => {
                    let count = w.tokens.len().max(self.tokens_per_step as usize);
                    let toks = vec![fixed_tok; count];
                    let drafts = if plan.num_draft > 0 {
                        vec![fixed_tok; plan.num_draft as usize]
                    } else {
                        Vec::new()
                    };
                    out.push(SeqResult {
                        tokens: toks,
                        drafts,
                    });
                }
            }
        }
        Ok(StepResult { seqs: out })
    }
}

/// Reads process user+sys CPU time in milliseconds from `/proc/self/stat`.
fn read_proc_cpu_ms() -> f64 {
    let clk_tck = unsafe { libc::sysconf(libc::_SC_CLK_TCK) } as f64;
    let Ok(s) = std::fs::read_to_string("/proc/self/stat") else {
        return 0.0;
    };
    let Some(rparen) = s.rfind(')') else {
        return 0.0;
    };
    let fields: Vec<&str> = s[rparen + 2..].split_whitespace().collect();
    if fields.len() < 13 {
        return 0.0;
    }
    let utime: u64 = fields[11].parse().unwrap_or(0);
    let stime: u64 = fields[12].parse().unwrap_or(0);
    ((utime + stime) as f64 / clk_tck) * 1000.0
}

/// Reads per-thread CPU time (ms) grouped into `engine_ms` (`q36-engine`) and `other_ms`.
fn read_thread_cpu_ms() -> (f64, f64) {
    let clk_tck = unsafe { libc::sysconf(libc::_SC_CLK_TCK) } as f64;
    let mut engine_ticks = 0u64;
    let mut other_ticks = 0u64;
    let Ok(entries) = std::fs::read_dir("/proc/self/task") else {
        return (0.0, 0.0);
    };
    for e in entries.flatten() {
        let stat_path = e.path().join("stat");
        let Ok(s) = std::fs::read_to_string(stat_path) else {
            continue;
        };
        let Some(lparen) = s.find('(') else { continue };
        let Some(rparen) = s.rfind(')') else { continue };
        let comm = &s[lparen + 1..rparen];
        let fields: Vec<&str> = s[rparen + 2..].split_whitespace().collect();
        if fields.len() < 13 {
            continue;
        }
        let ticks = fields[11].parse::<u64>().unwrap_or(0) + fields[12].parse::<u64>().unwrap_or(0);
        if comm == "q36-engine" {
            engine_ticks += ticks;
        } else {
            other_ticks += ticks;
        }
    }
    (
        (engine_ticks as f64 / clk_tck) * 1000.0,
        (other_ticks as f64 / clk_tck) * 1000.0,
    )
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        vals[n / 2]
    } else {
        (vals[n / 2 - 1] + vals[n / 2]) * 0.5
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

async fn connect_channel(addr: std::net::SocketAddr) -> Channel {
    let uri = format!("http://{addr}");
    for _ in 0..50 {
        if let Ok(ch) = Endpoint::from_shared(uri.clone())
            .unwrap()
            .tcp_nodelay(true)
            .http2_adaptive_window(true)
            .initial_stream_window_size(Some(4 * 1024 * 1024))
            .initial_connection_window_size(Some(16 * 1024 * 1024))
            .connect()
            .await
        {
            return ch;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("failed to connect to {uri}");
}

#[derive(serde::Serialize, Clone, Debug)]
struct MicroResult {
    name: String,
    us_per_op: f64,
    iters: usize,
}

#[derive(serde::Serialize, Clone, Debug)]
struct E2eResult {
    name: String,
    batch_size: usize,
    decode_steps: u32,
    wire_frames: u32,
    total_tokens: u64,
    wall_ms: f64,
    us_per_step: f64,
    tok_per_sec: f64,
    wire_p50_us: f64,
    wire_p99_us: f64,
    engine_cpu_ms: f64,
    adaptor_and_client_cpu_ms: f64,
    total_cpu_ms: f64,
    stage_s1_prep_us: f64,
    stage_s2_rows_us: f64,
    stage_s3_enqueue_us: f64,
    stage_s4_pop_enc_us: f64,
    stage_s4_enc_only_us: f64,
    adaptor_total_us_per_step: f64,
}

#[derive(serde::Serialize, Debug)]
struct BenchReport {
    label: String,
    micro: Vec<MicroResult>,
    null_saturation: Vec<E2eResult>,
    mock_scenarios: Vec<E2eResult>,
}

fn run_microbenchmarks() -> Vec<MicroResult> {
    let mut results = Vec::new();
    let cfg = CacheConfig {
        page_size: MODEL_PAGE_TOKENS,
        num_kv_pages: 4096,
        die_split_page: 0,
        num_slots: 1024,
        num_ckpts: 256,
        num_host_kv_pages: 0,
        num_host_ckpts: 0,
        num_spec: 5,
        max_step_tokens: 65536,
        max_seqs: 1024,
        kv_page_bytes: 1,
        ckpt_bytes: 1,
        image_scratch_pages: 0,
        num_win_pages: 0,
        win_die_split: 0,
    };
    let info = EngineStaticInfo::from_runtime(
        None,
        None,
        "Qwen/Qwen3.6-35B-A3B".into(),
        262_144,
        cfg,
        SchedPolicy::default(),
        1.0,
    );
    let caps = build_capabilities(&info);

    // 1. validate_request (prompt=16)
    let req_short = pb::Request {
        handle: Some(1),
        request_id: "bench-req-1".into(),
        prompt_tokens: (1..=16).collect(),
        streaming: true,
        sampling: Some(pb::SamplingParams {
            temperature: Some(0.7),
            top_k: Some(0),
            top_p: Some(0.95),
            presence_penalty: Some(0.1),
            repetition_penalty: Some(1.05),
            seed: Some(42),
            ..Default::default()
        }),
        stop: Some(pb::StopParams {
            max_tokens: Some(256),
            end_id: Some(MODEL_EOS_IM_END),
            ..Default::default()
        }),
        ..Default::default()
    };
    let iters = 50_000;
    // warmup
    for _ in 0..1000 {
        std::hint::black_box(validate_request(&req_short, &info, &caps).unwrap());
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        std::hint::black_box(validate_request(&req_short, &info, &caps).unwrap());
    }
    results.push(MicroResult {
        name: "validate_request(prompt=16)".into(),
        us_per_op: t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
        iters,
    });

    // 2. validate_request (prompt=2048)
    let req_2k = pb::Request {
        prompt_tokens: (1..=2048).map(|x| x % 100_000).collect(),
        ..req_short.clone()
    };
    let iters = 10_000;
    for _ in 0..500 {
        std::hint::black_box(validate_request(&req_2k, &info, &caps).unwrap());
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        std::hint::black_box(validate_request(&req_2k, &info, &caps).unwrap());
    }
    results.push(MicroResult {
        name: "validate_request(prompt=2048)".into(),
        us_per_op: t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
        iters,
    });

    // 3. encode_frame steady-state (B=64, 256, 512, 1024; 1 token/row, no extras)
    // Pre-build a pool of inputs so template cloning isn't counted in encode_frame timing.
    for &b in &[64usize, 256, 512, 1024] {
        let iters = if b <= 256 { 2_000 } else { 800 };
        let make_rows = || -> Vec<FrameRow> {
            (0..b)
                .map(|i| FrameRow::with_tokens((i + 1) as u64, RowTokens::from_one(42 + (i as i32 % 100))))
                .collect()
        };
        for _ in 0..50 {
            std::hint::black_box(encode_frame(1, 1, 1, 100, make_rows(), Vec::new(), Vec::new()));
        }
        let mut pool: Vec<Vec<FrameRow>> = (0..iters).map(|_| make_rows()).collect();
        let t0 = Instant::now();
        for (i, rows) in pool.drain(..).enumerate() {
            let f = encode_frame(
                (i + 1) as u64,
                (i + 1) as u64,
                (i + 1) as u64,
                100,
                rows,
                Vec::new(),
                Vec::new(),
            );
            std::hint::black_box(f);
        }
        results.push(MicroResult {
            name: format!("encode_frame(B={b},1tok)"),
            us_per_op: t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
            iters,
        });
    }

    // 4. encode_frame MTP=5 (B=256, 4 tokens/row)
    {
        let b = 256usize;
        let iters = 1_500;
        let make_rows = || -> Vec<FrameRow> {
            (0..b)
                .map(|i| FrameRow::with_tokens((i + 1) as u64, RowTokens::from_slice(&[10, 20, 30, 40])))
                .collect()
        };
        for _ in 0..50 {
            std::hint::black_box(encode_frame(1, 1, 1, 100, make_rows(), Vec::new(), Vec::new()));
        }
        let mut pool: Vec<Vec<FrameRow>> = (0..iters).map(|_| make_rows()).collect();
        let t0 = Instant::now();
        for (i, rows) in pool.drain(..).enumerate() {
            std::hint::black_box(encode_frame(
                (i + 1) as u64,
                (i + 1) as u64,
                (i + 1) as u64,
                100,
                rows,
                Vec::new(),
                Vec::new(),
            ));
        }
        results.push(MicroResult {
            name: "encode_frame(B=256,4tok-MTP)".into(),
            us_per_op: t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
            iters,
        });
    }

    // 4b. FrameRow construction + drop (B=1024, 1 token/row) — isolates per-row allocation cost
    {
        let b = 1024usize;
        let iters = 2_000;
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut rows = Vec::with_capacity(b);
            for i in 0..b {
                rows.push(FrameRow::with_tokens(
                    (i + 1) as u64,
                    RowTokens::from_one(42 + (i as i32 % 100)),
                ));
            }
            std::hint::black_box(&rows);
            drop(rows);
        }
        results.push(MicroResult {
            name: "build+drop_rows(B=1024,1tok)".into(),
            us_per_op: t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
            iters,
        });
    }

    // 5. merge_rows_same_handle (256 merges)
    {
        let iters = 20_000;
        let t0 = Instant::now();
        for _ in 0..iters {
            let a = FrameRow::with_tokens(1, RowTokens::from_slice(&[11, 22]));
            let b = FrameRow::with_tokens(1, RowTokens::from_slice(&[33, 44]));
            let m = merge_rows_same_handle(a, b);
            std::hint::black_box(m);
        }
        results.push(MicroResult {
            name: "merge_rows_same_handle(2+2tok)".into(),
            us_per_op: t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
            iters,
        });
    }

    // 6. match_stop_sequence (4 stop seqs of len 3 against 512-tok output)
    {
        let out: Vec<i32> = (0..512).collect();
        let stops = vec![vec![900, 901, 902], vec![800, 801], vec![700, 701, 702], vec![600]];
        let iters = 200_000;
        let t0 = Instant::now();
        for _ in 0..iters {
            std::hint::black_box(match_stop_sequence(&out, &stops));
        }
        results.push(MicroResult {
            name: "match_stop_sequence(4seqs)".into(),
            us_per_op: t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
            iters,
        });
    }

    results
}

async fn run_grpc_scenario(
    name: &str,
    batch_size: usize,
    prompt_len: usize,
    max_tokens: u32,
    num_spec: u32,
    streaming: bool,
    stop_seqs: Vec<Vec<i32>>,
    disable_merge: bool,
    step_delay: Duration,
    runs: usize,
) -> Result<E2eResult> {
    let mut walls = Vec::with_capacity(runs);
    let mut wire_p50s = Vec::with_capacity(runs);
    let mut wire_p99s = Vec::with_capacity(runs);
    let mut eng_cpus = Vec::with_capacity(runs);
    let mut other_cpus = Vec::with_capacity(runs);
    let mut tot_cpus = Vec::with_capacity(runs);
    let mut s1s = Vec::with_capacity(runs);
    let mut s2s = Vec::with_capacity(runs);
    let mut s3s = Vec::with_capacity(runs);
    let mut s4s = Vec::with_capacity(runs);
    let mut s4es = Vec::with_capacity(runs);
    let mut last_tokens = 0u64;
    let mut last_frames = 0u32;

    for run_idx in 0..=runs {
        // run_idx == 0 is warmup
        let is_warmup = run_idx == 0;
        let max_seqs = (batch_size + 64) as u32;
        let pages_needed = ((batch_size * (prompt_len + max_tokens as usize + 256)) / 128 + 512) as u32;

        let mut lim = default_session_limits();
        lim.max_submit_batch = (batch_size + 64) as u32;
        lim.max_inflight_requests = (batch_size + 64) as u32;
        if disable_merge {
            lim.merge_unconsumed_frames = 0;
            lim.merge_unconsumed_bytes = 0;
        }
        let opts = ServerRuntimeOptions {
            session_limits: lim,
            max_seq_len: 32768,
            ..Default::default()
        };

        let make_engine: Box<dyn FnOnce() -> Result<(Box<dyn EngineExec>, Scheduler)> + Send> =
            Box::new(move || {
                let exec = FastNullExec {
                    num_kv_pages: pages_needed.max(4096),
                    num_slots: max_seqs,
                    num_spec,
                    max_seqs,
                    step_delay,
                    tokens_per_step: 1,
                };
                let pol = SchedPolicy {
                    max_prefill_tokens: 65536,
                    ..Default::default()
                };
                let sched = Scheduler::new(exec.cache_config(), pol);
                Ok((Box::new(exec) as Box<dyn EngineExec>, sched))
            });

        let server = start_server("127.0.0.1:0", opts, make_engine, None).await?;
        server.wait_ready().await.map_err(anyhow::Error::msg)?;
        let ch = connect_channel(server.addr).await;
        let mut sess_client = SessionServiceClient::new(ch)
            .max_decoding_message_size(64 << 20)
            .max_encoding_message_size(64 << 20);

        let (tx, rx) = mpsc::channel::<pb::ClientMessage>(256);
        let mut stream = sess_client
            .stream(ReceiverStream::new(rx))
            .await?
            .into_inner();

        tx.send(pb::ClientMessage {
            payload: Some(pb::client_message::Payload::Open(pb::SessionOpen {
                version: Some(pb::ProtocolVersion {
                    major: PROTOCOL_MAJOR,
                    minor: PROTOCOL_MINOR,
                }),
                frontend_label: "q36-bench".into(),
                want: Some(pb::SessionPreferences {
                    want_iteration_stats: false,
                    ..Default::default()
                }),
            })),
        })
        .await?;

        let open_resp = stream.message().await?.expect("SessionAccepted");
        assert!(matches!(
            open_resp.payload,
            Some(pb::server_message::Payload::Accepted(_))
        ));

        let prompt: Vec<i32> = (1..=prompt_len as i32).map(|x| (x % 50_000) + 1).collect();
        let proto_stops: Vec<pb::TokenSeq> = stop_seqs
            .iter()
            .map(|s| pb::TokenSeq { tokens: s.clone() })
            .collect();

        let requests: Vec<pb::Request> = (0..batch_size)
            .map(|i| pb::Request {
                handle: Some((i + 1) as u64),
                request_id: format!("r-{i}"),
                prompt_tokens: prompt.clone(),
                streaming,
                stop: Some(pb::StopParams {
                    max_tokens: Some(max_tokens),
                    end_id: Some(MODEL_EOS_IM_END),
                    ignore_eos: true,
                    sequences: proto_stops.clone(),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .collect();

        let (eng0, oth0) = read_thread_cpu_ms();
        let cpu0 = read_proc_cpu_ms();
        let t_start = Instant::now();

        tx.send(pb::ClientMessage {
            payload: Some(pb::client_message::Payload::SubmitBatch(pb::SubmitBatch {
                requests,
                consumed_frame_seq: 0,
            })),
        })
        .await?;

        let mut done_count = 0usize;
        let mut total_tokens = 0u64;
        let mut frame_count = 0u32;
        let mut wire_lat_us: Vec<f64> = Vec::with_capacity((max_tokens as usize) + 16);
        let mut last_ack_seq = 0u64;

        while done_count < batch_size {
            let Some(msg) = stream.message().await? else {
                anyhow::bail!("stream closed prematurely ({done_count}/{batch_size} done)");
            };
            let recv_ns = server.state.mono_ns();
            match msg.payload {
                Some(pb::server_message::Payload::SubmitAck(ack)) => {
                    anyhow::ensure!(
                        ack.rejected.is_empty(),
                        "unexpected rejections: {:?}",
                        ack.rejected
                    );
                }
                Some(pb::server_message::Payload::Frame(frame)) => {
                    frame_count += 1;
                    if frame.emit_time_ns > 0 && recv_ns >= frame.emit_time_ns {
                        wire_lat_us.push((recv_ns - frame.emit_time_ns) as f64 / 1000.0);
                    }
                    let n = frame.n_rows as usize;
                    total_tokens += (frame.tokens.len() / 4) as u64;
                    for i in 0..n {
                        let flags = u16::from_le_bytes([
                            frame.row_flags[i * 2],
                            frame.row_flags[i * 2 + 1],
                        ]);
                        if (flags & ROW_FLAG_REQUEST_DONE) != 0 {
                            done_count += 1;
                        }
                    }
                    if frame.frame_seq.saturating_sub(last_ack_seq) >= 4 || done_count == batch_size {
                        last_ack_seq = frame.frame_seq;
                        let _ = tx.try_send(pb::ClientMessage {
                            payload: Some(pb::client_message::Payload::Progress(pb::Progress {
                                consumed_frame_seq: frame.frame_seq,
                            })),
                        });
                    }
                }
                _ => {}
            }
        }

        let wall_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let cpu1 = read_proc_cpu_ms();
        let (eng1, oth1) = read_thread_cpu_ms();

        let sm = &server.state.stage_metrics;
        let sm_steps = sm.steps.load(Ordering::Relaxed).max(1) as f64;
        let sm_frames = sm.s4_frames.load(Ordering::Relaxed).max(1) as f64;
        let s1_us = sm.s1_stats_and_prep_ns.load(Ordering::Relaxed) as f64 / (sm_steps * 1000.0);
        let s2_us = sm.s2_lookup_and_row_build_ns.load(Ordering::Relaxed) as f64 / (sm_steps * 1000.0);
        let s3_us = sm.s3_outbox_enqueue_ns.load(Ordering::Relaxed) as f64 / (sm_steps * 1000.0);
        let s4_us = sm.s4_pop_and_encode_ns.load(Ordering::Relaxed) as f64 / (sm_frames * 1000.0);
        let s4e_us = sm.s4_encode_only_ns.load(Ordering::Relaxed) as f64 / (sm_frames * 1000.0);

        drop(tx);
        server.stop().await;

        if !is_warmup {
            wire_lat_us.sort_by(|a, b| a.total_cmp(b));
            walls.push(wall_ms);
            wire_p50s.push(percentile(&wire_lat_us, 0.50));
            wire_p99s.push(percentile(&wire_lat_us, 0.99));
            eng_cpus.push((eng1 - eng0).max(0.0));
            other_cpus.push((oth1 - oth0).max(0.0));
            tot_cpus.push((cpu1 - cpu0).max(0.0));
            s1s.push(s1_us);
            s2s.push(s2_us);
            s3s.push(s3_us);
            s4s.push(s4_us);
            s4es.push(s4e_us);
            last_tokens = total_tokens;
            last_frames = frame_count;
        }
    }

    let wall_med = median(&mut walls);
    let s1_med = median(&mut s1s);
    let s2_med = median(&mut s2s);
    let s3_med = median(&mut s3s);
    let s4_med = median(&mut s4s);
    let s4e_med = median(&mut s4es);
    let decode_steps = if num_spec > 0 {
        (max_tokens + num_spec) / (num_spec + 1)
    } else {
        max_tokens
    };
    let denom = decode_steps.max(1);
    Ok(E2eResult {
        name: name.to_string(),
        batch_size,
        decode_steps,
        wire_frames: last_frames,
        total_tokens: last_tokens,
        wall_ms: wall_med,
        us_per_step: (wall_med * 1000.0) / denom as f64,
        tok_per_sec: if wall_med > 0.0 {
            (last_tokens as f64) / (wall_med / 1000.0)
        } else {
            0.0
        },
        wire_p50_us: median(&mut wire_p50s),
        wire_p99_us: median(&mut wire_p99s),
        engine_cpu_ms: median(&mut eng_cpus),
        adaptor_and_client_cpu_ms: median(&mut other_cpus),
        total_cpu_ms: median(&mut tot_cpus),
        stage_s1_prep_us: s1_med,
        stage_s2_rows_us: s2_med,
        stage_s3_enqueue_us: s3_med,
        stage_s4_pop_enc_us: s4_med,
        stage_s4_enc_only_us: s4e_med,
        adaptor_total_us_per_step: s1_med + s2_med + s3_med + s4_med,
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(args.workers.max(2))
        .enable_all()
        .build()?;

    let micro = run_microbenchmarks();
    println!("=== [{}] Microbenchmarks ===", args.label);
    for m in &micro {
        println!("  {:34} {:8.3} us/op  (iters={})", m.name, m.us_per_op, m.iters);
    }

    let (null_saturation, mock_scenarios) = rt.block_on(async {
        let mut null_sat = Vec::new();
        println!("\n=== [{}] NullEngine Saturation (step=0us, T={}) ===", args.label, args.null_steps);
        for &b in &[64usize, 256, 512, 1024] {
            let r = run_grpc_scenario(
                &format!("NullEngine B={b}"),
                b,
                16,
                args.null_steps,
                0,
                true,
                Vec::new(),
                true,
                Duration::ZERO,
                args.runs,
            )
            .await?;
            println!(
                "  {:24} wall={:7.2} ms  {:7.1} us/step  frames={:3}/{:3}  {:10.0} tok/s  wire_p50={:6.1}us  p99={:6.1}us  eng_cpu={:6.1}ms  adp+cli={:6.1}ms | adp={:5.1}us (S1={:4.1} S2={:5.1} S3={:4.1} S4={:5.1}[enc={:4.1}])",
                r.name, r.wall_ms, r.us_per_step, r.wire_frames, r.decode_steps, r.tok_per_sec, r.wire_p50_us, r.wire_p99_us, r.engine_cpu_ms, r.adaptor_and_client_cpu_ms,
                r.adaptor_total_us_per_step, r.stage_s1_prep_us, r.stage_s2_rows_us, r.stage_s3_enqueue_us, r.stage_s4_pop_enc_us, r.stage_s4_enc_only_us
            );
            null_sat.push(r);
        }

        let mut mocks = Vec::new();
        println!("\n=== [{}] MockExec E2E Scenarios ===", args.label);
        let scenarios: Vec<(&str, usize, usize, u32, u32, bool, Vec<Vec<i32>>, bool, Duration)> = vec![
            (
                "A: B=192 T=128 stream (500us step)",
                192, 64, 128, 0, true, vec![], true, Duration::from_micros(500),
            ),
            (
                "B: B=256 T=256 stream + 4 stops",
                256, 64, 256, 0, true,
                vec![vec![900, 901, 902], vec![800, 801], vec![700, 701, 702], vec![600]],
                true, Duration::ZERO,
            ),
            (
                "C: B=128 T=64 prompt=2048 stream",
                128, 2048, 64, 0, true, vec![], true, Duration::ZERO,
            ),
            (
                "D: B=192 T=256 MTP=5 stream",
                192, 64, 256, 5, true, vec![], true, Duration::ZERO,
            ),
            (
                "E: B=256 T=128 non-stream",
                256, 64, 128, 0, false, vec![], true, Duration::ZERO,
            ),
            (
                "F: B=256 T=256 backlog-merge ON",
                256, 64, 256, 0, true, vec![], false, Duration::ZERO,
            ),
        ];

        for (sname, b, plen, max_t, spec, stream, stops, no_merge, delay) in scenarios {
            let r = run_grpc_scenario(
                sname,
                b,
                plen,
                max_t,
                spec,
                stream,
                stops,
                no_merge,
                delay,
                args.runs,
            )
            .await?;
            println!(
                "  {:36} wall={:7.2} ms  {:7.1} us/step  frames={:3}/{:3}  wire_p50={:6.1}us  p99={:6.1}us  eng_cpu={:6.1}ms  adp+cli={:6.1}ms | adp={:5.1}us (S1={:4.1} S2={:5.1} S3={:4.1} S4={:5.1})",
                r.name, r.wall_ms, r.us_per_step, r.wire_frames, r.decode_steps, r.wire_p50_us, r.wire_p99_us, r.engine_cpu_ms, r.adaptor_and_client_cpu_ms,
                r.adaptor_total_us_per_step, r.stage_s1_prep_us, r.stage_s2_rows_us, r.stage_s3_enqueue_us, r.stage_s4_pop_enc_us
            );
            mocks.push(r);
        }
        Ok::<_, anyhow::Error>((null_sat, mocks))
    })?;

    if let Some(path) = args.json_out {
        let rep = BenchReport {
            label: args.label,
            micro,
            null_saturation,
            mock_scenarios,
        };
        std::fs::write(&path, serde_json::to_string_pretty(&rep)?)?;
        println!("\nWrote JSON benchmark report to {}", path.display());
    }
    Ok(())
}
