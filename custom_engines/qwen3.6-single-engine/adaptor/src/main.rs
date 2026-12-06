// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `q36-serve-grpc`: standalone pure-Rust `trtllm.engine.v1` (v1.1) gRPC server for
//! `qwen3.6-single-engine`.
//!
//! Supports two modes:
//! - Mode 1 (default host-only build, or `--mock`): runs the real `q36-sched::Scheduler` over CPU
//!   `MockExec` with zero CUDA / GPU / cubin dependencies.
//! - Mode 2 (`--features gpu`, without `--mock`): runs `q36_model::executor::ModelExecutor` on
//!   a single GB300 (`sm_103a`) or Rubin (`sm_107a`) GPU.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::Parser;

use q36_sched::{SchedPolicy, Scheduler};
use q36_serve_grpc::capabilities::default_session_limits;
use q36_serve_grpc::engine_loop::EngineExec;
use q36_serve_grpc::mock::{default_chooser, scripted_chooser, MockConfig, MockExec};
use q36_serve_grpc::server::start_server;
use q36_serve_grpc::session::ServerRuntimeOptions;

#[derive(Parser, Debug)]
#[command(version, about = "Pure-Rust trtllm.engine.v1 gRPC server for Qwen3.6-35B-A3B")]
struct Args {
    /// HF checkpoint directory (or tokenizer directory in --mock mode).
    #[arg(long, env = "Q36_MODEL")]
    model: Option<PathBuf>,

    /// Optional separate tokenizer directory (defaults to --model).
    #[arg(long)]
    tokenizer_dir: Option<PathBuf>,

    /// Served model name exposed in Capabilities.model.served_names.
    #[arg(long, default_value = "Qwen/Qwen3.6-35B-A3B")]
    served_model_name: String,

    /// Listen host address.
    #[arg(long, default_value = "0.0.0.0")]
    host: String,

    /// Listen TCP port (0 = ephemeral port; use with --report-addr).
    #[arg(long, default_value_t = 50051)]
    port: u16,

    /// Atomically write the bound `host:port` to this file once ready.
    #[arg(long)]
    report_addr: Option<PathBuf>,

    /// Maximum sequence length (prompt + output).
    #[arg(long, default_value_t = 262_144)]
    max_model_len: u32,

    /// Run CPU MockExec over the real q36-sched::Scheduler (no GPU required).
    #[arg(long)]
    mock: bool,

    /// Mock step delay in milliseconds (only used with --mock).
    #[arg(long, default_value_t = 1)]
    mock_step_ms: u64,

    /// Mock KV cache pages (128 tokens per page; only used with --mock).
    #[arg(long, default_value_t = 4096)]
    mock_kv_pages: u32,

    /// Mock MTP draft token count (0 disables speculation; only used with --mock).
    #[arg(long, default_value_t = 0)]
    mock_num_spec: u32,

    /// Optional comma-separated scripted token IDs emitted by --mock before repeating filler.
    #[arg(long)]
    mock_script_tokens: Option<String>,

    /// Optional comma-separated filler token IDs repeated by --mock.
    #[arg(long)]
    mock_filler_tokens: Option<String>,

    /// Number of tokio gRPC worker threads.
    #[arg(long, default_value_t = 4)]
    grpc_workers: usize,

    /// Write per-step CSV trace to this file.
    #[arg(long)]
    step_trace: Option<PathBuf>,

    // ---- GPU Mode (feature = "gpu") engine flags mirroring q36-engine ----
    #[cfg(feature = "gpu")]
    #[arg(long, default_value_t = 0.92)]
    gpu_memory_utilization: f64,

    #[cfg(feature = "gpu")]
    #[arg(long, default_value_t = 256)]
    max_seqs: usize,

    #[cfg(feature = "gpu")]
    #[arg(long, default_value_t = 192)]
    max_running: usize,

    #[cfg(feature = "gpu")]
    #[arg(long)]
    max_step_tokens: Option<usize>,

    #[cfg(feature = "gpu")]
    #[arg(long, default_value_t = 5)]
    num_spec: usize,

    #[cfg(feature = "gpu")]
    #[arg(long)]
    host_cache_gib: Option<f64>,

    #[cfg(feature = "gpu")]
    #[arg(long, default_value_t = 0.1)]
    host_ckpt_fraction: f64,

    #[cfg(feature = "gpu")]
    #[arg(long)]
    eager: bool,

    #[cfg(feature = "gpu")]
    #[arg(long, default_value_t = 32)]
    graph_precapture_max_b: usize,

    #[cfg(feature = "gpu")]
    #[arg(long)]
    graph_precapture_equal_max_b: Option<usize>,

    #[cfg(feature = "gpu")]
    #[arg(long, default_value_t = 16)]
    load_threads: usize,

    #[cfg(feature = "gpu")]
    #[arg(long, default_value_t = 0.2)]
    ckpt_fraction: f64,

    #[cfg(feature = "gpu")]
    #[arg(long)]
    max_prefill_tokens: Option<u32>,

    #[cfg(feature = "gpu")]
    #[arg(long)]
    no_autotune: bool,

    #[cfg(feature = "gpu")]
    #[arg(long)]
    autotune_cache: Option<PathBuf>,

    #[cfg(feature = "gpu")]
    #[arg(long, default_value = "mxfp4-a8")]
    expert_quant: q36_model::weights::ExpertQuant,

    #[cfg(feature = "gpu")]
    #[arg(long, default_value = "mxfp8")]
    mtp_expert_quant: Option<q36_model::weights::ExpertQuant>,

    #[cfg(feature = "gpu")]
    #[arg(long, default_value = "probabilistic")]
    draft_sampling: q36_model::executor::DraftSampling,

    #[cfg(feature = "gpu")]
    #[arg(long, default_value = "nvfp4")]
    mtp_kv: q36_model::executor::MtpKv,

    #[cfg(feature = "gpu")]
    #[arg(long)]
    no_die_attn: bool,

    #[cfg(feature = "gpu")]
    #[arg(long, default_value = "fp8")]
    kv_dtype: q36_model::executor::KvDtype,

    #[cfg(feature = "gpu")]
    #[arg(long, default_value = "fp8")]
    kv_format: q36_model::executor::KvFormat,
}

fn parse_u32_csv(s: &str) -> Result<Vec<u32>> {
    s.split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(|x| x.parse::<u32>().with_context(|| format!("invalid token id {x:?}")))
        .collect()
}

fn publish_bound_address(report_addr: &Path, host: &str, port: u16) -> Result<()> {
    let resolved_host = if host.is_empty() || host == "0.0.0.0" || host == "::" {
        "127.0.0.1".to_string()
    } else {
        host.to_string()
    };
    if let Some(parent) = report_addr.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp = PathBuf::from(format!("{}.tmp.{}", report_addr.display(), std::process::id()));
    {
        let mut f = std::fs::File::create(&tmp)?;
        if resolved_host.contains(':') && !resolved_host.starts_with('[') {
            writeln!(f, "[{resolved_host}]:{port}")?;
        } else {
            writeln!(f, "{resolved_host}:{port}")?;
        }
        f.flush()?;
    }
    std::fs::rename(&tmp, report_addr)?;
    Ok(())
}

#[cfg(feature = "gpu")]
fn default_host_cache_gib() -> f64 {
    const MAX_GIB: f64 = 192.0;
    let avail_kib = std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| {
        s.lines()
            .find_map(|l| l.strip_prefix("MemAvailable:"))
            .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<f64>().ok())
    });
    let gpus = std::fs::read_dir("/proc/driver/nvidia/gpus").map_or(1, |d| d.count().max(1));
    match avail_kib {
        Some(kib) => (kib / (1u64 << 20) as f64 * 0.5 / gpus as f64)
            .min(MAX_GIB)
            .floor(),
        None => 64.0,
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let args = Args::parse();
    let bind_addr = format!("{}:{}", args.host, args.port);

    let opts = ServerRuntimeOptions {
        session_limits: default_session_limits(),
        model_dir: args.model.clone(),
        tokenizer_dir: args.tokenizer_dir.clone(),
        served_model_name: args.served_model_name.clone(),
        max_seq_len: args.max_model_len,
    };

    let use_mock = args.mock || !cfg!(feature = "gpu");
    if !args.mock && !cfg!(feature = "gpu") {
        tracing::warn!(
            "q36-serve-grpc was built without `--features gpu`; defaulting to CPU --mock mode"
        );
    }

    let make_engine: Box<dyn FnOnce() -> Result<(Box<dyn EngineExec>, Scheduler)> + Send> =
        if use_mock {
            let mock_cfg = MockConfig {
                num_kv_pages: args.mock_kv_pages,
                num_spec: args.mock_num_spec,
                step_delay: Duration::from_millis(args.mock_step_ms),
                ..Default::default()
            };
            let script = args
                .mock_script_tokens
                .as_deref()
                .map(parse_u32_csv)
                .transpose()?;
            let filler = args
                .mock_filler_tokens
                .as_deref()
                .map(parse_u32_csv)
                .transpose()?;
            Box::new(move || {
                let chooser = match (script, filler) {
                    (Some(s), Some(f)) => scripted_chooser(s, f),
                    (Some(s), None) => scripted_chooser(s, vec![42]),
                    (None, Some(f)) => scripted_chooser(Vec::new(), f),
                    (None, None) => default_chooser(),
                };
                let exec = MockExec::new(mock_cfg, chooser);
                let sched = Scheduler::new(exec.cache_config(), SchedPolicy::default());
                Ok((Box::new(exec) as Box<dyn EngineExec>, sched))
            })
        } else {
            #[cfg(feature = "gpu")]
            {
                let model_dir = args
                    .model
                    .clone()
                    .context("--model is required in GPU mode")?;
                let max_step_tokens = args
                    .max_step_tokens
                    .unwrap_or(32768 - args.max_seqs.min(args.max_running));
                let host_cache_gib = args.host_cache_gib.unwrap_or_else(default_host_cache_gib);
                let autotune_cache = match args.autotune_cache.clone() {
                    Some(p) if p.as_os_str().is_empty() => None,
                    Some(p) => Some(p),
                    None => q36_model::executor::default_autotune_cache(),
                };
                let cfg = q36_model::executor::EngineConfig {
                    model_dir,
                    max_model_len: args.max_model_len as usize,
                    gpu_memory_utilization: args.gpu_memory_utilization,
                    max_seqs: args.max_seqs,
                    max_running: args.max_running,
                    max_step_tokens,
                    num_spec: args.num_spec,
                    host_cache_bytes: (host_cache_gib * (1u64 << 30) as f64) as usize,
                    cuda_graphs: !args.eager,
                    graph_precapture_max_b: args.graph_precapture_max_b,
                    graph_precapture_equal_max_b: args
                        .graph_precapture_equal_max_b
                        .unwrap_or(usize::MAX),
                    load_threads: args.load_threads,
                    ckpt_fraction: args.ckpt_fraction,
                    host_ckpt_fraction: args.host_ckpt_fraction,
                    draft_lm_head_mxfp8_max_m: 256,
                    draft_lm_head_fp4_max_m: 8,
                    target_lm_head: q36_model::executor::TargetHead::Bf16,
                    draft_vocab: 0,
                    draft_top_k: 8,
                    draft_shared_expert: true,
                    mtp_window: 0,
                    mtp_sink: 0,
                    mtp_window_first: false,
                    autotune: !args.no_autotune,
                    autotune_cache,
                    expert_quant: args.expert_quant,
                    expert_mxfp8_layers: Vec::new(),
                    mtp_expert_quant: args.mtp_expert_quant,
                    draft_sampling: args.draft_sampling,
                    mtp_kv: args.mtp_kv,
                    shared_fold_max_t: 12,
                    shared_fold_fp4: true,
                    side_gemm_max_ctas: 32,
                    expert_prefetch_min_t: 4,
                    weight_prefetch_min_t: 24,
                    weight_prefetch_max_t: 90,
                    die_attn: !args.no_die_attn,
                    die_attn_min_decoders: 24,
                    kv_dtype: args.kv_dtype,
                    kv_sim: None,
                    mixed_attn_fork: false,
                    overlap_prefill_tokens: 0,
                    kv_format: args.kv_format.clone(),
                    rk_scratch_pages: 4096,
                    rk_keep_pages: 0,
                    rk_win_per_ckpt: 6.0,
                    k8v4_scratch_pages: 8192,
                };
                let policy = SchedPolicy {
                    max_prefill_tokens: args.max_prefill_tokens.unwrap_or(max_step_tokens as u32),
                    ..Default::default()
                };
                Box::new(move || {
                    let exec = q36_serve_grpc::engine_loop::ModelExecutorAdapter::new(&cfg)?;
                    let sched = Scheduler::new(exec.cache_config(), policy);
                    Ok((Box::new(exec) as Box<dyn EngineExec>, sched))
                })
            }
            #[cfg(not(feature = "gpu"))]
            {
                bail!("GPU mode requested without `--features gpu`");
            }
        };

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(args.grpc_workers.max(1))
        .enable_all()
        .build()?;

    rt.block_on(async move {
        let server = start_server(&bind_addr, opts, make_engine, args.step_trace).await?;
        if let Err(e) = server.wait_ready().await {
            bail!("engine failed during startup: {e}");
        }
        if let Some(ref p) = args.report_addr {
            publish_bound_address(p, &args.host, server.addr.port())?;
        }
        tracing::info!("q36-serve-grpc ready at {}", server.addr);

        // Wait for SIGINT or SIGTERM and drain cleanly.
        #[cfg(unix)]
        {
            let mut sigterm =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
            tokio::select! {
                _ = tokio::signal::ctrl_c() => tracing::info!("received SIGINT, shutting down"),
                _ = sigterm.recv() => tracing::info!("received SIGTERM, shutting down"),
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }

        server.stop().await;
        Ok(())
    })
}
