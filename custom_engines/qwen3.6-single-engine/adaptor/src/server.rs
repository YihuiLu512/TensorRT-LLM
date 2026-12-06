// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! High-level `Q36ServeEngineServer` wiring `SessionService`, `ControlService`, `BlobService`,
//! standard `grpc.health.v1.Health`, `TCP_NODELAY`, and 64 MiB message limits.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use q36_sched::Scheduler;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tonic::transport::server::TcpIncoming;
use tonic::transport::Server;

use crate::control::{BlobServiceImpl, ControlServiceImpl};
use crate::engine_loop::{self, EngineExec, EngineOutput};
use crate::pb::blob_service_server::BlobServiceServer;
use crate::pb::control_service_server::ControlServiceServer;
use crate::pb::session_service_server::SessionServiceServer;
use crate::session::{
    run_engine_router, CoreState, ServerRuntimeOptions, SessionServiceImpl, HEALTH_SERVICES,
};
use crate::MAX_GRPC_MESSAGE_BYTES;

pub struct RunningServer {
    pub addr: SocketAddr,
    pub state: Arc<CoreState>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    server_task: tokio::task::JoinHandle<Result<()>>,
    router_task: tokio::task::JoinHandle<()>,
    engine_thread: Option<std::thread::JoinHandle<()>>,
}

impl RunningServer {
    pub async fn wait_ready(&self) -> Result<(), String> {
        self.state.wait_ready().await
    }

    pub async fn stop(mut self) {
        self.state.shutdown().await;
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        let _ = self.server_task.await;
        self.router_task.abort();
        let _ = self.router_task.await;
        if let Some(jh) = self.engine_thread.take() {
            let _ = tokio::task::spawn_blocking(move || {
                let _ = jh.join();
            })
            .await;
        }
    }
}

/// Starts the `trtllm.engine.v1` gRPC server bound to `bind_addr` (supports port `0` for tests).
pub async fn start_server<F>(
    bind_addr: &str,
    opts: ServerRuntimeOptions,
    make_engine: F,
    step_trace: Option<PathBuf>,
) -> Result<RunningServer>
where
    F: FnOnce() -> Result<(Box<dyn EngineExec>, Scheduler)> + Send + 'static,
{
    let listener = TcpListener::bind(bind_addr)
        .await
        .with_context(|| format!("bind gRPC listener on {bind_addr}"))?;
    let addr = listener.local_addr()?;

    let (health_reporter, health_service) = tonic_health::server::health_reporter();
    for svc in HEALTH_SERVICES {
        let st = if svc == "liveness" {
            tonic_health::ServingStatus::Serving
        } else {
            tonic_health::ServingStatus::NotServing
        };
        health_reporter.set_service_status(svc, st).await;
    }

    let (out_tx, out_rx) = mpsc::unbounded_channel::<EngineOutput>();
    let (engine_handle, engine_thread) = engine_loop::spawn(make_engine, out_tx, step_trace);
    let state = CoreState::new(engine_handle, opts, health_reporter);

    let router_task = tokio::spawn(run_engine_router(state.clone(), out_rx));

    let session_svc = SessionServiceServer::new(SessionServiceImpl {
        state: state.clone(),
    })
    .max_decoding_message_size(MAX_GRPC_MESSAGE_BYTES)
    .max_encoding_message_size(MAX_GRPC_MESSAGE_BYTES);

    let control_svc = ControlServiceServer::new(ControlServiceImpl {
        state: state.clone(),
    })
    .max_decoding_message_size(MAX_GRPC_MESSAGE_BYTES)
    .max_encoding_message_size(MAX_GRPC_MESSAGE_BYTES);

    let blob_svc = BlobServiceServer::new(BlobServiceImpl)
        .max_decoding_message_size(MAX_GRPC_MESSAGE_BYTES)
        .max_encoding_message_size(MAX_GRPC_MESSAGE_BYTES);

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    // Explicitly enable TCP_NODELAY on every accepted socket (avoids ~40 ms delayed ACK on small frames).
    let incoming = TcpIncoming::from(listener).with_nodelay(Some(true));

    // Enlarge HTTP/2 stream & connection flow-control windows (default 64 KiB stalls bursts of
    // B=512/1024 columnar frames behind WINDOW_UPDATE round-trips).
    let server_task = tokio::spawn(async move {
        Server::builder()
            .http2_adaptive_window(Some(true))
            .initial_stream_window_size(Some(4 * 1024 * 1024))
            .initial_connection_window_size(Some(16 * 1024 * 1024))
            .add_service(health_service)
            .add_service(session_svc)
            .add_service(control_svc)
            .add_service(blob_svc)
            .serve_with_incoming_shutdown(incoming, async {
                let _ = shutdown_rx.await;
            })
            .await
            .context("tonic gRPC server error")
    });

    tracing::info!("q36-serve-grpc listening on {addr}");

    Ok(RunningServer {
        addr,
        state,
        shutdown_tx: Some(shutdown_tx),
        server_task,
        router_task,
        engine_thread: Some(engine_thread),
    })
}
