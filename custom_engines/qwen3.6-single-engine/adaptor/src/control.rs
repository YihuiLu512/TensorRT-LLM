// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `ControlService` (GetInfo, async Health(probe=true), GetLoad, GetKvCapacity, GetIterationStats,
//! plus `UNIMPLEMENTED` for unsupported RPCs) and `BlobService` (`UNIMPLEMENTED`).

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use futures_util::Stream;
use q36_sched::{Request as EngineRequest, SamplingParams as EngineSampling};
use tokio::sync::oneshot;
use tonic::{Request, Response, Status, Streaming};

use crate::pb;
use crate::session::{wall_now_ns, CoreState};
use crate::{ENGINE_NAME, PROTOCOL_MAJOR, PROTOCOL_MINOR};

#[derive(Clone)]
pub struct ControlServiceImpl {
    pub state: Arc<CoreState>,
}

fn unimplemented_rpc(rpc: &str) -> Status {
    Status::unimplemented(format!(
        "ControlService.{rpc} is not supported by {ENGINE_NAME}"
    ))
}

#[tonic::async_trait]
impl pb::control_service_server::ControlService for ControlServiceImpl {
    type SubscribeKvEventsStream =
        Pin<Box<dyn Stream<Item = Result<pb::KvEventBatch, Status>> + Send + 'static>>;

    async fn get_info(
        &self,
        _request: Request<pb::GetInfoRequest>,
    ) -> Result<Response<pb::GetInfoResponse>, Status> {
        let (caps, host_build, load_ms) = {
            let g = self.state.mu.lock().unwrap();
            let (hb, lm) = g
                .static_info
                .as_ref()
                .map(|i| (i.host_build.clone(), i.model_load_ms))
                .unwrap_or_else(|| {
                    (
                        format!("q36-serve-grpc-rust-{}", env!("CARGO_PKG_VERSION")),
                        0.0,
                    )
                });
            (g.caps.clone(), hb, lm)
        };
        let mut startup_metrics_ms = HashMap::new();
        if load_ms > 0.0 {
            startup_metrics_ms.insert("model_load_ms".to_string(), load_ms);
        }
        Ok(Response::new(pb::GetInfoResponse {
            capabilities: Some((*caps).clone()),
            server: Some(pb::ServerRuntimeInfo {
                version: Some(pb::ProtocolVersion {
                    major: PROTOCOL_MAJOR,
                    minor: PROTOCOL_MINOR,
                }),
                host_build,
                started_at_unix_ms: self.state.started_at_unix_ms,
                host_clock_ns: self.state.mono_ns(),
                startup_metrics_ms,
            }),
            diag: None,
        }))
    }

    async fn health(
        &self,
        request: Request<pb::HealthRequest>,
    ) -> Result<Response<pb::HealthResponse>, Status> {
        let probe = request.into_inner().probe;
        let (hs, fatal, stopping) = {
            let g = self.state.mu.lock().unwrap();
            (g.health, g.fatal_reason.clone(), g.stopping)
        };

        let engine_ok = matches!(hs, pb::HealthState::Serving | pb::HealthState::Degraded);
        let mut checks = vec![
            pb::HealthCheckItem {
                name: "executor_loop".to_string(),
                ok: engine_ok,
                message: if engine_ok {
                    "ok".to_string()
                } else if !fatal.is_empty() {
                    fatal
                } else {
                    "not serving".to_string()
                },
            },
            pb::HealthCheckItem {
                name: "adapter".to_string(),
                ok: hs != pb::HealthState::Dead,
                message: if hs != pb::HealthState::Dead {
                    "ok".to_string()
                } else {
                    "engine dead".to_string()
                },
            },
        ];

        if !probe || !engine_ok {
            return Ok(Response::new(pb::HealthResponse {
                state: hs as i32,
                checks,
                active_handoffs: 0,
            }));
        }

        if stopping {
            checks.push(pb::HealthCheckItem {
                name: "inference_probe".to_string(),
                ok: false,
                message: "server shutting down".to_string(),
            });
            return Ok(Response::new(pb::HealthResponse {
                state: pb::HealthState::Degraded as i32,
                checks,
                active_handoffs: 0,
            }));
        }

        // Async 1-token inference probe (never blocks any tokio worker thread).
        let pid = self.state.engine.alloc_engine_id();
        let (tx, rx) = oneshot::channel();
        {
            let mut g = self.state.mu.lock().unwrap();
            g.pending_probes.insert(pid, tx);
        }

        let probe_req = EngineRequest {
            id: pid,
            prompt: vec![1],
            max_tokens: 1,
            sampling: EngineSampling {
                temperature: 0.0,
                top_k: -1,
                top_p: 1.0,
                presence_penalty: 0.0,
                repetition_penalty: 1.0,
                seed: Some(0),
            },
            stop_token_ids: Vec::new(),
            ignore_eos: true,
            block_hashes: Vec::new(),
        };

        let (probe_ok, probe_msg) = if let Err(e) = self.state.engine.submit_with_id(probe_req, pid)
        {
            self.state.mu.lock().unwrap().pending_probes.remove(&pid);
            (false, e)
        } else {
            match tokio::time::timeout(Duration::from_secs(30), rx).await {
                Ok(Ok(Ok(()))) => (true, "ok".to_string()),
                Ok(Ok(Err(msg))) => (false, msg),
                Ok(Err(_)) => (false, "probe channel closed".to_string()),
                Err(_) => {
                    self.state.mu.lock().unwrap().pending_probes.remove(&pid);
                    self.state.engine.abort(pid);
                    (false, "health probe timed out".to_string())
                }
            }
        };

        checks.push(pb::HealthCheckItem {
            name: "inference_probe".to_string(),
            ok: probe_ok,
            message: probe_msg,
        });
        let final_state = if !probe_ok && hs == pb::HealthState::Serving {
            pb::HealthState::Degraded
        } else {
            hs
        };
        Ok(Response::new(pb::HealthResponse {
            state: final_state as i32,
            checks,
            active_handoffs: 0,
        }))
    }

    async fn get_load(
        &self,
        _request: Request<pb::GetLoadRequest>,
    ) -> Result<Response<pb::LoadInfo>, Status> {
        let inflight_handles: u32 = {
            let g = self.state.mu.lock().unwrap();
            g.sessions
                .values()
                .map(|s| s.inner.lock().unwrap().inflight.len() as u32)
                .sum()
        };
        let snap = self.state.engine.stats_snapshot();
        let m = &snap.sched;
        let kv_total = m.kv_pages_total;
        let kv_free = m.kv_pages_free.saturating_add(m.kv_pages_cached);
        let kv_used = kv_total.saturating_sub(kv_free);
        let host_total = self
            .state
            .engine
            .cache_config()
            .map_or(0, |c| c.num_host_kv_pages);

        let (running, queued, running_tokens, ctx_bs, dec_bs) = if inflight_handles == 0 {
            (0, 0, 0, 0, 0)
        } else {
            (
                m.running,
                m.waiting,
                (snap.last_ctx_tokens + snap.last_gen_tokens) as u64,
                snap.last_ctx_requests,
                snap.last_gen_requests,
            )
        };

        Ok(Response::new(pb::LoadInfo {
            running_requests: running,
            queued_requests: queued,
            inflight_handles,
            kv_blocks_used: kv_used,
            kv_blocks_total: kv_total,
            kv_blocks_host_used: m.host_kv_pages_used,
            kv_blocks_host_total: host_total,
            running_tokens,
            waiting_tokens: 0,
            prefill_batch_size: ctx_bs,
            decode_batch_size: dec_bs,
            disagg: Some(pb::DisaggLoadInfo {
                accepted_aggregated: self.state.accepted_aggregated.load(Ordering::Relaxed),
                ..Default::default()
            }),
            per_dp_rank: Vec::new(),
            dropped_rows: self.state.dropped_rows.load(Ordering::Relaxed),
            sampled_at_unix_nanos: Some(if snap.sampled_at_unix_ns > 0 {
                snap.sampled_at_unix_ns
            } else {
                wall_now_ns()
            }),
        }))
    }

    async fn get_kv_capacity(
        &self,
        _request: Request<pb::GetKvCapacityRequest>,
    ) -> Result<Response<pb::KvCapacityResponse>, Status> {
        let (max_blocks, tpb, host_blocks) = {
            let g = self.state.mu.lock().unwrap();
            if let Some(info) = &g.static_info {
                (info.total_blocks, info.tokens_per_block, info.host_blocks)
            } else if let Some(cfg) = self.state.engine.cache_config() {
                (cfg.num_kv_pages, cfg.page_size, cfg.num_host_kv_pages)
            } else {
                (0, crate::MODEL_PAGE_TOKENS, 0)
            }
        };
        Ok(Response::new(pb::KvCapacityResponse {
            max_blocks,
            tokens_per_block: tpb,
            max_tokens: (max_blocks as u64).saturating_mul(tpb as u64),
            host_blocks,
        }))
    }

    async fn get_iteration_stats(
        &self,
        request: Request<pb::GetIterationStatsRequest>,
    ) -> Result<Response<pb::GetIterationStatsResponse>, Status> {
        let req = request.into_inner();
        let (raws, info_opt) = {
            let g = self.state.mu.lock().unwrap();
            let mut raws = Vec::new();
            for item in &g.iter_stats_ring {
                if let Some(since) = req.since_iter {
                    if item.iter <= since {
                        continue;
                    }
                }
                raws.push(item.clone());
                if req.max_count > 0 && raws.len() as u32 >= req.max_count {
                    break;
                }
            }
            (raws, g.static_info.clone())
        };
        let stats = if let Some(info) = info_opt {
            raws.iter().map(|r| r.to_proto(&info)).collect()
        } else {
            Vec::new()
        };
        Ok(Response::new(pb::GetIterationStatsResponse { stats }))
    }

    async fn subscribe_kv_events(
        &self,
        _request: Request<pb::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        Err(unimplemented_rpc("SubscribeKvEvents"))
    }

    async fn get_kv_events(
        &self,
        _request: Request<pb::GetKvEventsRequest>,
    ) -> Result<Response<pb::KvEventBatch>, Status> {
        Err(unimplemented_rpc("GetKvEvents"))
    }

    async fn release_handoffs(
        &self,
        _request: Request<pb::ReleaseHandoffsRequest>,
    ) -> Result<Response<pb::ReleaseHandoffsResponse>, Status> {
        Err(unimplemented_rpc("ReleaseHandoffs"))
    }

    async fn get_transceiver_state(
        &self,
        _request: Request<pb::GetTransceiverStateRequest>,
    ) -> Result<Response<pb::GetTransceiverStateResponse>, Status> {
        Err(unimplemented_rpc("GetTransceiverState"))
    }

    async fn lora_load(
        &self,
        _request: Request<pb::LoraLoadRequest>,
    ) -> Result<Response<pb::LoraLoadResponse>, Status> {
        Err(unimplemented_rpc("LoraLoad"))
    }

    async fn lora_unload(
        &self,
        _request: Request<pb::LoraUnloadRequest>,
    ) -> Result<Response<pb::LoraUnloadResponse>, Status> {
        Err(unimplemented_rpc("LoraUnload"))
    }

    async fn lora_list(
        &self,
        _request: Request<pb::LoraListRequest>,
    ) -> Result<Response<pb::LoraListResponse>, Status> {
        Err(unimplemented_rpc("LoraList"))
    }

    async fn admin(
        &self,
        _request: Request<pb::AdminRequest>,
    ) -> Result<Response<pb::AdminResponse>, Status> {
        Err(unimplemented_rpc("Admin"))
    }
}

#[derive(Clone, Default)]
pub struct BlobServiceImpl;

#[tonic::async_trait]
impl pb::blob_service_server::BlobService for BlobServiceImpl {
    type FetchBlobStream =
        Pin<Box<dyn Stream<Item = Result<pb::BlobChunk, Status>> + Send + 'static>>;

    async fn fetch_blob(
        &self,
        _request: Request<pb::FetchBlobRequest>,
    ) -> Result<Response<Self::FetchBlobStream>, Status> {
        Err(Status::unimplemented(format!(
            "BlobService is not supported by {ENGINE_NAME}"
        )))
    }

    async fn upload_blob(
        &self,
        _request: Request<Streaming<pb::UploadBlobRequest>>,
    ) -> Result<Response<pb::UploadBlobResponse>, Status> {
        Err(Status::unimplemented(format!(
            "BlobService is not supported by {ENGINE_NAME}"
        )))
    }

    async fn release_blobs(
        &self,
        _request: Request<pb::ReleaseBlobsRequest>,
    ) -> Result<Response<pb::ReleaseBlobsResponse>, Status> {
        Err(Status::unimplemented(format!(
            "BlobService is not supported by {ENGINE_NAME}"
        )))
    }
}
