// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure-CPU integration tests for the `q36-serve-grpc` `trtllm.engine.v1` (v1.1) adaptor.
//! Exercises real `tonic` HTTP/2 transport + real `q36-sched::Scheduler` + `MockExec` (zero GPU).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use q36_sched::{SchedPolicy, Scheduler};
use q36_serve_grpc::capabilities::default_session_limits;
use q36_serve_grpc::engine_loop::EngineExec;
use q36_serve_grpc::frame::{NO_STOP_INDEX, ROW_FLAG_FIRST_ROW, ROW_FLAG_REQUEST_DONE, ROW_FLAG_SEQ_FINAL};
use q36_serve_grpc::mock::{scripted_chooser, MockConfig, MockExec};
use q36_serve_grpc::pb;
use q36_serve_grpc::pb::blob_service_client::BlobServiceClient;
use q36_serve_grpc::pb::control_service_client::ControlServiceClient;
use q36_serve_grpc::pb::session_service_client::SessionServiceClient;
use q36_serve_grpc::server::{start_server, RunningServer};
use q36_serve_grpc::session::ServerRuntimeOptions;
use q36_serve_grpc::{ENGINE_NAME, MODEL_EOS_IM_END, PROTOCOL_MAJOR, PROTOCOL_MINOR};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::transport::{Channel, Endpoint};
use tonic_health::pb::health_client::HealthClient;
use tonic_health::pb::HealthCheckRequest;

struct DecodedRow {
    handle: u64,
    tokens: Vec<i32>,
    finish: u8,
    flags: u16,
    stop_index: i32,
    decoding_iter: u32,
    cached_tokens: u32,
    extra: Option<pb::RowExtra>,
}

fn decode_frame(f: &pb::Frame) -> Vec<DecodedRow> {
    let n = f.n_rows as usize;
    assert_eq!(f.handle.len(), n * 8);
    assert_eq!(f.finish.len(), n);
    assert_eq!(f.row_flags.len(), n * 2);
    if n == 0 {
        return Vec::new();
    }
    assert_eq!(f.token_offsets.len(), (n + 1) * 4);
    let read_u32 = |buf: &[u8], i: usize| -> u32 {
        u32::from_le_bytes(buf[i * 4..(i + 1) * 4].try_into().unwrap())
    };
    let read_i32 = |buf: &[u8], i: usize| -> i32 {
        i32::from_le_bytes(buf[i * 4..(i + 1) * 4].try_into().unwrap())
    };
    let read_u64 = |buf: &[u8], i: usize| -> u64 {
        u64::from_le_bytes(buf[i * 8..(i + 1) * 8].try_into().unwrap())
    };
    let read_u16 = |buf: &[u8], i: usize| -> u16 {
        u16::from_le_bytes(buf[i * 2..(i + 1) * 2].try_into().unwrap())
    };

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let handle = read_u64(&f.handle, i);
        let t0 = read_u32(&f.token_offsets, i) as usize;
        let t1 = read_u32(&f.token_offsets, i + 1) as usize;
        let mut tokens = Vec::with_capacity(t1 - t0);
        for j in t0..t1 {
            tokens.push(read_i32(&f.tokens, j));
        }
        let finish = f.finish[i];
        let flags = read_u16(&f.row_flags, i);
        let stop_index = if f.stop_index.is_empty() {
            NO_STOP_INDEX
        } else {
            read_i32(&f.stop_index, i)
        };
        let decoding_iter = if f.decoding_iter.is_empty() {
            0
        } else {
            read_u32(&f.decoding_iter, i)
        };
        let cached_tokens = if f.cached_tokens.is_empty() {
            0
        } else {
            read_u32(&f.cached_tokens, i)
        };
        let extra = if f.extra_index.is_empty() {
            None
        } else {
            let eidx = read_u32(&f.extra_index, i);
            if eidx == 0xFFFF_FFFF {
                None
            } else {
                Some(f.extras[eidx as usize].clone())
            }
        };
        out.push(DecodedRow {
            handle,
            tokens,
            finish,
            flags,
            stop_index,
            decoding_iter,
            cached_tokens,
            extra,
        });
    }
    out
}

fn make_req(handle: u64, prompt: Vec<i32>, max_tokens: u32, streaming: bool) -> pb::Request {
    pb::Request {
        handle: Some(handle),
        request_id: format!("req-{handle}"),
        prompt_tokens: prompt,
        streaming,
        stop: Some(pb::StopParams {
            max_tokens: Some(max_tokens),
            end_id: Some(MODEL_EOS_IM_END),
            ..Default::default()
        }),
        ..Default::default()
    }
}

async fn spawn_mock_server(
    script: Vec<u32>,
    filler: Vec<u32>,
    cfg: MockConfig,
    opts: ServerRuntimeOptions,
    fail_trigger: Option<Arc<AtomicBool>>,
) -> (RunningServer, Channel) {
    let server = start_server(
        "127.0.0.1:0",
        opts,
        move || {
            let mut exec = MockExec::new(cfg, scripted_chooser(script, filler));
            if let Some(flag) = fail_trigger {
                exec = exec.with_fail_trigger(flag);
            }
            let sched = Scheduler::new(exec.cache_config(), SchedPolicy::default());
            Ok((Box::new(exec) as Box<dyn EngineExec>, sched))
        },
        None,
    )
    .await
    .expect("start_server");
    server.wait_ready().await.expect("wait_ready");
    let ep = Endpoint::from_shared(format!("http://{}", server.addr)).unwrap();
    let mut channel = None;
    for _ in 0..50 {
        if let Ok(ch) = ep.connect().await {
            channel = Some(ch);
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let channel = channel.expect("connect to q36-serve-grpc");
    (server, channel)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_health_control_and_capabilities() {
    let cfg = MockConfig {
        num_kv_pages: 512,
        num_spec: 4,
        ..Default::default()
    };
    let (server, ch) = spawn_mock_server(
        vec![10, 20, 30],
        vec![40],
        cfg,
        ServerRuntimeOptions {
            max_seq_len: 8192,
            ..Default::default()
        },
        None,
    )
    .await;

    // 1. Standard grpc.health.v1.Health for "", liveness, readiness, inference
    let mut hc = HealthClient::new(ch.clone());
    for svc in ["", "liveness", "readiness", "inference"] {
        let resp = hc
            .check(HealthCheckRequest {
                service: svc.to_string(),
            })
            .await
            .unwrap()
            .into_inner();
        assert_eq!(resp.status, tonic_health::pb::health_check_response::ServingStatus::Serving as i32);
    }

    // 2. ControlService.GetInfo
    let mut ctl = ControlServiceClient::new(ch.clone());
    let info = ctl.get_info(pb::GetInfoRequest {}).await.unwrap().into_inner();
    let srv = info.server.unwrap();
    assert_eq!(srv.version.unwrap().major, PROTOCOL_MAJOR);
    let caps = info.capabilities.unwrap();
    let model = caps.model.unwrap();
    assert_eq!(model.engine_name, ENGINE_NAME);
    assert_eq!(model.max_seq_len, 8192);
    assert!(model.chunked_prefill);

    // CAP-03 native sampling domains
    let sc = caps.sampling.unwrap();
    assert_eq!(sc.max_num_sequences, 1);
    assert_eq!(sc.seed_scope, pb::SeedScope::PerRequest as i32);
    assert_eq!(sc.presence_penalty.unwrap().kind, pb::ParamDomainKind::Range as i32);
    assert_eq!(sc.repetition_penalty.unwrap().kind, pb::ParamDomainKind::Range as i32);
    assert_eq!(sc.frequency_penalty.unwrap().kind, pb::ParamDomainKind::NoEffectOnly as i32);
    assert_eq!(sc.min_p.unwrap().kind, pb::ParamDomainKind::NoEffectOnly as i32);

    // CAP-06 logprobs: max_top_k must be None (unset)
    let lp = caps.logprobs.unwrap();
    assert!(lp.max_top_k.is_none());
    assert!(lp.modes.is_empty());

    // CAP-14 & CAP-21
    let kv = caps.kv.unwrap();
    assert_eq!(kv.tokens_per_block, 128);
    assert_eq!(kv.total_blocks, 512);
    assert!(kv.block_reuse);
    let spec = caps.spec.unwrap();
    assert_eq!(spec.mode, pb::SpeculativeMode::OneModel as i32);
    assert_eq!(spec.max_draft_len, 4);

    // 3. ControlService.Health(probe=true)
    let h = ctl
        .health(pb::HealthRequest { probe: true })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(h.state, pb::HealthState::Serving as i32);
    assert!(h.checks.iter().any(|c| c.name == "inference_probe" && c.ok));

    // 4. ControlService.GetKvCapacity & GetLoad & GetIterationStats
    let cap = ctl
        .get_kv_capacity(pb::GetKvCapacityRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(cap.max_blocks, 512);
    assert_eq!(cap.tokens_per_block, 128);
    assert_eq!(cap.max_tokens, 512 * 128);

    let load = ctl.get_load(pb::GetLoadRequest {}).await.unwrap().into_inner();
    assert_eq!(load.kv_blocks_total, 512);

    let is = ctl
        .get_iteration_stats(pb::GetIterationStatsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert!(!is.stats.is_empty());

    // 5. Unsupported RPCs return UNIMPLEMENTED
    let err = ctl.lora_list(pb::LoraListRequest {}).await.unwrap_err();
    assert_eq!(err.code(), tonic::Code::Unimplemented);
    let admin = caps.admin.unwrap();
    assert!(!admin.memory_report);
    let aerr = ctl
        .admin(pb::AdminRequest {
            command: Some(pb::admin_request::Command::GetMemoryReport(
                pb::GetMemoryReportCommand {},
            )),
        })
        .await
        .unwrap_err();
    assert_eq!(aerr.code(), tonic::Code::Unimplemented);
    let mut blob = BlobServiceClient::new(ch.clone());
    let berr = blob
        .release_blobs(pb::ReleaseBlobsRequest::default())
        .await
        .unwrap_err();
    assert_eq!(berr.code(), tonic::Code::Unimplemented);

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_session_handshake_validation_and_stop_semantics() {
    let cfg = MockConfig {
        num_kv_pages: 64,
        step_delay: Duration::from_millis(1),
        ..Default::default()
    };
    // Script: [11, 22, 33, 44, MODEL_EOS_IM_END, 55]
    let (server, ch) = spawn_mock_server(
        vec![11, 22, 33, 44, MODEL_EOS_IM_END as u32, 55],
        vec![99],
        cfg,
        ServerRuntimeOptions {
            max_seq_len: 8192,
            ..Default::default()
        },
        None,
    )
    .await;

    // 1. Handshake version mismatch -> FAILED_PRECONDITION
    {
        let mut sc = SessionServiceClient::new(ch.clone());
        let (tx, rx) = mpsc::channel(4);
        tx.send(pb::ClientMessage {
            payload: Some(pb::client_message::Payload::Open(pb::SessionOpen {
                version: Some(pb::ProtocolVersion { major: 2, minor: 0 }),
                frontend_label: "bad-ver".into(),
                want: None,
            })),
        })
        .await
        .unwrap();
        let mut stream = sc.stream(ReceiverStream::new(rx)).await.unwrap().into_inner();
        let err = stream.message().await.unwrap_err();
        assert_eq!(err.code(), tonic::Code::FailedPrecondition);
    }

    // 2. Normal session: SubmitBatch with mixed valid & invalid requests + O1 SubmitAck ordering
    let mut sc = SessionServiceClient::new(ch.clone());
    let (tx, rx) = mpsc::channel(32);
    tx.send(pb::ClientMessage {
        payload: Some(pb::client_message::Payload::Open(pb::SessionOpen {
            version: Some(pb::ProtocolVersion {
                major: PROTOCOL_MAJOR,
                minor: PROTOCOL_MINOR,
            }),
            frontend_label: "test-client".into(),
            want: Some(pb::SessionPreferences {
                want_iteration_stats: true,
                ..Default::default()
            }),
        })),
    })
    .await
    .unwrap();
    let mut stream = sc.stream(ReceiverStream::new(rx)).await.unwrap().into_inner();
    let first = stream.message().await.unwrap().unwrap();
    assert!(matches!(
        first.payload,
        Some(pb::server_message::Payload::Accepted(_))
    ));

    // Request 1: streaming, stops at END_ID -> [11, 22, 33, 44, EOS]
    let mut r1 = make_req(1, vec![1, 2, 3, 4], 16, true);
    r1.sampling = Some(pb::SamplingParams {
        temperature: Some(0.7),
        top_k: Some(0), // 0 = no limit (must be accepted and mapped to q36 -1)
        top_p: Some(0.95),
        presence_penalty: Some(0.5),
        repetition_penalty: Some(1.1),
        seed: Some(12345),
        ..Default::default()
    });
    r1.output = Some(pb::OutputOptions {
        metrics: Some(pb::MetricsRequest {
            perf: true,
            decoding_stats: true,
            time_breakdown: false,
        }),
        ..Default::default()
    });

    // Request 2: non-streaming, multi-token stop sequence [22, 33] -> single row [11, 22, 33], STOP_SEQUENCE idx=0
    let mut r2 = make_req(2, vec![5, 6, 7], 16, false);
    r2.stop.as_mut().unwrap().sequences.push(pb::TokenSeq {
        tokens: vec![22, 33],
    });

    // Request 3: unsupported output.logprobs -> rejected UNSUPPORTED
    let mut r3 = make_req(3, vec![1, 2], 4, true);
    r3.output = Some(pb::OutputOptions {
        logprobs: Some(5),
        ..Default::default()
    });

    // Request 4: disaggregated PHASE_CONTEXT_ONLY -> rejected DISAGG_UNAVAILABLE
    let mut r4 = make_req(4, vec![1, 2], 4, true);
    r4.phase = pb::Phase::ContextOnly as i32;

    // Request 5: prompt exceeds KV pool (num_kv_pages=64, watermark=16 => max ~48*128=6144 tokens) -> CONTEXT_TOO_LONG
    let r5 = make_req(5, vec![1; 7000], 4, true);

    // Request 6: ignore_eos=true, max_tokens=6 -> [11, 22, 33, 44, EOS, 55], LENGTH
    let mut r6 = make_req(6, vec![8, 9], 6, false);
    r6.stop.as_mut().unwrap().ignore_eos = true;

    tx.send(pb::ClientMessage {
        payload: Some(pb::client_message::Payload::SubmitBatch(pb::SubmitBatch {
            requests: vec![r1, r2, r3, r4, r5, r6],
            consumed_frame_seq: 0,
        })),
    })
    .await
    .unwrap();

    let mut saw_ack = false;
    let mut r1_tokens: Vec<i32> = Vec::new();
    let mut r1_done = false;
    let mut r1_finish = 0u8;
    let mut r2_rows = 0usize;
    let mut r2_done = false;
    let mut r6_done = false;

    while !(r1_done && r2_done && r6_done) {
        let msg = tokio::time::timeout(Duration::from_secs(5), stream.message())
            .await
            .expect("timeout waiting for frame")
            .unwrap()
            .unwrap();
        match msg.payload.unwrap() {
            pb::server_message::Payload::SubmitAck(ack) => {
                assert!(!saw_ack);
                saw_ack = true;
                assert_eq!(ack.batch_seq, 1);
                assert_eq!(ack.rejected.len(), 3);
                assert_eq!(ack.rejected[0].handle, 3);
                assert_eq!(
                    ack.rejected[0].error.as_ref().unwrap().code,
                    pb::ErrorCode::Unsupported as i32
                );
                assert_eq!(ack.rejected[1].handle, 4);
                assert_eq!(
                    ack.rejected[1].error.as_ref().unwrap().code,
                    pb::ErrorCode::DisaggUnavailable as i32
                );
                assert_eq!(ack.rejected[2].handle, 5);
                assert_eq!(
                    ack.rejected[2].error.as_ref().unwrap().code,
                    pb::ErrorCode::ContextTooLong as i32
                );
            }
            pb::server_message::Payload::Frame(frame) => {
                for ack in &frame.acks {
                    saw_ack = true;
                    assert_eq!(ack.batch_seq, 1);
                    assert_eq!(ack.rejected.len(), 3);
                }
                assert!(saw_ack, "O1 violated: Frame arrived before SubmitAck");
                for row in decode_frame(&frame) {
                    match row.handle {
                        1 => {
                            r1_tokens.extend(&row.tokens);
                            if (row.flags & ROW_FLAG_REQUEST_DONE) != 0 {
                                r1_done = true;
                                r1_finish = row.finish;
                                let fi = row.extra.unwrap().final_info.unwrap();
                                assert!(fi.timing.is_some());
                                assert_eq!(fi.usage.unwrap().completion_tokens, 5);
                                assert!(row.decoding_iter > 0);
                            }
                        }
                        2 => {
                            r2_rows += 1;
                            assert_ne!(row.flags & ROW_FLAG_FIRST_ROW, 0);
                            assert_ne!(row.flags & ROW_FLAG_SEQ_FINAL, 0);
                            assert_ne!(row.flags & ROW_FLAG_REQUEST_DONE, 0);
                            assert_eq!(row.tokens, vec![11, 22, 33]);
                            assert_eq!(row.finish, pb::FinishReason::StopSequence as u8);
                            assert_eq!(row.stop_index, 0);
                            r2_done = true;
                        }
                        6 => {
                            assert_eq!(row.tokens, vec![11, 22, 33, 44, MODEL_EOS_IM_END, 55]);
                            assert_eq!(row.finish, pb::FinishReason::Length as u8);
                            r6_done = true;
                        }
                        other => panic!("unexpected handle {other}"),
                    }
                }
                // Acknowledge progress
                tx.send(pb::ClientMessage {
                    payload: Some(pb::client_message::Payload::Progress(pb::Progress {
                        consumed_frame_seq: frame.frame_seq,
                    })),
                })
                .await
                .unwrap();
            }
            pb::server_message::Payload::IterationStats(_) => {}
            other => panic!("unexpected server message: {other:?}"),
        }
    }

    assert_eq!(r1_tokens, vec![11, 22, 33, 44, MODEL_EOS_IM_END]);
    assert_eq!(r1_finish, pb::FinishReason::EndId as u8);
    assert_eq!(r2_rows, 1);

    drop(tx);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_cancel_prefix_cache_and_engine_dead() {
    let fail_flag = Arc::new(AtomicBool::new(false));
    let cfg = MockConfig {
        num_kv_pages: 256,
        step_delay: Duration::from_millis(5),
        ..Default::default()
    };
    let (server, ch) = spawn_mock_server(
        Vec::new(),
        vec![77, 88],
        cfg,
        ServerRuntimeOptions {
            max_seq_len: 8192,
            session_limits: default_session_limits(),
            ..Default::default()
        },
        Some(fail_flag.clone()),
    )
    .await;

    let mut sc = SessionServiceClient::new(ch.clone());
    let (tx, rx) = mpsc::channel(32);
    tx.send(pb::ClientMessage {
        payload: Some(pb::client_message::Payload::Open(pb::SessionOpen {
            version: Some(pb::ProtocolVersion {
                major: PROTOCOL_MAJOR,
                minor: PROTOCOL_MINOR,
            }),
            frontend_label: "cancel-test".into(),
            want: None,
        })),
    })
    .await
    .unwrap();
    let mut stream = sc.stream(ReceiverStream::new(rx)).await.unwrap().into_inner();
    let _accepted = stream.message().await.unwrap().unwrap();

    // 1. Submit long streaming request and cancel it mid-flight -> FINISH_REASON_CANCELLED
    let r_cancel = make_req(10, (1..=300).collect(), 1000, true);
    tx.send(pb::ClientMessage {
        payload: Some(pb::client_message::Payload::SubmitBatch(pb::SubmitBatch {
            requests: vec![r_cancel],
            consumed_frame_seq: 0,
        })),
    })
    .await
    .unwrap();

    // Wait for first output row, then send CancelBatch
    let mut cancelled_sent = false;
    let mut cancel_confirmed = false;
    while !cancel_confirmed {
        let msg = tokio::time::timeout(Duration::from_secs(5), stream.message())
            .await
            .expect("timeout")
            .unwrap()
            .unwrap();
        if let Some(pb::server_message::Payload::Frame(frame)) = msg.payload {
            for row in decode_frame(&frame) {
                if row.handle == 10 {
                    if !cancelled_sent {
                        cancelled_sent = true;
                        tx.send(pb::ClientMessage {
                            payload: Some(pb::client_message::Payload::CancelBatch(
                                pb::CancelBatch {
                                    cancels: vec![pb::CancelItem {
                                        handle: 10,
                                        reason: pb::CancelReason::StopString as i32,
                                    }],
                                    all: false,
                                    all_reason: 0,
                                    consumed_frame_seq: frame.frame_seq,
                                },
                            )),
                        })
                        .await
                        .unwrap();
                    }
                    if (row.flags & ROW_FLAG_REQUEST_DONE) != 0 {
                        assert_eq!(row.finish, pb::FinishReason::Cancelled as u8);
                        let fi = row.extra.unwrap().final_info.unwrap();
                        assert_eq!(fi.cancel_reason, pb::CancelReason::StopString as i32);
                        cancel_confirmed = true;
                    }
                }
            }
        }
    }

    // 2. Prefix cache reuse check: submit another request sharing the first 256 tokens (>= 2 pages)
    let mut prompt2: Vec<i32> = (1..=300).collect();
    prompt2.push(999);
    let r_cached = make_req(11, prompt2, 2, false);
    tx.send(pb::ClientMessage {
        payload: Some(pb::client_message::Payload::SubmitBatch(pb::SubmitBatch {
            requests: vec![r_cached],
            consumed_frame_seq: 0,
        })),
    })
    .await
    .unwrap();

    let mut cached_seen = 0u32;
    loop {
        let msg = tokio::time::timeout(Duration::from_secs(5), stream.message())
            .await
            .expect("timeout")
            .unwrap()
            .unwrap();
        if let Some(pb::server_message::Payload::Frame(frame)) = msg.payload {
            let mut done = false;
            for row in decode_frame(&frame) {
                if row.handle == 11 && (row.flags & ROW_FLAG_REQUEST_DONE) != 0 {
                    cached_seen = row.cached_tokens;
                    done = true;
                }
            }
            if done {
                break;
            }
        }
    }
    assert!(
        cached_seen >= 256,
        "expected >= 256 prefix-cached tokens from real q36-sched prefix tree, got {cached_seen}"
    );

    // 3. Inject engine fatal error -> in-flight handle receives ERROR(ENGINE_DEAD) + SessionNotice(ENGINE_DEAD)
    // Wait for SubmitAck before flipping fail_flag so handle 12 is deterministically accepted in-flight.
    let r_dead = make_req(12, vec![1, 2, 3], 1000, true);
    tx.send(pb::ClientMessage {
        payload: Some(pb::client_message::Payload::SubmitBatch(pb::SubmitBatch {
            requests: vec![r_dead],
            consumed_frame_seq: 0,
        })),
    })
    .await
    .unwrap();

    let mut saw_r12_ack = false;
    while !saw_r12_ack {
        let msg = tokio::time::timeout(Duration::from_secs(5), stream.message())
            .await
            .expect("timeout waiting for handle 12 ack")
            .unwrap()
            .unwrap();
        match msg.payload.unwrap() {
            pb::server_message::Payload::SubmitAck(ack) if ack.batch_seq == 3 => {
                assert!(ack.rejected.is_empty());
                saw_r12_ack = true;
            }
            pb::server_message::Payload::Frame(frame) => {
                if frame.acks.iter().any(|a| a.batch_seq == 3) {
                    saw_r12_ack = true;
                }
            }
            _ => {}
        }
    }
    fail_flag.store(true, Ordering::Release);

    let mut saw_error_row = false;
    let mut saw_dead_notice = false;
    while !saw_dead_notice {
        let msg = tokio::time::timeout(Duration::from_secs(5), stream.message())
            .await
            .expect("timeout waiting for ENGINE_DEAD")
            .unwrap()
            .unwrap();
        match msg.payload.unwrap() {
            pb::server_message::Payload::Frame(frame) => {
                for row in decode_frame(&frame) {
                    if row.handle == 12 && row.finish == pb::FinishReason::Error as u8 {
                        let err = row.extra.unwrap().error.unwrap();
                        assert_eq!(err.code, pb::ErrorCode::EngineDead as i32);
                        assert!(err.engine_fatal);
                        saw_error_row = true;
                    }
                }
            }
            pb::server_message::Payload::Notice(notice) => {
                assert_eq!(notice.kind, pb::SessionNoticeKind::EngineDead as i32);
                saw_dead_notice = true;
            }
            _ => {}
        }
    }
    assert!(saw_error_row);

    // Health transitions to DEAD
    let mut ctl = ControlServiceClient::new(ch.clone());
    let h = ctl
        .health(pb::HealthRequest { probe: false })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(h.state, pb::HealthState::Dead as i32);

    drop(tx);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_streaming_rolling_stop_window_and_backlog_merge() {
    use q36_serve_grpc::frame::{encode_frame, merge_row_into, FrameRow, RowTokens, ROW_FLAG_HAS_EXTRA};

    // 1. Unit verification of inline/heap RowTokens + in-place merge_row_into + steady-state encode_frame
    let mut a = FrameRow::with_tokens(42, RowTokens::from_slice(&[1, 2, 3, 4, 5]));
    a.row_flags = ROW_FLAG_FIRST_ROW;
    a.extra = Some(Box::new(pb::RowExtra {
        prompt_info: Some(pb::PromptInfo {
            engine_request_id: 7,
            prompt_len: 10,
            max_tokens: 32,
            ..Default::default()
        }),
        ..Default::default()
    }));
    let mut b = FrameRow::with_tokens(42, RowTokens::from_slice(&[6, 7, 8, 9, 10])); // spills past INLINE_TOKENS_CAP=8
    b.finish = pb::FinishReason::Length as u8;
    b.row_flags = ROW_FLAG_SEQ_FINAL | ROW_FLAG_REQUEST_DONE;
    b.extra = Some(Box::new(pb::RowExtra {
        final_info: Some(pb::FinalInfo {
            usage: Some(pb::Usage {
                prompt_tokens: 10,
                completion_tokens: 10,
                cached_tokens: 0,
            }),
            ..Default::default()
        }),
        ..Default::default()
    }));
    merge_row_into(&mut a, b);
    assert_eq!(a.tokens.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    assert_ne!(a.row_flags & ROW_FLAG_FIRST_ROW, 0);
    assert_ne!(a.row_flags & ROW_FLAG_REQUEST_DONE, 0);
    assert_ne!(a.row_flags & ROW_FLAG_HAS_EXTRA, 0);
    let merged_frame = encode_frame(1, 1, 2, 999, vec![a], Vec::new(), Vec::new());
    let decoded = decode_frame(&merged_frame);
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0].tokens, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    let ex = decoded[0].extra.as_ref().unwrap();
    assert_eq!(ex.prompt_info.as_ref().unwrap().engine_request_id, 7);
    assert_eq!(ex.final_info.as_ref().unwrap().usage.as_ref().unwrap().completion_tokens, 10);

    // 2. Streaming multi-token stop sequence triggered AFTER rolling window truncation (> 2 * max_stop_seq_len).
    // Script emits 20 filler tokens (101..120) then stop sequence [201, 202, 203], then trailing [999].
    let mut script: Vec<u32> = (101..=120).collect();
    script.extend([201, 202, 203, 999]);
    let cfg = MockConfig {
        num_kv_pages: 128,
        step_delay: Duration::from_millis(0),
        ..Default::default()
    };
    let mut lim = default_session_limits();
    lim.merge_unconsumed_frames = 2; // exercise backlog merge with Progress withheld
    let (server, ch) = spawn_mock_server(
        script,
        vec![888],
        cfg,
        ServerRuntimeOptions {
            max_seq_len: 8192,
            session_limits: lim,
            ..Default::default()
        },
        None,
    )
    .await;

    let mut sc = SessionServiceClient::new(ch.clone());
    let (tx, rx) = mpsc::channel(32);
    tx.send(pb::ClientMessage {
        payload: Some(pb::client_message::Payload::Open(pb::SessionOpen {
            version: Some(pb::ProtocolVersion {
                major: PROTOCOL_MAJOR,
                minor: PROTOCOL_MINOR,
            }),
            frontend_label: "rolling-stop-test".into(),
            want: None,
        })),
    })
    .await
    .unwrap();
    let mut stream = sc.stream(ReceiverStream::new(rx)).await.unwrap().into_inner();
    let _accepted = stream.message().await.unwrap().unwrap();

    let mut req = make_req(77, vec![1, 2, 3], 64, true);
    req.stop.as_mut().unwrap().sequences = vec![
        pb::TokenSeq { tokens: vec![500, 501] },
        pb::TokenSeq { tokens: vec![201, 202, 203] },
    ];
    tx.send(pb::ClientMessage {
        payload: Some(pb::client_message::Payload::SubmitBatch(pb::SubmitBatch {
            requests: vec![req],
            consumed_frame_seq: 0,
        })),
    })
    .await
    .unwrap();

    let mut got_tokens: Vec<i32> = Vec::new();
    let mut got_finish = 0u8;
    let mut got_stop_idx = NO_STOP_INDEX;
    let mut got_completion_usage = 0u32;
    let mut done = false;
    while !done {
        let msg = tokio::time::timeout(Duration::from_secs(5), stream.message())
            .await
            .expect("timeout")
            .unwrap()
            .unwrap();
        if let Some(pb::server_message::Payload::Frame(frame)) = msg.payload {
            for row in decode_frame(&frame) {
                if row.handle == 77 {
                    got_tokens.extend(&row.tokens);
                    if (row.flags & ROW_FLAG_REQUEST_DONE) != 0 {
                        got_finish = row.finish;
                        got_stop_idx = row.stop_index;
                        got_completion_usage = row
                            .extra
                            .unwrap()
                            .final_info
                            .unwrap()
                            .usage
                            .unwrap()
                            .completion_tokens;
                        done = true;
                    }
                }
            }
        }
    }

    let mut expected: Vec<i32> = (101..=120).collect();
    expected.extend([201, 202, 203]);
    assert_eq!(got_tokens, expected);
    assert_eq!(got_finish, pb::FinishReason::StopSequence as u8);
    assert_eq!(got_stop_idx, 1);
    assert_eq!(got_completion_usage, 23);

    // 3. Verify on-demand ControlService.GetIterationStats conversion from RawIterStats ring buffer
    let mut ctl = ControlServiceClient::new(ch.clone());
    let stats_resp = ctl
        .get_iteration_stats(pb::GetIterationStatsRequest {
            since_iter: None,
            max_count: 10,
        })
        .await
        .unwrap()
        .into_inner();
    assert!(!stats_resp.stats.is_empty());
    assert!(stats_resp.stats.iter().all(|s| s.kv.is_some() && s.inflight_batching.is_some()));

    drop(tx);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_handle_presence_non_reuse_and_engine_v1_rejections() {
    let cfg = MockConfig {
        num_kv_pages: 64,
        step_delay: Duration::from_millis(0),
        ..Default::default()
    };
    let (server, ch) = spawn_mock_server(
        vec![11, MODEL_EOS_IM_END as u32],
        vec![99],
        cfg,
        ServerRuntimeOptions {
            max_seq_len: 8192,
            ..Default::default()
        },
        None,
    )
    .await;

    let mut sc = SessionServiceClient::new(ch.clone());
    let (tx, rx) = mpsc::channel(32);
    tx.send(pb::ClientMessage {
        payload: Some(pb::client_message::Payload::Open(pb::SessionOpen {
            version: Some(pb::ProtocolVersion {
                major: PROTOCOL_MAJOR,
                minor: PROTOCOL_MINOR,
            }),
            frontend_label: "handle-policy-test".into(),
            want: None,
        })),
    })
    .await
    .unwrap();
    let mut stream = sc.stream(ReceiverStream::new(rx)).await.unwrap().into_inner();
    let _accepted = stream.message().await.unwrap().unwrap();

    // Batch 1:
    //  - idx 0: handle = None -> INVALID_ARGUMENT (field="handle")
    //  - idx 1: handle = Some(0) -> valid (0 is a valid handle value with explicit presence!)
    //  - idx 2: handle = Some(1), use_beam_search = Some(true) -> UNSUPPORTED (field="sampling.use_beam_search")
    //  - idx 3: handle = Some(2), prompt_logprob_rank = Some(true) -> UNSUPPORTED
    //  - idx 4: handle = Some(0) duplicate within batch -> DUPLICATE_HANDLE
    let mut r_missing = make_req(99, vec![1, 2], 4, false);
    r_missing.handle = None;

    let r_zero = make_req(0, vec![1, 2], 4, false);

    let mut r_beam = make_req(1, vec![1, 2], 4, false);
    r_beam.sampling = Some(pb::SamplingParams {
        use_beam_search: Some(true),
        ..Default::default()
    });

    let mut r_plp_rank = make_req(2, vec![1, 2], 4, false);
    r_plp_rank.output = Some(pb::OutputOptions {
        prompt_logprob_rank: Some(true),
        ..Default::default()
    });

    let r_dup_in_batch = make_req(0, vec![1, 2], 4, false);

    tx.send(pb::ClientMessage {
        payload: Some(pb::client_message::Payload::SubmitBatch(pb::SubmitBatch {
            requests: vec![r_missing, r_zero, r_beam, r_plp_rank, r_dup_in_batch],
            consumed_frame_seq: 0,
        })),
    })
    .await
    .unwrap();

    let mut ack1: Option<pb::SubmitAck> = None;
    let mut r0_done = false;
    while !r0_done || ack1.is_none() {
        let msg = tokio::time::timeout(Duration::from_secs(5), stream.message())
            .await
            .expect("timeout")
            .unwrap()
            .unwrap();
        match msg.payload.unwrap() {
            pb::server_message::Payload::SubmitAck(a) => ack1 = Some(a),
            pb::server_message::Payload::Frame(frame) => {
                for a in frame.acks.clone() {
                    ack1 = Some(a);
                }
                for row in decode_frame(&frame) {
                    assert_eq!(row.handle, 0);
                    if (row.flags & ROW_FLAG_REQUEST_DONE) != 0 {
                        r0_done = true;
                    }
                }
            }
            _ => {}
        }
    }

    let a1 = ack1.unwrap();
    assert_eq!(a1.batch_seq, 1);
    assert_eq!(a1.rejected.len(), 4);
    assert_eq!(a1.rejected[0].index, 0);
    assert_eq!(
        a1.rejected[0].error.as_ref().unwrap().code,
        pb::ErrorCode::InvalidArgument as i32
    );
    assert_eq!(
        a1.rejected[0].error.as_ref().unwrap().field.as_deref(),
        Some("handle")
    );
    assert_eq!(a1.rejected[1].index, 2);
    assert_eq!(a1.rejected[1].handle, 1);
    assert_eq!(
        a1.rejected[1].error.as_ref().unwrap().code,
        pb::ErrorCode::Unsupported as i32
    );
    assert_eq!(
        a1.rejected[1].error.as_ref().unwrap().field.as_deref(),
        Some("sampling.use_beam_search")
    );
    assert_eq!(a1.rejected[2].index, 3);
    assert_eq!(a1.rejected[2].handle, 2);
    assert_eq!(
        a1.rejected[2].error.as_ref().unwrap().code,
        pb::ErrorCode::Unsupported as i32
    );
    assert_eq!(a1.rejected[3].index, 4);
    assert_eq!(a1.rejected[3].handle, 0);
    assert_eq!(
        a1.rejected[3].error.as_ref().unwrap().code,
        pb::ErrorCode::DuplicateHandle as i32
    );

    // Batch 2: session-lifetime non-reuse check:
    //  - handle 0 (already completed via REQUEST_DONE) -> DUPLICATE_HANDLE
    //  - handle 1 (previously rejected) -> DUPLICATE_HANDLE
    //  - handle 10 (fresh, with arrival_time_ns set) -> accepted and completes
    let r_reuse_done = make_req(0, vec![1, 2], 4, false);
    let r_reuse_rej = make_req(1, vec![1, 2], 4, false);
    let mut r_fresh = make_req(10, vec![1, 2], 4, false);
    r_fresh.arrival_time_ns = Some(123_456_789);
    tx.send(pb::ClientMessage {
        payload: Some(pb::client_message::Payload::SubmitBatch(pb::SubmitBatch {
            requests: vec![r_reuse_done, r_reuse_rej, r_fresh],
            consumed_frame_seq: 0,
        })),
    })
    .await
    .unwrap();

    let mut ack2: Option<pb::SubmitAck> = None;
    let mut r10_done = false;
    while !r10_done || ack2.is_none() {
        let msg = tokio::time::timeout(Duration::from_secs(5), stream.message())
            .await
            .expect("timeout")
            .unwrap()
            .unwrap();
        match msg.payload.unwrap() {
            pb::server_message::Payload::SubmitAck(a) => ack2 = Some(a),
            pb::server_message::Payload::Frame(frame) => {
                for a in frame.acks.clone() {
                    ack2 = Some(a);
                }
                for row in decode_frame(&frame) {
                    assert_eq!(row.handle, 10);
                    if (row.flags & ROW_FLAG_REQUEST_DONE) != 0 {
                        r10_done = true;
                    }
                }
            }
            _ => {}
        }
    }

    let a2 = ack2.unwrap();
    assert_eq!(a2.batch_seq, 2);
    assert_eq!(a2.rejected.len(), 2);
    assert_eq!(a2.rejected[0].handle, 0);
    assert_eq!(
        a2.rejected[0].error.as_ref().unwrap().code,
        pb::ErrorCode::DuplicateHandle as i32
    );
    assert_eq!(a2.rejected[1].handle, 1);
    assert_eq!(
        a2.rejected[1].error.as_ref().unwrap().code,
        pb::ErrorCode::DuplicateHandle as i32
    );

    drop(tx);
    server.stop().await;
}
