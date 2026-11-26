# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real loopback gRPC CPU tests for serve_engine.v1 client, control, blobs, and facade."""

from __future__ import annotations

import asyncio
import dataclasses
import struct
from http import HTTPStatus
from typing import Any

import grpc
import pytest
from conftest import MockServeEngineServer, MockTokenizer, make_full_capabilities
from grpc_health.v1 import health_pb2

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec
from tensorrt_llm.serve.engine_client.blobs import BlobClient, TensorData
from tensorrt_llm.serve.engine_client.control import (
    ControlClient,
    iteration_stats_proto_to_native,
    kv_event_batch_proto_to_native,
)
from tensorrt_llm.serve.engine_client.errors import EngineRequestError
from tensorrt_llm.serve.engine_client.facade import ServeEngineLLM
from tensorrt_llm.serve.engine_client.frame_decoder import FrameDecoder
from tensorrt_llm.serve.engine_client.handoff import ClientDisaggregatedParams, ClientScheduleStyle
from tensorrt_llm.serve.engine_client.multi_frontend import postproc_share
from tensorrt_llm.serve.engine_client.postproc_pool import PostprocPool, shard_for_handle
from tensorrt_llm.serve.engine_client.session import SessionClient


@dataclasses.dataclass
class SimpleSP:
    end_id: int | None = 2
    pad_id: int | None = 0
    max_tokens: int | None = 16
    min_tokens: int | None = None
    stop: Any = None
    stop_token_ids: list[int] | None = None
    include_stop_str_in_output: bool = False
    n: int = 1
    best_of: int | None = None
    use_beam_search: bool = False
    logprobs: int | None = None
    prompt_logprobs: int | None = None
    logprobs_simple_format: bool = False
    prompt_logprobs_simple_format: bool = False
    ignore_eos: bool = False
    detokenize: bool = True
    skip_special_tokens: bool = True
    spaces_between_special_tokens: bool = True
    return_perf_metrics: bool = False
    return_context_logits: bool = False
    return_generation_logits: bool = False
    return_routed_experts: bool = False


# ============================================================================
# 1. ControlClient: all 13 RPCs + P-1 standard grpc.health.v1
# ============================================================================


def test_control_client_all_13_rpcs_and_p1_health():
    async def _run() -> None:
        srv = MockServeEngineServer()
        srv.iter_stats.append(
            pb.stats_pb2.IterationStats(
                iter=10,
                timestamp_ns=123456,
                wall_time_unix_ms=1700000000000,
                iter_latency_ms=4.5,
                num_active_requests=2,
                num_queued_requests=1,
                kv=pb.stats_pb2.KvCacheStats(
                    max_num_blocks=1024,
                    free_num_blocks=900,
                    used_num_blocks=124,
                    tokens_per_block=32,
                    cache_hit_rate=0.75,
                ),
            )
        )
        srv.kv_events.append(
            pb.stats_pb2.KvEvent(
                event_id=1,
                window_size=4096,
                dp_rank=0,
                kind=pb.stats_pb2.KV_EVENT_KIND_STORED,
                stored=pb.stats_pb2.KvEventStored(
                    parent_hash=0,
                    blocks=[
                        pb.stats_pb2.KvStoredBlock(
                            block_hash=999,
                            tokens=[pb.stats_pb2.KvUniqueToken(token_id=10, token_extra_id=0)],
                            cache_level=0,
                            priority=35,
                            mm_keys=[
                                pb.stats_pb2.KvMmKey(hash=b"\xab" * 4, uuid="img-1", start_offset=0)
                            ],
                        )
                    ],
                ),
            )
        )
        endpoint = await srv.start()
        channel = grpc.aio.insecure_channel(endpoint)
        try:
            ctl = ControlClient(channel, timeout=5.0)

            # P-1 standard grpc.health.v1.Health ("" / liveness / readiness / inference)
            for svc_name in ("", "liveness", "readiness", "inference"):
                status = await ctl.grpc_health_check(svc_name)
                assert status == health_pb2.HealthCheckResponse.SERVING
            assert await ctl.is_grpc_ready() is True
            assert await ctl.is_grpc_live() is True

            # Verify NOT_SERVING mapping when DEAD
            srv.health_state = pb.control_pb2.HEALTH_STATE_DEAD
            assert await ctl.is_grpc_live() is False
            assert await ctl.is_grpc_ready() is False
            srv.health_state = pb.control_pb2.HEALTH_STATE_SERVING

            # CTL-01 GetInfo
            info = await ctl.get_info()
            assert info.capabilities.model.engine_name == "mock-serve-engine"
            assert info.server.startup_metrics_ms["model_load_ms"] == pytest.approx(12.5)

            # CTL-02 Health
            h = await ctl.health(probe=True)
            assert h.state == pb.control_pb2.HEALTH_STATE_SERVING
            assert len(h.checks) == 2

            # CTL-03 GetLoad + P-2 sampled_at_unix_nanos
            load = await ctl.get_load()
            assert load.running_requests == 2
            assert load.HasField("sampled_at_unix_nanos") and load.sampled_at_unix_nanos > 0
            assert load.per_dp_rank[0].HasField("sampled_at_unix_nanos")

            # CTL-04 GetKvCapacity
            cap = await ctl.get_kv_capacity()
            assert cap.max_blocks == 1024 and cap.tokens_per_block == 32

            # CTL-05 GetIterationStats
            istats = await ctl.get_iteration_stats(since_iter=5, max_count=10)
            assert len(istats.stats) == 1
            native_stat = iteration_stats_proto_to_native(istats.stats[0])
            assert native_stat["iter"] == 10
            assert native_stat["kvCacheStats"]["usedNumBlocks"] == 124

            # CTL-06 SubscribeKvEvents & CTL-07 GetKvEvents
            sub_batches = [b async for b in ctl.subscribe_kv_events(from_event_id=0)]
            assert len(sub_batches) == 1
            native_evs = kv_event_batch_proto_to_native(sub_batches[0], default_hash_algo="sha256")
            assert native_evs[0]["data"]["type"] == "stored"
            assert native_evs[0]["data"]["blocks"][0]["mm_keys"][0]["uuid"] == "img-1"
            pulled = await ctl.get_kv_events(max_count=5)
            assert len(pulled.events) == 1

            # CTL-08 ReleaseHandoffs
            rel = await ctl.release_handoffs([("mock-ctx-inst-0", 12345)])
            assert rel.results[0].status == pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED

            # CTL-09 GetTransceiverState
            tstate = await ctl.get_transceiver_state()
            assert tstate == b"mock-transceiver-state-v1"

            # CTL-10 LoraLoad / LoraList / LoraUnload
            loaded = await ctl.lora_load(10, "adapter10", "/tmp/lora10")
            assert loaded.adapter_id == 10
            listed = await ctl.lora_list()
            assert [a.adapter_id for a in listed] == [10]
            await ctl.lora_unload(10)
            assert await ctl.lora_list() == []

            # CTL-14 Admin (all 8 subcommands)
            assert (
                await ctl.admin_start_profile(output_dir="/tmp/p", num_steps=2, activities=["cpu"])
            ).message == "ok:start_profile"
            assert (await ctl.admin_stop_profile()).message == "ok:stop_profile"
            assert (await ctl.admin_sleep(["kv_cache"])).message == "ok:sleep"
            assert (await ctl.admin_wakeup(["kv_cache"])).message == "ok:wakeup"
            assert (
                await ctl.admin_update_weights({"w": "h1"}, finalize=False)
            ).message == "ok:update_weights"
            assert (await ctl.admin_reset_prefix_cache()).message == "ok:reset_prefix_cache"
            assert (await ctl.admin_truncate_kv([([1, 2, 3], 1)])).message == "ok:truncate_kv"
            mem_status = await ctl.admin_get_memory_status()
            assert mem_status.state == pb.control_pb2.RUNTIME_MEMORY_STATE_RUNNING
            assert len(srv.received_admin) == 8
        finally:
            await channel.close()
            await srv.stop()

    asyncio.run(_run())


# ============================================================================
# 2. BlobClient: INLINE / SHM / BLOB_FETCH (upload, fetch slice, release)
# ============================================================================


def test_blob_client_inline_shm_and_remote_blob_fetch():
    async def _run() -> None:
        srv = MockServeEngineServer()
        endpoint = await srv.start()
        channel = grpc.aio.insecure_channel(endpoint)
        try:
            blobs = BlobClient(channel, session_id=101, chunk_bytes=16)

            # INLINE
            t_small = TensorData(
                pb.common_pb2.DTYPE_F32, (2, 2), struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
            )
            ref_inline, _ = await blobs.make_tensor_ref(
                t_small,
                supported_deliveries=[pb.common_pb2.TENSOR_DELIVERY_INLINE],
                max_inline_bytes=1024,
            )
            assert ref_inline.WhichOneof("location") == "inline_bytes"
            assert await blobs.read_tensor_ref(ref_inline) == t_small

            # SHM
            ref_shm, _ = await blobs.make_tensor_ref(
                t_small,
                supported_deliveries=[pb.common_pb2.TENSOR_DELIVERY_SHM],
                max_inline_bytes=4,
                prefer_shm=True,
            )
            assert ref_shm.WhichOneof("location") == "shm"
            assert await blobs.read_tensor_ref(ref_shm, unlink_shm=True) == t_small

            # BLOB_FETCH (multi-chunk upload + range fetch + release)
            big_raw = struct.pack("<32f", *[float(i) for i in range(32)])
            t_big = TensorData(pb.common_pb2.DTYPE_F32, (8, 4), big_raw)
            ref_blob, _ = await blobs.make_tensor_ref(
                t_big,
                supported_deliveries=[
                    pb.common_pb2.TENSOR_DELIVERY_INLINE,
                    pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
                ],
                max_inline_bytes=16,
            )
            assert ref_blob.WhichOneof("location") == "blob"
            got_full = await blobs.read_tensor_ref(ref_blob)
            assert got_full == t_big

            # Incremental slice read (rows 2..4 -> 2*4*4 = 32 bytes at offset 32)
            got_slice = await blobs.read_tensor_ref(
                ref_blob, byte_offset=32, byte_length=32, shape_override=[2, 4]
            )
            assert got_slice == TensorData(pb.common_pb2.DTYPE_F32, (2, 4), big_raw[32:64])

            released = await blobs.release_blobs(blob_ids=[ref_blob.blob.blob_id])
            assert released == 1
            assert ref_blob.blob.blob_id not in srv.blobs
        finally:
            await channel.close()
            await srv.stop()

    asyncio.run(_run())


# ============================================================================
# 3. FrameDecoder: beam replace_from, PromptLogprobs fragments + payload_ref,
#    TimeBreakdown continuations, streaming append-only RowExtra.tensors[]
# ============================================================================


def test_frame_decoder_beam_fragments_and_streaming_tensors():
    async def _run() -> None:
        srv = MockServeEngineServer()
        endpoint = await srv.start()
        channel = grpc.aio.insecure_channel(endpoint)
        try:
            blobs = BlobClient(channel, session_id=101)
            dec = FrameDecoder(blobs)

            # 1) Beam search replace_from overwrite semantics
            f1 = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=1,
                        seq=0,
                        tokens=[10, 11, 12],
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW,
                        replace_from=0,
                        cum_logprob=-1.2,
                        lp_sampled=[-0.4, -0.4, -0.4],
                    )
                ],
                frame_seq=1,
                iter_first=1,
            )
            r1 = await dec.decode(f1)
            assert r1[0].all_token_ids == [10, 11, 12]

            # Step 2: beam rewrites from index 1 with [20, 21, 22]
            f2 = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=1,
                        seq=0,
                        tokens=[20, 21, 22],
                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                        row_flags=wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE,
                        replace_from=1,
                        cum_logprob=-0.9,
                        lp_sampled=[-0.2, -0.2, -0.1],
                    )
                ],
                frame_seq=2,
                iter_first=2,
            )
            r2 = await dec.decode(f2)
            assert r2[0].all_token_ids == [10, 20, 21, 22]
            assert r2[0].cum_logprob == pytest.approx(-0.9)

            # 2) Fragmented PromptLogprobs (has_more=True -> False) + fragmented TimeBreakdown
            plp_part1 = pb.output_pb2.PromptLogprobs(
                start=0,
                count=2,
                ids=struct.pack("<2i", 10, 11),
                sampled=struct.pack("<2f", -0.5, -0.6),
                has_more=True,
            )
            plp_part2 = pb.output_pb2.PromptLogprobs(
                start=2,
                count=1,
                ids=struct.pack("<1i", 12),
                sampled=struct.pack("<1f", -0.7),
                has_more=False,
            )
            tb_part1 = pb.output_pb2.TimeBreakdown(
                steps=[pb.output_pb2.StepTiming(iter=1, token_us=100)],
                steps_offset=0,
                has_more=True,
            )
            tb_part2 = pb.output_pb2.TimeBreakdown(
                steps=[pb.output_pb2.StepTiming(iter=2, token_us=200)],
                ctx_gpu_forward_ms=1.5,
                steps_offset=1,
                has_more=False,
            )

            # Upload full generation logits blob for append-only RowExtra.tensors[] test (2 tokens x 3 vocab f32)
            gen_raw = struct.pack("<6f", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
            blob_loc = await blobs.upload_blob(gen_raw)
            _ = pb.common_pb2.TensorRef(dtype=pb.common_pb2.DTYPE_F32, shape=[1, 3], blob=blob_loc)

            fa = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=2,
                        seq=0,
                        tokens=[10],
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW,
                        extra=pb.output_pb2.RowExtra(
                            prompt_info=pb.output_pb2.PromptInfo(
                                engine_request_id=200,
                                prompt_len=3,
                                max_tokens=10,
                                prompt_logprobs=plp_part1,
                            ),
                            final_info=pb.output_pb2.FinalInfo(time_breakdown=tb_part1),
                            tensors=[
                                pb.output_pb2.OutputTensor(
                                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                    token_range=pb.common_pb2.TokenRange(begin=0, end=1),
                                    ref=pb.common_pb2.TensorRef(
                                        dtype=pb.common_pb2.DTYPE_F32,
                                        shape=[1, 3],
                                        blob=pb.common_pb2.BlobLocation(
                                            blob_id=blob_loc.blob_id, size=12
                                        ),
                                    ),
                                )
                            ],
                        ),
                    )
                ],
                frame_seq=3,
                iter_first=3,
            )
            ra = await dec.decode(fa)
            assert ra[0].prompt_logprobs is None  # still incomplete
            assert ra[0].time_breakdown is None  # still incomplete
            assert len(ra[0].tensors) == 1
            assert ra[0].tensors[0][4] == TensorData(pb.common_pb2.DTYPE_F32, (1, 3), gen_raw[:12])

            # Second row completes both PromptLogprobs and TimeBreakdown, and omits ref on streaming tensor
            fb = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=2,
                        seq=0,
                        tokens=[11],
                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                        row_flags=wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE,
                        extra=pb.output_pb2.RowExtra(
                            prompt_info=pb.output_pb2.PromptInfo(prompt_logprobs=plp_part2),
                            final_info=pb.output_pb2.FinalInfo(time_breakdown=tb_part2),
                            tensors=[
                                pb.output_pb2.OutputTensor(
                                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                    token_range=pb.common_pb2.TokenRange(begin=1, end=2),
                                )
                            ],
                        ),
                    )
                ],
                frame_seq=4,
                iter_first=4,
            )
            rb = await dec.decode(fb)
            assert rb[0].prompt_logprobs is not None
            assert rb[0].prompt_logprobs.ids == [10, 11, 12]
            assert rb[0].time_breakdown is not None
            assert [s.iter for s in rb[0].time_breakdown.steps] == [1, 2]
            assert rb[0].time_breakdown.ctx_gpu_forward_ms == pytest.approx(1.5)
            assert rb[0].tensors[0][4] == TensorData(
                pb.common_pb2.DTYPE_F32, (1, 3), gen_raw[12:24]
            )

            # 3) PromptLogprobs via Blob payload_ref
            inner_plp = pb.output_pb2.PromptLogprobs(
                start=0,
                count=2,
                ids=struct.pack("<2i", 20, 21),
                sampled=struct.pack("<2f", -0.1, -0.2),
            )
            plp_blob = await blobs.upload_blob(inner_plp.SerializeToString())
            fc = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=3,
                        seq=0,
                        tokens=[2],
                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW
                        | wire_codec.ROW_FLAG_SEQ_FINAL
                        | wire_codec.ROW_FLAG_REQUEST_DONE,
                        extra=pb.output_pb2.RowExtra(
                            prompt_info=pb.output_pb2.PromptInfo(
                                prompt_logprobs=pb.output_pb2.PromptLogprobs(
                                    start=0, count=2, blob=plp_blob
                                )
                            )
                        ),
                    )
                ],
                frame_seq=5,
                iter_first=5,
            )
            rc = await dec.decode(fc)
            assert rc[0].prompt_logprobs is not None
            assert rc[0].prompt_logprobs.ids == [20, 21]
        finally:
            await channel.close()
            await srv.stop()

    asyncio.run(_run())


# ============================================================================
# 4. SessionClient: same-turn SubmitBatch, O1 Ack rejection, Progress, CancelBatch,
#    slow_consumer / engine_dead disconnect synthesis
# ============================================================================


def test_session_client_batching_o1_ack_progress_and_cancel():
    async def _run() -> None:
        srv = MockServeEngineServer()
        # Reject handle=2 in batch via SubmitAck.rejected
        srv.reject_handles[2] = pb.common_pb2.ErrorInfo(
            code=pb.common_pb2.ERROR_CODE_OVERLOADED,
            retry_scope=pb.common_pb2.RETRY_SCOPE_SAME_REQUEST,
            field="sampling.num_sequences",
            message="queue full",
        )
        endpoint = await srv.start()
        channel = grpc.aio.insecure_channel(endpoint)
        try:
            sess = SessionClient(channel, endpoint=endpoint)
            st = await sess.open()
            assert st.session_id >= 100
            assert st.version_major == pb.PROTOCOL_MAJOR

            # Submit 3 requests in the same event-loop turn -> coalesced into ONE SubmitBatch!
            r1 = pb.request_pb2.Request(
                handle=1,
                prompt_tokens=[10],
                streaming=True,
                stop=pb.request_pb2.StopParams(end_id=2),
            )
            r2 = pb.request_pb2.Request(
                handle=2,
                prompt_tokens=[10],
                streaming=True,
                stop=pb.request_pb2.StopParams(end_id=2),
            )
            r3 = pb.request_pb2.Request(
                handle=3,
                prompt_tokens=[10],
                streaming=False,
                stop=pb.request_pb2.StopParams(end_id=2),
            )
            s1 = sess.submit(r1)
            s2 = sess.submit(r2)
            s3 = sess.submit(r3)

            # Rejected handle raises typed EngineRequestError immediately on O1 SubmitAck
            with pytest.raises(EngineRequestError) as exc_info:
                await s2.wait_accepted()
            assert exc_info.value.code == pb.common_pb2.ERROR_CODE_OVERLOADED
            assert exc_info.value.http_status == HTTPStatus.SERVICE_UNAVAILABLE
            assert exc_info.value.retry_scope == pb.common_pb2.RETRY_SCOPE_SAME_REQUEST
            assert exc_info.value.field == "sampling.num_sequences"

            rows1 = [row async for row in s1]
            rows3 = [row async for row in s3]
            assert rows1[-1].all_token_ids == [10, 11, 12, 2]
            assert rows3[-1].all_token_ids == [10, 11, 12, 2]

            # Verify all 3 requests arrived in a SINGLE SubmitBatch!
            assert len(srv.received_batches) == 1
            assert [r.handle for r in srv.received_batches[0].requests] == [1, 2, 3]

            # Wait briefly for Progress trigger (frame count / timer fallback)
            await asyncio.sleep(0.25)
            assert srv.received_progress
            assert max(srv.received_progress) >= sess.consumed_frame_seq

            # Test CancelBatch on a slow streaming request
            async def slow_handler(req, ack, send_msg, frame_seq_ref):
                if ack is not None:
                    await send_msg(pb.session_pb2.ServerMessage(submit_ack=ack))
                await asyncio.sleep(5.0)

            srv.custom_request_handler = slow_handler
            r4 = pb.request_pb2.Request(
                handle=4,
                prompt_tokens=[10],
                streaming=True,
                stop=pb.request_pb2.StopParams(end_id=2),
            )
            s4 = sess.submit(r4)
            await s4.wait_accepted()
            s4.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
            rows4 = [row async for row in s4]
            assert rows4[-1].finish == pb.common_pb2.FINISH_REASON_CANCELLED
            assert len(srv.received_cancels) == 1

            await sess.close()
        finally:
            await channel.close()
            await srv.stop()

    asyncio.run(_run())


def test_session_client_disconnect_synthesizes_slow_consumer_and_phase_retry_scope():
    async def _run() -> None:
        srv = MockServeEngineServer()
        srv.disconnect_mode = "slow_consumer"
        endpoint = await srv.start()
        channel = grpc.aio.insecure_channel(endpoint)
        try:
            sess = SessionClient(channel, endpoint=endpoint)
            await sess.open()

            # Submit a GENERATION_ONLY request -> disconnect must synthesize SLOW_CONSUMER + FROM_PREFILL
            kv = pb.disagg_pb2.KvHandoff(
                disagg_request_id=555,
                schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
            )
            req = pb.request_pb2.Request(
                handle=10,
                prompt_tokens=[10],
                phase=pb.common_pb2.PHASE_GENERATION_ONLY,
                stop=pb.request_pb2.StopParams(end_id=2),
                disagg=pb.request_pb2.DisaggParams(
                    request_id=555,
                    schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                    handoff=wire_codec.sign_handoff(kv),
                ),
            )
            stream = sess.submit(req)
            with pytest.raises(EngineRequestError) as exc_info:
                await stream.wait_accepted()
            assert exc_info.value.code == pb.common_pb2.ERROR_CODE_SLOW_CONSUMER
            assert exc_info.value.retry_scope == pb.common_pb2.RETRY_SCOPE_FROM_PREFILL
            assert exc_info.value.http_status == HTTPStatus.SERVICE_UNAVAILABLE
            await sess.close()
        finally:
            await channel.close()
            await srv.stop()

    asyncio.run(_run())


# ============================================================================
# 5. ServeEngineLLM facade: streaming, non-streaming, stop_index trim,
#    n / best_of ranking, beam overwrite, disagg ctx->gen E2E, disconnect cancel
# ============================================================================


def test_facade_streaming_nonstreaming_stop_trim_best_of_and_disagg():
    async def _run() -> None:
        tok = MockTokenizer()
        caps = make_full_capabilities(vocab_size=len(tok), eos_token_ids=[2], bos_token_id=1)
        srv = MockServeEngineServer(capabilities=caps)
        endpoint = await srv.start()
        facade = ServeEngineLLM(
            endpoint=endpoint,
            tokenizer=tok,
            check_tokenizer_fingerprint=True,
            ready_timeout=5.0,
            control_timeout=2.0,
        )
        try:
            await facade.start(wait_ready=True, start_health_watcher=False)
            assert facade.check_health() is True
            assert await facade.ahealth() is True
            assert facade.get_disaggregated_params()["ctx_info_endpoint"] == ["10.0.0.1:9001"]

            # 1) Streaming generation with incremental text_diff
            prom_stream = facade.generate_async(
                {"prompt_token_ids": [1, 10]},
                sampling_params=SimpleSP(),
                streaming=True,
            )
            diffs = []
            async for step in prom_stream:
                diffs.append(step.outputs[0].text_diff)
            assert "".join(diffs) == "Hello world"
            assert prom_stream.outputs[0].text == "Hello world"
            assert prom_stream.outputs[0].finish_reason == "stop"
            assert prom_stream.outputs[0].stop_reason == 2

            # 2) Non-streaming with stop_index trimming (include_stop_str_in_output=False vs True)
            prom_trim = facade.generate_async(
                {"prompt_token_ids": [1, 10]},
                sampling_params=SimpleSP(stop=["STOP"], include_stop_str_in_output=False),
                streaming=False,
            )
            res_trim = await prom_trim.aresult()
            assert res_trim.outputs[0].finish_reason == "stop"
            assert res_trim.outputs[0].stop_reason == "STOP"
            assert res_trim.outputs[0].text == "Hello "
            assert res_trim.outputs[0].token_ids == [10, 11]

            prom_keep = facade.generate_async(
                {"prompt_token_ids": [1, 10]},
                sampling_params=SimpleSP(stop=["STOP"], include_stop_str_in_output=True),
                streaming=False,
            )
            res_keep = await prom_keep.aresult()
            assert res_keep.outputs[0].stop_reason == "STOP"
            assert res_keep.outputs[0].text == "Hello STOP"
            assert res_keep.outputs[0].token_ids == [10, 11, 14]

            # 3) best_of > n selection by cumulative_logprob (mock gives higher score to higher seq index)
            prom_bo = facade.generate_async(
                {"prompt_token_ids": [1, 10]},
                sampling_params=SimpleSP(n=2, best_of=4),
                streaming=False,
            )
            res_bo = await prom_bo.aresult()
            assert len(res_bo.outputs) == 2
            assert res_bo.outputs[0].cumulative_logprob > res_bo.outputs[1].cumulative_logprob
            assert [o.index for o in res_bo.outputs] == [0, 1]

            # 4) Disagg context_only -> SignedHandoff unpacked into native DisaggregatedParams -> generation_only
            ctx_dp = ClientDisaggregatedParams(
                request_type="context_only",
                disagg_request_id=(1 << 41) + 42,
                schedule_style=ClientScheduleStyle.CONTEXT_FIRST,
            )
            prom_ctx = facade.generate_async(
                {"prompt_token_ids": [1, 10, 11]},
                sampling_params=SimpleSP(max_tokens=10),
                disaggregated_params=ctx_dp,
                streaming=False,
            )
            res_ctx = await prom_ctx.aresult()
            handoff_dp = res_ctx.outputs[0].disaggregated_params
            assert handoff_dp is not None
            assert handoff_dp.disagg_request_id == (1 << 41) + 42
            assert handoff_dp.ctx_info_endpoint == "10.0.0.1:9001"
            assert handoff_dp.opaque_state == b"opaque-bytes-123"
            assert handoff_dp.first_gen_tokens == [10]

            # Feed unpacked handoff into generation_only leg
            gen_dp = ClientDisaggregatedParams(
                request_type="generation_only",
                disagg_request_id=handoff_dp.disagg_request_id,
                ctx_request_id=handoff_dp.ctx_request_id,
                ctx_dp_rank=handoff_dp.ctx_dp_rank,
                ctx_info_endpoint=handoff_dp.ctx_info_endpoint,
                opaque_state=handoff_dp.opaque_state,
                first_gen_tokens=handoff_dp.first_gen_tokens,
                schedule_style=handoff_dp.schedule_style,
                ctx_usage=handoff_dp.ctx_usage,
            )
            prom_gen = facade.generate_async(
                {"prompt_token_ids": [1, 10, 11]},
                sampling_params=SimpleSP(max_tokens=10),
                disaggregated_params=gen_dp,
                streaming=False,
            )
            res_gen = await prom_gen.aresult()
            assert res_gen.outputs[0].text == "Hello world"

            # 5) Stats & KV cache events via facade
            stats = [s async for s in facade.get_stats_async()]
            assert len(stats) >= 1
            assert stats[0]["numActiveRequests"] == 2

            # 6) Disconnect abort -> CancelBatch sent
            async def hang_handler(req, ack, send_msg, frame_seq_ref):
                if ack is not None:
                    await send_msg(pb.session_pb2.ServerMessage(submit_ack=ack))
                await asyncio.sleep(5.0)

            srv.custom_request_handler = hang_handler
            prom_abort = facade.generate_async(
                {"prompt_token_ids": [1, 10]},
                sampling_params=SimpleSP(),
                streaming=True,
            )
            await asyncio.sleep(0.05)
            prom_abort.abort()
            res_abort = await prom_abort.aresult()
            assert res_abort.outputs[0].finish_reason == "cancelled"
        finally:
            await facade.aclose()
            await srv.stop()

    asyncio.run(_run())


# ============================================================================
# 6. PostprocPool handle-sharded ordering & multi_frontend helpers
# ============================================================================


def test_postproc_pool_ordering_and_multi_frontend_helpers():
    assert postproc_share(0, 4, 0) == 0
    assert [postproc_share(5, 3, i) for i in range(3)] == [2, 2, 1]
    assert [postproc_share(2, 4, i) for i in range(4)] == [1, 1, 1, 1]
    assert shard_for_handle(42, 4) == shard_for_handle(42, 4)

    async def _run() -> None:
        pool = PostprocPool(num_workers=2, start_method="fork")
        pool.start()
        try:
            sess = pool.open_session(handle=99)
            for i in range(5):
                sess.submit(f"tok-{i}")
            sess.close("final")
            outs = [res.output async for res in sess]
            assert outs == ["tok-0", "tok-1", "tok-2", "tok-3", "tok-4", "final"]
        finally:
            await pool.aclose()

    asyncio.run(_run())
