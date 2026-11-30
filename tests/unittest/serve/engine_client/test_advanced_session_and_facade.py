# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Additional CPU tests for serve_engine.v1 session, beam facade, blobs, and batch splitting."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import struct
from http import HTTPStatus
from typing import Any

import grpc
import pytest
from conftest import MockServeEngineServer, MockTokenizer, make_full_capabilities
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec
from tensorrt_llm.serve.engine_client.blobs import TensorData
from tensorrt_llm.serve.engine_client.errors import EngineRequestError
from tensorrt_llm.serve.engine_client.facade import ServeEngineLLM, adapt_server
from tensorrt_llm.serve.engine_client.session import SessionClient

# grpc.aio's CyGRPC poller thread (_poll_wrapper) outlives individual asyncio.run() loops.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


@dataclasses.dataclass
class BeamSP:
    end_id: int | None = 2
    pad_id: int | None = 0
    max_tokens: int | None = 16
    n: int = 2
    best_of: int | None = 2
    use_beam_search: bool = True
    logprobs: int | None = 1
    logprobs_simple_format: bool = False
    prompt_logprobs: int | None = None
    prompt_logprobs_simple_format: bool = False
    ignore_eos: bool = False
    detokenize: bool = True
    skip_special_tokens: bool = True
    spaces_between_special_tokens: bool = True
    return_perf_metrics: bool = True


def test_session_notice_draining_capabilities_changed_lora_and_reconnect():
    async def _run() -> None:
        srv = MockServeEngineServer()
        notices_seen: list[Any] = []
        lora_deltas: list[Any] = []
        iter_stats_seen: list[Any] = []

        async def notice_handler(req, ack, send_msg, frame_seq_ref):
            if ack is not None:
                await send_msg(pb.session_pb2.ServerMessage(submit_ack=ack))
            # Send LoraSetChanged, IterationStats, CAPABILITIES_CHANGED, and DRAINING
            await send_msg(
                pb.session_pb2.ServerMessage(
                    lora_set_changed=pb.common_pb2.LoraSetChanged(
                        added=[
                            pb.common_pb2.LoraAdapterInfo(
                                adapter_id=55, name="dyn_lora", path="/tmp/dyn"
                            )
                        ]
                    )
                )
            )
            await send_msg(
                pb.session_pb2.ServerMessage(
                    iteration_stats=pb.stats_pb2.IterationStats(iter=77, num_active_requests=1)
                )
            )
            new_caps = make_full_capabilities(max_num_sequences=2)
            await send_msg(
                pb.session_pb2.ServerMessage(
                    notice=pb.session_pb2.SessionNotice(
                        kind=pb.session_pb2.SESSION_NOTICE_KIND_CAPABILITIES_CHANGED,
                        capabilities=new_caps,
                        message="updated",
                    )
                )
            )
            await send_msg(
                pb.session_pb2.ServerMessage(
                    notice=pb.session_pb2.SessionNotice(
                        kind=pb.session_pb2.SESSION_NOTICE_KIND_DRAINING,
                        message="shutting down",
                    )
                )
            )
            frame_seq_ref[0] += 1
            row = wire_codec.FrameRow(
                handle=req.handle,
                seq=0,
                tokens=[10, 2],
                finish=pb.common_pb2.FINISH_REASON_END_ID,
                row_flags=wire_codec.ROW_FLAG_FIRST_ROW
                | wire_codec.ROW_FLAG_SEQ_FINAL
                | wire_codec.ROW_FLAG_REQUEST_DONE,
            )
            await send_msg(
                pb.session_pb2.ServerMessage(
                    frame=wire_codec.encode_frame([row], frame_seq=frame_seq_ref[0], iter_first=1)
                )
            )

        srv.custom_request_handler = notice_handler
        endpoint = await srv.start()
        channel = grpc.aio.insecure_channel(endpoint)
        try:
            sess = SessionClient(
                channel,
                endpoint=endpoint,
                want_iteration_stats=True,
                on_notice=notices_seen.append,
                on_lora_set_changed=lora_deltas.append,
                on_iteration_stats=iter_stats_seen.append,
            )
            st1 = await sess.open()
            r1 = pb.request_pb2.Request(
                handle=1, prompt_tokens=[10], stop=pb.request_pb2.StopParams(end_id=2)
            )
            rows = [r async for r in sess.submit(r1)]
            assert rows[-1].all_token_ids == [10, 2]
            assert len(lora_deltas) == 1
            assert len(iter_stats_seen) == 1 and iter_stats_seen[0].iter == 77
            assert sess.draining is True
            assert sess.capabilities.capabilities.sampling.max_num_sequences == 2
            assert len(notices_seen) == 2

            # Submitting while draining fails synchronously with ERROR_CODE_DRAINING (503)
            with pytest.raises(EngineRequestError) as exc_info:
                sess.submit(
                    pb.request_pb2.Request(
                        handle=2, prompt_tokens=[10], stop=pb.request_pb2.StopParams(end_id=2)
                    )
                )
            assert exc_info.value.code == pb.common_pb2.ERROR_CODE_DRAINING
            assert exc_info.value.http_status == HTTPStatus.SERVICE_UNAVAILABLE

            # Reconnect resets session cleanly with a new session_id
            srv.custom_request_handler = None
            st2 = await sess.reconnect()
            assert st2.session_id > st1.session_id
            assert sess.draining is False
            await sess.close()
        finally:
            await channel.close()
            await srv.stop()

    asyncio.run(_run())


def test_session_client_splits_submit_batch_by_max_submit_batch():
    async def _run() -> None:
        limits = pb.session_pb2.SessionLimits(
            max_rows_per_frame=64,
            max_frame_bytes=4 << 20,
            max_inflight_requests=64,
            max_submit_batch=2,  # force 5 requests into 3 SubmitBatch messages (2 + 2 + 1)
            max_submit_bytes=4 << 20,
            max_request_bytes=1 << 20,
            progress_interval_frames=16,
            progress_interval_ms=200,
        )
        srv = MockServeEngineServer(limits=limits)
        endpoint = await srv.start()
        channel = grpc.aio.insecure_channel(endpoint)
        try:
            sess = SessionClient(channel, endpoint=endpoint)
            await sess.open()
            streams = [
                sess.submit(
                    pb.request_pb2.Request(
                        handle=i + 1,
                        prompt_tokens=[10],
                        stop=pb.request_pb2.StopParams(end_id=2),
                    )
                )
                for i in range(5)
            ]
            for s in streams:
                rows = [r async for r in s]
                assert rows[-1].finish == pb.common_pb2.FINISH_REASON_END_ID
            assert [len(b.requests) for b in srv.received_batches] == [2, 2, 1]
            await sess.close()
        finally:
            await channel.close()
            await srv.stop()

    asyncio.run(_run())


def test_facade_beam_overwrite_perf_metrics_and_agenerate_blob_upload():
    async def _run() -> None:
        tok = MockTokenizer()
        caps = make_full_capabilities(vocab_size=len(tok), eos_token_ids=[2], bos_token_id=1)
        srv = MockServeEngineServer(capabilities=caps)

        async def beam_handler(req, ack, send_msg, frame_seq_ref):
            # Step 1: emit initial tokens for beam 0 and beam 1
            frame_seq_ref[0] += 1
            f1 = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=req.handle,
                        seq=0,
                        tokens=[10, 11],
                        replace_from=0,
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW,
                        cum_logprob=-0.8,
                        lp_sampled=[-0.4, -0.4],
                        lp_rank=[1, 2],
                        lp_topk=[[(10, -0.4)], [(11, -0.4)]],
                    ),
                    wire_codec.FrameRow(
                        handle=req.handle,
                        seq=1,
                        tokens=[10, 16],
                        replace_from=0,
                        row_flags=wire_codec.ROW_FLAG_FIRST_ROW,
                        cum_logprob=-1.0,
                        lp_sampled=[-0.4, -0.6],
                        lp_rank=[1, 3],
                        lp_topk=[[(10, -0.4)], [(16, -0.6)]],
                    ),
                ],
                frame_seq=frame_seq_ref[0],
                iter_first=1,
                acks=[ack] if ack is not None else (),
            )
            await send_msg(pb.session_pb2.ServerMessage(frame=f1))

            # Step 2: beam 0 rewrites from position 1 -> [11, 12, 2] ("Hello world") with perf metrics
            frame_seq_ref[0] += 1
            f2 = wire_codec.encode_frame(
                [
                    wire_codec.FrameRow(
                        handle=req.handle,
                        seq=0,
                        tokens=[11, 12, 2],
                        replace_from=1,
                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                        row_flags=wire_codec.ROW_FLAG_SEQ_FINAL,
                        cum_logprob=-0.6,
                        lp_sampled=[-0.2, -0.2, -0.1],
                        lp_rank=[1, 1, 1],
                        lp_topk=[[(11, -0.2)], [(12, -0.2)], [(2, -0.1)]],
                        extra=pb.output_pb2.RowExtra(
                            final_info=pb.output_pb2.FinalInfo(
                                usage=pb.output_pb2.Usage(
                                    prompt_tokens=2, completion_tokens=4, cached_tokens=1
                                ),
                                decoding=pb.output_pb2.DecodingStats(
                                    decoding_iter=2, avg_decoded_tokens_per_iter=2.0
                                ),
                                timing=pb.output_pb2.RequestTiming(
                                    host_accept_ns=1000,
                                    queue_us=500,
                                    first_scheduled_us=500,
                                    first_token_us=2000,
                                    last_token_us=5000,
                                    kv_blocks=pb.output_pb2.KvBlockStats(
                                        allocated=4, new_blocks=2, reused=2, missed=0
                                    ),
                                    kv_cache_hit_rate=1.0,
                                    first_iter=1,
                                    last_iter=2,
                                ),
                                spec=pb.output_pb2.SpecDecodingStats(
                                    total_drafted=4, total_accepted=3
                                ),
                            )
                        ),
                    ),
                    wire_codec.FrameRow(
                        handle=req.handle,
                        seq=1,
                        tokens=[16, 17, 2],
                        replace_from=1,
                        finish=pb.common_pb2.FINISH_REASON_END_ID,
                        row_flags=wire_codec.ROW_FLAG_SEQ_FINAL | wire_codec.ROW_FLAG_REQUEST_DONE,
                        cum_logprob=-1.2,
                        lp_sampled=[-0.4, -0.4, -0.2],
                        lp_rank=[1, 2, 1],
                        lp_topk=[[(16, -0.4)], [(17, -0.4)], [(2, -0.2)]],
                    ),
                ],
                frame_seq=frame_seq_ref[0],
                iter_first=2,
            )
            await send_msg(pb.session_pb2.ServerMessage(frame=f2))

        srv.custom_request_handler = beam_handler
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
            prom = facade.generate_async(
                {"prompt_token_ids": [1, 10]},
                sampling_params=BeamSP(),
                streaming=True,
            )
            res = await prom.aresult()
            assert len(res.outputs) == 2
            assert res.outputs[0].token_ids == [10, 11, 12, 2]
            assert res.outputs[0].text == "Hello world"
            assert res.outputs[1].token_ids == [10, 16, 17, 2]
            assert res.outputs[1].text == "Hellofoobar"
            assert res.outputs[0].request_perf_metrics is not None
            assert res.outputs[
                0
            ].request_perf_metrics.speculative_decoding.acceptance_rate == pytest.approx(0.75)
            assert res.outputs[
                0
            ].request_perf_metrics.kv_cache_metrics.kv_cache_hit_rate == pytest.approx(1.0)
            from tensorrt_llm.metrics.enums import MetricNames

            ttft_val = res.metrics_dict.get(MetricNames.TTFT, res.metrics_dict.get("ttft"))
            assert ttft_val == pytest.approx(0.002)

            # Test agenerate with large multimodal tensor exceeding max_inline_bytes (triggers UploadBlob!)
            srv.custom_request_handler = None
            big_px = TensorData(
                pb.common_pb2.DTYPE_F32, (32, 32), struct.pack("<1024f", *[0.5] * 1024)
            )
            prom_mm = await facade.agenerate(
                {
                    "prompt_token_ids": [1, 10, 11],
                    "multimodal_input": {
                        "mode": "preprocessed",
                        "items": [{"hash": b"x" * 32, "position": 1, "length": 1}],
                        "model_inputs": {"image.pixel_values": big_px},
                    },
                },
                sampling_params=BeamSP(n=1, best_of=1, use_beam_search=False, logprobs=None),
                streaming=False,
            )
            res_mm = await prom_mm.aresult()
            assert res_mm.outputs[0].text == "Hello world"
            # Verify the tensor was uploaded via BlobService.UploadBlob (not inlined)
            assert len(srv.blobs) >= 1
            sent_req = srv.received_batches[-1].requests[-1]
            assert sent_req.mm.model_inputs[0].tensor.WhichOneof("location") == "blob"
        finally:
            await facade.aclose()
            await srv.stop()

    asyncio.run(_run())


def test_adapt_server_enriches_server_info_maps_errors_and_preserves_visual_gen():
    async def _run() -> None:
        tok = MockTokenizer()
        caps = make_full_capabilities(vocab_size=len(tok), eos_token_ids=[2], bos_token_id=1)
        srv = MockServeEngineServer(capabilities=caps)
        endpoint = await srv.start()
        facade = ServeEngineLLM(endpoint=endpoint, tokenizer=tok)
        try:
            await facade.start(wait_ready=True, start_health_watcher=False)

            class FakeOpenAIServer:
                def __init__(self, is_visual_gen: bool = False) -> None:
                    self.app = FastAPI()
                    self._is_visual_gen = is_visual_gen
                    self._internal_disagg_auth_key = None
                    self.last_error: tuple[str, str, HTTPStatus] | None = None
                    self.app.add_api_route("/server_info", self.get_server_info, methods=["GET"])

                async def get_server_info(self) -> JSONResponse:
                    return JSONResponse({"disaggregated_params": facade.disaggregated_params})

                def create_error_response(
                    self,
                    message: str,
                    err_type: str = "BadRequestError",
                    status_code: HTTPStatus = HTTPStatus.BAD_REQUEST,
                ) -> JSONResponse:
                    self.last_error = (message, err_type, status_code)
                    return JSONResponse({"message": message}, status_code=status_code.value)

                def _create_not_supported_error(self, message: str) -> JSONResponse:
                    return JSONResponse({"message": message}, status_code=501)

            # LLM server gets enriched /server_info and EngineRequestError status preservation
            llm_server = FakeOpenAIServer(is_visual_gen=False)
            adapt_server(llm_server, facade)
            route = [
                r for r in llm_server.app.router.routes if getattr(r, "path", "") == "/server_info"
            ][0]
            resp = await route.endpoint()
            body = json.loads(resp.body)
            assert body["max_batch_size"] == 32
            assert body["tokens_per_block"] == 32
            assert body["kv_cache_hash_algo"] == "sha256"
            assert body["engine"]["kind"] == "serve_engine_v1"

            # Verify EngineRequestError status code is preserved through create_error_response
            try:
                raise EngineRequestError(pb.common_pb2.ERROR_CODE_OVERLOADED, "busy")
            except EngineRequestError as e:
                err_resp = llm_server.create_error_response(str(e))
                assert err_resp.status_code == 503
                assert llm_server.last_error is not None
                assert llm_server.last_error[2] == HTTPStatus.SERVICE_UNAVAILABLE

            # VisualGen server /server_info must NOT be rewritten
            vg_server = FakeOpenAIServer(is_visual_gen=True)
            adapt_server(vg_server, facade)
            vg_route = [
                r for r in vg_server.app.router.routes if getattr(r, "path", "") == "/server_info"
            ][0]
            vg_resp = await vg_route.endpoint()
            vg_body = json.loads(vg_resp.body)
            assert "engine" not in vg_body
        finally:
            await facade.aclose()
            await srv.stop()

    asyncio.run(_run())
