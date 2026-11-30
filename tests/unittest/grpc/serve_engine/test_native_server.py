# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parity, GIL-isolation, and backpressure tests for the native C++ nanobind gRPC server."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import grpc
import pytest
from conftest import FakeLLM, FakeOutput, FakeRequestHandle, FakeResult
from grpc_health.v1 import health_pb2, health_pb2_grpc

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec
from tensorrt_llm.grpc.serve_engine import ServeEngineServer, is_native_available

# grpc.aio's CyGRPC poller thread (_poll_wrapper) outlives individual asyncio.run() loops.
pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.threadleak(enabled=False),
    pytest.mark.skipif(
        not is_native_available(),
        reason="Native nanobind C++ gRPC module (_serve_engine_native) not built",
    ),
]


async def _run_single_prompt(
    address: str, prompt_tokens: list[int], max_tokens: int = 4
) -> tuple[list[int], int]:
    async with grpc.aio.insecure_channel(address) as ch:
        stub = pb.session_pb2_grpc.SessionServiceStub(ch)
        out_q: asyncio.Queue[Any] = asyncio.Queue()

        async def _req_iter():
            while True:
                item = await out_q.get()
                if item is None:
                    return
                yield item

        stream = stub.Stream(_req_iter())
        await out_q.put(
            pb.session_pb2.ClientMessage(
                open=pb.session_pb2.SessionOpen(
                    version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
                    frontend_label="test-native",
                )
            )
        )
        accepted = await stream.read()
        assert accepted.WhichOneof("payload") == "accepted"

        await out_q.put(
            pb.session_pb2.ClientMessage(
                submit_batch=pb.session_pb2.SubmitBatch(
                    requests=[
                        pb.request_pb2.Request(
                            handle=101,
                            prompt_tokens=prompt_tokens,
                            streaming=True,
                            stop=pb.request_pb2.StopParams(max_tokens=max_tokens, end_id=2),
                        )
                    ],
                )
            )
        )

        tokens: list[int] = []
        finish_reason = 0
        while True:
            msg = await stream.read()
            if msg == grpc.aio.EOF:
                break
            kind = msg.WhichOneof("payload")
            if kind == "frame":
                rows = wire_codec.decode_frame(msg.frame)
                for row in rows:
                    if row.handle == 101:
                        tokens.extend(row.tokens)
                        if row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                            finish_reason = row.finish
                            await out_q.put(
                                pb.session_pb2.ClientMessage(
                                    progress=pb.session_pb2.Progress(
                                        consumed_frame_seq=msg.frame.frame_seq
                                    )
                                )
                            )
                            await out_q.put(None)
                            return tokens, finish_reason
                await out_q.put(
                    pb.session_pb2.ClientMessage(
                        progress=pb.session_pb2.Progress(consumed_frame_seq=msg.frame.frame_seq)
                    )
                )
        return tokens, finish_reason


def test_native_cpp_matches_python_parity() -> None:
    """C++ nanobind gRPC server produces identical outputs and RPC behavior to Python reference."""

    async def _run() -> None:
        steps = [
            FakeResult(
                prompt_token_ids=[1, 2, 3], outputs=[FakeOutput(index=0, token_ids=[11])], iter=1
            ),
            FakeResult(
                prompt_token_ids=[1, 2, 3],
                outputs=[FakeOutput(index=0, token_ids=[11, 12])],
                iter=2,
            ),
            FakeResult(
                prompt_token_ids=[1, 2, 3],
                outputs=[FakeOutput(index=0, token_ids=[11, 12, 13], finish_reason="length")],
                finished=True,
                iter=3,
            ),
        ]

        llm_py = FakeLLM()
        llm_cpp = FakeLLM()
        llm_py.custom_handler = lambda _inp, **_kw: FakeRequestHandle(steps)
        llm_cpp.custom_handler = lambda _inp, **_kw: FakeRequestHandle(steps)

        srv_py = ServeEngineServer(
            "127.0.0.1", 0, llm_py, model="parity-model", server_impl="python"
        )
        srv_cpp = ServeEngineServer(
            "127.0.0.1", 0, llm_cpp, model="parity-model", server_impl="cpp"
        )
        assert srv_py.server_impl == "python"
        assert srv_cpp.server_impl == "cpp"

        await srv_py.start()
        await srv_cpp.start()
        try:
            toks_py, fin_py = await _run_single_prompt(srv_py.address, [1, 2, 3], max_tokens=3)
            toks_cpp, fin_cpp = await _run_single_prompt(srv_cpp.address, [1, 2, 3], max_tokens=3)
            assert toks_cpp == toks_py == [11, 12, 13]
            assert fin_cpp == fin_py == pb.common_pb2.FINISH_REASON_LENGTH

            # Verify GetInfo + Health + grpc.health.v1 + BlobService on C++ server.
            async with grpc.aio.insecure_channel(srv_cpp.address) as ch:
                ctl = pb.control_pb2_grpc.ControlServiceStub(ch)
                hlth = health_pb2_grpc.HealthStub(ch)
                blob = pb.control_pb2_grpc.BlobServiceStub(ch)

                info = await ctl.GetInfo(pb.control_pb2.GetInfoRequest())
                assert info.server.host_build == "trtllm-serve-engine-cpp"
                assert info.capabilities.model.name == "parity-model"

                h_std = await hlth.Check(health_pb2.HealthCheckRequest(service="readiness"))
                assert h_std.status == health_pb2.HealthCheckResponse.SERVING

                h_ctl = await ctl.Health(pb.control_pb2.HealthRequest(probe=False))
                assert h_ctl.state == pb.control_pb2.HEALTH_STATE_SERVING

                # Wait briefly for cached GetLoad snapshot to populate, then fetch GetLoad.
                await asyncio.sleep(0.05)
                load = await ctl.GetLoad(pb.control_pb2.GetLoadRequest())
                assert load.sampled_at_unix_nanos > 0

                # UploadBlob + FetchBlob + ReleaseBlobs through C++ client/server streams.
                payload = b"hello-native-cpp-blob-payload" * 1024

                async def _upload_chunks():
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(
                            session_id=77,
                            total_size=len(payload),
                        )
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=payload[:4096])
                    yield pb.control_pb2.UploadBlobRequest(chunk=payload[4096:])

                up_resp = await blob.UploadBlob(_upload_chunks())
                assert up_resp.blob.blob_id > 0

                fetched = bytearray()
                async for chnk in blob.FetchBlob(
                    pb.control_pb2.FetchBlobRequest(session_id=77, blob_id=up_resp.blob.blob_id)
                ):
                    fetched.extend(chnk.data)
                assert bytes(fetched) == payload

                rel = await blob.ReleaseBlobs(
                    pb.control_pb2.ReleaseBlobsRequest(
                        session_id=77, blob_ids=[up_resp.blob.blob_id]
                    )
                )
                assert rel.released_count == 1
        finally:
            await srv_py.stop(grace=1.0)
            await srv_cpp.stop(grace=1.0)

    asyncio.run(_run())


def test_native_cpp_health_and_load_bypass_gil() -> None:
    """Verify health and cached GetLoad respond in milliseconds even while the Python GIL is held."""

    async def _run() -> None:
        llm = FakeLLM()
        srv = ServeEngineServer("127.0.0.1", 0, llm, model="gil-test", server_impl="cpp")
        await srv.start()
        try:
            # Allow initial GetLoad snapshot to publish.
            await asyncio.sleep(0.35)
            addr = srv.address

            results: dict[str, Any] = {}

            def _probe_from_thread() -> None:
                # Give the main thread 50ms to enter a pure-Python GIL-hogging spin.
                time.sleep(0.05)
                with grpc.insecure_channel(addr) as ch:
                    hlth = health_pb2_grpc.HealthStub(ch)
                    ctl = pb.control_pb2_grpc.ControlServiceStub(ch)
                    t0 = time.monotonic()
                    r1 = hlth.Check(health_pb2.HealthCheckRequest(service="readiness"), timeout=1.0)
                    t1 = time.monotonic()
                    r2 = ctl.Health(pb.control_pb2.HealthRequest(probe=False), timeout=1.0)
                    t2 = time.monotonic()
                    r3 = ctl.GetLoad(pb.control_pb2.GetLoadRequest(), timeout=1.0)
                    t3 = time.monotonic()
                    results["std_health_status"] = r1.status
                    results["std_health_ms"] = (t1 - t0) * 1000.0
                    results["ctl_health_state"] = r2.state
                    results["ctl_health_ms"] = (t2 - t1) * 1000.0
                    results["load_ts"] = r3.sampled_at_unix_nanos
                    results["load_ms"] = (t3 - t2) * 1000.0

            t = threading.Thread(target=_probe_from_thread)
            t.start()

            # Block the asyncio event loop completely for 400ms (simulating heavy Python step work).
            deadline = time.monotonic() + 0.40
            acc = 0
            while time.monotonic() < deadline:
                acc += 1
            _ = acc

            t.join(timeout=3.0)
            assert not t.is_alive()
            assert results["std_health_status"] == health_pb2.HealthCheckResponse.SERVING
            assert results["ctl_health_state"] == pb.control_pb2.HEALTH_STATE_SERVING
            assert results["load_ts"] > 0
            # All three RPCs completed well before the 400ms event-loop block ended.
            assert results["std_health_ms"] < 150.0
            assert results["ctl_health_ms"] < 150.0
            assert results["load_ms"] < 150.0
        finally:
            await srv.stop(grace=1.0)

    asyncio.run(_run())


def test_native_cpp_getload_counters_visible_immediately_without_sleep() -> None:
    """disagg_counters must sync immediately into the C++ GetLoad snapshot on request acceptance."""

    async def _run() -> None:
        steps = [
            FakeResult(
                prompt_token_ids=[1, 2],
                outputs=[FakeOutput(index=0, token_ids=[11], finish_reason="length")],
                finished=True,
                iter=1,
            ),
        ]
        llm = FakeLLM()
        llm.custom_handler = lambda _inp, **_kw: FakeRequestHandle(steps)
        srv = ServeEngineServer("127.0.0.1", 0, llm, model="counter-sync-test", server_impl="cpp")
        await srv.start()
        try:
            # Wait for the initial 0-count LoadInfo snapshot to land in C++ cache so the
            # fast path is active BEFORE the request arrives (same race as fast GPU tests).
            await asyncio.sleep(0.05)
            async with grpc.aio.insecure_channel(srv.address) as ch:
                ctl = pb.control_pb2_grpc.ControlServiceStub(ch)
                before = await ctl.GetLoad(pb.control_pb2.GetLoadRequest())
                assert before.disagg.accepted_aggregated == 0

                toks, fin = await _run_single_prompt(srv.address, [1, 2], max_tokens=1)
                assert toks == [11]
                assert fin == pb.common_pb2.FINISH_REASON_LENGTH

                # Query GetLoad IMMEDIATELY (zero sleep, well within the 0.25s periodic refresh).
                after = await ctl.GetLoad(pb.control_pb2.GetLoadRequest())
                assert after.disagg.accepted_aggregated == 1
        finally:
            await srv.stop(grace=1.0)

    asyncio.run(_run())
