# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end gRPC tests for SessionService.Stream covering Table 3-1 families 1..13."""

from __future__ import annotations

import asyncio
import struct
import types
from typing import Any

import grpc
import pytest
from conftest import (
    FakeLLM,
    FakeOutput,
    FakeRequestHandle,
    FakeResult,
    make_basic_request,
    make_raw_tensor_dict,
    run_async,
)

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec
from tensorrt_llm.grpc.serve_engine.server import ServeEngineServer

# grpc.aio's CyGRPC poller thread (_poll_wrapper) outlives individual asyncio.run() loops.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


async def _open_session(
    stub: Any,
    *,
    major: int = 1,
    minor: int = 1,
    deliveries: list[int] | None = None,
    want_iteration_stats: bool = False,
    max_inline_tensor_bytes: int = 0,
):
    call = stub.Stream()
    pref = pb.session_pb2.SessionPreferences(
        tensor_delivery=deliveries or [],
        max_inline_tensor_bytes=max_inline_tensor_bytes,
        want_iteration_stats=want_iteration_stats,
    )
    await call.write(
        pb.session_pb2.ClientMessage(
            open=pb.session_pb2.SessionOpen(
                version=pb.common_pb2.ProtocolVersion(major=major, minor=minor),
                frontend_label="pytest-client",
                want=pref,
            )
        )
    )
    first = await call.read()
    return call, first


def test_handshake_version_negotiation_and_major_mismatch() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        server = ServeEngineServer("127.0.0.1", 0, llm, "m1", health_check_interval_s=0)
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = pb.session_pb2_grpc.SessionServiceStub(ch)

                # Major != 1 -> FAILED_PRECONDITION
                call = stub.Stream()
                await call.write(
                    pb.session_pb2.ClientMessage(
                        open=pb.session_pb2.SessionOpen(
                            version=pb.common_pb2.ProtocolVersion(major=2, minor=0)
                        )
                    )
                )
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await call.read()
                assert exc_info.value.code() == grpc.StatusCode.FAILED_PRECONDITION

                # First message not SessionOpen -> INVALID_ARGUMENT
                call2 = stub.Stream()
                await call2.write(
                    pb.session_pb2.ClientMessage(
                        progress=pb.session_pb2.Progress(consumed_frame_seq=0)
                    )
                )
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await call2.read()
                assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT

                # Valid v1.0 client negotiates effective_minor=0 and strips v1.1 P-3/P-4.
                call3, first3 = await _open_session(stub, major=1, minor=0)
                assert first3.WhichOneof("payload") == "accepted"
                assert first3.accepted.version.major == 1
                assert first3.accepted.version.minor == 0
                assert first3.accepted.capabilities.mm.image_routing_version == 0
                assert first3.accepted.session_id >= 1
                assert first3.accepted.limits.max_rows_per_frame > 0
                assert first3.accepted.limits.progress_interval_ms > 0
                assert first3.accepted.host_clock_ns > 0
                await call3.done_writing()
                assert await call3.read() == grpc.aio.EOF

                # Valid v1.5 client negotiates effective_minor=1 (min(5, 1)).
                call4, first4 = await _open_session(stub, major=1, minor=5)
                assert first4.accepted.version.minor == 1
                assert first4.accepted.capabilities.mm.image_routing_version == 1
                await call4.done_writing()
                assert await call4.read() == grpc.aio.EOF
        finally:
            await server.stop()

    run_async(_run())


def test_submit_ack_o1_ordering_and_mixed_batch_with_rejections() -> None:
    async def _run() -> None:
        llm = FakeLLM(disagg_backend="nixl")
        server = ServeEngineServer("127.0.0.1", 0, llm, "m-mix", health_check_interval_s=0)
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = pb.session_pb2_grpc.SessionServiceStub(ch)
                call, first = await _open_session(stub)
                assert first.WhichOneof("payload") == "accepted"

                # Mixed batch: AGGREGATED + CONTEXT_ONLY + invalid (missing end_id) + duplicate handle
                req_agg = make_basic_request(handle=1, streaming=True, max_tokens=2)
                req_ctx = make_basic_request(
                    handle=2,
                    phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                    disagg=pb.request_pb2.DisaggParams(
                        request_id=(1 << 41) + 7,
                        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                    ),
                )
                req_bad = pb.request_pb2.Request(
                    handle=3, prompt_tokens=[1, 2], stop=pb.request_pb2.StopParams()
                )
                req_dup = make_basic_request(handle=1, max_tokens=2)

                await call.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(
                            requests=[req_agg, req_ctx, req_bad, req_dup]
                        )
                    )
                )

                ack_seen = False
                seen_rows_before_ack = False
                rows_by_handle: dict[int, list[wire_codec.FrameRow]] = {1: [], 2: []}
                done_handles: set[int] = set()

                while len(done_handles) < 2:
                    msg = await call.read()
                    assert msg != grpc.aio.EOF
                    kind = msg.WhichOneof("payload")
                    if kind == "submit_ack":
                        ack = msg.submit_ack
                        assert ack.batch_seq == 1
                        assert {r.handle: r.error.code for r in ack.rejected} == {
                            3: pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                            1: pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE,
                        }
                        ack_seen = True
                    elif kind == "frame":
                        fr = msg.frame
                        if fr.acks:
                            ack_seen = True
                            ack = fr.acks[0]
                            assert ack.batch_seq == 1
                        if not ack_seen:
                            seen_rows_before_ack = True
                        for r in wire_codec.decode_frame(fr):
                            assert r.handle in (1, 2)
                            rows_by_handle[r.handle].append(r)
                            if r.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                                done_handles.add(r.handle)

                assert ack_seen is True
                assert seen_rows_before_ack is False  # Strict O1 invariant!

                # Handle 2 (CONTEXT_ONLY) ended with CONTEXT_DONE + unsigned SignedHandoff.
                ctx_rows = rows_by_handle[2]
                assert len(ctx_rows) == 1
                assert ctx_rows[0].finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE
                assert ctx_rows[0].tokens == []
                assert ctx_rows[0].extra.HasField("handoff")
                assert ctx_rows[0].extra.handoff.mac == b""
                ho = wire_codec.verify_and_unpack_handoff(ctx_rows[0].extra.handoff)
                assert ho.disagg_request_id == (1 << 41) + 7
                assert ho.ctx_endpoint == "tcp://127.0.0.1:9500"
                assert list(ho.first_gen_tokens) == [42]

                # Now send GENERATION_ONLY using that exact SignedHandoff.
                req_gen = make_basic_request(
                    handle=20,
                    phase=pb.common_pb2.PHASE_GENERATION_ONLY,
                    streaming=False,
                    max_tokens=2,
                    disagg=pb.request_pb2.DisaggParams(
                        request_id=ho.disagg_request_id,
                        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                        handoff=ctx_rows[0].extra.handoff,
                        prefill_usage=ctx_rows[0].extra.final_info.prefill_usage,
                    ),
                )
                await call.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(requests=[req_gen])
                    )
                )

                gen_rows: list[wire_codec.FrameRow] = []
                while True:
                    msg = await call.read()
                    if msg.WhichOneof("payload") == "frame":
                        for r in wire_codec.decode_frame(msg.frame):
                            if r.handle == 20:
                                gen_rows.append(r)
                        if gen_rows and (gen_rows[-1].row_flags & wire_codec.ROW_FLAG_REQUEST_DONE):
                            break
                assert len(gen_rows) == 1
                assert gen_rows[0].tokens == [10, 11]
                # Verify FakeLLM received mapped DisaggregatedParams on gen leg.
                gen_call = llm.submitted_calls[-1]
                assert gen_call["disaggregated_params"].request_type == "generation_only"
                assert gen_call["disaggregated_params"].ctx_info_endpoint == "tcp://127.0.0.1:9500"
                assert gen_call["disaggregated_params"].first_gen_tokens == [42]

                await call.done_writing()
                assert await call.read() == grpc.aio.EOF
        finally:
            await server.stop()

    run_async(_run())


def test_columnar_frame_stop_index_beam_replace_from_and_n_gt_1() -> None:
    async def _run() -> None:
        llm = FakeLLM(max_beam_width=2)

        def _handler(inputs, **kwargs):
            sp = kwargs["sampling_params"]
            if sp.use_beam_search:
                # Step 1: 2 beams [100], [200]; Step 2: beam 0 replaces from index 0 with [200, 201].
                return FakeRequestHandle(
                    [
                        FakeResult(
                            prompt_token_ids=inputs["prompt_token_ids"],
                            iter=1,
                            decoding_iter=1,
                            outputs=[
                                FakeOutput(
                                    index=0,
                                    token_ids=[100],
                                    replace_from=0,
                                    cumulative_logprob=-0.5,
                                    logprobs=[{100: {"logprob": -0.5, "rank": 1}}],
                                ),
                                FakeOutput(
                                    index=1,
                                    token_ids=[200],
                                    replace_from=0,
                                    cumulative_logprob=-0.6,
                                    logprobs=[{200: {"logprob": -0.6, "rank": 2}}],
                                ),
                            ],
                        ),
                        FakeResult(
                            prompt_token_ids=inputs["prompt_token_ids"],
                            iter=2,
                            decoding_iter=2,
                            finished=True,
                            outputs=[
                                FakeOutput(
                                    index=0,
                                    token_ids=[200, 201],
                                    replace_from=0,
                                    finish_reason="length",
                                    cumulative_logprob=-0.9,
                                    logprobs=[
                                        {200: {"logprob": -0.4, "rank": 1}},
                                        {201: {"logprob": -0.5, "rank": 1}},
                                    ],
                                ),
                                FakeOutput(
                                    index=1,
                                    token_ids=[100, 102],
                                    replace_from=0,
                                    finish_reason="length",
                                    cumulative_logprob=-1.2,
                                    logprobs=[
                                        {100: {"logprob": -0.5, "rank": 1}},
                                        {102: {"logprob": -0.7, "rank": 3}},
                                    ],
                                ),
                            ],
                        ),
                    ]
                )
            # Stop sequence test: emits tokens ending with stop sequence [50, 51]; engine must NOT strip!
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        iter=1,
                        decoding_iter=1,
                        finished=True,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[11, 50, 51],
                                finish_reason="stop",
                                cumulative_logprob=-0.3,
                            )
                        ],
                    )
                ]
            )

        llm.custom_handler = _handler
        server = ServeEngineServer("127.0.0.1", 0, llm, "m-beam", health_check_interval_s=0)
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = pb.session_pb2_grpc.SessionServiceStub(ch)
                call, _ = await _open_session(stub)

                # 1) Beam request (beam_width=2 matches CAP-04 VALUES{2}).
                req_beam = make_basic_request(
                    handle=10,
                    streaming=True,
                    max_tokens=2,
                    sampling=pb.request_pb2.SamplingParams(beam_width=2),
                    output=pb.request_pb2.OutputOptions(logprobs=0, logprob_rank=True),
                )
                await call.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(requests=[req_beam])
                    )
                )
                beam_rows: list[wire_codec.FrameRow] = []
                while True:
                    msg = await call.read()
                    if msg.WhichOneof("payload") == "frame":
                        beam_rows.extend(wire_codec.decode_frame(msg.frame))
                        if beam_rows and (
                            beam_rows[-1].row_flags & wire_codec.ROW_FLAG_REQUEST_DONE
                        ):
                            break

                assert len(beam_rows) == 4
                assert all(r.replace_from == 0 for r in beam_rows)
                assert {r.seq for r in beam_rows} == {0, 1}
                # Step 2 beam 0 overwrites from index 0 with [200, 201].
                final_b0 = [
                    r
                    for r in beam_rows
                    if r.seq == 0 and (r.row_flags & wire_codec.ROW_FLAG_SEQ_FINAL)
                ][0]
                assert final_b0.tokens == [200, 201]
                assert final_b0.lp_rank == [1, 1]
                assert final_b0.cum_logprob == pytest.approx(-0.9)

                # 2) Stop sequence match: returns STOP_SEQUENCE + minimum matching stop_index without stripping tokens.
                req_stop = make_basic_request(
                    handle=11,
                    streaming=False,
                    max_tokens=5,
                    sampling=pb.request_pb2.SamplingParams(beam_width=2),
                )
                # Use a beam=1 server for stop sequence test below:
                await call.done_writing()
                assert await call.read() == grpc.aio.EOF
        finally:
            await server.stop()

        # Stop sequence + n>1 test on max_beam_width=1 engine.
        llm2 = FakeLLM(max_beam_width=1)

        def _handler2(inputs, **kwargs):
            sp = kwargs["sampling_params"]
            if sp.n > 1:
                return FakeRequestHandle(
                    [
                        FakeResult(
                            prompt_token_ids=inputs["prompt_token_ids"],
                            iter=1,
                            decoding_iter=1,
                            finished=True,
                            outputs=[
                                FakeOutput(
                                    index=0,
                                    token_ids=[11, 12],
                                    finish_reason="length",
                                    cumulative_logprob=-0.4,
                                ),
                                FakeOutput(
                                    index=1,
                                    token_ids=[21, 22],
                                    finish_reason="length",
                                    cumulative_logprob=-0.2,
                                ),
                            ],
                        )
                    ]
                )
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        iter=1,
                        decoding_iter=1,
                        finished=True,
                        outputs=[FakeOutput(index=0, token_ids=[11, 50, 51], finish_reason="stop")],
                    )
                ]
            )

        llm2.custom_handler = _handler2
        s2 = ServeEngineServer("127.0.0.1", 0, llm2, "m-stop", health_check_interval_s=0)
        await s2.start()
        try:
            async with grpc.aio.insecure_channel(s2.address) as ch:
                stub = pb.session_pb2_grpc.SessionServiceStub(ch)
                call, _ = await _open_session(stub)

                req_stop = make_basic_request(
                    handle=1,
                    streaming=False,
                    max_tokens=5,
                    stop=pb.request_pb2.StopParams(
                        end_id=2,
                        max_tokens=5,
                        sequences=[
                            pb.common_pb2.TokenSeq(tokens=[99]),
                            pb.common_pb2.TokenSeq(tokens=[50, 51]),  # index 1
                            pb.common_pb2.TokenSeq(tokens=[51]),  # index 2 (also matches)
                        ],
                    ),
                )
                req_n2 = make_basic_request(
                    handle=2,
                    streaming=False,
                    max_tokens=2,
                    sampling=pb.request_pb2.SamplingParams(num_sequences=2, temperature=0.8),
                )
                await call.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(requests=[req_stop, req_n2])
                    )
                )
                rows_1 = []
                rows_2 = []
                done = set()
                while len(done) < 2:
                    msg = await call.read()
                    if msg.WhichOneof("payload") == "frame":
                        for r in wire_codec.decode_frame(msg.frame):
                            if r.handle == 1:
                                rows_1.append(r)
                            elif r.handle == 2:
                                rows_2.append(r)
                            if r.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                                done.add(r.handle)

                assert len(rows_1) == 1
                assert rows_1[0].tokens == [11, 50, 51]  # NOT stripped!
                assert rows_1[0].finish == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
                assert rows_1[0].stop_index == 1  # minimum matching index among {1, 2}
                assert rows_1[0].extra.final_info.usage.completion_tokens == 3

                assert len(rows_2) == 2
                assert {r.seq for r in rows_2} == {0, 1}
                await call.done_writing()
                assert await call.read() == grpc.aio.EOF
        finally:
            await s2.stop()

    run_async(_run())


def test_prompt_logprobs_chunking_tensors_timing_and_spec_stats() -> None:
    async def _run() -> None:
        llm = FakeLLM(vocab_size=64, max_seq_len=256)

        def _handler(inputs, **kwargs):
            ptoks = inputs["prompt_token_ids"]
            # Large prompt_logprobs list (top-4 per token) to trigger chunking under small max_frame_bytes.
            plp = [
                {
                    t: {"logprob": -0.2, "rank": 1},
                    (t + 1) % 64: {"logprob": -1.1, "rank": 2},
                    (t + 2) % 64: {"logprob": -2.2, "rank": 3},
                    (t + 3) % 64: {"logprob": -3.3, "rank": 4},
                }
                for t in ptoks
            ]
            ctx_logits = make_raw_tensor_dict(
                pb.common_pb2.DTYPE_F32, [len(ptoks), 4], [0.1] * (len(ptoks) * 4)
            )
            gen_step_1 = make_raw_tensor_dict(pb.common_pb2.DTYPE_F32, [1, 4], [1.0, 2.0, 3.0, 4.0])
            gen_step_2 = make_raw_tensor_dict(pb.common_pb2.DTYPE_F32, [1, 4], [5.0, 6.0, 7.0, 8.0])
            routed = make_raw_tensor_dict(
                pb.common_pb2.DTYPE_I16, [4, 2], [0, 1, 2, 3, -1, -1, 1, 0]
            )
            tb = {
                "steps": [
                    {
                        "iter": 1,
                        "forward_start_us": 10,
                        "forward_end_us": 50,
                        "sample_start_us": 50,
                        "sample_end_us": 60,
                        "token_us": 60,
                        "gpu_forward_ms": 0.04,
                    }
                ],
                "ctx_gpu_forward_ms": 0.12,
            }
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=ptoks,
                        iter=1,
                        decoding_iter=1,
                        cached_tokens=2,
                        context_logits=ctx_logits,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[10],
                                prompt_logprobs=plp,
                                logprobs=[
                                    {
                                        10: {"logprob": -0.1, "rank": 1},
                                        11: {"logprob": -0.9, "rank": 2},
                                    }
                                ],
                                generation_logits_diff=gen_step_1,
                                cached_tokens=2,
                                decoding_iter=1,
                            )
                        ],
                    ),
                    FakeResult(
                        prompt_token_ids=ptoks,
                        iter=2,
                        decoding_iter=2,
                        cached_tokens=2,
                        finished=True,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[10, 11],
                                finish_reason="length",
                                logprobs=[
                                    {
                                        10: {"logprob": -0.1, "rank": 1},
                                        11: {"logprob": -0.9, "rank": 2},
                                    },
                                    {
                                        11: {"logprob": -0.3, "rank": 1},
                                        12: {"logprob": -1.2, "rank": 2},
                                    },
                                ],
                                generation_logits_diff=gen_step_2,
                                routed_experts=routed,
                                time_breakdown=tb,
                                _spec_dec_counters={
                                    "drafted_per_pos": [2, 1],
                                    "accepted_per_pos": [2, 0],
                                    "total_drafted": 3,
                                    "total_accepted": 2,
                                },
                                cached_tokens=2,
                                decoding_iter=2,
                                diag={"note": "ok"},
                            )
                        ],
                    ),
                ]
            )

        llm.custom_handler = _handler
        server = ServeEngineServer(
            "127.0.0.1",
            0,
            llm,
            "m-rich",
            limits_overrides={"max_frame_bytes": 1200, "max_inline_tensor_bytes": 128},
            health_check_interval_s=0,
        )
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = pb.session_pb2_grpc.SessionServiceStub(ch)
                blob_stub = pb.control_pb2_grpc.BlobServiceStub(ch)
                call, acc = await _open_session(
                    stub,
                    deliveries=[
                        pb.common_pb2.TENSOR_DELIVERY_INLINE,
                        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
                    ],
                )
                session_id = acc.accepted.session_id

                prompt_toks = [i % 60 for i in range(40)]
                req = make_basic_request(
                    handle=5,
                    prompt_tokens=prompt_toks,
                    streaming=True,
                    max_tokens=2,
                    output=pb.request_pb2.OutputOptions(
                        logprobs=2,
                        logprob_rank=True,
                        prompt_logprobs=4,
                        tensors=pb.request_pb2.TensorOutputRequest(
                            context_logits=True,
                            generation_logits=True,
                            routed_experts=True,
                        ),
                        metrics=pb.request_pb2.MetricsRequest(
                            perf=True, time_breakdown=True, decoding_stats=True
                        ),
                    ),
                )
                await call.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(requests=[req])
                    )
                )

                rows: list[wire_codec.FrameRow] = []
                while True:
                    msg = await call.read()
                    if msg.WhichOneof("payload") == "frame":
                        rows.extend(wire_codec.decode_frame(msg.frame))
                        if rows and (rows[-1].row_flags & wire_codec.ROW_FLAG_REQUEST_DONE):
                            break

                # Verify PromptLogprobs was chunked across > 1 chunks and covers all 40 positions!
                plp_chunks = [
                    r.extra.prompt_info.prompt_logprobs
                    for r in rows
                    if r.extra is not None
                    and r.extra.HasField("prompt_info")
                    and r.extra.prompt_info.HasField("prompt_logprobs")
                ]
                assert len(plp_chunks) >= 2
                assert sum(c.count for c in plp_chunks) == 40
                assert all(c.has_more is True for c in plp_chunks[:-1])
                assert plp_chunks[-1].has_more is False
                # Verify monotonically contiguous start offsets.
                expected_start = 0
                for c in plp_chunks:
                    assert c.start == expected_start
                    expected_start += c.count

                # Verify streaming generation_logits append-only segment on RowExtra.tensors[]
                # (first step has ref, second step omits ref and carries token_range [1, 2)).
                gen_tensors = [
                    out_tensor
                    for r in rows
                    if r.extra is not None
                    for out_tensor in r.extra.tensors
                    if out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS
                ]
                assert len(gen_tensors) == 2
                assert gen_tensors[0].HasField("ref")
                assert gen_tensors[0].token_range.begin == 0 and gen_tensors[0].token_range.end == 1
                assert not gen_tensors[1].HasField("ref")
                assert gen_tensors[1].token_range.begin == 1 and gen_tensors[1].token_range.end == 2

                # Fetch the accumulated append-only generation_logits blob via BlobService!
                seg_blob_id = gen_tensors[0].ref.blob.blob_id
                fetched = bytearray()
                async for c in blob_stub.FetchBlob(
                    pb.control_pb2.FetchBlobRequest(session_id=session_id, blob_id=seg_blob_id)
                ):
                    fetched.extend(c.data)
                vals = list(struct.unpack("<8f", bytes(fetched)))
                assert vals == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]

                # Verify FinalInfo: usage, timing, time_breakdown, spec, routed_experts, diag.
                final_row = [r for r in rows if r.row_flags & wire_codec.ROW_FLAG_SEQ_FINAL][0]
                fi = final_row.extra.final_info
                assert fi.usage.prompt_tokens == 40
                assert fi.usage.completion_tokens == 2
                assert fi.usage.cached_tokens == 2
                assert fi.decoding.decoding_iter == 2
                assert fi.spec.total_drafted == 3 and fi.spec.total_accepted == 2
                assert fi.HasField("timing") and fi.timing.host_accept_ns > 0
                assert fi.HasField("time_breakdown") and len(fi.time_breakdown.steps) == 1
                assert any(
                    t.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS for t in fi.tensors
                )
                assert fi.diag.ext_namespace == "diag"

                await call.done_writing()
                assert await call.read() == grpc.aio.EOF
                # Session close automatically releases all session blobs!
                assert server.blob_store.session_used_bytes(session_id) == 0
        finally:
            await server.stop()

    run_async(_run())


def test_cancel_batch_single_and_all() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        gate = asyncio.Event()
        handles_created: list[FakeRequestHandle] = []

        def _handler(inputs, **kwargs):
            h = FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        iter=1,
                        outputs=[FakeOutput(index=0, token_ids=[10])],
                    ),
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        iter=2,
                        finished=True,
                        outputs=[FakeOutput(index=0, token_ids=[10, 11], finish_reason="length")],
                    ),
                ],
                gate=gate,
            )
            handles_created.append(h)
            return h

        llm.custom_handler = _handler
        server = ServeEngineServer("127.0.0.1", 0, llm, "m-cancel", health_check_interval_s=0)
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = pb.session_pb2_grpc.SessionServiceStub(ch)
                call, _ = await _open_session(stub)

                await call.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(
                            requests=[
                                make_basic_request(handle=1),
                                make_basic_request(handle=2),
                                make_basic_request(handle=3),
                            ]
                        )
                    )
                )
                # Read SubmitAck
                ack_msg = await call.read()
                assert ack_msg.WhichOneof("payload") == "submit_ack"

                # Cancel handle 1 specifically (plus an unknown handle 999 -> idempotent no-op).
                await call.write(
                    pb.session_pb2.ClientMessage(
                        cancel_batch=pb.session_pb2.CancelBatch(
                            cancels=[
                                pb.session_pb2.CancelItem(
                                    handle=1,
                                    reason=pb.common_pb2.CANCEL_REASON_STOP_STRING,
                                ),
                                pb.session_pb2.CancelItem(
                                    handle=999,
                                    reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED,
                                ),
                            ]
                        )
                    )
                )

                # Cancel remaining with all=True.
                await call.write(
                    pb.session_pb2.ClientMessage(
                        cancel_batch=pb.session_pb2.CancelBatch(
                            all=True,
                            all_reason=pb.common_pb2.CANCEL_REASON_DEADLINE,
                        )
                    )
                )

                cancelled_rows: dict[int, wire_codec.FrameRow] = {}
                while len(cancelled_rows) < 3:
                    msg = await call.read()
                    if msg.WhichOneof("payload") == "frame":
                        for r in wire_codec.decode_frame(msg.frame):
                            if r.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                                cancelled_rows[r.handle] = r

                assert cancelled_rows[1].finish == pb.common_pb2.FINISH_REASON_CANCELLED
                assert (
                    cancelled_rows[1].extra.final_info.cancel_reason
                    == pb.common_pb2.CANCEL_REASON_STOP_STRING
                )
                assert cancelled_rows[2].finish == pb.common_pb2.FINISH_REASON_CANCELLED
                assert (
                    cancelled_rows[2].extra.final_info.cancel_reason
                    == pb.common_pb2.CANCEL_REASON_DEADLINE
                )
                assert cancelled_rows[3].finish == pb.common_pb2.FINISH_REASON_CANCELLED
                assert all(h.aborted for h in handles_created)

                await call.done_writing()
                assert await call.read() == grpc.aio.EOF
        finally:
            await server.stop()

    run_async(_run())


def test_progress_coalescing_soft_overload_hard_cutoff_and_notice_barrier() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        server = ServeEngineServer(
            "127.0.0.1",
            0,
            llm,
            "m-bp",
            limits_overrides={
                "merge_unconsumed_frames": 2,
                "merge_unconsumed_bytes": 200,
                "session_soft_unconsumed_bytes": 400,
                "session_hard_unconsumed_bytes": 1200,
                "session_stall_timeout_ms": 60_000,
            },
            health_check_interval_s=0,
        )
        await server.start()
        try:
            # 1) Direct unit check on session outbox: coalescing never crosses SessionNotice barrier.
            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = pb.session_pb2_grpc.SessionServiceStub(ch)
                call, acc = await _open_session(stub, want_iteration_stats=True)
                sid = acc.accepted.session_id
                sess = server.session_servicer._sessions[sid]

                # Trigger backlog coalescing state artificially (unconsumed_frames >= 2).
                sess.emitted_frame_seq = 5
                sess.consumed_frame_seq = 0
                r1 = wire_codec.FrameRow(handle=1, tokens=[1])
                r2 = wire_codec.FrameRow(handle=2, tokens=[2])
                r3 = wire_codec.FrameRow(handle=3, tokens=[3])
                sess.enqueue_rows([r1], iter_no=10)
                sess.enqueue_rows([r2], iter_no=11)
                sess.enqueue_notice(
                    pb.session_pb2.SessionNotice(
                        kind=pb.session_pb2.SESSION_NOTICE_KIND_CAPABILITIES_CHANGED,
                        message="barrier",
                    )
                )
                sess.enqueue_rows([r3], iter_no=12)

                # First message: coalesced Frame covering iter 10..11 (rows 1 & 2), stopping BEFORE notice!
                m1 = await call.read()
                assert m1.WhichOneof("payload") == "frame"
                assert m1.frame.iter_first == 10 and m1.frame.iter_last == 11
                assert [r.handle for r in wire_codec.decode_frame(m1.frame)] == [1, 2]

                # Second message: the SessionNotice barrier itself.
                m2 = await call.read()
                assert m2.WhichOneof("payload") == "notice"
                assert m2.notice.message == "barrier"

                # Third message: Frame after barrier containing row 3.
                m3 = await call.read()
                assert m3.WhichOneof("payload") == "frame"
                assert [r.handle for r in wire_codec.decode_frame(m3.frame)] == [3]

                # Soft watermark test: add synthetic unacked frame record matching unacked_bytes
                # so Progress(emitted_frame_seq) naturally drains it down to 0.
                sess.unacked_frames.append((sess.emitted_frame_seq, 600))
                sess.unacked_bytes += 600
                await call.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(
                            requests=[make_basic_request(handle=50)]
                        )
                    )
                )
                ack_msg = await call.read()
                assert ack_msg.WhichOneof("payload") == "submit_ack"
                assert len(ack_msg.submit_ack.rejected) == 1
                assert (
                    ack_msg.submit_ack.rejected[0].error.code == pb.common_pb2.ERROR_CODE_OVERLOADED
                )

                # Send Progress -> clears unacked_bytes and lets IterationStats + LoraSetChanged flow.
                await call.write(
                    pb.session_pb2.ClientMessage(
                        progress=pb.session_pb2.Progress(consumed_frame_seq=sess.emitted_frame_seq)
                    )
                )
                # Give reader a tick to process Progress, then push IterationStats & LoraSetChanged.
                await asyncio.sleep(0.05)
                assert sess.unacked_bytes == 0

                server.control_servicer.record_iteration_stat({"iter": 99, "numActiveRequests": 1})
                server.session_servicer.broadcast_lora_set_changed(
                    pb.common_pb2.LoraSetChanged(removed=[7])
                )
                seen_kinds = set()
                for _ in range(2):
                    m = await call.read()
                    seen_kinds.add(m.WhichOneof("payload"))
                assert seen_kinds == {"iteration_stats", "lora_set_changed"}

                # Hard watermark test: push unacked_bytes > hard (1200) -> stream aborts UNAVAILABLE.
                sess.unacked_bytes = 2000
                sess.outbox_event.set()
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await call.read()
                assert exc_info.value.code() == grpc.StatusCode.UNAVAILABLE
        finally:
            await server.stop()

    run_async(_run())


def test_session_disconnect_cancels_inflight_and_releases_blobs() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        gate = asyncio.Event()
        created: list[FakeRequestHandle] = []

        def _handler(inputs, **kwargs):
            h = FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        finished=True,
                        outputs=[FakeOutput(index=0, token_ids=[1], finish_reason="length")],
                    )
                ],
                gate=gate,
            )
            created.append(h)
            return h

        llm.custom_handler = _handler
        server = ServeEngineServer("127.0.0.1", 0, llm, "m-disc", health_check_interval_s=0)
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = pb.session_pb2_grpc.SessionServiceStub(ch)
                call, acc = await _open_session(stub)
                sid = acc.accepted.session_id
                server.blob_store.put_blob(sid, b"session-owned-blob")
                assert server.blob_store.session_used_bytes(sid) > 0

                await call.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(
                            requests=[make_basic_request(handle=1)]
                        )
                    )
                )
                ack_msg = await call.read()
                assert ack_msg.WhichOneof("payload") == "submit_ack"
                assert len(created) == 1

                # Abruptly cancel the gRPC stream.
                call.cancel()
                await asyncio.sleep(0.1)

                assert created[0].aborted is True
                assert server.blob_store.session_used_bytes(sid) == 0
                assert server.session_servicer.total_inflight_handles() == 0
        finally:
            await server.stop()

    run_async(_run())


def test_guided_all_6_kinds_logits_proc_and_lora_ondemand_over_stream() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        captured: list[tuple[dict[str, Any], dict[str, Any]]] = []

        def _handler(inputs, **kwargs):
            captured.append((dict(inputs), dict(kwargs)))
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        finished=True,
                        outputs=[FakeOutput(index=0, token_ids=[7], finish_reason="length")],
                    )
                ]
            )

        llm.custom_handler = _handler
        server = ServeEngineServer(
            "127.0.0.1",
            0,
            llm,
            "m-guided",
            logits_processor_registry={"custom_bias": lambda *a, **kw: None},
            health_check_interval_s=0,
        )
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = pb.session_pb2_grpc.SessionServiceStub(ch)
                call, _acc = await _open_session(stub)

                guided_cases = [
                    pb.request_pb2.GuidedDecoding(json_schema='{"type":"object"}'),
                    pb.request_pb2.GuidedDecoding(json_object=True),
                    pb.request_pb2.GuidedDecoding(regex="[a-z]+"),
                    pb.request_pb2.GuidedDecoding(ebnf_grammar="root ::= 'ok'"),
                    pb.request_pb2.GuidedDecoding(structural_tag='{"type":"tag"}'),
                    pb.request_pb2.GuidedDecoding(
                        choice=pb.request_pb2.ChoiceList(choices=["alpha", "beta"])
                    ),
                ]
                reqs = []
                for idx, g in enumerate(guided_cases, start=1):
                    reqs.append(
                        make_basic_request(
                            handle=idx,
                            guided=g,
                            logits_processors=["custom_bias"],
                            lora=(
                                pb.request_pb2.LoraRef(
                                    adapter_id=501,
                                    name="ondemand-lora",
                                    path="/models/lora501",
                                    format=pb.common_pb2.LORA_FORMAT_HF,
                                )
                                if idx == 1
                                else None
                            ),
                        )
                    )
                await call.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(requests=reqs)
                    )
                )

                done_handles: set[int] = set()
                saw_lora_added = False
                saw_ack = False
                while len(done_handles) < len(guided_cases):
                    msg = await call.read()
                    kind = msg.WhichOneof("payload")
                    if kind == "submit_ack":
                        saw_ack = True
                        assert len(msg.submit_ack.rejected) == 0
                    elif kind == "lora_set_changed":
                        if any(a.adapter_id == 501 for a in msg.lora_set_changed.added):
                            saw_lora_added = True
                    elif kind == "frame":
                        if msg.frame.acks:
                            saw_ack = True
                            assert len(msg.frame.acks[0].rejected) == 0
                        for delta in msg.frame.lora_set_changed:
                            if any(a.adapter_id == 501 for a in delta.added):
                                saw_lora_added = True
                        for r in wire_codec.decode_frame(msg.frame):
                            if r.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                                done_handles.add(r.handle)

                assert saw_ack is True
                assert saw_lora_added is True
                assert len(captured) == 6
                # Verify all 6 guided kinds mapped onto sampling_params.guided_decoding.
                gparams = [kw["sampling_params"].guided_decoding for _, kw in captured]
                assert gparams[0].json == '{"type":"object"}'
                assert gparams[1].json_object is True
                assert gparams[2].regex == "[a-z]+"
                assert gparams[3].grammar == "root ::= 'ok'"
                assert gparams[4].structural_tag == '{"type":"tag"}'
                assert gparams[5].regex == "^(alpha|beta)$"
                # First request also carried on-demand LoRA.
                assert captured[0][1]["lora_request"].lora_path == "/models/lora501"
                await call.done_writing()
        finally:
            await server.stop()

    run_async(_run())


def test_preprocessed_multimodal_blob_and_shm_over_stream() -> None:
    async def _run() -> None:
        llm = FakeLLM()
        captured_inputs: list[dict[str, Any]] = []

        def _handler(inputs, **kwargs):
            captured_inputs.append(dict(inputs))
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=inputs["prompt_token_ids"],
                        finished=True,
                        outputs=[FakeOutput(index=0, token_ids=[12], finish_reason="length")],
                    )
                ]
            )

        llm.custom_handler = _handler
        server = ServeEngineServer(
            "127.0.0.1", 0, llm, "m-mm-pre", enable_shm=True, health_check_interval_s=0
        )
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = pb.session_pb2_grpc.SessionServiceStub(ch)
                blob_stub = pb.control_pb2_grpc.BlobServiceStub(ch)
                call, acc = await _open_session(stub)
                sid = acc.accepted.session_id

                # Upload pixel_values tensor via BlobService.
                pixel_bytes = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)

                async def _up():
                    yield pb.control_pb2.UploadBlobRequest(
                        header=pb.control_pb2.UploadBlobHeader(
                            session_id=sid, total_size=len(pixel_bytes)
                        )
                    )
                    yield pb.control_pb2.UploadBlobRequest(chunk=pixel_bytes)

                up_resp = await blob_stub.UploadBlob(_up())

                # Write precomputed embedding tensor to SHM.
                emb_bytes = struct.pack("<2f", 5.5, 6.5)
                shm_loc = wire_codec.write_shm_bytes(emb_bytes)
                shm_path = wire_codec._shm_path_for_name(shm_loc.name)
                server.blob_store.register_shm(sid, shm_loc, handle=1)

                mm = pb.request_pb2.MultimodalInput(
                    mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
                    items=[
                        pb.request_pb2.MultimodalItem(
                            hash=b"\x01" * 32,
                            uuid="mm-item-0",
                            position=1,
                            length=2,
                        )
                    ],
                    model_inputs=[
                        pb.request_pb2.ModelInput(
                            path="image.pixel_values",
                            tensor=pb.common_pb2.TensorRef(
                                dtype=pb.common_pb2.DTYPE_F32,
                                shape=[2, 2],
                                blob=up_resp.blob,
                            ),
                        ),
                        pb.request_pb2.ModelInput(
                            path="image.grid_thw",
                            i64_list=pb.common_pb2.I64List(values=[1, 2, 2]),
                        ),
                    ],
                    embeddings=[
                        pb.request_pb2.PrecomputedEmbedding(
                            item_index=0,
                            tensor=pb.common_pb2.TensorRef(
                                dtype=pb.common_pb2.DTYPE_F32,
                                shape=[1, 2],
                                shm=shm_loc,
                            ),
                        )
                    ],
                    item_metadata=pb.request_pb2.MultimodalItemMetadata(
                        item_refs=[pb.request_pb2.MultimodalItemRef(modality="image", index=0)],
                        encoder_token_lengths=pb.common_pb2.U32List(values=[2]),
                    ),
                )
                req = make_basic_request(handle=1, prompt_tokens=[1, 2, 3, 4], mm=mm)
                await call.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(requests=[req])
                    )
                )

                while True:
                    msg = await call.read()
                    if msg.WhichOneof("payload") == "frame":
                        rows = wire_codec.decode_frame(msg.frame)
                        if any(r.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE for r in rows):
                            break

                assert len(captured_inputs) == 1
                mm_data = captured_inputs[0]["multi_modal_data"]
                pv = mm_data["model_inputs"]["image.pixel_values"]
                if isinstance(pv, dict):
                    assert pv["raw_bytes"] == pixel_bytes
                else:
                    assert wire_codec.tensor_to_raw_bytes(pv)[2] == pixel_bytes
                assert mm_data["model_inputs"]["image.grid_thw"] == [1, 2, 2]
                emb0 = mm_data["embeddings"][0]
                if isinstance(emb0, dict):
                    assert emb0["raw_bytes"] == emb_bytes
                else:
                    assert wire_codec.tensor_to_raw_bytes(emb0)[2] == emb_bytes
                assert mm_data["item_metadata"]["item_refs"] == [("image", 0)]

                await call.done_writing()
                await asyncio.sleep(0.05)
                # Session close must clean up the registered SHM segment & uploaded blob.
                assert not shm_path.exists()
                assert server.blob_store.session_used_bytes(sid) == 0
        finally:
            await server.stop()

    run_async(_run())


def test_session_stall_timeout_and_mark_engine_dead() -> None:
    async def _run() -> None:
        # Part 1: session_stall_timeout_ms aborts UNAVAILABLE when emitted > consumed and
        # unconsumed_bytes > merge_unconsumed_bytes without Progress.
        llm1 = FakeLLM()
        server1 = ServeEngineServer(
            "127.0.0.1",
            0,
            llm1,
            "m-stall",
            limits_overrides={
                "merge_unconsumed_bytes": 100,
                "session_soft_unconsumed_bytes": 500,
                "session_hard_unconsumed_bytes": 10_000,
                "session_stall_timeout_ms": 80,
            },
            health_check_interval_s=0,
        )
        await server1.start()
        try:
            async with grpc.aio.insecure_channel(server1.address) as ch:
                stub = pb.session_pb2_grpc.SessionServiceStub(ch)
                call, acc = await _open_session(stub)
                sess = server1.session_servicer._sessions[acc.accepted.session_id]
                # Trigger stall timer: emitted_frame_seq > consumed_frame_seq AND unconsumed > merge_unconsumed_bytes.
                sess.emitted_frame_seq = 1
                sess.unacked_bytes = 250  # > merge (100), < hard (10000)
                sess.outbox_event.set()
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await call.read()
                assert exc_info.value.code() == grpc.StatusCode.UNAVAILABLE
        finally:
            await server1.stop()

        # Part 2: mark_engine_dead emits ERROR(ENGINE_DEAD) rows, SessionNotice(ENGINE_DEAD), and DEAD health.
        llm2 = FakeLLM()
        gate = asyncio.Event()
        llm2.custom_handler = lambda inputs, **kw: FakeRequestHandle(
            [
                FakeResult(
                    prompt_token_ids=inputs["prompt_token_ids"],
                    finished=True,
                    outputs=[FakeOutput(index=0, token_ids=[1], finish_reason="length")],
                )
            ],
            gate=gate,
        )
        server2 = ServeEngineServer("127.0.0.1", 0, llm2, "m-dead", health_check_interval_s=0)
        await server2.start()
        try:
            async with grpc.aio.insecure_channel(server2.address) as ch:
                stub = pb.session_pb2_grpc.SessionServiceStub(ch)
                ctrl = pb.control_pb2_grpc.ControlServiceStub(ch)
                call, _acc = await _open_session(stub)
                await call.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(
                            requests=[make_basic_request(handle=42)]
                        )
                    )
                )
                ack = await call.read()
                assert ack.WhichOneof("payload") == "submit_ack"

                server2.mark_engine_dead("simulated GPU Xid fatal")

                # Expect Frame with synthesized ERROR(ENGINE_DEAD) row, followed by SessionNotice(ENGINE_DEAD).
                m1 = await call.read()
                assert m1.WhichOneof("payload") == "frame"
                rows = wire_codec.decode_frame(m1.frame)
                assert len(rows) == 1
                assert rows[0].handle == 42
                assert rows[0].finish == pb.common_pb2.FINISH_REASON_ERROR
                assert rows[0].row_flags & wire_codec.ROW_FLAG_REQUEST_DONE
                assert rows[0].extra.error.code == pb.common_pb2.ERROR_CODE_ENGINE_DEAD
                assert rows[0].extra.error.engine_fatal is True

                m2 = await call.read()
                assert m2.WhichOneof("payload") == "notice"
                assert m2.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD

                # Health reports sticky DEAD.
                h = await ctrl.Health(pb.control_pb2.HealthRequest())
                assert h.state == pb.control_pb2.HEALTH_STATE_DEAD
        finally:
            await server2.stop()

    run_async(_run())


def test_disagg_generation_first_and_n_gt_1_rejection_over_stream() -> None:
    async def _run() -> None:
        llm = FakeLLM(disagg_backend="nixl")
        captured_disagg: list[Any] = []

        def _handler(inputs, **kwargs):
            dp = kwargs.get("disaggregated_params")
            captured_disagg.append(dp)
            ptoks = inputs["prompt_token_ids"]
            if dp is not None and dp.request_type == "context_only":
                out_dp = types.SimpleNamespace(
                    request_type="context_only",
                    disagg_request_id=dp.disagg_request_id,
                    ctx_request_id=9001,
                    ctx_dp_rank=0,
                    ctx_info_endpoint="tcp://10.0.0.2:7001",
                    opaque_state=b"gen-first-opaque",
                    first_gen_tokens=[],
                    draft_tokens=[],
                    schedule_style=1,  # GENERATION_FIRST
                )
                return FakeRequestHandle(
                    [
                        FakeResult(
                            prompt_token_ids=ptoks,
                            finished=True,
                            outputs=[
                                FakeOutput(
                                    index=0,
                                    token_ids=[],
                                    finish_reason=None,
                                    disaggregated_params=out_dp,
                                )
                            ],
                        )
                    ]
                )
            out_dp = types.SimpleNamespace(
                ctx_usage={"prompt_tokens": len(ptoks), "cached_tokens": 2}
            )
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=ptoks,
                        finished=True,
                        outputs=[
                            FakeOutput(
                                index=0,
                                token_ids=[88, 89],
                                finish_reason="length",
                                disaggregated_params=out_dp,
                            )
                        ],
                    )
                ]
            )

        llm.custom_handler = _handler
        server = ServeEngineServer("127.0.0.1", 0, llm, "m-genfirst", health_check_interval_s=0)
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = pb.session_pb2_grpc.SessionServiceStub(ch)
                call, _acc = await _open_session(stub)

                req_ctx = make_basic_request(
                    handle=1,
                    phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                    disagg=pb.request_pb2.DisaggParams(
                        request_id=777001,
                        schedule_style=pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
                    ),
                )
                req_bad_n2 = make_basic_request(
                    handle=2,
                    phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                    sampling=pb.request_pb2.SamplingParams(num_sequences=2),
                    disagg=pb.request_pb2.DisaggParams(
                        request_id=777002,
                        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                    ),
                )
                await call.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(requests=[req_ctx, req_bad_n2])
                    )
                )

                handoff = None
                rejected = None
                while handoff is None or rejected is None:
                    msg = await call.read()
                    kind = msg.WhichOneof("payload")
                    if kind == "submit_ack":
                        rejected = list(msg.submit_ack.rejected)
                    elif kind == "frame":
                        if msg.frame.acks:
                            rejected = list(msg.frame.acks[0].rejected)
                        for r in wire_codec.decode_frame(msg.frame):
                            if r.finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE:
                                handoff = r.extra.handoff

                assert len(rejected) == 1
                assert rejected[0].handle == 2
                assert rejected[0].error.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG

                parsed_ho = pb.disagg_pb2.KvHandoff()
                parsed_ho.ParseFromString(handoff.handoff_bytes)
                assert parsed_ho.schedule_style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST

                # Submit GENERATION_ONLY carrying the gen-first handoff and check PromptInfo.prefill_usage (PI-06).
                req_gen = make_basic_request(
                    handle=3,
                    phase=pb.common_pb2.PHASE_GENERATION_ONLY,
                    disagg=pb.request_pb2.DisaggParams(handoff=handoff),
                )
                await call.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(requests=[req_gen])
                    )
                )
                gen_rows = []
                while True:
                    msg = await call.read()
                    if msg.WhichOneof("payload") == "frame":
                        gen_rows.extend(wire_codec.decode_frame(msg.frame))
                        if any(r.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE for r in gen_rows):
                            break
                assert gen_rows[0].extra.prompt_info.HasField("prefill_usage")
                assert gen_rows[0].extra.prompt_info.prefill_usage.cached_tokens == 2
                assert gen_rows[0].tokens == [88, 89]
                await call.done_writing()
        finally:
            await server.stop()

    run_async(_run())


def test_lora_ondemand_overflow_and_o1_ordering_and_subagent_auth() -> None:
    """Regressions for K1, K9 (O1 LoraSetChanged + streaming_segments), K18, K24."""
    import hashlib
    import hmac
    import json

    async def _run() -> None:
        llm = FakeLLM(lora_max=1, disagg_backend="nixl", enable_attention_dp=True)
        llm.args.attention_dp_config = types.SimpleNamespace(
            kv_cache_routing_conversation_affinity=True
        )
        auth_key = "test-shared-secret"
        server = ServeEngineServer(
            "127.0.0.1",
            0,
            llm,
            "m-lora-auth",
            health_check_interval_s=0,
            subagent_affinity_auth_key=auth_key,
        )
        await server.start()
        try:
            async with grpc.aio.insecure_channel(server.address) as ch:
                stub = pb.session_pb2_grpc.SessionServiceStub(ch)
                call, _acc = await _open_session(stub)

                # K24 + K9: First LoRA loads (max_loras=1); second overflows and is rejected
                # per-request without killing the bidirectional stream. Also verify SubmitAck
                # is emitted BEFORE LoraSetChanged (O1).
                req1 = make_basic_request(
                    handle=1,
                    lora=pb.request_pb2.LoraRef(adapter_id=101, name="l1", path="/tmp/l1"),
                )
                req2 = make_basic_request(
                    handle=2,
                    lora=pb.request_pb2.LoraRef(adapter_id=102, name="l2", path="/tmp/l2"),
                )
                await call.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(requests=[req1, req2])
                    )
                )

                seen_kinds: list[str] = []
                rejected_handles: list[tuple[int, int]] = []
                done = False
                while not done:
                    msg = await asyncio.wait_for(call.read(), timeout=3.0)
                    kind = msg.WhichOneof("payload")
                    seen_kinds.append(kind)
                    if kind == "submit_ack":
                        for r in msg.submit_ack.rejected:
                            rejected_handles.append((r.handle, r.error.code))
                    elif kind == "frame":
                        for a in msg.frame.acks:
                            for r in a.rejected:
                                rejected_handles.append((r.handle, r.error.code))
                        for row in wire_codec.decode_frame(msg.frame):
                            if row.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE:
                                done = True

                assert (2, pb.common_pb2.ERROR_CODE_OVERLOADED) in rejected_handles
                # Stream survived; if standalone lora_set_changed appeared, it must not precede ack/frame
                if "lora_set_changed" in seen_kinds:
                    first_ack_or_frame = min(
                        i for i, k in enumerate(seen_kinds) if k in ("submit_ack", "frame")
                    )
                    assert seen_kinds.index("lora_set_changed") > first_ack_or_frame

                # K1: subagent_affinity_id without valid HMAC metadata is rejected
                req_no_auth = make_basic_request(
                    handle=3,
                    phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                    disagg=pb.request_pb2.DisaggParams(
                        request_id=501,
                        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                    ),
                    sched=pb.request_pb2.SchedulingParams(
                        conversation_id="child-1",
                        subagent_affinity_id="parent-1",
                    ),
                )
                await call.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(requests=[req_no_auth])
                    )
                )
                msg_rej = await asyncio.wait_for(call.read(), timeout=3.0)
                assert msg_rej.WhichOneof("payload") == "submit_ack"
                assert len(msg_rej.submit_ack.rejected) == 1
                assert (
                    msg_rej.submit_ack.rejected[0].error.code
                    == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
                )
                await call.done_writing()

                # Signed subagent_affinity_id succeeds on a stream carrying matching HMAC metadata
                payload = {
                    "purpose": "x-trtllm-subagent-affinity-id",
                    "model": "m-lora-auth",
                    "request_id": "req-signed-1",
                    "conversation_id": "child-1",
                    "subagent_affinity_id": "parent-1",
                    "request_type": "context_only",
                }
                sig = (
                    "sha256="
                    + hmac.new(
                        auth_key.encode("utf-8"),
                        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"),
                        hashlib.sha256,
                    ).hexdigest()
                )
                call2 = stub.Stream(metadata=(("x-trtllm-subagent-affinity-auth", sig),))
                await call2.write(
                    pb.session_pb2.ClientMessage(
                        open=pb.session_pb2.SessionOpen(
                            version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
                            frontend_label="auth-client",
                        )
                    )
                )
                acc2 = await call2.read()
                assert acc2.WhichOneof("payload") == "accepted"
                req_ok_auth = make_basic_request(
                    handle=4,
                    request_id="req-signed-1",
                    phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
                    disagg=pb.request_pb2.DisaggParams(
                        request_id=502,
                        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                    ),
                    sched=pb.request_pb2.SchedulingParams(
                        conversation_id="child-1",
                        subagent_affinity_id="parent-1",
                    ),
                )
                await call2.write(
                    pb.session_pb2.ClientMessage(
                        submit_batch=pb.session_pb2.SubmitBatch(requests=[req_ok_auth])
                    )
                )
                accepted_ok = False
                while not accepted_ok:
                    m = await asyncio.wait_for(call2.read(), timeout=3.0)
                    k = m.WhichOneof("payload")
                    if k == "submit_ack":
                        assert len(m.submit_ack.rejected) == 0
                        accepted_ok = True
                    elif k == "frame":
                        if m.frame.acks:
                            assert len(m.frame.acks[0].rejected) == 0
                        accepted_ok = True
                await call2.done_writing()
        finally:
            await server.stop()

    run_async(_run())
