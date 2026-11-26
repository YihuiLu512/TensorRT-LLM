# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU unit tests for trtllm.serve_engine.v1 (v1.1) over ZeroMQ.

Covers:
  - Transport layer: binary HMAC frame format (magic=0x53), constant-time verification,
    tamper/wrong-key/truncation rejection, strict zero-pickle mode (StrictProtoWireError),
    TLLM_SERVE_ENGINE_ZMQ env modes (0/off/auto/strict), InMemoryZmqQueue + optional real pyzmq.
  - All 14 Table 3-1 feature families end-to-end (encode -> HMAC frame -> decode -> consume):
      1. prompt_tokens, encoder_input_tokens, multimodal (MEDIA + PREPROCESSED + CAP-20
         io_options/processor_options + INLINE / SHM / BLOB_FETCH large tensors + item_metadata)
      2. SamplingParams all 22 optional/repeated/enum fields (incl. sparse logit_bias & dense bias)
      3. StopParams all 7 fields (max_tokens, min_tokens, end_id, pad_id, ignore_eos, stop & bad)
      4. OutputOptions (logprobs, logprob_rank, prompt_logprobs inline/SHM/Blob/sharded,
         context/generation logits, encoder_output, routed_experts, additional_context/generation,
         metrics, return_expanded_prompt)
      5. n / best_of / beam search (num_sequences, beam_width, num_return_beams, beam_width_array,
         length_penalty, early_stopping, diversity_rate, replace_from)
      6. GuidedDecoding all 6 kinds (json_schema, json_object, regex, ebnf_grammar,
         structural_tag, choice), LoRA (LoraRef), ThinkingBudget, named logits_processors,
         and UnsupportedCallableError on arbitrary Python callable in strict mode
      7. SchedulingParams 6 fields + queue_age_us + TraceContext
      8. KvParams (cache_salt, KvRetention incl. TokenRangeRetention, KvHints incl. KvHintAction)
      9. DisaggParams (AGGREGATED, CONTEXT_ONLY context-first/gen-first, GENERATION_ONLY with
         SignedHandoff + mRoPE + first_gen_logprobs/logits + remote_tail_start + prefill_usage)
     10. CancelBatch (explicit handles/reasons + all_flag + consumed_frame_seq)
     11. Columnar output Frame + duck-typed ZmqStepResponse compatibility with GenerationResult
     12. Multi-frontend routing via FRONTEND_ID_SHIFT lanes
     13. Backpressure soft/hard watermarks (FC-20) & backlog frame merging (FC-12 / M-2)
     14. ControlService all 13 RPCs (incl. P-2 sampled_at_unix_nanos & all 8 Admin subcommands)
         + BlobService all 3 RPCs (UploadBlob, FetchBlob, ReleaseBlobs)
     15. Strict zero-pickle invariant assertion: pickle_fallbacks == 0 across all strict flows.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import pickle  # Only used in negative tests to synthesize a foreign 0x80 pickle frame
import struct
import sys
import types
from pathlib import Path
from typing import Any, Optional

import pytest

# ---------------------------------------------------------------------------
# Lightweight package bootstrap so this test runs both in full TRT-LLM builds
# and in pure-Python CPU venvs without libpython3.11.so / torch / bindings.
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[3]
if "tensorrt_llm" not in sys.modules:
    _pkg = types.ModuleType("tensorrt_llm")
    _pkg.__path__ = [str(_REPO_ROOT / "tensorrt_llm")]
    sys.modules["tensorrt_llm"] = _pkg
if "tensorrt_llm.executor" not in sys.modules:
    _exec_pkg = types.ModuleType("tensorrt_llm.executor")
    _exec_pkg.__path__ = [str(_REPO_ROOT / "tensorrt_llm" / "executor")]
    sys.modules["tensorrt_llm.executor"] = _exec_pkg

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb  # noqa: E402
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec as wc  # noqa: E402
from tensorrt_llm.executor.serve_engine_zmq import (  # noqa: E402
    FRAME_MAGIC,
    FRONTEND_ID_SHIFT,
    ChannelTag,
    ControlBackend,
    ControlRpcError,
    FrameAuthError,
    FrameFormatError,
    InMemoryZmqQueue,
    LocalBlobStore,
    RawTensor,
    SlowConsumerError,
    StrictProtoWireError,
    UnsupportedCallableError,
    ZmqContextPhaseParams,
    ZmqControlClient,
    ZmqControlServer,
    ZmqFinishReason,
    ZmqLogprob,
    ZmqRawSocketWrapper,
    ZmqSessionClient,
    ZmqSessionServer,
    ZmqStepResponse,
    ZmqStepResult,
    decode_cancel_batch,
    decode_prompt_logprobs,
    decode_step_frame,
    decode_submit_batch,
    default_session_limits,
    encode_cancel_batch,
    encode_generation_requests,
    encode_prompt_logprobs,
    encode_step_responses,
    get_zmq_wire_mode,
    is_raw_proto_frame,
    materialize_embedding_bias,
    pack_raw_frame,
    unpack_raw_frame,
)

try:
    import zmq as _pyzmq

    HAS_PYZMQ = True
except ImportError:
    _pyzmq = None
    HAS_PYZMQ = False


# ============================================================================
# Helper mock types matching GenerationRequest / SamplingParams / etc.
# ============================================================================


def _make_f32_tensor(
    shape: tuple[int, ...], vals: list[float], device: Optional[int] = None
) -> RawTensor:
    return RawTensor(
        dtype=pb.common_pb2.DTYPE_F32,
        shape=shape,
        data=struct.pack(f"<{len(vals)}f", *vals),
        device=device,
    )


def _make_i16_tensor(shape: tuple[int, ...], vals: list[int]) -> RawTensor:
    return RawTensor(
        dtype=pb.common_pb2.DTYPE_I16,
        shape=shape,
        data=struct.pack(f"<{len(vals)}h", *vals),
    )


def _make_i64_tensor(shape: tuple[int, ...], vals: list[int]) -> RawTensor:
    return RawTensor(
        dtype=pb.common_pb2.DTYPE_I64,
        shape=shape,
        data=struct.pack(f"<{len(vals)}q", *vals),
    )


@dataclasses.dataclass
class _MockSamplingParams:
    end_id: Optional[int] = 2
    pad_id: Optional[int] = 0
    max_tokens: Optional[int] = 64
    min_tokens: Optional[int] = None
    ignore_eos: bool = False
    stop_token_ids: Optional[list[int]] = None
    _stop_word_ids: Optional[list[list[int]]] = None
    bad_token_ids: Optional[list[int]] = None
    _bad_word_ids: Optional[list[list[int]]] = None
    n: int = 1
    best_of: Optional[int] = None
    use_beam_search: bool = False
    num_return_beams: Optional[int] = None
    beam_width_array: Optional[list[int]] = None
    temperature: Optional[float] = None
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    top_p_decay: Optional[float] = None
    top_p_min: Optional[float] = None
    top_p_reset_ids: Optional[int] = None
    min_p: Optional[float] = None
    seed: Optional[int] = None
    repetition_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    prompt_ignore_length: Optional[int] = None
    no_repeat_ngram_size: Optional[int] = None
    length_penalty: Optional[float] = None
    early_stopping: Optional[int] = None
    beam_search_diversity_rate: Optional[float] = None
    embedding_bias: Any = None
    logit_bias: Any = None
    logprobs_mode: str = "raw"
    logprobs: Optional[int] = None
    logprob_rank: Optional[bool] = None
    prompt_logprobs: Optional[int] = None
    return_context_logits: bool = False
    return_generation_logits: bool = False
    return_encoder_output: bool = False
    return_routed_experts: bool = False
    additional_context_outputs: Optional[list[str]] = None
    additional_generation_outputs: Optional[list[str]] = None
    additional_model_outputs: Optional[list[str]] = None
    return_perf_metrics: bool = False
    return_time_breakdown: bool = False
    return_decoding_stats: bool = False
    return_expanded_prompt: bool = False
    guided_decoding: Any = None
    logits_processor: Any = None
    logits_processors: Optional[list[Any]] = None
    apply_batched_logits_processor: bool = False
    thinking_budget: Any = None
    _decoder_output_token_prefix: tuple[int, ...] = ()


@dataclasses.dataclass
class _MockGenerationRequest:
    prompt_token_ids: list[int]
    sampling_params: _MockSamplingParams
    id: int = 1
    request_id: str = "req-1"
    encoder_input_token_ids: Optional[list[int]] = None
    streaming: bool = False
    priority: float = 0.5
    queue_age_us: Optional[int] = None
    lora_request: Any = None
    scheduling_params: Any = None
    conversation_params: Any = None
    cache_salt: Optional[str] = None
    kv_cache_retention_config: Any = None
    kv_hints: Any = None
    trace_headers: Optional[dict[str, str]] = None
    disaggregated_params: Any = None
    multimodal_params: Any = None
    thinking_budget: Any = None
    logits_processors: Optional[list[Any]] = None


class ThinkingBudgetLogitsProcessor:
    """Matches real ThinkingBudgetLogitsProcessor attribute contract."""

    def __init__(self, budget: int, start_ids: list[int], end_ids: list[int]) -> None:
        self.thinking_token_budget = budget
        self.reasoning_start_token_ids = start_ids
        self.reasoning_end_token_ids = end_ids

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        pass


def _make_session_pair(
    *,
    hmac_key: bytes = b"k" * 32,
    mode: str = "strict",
    limits: Any = None,
    num_frontends: int = 1,
    blob_store: Optional[LocalBlobStore] = None,
    handoff_key: Optional[bytes] = None,
    handoff_key_id: str = "",
    handoff_keys: Optional[dict[str, bytes]] = None,
    require_handoff_signature: bool = False,
    on_submit: Any = None,
    on_cancel: Any = None,
    on_slow_consumer: Any = None,
) -> tuple[ZmqSessionServer, list[ZmqSessionClient]]:
    """Build connected ZmqSessionServer + N ZmqSessionClient instances over InMemoryZmqQueue."""
    shared_blobs = blob_store if blob_store is not None else LocalBlobStore()
    req_router = InMemoryZmqQueue.make_router("req_ingress")
    # Actually request socket is PAIR/PULL-like: wrap a single ingress queue fed by all clients
    req_srv = InMemoryZmqQueue(is_router=False, name="req_srv")
    clients: list[ZmqSessionClient] = []
    res_srv_lanes: dict[int, InMemoryZmqQueue] = {}

    for fid in range(num_frontends):
        req_cli = InMemoryZmqQueue(is_router=False, name=f"req_cli_{fid}")
        req_cli._peer = req_srv  # PUSH -> PULL fan-in
        res_cli, res_srv = InMemoryZmqQueue.make_pair(f"res_cli_{fid}", f"res_srv_{fid}")
        res_srv_lanes[fid] = res_srv
        clients.append(
            ZmqSessionClient(
                req_cli,
                res_cli,
                hmac_key,
                frontend_id=fid,
                frontend_label=f"fe-{fid}",
                mode=mode,
                blob_store=shared_blobs,
                handoff_key=handoff_key,
                handoff_key_id=handoff_key_id,
                handoff_keys=handoff_keys,
                require_handoff_signature=require_handoff_signature,
                want_iteration_stats=(fid == 0),
            )
        )
    del req_router
    server = ZmqSessionServer(
        req_srv,
        res_srv_lanes,
        hmac_key,
        mode=mode,
        limits=limits,
        blob_store=shared_blobs,
        handoff_key=handoff_key,
        handoff_key_id=handoff_key_id,
        handoff_keys=handoff_keys,
        require_handoff_signature=require_handoff_signature,
        on_submit=on_submit,
        on_cancel=on_cancel,
        on_slow_consumer=on_slow_consumer,
    )
    return server, clients


# ============================================================================
# 1. Transport Layer: Binary HMAC Framing, Tamper Rejection, Strict Mode
# ============================================================================


def test_env_mode_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TLLM_SERVE_ENGINE_ZMQ", raising=False)
    assert get_zmq_wire_mode() == "off"
    for val, expected in [
        ("0", "off"),
        ("off", "off"),
        ("auto", "auto"),
        ("1", "auto"),
        ("strict", "strict"),
        ("STRICT", "strict"),
    ]:
        monkeypatch.setenv("TLLM_SERVE_ENGINE_ZMQ", val)
        assert get_zmq_wire_mode() == expected
    monkeypatch.setenv("TLLM_SERVE_ENGINE_ZMQ", "bogus")
    with pytest.raises(ValueError, match="TLLM_SERVE_ENGINE_ZMQ"):
        get_zmq_wire_mode()


def test_raw_hmac_frame_pack_unpack_and_tamper_rejection() -> None:
    key = os.urandom(32)
    payload = b"\x0a\x05hello\x10\x2a"
    raw = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 42, payload, key)

    assert raw[0] == FRAME_MAGIC == 0x53
    assert raw[1] == int(ChannelTag.CLIENT_MESSAGE)
    assert is_raw_proto_frame(raw) is True
    assert is_raw_proto_frame(pickle.dumps({"a": 1})) is False

    tag, sub_tag, out_payload = unpack_raw_frame(raw, key)
    assert tag == ChannelTag.CLIENT_MESSAGE
    assert sub_tag == 42
    assert out_payload == payload

    # Wrong HMAC key rejected
    with pytest.raises(FrameAuthError):
        unpack_raw_frame(raw, b"wrong" * 7)

    # Bit-flip in payload rejected
    tampered_payload = bytearray(raw)
    tampered_payload[7] ^= 0x01
    with pytest.raises(FrameAuthError):
        unpack_raw_frame(bytes(tampered_payload), key)

    # Bit-flip in header sub_tag rejected
    tampered_hdr = bytearray(raw)
    tampered_hdr[2] ^= 0x80
    with pytest.raises(FrameAuthError):
        unpack_raw_frame(bytes(tampered_hdr), key)

    # Bit-flip in MAC rejected
    tampered_mac = bytearray(raw)
    tampered_mac[-1] ^= 0xFF
    with pytest.raises(FrameAuthError):
        unpack_raw_frame(bytes(tampered_mac), key)

    # Truncated frame rejected
    with pytest.raises(FrameFormatError):
        unpack_raw_frame(raw[:20], key)

    # Wrong magic rejected
    bad_magic = bytes([0x80]) + raw[1:]
    with pytest.raises(FrameFormatError):
        unpack_raw_frame(bad_magic, key)


def test_strict_mode_rejects_pickle_frames_and_tracks_counters() -> None:
    key = os.urandom(32)
    q_cli, q_srv = InMemoryZmqQueue.make_pair()
    w_cli = ZmqRawSocketWrapper(q_cli, key, mode="strict")
    w_srv = ZmqRawSocketWrapper(q_srv, key, mode="strict")

    # Send a foreign pickle payload (starts with 0x80) directly
    foreign_pickle = pickle.dumps({"evil": "payload"})
    w_cli.send_raw_bytes(foreign_pickle)

    with pytest.raises(StrictProtoWireError):
        w_srv.recv_frame(timeout=1.0)
    assert w_srv.pickle_fallbacks == 0

    # Strict send_with_fallback also raises
    with pytest.raises(StrictProtoWireError):
        w_cli.send_with_fallback({"legacy": 1}, reason="test")
    assert w_cli.pickle_fallbacks == 0

    # In auto mode, fallback increments pickle_fallbacks and uses configured parser
    w_srv_auto = ZmqRawSocketWrapper(
        q_srv, key, mode="auto", pickle_recv_fallback=lambda raw: {"fallback_len": len(raw)}
    )
    w_cli.send_raw_bytes(foreign_pickle)
    kind, obj = w_srv_auto.recv_frame(timeout=1.0)
    assert kind == "pickle"
    assert obj == {"fallback_len": len(foreign_pickle)}
    assert w_srv_auto.pickle_fallbacks == 1


# ============================================================================
# 2. All 14 Table 3-1 Feature Families End-to-End over Strict ZMQ Session
# ============================================================================


def test_all_sampling_22_fields_and_stop_7_fields_and_output_options_roundtrip() -> None:
    server, [client] = _make_session_pair(mode="strict")

    # Handshake
    client.open_session.__func__  # sanity
    # Pump open_session across two threads or sequential non-blocking calls
    # Open is sent first, then server handles it, then client reads accepted.
    open_msg = pb.session_pb2.SessionOpen(
        version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
        frontend_label="fe-0",
        want=pb.session_pb2.SessionPreferences(
            tensor_delivery=[
                pb.common_pb2.TENSOR_DELIVERY_SHM,
                pb.common_pb2.TENSOR_DELIVERY_INLINE,
                pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
            ],
            max_inline_tensor_bytes=64 * 1024,
            want_iteration_stats=True,
        ),
    )
    client._req_wire.send_proto(
        ChannelTag.CLIENT_MESSAGE, 0, pb.session_pb2.ClientMessage(open=open_msg)
    )
    kind, fid, acc = server.recv_client_message(timeout=1.0)
    assert kind == "open" and fid == 0 and acc.version.major == 1 and acc.version.minor == 1
    r_kind, r_acc = client.recv_server_message(timeout=1.0)
    assert r_kind == "accepted" and r_acc.session_id == acc.session_id
    client.session_id = r_acc.session_id

    # Dense embedding_bias with 2 non-zero entries -> sparse logit_bias
    dense_bias = [0.0, 1.5, 0.0, -2.25, 0.0]
    sp = _MockSamplingParams(
        end_id=2,
        pad_id=0,
        max_tokens=128,
        min_tokens=4,
        ignore_eos=False,
        stop_token_ids=[99],
        _stop_word_ids=[[50, 51]],
        bad_token_ids=[77],
        _bad_word_ids=[[88, 89]],
        n=2,
        best_of=4,
        use_beam_search=True,
        num_return_beams=2,
        beam_width_array=[2, 4],
        temperature=0.75,
        top_k=40,
        top_p=0.92,
        top_p_decay=0.99,
        top_p_min=0.05,
        top_p_reset_ids=13,
        min_p=0.02,
        seed=123456789,
        repetition_penalty=1.15,
        presence_penalty=0.3,
        frequency_penalty=0.4,
        prompt_ignore_length=8,
        no_repeat_ngram_size=3,
        length_penalty=1.2,
        early_stopping=1,
        beam_search_diversity_rate=0.5,
        embedding_bias=dense_bias,
        logprobs_mode="processed",
        logprobs=5,
        logprob_rank=True,
        prompt_logprobs=3,
        return_context_logits=True,
        return_generation_logits=True,
        return_encoder_output=True,
        return_routed_experts=True,
        additional_context_outputs=["hidden_ctx"],
        additional_generation_outputs=["hidden_gen"],
        return_perf_metrics=True,
        return_time_breakdown=True,
        return_decoding_stats=True,
        return_expanded_prompt=True,
    )
    req = _MockGenerationRequest(
        id=101,
        request_id="req-full-sampling",
        prompt_token_ids=[1, 10, 20, 30],
        encoder_input_token_ids=[5, 6, 7],
        sampling_params=sp,
        streaming=True,
        priority=0.85,
        queue_age_us=4200,
        lora_request={"adapter_id": 7, "name": "sql-lora", "path": "/models/sql", "format": "nemo"},
        scheduling_params=types.SimpleNamespace(
            attention_dp_rank=3,
            attention_dp_relax=False,
            agent_hierarchy=[("root", 1), ("tool", 42)],
            subagent_affinity_id="aff-xyz",
        ),
        conversation_params=types.SimpleNamespace(conversation_id="conv-999"),
        cache_salt="tenant-alpha",
        kv_cache_retention_config=types.SimpleNamespace(
            token_range_retention_configs=[
                types.SimpleNamespace(token_start=0, token_end=16, priority=90, duration_ms=5000),
                types.SimpleNamespace(
                    token_start=16, token_end=None, priority=50, duration_ms=None
                ),
            ],
            decode_retention_priority=70,
            decode_duration_ms=3000,
            transfer_mode=1,  # GDS
            directory="/nvme/kv",
        ),
        kv_hints={
            "protocol_version": "0.1",
            "message_id": "msg-01",
            "extra_env_tag": "keep-me",
            "actions": [
                {
                    "action_id": "act-1",
                    "action_type": "kv.prefetch",
                    "action_version": "1",
                    "payload": {"blocks": [1, 2, 3]},
                    "custom_flag": True,
                }
            ],
        },
        trace_headers={
            "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            "tracestate": "nv=1",
        },
        thinking_budget={"budget": 256, "start_tokens": [1001], "end_tokens": [1002, 1003]},
        logits_processors=["custom_proc_a", "custom_proc_b"],
    )

    client.submit_batch([req])
    kind, fid, (ack, decoded_list) = server.recv_client_message(timeout=1.0)
    assert kind == "submit_batch" and fid == 0
    assert ack.batch_seq == 1 and len(ack.rejected) == 0
    assert len(decoded_list) == 1
    d = decoded_list[0]

    # Verify prompt & encoder tokens
    assert d.handle == 101
    assert d.request_id == "req-full-sampling"
    assert d.prompt_tokens == [1, 10, 20, 30]
    assert d.encoder_input_tokens == [5, 6, 7]
    assert d.streaming is True
    assert d.queue_age_us == 4200

    # Verify all 22 SamplingParams fields
    s = d.sampling
    assert s["num_sequences"] == 1
    assert s["beam_width"] == 4
    assert s["num_return_beams"] == 2
    assert s["beam_width_array"] == [2, 4]
    assert math.isclose(s["temperature"], 0.75, rel_tol=1e-6)
    assert s["top_k"] == 40
    assert math.isclose(s["top_p"], 0.92, rel_tol=1e-6)
    assert math.isclose(s["top_p_decay"], 0.99, rel_tol=1e-6)
    assert math.isclose(s["top_p_min"], 0.05, rel_tol=1e-6)
    assert s["top_p_reset_ids"] == 13
    assert math.isclose(s["min_p"], 0.02, rel_tol=1e-6)
    assert s["seed"] == 123456789
    assert math.isclose(s["repetition_penalty"], 1.15, rel_tol=1e-6)
    assert math.isclose(s["presence_penalty"], 0.3, rel_tol=1e-6)
    assert math.isclose(s["frequency_penalty"], 0.4, rel_tol=1e-6)
    assert s["prompt_ignore_length"] == 8
    assert s["no_repeat_ngram_size"] == 3
    assert math.isclose(s["length_penalty"], 1.2, rel_tol=1e-6)
    assert s["early_stopping"] == 1
    assert math.isclose(s["beam_search_diversity_rate"], 0.5, rel_tol=1e-6)
    assert s["logit_bias"] == [(1, 1.5), (3, -2.25)]
    assert s["logprobs_mode"] == "processed"

    # Verify all 7 StopParams fields
    st = d.stop
    assert st["max_tokens"] == 128
    assert st["min_tokens"] == 4
    assert st["end_id"] == 2
    assert st["pad_id"] == 0
    assert st["ignore_eos"] is False
    assert st["sequences"] == [[99], [50, 51]]
    assert st["bad_sequences"] == [[77], [88, 89]]

    # Verify OutputOptions
    o = d.output
    assert o["logprobs"] == 5
    assert o["logprob_rank"] is True
    assert o["prompt_logprobs"] == 3
    assert o["tensors"] == {
        "context_logits": True,
        "generation_logits": True,
        "encoder_output": True,
        "routed_experts": True,
        "additional_context": ["hidden_ctx"],
        "additional_generation": ["hidden_gen"],
    }
    assert o["metrics"] == {"perf": True, "time_breakdown": True, "decoding_stats": True}
    assert o["return_expanded_prompt"] is True

    # Verify LoRA, ThinkingBudget, named logits processors
    assert d.lora == {"adapter_id": 7, "name": "sql-lora", "path": "/models/sql", "format": "nemo"}
    assert d.thinking_budget == {"budget": 256, "start_tokens": [1001], "end_tokens": [1002, 1003]}
    assert d.logits_processors == ["custom_proc_a", "custom_proc_b"]

    # Verify SchedulingParams + TraceContext
    assert math.isclose(d.sched["priority"], 0.85, rel_tol=1e-6)
    assert d.sched["attention_dp_rank"] == 3
    assert d.sched["attention_dp_relax"] is False
    assert d.sched["agent_hierarchy"] == [("root", 1), ("tool", 42)]
    assert d.sched["subagent_affinity_id"] == "aff-xyz"
    assert d.sched["conversation_id"] == "conv-999"
    assert d.trace == {
        "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        "tracestate": "nv=1",
    }

    # Verify KvParams (salt + retention + hints)
    assert d.kv["cache_salt"] == "tenant-alpha"
    assert len(d.kv["retention"]["ranges"]) == 2
    assert d.kv["retention"]["ranges"][0] == {
        "token_start": 0,
        "token_end": 16,
        "priority": 90,
        "duration_ms": 5000,
    }
    assert d.kv["retention"]["decode_priority"] == 70
    assert d.kv["retention"]["transfer_mode"] == 1
    assert d.kv["retention"]["directory"] == "/nvme/kv"
    assert d.kv["hints"]["protocol_version"] == "0.1"
    assert d.kv["hints"]["unknown_fields"] == {"extra_env_tag": "keep-me"}
    assert d.kv["hints"]["actions"][0]["payload"] == {"blocks": [1, 2, 3]}
    assert d.kv["hints"]["actions"][0]["unknown_fields"] == {"custom_flag": True}

    # Strict zero-pickle invariant
    assert client.get_wire_stats()["pickle_fallbacks"] == 0
    assert server.get_wire_stats()["pickle_fallbacks"] == 0


def test_guided_decoding_all_6_kinds_and_callable_rejection() -> None:
    guided_cases = [
        (
            {"json_schema": {"type": "object", "properties": {"a": {"type": "integer"}}}},
            "json_schema",
        ),
        ({"json_object": True}, "json_object"),
        ({"regex": r"[A-Z]{3}-\d{4}"}, "regex"),
        ({"ebnf_grammar": 'root ::= "yes" | "no"'}, "ebnf_grammar"),
        ({"structural_tag": '{"type":"triggered_tags"}'}, "structural_tag"),
        ({"choice": ["alpha", "beta", "gamma"]}, "choice"),
    ]
    reqs = [
        _MockGenerationRequest(
            id=i + 1,
            prompt_token_ids=[1, 2, 3],
            sampling_params=_MockSamplingParams(guided_decoding=gd),
        )
        for i, (gd, _k) in enumerate(guided_cases)
    ]
    cmsg = encode_generation_requests(reqs, strict=True)
    decoded = decode_submit_batch(cmsg)
    assert len(decoded) == 6
    for idx, (_gd, expected_kind) in enumerate(guided_cases):
        assert decoded[idx].guided["kind"] == expected_kind
    assert decoded[5].guided["choices"] == ["alpha", "beta", "gamma"]

    # ThinkingBudgetLogitsProcessor is cleanly extracted into ThinkingBudget
    tb_proc = ThinkingBudgetLogitsProcessor(64, [151667], [151668])
    tb_req = _MockGenerationRequest(
        id=99,
        prompt_token_ids=[1, 2],
        sampling_params=_MockSamplingParams(logits_processor=tb_proc),
    )
    tb_dec = decode_submit_batch(encode_generation_requests([tb_req], strict=True))[0]
    assert tb_dec.thinking_budget == {
        "budget": 64,
        "start_tokens": [151667],
        "end_tokens": [151668],
    }

    # Arbitrary Python callable logits_processor MUST raise UnsupportedCallableError in strict mode
    bad_req = _MockGenerationRequest(
        id=100,
        prompt_token_ids=[1, 2],
        sampling_params=_MockSamplingParams(
            logits_processor=lambda rid, logits, tids, sp, cid: None
        ),
    )
    with pytest.raises(UnsupportedCallableError):
        encode_generation_requests([bad_req], strict=True)


def test_multimodal_media_and_preprocessed_inline_shm_blob() -> None:
    blobs = LocalBlobStore()

    # 1. MEDIA mode with URL, inline bytes, BlobLocation, and CAP-20 io_options/processor_options
    media_blob = blobs.put_blob(b"FAKE-VIDEO-BYTES-1234567890", session_id=1, handle=201)
    req_media = _MockGenerationRequest(
        id=201,
        prompt_token_ids=[1, 32000, 32001, 5],
        sampling_params=_MockSamplingParams(return_expanded_prompt=True),
        multimodal_params={
            "media": [
                {
                    "modality": "image",
                    "url": "https://example.invalid/cat.png",
                    "mime_type": "image/png",
                    "uuid": "u-img-1",
                    "placeholder_index": 0,
                },
                {
                    "modality": "audio",
                    "data": b"\x00\x01\x02\x03",
                    "mime_type": "audio/wav",
                    "placeholder_index": 1,
                },
                {
                    "modality": "video",
                    "blob": media_blob,
                    "mime_type": "video/mp4",
                    "placeholder_index": 2,
                },
            ],
            "io_options": {"video.num_frames": 8, "image.do_resize": True},
            "processor_options": {"max_pixels": 1003520, "fps": 2.5},
        },
    )
    cmsg_m = encode_generation_requests([req_media], blob_store=blobs, session_id=1, strict=True)
    dec_m = decode_submit_batch(cmsg_m, blob_store=blobs, session_id=1)[0]
    assert dec_m.mm["mode"] == "media"
    assert len(dec_m.mm["media"]) == 3
    assert dec_m.mm["media"][0]["url"] == "https://example.invalid/cat.png"
    assert dec_m.mm["media"][0]["uuid"] == "u-img-1"
    assert dec_m.mm["media"][1]["data"] == b"\x00\x01\x02\x03"
    assert dec_m.mm["media"][2]["data"] == b"FAKE-VIDEO-BYTES-1234567890"
    assert dec_m.mm["io_options"] == {"video.num_frames": 8, "image.do_resize": True}
    assert dec_m.mm["processor_options"] == {"max_pixels": 1003520, "fps": 2.5}

    # 2. PREPROCESSED mode across INLINE, SHM, and BLOB_FETCH deliveries
    pixel_tensor = _make_f32_tensor((2, 4), [float(i) for i in range(8)])
    emb_tensor = _make_f32_tensor((4, 3), [float(i) * 0.5 for i in range(12)])
    mm_input = types.SimpleNamespace(
        multimodal_hashes=[[1, 2, 3, 4, 5, 6, 7, 8]],
        multimodal_positions=[4],
        multimodal_lengths=[16],
        multimodal_uuids=["img-uuid-0"],
        multimodal_item_run_cu_offsets=[0, 2],
        multimodal_run_positions=[4, 12],
        multimodal_run_lengths=[8, 8],
    )
    item_meta = types.SimpleNamespace(
        item_refs=[("image", 0)],
        encoder_token_lengths=[16],
        output_embedding_lengths=[16],
        input_partitions={
            "image": {
                "pixel_values": types.SimpleNamespace(item_axis=0, item_lengths=(2,)),
            }
        },
    )
    req_pre = _MockGenerationRequest(
        id=202,
        prompt_token_ids=[1, 2, 3, 4] + [999] * 16,
        sampling_params=_MockSamplingParams(),
        multimodal_params={
            "multimodal_input": mm_input,
            "multimodal_data": {
                "image": {"pixel_values": pixel_tensor, "grid_thw": [1, 2, 2]},
                "multimodal_encoder_item_metadata": item_meta,
            },
            "embeddings": [(0, emb_tensor)],
        },
    )

    for delivery_mode in (
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_SHM,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    ):
        cmsg_p = encode_generation_requests(
            [req_pre],
            blob_store=blobs,
            session_id=1,
            delivery_pref=(delivery_mode,),
            max_inline_bytes=1024 if delivery_mode == pb.common_pb2.TENSOR_DELIVERY_INLINE else 0,
            strict=True,
        )
        # Verify actual wire location kind matches requested delivery
        mi0 = cmsg_p.submit_batch.requests[0].mm.model_inputs[0]
        if mi0.path == "image.pixel_values":
            loc = mi0.tensor.WhichOneof("location")
            expected_loc = {
                pb.common_pb2.TENSOR_DELIVERY_INLINE: "inline_bytes",
                pb.common_pb2.TENSOR_DELIVERY_SHM: "shm",
                pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH: "blob",
            }[delivery_mode]
            assert loc == expected_loc

        dec_p = decode_submit_batch(
            cmsg_p,
            blob_store=blobs,
            session_id=1,
            unlink_shm=(delivery_mode == pb.common_pb2.TENSOR_DELIVERY_SHM),
        )[0]
        assert dec_p.mm["mode"] == "preprocessed"
        assert dec_p.mm["items"][0]["hash_i32"] == [1, 2, 3, 4, 5, 6, 7, 8]
        assert dec_p.mm["items"][0]["run_positions"] == [4, 12]
        assert dec_p.mm["model_inputs"]["image.grid_thw"] == [1, 2, 2]
        assert dec_p.mm["model_inputs"]["image.pixel_values"].reshape(-1).tolist() == [
            float(i) for i in range(8)
        ]
        assert dec_p.mm["embeddings"][0]["tensor"].reshape(-1).tolist() == [
            float(i) * 0.5 for i in range(12)
        ]
        assert dec_p.mm["item_metadata"]["item_refs"] == [("image", 0)]
        assert dec_p.mm["item_metadata"]["partitions"][0]["item_lengths"] == [2]


def test_disagg_context_first_and_gen_first_full_handoff_roundtrip() -> None:
    handoff_key = b"H" * 32
    handoff_keys = {"k1": handoff_key}

    # --- Context-first flow ---
    # 1. Client submits CONTEXT_ONLY request
    ctx_req = _MockGenerationRequest(
        id=301,
        prompt_token_ids=[1, 11, 22, 33],
        sampling_params=_MockSamplingParams(max_tokens=32, logprobs=2),
        disaggregated_params=types.SimpleNamespace(
            request_type="context_only",
            disagg_request_id=1 << 42,
            schedule_style="context_first",
        ),
    )
    ctx_cmsg = encode_generation_requests([ctx_req], strict=True)
    ctx_dec = decode_submit_batch(ctx_cmsg)[0]
    assert ctx_dec.phase == "context_only"
    assert ctx_dec.disagg["request_id"] == (1 << 42)
    assert ctx_dec.disagg["schedule_style"] == "context_first"

    # 2. Context engine emits CONTEXT_DONE with SignedHandoff (first_gen_tokens, logprobs,
    #    logits, draft_tokens, ctx_dp_rank, endpoint, opaque_state, remote_tail_start, mRoPE)
    first_logits = _make_f32_tensor((1, 4), [0.1, 0.2, 0.3, 0.4])
    mrope_ids = _make_i64_tensor((3, 2), [0, 1, 0, 1, 0, 1])
    mrope_deltas = _make_i64_tensor((1, 1), [-2])
    ctx_rsp = ZmqStepResponse(
        client_id=301,
        request_id=9001,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            output_token_ids=[[]],
            finish_reasons=[ZmqFinishReason.CONTEXT_DONE],
            row_flags=wc.ROW_FLAG_FIRST_ROW | wc.ROW_FLAG_SEQ_FINAL | wc.ROW_FLAG_REQUEST_DONE,
            prompt_len=4,
            effective_max_tokens=32,
            ctx_usage={"prompt_tokens": 4, "prompt_tokens_details": {"cached_tokens": 2}},
            context_phase_params=ZmqContextPhaseParams(
                first_gen_tokens=[44],
                req_id=1 << 42,
                opaque_state=b"nixl-state-blob",
                draft_tokens=[45, 46],
                ctx_dp_rank=2,
                disagg_info_endpoint="tcp://10.0.0.1:19000",
            ),
            first_gen_log_probs=[{44: ZmqLogprob(-0.25, 1), 45: ZmqLogprob(-1.5, 2)}],
            first_gen_logits=[first_logits],
            remote_tail_start=3,
            mrope_position_ids=mrope_ids,
            mrope_position_deltas=mrope_deltas,
        ),
    )
    srv_msg = encode_step_responses(
        [ctx_rsp],
        frame_seq=1,
        iter_first=10,
        iter_last=10,
        handoff_key=handoff_key,
        handoff_key_id="k1",
    )
    decoded_rsps = decode_step_frame(
        srv_msg, handoff_keys=handoff_keys, require_handoff_signature=True
    )
    assert len(decoded_rsps) == 1
    out = decoded_rsps[0]
    assert hasattr(out, "has_error") and not out.has_error()
    r = out.result
    assert r.is_final is True
    assert r.context_phase_params.req_id == (1 << 42)
    assert r.context_phase_params.first_gen_tokens == [44]
    assert r.context_phase_params.draft_tokens == [45, 46]
    assert r.context_phase_params.ctx_dp_rank == 2
    assert r.context_phase_params.disagg_info_endpoint == "tcp://10.0.0.1:19000"
    assert r.context_phase_params.opaque_state == b"nixl-state-blob"
    assert r.remote_tail_start == 3
    assert r.ctx_usage["prompt_tokens"] == 4
    assert r.ctx_usage["prompt_tokens_details"]["cached_tokens"] == 2
    assert r.first_gen_logits[0].reshape(-1).tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert r.mrope_position_ids.reshape(-1).tolist() == [0, 1, 0, 1, 0, 1]
    assert r.mrope_position_deltas.reshape(-1).tolist() == [-2]
    assert 44 in r.first_gen_log_probs[0]

    # 3. Forward SignedHandoff verbatim into GENERATION_ONLY request
    gen_req = _MockGenerationRequest(
        id=302,
        prompt_token_ids=[1, 11, 22, 33],
        sampling_params=_MockSamplingParams(max_tokens=32),
        disaggregated_params=types.SimpleNamespace(
            request_type="generation_only",
            disagg_request_id=1 << 42,
            schedule_style="context_first",
            signed_handoff=r.signed_handoff,
            ctx_usage=r.ctx_usage,
            orig_elapsed_s=0.015,
        ),
    )
    gen_cmsg = encode_generation_requests([gen_req], strict=True)
    gen_dec = decode_submit_batch(
        gen_cmsg, handoff_keys=handoff_keys, require_handoff_signature=True
    )[0]
    assert gen_dec.phase == "generation_only"
    assert gen_dec.queue_age_us == 15000
    assert gen_dec.disagg["handoff"]["ctx_endpoint"] == "tcp://10.0.0.1:19000"
    assert gen_dec.disagg["handoff"]["first_gen_tokens"] == [44]
    assert gen_dec.disagg["prefill_usage"]["prompt_tokens"] == 4

    # 4. Gen-first flow with RendezvousTicket (unsigned handoff subset)
    ticket = pb.disagg_pb2.RendezvousTicket(
        ctx_instance_id="ctx-host-7",
        transfer_backend="nixl",
        attention_dp_rank=1,
        endpoint="tcp://10.0.0.7:19001",
        issued_at_unix_ms=1700000000000,
        ttl_ms=60000,
        key_id="k1",
        mac=b"M" * 32,
    )
    gen_first_req = _MockGenerationRequest(
        id=303,
        prompt_token_ids=[1, 2, 3],
        sampling_params=_MockSamplingParams(max_tokens=16),
        disaggregated_params=types.SimpleNamespace(
            request_type="generation_only",
            disagg_request_id=(1 << 42) + 1,
            schedule_style="generation_first",
            ctx_instance_id="ctx-host-7",
            ctx_info_endpoint="tcp://10.0.0.7:19001",
            rendezvous_ticket=ticket,
        ),
    )
    gf_dec = decode_submit_batch(encode_generation_requests([gen_first_req], strict=True))[0]
    assert gf_dec.disagg["schedule_style"] == "generation_first"
    assert (
        gf_dec.disagg["handoff"]["raw_handoff"].rendezvous_ticket.endpoint == "tcp://10.0.0.7:19001"
    )


def test_step_frame_beam_replace_stop_index_logprobs_prompt_logprobs_perf_spec_tensors() -> None:
    blobs = LocalBlobStore()

    # PromptLogprobs: inline + SHM + BLOB_FETCH + sharded has_more
    plp_entries = [
        {10: ZmqLogprob(-0.1, 1), 11: ZmqLogprob(-1.2, 2)},
        {20: ZmqLogprob(-0.3, 1), 21: ZmqLogprob(-2.0, 2)},
        {30: ZmqLogprob(-0.5, 3), 31: ZmqLogprob(-0.2, 1)},
    ]
    plp_ids = [10, 20, 30]
    for mode_deliv, max_inl in [
        (pb.common_pb2.TENSOR_DELIVERY_INLINE, 0),
        (pb.common_pb2.TENSOR_DELIVERY_SHM, 1),
        (pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH, 1),
    ]:
        enc_plp = encode_prompt_logprobs(
            plp_entries,
            plp_ids,
            start=2,
            has_more=True,
            max_inline_bytes=max_inl,
            delivery_pref=(mode_deliv,),
            blob_store=blobs,
            session_id=1,
            handle=401,
        )
        dec_plp = decode_prompt_logprobs(
            enc_plp,
            blob_store=blobs,
            session_id=1,
            unlink_shm=(mode_deliv == pb.common_pb2.TENSOR_DELIVERY_SHM),
        )
        assert dec_plp["start"] == 2
        assert dec_plp["count"] == 3
        assert dec_plp["has_more"] is True
        assert dec_plp["ids"] == [10, 20, 30]
        assert dec_plp["entries"][2][30].rank == 3
        assert math.isclose(dec_plp["entries"][0][10].logprob, -0.1, rel_tol=1e-5)

    # Full step response with beam replace_from, stop_index, logprobs, streaming OutputTensor,
    # routed_experts, context_logits, encoder_output, perf timing, time_breakdown, spec stats
    ctx_logits = _make_f32_tensor((3, 4), [float(i) for i in range(12)])
    gen_logits_seg = _make_f32_tensor((2, 4), [float(i) * 0.25 for i in range(8)])
    enc_out = _make_f32_tensor((2, 2), [1.0, 2.0, 3.0, 4.0])
    routed_exp = _make_i16_tensor((2, 2), [0, 3, -1, 1])

    rsp = ZmqStepResponse(
        client_id=401,
        request_id=7777,
        result=ZmqStepResult(
            is_final=True,
            is_request_done=True,
            sequence_index=1,
            output_token_ids=[[100, 101]],
            cum_log_probs=[-0.75],
            log_probs=[
                [
                    {100: ZmqLogprob(-0.25, 1), 200: ZmqLogprob(-1.1, 2)},
                    {101: ZmqLogprob(-0.5, 2), 201: ZmqLogprob(-0.4, 1)},
                ]
            ],
            finish_reasons=[ZmqFinishReason.STOP_WORDS],
            stop_index=1,
            replace_from=0,
            row_flags=wc.ROW_FLAG_FIRST_ROW | wc.ROW_FLAG_SEQ_FINAL | wc.ROW_FLAG_REQUEST_DONE,
            prompt_len=3,
            effective_max_tokens=16,
            max_tokens_clamped=True,
            expanded_prompt_tokens=[1, 2, 3, 4],
            prompt_logprobs={"entries": plp_entries, "ids": plp_ids, "start": 0},
            context_logits=ctx_logits,
            encoder_output=enc_out,
            routed_experts=routed_exp,
            additional_context_outputs={"ctx_feat": _make_f32_tensor((2,), [9.0, 8.0])},
            streaming_tensor_ranges=[
                (pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS, "", (0, 2), gen_logits_seg)
            ],
            cached_tokens=2,
            decoding_iter=5,
            avg_decoded_tokens_per_iter=1.8,
            per_pos_drafted=[5, 4],
            per_pos_accepted=[4, 2],
            spec_dec_totals=(6, 9),
            request_perf_metrics={
                "host_accept_ns": 1000,
                "queue_us": 50,
                "first_scheduled_us": 60,
                "first_token_us": 200,
                "last_token_us": 950,
                "kv_transfer_start_us": 70,
                "kv_transfer_end_us": 120,
                "kv_transfer_bytes": 4096,
                "kv_blocks": {"allocated": 8, "new_blocks": 6, "reused": 2, "missed": 6},
                "kv_cache_hit_rate": 0.25,
                "first_iter": 10,
                "last_iter": 15,
            },
            time_breakdown_metrics={
                "steps": [
                    {
                        "iter": 11,
                        "forward_start_us": 100,
                        "forward_end_us": 150,
                        "sample_start_us": 150,
                        "sample_end_us": 160,
                        "gpu_forward_ms": 0.45,
                        "gpu_sample_ms": 0.05,
                        "token_us": 165,
                    }
                ],
                "ctx_chunks": [],
                "ctx_gpu_forward_ms": 1.2,
                "ctx_gpu_sample_ms": 0.1,
            },
        ),
    )

    err_rsp = ZmqStepResponse(
        client_id=402,
        request_id=7778,
        error_msg="grammar compile failed",
        error_info={
            "code": int(pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT),
            "field": "guided.ebnf_grammar",
        },
    )

    srv_msg = encode_step_responses(
        [rsp, err_rsp],
        frame_seq=7,
        iter_first=10,
        iter_last=15,
        tensor_delivery=(pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,),
        max_inline_bytes=0,
        blob_store=blobs,
        session_id=1,
    )
    out_list = decode_step_frame(srv_msg, blob_store=blobs, session_id=1)
    assert len(out_list) == 2

    # Verify normal row
    o0 = out_list[0]
    assert o0.client_id == 401 and o0.request_id == 7777 and not o0.has_error()
    r0 = o0.result
    assert r0.is_final is True and r0.is_request_done is True
    assert r0.sequence_index == 1
    assert r0.output_token_ids == [[100, 101]]
    assert r0.stop_index == 1
    assert r0.replace_from == 0
    assert r0.cum_log_probs == pytest.approx([-0.75])
    assert r0.log_probs[0][0][100].logprob == pytest.approx(-0.25)
    assert r0.log_probs[0][1][101].rank == 2
    assert r0.cached_tokens == 2
    assert r0.decoding_iter == 5
    assert r0.avg_decoded_tokens_per_iter == pytest.approx(1.8)
    assert r0.per_pos_drafted == [5, 4]
    assert r0.per_pos_accepted == [4, 2]
    assert r0.spec_dec_totals == (6, 9)
    assert r0.request_perf_metrics["kv_transfer_bytes"] == 4096
    assert r0.request_perf_metrics["kv_blocks"]["reused"] == 2
    assert r0.time_breakdown_metrics["ctx_gpu_forward_ms"] == pytest.approx(1.2)
    assert r0.time_breakdown_metrics["steps"][0]["iter"] == 11
    assert r0.context_logits.reshape(-1).tolist() == [float(i) for i in range(12)]
    assert r0.generation_logits.reshape(-1).tolist() == pytest.approx(
        [float(i) * 0.25 for i in range(8)]
    )
    assert r0.encoder_output.reshape(-1).tolist() == [1.0, 2.0, 3.0, 4.0]
    assert r0.routed_experts.reshape(-1).tolist() == [0, 3, -1, 1]
    assert r0.additional_context_outputs["ctx_feat"].reshape(-1).tolist() == [9.0, 8.0]
    assert r0.expanded_prompt_tokens == [1, 2, 3, 4]
    assert r0.max_tokens_clamped is True
    assert r0.streaming_tensor_ranges[0][2] == (0, 2)

    # Verify error row
    o1 = out_list[1]
    assert o1.client_id == 402 and o1.has_error()
    assert o1.error_msg == "grammar compile failed"
    assert o1.error_info["code"] == int(pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT)
    assert o1.error_info["field"] == "guided.ebnf_grammar"


# ============================================================================
# 3. CancelBatch, Multi-Frontend Routing, Backlog Merge & Backpressure
# ============================================================================


def test_cancel_batch_and_multi_frontend_routing() -> None:
    cancelled_log: list[tuple[int, Any]] = []
    server, clients = _make_session_pair(
        mode="strict",
        num_frontends=2,
        on_cancel=lambda fid, cb: cancelled_log.append((fid, cb)),
    )

    # Open sessions for frontend 0 and frontend 1
    for fid, cli in enumerate(clients):
        cli._req_wire.send_proto(
            ChannelTag.CLIENT_MESSAGE,
            fid,
            pb.session_pb2.ClientMessage(
                open=pb.session_pb2.SessionOpen(
                    version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
                    frontend_label=f"fe-{fid}",
                )
            ),
        )
        k, rfid, acc = server.recv_client_message(timeout=1.0)
        assert k == "open" and rfid == fid
        rk, racc = cli.recv_server_message(timeout=1.0)
        assert rk == "accepted" and racc.session_id == acc.session_id
        cli.session_id = racc.session_id

    # Namespaced handles: frontend 0 -> h0, frontend 1 -> h1
    h0 = (0 << FRONTEND_ID_SHIFT) | 11
    h1 = (1 << FRONTEND_ID_SHIFT) | 22
    clients[0].submit_batch(
        [
            _MockGenerationRequest(
                id=h0, prompt_token_ids=[1, 2], sampling_params=_MockSamplingParams()
            )
        ]
    )
    clients[1].submit_batch(
        [
            _MockGenerationRequest(
                id=h1, prompt_token_ids=[3, 4], sampling_params=_MockSamplingParams()
            )
        ]
    )
    for _ in range(2):
        server.recv_client_message(timeout=1.0)
    for cli in clients:
        k, ack = cli.recv_server_message(timeout=1.0)
        assert k == "submit_ack" and len(ack.rejected) == 0

    # Publish mixed responses; server routes strictly by frontend_id lane
    emitted = server.publish_step_responses(
        [
            ZmqStepResponse(
                client_id=h0,
                request_id=1,
                result=ZmqStepResult(
                    output_token_ids=[[50]], finish_reasons=[ZmqFinishReason.NOT_FINISHED]
                ),
            ),
            ZmqStepResponse(
                client_id=h1,
                request_id=2,
                result=ZmqStepResult(
                    output_token_ids=[[60]],
                    finish_reasons=[ZmqFinishReason.END_ID],
                    is_final=True,
                    is_request_done=True,
                ),
            ),
        ],
        iter_num=1,
    )
    assert set(emitted.keys()) == {0, 1}

    k0, rsps0 = clients[0].recv_server_message(timeout=1.0, auto_progress=False)
    k1, rsps1 = clients[1].recv_server_message(timeout=1.0, auto_progress=False)
    assert (
        k0 == "frame"
        and len(rsps0) == 1
        and rsps0[0].client_id == h0
        and rsps0[0].result.output_token_ids == [[50]]
    )
    assert (
        k1 == "frame"
        and len(rsps1) == 1
        and rsps1[0].client_id == h1
        and rsps1[0].result.output_token_ids == [[60]]
    )

    # CancelBatch with explicit handles + all_flag + piggybacked consumed_frame_seq
    clients[0].cancel_batch(
        [h0],
        reason=pb.common_pb2.CANCEL_REASON_STOP_STRING,
        all_flag=False,
    )
    ck, cfid, dec_cb = server.recv_client_message(timeout=1.0)
    assert ck == "cancel_batch" and cfid == 0
    assert dec_cb.cancels == [(h0, int(pb.common_pb2.CANCEL_REASON_STOP_STRING))]
    assert dec_cb.consumed_frame_seq == 1
    assert server.get_session_state(0).consumed_frame_seq == 1
    assert len(cancelled_log) == 1

    # Also test cancel_batch(all_flag=True) roundtrip
    cb_all = decode_cancel_batch(
        encode_cancel_batch(
            all_flag=True, all_reason=pb.common_pb2.CANCEL_REASON_SHUTDOWN, consumed_frame_seq=9
        )
    )
    assert cb_all.all is True
    assert cb_all.all_reason == int(pb.common_pb2.CANCEL_REASON_SHUTDOWN)
    assert cb_all.consumed_frame_seq == 9

    assert server.get_wire_stats()["pickle_fallbacks"] == 0
    assert clients[0].get_wire_stats()["pickle_fallbacks"] == 0
    assert clients[1].get_wire_stats()["pickle_fallbacks"] == 0


def test_backpressure_soft_hard_watermarks_and_backlog_frame_merging() -> None:
    slow_events: list[tuple[int, set[int]]] = []
    tight_limits = default_session_limits()
    tight_limits.merge_unconsumed_frames = 2
    tight_limits.merge_unconsumed_bytes = 10_000_000
    tight_limits.session_soft_unconsumed_bytes = 250
    tight_limits.session_hard_unconsumed_bytes = 600

    server, [client] = _make_session_pair(
        mode="strict",
        limits=tight_limits,
        on_slow_consumer=lambda fid, handles: slow_events.append((fid, handles)),
    )
    # Open session
    client._req_wire.send_proto(
        ChannelTag.CLIENT_MESSAGE,
        0,
        pb.session_pb2.ClientMessage(
            open=pb.session_pb2.SessionOpen(
                version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
                frontend_label="fe-bp",
            )
        ),
    )
    server.recv_client_message(timeout=1.0)
    client.recv_server_message(timeout=1.0)

    # Submit request 1
    client.submit_batch(
        [
            _MockGenerationRequest(
                id=1, prompt_token_ids=[1, 2], sampling_params=_MockSamplingParams()
            )
        ]
    )
    server.recv_client_message(timeout=1.0)
    client.recv_server_message(timeout=1.0)  # submit_ack

    # Emit 2 frames without client reporting progress -> hits merge_unconsumed_frames=2
    f1 = server.publish_step_responses(
        [ZmqStepResponse(client_id=1, request_id=1, result=ZmqStepResult(output_token_ids=[[10]]))],
        iter_num=1,
    )
    f2 = server.publish_step_responses(
        [ZmqStepResponse(client_id=1, request_id=1, result=ZmqStepResult(output_token_ids=[[11]]))],
        iter_num=2,
    )
    assert f1 == {0: 1} and f2 == {0: 2}

    # Frames 3 and 4 coalesce inside pending_rows (not emitted until flush)
    f3 = server.publish_step_responses(
        [ZmqStepResponse(client_id=1, request_id=1, result=ZmqStepResult(output_token_ids=[[12]]))],
        iter_num=3,
    )
    f4 = server.publish_step_responses(
        [ZmqStepResponse(client_id=1, request_id=1, result=ZmqStepResult(output_token_ids=[[13]]))],
        iter_num=4,
    )
    assert f3 == {} and f4 == {}

    # Because total_unconsumed_bytes >= soft watermark (250B), new SubmitBatch is rejected OVERLOADED
    client.submit_batch(
        [
            _MockGenerationRequest(
                id=2, prompt_token_ids=[1, 2], sampling_params=_MockSamplingParams()
            )
        ]
    )
    _, _, (ack2, accepted2) = server.recv_client_message(timeout=1.0)
    assert len(accepted2) == 0
    assert len(ack2.rejected) == 1
    assert ack2.rejected[0].error.code == pb.common_pb2.ERROR_CODE_OVERLOADED

    # Force-flush merged frame -> delivers combined tokens [12, 13] + piggybacked ack2 in frame_seq=3
    flushed_seq = server.flush_lane(0)
    assert flushed_seq == 3

    # Drain frames 1, 2, 3 on client
    _, r1 = client.recv_server_message(timeout=1.0, auto_progress=False)
    _, r2 = client.recv_server_message(timeout=1.0, auto_progress=False)
    _, r3 = client.recv_server_message(timeout=1.0, auto_progress=False)
    assert r1[0].result.output_token_ids == [[10]]
    assert r2[0].result.output_token_ids == [[11]]
    assert r3[0].result.output_token_ids == [[12, 13]]
    assert any(a.batch_seq == ack2.batch_seq for a in client.received_acks)

    # Breach hard watermark -> SlowConsumerError and cancels inflight handle 1
    with pytest.raises(SlowConsumerError):
        server.publish_step_responses(
            [
                ZmqStepResponse(
                    client_id=1,
                    request_id=1,
                    result=ZmqStepResult(output_token_ids=[list(range(200))]),
                )
            ],
            iter_num=5,
        )
    assert len(slow_events) == 1 and 1 in slow_events[0][1]
    assert server.get_wire_stats()["pickle_fallbacks"] == 0


# ============================================================================
# 4. ControlService (all 13 RPCs + 8 Admin subcommands) & BlobService (3 RPCs)
# ============================================================================


def test_control_service_all_13_rpcs_and_blob_service_3_rpcs() -> None:
    key = os.urandom(32)
    router_q = InMemoryZmqQueue.make_router("ctrl_router")
    dealer_q = InMemoryZmqQueue(is_router=False, name="ctrl_dealer")
    dealer_q.connect_dealer(router_q, identity=b"fe-ctrl-0")

    lora_events: list[Any] = []
    backend = ControlBackend(
        instance_id="ctx-host-42",
        on_lora_changed=lambda ev: lora_events.append(ev),
    )
    # Seed state for stats, kv events, handoffs, transceiver
    backend.iteration_stats = [
        pb.stats_pb2.IterationStats(iter=1, num_active_requests=2, iter_latency_ms=4.5),
        pb.stats_pb2.IterationStats(iter=2, num_active_requests=3, iter_latency_ms=5.1),
        pb.stats_pb2.IterationStats(iter=3, num_active_requests=1, iter_latency_ms=3.9),
    ]
    backend.kv_events = [
        pb.stats_pb2.KvEvent(
            event_id=10,
            kind=pb.stats_pb2.KV_EVENT_KIND_CREATED,
            created=pb.stats_pb2.KvEventCreated(num_blocks_per_cache_level=[64]),
        ),
        pb.stats_pb2.KvEvent(
            event_id=11,
            kind=pb.stats_pb2.KV_EVENT_KIND_REMOVED,
            removed=pb.stats_pb2.KvEventRemoved(block_hashes=[0xABCDEF]),
        ),
    ]
    backend.active_handoffs = {1001: "CREATED", 1002: "TRANSFERRING", 1003: "RUNNING_CTX"}
    backend.transceiver_state = b"\xde\xad\xbe\xef"
    backend.load_snapshot = pb.control_pb2.LoadInfo(
        running_requests=4,
        queued_requests=2,
        kv_blocks_used=128,
        kv_blocks_total=1024,
        per_dp_rank=[
            pb.control_pb2.DpRankLoad(
                dp_rank=0, running_requests=2, kv_blocks_used=64, kv_blocks_total=512
            ),
            pb.control_pb2.DpRankLoad(
                dp_rank=1, running_requests=2, kv_blocks_used=64, kv_blocks_total=512
            ),
        ],
    )

    server = ZmqControlServer(router_q, key, backend=backend, mode="strict", fetch_chunk_size=16)
    client = ZmqControlClient(dealer_q, key, mode="strict", upload_chunk_size=16)
    server.start_background(poll_timeout_s=0.01)

    try:
        # 1. GetInfo
        info = client.get_info()
        assert info.server.version.major == 1 and info.server.version.minor == 1
        assert info.capabilities.disagg.instance_id == "ctx-host-42"

        # 2. Health (with probe=True)
        h = client.health(probe=True)
        assert h.state == pb.control_pb2.HEALTH_STATE_SERVING
        assert h.active_handoffs == 3
        assert any(c.name == "probe" and c.ok for c in h.checks)

        # 3. GetLoad (including v1.1 P-2 sampled_at_unix_nanos)
        load = client.get_load()
        assert load.running_requests == 4
        assert load.HasField("sampled_at_unix_nanos") and load.sampled_at_unix_nanos > 0
        assert len(load.per_dp_rank) == 2
        assert load.per_dp_rank[0].HasField("sampled_at_unix_nanos")

        # 4. GetKvCapacity
        cap = client.get_kv_capacity()
        assert cap.max_blocks == 1024 and cap.tokens_per_block == 32

        # 5. GetIterationStats (filtered by since_iter & max_count)
        istats = client.get_iteration_stats(since_iter=1, max_count=1)
        assert len(istats.stats) == 1 and istats.stats[0].iter == 2

        # 6. SubscribeKvEvents (server-streaming with from_event_id)
        sub_batches = client.subscribe_kv_events(from_event_id=10)
        assert len(sub_batches) == 1
        assert [e.event_id for e in sub_batches[0].events] == [11]

        # 7. GetKvEvents (pull & drain)
        pulled = client.get_kv_events(max_count=10)
        assert [e.event_id for e in pulled.events] == [10, 11]
        assert len(client.get_kv_events().events) == 0

        # 8. ReleaseHandoffs (RELEASED, IN_TRANSFER, PENDING_CANCELLED, NOT_FOUND)
        rel = client.release_handoffs(
            [
                ("ctx-host-42", 1001),
                ("ctx-host-42", 1002),
                ("ctx-host-42", 1003),
                ("ctx-host-42", 9999),
            ]
        )
        statuses = [r.status for r in rel.results]
        assert statuses == [
            pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED,
            pb.control_pb2.RELEASE_HANDOFF_STATUS_IN_TRANSFER,
            pb.control_pb2.RELEASE_HANDOFF_STATUS_PENDING_CANCELLED,
            pb.control_pb2.RELEASE_HANDOFF_STATUS_NOT_FOUND,
        ]

        # 9. GetTransceiverState
        ts = client.get_transceiver_state()
        assert ts.state == b"\xde\xad\xbe\xef"

        # 10-12. LoraLoad / LoraList / LoraUnload + conflict check
        lr = client.lora_load(55, "coder", "/loras/coder", fmt=pb.common_pb2.LORA_FORMAT_HF)
        assert lr.adapter.adapter_id == 55
        with pytest.raises(ControlRpcError):
            client.lora_load(55, "coder", "/loras/other_path")
        ll = client.lora_list()
        assert [a.adapter_id for a in ll.adapters] == [55]
        client.lora_unload(55)
        assert len(client.lora_list().adapters) == 0
        assert len(lora_events) == 2

        # 13. Admin: all 8 subcommands
        assert (
            client.admin(
                pb.control_pb2.AdminRequest(
                    start_profile=pb.control_pb2.StartProfileCommand(
                        output_dir="/tmp/prof",
                        num_steps=5,
                        start_step=1,
                        activities=["cpu", "cuda"],
                    )
                )
            ).message
            == "profile_started"
        )
        assert (
            client.admin(
                pb.control_pb2.AdminRequest(stop_profile=pb.control_pb2.StopProfileCommand())
            ).message
            == "profile_stopped"
        )
        assert (
            client.admin(
                pb.control_pb2.AdminRequest(sleep=pb.control_pb2.SleepCommand(tags=["kv_cache"]))
            ).message
            == "slept"
        )
        ms = client.admin(
            pb.control_pb2.AdminRequest(get_memory_status=pb.control_pb2.GetMemoryStatusCommand())
        )
        assert ms.memory_status.state == pb.control_pb2.RUNTIME_MEMORY_STATE_PARKED
        assert list(ms.memory_status.parked_tags) == ["kv_cache"]
        assert (
            client.admin(
                pb.control_pb2.AdminRequest(wakeup=pb.control_pb2.WakeupCommand(tags=["kv_cache"]))
            ).message
            == "woke_up"
        )
        ms2 = client.admin(
            pb.control_pb2.AdminRequest(get_memory_status=pb.control_pb2.GetMemoryStatusCommand())
        )
        assert ms2.memory_status.state == pb.control_pb2.RUNTIME_MEMORY_STATE_RUNNING
        assert (
            client.admin(
                pb.control_pb2.AdminRequest(
                    update_weights=pb.control_pb2.UpdateWeightsCommand(
                        weights={"layer0.w": "ipc://h0"}, finalize=True
                    )
                )
            ).message
            == "weights_finalized"
        )
        assert (
            client.admin(
                pb.control_pb2.AdminRequest(
                    reset_prefix_cache=pb.control_pb2.ResetPrefixCacheCommand()
                )
            ).message
            == "prefix_cache_reset"
        )
        assert (
            client.admin(
                pb.control_pb2.AdminRequest(
                    truncate_kv=pb.control_pb2.TruncateKvCommand(
                        entries=[
                            pb.control_pb2.TruncateKvEntry(
                                prefix_tokens=[1, 2, 3, 4], num_tokens_to_keep=2
                            )
                        ]
                    )
                )
            ).message
            == "kv_truncated"
        )
        assert backend.prefix_cache_resets == 1
        assert backend.truncated_kv_entries == [([1, 2, 3, 4], 2)]

        # 14-16. BlobService: UploadBlob (multi-chunk) -> FetchBlob (full & range) -> ReleaseBlobs
        blob_payload = bytes(range(256))[:100]  # 100 bytes -> 7 chunks at chunk_size=16
        up_resp = client.upload_blob(blob_payload, session_id=7, chunk_size=16)
        bid = up_resp.blob.blob_id
        assert up_resp.blob.size == 100
        assert up_resp.blob.digest == hashlib.sha256(blob_payload).digest()

        fetched_full, full_dig = client.fetch_blob(bid, session_id=7)
        assert fetched_full == blob_payload
        assert full_dig == up_resp.blob.digest

        fetched_slice, _ = client.fetch_blob(bid, session_id=7, offset=20, length=35)
        assert fetched_slice == blob_payload[20:55]

        # Wrong session cannot read another session's blob
        with pytest.raises(ControlRpcError):
            client.fetch_blob(bid, session_id=999)

        rel_b = client.release_blobs(session_id=7, blob_ids=[bid])
        assert rel_b.released_count == 1
        with pytest.raises(ControlRpcError):
            client.fetch_blob(bid, session_id=7)

        # Strict zero-pickle counters verified on both sides
        cstats = client.get_wire_stats()
        sstats = server.get_wire_stats()
        assert cstats["pickle_fallbacks"] == 0
        assert sstats["pickle_fallbacks"] == 0
        assert cstats["control_frames_sent"] >= 20
        assert cstats["control_frames_recv"] >= 20
    finally:
        client.send_shutdown()
        server.stop(timeout=2.0)


def test_materialize_embedding_bias_and_session_notices_and_streaming_append_merge() -> None:
    # 1. Sparse logit_bias -> dense embedding_bias materialization roundtrip
    bias_tensor = materialize_embedding_bias([(1, 1.5), (3, -2.25)], vocab_size=5)
    assert bias_tensor.shape == (5,)
    assert bias_tensor.reshape(-1).tolist() == pytest.approx([0.0, 1.5, 0.0, -2.25, 0.0])

    # 2. SessionNotice barrier (DRAINING rejects new submits; ENGINE_DEAD rejects new submits)
    #    and streaming append-only OutputTensor token_range coalescing under backlog merge
    limits = default_session_limits()
    limits.merge_unconsumed_frames = 1
    server, [client] = _make_session_pair(mode="strict", limits=limits)

    client._req_wire.send_proto(
        ChannelTag.CLIENT_MESSAGE,
        0,
        pb.session_pb2.ClientMessage(
            open=pb.session_pb2.SessionOpen(
                version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
                frontend_label="fe-notice",
            )
        ),
    )
    server.recv_client_message(timeout=1.0)
    client.recv_server_message(timeout=1.0)

    client.submit_batch(
        [
            _MockGenerationRequest(
                id=10, prompt_token_ids=[1, 2], sampling_params=_MockSamplingParams()
            )
        ]
    )
    server.recv_client_message(timeout=1.0)
    client.recv_server_message(timeout=1.0)  # submit_ack

    # Frame 1 emitted immediately (unconsumed_frames becomes 1 == merge_unconsumed_frames)
    seg0 = _make_f32_tensor((1, 2), [0.1, 0.2])
    server.publish_step_responses(
        [
            ZmqStepResponse(
                client_id=10,
                request_id=10,
                result=ZmqStepResult(
                    output_token_ids=[[5]],
                    streaming_tensor_ranges=[
                        (pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS, "", (0, 1), seg0)
                    ],
                ),
            )
        ],
        iter_num=1,
    )
    # Next two steps carry adjacent ranges (1, 2) and (2, 3) and merge in pending_rows
    server.publish_step_responses(
        [
            ZmqStepResponse(
                client_id=10,
                request_id=10,
                result=ZmqStepResult(
                    output_token_ids=[[6]],
                    streaming_tensor_ranges=[
                        (pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS, "", (1, 2), None)
                    ],
                ),
            )
        ],
        iter_num=2,
    )
    server.publish_step_responses(
        [
            ZmqStepResponse(
                client_id=10,
                request_id=10,
                result=ZmqStepResult(
                    output_token_ids=[[7]],
                    streaming_tensor_ranges=[
                        (pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS, "", (2, 3), None)
                    ],
                ),
            )
        ],
        iter_num=3,
    )

    # Sending barrier SessionNotice(DRAINING) must flush merged frame before sending notice
    server.send_notice(pb.session_pb2.SESSION_NOTICE_KIND_DRAINING, message="graceful drain")
    k1, r1 = client.recv_server_message(timeout=1.0, auto_progress=False)
    k2, r2 = client.recv_server_message(timeout=1.0, auto_progress=False)
    k3, notice = client.recv_server_message(timeout=1.0, auto_progress=False)
    assert k1 == "frame" and r1[0].result.output_token_ids == [[5]]
    assert k2 == "frame" and r2[0].result.output_token_ids == [[6, 7]]
    # Adjacent ranges (1,2) and (2,3) merged into (1,3)
    assert r2[0].result.streaming_tensor_ranges[0][2] == (1, 3)
    assert k3 == "notice" and notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING

    # New SubmitBatch while draining is rejected with ERROR_CODE_DRAINING
    client.submit_batch(
        [
            _MockGenerationRequest(
                id=11, prompt_token_ids=[1, 2], sampling_params=_MockSamplingParams()
            )
        ]
    )
    _, _, (ack_drain, accepted_drain) = server.recv_client_message(timeout=1.0)
    assert accepted_drain == []
    assert ack_drain.rejected[0].error.code == pb.common_pb2.ERROR_CODE_DRAINING

    # Strict zero-pickle invariant
    assert server.get_wire_stats()["pickle_fallbacks"] == 0
    assert client.get_wire_stats()["pickle_fallbacks"] == 0


def test_selfreview_zmq_security_and_correctness_regressions(monkeypatch) -> None:
    """Regressions for K2, K7, K12, K13, K16, K21, K26, K32."""
    import hashlib
    import hmac
    import pickle
    import sys

    if "zmq" not in sys.modules:
        fake_zmq = types.ModuleType("zmq")
        fake_zmq.Again = type("Again", (Exception,), {})
        fake_zmq.ZMQError = type("ZMQError", (Exception,), {})
        fake_zmq.POLLIN = 1
        fake_zmq.PUSH = 1
        fake_zmq.PULL = 2
        fake_zmq.PAIR = 3
        fake_zmq.ROUTER = 4
        fake_zmq.DEALER = 5
        fake_zmq.SNDMORE = 2
        fake_zmq.NOBLOCK = 1
        fake_zmq.RCVTIMEO = 27
        fake_zmq.SNDTIMEO = 28
        fake_zmq.LINGER = 17
        fake_zmq.Context = object
        monkeypatch.setitem(sys.modules, "zmq", fake_zmq)
        fake_zmq_asyncio = types.ModuleType("zmq.asyncio")
        fake_zmq_asyncio.Context = object
        monkeypatch.setitem(sys.modules, "zmq.asyncio", fake_zmq_asyncio)

    if "tensorrt_llm._utils" not in sys.modules:
        from contextlib import nullcontext

        fake_utils = types.ModuleType("tensorrt_llm._utils")
        fake_utils.nvtx_mark = lambda *_a, **_kw: None
        fake_utils.nvtx_range_debug = lambda *_a, **_kw: nullcontext()
        monkeypatch.setitem(sys.modules, "tensorrt_llm._utils", fake_utils)

    if "tensorrt_llm.llmapi.utils" not in sys.modules:
        if "tensorrt_llm.llmapi" not in sys.modules:
            monkeypatch.setitem(
                sys.modules, "tensorrt_llm.llmapi", types.ModuleType("tensorrt_llm.llmapi")
            )
        fake_llmapi_utils = types.ModuleType("tensorrt_llm.llmapi.utils")
        fake_llmapi_utils.ManagedThread = object
        fake_llmapi_utils.enable_llm_debug = lambda: False
        fake_llmapi_utils.logger_debug = lambda *_a, **_kw: None
        fake_llmapi_utils.print_colored = lambda *_a, **_kw: None
        monkeypatch.setitem(sys.modules, "tensorrt_llm.llmapi.utils", fake_llmapi_utils)

    if "tensorrt_llm.executor.result" not in sys.modules:
        fake_res_mod = types.ModuleType("tensorrt_llm.executor.result")

        @dataclasses.dataclass
        class _FakeErrorResponse:
            client_id: int
            error_msg: str
            request_id: int

        @dataclasses.dataclass
        class _FakeLogProbsResult:
            prompt: Any = None
            generation: Any = None

        class _FakeResponseWrapper:
            def __init__(self, response: Any, **kwargs: Any) -> None:
                self._response = response
                self.kwargs = kwargs

            def __getattr__(self, name: str) -> Any:
                return getattr(self._response, name)

        fake_res_mod.ErrorResponse = _FakeErrorResponse
        fake_res_mod.LogProbsResult = _FakeLogProbsResult
        fake_res_mod.ResponseWrapper = _FakeResponseWrapper
        monkeypatch.setitem(sys.modules, "tensorrt_llm.executor.result", fake_res_mod)

    if "tensorrt_llm.executor.request" not in sys.modules:
        fake_req_mod = types.ModuleType("tensorrt_llm.executor.request")

        @dataclasses.dataclass
        class _FakeStartProfileRequest:
            output_dir: str = ""
            start_step: int = 0
            num_steps: int = 0
            activities: list[str] | None = None
            ack_addr: str = ""

        @dataclasses.dataclass
        class _FakeStopProfileRequest:
            ack_addr: str = ""

        _FakeStartProfileRequest.__name__ = "StartProfileRequest"
        _FakeStopProfileRequest.__name__ = "StopProfileRequest"
        fake_req_mod.GenerationRequest = type("GenerationRequest", (), {})
        fake_req_mod.CancellingRequest = type("CancellingRequest", (), {})
        fake_req_mod.StartProfileRequest = _FakeStartProfileRequest
        fake_req_mod.StopProfileRequest = _FakeStopProfileRequest
        monkeypatch.setitem(sys.modules, "tensorrt_llm.executor.request", fake_req_mod)

    if "tensorrt_llm.executor.base_worker" not in sys.modules:
        fake_bw_mod = types.ModuleType("tensorrt_llm.executor.base_worker")
        fake_bw_mod._maybe_wrap_response = lambda _worker, r, *_a, **_kw: r
        monkeypatch.setitem(sys.modules, "tensorrt_llm.executor.base_worker", fake_bw_mod)

    if "tensorrt_llm.executor.utils" not in sys.modules:
        fake_ex_utils = types.ModuleType("tensorrt_llm.executor.utils")
        fake_ex_utils.frontend_lane_index = (
            lambda cid, n: min(max(0, int(cid) >> FRONTEND_ID_SHIFT), n - 1) if n > 0 else 0
        )
        monkeypatch.setitem(sys.modules, "tensorrt_llm.executor.utils", fake_ex_utils)

    from tensorrt_llm.executor.ipc import ZeroMqQueue
    from tensorrt_llm.executor.serve_engine_zmq.bridge import (
        proxy_decode_raw_frame,
        proxy_send_request,
        worker_decode_raw_frame,
        worker_publish_responses,
    )
    from tensorrt_llm.executor.serve_engine_zmq.session_zmq import _merge_frame_rows

    # K13 & K32: ZeroMqQueue._parse_data verifies HMAC BEFORE returning raw 0x53 frame,
    # ignores 0x53 when serve_engine_wire_enabled=False, and blocks pickle when strict=True.
    def _make_dummy_q(*, enabled: bool, strict: bool, hmac_key: bytes | None) -> Any:
        q = ZeroMqQueue.__new__(ZeroMqQueue)
        q.socket = None
        q.context = None
        q.use_hmac_encryption = hmac_key is not None
        q.hmac_key = hmac_key
        q._serve_engine_wire_enabled = enabled
        q._serve_engine_wire_strict = strict
        return q

    key = b"k" * 32
    payload = bytes([FRAME_MAGIC, int(ChannelTag.CLIENT_MESSAGE)]) + b"\x00" * 16
    good_sig = hmac.new(key, payload, hashlib.sha256).digest()
    forged_sig = b"\x00" * 32

    # Non-opt-in queue with HMAC MUST reject forged 0x53 frame
    q_plain = _make_dummy_q(enabled=False, strict=False, hmac_key=key)
    with pytest.raises(RuntimeError, match="HMAC"):
        q_plain._parse_data(payload + forged_sig)

    # Opt-in queue with HMAC MUST reject forged 0x53 frame and accept valid 0x53 frame
    q_opt = _make_dummy_q(enabled=True, strict=True, hmac_key=key)
    with pytest.raises(RuntimeError, match="HMAC"):
        q_opt._parse_data(payload + forged_sig)
    assert q_opt._parse_data(payload + good_sig) == ("__serve_engine_raw__", payload + good_sig)

    # K32: strict queue MUST reject pickled payload BEFORE pickle.loads!
    pickled_body = pickle.dumps({"evil": True})
    pickled_sig = hmac.new(key, pickled_body, hashlib.sha256).digest()
    with pytest.raises(StrictProtoWireError):
        q_opt._parse_data(pickled_body + pickled_sig)

    # K12 & K26: LocalBlobStore removes session_id=0 wildcard, randomizes blob_id, rejects negative bounds
    lbs = LocalBlobStore()
    loc_a = lbs.put_blob(b"alpha-data", session_id=10)
    loc_b = lbs.put_blob(b"beta-data", session_id=20)
    assert loc_a.blob_id != 1 or loc_b.blob_id != 2
    with pytest.raises(PermissionError):
        lbs.get_blob(loc_a.blob_id, session_id=0)
    with pytest.raises(PermissionError):
        lbs.get_blob(loc_a.blob_id, session_id=20)
    with pytest.raises(ValueError):
        lbs.get_blob(loc_a.blob_id, session_id=10, offset=-1)
    with pytest.raises(ValueError):
        lbs.get_blob(loc_a.blob_id, session_id=10, length=-1)
    assert lbs.release(session_id=0, blob_ids=[loc_a.blob_id]) == 0
    assert lbs.get_blob(loc_a.blob_id, session_id=10)[0] == b"alpha-data"

    # K16: _merge_frame_rows preserves beam prefix when both rows have replace_from
    r_prev = wc.FrameRow(
        handle=1,
        seq=0,
        tokens=[10, 11, 12],
        replace_from=1,
        lp_sampled=[-0.1, -0.2, -0.3],
    )
    r_next = wc.FrameRow(
        handle=1,
        seq=0,
        tokens=[20, 21],
        replace_from=3,
        lp_sampled=[-0.4, -0.5],
    )
    merged = _merge_frame_rows([r_prev], [r_next])
    assert len(merged) == 1
    assert merged[0].replace_from == 1
    assert merged[0].tokens == [10, 11, 20, 21]
    assert merged[0].lp_sampled == pytest.approx([-0.1, -0.2, -0.4, -0.5])

    # K16: When prev has NO_REPLACE_FROM and next has replace_from, do not corrupt offset/drop replace_from
    r_delta = wc.FrameRow(handle=2, seq=0, tokens=[5], replace_from=wc.NO_REPLACE_FROM)
    r_rep = wc.FrameRow(handle=2, seq=0, tokens=[6, 7], replace_from=2)
    merged2 = _merge_frame_rows([r_delta], [r_rep])
    assert len(merged2) == 2
    assert merged2[1].replace_from == 2

    # K2: Non-beam n > 1 responses stay separate in proxy_decode_raw_frame and is_final only on request_done
    n2_frame = encode_step_responses(
        [
            ZmqStepResponse(
                client_id=50,
                request_id=50,
                result=ZmqStepResult(
                    sequence_index=0,
                    output_token_ids=[[100]],
                    is_final=True,
                    is_request_done=False,
                    finish_reasons=[ZmqFinishReason.END_ID],
                    row_flags=wc.ROW_FLAG_SEQ_FINAL,
                ),
            ),
            ZmqStepResponse(
                client_id=50,
                request_id=50,
                result=ZmqStepResult(
                    sequence_index=1,
                    output_token_ids=[[200]],
                    is_final=False,
                    is_request_done=False,
                    finish_reasons=[ZmqFinishReason.NOT_FINISHED],
                    row_flags=0,
                ),
            ),
        ],
        frame_seq=1,
    )
    raw_n2 = pack_raw_frame(
        ChannelTag.SERVER_MESSAGE, 0, n2_frame.SerializeToString(), hmac_key=key
    )
    non_beam_results = {
        50: types.SimpleNamespace(sampling_params=_MockSamplingParams(use_beam_search=False))
    }
    decoded_n2 = proxy_decode_raw_frame(raw_n2, hmac_key=key, results_map=non_beam_results)
    assert len(decoded_n2) == 2
    assert [r.result.sequence_index for r in decoded_n2] == [0, 1]
    assert decoded_n2[0].result.is_final is False
    assert decoded_n2[1].result.is_final is False

    # K7: StartProfileRequest / StopProfileRequest round-trip in strict mode
    monkeypatch.setenv("TLLM_SERVE_ENGINE_ZMQ", "strict")

    class _CapQueue:
        def __init__(self) -> None:
            self.hmac_key = key
            self.sent: list[bytes] = []

        def setup_lazily(self) -> None:
            pass

        def _send_data(self, raw: bytes) -> None:
            self.sent.append(raw)

    from tensorrt_llm.executor.request import StartProfileRequest, StopProfileRequest

    start_req = StartProfileRequest(
        output_dir="/tmp/prof",
        start_step=1,
        num_steps=3,
        activities=["cpu"],
        ack_addr=("inproc://ack-start", b"\xab" * 16),
    )
    stop_req = StopProfileRequest(ack_addr=("inproc://ack-stop", None))

    cap_q = _CapQueue()
    assert proxy_send_request(cap_q, start_req) is True
    assert proxy_send_request(cap_q, stop_req) is True
    assert len(cap_q.sent) == 2
    dec_start = worker_decode_raw_frame(cap_q.sent[0], hmac_key=key)
    dec_stop = worker_decode_raw_frame(cap_q.sent[1], hmac_key=key)
    assert len(dec_start) == 1 and type(dec_start[0]).__name__ == "StartProfileRequest"
    assert dec_start[0].ack_addr == ("inproc://ack-start", b"\xab" * 16)
    assert len(dec_stop) == 1 and type(dec_stop[0]).__name__ == "StopProfileRequest"
    assert dec_stop[0].ack_addr == ("inproc://ack-stop", None)

    # K21: Multi-frontend worker_publish_responses clamps out-of-range frontend_id without IndexError
    lane0 = _CapQueue()
    lane1 = _CapQueue()
    fake_worker = types.SimpleNamespace(
        result_queue=None,
        frontend_result_queues=[lane0, lane1],
        _has_background_error=lambda: False,
        _pop_result=lambda _cid: None,
    )
    out_of_range_cid = (99 << FRONTEND_ID_SHIFT) | 7
    published = worker_publish_responses(
        fake_worker,
        [
            ZmqStepResponse(
                client_id=out_of_range_cid,
                request_id=7,
                result=ZmqStepResult(output_token_ids=[[42]], is_final=True, is_request_done=True),
            )
        ],
    )
    assert published is True
    assert len(lane0.sent) + len(lane1.sent) == 1


def test_encode_step_responses_deserializes_lazy_llm_result() -> None:
    """Regression for Z5: LlmResult._result bytes must be deserialized before reading finish_reasons."""

    class _InnerResult:
        def __init__(self) -> None:
            self.output_token_ids = [[42, 43]]
            self.finish_reasons = [ZmqFinishReason.END_ID]
            self.sequence_index = 0
            self.decoding_iter = 2
            self.avg_decoded_tokens_per_iter = 1.0
            self.context_phase_params = None
            self.request_perf_metrics = None

    class _LazyLlmResult:
        def __init__(self) -> None:
            self._result: Any = b"serialized-cpp-result"
            self.is_final = True
            self.cached_tokens = 0
            self.cum_log_probs = None
            self.log_probs = None
            self.per_pos_drafted = None
            self.per_pos_accepted = None
            self.spec_dec_totals = None
            self.ctx_usage = None
            self.remote_tail_start = None
            self.time_breakdown_metrics = None
            self.context_logits = None
            self.generation_logits = None
            self.encoder_output = None
            self.additional_context_outputs = None
            self.additional_generation_outputs = None

        def deserialize(self) -> None:
            self._result = _InnerResult()

        def __getattr__(self, item: str) -> Any:
            return getattr(self._result, item)

    @dataclasses.dataclass
    class _LazyRsp:
        client_id: int = 901
        request_id: int = 901
        error_msg: Optional[str] = None
        result: Any = dataclasses.field(default_factory=_LazyLlmResult)

        def has_error(self) -> bool:
            return self.error_msg is not None

    smsg = encode_step_responses([_LazyRsp()], frame_seq=1, iter_first=1, iter_last=1)
    decoded = decode_step_frame(smsg)
    assert len(decoded) == 1
    assert decoded[0].result is not None
    assert decoded[0].result.is_final is True
    assert decoded[0].result.output_token_ids == [[42, 43]]
    assert int(decoded[0].result.finish_reasons[0]) == int(ZmqFinishReason.END_ID)


# ============================================================================
# 5. Real pyzmq PAIR + ROUTER/DEALER end-to-end tests (skipped only if pyzmq absent)
# ============================================================================


@pytest.mark.skipif(not HAS_PYZMQ, reason="pyzmq not installed in this Python environment")
def test_real_pyzmq_pair_and_router_dealer_strict() -> None:
    ctx = _pyzmq.Context()
    key = os.urandom(32)
    s_req = ctx.socket(_pyzmq.PAIR)
    c_req = ctx.socket(_pyzmq.PAIR)
    s_res = ctx.socket(_pyzmq.PAIR)
    c_res = ctx.socket(_pyzmq.PAIR)
    r_ctrl = ctx.socket(_pyzmq.ROUTER)
    d_ctrl = ctx.socket(_pyzmq.DEALER)
    try:
        s_req.bind("tcp://127.0.0.1:*")
        req_ep = s_req.getsockopt(_pyzmq.LAST_ENDPOINT).decode()
        c_req.connect(req_ep)

        s_res.bind("tcp://127.0.0.1:*")
        res_ep = s_res.getsockopt(_pyzmq.LAST_ENDPOINT).decode()
        c_res.connect(res_ep)

        r_ctrl.bind("tcp://127.0.0.1:*")
        ctrl_ep = r_ctrl.getsockopt(_pyzmq.LAST_ENDPOINT).decode()
        d_ctrl.connect(ctrl_ep)

        # Session over real pyzmq PAIR
        srv = ZmqSessionServer(s_req, s_res, key, mode="strict")
        cli = ZmqSessionClient(c_req, c_res, key, mode="strict")
        cli._req_wire.send_proto(
            ChannelTag.CLIENT_MESSAGE,
            0,
            pb.session_pb2.ClientMessage(
                open=pb.session_pb2.SessionOpen(
                    version=pb.common_pb2.ProtocolVersion(major=1, minor=1),
                    frontend_label="pyzmq-fe",
                )
            ),
        )
        assert srv.recv_client_message(timeout=2.0)[0] == "open"
        assert cli.recv_server_message(timeout=2.0)[0] == "accepted"

        cli.submit_batch(
            [
                _MockGenerationRequest(
                    id=1, prompt_token_ids=[1, 2, 3], sampling_params=_MockSamplingParams()
                )
            ]
        )
        k, _, (ack, reqs) = srv.recv_client_message(timeout=2.0)
        assert k == "submit_batch" and reqs[0].prompt_tokens == [1, 2, 3]
        assert cli.recv_server_message(timeout=2.0)[0] == "submit_ack"

        srv.publish_step_responses(
            [
                ZmqStepResponse(
                    client_id=1,
                    request_id=1,
                    result=ZmqStepResult(
                        output_token_ids=[[42]],
                        finish_reasons=[ZmqFinishReason.END_ID],
                        is_final=True,
                    ),
                )
            ],
            iter_num=1,
        )
        fk, rsps = cli.recv_server_message(timeout=2.0, auto_progress=False)
        assert fk == "frame" and rsps[0].result.output_token_ids == [[42]]
        assert srv.get_wire_stats()["pickle_fallbacks"] == 0
        assert cli.get_wire_stats()["pickle_fallbacks"] == 0

        # Control RPC over real pyzmq ROUTER/DEALER
        ctrl_srv = ZmqControlServer(r_ctrl, key, mode="strict")
        ctrl_cli = ZmqControlClient(d_ctrl, key, mode="strict")
        ctrl_srv.start_background(poll_timeout_s=0.01)
        try:
            info = ctrl_cli.get_info(timeout=2.0)
            assert info.server.version.major == 1
            assert ctrl_cli.get_wire_stats()["pickle_fallbacks"] == 0
        finally:
            ctrl_cli.send_shutdown()
            ctrl_srv.stop(timeout=2.0)
    finally:
        for s in (s_req, c_req, s_res, c_res, r_ctrl, d_ctrl):
            s.setsockopt(_pyzmq.LINGER, 0)
            s.close()
        ctx.term()
