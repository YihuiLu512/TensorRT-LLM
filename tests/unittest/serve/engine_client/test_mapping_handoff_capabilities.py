# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for CapabilityCache, Handoff (DA-1/DA-2 18 fields), and RequestMapper (19 fields)."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import struct
import tempfile
from pathlib import Path
from typing import Any

import pytest
from conftest import MockTokenizer, make_full_capabilities

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec
from tensorrt_llm.serve.engine_client.blobs import TensorData, encode_tensor_raw
from tensorrt_llm.serve.engine_client.capabilities import (
    CapabilityCache,
    check_param_domain,
    compute_local_tokenizer_fingerprint,
)
from tensorrt_llm.serve.engine_client.errors import EngineStartupError
from tensorrt_llm.serve.engine_client.handoff import (
    ClientDisaggregatedParams,
    ClientScheduleStyle,
    disaggregated_params_to_proto,
    signed_handoff_to_disaggregated_params,
    signed_handoff_to_http_dict,
)
from tensorrt_llm.serve.engine_client.request_mapper import RequestMapper


@dataclasses.dataclass
class FakeGuided:
    json: Any = None
    json_object: bool = False
    regex: str | None = None
    grammar: str | None = None
    structural_tag: str | None = None
    choice: list[str] | None = None


@dataclasses.dataclass
class FakeSamplingParams:
    end_id: int | None = None
    pad_id: int | None = None
    max_tokens: int | None = 32
    min_tokens: int | None = None
    bad: Any = None
    bad_token_ids: list[int] | None = None
    stop: Any = None
    stop_token_ids: list[int] | None = None
    include_stop_str_in_output: bool = False
    embedding_bias: Any = None
    logits_processor: Any = None
    n: int = 1
    best_of: int | None = None
    use_beam_search: bool = False
    beam_width_array: list[int] | None = None
    logprobs_mode: str = "raw"
    top_k: int | None = None
    top_p: float | None = None
    top_p_min: float | None = None
    top_p_reset_ids: int | None = None
    top_p_decay: float | None = None
    seed: int | None = None
    temperature: float | None = None
    beam_search_diversity_rate: float | None = None
    repetition_penalty: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    prompt_ignore_length: int | None = None
    length_penalty: float | None = None
    early_stopping: int | None = None
    no_repeat_ngram_size: int | None = None
    min_p: float | None = None
    logprobs: int | None = None
    prompt_logprobs: int | None = None
    logprobs_simple_format: bool = False
    prompt_logprobs_simple_format: bool = False
    return_context_logits: bool = False
    return_generation_logits: bool = False
    return_encoder_output: bool = False
    return_perf_metrics: bool = False
    return_routed_experts: bool = False
    additional_model_outputs: list[str] | None = None
    guided_decoding: Any = None
    thinking_token_budget: int | None = None
    _thinking_start_token_ids: list[int] | None = None
    _thinking_end_token_ids: list[int] | None = None
    ignore_eos: bool = False
    detokenize: bool = True
    add_special_tokens: bool = True
    truncate_prompt_tokens: int | None = None
    skip_special_tokens: bool = True
    spaces_between_special_tokens: bool = True


# ============================================================================
# CapabilityCache & ParamDomain & TokenizerFingerprint tests
# ============================================================================


def test_param_domain_kinds():
    # UNSUPPORTED
    with pytest.raises(ValueError, match="not supported"):
        check_param_domain(
            "sampling.min_p",
            0.1,
            pb.capabilities_pb2.FloatParamDomain(
                kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED
            ),
            is_float=True,
        )

    # RANGE with exclusive min
    dom = pb.capabilities_pb2.FloatParamDomain(
        kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE,
        min_value=0.0,
        max_value=1.0,
        min_exclusive=True,
    )
    check_param_domain("sampling.top_p", 0.5, dom, is_float=True)
    check_param_domain("sampling.top_p", 1.0, dom, is_float=True)
    with pytest.raises(ValueError, match="outside engine domain"):
        check_param_domain("sampling.top_p", 0.0, dom, is_float=True)
    with pytest.raises(ValueError, match="outside engine domain"):
        check_param_domain("sampling.top_p", 1.1, dom, is_float=True)

    # VALUES
    vdom = pb.capabilities_pb2.Uint32ParamDomain(
        kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_VALUES, values=[1, 4]
    )
    check_param_domain("sampling.beam_width", 4, vdom)
    with pytest.raises(ValueError, match="not accepted"):
        check_param_domain("sampling.beam_width", 2, vdom)

    # NO_EFFECT_ONLY
    ndom = pb.capabilities_pb2.FloatParamDomain(
        kind=pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY, default_value=1.0
    )
    check_param_domain("sampling.repetition_penalty", 1.0, ndom, is_float=True)
    with pytest.raises(ValueError, match="no-effect"):
        check_param_domain("sampling.repetition_penalty", 1.2, ndom, is_float=True)


def test_tokenizer_fingerprint_match_and_mismatch():
    tok = MockTokenizer()
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        (p / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
        (p / "generation_config.json").write_text('{"eos_token_id": [2, 15]}', encoding="utf-8")
        fp = compute_local_tokenizer_fingerprint(tok, p)
        assert fp.vocab_size == len(tok)
        assert fp.eos_token_ids == (2, 15)
        assert fp.bos_token_id == 1
        assert len(fp.files_sha256) == 32

        caps = make_full_capabilities(
            vocab_size=fp.vocab_size,
            eos_token_ids=list(fp.eos_token_ids),
            bos_token_id=fp.bos_token_id,
            files_sha256=fp.files_sha256,
        )
        cache = CapabilityCache(caps)
        assert cache.check_tokenizer_fingerprint(tok, p, strict=True) == []

        # Tamper file -> strict mismatch raises EngineStartupError
        (p / "tokenizer.json").write_text('{"version": "2.0"}', encoding="utf-8")
        with pytest.raises(EngineStartupError, match="files_sha256"):
            cache.check_tokenizer_fingerprint(tok, p, strict=True)


def test_lora_incremental_cache_sync_and_conflict():
    caps = make_full_capabilities()
    cache = CapabilityCache(caps)
    a1 = pb.common_pb2.LoraAdapterInfo(
        adapter_id=7, name="sql", path="/loras/sql", format=pb.common_pb2.LORA_FORMAT_HF
    )
    cache.sync_loras([a1])
    assert 7 in cache.loaded_loras

    # LoraSetChanged add & remove
    a2 = pb.common_pb2.LoraAdapterInfo(
        adapter_id=8, name="code", path="/loras/code", format=pb.common_pb2.LORA_FORMAT_HF
    )
    cache.apply_lora_set_changed(pb.common_pb2.LoraSetChanged(added=[a2], removed=[7]))
    assert 7 not in cache.loaded_loras
    assert 8 in cache.loaded_loras

    # Conflict check on same adapter_id with different path
    req = pb.request_pb2.Request(
        handle=1,
        prompt_tokens=[10],
        stop=pb.request_pb2.StopParams(end_id=2),
        lora=pb.request_pb2.LoraRef(adapter_id=8, name="code", path="/loras/other"),
    )
    with pytest.raises(ValueError, match="LoRA conflict"):
        cache.validate_request(req)


# ============================================================================
# Handoff bidirectional round-trip tests (DA-1 / DA-2 native 18 fields)
# ============================================================================


def test_handoff_roundtrip_context_first_all_fields():
    raw_logits = struct.pack("<4f", 0.1, -0.2, 0.3, 1.5)
    raw_mrope_ids = struct.pack("<6q", 0, 1, 2, 0, 1, 2)
    raw_mrope_deltas = struct.pack("<2q", 3, -1)

    orig_kv = pb.disagg_pb2.KvHandoff(
        disagg_request_id=(1 << 41) + 99,
        ctx_instance_id="ctx-0",
        ctx_engine_request_id=4242,
        ctx_dp_rank=0,  # explicit 0 must survive (distinct from None)
        ctx_endpoint="10.20.30.40:8888",
        transfer_backend="nixl",
        opaque_state=b"\x01\x02\x03opaque-state",
        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        first_gen_tokens=[10, 12],
        first_gen_logprobs=[
            pb.disagg_pb2.FirstTokenLogprob(
                token_id=10,
                logprob=-0.25,
                rank=1,
                topk=[
                    pb.disagg_pb2.TopLogprob(token_id=10, logprob=-0.25),
                    pb.disagg_pb2.TopLogprob(token_id=11, logprob=-1.5),
                ],
            ),
            pb.disagg_pb2.FirstTokenLogprob(token_id=12, logprob=-0.5, rank=2),
        ],
        first_gen_logits=[
            pb.common_pb2.InlineTensor(dtype=pb.common_pb2.DTYPE_F32, shape=[1, 4], data=raw_logits)
        ],
        draft_tokens=[11, 13],
        remote_tail_start=5,
        multimodal=pb.disagg_pb2.MultimodalHandoff(
            positions=[1, 4],
            lengths=[2, 3],
            mrope_position_ids=pb.common_pb2.InlineTensor(
                dtype=pb.common_pb2.DTYPE_I64, shape=[2, 3], data=raw_mrope_ids
            ),
            mrope_position_deltas=pb.common_pb2.InlineTensor(
                dtype=pb.common_pb2.DTYPE_I64, shape=[1, 2], data=raw_mrope_deltas
            ),
        ),
        engine_state=b"custom-engine-blob",
        expanded_prompt_tokens=pb.common_pb2.TokenSeq(tokens=[1, 10, 11, 12, 13]),
    )
    # Unsigned envelope (DA-2)
    signed = wire_codec.sign_handoff(orig_kv, key=None, key_id="")
    assert signed.mac == b""
    prefill_usage = pb.common_pb2.PrefillUsage(prompt_tokens=10, cached_tokens=4)

    # ctx direction: SignedHandoff -> native DisaggregatedParams
    native = signed_handoff_to_disaggregated_params(signed, prefill_usage=prefill_usage)
    assert native.request_type == "context_only"
    assert native.disagg_request_id == (1 << 41) + 99
    assert native.ctx_request_id == 4242
    assert native.ctx_dp_rank == 0
    assert native.ctx_info_endpoint == "10.20.30.40:8888"
    assert native.opaque_state == b"\x01\x02\x03opaque-state"
    assert native.first_gen_tokens == [10, 12]
    assert native.draft_tokens == [11, 13]
    assert native.remote_tail_start == 5
    assert native.multimodal_positions == [1, 4]
    assert native.multimodal_lengths == [2, 3]
    assert native.ctx_usage["prompt_tokens"] == 10
    assert native.ctx_usage["prompt_tokens_details"]["cached_tokens"] == 4
    assert len(native.first_gen_log_probs) == 2
    assert 10 in native.first_gen_log_probs[0]
    assert native.first_gen_log_probs[0][10].logprob == pytest.approx(-0.25)
    assert native.first_gen_log_probs[0][10].rank == 1
    assert len(native.first_gen_logits) == 1
    assert encode_tensor_raw(native.mrope_position_ids) == (
        pb.common_pb2.DTYPE_I64,
        [2, 3],
        raw_mrope_ids,
    )
    assert encode_tensor_raw(native.mrope_position_deltas) == (
        pb.common_pb2.DTYPE_I64,
        [1, 2],
        raw_mrope_deltas,
    )
    assert native.expanded_prompt_tokens == [1, 10, 11, 12, 13]
    assert native.engine_state == b"custom-engine-blob"

    # Also verify native 18-field HTTP dict conversion (no signed_handoff_b64)
    http_dict = signed_handoff_to_http_dict(signed, prefill_usage=prefill_usage)
    assert "signed_handoff_b64" not in http_dict
    assert http_dict["ctx_dp_rank"] == 0
    assert http_dict["encoded_opaque_state"] == base64.b64encode(
        b"\x01\x02\x03opaque-state"
    ).decode("ascii")
    assert http_dict["remote_tail_start"] == 5

    # gen direction: switch to generation_only -> Request.phase + DisaggParams(unsigned SignedHandoff)
    gen_params = ClientDisaggregatedParams(
        request_type="generation_only",
        first_gen_tokens=native.first_gen_tokens,
        first_gen_log_probs=native.first_gen_log_probs,
        first_gen_logits=native.first_gen_logits,
        ctx_request_id=native.ctx_request_id,
        opaque_state=native.opaque_state,
        draft_tokens=native.draft_tokens,
        disagg_request_id=native.disagg_request_id,
        ctx_dp_rank=native.ctx_dp_rank,
        ctx_info_endpoint=native.ctx_info_endpoint,
        schedule_style=native.schedule_style,
        ctx_usage=native.ctx_usage,
        remote_tail_start=native.remote_tail_start,
        multimodal_positions=native.multimodal_positions,
        multimodal_lengths=native.multimodal_lengths,
        mrope_position_ids=native.mrope_position_ids,
        mrope_position_deltas=native.mrope_position_deltas,
        expanded_prompt_tokens=native.expanded_prompt_tokens,
        engine_state=native.engine_state,
    )
    phase, dp = disaggregated_params_to_proto(
        gen_params, transfer_backend="nixl", ctx_instance_id="ctx-0"
    )
    assert phase == pb.common_pb2.PHASE_GENERATION_ONLY
    assert dp.request_id == (1 << 41) + 99
    assert dp.schedule_style == pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
    assert dp.handoff.mac == b""
    assert dp.prefill_usage.prompt_tokens == 10
    assert dp.prefill_usage.cached_tokens == 4

    rt_kv = pb.disagg_pb2.KvHandoff()
    rt_kv.ParseFromString(dp.handoff.handoff_bytes)
    assert rt_kv.disagg_request_id == orig_kv.disagg_request_id
    assert rt_kv.ctx_engine_request_id == orig_kv.ctx_engine_request_id
    assert rt_kv.HasField("ctx_dp_rank") and rt_kv.ctx_dp_rank == 0
    assert rt_kv.ctx_endpoint == orig_kv.ctx_endpoint
    assert rt_kv.opaque_state == orig_kv.opaque_state
    assert list(rt_kv.first_gen_tokens) == [10, 12]
    assert list(rt_kv.draft_tokens) == [11, 13]
    assert rt_kv.remote_tail_start == 5
    assert list(rt_kv.multimodal.positions) == [1, 4]
    assert list(rt_kv.multimodal.lengths) == [2, 3]
    assert rt_kv.multimodal.mrope_position_ids.data == raw_mrope_ids
    assert rt_kv.multimodal.mrope_position_deltas.data == raw_mrope_deltas
    assert rt_kv.first_gen_logits[0].data == raw_logits
    assert rt_kv.first_gen_logprobs[0].token_id == 10
    assert rt_kv.first_gen_logprobs[0].logprob == pytest.approx(-0.25)
    assert list(rt_kv.expanded_prompt_tokens.tokens) == [1, 10, 11, 12, 13]
    assert rt_kv.engine_state == b"custom-engine-blob"


def test_handoff_generation_first_and_signed_verify():
    # Generation-first context_only & generation_only
    ctx_params = ClientDisaggregatedParams(
        request_type="context_only",
        disagg_request_id=(1 << 42) + 7,
        schedule_style=ClientScheduleStyle.GENERATION_FIRST,
    )
    phase, dp = disaggregated_params_to_proto(ctx_params)
    assert phase == pb.common_pb2.PHASE_CONTEXT_ONLY
    assert dp.schedule_style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
    assert dp.request_id == (1 << 42) + 7

    gen_params = ClientDisaggregatedParams(
        request_type="generation_only",
        disagg_request_id=(1 << 42) + 7,
        ctx_info_endpoint="10.0.0.2:7777",
        schedule_style=ClientScheduleStyle.GENERATION_FIRST,
    )
    phase2, dp2 = disaggregated_params_to_proto(gen_params, transfer_backend="nixl")
    assert phase2 == pb.common_pb2.PHASE_GENERATION_ONLY
    assert dp2.schedule_style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
    kv2 = pb.disagg_pb2.KvHandoff()
    kv2.ParseFromString(dp2.handoff.handoff_bytes)
    assert kv2.schedule_style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
    assert not kv2.HasField("ctx_dp_rank")  # unset != 0 (broadcast)
    assert kv2.ctx_endpoint == "10.0.0.2:7777"

    # Also test signed handoff verification (custom engine compatibility)
    key = b"super-secret-32-bytes-test-key!!"
    signed = wire_codec.sign_handoff(kv2, key=key, key_id="k1")
    unpacked = signed_handoff_to_disaggregated_params(
        signed, verify_keys={"k1": key}, require_signature=True
    )
    assert unpacked.disagg_request_id == (1 << 42) + 7
    with pytest.raises(ValueError, match="HMAC"):
        signed_handoff_to_disaggregated_params(
            signed, verify_keys={"k1": b"wrong-key"}, require_signature=True
        )


# ============================================================================
# RequestMapper tests (all 19 top-level fields)
# ============================================================================


def test_request_mapper_all_19_fields_and_q12_ignore_eos():
    tok = MockTokenizer()
    caps = make_full_capabilities()
    cache = CapabilityCache(caps)
    mapper = RequestMapper(cache, tokenizer=tok, extra_eos_token_ids=[2])

    @dataclasses.dataclass
    class FakeLora:
        lora_int_id: int = 42
        lora_name: str = "adapter_a"
        lora_path: str = "/models/lora_a"
        lora_ckpt_source: str = "hf"

    @dataclasses.dataclass
    class FakeSched:
        attention_dp_rank: int = 1
        attention_dp_relax: bool = False
        agent_hierarchy: list[tuple[str, int]] = dataclasses.field(
            default_factory=lambda: [("root", 0), ("sub", 3)]
        )
        subagent_affinity_id: str = "parent-sess-9"

    @dataclasses.dataclass
    class FakeRetentionRange:
        token_start: int = 0
        token_end: int | None = 16
        priority: int = 80
        duration_ms: int | None = 5000

    @dataclasses.dataclass
    class FakeRetention:
        token_range_retention_configs: list[Any] = dataclasses.field(
            default_factory=lambda: [FakeRetentionRange()]
        )
        decode_retention_priority: int = 40
        decode_duration_ms: int = 10000
        transfer_mode: str = "dram"

    sp = FakeSamplingParams(
        max_tokens=64,
        min_tokens=2,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        top_p_decay=0.9,
        top_p_min=0.1,
        top_p_reset_ids=10,
        min_p=0.05,
        seed=123456,
        repetition_penalty=1.1,
        presence_penalty=0.2,
        frequency_penalty=0.3,
        prompt_ignore_length=4,
        no_repeat_ngram_size=3,
        stop=["STOP"],
        stop_token_ids=[15],
        bad=["foo"],
        bad_token_ids=[17],
        logprobs=5,
        prompt_logprobs=3,
        logprobs_mode="processed",
        return_context_logits=True,
        return_generation_logits=True,
        return_encoder_output=True,
        return_routed_experts=True,
        additional_model_outputs=["ctx_hidden", "gen_hidden"],
        return_perf_metrics=True,
        guided_decoding=FakeGuided(json={"type": "object"}),
        thinking_token_budget=128,
        _thinking_start_token_ids=[18],
        _thinking_end_token_ids=[19],
        embedding_bias=[0.0, 0.0, 0.5, 0.0],
    )

    mapped = asyncio.run(
        mapper.map_request(
            handle=11,
            request_id="req-all-19",
            prompt_token_ids=[1, 10, 11, 12],
            encoder_input_tokens=[1, 16, 17],
            sampling_params=sp,
            streaming=True,
            queue_age_us=2500,
            lora_request=FakeLora(),
            cache_salt="salt-abc",
            kv_cache_retention_config=FakeRetention(),
            kv_hints={
                "protocol_version": "0.1",
                "message_id": "m-1",
                "actions": [
                    {
                        "action_id": "a-1",
                        "action_type": "pin",
                        "action_version": "1",
                        "payload": {"ttl": 10},
                        "extra_field": True,
                    }
                ],
                "top_extra": "kept",
            },
            conversation_params="conv-99",
            scheduling_params=FakeSched(),
            priority=0.8,
            trace_headers={
                "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
                "tracestate": "k=v",
            },
            logit_bias={"10": 1.5},
            logits_processor_names=["my_batch_proc"],
            multimodal_input={
                "mode": "media",
                "media": [
                    {"modality": "image", "url": "https://example.com/cat.png", "uuid": "img-u1"}
                ],
                "io_options": {"video": {"num_frames": 8}, "image": {"resize": True}},
                "processor_options": {"do_rescale": False},
            },
            return_expanded_prompt=True,
            return_time_breakdown=True,
            return_decoding_stats=True,
        )
    )
    r = mapped.request
    # Check 18 top-level fields (disagg tested below so AGGREGATED stays valid)
    assert r.handle == 11
    assert r.request_id == "req-all-19"
    assert list(r.prompt_tokens) == [1, 10, 11, 12]
    assert list(r.encoder_input_tokens) == [1, 16, 17]
    assert r.phase == pb.common_pb2.PHASE_AGGREGATED
    assert r.streaming is True
    assert r.queue_age_us == 2500
    assert r.mm.mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA
    assert len(r.mm.media) == 1 and r.mm.media[0].uuid == "img-u1"
    assert wire_codec.typed_extension_to_dict(r.mm.io_options) == {
        "image.resize": True,
        "video.num_frames": 8,
    }
    assert wire_codec.typed_extension_to_dict(r.mm.processor_options) == {"do_rescale": False}
    assert r.sampling.temperature == pytest.approx(0.7)
    assert r.sampling.top_k == 50
    assert r.sampling.min_p == pytest.approx(0.05)
    assert r.sampling.seed == 123456
    assert r.sampling.logprobs_mode == pb.request_pb2.LOGPROBS_MODE_PROCESSED
    lb_map = {e.token_id: e.bias for e in r.sampling.logit_bias}
    assert lb_map == {2: pytest.approx(0.5), 10: pytest.approx(1.5)}
    assert r.stop.end_id == 2
    assert r.stop.pad_id == 0
    assert r.stop.max_tokens == 64
    assert r.stop.min_tokens == 2
    # REQ-45 ordering: stop_token_ids first ([15]), then tokenized stop string ([14])
    assert [list(s.tokens) for s in r.stop.sequences] == [[15], [14]]
    assert [list(s.tokens) for s in r.stop.bad_sequences] == [[17], [16]]
    assert r.output.logprobs == 5
    assert r.output.prompt_logprobs == 3
    assert r.output.tensors.context_logits is True
    assert r.output.tensors.generation_logits is True
    assert r.output.tensors.encoder_output is True
    assert r.output.tensors.routed_experts is True
    assert list(r.output.tensors.additional_context) == ["ctx_hidden"]
    assert list(r.output.tensors.additional_generation) == ["gen_hidden"]
    assert r.output.metrics.perf is True
    assert r.output.metrics.time_breakdown is True
    assert r.output.metrics.decoding_stats is True
    assert r.output.return_expanded_prompt is True
    assert mapped.thinking_budget_spec is not None
    assert mapped.thinking_budget_spec.budget == 128
    assert mapped.thinking_budget_spec.start_tokens == (18,)
    assert mapped.thinking_budget_spec.end_tokens == (19,)
    assert list(r.logits_processors) == ["my_batch_proc"]
    assert r.guided.WhichOneof("kind") == "json_schema"
    assert r.lora.adapter_id == 42 and r.lora.path == "/models/lora_a"
    assert r.sched.priority == pytest.approx(0.8)
    assert r.sched.attention_dp_rank == 1
    assert r.sched.attention_dp_relax is False
    assert [(n.agent_type, n.node_id) for n in r.sched.agent_hierarchy] == [("root", 0), ("sub", 3)]
    assert r.sched.subagent_affinity_id == "parent-sess-9"
    assert r.sched.conversation_id == "conv-99"
    assert r.kv.cache_salt == "salt-abc"
    assert r.kv.retention.decode_priority == 40
    assert r.kv.hints.protocol_version == "0.1"
    assert r.kv.hints.actions[0].action_type == "pin"
    assert r.trace.traceparent.startswith("00-4bf92f35")

    # Q-12: ignore_eos=True must clear stop.sequences on wire
    sp_ign = FakeSamplingParams(stop=["STOP"], stop_token_ids=[15], ignore_eos=True)
    m_ign = asyncio.run(
        mapper.map_request(handle=12, prompt_token_ids=[10], sampling_params=sp_ign)
    )
    assert m_ign.request.stop.ignore_eos is True
    assert len(m_ign.request.stop.sequences) == 0


def test_request_mapper_preprocessed_mm_guided_6_kinds_and_rejections():
    tok = MockTokenizer()
    caps = make_full_capabilities()
    cache = CapabilityCache(caps)
    mapper = RequestMapper(cache, tokenizer=tok)

    # All 6 guided kinds
    for g_obj, expected_kind in [
        (FakeGuided(json={"type": "string"}), "json_schema"),
        (FakeGuided(json_object=True), "json_object"),
        (FakeGuided(regex="[a-z]+"), "regex"),
        (FakeGuided(grammar="root ::= 'a'"), "ebnf_grammar"),
        (FakeGuided(structural_tag='{"type":"tag"}'), "structural_tag"),
        (FakeGuided(choice=["yes", "no"]), "choice"),
    ]:
        m = asyncio.run(
            mapper.map_request(
                handle=1,
                prompt_token_ids=[10],
                sampling_params=FakeSamplingParams(guided_decoding=g_obj),
            )
        )
        assert m.request.guided.WhichOneof("kind") == expected_kind

    # PREPROCESSED multimodal mode
    px = TensorData(pb.common_pb2.DTYPE_F32, (2, 2), struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))
    emb = TensorData(pb.common_pb2.DTYPE_F32, (1, 4), struct.pack("<4f", 0.1, 0.2, 0.3, 0.4))
    m_pre = asyncio.run(
        mapper.map_request(
            handle=2,
            prompt_token_ids=[10, 11, 12],
            sampling_params=FakeSamplingParams(),
            multimodal_input={
                "mode": "preprocessed",
                "items": [{"hash": b"h" * 32, "uuid": "u-1", "position": 1, "length": 2}],
                "model_inputs": {"image.pixel_values": px, "image.grid_thw": [1, 2, 2]},
                "embeddings": [{"item_index": 0, "tensor": emb}],
                "item_metadata": {
                    "item_refs": [{"modality": "image", "index": 0}],
                    "encoder_token_lengths": [4],
                    "output_embedding_lengths": [2],
                    "partitions": [
                        {
                            "modality": "image",
                            "field": "image.pixel_values",
                            "item_axis": 0,
                            "item_lengths": [2],
                        }
                    ],
                },
            },
        )
    )
    assert m_pre.request.mm.mode == pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    assert len(m_pre.request.mm.items) == 1
    assert len(m_pre.request.mm.model_inputs) == 2
    assert len(m_pre.request.mm.embeddings) == 1
    assert len(m_pre.request.mm.item_metadata.item_refs) == 1

    # Reject arbitrary Python callable logits_processor (NF-10)
    with pytest.raises(ValueError, match="callable logits_processor"):
        asyncio.run(
            mapper.map_request(
                handle=3,
                prompt_token_ids=[10],
                sampling_params=FakeSamplingParams(logits_processor=lambda *a: None),
            )
        )

    # Reject deprecated prompt_adapter_request (NF-66)
    with pytest.raises(ValueError, match="deprecated"):
        asyncio.run(
            mapper.map_request(
                handle=4,
                prompt_token_ids=[10],
                sampling_params=FakeSamplingParams(),
                prompt_adapter_request={"id": 1},
            )
        )

    # Reject kv_hints bad version / oversize
    with pytest.raises(ValueError, match="protocol_version"):
        asyncio.run(
            mapper.map_request(
                handle=5,
                prompt_token_ids=[10],
                sampling_params=FakeSamplingParams(),
                kv_hints={"protocol_version": "9.9", "message_id": "m", "actions": []},
            )
        )

    # Reject unregistered CAP-20 extension key
    with pytest.raises(ValueError, match="not supported"):
        asyncio.run(
            mapper.map_request(
                handle=6,
                prompt_token_ids=[10],
                sampling_params=FakeSamplingParams(),
                multimodal_input={
                    "mode": "media",
                    "media": [{"modality": "image", "url": "https://example.com/a.png"}],
                    "io_options": {"video": {"unknown_knob": 1}},
                },
            )
        )
