# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Capabilities (CAP-01..CAP-21), ParamDomain validation, and RequestMapper."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import FakeLLM, make_basic_request

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec
from tensorrt_llm.grpc.serve_engine.blob_store import BlobStore
from tensorrt_llm.grpc.serve_engine.capabilities import (
    CapabilitiesBuilder,
    build_capabilities,
    build_session_limits,
    filter_capabilities_for_minor,
    validate_request,
)
from tensorrt_llm.grpc.serve_engine.control_servicer import LoraRegistry
from tensorrt_llm.grpc.serve_engine.request_mapper import map_request


def test_capabilities_all_21_groups_populated(tmp_path: Path) -> None:
    # Create a real tokenizer.json & generation_config.json for CAP-02 hashing.
    (tmp_path / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": [2, 99]}', encoding="utf-8")

    ext_ns = [
        pb.capabilities_pb2.ExtensionNamespaceSpec(
            ext_namespace="mm.io",
            keys=[
                pb.capabilities_pb2.ExtensionKeySpec(
                    key="video.num_frames",
                    kind=pb.common_pb2.TYPED_VALUE_KIND_I64,
                )
            ],
        ),
        pb.capabilities_pb2.ExtensionNamespaceSpec(
            ext_namespace="mm.processor",
            keys=[
                pb.capabilities_pb2.ExtensionKeySpec(
                    key="do_resize",
                    kind=pb.common_pb2.TYPED_VALUE_KIND_BOOL,
                )
            ],
        ),
    ]
    add_outputs = [
        pb.capabilities_pb2.AdditionalOutputSpec(
            name="hidden_ctx",
            axis=pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_CONTEXT,
            dtype=pb.common_pb2.DTYPE_F32,
        ),
        pb.capabilities_pb2.AdditionalOutputSpec(
            name="hidden_gen",
            axis=pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_GENERATION,
            dtype=pb.common_pb2.DTYPE_F32,
        ),
    ]
    kv_sources = [
        pb.capabilities_pb2.KvEventSourceInfo(
            transport="zmq",
            encoding="msgpack",
            schema_version=1,
            endpoint="tcp://127.0.0.1:5557",
            topic="kv",
            dp_rank=0,
        )
    ]

    llm = FakeLLM(
        vocab_size=1000,
        max_seq_len=512,
        max_beam_width=4,
        enable_attention_dp=True,
        tp=2,
        is_encoder_decoder=True,
        model_dir=str(tmp_path),
    )
    caps = CapabilitiesBuilder(
        llm,
        model_name="qwen3-vl-test",
        served_names=["qwen3-vl-test", "alias-1"],
        instance_id="inst-42",
        additional_outputs=add_outputs,
        extension_namespaces=ext_ns,
        kv_event_sources=kv_sources,
        enable_shm=True,
        enable_cuda_ipc=True,
    ).build()

    # CAP-01
    assert caps.model.name == "qwen3-vl-test"
    assert list(caps.model.served_names) == ["qwen3-vl-test", "alias-1"]
    assert caps.model.vocab_size == 1000
    assert caps.model.max_seq_len == 512
    assert caps.model.is_encoder_decoder is True
    assert set(caps.model.eos_token_ids) == {2, 99}
    assert caps.model.bos_token_id == 1

    # CAP-02
    assert caps.tokenizer.vocab_size == 1000
    assert len(caps.tokenizer.files_sha256) == 32
    assert list(caps.tokenizer.eos_token_ids) == [2, 99]

    # CAP-03
    assert caps.sampling.max_num_sequences == 16
    assert caps.sampling.logit_bias.supported is True
    assert caps.sampling.min_p.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE

    # CAP-04
    assert caps.beam.max_beam_width == 4
    assert caps.beam.beam_width.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_RANGE
    assert caps.beam.beam_width.min_value == 1
    assert caps.beam.beam_width.max_value == 4
    assert caps.beam.width_array is True

    # CAP-05
    assert caps.stop.max_sequences == 64
    assert caps.stop.bad_sequences is True

    # CAP-06
    assert caps.logprobs.max_top_k == 100
    assert caps.logprobs.rank is True
    assert caps.logprobs.prompt.supported is True
    assert len(caps.logprobs.modes) == 2

    # CAP-07
    assert caps.outputs.context_logits is True
    assert caps.outputs.generation_logits is True
    assert caps.outputs.encoder_output is True
    assert caps.outputs.routed_experts is True
    assert len(caps.outputs.additional_names) == 2

    # CAP-08..11
    assert caps.metrics.perf is True
    assert caps.metrics.time_breakdown is True
    assert caps.metrics.iteration_stats is True
    assert caps.proc.thinking_budget is True
    assert "custom_bias" in caps.proc.registered_names
    assert len(caps.guided.kinds) == 6
    assert caps.lora.supported is True
    assert caps.lora.max_loras == 8

    # CAP-12 (including v1.1 P-3)
    assert caps.mm.image_routing_version == 1
    assert pb.request_pb2.MULTIMODAL_MODE_MEDIA in caps.mm.modes
    assert pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED in caps.mm.modes
    assert pb.capabilities_pb2.MEDIA_SOURCE_KIND_BLOB in caps.mm.media_sources

    # CAP-13..14 (including v1.1 P-4)
    assert caps.sched.priority.supported is True
    assert caps.sched.priority.effective is True
    assert caps.sched.dp_targeting is True
    assert caps.sched.agent_hierarchy is True
    assert caps.sched.subagent_affinity is True
    assert caps.kv.tokens_per_block == 32
    assert caps.kv.total_blocks == 1024
    assert caps.kv.host_blocks == 256
    assert len(caps.kv.events.sources) == 1
    assert caps.kv.events.sources[0].endpoint == "tcp://127.0.0.1:5557"

    # CAP-15 (11-26 narrowed trtllm-engine semantics)
    assert caps.disagg.instance_id == "inst-42"
    assert caps.disagg.integrity.scheme == pb.capabilities_pb2.INTEGRITY_SCHEME_NONE
    assert caps.disagg.supports_release is False
    assert caps.disagg.max_num_sequences == 1
    assert caps.disagg.max_beam_width == 4
    assert caps.disagg.ctx_forces_single_token is True
    assert caps.disagg.transfer_backend == "nixl"
    assert caps.disagg.handoff_ttl_ms == 60_000
    assert set(caps.disagg.phases) == {
        pb.common_pb2.PHASE_AGGREGATED,
        pb.common_pb2.PHASE_CONTEXT_ONLY,
        pb.common_pb2.PHASE_GENERATION_ONLY,
    }

    # CAP-16..21
    assert caps.parallel.tp == 2
    assert caps.parallel.attention_dp_enabled is True
    assert pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC in caps.tensor.deliveries
    assert pb.common_pb2.TENSOR_DELIVERY_SHM in caps.tensor.deliveries
    assert pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH in caps.tensor.deliveries
    assert caps.trace.engine_spans is True
    assert caps.admin.profile is True
    assert caps.admin.sleep_wakeup is True
    assert caps.admin.truncate_kv is True
    assert caps.spec.mode == pb.capabilities_pb2.SPECULATIVE_MODE_NONE

    # Minor 0 filter strips v1.1 P-3 and P-4.
    caps_v10 = filter_capabilities_for_minor(caps, 0)
    assert caps_v10.mm.image_routing_version == 0
    assert len(caps_v10.kv.events.sources) == 0


def test_one_model_speculation_tightens_sampling_domains() -> None:
    llm = FakeLLM(enable_one_model_spec=True)
    caps = build_capabilities(llm)
    assert caps.spec.mode == pb.capabilities_pb2.SPECULATIVE_MODE_ONE_MODEL
    assert caps.spec.max_draft_len == 3
    assert caps.sampling.min_p.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY
    assert (
        caps.sampling.repetition_penalty.kind
        == pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY
    )
    assert caps.sampling.logit_bias.supported is False
    assert caps.stop.min_tokens.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED
    assert not caps.logprobs.HasField("max_top_k")

    # Non-default min_p rejected with UNSUPPORTED.
    req_bad = make_basic_request(sampling=pb.request_pb2.SamplingParams(min_p=0.1))
    err = validate_request(req_bad, caps)
    assert err is not None
    assert err.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert err.field == "sampling.min_p"

    # No-effect value min_p=0.0 accepted.
    req_ok = make_basic_request(sampling=pb.request_pb2.SamplingParams(min_p=0.0))
    assert validate_request(req_ok, caps) is None


def test_validate_request_gates() -> None:
    llm = FakeLLM(disagg_backend="nixl", max_seq_len=64, max_beam_width=1)
    caps = build_capabilities(llm)
    limits = build_session_limits(capabilities=caps)
    lora_reg = LoraRegistry(max_loras=4)
    lora_reg.load(10, "a10", "/tmp/a10", pb.common_pb2.LORA_FORMAT_HF)

    # Missing stop.end_id -> INVALID_ARGUMENT
    req_no_end = pb.request_pb2.Request(
        handle=1, prompt_tokens=[1, 2], stop=pb.request_pb2.StopParams()
    )
    err = validate_request(req_no_end, caps, limits)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert err.field == "stop.end_id"

    # Prompt >= max_seq_len -> CONTEXT_TOO_LONG
    req_long = make_basic_request(prompt_tokens=[1] * 64)
    err = validate_request(req_long, caps, limits)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_CONTEXT_TOO_LONG

    # Disagg n>1 -> UNSUPPORTED_IN_DISAGG
    req_disagg_n2 = make_basic_request(
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        sampling=pb.request_pb2.SamplingParams(num_sequences=2),
        disagg=pb.request_pb2.DisaggParams(
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
        ),
    )
    err = validate_request(req_disagg_n2, caps, limits)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG

    # CONTEXT_ONLY without schedule_style -> INVALID_ARGUMENT
    req_ctx_nostyle = make_basic_request(
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        disagg=pb.request_pb2.DisaggParams(),
    )
    err = validate_request(req_ctx_nostyle, caps, limits)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT
    assert err.field == "disagg.schedule_style"

    # Duplicate active disagg_request_id -> ALREADY_EXISTS with RETRY_SCOPE_NEW_DISAGG_ID
    req_ctx_dup = make_basic_request(
        phase=pb.common_pb2.PHASE_CONTEXT_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            request_id=123456,
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
        ),
    )
    err = validate_request(req_ctx_dup, caps, limits, active_disagg_ids={123456})
    assert err is not None
    assert err.code == pb.common_pb2.ERROR_CODE_ALREADY_EXISTS
    assert err.retry_scope == pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID

    # Disagg unavailable when cache_transceiver_config is None
    caps_no_disagg = build_capabilities(FakeLLM(disagg_backend=None))
    err = validate_request(req_ctx_dup, caps_no_disagg, limits)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_DISAGG_UNAVAILABLE

    # Unregistered extension key -> UNSUPPORTED
    req_ext = make_basic_request(
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA,
            io_options=wire_codec.dict_to_typed_extension("mm.io", {"video.unknown": 1}),
        )
    )
    err = validate_request(req_ext, caps, limits)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert "mm.io.video.unknown" in err.field or err.field == "mm.io"

    # Unregistered logits processor -> UNSUPPORTED
    req_lp = make_basic_request(logits_processors=["does_not_exist"])
    err = validate_request(req_lp, caps, limits)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED
    assert err.field == "logits_processors"

    # Unloaded LoRA without path -> LORA_NOT_LOADED; conflicting path -> LORA_CONFLICT
    req_lora_missing = make_basic_request(lora=pb.request_pb2.LoraRef(adapter_id=99))
    err = validate_request(req_lora_missing, caps, limits, lora_registry=lora_reg)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_LORA_NOT_LOADED

    req_lora_conflict = make_basic_request(
        lora=pb.request_pb2.LoraRef(adapter_id=10, path="/tmp/different")
    )
    err = validate_request(req_lora_conflict, caps, limits, lora_registry=lora_reg)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_LORA_CONFLICT

    # Unknown protobuf field -> UNSUPPORTED (P6/P7)
    # Tag 999 varint = ((999 << 3) | 0) = 7992 -> varint bytes b'\xb8\x3e\x01'
    raw_req = make_basic_request().SerializeToString() + b"\xb8\x3e\x01"
    req_unknown = pb.request_pb2.Request()
    req_unknown.ParseFromString(raw_req)
    err = validate_request(req_unknown, caps, limits)
    assert err is not None and err.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED


def test_request_mapper_all_19_fields() -> None:
    llm = FakeLLM(enable_attention_dp=True, tp=2, is_encoder_decoder=True, max_seq_len=100)
    ext_ns = [
        pb.capabilities_pb2.ExtensionNamespaceSpec(
            ext_namespace="mm.io",
            keys=[
                pb.capabilities_pb2.ExtensionKeySpec(
                    key="image.max_size", kind=pb.common_pb2.TYPED_VALUE_KIND_I64
                )
            ],
        ),
    ]
    caps = CapabilitiesBuilder(llm, extension_namespaces=ext_ns).build()
    store = BlobStore()
    media_loc = store.put_blob(7, b"fake-jpeg-bytes")
    lora_reg = LoraRegistry(max_loras=4)
    lora_reg.load(5, "adapter5", "/models/lora5", pb.common_pb2.LORA_FORMAT_HF)

    req = make_basic_request(
        handle=77,
        request_id="full-19-req",
        prompt_tokens=[10, 20, 30, 40],
        encoder_input_tokens=[5, 6],
        max_tokens=500,  # exceeds derived 100 - 4 = 96 -> clamped
        queue_age_us=12500,
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA,
            media=[
                pb.request_pb2.MediaItem(
                    modality=pb.common_pb2.MODALITY_IMAGE,
                    blob=media_loc,
                    mime_type="image/jpeg",
                    uuid="img-u1",
                    placeholder_index=0,
                )
            ],
            io_options=wire_codec.dict_to_typed_extension("mm.io", {"image.max_size": 1024}),
        ),
        sampling=pb.request_pb2.SamplingParams(
            num_sequences=1,
            temperature=0.7,
            top_k=40,
            top_p=0.9,
            min_p=0.05,
            seed=42,
            repetition_penalty=1.1,
            presence_penalty=0.2,
            frequency_penalty=0.3,
            logit_bias=[
                pb.request_pb2.LogitBias(token_id=7, bias=2.5),
                pb.request_pb2.LogitBias(token_id=8, bias=-3.0),
            ],
            logprobs_mode=pb.request_pb2.LOGPROBS_MODE_PROCESSED,
        ),
        output=pb.request_pb2.OutputOptions(
            logprobs=3,
            logprob_rank=True,
            prompt_logprobs=2,
            tensors=pb.request_pb2.TensorOutputRequest(
                context_logits=True,
                generation_logits=True,
                encoder_output=True,
                routed_experts=True,
            ),
            metrics=pb.request_pb2.MetricsRequest(
                perf=True, time_breakdown=True, decoding_stats=True
            ),
            return_expanded_prompt=True,
        ),
        thinking_budget=pb.request_pb2.ThinkingBudget(
            budget=128, start_tokens=[100], end_tokens=[101]
        ),
        logits_processors=["custom_bias"],
        guided=pb.request_pb2.GuidedDecoding(
            choice=pb.request_pb2.ChoiceList(choices=["yes", "no"])
        ),
        lora=pb.request_pb2.LoraRef(adapter_id=5),
        sched=pb.request_pb2.SchedulingParams(
            priority=0.8,
            attention_dp_rank=1,
            attention_dp_relax=False,
            agent_hierarchy=[pb.request_pb2.AgentHierarchyNode(agent_type="root", node_id=1)],
            subagent_affinity_id="aff-1",
            conversation_id="conv-1",
        ),
        kv=pb.request_pb2.KvParams(
            cache_salt="salt-1",
            retention=pb.request_pb2.KvRetention(
                ranges=[
                    pb.request_pb2.TokenRangeRetention(token_start=0, token_end=4, priority=80)
                ],
                decode_priority=50,
            ),
            hints=pb.request_pb2.KvHints(
                protocol_version="0.1",
                message_id="m1",
                actions=[
                    pb.request_pb2.KvHintAction(
                        action_id="a1",
                        action_type="pin",
                        action_version="1",
                        payload=json.dumps({"ttl": 10}).encode("utf-8"),
                    )
                ],
            ),
        ),
        trace=pb.request_pb2.TraceContext(traceparent="00-abc-def-01", tracestate="nv=1"),
    )

    assert (
        validate_request(req, caps, blob_store=store, session_id=7, lora_registry=lora_reg) is None
    )
    mapped = map_request(req, caps, blob_store=store, lora_registry=lora_reg, session_id=7)

    assert mapped.effective_max_tokens == 96
    assert mapped.max_tokens_clamped is True
    assert mapped.encoder_input_tokens == [5, 6]
    assert mapped.priority == pytest.approx(0.8)
    assert mapped.scheduling_params.attention_dp_rank == 1
    assert mapped.scheduling_params.attention_dp_relax is False
    assert mapped.scheduling_params.agent_hierarchy == [("root", 1)]
    assert mapped.conversation_params.conversation_id == "conv-1"
    assert mapped.cache_salt == "salt-1"
    assert mapped.kv_cache_retention_config.decode_retention_priority == 50
    assert mapped.kv_hints["message_id"] == "m1"
    assert mapped.trace_headers == {"traceparent": "00-abc-def-01", "tracestate": "nv=1"}
    assert mapped.lora_request.lora_path == "/models/lora5"
    assert mapped.multimodal_input is not None
    assert mapped.multimodal_input.media_items[0]["source"] == b"fake-jpeg-bytes"
    assert mapped.multimodal_input.io_options == {"image.max_size": 1024}
    assert mapped.thinking_budget_spec == {
        "budget": 128,
        "start_tokens": [100],
        "end_tokens": [101],
    }
    assert mapped.registered_logits_processors == ["custom_bias"]
    assert mapped.sampling_params.logit_bias_sparse == {7: 2.5, 8: -3.0}
    assert mapped.sampling_params.logprobs_mode == "processed"


def test_security_and_correctness_validation_gates(tmp_path) -> None:
    """Regressions for K11, K27, K31, K34, K35, K37."""
    llm = FakeLLM(disagg_backend="nixl", modalities=("image", "video"))
    caps = CapabilitiesBuilder(
        llm, model_name="m-sec", enable_shm=False, enable_cuda_ipc=False
    ).build()

    # K31: file:// and bare paths rejected in MediaItem.url
    for bad_url in ("file:///etc/passwd", "/etc/passwd", "ftp://example.com/a.jpg"):
        req_media = make_basic_request(
            mm=pb.request_pb2.MultimodalInput(
                mode=pb.request_pb2.MULTIMODAL_MODE_MEDIA,
                media=[
                    pb.request_pb2.MediaItem(
                        modality=pb.common_pb2.MODALITY_IMAGE,
                        url=bad_url,
                    )
                ],
            )
        )
        err = validate_request(req_media, caps)
        assert err is not None
        assert err.code == pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT

    # K11 & K34: unnegotiated shm and cuda_ipc rejected in validate_request
    req_shm = make_basic_request(
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            model_inputs=[
                pb.request_pb2.ModelInput(
                    path="image.pixel_values",
                    tensor=pb.common_pb2.TensorRef(
                        dtype=pb.common_pb2.DTYPE_F32,
                        shape=[2],
                        shm=pb.common_pb2.ShmLocation(name="seg_ok", offset=0, size=8),
                    ),
                )
            ],
        )
    )
    err_shm = validate_request(req_shm, caps)
    assert err_shm is not None and err_shm.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED

    req_ipc = make_basic_request(
        mm=pb.request_pb2.MultimodalInput(
            mode=pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED,
            model_inputs=[
                pb.request_pb2.ModelInput(
                    path="image.pixel_values",
                    tensor=pb.common_pb2.TensorRef(
                        dtype=pb.common_pb2.DTYPE_F32,
                        shape=[2],
                        cuda_ipc=pb.common_pb2.CudaIpcLocation(
                            mem_handle=b"\x01" * 64, offset=0, size=8
                        ),
                    ),
                )
            ],
        )
    )
    err_ipc = validate_request(req_ipc, caps)
    assert err_ipc is not None and err_ipc.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED

    # K35: kv.retention.transfer_mode GDS / POSIX_DEBUG_FALLBACK & arbitrary directory rejected
    req_kv_dir = make_basic_request(
        kv=pb.request_pb2.KvParams(
            retention=pb.request_pb2.KvRetention(
                decode_priority=35,
                transfer_mode=pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
                directory=str(tmp_path),
            )
        )
    )
    err_kv = validate_request(req_kv_dir, caps, allowed_kv_offload_dir=None)
    assert err_kv is not None
    # Contained subdir allowed when allowed_kv_offload_dir configured
    sub = tmp_path / "allowed"
    sub.mkdir()
    req_kv_ok = make_basic_request(
        kv=pb.request_pb2.KvParams(
            retention=pb.request_pb2.KvRetention(
                decode_priority=35,
                transfer_mode=pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
                directory=str(sub),
            )
        )
    )
    assert validate_request(req_kv_ok, caps, allowed_kv_offload_dir=str(tmp_path)) is None
    # Escape outside allowed_kv_offload_dir rejected
    req_kv_esc = make_basic_request(
        kv=pb.request_pb2.KvParams(
            retention=pb.request_pb2.KvRetention(
                decode_priority=35,
                transfer_mode=pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
                directory="/etc",
            )
        )
    )
    assert validate_request(req_kv_esc, caps, allowed_kv_offload_dir=str(tmp_path)) is not None

    # K37: non-empty mac when INTEGRITY_SCHEME_NONE rejected fail-closed
    kv_h = pb.disagg_pb2.KvHandoff(disagg_request_id=99, ctx_endpoint="127.0.0.1:8000")
    req_mac = make_basic_request(
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            request_id=99,
            handoff=pb.disagg_pb2.SignedHandoff(
                handoff_bytes=kv_h.SerializeToString(), key_id="k1", mac=b"forged"
            ),
        ),
    )
    err_mac = validate_request(req_mac, caps)
    assert err_mac is not None and err_mac.code == pb.common_pb2.ERROR_CODE_HANDOFF_INVALID

    # K27: GENERATION_ONLY falls back to dp.schedule_style when handoff.schedule_style is UNSPECIFIED
    req_gen = make_basic_request(
        phase=pb.common_pb2.PHASE_GENERATION_ONLY,
        disagg=pb.request_pb2.DisaggParams(
            request_id=99,
            schedule_style=pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
            handoff=pb.disagg_pb2.SignedHandoff(handoff_bytes=kv_h.SerializeToString()),
        ),
    )
    assert validate_request(req_gen, caps) is None
    mapped_gen = map_request(req_gen, caps)
    assert mapped_gen.disaggregated_params is not None
    assert int(mapped_gen.disaggregated_params.schedule_style) == 1
