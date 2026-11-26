# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Map trtllm.serve_engine.v1.Request (all 19 top-level fields) to TRT-LLM request objects.

Works cleanly in both full TRT-LLM GPU/PyTorch environments and lightweight CPU unit-test
environments where torch / numpy / C++ bindings are absent (using duck-typed containers
or lazy imports).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import secrets
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec

from .blob_store import BlobStore

logger = logging.getLogger(__name__)

_DISAGG_REQUEST_ID_MIN = 1 << 40
_DISAGG_REQUEST_ID_LIMIT = 1 << 63

_LORA_FORMAT_TO_STR: dict[int, str] = {
    pb.common_pb2.LORA_FORMAT_UNSPECIFIED: "hf",
    pb.common_pb2.LORA_FORMAT_HF: "hf",
    pb.common_pb2.LORA_FORMAT_NEMO: "nemo",
}

_MODALITY_ENUM_TO_NAME: dict[int, str] = {
    pb.common_pb2.MODALITY_IMAGE: "image",
    pb.common_pb2.MODALITY_VIDEO: "video",
    pb.common_pb2.MODALITY_AUDIO: "audio",
}


@dataclasses.dataclass
class MappedSamplingParams:
    """Fallback SamplingParams container used when tensorrt_llm.sampling_params cannot be imported."""

    max_tokens: int = 32
    min_tokens: int | None = None
    end_id: int | None = None
    pad_id: int | None = None
    ignore_eos: bool = False
    n: int = 1
    best_of: int | None = None
    use_beam_search: bool = False
    beam_width_array: list[int] | None = None
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    top_p_decay: float | None = None
    top_p_min: float | None = None
    top_p_reset_ids: int | None = None
    min_p: float | None = None
    seed: int | None = None
    repetition_penalty: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    prompt_ignore_length: int | None = None
    no_repeat_ngram_size: int | None = None
    length_penalty: float | None = None
    early_stopping: int | None = None
    beam_search_diversity_rate: float | None = None
    embedding_bias: Any = None
    logit_bias_sparse: dict[int, float] | None = None
    logprobs_mode: str = "raw"
    logprobs: int | None = None
    prompt_logprobs: int | None = None
    return_context_logits: bool = False
    return_generation_logits: bool = False
    return_encoder_output: bool = False
    return_routed_experts: bool = False
    return_perf_metrics: bool = False
    additional_model_outputs: list[str] | None = None
    guided_decoding: Any = None
    thinking_token_budget: int | None = None
    logits_processor: Any = None
    apply_batched_logits_processor: bool = False
    registered_logits_processors: list[str] = dataclasses.field(default_factory=list)
    include_stop_str_in_output: bool = True
    detokenize: bool = False
    add_special_tokens: bool = False
    stop: list[str] | None = None
    bad: list[str] | None = None
    _stop_word_ids: list[list[int]] | None = None
    _bad_word_ids: list[list[int]] | None = None
    stop_token_ids: list[int] | None = None
    bad_token_ids: list[int] | None = None


@dataclasses.dataclass
class MappedGuidedDecoding:
    """Fallback GuidedDecodingParams container."""

    json: str | None = None
    json_object: bool = False
    regex: str | None = None
    grammar: str | None = None
    structural_tag: str | None = None
    choice: list[str] | None = None


@dataclasses.dataclass
class MappedDisaggregatedParams:
    """Fallback DisaggregatedParams container."""

    request_type: str | None = None
    first_gen_tokens: list[int] | None = None
    first_gen_log_probs: list[Any] | None = None
    first_gen_logits: list[Any] | None = None
    ctx_request_id: int | None = None
    opaque_state: bytes | None = None
    draft_tokens: list[int] | None = None
    disagg_request_id: int | None = None
    ctx_dp_rank: int | None = None
    ctx_info_endpoint: str | None = None
    schedule_style: int | None = None
    ctx_usage: dict[str, int] | None = None
    remote_tail_start: int | None = None
    multimodal_positions: list[int] | None = None
    multimodal_lengths: list[int] | None = None
    mrope_position_ids: Any = None
    mrope_position_deltas: Any = None
    orig_elapsed_s: float | None = None
    engine_state: bytes | None = None


@dataclasses.dataclass
class MappedLoraRequest:
    """Fallback LoRARequest container."""

    lora_name: str
    lora_int_id: int
    lora_path: str = ""
    lora_ckpt_source: str = "hf"


@dataclasses.dataclass
class MappedSchedulingParams:
    """Fallback SchedulingParams container."""

    attention_dp_rank: int | None = None
    attention_dp_relax: bool = True
    agent_hierarchy: list[tuple[str, int]] | None = None
    subagent_affinity_id: str | None = None


@dataclasses.dataclass
class MappedConversationParams:
    """Fallback ConversationParams container."""

    conversation_id: str


@dataclasses.dataclass
class MappedKvRetentionConfig:
    """Fallback KvCacheRetentionConfig container."""

    token_range_retention_configs: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    decode_retention_priority: int = 35
    decode_duration_ms: int | None = None
    transfer_mode: int = 0
    directory: str | None = None


@dataclasses.dataclass
class MappedMultimodalInput:
    """Decoded multimodal input for MEDIA or PREPROCESSED mode."""

    mode: int
    media_items: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    io_options: dict[str, Any] = dataclasses.field(default_factory=dict)
    processor_options: dict[str, Any] = dataclasses.field(default_factory=dict)
    items: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    model_inputs: dict[str, Any] = dataclasses.field(default_factory=dict)
    embeddings: dict[int, Any] = dataclasses.field(default_factory=dict)
    item_metadata: dict[str, Any] | None = None


@dataclasses.dataclass
class MappedRequest:
    """Complete engine-side representation mapped from ``request_pb2.Request``."""

    handle: int
    request_id: str
    prompt_tokens: list[int]
    encoder_input_tokens: list[int] | None
    phase: int
    streaming: bool
    queue_age_us: int | None
    sampling_params: Any
    effective_max_tokens: int
    max_tokens_clamped: bool
    stop_sequences: list[list[int]]
    bad_sequences: list[list[int]]
    end_id: int
    pad_id: int
    ignore_eos: bool
    disaggregated_params: Any | None = None
    lora_request: Any | None = None
    scheduling_params: Any | None = None
    conversation_params: Any | None = None
    priority: float = 0.5
    cache_salt: str | None = None
    kv_cache_retention_config: Any | None = None
    kv_hints: Any | None = None
    trace_headers: dict[str, str] | None = None
    multimodal_input: MappedMultimodalInput | None = None
    thinking_budget_spec: dict[str, Any] | None = None
    registered_logits_processors: list[str] = dataclasses.field(default_factory=list)
    want_logprobs: int | None = None
    want_logprob_rank: bool = True
    want_prompt_logprobs: int | None = None
    want_context_logits: bool = False
    want_generation_logits: bool = False
    want_encoder_output: bool = False
    want_routed_experts: bool = False
    want_additional_context: list[str] = dataclasses.field(default_factory=list)
    want_additional_generation: list[str] = dataclasses.field(default_factory=list)
    want_perf: bool = False
    want_time_breakdown: bool = False
    want_decoding_stats: bool = False
    return_expanded_prompt: bool = False
    num_sequences: int = 1
    beam_width: int = 1
    num_return_beams: int = 1
    parsed_handoff: Any | None = None


def _try_make_native_sampling_params(**kwargs: Any) -> Any:
    """Construct native tensorrt_llm.sampling_params.SamplingParams when available, else fallback."""
    try:
        from tensorrt_llm.sampling_params import LogprobMode, SamplingParams

        native_kw = dict(kwargs)
        stop_seqs = native_kw.pop("_stop_word_ids", None)
        bad_seqs = native_kw.pop("_bad_word_ids", None)
        native_kw.pop("logit_bias_sparse", None)
        native_kw.pop("registered_logits_processors", None)
        mode_str = native_kw.get("logprobs_mode", "raw")
        native_kw["logprobs_mode"] = (
            LogprobMode.PROCESSED if mode_str == "processed" else LogprobMode.RAW
        )
        sp = SamplingParams(**native_kw)
        if stop_seqs:
            sp._stop_word_ids = stop_seqs
        if bad_seqs:
            sp._bad_word_ids = bad_seqs
        return sp
    except Exception:
        return MappedSamplingParams(**kwargs)


def _try_make_guided_params(guided_pb: Any) -> Any:
    oneof = guided_pb.WhichOneof("kind")
    if oneof is None:
        return None
    kw: dict[str, Any] = {}
    if oneof == "json_schema":
        kw["json"] = guided_pb.json_schema
    elif oneof == "json_object":
        kw["json_object"] = bool(guided_pb.json_object)
    elif oneof == "regex":
        kw["regex"] = guided_pb.regex
    elif oneof == "ebnf_grammar":
        kw["grammar"] = guided_pb.ebnf_grammar
    elif oneof == "structural_tag":
        kw["structural_tag"] = guided_pb.structural_tag
    elif oneof == "choice":
        # Convert choice list to anchored regex when native GuidedDecodingParams has no choice field.
        choices = list(guided_pb.choice.choices)
        import re

        escaped = "|".join(re.escape(c) for c in choices)
        kw["regex"] = f"^({escaped})$"
        try:
            from tensorrt_llm.sampling_params import GuidedDecodingParams

            return GuidedDecodingParams(**kw)
        except Exception:
            return MappedGuidedDecoding(choice=choices, regex=kw["regex"])

    try:
        from tensorrt_llm.sampling_params import GuidedDecodingParams

        return GuidedDecodingParams(**kw)
    except Exception:
        return MappedGuidedDecoding(**kw)


def _try_make_lora_request(
    lora_pb: Any,
    *,
    lora_registry: Any | None = None,
) -> Any:
    adapter_id = int(lora_pb.adapter_id)
    name = lora_pb.name
    path = lora_pb.path if lora_pb.HasField("path") else ""
    fmt = _LORA_FORMAT_TO_STR.get(int(lora_pb.format), "hf")
    if not path and lora_registry is not None:
        info = lora_registry.get_adapter(adapter_id)
        if info is not None:
            path = info.path
            if not name:
                name = info.name
            if lora_pb.format == pb.common_pb2.LORA_FORMAT_UNSPECIFIED:
                fmt = _LORA_FORMAT_TO_STR.get(int(info.format), "hf")
    if not name:
        name = f"lora-{adapter_id}"
    try:
        from tensorrt_llm.executor.request import LoRARequest

        return LoRARequest(
            lora_name=name,
            lora_int_id=adapter_id,
            lora_path=path,
            lora_ckpt_source=fmt,
        )
    except Exception:
        return MappedLoraRequest(
            lora_name=name,
            lora_int_id=adapter_id,
            lora_path=path,
            lora_ckpt_source=fmt,
        )


def _try_make_thinking_processor(tb_pb: Any) -> tuple[Any | None, dict[str, Any]]:
    spec = {
        "budget": int(tb_pb.budget),
        "start_tokens": [int(t) for t in tb_pb.start_tokens],
        "end_tokens": [int(t) for t in tb_pb.end_tokens],
    }
    try:
        from tensorrt_llm.llmapi.thinking_budget import ThinkingBudgetLogitsProcessor

        proc = ThinkingBudgetLogitsProcessor(
            thinking_token_budget=spec["budget"],
            reasoning_start_token_ids=spec["start_tokens"],
            reasoning_end_token_ids=spec["end_tokens"],
        )
        return proc, spec
    except Exception:
        return None, spec


def _build_embedding_bias(entries: Any, vocab_size: int) -> tuple[Any, dict[int, float]]:
    sparse = {int(e.token_id): float(e.bias) for e in entries}
    if not sparse:
        return None, {}
    if vocab_size > 0:
        try:
            import torch

            tensor = torch.zeros(vocab_size, dtype=torch.float32)
            for tid, bias in sparse.items():
                tensor[tid] = bias
            return tensor, sparse
        except ImportError:
            pass
    return sparse, sparse


def _try_make_scheduling_params(sc_pb: Any) -> Any | None:
    dp_rank = int(sc_pb.attention_dp_rank) if sc_pb.HasField("attention_dp_rank") else None
    dp_relax = bool(sc_pb.attention_dp_relax) if sc_pb.HasField("attention_dp_relax") else True
    hierarchy = (
        [(n.agent_type, int(n.node_id)) for n in sc_pb.agent_hierarchy]
        if sc_pb.agent_hierarchy
        else None
    )
    affinity = sc_pb.subagent_affinity_id if sc_pb.HasField("subagent_affinity_id") else None
    if (
        dp_rank is None
        and not sc_pb.HasField("attention_dp_relax")
        and hierarchy is None
        and affinity is None
    ):
        return None
    try:
        from tensorrt_llm.scheduling_params import SchedulingParams

        return SchedulingParams(
            attention_dp_rank=dp_rank,
            attention_dp_relax=dp_relax,
            agent_hierarchy=hierarchy,
            subagent_affinity_id=affinity,
        )
    except Exception:
        return MappedSchedulingParams(
            attention_dp_rank=dp_rank,
            attention_dp_relax=dp_relax,
            agent_hierarchy=hierarchy,
            subagent_affinity_id=affinity,
        )


def _try_make_conversation_params(sc_pb: Any) -> Any | None:
    if not sc_pb.HasField("conversation_id"):
        return None
    cid = sc_pb.conversation_id
    try:
        from tensorrt_llm.conversation_params import ConversationParams

        return ConversationParams(conversation_id=cid)
    except Exception:
        return MappedConversationParams(conversation_id=cid)


def _try_make_kv_retention(
    ret_pb: Any,
    *,
    allowed_kv_offload_dir: str | None = None,
) -> Any:
    ranges_list = [
        {
            "token_start": int(r.token_start),
            "token_end": int(r.token_end) if r.HasField("token_end") else None,
            "priority": int(r.priority),
            "duration_ms": int(r.duration_ms) if r.HasField("duration_ms") else None,
        }
        for r in ret_pb.ranges
    ]
    decode_priority = int(ret_pb.decode_priority)
    decode_duration_ms = (
        int(ret_pb.decode_duration_ms) if ret_pb.HasField("decode_duration_ms") else None
    )
    transfer_mode = int(ret_pb.transfer_mode)
    directory = ret_pb.directory if ret_pb.HasField("directory") else None
    if transfer_mode in (
        pb.request_pb2.KV_TRANSFER_MODE_GDS,
        pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
    ):
        if not allowed_kv_offload_dir:
            raise ValueError(
                f"kv.retention.transfer_mode={transfer_mode} is not allowed unless "
                "allowed_kv_offload_dir is configured"
            )
    if directory:
        from .capabilities import _validate_kv_offload_directory

        dir_err = _validate_kv_offload_directory(directory, allowed_kv_offload_dir)
        if dir_err is not None:
            raise ValueError(dir_err)
    try:
        from datetime import timedelta

        from tensorrt_llm.bindings import executor as tllme

        mode_map = {
            pb.request_pb2.KV_TRANSFER_MODE_DRAM: tllme.KvCacheTransferMode.DRAM,
            pb.request_pb2.KV_TRANSFER_MODE_GDS: tllme.KvCacheTransferMode.GDS,
            pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK: (
                tllme.KvCacheTransferMode.POSIX_DEBUG_FALLBACK
            ),
        }
        token_ranges = [
            tllme.KvCacheRetentionConfig.TokenRangeRetentionConfig(
                token_start=r["token_start"],
                token_end=r["token_end"],
                priority=r["priority"],
                duration_ms=timedelta(milliseconds=r["duration_ms"])
                if r["duration_ms"] is not None
                else None,
            )
            for r in ranges_list
        ]
        return tllme.KvCacheRetentionConfig(
            token_range_retention_configs=token_ranges,
            decode_retention_priority=decode_priority,
            decode_duration_ms=timedelta(milliseconds=decode_duration_ms)
            if decode_duration_ms is not None
            else None,
            transfer_mode=mode_map.get(transfer_mode, tllme.KvCacheTransferMode.DRAM),
            directory=directory or "",
        )
    except Exception:
        return MappedKvRetentionConfig(
            token_range_retention_configs=ranges_list,
            decode_retention_priority=decode_priority,
            decode_duration_ms=decode_duration_ms,
            transfer_mode=transfer_mode,
            directory=directory,
        )


def _decode_kv_hints(hints_pb: Any) -> Any:
    envelope: dict[str, Any] = {
        "protocol_version": hints_pb.protocol_version,
        "message_id": hints_pb.message_id,
        "actions": [],
    }
    if hints_pb.HasField("unknown_fields") and hints_pb.unknown_fields:
        try:
            extra = json.loads(hints_pb.unknown_fields.decode("utf-8"))
            if isinstance(extra, dict):
                envelope.update(extra)
        except Exception:
            pass
    for act in hints_pb.actions:
        payload_obj: dict[str, Any] = {}
        if act.payload:
            try:
                payload_obj = json.loads(act.payload.decode("utf-8"))
            except Exception:
                payload_obj = {}
        entry: dict[str, Any] = {
            "action_id": act.action_id,
            "action_type": act.action_type,
            "action_version": act.action_version,
            "payload": payload_obj,
        }
        if act.HasField("unknown_fields") and act.unknown_fields:
            try:
                extra_a = json.loads(act.unknown_fields.decode("utf-8"))
                if isinstance(extra_a, dict):
                    entry.update(extra_a)
            except Exception:
                pass
        envelope["actions"].append(entry)
    try:
        from tensorrt_llm.kv_hints.protocol import admit_kv_hints

        admitted = admit_kv_hints(envelope)
        if admitted is not None:
            return admitted
    except Exception:
        pass
    return envelope


def _decode_tensor_payload(
    ref: Any,
    *,
    blob_store: BlobStore | None,
    session_id: int,
    allow_shm: bool | None = None,
    allow_cuda_ipc: bool | None = None,
) -> Any:
    """Resolve TensorRef into torch.Tensor / numpy.ndarray / raw (dtype, shape, bytes) tuple."""
    if blob_store is not None:
        dt, shape, raw = blob_store.resolve_tensor_ref_bytes(
            ref,
            session_id=session_id,
            allow_shm=allow_shm,
            allow_cuda_ipc=allow_cuda_ipc,
        )
    else:
        loc = ref.WhichOneof("location")
        dt = int(ref.dtype)
        shape = [int(d) for d in ref.shape]
        if loc == "inline_bytes":
            raw = bytes(ref.inline_bytes)
        elif loc == "shm":
            if allow_shm is False:
                raise PermissionError("TensorRef.shm is not enabled/negotiated")
            raw = wire_codec.read_shm_bytes(ref.shm, unlink=False)
        elif loc == "cuda_ipc":
            if not allow_cuda_ipc:
                raise PermissionError("TensorRef.cuda_ipc is not enabled/negotiated")
            return wire_codec.open_cuda_ipc_ref(ref)
        else:
            raise ValueError(f"cannot resolve TensorRef location {loc!r} without BlobStore")
    try:
        return wire_codec.raw_bytes_to_tensor(dt, shape, raw, prefer_torch=True)
    except ImportError:
        return {"dtype": dt, "shape": shape, "raw_bytes": raw}


def _decode_inline_tensor(msg: Any) -> Any:
    try:
        return wire_codec.inline_tensor_to_tensor(msg, prefer_torch=True)
    except ImportError:
        return {
            "dtype": int(msg.dtype),
            "shape": [int(d) for d in msg.shape],
            "raw_bytes": bytes(msg.data),
        }


def _map_multimodal(
    mm_pb: Any,
    *,
    blob_store: BlobStore | None,
    session_id: int,
    allow_shm: bool | None = None,
    allow_cuda_ipc: bool | None = None,
) -> MappedMultimodalInput | None:
    if mm_pb.mode == pb.request_pb2.MULTIMODAL_MODE_NONE:
        return None
    io_opts = (
        wire_codec.typed_extension_to_dict(mm_pb.io_options) if mm_pb.HasField("io_options") else {}
    )
    proc_opts = (
        wire_codec.typed_extension_to_dict(mm_pb.processor_options)
        if mm_pb.HasField("processor_options")
        else {}
    )
    media_items: list[dict[str, Any]] = []
    for item in mm_pb.media:
        src_kind = item.WhichOneof("source")
        src_val: Any = None
        if src_kind == "url":
            src_val = item.url
        elif src_kind == "data":
            src_val = bytes(item.data)
        elif src_kind == "blob":
            if blob_store is None:
                raise ValueError("MediaItem.blob requires a BlobStore")
            src_val = blob_store.get_bytes(int(item.blob.blob_id), session_id=session_id)
        media_items.append(
            {
                "modality": _MODALITY_ENUM_TO_NAME.get(int(item.modality), "image"),
                "source_kind": src_kind,
                "source": src_val,
                "mime_type": item.mime_type,
                "uuid": item.uuid if item.HasField("uuid") else None,
                "placeholder_index": int(item.placeholder_index),
            }
        )

    items: list[dict[str, Any]] = []
    for it in mm_pb.items:
        items.append(
            {
                "hash": bytes(it.hash),
                "uuid": it.uuid if it.HasField("uuid") else None,
                "position": int(it.position),
                "length": int(it.length),
                "run_positions": [int(x) for x in it.run_positions],
                "run_lengths": [int(x) for x in it.run_lengths],
            }
        )

    model_inputs: dict[str, Any] = {}
    for mi in mm_pb.model_inputs:
        vkind = mi.WhichOneof("value")
        if vkind == "tensor":
            model_inputs[mi.path] = _decode_tensor_payload(
                mi.tensor,
                blob_store=blob_store,
                session_id=session_id,
                allow_shm=allow_shm,
                allow_cuda_ipc=allow_cuda_ipc,
            )
        elif vkind == "i64_list":
            model_inputs[mi.path] = [int(x) for x in mi.i64_list.values]
        elif vkind == "f64_list":
            model_inputs[mi.path] = [float(x) for x in mi.f64_list.values]

    embeddings: dict[int, Any] = {}
    for emb in mm_pb.embeddings:
        embeddings[int(emb.item_index)] = _decode_tensor_payload(
            emb.tensor,
            blob_store=blob_store,
            session_id=session_id,
            allow_shm=allow_shm,
            allow_cuda_ipc=allow_cuda_ipc,
        )

    item_metadata: dict[str, Any] | None = None
    if mm_pb.HasField("item_metadata"):
        md = mm_pb.item_metadata
        item_metadata = {
            "item_refs": [(r.modality, int(r.index)) for r in md.item_refs],
            "encoder_token_lengths": (
                [int(x) for x in md.encoder_token_lengths.values]
                if md.HasField("encoder_token_lengths")
                else None
            ),
            "output_embedding_lengths": (
                [int(x) for x in md.output_embedding_lengths.values]
                if md.HasField("output_embedding_lengths")
                else None
            ),
            "partitions": [
                {
                    "modality": p.modality,
                    "field": p.field,
                    "item_axis": int(p.item_axis) if p.HasField("item_axis") else None,
                    "item_lengths": [int(x) for x in p.item_lengths],
                }
                for p in md.partitions
            ],
        }

    return MappedMultimodalInput(
        mode=int(mm_pb.mode),
        media_items=media_items,
        io_options=io_opts,
        processor_options=proc_opts,
        items=items,
        model_inputs=model_inputs,
        embeddings=embeddings,
        item_metadata=item_metadata,
    )


def _map_disagg_params(
    req: Any,
    *,
    phase: int,
) -> tuple[Any | None, Any | None]:
    """Map Request.disagg into (DisaggregatedParams, parsed KvHandoff | None)."""
    EC = pb.common_pb2
    if phase == EC.PHASE_AGGREGATED:
        return None, None

    dp = req.disagg
    kw: dict[str, Any] = {}
    parsed_handoff = None

    if phase == EC.PHASE_CONTEXT_ONLY:
        kw["request_type"] = "context_only"
        disagg_id = (
            int(dp.request_id)
            if dp.HasField("request_id")
            else _DISAGG_REQUEST_ID_MIN
            + secrets.randbelow(_DISAGG_REQUEST_ID_LIMIT - _DISAGG_REQUEST_ID_MIN)
        )
        kw["disagg_request_id"] = disagg_id
        style_val = 1 if dp.schedule_style == EC.SCHEDULE_STYLE_GENERATION_FIRST else 0
        kw["schedule_style"] = style_val
    elif phase == EC.PHASE_GENERATION_ONLY:
        kw["request_type"] = "generation_only"
        handoff = pb.disagg_pb2.KvHandoff()
        handoff.ParseFromString(dp.handoff.handoff_bytes)
        parsed_handoff = handoff

        kw["disagg_request_id"] = (
            int(dp.request_id) if dp.HasField("request_id") else int(handoff.disagg_request_id)
        )
        if handoff.HasField("ctx_engine_request_id"):
            kw["ctx_request_id"] = int(handoff.ctx_engine_request_id)
        if handoff.HasField("ctx_dp_rank"):
            kw["ctx_dp_rank"] = int(handoff.ctx_dp_rank)
        if handoff.ctx_endpoint:
            kw["ctx_info_endpoint"] = handoff.ctx_endpoint
        if handoff.opaque_state:
            kw["opaque_state"] = bytes(handoff.opaque_state)
        if handoff.first_gen_tokens:
            kw["first_gen_tokens"] = [int(t) for t in handoff.first_gen_tokens]
        if handoff.draft_tokens:
            kw["draft_tokens"] = [int(t) for t in handoff.draft_tokens]
        if handoff.HasField("remote_tail_start"):
            kw["remote_tail_start"] = int(handoff.remote_tail_start)
        if handoff.first_gen_logprobs:
            lps = []
            for flp in handoff.first_gen_logprobs:
                entry: dict[int, dict[str, Any]] = {
                    int(flp.token_id): {
                        "logprob": float(flp.logprob),
                        "rank": int(flp.rank) if flp.rank > 0 else None,
                    }
                }
                for cand in flp.topk:
                    entry.setdefault(
                        int(cand.token_id),
                        {"logprob": float(cand.logprob), "rank": None},
                    )
                lps.append(entry)
            kw["first_gen_log_probs"] = lps
        if handoff.first_gen_logits:
            kw["first_gen_logits"] = [_decode_inline_tensor(t) for t in handoff.first_gen_logits]
        if handoff.HasField("multimodal"):
            mm_ho = handoff.multimodal
            if mm_ho.positions:
                kw["multimodal_positions"] = [int(x) for x in mm_ho.positions]
                kw["multimodal_lengths"] = [int(x) for x in mm_ho.lengths]
            if mm_ho.HasField("mrope_position_ids"):
                kw["mrope_position_ids"] = _decode_inline_tensor(mm_ho.mrope_position_ids)
            if mm_ho.HasField("mrope_position_deltas"):
                kw["mrope_position_deltas"] = _decode_inline_tensor(mm_ho.mrope_position_deltas)
        eff_style = (
            handoff.schedule_style
            if handoff.schedule_style != EC.SCHEDULE_STYLE_UNSPECIFIED
            else dp.schedule_style
        )
        if eff_style != EC.SCHEDULE_STYLE_UNSPECIFIED:
            kw["schedule_style"] = 1 if eff_style == EC.SCHEDULE_STYLE_GENERATION_FIRST else 0
        if dp.HasField("prefill_usage"):
            kw["ctx_usage"] = {
                "prompt_tokens": int(dp.prefill_usage.prompt_tokens),
                "cached_tokens": int(dp.prefill_usage.cached_tokens),
            }
        if req.HasField("queue_age_us"):
            kw["orig_elapsed_s"] = float(req.queue_age_us) / 1_000_000.0

    try:
        from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle

        valid_native = {f.name for f in dataclasses.fields(DisaggregatedParams)}
        native_kw = {k: v for k, v in kw.items() if k in valid_native}
        if "schedule_style" in native_kw and native_kw["schedule_style"] is not None:
            native_kw["schedule_style"] = DisaggScheduleStyle(native_kw["schedule_style"])
        # Convert first_gen_log_probs dicts to native Logprob when available.
        if "first_gen_log_probs" in native_kw:
            from tensorrt_llm.executor.result import Logprob

            native_kw["first_gen_log_probs"] = [
                {tid: Logprob(logprob=v["logprob"], rank=v["rank"]) for tid, v in beam_dict.items()}
                for beam_dict in native_kw["first_gen_log_probs"]
            ]
        return DisaggregatedParams(**native_kw), parsed_handoff
    except Exception:
        return MappedDisaggregatedParams(**kw), parsed_handoff


class RequestMapper:
    """Translates validated ``request_pb2.Request`` messages into engine-ready ``MappedRequest``."""

    def __init__(
        self,
        capabilities: Any,
        *,
        blob_store: BlobStore | None = None,
        lora_registry: Any | None = None,
        logits_processor_registry: Mapping[str, Callable[..., Any]] | None = None,
        negotiated_deliveries: Sequence[int] | None = None,
        allowed_kv_offload_dir: str | None = None,
    ) -> None:
        self._capabilities = capabilities
        self._blob_store = blob_store
        self._lora_registry = lora_registry
        self._logits_processor_registry = dict(logits_processor_registry or {})
        self._negotiated_deliveries = (
            {int(d) for d in negotiated_deliveries} if negotiated_deliveries is not None else None
        )
        self._allowed_kv_offload_dir = allowed_kv_offload_dir

    def map(self, req: Any, *, session_id: int = 0) -> MappedRequest:
        caps = self._capabilities
        vocab_size = int(caps.model.vocab_size) if caps.HasField("model") else 0
        max_seq_len = int(caps.model.max_seq_len) if caps.HasField("model") else 4096
        cp_size = max(1, int(caps.parallel.cp)) if caps.HasField("parallel") else 1

        prompt_tokens = [int(t) for t in req.prompt_tokens]
        encoder_tokens = (
            [int(t) for t in req.encoder_input_tokens] if req.encoder_input_tokens else None
        )

        # Effective max_tokens derivation & clamping (REQ-40 / PI-04).
        # When max_seq_len == 0 (unbounded/unspecified in capabilities), do not artificially clamp.
        derived_max = (
            max(1, max_seq_len - (len(prompt_tokens) // cp_size)) if max_seq_len > 0 else 0
        )
        stop = req.stop
        if stop.HasField("max_tokens"):
            req_max = int(stop.max_tokens)
            if derived_max > 0 and req_max > derived_max:
                effective_max_tokens = derived_max
                max_tokens_clamped = True
            else:
                effective_max_tokens = req_max
                max_tokens_clamped = False
        else:
            effective_max_tokens = derived_max if derived_max > 0 else 2048
            max_tokens_clamped = False

        end_id = int(stop.end_id)
        pad_id = int(stop.pad_id) if stop.HasField("pad_id") else end_id
        ignore_eos = bool(stop.ignore_eos)
        stop_sequences = [[int(t) for t in seq.tokens] for seq in stop.sequences]
        bad_sequences = [[int(t) for t in seq.tokens] for seq in stop.bad_sequences]

        # Sampling & beam fields (REQ-20..REQ-35).
        sp_kwargs: dict[str, Any] = {
            "max_tokens": effective_max_tokens,
            "end_id": end_id,
            "pad_id": pad_id,
            "ignore_eos": ignore_eos,
            "include_stop_str_in_output": True,  # Protocol-1: engine never strips stop tokens.
            "detokenize": False,
            "add_special_tokens": False,
        }
        if stop.HasField("min_tokens"):
            sp_kwargs["min_tokens"] = int(stop.min_tokens)
        if stop_sequences:
            single_stops = [s[0] for s in stop_sequences if len(s) == 1]
            multi_stops = [s for s in stop_sequences if len(s) > 1]
            if single_stops:
                sp_kwargs["stop_token_ids"] = single_stops
            if multi_stops:
                # Set non-None placeholder strings so SamplingParams._get_stop_words()
                # includes _stop_word_ids (it checks `if self.stop is None: return words`).
                sp_kwargs["stop"] = [""] * len(multi_stops)
                sp_kwargs["_stop_word_ids"] = multi_stops
        if bad_sequences:
            single_bads = [s[0] for s in bad_sequences if len(s) == 1]
            multi_bads = [s for s in bad_sequences if len(s) > 1]
            if single_bads:
                sp_kwargs["bad_token_ids"] = single_bads
            if multi_bads:
                sp_kwargs["bad"] = [""] * len(multi_bads)
                sp_kwargs["_bad_word_ids"] = multi_bads

        num_sequences = 1
        beam_width = 1
        num_return_beams = 1
        if req.HasField("sampling"):
            s = req.sampling
            num_sequences = int(s.num_sequences) if s.num_sequences > 0 else 1
            beam_width = int(s.beam_width) if s.beam_width > 0 else 1
            if beam_width > 1:
                num_return_beams = (
                    int(s.num_return_beams) if s.HasField("num_return_beams") else beam_width
                )
                sp_kwargs["use_beam_search"] = True
                sp_kwargs["best_of"] = beam_width
                sp_kwargs["n"] = num_return_beams
            else:
                num_return_beams = num_sequences
                sp_kwargs["use_beam_search"] = False
                sp_kwargs["n"] = num_sequences
                sp_kwargs["best_of"] = num_sequences

            if s.beam_width_array:
                sp_kwargs["beam_width_array"] = [int(x) for x in s.beam_width_array]

            for fname in (
                "temperature",
                "top_p",
                "top_p_decay",
                "top_p_min",
                "min_p",
                "repetition_penalty",
                "presence_penalty",
                "frequency_penalty",
                "length_penalty",
                "beam_search_diversity_rate",
            ):
                if s.HasField(fname):
                    sp_kwargs[fname] = float(getattr(s, fname))

            for fname in (
                "top_k",
                "top_p_reset_ids",
                "seed",
                "prompt_ignore_length",
                "no_repeat_ngram_size",
                "early_stopping",
            ):
                if s.HasField(fname):
                    sp_kwargs[fname] = int(getattr(s, fname))

            if s.logit_bias:
                emb_bias, sparse = _build_embedding_bias(s.logit_bias, vocab_size)
                sp_kwargs["embedding_bias"] = emb_bias
                sp_kwargs["logit_bias_sparse"] = sparse

            if s.logprobs_mode == pb.request_pb2.LOGPROBS_MODE_PROCESSED:
                sp_kwargs["logprobs_mode"] = "processed"
            else:
                sp_kwargs["logprobs_mode"] = "raw"

        # OutputOptions (REQ-47..REQ-51, REQ-56).
        want_logprobs: int | None = None
        want_logprob_rank = True
        want_prompt_logprobs: int | None = None
        want_context_logits = False
        want_generation_logits = False
        want_encoder_output = False
        want_routed_experts = False
        want_additional_context: list[str] = []
        want_additional_generation: list[str] = []
        want_perf = bool(caps.HasField("metrics") and caps.metrics.forced_perf)
        want_time_breakdown = False
        want_decoding_stats = False
        return_expanded_prompt = False

        if req.HasField("output"):
            out = req.output
            if out.HasField("logprobs"):
                want_logprobs = int(out.logprobs)
                sp_kwargs["logprobs"] = want_logprobs
            if out.HasField("logprob_rank"):
                want_logprob_rank = bool(out.logprob_rank)
            if out.HasField("prompt_logprobs"):
                want_prompt_logprobs = int(out.prompt_logprobs)
                sp_kwargs["prompt_logprobs"] = want_prompt_logprobs
            if out.HasField("tensors"):
                t = out.tensors
                want_context_logits = bool(t.context_logits)
                want_generation_logits = bool(t.generation_logits)
                want_encoder_output = bool(t.encoder_output)
                want_routed_experts = bool(t.routed_experts)
                want_additional_context = list(t.additional_context)
                want_additional_generation = list(t.additional_generation)
                sp_kwargs["return_context_logits"] = want_context_logits
                sp_kwargs["return_generation_logits"] = want_generation_logits
                sp_kwargs["return_encoder_output"] = want_encoder_output
                sp_kwargs["return_routed_experts"] = want_routed_experts
                add_all = want_additional_context + want_additional_generation
                if add_all:
                    sp_kwargs["additional_model_outputs"] = add_all
            if out.HasField("metrics"):
                m = out.metrics
                want_perf = want_perf or bool(m.perf)
                want_time_breakdown = bool(m.time_breakdown)
                want_decoding_stats = bool(m.decoding_stats)
            return_expanded_prompt = bool(out.return_expanded_prompt)

        if want_perf or want_time_breakdown:
            sp_kwargs["return_perf_metrics"] = True

        # GuidedDecoding (REQ-54).
        if req.HasField("guided"):
            sp_kwargs["guided_decoding"] = _try_make_guided_params(req.guided)

        # ThinkingBudget & named logits_processors (REQ-52, REQ-53).
        processors: list[Any] = []
        tb_spec: dict[str, Any] | None = None
        if req.HasField("thinking_budget"):
            tb_proc, tb_spec = _try_make_thinking_processor(req.thinking_budget)
            sp_kwargs["thinking_token_budget"] = tb_spec["budget"]
            if tb_proc is not None:
                processors.append(tb_proc)

        reg_names = list(req.logits_processors)
        if reg_names:
            sp_kwargs["apply_batched_logits_processor"] = True
            sp_kwargs["registered_logits_processors"] = reg_names
            for pname in reg_names:
                proc_fn = self._logits_processor_registry.get(pname)
                if proc_fn is not None:
                    processors.append(proc_fn)
        if processors:
            sp_kwargs["logits_processor"] = processors if len(processors) > 1 else processors[0]

        sampling_params = _try_make_native_sampling_params(**sp_kwargs)

        # LoRA (REQ-55).
        lora_request = (
            _try_make_lora_request(req.lora, lora_registry=self._lora_registry)
            if req.HasField("lora")
            else None
        )

        # Scheduling (REQ-60..REQ-65).
        priority = 0.5
        scheduling_params = None
        conversation_params = None
        if req.HasField("sched"):
            if req.sched.HasField("priority"):
                priority = float(req.sched.priority)
            scheduling_params = _try_make_scheduling_params(req.sched)
            conversation_params = _try_make_conversation_params(req.sched)

        # KV (REQ-66..REQ-68).
        cache_salt = None
        kv_retention = None
        kv_hints = None
        if req.HasField("kv"):
            if req.kv.HasField("cache_salt"):
                cache_salt = req.kv.cache_salt
            if req.kv.HasField("retention"):
                kv_retention = _try_make_kv_retention(
                    req.kv.retention,
                    allowed_kv_offload_dir=self._allowed_kv_offload_dir,
                )
            if req.kv.HasField("hints"):
                kv_hints = _decode_kv_hints(req.kv.hints)

        # TraceContext (REQ-69).
        trace_headers: dict[str, str] | None = None
        if req.HasField("trace"):
            th: dict[str, str] = {}
            if req.trace.traceparent:
                th["traceparent"] = req.trace.traceparent
            if req.trace.tracestate:
                th["tracestate"] = req.trace.tracestate
            if th:
                trace_headers = th

        # Multimodal (REQ-10..REQ-17).
        if self._negotiated_deliveries is not None:
            eff_deliveries = self._negotiated_deliveries
        elif caps.HasField("tensor"):
            eff_deliveries = {int(d) for d in caps.tensor.deliveries}
        else:
            eff_deliveries = {
                pb.common_pb2.TENSOR_DELIVERY_INLINE,
                pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
            }
        allow_shm = pb.common_pb2.TENSOR_DELIVERY_SHM in eff_deliveries
        allow_cuda_ipc = pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC in eff_deliveries
        mm_input = (
            _map_multimodal(
                req.mm,
                blob_store=self._blob_store,
                session_id=session_id,
                allow_shm=allow_shm,
                allow_cuda_ipc=allow_cuda_ipc,
            )
            if req.HasField("mm")
            else None
        )

        # Disagg (REQ-70..REQ-73).
        phase = int(req.phase)
        disagg_params, parsed_handoff = _map_disagg_params(req, phase=phase)

        # For CONTEXT_ONLY, native trtllm-engine forces 1 token (CAP-15 ctx_forces_single_token=true).
        if phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
            sampling_params.max_tokens = 1

        return MappedRequest(
            handle=int(req.handle),
            request_id=req.request_id,
            prompt_tokens=prompt_tokens,
            encoder_input_tokens=encoder_tokens,
            phase=phase,
            streaming=bool(req.streaming),
            queue_age_us=int(req.queue_age_us) if req.HasField("queue_age_us") else None,
            sampling_params=sampling_params,
            effective_max_tokens=effective_max_tokens,
            max_tokens_clamped=max_tokens_clamped,
            stop_sequences=stop_sequences,
            bad_sequences=bad_sequences,
            end_id=end_id,
            pad_id=pad_id,
            ignore_eos=ignore_eos,
            disaggregated_params=disagg_params,
            lora_request=lora_request,
            scheduling_params=scheduling_params,
            conversation_params=conversation_params,
            priority=priority,
            cache_salt=cache_salt,
            kv_cache_retention_config=kv_retention,
            kv_hints=kv_hints,
            trace_headers=trace_headers,
            multimodal_input=mm_input,
            thinking_budget_spec=tb_spec,
            registered_logits_processors=reg_names,
            want_logprobs=want_logprobs,
            want_logprob_rank=want_logprob_rank,
            want_prompt_logprobs=want_prompt_logprobs,
            want_context_logits=want_context_logits,
            want_generation_logits=want_generation_logits,
            want_encoder_output=want_encoder_output,
            want_routed_experts=want_routed_experts,
            want_additional_context=want_additional_context,
            want_additional_generation=want_additional_generation,
            want_perf=want_perf,
            want_time_breakdown=want_time_breakdown,
            want_decoding_stats=want_decoding_stats,
            return_expanded_prompt=return_expanded_prompt,
            num_sequences=num_sequences,
            beam_width=beam_width,
            num_return_beams=num_return_beams,
            parsed_handoff=parsed_handoff,
        )


def map_request(
    req: Any,
    capabilities: Any,
    *,
    blob_store: BlobStore | None = None,
    lora_registry: Any | None = None,
    session_id: int = 0,
    logits_processor_registry: Mapping[str, Callable[..., Any]] | None = None,
    negotiated_deliveries: Sequence[int] | None = None,
    allowed_kv_offload_dir: str | None = None,
) -> MappedRequest:
    """Functional shortcut for :class:`RequestMapper`."""
    return RequestMapper(
        capabilities,
        blob_store=blob_store,
        lora_registry=lora_registry,
        logits_processor_registry=logits_processor_registry,
        negotiated_deliveries=negotiated_deliveries,
        allowed_kv_offload_dir=allowed_kv_offload_dir,
    ).map(req, session_id=session_id)


__all__ = [
    "MappedConversationParams",
    "MappedDisaggregatedParams",
    "MappedGuidedDecoding",
    "MappedKvRetentionConfig",
    "MappedLoraRequest",
    "MappedMultimodalInput",
    "MappedRequest",
    "MappedSamplingParams",
    "MappedSchedulingParams",
    "RequestMapper",
    "map_request",
]
