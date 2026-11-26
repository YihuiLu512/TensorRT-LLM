# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disaggregated handoff conversion between serve_engine.v1 KvHandoff and native 18 HTTP fields.

Follows DA-1 and DA-2 (2026-11-26):
- Orchestrator HTTP protocol (`openai_protocol.DisaggregatedParams`, 18 fields) is unchanged.
- Context worker frontend unpacks `SignedHandoff` (unsigned or signed) -> native DisaggregatedParams
  (all 18 native fields including first_gen_tokens, first_gen_log_probs, first_gen_logits,
  ctx_request_id, opaque_state/encoded_opaque_state, draft_tokens, disagg_request_id, ctx_dp_rank,
  ctx_info_endpoint, schedule_style, ctx_usage, remote_tail_start, multimodal_positions/lengths,
  plus mRoPE / expanded_prompt_tokens / engine_state metadata compatibility).
- Generation worker frontend packs native DisaggregatedParams -> `Request.phase` + `DisaggParams`
  containing an unsigned `SignedHandoff(KvHandoff)` (DA-2: engine integrity = NONE, orchestrator
  HTTP header signature stays intact).
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import enum
from collections.abc import Mapping
from typing import Any

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec

from .blobs import decode_tensor_raw, encode_tensor_raw
from .errors import make_logprob

__all__ = [
    "ClientDisaggregatedParams",
    "ClientScheduleStyle",
    "disaggregated_params_to_proto",
    "proto_schedule_style_to_native",
    "native_schedule_style_to_proto",
    "signed_handoff_to_disaggregated_params",
    "signed_handoff_to_http_dict",
]

_ENGINE_STATE_ATTR_KEY = "_serve_engine_state_b64"


class ClientScheduleStyle(enum.IntEnum):
    """Fallback matching tensorrt_llm.disaggregated_params.DisaggScheduleStyle."""

    CONTEXT_FIRST = 0
    GENERATION_FIRST = 1


@dataclasses.dataclass(slots=True, kw_only=True)
class ClientDisaggregatedParams:
    """Native-compatible DisaggregatedParams container that does not require C++ bindings.

    Covers all 18 native HTTP/LLM fields plus optional mRoPE / expanded_prompt / engine_state fields.
    """

    request_type: str | None = None
    first_gen_tokens: list[int] | None = None
    first_gen_log_probs: list[Any] | None = None
    first_gen_logits: list[Any] | None = None
    ctx_request_id: int | None = None
    opaque_state: bytes | None = None
    encoded_opaque_state: str | None = None
    draft_tokens: list[int] | None = None
    disagg_request_id: int | None = None
    ctx_dp_rank: int | None = None
    ctx_info_endpoint: str | None = None
    schedule_style: Any = None
    ctx_usage: dict[str, Any] | None = None
    remote_tail_start: int | None = None
    multimodal_positions: list[int] | None = None
    multimodal_lengths: list[int] | None = None
    orig_elapsed_s: float | None = None
    # Extra handoff data preserved when present
    mrope_position_ids: Any = None
    mrope_position_deltas: Any = None
    expanded_prompt_tokens: list[int] | None = None
    engine_state: bytes | None = None
    openengine_handoff_attributes: str | None = None
    return_prompt_token_ids_b64: bool = False
    resolved_thinking: bool | None = None


def _get_native_schedule_style_cls() -> Any:
    try:
        from tensorrt_llm.disaggregated_params import DisaggScheduleStyle

        return DisaggScheduleStyle
    except Exception:
        return ClientScheduleStyle


def _make_disagg_params(**kwargs: Any) -> Any:
    """Create native LLM DisaggregatedParams if importable, otherwise ClientDisaggregatedParams.

    Any extra fields not in native DisaggregatedParams (e.g. engine_state, mrope_position_ids,
    expanded_prompt_tokens) are kept on a lightweight subclass or ClientDisaggregatedParams.
    """
    extra_keys = (
        "encoded_opaque_state",
        "mrope_position_ids",
        "mrope_position_deltas",
        "expanded_prompt_tokens",
        "engine_state",
        "openengine_handoff_attributes",
        "return_prompt_token_ids_b64",
        "resolved_thinking",
    )
    extra = {k: kwargs.pop(k, None) for k in extra_keys if k in kwargs}
    try:
        from tensorrt_llm.disaggregated_params import DisaggregatedParams as NativeDisaggParams

        @dataclasses.dataclass(slots=True, kw_only=True)
        class _ExtendedDisaggregatedParams(NativeDisaggParams):
            mrope_position_ids: Any = None
            mrope_position_deltas: Any = None
            expanded_prompt_tokens: list[int] | None = None
            engine_state: bytes | None = None
            openengine_handoff_attributes: str | None = None

        native_valid = {f.name for f in dataclasses.fields(NativeDisaggParams)}
        init_kw = {k: v for k, v in kwargs.items() if k in native_valid}
        for ext_k in (
            "mrope_position_ids",
            "mrope_position_deltas",
            "expanded_prompt_tokens",
            "engine_state",
            "openengine_handoff_attributes",
        ):
            if ext_k in extra and extra[ext_k] is not None:
                init_kw[ext_k] = extra[ext_k]
        return _ExtendedDisaggregatedParams(**init_kw)
    except Exception:
        all_kw = {**kwargs, **{k: v for k, v in extra.items() if v is not None}}
        if "opaque_state" in all_kw and all_kw["opaque_state"] is not None:
            all_kw.setdefault(
                "encoded_opaque_state",
                base64.b64encode(all_kw["opaque_state"]).decode("ascii"),
            )
        return ClientDisaggregatedParams(**all_kw)


def proto_schedule_style_to_native(style: int) -> Any | None:
    cls = _get_native_schedule_style_cls()
    if style == pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST:
        return cls.CONTEXT_FIRST
    if style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST:
        return cls.GENERATION_FIRST
    return None


def native_schedule_style_to_proto(style: Any) -> int:
    if style is None:
        return pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED
    if isinstance(style, str):
        low = style.strip().lower().replace("-", "_")
        if low in ("context_first", "0"):
            return pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
        if low in ("generation_first", "1"):
            return pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
        raise ValueError(f"Unknown schedule_style: {style!r}")
    val = int(style)
    if val == 0:
        return pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
    if val == 1:
        return pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
    raise ValueError(f"Unknown schedule_style integer: {style!r}")


# ============================================================================
# First-gen logprobs & logits conversion
# ============================================================================


def _proto_first_gen_logprobs_to_native(entries: Any) -> list[Any] | None:
    """Convert repeated disagg_pb2.FirstTokenLogprob -> native list[dict[int, Logprob]]."""
    if not entries:
        return None
    out: list[dict[int, Any]] = []
    for entry in entries:
        pos: dict[int, Any] = {}
        tid = int(entry.token_id)
        rank = int(entry.rank) if entry.rank > 0 else None
        pos[tid] = make_logprob(float(entry.logprob), rank=rank)
        for idx, cand in enumerate(entry.topk, start=1):
            ctid = int(cand.token_id)
            if ctid not in pos:
                pos[ctid] = make_logprob(float(cand.logprob), rank=idx)
        out.append(pos)
    return out


def _native_first_gen_logprobs_to_proto(
    first_gen_log_probs: Any,
    first_gen_tokens: list[int] | None,
) -> list[Any]:
    """Convert native first_gen_log_probs into repeated disagg_pb2.FirstTokenLogprob."""
    if not first_gen_log_probs:
        return []
    result: list[Any] = []
    tokens = first_gen_tokens or []
    for i, pos in enumerate(first_gen_log_probs):
        fallback_tid = int(tokens[i]) if i < len(tokens) else 0
        if isinstance(pos, (int, float)) and not isinstance(pos, bool):
            result.append(
                pb.disagg_pb2.FirstTokenLogprob(
                    token_id=fallback_tid,
                    logprob=float(pos),
                    rank=0,
                )
            )
            continue
        if isinstance(pos, Mapping):
            # Dict[int, Logprob] or Dict[str, dict]
            items = list(pos.items())
            if not items:
                continue
            # Prefer matching first_gen_tokens[i] as the sampled token; else first entry.
            sampled_tid = fallback_tid if fallback_tid in pos else int(items[0][0])
            sampled_obj = pos.get(sampled_tid, items[0][1])
            sampled_lp = (
                float(sampled_obj["logprob"])
                if isinstance(sampled_obj, Mapping)
                else float(getattr(sampled_obj, "logprob", sampled_obj))
            )
            sampled_rank_raw = (
                sampled_obj.get("rank")
                if isinstance(sampled_obj, Mapping)
                else getattr(sampled_obj, "rank", None)
            )
            sampled_rank = int(sampled_rank_raw) if sampled_rank_raw is not None else 0
            topk = []
            for k, v in items:
                ctid = int(k)
                clp = (
                    float(v["logprob"])
                    if isinstance(v, Mapping)
                    else float(getattr(v, "logprob", v))
                )
                topk.append(pb.disagg_pb2.TopLogprob(token_id=ctid, logprob=clp))
            topk.sort(key=lambda x: x.logprob, reverse=True)
            result.append(
                pb.disagg_pb2.FirstTokenLogprob(
                    token_id=int(sampled_tid),
                    logprob=sampled_lp,
                    rank=sampled_rank,
                    topk=topk,
                )
            )
            continue
        if isinstance(pos, (list, tuple)):
            # HTTP JSON serialized form: [{"token_id": ..., "logprob": ..., "rank": ...}, ...]
            if not pos:
                continue
            by_tid: dict[int, tuple[float, int]] = {}
            first_tid: int | None = None
            for item in pos:
                if isinstance(item, Mapping):
                    ctid = int(item["token_id"])
                    clp = float(item["logprob"])
                    crank = int(item["rank"]) if item.get("rank") is not None else 0
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    ctid = int(item[0])
                    clp = float(item[1])
                    crank = int(item[2]) if len(item) >= 3 and item[2] is not None else 0
                else:
                    raise ValueError(f"Invalid first_gen_log_probs candidate: {item!r}")
                if first_tid is None:
                    first_tid = ctid
                by_tid[ctid] = (clp, crank)
            sampled_tid = fallback_tid if fallback_tid in by_tid else int(first_tid or 0)
            sampled_lp, sampled_rank = by_tid[sampled_tid]
            topk = [
                pb.disagg_pb2.TopLogprob(token_id=ctid, logprob=clp)
                for ctid, (clp, _) in sorted(by_tid.items(), key=lambda kv: kv[1][0], reverse=True)
            ]
            result.append(
                pb.disagg_pb2.FirstTokenLogprob(
                    token_id=sampled_tid,
                    logprob=sampled_lp,
                    rank=sampled_rank,
                    topk=topk,
                )
            )
            continue
        raise ValueError(f"Unsupported first_gen_log_probs[{i}] type: {type(pos).__name__}")
    return result


def _proto_inline_tensor_to_native(inline: Any) -> Any:
    return decode_tensor_raw(inline.dtype, list(inline.shape), inline.data, prefer_torch=True)


def _native_tensor_to_inline_proto(tensor: Any) -> Any:
    dt, shape, raw = encode_tensor_raw(tensor)
    return pb.common_pb2.InlineTensor(dtype=dt, shape=shape, data=raw)


# ============================================================================
# Context direction: SignedHandoff -> Native DisaggregatedParams
# ============================================================================


def signed_handoff_to_disaggregated_params(
    signed_handoff: Any,
    fallback_request_id: int | None = None,
    *,
    prefill_usage: Any | None = None,
    verify_keys: dict[str, bytes] | None = None,
    require_signature: bool = False,
) -> Any:
    """Unpack SignedHandoff -> native DisaggregatedParams (18 fields, DA-1 / DA-2).

    Compatible with unsigned envelopes (trtllm-engine DA-2: mac=b"") and signed envelopes
    (custom engines when verify_keys are provided).
    """
    if verify_keys is not None or require_signature:
        kv = wire_codec.verify_and_unpack_handoff(
            signed_handoff,
            verify_keys,
            require_signature=require_signature,
        )
    else:
        # Unpack without verifying MAC when integrity scheme is NONE (DA-2).
        kv = pb.disagg_pb2.KvHandoff()
        kv.ParseFromString(signed_handoff.handoff_bytes)

    disagg_req_id: int | None = (
        int(kv.disagg_request_id) if kv.disagg_request_id else fallback_request_id
    )
    ctx_req_id: int | None = (
        int(kv.ctx_engine_request_id)
        if kv.HasField("ctx_engine_request_id")
        else (disagg_req_id if disagg_req_id is not None else fallback_request_id)
    )
    ctx_dp_rank: int | None = int(kv.ctx_dp_rank) if kv.HasField("ctx_dp_rank") else None
    ctx_endpoint: str | None = kv.ctx_endpoint if kv.ctx_endpoint else None
    opaque_state: bytes | None = bytes(kv.opaque_state) if kv.opaque_state else None
    first_gen_tokens: list[int] | None = (
        [int(t) for t in kv.first_gen_tokens] if kv.first_gen_tokens else None
    )
    draft_tokens: list[int] | None = [int(t) for t in kv.draft_tokens] if kv.draft_tokens else None
    first_gen_log_probs = _proto_first_gen_logprobs_to_native(kv.first_gen_logprobs)
    first_gen_logits = (
        [_proto_inline_tensor_to_native(t) for t in kv.first_gen_logits]
        if kv.first_gen_logits
        else None
    )
    schedule_style = proto_schedule_style_to_native(kv.schedule_style)
    remote_tail_start: int | None = (
        int(kv.remote_tail_start) if kv.HasField("remote_tail_start") else None
    )

    mm_positions: list[int] | None = None
    mm_lengths: list[int] | None = None
    mrope_ids: Any = None
    mrope_deltas: Any = None
    if kv.HasField("multimodal"):
        mm = kv.multimodal
        if mm.positions or mm.lengths:
            mm_positions = [int(p) for p in mm.positions]
            mm_lengths = [int(length) for length in mm.lengths]
        if mm.HasField("mrope_position_ids") and mm.mrope_position_ids.data:
            mrope_ids = _proto_inline_tensor_to_native(mm.mrope_position_ids)
        if mm.HasField("mrope_position_deltas") and mm.mrope_position_deltas.data:
            mrope_deltas = _proto_inline_tensor_to_native(mm.mrope_position_deltas)

    expanded_prompt_tokens: list[int] | None = None
    if kv.HasField("expanded_prompt_tokens") and kv.expanded_prompt_tokens.tokens:
        expanded_prompt_tokens = [int(t) for t in kv.expanded_prompt_tokens.tokens]

    ctx_usage: dict[str, Any] | None = None
    if prefill_usage is not None and (prefill_usage.prompt_tokens or prefill_usage.cached_tokens):
        ctx_usage = {
            "prompt_tokens": int(prefill_usage.prompt_tokens),
            "completion_tokens": 0,
            "total_tokens": int(prefill_usage.prompt_tokens),
            "prompt_tokens_details": {
                "cached_tokens": int(prefill_usage.cached_tokens),
            },
        }

    engine_state: bytes | None = bytes(kv.engine_state) if kv.engine_state else None
    extra_attrs: str | None = None
    if engine_state is not None:
        import json

        extra_attrs = json.dumps(
            {_ENGINE_STATE_ATTR_KEY: base64.b64encode(engine_state).decode("ascii")},
            separators=(",", ":"),
        )

    return _make_disagg_params(
        request_type="context_only",
        first_gen_tokens=first_gen_tokens,
        first_gen_log_probs=first_gen_log_probs,
        first_gen_logits=first_gen_logits,
        ctx_request_id=ctx_req_id,
        opaque_state=opaque_state,
        draft_tokens=draft_tokens,
        disagg_request_id=disagg_req_id,
        ctx_dp_rank=ctx_dp_rank,
        ctx_info_endpoint=ctx_endpoint,
        schedule_style=schedule_style,
        ctx_usage=ctx_usage,
        remote_tail_start=remote_tail_start,
        multimodal_positions=mm_positions,
        multimodal_lengths=mm_lengths,
        mrope_position_ids=mrope_ids,
        mrope_position_deltas=mrope_deltas,
        expanded_prompt_tokens=expanded_prompt_tokens,
        engine_state=engine_state,
        openengine_handoff_attributes=extra_attrs,
    )


def signed_handoff_to_http_dict(
    signed_handoff: Any,
    fallback_request_id: int | None = None,
    *,
    prefill_usage: Any | None = None,
) -> dict[str, Any]:
    """Serialize unpacked SignedHandoff directly to the native 18-field HTTP JSON dict."""
    params = signed_handoff_to_disaggregated_params(
        signed_handoff,
        fallback_request_id=fallback_request_id,
        prefill_usage=prefill_usage,
    )
    encoded_opaque = None
    if params.opaque_state is not None:
        encoded_opaque = base64.b64encode(params.opaque_state).decode("ascii")
    elif getattr(params, "encoded_opaque_state", None) is not None:
        encoded_opaque = params.encoded_opaque_state

    serialized_logprobs = None
    if params.first_gen_log_probs is not None:
        serialized_logprobs = []
        for pos in params.first_gen_log_probs:
            if isinstance(pos, Mapping):
                serialized_logprobs.append(
                    [
                        {
                            "token_id": int(tid),
                            "logprob": float(getattr(lp, "logprob", lp)),
                            "rank": getattr(lp, "rank", None),
                        }
                        for tid, lp in pos.items()
                    ]
                )
            else:
                serialized_logprobs.append(float(pos))

    serialized_logits = None
    if params.first_gen_logits is not None:
        serialized_logits = []
        for tensor in params.first_gen_logits:
            dt, shape, raw = encode_tensor_raw(tensor)
            dtype_name = wire_codec.DTYPE_INFO[dt][0]
            serialized_logits.append(
                {
                    "data": base64.b64encode(raw).decode("ascii"),
                    "shape": shape,
                    "dtype": dtype_name,
                }
            )

    style = params.schedule_style
    out: dict[str, Any] = {
        "request_type": params.request_type or "context_only",
        "first_gen_tokens": params.first_gen_tokens,
        "first_gen_log_probs": serialized_logprobs,
        "first_gen_logits": serialized_logits,
        "ctx_request_id": params.ctx_request_id,
        "encoded_opaque_state": encoded_opaque,
        "draft_tokens": params.draft_tokens,
        "disagg_request_id": params.disagg_request_id,
        "ctx_dp_rank": params.ctx_dp_rank,
        "ctx_info_endpoint": params.ctx_info_endpoint,
        "schedule_style": int(style) if style is not None else None,
        "ctx_usage": params.ctx_usage,
        "remote_tail_start": params.remote_tail_start,
        "multimodal_positions": params.multimodal_positions,
        "multimodal_lengths": params.multimodal_lengths,
    }
    if getattr(params, "openengine_handoff_attributes", None) is not None:
        out["openengine_handoff_attributes"] = params.openengine_handoff_attributes
    return out


# ============================================================================
# Generation / Context direction: Native DisaggregatedParams -> Request.phase + DisaggParams
# ============================================================================


def _extract_opaque_bytes(disagg_params: Any) -> bytes:
    raw = getattr(disagg_params, "opaque_state", None)
    if raw is not None:
        return bytes(raw)
    encoded = getattr(disagg_params, "encoded_opaque_state", None)
    if encoded:
        try:
            return base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError(
                f"disaggregated_params.encoded_opaque_state is not valid base64: {exc}"
            ) from None
    return b""


def _extract_engine_state(disagg_params: Any, extra_attrs_json: str | None = None) -> bytes:
    raw = getattr(disagg_params, "engine_state", None)
    if raw:
        return bytes(raw)
    attrs_str = extra_attrs_json or getattr(disagg_params, "openengine_handoff_attributes", None)
    if attrs_str:
        import json

        try:
            parsed = json.loads(attrs_str)
        except Exception:
            parsed = None
        if isinstance(parsed, Mapping) and isinstance(parsed.get(_ENGINE_STATE_ATTR_KEY), str):
            try:
                return base64.b64decode(parsed[_ENGINE_STATE_ATTR_KEY], validate=True)
            except binascii.Error as exc:
                raise ValueError(f"Invalid base64 {_ENGINE_STATE_ATTR_KEY}: {exc}") from None
    return b""


def _extract_prefill_usage(ctx_usage: Any) -> Any | None:
    if ctx_usage is None:
        return None
    if hasattr(ctx_usage, "model_dump"):
        data = ctx_usage.model_dump()
    elif isinstance(ctx_usage, Mapping):
        data = dict(ctx_usage)
    else:
        return None
    prompt_tokens = int(data.get("prompt_tokens") or 0)
    cached_tokens = int(data.get("cached_tokens") or 0)
    details = data.get("prompt_tokens_details")
    if isinstance(details, Mapping) and details.get("cached_tokens") is not None:
        cached_tokens = int(details["cached_tokens"])
    if prompt_tokens == 0 and cached_tokens == 0:
        return None
    return pb.common_pb2.PrefillUsage(
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
    )


def disaggregated_params_to_proto(
    disagg_params: Any | None,
    server_role: Any | None = None,
    *,
    transfer_backend: str = "",
    ctx_instance_id: str = "",
    extra_handoff_attributes: str | None = None,
) -> tuple[int, Any | None]:
    """Convert native DisaggregatedParams (LLM or HTTP) to (Request.phase, request_pb2.DisaggParams | None).

    Per DA-1 / DA-2:
    - AGGREGATED / context_and_generation -> (PHASE_AGGREGATED, None)
    - CONTEXT_ONLY -> (PHASE_CONTEXT_ONLY, DisaggParams(request_id, schedule_style))
      (schedule_style defaults to CONTEXT_FIRST if unspecified per DG-35 rule)
    - GENERATION_ONLY -> (PHASE_GENERATION_ONLY, DisaggParams(request_id, schedule_style,
      SignedHandoff(KvHandoff, mac=b"", key_id=""), prefill_usage))
    """
    if disagg_params is None:
        return pb.common_pb2.PHASE_AGGREGATED, None

    req_type = getattr(disagg_params, "request_type", None)
    if req_type is None and server_role is not None:
        role_name = getattr(server_role, "name", str(server_role)).upper()
        if role_name == "CONTEXT":
            req_type = "context_only"
        elif role_name == "GENERATION":
            req_type = "generation_only"
        else:
            req_type = "context_and_generation"
    req_type_norm = (req_type or "context_and_generation").lower()

    if req_type_norm == "context_and_generation":
        return pb.common_pb2.PHASE_AGGREGATED, None

    disagg_id = getattr(disagg_params, "disagg_request_id", None)
    ctx_req_id = getattr(disagg_params, "ctx_request_id", None)
    effective_id = disagg_id if disagg_id is not None else ctx_req_id

    raw_style = getattr(disagg_params, "schedule_style", None)
    proto_style = native_schedule_style_to_proto(raw_style)

    if req_type_norm == "context_only":
        # DG-35: CONTEXT_ONLY must carry an explicit ScheduleStyle (never UNSPECIFIED).
        if proto_style == pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED:
            proto_style = pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
        dp = pb.request_pb2.DisaggParams(schedule_style=proto_style)
        if effective_id is not None:
            dp.request_id = int(effective_id)
        return pb.common_pb2.PHASE_CONTEXT_ONLY, dp

    if req_type_norm != "generation_only":
        raise ValueError(
            f"Unknown disaggregated_params.request_type={req_type!r}; "
            "expected 'context_only', 'generation_only', or 'context_and_generation'"
        )

    if proto_style == pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED:
        proto_style = pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST

    # Assemble KvHandoff from native 18 fields (DA-1).
    kv = pb.disagg_pb2.KvHandoff(
        schedule_style=proto_style,
    )
    if effective_id is not None:
        kv.disagg_request_id = int(effective_id)
    if ctx_instance_id:
        kv.ctx_instance_id = ctx_instance_id
    if ctx_req_id is not None:
        kv.ctx_engine_request_id = int(ctx_req_id)
    ctx_dp_rank = getattr(disagg_params, "ctx_dp_rank", None)
    if ctx_dp_rank is not None:
        kv.ctx_dp_rank = int(ctx_dp_rank)
    ctx_endpoint = getattr(disagg_params, "ctx_info_endpoint", None)
    if ctx_endpoint:
        kv.ctx_endpoint = str(ctx_endpoint)
    if transfer_backend:
        kv.transfer_backend = transfer_backend
    opaque = _extract_opaque_bytes(disagg_params)
    if opaque:
        kv.opaque_state = opaque

    first_gen_tokens = getattr(disagg_params, "first_gen_tokens", None)
    if first_gen_tokens:
        kv.first_gen_tokens.extend(int(t) for t in first_gen_tokens)

    first_gen_log_probs = getattr(disagg_params, "first_gen_log_probs", None)
    if first_gen_log_probs:
        kv.first_gen_logprobs.extend(
            _native_first_gen_logprobs_to_proto(first_gen_log_probs, first_gen_tokens)
        )

    first_gen_logits = getattr(disagg_params, "first_gen_logits", None)
    if first_gen_logits:
        for tensor in first_gen_logits:
            kv.first_gen_logits.append(_native_tensor_to_inline_proto(tensor))

    draft_tokens = getattr(disagg_params, "draft_tokens", None)
    if draft_tokens:
        kv.draft_tokens.extend(int(t) for t in draft_tokens)

    remote_tail_start = getattr(disagg_params, "remote_tail_start", None)
    if remote_tail_start is not None:
        kv.remote_tail_start = int(remote_tail_start)

    mm_positions = getattr(disagg_params, "multimodal_positions", None)
    mm_lengths = getattr(disagg_params, "multimodal_lengths", None)
    mrope_ids = getattr(disagg_params, "mrope_position_ids", None)
    mrope_deltas = getattr(disagg_params, "mrope_position_deltas", None)
    if (
        mm_positions is not None
        or mm_lengths is not None
        or mrope_ids is not None
        or mrope_deltas is not None
    ):
        mm_ho = pb.disagg_pb2.MultimodalHandoff()
        if mm_positions is not None:
            mm_ho.positions.extend(int(p) for p in mm_positions)
        if mm_lengths is not None:
            mm_ho.lengths.extend(int(length) for length in mm_lengths)
        if mrope_ids is not None:
            mm_ho.mrope_position_ids.CopyFrom(_native_tensor_to_inline_proto(mrope_ids))
        if mrope_deltas is not None:
            mm_ho.mrope_position_deltas.CopyFrom(_native_tensor_to_inline_proto(mrope_deltas))
        kv.multimodal.CopyFrom(mm_ho)

    expanded_prompt = getattr(disagg_params, "expanded_prompt_tokens", None)
    if expanded_prompt:
        kv.expanded_prompt_tokens.tokens.extend(int(t) for t in expanded_prompt)

    engine_state = _extract_engine_state(disagg_params, extra_handoff_attributes)
    if engine_state:
        kv.engine_state = engine_state

    # DA-2: wrap in unsigned SignedHandoff (mac=b"", key_id="")
    signed = wire_codec.sign_handoff(kv, key=None, key_id="")

    dp = pb.request_pb2.DisaggParams(
        schedule_style=proto_style,
        handoff=signed,
    )
    if effective_id is not None:
        dp.request_id = int(effective_id)
    prefill_usage = _extract_prefill_usage(getattr(disagg_params, "ctx_usage", None))
    if prefill_usage is not None:
        dp.prefill_usage.CopyFrom(prefill_usage)

    return pb.common_pb2.PHASE_GENERATION_ONLY, dp
