# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime bridge connecting executor to trtllm.serve_engine.v1 (v1.1) over ZMQ.

Connects executor/{proxy,worker,base_worker,postproc_worker,result}.py via zero-pickle HMAC frames.

Enabled via `TLLM_SERVE_ENGINE_ZMQ=strict|auto` (default `off`).
When enabled:
  - Proxy._send_request encodes GenerationRequest / CancellingRequest directly into
    serve_engine.v1 ClientMessage raw HMAC frames (magic=0x53, zero pickle.dumps).
  - Rank0 worker_main receives raw frames directly via ZeroMqQueue.get_raw_or_obj(),
    reconstructs real GenerationRequest / CancellingRequest objects via decode_submit_batch()
    and feeds BaseWorker.submit() / abort_request() unchanged.
  - Rank0 AwaitResponseHelper.handle_for_ipc_batched encodes LlmResponse batches into
    columnar output_pb2.Frame raw HMAC frames (zero pickle.dumps) and pushes them to each
    frontend lane.
  - Proxy.dispatch_result_task receives raw Frame HMAC frames, decodes them into
    GenerationResult-compatible ZmqStepResponse objects (zero pickle.loads), and notifies
    the GenerationResult queues.
  - Global process-wide stats are tracked and optionally dumped to the file specified by
    `TLLM_SERVE_ENGINE_ZMQ_STATS_PATH` so GPU E2E tests can strictly verify
    `proto_frames_sent > 0`, `proto_frames_recv > 0`, and `pickle_fallbacks == 0`.
"""

from __future__ import annotations

import atexit
import datetime
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec as wc

from .codec import (
    DecodedRequest,
    decode_cancel_batch,
    decode_step_frame,
    decode_submit_batch,
    encode_cancel_batch,
    encode_generation_requests,
    encode_step_responses,
    materialize_embedding_bias,
)
from .transport import (
    ChannelTag,
    StrictProtoWireError,
    WireStats,
    get_zmq_wire_mode,
    pack_raw_frame,
    unpack_raw_frame,
)

logger = logging.getLogger(__name__)

_PROFILE_SUB_TAG_START = 1
_PROFILE_SUB_TAG_STOP = 2

STATS_PATH_ENV = "TLLM_SERVE_ENGINE_ZMQ_STATS_PATH"

_GLOBAL_LOCK = threading.Lock()
_GLOBAL_STATS = WireStats()
_PROXY_CONSUMED_SEQ: dict[int, int] = {}
_WORKER_FRAME_SEQ: dict[int, int] = {}
_WORKER_ITER_COUNTER = 0
_DUMP_REGISTERED = False


def zmq_wire_enabled() -> bool:
    """Return True when TLLM_SERVE_ENGINE_ZMQ is 'auto' or 'strict'."""
    return get_zmq_wire_mode() != "off"


def zmq_wire_strict() -> bool:
    """Return True when TLLM_SERVE_ENGINE_ZMQ is 'strict'."""
    return get_zmq_wire_mode() == "strict"


def get_global_wire_stats() -> dict[str, int]:
    with _GLOBAL_LOCK:
        return _GLOBAL_STATS.as_dict()


def reset_global_wire_stats() -> None:
    with _GLOBAL_LOCK:
        _GLOBAL_STATS.proto_frames_sent = 0
        _GLOBAL_STATS.proto_frames_recv = 0
        _GLOBAL_STATS.control_frames_sent = 0
        _GLOBAL_STATS.control_frames_recv = 0
        _GLOBAL_STATS.pickle_fallbacks = 0


def _bump_stat(field: str, delta: int = 1) -> None:
    global _DUMP_REGISTERED
    with _GLOBAL_LOCK:
        setattr(_GLOBAL_STATS, field, getattr(_GLOBAL_STATS, field) + delta)
        if not _DUMP_REGISTERED and os.environ.get(STATS_PATH_ENV):
            _DUMP_REGISTERED = True
            atexit.register(dump_wire_stats_if_configured)


def dump_wire_stats_if_configured() -> None:
    """Append this process's wire stats JSON line to TLLM_SERVE_ENGINE_ZMQ_STATS_PATH if set."""
    target = os.environ.get(STATS_PATH_ENV)
    if not target:
        return
    try:
        stats = get_global_wire_stats()
        stats["pid"] = os.getpid()
        stats["mode"] = get_zmq_wire_mode()
        p = Path(target)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(stats) + "\n")
    except Exception:
        pass


def send_raw_proto(
    queue_obj: Any,
    channel_tag: ChannelTag,
    sub_tag: int,
    msg: Any,
    *,
    strict: bool | None = None,
    request_sender: Any = None,
) -> int:
    """Serialize `msg` into a binary HMAC frame and send via ZeroMqQueue/FusedIpcQueue without pickle.

    Returns encoded byte length, or 0 when ``strict`` is False and the queue lacks an ``hmac_key``
    (allowing ``auto`` mode to fall back gracefully).
    """
    zmq_q = getattr(queue_obj, "queue", queue_obj)
    zmq_q.setup_lazily()
    hmac_key = zmq_q.hmac_key
    eff_strict = zmq_wire_strict() if strict is None else bool(strict)
    if not hmac_key:
        if eff_strict:
            raise StrictProtoWireError(
                "ZeroMqQueue has no hmac_key for raw serve_engine proto frame"
            )
        return 0
    payload = msg.SerializeToString() if hasattr(msg, "SerializeToString") else bytes(msg)
    raw = pack_raw_frame(channel_tag, sub_tag, payload, hmac_key)
    if request_sender is not None and hasattr(request_sender, "send_raw"):
        request_sender.send_raw(raw)
    else:
        zmq_q._send_data(raw)
    if channel_tag in (ChannelTag.CONTROL_REQUEST, ChannelTag.CONTROL_RESPONSE):
        _bump_stat("control_frames_sent")
    else:
        _bump_stat("proto_frames_sent")
    return len(raw)


def send_shutdown_sentinel(queue_obj: Any, sub_tag: int = 0) -> None:
    """Send a zero-pickle SHUTDOWN_SENTINEL raw HMAC frame."""
    zmq_q = getattr(queue_obj, "queue", queue_obj)
    zmq_q.setup_lazily()
    hmac_key = zmq_q.hmac_key
    if not hmac_key:
        if zmq_wire_strict():
            raise StrictProtoWireError("ZeroMqQueue has no hmac_key for shutdown sentinel")
        queue_obj.put_noblock(None, retry=4)
        return
    raw = pack_raw_frame(ChannelTag.SHUTDOWN_SENTINEL, sub_tag, b"", hmac_key)
    zmq_q._send_data(raw)
    _bump_stat("proto_frames_sent")


def _build_native_sampling_params(dreq: DecodedRequest) -> Any:
    """Reconstruct tensorrt_llm.sampling_params.SamplingParams from DecodedRequest."""
    from tensorrt_llm.sampling_params import GuidedDecodingParams, SamplingParams

    sp_kwargs: dict[str, Any] = {}
    s = dreq.sampling
    st = dreq.stop
    out = dreq.output

    # Sampling fields
    mapping_fields = (
        ("num_sequences", "n"),
        ("beam_width", "best_of"),
        ("temperature", "temperature"),
        ("top_k", "top_k"),
        ("top_p", "top_p"),
        ("top_p_decay", "top_p_decay"),
        ("top_p_min", "top_p_min"),
        ("top_p_reset_ids", "top_p_reset_ids"),
        ("min_p", "min_p"),
        ("seed", "seed"),
        ("repetition_penalty", "repetition_penalty"),
        ("presence_penalty", "presence_penalty"),
        ("frequency_penalty", "frequency_penalty"),
        ("prompt_ignore_length", "prompt_ignore_length"),
        ("no_repeat_ngram_size", "no_repeat_ngram_size"),
        ("length_penalty", "length_penalty"),
        ("early_stopping", "early_stopping"),
        ("beam_search_diversity_rate", "beam_search_diversity_rate"),
    )
    for src_k, dst_k in mapping_fields:
        val = s.get(src_k)
        if val is not None:
            sp_kwargs[dst_k] = val

    bw = s.get("beam_width")
    nseq = s.get("num_sequences")
    if bw is not None and bw > 1:
        sp_kwargs["use_beam_search"] = True
        sp_kwargs["best_of"] = bw
        sp_kwargs["n"] = s.get("num_return_beams") or bw
    elif nseq is not None:
        sp_kwargs["n"] = nseq
        sp_kwargs["best_of"] = nseq
    else:
        sp_kwargs.pop("best_of", None)

    if s.get("beam_width_array"):
        sp_kwargs["beam_width_array"] = list(s["beam_width_array"])

    if s.get("logit_bias"):
        # Pass sparse dict/list; materialized to embedding_bias tensor on worker if vocab_size known
        sp_kwargs["_serve_engine_logit_bias"] = list(s["logit_bias"])

    # Stop fields
    if st.get("max_tokens") is not None:
        sp_kwargs["max_tokens"] = st["max_tokens"]
    else:
        # Preserve unset max_tokens=None instead of falling back to SamplingParams default (32).
        sp_kwargs["max_tokens"] = None
    if st.get("min_tokens") is not None:
        sp_kwargs["min_tokens"] = st["min_tokens"]
    if st.get("end_id") is not None:
        sp_kwargs["end_id"] = st["end_id"]
    if st.get("pad_id") is not None:
        sp_kwargs["pad_id"] = st["pad_id"]
    if st.get("ignore_eos"):
        sp_kwargs["ignore_eos"] = True
    if st.get("sequences"):
        single_ids = [seq[0] for seq in st["sequences"] if len(seq) == 1]
        multi_seqs = [list(seq) for seq in st["sequences"] if len(seq) > 1]
        if single_ids:
            sp_kwargs["stop_token_ids"] = single_ids
        if multi_seqs:
            sp_kwargs["stop"] = [""] * len(multi_seqs)
            sp_kwargs["_stop_word_ids"] = multi_seqs
    if st.get("bad_sequences"):
        single_bad = [seq[0] for seq in st["bad_sequences"] if len(seq) == 1]
        multi_bad = [list(seq) for seq in st["bad_sequences"] if len(seq) > 1]
        if single_bad:
            sp_kwargs["bad_token_ids"] = single_bad
        if multi_bad:
            sp_kwargs["bad"] = [""] * len(multi_bad)
            sp_kwargs["_bad_word_ids"] = multi_bad

    # Output options
    if out.get("logprobs") is not None:
        sp_kwargs["logprobs"] = out["logprobs"]
    if out.get("prompt_logprobs") is not None:
        sp_kwargs["prompt_logprobs"] = out["prompt_logprobs"]
    tensors = out.get("tensors") or {}
    if tensors.get("context_logits"):
        sp_kwargs["return_context_logits"] = True
    if tensors.get("generation_logits"):
        sp_kwargs["return_generation_logits"] = True
    if tensors.get("encoder_output"):
        sp_kwargs["return_encoder_output"] = True
    if tensors.get("routed_experts"):
        sp_kwargs["return_routed_experts"] = True
    metrics = out.get("metrics") or {}
    if (
        metrics.get("perf")
        or metrics.get("timing")
        or metrics.get("time_breakdown")
        or metrics.get("decoding_stats")
    ):
        sp_kwargs["return_perf_metrics"] = True

    # Guided decoding
    if dreq.guided:
        g = dreq.guided
        kind = g.get("kind")
        val = g.get("value")
        if kind == "json_schema":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(json=val)
        elif kind == "json_object":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(json_object=bool(val))
        elif kind == "regex":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(regex=val)
        elif kind == "ebnf_grammar":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(grammar=val)
        elif kind == "structural_tag":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(structural_tag=val)
        elif kind == "choice":
            choices = list(g.get("choices") or ())
            if choices:
                pattern = "^(?:" + "|".join(re.escape(str(c)) for c in choices) + ")$"
                sp_kwargs["guided_decoding"] = GuidedDecodingParams(regex=pattern)

    # Detokenize stays on frontend; worker only deals with token ids
    sp_kwargs.setdefault("detokenize", False)
    sp_kwargs.pop("_serve_engine_logit_bias", None)
    stop_word_ids = sp_kwargs.pop("_stop_word_ids", None)
    bad_word_ids = sp_kwargs.pop("_bad_word_ids", None)

    # Filter kwargs to accepted SamplingParams fields safely
    import dataclasses as _dc

    valid_fields = {f.name for f in _dc.fields(SamplingParams)}
    filtered = {k: v for k, v in sp_kwargs.items() if k in valid_fields}
    sp = SamplingParams(**filtered)
    if stop_word_ids:
        sp._stop_word_ids = stop_word_ids
    if bad_word_ids:
        sp._bad_word_ids = bad_word_ids

    # ThinkingBudget
    if dreq.thinking_budget:
        try:
            from tensorrt_llm.llmapi.thinking_budget import ThinkingBudgetLogitsProcessor

            tb = dreq.thinking_budget
            sp.thinking_token_budget = int(tb["budget"])
            sp.logits_processor = ThinkingBudgetLogitsProcessor(
                thinking_token_budget=int(tb["budget"]),
                reasoning_start_token_ids=list(tb.get("start_tokens", [])),
                reasoning_end_token_ids=list(tb.get("end_tokens", [])),
            )
        except Exception as exc:
            logger.warning("Failed to reconstruct ThinkingBudgetLogitsProcessor: %s", exc)
            if zmq_wire_strict():
                raise

    return sp


def _reconstruct_generation_request(dreq: DecodedRequest, worker: Any = None) -> Any:
    """Rebuild a native GenerationRequest on rank0 from a protocol v1.1 DecodedRequest."""
    from tensorrt_llm.conversation_params import ConversationParams
    from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
    from tensorrt_llm.executor.request import GenerationRequest, LoRARequest
    from tensorrt_llm.scheduling_params import SchedulingParams

    sp = _build_native_sampling_params(dreq)

    # Materialize sparse logit_bias -> embedding_bias tensor on worker using vocab_size.
    # SamplingParams uses dataclass(slots=True), so read sparse pairs directly from dreq.sampling
    # instead of attaching ad-hoc attributes onto sp.
    sparse_lb = dreq.sampling.get("logit_bias") if dreq.sampling else None
    if sparse_lb:
        vocab_size = None
        if worker is not None:
            for attr_path in (
                ("engine", "model_engine", "model", "config", "vocab_size"),
                ("tokenizer", "vocab_size"),
            ):
                cur = worker
                for a in attr_path:
                    cur = getattr(cur, a, None)
                    if cur is None:
                        break
                if isinstance(cur, int) and cur > 0:
                    vocab_size = cur
                    break
        if vocab_size:
            sp.embedding_bias = materialize_embedding_bias(sparse_lb, vocab_size, prefer_torch=True)

    # LoRA
    lora_req = None
    if dreq.lora:
        lora_req = LoRARequest(
            lora_name=dreq.lora.get("name") or f"lora-{dreq.lora.get('adapter_id', 0)}",
            lora_int_id=int(dreq.lora.get("adapter_id", 0)),
            lora_path=dreq.lora.get("path") or "",
            lora_ckpt_source=dreq.lora.get("format") or "hf",
        )

    # DisaggregatedParams
    disagg_params = None
    if dreq.phase != "context_and_generation" or dreq.disagg is not None:
        dg = dreq.disagg or {}
        req_type = dreq.phase or "context_and_generation"
        ho = dg.get("handoff") or {}
        dp_kwargs: dict[str, Any] = {
            "request_type": req_type,
            "disagg_request_id": dg.get("request_id") or ho.get("disagg_request_id"),
            "ctx_request_id": ho.get("ctx_engine_request_id"),
            "first_gen_tokens": ho.get("first_gen_tokens") or None,
            "ctx_dp_rank": ho.get("ctx_dp_rank"),
            "ctx_info_endpoint": ho.get("ctx_endpoint") or None,
            "opaque_state": ho.get("opaque_state") or None,
            "draft_tokens": ho.get("draft_tokens") or None,
            "first_gen_log_probs": ho.get("first_gen_logprobs") or None,
            "first_gen_logits": ho.get("first_gen_logits"),
            "remote_tail_start": ho.get("remote_tail_start"),
        }
        ss = dg.get("schedule_style") or ho.get("schedule_style")
        if ss in ("context_first", pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST):
            dp_kwargs["schedule_style"] = DisaggScheduleStyle.CONTEXT_FIRST
        elif ss in ("generation_first", pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST):
            dp_kwargs["schedule_style"] = DisaggScheduleStyle.GENERATION_FIRST
        pu = dg.get("prefill_usage")
        if pu:
            if isinstance(pu, dict):
                pt = pu.get("prompt_tokens", 0)
                ct = (pu.get("prompt_tokens_details") or {}).get(
                    "cached_tokens", pu.get("cached_tokens", 0)
                )
                dp_kwargs["ctx_usage"] = {
                    "prompt_tokens": pt,
                    "completion_tokens": 0,
                    "total_tokens": pt,
                    "prompt_tokens_details": {"cached_tokens": ct},
                }
        import dataclasses as _dc

        valid_dp = {f.name for f in _dc.fields(DisaggregatedParams)}
        disagg_params = DisaggregatedParams(**{k: v for k, v in dp_kwargs.items() if k in valid_dp})

    # SchedulingParams & ConversationParams
    sched_params = None
    conv_params = None
    priority = None
    if dreq.sched:
        priority = dreq.sched.get("priority")
        sc_kwargs: dict[str, Any] = {}
        if dreq.sched.get("attention_dp_rank") is not None:
            sc_kwargs["attention_dp_rank"] = dreq.sched["attention_dp_rank"]
        if dreq.sched.get("attention_dp_relax") is not None:
            sc_kwargs["attention_dp_relax"] = dreq.sched["attention_dp_relax"]
        if dreq.sched.get("agent_hierarchy"):
            sc_kwargs["agent_hierarchy"] = [
                (str(t), int(nid)) for t, nid in dreq.sched["agent_hierarchy"]
            ]
        if dreq.sched.get("subagent_affinity_id") is not None:
            sc_kwargs["subagent_affinity_id"] = str(dreq.sched["subagent_affinity_id"])
        if sc_kwargs:
            sched_params = SchedulingParams(**sc_kwargs)
        conv_id = dreq.sched.get("conversation_id")
        if conv_id is not None and str(conv_id).strip():
            conv_params = ConversationParams(conversation_id=str(conv_id))

    # KvParams
    cache_salt = dreq.kv.get("cache_salt") if dreq.kv else None
    kv_retention = None
    kv_hints = None
    if dreq.kv and dreq.kv.get("retention"):
        try:
            from tensorrt_llm.bindings.executor import KvCacheRetentionConfig, KvCacheTransferMode

            mode_map = {
                pb.request_pb2.KV_TRANSFER_MODE_DRAM: KvCacheTransferMode.DRAM,
                pb.request_pb2.KV_TRANSFER_MODE_GDS: KvCacheTransferMode.GDS,
                pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK: (
                    KvCacheTransferMode.POSIX_DEBUG_FALLBACK
                ),
            }
            ret = dreq.kv["retention"]
            ranges = [
                KvCacheRetentionConfig.TokenRangeRetentionConfig(
                    token_start=r["token_start"],
                    token_end=r.get("token_end"),
                    priority=r["priority"],
                    duration_ms=(
                        datetime.timedelta(milliseconds=int(r["duration_ms"]))
                        if r.get("duration_ms") is not None
                        else None
                    ),
                )
                for r in ret.get("ranges", [])
            ]
            dec_dur = ret.get("decode_duration_ms")
            kv_retention = KvCacheRetentionConfig(
                token_range_retention_configs=ranges,
                decode_retention_priority=ret.get("decode_priority", 35),
                decode_duration_ms=(
                    datetime.timedelta(milliseconds=int(dec_dur)) if dec_dur is not None else None
                ),
                transfer_mode=mode_map.get(
                    int(ret.get("transfer_mode", 0)), KvCacheTransferMode.DRAM
                ),
                directory=ret.get("directory") or "",
            )
        except Exception as exc:
            logger.warning("Failed to reconstruct KvCacheRetentionConfig: %s", exc)
            if zmq_wire_strict():
                raise
    if dreq.kv and dreq.kv.get("hints"):
        try:
            from tensorrt_llm.kv_hints.protocol import KvHintsSnapshot

            hdict = dreq.kv["hints"]
            kv_hints = KvHintsSnapshot(wire_json=json.dumps(hdict).encode("utf-8"))
        except Exception as exc:
            logger.warning("Failed to reconstruct KvHintsSnapshot: %s", exc)
            if zmq_wire_strict():
                raise

    # Multimodal: unflatten dotted model_inputs back into nested multimodal_data
    # and reconstruct MultimodalInput + MultimodalItemMetadata for native PyExecutor.
    mm_params = None
    if dreq.mm:
        from tensorrt_llm.inputs.multimodal import (
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
            MultimodalInput,
            MultimodalItemMetadata,
            MultimodalItemPartition,
            MultimodalParams,
        )

        flat_inputs = dreq.mm.get("model_inputs") or {}
        nested_mm: dict[str, Any] = {}
        list_buckets: dict[str, dict[int, Any]] = {}
        for k, v in flat_inputs.items():
            if k.startswith("__str__:"):
                real_k = k[len("__str__:") :]
                if hasattr(v, "data"):
                    v = bytes(v.data).decode("utf-8")
                elif hasattr(v, "cpu"):
                    v = bytes(v.detach().cpu().tolist()).decode("utf-8")
                elif isinstance(v, (bytes, bytearray)):
                    v = bytes(v).decode("utf-8")
                k = real_k
            if ".__list__." in k:
                base_k, idx_s = k.rsplit(".__list__.", 1)
                list_buckets.setdefault(base_k, {})[int(idx_s)] = v
                continue
            parts = k.split(".")
            cur = nested_mm
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            cur[parts[-1]] = v
        for base_k, idx_map in list_buckets.items():
            ordered = [idx_map[i] for i in sorted(idx_map)]
            parts = base_k.split(".")
            cur = nested_mm
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            cur[parts[-1]] = ordered

        im_dict = dreq.mm.get("item_metadata")
        if im_dict:
            partitions_map: dict[str, dict[str, MultimodalItemPartition]] = {}
            for p in im_dict.get("partitions") or ():
                partitions_map.setdefault(p["modality"], {})[p["field"]] = MultimodalItemPartition(
                    item_axis=p.get("item_axis"),
                    item_lengths=(
                        tuple(p["item_lengths"]) if p.get("item_lengths") is not None else None
                    ),
                )
            nested_mm[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = MultimodalItemMetadata(
                item_refs=im_dict.get("item_refs") or (),
                encoder_token_lengths=im_dict.get("encoder_token_lengths"),
                output_embedding_lengths=im_dict.get("output_embedding_lengths"),
                input_partitions=partitions_map,
            )

        mm_input_obj = None
        items = dreq.mm.get("items") or []
        if items:
            hashes = [it["hash_i32"] for it in items]
            positions = [int(it["position"]) for it in items]
            lengths = [int(it["length"]) for it in items]
            uuids = [it.get("uuid") for it in items]
            has_runs = any(it.get("run_positions") for it in items)
            if has_runs:
                cu = [0]
                rpos: list[int] = []
                rlen: list[int] = []
                for it in items:
                    rpos.extend(int(x) for x in it.get("run_positions") or ())
                    rlen.extend(int(x) for x in it.get("run_lengths") or ())
                    cu.append(len(rpos))
                mm_input_obj = MultimodalInput.from_components(
                    hashes,
                    positions,
                    lengths,
                    mm_uuids=uuids if any(u is not None for u in uuids) else None,
                    mm_item_run_cu_offsets=cu,
                    mm_run_positions=rpos,
                    mm_run_lengths=rlen,
                )
            else:
                mm_input_obj = MultimodalInput.from_components(
                    hashes,
                    positions,
                    lengths,
                    mm_uuids=uuids if any(u is not None for u in uuids) else None,
                )

        mm_params = MultimodalParams(
            multimodal_input=mm_input_obj,
            multimodal_data=nested_mm,
        )

    req_kwargs: dict[str, Any] = {
        "prompt_token_ids": list(dreq.prompt_tokens),
        "sampling_params": sp,
        "encoder_input_token_ids": (
            list(dreq.encoder_input_tokens) if dreq.encoder_input_tokens else None
        ),
        "lora_request": lora_req,
        "streaming": bool(dreq.streaming),
        "kv_cache_retention_config": kv_retention,
        "disaggregated_params": disagg_params,
        "cache_salt": cache_salt,
        "scheduling_params": sched_params,
        "conversation_params": conv_params,
        "multimodal_params": mm_params,
    }
    if priority is not None:
        req_kwargs["priority"] = priority
    if sp.return_perf_metrics or (
        worker is not None
        and getattr(getattr(worker, "llm_args", None), "return_perf_metrics", False)
    ):
        try:
            from tensorrt_llm.bindings import steady_clock_now

            req_kwargs["arrival_time"] = steady_clock_now()
        except Exception:
            pass
    gen_req = GenerationRequest(**req_kwargs)
    gen_req.set_id(int(dreq.handle))
    if kv_hints is not None:
        gen_req.kv_hints = kv_hints
    if dreq.trace:
        gen_req.trace_headers = dict(dreq.trace)
    return gen_req


def _encode_profile_control_payload(request: Any) -> tuple[int, bytes]:
    """Encode StartProfileRequest or StopProfileRequest into (sub_tag, JSON payload bytes)."""
    from tensorrt_llm.executor.request import StartProfileRequest, StopProfileRequest

    ack_addr = getattr(request, "ack_addr", None)
    ack_endpoint = None
    ack_hmac_hex = None
    ack_is_tuple = False
    if isinstance(ack_addr, tuple) and len(ack_addr) == 2:
        ack_is_tuple = True
        ack_endpoint = str(ack_addr[0])
        ack_hmac_hex = ack_addr[1].hex() if isinstance(ack_addr[1], (bytes, bytearray)) else None
    elif isinstance(ack_addr, str) and ack_addr:
        ack_endpoint = ack_addr

    if isinstance(request, StartProfileRequest):
        cmd = pb.control_pb2.StartProfileCommand(start_step=int(request.start_step or 0))
        if request.output_dir is not None:
            cmd.output_dir = str(request.output_dir)
        if request.num_steps is not None:
            cmd.num_steps = int(request.num_steps)
        if request.activities:
            cmd.activities.extend(str(a) for a in request.activities)
        admin_req = pb.control_pb2.AdminRequest(start_profile=cmd)
        sub_tag = _PROFILE_SUB_TAG_START
    elif isinstance(request, StopProfileRequest):
        admin_req = pb.control_pb2.AdminRequest(stop_profile=pb.control_pb2.StopProfileCommand())
        sub_tag = _PROFILE_SUB_TAG_STOP
    else:
        raise TypeError(f"Unsupported profile control request: {type(request).__name__}")

    env = {
        "admin_req_hex": admin_req.SerializeToString().hex(),
        "ack_endpoint": ack_endpoint,
        "ack_hmac_hex": ack_hmac_hex,
        "ack_is_tuple": ack_is_tuple,
    }
    return sub_tag, json.dumps(env, separators=(",", ":")).encode("utf-8")


def _decode_profile_control_payload(sub_tag: int, payload: bytes) -> Any:
    """Decode ChannelTag.CONTROL_REQUEST profile payload back into native Start/StopProfileRequest."""
    from tensorrt_llm.executor.request import StartProfileRequest, StopProfileRequest

    env = json.loads(payload.decode("utf-8"))
    admin_req = pb.control_pb2.AdminRequest()
    admin_req.ParseFromString(bytes.fromhex(env["admin_req_hex"]))
    ack_addr: Any = None
    if env.get("ack_endpoint") is not None:
        if env.get("ack_is_tuple", True) or env.get("ack_hmac_hex") is not None:
            ack_key = bytes.fromhex(env["ack_hmac_hex"]) if env.get("ack_hmac_hex") else None
            ack_addr = (str(env["ack_endpoint"]), ack_key)
        else:
            ack_addr = str(env["ack_endpoint"])

    cmd_kind = admin_req.WhichOneof("command")
    if cmd_kind == "start_profile" or sub_tag == _PROFILE_SUB_TAG_START:
        sp = admin_req.start_profile
        return StartProfileRequest(
            output_dir=sp.output_dir if sp.HasField("output_dir") else None,
            num_steps=int(sp.num_steps) if sp.HasField("num_steps") else None,
            start_step=int(sp.start_step),
            activities=list(sp.activities) if sp.activities else None,
            ack_addr=ack_addr,
        )
    if cmd_kind == "stop_profile" or sub_tag == _PROFILE_SUB_TAG_STOP:
        return StopProfileRequest(ack_addr=ack_addr)
    raise StrictProtoWireError(f"Unsupported CONTROL_REQUEST admin command: {cmd_kind!r}")


# ============================================================================
# Hooks invoked by proxy.py, worker.py, base_worker.py
# ============================================================================


def proxy_send_request(
    request_queue: Any,
    request: Any,
    *,
    frontend_id: int = 0,
    request_sender: Any = None,
) -> bool:
    """Attempt to send GenerationRequest / CancellingRequest / ProfileRequest over raw serve_engine.v1 ZMQ frame.

    Returns True if sent over raw proto wire, False if caller should fall back to legacy pickle
    (only possible when mode == 'auto'; in 'strict' mode any failure raises StrictProtoWireError).
    """
    mode = get_zmq_wire_mode()
    if mode == "off":
        return False
    strict = mode == "strict"

    from tensorrt_llm.executor.request import (
        CancellingRequest,
        GenerationRequest,
        StartProfileRequest,
        StopProfileRequest,
    )

    consumed_seq = _PROXY_CONSUMED_SEQ.get(frontend_id, 0)
    try:
        if isinstance(request, GenerationRequest):
            cmsg = encode_generation_requests(
                [request], consumed_frame_seq=consumed_seq, strict=strict
            )
            sent = send_raw_proto(
                request_queue,
                ChannelTag.CLIENT_MESSAGE,
                frontend_id,
                cmsg,
                strict=strict,
                request_sender=request_sender,
            )
            if sent == 0:
                _bump_stat("pickle_fallbacks")
                return False
            return True
        if isinstance(request, CancellingRequest):
            cmsg = encode_cancel_batch(
                [int(request.id)],
                reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED,
                consumed_frame_seq=consumed_seq,
            )
            sent = send_raw_proto(
                request_queue,
                ChannelTag.CLIENT_MESSAGE,
                frontend_id,
                cmsg,
                strict=strict,
                request_sender=request_sender,
            )
            if sent == 0:
                _bump_stat("pickle_fallbacks")
                return False
            return True
        if isinstance(request, (StartProfileRequest, StopProfileRequest)):
            sub_tag, ctrl_payload = _encode_profile_control_payload(request)
            sent = send_raw_proto(
                request_queue,
                ChannelTag.CONTROL_REQUEST,
                sub_tag,
                ctrl_payload,
                strict=strict,
                request_sender=request_sender,
            )
            if sent == 0:
                _bump_stat("pickle_fallbacks")
                return False
            return True
        if strict:
            raise StrictProtoWireError(
                f"Strict serve_engine ZMQ mode does not allow legacy pickled request {type(request).__name__}"
            )
        _bump_stat("pickle_fallbacks")
        return False
    except StrictProtoWireError:
        raise
    except Exception as exc:
        if strict:
            raise StrictProtoWireError(
                f"Failed to encode {type(request).__name__} over strict serve_engine ZMQ wire: {exc}"
            ) from exc
        _bump_stat("pickle_fallbacks")
        return False


def worker_decode_raw_frame(raw_bytes: bytes, hmac_key: bytes, worker: Any = None) -> list[Any]:
    """Decode one verified raw serve_engine.v1 ZMQ frame on rank0 into native request objects.

    Returns a list of GenerationRequest / CancellingRequest / StartProfileRequest /
    StopProfileRequest / None (shutdown sentinel).
    """
    from tensorrt_llm.executor.request import CancellingRequest

    tag, sub_tag, payload = unpack_raw_frame(raw_bytes, hmac_key)
    if tag == ChannelTag.CONTROL_REQUEST:
        _bump_stat("control_frames_recv")
        return [_decode_profile_control_payload(sub_tag, payload)]
    _bump_stat("proto_frames_recv")
    if tag == ChannelTag.SHUTDOWN_SENTINEL:
        return [None]
    if tag != ChannelTag.CLIENT_MESSAGE:
        raise StrictProtoWireError(f"Worker expected CLIENT_MESSAGE frame, got {tag!r}")

    cmsg = pb.session_pb2.ClientMessage()
    cmsg.ParseFromString(payload)
    kind = cmsg.WhichOneof("payload")
    if kind == "submit_batch":
        dreqs = decode_submit_batch(cmsg.submit_batch, unlink_shm=True)
        return [_reconstruct_generation_request(dr, worker=worker) for dr in dreqs]
    if kind == "cancel_batch":
        cb = decode_cancel_batch(cmsg.cancel_batch)
        return [CancellingRequest(h) for h, _reason in cb.cancels]
    if kind in ("open", "progress"):
        return []
    return []


def worker_publish_responses(
    worker: Any,
    responses: Sequence[Any],
    *,
    enable_postproc: bool = False,
) -> bool:
    """Publish a step of rank0 responses as raw serve_engine.v1 columnar Frame HMAC frames.

    Returns True if all responses were published via proto wire (caller skips legacy pickle loop).
    """
    global _WORKER_ITER_COUNTER
    mode = get_zmq_wire_mode()
    if mode == "off":
        return False
    strict = mode == "strict"

    if enable_postproc:
        if strict:
            # In strict mode with postproc_worker enabled, still encode columnar frames to result lanes
            # if postproc_worker is bypassed, otherwise serialize directly to frontend lanes
            pass
        else:
            _bump_stat("pickle_fallbacks")
            return False

    from tensorrt_llm.executor.base_worker import _maybe_wrap_response
    from tensorrt_llm.executor.result import ErrorResponse
    from tensorrt_llm.executor.utils import frontend_lane_index

    # Partition responses by frontend lane
    lanes = getattr(worker, "frontend_result_queues", None)
    by_lane: dict[int, list[Any]] = {}
    for rsp in responses:
        if isinstance(rsp, ErrorResponse):
            wrapped = rsp
        elif worker._has_background_error():
            wrapped = worker._create_error_response(rsp)
        elif hasattr(rsp, "has_error") and rsp.has_error():
            wrapped = ErrorResponse(rsp.client_id, rsp.error_msg, rsp.request_id)
        else:
            wrapped = _maybe_wrap_response(worker, rsp)

        cid = getattr(wrapped, "client_id", 0)
        fid = frontend_lane_index(cid, len(lanes)) if lanes is not None else 0
        by_lane.setdefault(fid, []).append(wrapped)

        # Pop worker._results only when the whole request is terminal (matching _send_rsp):
        # for non-beam n>1, C++ Result.is_final is True only on the final sequence of the request,
        # while for ZmqStepResult is_request_done explicitly marks full-request completion.
        inner_res = getattr(wrapped, "result", None)
        is_req_done = (
            getattr(inner_res, "is_request_done", getattr(inner_res, "is_final", False))
            if inner_res is not None
            else False
        )
        is_done = isinstance(wrapped, ErrorResponse) or (
            hasattr(wrapped, "has_error") and (wrapped.has_error() or bool(is_req_done))
        )
        if is_done:
            worker._pop_result(cid)

    _WORKER_ITER_COUNTER += 1
    iter_num = _WORKER_ITER_COUNTER

    for fid, lane_rsps in by_lane.items():
        seq = _WORKER_FRAME_SEQ.get(fid, 0) + 1
        _WORKER_FRAME_SEQ[fid] = seq
        smsg = encode_step_responses(
            lane_rsps,
            frame_seq=seq,
            iter_first=iter_num,
            iter_last=iter_num,
            emit_time_ns=time.monotonic_ns(),
        )
        target_q = lanes[fid] if lanes is not None else worker.result_queue
        sent = send_raw_proto(target_q, ChannelTag.SERVER_MESSAGE, fid, smsg, strict=strict)
        if sent == 0:
            _bump_stat("pickle_fallbacks")
            return False
    return True


def proxy_decode_raw_frame(
    raw_bytes: bytes,
    hmac_key: bytes,
    *,
    frontend_id: int = 0,
    results_map: dict[int, Any] | None = None,
) -> Any:
    """Decode one verified raw serve_engine.v1 ServerMessage ZMQ frame on the proxy.

    Returns a list of ZmqStepResponse / ErrorResponse, or None on SHUTDOWN_SENTINEL.
    """
    from tensorrt_llm.executor.result import ErrorResponse

    tag, _sub_tag, payload = unpack_raw_frame(raw_bytes, hmac_key)
    _bump_stat("proto_frames_recv")
    if tag == ChannelTag.SHUTDOWN_SENTINEL:
        return None
    if tag != ChannelTag.SERVER_MESSAGE:
        raise StrictProtoWireError(f"Proxy expected SERVER_MESSAGE frame, got {tag!r}")

    smsg = pb.session_pb2.ServerMessage()
    smsg.ParseFromString(payload)
    kind = smsg.WhichOneof("payload")
    if kind == "frame":
        frame = smsg.frame
        _PROXY_CONSUMED_SEQ[frontend_id] = int(frame.frame_seq)
        step_rsps = decode_step_frame(frame, unlink_shm=True)
        from tensorrt_llm.executor.result import LogProbsResult, ResponseWrapper

        # Coalesce multi-beam rows belonging to the same request into one multi-beam
        # ZmqStepResponse ONLY when beam search is active for that request. Non-beam
        # n > 1 / best_of > 1 rows carry independent sequences indexed by sequence_index
        # and MUST remain separate ZmqStepResponse objects so GenerationResult._handle_sequence
        # updates each sequence independently and never smears is_final across sequences.
        def _is_beam_row(cid: int, res_obj: Any) -> bool:
            if results_map is not None:
                gen_res = results_map.get(cid)
                sp = getattr(gen_res, "sampling_params", None)
                if sp is not None:
                    return bool(getattr(sp, "use_beam_search", False))
            # Fallback when results_map is not supplied (unit tests / offline decode):
            # beam rows carry replace_from != NO_REPLACE_FROM.
            return (
                res_obj is not None
                and getattr(res_obj, "replace_from", wc.NO_REPLACE_FROM) != wc.NO_REPLACE_FROM
            )

        grouped: list[Any] = []
        beam_group_by_key: dict[int, Any] = {}
        for sr in step_rsps:
            if sr.has_error():
                grouped.append(sr)
                continue
            res = sr.result
            key = sr.client_id
            prev = beam_group_by_key.get(key)
            if (
                prev is not None
                and prev.result is not None
                and res is not None
                and res.sequence_index != prev.result.sequence_index
                and (_is_beam_row(key, res) or _is_beam_row(key, prev.result))
            ):
                prev_res = prev.result
                prev_res.output_token_ids.extend(res.output_token_ids)
                prev_res.finish_reasons.extend(res.finish_reasons)
                if res.cum_log_probs is not None:
                    if prev_res.cum_log_probs is None:
                        prev_res.cum_log_probs = []
                    prev_res.cum_log_probs.extend(res.cum_log_probs)
                if res.log_probs is not None:
                    if prev_res.log_probs is None:
                        prev_res.log_probs = []
                    prev_res.log_probs.extend(res.log_probs)
                prev_res.is_final = prev_res.is_final or res.is_final
                prev_res.is_request_done = prev_res.is_request_done or res.is_request_done
                continue
            if _is_beam_row(key, res):
                beam_group_by_key[key] = sr
            grouped.append(sr)

        out: list[Any] = []
        for sr in grouped:
            if sr.has_error():
                out.append(ErrorResponse(sr.client_id, sr.error_msg, sr.request_id))
                continue
            res = sr.result
            lp_res = None
            perf_dict = None
            if res is not None:
                # For non-beam n > 1, GenerationResult._handle_response sets self._done =
                # response_result.is_final and proxy.py pops self._results[cid] on res.result.is_final.
                # Reflect whole-request completion (ROW_FLAG_REQUEST_DONE) in res.is_final so an
                # early-finishing sequence does not prematurely finalize the remaining sequences.
                if not _is_beam_row(sr.client_id, res):
                    res.is_final = bool(res.is_request_done)
                if isinstance(res.prompt_logprobs, dict) and "entries" in res.prompt_logprobs:
                    lp_res = LogProbsResult(prompt=res.prompt_logprobs["entries"])
                if isinstance(res.request_perf_metrics, dict):
                    perf_dict = _timing_dict_to_event_metrics(res.request_perf_metrics)
                    res.request_perf_metrics = _build_native_perf_metrics(res.request_perf_metrics)
            if lp_res is not None or perf_dict:
                out.append(ResponseWrapper(sr, lp_res, perf_dict))
            else:
                out.append(sr)
        return out
    return []


def _timing_dict_to_event_metrics(timing: dict[str, Any]) -> dict[Any, float]:
    """Convert decoded RequestTiming dict into native RequestEventTiming -> float seconds dict."""
    try:
        from tensorrt_llm.metrics.enums import RequestEventTiming
    except Exception:
        return {}
    base_s = float(timing.get("host_accept_ns", 0)) * 1e-9
    out: dict[Any, float] = {
        RequestEventTiming.ARRIVAL_TIME: base_s,
        RequestEventTiming.FIRST_SCHEDULED_TIME: base_s
        + float(timing.get("first_scheduled_us", 0)) * 1e-6,
        RequestEventTiming.FIRST_TOKEN_TIME: base_s + float(timing.get("first_token_us", 0)) * 1e-6,
        RequestEventTiming.LAST_TOKEN_TIME: base_s + float(timing.get("last_token_us", 0)) * 1e-6,
    }
    if "kv_transfer_start_us" in timing:
        out[RequestEventTiming.KV_CACHE_TRANSFER_START] = (
            base_s + float(timing["kv_transfer_start_us"]) * 1e-6
        )
    if "kv_transfer_end_us" in timing:
        out[RequestEventTiming.KV_CACHE_TRANSFER_END] = (
            base_s + float(timing["kv_transfer_end_us"]) * 1e-6
        )
    if "kv_transfer_bytes" in timing:
        out[RequestEventTiming.KV_CACHE_SIZE] = float(timing["kv_transfer_bytes"])
    return out


def _build_native_perf_metrics(timing: dict[str, Any]) -> Any:
    """Convert decoded RequestTiming dict into bindings.executor.RequestPerfMetrics if available."""
    try:
        import datetime

        from tensorrt_llm.bindings import executor as tllm

        rpm = tllm.RequestPerfMetrics()
        base_s = float(timing.get("host_accept_ns", 0)) * 1e-9
        rpm.timing_metrics.arrival_time = datetime.timedelta(seconds=base_s)
        rpm.timing_metrics.first_scheduled_time = datetime.timedelta(
            seconds=base_s + float(timing.get("first_scheduled_us", 0)) * 1e-6
        )
        rpm.timing_metrics.first_token_time = datetime.timedelta(
            seconds=base_s + float(timing.get("first_token_us", 0)) * 1e-6
        )
        rpm.timing_metrics.last_token_time = datetime.timedelta(
            seconds=base_s + float(timing.get("last_token_us", 0)) * 1e-6
        )
        if "kv_transfer_start_us" in timing:
            rpm.timing_metrics.kv_cache_transfer_start = datetime.timedelta(
                seconds=base_s + float(timing["kv_transfer_start_us"]) * 1e-6
            )
        if "kv_transfer_end_us" in timing:
            rpm.timing_metrics.kv_cache_transfer_end = datetime.timedelta(
                seconds=base_s + float(timing["kv_transfer_end_us"]) * 1e-6
            )
        if "kv_transfer_bytes" in timing:
            rpm.timing_metrics.kv_cache_size = int(timing["kv_transfer_bytes"])
        rpm.first_iter = int(timing.get("first_iter", 0))
        rpm.last_iter = int(timing.get("last_iter", 0))
        kvb = timing.get("kv_blocks")
        if kvb:
            rpm.kv_cache_metrics.num_total_allocated_blocks = int(kvb.get("allocated", 0))
            rpm.kv_cache_metrics.num_new_allocated_blocks = int(kvb.get("new_blocks", 0))
            rpm.kv_cache_metrics.num_reused_blocks = int(kvb.get("reused", 0))
            rpm.kv_cache_metrics.num_missed_blocks = int(kvb.get("missed", 0))
        return rpm
    except Exception:
        return None
