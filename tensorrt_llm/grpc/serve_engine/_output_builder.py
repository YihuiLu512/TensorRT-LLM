# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Output translation helpers: engine results -> FrameRow / PromptInfo / FinalInfo / SignedHandoff / OutputTensor."""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Any

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec

from .blob_store import BlobStore
from .request_mapper import MappedRequest

_FINISH_STR_TO_ENUM: dict[str, int] = {
    "stop": pb.common_pb2.FINISH_REASON_END_ID,
    "end_id": pb.common_pb2.FINISH_REASON_END_ID,
    "stop_words": pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
    "stop_sequence": pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
    "length": pb.common_pb2.FINISH_REASON_LENGTH,
    "timeout": pb.common_pb2.FINISH_REASON_TIMED_OUT,
    "timed_out": pb.common_pb2.FINISH_REASON_TIMED_OUT,
    "cancelled": pb.common_pb2.FINISH_REASON_CANCELLED,
    "error": pb.common_pb2.FINISH_REASON_ERROR,
    "context_done": pb.common_pb2.FINISH_REASON_CONTEXT_DONE,
}


def match_stop_sequence_index(tokens: list[int], stop_sequences: list[list[int]]) -> int:
    """Return the minimum index in ``stop_sequences`` matching a suffix of ``tokens``, or -1."""
    if not tokens or not stop_sequences:
        return wire_codec.NO_STOP_INDEX
    n = len(tokens)
    for idx, seq in enumerate(stop_sequences):
        m = len(seq)
        if 0 < m <= n and tokens[n - m :] == seq:
            return idx
    return wire_codec.NO_STOP_INDEX


def resolve_finish_reason(
    output: Any,
    mapped: MappedRequest,
    all_tokens: list[int],
    *,
    cancel_reason: int = pb.common_pb2.CANCEL_REASON_UNSPECIFIED,
) -> tuple[int, int]:
    """Resolve ``(FinishReason enum, stop_index)`` from a TRT-LLM CompletionOutput.

    Protocol-1 contract: engine never strips matched stop tokens; when a stop sequence
    matches the suffix, returns ``FINISH_REASON_STOP_SEQUENCE`` and minimum matching index.
    """
    raw_fr = getattr(output, "finish_reason", None)
    if raw_fr is None:
        return pb.common_pb2.FINISH_REASON_NOT_FINISHED, wire_codec.NO_STOP_INDEX

    if isinstance(raw_fr, int):
        fr = int(raw_fr)
    else:
        fr = _FINISH_STR_TO_ENUM.get(str(raw_fr).lower(), pb.common_pb2.FINISH_REASON_END_ID)

    # Disambiguate "stop" between END_ID and STOP_SEQUENCE.
    stop_index = wire_codec.NO_STOP_INDEX
    explicit_stop_idx = getattr(output, "stop_index", None)
    if explicit_stop_idx is not None and int(explicit_stop_idx) >= 0:
        stop_index = int(explicit_stop_idx)
        fr = pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
    elif fr in (
        pb.common_pb2.FINISH_REASON_END_ID,
        pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
    ):
        matched = match_stop_sequence_index(all_tokens, mapped.stop_sequences)
        if matched != wire_codec.NO_STOP_INDEX:
            stop_index = matched
            fr = pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
        elif not mapped.ignore_eos and all_tokens and all_tokens[-1] == mapped.end_id:
            fr = pb.common_pb2.FINISH_REASON_END_ID
        elif fr == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE:
            stop_index = 0 if mapped.stop_sequences else wire_codec.NO_STOP_INDEX

    if cancel_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED:
        fr = pb.common_pb2.FINISH_REASON_CANCELLED
        stop_index = wire_codec.NO_STOP_INDEX

    return fr, stop_index


def extract_token_logprobs(
    token_ids: list[int],
    raw_logprobs: Any,
    *,
    want_top_k: int,
    want_rank: bool,
) -> tuple[list[float], list[int] | None, list[list[tuple[int, float]]] | None]:
    """Extract aligned ``(lp_sampled, lp_rank, lp_topk)`` lists for ``token_ids``."""
    nt = len(token_ids)
    if nt == 0:
        return [], ([] if want_rank else None), ([] if want_top_k > 0 else None)

    lp_sampled: list[float] = []
    lp_rank: list[int] = []
    lp_topk: list[list[tuple[int, float]]] = []

    raw_list = list(raw_logprobs) if raw_logprobs is not None else []
    for i, tid in enumerate(token_ids):
        entry = raw_list[i] if i < len(raw_list) else None
        if entry is None:
            lp_sampled.append(float("nan"))
            lp_rank.append(0)
            lp_topk.append([])
        elif isinstance(entry, (int, float)):
            lp_sampled.append(float(entry))
            lp_rank.append(0)
            lp_topk.append([])
        elif isinstance(entry, dict):
            sampled_val = float("nan")
            sampled_rank = 0
            cands: list[tuple[int, float]] = []
            for cid, lp_obj in entry.items():
                cid_i = int(cid)
                if isinstance(lp_obj, (int, float)):
                    val = float(lp_obj)
                    rk = 0
                elif isinstance(lp_obj, dict):
                    val = float(lp_obj.get("logprob", float("nan")))
                    rk = int(lp_obj.get("rank") or 0)
                else:
                    val = float(getattr(lp_obj, "logprob", float("nan")))
                    rk = int(getattr(lp_obj, "rank", 0) or 0)
                if cid_i == tid:
                    sampled_val = val
                    sampled_rank = rk
                cands.append((cid_i, val))
            if math.isnan(sampled_val) and cands:
                sampled_val = cands[0][1]
            cands.sort(key=lambda kv: kv[1], reverse=True)
            lp_sampled.append(sampled_val)
            lp_rank.append(sampled_rank if want_rank else 0)
            lp_topk.append(cands[:want_top_k] if want_top_k > 0 else [])
        else:
            lp_sampled.append(float(getattr(entry, "logprob", float("nan"))))
            rk = int(getattr(entry, "rank", 0) or 0)
            lp_rank.append(rk if want_rank else 0)
            lp_topk.append([])

    return (
        lp_sampled,
        lp_rank if want_rank else None,
        lp_topk if want_top_k > 0 else None,
    )


def build_prompt_logprobs_chunks(
    prompt_tokens: list[int],
    raw_prompt_logprobs: Any,
    *,
    first_gen_token: int | None,
    want_top_k: int,
    want_rank: bool,
    max_frame_bytes: int,
    start_offset: int = 0,
    blob_store: BlobStore | None = None,
    session_id: int = 0,
    handle: int = 0,
    preferred_deliveries: tuple[int, ...] = (
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    ),
) -> list[Any]:
    """Build one or more ``output_pb2.PromptLogprobs`` chunks respecting ``max_frame_bytes``.

    When the packed PromptLogprobs fits within ``max_frame_bytes``, returns a single
    inline ``PromptLogprobs(has_more=False)``.
    When larger than ``max_frame_bytes``, splits along prompt positions into multiple
    chunks with ``has_more=True`` on all non-final chunks (20_proto-spec §2.1).
    """
    if not raw_prompt_logprobs:
        return []
    raw_list = list(raw_prompt_logprobs)
    total = len(raw_list)
    if total == 0:
        return []

    # Target token ids for positions start_offset + i + 1 (last is first_gen_token if present).
    target_ids: list[int] = []
    for i in range(total):
        pos = start_offset + i + 1
        if pos < len(prompt_tokens):
            target_ids.append(int(prompt_tokens[pos]))
        elif first_gen_token is not None:
            target_ids.append(int(first_gen_token))
        else:
            entry = raw_list[i]
            if isinstance(entry, dict) and entry:
                target_ids.append(int(next(iter(entry.keys()))))
            else:
                target_ids.append(0)

    sampled, ranks, topk = extract_token_logprobs(
        target_ids,
        raw_list,
        want_top_k=want_top_k,
        want_rank=want_rank,
    )

    def _pack_slice(lo: int, hi: int, has_more: bool) -> Any:
        cnt = hi - lo
        sub_ids = target_ids[lo:hi]
        sub_sampled = sampled[lo:hi]
        msg = pb.output_pb2.PromptLogprobs(
            start=start_offset + lo,
            count=cnt,
            ids=wire_codec._pack_array("i", sub_ids),
            sampled=wire_codec._pack_array("f", sub_sampled),
            has_more=has_more,
        )
        if ranks is not None:
            msg.rank = wire_codec._pack_array("I", ranks[lo:hi])
        if topk is not None:
            offs = [0]
            cids: list[int] = []
            clps: list[float] = []
            for cands in topk[lo:hi]:
                for cid, clp in cands:
                    cids.append(int(cid))
                    clps.append(float(clp))
                offs.append(len(cids))
            msg.topk_offsets = wire_codec._pack_array("I", offs)
            if cids:
                msg.topk_ids = wire_codec._pack_array("i", cids)
                msg.topk_logprobs = wire_codec._pack_array("f", clps)
        return msg

    # Reserve headroom for Frame + RowExtra wrapper fields.
    budget = max(512, int(max_frame_bytes * 0.85))
    whole = _pack_slice(0, total, has_more=False)
    if whole.ByteSize() <= budget:
        return [whole]

    # Split along prompt positions so each chunk fits comfortably inside max_frame_bytes.
    # Estimate bytes per entry conservatively from whole.ByteSize().
    avg_entry_bytes = max(16, (whole.ByteSize() + total - 1) // total)
    step = max(1, budget // avg_entry_bytes)

    chunks: list[Any] = []
    pos = 0
    while pos < total:
        hi = min(total, pos + step)
        chunk = _pack_slice(pos, hi, has_more=(hi < total))
        # Shrink if this specific slice had more top-k entries than average.
        while chunk.ByteSize() > budget and hi > pos + 1:
            hi = pos + max(1, (hi - pos) // 2)
            chunk = _pack_slice(pos, hi, has_more=(hi < total))
        # If even a single entry exceeds budget and blob_store is available, spill to payload_ref.
        if chunk.ByteSize() > budget and blob_store is not None:
            raw_bytes = chunk.SerializeToString()
            if pb.common_pb2.TENSOR_DELIVERY_SHM in preferred_deliveries:
                loc = wire_codec.write_shm_bytes(raw_bytes)
                try:
                    blob_store.register_shm(session_id, loc, handle=handle)
                except BaseException:
                    wire_codec.unlink_shm(loc)
                    raise
                chunk = pb.output_pb2.PromptLogprobs(
                    start=start_offset + pos,
                    count=hi - pos,
                    has_more=(hi < total),
                    shm=loc,
                )
            else:
                loc = blob_store.put_blob(session_id, raw_bytes, handle=handle)
                chunk = pb.output_pb2.PromptLogprobs(
                    start=start_offset + pos,
                    count=hi - pos,
                    has_more=(hi < total),
                    blob=loc,
                )
        chunks.append(chunk)
        pos = hi
    return chunks


def _timedelta_to_us(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return max(0, int(value))
    total_seconds = getattr(value, "total_seconds", None)
    if callable(total_seconds):
        sec = float(total_seconds())
        if math.isfinite(sec) and sec >= 0:
            return int(sec * 1_000_000)
    return None


def build_request_timing(
    output: Any,
    *,
    host_accept_ns: int,
    first_token_ns: int | None,
    last_token_ns: int | None,
    first_iter: int,
    last_iter: int,
) -> Any:
    """Build ``output_pb2.RequestTiming`` (FI-05) relative to ``host_accept_ns``."""
    now_ns = time.monotonic_ns()
    rpm = getattr(output, "request_perf_metrics", None)
    tm = getattr(rpm, "timing_metrics", None) if rpm is not None else None
    kv_m = getattr(rpm, "kv_cache_metrics", None) if rpm is not None else None

    arrival_us = _timedelta_to_us(getattr(tm, "arrival_time", None)) if tm is not None else None
    sched_us = (
        _timedelta_to_us(getattr(tm, "first_scheduled_time", None)) if tm is not None else None
    )
    ft_us = _timedelta_to_us(getattr(tm, "first_token_time", None)) if tm is not None else None
    lt_us = _timedelta_to_us(getattr(tm, "last_token_time", None)) if tm is not None else None

    if arrival_us is not None and sched_us is not None:
        queue_us = max(0, sched_us - arrival_us)
        first_scheduled_us = queue_us
    else:
        queue_us = 0
        first_scheduled_us = 0

    if arrival_us is not None and ft_us is not None:
        first_token_rel_us = max(0, ft_us - arrival_us)
    elif first_token_ns is not None:
        first_token_rel_us = max(0, (first_token_ns - host_accept_ns) // 1000)
    else:
        first_token_rel_us = max(0, (now_ns - host_accept_ns) // 1000)

    if arrival_us is not None and lt_us is not None:
        last_token_rel_us = max(0, lt_us - arrival_us)
    elif last_token_ns is not None:
        last_token_rel_us = max(0, (last_token_ns - host_accept_ns) // 1000)
    else:
        last_token_rel_us = max(first_token_rel_us, (now_ns - host_accept_ns) // 1000)

    allocated = int(getattr(kv_m, "num_total_allocated_blocks", 0) or 0) if kv_m else 0
    new_blocks = int(getattr(kv_m, "num_new_allocated_blocks", 0) or 0) if kv_m else 0
    reused = int(getattr(kv_m, "num_reused_blocks", 0) or 0) if kv_m else 0
    missed = int(getattr(kv_m, "num_missed_blocks", 0) or 0) if kv_m else 0
    denom = reused + missed
    hit_rate = float(reused / denom) if denom > 0 else 0.0

    timing = pb.output_pb2.RequestTiming(
        host_accept_ns=host_accept_ns,
        queue_us=queue_us,
        first_scheduled_us=first_scheduled_us,
        first_token_us=first_token_rel_us,
        last_token_us=last_token_rel_us,
        kv_blocks=pb.output_pb2.KvBlockStats(
            allocated=allocated,
            new_blocks=new_blocks,
            reused=reused,
            missed=missed,
        ),
        kv_cache_hit_rate=hit_rate,
        first_iter=first_iter,
        last_iter=last_iter,
    )

    if tm is not None:
        kv_s = _timedelta_to_us(getattr(tm, "kv_cache_transfer_start", None))
        kv_e = _timedelta_to_us(getattr(tm, "kv_cache_transfer_end", None))
        if kv_s is not None and arrival_us is not None:
            timing.kv_transfer_start_us = max(0, kv_s - arrival_us)
        if kv_e is not None and arrival_us is not None:
            timing.kv_transfer_end_us = max(0, kv_e - arrival_us)
        kv_sz = getattr(tm, "kv_cache_size", None)
        if isinstance(kv_sz, int) and kv_sz > 0:
            timing.kv_transfer_bytes = kv_sz
    return timing


def build_time_breakdown(output: Any, *, host_accept_ns: int) -> Any | None:
    """Build ``output_pb2.TimeBreakdown`` (FI-06) when engine provides step/ctx breakdown."""
    raw = getattr(output, "time_breakdown", None)
    if raw is None:
        rpm = getattr(output, "request_perf_metrics", None)
        raw = getattr(rpm, "time_breakdown", None) if rpm is not None else None
    if raw is None:
        return None
    if isinstance(raw, pb.output_pb2.TimeBreakdown):
        return raw

    def _to_step(s: Any) -> Any:
        if isinstance(s, pb.output_pb2.StepTiming):
            return s
        get = s.get if isinstance(s, dict) else lambda k, d=None: getattr(s, k, d)
        st = pb.output_pb2.StepTiming(
            forward_start_us=int(get("forward_start_us", 0) or 0),
            forward_end_us=int(get("forward_end_us", 0) or 0),
            sample_start_us=int(get("sample_start_us", 0) or 0),
            sample_end_us=int(get("sample_end_us", 0) or 0),
            token_us=int(get("token_us", 0) or 0),
        )
        it = get("iter", None)
        if it is not None:
            st.iter = int(it)
        gf = get("gpu_forward_ms", None)
        if gf is not None:
            st.gpu_forward_ms = float(gf)
        gs = get("gpu_sample_ms", None)
        if gs is not None:
            st.gpu_sample_ms = float(gs)
        return st

    get = raw.get if isinstance(raw, dict) else lambda k, d=None: getattr(raw, k, d)
    steps = [_to_step(x) for x in (get("steps") or ())]
    ctx_chunks = [_to_step(x) for x in (get("ctx_chunks") or ())]
    tb = pb.output_pb2.TimeBreakdown(steps=steps, ctx_chunks=ctx_chunks)
    cgf = get("ctx_gpu_forward_ms", None)
    if cgf is not None:
        tb.ctx_gpu_forward_ms = float(cgf)
    cgs = get("ctx_gpu_sample_ms", None)
    if cgs is not None:
        tb.ctx_gpu_sample_ms = float(cgs)
    return tb


def build_spec_stats(result: Any, output: Any) -> Any | None:
    """Build ``output_pb2.SpecDecodingStats`` (FI-04) from output or result counters."""
    counters = getattr(output, "_spec_dec_counters", None) or getattr(
        output, "spec_dec_stats", None
    )
    if counters is None:
        drafted = getattr(result, "per_pos_drafted", None)
        accepted = getattr(result, "per_pos_accepted", None)
        totals = getattr(result, "spec_dec_totals", None)
    else:
        if isinstance(counters, dict):
            drafted = counters.get("drafted_per_pos") or counters.get("per_pos_drafted")
            accepted = counters.get("accepted_per_pos") or counters.get("per_pos_accepted")
            totals = counters.get("spec_dec_totals")
            tot_d = counters.get("total_drafted")
            tot_a = counters.get("total_accepted")
            if totals is None and (tot_d is not None or tot_a is not None):
                totals = (int(tot_a or 0), int(tot_d or 0))
        else:
            drafted = getattr(counters, "per_pos_drafted", None) or getattr(
                counters, "drafted_per_pos", None
            )
            accepted = getattr(counters, "per_pos_accepted", None) or getattr(
                counters, "accepted_per_pos", None
            )
            totals = getattr(counters, "spec_dec_totals", None)

    if drafted is None and accepted is None and totals is None:
        return None
    drafted_list = [int(x) for x in (drafted or ())]
    accepted_list = [int(x) for x in (accepted or ())]
    if totals is not None:
        total_accepted, total_drafted = int(totals[0]), int(totals[1])
    else:
        total_drafted = sum(drafted_list)
        total_accepted = sum(accepted_list)
    if total_drafted == 0 and not drafted_list:
        return None
    return pb.output_pb2.SpecDecodingStats(
        drafted_per_pos=drafted_list,
        accepted_per_pos=accepted_list,
        total_drafted=total_drafted,
        total_accepted=total_accepted,
    )


def build_signed_handoff(
    out_disagg: Any,
    *,
    ctx_instance_id: str,
    transfer_backend: str,
    expanded_prompt_tokens: list[int] | None = None,
    handoff_ttl_ms: int = 0,
) -> Any:
    """Build unsigned ``disagg_pb2.SignedHandoff`` wrapping ``disagg_pb2.KvHandoff`` (11-26 scope)."""
    ho = pb.disagg_pb2.KvHandoff(
        disagg_request_id=int(getattr(out_disagg, "disagg_request_id", 0) or 0),
        ctx_instance_id=ctx_instance_id,
        ctx_endpoint=str(getattr(out_disagg, "ctx_info_endpoint", "") or ""),
        transfer_backend=transfer_backend,
        opaque_state=bytes(getattr(out_disagg, "opaque_state", b"") or b""),
        expires_after_ms=int(handoff_ttl_ms),
    )

    ctx_req_id = getattr(out_disagg, "ctx_request_id", None)
    if ctx_req_id is not None:
        ho.ctx_engine_request_id = int(ctx_req_id)
        if ho.disagg_request_id == 0:
            ho.disagg_request_id = int(ctx_req_id)

    ctx_dp = getattr(out_disagg, "ctx_dp_rank", None)
    if ctx_dp is not None:
        ho.ctx_dp_rank = int(ctx_dp)

    raw_style = getattr(out_disagg, "schedule_style", None)
    if raw_style is not None:
        ho.schedule_style = (
            pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
            if int(raw_style) == 1
            else pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
        )
    else:
        ho.schedule_style = pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST

    fgt = getattr(out_disagg, "first_gen_tokens", None)
    if fgt:
        ho.first_gen_tokens.extend(int(t) for t in fgt)

    fglp = getattr(out_disagg, "first_gen_log_probs", None)
    if fglp:
        for idx, pos in enumerate(fglp):
            tid = int(fgt[idx]) if (fgt and idx < len(fgt)) else 0
            if isinstance(pos, (int, float)):
                ho.first_gen_logprobs.add(token_id=tid, logprob=float(pos), rank=0)
            elif isinstance(pos, dict):
                sampled_lp = float("nan")
                sampled_rk = 0
                topks = []
                for cid, lp_obj in pos.items():
                    cid_i = int(cid)
                    if isinstance(lp_obj, (int, float)):
                        v = float(lp_obj)
                        rk = 0
                    elif isinstance(lp_obj, dict):
                        v = float(lp_obj.get("logprob", float("nan")))
                        rk = int(lp_obj.get("rank") or 0)
                    else:
                        v = float(getattr(lp_obj, "logprob", float("nan")))
                        rk = int(getattr(lp_obj, "rank", 0) or 0)
                    if cid_i == tid:
                        sampled_lp = v
                        sampled_rk = rk
                    topks.append(pb.disagg_pb2.TopLogprob(token_id=cid_i, logprob=v))
                if math.isnan(sampled_lp) and topks:
                    sampled_lp = topks[0].logprob
                ho.first_gen_logprobs.add(
                    token_id=tid,
                    logprob=sampled_lp,
                    rank=sampled_rk,
                    topk=topks,
                )

    fg_logits = getattr(out_disagg, "first_gen_logits", None)
    if fg_logits:
        for t in fg_logits:
            if isinstance(t, pb.common_pb2.InlineTensor):
                ho.first_gen_logits.add().CopyFrom(t)
            elif isinstance(t, dict) and "raw_bytes" in t:
                ho.first_gen_logits.add(
                    dtype=int(t["dtype"]),
                    shape=[int(d) for d in t["shape"]],
                    data=bytes(t["raw_bytes"]),
                )
            else:
                ho.first_gen_logits.add().CopyFrom(wire_codec.tensor_to_inline_tensor(t))

    draft = getattr(out_disagg, "draft_tokens", None)
    if draft:
        ho.draft_tokens.extend(int(t) for t in draft)

    rts = getattr(out_disagg, "remote_tail_start", None)
    if rts is not None:
        ho.remote_tail_start = int(rts)

    mm_pos = getattr(out_disagg, "multimodal_positions", None)
    mm_len = getattr(out_disagg, "multimodal_lengths", None)
    if mm_pos is not None and mm_len is not None:
        ho.multimodal.positions.extend(int(x) for x in mm_pos)
        ho.multimodal.lengths.extend(int(x) for x in mm_len)

    if expanded_prompt_tokens:
        ho.expanded_prompt_tokens.tokens.extend(int(t) for t in expanded_prompt_tokens)

    # 11-26 scope: trtllm-engine emits unsigned SignedHandoff (integrity.scheme = NONE).
    return wire_codec.sign_handoff(ho, key=None)


def encode_output_tensor(
    tensor: Any,
    *,
    kind: int,
    token_begin: int,
    token_end: int,
    name: str | None = None,
    blob_store: BlobStore,
    session_id: int,
    handle: int,
    preferred_deliveries: tuple[int, ...],
    max_inline_bytes: int,
) -> Any:
    """Encode an output tensor into ``output_pb2.OutputTensor``."""
    if isinstance(tensor, pb.common_pb2.TensorRef):
        ref = tensor
    elif isinstance(tensor, dict) and "raw_bytes" in tensor:
        dt = int(tensor["dtype"])
        shape = [int(d) for d in tensor["shape"]]
        raw = bytes(tensor["raw_bytes"])
        if (
            pb.common_pb2.TENSOR_DELIVERY_INLINE in preferred_deliveries
            and len(raw) <= max_inline_bytes
        ):
            ref = pb.common_pb2.TensorRef(dtype=dt, shape=shape, inline_bytes=raw)
        elif pb.common_pb2.TENSOR_DELIVERY_SHM in preferred_deliveries:
            loc = wire_codec.write_shm_bytes(raw)
            try:
                blob_store.register_shm(session_id, loc, handle=handle)
            except BaseException:
                wire_codec.unlink_shm(loc)
                raise
            ref = pb.common_pb2.TensorRef(dtype=dt, shape=shape, shm=loc)
        else:
            loc = blob_store.put_blob(session_id, raw, handle=handle)
            ref = pb.common_pb2.TensorRef(dtype=dt, shape=shape, blob=loc)
    else:
        ref = blob_store.encode_tensor_ref(
            tensor,
            session_id=session_id,
            handle=handle,
            preferred_deliveries=preferred_deliveries,
            max_inline_bytes=max_inline_bytes,
        )

    out_tensor = pb.output_pb2.OutputTensor(
        kind=kind,
        token_range=pb.common_pb2.TokenRange(begin=token_begin, end=token_end),
        ref=ref,
    )
    if name is not None:
        out_tensor.name = name
    return out_tensor


@dataclasses.dataclass
class StreamingTensorSegment:
    """Tracks one append-only streaming segment keyed by ``(handle, seq, kind, name)``."""

    blob_id: int
    dtype: int
    trailing_shape: tuple[int, ...]
    bytes_per_token: int
    tokens_written: int = 0
    ref_emitted: bool = False


def append_streaming_tensor_slice(
    tensor_slice: Any,
    *,
    segments: dict[tuple[int, int, int, str], StreamingTensorSegment],
    handle: int,
    seq: int,
    kind: int,
    name: str | None,
    token_begin: int,
    token_end: int,
    blob_store: BlobStore,
    session_id: int,
    replace_from: int = wire_codec.NO_REPLACE_FROM,
) -> Any:
    """Append (or overwrite for beam) one step slice into ``(handle, seq, kind, name)`` segment.

    First emission attaches ``OutputTensor.ref`` (BlobLocation); subsequent emissions omit
    ``ref`` and carry only ``token_range`` (20_proto-spec §2.5 / D-18).
    """
    n_tok = max(1, token_end - token_begin)
    if isinstance(tensor_slice, dict) and "raw_bytes" in tensor_slice:
        dt = int(tensor_slice["dtype"])
        shape = [int(d) for d in tensor_slice["shape"]]
        raw = bytes(tensor_slice["raw_bytes"])
        if shape and shape[0] > n_tok and token_end <= shape[0]:
            bpt = len(raw) // shape[0]
            raw = raw[token_begin * bpt : token_end * bpt]
            shape = [n_tok, *shape[1:]]
    else:
        # Native CompletionOutput exposes cumulative generation_logits / additional_generation_outputs
        # rather than per-step diffs; slice [token_begin:token_end] along axis 0 when cumulative.
        t_shape = getattr(tensor_slice, "shape", None)
        if t_shape is not None and len(t_shape) >= 1 and int(t_shape[0]) > n_tok:
            if token_end <= int(t_shape[0]):
                tensor_slice = tensor_slice[token_begin:token_end]
        dt, shape, raw = wire_codec.tensor_to_raw_bytes(tensor_slice)

    bytes_per_token = len(raw) // n_tok if n_tok > 0 else len(raw)
    trailing = tuple(shape[1:]) if len(shape) > 1 else ()
    seg_key = (handle, seq, kind, name or "")
    seg = segments.get(seg_key)

    if seg is None:
        loc = blob_store.create_append_blob(session_id, handle=handle, initial_data=raw)
        seg = StreamingTensorSegment(
            blob_id=int(loc.blob_id),
            dtype=dt,
            trailing_shape=trailing,
            bytes_per_token=bytes_per_token,
            tokens_written=token_end,
            ref_emitted=True,
        )
        segments[seg_key] = seg
        out_tensor = pb.output_pb2.OutputTensor(
            kind=kind,
            token_range=pb.common_pb2.TokenRange(begin=token_begin, end=token_end),
            ref=pb.common_pb2.TensorRef(
                dtype=dt,
                shape=[token_end, *trailing],
                blob=loc,
            ),
        )
        if name is not None:
            out_tensor.name = name
        return out_tensor

    if replace_from != wire_codec.NO_REPLACE_FROM:
        offset_bytes = replace_from * seg.bytes_per_token
        blob_store.write_at_blob(session_id, seg.blob_id, offset_bytes, raw)
        seg.tokens_written = max(seg.tokens_written, token_end)
    else:
        blob_store.append_blob(session_id, seg.blob_id, raw)
        seg.tokens_written = max(seg.tokens_written, token_end)

    out_tensor = pb.output_pb2.OutputTensor(
        kind=kind,
        token_range=pb.common_pb2.TokenRange(begin=token_begin, end=token_end),
    )
    if name is not None:
        out_tensor.name = name
    return out_tensor


__all__ = [
    "StreamingTensorSegment",
    "append_streaming_tensor_slice",
    "build_prompt_logprobs_chunks",
    "build_request_timing",
    "build_signed_handoff",
    "build_spec_stats",
    "build_time_breakdown",
    "encode_output_tensor",
    "extract_token_logprobs",
    "match_stop_sequence_index",
    "resolve_finish_reason",
]
