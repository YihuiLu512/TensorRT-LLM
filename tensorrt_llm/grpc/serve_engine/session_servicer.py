# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SessionService.Stream bidirectional-stream servicer for trtllm.serve_engine.v1 (v1.1).

Implements:
  - SessionOpen / SessionAccepted handshake with major == 1 enforcement & minor negotiation
  - SubmitBatch -> SubmitAck (strict O1 ordering: ack precedes any output row of that batch;
    piggybacked on Frame.acks[] when rows are queued, else standalone ServerMessage.submit_ack)
  - Columnar Frame packing via wire_codec.encode_frame (12 hot columns + 5 logprobs columns +
    sparse RowExtra with PromptInfo / prompt_logprobs chunking / FinalInfo / ErrorInfo /
    unsigned SignedHandoff / streaming OutputTensor append-only segments)
  - CancelBatch (specific handles or all=true, idempotent, emits CANCELLED terminal row + usage)
  - Progress tracking + two-tier backpressure (backlog frame coalescing never crossing
    SessionNotice barrier; soft_unconsumed_bytes -> row-level OVERLOADED;
    hard_unconsumed_bytes / stall_timeout -> abort stream UNAVAILABLE + cancel in-flight)
  - Automatic cleanup on session disconnect (cancel in-flight requests + release session blobs)
  - Piggybacked / standalone IterationStats (to single subscribed session) and LoraSetChanged
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import hmac
import json
import logging
import math
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Any
from urllib.parse import urlparse

import grpc

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec

from ._output_builder import (
    StreamingTensorSegment,
    append_streaming_tensor_slice,
    build_prompt_logprobs_chunks,
    build_request_timing,
    build_signed_handoff,
    build_spec_stats,
    build_time_breakdown,
    encode_output_tensor,
    extract_token_logprobs,
    resolve_finish_reason,
)
from .blob_store import BlobQuotaExceededError, BlobStore
from .capabilities import build_session_limits, filter_capabilities_for_minor, validate_request
from .request_mapper import MappedRequest, RequestMapper

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class DisaggCounters:
    """Shared disagg counters reported by ControlService.GetLoad."""

    accepted_aggregated: int = 0
    accepted_context_only: int = 0
    accepted_generation_only: int = 0
    context_done_emitted: int = 0
    active_handoffs: int = 0
    expired_handoffs: int = 0
    released_handoffs: int = 0
    released_undelivered_handoffs: int = 0
    pending_cancelled_handoffs: int = 0
    consumed_handoffs: int = 0
    failed_handoffs: int = 0
    gen_watchdog_fired: int = 0


@dataclasses.dataclass
class _InflightRequest:
    handle: int
    mapped: MappedRequest
    host_accept_ns: int
    engine_request_id: int
    engine_handle: Any = None
    task: asyncio.Task[Any] | None = None
    cancelled_reason: int = pb.common_pb2.CANCEL_REASON_UNSPECIFIED
    terminal_emitted: bool = False
    disagg_request_id: int | None = None


@dataclasses.dataclass
class _OutboxItem:
    """One queued unit in a session's outbound queue."""

    kind: str  # "rows" | "ack" | "notice" | "iter_stats" | "lora_changed"
    payload: Any
    iter_no: int = 0
    approx_bytes: int = 0


def _estimate_row_bytes(row: wire_codec.FrameRow) -> int:
    # Base fixed columns (~55 B) + tokens + logprobs + extra.
    n = 64 + 4 * len(row.tokens)
    if row.lp_sampled is not None:
        n += 4 * len(row.lp_sampled)
    if row.lp_rank is not None:
        n += 4 * len(row.lp_rank)
    if row.lp_topk is not None:
        n += 4 * (len(row.lp_topk) + 1)
        for cands in row.lp_topk:
            n += 8 * len(cands)
    if row.extra is not None:
        n += row.extra.ByteSize()
    return n


def _negotiate_deliveries(client_want: Any, cap_tensor: Any) -> tuple[int, ...]:
    host_allowed = (
        list(cap_tensor.deliveries)
        if cap_tensor is not None and cap_tensor.deliveries
        else [
            pb.common_pb2.TENSOR_DELIVERY_INLINE,
            pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
        ]
    )
    host_set = set(host_allowed)
    if client_want is not None and client_want.tensor_delivery:
        client_pref = list(client_want.tensor_delivery)
    else:
        # Empty SessionPreferences.tensor_delivery means "use host defaults"
        # (never enables CUDA_IPC unless explicitly enabled on host & requested).
        client_pref = [d for d in host_allowed if d != pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC]
    negotiated = [d for d in client_pref if d in host_set]
    if not negotiated:
        negotiated = [pb.common_pb2.TENSOR_DELIVERY_INLINE]
    return tuple(negotiated)


def _submit_retry_scope_for_phase(phase: int) -> int:
    if phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
        return pb.common_pb2.RETRY_SCOPE_NEW_DISAGG_ID
    if phase == pb.common_pb2.PHASE_GENERATION_ONLY:
        return pb.common_pb2.RETRY_SCOPE_FROM_PREFILL
    return pb.common_pb2.RETRY_SCOPE_SAME_REQUEST


async def _decode_media_items_for_llm(
    mm: Any,
    llm: Any,
) -> tuple[dict[str, list[Any]], dict[str, list[Any]], list[dict[str, Any]]]:
    """Fetch and decode MEDIA-mode MediaItems into PIL/tensor/audio objects for TRT-LLM."""
    from tensorrt_llm.inputs.media_io import AudioMediaIO, ImageMediaIO, VideoMediaIO
    from tensorrt_llm.inputs.registry import BaseMultimodalInputProcessor

    input_processor = getattr(llm, "input_processor", None)
    prefs = (
        (input_processor.get_preferred_media_io_kwargs() or {})
        if isinstance(input_processor, BaseMultimodalInputProcessor)
        else {}
    )
    io_overrides = mm.io_options or {}
    media_ios: dict[str, Any] = {}

    def _get_io(mod: str) -> Any:
        if mod not in media_ios:
            cls_map = {"image": ImageMediaIO, "video": VideoMediaIO, "audio": AudioMediaIO}
            io_cls = cls_map.get(mod)
            if io_cls is None:
                raise ValueError(f"Unsupported modality for decoding: {mod!r}")
            mod_ovr = {
                k.split(".", 1)[1]: v for k, v in io_overrides.items() if k.startswith(f"{mod}.")
            }
            media_ios[mod] = io_cls.create(prefs.get(mod), mod_ovr or None)
        return media_ios[mod]

    mm_data: dict[str, list[Any]] = {}
    mm_uuids: dict[str, list[Any]] = {}
    item_order: list[dict[str, Any]] = []
    for item in mm.media_items:
        mod = item["modality"]
        src_kind = item.get("source_kind")
        src = item["source"]
        if src_kind in ("data", "blob") and isinstance(src, (bytes, bytearray, memoryview)):
            decoded = await _get_io(mod).async_load_bytes(bytes(src))
        elif src_kind == "url" and isinstance(src, str):
            scheme = urlparse(src).scheme.lower()
            if scheme in ("http", "https"):
                decoded = await _get_io(mod).async_load(src)
            else:
                decoded = await _get_io(mod).async_load_allowed_local_file(src)
        else:
            decoded = src
        mod_list = mm_data.setdefault(mod, [])
        idx_in_mod = len(mod_list)
        mod_list.append(decoded)
        mm_uuids.setdefault(mod, []).append(item.get("uuid"))
        item_order.append({"modality": mod, "index": idx_in_mod})
    return mm_data, mm_uuids, item_order


def _build_engine_inputs(
    mapped: MappedRequest,
    *,
    decoded_media: tuple[dict[str, list[Any]], dict[str, list[Any]], list[dict[str, Any]]]
    | None = None,
) -> Any:
    """Build the ``TokensPrompt`` dict for ``llm.generate_async``."""
    d: dict[str, Any] = {"prompt_token_ids": list(mapped.prompt_tokens)}
    if mapped.encoder_input_tokens is not None:
        d["encoder_input_token_ids"] = list(mapped.encoder_input_tokens)
    mm = mapped.multimodal_input
    if mm is not None:
        # Expose structured multi_modal_data / mm_processor_kwargs matching TokensPrompt,
        # while also carrying multimodal_input for custom engines.
        mm_data: dict[str, Any] = {}
        mm_uuids: dict[str, list[Any]] = {}
        if decoded_media is not None:
            dec_data, dec_uuids, item_order = decoded_media
            mm_data.update(dec_data)
            mm_uuids.update(dec_uuids)
            if item_order:
                d["mm_item_order"] = item_order
        elif mm.media_items:
            for item in mm.media_items:
                mod = item["modality"]
                mm_data.setdefault(mod, []).append(item["source"])
                mm_uuids.setdefault(mod, []).append(item.get("uuid"))
        if mm.model_inputs:
            mm_data["model_inputs"] = dict(mm.model_inputs)
        if mm.embeddings:
            mm_data["embeddings"] = dict(mm.embeddings)
        if mm.items:
            mm_data["items"] = list(mm.items)
        if mm.item_metadata is not None:
            mm_data["item_metadata"] = dict(mm.item_metadata)
        if mm_data:
            d["multi_modal_data"] = mm_data
        if any(any(u is not None for u in us) for us in mm_uuids.values()):
            d["multi_modal_uuids"] = mm_uuids
        if mm.processor_options:
            d["mm_processor_kwargs"] = dict(mm.processor_options)
        if decoded_media is None:
            d["multimodal_input"] = mm
    return d


class _SessionState:
    """Per-stream state for one connected SessionService.Stream client."""

    def __init__(
        self,
        servicer: "SessionServiceServicer",
        *,
        session_id: int,
        frontend_label: str,
        effective_minor: int,
        capabilities: Any,
        limits: Any,
        preferred_deliveries: tuple[int, ...],
        want_iteration_stats: bool,
        metadata_headers: dict[str, str] | None = None,
    ) -> None:
        self.servicer = servicer
        self.session_id = session_id
        self.frontend_label = frontend_label
        self.effective_minor = effective_minor
        self.capabilities = capabilities
        self.limits = limits
        self.preferred_deliveries = preferred_deliveries
        self.want_iteration_stats = want_iteration_stats
        self.metadata_headers: dict[str, str] = dict(metadata_headers or {})

        self.batch_seq = 0
        self.emitted_frame_seq = 0
        self.consumed_frame_seq = 0
        self.unacked_frames: deque[tuple[int, int]] = deque()  # (frame_seq, byte_size)
        self.unacked_bytes = 0
        self.outbox: deque[_OutboxItem] = deque()
        self.outbox_bytes = 0
        self.outbox_event = asyncio.Event()

        self.inflight: dict[int, _InflightRequest] = {}
        self.streaming_segments: dict[tuple[int, int, int, str], StreamingTensorSegment] = {}
        self.closed = False
        self.slow_consumer_tripped = False
        self.slow_consumer_reason = ""
        self._stall_since: float | None = None

    @property
    def unconsumed_frames(self) -> int:
        return max(0, self.emitted_frame_seq - self.consumed_frame_seq)

    @property
    def unconsumed_bytes(self) -> int:
        return self.outbox_bytes + self.unacked_bytes

    def is_soft_overloaded(self) -> bool:
        soft = int(self.limits.session_soft_unconsumed_bytes)
        return soft > 0 and self.unconsumed_bytes > soft

    def _update_stall_timer(self, now: float) -> None:
        # Stall timer runs ONLY when emitted_frame_seq > consumed_frame_seq AND
        # (outbox non-empty OR unconsumed_bytes > merge_unconsumed_bytes) (20_proto-spec §2.1).
        merge_bytes = int(self.limits.merge_unconsumed_bytes)
        should_tick = self.emitted_frame_seq > self.consumed_frame_seq and (
            bool(self.outbox) or (merge_bytes > 0 and self.unconsumed_bytes > merge_bytes)
        )
        if should_tick:
            if self._stall_since is None:
                self._stall_since = now
        else:
            self._stall_since = None

    def check_hard_backpressure(self, now: float | None = None) -> bool:
        """Check hard byte ceiling and stall timeout; sets slow_consumer_tripped on breach."""
        if self.slow_consumer_tripped:
            return True
        now_t = time.monotonic() if now is None else now
        hard = int(self.limits.session_hard_unconsumed_bytes)
        if hard > 0 and self.unconsumed_bytes > hard:
            self.slow_consumer_tripped = True
            self.slow_consumer_reason = (
                f"slow consumer hard threshold exceeded: "
                f"unconsumed_bytes={self.unconsumed_bytes} > {hard}"
            )
            self.outbox_event.set()
            return True
        self._update_stall_timer(now_t)
        stall_ms = int(self.limits.session_stall_timeout_ms)
        if stall_ms > 0 and self._stall_since is not None:
            elapsed_ms = (now_t - self._stall_since) * 1000.0
            if elapsed_ms >= stall_ms:
                self.slow_consumer_tripped = True
                self.slow_consumer_reason = (
                    f"slow consumer stall timeout exceeded: {elapsed_ms:.1f}ms >= {stall_ms}ms "
                    f"(emitted={self.emitted_frame_seq}, consumed={self.consumed_frame_seq})"
                )
                self.outbox_event.set()
                return True
        return False

    def advance_progress(self, consumed_seq: int) -> None:
        if consumed_seq <= self.consumed_frame_seq:
            return
        self.consumed_frame_seq = min(consumed_seq, self.emitted_frame_seq)
        while self.unacked_frames and self.unacked_frames[0][0] <= self.consumed_frame_seq:
            _, sz = self.unacked_frames.popleft()
            self.unacked_bytes = max(0, self.unacked_bytes - sz)
        # Progress moved -> reset stall timer baseline.
        self._stall_since = None
        self._update_stall_timer(time.monotonic())

    def enqueue(self, item: _OutboxItem) -> None:
        if self.closed:
            return
        self.outbox.append(item)
        self.outbox_bytes += item.approx_bytes
        self.check_hard_backpressure()
        self.outbox_event.set()

    def enqueue_rows(self, rows: list[wire_codec.FrameRow], iter_no: int) -> None:
        if not rows or self.closed:
            return
        approx = sum(_estimate_row_bytes(r) for r in rows)
        self.enqueue(_OutboxItem(kind="rows", payload=rows, iter_no=iter_no, approx_bytes=approx))

    def enqueue_ack(self, ack: Any) -> None:
        self.enqueue(_OutboxItem(kind="ack", payload=ack, approx_bytes=ack.ByteSize()))

    def enqueue_notice(self, notice: Any) -> None:
        self.enqueue(_OutboxItem(kind="notice", payload=notice, approx_bytes=notice.ByteSize()))

    def enqueue_iteration_stats(self, stats: Any) -> None:
        self.enqueue(_OutboxItem(kind="iter_stats", payload=stats, approx_bytes=stats.ByteSize()))

    def enqueue_lora_changed(self, delta: Any) -> None:
        self.enqueue(_OutboxItem(kind="lora_changed", payload=delta, approx_bytes=delta.ByteSize()))

    def should_coalesce(self) -> bool:
        merge_frames = int(self.limits.merge_unconsumed_frames)
        merge_bytes = int(self.limits.merge_unconsumed_bytes)
        if merge_frames > 0 and self.unconsumed_frames >= merge_frames:
            return True
        if merge_bytes > 0 and self.unconsumed_bytes >= merge_bytes:
            return True
        return False

    def pop_next_server_message(self) -> Any | None:
        """Build the next ServerMessage from the outbox obeying barriers, O1, and coalescing.

        Rules enforced:
          1. SessionNotice is a strict barrier: nothing before it merges with anything after it.
          2. SubmitAck piggybacks onto Frame.acks[] when rows follow before any barrier; if no
             rows are waiting before the next barrier/end, emits standalone ServerMessage.submit_ack.
          3. When backlog triggers coalescing (or multiple row items are already queued ahead of
             the next barrier), rows across iterations are merged up to ``max_rows_per_frame``
             and ``max_frame_bytes`` without crossing any SessionNotice.
          4. IterationStats and LoraSetChanged piggyback onto Frame when rows are emitted, else
             emit standalone ServerMessage.
        """
        if not self.outbox:
            return None

        # Barrier at head: emit notice immediately.
        if self.outbox[0].kind == "notice":
            item = self.outbox.popleft()
            self.outbox_bytes = max(0, self.outbox_bytes - item.approx_bytes)
            return pb.session_pb2.ServerMessage(notice=item.payload)

        # Check if any rows exist ahead of the next notice barrier.
        has_rows_before_barrier = False
        for it in self.outbox:
            if it.kind == "notice":
                break
            if it.kind == "rows":
                has_rows_before_barrier = True
                break

        if not has_rows_before_barrier:
            item = self.outbox.popleft()
            self.outbox_bytes = max(0, self.outbox_bytes - item.approx_bytes)
            if item.kind == "ack":
                return pb.session_pb2.ServerMessage(submit_ack=item.payload)
            if item.kind == "iter_stats":
                return pb.session_pb2.ServerMessage(iteration_stats=item.payload)
            if item.kind == "lora_changed":
                return pb.session_pb2.ServerMessage(lora_set_changed=item.payload)
            return None

        # Assemble a Frame (stopping at SessionNotice barrier, max_rows_per_frame, max_frame_bytes).
        max_rows = max(1, int(self.limits.max_rows_per_frame))
        max_bytes = max(1024, int(self.limits.max_frame_bytes))
        coalesce = self.should_coalesce()

        acks: list[Any] = []
        iter_stats: list[Any] = []
        lora_deltas: list[Any] = []
        rows: list[wire_codec.FrameRow] = []
        iter_first: int | None = None
        iter_last: int = 0
        acc_bytes = 64
        row_items_taken = 0

        while self.outbox:
            head = self.outbox[0]
            if head.kind == "notice":
                break  # Never cross SessionNotice barrier.
            if head.kind == "ack":
                # Do not piggyback an ack *after* rows that already belong to an earlier frame
                # unless it's still before any row of its own batch (which O1 guarantees since
                # enqueue_ack always runs before the batch's tasks start). Still keep piggyback
                # safe: attach acks before rows or while coalescing.
                if rows and not coalesce:
                    break
                if acc_bytes + head.approx_bytes > max_bytes and rows:
                    break
                item = self.outbox.popleft()
                self.outbox_bytes = max(0, self.outbox_bytes - item.approx_bytes)
                acks.append(item.payload)
                acc_bytes += item.approx_bytes
            elif head.kind == "iter_stats":
                if acc_bytes + head.approx_bytes > max_bytes and rows:
                    break
                item = self.outbox.popleft()
                self.outbox_bytes = max(0, self.outbox_bytes - item.approx_bytes)
                iter_stats.append(item.payload)
                acc_bytes += item.approx_bytes
            elif head.kind == "lora_changed":
                if acc_bytes + head.approx_bytes > max_bytes and rows:
                    break
                item = self.outbox.popleft()
                self.outbox_bytes = max(0, self.outbox_bytes - item.approx_bytes)
                lora_deltas.append(item.payload)
                acc_bytes += item.approx_bytes
            elif head.kind == "rows":
                if row_items_taken > 0 and not coalesce:
                    break
                pending_rows: list[wire_codec.FrameRow] = head.payload
                # Take as many rows from this item as fit in max_rows & max_bytes.
                taken_idx = 0
                for r in pending_rows:
                    rb = _estimate_row_bytes(r)
                    if rows and (len(rows) + 1 > max_rows or acc_bytes + rb > max_bytes):
                        break
                    rows.append(r)
                    acc_bytes += rb
                    taken_idx += 1
                if taken_idx == 0:
                    break
                if iter_first is None:
                    iter_first = head.iter_no
                else:
                    iter_first = min(iter_first, head.iter_no)
                iter_last = max(iter_last, head.iter_no)
                row_items_taken += 1
                if taken_idx == len(pending_rows):
                    item = self.outbox.popleft()
                    self.outbox_bytes = max(0, self.outbox_bytes - item.approx_bytes)
                else:
                    # Split oversized row batch across frames.
                    remaining = pending_rows[taken_idx:]
                    rem_bytes = sum(_estimate_row_bytes(r) for r in remaining)
                    consumed_b = max(0, head.approx_bytes - rem_bytes)
                    head.payload = remaining
                    head.approx_bytes = rem_bytes
                    self.outbox_bytes = max(0, self.outbox_bytes - consumed_b)
                    break

        self.emitted_frame_seq += 1
        frame = wire_codec.encode_frame(
            rows,
            frame_seq=self.emitted_frame_seq,
            iter_first=iter_first or 0,
            iter_last=iter_last or (iter_first or 0),
            emit_time_ns=time.monotonic_ns(),
            acks=acks,
            iteration_stats=iter_stats,
            lora_set_changed=lora_deltas,
        )
        wire_bytes = frame.ByteSize()
        self.unacked_frames.append((self.emitted_frame_seq, wire_bytes))
        self.unacked_bytes += wire_bytes
        self.check_hard_backpressure()
        return pb.session_pb2.ServerMessage(frame=frame)


class SessionServiceServicer(pb.session_pb2_grpc.SessionServiceServicer):
    """Implements ``trtllm.serve_engine.v1.SessionService.Stream``."""

    def __init__(
        self,
        llm: Any,
        *,
        capabilities: Any,
        blob_store: BlobStore,
        lora_registry: Any | None = None,
        limits_overrides: Mapping[str, int] | None = None,
        logits_processor_registry: Mapping[str, Callable[..., Any]] | None = None,
        on_engine_dead: Callable[[str], None] | None = None,
        on_counters_changed: Callable[[], None] | None = None,
        subagent_affinity_auth_key: str | None = None,
        allowed_kv_offload_dir: str | None = None,
    ) -> None:
        self._llm = llm
        self._capabilities = capabilities
        self._blob_store = blob_store
        self._lora_registry = lora_registry
        self._limits_overrides = dict(limits_overrides or {})
        self._logits_processor_registry = dict(logits_processor_registry or {})
        self._on_engine_dead = on_engine_dead
        self._on_counters_changed = on_counters_changed
        self._subagent_affinity_auth_key = subagent_affinity_auth_key
        self._allowed_kv_offload_dir = allowed_kv_offload_dir

        self._next_session_id = 1
        self._next_engine_req_id = 1
        self._iter_counter = 0

        self._sessions: dict[int, _SessionState] = {}
        self._iter_stats_session_id: int | None = None
        self._active_disagg_ids: set[int] = set()
        self.disagg_counters = DisaggCounters()
        self.dropped_rows = 0

        self._draining = False
        self._engine_dead = False
        self._engine_dead_reason = ""
        self._leg_durations_writer: Any = None
        try:
            from tensorrt_llm.grpc.openengine.streaming import LegDurationsWriter

            self._leg_durations_writer = LegDurationsWriter.from_llm(llm)
        except Exception:
            self._leg_durations_writer = None

    @property
    def capabilities(self) -> Any:
        return self._capabilities

    @property
    def blob_store(self) -> BlobStore:
        return self._blob_store

    @property
    def is_draining(self) -> bool:
        return self._draining

    @property
    def is_engine_dead(self) -> bool:
        return self._engine_dead

    def notify_counters_changed(self) -> None:
        """Notify listeners (e.g. native C++ GetLoad cache) when disagg counters change."""
        cb = self._on_counters_changed
        if cb is not None:
            try:
                cb()
            except Exception as exc:
                logger.debug("on_counters_changed callback failed: %s", exc)

    def total_inflight_handles(self) -> int:
        return sum(len(s.inflight) for s in self._sessions.values())

    def active_session_ids(self) -> list[int]:
        return list(self._sessions.keys())

    def _alloc_engine_req_id(self) -> int:
        rid = self._next_engine_req_id
        self._next_engine_req_id += 1
        return rid

    def _next_iter(self) -> int:
        self._iter_counter += 1
        return self._iter_counter

    def broadcast_lora_set_changed(self, delta: Any) -> None:
        """Broadcast a non-barrier LoraSetChanged delta to every active session."""
        for sess in list(self._sessions.values()):
            sess.enqueue_lora_changed(delta)

    def push_iteration_stats(self, stats: Any) -> bool:
        """Push one IterationStats to the single subscribed session (SES-08)."""
        sid = self._iter_stats_session_id
        if sid is None:
            return False
        sess = self._sessions.get(sid)
        if sess is None or sess.closed:
            self._iter_stats_session_id = None
            return False
        sess.enqueue_iteration_stats(stats)
        return True

    def update_capabilities(self, new_capabilities: Any, message: str = "") -> None:
        """Update snapshot and broadcast barrier SessionNotice(CAPABILITIES_CHANGED)."""
        self._capabilities = new_capabilities
        for sess in list(self._sessions.values()):
            filtered = filter_capabilities_for_minor(new_capabilities, sess.effective_minor)
            sess.capabilities = filtered
            notice = pb.session_pb2.SessionNotice(
                kind=pb.session_pb2.SESSION_NOTICE_KIND_CAPABILITIES_CHANGED,
                capabilities=filtered,
                message=message,
            )
            sess.enqueue_notice(notice)

    def begin_draining(self, message: str = "server draining") -> None:
        """Transition into DRAINING: reject new submissions and emit barrier SessionNotice."""
        if self._draining:
            return
        self._draining = True
        notice = pb.session_pb2.SessionNotice(
            kind=pb.session_pb2.SESSION_NOTICE_KIND_DRAINING,
            message=message,
        )
        for sess in list(self._sessions.values()):
            sess.enqueue_notice(notice)

    def mark_engine_dead(self, reason: str = "engine fatal error") -> None:
        """Synthesize ERROR(ENGINE_DEAD) terminal rows for all in-flight requests then emit notice."""
        if self._engine_dead:
            return
        self._engine_dead = True
        self._engine_dead_reason = reason
        if self._on_engine_dead is not None:
            try:
                self._on_engine_dead(reason)
            except Exception:
                pass
        for sess in list(self._sessions.values()):
            rows: list[wire_codec.FrameRow] = []
            for req_state in list(sess.inflight.values()):
                if req_state.terminal_emitted:
                    continue
                req_state.terminal_emitted = True
                if req_state.task is not None and not req_state.task.done():
                    req_state.task.cancel()
                err = pb.common_pb2.ErrorInfo(
                    code=pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                    retry_scope=_submit_retry_scope_for_phase(req_state.mapped.phase),
                    message=reason,
                    engine_fatal=True,
                )
                extra = pb.output_pb2.RowExtra(
                    final_info=pb.output_pb2.FinalInfo(
                        usage=pb.output_pb2.Usage(
                            prompt_tokens=len(req_state.mapped.prompt_tokens),
                            completion_tokens=0,
                            cached_tokens=0,
                        ),
                        decoding=pb.output_pb2.DecodingStats(
                            decoding_iter=0,
                            avg_decoded_tokens_per_iter=0.0,
                        ),
                    ),
                    error=err,
                )
                rows.append(
                    wire_codec.FrameRow(
                        handle=req_state.handle,
                        tokens=[],
                        finish=pb.common_pb2.FINISH_REASON_ERROR,
                        row_flags=(
                            wire_codec.ROW_FLAG_SEQ_FINAL
                            | wire_codec.ROW_FLAG_REQUEST_DONE
                            | wire_codec.ROW_FLAG_HAS_EXTRA
                        ),
                        extra=extra,
                    )
                )
            if rows:
                sess.enqueue_rows(rows, self._next_iter())
            sess.enqueue_notice(
                pb.session_pb2.SessionNotice(
                    kind=pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD,
                    message=reason,
                )
            )

    def _cancel_request_state(self, req_state: _InflightRequest, reason: int) -> None:
        if req_state.terminal_emitted:
            return
        if req_state.cancelled_reason == pb.common_pb2.CANCEL_REASON_UNSPECIFIED:
            req_state.cancelled_reason = reason
        if req_state.engine_handle is not None:
            abort_fn = getattr(req_state.engine_handle, "abort", None)
            if callable(abort_fn):
                try:
                    abort_fn()
                except Exception as exc:
                    logger.warning("abort failed for handle=%s: %s", req_state.handle, exc)
        if req_state.task is not None and not req_state.task.done():
            req_state.task.cancel()

    async def _submit_to_engine_async(self, mapped: MappedRequest) -> Any:
        """Decode raw media items when running against a real multimodal TRT-LLM engine, then submit."""
        decoded_media = None
        mm = mapped.multimodal_input
        if (
            mm is not None
            and mm.media_items
            and getattr(self._llm, "input_processor", None) is not None
        ):
            from tensorrt_llm.inputs.registry import BaseMultimodalInputProcessor

            if isinstance(self._llm.input_processor, BaseMultimodalInputProcessor):
                decoded_media = await _decode_media_items_for_llm(mm, self._llm)
        return self._submit_to_engine(mapped, decoded_media=decoded_media)

    def _submit_to_engine(
        self,
        mapped: MappedRequest,
        *,
        decoded_media: tuple[dict[str, list[Any]], dict[str, list[Any]], list[dict[str, Any]]]
        | None = None,
    ) -> Any:
        """Invoke ``llm.generate_async`` adapting to real TRT-LLM or FakeLLM signatures."""
        inputs = _build_engine_inputs(mapped, decoded_media=decoded_media)
        kwargs: dict[str, Any] = {
            "sampling_params": mapped.sampling_params,
            "streaming": True,  # Server drives streaming vs non-streaming row emission.
            "lora_request": mapped.lora_request,
            "kv_cache_retention_config": mapped.kv_cache_retention_config,
            "disaggregated_params": mapped.disaggregated_params,
            "trace_headers": mapped.trace_headers,
            "scheduling_params": mapped.scheduling_params,
            "conversation_params": mapped.conversation_params,
            "cache_salt": mapped.cache_salt,
            "priority": mapped.priority,
            "kv_hints": mapped.kv_hints,
        }
        # Only pass extra optional kwargs that the target generate_async accepts (keeps compatibility
        # with both real AsyncLLM/LLM and minimal fake engines).
        gen_fn = self._llm.generate_async
        try:
            return gen_fn(inputs, **kwargs)
        except TypeError:
            import inspect

            sig = inspect.signature(gen_fn)
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                raise
            filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
            return gen_fn(inputs, **filtered)

    async def _run_request(self, sess: _SessionState, req_state: _InflightRequest) -> None:
        """Drive one accepted request from engine async stream into ``sess`` columnar rows."""
        mapped = req_state.mapped
        handle = req_state.handle
        is_ctx_only = mapped.phase == pb.common_pb2.PHASE_CONTEXT_ONLY
        is_beam = mapped.beam_width > 1
        expected_seqs = mapped.num_return_beams if is_beam else mapped.num_sequences

        sent_token_counts: dict[int, int] = {}
        first_row_sent: set[int] = set()
        finished_seqs: set[int] = set()
        prompt_info_sent = False
        first_token_ns: int | None = None
        last_token_ns: int | None = None
        first_iter: int | None = None
        last_iter: int = 0
        last_decoding_iter = 0
        last_cached_tokens = 0
        last_prompt_len = len(mapped.prompt_tokens)
        last_completion_counts: dict[int, int] = {}

        def _make_prompt_info(
            result: Any,
            output: Any,
            all_tokens: list[int],
        ) -> tuple[Any, list[Any]]:
            """Return (primary PromptInfo, extra continuation PromptLogprobs chunks)."""
            prompt_toks = list(getattr(result, "prompt_token_ids", None) or mapped.prompt_tokens)
            nonlocal last_prompt_len
            last_prompt_len = len(prompt_toks)
            pi = pb.output_pb2.PromptInfo(
                engine_request_id=req_state.engine_request_id,
                prompt_len=len(prompt_toks),
                max_tokens=mapped.effective_max_tokens,
                max_tokens_clamped=mapped.max_tokens_clamped,
            )
            if (
                is_ctx_only or mapped.return_expanded_prompt
            ) and prompt_toks != mapped.prompt_tokens:
                pi.expanded_prompt_tokens.extend(int(t) for t in prompt_toks)

            # PI-06: gen-first prefill_usage on GENERATION_ONLY.
            if (
                mapped.phase == pb.common_pb2.PHASE_GENERATION_ONLY
                and mapped.parsed_handoff is not None
                and mapped.parsed_handoff.schedule_style
                == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
            ):
                ctx_u = getattr(getattr(output, "disaggregated_params", None), "ctx_usage", None)
                if isinstance(ctx_u, dict):
                    pi.prefill_usage.CopyFrom(
                        pb.common_pb2.PrefillUsage(
                            prompt_tokens=int(ctx_u.get("prompt_tokens", len(prompt_toks))),
                            cached_tokens=int(ctx_u.get("cached_tokens", 0)),
                        )
                    )

            # PI-07: prompt-aligned tensors (context_logits, encoder_output, additional_context).
            ctx_logits = getattr(result, "context_logits", None)
            if mapped.want_context_logits and ctx_logits is not None:
                pi.tensors.append(
                    encode_output_tensor(
                        ctx_logits,
                        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_CONTEXT_LOGITS,
                        token_begin=0,
                        token_end=len(prompt_toks),
                        blob_store=self._blob_store,
                        session_id=sess.session_id,
                        handle=handle,
                        preferred_deliveries=sess.preferred_deliveries,
                        max_inline_bytes=int(sess.limits.max_inline_tensor_bytes),
                    )
                )
            enc_out = getattr(result, "encoder_output", None)
            if mapped.want_encoder_output and enc_out is not None:
                enc_len = len(mapped.encoder_input_tokens or prompt_toks)
                pi.tensors.append(
                    encode_output_tensor(
                        enc_out,
                        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ENCODER_OUTPUT,
                        token_begin=0,
                        token_end=enc_len,
                        blob_store=self._blob_store,
                        session_id=sess.session_id,
                        handle=handle,
                        preferred_deliveries=sess.preferred_deliveries,
                        max_inline_bytes=int(sess.limits.max_inline_tensor_bytes),
                    )
                )
            add_ctx = getattr(output, "additional_context_outputs", None) or {}
            for name in mapped.want_additional_context:
                if name in add_ctx and add_ctx[name] is not None:
                    pi.tensors.append(
                        encode_output_tensor(
                            add_ctx[name],
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_CONTEXT,
                            name=name,
                            token_begin=0,
                            token_end=len(prompt_toks),
                            blob_store=self._blob_store,
                            session_id=sess.session_id,
                            handle=handle,
                            preferred_deliveries=sess.preferred_deliveries,
                            max_inline_bytes=int(sess.limits.max_inline_tensor_bytes),
                        )
                    )

            # PI-05: prompt_logprobs (with chunking if > max_frame_bytes).
            cont_chunks: list[Any] = []
            if mapped.want_prompt_logprobs is not None:
                raw_plp = getattr(output, "prompt_logprobs", None) or getattr(
                    result, "prompt_logprobs", None
                )
                if raw_plp:
                    plp_start = int(getattr(output, "prompt_logprobs_start", 0) or 0)
                    chunks = build_prompt_logprobs_chunks(
                        prompt_toks,
                        raw_plp,
                        first_gen_token=all_tokens[0] if all_tokens else None,
                        want_top_k=mapped.want_prompt_logprobs,
                        want_rank=mapped.want_logprob_rank,
                        max_frame_bytes=int(sess.limits.max_frame_bytes),
                        start_offset=plp_start,
                        blob_store=self._blob_store,
                        session_id=sess.session_id,
                        handle=handle,
                        preferred_deliveries=sess.preferred_deliveries,
                    )
                    if chunks:
                        pi.prompt_logprobs.CopyFrom(chunks[0])
                        cont_chunks = chunks[1:]
            return pi, cont_chunks

        def _make_final_info(
            result: Any,
            output: Any,
            seq_idx: int,
            comp_tokens: int,
            cached_toks: int,
            dec_iter: int,
            *,
            cancel_reason: int = pb.common_pb2.CANCEL_REASON_UNSPECIFIED,
            is_context_done: bool = False,
        ) -> Any:
            avg_tpi = getattr(result, "avg_decoded_tokens_per_iter", None)
            if avg_tpi is None:
                avg_tpi = float(comp_tokens / dec_iter) if dec_iter > 0 else 0.0
            fi = pb.output_pb2.FinalInfo(
                usage=pb.output_pb2.Usage(
                    prompt_tokens=last_prompt_len,
                    completion_tokens=0 if is_context_done else comp_tokens,
                    cached_tokens=cached_toks,
                ),
                decoding=pb.output_pb2.DecodingStats(
                    decoding_iter=dec_iter,
                    avg_decoded_tokens_per_iter=float(avg_tpi),
                ),
                cancel_reason=cancel_reason,
            )
            if is_context_done:
                fi.prefill_usage.CopyFrom(
                    pb.common_pb2.PrefillUsage(
                        prompt_tokens=last_prompt_len,
                        cached_tokens=cached_toks,
                    )
                )
            elif (
                mapped.phase == pb.common_pb2.PHASE_GENERATION_ONLY
                and mapped.parsed_handoff is not None
                and mapped.parsed_handoff.schedule_style
                == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
            ):
                ctx_u = getattr(getattr(output, "disaggregated_params", None), "ctx_usage", None)
                if isinstance(ctx_u, dict):
                    fi.prefill_usage.CopyFrom(
                        pb.common_pb2.PrefillUsage(
                            prompt_tokens=int(ctx_u.get("prompt_tokens", last_prompt_len)),
                            cached_tokens=int(ctx_u.get("cached_tokens", cached_toks)),
                        )
                    )

            spec_stats = build_spec_stats(result, output)
            if spec_stats is not None:
                fi.spec.CopyFrom(spec_stats)

            if mapped.want_perf:
                fi.timing.CopyFrom(
                    build_request_timing(
                        output,
                        host_accept_ns=req_state.host_accept_ns,
                        first_token_ns=first_token_ns,
                        last_token_ns=last_token_ns,
                        first_iter=first_iter or last_iter,
                        last_iter=last_iter,
                    )
                )
            if mapped.want_time_breakdown:
                tb = build_time_breakdown(output, host_accept_ns=req_state.host_accept_ns)
                if tb is not None:
                    fi.time_breakdown.CopyFrom(tb)

            # FI-07: non-streaming generation logits, additional_generation, and routed_experts.
            if not mapped.streaming:
                gen_logits = getattr(output, "generation_logits", None)
                if mapped.want_generation_logits and gen_logits is not None:
                    fi.tensors.append(
                        encode_output_tensor(
                            gen_logits,
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                            token_begin=0,
                            token_end=comp_tokens,
                            blob_store=self._blob_store,
                            session_id=sess.session_id,
                            handle=handle,
                            preferred_deliveries=sess.preferred_deliveries,
                            max_inline_bytes=int(sess.limits.max_inline_tensor_bytes),
                        )
                    )
                add_gen = getattr(output, "additional_generation_outputs", None) or {}
                for name in mapped.want_additional_generation:
                    if name in add_gen and add_gen[name] is not None:
                        fi.tensors.append(
                            encode_output_tensor(
                                add_gen[name],
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION,
                                name=name,
                                token_begin=0,
                                token_end=comp_tokens,
                                blob_store=self._blob_store,
                                session_id=sess.session_id,
                                handle=handle,
                                preferred_deliveries=sess.preferred_deliveries,
                                max_inline_bytes=int(sess.limits.max_inline_tensor_bytes),
                            )
                        )
            # ROUTED_EXPERTS is always delivered once on SEQ_FINAL (default non-streaming).
            routed = getattr(output, "routed_experts", None)
            if mapped.want_routed_experts and routed is not None:
                fi.tensors.append(
                    encode_output_tensor(
                        routed,
                        kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS,
                        token_begin=0,
                        token_end=max(0, last_prompt_len + comp_tokens - 1),
                        blob_store=self._blob_store,
                        session_id=sess.session_id,
                        handle=handle,
                        preferred_deliveries=sess.preferred_deliveries,
                        max_inline_bytes=int(sess.limits.max_inline_tensor_bytes),
                    )
                )

            diag_dict = getattr(output, "diag", None)
            if isinstance(diag_dict, dict) and diag_dict:
                fi.diag.CopyFrom(wire_codec.dict_to_typed_extension("diag", diag_dict))
            return fi

        try:
            if req_state.engine_handle is None:
                if (
                    sess.closed
                    or self._engine_dead
                    or req_state.cancelled_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                ):
                    raise asyncio.CancelledError()
                req_state.engine_handle = await self._submit_to_engine_async(mapped)
                if (
                    sess.closed
                    or self._engine_dead
                    or req_state.cancelled_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                ):
                    abort_fn = getattr(req_state.engine_handle, "abort", None)
                    if callable(abort_fn):
                        try:
                            abort_fn()
                        except Exception as exc:
                            logger.warning("abort failed for handle=%s: %s", handle, exc)
                    raise asyncio.CancelledError()
            async for result in req_state.engine_handle:
                if sess.closed or self._engine_dead:
                    return
                iter_no = int(getattr(result, "iter", 0) or 0) or self._next_iter()
                if first_iter is None:
                    first_iter = iter_no
                last_iter = iter_no

                err_val = getattr(result, "error", None)
                if err_val:
                    req_state.terminal_emitted = True
                    err_code = pb.common_pb2.ERROR_CODE_INTERNAL
                    if isinstance(err_val, pb.common_pb2.ErrorInfo):
                        err_info = err_val
                    else:
                        msg_str = str(err_val)
                        if (
                            "timeout" in msg_str.lower()
                            and mapped.phase == pb.common_pb2.PHASE_GENERATION_ONLY
                        ):
                            err_code = pb.common_pb2.ERROR_CODE_KV_TRANSFER_TIMEOUT
                        err_info = pb.common_pb2.ErrorInfo(
                            code=err_code,
                            retry_scope=_submit_retry_scope_for_phase(mapped.phase),
                            message=msg_str,
                        )
                    fi = pb.output_pb2.FinalInfo(
                        usage=pb.output_pb2.Usage(
                            prompt_tokens=last_prompt_len,
                            completion_tokens=sum(last_completion_counts.values()),
                            cached_tokens=last_cached_tokens,
                        ),
                        decoding=pb.output_pb2.DecodingStats(
                            decoding_iter=last_decoding_iter,
                            avg_decoded_tokens_per_iter=0.0,
                        ),
                    )
                    row = wire_codec.FrameRow(
                        handle=handle,
                        tokens=[],
                        finish=pb.common_pb2.FINISH_REASON_ERROR,
                        row_flags=(
                            wire_codec.ROW_FLAG_SEQ_FINAL
                            | wire_codec.ROW_FLAG_REQUEST_DONE
                            | wire_codec.ROW_FLAG_HAS_EXTRA
                        ),
                        extra=pb.output_pb2.RowExtra(final_info=fi, error=err_info),
                    )
                    sess.enqueue_rows([row], iter_no)
                    return

                outputs = list(getattr(result, "outputs", None) or ())
                if not outputs:
                    continue

                res_dec_iter = int(getattr(result, "decoding_iter", 0) or 0)
                if res_dec_iter > 0:
                    last_decoding_iter = res_dec_iter
                res_cached = int(getattr(result, "cached_tokens", 0) or 0)
                if res_cached > 0:
                    last_cached_tokens = res_cached

                # Non-streaming mode waits until the engine reports finished (or all seqs finish).
                if not mapped.streaming and not getattr(result, "finished", False):
                    all_have_fr = all(
                        getattr(o, "finish_reason", None) is not None for o in outputs
                    )
                    if not all_have_fr:
                        continue

                batch_rows: list[wire_codec.FrameRow] = []
                cont_plp_rows: list[wire_codec.FrameRow] = []
                now_ns = time.monotonic_ns()

                for out_idx, output in enumerate(outputs):
                    seq_idx = int(getattr(output, "index", out_idx))
                    if seq_idx in finished_seqs:
                        continue

                    all_tokens = [int(t) for t in (getattr(output, "token_ids", None) or ())]
                    last_completion_counts[seq_idx] = len(all_tokens)
                    out_cached = int(getattr(output, "cached_tokens", res_cached) or 0)
                    out_dec_iter = int(getattr(output, "decoding_iter", res_dec_iter) or 0)
                    if out_dec_iter == 0 and all_tokens:
                        out_dec_iter = len(all_tokens)
                    last_decoding_iter = max(last_decoding_iter, out_dec_iter)
                    last_cached_tokens = max(last_cached_tokens, out_cached)

                    # Context-only disagg leg -> CONTEXT_DONE row with unsigned SignedHandoff.
                    if is_ctx_only:
                        out_disagg = getattr(output, "disaggregated_params", None)
                        has_handoff = out_disagg is not None and (
                            getattr(out_disagg, "ctx_request_id", None) is not None
                            or getattr(out_disagg, "disagg_request_id", None) is not None
                            or getattr(out_disagg, "ctx_info_endpoint", None)
                            or getattr(out_disagg, "opaque_state", None)
                        )
                        if not has_handoff and not getattr(result, "finished", False):
                            continue
                        if first_token_ns is None:
                            first_token_ns = now_ns
                        last_token_ns = now_ns

                        extra = pb.output_pb2.RowExtra()
                        flags = (
                            wire_codec.ROW_FLAG_FIRST_ROW
                            | wire_codec.ROW_FLAG_SEQ_FINAL
                            | wire_codec.ROW_FLAG_REQUEST_DONE
                            | wire_codec.ROW_FLAG_HAS_EXTRA
                        )
                        if not prompt_info_sent:
                            pi, cont_chunks = _make_prompt_info(result, output, all_tokens)
                            extra.prompt_info.CopyFrom(pi)
                            prompt_info_sent = True
                            for ch in cont_chunks:
                                cont_plp_rows.append(
                                    wire_codec.FrameRow(
                                        handle=handle,
                                        seq=0,
                                        tokens=[],
                                        finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                                        row_flags=wire_codec.ROW_FLAG_HAS_EXTRA,
                                        extra=pb.output_pb2.RowExtra(
                                            prompt_info=pb.output_pb2.PromptInfo(prompt_logprobs=ch)
                                        ),
                                    )
                                )
                        extra.final_info.CopyFrom(
                            _make_final_info(
                                result,
                                output,
                                seq_idx,
                                len(all_tokens),
                                out_cached,
                                out_dec_iter,
                                is_context_done=True,
                            )
                        )
                        cap_d = self._capabilities.disagg
                        prompt_toks_out = list(
                            getattr(result, "prompt_token_ids", None) or mapped.prompt_tokens
                        )
                        expanded = (
                            prompt_toks_out if prompt_toks_out != mapped.prompt_tokens else None
                        )
                        signed_ho = build_signed_handoff(
                            out_disagg or mapped.disaggregated_params,
                            ctx_instance_id=cap_d.instance_id,
                            transfer_backend=cap_d.transfer_backend,
                            expanded_prompt_tokens=expanded,
                            handoff_ttl_ms=int(cap_d.handoff_ttl_ms),
                        )
                        extra.handoff.CopyFrom(signed_ho)
                        self.disagg_counters.context_done_emitted += 1
                        self.notify_counters_changed()
                        finished_seqs.add(seq_idx)
                        req_state.terminal_emitted = True
                        # CONTEXT_DONE row carries no tokens (common.proto:64).
                        batch_rows.append(
                            wire_codec.FrameRow(
                                handle=handle,
                                seq=seq_idx,
                                tokens=[],
                                finish=pb.common_pb2.FINISH_REASON_CONTEXT_DONE,
                                row_flags=flags,
                                decoding_iter=out_dec_iter if mapped.want_decoding_stats else 0,
                                cached_tokens=out_cached,
                                extra=extra,
                            )
                        )
                        break

                    # Normal (AGGREGATED / GENERATION_ONLY) sequence row.
                    prev_sent = sent_token_counts.get(seq_idx, 0)
                    explicit_replace = getattr(output, "replace_from", None)
                    if is_beam:
                        replace_from = int(explicit_replace) if explicit_replace is not None else 0
                        row_tokens = all_tokens[replace_from:]
                        lp_slice_start = replace_from
                    else:
                        replace_from = wire_codec.NO_REPLACE_FROM
                        row_tokens = all_tokens[prev_sent:]
                        lp_slice_start = prev_sent

                    if row_tokens:
                        if first_token_ns is None:
                            first_token_ns = now_ns
                        last_token_ns = now_ns

                    fr, stop_index = resolve_finish_reason(
                        output,
                        mapped,
                        all_tokens,
                        cancel_reason=req_state.cancelled_reason,
                    )
                    if fr == pb.common_pb2.FINISH_REASON_NOT_FINISHED and getattr(
                        result, "finished", False
                    ):
                        # Engine marked whole result finished without per-output finish_reason.
                        fr = (
                            pb.common_pb2.FINISH_REASON_CANCELLED
                            if req_state.cancelled_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                            else pb.common_pb2.FINISH_REASON_LENGTH
                        )

                    is_seq_final = fr != pb.common_pb2.FINISH_REASON_NOT_FINISHED
                    if not row_tokens and not is_seq_final and seq_idx in first_row_sent:
                        continue

                    sent_token_counts[seq_idx] = len(all_tokens)

                    flags = wire_codec.ROW_FLAG_NONE
                    extra = pb.output_pb2.RowExtra()
                    has_extra = False

                    if seq_idx not in first_row_sent:
                        first_row_sent.add(seq_idx)
                        flags |= wire_codec.ROW_FLAG_FIRST_ROW
                        if seq_idx == 0 and not prompt_info_sent:
                            pi, cont_chunks = _make_prompt_info(result, output, all_tokens)
                            extra.prompt_info.CopyFrom(pi)
                            has_extra = True
                            prompt_info_sent = True
                            for ch in cont_chunks:
                                cont_plp_rows.append(
                                    wire_codec.FrameRow(
                                        handle=handle,
                                        seq=0,
                                        tokens=[],
                                        finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                                        row_flags=wire_codec.ROW_FLAG_HAS_EXTRA,
                                        extra=pb.output_pb2.RowExtra(
                                            prompt_info=pb.output_pb2.PromptInfo(prompt_logprobs=ch)
                                        ),
                                    )
                                )

                    # Streaming output-aligned tensors (always on RowExtra.tensors[], even on SEQ_FINAL).
                    if mapped.streaming and row_tokens:
                        tok_begin = lp_slice_start
                        tok_end = len(all_tokens)
                        gen_logits_step = getattr(output, "generation_logits_diff", None)
                        if gen_logits_step is None:
                            gen_logits_step = getattr(output, "generation_logits", None)
                        if mapped.want_generation_logits and gen_logits_step is not None:
                            out_tensor = append_streaming_tensor_slice(
                                gen_logits_step,
                                segments=sess.streaming_segments,
                                handle=handle,
                                seq=seq_idx,
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                                name=None,
                                token_begin=tok_begin,
                                token_end=tok_end,
                                blob_store=self._blob_store,
                                session_id=sess.session_id,
                                replace_from=replace_from,
                            )
                            extra.tensors.append(out_tensor)
                            has_extra = True
                        add_gen = getattr(output, "additional_generation_outputs", None) or {}
                        for name in mapped.want_additional_generation:
                            if name in add_gen and add_gen[name] is not None:
                                out_tensor = append_streaming_tensor_slice(
                                    add_gen[name],
                                    segments=sess.streaming_segments,
                                    handle=handle,
                                    seq=seq_idx,
                                    kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION,
                                    name=name,
                                    token_begin=tok_begin,
                                    token_end=tok_end,
                                    blob_store=self._blob_store,
                                    session_id=sess.session_id,
                                    replace_from=replace_from,
                                )
                                extra.tensors.append(out_tensor)
                                has_extra = True

                    # Logprobs columns (aligned with row_tokens).
                    lp_sampled = None
                    lp_rank = None
                    lp_topk = None
                    if mapped.want_logprobs is not None and row_tokens:
                        raw_lp = getattr(output, "logprobs", None)
                        if raw_lp is not None:
                            raw_slice = list(raw_lp)[
                                lp_slice_start : lp_slice_start + len(row_tokens)
                            ]
                        else:
                            raw_slice = None
                        lp_sampled, lp_rank, lp_topk = extract_token_logprobs(
                            row_tokens,
                            raw_slice,
                            want_top_k=mapped.want_logprobs,
                            want_rank=mapped.want_logprob_rank,
                        )

                    cum_lp = getattr(output, "cumulative_logprob", None)
                    if cum_lp is not None:
                        cum_lp = float(cum_lp)
                        if math.isnan(cum_lp):
                            cum_lp = None

                    if is_seq_final:
                        finished_seqs.add(seq_idx)
                        flags |= wire_codec.ROW_FLAG_SEQ_FINAL
                        extra.final_info.CopyFrom(
                            _make_final_info(
                                result,
                                output,
                                seq_idx,
                                len(all_tokens),
                                out_cached,
                                out_dec_iter,
                                cancel_reason=(
                                    req_state.cancelled_reason
                                    if fr == pb.common_pb2.FINISH_REASON_CANCELLED
                                    else pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                                ),
                            )
                        )
                        has_extra = True

                    if has_extra:
                        flags |= wire_codec.ROW_FLAG_HAS_EXTRA

                    batch_rows.append(
                        wire_codec.FrameRow(
                            handle=handle,
                            seq=seq_idx,
                            tokens=row_tokens,
                            finish=fr,
                            row_flags=flags,
                            stop_index=stop_index,
                            replace_from=replace_from,
                            cum_logprob=cum_lp,
                            decoding_iter=out_dec_iter if mapped.want_decoding_stats else 0,
                            cached_tokens=out_cached,
                            lp_sampled=lp_sampled,
                            lp_rank=lp_rank,
                            lp_topk=lp_topk,
                            extra=extra if has_extra else None,
                        )
                    )

                # Mark REQUEST_DONE on the final row of the request.
                if (
                    not is_ctx_only
                    and batch_rows
                    and (len(finished_seqs) >= expected_seqs or getattr(result, "finished", False))
                ):
                    batch_rows[-1].row_flags |= wire_codec.ROW_FLAG_REQUEST_DONE
                    req_state.terminal_emitted = True

                # Enqueue primary rows first, then any continuation PromptLogprobs chunks
                # (if this was the terminal row, emit continuation chunks *before* SEQ_FINAL / REQUEST_DONE).
                if cont_plp_rows:
                    if batch_rows and (
                        (batch_rows[-1].row_flags & wire_codec.ROW_FLAG_REQUEST_DONE)
                        or (batch_rows[0].row_flags & wire_codec.ROW_FLAG_SEQ_FINAL)
                    ):
                        # Split FIRST_ROW + PromptInfo into a dedicated non-final row so all
                        # continuation PromptLogprobs chunks precede any SEQ_FINAL / REQUEST_DONE row
                        # regardless of len(batch_rows) (single or multi-sequence / beam).
                        if (
                            batch_rows[0].row_flags & wire_codec.ROW_FLAG_FIRST_ROW
                            and batch_rows[0].extra is not None
                            and batch_rows[0].extra.HasField("prompt_info")
                        ):
                            orig = batch_rows[0]
                            first_extra = pb.output_pb2.RowExtra(prompt_info=orig.extra.prompt_info)
                            first_row = wire_codec.FrameRow(
                                handle=orig.handle,
                                seq=orig.seq,
                                tokens=[],
                                finish=pb.common_pb2.FINISH_REASON_NOT_FINISHED,
                                row_flags=wire_codec.ROW_FLAG_FIRST_ROW
                                | wire_codec.ROW_FLAG_HAS_EXTRA,
                                extra=first_extra,
                            )
                            orig.extra.ClearField("prompt_info")
                            orig.row_flags &= ~wire_codec.ROW_FLAG_FIRST_ROW
                            # Enqueue each PromptLogprobs chunk in its own outbox item so each
                            # can respect max_frame_bytes cleanly.
                            sess.enqueue_rows([first_row], iter_no)
                            for c_row in cont_plp_rows:
                                sess.enqueue_rows([c_row], iter_no)
                            sess.enqueue_rows(batch_rows, iter_no)
                        else:
                            for c_row in cont_plp_rows:
                                sess.enqueue_rows([c_row], iter_no)
                            sess.enqueue_rows(batch_rows, iter_no)
                    else:
                        sess.enqueue_rows(batch_rows, iter_no)
                        for c_row in cont_plp_rows:
                            sess.enqueue_rows([c_row], iter_no)
                elif batch_rows:
                    sess.enqueue_rows(batch_rows, iter_no)

                if req_state.terminal_emitted:
                    if (
                        self._leg_durations_writer is not None
                        and mapped.disaggregated_params is not None
                    ):
                        try:
                            from tensorrt_llm.grpc.openengine.streaming import leg_durations_record

                            rec = leg_durations_record(
                                result, mapped.disaggregated_params, mapped.request_id
                            )
                            if rec is not None:
                                self._leg_durations_writer.submit(rec)
                        except Exception:
                            pass
                    return

            # Stream ended without terminal row -> synthesize CANCELLED or ERROR.
            if not req_state.terminal_emitted and not sess.closed:
                req_state.terminal_emitted = True
                if req_state.cancelled_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED:
                    fr = pb.common_pb2.FINISH_REASON_CANCELLED
                    extra = pb.output_pb2.RowExtra(
                        final_info=pb.output_pb2.FinalInfo(
                            usage=pb.output_pb2.Usage(
                                prompt_tokens=last_prompt_len,
                                completion_tokens=sum(last_completion_counts.values()),
                                cached_tokens=last_cached_tokens,
                            ),
                            decoding=pb.output_pb2.DecodingStats(
                                decoding_iter=last_decoding_iter,
                                avg_decoded_tokens_per_iter=0.0,
                            ),
                            cancel_reason=req_state.cancelled_reason,
                        )
                    )
                else:
                    fr = pb.common_pb2.FINISH_REASON_ERROR
                    extra = pb.output_pb2.RowExtra(
                        final_info=pb.output_pb2.FinalInfo(
                            usage=pb.output_pb2.Usage(
                                prompt_tokens=last_prompt_len,
                                completion_tokens=sum(last_completion_counts.values()),
                                cached_tokens=last_cached_tokens,
                            ),
                            decoding=pb.output_pb2.DecodingStats(
                                decoding_iter=last_decoding_iter,
                                avg_decoded_tokens_per_iter=0.0,
                            ),
                        ),
                        error=pb.common_pb2.ErrorInfo(
                            code=pb.common_pb2.ERROR_CODE_INTERNAL,
                            retry_scope=_submit_retry_scope_for_phase(mapped.phase),
                            message="engine stream terminated without a final output",
                        ),
                    )
                sess.enqueue_rows(
                    [
                        wire_codec.FrameRow(
                            handle=handle,
                            tokens=[],
                            finish=fr,
                            row_flags=(
                                wire_codec.ROW_FLAG_SEQ_FINAL
                                | wire_codec.ROW_FLAG_REQUEST_DONE
                                | wire_codec.ROW_FLAG_HAS_EXTRA
                            ),
                            extra=extra,
                        )
                    ],
                    self._next_iter(),
                )
        except asyncio.CancelledError:
            if (
                not req_state.terminal_emitted
                and not sess.closed
                and not sess.slow_consumer_tripped
                and not self._engine_dead
            ):
                req_state.terminal_emitted = True
                reason = (
                    req_state.cancelled_reason
                    if req_state.cancelled_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                    else pb.common_pb2.CANCEL_REASON_SHUTDOWN
                )
                extra = pb.output_pb2.RowExtra(
                    final_info=pb.output_pb2.FinalInfo(
                        usage=pb.output_pb2.Usage(
                            prompt_tokens=last_prompt_len,
                            completion_tokens=sum(last_completion_counts.values()),
                            cached_tokens=last_cached_tokens,
                        ),
                        decoding=pb.output_pb2.DecodingStats(
                            decoding_iter=last_decoding_iter,
                            avg_decoded_tokens_per_iter=0.0,
                        ),
                        cancel_reason=reason,
                    )
                )
                sess.enqueue_rows(
                    [
                        wire_codec.FrameRow(
                            handle=handle,
                            tokens=[],
                            finish=pb.common_pb2.FINISH_REASON_CANCELLED,
                            row_flags=(
                                wire_codec.ROW_FLAG_SEQ_FINAL
                                | wire_codec.ROW_FLAG_REQUEST_DONE
                                | wire_codec.ROW_FLAG_HAS_EXTRA
                            ),
                            extra=extra,
                        )
                    ],
                    self._next_iter(),
                )
        except BlobQuotaExceededError as exc:
            if not req_state.terminal_emitted and not sess.closed:
                req_state.terminal_emitted = True
                extra = pb.output_pb2.RowExtra(
                    final_info=pb.output_pb2.FinalInfo(
                        usage=pb.output_pb2.Usage(
                            prompt_tokens=last_prompt_len,
                            completion_tokens=sum(last_completion_counts.values()),
                            cached_tokens=last_cached_tokens,
                        ),
                        decoding=pb.output_pb2.DecodingStats(
                            decoding_iter=last_decoding_iter,
                            avg_decoded_tokens_per_iter=0.0,
                        ),
                    ),
                    error=pb.common_pb2.ErrorInfo(
                        code=pb.common_pb2.ERROR_CODE_OVERLOADED,
                        retry_scope=_submit_retry_scope_for_phase(mapped.phase),
                        field="output.tensors",
                        message=str(exc),
                    ),
                )
                sess.enqueue_rows(
                    [
                        wire_codec.FrameRow(
                            handle=handle,
                            tokens=[],
                            finish=pb.common_pb2.FINISH_REASON_ERROR,
                            row_flags=(
                                wire_codec.ROW_FLAG_SEQ_FINAL
                                | wire_codec.ROW_FLAG_REQUEST_DONE
                                | wire_codec.ROW_FLAG_HAS_EXTRA
                            ),
                            extra=extra,
                        )
                    ],
                    self._next_iter(),
                )
        except Exception as exc:
            logger.exception("Unhandled error streaming request handle=%s", handle)
            if not req_state.terminal_emitted and not sess.closed:
                req_state.terminal_emitted = True
                extra = pb.output_pb2.RowExtra(
                    final_info=pb.output_pb2.FinalInfo(
                        usage=pb.output_pb2.Usage(
                            prompt_tokens=last_prompt_len,
                            completion_tokens=sum(last_completion_counts.values()),
                            cached_tokens=last_cached_tokens,
                        ),
                        decoding=pb.output_pb2.DecodingStats(
                            decoding_iter=last_decoding_iter,
                            avg_decoded_tokens_per_iter=0.0,
                        ),
                    ),
                    error=pb.common_pb2.ErrorInfo(
                        code=pb.common_pb2.ERROR_CODE_INTERNAL,
                        retry_scope=_submit_retry_scope_for_phase(mapped.phase),
                        message=str(exc),
                    ),
                )
                sess.enqueue_rows(
                    [
                        wire_codec.FrameRow(
                            handle=handle,
                            tokens=[],
                            finish=pb.common_pb2.FINISH_REASON_ERROR,
                            row_flags=(
                                wire_codec.ROW_FLAG_SEQ_FINAL
                                | wire_codec.ROW_FLAG_REQUEST_DONE
                                | wire_codec.ROW_FLAG_HAS_EXTRA
                            ),
                            extra=extra,
                        )
                    ],
                    self._next_iter(),
                )
        finally:
            removed = False
            if sess.inflight.get(handle) is req_state:
                del sess.inflight[handle]
                removed = True
            if req_state.disagg_request_id is not None:
                self._active_disagg_ids.discard(req_state.disagg_request_id)
            for seg_key in [k for k in sess.streaming_segments if k[0] == handle]:
                sess.streaming_segments.pop(seg_key, None)
            if removed:
                self.notify_counters_changed()

    def _validate_subagent_affinity_auth(
        self,
        req: Any,
        sess: _SessionState,
    ) -> Any | None:
        """Verify subagent_affinity_id HMAC when subagent_affinity_auth_key is configured."""
        if not self._subagent_affinity_auth_key:
            return None
        if not (req.HasField("sched") and req.sched.HasField("subagent_affinity_id")):
            return None
        parent_id = req.sched.subagent_affinity_id
        conv_id = req.sched.conversation_id if req.sched.HasField("conversation_id") else ""
        if not parent_id.strip() or parent_id != parent_id.strip():
            return pb.common_pb2.ErrorInfo(
                code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
                field="sched.subagent_affinity_id",
                message="Subagent affinity parent ID must be non-empty and trimmed",
            )
        if not conv_id.strip():
            return pb.common_pb2.ErrorInfo(
                code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
                field="sched.conversation_id",
                message="Subagent affinity requires a stable child conversation_id",
            )
        if int(req.phase) != pb.common_pb2.PHASE_CONTEXT_ONLY:
            return pb.common_pb2.ErrorInfo(
                code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
                field="sched.subagent_affinity_id",
                message="Subagent affinity is supported on PHASE_CONTEXT_ONLY requests only",
            )
        sig = sess.metadata_headers.get("x-trtllm-subagent-affinity-auth")
        if not sig:
            return pb.common_pb2.ErrorInfo(
                code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
                field="sched.subagent_affinity_id",
                message="Missing x-trtllm-subagent-affinity-auth metadata for signed subagent affinity",
            )
        model_name = sess.capabilities.model.name if sess.capabilities.HasField("model") else ""
        payload = {
            "purpose": "x-trtllm-subagent-affinity-id",
            "model": model_name,
            "request_id": req.request_id,
            "conversation_id": conv_id,
            "subagent_affinity_id": parent_id,
            "request_type": "context_only",
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        expected = (
            "sha256="
            + hmac.new(
                self._subagent_affinity_auth_key.encode("utf-8"), encoded, hashlib.sha256
            ).hexdigest()
        )
        if not hmac.compare_digest(sig, expected):
            return pb.common_pb2.ErrorInfo(
                code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
                field="sched.subagent_affinity_id",
                message="Invalid internal subagent affinity authentication",
            )
        return None

    async def _handle_submit_batch(self, sess: _SessionState, batch: Any) -> None:
        if batch.consumed_frame_seq:
            sess.advance_progress(int(batch.consumed_frame_seq))
        sess.batch_seq += 1
        batch_seq = sess.batch_seq

        rejected: list[Any] = []
        accepted_pairs: list[tuple[Any, MappedRequest]] = []
        pending_lora_added: list[Any] = []
        batch_handles: set[int] = set()
        batch_disagg_ids: set[int] = set()

        mapper = RequestMapper(
            sess.capabilities,
            blob_store=self._blob_store,
            lora_registry=self._lora_registry,
            logits_processor_registry=self._logits_processor_registry,
            negotiated_deliveries=sess.preferred_deliveries,
            allowed_kv_offload_dir=self._allowed_kv_offload_dir,
        )

        # Phase 1: Validate every request in the batch before launching any engine task (O1).
        for idx, req in enumerate(batch.requests):
            handle = int(req.handle)
            phase = int(req.phase)

            if self._engine_dead:
                rejected.append(
                    pb.common_pb2.RejectedRequest(
                        index=idx,
                        handle=handle,
                        error=pb.common_pb2.ErrorInfo(
                            code=pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                            retry_scope=_submit_retry_scope_for_phase(phase),
                            message=self._engine_dead_reason or "engine dead",
                            engine_fatal=True,
                        ),
                    )
                )
                continue

            if self._draining:
                rejected.append(
                    pb.common_pb2.RejectedRequest(
                        index=idx,
                        handle=handle,
                        error=pb.common_pb2.ErrorInfo(
                            code=pb.common_pb2.ERROR_CODE_DRAINING,
                            retry_scope=_submit_retry_scope_for_phase(phase),
                            message="server is draining",
                        ),
                    )
                )
                continue

            if handle in sess.inflight or handle in batch_handles:
                rejected.append(
                    pb.common_pb2.RejectedRequest(
                        index=idx,
                        handle=handle,
                        error=pb.common_pb2.ErrorInfo(
                            code=pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE,
                            retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
                            field="handle",
                            message=f"duplicate active handle {handle}",
                        ),
                    )
                )
                continue

            if sess.is_soft_overloaded():
                rejected.append(
                    pb.common_pb2.RejectedRequest(
                        index=idx,
                        handle=handle,
                        error=pb.common_pb2.ErrorInfo(
                            code=pb.common_pb2.ERROR_CODE_OVERLOADED,
                            retry_scope=_submit_retry_scope_for_phase(phase),
                            message=(
                                f"session soft unconsumed bytes exceeded "
                                f"({sess.unconsumed_bytes} > {sess.limits.session_soft_unconsumed_bytes})"
                            ),
                        ),
                    )
                )
                continue

            max_inflight = int(sess.limits.max_inflight_requests)
            if max_inflight > 0 and (len(sess.inflight) + len(accepted_pairs)) >= max_inflight:
                rejected.append(
                    pb.common_pb2.RejectedRequest(
                        index=idx,
                        handle=handle,
                        error=pb.common_pb2.ErrorInfo(
                            code=pb.common_pb2.ERROR_CODE_OVERLOADED,
                            retry_scope=_submit_retry_scope_for_phase(phase),
                            message=f"session max_inflight_requests ({max_inflight}) reached",
                        ),
                    )
                )
                continue

            err = validate_request(
                req,
                sess.capabilities,
                sess.limits,
                effective_minor=sess.effective_minor,
                blob_store=self._blob_store,
                session_id=sess.session_id,
                lora_registry=self._lora_registry,
                active_disagg_ids=self._active_disagg_ids | batch_disagg_ids,
                negotiated_deliveries=sess.preferred_deliveries,
                allowed_kv_offload_dir=self._allowed_kv_offload_dir,
            )
            if err is None:
                err = self._validate_subagent_affinity_auth(req, sess)
            if err is not None:
                rejected.append(pb.common_pb2.RejectedRequest(index=idx, handle=handle, error=err))
                continue

            try:
                mapped = mapper.map(req, session_id=sess.session_id)
            except Exception as exc:
                rejected.append(
                    pb.common_pb2.RejectedRequest(
                        index=idx,
                        handle=handle,
                        error=pb.common_pb2.ErrorInfo(
                            code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                            retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
                            message=str(exc),
                        ),
                    )
                )
                continue

            # If LoRA carries path and is new, register it; defer LoraSetChanged broadcast until
            # AFTER SubmitAck is enqueued (O1 ordering).
            if (
                req.HasField("lora")
                and req.lora.HasField("path")
                and self._lora_registry is not None
            ):
                try:
                    info, added = self._lora_registry.register_on_demand(
                        int(req.lora.adapter_id),
                        req.lora.name or f"lora-{req.lora.adapter_id}",
                        req.lora.path,
                        int(req.lora.format),
                    )
                    if added:
                        pending_lora_added.append(info)
                except ValueError as exc:
                    rejected.append(
                        pb.common_pb2.RejectedRequest(
                            index=idx,
                            handle=handle,
                            error=pb.common_pb2.ErrorInfo(
                                code=pb.common_pb2.ERROR_CODE_LORA_CONFLICT,
                                retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
                                field="lora",
                                message=str(exc),
                            ),
                        )
                    )
                    continue
                except OverflowError as exc:
                    rejected.append(
                        pb.common_pb2.RejectedRequest(
                            index=idx,
                            handle=handle,
                            error=pb.common_pb2.ErrorInfo(
                                code=pb.common_pb2.ERROR_CODE_OVERLOADED,
                                retry_scope=_submit_retry_scope_for_phase(phase),
                                field="lora",
                                message=str(exc),
                            ),
                        )
                    )
                    continue
                except (FileNotFoundError, OSError) as exc:
                    rejected.append(
                        pb.common_pb2.RejectedRequest(
                            index=idx,
                            handle=handle,
                            error=pb.common_pb2.ErrorInfo(
                                code=pb.common_pb2.ERROR_CODE_LORA_NOT_LOADED,
                                retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
                                field="lora",
                                message=str(exc),
                            ),
                        )
                    )
                    continue

            batch_handles.add(handle)
            if (
                phase == pb.common_pb2.PHASE_CONTEXT_ONLY
                and mapped.disaggregated_params is not None
                and getattr(mapped.disaggregated_params, "disagg_request_id", None) is not None
            ):
                batch_disagg_ids.add(int(mapped.disaggregated_params.disagg_request_id))
            accepted_pairs.append((req, mapped))

        # Phase 2 (O1 invariant): Enqueue SubmitAck BEFORE LoraSetChanged and before launching tasks.
        ack = pb.common_pb2.SubmitAck(batch_seq=batch_seq, rejected=rejected)
        sess.enqueue_ack(ack)
        if pending_lora_added:
            self.broadcast_lora_set_changed(pb.common_pb2.LoraSetChanged(added=pending_lora_added))

        # Phase 3: Register inflight state and spawn per-request tasks (engine submission + media
        # loading runs inside _run_request so _reader never blocks on slow remote media downloads).
        for _req, mapped in accepted_pairs:
            engine_req_id = self._alloc_engine_req_id()
            req_state = _InflightRequest(
                handle=mapped.handle,
                mapped=mapped,
                host_accept_ns=time.monotonic_ns(),
                engine_request_id=engine_req_id,
            )
            if mapped.phase == pb.common_pb2.PHASE_AGGREGATED:
                self.disagg_counters.accepted_aggregated += 1
            elif mapped.phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
                self.disagg_counters.accepted_context_only += 1
                did = getattr(mapped.disaggregated_params, "disagg_request_id", None)
                if did is not None:
                    req_state.disagg_request_id = int(did)
                    self._active_disagg_ids.add(int(did))
            elif mapped.phase == pb.common_pb2.PHASE_GENERATION_ONLY:
                self.disagg_counters.accepted_generation_only += 1

            sess.inflight[mapped.handle] = req_state
            req_state.task = asyncio.create_task(self._run_request(sess, req_state))
        if accepted_pairs:
            self.notify_counters_changed()

    def _handle_cancel_batch(self, sess: _SessionState, cancel_batch: Any) -> None:
        if cancel_batch.consumed_frame_seq:
            sess.advance_progress(int(cancel_batch.consumed_frame_seq))
        if cancel_batch.all:
            reason = (
                int(cancel_batch.all_reason)
                if cancel_batch.all_reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                else pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
            )
            for req_state in list(sess.inflight.values()):
                self._cancel_request_state(req_state, reason)
            return

        for item in cancel_batch.cancels:
            req_state = sess.inflight.get(int(item.handle))
            if req_state is None:
                continue  # Idempotent no-op for unknown or already completed handles.
            reason = (
                int(item.reason)
                if item.reason != pb.common_pb2.CANCEL_REASON_UNSPECIFIED
                else pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
            )
            self._cancel_request_state(req_state, reason)

    async def Stream(
        self,
        request_iterator: AsyncIterator[Any],
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[Any]:
        # Step 1: Handshake — first ClientMessage MUST be SessionOpen.
        try:
            first_msg = await request_iterator.__anext__()
        except StopAsyncIteration:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "SessionService.Stream closed before SessionOpen",
            )
            return

        if first_msg.WhichOneof("payload") != "open":
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"first ClientMessage must be 'open', got {first_msg.WhichOneof('payload')!r}",
            )
            return

        open_msg = first_msg.open
        client_major = int(open_msg.version.major)
        client_minor = int(open_msg.version.minor)
        if client_major != pb.PROTOCOL_MAJOR:
            await context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"incompatible protocol major version: client={client_major}, server={pb.PROTOCOL_MAJOR}",
            )
            return

        effective_minor = min(client_minor, pb.PROTOCOL_MINOR)
        session_id = self._next_session_id
        self._next_session_id += 1

        filtered_caps = filter_capabilities_for_minor(self._capabilities, effective_minor)
        want = open_msg.want if open_msg.HasField("want") else None
        limits = build_session_limits(
            overrides=self._limits_overrides,
            capabilities=filtered_caps,
            client_max_inline_bytes=int(want.max_inline_tensor_bytes) if want else 0,
        )
        deliveries = _negotiate_deliveries(
            want,
            filtered_caps.tensor if filtered_caps.HasField("tensor") else None,
        )
        want_iter_stats = bool(want.want_iteration_stats) if want else False

        meta_headers: dict[str, str] = {}
        try:
            inv_meta = context.invocation_metadata()
            if inv_meta:
                for k, v in inv_meta:
                    if isinstance(v, str):
                        meta_headers[str(k).lower()] = v
        except Exception:
            pass

        sess = _SessionState(
            self,
            session_id=session_id,
            frontend_label=open_msg.frontend_label,
            effective_minor=effective_minor,
            capabilities=filtered_caps,
            limits=limits,
            preferred_deliveries=deliveries,
            want_iteration_stats=want_iter_stats,
            metadata_headers=meta_headers,
        )
        self._sessions[session_id] = sess
        if want_iter_stats and self._iter_stats_session_id is None:
            self._iter_stats_session_id = session_id

        # Send SessionAccepted as first ServerMessage.
        accepted = pb.session_pb2.SessionAccepted(
            version=pb.common_pb2.ProtocolVersion(
                major=pb.PROTOCOL_MAJOR,
                minor=effective_minor,
            ),
            session_id=session_id,
            capabilities=filtered_caps,
            limits=limits,
            host_clock_ns=time.monotonic_ns(),
        )
        yield pb.session_pb2.ServerMessage(accepted=accepted)

        # Spawn reader task to consume subsequent ClientMessages concurrently with outbound frames.
        reader_error: list[tuple[grpc.StatusCode, str]] = []
        client_eof = asyncio.Event()
        client_disconnected = asyncio.Event()

        def _on_rpc_done(_ctx: Any) -> None:
            if context.cancelled():
                client_disconnected.set()
                sess.outbox_event.set()

        if hasattr(context, "add_done_callback"):
            context.add_done_callback(_on_rpc_done)

        async def _reader() -> None:
            try:
                async for msg in request_iterator:
                    if sess.closed or sess.slow_consumer_tripped:
                        return
                    kind = msg.WhichOneof("payload")
                    if kind == "submit_batch":
                        sb = msg.submit_batch
                        if (
                            limits.max_submit_batch > 0
                            and len(sb.requests) > limits.max_submit_batch
                        ):
                            reader_error.append(
                                (
                                    grpc.StatusCode.INVALID_ARGUMENT,
                                    f"SubmitBatch count {len(sb.requests)} exceeds "
                                    f"max_submit_batch {limits.max_submit_batch}",
                                )
                            )
                            sess.outbox_event.set()
                            return
                        if limits.max_submit_bytes > 0 and sb.ByteSize() > limits.max_submit_bytes:
                            reader_error.append(
                                (
                                    grpc.StatusCode.INVALID_ARGUMENT,
                                    f"SubmitBatch bytes {sb.ByteSize()} exceeds "
                                    f"max_submit_bytes {limits.max_submit_bytes}",
                                )
                            )
                            sess.outbox_event.set()
                            return
                        await self._handle_submit_batch(sess, sb)
                    elif kind == "cancel_batch":
                        self._handle_cancel_batch(sess, msg.cancel_batch)
                    elif kind == "progress":
                        sess.advance_progress(int(msg.progress.consumed_frame_seq))
                    elif kind == "open":
                        reader_error.append(
                            (
                                grpc.StatusCode.INVALID_ARGUMENT,
                                "duplicate SessionOpen on an already opened stream",
                            )
                        )
                        sess.outbox_event.set()
                        return
                    else:
                        reader_error.append(
                            (
                                grpc.StatusCode.INVALID_ARGUMENT,
                                f"unknown or empty ClientMessage payload: {kind!r}",
                            )
                        )
                        sess.outbox_event.set()
                        return
            except asyncio.CancelledError:
                client_disconnected.set()
                raise
            except Exception as exc:
                logger.debug("Session %d reader exited: %s", session_id, exc)
                client_disconnected.set()
            finally:
                if context.cancelled():
                    client_disconnected.set()
                client_eof.set()
                sess.outbox_event.set()

        reader_task = asyncio.create_task(_reader())

        try:
            stall_check_s = max(
                0.02,
                min(0.25, (int(limits.session_stall_timeout_ms) / 1000.0) / 4.0)
                if int(limits.session_stall_timeout_ms) > 0
                else 0.25,
            )
            while True:
                if client_disconnected.is_set() or context.cancelled():
                    return

                if reader_error:
                    code, detail = reader_error[0]
                    await context.abort(code, detail)
                    return

                if sess.check_hard_backpressure():
                    # Hard threshold / stall timeout -> abort UNAVAILABLE without terminal rows.
                    await context.abort(
                        grpc.StatusCode.UNAVAILABLE,
                        sess.slow_consumer_reason or "slow consumer",
                    )
                    return

                out_msg = sess.pop_next_server_message()
                if out_msg is not None:
                    yield out_msg
                    if (
                        out_msg.WhichOneof("payload") == "notice"
                        and out_msg.notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
                    ):
                        return
                    continue

                if client_eof.is_set() and not sess.inflight and not sess.outbox:
                    return

                sess.outbox_event.clear()
                if (
                    sess.outbox
                    or reader_error
                    or sess.slow_consumer_tripped
                    or client_disconnected.is_set()
                    or context.cancelled()
                ):
                    continue
                if client_eof.is_set() and not sess.inflight:
                    return
                try:
                    # Use asyncio.timeout (not asyncio.wait_for) so external gRPC task
                    # cancellation is never swallowed as a TimeoutError in Python 3.11.
                    async with asyncio.timeout(stall_check_s):
                        await sess.outbox_event.wait()
                except TimeoutError:
                    pass
        finally:
            sess.closed = True
            self._sessions.pop(session_id, None)
            if self._iter_stats_session_id == session_id:
                self._iter_stats_session_id = None
                # Promote another subscribed session if any.
                for other_id, other_sess in self._sessions.items():
                    if other_sess.want_iteration_stats and not other_sess.closed:
                        self._iter_stats_session_id = other_id
                        break

            reader_task.cancel()
            await asyncio.gather(reader_task, return_exceptions=True)

            # Cancel all remaining in-flight requests and await their cleanup.
            tasks_to_wait: list[asyncio.Task[Any]] = []
            for req_state in list(sess.inflight.values()):
                self._cancel_request_state(
                    req_state, pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
                )
                if req_state.task is not None:
                    tasks_to_wait.append(req_state.task)
                if req_state.disagg_request_id is not None:
                    self._active_disagg_ids.discard(req_state.disagg_request_id)
            if tasks_to_wait:
                await asyncio.gather(*tasks_to_wait, return_exceptions=True)

            # Reclaim all blobs / SHM / CUDA_IPC allocations owned by this session.
            self._blob_store.release_session(session_id)


__all__ = [
    "DisaggCounters",
    "SessionServiceServicer",
]
