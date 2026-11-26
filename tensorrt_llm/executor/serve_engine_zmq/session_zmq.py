# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SessionService bidirectional stream adapter over ZeroMQ binary HMAC frames.

Designed as clean, self-contained hooks for the thin cuts in proxy.py / worker.py /
base_worker.py / result.py:
  - ZmqSessionClient: manages SessionOpen/SessionAccepted handshake, SubmitBatch,
    CancelBatch, Progress consumption reporting, columnar Frame reception & decoding
    into GenerationResult-compatible ZmqStepResponse objects, and strict zero-pickle
    enforcement.
  - ZmqSessionServer: runs on rank0 (worker_main / AwaitResponseHelper.handle_for_ipc_batched),
    handles ClientMessage (SessionOpen / SubmitBatch / CancelBatch / Progress), maintains
    per-frontend session state, monotonic frame_seq, soft/hard unconsumed backpressure
    watermarks (FC-20), backlog frame merging (FC-12 / M-2), and multi-frontend lane
    routing via frontend_id (compatible with executor/utils.py FRONTEND_ID_SHIFT).
"""

from __future__ import annotations

import collections
import dataclasses
import threading
import time
from typing import Any, Callable, Optional, Sequence

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec as wc

from .codec import (
    DecodedCancelBatch,
    DecodedRequest,
    LocalBlobStore,
    decode_cancel_batch,
    decode_step_frame,
    decode_submit_batch,
    encode_cancel_batch,
    encode_generation_requests,
    encode_step_responses,
)
from .transport import (
    ChannelTag,
    ServeEngineZmqError,
    WireStats,
    ZmqRawSocketWrapper,
    get_zmq_wire_mode,
)

# Mirrors executor/utils.py constants without importing executor/__init__.py
FRONTEND_ID_BITS = 6
FRONTEND_ID_SHIFT = 63 - FRONTEND_ID_BITS


def extract_frontend_id(client_id: Optional[int]) -> int:
    """Extract the originating frontend_id from a namespaced client_id."""
    if not isinstance(client_id, int) or client_id < 0:
        return 0
    return client_id >> FRONTEND_ID_SHIFT


def default_session_limits() -> Any:
    """Return sensible default session_pb2.SessionLimits matching §4 FC-01..FC-23."""
    return pb.session_pb2.SessionLimits(
        max_rows_per_frame=4096,
        max_frame_bytes=16 * 1024 * 1024,
        max_inflight_requests=4096,
        max_submit_batch=1024,
        max_submit_bytes=32 * 1024 * 1024,
        max_request_bytes=16 * 1024 * 1024,
        max_inline_tensor_bytes=256 * 1024,
        progress_interval_frames=8,
        merge_unconsumed_frames=16,
        merge_unconsumed_bytes=4 * 1024 * 1024,
        session_soft_unconsumed_bytes=16 * 1024 * 1024,
        session_hard_unconsumed_bytes=64 * 1024 * 1024,
        session_stall_timeout_ms=30_000,
        session_blob_quota_bytes=1 << 30,
        progress_interval_ms=250,
    )


class SlowConsumerError(ServeEngineZmqError):
    """Raised when a session breaches the hard unconsumed byte watermark or stall timeout (FC-20)."""


@dataclasses.dataclass
class _EmittedFrameRecord:
    frame_seq: int
    size_bytes: int


@dataclasses.dataclass
class _SessionState:
    session_id: int
    frontend_id: int
    frontend_label: str
    effective_minor: int
    limits: Any
    tensor_delivery: tuple[int, ...]
    max_inline_tensor_bytes: int
    want_iteration_stats: bool
    result_wire: ZmqRawSocketWrapper
    # Monotonic counters
    next_batch_seq: int = 1
    next_frame_seq: int = 1
    consumed_frame_seq: int = 0
    # Active request handles
    inflight_handles: set[int] = dataclasses.field(default_factory=set)
    # Emitted frames awaiting consumer progress confirmation
    unacked_frames: collections.deque[_EmittedFrameRecord] = dataclasses.field(
        default_factory=collections.deque
    )
    unacked_bytes: int = 0
    # Pending buffered rows when merging under backlog (FC-12)
    pending_rows: list[wc.FrameRow] = dataclasses.field(default_factory=list)
    pending_acks: list[Any] = dataclasses.field(default_factory=list)
    pending_iter_stats: list[Any] = dataclasses.field(default_factory=list)
    pending_lora_changes: list[Any] = dataclasses.field(default_factory=list)
    pending_iter_first: int = 0
    pending_iter_last: int = 0
    pending_bytes_est: int = 0
    last_progress_time_s: float = dataclasses.field(default_factory=time.monotonic)
    closed_slow_consumer: bool = False

    @property
    def total_unconsumed_bytes(self) -> int:
        return self.unacked_bytes + self.pending_bytes_est

    @property
    def unconsumed_frames(self) -> int:
        emitted = self.next_frame_seq - 1
        return max(0, emitted - self.consumed_frame_seq)


# ============================================================================
# Frame Row Coalescing Helper (M-2 backlog merge)
# ============================================================================


def _merge_frame_rows(
    existing: list[wc.FrameRow], incoming: list[wc.FrameRow]
) -> list[wc.FrameRow]:
    """Coalesce consecutive rows for the same (handle, seq) per §4 M-2 merge rules.

    - Non-beam rows with the same (handle, seq): concatenate tokens & logprobs; preserve first
      PromptInfo, overwrite with latest FinalInfo/ErrorInfo/SignedHandoff, merge streaming
      OutputTensor token_ranges.
    - Beam rows (replace_from != NO_REPLACE_FROM): newer row supersedes earlier tokens from
      replace_from onwards.
    """
    if not existing:
        return list(incoming)

    merged = list(existing)
    index_by_key: dict[tuple[int, int], int] = {}
    for idx, r in enumerate(merged):
        index_by_key[(r.handle, r.seq)] = idx

    for row in incoming:
        key = (row.handle, row.seq)
        prev_idx = index_by_key.get(key)
        if prev_idx is None:
            index_by_key[key] = len(merged)
            merged.append(row)
            continue

        prev = merged[prev_idx]
        # Beam replacement row
        if row.replace_from != wc.NO_REPLACE_FROM:
            if prev.replace_from == wc.NO_REPLACE_FROM:
                # prev is an incremental delta whose absolute start offset is unknown here;
                # keep both rows ordered rather than slicing a delta by an absolute index or
                # clearing replace_from (which would break client-side beam replacement).
                index_by_key[key] = len(merged)
                merged.append(row)
                continue
            if row.replace_from <= prev.replace_from:
                # Incoming row completely supersedes prev's replacement slice.
                new_tokens = list(row.tokens)
                new_rf = row.replace_from
                new_lp_s = row.lp_sampled
                new_lp_r = row.lp_rank
                new_lp_tk = row.lp_topk
            else:
                # Keep prev prefix [0 : keep_prefix] where keep_prefix = row.replace_from - prev.replace_from
                keep_prefix = row.replace_from - prev.replace_from
                if keep_prefix > len(prev.tokens):
                    # Gap between prev's end and row.replace_from -> cannot safely coalesce.
                    index_by_key[key] = len(merged)
                    merged.append(row)
                    continue
                new_tokens = list(prev.tokens[:keep_prefix]) + list(row.tokens)
                new_rf = prev.replace_from
                if prev.lp_sampled is not None or row.lp_sampled is not None:
                    ps = (
                        list(prev.lp_sampled[:keep_prefix])
                        if prev.lp_sampled is not None
                        else [float("nan")] * keep_prefix
                    )
                    rs = (
                        list(row.lp_sampled)
                        if row.lp_sampled is not None
                        else [float("nan")] * len(row.tokens)
                    )
                    new_lp_s = ps + rs
                else:
                    new_lp_s = None
                if prev.lp_rank is not None or row.lp_rank is not None:
                    pr = (
                        list(prev.lp_rank[:keep_prefix])
                        if prev.lp_rank is not None
                        else [0] * keep_prefix
                    )
                    rr = list(row.lp_rank) if row.lp_rank is not None else [0] * len(row.tokens)
                    new_lp_r = pr + rr
                else:
                    new_lp_r = None
                if prev.lp_topk is not None or row.lp_topk is not None:
                    pt = (
                        list(prev.lp_topk[:keep_prefix])
                        if prev.lp_topk is not None
                        else [[] for _ in range(keep_prefix)]
                    )
                    rt = list(row.lp_topk) if row.lp_topk is not None else [[] for _ in row.tokens]
                    new_lp_tk = pt + rt
                else:
                    new_lp_tk = None
        else:
            new_tokens = list(prev.tokens) + list(row.tokens)
            new_rf = prev.replace_from
            # Concatenate logprobs aligned with tokens
            if prev.lp_sampled is not None or row.lp_sampled is not None:
                ps = (
                    list(prev.lp_sampled)
                    if prev.lp_sampled is not None
                    else [float("nan")] * len(prev.tokens)
                )
                rs = (
                    list(row.lp_sampled)
                    if row.lp_sampled is not None
                    else [float("nan")] * len(row.tokens)
                )
                new_lp_s = ps + rs
            else:
                new_lp_s = None

            if prev.lp_rank is not None or row.lp_rank is not None:
                pr = list(prev.lp_rank) if prev.lp_rank is not None else [0] * len(prev.tokens)
                rr = list(row.lp_rank) if row.lp_rank is not None else [0] * len(row.tokens)
                new_lp_r = pr + rr
            else:
                new_lp_r = None

            if prev.lp_topk is not None or row.lp_topk is not None:
                pt = list(prev.lp_topk) if prev.lp_topk is not None else [[] for _ in prev.tokens]
                rt = list(row.lp_topk) if row.lp_topk is not None else [[] for _ in row.tokens]
                new_lp_tk = pt + rt
            else:
                new_lp_tk = None

        # Merge RowExtra (prompt_info from prev, final_info/error/handoff from row, tensors merged)
        merged_extra = None
        if prev.extra is not None or row.extra is not None:
            merged_extra = pb.output_pb2.RowExtra()
            if prev.extra is not None:
                merged_extra.CopyFrom(prev.extra)
            if row.extra is not None:
                if row.extra.HasField("prompt_info") and not merged_extra.HasField("prompt_info"):
                    merged_extra.prompt_info.CopyFrom(row.extra.prompt_info)
                if row.extra.HasField("final_info"):
                    merged_extra.final_info.CopyFrom(row.extra.final_info)
                if row.extra.HasField("error"):
                    merged_extra.error.CopyFrom(row.extra.error)
                if row.extra.HasField("handoff"):
                    merged_extra.handoff.CopyFrom(row.extra.handoff)
                if row.extra.tensors:
                    # Merge adjacent append-only ranges for matching (kind, name)
                    by_kn = {(t.kind, t.name): t for t in merged_extra.tensors}
                    for nt in row.extra.tensors:
                        ex = by_kn.get((nt.kind, nt.name))
                        if ex is not None and ex.token_range.end == nt.token_range.begin:
                            ex.token_range.end = nt.token_range.end
                            if nt.HasField("ref") and not ex.HasField("ref"):
                                ex.ref.CopyFrom(nt.ref)
                        else:
                            added = merged_extra.tensors.add()
                            added.CopyFrom(nt)
                            by_kn[(nt.kind, nt.name)] = added

        merged_flags = prev.row_flags | row.row_flags
        if merged_extra is not None:
            merged_flags |= wc.ROW_FLAG_HAS_EXTRA

        merged[prev_idx] = wc.FrameRow(
            handle=row.handle,
            seq=row.seq,
            tokens=new_tokens,
            finish=row.finish if row.finish != 0 else prev.finish,
            row_flags=merged_flags,
            stop_index=row.stop_index if row.stop_index != wc.NO_STOP_INDEX else prev.stop_index,
            replace_from=new_rf,
            cum_logprob=row.cum_logprob if row.cum_logprob is not None else prev.cum_logprob,
            decoding_iter=max(prev.decoding_iter, row.decoding_iter),
            cached_tokens=row.cached_tokens if row.cached_tokens else prev.cached_tokens,
            lp_sampled=new_lp_s,
            lp_rank=new_lp_r,
            lp_topk=new_lp_tk,
            extra=merged_extra,
        )
    return merged


# ============================================================================
# ZmqSessionServer (Rank 0 / Worker side)
# ============================================================================


class ZmqSessionServer:
    """Rank-0 ZMQ SessionService adapter.

    Hooks cleanly into `worker_main` (inbound ClientMessage loop) and
    `AwaitResponseHelper.handle_for_ipc_batched` (outbound columnar Frame publish by
    frontend_id lane). Enforces soft/hard unconsumed watermarks and backlog frame merging.
    """

    def __init__(
        self,
        request_socket: Any,
        result_sockets: Any,
        hmac_key: bytes,
        *,
        mode: Optional[str] = None,
        capabilities: Optional[Any] = None,
        limits: Optional[Any] = None,
        blob_store: Optional[LocalBlobStore] = None,
        handoff_key: Optional[bytes] = None,
        handoff_key_id: str = "",
        handoff_keys: Optional[dict[str, bytes]] = None,
        require_handoff_signature: bool = False,
        on_submit: Optional[Callable[[int, list[DecodedRequest]], list[Any]]] = None,
        on_cancel: Optional[Callable[[int, DecodedCancelBatch], None]] = None,
        on_slow_consumer: Optional[Callable[[int, set[int]], None]] = None,
    ) -> None:
        self._mode = get_zmq_wire_mode(mode)
        self._hmac_key = bytes(hmac_key)
        self._stats = WireStats()
        self._req_wire = (
            request_socket
            if isinstance(request_socket, ZmqRawSocketWrapper)
            else ZmqRawSocketWrapper(
                request_socket, self._hmac_key, mode=self._mode, stats=self._stats
            )
        )
        # Support either a single result socket or a list/dict of per-frontend result lanes
        self._result_wires: dict[int, ZmqRawSocketWrapper] = {}
        if isinstance(result_sockets, dict):
            for fid, sock in result_sockets.items():
                self._result_wires[int(fid)] = (
                    sock
                    if isinstance(sock, ZmqRawSocketWrapper)
                    else ZmqRawSocketWrapper(
                        sock, self._hmac_key, mode=self._mode, stats=self._stats
                    )
                )
        elif isinstance(result_sockets, (list, tuple)):
            for fid, sock in enumerate(result_sockets):
                self._result_wires[fid] = (
                    sock
                    if isinstance(sock, ZmqRawSocketWrapper)
                    else ZmqRawSocketWrapper(
                        sock, self._hmac_key, mode=self._mode, stats=self._stats
                    )
                )
        else:
            self._result_wires[0] = (
                result_sockets
                if isinstance(result_sockets, ZmqRawSocketWrapper)
                else ZmqRawSocketWrapper(
                    result_sockets, self._hmac_key, mode=self._mode, stats=self._stats
                )
            )

        self.capabilities = (
            capabilities
            if capabilities is not None
            else pb.capabilities_pb2.Capabilities(
                model=pb.capabilities_pb2.ModelCapabilities(
                    name="trtllm-zmq-server",
                    engine_name="trtllm-pytorch",
                    max_seq_len=8192,
                    max_num_tokens=8192,
                    max_batch_size=256,
                ),
                tensor=pb.capabilities_pb2.TensorCapabilities(
                    deliveries=[
                        pb.common_pb2.TENSOR_DELIVERY_INLINE,
                        pb.common_pb2.TENSOR_DELIVERY_SHM,
                        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
                    ],
                    max_inline_bytes=256 * 1024,
                    session_blob_quota_bytes=1 << 30,
                    host_blob_quota_bytes=4 << 30,
                ),
            )
        )
        self.limits = limits if limits is not None else default_session_limits()
        self.blob_store = blob_store if blob_store is not None else LocalBlobStore()
        self._handoff_key = handoff_key
        self._handoff_key_id = handoff_key_id
        self._handoff_keys = handoff_keys
        self._require_handoff_signature = require_handoff_signature
        self._on_submit = on_submit
        self._on_cancel = on_cancel
        self._on_slow_consumer = on_slow_consumer

        self._lock = threading.Lock()
        self._sessions: dict[int, _SessionState] = {}  # frontend_id -> _SessionState
        self._next_session_id = 1
        self._draining = False
        self._engine_dead = False
        self._iter_stats_owner: Optional[int] = None

    @property
    def mode(self) -> str:
        return self._mode

    def get_wire_stats(self) -> dict[str, int]:
        return self._stats.as_dict()

    def get_session_state(self, frontend_id: int = 0) -> Optional[_SessionState]:
        with self._lock:
            return self._sessions.get(frontend_id)

    def _lane_wire(self, frontend_id: int) -> ZmqRawSocketWrapper:
        if frontend_id in self._result_wires:
            return self._result_wires[frontend_id]
        return self._result_wires[0]

    def _apply_consumed_progress(self, sess: _SessionState, consumed_seq: int) -> None:
        if consumed_seq <= sess.consumed_frame_seq:
            return
        sess.consumed_frame_seq = consumed_seq
        sess.last_progress_time_s = time.monotonic()
        while sess.unacked_frames and sess.unacked_frames[0].frame_seq <= consumed_seq:
            rec = sess.unacked_frames.popleft()
            sess.unacked_bytes = max(0, sess.unacked_bytes - rec.size_bytes)

    def _handle_open(self, frontend_id: int, open_msg: Any) -> Any:
        if open_msg.version.major != pb.PROTOCOL_MAJOR:
            raise ServeEngineZmqError(
                f"Protocol major version mismatch: client={open_msg.version.major} != server={pb.PROTOCOL_MAJOR}"
            )
        eff_minor = min(int(open_msg.version.minor), pb.PROTOCOL_MINOR)
        want = open_msg.want
        want_deliv = list(want.tensor_delivery) or [
            pb.common_pb2.TENSOR_DELIVERY_INLINE,
            pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
        ]
        server_deliv = set(self.capabilities.tensor.deliveries) or {
            pb.common_pb2.TENSOR_DELIVERY_INLINE,
            pb.common_pb2.TENSOR_DELIVERY_SHM,
            pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
        }
        negotiated = tuple(d for d in want_deliv if d in server_deliv) or (
            pb.common_pb2.TENSOR_DELIVERY_INLINE,
        )
        host_inline = int(self.capabilities.tensor.max_inline_bytes) or 256 * 1024
        eff_inline = (
            min(int(want.max_inline_tensor_bytes), host_inline)
            if want.max_inline_tensor_bytes
            else host_inline
        )

        eff_limits = pb.session_pb2.SessionLimits()
        eff_limits.CopyFrom(self.limits)
        eff_limits.max_inline_tensor_bytes = eff_inline

        with self._lock:
            sid = self._next_session_id
            self._next_session_id += 1
            want_stats = bool(want.want_iteration_stats) and (self._iter_stats_owner is None)
            if want_stats:
                self._iter_stats_owner = frontend_id
            sess = _SessionState(
                session_id=sid,
                frontend_id=frontend_id,
                frontend_label=open_msg.frontend_label,
                effective_minor=eff_minor,
                limits=eff_limits,
                tensor_delivery=negotiated,
                max_inline_tensor_bytes=eff_inline,
                want_iteration_stats=want_stats,
                result_wire=self._lane_wire(frontend_id),
            )
            self._sessions[frontend_id] = sess

        accepted = pb.session_pb2.SessionAccepted(
            version=pb.common_pb2.ProtocolVersion(major=pb.PROTOCOL_MAJOR, minor=eff_minor),
            session_id=sid,
            capabilities=self.capabilities,
            limits=eff_limits,
            host_clock_ns=time.monotonic_ns(),
        )
        srv_msg = pb.session_pb2.ServerMessage(accepted=accepted)
        sess.result_wire.send_proto(ChannelTag.SERVER_MESSAGE, frontend_id, srv_msg)
        return accepted

    def _handle_submit_batch(
        self, frontend_id: int, batch: Any
    ) -> tuple[Any, list[DecodedRequest]]:
        with self._lock:
            sess = self._sessions.get(frontend_id)
            if sess is None:
                raise ServeEngineZmqError(
                    f"SubmitBatch received before SessionOpen for frontend_id={frontend_id}"
                )
            if batch.consumed_frame_seq:
                self._apply_consumed_progress(sess, int(batch.consumed_frame_seq))
            batch_seq = sess.next_batch_seq
            sess.next_batch_seq += 1
            limits = sess.limits
            soft_overloaded = (
                limits.session_soft_unconsumed_bytes > 0
                and sess.total_unconsumed_bytes >= limits.session_soft_unconsumed_bytes
            )

        decoded = decode_submit_batch(
            batch,
            blob_store=self.blob_store,
            session_id=sess.session_id,
            handoff_keys=self._handoff_keys,
            require_handoff_signature=self._require_handoff_signature,
        )

        rejected: list[Any] = []
        accepted_reqs: list[DecodedRequest] = []
        seen_in_batch: set[int] = set()

        with self._lock:
            for idx, dreq in enumerate(decoded):
                err = None
                if self._engine_dead:
                    err = pb.common_pb2.ErrorInfo(
                        code=pb.common_pb2.ERROR_CODE_ENGINE_DEAD,
                        retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
                        message="Engine is dead",
                        engine_fatal=True,
                    )
                elif self._draining:
                    err = pb.common_pb2.ErrorInfo(
                        code=pb.common_pb2.ERROR_CODE_DRAINING,
                        retry_scope=pb.common_pb2.RETRY_SCOPE_SAME_REQUEST,
                        message="Host is draining",
                    )
                elif dreq.handle in seen_in_batch or dreq.handle in sess.inflight_handles:
                    err = pb.common_pb2.ErrorInfo(
                        code=pb.common_pb2.ERROR_CODE_DUPLICATE_HANDLE,
                        retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
                        field="handle",
                        message=f"Duplicate active handle {dreq.handle}",
                    )
                elif soft_overloaded or (
                    limits.max_inflight_requests > 0
                    and len(sess.inflight_handles) >= limits.max_inflight_requests
                ):
                    err = pb.common_pb2.ErrorInfo(
                        code=pb.common_pb2.ERROR_CODE_OVERLOADED,
                        retry_scope=pb.common_pb2.RETRY_SCOPE_SAME_REQUEST,
                        message="Session overloaded (soft watermark or max_inflight_requests exceeded)",
                    )
                elif dreq.stop.get("end_id") is None:
                    err = pb.common_pb2.ErrorInfo(
                        code=pb.common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                        retry_scope=pb.common_pb2.RETRY_SCOPE_NONE,
                        field="stop.end_id",
                        message="stop.end_id is required",
                    )
                if err is not None:
                    rejected.append(
                        pb.common_pb2.RejectedRequest(index=idx, handle=dreq.handle, error=err)
                    )
                else:
                    seen_in_batch.add(dreq.handle)
                    sess.inflight_handles.add(dreq.handle)
                    accepted_reqs.append(dreq)

        # Let engine callback reject further requests (e.g. capability/context length)
        if accepted_reqs and self._on_submit is not None:
            extra_rej = self._on_submit(frontend_id, accepted_reqs) or []
            if extra_rej:
                rej_handles = {int(r.handle) for r in extra_rej}
                rejected.extend(extra_rej)
                with self._lock:
                    for h in rej_handles:
                        sess.inflight_handles.discard(h)
                accepted_reqs = [r for r in accepted_reqs if r.handle not in rej_handles]

        ack = pb.common_pb2.SubmitAck(batch_seq=batch_seq, rejected=rejected)
        # Send standalone SubmitAck immediately when no pending rows wait to piggyback
        with self._lock:
            if sess.pending_rows:
                sess.pending_acks.append(ack)
                send_now = False
            else:
                send_now = True
        if send_now:
            sess.result_wire.send_proto(
                ChannelTag.SERVER_MESSAGE,
                frontend_id,
                pb.session_pb2.ServerMessage(submit_ack=ack),
            )
        return ack, accepted_reqs

    def _handle_cancel_batch(self, frontend_id: int, cb: Any) -> DecodedCancelBatch:
        decoded = decode_cancel_batch(cb)
        with self._lock:
            sess = self._sessions.get(frontend_id)
            if sess is not None and decoded.consumed_frame_seq:
                self._apply_consumed_progress(sess, decoded.consumed_frame_seq)
        if self._on_cancel is not None:
            self._on_cancel(frontend_id, decoded)
        return decoded

    def _handle_progress(self, frontend_id: int, prog: Any) -> None:
        with self._lock:
            sess = self._sessions.get(frontend_id)
            if sess is not None:
                self._apply_consumed_progress(sess, int(prog.consumed_frame_seq))

    def recv_client_message(
        self, *, timeout: Optional[float] = None
    ) -> Optional[tuple[str, int, Any]]:
        """Receive and process one ClientMessage from request_socket.

        Returns:
            ('open', frontend_id, SessionAccepted)
            ('submit_batch', frontend_id, (SubmitAck, list[DecodedRequest]))
            ('cancel_batch', frontend_id, DecodedCancelBatch)
            ('progress', frontend_id, consumed_frame_seq)
            ('shutdown', sub_tag, None)
            ('pickle', 0, obj) — only in non-strict mode
        """
        frame = self._req_wire.recv_frame(timeout=timeout)
        if isinstance(frame, tuple) and len(frame) == 2 and frame[0] == "pickle":
            return ("pickle", 0, frame[1])
        tag, sub_tag, payload = frame
        if tag == ChannelTag.SHUTDOWN_SENTINEL:
            return ("shutdown", sub_tag, None)
        if tag != ChannelTag.CLIENT_MESSAGE:
            raise ServeEngineZmqError(f"Expected CLIENT_MESSAGE on session server, got {tag!r}")

        cmsg = pb.session_pb2.ClientMessage()
        cmsg.ParseFromString(payload)
        kind = cmsg.WhichOneof("payload")
        frontend_id = int(sub_tag)

        if kind == "open":
            return ("open", frontend_id, self._handle_open(frontend_id, cmsg.open))
        if kind == "submit_batch":
            return (
                "submit_batch",
                frontend_id,
                self._handle_submit_batch(frontend_id, cmsg.submit_batch),
            )
        if kind == "cancel_batch":
            return (
                "cancel_batch",
                frontend_id,
                self._handle_cancel_batch(frontend_id, cmsg.cancel_batch),
            )
        if kind == "progress":
            self._handle_progress(frontend_id, cmsg.progress)
            return ("progress", frontend_id, int(cmsg.progress.consumed_frame_seq))
        raise ServeEngineZmqError(f"Empty ClientMessage payload (frontend_id={frontend_id})")

    def publish_step_responses(
        self,
        responses: Sequence[Any],
        *,
        iter_num: int = 0,
        iteration_stats: Sequence[Any] = (),
        lora_set_changed: Sequence[Any] = (),
        force_flush: bool = False,
    ) -> dict[int, int]:
        """Partition responses by frontend_id lane and emit (or backlog-merge) columnar Frames.

        Returns mapping `{frontend_id: emitted_frame_seq}` for lanes that flushed a frame.
        """
        buckets: dict[int, list[Any]] = collections.defaultdict(list)
        for rsp in responses:
            cid = getattr(rsp, "client_id", getattr(rsp, "handle", 0))
            fid = extract_frontend_id(cid)
            if fid not in self._sessions and 0 in self._sessions:
                fid = 0
            buckets[fid].append(rsp)

        # Ensure iteration_stats / lora_set_changed still deliver even if no rows
        if iteration_stats and self._iter_stats_owner is not None:
            buckets.setdefault(self._iter_stats_owner, [])
        if lora_set_changed:
            with self._lock:
                for fid in list(self._sessions.keys()):
                    buckets.setdefault(fid, [])

        emitted: dict[int, int] = {}
        for fid, lane_rsps in buckets.items():
            fseq = self._publish_lane(
                fid,
                lane_rsps,
                iter_num=iter_num,
                iteration_stats=iteration_stats if fid == self._iter_stats_owner else (),
                lora_set_changed=lora_set_changed,
                force_flush=force_flush,
            )
            if fseq is not None:
                emitted[fid] = fseq
        return emitted

    def _publish_lane(
        self,
        frontend_id: int,
        responses: Sequence[Any],
        *,
        iter_num: int,
        iteration_stats: Sequence[Any],
        lora_set_changed: Sequence[Any],
        force_flush: bool,
    ) -> Optional[int]:
        with self._lock:
            sess = self._sessions.get(frontend_id)
            if sess is None:
                raise ServeEngineZmqError(f"No open session for frontend_id={frontend_id}")
            if sess.closed_slow_consumer:
                raise SlowConsumerError(
                    f"Session {sess.session_id} (frontend_id={frontend_id}) already closed as slow consumer"
                )
            limits = sess.limits

        # Encode incoming responses to FrameRows via encode_step_responses
        tmp_msg = encode_step_responses(
            responses,
            frame_seq=0,
            iter_first=iter_num,
            iter_last=iter_num,
            tensor_delivery=sess.tensor_delivery,
            max_inline_bytes=sess.max_inline_tensor_bytes,
            blob_store=self.blob_store,
            session_id=sess.session_id,
            handoff_key=self._handoff_key,
            handoff_key_id=self._handoff_key_id,
        )
        new_rows = wc.decode_frame(tmp_msg.frame)
        est_bytes = tmp_msg.frame.ByteSize()

        with self._lock:
            # Track completed request handles
            for row in new_rows:
                if row.row_flags & wc.ROW_FLAG_REQUEST_DONE:
                    sess.inflight_handles.discard(row.handle)

            if not sess.pending_rows:
                sess.pending_iter_first = iter_num
            sess.pending_iter_last = max(sess.pending_iter_last, iter_num)
            sess.pending_rows = _merge_frame_rows(sess.pending_rows, new_rows)
            sess.pending_bytes_est += est_bytes
            if iteration_stats:
                sess.pending_iter_stats.extend(iteration_stats)
            if lora_set_changed:
                sess.pending_lora_changes.extend(lora_set_changed)

            # Check hard slow-consumer watermark (FC-20)
            if (
                limits.session_hard_unconsumed_bytes > 0
                and sess.total_unconsumed_bytes >= limits.session_hard_unconsumed_bytes
            ):
                sess.closed_slow_consumer = True
                canceled = set(sess.inflight_handles)
                sess.inflight_handles.clear()
                sess.pending_rows.clear()
                sess.pending_bytes_est = 0
                if self._on_slow_consumer is not None:
                    self._on_slow_consumer(frontend_id, canceled)
                raise SlowConsumerError(
                    f"Session {sess.session_id} breached hard unconsumed byte limit "
                    f"({sess.total_unconsumed_bytes} >= {limits.session_hard_unconsumed_bytes})"
                )

            # Check backlog frame merging (FC-12): hold & coalesce while consumer lags behind
            should_merge = not force_flush and (
                (
                    limits.merge_unconsumed_frames > 0
                    and sess.unconsumed_frames >= limits.merge_unconsumed_frames
                )
                or (
                    limits.merge_unconsumed_bytes > 0
                    and sess.unacked_bytes >= limits.merge_unconsumed_bytes
                )
            )
            if should_merge:
                return None

            return self._flush_lane_locked(sess)

    def flush_lane(self, frontend_id: int = 0) -> Optional[int]:
        """Force-flush any backlog-merged rows for `frontend_id`."""
        with self._lock:
            sess = self._sessions.get(frontend_id)
            if sess is None:
                return None
            if (
                not sess.pending_rows
                and not sess.pending_acks
                and not sess.pending_iter_stats
                and not sess.pending_lora_changes
            ):
                return None
            return self._flush_lane_locked(sess)

    def _flush_lane_locked(self, sess: _SessionState) -> int:
        fseq = sess.next_frame_seq
        sess.next_frame_seq += 1
        frame = wc.encode_frame(
            sess.pending_rows,
            frame_seq=fseq,
            iter_first=sess.pending_iter_first,
            iter_last=sess.pending_iter_last,
            emit_time_ns=time.monotonic_ns(),
            acks=sess.pending_acks,
            iteration_stats=sess.pending_iter_stats,
            lora_set_changed=sess.pending_lora_changes,
        )
        sess.pending_rows.clear()
        sess.pending_acks.clear()
        sess.pending_iter_stats.clear()
        sess.pending_lora_changes.clear()
        sess.pending_bytes_est = 0
        sess.pending_iter_first = 0
        sess.pending_iter_last = 0

        srv_msg = pb.session_pb2.ServerMessage(frame=frame)
        wire_bytes = sess.result_wire.send_proto(
            ChannelTag.SERVER_MESSAGE, sess.frontend_id, srv_msg
        )
        sess.unacked_frames.append(_EmittedFrameRecord(frame_seq=fseq, size_bytes=len(wire_bytes)))
        sess.unacked_bytes += len(wire_bytes)
        return fseq

    def send_notice(
        self,
        kind: int,
        *,
        message: str = "",
        capabilities: Optional[Any] = None,
        frontend_id: Optional[int] = None,
    ) -> None:
        """Broadcast (or target) a barrier SessionNotice (flushes pending merged rows first)."""
        notice = pb.session_pb2.SessionNotice(kind=int(kind), message=message)
        if capabilities is not None:
            notice.capabilities.CopyFrom(capabilities)
        if kind == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING:
            self._draining = True
        elif kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD:
            self._engine_dead = True

        with self._lock:
            targets = (
                [self._sessions[frontend_id]]
                if (frontend_id is not None and frontend_id in self._sessions)
                else list(self._sessions.values())
            )
            for sess in targets:
                if sess.pending_rows or sess.pending_acks:
                    self._flush_lane_locked(sess)
                sess.result_wire.send_proto(
                    ChannelTag.SERVER_MESSAGE,
                    sess.frontend_id,
                    pb.session_pb2.ServerMessage(notice=notice),
                )

    def send_shutdown(self) -> None:
        for fid, wire in self._result_wires.items():
            wire.send_shutdown(sub_tag=fid)


# ============================================================================
# ZmqSessionClient (Proxy / Frontend side)
# ============================================================================


class ZmqSessionClient:
    """Proxy-side ZMQ SessionService client.

    Manages SessionOpen/SessionAccepted handshake, SubmitBatch, CancelBatch, automatic
    consumed_frame_seq Progress reporting, and decoding columnar Frames into
    GenerationResult-compatible ZmqStepResponse objects.
    """

    def __init__(
        self,
        request_socket: Any,
        result_socket: Any,
        hmac_key: bytes,
        *,
        frontend_id: int = 0,
        frontend_label: str = "trtllm-proxy",
        mode: Optional[str] = None,
        blob_store: Optional[LocalBlobStore] = None,
        handoff_key: Optional[bytes] = None,
        handoff_key_id: str = "",
        handoff_keys: Optional[dict[str, bytes]] = None,
        require_handoff_signature: bool = False,
        delivery_pref: Sequence[int] = (
            pb.common_pb2.TENSOR_DELIVERY_SHM,
            pb.common_pb2.TENSOR_DELIVERY_INLINE,
            pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
        ),
        max_inline_tensor_bytes: int = 256 * 1024,
        want_iteration_stats: bool = False,
    ) -> None:
        self._mode = get_zmq_wire_mode(mode)
        self._hmac_key = bytes(hmac_key)
        self._frontend_id = int(frontend_id)
        self._frontend_label = frontend_label
        self._stats = WireStats()
        self._req_wire = (
            request_socket
            if isinstance(request_socket, ZmqRawSocketWrapper)
            else ZmqRawSocketWrapper(
                request_socket, self._hmac_key, mode=self._mode, stats=self._stats
            )
        )
        self._res_wire = (
            result_socket
            if isinstance(result_socket, ZmqRawSocketWrapper)
            else ZmqRawSocketWrapper(
                result_socket, self._hmac_key, mode=self._mode, stats=self._stats
            )
        )
        self.blob_store = blob_store if blob_store is not None else LocalBlobStore()
        self._handoff_key = handoff_key
        self._handoff_key_id = handoff_key_id
        self._handoff_keys = handoff_keys
        self._require_handoff_signature = require_handoff_signature
        self._delivery_pref = tuple(delivery_pref)
        self._max_inline_tensor_bytes = int(max_inline_tensor_bytes)
        self._want_iteration_stats = bool(want_iteration_stats)

        self.session_id: int = 0
        self.capabilities: Optional[Any] = None
        self.limits: Any = default_session_limits()
        self.effective_minor: int = pb.PROTOCOL_MINOR
        self.opened: bool = False

        self.consumed_frame_seq: int = 0
        self._last_reported_seq: int = 0
        self._last_report_time_s: float = time.monotonic()
        self.received_acks: list[Any] = []
        self.received_notices: list[Any] = []
        self.received_iteration_stats: list[Any] = []
        self.received_lora_changes: list[Any] = []

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def frontend_id(self) -> int:
        return self._frontend_id

    def get_wire_stats(self) -> dict[str, int]:
        return self._stats.as_dict()

    def open_session(self, *, timeout: Optional[float] = 5.0) -> Any:
        """Send SessionOpen and wait for SessionAccepted."""
        open_msg = pb.session_pb2.SessionOpen(
            version=pb.common_pb2.ProtocolVersion(major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR),
            frontend_label=self._frontend_label,
            want=pb.session_pb2.SessionPreferences(
                tensor_delivery=list(self._delivery_pref),
                max_inline_tensor_bytes=self._max_inline_tensor_bytes,
                want_iteration_stats=self._want_iteration_stats,
            ),
        )
        self._req_wire.send_proto(
            ChannelTag.CLIENT_MESSAGE,
            self._frontend_id,
            pb.session_pb2.ClientMessage(open=open_msg),
        )
        frame = self._res_wire.recv_frame(timeout=timeout)
        tag, _sub, payload = frame
        if tag != ChannelTag.SERVER_MESSAGE:
            raise ServeEngineZmqError(f"Expected SERVER_MESSAGE(accepted), got {tag!r}")
        smsg = pb.session_pb2.ServerMessage()
        smsg.ParseFromString(payload)
        if smsg.WhichOneof("payload") != "accepted":
            raise ServeEngineZmqError(
                f"Expected SessionAccepted, got {smsg.WhichOneof('payload')!r}"
            )
        acc = smsg.accepted
        self.session_id = int(acc.session_id)
        self.capabilities = acc.capabilities
        self.limits = acc.limits
        self.effective_minor = int(acc.version.minor)
        self._max_inline_tensor_bytes = (
            int(acc.limits.max_inline_tensor_bytes) or self._max_inline_tensor_bytes
        )
        self.opened = True
        return acc

    def submit_batch(self, requests: Sequence[Any]) -> bytes:
        """Encode requests into SubmitBatch (piggybacking consumed_frame_seq) and send."""
        cmsg = encode_generation_requests(
            requests,
            consumed_frame_seq=self.consumed_frame_seq,
            blob_store=self.blob_store,
            session_id=self.session_id,
            delivery_pref=self._delivery_pref,
            max_inline_bytes=self._max_inline_tensor_bytes,
            strict=(self._mode == "strict"),
            handoff_key=self._handoff_key,
            handoff_key_id=self._handoff_key_id,
        )
        raw = self._req_wire.send_proto(ChannelTag.CLIENT_MESSAGE, self._frontend_id, cmsg)
        self._last_reported_seq = self.consumed_frame_seq
        self._last_report_time_s = time.monotonic()
        return raw

    def cancel_batch(
        self,
        handles: Sequence[int] = (),
        *,
        reason: int = pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED,
        reasons: Optional[Sequence[int]] = None,
        all_flag: bool = False,
        all_reason: Optional[int] = None,
    ) -> bytes:
        cmsg = encode_cancel_batch(
            handles,
            reason=reason,
            reasons=reasons,
            all_flag=all_flag,
            all_reason=all_reason,
            consumed_frame_seq=self.consumed_frame_seq,
        )
        raw = self._req_wire.send_proto(ChannelTag.CLIENT_MESSAGE, self._frontend_id, cmsg)
        self._last_reported_seq = self.consumed_frame_seq
        self._last_report_time_s = time.monotonic()
        return raw

    def send_progress(self, frame_seq: Optional[int] = None) -> bytes:
        seq = self.consumed_frame_seq if frame_seq is None else int(frame_seq)
        cmsg = pb.session_pb2.ClientMessage(
            progress=pb.session_pb2.Progress(consumed_frame_seq=seq)
        )
        raw = self._req_wire.send_proto(ChannelTag.CLIENT_MESSAGE, self._frontend_id, cmsg)
        self._last_reported_seq = seq
        self._last_report_time_s = time.monotonic()
        return raw

    def maybe_send_progress(self) -> bool:
        """Send standalone Progress if unacked frames or timer threshold is reached (SES-09)."""
        delta = self.consumed_frame_seq - self._last_reported_seq
        if delta <= 0:
            return False
        frame_thresh = int(self.limits.progress_interval_frames) or 8
        ms_thresh = int(self.limits.progress_interval_ms) or max(
            1, int(self.limits.session_stall_timeout_ms) // 4
        )
        elapsed_ms = (time.monotonic() - self._last_report_time_s) * 1000.0
        if delta >= frame_thresh or elapsed_ms >= ms_thresh:
            self.send_progress()
            return True
        return False

    def recv_server_message(
        self,
        *,
        timeout: Optional[float] = None,
        auto_progress: bool = True,
        unlink_shm: bool = False,
    ) -> tuple[str, Any]:
        """Receive one ServerMessage from result_socket.

        Returns:
            ('frame', list[ZmqStepResponse])
            ('submit_ack', SubmitAck)
            ('notice', SessionNotice)
            ('iteration_stats', IterationStats)
            ('lora_set_changed', LoraSetChanged)
            ('shutdown', None)
            ('pickle', obj) — only in non-strict mode
        """
        frame = self._res_wire.recv_frame(timeout=timeout)
        if isinstance(frame, tuple) and len(frame) == 2 and frame[0] == "pickle":
            return ("pickle", frame[1])
        tag, _sub, payload = frame
        if tag == ChannelTag.SHUTDOWN_SENTINEL:
            return ("shutdown", None)
        if tag != ChannelTag.SERVER_MESSAGE:
            raise ServeEngineZmqError(f"Expected SERVER_MESSAGE, got {tag!r}")

        smsg = pb.session_pb2.ServerMessage()
        smsg.ParseFromString(payload)
        kind = smsg.WhichOneof("payload")

        if kind == "frame":
            f = smsg.frame
            if f.acks:
                self.received_acks.extend(f.acks)
            if f.iteration_stats:
                self.received_iteration_stats.extend(f.iteration_stats)
            if f.lora_set_changed:
                self.received_lora_changes.extend(f.lora_set_changed)
            responses = decode_step_frame(
                f,
                blob_store=self.blob_store,
                session_id=self.session_id,
                unlink_shm=unlink_shm,
                handoff_keys=self._handoff_keys,
                require_handoff_signature=self._require_handoff_signature,
            )
            if int(f.frame_seq) > self.consumed_frame_seq:
                self.consumed_frame_seq = int(f.frame_seq)
            if auto_progress:
                self.maybe_send_progress()
            return ("frame", responses)
        if kind == "submit_ack":
            self.received_acks.append(smsg.submit_ack)
            return ("submit_ack", smsg.submit_ack)
        if kind == "notice":
            self.received_notices.append(smsg.notice)
            return ("notice", smsg.notice)
        if kind == "iteration_stats":
            self.received_iteration_stats.append(smsg.iteration_stats)
            return ("iteration_stats", smsg.iteration_stats)
        if kind == "lora_set_changed":
            self.received_lora_changes.append(smsg.lora_set_changed)
            return ("lora_set_changed", smsg.lora_set_changed)
        if kind == "accepted":
            return ("accepted", smsg.accepted)
        raise ServeEngineZmqError(f"Empty ServerMessage payload: {kind!r}")

    def send_shutdown(self) -> None:
        self._req_wire.send_shutdown(sub_tag=self._frontend_id)


__all__ = [
    "FRONTEND_ID_BITS",
    "FRONTEND_ID_SHIFT",
    "SlowConsumerError",
    "ZmqSessionClient",
    "ZmqSessionServer",
    "default_session_limits",
    "extract_frontend_id",
]
