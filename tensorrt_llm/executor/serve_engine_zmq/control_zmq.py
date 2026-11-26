# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ControlService (13 RPCs) and BlobService (3 RPCs) over ZMQ ROUTER/DEALER binary HMAC frames.

Zero-pickle RPC transport:
  - Uses ChannelTag.CONTROL_REQUEST (0x03) / ChannelTag.CONTROL_RESPONSE (0x04)
  - sub_tag = ControlMethodId (1..13 for ControlService, 101..103 for BlobService)
  - Payload = compact binary envelope:
      8B u64_le call_id + 1B flags + 2B u16_le status_code + 2B u16_le status_msg_len
      + status_msg_utf8 + native protobuf bytes (control_pb2.*Request / *Response)
    Flags:
      bit 0 (0x01): STREAM_MORE (more chunks follow for streaming RPCs like SubscribeKvEvents /
                    FetchBlob / UploadBlob)
      bit 1 (0x02): STREAM_EOF  (final chunk of a streaming call)
      bit 2 (0x04): ERROR       (status_code != 0 and status_msg describes the RPC error)

Never calls pickle.loads/dumps. Works identically over real pyzmq ROUTER/DEALER sockets
or InMemoryZmqQueue test doubles.
"""

from __future__ import annotations

import enum
import hashlib
import struct
import threading
import time
from typing import Any, Callable, Optional, Sequence

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb

from .codec import LocalBlobStore
from .transport import ChannelTag, ServeEngineZmqError, ZmqRawSocketWrapper

# Envelope header inside CONTROL_REQUEST / CONTROL_RESPONSE payload
_ENVELOPE_STRUCT = struct.Struct("<QBHH")
_ENVELOPE_HDR_SIZE = _ENVELOPE_STRUCT.size  # 13 bytes

FLAG_NONE = 0x00
FLAG_STREAM_MORE = 0x01
FLAG_STREAM_EOF = 0x02
FLAG_ERROR = 0x04

STATUS_OK = 0
STATUS_INVALID_ARGUMENT = 3
STATUS_NOT_FOUND = 5
STATUS_ALREADY_EXISTS = 6
STATUS_PERMISSION_DENIED = 7
STATUS_RESOURCE_EXHAUSTED = 8
STATUS_UNIMPLEMENTED = 12
STATUS_INTERNAL = 13


class ControlRpcError(ServeEngineZmqError):
    """Raised on the client when a ControlService or BlobService RPC returns an error status."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"ControlRPC error (code={status_code}): {message}")
        self.status_code = status_code
        self.rpc_message = message


class ControlMethodId(enum.IntEnum):
    """Stable method_id enum carried in frame sub_tag (u32_le).

    1..13   : ControlService (CTL-01..CTL-10, CTL-14)
    101..103: BlobService (CTL-11..CTL-13)
    """

    # ControlService (13 RPCs)
    GET_INFO = 1
    HEALTH = 2
    GET_LOAD = 3
    GET_KV_CAPACITY = 4
    GET_ITERATION_STATS = 5
    SUBSCRIBE_KV_EVENTS = 6
    GET_KV_EVENTS = 7
    RELEASE_HANDOFFS = 8
    GET_TRANSCEIVER_STATE = 9
    LORA_LOAD = 10
    LORA_UNLOAD = 11
    LORA_LIST = 12
    ADMIN = 13

    # BlobService (3 RPCs)
    UPLOAD_BLOB = 101
    FETCH_BLOB = 102
    RELEASE_BLOBS = 103


_METHOD_MSG_TYPES: dict[ControlMethodId, tuple[Any, Any]] = {
    ControlMethodId.GET_INFO: (
        pb.control_pb2.GetInfoRequest,
        pb.control_pb2.GetInfoResponse,
    ),
    ControlMethodId.HEALTH: (
        pb.control_pb2.HealthRequest,
        pb.control_pb2.HealthResponse,
    ),
    ControlMethodId.GET_LOAD: (
        pb.control_pb2.GetLoadRequest,
        pb.control_pb2.LoadInfo,
    ),
    ControlMethodId.GET_KV_CAPACITY: (
        pb.control_pb2.GetKvCapacityRequest,
        pb.control_pb2.KvCapacityResponse,
    ),
    ControlMethodId.GET_ITERATION_STATS: (
        pb.control_pb2.GetIterationStatsRequest,
        pb.control_pb2.GetIterationStatsResponse,
    ),
    ControlMethodId.SUBSCRIBE_KV_EVENTS: (
        pb.control_pb2.SubscribeKvEventsRequest,
        pb.stats_pb2.KvEventBatch,
    ),
    ControlMethodId.GET_KV_EVENTS: (
        pb.control_pb2.GetKvEventsRequest,
        pb.stats_pb2.KvEventBatch,
    ),
    ControlMethodId.RELEASE_HANDOFFS: (
        pb.control_pb2.ReleaseHandoffsRequest,
        pb.control_pb2.ReleaseHandoffsResponse,
    ),
    ControlMethodId.GET_TRANSCEIVER_STATE: (
        pb.control_pb2.GetTransceiverStateRequest,
        pb.control_pb2.GetTransceiverStateResponse,
    ),
    ControlMethodId.LORA_LOAD: (
        pb.control_pb2.LoraLoadRequest,
        pb.control_pb2.LoraLoadResponse,
    ),
    ControlMethodId.LORA_UNLOAD: (
        pb.control_pb2.LoraUnloadRequest,
        pb.control_pb2.LoraUnloadResponse,
    ),
    ControlMethodId.LORA_LIST: (
        pb.control_pb2.LoraListRequest,
        pb.control_pb2.LoraListResponse,
    ),
    ControlMethodId.ADMIN: (
        pb.control_pb2.AdminRequest,
        pb.control_pb2.AdminResponse,
    ),
    ControlMethodId.UPLOAD_BLOB: (
        pb.control_pb2.UploadBlobRequest,
        pb.control_pb2.UploadBlobResponse,
    ),
    ControlMethodId.FETCH_BLOB: (
        pb.control_pb2.FetchBlobRequest,
        pb.control_pb2.BlobChunk,
    ),
    ControlMethodId.RELEASE_BLOBS: (
        pb.control_pb2.ReleaseBlobsRequest,
        pb.control_pb2.ReleaseBlobsResponse,
    ),
}


def pack_rpc_envelope(
    call_id: int,
    proto_bytes: bytes = b"",
    *,
    flags: int = FLAG_NONE,
    status_code: int = STATUS_OK,
    status_msg: str = "",
) -> bytes:
    msg_utf8 = status_msg.encode("utf-8") if status_msg else b""
    hdr = _ENVELOPE_STRUCT.pack(call_id, flags, status_code, len(msg_utf8))
    return hdr + msg_utf8 + proto_bytes


def unpack_rpc_envelope(raw: bytes) -> tuple[int, int, int, str, bytes]:
    if len(raw) < _ENVELOPE_HDR_SIZE:
        raise ValueError(f"Truncated control RPC envelope: {len(raw)}B")
    call_id, flags, status_code, msg_len = _ENVELOPE_STRUCT.unpack_from(raw, 0)
    end_msg = _ENVELOPE_HDR_SIZE + msg_len
    if end_msg > len(raw):
        raise ValueError("Truncated control RPC status message")
    status_msg = raw[_ENVELOPE_HDR_SIZE:end_msg].decode("utf-8", errors="replace")
    return call_id, flags, status_code, status_msg, raw[end_msg:]


# ============================================================================
# Default Backend State Provider (can be subclassed or wired to real engine/worker)
# ============================================================================


class ControlBackend:
    """Default in-process backend implementing all 13 ControlService RPCs + 8 Admin subcommands.

    In production wiring, methods delegate to GenerationExecutorWorker / PyExecutor /
    LoraManager / KvCacheTransceiver. All state mutations are thread-safe.
    """

    def __init__(
        self,
        *,
        instance_id: str = "trtllm-zmq-host-0",
        capabilities: Optional[Any] = None,
        blob_store: Optional[LocalBlobStore] = None,
        on_lora_changed: Optional[Callable[[Any], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self.instance_id = instance_id
        self.started_at_unix_ms = int(time.time() * 1000)
        self.blob_store = blob_store if blob_store is not None else LocalBlobStore()
        self._on_lora_changed = on_lora_changed

        if capabilities is None:
            capabilities = self._default_capabilities(instance_id)
        self.capabilities = capabilities
        self.health_state = pb.control_pb2.HEALTH_STATE_SERVING
        self.health_checks: list[Any] = [
            pb.control_pb2.HealthCheckItem(name="executor_loop", ok=True, message="running"),
            pb.control_pb2.HealthCheckItem(name="adapter", ok=True, message="ready"),
        ]
        self.kv_capacity = pb.control_pb2.KvCapacityResponse(
            max_blocks=1024, tokens_per_block=32, max_tokens=32768, host_blocks=256
        )
        self.iteration_stats: list[Any] = []
        self.kv_events: list[Any] = []
        self.kv_events_truncated = False
        self.active_handoffs: dict[int, str] = {}  # disagg_request_id -> state
        self.transceiver_state: bytes = b""
        self.loras: dict[int, Any] = {}
        self.load_snapshot: Optional[Any] = None
        self.startup_metrics_ms: dict[str, float] = {"model_load_ms": 0.0}

        # Admin state (for all 8 Admin subcommands)
        self.profile_active = False
        self.profile_config: dict[str, Any] = {}
        self.memory_state = pb.control_pb2.RUNTIME_MEMORY_STATE_RUNNING
        self.parked_tags: set[str] = set()
        self.updated_weights: dict[str, str] = {}
        self.weights_finalized = False
        self.prefix_cache_resets = 0
        self.truncated_kv_entries: list[tuple[list[int], int]] = []

    @staticmethod
    def _default_capabilities(instance_id: str) -> Any:
        return pb.capabilities_pb2.Capabilities(
            model=pb.capabilities_pb2.ModelCapabilities(
                name="trtllm-default",
                served_names=["trtllm-default"],
                architecture="LlamaForCausalLM",
                engine_name="trtllm-pytorch",
                engine_build="stage04",
                vocab_size=32000,
                max_seq_len=8192,
                max_num_tokens=8192,
                max_batch_size=256,
                chunked_prefill=True,
                eos_token_ids=[2],
                stream_interval=1,
            ),
            lora=pb.capabilities_pb2.LoraCapabilities(
                supported=True,
                max_loras=16,
                path_loading=True,
                preload=True,
                formats=[pb.common_pb2.LORA_FORMAT_HF, pb.common_pb2.LORA_FORMAT_NEMO],
            ),
            kv=pb.capabilities_pb2.KvCapabilities(
                tokens_per_block=32,
                total_blocks=1024,
                host_blocks=256,
                block_reuse=True,
                hash_algo="blake3",
                events=pb.capabilities_pb2.KvEventsCapability(
                    mode=pb.capabilities_pb2.KV_EVENTS_MODE_BOTH, buffer_max=4096
                ),
                cache_salt=True,
                retention=True,
                hints=pb.capabilities_pb2.KvHintsCapability(versions=["0.1"], max_bytes=65536),
            ),
            disagg=pb.capabilities_pb2.DisaggCapabilities(
                instance_id=instance_id,
                phases=[
                    pb.common_pb2.PHASE_AGGREGATED,
                    pb.common_pb2.PHASE_CONTEXT_ONLY,
                    pb.common_pb2.PHASE_GENERATION_ONLY,
                ],
                schedule_styles=[
                    pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                    pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
                ],
                transfer_backend="nixl",
                handoff_ttl_ms=30000,
                kv_transfer_timeout_ms=10000,
                gen_max_wait_ms=60000,
                supports_release=True,
                max_beam_width=4,
                max_num_sequences=1,
                first_gen_logits=True,
                remote_tail=True,
                multimodal_pd=True,
                queue_age=True,
                routed_experts=True,
                max_handoff_bytes=4 * 1024 * 1024,
                digest_versions=[1],
                ctx_forces_single_token=True,
            ),
            tensor=pb.capabilities_pb2.TensorCapabilities(
                deliveries=[
                    pb.common_pb2.TENSOR_DELIVERY_INLINE,
                    pb.common_pb2.TENSOR_DELIVERY_SHM,
                    pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
                ],
                max_inline_bytes=256 * 1024,
                blob_ttl_ms=60000,
                session_blob_quota_bytes=1 << 30,
                host_blob_quota_bytes=4 << 30,
            ),
            admin=pb.capabilities_pb2.AdminCapabilities(
                profile=True,
                sleep_wakeup=True,
                update_weights=True,
                reset_prefix_cache=True,
                truncate_kv=True,
                memory_status=True,
            ),
        )

    def get_info(self, req: Any) -> Any:
        del req
        with self._lock:
            caps = pb.capabilities_pb2.Capabilities()
            caps.CopyFrom(self.capabilities)
            del caps.lora.loaded[:]
            for adapter in self.loras.values():
                caps.lora.loaded.append(adapter)
            return pb.control_pb2.GetInfoResponse(
                capabilities=caps,
                server=pb.control_pb2.ServerRuntimeInfo(
                    version=pb.common_pb2.ProtocolVersion(
                        major=pb.PROTOCOL_MAJOR, minor=pb.PROTOCOL_MINOR
                    ),
                    host_build="serve_engine_zmq-v1.1",
                    started_at_unix_ms=self.started_at_unix_ms,
                    host_clock_ns=time.monotonic_ns(),
                    startup_metrics_ms=dict(self.startup_metrics_ms),
                ),
            )

    def health(self, req: Any) -> Any:
        with self._lock:
            checks = list(self.health_checks)
            if req.probe:
                checks.append(
                    pb.control_pb2.HealthCheckItem(
                        name="probe",
                        ok=(self.health_state == pb.control_pb2.HEALTH_STATE_SERVING),
                        message="1-token probe ok",
                    )
                )
            return pb.control_pb2.HealthResponse(
                state=self.health_state,
                checks=checks,
                active_handoffs=len(self.active_handoffs),
            )

    def get_load(self, req: Any) -> Any:
        del req
        with self._lock:
            now_ns = time.time_ns()
            if self.load_snapshot is not None:
                snap = pb.control_pb2.LoadInfo()
                snap.CopyFrom(self.load_snapshot)
                if not snap.HasField("sampled_at_unix_nanos"):
                    snap.sampled_at_unix_nanos = now_ns
                for dp in snap.per_dp_rank:
                    if not dp.HasField("sampled_at_unix_nanos"):
                        dp.sampled_at_unix_nanos = now_ns
                return snap
            return pb.control_pb2.LoadInfo(
                kv_blocks_total=self.kv_capacity.max_blocks,
                kv_blocks_host_total=self.kv_capacity.host_blocks,
                disagg=pb.control_pb2.DisaggLoadInfo(active_handoffs=len(self.active_handoffs)),
                sampled_at_unix_nanos=now_ns,
            )

    def get_kv_capacity(self, req: Any) -> Any:
        del req
        with self._lock:
            resp = pb.control_pb2.KvCapacityResponse()
            resp.CopyFrom(self.kv_capacity)
            return resp

    def get_iteration_stats(self, req: Any) -> Any:
        with self._lock:
            items = list(self.iteration_stats)
            if req.HasField("since_iter"):
                items = [s for s in items if s.iter > req.since_iter]
            if req.max_count > 0:
                items = items[: req.max_count]
            return pb.control_pb2.GetIterationStatsResponse(stats=items)

    def get_kv_events(self, req: Any) -> Any:
        with self._lock:
            events = list(self.kv_events)
            if req.max_count > 0:
                events = events[: req.max_count]
                self.kv_events = self.kv_events[req.max_count :]
            else:
                self.kv_events = []
            truncated = self.kv_events_truncated
            self.kv_events_truncated = False
            return pb.stats_pb2.KvEventBatch(events=events, truncated=truncated)

    def subscribe_kv_events(self, req: Any) -> list[Any]:
        """Return a list of KvEventBatch chunks to stream for SubscribeKvEvents."""
        with self._lock:
            events = list(self.kv_events)
            if req.HasField("from_event_id"):
                events = [e for e in events if e.event_id > req.from_event_id]
            truncated = self.kv_events_truncated
        if not events:
            return [pb.stats_pb2.KvEventBatch(events=[], truncated=truncated)]
        # Stream in batches (chunk size up to 64 events per batch)
        batches = []
        chunk_size = 64
        for idx in range(0, len(events), chunk_size):
            batches.append(
                pb.stats_pb2.KvEventBatch(
                    events=events[idx : idx + chunk_size],
                    truncated=(truncated if idx == 0 else False),
                )
            )
        return batches

    def release_handoffs(self, req: Any) -> Any:
        results: list[Any] = []
        with self._lock:
            for item in req.items:
                if item.ctx_instance_id and item.ctx_instance_id != self.instance_id:
                    raise ControlRpcError(
                        STATUS_INVALID_ARGUMENT,
                        f"ctx_instance_id mismatch: {item.ctx_instance_id!r} != {self.instance_id!r}",
                    )
                state = self.active_handoffs.get(item.disagg_request_id)
                if state is None:
                    status = pb.control_pb2.RELEASE_HANDOFF_STATUS_NOT_FOUND
                elif state == "TRANSFERRING":
                    status = pb.control_pb2.RELEASE_HANDOFF_STATUS_IN_TRANSFER
                elif state == "RUNNING_CTX":
                    self.active_handoffs[item.disagg_request_id] = "TOMBSTONE"
                    status = pb.control_pb2.RELEASE_HANDOFF_STATUS_PENDING_CANCELLED
                else:
                    self.active_handoffs.pop(item.disagg_request_id, None)
                    status = pb.control_pb2.RELEASE_HANDOFF_STATUS_RELEASED
                results.append(pb.control_pb2.ReleaseHandoffResult(key=item, status=status))
        return pb.control_pb2.ReleaseHandoffsResponse(results=results)

    def get_transceiver_state(self, req: Any) -> Any:
        del req
        with self._lock:
            return pb.control_pb2.GetTransceiverStateResponse(state=self.transceiver_state)

    def lora_load(self, req: Any) -> Any:
        adapter = req.adapter
        if not adapter.HasField("path") or not adapter.path:
            raise ControlRpcError(STATUS_INVALID_ARGUMENT, "LoraLoadRequest requires adapter.path")
        with self._lock:
            existing = self.loras.get(adapter.adapter_id)
            if existing is not None:
                if existing.path != adapter.path:
                    raise ControlRpcError(
                        STATUS_ALREADY_EXISTS,
                        (
                            f"LoRA adapter_id={adapter.adapter_id} conflict: "
                            f"existing path={existing.path!r} != {adapter.path!r}"
                        ),
                    )
                return pb.control_pb2.LoraLoadResponse(adapter=existing)
            stored = pb.common_pb2.LoraAdapterInfo()
            stored.CopyFrom(adapter)
            if stored.format == pb.common_pb2.LORA_FORMAT_UNSPECIFIED:
                stored.format = pb.common_pb2.LORA_FORMAT_HF
            self.loras[stored.adapter_id] = stored
        if self._on_lora_changed is not None:
            self._on_lora_changed(pb.common_pb2.LoraSetChanged(added=[stored]))
        return pb.control_pb2.LoraLoadResponse(adapter=stored)

    def lora_unload(self, req: Any) -> Any:
        removed_id = None
        with self._lock:
            if req.adapter_id in self.loras:
                self.loras.pop(req.adapter_id)
                removed_id = req.adapter_id
        if removed_id is not None and self._on_lora_changed is not None:
            self._on_lora_changed(pb.common_pb2.LoraSetChanged(removed=[removed_id]))
        return pb.control_pb2.LoraUnloadResponse()

    def lora_list(self, req: Any) -> Any:
        del req
        with self._lock:
            return pb.control_pb2.LoraListResponse(adapters=list(self.loras.values()))

    def admin(self, req: Any) -> Any:
        cmd = req.WhichOneof("command")
        if cmd is None:
            raise ControlRpcError(STATUS_INVALID_ARGUMENT, "AdminRequest missing command oneof")
        with self._lock:
            adm_cap = self.capabilities.admin
            if cmd == "start_profile":
                if not adm_cap.profile:
                    raise ControlRpcError(STATUS_UNIMPLEMENTED, "profile not enabled")
                if self.profile_active:
                    raise ControlRpcError(STATUS_ALREADY_EXISTS, "profiling already active")
                sp = req.start_profile
                self.profile_active = True
                self.profile_config = {
                    "output_dir": sp.output_dir if sp.HasField("output_dir") else None,
                    "num_steps": int(sp.num_steps) if sp.HasField("num_steps") else None,
                    "start_step": int(sp.start_step),
                    "activities": list(sp.activities),
                }
                return pb.control_pb2.AdminResponse(message="profile_started")
            if cmd == "stop_profile":
                if not adm_cap.profile:
                    raise ControlRpcError(STATUS_UNIMPLEMENTED, "profile not enabled")
                self.profile_active = False
                return pb.control_pb2.AdminResponse(message="profile_stopped")
            if cmd == "sleep":
                if not adm_cap.sleep_wakeup:
                    raise ControlRpcError(STATUS_UNIMPLEMENTED, "sleep_wakeup not enabled")
                tags = list(req.sleep.tags) or ["model", "kv_cache"]
                self.parked_tags.update(tags)
                self.memory_state = pb.control_pb2.RUNTIME_MEMORY_STATE_PARKED
                return pb.control_pb2.AdminResponse(message="slept")
            if cmd == "wakeup":
                if not adm_cap.sleep_wakeup:
                    raise ControlRpcError(STATUS_UNIMPLEMENTED, "sleep_wakeup not enabled")
                tags = list(req.wakeup.tags)
                if not tags:
                    self.parked_tags.clear()
                else:
                    for t in tags:
                        self.parked_tags.discard(t)
                self.memory_state = (
                    pb.control_pb2.RUNTIME_MEMORY_STATE_RUNNING
                    if not self.parked_tags
                    else pb.control_pb2.RUNTIME_MEMORY_STATE_PARKED
                )
                return pb.control_pb2.AdminResponse(message="woke_up")
            if cmd == "update_weights":
                if not adm_cap.update_weights:
                    raise ControlRpcError(STATUS_UNIMPLEMENTED, "update_weights not enabled")
                uw = req.update_weights
                self.updated_weights.update(dict(uw.weights))
                if uw.finalize:
                    self.weights_finalized = True
                return pb.control_pb2.AdminResponse(
                    message="weights_finalized" if uw.finalize else "weights_updated"
                )
            if cmd == "reset_prefix_cache":
                if not adm_cap.reset_prefix_cache:
                    raise ControlRpcError(STATUS_UNIMPLEMENTED, "reset_prefix_cache not enabled")
                self.prefix_cache_resets += 1
                return pb.control_pb2.AdminResponse(message="prefix_cache_reset")
            if cmd == "truncate_kv":
                if not adm_cap.truncate_kv:
                    raise ControlRpcError(STATUS_UNIMPLEMENTED, "truncate_kv not enabled")
                for e in req.truncate_kv.entries:
                    self.truncated_kv_entries.append(
                        (list(e.prefix_tokens), int(e.num_tokens_to_keep))
                    )
                return pb.control_pb2.AdminResponse(message="kv_truncated")
            if cmd == "get_memory_status":
                if not adm_cap.memory_status:
                    raise ControlRpcError(STATUS_UNIMPLEMENTED, "memory_status not enabled")
                return pb.control_pb2.AdminResponse(
                    message="ok",
                    memory_status=pb.control_pb2.RuntimeMemoryStatusInfo(
                        state=self.memory_state,
                        parked_tags=sorted(self.parked_tags),
                    ),
                )
        raise ControlRpcError(STATUS_UNIMPLEMENTED, f"Unknown admin command: {cmd!r}")


# ============================================================================
# ZmqControlServer (ROUTER side)
# ============================================================================


class ZmqControlServer:
    """Dispatches all 13 ControlService RPCs + 3 BlobService RPCs over ZMQ ROUTER binary HMAC frames."""

    DEFAULT_FETCH_CHUNK_SIZE = 256 * 1024

    def __init__(
        self,
        socket_or_wrapper: Any,
        hmac_key: Optional[bytes] = None,
        *,
        backend: Optional[ControlBackend] = None,
        mode: str = "strict",
        fetch_chunk_size: int = DEFAULT_FETCH_CHUNK_SIZE,
    ) -> None:
        if isinstance(socket_or_wrapper, ZmqRawSocketWrapper):
            self._wire = socket_or_wrapper
        else:
            if hmac_key is None:
                raise ValueError("hmac_key is required when passing a raw socket")
            self._wire = ZmqRawSocketWrapper(socket_or_wrapper, hmac_key, mode=mode, is_router=True)
        self.backend = backend if backend is not None else ControlBackend()
        self.blob_store = self.backend.blob_store
        self._fetch_chunk_size = max(1, int(fetch_chunk_size))
        # In-progress client-streaming uploads keyed by (identity, call_id)
        self._uploads: dict[tuple[Optional[bytes], int], dict[str, Any]] = {}
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def wire(self) -> ZmqRawSocketWrapper:
        return self._wire

    def get_wire_stats(self) -> dict[str, int]:
        return self._wire.get_wire_stats()

    def _send_reply(
        self,
        method_id: ControlMethodId,
        call_id: int,
        identity: Optional[bytes],
        resp_msg: Any = None,
        *,
        flags: int = FLAG_STREAM_EOF,
        status_code: int = STATUS_OK,
        status_msg: str = "",
    ) -> None:
        proto_bytes = resp_msg.SerializeToString() if resp_msg is not None else b""
        env = pack_rpc_envelope(
            call_id,
            proto_bytes,
            flags=flags,
            status_code=status_code,
            status_msg=status_msg,
        )
        self._wire.send_proto(ChannelTag.CONTROL_RESPONSE, int(method_id), env, routing_id=identity)

    def serve_once(self, *, timeout: Optional[float] = None) -> bool:
        """Receive and handle a single Control/Blob RPC frame. Returns False on SHUTDOWN_SENTINEL."""
        frame_info, identity = self._wire.recv_frame(timeout=timeout, return_identity=True)
        if not isinstance(frame_info, tuple) or len(frame_info) != 3:
            raise ServeEngineZmqError(
                f"Unexpected non-proto frame on ControlServer: {frame_info!r}"
            )
        tag, sub_tag, payload = frame_info
        if tag == ChannelTag.SHUTDOWN_SENTINEL:
            return False
        if tag != ChannelTag.CONTROL_REQUEST:
            raise ServeEngineZmqError(f"ControlServer received unexpected channel tag {tag!r}")

        call_id, flags, _sc, _smsg, proto_bytes = unpack_rpc_envelope(payload)
        try:
            method_id = ControlMethodId(sub_tag)
        except ValueError:
            self._send_reply(
                ControlMethodId.GET_INFO,
                call_id,
                identity,
                flags=FLAG_ERROR | FLAG_STREAM_EOF,
                status_code=STATUS_UNIMPLEMENTED,
                status_msg=f"Unknown ControlMethodId: {sub_tag}",
            )
            return True

        req_cls, _resp_cls = _METHOD_MSG_TYPES[method_id]
        req_msg = req_cls()
        if proto_bytes:
            req_msg.ParseFromString(proto_bytes)

        try:
            self._dispatch(method_id, call_id, flags, req_msg, identity)
        except ControlRpcError as err:
            self._send_reply(
                method_id,
                call_id,
                identity,
                flags=FLAG_ERROR | FLAG_STREAM_EOF,
                status_code=err.status_code,
                status_msg=err.rpc_message,
            )
        except KeyError as err:
            self._send_reply(
                method_id,
                call_id,
                identity,
                flags=FLAG_ERROR | FLAG_STREAM_EOF,
                status_code=STATUS_NOT_FOUND,
                status_msg=str(err),
            )
        except PermissionError as err:
            self._send_reply(
                method_id,
                call_id,
                identity,
                flags=FLAG_ERROR | FLAG_STREAM_EOF,
                status_code=STATUS_PERMISSION_DENIED,
                status_msg=str(err),
            )
        except MemoryError as err:
            self._send_reply(
                method_id,
                call_id,
                identity,
                flags=FLAG_ERROR | FLAG_STREAM_EOF,
                status_code=STATUS_RESOURCE_EXHAUSTED,
                status_msg=str(err),
            )
        except ValueError as err:
            self._send_reply(
                method_id,
                call_id,
                identity,
                flags=FLAG_ERROR | FLAG_STREAM_EOF,
                status_code=STATUS_INVALID_ARGUMENT,
                status_msg=str(err),
            )
        except Exception as err:
            self._send_reply(
                method_id,
                call_id,
                identity,
                flags=FLAG_ERROR | FLAG_STREAM_EOF,
                status_code=STATUS_INTERNAL,
                status_msg=f"{type(err).__name__}: {err}",
            )
        return True

    def _dispatch(
        self,
        method_id: ControlMethodId,
        call_id: int,
        flags: int,
        req_msg: Any,
        identity: Optional[bytes],
    ) -> None:
        if method_id == ControlMethodId.GET_INFO:
            self._send_reply(method_id, call_id, identity, self.backend.get_info(req_msg))
        elif method_id == ControlMethodId.HEALTH:
            self._send_reply(method_id, call_id, identity, self.backend.health(req_msg))
        elif method_id == ControlMethodId.GET_LOAD:
            self._send_reply(method_id, call_id, identity, self.backend.get_load(req_msg))
        elif method_id == ControlMethodId.GET_KV_CAPACITY:
            self._send_reply(method_id, call_id, identity, self.backend.get_kv_capacity(req_msg))
        elif method_id == ControlMethodId.GET_ITERATION_STATS:
            self._send_reply(
                method_id, call_id, identity, self.backend.get_iteration_stats(req_msg)
            )
        elif method_id == ControlMethodId.SUBSCRIBE_KV_EVENTS:
            batches = self.backend.subscribe_kv_events(req_msg)
            for idx, batch in enumerate(batches):
                is_last = idx == len(batches) - 1
                self._send_reply(
                    method_id,
                    call_id,
                    identity,
                    batch,
                    flags=FLAG_STREAM_EOF if is_last else FLAG_STREAM_MORE,
                )
        elif method_id == ControlMethodId.GET_KV_EVENTS:
            self._send_reply(method_id, call_id, identity, self.backend.get_kv_events(req_msg))
        elif method_id == ControlMethodId.RELEASE_HANDOFFS:
            self._send_reply(method_id, call_id, identity, self.backend.release_handoffs(req_msg))
        elif method_id == ControlMethodId.GET_TRANSCEIVER_STATE:
            self._send_reply(
                method_id, call_id, identity, self.backend.get_transceiver_state(req_msg)
            )
        elif method_id == ControlMethodId.LORA_LOAD:
            self._send_reply(method_id, call_id, identity, self.backend.lora_load(req_msg))
        elif method_id == ControlMethodId.LORA_UNLOAD:
            self._send_reply(method_id, call_id, identity, self.backend.lora_unload(req_msg))
        elif method_id == ControlMethodId.LORA_LIST:
            self._send_reply(method_id, call_id, identity, self.backend.lora_list(req_msg))
        elif method_id == ControlMethodId.ADMIN:
            self._send_reply(method_id, call_id, identity, self.backend.admin(req_msg))
        elif method_id == ControlMethodId.UPLOAD_BLOB:
            self._handle_upload_blob(call_id, flags, req_msg, identity)
        elif method_id == ControlMethodId.FETCH_BLOB:
            self._handle_fetch_blob(call_id, req_msg, identity)
        elif method_id == ControlMethodId.RELEASE_BLOBS:
            sid = int(req_msg.session_id)
            if sid == 0:
                raise ControlRpcError(
                    STATUS_INVALID_ARGUMENT,
                    "ReleaseBlobs requires a non-zero session_id",
                )
            count = self.blob_store.release(
                session_id=sid,
                blob_ids=list(req_msg.blob_ids),
                handles=list(req_msg.handles),
            )
            self._send_reply(
                method_id,
                call_id,
                identity,
                pb.control_pb2.ReleaseBlobsResponse(released_count=count),
            )
        else:
            raise ControlRpcError(STATUS_UNIMPLEMENTED, f"Unhandled method: {method_id}")

    def _handle_upload_blob(
        self,
        call_id: int,
        flags: int,
        req_msg: Any,
        identity: Optional[bytes],
    ) -> None:
        key = (identity, call_id)
        pkind = req_msg.WhichOneof("payload")
        if pkind == "header":
            hdr = req_msg.header
            sid = int(hdr.session_id)
            if sid == 0:
                raise ControlRpcError(
                    STATUS_INVALID_ARGUMENT,
                    "UploadBlob requires a non-zero session_id",
                )
            self._uploads[key] = {
                "session_id": sid,
                "total_size": int(hdr.total_size),
                "digest": bytes(hdr.digest),
                "buf": bytearray(),
            }
            if flags & FLAG_STREAM_EOF:
                # 0-byte upload complete in single frame
                state = self._uploads.pop(key)
                loc = self.blob_store.put_blob(
                    bytes(state["buf"]),
                    session_id=state["session_id"],
                    expected_digest=state["digest"],
                )
                self._send_reply(
                    ControlMethodId.UPLOAD_BLOB,
                    call_id,
                    identity,
                    pb.control_pb2.UploadBlobResponse(blob=loc),
                )
            return
        if pkind == "chunk":
            state = self._uploads.get(key)
            if state is None:
                raise ControlRpcError(
                    STATUS_INVALID_ARGUMENT, "UploadBlob chunk received before header"
                )
            state["buf"].extend(req_msg.chunk)
            if flags & FLAG_STREAM_EOF:
                self._uploads.pop(key)
                if state["total_size"] and len(state["buf"]) != state["total_size"]:
                    raise ControlRpcError(
                        STATUS_INVALID_ARGUMENT,
                        f"UploadBlob size {len(state['buf'])} != declared total_size {state['total_size']}",
                    )
                loc = self.blob_store.put_blob(
                    bytes(state["buf"]),
                    session_id=state["session_id"],
                    expected_digest=state["digest"],
                )
                self._send_reply(
                    ControlMethodId.UPLOAD_BLOB,
                    call_id,
                    identity,
                    pb.control_pb2.UploadBlobResponse(blob=loc),
                )
            return
        raise ControlRpcError(STATUS_INVALID_ARGUMENT, "UploadBlobRequest missing payload oneof")

    def _handle_fetch_blob(self, call_id: int, req_msg: Any, identity: Optional[bytes]) -> None:
        sid = int(req_msg.session_id)
        if sid == 0:
            raise ControlRpcError(
                STATUS_INVALID_ARGUMENT,
                "FetchBlob requires a non-zero session_id",
            )
        data, full_digest = self.blob_store.get_blob(
            int(req_msg.blob_id),
            session_id=sid,
            offset=int(req_msg.offset),
            length=int(req_msg.length),
        )
        base_off = int(req_msg.offset)
        slice_digest = (
            hashlib.sha256(data).digest() if req_msg.offset or req_msg.length else full_digest
        )
        if not data:
            self._send_reply(
                ControlMethodId.FETCH_BLOB,
                call_id,
                identity,
                pb.control_pb2.BlobChunk(data=b"", offset=base_off, eof=True, digest=slice_digest),
                flags=FLAG_STREAM_EOF,
            )
            return
        total = len(data)
        for pos in range(0, total, self._fetch_chunk_size):
            end = min(total, pos + self._fetch_chunk_size)
            is_last = end == total
            chunk_msg = pb.control_pb2.BlobChunk(
                data=data[pos:end],
                offset=base_off + pos,
                eof=is_last,
                digest=slice_digest if is_last else b"",
            )
            self._send_reply(
                ControlMethodId.FETCH_BLOB,
                call_id,
                identity,
                chunk_msg,
                flags=FLAG_STREAM_EOF if is_last else FLAG_STREAM_MORE,
            )

    def start_background(self, *, poll_timeout_s: float = 0.05) -> threading.Thread:
        """Start a daemon thread servicing RPCs until stop() or SHUTDOWN_SENTINEL."""
        if self._thread is not None and self._thread.is_alive():
            return self._thread
        self._stop_event.clear()

        def _loop() -> None:
            import queue as _q

            while not self._stop_event.is_set():
                try:
                    keep_going = self.serve_once(timeout=poll_timeout_s)
                    if not keep_going:
                        break
                except _q.Empty:
                    continue
                except ServeEngineZmqError:
                    if self._stop_event.is_set():
                        break
                    raise

        self._thread = threading.Thread(target=_loop, name="zmq_control_server", daemon=True)
        self._thread.start()
        return self._thread

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None


# ============================================================================
# ZmqControlClient (DEALER side)
# ============================================================================


class ZmqControlClient:
    """Zero-pickle client for all 13 ControlService RPCs + 3 BlobService RPCs over ZMQ."""

    DEFAULT_UPLOAD_CHUNK_SIZE = 256 * 1024

    def __init__(
        self,
        socket_or_wrapper: Any,
        hmac_key: Optional[bytes] = None,
        *,
        mode: str = "strict",
        timeout: Optional[float] = 10.0,
        upload_chunk_size: int = DEFAULT_UPLOAD_CHUNK_SIZE,
    ) -> None:
        if isinstance(socket_or_wrapper, ZmqRawSocketWrapper):
            self._wire = socket_or_wrapper
        else:
            if hmac_key is None:
                raise ValueError("hmac_key is required when passing a raw socket")
            self._wire = ZmqRawSocketWrapper(
                socket_or_wrapper, hmac_key, mode=mode, is_router=False
            )
        self._timeout = timeout
        self._upload_chunk_size = max(1, int(upload_chunk_size))
        self._call_lock = threading.Lock()
        self._next_call_id = 1

    @property
    def wire(self) -> ZmqRawSocketWrapper:
        return self._wire

    def get_wire_stats(self) -> dict[str, int]:
        return self._wire.get_wire_stats()

    def _alloc_call_id(self) -> int:
        cid = self._next_call_id
        self._next_call_id += 1
        return cid

    def _recv_response_frame(
        self, expected_method: ControlMethodId, expected_call_id: int, timeout: Optional[float]
    ) -> tuple[int, Any]:
        frame_info = self._wire.recv_frame(timeout=timeout)
        if not isinstance(frame_info, tuple) or len(frame_info) != 3:
            raise ServeEngineZmqError(f"Unexpected non-proto response frame: {frame_info!r}")
        tag, sub_tag, payload = frame_info
        if tag != ChannelTag.CONTROL_RESPONSE:
            raise ServeEngineZmqError(f"Expected CONTROL_RESPONSE, got {tag!r}")
        call_id, flags, status_code, status_msg, proto_bytes = unpack_rpc_envelope(payload)
        if call_id != expected_call_id:
            raise ServeEngineZmqError(
                f"Control RPC call_id mismatch: got {call_id}, expected {expected_call_id}"
            )
        if (flags & FLAG_ERROR) or status_code != STATUS_OK:
            raise ControlRpcError(status_code, status_msg)
        if sub_tag != int(expected_method):
            raise ServeEngineZmqError(
                f"Control RPC method_id mismatch: got {sub_tag}, expected {int(expected_method)}"
            )
        _req_cls, resp_cls = _METHOD_MSG_TYPES[expected_method]
        msg = resp_cls()
        if proto_bytes:
            msg.ParseFromString(proto_bytes)
        return flags, msg

    def _call_unary(
        self, method_id: ControlMethodId, req_msg: Any, *, timeout: Optional[float] = None
    ) -> Any:
        eff_timeout = self._timeout if timeout is None else timeout
        with self._call_lock:
            call_id = self._alloc_call_id()
            env = pack_rpc_envelope(call_id, req_msg.SerializeToString(), flags=FLAG_STREAM_EOF)
            self._wire.send_proto(ChannelTag.CONTROL_REQUEST, int(method_id), env)
            _flags, resp = self._recv_response_frame(method_id, call_id, eff_timeout)
            return resp

    def _call_server_stream(
        self, method_id: ControlMethodId, req_msg: Any, *, timeout: Optional[float] = None
    ) -> list[Any]:
        eff_timeout = self._timeout if timeout is None else timeout
        with self._call_lock:
            call_id = self._alloc_call_id()
            env = pack_rpc_envelope(call_id, req_msg.SerializeToString(), flags=FLAG_STREAM_EOF)
            self._wire.send_proto(ChannelTag.CONTROL_REQUEST, int(method_id), env)
            chunks: list[Any] = []
            while True:
                flags, resp = self._recv_response_frame(method_id, call_id, eff_timeout)
                chunks.append(resp)
                if flags & FLAG_STREAM_EOF:
                    break
            return chunks

    # ---- ControlService 13 RPCs ----

    def get_info(self, *, timeout: Optional[float] = None) -> Any:
        return self._call_unary(
            ControlMethodId.GET_INFO, pb.control_pb2.GetInfoRequest(), timeout=timeout
        )

    def health(self, *, probe: bool = False, timeout: Optional[float] = None) -> Any:
        return self._call_unary(
            ControlMethodId.HEALTH, pb.control_pb2.HealthRequest(probe=probe), timeout=timeout
        )

    def get_load(self, *, timeout: Optional[float] = None) -> Any:
        return self._call_unary(
            ControlMethodId.GET_LOAD, pb.control_pb2.GetLoadRequest(), timeout=timeout
        )

    def get_kv_capacity(self, *, timeout: Optional[float] = None) -> Any:
        return self._call_unary(
            ControlMethodId.GET_KV_CAPACITY,
            pb.control_pb2.GetKvCapacityRequest(),
            timeout=timeout,
        )

    def get_iteration_stats(
        self,
        *,
        since_iter: Optional[int] = None,
        max_count: int = 0,
        timeout: Optional[float] = None,
    ) -> Any:
        req = pb.control_pb2.GetIterationStatsRequest(max_count=int(max_count))
        if since_iter is not None:
            req.since_iter = int(since_iter)
        return self._call_unary(ControlMethodId.GET_ITERATION_STATS, req, timeout=timeout)

    def subscribe_kv_events(
        self, *, from_event_id: Optional[int] = None, timeout: Optional[float] = None
    ) -> list[Any]:
        req = pb.control_pb2.SubscribeKvEventsRequest()
        if from_event_id is not None:
            req.from_event_id = int(from_event_id)
        return self._call_server_stream(ControlMethodId.SUBSCRIBE_KV_EVENTS, req, timeout=timeout)

    def get_kv_events(self, *, max_count: int = 0, timeout: Optional[float] = None) -> Any:
        return self._call_unary(
            ControlMethodId.GET_KV_EVENTS,
            pb.control_pb2.GetKvEventsRequest(max_count=int(max_count)),
            timeout=timeout,
        )

    def release_handoffs(self, items: Sequence[Any], *, timeout: Optional[float] = None) -> Any:
        keys = [
            it
            if isinstance(it, pb.disagg_pb2.HandoffKey)
            else pb.disagg_pb2.HandoffKey(ctx_instance_id=str(it[0]), disagg_request_id=int(it[1]))
            for it in items
        ]
        return self._call_unary(
            ControlMethodId.RELEASE_HANDOFFS,
            pb.control_pb2.ReleaseHandoffsRequest(items=keys),
            timeout=timeout,
        )

    def get_transceiver_state(self, *, timeout: Optional[float] = None) -> Any:
        return self._call_unary(
            ControlMethodId.GET_TRANSCEIVER_STATE,
            pb.control_pb2.GetTransceiverStateRequest(),
            timeout=timeout,
        )

    def lora_load(
        self,
        adapter_id: int,
        name: str,
        path: str,
        *,
        fmt: int = pb.common_pb2.LORA_FORMAT_HF,
        timeout: Optional[float] = None,
    ) -> Any:
        req = pb.control_pb2.LoraLoadRequest(
            adapter=pb.common_pb2.LoraAdapterInfo(
                adapter_id=int(adapter_id), name=str(name), path=str(path), format=int(fmt)
            )
        )
        return self._call_unary(ControlMethodId.LORA_LOAD, req, timeout=timeout)

    def lora_unload(self, adapter_id: int, *, timeout: Optional[float] = None) -> Any:
        return self._call_unary(
            ControlMethodId.LORA_UNLOAD,
            pb.control_pb2.LoraUnloadRequest(adapter_id=int(adapter_id)),
            timeout=timeout,
        )

    def lora_list(self, *, timeout: Optional[float] = None) -> Any:
        return self._call_unary(
            ControlMethodId.LORA_LIST, pb.control_pb2.LoraListRequest(), timeout=timeout
        )

    def admin(self, admin_req: Any, *, timeout: Optional[float] = None) -> Any:
        return self._call_unary(ControlMethodId.ADMIN, admin_req, timeout=timeout)

    # ---- BlobService 3 RPCs ----

    def upload_blob(
        self,
        data: bytes,
        *,
        session_id: int = 0,
        chunk_size: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        eff_timeout = self._timeout if timeout is None else timeout
        csize = max(1, int(chunk_size or self._upload_chunk_size))
        digest = hashlib.sha256(data).digest()
        with self._call_lock:
            call_id = self._alloc_call_id()
            hdr_req = pb.control_pb2.UploadBlobRequest(
                header=pb.control_pb2.UploadBlobHeader(
                    session_id=int(session_id), total_size=len(data), digest=digest
                )
            )
            if len(data) == 0:
                env = pack_rpc_envelope(call_id, hdr_req.SerializeToString(), flags=FLAG_STREAM_EOF)
                self._wire.send_proto(
                    ChannelTag.CONTROL_REQUEST, int(ControlMethodId.UPLOAD_BLOB), env
                )
            else:
                env = pack_rpc_envelope(
                    call_id, hdr_req.SerializeToString(), flags=FLAG_STREAM_MORE
                )
                self._wire.send_proto(
                    ChannelTag.CONTROL_REQUEST, int(ControlMethodId.UPLOAD_BLOB), env
                )
                total = len(data)
                for pos in range(0, total, csize):
                    end = min(total, pos + csize)
                    is_last = end == total
                    c_req = pb.control_pb2.UploadBlobRequest(chunk=data[pos:end])
                    c_env = pack_rpc_envelope(
                        call_id,
                        c_req.SerializeToString(),
                        flags=FLAG_STREAM_EOF if is_last else FLAG_STREAM_MORE,
                    )
                    self._wire.send_proto(
                        ChannelTag.CONTROL_REQUEST, int(ControlMethodId.UPLOAD_BLOB), c_env
                    )
            _flags, resp = self._recv_response_frame(
                ControlMethodId.UPLOAD_BLOB, call_id, eff_timeout
            )
            return resp

    def fetch_blob(
        self,
        blob_id: int,
        *,
        session_id: int = 0,
        offset: int = 0,
        length: int = 0,
        timeout: Optional[float] = None,
    ) -> tuple[bytes, bytes]:
        """Fetch blob slice across streamed BlobChunks, verify digest, and return (data, digest)."""
        chunks = self._call_server_stream(
            ControlMethodId.FETCH_BLOB,
            pb.control_pb2.FetchBlobRequest(
                session_id=int(session_id),
                blob_id=int(blob_id),
                offset=int(offset),
                length=int(length),
            ),
            timeout=timeout,
        )
        out = bytearray()
        expected_offset = int(offset)
        final_digest = b""
        for chunk in chunks:
            if int(chunk.offset) != expected_offset:
                raise ServeEngineZmqError(
                    f"FetchBlob offset discontinuity: got {chunk.offset}, expected {expected_offset}"
                )
            out.extend(chunk.data)
            expected_offset += len(chunk.data)
            if chunk.eof:
                final_digest = bytes(chunk.digest)
        raw = bytes(out)
        if final_digest and hashlib.sha256(raw).digest() != final_digest:
            raise ServeEngineZmqError(f"FetchBlob blob_id={blob_id} SHA-256 verification failed")
        return raw, final_digest

    def release_blobs(
        self,
        *,
        session_id: int = 0,
        blob_ids: Sequence[int] = (),
        handles: Sequence[int] = (),
        timeout: Optional[float] = None,
    ) -> Any:
        return self._call_unary(
            ControlMethodId.RELEASE_BLOBS,
            pb.control_pb2.ReleaseBlobsRequest(
                session_id=int(session_id),
                blob_ids=[int(b) for b in blob_ids],
                handles=[int(h) for h in handles],
            ),
            timeout=timeout,
        )

    def send_shutdown(self) -> None:
        self._wire.send_shutdown(sub_tag=0)


__all__ = [
    "ControlBackend",
    "ControlMethodId",
    "ControlRpcError",
    "FLAG_ERROR",
    "FLAG_NONE",
    "FLAG_STREAM_EOF",
    "FLAG_STREAM_MORE",
    "STATUS_ALREADY_EXISTS",
    "STATUS_INTERNAL",
    "STATUS_INVALID_ARGUMENT",
    "STATUS_NOT_FOUND",
    "STATUS_OK",
    "STATUS_PERMISSION_DENIED",
    "STATUS_RESOURCE_EXHAUSTED",
    "STATUS_UNIMPLEMENTED",
    "ZmqControlClient",
    "ZmqControlServer",
    "pack_rpc_envelope",
    "unpack_rpc_envelope",
]
