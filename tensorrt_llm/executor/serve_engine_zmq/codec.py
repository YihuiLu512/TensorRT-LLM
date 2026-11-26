# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full bidirectional trtllm.serve_engine.v1 (v1.1) codec for the ZeroMQ executor transport.

Covers all 14 feature families of Table 3-1 across both aggregated and disaggregated modes:
  1. prompt_tokens, encoder_input_tokens, multimodal (MEDIA + PREPROCESSED + CAP-20 extensions
     + large tensors via INLINE / SHM / CUDA_IPC / BLOB_FETCH)
  2. SamplingParams (all 22 optional/repeated/enum fields, sparse logit_bias <-> dense bias)
  3. StopParams (7 fields: max_tokens, min_tokens, end_id, pad_id, ignore_eos, sequences, bad_sequences)
  4. OutputOptions (logprobs, logprob_rank, prompt_logprobs, tensors, metrics, return_expanded_prompt)
  5. n / best_of / beam search (num_sequences, beam_width, num_return_beams, beam_width_array,
     length_penalty, early_stopping, beam_search_diversity_rate, replace_from)
  6. GuidedDecoding (all 6 kinds incl. choice), LoRA (LoraRef), ThinkingBudget, named logits_processors
     (strict mode raises UnsupportedCallableError on arbitrary Python callables)
  7. SchedulingParams (6 fields) + queue_age_us + TraceContext
  8. KvParams (cache_salt, retention incl. TokenRangeRetention, hints incl. KvHintAction)
  9. DisaggParams (AGGREGATED / CONTEXT_ONLY / GENERATION_ONLY, disagg_request_id, schedule_style,
     SignedHandoff / KvHandoff incl. mRoPE, prefill_usage)
 10. CancelBatch (handles, reasons, all_flag, consumed_frame_seq)
 11. Columnar output Frame (12 hot columns + 5 logprobs columns + PromptInfo + FinalInfo +
     ErrorInfo + SignedHandoff + append-only streaming OutputTensor segments)
 12. GenerationResult._handle_response duck-typed response interface (ZmqStepResponse)

This module avoids top-level imports of torch/numpy/bindings so it runs cleanly in pure-Python
CPU test environments as well as full GPU runtime environments.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import math
import secrets
import struct
import sys
import threading
import time
from typing import Any, Mapping, Optional, Sequence

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec as wc

from .transport import StrictProtoWireError, UnsupportedCallableError

_IS_LITTLE_ENDIAN = sys.byteorder == "little"

# ============================================================================
# Pure-Python Tensor Wrapper + BlobStore (works with or without torch/numpy)
# ============================================================================


@dataclasses.dataclass
class RawTensor:
    """Lightweight tensor container used when neither torch nor numpy is installed."""

    dtype: int  # common_pb2.DType enum int
    shape: tuple[int, ...]
    data: bytes
    device: Optional[int] = None

    @property
    def dtype_name(self) -> str:
        return wc.DTYPE_INFO[self.dtype][1]

    @property
    def nbytes(self) -> int:
        return len(self.data)

    def to_list(self) -> list[Any]:
        """Decode flat little-endian numeric values (for assertions/debugging)."""
        fmt_map = {
            pb.common_pb2.DTYPE_F32: "f",
            pb.common_pb2.DTYPE_F64: "d",
            pb.common_pb2.DTYPE_I64: "q",
            pb.common_pb2.DTYPE_I32: "i",
            pb.common_pb2.DTYPE_I16: "h",
            pb.common_pb2.DTYPE_I8: "b",
            pb.common_pb2.DTYPE_U8: "B",
            pb.common_pb2.DTYPE_BOOL: "?",
        }
        ch = fmt_map.get(self.dtype)
        if ch is None:
            return list(self.data)
        itemsize = struct.calcsize(f"<{ch}")
        count = len(self.data) // itemsize
        if count == 0:
            return []
        return list(struct.unpack(f"<{count}{ch}", self.data))

    def tolist(self) -> list[Any]:
        """Alias matching torch.Tensor.tolist() / numpy.ndarray.tolist()."""
        return self.to_list()

    def reshape(self, *shape: int) -> "RawTensor":
        """Minimal reshape returning self (flat tolist() already returns 1D list)."""
        return self

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0


def materialize_embedding_bias(
    logit_bias: Sequence[tuple[int, float]],
    vocab_size: int,
    *,
    prefer_torch: bool = True,
) -> Any:
    """Materialize sparse [(token_id, bias), ...] into a dense float32 [vocab_size] tensor."""
    if vocab_size < 0:
        raise ValueError(f"vocab_size must be non-negative, got {vocab_size}")
    vals = [0.0] * vocab_size
    for tid, bias in logit_bias:
        idx = int(tid)
        if not (0 <= idx < vocab_size):
            raise IndexError(f"logit_bias token_id {idx} out of range [0, {vocab_size})")
        vals[idx] = float(bias)
    raw = struct.pack(f"<{vocab_size}f", *vals) if vocab_size else b""
    return _raw_to_tensor(pb.common_pb2.DTYPE_F32, (vocab_size,), raw, prefer_torch=prefer_torch)


@dataclasses.dataclass
class BlobRecord:
    """Stored blob entry owned by a session (or anonymous when session_id == 0)."""

    blob_id: int
    session_id: int
    data: bytearray
    digest: bytes
    handle: Optional[int] = None
    created_at_s: float = dataclasses.field(default_factory=time.monotonic)


class LocalBlobStore:
    """In-memory BlobStore + SHM/CUDA_IPC tracker shared by codec, control_zmq, and session_zmq."""

    def __init__(
        self,
        *,
        session_quota_bytes: int = 1 << 30,
        host_quota_bytes: int = 4 << 30,
    ) -> None:
        self._lock = threading.Lock()
        self._blobs: dict[int, BlobRecord] = {}
        self._by_session_handle: dict[tuple[int, int], set[int]] = {}
        self._session_bytes: dict[int, int] = {}
        self._total_bytes = 0
        self._session_quota_bytes = session_quota_bytes
        self._host_quota_bytes = host_quota_bytes
        self._shm_by_handle: dict[tuple[int, int], list[Any]] = {}
        self._cuda_keepalive_by_handle: dict[tuple[int, int], list[Any]] = {}
        self._cuda_keepalive_ring: list[Any] = []
        self._cuda_keepalive_max_ring = 256

    def _alloc_blob_id_locked(self) -> int:
        while True:
            bid = secrets.randbits(63) | 1
            if bid not in self._blobs:
                return bid

    def track_cuda_ipc(
        self,
        session_id: int,
        keepalive_tensor: Any,
        *,
        handle: Optional[int] = None,
    ) -> None:
        """Pin a CUDA tensor for CUDA IPC until the handle/session is released."""
        with self._lock:
            if handle is not None:
                self._cuda_keepalive_by_handle.setdefault(
                    (int(session_id), int(handle)), []
                ).append(keepalive_tensor)
            else:
                self._cuda_keepalive_ring.append(keepalive_tensor)
                if len(self._cuda_keepalive_ring) > self._cuda_keepalive_max_ring:
                    del self._cuda_keepalive_ring[
                        : len(self._cuda_keepalive_ring) - self._cuda_keepalive_max_ring
                    ]

    def put_blob(
        self,
        data: bytes | bytearray,
        *,
        session_id: int = 0,
        handle: Optional[int] = None,
        expected_digest: bytes = b"",
    ) -> Any:
        raw = bytes(data)
        digest = hashlib.sha256(raw).digest()
        if expected_digest and expected_digest != digest:
            raise ValueError("Blob SHA-256 digest mismatch on upload")
        size = len(raw)
        with self._lock:
            if self._total_bytes + size > self._host_quota_bytes:
                raise MemoryError("Host blob quota exceeded")
            if session_id != 0:
                cur_sess = self._session_bytes.get(session_id, 0)
                if cur_sess + size > self._session_quota_bytes:
                    raise MemoryError(f"Session {session_id} blob quota exceeded")
                self._session_bytes[session_id] = cur_sess + size
            blob_id = self._alloc_blob_id_locked()
            self._blobs[blob_id] = BlobRecord(
                blob_id=blob_id,
                session_id=session_id,
                data=bytearray(raw),
                digest=digest,
                handle=handle,
            )
            self._total_bytes += size
            if handle is not None:
                self._by_session_handle.setdefault((session_id, handle), set()).add(blob_id)
        return pb.common_pb2.BlobLocation(blob_id=blob_id, size=size, digest=digest)

    def append_blob(
        self,
        blob_id: int,
        chunk: bytes,
        *,
        session_id: int = 0,
    ) -> Any:
        """Append bytes to an existing append-only streaming blob segment."""
        size = len(chunk)
        with self._lock:
            rec = self._blobs.get(blob_id)
            if rec is None:
                raise KeyError(f"Unknown blob_id={blob_id}")
            if rec.session_id != session_id:
                raise PermissionError(
                    f"Session {session_id} cannot append to blob {blob_id} owned by {rec.session_id}"
                )
            if self._total_bytes + size > self._host_quota_bytes:
                raise MemoryError("Host blob quota exceeded")
            if rec.session_id != 0:
                cur_sess = self._session_bytes.get(rec.session_id, 0)
                if cur_sess + size > self._session_quota_bytes:
                    raise MemoryError(f"Session {rec.session_id} blob quota exceeded")
                self._session_bytes[rec.session_id] = cur_sess + size
            rec.data.extend(chunk)
            rec.digest = hashlib.sha256(rec.data).digest()
            self._total_bytes += size
            return pb.common_pb2.BlobLocation(
                blob_id=blob_id, size=len(rec.data), digest=rec.digest
            )

    def get_blob(
        self,
        blob_id: int,
        *,
        session_id: int = 0,
        offset: int = 0,
        length: int = 0,
    ) -> tuple[bytes, bytes]:
        """Return (slice_bytes, full_blob_sha256)."""
        offset = int(offset)
        length = int(length)
        if offset < 0 or length < 0:
            raise ValueError(
                f"Blob offset/length must be >= 0, got offset={offset}, length={length}"
            )
        with self._lock:
            rec = self._blobs.get(blob_id)
            if rec is None:
                raise KeyError(f"Blob not found: blob_id={blob_id}")
            if rec.session_id != session_id:
                raise PermissionError(
                    f"Session {session_id} cannot read blob {blob_id} owned by {rec.session_id}"
                )
            total = len(rec.data)
            if offset > total:
                raise ValueError(f"Blob offset {offset} > size {total}")
            end = total if length == 0 else min(total, offset + length)
            return bytes(rec.data[offset:end]), rec.digest

    def track_shm(self, session_id: int, handle: int, loc: Any) -> None:
        with self._lock:
            self._shm_by_handle.setdefault((session_id, handle), []).append(loc)

    def release(
        self,
        *,
        session_id: int = 0,
        blob_ids: Sequence[int] = (),
        handles: Sequence[int] = (),
    ) -> int:
        released = 0
        shm_to_unlink: list[Any] = []
        with self._lock:
            ids_to_drop: set[int] = set(int(b) for b in blob_ids)
            for h in handles:
                key = (session_id, int(h))
                ids_to_drop.update(self._by_session_handle.pop(key, set()))
                shm_to_unlink.extend(self._shm_by_handle.pop(key, ()))
                self._cuda_keepalive_by_handle.pop(key, None)
            for bid in ids_to_drop:
                rec = self._blobs.get(bid)
                if rec is None:
                    continue
                if rec.session_id != session_id:
                    continue
                self._blobs.pop(bid)
                size = len(rec.data)
                self._total_bytes = max(0, self._total_bytes - size)
                if rec.session_id != 0:
                    self._session_bytes[rec.session_id] = max(
                        0, self._session_bytes.get(rec.session_id, 0) - size
                    )
                if rec.handle is not None:
                    s = self._by_session_handle.get((rec.session_id, rec.handle))
                    if s is not None:
                        s.discard(bid)
                released += 1
        for loc in shm_to_unlink:
            wc.unlink_shm(loc)
        return released

    def release_session(self, session_id: int) -> int:
        with self._lock:
            ids = [bid for bid, rec in self._blobs.items() if rec.session_id == session_id]
            handles = list(
                {h for (sid, h) in self._shm_by_handle.keys() if sid == session_id}
                | {h for (sid, h) in self._cuda_keepalive_by_handle.keys() if sid == session_id}
            )
        return self.release(session_id=session_id, blob_ids=ids, handles=handles)

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    @property
    def blob_count(self) -> int:
        with self._lock:
            return len(self._blobs)


# ============================================================================
# TensorRef / InlineTensor helpers (support RawTensor, torch.Tensor, np.ndarray)
# ============================================================================


def _tensor_to_raw(tensor: Any) -> tuple[int, list[int], bytes, Optional[int]]:
    if isinstance(tensor, RawTensor):
        return tensor.dtype, list(tensor.shape), tensor.data, tensor.device
    device = None
    if hasattr(tensor, "is_cuda") and tensor.is_cuda:
        device = int(tensor.device.index)
    dt, shape, raw = wc.tensor_to_raw_bytes(tensor)
    return dt, shape, raw, device


def _raw_to_tensor(
    dtype: int,
    shape: Sequence[int],
    raw: bytes,
    *,
    device: Optional[int] = None,
    prefer_torch: bool = True,
) -> Any:
    if prefer_torch:
        try:
            import torch  # noqa: F401

            t = wc.raw_bytes_to_tensor(dtype, shape, raw, prefer_torch=True)
            if device is not None:
                try:
                    t = t.to(f"cuda:{device}")
                except Exception:
                    pass
            return t
        except ImportError:
            pass
    try:
        import numpy  # noqa: F401

        return wc.raw_bytes_to_tensor(dtype, shape, raw, prefer_torch=False)
    except ImportError:
        return RawTensor(dtype=dtype, shape=tuple(int(d) for d in shape), data=raw, device=device)


def encode_tensor_ref(
    tensor: Any,
    *,
    delivery_pref: Sequence[int] = (
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_SHM,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    ),
    max_inline_bytes: int = 256 * 1024,
    blob_store: Optional[LocalBlobStore] = None,
    session_id: int = 0,
    handle: Optional[int] = None,
) -> Any:
    """Encode a tensor (RawTensor / torch.Tensor / np.ndarray) into common_pb2.TensorRef."""
    if isinstance(tensor, pb.common_pb2.TensorRef):
        return tensor

    # Try CUDA_IPC first if explicitly preferred, tensor is on CUDA, and we have a blob_store
    # to pin the keepalive tensor (preventing immediate dangling IPC handles).
    if (
        delivery_pref
        and delivery_pref[0] == pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC
        and blob_store is not None
    ):
        ipc_res = wc.make_cuda_ipc_ref(tensor)
        if ipc_res is not None:
            ref_ipc, keepalive_t = ipc_res
            blob_store.track_cuda_ipc(session_id, keepalive_t, handle=handle)
            return ref_ipc

    dt, shape, raw, device = _tensor_to_raw(tensor)

    # Select delivery in preference order
    chosen = None
    for pref in delivery_pref:
        if pref == pb.common_pb2.TENSOR_DELIVERY_INLINE:
            if len(raw) <= max_inline_bytes:
                chosen = pref
                break
        elif pref == pb.common_pb2.TENSOR_DELIVERY_SHM:
            chosen = pref
            break
        elif pref == pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH and blob_store is not None:
            chosen = pref
            break
        elif pref == pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC and blob_store is not None:
            ipc_res = wc.make_cuda_ipc_ref(tensor)
            if ipc_res is not None:
                ref_ipc, keepalive_t = ipc_res
                blob_store.track_cuda_ipc(session_id, keepalive_t, handle=handle)
                return ref_ipc

    if chosen is None:
        if blob_store is not None:
            chosen = pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH
        else:
            chosen = pb.common_pb2.TENSOR_DELIVERY_INLINE

    ref = pb.common_pb2.TensorRef(dtype=dt, shape=shape)
    if device is not None:
        ref.device = int(device)

    if chosen == pb.common_pb2.TENSOR_DELIVERY_INLINE:
        ref.inline_bytes = raw
    elif chosen == pb.common_pb2.TENSOR_DELIVERY_SHM:
        loc = wc.write_shm_bytes(raw)
        ref.shm.CopyFrom(loc)
        if blob_store is not None and handle is not None:
            blob_store.track_shm(session_id, handle, loc)
    elif chosen == pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH:
        assert blob_store is not None
        loc = blob_store.put_blob(raw, session_id=session_id, handle=handle)
        ref.blob.CopyFrom(loc)
    return ref


def decode_tensor_ref(
    ref: Any,
    *,
    blob_store: Optional[LocalBlobStore] = None,
    session_id: int = 0,
    unlink_shm: bool = False,
    prefer_torch: bool = True,
) -> Any:
    """Decode common_pb2.TensorRef into a torch.Tensor / np.ndarray / RawTensor."""
    loc_kind = ref.WhichOneof("location")
    device = ref.device if ref.HasField("device") else None
    if loc_kind == "inline_bytes":
        return _raw_to_tensor(
            ref.dtype,
            list(ref.shape),
            bytes(ref.inline_bytes),
            device=device,
            prefer_torch=prefer_torch,
        )
    if loc_kind == "shm":
        raw = wc.read_shm_bytes(ref.shm, unlink=unlink_shm)
        return _raw_to_tensor(
            ref.dtype, list(ref.shape), raw, device=device, prefer_torch=prefer_torch
        )
    if loc_kind == "cuda_ipc":
        return wc.open_cuda_ipc_ref(ref)
    if loc_kind == "blob":
        if blob_store is None:
            raise ValueError(
                f"Cannot decode TensorRef.blob (blob_id={ref.blob.blob_id}) without blob_store"
            )
        raw, digest = blob_store.get_blob(ref.blob.blob_id, session_id=session_id)
        if ref.blob.digest and bytes(ref.blob.digest) != digest:
            raise ValueError(f"Blob {ref.blob.blob_id} SHA-256 verification failed")
        return _raw_to_tensor(
            ref.dtype, list(ref.shape), raw, device=device, prefer_torch=prefer_torch
        )
    raise ValueError(f"TensorRef missing location oneof (got {loc_kind!r})")


def encode_inline_tensor(tensor: Any) -> Any:
    if isinstance(tensor, pb.common_pb2.InlineTensor):
        return tensor
    dt, shape, raw, _dev = _tensor_to_raw(tensor)
    return pb.common_pb2.InlineTensor(dtype=dt, shape=shape, data=raw)


def decode_inline_tensor(msg: Any, *, prefer_torch: bool = True) -> Any:
    return _raw_to_tensor(msg.dtype, list(msg.shape), bytes(msg.data), prefer_torch=prefer_torch)


# ============================================================================
# FinishReason compatibility enum (mirrors bindings.executor.FinishReason 0..5 + protocol 6..7)
# ============================================================================


class ZmqFinishReason(enum.IntEnum):
    """Numeric FinishReason matching both common.proto FinishReason and bindings.executor.FinishReason."""

    NOT_FINISHED = 0
    END_ID = 1
    STOP_WORDS = 2
    LENGTH = 3
    TIMED_OUT = 4
    CANCELLED = 5
    ERROR = 6
    CONTEXT_DONE = 7


def _resolve_finish_reason_enum(code: int) -> Any:
    """Return bindings.executor.FinishReason if installed, else ZmqFinishReason."""
    try:
        from tensorrt_llm.bindings import executor as tllm

        mapping = {
            0: tllm.FinishReason.NOT_FINISHED,
            1: tllm.FinishReason.END_ID,
            2: tllm.FinishReason.STOP_WORDS,
            3: tllm.FinishReason.LENGTH,
            4: tllm.FinishReason.TIMED_OUT,
            5: tllm.FinishReason.CANCELLED,
            # Protocol CONTEXT_DONE (7) maps to NOT_FINISHED on GenerationResult._handle_sequence
            7: tllm.FinishReason.NOT_FINISHED,
        }
        return mapping.get(code, ZmqFinishReason(code))
    except Exception:
        if code == 7:
            return ZmqFinishReason.NOT_FINISHED
        return ZmqFinishReason(code)


# ============================================================================
# Mapping tables for Request & Response enums
# ============================================================================

_PHASE_STR_TO_PROTO: dict[str, int] = {
    "context_and_generation": pb.common_pb2.PHASE_AGGREGATED,
    "aggregated": pb.common_pb2.PHASE_AGGREGATED,
    "context_only": pb.common_pb2.PHASE_CONTEXT_ONLY,
    "generation_only": pb.common_pb2.PHASE_GENERATION_ONLY,
}
_PROTO_TO_PHASE_STR: dict[int, str] = {
    pb.common_pb2.PHASE_AGGREGATED: "context_and_generation",
    pb.common_pb2.PHASE_CONTEXT_ONLY: "context_only",
    pb.common_pb2.PHASE_GENERATION_ONLY: "generation_only",
}

_MODALITY_STR_TO_PROTO: dict[str, int] = {
    "image": pb.common_pb2.MODALITY_IMAGE,
    "video": pb.common_pb2.MODALITY_VIDEO,
    "audio": pb.common_pb2.MODALITY_AUDIO,
}
_PROTO_TO_MODALITY_STR: dict[int, str] = {v: k for k, v in _MODALITY_STR_TO_PROTO.items()}

_LORA_FORMAT_STR_TO_PROTO: dict[str, int] = {
    "hf": pb.common_pb2.LORA_FORMAT_HF,
    "nemo": pb.common_pb2.LORA_FORMAT_NEMO,
}
_PROTO_TO_LORA_FORMAT_STR: dict[int, str] = {
    pb.common_pb2.LORA_FORMAT_UNSPECIFIED: "hf",
    pb.common_pb2.LORA_FORMAT_HF: "hf",
    pb.common_pb2.LORA_FORMAT_NEMO: "nemo",
}

_LOGPROBS_MODE_STR_TO_PROTO: dict[str, int] = {
    "raw": pb.request_pb2.LOGPROBS_MODE_RAW,
    "processed": pb.request_pb2.LOGPROBS_MODE_PROCESSED,
}
_PROTO_TO_LOGPROBS_MODE_STR: dict[int, str] = {
    pb.request_pb2.LOGPROBS_MODE_UNSPECIFIED: "raw",
    pb.request_pb2.LOGPROBS_MODE_RAW: "raw",
    pb.request_pb2.LOGPROBS_MODE_PROCESSED: "processed",
}


def _schedule_style_to_proto(style: Any) -> int:
    if style is None:
        return pb.common_pb2.SCHEDULE_STYLE_UNSPECIFIED
    if isinstance(style, str):
        s = style.lower()
        if s == "context_first":
            return pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
        if s == "generation_first":
            return pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
        raise ValueError(f"Unknown schedule_style: {style!r}")
    # DisaggScheduleStyle(IntEnum): CONTEXT_FIRST=0, GENERATION_FIRST=1
    name = getattr(style, "name", None)
    if name == "CONTEXT_FIRST":
        return pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
    if name == "GENERATION_FIRST":
        return pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
    iv = int(style)
    if iv == 0:
        return pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
    if iv == 1:
        return pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
    return iv


def _proto_to_schedule_style(val: int) -> Optional[str]:
    if val == pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST:
        return "context_first"
    if val == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST:
        return "generation_first"
    return None


def _extract_tokens_list(obj: Any) -> list[int]:
    if obj is None:
        return []
    if isinstance(obj, list):
        return [int(x) for x in obj]
    if isinstance(obj, tuple):
        return [int(x) for x in obj]
    if hasattr(obj, "tolist"):
        return [int(x) for x in obj.tolist()]
    return [int(x) for x in obj]


# ============================================================================
# Decoded Request representation (host/worker side)
# ============================================================================


@dataclasses.dataclass
class DecodedRequest:
    """Complete structured request decoded from request_pb2.Request on rank0/worker."""

    handle: int
    request_id: str
    prompt_tokens: list[int]
    encoder_input_tokens: list[int]
    phase: str  # "context_and_generation" | "context_only" | "generation_only"
    streaming: bool
    queue_age_us: Optional[int]
    # Group 2: Sampling
    sampling: dict[str, Any]
    # Group 3: Stop
    stop: dict[str, Any]
    # Group 4: Output
    output: dict[str, Any]
    # Group 5/6: Guided / LoRA / Thinking / Named processors
    guided: Optional[dict[str, Any]]
    lora: Optional[dict[str, Any]]
    thinking_budget: Optional[dict[str, Any]]
    logits_processors: list[str]
    # Group 7: Scheduling + Trace
    sched: Optional[dict[str, Any]]
    trace: Optional[dict[str, str]]
    # Group 8: KV
    kv: Optional[dict[str, Any]]
    # Group 9: Disagg
    disagg: Optional[dict[str, Any]]
    # Group 1: Multimodal (MEDIA or PREPROCESSED)
    mm: Optional[dict[str, Any]]
    # Raw protobuf message preserved for zero-loss inspection / digest computation
    raw_proto: Any = None


@dataclasses.dataclass
class DecodedCancelBatch:
    """Decoded CancelBatch message."""

    cancels: list[tuple[int, int]]  # list of (handle, CancelReason)
    all: bool
    all_reason: int
    consumed_frame_seq: int


# ============================================================================
# Request Encoding Helpers (all 14 Table 3-1 families)
# ============================================================================


def _extract_logit_bias(sp: Any) -> list[Any]:
    """Extract sparse logit_bias entries from sparse pairs, dict, or dense tensor/list."""
    entries: list[Any] = []
    # Explicit sparse list/dict on sampling_params if present (e.g. logit_bias)
    sparse = getattr(sp, "logit_bias", None)
    if sparse is not None:
        if isinstance(sparse, Mapping):
            for tid, bias in sparse.items():
                val = float(bias)
                if val != 0.0:
                    entries.append(pb.request_pb2.LogitBias(token_id=int(tid), bias=val))
            return entries
        for pair in sparse:
            tid, bias = pair
            val = float(bias)
            if val != 0.0:
                entries.append(pb.request_pb2.LogitBias(token_id=int(tid), bias=val))
        return entries

    emb_bias = getattr(sp, "embedding_bias", None)
    if emb_bias is None:
        return entries

    # PR #22 sparse tuple form: tuple of (token_id, bias) pairs
    if isinstance(emb_bias, tuple) and (
        len(emb_bias) == 0 or isinstance(emb_bias[0], (tuple, list))
    ):
        for tid, bias in emb_bias:
            val = float(bias)
            if val != 0.0:
                entries.append(pb.request_pb2.LogitBias(token_id=int(tid), bias=val))
        return entries

    # Dense RawTensor / torch.Tensor / np.ndarray / list[float]
    if isinstance(emb_bias, RawTensor):
        vals = emb_bias.to_list()
    elif hasattr(emb_bias, "detach"):
        vals = emb_bias.detach().cpu().reshape(-1).tolist()
    elif hasattr(emb_bias, "tolist"):
        vals = emb_bias.reshape(-1).tolist()
    else:
        vals = list(emb_bias)
    for tid, bias in enumerate(vals):
        fval = float(bias)
        if fval != 0.0:
            entries.append(pb.request_pb2.LogitBias(token_id=tid, bias=fval))
    return entries


def _encode_sampling_params(sp: Any) -> Any:
    """Encode SamplingParams (all 22 proto fields) into request_pb2.SamplingParams."""
    msg = pb.request_pb2.SamplingParams()
    use_beam = bool(getattr(sp, "use_beam_search", False))
    n = int(getattr(sp, "n", 1) or 1)
    best_of = getattr(sp, "best_of", None)
    best_of_val = int(best_of) if best_of is not None else n

    if use_beam:
        msg.num_sequences = 1
        msg.beam_width = best_of_val
        if n != best_of_val or getattr(sp, "num_return_beams", None) is not None:
            nrb = getattr(sp, "num_return_beams", None)
            msg.num_return_beams = int(nrb if nrb is not None else n)
    else:
        msg.num_sequences = best_of_val
        msg.beam_width = int(getattr(sp, "beam_width", 1) or 1)
        nrb = getattr(sp, "num_return_beams", None)
        if nrb is not None:
            msg.num_return_beams = int(nrb)

    bwa = getattr(sp, "beam_width_array", None)
    if bwa:
        msg.beam_width_array.extend(int(x) for x in bwa)

    # All optional scalar fields
    optional_float_fields = (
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
    )
    for fname in optional_float_fields:
        val = getattr(sp, fname, None)
        if val is not None:
            setattr(msg, fname, float(val))

    optional_int_fields = (
        "top_k",
        "top_p_reset_ids",
        "seed",
        "prompt_ignore_length",
        "no_repeat_ngram_size",
        "early_stopping",
    )
    for fname in optional_int_fields:
        val = getattr(sp, fname, None)
        if val is not None:
            setattr(msg, fname, int(val))

    bias_entries = _extract_logit_bias(sp)
    if bias_entries:
        msg.logit_bias.extend(bias_entries)

    lp_mode = getattr(sp, "logprobs_mode", None)
    if lp_mode is not None:
        if isinstance(lp_mode, int):
            msg.logprobs_mode = lp_mode
        else:
            mode_str = str(getattr(lp_mode, "value", lp_mode)).lower()
            msg.logprobs_mode = _LOGPROBS_MODE_STR_TO_PROTO.get(
                mode_str, pb.request_pb2.LOGPROBS_MODE_RAW
            )
    return msg


def _encode_stop_params(sp: Any) -> Any:
    """Encode StopParams (all 7 fields) into request_pb2.StopParams."""
    msg = pb.request_pb2.StopParams()
    max_tokens = getattr(sp, "max_tokens", None)
    if max_tokens is not None:
        prefix = getattr(sp, "_decoder_output_token_prefix", ())
        adj = int(max_tokens) - len(prefix)
        msg.max_tokens = max(0, adj)
    min_tokens = getattr(sp, "min_tokens", None)
    if min_tokens is not None:
        msg.min_tokens = int(min_tokens)
    end_id = getattr(sp, "end_id", None)
    if end_id is not None:
        msg.end_id = int(end_id)
    pad_id = getattr(sp, "pad_id", None)
    if pad_id is not None:
        msg.pad_id = int(pad_id)
    ignore_eos = bool(getattr(sp, "ignore_eos", False))
    msg.ignore_eos = ignore_eos

    # Stop sequences: prefer _get_stop_words() if callable, else stop_token_ids + _stop_word_ids
    stop_seqs: list[list[int]] = []
    if not ignore_eos:
        explicit_seqs = getattr(sp, "stop_sequences", None)
        if explicit_seqs is not None:
            stop_seqs = [[int(t) for t in seq] for seq in explicit_seqs]
        elif callable(getattr(sp, "_get_stop_words", None)):
            stop_seqs = [[int(t) for t in seq] for seq in (sp._get_stop_words() or ())]
        else:
            for tid in getattr(sp, "stop_token_ids", None) or ():
                stop_seqs.append([int(tid)])
            for seq in getattr(sp, "_stop_word_ids", None) or ():
                stop_seqs.append([int(t) for t in seq])
    for seq in stop_seqs:
        msg.sequences.append(pb.common_pb2.TokenSeq(tokens=seq))

    # Bad sequences
    bad_seqs: list[list[int]] = []
    explicit_bad = getattr(sp, "bad_sequences", None)
    if explicit_bad is not None:
        bad_seqs = [[int(t) for t in seq] for seq in explicit_bad]
    elif callable(getattr(sp, "_get_bad_words", None)):
        bad_seqs = [[int(t) for t in seq] for seq in (sp._get_bad_words() or ())]
    else:
        for tid in getattr(sp, "bad_token_ids", None) or ():
            bad_seqs.append([int(tid)])
        for seq in getattr(sp, "_bad_word_ids", None) or ():
            bad_seqs.append([int(t) for t in seq])
    for seq in bad_seqs:
        msg.bad_sequences.append(pb.common_pb2.TokenSeq(tokens=seq))
    return msg


def _encode_output_options(sp: Any, req: Any) -> Optional[Any]:
    """Encode OutputOptions into request_pb2.OutputOptions."""
    msg = pb.request_pb2.OutputOptions()
    has_any = False

    logprobs = getattr(sp, "logprobs", None)
    if logprobs is not None:
        msg.logprobs = int(logprobs)
        has_any = True

    lp_rank = getattr(sp, "logprob_rank", None)
    if lp_rank is not None:
        msg.logprob_rank = bool(lp_rank)
        has_any = True

    prompt_lp = getattr(sp, "prompt_logprobs", None)
    if prompt_lp is not None:
        msg.prompt_logprobs = int(prompt_lp)
        has_any = True

    # Tensors
    ctx_logits = bool(getattr(sp, "return_context_logits", False))
    gen_logits = bool(getattr(sp, "return_generation_logits", False))
    enc_out = bool(getattr(sp, "return_encoder_output", False))
    routed_exp = bool(getattr(sp, "return_routed_experts", False))
    add_ctx = list(getattr(sp, "additional_context_outputs", None) or ())
    add_gen = list(getattr(sp, "additional_generation_outputs", None) or ())
    add_model = list(getattr(sp, "additional_model_outputs", None) or ())
    # Legacy additional_model_outputs populates both context & generation unless split
    for name in add_model:
        if name not in add_ctx and name not in add_gen:
            add_gen.append(str(name))
    if ctx_logits or gen_logits or enc_out or routed_exp or add_ctx or add_gen:
        msg.tensors.context_logits = ctx_logits
        msg.tensors.generation_logits = gen_logits
        msg.tensors.encoder_output = enc_out
        msg.tensors.routed_experts = routed_exp
        msg.tensors.additional_context.extend(add_ctx)
        msg.tensors.additional_generation.extend(add_gen)
        has_any = True

    # Metrics
    perf = bool(getattr(sp, "return_perf_metrics", False))
    tb = bool(
        getattr(sp, "return_time_breakdown", False) or getattr(req, "return_time_breakdown", False)
    )
    dec_stats = bool(
        getattr(sp, "return_decoding_stats", False) or getattr(req, "return_decoding_stats", False)
    )
    if perf or tb or dec_stats:
        msg.metrics.perf = perf
        msg.metrics.time_breakdown = tb
        msg.metrics.decoding_stats = dec_stats
        has_any = True

    ret_exp = bool(
        getattr(sp, "return_expanded_prompt", False)
        or getattr(req, "return_expanded_prompt", False)
    )
    if ret_exp:
        msg.return_expanded_prompt = True
        has_any = True

    return msg if has_any else None


def _encode_guided_decoding(gd: Any) -> Optional[Any]:
    """Encode GuidedDecoding (all 6 kinds including choice)."""
    if gd is None:
        return None
    if isinstance(gd, pb.request_pb2.GuidedDecoding):
        return gd
    msg = pb.request_pb2.GuidedDecoding()

    if isinstance(gd, Mapping):
        json_schema = gd.get("json_schema") or gd.get("json")
        json_obj = gd.get("json_object", False)
        regex = gd.get("regex")
        grammar = gd.get("ebnf_grammar") or gd.get("grammar")
        stag = gd.get("structural_tag")
        choice = gd.get("choice") or gd.get("choices")
    else:
        json_schema = getattr(gd, "json_schema", None)
        if json_schema is None:
            json_schema = getattr(gd, "json", None)
        json_obj = bool(getattr(gd, "json_object", False))
        regex = getattr(gd, "regex", None)
        grammar = getattr(gd, "ebnf_grammar", None)
        if grammar is None:
            grammar = getattr(gd, "grammar", None)
        stag = getattr(gd, "structural_tag", None)
        choice = getattr(gd, "choice", None)
        if choice is None:
            choice = getattr(gd, "choices", None)

    if json_schema is not None:
        if isinstance(json_schema, str):
            msg.json_schema = json_schema
        elif hasattr(json_schema, "model_json_schema"):
            msg.json_schema = json.dumps(json_schema.model_json_schema(), sort_keys=True)
        else:
            msg.json_schema = json.dumps(json_schema, sort_keys=True)
        return msg
    if json_obj:
        msg.json_object = True
        return msg
    if regex is not None:
        msg.regex = str(regex)
        return msg
    if grammar is not None:
        msg.ebnf_grammar = str(grammar)
        return msg
    if stag is not None:
        msg.structural_tag = str(stag)
        return msg
    if choice is not None:
        msg.choice.choices.extend(str(c) for c in choice)
        return msg
    return None


def _encode_processors_and_thinking(
    sp: Any, req: Any, *, strict: bool
) -> tuple[Optional[Any], list[str]]:
    """Extract ThinkingBudget and named logits_processors; reject arbitrary callables in strict mode."""
    thinking_msg: Optional[Any] = None
    named_procs: list[str] = []

    # 1. Explicit ThinkingBudget object/dict on request or sampling_params
    tb = getattr(req, "thinking_budget", None) or getattr(sp, "thinking_budget", None)
    if tb is not None:
        if isinstance(tb, pb.request_pb2.ThinkingBudget):
            thinking_msg = tb
        elif isinstance(tb, Mapping):
            thinking_msg = pb.request_pb2.ThinkingBudget(
                budget=int(tb["budget"]),
                start_tokens=[int(t) for t in tb.get("start_tokens", ())],
                end_tokens=[int(t) for t in tb.get("end_tokens", ())],
            )
        else:
            thinking_msg = pb.request_pb2.ThinkingBudget(
                budget=int(getattr(tb, "budget", getattr(tb, "thinking_token_budget", 0))),
                start_tokens=[
                    int(t)
                    for t in getattr(
                        tb, "start_tokens", getattr(tb, "reasoning_start_token_ids", ())
                    )
                ],
                end_tokens=[
                    int(t)
                    for t in getattr(tb, "end_tokens", getattr(tb, "reasoning_end_token_ids", ()))
                ],
            )

    # 2. Named logits processors list (string names)
    explicit_names = getattr(req, "logits_processors", None) or getattr(
        sp, "logits_processors", None
    )
    if explicit_names:
        for item in explicit_names:
            if isinstance(item, str):
                named_procs.append(item)
            else:
                if strict:
                    raise UnsupportedCallableError(
                        f"Arbitrary Python logits processor {item!r} cannot be sent in strict proto mode; "
                        "register a named processor on the engine instead."
                    )
                raise StrictProtoWireError(f"Non-string logits_processors entry: {item!r}")

    # 3. Legacy SamplingParams.logits_processor (callable or ThinkingBudgetLogitsProcessor)
    raw_proc = getattr(sp, "logits_processor", None)
    if raw_proc is not None:
        proc_list = raw_proc if isinstance(raw_proc, (list, tuple)) else [raw_proc]
        for proc in proc_list:
            if proc is None:
                continue
            if isinstance(proc, str):
                named_procs.append(proc)
                continue
            cls_name = type(proc).__name__
            if cls_name == "ThinkingBudgetLogitsProcessor" and hasattr(
                proc, "thinking_token_budget"
            ):
                thinking_msg = pb.request_pb2.ThinkingBudget(
                    budget=int(proc.thinking_token_budget),
                    start_tokens=[int(t) for t in proc.reasoning_start_token_ids],
                    end_tokens=[int(t) for t in proc.reasoning_end_token_ids],
                )
                continue
            if strict:
                raise UnsupportedCallableError(
                    f"Arbitrary Python callable logits_processor ({type(proc).__qualname__}) "
                    "is rejected in strict proto mode (REQ-53 requires registered processor names)."
                )
            raise UnsupportedCallableError(
                f"Cannot encode callable logits_processor ({type(proc).__qualname__}) into proto"
            )

    # 4. apply_batched_logits_processor legacy flag
    if (
        bool(getattr(sp, "apply_batched_logits_processor", False))
        and "default_batched" not in named_procs
    ):
        named_procs.append("default_batched")

    return thinking_msg, named_procs


def _encode_lora(lora: Any) -> Optional[Any]:
    if lora is None:
        return None
    if isinstance(lora, pb.request_pb2.LoraRef):
        return lora
    if isinstance(lora, Mapping):
        adapter_id = int(lora["adapter_id"])
        name = str(lora.get("name", str(adapter_id)))
        path = lora.get("path")
        fmt = lora.get("format", "hf")
    else:
        adapter_id = int(getattr(lora, "adapter_id", getattr(lora, "lora_int_id", 0)))
        name = str(getattr(lora, "name", getattr(lora, "lora_name", str(adapter_id))))
        path = getattr(lora, "path", getattr(lora, "lora_path", None))
        fmt = getattr(lora, "ckpt_source", getattr(lora, "lora_ckpt_source", "hf"))
    msg = pb.request_pb2.LoraRef(adapter_id=adapter_id, name=name)
    if path is not None and path != "":
        msg.path = str(path)
    if isinstance(fmt, int):
        msg.format = fmt
    else:
        msg.format = _LORA_FORMAT_STR_TO_PROTO.get(str(fmt).lower(), pb.common_pb2.LORA_FORMAT_HF)
    return msg


def _encode_scheduling(req: Any) -> Optional[Any]:
    sched = getattr(req, "scheduling_params", None)
    conv = getattr(req, "conversation_params", None)
    priority = getattr(req, "priority", None)
    if sched is None and conv is None and priority is None:
        return None
    msg = pb.request_pb2.SchedulingParams()
    has_any = False
    if priority is not None:
        msg.priority = float(priority)
        has_any = True
    if sched is not None:
        dp_rank = getattr(sched, "attention_dp_rank", None)
        if dp_rank is not None:
            msg.attention_dp_rank = int(dp_rank)
            has_any = True
        dp_relax = getattr(sched, "attention_dp_relax", None)
        if dp_relax is not None:
            msg.attention_dp_relax = bool(dp_relax)
            has_any = True
        hierarchy = getattr(sched, "agent_hierarchy", None)
        if hierarchy:
            for agent_type, node_id in hierarchy:
                msg.agent_hierarchy.append(
                    pb.request_pb2.AgentHierarchyNode(
                        agent_type=str(agent_type), node_id=int(node_id)
                    )
                )
            has_any = True
        affinity = getattr(sched, "subagent_affinity_id", None)
        if affinity is not None:
            msg.subagent_affinity_id = str(affinity)
            has_any = True
        conv_id = getattr(sched, "conversation_id", None)
        if conv_id is not None:
            msg.conversation_id = str(conv_id)
            has_any = True
    if conv is not None:
        cid = getattr(conv, "conversation_id", None)
        if cid is not None:
            msg.conversation_id = str(cid)
            has_any = True
    return msg if has_any else None


def _encode_kv_params(req: Any) -> Optional[Any]:
    salt = getattr(req, "cache_salt", None)
    ret = getattr(req, "kv_cache_retention_config", None)
    hints = getattr(req, "kv_hints", None)
    if salt is None and ret is None and hints is None:
        return None
    msg = pb.request_pb2.KvParams()
    if salt is not None:
        msg.cache_salt = str(salt)
    if ret is not None:
        if isinstance(ret, pb.request_pb2.KvRetention):
            msg.retention.CopyFrom(ret)
        else:
            ranges = getattr(ret, "token_range_retention_configs", None)
            if ranges is None:
                ranges = getattr(ret, "ranges", ())
            for r in ranges or ():
                tr = pb.request_pb2.TokenRangeRetention(
                    token_start=int(getattr(r, "token_start", 0)),
                    priority=int(getattr(r, "priority", 35)),
                )
                te = getattr(r, "token_end", None)
                if te is not None:
                    tr.token_end = int(te)
                dur = getattr(r, "duration_ms", None)
                if dur is not None:
                    # Handle datetime.timedelta or int ms
                    if hasattr(dur, "total_seconds"):
                        tr.duration_ms = int(dur.total_seconds() * 1000)
                    else:
                        tr.duration_ms = int(dur)
                msg.retention.ranges.append(tr)
            dec_prio = getattr(ret, "decode_retention_priority", None)
            if dec_prio is None:
                dec_prio = getattr(ret, "decode_priority", 35)
            msg.retention.decode_priority = int(dec_prio if dec_prio is not None else 35)
            dec_dur = getattr(ret, "decode_duration_ms", None)
            if dec_dur is not None:
                if hasattr(dec_dur, "total_seconds"):
                    msg.retention.decode_duration_ms = int(dec_dur.total_seconds() * 1000)
                else:
                    msg.retention.decode_duration_ms = int(dec_dur)
            tmode = getattr(ret, "transfer_mode", 0)
            if tmode is not None:
                msg.retention.transfer_mode = int(tmode)
            directory = getattr(ret, "directory", None)
            if directory is not None:
                msg.retention.directory = str(directory)
    if hints is not None:
        if isinstance(hints, pb.request_pb2.KvHints):
            msg.hints.CopyFrom(hints)
        else:
            # Support KvHintsSnapshot (.wire_json), KvHintsEnvelope, or plain dict
            if hasattr(hints, "wire_json"):
                env_dict = json.loads(hints.wire_json.decode("utf-8"))
            elif hasattr(hints, "model_dump"):
                env_dict = hints.model_dump(mode="json")
            elif isinstance(hints, Mapping):
                env_dict = dict(hints)
            else:
                raise TypeError(f"Unsupported kv_hints type: {type(hints).__name__}")
            known_env = {"protocol_version", "message_id", "actions"}
            msg.hints.protocol_version = str(env_dict.get("protocol_version", "0.1"))
            msg.hints.message_id = str(env_dict.get("message_id", ""))
            extra_env = {k: v for k, v in env_dict.items() if k not in known_env}
            if extra_env:
                msg.hints.unknown_fields = json.dumps(
                    extra_env, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            known_act = {"action_id", "action_type", "action_version", "payload"}
            for act in env_dict.get("actions", ()):
                act_msg = pb.request_pb2.KvHintAction(
                    action_id=str(act["action_id"]),
                    action_type=str(act["action_type"]),
                    action_version=str(act["action_version"]),
                    payload=json.dumps(
                        act.get("payload", {}), sort_keys=True, separators=(",", ":")
                    ).encode("utf-8"),
                )
                extra_act = {k: v for k, v in act.items() if k not in known_act}
                if extra_act:
                    act_msg.unknown_fields = json.dumps(
                        extra_act, sort_keys=True, separators=(",", ":")
                    ).encode("utf-8")
                msg.hints.actions.append(act_msg)
    return msg


def _encode_trace(headers: Any) -> Optional[Any]:
    if not headers:
        return None
    if isinstance(headers, pb.request_pb2.TraceContext):
        return headers
    tp = headers.get("traceparent", "")
    ts = headers.get("tracestate", "")
    if not tp and not ts:
        return None
    return pb.request_pb2.TraceContext(traceparent=str(tp), tracestate=str(ts))


def _encode_first_token_logprob_list(
    entries: Sequence[Any], first_gen_tokens: Sequence[int]
) -> list[Any]:
    out: list[Any] = []
    for idx, entry in enumerate(entries):
        fallback_tid = int(first_gen_tokens[idx]) if idx < len(first_gen_tokens) else 0
        # Entry may be a per-beam list of 1 token logprob, a dict[int, Logprob], or a float
        if isinstance(entry, list) and len(entry) == 1:
            entry = entry[0]
        if isinstance(entry, (int, float)):
            out.append(
                pb.disagg_pb2.FirstTokenLogprob(token_id=fallback_tid, logprob=float(entry), rank=0)
            )
        elif isinstance(entry, Mapping):
            # Ordered mapping: top-k then chosen (or single entry for chosen)
            items = list(entry.items())
            chosen_tid = fallback_tid
            chosen_lp = float("nan")
            chosen_rank = 0
            topk_msgs: list[Any] = []
            for tid, lp_obj in items:
                tid_i = int(tid)
                lp_val = float(getattr(lp_obj, "logprob", lp_obj))
                rank_val = int(getattr(lp_obj, "rank", 0) or 0)
                if tid_i == fallback_tid or len(items) == 1:
                    chosen_tid = tid_i
                    chosen_lp = lp_val
                    chosen_rank = rank_val
                topk_msgs.append(pb.disagg_pb2.TopLogprob(token_id=tid_i, logprob=lp_val))
            if math.isnan(chosen_lp) and items:
                tid0, lp0 = items[0]
                chosen_tid = int(tid0)
                chosen_lp = float(getattr(lp0, "logprob", lp0))
                chosen_rank = int(getattr(lp0, "rank", 0) or 0)
            out.append(
                pb.disagg_pb2.FirstTokenLogprob(
                    token_id=chosen_tid,
                    logprob=chosen_lp,
                    rank=chosen_rank,
                    topk=topk_msgs,
                )
            )
    return out


def _encode_prefill_usage(usage: Any) -> Optional[Any]:
    if usage is None:
        return None
    if isinstance(usage, pb.common_pb2.PrefillUsage):
        return usage
    if isinstance(usage, Mapping):
        details = usage.get("prompt_tokens_details") or {}
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(details.get("cached_tokens", usage.get("cached_tokens", 0)))
        return pb.common_pb2.PrefillUsage(prompt_tokens=pt, cached_tokens=ct)
    return pb.common_pb2.PrefillUsage(
        prompt_tokens=int(getattr(usage, "prompt_tokens", 0)),
        cached_tokens=int(getattr(usage, "cached_tokens", 0)),
    )


def _decode_prefill_usage(msg: Any) -> dict[str, Any]:
    pt = int(msg.prompt_tokens)
    ct = int(msg.cached_tokens)
    return {
        "prompt_tokens": pt,
        "completion_tokens": 0,
        "total_tokens": pt,
        "prompt_tokens_details": {"cached_tokens": ct},
    }


def _encode_disagg(
    dp: Any,
    *,
    ctx_instance_id: str = "local-ctx",
    transfer_backend: str = "nixl",
    handoff_key: Optional[bytes] = None,
    handoff_key_id: str = "",
) -> tuple[int, Optional[Any]]:
    """Encode DisaggregatedParams -> (Phase enum, request_pb2.DisaggParams | None)."""
    if dp is None:
        return pb.common_pb2.PHASE_AGGREGATED, None
    req_type = getattr(dp, "request_type", None) or "context_and_generation"
    phase = _PHASE_STR_TO_PROTO.get(str(req_type).lower())
    if phase is None:
        raise ValueError(f"Unknown disagg request_type: {req_type!r}")
    if phase == pb.common_pb2.PHASE_AGGREGATED:
        return phase, None

    msg = pb.request_pb2.DisaggParams()
    disagg_rid = getattr(dp, "disagg_request_id", None)
    if disagg_rid is None:
        disagg_rid = getattr(dp, "ctx_request_id", None)
    if disagg_rid is not None:
        msg.request_id = int(disagg_rid)
    msg.schedule_style = _schedule_style_to_proto(getattr(dp, "schedule_style", None))

    ctx_usage = getattr(dp, "ctx_usage", None)
    if ctx_usage is not None:
        pu = _encode_prefill_usage(ctx_usage)
        if pu is not None:
            msg.prefill_usage.CopyFrom(pu)

    if phase == pb.common_pb2.PHASE_GENERATION_ONLY:
        # Use pre-built SignedHandoff if carried on dp, else construct unsigned KvHandoff envelope
        existing_signed = getattr(dp, "signed_handoff", None)
        if isinstance(existing_signed, pb.disagg_pb2.SignedHandoff):
            msg.handoff.CopyFrom(existing_signed)
        else:
            ho = pb.disagg_pb2.KvHandoff(
                disagg_request_id=int(disagg_rid or 0),
                ctx_instance_id=str(
                    getattr(dp, "ctx_instance_id", ctx_instance_id) or ctx_instance_id
                ),
                ctx_endpoint=str(getattr(dp, "ctx_info_endpoint", None) or ""),
                transfer_backend=str(
                    getattr(dp, "transfer_backend", transfer_backend) or transfer_backend
                ),
                schedule_style=msg.schedule_style or pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
            )
            ctx_rid = getattr(dp, "ctx_request_id", None)
            if ctx_rid is not None:
                ho.ctx_engine_request_id = int(ctx_rid)
            ctx_dp_rank = getattr(dp, "ctx_dp_rank", None)
            if ctx_dp_rank is not None:
                ho.ctx_dp_rank = int(ctx_dp_rank)
            opaque = getattr(dp, "opaque_state", None)
            if opaque is not None:
                ho.opaque_state = bytes(opaque)
            fgt = getattr(dp, "first_gen_tokens", None)
            if fgt:
                ho.first_gen_tokens.extend(int(t) for t in fgt)
            fglp = getattr(dp, "first_gen_log_probs", None)
            if fglp:
                ho.first_gen_logprobs.extend(_encode_first_token_logprob_list(fglp, fgt or ()))
            fglogits = getattr(dp, "first_gen_logits", None)
            if fglogits:
                for t in fglogits:
                    ho.first_gen_logits.append(encode_inline_tensor(t))
            drafts = getattr(dp, "draft_tokens", None)
            if drafts:
                ho.draft_tokens.extend(int(t) for t in drafts)
            rts = getattr(dp, "remote_tail_start", None)
            if rts is not None:
                ho.remote_tail_start = int(rts)
            # Multimodal P/D handoff (positions/lengths + mRoPE tensors)
            mm_pos = getattr(dp, "multimodal_positions", None)
            mm_len = getattr(dp, "multimodal_lengths", None)
            mrope_ids = getattr(dp, "mrope_position_ids", None)
            mrope_deltas = getattr(dp, "mrope_position_deltas", None)
            if mm_pos or mm_len or mrope_ids is not None or mrope_deltas is not None:
                if mm_pos:
                    ho.multimodal.positions.extend(int(p) for p in mm_pos)
                if mm_len:
                    ho.multimodal.lengths.extend(int(x) for x in mm_len)
                if mrope_ids is not None:
                    ho.multimodal.mrope_position_ids.CopyFrom(encode_inline_tensor(mrope_ids))
                if mrope_deltas is not None:
                    ho.multimodal.mrope_position_deltas.CopyFrom(encode_inline_tensor(mrope_deltas))
            # gen-first RendezvousTicket if present
            rticket = getattr(dp, "rendezvous_ticket", None)
            if isinstance(rticket, pb.disagg_pb2.RendezvousTicket):
                ho.rendezvous_ticket.CopyFrom(rticket)
            eff_mt = getattr(dp, "effective_max_tokens", None)
            if eff_mt is not None:
                ho.effective_max_tokens.value = int(eff_mt)
            exp_ttl = getattr(dp, "expires_after_ms", None)
            if exp_ttl is not None:
                ho.expires_after_ms = int(exp_ttl)
            signed = wc.sign_handoff(ho, key=handoff_key, key_id=handoff_key_id)
            msg.handoff.CopyFrom(signed)
    return phase, msg


def _encode_multimodal(
    mm_params: Any,
    *,
    delivery_pref: Sequence[int],
    max_inline_bytes: int,
    blob_store: Optional[LocalBlobStore],
    session_id: int,
    handle: int,
) -> Optional[Any]:
    """Encode MultimodalInput (MEDIA or PREPROCESSED + CAP-20 extensions + large tensors)."""
    if mm_params is None:
        return None
    if isinstance(mm_params, pb.request_pb2.MultimodalInput):
        return mm_params

    msg = pb.request_pb2.MultimodalInput()

    # Check MEDIA mode first
    media_items = getattr(mm_params, "media", None)
    if media_items is None and isinstance(mm_params, Mapping):
        media_items = mm_params.get("media")
    if media_items:
        msg.mode = pb.request_pb2.MULTIMODAL_MODE_MEDIA
        for idx, item in enumerate(media_items):
            if isinstance(item, pb.request_pb2.MediaItem):
                msg.media.append(item)
                continue
            get_f = (
                (lambda k, d=None, o=item: o.get(k, d))
                if isinstance(item, Mapping)
                else (lambda k, d=None, o=item: getattr(o, k, d))
            )
            mod = get_f("modality", "image")
            mod_enum = (
                mod
                if isinstance(mod, int)
                else _MODALITY_STR_TO_PROTO.get(str(mod).lower(), pb.common_pb2.MODALITY_IMAGE)
            )
            mi = pb.request_pb2.MediaItem(
                modality=mod_enum,
                mime_type=str(get_f("mime_type", "") or ""),
                placeholder_index=int(get_f("placeholder_index", idx)),
            )
            uid = get_f("uuid")
            if uid is not None:
                mi.uuid = str(uid)
            url = get_f("url")
            data = get_f("data")
            blob = get_f("blob")
            if blob is not None:
                if isinstance(blob, pb.common_pb2.BlobLocation):
                    mi.blob.CopyFrom(blob)
                else:
                    mi.blob.blob_id = int(blob["blob_id"])
                    mi.blob.size = int(blob.get("size", 0))
                    if blob.get("digest"):
                        mi.blob.digest = bytes(blob["digest"])
            elif url is not None:
                mi.url = str(url)
            elif data is not None:
                raw_data = bytes(data)
                if len(raw_data) > max_inline_bytes and blob_store is not None:
                    loc = blob_store.put_blob(raw_data, session_id=session_id, handle=handle)
                    mi.blob.CopyFrom(loc)
                else:
                    mi.data = raw_data
            msg.media.append(mi)

        io_opts = (
            mm_params.get("io_options")
            if isinstance(mm_params, Mapping)
            else getattr(mm_params, "io_options", None)
        )
        if io_opts:
            msg.io_options.CopyFrom(wc.dict_to_typed_extension("mm.io", dict(io_opts)))
        proc_opts = (
            mm_params.get("processor_options")
            if isinstance(mm_params, Mapping)
            else getattr(mm_params, "processor_options", None)
        )
        if proc_opts:
            msg.processor_options.CopyFrom(
                wc.dict_to_typed_extension("mm.processor", dict(proc_opts))
            )
        return msg

    # PREPROCESSED mode (native MultimodalParams or dict)
    msg.mode = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
    mm_input = (
        mm_params.get("multimodal_input")
        if isinstance(mm_params, Mapping)
        else getattr(mm_params, "multimodal_input", None)
    )
    mm_data = (
        mm_params.get("multimodal_data")
        if isinstance(mm_params, Mapping)
        else getattr(mm_params, "multimodal_data", None)
    )
    io_opts = (
        mm_params.get("io_options")
        if isinstance(mm_params, Mapping)
        else getattr(mm_params, "io_options", None)
    )
    proc_opts = (
        mm_params.get("processor_options")
        if isinstance(mm_params, Mapping)
        else getattr(mm_params, "processor_options", None)
    )
    if io_opts:
        msg.io_options.CopyFrom(wc.dict_to_typed_extension("mm.io", dict(io_opts)))
    if proc_opts:
        msg.processor_options.CopyFrom(wc.dict_to_typed_extension("mm.processor", dict(proc_opts)))

    # Items (REQ-14)
    if mm_input is not None:
        hashes = getattr(mm_input, "multimodal_hashes", ()) or ()
        positions = getattr(mm_input, "multimodal_positions", ()) or ()
        lengths = getattr(mm_input, "multimodal_lengths", ()) or ()
        uuids = getattr(mm_input, "multimodal_uuids", None)
        offsets = getattr(mm_input, "multimodal_item_run_cu_offsets", None)
        run_pos = getattr(mm_input, "multimodal_run_positions", None) or ()
        run_len = getattr(mm_input, "multimodal_run_lengths", None) or ()
        for i, h in enumerate(hashes):
            if isinstance(h, (bytes, bytearray)):
                h_bytes = bytes(h)
            else:
                h_bytes = struct.pack(f"<{len(h)}i", *[int(v) for v in h])
            item_msg = pb.request_pb2.MultimodalItem(
                hash=h_bytes,
                position=int(positions[i]),
                length=int(lengths[i]),
            )
            if uuids is not None and i < len(uuids) and uuids[i] is not None:
                item_msg.uuid = str(uuids[i])
            if offsets is not None and i + 1 < len(offsets):
                r0, r1 = int(offsets[i]), int(offsets[i + 1])
                item_msg.run_positions.extend(int(p) for p in run_pos[r0:r1])
                item_msg.run_lengths.extend(int(x) for x in run_len[r0:r1])
            msg.items.append(item_msg)

    # Precomputed embeddings (REQ-16)
    embeddings = (
        mm_params.get("embeddings")
        if isinstance(mm_params, Mapping)
        else getattr(mm_params, "embeddings", None)
    )
    if embeddings:
        for idx, emb in enumerate(embeddings):
            if isinstance(emb, tuple) and len(emb) == 2:
                e_idx, e_tensor = emb
            elif isinstance(emb, Mapping):
                e_idx, e_tensor = int(emb["item_index"]), emb["tensor"]
            else:
                e_idx, e_tensor = idx, emb
            msg.embeddings.append(
                pb.request_pb2.PrecomputedEmbedding(
                    item_index=int(e_idx),
                    tensor=encode_tensor_ref(
                        e_tensor,
                        delivery_pref=delivery_pref,
                        max_inline_bytes=max_inline_bytes,
                        blob_store=blob_store,
                        session_id=session_id,
                        handle=handle,
                    ),
                )
            )

    # Model inputs (REQ-15) & ItemMetadata (REQ-17)
    def _is_shared_tensor_dict(obj: Any) -> bool:
        if not isinstance(obj, Mapping) or "method_key" not in obj:
            return False
        return ("tensor_size" in obj and ("storage_handle" in obj or "local_token" in obj)) or (
            "local_token" in obj and "producer_pid" in obj
        )

    def _resolve_shared_tensor_dict(obj: Mapping[str, Any]) -> Any:
        from tensorrt_llm._torch.shared_tensor import SharedTensorContainer

        return SharedTensorContainer.from_dict(dict(obj)).get_local_view()

    def _flatten_model_inputs(prefix: str, obj: Any) -> None:
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                if k == "multimodal_encoder_item_metadata":
                    _encode_item_metadata(v, msg.item_metadata)
                    continue
                path = f"{prefix}.{k}" if prefix else str(k)
                if _is_shared_tensor_dict(v):
                    _append_model_input(path, _resolve_shared_tensor_dict(v))
                elif isinstance(v, Mapping):
                    _flatten_model_inputs(path, v)
                else:
                    _append_model_input(path, v)

    def _append_model_input(path: str, val: Any) -> None:
        if val is None:
            return
        if _is_shared_tensor_dict(val):
            val = _resolve_shared_tensor_dict(val)
        if isinstance(val, (RawTensor, pb.common_pb2.TensorRef)) or hasattr(val, "shape"):
            ref = encode_tensor_ref(
                val,
                delivery_pref=delivery_pref,
                max_inline_bytes=max_inline_bytes,
                blob_store=blob_store,
                session_id=session_id,
                handle=handle,
            )
            msg.model_inputs.append(pb.request_pb2.ModelInput(path=path, tensor=ref))
        elif isinstance(val, bool):
            msg.model_inputs.append(
                pb.request_pb2.ModelInput(
                    path=path, i64_list=pb.common_pb2.I64List(values=[1 if val else 0])
                )
            )
        elif isinstance(val, int):
            msg.model_inputs.append(
                pb.request_pb2.ModelInput(
                    path=path, i64_list=pb.common_pb2.I64List(values=[int(val)])
                )
            )
        elif isinstance(val, float):
            msg.model_inputs.append(
                pb.request_pb2.ModelInput(
                    path=path, f64_list=pb.common_pb2.F64List(values=[float(val)])
                )
            )
        elif isinstance(val, str):
            raw_s = val.encode("utf-8")
            ref = pb.common_pb2.TensorRef(
                dtype=pb.common_pb2.DTYPE_U8,
                shape=[len(raw_s)],
                inline_bytes=raw_s,
            )
            msg.model_inputs.append(pb.request_pb2.ModelInput(path=f"__str__:{path}", tensor=ref))
        elif isinstance(val, (list, tuple)):
            if len(val) == 0:
                msg.model_inputs.append(
                    pb.request_pb2.ModelInput(path=path, i64_list=pb.common_pb2.I64List(values=[]))
                )
            elif all(isinstance(x, int) and not isinstance(x, bool) for x in val):
                msg.model_inputs.append(
                    pb.request_pb2.ModelInput(
                        path=path, i64_list=pb.common_pb2.I64List(values=[int(x) for x in val])
                    )
                )
            elif all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
                msg.model_inputs.append(
                    pb.request_pb2.ModelInput(
                        path=path, f64_list=pb.common_pb2.F64List(values=[float(x) for x in val])
                    )
                )
            elif all(
                isinstance(x, (RawTensor, pb.common_pb2.TensorRef))
                or hasattr(x, "shape")
                or _is_shared_tensor_dict(x)
                for x in val
            ):
                for idx_i, elem in enumerate(val):
                    _append_model_input(f"{path}.__list__.{idx_i}", elem)
            else:
                raise TypeError(f"Unsupported model_input list at {path!r}: {val!r}")
        else:
            raise TypeError(f"Unsupported model_input value at {path!r}: {type(val).__name__}")

    def _encode_item_metadata(meta: Any, dst: Any) -> None:
        if meta is None:
            return
        for mod, idx in getattr(meta, "item_refs", ()):
            dst.item_refs.append(
                pb.request_pb2.MultimodalItemRef(modality=str(mod), index=int(idx))
            )
        enc_lens = getattr(meta, "encoder_token_lengths", None)
        if enc_lens is not None:
            dst.encoder_token_lengths.values.extend(int(x) for x in enc_lens)
        out_lens = getattr(meta, "output_embedding_lengths", None)
        if out_lens is not None:
            dst.output_embedding_lengths.values.extend(int(x) for x in out_lens)
        partitions = getattr(meta, "input_partitions", None) or {}
        for mod, fields_map in partitions.items():
            for fname, part in fields_map.items():
                pmsg = pb.request_pb2.MultimodalPartition(modality=str(mod), field=str(fname))
                iax = getattr(part, "item_axis", None)
                if iax is not None:
                    pmsg.item_axis = int(iax)
                ilens = getattr(part, "item_lengths", None)
                if ilens is not None:
                    pmsg.item_lengths.extend(int(x) for x in ilens)
                dst.partitions.append(pmsg)

    if mm_data:
        _flatten_model_inputs("", mm_data)

    explicit_meta = (
        mm_params.get("item_metadata")
        if isinstance(mm_params, Mapping)
        else getattr(mm_params, "item_metadata", None)
    )
    if explicit_meta is not None and not msg.item_metadata.item_refs:
        _encode_item_metadata(explicit_meta, msg.item_metadata)

    return msg


def encode_generation_requests(
    requests: Sequence[Any],
    *,
    consumed_frame_seq: int = 0,
    blob_store: Optional[LocalBlobStore] = None,
    session_id: int = 0,
    delivery_pref: Sequence[int] = (
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_SHM,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    ),
    max_inline_bytes: int = 256 * 1024,
    strict: bool = True,
    handoff_key: Optional[bytes] = None,
    handoff_key_id: str = "",
) -> Any:
    """Encode GenerationRequest objects into session_pb2.ClientMessage(submit_batch=...)."""
    batch = pb.session_pb2.SubmitBatch(consumed_frame_seq=int(consumed_frame_seq))
    seen_handles: set[int] = set()

    for idx, req in enumerate(requests):
        if isinstance(req, pb.request_pb2.Request):
            batch.requests.append(req)
            continue

        handle = getattr(req, "id", None)
        if handle is None:
            handle = getattr(req, "handle", idx)
        handle = int(handle)
        if handle in seen_handles:
            raise ValueError(f"Duplicate handle {handle} within SubmitBatch")
        seen_handles.add(handle)

        sp = req.sampling_params
        prompt_tokens = _extract_tokens_list(getattr(req, "prompt_token_ids", None))
        enc_tokens = _extract_tokens_list(getattr(req, "encoder_input_token_ids", None))

        phase, disagg_msg = _encode_disagg(
            getattr(req, "disaggregated_params", None),
            handoff_key=handoff_key,
            handoff_key_id=handoff_key_id,
        )

        pb_req = pb.request_pb2.Request(
            handle=handle,
            request_id=str(getattr(req, "request_id", "") or ""),
            prompt_tokens=prompt_tokens,
            encoder_input_tokens=enc_tokens,
            phase=phase,
            streaming=bool(getattr(req, "streaming", False)),
        )

        # queue_age_us (from explicit queue_age_us or disagg.orig_elapsed_s)
        q_age = getattr(req, "queue_age_us", None)
        if q_age is None:
            dp = getattr(req, "disaggregated_params", None)
            orig_elapsed = getattr(dp, "orig_elapsed_s", None) if dp is not None else None
            if orig_elapsed is not None:
                q_age = max(0, int(round(float(orig_elapsed) * 1_000_000)))
        if q_age is not None:
            pb_req.queue_age_us = int(q_age)

        # Sampling & Stop
        pb_req.sampling.CopyFrom(_encode_sampling_params(sp))
        pb_req.stop.CopyFrom(_encode_stop_params(sp))

        # Output options
        out_msg = _encode_output_options(sp, req)
        if out_msg is not None:
            pb_req.output.CopyFrom(out_msg)

        # ThinkingBudget & named logits processors (strict rejects arbitrary callables)
        thinking_msg, proc_names = _encode_processors_and_thinking(sp, req, strict=strict)
        if thinking_msg is not None:
            pb_req.thinking_budget.CopyFrom(thinking_msg)
        if proc_names:
            pb_req.logits_processors.extend(proc_names)

        # Guided decoding
        gd_msg = _encode_guided_decoding(getattr(sp, "guided_decoding", None))
        if gd_msg is not None:
            pb_req.guided.CopyFrom(gd_msg)

        # LoRA
        lora_msg = _encode_lora(getattr(req, "lora_request", None))
        if lora_msg is not None:
            pb_req.lora.CopyFrom(lora_msg)

        # Scheduling
        sched_msg = _encode_scheduling(req)
        if sched_msg is not None:
            pb_req.sched.CopyFrom(sched_msg)

        # KV
        kv_msg = _encode_kv_params(req)
        if kv_msg is not None:
            pb_req.kv.CopyFrom(kv_msg)

        # Trace
        trace_msg = _encode_trace(getattr(req, "trace_headers", None))
        if trace_msg is not None:
            pb_req.trace.CopyFrom(trace_msg)

        # Disagg
        if disagg_msg is not None:
            pb_req.disagg.CopyFrom(disagg_msg)

        # Multimodal
        mm_msg = _encode_multimodal(
            getattr(req, "multimodal_params", None),
            delivery_pref=delivery_pref,
            max_inline_bytes=max_inline_bytes,
            blob_store=blob_store,
            session_id=session_id,
            handle=handle,
        )
        if mm_msg is not None:
            pb_req.mm.CopyFrom(mm_msg)

        batch.requests.append(pb_req)

    return pb.session_pb2.ClientMessage(submit_batch=batch)


# ============================================================================
# Request Decoding (SubmitBatch -> list[DecodedRequest])
# ============================================================================


def _decode_sampling_params(msg: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "num_sequences": int(msg.num_sequences) if msg.num_sequences else 1,
        "beam_width": int(msg.beam_width) if msg.beam_width else 1,
        "num_return_beams": int(msg.num_return_beams) if msg.HasField("num_return_beams") else None,
        "beam_width_array": list(msg.beam_width_array) if msg.beam_width_array else None,
        "logprobs_mode": _PROTO_TO_LOGPROBS_MODE_STR.get(msg.logprobs_mode, "raw"),
    }
    for fname in (
        "temperature",
        "top_k",
        "top_p",
        "top_p_decay",
        "top_p_min",
        "top_p_reset_ids",
        "min_p",
        "seed",
        "repetition_penalty",
        "presence_penalty",
        "frequency_penalty",
        "prompt_ignore_length",
        "no_repeat_ngram_size",
        "length_penalty",
        "early_stopping",
        "beam_search_diversity_rate",
    ):
        out[fname] = getattr(msg, fname) if msg.HasField(fname) else None
    out["logit_bias"] = [(int(lb.token_id), float(lb.bias)) for lb in msg.logit_bias]
    return out


def _decode_stop_params(msg: Any) -> dict[str, Any]:
    return {
        "max_tokens": int(msg.max_tokens) if msg.HasField("max_tokens") else None,
        "min_tokens": int(msg.min_tokens) if msg.HasField("min_tokens") else None,
        "end_id": int(msg.end_id) if msg.HasField("end_id") else None,
        "pad_id": int(msg.pad_id) if msg.HasField("pad_id") else None,
        "ignore_eos": bool(msg.ignore_eos),
        "sequences": [list(s.tokens) for s in msg.sequences],
        "bad_sequences": [list(s.tokens) for s in msg.bad_sequences],
    }


def _decode_output_options(msg: Any) -> dict[str, Any]:
    return {
        "logprobs": int(msg.logprobs) if msg.HasField("logprobs") else None,
        "logprob_rank": bool(msg.logprob_rank) if msg.HasField("logprob_rank") else True,
        "prompt_logprobs": int(msg.prompt_logprobs) if msg.HasField("prompt_logprobs") else None,
        "tensors": {
            "context_logits": bool(msg.tensors.context_logits),
            "generation_logits": bool(msg.tensors.generation_logits),
            "encoder_output": bool(msg.tensors.encoder_output),
            "routed_experts": bool(msg.tensors.routed_experts),
            "additional_context": list(msg.tensors.additional_context),
            "additional_generation": list(msg.tensors.additional_generation),
        },
        "metrics": {
            "perf": bool(msg.metrics.perf),
            "time_breakdown": bool(msg.metrics.time_breakdown),
            "decoding_stats": bool(msg.metrics.decoding_stats),
        },
        "return_expanded_prompt": bool(msg.return_expanded_prompt),
    }


def _decode_guided(msg: Any) -> Optional[dict[str, Any]]:
    kind = msg.WhichOneof("kind")
    if kind is None:
        return None
    if kind == "choice":
        return {"kind": "choice", "choices": list(msg.choice.choices)}
    return {"kind": kind, "value": getattr(msg, kind)}


def _decode_multimodal(
    msg: Any,
    *,
    blob_store: Optional[LocalBlobStore],
    session_id: int,
    unlink_shm: bool,
    prefer_torch: bool,
) -> Optional[dict[str, Any]]:
    if msg.mode == pb.request_pb2.MULTIMODAL_MODE_NONE:
        return None
    res: dict[str, Any] = {
        "mode": "media" if msg.mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA else "preprocessed",
        "io_options": wc.typed_extension_to_dict(msg.io_options)
        if msg.HasField("io_options")
        else {},
        "processor_options": (
            wc.typed_extension_to_dict(msg.processor_options)
            if msg.HasField("processor_options")
            else {}
        ),
    }
    if msg.mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA:
        media_list = []
        for item in msg.media:
            src_kind = item.WhichOneof("source")
            entry: dict[str, Any] = {
                "modality": _PROTO_TO_MODALITY_STR.get(item.modality, "image"),
                "mime_type": item.mime_type,
                "uuid": item.uuid if item.HasField("uuid") else None,
                "placeholder_index": int(item.placeholder_index),
                "source_kind": src_kind,
            }
            if src_kind == "url":
                entry["url"] = item.url
            elif src_kind == "data":
                entry["data"] = bytes(item.data)
            elif src_kind == "blob":
                entry["blob_id"] = int(item.blob.blob_id)
                if blob_store is not None:
                    raw, digest = blob_store.get_blob(item.blob.blob_id, session_id=session_id)
                    if item.blob.digest and bytes(item.blob.digest) != digest:
                        raise ValueError(f"Media blob {item.blob.blob_id} digest mismatch")
                    entry["data"] = raw
            media_list.append(entry)
        res["media"] = media_list
        return res

    # PREPROCESSED
    res["items"] = [
        {
            "hash": bytes(it.hash),
            "hash_i32": list(struct.unpack(f"<{len(it.hash) // 4}i", it.hash))
            if len(it.hash) % 4 == 0
            else [],
            "uuid": it.uuid if it.HasField("uuid") else None,
            "position": int(it.position),
            "length": int(it.length),
            "run_positions": list(it.run_positions),
            "run_lengths": list(it.run_lengths),
        }
        for it in msg.items
    ]
    model_inputs: dict[str, Any] = {}
    for mi in msg.model_inputs:
        vkind = mi.WhichOneof("value")
        if vkind == "tensor":
            model_inputs[mi.path] = decode_tensor_ref(
                mi.tensor,
                blob_store=blob_store,
                session_id=session_id,
                unlink_shm=unlink_shm,
                prefer_torch=prefer_torch,
            )
        elif vkind == "i64_list":
            model_inputs[mi.path] = list(mi.i64_list.values)
        elif vkind == "f64_list":
            model_inputs[mi.path] = list(mi.f64_list.values)
    res["model_inputs"] = model_inputs

    res["embeddings"] = [
        {
            "item_index": int(emb.item_index),
            "tensor": decode_tensor_ref(
                emb.tensor,
                blob_store=blob_store,
                session_id=session_id,
                unlink_shm=unlink_shm,
                prefer_torch=prefer_torch,
            ),
        }
        for emb in msg.embeddings
    ]

    if msg.HasField("item_metadata"):
        im = msg.item_metadata
        res["item_metadata"] = {
            "item_refs": [(r.modality, int(r.index)) for r in im.item_refs],
            "encoder_token_lengths": (
                list(im.encoder_token_lengths.values)
                if im.HasField("encoder_token_lengths")
                else None
            ),
            "output_embedding_lengths": (
                list(im.output_embedding_lengths.values)
                if im.HasField("output_embedding_lengths")
                else None
            ),
            "partitions": [
                {
                    "modality": p.modality,
                    "field": p.field,
                    "item_axis": int(p.item_axis) if p.HasField("item_axis") else None,
                    "item_lengths": list(p.item_lengths) if p.item_lengths else None,
                }
                for p in im.partitions
            ],
        }
    else:
        res["item_metadata"] = None
    return res


def _decode_handoff_dict(
    signed: Any,
    *,
    handoff_keys: Optional[dict[str, bytes]] = None,
    require_signature: bool = False,
    prefer_torch: bool = True,
) -> dict[str, Any]:
    ho = wc.verify_and_unpack_handoff(
        signed, keys=handoff_keys, require_signature=require_signature
    )
    first_gen_lp = []
    for entry in ho.first_gen_logprobs:
        if entry.topk:
            d: dict[int, ZmqLogprob] = {}
            for rank_i, cand in enumerate(entry.topk, 1):
                d[int(cand.token_id)] = ZmqLogprob(
                    logprob=float(cand.logprob),
                    rank=int(entry.rank)
                    if int(cand.token_id) == int(entry.token_id) and entry.rank
                    else rank_i,
                )
            if int(entry.token_id) not in d:
                d[int(entry.token_id)] = ZmqLogprob(
                    logprob=float(entry.logprob), rank=int(entry.rank) or None
                )
            first_gen_lp.append(d)
        else:
            first_gen_lp.append(float(entry.logprob))

    mm_ho = None
    if ho.HasField("multimodal"):
        mm_ho = {
            "positions": list(ho.multimodal.positions),
            "lengths": list(ho.multimodal.lengths),
            "mrope_position_ids": (
                decode_inline_tensor(ho.multimodal.mrope_position_ids, prefer_torch=prefer_torch)
                if ho.multimodal.HasField("mrope_position_ids")
                else None
            ),
            "mrope_position_deltas": (
                decode_inline_tensor(ho.multimodal.mrope_position_deltas, prefer_torch=prefer_torch)
                if ho.multimodal.HasField("mrope_position_deltas")
                else None
            ),
        }

    return {
        "disagg_request_id": int(ho.disagg_request_id),
        "ctx_instance_id": ho.ctx_instance_id,
        "ctx_engine_request_id": (
            int(ho.ctx_engine_request_id) if ho.HasField("ctx_engine_request_id") else None
        ),
        "ctx_dp_rank": int(ho.ctx_dp_rank) if ho.HasField("ctx_dp_rank") else None,
        "ctx_endpoint": ho.ctx_endpoint,
        "transfer_backend": ho.transfer_backend,
        "opaque_state": bytes(ho.opaque_state) if ho.opaque_state else None,
        "schedule_style": _proto_to_schedule_style(ho.schedule_style),
        "first_gen_tokens": list(ho.first_gen_tokens),
        "first_gen_logprobs": first_gen_lp,
        "first_gen_logits": [
            decode_inline_tensor(t, prefer_torch=prefer_torch) for t in ho.first_gen_logits
        ],
        "draft_tokens": list(ho.draft_tokens),
        "remote_tail_start": (
            int(ho.remote_tail_start) if ho.HasField("remote_tail_start") else None
        ),
        "multimodal": mm_ho,
        "request_digest": bytes(ho.request_digest),
        "engine_state": bytes(ho.engine_state),
        "expires_after_ms": int(ho.expires_after_ms),
        "expanded_prompt_tokens": (
            list(ho.expanded_prompt_tokens.tokens)
            if ho.HasField("expanded_prompt_tokens")
            else None
        ),
        "effective_max_tokens": (
            (int(ho.effective_max_tokens.value), bool(ho.effective_max_tokens.clamped))
            if ho.HasField("effective_max_tokens")
            else None
        ),
        "digest_version": int(ho.digest_version),
        "signed_handoff": signed,
        "raw_handoff": ho,
    }


def decode_submit_batch(
    batch: Any,
    *,
    blob_store: Optional[LocalBlobStore] = None,
    session_id: int = 0,
    unlink_shm: bool = False,
    prefer_torch: bool = True,
    handoff_keys: Optional[dict[str, bytes]] = None,
    require_handoff_signature: bool = False,
) -> list[DecodedRequest]:
    """Decode session_pb2.SubmitBatch (or ClientMessage) into list[DecodedRequest]."""
    if isinstance(batch, pb.session_pb2.ClientMessage):
        if batch.WhichOneof("payload") != "submit_batch":
            raise ValueError(
                f"Expected submit_batch ClientMessage, got {batch.WhichOneof('payload')!r}"
            )
        batch = batch.submit_batch

    decoded: list[DecodedRequest] = []
    for req in batch.requests:
        phase_str = _PROTO_TO_PHASE_STR.get(req.phase, "context_and_generation")
        sampling = _decode_sampling_params(req.sampling)
        stop = _decode_stop_params(req.stop)
        output = _decode_output_options(req.output)
        guided = _decode_guided(req.guided) if req.HasField("guided") else None
        lora = None
        if req.HasField("lora"):
            lora = {
                "adapter_id": int(req.lora.adapter_id),
                "name": req.lora.name,
                "path": req.lora.path if req.lora.HasField("path") else None,
                "format": _PROTO_TO_LORA_FORMAT_STR.get(req.lora.format, "hf"),
            }
        thinking = None
        if req.HasField("thinking_budget"):
            thinking = {
                "budget": int(req.thinking_budget.budget),
                "start_tokens": list(req.thinking_budget.start_tokens),
                "end_tokens": list(req.thinking_budget.end_tokens),
            }
        sched = None
        if req.HasField("sched"):
            s = req.sched
            sched = {
                "priority": float(s.priority) if s.HasField("priority") else None,
                "attention_dp_rank": (
                    int(s.attention_dp_rank) if s.HasField("attention_dp_rank") else None
                ),
                "attention_dp_relax": (
                    bool(s.attention_dp_relax) if s.HasField("attention_dp_relax") else True
                ),
                "agent_hierarchy": [(n.agent_type, int(n.node_id)) for n in s.agent_hierarchy],
                "subagent_affinity_id": (
                    s.subagent_affinity_id if s.HasField("subagent_affinity_id") else None
                ),
                "conversation_id": s.conversation_id if s.HasField("conversation_id") else None,
            }
        trace = None
        if req.HasField("trace"):
            trace = {
                "traceparent": req.trace.traceparent,
                "tracestate": req.trace.tracestate,
            }
        kv = None
        if req.HasField("kv"):
            kv = {
                "cache_salt": req.kv.cache_salt if req.kv.HasField("cache_salt") else None,
                "retention": None,
                "hints": None,
            }
            if req.kv.HasField("retention"):
                r = req.kv.retention
                kv["retention"] = {
                    "ranges": [
                        {
                            "token_start": int(tr.token_start),
                            "token_end": int(tr.token_end) if tr.HasField("token_end") else None,
                            "priority": int(tr.priority),
                            "duration_ms": (
                                int(tr.duration_ms) if tr.HasField("duration_ms") else None
                            ),
                        }
                        for tr in r.ranges
                    ],
                    "decode_priority": int(r.decode_priority),
                    "decode_duration_ms": (
                        int(r.decode_duration_ms) if r.HasField("decode_duration_ms") else None
                    ),
                    "transfer_mode": int(r.transfer_mode),
                    "directory": r.directory if r.HasField("directory") else None,
                }
            if req.kv.HasField("hints"):
                h = req.kv.hints
                kv["hints"] = {
                    "protocol_version": h.protocol_version,
                    "message_id": h.message_id,
                    "unknown_fields": (
                        json.loads(h.unknown_fields.decode("utf-8"))
                        if h.HasField("unknown_fields")
                        else None
                    ),
                    "actions": [
                        {
                            "action_id": a.action_id,
                            "action_type": a.action_type,
                            "action_version": a.action_version,
                            "payload": json.loads(a.payload.decode("utf-8")) if a.payload else {},
                            "unknown_fields": (
                                json.loads(a.unknown_fields.decode("utf-8"))
                                if a.HasField("unknown_fields")
                                else None
                            ),
                        }
                        for a in h.actions
                    ],
                }
        disagg = None
        if req.HasField("disagg"):
            d = req.disagg
            disagg = {
                "phase": phase_str,
                "request_id": int(d.request_id) if d.HasField("request_id") else None,
                "schedule_style": _proto_to_schedule_style(d.schedule_style),
                "prefill_usage": (
                    _decode_prefill_usage(d.prefill_usage) if d.HasField("prefill_usage") else None
                ),
                "handoff": (
                    _decode_handoff_dict(
                        d.handoff,
                        handoff_keys=handoff_keys,
                        require_signature=require_handoff_signature,
                        prefer_torch=prefer_torch,
                    )
                    if d.HasField("handoff")
                    else None
                ),
            }
        mm = (
            _decode_multimodal(
                req.mm,
                blob_store=blob_store,
                session_id=session_id,
                unlink_shm=unlink_shm,
                prefer_torch=prefer_torch,
            )
            if req.HasField("mm")
            else None
        )

        decoded.append(
            DecodedRequest(
                handle=int(req.handle),
                request_id=req.request_id,
                prompt_tokens=list(req.prompt_tokens),
                encoder_input_tokens=list(req.encoder_input_tokens),
                phase=phase_str,
                streaming=bool(req.streaming),
                queue_age_us=int(req.queue_age_us) if req.HasField("queue_age_us") else None,
                sampling=sampling,
                stop=stop,
                output=output,
                guided=guided,
                lora=lora,
                thinking_budget=thinking,
                logits_processors=list(req.logits_processors),
                sched=sched,
                trace=trace,
                kv=kv,
                disagg=disagg,
                mm=mm,
                raw_proto=req,
            )
        )
    return decoded


# ============================================================================
# CancelBatch Codec
# ============================================================================


def encode_cancel_batch(
    handles: Sequence[int] = (),
    *,
    reason: int = pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED,
    reasons: Optional[Sequence[int]] = None,
    all_flag: bool = False,
    all_reason: Optional[int] = None,
    consumed_frame_seq: int = 0,
) -> Any:
    """Encode a CancelBatch inside session_pb2.ClientMessage."""
    cb = pb.session_pb2.CancelBatch(
        all=bool(all_flag),
        all_reason=int(all_reason if all_reason is not None else reason),
        consumed_frame_seq=int(consumed_frame_seq),
    )
    for i, h in enumerate(handles):
        r = int(reasons[i]) if (reasons is not None and i < len(reasons)) else int(reason)
        cb.cancels.append(pb.session_pb2.CancelItem(handle=int(h), reason=r))
    return pb.session_pb2.ClientMessage(cancel_batch=cb)


def decode_cancel_batch(msg: Any) -> DecodedCancelBatch:
    """Decode session_pb2.CancelBatch (or ClientMessage) into DecodedCancelBatch."""
    if isinstance(msg, pb.session_pb2.ClientMessage):
        if msg.WhichOneof("payload") != "cancel_batch":
            raise ValueError(
                f"Expected cancel_batch ClientMessage, got {msg.WhichOneof('payload')!r}"
            )
        msg = msg.cancel_batch
    return DecodedCancelBatch(
        cancels=[(int(c.handle), int(c.reason)) for c in msg.cancels],
        all=bool(msg.all),
        all_reason=int(msg.all_reason),
        consumed_frame_seq=int(msg.consumed_frame_seq),
    )


# ============================================================================
# PromptLogprobs columnar codec (supports inline, sharded has_more, SHM, BLOB)
# ============================================================================


@dataclasses.dataclass(slots=True)
class ZmqLogprob:
    """Duck-typed match for tensorrt_llm.executor.result.Logprob."""

    logprob: float
    rank: Optional[int] = None


def encode_prompt_logprobs(
    entries: Sequence[Any],
    target_token_ids: Sequence[int],
    *,
    start: int = 0,
    has_more: bool = False,
    max_inline_bytes: int = 0,
    delivery_pref: Sequence[int] = (pb.common_pb2.TENSOR_DELIVERY_INLINE,),
    blob_store: Optional[LocalBlobStore] = None,
    session_id: int = 0,
    handle: Optional[int] = None,
) -> Any:
    """Encode prompt logprobs into output_pb2.PromptLogprobs (inline, SHM, or Blob)."""
    count = len(entries)
    if len(target_token_ids) != count:
        raise ValueError(
            f"target_token_ids length {len(target_token_ids)} != entries length {count}"
        )
    ids: list[int] = [int(t) for t in target_token_ids]
    sampled: list[float] = []
    ranks: list[int] = []
    topk_offsets: list[int] = [0]
    topk_ids: list[int] = []
    topk_lps: list[float] = []
    has_rank = False
    has_topk = False

    for tid, entry in zip(ids, entries):
        if isinstance(entry, (int, float)):
            sampled.append(float(entry))
            ranks.append(0)
            topk_offsets.append(len(topk_ids))
        elif isinstance(entry, Mapping):
            chosen_lp = float("nan")
            chosen_rank = 0
            for cid, lp_obj in entry.items():
                cid_i = int(cid)
                lp_val = float(getattr(lp_obj, "logprob", lp_obj))
                rk_val = int(getattr(lp_obj, "rank", 0) or 0)
                if cid_i == tid:
                    chosen_lp = lp_val
                    chosen_rank = rk_val
                topk_ids.append(cid_i)
                topk_lps.append(lp_val)
            if math.isnan(chosen_lp) and entry:
                first_k = next(iter(entry))
                lp_obj = entry[first_k]
                chosen_lp = float(getattr(lp_obj, "logprob", lp_obj))
                chosen_rank = int(getattr(lp_obj, "rank", 0) or 0)
            if chosen_rank != 0:
                has_rank = True
            if topk_ids:
                has_topk = True
            sampled.append(chosen_lp)
            ranks.append(chosen_rank)
            topk_offsets.append(len(topk_ids))
        else:
            raise TypeError(f"Unsupported prompt_logprobs entry type: {type(entry).__name__}")

    inline_msg = pb.output_pb2.PromptLogprobs(
        start=int(start),
        count=count,
        has_more=bool(has_more),
    )
    if count > 0:
        inline_msg.ids = wc._pack_array("i", ids)
        inline_msg.sampled = wc._pack_array("f", sampled)
        if has_rank:
            inline_msg.rank = wc._pack_array("I", ranks)
        if has_topk:
            inline_msg.topk_offsets = wc._pack_array("I", topk_offsets)
            inline_msg.topk_ids = wc._pack_array("i", topk_ids)
            inline_msg.topk_logprobs = wc._pack_array("f", topk_lps)

    # Check if we need sideband SHM / BLOB delivery
    if max_inline_bytes > 0 and inline_msg.ByteSize() > max_inline_bytes:
        raw = inline_msg.SerializeToString()
        out = pb.output_pb2.PromptLogprobs(start=int(start), count=count, has_more=bool(has_more))
        for pref in delivery_pref:
            if pref == pb.common_pb2.TENSOR_DELIVERY_SHM:
                loc = wc.write_shm_bytes(raw)
                out.shm.CopyFrom(loc)
                if blob_store is not None and handle is not None:
                    blob_store.track_shm(session_id, handle, loc)
                return out
            if pref == pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH and blob_store is not None:
                loc = blob_store.put_blob(raw, session_id=session_id, handle=handle)
                out.blob.CopyFrom(loc)
                return out
        if blob_store is not None:
            loc = blob_store.put_blob(raw, session_id=session_id, handle=handle)
            out.blob.CopyFrom(loc)
            return out
    return inline_msg


def decode_prompt_logprobs(
    msg: Any,
    *,
    blob_store: Optional[LocalBlobStore] = None,
    session_id: int = 0,
    unlink_shm: bool = False,
) -> dict[str, Any]:
    """Decode output_pb2.PromptLogprobs (inline, SHM, or Blob) into structured prompt logprobs."""
    ref_kind = msg.WhichOneof("payload_ref")
    if ref_kind == "shm":
        raw = wc.read_shm_bytes(msg.shm, unlink=unlink_shm)
        inner = pb.output_pb2.PromptLogprobs()
        inner.ParseFromString(raw)
        return decode_prompt_logprobs(inner, blob_store=blob_store, session_id=session_id)
    if ref_kind == "blob":
        if blob_store is None:
            raise ValueError("Cannot decode PromptLogprobs.blob without blob_store")
        raw, digest = blob_store.get_blob(msg.blob.blob_id, session_id=session_id)
        if msg.blob.digest and bytes(msg.blob.digest) != digest:
            raise ValueError("PromptLogprobs blob SHA-256 verification failed")
        inner = pb.output_pb2.PromptLogprobs()
        inner.ParseFromString(raw)
        return decode_prompt_logprobs(inner, blob_store=blob_store, session_id=session_id)

    count = int(msg.count)
    if count == 0:
        return {
            "start": int(msg.start),
            "count": 0,
            "has_more": bool(msg.has_more),
            "entries": [],
            "ids": [],
        }
    ids = wc._unpack_col(msg.ids, "i", count, "prompt_logprobs.ids")
    sampled = wc._unpack_col(msg.sampled, "f", count, "prompt_logprobs.sampled")
    ranks = (
        wc._unpack_col(msg.rank, "I", count, "prompt_logprobs.rank") if msg.rank else [0] * count
    )
    if msg.topk_offsets:
        offs = wc._unpack_col(msg.topk_offsets, "I", count + 1, "prompt_logprobs.topk_offsets")
        total = offs[-1]
        t_ids = (
            wc._unpack_col(msg.topk_ids, "i", total, "prompt_logprobs.topk_ids")
            if total > 0
            else []
        )
        t_lps = (
            wc._unpack_col(msg.topk_logprobs, "f", total, "prompt_logprobs.topk_logprobs")
            if total > 0
            else []
        )
        entries: list[Any] = []
        for i in range(count):
            d: dict[int, ZmqLogprob] = {}
            c0, c1 = offs[i], offs[i + 1]
            for r_idx, ci in enumerate(range(c0, c1), 1):
                cid = t_ids[ci]
                rk = ranks[i] if (cid == ids[i] and ranks[i] != 0) else r_idx
                d[cid] = ZmqLogprob(logprob=t_lps[ci], rank=rk)
            if ids[i] not in d:
                d[ids[i]] = ZmqLogprob(logprob=sampled[i], rank=ranks[i] or None)
            entries.append(d)
    else:
        entries = [
            {ids[i]: ZmqLogprob(logprob=sampled[i], rank=ranks[i] or None)}
            if ranks[i] != 0
            else sampled[i]
            for i in range(count)
        ]
    return {
        "start": int(msg.start),
        "count": count,
        "has_more": bool(msg.has_more),
        "entries": entries,
        "ids": ids,
    }


# ============================================================================
# Duck-typed response objects compatible with GenerationResult._handle_response
# ============================================================================


@dataclasses.dataclass
class ZmqContextPhaseParams:
    """Duck-typed match for bindings.executor.ContextPhaseParams."""

    first_gen_tokens: list[int]
    req_id: int
    opaque_state: Optional[bytes] = None
    draft_tokens: Optional[list[int]] = None
    ctx_dp_rank: Optional[int] = None
    disagg_info_endpoint: Optional[str] = None


@dataclasses.dataclass
class ZmqStepResult:
    """Duck-typed match for LlmResult consumed by GenerationResult._handle_response / _handle_sequence."""

    is_final: bool = False
    is_request_done: bool = False
    sequence_index: int = 0
    output_token_ids: list[list[int]] = dataclasses.field(default_factory=lambda: [[]])
    cum_log_probs: Optional[list[float]] = None
    log_probs: Optional[list[Any]] = None
    finish_reasons: list[Any] = dataclasses.field(
        default_factory=lambda: [_resolve_finish_reason_enum(0)]
    )
    stop_index: int = wc.NO_STOP_INDEX
    replace_from: int = wc.NO_REPLACE_FROM
    row_flags: int = 0
    context_phase_params: Optional[ZmqContextPhaseParams] = None
    context_logits: Any = None
    generation_logits: Any = None
    encoder_output: Any = None
    routed_experts: Any = None
    additional_context_outputs: Optional[dict[str, Any]] = None
    additional_generation_outputs: Optional[dict[str, Any]] = None
    request_perf_metrics: Any = None
    time_breakdown_metrics: Optional[dict[str, Any]] = None
    cached_tokens: int = 0
    decoding_iter: int = 0
    avg_decoded_tokens_per_iter: Optional[float] = None
    per_pos_drafted: Optional[list[int]] = None
    per_pos_accepted: Optional[list[int]] = None
    spec_dec_totals: Optional[tuple[int, int]] = None
    ctx_usage: Optional[dict[str, Any]] = None
    usage: Optional[dict[str, int]] = None
    remote_tail_start: Optional[int] = None
    first_gen_log_probs: Optional[list[Any]] = None
    first_gen_logits: Optional[list[Any]] = None
    mm_embedding_handles: Any = None
    mrope_position_ids: Any = None
    mrope_position_deltas: Any = None
    mrope_position_ids_handle: Any = None
    mrope_position_deltas_handle: Any = None
    prompt_logprobs: Optional[dict[str, Any]] = None
    expanded_prompt_tokens: Optional[list[int]] = None
    prompt_len: Optional[int] = None
    effective_max_tokens: Optional[int] = None
    max_tokens_clamped: bool = False
    cancel_reason: int = 0
    signed_handoff: Any = None
    handoff: Optional[dict[str, Any]] = None
    streaming_tensor_ranges: list[tuple[int, str, tuple[int, int], Any]] = dataclasses.field(
        default_factory=list
    )


@dataclasses.dataclass
class ZmqStepResponse:
    """Duck-typed match for LlmResponse consumed by proxy.py and GenerationResult._handle_response.

    Satisfies `is_llm_response(rsp)` (`hasattr(rsp, "has_error")`), carries `client_id`,
    `request_id`, `error_msg`, `error_info`, and `result: ZmqStepResult`.
    """

    client_id: int
    request_id: int
    result: Optional[ZmqStepResult] = None
    error_msg: Optional[str] = None
    error_info: Optional[dict[str, Any]] = None
    frame_seq: int = 0

    def has_error(self) -> bool:
        return self.error_msg is not None


# ============================================================================
# Response Encoding (Step responses -> ServerMessage(frame=...))
# ============================================================================


def _encode_timing(timing: Any) -> Any:
    if isinstance(timing, pb.output_pb2.RequestTiming):
        return timing
    # Native C++ bindings.executor.RequestPerfMetrics has .timing_metrics & .kv_cache_metrics
    tm = getattr(timing, "timing_metrics", None)
    if tm is not None:
        arr_s = (
            tm.arrival_time.total_seconds() if hasattr(tm.arrival_time, "total_seconds") else 0.0
        )
        sched_s = (
            tm.first_scheduled_time.total_seconds()
            if hasattr(tm.first_scheduled_time, "total_seconds")
            else 0.0
        )
        ft_s = (
            tm.first_token_time.total_seconds()
            if hasattr(tm.first_token_time, "total_seconds")
            else 0.0
        )
        lt_s = (
            tm.last_token_time.total_seconds()
            if hasattr(tm.last_token_time, "total_seconds")
            else 0.0
        )
        msg = pb.output_pb2.RequestTiming(
            host_accept_ns=int(arr_s * 1e9),
            queue_us=max(0, int((sched_s - arr_s) * 1e6)) if sched_s >= arr_s else 0,
            first_scheduled_us=max(0, int((sched_s - arr_s) * 1e6)) if sched_s >= arr_s else 0,
            first_token_us=max(0, int((ft_s - arr_s) * 1e6)) if ft_s >= arr_s else 0,
            last_token_us=max(0, int((lt_s - arr_s) * 1e6)) if lt_s >= arr_s else 0,
            first_iter=int(getattr(timing, "first_iter", 0) or 0),
            last_iter=int(getattr(timing, "last_iter", 0) or 0),
        )
        kv_start = getattr(tm, "kv_cache_transfer_start", None)
        kv_end = getattr(tm, "kv_cache_transfer_end", None)
        if (
            kv_start is not None
            and hasattr(kv_start, "total_seconds")
            and kv_start.total_seconds() > 0
        ):
            msg.kv_transfer_start_us = max(0, int((kv_start.total_seconds() - arr_s) * 1e6))
        if kv_end is not None and hasattr(kv_end, "total_seconds") and kv_end.total_seconds() > 0:
            msg.kv_transfer_end_us = max(0, int((kv_end.total_seconds() - arr_s) * 1e6))
        kv_sz = getattr(tm, "kv_cache_size", 0)
        if kv_sz:
            msg.kv_transfer_bytes = int(kv_sz)
        kvm = getattr(timing, "kv_cache_metrics", None)
        if kvm is not None:
            msg.kv_blocks.allocated = int(getattr(kvm, "num_total_allocated_blocks", 0) or 0)
            msg.kv_blocks.new_blocks = int(getattr(kvm, "num_new_allocated_blocks", 0) or 0)
            msg.kv_blocks.reused = int(getattr(kvm, "num_reused_blocks", 0) or 0)
            msg.kv_blocks.missed = int(getattr(kvm, "num_missed_blocks", 0) or 0)
        return msg

    # Native RequestEventTiming -> float seconds dict (from _build_perf_metrics_dict)
    if isinstance(timing, Mapping):
        try:
            from tensorrt_llm.metrics.enums import RequestEventTiming

            if RequestEventTiming.ARRIVAL_TIME in timing:
                arr_s = float(timing.get(RequestEventTiming.ARRIVAL_TIME, 0.0) or 0.0)
                sched_s = float(timing.get(RequestEventTiming.FIRST_SCHEDULED_TIME, 0.0) or 0.0)
                ft_s = float(timing.get(RequestEventTiming.FIRST_TOKEN_TIME, 0.0) or 0.0)
                lt_s = float(timing.get(RequestEventTiming.LAST_TOKEN_TIME, 0.0) or 0.0)
                msg = pb.output_pb2.RequestTiming(
                    host_accept_ns=int(arr_s * 1e9),
                    queue_us=max(0, int((sched_s - arr_s) * 1e6)) if sched_s >= arr_s else 0,
                    first_scheduled_us=max(0, int((sched_s - arr_s) * 1e6))
                    if sched_s >= arr_s
                    else 0,
                    first_token_us=max(0, int((ft_s - arr_s) * 1e6)) if ft_s >= arr_s else 0,
                    last_token_us=max(0, int((lt_s - arr_s) * 1e6)) if lt_s >= arr_s else 0,
                )
                kv_s = float(timing.get(RequestEventTiming.KV_CACHE_TRANSFER_START, 0.0) or 0.0)
                kv_e = float(timing.get(RequestEventTiming.KV_CACHE_TRANSFER_END, 0.0) or 0.0)
                if kv_s > 0:
                    msg.kv_transfer_start_us = max(0, int((kv_s - arr_s) * 1e6))
                if kv_e > 0:
                    msg.kv_transfer_end_us = max(0, int((kv_e - arr_s) * 1e6))
                kv_sz = timing.get(RequestEventTiming.KV_CACHE_SIZE, 0)
                if kv_sz:
                    msg.kv_transfer_bytes = int(kv_sz)
                return msg
        except Exception:
            pass

    def get_f(k: str, d: Any = None) -> Any:
        return timing.get(k, d) if isinstance(timing, Mapping) else getattr(timing, k, d)

    msg = pb.output_pb2.RequestTiming(
        host_accept_ns=int(get_f("host_accept_ns", 0) or 0),
        queue_us=int(get_f("queue_us", 0) or 0),
        first_scheduled_us=int(get_f("first_scheduled_us", 0) or 0),
        first_token_us=int(get_f("first_token_us", 0) or 0),
        last_token_us=int(get_f("last_token_us", 0) or 0),
        kv_cache_hit_rate=float(get_f("kv_cache_hit_rate", 0.0) or 0.0),
        first_iter=int(get_f("first_iter", 0) or 0),
        last_iter=int(get_f("last_iter", 0) or 0),
    )
    for opt_k in ("kv_transfer_start_us", "kv_transfer_end_us", "kv_transfer_bytes"):
        v = get_f(opt_k)
        if v is not None:
            setattr(msg, opt_k, int(v))
    kvb = get_f("kv_blocks")
    if kvb is not None:
        if isinstance(kvb, Mapping):
            msg.kv_blocks.allocated = int(kvb.get("allocated", 0))
            msg.kv_blocks.new_blocks = int(kvb.get("new_blocks", 0))
            msg.kv_blocks.reused = int(kvb.get("reused", 0))
            msg.kv_blocks.missed = int(kvb.get("missed", 0))
        else:
            msg.kv_blocks.allocated = int(getattr(kvb, "allocated", 0))
            msg.kv_blocks.new_blocks = int(getattr(kvb, "new_blocks", 0))
            msg.kv_blocks.reused = int(getattr(kvb, "reused", 0))
            msg.kv_blocks.missed = int(getattr(kvb, "missed", 0))
    return msg


def _encode_time_breakdown(tb: Any) -> Any:
    if isinstance(tb, pb.output_pb2.TimeBreakdown):
        return tb
    msg = pb.output_pb2.TimeBreakdown(
        steps_offset=int(tb.get("steps_offset", 0)),
        has_more=bool(tb.get("has_more", False)),
    )
    if tb.get("ctx_gpu_forward_ms") is not None:
        msg.ctx_gpu_forward_ms = float(tb["ctx_gpu_forward_ms"])
    if tb.get("ctx_gpu_sample_ms") is not None:
        msg.ctx_gpu_sample_ms = float(tb["ctx_gpu_sample_ms"])
    for key, target in (("steps", msg.steps), ("ctx_chunks", msg.ctx_chunks)):
        for st in tb.get(key, ()):
            sm = pb.output_pb2.StepTiming(
                forward_start_us=int(st.get("forward_start_us", 0)),
                forward_end_us=int(st.get("forward_end_us", 0)),
                sample_start_us=int(st.get("sample_start_us", 0)),
                sample_end_us=int(st.get("sample_end_us", 0)),
                token_us=int(st.get("token_us", 0)),
            )
            if st.get("iter") is not None:
                sm.iter = int(st["iter"])
            if st.get("gpu_forward_ms") is not None:
                sm.gpu_forward_ms = float(st["gpu_forward_ms"])
            if st.get("gpu_sample_ms") is not None:
                sm.gpu_sample_ms = float(st["gpu_sample_ms"])
            target.append(sm)
    return msg


def _extract_row_logprobs(
    lp_seq: Any, tokens: Sequence[int]
) -> tuple[Optional[list[float]], Optional[list[int]], Optional[list[list[tuple[int, float]]]]]:
    """Convert per-token logprobs (list[float] or list[dict[int, Logprob]]) into columnar lists."""
    if lp_seq is None or len(tokens) == 0:
        return None, None, None
    if len(lp_seq) != len(tokens):
        raise ValueError(f"log_probs length {len(lp_seq)} != tokens length {len(tokens)}")
    sampled: list[float] = []
    ranks: list[int] = []
    topk: list[list[tuple[int, float]]] = []
    has_rank = False
    has_topk = False
    for tid, entry in zip(tokens, lp_seq):
        if isinstance(entry, (int, float)):
            sampled.append(float(entry))
            ranks.append(0)
            topk.append([])
        elif isinstance(entry, Mapping):
            chosen_lp = float("nan")
            chosen_rank = 0
            cands: list[tuple[int, float]] = []
            for cid, lp_obj in entry.items():
                cid_i = int(cid)
                lp_val = float(getattr(lp_obj, "logprob", lp_obj))
                rk_val = int(getattr(lp_obj, "rank", 0) or 0)
                if cid_i == int(tid):
                    chosen_lp = lp_val
                    chosen_rank = rk_val
                cands.append((cid_i, lp_val))
            if math.isnan(chosen_lp) and entry:
                first_k = next(iter(entry))
                lp_obj = entry[first_k]
                chosen_lp = float(getattr(lp_obj, "logprob", lp_obj))
                chosen_rank = int(getattr(lp_obj, "rank", 0) or 0)
            if chosen_rank != 0:
                has_rank = True
            if cands:
                has_topk = True
            sampled.append(chosen_lp)
            ranks.append(chosen_rank)
            topk.append(cands)
        else:
            raise TypeError(f"Unsupported log_probs entry: {type(entry).__name__}")
    return sampled, (ranks if has_rank else None), (topk if has_topk else None)


def _finish_reason_to_proto_int(fr: Any) -> int:
    if isinstance(fr, int):
        return int(fr)
    name = getattr(fr, "name", None)
    if name is not None:
        map_by_name = {
            "NOT_FINISHED": pb.common_pb2.FINISH_REASON_NOT_FINISHED,
            "END_ID": pb.common_pb2.FINISH_REASON_END_ID,
            "STOP_WORDS": pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
            "STOP_SEQUENCE": pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
            "LENGTH": pb.common_pb2.FINISH_REASON_LENGTH,
            "TIMED_OUT": pb.common_pb2.FINISH_REASON_TIMED_OUT,
            "CANCELLED": pb.common_pb2.FINISH_REASON_CANCELLED,
            "ERROR": pb.common_pb2.FINISH_REASON_ERROR,
            "CONTEXT_DONE": pb.common_pb2.FINISH_REASON_CONTEXT_DONE,
        }
        if name in map_by_name:
            return int(map_by_name[name])
    return int(fr)


def encode_step_responses(
    responses: Sequence[Any],
    *,
    frame_seq: int,
    iter_first: int = 0,
    iter_last: int = 0,
    emit_time_ns: int = 0,
    acks: Sequence[Any] = (),
    iteration_stats: Sequence[Any] = (),
    lora_set_changed: Sequence[Any] = (),
    tensor_delivery: Sequence[int] = (
        pb.common_pb2.TENSOR_DELIVERY_INLINE,
        pb.common_pb2.TENSOR_DELIVERY_SHM,
        pb.common_pb2.TENSOR_DELIVERY_BLOB_FETCH,
    ),
    max_inline_bytes: int = 256 * 1024,
    blob_store: Optional[LocalBlobStore] = None,
    session_id: int = 0,
    handoff_key: Optional[bytes] = None,
    handoff_key_id: str = "",
) -> Any:
    """Encode step responses (LlmResponse / ZmqStepResponse / dict) into ServerMessage(frame=...)."""
    frame_rows: list[wc.FrameRow] = []

    for rsp in responses:
        if isinstance(rsp, wc.FrameRow):
            frame_rows.append(rsp)
            continue

        # Unwrap ResponseWrapper (attaches prompt logprobs & request_perf_metrics dict)
        wrapper_lp = None
        wrapper_perf = None
        if hasattr(rsp, "_response") and not hasattr(rsp, "has_error"):
            wrapper_lp = getattr(rsp, "logprobs", None)
            wrapper_perf = getattr(rsp, "request_perf_metrics", None)
            rsp = rsp._response
        elif (
            hasattr(rsp, "_response")
            and hasattr(rsp, "logprobs")
            and hasattr(rsp, "request_perf_metrics")
        ):
            wrapper_lp = getattr(rsp, "logprobs", None)
            wrapper_perf = getattr(rsp, "request_perf_metrics", None)
            rsp = rsp._response

        # Error response path
        has_err = (
            rsp.has_error()
            if callable(getattr(rsp, "has_error", None))
            else bool(getattr(rsp, "error_msg", None))
        )
        handle = int(getattr(rsp, "client_id", getattr(rsp, "handle", 0)))
        if has_err:
            err_msg = str(getattr(rsp, "error_msg", "unknown error"))
            err_meta = getattr(rsp, "error_info", None) or {}
            extra = pb.output_pb2.RowExtra(
                error=pb.common_pb2.ErrorInfo(
                    code=int(err_meta.get("code", pb.common_pb2.ERROR_CODE_INTERNAL)),
                    retry_scope=int(err_meta.get("retry_scope", pb.common_pb2.RETRY_SCOPE_NONE)),
                    message=err_msg,
                    engine_fatal=bool(err_meta.get("engine_fatal", False)),
                ),
                final_info=pb.output_pb2.FinalInfo(
                    usage=pb.output_pb2.Usage(
                        prompt_tokens=int(err_meta.get("prompt_tokens", 0)),
                        completion_tokens=int(err_meta.get("completion_tokens", 0)),
                        cached_tokens=int(err_meta.get("cached_tokens", 0)),
                    ),
                    decoding=pb.output_pb2.DecodingStats(
                        decoding_iter=int(err_meta.get("decoding_iter", 0)),
                        avg_decoded_tokens_per_iter=float(
                            err_meta.get("avg_decoded_tokens_per_iter", 0.0)
                        ),
                    ),
                ),
            )
            if err_meta.get("field") is not None:
                extra.error.field = str(err_meta["field"])
            frame_rows.append(
                wc.FrameRow(
                    handle=handle,
                    tokens=[],
                    finish=pb.common_pb2.FINISH_REASON_ERROR,
                    row_flags=wc.ROW_FLAG_SEQ_FINAL
                    | wc.ROW_FLAG_REQUEST_DONE
                    | wc.ROW_FLAG_HAS_EXTRA,
                    extra=extra,
                )
            )
            continue

        res = rsp.result
        # Native PyExecutor produces LlmResult whose underlying C++ bindings.executor.Result
        # is still serialized bytes until deserialize() is called. Without deserializing first,
        # getattr(res, "finish_reasons", [0]) fails on bytes._result and falls back to [0]
        # (NOT_FINISHED), causing GenerationResult._handle_sequence to crash when is_final=True.
        if hasattr(res, "_result") and isinstance(getattr(res, "_result", None), bytes):
            res.deserialize()
        output_token_ids = getattr(res, "output_token_ids", [[]]) or [[]]
        finish_reasons = getattr(res, "finish_reasons", [0]) or [0]
        cum_lps = getattr(res, "cum_log_probs", None)
        log_probs = getattr(res, "log_probs", None)
        is_final = bool(getattr(res, "is_final", False))
        is_req_done = bool(getattr(res, "is_request_done", is_final))
        base_seq = int(getattr(res, "sequence_index", 0) or 0)
        stop_index = int(getattr(res, "stop_index", wc.NO_STOP_INDEX))
        replace_from = int(getattr(res, "replace_from", wc.NO_REPLACE_FROM))
        decoding_iter = int(getattr(res, "decoding_iter", 0) or 0)
        cached_tokens = int(getattr(res, "cached_tokens", 0) or 0)
        explicit_flags = int(getattr(res, "row_flags", 0) or 0)

        num_seqs = len(output_token_ids)
        for s_idx in range(num_seqs):
            seq_num = s_idx if num_seqs > 1 else base_seq
            toks = [int(t) for t in output_token_ids[s_idx]]
            fr_raw = finish_reasons[s_idx] if s_idx < len(finish_reasons) else finish_reasons[0]
            finish_code = _finish_reason_to_proto_int(fr_raw)

            # Determine context_done from context_phase_params when finish is NOT_FINISHED
            cpp = getattr(res, "context_phase_params", None)
            signed_ho = getattr(res, "signed_handoff", None)
            if (cpp is not None or signed_ho is not None) and finish_code == 0 and is_final:
                finish_code = pb.common_pb2.FINISH_REASON_CONTEXT_DONE

            flags = explicit_flags
            if is_final or finish_code != pb.common_pb2.FINISH_REASON_NOT_FINISHED:
                flags |= wc.ROW_FLAG_SEQ_FINAL
            if is_req_done and s_idx == num_seqs - 1:
                flags |= wc.ROW_FLAG_REQUEST_DONE

            clp = None
            if cum_lps is not None and s_idx < len(cum_lps) and cum_lps[s_idx] is not None:
                clp = float(cum_lps[s_idx])

            lp_s, lp_r, lp_tk = (None, None, None)
            if log_probs is not None and s_idx < len(log_probs) and log_probs[s_idx] is not None:
                lp_s, lp_r, lp_tk = _extract_row_logprobs(log_probs[s_idx], toks)

            # Build RowExtra on seq 0 (PromptInfo/Handoff) or final/streaming tensors
            extra = pb.output_pb2.RowExtra()
            has_extra = False

            # PromptInfo (first row / prompt_logprobs / prompt-aligned tensors)
            wrapper_prompt_lp = (
                getattr(wrapper_lp, "prompt", None) if wrapper_lp is not None else None
            )
            has_prompt_info = s_idx == 0 and (
                (flags & wc.ROW_FLAG_FIRST_ROW) != 0
                or wrapper_prompt_lp is not None
                or getattr(res, "prompt_logprobs", None) is not None
                or getattr(res, "context_logits", None) is not None
                or getattr(res, "encoder_output", None) is not None
                or getattr(res, "additional_context_outputs", None) is not None
                or getattr(res, "expanded_prompt_tokens", None) is not None
            )
            if has_prompt_info:
                pi = extra.prompt_info
                pi.engine_request_id = int(getattr(rsp, "request_id", handle) or handle)
                pi.prompt_len = int(getattr(res, "prompt_len", 0) or 0)
                exp_pt = getattr(res, "expanded_prompt_tokens", None)
                if exp_pt:
                    pi.expanded_prompt_tokens.extend(int(t) for t in exp_pt)
                pi.max_tokens = int(getattr(res, "effective_max_tokens", 0) or 0)
                pi.max_tokens_clamped = bool(getattr(res, "max_tokens_clamped", False))

                plp = getattr(res, "prompt_logprobs", None)
                if plp is None and wrapper_prompt_lp is not None:
                    # Extract token ids from each prompt_logprobs dict entry (or 0 for float entries)
                    inferred_ids = []
                    for entry in wrapper_prompt_lp:
                        if isinstance(entry, Mapping) and entry:
                            inferred_ids.append(int(next(iter(entry))))
                        else:
                            inferred_ids.append(0)
                    plp = {"entries": list(wrapper_prompt_lp), "ids": inferred_ids, "start": 0}
                if plp is not None:
                    if isinstance(plp, pb.output_pb2.PromptLogprobs):
                        pi.prompt_logprobs.CopyFrom(plp)
                    elif isinstance(plp, Mapping):
                        pi.prompt_logprobs.CopyFrom(
                            encode_prompt_logprobs(
                                plp["entries"],
                                plp["ids"],
                                start=int(plp.get("start", 0)),
                                has_more=bool(plp.get("has_more", False)),
                                max_inline_bytes=int(plp.get("max_inline_bytes", 0)),
                                delivery_pref=tensor_delivery,
                                blob_store=blob_store,
                                session_id=session_id,
                                handle=handle,
                            )
                        )
                ctx_usage_first = getattr(res, "ctx_usage", None)
                if ctx_usage_first is not None and not is_final:
                    pu = _encode_prefill_usage(ctx_usage_first)
                    if pu is not None:
                        pi.prefill_usage.CopyFrom(pu)

                # Prompt-aligned tensors
                ctx_logits = getattr(res, "context_logits", None)
                if ctx_logits is not None:
                    pi.tensors.append(
                        pb.output_pb2.OutputTensor(
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_CONTEXT_LOGITS,
                            token_range=pb.common_pb2.TokenRange(
                                begin=0, end=int(getattr(res, "prompt_len", 0) or 0)
                            ),
                            ref=encode_tensor_ref(
                                ctx_logits,
                                delivery_pref=tensor_delivery,
                                max_inline_bytes=max_inline_bytes,
                                blob_store=blob_store,
                                session_id=session_id,
                                handle=handle,
                            ),
                        )
                    )
                enc_out = getattr(res, "encoder_output", None)
                if enc_out is not None:
                    pi.tensors.append(
                        pb.output_pb2.OutputTensor(
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ENCODER_OUTPUT,
                            ref=encode_tensor_ref(
                                enc_out,
                                delivery_pref=tensor_delivery,
                                max_inline_bytes=max_inline_bytes,
                                blob_store=blob_store,
                                session_id=session_id,
                                handle=handle,
                            ),
                        )
                    )
                add_ctx = getattr(res, "additional_context_outputs", None)
                if add_ctx:
                    for name, t in add_ctx.items():
                        pi.tensors.append(
                            pb.output_pb2.OutputTensor(
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_CONTEXT,
                                name=str(name),
                                ref=encode_tensor_ref(
                                    t,
                                    delivery_pref=tensor_delivery,
                                    max_inline_bytes=max_inline_bytes,
                                    blob_store=blob_store,
                                    session_id=session_id,
                                    handle=handle,
                                ),
                            )
                        )
                has_extra = True

            # Streaming append-only OutputTensor segments (RowExtra.tensors[])
            stream_segs = getattr(res, "streaming_tensor_ranges", None) or ()
            for kind_val, name_val, trange, t_or_ref in stream_segs:
                out_tensor = pb.output_pb2.OutputTensor(
                    kind=int(kind_val),
                    token_range=pb.common_pb2.TokenRange(begin=int(trange[0]), end=int(trange[1])),
                )
                if name_val:
                    out_tensor.name = str(name_val)
                if t_or_ref is not None:
                    out_tensor.ref.CopyFrom(
                        encode_tensor_ref(
                            t_or_ref,
                            delivery_pref=tensor_delivery,
                            max_inline_bytes=max_inline_bytes,
                            blob_store=blob_store,
                            session_id=session_id,
                            handle=handle,
                        )
                    )
                extra.tensors.append(out_tensor)
                has_extra = True

            # SignedHandoff for CONTEXT_DONE
            if s_idx == 0 and (signed_ho is not None or cpp is not None):
                if isinstance(signed_ho, pb.disagg_pb2.SignedHandoff):
                    extra.handoff.CopyFrom(signed_ho)
                else:
                    ho = pb.disagg_pb2.KvHandoff(
                        disagg_request_id=int(getattr(cpp, "req_id", handle)),
                        ctx_instance_id="local-ctx",
                        ctx_engine_request_id=int(getattr(cpp, "req_id", handle)),
                        ctx_endpoint=str(getattr(cpp, "disagg_info_endpoint", None) or ""),
                        transfer_backend="nixl",
                        schedule_style=pb.common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
                    )
                    if getattr(cpp, "ctx_dp_rank", None) is not None:
                        ho.ctx_dp_rank = int(cpp.ctx_dp_rank)
                    if getattr(cpp, "opaque_state", None):
                        ho.opaque_state = bytes(cpp.opaque_state)
                    fgt = getattr(cpp, "first_gen_tokens", None) or ()
                    if fgt:
                        ho.first_gen_tokens.extend(int(t) for t in fgt)
                    fglp = getattr(res, "first_gen_log_probs", None)
                    if fglp:
                        ho.first_gen_logprobs.extend(_encode_first_token_logprob_list(fglp, fgt))
                    fglogits = getattr(res, "first_gen_logits", None)
                    if fglogits:
                        for t in fglogits:
                            ho.first_gen_logits.append(encode_inline_tensor(t))
                    drafts = getattr(cpp, "draft_tokens", None) or ()
                    if drafts:
                        ho.draft_tokens.extend(int(t) for t in drafts)
                    rts = getattr(res, "remote_tail_start", None)
                    if rts is not None:
                        ho.remote_tail_start = int(rts)
                    mrope_ids = getattr(res, "mrope_position_ids", None)
                    mrope_deltas = getattr(res, "mrope_position_deltas", None)
                    if mrope_ids is not None or mrope_deltas is not None:
                        if mrope_ids is not None:
                            ho.multimodal.mrope_position_ids.CopyFrom(
                                encode_inline_tensor(mrope_ids)
                            )
                        if mrope_deltas is not None:
                            ho.multimodal.mrope_position_deltas.CopyFrom(
                                encode_inline_tensor(mrope_deltas)
                            )
                    extra.handoff.CopyFrom(
                        wc.sign_handoff(ho, key=handoff_key, key_id=handoff_key_id)
                    )
                has_extra = True

            # FinalInfo on SEQ_FINAL
            if (flags & wc.ROW_FLAG_SEQ_FINAL) != 0:
                fi = extra.final_info
                usage_d = getattr(res, "usage", None) or {}
                fi.usage.prompt_tokens = int(
                    usage_d.get("prompt_tokens", getattr(res, "prompt_len", 0) or 0)
                )
                fi.usage.completion_tokens = int(
                    usage_d.get(
                        "completion_tokens",
                        0 if finish_code == pb.common_pb2.FINISH_REASON_CONTEXT_DONE else len(toks),
                    )
                )
                fi.usage.cached_tokens = int(usage_d.get("cached_tokens", cached_tokens))

                ctx_usage = getattr(res, "ctx_usage", None)
                if ctx_usage is not None:
                    pu = _encode_prefill_usage(ctx_usage)
                    if pu is not None:
                        fi.prefill_usage.CopyFrom(pu)

                fi.decoding.decoding_iter = decoding_iter
                avg_d = getattr(res, "avg_decoded_tokens_per_iter", None)
                fi.decoding.avg_decoded_tokens_per_iter = float(avg_d if avg_d is not None else 0.0)

                drafted = getattr(res, "per_pos_drafted", None)
                accepted = getattr(res, "per_pos_accepted", None)
                totals = getattr(res, "spec_dec_totals", None)
                if drafted is not None or accepted is not None or totals is not None:
                    if drafted:
                        fi.spec.drafted_per_pos.extend(int(x) for x in drafted)
                    if accepted:
                        fi.spec.accepted_per_pos.extend(int(x) for x in accepted)
                    if totals is not None:
                        # Native LlmResult.spec_dec_totals is (accepted, drafted)
                        fi.spec.total_accepted = int(totals[0])
                        fi.spec.total_drafted = int(totals[1])

                perf = getattr(res, "request_perf_metrics", None)
                if perf is None and wrapper_perf:
                    perf = wrapper_perf
                if perf is not None:
                    fi.timing.CopyFrom(_encode_timing(perf))

                tb = getattr(res, "time_breakdown_metrics", None)
                if tb is not None:
                    fi.time_breakdown.CopyFrom(_encode_time_breakdown(tb))

                # Non-streaming final tensors (or routed_experts once on final)
                gen_logits = getattr(res, "generation_logits", None)
                if gen_logits is not None and not stream_segs:
                    fi.tensors.append(
                        pb.output_pb2.OutputTensor(
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS,
                            token_range=pb.common_pb2.TokenRange(begin=0, end=len(toks)),
                            ref=encode_tensor_ref(
                                gen_logits,
                                delivery_pref=tensor_delivery,
                                max_inline_bytes=max_inline_bytes,
                                blob_store=blob_store,
                                session_id=session_id,
                                handle=handle,
                            ),
                        )
                    )
                rexp = getattr(res, "routed_experts", None)
                if rexp is not None:
                    fi.tensors.append(
                        pb.output_pb2.OutputTensor(
                            kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS,
                            ref=encode_tensor_ref(
                                rexp,
                                delivery_pref=tensor_delivery,
                                max_inline_bytes=max_inline_bytes,
                                blob_store=blob_store,
                                session_id=session_id,
                                handle=handle,
                            ),
                        )
                    )
                add_gen = getattr(res, "additional_generation_outputs", None)
                if add_gen and not stream_segs:
                    for name, t in add_gen.items():
                        fi.tensors.append(
                            pb.output_pb2.OutputTensor(
                                kind=pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION,
                                name=str(name),
                                ref=encode_tensor_ref(
                                    t,
                                    delivery_pref=tensor_delivery,
                                    max_inline_bytes=max_inline_bytes,
                                    blob_store=blob_store,
                                    session_id=session_id,
                                    handle=handle,
                                ),
                            )
                        )
                cancel_r = int(getattr(res, "cancel_reason", 0) or 0)
                if cancel_r:
                    fi.cancel_reason = cancel_r
                has_extra = True

            frame_rows.append(
                wc.FrameRow(
                    handle=handle,
                    seq=seq_num,
                    tokens=[] if finish_code == pb.common_pb2.FINISH_REASON_CONTEXT_DONE else toks,
                    finish=finish_code,
                    row_flags=flags,
                    stop_index=stop_index,
                    replace_from=replace_from,
                    cum_logprob=clp,
                    decoding_iter=decoding_iter,
                    cached_tokens=cached_tokens,
                    lp_sampled=lp_s,
                    lp_rank=lp_r,
                    lp_topk=lp_tk,
                    extra=extra if has_extra else None,
                )
            )

    frame = wc.encode_frame(
        frame_rows,
        frame_seq=frame_seq,
        iter_first=iter_first,
        iter_last=iter_last,
        emit_time_ns=emit_time_ns or time.monotonic_ns(),
        acks=acks,
        iteration_stats=iteration_stats,
        lora_set_changed=lora_set_changed,
    )
    return pb.session_pb2.ServerMessage(frame=frame)


# ============================================================================
# Response Decoding (Frame / ServerMessage -> list[ZmqStepResponse])
# ============================================================================


def _decode_timing(msg: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "host_accept_ns": int(msg.host_accept_ns),
        "queue_us": int(msg.queue_us),
        "first_scheduled_us": int(msg.first_scheduled_us),
        "first_token_us": int(msg.first_token_us),
        "last_token_us": int(msg.last_token_us),
        "kv_cache_hit_rate": float(msg.kv_cache_hit_rate),
        "first_iter": int(msg.first_iter),
        "last_iter": int(msg.last_iter),
    }
    for opt_k in ("kv_transfer_start_us", "kv_transfer_end_us", "kv_transfer_bytes"):
        if msg.HasField(opt_k):
            out[opt_k] = int(getattr(msg, opt_k))
    if msg.HasField("kv_blocks"):
        out["kv_blocks"] = {
            "allocated": int(msg.kv_blocks.allocated),
            "new_blocks": int(msg.kv_blocks.new_blocks),
            "reused": int(msg.kv_blocks.reused),
            "missed": int(msg.kv_blocks.missed),
        }
    return out


def _decode_time_breakdown(msg: Any) -> dict[str, Any]:
    def _dec_step(st: Any) -> dict[str, Any]:
        d: dict[str, Any] = {
            "forward_start_us": int(st.forward_start_us),
            "forward_end_us": int(st.forward_end_us),
            "sample_start_us": int(st.sample_start_us),
            "sample_end_us": int(st.sample_end_us),
            "token_us": int(st.token_us),
        }
        if st.HasField("iter"):
            d["iter"] = int(st.iter)
        if st.HasField("gpu_forward_ms"):
            d["gpu_forward_ms"] = float(st.gpu_forward_ms)
        if st.HasField("gpu_sample_ms"):
            d["gpu_sample_ms"] = float(st.gpu_sample_ms)
        return d

    out: dict[str, Any] = {
        "steps": [_dec_step(s) for s in msg.steps],
        "ctx_chunks": [_dec_step(s) for s in msg.ctx_chunks],
        "steps_offset": int(msg.steps_offset),
        "has_more": bool(msg.has_more),
    }
    if msg.HasField("ctx_gpu_forward_ms"):
        out["ctx_gpu_forward_ms"] = float(msg.ctx_gpu_forward_ms)
    if msg.HasField("ctx_gpu_sample_ms"):
        out["ctx_gpu_sample_ms"] = float(msg.ctx_gpu_sample_ms)
    return out


def decode_step_frame(
    frame: Any,
    *,
    blob_store: Optional[LocalBlobStore] = None,
    session_id: int = 0,
    unlink_shm: bool = False,
    prefer_torch: bool = True,
    handoff_keys: Optional[dict[str, bytes]] = None,
    require_handoff_signature: bool = False,
) -> list[ZmqStepResponse]:
    """Decode output_pb2.Frame (or ServerMessage) into GenerationResult-compatible ZmqStepResponse objects."""
    if isinstance(frame, pb.session_pb2.ServerMessage):
        if frame.WhichOneof("payload") != "frame":
            raise ValueError(f"Expected frame ServerMessage, got {frame.WhichOneof('payload')!r}")
        frame = frame.frame

    rows = wc.decode_frame(frame)
    responses: list[ZmqStepResponse] = []
    fseq = int(frame.frame_seq)

    for row in rows:
        extra = row.extra
        # Error termination row
        if row.finish == pb.common_pb2.FINISH_REASON_ERROR:
            err_msg = "Engine error"
            err_info: dict[str, Any] = {
                "code": int(pb.common_pb2.ERROR_CODE_INTERNAL),
                "retry_scope": int(pb.common_pb2.RETRY_SCOPE_NONE),
                "engine_fatal": False,
            }
            if extra is not None and extra.HasField("error"):
                e = extra.error
                err_msg = e.message or err_msg
                err_info = {
                    "code": int(e.code),
                    "retry_scope": int(e.retry_scope),
                    "field": e.field if e.HasField("field") else None,
                    "message": e.message,
                    "engine_fatal": bool(e.engine_fatal),
                }
            responses.append(
                ZmqStepResponse(
                    client_id=row.handle,
                    request_id=row.handle,
                    result=None,
                    error_msg=err_msg,
                    error_info=err_info,
                    frame_seq=fseq,
                )
            )
            continue

        # Reconstruct per-token logprobs
        log_probs_out = None
        if row.lp_sampled is not None:
            per_tok: list[Any] = []
            for ti, tok_id in enumerate(row.tokens):
                sampled_lp = row.lp_sampled[ti]
                rk = row.lp_rank[ti] if row.lp_rank is not None else 0
                cands = row.lp_topk[ti] if row.lp_topk is not None else []
                if cands or rk != 0:
                    d: dict[int, ZmqLogprob] = {}
                    for r_idx, (cid, clp) in enumerate(cands, 1):
                        d[cid] = ZmqLogprob(
                            logprob=clp, rank=rk if (cid == tok_id and rk != 0) else r_idx
                        )
                    if tok_id not in d:
                        d[tok_id] = ZmqLogprob(logprob=sampled_lp, rank=rk or None)
                    per_tok.append(d)
                else:
                    per_tok.append(sampled_lp)
            log_probs_out = [per_tok]

        res = ZmqStepResult(
            is_final=bool(row.row_flags & wc.ROW_FLAG_SEQ_FINAL),
            is_request_done=bool(row.row_flags & wc.ROW_FLAG_REQUEST_DONE),
            sequence_index=row.seq,
            output_token_ids=[list(row.tokens)],
            cum_log_probs=[row.cum_logprob] if row.cum_logprob is not None else None,
            log_probs=log_probs_out,
            finish_reasons=[_resolve_finish_reason_enum(row.finish)],
            stop_index=row.stop_index,
            replace_from=row.replace_from,
            row_flags=row.row_flags,
            cached_tokens=row.cached_tokens,
            decoding_iter=row.decoding_iter,
        )

        req_id = row.handle
        if extra is not None:
            if extra.HasField("prompt_info"):
                pi = extra.prompt_info
                req_id = int(pi.engine_request_id) or row.handle
                res.prompt_len = int(pi.prompt_len)
                res.effective_max_tokens = int(pi.max_tokens)
                res.max_tokens_clamped = bool(pi.max_tokens_clamped)
                if pi.expanded_prompt_tokens:
                    res.expanded_prompt_tokens = list(pi.expanded_prompt_tokens)
                if pi.HasField("prompt_logprobs"):
                    res.prompt_logprobs = decode_prompt_logprobs(
                        pi.prompt_logprobs,
                        blob_store=blob_store,
                        session_id=session_id,
                        unlink_shm=unlink_shm,
                    )
                if pi.HasField("prefill_usage"):
                    res.ctx_usage = _decode_prefill_usage(pi.prefill_usage)
                for out_tensor in pi.tensors:
                    t = decode_tensor_ref(
                        out_tensor.ref,
                        blob_store=blob_store,
                        session_id=session_id,
                        unlink_shm=unlink_shm,
                        prefer_torch=prefer_torch,
                    )
                    if out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_CONTEXT_LOGITS:
                        res.context_logits = t
                    elif out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ENCODER_OUTPUT:
                        res.encoder_output = t
                    elif out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_CONTEXT:
                        if res.additional_context_outputs is None:
                            res.additional_context_outputs = {}
                        res.additional_context_outputs[out_tensor.name] = t

            if extra.HasField("handoff"):
                ho_dict = _decode_handoff_dict(
                    extra.handoff,
                    handoff_keys=handoff_keys,
                    require_signature=require_handoff_signature,
                    prefer_torch=prefer_torch,
                )
                res.signed_handoff = extra.handoff
                res.handoff = ho_dict
                res.context_phase_params = ZmqContextPhaseParams(
                    first_gen_tokens=list(ho_dict["first_gen_tokens"]),
                    req_id=int(ho_dict["disagg_request_id"]),
                    opaque_state=ho_dict["opaque_state"],
                    draft_tokens=list(ho_dict["draft_tokens"]) if ho_dict["draft_tokens"] else None,
                    ctx_dp_rank=ho_dict["ctx_dp_rank"],
                    disagg_info_endpoint=ho_dict["ctx_endpoint"] or None,
                )
                res.remote_tail_start = ho_dict["remote_tail_start"]
                if ho_dict["first_gen_logprobs"]:
                    res.first_gen_log_probs = ho_dict["first_gen_logprobs"]
                if ho_dict["first_gen_logits"]:
                    res.first_gen_logits = ho_dict["first_gen_logits"]
                if ho_dict["multimodal"] is not None:
                    res.mrope_position_ids = ho_dict["multimodal"]["mrope_position_ids"]
                    res.mrope_position_deltas = ho_dict["multimodal"]["mrope_position_deltas"]

            # Streaming append-only OutputTensor segments
            for out_tensor in extra.tensors:
                decoded_t = (
                    decode_tensor_ref(
                        out_tensor.ref,
                        blob_store=blob_store,
                        session_id=session_id,
                        unlink_shm=unlink_shm,
                        prefer_torch=prefer_torch,
                    )
                    if out_tensor.HasField("ref")
                    else None
                )
                trange = (int(out_tensor.token_range.begin), int(out_tensor.token_range.end))
                name = out_tensor.name if out_tensor.HasField("name") else ""
                res.streaming_tensor_ranges.append((int(out_tensor.kind), name, trange, decoded_t))
                if decoded_t is not None:
                    if out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS:
                        res.generation_logits = decoded_t
                    elif out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION:
                        if res.additional_generation_outputs is None:
                            res.additional_generation_outputs = {}
                        res.additional_generation_outputs[name] = decoded_t

            if extra.HasField("final_info"):
                fi = extra.final_info
                if fi.HasField("usage"):
                    res.usage = {
                        "prompt_tokens": int(fi.usage.prompt_tokens),
                        "completion_tokens": int(fi.usage.completion_tokens),
                        "cached_tokens": int(fi.usage.cached_tokens),
                    }
                    if res.cached_tokens == 0:
                        res.cached_tokens = int(fi.usage.cached_tokens)
                if fi.HasField("prefill_usage"):
                    res.ctx_usage = _decode_prefill_usage(fi.prefill_usage)
                if fi.HasField("decoding"):
                    if fi.decoding.decoding_iter:
                        res.decoding_iter = int(fi.decoding.decoding_iter)
                    res.avg_decoded_tokens_per_iter = float(fi.decoding.avg_decoded_tokens_per_iter)
                if fi.HasField("spec"):
                    res.per_pos_drafted = list(fi.spec.drafted_per_pos)
                    res.per_pos_accepted = list(fi.spec.accepted_per_pos)
                    res.spec_dec_totals = (
                        int(fi.spec.total_accepted),
                        int(fi.spec.total_drafted),
                    )
                if fi.HasField("timing"):
                    res.request_perf_metrics = _decode_timing(fi.timing)
                if fi.HasField("time_breakdown"):
                    res.time_breakdown_metrics = _decode_time_breakdown(fi.time_breakdown)
                if fi.cancel_reason:
                    res.cancel_reason = int(fi.cancel_reason)
                for out_tensor in fi.tensors:
                    t = decode_tensor_ref(
                        out_tensor.ref,
                        blob_store=blob_store,
                        session_id=session_id,
                        unlink_shm=unlink_shm,
                        prefer_torch=prefer_torch,
                    )
                    if out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS:
                        res.generation_logits = t
                    elif out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS:
                        res.routed_experts = t
                        if res.additional_generation_outputs is None:
                            res.additional_generation_outputs = {}
                        res.additional_generation_outputs["routed_experts"] = t
                    elif out_tensor.kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION:
                        if res.additional_generation_outputs is None:
                            res.additional_generation_outputs = {}
                        res.additional_generation_outputs[out_tensor.name] = t

        responses.append(
            ZmqStepResponse(
                client_id=row.handle,
                request_id=req_id,
                result=res,
                frame_seq=fseq,
            )
        )
    return responses


__all__ = [
    "BlobRecord",
    "DecodedCancelBatch",
    "DecodedRequest",
    "LocalBlobStore",
    "RawTensor",
    "ZmqContextPhaseParams",
    "ZmqFinishReason",
    "ZmqLogprob",
    "ZmqStepResponse",
    "ZmqStepResult",
    "decode_cancel_batch",
    "decode_inline_tensor",
    "decode_prompt_logprobs",
    "decode_step_frame",
    "decode_submit_batch",
    "decode_tensor_ref",
    "encode_cancel_batch",
    "encode_generation_requests",
    "encode_inline_tensor",
    "encode_prompt_logprobs",
    "encode_step_responses",
    "encode_tensor_ref",
    "materialize_embedding_bias",
]
