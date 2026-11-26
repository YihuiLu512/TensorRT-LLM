# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from . import capabilities_pb2 as _capabilities_pb2
from . import common_pb2 as _common_pb2
from . import output_pb2 as _output_pb2
from . import request_pb2 as _request_pb2
from . import stats_pb2 as _stats_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class SessionNoticeKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    SESSION_NOTICE_KIND_UNSPECIFIED: _ClassVar[SessionNoticeKind]
    SESSION_NOTICE_KIND_DRAINING: _ClassVar[SessionNoticeKind]
    SESSION_NOTICE_KIND_ENGINE_DEAD: _ClassVar[SessionNoticeKind]
    SESSION_NOTICE_KIND_CAPABILITIES_CHANGED: _ClassVar[SessionNoticeKind]
SESSION_NOTICE_KIND_UNSPECIFIED: SessionNoticeKind
SESSION_NOTICE_KIND_DRAINING: SessionNoticeKind
SESSION_NOTICE_KIND_ENGINE_DEAD: SessionNoticeKind
SESSION_NOTICE_KIND_CAPABILITIES_CHANGED: SessionNoticeKind

class SessionPreferences(_message.Message):
    __slots__ = ("tensor_delivery", "max_inline_tensor_bytes", "want_iteration_stats")
    TENSOR_DELIVERY_FIELD_NUMBER: _ClassVar[int]
    MAX_INLINE_TENSOR_BYTES_FIELD_NUMBER: _ClassVar[int]
    WANT_ITERATION_STATS_FIELD_NUMBER: _ClassVar[int]
    tensor_delivery: _containers.RepeatedScalarFieldContainer[_common_pb2.TensorDelivery]
    max_inline_tensor_bytes: int
    want_iteration_stats: bool
    def __init__(self, tensor_delivery: _Optional[_Iterable[_Union[_common_pb2.TensorDelivery, str]]] = ..., max_inline_tensor_bytes: _Optional[int] = ..., want_iteration_stats: bool = ...) -> None: ...

class SessionOpen(_message.Message):
    __slots__ = ("version", "frontend_label", "want")
    VERSION_FIELD_NUMBER: _ClassVar[int]
    FRONTEND_LABEL_FIELD_NUMBER: _ClassVar[int]
    WANT_FIELD_NUMBER: _ClassVar[int]
    version: _common_pb2.ProtocolVersion
    frontend_label: str
    want: SessionPreferences
    def __init__(self, version: _Optional[_Union[_common_pb2.ProtocolVersion, _Mapping]] = ..., frontend_label: _Optional[str] = ..., want: _Optional[_Union[SessionPreferences, _Mapping]] = ...) -> None: ...

class SessionLimits(_message.Message):
    __slots__ = ("max_rows_per_frame", "max_frame_bytes", "max_inflight_requests", "max_submit_batch", "max_submit_bytes", "max_request_bytes", "max_inline_tensor_bytes", "progress_interval_frames", "merge_unconsumed_frames", "merge_unconsumed_bytes", "session_soft_unconsumed_bytes", "session_hard_unconsumed_bytes", "session_stall_timeout_ms", "session_blob_quota_bytes", "progress_interval_ms")
    MAX_ROWS_PER_FRAME_FIELD_NUMBER: _ClassVar[int]
    MAX_FRAME_BYTES_FIELD_NUMBER: _ClassVar[int]
    MAX_INFLIGHT_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    MAX_SUBMIT_BATCH_FIELD_NUMBER: _ClassVar[int]
    MAX_SUBMIT_BYTES_FIELD_NUMBER: _ClassVar[int]
    MAX_REQUEST_BYTES_FIELD_NUMBER: _ClassVar[int]
    MAX_INLINE_TENSOR_BYTES_FIELD_NUMBER: _ClassVar[int]
    PROGRESS_INTERVAL_FRAMES_FIELD_NUMBER: _ClassVar[int]
    MERGE_UNCONSUMED_FRAMES_FIELD_NUMBER: _ClassVar[int]
    MERGE_UNCONSUMED_BYTES_FIELD_NUMBER: _ClassVar[int]
    SESSION_SOFT_UNCONSUMED_BYTES_FIELD_NUMBER: _ClassVar[int]
    SESSION_HARD_UNCONSUMED_BYTES_FIELD_NUMBER: _ClassVar[int]
    SESSION_STALL_TIMEOUT_MS_FIELD_NUMBER: _ClassVar[int]
    SESSION_BLOB_QUOTA_BYTES_FIELD_NUMBER: _ClassVar[int]
    PROGRESS_INTERVAL_MS_FIELD_NUMBER: _ClassVar[int]
    max_rows_per_frame: int
    max_frame_bytes: int
    max_inflight_requests: int
    max_submit_batch: int
    max_submit_bytes: int
    max_request_bytes: int
    max_inline_tensor_bytes: int
    progress_interval_frames: int
    merge_unconsumed_frames: int
    merge_unconsumed_bytes: int
    session_soft_unconsumed_bytes: int
    session_hard_unconsumed_bytes: int
    session_stall_timeout_ms: int
    session_blob_quota_bytes: int
    progress_interval_ms: int
    def __init__(self, max_rows_per_frame: _Optional[int] = ..., max_frame_bytes: _Optional[int] = ..., max_inflight_requests: _Optional[int] = ..., max_submit_batch: _Optional[int] = ..., max_submit_bytes: _Optional[int] = ..., max_request_bytes: _Optional[int] = ..., max_inline_tensor_bytes: _Optional[int] = ..., progress_interval_frames: _Optional[int] = ..., merge_unconsumed_frames: _Optional[int] = ..., merge_unconsumed_bytes: _Optional[int] = ..., session_soft_unconsumed_bytes: _Optional[int] = ..., session_hard_unconsumed_bytes: _Optional[int] = ..., session_stall_timeout_ms: _Optional[int] = ..., session_blob_quota_bytes: _Optional[int] = ..., progress_interval_ms: _Optional[int] = ...) -> None: ...

class SessionAccepted(_message.Message):
    __slots__ = ("version", "session_id", "capabilities", "limits", "host_clock_ns")
    VERSION_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    CAPABILITIES_FIELD_NUMBER: _ClassVar[int]
    LIMITS_FIELD_NUMBER: _ClassVar[int]
    HOST_CLOCK_NS_FIELD_NUMBER: _ClassVar[int]
    version: _common_pb2.ProtocolVersion
    session_id: int
    capabilities: _capabilities_pb2.Capabilities
    limits: SessionLimits
    host_clock_ns: int
    def __init__(self, version: _Optional[_Union[_common_pb2.ProtocolVersion, _Mapping]] = ..., session_id: _Optional[int] = ..., capabilities: _Optional[_Union[_capabilities_pb2.Capabilities, _Mapping]] = ..., limits: _Optional[_Union[SessionLimits, _Mapping]] = ..., host_clock_ns: _Optional[int] = ...) -> None: ...

class SubmitBatch(_message.Message):
    __slots__ = ("requests", "consumed_frame_seq")
    REQUESTS_FIELD_NUMBER: _ClassVar[int]
    CONSUMED_FRAME_SEQ_FIELD_NUMBER: _ClassVar[int]
    requests: _containers.RepeatedCompositeFieldContainer[_request_pb2.Request]
    consumed_frame_seq: int
    def __init__(self, requests: _Optional[_Iterable[_Union[_request_pb2.Request, _Mapping]]] = ..., consumed_frame_seq: _Optional[int] = ...) -> None: ...

class CancelItem(_message.Message):
    __slots__ = ("handle", "reason")
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    handle: int
    reason: _common_pb2.CancelReason
    def __init__(self, handle: _Optional[int] = ..., reason: _Optional[_Union[_common_pb2.CancelReason, str]] = ...) -> None: ...

class CancelBatch(_message.Message):
    __slots__ = ("cancels", "all", "all_reason", "consumed_frame_seq")
    CANCELS_FIELD_NUMBER: _ClassVar[int]
    ALL_FIELD_NUMBER: _ClassVar[int]
    ALL_REASON_FIELD_NUMBER: _ClassVar[int]
    CONSUMED_FRAME_SEQ_FIELD_NUMBER: _ClassVar[int]
    cancels: _containers.RepeatedCompositeFieldContainer[CancelItem]
    all: bool
    all_reason: _common_pb2.CancelReason
    consumed_frame_seq: int
    def __init__(self, cancels: _Optional[_Iterable[_Union[CancelItem, _Mapping]]] = ..., all: bool = ..., all_reason: _Optional[_Union[_common_pb2.CancelReason, str]] = ..., consumed_frame_seq: _Optional[int] = ...) -> None: ...

class Progress(_message.Message):
    __slots__ = ("consumed_frame_seq",)
    CONSUMED_FRAME_SEQ_FIELD_NUMBER: _ClassVar[int]
    consumed_frame_seq: int
    def __init__(self, consumed_frame_seq: _Optional[int] = ...) -> None: ...

class SessionNotice(_message.Message):
    __slots__ = ("kind", "capabilities", "message")
    KIND_FIELD_NUMBER: _ClassVar[int]
    CAPABILITIES_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    kind: SessionNoticeKind
    capabilities: _capabilities_pb2.Capabilities
    message: str
    def __init__(self, kind: _Optional[_Union[SessionNoticeKind, str]] = ..., capabilities: _Optional[_Union[_capabilities_pb2.Capabilities, _Mapping]] = ..., message: _Optional[str] = ...) -> None: ...

class ClientMessage(_message.Message):
    __slots__ = ("open", "submit_batch", "cancel_batch", "progress")
    OPEN_FIELD_NUMBER: _ClassVar[int]
    SUBMIT_BATCH_FIELD_NUMBER: _ClassVar[int]
    CANCEL_BATCH_FIELD_NUMBER: _ClassVar[int]
    PROGRESS_FIELD_NUMBER: _ClassVar[int]
    open: SessionOpen
    submit_batch: SubmitBatch
    cancel_batch: CancelBatch
    progress: Progress
    def __init__(self, open: _Optional[_Union[SessionOpen, _Mapping]] = ..., submit_batch: _Optional[_Union[SubmitBatch, _Mapping]] = ..., cancel_batch: _Optional[_Union[CancelBatch, _Mapping]] = ..., progress: _Optional[_Union[Progress, _Mapping]] = ...) -> None: ...

class ServerMessage(_message.Message):
    __slots__ = ("accepted", "frame", "submit_ack", "notice", "iteration_stats", "lora_set_changed")
    ACCEPTED_FIELD_NUMBER: _ClassVar[int]
    FRAME_FIELD_NUMBER: _ClassVar[int]
    SUBMIT_ACK_FIELD_NUMBER: _ClassVar[int]
    NOTICE_FIELD_NUMBER: _ClassVar[int]
    ITERATION_STATS_FIELD_NUMBER: _ClassVar[int]
    LORA_SET_CHANGED_FIELD_NUMBER: _ClassVar[int]
    accepted: SessionAccepted
    frame: _output_pb2.Frame
    submit_ack: _common_pb2.SubmitAck
    notice: SessionNotice
    iteration_stats: _stats_pb2.IterationStats
    lora_set_changed: _common_pb2.LoraSetChanged
    def __init__(self, accepted: _Optional[_Union[SessionAccepted, _Mapping]] = ..., frame: _Optional[_Union[_output_pb2.Frame, _Mapping]] = ..., submit_ack: _Optional[_Union[_common_pb2.SubmitAck, _Mapping]] = ..., notice: _Optional[_Union[SessionNotice, _Mapping]] = ..., iteration_stats: _Optional[_Union[_stats_pb2.IterationStats, _Mapping]] = ..., lora_set_changed: _Optional[_Union[_common_pb2.LoraSetChanged, _Mapping]] = ...) -> None: ...
