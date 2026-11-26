# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class FinishReason(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    FINISH_REASON_NOT_FINISHED: _ClassVar[FinishReason]
    FINISH_REASON_END_ID: _ClassVar[FinishReason]
    FINISH_REASON_STOP_SEQUENCE: _ClassVar[FinishReason]
    FINISH_REASON_LENGTH: _ClassVar[FinishReason]
    FINISH_REASON_TIMED_OUT: _ClassVar[FinishReason]
    FINISH_REASON_CANCELLED: _ClassVar[FinishReason]
    FINISH_REASON_ERROR: _ClassVar[FinishReason]
    FINISH_REASON_CONTEXT_DONE: _ClassVar[FinishReason]

class RowFlag(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ROW_FLAG_NONE: _ClassVar[RowFlag]
    ROW_FLAG_FIRST_ROW: _ClassVar[RowFlag]
    ROW_FLAG_SEQ_FINAL: _ClassVar[RowFlag]
    ROW_FLAG_REQUEST_DONE: _ClassVar[RowFlag]
    ROW_FLAG_HAS_EXTRA: _ClassVar[RowFlag]

class Phase(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    PHASE_AGGREGATED: _ClassVar[Phase]
    PHASE_CONTEXT_ONLY: _ClassVar[Phase]
    PHASE_GENERATION_ONLY: _ClassVar[Phase]

class ScheduleStyle(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    SCHEDULE_STYLE_UNSPECIFIED: _ClassVar[ScheduleStyle]
    SCHEDULE_STYLE_CONTEXT_FIRST: _ClassVar[ScheduleStyle]
    SCHEDULE_STYLE_GENERATION_FIRST: _ClassVar[ScheduleStyle]

class CancelReason(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    CANCEL_REASON_UNSPECIFIED: _ClassVar[CancelReason]
    CANCEL_REASON_CLIENT_DISCONNECTED: _ClassVar[CancelReason]
    CANCEL_REASON_STOP_STRING: _ClassVar[CancelReason]
    CANCEL_REASON_POSTPROC_TERMINATE: _ClassVar[CancelReason]
    CANCEL_REASON_DEADLINE: _ClassVar[CancelReason]
    CANCEL_REASON_SHUTDOWN: _ClassVar[CancelReason]
    CANCEL_REASON_HANDOFF_RELEASED: _ClassVar[CancelReason]

class Modality(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    MODALITY_UNSPECIFIED: _ClassVar[Modality]
    MODALITY_IMAGE: _ClassVar[Modality]
    MODALITY_VIDEO: _ClassVar[Modality]
    MODALITY_AUDIO: _ClassVar[Modality]

class LoraFormat(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    LORA_FORMAT_UNSPECIFIED: _ClassVar[LoraFormat]
    LORA_FORMAT_HF: _ClassVar[LoraFormat]
    LORA_FORMAT_NEMO: _ClassVar[LoraFormat]

class ErrorCode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ERROR_CODE_UNSPECIFIED: _ClassVar[ErrorCode]
    ERROR_CODE_INVALID_ARGUMENT: _ClassVar[ErrorCode]
    ERROR_CODE_UNSUPPORTED: _ClassVar[ErrorCode]
    ERROR_CODE_CONTEXT_TOO_LONG: _ClassVar[ErrorCode]
    ERROR_CODE_DUPLICATE_HANDLE: _ClassVar[ErrorCode]
    ERROR_CODE_OVERLOADED: _ClassVar[ErrorCode]
    ERROR_CODE_DRAINING: _ClassVar[ErrorCode]
    ERROR_CODE_LORA_NOT_LOADED: _ClassVar[ErrorCode]
    ERROR_CODE_LORA_CONFLICT: _ClassVar[ErrorCode]
    ERROR_CODE_LORA_LOAD_FAILED: _ClassVar[ErrorCode]
    ERROR_CODE_ENGINE_DEAD: _ClassVar[ErrorCode]
    ERROR_CODE_SLOW_CONSUMER: _ClassVar[ErrorCode]
    ERROR_CODE_BLOB_UNAVAILABLE: _ClassVar[ErrorCode]
    ERROR_CODE_INTERNAL: _ClassVar[ErrorCode]
    ERROR_CODE_DISAGG_UNAVAILABLE: _ClassVar[ErrorCode]
    ERROR_CODE_PHASE_NOT_SUPPORTED: _ClassVar[ErrorCode]
    ERROR_CODE_HANDOFF_INVALID: _ClassVar[ErrorCode]
    ERROR_CODE_UNSUPPORTED_IN_DISAGG: _ClassVar[ErrorCode]
    ERROR_CODE_ALREADY_EXISTS: _ClassVar[ErrorCode]
    ERROR_CODE_PEER_INCOMPATIBLE: _ClassVar[ErrorCode]
    ERROR_CODE_HANDOFF_NOT_FOUND: _ClassVar[ErrorCode]
    ERROR_CODE_PEER_UNREACHABLE: _ClassVar[ErrorCode]
    ERROR_CODE_KV_TRANSFER_FAILED: _ClassVar[ErrorCode]
    ERROR_CODE_KV_TRANSFER_TIMEOUT: _ClassVar[ErrorCode]

class RetryScope(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    RETRY_SCOPE_NONE: _ClassVar[RetryScope]
    RETRY_SCOPE_SAME_REQUEST: _ClassVar[RetryScope]
    RETRY_SCOPE_NEW_DISAGG_ID: _ClassVar[RetryScope]
    RETRY_SCOPE_FROM_PREFILL: _ClassVar[RetryScope]

class DType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    DTYPE_UNSPECIFIED: _ClassVar[DType]
    DTYPE_F32: _ClassVar[DType]
    DTYPE_F16: _ClassVar[DType]
    DTYPE_BF16: _ClassVar[DType]
    DTYPE_FP8_E4M3: _ClassVar[DType]
    DTYPE_I64: _ClassVar[DType]
    DTYPE_I32: _ClassVar[DType]
    DTYPE_I16: _ClassVar[DType]
    DTYPE_I8: _ClassVar[DType]
    DTYPE_U8: _ClassVar[DType]
    DTYPE_BOOL: _ClassVar[DType]
    DTYPE_F64: _ClassVar[DType]

class TensorDelivery(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    TENSOR_DELIVERY_UNSPECIFIED: _ClassVar[TensorDelivery]
    TENSOR_DELIVERY_INLINE: _ClassVar[TensorDelivery]
    TENSOR_DELIVERY_SHM: _ClassVar[TensorDelivery]
    TENSOR_DELIVERY_CUDA_IPC: _ClassVar[TensorDelivery]
    TENSOR_DELIVERY_BLOB_FETCH: _ClassVar[TensorDelivery]

class TypedValueKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    TYPED_VALUE_KIND_UNSPECIFIED: _ClassVar[TypedValueKind]
    TYPED_VALUE_KIND_BOOL: _ClassVar[TypedValueKind]
    TYPED_VALUE_KIND_I64: _ClassVar[TypedValueKind]
    TYPED_VALUE_KIND_F64: _ClassVar[TypedValueKind]
    TYPED_VALUE_KIND_STRING: _ClassVar[TypedValueKind]
    TYPED_VALUE_KIND_BYTES: _ClassVar[TypedValueKind]
    TYPED_VALUE_KIND_I64_LIST: _ClassVar[TypedValueKind]
    TYPED_VALUE_KIND_F64_LIST: _ClassVar[TypedValueKind]
    TYPED_VALUE_KIND_JSON: _ClassVar[TypedValueKind]
FINISH_REASON_NOT_FINISHED: FinishReason
FINISH_REASON_END_ID: FinishReason
FINISH_REASON_STOP_SEQUENCE: FinishReason
FINISH_REASON_LENGTH: FinishReason
FINISH_REASON_TIMED_OUT: FinishReason
FINISH_REASON_CANCELLED: FinishReason
FINISH_REASON_ERROR: FinishReason
FINISH_REASON_CONTEXT_DONE: FinishReason
ROW_FLAG_NONE: RowFlag
ROW_FLAG_FIRST_ROW: RowFlag
ROW_FLAG_SEQ_FINAL: RowFlag
ROW_FLAG_REQUEST_DONE: RowFlag
ROW_FLAG_HAS_EXTRA: RowFlag
PHASE_AGGREGATED: Phase
PHASE_CONTEXT_ONLY: Phase
PHASE_GENERATION_ONLY: Phase
SCHEDULE_STYLE_UNSPECIFIED: ScheduleStyle
SCHEDULE_STYLE_CONTEXT_FIRST: ScheduleStyle
SCHEDULE_STYLE_GENERATION_FIRST: ScheduleStyle
CANCEL_REASON_UNSPECIFIED: CancelReason
CANCEL_REASON_CLIENT_DISCONNECTED: CancelReason
CANCEL_REASON_STOP_STRING: CancelReason
CANCEL_REASON_POSTPROC_TERMINATE: CancelReason
CANCEL_REASON_DEADLINE: CancelReason
CANCEL_REASON_SHUTDOWN: CancelReason
CANCEL_REASON_HANDOFF_RELEASED: CancelReason
MODALITY_UNSPECIFIED: Modality
MODALITY_IMAGE: Modality
MODALITY_VIDEO: Modality
MODALITY_AUDIO: Modality
LORA_FORMAT_UNSPECIFIED: LoraFormat
LORA_FORMAT_HF: LoraFormat
LORA_FORMAT_NEMO: LoraFormat
ERROR_CODE_UNSPECIFIED: ErrorCode
ERROR_CODE_INVALID_ARGUMENT: ErrorCode
ERROR_CODE_UNSUPPORTED: ErrorCode
ERROR_CODE_CONTEXT_TOO_LONG: ErrorCode
ERROR_CODE_DUPLICATE_HANDLE: ErrorCode
ERROR_CODE_OVERLOADED: ErrorCode
ERROR_CODE_DRAINING: ErrorCode
ERROR_CODE_LORA_NOT_LOADED: ErrorCode
ERROR_CODE_LORA_CONFLICT: ErrorCode
ERROR_CODE_LORA_LOAD_FAILED: ErrorCode
ERROR_CODE_ENGINE_DEAD: ErrorCode
ERROR_CODE_SLOW_CONSUMER: ErrorCode
ERROR_CODE_BLOB_UNAVAILABLE: ErrorCode
ERROR_CODE_INTERNAL: ErrorCode
ERROR_CODE_DISAGG_UNAVAILABLE: ErrorCode
ERROR_CODE_PHASE_NOT_SUPPORTED: ErrorCode
ERROR_CODE_HANDOFF_INVALID: ErrorCode
ERROR_CODE_UNSUPPORTED_IN_DISAGG: ErrorCode
ERROR_CODE_ALREADY_EXISTS: ErrorCode
ERROR_CODE_PEER_INCOMPATIBLE: ErrorCode
ERROR_CODE_HANDOFF_NOT_FOUND: ErrorCode
ERROR_CODE_PEER_UNREACHABLE: ErrorCode
ERROR_CODE_KV_TRANSFER_FAILED: ErrorCode
ERROR_CODE_KV_TRANSFER_TIMEOUT: ErrorCode
RETRY_SCOPE_NONE: RetryScope
RETRY_SCOPE_SAME_REQUEST: RetryScope
RETRY_SCOPE_NEW_DISAGG_ID: RetryScope
RETRY_SCOPE_FROM_PREFILL: RetryScope
DTYPE_UNSPECIFIED: DType
DTYPE_F32: DType
DTYPE_F16: DType
DTYPE_BF16: DType
DTYPE_FP8_E4M3: DType
DTYPE_I64: DType
DTYPE_I32: DType
DTYPE_I16: DType
DTYPE_I8: DType
DTYPE_U8: DType
DTYPE_BOOL: DType
DTYPE_F64: DType
TENSOR_DELIVERY_UNSPECIFIED: TensorDelivery
TENSOR_DELIVERY_INLINE: TensorDelivery
TENSOR_DELIVERY_SHM: TensorDelivery
TENSOR_DELIVERY_CUDA_IPC: TensorDelivery
TENSOR_DELIVERY_BLOB_FETCH: TensorDelivery
TYPED_VALUE_KIND_UNSPECIFIED: TypedValueKind
TYPED_VALUE_KIND_BOOL: TypedValueKind
TYPED_VALUE_KIND_I64: TypedValueKind
TYPED_VALUE_KIND_F64: TypedValueKind
TYPED_VALUE_KIND_STRING: TypedValueKind
TYPED_VALUE_KIND_BYTES: TypedValueKind
TYPED_VALUE_KIND_I64_LIST: TypedValueKind
TYPED_VALUE_KIND_F64_LIST: TypedValueKind
TYPED_VALUE_KIND_JSON: TypedValueKind

class ProtocolVersion(_message.Message):
    __slots__ = ("major", "minor")
    MAJOR_FIELD_NUMBER: _ClassVar[int]
    MINOR_FIELD_NUMBER: _ClassVar[int]
    major: int
    minor: int
    def __init__(self, major: _Optional[int] = ..., minor: _Optional[int] = ...) -> None: ...

class ErrorInfo(_message.Message):
    __slots__ = ("code", "retry_scope", "field", "message", "engine_fatal")
    CODE_FIELD_NUMBER: _ClassVar[int]
    RETRY_SCOPE_FIELD_NUMBER: _ClassVar[int]
    FIELD_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    ENGINE_FATAL_FIELD_NUMBER: _ClassVar[int]
    code: ErrorCode
    retry_scope: RetryScope
    field: str
    message: str
    engine_fatal: bool
    def __init__(self, code: _Optional[_Union[ErrorCode, str]] = ..., retry_scope: _Optional[_Union[RetryScope, str]] = ..., field: _Optional[str] = ..., message: _Optional[str] = ..., engine_fatal: bool = ...) -> None: ...

class TokenSeq(_message.Message):
    __slots__ = ("tokens",)
    TOKENS_FIELD_NUMBER: _ClassVar[int]
    tokens: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, tokens: _Optional[_Iterable[int]] = ...) -> None: ...

class U32List(_message.Message):
    __slots__ = ("values",)
    VALUES_FIELD_NUMBER: _ClassVar[int]
    values: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, values: _Optional[_Iterable[int]] = ...) -> None: ...

class I64List(_message.Message):
    __slots__ = ("values",)
    VALUES_FIELD_NUMBER: _ClassVar[int]
    values: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, values: _Optional[_Iterable[int]] = ...) -> None: ...

class F64List(_message.Message):
    __slots__ = ("values",)
    VALUES_FIELD_NUMBER: _ClassVar[int]
    values: _containers.RepeatedScalarFieldContainer[float]
    def __init__(self, values: _Optional[_Iterable[float]] = ...) -> None: ...

class PrefillUsage(_message.Message):
    __slots__ = ("prompt_tokens", "cached_tokens")
    PROMPT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    CACHED_TOKENS_FIELD_NUMBER: _ClassVar[int]
    prompt_tokens: int
    cached_tokens: int
    def __init__(self, prompt_tokens: _Optional[int] = ..., cached_tokens: _Optional[int] = ...) -> None: ...

class TokenRange(_message.Message):
    __slots__ = ("begin", "end")
    BEGIN_FIELD_NUMBER: _ClassVar[int]
    END_FIELD_NUMBER: _ClassVar[int]
    begin: int
    end: int
    def __init__(self, begin: _Optional[int] = ..., end: _Optional[int] = ...) -> None: ...

class LoraAdapterInfo(_message.Message):
    __slots__ = ("adapter_id", "name", "path", "format")
    ADAPTER_ID_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    PATH_FIELD_NUMBER: _ClassVar[int]
    FORMAT_FIELD_NUMBER: _ClassVar[int]
    adapter_id: int
    name: str
    path: str
    format: LoraFormat
    def __init__(self, adapter_id: _Optional[int] = ..., name: _Optional[str] = ..., path: _Optional[str] = ..., format: _Optional[_Union[LoraFormat, str]] = ...) -> None: ...

class ShmLocation(_message.Message):
    __slots__ = ("name", "offset", "size")
    NAME_FIELD_NUMBER: _ClassVar[int]
    OFFSET_FIELD_NUMBER: _ClassVar[int]
    SIZE_FIELD_NUMBER: _ClassVar[int]
    name: str
    offset: int
    size: int
    def __init__(self, name: _Optional[str] = ..., offset: _Optional[int] = ..., size: _Optional[int] = ...) -> None: ...

class CudaIpcLocation(_message.Message):
    __slots__ = ("device", "mem_handle", "offset", "size", "event_handle")
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    MEM_HANDLE_FIELD_NUMBER: _ClassVar[int]
    OFFSET_FIELD_NUMBER: _ClassVar[int]
    SIZE_FIELD_NUMBER: _ClassVar[int]
    EVENT_HANDLE_FIELD_NUMBER: _ClassVar[int]
    device: int
    mem_handle: bytes
    offset: int
    size: int
    event_handle: bytes
    def __init__(self, device: _Optional[int] = ..., mem_handle: _Optional[bytes] = ..., offset: _Optional[int] = ..., size: _Optional[int] = ..., event_handle: _Optional[bytes] = ...) -> None: ...

class BlobLocation(_message.Message):
    __slots__ = ("blob_id", "size", "digest")
    BLOB_ID_FIELD_NUMBER: _ClassVar[int]
    SIZE_FIELD_NUMBER: _ClassVar[int]
    DIGEST_FIELD_NUMBER: _ClassVar[int]
    blob_id: int
    size: int
    digest: bytes
    def __init__(self, blob_id: _Optional[int] = ..., size: _Optional[int] = ..., digest: _Optional[bytes] = ...) -> None: ...

class TensorRef(_message.Message):
    __slots__ = ("dtype", "shape", "inline_bytes", "shm", "cuda_ipc", "blob", "device")
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    INLINE_BYTES_FIELD_NUMBER: _ClassVar[int]
    SHM_FIELD_NUMBER: _ClassVar[int]
    CUDA_IPC_FIELD_NUMBER: _ClassVar[int]
    BLOB_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    dtype: DType
    shape: _containers.RepeatedScalarFieldContainer[int]
    inline_bytes: bytes
    shm: ShmLocation
    cuda_ipc: CudaIpcLocation
    blob: BlobLocation
    device: int
    def __init__(self, dtype: _Optional[_Union[DType, str]] = ..., shape: _Optional[_Iterable[int]] = ..., inline_bytes: _Optional[bytes] = ..., shm: _Optional[_Union[ShmLocation, _Mapping]] = ..., cuda_ipc: _Optional[_Union[CudaIpcLocation, _Mapping]] = ..., blob: _Optional[_Union[BlobLocation, _Mapping]] = ..., device: _Optional[int] = ...) -> None: ...

class InlineTensor(_message.Message):
    __slots__ = ("dtype", "shape", "data")
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    dtype: DType
    shape: _containers.RepeatedScalarFieldContainer[int]
    data: bytes
    def __init__(self, dtype: _Optional[_Union[DType, str]] = ..., shape: _Optional[_Iterable[int]] = ..., data: _Optional[bytes] = ...) -> None: ...

class RejectedRequest(_message.Message):
    __slots__ = ("index", "handle", "error")
    INDEX_FIELD_NUMBER: _ClassVar[int]
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    index: int
    handle: int
    error: ErrorInfo
    def __init__(self, index: _Optional[int] = ..., handle: _Optional[int] = ..., error: _Optional[_Union[ErrorInfo, _Mapping]] = ...) -> None: ...

class SubmitAck(_message.Message):
    __slots__ = ("batch_seq", "rejected")
    BATCH_SEQ_FIELD_NUMBER: _ClassVar[int]
    REJECTED_FIELD_NUMBER: _ClassVar[int]
    batch_seq: int
    rejected: _containers.RepeatedCompositeFieldContainer[RejectedRequest]
    def __init__(self, batch_seq: _Optional[int] = ..., rejected: _Optional[_Iterable[_Union[RejectedRequest, _Mapping]]] = ...) -> None: ...

class LoraSetChanged(_message.Message):
    __slots__ = ("added", "removed")
    ADDED_FIELD_NUMBER: _ClassVar[int]
    REMOVED_FIELD_NUMBER: _ClassVar[int]
    added: _containers.RepeatedCompositeFieldContainer[LoraAdapterInfo]
    removed: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, added: _Optional[_Iterable[_Union[LoraAdapterInfo, _Mapping]]] = ..., removed: _Optional[_Iterable[int]] = ...) -> None: ...

class TypedValue(_message.Message):
    __slots__ = ("bool_value", "i64_value", "f64_value", "string_value", "bytes_value", "i64_list", "f64_list", "json")
    BOOL_VALUE_FIELD_NUMBER: _ClassVar[int]
    I64_VALUE_FIELD_NUMBER: _ClassVar[int]
    F64_VALUE_FIELD_NUMBER: _ClassVar[int]
    STRING_VALUE_FIELD_NUMBER: _ClassVar[int]
    BYTES_VALUE_FIELD_NUMBER: _ClassVar[int]
    I64_LIST_FIELD_NUMBER: _ClassVar[int]
    F64_LIST_FIELD_NUMBER: _ClassVar[int]
    JSON_FIELD_NUMBER: _ClassVar[int]
    bool_value: bool
    i64_value: int
    f64_value: float
    string_value: str
    bytes_value: bytes
    i64_list: I64List
    f64_list: F64List
    json: str
    def __init__(self, bool_value: bool = ..., i64_value: _Optional[int] = ..., f64_value: _Optional[float] = ..., string_value: _Optional[str] = ..., bytes_value: _Optional[bytes] = ..., i64_list: _Optional[_Union[I64List, _Mapping]] = ..., f64_list: _Optional[_Union[F64List, _Mapping]] = ..., json: _Optional[str] = ...) -> None: ...

class ExtensionEntry(_message.Message):
    __slots__ = ("key", "value")
    KEY_FIELD_NUMBER: _ClassVar[int]
    VALUE_FIELD_NUMBER: _ClassVar[int]
    key: str
    value: TypedValue
    def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[TypedValue, _Mapping]] = ...) -> None: ...

class TypedExtension(_message.Message):
    __slots__ = ("ext_namespace", "entries")
    EXT_NAMESPACE_FIELD_NUMBER: _ClassVar[int]
    ENTRIES_FIELD_NUMBER: _ClassVar[int]
    ext_namespace: str
    entries: _containers.RepeatedCompositeFieldContainer[ExtensionEntry]
    def __init__(self, ext_namespace: _Optional[str] = ..., entries: _Optional[_Iterable[_Union[ExtensionEntry, _Mapping]]] = ...) -> None: ...
