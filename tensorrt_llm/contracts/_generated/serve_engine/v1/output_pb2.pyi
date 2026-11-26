# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from . import common_pb2 as _common_pb2
from . import disagg_pb2 as _disagg_pb2
from . import stats_pb2 as _stats_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class OutputTensorKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    OUTPUT_TENSOR_KIND_UNSPECIFIED: _ClassVar[OutputTensorKind]
    OUTPUT_TENSOR_KIND_CONTEXT_LOGITS: _ClassVar[OutputTensorKind]
    OUTPUT_TENSOR_KIND_GENERATION_LOGITS: _ClassVar[OutputTensorKind]
    OUTPUT_TENSOR_KIND_ENCODER_OUTPUT: _ClassVar[OutputTensorKind]
    OUTPUT_TENSOR_KIND_ROUTED_EXPERTS: _ClassVar[OutputTensorKind]
    OUTPUT_TENSOR_KIND_ADDITIONAL_CONTEXT: _ClassVar[OutputTensorKind]
    OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION: _ClassVar[OutputTensorKind]
    OUTPUT_TENSOR_KIND_FIRST_GEN_LOGITS: _ClassVar[OutputTensorKind]
OUTPUT_TENSOR_KIND_UNSPECIFIED: OutputTensorKind
OUTPUT_TENSOR_KIND_CONTEXT_LOGITS: OutputTensorKind
OUTPUT_TENSOR_KIND_GENERATION_LOGITS: OutputTensorKind
OUTPUT_TENSOR_KIND_ENCODER_OUTPUT: OutputTensorKind
OUTPUT_TENSOR_KIND_ROUTED_EXPERTS: OutputTensorKind
OUTPUT_TENSOR_KIND_ADDITIONAL_CONTEXT: OutputTensorKind
OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION: OutputTensorKind
OUTPUT_TENSOR_KIND_FIRST_GEN_LOGITS: OutputTensorKind

class Frame(_message.Message):
    __slots__ = ("frame_seq", "iter_first", "iter_last", "emit_time_ns", "n_rows", "handle", "seq", "token_offsets", "tokens", "finish", "row_flags", "stop_index", "replace_from", "cum_logprob", "decoding_iter", "cached_tokens", "extra_index", "lp_sampled", "lp_rank", "lp_topk_offsets", "lp_topk_ids", "lp_topk_logprobs", "extras", "acks", "iteration_stats", "lora_set_changed")
    FRAME_SEQ_FIELD_NUMBER: _ClassVar[int]
    ITER_FIRST_FIELD_NUMBER: _ClassVar[int]
    ITER_LAST_FIELD_NUMBER: _ClassVar[int]
    EMIT_TIME_NS_FIELD_NUMBER: _ClassVar[int]
    N_ROWS_FIELD_NUMBER: _ClassVar[int]
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    SEQ_FIELD_NUMBER: _ClassVar[int]
    TOKEN_OFFSETS_FIELD_NUMBER: _ClassVar[int]
    TOKENS_FIELD_NUMBER: _ClassVar[int]
    FINISH_FIELD_NUMBER: _ClassVar[int]
    ROW_FLAGS_FIELD_NUMBER: _ClassVar[int]
    STOP_INDEX_FIELD_NUMBER: _ClassVar[int]
    REPLACE_FROM_FIELD_NUMBER: _ClassVar[int]
    CUM_LOGPROB_FIELD_NUMBER: _ClassVar[int]
    DECODING_ITER_FIELD_NUMBER: _ClassVar[int]
    CACHED_TOKENS_FIELD_NUMBER: _ClassVar[int]
    EXTRA_INDEX_FIELD_NUMBER: _ClassVar[int]
    LP_SAMPLED_FIELD_NUMBER: _ClassVar[int]
    LP_RANK_FIELD_NUMBER: _ClassVar[int]
    LP_TOPK_OFFSETS_FIELD_NUMBER: _ClassVar[int]
    LP_TOPK_IDS_FIELD_NUMBER: _ClassVar[int]
    LP_TOPK_LOGPROBS_FIELD_NUMBER: _ClassVar[int]
    EXTRAS_FIELD_NUMBER: _ClassVar[int]
    ACKS_FIELD_NUMBER: _ClassVar[int]
    ITERATION_STATS_FIELD_NUMBER: _ClassVar[int]
    LORA_SET_CHANGED_FIELD_NUMBER: _ClassVar[int]
    frame_seq: int
    iter_first: int
    iter_last: int
    emit_time_ns: int
    n_rows: int
    handle: bytes
    seq: bytes
    token_offsets: bytes
    tokens: bytes
    finish: bytes
    row_flags: bytes
    stop_index: bytes
    replace_from: bytes
    cum_logprob: bytes
    decoding_iter: bytes
    cached_tokens: bytes
    extra_index: bytes
    lp_sampled: bytes
    lp_rank: bytes
    lp_topk_offsets: bytes
    lp_topk_ids: bytes
    lp_topk_logprobs: bytes
    extras: _containers.RepeatedCompositeFieldContainer[RowExtra]
    acks: _containers.RepeatedCompositeFieldContainer[_common_pb2.SubmitAck]
    iteration_stats: _containers.RepeatedCompositeFieldContainer[_stats_pb2.IterationStats]
    lora_set_changed: _containers.RepeatedCompositeFieldContainer[_common_pb2.LoraSetChanged]
    def __init__(self, frame_seq: _Optional[int] = ..., iter_first: _Optional[int] = ..., iter_last: _Optional[int] = ..., emit_time_ns: _Optional[int] = ..., n_rows: _Optional[int] = ..., handle: _Optional[bytes] = ..., seq: _Optional[bytes] = ..., token_offsets: _Optional[bytes] = ..., tokens: _Optional[bytes] = ..., finish: _Optional[bytes] = ..., row_flags: _Optional[bytes] = ..., stop_index: _Optional[bytes] = ..., replace_from: _Optional[bytes] = ..., cum_logprob: _Optional[bytes] = ..., decoding_iter: _Optional[bytes] = ..., cached_tokens: _Optional[bytes] = ..., extra_index: _Optional[bytes] = ..., lp_sampled: _Optional[bytes] = ..., lp_rank: _Optional[bytes] = ..., lp_topk_offsets: _Optional[bytes] = ..., lp_topk_ids: _Optional[bytes] = ..., lp_topk_logprobs: _Optional[bytes] = ..., extras: _Optional[_Iterable[_Union[RowExtra, _Mapping]]] = ..., acks: _Optional[_Iterable[_Union[_common_pb2.SubmitAck, _Mapping]]] = ..., iteration_stats: _Optional[_Iterable[_Union[_stats_pb2.IterationStats, _Mapping]]] = ..., lora_set_changed: _Optional[_Iterable[_Union[_common_pb2.LoraSetChanged, _Mapping]]] = ...) -> None: ...

class RowExtra(_message.Message):
    __slots__ = ("prompt_info", "final_info", "error", "handoff", "tensors")
    PROMPT_INFO_FIELD_NUMBER: _ClassVar[int]
    FINAL_INFO_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    HANDOFF_FIELD_NUMBER: _ClassVar[int]
    TENSORS_FIELD_NUMBER: _ClassVar[int]
    prompt_info: PromptInfo
    final_info: FinalInfo
    error: _common_pb2.ErrorInfo
    handoff: _disagg_pb2.SignedHandoff
    tensors: _containers.RepeatedCompositeFieldContainer[OutputTensor]
    def __init__(self, prompt_info: _Optional[_Union[PromptInfo, _Mapping]] = ..., final_info: _Optional[_Union[FinalInfo, _Mapping]] = ..., error: _Optional[_Union[_common_pb2.ErrorInfo, _Mapping]] = ..., handoff: _Optional[_Union[_disagg_pb2.SignedHandoff, _Mapping]] = ..., tensors: _Optional[_Iterable[_Union[OutputTensor, _Mapping]]] = ...) -> None: ...

class PromptLogprobs(_message.Message):
    __slots__ = ("start", "count", "ids", "sampled", "rank", "topk_offsets", "topk_ids", "topk_logprobs", "has_more", "shm", "blob")
    START_FIELD_NUMBER: _ClassVar[int]
    COUNT_FIELD_NUMBER: _ClassVar[int]
    IDS_FIELD_NUMBER: _ClassVar[int]
    SAMPLED_FIELD_NUMBER: _ClassVar[int]
    RANK_FIELD_NUMBER: _ClassVar[int]
    TOPK_OFFSETS_FIELD_NUMBER: _ClassVar[int]
    TOPK_IDS_FIELD_NUMBER: _ClassVar[int]
    TOPK_LOGPROBS_FIELD_NUMBER: _ClassVar[int]
    HAS_MORE_FIELD_NUMBER: _ClassVar[int]
    SHM_FIELD_NUMBER: _ClassVar[int]
    BLOB_FIELD_NUMBER: _ClassVar[int]
    start: int
    count: int
    ids: bytes
    sampled: bytes
    rank: bytes
    topk_offsets: bytes
    topk_ids: bytes
    topk_logprobs: bytes
    has_more: bool
    shm: _common_pb2.ShmLocation
    blob: _common_pb2.BlobLocation
    def __init__(self, start: _Optional[int] = ..., count: _Optional[int] = ..., ids: _Optional[bytes] = ..., sampled: _Optional[bytes] = ..., rank: _Optional[bytes] = ..., topk_offsets: _Optional[bytes] = ..., topk_ids: _Optional[bytes] = ..., topk_logprobs: _Optional[bytes] = ..., has_more: bool = ..., shm: _Optional[_Union[_common_pb2.ShmLocation, _Mapping]] = ..., blob: _Optional[_Union[_common_pb2.BlobLocation, _Mapping]] = ...) -> None: ...

class PromptInfo(_message.Message):
    __slots__ = ("engine_request_id", "prompt_len", "expanded_prompt_tokens", "max_tokens", "max_tokens_clamped", "prompt_logprobs", "prefill_usage", "tensors")
    ENGINE_REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    PROMPT_LEN_FIELD_NUMBER: _ClassVar[int]
    EXPANDED_PROMPT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    MAX_TOKENS_FIELD_NUMBER: _ClassVar[int]
    MAX_TOKENS_CLAMPED_FIELD_NUMBER: _ClassVar[int]
    PROMPT_LOGPROBS_FIELD_NUMBER: _ClassVar[int]
    PREFILL_USAGE_FIELD_NUMBER: _ClassVar[int]
    TENSORS_FIELD_NUMBER: _ClassVar[int]
    engine_request_id: int
    prompt_len: int
    expanded_prompt_tokens: _containers.RepeatedScalarFieldContainer[int]
    max_tokens: int
    max_tokens_clamped: bool
    prompt_logprobs: PromptLogprobs
    prefill_usage: _common_pb2.PrefillUsage
    tensors: _containers.RepeatedCompositeFieldContainer[OutputTensor]
    def __init__(self, engine_request_id: _Optional[int] = ..., prompt_len: _Optional[int] = ..., expanded_prompt_tokens: _Optional[_Iterable[int]] = ..., max_tokens: _Optional[int] = ..., max_tokens_clamped: bool = ..., prompt_logprobs: _Optional[_Union[PromptLogprobs, _Mapping]] = ..., prefill_usage: _Optional[_Union[_common_pb2.PrefillUsage, _Mapping]] = ..., tensors: _Optional[_Iterable[_Union[OutputTensor, _Mapping]]] = ...) -> None: ...

class Usage(_message.Message):
    __slots__ = ("prompt_tokens", "completion_tokens", "cached_tokens")
    PROMPT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    COMPLETION_TOKENS_FIELD_NUMBER: _ClassVar[int]
    CACHED_TOKENS_FIELD_NUMBER: _ClassVar[int]
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    def __init__(self, prompt_tokens: _Optional[int] = ..., completion_tokens: _Optional[int] = ..., cached_tokens: _Optional[int] = ...) -> None: ...

class DecodingStats(_message.Message):
    __slots__ = ("decoding_iter", "avg_decoded_tokens_per_iter")
    DECODING_ITER_FIELD_NUMBER: _ClassVar[int]
    AVG_DECODED_TOKENS_PER_ITER_FIELD_NUMBER: _ClassVar[int]
    decoding_iter: int
    avg_decoded_tokens_per_iter: float
    def __init__(self, decoding_iter: _Optional[int] = ..., avg_decoded_tokens_per_iter: _Optional[float] = ...) -> None: ...

class SpecDecodingStats(_message.Message):
    __slots__ = ("drafted_per_pos", "accepted_per_pos", "total_drafted", "total_accepted")
    DRAFTED_PER_POS_FIELD_NUMBER: _ClassVar[int]
    ACCEPTED_PER_POS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_DRAFTED_FIELD_NUMBER: _ClassVar[int]
    TOTAL_ACCEPTED_FIELD_NUMBER: _ClassVar[int]
    drafted_per_pos: _containers.RepeatedScalarFieldContainer[int]
    accepted_per_pos: _containers.RepeatedScalarFieldContainer[int]
    total_drafted: int
    total_accepted: int
    def __init__(self, drafted_per_pos: _Optional[_Iterable[int]] = ..., accepted_per_pos: _Optional[_Iterable[int]] = ..., total_drafted: _Optional[int] = ..., total_accepted: _Optional[int] = ...) -> None: ...

class KvBlockStats(_message.Message):
    __slots__ = ("allocated", "new_blocks", "reused", "missed")
    ALLOCATED_FIELD_NUMBER: _ClassVar[int]
    NEW_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    REUSED_FIELD_NUMBER: _ClassVar[int]
    MISSED_FIELD_NUMBER: _ClassVar[int]
    allocated: int
    new_blocks: int
    reused: int
    missed: int
    def __init__(self, allocated: _Optional[int] = ..., new_blocks: _Optional[int] = ..., reused: _Optional[int] = ..., missed: _Optional[int] = ...) -> None: ...

class RequestTiming(_message.Message):
    __slots__ = ("host_accept_ns", "queue_us", "first_scheduled_us", "first_token_us", "last_token_us", "kv_transfer_start_us", "kv_transfer_end_us", "kv_transfer_bytes", "kv_blocks", "kv_cache_hit_rate", "first_iter", "last_iter")
    HOST_ACCEPT_NS_FIELD_NUMBER: _ClassVar[int]
    QUEUE_US_FIELD_NUMBER: _ClassVar[int]
    FIRST_SCHEDULED_US_FIELD_NUMBER: _ClassVar[int]
    FIRST_TOKEN_US_FIELD_NUMBER: _ClassVar[int]
    LAST_TOKEN_US_FIELD_NUMBER: _ClassVar[int]
    KV_TRANSFER_START_US_FIELD_NUMBER: _ClassVar[int]
    KV_TRANSFER_END_US_FIELD_NUMBER: _ClassVar[int]
    KV_TRANSFER_BYTES_FIELD_NUMBER: _ClassVar[int]
    KV_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    KV_CACHE_HIT_RATE_FIELD_NUMBER: _ClassVar[int]
    FIRST_ITER_FIELD_NUMBER: _ClassVar[int]
    LAST_ITER_FIELD_NUMBER: _ClassVar[int]
    host_accept_ns: int
    queue_us: int
    first_scheduled_us: int
    first_token_us: int
    last_token_us: int
    kv_transfer_start_us: int
    kv_transfer_end_us: int
    kv_transfer_bytes: int
    kv_blocks: KvBlockStats
    kv_cache_hit_rate: float
    first_iter: int
    last_iter: int
    def __init__(self, host_accept_ns: _Optional[int] = ..., queue_us: _Optional[int] = ..., first_scheduled_us: _Optional[int] = ..., first_token_us: _Optional[int] = ..., last_token_us: _Optional[int] = ..., kv_transfer_start_us: _Optional[int] = ..., kv_transfer_end_us: _Optional[int] = ..., kv_transfer_bytes: _Optional[int] = ..., kv_blocks: _Optional[_Union[KvBlockStats, _Mapping]] = ..., kv_cache_hit_rate: _Optional[float] = ..., first_iter: _Optional[int] = ..., last_iter: _Optional[int] = ...) -> None: ...

class StepTiming(_message.Message):
    __slots__ = ("iter", "forward_start_us", "forward_end_us", "sample_start_us", "sample_end_us", "gpu_forward_ms", "gpu_sample_ms", "token_us")
    ITER_FIELD_NUMBER: _ClassVar[int]
    FORWARD_START_US_FIELD_NUMBER: _ClassVar[int]
    FORWARD_END_US_FIELD_NUMBER: _ClassVar[int]
    SAMPLE_START_US_FIELD_NUMBER: _ClassVar[int]
    SAMPLE_END_US_FIELD_NUMBER: _ClassVar[int]
    GPU_FORWARD_MS_FIELD_NUMBER: _ClassVar[int]
    GPU_SAMPLE_MS_FIELD_NUMBER: _ClassVar[int]
    TOKEN_US_FIELD_NUMBER: _ClassVar[int]
    iter: int
    forward_start_us: int
    forward_end_us: int
    sample_start_us: int
    sample_end_us: int
    gpu_forward_ms: float
    gpu_sample_ms: float
    token_us: int
    def __init__(self, iter: _Optional[int] = ..., forward_start_us: _Optional[int] = ..., forward_end_us: _Optional[int] = ..., sample_start_us: _Optional[int] = ..., sample_end_us: _Optional[int] = ..., gpu_forward_ms: _Optional[float] = ..., gpu_sample_ms: _Optional[float] = ..., token_us: _Optional[int] = ...) -> None: ...

class TimeBreakdown(_message.Message):
    __slots__ = ("steps", "ctx_chunks", "ctx_gpu_forward_ms", "ctx_gpu_sample_ms", "steps_offset", "has_more")
    STEPS_FIELD_NUMBER: _ClassVar[int]
    CTX_CHUNKS_FIELD_NUMBER: _ClassVar[int]
    CTX_GPU_FORWARD_MS_FIELD_NUMBER: _ClassVar[int]
    CTX_GPU_SAMPLE_MS_FIELD_NUMBER: _ClassVar[int]
    STEPS_OFFSET_FIELD_NUMBER: _ClassVar[int]
    HAS_MORE_FIELD_NUMBER: _ClassVar[int]
    steps: _containers.RepeatedCompositeFieldContainer[StepTiming]
    ctx_chunks: _containers.RepeatedCompositeFieldContainer[StepTiming]
    ctx_gpu_forward_ms: float
    ctx_gpu_sample_ms: float
    steps_offset: int
    has_more: bool
    def __init__(self, steps: _Optional[_Iterable[_Union[StepTiming, _Mapping]]] = ..., ctx_chunks: _Optional[_Iterable[_Union[StepTiming, _Mapping]]] = ..., ctx_gpu_forward_ms: _Optional[float] = ..., ctx_gpu_sample_ms: _Optional[float] = ..., steps_offset: _Optional[int] = ..., has_more: bool = ...) -> None: ...

class FinalInfo(_message.Message):
    __slots__ = ("usage", "prefill_usage", "decoding", "spec", "timing", "time_breakdown", "tensors", "cancel_reason", "diag")
    USAGE_FIELD_NUMBER: _ClassVar[int]
    PREFILL_USAGE_FIELD_NUMBER: _ClassVar[int]
    DECODING_FIELD_NUMBER: _ClassVar[int]
    SPEC_FIELD_NUMBER: _ClassVar[int]
    TIMING_FIELD_NUMBER: _ClassVar[int]
    TIME_BREAKDOWN_FIELD_NUMBER: _ClassVar[int]
    TENSORS_FIELD_NUMBER: _ClassVar[int]
    CANCEL_REASON_FIELD_NUMBER: _ClassVar[int]
    DIAG_FIELD_NUMBER: _ClassVar[int]
    usage: Usage
    prefill_usage: _common_pb2.PrefillUsage
    decoding: DecodingStats
    spec: SpecDecodingStats
    timing: RequestTiming
    time_breakdown: TimeBreakdown
    tensors: _containers.RepeatedCompositeFieldContainer[OutputTensor]
    cancel_reason: _common_pb2.CancelReason
    diag: _common_pb2.TypedExtension
    def __init__(self, usage: _Optional[_Union[Usage, _Mapping]] = ..., prefill_usage: _Optional[_Union[_common_pb2.PrefillUsage, _Mapping]] = ..., decoding: _Optional[_Union[DecodingStats, _Mapping]] = ..., spec: _Optional[_Union[SpecDecodingStats, _Mapping]] = ..., timing: _Optional[_Union[RequestTiming, _Mapping]] = ..., time_breakdown: _Optional[_Union[TimeBreakdown, _Mapping]] = ..., tensors: _Optional[_Iterable[_Union[OutputTensor, _Mapping]]] = ..., cancel_reason: _Optional[_Union[_common_pb2.CancelReason, str]] = ..., diag: _Optional[_Union[_common_pb2.TypedExtension, _Mapping]] = ...) -> None: ...

class OutputTensor(_message.Message):
    __slots__ = ("kind", "name", "token_range", "ref")
    KIND_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    TOKEN_RANGE_FIELD_NUMBER: _ClassVar[int]
    REF_FIELD_NUMBER: _ClassVar[int]
    kind: OutputTensorKind
    name: str
    token_range: _common_pb2.TokenRange
    ref: _common_pb2.TensorRef
    def __init__(self, kind: _Optional[_Union[OutputTensorKind, str]] = ..., name: _Optional[str] = ..., token_range: _Optional[_Union[_common_pb2.TokenRange, _Mapping]] = ..., ref: _Optional[_Union[_common_pb2.TensorRef, _Mapping]] = ...) -> None: ...
