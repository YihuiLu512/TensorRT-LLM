# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class RequestStage(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    REQUEST_STAGE_UNSPECIFIED: _ClassVar[RequestStage]
    REQUEST_STAGE_QUEUED: _ClassVar[RequestStage]
    REQUEST_STAGE_ENCODER_IN_PROGRESS: _ClassVar[RequestStage]
    REQUEST_STAGE_CONTEXT_IN_PROGRESS: _ClassVar[RequestStage]
    REQUEST_STAGE_GENERATION_IN_PROGRESS: _ClassVar[RequestStage]
    REQUEST_STAGE_GENERATION_COMPLETE: _ClassVar[RequestStage]

class SchedulerMode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    SCHEDULER_MODE_UNSPECIFIED: _ClassVar[SchedulerMode]
    SCHEDULER_MODE_NON_OVERLAP: _ClassVar[SchedulerMode]
    SCHEDULER_MODE_OVERLAP: _ClassVar[SchedulerMode]

class KvEventKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    KV_EVENT_KIND_UNSPECIFIED: _ClassVar[KvEventKind]
    KV_EVENT_KIND_CREATED: _ClassVar[KvEventKind]
    KV_EVENT_KIND_STORED: _ClassVar[KvEventKind]
    KV_EVENT_KIND_REMOVED: _ClassVar[KvEventKind]
    KV_EVENT_KIND_UPDATED: _ClassVar[KvEventKind]
    KV_EVENT_KIND_ALL_CLEARED: _ClassVar[KvEventKind]
REQUEST_STAGE_UNSPECIFIED: RequestStage
REQUEST_STAGE_QUEUED: RequestStage
REQUEST_STAGE_ENCODER_IN_PROGRESS: RequestStage
REQUEST_STAGE_CONTEXT_IN_PROGRESS: RequestStage
REQUEST_STAGE_GENERATION_IN_PROGRESS: RequestStage
REQUEST_STAGE_GENERATION_COMPLETE: RequestStage
SCHEDULER_MODE_UNSPECIFIED: SchedulerMode
SCHEDULER_MODE_NON_OVERLAP: SchedulerMode
SCHEDULER_MODE_OVERLAP: SchedulerMode
KV_EVENT_KIND_UNSPECIFIED: KvEventKind
KV_EVENT_KIND_CREATED: KvEventKind
KV_EVENT_KIND_STORED: KvEventKind
KV_EVENT_KIND_REMOVED: KvEventKind
KV_EVENT_KIND_UPDATED: KvEventKind
KV_EVENT_KIND_ALL_CLEARED: KvEventKind

class KvCacheStats(_message.Message):
    __slots__ = ("max_num_blocks", "free_num_blocks", "used_num_blocks", "tokens_per_block", "alloc_total_blocks", "alloc_new_blocks", "reused_blocks", "missed_blocks", "cache_hit_rate")
    MAX_NUM_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    FREE_NUM_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    USED_NUM_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    TOKENS_PER_BLOCK_FIELD_NUMBER: _ClassVar[int]
    ALLOC_TOTAL_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    ALLOC_NEW_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    REUSED_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    MISSED_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    CACHE_HIT_RATE_FIELD_NUMBER: _ClassVar[int]
    max_num_blocks: int
    free_num_blocks: int
    used_num_blocks: int
    tokens_per_block: int
    alloc_total_blocks: int
    alloc_new_blocks: int
    reused_blocks: int
    missed_blocks: int
    cache_hit_rate: float
    def __init__(self, max_num_blocks: _Optional[int] = ..., free_num_blocks: _Optional[int] = ..., used_num_blocks: _Optional[int] = ..., tokens_per_block: _Optional[int] = ..., alloc_total_blocks: _Optional[int] = ..., alloc_new_blocks: _Optional[int] = ..., reused_blocks: _Optional[int] = ..., missed_blocks: _Optional[int] = ..., cache_hit_rate: _Optional[float] = ...) -> None: ...

class StaticBatchingStats(_message.Message):
    __slots__ = ("num_scheduled_requests", "num_context_requests", "num_ctx_tokens", "num_gen_tokens", "empty_gen_slots")
    NUM_SCHEDULED_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    NUM_CONTEXT_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    NUM_CTX_TOKENS_FIELD_NUMBER: _ClassVar[int]
    NUM_GEN_TOKENS_FIELD_NUMBER: _ClassVar[int]
    EMPTY_GEN_SLOTS_FIELD_NUMBER: _ClassVar[int]
    num_scheduled_requests: int
    num_context_requests: int
    num_ctx_tokens: int
    num_gen_tokens: int
    empty_gen_slots: int
    def __init__(self, num_scheduled_requests: _Optional[int] = ..., num_context_requests: _Optional[int] = ..., num_ctx_tokens: _Optional[int] = ..., num_gen_tokens: _Optional[int] = ..., empty_gen_slots: _Optional[int] = ...) -> None: ...

class InflightBatchingStats(_message.Message):
    __slots__ = ("num_scheduled_requests", "num_context_requests", "num_gen_requests", "num_paused_requests", "num_ctx_tokens", "micro_batch_id", "avg_num_decoded_tokens_per_iter", "num_ctx_kv_tokens", "num_gen_kv_tokens", "num_queued_context_requests", "num_queued_ctx_tokens", "num_queued_gen_requests", "num_queued_gen_kv_tokens", "num_paused_kv_tokens")
    NUM_SCHEDULED_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    NUM_CONTEXT_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    NUM_GEN_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    NUM_PAUSED_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    NUM_CTX_TOKENS_FIELD_NUMBER: _ClassVar[int]
    MICRO_BATCH_ID_FIELD_NUMBER: _ClassVar[int]
    AVG_NUM_DECODED_TOKENS_PER_ITER_FIELD_NUMBER: _ClassVar[int]
    NUM_CTX_KV_TOKENS_FIELD_NUMBER: _ClassVar[int]
    NUM_GEN_KV_TOKENS_FIELD_NUMBER: _ClassVar[int]
    NUM_QUEUED_CONTEXT_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    NUM_QUEUED_CTX_TOKENS_FIELD_NUMBER: _ClassVar[int]
    NUM_QUEUED_GEN_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    NUM_QUEUED_GEN_KV_TOKENS_FIELD_NUMBER: _ClassVar[int]
    NUM_PAUSED_KV_TOKENS_FIELD_NUMBER: _ClassVar[int]
    num_scheduled_requests: int
    num_context_requests: int
    num_gen_requests: int
    num_paused_requests: int
    num_ctx_tokens: int
    micro_batch_id: int
    avg_num_decoded_tokens_per_iter: float
    num_ctx_kv_tokens: int
    num_gen_kv_tokens: int
    num_queued_context_requests: int
    num_queued_ctx_tokens: int
    num_queued_gen_requests: int
    num_queued_gen_kv_tokens: int
    num_paused_kv_tokens: int
    def __init__(self, num_scheduled_requests: _Optional[int] = ..., num_context_requests: _Optional[int] = ..., num_gen_requests: _Optional[int] = ..., num_paused_requests: _Optional[int] = ..., num_ctx_tokens: _Optional[int] = ..., micro_batch_id: _Optional[int] = ..., avg_num_decoded_tokens_per_iter: _Optional[float] = ..., num_ctx_kv_tokens: _Optional[int] = ..., num_gen_kv_tokens: _Optional[int] = ..., num_queued_context_requests: _Optional[int] = ..., num_queued_ctx_tokens: _Optional[int] = ..., num_queued_gen_requests: _Optional[int] = ..., num_queued_gen_kv_tokens: _Optional[int] = ..., num_paused_kv_tokens: _Optional[int] = ...) -> None: ...

class IterSpecDecodingStats(_message.Message):
    __slots__ = ("num_draft_tokens", "num_accepted_tokens", "num_requests_with_draft_tokens", "acceptance_length", "iter_latency_ms", "draft_overhead")
    NUM_DRAFT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    NUM_ACCEPTED_TOKENS_FIELD_NUMBER: _ClassVar[int]
    NUM_REQUESTS_WITH_DRAFT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    ACCEPTANCE_LENGTH_FIELD_NUMBER: _ClassVar[int]
    ITER_LATENCY_MS_FIELD_NUMBER: _ClassVar[int]
    DRAFT_OVERHEAD_FIELD_NUMBER: _ClassVar[int]
    num_draft_tokens: int
    num_accepted_tokens: int
    num_requests_with_draft_tokens: int
    acceptance_length: float
    iter_latency_ms: float
    draft_overhead: float
    def __init__(self, num_draft_tokens: _Optional[int] = ..., num_accepted_tokens: _Optional[int] = ..., num_requests_with_draft_tokens: _Optional[int] = ..., acceptance_length: _Optional[float] = ..., iter_latency_ms: _Optional[float] = ..., draft_overhead: _Optional[float] = ...) -> None: ...

class DisServingRequestStats(_message.Message):
    __slots__ = ("kv_transfer_ms", "kv_size_bytes")
    KV_TRANSFER_MS_FIELD_NUMBER: _ClassVar[int]
    KV_SIZE_BYTES_FIELD_NUMBER: _ClassVar[int]
    kv_transfer_ms: float
    kv_size_bytes: int
    def __init__(self, kv_transfer_ms: _Optional[float] = ..., kv_size_bytes: _Optional[int] = ...) -> None: ...

class RequestIterationStats(_message.Message):
    __slots__ = ("engine_request_id", "stage", "context_prefill_position", "num_generated_tokens", "avg_decoded_tokens_per_iter", "scheduled", "paused", "dis_serving", "alloc_total_blocks", "alloc_new_blocks", "reused_blocks", "missed_blocks", "kv_cache_hit_rate")
    ENGINE_REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    STAGE_FIELD_NUMBER: _ClassVar[int]
    CONTEXT_PREFILL_POSITION_FIELD_NUMBER: _ClassVar[int]
    NUM_GENERATED_TOKENS_FIELD_NUMBER: _ClassVar[int]
    AVG_DECODED_TOKENS_PER_ITER_FIELD_NUMBER: _ClassVar[int]
    SCHEDULED_FIELD_NUMBER: _ClassVar[int]
    PAUSED_FIELD_NUMBER: _ClassVar[int]
    DIS_SERVING_FIELD_NUMBER: _ClassVar[int]
    ALLOC_TOTAL_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    ALLOC_NEW_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    REUSED_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    MISSED_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    KV_CACHE_HIT_RATE_FIELD_NUMBER: _ClassVar[int]
    engine_request_id: int
    stage: RequestStage
    context_prefill_position: int
    num_generated_tokens: int
    avg_decoded_tokens_per_iter: float
    scheduled: bool
    paused: bool
    dis_serving: DisServingRequestStats
    alloc_total_blocks: int
    alloc_new_blocks: int
    reused_blocks: int
    missed_blocks: int
    kv_cache_hit_rate: float
    def __init__(self, engine_request_id: _Optional[int] = ..., stage: _Optional[_Union[RequestStage, str]] = ..., context_prefill_position: _Optional[int] = ..., num_generated_tokens: _Optional[int] = ..., avg_decoded_tokens_per_iter: _Optional[float] = ..., scheduled: bool = ..., paused: bool = ..., dis_serving: _Optional[_Union[DisServingRequestStats, _Mapping]] = ..., alloc_total_blocks: _Optional[int] = ..., alloc_new_blocks: _Optional[int] = ..., reused_blocks: _Optional[int] = ..., missed_blocks: _Optional[int] = ..., kv_cache_hit_rate: _Optional[float] = ...) -> None: ...

class IterationStats(_message.Message):
    __slots__ = ("iter", "timestamp_ns", "wall_time_unix_ms", "iter_latency_ms", "new_active_requests_queue_latency_ms", "num_new_active_requests", "num_active_requests", "num_queued_requests", "num_completed_requests", "max_num_active_requests", "max_batch_size_static", "max_batch_size_tuner_recommended", "max_batch_size_runtime", "max_num_tokens_static", "max_num_tokens_tuner_recommended", "max_num_tokens_runtime", "gpu_mem_usage_bytes", "cpu_mem_usage_bytes", "pinned_mem_usage_bytes", "kv", "cross_kv", "static_batching", "inflight_batching", "spec_decoding", "host_step_ms", "prev_device_step_ms", "gpu_forward_ms", "scheduler_mode", "rank", "request_stats", "kv_iter_stats_json")
    ITER_FIELD_NUMBER: _ClassVar[int]
    TIMESTAMP_NS_FIELD_NUMBER: _ClassVar[int]
    WALL_TIME_UNIX_MS_FIELD_NUMBER: _ClassVar[int]
    ITER_LATENCY_MS_FIELD_NUMBER: _ClassVar[int]
    NEW_ACTIVE_REQUESTS_QUEUE_LATENCY_MS_FIELD_NUMBER: _ClassVar[int]
    NUM_NEW_ACTIVE_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    NUM_ACTIVE_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    NUM_QUEUED_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    NUM_COMPLETED_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    MAX_NUM_ACTIVE_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    MAX_BATCH_SIZE_STATIC_FIELD_NUMBER: _ClassVar[int]
    MAX_BATCH_SIZE_TUNER_RECOMMENDED_FIELD_NUMBER: _ClassVar[int]
    MAX_BATCH_SIZE_RUNTIME_FIELD_NUMBER: _ClassVar[int]
    MAX_NUM_TOKENS_STATIC_FIELD_NUMBER: _ClassVar[int]
    MAX_NUM_TOKENS_TUNER_RECOMMENDED_FIELD_NUMBER: _ClassVar[int]
    MAX_NUM_TOKENS_RUNTIME_FIELD_NUMBER: _ClassVar[int]
    GPU_MEM_USAGE_BYTES_FIELD_NUMBER: _ClassVar[int]
    CPU_MEM_USAGE_BYTES_FIELD_NUMBER: _ClassVar[int]
    PINNED_MEM_USAGE_BYTES_FIELD_NUMBER: _ClassVar[int]
    KV_FIELD_NUMBER: _ClassVar[int]
    CROSS_KV_FIELD_NUMBER: _ClassVar[int]
    STATIC_BATCHING_FIELD_NUMBER: _ClassVar[int]
    INFLIGHT_BATCHING_FIELD_NUMBER: _ClassVar[int]
    SPEC_DECODING_FIELD_NUMBER: _ClassVar[int]
    HOST_STEP_MS_FIELD_NUMBER: _ClassVar[int]
    PREV_DEVICE_STEP_MS_FIELD_NUMBER: _ClassVar[int]
    GPU_FORWARD_MS_FIELD_NUMBER: _ClassVar[int]
    SCHEDULER_MODE_FIELD_NUMBER: _ClassVar[int]
    RANK_FIELD_NUMBER: _ClassVar[int]
    REQUEST_STATS_FIELD_NUMBER: _ClassVar[int]
    KV_ITER_STATS_JSON_FIELD_NUMBER: _ClassVar[int]
    iter: int
    timestamp_ns: int
    wall_time_unix_ms: int
    iter_latency_ms: float
    new_active_requests_queue_latency_ms: float
    num_new_active_requests: int
    num_active_requests: int
    num_queued_requests: int
    num_completed_requests: int
    max_num_active_requests: int
    max_batch_size_static: int
    max_batch_size_tuner_recommended: int
    max_batch_size_runtime: int
    max_num_tokens_static: int
    max_num_tokens_tuner_recommended: int
    max_num_tokens_runtime: int
    gpu_mem_usage_bytes: int
    cpu_mem_usage_bytes: int
    pinned_mem_usage_bytes: int
    kv: KvCacheStats
    cross_kv: KvCacheStats
    static_batching: StaticBatchingStats
    inflight_batching: InflightBatchingStats
    spec_decoding: IterSpecDecodingStats
    host_step_ms: float
    prev_device_step_ms: float
    gpu_forward_ms: float
    scheduler_mode: SchedulerMode
    rank: int
    request_stats: _containers.RepeatedCompositeFieldContainer[RequestIterationStats]
    kv_iter_stats_json: bytes
    def __init__(self, iter: _Optional[int] = ..., timestamp_ns: _Optional[int] = ..., wall_time_unix_ms: _Optional[int] = ..., iter_latency_ms: _Optional[float] = ..., new_active_requests_queue_latency_ms: _Optional[float] = ..., num_new_active_requests: _Optional[int] = ..., num_active_requests: _Optional[int] = ..., num_queued_requests: _Optional[int] = ..., num_completed_requests: _Optional[int] = ..., max_num_active_requests: _Optional[int] = ..., max_batch_size_static: _Optional[int] = ..., max_batch_size_tuner_recommended: _Optional[int] = ..., max_batch_size_runtime: _Optional[int] = ..., max_num_tokens_static: _Optional[int] = ..., max_num_tokens_tuner_recommended: _Optional[int] = ..., max_num_tokens_runtime: _Optional[int] = ..., gpu_mem_usage_bytes: _Optional[int] = ..., cpu_mem_usage_bytes: _Optional[int] = ..., pinned_mem_usage_bytes: _Optional[int] = ..., kv: _Optional[_Union[KvCacheStats, _Mapping]] = ..., cross_kv: _Optional[_Union[KvCacheStats, _Mapping]] = ..., static_batching: _Optional[_Union[StaticBatchingStats, _Mapping]] = ..., inflight_batching: _Optional[_Union[InflightBatchingStats, _Mapping]] = ..., spec_decoding: _Optional[_Union[IterSpecDecodingStats, _Mapping]] = ..., host_step_ms: _Optional[float] = ..., prev_device_step_ms: _Optional[float] = ..., gpu_forward_ms: _Optional[float] = ..., scheduler_mode: _Optional[_Union[SchedulerMode, str]] = ..., rank: _Optional[int] = ..., request_stats: _Optional[_Iterable[_Union[RequestIterationStats, _Mapping]]] = ..., kv_iter_stats_json: _Optional[bytes] = ...) -> None: ...

class KvUniqueToken(_message.Message):
    __slots__ = ("token_id", "token_extra_id")
    TOKEN_ID_FIELD_NUMBER: _ClassVar[int]
    TOKEN_EXTRA_ID_FIELD_NUMBER: _ClassVar[int]
    token_id: int
    token_extra_id: int
    def __init__(self, token_id: _Optional[int] = ..., token_extra_id: _Optional[int] = ...) -> None: ...

class KvMmKey(_message.Message):
    __slots__ = ("hash", "uuid", "start_offset")
    HASH_FIELD_NUMBER: _ClassVar[int]
    UUID_FIELD_NUMBER: _ClassVar[int]
    START_OFFSET_FIELD_NUMBER: _ClassVar[int]
    hash: bytes
    uuid: str
    start_offset: int
    def __init__(self, hash: _Optional[bytes] = ..., uuid: _Optional[str] = ..., start_offset: _Optional[int] = ...) -> None: ...

class KvStoredBlock(_message.Message):
    __slots__ = ("block_hash", "tokens", "lora_id", "cache_salt", "cache_level", "priority", "mm_keys")
    BLOCK_HASH_FIELD_NUMBER: _ClassVar[int]
    TOKENS_FIELD_NUMBER: _ClassVar[int]
    LORA_ID_FIELD_NUMBER: _ClassVar[int]
    CACHE_SALT_FIELD_NUMBER: _ClassVar[int]
    CACHE_LEVEL_FIELD_NUMBER: _ClassVar[int]
    PRIORITY_FIELD_NUMBER: _ClassVar[int]
    MM_KEYS_FIELD_NUMBER: _ClassVar[int]
    block_hash: int
    tokens: _containers.RepeatedCompositeFieldContainer[KvUniqueToken]
    lora_id: int
    cache_salt: str
    cache_level: int
    priority: int
    mm_keys: _containers.RepeatedCompositeFieldContainer[KvMmKey]
    def __init__(self, block_hash: _Optional[int] = ..., tokens: _Optional[_Iterable[_Union[KvUniqueToken, _Mapping]]] = ..., lora_id: _Optional[int] = ..., cache_salt: _Optional[str] = ..., cache_level: _Optional[int] = ..., priority: _Optional[int] = ..., mm_keys: _Optional[_Iterable[_Union[KvMmKey, _Mapping]]] = ...) -> None: ...

class KvEventCreated(_message.Message):
    __slots__ = ("num_blocks_per_cache_level",)
    NUM_BLOCKS_PER_CACHE_LEVEL_FIELD_NUMBER: _ClassVar[int]
    num_blocks_per_cache_level: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, num_blocks_per_cache_level: _Optional[_Iterable[int]] = ...) -> None: ...

class KvEventStored(_message.Message):
    __slots__ = ("parent_hash", "blocks")
    PARENT_HASH_FIELD_NUMBER: _ClassVar[int]
    BLOCKS_FIELD_NUMBER: _ClassVar[int]
    parent_hash: int
    blocks: _containers.RepeatedCompositeFieldContainer[KvStoredBlock]
    def __init__(self, parent_hash: _Optional[int] = ..., blocks: _Optional[_Iterable[_Union[KvStoredBlock, _Mapping]]] = ...) -> None: ...

class KvEventRemoved(_message.Message):
    __slots__ = ("block_hashes",)
    BLOCK_HASHES_FIELD_NUMBER: _ClassVar[int]
    block_hashes: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, block_hashes: _Optional[_Iterable[int]] = ...) -> None: ...

class KvEventIntDiff(_message.Message):
    __slots__ = ("old_value", "new_value")
    OLD_VALUE_FIELD_NUMBER: _ClassVar[int]
    NEW_VALUE_FIELD_NUMBER: _ClassVar[int]
    old_value: int
    new_value: int
    def __init__(self, old_value: _Optional[int] = ..., new_value: _Optional[int] = ...) -> None: ...

class KvEventUpdated(_message.Message):
    __slots__ = ("block_hash", "cache_level", "priority")
    BLOCK_HASH_FIELD_NUMBER: _ClassVar[int]
    CACHE_LEVEL_FIELD_NUMBER: _ClassVar[int]
    PRIORITY_FIELD_NUMBER: _ClassVar[int]
    block_hash: int
    cache_level: KvEventIntDiff
    priority: KvEventIntDiff
    def __init__(self, block_hash: _Optional[int] = ..., cache_level: _Optional[_Union[KvEventIntDiff, _Mapping]] = ..., priority: _Optional[_Union[KvEventIntDiff, _Mapping]] = ...) -> None: ...

class KvEventAllCleared(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class KvEvent(_message.Message):
    __slots__ = ("event_id", "window_size", "layer_group", "dp_rank", "kind", "hash_algo", "created", "stored", "removed", "updated", "all_cleared")
    EVENT_ID_FIELD_NUMBER: _ClassVar[int]
    WINDOW_SIZE_FIELD_NUMBER: _ClassVar[int]
    LAYER_GROUP_FIELD_NUMBER: _ClassVar[int]
    DP_RANK_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    HASH_ALGO_FIELD_NUMBER: _ClassVar[int]
    CREATED_FIELD_NUMBER: _ClassVar[int]
    STORED_FIELD_NUMBER: _ClassVar[int]
    REMOVED_FIELD_NUMBER: _ClassVar[int]
    UPDATED_FIELD_NUMBER: _ClassVar[int]
    ALL_CLEARED_FIELD_NUMBER: _ClassVar[int]
    event_id: int
    window_size: int
    layer_group: int
    dp_rank: int
    kind: KvEventKind
    hash_algo: str
    created: KvEventCreated
    stored: KvEventStored
    removed: KvEventRemoved
    updated: KvEventUpdated
    all_cleared: KvEventAllCleared
    def __init__(self, event_id: _Optional[int] = ..., window_size: _Optional[int] = ..., layer_group: _Optional[int] = ..., dp_rank: _Optional[int] = ..., kind: _Optional[_Union[KvEventKind, str]] = ..., hash_algo: _Optional[str] = ..., created: _Optional[_Union[KvEventCreated, _Mapping]] = ..., stored: _Optional[_Union[KvEventStored, _Mapping]] = ..., removed: _Optional[_Union[KvEventRemoved, _Mapping]] = ..., updated: _Optional[_Union[KvEventUpdated, _Mapping]] = ..., all_cleared: _Optional[_Union[KvEventAllCleared, _Mapping]] = ...) -> None: ...

class KvEventBatch(_message.Message):
    __slots__ = ("events", "truncated")
    EVENTS_FIELD_NUMBER: _ClassVar[int]
    TRUNCATED_FIELD_NUMBER: _ClassVar[int]
    events: _containers.RepeatedCompositeFieldContainer[KvEvent]
    truncated: bool
    def __init__(self, events: _Optional[_Iterable[_Union[KvEvent, _Mapping]]] = ..., truncated: bool = ...) -> None: ...
