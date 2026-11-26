# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from . import capabilities_pb2 as _capabilities_pb2
from . import common_pb2 as _common_pb2
from . import disagg_pb2 as _disagg_pb2
from . import stats_pb2 as _stats_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class HealthState(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    HEALTH_STATE_UNSPECIFIED: _ClassVar[HealthState]
    HEALTH_STATE_STARTING: _ClassVar[HealthState]
    HEALTH_STATE_SERVING: _ClassVar[HealthState]
    HEALTH_STATE_DEGRADED: _ClassVar[HealthState]
    HEALTH_STATE_NOT_SERVING: _ClassVar[HealthState]
    HEALTH_STATE_DEAD: _ClassVar[HealthState]

class ReleaseHandoffStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    RELEASE_HANDOFF_STATUS_UNSPECIFIED: _ClassVar[ReleaseHandoffStatus]
    RELEASE_HANDOFF_STATUS_RELEASED: _ClassVar[ReleaseHandoffStatus]
    RELEASE_HANDOFF_STATUS_NOT_FOUND: _ClassVar[ReleaseHandoffStatus]
    RELEASE_HANDOFF_STATUS_IN_TRANSFER: _ClassVar[ReleaseHandoffStatus]
    RELEASE_HANDOFF_STATUS_PENDING_CANCELLED: _ClassVar[ReleaseHandoffStatus]

class RuntimeMemoryState(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    RUNTIME_MEMORY_STATE_UNSPECIFIED: _ClassVar[RuntimeMemoryState]
    RUNTIME_MEMORY_STATE_RUNNING: _ClassVar[RuntimeMemoryState]
    RUNTIME_MEMORY_STATE_PARKING: _ClassVar[RuntimeMemoryState]
    RUNTIME_MEMORY_STATE_PARKED: _ClassVar[RuntimeMemoryState]
    RUNTIME_MEMORY_STATE_WAKING: _ClassVar[RuntimeMemoryState]
    RUNTIME_MEMORY_STATE_FAILED: _ClassVar[RuntimeMemoryState]
HEALTH_STATE_UNSPECIFIED: HealthState
HEALTH_STATE_STARTING: HealthState
HEALTH_STATE_SERVING: HealthState
HEALTH_STATE_DEGRADED: HealthState
HEALTH_STATE_NOT_SERVING: HealthState
HEALTH_STATE_DEAD: HealthState
RELEASE_HANDOFF_STATUS_UNSPECIFIED: ReleaseHandoffStatus
RELEASE_HANDOFF_STATUS_RELEASED: ReleaseHandoffStatus
RELEASE_HANDOFF_STATUS_NOT_FOUND: ReleaseHandoffStatus
RELEASE_HANDOFF_STATUS_IN_TRANSFER: ReleaseHandoffStatus
RELEASE_HANDOFF_STATUS_PENDING_CANCELLED: ReleaseHandoffStatus
RUNTIME_MEMORY_STATE_UNSPECIFIED: RuntimeMemoryState
RUNTIME_MEMORY_STATE_RUNNING: RuntimeMemoryState
RUNTIME_MEMORY_STATE_PARKING: RuntimeMemoryState
RUNTIME_MEMORY_STATE_PARKED: RuntimeMemoryState
RUNTIME_MEMORY_STATE_WAKING: RuntimeMemoryState
RUNTIME_MEMORY_STATE_FAILED: RuntimeMemoryState

class GetInfoRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class ServerRuntimeInfo(_message.Message):
    __slots__ = ("version", "host_build", "started_at_unix_ms", "host_clock_ns", "startup_metrics_ms")
    class StartupMetricsMsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: float
        def __init__(self, key: _Optional[str] = ..., value: _Optional[float] = ...) -> None: ...
    VERSION_FIELD_NUMBER: _ClassVar[int]
    HOST_BUILD_FIELD_NUMBER: _ClassVar[int]
    STARTED_AT_UNIX_MS_FIELD_NUMBER: _ClassVar[int]
    HOST_CLOCK_NS_FIELD_NUMBER: _ClassVar[int]
    STARTUP_METRICS_MS_FIELD_NUMBER: _ClassVar[int]
    version: _common_pb2.ProtocolVersion
    host_build: str
    started_at_unix_ms: int
    host_clock_ns: int
    startup_metrics_ms: _containers.ScalarMap[str, float]
    def __init__(self, version: _Optional[_Union[_common_pb2.ProtocolVersion, _Mapping]] = ..., host_build: _Optional[str] = ..., started_at_unix_ms: _Optional[int] = ..., host_clock_ns: _Optional[int] = ..., startup_metrics_ms: _Optional[_Mapping[str, float]] = ...) -> None: ...

class GetInfoResponse(_message.Message):
    __slots__ = ("capabilities", "server", "diag")
    CAPABILITIES_FIELD_NUMBER: _ClassVar[int]
    SERVER_FIELD_NUMBER: _ClassVar[int]
    DIAG_FIELD_NUMBER: _ClassVar[int]
    capabilities: _capabilities_pb2.Capabilities
    server: ServerRuntimeInfo
    diag: _common_pb2.TypedExtension
    def __init__(self, capabilities: _Optional[_Union[_capabilities_pb2.Capabilities, _Mapping]] = ..., server: _Optional[_Union[ServerRuntimeInfo, _Mapping]] = ..., diag: _Optional[_Union[_common_pb2.TypedExtension, _Mapping]] = ...) -> None: ...

class HealthCheckItem(_message.Message):
    __slots__ = ("name", "ok", "message")
    NAME_FIELD_NUMBER: _ClassVar[int]
    OK_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    name: str
    ok: bool
    message: str
    def __init__(self, name: _Optional[str] = ..., ok: bool = ..., message: _Optional[str] = ...) -> None: ...

class HealthRequest(_message.Message):
    __slots__ = ("probe",)
    PROBE_FIELD_NUMBER: _ClassVar[int]
    probe: bool
    def __init__(self, probe: bool = ...) -> None: ...

class HealthResponse(_message.Message):
    __slots__ = ("state", "checks", "active_handoffs")
    STATE_FIELD_NUMBER: _ClassVar[int]
    CHECKS_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_HANDOFFS_FIELD_NUMBER: _ClassVar[int]
    state: HealthState
    checks: _containers.RepeatedCompositeFieldContainer[HealthCheckItem]
    active_handoffs: int
    def __init__(self, state: _Optional[_Union[HealthState, str]] = ..., checks: _Optional[_Iterable[_Union[HealthCheckItem, _Mapping]]] = ..., active_handoffs: _Optional[int] = ...) -> None: ...

class DpRankLoad(_message.Message):
    __slots__ = ("dp_rank", "running_requests", "queued_requests", "kv_blocks_used", "kv_blocks_total", "running_tokens", "waiting_tokens", "sampled_at_unix_nanos")
    DP_RANK_FIELD_NUMBER: _ClassVar[int]
    RUNNING_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    QUEUED_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    KV_BLOCKS_USED_FIELD_NUMBER: _ClassVar[int]
    KV_BLOCKS_TOTAL_FIELD_NUMBER: _ClassVar[int]
    RUNNING_TOKENS_FIELD_NUMBER: _ClassVar[int]
    WAITING_TOKENS_FIELD_NUMBER: _ClassVar[int]
    SAMPLED_AT_UNIX_NANOS_FIELD_NUMBER: _ClassVar[int]
    dp_rank: int
    running_requests: int
    queued_requests: int
    kv_blocks_used: int
    kv_blocks_total: int
    running_tokens: int
    waiting_tokens: int
    sampled_at_unix_nanos: int
    def __init__(self, dp_rank: _Optional[int] = ..., running_requests: _Optional[int] = ..., queued_requests: _Optional[int] = ..., kv_blocks_used: _Optional[int] = ..., kv_blocks_total: _Optional[int] = ..., running_tokens: _Optional[int] = ..., waiting_tokens: _Optional[int] = ..., sampled_at_unix_nanos: _Optional[int] = ...) -> None: ...

class DisaggLoadInfo(_message.Message):
    __slots__ = ("accepted_aggregated", "accepted_context_only", "accepted_generation_only", "context_done_emitted", "active_handoffs", "expired_handoffs", "released_handoffs", "released_undelivered_handoffs", "pending_cancelled_handoffs", "consumed_handoffs", "failed_handoffs", "gen_watchdog_fired")
    ACCEPTED_AGGREGATED_FIELD_NUMBER: _ClassVar[int]
    ACCEPTED_CONTEXT_ONLY_FIELD_NUMBER: _ClassVar[int]
    ACCEPTED_GENERATION_ONLY_FIELD_NUMBER: _ClassVar[int]
    CONTEXT_DONE_EMITTED_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_HANDOFFS_FIELD_NUMBER: _ClassVar[int]
    EXPIRED_HANDOFFS_FIELD_NUMBER: _ClassVar[int]
    RELEASED_HANDOFFS_FIELD_NUMBER: _ClassVar[int]
    RELEASED_UNDELIVERED_HANDOFFS_FIELD_NUMBER: _ClassVar[int]
    PENDING_CANCELLED_HANDOFFS_FIELD_NUMBER: _ClassVar[int]
    CONSUMED_HANDOFFS_FIELD_NUMBER: _ClassVar[int]
    FAILED_HANDOFFS_FIELD_NUMBER: _ClassVar[int]
    GEN_WATCHDOG_FIRED_FIELD_NUMBER: _ClassVar[int]
    accepted_aggregated: int
    accepted_context_only: int
    accepted_generation_only: int
    context_done_emitted: int
    active_handoffs: int
    expired_handoffs: int
    released_handoffs: int
    released_undelivered_handoffs: int
    pending_cancelled_handoffs: int
    consumed_handoffs: int
    failed_handoffs: int
    gen_watchdog_fired: int
    def __init__(self, accepted_aggregated: _Optional[int] = ..., accepted_context_only: _Optional[int] = ..., accepted_generation_only: _Optional[int] = ..., context_done_emitted: _Optional[int] = ..., active_handoffs: _Optional[int] = ..., expired_handoffs: _Optional[int] = ..., released_handoffs: _Optional[int] = ..., released_undelivered_handoffs: _Optional[int] = ..., pending_cancelled_handoffs: _Optional[int] = ..., consumed_handoffs: _Optional[int] = ..., failed_handoffs: _Optional[int] = ..., gen_watchdog_fired: _Optional[int] = ...) -> None: ...

class GetLoadRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class LoadInfo(_message.Message):
    __slots__ = ("running_requests", "queued_requests", "inflight_handles", "kv_blocks_used", "kv_blocks_total", "kv_blocks_host_used", "kv_blocks_host_total", "running_tokens", "waiting_tokens", "prefill_batch_size", "decode_batch_size", "disagg", "per_dp_rank", "dropped_rows", "sampled_at_unix_nanos")
    RUNNING_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    QUEUED_REQUESTS_FIELD_NUMBER: _ClassVar[int]
    INFLIGHT_HANDLES_FIELD_NUMBER: _ClassVar[int]
    KV_BLOCKS_USED_FIELD_NUMBER: _ClassVar[int]
    KV_BLOCKS_TOTAL_FIELD_NUMBER: _ClassVar[int]
    KV_BLOCKS_HOST_USED_FIELD_NUMBER: _ClassVar[int]
    KV_BLOCKS_HOST_TOTAL_FIELD_NUMBER: _ClassVar[int]
    RUNNING_TOKENS_FIELD_NUMBER: _ClassVar[int]
    WAITING_TOKENS_FIELD_NUMBER: _ClassVar[int]
    PREFILL_BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    DECODE_BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    DISAGG_FIELD_NUMBER: _ClassVar[int]
    PER_DP_RANK_FIELD_NUMBER: _ClassVar[int]
    DROPPED_ROWS_FIELD_NUMBER: _ClassVar[int]
    SAMPLED_AT_UNIX_NANOS_FIELD_NUMBER: _ClassVar[int]
    running_requests: int
    queued_requests: int
    inflight_handles: int
    kv_blocks_used: int
    kv_blocks_total: int
    kv_blocks_host_used: int
    kv_blocks_host_total: int
    running_tokens: int
    waiting_tokens: int
    prefill_batch_size: int
    decode_batch_size: int
    disagg: DisaggLoadInfo
    per_dp_rank: _containers.RepeatedCompositeFieldContainer[DpRankLoad]
    dropped_rows: int
    sampled_at_unix_nanos: int
    def __init__(self, running_requests: _Optional[int] = ..., queued_requests: _Optional[int] = ..., inflight_handles: _Optional[int] = ..., kv_blocks_used: _Optional[int] = ..., kv_blocks_total: _Optional[int] = ..., kv_blocks_host_used: _Optional[int] = ..., kv_blocks_host_total: _Optional[int] = ..., running_tokens: _Optional[int] = ..., waiting_tokens: _Optional[int] = ..., prefill_batch_size: _Optional[int] = ..., decode_batch_size: _Optional[int] = ..., disagg: _Optional[_Union[DisaggLoadInfo, _Mapping]] = ..., per_dp_rank: _Optional[_Iterable[_Union[DpRankLoad, _Mapping]]] = ..., dropped_rows: _Optional[int] = ..., sampled_at_unix_nanos: _Optional[int] = ...) -> None: ...

class GetKvCapacityRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class KvCapacityResponse(_message.Message):
    __slots__ = ("max_blocks", "tokens_per_block", "max_tokens", "host_blocks")
    MAX_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    TOKENS_PER_BLOCK_FIELD_NUMBER: _ClassVar[int]
    MAX_TOKENS_FIELD_NUMBER: _ClassVar[int]
    HOST_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    max_blocks: int
    tokens_per_block: int
    max_tokens: int
    host_blocks: int
    def __init__(self, max_blocks: _Optional[int] = ..., tokens_per_block: _Optional[int] = ..., max_tokens: _Optional[int] = ..., host_blocks: _Optional[int] = ...) -> None: ...

class GetIterationStatsRequest(_message.Message):
    __slots__ = ("since_iter", "max_count")
    SINCE_ITER_FIELD_NUMBER: _ClassVar[int]
    MAX_COUNT_FIELD_NUMBER: _ClassVar[int]
    since_iter: int
    max_count: int
    def __init__(self, since_iter: _Optional[int] = ..., max_count: _Optional[int] = ...) -> None: ...

class GetIterationStatsResponse(_message.Message):
    __slots__ = ("stats",)
    STATS_FIELD_NUMBER: _ClassVar[int]
    stats: _containers.RepeatedCompositeFieldContainer[_stats_pb2.IterationStats]
    def __init__(self, stats: _Optional[_Iterable[_Union[_stats_pb2.IterationStats, _Mapping]]] = ...) -> None: ...

class SubscribeKvEventsRequest(_message.Message):
    __slots__ = ("from_event_id",)
    FROM_EVENT_ID_FIELD_NUMBER: _ClassVar[int]
    from_event_id: int
    def __init__(self, from_event_id: _Optional[int] = ...) -> None: ...

class GetKvEventsRequest(_message.Message):
    __slots__ = ("max_count",)
    MAX_COUNT_FIELD_NUMBER: _ClassVar[int]
    max_count: int
    def __init__(self, max_count: _Optional[int] = ...) -> None: ...

class ReleaseHandoffResult(_message.Message):
    __slots__ = ("key", "status")
    KEY_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    key: _disagg_pb2.HandoffKey
    status: ReleaseHandoffStatus
    def __init__(self, key: _Optional[_Union[_disagg_pb2.HandoffKey, _Mapping]] = ..., status: _Optional[_Union[ReleaseHandoffStatus, str]] = ...) -> None: ...

class ReleaseHandoffsRequest(_message.Message):
    __slots__ = ("items",)
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    items: _containers.RepeatedCompositeFieldContainer[_disagg_pb2.HandoffKey]
    def __init__(self, items: _Optional[_Iterable[_Union[_disagg_pb2.HandoffKey, _Mapping]]] = ...) -> None: ...

class ReleaseHandoffsResponse(_message.Message):
    __slots__ = ("results",)
    RESULTS_FIELD_NUMBER: _ClassVar[int]
    results: _containers.RepeatedCompositeFieldContainer[ReleaseHandoffResult]
    def __init__(self, results: _Optional[_Iterable[_Union[ReleaseHandoffResult, _Mapping]]] = ...) -> None: ...

class GetTransceiverStateRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class GetTransceiverStateResponse(_message.Message):
    __slots__ = ("state",)
    STATE_FIELD_NUMBER: _ClassVar[int]
    state: bytes
    def __init__(self, state: _Optional[bytes] = ...) -> None: ...

class LoraLoadRequest(_message.Message):
    __slots__ = ("adapter",)
    ADAPTER_FIELD_NUMBER: _ClassVar[int]
    adapter: _common_pb2.LoraAdapterInfo
    def __init__(self, adapter: _Optional[_Union[_common_pb2.LoraAdapterInfo, _Mapping]] = ...) -> None: ...

class LoraLoadResponse(_message.Message):
    __slots__ = ("adapter",)
    ADAPTER_FIELD_NUMBER: _ClassVar[int]
    adapter: _common_pb2.LoraAdapterInfo
    def __init__(self, adapter: _Optional[_Union[_common_pb2.LoraAdapterInfo, _Mapping]] = ...) -> None: ...

class LoraUnloadRequest(_message.Message):
    __slots__ = ("adapter_id",)
    ADAPTER_ID_FIELD_NUMBER: _ClassVar[int]
    adapter_id: int
    def __init__(self, adapter_id: _Optional[int] = ...) -> None: ...

class LoraUnloadResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class LoraListRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class LoraListResponse(_message.Message):
    __slots__ = ("adapters",)
    ADAPTERS_FIELD_NUMBER: _ClassVar[int]
    adapters: _containers.RepeatedCompositeFieldContainer[_common_pb2.LoraAdapterInfo]
    def __init__(self, adapters: _Optional[_Iterable[_Union[_common_pb2.LoraAdapterInfo, _Mapping]]] = ...) -> None: ...

class StartProfileCommand(_message.Message):
    __slots__ = ("output_dir", "num_steps", "start_step", "activities")
    OUTPUT_DIR_FIELD_NUMBER: _ClassVar[int]
    NUM_STEPS_FIELD_NUMBER: _ClassVar[int]
    START_STEP_FIELD_NUMBER: _ClassVar[int]
    ACTIVITIES_FIELD_NUMBER: _ClassVar[int]
    output_dir: str
    num_steps: int
    start_step: int
    activities: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, output_dir: _Optional[str] = ..., num_steps: _Optional[int] = ..., start_step: _Optional[int] = ..., activities: _Optional[_Iterable[str]] = ...) -> None: ...

class StopProfileCommand(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class SleepCommand(_message.Message):
    __slots__ = ("tags",)
    TAGS_FIELD_NUMBER: _ClassVar[int]
    tags: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, tags: _Optional[_Iterable[str]] = ...) -> None: ...

class WakeupCommand(_message.Message):
    __slots__ = ("tags",)
    TAGS_FIELD_NUMBER: _ClassVar[int]
    tags: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, tags: _Optional[_Iterable[str]] = ...) -> None: ...

class UpdateWeightsCommand(_message.Message):
    __slots__ = ("weights", "finalize")
    class WeightsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    WEIGHTS_FIELD_NUMBER: _ClassVar[int]
    FINALIZE_FIELD_NUMBER: _ClassVar[int]
    weights: _containers.ScalarMap[str, str]
    finalize: bool
    def __init__(self, weights: _Optional[_Mapping[str, str]] = ..., finalize: bool = ...) -> None: ...

class ResetPrefixCacheCommand(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class TruncateKvEntry(_message.Message):
    __slots__ = ("prefix_tokens", "num_tokens_to_keep")
    PREFIX_TOKENS_FIELD_NUMBER: _ClassVar[int]
    NUM_TOKENS_TO_KEEP_FIELD_NUMBER: _ClassVar[int]
    prefix_tokens: _containers.RepeatedScalarFieldContainer[int]
    num_tokens_to_keep: int
    def __init__(self, prefix_tokens: _Optional[_Iterable[int]] = ..., num_tokens_to_keep: _Optional[int] = ...) -> None: ...

class TruncateKvCommand(_message.Message):
    __slots__ = ("entries",)
    ENTRIES_FIELD_NUMBER: _ClassVar[int]
    entries: _containers.RepeatedCompositeFieldContainer[TruncateKvEntry]
    def __init__(self, entries: _Optional[_Iterable[_Union[TruncateKvEntry, _Mapping]]] = ...) -> None: ...

class GetMemoryStatusCommand(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class RuntimeMemoryStatusInfo(_message.Message):
    __slots__ = ("state", "parked_tags")
    STATE_FIELD_NUMBER: _ClassVar[int]
    PARKED_TAGS_FIELD_NUMBER: _ClassVar[int]
    state: RuntimeMemoryState
    parked_tags: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, state: _Optional[_Union[RuntimeMemoryState, str]] = ..., parked_tags: _Optional[_Iterable[str]] = ...) -> None: ...

class AdminRequest(_message.Message):
    __slots__ = ("start_profile", "stop_profile", "sleep", "wakeup", "update_weights", "reset_prefix_cache", "truncate_kv", "get_memory_status")
    START_PROFILE_FIELD_NUMBER: _ClassVar[int]
    STOP_PROFILE_FIELD_NUMBER: _ClassVar[int]
    SLEEP_FIELD_NUMBER: _ClassVar[int]
    WAKEUP_FIELD_NUMBER: _ClassVar[int]
    UPDATE_WEIGHTS_FIELD_NUMBER: _ClassVar[int]
    RESET_PREFIX_CACHE_FIELD_NUMBER: _ClassVar[int]
    TRUNCATE_KV_FIELD_NUMBER: _ClassVar[int]
    GET_MEMORY_STATUS_FIELD_NUMBER: _ClassVar[int]
    start_profile: StartProfileCommand
    stop_profile: StopProfileCommand
    sleep: SleepCommand
    wakeup: WakeupCommand
    update_weights: UpdateWeightsCommand
    reset_prefix_cache: ResetPrefixCacheCommand
    truncate_kv: TruncateKvCommand
    get_memory_status: GetMemoryStatusCommand
    def __init__(self, start_profile: _Optional[_Union[StartProfileCommand, _Mapping]] = ..., stop_profile: _Optional[_Union[StopProfileCommand, _Mapping]] = ..., sleep: _Optional[_Union[SleepCommand, _Mapping]] = ..., wakeup: _Optional[_Union[WakeupCommand, _Mapping]] = ..., update_weights: _Optional[_Union[UpdateWeightsCommand, _Mapping]] = ..., reset_prefix_cache: _Optional[_Union[ResetPrefixCacheCommand, _Mapping]] = ..., truncate_kv: _Optional[_Union[TruncateKvCommand, _Mapping]] = ..., get_memory_status: _Optional[_Union[GetMemoryStatusCommand, _Mapping]] = ...) -> None: ...

class AdminResponse(_message.Message):
    __slots__ = ("message", "memory_status")
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    MEMORY_STATUS_FIELD_NUMBER: _ClassVar[int]
    message: str
    memory_status: RuntimeMemoryStatusInfo
    def __init__(self, message: _Optional[str] = ..., memory_status: _Optional[_Union[RuntimeMemoryStatusInfo, _Mapping]] = ...) -> None: ...

class FetchBlobRequest(_message.Message):
    __slots__ = ("session_id", "blob_id", "offset", "length")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    BLOB_ID_FIELD_NUMBER: _ClassVar[int]
    OFFSET_FIELD_NUMBER: _ClassVar[int]
    LENGTH_FIELD_NUMBER: _ClassVar[int]
    session_id: int
    blob_id: int
    offset: int
    length: int
    def __init__(self, session_id: _Optional[int] = ..., blob_id: _Optional[int] = ..., offset: _Optional[int] = ..., length: _Optional[int] = ...) -> None: ...

class BlobChunk(_message.Message):
    __slots__ = ("data", "offset", "eof", "digest")
    DATA_FIELD_NUMBER: _ClassVar[int]
    OFFSET_FIELD_NUMBER: _ClassVar[int]
    EOF_FIELD_NUMBER: _ClassVar[int]
    DIGEST_FIELD_NUMBER: _ClassVar[int]
    data: bytes
    offset: int
    eof: bool
    digest: bytes
    def __init__(self, data: _Optional[bytes] = ..., offset: _Optional[int] = ..., eof: bool = ..., digest: _Optional[bytes] = ...) -> None: ...

class UploadBlobHeader(_message.Message):
    __slots__ = ("session_id", "total_size", "digest")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    TOTAL_SIZE_FIELD_NUMBER: _ClassVar[int]
    DIGEST_FIELD_NUMBER: _ClassVar[int]
    session_id: int
    total_size: int
    digest: bytes
    def __init__(self, session_id: _Optional[int] = ..., total_size: _Optional[int] = ..., digest: _Optional[bytes] = ...) -> None: ...

class UploadBlobRequest(_message.Message):
    __slots__ = ("header", "chunk")
    HEADER_FIELD_NUMBER: _ClassVar[int]
    CHUNK_FIELD_NUMBER: _ClassVar[int]
    header: UploadBlobHeader
    chunk: bytes
    def __init__(self, header: _Optional[_Union[UploadBlobHeader, _Mapping]] = ..., chunk: _Optional[bytes] = ...) -> None: ...

class UploadBlobResponse(_message.Message):
    __slots__ = ("blob",)
    BLOB_FIELD_NUMBER: _ClassVar[int]
    blob: _common_pb2.BlobLocation
    def __init__(self, blob: _Optional[_Union[_common_pb2.BlobLocation, _Mapping]] = ...) -> None: ...

class ReleaseBlobsRequest(_message.Message):
    __slots__ = ("session_id", "blob_ids", "handles")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    BLOB_IDS_FIELD_NUMBER: _ClassVar[int]
    HANDLES_FIELD_NUMBER: _ClassVar[int]
    session_id: int
    blob_ids: _containers.RepeatedScalarFieldContainer[int]
    handles: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, session_id: _Optional[int] = ..., blob_ids: _Optional[_Iterable[int]] = ..., handles: _Optional[_Iterable[int]] = ...) -> None: ...

class ReleaseBlobsResponse(_message.Message):
    __slots__ = ("released_count",)
    RELEASED_COUNT_FIELD_NUMBER: _ClassVar[int]
    released_count: int
    def __init__(self, released_count: _Optional[int] = ...) -> None: ...
