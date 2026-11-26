# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from . import common_pb2 as _common_pb2
from . import disagg_pb2 as _disagg_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class MultimodalMode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    MULTIMODAL_MODE_NONE: _ClassVar[MultimodalMode]
    MULTIMODAL_MODE_MEDIA: _ClassVar[MultimodalMode]
    MULTIMODAL_MODE_PREPROCESSED: _ClassVar[MultimodalMode]

class LogprobsMode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    LOGPROBS_MODE_UNSPECIFIED: _ClassVar[LogprobsMode]
    LOGPROBS_MODE_RAW: _ClassVar[LogprobsMode]
    LOGPROBS_MODE_PROCESSED: _ClassVar[LogprobsMode]

class KvTransferMode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    KV_TRANSFER_MODE_DRAM: _ClassVar[KvTransferMode]
    KV_TRANSFER_MODE_GDS: _ClassVar[KvTransferMode]
    KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK: _ClassVar[KvTransferMode]
MULTIMODAL_MODE_NONE: MultimodalMode
MULTIMODAL_MODE_MEDIA: MultimodalMode
MULTIMODAL_MODE_PREPROCESSED: MultimodalMode
LOGPROBS_MODE_UNSPECIFIED: LogprobsMode
LOGPROBS_MODE_RAW: LogprobsMode
LOGPROBS_MODE_PROCESSED: LogprobsMode
KV_TRANSFER_MODE_DRAM: KvTransferMode
KV_TRANSFER_MODE_GDS: KvTransferMode
KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK: KvTransferMode

class Request(_message.Message):
    __slots__ = ("handle", "request_id", "prompt_tokens", "encoder_input_tokens", "phase", "streaming", "queue_age_us", "mm", "sampling", "stop", "output", "thinking_budget", "logits_processors", "guided", "lora", "sched", "kv", "trace", "disagg")
    HANDLE_FIELD_NUMBER: _ClassVar[int]
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    PROMPT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    ENCODER_INPUT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    PHASE_FIELD_NUMBER: _ClassVar[int]
    STREAMING_FIELD_NUMBER: _ClassVar[int]
    QUEUE_AGE_US_FIELD_NUMBER: _ClassVar[int]
    MM_FIELD_NUMBER: _ClassVar[int]
    SAMPLING_FIELD_NUMBER: _ClassVar[int]
    STOP_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_FIELD_NUMBER: _ClassVar[int]
    THINKING_BUDGET_FIELD_NUMBER: _ClassVar[int]
    LOGITS_PROCESSORS_FIELD_NUMBER: _ClassVar[int]
    GUIDED_FIELD_NUMBER: _ClassVar[int]
    LORA_FIELD_NUMBER: _ClassVar[int]
    SCHED_FIELD_NUMBER: _ClassVar[int]
    KV_FIELD_NUMBER: _ClassVar[int]
    TRACE_FIELD_NUMBER: _ClassVar[int]
    DISAGG_FIELD_NUMBER: _ClassVar[int]
    handle: int
    request_id: str
    prompt_tokens: _containers.RepeatedScalarFieldContainer[int]
    encoder_input_tokens: _containers.RepeatedScalarFieldContainer[int]
    phase: _common_pb2.Phase
    streaming: bool
    queue_age_us: int
    mm: MultimodalInput
    sampling: SamplingParams
    stop: StopParams
    output: OutputOptions
    thinking_budget: ThinkingBudget
    logits_processors: _containers.RepeatedScalarFieldContainer[str]
    guided: GuidedDecoding
    lora: LoraRef
    sched: SchedulingParams
    kv: KvParams
    trace: TraceContext
    disagg: DisaggParams
    def __init__(self, handle: _Optional[int] = ..., request_id: _Optional[str] = ..., prompt_tokens: _Optional[_Iterable[int]] = ..., encoder_input_tokens: _Optional[_Iterable[int]] = ..., phase: _Optional[_Union[_common_pb2.Phase, str]] = ..., streaming: bool = ..., queue_age_us: _Optional[int] = ..., mm: _Optional[_Union[MultimodalInput, _Mapping]] = ..., sampling: _Optional[_Union[SamplingParams, _Mapping]] = ..., stop: _Optional[_Union[StopParams, _Mapping]] = ..., output: _Optional[_Union[OutputOptions, _Mapping]] = ..., thinking_budget: _Optional[_Union[ThinkingBudget, _Mapping]] = ..., logits_processors: _Optional[_Iterable[str]] = ..., guided: _Optional[_Union[GuidedDecoding, _Mapping]] = ..., lora: _Optional[_Union[LoraRef, _Mapping]] = ..., sched: _Optional[_Union[SchedulingParams, _Mapping]] = ..., kv: _Optional[_Union[KvParams, _Mapping]] = ..., trace: _Optional[_Union[TraceContext, _Mapping]] = ..., disagg: _Optional[_Union[DisaggParams, _Mapping]] = ...) -> None: ...

class MediaItem(_message.Message):
    __slots__ = ("modality", "url", "data", "blob", "mime_type", "uuid", "placeholder_index")
    MODALITY_FIELD_NUMBER: _ClassVar[int]
    URL_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    BLOB_FIELD_NUMBER: _ClassVar[int]
    MIME_TYPE_FIELD_NUMBER: _ClassVar[int]
    UUID_FIELD_NUMBER: _ClassVar[int]
    PLACEHOLDER_INDEX_FIELD_NUMBER: _ClassVar[int]
    modality: _common_pb2.Modality
    url: str
    data: bytes
    blob: _common_pb2.BlobLocation
    mime_type: str
    uuid: str
    placeholder_index: int
    def __init__(self, modality: _Optional[_Union[_common_pb2.Modality, str]] = ..., url: _Optional[str] = ..., data: _Optional[bytes] = ..., blob: _Optional[_Union[_common_pb2.BlobLocation, _Mapping]] = ..., mime_type: _Optional[str] = ..., uuid: _Optional[str] = ..., placeholder_index: _Optional[int] = ...) -> None: ...

class MultimodalItem(_message.Message):
    __slots__ = ("hash", "uuid", "position", "length", "run_positions", "run_lengths")
    HASH_FIELD_NUMBER: _ClassVar[int]
    UUID_FIELD_NUMBER: _ClassVar[int]
    POSITION_FIELD_NUMBER: _ClassVar[int]
    LENGTH_FIELD_NUMBER: _ClassVar[int]
    RUN_POSITIONS_FIELD_NUMBER: _ClassVar[int]
    RUN_LENGTHS_FIELD_NUMBER: _ClassVar[int]
    hash: bytes
    uuid: str
    position: int
    length: int
    run_positions: _containers.RepeatedScalarFieldContainer[int]
    run_lengths: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, hash: _Optional[bytes] = ..., uuid: _Optional[str] = ..., position: _Optional[int] = ..., length: _Optional[int] = ..., run_positions: _Optional[_Iterable[int]] = ..., run_lengths: _Optional[_Iterable[int]] = ...) -> None: ...

class ModelInput(_message.Message):
    __slots__ = ("path", "tensor", "i64_list", "f64_list")
    PATH_FIELD_NUMBER: _ClassVar[int]
    TENSOR_FIELD_NUMBER: _ClassVar[int]
    I64_LIST_FIELD_NUMBER: _ClassVar[int]
    F64_LIST_FIELD_NUMBER: _ClassVar[int]
    path: str
    tensor: _common_pb2.TensorRef
    i64_list: _common_pb2.I64List
    f64_list: _common_pb2.F64List
    def __init__(self, path: _Optional[str] = ..., tensor: _Optional[_Union[_common_pb2.TensorRef, _Mapping]] = ..., i64_list: _Optional[_Union[_common_pb2.I64List, _Mapping]] = ..., f64_list: _Optional[_Union[_common_pb2.F64List, _Mapping]] = ...) -> None: ...

class PrecomputedEmbedding(_message.Message):
    __slots__ = ("item_index", "tensor")
    ITEM_INDEX_FIELD_NUMBER: _ClassVar[int]
    TENSOR_FIELD_NUMBER: _ClassVar[int]
    item_index: int
    tensor: _common_pb2.TensorRef
    def __init__(self, item_index: _Optional[int] = ..., tensor: _Optional[_Union[_common_pb2.TensorRef, _Mapping]] = ...) -> None: ...

class MultimodalItemRef(_message.Message):
    __slots__ = ("modality", "index")
    MODALITY_FIELD_NUMBER: _ClassVar[int]
    INDEX_FIELD_NUMBER: _ClassVar[int]
    modality: str
    index: int
    def __init__(self, modality: _Optional[str] = ..., index: _Optional[int] = ...) -> None: ...

class MultimodalPartition(_message.Message):
    __slots__ = ("modality", "field", "item_axis", "item_lengths")
    MODALITY_FIELD_NUMBER: _ClassVar[int]
    FIELD_FIELD_NUMBER: _ClassVar[int]
    ITEM_AXIS_FIELD_NUMBER: _ClassVar[int]
    ITEM_LENGTHS_FIELD_NUMBER: _ClassVar[int]
    modality: str
    field: str
    item_axis: int
    item_lengths: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, modality: _Optional[str] = ..., field: _Optional[str] = ..., item_axis: _Optional[int] = ..., item_lengths: _Optional[_Iterable[int]] = ...) -> None: ...

class MultimodalItemMetadata(_message.Message):
    __slots__ = ("item_refs", "encoder_token_lengths", "output_embedding_lengths", "partitions")
    ITEM_REFS_FIELD_NUMBER: _ClassVar[int]
    ENCODER_TOKEN_LENGTHS_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_EMBEDDING_LENGTHS_FIELD_NUMBER: _ClassVar[int]
    PARTITIONS_FIELD_NUMBER: _ClassVar[int]
    item_refs: _containers.RepeatedCompositeFieldContainer[MultimodalItemRef]
    encoder_token_lengths: _common_pb2.U32List
    output_embedding_lengths: _common_pb2.U32List
    partitions: _containers.RepeatedCompositeFieldContainer[MultimodalPartition]
    def __init__(self, item_refs: _Optional[_Iterable[_Union[MultimodalItemRef, _Mapping]]] = ..., encoder_token_lengths: _Optional[_Union[_common_pb2.U32List, _Mapping]] = ..., output_embedding_lengths: _Optional[_Union[_common_pb2.U32List, _Mapping]] = ..., partitions: _Optional[_Iterable[_Union[MultimodalPartition, _Mapping]]] = ...) -> None: ...

class MultimodalInput(_message.Message):
    __slots__ = ("mode", "media", "io_options", "processor_options", "items", "model_inputs", "embeddings", "item_metadata")
    MODE_FIELD_NUMBER: _ClassVar[int]
    MEDIA_FIELD_NUMBER: _ClassVar[int]
    IO_OPTIONS_FIELD_NUMBER: _ClassVar[int]
    PROCESSOR_OPTIONS_FIELD_NUMBER: _ClassVar[int]
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    MODEL_INPUTS_FIELD_NUMBER: _ClassVar[int]
    EMBEDDINGS_FIELD_NUMBER: _ClassVar[int]
    ITEM_METADATA_FIELD_NUMBER: _ClassVar[int]
    mode: MultimodalMode
    media: _containers.RepeatedCompositeFieldContainer[MediaItem]
    io_options: _common_pb2.TypedExtension
    processor_options: _common_pb2.TypedExtension
    items: _containers.RepeatedCompositeFieldContainer[MultimodalItem]
    model_inputs: _containers.RepeatedCompositeFieldContainer[ModelInput]
    embeddings: _containers.RepeatedCompositeFieldContainer[PrecomputedEmbedding]
    item_metadata: MultimodalItemMetadata
    def __init__(self, mode: _Optional[_Union[MultimodalMode, str]] = ..., media: _Optional[_Iterable[_Union[MediaItem, _Mapping]]] = ..., io_options: _Optional[_Union[_common_pb2.TypedExtension, _Mapping]] = ..., processor_options: _Optional[_Union[_common_pb2.TypedExtension, _Mapping]] = ..., items: _Optional[_Iterable[_Union[MultimodalItem, _Mapping]]] = ..., model_inputs: _Optional[_Iterable[_Union[ModelInput, _Mapping]]] = ..., embeddings: _Optional[_Iterable[_Union[PrecomputedEmbedding, _Mapping]]] = ..., item_metadata: _Optional[_Union[MultimodalItemMetadata, _Mapping]] = ...) -> None: ...

class LogitBias(_message.Message):
    __slots__ = ("token_id", "bias")
    TOKEN_ID_FIELD_NUMBER: _ClassVar[int]
    BIAS_FIELD_NUMBER: _ClassVar[int]
    token_id: int
    bias: float
    def __init__(self, token_id: _Optional[int] = ..., bias: _Optional[float] = ...) -> None: ...

class SamplingParams(_message.Message):
    __slots__ = ("num_sequences", "beam_width", "num_return_beams", "beam_width_array", "temperature", "top_k", "top_p", "top_p_decay", "top_p_min", "top_p_reset_ids", "min_p", "seed", "repetition_penalty", "presence_penalty", "frequency_penalty", "prompt_ignore_length", "no_repeat_ngram_size", "length_penalty", "early_stopping", "beam_search_diversity_rate", "logit_bias", "logprobs_mode")
    NUM_SEQUENCES_FIELD_NUMBER: _ClassVar[int]
    BEAM_WIDTH_FIELD_NUMBER: _ClassVar[int]
    NUM_RETURN_BEAMS_FIELD_NUMBER: _ClassVar[int]
    BEAM_WIDTH_ARRAY_FIELD_NUMBER: _ClassVar[int]
    TEMPERATURE_FIELD_NUMBER: _ClassVar[int]
    TOP_K_FIELD_NUMBER: _ClassVar[int]
    TOP_P_FIELD_NUMBER: _ClassVar[int]
    TOP_P_DECAY_FIELD_NUMBER: _ClassVar[int]
    TOP_P_MIN_FIELD_NUMBER: _ClassVar[int]
    TOP_P_RESET_IDS_FIELD_NUMBER: _ClassVar[int]
    MIN_P_FIELD_NUMBER: _ClassVar[int]
    SEED_FIELD_NUMBER: _ClassVar[int]
    REPETITION_PENALTY_FIELD_NUMBER: _ClassVar[int]
    PRESENCE_PENALTY_FIELD_NUMBER: _ClassVar[int]
    FREQUENCY_PENALTY_FIELD_NUMBER: _ClassVar[int]
    PROMPT_IGNORE_LENGTH_FIELD_NUMBER: _ClassVar[int]
    NO_REPEAT_NGRAM_SIZE_FIELD_NUMBER: _ClassVar[int]
    LENGTH_PENALTY_FIELD_NUMBER: _ClassVar[int]
    EARLY_STOPPING_FIELD_NUMBER: _ClassVar[int]
    BEAM_SEARCH_DIVERSITY_RATE_FIELD_NUMBER: _ClassVar[int]
    LOGIT_BIAS_FIELD_NUMBER: _ClassVar[int]
    LOGPROBS_MODE_FIELD_NUMBER: _ClassVar[int]
    num_sequences: int
    beam_width: int
    num_return_beams: int
    beam_width_array: _containers.RepeatedScalarFieldContainer[int]
    temperature: float
    top_k: int
    top_p: float
    top_p_decay: float
    top_p_min: float
    top_p_reset_ids: int
    min_p: float
    seed: int
    repetition_penalty: float
    presence_penalty: float
    frequency_penalty: float
    prompt_ignore_length: int
    no_repeat_ngram_size: int
    length_penalty: float
    early_stopping: int
    beam_search_diversity_rate: float
    logit_bias: _containers.RepeatedCompositeFieldContainer[LogitBias]
    logprobs_mode: LogprobsMode
    def __init__(self, num_sequences: _Optional[int] = ..., beam_width: _Optional[int] = ..., num_return_beams: _Optional[int] = ..., beam_width_array: _Optional[_Iterable[int]] = ..., temperature: _Optional[float] = ..., top_k: _Optional[int] = ..., top_p: _Optional[float] = ..., top_p_decay: _Optional[float] = ..., top_p_min: _Optional[float] = ..., top_p_reset_ids: _Optional[int] = ..., min_p: _Optional[float] = ..., seed: _Optional[int] = ..., repetition_penalty: _Optional[float] = ..., presence_penalty: _Optional[float] = ..., frequency_penalty: _Optional[float] = ..., prompt_ignore_length: _Optional[int] = ..., no_repeat_ngram_size: _Optional[int] = ..., length_penalty: _Optional[float] = ..., early_stopping: _Optional[int] = ..., beam_search_diversity_rate: _Optional[float] = ..., logit_bias: _Optional[_Iterable[_Union[LogitBias, _Mapping]]] = ..., logprobs_mode: _Optional[_Union[LogprobsMode, str]] = ...) -> None: ...

class StopParams(_message.Message):
    __slots__ = ("max_tokens", "min_tokens", "end_id", "pad_id", "ignore_eos", "sequences", "bad_sequences")
    MAX_TOKENS_FIELD_NUMBER: _ClassVar[int]
    MIN_TOKENS_FIELD_NUMBER: _ClassVar[int]
    END_ID_FIELD_NUMBER: _ClassVar[int]
    PAD_ID_FIELD_NUMBER: _ClassVar[int]
    IGNORE_EOS_FIELD_NUMBER: _ClassVar[int]
    SEQUENCES_FIELD_NUMBER: _ClassVar[int]
    BAD_SEQUENCES_FIELD_NUMBER: _ClassVar[int]
    max_tokens: int
    min_tokens: int
    end_id: int
    pad_id: int
    ignore_eos: bool
    sequences: _containers.RepeatedCompositeFieldContainer[_common_pb2.TokenSeq]
    bad_sequences: _containers.RepeatedCompositeFieldContainer[_common_pb2.TokenSeq]
    def __init__(self, max_tokens: _Optional[int] = ..., min_tokens: _Optional[int] = ..., end_id: _Optional[int] = ..., pad_id: _Optional[int] = ..., ignore_eos: bool = ..., sequences: _Optional[_Iterable[_Union[_common_pb2.TokenSeq, _Mapping]]] = ..., bad_sequences: _Optional[_Iterable[_Union[_common_pb2.TokenSeq, _Mapping]]] = ...) -> None: ...

class TensorOutputRequest(_message.Message):
    __slots__ = ("context_logits", "generation_logits", "encoder_output", "routed_experts", "additional_context", "additional_generation")
    CONTEXT_LOGITS_FIELD_NUMBER: _ClassVar[int]
    GENERATION_LOGITS_FIELD_NUMBER: _ClassVar[int]
    ENCODER_OUTPUT_FIELD_NUMBER: _ClassVar[int]
    ROUTED_EXPERTS_FIELD_NUMBER: _ClassVar[int]
    ADDITIONAL_CONTEXT_FIELD_NUMBER: _ClassVar[int]
    ADDITIONAL_GENERATION_FIELD_NUMBER: _ClassVar[int]
    context_logits: bool
    generation_logits: bool
    encoder_output: bool
    routed_experts: bool
    additional_context: _containers.RepeatedScalarFieldContainer[str]
    additional_generation: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, context_logits: bool = ..., generation_logits: bool = ..., encoder_output: bool = ..., routed_experts: bool = ..., additional_context: _Optional[_Iterable[str]] = ..., additional_generation: _Optional[_Iterable[str]] = ...) -> None: ...

class MetricsRequest(_message.Message):
    __slots__ = ("perf", "time_breakdown", "decoding_stats")
    PERF_FIELD_NUMBER: _ClassVar[int]
    TIME_BREAKDOWN_FIELD_NUMBER: _ClassVar[int]
    DECODING_STATS_FIELD_NUMBER: _ClassVar[int]
    perf: bool
    time_breakdown: bool
    decoding_stats: bool
    def __init__(self, perf: bool = ..., time_breakdown: bool = ..., decoding_stats: bool = ...) -> None: ...

class OutputOptions(_message.Message):
    __slots__ = ("logprobs", "logprob_rank", "prompt_logprobs", "tensors", "metrics", "return_expanded_prompt")
    LOGPROBS_FIELD_NUMBER: _ClassVar[int]
    LOGPROB_RANK_FIELD_NUMBER: _ClassVar[int]
    PROMPT_LOGPROBS_FIELD_NUMBER: _ClassVar[int]
    TENSORS_FIELD_NUMBER: _ClassVar[int]
    METRICS_FIELD_NUMBER: _ClassVar[int]
    RETURN_EXPANDED_PROMPT_FIELD_NUMBER: _ClassVar[int]
    logprobs: int
    logprob_rank: bool
    prompt_logprobs: int
    tensors: TensorOutputRequest
    metrics: MetricsRequest
    return_expanded_prompt: bool
    def __init__(self, logprobs: _Optional[int] = ..., logprob_rank: bool = ..., prompt_logprobs: _Optional[int] = ..., tensors: _Optional[_Union[TensorOutputRequest, _Mapping]] = ..., metrics: _Optional[_Union[MetricsRequest, _Mapping]] = ..., return_expanded_prompt: bool = ...) -> None: ...

class ThinkingBudget(_message.Message):
    __slots__ = ("budget", "start_tokens", "end_tokens")
    BUDGET_FIELD_NUMBER: _ClassVar[int]
    START_TOKENS_FIELD_NUMBER: _ClassVar[int]
    END_TOKENS_FIELD_NUMBER: _ClassVar[int]
    budget: int
    start_tokens: _containers.RepeatedScalarFieldContainer[int]
    end_tokens: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, budget: _Optional[int] = ..., start_tokens: _Optional[_Iterable[int]] = ..., end_tokens: _Optional[_Iterable[int]] = ...) -> None: ...

class ChoiceList(_message.Message):
    __slots__ = ("choices",)
    CHOICES_FIELD_NUMBER: _ClassVar[int]
    choices: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, choices: _Optional[_Iterable[str]] = ...) -> None: ...

class GuidedDecoding(_message.Message):
    __slots__ = ("json_schema", "json_object", "regex", "ebnf_grammar", "structural_tag", "choice")
    JSON_SCHEMA_FIELD_NUMBER: _ClassVar[int]
    JSON_OBJECT_FIELD_NUMBER: _ClassVar[int]
    REGEX_FIELD_NUMBER: _ClassVar[int]
    EBNF_GRAMMAR_FIELD_NUMBER: _ClassVar[int]
    STRUCTURAL_TAG_FIELD_NUMBER: _ClassVar[int]
    CHOICE_FIELD_NUMBER: _ClassVar[int]
    json_schema: str
    json_object: bool
    regex: str
    ebnf_grammar: str
    structural_tag: str
    choice: ChoiceList
    def __init__(self, json_schema: _Optional[str] = ..., json_object: bool = ..., regex: _Optional[str] = ..., ebnf_grammar: _Optional[str] = ..., structural_tag: _Optional[str] = ..., choice: _Optional[_Union[ChoiceList, _Mapping]] = ...) -> None: ...

class LoraRef(_message.Message):
    __slots__ = ("adapter_id", "name", "path", "format")
    ADAPTER_ID_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    PATH_FIELD_NUMBER: _ClassVar[int]
    FORMAT_FIELD_NUMBER: _ClassVar[int]
    adapter_id: int
    name: str
    path: str
    format: _common_pb2.LoraFormat
    def __init__(self, adapter_id: _Optional[int] = ..., name: _Optional[str] = ..., path: _Optional[str] = ..., format: _Optional[_Union[_common_pb2.LoraFormat, str]] = ...) -> None: ...

class AgentHierarchyNode(_message.Message):
    __slots__ = ("agent_type", "node_id")
    AGENT_TYPE_FIELD_NUMBER: _ClassVar[int]
    NODE_ID_FIELD_NUMBER: _ClassVar[int]
    agent_type: str
    node_id: int
    def __init__(self, agent_type: _Optional[str] = ..., node_id: _Optional[int] = ...) -> None: ...

class SchedulingParams(_message.Message):
    __slots__ = ("priority", "attention_dp_rank", "attention_dp_relax", "agent_hierarchy", "subagent_affinity_id", "conversation_id")
    PRIORITY_FIELD_NUMBER: _ClassVar[int]
    ATTENTION_DP_RANK_FIELD_NUMBER: _ClassVar[int]
    ATTENTION_DP_RELAX_FIELD_NUMBER: _ClassVar[int]
    AGENT_HIERARCHY_FIELD_NUMBER: _ClassVar[int]
    SUBAGENT_AFFINITY_ID_FIELD_NUMBER: _ClassVar[int]
    CONVERSATION_ID_FIELD_NUMBER: _ClassVar[int]
    priority: float
    attention_dp_rank: int
    attention_dp_relax: bool
    agent_hierarchy: _containers.RepeatedCompositeFieldContainer[AgentHierarchyNode]
    subagent_affinity_id: str
    conversation_id: str
    def __init__(self, priority: _Optional[float] = ..., attention_dp_rank: _Optional[int] = ..., attention_dp_relax: bool = ..., agent_hierarchy: _Optional[_Iterable[_Union[AgentHierarchyNode, _Mapping]]] = ..., subagent_affinity_id: _Optional[str] = ..., conversation_id: _Optional[str] = ...) -> None: ...

class TokenRangeRetention(_message.Message):
    __slots__ = ("token_start", "token_end", "priority", "duration_ms")
    TOKEN_START_FIELD_NUMBER: _ClassVar[int]
    TOKEN_END_FIELD_NUMBER: _ClassVar[int]
    PRIORITY_FIELD_NUMBER: _ClassVar[int]
    DURATION_MS_FIELD_NUMBER: _ClassVar[int]
    token_start: int
    token_end: int
    priority: int
    duration_ms: int
    def __init__(self, token_start: _Optional[int] = ..., token_end: _Optional[int] = ..., priority: _Optional[int] = ..., duration_ms: _Optional[int] = ...) -> None: ...

class KvRetention(_message.Message):
    __slots__ = ("ranges", "decode_priority", "decode_duration_ms", "transfer_mode", "directory")
    RANGES_FIELD_NUMBER: _ClassVar[int]
    DECODE_PRIORITY_FIELD_NUMBER: _ClassVar[int]
    DECODE_DURATION_MS_FIELD_NUMBER: _ClassVar[int]
    TRANSFER_MODE_FIELD_NUMBER: _ClassVar[int]
    DIRECTORY_FIELD_NUMBER: _ClassVar[int]
    ranges: _containers.RepeatedCompositeFieldContainer[TokenRangeRetention]
    decode_priority: int
    decode_duration_ms: int
    transfer_mode: KvTransferMode
    directory: str
    def __init__(self, ranges: _Optional[_Iterable[_Union[TokenRangeRetention, _Mapping]]] = ..., decode_priority: _Optional[int] = ..., decode_duration_ms: _Optional[int] = ..., transfer_mode: _Optional[_Union[KvTransferMode, str]] = ..., directory: _Optional[str] = ...) -> None: ...

class KvHintAction(_message.Message):
    __slots__ = ("action_id", "action_type", "action_version", "payload", "unknown_fields")
    ACTION_ID_FIELD_NUMBER: _ClassVar[int]
    ACTION_TYPE_FIELD_NUMBER: _ClassVar[int]
    ACTION_VERSION_FIELD_NUMBER: _ClassVar[int]
    PAYLOAD_FIELD_NUMBER: _ClassVar[int]
    UNKNOWN_FIELDS_FIELD_NUMBER: _ClassVar[int]
    action_id: str
    action_type: str
    action_version: str
    payload: bytes
    unknown_fields: bytes
    def __init__(self, action_id: _Optional[str] = ..., action_type: _Optional[str] = ..., action_version: _Optional[str] = ..., payload: _Optional[bytes] = ..., unknown_fields: _Optional[bytes] = ...) -> None: ...

class KvHints(_message.Message):
    __slots__ = ("protocol_version", "message_id", "actions", "unknown_fields")
    PROTOCOL_VERSION_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_ID_FIELD_NUMBER: _ClassVar[int]
    ACTIONS_FIELD_NUMBER: _ClassVar[int]
    UNKNOWN_FIELDS_FIELD_NUMBER: _ClassVar[int]
    protocol_version: str
    message_id: str
    actions: _containers.RepeatedCompositeFieldContainer[KvHintAction]
    unknown_fields: bytes
    def __init__(self, protocol_version: _Optional[str] = ..., message_id: _Optional[str] = ..., actions: _Optional[_Iterable[_Union[KvHintAction, _Mapping]]] = ..., unknown_fields: _Optional[bytes] = ...) -> None: ...

class KvParams(_message.Message):
    __slots__ = ("cache_salt", "retention", "hints")
    CACHE_SALT_FIELD_NUMBER: _ClassVar[int]
    RETENTION_FIELD_NUMBER: _ClassVar[int]
    HINTS_FIELD_NUMBER: _ClassVar[int]
    cache_salt: str
    retention: KvRetention
    hints: KvHints
    def __init__(self, cache_salt: _Optional[str] = ..., retention: _Optional[_Union[KvRetention, _Mapping]] = ..., hints: _Optional[_Union[KvHints, _Mapping]] = ...) -> None: ...

class TraceContext(_message.Message):
    __slots__ = ("traceparent", "tracestate")
    TRACEPARENT_FIELD_NUMBER: _ClassVar[int]
    TRACESTATE_FIELD_NUMBER: _ClassVar[int]
    traceparent: str
    tracestate: str
    def __init__(self, traceparent: _Optional[str] = ..., tracestate: _Optional[str] = ...) -> None: ...

class DisaggParams(_message.Message):
    __slots__ = ("request_id", "schedule_style", "handoff", "prefill_usage")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    SCHEDULE_STYLE_FIELD_NUMBER: _ClassVar[int]
    HANDOFF_FIELD_NUMBER: _ClassVar[int]
    PREFILL_USAGE_FIELD_NUMBER: _ClassVar[int]
    request_id: int
    schedule_style: _common_pb2.ScheduleStyle
    handoff: _disagg_pb2.SignedHandoff
    prefill_usage: _common_pb2.PrefillUsage
    def __init__(self, request_id: _Optional[int] = ..., schedule_style: _Optional[_Union[_common_pb2.ScheduleStyle, str]] = ..., handoff: _Optional[_Union[_disagg_pb2.SignedHandoff, _Mapping]] = ..., prefill_usage: _Optional[_Union[_common_pb2.PrefillUsage, _Mapping]] = ...) -> None: ...
