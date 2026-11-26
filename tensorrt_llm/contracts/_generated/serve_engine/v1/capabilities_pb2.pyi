# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from . import common_pb2 as _common_pb2
from . import disagg_pb2 as _disagg_pb2
from . import request_pb2 as _request_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class ParamDomainKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    PARAM_DOMAIN_KIND_UNSUPPORTED: _ClassVar[ParamDomainKind]
    PARAM_DOMAIN_KIND_ANY: _ClassVar[ParamDomainKind]
    PARAM_DOMAIN_KIND_RANGE: _ClassVar[ParamDomainKind]
    PARAM_DOMAIN_KIND_VALUES: _ClassVar[ParamDomainKind]
    PARAM_DOMAIN_KIND_NO_EFFECT_ONLY: _ClassVar[ParamDomainKind]

class SeedScope(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    SEED_SCOPE_NONE: _ClassVar[SeedScope]
    SEED_SCOPE_BATCH_DEPENDENT: _ClassVar[SeedScope]
    SEED_SCOPE_PER_REQUEST: _ClassVar[SeedScope]

class PromptLogprobsCachedPrefixPolicy(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    PROMPT_LOGPROBS_CACHED_PREFIX_UNSPECIFIED: _ClassVar[PromptLogprobsCachedPrefixPolicy]
    PROMPT_LOGPROBS_CACHED_PREFIX_BYPASS_REUSE: _ClassVar[PromptLogprobsCachedPrefixPolicy]
    PROMPT_LOGPROBS_CACHED_PREFIX_PARTIAL: _ClassVar[PromptLogprobsCachedPrefixPolicy]

class AdditionalOutputAxis(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ADDITIONAL_OUTPUT_AXIS_UNSPECIFIED: _ClassVar[AdditionalOutputAxis]
    ADDITIONAL_OUTPUT_AXIS_CONTEXT: _ClassVar[AdditionalOutputAxis]
    ADDITIONAL_OUTPUT_AXIS_GENERATION: _ClassVar[AdditionalOutputAxis]

class GuidedDecodingKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    GUIDED_DECODING_KIND_UNSPECIFIED: _ClassVar[GuidedDecodingKind]
    GUIDED_DECODING_KIND_JSON_SCHEMA: _ClassVar[GuidedDecodingKind]
    GUIDED_DECODING_KIND_JSON_OBJECT: _ClassVar[GuidedDecodingKind]
    GUIDED_DECODING_KIND_REGEX: _ClassVar[GuidedDecodingKind]
    GUIDED_DECODING_KIND_EBNF_GRAMMAR: _ClassVar[GuidedDecodingKind]
    GUIDED_DECODING_KIND_STRUCTURAL_TAG: _ClassVar[GuidedDecodingKind]
    GUIDED_DECODING_KIND_CHOICE: _ClassVar[GuidedDecodingKind]

class MediaSourceKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    MEDIA_SOURCE_KIND_UNSPECIFIED: _ClassVar[MediaSourceKind]
    MEDIA_SOURCE_KIND_URL: _ClassVar[MediaSourceKind]
    MEDIA_SOURCE_KIND_DATA: _ClassVar[MediaSourceKind]
    MEDIA_SOURCE_KIND_BLOB: _ClassVar[MediaSourceKind]

class ModelInputValueKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    MODEL_INPUT_VALUE_KIND_UNSPECIFIED: _ClassVar[ModelInputValueKind]
    MODEL_INPUT_VALUE_KIND_TENSOR: _ClassVar[ModelInputValueKind]
    MODEL_INPUT_VALUE_KIND_I64_LIST: _ClassVar[ModelInputValueKind]
    MODEL_INPUT_VALUE_KIND_F64_LIST: _ClassVar[ModelInputValueKind]

class KvEventsMode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    KV_EVENTS_MODE_NONE: _ClassVar[KvEventsMode]
    KV_EVENTS_MODE_PUSH: _ClassVar[KvEventsMode]
    KV_EVENTS_MODE_PULL: _ClassVar[KvEventsMode]
    KV_EVENTS_MODE_BOTH: _ClassVar[KvEventsMode]

class IntegrityScheme(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    INTEGRITY_SCHEME_NONE: _ClassVar[IntegrityScheme]
    INTEGRITY_SCHEME_HMAC_SHA256: _ClassVar[IntegrityScheme]

class SpeculativeMode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    SPECULATIVE_MODE_NONE: _ClassVar[SpeculativeMode]
    SPECULATIVE_MODE_ONE_MODEL: _ClassVar[SpeculativeMode]
    SPECULATIVE_MODE_TWO_MODEL: _ClassVar[SpeculativeMode]
PARAM_DOMAIN_KIND_UNSUPPORTED: ParamDomainKind
PARAM_DOMAIN_KIND_ANY: ParamDomainKind
PARAM_DOMAIN_KIND_RANGE: ParamDomainKind
PARAM_DOMAIN_KIND_VALUES: ParamDomainKind
PARAM_DOMAIN_KIND_NO_EFFECT_ONLY: ParamDomainKind
SEED_SCOPE_NONE: SeedScope
SEED_SCOPE_BATCH_DEPENDENT: SeedScope
SEED_SCOPE_PER_REQUEST: SeedScope
PROMPT_LOGPROBS_CACHED_PREFIX_UNSPECIFIED: PromptLogprobsCachedPrefixPolicy
PROMPT_LOGPROBS_CACHED_PREFIX_BYPASS_REUSE: PromptLogprobsCachedPrefixPolicy
PROMPT_LOGPROBS_CACHED_PREFIX_PARTIAL: PromptLogprobsCachedPrefixPolicy
ADDITIONAL_OUTPUT_AXIS_UNSPECIFIED: AdditionalOutputAxis
ADDITIONAL_OUTPUT_AXIS_CONTEXT: AdditionalOutputAxis
ADDITIONAL_OUTPUT_AXIS_GENERATION: AdditionalOutputAxis
GUIDED_DECODING_KIND_UNSPECIFIED: GuidedDecodingKind
GUIDED_DECODING_KIND_JSON_SCHEMA: GuidedDecodingKind
GUIDED_DECODING_KIND_JSON_OBJECT: GuidedDecodingKind
GUIDED_DECODING_KIND_REGEX: GuidedDecodingKind
GUIDED_DECODING_KIND_EBNF_GRAMMAR: GuidedDecodingKind
GUIDED_DECODING_KIND_STRUCTURAL_TAG: GuidedDecodingKind
GUIDED_DECODING_KIND_CHOICE: GuidedDecodingKind
MEDIA_SOURCE_KIND_UNSPECIFIED: MediaSourceKind
MEDIA_SOURCE_KIND_URL: MediaSourceKind
MEDIA_SOURCE_KIND_DATA: MediaSourceKind
MEDIA_SOURCE_KIND_BLOB: MediaSourceKind
MODEL_INPUT_VALUE_KIND_UNSPECIFIED: ModelInputValueKind
MODEL_INPUT_VALUE_KIND_TENSOR: ModelInputValueKind
MODEL_INPUT_VALUE_KIND_I64_LIST: ModelInputValueKind
MODEL_INPUT_VALUE_KIND_F64_LIST: ModelInputValueKind
KV_EVENTS_MODE_NONE: KvEventsMode
KV_EVENTS_MODE_PUSH: KvEventsMode
KV_EVENTS_MODE_PULL: KvEventsMode
KV_EVENTS_MODE_BOTH: KvEventsMode
INTEGRITY_SCHEME_NONE: IntegrityScheme
INTEGRITY_SCHEME_HMAC_SHA256: IntegrityScheme
SPECULATIVE_MODE_NONE: SpeculativeMode
SPECULATIVE_MODE_ONE_MODEL: SpeculativeMode
SPECULATIVE_MODE_TWO_MODEL: SpeculativeMode

class FloatParamDomain(_message.Message):
    __slots__ = ("kind", "min_value", "max_value", "min_exclusive", "max_exclusive", "values", "default_value")
    KIND_FIELD_NUMBER: _ClassVar[int]
    MIN_VALUE_FIELD_NUMBER: _ClassVar[int]
    MAX_VALUE_FIELD_NUMBER: _ClassVar[int]
    MIN_EXCLUSIVE_FIELD_NUMBER: _ClassVar[int]
    MAX_EXCLUSIVE_FIELD_NUMBER: _ClassVar[int]
    VALUES_FIELD_NUMBER: _ClassVar[int]
    DEFAULT_VALUE_FIELD_NUMBER: _ClassVar[int]
    kind: ParamDomainKind
    min_value: float
    max_value: float
    min_exclusive: bool
    max_exclusive: bool
    values: _containers.RepeatedScalarFieldContainer[float]
    default_value: float
    def __init__(self, kind: _Optional[_Union[ParamDomainKind, str]] = ..., min_value: _Optional[float] = ..., max_value: _Optional[float] = ..., min_exclusive: bool = ..., max_exclusive: bool = ..., values: _Optional[_Iterable[float]] = ..., default_value: _Optional[float] = ...) -> None: ...

class Uint32ParamDomain(_message.Message):
    __slots__ = ("kind", "min_value", "max_value", "values", "default_value")
    KIND_FIELD_NUMBER: _ClassVar[int]
    MIN_VALUE_FIELD_NUMBER: _ClassVar[int]
    MAX_VALUE_FIELD_NUMBER: _ClassVar[int]
    VALUES_FIELD_NUMBER: _ClassVar[int]
    DEFAULT_VALUE_FIELD_NUMBER: _ClassVar[int]
    kind: ParamDomainKind
    min_value: int
    max_value: int
    values: _containers.RepeatedScalarFieldContainer[int]
    default_value: int
    def __init__(self, kind: _Optional[_Union[ParamDomainKind, str]] = ..., min_value: _Optional[int] = ..., max_value: _Optional[int] = ..., values: _Optional[_Iterable[int]] = ..., default_value: _Optional[int] = ...) -> None: ...

class Int32ParamDomain(_message.Message):
    __slots__ = ("kind", "min_value", "max_value", "values", "default_value")
    KIND_FIELD_NUMBER: _ClassVar[int]
    MIN_VALUE_FIELD_NUMBER: _ClassVar[int]
    MAX_VALUE_FIELD_NUMBER: _ClassVar[int]
    VALUES_FIELD_NUMBER: _ClassVar[int]
    DEFAULT_VALUE_FIELD_NUMBER: _ClassVar[int]
    kind: ParamDomainKind
    min_value: int
    max_value: int
    values: _containers.RepeatedScalarFieldContainer[int]
    default_value: int
    def __init__(self, kind: _Optional[_Union[ParamDomainKind, str]] = ..., min_value: _Optional[int] = ..., max_value: _Optional[int] = ..., values: _Optional[_Iterable[int]] = ..., default_value: _Optional[int] = ...) -> None: ...

class Uint64ParamDomain(_message.Message):
    __slots__ = ("kind", "min_value", "max_value", "values", "default_value")
    KIND_FIELD_NUMBER: _ClassVar[int]
    MIN_VALUE_FIELD_NUMBER: _ClassVar[int]
    MAX_VALUE_FIELD_NUMBER: _ClassVar[int]
    VALUES_FIELD_NUMBER: _ClassVar[int]
    DEFAULT_VALUE_FIELD_NUMBER: _ClassVar[int]
    kind: ParamDomainKind
    min_value: int
    max_value: int
    values: _containers.RepeatedScalarFieldContainer[int]
    default_value: int
    def __init__(self, kind: _Optional[_Union[ParamDomainKind, str]] = ..., min_value: _Optional[int] = ..., max_value: _Optional[int] = ..., values: _Optional[_Iterable[int]] = ..., default_value: _Optional[int] = ...) -> None: ...

class ModelCapabilities(_message.Message):
    __slots__ = ("name", "served_names", "architecture", "engine_name", "engine_build", "vocab_size", "is_encoder_decoder", "max_seq_len", "max_num_tokens", "max_batch_size", "chunked_prefill", "eos_token_ids", "bos_token_id", "pad_token_id", "stream_interval", "reasoning_parser", "tool_call_parser")
    NAME_FIELD_NUMBER: _ClassVar[int]
    SERVED_NAMES_FIELD_NUMBER: _ClassVar[int]
    ARCHITECTURE_FIELD_NUMBER: _ClassVar[int]
    ENGINE_NAME_FIELD_NUMBER: _ClassVar[int]
    ENGINE_BUILD_FIELD_NUMBER: _ClassVar[int]
    VOCAB_SIZE_FIELD_NUMBER: _ClassVar[int]
    IS_ENCODER_DECODER_FIELD_NUMBER: _ClassVar[int]
    MAX_SEQ_LEN_FIELD_NUMBER: _ClassVar[int]
    MAX_NUM_TOKENS_FIELD_NUMBER: _ClassVar[int]
    MAX_BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    CHUNKED_PREFILL_FIELD_NUMBER: _ClassVar[int]
    EOS_TOKEN_IDS_FIELD_NUMBER: _ClassVar[int]
    BOS_TOKEN_ID_FIELD_NUMBER: _ClassVar[int]
    PAD_TOKEN_ID_FIELD_NUMBER: _ClassVar[int]
    STREAM_INTERVAL_FIELD_NUMBER: _ClassVar[int]
    REASONING_PARSER_FIELD_NUMBER: _ClassVar[int]
    TOOL_CALL_PARSER_FIELD_NUMBER: _ClassVar[int]
    name: str
    served_names: _containers.RepeatedScalarFieldContainer[str]
    architecture: str
    engine_name: str
    engine_build: str
    vocab_size: int
    is_encoder_decoder: bool
    max_seq_len: int
    max_num_tokens: int
    max_batch_size: int
    chunked_prefill: bool
    eos_token_ids: _containers.RepeatedScalarFieldContainer[int]
    bos_token_id: int
    pad_token_id: int
    stream_interval: int
    reasoning_parser: str
    tool_call_parser: str
    def __init__(self, name: _Optional[str] = ..., served_names: _Optional[_Iterable[str]] = ..., architecture: _Optional[str] = ..., engine_name: _Optional[str] = ..., engine_build: _Optional[str] = ..., vocab_size: _Optional[int] = ..., is_encoder_decoder: bool = ..., max_seq_len: _Optional[int] = ..., max_num_tokens: _Optional[int] = ..., max_batch_size: _Optional[int] = ..., chunked_prefill: bool = ..., eos_token_ids: _Optional[_Iterable[int]] = ..., bos_token_id: _Optional[int] = ..., pad_token_id: _Optional[int] = ..., stream_interval: _Optional[int] = ..., reasoning_parser: _Optional[str] = ..., tool_call_parser: _Optional[str] = ...) -> None: ...

class TokenizerFingerprint(_message.Message):
    __slots__ = ("vocab_size", "eos_token_ids", "bos_token_id", "files_sha256")
    VOCAB_SIZE_FIELD_NUMBER: _ClassVar[int]
    EOS_TOKEN_IDS_FIELD_NUMBER: _ClassVar[int]
    BOS_TOKEN_ID_FIELD_NUMBER: _ClassVar[int]
    FILES_SHA256_FIELD_NUMBER: _ClassVar[int]
    vocab_size: int
    eos_token_ids: _containers.RepeatedScalarFieldContainer[int]
    bos_token_id: int
    files_sha256: bytes
    def __init__(self, vocab_size: _Optional[int] = ..., eos_token_ids: _Optional[_Iterable[int]] = ..., bos_token_id: _Optional[int] = ..., files_sha256: _Optional[bytes] = ...) -> None: ...

class LogitBiasCapability(_message.Message):
    __slots__ = ("supported", "max_entries")
    SUPPORTED_FIELD_NUMBER: _ClassVar[int]
    MAX_ENTRIES_FIELD_NUMBER: _ClassVar[int]
    supported: bool
    max_entries: int
    def __init__(self, supported: bool = ..., max_entries: _Optional[int] = ...) -> None: ...

class SamplingCapabilities(_message.Message):
    __slots__ = ("max_num_sequences", "temperature", "top_k", "top_p", "top_p_decay", "top_p_min", "top_p_reset_ids", "min_p", "seed", "seed_scope", "repetition_penalty", "presence_penalty", "frequency_penalty", "prompt_ignore_length", "no_repeat_ngram_size", "logit_bias")
    MAX_NUM_SEQUENCES_FIELD_NUMBER: _ClassVar[int]
    TEMPERATURE_FIELD_NUMBER: _ClassVar[int]
    TOP_K_FIELD_NUMBER: _ClassVar[int]
    TOP_P_FIELD_NUMBER: _ClassVar[int]
    TOP_P_DECAY_FIELD_NUMBER: _ClassVar[int]
    TOP_P_MIN_FIELD_NUMBER: _ClassVar[int]
    TOP_P_RESET_IDS_FIELD_NUMBER: _ClassVar[int]
    MIN_P_FIELD_NUMBER: _ClassVar[int]
    SEED_FIELD_NUMBER: _ClassVar[int]
    SEED_SCOPE_FIELD_NUMBER: _ClassVar[int]
    REPETITION_PENALTY_FIELD_NUMBER: _ClassVar[int]
    PRESENCE_PENALTY_FIELD_NUMBER: _ClassVar[int]
    FREQUENCY_PENALTY_FIELD_NUMBER: _ClassVar[int]
    PROMPT_IGNORE_LENGTH_FIELD_NUMBER: _ClassVar[int]
    NO_REPEAT_NGRAM_SIZE_FIELD_NUMBER: _ClassVar[int]
    LOGIT_BIAS_FIELD_NUMBER: _ClassVar[int]
    max_num_sequences: int
    temperature: FloatParamDomain
    top_k: Uint32ParamDomain
    top_p: FloatParamDomain
    top_p_decay: FloatParamDomain
    top_p_min: FloatParamDomain
    top_p_reset_ids: Int32ParamDomain
    min_p: FloatParamDomain
    seed: Uint64ParamDomain
    seed_scope: SeedScope
    repetition_penalty: FloatParamDomain
    presence_penalty: FloatParamDomain
    frequency_penalty: FloatParamDomain
    prompt_ignore_length: Uint32ParamDomain
    no_repeat_ngram_size: Uint32ParamDomain
    logit_bias: LogitBiasCapability
    def __init__(self, max_num_sequences: _Optional[int] = ..., temperature: _Optional[_Union[FloatParamDomain, _Mapping]] = ..., top_k: _Optional[_Union[Uint32ParamDomain, _Mapping]] = ..., top_p: _Optional[_Union[FloatParamDomain, _Mapping]] = ..., top_p_decay: _Optional[_Union[FloatParamDomain, _Mapping]] = ..., top_p_min: _Optional[_Union[FloatParamDomain, _Mapping]] = ..., top_p_reset_ids: _Optional[_Union[Int32ParamDomain, _Mapping]] = ..., min_p: _Optional[_Union[FloatParamDomain, _Mapping]] = ..., seed: _Optional[_Union[Uint64ParamDomain, _Mapping]] = ..., seed_scope: _Optional[_Union[SeedScope, str]] = ..., repetition_penalty: _Optional[_Union[FloatParamDomain, _Mapping]] = ..., presence_penalty: _Optional[_Union[FloatParamDomain, _Mapping]] = ..., frequency_penalty: _Optional[_Union[FloatParamDomain, _Mapping]] = ..., prompt_ignore_length: _Optional[_Union[Uint32ParamDomain, _Mapping]] = ..., no_repeat_ngram_size: _Optional[_Union[Uint32ParamDomain, _Mapping]] = ..., logit_bias: _Optional[_Union[LogitBiasCapability, _Mapping]] = ...) -> None: ...

class BeamCapabilities(_message.Message):
    __slots__ = ("max_beam_width", "beam_width", "width_array", "length_penalty", "early_stopping", "diversity_rate")
    MAX_BEAM_WIDTH_FIELD_NUMBER: _ClassVar[int]
    BEAM_WIDTH_FIELD_NUMBER: _ClassVar[int]
    WIDTH_ARRAY_FIELD_NUMBER: _ClassVar[int]
    LENGTH_PENALTY_FIELD_NUMBER: _ClassVar[int]
    EARLY_STOPPING_FIELD_NUMBER: _ClassVar[int]
    DIVERSITY_RATE_FIELD_NUMBER: _ClassVar[int]
    max_beam_width: int
    beam_width: Uint32ParamDomain
    width_array: bool
    length_penalty: FloatParamDomain
    early_stopping: Int32ParamDomain
    diversity_rate: FloatParamDomain
    def __init__(self, max_beam_width: _Optional[int] = ..., beam_width: _Optional[_Union[Uint32ParamDomain, _Mapping]] = ..., width_array: bool = ..., length_penalty: _Optional[_Union[FloatParamDomain, _Mapping]] = ..., early_stopping: _Optional[_Union[Int32ParamDomain, _Mapping]] = ..., diversity_rate: _Optional[_Union[FloatParamDomain, _Mapping]] = ...) -> None: ...

class StopCapabilities(_message.Message):
    __slots__ = ("min_tokens", "max_sequences", "max_sequence_len", "bad_sequences", "max_bad_sequences", "max_bad_sequence_len")
    MIN_TOKENS_FIELD_NUMBER: _ClassVar[int]
    MAX_SEQUENCES_FIELD_NUMBER: _ClassVar[int]
    MAX_SEQUENCE_LEN_FIELD_NUMBER: _ClassVar[int]
    BAD_SEQUENCES_FIELD_NUMBER: _ClassVar[int]
    MAX_BAD_SEQUENCES_FIELD_NUMBER: _ClassVar[int]
    MAX_BAD_SEQUENCE_LEN_FIELD_NUMBER: _ClassVar[int]
    min_tokens: Uint32ParamDomain
    max_sequences: int
    max_sequence_len: int
    bad_sequences: bool
    max_bad_sequences: int
    max_bad_sequence_len: int
    def __init__(self, min_tokens: _Optional[_Union[Uint32ParamDomain, _Mapping]] = ..., max_sequences: _Optional[int] = ..., max_sequence_len: _Optional[int] = ..., bad_sequences: bool = ..., max_bad_sequences: _Optional[int] = ..., max_bad_sequence_len: _Optional[int] = ...) -> None: ...

class PromptLogprobsCapability(_message.Message):
    __slots__ = ("supported", "max_top_k", "cached_prefix")
    SUPPORTED_FIELD_NUMBER: _ClassVar[int]
    MAX_TOP_K_FIELD_NUMBER: _ClassVar[int]
    CACHED_PREFIX_FIELD_NUMBER: _ClassVar[int]
    supported: bool
    max_top_k: int
    cached_prefix: PromptLogprobsCachedPrefixPolicy
    def __init__(self, supported: bool = ..., max_top_k: _Optional[int] = ..., cached_prefix: _Optional[_Union[PromptLogprobsCachedPrefixPolicy, str]] = ...) -> None: ...

class LogprobsCapabilities(_message.Message):
    __slots__ = ("max_top_k", "rank", "prompt", "modes")
    MAX_TOP_K_FIELD_NUMBER: _ClassVar[int]
    RANK_FIELD_NUMBER: _ClassVar[int]
    PROMPT_FIELD_NUMBER: _ClassVar[int]
    MODES_FIELD_NUMBER: _ClassVar[int]
    max_top_k: int
    rank: bool
    prompt: PromptLogprobsCapability
    modes: _containers.RepeatedScalarFieldContainer[_request_pb2.LogprobsMode]
    def __init__(self, max_top_k: _Optional[int] = ..., rank: bool = ..., prompt: _Optional[_Union[PromptLogprobsCapability, _Mapping]] = ..., modes: _Optional[_Iterable[_Union[_request_pb2.LogprobsMode, str]]] = ...) -> None: ...

class AdditionalOutputSpec(_message.Message):
    __slots__ = ("name", "axis", "dtype")
    NAME_FIELD_NUMBER: _ClassVar[int]
    AXIS_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    name: str
    axis: AdditionalOutputAxis
    dtype: _common_pb2.DType
    def __init__(self, name: _Optional[str] = ..., axis: _Optional[_Union[AdditionalOutputAxis, str]] = ..., dtype: _Optional[_Union[_common_pb2.DType, str]] = ...) -> None: ...

class OutputTensorCapabilities(_message.Message):
    __slots__ = ("context_logits", "generation_logits", "encoder_output", "routed_experts", "routed_experts_streaming", "additional_names")
    CONTEXT_LOGITS_FIELD_NUMBER: _ClassVar[int]
    GENERATION_LOGITS_FIELD_NUMBER: _ClassVar[int]
    ENCODER_OUTPUT_FIELD_NUMBER: _ClassVar[int]
    ROUTED_EXPERTS_FIELD_NUMBER: _ClassVar[int]
    ROUTED_EXPERTS_STREAMING_FIELD_NUMBER: _ClassVar[int]
    ADDITIONAL_NAMES_FIELD_NUMBER: _ClassVar[int]
    context_logits: bool
    generation_logits: bool
    encoder_output: bool
    routed_experts: bool
    routed_experts_streaming: bool
    additional_names: _containers.RepeatedCompositeFieldContainer[AdditionalOutputSpec]
    def __init__(self, context_logits: bool = ..., generation_logits: bool = ..., encoder_output: bool = ..., routed_experts: bool = ..., routed_experts_streaming: bool = ..., additional_names: _Optional[_Iterable[_Union[AdditionalOutputSpec, _Mapping]]] = ...) -> None: ...

class MetricsCapabilities(_message.Message):
    __slots__ = ("perf", "time_breakdown", "decoding_stats", "forced_perf", "iteration_stats", "iteration_stats_max", "request_stats")
    PERF_FIELD_NUMBER: _ClassVar[int]
    TIME_BREAKDOWN_FIELD_NUMBER: _ClassVar[int]
    DECODING_STATS_FIELD_NUMBER: _ClassVar[int]
    FORCED_PERF_FIELD_NUMBER: _ClassVar[int]
    ITERATION_STATS_FIELD_NUMBER: _ClassVar[int]
    ITERATION_STATS_MAX_FIELD_NUMBER: _ClassVar[int]
    REQUEST_STATS_FIELD_NUMBER: _ClassVar[int]
    perf: bool
    time_breakdown: bool
    decoding_stats: bool
    forced_perf: bool
    iteration_stats: bool
    iteration_stats_max: int
    request_stats: bool
    def __init__(self, perf: bool = ..., time_breakdown: bool = ..., decoding_stats: bool = ..., forced_perf: bool = ..., iteration_stats: bool = ..., iteration_stats_max: _Optional[int] = ..., request_stats: bool = ...) -> None: ...

class ProcessorCapabilities(_message.Message):
    __slots__ = ("thinking_budget", "registered_names")
    THINKING_BUDGET_FIELD_NUMBER: _ClassVar[int]
    REGISTERED_NAMES_FIELD_NUMBER: _ClassVar[int]
    thinking_budget: bool
    registered_names: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, thinking_budget: bool = ..., registered_names: _Optional[_Iterable[str]] = ...) -> None: ...

class GuidedDecodingCapabilities(_message.Message):
    __slots__ = ("kinds", "backend")
    KINDS_FIELD_NUMBER: _ClassVar[int]
    BACKEND_FIELD_NUMBER: _ClassVar[int]
    kinds: _containers.RepeatedScalarFieldContainer[GuidedDecodingKind]
    backend: str
    def __init__(self, kinds: _Optional[_Iterable[_Union[GuidedDecodingKind, str]]] = ..., backend: _Optional[str] = ...) -> None: ...

class LoraCapabilities(_message.Message):
    __slots__ = ("supported", "max_loras", "path_loading", "preload", "formats", "loaded")
    SUPPORTED_FIELD_NUMBER: _ClassVar[int]
    MAX_LORAS_FIELD_NUMBER: _ClassVar[int]
    PATH_LOADING_FIELD_NUMBER: _ClassVar[int]
    PRELOAD_FIELD_NUMBER: _ClassVar[int]
    FORMATS_FIELD_NUMBER: _ClassVar[int]
    LOADED_FIELD_NUMBER: _ClassVar[int]
    supported: bool
    max_loras: int
    path_loading: bool
    preload: bool
    formats: _containers.RepeatedScalarFieldContainer[_common_pb2.LoraFormat]
    loaded: _containers.RepeatedCompositeFieldContainer[_common_pb2.LoraAdapterInfo]
    def __init__(self, supported: bool = ..., max_loras: _Optional[int] = ..., path_loading: bool = ..., preload: bool = ..., formats: _Optional[_Iterable[_Union[_common_pb2.LoraFormat, str]]] = ..., loaded: _Optional[_Iterable[_Union[_common_pb2.LoraAdapterInfo, _Mapping]]] = ...) -> None: ...

class ModelInputSpec(_message.Message):
    __slots__ = ("path", "kind", "dtype", "rank")
    PATH_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    RANK_FIELD_NUMBER: _ClassVar[int]
    path: str
    kind: ModelInputValueKind
    dtype: _common_pb2.DType
    rank: int
    def __init__(self, path: _Optional[str] = ..., kind: _Optional[_Union[ModelInputValueKind, str]] = ..., dtype: _Optional[_Union[_common_pb2.DType, str]] = ..., rank: _Optional[int] = ...) -> None: ...

class MultimodalCapabilities(_message.Message):
    __slots__ = ("modes", "modalities", "media_sources", "io_option_keys", "processor_option_keys", "model_input_names", "item_metadata", "precomputed_embeddings", "max_items", "image_routing_version")
    MODES_FIELD_NUMBER: _ClassVar[int]
    MODALITIES_FIELD_NUMBER: _ClassVar[int]
    MEDIA_SOURCES_FIELD_NUMBER: _ClassVar[int]
    IO_OPTION_KEYS_FIELD_NUMBER: _ClassVar[int]
    PROCESSOR_OPTION_KEYS_FIELD_NUMBER: _ClassVar[int]
    MODEL_INPUT_NAMES_FIELD_NUMBER: _ClassVar[int]
    ITEM_METADATA_FIELD_NUMBER: _ClassVar[int]
    PRECOMPUTED_EMBEDDINGS_FIELD_NUMBER: _ClassVar[int]
    MAX_ITEMS_FIELD_NUMBER: _ClassVar[int]
    IMAGE_ROUTING_VERSION_FIELD_NUMBER: _ClassVar[int]
    modes: _containers.RepeatedScalarFieldContainer[_request_pb2.MultimodalMode]
    modalities: _containers.RepeatedScalarFieldContainer[_common_pb2.Modality]
    media_sources: _containers.RepeatedScalarFieldContainer[MediaSourceKind]
    io_option_keys: _containers.RepeatedCompositeFieldContainer[ExtensionKeySpec]
    processor_option_keys: _containers.RepeatedCompositeFieldContainer[ExtensionKeySpec]
    model_input_names: _containers.RepeatedCompositeFieldContainer[ModelInputSpec]
    item_metadata: bool
    precomputed_embeddings: bool
    max_items: int
    image_routing_version: int
    def __init__(self, modes: _Optional[_Iterable[_Union[_request_pb2.MultimodalMode, str]]] = ..., modalities: _Optional[_Iterable[_Union[_common_pb2.Modality, str]]] = ..., media_sources: _Optional[_Iterable[_Union[MediaSourceKind, str]]] = ..., io_option_keys: _Optional[_Iterable[_Union[ExtensionKeySpec, _Mapping]]] = ..., processor_option_keys: _Optional[_Iterable[_Union[ExtensionKeySpec, _Mapping]]] = ..., model_input_names: _Optional[_Iterable[_Union[ModelInputSpec, _Mapping]]] = ..., item_metadata: bool = ..., precomputed_embeddings: bool = ..., max_items: _Optional[int] = ..., image_routing_version: _Optional[int] = ...) -> None: ...

class PriorityCapability(_message.Message):
    __slots__ = ("supported", "effective")
    SUPPORTED_FIELD_NUMBER: _ClassVar[int]
    EFFECTIVE_FIELD_NUMBER: _ClassVar[int]
    supported: bool
    effective: bool
    def __init__(self, supported: bool = ..., effective: bool = ...) -> None: ...

class SchedulingCapabilities(_message.Message):
    __slots__ = ("priority", "dp_targeting", "agent_hierarchy", "subagent_affinity", "conversation_id", "queue_age")
    PRIORITY_FIELD_NUMBER: _ClassVar[int]
    DP_TARGETING_FIELD_NUMBER: _ClassVar[int]
    AGENT_HIERARCHY_FIELD_NUMBER: _ClassVar[int]
    SUBAGENT_AFFINITY_FIELD_NUMBER: _ClassVar[int]
    CONVERSATION_ID_FIELD_NUMBER: _ClassVar[int]
    QUEUE_AGE_FIELD_NUMBER: _ClassVar[int]
    priority: PriorityCapability
    dp_targeting: bool
    agent_hierarchy: bool
    subagent_affinity: bool
    conversation_id: bool
    queue_age: bool
    def __init__(self, priority: _Optional[_Union[PriorityCapability, _Mapping]] = ..., dp_targeting: bool = ..., agent_hierarchy: bool = ..., subagent_affinity: bool = ..., conversation_id: bool = ..., queue_age: bool = ...) -> None: ...

class KvEventSourceInfo(_message.Message):
    __slots__ = ("transport", "encoding", "schema_version", "endpoint", "topic", "dp_rank")
    TRANSPORT_FIELD_NUMBER: _ClassVar[int]
    ENCODING_FIELD_NUMBER: _ClassVar[int]
    SCHEMA_VERSION_FIELD_NUMBER: _ClassVar[int]
    ENDPOINT_FIELD_NUMBER: _ClassVar[int]
    TOPIC_FIELD_NUMBER: _ClassVar[int]
    DP_RANK_FIELD_NUMBER: _ClassVar[int]
    transport: str
    encoding: str
    schema_version: int
    endpoint: str
    topic: str
    dp_rank: int
    def __init__(self, transport: _Optional[str] = ..., encoding: _Optional[str] = ..., schema_version: _Optional[int] = ..., endpoint: _Optional[str] = ..., topic: _Optional[str] = ..., dp_rank: _Optional[int] = ...) -> None: ...

class KvEventsCapability(_message.Message):
    __slots__ = ("mode", "buffer_max", "sources")
    MODE_FIELD_NUMBER: _ClassVar[int]
    BUFFER_MAX_FIELD_NUMBER: _ClassVar[int]
    SOURCES_FIELD_NUMBER: _ClassVar[int]
    mode: KvEventsMode
    buffer_max: int
    sources: _containers.RepeatedCompositeFieldContainer[KvEventSourceInfo]
    def __init__(self, mode: _Optional[_Union[KvEventsMode, str]] = ..., buffer_max: _Optional[int] = ..., sources: _Optional[_Iterable[_Union[KvEventSourceInfo, _Mapping]]] = ...) -> None: ...

class KvHintsCapability(_message.Message):
    __slots__ = ("versions", "max_bytes")
    VERSIONS_FIELD_NUMBER: _ClassVar[int]
    MAX_BYTES_FIELD_NUMBER: _ClassVar[int]
    versions: _containers.RepeatedScalarFieldContainer[str]
    max_bytes: int
    def __init__(self, versions: _Optional[_Iterable[str]] = ..., max_bytes: _Optional[int] = ...) -> None: ...

class KvCapabilities(_message.Message):
    __slots__ = ("tokens_per_block", "total_blocks", "host_blocks", "block_reuse", "hash_algo", "events", "cache_salt", "retention", "hints")
    TOKENS_PER_BLOCK_FIELD_NUMBER: _ClassVar[int]
    TOTAL_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    HOST_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    BLOCK_REUSE_FIELD_NUMBER: _ClassVar[int]
    HASH_ALGO_FIELD_NUMBER: _ClassVar[int]
    EVENTS_FIELD_NUMBER: _ClassVar[int]
    CACHE_SALT_FIELD_NUMBER: _ClassVar[int]
    RETENTION_FIELD_NUMBER: _ClassVar[int]
    HINTS_FIELD_NUMBER: _ClassVar[int]
    tokens_per_block: int
    total_blocks: int
    host_blocks: int
    block_reuse: bool
    hash_algo: str
    events: KvEventsCapability
    cache_salt: bool
    retention: bool
    hints: KvHintsCapability
    def __init__(self, tokens_per_block: _Optional[int] = ..., total_blocks: _Optional[int] = ..., host_blocks: _Optional[int] = ..., block_reuse: bool = ..., hash_algo: _Optional[str] = ..., events: _Optional[_Union[KvEventsCapability, _Mapping]] = ..., cache_salt: bool = ..., retention: bool = ..., hints: _Optional[_Union[KvHintsCapability, _Mapping]] = ...) -> None: ...

class KvLayoutFingerprint(_message.Message):
    __slots__ = ("dtype", "layout_fingerprint")
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    LAYOUT_FINGERPRINT_FIELD_NUMBER: _ClassVar[int]
    dtype: _common_pb2.DType
    layout_fingerprint: bytes
    def __init__(self, dtype: _Optional[_Union[_common_pb2.DType, str]] = ..., layout_fingerprint: _Optional[bytes] = ...) -> None: ...

class IntegrityCapability(_message.Message):
    __slots__ = ("scheme", "key_ids")
    SCHEME_FIELD_NUMBER: _ClassVar[int]
    KEY_IDS_FIELD_NUMBER: _ClassVar[int]
    scheme: IntegrityScheme
    key_ids: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, scheme: _Optional[_Union[IntegrityScheme, str]] = ..., key_ids: _Optional[_Iterable[str]] = ...) -> None: ...

class DisaggCapabilities(_message.Message):
    __slots__ = ("instance_id", "phases", "schedule_styles", "transfer_backend", "rendezvous", "kv_layout", "handoff_ttl_ms", "kv_transfer_timeout_ms", "gen_max_wait_ms", "supports_release", "max_beam_width", "max_num_sequences", "first_gen_logits", "remote_tail", "multimodal_pd", "encoder_disagg", "queue_age", "pipelined_transfer", "gen_first_first_token_logprobs", "routed_experts", "max_handoff_bytes", "digest_versions", "uses_engine_state", "ctx_forces_single_token", "integrity", "benchmark_gen_only")
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    PHASES_FIELD_NUMBER: _ClassVar[int]
    SCHEDULE_STYLES_FIELD_NUMBER: _ClassVar[int]
    TRANSFER_BACKEND_FIELD_NUMBER: _ClassVar[int]
    RENDEZVOUS_FIELD_NUMBER: _ClassVar[int]
    KV_LAYOUT_FIELD_NUMBER: _ClassVar[int]
    HANDOFF_TTL_MS_FIELD_NUMBER: _ClassVar[int]
    KV_TRANSFER_TIMEOUT_MS_FIELD_NUMBER: _ClassVar[int]
    GEN_MAX_WAIT_MS_FIELD_NUMBER: _ClassVar[int]
    SUPPORTS_RELEASE_FIELD_NUMBER: _ClassVar[int]
    MAX_BEAM_WIDTH_FIELD_NUMBER: _ClassVar[int]
    MAX_NUM_SEQUENCES_FIELD_NUMBER: _ClassVar[int]
    FIRST_GEN_LOGITS_FIELD_NUMBER: _ClassVar[int]
    REMOTE_TAIL_FIELD_NUMBER: _ClassVar[int]
    MULTIMODAL_PD_FIELD_NUMBER: _ClassVar[int]
    ENCODER_DISAGG_FIELD_NUMBER: _ClassVar[int]
    QUEUE_AGE_FIELD_NUMBER: _ClassVar[int]
    PIPELINED_TRANSFER_FIELD_NUMBER: _ClassVar[int]
    GEN_FIRST_FIRST_TOKEN_LOGPROBS_FIELD_NUMBER: _ClassVar[int]
    ROUTED_EXPERTS_FIELD_NUMBER: _ClassVar[int]
    MAX_HANDOFF_BYTES_FIELD_NUMBER: _ClassVar[int]
    DIGEST_VERSIONS_FIELD_NUMBER: _ClassVar[int]
    USES_ENGINE_STATE_FIELD_NUMBER: _ClassVar[int]
    CTX_FORCES_SINGLE_TOKEN_FIELD_NUMBER: _ClassVar[int]
    INTEGRITY_FIELD_NUMBER: _ClassVar[int]
    BENCHMARK_GEN_ONLY_FIELD_NUMBER: _ClassVar[int]
    instance_id: str
    phases: _containers.RepeatedScalarFieldContainer[_common_pb2.Phase]
    schedule_styles: _containers.RepeatedScalarFieldContainer[_common_pb2.ScheduleStyle]
    transfer_backend: str
    rendezvous: _containers.RepeatedCompositeFieldContainer[_disagg_pb2.RendezvousTicket]
    kv_layout: KvLayoutFingerprint
    handoff_ttl_ms: int
    kv_transfer_timeout_ms: int
    gen_max_wait_ms: int
    supports_release: bool
    max_beam_width: int
    max_num_sequences: int
    first_gen_logits: bool
    remote_tail: bool
    multimodal_pd: bool
    encoder_disagg: bool
    queue_age: bool
    pipelined_transfer: bool
    gen_first_first_token_logprobs: bool
    routed_experts: bool
    max_handoff_bytes: int
    digest_versions: _containers.RepeatedScalarFieldContainer[int]
    uses_engine_state: bool
    ctx_forces_single_token: bool
    integrity: IntegrityCapability
    benchmark_gen_only: bool
    def __init__(self, instance_id: _Optional[str] = ..., phases: _Optional[_Iterable[_Union[_common_pb2.Phase, str]]] = ..., schedule_styles: _Optional[_Iterable[_Union[_common_pb2.ScheduleStyle, str]]] = ..., transfer_backend: _Optional[str] = ..., rendezvous: _Optional[_Iterable[_Union[_disagg_pb2.RendezvousTicket, _Mapping]]] = ..., kv_layout: _Optional[_Union[KvLayoutFingerprint, _Mapping]] = ..., handoff_ttl_ms: _Optional[int] = ..., kv_transfer_timeout_ms: _Optional[int] = ..., gen_max_wait_ms: _Optional[int] = ..., supports_release: bool = ..., max_beam_width: _Optional[int] = ..., max_num_sequences: _Optional[int] = ..., first_gen_logits: bool = ..., remote_tail: bool = ..., multimodal_pd: bool = ..., encoder_disagg: bool = ..., queue_age: bool = ..., pipelined_transfer: bool = ..., gen_first_first_token_logprobs: bool = ..., routed_experts: bool = ..., max_handoff_bytes: _Optional[int] = ..., digest_versions: _Optional[_Iterable[int]] = ..., uses_engine_state: bool = ..., ctx_forces_single_token: bool = ..., integrity: _Optional[_Union[IntegrityCapability, _Mapping]] = ..., benchmark_gen_only: bool = ...) -> None: ...

class ParallelCapabilities(_message.Message):
    __slots__ = ("tp", "pp", "cp", "ep", "attention_dp_size", "attention_dp_enabled")
    TP_FIELD_NUMBER: _ClassVar[int]
    PP_FIELD_NUMBER: _ClassVar[int]
    CP_FIELD_NUMBER: _ClassVar[int]
    EP_FIELD_NUMBER: _ClassVar[int]
    ATTENTION_DP_SIZE_FIELD_NUMBER: _ClassVar[int]
    ATTENTION_DP_ENABLED_FIELD_NUMBER: _ClassVar[int]
    tp: int
    pp: int
    cp: int
    ep: int
    attention_dp_size: int
    attention_dp_enabled: bool
    def __init__(self, tp: _Optional[int] = ..., pp: _Optional[int] = ..., cp: _Optional[int] = ..., ep: _Optional[int] = ..., attention_dp_size: _Optional[int] = ..., attention_dp_enabled: bool = ...) -> None: ...

class TensorCapabilities(_message.Message):
    __slots__ = ("deliveries", "max_inline_bytes", "blob_ttl_ms", "session_blob_quota_bytes", "host_blob_quota_bytes")
    DELIVERIES_FIELD_NUMBER: _ClassVar[int]
    MAX_INLINE_BYTES_FIELD_NUMBER: _ClassVar[int]
    BLOB_TTL_MS_FIELD_NUMBER: _ClassVar[int]
    SESSION_BLOB_QUOTA_BYTES_FIELD_NUMBER: _ClassVar[int]
    HOST_BLOB_QUOTA_BYTES_FIELD_NUMBER: _ClassVar[int]
    deliveries: _containers.RepeatedScalarFieldContainer[_common_pb2.TensorDelivery]
    max_inline_bytes: int
    blob_ttl_ms: int
    session_blob_quota_bytes: int
    host_blob_quota_bytes: int
    def __init__(self, deliveries: _Optional[_Iterable[_Union[_common_pb2.TensorDelivery, str]]] = ..., max_inline_bytes: _Optional[int] = ..., blob_ttl_ms: _Optional[int] = ..., session_blob_quota_bytes: _Optional[int] = ..., host_blob_quota_bytes: _Optional[int] = ...) -> None: ...

class TraceCapabilities(_message.Message):
    __slots__ = ("engine_spans",)
    ENGINE_SPANS_FIELD_NUMBER: _ClassVar[int]
    engine_spans: bool
    def __init__(self, engine_spans: bool = ...) -> None: ...

class AdminCapabilities(_message.Message):
    __slots__ = ("profile", "sleep_wakeup", "update_weights", "reset_prefix_cache", "truncate_kv", "memory_status")
    PROFILE_FIELD_NUMBER: _ClassVar[int]
    SLEEP_WAKEUP_FIELD_NUMBER: _ClassVar[int]
    UPDATE_WEIGHTS_FIELD_NUMBER: _ClassVar[int]
    RESET_PREFIX_CACHE_FIELD_NUMBER: _ClassVar[int]
    TRUNCATE_KV_FIELD_NUMBER: _ClassVar[int]
    MEMORY_STATUS_FIELD_NUMBER: _ClassVar[int]
    profile: bool
    sleep_wakeup: bool
    update_weights: bool
    reset_prefix_cache: bool
    truncate_kv: bool
    memory_status: bool
    def __init__(self, profile: bool = ..., sleep_wakeup: bool = ..., update_weights: bool = ..., reset_prefix_cache: bool = ..., truncate_kv: bool = ..., memory_status: bool = ...) -> None: ...

class ExtensionKeySpec(_message.Message):
    __slots__ = ("key", "kind")
    KEY_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    key: str
    kind: _common_pb2.TypedValueKind
    def __init__(self, key: _Optional[str] = ..., kind: _Optional[_Union[_common_pb2.TypedValueKind, str]] = ...) -> None: ...

class ExtensionNamespaceSpec(_message.Message):
    __slots__ = ("ext_namespace", "keys")
    EXT_NAMESPACE_FIELD_NUMBER: _ClassVar[int]
    KEYS_FIELD_NUMBER: _ClassVar[int]
    ext_namespace: str
    keys: _containers.RepeatedCompositeFieldContainer[ExtensionKeySpec]
    def __init__(self, ext_namespace: _Optional[str] = ..., keys: _Optional[_Iterable[_Union[ExtensionKeySpec, _Mapping]]] = ...) -> None: ...

class ExtensionCapabilities(_message.Message):
    __slots__ = ("namespaces", "max_bytes")
    NAMESPACES_FIELD_NUMBER: _ClassVar[int]
    MAX_BYTES_FIELD_NUMBER: _ClassVar[int]
    namespaces: _containers.RepeatedCompositeFieldContainer[ExtensionNamespaceSpec]
    max_bytes: int
    def __init__(self, namespaces: _Optional[_Iterable[_Union[ExtensionNamespaceSpec, _Mapping]]] = ..., max_bytes: _Optional[int] = ...) -> None: ...

class SpeculativeCapabilities(_message.Message):
    __slots__ = ("mode", "max_draft_len")
    MODE_FIELD_NUMBER: _ClassVar[int]
    MAX_DRAFT_LEN_FIELD_NUMBER: _ClassVar[int]
    mode: SpeculativeMode
    max_draft_len: int
    def __init__(self, mode: _Optional[_Union[SpeculativeMode, str]] = ..., max_draft_len: _Optional[int] = ...) -> None: ...

class Capabilities(_message.Message):
    __slots__ = ("model", "tokenizer", "sampling", "beam", "stop", "logprobs", "outputs", "metrics", "proc", "guided", "lora", "mm", "sched", "kv", "disagg", "parallel", "tensor", "trace", "admin", "ext", "spec")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    TOKENIZER_FIELD_NUMBER: _ClassVar[int]
    SAMPLING_FIELD_NUMBER: _ClassVar[int]
    BEAM_FIELD_NUMBER: _ClassVar[int]
    STOP_FIELD_NUMBER: _ClassVar[int]
    LOGPROBS_FIELD_NUMBER: _ClassVar[int]
    OUTPUTS_FIELD_NUMBER: _ClassVar[int]
    METRICS_FIELD_NUMBER: _ClassVar[int]
    PROC_FIELD_NUMBER: _ClassVar[int]
    GUIDED_FIELD_NUMBER: _ClassVar[int]
    LORA_FIELD_NUMBER: _ClassVar[int]
    MM_FIELD_NUMBER: _ClassVar[int]
    SCHED_FIELD_NUMBER: _ClassVar[int]
    KV_FIELD_NUMBER: _ClassVar[int]
    DISAGG_FIELD_NUMBER: _ClassVar[int]
    PARALLEL_FIELD_NUMBER: _ClassVar[int]
    TENSOR_FIELD_NUMBER: _ClassVar[int]
    TRACE_FIELD_NUMBER: _ClassVar[int]
    ADMIN_FIELD_NUMBER: _ClassVar[int]
    EXT_FIELD_NUMBER: _ClassVar[int]
    SPEC_FIELD_NUMBER: _ClassVar[int]
    model: ModelCapabilities
    tokenizer: TokenizerFingerprint
    sampling: SamplingCapabilities
    beam: BeamCapabilities
    stop: StopCapabilities
    logprobs: LogprobsCapabilities
    outputs: OutputTensorCapabilities
    metrics: MetricsCapabilities
    proc: ProcessorCapabilities
    guided: GuidedDecodingCapabilities
    lora: LoraCapabilities
    mm: MultimodalCapabilities
    sched: SchedulingCapabilities
    kv: KvCapabilities
    disagg: DisaggCapabilities
    parallel: ParallelCapabilities
    tensor: TensorCapabilities
    trace: TraceCapabilities
    admin: AdminCapabilities
    ext: ExtensionCapabilities
    spec: SpeculativeCapabilities
    def __init__(self, model: _Optional[_Union[ModelCapabilities, _Mapping]] = ..., tokenizer: _Optional[_Union[TokenizerFingerprint, _Mapping]] = ..., sampling: _Optional[_Union[SamplingCapabilities, _Mapping]] = ..., beam: _Optional[_Union[BeamCapabilities, _Mapping]] = ..., stop: _Optional[_Union[StopCapabilities, _Mapping]] = ..., logprobs: _Optional[_Union[LogprobsCapabilities, _Mapping]] = ..., outputs: _Optional[_Union[OutputTensorCapabilities, _Mapping]] = ..., metrics: _Optional[_Union[MetricsCapabilities, _Mapping]] = ..., proc: _Optional[_Union[ProcessorCapabilities, _Mapping]] = ..., guided: _Optional[_Union[GuidedDecodingCapabilities, _Mapping]] = ..., lora: _Optional[_Union[LoraCapabilities, _Mapping]] = ..., mm: _Optional[_Union[MultimodalCapabilities, _Mapping]] = ..., sched: _Optional[_Union[SchedulingCapabilities, _Mapping]] = ..., kv: _Optional[_Union[KvCapabilities, _Mapping]] = ..., disagg: _Optional[_Union[DisaggCapabilities, _Mapping]] = ..., parallel: _Optional[_Union[ParallelCapabilities, _Mapping]] = ..., tensor: _Optional[_Union[TensorCapabilities, _Mapping]] = ..., trace: _Optional[_Union[TraceCapabilities, _Mapping]] = ..., admin: _Optional[_Union[AdminCapabilities, _Mapping]] = ..., ext: _Optional[_Union[ExtensionCapabilities, _Mapping]] = ..., spec: _Optional[_Union[SpeculativeCapabilities, _Mapping]] = ...) -> None: ...
