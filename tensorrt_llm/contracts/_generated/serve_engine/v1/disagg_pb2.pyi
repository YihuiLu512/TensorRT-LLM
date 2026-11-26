# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from . import common_pb2 as _common_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class FirstTokenLogprob(_message.Message):
    __slots__ = ("token_id", "logprob", "rank", "topk")
    TOKEN_ID_FIELD_NUMBER: _ClassVar[int]
    LOGPROB_FIELD_NUMBER: _ClassVar[int]
    RANK_FIELD_NUMBER: _ClassVar[int]
    TOPK_FIELD_NUMBER: _ClassVar[int]
    token_id: int
    logprob: float
    rank: int
    topk: _containers.RepeatedCompositeFieldContainer[TopLogprob]
    def __init__(self, token_id: _Optional[int] = ..., logprob: _Optional[float] = ..., rank: _Optional[int] = ..., topk: _Optional[_Iterable[_Union[TopLogprob, _Mapping]]] = ...) -> None: ...

class TopLogprob(_message.Message):
    __slots__ = ("token_id", "logprob")
    TOKEN_ID_FIELD_NUMBER: _ClassVar[int]
    LOGPROB_FIELD_NUMBER: _ClassVar[int]
    token_id: int
    logprob: float
    def __init__(self, token_id: _Optional[int] = ..., logprob: _Optional[float] = ...) -> None: ...

class MultimodalHandoff(_message.Message):
    __slots__ = ("positions", "lengths", "mrope_position_ids", "mrope_position_deltas")
    POSITIONS_FIELD_NUMBER: _ClassVar[int]
    LENGTHS_FIELD_NUMBER: _ClassVar[int]
    MROPE_POSITION_IDS_FIELD_NUMBER: _ClassVar[int]
    MROPE_POSITION_DELTAS_FIELD_NUMBER: _ClassVar[int]
    positions: _containers.RepeatedScalarFieldContainer[int]
    lengths: _containers.RepeatedScalarFieldContainer[int]
    mrope_position_ids: _common_pb2.InlineTensor
    mrope_position_deltas: _common_pb2.InlineTensor
    def __init__(self, positions: _Optional[_Iterable[int]] = ..., lengths: _Optional[_Iterable[int]] = ..., mrope_position_ids: _Optional[_Union[_common_pb2.InlineTensor, _Mapping]] = ..., mrope_position_deltas: _Optional[_Union[_common_pb2.InlineTensor, _Mapping]] = ...) -> None: ...

class EffectiveMaxTokens(_message.Message):
    __slots__ = ("value", "clamped")
    VALUE_FIELD_NUMBER: _ClassVar[int]
    CLAMPED_FIELD_NUMBER: _ClassVar[int]
    value: int
    clamped: bool
    def __init__(self, value: _Optional[int] = ..., clamped: bool = ...) -> None: ...

class RendezvousTicket(_message.Message):
    __slots__ = ("ctx_instance_id", "transfer_backend", "attention_dp_rank", "endpoint", "issued_at_unix_ms", "ttl_ms", "key_id", "mac")
    CTX_INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    TRANSFER_BACKEND_FIELD_NUMBER: _ClassVar[int]
    ATTENTION_DP_RANK_FIELD_NUMBER: _ClassVar[int]
    ENDPOINT_FIELD_NUMBER: _ClassVar[int]
    ISSUED_AT_UNIX_MS_FIELD_NUMBER: _ClassVar[int]
    TTL_MS_FIELD_NUMBER: _ClassVar[int]
    KEY_ID_FIELD_NUMBER: _ClassVar[int]
    MAC_FIELD_NUMBER: _ClassVar[int]
    ctx_instance_id: str
    transfer_backend: str
    attention_dp_rank: int
    endpoint: str
    issued_at_unix_ms: int
    ttl_ms: int
    key_id: str
    mac: bytes
    def __init__(self, ctx_instance_id: _Optional[str] = ..., transfer_backend: _Optional[str] = ..., attention_dp_rank: _Optional[int] = ..., endpoint: _Optional[str] = ..., issued_at_unix_ms: _Optional[int] = ..., ttl_ms: _Optional[int] = ..., key_id: _Optional[str] = ..., mac: _Optional[bytes] = ...) -> None: ...

class KvHandoff(_message.Message):
    __slots__ = ("disagg_request_id", "ctx_instance_id", "ctx_engine_request_id", "ctx_dp_rank", "ctx_endpoint", "transfer_backend", "opaque_state", "schedule_style", "first_gen_tokens", "first_gen_logprobs", "first_gen_logits", "draft_tokens", "remote_tail_start", "multimodal", "request_digest", "engine_state", "expires_after_ms", "expanded_prompt_tokens", "effective_max_tokens", "digest_version", "rendezvous_ticket")
    DISAGG_REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    CTX_INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    CTX_ENGINE_REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    CTX_DP_RANK_FIELD_NUMBER: _ClassVar[int]
    CTX_ENDPOINT_FIELD_NUMBER: _ClassVar[int]
    TRANSFER_BACKEND_FIELD_NUMBER: _ClassVar[int]
    OPAQUE_STATE_FIELD_NUMBER: _ClassVar[int]
    SCHEDULE_STYLE_FIELD_NUMBER: _ClassVar[int]
    FIRST_GEN_TOKENS_FIELD_NUMBER: _ClassVar[int]
    FIRST_GEN_LOGPROBS_FIELD_NUMBER: _ClassVar[int]
    FIRST_GEN_LOGITS_FIELD_NUMBER: _ClassVar[int]
    DRAFT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    REMOTE_TAIL_START_FIELD_NUMBER: _ClassVar[int]
    MULTIMODAL_FIELD_NUMBER: _ClassVar[int]
    REQUEST_DIGEST_FIELD_NUMBER: _ClassVar[int]
    ENGINE_STATE_FIELD_NUMBER: _ClassVar[int]
    EXPIRES_AFTER_MS_FIELD_NUMBER: _ClassVar[int]
    EXPANDED_PROMPT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    EFFECTIVE_MAX_TOKENS_FIELD_NUMBER: _ClassVar[int]
    DIGEST_VERSION_FIELD_NUMBER: _ClassVar[int]
    RENDEZVOUS_TICKET_FIELD_NUMBER: _ClassVar[int]
    disagg_request_id: int
    ctx_instance_id: str
    ctx_engine_request_id: int
    ctx_dp_rank: int
    ctx_endpoint: str
    transfer_backend: str
    opaque_state: bytes
    schedule_style: _common_pb2.ScheduleStyle
    first_gen_tokens: _containers.RepeatedScalarFieldContainer[int]
    first_gen_logprobs: _containers.RepeatedCompositeFieldContainer[FirstTokenLogprob]
    first_gen_logits: _containers.RepeatedCompositeFieldContainer[_common_pb2.InlineTensor]
    draft_tokens: _containers.RepeatedScalarFieldContainer[int]
    remote_tail_start: int
    multimodal: MultimodalHandoff
    request_digest: bytes
    engine_state: bytes
    expires_after_ms: int
    expanded_prompt_tokens: _common_pb2.TokenSeq
    effective_max_tokens: EffectiveMaxTokens
    digest_version: int
    rendezvous_ticket: RendezvousTicket
    def __init__(self, disagg_request_id: _Optional[int] = ..., ctx_instance_id: _Optional[str] = ..., ctx_engine_request_id: _Optional[int] = ..., ctx_dp_rank: _Optional[int] = ..., ctx_endpoint: _Optional[str] = ..., transfer_backend: _Optional[str] = ..., opaque_state: _Optional[bytes] = ..., schedule_style: _Optional[_Union[_common_pb2.ScheduleStyle, str]] = ..., first_gen_tokens: _Optional[_Iterable[int]] = ..., first_gen_logprobs: _Optional[_Iterable[_Union[FirstTokenLogprob, _Mapping]]] = ..., first_gen_logits: _Optional[_Iterable[_Union[_common_pb2.InlineTensor, _Mapping]]] = ..., draft_tokens: _Optional[_Iterable[int]] = ..., remote_tail_start: _Optional[int] = ..., multimodal: _Optional[_Union[MultimodalHandoff, _Mapping]] = ..., request_digest: _Optional[bytes] = ..., engine_state: _Optional[bytes] = ..., expires_after_ms: _Optional[int] = ..., expanded_prompt_tokens: _Optional[_Union[_common_pb2.TokenSeq, _Mapping]] = ..., effective_max_tokens: _Optional[_Union[EffectiveMaxTokens, _Mapping]] = ..., digest_version: _Optional[int] = ..., rendezvous_ticket: _Optional[_Union[RendezvousTicket, _Mapping]] = ...) -> None: ...

class SignedHandoff(_message.Message):
    __slots__ = ("handoff_bytes", "mac", "key_id")
    HANDOFF_BYTES_FIELD_NUMBER: _ClassVar[int]
    MAC_FIELD_NUMBER: _ClassVar[int]
    KEY_ID_FIELD_NUMBER: _ClassVar[int]
    handoff_bytes: bytes
    mac: bytes
    key_id: str
    def __init__(self, handoff_bytes: _Optional[bytes] = ..., mac: _Optional[bytes] = ..., key_id: _Optional[str] = ...) -> None: ...

class HandoffKey(_message.Message):
    __slots__ = ("ctx_instance_id", "disagg_request_id")
    CTX_INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    DISAGG_REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    ctx_instance_id: str
    disagg_request_id: int
    def __init__(self, ctx_instance_id: _Optional[str] = ..., disagg_request_id: _Optional[int] = ...) -> None: ...
