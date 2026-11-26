# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501

from typing import ClassVar as _ClassVar
from typing import Iterable as _Iterable
from typing import Mapping as _Mapping
from typing import Optional as _Optional
from typing import Union as _Union

from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper

from tensorrt_llm.grpc.openengine._generated import generation_pb2 as _generation_pb2

DESCRIPTOR: _descriptor.FileDescriptor

class MetadataEntry(_message.Message):
    __slots__ = ("key", "value")
    KEY_FIELD_NUMBER: _ClassVar[int]
    VALUE_FIELD_NUMBER: _ClassVar[int]
    key: str
    value: str
    def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...

class ValidateRequestBytesRequest(_message.Message):
    __slots__ = ("request", "frame", "metadata")
    REQUEST_FIELD_NUMBER: _ClassVar[int]
    FRAME_FIELD_NUMBER: _ClassVar[int]
    METADATA_FIELD_NUMBER: _ClassVar[int]
    request: _generation_pb2.GenerateRequest
    frame: bytes
    metadata: _containers.RepeatedCompositeFieldContainer[MetadataEntry]
    def __init__(
        self,
        request: _Optional[_Union[_generation_pb2.GenerateRequest, _Mapping]] = ...,
        frame: _Optional[bytes] = ...,
        metadata: _Optional[_Iterable[_Union[MetadataEntry, _Mapping]]] = ...,
    ) -> None: ...

class FieldDifference(_message.Message):
    __slots__ = ("path", "expected", "actual")
    PATH_FIELD_NUMBER: _ClassVar[int]
    EXPECTED_FIELD_NUMBER: _ClassVar[int]
    ACTUAL_FIELD_NUMBER: _ClassVar[int]
    path: str
    expected: str
    actual: str
    def __init__(
        self,
        path: _Optional[str] = ...,
        expected: _Optional[str] = ...,
        actual: _Optional[str] = ...,
    ) -> None: ...

class ValidateRequestBytesResponse(_message.Message):
    __slots__ = (
        "verdict",
        "differences",
        "exempted_paths",
        "detail",
        "reference_status_code",
        "reference_status_message",
    )
    class Verdict(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        VERDICT_UNSPECIFIED: _ClassVar[ValidateRequestBytesResponse.Verdict]
        VERDICT_EQUAL: _ClassVar[ValidateRequestBytesResponse.Verdict]
        VERDICT_DIFFERENT: _ClassVar[ValidateRequestBytesResponse.Verdict]
        VERDICT_BAD_FRAME: _ClassVar[ValidateRequestBytesResponse.Verdict]
        VERDICT_REFERENCE_REJECTED: _ClassVar[ValidateRequestBytesResponse.Verdict]
        VERDICT_MISSING_FRAME: _ClassVar[ValidateRequestBytesResponse.Verdict]

    VERDICT_UNSPECIFIED: ValidateRequestBytesResponse.Verdict
    VERDICT_EQUAL: ValidateRequestBytesResponse.Verdict
    VERDICT_DIFFERENT: ValidateRequestBytesResponse.Verdict
    VERDICT_BAD_FRAME: ValidateRequestBytesResponse.Verdict
    VERDICT_REFERENCE_REJECTED: ValidateRequestBytesResponse.Verdict
    VERDICT_MISSING_FRAME: ValidateRequestBytesResponse.Verdict
    VERDICT_FIELD_NUMBER: _ClassVar[int]
    DIFFERENCES_FIELD_NUMBER: _ClassVar[int]
    EXEMPTED_PATHS_FIELD_NUMBER: _ClassVar[int]
    DETAIL_FIELD_NUMBER: _ClassVar[int]
    REFERENCE_STATUS_CODE_FIELD_NUMBER: _ClassVar[int]
    REFERENCE_STATUS_MESSAGE_FIELD_NUMBER: _ClassVar[int]
    verdict: ValidateRequestBytesResponse.Verdict
    differences: _containers.RepeatedCompositeFieldContainer[FieldDifference]
    exempted_paths: _containers.RepeatedScalarFieldContainer[str]
    detail: str
    reference_status_code: int
    reference_status_message: str
    def __init__(
        self,
        verdict: _Optional[_Union[ValidateRequestBytesResponse.Verdict, str]] = ...,
        differences: _Optional[_Iterable[_Union[FieldDifference, _Mapping]]] = ...,
        exempted_paths: _Optional[_Iterable[str]] = ...,
        detail: _Optional[str] = ...,
        reference_status_code: _Optional[int] = ...,
        reference_status_message: _Optional[str] = ...,
    ) -> None: ...

class GetTemplateRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class GetTemplateResponse(_message.Message):
    __slots__ = ("directory", "request_template", "fields_json", "response_sample")
    DIRECTORY_FIELD_NUMBER: _ClassVar[int]
    REQUEST_TEMPLATE_FIELD_NUMBER: _ClassVar[int]
    FIELDS_JSON_FIELD_NUMBER: _ClassVar[int]
    RESPONSE_SAMPLE_FIELD_NUMBER: _ClassVar[int]
    directory: str
    request_template: bytes
    fields_json: str
    response_sample: bytes
    def __init__(
        self,
        directory: _Optional[str] = ...,
        request_template: _Optional[bytes] = ...,
        fields_json: _Optional[str] = ...,
        response_sample: _Optional[bytes] = ...,
    ) -> None: ...
