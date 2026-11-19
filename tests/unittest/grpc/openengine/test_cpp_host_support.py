# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Template bundle and ValidateRequestBytes of the C++ OpenEngine host's launcher side.

The LLM is the real LLM class without a model: its request-building methods run, and the
executor is never reached, so the references here go through the Python host's Generate path.
"""

import asyncio
import json
import math
import os
import pickle
import stat
from types import SimpleNamespace
from typing import Any

import pytest

grpc = pytest.importorskip(  # noqa: E402
    "grpc", reason='gRPC runtime not installed (pip install "grpcio>=1.73.1,<2")'
)
pytest.importorskip("grpc_health", reason="gRPC health runtime not installed")

from tensorrt_llm.executor.request import GenerationRequest  # noqa: E402
from tensorrt_llm.executor.utils import get_frontend_id, namespace_client_id  # noqa: E402
from tensorrt_llm.grpc.openengine import cpp_host  # noqa: E402
from tensorrt_llm.grpc.openengine._private_generated import (  # noqa: E402
    cpp_host_support_pb2,
    cpp_host_support_pb2_grpc,
)
from tensorrt_llm.grpc.openengine.bindings import generation_pb2  # noqa: E402
from tensorrt_llm.llmapi.llm import LLM  # noqa: E402
from tensorrt_llm.sampling_params import _SAMPLING_PARAMS_FIELDS, SamplingParams  # noqa: E402

pytestmark = pytest.mark.cpu_only

Verdict = cpp_host_support_pb2.ValidateRequestBytesResponse.Verdict
HMAC_KEY = bytes(range(32))
END_ID = 2
GENERATION_EOS = [7, END_ID, 9]
MODEL = "test-model"


class _Tokenizer:
    eos_token_id = END_ID
    pad_token_id = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]


def _make_llm(**arg_overrides: Any) -> LLM:
    """An LLM object with the attributes its request-building methods read, and no engine."""
    llm = object.__new__(LLM)
    llm._executor = None
    llm._encode_only = False
    llm._post_processor_hook = None
    llm._tokenizer = _Tokenizer()
    llm._hf_model_config = None
    llm._generation_config = SimpleNamespace(eos_token_id=list(GENERATION_EOS))
    llm._generation_config_explicit_values = {}
    args = dict(
        backend="pytorch",
        generation_config="trtllm",
        reasoning_parser=None,
        stream_interval=1,
        return_perf_metrics=False,
        enable_chunked_prefill=False,
        max_num_tokens=64,
        max_seq_len=128,
        max_batch_size=8,
        parallel_config=SimpleNamespace(cp_size=1),
        speculative_config=None,
        enable_return_routed_experts=False,
        guided_decoding_backend=None,
        num_serve_frontends=2,
    )
    args.update(arg_overrides)
    llm.args = SimpleNamespace(**args)
    return llm


def _support(**arg_overrides: Any) -> cpp_host.CppHostSupport:
    return cpp_host.CppHostSupport(_make_llm(**arg_overrides), MODEL, HMAC_KEY)


def _request(**fields: Any) -> generation_pb2.GenerateRequest:
    request = generation_pb2.GenerateRequest(
        request_id="r-1", model=MODEL, token_ids=generation_pb2.TokenIds(ids=[11, 12, 13])
    )
    for name, value in fields.items():
        if name == "sampling":
            request.sampling.CopyFrom(generation_pb2.SamplingParams(**value))
        elif name == "stopping":
            request.stopping.CopyFrom(value)
        elif name == "cache_salt":
            request.kv.cache_salt = value
        elif name == "detokenize":
            request.extra.fields["detokenize"].bool_value = value
        elif name == "token_ids":
            request.token_ids.CopyFrom(value)
        else:
            setattr(request, name, value)
    return request


def _stopping(*stop_ids: int, **fields: Any) -> generation_pb2.StoppingOptions:
    return generation_pb2.StoppingOptions(
        conditions=[generation_pb2.StopCondition(stop_token_id=i) for i in stop_ids], **fields
    )


async def _python_frame(
    support: cpp_host.CppHostSupport,
    request: generation_pb2.GenerateRequest,
    metadata=(),
    counter: int = 99,
    mutate=None,
) -> bytes:
    """A frame as a correct C++ host would send it, built by the Python host's own path."""
    reference = await support._builder.build(
        cpp_host.with_cpp_host_defaults(request),
        metadata,
        client_id=namespace_client_id(cpp_host.CPP_HOST_FRONTEND_ID, counter),
    )
    assert reference.payload is not None, reference.message
    payload = reference.payload
    if mutate is not None:
        obj = pickle.loads(payload)
        mutate(obj)
        payload = pickle.dumps(obj)
    return cpp_host.sign_frame(payload, HMAC_KEY)


def _run(coro):
    return asyncio.run(coro)


def test_template_bundle_is_private_and_self_describing(tmp_path) -> None:
    """The bundle holds the template, the field table and a response sample, owner-only."""
    support = _support()
    directory = _run(support.write_bundle(str(tmp_path)))
    try:
        assert stat.S_IMODE(os.stat(directory).st_mode) == 0o700
        names = sorted(os.listdir(directory))
        assert names == sorted(
            [cpp_host.FIELDS_FILE, cpp_host.REQUEST_TEMPLATE_FILE, cpp_host.RESPONSE_SAMPLE_FILE]
        )
        for name in names:
            assert stat.S_IMODE(os.stat(os.path.join(directory, name)).st_mode) == 0o600
        with open(os.path.join(directory, cpp_host.FIELDS_FILE)) as file:
            fields = json.load(file)
        with open(os.path.join(directory, cpp_host.REQUEST_TEMPLATE_FILE), "rb") as file:
            payload = file.read()
    finally:
        support.close()
    assert not os.path.exists(directory)

    assert fields["schema"] == cpp_host.TEMPLATE_SCHEMA
    assert fields["pickle_protocol"] == payload[1] == pickle.DEFAULT_PROTOCOL
    template = pickle.loads(payload)
    assert type(template) is GenerationRequest
    assert template.prompt_token_ids == list(cpp_host.TEMPLATE_PROMPT_TOKEN_IDS)
    assert template.streaming is True
    assert get_frontend_id(template.id) == cpp_host.CPP_HOST_FRONTEND_ID
    sampling = template.sampling_params
    # The C++ host does not detokenize; generation_config eos ids other than end_id are stop ids.
    assert sampling.detokenize is False
    assert sampling.end_id == END_ID and sampling.pad_id == END_ID
    assert sampling.stop_token_ids == [7, 9]
    assert sampling.max_tokens is None
    assert sampling._request_provided_fields == frozenset()

    assert fields["request"]["class"] == "tensorrt_llm.executor.request.GenerationRequest"
    assert fields["request"]["state_keys"] == list(template.__getstate__())
    assert ["tensorrt_llm.executor.request", "GenerationRequest"] in fields["request"]["globals"]
    assert fields["request"]["prompt_token_ids"]["tag"] == GenerationRequest._I32
    assert fields["sampling_params"]["reduce"] == [
        "tensorrt_llm.sampling_params",
        "_restore_sampling_params",
    ]
    described = fields["sampling_params"]["fields"]
    assert [f["name"] for f in described] == list(_SAMPLING_PARAMS_FIELDS)
    assert [f["index"] for f in described] == list(range(len(_SAMPLING_PARAMS_FIELDS)))
    by_name = {f["name"]: f["value"] for f in described}
    assert by_name["temperature"] == {"type": "float", "value": 1.0}
    assert by_name["top_k"] == {"type": "int", "value": 0}
    assert by_name["detokenize"] == {"type": "bool", "value": False}
    model = fields["model"]
    assert model["end_id"] == END_ID
    assert model["generation_config_eos_token_ids"] == GENERATION_EOS
    assert model["max_num_tokens"] == 64 and model["enable_chunked_prefill"] is False
    assert model["return_perf_metrics"] is False and model["stream_interval"] == 1
    assert set(fields["exempt_fields"]) == set(cpp_host.EXEMPT_FIELDS)


def test_response_sample_registers_the_lane_classes(tmp_path) -> None:
    """The sample covers LlmResponse, ResponseWrapper and ErrorResponse with a RequestError."""
    support = _support()
    directory = _run(support.write_bundle(str(tmp_path)))
    try:
        with open(os.path.join(directory, cpp_host.FIELDS_FILE)) as file:
            fields = json.load(file)
        with open(os.path.join(directory, cpp_host.RESPONSE_SAMPLE_FILE), "rb") as file:
            sample = pickle.loads(file.read())
    finally:
        support.close()
    elements = fields["response"]["elements"]
    assert "tensorrt_llm._torch.pyexecutor.llm_request.LlmResponse" in elements
    assert "tensorrt_llm.executor.result.ResponseWrapper" in elements
    assert elements[-1] == "tensorrt_llm.executor.utils.ErrorResponse"
    names = {tuple(name) for name in fields["response"]["globals"]}
    for name in [
        ("tensorrt_llm._torch.pyexecutor.llm_request", "LlmResponse"),
        ("tensorrt_llm._torch.pyexecutor.llm_request", "LlmResult"),
        ("tensorrt_llm._torch.pyexecutor.llm_request", "PyResult"),
        ("tensorrt_llm._torch.pyexecutor.llm_request", "PyResult.Diff"),
        ("tensorrt_llm.executor.utils", "ErrorResponse"),
        ("tensorrt_llm.executor.utils", "RequestError"),
    ]:
        assert name in names
    assert isinstance(sample, list)
    final = [item for item in sample if type(item).__name__ == "LlmResponse"][-1]
    assert isinstance(final.result._result, bytes)
    assert final.result.is_final is True
    assert get_frontend_id(final.client_id) == cpp_host.CPP_HOST_FRONTEND_ID


def _validate(support, request, frame, metadata=()):
    return _run(support.validate(request, frame, metadata))


@pytest.mark.parametrize(
    ("request_fields", "metadata"),
    [
        ({}, ()),
        ({"detokenize": False}, ()),
        (
            {
                "sampling": dict(
                    temperature=0.7,
                    top_p=0.9,
                    top_k=40,
                    min_p=0.05,
                    frequency_penalty=0.1,
                    presence_penalty=0.2,
                    repetition_penalty=1.1,
                    seed=12345,
                    num_sequences=1,
                )
            },
            (),
        ),
        ({"sampling": dict(temperature=0.0, top_k=1)}, ()),
        ({"stopping": _stopping(5, 7, 5, max_tokens=33, min_tokens=2, ignore_eos=False)}, ()),
        ({"stopping": _stopping(include_stop_in_output=True, ignore_eos=True)}, ()),
        ({"cache_salt": "salt-é"}, ()),
        ({}, (("traceparent", "00-abc-def-01"), ("tracestate", "k=v"), ("x-other", "1"))),
    ],
)
def test_frames_built_like_the_python_host_validate_equal(request_fields, metadata) -> None:
    """A frame carrying what the Python host builds has no differences (negative control)."""
    support = _support()
    request = _request(**request_fields)
    frame = _run(_python_frame(support, request, metadata))
    response = _validate(support, request, frame, metadata)
    assert response.verdict == Verdict.VERDICT_EQUAL, list(response.differences)
    assert "id" in response.exempted_paths


def test_template_frame_validates_against_the_template_request(tmp_path) -> None:
    """The template is itself the C++ host's frame for the canonical request."""
    support = _support()
    directory = _run(support.write_bundle(str(tmp_path)))
    try:
        with open(os.path.join(directory, cpp_host.REQUEST_TEMPLATE_FILE), "rb") as file:
            payload = file.read()
    finally:
        support.close()
    response = _validate(
        support, cpp_host.template_request(MODEL), cpp_host.sign_frame(payload, HMAC_KEY)
    )
    assert response.verdict == Verdict.VERDICT_EQUAL, list(response.differences)


def _set_sampling(name: str, value: Any):
    def mutate(request: GenerationRequest) -> None:
        setattr(request.sampling_params, name, value)

    return mutate


def _set_tokens(request: GenerationRequest) -> None:
    request.prompt_token_ids = [11, 12, 14]


@pytest.mark.parametrize(
    ("request_fields", "mutate", "path"),
    [
        ({}, _set_sampling("top_k", 1), "sampling_params.top_k"),
        ({}, _set_sampling("temperature", 1), "sampling_params.temperature"),
        ({}, _set_sampling("detokenize", True), "sampling_params.detokenize"),
        ({}, _set_sampling("stop_token_ids", [7]), "sampling_params.stop_token_ids.<len>"),
        ({}, _set_sampling("max_tokens", 16), "sampling_params.max_tokens"),
        (
            {"sampling": dict(seed=1)},
            _set_sampling("_request_provided_fields", frozenset()),
            "sampling_params._request_provided_fields",
        ),
        ({}, _set_tokens, "_prompt_token_ids[1][2]"),
        ({}, lambda r: setattr(r, "streaming", False), "streaming"),
        ({}, lambda r: setattr(r, "cache_salt", "x"), "cache_salt"),
        ({}, lambda r: setattr(r, "trace_headers", {"traceparent": "t"}), "trace_headers"),
    ],
)
def test_a_changed_field_is_reported(request_fields, mutate, path) -> None:
    """Positive control: one wrong field is reported at its path, and nothing else."""
    support = _support()
    request = _request(**request_fields)
    frame = _run(_python_frame(support, request, mutate=mutate))
    response = _validate(support, request, frame)
    assert response.verdict == Verdict.VERDICT_DIFFERENT
    assert [d.path for d in response.differences] == [path]


def test_frame_outside_the_frontend_namespace_is_reported() -> None:
    support = _support()
    request = _request()
    frame = _run(_python_frame(support, request, mutate=lambda r: setattr(r, "id", 5)))
    response = _validate(support, request, frame)
    assert response.verdict == Verdict.VERDICT_DIFFERENT
    assert [d.path for d in response.differences] == ["id.<frontend>"]


def test_unset_detokenize_means_false_for_the_cpp_host() -> None:
    """The Python host's own default (detokenize=True) is a difference for the C++ host."""
    support = _support()
    request = _request()
    reference = _run(support._builder.build(request))
    assert pickle.loads(reference.payload).sampling_params.detokenize is True
    response = _validate(support, request, cpp_host.sign_frame(reference.payload, HMAC_KEY))
    assert [d.path for d in response.differences] == ["sampling_params.detokenize"]


class _Exploit:
    def __reduce__(self):
        return (os.getpid, ())


def test_bad_frames_are_rejected_before_or_while_unpickling() -> None:
    support = _support()
    request = _request()
    frame = _run(_python_frame(support, request))
    payload = frame[: -len(cpp_host.sign_frame(b"", HMAC_KEY))]

    tampered = bytearray(frame)
    tampered[5] ^= 1
    response = _validate(support, request, bytes(tampered))
    assert response.verdict == Verdict.VERDICT_BAD_FRAME
    assert "HMAC" in response.detail

    response = _validate(support, request, cpp_host.sign_frame(payload, b"\x01" * 32))
    assert response.verdict == Verdict.VERDICT_BAD_FRAME

    response = _validate(support, request, cpp_host.sign_frame(pickle.dumps(_Exploit()), HMAC_KEY))
    assert response.verdict == Verdict.VERDICT_BAD_FRAME
    assert "posix.getpid" in response.detail or "os.getpid" in response.detail

    response = _validate(support, request, cpp_host.sign_frame(payload[:-7], HMAC_KEY))
    assert response.verdict == Verdict.VERDICT_BAD_FRAME

    response = _validate(support, request, b"")
    assert response.verdict == Verdict.VERDICT_MISSING_FRAME


@pytest.mark.parametrize(
    ("request_fields", "status"),
    [
        ({"request_id": ""}, grpc.StatusCode.INVALID_ARGUMENT),
        ({"model": ""}, grpc.StatusCode.INVALID_ARGUMENT),
        ({"sampling": dict(top_p=2.0)}, grpc.StatusCode.INVALID_ARGUMENT),
        ({"sampling": dict(temperature=math.inf)}, grpc.StatusCode.INVALID_ARGUMENT),
        ({"sampling": dict(num_sequences=0)}, grpc.StatusCode.INVALID_ARGUMENT),
        ({"cache_salt": "s" * 257}, grpc.StatusCode.INVALID_ARGUMENT),
        # Without chunked prefill a prompt longer than max_num_tokens is a RequestError.
        ({"token_ids": generation_pb2.TokenIds(ids=[1] * 65)}, grpc.StatusCode.INTERNAL),
    ],
)
def test_the_python_hosts_rejection_is_reported(request_fields, status) -> None:
    """The reference's status lets the C++ host's own rejections be checked (V-07)."""
    support = _support()
    request = _request(**request_fields)
    response = _validate(support, request, b"")
    assert response.verdict == Verdict.VERDICT_REFERENCE_REJECTED
    assert response.reference_status_code == status.value[0]
    assert response.reference_status_message


def test_compare_requests_is_strict_about_floats_and_types() -> None:
    def request_with(**sampling: Any) -> GenerationRequest:
        # Assigned after construction: SamplingParams validation rejects NaN.
        sampling_params = SamplingParams()
        for name, value in sampling.items():
            setattr(sampling_params, name, value)
        return GenerationRequest([1, 2], sampling_params=sampling_params)

    differences, exempted = cpp_host.compare_requests(
        request_with(temperature=math.nan), request_with(temperature=math.nan)
    )
    assert differences == []
    assert exempted == ["id", "arrival_time"]
    differences, _ = cpp_host.compare_requests(
        request_with(temperature=0.0), request_with(temperature=-0.0)
    )
    assert [d.path for d in differences] == ["sampling_params.temperature"]
    differences, _ = cpp_host.compare_requests(request_with(top_k=1), request_with(top_k=1.0))
    assert [d.path for d in differences] == ["sampling_params.top_k"]


def test_service_over_grpc(tmp_path) -> None:
    """Both RPCs answer on a real server, as the C++ host calls them."""

    async def scenario():
        support = _support()
        await support.write_bundle(str(tmp_path))
        server = grpc.aio.server()
        support.add_to_server(server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                stub = cpp_host_support_pb2_grpc.CppHostSupportStub(channel)
                template = await stub.GetTemplate(cpp_host_support_pb2.GetTemplateRequest())
                request = _request(stopping=_stopping(5, max_tokens=4))
                metadata = (("traceparent", "00-1-2-01"),)
                frame = await _python_frame(support, request, metadata)
                result = await stub.ValidateRequestBytes(
                    cpp_host_support_pb2.ValidateRequestBytesRequest(
                        request=request,
                        frame=frame,
                        metadata=[
                            cpp_host_support_pb2.MetadataEntry(key=k, value=v) for k, v in metadata
                        ],
                    )
                )
        finally:
            await server.stop(None)
            support.close()
        return template, result

    template, result = _run(scenario())
    assert template.directory.startswith(str(tmp_path))
    assert json.loads(template.fields_json)["schema"] == cpp_host.TEMPLATE_SCHEMA
    assert type(pickle.loads(template.request_template)) is GenerationRequest
    assert isinstance(pickle.loads(template.response_sample), list)
    assert result.verdict == Verdict.VERDICT_EQUAL, list(result.differences)
