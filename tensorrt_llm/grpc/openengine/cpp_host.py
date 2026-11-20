# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launcher side of the C++ OpenEngine host (``trtllm-openengine-host``).

With ``trtllm-serve --grpc --grpc-protocol openengine --openengine-host-impl cpp`` this
process stays frontend 0: it loads the model and owns the engine, but serves only a loopback
port. The C++ host is attached frontend 1. It owns the public port and turns each
``Generate`` into the same pickled ``GenerationRequest`` the Python host sends to rank 0,
starting from a template that this module writes before the C++ host starts.

This module:

* checks the launcher configuration the C++ host relies on;
* writes the template bundle: the pickled request template, a JSON field table, and a
  pickled sample of the responses rank 0 sends on a lane;
* serves ``trtllm.private.v1.CppHostSupport`` on the loopback port. Its
  ``ValidateRequestBytes`` builds the request through the Python host's own ``Generate``
  path, stopping just before submission, and compares it field by field with the bytes the
  C++ host would send;
* builds the C++ host's command line.
"""

from __future__ import annotations

import asyncio
import dataclasses
import enum
import hashlib
import hmac
import io
import json
import math
import os
import pickle  # nosec B403 - frames are HMAC-verified and unpickled with a class allowlist
import shlex
import shutil
import sys
import tempfile
import warnings
from collections.abc import Iterable, Mapping, Sequence
from contextlib import aclosing
from typing import Any, NamedTuple

import grpc

from tensorrt_llm.executor.executor import GenerationExecutor
from tensorrt_llm.executor.request import DEFAULT_REQUEST_PRIORITY, GenerationRequest
from tensorrt_llm.executor.utils import FRONTEND_ID_SHIFT, get_frontend_id, namespace_client_id
from tensorrt_llm.sampling_params import (
    _RECORDED_REQUEST_FIELDS,
    _SAMPLING_PARAMS_FIELDS,
    SamplingParams,
)

from .bindings import generation_pb2
from .kv_events import _format_host_port
from .request_mapping import _DETOKENIZE_EXTRA_KEY, _MAX_STOP_CONDITIONS, _SAMPLING_DEFAULTS
from .servicer import OpenEngineInferenceServicer

# The generated bindings carry the same Protobuf 5 gencode as the OpenEngine schema bindings,
# so they warn the same way on a Protobuf 6 runtime (see bindings.py).
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"^Protobuf gencode version .* is exactly one major version older than the "
        r"runtime version .* at trtllm/private/v1/cpp_host_support\.proto\.",
        category=UserWarning,
    )
    from ._private_generated import cpp_host_support_pb2, cpp_host_support_pb2_grpc

__all__ = [
    "CPP_HOST_ARGS_ENV",
    "CPP_HOST_BIN_ENV",
    "CPP_HOST_FRONTEND_ID",
    "CPP_HOST_NUM_FRONTENDS",
    "EXEMPT_FIELDS",
    "HOST_IMPL_CPP",
    "HOST_IMPL_PYTHON",
    "HOST_IMPLS",
    "CppHostSupport",
    "ReferenceRequestBuilder",
    "check_cpp_host_llm_args",
    "compare_requests",
    "cpp_host_command",
    "resolve_cpp_host_binary",
    "resolve_cpp_host_num_frontends",
]

HOST_IMPL_PYTHON = "python"
HOST_IMPL_CPP = "cpp"
HOST_IMPLS = (HOST_IMPL_PYTHON, HOST_IMPL_CPP)

CPP_HOST_BIN_ENV = "TLLM_OPENENGINE_CPP_HOST_BIN"
"""Path of the C++ host executable; defaults to ``trtllm-openengine-host`` on PATH."""
CPP_HOST_ARGS_ENV = "TLLM_OPENENGINE_CPP_HOST_ARGS"
"""Extra C++ host arguments (shell syntax), e.g. ``--grpc-threads 8 --diag-out /tmp/d1``."""
CPP_HOST_BINARY = "trtllm-openengine-host"
CPP_HOST_NUM_FRONTENDS = 2
CPP_HOST_FRONTEND_ID = 1
PRIVATE_HOST = "127.0.0.1"
"""The launcher's OpenEngine server binds here, on an ephemeral port, in cpp mode."""

# The C++ host's own flags for what the launcher decides; extra arguments may not repeat them.
_LAUNCHER_OWNED_FLAGS = ("--listen", "--launcher-endpoint", "--template")

TEMPLATE_SCHEMA = "trtllm-openengine-cpp-host-template/1"
REQUEST_TEMPLATE_FILE = "request_template.pkl"
RESPONSE_SAMPLE_FILE = "response_sample.pkl"
FIELDS_FILE = "fields.json"
TEMPLATE_REQUEST_ID = "trtllm-cpp-host-template"
TEMPLATE_PROMPT_TOKEN_IDS = (1, 2, 3, 4)
_HMAC_DIGEST_SIZE = hashlib.sha256().digest_size
# Globals a valid pickle of the template's objects may name at other protocols (protocol 2
# spells frozensets and bytes with them), beyond those the reference itself names.
_PROTOCOL_GLOBALS = frozenset(
    {("builtins", "frozenset"), ("builtins", "set"), ("_codecs", "encode")}
)

EXEMPT_FIELDS: Mapping[str, str] = {
    "id": (
        "client id: each host numbers its own requests; the C++ host's must be in the "
        "frontend 1 namespace, which is checked separately"
    ),
    "arrival_time": "steady-clock time of submission; set only when return_perf_metrics is on",
}
"""State paths ValidateRequestBytes does not compare, with the reason."""


def resolve_cpp_host_num_frontends(llm_args: dict[str, Any], *, requested: bool) -> None:
    """Set num_serve_frontends for cpp mode, rejecting an explicit other value.

    Args:
        llm_args: LLM arguments; ``num_serve_frontends`` is set to 2.
        requested: Whether the user gave num_serve_frontends (CLI, YAML or --set).

    Raises:
        ValueError: The user asked for a frontend count other than 2.
    """
    value = llm_args.get("num_serve_frontends", 1)
    if requested and value != CPP_HOST_NUM_FRONTENDS:
        raise ValueError(
            f"--openengine-host-impl cpp runs exactly {CPP_HOST_NUM_FRONTENDS} frontends "
            f"(this launcher and the C++ host), got num_serve_frontends={value}"
        )
    llm_args["num_serve_frontends"] = CPP_HOST_NUM_FRONTENDS


def check_cpp_host_llm_args(llm_args: Mapping[str, Any], *, perf_metrics_enabled: bool) -> None:
    """Reject launcher settings under which the C++ host's request template is wrong.

    Raises:
        ValueError: Lists every unmet requirement.
    """
    problems = []
    if llm_args.get("num_serve_frontends", 1) != CPP_HOST_NUM_FRONTENDS:
        problems.append(f"num_serve_frontends={CPP_HOST_NUM_FRONTENDS}")
    if llm_args.get("num_postprocess_workers", 0):
        problems.append("num_postprocess_workers=0 (responses must reach the frontend lanes)")
    if llm_args.get("orchestrator_type") is not None:
        problems.append("no orchestrator_type (the classic IPC executor path)")
    if llm_args.get("enable_resource_governor"):
        problems.append("enable_resource_governor off")
    if llm_args.get("return_perf_metrics") or perf_metrics_enabled:
        problems.append("return_perf_metrics off and no perf_metrics_output_dir")
    if llm_args.get("skip_tokenizer_init"):
        problems.append("a tokenizer (skip_tokenizer_init off)")
    if llm_args.get("speculative_config") is not None:
        problems.append(
            "no speculative decoding (speculative_config unset; the C++ host does not apply "
            "the request rules of speculative decoding)"
        )
    if problems:
        raise ValueError("--openengine-host-impl cpp requires " + "; ".join(problems))


def resolve_cpp_host_binary(environ: Mapping[str, str] | None = None) -> str:
    """Absolute path of the C++ host executable.

    Raises:
        FileNotFoundError: Neither TLLM_OPENENGINE_CPP_HOST_BIN nor PATH names an executable.
    """
    environ = os.environ if environ is None else environ
    path = environ.get(CPP_HOST_BIN_ENV) or shutil.which(CPP_HOST_BINARY)
    if not path:
        raise FileNotFoundError(
            f"--openengine-host-impl cpp needs the C++ host: set {CPP_HOST_BIN_ENV} or put "
            f"{CPP_HOST_BINARY} on PATH"
        )
    path = os.path.abspath(path)
    if not (os.path.isfile(path) and os.access(path, os.X_OK)):
        raise FileNotFoundError(f"C++ OpenEngine host {path} is not an executable file")
    return path


def cpp_host_command(
    binary: str,
    *,
    listen: tuple[str, int],
    launcher_port: int,
    template_dir: str,
    extra_args: Sequence[str] | None = None,
) -> list[str]:
    """The C++ host's command line.

    Args:
        binary: The executable.
        listen: Public host and port the C++ host serves.
        launcher_port: The launcher's loopback port.
        template_dir: Directory of the template bundle.
        extra_args: Further arguments; defaults to TLLM_OPENENGINE_CPP_HOST_ARGS.

    Raises:
        ValueError: ``extra_args`` repeats a flag the launcher sets.
    """
    if extra_args is None:
        extra_args = shlex.split(os.environ.get(CPP_HOST_ARGS_ENV, ""))
    for arg in extra_args:
        if arg.split("=", 1)[0] in _LAUNCHER_OWNED_FLAGS:
            raise ValueError(f"{CPP_HOST_ARGS_ENV} must not set {arg.split('=', 1)[0]}")
    return [
        binary,
        "--listen",
        _format_host_port(*listen),
        "--launcher-endpoint",
        _format_host_port(PRIVATE_HOST, launcher_port),
        "--template",
        template_dir,
        *extra_args,
    ]


class _RequestCaptured(ValueError):
    """Raised by _CaptureExecutor.submit once the request is built; nothing is sent.

    A ValueError so the inference servicer turns it into an abort without logging an engine
    error; ReferenceRequestBuilder tells it apart from a real rejection by the capture.
    """


class _CaptureExecutor:
    """Executor stand-in: GenerationExecutor.generate_async up to the proxy's submit.

    ``submit`` does what the proxy does before the request leaves the process: it sets the
    client id and pickles the request as the IPC queue does (``pickle.dumps`` at the default
    protocol). It then raises instead of sending.
    """

    generate_async = GenerationExecutor.generate_async

    def __init__(self, client_id: int) -> None:
        self.client_id = client_id
        self.request: GenerationRequest | None = None
        self.payload: bytes | None = None

    def is_shutdown(self) -> bool:
        return False

    def _maybe_initialize_iteration_results(self) -> None:
        pass

    def submit(self, request: GenerationRequest) -> None:
        request.set_id(self.client_id)
        self.payload = pickle.dumps(request)
        self.request = request
        raise _RequestCaptured("request captured before submission")


class _CaptureLlmView:
    """The served LLM, with its executor replaced while a reference request is built.

    ``generate_async`` runs the LLM class's own method on this view, so every step before
    submission (sampling-parameter preparation, preprocessing, argument checks, request
    construction) is the Python host's code; everything but ``_executor`` resolves to the LLM.
    """

    def __init__(self, llm: Any) -> None:
        self._target = llm
        self._executor: _CaptureExecutor | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)

    def generate_async(self, *args: Any, **kwargs: Any) -> Any:
        return type(self._target).generate_async(self, *args, **kwargs)


class _Metadatum(NamedTuple):
    key: str
    value: str


class _ReferenceAborted(Exception):
    """The reference Generate call ended with a status."""


class _ReferenceContext:
    """The servicer context of a reference Generate call: metadata in, status out."""

    def __init__(self, metadata: Iterable[tuple[str, str]]) -> None:
        self._metadata = tuple(_Metadatum(key, value) for key, value in metadata)
        self.status: grpc.StatusCode | None = None
        self.details: str | None = None

    def invocation_metadata(self) -> tuple[_Metadatum, ...]:
        return self._metadata

    def cancelled(self) -> bool:
        return False

    def code(self) -> grpc.StatusCode | None:
        return self.status

    def time_remaining(self) -> float | None:
        return None

    def add_done_callback(self, callback: Any) -> None:
        pass

    async def abort(self, code: grpc.StatusCode, details: str) -> None:
        self.status = code
        self.details = details
        raise _ReferenceAborted(details)


class _RecordingUnpickler(pickle.Unpickler):
    """Unpickles trusted bytes and records every global they name."""

    def __init__(self, data: bytes) -> None:
        super().__init__(io.BytesIO(data))
        self.globals: set[tuple[str, str]] = set()

    def find_class(self, module: str, name: str) -> Any:
        self.globals.add((module, name))
        return super().find_class(module, name)


class _AllowlistUnpickler(pickle.Unpickler):
    """Unpickles only the globals a locally built reference named."""

    def __init__(self, data: bytes, allowed: frozenset[tuple[str, str]]) -> None:
        super().__init__(io.BytesIO(data))
        self._allowed = allowed

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in self._allowed:
            raise pickle.UnpicklingError(f"global {module}.{name} is not allowed")
        return super().find_class(module, name)


def _pickle_globals(data: bytes) -> tuple[Any, frozenset[tuple[str, str]]]:
    """Unpickle trusted ``data``; return the object and the globals it names."""
    unpickler = _RecordingUnpickler(data)
    obj = unpickler.load()
    return obj, frozenset(unpickler.globals)


@dataclasses.dataclass(frozen=True)
class ReferenceRequest:
    """What the Python host builds for one GenerateRequest.

    Exactly one of ``payload`` (accepted) and ``status`` (rejected) is set. ``request`` is
    ``payload`` unpickled, i.e. the request as rank 0 receives it, and ``globals`` are the
    globals ``payload`` names.
    """

    request: GenerationRequest | None = None
    payload: bytes | None = None
    globals: frozenset[tuple[str, str]] = frozenset()
    status: grpc.StatusCode | None = None
    message: str = ""


class ReferenceRequestBuilder:
    """Builds requests through the Python host's Generate path without submitting them.

    It owns an OpenEngineInferenceServicer over a _CaptureLlmView of the served LLM, so
    request validation, sampling-parameter mapping, metadata handling and
    ``LLM.generate_async`` are the code the Python host runs. Calls are serialized.
    """

    def __init__(self, llm: Any, model: str) -> None:
        self._view = _CaptureLlmView(llm)
        self.servicer = OpenEngineInferenceServicer(self._view, model)
        self._lock = asyncio.Lock()

    async def build(
        self,
        request: generation_pb2.GenerateRequest,
        metadata: Iterable[tuple[str, str]] = (),
        client_id: int = namespace_client_id(CPP_HOST_FRONTEND_ID, 0),
    ) -> ReferenceRequest:
        """Build ``request`` as the Python host would, or report how it rejects it."""
        context = _ReferenceContext(metadata)
        async with self._lock:
            executor = _CaptureExecutor(client_id)
            self._view._executor = executor
            try:
                async with aclosing(self.servicer.Generate(request, context)) as responses:
                    async for _ in responses:
                        break
            except _ReferenceAborted:
                pass
            finally:
                self._view._executor = None
        if executor.payload is not None:
            decoded, names = _pickle_globals(executor.payload)
            return ReferenceRequest(decoded, executor.payload, names)
        if context.status is None:
            return ReferenceRequest(
                status=grpc.StatusCode.UNKNOWN,
                message="the Python host neither built nor rejected the request",
            )
        return ReferenceRequest(status=context.status, message=context.details or "")


def with_cpp_host_defaults(
    request: generation_pb2.GenerateRequest,
) -> generation_pb2.GenerateRequest:
    """``request`` with the C++ host's defaults for fields it leaves unset.

    The C++ host does not detokenize, so an unset ``extra.detokenize`` means false for it
    (the Python host's SamplingParams default is true). The reference is built from this
    copy so that ValidateRequestBytes checks the C++ host sets false.
    """
    if request.HasField("extra") and _DETOKENIZE_EXTRA_KEY in request.extra.fields:
        return request
    normalized = generation_pb2.GenerateRequest()
    normalized.CopyFrom(request)
    normalized.extra.fields[_DETOKENIZE_EXTRA_KEY].bool_value = False
    return normalized


class FieldDifference(NamedTuple):
    path: str
    expected: str
    actual: str


_MAX_REPR = 200


def _short_repr(value: Any) -> str:
    text = f"{type(value).__name__}: {value!r}"
    return text if len(text) <= _MAX_REPR else text[: _MAX_REPR - 3] + "..."


def _floats_equal(expected: float, actual: float) -> bool:
    if math.isnan(expected) or math.isnan(actual):
        return math.isnan(expected) and math.isnan(actual)
    return expected == actual and math.copysign(1.0, expected) == math.copysign(1.0, actual)


def _child(path: str, key: Any) -> str:
    if isinstance(key, int):
        return f"{path}[{key}]"
    return f"{path}.{key}" if path else str(key)


class _Comparison:
    def __init__(self, exempt: Mapping[str, str]) -> None:
        self._exempt = exempt
        self.differences: list[FieldDifference] = []
        self.exempted: list[str] = []

    def differ(self, path: str, expected: Any, actual: Any) -> None:
        self.differences.append(FieldDifference(path, _short_repr(expected), _short_repr(actual)))

    def compare(self, path: str, expected: Any, actual: Any) -> None:
        if path in self._exempt:
            self.exempted.append(path)
            return
        if type(expected) is not type(actual):
            self.differ(path, expected, actual)
        elif isinstance(expected, float):
            if not _floats_equal(expected, actual):
                self.differ(path, expected, actual)
        elif expected is None or isinstance(expected, (bool, int, str, bytes, enum.Enum)):
            if expected != actual:
                self.differ(path, expected, actual)
        elif isinstance(expected, (tuple, list)):
            self._compare_sequence(path, expected, actual)
        elif isinstance(expected, dict):
            self._compare_mapping(path, expected, actual)
        elif isinstance(expected, (set, frozenset)):
            if expected != actual:
                self.differ(path, sorted(expected, key=repr), sorted(actual, key=repr))
        elif isinstance(expected, GenerationRequest):
            self._compare_mapping(path, expected.__getstate__(), actual.__getstate__())
        elif isinstance(expected, SamplingParams):
            for name in _SAMPLING_PARAMS_FIELDS:
                self.compare(_child(path, name), getattr(expected, name), getattr(actual, name))
        elif hasattr(expected, "__dict__"):
            self._compare_mapping(path, vars(expected), vars(actual))
        elif expected != actual:
            self.differ(path, expected, actual)

    def _compare_sequence(self, path: str, expected: Sequence, actual: Sequence) -> None:
        if len(expected) != len(actual):
            self.differ(f"{path}.<len>", len(expected), len(actual))
        for index, (left, right) in enumerate(zip(expected, actual)):
            self.compare(_child(path, index), left, right)

    def _compare_mapping(self, path: str, expected: Mapping, actual: Mapping) -> None:
        for key, value in expected.items():
            if key in actual:
                self.compare(_child(path, key), value, actual[key])
            elif _child(path, key) not in self._exempt:
                self.differ(_child(path, key), value, "<missing>")
        for key in actual:
            if key not in expected and _child(path, key) not in self._exempt:
                self.differ(_child(path, key), "<missing>", actual[key])


def _decoded_prompt(state: dict[str, Any]) -> dict[str, Any]:
    """The request state with the int32 prompt buffer decoded, for readable differences."""
    tokens = state.get("_prompt_token_ids")
    if (
        type(tokens) is tuple
        and len(tokens) == 2
        and tokens[0] == GenerationRequest._I32
        and isinstance(tokens[1], bytes)
        and len(tokens[1]) % 4 == 0
    ):
        state = dict(state)
        words = memoryview(tokens[1]).cast("i")
        state["_prompt_token_ids"] = (tokens[0], [int(word) for word in words])
    return state


def compare_requests(
    expected: GenerationRequest,
    actual: GenerationRequest,
    exempt: Mapping[str, str] = EXEMPT_FIELDS,
) -> tuple[list[FieldDifference], list[str]]:
    """Compare two requests' pickled state field by field.

    Both are compared as rank 0 receives them, through ``__getstate__``: the prompt is the
    int32 buffer (decoded in native byte order, as rank 0 decodes it), and SamplingParams is
    compared field by field in dataclass order. Types must match exactly, so an int where
    the Python host has a float is a difference; NaN equals NaN and -0.0 differs from 0.0.

    Returns:
        The differences, and the exempted paths that were skipped.
    """
    comparison = _Comparison(exempt)
    if type(expected) is not type(actual):
        comparison.differ("<object>", expected, actual)
        return comparison.differences, comparison.exempted
    comparison._compare_mapping(
        "",
        _decoded_prompt(expected.__getstate__()),
        _decoded_prompt(actual.__getstate__()),
    )
    return comparison.differences, comparison.exempted


def _verify_frame(frame: bytes, hmac_key: bytes) -> bytes | None:
    """The pickle payload of ``frame``, or None when its HMAC does not verify."""
    if len(frame) <= _HMAC_DIGEST_SIZE:
        return None
    payload, digest = frame[:-_HMAC_DIGEST_SIZE], frame[-_HMAC_DIGEST_SIZE:]
    expected = hmac.new(hmac_key, payload, hashlib.sha256).digest()
    return payload if hmac.compare_digest(expected, digest) else None


def sign_frame(payload: bytes, hmac_key: bytes) -> bytes:
    """``payload`` followed by its HMAC-SHA256, the executor IPC frame layout."""
    return payload + hmac.new(hmac_key, payload, hashlib.sha256).digest()


def _type_name(value: Any) -> str:
    kind = type(value)
    if kind.__module__ == "builtins":
        return kind.__qualname__
    return f"{kind.__module__}.{kind.__qualname__}"


def _describe(value: Any) -> dict[str, Any]:
    """A JSON description of a template value: its Python type and its value."""
    described: dict[str, Any] = {"type": _type_name(value)}
    if isinstance(value, enum.Enum):
        described["value"] = value.value
    elif value is None or isinstance(value, (bool, int, str)):
        described["value"] = value
    elif isinstance(value, float):
        described["value"] = value if math.isfinite(value) else repr(value)
    elif isinstance(value, bytes):
        described["hex"] = value.hex()
    elif isinstance(value, (tuple, list)):
        described["items"] = [_describe(item) for item in value]
    elif isinstance(value, (set, frozenset)):
        described["items"] = [_describe(item) for item in sorted(value, key=repr)]
    elif isinstance(value, dict):
        described["items"] = [[_describe(k), _describe(v)] for k, v in value.items()]
    else:
        described["repr"] = repr(value)
    return described


# How the C++ host derives each request-dependent field. The semantics are those of the
# Python host's Generate path (request_mapping.sampling_params_from_request,
# LLM._prepare_sampling_params, SamplingParams._setup); ValidateRequestBytes checks them.
_PATCH_RULES: tuple[dict[str, Any], ...] = (
    {
        "path": "_prompt_token_ids",
        "source": "token_ids.ids",
        "rule": "(tag, int32 bytes in request.prompt_token_ids byteorder); tag kept verbatim",
    },
    {
        "path": "id",
        "source": "C++ host counter",
        "rule": "(1 << client_id.shift) | (counter & client_id.counter_mask)",
    },
    {
        "path": "trace_headers",
        "source": "metadata traceparent / tracestate",
        "rule": "dict of the keys present, insertion order of first arrival, last value wins; "
        "None when neither is present",
    },
    {"path": "cache_salt", "source": "kv.cache_salt", "rule": "str when set, else None"},
    {
        "path": "sampling_params.<name>",
        "source": "sampling.<name> for temperature, top_p, "
        "top_k, min_p, frequency_penalty, presence_penalty, repetition_penalty, seed",
        "rule": "request value when set, else the template value",
    },
    {
        "path": "sampling_params._request_provided_fields",
        "source": "sampling.* presence",
        "rule": "frozenset of the set sampling fields that are in model.recorded_request_fields",
    },
    {
        "path": "sampling_params.max_tokens",
        "source": "stopping.max_tokens",
        "rule": "int when set, else None",
    },
    {
        "path": "sampling_params.min_tokens",
        "source": "stopping.min_tokens",
        "rule": "int when set, else the template value",
    },
    {
        "path": "sampling_params.stop_token_ids",
        "source": "stopping.conditions[].stop_token_id",
        "rule": "request ids in order (duplicates kept), then each of "
        "model.generation_config_eos_token_ids that is not end_id and not already in the "
        "list; None when the result is empty",
    },
    {
        "path": "sampling_params.ignore_eos",
        "source": "stopping.ignore_eos",
        "rule": "bool when set, else the template value",
    },
    {
        "path": "sampling_params.include_stop_str_in_output",
        "source": "stopping.include_stop_in_output",
        "rule": "bool when set, else the template value",
    },
    {
        "path": "sampling_params.detokenize",
        "source": "extra.detokenize",
        "rule": "bool when set, else False (the C++ host does not detokenize)",
    },
)

_CONSTRAINTS: tuple[dict[str, str], ...] = (
    {"check": "request_id non-empty", "status": "INVALID_ARGUMENT"},
    {"check": "model non-empty", "status": "INVALID_ARGUMENT"},
    {"check": "exactly one of prompt or token_ids", "status": "INVALID_ARGUMENT"},
    {"check": "float sampling fields finite", "status": "INVALID_ARGUMENT"},
    {"check": "sampling value accepted by model.sampling_acceptance", "status": "UNIMPLEMENTED"},
    {"check": "sampling.num_sequences != 0 and <= max_num_sequences", "status": "INVALID_ARGUMENT"},
    {
        "check": "at most model.max_stop_conditions stopping conditions, each set",
        "status": "INVALID_ARGUMENT",
    },
    {"check": "extra.detokenize is a bool", "status": "INVALID_ARGUMENT"},
    {
        "check": "0 <= top_p <= 1, 0 <= min_p <= 1, temperature >= 0, top_k >= 0 (NaN fails)",
        "status": "INVALID_ARGUMENT",
    },
    {
        "check": "kv.cache_salt at most model.max_cache_salt_utf8_bytes UTF-8 bytes",
        "status": "INVALID_ARGUMENT",
    },
    {
        "check": "without chunked prefill: prompt_len / cp_size <= max_num_tokens",
        "status": "INTERNAL",
    },
)


def template_request(model: str) -> generation_pb2.GenerateRequest:
    """The canonical request the template is built from: token ids and nothing else."""
    return generation_pb2.GenerateRequest(
        request_id=TEMPLATE_REQUEST_ID,
        model=model,
        token_ids=generation_pb2.TokenIds(ids=TEMPLATE_PROMPT_TOKEN_IDS),
    )


def build_response_sample(client_id: int) -> list[Any]:
    """Responses as rank 0 puts them on a lane, one of each kind the C++ host decodes.

    A streaming LlmResponse with one new token, the final LlmResponse of the same request,
    a ResponseWrapper around it, and an ErrorResponse carrying a RequestError instance
    (rank 0 sends the exception object, not its text).
    """
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import executor as tllm_executor
    from tensorrt_llm.executor.result import ResponseWrapper
    from tensorrt_llm.executor.utils import ErrorResponse, RequestError

    request = LlmRequest(
        request_id=1,
        input_tokens=list(TEMPLATE_PROMPT_TOKEN_IDS),
        max_new_tokens=4,
        sampling_config=tllm_executor.SamplingConfig(),
        is_streaming=True,
        client_id=client_id,
    )
    request.add_new_token(TEMPLATE_PROMPT_TOKEN_IDS[0], 0)
    responses = [request.create_response()]
    request.finish_by_reason(tllm_executor.FinishReason.LENGTH)
    final = request.create_response()
    responses += [final, ResponseWrapper(final, logprobs=None, request_perf_metrics=None)]
    responses.append(ErrorResponse(client_id, RequestError("sample request error"), 1))
    return [response for response in responses if response is not None]


def _globals_list(names: Iterable[tuple[str, str]]) -> list[list[str]]:
    return [list(name) for name in sorted(names)]


def build_field_table(
    llm: Any,
    servicer: OpenEngineInferenceServicer,
    request: generation_pb2.GenerateRequest,
    reference: ReferenceRequest,
    sample: Sequence[Any],
    sample_globals: frozenset[tuple[str, str]],
) -> dict[str, Any]:
    """The JSON field table of the template bundle (see INTERFACE in the D1 work notes)."""
    from google.protobuf import json_format

    template = reference.request
    sampling_params = template.sampling_params
    args = getattr(llm, "args", None)
    parallel_config = getattr(args, "parallel_config", None)
    generation_config = getattr(llm, "_generation_config", None)
    eos_token_ids = getattr(generation_config, "eos_token_id", None)
    if isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]
    explicit_values = getattr(llm, "_generation_config_explicit_values", None) or {}
    declaration = servicer.request_capabilities.sampling_declaration()
    state = template.__getstate__()
    return {
        "schema": TEMPLATE_SCHEMA,
        "files": {
            "request_template": REQUEST_TEMPLATE_FILE,
            "response_sample": RESPONSE_SAMPLE_FILE,
        },
        "pickle_protocol": reference.payload[1],
        "python_version": list(sys.version_info[:3]),
        "template_request": json_format.MessageToDict(request, preserving_proto_field_name=True),
        "exempt_fields": dict(EXEMPT_FIELDS),
        "request": {
            "class": _type_name(template),
            "state_keys": list(state),
            "state": {
                key: _describe(value) for key, value in state.items() if key != "sampling_params"
            },
            "client_id": {
                "frontend_id": CPP_HOST_FRONTEND_ID,
                "shift": FRONTEND_ID_SHIFT,
                "counter_mask": (1 << FRONTEND_ID_SHIFT) - 1,
            },
            "prompt_token_ids": {
                "tag": GenerationRequest._I32,
                "dtype": "int32",
                "byteorder": sys.byteorder,
            },
            "globals": _globals_list(reference.globals),
        },
        "sampling_params": {
            "state_key": "sampling_params",
            "reduce": ["tensorrt_llm.sampling_params", "_restore_sampling_params"],
            "fields": [
                {"index": index, "name": name, "value": _describe(getattr(sampling_params, name))}
                for index, name in enumerate(_SAMPLING_PARAMS_FIELDS)
            ],
        },
        "patch": list(_PATCH_RULES),
        "constraints": list(_CONSTRAINTS),
        "model": {
            "end_id": sampling_params.end_id,
            "pad_id": sampling_params.pad_id,
            "generation_config_eos_token_ids": list(eos_token_ids or []),
            "generation_config": getattr(args, "generation_config", None),
            "generation_config_sampling_values": {
                key: value
                for key, value in explicit_values.items()
                if value is None or isinstance(value, (bool, int, float, str))
            },
            "protocol_sampling_defaults": {
                name: _SAMPLING_DEFAULTS[name] for name in ("temperature", "top_p", "top_k")
            },
            "recorded_request_fields": sorted(_RECORDED_REQUEST_FIELDS),
            "sampling_acceptance": declaration,
            "max_num_sequences": servicer.request_capabilities.max_num_sequences,
            "max_seq_len": getattr(args, "max_seq_len", None),
            "max_num_tokens": getattr(args, "max_num_tokens", None),
            "enable_chunked_prefill": getattr(args, "enable_chunked_prefill", None),
            "cp_size": getattr(parallel_config, "cp_size", None),
            "stream_interval": sampling_params._stream_interval,
            "return_perf_metrics": sampling_params.return_perf_metrics,
            "default_priority": DEFAULT_REQUEST_PRIORITY,
            "max_stop_conditions": _MAX_STOP_CONDITIONS,
            "max_cache_salt_utf8_bytes": GenerationRequest.MAX_CACHE_SALT_LEN,
        },
        "response": {
            "elements": [_type_name(item) for item in sample],
            "globals": _globals_list(sample_globals),
        },
    }


def _write_private_file(path: str, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as file:
        file.write(data)


_Verdict = cpp_host_support_pb2.ValidateRequestBytesResponse.Verdict


class CppHostSupport(cpp_host_support_pb2_grpc.CppHostSupportServicer):
    """The launcher's half of the C++ host: template bundle and request validation.

    Args:
        llm: The served LLM.
        model: Model name the Python host serves.
        hmac_key: The executor's request HMAC key; ValidateRequestBytes frames must verify
            under it, the same check rank 0 applies.
    """

    def __init__(self, llm: Any, model: str, hmac_key: bytes) -> None:
        self._llm = llm
        self._model = model
        self._hmac_key = hmac_key
        self._builder = ReferenceRequestBuilder(llm, model)
        self._template_globals: frozenset[tuple[str, str]] = frozenset()
        self.directory: str | None = None
        """Directory of the template bundle, once written."""

    @classmethod
    def for_llm(cls, llm: Any, model: str) -> CppHostSupport:
        """Support for ``llm``, whose executor must be in multi-frontend mode."""
        attach_info_of = getattr(llm._executor, "multi_frontend_attach_info", None)
        attach_info = attach_info_of() if attach_info_of is not None else None
        if attach_info is None:
            raise ValueError("--openengine-host-impl cpp requires a multi-frontend executor")
        return cls(llm, model, bytes.fromhex(attach_info["hmac_key"]))

    async def write_bundle(self, parent: str | None = None) -> str:
        """Build the template and write the bundle to a new private directory.

        Raises:
            RuntimeError: The Python host rejects the template request.
        """
        if self.directory is not None:
            raise RuntimeError("the template bundle is already written")
        request = template_request(self._model)
        reference = await self._builder.build(with_cpp_host_defaults(request))
        if reference.payload is None:
            raise RuntimeError(
                "The Python host rejects the C++ host's template request "
                f"({reference.status}): {reference.message}"
            )
        sample = build_response_sample(namespace_client_id(CPP_HOST_FRONTEND_ID, 1))
        sample_payload = pickle.dumps(sample)
        _, sample_globals = _pickle_globals(sample_payload)
        fields = build_field_table(
            self._llm, self._builder.servicer, request, reference, sample, sample_globals
        )
        fields["sha256"] = {
            REQUEST_TEMPLATE_FILE: hashlib.sha256(reference.payload).hexdigest(),
            RESPONSE_SAMPLE_FILE: hashlib.sha256(sample_payload).hexdigest(),
        }
        directory = tempfile.mkdtemp(prefix="tllm-cpp-host-", dir=parent)
        try:
            _write_private_file(os.path.join(directory, REQUEST_TEMPLATE_FILE), reference.payload)
            _write_private_file(os.path.join(directory, RESPONSE_SAMPLE_FILE), sample_payload)
            _write_private_file(
                os.path.join(directory, FIELDS_FILE),
                json.dumps(fields, indent=1, sort_keys=False).encode(),
            )
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        self._template_globals = reference.globals
        self.directory = directory
        return directory

    def close(self) -> None:
        """Remove the template bundle."""
        if self.directory is not None:
            shutil.rmtree(self.directory, ignore_errors=True)
            self.directory = None

    def add_to_server(self, server: grpc.aio.Server) -> None:
        cpp_host_support_pb2_grpc.add_CppHostSupportServicer_to_server(self, server)

    async def validate(
        self,
        request: generation_pb2.GenerateRequest,
        frame: bytes,
        metadata: Iterable[tuple[str, str]] = (),
    ) -> cpp_host_support_pb2.ValidateRequestBytesResponse:
        """ValidateRequestBytes without the gRPC wrapping."""
        response = cpp_host_support_pb2.ValidateRequestBytesResponse()
        reference = await self._builder.build(with_cpp_host_defaults(request), tuple(metadata))
        if reference.payload is None:
            response.verdict = _Verdict.VERDICT_REFERENCE_REJECTED
            response.reference_status_code = reference.status.value[0]
            response.reference_status_message = reference.message
            return response
        if not frame:
            response.verdict = _Verdict.VERDICT_MISSING_FRAME
            response.detail = "the Python host accepts this request"
            return response
        payload = _verify_frame(frame, self._hmac_key)
        if payload is None:
            response.verdict = _Verdict.VERDICT_BAD_FRAME
            response.detail = "HMAC verification failed"
            return response
        try:
            allowed = self._template_globals | reference.globals | _PROTOCOL_GLOBALS
            actual = _AllowlistUnpickler(payload, allowed).load()
        # A malformed pickle can fail in any constructor or __setstate__ it reaches, so every
        # error is a bad frame; only allowlisted classes are reachable.
        except Exception as error:
            response.verdict = _Verdict.VERDICT_BAD_FRAME
            response.detail = f"cannot unpickle the frame: {type(error).__name__}: {error}"
            return response
        differences, exempted = compare_requests(reference.request, actual)
        if type(actual) is GenerationRequest:
            frontend_id = get_frontend_id(actual.id)
            if frontend_id != CPP_HOST_FRONTEND_ID or type(actual.id) is not int:
                differences.append(
                    FieldDifference("id.<frontend>", str(CPP_HOST_FRONTEND_ID), repr(actual.id))
                )
        response.verdict = _Verdict.VERDICT_DIFFERENT if differences else _Verdict.VERDICT_EQUAL
        response.differences.extend(
            cpp_host_support_pb2.FieldDifference(path=d.path, expected=d.expected, actual=d.actual)
            for d in differences
        )
        response.exempted_paths.extend(exempted)
        return response

    async def ValidateRequestBytes(
        self,
        request: cpp_host_support_pb2.ValidateRequestBytesRequest,
        context: grpc.aio.ServicerContext,
    ) -> cpp_host_support_pb2.ValidateRequestBytesResponse:
        metadata = tuple((entry.key, entry.value) for entry in request.metadata)
        return await self.validate(request.request, request.frame, metadata)

    async def GetTemplate(
        self,
        request: cpp_host_support_pb2.GetTemplateRequest,
        context: grpc.aio.ServicerContext,
    ) -> cpp_host_support_pb2.GetTemplateResponse:
        if self.directory is None:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "no template bundle yet")

        def read(name: str) -> bytes:
            with open(os.path.join(self.directory, name), "rb") as file:
                return file.read()

        return cpp_host_support_pb2.GetTemplateResponse(
            directory=self.directory,
            request_template=read(REQUEST_TEMPLATE_FILE),
            fields_json=read(FIELDS_FILE).decode(),
            response_sample=read(RESPONSE_SAMPLE_FILE),
        )
