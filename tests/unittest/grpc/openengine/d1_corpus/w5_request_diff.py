#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Request differential tests of the C++ OpenEngine host's RequestBuilder (V-05, V-07).

Subcommands:

- ``gen --out DIR``: writes the corpora (no tensorrt_llm import beyond the protobuf bindings):
  ``v05_requests.jsonl`` (hand-written boundary requests plus seeded random valid requests),
  ``v07_requests.jsonl`` (invalid and out-of-profile requests) and ``startup_requests.jsonl``
  (the 32 fixed requests of the host's startup self-check). A line is
  ``{"name", "group", "request_b64", "request_json", "metadata": [[key, value], ...]}``.
- ``bundle --out DIR``: writes one template bundle per model configuration (``DIR/<config>/``),
  built by the launcher's own code (``cpp_host.CppHostSupport.write_bundle``) over an LLM without
  a model, the same stand-in as ``test_cpp_host_support.py``.
- ``run --corpus FILE --tool BIN --out DIR``: for every model configuration, writes the bundle,
  runs ``oehostRequestCorpusTool`` (C++ RequestBuilder) over the corpus, sends each request and
  frame to ``CppHostSupport.ValidateRequestBytes`` over gRPC on 127.0.0.1 and records the verdict.
  Writes ``results-<config>.jsonl`` and ``summary.json``; exits 1 when an accepted request
  differs from the Python host's (V-05) or the status codes disagree outside the known
  differences (V-07).
"""

import argparse
import asyncio
import base64
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

HMAC_KEY = bytes(range(32))
MODEL = "w5-model"
INT32_MAX = 2**31 - 1
UINT32_MAX = 2**32 - 1
UINT64_MAX = 2**64 - 1
SEED = 20261119

# Model configurations the corpus runs against. "base" mirrors test_cpp_host_support.py.
CONFIGS: dict[str, dict[str, Any]] = {
    "base": {"end_id": 2, "eos": [7, 2, 9], "args": {}},
    "no_eos": {"end_id": 2, "eos": None, "args": {"max_num_tokens": 32}},
    "auto_gc": {
        "end_id": 5,
        "eos": 11,
        "explicit": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.05},
        "args": {"generation_config": "auto", "stream_interval": 4},
    },
    "cp2": {
        "end_id": 2,
        "eos": [2],
        "args": {"parallel_config": SimpleNamespace(cp_size=2), "max_num_tokens": 40},
    },
    "chunked": {"end_id": 3, "eos": [3, 3, 4], "args": {"enable_chunked_prefill": True}},
}


def _pb():
    from tensorrt_llm.grpc.openengine.bindings import generation_pb2

    return generation_pb2


def _request(rid: str = "w5", ids=(11, 12, 13), **fields: Any):
    """A GenerateRequest; keyword arguments set sub-messages and extra keys."""
    pb = _pb()
    req = pb.GenerateRequest(request_id=rid, model=MODEL)
    if ids is not None:
        req.token_ids.ids.extend(ids)
    for name, value in fields.items():
        if name in ("sampling", "stopping", "response", "kv", "guided"):
            getattr(req, name).SetInParent()
            for key, item in value.items():
                if key == "stop_ids":
                    for token in item:
                        req.stopping.conditions.add(stop_token_id=token)
                elif key == "stop_texts":
                    for text in item:
                        req.stopping.conditions.add(stop_text=text)
                elif key == "empty_conditions":
                    for _ in range(item):
                        req.stopping.conditions.add()
                elif key == "session_id":
                    req.kv.session.session_id = item
                elif key in ("prompt_candidates", "output_candidates", "json_object"):
                    getattr(getattr(req, name), key).CopyFrom(item)
                else:
                    setattr(getattr(req, name), key, item)
        elif name == "extra":
            for key, item in value.items():
                target = req.extra.fields[key]
                if item is None:
                    target.null_value = 0
                elif isinstance(item, bool):
                    target.bool_value = item
                elif isinstance(item, (int, float)):
                    target.number_value = item
                else:
                    target.string_value = item
        elif name == "prompt":
            req.ClearField("token_ids")
            req.prompt = value
        elif name == "media":
            req.media.add(modality=pb.MODALITY_IMAGE, url="http://example.invalid/a.png")
        else:
            setattr(req, name, value)
    return req


def _entry(name: str, group: str, req, metadata=()) -> dict[str, Any]:
    from google.protobuf import json_format

    return {
        "name": name,
        "group": group,
        "request_b64": base64.b64encode(req.SerializeToString(deterministic=True)).decode(),
        "request_json": json_format.MessageToDict(req, preserving_proto_field_name=True),
        "metadata": [list(item) for item in metadata],
    }


def boundary_requests() -> list[dict[str, Any]]:
    """Valid profile-v1 requests at each field's minimum, maximum and default."""
    out = [_entry("default", "boundary", _request())]

    def add(name, metadata=(), **fields):
        out.append(_entry(name, "boundary", _request(f"b-{name}", **fields), metadata))

    add("tokens.one_zero", ids=[0])
    add("tokens.int32_max", ids=[INT32_MAX, 0, 1])
    add("tokens.len32", ids=list(range(1000, 1032)))
    add("tokens.len40", ids=list(range(40)))
    add("tokens.len64", ids=list(range(64)))
    floats = {
        "temperature": [0.0, -0.0, 5e-324, 1e-300, 0.7, 2.0, 1e10, 1.7976931348623157e308],
        "top_p": [0.0, 1e-9, 0.5, 0.95, 1.0],
        "min_p": [0.0, 0.05, 1.0],
        "frequency_penalty": [-2.0, -0.0, 0.0, 2.0, -1e300, 1e300],
        "presence_penalty": [-2.0, 0.0, 1.5, 1e300],
        "repetition_penalty": [-1.0, 0.0, 1.0, 1.3, 1e300],
    }
    for field, values in floats.items():
        for value in values:
            add(f"sampling.{field}={value!r}", sampling={field: value})
    for value in (0, 1, 50, INT32_MAX):
        add(f"sampling.top_k={value}", sampling={"top_k": value})
    for value in (0, 1, 2**31, 2**53 + 1, 2**63, UINT64_MAX):
        add(f"sampling.seed={value}", sampling={"seed": value})
    add("sampling.num_sequences=1", sampling={"num_sequences": 1})
    add("sampling.empty", sampling={})
    for field in ("max_tokens", "min_tokens"):
        for value in (0, 1, 4096, UINT32_MAX):
            add(f"stopping.{field}={value}", stopping={field: value})
    for label, ids in {
        "none": [],
        "end_id": [2],
        "eos7": [7],
        "dup": [5, 5],
        "eos_and_end": [7, 9, 2],
        "eos_first_dup": [9, 7, 9],
        "uint32_max": [UINT32_MAX],
        "max64": list(range(100, 164)),
        "end_id_auto": [5, 11],
    }.items():
        add(f"stopping.stop_ids.{label}", stopping={"stop_ids": ids})
    for field in ("ignore_eos", "include_stop_in_output"):
        for value in (False, True):
            add(f"stopping.{field}={value}", stopping={field: value})
    add("stopping.ignore_eos+stop", stopping={"ignore_eos": True, "stop_ids": [7, 8]})
    add("extra.detokenize=false", extra={"detokenize": False})
    add("extra.unknown_key", extra={"foo": "bar", "x.trtllm": 1})
    add("extra.request_type=null", extra={"request_type": None})
    add("response.empty", response={})
    add("response.logprobs_false", response={"return_output_logprobs": False})
    add("response.prompt_logprob_start=0", response={"prompt_logprob_start": 0})
    add("kv.empty", kv={})
    add("kv.bypass=false", kv={"bypass_prefix_cache": False})
    for label, salt in {
        "empty": "",
        "ascii": "salt-1",
        "ascii256": "s" * 256,
        "utf8_256": "é" * 128,
        "emoji": "\U0001f600" * 64,
    }.items():
        add(f"kv.cache_salt.{label}", kv={"cache_salt": salt})
    add("guided.empty", guided={})
    add("request_id.long", request_id="r" * 10000)
    add("model.other", model="any-other-name")
    tp = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    add("meta.traceparent", metadata=[("traceparent", tp)])
    add("meta.tracestate", metadata=[("tracestate", "k=v")])
    add("meta.both", metadata=[("tracestate", "a=1"), ("traceparent", tp)])
    add(
        "meta.repeat_last_wins",
        metadata=[("traceparent", "x"), ("tracestate", "s"), ("traceparent", tp)],
    )
    add("meta.unrelated", metadata=[("user-agent", "w5"), ("x-foo", "1")])
    add(
        "combo.all",
        metadata=[("traceparent", tp)],
        sampling={
            "temperature": 0.8,
            "top_p": 0.9,
            "top_k": 40,
            "min_p": 0.01,
            "seed": 7,
            "frequency_penalty": 0.1,
            "presence_penalty": 0.2,
            "repetition_penalty": 1.1,
        },
        stopping={
            "max_tokens": 16,
            "min_tokens": 2,
            "stop_ids": [7, 8],
            "ignore_eos": False,
            "include_stop_in_output": True,
        },
        kv={"cache_salt": "c"},
        extra={"detokenize": False},
    )
    return out


def random_requests(count: int, seed: int) -> list[dict[str, Any]]:
    """Seeded random valid profile-v1 requests."""
    rng = random.Random(seed)
    out = []
    for index in range(count):
        fields: dict[str, Any] = {}
        sampling: dict[str, Any] = {}
        pick = rng.random
        if pick() < 0.5:
            sampling["temperature"] = rng.choice(
                [0.0, 1.0, round(rng.uniform(0, 3), 6), rng.uniform(0, 3)]
            )
        if pick() < 0.5:
            sampling["top_p"] = rng.choice([0.0, 1.0, rng.random()])
        if pick() < 0.5:
            sampling["top_k"] = rng.choice([0, 1, rng.randint(0, 1000), INT32_MAX])
        if pick() < 0.3:
            sampling["min_p"] = rng.choice([0.0, 1.0, rng.random()])
        for name in ("frequency_penalty", "presence_penalty"):
            if pick() < 0.3:
                sampling[name] = rng.uniform(-2, 2)
        if pick() < 0.3:
            sampling["repetition_penalty"] = rng.uniform(0, 3)
        if pick() < 0.4:
            sampling["seed"] = rng.choice([0, rng.getrandbits(64), rng.getrandbits(31)])
        if pick() < 0.1:
            sampling["num_sequences"] = 1
        if sampling or pick() < 0.1:
            fields["sampling"] = sampling
        stopping: dict[str, Any] = {}
        if pick() < 0.6:
            stopping["max_tokens"] = rng.choice([0, 1, rng.randint(1, 8192), UINT32_MAX])
        if pick() < 0.3:
            stopping["min_tokens"] = rng.choice([0, rng.randint(0, 64)])
        if pick() < 0.5:
            pool = [2, 3, 4, 5, 7, 9, 11, rng.randint(0, 200000)]
            stopping["stop_ids"] = [rng.choice(pool) for _ in range(rng.randint(0, 6))]
        if pick() < 0.3:
            stopping["ignore_eos"] = pick() < 0.5
        if pick() < 0.3:
            stopping["include_stop_in_output"] = pick() < 0.5
        if stopping or pick() < 0.1:
            fields["stopping"] = stopping
        if pick() < 0.3:
            fields["kv"] = {
                "cache_salt": "".join(rng.choice("abé中") for _ in range(rng.randint(0, 60)))
            }
        if pick() < 0.4:
            fields["extra"] = {"detokenize": False}
        metadata = []
        if pick() < 0.3:
            metadata.append(
                ("traceparent", f"00-{rng.getrandbits(128):032x}-{rng.getrandbits(64):016x}-01")
            )
        if pick() < 0.2:
            metadata.append(("tracestate", f"k{rng.randint(0, 9)}=v"))
        ids = [
            rng.choice([0, rng.randint(0, 200000), INT32_MAX]) for _ in range(rng.randint(1, 32))
        ]
        req = _request(f"rand-{index}", ids=ids, **fields)
        out.append(_entry(f"random.{index:04d}", "random", req, metadata))
    return out


def invalid_requests() -> list[dict[str, Any]]:
    """Invalid and out-of-profile requests (V-07): each should be rejected by both hosts alike."""
    pb = _pb()
    out = []

    def add(name, metadata=(), ids=(11, 12, 13), **fields):
        out.append(_entry(name, "invalid", _request(f"i-{name}", ids=ids, **fields), metadata))

    add("request_id.empty", request_id="")
    add("model.empty", model="")
    add("input.none", ids=None)
    add("input.text_prompt", prompt="hello")
    add("input.text_prompt+top_p2", prompt="hello", sampling={"top_p": 2.0})
    add("tokens.empty", ids=[])
    add("tokens.over_int32", ids=[INT32_MAX + 1])
    add("tokens.uint32_max", ids=[5, UINT32_MAX])
    add("tokens.len65", ids=list(range(65)))
    add("tokens.len81", ids=list(range(81)))
    add("tokens.empty+salt257", ids=[], kv={"cache_salt": "x" * 257})
    for field, value in [
        ("temperature", -0.1),
        ("temperature", -1e-300),
        ("temperature", math.nan),
        ("temperature", math.inf),
        ("top_p", 1.1),
        ("top_p", -0.1),
        ("top_p", math.nan),
        ("top_p", 1.0000000000000002),
        ("min_p", 1.5),
        ("min_p", -0.5),
        ("frequency_penalty", math.inf),
        ("presence_penalty", -math.inf),
        ("repetition_penalty", math.nan),
    ]:
        add(f"sampling.{field}={value!r}", sampling={field: value})
    add("sampling.top_k=-1", sampling={"top_k": -1})
    add("sampling.top_k=-2147483648", sampling={"top_k": -(2**31)})
    add("sampling.num_sequences=0", sampling={"num_sequences": 0})
    add("sampling.num_sequences=2", sampling={"num_sequences": 2, "temperature": 1.0})
    add("sampling.num_sequences=2.greedy", sampling={"num_sequences": 2, "temperature": 0.0})
    add("sampling.num_sequences=2.top_k1", sampling={"num_sequences": 2, "top_k": 1})
    add("sampling.num_sequences=4294967295", sampling={"num_sequences": UINT32_MAX})
    add("order.top_p2+temp_nan", sampling={"top_p": 2.0, "temperature": math.nan})
    add("order.top_k-1+temp-1", sampling={"top_k": -1, "temperature": -1.0})
    add("order.stop_text+temp-1", stopping={"stop_texts": ["x"]}, sampling={"temperature": -1.0})
    add("order.n2+top_p2", sampling={"num_sequences": 2, "top_p": 2.0})
    add("stopping.conditions65", stopping={"stop_ids": list(range(65))})
    add("stopping.stop_text_empty", stopping={"stop_texts": [""]})
    add("stopping.stop_text", stopping={"stop_texts": ["end"]})
    add("stopping.condition_unset", stopping={"empty_conditions": 1})
    add("stopping.stop_text+unset", stopping={"stop_texts": ["a"], "empty_conditions": 1})
    add(
        "stopping.max_tokens_uint32_max+min",
        stopping={"max_tokens": UINT32_MAX, "min_tokens": UINT32_MAX},
    )
    add("response.prompt_logprob_start=3", response={"prompt_logprob_start": 3})
    add("response.output_logprobs", response={"return_output_logprobs": True})
    add("response.prompt_logprobs", response={"return_prompt_logprobs": True})
    add(
        "response.output_candidates_all",
        response={
            "return_output_logprobs": True,
            "output_candidates": pb.CandidateTokenSelection(all={}),
        },
    )
    add("extra.detokenize=str", extra={"detokenize": "yes"})
    add("extra.detokenize=1", extra={"detokenize": 1})
    add("extra.detokenize=true", extra={"detokenize": True})
    add("extra.trtllm.kv_hints", extra={"trtllm.kv_hints": "x"})
    add("extra.trtllm.unknown", extra={"trtllm.unknown": 1})
    add("extra.trtllm.thinking_budget", extra={"trtllm.thinking_token_budget": 5})
    add("extra.conversation_id=5", extra={"conversation_id": 5})
    add("extra.conversation_id", extra={"conversation_id": "c-1"})
    add("extra.request_type=generation_only", extra={"request_type": "generation_only"})
    add("extra.request_type=bogus", extra={"request_type": "bogus"})
    add("extra.request_type=3", extra={"request_type": 3})
    add("extra.request_type=context_only", extra={"request_type": "context_only"})
    add("kv.session", kv={"session_id": "12"})
    add("kv.bypass_prefix_cache", kv={"bypass_prefix_cache": True})
    add("kv.cache_salt257", kv={"cache_salt": "x" * 257})
    add("kv.cache_salt_utf8_258", kv={"cache_salt": "é" * 129})
    add("lora_name", lora_name="adapter")
    add("media", media=True)
    add("guided.backend", guided={"backend": "xgrammar"})
    add("guided.regex", guided={"regex": "a+"})
    add("guided.json_object", guided={"json_object": pb.JsonObjectConstraint()})
    add("meta.priority", metadata=[("openengine-priority", "500")])
    add("meta.routing_key", metadata=[("openengine-routing-key", "k")])
    add("meta.dp_rank=0", metadata=[("openengine-target-dp-rank", "0")])
    add("meta.dp_rank=1", metadata=[("openengine-target-dp-rank", "1")])
    add("meta.dp_rank=x", metadata=[("openengine-target-dp-rank", "x")])
    add("meta.dp_rank=empty", metadata=[("openengine-target-dp-rank", "")])
    add(
        "meta.dp_rank_dup",
        metadata=[("openengine-target-dp-rank", "0"), ("openengine-target-dp-rank", "0")],
    )
    add(
        "meta.dp_rank+n2",
        metadata=[("openengine-target-dp-rank", "0")],
        sampling={"num_sequences": 2},
    )
    add("meta.openengine_other", metadata=[("openengine-foo", "1")])
    add("meta.affinity_id", metadata=[("x-trtllm-subagent-affinity-id", "p")])
    add(
        "meta.affinity_dup",
        metadata=[
            ("x-trtllm-subagent-affinity-auth", "a"),
            ("x-trtllm-subagent-affinity-auth", "b"),
        ],
    )
    add("request_id.1MiB", request_id="r" * (1 << 20))
    return out


def gen_corpus(out_dir: str, count: int, seed: int) -> int:
    os.makedirs(out_dir, exist_ok=True)
    v05 = boundary_requests() + random_requests(count, seed)
    v07 = invalid_requests()
    # Startup self-check: the first 16 boundary requests that every configuration accepts, plus 16 random ones.
    startup = [
        e for e in v05 if e["group"] == "boundary" and not e["name"].startswith("tokens.len")
    ][:16]
    startup += [e for e in v05 if e["group"] == "random"][:16]
    sums = {}
    for name, entries in (
        ("v05_requests.jsonl", v05),
        ("v07_requests.jsonl", v07),
        ("startup_requests.jsonl", startup),
    ):
        path = os.path.join(out_dir, name)
        with open(path, "w") as file:
            for entry in entries:
                file.write(json.dumps(entry, sort_keys=True) + "\n")
        with open(path, "rb") as file:
            sums[name] = hashlib.sha256(file.read()).hexdigest()
        print(f"{name}: {len(entries)} requests sha256={sums[name]}")
    return 0


class _Tokenizer:
    def __init__(self, eos_token_id: int) -> None:
        self.eos_token_id = eos_token_id
        self.pad_token_id = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]


def make_llm(config: dict[str, Any]):
    """An LLM object with the attributes its request-building methods read, and no engine."""
    from tensorrt_llm.llmapi.llm import LLM

    llm = object.__new__(LLM)
    llm._executor = None
    llm._encode_only = False
    llm._post_processor_hook = None
    llm._tokenizer = _Tokenizer(config["end_id"])
    llm._hf_model_config = None
    eos = config["eos"]
    llm._generation_config = None if eos is None else SimpleNamespace(eos_token_id=eos)
    llm._generation_config_explicit_values = dict(config.get("explicit", {}))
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
    args.update(config["args"])
    llm.args = SimpleNamespace(**args)
    return llm


def _support(name: str):
    from tensorrt_llm.grpc.openengine import cpp_host

    # Each support gets fresh config objects: the template build rewrites an int eos_token_id as a list.
    config = json.loads(json.dumps(CONFIGS[name], default=lambda o: vars(o)))
    config["args"] = {
        k: (SimpleNamespace(**v) if isinstance(v, dict) else v) for k, v in config["args"].items()
    }
    return cpp_host.CppHostSupport(make_llm(config), MODEL, HMAC_KEY)


def write_bundles(out_dir: str) -> int:
    import shutil

    os.makedirs(out_dir, exist_ok=True)
    for name in CONFIGS:
        support = _support(name)
        directory = asyncio.run(support.write_bundle(out_dir))
        target = os.path.join(out_dir, name)
        if os.path.exists(target):
            shutil.rmtree(target)
        os.rename(directory, target)
        support.directory = None
        print(f"bundle {name}: {target}")
    return 0


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path) as file:
        return [json.loads(line) for line in file if line.strip()]


# V-07 entries where both hosts reject but with different codes, reviewed one by one. Each is an input outside
# profile v1 (the C++ host does not declare it, so the front end never sends it) that the C++ host rejects as
# UNIMPLEMENTED before the Python host's deeper parsing would reject it as INVALID_ARGUMENT, or an artifact of the
# model-less LLM stand-in. They are listed in V07-diff.md for sign-off (DQ-08).
KNOWN_V07_DIFFERENCES = {
    "input.text_prompt": "stand-in LLM has no input_processor (INTERNAL); a real launcher tokenizes and accepts",
    "extra.trtllm.kv_hints": "Python host declares kv_hints and parses the value; C++ host does not declare it",
    "kv.session": "Python host validates the disaggregated session; C++ host does not serve disaggregation",
    "meta.dp_rank=1": "Python host checks the rank against dp_size; C++ host does not declare DP-rank targeting",
}


def _classify(d1_code: int, verdict: str, ref_code: int, name: str = "") -> tuple[str, str]:
    """(outcome, kind): outcome is pass / fail / known; kind names the situation."""
    if name in KNOWN_V07_DIFFERENCES and d1_code == 12 and verdict == "VERDICT_REFERENCE_REJECTED":
        return "known", "reviewed: " + KNOWN_V07_DIFFERENCES[name]
    if d1_code == 0:
        if verdict == "VERDICT_EQUAL":
            return "pass", "both accept, equal"
        if verdict == "VERDICT_REFERENCE_REJECTED":
            return "fail", "D1 accepts, Python rejects"
        return "fail", f"D1 accepts, {verdict}"
    if verdict == "VERDICT_REFERENCE_REJECTED":
        if d1_code == ref_code:
            return "pass", "both reject, same code"
        return "fail", "both reject, codes differ"
    if verdict == "VERDICT_MISSING_FRAME":
        if d1_code == 12:  # UNIMPLEMENTED: Python accepts what profile v1 leaves out (Q5)
            return "known", "D1 UNIMPLEMENTED, Python accepts"
        return "fail", "D1 rejects, Python accepts"
    return "fail", f"D1 rejects, {verdict}"


def _control_frames(index: int, frame: bytes):
    """Wrong variants of a correct D1 frame: (label, frame, expected verdict)."""
    import hmac as hmac_lib
    import pickle  # nosec B403 - unpickles frames this script just received from the local C++ build

    payload = frame[:-32]
    request = pickle.loads(payload)  # nosec B301
    sampling = request.sampling_params
    choice = index % 4
    if choice == 0:
        sampling.top_k = (sampling.top_k or 0) + 1
        label = "top_k+1"
    elif choice == 1:
        value = float(sampling.temperature)
        bumped = math.nextafter(value, math.inf)
        sampling.temperature = bumped if math.isfinite(bumped) else math.nextafter(value, -math.inf)
        label = "temperature+1ulp"
    elif choice == 2:
        sampling.stop_token_ids = list(reversed(sampling.stop_token_ids or [])) + [123457]
        label = "stop_token_ids"
    else:
        request.trace_headers = {"traceparent": "x"}
        label = "trace_headers"
    mutated = pickle.dumps(request)
    signed = mutated + hmac_lib.new(HMAC_KEY, mutated, hashlib.sha256).digest()
    yield label, signed, "VERDICT_DIFFERENT"
    yield "bad_hmac", frame[:-1] + bytes([frame[-1] ^ 1]), "VERDICT_BAD_FRAME"


async def _validate_config(name, corpus_paths, tool, out_dir):
    import grpc

    from tensorrt_llm.grpc.openengine._private_generated import (
        cpp_host_support_pb2,
        cpp_host_support_pb2_grpc,
    )

    pb = _pb()
    verdicts = cpp_host_support_pb2.ValidateRequestBytesResponse.Verdict
    support = _support(name)
    bundle_dir = await support.write_bundle(tempfile.mkdtemp(prefix=f"w5-{name}-"))
    server = grpc.aio.server()
    support.add_to_server(server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    rows = []
    controls = []
    try:
        async with grpc.aio.insecure_channel(
            f"127.0.0.1:{port}",
            options=[
                ("grpc.max_send_message_length", 64 << 20),
                ("grpc.max_receive_message_length", 64 << 20),
            ],
        ) as channel:
            stub = cpp_host_support_pb2_grpc.CppHostSupportStub(channel)
            for corpus in corpus_paths:
                tag = os.path.splitext(os.path.basename(corpus))[0]
                built_path = os.path.join(out_dir, f"built-{name}-{tag}.jsonl")
                proc = subprocess.run(
                    [
                        tool,
                        "--template",
                        bundle_dir,
                        "--corpus",
                        corpus,
                        "--out",
                        built_path,
                        "--hmac-key-hex",
                        HMAC_KEY.hex(),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                print(
                    f"[{name}] tool {tag}: rc={proc.returncode} {proc.stdout.strip()} {proc.stderr.strip()[-2000:]}"
                )
                if proc.returncode != 0:
                    rows.append(
                        {
                            "config": name,
                            "corpus": tag,
                            "name": "<tool>",
                            "outcome": "fail",
                            "kind": f"tool rc={proc.returncode}",
                        }
                    )
                    continue
                built = {row["name"]: row for row in _read_jsonl(built_path)}
                for entry in _read_jsonl(corpus):
                    d1 = built[entry["name"]]
                    request = pb.GenerateRequest.FromString(base64.b64decode(entry["request_b64"]))
                    response = await stub.ValidateRequestBytes(
                        cpp_host_support_pb2.ValidateRequestBytesRequest(
                            request=request,
                            frame=base64.b64decode(d1["frame_b64"]),
                            metadata=[
                                cpp_host_support_pb2.MetadataEntry(key=k, value=v)
                                for k, v in entry["metadata"]
                            ],
                        )
                    )
                    verdict = verdicts.Name(response.verdict)
                    outcome, kind = _classify(
                        d1["code"],
                        verdict,
                        response.reference_status_code,
                        entry["name"] if tag == "v07_requests" else "",
                    )
                    rows.append(
                        {
                            "config": name,
                            "corpus": tag,
                            "name": entry["name"],
                            "group": entry["group"],
                            "outcome": outcome,
                            "kind": kind,
                            "verdict": verdict,
                            "d1_code": d1["code"],
                            "d1_message": d1["message"],
                            "ref_code": response.reference_status_code,
                            "ref_message": response.reference_status_message,
                            "differences": [
                                [d.path, d.expected, d.actual] for d in response.differences
                            ],
                            "exempted": list(response.exempted_paths),
                            "detail": response.detail,
                            "build_us": d1.get("build_us"),
                        }
                    )
                    if verdict == "VERDICT_EQUAL" and tag == "v05_requests" and len(controls) < 30:
                        controls.append(
                            (request, base64.b64decode(d1["frame_b64"]), entry["metadata"])
                        )
            # Positive controls: frames that a correct comparator must not pass.
            for index, (request, frame, metadata) in enumerate(controls):
                for label, bad, expected in _control_frames(index, frame):
                    response = await stub.ValidateRequestBytes(
                        cpp_host_support_pb2.ValidateRequestBytesRequest(
                            request=request,
                            frame=bad,
                            metadata=[
                                cpp_host_support_pb2.MetadataEntry(key=k, value=v)
                                for k, v in metadata
                            ],
                        )
                    )
                    got = verdicts.Name(response.verdict)
                    rows.append(
                        {
                            "config": name,
                            "corpus": "positive_control",
                            "name": f"{label}#{index}",
                            "group": "control",
                            "outcome": "pass" if got == expected else "fail",
                            "kind": f"expected {expected}, got {got}",
                            "verdict": got,
                            "differences": [
                                [d.path, d.expected, d.actual] for d in response.differences
                            ],
                        }
                    )
    finally:
        await server.stop(None)
        support.directory = bundle_dir
        support.close()
    return rows


async def run_corpus(corpus_paths: list[str], tool: str, out_dir: str, configs: list[str]) -> int:
    os.makedirs(out_dir, exist_ok=True)
    all_rows = []
    for name in configs:
        rows = await _validate_config(name, corpus_paths, tool, out_dir)
        with open(os.path.join(out_dir, f"results-{name}.jsonl"), "w") as file:
            for row in rows:
                file.write(json.dumps(row, sort_keys=True) + "\n")
        all_rows += rows
    summary: dict[str, Any] = {"corpora": {}, "by": {}}
    for path in corpus_paths:
        with open(path, "rb") as file:
            summary["corpora"][os.path.basename(path)] = hashlib.sha256(file.read()).hexdigest()
    for row in all_rows:
        key = f"{row['config']}/{row['corpus']}"
        bucket = summary["by"].setdefault(
            key, {"total": 0, "pass": 0, "fail": 0, "known": 0, "kinds": {}}
        )
        bucket["total"] += 1
        bucket[row["outcome"]] += 1
        bucket["kinds"][row["kind"]] = bucket["kinds"].get(row["kind"], 0) + 1
    summary["failures"] = [r for r in all_rows if r["outcome"] == "fail"][:200]
    summary["failure_count"] = sum(r["outcome"] == "fail" for r in all_rows)
    with open(os.path.join(out_dir, "summary.json"), "w") as file:
        json.dump(summary, file, indent=1, sort_keys=True)
    for key, bucket in sorted(summary["by"].items()):
        print(
            f"W5_RESULT {key} total={bucket['total']} pass={bucket['pass']} known={bucket['known']} "
            f"fail={bucket['fail']}"
        )
    print(f"W5_FAILURES {summary['failure_count']}")
    return 1 if summary["failure_count"] else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("gen")
    gen.add_argument("--out", required=True)
    gen.add_argument("--random", type=int, default=2000)
    gen.add_argument("--seed", type=int, default=SEED)
    bundle = sub.add_parser("bundle")
    bundle.add_argument("--out", required=True)
    run = sub.add_parser("run")
    run.add_argument("--corpus", required=True, action="append")
    run.add_argument("--tool", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--configs", default=",".join(CONFIGS))
    args = parser.parse_args()
    if args.command == "gen":
        return gen_corpus(args.out, args.random, args.seed)
    if args.command == "bundle":
        return write_bundles(args.out)
    return asyncio.run(run_corpus(args.corpus, args.tool, args.out, args.configs.split(",")))


if __name__ == "__main__":
    sys.exit(main())
