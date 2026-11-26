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
"""Corpus generator for the C++ OpenEngine host (trtllm-openengine-host) pickle and HMAC tests.

Writes into ``<out-root>/<sha10>[-<tag>]/`` (never into the source tree):

- ``v01/``: HMAC-SHA256 vectors made by ``ZeroMqQueue._sign_data`` / ``_prepare_data``
  (tensorrt_llm/executor/ipc.py), the same code that signs executor IPC frames.
- ``v02/``: pickle streams with their reference canonical JSON (``canonical.py``):
  real executor objects (GenerationRequest, CancellingRequest, LlmResponse batches from
  ``LlmRequest.create_response()``, ResponseWrapper, ErrorResponse, ``[None]``, mixed batches),
  synthetic streams that cover every opcode of the supported subset, and streams with opcodes
  outside it (expected to be rejected).
- ``MANIFEST.json`` (items, opcode coverage, environment) and ``SHA256SUMS``.

Run it with the Python of the target image and the source tree first on PYTHONPATH, e.g.
``PYTHONPATH=<repo> python3 gen_corpus.py --out-root <dir>``. ``--no-trtllm`` writes only the
parts that do not import tensorrt_llm (synthetic streams and stdlib HMAC vectors), for local use.
"""

import argparse
import collections
import datetime
import hashlib
import hmac
import io
import json
import pickle
import random
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import canonical  # noqa: E402

MAX_FRAME_PAYLOAD = 64 << 20
INLINE_PAYLOAD_LIMIT = 1 << 20
FRONTEND_ID = 1


# ----------------------------------------------------------------------------- assembler


def _op(name):
    for o in canonical.pickletools.opcodes:
        if o.name == name:
            return o.code.encode("latin-1")
    raise KeyError(name)


def u1(n):
    return struct.pack("<B", n)


def u2(n):
    return struct.pack("<H", n)


def u4(n):
    return struct.pack("<I", n)


def i4(n):
    return struct.pack("<i", n)


def u8(n):
    return struct.pack("<Q", n)


def asm(*parts):
    """Concatenates opcode names (str) and raw argument bytes (bytes)."""
    return b"".join(_op(p) if isinstance(p, str) else p for p in parts)


def sbu(text):
    raw = text.encode("utf-8", "surrogatepass")
    return asm("SHORT_BINUNICODE", u1(len(raw)), raw)


# ----------------------------------------------------------------------------- permissive load


class _Stub:
    """Stands in for any global during a load check; records what the stream did to it.

    NEWOBJ skips __init__, so every method creates the attribute it needs.
    """

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs

    def __setstate__(self, state):
        self.__dict__["state"] = state

    def append(self, v):
        self.__dict__.setdefault("items", []).append(v)

    def extend(self, vs):
        self.__dict__.setdefault("items", []).extend(vs)

    def __setitem__(self, k, v):
        self.__dict__.setdefault("mapping", {})[k] = v


class _PermissiveUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        class _Cls(_Stub):
            pass

        _Cls.__module__, _Cls.__qualname__ = module, name
        return _Cls


def permissive_load(data):
    return _PermissiveUnpickler(io.BytesIO(data)).load()


# ----------------------------------------------------------------------------- corpus writer


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class Corpus:
    def __init__(self, root):
        self.root = root
        self.items = []
        self.coverage = collections.Counter()
        (root / "v01").mkdir(parents=True, exist_ok=False)
        (root / "v02").mkdir(parents=True, exist_ok=False)

    def add(self, name, group, data, expect="ok", v03=False, load_check=None, note=""):
        """Adds one pickle stream. expect: "ok" or "unsupported_opcode"."""
        if any(it["name"] == name for it in self.items):
            raise ValueError(f"duplicate item {name}")
        path = self.root / "v02" / f"{name}.pkl"
        path.write_bytes(data)
        item = {
            "name": name,
            "group": group,
            "file": f"v02/{name}.pkl",
            "bytes": len(data),
            "sha256": sha256(data),
            "expect": expect,
            "v03": v03,
            "note": note,
        }
        names = canonical.opcode_names(data)
        item["opcodes"] = sorted(set(names))
        if expect == "ok":
            text, _ = canonical.canonical_json(data)
            (self.root / "v02" / f"{name}.json").write_text(text, encoding="ascii")
            item["canonical"] = f"v02/{name}.json"
            item["canonical_sha256"] = sha256(text.encode("ascii"))
            self.coverage.update(names)
        else:
            try:
                canonical.canonical_json(data)
            except canonical.WalkError as e:
                item["reference_error"] = str(e)
            else:
                raise AssertionError(f"{name}: reference walker accepted a stream expected to fail")
            outside = sorted(set(names) - set(canonical.SUPPORTED_OPCODES))
            item["outside_subset"] = outside
        if load_check == "permissive":
            permissive_load(data)
            item["python_load"] = "permissive"
        elif load_check == "real":
            pickle.loads(data)  # nosec B301 - our own freshly generated stream
            item["python_load"] = "real"
        self.items.append(item)
        return item


# ----------------------------------------------------------------------------- synthetic streams


def synthetic(corpus):
    """Hand-assembled streams: every supported opcode at least once, plus pickle.dumps variety."""
    add = corpus.add
    add(
        "syn_dup_pop_popmark",
        "synthetic",
        asm(
            "PROTO",
            u1(4),
            "EMPTY_LIST",
            "DUP",
            "POP",
            "MARK",
            "POP",
            "MARK",
            "NONE",
            "NEWTRUE",
            "POP_MARK",
            "STOP",
        ),
        load_check="permissive",
    )
    add(
        "syn_marked_containers",
        "synthetic",
        asm(
            "PROTO",
            u1(2),
            "MARK",
            "BININT1",
            u1(1),
            "BININT2",
            u2(300),
            "BININT",
            i4(-5),
            "LIST",
            "MARK",
            sbu("k"),
            "NONE",
            sbu("j"),
            "NEWFALSE",
            "DICT",
            "MARK",
            "NEWFALSE",
            "NONE",
            "NEWTRUE",
            "NEWFALSE",
            "TUPLE",
            "TUPLE3",
            "STOP",
        ),
        load_check="permissive",
    )
    add(
        "syn_memo_put_get",
        "synthetic",
        asm(
            "PROTO",
            u1(4),
            "EMPTY_DICT",
            "LONG_BINPUT",
            u4(7),
            sbu("self"),
            "LONG_BINGET",
            u4(7),
            "SETITEM",
            sbu("shared"),
            "EMPTY_LIST",
            "BINPUT",
            u1(3),
            "SETITEM",
            sbu("again"),
            "BINGET",
            u1(3),
            "SETITEM",
            sbu("memoized"),
            sbu("text"),
            "MEMOIZE",
            "SETITEM",
            "STOP",
        ),
        load_check="permissive",
        note="dict containing itself; one list referenced twice",
    )
    add(
        "syn_global_reduce_setitems",
        "synthetic",
        asm(
            "PROTO",
            u1(2),
            "GLOBAL",
            b"collections\nOrderedDict\n",
            "EMPTY_TUPLE",
            "REDUCE",
            "MARK",
            sbu("a"),
            "BININT1",
            u1(1),
            sbu("b"),
            "BININT1",
            u1(2),
            "SETITEMS",
            "STOP",
        ),
        load_check="permissive",
    )
    add(
        "syn_newobj_ex_build",
        "synthetic",
        asm(
            "PROTO",
            u1(4),
            sbu("pkg.mod"),
            sbu("Outer.Inner"),
            "STACK_GLOBAL",
            "MEMOIZE",
            "EMPTY_TUPLE",
            "EMPTY_DICT",
            sbu("kw"),
            "NONE",
            "SETITEM",
            "NEWOBJ_EX",
            "EMPTY_DICT",
            sbu("x"),
            "BINFLOAT",
            struct.pack(">d", 1.5),
            "SETITEM",
            "BUILD",
            "STOP",
        ),
        load_check="permissive",
    )
    add(
        "syn_newobj_appends",
        "synthetic",
        asm(
            "PROTO",
            u1(4),
            sbu("pkg"),
            sbu("Seq"),
            "STACK_GLOBAL",
            "BININT1",
            u1(9),
            "TUPLE1",
            "NEWOBJ",
            "BININT1",
            u1(1),
            "APPEND",
            "MARK",
            "BININT1",
            u1(2),
            "BININT1",
            u1(3),
            "APPENDS",
            sbu("k"),
            "BININT1",
            u1(4),
            "SETITEM",
            "STOP",
        ),
        load_check="permissive",
    )
    add(
        "syn_sets",
        "synthetic",
        asm(
            "PROTO",
            u1(4),
            "EMPTY_SET",
            "MARK",
            "BININT1",
            u1(1),
            "BININT1",
            u1(2),
            "ADDITEMS",
            "MARK",
            "BININT1",
            u1(3),
            "FROZENSET",
            "MARK",
            "FROZENSET",
            "TUPLE3",
            "STOP",
        ),
        load_check="permissive",
    )
    big = b"\xab" * 300
    add(
        "syn_sized_variants",
        "synthetic",
        asm(
            "PROTO",
            u1(5),
            "FRAME",
            u8(0),
            "MARK",
            "SHORT_BINBYTES",
            u1(3),
            b"a\x00b",
            "BINBYTES",
            u4(len(big)),
            big,
            "BINBYTES8",
            u8(2),
            b"\xff\x00",
            "BYTEARRAY8",
            u8(3),
            b"xyz",
            "BINUNICODE",
            u4(4),
            "żó".encode(),
            "BINUNICODE8",
            u8(2),
            b"hi",
            "LONG1",
            u1(2),
            b"\x00\x80",
            "LONG4",
            u4(3),
            b"\x01\x02\xff",
            "LONG1",
            u1(0),
            "TUPLE",
            "STOP",
        ),
        load_check="permissive",
        note="FRAME with length 0 is accepted",
    )
    add(
        "syn_tuple_pair",
        "synthetic",
        asm("PROTO", u1(4), "NONE", "NEWTRUE", "TUPLE2", "STOP"),
        load_check="permissive",
    )
    add(
        "syn_unicode",
        "synthetic",
        pickle.dumps(['\x00\x1f"\\', "日本語", "\ud800", "emoji \U0001f600", "\x7f"], 4),
        load_check="real",
        note="control chars, quote/backslash, CJK, lone surrogate, astral",
    )
    floats = [
        0.0,
        -0.0,
        1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
        5e-324,
        1.7976931348623157e308,
    ]
    add("syn_floats", "synthetic", pickle.dumps(floats, 4), load_check="real")
    ints = [
        0,
        1,
        255,
        256,
        65535,
        65536,
        -1,
        -128,
        -129,
        2**31 - 1,
        -(2**31),
        2**31,
        -(2**31) - 1,
        2**63 - 1,
        2**63,
        2**64 - 1,
        2**64,
        -(2**63),
        -(2**64),
        2**2100,
        -(2**2100),
    ]
    add(
        "syn_ints",
        "synthetic",
        pickle.dumps(ints, 4),
        load_check="real",
        note="BININT1/BININT2/BININT/LONG1 and LONG4 (2**2100 needs 263 bytes)",
    )
    add(
        "syn_batches",
        "synthetic",
        pickle.dumps(
            {"l": list(range(2500)), "d": {i: str(i) for i in range(1500)}, "s": set(range(1200))},
            4,
        ),
        load_check="real",
        note="APPENDS/SETITEMS/ADDITEMS batching",
    )
    shared = ["x"]
    nested = {"a": shared, "b": shared, "t": (shared, shared), "o": collections.OrderedDict(z=1)}
    for proto in (2, 3, 4, 5):
        add(
            f"syn_dumps_p{proto}",
            "synthetic",
            pickle.dumps(
                [
                    nested,
                    b"bytes",
                    bytearray(b"ba"),
                    frozenset({1}),
                    {2},
                    3.25,
                    None,
                    True,
                    False,
                    "s",
                    (),
                    (1,),
                    (1, 2),
                    (1, 2, 3),
                    (1, 2, 3, 4),
                    complex(1, 2),
                ],
                proto,
            ),
            load_check="real",
        )
    deep = None
    for _ in range(40):
        deep = [deep]
    add("syn_deep_list", "synthetic", pickle.dumps(deep, 4), load_check="real", note="depth 41")
    cyc = []
    cyc.append(cyc)
    add("syn_list_cycle", "synthetic", pickle.dumps(cyc, 4), load_check="real")


def negatives(corpus):
    """Streams with opcodes outside the subset; the C++ decoder must reject them (positive control)."""
    add = corpus.add
    add(
        "neg_persid",
        "negative",
        asm("PROTO", u1(4), "PERSID", b"pid\n", "STOP"),
        expect="unsupported_opcode",
    )
    add(
        "neg_inst",
        "negative",
        asm("PROTO", u1(2), "MARK", "INST", b"mod\nCls\n", "STOP"),
        expect="unsupported_opcode",
    )
    add(
        "neg_obj",
        "negative",
        asm("PROTO", u1(2), "MARK", "GLOBAL", b"mod\nCls\n", "OBJ", "STOP"),
        expect="unsupported_opcode",
    )
    add(
        "neg_binpersid",
        "negative",
        asm("PROTO", u1(4), "NONE", "BINPERSID", "STOP"),
        expect="unsupported_opcode",
    )
    add(
        "neg_ext1",
        "negative",
        asm("PROTO", u1(2), "EXT1", u1(1), "STOP"),
        expect="unsupported_opcode",
    )
    add(
        "neg_next_buffer",
        "negative",
        asm("PROTO", u1(5), "NEXT_BUFFER", "STOP"),
        expect="unsupported_opcode",
    )
    add(
        "neg_binstring",
        "negative",
        asm("PROTO", u1(2), "SHORT_BINSTRING", u1(1), b"a", "STOP"),
        expect="unsupported_opcode",
    )


# ----------------------------------------------------------------------------- V-01 HMAC vectors


def sha256ctr(seed, length):
    """Deterministic payload: SHA-256(seed || counter_le64) blocks; the C++ test regenerates it."""
    out = bytearray()
    counter = 0
    while len(out) < length:
        out += hashlib.sha256(seed + counter.to_bytes(8, "little")).digest()
        counter += 1
    return bytes(out[:length])


def make_signer(use_ipc):
    """Returns (sign(key, payload) -> frame, prepare(key, obj) -> frame, source label)."""
    if use_ipc:
        from tensorrt_llm.executor.ipc import ZeroMqQueue

        def queue(key):
            q = object.__new__(ZeroMqQueue)
            q.socket, q.context = None, None  # __del__ calls close()
            q.hmac_key, q.use_hmac_encryption = key, True
            return q

        return (
            lambda key, payload: queue(key)._sign_data(payload),
            lambda key, obj: queue(key)._prepare_data(obj),
            "tensorrt_llm.executor.ipc.ZeroMqQueue",
        )

    def sign(key, payload):
        return payload + hmac.new(key, payload, hashlib.sha256).digest()

    return sign, (lambda key, obj: sign(key, pickle.dumps(obj))), "stdlib-hmac (--no-trtllm)"


def hmac_vectors(corpus, rng, use_ipc, objects):
    sign, prepare, source = make_signer(use_ipc)
    sizes = [
        0,
        1,
        2,
        31,
        32,
        33,
        63,
        64,
        65,
        127,
        128,
        255,
        256,
        1023,
        1024,
        4095,
        4096,
        65535,
        65536,
    ]
    sizes += sorted(rng.randrange(1, INLINE_PAYLOAD_LIMIT) for _ in range(60))
    sizes += [
        INLINE_PAYLOAD_LIMIT + 7,
        MAX_FRAME_PAYLOAD - 1,
        MAX_FRAME_PAYLOAD,
        MAX_FRAME_PAYLOAD + 1,
    ]
    key_lens = [32] * 8 + [1, 16, 63, 64, 65, 100]
    vectors = []
    for i, n in enumerate(sizes):
        key = rng.randbytes(key_lens[i % len(key_lens)])
        vec = {
            "id": i,
            "kind": "raw",
            "key_hex": key.hex(),
            "payload_len": n,
            "expect_open": "ok" if n <= MAX_FRAME_PAYLOAD else "too_large",
        }
        if n <= INLINE_PAYLOAD_LIMIT:
            payload = rng.randbytes(n)
            vec["frame"] = f"v01/{i:03d}.frame"
        else:
            seed = rng.randbytes(16)
            payload = sha256ctr(seed, n)
            vec["payload_gen"] = {"algo": "sha256ctr", "seed_hex": seed.hex()}
        frame = sign(key, payload)
        assert frame[:-32] == payload and len(frame) == n + 32
        vec["mac_hex"] = frame[-32:].hex()
        vec["payload_sha256"] = sha256(payload)
        if "frame" in vec:
            (corpus.root / vec["frame"]).write_bytes(frame)
        vectors.append(vec)
    for name, obj in objects:
        i = len(vectors)
        key = rng.randbytes(32)
        frame = prepare(key, obj)
        vec = {
            "id": i,
            "kind": "prepare_data",
            "object": name,
            "key_hex": key.hex(),
            "payload_len": len(frame) - 32,
            "frame": f"v01/{i:03d}.frame",
            "mac_hex": frame[-32:].hex(),
            "payload_sha256": sha256(frame[:-32]),
            "expect_open": "ok",
        }
        (corpus.root / vec["frame"]).write_bytes(frame)
        vectors.append(vec)
    return {"source": source, "vectors": vectors}


# ----------------------------------------------------------------------------- real objects


class _FakeTokenizer:
    eos_token_id = 2
    pad_token_id = None

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class _FakeGenerationConfig:
    eos_token_id = [2, 151643, 151645]


def request_configs(rng, count):
    """Profile-v1 GenerateRequest field combinations: one field at a time at its edges, then random mixes."""
    edges = [
        {},
        {"temperature": 0.0},
        {"temperature": 2.0},
        {"top_p": 1e-6},
        {"top_p": 1.0},
        {"top_k": 0},
        {"top_k": 1},
        {"top_k": 2**31 - 1},
        {"min_p": 0.0},
        {"min_p": 1.0},
        {"seed": 0},
        {"seed": 2**63},
        {"seed": 2**64 - 1},
        {"frequency_penalty": -2.0},
        {"frequency_penalty": 2.0},
        {"presence_penalty": 1.5},
        {"repetition_penalty": 0.5},
        {"repetition_penalty": 1.3},
        {"max_tokens": 1},
        {"max_tokens": 2**32 - 1},
        {"min_tokens": 0},
        {"min_tokens": 7},
        {"stop_token_ids": []},
        {"stop_token_ids": [2]},
        {"stop_token_ids": [5, 5, 151643]},
        {"stop_token_ids": list(range(100, 164))},
        {"ignore_eos": True},
        {"ignore_eos": False},
        {"include_stop_in_output": True},
        {"cache_salt": "s"},
        {"cache_salt": "日本語-salt"},
        {"cache_salt": "x" * 256},
        {"prompt_len": 1},
        {"prompt_len": 8192},
        {"prompt_len": 100000},
        {"prompt_array": True},
        {"detokenize": None},
    ]
    configs = list(edges)
    while len(configs) < count:
        c = {"prompt_len": rng.choice([1, 2, 5, 17, 128, 1000, 4096]), "detokenize": False}
        for k, gen in (
            ("temperature", lambda: rng.choice([0.0, 0.3, 0.7, 1.0, 1.9])),
            ("top_p", lambda: rng.choice([0.1, 0.5, 0.95, 1.0])),
            ("top_k", lambda: rng.choice([0, 1, 40, 1000])),
            ("min_p", lambda: rng.choice([0.0, 0.05, 0.5])),
            ("seed", lambda: rng.randrange(2**64)),
            ("frequency_penalty", lambda: rng.uniform(-2, 2)),
            ("presence_penalty", lambda: rng.uniform(-2, 2)),
            ("repetition_penalty", lambda: rng.uniform(0.5, 2)),
            ("max_tokens", lambda: rng.choice([1, 16, 33, 128, 1024])),
            ("min_tokens", lambda: rng.choice([0, 1, 8])),
            ("stop_token_ids", lambda: [rng.randrange(32000) for _ in range(rng.randrange(4))]),
            ("ignore_eos", lambda: rng.random() < 0.5),
            ("include_stop_in_output", lambda: rng.random() < 0.3),
            ("cache_salt", lambda: rng.choice([None, "salt-%d" % rng.randrange(1000)])),
            ("prompt_array", lambda: rng.random() < 0.3),
        ):
            if rng.random() < 0.45:
                c[k] = gen()
        configs.append(c)
    return configs


def build_generation_request(cfg, index, rng):
    import numpy as np

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import namespace_client_id
    from tensorrt_llm.grpc.openengine.bindings import generation_pb2
    from tensorrt_llm.grpc.openengine.request_mapping import sampling_params_from_request

    prompt = [rng.randrange(1, 32000) for _ in range(cfg.get("prompt_len", 8))]
    req = generation_pb2.GenerateRequest(request_id=f"d1-corpus-{index}", model="m")
    req.token_ids.ids.extend(prompt)
    for k in (
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "frequency_penalty",
        "presence_penalty",
        "repetition_penalty",
    ):
        if k in cfg:
            setattr(req.sampling, k, cfg[k])
    for k in ("max_tokens", "min_tokens", "ignore_eos", "include_stop_in_output"):
        if k in cfg:
            setattr(req.stopping, k, cfg[k])
    for t in cfg.get("stop_token_ids", []):
        req.stopping.conditions.add(stop_token_id=t)
    if cfg.get("detokenize", False) is not None:
        req.extra.fields["detokenize"].bool_value = bool(cfg.get("detokenize", False))
    sp = sampling_params_from_request(req)
    sp._setup(_FakeTokenizer(), None, _FakeGenerationConfig())
    sp._stream_interval = 1
    sp._decoder_output_token_prefix = ()
    prompt_arg = np.asarray(prompt, dtype=np.int32) if cfg.get("prompt_array") else prompt
    gr = GenerationRequest(prompt_arg, sp, streaming=True, cache_salt=cfg.get("cache_salt"))
    return gr.set_id(namespace_client_id(FRONTEND_ID, 1000 + index))


class ResponseFactory:
    """LlmResponse objects built through the product path.

    LlmRequest is built by executor_request_to_llm_request, tokens are added with add_new_token,
    and results come from LlmRequest.create_response() (as the S-NX stub does).
    """

    def __init__(self, rng):
        from tensorrt_llm._torch.pyexecutor.llm_request import (
            LlmRequestState,
            executor_request_to_llm_request,
        )
        from tensorrt_llm.bindings import executor as tllm
        from tensorrt_llm.executor.utils import namespace_client_id

        self.rng, self.tllm, self.to_llm = rng, tllm, executor_request_to_llm_request
        self.generating = LlmRequestState.GENERATION_IN_PROGRESS
        self.cid = namespace_client_id
        self.next_id = 1

    def request(self, prompt_len, max_new):
        tllm = self.tllm
        req_id = self.next_id
        self.next_id += 1
        er = tllm.Request(
            input_token_ids=[self.rng.randrange(1, 32000) for _ in range(prompt_len)],
            max_tokens=max_new,
            streaming=True,
            sampling_config=tllm.SamplingConfig(1),
            output_config=tllm.OutputConfig(),
            end_id=2,
            client_id=self.cid(FRONTEND_ID, req_id),
        )
        return self.to_llm(req_id, er, [], False)

    def step(self, llm, tokens, it, cached=0):
        for t in tokens:
            llm.add_new_token(t, 0)
        llm.state = self.generating
        llm.py_decoding_iter = it
        return self.respond(llm, cached)

    def finish(self, llm, reason, tokens=(), cached=0):
        for t in tokens:
            llm.add_new_token(t, 0)
        llm.finish_by_reason(getattr(self.tllm.FinishReason, reason))
        return self.respond(llm, cached)

    def respond(self, llm, cached):
        resp = llm.create_response()
        if resp is None:
            raise RuntimeError("create_response() returned None")
        resp.result.cached_tokens = cached
        return resp


def real_objects(corpus, rng, gr_count, prepare_objects):
    """GenerationRequest / CancellingRequest (V-03 inputs) and rank0 response batches."""
    from tensorrt_llm.executor.request import CancellingRequest
    from tensorrt_llm.executor.result import ResponseWrapper
    from tensorrt_llm.executor.utils import ErrorResponse, RequestError, namespace_client_id

    skipped = []
    made = 0
    for i, cfg in enumerate(request_configs(rng, gr_count + 20)):
        if made >= gr_count:
            break
        try:
            gr = build_generation_request(cfg, i, rng)
        except ValueError as e:  # a random mix that SamplingParams._validate rejects
            skipped.append({"config": cfg, "error": str(e)})
            continue
        data = pickle.dumps(gr)  # default protocol, as ipc.py sends it
        corpus.add(
            f"gr_{i:04d}",
            "generation_request",
            data,
            v03=True,
            load_check="real",
            note=json.dumps(cfg, sort_keys=True),
        )
        if made < 4:
            prepare_objects.append((f"gr_{i:04d}", gr))
        made += 1
    for k, cid in enumerate(
        [namespace_client_id(FRONTEND_ID, 1), namespace_client_id(FRONTEND_ID, 2**57 - 1)]
    ):
        corpus.add(
            f"cancel_{k}",
            "cancelling_request",
            pickle.dumps(CancellingRequest(cid)),
            v03=True,
            load_check="real",
        )
        prepare_objects.append((f"cancel_{k}", CancellingRequest(cid)))

    f = ResponseFactory(rng)
    batches = {}
    a, b, c, d = f.request(5, 4), f.request(300, 3), f.request(1, 2), f.request(64, 8)
    batches["resp_first"] = [f.step(a, [11], 1, cached=0)]
    batches["resp_first_cached"] = [f.step(b, [12], 1, cached=256)]
    batches["resp_middle_multi"] = [f.step(a, [13], 2), f.step(b, [14, 15], 2, cached=256)]
    batches["resp_final_length"] = [f.step(a, [16], 3), f.finish(a, "LENGTH", [17])]
    batches["resp_cancelled"] = [f.finish(b, "CANCELLED", cached=256)]
    batches["resp_end_id"] = [f.step(c, [9], 1), f.finish(c, "END_ID", [2])]
    batches["resp_stop_words"] = [f.step(d, [7], 1), f.finish(d, "STOP_WORDS", [8])]
    e = f.request(10, 2)
    batches["resp_timed_out"] = [f.step(e, [3], 1), f.finish(e, "TIMED_OUT", [4])]
    w = f.request(9, 2)
    batches["resp_wrapper"] = [
        ResponseWrapper(f.step(w, [21], 1), None, {"arrival_time": 1.0, "first_token_time": 1.5})
    ]
    cid_err = namespace_client_id(FRONTEND_ID, 4242)
    batches["resp_error_str"] = [ErrorResponse(cid_err, "max_tokens must be positive", 77)]
    batches["resp_error_request_error"] = [
        ErrorResponse(
            cid_err, RequestError("The sum of prompt length and max_tokens exceeds max_seq_len"), 78
        )
    ]
    batches["resp_none_sentinel"] = [None]
    g = f.request(33, 6)
    big = [f.step(g, [rng.randrange(32000) for _ in range(5)], 1)]
    batches["resp_mixed"] = [
        f.step(f.request(4, 2), [1], 1),
        ResponseWrapper(f.step(f.request(4, 2), [2], 1), None, None),
        ErrorResponse(cid_err, "bad", 79),
        *big,
    ]
    lots = []
    for _ in range(64):
        r = f.request(rng.randrange(1, 200), 2)
        lots.append(f.step(r, [rng.randrange(32000)], 1, cached=rng.randrange(0, 64)))
    batches["resp_batch_64"] = lots
    for name, batch in batches.items():
        corpus.add(name, "response_batch", pickle.dumps(batch), load_check="real")
    prepare_objects.extend([("resp_mixed", batches["resp_mixed"]), ("resp_none_sentinel", [None])])
    return skipped


def plain_objects():
    """Objects signed with _prepare_data in --no-trtllm mode (and in addition to the real ones)."""
    return [
        (f"plain_{i}", obj)
        for i, obj in enumerate(
            [
                None,
                [None],
                0,
                "s",
                b"b",
                list(range(100)),
                {"k": [1.5, None]},
                ("t", 1),
                {1, 2},
                2**70,
                "日本語" * 50,
                [b"\x00" * 5000],
                {"nested": {"deep": [[[]]]}},
                float("nan"),
                True,
                (),
                [],
                {},
                bytearray(3),
                frozenset({"a"}),
            ]
        )
    ]


# ----------------------------------------------------------------------------- main


def git_head(repo):
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--out-root", required=True, type=Path, help="corpus root (e.g. functional/corpus)"
    )
    ap.add_argument("--tag", default="", help="suffix of the output directory name")
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--gr-count", type=int, default=240, help="GenerationRequest items")
    ap.add_argument(
        "--no-trtllm", action="store_true", help="skip everything that imports tensorrt_llm"
    )
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[5]
    head = git_head(repo)
    out = args.out_root / (head[:10] + (f"-{args.tag}" if args.tag else ""))
    if out.exists():
        sys.exit(f"{out} exists; pick another --tag")
    rng = random.Random(args.seed)
    corpus = Corpus(out)
    synthetic(corpus)
    negatives(corpus)
    prepare_objects = plain_objects()
    skipped, real = [], "NOT RUN (--no-trtllm)"
    if not args.no_trtllm:
        skipped = real_objects(corpus, rng, args.gr_count, prepare_objects)
        real = "ok"
    hmac_info = hmac_vectors(corpus, rng, not args.no_trtllm, prepare_objects)

    covered = set(corpus.coverage)
    missing = sorted(set(canonical.SUPPORTED_OPCODES) - covered)
    manifest = {
        "generator": "tests/unittest/grpc/openengine/d1_corpus/gen_corpus.py",
        "git_head": head,
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": sys.version,
        "pickle_default_protocol": pickle.DEFAULT_PROTOCOL,
        "seed": args.seed,
        "real_objects": real,
        "skipped_request_configs": skipped,
        "items": corpus.items,
        "hmac": hmac_info,
        "opcode_coverage": {
            "supported": canonical.SUPPORTED_OPCODES,
            "counts": {k: corpus.coverage[k] for k in sorted(corpus.coverage)},
            "missing": missing,
            "percent": round(
                100.0
                * len(covered & set(canonical.SUPPORTED_OPCODES))
                / len(canonical.SUPPORTED_OPCODES),
                2,
            ),
        },
    }
    (out / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8"
    )
    sums = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            sums.append(f"{sha256(p.read_bytes())}  {p.relative_to(out)}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="ascii")
    groups = collections.Counter(it["group"] for it in corpus.items)
    print(
        f"corpus {out}: {len(corpus.items)} pickle items {dict(groups)}, {len(hmac_info['vectors'])} hmac vectors, "
        f"opcode coverage {manifest['opcode_coverage']['percent']}% missing={missing}, real_objects={real}"
    )
    print(f"MANIFEST sha256 {sha256((out / 'MANIFEST.json').read_bytes())}")
    if missing:
        sys.exit("opcode coverage below 100%")


if __name__ == "__main__":
    main()
