# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-language CPU interop test: Python trtllm.engine.v1 client <-> Rust q36-serve-grpc."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

# Stub top-level tensorrt_llm packages when compiled C++ bindings are absent (CPU-only nodes).
_REPO_ROOT = Path(__file__).resolve().parents[4]
_PKG_DIR = _REPO_ROOT / "tensorrt_llm"
if "tensorrt_llm" not in sys.modules:
    _pkg = types.ModuleType("tensorrt_llm")
    _pkg.__path__ = [str(_PKG_DIR)]  # type: ignore[attr-defined]
    sys.modules["tensorrt_llm"] = _pkg
if "tensorrt_llm.llmapi" not in sys.modules:
    _llmapi_pkg = types.ModuleType("tensorrt_llm.llmapi")
    _llmapi_pkg.__path__ = [str(_PKG_DIR / "llmapi")]  # type: ignore[attr-defined]
    sys.modules["tensorrt_llm.llmapi"] = _llmapi_pkg
if "tensorrt_llm.llmapi.engine_client" not in sys.modules:
    _ec_pkg = types.ModuleType("tensorrt_llm.llmapi.engine_client")
    _ec_pkg.__path__ = [str(_PKG_DIR / "llmapi" / "engine_client")]  # type: ignore[attr-defined]
    sys.modules["tensorrt_llm.llmapi.engine_client"] = _ec_pkg

import grpc

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.llmapi.engine_client.grpc import (
    CapabilityCache,
    ControlClient,
    EngineRequestError,
    SessionClient,
    compare_tokenizer_fingerprint,
    compute_local_tokenizer_fingerprint,
)


class _MinimalTokenizer:
    def __init__(self, tok_dir: Path) -> None:
        tj = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
        ids = set(tj["model"]["vocab"].values())
        for at in tj.get("added_tokens", []):
            ids.add(at["id"])
        tc = json.loads((tok_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        for k in tc.get("added_tokens_decoder", {}):
            ids.add(int(k))
        self._vocab_len = len(ids)
        self.eos_token_id = 248046
        self.bos_token_id = None

    def __len__(self) -> int:
        return self._vocab_len


def _make_fake_tokenizer_dir(tmp: Path) -> Path:
    tok_dir = tmp / "tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    (tok_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "text_config": {"vocab_size": 248320, "eos_token_id": 248044},
            }
        ),
        encoding="utf-8",
    )
    (tok_dir / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [248046, 248044]}),
        encoding="utf-8",
    )
    (tok_dir / "tokenizer.json").write_text(
        json.dumps(
            {
                "model": {"vocab": {"hello": 0, "world": 1, "foo": 2}},
                "added_tokens": [
                    {"id": 248044, "content": "<|endoftext|>"},
                    {"id": 248046, "content": "<|im_end|>"},
                ],
            }
        ),
        encoding="utf-8",
    )
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": None,
                "eos_token": "<|im_end|>",
                "added_tokens_decoder": {
                    "248044": {"content": "<|endoftext|>"},
                    "248046": {"content": "<|im_end|>"},
                    "248070": {"content": "<|audio_start|>"},
                },
            }
        ),
        encoding="utf-8",
    )
    (tok_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    return tok_dir


async def _run_interop(binary: str, model_dir: Path | None) -> None:
    with tempfile.TemporaryDirectory(prefix="q36_interop_") as tmp_str:
        tmp = Path(tmp_str)
        tok_dir = model_dir if model_dir is not None else _make_fake_tokenizer_dir(tmp)
        addr_file = tmp / "addr.txt"

        cmd = [
            binary,
            "--mock",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--report-addr",
            str(addr_file),
            "--model",
            str(tok_dir),
            "--max-model-len",
            "8192",
            "--mock-kv-pages",
            "256",
            "--mock-step-ms",
            "1",
            "--mock-script-tokens",
            "10,20,30,248046,40",
            "--mock-filler-tokens",
            "50,60",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 15.0
            while not addr_file.is_file():
                if proc.poll() is not None:
                    out, err = proc.communicate(timeout=2)
                    raise RuntimeError(
                        f"q36-serve-grpc exited early ({proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}"
                    )
                if time.monotonic() > deadline:
                    raise TimeoutError("Timed out waiting for q36-serve-grpc --report-addr")
                await asyncio.sleep(0.05)

            endpoint = addr_file.read_text(encoding="utf-8").strip()
            print(f"[interop] Connected to Rust q36-serve-grpc at {endpoint}")

            channel = grpc.aio.insecure_channel(endpoint)
            try:
                control = ControlClient(channel)
                assert await control.grpc_health_check("") == 1  # SERVING
                assert await control.grpc_health_check("liveness") == 1
                assert await control.grpc_health_check("readiness") == 1
                assert await control.grpc_health_check("inference") == 1
                assert await control.is_grpc_ready()
                assert await control.is_grpc_live()

                info = await control.get_info()
                caps = info.capabilities
                assert caps.model.engine_name == "qwen3.6-single-engine"
                assert caps.kv.tokens_per_block == 128
                assert caps.kv.total_blocks == 256

                # Verify CAP-02 TokenizerFingerprint byte-for-byte match against Python engine_client
                if model_dir is None:
                    local_tok = _MinimalTokenizer(tok_dir)
                else:
                    try:
                        from transformers import AutoTokenizer

                        local_tok = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=True)
                    except ImportError:
                        local_tok = _MinimalTokenizer(tok_dir)
                local_fp = compute_local_tokenizer_fingerprint(local_tok, tok_dir)
                mismatches = compare_tokenizer_fingerprint(local_fp, caps.tokenizer)
                assert not mismatches, f"CAP-02 fingerprint mismatch: {mismatches}"
                print(
                    f"[interop] CAP-02 TokenizerFingerprint matched exactly "
                    f"(vocab_size={caps.tokenizer.vocab_size}, eos={list(caps.tokenizer.eos_token_ids)}, "
                    f"files_sha256={caps.tokenizer.files_sha256.hex()[:16]}...)"
                )

                health = await control.health(probe=True)
                assert health.state == pb.control_pb2.HEALTH_STATE_SERVING
                assert any(c.name == "inference_probe" and c.ok for c in health.checks)

                load = await control.get_load()
                assert load.sampled_at_unix_nanos > 0
                assert load.kv_blocks_total == 256

                kv_cap = await control.get_kv_capacity()
                assert kv_cap.max_blocks == 256
                assert kv_cap.tokens_per_block == 128

                # Open persistent bidirectional SessionClient
                cap_cache = CapabilityCache(caps)
                session = SessionClient(
                    channel,
                    capabilities=cap_cache,
                    frontend_label="python-interop-test",
                    want_iteration_stats=True,
                )
                state = await session.open()
                assert state.version_major == 1
                assert state.version_minor == 1
                print(f"[interop] Session accepted: session_id={state.session_id}")

                # 1) Streaming request stopping at END_ID (248046)
                req1 = pb.request_pb2.Request(
                    handle=1,
                    request_id="py-req-1",
                    prompt_tokens=[1, 2, 3, 4],
                    streaming=True,
                    sampling=pb.request_pb2.SamplingParams(
                        temperature=0.8,
                        top_k=0,
                        top_p=0.95,
                        presence_penalty=0.25,
                        repetition_penalty=1.05,
                        seed=42,
                    ),
                    stop=pb.request_pb2.StopParams(
                        max_tokens=16,
                        end_id=248046,
                    ),
                    output=pb.request_pb2.OutputOptions(
                        metrics=pb.request_pb2.MetricsRequest(perf=True, decoding_stats=True)
                    ),
                )
                cap_cache.validate_request(req1)
                stream1 = session.submit(req1)
                got_tokens = []
                last_row = None
                async for row in stream1:
                    got_tokens.extend(row.tokens)
                    last_row = row
                assert got_tokens == [10, 20, 30, 248046], f"got {got_tokens}"
                assert last_row is not None
                assert last_row.finish == pb.common_pb2.FINISH_REASON_END_ID
                assert last_row.final_info.usage.completion_tokens == 4
                print("[interop] Streaming END_ID passed")

                # 2) Non-streaming multi-token stop sequence [20, 30]
                req2 = pb.request_pb2.Request(
                    handle=2,
                    request_id="py-req-2",
                    prompt_tokens=[5, 6, 7],
                    streaming=False,
                    stop=pb.request_pb2.StopParams(
                        max_tokens=16,
                        end_id=248046,
                        sequences=[pb.common_pb2.TokenSeq(tokens=[20, 30])],
                    ),
                )
                cap_cache.validate_request(req2)
                rows2 = [r async for r in session.submit(req2)]
                assert len(rows2) == 1
                assert rows2[0].tokens == [10, 20, 30]
                assert rows2[0].finish == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
                assert rows2[0].stop_index == 0
                print("[interop] Non-streaming multi-token STOP_SEQUENCE passed")

                # 3) Prefix cache reuse via real q36-sched (> 256 shared prompt tokens)
                long_prompt = list(range(1, 300))
                req3a = pb.request_pb2.Request(
                    handle=3,
                    prompt_tokens=long_prompt,
                    streaming=False,
                    stop=pb.request_pb2.StopParams(max_tokens=2, end_id=248046),
                )
                _ = [r async for r in session.submit(req3a)]

                req3b = pb.request_pb2.Request(
                    handle=4,
                    prompt_tokens=long_prompt + [999],
                    streaming=False,
                    stop=pb.request_pb2.StopParams(max_tokens=2, end_id=248046),
                )
                rows3b = [r async for r in session.submit(req3b)]
                assert rows3b[0].cached_tokens >= 256, f"cached_tokens={rows3b[0].cached_tokens}"
                print(f"[interop] Prefix cache reuse passed (cached_tokens={rows3b[0].cached_tokens})")

                # 4) Server-side rejection check (bypass client pre-validation with validate=False)
                bad_req = pb.request_pb2.Request(
                    handle=5,
                    prompt_tokens=[1, 2, 3],
                    streaming=True,
                    sampling=pb.request_pb2.SamplingParams(min_p=0.1),
                    stop=pb.request_pb2.StopParams(max_tokens=4),
                )
                try:
                    _ = [r async for r in session.submit(bad_req, validate=False)]
                    raise AssertionError("expected EngineRequestError for unsupported min_p")
                except EngineRequestError as exc:
                    assert exc.code == pb.common_pb2.ERROR_CODE_UNSUPPORTED, f"unexpected code {exc.code}"
                print("[interop] Server-side ERROR_CODE_UNSUPPORTED rejection passed")

                stats_resp = await control.get_iteration_stats(max_count=16)
                assert len(stats_resp.stats) > 0, "expected iteration stats"
                print(f"[interop] ControlService.GetIterationStats passed ({len(stats_resp.stats)} entries)")

                await session.close()
            finally:
                await channel.close()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def main() -> None:
    binary = os.environ.get("Q36_SERVE_GRPC_BIN")
    if not binary:
        if len(sys.argv) < 2:
            raise SystemExit("usage: test_python_interop.py <path-to-q36-serve-grpc> [model_dir]")
        binary = sys.argv[1]
    model_dir = Path(sys.argv[2]) if len(sys.argv) >= 3 else None
    asyncio.run(_run_interop(binary, model_dir))
    print("[interop] ALL PYTHON <-> RUST INTEROP CHECKS PASSED")


if __name__ == "__main__":
    main()
