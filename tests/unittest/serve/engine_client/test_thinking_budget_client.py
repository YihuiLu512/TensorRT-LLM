# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for client-side thinking_token_budget monitor & cancel-and-continue (Scheme A)."""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
from pathlib import Path
from typing import Any

import pytest

from tensorrt_llm.grpc.serve_engine import ServeEngineServer
from tensorrt_llm.serve.engine_client import (
    ServeEngineLLM,
    ThinkingBudgetMonitor,
    ThinkingBudgetSpec,
)

# grpc.aio's CyGRPC poller thread (_poll_wrapper) outlives individual asyncio.run() loops.
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


def _load_grpc_conftest() -> Any:
    import sys

    p = Path(__file__).resolve().parents[2] / "grpc" / "serve_engine" / "conftest.py"
    name = "_grpc_se_conftest"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclasses.dataclass
class _SP:
    max_tokens: int = 16
    thinking_token_budget: int | None = None
    _thinking_start_token_ids: list[int] | None = None
    _thinking_end_token_ids: list[int] | None = None
    detokenize: bool = False
    n: int = 1


def test_thinking_budget_monitor_exact_cut_and_overshoot() -> None:
    spec = ThinkingBudgetSpec(budget=3, start_tokens=(100,), end_tokens=(101, 102))
    mon = ThinkingBudgetMonitor(spec, prompt_token_ids=[1, 2, 100])

    # 2 reasoning tokens: under budget
    assert mon.check_step([10, 11]) is None
    # Next step delivers 3 tokens in one frame: 12 hits budget=3, 13 & 14 are overshoot
    trig = mon.check_step([12, 13, 14])
    assert trig is not None
    assert trig.keep_generated_len == 3
    assert trig.append_end_tokens == (101, 102)
    assert trig.overshoot_tokens == 2


def test_thinking_budget_monitor_partial_end_tag_and_closed_block() -> None:
    spec = ThinkingBudgetSpec(budget=2, start_tokens=(100,), end_tokens=(101, 102))
    mon = ThinkingBudgetMonitor(spec, prompt_token_ids=[1, 100])

    # Reasoning closes naturally before budget -> never triggers
    assert mon.check_step([10, 101, 102, 20, 21, 22]) is None

    # Partial end tag right after budget reached -> [10, 11] hits budget=2 on token 11;
    # 101 is overshoot in the same batch (so keep=2, append full (101, 102)).
    mon2 = ThinkingBudgetMonitor(spec, prompt_token_ids=[1, 100])
    assert mon2.check_step([10]) is None
    trig = mon2.check_step([11, 101])
    assert trig is not None
    assert trig.keep_generated_len == 2
    assert trig.append_end_tokens == (101, 102)
    assert trig.overshoot_tokens == 1

    # Partial end tag emitted before budget=2 with multi-token end_seq (101, 102) when budget=3:
    # [10, 11, 101] has 3 tokens ending in prefix (101,) -> budget - 1 = 2 before 101, still < 3.
    # Next token [12] does not complete end tag -> hits budget=3 at [10, 11, 101].
    mon3 = ThinkingBudgetMonitor(
        ThinkingBudgetSpec(budget=2, start_tokens=(100,), end_tokens=(101, 102)),
        prompt_token_ids=[1, 100, 10, 11],
    )
    # Prompt already has 2 thinking tokens; first generated token 101 is partial end_seq -> only append (102,)!
    trig3 = mon3.check_step([101])
    assert trig3 is not None
    assert trig3.keep_generated_len == 1
    assert trig3.append_end_tokens == (102,)
    assert trig3.overshoot_tokens == 0


def test_client_thinking_budget_cancel_and_continue_e2e() -> None:
    """Verify ServeEngineLLM cancels leg 1, injects </think>, and continues on leg 2 without wire fields."""
    gconf = _load_grpc_conftest()
    FakeLLM = gconf.FakeLLM
    FakeOutput = gconf.FakeOutput
    FakeRequestHandle = gconf.FakeRequestHandle
    FakeResult = gconf.FakeResult

    async def _run() -> None:
        llm = FakeLLM()
        submitted_prompts: list[list[int]] = []
        submitted_max_tokens: list[int] = []
        leg1_handle_ref: list[Any] = []

        def _handler(inputs: Any, **kwargs: Any) -> Any:
            prompt = list(inputs["prompt_token_ids"])
            sp = kwargs["sampling_params"]
            submitted_prompts.append(prompt)
            submitted_max_tokens.append(int(sp.max_tokens))

            if len(submitted_prompts) == 1:
                # Leg 1: emits 5 reasoning tokens inside open <think> (id=100), never closes it.
                h = FakeRequestHandle(
                    [
                        FakeResult(
                            prompt_token_ids=prompt,
                            outputs=[FakeOutput(index=0, token_ids=[10])],
                            iter=1,
                        ),
                        FakeResult(
                            prompt_token_ids=prompt,
                            outputs=[FakeOutput(index=0, token_ids=[10, 11])],
                            iter=2,
                        ),
                        FakeResult(
                            prompt_token_ids=prompt,
                            outputs=[FakeOutput(index=0, token_ids=[10, 11, 12])],
                            iter=3,
                        ),
                        FakeResult(
                            prompt_token_ids=prompt,
                            outputs=[
                                FakeOutput(
                                    index=0, token_ids=[10, 11, 12, 13, 14], finish_reason="length"
                                )
                            ],
                            finished=True,
                            iter=4,
                        ),
                    ],
                    step_delay_s=0.01,
                )
                leg1_handle_ref.append(h)
                return h
            # Leg 2: continuation after </think> (id=101) — produces final answer tokens [50, 51].
            return FakeRequestHandle(
                [
                    FakeResult(
                        prompt_token_ids=prompt,
                        outputs=[FakeOutput(index=0, token_ids=[50])],
                        iter=5,
                    ),
                    FakeResult(
                        prompt_token_ids=prompt,
                        outputs=[FakeOutput(index=0, token_ids=[50, 51], finish_reason="stop")],
                        finished=True,
                        iter=6,
                    ),
                ]
            )

        llm.custom_handler = _handler

        server = ServeEngineServer(
            "127.0.0.1", 0, llm, model="tb-model", server_impl="python", health_check_interval_s=0
        )
        await server.start()
        client = ServeEngineLLM(endpoint=server.address, tokenizer=llm.tokenizer)
        await client.start(start_health_watcher=False)
        try:
            sp = _SP(
                max_tokens=10,
                thinking_token_budget=3,
                _thinking_start_token_ids=[100],
                _thinking_end_token_ids=[101],
            )
            req_out = client.generate_async([1, 2, 100], sampling_params=sp, streaming=True)
            chunks = []
            async for step in req_out:
                chunks.append(list(step.outputs[0].token_ids))

            # Exact expected sequence: 3 thinking tokens [10, 11, 12] + forced </think> [101] + answer [50, 51]
            assert req_out.outputs[0].token_ids == [10, 11, 12, 101, 50, 51]
            assert req_out.outputs[0].finish_reason == "stop"
            assert req_out._thinking_continuations == 1
            # Original prompt_token_ids must NOT be overwritten by leg 2's extended PromptInfo
            assert req_out.prompt_token_ids == [1, 2, 100]

            # Verify engine received two legs: leg 2 prompt = leg 1 prompt + [10, 11, 12, 101], max_tokens = 10 - 4 = 6
            assert len(submitted_prompts) == 2
            assert submitted_prompts[0] == [1, 2, 100]
            assert submitted_prompts[1] == [1, 2, 100, 10, 11, 12, 101]
            assert submitted_max_tokens == [10, 6]

            # Also test non-streaming caller with thinking_token_budget (internally streams to monitor)
            submitted_prompts.clear()
            submitted_max_tokens.clear()
            req_out2 = client.generate_async([1, 2, 100], sampling_params=sp, streaming=False)
            final_out = await req_out2.aresult()
            assert final_out.outputs[0].token_ids == [10, 11, 12, 101, 50, 51]
            assert final_out.prompt_token_ids == [1, 2, 100]
            assert len(submitted_prompts) == 2
        finally:
            await client.aclose()
            await server.stop(grace=1.0)

    asyncio.run(_run())
