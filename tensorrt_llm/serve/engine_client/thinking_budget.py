# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Client-side common helper for ``SamplingParams.thinking_token_budget`` (Scheme A).

Per the 2026-11-30 Protocol-1 architecture update, ``thinking_budget`` is NOT part of the
wire protocol (``trtllm.serve_engine.v1``); instead, both ``trtllm-serve`` (via
``engine_client``) and offline ``LLM`` share this client-side monitor + cancel-and-continue
helper:

  1. Normal requests stay on the fast path with zero engine-side logits processor (preserving
     in-graph sampling, one-model speculative decoding, and zero custom-engine burden).
  2. As tokens stream in, :class:`ThinkingBudgetMonitor` tracks the active reasoning block
     using the exact same boundary rules as ``ThinkingBudgetLogitsProcessor`` (starting from
     ``prompt_token_ids + generated_token_ids``).
  3. Only when an open reasoning block reaches ``budget`` tokens without emitting its closing
     tag (``end_tokens``), the caller cancels the in-flight engine request, trims any
     overshoot tokens beyond the budget point, appends the missing suffix of ``end_tokens``,
     and continues generation with a follow-up request whose prompt is
     ``original_prompt + kept_generated_tokens + appended_end_tokens`` and whose remaining
     ``max_tokens`` budget is decremented accordingly.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any


def _find_last_sequence_index(token_ids: Sequence[int], sequence: Sequence[int]) -> int:
    n = len(token_ids)
    m = len(sequence)
    if m == 0 or m > n:
        return -1
    seq_list = list(sequence)
    for idx in range(n - m, -1, -1):
        if list(token_ids[idx : idx + m]) == seq_list:
            return idx
    return -1


def _longest_suffix_prefix_len(token_ids: Sequence[int], sequence: Sequence[int]) -> int:
    max_len = min(len(token_ids), len(sequence) - 1)
    seq_list = list(sequence)
    for length in range(max_len, 0, -1):
        if list(token_ids[-length:]) == seq_list[:length]:
            return length
    return 0


@dataclasses.dataclass(frozen=True)
class ThinkingBudgetSpec:
    """Validated client-side thinking budget parameters."""

    budget: int
    start_tokens: tuple[int, ...]
    end_tokens: tuple[int, ...]


def resolve_thinking_budget_spec(
    sampling_params: Any | None,
    tokenizer: Any | None,
    *,
    reasoning_parser: str | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> ThinkingBudgetSpec | None:
    """Resolve ``sampling_params.thinking_token_budget`` into a :class:`ThinkingBudgetSpec`.

    Returns ``None`` if ``thinking_token_budget`` is unset or ``-1`` (unlimited).
    Raises ``ValueError`` for invalid values or missing ``reasoning_parser`` / ``tokenizer``.
    """
    if sampling_params is None:
        return None
    budget = getattr(sampling_params, "thinking_token_budget", None)
    if budget is None or budget == -1:
        return None
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError(f"thinking_token_budget must be a non-negative int, got {budget!r}")

    start_ids = getattr(sampling_params, "_thinking_start_token_ids", None)
    end_ids = getattr(sampling_params, "_thinking_end_token_ids", None)
    if start_ids is None or end_ids is None:
        if not reasoning_parser:
            raise ValueError("thinking_token_budget requires a configured reasoning_parser")
        if tokenizer is None:
            raise ValueError("thinking_token_budget requires a tokenizer")
        from tensorrt_llm.llmapi.reasoning_parser import ReasoningParserFactory
        from tensorrt_llm.llmapi.thinking_budget import _encode_token_ids, _get_reasoning_boundary

        parser = ReasoningParserFactory.create_reasoning_parser(
            reasoning_parser, chat_template_kwargs
        )
        start_ids = list(_encode_token_ids(tokenizer, _get_reasoning_boundary(parser, "start")))
        end_ids = list(_encode_token_ids(tokenizer, _get_reasoning_boundary(parser, "end")))

    start_t = tuple(int(t) for t in start_ids)
    end_t = tuple(int(t) for t in end_ids)
    if not start_t or not end_t:
        raise ValueError("thinking_budget start_tokens and end_tokens must be non-empty")
    return ThinkingBudgetSpec(budget=int(budget), start_tokens=start_t, end_tokens=end_t)


@dataclasses.dataclass(frozen=True)
class BudgetTrigger:
    """Exact cutoff decision when the active thinking block hits ``budget``."""

    # Number of generated tokens (from the beginning of the current leg) to keep before
    # appending ``append_end_tokens``. Overshoot tokens after ``keep_generated_len`` are dropped.
    keep_generated_len: int
    # Remaining suffix of ``end_tokens`` to inject (handles partial end-tag already emitted).
    append_end_tokens: tuple[int, ...]
    # Number of generated tokens discarded as overshoot in the current step/frame.
    overshoot_tokens: int


class ThinkingBudgetMonitor:
    """Incremental token-level detector for client-side thinking budget enforcement."""

    def __init__(self, spec: ThinkingBudgetSpec, prompt_token_ids: Sequence[int]) -> None:
        self.spec = spec
        self._prompt_len = len(prompt_token_ids)
        self._all_tokens: list[int] = [int(t) for t in prompt_token_ids]

    def check_step(self, new_tokens: Sequence[int]) -> BudgetTrigger | None:
        """Feed newly generated tokens from one step/frame and check if the budget was reached.

        Inspects token-by-token so that if multiple tokens arrive in one frame (speculative
        decoding, stream_interval > 1, or coalesced frames), the cutoff happens at the exact
        first token reaching ``budget`` and the remaining tokens in the batch are counted as
        ``overshoot_tokens``.
        """
        start_seq = self.spec.start_tokens
        end_seq = self.spec.end_tokens
        budget = self.spec.budget
        gen_before = len(self._all_tokens) - self._prompt_len

        # Check budget == 0 before even consuming new tokens if prompt already ends with start tag
        # and the very first generated token does not start closing it.
        for idx, tok in enumerate(new_tokens):
            self._all_tokens.append(int(tok))
            trigger = self._inspect_prefix(self._all_tokens, start_seq, end_seq, budget)
            if trigger is not None:
                keep_all_len, append_end = trigger
                keep_gen_len = max(0, keep_all_len - self._prompt_len)
                total_gen_after = gen_before + len(new_tokens)
                overshoot = max(0, total_gen_after - keep_gen_len)
                return BudgetTrigger(
                    keep_generated_len=keep_gen_len,
                    append_end_tokens=append_end,
                    overshoot_tokens=overshoot,
                )
        return None

    def reset_for_continuation(self, full_prompt_token_ids: Sequence[int]) -> None:
        """Reset monitor state for a continuation leg starting from the new extended prompt."""
        self._prompt_len = len(full_prompt_token_ids)
        self._all_tokens = [int(t) for t in full_prompt_token_ids]

    @staticmethod
    def _inspect_prefix(
        tokens: Sequence[int],
        start_seq: tuple[int, ...],
        end_seq: tuple[int, ...],
        budget: int,
    ) -> tuple[int, tuple[int, ...]] | None:
        start_idx = _find_last_sequence_index(tokens, start_seq)
        if start_idx == -1:
            return None
        end_idx = _find_last_sequence_index(tokens, end_seq)
        if end_idx > start_idx:
            return None

        reasoning_start = start_idx + len(start_seq)
        reasoning_len = len(tokens) - reasoning_start
        partial_end = _longest_suffix_prefix_len(tokens, end_seq)

        # If the model is currently mid-way through naturally emitting end_seq:
        #   - If reasoning tokens BEFORE the partial end-tag haven't reached budget yet,
        #     do NOT interrupt — let the next token finish closing naturally!
        #   - If reasoning tokens BEFORE the partial end-tag already reached budget,
        #     complete the remaining suffix of end_seq.
        if partial_end > 0:
            if (reasoning_len - partial_end) >= budget:
                return len(tokens), end_seq[partial_end:]
            return None

        # Not mid-way through end_seq: trigger once reasoning_len reaches budget.
        if reasoning_len >= budget:
            if budget == 0 and reasoning_len > 0:
                if tokens[reasoning_start] == end_seq[0]:
                    if len(end_seq) == 1:
                        return None
                    return reasoning_start + 1, end_seq[1:]
                return reasoning_start, end_seq
            cut_len = reasoning_start + budget
            return cut_len, end_seq
        return None


__all__ = [
    "BudgetTrigger",
    "ThinkingBudgetMonitor",
    "ThinkingBudgetSpec",
    "resolve_thinking_budget_spec",
]
