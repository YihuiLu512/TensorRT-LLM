# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ServeEngineLLM facade implementing the OpenAIServer AsyncLLM interface over serve_engine.v1."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import dataclasses
import datetime
import json
import math
import os
import re
import signal
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from http import HTTPStatus
from pathlib import Path
from typing import Any

import grpc

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec
from tensorrt_llm.logger import logger

from .blobs import BlobClient
from .capabilities import CapabilityCache
from .control import (
    ControlClient,
    iteration_stats_proto_to_native,
    kv_event_batch_proto_to_native,
    load_info_proto_to_iteration_stat,
)
from .errors import (
    EngineClientError,
    EngineRequestError,
    EngineStartupError,
    EngineUnsupportedError,
    is_client_fault_error_code,
    make_completion_output,
    make_logprob,
)
from .frame_decoder import DecodedPromptLogprobs, DecodedRow, finish_reason_to_str
from .handoff import signed_handoff_to_disaggregated_params
from .request_mapper import MappedRequest, RequestMapper
from .session import RequestStream, SessionClient
from .thinking_budget import BudgetTrigger, ThinkingBudgetMonitor, ThinkingBudgetSpec

__all__ = [
    "DEFAULT_CONTROL_TIMEOUT_S",
    "DEFAULT_ENGINE_LOST_TIMEOUT_S",
    "DEFAULT_READY_TIMEOUT_S",
    "HEALTH_POLL_SECONDS",
    "ServeEngineLLM",
    "ServeEngineRequestOutput",
    "adapt_server",
]

DEFAULT_READY_TIMEOUT_S = 1800.0
DEFAULT_CONTROL_TIMEOUT_S = 5.0
DEFAULT_ENGINE_LOST_TIMEOUT_S = 30.0
HEALTH_POLL_SECONDS = 5.0

_GENERATION_PATHS = frozenset(
    {"/v1/completions", "/v1/chat/completions", "/v1/responses", "/v1/messages"}
)


@dataclasses.dataclass
class _HttpRequest:
    """One generation HTTP request being served; ``sent`` once a request was sent to the engine."""

    sent: bool = False


_HTTP_REQUEST: contextvars.ContextVar[_HttpRequest | None] = contextvars.ContextVar(
    "serve_engine_http_request", default=None
)


def _http_bucket(body: bytes, msgpack: bool) -> str:
    """Extract disaggregated request bucket from generation HTTP request body."""
    from tensorrt_llm.grpc.openengine_conventions import (
        BUCKET_AGGREGATED,
        REQUEST_TYPE_CONTEXT_ONLY,
        REQUEST_TYPE_GENERATION_ONLY,
    )

    try:
        if msgpack:
            import msgspec

            payload = msgspec.msgpack.decode(body)
        else:
            payload = json.loads(body)
    except Exception:
        return BUCKET_AGGREGATED
    if not isinstance(payload, dict):
        return BUCKET_AGGREGATED
    dp = payload.get("disaggregated_params")
    req_type = dp.get("request_type") if isinstance(dp, dict) else None
    if isinstance(req_type, str):
        req_type = req_type.lower()
    if req_type in (REQUEST_TYPE_CONTEXT_ONLY, REQUEST_TYPE_GENERATION_ONLY):
        return req_type
    return BUCKET_AGGREGATED


class _CountGenerationRequests:
    """ASGI middleware counting generation requests received by a worker frontend (CH-5)."""

    def __init__(self, app: Any, facade: ServeEngineLLM) -> None:
        self.app = app
        self._facade = facade

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") not in _GENERATION_PATHS
            or not self._facade._counts_disaggregated()
        ):
            await self.app(scope, receive, send)
            return

        from tensorrt_llm.grpc.openengine_conventions import (
            SERVE_COUNTER_HTTP_RECEIVED_BUCKETS,
            SERVE_COUNTER_HTTP_REJECTED,
        )

        msgpack = dict(scope.get("headers") or ()).get(b"x-trtllm-msgpack") == b"1"
        chunks: list[bytes] = []
        request = _HttpRequest()
        received = False
        ended = False

        def count_received() -> None:
            nonlocal received
            if not received:
                received = True
                bucket = _http_bucket(b"".join(chunks), msgpack)
                chunks.clear()
                self._facade._count(SERVE_COUNTER_HTTP_RECEIVED_BUCKETS[bucket])

        def count_end() -> None:
            nonlocal ended
            if not ended:
                ended = True
                count_received()
                if not request.sent:
                    self._facade._count(SERVE_COUNTER_HTTP_REJECTED)

        async def receive_counting() -> Any:
            message = await receive()
            if message.get("type") == "http.request" and not received:
                chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    count_received()
            return message

        async def send_counting(message: Any) -> None:
            if message.get("type") == "http.response.body" and not message.get("more_body", False):
                count_end()
            await send(message)

        token = _HTTP_REQUEST.set(request)
        try:
            await self.app(scope, receive_counting, send_counting)
        finally:
            _HTTP_REQUEST.reset(token)
            count_end()


_ERROR_TYPES: dict[HTTPStatus, str] = {
    HTTPStatus.BAD_REQUEST: "BadRequestError",
    HTTPStatus.CONFLICT: "ConflictError",
    HTTPStatus.SERVICE_UNAVAILABLE: "ServiceUnavailableError",
    HTTPStatus.GATEWAY_TIMEOUT: "GatewayTimeoutError",
    HTTPStatus.INTERNAL_SERVER_ERROR: "InternalServerError",
}


class _FacadeExecutor:
    """Minimal subset of LLM._executor inspected by OpenAIServer (/health, shutdown)."""

    resource_governor_queue = None

    def __init__(self) -> None:
        self._fatal_error: BaseException | None = None
        self.doing_shutdown = False

    def _set_fatal_error(self, error: BaseException) -> None:
        if self._fatal_error is None:
            self._fatal_error = error


def _default_stop_frontend(facade: ServeEngineLLM) -> None:
    if not facade._executor.doing_shutdown:
        facade._executor.doing_shutdown = True
        signal.raise_signal(signal.SIGINT)


@dataclasses.dataclass
class _PerfTimingMetrics:
    arrival_time: datetime.timedelta | None = None
    first_scheduled_time: datetime.timedelta | None = None
    first_token_time: datetime.timedelta | None = None
    last_token_time: datetime.timedelta | None = None
    kv_cache_transfer_start: datetime.timedelta | None = None
    kv_cache_transfer_end: datetime.timedelta | None = None
    kv_cache_size: int | None = None


@dataclasses.dataclass
class _PerfKvCacheMetrics:
    num_total_allocated_blocks: int = 0
    num_new_allocated_blocks: int = 0
    num_reused_blocks: int = 0
    num_missed_blocks: int = 0
    kv_cache_hit_rate: float = 0.0


@dataclasses.dataclass
class _PerfSpecDecMetrics:
    acceptance_rate: float | None = None
    total_accepted_draft_tokens: int = 0
    total_draft_tokens: int = 0


@dataclasses.dataclass
class _PerfMetrics:
    timing_metrics: _PerfTimingMetrics
    first_iter: int | None = None
    last_iter: int | None = None
    kv_cache_metrics: _PerfKvCacheMetrics = dataclasses.field(default_factory=_PerfKvCacheMetrics)
    speculative_decoding: _PerfSpecDecMetrics = dataclasses.field(
        default_factory=_PerfSpecDecMetrics
    )


def _decode_tokens_fallback(
    tokenizer: Any,
    token_ids: Sequence[int],
    *,
    skip_special_tokens: bool = True,
    spaces_between_special_tokens: bool = True,
) -> str:
    """Fallback detokenizer when IncrementalDetokenizer cannot be used (e.g. simple mock tokenizer)."""
    if tokenizer is None or not token_ids:
        return ""
    hf_tok = getattr(tokenizer, "tokenizer", None) or tokenizer
    if hasattr(hf_tok, "decode"):
        try:
            return str(
                hf_tok.decode(
                    list(token_ids),
                    skip_special_tokens=skip_special_tokens,
                    spaces_between_special_tokens=spaces_between_special_tokens,
                )
            )
        except TypeError:
            return str(hf_tok.decode(list(token_ids)))
    return ""


class _SeqDetokenizer:
    """Per-sequence incremental detokenizer using tensorrt_llm.serve.detokenize when available."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        detokenize: bool,
        skip_special_tokens: bool,
        spaces_between_special_tokens: bool,
        stop_strings: Sequence[str],
        include_stop_str_in_output: bool,
    ) -> None:
        self._tokenizer = tokenizer
        self._detokenize = bool(detokenize)
        self._skip_special = bool(skip_special_tokens)
        self._spaces_between = bool(spaces_between_special_tokens)
        self._stop_strings = list(stop_strings)
        self._include_stop = bool(include_stop_str_in_output)
        self._inc_detok: Any = None
        self._all_tokens: list[int] = []
        self._text: str = ""
        self._init_inc_detok()

    def _init_inc_detok(self) -> None:
        if not self._detokenize or self._tokenizer is None:
            return
        try:
            from tensorrt_llm.serve.detokenize import IncrementalDetokenizer
            from tensorrt_llm.tokenizer import TransformersTokenizer

            if isinstance(self._tokenizer, TransformersTokenizer):
                self._inc_detok = IncrementalDetokenizer(
                    self._tokenizer,
                    stop=self._stop_strings,
                    include_stop_str_in_output=self._include_stop,
                    skip_special_tokens=self._skip_special,
                    spaces_between_special_tokens=self._spaces_between,
                    engine_stop=True,
                    detokenize=True,
                )
        except Exception:
            self._inc_detok = None

    def step(
        self, new_tokens: Sequence[int], *, replaced_all_tokens: Sequence[int] | None = None
    ) -> str:
        """Advance detokenization; if `replaced_all_tokens` is set (beam overwrite), rebuild text."""
        if not self._detokenize:
            return ""
        if replaced_all_tokens is not None:
            self._all_tokens = list(replaced_all_tokens)
            self._text = _decode_tokens_fallback(
                self._tokenizer,
                self._all_tokens,
                skip_special_tokens=self._skip_special,
                spaces_between_special_tokens=self._spaces_between,
            )
            # Re-init incremental decoder on beam rewrite
            self._inc_detok = None
            return self._text

        if not new_tokens:
            return self._text

        self._all_tokens.extend(new_tokens)
        if self._inc_detok is not None:
            delta = self._inc_detok.step(list(new_tokens))
            self._text += delta.text
            return self._text

        self._text = _decode_tokens_fallback(
            self._tokenizer,
            self._all_tokens,
            skip_special_tokens=self._skip_special,
            spaces_between_special_tokens=self._spaces_between,
        )
        return self._text

    def finish(self) -> str:
        if not self._detokenize:
            return ""
        if self._inc_detok is not None:
            delta = self._inc_detok.finish()
            self._text += delta.text
            return self._text
        return self._text

    def decode_full(self, tokens: Sequence[int]) -> str:
        if not self._detokenize:
            return ""
        return _decode_tokens_fallback(
            self._tokenizer,
            tokens,
            skip_special_tokens=self._skip_special,
            spaces_between_special_tokens=self._spaces_between,
        )


def _concat_streaming_tensors(prev: Any, new_tensor: Any) -> Any:
    """K14: Concatenate streaming tensor slices along dim=0 into a single tensor."""
    if prev is None:
        return new_tensor
    try:
        import torch

        if isinstance(prev, torch.Tensor) and isinstance(new_tensor, torch.Tensor):
            return torch.cat([prev, new_tensor], dim=0)
    except ImportError:
        pass
    try:
        import numpy as np

        if isinstance(prev, np.ndarray) and isinstance(new_tensor, np.ndarray):
            return np.concatenate([prev, new_tensor], axis=0)
    except ImportError:
        pass
    from .blobs import TensorData

    if isinstance(prev, TensorData) and isinstance(new_tensor, TensorData):
        if prev.dtype == new_tensor.dtype and prev.shape[1:] == new_tensor.shape[1:]:
            new_shape = (prev.shape[0] + new_tensor.shape[0], *prev.shape[1:])
            return TensorData(prev.dtype, new_shape, prev.raw + new_tensor.raw)
    if isinstance(prev, list):
        prev.append(new_tensor)
        return prev
    return [prev, new_tensor]


def _trim_tensor_tail(tensor: Any, trim_len: int) -> Any:
    """K14: Drop *trim_len* trailing tokens along dim=0 from a tensor-like object."""
    if tensor is None or trim_len <= 0:
        return tensor
    try:
        import torch

        if isinstance(tensor, torch.Tensor):
            if tensor.ndim >= 1 and tensor.shape[0] >= trim_len:
                return tensor[:-trim_len]
            return tensor
    except ImportError:
        pass
    try:
        import numpy as np

        if isinstance(tensor, np.ndarray):
            if tensor.ndim >= 1 and tensor.shape[0] >= trim_len:
                return tensor[:-trim_len]
            return tensor
    except ImportError:
        pass
    from .blobs import TensorData

    if isinstance(tensor, TensorData):
        if tensor.shape and tensor.shape[0] >= trim_len:
            info = wire_codec.DTYPE_INFO.get(int(tensor.dtype))
            if info is not None:
                row_elems = 1
                for d in tensor.shape[1:]:
                    row_elems *= int(d)
                keep_rows = tensor.shape[0] - trim_len
                keep_bytes = keep_rows * row_elems * info[2]
                return TensorData(
                    tensor.dtype,
                    (keep_rows, *tensor.shape[1:]),
                    tensor.raw[:keep_bytes],
                )
        return tensor
    if isinstance(tensor, list) and len(tensor) >= trim_len:
        return tensor[:-trim_len]
    return tensor


def _trim_stop_sequence(
    output: Any,
    detok: _SeqDetokenizer,
    *,
    stop_index: int,
    stop_entries: Sequence[tuple[int | str, tuple[int, ...]]],
    include_stop: bool,
) -> None:
    """Apply Q-13 frontend stop trimming based on Frame.stop_index and stop_sequence_entries.

    Per protocol Q-13: the engine never strips matched stop tokens; it sets finish=STOP_SEQUENCE
    and stop_index into Request.stop.sequences[]. The frontend sets output.stop_reason and trims
    tokens/logprobs/text/generation_logits when include_stop_str_in_output is False.
    """
    if 0 <= stop_index < len(stop_entries):
        label, seq_tokens = stop_entries[stop_index]
        output.stop_reason = label
        if not include_stop:
            seq_len = len(seq_tokens)
            # Trim matched suffix token ids, aligned logprobs, and aligned generation tensors
            if seq_len > 0 and len(output.token_ids) >= seq_len:
                if tuple(output.token_ids[-seq_len:]) == seq_tokens:
                    del output.token_ids[-seq_len:]
                    if output.logprobs and len(output.logprobs) >= seq_len:
                        del output.logprobs[-seq_len:]
                    if output.generation_logits is not None:
                        output.generation_logits = _trim_tensor_tail(
                            output.generation_logits, seq_len
                        )
                    if isinstance(output.additional_generation_outputs, dict):
                        for k, v in list(output.additional_generation_outputs.items()):
                            if k != "routed_experts":
                                output.additional_generation_outputs[k] = _trim_tensor_tail(
                                    v, seq_len
                                )
            if isinstance(label, str) and label:
                # Trim stop string from text (at exact tail or first occurrence)
                if output.text.endswith(label):
                    output.text = output.text[: -len(label)]
                elif label in output.text:
                    output.text = output.text.split(label, 1)[0]
                else:
                    output.text = detok.decode_full(output.token_ids)
            else:
                output.text = detok.decode_full(output.token_ids)
        return

    # Fallback: if stop_index out of range, match stop strings directly in text
    for label, _seq in stop_entries:
        if isinstance(label, str) and label in output.text:
            output.stop_reason = label
            if not include_stop:
                output.text = output.text.split(label, 1)[0]
            return


def _format_token_logprob(
    token_id: int,
    sampled_lp: float,
    rank: int | None,
    topk: Sequence[tuple[int, float]] | None,
    *,
    simple: bool,
) -> Any:
    if simple:
        return float(sampled_lp)
    eff_rank = int(rank) if (rank is not None and int(rank) > 0) else None
    entry: dict[int, Any] = {int(token_id): make_logprob(float(sampled_lp), rank=eff_rank)}
    for idx, (ctid, clp) in enumerate(topk or (), start=1):
        entry.setdefault(int(ctid), make_logprob(float(clp), rank=idx))
    return entry


def _format_prompt_logprobs(
    plp: DecodedPromptLogprobs,
    *,
    simple: bool,
) -> list[Any]:
    out: list[Any] = []
    for i, tid in enumerate(plp.ids):
        sampled_lp = float(plp.sampled[i])
        if simple:
            out.append(sampled_lp)
            continue
        rank_i = int(plp.ranks[i]) if i < len(plp.ranks) and plp.ranks[i] > 0 else None
        entry: dict[int, Any] = {}
        cands = plp.topk[i] if i < len(plp.topk) else ()
        for r_idx, (ctid, clp) in enumerate(cands, start=1):
            entry[int(ctid)] = make_logprob(float(clp), rank=r_idx)
        if int(tid) not in entry:
            entry[int(tid)] = make_logprob(sampled_lp, rank=rank_i)
        out.append(entry)
    return out


class ServeEngineRequestOutput:
    """Async iterable & awaitable RequestOutput returned by ServeEngineLLM.generate_async.

    Matches OpenAIServer's expected interface:
    - `async for step in promise` (streaming) and `await promise.aresult()` / `await promise`
    - `outputs` (list[CompletionOutput] with `text_diff`, `token_ids_diff`, `logprobs_diff`,
      `cumulative_logprob`, `finish_reason`, `stop_reason`, `disaggregated_params`,
      `generation_logits`, `additional_context_outputs`, `additional_generation_outputs`,
      `request_perf_metrics`)
    - `prompt_token_ids`, `cached_tokens`, `finished`, `error`, `context_logits`,
      `disaggregated_params`, `metrics_dict`, `candidate_metrics`, `time_breakdown_metrics`,
      `decoding_iter`, `avg_decoded_tokens_per_iter`, `abort()`
    - Handles `n` / `best_of` ranking (selecting top `n` by `cum_logprob`), beam `replace_from`
      overwrites, Q-13 `stop_index` trimming, and disconnect cancellation via `CancelBatch`.
    """

    def __init__(
        self,
        *,
        facade: ServeEngineLLM,
        request_id: str,
        prompt_token_ids: list[int],
        sampling_params: Any,
        mapped: MappedRequest | None,
        stream: RequestStream | None,
        disaggregated_params: Any = None,
        _postproc_params: Any = None,
        streaming: bool | None = None,
        deferred_submit_coro: Any = None,
    ) -> None:
        self._facade = facade
        self.request_id = request_id
        self.id = request_id
        self.prompt_token_ids = list(prompt_token_ids)
        self._sampling_params = sampling_params
        self._mapped = mapped
        self._stream = stream
        self._deferred_submit_coro = deferred_submit_coro
        self._deferred_submit_task: asyncio.Task[tuple[MappedRequest, RequestStream]] | None = None
        self._disaggregated_params = disaggregated_params
        self.disaggregated_params = disaggregated_params

        self.finished = False
        self.error: str | None = None
        self.cached_tokens: int = 0
        self.context_logits: Any = None
        self.encoder_output: Any = None
        self.decoding_iter: int = 0
        self.avg_decoded_tokens_per_iter: float | None = None
        self.time_breakdown_metrics: dict[str, Any] | None = None
        self.metrics_dict: dict[str, Any] = {}
        self.candidate_metrics: list[dict[str, Any]] = []
        self._arrival_time = time.time()
        self._first_token_wall_time: float | None = None

        self._use_beam = bool(getattr(sampling_params, "use_beam_search", False))
        self._n = int(getattr(sampling_params, "n", 1) or 1)
        best_of_raw = getattr(sampling_params, "best_of", None)
        self._best_of = int(best_of_raw) if best_of_raw is not None else self._n
        self._expected_seqs = self._best_of
        if streaming is not None:
            self._streaming = bool(streaming)
        elif mapped is not None:
            self._streaming = bool(mapped.request.streaming)
        else:
            self._streaming = False
        self._include_stop = bool(getattr(sampling_params, "include_stop_str_in_output", False))
        self._detokenize = bool(getattr(sampling_params, "detokenize", True))
        self._logprobs_simple = bool(getattr(sampling_params, "logprobs_simple_format", False))
        self._prompt_logprobs_simple = bool(
            getattr(sampling_params, "prompt_logprobs_simple_format", False)
        )
        self._stop_entries = mapped.stop_sequence_entries if mapped is not None else []
        stop_strs = [lbl for lbl, _ in self._stop_entries if isinstance(lbl, str)]

        # Track all engine-side sequences [0 .. best_of-1]; select top n upon completion if best_of > n
        self._all_outputs: dict[int, Any] = {}
        self._detoks: dict[int, _SeqDetokenizer] = {}
        self._stop_strs = stop_strs
        for seq_idx in range(self._expected_seqs):
            self._ensure_seq(seq_idx)

        self._selected_outputs: list[Any] | None = None
        self._aborted = False
        self._stream_finished = False

        # Client-side thinking_token_budget monitor (Scheme A: CancelBatch + append end_tokens + continue).
        # Active for AGGREGATED and GENERATION_ONLY (disagg gen leg); CONTEXT_ONLY produces no decoded text stream.
        self._thinking_spec: ThinkingBudgetSpec | None = (
            mapped.thinking_budget_spec if mapped is not None else None
        )
        self._thinking_monitor: ThinkingBudgetMonitor | None = (
            ThinkingBudgetMonitor(self._thinking_spec, self.prompt_token_ids)
            if (
                self._thinking_spec is not None
                and mapped is not None
                and int(mapped.request.phase)
                in (pb.common_pb2.PHASE_AGGREGATED, pb.common_pb2.PHASE_GENERATION_ONLY)
            )
            else None
        )
        self._thinking_continuations: int = 0
        self._thinking_overshoot_tokens: int = 0
        self._thinking_leg_base_gen_len: int = 0
        self._thinking_leg_max_tokens: int | None = (
            int(mapped.request.stop.max_tokens)
            if (mapped is not None and mapped.request.stop.HasField("max_tokens"))
            else None
        )

        self._pp_session: Any = None
        self._pp_results: asyncio.Queue[Any] | None = None
        self._pp_tasks: list[asyncio.Task[Any]] = []
        self._pp_closed = False
        self._postproc_params = _postproc_params
        if self._deferred_submit_coro is not None:
            try:
                loop = asyncio.get_running_loop()
                self._deferred_submit_task = loop.create_task(
                    self._deferred_submit_coro, name=f"se-deferred-submit-{self.id}"
                )
                self._deferred_submit_coro = None
            except RuntimeError:
                pass
        if (
            self._stream is not None
            and _postproc_params is not None
            and getattr(facade, "postproc_pool", None) is not None
        ):
            self._init_postproc_pool(_postproc_params)

    async def _ensure_submitted(self) -> None:
        """K3: Complete any deferred async blob-upload + SessionClient.submit() before reading."""
        if self._stream is not None:
            return
        if self._deferred_submit_task is None and self._deferred_submit_coro is not None:
            self._deferred_submit_task = asyncio.create_task(
                self._deferred_submit_coro, name=f"se-deferred-submit-{self.id}"
            )
            self._deferred_submit_coro = None
        if self._deferred_submit_task is None:
            raise EngineClientError(f"Request {self.id} has neither a stream nor deferred submit")
        mapped, stream = await self._deferred_submit_task
        self._mapped = mapped
        self._stream = stream
        self.prompt_token_ids = list(mapped.request.prompt_tokens)
        self._thinking_spec = mapped.thinking_budget_spec
        if self._thinking_spec is not None and int(mapped.request.phase) in (
            pb.common_pb2.PHASE_AGGREGATED,
            pb.common_pb2.PHASE_GENERATION_ONLY,
        ):
            self._thinking_monitor = ThinkingBudgetMonitor(
                self._thinking_spec, self.prompt_token_ids
            )
            self._thinking_leg_max_tokens = (
                int(mapped.request.stop.max_tokens)
                if mapped.request.stop.HasField("max_tokens")
                else None
            )
        self._stop_entries = mapped.stop_sequence_entries
        self._stop_strs = [lbl for lbl, _ in self._stop_entries if isinstance(lbl, str)]
        if self._stop_strs:
            # Refresh detokenizers with finalized stop strings if needed
            for seq_idx in list(self._detoks):
                self._detoks[seq_idx] = _SeqDetokenizer(
                    self._facade.tokenizer,
                    detokenize=self._detokenize,
                    skip_special_tokens=bool(
                        getattr(self._sampling_params, "skip_special_tokens", True)
                    ),
                    spaces_between_special_tokens=bool(
                        getattr(self._sampling_params, "spaces_between_special_tokens", True)
                    ),
                    stop_strings=self._stop_strs,
                    include_stop_str_in_output=self._include_stop,
                )
        if self._aborted:
            stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
        if (
            self._postproc_params is not None
            and self._pp_session is None
            and getattr(self._facade, "postproc_pool", None) is not None
        ):
            self._init_postproc_pool(self._postproc_params)

    def _init_postproc_pool(self, postproc_params: Any) -> None:
        pool = self._facade.postproc_pool
        if pool is None or not hasattr(pool, "open"):
            return
        max_tok = (
            int(self._mapped.request.stop.max_tokens)
            if self._mapped.request.stop.HasField("max_tokens")
            else None
        )
        self._pp_session = pool.open(
            self.id,
            postproc_params,
            self._sampling_params,
            streaming=self._streaming,
            num_outputs=self._n,
            num_prompt_tokens=len(self.prompt_token_ids),
            engine_stop_texts=bool(self._stop_strs),
            max_tokens=[max_tok] * self._n,
        )
        self._pp_results = asyncio.Queue()
        self._pp_tasks = [
            asyncio.create_task(self._pp_feed(), name=f"se-pp-feed-{self.id}"),
            asyncio.create_task(self._pp_drain(), name=f"se-pp-drain-{self.id}"),
        ]

    async def _pp_feed(self) -> None:
        from tensorrt_llm.serve.openengine_poc.engine_client import (
            KvSessionSpec,
            OutputFinished,
            PrefillReady,
            PromptInfo,
            TokenDelta,
            TokenLogprob,
            Usage,
        )

        assert self._pp_session is not None
        assert self._pp_results is not None
        try:
            while True:
                try:
                    row = await self._stream.__anext__()
                except StopAsyncIteration:
                    break
                if (
                    self._thinking_monitor is not None
                    and row.seq == 0
                    and row.tokens
                    and row.replace_from == wire_codec.NO_REPLACE_FROM
                ):
                    trigger = self._thinking_monitor.check_step(row.tokens)
                    if trigger is not None:
                        self._snapshot_diffs()
                        emitted, continued = self._apply_thinking_budget_continuation(row, trigger)
                        if emitted:
                            self._pp_session.send(
                                TokenDelta(
                                    output_index=row.seq,
                                    token_ids=tuple(int(t) for t in emitted),
                                    logprobs=None,
                                )
                            )
                        if not continued:
                            out = self._all_outputs.get(row.seq)
                            self._pp_session.send(
                                OutputFinished(
                                    output_index=row.seq,
                                    reason="length",
                                    usage=Usage(
                                        prompt_tokens=len(self.prompt_token_ids),
                                        completion_tokens=len(out.token_ids)
                                        if out is not None
                                        else 0,
                                        cached_prompt_tokens=self.cached_tokens,
                                    ),
                                )
                            )
                            break
                        continue
                # Mirror lightweight request-level state on self for metrics & disagg inspection,
                # without setting self.finished early (drained by __anext__ from _pp_results).
                self._apply_decoded_row(row, mark_finished=False)
                if row.prompt_logprobs is not None:
                    plp_objs = []
                    plp_ranks = row.prompt_logprobs.ranks
                    plp_topk = row.prompt_logprobs.topk
                    for pos_idx, tid in enumerate(row.prompt_logprobs.ids):
                        lp_val = row.prompt_logprobs.sampled[pos_idx]
                        rk_raw = plp_ranks[pos_idx] if pos_idx < len(plp_ranks) else 0
                        rk = int(rk_raw) if rk_raw and int(rk_raw) > 0 else None
                        topk = tuple(plp_topk[pos_idx]) if pos_idx < len(plp_topk) else ()
                        plp_objs.append(TokenLogprob(int(tid), float(lp_val), rk, topk))
                    self._pp_session.send(PromptInfo(token_logprobs=tuple(plp_objs)))
                if row.tokens:
                    lps = None
                    if row.lp_sampled is not None:
                        lps = tuple(
                            TokenLogprob(
                                int(tok),
                                float(row.lp_sampled[i]),
                                row.lp_rank[i] if row.lp_rank is not None else None,
                                tuple(row.lp_topk[i]) if row.lp_topk is not None else (),
                            )
                            for i, tok in enumerate(row.tokens)
                        )
                    self._pp_session.send(
                        TokenDelta(
                            output_index=row.seq,
                            token_ids=tuple(int(t) for t in row.tokens),
                            logprobs=lps,
                        )
                    )
                if (
                    row.finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE
                    and row.handoff is not None
                ):
                    dp = self.disaggregated_params
                    ctx_rid = getattr(dp, "ctx_request_id", None)
                    usage = Usage(
                        prompt_tokens=len(self.prompt_token_ids),
                        completion_tokens=0,
                        cached_prompt_tokens=self.cached_tokens,
                    )
                    self._pp_session.send(
                        PrefillReady(
                            output_index=row.seq,
                            kv_session=KvSessionSpec(
                                session_id="" if ctx_rid is None else str(int(ctx_rid)),
                                transfer_backend="",
                            ),
                            usage=usage,
                        )
                    )
                elif row.is_seq_final or row.finish != pb.common_pb2.FINISH_REASON_NOT_FINISHED:
                    out = self._all_outputs.get(row.seq)
                    reason = finish_reason_to_str(row.finish) or "length"
                    if reason not in ("stop", "length", "cancelled", "timeout"):
                        reason = "stop"
                    stop_tok: int | None = None
                    stop_txt: str | None = None
                    eos_tok: int | None = None
                    if row.finish == pb.common_pb2.FINISH_REASON_END_ID:
                        eos_tok = (
                            int(self._mapped.request.stop.end_id)
                            if self._mapped.request.stop.HasField("end_id")
                            else None
                        )
                    elif row.finish == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE:
                        if 0 <= row.stop_index < len(self._stop_entries):
                            lbl, _seq_toks = self._stop_entries[row.stop_index]
                            if isinstance(lbl, int):
                                stop_tok = lbl
                            elif isinstance(lbl, str):
                                stop_txt = lbl
                    usage = Usage(
                        prompt_tokens=len(self.prompt_token_ids),
                        completion_tokens=len(out.token_ids) if out is not None else 0,
                        cached_prompt_tokens=self.cached_tokens,
                    )
                    self._pp_session.send(
                        OutputFinished(
                            output_index=row.seq,
                            reason=reason,
                            eos_token_id=eos_tok,
                            stop_token_id=stop_tok,
                            stop_text=stop_txt,
                            usage=usage,
                        )
                    )
            if not self._pp_closed:
                self._pp_closed = True
                self._pp_session.close("cancelled" if self._aborted else "done")
            self._stream_finished = True
        except Exception as exc:
            self._stream_finished = True
            if not self._pp_closed:
                self._pp_closed = True
                self._pp_session.close("cancelled")
            self._pp_results.put_nowait(exc)

    async def _pp_drain(self) -> None:
        assert self._pp_session is not None
        assert self._pp_results is not None
        try:
            async for item in self._pp_session:
                self._pp_results.put_nowait(item)
                if item.is_final:
                    if not self._stream_finished:
                        self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)
                    break
        except Exception as exc:
            self._pp_results.put_nowait(exc)
        finally:
            self._pp_results.put_nowait(None)

    def _ensure_seq(self, seq_idx: int) -> tuple[Any, _SeqDetokenizer]:
        out = self._all_outputs.get(seq_idx)
        if out is None:
            out = make_completion_output(seq_idx)
            if self._disaggregated_params is not None:
                out.disaggregated_params = self._disaggregated_params
            self._all_outputs[seq_idx] = out
            self._detoks[seq_idx] = _SeqDetokenizer(
                self._facade.tokenizer,
                detokenize=self._detokenize,
                skip_special_tokens=bool(
                    getattr(self._sampling_params, "skip_special_tokens", True)
                ),
                spaces_between_special_tokens=bool(
                    getattr(self._sampling_params, "spaces_between_special_tokens", True)
                ),
                stop_strings=self._stop_strs,
                include_stop_str_in_output=self._include_stop,
            )
        return out, self._detoks[seq_idx]

    @property
    def outputs(self) -> list[Any]:
        if self._selected_outputs is not None:
            return self._selected_outputs
        return [self._all_outputs[i] for i in sorted(self._all_outputs)[: self._n]]

    @property
    def _done(self) -> bool:
        return self.finished

    def abort(self) -> None:
        if self.finished:
            return
        self._aborted = True
        if self._deferred_submit_task is not None and not self._deferred_submit_task.done():
            self._deferred_submit_task.cancel()
        if self._deferred_submit_coro is not None:
            self._deferred_submit_coro.close()
            self._deferred_submit_coro = None
        if self._stream is not None:
            self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)

    def __aiter__(self) -> ServeEngineRequestOutput:
        return self

    async def aresult(self) -> ServeEngineRequestOutput:
        async for _ in self:
            pass
        return self

    def __await__(self):
        return self.aresult().__await__()

    def _snapshot_diffs(self) -> None:
        for out in self._all_outputs.values():
            out._last_text_len = len(out.text)
            out._last_token_ids_len = len(out.token_ids)
            out._last_logprobs_len = len(out.logprobs)

    def _apply_thinking_budget_continuation(
        self, row: DecodedRow, trigger: BudgetTrigger
    ) -> tuple[list[int], bool]:
        """Cancel the current leg, keep exact pre-budget tokens + closing tag, and submit continuation.

        Returns ``(emitted_tokens_for_caller, did_continue)``.
        """
        assert self._mapped is not None and self._stream is not None
        assert self._facade._session is not None and self._thinking_monitor is not None

        self._thinking_overshoot_tokens += trigger.overshoot_tokens
        out, detok = self._ensure_seq(row.seq)

        # Tokens emitted in this leg prior to the current row:
        prev_leg_gen = len(out.token_ids) - self._thinking_leg_base_gen_len
        keep_from_row = max(0, trigger.keep_generated_len - prev_leg_gen)
        kept_row_tokens = list(row.tokens[:keep_from_row])
        injected = list(trigger.append_end_tokens)
        emitted = kept_row_tokens + injected

        # Apply only kept_row_tokens + injected end tag onto caller-visible output & detokenizer.
        if emitted:
            out.token_ids.extend(emitted)
            if row.lp_sampled is not None:
                for i in range(min(len(kept_row_tokens), len(row.lp_sampled))):
                    out.logprobs.append(
                        _format_token_logprob(
                            kept_row_tokens[i],
                            row.lp_sampled[i],
                            row.lp_rank[i] if row.lp_rank is not None else None,
                            row.lp_topk[i] if row.lp_topk is not None else None,
                            simple=self._logprobs_simple,
                        )
                    )
                for tok in injected:
                    out.logprobs.append(
                        _format_token_logprob(tok, 0.0, None, None, simple=self._logprobs_simple)
                    )
            out.text = detok.step(emitted)

        # Cancel in-flight leg unless it already reached terminal state on this row.
        if not row.is_request_done:
            self._stream.cancel(reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED)

        # Compute remaining max_tokens budget after emitting the kept tokens + closing tag.
        total_generated = len(out.token_ids)
        remaining_max: int | None = None
        if self._thinking_leg_max_tokens is not None:
            remaining_max = self._thinking_leg_max_tokens - total_generated
            if remaining_max <= 0:
                out.finish_reason = "length"
                out.text = detok.finish()
                self._stream_finished = True
                self._finalize_request(mark_finished=True)
                return emitted, False

        # Submit continuation leg with extended prompt = original_prompt + out.token_ids.
        # For disagg GENERATION_ONLY leg 1, leg 2 runs as a fresh AGGREGATED request on this
        # gen/agg worker (or hits prefix cache on the same instance) since the original KV handoff
        # is one-shot; strip disagg handoff fields so the engine validates leg 2 cleanly.
        cont_prompt = list(self.prompt_token_ids) + list(out.token_ids)
        cont_req = pb.request_pb2.Request()
        cont_req.CopyFrom(self._mapped.request)
        if int(cont_req.phase) == pb.common_pb2.PHASE_GENERATION_ONLY:
            cont_req.phase = pb.common_pb2.PHASE_AGGREGATED
            cont_req.ClearField("disagg")
        cont_req.handle = self._facade._session.allocate_handle()
        del cont_req.prompt_tokens[:]
        cont_req.prompt_tokens.extend(cont_prompt)
        if remaining_max is not None:
            cont_req.stop.max_tokens = remaining_max
        if cont_req.stop.HasField("min_tokens"):
            rem_min = max(0, int(cont_req.stop.min_tokens) - total_generated)
            cont_req.stop.min_tokens = rem_min

        self._thinking_continuations += 1
        self._thinking_leg_base_gen_len = total_generated
        self._thinking_monitor.reset_for_continuation(cont_prompt)
        self._stream = self._facade._session.submit(cont_req, validate=False)
        self._facade._record_generate_sent(int(cont_req.phase))
        return emitted, True

    async def __anext__(self) -> ServeEngineRequestOutput:
        if self.finished:
            raise StopAsyncIteration
        if self._stream is None:
            try:
                await self._ensure_submitted()
            except EngineRequestError as exc:
                self.error = str(exc)
                self.finished = True
                if is_client_fault_error_code(exc.code):
                    raise ValueError(str(exc)) from exc
                raise
            except Exception as exc:
                self.error = str(exc)
                self.finished = True
                raise
        if self._pp_results is not None:
            item = await self._pp_results.get()
            if item is None:
                self.finished = True
                raise StopAsyncIteration
            if isinstance(item, BaseException):
                self.error = str(item)
                self.finished = True
                if isinstance(item, EngineRequestError) and is_client_fault_error_code(item.code):
                    raise ValueError(str(item)) from item
                raise item
            chunks = item.chunks
            if item.is_final and self._disaggregated_params is not None:
                from tensorrt_llm.serve.openai_protocol import to_disaggregated_params

                src_dp = self.disaggregated_params or self._disaggregated_params
                dp = to_disaggregated_params(src_dp)
                handoff_attrs = getattr(src_dp, "openengine_handoff_attributes", None)
                if dp is not None and handoff_attrs is not None:
                    dp.openengine_handoff_attributes = handoff_attrs
                # Context-only handoff: replace the minimal postproc-worker placeholder with
                # the full unpacked SignedHandoff (opaque_state, ctx_info_endpoint,
                # first_gen_tokens, ctx_usage, etc.) regardless of whether the worker populated
                # a sparse DisaggregatedParams object.
                is_ctx_handoff = (
                    self.disaggregated_params is not None
                    and getattr(self.disaggregated_params, "request_type", None) == "context_only"
                )
                for choice in getattr(chunks, "choices", None) or ():
                    existing_dp = getattr(choice, "disaggregated_params", False)
                    if is_ctx_handoff or existing_dp is None:
                        if (
                            dp is not None
                            and existing_dp is not None
                            and existing_dp is not False
                            and getattr(dp, "resolved_thinking", None) is None
                            and getattr(existing_dp, "resolved_thinking", None) is not None
                        ):
                            dp.resolved_thinking = existing_dp.resolved_thinking
                        choice.disaggregated_params = dp
                if (
                    is_ctx_handoff
                    and hasattr(chunks, "disaggregated_params")
                    and not getattr(chunks, "choices", None)
                ):
                    chunks.disaggregated_params = dp
                    if hasattr(chunks, "prompt_token_ids"):
                        chunks.prompt_token_ids = list(self.prompt_token_ids)
                if (
                    isinstance(chunks, tuple)
                    and chunks
                    and hasattr(chunks[0], "disaggregated_params")
                ):
                    if is_ctx_handoff:
                        chunks[0].disaggregated_params = dp
                        if hasattr(chunks[0], "prompt_token_ids"):
                            chunks[0].prompt_token_ids = list(self.prompt_token_ids)
            self.outputs[0]._postprocess_result = chunks
            if item.is_final:
                self.finished = True
            return self
        try:
            while True:
                row = await self._stream.__anext__()
                if (
                    self._thinking_monitor is not None
                    and row.seq == 0
                    and row.tokens
                    and row.replace_from == wire_codec.NO_REPLACE_FROM
                ):
                    trigger = self._thinking_monitor.check_step(row.tokens)
                    if trigger is not None:
                        self._snapshot_diffs()
                        emitted, continued = self._apply_thinking_budget_continuation(row, trigger)
                        if self.finished:
                            return self
                        if emitted and self._streaming:
                            return self
                        if continued:
                            continue
                changed = self._apply_decoded_row(row)
                if self.finished:
                    return self
                if changed and self._streaming:
                    return self
        except StopAsyncIteration:
            if not self.finished:
                self._finalize_request()
                return self
            raise
        except EngineRequestError as exc:
            self.error = str(exc)
            self.finished = True
            # Client-fault codes -> ValueError (HTTP 400 in OpenAIServer); others -> EngineRequestError
            if is_client_fault_error_code(exc.code):
                raise ValueError(str(exc)) from exc
            raise

    def _apply_decoded_row(self, row: DecodedRow, *, mark_finished: bool = True) -> bool:
        self._snapshot_diffs()
        out, detok = self._ensure_seq(row.seq)

        if self._thinking_continuations == 0:
            if row.cached_tokens:
                self.cached_tokens = max(self.cached_tokens, row.cached_tokens)
        if row.decoding_iter:
            self.decoding_iter = max(self.decoding_iter, row.decoding_iter)
        if row.cum_logprob is not None and not math.isnan(row.cum_logprob):
            out.cumulative_logprob = float(row.cum_logprob)

        # PromptInfo (PI-01..PI-07)
        # During Scheme-A thinking_token_budget continuation (leg 2+), the engine echoes back
        # the extended prompt (original_prompt + leg-1 tokens); keep the original caller prompt
        # so reported usage.prompt_tokens remains accurate.
        if row.prompt_info is not None and self._thinking_continuations == 0:
            pi = row.prompt_info
            if pi.expanded_prompt_tokens:
                self.prompt_token_ids = [int(t) for t in pi.expanded_prompt_tokens]
        if row.prompt_logprobs is not None:
            formatted_plp = _format_prompt_logprobs(
                row.prompt_logprobs, simple=self._prompt_logprobs_simple
            )
            for seq_out in self._all_outputs.values():
                seq_out.prompt_logprobs = list(formatted_plp)

        # Tokens & logprobs (append vs beam replace_from)
        is_beam_replace = row.replace_from != wire_codec.NO_REPLACE_FROM
        if row.tokens and self._first_token_wall_time is None:
            self._first_token_wall_time = time.time()

        if is_beam_replace:
            out.token_ids = list(row.all_token_ids)
            if row.lp_sampled is not None:
                pos = int(row.replace_from)
                new_lps = [
                    _format_token_logprob(
                        tok,
                        row.lp_sampled[i],
                        row.lp_rank[i] if row.lp_rank is not None else None,
                        row.lp_topk[i] if row.lp_topk is not None else None,
                        simple=self._logprobs_simple,
                    )
                    for i, tok in enumerate(row.tokens)
                ]
                out.logprobs[pos:] = new_lps
            out.text = detok.step(row.tokens, replaced_all_tokens=out.token_ids)
        elif row.tokens:
            out.token_ids.extend(row.tokens)
            if row.lp_sampled is not None:
                for i, tok in enumerate(row.tokens):
                    out.logprobs.append(
                        _format_token_logprob(
                            tok,
                            row.lp_sampled[i],
                            row.lp_rank[i] if row.lp_rank is not None else None,
                            row.lp_topk[i] if row.lp_topk is not None else None,
                            simple=self._logprobs_simple,
                        )
                    )
            out.text = detok.step(row.tokens)

        # Attach resolved tensors (PromptInfo / RowExtra / FinalInfo)
        for kind, name, _begin, _end, tensor in row.tensors:
            if kind == pb.output_pb2.OUTPUT_TENSOR_KIND_CONTEXT_LOGITS:
                self.context_logits = tensor
            elif kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ENCODER_OUTPUT:
                self.encoder_output = tensor
            elif kind == pb.output_pb2.OUTPUT_TENSOR_KIND_GENERATION_LOGITS:
                out.generation_logits = _concat_streaming_tensors(out.generation_logits, tensor)
            elif kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ROUTED_EXPERTS:
                if out.additional_generation_outputs is None:
                    out.additional_generation_outputs = {}
                out.additional_generation_outputs["routed_experts"] = tensor
            elif kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_CONTEXT:
                if out.additional_context_outputs is None:
                    out.additional_context_outputs = {}
                out.additional_context_outputs[name] = tensor
            elif kind == pb.output_pb2.OUTPUT_TENSOR_KIND_ADDITIONAL_GENERATION:
                if out.additional_generation_outputs is None:
                    out.additional_generation_outputs = {}
                out.additional_generation_outputs[name] = _concat_streaming_tensors(
                    out.additional_generation_outputs.get(name), tensor
                )

        # Disagg CONTEXT_DONE handoff (DA-1 / DA-2)
        if row.finish == pb.common_pb2.FINISH_REASON_CONTEXT_DONE and row.handoff is not None:
            prefill_usage = (
                row.final_info.prefill_usage
                if (row.final_info is not None and row.final_info.HasField("prefill_usage"))
                else None
            )
            fallback_id = getattr(self._disaggregated_params, "disagg_request_id", None) or getattr(
                self._disaggregated_params, "ctx_request_id", None
            )
            unpacked = signed_handoff_to_disaggregated_params(
                row.handoff,
                fallback_request_id=fallback_id,
                prefill_usage=prefill_usage,
            )
            if getattr(unpacked, "expanded_prompt_tokens", None):
                self.prompt_token_ids = list(unpacked.expanded_prompt_tokens)
            self.disaggregated_params = unpacked
            out.disaggregated_params = unpacked
            self._facade._record_prefill_ready_received()

        # Sequence finalization (SEQ_FINAL)
        if row.is_seq_final or row.finish != pb.common_pb2.FINISH_REASON_NOT_FINISHED:
            out.text = detok.finish()
            finish_str = finish_reason_to_str(row.finish)
            if finish_str is not None:
                out.finish_reason = finish_str
            if row.finish == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE:
                _trim_stop_sequence(
                    out,
                    detok,
                    stop_index=row.stop_index,
                    stop_entries=self._stop_entries,
                    include_stop=self._include_stop,
                )
            elif row.finish == pb.common_pb2.FINISH_REASON_END_ID:
                if self._mapped.request.stop.HasField("end_id"):
                    out.stop_reason = int(self._mapped.request.stop.end_id)

            if row.final_info is not None:
                self._apply_final_info(out, row.final_info, row.time_breakdown)

        if row.is_request_done:
            self._stream_finished = True
            self._finalize_request(mark_finished=mark_finished)

        return True

    def _apply_final_info(self, out: Any, fi: Any, time_breakdown: Any) -> None:
        if fi.HasField("usage") and self._thinking_continuations == 0:
            if fi.usage.cached_tokens:
                self.cached_tokens = max(self.cached_tokens, int(fi.usage.cached_tokens))
        if fi.HasField("decoding"):
            self.decoding_iter = max(self.decoding_iter, int(fi.decoding.decoding_iter))
            self.avg_decoded_tokens_per_iter = float(fi.decoding.avg_decoded_tokens_per_iter)
        if fi.HasField("timing"):
            t = fi.timing
            base_s = self._arrival_time
            tm = _PerfTimingMetrics(
                arrival_time=datetime.timedelta(seconds=base_s),
                first_scheduled_time=datetime.timedelta(
                    seconds=base_s + t.first_scheduled_us / 1e6
                ),
                first_token_time=datetime.timedelta(seconds=base_s + t.first_token_us / 1e6),
                last_token_time=datetime.timedelta(seconds=base_s + t.last_token_us / 1e6),
                kv_cache_transfer_start=(
                    datetime.timedelta(seconds=base_s + t.kv_transfer_start_us / 1e6)
                    if t.HasField("kv_transfer_start_us")
                    else None
                ),
                kv_cache_transfer_end=(
                    datetime.timedelta(seconds=base_s + t.kv_transfer_end_us / 1e6)
                    if t.HasField("kv_transfer_end_us")
                    else None
                ),
                kv_cache_size=int(t.kv_transfer_bytes) if t.HasField("kv_transfer_bytes") else None,
            )
            kv_m = _PerfKvCacheMetrics()
            if t.HasField("kv_blocks"):
                kv_m = _PerfKvCacheMetrics(
                    num_total_allocated_blocks=int(t.kv_blocks.allocated),
                    num_new_allocated_blocks=int(t.kv_blocks.new_blocks),
                    num_reused_blocks=int(t.kv_blocks.reused),
                    num_missed_blocks=int(t.kv_blocks.missed),
                    kv_cache_hit_rate=float(t.kv_cache_hit_rate),
                )
            spec_m = _PerfSpecDecMetrics()
            if fi.HasField("spec"):
                total_d = int(fi.spec.total_drafted)
                total_a = int(fi.spec.total_accepted)
                spec_m = _PerfSpecDecMetrics(
                    acceptance_rate=(total_a / total_d) if total_d > 0 else None,
                    total_accepted_draft_tokens=total_a,
                    total_draft_tokens=total_d,
                )
            out.request_perf_metrics = _PerfMetrics(
                timing_metrics=tm,
                first_iter=int(t.first_iter),
                last_iter=int(t.last_iter),
                kv_cache_metrics=kv_m,
                speculative_decoding=spec_m,
            )

        # Populate Prometheus-compatible metrics dict (MetricsCollector.log_request_metrics_dict)
        # regardless of whether RequestTiming was requested, using wall-clock fallback if needed.
        if out.finish_reason:
            try:
                from tensorrt_llm.metrics.collector import MetricsCollector
                from tensorrt_llm.metrics.enums import MetricNames

                finish_key: Any = MetricsCollector.labelname_finish_reason
                cand: dict[Any, Any] = {finish_key: out.finish_reason}
                if fi.HasField("timing"):
                    t = fi.timing
                    e2e_s = t.last_token_us / 1e6
                    ttft_s = t.first_token_us / 1e6
                    q_s = t.queue_us / 1e6
                    sched_s = t.first_scheduled_us / 1e6
                    if e2e_s > 0:
                        cand[MetricNames.E2E] = e2e_s
                    if ttft_s > 0:
                        cand[MetricNames.TTFT] = ttft_s
                    cand[MetricNames.REQUEST_QUEUE_TIME] = max(0.0, q_s)
                    if ttft_s > sched_s:
                        cand[MetricNames.PREFILL_TIME] = ttft_s - sched_s
                    if e2e_s > ttft_s:
                        cand[MetricNames.DECODE_TIME] = e2e_s - ttft_s
                    if e2e_s > sched_s:
                        cand[MetricNames.INFERENCE_TIME] = e2e_s - sched_s
                    if len(out.token_ids) > 1 and e2e_s > ttft_s:
                        cand[MetricNames.TPOT] = (e2e_s - ttft_s) / (len(out.token_ids) - 1)
                else:
                    now_s = time.time()
                    e2e_s = max(0.0, now_s - self._arrival_time)
                    if e2e_s > 0:
                        cand[MetricNames.E2E] = e2e_s
                    if self._first_token_wall_time is not None:
                        ttft_s = max(0.0, self._first_token_wall_time - self._arrival_time)
                        if ttft_s > 0:
                            cand[MetricNames.TTFT] = ttft_s
                prompt_toks = (
                    int(fi.usage.prompt_tokens)
                    if fi.HasField("usage") and fi.usage.prompt_tokens
                    else len(self.prompt_token_ids)
                )
                gen_toks = len(out.token_ids)
                cached_toks = (
                    int(fi.usage.cached_tokens) if fi.HasField("usage") else self.cached_tokens
                )
                if out.index == 0:
                    cand[MetricNames.PROMPT_TOKENS] = prompt_toks
                    cand[MetricNames.PROMPT_CACHE_CACHED_TOKENS] = cached_toks
                cand[MetricNames.GENERATION_TOKENS] = gen_toks
                if fi.HasField("spec"):
                    if fi.spec.drafted_per_pos and fi.spec.accepted_per_pos:
                        cand[MetricNames.SPEC_DEC_DRAFTED_PER_POS] = list(fi.spec.drafted_per_pos)
                        cand[MetricNames.SPEC_DEC_ACCEPTED_PER_POS] = list(fi.spec.accepted_per_pos)
                    elif fi.spec.total_drafted > 0:
                        cand[MetricNames.SPEC_DEC_DRAFTED_PER_POS] = [int(fi.spec.total_drafted)]
                        cand[MetricNames.SPEC_DEC_ACCEPTED_PER_POS] = [int(fi.spec.total_accepted)]
            except Exception:
                cand = {"finished_reason": out.finish_reason}
            self.candidate_metrics.append(cand)
            self.metrics_dict.update(cand)

        if time_breakdown is not None:
            self.time_breakdown_metrics = {
                "steps": [
                    {
                        "iter": int(s.iter) if s.HasField("iter") else None,
                        "forward_start_us": int(s.forward_start_us),
                        "forward_end_us": int(s.forward_end_us),
                        "sample_start_us": int(s.sample_start_us),
                        "sample_end_us": int(s.sample_end_us),
                        "gpu_forward_ms": float(s.gpu_forward_ms)
                        if s.HasField("gpu_forward_ms")
                        else None,
                        "gpu_sample_ms": float(s.gpu_sample_ms)
                        if s.HasField("gpu_sample_ms")
                        else None,
                        "token_us": int(s.token_us),
                    }
                    for s in time_breakdown.steps
                ],
                "ctx_chunks": [
                    {
                        "forward_start_us": int(c.forward_start_us),
                        "forward_end_us": int(c.forward_end_us),
                        "token_us": int(c.token_us),
                    }
                    for c in time_breakdown.ctx_chunks
                ],
                "ctx_gpu_forward_ms": time_breakdown.ctx_gpu_forward_ms,
                "ctx_gpu_sample_ms": time_breakdown.ctx_gpu_sample_ms,
            }

    def _finalize_request(self, *, mark_finished: bool = True) -> None:
        if mark_finished:
            self.finished = True
        all_seq = [self._all_outputs[i] for i in sorted(self._all_outputs)]
        # n / best_of selection: rank by cumulative_logprob descending when best_of > n (non-beam)
        if not self._use_beam and self._best_of > self._n and len(all_seq) > self._n:
            ranked = sorted(
                all_seq,
                key=lambda o: (
                    float("-inf")
                    if o.cumulative_logprob is None or math.isnan(o.cumulative_logprob)
                    else float(o.cumulative_logprob)
                ),
                reverse=True,
            )[: self._n]
            for new_idx, out in enumerate(ranked):
                out.index = new_idx
            self._selected_outputs = ranked
        else:
            selected = all_seq[: self._n]
            for new_idx, out in enumerate(selected):
                out.index = new_idx
            self._selected_outputs = selected


class ServeEngineLLM:
    """AsyncLLM-compatible facade for OpenAIServer backed by protocol v1 (trtllm.serve_engine.v1).

    Supports aggregated (case-01/02) and disaggregated ctx/gen worker (case-03/04) serving.
    """

    postproc_host = True
    takes_request_data = True

    def __init__(
        self,
        *,
        endpoint: str,
        args: Any = None,
        tokenizer: Any = None,
        input_processor: Any = None,
        hf_model_dir: str | None = None,
        tokenizer_dir: str | None = None,
        ready_timeout: float = DEFAULT_READY_TIMEOUT_S,
        control_timeout: float = DEFAULT_CONTROL_TIMEOUT_S,
        engine_lost_timeout: float = DEFAULT_ENGINE_LOST_TIMEOUT_S,
        health_poll_interval: float = HEALTH_POLL_SECONDS,
        on_engine_lost: Callable[[ServeEngineLLM], None] = _default_stop_frontend,
        postproc_workers: int | None = None,
        server_role: Any = None,
        check_tokenizer_fingerprint: bool = True,
        want_iteration_stats: bool = True,
        tensor_delivery: Sequence[int] = (),
        grpc_options: Sequence[tuple[str, Any]] = (),
    ) -> None:
        self.endpoint = endpoint
        self.args = args
        self.tokenizer = tokenizer
        self.input_processor = input_processor
        self._hf_model_dir = hf_model_dir or ""
        self._tokenizer_dir = tokenizer_dir or self._hf_model_dir
        self._ready_timeout = float(ready_timeout)
        self._control_timeout = float(control_timeout)
        self._engine_lost_timeout = float(engine_lost_timeout)
        self._health_poll_interval = float(health_poll_interval)
        self._on_engine_lost = on_engine_lost
        self._server_role = server_role
        self._check_fingerprint = bool(check_tokenizer_fingerprint)
        self._want_iteration_stats = bool(want_iteration_stats)
        self._tensor_delivery = list(tensor_delivery)
        self._grpc_options = list(grpc_options)
        self.llm_id = f"serve-engine-{uuid.uuid4().hex[:12]}"

        self._executor = _FacadeExecutor()
        self._capabilities = CapabilityCache()
        self._channel: grpc.aio.Channel | None = None
        self._control: ControlClient | None = None
        self._blob_client: BlobClient | None = None
        self._session: SessionClient | None = None
        self._mapper: RequestMapper | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server_info_cache: Any = None
        self._healthy = False
        self._closing = False
        self._health_task: asyncio.Task[None] | None = None
        self._subagent_affinity_key: str | None = None
        self._last_iter_seen: int | None = None
        self._last_load_stat_key: tuple[int, int, int, int] | None = None
        self._kv_events_buffer: list[dict[str, Any]] = []
        self._kv_events_task: asyncio.Task[None] | None = None
        self._counter: Any = None
        try:
            from tensorrt_llm.serve.openengine_poc.contracts import GenerateCounter

            self._counter = GenerateCounter()
        except Exception:
            self._counter = None

        if postproc_workers is None:
            postproc_workers = int(getattr(args, "num_postprocess_workers", 0) or 0)
        self.postproc_pool: Any = None
        if postproc_workers > 0:
            pp_tok_dir = getattr(args, "postprocess_tokenizer_dir", None) or self._tokenizer_dir
            try:
                from tensorrt_llm.serve.openengine_poc import contracts as _oe_contracts

                self.postproc_pool = _oe_contracts.create_postproc_pool(
                    args,
                    num_workers=int(postproc_workers),
                    tokenizer_dir=pp_tok_dir,
                )
            except Exception as exc:
                logger.warning(
                    f"Could not create OpenEngine postproc pool ({exc}); "
                    "disabling subprocess postproc pool and using inline detokenization"
                )
                self.postproc_pool = None

    @classmethod
    def from_llm_args(
        cls, llm_args: dict[str, Any], endpoint: str, **kwargs: Any
    ) -> ServeEngineLLM:
        """Construct ServeEngineLLM from trtllm-serve llm_args without loading model weights."""
        from tensorrt_llm.inputs.registry import create_input_processor
        from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
        from tensorrt_llm.llmapi.llm_utils import ModelLoader
        from tensorrt_llm.tokenizer import tokenizer_factory

        llm_args = dict(llm_args)
        llm_args.pop("build_config", None)
        model_dir = Path(str(llm_args.get("model", "")))
        if not model_dir.is_dir():
            raise ValueError(
                f"--engine-endpoint needs a local model directory for tokenizer/config, got {llm_args.get('model')!r}"
            )
        args = TorchLlmArgs(**llm_args)
        if args.skip_tokenizer_init:
            raise ValueError("--engine-endpoint requires tokenizer; do not set skip_tokenizer_init")
        tokenizer = args.tokenizer
        if tokenizer is None:
            tokenizer = ModelLoader.load_hf_tokenizer(
                str(model_dir),
                trust_remote_code=args.trust_remote_code,
                use_fast=args.tokenizer_mode != "slow",
            )
        if tokenizer is None:
            raise ValueError(f"Could not load tokenizer from {model_dir}")
        input_processor = create_input_processor(
            str(model_dir),
            tokenizer,
            getattr(args, "checkpoint_format", None),
            trust_remote_code=args.trust_remote_code,
            enable_tokenization_cache=args.enable_tokenization_cache,
        )
        if getattr(input_processor, "tokenizer", None) is not None:
            tokenizer = tokenizer_factory(input_processor.tokenizer)
        tok_arg = llm_args.get("tokenizer")
        tok_dir = (
            str(tok_arg)
            if isinstance(tok_arg, (str, Path)) and Path(tok_arg).is_dir()
            else str(model_dir)
        )
        return cls(
            endpoint=endpoint,
            args=args,
            tokenizer=tokenizer,
            input_processor=input_processor,
            hf_model_dir=str(model_dir),
            tokenizer_dir=tok_dir,
            **kwargs,
        )

    @property
    def capabilities(self) -> CapabilityCache:
        return self._capabilities

    @property
    def session(self) -> SessionClient:
        if self._session is None:
            raise EngineClientError("ServeEngineLLM is not started; call await start() first")
        return self._session

    @property
    def control(self) -> ControlClient:
        if self._control is None:
            raise EngineClientError("ServeEngineLLM is not started; call await start() first")
        return self._control

    @property
    def blobs(self) -> BlobClient:
        if self._blob_client is None:
            raise EngineClientError("ServeEngineLLM is not started; call await start() first")
        return self._blob_client

    # --- Lifecycle ------------------------------------------------------------

    async def start(
        self,
        *,
        wait_ready: bool = True,
        start_health_watcher: bool = True,
        subscribe_kv_events: bool = False,
    ) -> None:
        """Connect gRPC channel, wait for engine readiness, open SessionService.Stream, and verify CAP-02."""
        self._loop = asyncio.get_running_loop()
        self._closing = False

        default_opts = [
            ("grpc.max_send_message_length", 64 << 20),
            ("grpc.max_receive_message_length", 64 << 20),
        ]
        options = default_opts + self._grpc_options
        self._channel = grpc.aio.insecure_channel(self.endpoint, options=options)
        self._control = ControlClient(self._channel, timeout=self._control_timeout)
        self._blob_client = BlobClient(self._channel, timeout=max(30.0, self._control_timeout))

        if wait_ready:
            await self._wait_until_ready()

        # Fetch GetInfo for server runtime metadata (startup_metrics, version, capabilities)
        try:
            self._server_info_cache = await self._control.get_info(timeout=self._control_timeout)
            self._capabilities.update(self._server_info_cache.capabilities)
        except grpc.aio.AioRpcError as exc:
            logger.debug(
                f"GetInfo before SessionOpen failed ({exc.code().name}); relying on SessionAccepted"
            )

        self._session = SessionClient(
            self._channel,
            endpoint=self.endpoint,
            capabilities=self._capabilities,
            blob_client=self._blob_client,
            tensor_delivery=self._tensor_delivery,
            want_iteration_stats=self._want_iteration_stats,
            on_notice=self._on_session_notice,
            on_disconnect=self._on_session_disconnect,
        )
        await self._session.open(timeout=min(self._ready_timeout, max(self._control_timeout, 10.0)))

        # CAP-02 tokenizer fingerprint check
        if self._check_fingerprint and self.tokenizer is not None:
            self._capabilities.check_tokenizer_fingerprint(
                self.tokenizer,
                self._tokenizer_dir or self._hf_model_dir or None,
                strict=True,
            )

        # Sync CAP-15 rendezvous into /server_info if not yet populated in SessionAccepted
        if (
            self._capabilities.capabilities.HasField("disagg")
            and bool(self._capabilities.capabilities.disagg.transfer_backend)
            and not self._capabilities.capabilities.disagg.rendezvous
        ):
            try:
                info_resp = await self._control.get_info(timeout=self._control_timeout)
                if (
                    info_resp.capabilities.HasField("disagg")
                    and info_resp.capabilities.disagg.rendezvous
                ):
                    self._capabilities.update(info_resp.capabilities)
            except Exception:
                pass

        # Build RequestMapper with negotiated capabilities & tokenizer
        reasoning_parser = (
            getattr(self.args, "reasoning_parser", None) if self.args is not None else None
        )
        extra_eos = (
            list(self._capabilities.capabilities.model.eos_token_ids)
            if self._capabilities.capabilities.HasField("model")
            else []
        )
        negotiated_deliv = set(self._blob_client._allowed_deliveries)
        self._mapper = RequestMapper(
            self._capabilities,
            tokenizer=self.tokenizer,
            blob_client=self._blob_client,
            extra_eos_token_ids=extra_eos,
            reasoning_parser=reasoning_parser,
            server_role=self._server_role,
            prefer_shm=(pb.common_pb2.TENSOR_DELIVERY_SHM in negotiated_deliv),
            allow_cuda_ipc=(pb.common_pb2.TENSOR_DELIVERY_CUDA_IPC in negotiated_deliv),
        )

        # Sync LoRA list if preload supported
        if (
            self._capabilities.capabilities.HasField("lora")
            and self._capabilities.capabilities.lora.supported
            and self._capabilities.capabilities.lora.preload
        ):
            try:
                loras = await self._control.lora_list(timeout=self._control_timeout)
                self._capabilities.sync_loras(loras)
            except grpc.aio.AioRpcError:
                pass

        self._healthy = True
        if self._counter is not None:
            try:
                self._counter.start()
            except Exception as exc:
                logger.warning(f"Could not start ServeEngineLLM generate_sent counter: {exc}")
        if start_health_watcher:
            self._health_task = asyncio.create_task(self._watch_health(), name="se-health-watcher")
        if subscribe_kv_events:
            self._kv_events_task = asyncio.create_task(
                self._kv_event_subscriber_loop(), name="se-kv-events"
            )

    async def _wait_until_ready(self) -> None:
        assert self._control is not None
        deadline = time.monotonic() + self._ready_timeout
        last_err: str = "engine not ready"
        while True:
            try:
                resp = await self._control.health(timeout=min(self._control_timeout, 2.0))
                if resp.state in (
                    pb.control_pb2.HEALTH_STATE_SERVING,
                    pb.control_pb2.HEALTH_STATE_DEGRADED,
                ):
                    return
                if resp.state == pb.control_pb2.HEALTH_STATE_DEAD:
                    raise EngineStartupError(
                        f"Engine at {self.endpoint} reported HEALTH_STATE_DEAD during startup"
                    )
                last_err = f"HealthState={resp.state}"
            except grpc.aio.AioRpcError as exc:
                last_err = f"{exc.code().name}: {exc.details()}"
            if time.monotonic() >= deadline:
                raise EngineStartupError(
                    f"Timed out waiting {self._ready_timeout:.1f}s for engine at {self.endpoint}: {last_err}"
                )
            await asyncio.sleep(0.1)

    def _on_session_notice(self, notice: Any) -> None:
        if notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD:
            self._mark_engine_lost(
                notice.message or "Engine reported SESSION_NOTICE_KIND_ENGINE_DEAD"
            )
        elif notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING:
            self._healthy = False

    def _on_session_disconnect(self, exc: BaseException | None) -> None:
        if not self._closing:
            self._healthy = False

    def _mark_engine_lost(self, reason: str) -> None:
        logger.error(
            f"ServeEngineLLM lost engine {self.endpoint}: {reason}; stopping this frontend"
        )
        self._healthy = False
        self._executor._set_fatal_error(RuntimeError(reason))
        if self._on_engine_lost is not None:
            self._on_engine_lost(self)

    async def _watch_health(self) -> None:
        lost_since: float | None = None
        while not self._closing:
            await asyncio.sleep(self._health_poll_interval)
            if self._closing:
                return
            ok = False
            rpc_ok = False
            reason = "unknown"
            try:
                assert self._control is not None
                resp = await self._control.health(timeout=self._control_timeout)
                rpc_ok = True
                if resp.state == pb.control_pb2.HEALTH_STATE_DEAD:
                    self._mark_engine_lost("Engine reported HEALTH_STATE_DEAD")
                    return
                ok = resp.state in (
                    pb.control_pb2.HEALTH_STATE_SERVING,
                    pb.control_pb2.HEALTH_STATE_DEGRADED,
                )
                reason = f"HealthState={resp.state}"
            except Exception as exc:
                reason = str(exc)

            if ok and self._session is not None and not self._session.connected:
                try:
                    await self._session.reconnect(timeout=self._control_timeout, max_attempts=1)
                except Exception as exc:
                    ok = False
                    reason = f"session reconnect failed: {exc}"

            self._healthy = ok
            if ok:
                lost_since = None
                continue

            # K29: During graceful engine draining, Health intentionally reports NOT_SERVING
            # while inflight requests finish. Do not treat graceful drain as engine-lost unless
            # the control RPC disconnects or reports HEALTH_STATE_DEAD.
            if (
                rpc_ok
                and self._session is not None
                and self._session.connected
                and self._session.draining
            ):
                lost_since = None
                continue

            now = time.monotonic()
            if lost_since is None:
                lost_since = now
            elif now - lost_since >= self._engine_lost_timeout:
                self._mark_engine_lost(
                    f"Engine at {self.endpoint} unhealthy for {now - lost_since:.1f}s ({reason})"
                )
                return

    async def _kv_event_subscriber_loop(self) -> None:
        assert self._control is not None
        caps = self._capabilities.capabilities
        if not (
            caps.HasField("kv")
            and caps.kv.HasField("events")
            and caps.kv.events.mode
            in (pb.capabilities_pb2.KV_EVENTS_MODE_PUSH, pb.capabilities_pb2.KV_EVENTS_MODE_BOTH)
        ):
            return
        hash_algo = caps.kv.hash_algo or None
        last_event_id: int | None = None
        while not self._closing:
            try:
                async for batch in self._control.subscribe_kv_events(from_event_id=last_event_id):
                    entries = kv_event_batch_proto_to_native(batch, default_hash_algo=hash_algo)
                    if entries:
                        last_event_id = int(entries[-1]["event_id"])
                        self._kv_events_buffer.extend(entries)
            except asyncio.CancelledError:
                raise
            except Exception:
                if self._closing:
                    return
                await asyncio.sleep(0.5)

    def _check_health(self) -> bool:
        return (
            self._session is not None
            and self._session.connected
            and self._healthy
            and not self._closing
            and self._executor._fatal_error is None
        )

    def check_health(self) -> bool:
        return self._check_health()

    async def ahealth(self, *, probe: bool = False) -> bool:
        """Async health check querying ControlService.Health (and checking session state)."""
        if self._closing or self._control is None:
            return False
        try:
            resp = await self._control.health(probe=probe, timeout=self._control_timeout)
            return resp.state in (
                pb.control_pb2.HEALTH_STATE_SERVING,
                pb.control_pb2.HEALTH_STATE_DEGRADED,
            )
        except Exception:
            return False

    def health(self) -> bool:
        return self._check_health()

    def shutdown(self) -> None:
        self._closing = True
        self._executor.doing_shutdown = True

    async def aclose(self) -> None:
        """Close health watcher, KV event subscriber, session stream, gRPC channel, and postproc pool."""
        self.shutdown()
        for task_attr in ("_health_task", "_kv_events_task"):
            task = getattr(self, task_attr)
            setattr(self, task_attr, None)
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        if self._session is not None:
            await self._session.close(cancel_inflight=True)
            self._session = None
        if self._channel is not None:
            await self._channel.close()
            self._channel = None
        if self.postproc_pool is not None:
            await self.postproc_pool.aclose()
        if self._counter is not None:
            try:
                self._counter.close()
            except Exception:
                pass

    # --- Disagg & Server info properties --------------------------------------

    @property
    def disaggregated_params(self) -> dict[str, Any] | None:
        return self.get_disaggregated_params()

    def get_disaggregated_params(self) -> dict[str, Any] | None:
        """Return /server_info disaggregated_params from CAP-15 rendezvous endpoints (DA-1)."""
        caps = self._capabilities.capabilities
        if not caps.HasField("disagg"):
            return None
        dc = caps.disagg
        endpoints = [t.endpoint for t in dc.rendezvous if t.endpoint]
        if not endpoints:
            return None
        dp_rank = (
            int(dc.rendezvous[0].attention_dp_rank)
            if dc.rendezvous[0].HasField("attention_dp_rank")
            else None
        )
        return {"ctx_dp_rank": dp_rank, "ctx_info_endpoint": endpoints}

    def engine_server_info(self) -> dict[str, Any]:
        """Return engine-sourced /server_info fields (max_batch_size, tokens_per_block, hash_algo)."""
        caps = self._capabilities.capabilities
        fields: dict[str, Any] = {}
        if caps.HasField("model") and caps.model.max_batch_size:
            fields["max_batch_size"] = int(caps.model.max_batch_size)
        if caps.HasField("kv"):
            if caps.kv.tokens_per_block:
                fields["tokens_per_block"] = int(caps.kv.tokens_per_block)
            if caps.kv.hash_algo:
                fields["kv_cache_hash_algo"] = caps.kv.hash_algo
        return fields

    def _dump_request_if_configured(self, req: Any, disaggregated_params: Any = None) -> None:
        """Write a diagnostic JSON request dump when TRTLLM_OPENENGINE_REQUEST_DUMP_DIR is set."""
        directory = os.environ.get("TRTLLM_OPENENGINE_REQUEST_DUMP_DIR")
        if not directory:
            return
        try:
            import hashlib

            from google.protobuf import json_format

            record = json_format.MessageToDict(req, preserving_proto_field_name=True)
            # Populate OpenEngine-compatible convenience keys so existing disagg inspection
            # helpers (`legs()` in _test_openengine_disagg_common.py) can inspect context/gen legs.
            extra_compat: dict[str, Any] = dict(record.get("extra") or {})
            phase = int(req.phase)
            if phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
                extra_compat["request_type"] = "context_only"
            elif phase == pb.common_pb2.PHASE_GENERATION_ONLY:
                extra_compat["request_type"] = "generation_only"
            disagg_id = None
            if req.HasField("disagg") and req.disagg.HasField("request_id"):
                disagg_id = int(req.disagg.request_id)
            elif disaggregated_params is not None:
                disagg_id = getattr(disaggregated_params, "disagg_request_id", None)
            if disagg_id is not None:
                extra_compat["disagg_request_id"] = str(int(disagg_id))
            if phase == pb.common_pb2.PHASE_GENERATION_ONLY and req.HasField("queue_age_us"):
                extra_compat["orig_elapsed_s"] = req.queue_age_us / 1_000_000.0
            if req.HasField("sched"):
                if req.sched.conversation_id:
                    extra_compat["conversation_id"] = req.sched.conversation_id
                sched_compat: dict[str, Any] = {}
                if req.sched.agent_hierarchy:
                    sched_compat["agent_hierarchy"] = [
                        [str(n.agent_type), int(n.node_id)] for n in req.sched.agent_hierarchy
                    ]
                if sched_compat:
                    extra_compat["trtllm.scheduling"] = sched_compat
            if extra_compat:
                record["extra"] = extra_compat
            if phase == pb.common_pb2.PHASE_GENERATION_ONLY:
                kv_compat = dict(record.get("kv") or {})
                attrs: dict[str, Any] = {}
                if disagg_id is not None:
                    attrs["disagg_request_id"] = int(disagg_id)
                if req.HasField("disagg") and req.disagg.HasField("handoff"):
                    ho = pb.disagg_pb2.KvHandoff()
                    try:
                        ho.ParseFromString(req.disagg.handoff.handoff_bytes)
                        if ho.disagg_request_id and "disagg_request_id" not in attrs:
                            attrs["disagg_request_id"] = int(ho.disagg_request_id)
                        if ho.HasField("ctx_engine_request_id"):
                            attrs["ctx_request_id"] = int(ho.ctx_engine_request_id)
                    except Exception:
                        pass
                kv_compat.setdefault("session", {"attributes_struct": attrs})
                record["kv"] = kv_compat

            toks = list(req.prompt_tokens)
            tok_bytes = json.dumps(toks, separators=(",", ":")).encode("utf-8")
            record["token_ids"] = {
                "count": len(toks),
                "bytes": len(tok_bytes),
                "sha256": hashlib.sha256(tok_bytes).hexdigest(),
            }
            name = str(req.request_id or f"handle-{req.handle}")
            if not re.fullmatch(r"[A-Za-z0-9._-]+", name) or name.startswith("."):
                name = hashlib.sha256(name.encode("utf-8")).hexdigest()
            path = Path(directory) / f"{name}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(f".{path.name}.partial")
            partial.write_text(json.dumps(record, indent=1, sort_keys=True), encoding="utf-8")
            os.replace(partial, path)
        except Exception as exc:
            logger.warning(f"Could not write serve_engine request dump: {exc}")

    def _counts_disaggregated(self) -> bool:
        """Whether disaggregated serving counters (buckets, http_received, http_rejected) are active."""
        caps = self._capabilities.capabilities
        if not caps.HasField("disagg"):
            return False
        return bool(caps.disagg.transfer_backend) or any(
            p in (pb.common_pb2.PHASE_CONTEXT_ONLY, pb.common_pb2.PHASE_GENERATION_ONLY)
            for p in caps.disagg.phases
        )

    def _count(self, key: str, count: int = 1) -> None:
        if self._counter is None or not self._counts_disaggregated():
            return
        try:
            self._counter.add(key, count)
        except Exception:
            pass

    def _record_generate_sent(self, phase: int) -> None:
        http_req = _HTTP_REQUEST.get()
        if http_req is not None:
            http_req.sent = True
        if self._counter is None:
            return
        bucket: str | None = None
        if self._counts_disaggregated():
            bucket = "aggregated"
            if phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
                bucket = "context_only"
            elif phase == pb.common_pb2.PHASE_GENERATION_ONLY:
                bucket = "generation_only"
        try:
            self._counter.increment(1, bucket=bucket)
        except Exception:
            pass

    def _record_prefill_ready_received(self) -> None:
        self._count("prefill_ready_received", 1)

    def engine_block(self) -> dict[str, Any]:
        caps = self._capabilities.capabilities
        block: dict[str, Any] = {
            "kind": "serve_engine_v1",
            "endpoint": self.endpoint,
            "engine_name": caps.model.engine_name if caps.HasField("model") else "",
            "engine_build": caps.model.engine_build if caps.HasField("model") else "",
            "instance_id": caps.disagg.instance_id if caps.HasField("disagg") else "",
            "session_id": self._session.session_id if self._session else 0,
        }
        if self._counter is not None:
            block["generate_sent"] = self._counter.value
        return block

    # --- Tokenization / Preprocessing -----------------------------------------

    def media_references(
        self, messages: Any, media_io_kwargs: Any = None
    ) -> dict[str, list[str]] | None:
        """Return chat media URL/data-URI references for engine-side fetch/decode (CAP-12 MEDIA)."""
        caps = self._capabilities.capabilities
        if not (
            caps.HasField("mm")
            and pb.request_pb2.MULTIMODAL_MODE_MEDIA in caps.mm.modes
            and caps.mm.modalities
        ):
            return None
        from tensorrt_llm.serve.openengine_poc import media as _oe_media

        return _oe_media.chat_media_references(messages)

    def _extract_prompt_tokens(
        self, inputs: Any, sampling_params: Any
    ) -> tuple[list[int], list[int] | None, dict[str, Any] | None]:
        """Extract (prompt_token_ids, encoder_input_tokens, multimodal_input_dict)."""
        if isinstance(inputs, Mapping):
            mm_input: dict[str, Any] | None = None
            if inputs.get("multimodal_input") is not None:
                mm_input = dict(inputs["multimodal_input"])
            elif any(
                inputs.get(k) is not None
                for k in ("multi_modal_data", "multi_modal_embeddings", "mm_processor_kwargs")
            ):
                mm_input = {
                    k: inputs[k]
                    for k in (
                        "multi_modal_data",
                        "multi_modal_embeddings",
                        "multi_modal_uuids",
                        "mm_item_order",
                        "mm_processor_kwargs",
                        "media_io_kwargs",
                    )
                    if inputs.get(k) is not None
                }
            enc_ids = inputs.get("encoder_prompt_token_ids") or inputs.get("encoder_input_tokens")
            if inputs.get("prompt_token_ids") is not None:
                return (
                    [int(t) for t in inputs["prompt_token_ids"]],
                    [int(t) for t in enc_ids] if enc_ids is not None else None,
                    mm_input,
                )
            text = inputs.get("prompt", "")
        elif isinstance(inputs, str):
            text = inputs
            mm_input = None
            enc_ids = None
        elif isinstance(inputs, Sequence) and inputs and isinstance(inputs[0], int):
            return [int(t) for t in inputs], None, None
        else:
            raise ValueError(f"Unsupported inputs type: {type(inputs).__name__}")

        # When raw media references (URL / data URI / bytes) are attached, the engine
        # performs media decoding & placeholder expansion (REQ-12 MEDIA mode); tokenize
        # the prompt text directly without running the local multimodal input processor.
        has_raw_media = False
        if mm_input is not None:
            if mm_input.get("media"):
                has_raw_media = True
            elif mm_input.get("multi_modal_data"):
                for _items in mm_input["multi_modal_data"].values():
                    if isinstance(_items, Sequence) and not isinstance(_items, (str, bytes)):
                        if any(isinstance(x, (str, bytes, bytearray, memoryview)) for x in _items):
                            has_raw_media = True
                            break

        if not has_raw_media and self.input_processor is not None:
            prompt_ids, extra = self.input_processor(
                {"prompt": text} if isinstance(inputs, str) else inputs, sampling_params
            )
            if isinstance(extra, Mapping) and extra:
                mm_input = dict(mm_input) if mm_input is not None else {}
                for k, v in extra.items():
                    if v is None:
                        continue
                    if k == "multimodal_input" and isinstance(v, Mapping):
                        mm_input.update(v)
                    else:
                        mm_input.setdefault(k, v)
            return [int(t) for t in prompt_ids], enc_ids, mm_input

        if self.tokenizer is not None:
            hf_tok = getattr(self.tokenizer, "tokenizer", None) or self.tokenizer
            add_special = bool(getattr(sampling_params, "add_special_tokens", True))
            try:
                ids = hf_tok.encode(text, add_special_tokens=add_special)
            except TypeError:
                ids = hf_tok.encode(text)
            return [int(t) for t in ids], None, mm_input

        raise ValueError("Cannot tokenize text prompt without input_processor or tokenizer")

    def preprocess(
        self,
        inputs: Any,
        sampling_params: Any | None = None,
        disaggregated_params: Any | None = None,
    ) -> dict[str, Any]:
        prompt_ids, enc_ids, mm_input = self._extract_prompt_tokens(inputs, sampling_params)
        out: dict[str, Any] = {"prompt_token_ids": prompt_ids}
        if enc_ids is not None:
            out["encoder_input_tokens"] = enc_ids
        if mm_input is not None:
            out["multimodal_input"] = mm_input
        return out

    # --- Generation -----------------------------------------------------------

    def generate_async(
        self,
        inputs: Any,
        sampling_params: Any | None = None,
        *,
        streaming: bool = False,
        lora_request: Any = None,
        disaggregated_params: Any = None,
        cache_salt: str | None = None,
        kv_cache_retention_config: Any = None,
        kv_hints: Any = None,
        conversation_params: Any = None,
        scheduling_params: Any = None,
        priority: float | None = None,
        queue_age_us: int | None = None,
        trace_headers: Mapping[str, str] | None = None,
        logit_bias: Mapping[Any, Any] | None = None,
        logits_processor_names: Sequence[str] | None = None,
        reasoning_parser: str | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        tokenizer: Any = None,
        prompt_adapter_request: Any = None,
        openengine_handoff_attributes: str | None = None,
        return_expanded_prompt: bool = False,
        return_time_breakdown: bool = False,
        return_decoding_stats: bool = False,
        request_id: str | None = None,
        _postproc_params: Any = None,
        **_ignored: Any,
    ) -> ServeEngineRequestOutput:
        """Submit a request on the persistent SessionService.Stream and return ServeEngineRequestOutput."""
        if self._session is None or self._mapper is None:
            raise EngineClientError("ServeEngineLLM is not started; call await start() first")

        prompt_ids, enc_ids, mm_input = self._extract_prompt_tokens(inputs, sampling_params)
        req_id = request_id or f"req-{uuid.uuid4().hex}"
        handle = self._session.allocate_handle()
        max_req_bytes = int(self._session.limits.max_request_bytes) if self._session.limits else 0

        # Build the request synchronously if no async blob uploads are needed;
        # otherwise defer the async upload + submit onto ServeEngineRequestOutput (K3).
        map_kwargs = dict(
            handle=handle,
            request_id=req_id,
            prompt_token_ids=prompt_ids,
            encoder_input_tokens=enc_ids,
            sampling_params=sampling_params,
            streaming=streaming,
            lora_request=lora_request,
            disaggregated_params=disaggregated_params,
            multimodal_input=mm_input,
            cache_salt=cache_salt,
            kv_cache_retention_config=kv_cache_retention_config,
            kv_hints=kv_hints,
            conversation_params=conversation_params,
            scheduling_params=scheduling_params,
            priority=priority,
            queue_age_us=queue_age_us,
            trace_headers=trace_headers,
            logit_bias=logit_bias,
            logits_processor_names=logits_processor_names,
            reasoning_parser=reasoning_parser,
            chat_template_kwargs=chat_template_kwargs,
            tokenizer=tokenizer,
            prompt_adapter_request=prompt_adapter_request,
            return_expanded_prompt=return_expanded_prompt,
            return_time_breakdown=return_time_breakdown,
            return_decoding_stats=return_decoding_stats,
            extra_handoff_attributes=openengine_handoff_attributes,
            validate=True,
            max_request_bytes=max_req_bytes,
        )
        coro = self._mapper.map_request(**map_kwargs)
        # Step the coroutine once: for all non-upload requests (the common fast path) it
        # completes immediately without awaiting, giving synchronous ValueError validation
        # before OpenAIServer commits HTTP 200 StreamingResponse headers!
        try:
            coro.send(None)
        except StopIteration as done:
            mapped: MappedRequest = done.value
        else:
            coro.close()
            if self._blob_client is not None:
                self._blob_client.cleanup_handle_shm(handle)

            async def _deferred_upload_and_submit() -> tuple[MappedRequest, RequestStream]:
                assert self._session is not None and self._mapper is not None
                deferred_mapped = await self._mapper.map_request(**map_kwargs)
                self._dump_request_if_configured(deferred_mapped.request, disaggregated_params)
                deferred_stream = self._session.submit(deferred_mapped.request, validate=False)
                self._record_generate_sent(int(deferred_mapped.request.phase))
                return deferred_mapped, deferred_stream

            return ServeEngineRequestOutput(
                facade=self,
                request_id=req_id,
                prompt_token_ids=list(prompt_ids),
                sampling_params=sampling_params,
                mapped=None,
                stream=None,
                disaggregated_params=disaggregated_params,
                _postproc_params=_postproc_params,
                streaming=streaming,
                deferred_submit_coro=_deferred_upload_and_submit(),
            )

        self._dump_request_if_configured(mapped.request, disaggregated_params)
        stream = self._session.submit(mapped.request, validate=False)
        self._record_generate_sent(int(mapped.request.phase))
        return ServeEngineRequestOutput(
            facade=self,
            request_id=req_id,
            prompt_token_ids=list(mapped.request.prompt_tokens),
            sampling_params=sampling_params,
            mapped=mapped,
            stream=stream,
            disaggregated_params=disaggregated_params,
            _postproc_params=_postproc_params,
            streaming=streaming,
        )

    async def agenerate(
        self,
        inputs: Any,
        sampling_params: Any | None = None,
        **kwargs: Any,
    ) -> ServeEngineRequestOutput:
        """Async variant of generate_async supporting async BlobService.UploadBlob for large inputs."""
        if self._session is None or self._mapper is None:
            raise EngineClientError("ServeEngineLLM is not started; call await start() first")
        prompt_ids, enc_ids, mm_input = self._extract_prompt_tokens(inputs, sampling_params)
        req_id = kwargs.pop("request_id", None) or f"req-{uuid.uuid4().hex}"
        handle = self._session.allocate_handle()
        max_req_bytes = int(self._session.limits.max_request_bytes) if self._session.limits else 0
        mapped = await self._mapper.map_request(
            handle=handle,
            request_id=req_id,
            prompt_token_ids=prompt_ids,
            encoder_input_tokens=enc_ids,
            sampling_params=sampling_params,
            multimodal_input=mm_input,
            max_request_bytes=max_req_bytes,
            **kwargs,
        )
        self._dump_request_if_configured(mapped.request, kwargs.get("disaggregated_params"))
        stream = self._session.submit(mapped.request, validate=False)
        self._record_generate_sent(int(mapped.request.phase))
        return ServeEngineRequestOutput(
            facade=self,
            request_id=req_id,
            prompt_token_ids=list(mapped.request.prompt_tokens),
            sampling_params=sampling_params,
            mapped=mapped,
            stream=stream,
            disaggregated_params=kwargs.get("disaggregated_params"),
            _postproc_params=kwargs.get("_postproc_params"),
            streaming=bool(kwargs.get("streaming", False)),
        )

    # --- Stats, KV events, Transceiver state, Admin ---------------------------

    async def _fetch_stats(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if self._session is not None:
            buffered = self._session.drain_iteration_stats()
            for st in buffered:
                self._last_iter_seen = max(self._last_iter_seen or 0, int(st.iter))
                out.append(iteration_stats_proto_to_native(st))
        if out:
            return out
        if self._control is None:
            return []
        caps = self._capabilities.capabilities
        if caps.HasField("metrics") and caps.metrics.iteration_stats:
            try:
                resp = await self._control.get_iteration_stats(
                    since_iter=self._last_iter_seen, timeout=self._control_timeout
                )
                for st in resp.stats:
                    self._last_iter_seen = max(self._last_iter_seen or 0, int(st.iter))
                    out.append(iteration_stats_proto_to_native(st))
                return out
            except grpc.aio.AioRpcError:
                return []
        try:
            load = await self._control.get_load(timeout=self._control_timeout)
            key = (
                int(load.running_requests),
                int(load.queued_requests),
                int(load.kv_blocks_used),
                int(load.kv_blocks_total),
            )
            idle = key[0] == 0 and key[1] == 0
            if idle and key == self._last_load_stat_key:
                return []
            self._last_load_stat_key = key
            return [load_info_proto_to_iteration_stat(load)]
        except grpc.aio.AioRpcError:
            return []

    async def get_stats_async(self, timeout: float | None = None) -> AsyncIterator[dict[str, Any]]:
        for entry in await self._fetch_stats():
            yield entry

    def get_stats(self, timeout: float = 2.0) -> list[dict[str, Any]]:
        if self._loop is None or self._closing:
            return []
        fut = asyncio.run_coroutine_threadsafe(self._fetch_stats(), self._loop)
        try:
            return fut.result(max(timeout, 0.0) + self._control_timeout)
        except (TimeoutError, concurrent.futures.TimeoutError):
            fut.cancel()
            return []

    async def get_kv_cache_events_async(
        self, timeout: float | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        if self._kv_events_buffer:
            items = list(self._kv_events_buffer)
            self._kv_events_buffer.clear()
            for ev in items:
                yield ev
            return
        if self._control is None:
            return
        caps = self._capabilities.capabilities
        if not (caps.HasField("kv") and caps.kv.HasField("events")):
            return
        mode = caps.kv.events.mode
        hash_algo = caps.kv.hash_algo or None
        if mode in (
            pb.capabilities_pb2.KV_EVENTS_MODE_PULL,
            pb.capabilities_pb2.KV_EVENTS_MODE_BOTH,
        ):
            try:
                batch = await self._control.get_kv_events(timeout=self._control_timeout)
                for ev in kv_event_batch_proto_to_native(batch, default_hash_algo=hash_algo):
                    yield ev
            except grpc.aio.AioRpcError:
                return

    def get_kv_cache_capacity(self) -> dict[str, Any]:
        """Synchronous wrapper for OpenAIServer._live_tokens_per_block."""
        if self._loop is None or self._control is None or self._closing:
            return {}
        fut = asyncio.run_coroutine_threadsafe(
            self._control.get_kv_capacity(timeout=self._control_timeout), self._loop
        )
        try:
            resp = fut.result(self._control_timeout + 1.0)
            return {
                "maxBlocks": int(resp.max_blocks),
                "tokensPerBlock": int(resp.tokens_per_block),
                "maxTokens": int(resp.max_tokens),
                "hostBlocks": int(resp.host_blocks),
            }
        except Exception:
            return {}

    def get_data_transceiver_state(self) -> bytes:
        if self._loop is None or self._control is None or self._closing:
            raise EngineUnsupportedError("/v1/data_transceiver_state unavailable")
        fut = asyncio.run_coroutine_threadsafe(
            self._control.get_transceiver_state(timeout=self._control_timeout), self._loop
        )
        try:
            return fut.result(self._control_timeout + 1.0)
        except grpc.aio.AioRpcError as exc:
            if exc.code() == grpc.StatusCode.UNIMPLEMENTED:
                raise EngineUnsupportedError(
                    "/v1/data_transceiver_state is not supported by this engine"
                ) from exc
            raise


def adapt_server(server: Any, facade: ServeEngineLLM) -> None:
    """Adapt OpenAIServer to ServeEngineLLM without touching VisualGen paths.

    - Enriches `/server_info` with engine-reported fields and `engine` block;
    - Maps EngineRequestError to its HTTPStatus in `create_error_response`;
    - Maps EngineUnsupportedError to HTTP 501;
    - Preserves `disagg_auth` unverifiable-signature refusal (DA-2).
    """
    import sys

    from fastapi.responses import JSONResponse
    from fastapi.routing import APIRoute

    facade._subagent_affinity_key = getattr(server, "_internal_disagg_auth_key", None) or None
    app = server.app

    # Preserve VisualGen routes untouched; only enrich /server_info on LLM servers.
    if not getattr(server, "_is_visual_gen", False):
        original_server_info = server.get_server_info

        async def server_info() -> JSONResponse:
            response = await original_server_info()
            if response.status_code != HTTPStatus.OK:
                return response
            content = json.loads(response.body)
            content.update(facade.engine_server_info())
            content["engine"] = facade.engine_block()
            return JSONResponse(content=content, status_code=response.status_code)

        routes = app.router.routes
        include_in_schema = False
        for route in list(routes):
            if (
                isinstance(route, APIRoute)
                and route.path == "/server_info"
                and "GET" in route.methods
            ):
                include_in_schema = include_in_schema or route.include_in_schema
                routes.remove(route)
        app.add_api_route(
            "/server_info",
            server_info,
            methods=["GET"],
            include_in_schema=include_in_schema,
            response_model=None,
        )

    async def unsupported_handler(request: Any, error: Exception) -> JSONResponse:
        return server._create_not_supported_error(str(error))

    app.add_exception_handler(EngineUnsupportedError, unsupported_handler)

    create_error_response = server.create_error_response

    def create_status_error_response(
        message: str,
        err_type: str = "BadRequestError",
        status_code: HTTPStatus = HTTPStatus.BAD_REQUEST,
    ) -> Any:
        err = sys.exc_info()[1]
        if isinstance(err, EngineRequestError) and status_code == HTTPStatus.BAD_REQUEST:
            status_code = err.http_status
            err_type = _ERROR_TYPES.get(status_code, "InternalServerError")
        return create_error_response(message, err_type, status_code)

    server.create_error_response = create_status_error_response

    # Allow OpenAIServer internal disagg validation to consult engine CAP-15 when frontend
    # was launched with --engine-endpoint without duplicating cache_transceiver_config YAML.
    if hasattr(server, "_has_cache_transceiver_config"):
        orig_has_ct = server._has_cache_transceiver_config

        def _has_cache_transceiver_or_engine_disagg() -> bool:
            if orig_has_ct():
                return True
            caps = facade.capabilities.capabilities
            if caps.HasField("disagg") and (
                bool(caps.disagg.transfer_backend)
                or pb.common_pb2.PHASE_CONTEXT_ONLY in caps.disagg.phases
                or pb.common_pb2.PHASE_GENERATION_ONLY in caps.disagg.phases
            ):
                return True
            return False

        server._has_cache_transceiver_config = _has_cache_transceiver_or_engine_disagg

    # Refuse signed disagg handoff when this frontend has no internal_request_auth_key (DA-2).
    if hasattr(server, "_validate_internal_disagg_request"):
        from tensorrt_llm.serve.disagg_auth import (
            INTERNAL_DISAGG_AUTH_HEADER,
            request_requires_internal_disagg_auth,
        )

        orig_validate = server._validate_internal_disagg_request

        def validate_refusing_unverifiable_sig(request: Any, raw_request: Any) -> None:
            orig_validate(request, raw_request)
            if (
                not getattr(server, "_internal_disagg_auth_key", None)
                and raw_request is not None
                and raw_request.headers.get(INTERNAL_DISAGG_AUTH_HEADER) is not None
                and request_requires_internal_disagg_auth(request)
            ):
                raise ValueError(
                    "Invalid internal disaggregated request authentication: the request carries a "
                    "signature, but this worker has no internal_request_auth_key to verify it"
                )

        server._validate_internal_disagg_request = validate_refusing_unverifiable_sig

    app.add_middleware(_CountGenerationRequests, facade=facade)
