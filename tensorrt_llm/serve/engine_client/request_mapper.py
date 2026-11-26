# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Map OpenAIServer / LLM API request inputs to trtllm.serve_engine.v1.Request."""

from __future__ import annotations

import base64
import dataclasses
import errno
import json
import math
import mimetypes
import os
import stat
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import unquote, urlparse

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec

from .blobs import BlobClient
from .capabilities import CapabilityCache
from .handoff import disaggregated_params_to_proto

__all__ = [
    "KV_HINTS_MAX_BYTES_DEFAULT",
    "KV_HINTS_SUPPORTED_VERSIONS_DEFAULT",
    "MappedRequest",
    "RequestMapper",
    "tokenize_stop_sequences",
]

KV_HINTS_MAX_BYTES_DEFAULT = 65536  # 64 KiB native limit
KV_HINTS_SUPPORTED_VERSIONS_DEFAULT = frozenset({"0.1"})

_MODALITY_TO_PROTO: dict[str, int] = {
    "image": pb.common_pb2.MODALITY_IMAGE,
    "video": pb.common_pb2.MODALITY_VIDEO,
    "audio": pb.common_pb2.MODALITY_AUDIO,
}

_LORA_FORMAT_TO_PROTO: dict[str, int] = {
    "": pb.common_pb2.LORA_FORMAT_UNSPECIFIED,
    "hf": pb.common_pb2.LORA_FORMAT_HF,
    "nemo": pb.common_pb2.LORA_FORMAT_NEMO,
}

_LOGPROBS_MODE_TO_PROTO: dict[str, int] = {
    "raw": pb.request_pb2.LOGPROBS_MODE_RAW,
    "processed": pb.request_pb2.LOGPROBS_MODE_PROCESSED,
}

_KV_TRANSFER_MODE_TO_PROTO: dict[str, int] = {
    "dram": pb.request_pb2.KV_TRANSFER_MODE_DRAM,
    "gds": pb.request_pb2.KV_TRANSFER_MODE_GDS,
    "posix_debug_fallback": pb.request_pb2.KV_TRANSFER_MODE_POSIX_DEBUG_FALLBACK,
}


@dataclasses.dataclass
class MappedRequest:
    """Mapped serve_engine.v1.Request together with frontend-side stop metadata."""

    request: Any  # request_pb2.Request
    # Index-aligned metadata for Frame.stop_index -> stop_reason resolution:
    # each entry is (stop_reason_value: int | str, token_ids: tuple[int, ...])
    stop_sequence_entries: list[tuple[int | str, tuple[int, ...]]] = dataclasses.field(
        default_factory=list
    )
    # Keepalive refs for CUDA_IPC / SHM tensors attached to this request
    tensor_keepalives: list[Any] = dataclasses.field(default_factory=list)


def _encode_text_no_special(tokenizer: Any, text: str) -> list[int]:
    """Encode a stop/bad string without special tokens using HF/TRT-LLM tokenizer."""
    if tokenizer is None:
        raise ValueError(f"Tokenizer is required to encode string {text!r}")
    hf_tok = getattr(tokenizer, "tokenizer", None) or tokenizer
    if hasattr(hf_tok, "encode"):
        try:
            ids = hf_tok.encode(text, add_special_tokens=False)
        except TypeError:
            ids = hf_tok.encode(text)
        return [int(t) for t in ids]
    raise TypeError(f"Tokenizer {type(tokenizer).__name__} does not implement encode()")


def tokenize_stop_sequences(
    tokenizer: Any,
    *,
    stop_token_ids: Sequence[int] | None = None,
    stop_strings: str | Sequence[str] | None = None,
    extra_eos_ids: Sequence[int] | None = None,
) -> list[tuple[int | str, tuple[int, ...]]]:
    """Assemble stop sequences in native REQ-45 order.

    1) stop_token_ids (each length 1)
    2) tokenized stop strings (in request order)
    3) extra EOS ids from generation_config (each length 1)
    """
    entries: list[tuple[int | str, tuple[int, ...]]] = []
    seen_seqs: set[tuple[int, ...]] = set()

    for tid in stop_token_ids or ():
        tid_i = int(tid)
        if tid_i < 0:
            raise ValueError(f"stop_token_ids entry must be non-negative, got {tid_i}")
        seq = (tid_i,)
        if seq not in seen_seqs:
            seen_seqs.add(seq)
            entries.append((tid_i, seq))

    if stop_strings is not None:
        strs = [stop_strings] if isinstance(stop_strings, str) else list(stop_strings)
        for s in strs:
            if not isinstance(s, str) or not s:
                raise ValueError(f"stop strings must be non-empty strings, got {s!r}")
            ids = tuple(_encode_text_no_special(tokenizer, s))
            if ids and ids not in seen_seqs:
                seen_seqs.add(ids)
                entries.append((s, ids))

    for tid in extra_eos_ids or ():
        tid_i = int(tid)
        seq = (tid_i,)
        if seq not in seen_seqs:
            seen_seqs.add(seq)
            entries.append((tid_i, seq))

    return entries


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _materialize_logit_bias(
    logit_bias: Mapping[Any, Any] | None,
    embedding_bias: Any | None,
) -> list[Any]:
    """Convert sparse HTTP logit_bias dict and/or dense embedding_bias tensor to repeated LogitBias."""
    merged: dict[int, float] = {}

    if embedding_bias is not None:
        # Dense 1-D vector (torch.Tensor, numpy.ndarray, or list[float]): extract non-zero entries
        if hasattr(embedding_bias, "detach"):
            vals = embedding_bias.detach().cpu().tolist()
        elif hasattr(embedding_bias, "tolist"):
            vals = embedding_bias.tolist()
        elif isinstance(embedding_bias, Sequence):
            vals = list(embedding_bias)
        else:
            raise ValueError(f"Unsupported embedding_bias type: {type(embedding_bias).__name__}")
        for idx, val in enumerate(vals):
            fval = float(val)
            if fval != 0.0:
                if not math.isfinite(fval):
                    raise ValueError(f"embedding_bias[{idx}] must be finite, got {fval!r}")
                merged[idx] = fval

    if logit_bias:
        for raw_key, raw_val in logit_bias.items():
            try:
                tid = int(raw_key)
            except (TypeError, ValueError):
                raise ValueError(f"Invalid logit_bias token id key: {raw_key!r}") from None
            if tid < 0:
                raise ValueError(f"logit_bias token id must be >= 0, got {tid}")
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                raise ValueError(f"logit_bias[{tid}] must be a number, got {raw_val!r}")
            fval = float(raw_val)
            if not math.isfinite(fval) or not (-100.0 <= fval <= 100.0):
                raise ValueError(f"logit_bias[{tid}] must be finite in [-100, 100], got {fval!r}")
            merged[tid] = fval

    return [
        pb.request_pb2.LogitBias(token_id=tid, bias=bias) for tid, bias in sorted(merged.items())
    ]


class RequestMapper:
    """Maps OpenAIServer / LLM API parameters to trtllm.serve_engine.v1.Request (all 19 top-level fields)."""

    def __init__(
        self,
        capabilities: CapabilityCache,
        *,
        tokenizer: Any = None,
        blob_client: BlobClient | None = None,
        default_end_id: int | None = None,
        default_pad_id: int | None = None,
        extra_eos_token_ids: Sequence[int] = (),
        reasoning_parser: str | None = None,
        server_role: Any = None,
        prefer_shm: bool = False,
        allow_cuda_ipc: bool = False,
    ) -> None:
        self._caps = capabilities
        self._tokenizer = tokenizer
        self._blob_client = blob_client
        self._default_end_id = default_end_id
        self._default_pad_id = default_pad_id
        self._extra_eos_token_ids = tuple(int(x) for x in extra_eos_token_ids)
        self._reasoning_parser = reasoning_parser
        self._server_role = server_role
        self._prefer_shm = bool(prefer_shm)
        self._allow_cuda_ipc = bool(allow_cuda_ipc)

    def _resolve_end_and_pad_id(self, sampling_params: Any) -> tuple[int, int]:
        end_id = getattr(sampling_params, "end_id", None)
        if end_id is None:
            end_id = self._default_end_id
        if end_id is None and self._tokenizer is not None:
            hf_tok = getattr(self._tokenizer, "tokenizer", None) or self._tokenizer
            tok_eos = getattr(hf_tok, "eos_token_id", None)
            if isinstance(tok_eos, (list, tuple)) and tok_eos:
                end_id = int(tok_eos[0])
            elif isinstance(tok_eos, int) and not isinstance(tok_eos, bool):
                end_id = int(tok_eos)
        if end_id is None and self._caps.capabilities.HasField("model"):
            if self._caps.capabilities.model.eos_token_ids:
                end_id = int(self._caps.capabilities.model.eos_token_ids[0])
        if end_id is None:
            raise ValueError(
                "Cannot materialize required stop.end_id: no end_id or tokenizer eos_token_id available"
            )

        pad_id = getattr(sampling_params, "pad_id", None)
        if pad_id is None:
            pad_id = self._default_pad_id
        if pad_id is None and self._tokenizer is not None:
            hf_tok = getattr(self._tokenizer, "tokenizer", None) or self._tokenizer
            tok_pad = getattr(hf_tok, "pad_token_id", None)
            if isinstance(tok_pad, int) and not isinstance(tok_pad, bool):
                pad_id = int(tok_pad)
        if pad_id is None and self._caps.capabilities.HasField("model"):
            if self._caps.capabilities.model.HasField("pad_token_id"):
                pad_id = int(self._caps.capabilities.model.pad_token_id)
        if pad_id is None:
            pad_id = end_id
        return int(end_id), int(pad_id)

    async def map_request(
        self,
        *,
        handle: int = 0,
        request_id: str = "",
        prompt_token_ids: Sequence[int],
        encoder_input_tokens: Sequence[int] | None = None,
        sampling_params: Any | None = None,
        streaming: bool = False,
        lora_request: Any | None = None,
        disaggregated_params: Any | None = None,
        multimodal_input: Mapping[str, Any] | None = None,
        cache_salt: str | None = None,
        kv_cache_retention_config: Any | None = None,
        kv_hints: Any | None = None,
        conversation_params: Any | None = None,
        scheduling_params: Any | None = None,
        priority: float | None = None,
        queue_age_us: int | None = None,
        trace_headers: Mapping[str, str] | None = None,
        logit_bias: Mapping[Any, Any] | None = None,
        logits_processor_names: Sequence[str] | None = None,
        reasoning_parser: str | None = None,
        tokenizer: Any | None = None,
        prompt_adapter_request: Any | None = None,
        return_expanded_prompt: bool = False,
        return_time_breakdown: bool = False,
        return_decoding_stats: bool = False,
        extra_handoff_attributes: str | None = None,
        validate: bool = True,
        max_request_bytes: int = 0,
    ) -> MappedRequest:
        """Build and validate a complete serve_engine.v1.Request covering all 19 top-level fields."""
        # NF-66: deprecated prompt_adapter_request rejected up front.
        if prompt_adapter_request is not None:
            raise ValueError("prompt_adapter_request is deprecated and not supported")

        tok = tokenizer if tokenizer is not None else self._tokenizer
        sp = sampling_params

        # Reject arbitrary Python callable logits_processor (NF-10)
        raw_lp = getattr(sp, "logits_processor", None) if sp is not None else None
        if raw_lp is not None:
            if isinstance(raw_lp, (list, tuple)) and not raw_lp:
                pass
            else:
                raise ValueError(
                    "Arbitrary Python callable logits_processor is not supported over protocol v1; "
                    "use thinking_budget or named registered logits_processors instead"
                )

        if not prompt_token_ids:
            raise ValueError("prompt_token_ids must be non-empty")

        # Apply optional left truncation if requested on SamplingParams
        prompt_ids = [int(t) for t in prompt_token_ids]
        trunc = getattr(sp, "truncate_prompt_tokens", None) if sp is not None else None
        if trunc is not None and trunc > 0 and len(prompt_ids) > trunc:
            prompt_ids = prompt_ids[-int(trunc) :]

        # Disagg phase & DisaggParams (REQ-05, REQ-70..73)
        transfer_backend = ""
        ctx_instance_id = ""
        if self._caps.capabilities.HasField("disagg"):
            transfer_backend = self._caps.capabilities.disagg.transfer_backend
            ctx_instance_id = self._caps.capabilities.disagg.instance_id
        phase, disagg_proto = disaggregated_params_to_proto(
            disaggregated_params,
            server_role=self._server_role,
            transfer_backend=transfer_backend,
            ctx_instance_id=ctx_instance_id,
            extra_handoff_attributes=extra_handoff_attributes,
        )

        # If generation_only has orig_elapsed_s, convert to queue_age_us (REQ-07) unless gen-first
        eff_queue_age_us = queue_age_us
        if (
            eff_queue_age_us is None
            and disaggregated_params is not None
            and phase == pb.common_pb2.PHASE_GENERATION_ONLY
        ):
            orig_elapsed_s = getattr(disaggregated_params, "orig_elapsed_s", None)
            if orig_elapsed_s is not None:
                is_gen_first = (
                    disagg_proto is not None
                    and disagg_proto.schedule_style == pb.common_pb2.SCHEDULE_STYLE_GENERATION_FIRST
                )
                if not is_gen_first:
                    if isinstance(orig_elapsed_s, bool) or not isinstance(
                        orig_elapsed_s, (int, float)
                    ):
                        raise ValueError(f"orig_elapsed_s must be a number, got {orig_elapsed_s!r}")
                    if not math.isfinite(orig_elapsed_s) or orig_elapsed_s < 0:
                        raise ValueError(
                            f"orig_elapsed_s must be finite >= 0, got {orig_elapsed_s!r}"
                        )
                    eff_queue_age_us = int(round(float(orig_elapsed_s) * 1_000_000))

        req = pb.request_pb2.Request(
            handle=int(handle),
            request_id=str(request_id)[:128],
            prompt_tokens=prompt_ids,
            phase=phase,
            streaming=bool(streaming),
        )
        if encoder_input_tokens:
            req.encoder_input_tokens.extend(int(t) for t in encoder_input_tokens)
        if eff_queue_age_us is not None:
            # Respect CAP-13 queue_age: only attach if engine supports it (or capabilities unset)
            if (
                not self._caps.capabilities.HasField("sched")
                or self._caps.capabilities.sched.queue_age
            ):
                req.queue_age_us = int(eff_queue_age_us)

        if disagg_proto is not None:
            req.disagg.CopyFrom(disagg_proto)

        # SamplingParams (REQ-20..35)
        self._fill_sampling(req, sp, logit_bias=logit_bias)

        # StopParams (REQ-40..46)
        stop_entries = self._fill_stop(req, sp, tok, phase=phase)

        # OutputOptions (REQ-47..51, REQ-56)
        self._fill_output(
            req,
            sp,
            return_expanded_prompt=return_expanded_prompt,
            return_time_breakdown=return_time_breakdown,
            return_decoding_stats=return_decoding_stats,
        )

        # ThinkingBudget (REQ-52)
        self._fill_thinking_budget(
            req, sp, tok, reasoning_parser=reasoning_parser or self._reasoning_parser
        )

        # Named logits_processors (REQ-53)
        if logits_processor_names:
            req.logits_processors.extend(str(name) for name in logits_processor_names)

        # GuidedDecoding (REQ-54)
        self._fill_guided(req, sp)

        # LoraRef (REQ-55)
        if lora_request is not None:
            self._fill_lora(req, lora_request)

        # SchedulingParams (REQ-60..65)
        self._fill_scheduling(
            req,
            priority=priority,
            scheduling_params=scheduling_params,
            conversation_params=conversation_params,
            phase=phase,
        )

        # KvParams (REQ-66..68)
        self._fill_kv(
            req,
            cache_salt=cache_salt,
            retention=kv_cache_retention_config,
            kv_hints=kv_hints,
        )

        # TraceContext (REQ-69)
        self._fill_trace(req, trace_headers)

        # MultimodalInput (REQ-10..17)
        keepalives: list[Any] = []
        if multimodal_input:
            keepalives = await self._fill_multimodal(req, multimodal_input, handle=handle)

        if validate:
            self._caps.validate_request(req, max_request_bytes=max_request_bytes)

        return MappedRequest(
            request=req,
            stop_sequence_entries=stop_entries,
            tensor_keepalives=keepalives,
        )

    def _fill_sampling(
        self, req: Any, sp: Any | None, *, logit_bias: Mapping[Any, Any] | None
    ) -> None:
        proto = req.sampling
        if sp is None:
            proto.num_sequences = 1
            proto.beam_width = 1
            if logit_bias:
                proto.logit_bias.extend(_materialize_logit_bias(logit_bias, None))
            return

        use_beam = bool(getattr(sp, "use_beam_search", False))
        n = int(getattr(sp, "n", 1) or 1)
        best_of_raw = getattr(sp, "best_of", None)
        best_of = int(best_of_raw) if best_of_raw is not None else n
        if best_of < n:
            raise ValueError(f"best_of ({best_of}) must be >= n ({n})")

        if use_beam:
            beam_w = best_of
            proto.num_sequences = 1
            proto.beam_width = beam_w
            if n != beam_w:
                proto.num_return_beams = n
            bwa = getattr(sp, "beam_width_array", None)
            if bwa:
                proto.beam_width_array.extend(int(x) for x in bwa)
        else:
            proto.num_sequences = best_of
            proto.beam_width = 1

        # Materialize sampling scalars: respect _request_provided_fields if set, else send non-None
        provided = getattr(sp, "_request_provided_fields", None)

        def _should_send(name: str) -> bool:
            val = getattr(sp, name, None)
            if val is None:
                return False
            if provided is not None:
                return name in provided
            return True

        float_map = (
            ("temperature", "temperature"),
            ("top_p", "top_p"),
            ("top_p_decay", "top_p_decay"),
            ("top_p_min", "top_p_min"),
            ("min_p", "min_p"),
            ("repetition_penalty", "repetition_penalty"),
            ("presence_penalty", "presence_penalty"),
            ("frequency_penalty", "frequency_penalty"),
            ("length_penalty", "length_penalty"),
            ("beam_search_diversity_rate", "beam_search_diversity_rate"),
        )
        for attr, pfield in float_map:
            if _should_send(attr):
                val = getattr(sp, attr)
                if isinstance(val, bool) or not math.isfinite(float(val)):
                    raise ValueError(f"sampling.{pfield} must be a finite float, got {val!r}")
                setattr(proto, pfield, float(val))

        int_map = (
            ("top_k", "top_k"),
            ("top_p_reset_ids", "top_p_reset_ids"),
            ("seed", "seed"),
            ("prompt_ignore_length", "prompt_ignore_length"),
            ("no_repeat_ngram_size", "no_repeat_ngram_size"),
            ("early_stopping", "early_stopping"),
        )
        for attr, pfield in int_map:
            if _should_send(attr):
                val = getattr(sp, attr)
                if isinstance(val, bool) or not isinstance(val, int):
                    raise ValueError(f"sampling.{pfield} must be an int, got {val!r}")
                if pfield == "prompt_ignore_length" and val == 0 and provided is None:
                    continue
                setattr(proto, pfield, int(val))

        # Sparse logit_bias (HTTP dict and/or dense embedding_bias tensor)
        emb_bias = getattr(sp, "embedding_bias", None)
        biases = _materialize_logit_bias(logit_bias, emb_bias)
        if biases:
            proto.logit_bias.extend(biases)

        # Logprobs mode: only emit when logprobs or prompt_logprobs are actually requested,
        # and respect engine CAP-06 modes (omit default RAW if engine only declares PROCESSED
        # and caller did not explicitly request logprobs_mode).
        lp_requested = (
            getattr(sp, "logprobs", None) is not None
            or getattr(sp, "prompt_logprobs", None) is not None
        )
        lp_mode = getattr(sp, "logprobs_mode", None)
        if lp_requested and lp_mode is not None:
            mode_str = str(getattr(lp_mode, "value", lp_mode)).lower()
            proto_mode = _LOGPROBS_MODE_TO_PROTO.get(
                mode_str, pb.request_pb2.LOGPROBS_MODE_UNSPECIFIED
            )
            if proto_mode != pb.request_pb2.LOGPROBS_MODE_UNSPECIFIED:
                cap_modes = (
                    list(self._caps.capabilities.logprobs.modes)
                    if self._caps.capabilities.HasField("logprobs")
                    else []
                )
                explicit_lp_mode = provided is not None and "logprobs_mode" in provided
                if not cap_modes or proto_mode in cap_modes or explicit_lp_mode:
                    proto.logprobs_mode = proto_mode

    def _fill_stop(
        self,
        req: Any,
        sp: Any | None,
        tokenizer: Any,
        *,
        phase: int,
    ) -> list[tuple[int | str, tuple[int, ...]]]:
        end_id, pad_id = self._resolve_end_and_pad_id(sp)
        stop_proto = req.stop
        stop_proto.end_id = end_id
        stop_proto.pad_id = pad_id

        if sp is None:
            return []

        max_tokens = getattr(sp, "max_tokens", None)
        # Native TRT-LLM behavior (llmapi/llm.py:872-876 / 11-26 brief-confirm §8):
        # ctx leg runs with max_tokens=1 unless engine handles it differently.
        if phase == pb.common_pb2.PHASE_CONTEXT_ONLY:
            stop_proto.max_tokens = 1
        elif max_tokens is not None:
            if int(max_tokens) < 1:
                raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
            stop_proto.max_tokens = int(max_tokens)

        min_tokens = getattr(sp, "min_tokens", None)
        if min_tokens is not None and int(min_tokens) > 0:
            stop_proto.min_tokens = int(min_tokens)

        ignore_eos = bool(getattr(sp, "ignore_eos", False))
        stop_proto.ignore_eos = ignore_eos

        # Q-12 orthogonal rule: ignore_eos only suppresses end_id on the wire;
        # native TRT-LLM also clears stop sequences when ignore_eos=True, so the
        # frontend omits stop.sequences when ignore_eos=True.
        stop_entries: list[tuple[int | str, tuple[int, ...]]] = []
        if not ignore_eos:
            stop_token_ids = getattr(sp, "stop_token_ids", None)
            stop_strs = getattr(sp, "stop", None)
            extra_eos = [x for x in self._extra_eos_token_ids if x != end_id]
            stop_entries = tokenize_stop_sequences(
                tokenizer,
                stop_token_ids=stop_token_ids,
                stop_strings=stop_strs,
                extra_eos_ids=extra_eos,
            )
            for _label, seq in stop_entries:
                stop_proto.sequences.append(pb.common_pb2.TokenSeq(tokens=list(seq)))

        # Bad sequences (REQ-46)
        bad_token_ids = getattr(sp, "bad_token_ids", None)
        bad_strs = getattr(sp, "bad", None)
        if bad_token_ids or bad_strs:
            bad_entries = tokenize_stop_sequences(
                tokenizer,
                stop_token_ids=bad_token_ids,
                stop_strings=bad_strs,
            )
            for _label, seq in bad_entries:
                stop_proto.bad_sequences.append(pb.common_pb2.TokenSeq(tokens=list(seq)))

        return stop_entries

    def _fill_output(
        self,
        req: Any,
        sp: Any | None,
        *,
        return_expanded_prompt: bool,
        return_time_breakdown: bool,
        return_decoding_stats: bool,
    ) -> None:
        if sp is None and not (
            return_expanded_prompt or return_time_breakdown or return_decoding_stats
        ):
            return
        out = pb.request_pb2.OutputOptions()
        any_set = False

        if sp is not None:
            lp = getattr(sp, "logprobs", None)
            if lp is not None:
                if int(lp) < 0:
                    raise ValueError(f"logprobs must be >= 0, got {lp}")
                out.logprobs = int(lp)
                # Respect CAP-06 rank capability if false
                if (
                    self._caps.capabilities.HasField("logprobs")
                    and not self._caps.capabilities.logprobs.rank
                ):
                    out.logprob_rank = False
                any_set = True

            plp = getattr(sp, "prompt_logprobs", None)
            if plp is not None:
                if int(plp) < 0:
                    raise ValueError(f"prompt_logprobs must be >= 0, got {plp}")
                out.prompt_logprobs = int(plp)
                any_set = True

            ret_ctx = bool(getattr(sp, "return_context_logits", False))
            ret_gen = bool(getattr(sp, "return_generation_logits", False))
            ret_enc = bool(getattr(sp, "return_encoder_output", False))
            ret_re = bool(getattr(sp, "return_routed_experts", False))
            add_outputs = list(getattr(sp, "additional_model_outputs", None) or ())
            if ret_ctx or ret_gen or ret_enc or ret_re or add_outputs:
                tr = out.tensors
                tr.context_logits = ret_ctx
                tr.generation_logits = ret_gen
                tr.encoder_output = ret_enc
                tr.routed_experts = ret_re
                if add_outputs:
                    ctx_names = set()
                    gen_names = set()
                    if self._caps.capabilities.HasField("outputs"):
                        for spec in self._caps.capabilities.outputs.additional_names:
                            if spec.axis == pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_CONTEXT:
                                ctx_names.add(spec.name)
                            elif spec.axis == pb.capabilities_pb2.ADDITIONAL_OUTPUT_AXIS_GENERATION:
                                gen_names.add(spec.name)
                    for name in add_outputs:
                        if name in ctx_names:
                            tr.additional_context.append(name)
                        elif name in gen_names:
                            tr.additional_generation.append(name)
                        else:
                            # Put in generation by default; CapabilityCache will reject if unregistered
                            tr.additional_generation.append(name)
                any_set = True

            ret_perf = bool(getattr(sp, "return_perf_metrics", False))
            if ret_perf or return_time_breakdown or return_decoding_stats:
                out.metrics.perf = ret_perf
                out.metrics.time_breakdown = bool(return_time_breakdown)
                out.metrics.decoding_stats = bool(return_decoding_stats)
                any_set = True

        if return_expanded_prompt:
            out.return_expanded_prompt = True
            any_set = True

        if any_set:
            req.output.CopyFrom(out)

    def _fill_thinking_budget(
        self,
        req: Any,
        sp: Any | None,
        tokenizer: Any,
        *,
        reasoning_parser: str | None,
    ) -> None:
        if sp is None:
            return
        budget = getattr(sp, "thinking_token_budget", None)
        if budget is None or budget == -1:
            return
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
            raise ValueError(f"thinking_token_budget must be a non-negative int, got {budget!r}")

        # Allow explicit boundary token overrides on sampling_params or resolve via reasoning parser
        start_ids = getattr(sp, "_thinking_start_token_ids", None)
        end_ids = getattr(sp, "_thinking_end_token_ids", None)
        if start_ids is None or end_ids is None:
            if not reasoning_parser:
                raise ValueError("thinking_token_budget requires a configured reasoning_parser")
            if tokenizer is None:
                raise ValueError("thinking_token_budget requires a tokenizer")
            from tensorrt_llm.llmapi.reasoning_parser import ReasoningParserFactory
            from tensorrt_llm.llmapi.thinking_budget import (
                _encode_token_ids,
                _get_reasoning_boundary,
            )

            parser = ReasoningParserFactory.create_reasoning_parser(reasoning_parser, None)
            start_ids = list(_encode_token_ids(tokenizer, _get_reasoning_boundary(parser, "start")))
            end_ids = list(_encode_token_ids(tokenizer, _get_reasoning_boundary(parser, "end")))
        if not start_ids or not end_ids:
            raise ValueError("thinking_budget start_tokens and end_tokens must be non-empty")
        req.thinking_budget.CopyFrom(
            pb.request_pb2.ThinkingBudget(
                budget=int(budget),
                start_tokens=[int(t) for t in start_ids],
                end_tokens=[int(t) for t in end_ids],
            )
        )

    def _fill_guided(self, req: Any, sp: Any | None) -> None:
        if sp is None:
            return
        gp = getattr(sp, "guided_decoding", None)
        if gp is None:
            return
        chosen: list[tuple[str, Any]] = []
        for attr in (
            "json",
            "json_schema",
            "json_object",
            "regex",
            "grammar",
            "ebnf_grammar",
            "structural_tag",
            "choice",
        ):
            val = getattr(gp, attr, None)
            if val is not None and val is not False:
                chosen.append((attr, val))
        if not chosen:
            return
        if len(chosen) > 1:
            raise ValueError(
                f"Only one guided_decoding kind may be set, got {[c[0] for c in chosen]}"
            )
        kind_name, val = chosen[0]
        if kind_name in ("json", "json_schema"):
            if not isinstance(val, str):
                schema = val.model_json_schema() if hasattr(val, "model_json_schema") else val
                val = json.dumps(schema, sort_keys=True, separators=(",", ":"))
            req.guided.json_schema = val
        elif kind_name == "json_object":
            req.guided.json_object = True
        elif kind_name == "regex":
            req.guided.regex = str(val)
        elif kind_name in ("grammar", "ebnf_grammar"):
            req.guided.ebnf_grammar = str(val)
        elif kind_name == "structural_tag":
            req.guided.structural_tag = str(val)
        elif kind_name == "choice":
            req.guided.choice.choices.extend(str(c) for c in val)

    def _fill_lora(self, req: Any, lora_request: Any) -> None:
        adapter_id = getattr(lora_request, "lora_int_id", None)
        if adapter_id is None:
            adapter_id = getattr(lora_request, "adapter_id", None)
        if isinstance(adapter_id, bool) or not isinstance(adapter_id, int) or adapter_id < 0:
            raise ValueError(
                f"lora_request.lora_int_id must be a non-negative int, got {adapter_id!r}"
            )
        name = str(
            getattr(lora_request, "lora_name", None) or getattr(lora_request, "name", "") or ""
        )
        path = getattr(lora_request, "lora_path", None) or getattr(lora_request, "path", None)
        src = str(getattr(lora_request, "lora_ckpt_source", None) or "").lower()
        fmt = _LORA_FORMAT_TO_PROTO.get(src, pb.common_pb2.LORA_FORMAT_UNSPECIFIED)
        ref = pb.request_pb2.LoraRef(adapter_id=int(adapter_id), name=name, format=fmt)
        if path:
            ref.path = str(path)
        req.lora.CopyFrom(ref)

    def _fill_scheduling(
        self,
        req: Any,
        *,
        priority: float | None,
        scheduling_params: Any | None,
        conversation_params: Any | None,
        phase: int,
    ) -> None:
        sched = pb.request_pb2.SchedulingParams()
        any_set = False

        if priority is not None:
            if isinstance(priority, bool) or not isinstance(priority, (int, float)):
                raise ValueError(f"priority must be a float in [0, 1], got {priority!r}")
            fprio = float(priority)
            if not math.isfinite(fprio) or not (0.0 <= fprio <= 1.0):
                raise ValueError(f"priority must be finite in [0, 1], got {priority!r}")
            sched.priority = fprio
            any_set = True

        if scheduling_params is not None:
            dp_rank = getattr(scheduling_params, "attention_dp_rank", None)
            if dp_rank is not None:
                if int(dp_rank) < 0:
                    raise ValueError(f"attention_dp_rank must be >= 0, got {dp_rank}")
                sched.attention_dp_rank = int(dp_rank)
                any_set = True
            dp_relax = getattr(scheduling_params, "attention_dp_relax", None)
            if dp_relax is False or (dp_relax is not None and dp_rank is not None):
                sched.attention_dp_relax = bool(dp_relax)
                any_set = True
            hierarchy = getattr(scheduling_params, "agent_hierarchy", None)
            if hierarchy:
                for agent_type, node_id in hierarchy:
                    sched.agent_hierarchy.append(
                        pb.request_pb2.AgentHierarchyNode(
                            agent_type=str(agent_type), node_id=int(node_id)
                        )
                    )
                any_set = True
            affinity = getattr(scheduling_params, "subagent_affinity_id", None)
            if affinity is not None and phase != pb.common_pb2.PHASE_GENERATION_ONLY:
                sched.subagent_affinity_id = str(affinity)
                any_set = True

        if conversation_params is not None:
            cid = getattr(conversation_params, "conversation_id", None)
            if isinstance(conversation_params, str):
                cid = conversation_params
            if cid:
                # Only attach if engine supports conversation_id (routing hint)
                if (
                    not self._caps.capabilities.HasField("sched")
                    or self._caps.capabilities.sched.conversation_id
                ):
                    sched.conversation_id = str(cid)
                    any_set = True

        if any_set:
            req.sched.CopyFrom(sched)

    def _fill_kv(
        self,
        req: Any,
        *,
        cache_salt: str | None,
        retention: Any | None,
        kv_hints: Any | None,
    ) -> None:
        kv = pb.request_pb2.KvParams()
        any_set = False

        if cache_salt is not None:
            s = str(cache_salt)
            if len(s.encode("utf-8")) > 256:
                raise ValueError("cache_salt must be <= 256 UTF-8 bytes")
            kv.cache_salt = s
            any_set = True

        if retention is not None:
            ret_proto = self._map_kv_retention(retention)
            kv.retention.CopyFrom(ret_proto)
            any_set = True

        if kv_hints is not None:
            hints_proto = self._map_kv_hints(kv_hints)
            if hints_proto is not None:
                kv.hints.CopyFrom(hints_proto)
                any_set = True

        if any_set:
            req.kv.CopyFrom(kv)

    def _map_kv_retention(self, retention: Any) -> Any:
        decode_prio = getattr(retention, "decode_retention_priority", None)
        if decode_prio is None:
            decode_prio = getattr(retention, "decode_priority", 35)
        decode_dur = getattr(retention, "decode_duration_ms", None)
        mode_raw = getattr(retention, "transfer_mode", None)
        mode_str = str(getattr(mode_raw, "name", mode_raw or "dram")).lower()
        tmode = _KV_TRANSFER_MODE_TO_PROTO.get(mode_str, pb.request_pb2.KV_TRANSFER_MODE_DRAM)
        ret = pb.request_pb2.KvRetention(
            decode_priority=int(decode_prio),
            transfer_mode=tmode,
        )
        if decode_dur is not None:
            ret.decode_duration_ms = int(decode_dur)
        directory = getattr(retention, "directory", None)
        if directory:
            ret.directory = str(directory)
        ranges = getattr(retention, "token_range_retention_configs", None)
        if ranges is None:
            ranges = getattr(retention, "ranges", ())
        for r in ranges or ():
            r_start = int(getattr(r, "token_start", 0))
            r_end = getattr(r, "token_end", None)
            r_prio = int(getattr(r, "priority", 35))
            r_dur = getattr(r, "duration_ms", None)
            tr = pb.request_pb2.TokenRangeRetention(token_start=r_start, priority=r_prio)
            if r_end is not None:
                tr.token_end = int(r_end)
            if r_dur is not None:
                tr.duration_ms = int(r_dur)
            ret.ranges.append(tr)
        return ret

    def _map_kv_hints(self, kv_hints: Any) -> Any:
        """Convert KvHintsEnvelope (Pydantic/dict) to request_pb2.KvHints with version & size admission."""
        if hasattr(kv_hints, "model_dump"):
            data = kv_hints.model_dump(mode="json")
        elif isinstance(kv_hints, Mapping):
            data = dict(kv_hints)
        else:
            raise ValueError(
                f"kv_hints must be a mapping or Pydantic model, got {type(kv_hints).__name__}"
            )

        allowed_versions = KV_HINTS_SUPPORTED_VERSIONS_DEFAULT
        max_bytes = KV_HINTS_MAX_BYTES_DEFAULT
        if self._caps.capabilities.HasField("kv") and self._caps.capabilities.kv.HasField("hints"):
            hc = self._caps.capabilities.kv.hints
            if hc.versions:
                allowed_versions = frozenset(hc.versions)
            if hc.max_bytes > 0:
                max_bytes = int(hc.max_bytes)

        version = str(data.get("protocol_version", ""))
        if version not in allowed_versions:
            raise ValueError(
                f"kv_hints.protocol_version={version!r} is not supported (allowed: {sorted(allowed_versions)})"
            )

        raw_size = len(_canonical_json_bytes(data))
        if raw_size > max_bytes:
            raise ValueError(
                f"kv_hints serialized size {raw_size} exceeds maximum {max_bytes} bytes"
            )

        known_top = {"protocol_version", "message_id", "actions"}
        extra_top = {k: v for k, v in data.items() if k not in known_top}
        hints_proto = pb.request_pb2.KvHints(
            protocol_version=version,
            message_id=str(data.get("message_id", "")),
        )
        if extra_top:
            hints_proto.unknown_fields = _canonical_json_bytes(extra_top)

        known_action = {"action_id", "action_type", "action_version", "payload"}
        for act in data.get("actions") or ():
            if not isinstance(act, Mapping):
                raise ValueError("kv_hints.actions entries must be objects")
            extra_act = {k: v for k, v in act.items() if k not in known_action}
            ap = pb.request_pb2.KvHintAction(
                action_id=str(act.get("action_id", "")),
                action_type=str(act.get("action_type", "")),
                action_version=str(act.get("action_version", "")),
                payload=_canonical_json_bytes(act.get("payload", {})),
            )
            if extra_act:
                ap.unknown_fields = _canonical_json_bytes(extra_act)
            hints_proto.actions.append(ap)

        if hints_proto.ByteSize() > max_bytes:
            raise ValueError(
                f"kv_hints proto size {hints_proto.ByteSize()} exceeds maximum {max_bytes} bytes"
            )
        return hints_proto

    def _fill_trace(self, req: Any, trace_headers: Mapping[str, str] | None) -> None:
        if not trace_headers:
            return
        tp = trace_headers.get("traceparent", "")
        ts = trace_headers.get("tracestate", "")
        if isinstance(tp, str) and tp and tp.isascii() and tp.isprintable():
            req.trace.traceparent = tp
            if isinstance(ts, str) and ts and ts.isascii() and ts.isprintable():
                req.trace.tracestate = ts

    async def _fill_multimodal(
        self, req: Any, mm_in: Mapping[str, Any], *, handle: int = 0
    ) -> list[Any]:
        """Populate Request.mm in either MEDIA or PREPROCESSED mode (REQ-10..17 + CAP-20)."""
        keepalives: list[Any] = []
        mode_raw = mm_in.get("mode")
        if mode_raw is None:
            if (
                mm_in.get("items")
                or mm_in.get("model_inputs")
                or mm_in.get("embeddings")
                or mm_in.get("multi_modal_embeddings")
            ):
                mode = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
            elif mm_in.get("media") or mm_in.get("multi_modal_data"):
                mode = pb.request_pb2.MULTIMODAL_MODE_MEDIA
            else:
                return keepalives
        elif isinstance(mode_raw, str):
            low = mode_raw.lower()
            if low == "media":
                mode = pb.request_pb2.MULTIMODAL_MODE_MEDIA
            elif low == "preprocessed":
                mode = pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED
            else:
                mode = pb.request_pb2.MULTIMODAL_MODE_NONE
        else:
            mode = int(mode_raw)

        if mode == pb.request_pb2.MULTIMODAL_MODE_NONE:
            return keepalives

        mm_proto = pb.request_pb2.MultimodalInput(mode=mode)

        # CAP-17 tensor delivery preferences for large uploads
        supported_deliv: list[int] = []
        max_inline = 0
        if self._caps.capabilities.HasField("tensor"):
            supported_deliv = list(self._caps.capabilities.tensor.deliveries)
            max_inline = int(self._caps.capabilities.tensor.max_inline_bytes)

        # CAP-20 controlled extensions: io_options ("mm.io") & processor_options ("mm.processor")
        io_opts = mm_in.get("io_options") or mm_in.get("media_io_kwargs")
        if io_opts:
            flat_io: dict[str, Any] = {}
            for k, v in io_opts.items():
                if isinstance(v, Mapping):
                    for sub_k, sub_v in v.items():
                        flat_io[f"{k}.{sub_k}"] = sub_v
                else:
                    flat_io[str(k)] = v
            mm_proto.io_options.CopyFrom(wire_codec.dict_to_typed_extension("mm.io", flat_io))

        proc_opts = mm_in.get("processor_options") or mm_in.get("mm_processor_kwargs")
        if proc_opts and mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA:
            mm_proto.processor_options.CopyFrom(
                wire_codec.dict_to_typed_extension("mm.processor", dict(proc_opts))
            )

        if mode == pb.request_pb2.MULTIMODAL_MODE_MEDIA:
            media_list = mm_in.get("media")
            if media_list is None and mm_in.get("multi_modal_data"):
                media_list = self._expand_multi_modal_data_to_media_list(mm_in)
            for idx, item in enumerate(media_list or ()):
                mi = await self._build_media_item(
                    item, default_placeholder_index=idx, max_inline=max_inline
                )
                mm_proto.media.append(mi)

        elif mode == pb.request_pb2.MULTIMODAL_MODE_PREPROCESSED:
            for item in mm_in.get("items") or ():
                m_item = pb.request_pb2.MultimodalItem(
                    hash=bytes(item["hash"]) if item.get("hash") else b"",
                    position=int(item.get("position", 0)),
                    length=int(item.get("length", 0)),
                    run_positions=[int(x) for x in item.get("run_positions") or ()],
                    run_lengths=[int(x) for x in item.get("run_lengths") or ()],
                )
                if item.get("uuid") is not None:
                    m_item.uuid = str(item["uuid"])
                mm_proto.items.append(m_item)

            for path_key, val in (mm_in.get("model_inputs") or {}).items():
                mi_proto = pb.request_pb2.ModelInput(path=str(path_key))
                if (
                    isinstance(val, (list, tuple))
                    and val
                    and all(isinstance(x, int) and not isinstance(x, bool) for x in val)
                ):
                    mi_proto.i64_list.values.extend(int(x) for x in val)
                elif (
                    isinstance(val, (list, tuple))
                    and val
                    and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val)
                ):
                    mi_proto.f64_list.values.extend(float(x) for x in val)
                else:
                    ref, ka = await self._make_input_tensor_ref(
                        val, supported_deliv=supported_deliv, max_inline=max_inline, handle=handle
                    )
                    if ka is not None:
                        keepalives.append(ka)
                    mi_proto.tensor.CopyFrom(ref)
                mm_proto.model_inputs.append(mi_proto)

            raw_embeddings = mm_in.get("embeddings")
            if raw_embeddings is None and mm_in.get("multi_modal_embeddings") is not None:
                mme = mm_in["multi_modal_embeddings"]
                if isinstance(mme, Mapping):
                    flat_embs: list[Any] = []
                    for _mod, items in mme.items():
                        if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
                            flat_embs.extend(items)
                        else:
                            flat_embs.append(items)
                    raw_embeddings = flat_embs
                elif isinstance(mme, Sequence) and not isinstance(mme, (str, bytes)):
                    raw_embeddings = list(mme)
                else:
                    raw_embeddings = [mme]

            for idx, emb in enumerate(raw_embeddings or ()):
                if isinstance(emb, Mapping):
                    item_index = int(emb.get("item_index", idx))
                    tensor_val = emb["tensor"]
                else:
                    item_index = idx
                    tensor_val = emb
                ref, ka = await self._make_input_tensor_ref(
                    tensor_val,
                    supported_deliv=supported_deliv,
                    max_inline=max_inline,
                    handle=handle,
                )
                if ka is not None:
                    keepalives.append(ka)
                mm_proto.embeddings.append(
                    pb.request_pb2.PrecomputedEmbedding(item_index=item_index, tensor=ref)
                )

            meta = mm_in.get("item_metadata")
            if meta is not None:
                im_proto = pb.request_pb2.MultimodalItemMetadata()
                for ref_item in meta.get("item_refs") or ():
                    if isinstance(ref_item, Mapping):
                        im_proto.item_refs.append(
                            pb.request_pb2.MultimodalItemRef(
                                modality=str(ref_item["modality"]),
                                index=int(ref_item["index"]),
                            )
                        )
                    else:
                        im_proto.item_refs.append(
                            pb.request_pb2.MultimodalItemRef(
                                modality=str(ref_item[0]), index=int(ref_item[1])
                            )
                        )
                if meta.get("encoder_token_lengths") is not None:
                    im_proto.encoder_token_lengths.values.extend(
                        int(x) for x in meta["encoder_token_lengths"]
                    )
                if meta.get("output_embedding_lengths") is not None:
                    im_proto.output_embedding_lengths.values.extend(
                        int(x) for x in meta["output_embedding_lengths"]
                    )
                for part in meta.get("partitions") or ():
                    p_proto = pb.request_pb2.MultimodalPartition(
                        modality=str(part["modality"]),
                        field=str(part["field"]),
                        item_lengths=[int(x) for x in part.get("item_lengths") or ()],
                    )
                    if part.get("item_axis") is not None:
                        p_proto.item_axis = int(part["item_axis"])
                    im_proto.partitions.append(p_proto)
                mm_proto.item_metadata.CopyFrom(im_proto)

        req.mm.CopyFrom(mm_proto)
        return keepalives

    async def _make_input_tensor_ref(
        self,
        tensor: Any,
        *,
        supported_deliv: list[int],
        max_inline: int,
        handle: int = 0,
    ) -> tuple[Any, Any | None]:
        if isinstance(tensor, pb.common_pb2.TensorRef):
            return tensor, None
        client = self._blob_client if self._blob_client is not None else BlobClient(None)
        return await client.make_tensor_ref(
            tensor,
            supported_deliveries=supported_deliv,
            max_inline_bytes=max_inline,
            prefer_shm=self._prefer_shm,
            allow_cuda_ipc=self._allow_cuda_ipc,
            handle=handle,
        )

    def _expand_multi_modal_data_to_media_list(
        self, mm_in: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        data = mm_in.get("multi_modal_data") or {}
        uuids = mm_in.get("multi_modal_uuids") or {}
        order = mm_in.get("mm_item_order")
        pairs: list[tuple[str, int]] = []
        if order:
            pairs = [(str(e["modality"]), int(e["index"])) for e in order]
        else:
            for mod, items in data.items():
                for i in range(len(items)):
                    pairs.append((str(mod), i))
        out: list[dict[str, Any]] = []
        for placeholder_idx, (mod, i) in enumerate(pairs):
            val = data[mod][i]
            mod_uuids = uuids.get(mod)
            uid = None
            if (
                isinstance(mod_uuids, Sequence)
                and not isinstance(mod_uuids, str)
                and i < len(mod_uuids)
            ):
                uid = mod_uuids[i]
            entry: dict[str, Any] = {
                "modality": mod,
                "placeholder_index": placeholder_idx,
            }
            if uid is not None:
                entry["uuid"] = uid
            if isinstance(val, (bytes, bytearray, memoryview)):
                entry["data"] = bytes(val)
            elif isinstance(val, str):
                entry["url"] = val
            else:
                raise ValueError(f"Unsupported media item type for {mod}: {type(val).__name__}")
            out.append(entry)
        return out

    async def _build_media_item(
        self,
        item: Mapping[str, Any],
        *,
        default_placeholder_index: int,
        max_inline: int,
    ) -> Any:
        mod_raw = item.get("modality", "image")
        if isinstance(mod_raw, str):
            mod_enum = _MODALITY_TO_PROTO.get(mod_raw.lower(), pb.common_pb2.MODALITY_UNSPECIFIED)
        else:
            mod_enum = int(mod_raw)
        if mod_enum == pb.common_pb2.MODALITY_UNSPECIFIED:
            raise ValueError(f"Unsupported media modality: {mod_raw!r}")

        mi = pb.request_pb2.MediaItem(
            modality=mod_enum,
            mime_type=str(item.get("mime_type", "")),
            placeholder_index=int(item.get("placeholder_index", default_placeholder_index)),
        )
        if item.get("uuid") is not None:
            mi.uuid = str(item["uuid"])

        if item.get("blob") is not None:
            mi.blob.CopyFrom(item["blob"])
            return mi

        if item.get("data") is not None:
            raw = bytes(item["data"])
            if max_inline > 0 and len(raw) > max_inline and self._blob_client is not None:
                loc = await self._blob_client.upload_blob(raw)
                mi.blob.CopyFrom(loc)
            else:
                mi.data = raw
            return mi

        url = item.get("url")
        if not isinstance(url, str) or not url:
            raise ValueError("MediaItem requires one of url, data, or blob")
        parsed = urlparse(url)
        scheme = parsed.scheme.lower()
        if scheme == "data":
            # data:<mime>;base64,<b64> -> inline bytes or blob if supported, else keep url
            if ";base64," in url:
                header, b64_part = url.split(";base64,", 1)
                if not mi.mime_type and header.startswith("data:"):
                    mi.mime_type = header[5:]
                raw = base64.b64decode(b64_part)
                if max_inline > 0 and len(raw) > max_inline and self._blob_client is not None:
                    loc = await self._blob_client.upload_blob(raw)
                    mi.blob.CopyFrom(loc)
                else:
                    mi.data = raw
                return mi
            mi.url = url
            return mi
        if scheme in ("http", "https"):
            mi.url = url
            return mi
        if scheme in ("", "file"):
            # K31: Enforce TRTLLM_MEDIA_ALLOWED_LOCAL_PATH on the frontend and upload bytes
            # (inline or BlobService.UploadBlob) rather than forwarding local paths to the engine.
            if not mi.mime_type:
                guessed, _ = mimetypes.guess_type(parsed.path or url)
                if guessed:
                    mi.mime_type = guessed
            raw = _read_allowed_local_media_bytes(url)
            if max_inline > 0 and len(raw) > max_inline and self._blob_client is not None:
                loc = await self._blob_client.upload_blob(raw)
                mi.blob.CopyFrom(loc)
            else:
                mi.data = raw
            return mi
        raise ValueError(f"Unsupported media URL scheme: {scheme!r}")


_MAX_LOCAL_MEDIA_BYTES = 256 << 20


def _read_allowed_local_media_bytes(url: str) -> bytes:
    """Read a local media file strictly under TRTLLM_MEDIA_ALLOWED_LOCAL_PATH."""
    try:
        from tensorrt_llm.inputs.media_io import open_allowed_local_media

        fd = open_allowed_local_media(url)
    except ImportError:
        fd = _open_allowed_local_media_fallback(url)

    try:
        chunks: list[bytes] = []
        remaining = _MAX_LOCAL_MEDIA_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(remaining, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    except OSError as exc:
        raise ValueError(f"Local media file could not be read: {url!r}") from exc
    finally:
        os.close(fd)
    raw = b"".join(chunks)
    if len(raw) > _MAX_LOCAL_MEDIA_BYTES:
        raise ValueError(f"Local media file exceeds maximum allowed size: {url!r}")
    return raw


def _open_allowed_local_media_fallback(url: str) -> int:
    """Pure-stdlib equivalent of media_io.open_allowed_local_media for CPU-only environments."""
    refused = ValueError(
        "Local media paths are not accepted by this server. Send the media as "
        "an http(s) or base64 data URL, or start the server with "
        "TRTLLM_MEDIA_ALLOWED_LOCAL_PATH=<directory> to allow files under that directory."
    )
    allowed_root = os.environ.get("TRTLLM_MEDIA_ALLOWED_LOCAL_PATH", "")
    if not allowed_root:
        raise refused
    parsed = urlparse(url)
    if parsed.scheme == "file" and parsed.netloc not in ("", "localhost"):
        raise refused
    root = os.path.realpath(allowed_root)
    if not os.path.isdir(root):
        raise refused
    path_str = unquote(parsed.path) if parsed.scheme == "file" else url
    resolved = os.path.realpath(path_str)
    try:
        if os.path.commonpath([root, resolved]) != root:
            raise refused
    except ValueError as exc:
        raise refused from exc
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(resolved, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise refused from exc
        raise ValueError(f"Local media file could not be read: {url!r}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Local media path is not a regular file: {url!r}")
        if st.st_size > _MAX_LOCAL_MEDIA_BYTES:
            raise ValueError(f"Local media file exceeds maximum allowed size: {url!r}")
    except BaseException:
        os.close(fd)
        raise
    return fd
