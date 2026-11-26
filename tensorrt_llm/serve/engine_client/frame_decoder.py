# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Columnar Frame decoder, sequence state tracker, and continuation/fragment assembler."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb
from tensorrt_llm.contracts.serve_engine.v1 import wire_codec

from .blobs import BlobClient
from .errors import EngineProtocolError

__all__ = [
    "DecodedPromptLogprobs",
    "DecodedRow",
    "DecodedTimeBreakdown",
    "FrameDecoder",
    "SequenceAssemblyState",
    "TensorSegmentTracker",
    "decode_prompt_logprobs_proto",
    "finish_reason_to_str",
]

# FinishReason enum -> native CompletionOutput.finish_reason string (or None if unfinished/error)
_FINISH_TO_STR: dict[int, str | None] = {
    pb.common_pb2.FINISH_REASON_NOT_FINISHED: None,
    pb.common_pb2.FINISH_REASON_END_ID: "stop",
    pb.common_pb2.FINISH_REASON_STOP_SEQUENCE: "stop",
    pb.common_pb2.FINISH_REASON_LENGTH: "length",
    pb.common_pb2.FINISH_REASON_TIMED_OUT: "timeout",
    pb.common_pb2.FINISH_REASON_CANCELLED: "cancelled",
    pb.common_pb2.FINISH_REASON_ERROR: None,
    pb.common_pb2.FINISH_REASON_CONTEXT_DONE: "length",
}


def finish_reason_to_str(finish: int) -> str | None:
    """Map serve_engine.v1.FinishReason enum to native CompletionOutput finish_reason string."""
    return _FINISH_TO_STR.get(int(finish), None)


def _unpack_le(raw: bytes, fmt_char: str, count: int, name: str) -> list[Any]:
    return wire_codec._unpack_col(raw, fmt_char, count, name)


@dataclasses.dataclass
class DecodedPromptLogprobs:
    """Reassembled PromptLogprobs (from inline fragments or SHM/Blob payload_ref)."""

    start: int = 0
    ids: list[int] = dataclasses.field(default_factory=list)
    sampled: list[float] = dataclasses.field(default_factory=list)
    ranks: list[int] = dataclasses.field(default_factory=list)
    topk: list[list[tuple[int, float]]] = dataclasses.field(default_factory=list)
    complete: bool = False


@dataclasses.dataclass
class DecodedTimeBreakdown:
    """Reassembled TimeBreakdown across continuation rows (steps_offset / has_more)."""

    steps: list[Any] = dataclasses.field(default_factory=list)
    ctx_chunks: list[Any] = dataclasses.field(default_factory=list)
    ctx_gpu_forward_ms: float | None = None
    ctx_gpu_sample_ms: float | None = None
    complete: bool = False


def decode_prompt_logprobs_proto(plp: Any) -> DecodedPromptLogprobs:
    """Decode inline columnar bytes of output_pb2.PromptLogprobs into lists."""
    count = int(plp.count)
    start = int(plp.start)
    if count == 0:
        return DecodedPromptLogprobs(start=start, complete=not bool(plp.has_more))

    ids = _unpack_le(plp.ids, "i", count, "prompt_logprobs.ids")
    sampled = _unpack_le(plp.sampled, "f", count, "prompt_logprobs.sampled")
    ranks = _unpack_le(plp.rank, "I", count, "prompt_logprobs.rank") if plp.rank else [0] * count
    topk: list[list[tuple[int, float]]] = [[] for _ in range(count)]
    if plp.topk_offsets:
        offsets = _unpack_le(plp.topk_offsets, "I", count + 1, "prompt_logprobs.topk_offsets")
        if offsets[0] != 0:
            raise EngineProtocolError(f"prompt_logprobs.topk_offsets[0]={offsets[0]} != 0")
        for i in range(count):
            if offsets[i] > offsets[i + 1]:
                raise EngineProtocolError(f"prompt_logprobs.topk_offsets not monotonic at {i}")
        total = offsets[-1]
        c_ids = (
            _unpack_le(plp.topk_ids, "i", total, "prompt_logprobs.topk_ids") if total > 0 else []
        )
        c_lps = (
            _unpack_le(plp.topk_logprobs, "f", total, "prompt_logprobs.topk_logprobs")
            if total > 0
            else []
        )
        for i in range(count):
            c0, c1 = offsets[i], offsets[i + 1]
            topk[i] = [(c_ids[j], c_lps[j]) for j in range(c0, c1)]

    return DecodedPromptLogprobs(
        start=start,
        ids=ids,
        sampled=sampled,
        ranks=ranks,
        topk=topk,
        complete=not bool(plp.has_more),
    )


@dataclasses.dataclass
class TensorSegmentTracker:
    """Tracks streaming append-only segments for a single (handle, seq, kind, name)."""

    kind: int
    name: str
    base_ref: Any | None = None
    slices: list[tuple[int, int, Any]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class SequenceAssemblyState:
    """Per-(handle, seq) stateful token/beam/logprobs/fragment tracker."""

    handle: int
    seq: int
    token_ids: list[int] = dataclasses.field(default_factory=list)
    lp_sampled: list[float] = dataclasses.field(default_factory=list)
    lp_rank: list[int] = dataclasses.field(default_factory=list)
    lp_topk: list[list[tuple[int, float]]] = dataclasses.field(default_factory=list)
    cum_logprob: float | None = None
    decoding_iter: int = 0
    cached_tokens: int = 0
    finish: int = pb.common_pb2.FINISH_REASON_NOT_FINISHED
    stop_index: int = wire_codec.NO_STOP_INDEX
    # Reassembly buffers
    prompt_logprobs_buf: DecodedPromptLogprobs | None = None
    time_breakdown_buf: DecodedTimeBreakdown | None = None
    # Streaming tensor segments keyed by (kind, name)
    tensor_segments: dict[tuple[int, str], TensorSegmentTracker] = dataclasses.field(
        default_factory=dict
    )
    # Final delivered tensors keyed by (kind, name)
    final_tensors: dict[tuple[int, str], Any] = dataclasses.field(default_factory=dict)
    prompt_tensors: dict[tuple[int, str], Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class DecodedRow:
    """One decoded, stateful row ready for per-request delivery."""

    frame_seq: int
    iter_first: int
    iter_last: int
    handle: int
    seq: int
    # Incremental or replaced tokens for this row
    tokens: list[int]
    replace_from: int
    # Full sequence token ids after applying this row
    all_token_ids: list[int]
    finish: int
    row_flags: int
    stop_index: int
    cum_logprob: float | None
    decoding_iter: int
    cached_tokens: int
    # Per-token logprobs aligned with `tokens`
    lp_sampled: list[float] | None = None
    lp_rank: list[int] | None = None
    lp_topk: list[list[tuple[int, float]]] | None = None
    # Attachments (after continuation / payload_ref / tensor resolution)
    prompt_info: Any | None = None
    prompt_logprobs: DecodedPromptLogprobs | None = None
    final_info: Any | None = None
    time_breakdown: DecodedTimeBreakdown | None = None
    error: Any | None = None
    handoff: Any | None = None
    # Resolved tensors produced on this row: list of (kind, name, begin, end, tensor)
    tensors: list[tuple[int, str, int, int, Any]] = dataclasses.field(default_factory=list)

    @property
    def is_first_row(self) -> bool:
        return bool(self.row_flags & wire_codec.ROW_FLAG_FIRST_ROW)

    @property
    def is_seq_final(self) -> bool:
        return bool(self.row_flags & wire_codec.ROW_FLAG_SEQ_FINAL)

    @property
    def is_request_done(self) -> bool:
        return bool(self.row_flags & wire_codec.ROW_FLAG_REQUEST_DONE)


class FrameDecoder:
    """Stateful columnar Frame decoder for a single SessionClient.

    Decodes hot columns via wire_codec.decode_frame in bulk, applies per-(handle, seq)
    beam replace_from overwrite semantics, reassembles fragmented PromptLogprobs and
    TimeBreakdown continuations, and resolves INLINE / SHM / CUDA_IPC / BLOB_FETCH tensors.
    """

    def __init__(self, blob_client: BlobClient | None = None) -> None:
        self._blob_client = blob_client
        # (handle, seq) -> SequenceAssemblyState
        self._states: dict[tuple[int, int], SequenceAssemblyState] = {}

    def clear_handle(self, handle: int) -> None:
        """Drop state for all sequences of a finished handle."""
        keys = [k for k in self._states if k[0] == handle]
        for k in keys:
            self._states.pop(k, None)

    def clear_all(self) -> None:
        self._states.clear()

    def get_state(self, handle: int, seq: int = 0) -> SequenceAssemblyState | None:
        return self._states.get((handle, seq))

    def _get_or_create_state(self, handle: int, seq: int) -> SequenceAssemblyState:
        key = (handle, seq)
        st = self._states.get(key)
        if st is None:
            st = SequenceAssemblyState(handle=handle, seq=seq)
            self._states[key] = st
        return st

    async def decode(
        self,
        frame: Any,
        *,
        resolve_tensors: bool = True,
        unlink_shm: bool = False,
    ) -> list[DecodedRow]:
        """Decode all rows of an output_pb2.Frame in wire order."""
        try:
            raw_rows = wire_codec.decode_frame(frame)
        except ValueError as exc:
            raise EngineProtocolError(
                f"Invalid columnar Frame(seq={frame.frame_seq}): {exc}"
            ) from exc

        decoded_rows: list[DecodedRow] = []
        frame_seq = int(frame.frame_seq)
        iter_first = int(frame.iter_first)
        iter_last = int(frame.iter_last)

        for row in raw_rows:
            drow = await self._apply_row(
                row,
                frame_seq=frame_seq,
                iter_first=iter_first,
                iter_last=iter_last,
                resolve_tensors=resolve_tensors,
                unlink_shm=unlink_shm,
            )
            decoded_rows.append(drow)
            if drow.is_request_done:
                self.clear_handle(drow.handle)

        return decoded_rows

    async def _apply_row(
        self,
        row: wire_codec.FrameRow,
        *,
        frame_seq: int,
        iter_first: int,
        iter_last: int,
        resolve_tensors: bool,
        unlink_shm: bool,
    ) -> DecodedRow:
        st = self._get_or_create_state(row.handle, row.seq)

        # Apply token append or beam replace_from overwrite semantics
        if row.replace_from != wire_codec.NO_REPLACE_FROM:
            pos = int(row.replace_from)
            if pos > len(st.token_ids):
                # Allow replacing from current end if server emits sparse index, else clamp
                pos = len(st.token_ids)
            st.token_ids[pos:] = row.tokens
            if row.lp_sampled is not None:
                st.lp_sampled[pos:] = row.lp_sampled
            elif pos < len(st.lp_sampled):
                del st.lp_sampled[pos:]
            if row.lp_rank is not None:
                st.lp_rank[pos:] = row.lp_rank
            elif pos < len(st.lp_rank):
                del st.lp_rank[pos:]
            if row.lp_topk is not None:
                st.lp_topk[pos:] = row.lp_topk
            elif pos < len(st.lp_topk):
                del st.lp_topk[pos:]
        else:
            if row.tokens:
                st.token_ids.extend(row.tokens)
            if row.lp_sampled is not None:
                st.lp_sampled.extend(row.lp_sampled)
            if row.lp_rank is not None:
                st.lp_rank.extend(row.lp_rank)
            if row.lp_topk is not None:
                st.lp_topk.extend(row.lp_topk)

        if row.cum_logprob is not None and not math.isnan(row.cum_logprob):
            st.cum_logprob = row.cum_logprob
        if row.decoding_iter:
            st.decoding_iter = row.decoding_iter
        if row.cached_tokens:
            st.cached_tokens = row.cached_tokens
        if row.stop_index != wire_codec.NO_STOP_INDEX:
            st.stop_index = row.stop_index

        finish = int(row.finish)
        # Protocol common.proto rule: unknown FinishReason -> treat as terminal ERROR.
        valid_finishes = {
            pb.common_pb2.FINISH_REASON_NOT_FINISHED,
            pb.common_pb2.FINISH_REASON_END_ID,
            pb.common_pb2.FINISH_REASON_STOP_SEQUENCE,
            pb.common_pb2.FINISH_REASON_LENGTH,
            pb.common_pb2.FINISH_REASON_TIMED_OUT,
            pb.common_pb2.FINISH_REASON_CANCELLED,
            pb.common_pb2.FINISH_REASON_ERROR,
            pb.common_pb2.FINISH_REASON_CONTEXT_DONE,
        }
        row_flags = int(row.row_flags)
        synth_error = None
        if finish not in valid_finishes:
            synth_error = pb.common_pb2.ErrorInfo(
                code=pb.common_pb2.ERROR_CODE_INTERNAL,
                message=f"Unknown FinishReason={finish} received from engine",
            )
            finish = pb.common_pb2.FINISH_REASON_ERROR
            row_flags |= wire_codec.ROW_FLAG_SEQ_FINAL

        st.finish = finish

        prompt_info = None
        prompt_logprobs_done: DecodedPromptLogprobs | None = None
        final_info = None
        time_breakdown_done: DecodedTimeBreakdown | None = None
        error_info = synth_error
        handoff_msg = None
        resolved_tensors: list[tuple[int, str, int, int, Any]] = []

        extra = row.extra
        if extra is not None:
            # 1) PromptInfo & PromptLogprobs (including fragments & payload_ref)
            if extra.HasField("prompt_info"):
                prompt_info = extra.prompt_info
                if prompt_info.HasField("prompt_logprobs"):
                    prompt_logprobs_done = await self._apply_prompt_logprobs(
                        st, prompt_info.prompt_logprobs, unlink_shm=unlink_shm
                    )
                if resolve_tensors and prompt_info.tensors:
                    for out_tensor in prompt_info.tensors:
                        resolved = await self._resolve_output_tensor(
                            st, out_tensor, streaming_segment=False, unlink_shm=unlink_shm
                        )
                        if resolved is not None:
                            resolved_tensors.append(resolved)
                            st.prompt_tensors[(resolved[0], resolved[1])] = resolved[4]

            # 2) RowExtra.tensors[] (streaming append-only segments)
            if resolve_tensors and extra.tensors:
                for out_tensor in extra.tensors:
                    resolved = await self._resolve_output_tensor(
                        st, out_tensor, streaming_segment=True, unlink_shm=unlink_shm
                    )
                    if resolved is not None:
                        resolved_tensors.append(resolved)

            # 3) FinalInfo & TimeBreakdown (including continuation fragments)
            if extra.HasField("final_info"):
                final_info = extra.final_info
                if final_info.HasField("time_breakdown"):
                    time_breakdown_done = self._apply_time_breakdown(st, final_info.time_breakdown)
                if resolve_tensors and final_info.tensors:
                    for out_tensor in final_info.tensors:
                        resolved = await self._resolve_output_tensor(
                            st, out_tensor, streaming_segment=False, unlink_shm=unlink_shm
                        )
                        if resolved is not None:
                            resolved_tensors.append(resolved)
                            st.final_tensors[(resolved[0], resolved[1])] = resolved[4]

            # 4) ErrorInfo & SignedHandoff
            if extra.HasField("error"):
                error_info = extra.error
            if extra.HasField("handoff"):
                handoff_msg = extra.handoff

        return DecodedRow(
            frame_seq=frame_seq,
            iter_first=iter_first,
            iter_last=iter_last,
            handle=row.handle,
            seq=row.seq,
            tokens=list(row.tokens),
            replace_from=row.replace_from,
            all_token_ids=list(st.token_ids),
            finish=finish,
            row_flags=row_flags,
            stop_index=row.stop_index,
            cum_logprob=st.cum_logprob,
            decoding_iter=st.decoding_iter,
            cached_tokens=st.cached_tokens,
            lp_sampled=row.lp_sampled,
            lp_rank=row.lp_rank,
            lp_topk=row.lp_topk,
            prompt_info=prompt_info,
            prompt_logprobs=prompt_logprobs_done,
            final_info=final_info,
            time_breakdown=time_breakdown_done,
            error=error_info,
            handoff=handoff_msg,
            tensors=resolved_tensors,
        )

    async def _apply_prompt_logprobs(
        self,
        st: SequenceAssemblyState,
        plp: Any,
        *,
        unlink_shm: bool,
    ) -> DecodedPromptLogprobs | None:
        """Reassemble fragmented PromptLogprobs or fetch via payload_ref (SHM/Blob)."""
        ref_kind = plp.WhichOneof("payload_ref")
        if ref_kind in ("shm", "blob"):
            if self._blob_client is None:
                raise EngineProtocolError(
                    f"PromptLogprobs uses payload_ref={ref_kind} but no BlobClient is configured"
                )
            raw = await self._blob_client.read_payload_ref(
                shm=plp.shm if ref_kind == "shm" else None,
                blob=plp.blob if ref_kind == "blob" else None,
                unlink_shm=unlink_shm,
            )
            inner = pb.output_pb2.PromptLogprobs()
            inner.ParseFromString(raw)
            plp = inner

        frag = decode_prompt_logprobs_proto(plp)
        buf = st.prompt_logprobs_buf
        if buf is None:
            st.prompt_logprobs_buf = frag
            buf = frag
        else:
            expected_start = buf.start + len(buf.ids)
            if frag.start != expected_start:
                raise EngineProtocolError(
                    f"PromptLogprobs continuation start mismatch: got {frag.start}, expected {expected_start}"
                )
            buf.ids.extend(frag.ids)
            buf.sampled.extend(frag.sampled)
            buf.ranks.extend(frag.ranks)
            buf.topk.extend(frag.topk)
            buf.complete = frag.complete

        if buf.complete:
            st.prompt_logprobs_buf = None
            return buf
        return None

    def _apply_time_breakdown(
        self,
        st: SequenceAssemblyState,
        tb: Any,
    ) -> DecodedTimeBreakdown | None:
        """Reassemble fragmented TimeBreakdown continuations via steps_offset / has_more."""
        buf = st.time_breakdown_buf
        if buf is None:
            buf = DecodedTimeBreakdown()
            st.time_breakdown_buf = buf
        offset = int(tb.steps_offset)
        if offset != len(buf.steps) and tb.steps:
            # Guard against out-of-order continuations
            if offset < len(buf.steps):
                buf.steps[offset:] = list(tb.steps)
            else:
                raise EngineProtocolError(
                    f"TimeBreakdown continuation steps_offset={offset} != current {len(buf.steps)}"
                )
        else:
            buf.steps.extend(tb.steps)
        if tb.ctx_chunks:
            buf.ctx_chunks.extend(tb.ctx_chunks)
        if tb.HasField("ctx_gpu_forward_ms"):
            buf.ctx_gpu_forward_ms = float(tb.ctx_gpu_forward_ms)
        if tb.HasField("ctx_gpu_sample_ms"):
            buf.ctx_gpu_sample_ms = float(tb.ctx_gpu_sample_ms)
        if not tb.has_more:
            buf.complete = True
            st.time_breakdown_buf = None
            return buf
        return None

    async def _resolve_output_tensor(
        self,
        st: SequenceAssemblyState,
        out_tensor: Any,
        *,
        streaming_segment: bool,
        unlink_shm: bool,
    ) -> tuple[int, str, int, int, Any] | None:
        """Resolve an output_pb2.OutputTensor, supporting append-only streaming segment continuation."""
        kind = int(out_tensor.kind)
        name = out_tensor.name if out_tensor.HasField("name") else ""
        begin = int(out_tensor.token_range.begin) if out_tensor.HasField("token_range") else 0
        end = int(out_tensor.token_range.end) if out_tensor.HasField("token_range") else 0
        has_ref = out_tensor.HasField("ref") and out_tensor.ref.WhichOneof("location") is not None

        key = (kind, name)
        if streaming_segment:
            seg = st.tensor_segments.get(key)
            if seg is None:
                seg = TensorSegmentTracker(kind=kind, name=name)
                st.tensor_segments[key] = seg
            if has_ref:
                ref = out_tensor.ref
                seg.base_ref = ref
                # Read full ref as provided for this chunk
                tensor = await self._read_ref(ref, unlink_shm=unlink_shm)
            else:
                # Subsequent append-only row omitting ref: read incremental slice from base_ref
                if seg.base_ref is None:
                    raise EngineProtocolError(
                        f"Streaming OutputTensor(kind={kind}, name={name!r}) omitted ref before any base ref"
                    )
                ref = seg.base_ref
                n_toks = max(0, end - begin)
                if n_toks == 0:
                    return None
                info = wire_codec.DTYPE_INFO.get(int(ref.dtype))
                if info is None:
                    raise EngineProtocolError(f"Unsupported DType {ref.dtype} in OutputTensor")
                itemsize = info[2]
                tail_dims = list(ref.shape[1:]) if len(ref.shape) > 1 else []
                row_elems = 1
                for d in tail_dims:
                    row_elems *= int(d)
                row_bytes = row_elems * itemsize
                byte_offset = begin * row_bytes
                byte_length = n_toks * row_bytes
                slice_shape = [n_toks, *tail_dims] if ref.shape else [n_toks]
                tensor = await self._read_ref(
                    ref,
                    byte_offset=byte_offset,
                    byte_length=byte_length,
                    shape_override=slice_shape,
                    unlink_shm=False,
                )
            seg.slices.append((begin, end, tensor))
            return (kind, name, begin, end, tensor)

        if not has_ref:
            return None
        tensor = await self._read_ref(out_tensor.ref, unlink_shm=unlink_shm)
        return (kind, name, begin, end, tensor)

    async def _read_ref(
        self,
        ref: Any,
        *,
        byte_offset: int = 0,
        byte_length: int = 0,
        shape_override: list[int] | None = None,
        unlink_shm: bool = False,
    ) -> Any:
        if self._blob_client is not None:
            return await self._blob_client.read_tensor_ref(
                ref,
                byte_offset=byte_offset,
                byte_length=byte_length,
                shape_override=shape_override,
                unlink_shm=unlink_shm,
            )
        # Fallback for inline/shm without a BlobClient
        loc_kind = ref.WhichOneof("location")
        temp_client = BlobClient(None)
        if loc_kind == "blob":
            raise EngineProtocolError("Cannot fetch TensorRef.blob without a BlobClient")
        return await temp_client.read_tensor_ref(
            ref,
            byte_offset=byte_offset,
            byte_length=byte_length,
            shape_override=shape_override,
            unlink_shm=unlink_shm,
        )
