# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Columnar Frame encoder/decoder, TensorRef/SHM/CUDA_IPC helpers, and TLV/HMAC helpers for trtllm.serve_engine.v1.

Pure-Python + stdlib/array/memoryview helpers shared by both gRPC and ZMQ transports.
"""

from __future__ import annotations

import array
import dataclasses
import hashlib
import hmac
import logging
import mmap
import os
import re
import stat
import struct
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Sequence

from . import bindings as pb

logger = logging.getLogger(__name__)

_SHM_SAFE_BASENAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_CUDA_IPC_HANDLE_BYTES = 64

# RowFlag bit constants matching common.proto RowFlag
ROW_FLAG_NONE = 0
ROW_FLAG_FIRST_ROW = 1
ROW_FLAG_SEQ_FINAL = 2
ROW_FLAG_REQUEST_DONE = 4
ROW_FLAG_HAS_EXTRA = 8

NO_STOP_INDEX = -1
NO_REPLACE_FROM = 0xFFFFFFFF
NO_EXTRA_INDEX = 0xFFFFFFFF

_IS_LITTLE_ENDIAN = sys.byteorder == "little"

# Mapping between common.proto DType and (struct_fmt / numpy_dtype_name / torch_dtype_name / itemsize)
DTYPE_INFO: dict[int, tuple[str, str, int]] = {
    pb.common_pb2.DTYPE_F32: ("float32", "float32", 4),
    pb.common_pb2.DTYPE_F16: ("float16", "float16", 2),
    pb.common_pb2.DTYPE_BF16: ("bfloat16", "bfloat16", 2),
    pb.common_pb2.DTYPE_FP8_E4M3: ("float8_e4m3fn", "float8_e4m3fn", 1),
    pb.common_pb2.DTYPE_I64: ("int64", "int64", 8),
    pb.common_pb2.DTYPE_I32: ("int32", "int32", 4),
    pb.common_pb2.DTYPE_I16: ("int16", "int16", 2),
    pb.common_pb2.DTYPE_I8: ("int8", "int8", 1),
    pb.common_pb2.DTYPE_U8: ("uint8", "uint8", 1),
    pb.common_pb2.DTYPE_BOOL: ("bool", "bool", 1),
    pb.common_pb2.DTYPE_F64: ("float64", "float64", 8),
}
_NAME_TO_DTYPE: dict[str, int] = {
    "float32": pb.common_pb2.DTYPE_F32,
    "torch.float32": pb.common_pb2.DTYPE_F32,
    "float16": pb.common_pb2.DTYPE_F16,
    "torch.float16": pb.common_pb2.DTYPE_F16,
    "bfloat16": pb.common_pb2.DTYPE_BF16,
    "torch.bfloat16": pb.common_pb2.DTYPE_BF16,
    "float8_e4m3fn": pb.common_pb2.DTYPE_FP8_E4M3,
    "torch.float8_e4m3fn": pb.common_pb2.DTYPE_FP8_E4M3,
    "int64": pb.common_pb2.DTYPE_I64,
    "torch.int64": pb.common_pb2.DTYPE_I64,
    "int32": pb.common_pb2.DTYPE_I32,
    "torch.int32": pb.common_pb2.DTYPE_I32,
    "int16": pb.common_pb2.DTYPE_I16,
    "torch.int16": pb.common_pb2.DTYPE_I16,
    "int8": pb.common_pb2.DTYPE_I8,
    "torch.int8": pb.common_pb2.DTYPE_I8,
    "uint8": pb.common_pb2.DTYPE_U8,
    "torch.uint8": pb.common_pb2.DTYPE_U8,
    "bool": pb.common_pb2.DTYPE_BOOL,
    "torch.bool": pb.common_pb2.DTYPE_BOOL,
    "float64": pb.common_pb2.DTYPE_F64,
    "torch.float64": pb.common_pb2.DTYPE_F64,
}


def _pack_array(typecode: str, values: Sequence[Any]) -> bytes:
    arr = array.array(typecode, values)
    if not _IS_LITTLE_ENDIAN and arr.itemsize > 1:
        arr.byteswap()
    return arr.tobytes()


def _unpack_col(raw: bytes, fmt_char: str, expected_count: int, col_name: str) -> list[Any]:
    itemsize = struct.calcsize(f"<{fmt_char}")
    expected_bytes = expected_count * itemsize
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Frame column {col_name!r} byte length {len(raw)} != expected {expected_bytes} "
            f"(count={expected_count}, itemsize={itemsize})"
        )
    if expected_count == 0:
        return []
    if _IS_LITTLE_ENDIAN:
        return memoryview(raw).cast(fmt_char).tolist()
    return list(struct.unpack(f"<{expected_count}{fmt_char}", raw))


@dataclasses.dataclass
class FrameRow:
    """One decoded or to-be-encoded output row in a columnar Frame."""

    handle: int
    tokens: list[int]
    finish: int = 0
    row_flags: int = 0
    seq: int = 0
    stop_index: int = NO_STOP_INDEX
    replace_from: int = NO_REPLACE_FROM
    cum_logprob: float | None = None
    decoding_iter: int = 0
    cached_tokens: int = 0
    # Per-token logprobs aligned with `tokens` (optional)
    lp_sampled: list[float] | None = None
    lp_rank: list[int] | None = None
    # Per-token top-k list: list[list[tuple[int, float]]] aligned with `tokens`
    lp_topk: list[list[tuple[int, float]]] | None = None
    extra: Any | None = None  # output_pb2.RowExtra or None


def encode_frame(
    rows: Sequence[FrameRow],
    *,
    frame_seq: int,
    iter_first: int = 0,
    iter_last: int = 0,
    emit_time_ns: int = 0,
    acks: Sequence[Any] = (),
    iteration_stats: Sequence[Any] = (),
    lora_set_changed: Sequence[Any] = (),
) -> Any:
    """Encode a sequence of FrameRow objects into a columnar output_pb2.Frame."""
    n = len(rows)
    frame = pb.output_pb2.Frame(
        frame_seq=frame_seq,
        iter_first=iter_first,
        iter_last=iter_last or iter_first,
        emit_time_ns=emit_time_ns,
        n_rows=n,
    )
    if acks:
        frame.acks.extend(acks)
    if iteration_stats:
        frame.iteration_stats.extend(iteration_stats)
    if lora_set_changed:
        frame.lora_set_changed.extend(lora_set_changed)

    if n == 0:
        return frame

    handles: list[int] = []
    seqs: list[int] = []
    token_offsets: list[int] = [0]
    all_tokens: list[int] = []
    finishes: list[int] = []
    row_flags: list[int] = []
    stop_indices: list[int] = []
    replace_froms: list[int] = []
    cum_logprobs: list[float] = []
    decoding_iters: list[int] = []
    cached_tokens: list[int] = []
    extra_indices: list[int] = []
    extras: list[Any] = []

    need_seq = False
    need_stop_index = False
    need_replace_from = False
    need_cum_logprob = False
    need_decoding_iter = False
    need_cached_tokens = False
    need_lp_sampled = False
    need_lp_rank = False
    need_lp_topk = False

    for r in rows:
        if r.seq != 0:
            need_seq = True
        if r.stop_index != NO_STOP_INDEX:
            need_stop_index = True
        if r.replace_from != NO_REPLACE_FROM:
            need_replace_from = True
        if r.cum_logprob is not None:
            need_cum_logprob = True
        if r.decoding_iter != 0:
            need_decoding_iter = True
        if r.cached_tokens != 0:
            need_cached_tokens = True
        if r.lp_sampled is not None:
            need_lp_sampled = True
        if r.lp_rank is not None:
            need_lp_rank = True
        if r.lp_topk is not None:
            need_lp_topk = True

    lp_sampled_all: list[float] = []
    lp_rank_all: list[int] = []
    lp_topk_offsets: list[int] = [0]
    lp_topk_ids: list[int] = []
    lp_topk_lps: list[float] = []

    for r in rows:
        handles.append(r.handle)
        seqs.append(r.seq)
        all_tokens.extend(r.tokens)
        token_offsets.append(len(all_tokens))
        finishes.append(r.finish)
        flags = r.row_flags
        if r.extra is not None:
            flags |= ROW_FLAG_HAS_EXTRA
            extra_indices.append(len(extras))
            extras.append(r.extra)
        else:
            flags &= ~ROW_FLAG_HAS_EXTRA
            extra_indices.append(NO_EXTRA_INDEX)
        row_flags.append(flags)
        stop_indices.append(r.stop_index)
        replace_froms.append(r.replace_from)
        cum_logprobs.append(float("nan") if r.cum_logprob is None else float(r.cum_logprob))
        decoding_iters.append(r.decoding_iter)
        cached_tokens.append(r.cached_tokens)

        nt = len(r.tokens)
        if need_lp_sampled:
            if r.lp_sampled is not None:
                if len(r.lp_sampled) != nt:
                    raise ValueError(f"lp_sampled length {len(r.lp_sampled)} != tokens {nt}")
                lp_sampled_all.extend(r.lp_sampled)
            else:
                lp_sampled_all.extend([float("nan")] * nt)
        if need_lp_rank:
            if r.lp_rank is not None:
                if len(r.lp_rank) != nt:
                    raise ValueError(f"lp_rank length {len(r.lp_rank)} != tokens {nt}")
                lp_rank_all.extend(r.lp_rank)
            else:
                lp_rank_all.extend([0] * nt)
        if need_lp_topk:
            if r.lp_topk is not None:
                if len(r.lp_topk) != nt:
                    raise ValueError(f"lp_topk length {len(r.lp_topk)} != tokens {nt}")
                for cand_list in r.lp_topk:
                    for cid, clp in cand_list:
                        lp_topk_ids.append(int(cid))
                        lp_topk_lps.append(float(clp))
                    lp_topk_offsets.append(len(lp_topk_ids))
            else:
                for _ in range(nt):
                    lp_topk_offsets.append(len(lp_topk_ids))

    frame.handle = _pack_array("Q", handles)
    if need_seq:
        frame.seq = _pack_array("I", seqs)
    frame.token_offsets = _pack_array("I", token_offsets)
    if all_tokens:
        frame.tokens = _pack_array("i", all_tokens)
    frame.finish = _pack_array("B", finishes)
    frame.row_flags = _pack_array("H", row_flags)
    if need_stop_index:
        frame.stop_index = _pack_array("i", stop_indices)
    if need_replace_from:
        frame.replace_from = _pack_array("I", replace_froms)
    if need_cum_logprob:
        frame.cum_logprob = _pack_array("d", cum_logprobs)
    if need_decoding_iter:
        frame.decoding_iter = _pack_array("I", decoding_iters)
    if need_cached_tokens:
        frame.cached_tokens = _pack_array("I", cached_tokens)
    if extras:
        frame.extra_index = _pack_array("I", extra_indices)
        frame.extras.extend(extras)

    total_tokens = len(all_tokens)
    if total_tokens > 0:
        if need_lp_sampled:
            frame.lp_sampled = _pack_array("f", lp_sampled_all)
        if need_lp_rank:
            frame.lp_rank = _pack_array("I", lp_rank_all)
        if need_lp_topk:
            frame.lp_topk_offsets = _pack_array("I", lp_topk_offsets)
            if lp_topk_ids:
                frame.lp_topk_ids = _pack_array("i", lp_topk_ids)
                frame.lp_topk_logprobs = _pack_array("f", lp_topk_lps)

    return frame


def decode_frame(frame: Any) -> list[FrameRow]:
    """Decode a columnar output_pb2.Frame into FrameRow objects with strict CSR validation."""
    n = int(frame.n_rows)
    if n == 0:
        return []

    handles = _unpack_col(frame.handle, "Q", n, "handle")
    seqs = _unpack_col(frame.seq, "I", n, "seq") if frame.seq else [0] * n
    token_offsets = _unpack_col(frame.token_offsets, "I", n + 1, "token_offsets")
    if token_offsets[0] != 0:
        raise ValueError(f"token_offsets[0]={token_offsets[0]} != 0")
    for i in range(n):
        if token_offsets[i] > token_offsets[i + 1]:
            raise ValueError(
                f"token_offsets not monotonic at {i}: {token_offsets[i]} > {token_offsets[i + 1]}"
            )
    total_tokens = token_offsets[-1]
    all_tokens = _unpack_col(frame.tokens, "i", total_tokens, "tokens") if total_tokens > 0 else []
    if total_tokens == 0 and frame.tokens:
        raise ValueError(f"tokens column non-empty ({len(frame.tokens)}B) when total_tokens==0")

    finishes = _unpack_col(frame.finish, "B", n, "finish")
    row_flags = _unpack_col(frame.row_flags, "H", n, "row_flags")
    stop_indices = (
        _unpack_col(frame.stop_index, "i", n, "stop_index")
        if frame.stop_index
        else [NO_STOP_INDEX] * n
    )
    replace_froms = (
        _unpack_col(frame.replace_from, "I", n, "replace_from")
        if frame.replace_from
        else [NO_REPLACE_FROM] * n
    )
    cum_logprobs = (
        _unpack_col(frame.cum_logprob, "d", n, "cum_logprob") if frame.cum_logprob else None
    )
    decoding_iters = (
        _unpack_col(frame.decoding_iter, "I", n, "decoding_iter")
        if frame.decoding_iter
        else [0] * n
    )
    cached_tokens = (
        _unpack_col(frame.cached_tokens, "I", n, "cached_tokens")
        if frame.cached_tokens
        else [0] * n
    )

    extra_indices = (
        _unpack_col(frame.extra_index, "I", n, "extra_index") if frame.extra_index else None
    )
    num_extras = len(frame.extras)

    lp_sampled_all = (
        _unpack_col(frame.lp_sampled, "f", total_tokens, "lp_sampled")
        if (frame.lp_sampled and total_tokens > 0)
        else None
    )
    lp_rank_all = (
        _unpack_col(frame.lp_rank, "I", total_tokens, "lp_rank")
        if (frame.lp_rank and total_tokens > 0)
        else None
    )
    lp_topk_offsets = (
        _unpack_col(frame.lp_topk_offsets, "I", total_tokens + 1, "lp_topk_offsets")
        if (frame.lp_topk_offsets and total_tokens > 0)
        else None
    )
    lp_topk_ids = None
    lp_topk_lps = None
    if lp_topk_offsets is not None:
        if lp_topk_offsets[0] != 0:
            raise ValueError(f"lp_topk_offsets[0]={lp_topk_offsets[0]} != 0")
        for i in range(total_tokens):
            if lp_topk_offsets[i] > lp_topk_offsets[i + 1]:
                raise ValueError(f"lp_topk_offsets not monotonic at {i}")
        total_cands = lp_topk_offsets[-1]
        lp_topk_ids = (
            _unpack_col(frame.lp_topk_ids, "i", total_cands, "lp_topk_ids")
            if total_cands > 0
            else []
        )
        lp_topk_lps = (
            _unpack_col(frame.lp_topk_logprobs, "f", total_cands, "lp_topk_logprobs")
            if total_cands > 0
            else []
        )

    import math

    rows: list[FrameRow] = []
    for i in range(n):
        t0, t1 = token_offsets[i], token_offsets[i + 1]
        toks = all_tokens[t0:t1]
        flags = row_flags[i]
        extra_obj = None
        if flags & ROW_FLAG_HAS_EXTRA:
            if extra_indices is None:
                raise ValueError(f"Row {i} sets HAS_EXTRA but extra_index column is absent")
            eidx = extra_indices[i]
            if eidx >= num_extras:
                raise ValueError(f"Row {i} extra_index {eidx} >= len(extras) {num_extras}")
            extra_obj = frame.extras[eidx]

        clp = None
        if cum_logprobs is not None:
            v = cum_logprobs[i]
            if not math.isnan(v):
                clp = v

        row_lp_sampled = None
        if lp_sampled_all is not None and t1 > t0:
            sl = lp_sampled_all[t0:t1]
            if not all(math.isnan(x) for x in sl):
                row_lp_sampled = sl

        row_lp_rank = None
        if lp_rank_all is not None and t1 > t0 and row_lp_sampled is not None:
            row_lp_rank = lp_rank_all[t0:t1]

        row_lp_topk = None
        if (
            lp_topk_offsets is not None
            and t1 > t0
            and lp_topk_ids is not None
            and lp_topk_lps is not None
        ):
            cands_per_tok: list[list[tuple[int, float]]] = []
            any_cand = False
            for ti in range(t0, t1):
                c0, c1 = lp_topk_offsets[ti], lp_topk_offsets[ti + 1]
                if c1 > c0:
                    any_cand = True
                cands_per_tok.append([(lp_topk_ids[ci], lp_topk_lps[ci]) for ci in range(c0, c1)])
            if any_cand or row_lp_sampled is not None:
                row_lp_topk = cands_per_tok

        rows.append(
            FrameRow(
                handle=handles[i],
                seq=seqs[i],
                tokens=toks,
                finish=finishes[i],
                row_flags=flags,
                stop_index=stop_indices[i],
                replace_from=replace_froms[i],
                cum_logprob=clp,
                decoding_iter=decoding_iters[i],
                cached_tokens=cached_tokens[i],
                lp_sampled=row_lp_sampled,
                lp_rank=row_lp_rank,
                lp_topk=row_lp_topk,
                extra=extra_obj,
            )
        )
    return rows


# ============================================================================
# TensorRef / InlineTensor / SHM / CUDA_IPC / Blob helpers
# ============================================================================


def dtype_from_tensor(tensor: Any) -> int:
    name = str(getattr(tensor, "dtype", ""))
    dt = _NAME_TO_DTYPE.get(name)
    if dt is None:
        raise ValueError(f"Unsupported tensor dtype: {name!r}")
    return dt


def tensor_to_raw_bytes(tensor: Any) -> tuple[int, list[int], bytes]:
    """Convert torch.Tensor or numpy.ndarray into (DType, shape, raw_le_bytes)."""
    dt = dtype_from_tensor(tensor)
    shape = [int(d) for d in tensor.shape]
    if hasattr(tensor, "detach"):  # torch.Tensor
        import torch

        t = tensor.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16 or (
            hasattr(torch, "float8_e4m3fn") and t.dtype == torch.float8_e4m3fn
        ):
            raw = t.view(torch.uint8).numpy().tobytes()
        else:
            raw = t.numpy().tobytes()
        return dt, shape, raw
    import numpy as np

    arr = np.ascontiguousarray(tensor)
    return dt, shape, arr.tobytes()


def raw_bytes_to_tensor(
    dtype: int, shape: Sequence[int], raw: bytes, *, prefer_torch: bool = True
) -> Any:
    """Reconstruct torch.Tensor (preferred if installed) or numpy.ndarray from (DType, shape, raw_bytes)."""
    info = DTYPE_INFO.get(dtype)
    if info is None:
        raise ValueError(f"Unsupported DType enum: {dtype}")
    np_name, torch_name, itemsize = info
    numel = 1
    for d in shape:
        numel *= int(d)
    expected = numel * itemsize
    if len(raw) != expected:
        raise ValueError(
            f"Tensor byte size {len(raw)} != expected {expected} for shape={list(shape)} dtype={torch_name}"
        )
    if prefer_torch:
        try:
            import torch

            tdtype = getattr(torch, torch_name)
            if numel == 0:
                return torch.empty(tuple(shape), dtype=tdtype)
            buf = bytearray(raw)
            t = torch.frombuffer(buf, dtype=torch.uint8).view(tdtype).reshape(tuple(shape)).clone()
            return t
        except ImportError:
            pass
    import numpy as np

    if np_name in ("bfloat16", "float8_e4m3fn"):
        # Fallback to uint8 view when torch is unavailable
        return np.frombuffer(raw, dtype=np.uint8).copy()
    return np.frombuffer(raw, dtype=np.dtype(np_name)).reshape(tuple(shape)).copy()


def tensor_to_inline_tensor(tensor: Any) -> Any:
    dt, shape, raw = tensor_to_raw_bytes(tensor)
    return pb.common_pb2.InlineTensor(dtype=dt, shape=shape, data=raw)


def inline_tensor_to_tensor(msg: Any, *, prefer_torch: bool = True) -> Any:
    return raw_bytes_to_tensor(msg.dtype, list(msg.shape), msg.data, prefer_torch=prefer_torch)


def _shm_root_dir() -> Path:
    shm_root = Path("/dev/shm")
    if shm_root.is_dir() and os.access(shm_root, os.W_OK):
        return shm_root
    return Path(tempfile.gettempdir())


def _shm_path_for_name(name: str) -> Path:
    if not isinstance(name, str) or not name:
        raise ValueError(f"Invalid SHM name: {name!r}")
    if "\x00" in name:
        raise ValueError(f"Invalid SHM name containing NUL byte: {name!r}")
    # Strip at most one leading '/' (POSIX shm_open convention); reject any other separators.
    clean = name[1:] if name.startswith("/") else name
    if not clean or clean in (".", "..") or "/" in clean or "\\" in clean:
        raise ValueError(f"Invalid SHM segment name (path traversal rejected): {name!r}")
    if not _SHM_SAFE_BASENAME_RE.match(clean):
        raise ValueError(f"Invalid SHM segment name characters: {name!r}")
    root = _shm_root_dir().resolve()
    candidate = root / clean
    if candidate.parent.resolve() != root:
        raise ValueError(f"SHM path escapes root directory: {name!r}")
    return candidate


def write_shm_bytes(raw: bytes, *, prefix: str = "trtllm_se_") -> Any:
    """Write raw bytes to a shared-memory file and return common_pb2.ShmLocation."""
    name = f"/{prefix}{os.getpid()}_{uuid.uuid4().hex}"
    path = _shm_path_for_name(name)
    flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(path), flags, 0o600)
    try:
        if raw:
            os.ftruncate(fd, len(raw))
            with mmap.mmap(fd, len(raw), access=mmap.ACCESS_WRITE) as mm:
                mm[:] = raw
    finally:
        os.close(fd)
    return pb.common_pb2.ShmLocation(name=name, offset=0, size=len(raw))


def read_shm_bytes(loc: Any, *, unlink: bool = False) -> bytes:
    path = _shm_path_for_name(loc.name)
    offset = int(loc.offset)
    size = int(loc.size)
    if offset < 0 or size < 0:
        raise ValueError(f"Invalid SHM bounds: offset={offset}, size={size}")

    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd = os.open(str(path), open_flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"SHM target is not a regular file: {loc.name!r}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise PermissionError(
                f"SHM segment {loc.name!r} uid={st.st_uid} does not match current uid={os.getuid()}"
            )
        if offset + size > st.st_size:
            raise ValueError(
                f"SHM slice [{offset}:{offset + size}] exceeds segment size {st.st_size}"
            )
        if size == 0:
            data = b""
        else:
            with os.fdopen(fd, "rb") as f:
                fd = -1
                f.seek(offset)
                data = f.read(size)
                if len(data) != size:
                    raise ValueError(f"SHM short read: got {len(data)} bytes, expected {size}")
    finally:
        if fd >= 0:
            os.close(fd)

    if unlink:
        unlink_shm(loc)
    return data


def unlink_shm(loc: Any) -> None:
    path = _shm_path_for_name(loc.name)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Refusing to unlink non-regular SHM path: {loc.name!r}")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise PermissionError(
            f"Refusing to unlink SHM segment {loc.name!r} owned by uid={st.st_uid}"
        )
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def make_cuda_ipc_ref(tensor: Any) -> tuple[Any, Any] | None:
    """Create a TensorRef using CUDA IPC if `tensor` is a CUDA torch.Tensor.

    Returns (TensorRef, keepalive_tensor) or None if unavailable.
    """
    if not (hasattr(tensor, "is_cuda") and tensor.is_cuda):
        return None
    t = tensor.detach().contiguous()
    storage = t.untyped_storage()
    try:
        # _share_cuda_() tuple:
        # (device, handle, size, offset, ref_cnt_handle, ref_cnt_offset, event_handle, sync)
        info = storage._share_cuda_()
    except RuntimeError as exc:
        logger.debug("CUDA IPC _share_cuda_ unavailable: %s", exc)
        return None
    dev_idx = int(info[0])
    mem_handle = bytes(info[1])
    offset_bytes = int(info[3]) + int(t.storage_offset()) * int(t.element_size())
    event_handle = bytes(info[6]) if info[6] else b""
    dt = dtype_from_tensor(t)
    ref = pb.common_pb2.TensorRef(
        dtype=dt,
        shape=[int(d) for d in t.shape],
        cuda_ipc=pb.common_pb2.CudaIpcLocation(
            device=dev_idx,
            mem_handle=mem_handle,
            offset=offset_bytes,
            size=t.numel() * t.element_size(),
            event_handle=event_handle,
        ),
        device=dev_idx,
    )
    return ref, t


def open_cuda_ipc_ref(ref: Any) -> Any:
    """Reconstruct a CUDA torch.Tensor from TensorRef.cuda_ipc (copies to local tensor so IPC handle can close)."""
    import torch

    loc = ref.cuda_ipc
    info = DTYPE_INFO.get(int(ref.dtype))
    if info is None:
        raise ValueError(f"Unsupported DType enum for CUDA IPC: {ref.dtype}")
    dev_idx = int(loc.device)
    dev_count = torch.cuda.device_count()
    if dev_idx < 0 or dev_idx >= dev_count:
        raise ValueError(f"CUDA IPC device {dev_idx} out of range [0, {dev_count})")
    if len(loc.mem_handle) != _CUDA_IPC_HANDLE_BYTES:
        raise ValueError(
            f"CUDA IPC mem_handle must be {_CUDA_IPC_HANDLE_BYTES} bytes, got {len(loc.mem_handle)}"
        )
    if len(loc.event_handle) not in (0, _CUDA_IPC_HANDLE_BYTES):
        raise ValueError(
            f"CUDA IPC event_handle must be 0 or {_CUDA_IPC_HANDLE_BYTES} bytes, "
            f"got {len(loc.event_handle)}"
        )
    offset = int(loc.offset)
    size = int(loc.size)
    if offset < 0 or size < 0:
        raise ValueError(f"Invalid CUDA IPC bounds: offset={offset}, size={size}")
    numel = 1
    for d in ref.shape:
        di = int(d)
        if di < 0:
            raise ValueError(f"Invalid negative dimension in CUDA IPC shape: {list(ref.shape)}")
        numel *= di
    expected_bytes = numel * info[2]
    if size != expected_bytes:
        raise ValueError(
            f"CUDA IPC size {size} != expected {expected_bytes} for shape={list(ref.shape)} "
            f"dtype={info[1]}"
        )
    tdtype = getattr(torch, info[1])
    storage = torch.UntypedStorage._new_shared_cuda(
        dev_idx,
        bytes(loc.mem_handle),
        offset + size,
        0,
        b"",
        0,
        bytes(loc.event_handle) if loc.event_handle else b"",
        bool(loc.event_handle),
    )
    t = torch.empty(0, dtype=torch.uint8, device=f"cuda:{dev_idx}")
    t.set_(storage, offset, (size,))
    return t.view(tdtype).reshape(tuple(ref.shape)).clone()


# ============================================================================
# TypedExtension helpers (CAP-20 / REQ-12 / REQ-13)
# ============================================================================


def python_to_typed_value(value: Any) -> Any:
    """Convert a Python scalar/bytes/list/JSON value to common_pb2.TypedValue."""
    import json

    if isinstance(value, bool):
        return pb.common_pb2.TypedValue(bool_value=value)
    if isinstance(value, int):
        return pb.common_pb2.TypedValue(i64_value=value)
    if isinstance(value, float):
        return pb.common_pb2.TypedValue(f64_value=value)
    if isinstance(value, str):
        return pb.common_pb2.TypedValue(string_value=value)
    if isinstance(value, (bytes, bytearray)):
        return pb.common_pb2.TypedValue(bytes_value=bytes(value))
    if isinstance(value, (list, tuple)):
        if all(isinstance(x, int) and not isinstance(x, bool) for x in value):
            return pb.common_pb2.TypedValue(i64_list=pb.common_pb2.I64List(values=list(value)))
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value):
            return pb.common_pb2.TypedValue(
                f64_list=pb.common_pb2.F64List(values=[float(x) for x in value])
            )
    return pb.common_pb2.TypedValue(json=json.dumps(value, sort_keys=True, separators=(",", ":")))


def typed_value_to_python(tv: Any) -> Any:
    import json

    kind = tv.WhichOneof("value")
    if kind == "bool_value":
        return bool(tv.bool_value)
    if kind == "i64_value":
        return int(tv.i64_value)
    if kind == "f64_value":
        return float(tv.f64_value)
    if kind == "string_value":
        return str(tv.string_value)
    if kind == "bytes_value":
        return bytes(tv.bytes_value)
    if kind == "i64_list":
        return list(tv.i64_list.values)
    if kind == "f64_list":
        return list(tv.f64_list.values)
    if kind == "json":
        return json.loads(tv.json)
    return None


def dict_to_typed_extension(namespace: str, mapping: dict[str, Any]) -> Any:
    entries = [
        pb.common_pb2.ExtensionEntry(key=str(k), value=python_to_typed_value(v))
        for k, v in sorted(mapping.items())
    ]
    return pb.common_pb2.TypedExtension(ext_namespace=namespace, entries=entries)


def typed_extension_to_dict(ext: Any) -> dict[str, Any]:
    return {e.key: typed_value_to_python(e.value) for e in ext.entries}


# ============================================================================
# SignedHandoff / RendezvousTicket HMAC helpers (kept in contract for custom engines & tests)
# ============================================================================

_SIGNED_HANDOFF_DOMAIN = b"trtllm.serve_engine.v1.SignedHandoff\x00"


def sign_handoff(handoff_msg: Any, key: bytes | None = None, key_id: str = "") -> Any:
    """Wrap KvHandoff in SignedHandoff. When key is None/empty, emits unsigned envelope (DA-2)."""
    raw = handoff_msg.SerializeToString()
    if not key:
        return pb.disagg_pb2.SignedHandoff(handoff_bytes=raw, mac=b"", key_id="")
    kid_bytes = key_id.encode("utf-8")
    mac = hmac.new(
        key,
        _SIGNED_HANDOFF_DOMAIN + struct.pack("<I", len(kid_bytes)) + kid_bytes + raw,
        hashlib.sha256,
    ).digest()
    return pb.disagg_pb2.SignedHandoff(handoff_bytes=raw, mac=mac, key_id=key_id)


def verify_and_unpack_handoff(
    signed: Any,
    keys: dict[str, bytes] | None = None,
    *,
    require_signature: bool | None = None,
) -> Any:
    """Verify MAC (if keys configured, required, or present) before parsing KvHandoff."""
    must_verify = bool(keys) if require_signature is None else bool(require_signature)
    if signed.key_id and not signed.mac:
        raise ValueError(f"SignedHandoff carries key_id={signed.key_id!r} with empty mac")
    if must_verify or signed.mac:
        if not signed.mac:
            raise ValueError("SignedHandoff missing required HMAC signature")
        if not keys or signed.key_id not in keys:
            raise ValueError(f"Unknown or missing HMAC key_id={signed.key_id!r}")
        kid_bytes = signed.key_id.encode("utf-8")
        expected = hmac.new(
            keys[signed.key_id],
            _SIGNED_HANDOFF_DOMAIN
            + struct.pack("<I", len(kid_bytes))
            + kid_bytes
            + signed.handoff_bytes,
            hashlib.sha256,
        ).digest()
        if not hmac.compare_digest(expected, signed.mac):
            raise ValueError("SignedHandoff HMAC verification failed")
    handoff = pb.disagg_pb2.KvHandoff()
    handoff.ParseFromString(signed.handoff_bytes)
    return handoff
