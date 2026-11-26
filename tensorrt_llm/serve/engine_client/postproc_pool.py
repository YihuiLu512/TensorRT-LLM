# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frontend postprocessing process pool for serve_engine.v1 (sharded by handle for ordering)."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import logging
import multiprocessing
import queue
import traceback
from collections.abc import AsyncIterator, Callable
from typing import Any

__all__ = [
    "PostprocPool",
    "PostprocResult",
    "PostprocSession",
    "PostprocWorkItem",
    "PostprocWorkerError",
    "create_postproc_pool",
    "shard_for_handle",
]

logger = logging.getLogger(__name__)


class PostprocWorkerError(RuntimeError):
    """Raised when a postprocessing worker process fails or exits unexpectedly."""


def shard_for_handle(handle: int | str, num_workers: int) -> int:
    """Deterministic shard assignment by handle so every row of a request stays strictly ordered."""
    if num_workers <= 1:
        return 0
    if isinstance(handle, int):
        return int(handle) % num_workers
    digest = hashlib.blake2b(str(handle).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % num_workers


@dataclasses.dataclass(frozen=True)
class PostprocWorkItem:
    """One serialized work unit sent from the frontend event loop to a postproc worker."""

    handle: int
    kind: str  # "step" | "close"
    payload: Any = None


@dataclasses.dataclass(frozen=True)
class PostprocResult:
    """Result produced by a postprocessing worker for one handle step."""

    handle: int
    output: Any = None
    is_final: bool = False
    error: str | None = None


def _worker_main(
    worker_id: int,
    in_queue: Any,
    out_queue: Any,
    handler_factory: Callable[[], Callable[[PostprocWorkItem], PostprocResult | None]] | None,
) -> None:
    """Subprocess loop: runs handle-pinned detokenize/parser/hook handler in arrival order."""
    try:
        handler = handler_factory() if handler_factory is not None else _default_passthrough_handler
    except Exception:
        out_queue.put(
            PostprocResult(
                handle=-1,
                is_final=True,
                error=f"Postproc worker {worker_id} init failed:\n{traceback.format_exc()}",
            )
        )
        return

    while True:
        try:
            item = in_queue.get(timeout=1.0)
        except queue.Empty:
            continue
        except (EOFError, OSError):
            return
        if item is None:
            return
        try:
            res = handler(item)
            if res is not None:
                out_queue.put(res)
        except Exception:
            out_queue.put(
                PostprocResult(
                    handle=item.handle,
                    is_final=True,
                    error=traceback.format_exc(),
                )
            )


def _default_passthrough_handler(item: PostprocWorkItem) -> PostprocResult:
    return PostprocResult(
        handle=item.handle,
        output=item.payload,
        is_final=(item.kind == "close"),
    )


class PostprocSession:
    """Per-request handle session on a PostprocPool."""

    def __init__(self, pool: PostprocPool, handle: int) -> None:
        self._pool = pool
        self.handle = int(handle)
        self._queue: asyncio.Queue[PostprocResult | None] = asyncio.Queue()
        self._closed = False

    def submit(self, payload: Any) -> None:
        if not self._closed:
            self._pool._enqueue(PostprocWorkItem(handle=self.handle, kind="step", payload=payload))

    def close(self, payload: Any = None) -> None:
        if not self._closed:
            self._closed = True
            self._pool._enqueue(PostprocWorkItem(handle=self.handle, kind="close", payload=payload))

    def _deliver(self, result: PostprocResult) -> None:
        self._queue.put_nowait(result)
        if result.is_final:
            self._queue.put_nowait(None)

    def _fail(self, message: str) -> None:
        self._queue.put_nowait(PostprocResult(handle=self.handle, is_final=True, error=message))
        self._queue.put_nowait(None)

    def __aiter__(self) -> AsyncIterator[PostprocResult]:
        return self

    async def __anext__(self) -> PostprocResult:
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        if item.error is not None:
            raise PostprocWorkerError(item.error)
        return item


class PostprocPool:
    """Handle-sharded multiprocessing postprocessing pool for serve_engine.v1 frontends.

    Every handle maps deterministically to one worker (`shard_for_handle`), guaranteeing
    strict per-request ordering for incremental detokenization, reasoning/tool parsers,
    and post_processor_hook without cross-worker synchronization.
    """

    def __init__(
        self,
        num_workers: int,
        *,
        handler_factory: Callable[[], Callable[[PostprocWorkItem], PostprocResult | None]]
        | None = None,
        start_method: str | None = None,
    ) -> None:
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        self._num_workers = int(num_workers)
        self._handler_factory = handler_factory
        self._ctx = (
            multiprocessing.get_context(start_method)
            if start_method is not None
            else multiprocessing.get_context("spawn")
        )
        self._in_queues: list[Any] = []
        self._out_queue: Any = None
        self._procs: list[Any] = []
        self._sessions: dict[int, PostprocSession] = {}
        self._drain_task: asyncio.Task[None] | None = None
        self._started = False
        self._closed = False

    @property
    def num_workers(self) -> int:
        return self._num_workers

    def start(self) -> None:
        """Spawn worker processes and start the result routing loop (if an event loop is running)."""
        if self._started or self._closed:
            return
        self._out_queue = self._ctx.Queue()
        for wid in range(self._num_workers):
            inq = self._ctx.Queue()
            proc = self._ctx.Process(
                target=_worker_main,
                args=(wid, inq, self._out_queue, self._handler_factory),
                daemon=True,
                name=f"se-postproc-{wid}",
            )
            proc.start()
            self._in_queues.append(inq)
            self._procs.append(proc)
        self._started = True
        try:
            loop = asyncio.get_running_loop()
            self._drain_task = loop.create_task(self._drain_loop(), name="se-postproc-drain")
        except RuntimeError:
            pass

    def open_session(self, handle: int) -> PostprocSession:
        if not self._started:
            self.start()
        if self._drain_task is None:
            loop = asyncio.get_running_loop()
            self._drain_task = loop.create_task(self._drain_loop(), name="se-postproc-drain")
        session = PostprocSession(self, handle)
        self._sessions[int(handle)] = session
        return session

    def _enqueue(self, item: PostprocWorkItem) -> None:
        if self._closed or not self._started:
            raise PostprocWorkerError("PostprocPool is not running")
        shard = shard_for_handle(item.handle, self._num_workers)
        self._in_queues[shard].put(item)

    async def _drain_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._closed:
            try:
                res = await loop.run_in_executor(None, self._poll_out_queue)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("PostprocPool drain error: %r", exc)
                break
            if res is None:
                continue
            if res.handle == -1 and res.error:
                for sess in list(self._sessions.values()):
                    sess._fail(res.error)
                self._sessions.clear()
                return
            sess = self._sessions.get(res.handle)
            if sess is not None:
                sess._deliver(res)
                if res.is_final:
                    self._sessions.pop(res.handle, None)

    def _poll_out_queue(self) -> PostprocResult | None:
        if self._out_queue is None:
            return None
        try:
            return self._out_queue.get(timeout=0.05)
        except queue.Empty:
            return None
        except (EOFError, OSError, ValueError):
            return None

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._drain_task is not None and not self._drain_task.done():
            self._drain_task.cancel()
            try:
                await self._drain_task
            except (asyncio.CancelledError, Exception):
                pass
        self._drain_task = None
        for inq in self._in_queues:
            try:
                inq.put_nowait(None)
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
        for q in (*self._in_queues, self._out_queue):
            if q is not None:
                try:
                    q.close()
                except Exception:
                    pass
        self._in_queues.clear()
        self._procs.clear()
        self._out_queue = None
        for sess in list(self._sessions.values()):
            sess._fail("PostprocPool closed")
        self._sessions.clear()


def create_postproc_pool(
    num_workers: int,
    *,
    handler_factory: Callable[[], Callable[[PostprocWorkItem], PostprocResult | None]]
    | None = None,
) -> PostprocPool | None:
    """Create a PostprocPool when num_workers > 0, else return None."""
    if num_workers <= 0:
        return None
    return PostprocPool(num_workers=num_workers, handler_factory=handler_factory)
