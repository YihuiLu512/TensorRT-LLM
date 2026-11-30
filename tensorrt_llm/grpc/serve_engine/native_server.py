# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank-0 native C++ gRPC Callback transport bridge for ``trtllm.serve_engine.v1`` (v1.1).

Loads the nanobind C++ extension (either bundled inside ``tensorrt_llm.bindings.internal.serve_engine_service``
or built standalone as ``_serve_engine_native``) so that:

  1. All gRPC HTTP/2 network I/O, protobuf framing, and ``StartWrite`` execute on C++ callback
     threads completely off the Python GIL.
  2. Every C++ send/reply/fail/finish call releases the GIL (``nb::gil_scoped_release``) before
     acquiring the C++ mutex or triggering gRPC callbacks.
  3. ``grpc.health.v1.Health`` (Check/Watch), non-probe ``ControlService.Health``, cached
     ``ControlService.GetLoad`` snapshots, per-session ``consumed_frame_seq`` backpressure, and
     backlog columnar ``Frame`` coalescing execute directly in C++ without touching Python.
  4. gRPC callback threads can be isolated from ``TLLM_NUMA_AWARE_WORKER_AFFINITY`` pinned worker
     cores via ``TLLM_SERVE_ENGINE_GRPC_CORES``.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import logging
import os
import threading
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import grpc

from tensorrt_llm.contracts.serve_engine.v1 import bindings as pb

logger = logging.getLogger(__name__)

_NATIVE_MOD_CACHE: Any | None = None
_NATIVE_MOD_PROBED = False


def load_native_module() -> Any | None:
    """Resolve the compiled nanobind ``serve_engine_service`` module if available."""
    global _NATIVE_MOD_CACHE, _NATIVE_MOD_PROBED
    if _NATIVE_MOD_PROBED:
        return _NATIVE_MOD_CACHE
    _NATIVE_MOD_PROBED = True

    # 1. Explicit shared-library path override (for standalone build artifacts / cluster tests).
    override = os.getenv("TLLM_SERVE_ENGINE_NATIVE_SO", "").strip()
    if override and os.path.isfile(override):
        try:
            spec = importlib.util.spec_from_file_location("_serve_engine_native", override)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _NATIVE_MOD_CACHE = mod
                return mod
        except Exception as exc:
            logger.warning("Failed to load TLLM_SERVE_ENGINE_NATIVE_SO=%s: %s", override, exc)

    # 2. In-tree nanobind submodule inside tensorrt_llm.bindings.internal.serve_engine_service.
    try:
        from tensorrt_llm.bindings.internal import (
            serve_engine_service as mod,  # type: ignore[attr-defined]
        )

        _NATIVE_MOD_CACHE = mod
        return mod
    except Exception:
        pass

    # 3. Standalone _serve_engine_native alongside executor/native or on sys.path.
    try:
        mod = importlib.import_module("_serve_engine_native")
        _NATIVE_MOD_CACHE = mod
        return mod
    except Exception:
        pass

    native_dir = Path(__file__).resolve().parents[2] / "executor" / "native"
    for cand in sorted(native_dir.glob("_serve_engine_native*.so")):
        try:
            spec = importlib.util.spec_from_file_location("_serve_engine_native", str(cand))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _NATIVE_MOD_CACHE = mod
                return mod
        except Exception as exc:
            logger.debug("Skipping candidate %s: %s", cand, exc)

    return None


def is_native_available() -> bool:
    return load_native_module() is not None


class _AbortRpc(Exception):
    def __init__(self, code: grpc.StatusCode, details: str) -> None:
        super().__init__(details)
        self.code = code
        self.details = details


def _status_code_int(code: Any) -> int:
    if isinstance(code, grpc.StatusCode):
        val = code.value
        return int(val[0] if isinstance(val, tuple) else val)
    return int(code)


class _NativeServicerContext:
    """Minimal ``grpc.aio.ServicerContext`` adapter backed by C++ reactors."""

    def __init__(self, metadata: list[tuple[str, str]]) -> None:
        self._metadata = tuple(metadata)
        self._cancelled = False
        self._code = grpc.StatusCode.OK
        self._details = ""

    def invocation_metadata(self) -> tuple[tuple[str, str], ...]:
        return self._metadata

    def cancelled(self) -> bool:
        return self._cancelled

    def mark_cancelled(self) -> None:
        self._cancelled = True

    def set_code(self, code: grpc.StatusCode) -> None:
        self._code = code

    def set_details(self, details: str) -> None:
        self._details = str(details)

    async def abort(self, code: grpc.StatusCode, details: str = "") -> None:
        self._code = code
        self._details = str(details)
        raise _AbortRpc(code, self._details)


class _QueueAsyncIterator:
    """Async iterator fed from C++ event-pump threads via ``loop.call_soon_threadsafe``."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._sentinel = object()
        self._closed = False

    def push_threadsafe(self, item: Any) -> None:
        if not self._closed:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, item)

    def close_threadsafe(self) -> None:
        if not self._closed:
            self._closed = True
            self._loop.call_soon_threadsafe(self._queue.put_nowait, self._sentinel)

    def __aiter__(self) -> "_QueueAsyncIterator":
        return self

    async def __anext__(self) -> Any:
        item = await self._queue.get()
        if item is self._sentinel:
            raise StopAsyncIteration
        return item


class NativeServeEngineTransport:
    """Drives the C++ ``NativeServeEngineGrpcServer`` from an asyncio loop.

    All gRPC network I/O, ``grpc.health.v1.Health``, non-probe ``ControlService.Health``,
    cached ``GetLoad``, backlog frame coalescing, and ``consumed_frame_seq`` backpressure run
    entirely on C++ gRPC Callback threads without holding the GIL.
    """

    def __init__(
        self,
        *,
        bind_address: str,
        session_servicer: Any,
        control_servicer: Any,
        blob_servicer: Any,
        max_message_bytes: int = 64 * 1024 * 1024,
        core_affinity: str | None = None,
    ) -> None:
        mod = load_native_module()
        if mod is None:
            raise RuntimeError(
                "NativeServeEngineGrpcServer module is not compiled/available "
                "(build tensorrt_llm/executor/native or set TLLM_SERVE_ENGINE_NATIVE_SO)"
            )
        self._mod = mod
        self._session = session_servicer
        self._control = control_servicer
        self._blob = blob_servicer

        affinity = (
            core_affinity
            if core_affinity is not None
            else os.getenv("TLLM_SERVE_ENGINE_GRPC_CORES", "")
        )
        self._cpp = mod.NativeServeEngineGrpcServer(bind_address, int(max_message_bytes), affinity)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stopped = False
        self._session_thread: threading.Thread | None = None
        self._control_thread: threading.Thread | None = None
        self._load_refresh_task: asyncio.Task[Any] | None = None
        self._last_load_proto: Any = None

        # Active stream state tracked on the asyncio loop
        self._session_streams: dict[
            int, tuple[_QueueAsyncIterator, _NativeServicerContext, asyncio.Task[Any]]
        ] = {}
        self._server_streams: dict[int, tuple[_NativeServicerContext, asyncio.Task[Any]]] = {}
        self._client_streams: dict[
            int, tuple[_QueueAsyncIterator, _NativeServicerContext, asyncio.Task[Any]]
        ] = {}
        self._unary_tasks: set[asyncio.Task[Any]] = set()
        self._terminated = asyncio.Event()

        # Method dispatch tables
        self._unary_handlers: dict[str, tuple[type[Any], Callable[[Any, Any], Any]]] = {
            "/trtllm.serve_engine.v1.ControlService/GetInfo": (
                pb.control_pb2.GetInfoRequest,
                self._control.GetInfo,
            ),
            "/trtllm.serve_engine.v1.ControlService/Health": (
                pb.control_pb2.HealthRequest,
                self._control.Health,
            ),
            "/trtllm.serve_engine.v1.ControlService/GetLoad": (
                pb.control_pb2.GetLoadRequest,
                self._control.GetLoad,
            ),
            "/trtllm.serve_engine.v1.ControlService/GetKvCapacity": (
                pb.control_pb2.GetKvCapacityRequest,
                self._control.GetKvCapacity,
            ),
            "/trtllm.serve_engine.v1.ControlService/GetIterationStats": (
                pb.control_pb2.GetIterationStatsRequest,
                self._control.GetIterationStats,
            ),
            "/trtllm.serve_engine.v1.ControlService/GetKvEvents": (
                pb.control_pb2.GetKvEventsRequest,
                self._control.GetKvEvents,
            ),
            "/trtllm.serve_engine.v1.ControlService/ReleaseHandoffs": (
                pb.control_pb2.ReleaseHandoffsRequest,
                self._control.ReleaseHandoffs,
            ),
            "/trtllm.serve_engine.v1.ControlService/GetTransceiverState": (
                pb.control_pb2.GetTransceiverStateRequest,
                self._control.GetTransceiverState,
            ),
            "/trtllm.serve_engine.v1.ControlService/LoraLoad": (
                pb.control_pb2.LoraLoadRequest,
                self._control.LoraLoad,
            ),
            "/trtllm.serve_engine.v1.ControlService/LoraUnload": (
                pb.control_pb2.LoraUnloadRequest,
                self._control.LoraUnload,
            ),
            "/trtllm.serve_engine.v1.ControlService/LoraList": (
                pb.control_pb2.LoraListRequest,
                self._control.LoraList,
            ),
            "/trtllm.serve_engine.v1.ControlService/Admin": (
                pb.control_pb2.AdminRequest,
                self._control.Admin,
            ),
            "/trtllm.serve_engine.v1.BlobService/ReleaseBlobs": (
                pb.control_pb2.ReleaseBlobsRequest,
                self._blob.ReleaseBlobs,
            ),
        }
        self._server_stream_handlers: dict[
            str, tuple[type[Any], Callable[[Any, Any], AsyncIterator[Any]]]
        ] = {
            "/trtllm.serve_engine.v1.ControlService/SubscribeKvEvents": (
                pb.control_pb2.SubscribeKvEventsRequest,
                self._control.SubscribeKvEvents,
            ),
            "/trtllm.serve_engine.v1.BlobService/FetchBlob": (
                pb.control_pb2.FetchBlobRequest,
                self._blob.FetchBlob,
            ),
        }
        self._client_stream_handlers: dict[
            str, tuple[type[Any], Callable[[AsyncIterator[Any], Any], Any]]
        ] = {
            "/trtllm.serve_engine.v1.BlobService/UploadBlob": (
                pb.control_pb2.UploadBlobRequest,
                self._blob.UploadBlob,
            ),
        }

    @property
    def port(self) -> int:
        return int(self._cpp.port)

    @property
    def coalesced_frame_count(self) -> int:
        return int(self._cpp.coalesced_frame_count)

    def set_health_state(
        self,
        health_state: int,
        message: str = "",
        transfer_backend: str = "",
        active_handoffs: int = 0,
    ) -> None:
        self._cpp.set_health_state(
            int(health_state),
            str(message),
            str(transfer_backend),
            int(active_handoffs),
        )

    def set_load_snapshot(self, load_proto: Any) -> None:
        self._last_load_proto = load_proto
        self._cpp.set_load_snapshot(load_proto.SerializeToString())

    def sync_disagg_counters_to_load_snapshot(self) -> None:
        """Immediately reflect disagg_counters mutations in the cached C++ LoadInfo snapshot.

        Preserves off-GIL GetLoad serving while ensuring zero-latency visibility of
        accepted_aggregated / accepted_context_only / accepted_generation_only /
        context_done_emitted counters immediately after request acceptance or handoff.
        """
        if self._stopped:
            return
        load = pb.control_pb2.LoadInfo()
        if self._last_load_proto is not None:
            load.CopyFrom(self._last_load_proto)
        else:
            load.sampled_at_unix_nanos = time.time_ns()
        load.inflight_handles = self._session.total_inflight_handles()
        load.dropped_rows = self._session.dropped_rows
        dc = self._session.disagg_counters
        if self._session.capabilities.disagg.transfer_backend or (
            dc.accepted_aggregated
            or dc.accepted_context_only
            or dc.accepted_generation_only
            or dc.context_done_emitted
        ):
            load.disagg.CopyFrom(
                pb.control_pb2.DisaggLoadInfo(
                    accepted_aggregated=dc.accepted_aggregated,
                    accepted_context_only=dc.accepted_context_only,
                    accepted_generation_only=dc.accepted_generation_only,
                    context_done_emitted=dc.context_done_emitted,
                    active_handoffs=dc.active_handoffs,
                    expired_handoffs=dc.expired_handoffs,
                    released_handoffs=dc.released_handoffs,
                    released_undelivered_handoffs=dc.released_undelivered_handoffs,
                    pending_cancelled_handoffs=dc.pending_cancelled_handoffs,
                    consumed_handoffs=dc.consumed_handoffs,
                    failed_handoffs=dc.failed_handoffs,
                    gen_watchdog_fired=dc.gen_watchdog_fired,
                )
            )
        self.set_load_snapshot(load)

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._session_thread = threading.Thread(
            target=self._pump_session_events,
            name="serve-engine-native-session-pump",
            daemon=True,
        )
        self._control_thread = threading.Thread(
            target=self._pump_control_events,
            name="serve-engine-native-control-pump",
            daemon=True,
        )
        self._session_thread.start()
        self._control_thread.start()
        self._load_refresh_task = asyncio.create_task(self._refresh_load_snapshot_loop())

    async def _refresh_load_snapshot_loop(self) -> None:
        """Periodically publish a C++ LoadInfo snapshot so GetLoad serves off-GIL."""
        dummy_ctx = _NativeServicerContext([])
        empty_req = pb.control_pb2.GetLoadRequest()
        while not self._stopped:
            try:
                load = await self._control.GetLoad(empty_req, dummy_ctx)
                if load is not None and not self._stopped:
                    self.set_load_snapshot(load)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("GetLoad snapshot refresh skipped: %s", exc)
            await asyncio.sleep(0.25)

    def _pump_session_events(self) -> None:
        assert self._loop is not None
        while not self._stopped:
            batch = self._cpp.take_session_events(0.2)
            if batch is None:
                break
            if batch:
                try:
                    self._loop.call_soon_threadsafe(self._dispatch_session_events, batch)
                except RuntimeError:
                    break

    def _pump_control_events(self) -> None:
        assert self._loop is not None
        while not self._stopped:
            batch = self._cpp.take_control_events(0.2)
            if batch is None:
                break
            if batch:
                try:
                    self._loop.call_soon_threadsafe(self._dispatch_control_events, batch)
                except RuntimeError:
                    break

    def _dispatch_session_events(
        self, batch: list[tuple[int, int, str, bytes, list[tuple[str, str]]]]
    ) -> None:
        assert self._loop is not None
        mod = self._mod
        for kind, stream_id, _method, payload, metadata in batch:
            if kind == mod.EVT_SESSION_OPENED:
                q_iter = _QueueAsyncIterator(self._loop)
                ctx = _NativeServicerContext(metadata)
                task = self._loop.create_task(self._run_session_stream(stream_id, q_iter, ctx))
                self._session_streams[stream_id] = (q_iter, ctx, task)
            elif kind == mod.EVT_SESSION_MESSAGE:
                entry = self._session_streams.get(stream_id)
                if entry is not None:
                    msg = pb.session_pb2.ClientMessage()
                    msg.ParseFromString(payload)
                    entry[0].push_threadsafe(msg)
            elif kind == mod.EVT_SESSION_CLIENT_EOF:
                entry = self._session_streams.get(stream_id)
                if entry is not None:
                    entry[0].close_threadsafe()
            elif kind == mod.EVT_SESSION_CANCELLED:
                entry = self._session_streams.get(stream_id)
                if entry is not None:
                    entry[1].mark_cancelled()
                    entry[0].close_threadsafe()

    def _dispatch_control_events(
        self, batch: list[tuple[int, int, str, bytes, list[tuple[str, str]]]]
    ) -> None:
        assert self._loop is not None
        mod = self._mod
        for kind, call_id, method, payload, metadata in batch:
            if kind == mod.EVT_UNARY_CALL:
                task = self._loop.create_task(self._run_unary(call_id, method, payload, metadata))
                self._unary_tasks.add(task)
                task.add_done_callback(self._unary_tasks.discard)
            elif kind == mod.EVT_SERVER_STREAM_OPEN:
                ctx = _NativeServicerContext(metadata)
                task = self._loop.create_task(
                    self._run_server_stream(call_id, method, payload, ctx)
                )
                self._server_streams[call_id] = (ctx, task)
            elif kind == mod.EVT_CLIENT_STREAM_MSG:
                entry = self._client_streams.get(call_id)
                if entry is None:
                    q_iter = _QueueAsyncIterator(self._loop)
                    ctx = _NativeServicerContext(metadata)
                    task = self._loop.create_task(
                        self._run_client_stream(call_id, method, q_iter, ctx)
                    )
                    entry = (q_iter, ctx, task)
                    self._client_streams[call_id] = entry
                spec = self._client_stream_handlers.get(method)
                if spec is not None:
                    req = spec[0]()
                    req.ParseFromString(payload)
                    entry[0].push_threadsafe(req)
            elif kind == mod.EVT_CLIENT_STREAM_EOF:
                entry = self._client_streams.get(call_id)
                if entry is not None:
                    entry[0].close_threadsafe()
            elif kind == mod.EVT_CALL_CANCELLED:
                s_entry = self._server_streams.get(call_id)
                if s_entry is not None:
                    s_entry[0].mark_cancelled()
                c_entry = self._client_streams.get(call_id)
                if c_entry is not None:
                    c_entry[1].mark_cancelled()
                    c_entry[0].close_threadsafe()

    async def _run_session_stream(
        self,
        stream_id: int,
        q_iter: _QueueAsyncIterator,
        ctx: _NativeServicerContext,
    ) -> None:
        try:
            async for out_msg in self._session.Stream(q_iter, ctx):
                which = out_msg.WhichOneof("payload")
                if which == "accepted":
                    lim = out_msg.accepted.limits
                    self._cpp.configure_session(
                        stream_id,
                        int(lim.max_rows_per_frame or 4096),
                        int(lim.max_frame_bytes or (16 * 1024 * 1024)),
                        int(lim.merge_unconsumed_frames or 4),
                        int(lim.merge_unconsumed_bytes or (4 * 1024 * 1024)),
                        int(lim.session_hard_unconsumed_bytes or (64 * 1024 * 1024)),
                        int(lim.session_stall_timeout_ms or 30_000),
                    )
                is_frame = which == "frame"
                is_notice = which == "notice"
                is_dead = is_notice and (
                    int(out_msg.notice.kind) == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD
                )
                raw = out_msg.SerializeToString()
                ok = self._cpp.send_session_message(
                    stream_id,
                    raw,
                    is_frame,
                    is_notice,
                    is_dead,
                )
                if not ok:
                    ctx.mark_cancelled()
                    break
            self._cpp.finish_session(stream_id, 0, "")
        except _AbortRpc as exc:
            self._cpp.finish_session(stream_id, _status_code_int(exc.code), exc.details)
        except asyncio.CancelledError:
            self._cpp.finish_session(
                stream_id, _status_code_int(grpc.StatusCode.CANCELLED), "cancelled"
            )
        except Exception as exc:
            logger.exception("Native SessionService.Stream error on stream_id=%s", stream_id)
            self._cpp.finish_session(
                stream_id, _status_code_int(grpc.StatusCode.INTERNAL), str(exc)
            )
        finally:
            q_iter.close_threadsafe()
            self._session_streams.pop(stream_id, None)

    async def _run_unary(
        self,
        call_id: int,
        method: str,
        payload: bytes,
        metadata: list[tuple[str, str]],
    ) -> None:
        spec = self._unary_handlers.get(method)
        if spec is None:
            self._cpp.fail_call(
                call_id,
                _status_code_int(grpc.StatusCode.UNIMPLEMENTED),
                f"unknown method: {method}",
            )
            return
        req_cls, handler = spec
        ctx = _NativeServicerContext(metadata)
        try:
            req = req_cls()
            req.ParseFromString(payload)
            resp = await handler(req, ctx)
            if ctx._code != grpc.StatusCode.OK:
                self._cpp.fail_call(call_id, _status_code_int(ctx._code), ctx._details)
                return
            self._cpp.reply_unary(call_id, resp.SerializeToString())
        except _AbortRpc as exc:
            self._cpp.fail_call(call_id, _status_code_int(exc.code), exc.details)
        except Exception as exc:
            logger.exception("Native unary RPC %s failed", method)
            self._cpp.fail_call(call_id, _status_code_int(grpc.StatusCode.INTERNAL), str(exc))

    async def _run_server_stream(
        self,
        call_id: int,
        method: str,
        payload: bytes,
        ctx: _NativeServicerContext,
    ) -> None:
        try:
            spec = self._server_stream_handlers.get(method)
            if spec is None:
                self._cpp.finish_server_stream(
                    call_id,
                    _status_code_int(grpc.StatusCode.UNIMPLEMENTED),
                    f"unknown method: {method}",
                )
                return
            req_cls, handler = spec
            req = req_cls()
            req.ParseFromString(payload)
            async for item in handler(req, ctx):
                if not self._cpp.send_server_stream(call_id, item.SerializeToString()):
                    ctx.mark_cancelled()
                    break
            self._cpp.finish_server_stream(call_id, 0, "")
        except _AbortRpc as exc:
            self._cpp.finish_server_stream(call_id, _status_code_int(exc.code), exc.details)
        except asyncio.CancelledError:
            self._cpp.finish_server_stream(
                call_id, _status_code_int(grpc.StatusCode.CANCELLED), "cancelled"
            )
        except Exception as exc:
            logger.exception("Native server-stream RPC %s failed", method)
            self._cpp.finish_server_stream(
                call_id, _status_code_int(grpc.StatusCode.INTERNAL), str(exc)
            )
        finally:
            self._server_streams.pop(call_id, None)

    async def _run_client_stream(
        self,
        call_id: int,
        method: str,
        q_iter: _QueueAsyncIterator,
        ctx: _NativeServicerContext,
    ) -> None:
        try:
            spec = self._client_stream_handlers.get(method)
            if spec is None:
                self._cpp.fail_call(
                    call_id,
                    _status_code_int(grpc.StatusCode.UNIMPLEMENTED),
                    f"unknown method: {method}",
                )
                return
            _, handler = spec
            resp = await handler(q_iter, ctx)
            if ctx._code != grpc.StatusCode.OK:
                self._cpp.fail_call(call_id, _status_code_int(ctx._code), ctx._details)
                return
            self._cpp.reply_unary(call_id, resp.SerializeToString())
        except _AbortRpc as exc:
            self._cpp.fail_call(call_id, _status_code_int(exc.code), exc.details)
        except asyncio.CancelledError:
            self._cpp.fail_call(call_id, _status_code_int(grpc.StatusCode.CANCELLED), "cancelled")
        except Exception as exc:
            logger.exception("Native client-stream RPC %s failed", method)
            self._cpp.fail_call(call_id, _status_code_int(grpc.StatusCode.INTERNAL), str(exc))
        finally:
            q_iter.close_threadsafe()
            self._client_streams.pop(call_id, None)

    async def stop(self, grace: float = 5.0) -> None:
        if self._stopped:
            return
        self._stopped = True
        if self._load_refresh_task is not None:
            self._load_refresh_task.cancel()
            await asyncio.gather(self._load_refresh_task, return_exceptions=True)
            self._load_refresh_task = None

        # Close client input iterators cleanly before stopping C++ gRPC server.
        for q_iter, ctx, _task in list(self._session_streams.values()):
            ctx.mark_cancelled()
            q_iter.close_threadsafe()
        for q_iter, ctx, _task in list(self._client_streams.values()):
            ctx.mark_cancelled()
            q_iter.close_threadsafe()
        for ctx, _task in list(self._server_streams.values()):
            ctx.mark_cancelled()

        await asyncio.to_thread(self._cpp.stop, float(grace))

        for t in (self._session_thread, self._control_thread):
            if t is not None and t.is_alive():
                await asyncio.to_thread(t.join, 2.0)

        pending_tasks = (
            [t for _, _, t in self._session_streams.values()]
            + [t for _, t in self._server_streams.values()]
            + [t for _, _, t in self._client_streams.values()]
            + list(self._unary_tasks)
        )
        for t in pending_tasks:
            if not t.done():
                t.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        self._session_streams.clear()
        self._server_streams.clear()
        self._client_streams.clear()
        self._unary_tasks.clear()
        self._terminated.set()

    async def wait_for_termination(self) -> None:
        await self._terminated.wait()


__all__ = [
    "NativeServeEngineTransport",
    "is_native_available",
    "load_native_module",
]
