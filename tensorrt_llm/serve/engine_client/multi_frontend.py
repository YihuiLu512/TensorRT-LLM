# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-frontend SO_REUSEPORT process group for serve_engine.v1 (one SessionService.Stream per frontend)."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import gc
import os
import shutil
import signal
import socket
import sys
import tempfile
import threading
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from tensorrt_llm.logger import logger

from .facade import DEFAULT_CONTROL_TIMEOUT_S, DEFAULT_READY_TIMEOUT_S, ServeEngineLLM

__all__ = [
    "FrontendLaunchConfig",
    "launch_frontends",
    "postproc_share",
]

_FRONTEND_ID_ENV = "TLLM_EXECUTOR_FRONTEND_ID"
_MAX_UNIX_PATH = 107


@dataclasses.dataclass(frozen=True)
class FrontendLaunchConfig:
    """Configuration for launching one or more serve_engine.v1 HTTP frontends."""

    host: str
    port: int
    llm_args: dict[str, Any]
    endpoint: str
    tool_parser: str | None = None
    middleware: Sequence[str] = ()
    chat_template: str | None = None
    served_model_name: str | None = None
    allow_request_chat_template: bool = False
    multimodal_server_config: Any = None
    num_input_processor_workers: int = 8
    num_media_load_workers: int = 8
    ready_timeout: float | None = None
    control_timeout: float | None = None
    report_addr: str | None = None
    server_role: Any = None
    disagg_cluster_config: Any = None
    internal_disagg_auth_key: str | None = None


def postproc_share(total: int, num_frontends: int, frontend_id: int) -> int:
    """Divide `total` postproc workers evenly across `num_frontends` frontends."""
    if total <= 0:
        return 0
    base, extra = divmod(total, num_frontends)
    return max(1, base + (1 if frontend_id < extra else 0))


def _num_frontends(llm_args: dict[str, Any]) -> int:
    value = llm_args.get("num_serve_frontends")
    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"num_serve_frontends must be a positive integer, got {value!r}")
    return value


def _postproc_total(llm_args: dict[str, Any]) -> int:
    value = llm_args.get("num_postprocess_workers")
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"num_postprocess_workers must be a non-negative integer, got {value!r}")
    return value


def _address_family(host: str, port: int) -> socket.AddressFamily:
    addr_info = socket.getaddrinfo(host, port, socket.AF_UNSPEC, socket.SOCK_STREAM)
    if all(info[0] == socket.AF_INET6 for info in addr_info):
        return socket.AF_INET6
    return socket.AF_INET


def _bind_shared_port(host: str, port: int, family: socket.AddressFamily) -> socket.socket:
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        sock.bind((host, port))
    except BaseException:
        sock.close()
        raise
    return sock


def _bind_launcher_socket(ipc_dir: str, uds_name: str) -> tuple[socket.socket, str]:
    path = os.path.join(ipc_dir, uds_name)
    if len(os.fsencode(path)) > _MAX_UNIX_PATH:
        raise RuntimeError(
            f"Launcher Unix socket path {path} exceeds {_MAX_UNIX_PATH} bytes; set TMPDIR shorter."
        )
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind(path)
    except BaseException:
        sock.close()
        raise
    return sock, path


class _SigtermGuard:
    def __init__(self) -> None:
        self.received = False
        self._pid = os.getpid()
        self._task: asyncio.Task[Any] | None = None
        self._previous = signal.signal(signal.SIGTERM, self._handle)

    def cancel_on_signal(self, task: asyncio.Task[Any] | None) -> None:
        self._task = task
        if self.received and task is not None and not task.done():
            task.cancel()

    def stop_cancelling(self) -> None:
        self._task = None

    def installed(self) -> bool:
        return signal.getsignal(signal.SIGTERM) == self._handle

    def _handle(self, signum: int, frame: Any) -> None:
        if os.getpid() != self._pid:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.raise_signal(signal.SIGTERM)
            return
        self.received = True
        if self._task is not None and not self._task.done():
            self._task.cancel()

    def restore(self) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_DFL if self._previous is None else self._previous)


@contextlib.contextmanager
def _stopped_by_sigterm():
    guard = _SigtermGuard()
    try:
        yield guard
    except asyncio.CancelledError:
        if not guard.received:
            raise
    finally:
        guard.restore()
    if guard.received:
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(AttributeError, OSError, ValueError):
                stream.flush()
        signal.raise_signal(signal.SIGTERM)


async def _serve_with_sigterm(
    server: Any,
    config: FrontendLaunchConfig,
    sockets: list[socket.socket],
    sigterm: _SigtermGuard,
) -> None:
    serving = asyncio.ensure_future(server(config.host, config.port, sockets=sockets))
    try:
        while not serving.done() and sigterm.installed():
            await asyncio.sleep(0)
    except BaseException:
        serving.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await serving
        raise
    sigterm.stop_cancelling()
    await serving


async def _finish_shielded(cleanup: Awaitable[None]) -> None:
    task = asyncio.ensure_future(cleanup)
    cancelled = False
    while True:
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                raise
            cancelled = True
        else:
            break
    if cancelled:
        raise asyncio.CancelledError


def _run_event_loop(coro: Awaitable[None]) -> None:
    try:
        import uvloop

        uvloop.run(coro)
    except ImportError:
        asyncio.run(coro)


def launch_frontends(config: FrontendLaunchConfig) -> None:
    """Launch 1 or N SO_REUSEPORT frontends; each frontend holds its own SessionService.Stream."""
    from tensorrt_llm.serve.multi_frontend import LAUNCHER_UDS_ENV

    launcher_uds = os.environ.pop(LAUNCHER_UDS_ENV, None)
    num_frontends = _num_frontends(config.llm_args)
    if launcher_uds is not None:
        _serve_attached(config, num_frontends, launcher_uds)
    elif num_frontends == 1:
        from .launch import launch_engine_client_server

        kwargs: dict[str, Any] = {}
        if config.ready_timeout is not None:
            kwargs["ready_timeout"] = config.ready_timeout
        if config.control_timeout is not None:
            kwargs["control_timeout"] = config.control_timeout
        launch_engine_client_server(
            config.host,
            config.port,
            config.llm_args,
            config.endpoint,
            tool_parser=config.tool_parser,
            middleware=config.middleware,
            chat_template=config.chat_template,
            served_model_name=config.served_model_name,
            allow_request_chat_template=config.allow_request_chat_template,
            multimodal_server_config=config.multimodal_server_config,
            num_input_processor_workers=config.num_input_processor_workers,
            num_media_load_workers=config.num_media_load_workers,
            report_addr=config.report_addr,
            server_role=config.server_role,
            disagg_cluster_config=config.disagg_cluster_config,
            internal_disagg_auth_key=config.internal_disagg_auth_key,
            **kwargs,
        )
    else:
        _serve_launcher(config, num_frontends)


def _build_frontend(
    config: FrontendLaunchConfig,
    *,
    postproc_workers: int,
    serving: Any,
    want_iteration_stats: bool,
    before_server: Callable[[ServeEngineLLM], None] | None = None,
) -> tuple[ServeEngineLLM, Any]:
    from tensorrt_llm.commands.serve import _apply_fastapi_middlewares
    from tensorrt_llm.serve.openai_server import OpenAIServer

    from .launch import adapt_server

    facade = ServeEngineLLM.from_llm_args(
        config.llm_args,
        config.endpoint,
        ready_timeout=(
            DEFAULT_READY_TIMEOUT_S if config.ready_timeout is None else config.ready_timeout
        ),
        control_timeout=(
            DEFAULT_CONTROL_TIMEOUT_S if config.control_timeout is None else config.control_timeout
        ),
        postproc_workers=postproc_workers,
        server_role=config.server_role,
        want_iteration_stats=want_iteration_stats,
    )
    try:
        if before_server is not None:
            before_server(facade)
        server = OpenAIServer(
            generator=facade,
            model=config.served_model_name or config.llm_args["model"],
            tool_parser=config.tool_parser,
            server_role=config.server_role,
            metadata_server_cfg=None,
            disagg_cluster_config=config.disagg_cluster_config,
            multimodal_server_config=config.multimodal_server_config,
            chat_template=config.chat_template,
            allow_request_chat_template=config.allow_request_chat_template,
            input_processor_workers=config.num_input_processor_workers,
            media_load_workers=config.num_media_load_workers,
            internal_disagg_auth_key=config.internal_disagg_auth_key,
            multi_frontend_serving=serving,
        )
        adapt_server(server, facade)
        _apply_fastapi_middlewares(server.app, config.middleware)
    except BaseException:
        with contextlib.suppress(Exception):
            asyncio.run(facade.aclose())
        raise
    return facade, server


def _serve_launcher(config: FrontendLaunchConfig, num_frontends: int) -> None:
    from tensorrt_llm.commands.serve import (
        _diagnose_port_in_use,
        _reserve_multi_frontend_port,
        _share_prometheus_multiproc_dir,
    )
    from tensorrt_llm.serve._frontend_processes import (
        MultiFrontendMode,
        _frontend_affinity_sockets,
        _spawn_frontend_group,
        _terminate_attached_frontends,
        _watch_attached_frontends,
    )
    from tensorrt_llm.serve.multi_frontend import (
        LAUNCHER_UDS_ENV,
        LAUNCHER_UDS_NAME,
        MultiFrontendServing,
    )

    host, port = config.host, config.port
    if port == 0 or config.report_addr:
        raise ValueError(
            f"port=0 and --report_addr require num_serve_frontends=1 (got {num_frontends})"
        )
    os.environ["TRTLLM_RESPONSES_API_DISABLE_STORE"] = "1"
    postproc_total = _postproc_total(config.llm_args)
    family = _address_family(host, port)
    mode = MultiFrontendMode(num_frontends, is_attached_frontend=False)

    with _stopped_by_sigterm() as sigterm, contextlib.ExitStack() as stack:
        ipc_dir = tempfile.mkdtemp(prefix="tllm-se-frontends-")
        stack.callback(shutil.rmtree, ipc_dir, ignore_errors=True)
        stack.enter_context(_reserve_multi_frontend_port(host, port, family))
        sock = stack.enter_context(_bind_shared_port(host, port, family))
        affinity_sock, attached_affinity = stack.enter_context(
            _frontend_affinity_sockets(
                host,
                port,
                family,
                mode,
                config.llm_args.get("serve_frontend_affinity_port_stride"),
                _diagnose_port_in_use,
            )
        )
        uds_sock, uds_path = _bind_launcher_socket(ipc_dir, LAUNCHER_UDS_NAME)
        stack.enter_context(uds_sock)
        facade, server = _build_frontend(
            config,
            postproc_workers=postproc_share(postproc_total, num_frontends, 0),
            serving=MultiFrontendServing(launcher_uds=uds_path, is_launcher=True),
            want_iteration_stats=True,
            before_server=lambda f: _share_prometheus_multiproc_dir(f, ipc_dir),
        )
        sockets = [sock, uds_sock]
        if affinity_sock is not None:
            sockets.append(affinity_sock)

        async def run_launcher() -> None:
            sigterm.cancel_on_signal(asyncio.current_task())
            if os.getenv("TRTLLM_SERVER_DISABLE_GC", "0") == "1":
                gc.disable()
            cancelled = threading.Event()
            spawn_fut: asyncio.Future[Any] | None = None
            children: list[Any] = []
            stop_watch: threading.Event | None = None
            try:
                await facade.start(subscribe_kv_events=True)
                spawn_fut = asyncio.get_running_loop().run_in_executor(
                    None,
                    functools.partial(
                        _spawn_frontend_group,
                        num_frontends,
                        extra_env={LAUNCHER_UDS_ENV: uds_path},
                        cancelled=cancelled,
                        affinity_sockets=attached_affinity,
                    ),
                )
                children = await asyncio.shield(spawn_fut)
                stop_watch = _watch_attached_frontends(children)
                logger.info(
                    f"All {num_frontends} serving frontends are connected to {config.endpoint}; "
                    f"serving on {host}:{port}"
                )
                await _serve_with_sigterm(server, config, sockets, sigterm)
            finally:
                sigterm.stop_cancelling()
                cancelled.set()
                if stop_watch is not None:
                    stop_watch.set()

                async def stop_all() -> None:
                    nonlocal children
                    try:
                        if spawn_fut is not None and not children:
                            await asyncio.wait([spawn_fut])
                            if spawn_fut.exception() is None:
                                children = spawn_fut.result()
                        if children:
                            await asyncio.to_thread(_terminate_attached_frontends, children)
                    finally:
                        await facade.aclose()

                await _finish_shielded(stop_all())

        _run_event_loop(run_launcher())


def _serve_attached(config: FrontendLaunchConfig, num_frontends: int, launcher_uds: str) -> None:
    from tensorrt_llm.commands.serve import _diagnose_port_in_use
    from tensorrt_llm.serve._frontend_processes import (
        MultiFrontendMode,
        _frontend_affinity_sockets,
        _signal_frontend_ready,
    )
    from tensorrt_llm.serve.multi_frontend import MultiFrontendServing

    raw_id = os.environ.get(_FRONTEND_ID_ENV)
    try:
        frontend_id = int(raw_id) if raw_id is not None else -1
    except ValueError:
        frontend_id = -1
    if not (1 <= frontend_id < num_frontends):
        raise ValueError(
            f"Invalid {_FRONTEND_ID_ENV}={raw_id!r} for num_serve_frontends={num_frontends}"
        )
    os.environ["TRTLLM_RESPONSES_API_DISABLE_STORE"] = "1"
    postproc_total = _postproc_total(config.llm_args)
    host, port = config.host, config.port
    launcher_pid = os.getppid()
    family = _address_family(host, port)
    mode = MultiFrontendMode(num_frontends=num_frontends, is_attached_frontend=True)

    with _stopped_by_sigterm() as sigterm, contextlib.ExitStack() as stack:
        sock = stack.enter_context(_bind_shared_port(host, port, family))
        affinity_sock, _ = stack.enter_context(
            _frontend_affinity_sockets(
                host,
                port,
                family,
                mode,
                config.llm_args.get("serve_frontend_affinity_port_stride"),
                _diagnose_port_in_use,
            )
        )
        facade, server = _build_frontend(
            config,
            postproc_workers=postproc_share(postproc_total, num_frontends, frontend_id),
            serving=MultiFrontendServing(
                launcher_uds=launcher_uds, is_launcher=False, launcher_pid=launcher_pid
            ),
            want_iteration_stats=False,
        )
        sockets = [sock]
        if affinity_sock is not None:
            sockets.append(affinity_sock)

        async def run_attached() -> None:
            sigterm.cancel_on_signal(asyncio.current_task())
            if os.getenv("TRTLLM_SERVER_DISABLE_GC", "0") == "1":
                gc.disable()
            try:
                await facade.start(subscribe_kv_events=False)
                _signal_frontend_ready(mode)
                await _serve_with_sigterm(server, config, sockets, sigterm)
            finally:
                sigterm.stop_cancelling()
                await _finish_shielded(facade.aclose())

        _run_event_loop(run_attached())
