# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch OpenAIServer backed by a remote serve_engine.v1 engine (--engine-endpoint)."""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import socket
from collections.abc import Sequence
from typing import Any

from .facade import DEFAULT_CONTROL_TIMEOUT_S, DEFAULT_READY_TIMEOUT_S, ServeEngineLLM, adapt_server

__all__ = [
    "adapt_server",
    "launch_engine_client_server",
]

logger = logging.getLogger(__name__)


def _bind_socket(host: str, port: int) -> socket.socket:
    addr_info = socket.getaddrinfo(host, port, socket.AF_UNSPEC, socket.SOCK_STREAM)
    family = (
        socket.AF_INET6 if all(info[0] == socket.AF_INET6 for info in addr_info) else socket.AF_INET
    )
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
    except OSError as exc:
        sock.close()
        raise RuntimeError(f"Failed to bind socket to {host}:{port}: {exc}") from exc
    except BaseException:
        sock.close()
        raise
    return sock


def launch_engine_client_server(
    host: str,
    port: int,
    llm_args: dict[str, Any],
    endpoint: str,
    *,
    tool_parser: str | None = None,
    middleware: Sequence[str] = (),
    chat_template: str | None = None,
    served_model_name: str | None = None,
    allow_request_chat_template: bool = False,
    multimodal_server_config: Any = None,
    num_input_processor_workers: int = 8,
    num_media_load_workers: int = 8,
    ready_timeout: float = DEFAULT_READY_TIMEOUT_S,
    control_timeout: float = DEFAULT_CONTROL_TIMEOUT_S,
    report_addr: str | None = None,
    server_role: Any = None,
    disagg_cluster_config: Any = None,
    internal_disagg_auth_key: str | None = None,
) -> None:
    """Serve OpenAI HTTP API over protocol v1 (trtllm.serve_engine.v1) against `endpoint`.

    Connects without loading local model weights or starting an in-process executor.
    Supports aggregated (case-01/02) and disaggregated ctx/gen worker (case-03/04) modes.
    """
    import click

    from tensorrt_llm.commands.serve import _apply_fastapi_middlewares, _publish_bound_address
    from tensorrt_llm.serve.openai_server import OpenAIServer

    if port == 0 and not report_addr and not disagg_cluster_config:
        raise click.UsageError(
            "--port 0 requires --report_addr or disagg_cluster_config so clients know the port"
        )
    try:
        facade = ServeEngineLLM.from_llm_args(
            llm_args,
            endpoint,
            ready_timeout=ready_timeout,
            control_timeout=control_timeout,
            server_role=server_role,
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc

    sockets: list[socket.socket] | None = None
    try:
        server = OpenAIServer(
            generator=facade,
            model=served_model_name or llm_args["model"],
            tool_parser=tool_parser,
            server_role=server_role,
            metadata_server_cfg=None,
            disagg_cluster_config=disagg_cluster_config,
            multimodal_server_config=multimodal_server_config,
            chat_template=chat_template,
            allow_request_chat_template=allow_request_chat_template,
            input_processor_workers=num_input_processor_workers,
            media_load_workers=num_media_load_workers,
            internal_disagg_auth_key=internal_disagg_auth_key,
        )
        adapt_server(server, facade)
        _apply_fastapi_middlewares(server.app, middleware)

        if report_addr or port == 0:
            sock = _bind_socket(host, port)
            try:
                port = sock.getsockname()[1]
                if report_addr:
                    _publish_bound_address(report_addr, host, port)
            except BaseException:
                sock.close()
                raise
            sockets = [sock]
    except BaseException:
        asyncio.run(facade.aclose())
        raise

    async def _run() -> None:
        if os.getenv("TRTLLM_SERVER_DISABLE_GC", "0") == "1":
            gc.disable()
        try:
            await facade.start(wait_ready=True, subscribe_kv_events=True)
            logger.info("Serving serve_engine.v1 engine at %s on %s:%d", endpoint, host, port)
            await server(host, port, sockets=sockets)
        finally:
            await facade.aclose()

    try:
        try:
            import uvloop

            uvloop.run(_run())
        except ImportError:
            asyncio.run(_run())
    finally:
        for sock in sockets or ():
            sock.close()
