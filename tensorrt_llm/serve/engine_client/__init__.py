# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Protocol v1 (trtllm.serve_engine.v1) gRPC frontend client package.

Lazy exports ensure importing `tensorrt_llm.serve.engine_client` does not eagerly load
heavy gRPC / protobuf / LLM stacks on unrelated paths (such as VisualGen).
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "BlobClient",
    "CapabilityCache",
    "ControlClient",
    "EngineClientError",
    "EngineProtocolError",
    "EngineRequestError",
    "EngineStartupError",
    "EngineUnsupportedError",
    "FrameDecoder",
    "FrontendLaunchConfig",
    "PostprocPool",
    "RequestMapper",
    "RequestStream",
    "ServeEngineLLM",
    "ServeEngineRequestOutput",
    "SessionClient",
    "ThinkingBudgetMonitor",
    "ThinkingBudgetSpec",
    "adapt_server",
    "disaggregated_params_to_proto",
    "launch_engine_client_server",
    "launch_frontends",
    "resolve_thinking_budget_spec",
    "signed_handoff_to_disaggregated_params",
]

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "BlobClient": (".blobs", "BlobClient"),
    "CapabilityCache": (".capabilities", "CapabilityCache"),
    "ControlClient": (".control", "ControlClient"),
    "EngineClientError": (".errors", "EngineClientError"),
    "EngineProtocolError": (".errors", "EngineProtocolError"),
    "EngineRequestError": (".errors", "EngineRequestError"),
    "EngineStartupError": (".errors", "EngineStartupError"),
    "EngineUnsupportedError": (".errors", "EngineUnsupportedError"),
    "FrameDecoder": (".frame_decoder", "FrameDecoder"),
    "FrontendLaunchConfig": (".multi_frontend", "FrontendLaunchConfig"),
    "PostprocPool": (".postproc_pool", "PostprocPool"),
    "RequestMapper": (".request_mapper", "RequestMapper"),
    "RequestStream": (".session", "RequestStream"),
    "ServeEngineLLM": (".facade", "ServeEngineLLM"),
    "ServeEngineRequestOutput": (".facade", "ServeEngineRequestOutput"),
    "SessionClient": (".session", "SessionClient"),
    "ThinkingBudgetMonitor": (".thinking_budget", "ThinkingBudgetMonitor"),
    "ThinkingBudgetSpec": (".thinking_budget", "ThinkingBudgetSpec"),
    "adapt_server": (".launch", "adapt_server"),
    "disaggregated_params_to_proto": (".handoff", "disaggregated_params_to_proto"),
    "launch_engine_client_server": (".launch", "launch_engine_client_server"),
    "launch_frontends": (".multi_frontend", "launch_frontends"),
    "resolve_thinking_budget_spec": (".thinking_budget", "resolve_thinking_budget_spec"),
    "signed_handoff_to_disaggregated_params": (
        ".handoff",
        "signed_handoff_to_disaggregated_params",
    ),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
