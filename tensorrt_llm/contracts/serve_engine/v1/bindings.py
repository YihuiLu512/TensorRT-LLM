# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stable internal facade for trtllm.serve_engine.v1 (protocol v1.1) bindings."""

from __future__ import annotations

import json
import warnings
from importlib.resources import files

_MANIFEST = json.loads(
    files("tensorrt_llm.contracts.serve_engine.v1")
    .joinpath("manifest.json")
    .read_text(encoding="utf-8")
)
PROTOCOL_MAJOR = int(_MANIFEST["protocol_version"]["major"])
PROTOCOL_MINOR = int(_MANIFEST["protocol_version"]["minor"])
TREE_DIGEST = str(_MANIFEST["tree_digest"])

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"^Protobuf gencode version .* at trtllm/serve_engine/v1/[A-Za-z0-9_]+\.proto\.",
        category=UserWarning,
    )
    from tensorrt_llm.contracts._generated.serve_engine.v1 import (
        capabilities_pb2,
        common_pb2,
        control_pb2,
        control_pb2_grpc,
        disagg_pb2,
        output_pb2,
        request_pb2,
        session_pb2,
        session_pb2_grpc,
        stats_pb2,
    )

__all__ = [
    "PROTOCOL_MAJOR",
    "PROTOCOL_MINOR",
    "TREE_DIGEST",
    "capabilities_pb2",
    "common_pb2",
    "control_pb2",
    "control_pb2_grpc",
    "disagg_pb2",
    "output_pb2",
    "request_pb2",
    "session_pb2",
    "session_pb2_grpc",
    "stats_pb2",
]
