# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Protocol contracts for TensorRT-LLM serve <-> engine communication.

Keep this package root strictly lazy so importing tensorrt_llm does not load protobuf/gRPC.
"""
