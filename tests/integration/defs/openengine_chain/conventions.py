# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Names the harness shares with the serving front end, the engines and job scripts."""

# Selects the chain: unset or empty runs the single in-process server.
ENV_CHAIN = "TRTLLM_TEST_OPENENGINE_CHAIN"
CHAIN_NONE = "none"
CHAIN_TRTLLM = "trtllm"
CHAIN_GLM = "glm"
CHAIN_DS = "ds"
CHAINS = (CHAIN_TRTLLM, CHAIN_GLM, CHAIN_DS)

# Selects the gRPC protocol used by the chain ("openengine" default, or "serve_engine").
ENV_PROTOCOL = "TRTLLM_TEST_CHAIN_PROTOCOL"
PROTOCOL_OPENENGINE = "openengine"
PROTOCOL_SERVE_ENGINE = "serve_engine"
PROTOCOLS = (PROTOCOL_OPENENGINE, PROTOCOL_SERVE_ENGINE)

# Selects how RemoteOpenAIServer starts the server of an aggregated test: unset or empty
# starts one server; "disagg" starts a context worker and a generation worker, each
# through the chain when one is selected (the glm chain refuses it), and a disaggregated
# server in front of them (a trtllm-llmapi-launch server is not moved: it starts as
# before without a chain, and is refused with one).
ENV_TOPOLOGY = "TRTLLM_TEST_OPENENGINE_TOPOLOGY"
TOPOLOGY_DISAGG = "disagg"

# Command prefix of the glm engine; required when the chain is "glm".
ENV_GLM_SERVE_CMD = "TRTLLM_TEST_GLM_SERVE_CMD"

# Command prefix of the ds engine (dsv4-serve); required when the chain is "ds".
ENV_DS_SERVE_CMD = "TRTLLM_TEST_DS_SERVE_CMD"

# Where the harness writes the inner pytest junit files and per-process logs.
ENV_RESULTS_DIR = "TRTLLM_OPENENGINE_RESULTS_DIR"

# The four names below repeat tensorrt_llm/grpc/openengine_conventions.py, so the
# harness imports without TensorRT-LLM; a WT-01 unit test checks that they match.
# Directory where each front-end process writes <pid>.json with its counter.
ENV_COUNTER_DIR = "TRTLLM_OPENENGINE_COUNTER_DIR"
# Field of <pid>.json, of a running front end's answer and of /server_info's "engine" block.
FRONTEND_COUNTER_FIELD = "generate_sent"
# Field of <pid>.json naming the abstract Unix socket a running front end answers on.
FRONTEND_COUNTER_ADDRESS_FIELD = "address"
# Key of the engine's GetLoad().attributes.
ENGINE_COUNTER_KEY = "trtllm.counters.generate_received"

# Module name of the pytest plugin; the harness refuses to start a chain without it.
PLUGIN_MODULE = "openengine_chain.pytest_plugin"
