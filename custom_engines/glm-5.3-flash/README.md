<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# GLM-5.3-Flash Custom Engine

This directory integrates the GLM-5.3-Flash inference engine with TensorRT-LLM's OpenAI serving frontend (`trtllm-serve`) via the `trtllm.engine.v1` (v1.1) gRPC protocol using a pure C++ Callback gRPC server (`glm5-serve-grpc`, zero Python / zero GIL).

## Directory Structure

```text
custom_engines/glm-5.3-flash/
├── README.md
├── CMakeLists.txt                  # Builds libglm5_core.a (and optional _glm5 test bindings)
├── adaptor/                        # Pure C++ gRPC adaptor and GPU-less mock engine
│   ├── CMakeLists.txt              # Standalone or in-tree CMake (reuses repo .proto files)
│   ├── engine_port.h               # C++ EnginePort abstraction (glm::Engine / glm::MockG1Engine)
│   ├── main.cpp                    # glm5-serve-grpc standalone executable
│   ├── protocol.h / protocol.cpp   # Capabilities builder, request validator, columnar Frame codec
│   ├── server.h / server.cpp       # gRPC CallbackGenericService (Session/Control/Health)
│   └── mock/                       # GPU-less fixed-beat mock engine (MockG1Engine)
├── csrc/                           # Upstream GLM-5.3-Flash C++/CUDA core and kernels
├── third_party/                    # Vendored FlashMLA headers, nlohmann/json.hpp, fetch_third_party.sh
├── reference/                      # PyTorch reference helpers used by kernel unit tests
└── tests/                          # Consolidated unit and engine tests
    ├── adaptor/                    # Host-only C++ unit tests (gRPC server + min_tokens helpers)
    └── *.py / check_*.cu           # Upstream kernel & engine unit/accuracy tests
```

- `adaptor/` reuses the repository's single authoritative protocol definitions at `contracts/engine/v1` (via `PROTO_ROOT=${TEKIT_ROOT}/contracts`) and the bundled standard health contract at `tensorrt_llm/executor/native/proto/grpc/health/v1/health.proto` (both overridable via `-DPROTO_ROOT` and `-DHEALTH_PROTO_DIR`).
- Engine sources (`csrc/`, `third_party/`, `reference/ref_model.py`, `tests/*.py`, `tests/check_*.cu`, `CMakeLists.txt`) are imported from upstream GLM-5.3-Flash (`bb604172c9fb0e0283827fffb234ffa09c933baf`) flattened directly under `custom_engines/glm-5.3-flash/` (with `dev/fetch_third_party.sh` moved into `third_party/`). Non-essential standalone Python serving, microbenchmarks, profiling scripts, and cluster-specific shell scripts (`python/`, `examples/`, `tests/server/`, `tests/bench_*`, `tests/prof_*`, `dev/*`) are omitted.

## Minimal Delta vs Upstream GLM-5.3-Flash

Only 9 modified files and 1 new header are applied on top of upstream GLM-5.3-Flash:

1. `CMakeLists.txt`: Gates the pybind11 `_glm5` module behind `-DGLM_BUILD_PYBIND=ON` (default `OFF`, needed only for Python kernel/engine unit tests) and adds `-DGLM_CUTLASS_DIR` override (defaulting to `third_party/cutlass`).
2. `csrc/min_tokens.h` (new): Host-only helpers (`kMaxMinTokensBanIds`, `min_tokens_ban_ids`, `append_min_tokens_bans`) shared between `glm::Engine` and `adaptor/protocol.cpp`.
3. `csrc/engine.h`: Exposes `Engine::fatal_error()`, `Engine::host_pages()`, per-request `ban_ids` for `min_tokens`, and `shutdown_called_` guard.
4. `csrc/engine.cpp`: Populates `min_tokens` ban lists during request admission and scheduling, aggregates across DP ranks, falls back to eager execution in `pad_for_graph()` when logit bans are active, and ensures `Engine::shutdown()` joins all worker threads even after a fatal scheduler exception.
5. `csrc/model.h` & `csrc/model.cpp`: Allocates/uploads device `min_tokens` ban buffers (`ban_dev_`, `dp_ban_dev_`), invokes `k::ban_logits` before sampling, and passes `sg_ws_floats` for deterministic `fp8_small` split-K.
6. `csrc/kernels/sampling.h` & `csrc/kernels/sampling.cu`: Adds `k::ban_logits` kernel and excludes `-INFINITY` masked logits during sampling.
7. `csrc/kernels/fp8_small.h` & `csrc/kernels/fp8_small.cu`: Deterministic split-K partial reduction (replaces arrival-order `atomicAdd`) for reproducible greedy decoding.

## Building

### Prerequisites

- CMake >= 3.24, C++20 compiler, OpenSSL, Protobuf, and gRPC C++ development libraries (e.g., passed via `-DCMAKE_PREFIX_PATH=<grpc_prefix>`).
- For GPU builds (`glm5_core`): CUDA Toolkit (SM100/SM103), NCCL, and CUTLASS (default `third_party/cutlass`, fetchable via `third_party/fetch_third_party.sh`, or passed via `-DGLM_CUTLASS_DIR=/path/to/cutlass`).
- For optional Python kernel/engine unit tests under `tests/`: `pybind11` and `-DGLM_BUILD_PYBIND=ON` (outputs `_glm5*.so` to `python/glm5_serve/` by default or `-DGLM_LIB_OUT=<dir>`).

### Mode 1: Host-Only CPU Build (MockG1Engine + Adaptor C++ Unit Tests)

Builds `glm5-serve-grpc` (with `--mock-g1`), `test_glm_serve_engine_cpp`, and `test_min_tokens` without CUDA or `glm5_core`:

```bash
cmake -S custom_engines/glm-5.3-flash/adaptor -B build-glm5-host \
  -DCMAKE_PREFIX_PATH="${GRPC_PREFIX}" \
  -DGLM_SERVE_ENGINE_HOST_ONLY=ON
cmake --build build-glm5-host -j

./build-glm5-host/test_min_tokens
./build-glm5-host/test_glm_serve_engine_cpp
```

### Mode 2: Standalone Adaptor Against Prebuilt `libglm5_core.a`

Build `libglm5_core.a` once from `custom_engines/glm-5.3-flash/`, then link `glm5-serve-grpc` against it:

```bash
cmake -S custom_engines/glm-5.3-flash -B build-glm5-core \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-glm5-core --target glm5_core -j

cmake -S custom_engines/glm-5.3-flash/adaptor -B build-glm5-grpc \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="${GRPC_PREFIX}" \
  -DGLM5_CORE_LIB="$(pwd)/build-glm5-core/libglm5_core.a"
cmake --build build-glm5-grpc -j
```

To also build `_glm5` for running the kernel/engine unit tests in `tests/`:

```bash
cmake -S custom_engines/glm-5.3-flash -B build-glm5-core \
  -DCMAKE_BUILD_TYPE=Release \
  -DGLM_BUILD_PYBIND=ON
cmake --build build-glm5-core -j
python3 custom_engines/glm-5.3-flash/tests/test_ops.py
```

> Note on `min_tokens` and CUDA graphs: when any request in a decode step has active `min_tokens` logit bans (`in.bans` non-empty), `Engine::pad_for_graph()` falls back to eager (non-overlapped) execution for that step. For fixed-output-length throughput benchmarks, set `ignore_eos=true` with empty `stop.sequences` rather than `min_tokens == max_tokens` so CUDA graphs and overlap scheduling stay active.

## Launching with `trtllm-serve`

Start the standalone C++ gRPC engine server (GPU example for 4x B200):

```bash
./build-glm5-grpc/glm5-serve-grpc \
  --host 127.0.0.1 \
  --port 50051 \
  --config '{"model_dir": "/path/to/glm-5.3-flash", "tp_size": 4, "max_batch_size": 256, "max_seq_len": 8192}'
```

For CPU-only end-to-end testing with `MockG1Engine`:

```bash
./build-glm5-host/glm5-serve-grpc \
  --mock-g1 \
  --host 127.0.0.1 \
  --port 50051 \
  --config '{"model_dir": "/path/to/tokenizer", "mock_step_ms": 2.0, "mock_tokens_per_step": 1, "max_seq_len": 8192}'
```

Then connect the TensorRT-LLM OpenAI frontend to the running engine endpoint:

```bash
trtllm-serve /path/to/glm-5.3-flash \
  --host 0.0.0.0 \
  --port 8000 \
  --reasoning_parser glm \
  --engine-endpoint 127.0.0.1:50051
```

Key `trtllm-serve` flags when attaching to `glm5-serve-grpc`:

- `--engine-endpoint <host:port>`: Target `trtllm.engine.v1` gRPC endpoint exposed by `glm5-serve-grpc`.
- `--reasoning_parser glm`: Enables GLM reasoning-tag parsing on the frontend (custom engines transmit token IDs only).
- `--num_serve_frontends <N>`: Optional multi-process frontend fan-out (each frontend process opens its own `SessionService.Stream` to `glm5-serve-grpc`).
- `--tool_parser <parser>`: Optional tool-call parser on the frontend when serving tool-calling requests.
