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

# Custom Engines Integration & Deployment Guide (`trtllm.engine.v1`)

This guide explains how external inference engines connect to `trtllm-serve` over the single authoritative `trtllm.engine.v1` gRPC protocol (`contracts/engine/v1/*.proto`), and provides concrete build, verification, and deployment instructions for the two reference engines on this PoC branch:

- **`custom_engines/glm-5.3-flash/`** — Pure C++ zero-GIL `glm5-serve-grpc` adaptor (`gRPC CallbackGenericService` + `glm::Engine` / `glm::MockG1Engine`).
- **`custom_engines/qwen3.6-single-engine/`** — Pure Rust zero-GIL `q36-serve-grpc` adaptor (`tonic 0.14` + `protox 0.9` + real `q36-sched::Scheduler` + `q36-model` / `MockExec`).

---

## 1. Architecture Overview

```text
OpenAI HTTP Clients (/v1/completions, /v1/chat/completions, /v1/responses, /health, /metrics)
          │
          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  trtllm-serve Frontend (1..N worker processes, --num_serve_frontends)   │
│  • Chat templates, tokenization, detokenization, reasoning/tool parsers │
│  • Layered client: tensorrt_llm/llmapi/engine_client/grpc/              │
│  • Serving facade: tensorrt_llm/serve/grpc_frontend/                    │
└─────────────────────────────┬───────────────────────────────────────────┘
                              │ gRPC (HTTP/2, trtllm.engine.v1, token-ID wire)
                              │ • SessionService.Stream (bidi columnar Frames)
                              │ • ControlService.{GetInfo,Health,GetLoad,...}
                              │ • grpc.health.v1.Health (liveness/readiness)
          ┌───────────────────┴───────────────────┐
          ▼                                       ▼
┌──────────────────────────────┐       ┌──────────────────────────────────┐
│  glm5-serve-grpc (C++20)     │       │  q36-serve-grpc (Rust tonic)     │
│  • Zero Python / Zero GIL    │       │  • Zero Python / Zero GIL / Zero │
│  • Mode 1: --mock-g1 (CPU)   │       │    external protoc (protox)      │
│  • Mode 2: 4x B200/GB200     │       │  • Mode 1: --mock (real q36-sched│
│    GLM-5.3-Flash (TP4/EP4)   │       │    on CPU)                       │
│                              │       │  • Mode 2: 1x B300/GB300 (sm103a)│
│                              │       │    Qwen3.6-35B-A3B (MXFP8/MXFP4) │
└──────────────────────────────┘       └──────────────────────────────────┘
```

### Key Protocol Invariants (`trtllm.engine.v1`)

1. **Single Authoritative Contract**: Both engines compile directly against `${REPO_ROOT}/contracts/engine/v1/*.proto` (`PROTO_ROOT=${REPO_ROOT}/contracts`) and `${REPO_ROOT}/tensorrt_llm/executor/native/proto/grpc/health/v1/health.proto`. Neither duplicates `.proto` definitions.
2. **Token-ID-Only Wire & Frontend Responsibilities**: Tokenization, detokenization, chat templates, thinking-budget enforcement, reasoning parsers (`glm`, `qwen3_5`), and tool parsers (`qwen3_coder`, etc.) execute in `trtllm-serve`. Custom engines only process `token_ids` and return columnar little-endian `Frame` batches.
3. **Explicit Request Handle Presence & Session-Lifetime Non-Reuse**: `Request.handle` is `optional uint64 handle = 1;` — engines reject missing handles (`ERROR_CODE_INVALID_ARGUMENT`) and reject handle reuse within a session.
4. **Honest `CAP-01..21` Capability Advertisement**: On attach, `trtllm-serve` queries `ControlService.GetInfo`, verifies `CAP-02 TokenizerFingerprint` (SHA-256 over tokenizer files + real `vocab_size`), and fail-fast gates unsupported request features (e.g., `logit_bias`, `logprobs`, `beam_search`, `disagg`) with clean HTTP `400` responses before scheduling.
5. **Standard gRPC Readiness**: Both engines implement `grpc.health.v1.Health` (`""`, `"liveness"`, `"readiness"`, `"inference"`) and `ControlService.Health(probe=true/false)` so load balancers and `trtllm-serve` can gate startup safely.

---

## 2. Building & Deploying `glm-5.3-flash` (C++)

### Prerequisites

- CMake >= 3.24, GCC/Clang with C++20, OpenSSL, Protobuf, and gRPC C++ libraries (either installed under a prefix `-DCMAKE_PREFIX_PATH=<grpc_prefix>` or built via PR-1's FetchContent cache).
- **Mode 2 (GPU) only**: CUDA Toolkit (SM100/SM103 Blackwell), NCCL, CUTLASS (`-DGLM_CUTLASS_DIR=/path/to/cutlass`), and 4×B200/GB200 GPUs for `GLM-5.3-Flash`.

### Mode 1: Host-Only CPU Build & Verification (No GPU Required)

```bash
# 1. Configure & build host-only glm5-serve-grpc + C++ unit tests
cmake -S custom_engines/glm-5.3-flash/adaptor -B build-glm5-host \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="${GRPC_PREFIX}" \
  -DGLM_SERVE_ENGINE_HOST_ONLY=ON
cmake --build build-glm5-host -j "$(nproc)"

# 2. Verify zero libpython linkage
ldd build-glm5-host/glm5-serve-grpc | grep -i python && exit 1 || echo "Zero libpython OK"

# 3. Run C++ unit tests
./build-glm5-host/test_min_tokens
./build-glm5-host/test_glm_serve_engine_cpp

# 4. Launch host-only mock engine and attach trtllm-serve
./build-glm5-host/glm5-serve-grpc \
  --mock-g1 \
  --config glm_mock_config.json \
  --host 127.0.0.1 \
  --port 50051 &

trtllm-serve /path/to/tokenizer_dir \
  --host 127.0.0.1 \
  --port 8000 \
  --engine-endpoint 127.0.0.1:50051
```

### Mode 2: Real 4×B200 / GB200 GPU Build & Deployment (`GLM-5.3-Flash`)

```bash
# 1. Build libglm5_core.a (or reuse a prebuilt static library)
cmake -S custom_engines/glm-5.3-flash -B build-glm5-core \
  -DCMAKE_BUILD_TYPE=Release \
  -DGLM_CUTLASS_DIR=/path/to/cutlass
cmake --build build-glm5-core --target glm5_core -j "$(nproc)"

# 2. Build glm5-serve-grpc linked with libglm5_core.a
cmake -S custom_engines/glm-5.3-flash/adaptor -B build-glm5-gpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="${GRPC_PREFIX}" \
  -DGLM5_CORE_LIB="$(pwd)/build-glm5-core/libglm5_core.a"
cmake --build build-glm5-gpu -j "$(nproc)"

# 3. Write engine config JSON (example: 4x B200 TP4/EP4)
cat > glm5_gpu_config.json <<'JSON'
{
  "model": "/path/to/GLM-5.3-Flash",
  "served_model_name": "GLM-5.3-Flash",
  "model_dir": "/path/to/GLM-5.3-Flash",
  "tokenizer_dir": "/path/to/GLM-5.3-Flash",
  "reasoning_parser": "glm",
  "engine_config": {
    "model_dir": "/path/to/GLM-5.3-Flash",
    "tp_size": 4,
    "ep_size": 4,
    "kv_cache_free_gpu_memory_fraction": 0.6,
    "enable_chunked_prefill": true,
    "enable_block_reuse": true,
    "max_batch_size": 64,
    "max_num_tokens": 8192,
    "max_seq_len": 32768
  }
}
JSON

# 4. Start GLM-5.3-Flash gRPC engine
./build-glm5-gpu/glm5-serve-grpc \
  --config glm5_gpu_config.json \
  --host 127.0.0.1 \
  --port 50051 &

# 5. Attach trtllm-serve frontend (optionally scale out with --num_serve_frontends 4)
trtllm-serve /path/to/GLM-5.3-Flash \
  --host 0.0.0.0 \
  --port 8000 \
  --reasoning_parser glm \
  --num_serve_frontends 4 \
  --engine-endpoint 127.0.0.1:50051
```

---

## 3. Building & Deploying `qwen3.6-single-engine` (Rust)

### Prerequisites

- Rust >= 1.85 toolchain (`cargo` + `rustc`; verified with Rust 1.100.1). **No external `protoc` binary required** — `adaptor/build.rs` compiles `contracts/engine/v1/*.proto` purely in Rust via `protox` + `tonic-prost-build`.
- **Mode 2 (GPU) only**: Single NVIDIA B300/GB300 (`sm_103a`) or Rubin (`sm_107a`) GPU, CUDA 13.4+ toolkit, BF16 `Qwen3.6-35B-A3B` checkpoint, and prebuilt or freshly compiled `q36k` cubin bundle (`Q36K_CUBIN_DIR`).

### Mode 1: Host-Only CPU Build & Verification (Real `q36-sched::Scheduler`, No GPU Required)

```bash
cd custom_engines/qwen3.6-single-engine

# 1. Run pure-Rust unit & gRPC integration tests (real paged-KV / prefix-cache scheduler + tonic server)
cargo test -p q36-sched -p q36-serve-grpc

# 2. Build release binary
cargo build --release -p q36-serve-grpc

# 3. Verify zero libpython linkage
ldd target/release/q36-serve-grpc | grep -i python && exit 1 || echo "Zero libpython OK"

# 4. Run cross-language Python engine_client <-> Rust q36-serve-grpc interop test
python3 tests/adaptor/test_python_interop.py target/release/q36-serve-grpc

# 5. Launch host-only mock engine and attach trtllm-serve
./target/release/q36-serve-grpc \
  --mock \
  --model /path/to/Qwen3.6-35B-A3B \
  --host 127.0.0.1 \
  --port 50052 &

trtllm-serve /path/to/Qwen3.6-35B-A3B \
  --host 127.0.0.1 \
  --port 8001 \
  --reasoning_parser qwen3_5 \
  --tool_parser qwen3_coder \
  --engine-endpoint 127.0.0.1:50052
```

### Mode 2: Real 1×B300 / GB300 (`sm_103a`) GPU Build & Deployment (`Qwen3.6-35B-A3B`)

```bash
cd custom_engines/qwen3.6-single-engine

# 1. Build sm_103a cubin bundle (once per CUDA/GPU arch)
Q36K_CUBIN_ARCH=103a bash csrc/cubins/build.sh /path/to/q36-cubins-sm103a

# 2. Build GPU-enabled q36-serve-grpc binary
Q36K_CUBIN_DIR=/path/to/q36-cubins-sm103a \
  cargo build --release -p q36-serve-grpc --features gpu

# 3. Start Qwen3.6-35B-A3B gRPC engine (on 1x B300/GB300 GPU)
./target/release/q36-serve-grpc \
  --model /path/to/Qwen3.6-35B-A3B \
  --host 127.0.0.1 \
  --port 50052 &

# 4. Attach trtllm-serve frontend
trtllm-serve /path/to/Qwen3.6-35B-A3B \
  --host 0.0.0.0 \
  --port 8000 \
  --reasoning_parser qwen3_5 \
  --tool_parser qwen3_coder \
  --num_serve_frontends 4 \
  --engine-endpoint 127.0.0.1:50052
```

> **Note**: Qwen3.6 inherits Qwen3.5's chat template (pre-injecting `<think>\n` into the assistant prompt), so `--reasoning_parser qwen3_5` is required for clean `reasoning_content` / `content` separation.

---

## 4. Verifying a Live Deployment

Once `trtllm-serve --engine-endpoint <host:port>` is healthy:

```bash
# 1. Health & server metadata
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/v1/models | jq .

# 2. Non-streaming chat completion
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "/path/to/model",
    "messages": [{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
    "max_tokens": 64,
    "temperature": 0.0
  }' | jq .

# 3. Streaming SSE completion
curl -sN http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "/path/to/model",
    "messages": [{"role": "user", "content": "Count from 1 to 5."}],
    "max_tokens": 32,
    "temperature": 0.0,
    "stream": true
  }'

# 4. Verify capability-gated rejection (e.g., unsupported logit_bias returns HTTP 400)
curl -i -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "/path/to/model",
    "messages": [{"role": "user", "content": "Hi"}],
    "max_tokens": 8,
    "logit_bias": {"10": 0.5}
  }'
```

---

## 5. Verified End-to-End Matrix (Measured)

Both custom engines have been verified end-to-end against `trtllm-serve` (`--num_serve_frontends 2`, `--engine-endpoint <host:port>`) in both Mode 1 (CPU host-only) and Mode 2 (real Blackwell GPU):

| Engine | Mode & Hardware | Build & Native Tests | Live `trtllm-serve` HTTP E2E Coverage |
|---|---|---|---|
| **`glm-5.3-flash`** (C++20) | Mode 1 — CPU host-only (`--mock-g1`) | `glm5-serve-grpc` (zero `libpython`), `test_min_tokens`, `test_glm_serve_engine_cpp` PASS | `/health`, `/v1/models`, `/server_info` (`kind=trtllm.engine.v1`), `/v1/completions` (non-stream + SSE parity), `/v1/chat/completions` (non-stream + SSE), stop sequence trim, `logit_bias` -> HTTP 400 capability gate, client cancel & recovery, `/metrics`, 8 concurrent requests, clean `SIGTERM` (`rc=0`) |
| **`glm-5.3-flash`** (C++20) | Mode 2 — 4×B200 (TP4/EP4, `max_seq_len=32768`, `block_reuse=true`) | `libglm5_core.a` + `glm5-serve-grpc` (zero `libpython`); 82.4 GB/rank, 102,184 KV pages, 128 KDA snapshots, 16 decode graphs × 4 ranks | All checks PASS with `--reasoning_parser glm`: greedy `/v1/completions` + SSE 25-chunk exact parity (`0.142s`), `/v1/chat/completions` `17 * 23` -> `reasoning_content` + `**391**` (non-stream + 48-chunk SSE), stop `"Paris."`, `logit_bias` -> HTTP 400, cancel/recover, `/metrics`, 8 concurrent requests, clean `SIGTERM` (`rc=0`) |
| **`qwen3.6-single-engine`** (Rust) | Mode 1 — CPU host-only (`--mock`, real `q36-sched::Scheduler`) | `cargo test -p q36-sched -p q36-serve-grpc` PASS; `q36-serve-grpc` (zero `libpython`); `test_python_interop.py` (CAP-02 fingerprint, streaming `END_ID`, multi-token stop, prefix cache 256 tokens, unsupported rejection, `GetIterationStats`) PASS | All 10 HTTP checks PASS with 2 frontends (`--reasoning_parser qwen3_5 --tool_parser qwen3_coder`), clean `SIGTERM` |
| **`qwen3.6-single-engine`** (Rust) | Mode 2 — 1×B300 PCIe (`sm_103a`, `nsm=80`, MXFP4-A8 + MTP MXFP8) | `sm_103a` cubin bundle + `q36-serve-grpc --features gpu` (zero `libpython`); 52.9s weight load + 128 decode graphs | All 11 HTTP checks PASS with `--reasoning_parser qwen3_5 --tool_parser qwen3_coder`: greedy `/v1/completions` + SSE 25-chunk exact parity (`0.104s`), `/v1/chat/completions` `17 * 23` -> `reasoning_content` + `391` (non-stream + 149-chunk SSE), stop `"Paris,"`, prefix cache hit (`cached_tokens=512 / 604`), `logit_bias` -> HTTP 400, cancel/recover, `/metrics`, 8 concurrent requests, clean `SIGTERM` |

---

## 6. Onboarding a New Custom Engine (Checklist)

1. Place source under `custom_engines/<your-engine>/` with `README.md`, `adaptor/`, engine core, and `tests/adaptor/`.
2. Compile directly against `${REPO_ROOT}/contracts/engine/v1/*.proto` (`PROTO_ROOT=${REPO_ROOT}/contracts`) and `tensorrt_llm/executor/native/proto/grpc/health/v1/health.proto` — never copy `.proto` files.
3. Implement `ControlService.GetInfo` (honest `CAP-01..21` + `CAP-02 TokenizerFingerprint`), `ControlService.Health`, `ControlService.GetLoad` (with `sampled_at_unix_nanos`), `grpc.health.v1.Health`, and `SessionService.Stream` (O1 `SubmitAck` fence before output rows, explicit `Request.handle` presence & non-reuse, columnar `Frame`, `CancelBatch`, `consumed_frame_seq` backpressure).
4. Provide **Mode 1** (host-only CPU mock + native unit tests + cross-language Python `engine_client` interop test) and **Mode 2** (real GPU serving via `trtllm-serve <model> --engine-endpoint <host:port>`).
5. Keep core `tensorrt_llm/` and `cpp/` 100% isolated from `custom_engines/` (no imports, links, or wheel packaging).
