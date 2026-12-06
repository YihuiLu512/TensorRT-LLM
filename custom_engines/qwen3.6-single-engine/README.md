<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Qwen3.6-Single-Engine Custom Engine (`q36-serve-grpc`)

Exploratory pure-Rust integration of `qwen3.6-single-engine` (`q36`, v0.3.0) with TensorRT-LLM's serving frontend (`trtllm-serve`) over the `trtllm.engine.v1` (v1.1) gRPC protocol — zero Python, zero GIL, zero FFI, zero `q36-text` detokenization in the engine.

## Directory Structure

```text
custom_engines/qwen3.6-single-engine/
├── Cargo.toml                 # Workspace (default-members = host-only: q36-sched + adaptor)
├── Cargo.lock                 # Reuses q36's locked tonic 0.14 / prost 0.14 / protox 0.9 / tokio 1.54
├── README.md
├── adaptor/                   # Pure-Rust trtllm.engine.v1 (v1.1) gRPC server (`q36-serve-grpc`)
│   ├── build.rs               # Pure-Rust `protox` + `tonic-prost-build` (zero `protoc` binary needed)
│   ├── src/
│   │   ├── lib.rs             # Generated `trtllm.engine.v1` bindings & shared constants
│   │   ├── sha256.rs          # Pure-Rust SHA-256 (CAP-02 canonical TokenizerFingerprint)
│   │   ├── capabilities.rs    # CAP-01..21 capability builder + disk metadata loader
│   │   ├── validate.rs        # Strict request validator + off-engine-thread block hashing
│   │   ├── frame.rs           # Little-endian columnar Frame encoder & backlog row merger
│   │   ├── engine_loop.rs     # Step-batch engine loop (`EngineExec` trait; bypasses per-req fan-out)
│   │   ├── mock.rs            # Pure-CPU `MockExec` running on the real `q36-sched::Scheduler`
│   │   ├── session.rs         # `SessionService.Stream` (O1 fence, 16K EngineSlotTable, 48B hot struct, rolling stop window)
│   │   ├── control.rs         # `ControlService` + `BlobService` (UNIMPLEMENTED)
│   │   ├── server.rs          # `tonic` server with `TCP_NODELAY`, 4 MiB/16 MiB HTTP/2 windows & `grpc.health.v1`
│   │   ├── main.rs            # `q36-serve-grpc` standalone CLI (Mode 1 CPU mock & Mode 2 GPU)
│   │   └── bin/
│   │       └── q36_adaptor_bench.rs # Microbench, NullEngine saturation, 6 E2E scenarios & 4-stage profiler
│   └── tests/
│       └── serve_engine_integration.rs  # Pure-CPU Rust end-to-end tonic tests
├── crates/
│   ├── q36-sched/             # Pure-CPU zero-dep scheduler + prefix cache + GDN checkpoints
│   ├── q36-cuda/              # CUDA runtime/driver FFI (only compiled with `--features gpu`)
│   ├── q36k/                  # Kernel host launcher + embedded cubins (`--features gpu`)
│   └── q36-model/             # Qwen3.6-35B-A3B executor, CUDA graphs, MTP (`--features gpu`)
├── csrc/                      # Kernel CUDA sources & cubin bundle build scripts (`sm_103a` / `sm_107a`)
├── python/cutedsl/            # CuTe DSL kernel generators for `sm_103a` / `sm_107a` bundle builds
└── tests/
    └── adaptor/
        └── test_python_interop.py       # Python `trtllm.engine.v1` client <-> Rust `q36-serve-grpc` test
```

## Key Architectural Choices

1. **Direct Step-Batch `Frame` Pipeline (Zero Per-Request Channel Fan-Out)**:
   Upstream `q36-server` runs a `dispatcher` thread that shatters each step's `Vec<Event>` into per-request `UnboundedSender<ReqEvent>` channels for vLLM's one-stream-per-request gRPC API. `adaptor/src/engine_loop.rs` bypasses that completely: the `q36-engine` thread sends one `StepBatch` per iteration directly to the `trtllm.engine.v1` router, which groups rows by `session_id` and encodes a single little-endian columnar `Frame` per step.
2. **Zero `protoc` & Zero CUDA for Mode 1**:
   - `adaptor/build.rs` uses `protox` (already locked in `q36`'s `Cargo.lock`) to parse the repository's single authoritative `.proto` files at `contracts/engine/v1/*.proto` (`PROTO_ROOT=contracts`) directly into a `FileDescriptorSet` — no external `protoc` binary is required.
   - `q36-cuda`, `q36k`, and `q36-model` are optional dependencies behind `--features gpu`, so Mode 1 builds and tests with **zero CUDA toolkit, zero GPU, and zero cubins**, while still running the **real** `q36-sched::Scheduler` (paged KV, content-addressed prefix cache, chunked prefill, preemption, MTP verification).
3. **Minimal Upstream Engine Delta**:
   - Only one 15-line helper (`q36_sched::prompt_fits_kv()`) was extracted in `crates/q36-sched/src/sched.rs` so oversized prompts are rejected cleanly in `SubmitAck.rejected(ERROR_CODE_CONTEXT_TOO_LONG)` before admission instead of silently aborting inside `Scheduler::add_request()`.
   - `q36-text` and `vllm-proto` are omitted completely because tokenization, detokenization, chat templates, reasoning parsing (`qwen3_5`), and tool-call parsing (`qwen3_coder`) live in `trtllm-serve`.
4. **Truthful CAP-01..21 & Exact Parameter Semantics**:
   - Native `presence_penalty` (`RANGE`), `repetition_penalty` (`RANGE (0, +inf)`), `temperature`, `top_k` (`0 -> -1` disabled, never defaulted to 20), `top_p` (unset -> `1.0`, never `0.95`), and `SEED_SCOPE_PER_REQUEST` (bitwise batch-independent RNG).
   - `output.logprobs` (`max_top_k` unset), `min_p`/`frequency_penalty`/`min_tokens` (`NO_EFFECT_ONLY`), disaggregation (`PHASE_AGGREGATED` only -> `ERROR_CODE_DISAGG_UNAVAILABLE`).
   - Multi-token `stop.sequences` matched in adaptor + `engine.abort()`, single-token stops + `end_id` pushed down to `q36-sched::Request.stop_token_ids`.

## Integration Boundary vs `glm-5.3-flash`

Both `glm-5.3-flash` and `qwen3.6-single-engine` include a full continuous-batching scheduler with prefix caching; the visible structural difference comes from upstream packaging:

- **`glm-5.3-flash` (Black-Box `EnginePort` Wrapper)**: Upstream bundles scheduling, KV/prefix cache, multi-GPU TP/EP/ADP4 coordination, NCCL, and model execution inside `glm::Engine` (`csrc/engine.cpp`). Its C++ adaptor (`glm5-serve-grpc`) wraps `glm::Engine` externally via `add_request()` / `abort_request()` / `get_responses()`, so Mode 1 host-only builds (no CUDA/NCCL) substitute a synthetic `MockG1Engine` / `NullEngine`.
- **`qwen3.6-single-engine` (Direct `q36-sched` + `EngineExec` Loop)**: Upstream separates the single-GPU scheduler into a zero-CUDA pure-Rust crate (`crates/q36-sched`). `q36-serve-grpc` drops upstream `q36-server`/`dispatcher`/`q36-text` and runs the step loop (`Scheduler::schedule -> EngineExec::execute -> Scheduler::update -> FlatStepEvents`) directly inside `adaptor/src/engine_loop.rs`. As a result, Mode 1 host-only builds exercise the **real** `q36-sched::Scheduler` (paged KV, 128-token prefix tree, chunked prefill, preemption, GDN checkpoints, MTP=5) with only a mock executor, and require only a single 15-line upstream helper (`prompt_fits_kv()`).

## Building & Testing

Requires Rust `1.99.1` (matching `q36` `container/build-engine.sh`).

### Mode 1: Host-Only CPU Build (Zero CUDA, Zero Cubins)

```bash
cd custom_engines/qwen3.6-single-engine
cargo test -p q36-sched -p q36-serve-grpc
cargo build --release -p q36-serve-grpc
```

Cross-language Python `trtllm.engine.v1` client ↔ Rust `q36-serve-grpc` test:

```bash
python3 custom_engines/qwen3.6-single-engine/tests/adaptor/test_python_interop.py \
  custom_engines/qwen3.6-single-engine/target/release/q36-serve-grpc
```

### Mode 2: Real Single-GPU Build (GB300 `sm_103a` or Rubin `sm_107a`)

Requires CUDA 13.4+ toolkit and either a prebuilt cubin bundle (`Q36K_CUBIN_DIR`) or building `sm_103a` cubins on a GB300 node (`Q36K_CUBIN_ARCH=103a bash csrc/cubins/build.sh /path/to/cubins`):

```bash
cd custom_engines/qwen3.6-single-engine
Q36K_CUBIN_DIR=/path/to/cubins \
  cargo build --release -p q36-serve-grpc --features gpu
```

Launch `q36-serve-grpc` and attach `trtllm-serve`:

```bash
./target/release/q36-serve-grpc \
  --model /path/to/Qwen3.6-35B-A3B \
  --host 127.0.0.1 \
  --port 50051

trtllm-serve /path/to/Qwen3.6-35B-A3B \
  --host 0.0.0.0 \
  --port 8000 \
  --reasoning_parser qwen3_5 \
  --tool_parser qwen3_coder \
  --num_serve_frontends 4 \
  --engine-endpoint 127.0.0.1:50051
```

> Note: Qwen3.6 inherits Qwen3.5's chat template (pre-injecting `<think>\n` into the assistant prompt prefix), so `--reasoning_parser qwen3_5` (`reasoning_at_start=True`) is required for clean `reasoning_content` / `content` separation, and `adaptor/src/capabilities.rs` declares `reasoning_parser = "qwen3_5"` by default.

## Adaptor Host-CPU Optimizations (P0–P3+) & Benchmarks

All adaptor hot-path optimizations are strictly contained inside `adaptor/src/` (zero changes to `q36-sched` / `q36-model` hot paths):

- **Compact `FrameRow`**: `RowTokens` 8-token inline buffer (0 heap allocs for steady-state decode and MTP=5 up to 6 tokens/step) + `Option<Box<pb::RowExtra>>`.
- **Single-Pass Raw-Pointer `encode_frame_reuse`**: Native little-endian slice copy, uniform 1-token `all_single_tok` zero-branch steady-state path, and `SessionInner::recycled_rows` capacity reuse.
- **Lock-Off Encoding & Batched Submit**: 3-stage lock-off `pop_next_server_message`, 4-pass lock-batched `handle_submit_batch` with `Cmd::SubmitBatch` / `Cmd::AbortBatch`, single-session fast path in `handle_step_batch`, on-demand `RawIterStats::to_proto`, rolling tail window for streaming stop-sequence matching, and 1s-throttled `gpu_mem_usage_bytes`.
- **Cache-Line Hot/Cold Split & Direct Slot Indexing**: 48-byte hot `InflightRequest` + `Box<InflightCold>`, 16,384-slot `EngineSlotTable` direct-indexed ring (`ring[eid & 16383]` + `foldhash` overflow).
- **Zero Cross-Thread Free Contention (`FlatStepEvents`)**: Flattens `q36-sched::Scheduler::update()`'s `Vec<Event>` into 4 contiguous slabs on the `q36-engine` thread so all per-request `Vec<u32>` buffers return immediately to their allocating thread's tcache (cutting Stage 2 at B=1024 from `300.5 µs` to `31.0 µs`, **9.7×**).
- **HTTP/2 Flow-Control Tuning**: `http2_adaptive_window(true)`, 4 MiB stream / 16 MiB connection windows, and 256-slot session channel.

Run the pure-CPU benchmark suite (microbench + real `q36-sched` NullEngine saturation + 6 E2E scenarios + 4-stage `AdaptorStageMetrics` profiler):

```bash
cargo run --release -p q36-serve-grpc --bin q36-adaptor-bench -- --label FINAL_OPT --runs 5 --json /path/to/out.json
```

Verified 5-run median on `oci-jhb-slurm-1` (`aarch64` CPU node, real `q36-sched` + `FastNullExec`):

| Benchmark | BASE | Final (P3+) | Speedup / Delta |
|---|---:|---:|---:|
| `build+drop_rows (B=1024, 1tok)` | 153.68 µs | **9.20 µs** | **16.7×** (-94.0%) |
| `encode_frame (B=1024, 1tok)` | 368.72 µs | **40.08 µs** | **9.2×** (-89.1%) |
| `NullEngine B=256 (T=256)` | 351.3 µs/step (728.7K tok/s) | **119.7 µs/step (2.14M tok/s)** | **2.93×** · Wire P50 `32.2 µs` |
| `NullEngine B=512 (T=256)` | 686.7 µs/step (745.6K tok/s) | **203.4 µs/step (2.52M tok/s)** | **3.38×** · Wire P50 `37.4 µs` |
| `NullEngine B=1024 (T=256)` | 1288.3 µs/step (794.9K tok/s) | **477.2 µs/step (2.15M tok/s)** | **2.70×** · Wire P50 `56.4 µs` (-99.7%) |
| `Adaptor Pure CPU (B=1024, S1–S4)` | 354.3 µs (OPT2 baseline) | **44.6 µs (43.6 ns/row)** | **7.94×** (-87.4%) |
| `Scenario B (B=256 + 4 stops)` | 351.7 µs/step | **112.5 µs/step** | **3.13×** · Wire P50 `35.2 µs` |
| `Scenario F (B=256 backlog-merge)` | 318.4 µs/step (37 frames) | **101.4 µs/step (256 frames)** | **3.14×** · zero backlog |

## Verified 1×GB300 Real-GPU & Full-Stack `trtllm-serve` Results

Validated on `oci-jhb-slurm-1` (1×NVIDIA GB300 284 GB `sm_103a`, full `q36k` + CuTe DSL cubin bundle, `Qwen3.6-35B-A3B` MXFP4-A8 MoE + FP8 KV + CUDA Graphs) rebased onto `internal/feat/custom_engine_integration`:

- **Correctness**: CAP-02 `TokenizerFingerprint` exact match vs HF `AutoTokenizer`, `Health(probe=true)` live GPU probe, bit-exact greedy repeatability, non-streaming parity, multi-token stop sequences, `1,408 / 1,503` token prefix-cache hit, zero-leak `CancelBatch`, `qwen3_5` reasoning split, `qwen3_coder` structured tool calls, and **20/20 (100%)** on multi-step math sanity eval via `/v1/chat/completions`.
- **Direct gRPC (`T=128`, `MTP=0` vs `MTP=5`)**:
  - `B=1`: `675.9` → **`2,079.7 tok/s`** (**3.08×**, 78.5% acceptance / 4.92 tok/step, TTFT `5.0 ms`)
  - `B=64`: `13,534.7` → **`24,906.5 tok/s`** (**1.84×**)
  - `B=192`: `23,410.1` → **`38,056.8 tok/s`** (**1.63×**)
- **Head-to-Head Same-GPU A/B: Upstream Native `q36-engine` vs Integrated (`T=512`, `MTP=5`, identical `ISL=58` prompts)**:

| Batch | Arm A: Native `q36-engine` | Arm B1: Direct `q36-serve-grpc` | Arm B2: `trtllm-serve` FE=4 | Arm B2: `trtllm-serve` FE=8 | Engine Tokio CPU (Native → Integrated) | `gpu_idle` P50 |
|---|---:|---:|---:|---:|---:|---:|
| `B=1` | 1,285.8 tok/s | **1,287.4** (100.1%) | 1,282.1 (99.7%) | 1,277.0 (99.3%) | `0 → 0 ms` | `0.003 ms` |
| `B=16` | 9,335.3 tok/s | **9,359.1** (100.3%) | 9,124.1 (97.7%) | 8,736.9 (93.6%) | `10 → 10 ms` | `0.003 ms` |
| `B=64` | 24,007.6 tok/s | 23,940.8 (99.7%) | 23,584.5 (98.2%) | 23,720.6 (98.8%) | `110 → 10 ms` (**11×↓**) | `0.003 ms` |
| `B=192` | 38,896.2 tok/s | **40,069.4** (**103.0%**) | **39,019.9** (100.3%) | **38,965.2** (100.2%) | `340 → 10 ms` (**34×↓**) | `0.003 ms` |
| `B=256` | 41,989.6 tok/s | **45,072.4** (**107.3%**) | **43,982.1** (**104.8%**) | **44,036.7** (**104.9%**) | `400 → 30 ms` (**13.3×↓**) | `0.003 ms` |

  > Why integrated beats upstream native `q36-engine` at `B=192..256`: upstream `q36-engine` fans every step's events through `dispatcher` into `B` per-request mpsc channels + `B` Axum SSE tasks (`400 ms` / `12.8%` tokio CPU at `B=256`), whereas our columnar single-`Frame`-per-step `q36-serve-grpc` + `FlatStepEvents` uses only `30 ms` (`1.03%` core), leaving `gpu_idle = 0.003 ms` and making even the full Python `trtllm-serve` stack (`FE=8`) +4.9% faster than native `q36-engine`.

- **CPU-Only Full-Stack Scaling (`trtllm-serve` `FE=1/4/8/16` + `q36-serve-grpc --mock`, `step=0ms`, `T=512` SSE, 12-proc client, `SO_REUSEPORT` spread)**:

| Config (`T=512` SSE) | `FE=1` | `FE=4` | `FE=8` | `FE=16` | `FE=16 / FE=1` | Adaptor Share of Total CPU |
|---|---:|---:|---:|---:|---:|---:|
| `spec=5, C=192` | 76,041 tok/s | 212,808 tok/s | 336,720 tok/s | **566,955 tok/s** | **7.46×** (`TTFT 31.7ms`) | **0.50%–4.73%** |
| `spec=5, C=256` | 69,615 tok/s | 265,060 tok/s | 329,670 tok/s | **632,847 tok/s** | **9.09×** (`TTFT 61.1ms`) | **2.45%–5.15%** |
| `spec=0, C=192` | 27,863 tok/s | 25,391 tok/s | 108,821 tok/s | **180,230 tok/s** | **6.47×** (`TTFT 46.3ms`) | **2.79%–4.80%** |
| `spec=0, C=256` | 29,012 tok/s | 33,053 tok/s | 120,246 tok/s | **181,209 tok/s** | **6.25×** (`TTFT 179.1ms`) | **4.42%–5.50%** |

  > At **632.8K tok/s** (`FE=16`, `spec=5`, equivalent to ~14× saturated GB300 GPUs), a single Rust `q36-serve-grpc` adaptor instance still consumes only `0.72` core (**5.15%** of total full-stack CPU).
