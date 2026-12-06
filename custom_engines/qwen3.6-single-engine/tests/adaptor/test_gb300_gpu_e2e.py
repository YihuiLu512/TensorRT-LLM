#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real GB300 GPU E2E correctness & performance validation for Qwen3.6-35B-A3B (`q36-serve-grpc`).

Covers:
  1. Direct gRPC real-GPU E2E (MTP=0 and MTP=5):
     - ControlService.GetInfo + CAP-02 TokenizerFingerprint match against HF AutoTokenizer
     - Health(probe=true) live 1-token GPU probe
     - Deterministic greedy parity check between MTP=0 and MTP=5 (and repeat-run bit-exactness)
     - Streaming & non-streaming generation, English + coding + Chinese prompts
     - Multi-token stop sequence handling & EOS stop reporting
     - Prefix cache reuse (`cached_tokens >= 128` on repeated long prefix)
     - Mid-stream CancelBatch + GetIterationStats
  2. Real-GPU concurrency benchmark sweep (`B = 1, 16, 64, 192`, `MTP=0` and `MTP=5`):
     - Wall throughput (tok/s), per-request tok/s, TTFT, step ITL
     - Per-thread CPU split from `/proc/<server_pid>/task/*/stat` (`q36-engine` vs tokio/gRPC adaptor)
     - MTP acceptance rate & average tokens/step from `GetIterationStats`
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import grpc
from transformers import AutoTokenizer

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.llmapi.engine_client.grpc import (
    CapabilityCache,
    ControlClient,
    SessionClient,
    compare_tokenizer_fingerprint,
    compute_local_tokenizer_fingerprint,
)


def _read_proc_thread_cpu_ticks(pid: int) -> dict[str, int]:
    """Read utime+stime (clock ticks) grouped into 'engine' vs 'adaptor' for a server PID."""
    engine_ticks = 0
    adaptor_ticks = 0
    task_dir = Path(f"/proc/{pid}/task")
    if not task_dir.is_dir():
        return {"engine_ticks": 0, "adaptor_ticks": 0}
    for tid_dir in task_dir.iterdir():
        stat_p = tid_dir / "stat"
        try:
            raw = stat_p.read_text()
            rparen = raw.rfind(")")
            lparen = raw.find("(")
            if lparen < 0 or rparen < 0:
                continue
            comm = raw[lparen + 1 : rparen]
            fields = raw[rparen + 2 :].split()
            utime = int(fields[11])
            stime = int(fields[12])
            ticks = utime + stime
            if comm == "q36-engine" or comm.startswith("q36-"):
                engine_ticks += ticks
            else:
                adaptor_ticks += ticks
        except OSError:
            continue
    return {"engine_ticks": engine_ticks, "adaptor_ticks": adaptor_ticks}


def _ticks_to_ms(ticks: int) -> float:
    hz = os.sysconf("SC_CLK_TCK")
    return (ticks / float(hz)) * 1000.0


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _make_req(
    prompt_ids: list[int],
    max_tokens: int,
    *,
    temperature: float = 0.0,
    seed: int = 42,
    streaming: bool = True,
    ignore_eos: bool = False,
    end_id: int | None = 248046,
    stop_sequences: list[list[int]] | None = None,
) -> Any:
    sampling = pb.request_pb2.SamplingParams(
        temperature=temperature,
        seed=seed,
    )
    stop_kwargs: dict[str, Any] = {
        "max_tokens": max_tokens,
        "ignore_eos": ignore_eos,
    }
    if end_id is not None:
        stop_kwargs["end_id"] = end_id
    if stop_sequences:
        stop_kwargs["sequences"] = [
            pb.common_pb2.TokenSeq(tokens=seq) for seq in stop_sequences
        ]
    return pb.request_pb2.Request(
        prompt_tokens=prompt_ids,
        streaming=streaming,
        sampling=sampling,
        stop=pb.request_pb2.StopParams(**stop_kwargs),
    )


async def _collect_request(stream: Any) -> dict[str, Any]:
    tokens: list[int] = []
    finish = 0
    stop_index = -1
    cached_tokens = 0
    t_start = time.monotonic()
    t_first: float | None = None
    step_times: list[float] = []
    async for row in stream:
        now = time.monotonic()
        if row.tokens:
            if t_first is None:
                t_first = now
            step_times.append(now)
            tokens.extend(int(t) for t in row.tokens)
        if row.finish:
            finish = int(row.finish)
        if row.stop_index >= 0:
            stop_index = int(row.stop_index)
        if row.cached_tokens:
            cached_tokens = max(cached_tokens, int(row.cached_tokens))
    t_end = time.monotonic()
    itls_ms = [
        (step_times[i] - step_times[i - 1]) * 1000.0
        for i in range(1, len(step_times))
    ]
    return {
        "tokens": tokens,
        "finish": finish,
        "stop_index": stop_index,
        "cached_tokens": cached_tokens,
        "ttft_ms": ((t_first - t_start) * 1000.0) if t_first is not None else 0.0,
        "total_ms": (t_end - t_start) * 1000.0,
        "itls_ms": itls_ms,
    }


async def _start_server(
    binary: str,
    model_dir: str,
    num_spec: int,
    max_model_len: int,
    max_running: int,
    extra_args: list[str],
    log_path: Path,
    step_trace_path: Path | None,
) -> tuple[subprocess.Popen[str], str, Path]:
    tmp = Path(tempfile.mkdtemp(prefix=f"q36_gpu_spec{num_spec}_"))
    addr_file = tmp / "addr.txt"
    cmd = [
        binary,
        "--model",
        model_dir,
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--report-addr",
        str(addr_file),
        "--max-model-len",
        str(max_model_len),
        "--num-spec",
        str(num_spec),
        "--max-running",
        str(max_running),
        "--max-seqs",
        str(max(256, max_running)),
        "--graph-precapture-max-b",
        "64",
    ]
    if step_trace_path is not None:
        cmd.extend(["--step-trace", str(step_trace_path)])
    cmd.extend(extra_args)

    log_f = log_path.open("w", encoding="utf-8")
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    deadline = t0 + 480.0
    while not addr_file.is_file():
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text(encoding="utf-8")[-4000:]
            raise RuntimeError(
                f"q36-serve-grpc (num_spec={num_spec}) exited early rc={proc.returncode}:\n{tail}"
            )
        if time.monotonic() > deadline:
            proc.terminate()
            log_f.close()
            raise TimeoutError("Timed out waiting for q36-serve-grpc startup (>480s)")
        await asyncio.sleep(0.5)
    endpoint = addr_file.read_text(encoding="utf-8").strip()
    print(f"[gpu-e2e] num_spec={num_spec} ready at {endpoint} in {time.monotonic() - t0:.1f}s", flush=True)
    return proc, endpoint, tmp


def _stop_server(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


async def _run_correctness_and_bench(
    endpoint: str,
    server_pid: int,
    tokenizer: Any,
    model_dir: str,
    num_spec: int,
    batches: list[int],
    bench_max_tokens: int,
) -> dict[str, Any]:
    channel = grpc.aio.insecure_channel(
        endpoint,
        options=[
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
        ],
    )
    results: dict[str, Any] = {"num_spec": num_spec, "correctness": {}, "benchmarks": []}
    try:
        control = ControlClient(channel)
        assert await control.is_grpc_ready()
        assert await control.is_grpc_live()

        info = await control.get_info()
        caps = info.capabilities
        local_fp = compute_local_tokenizer_fingerprint(tokenizer, model_dir=model_dir)
        mismatches = compare_tokenizer_fingerprint(local_fp, caps.tokenizer)
        print(
            f"[spec={num_spec}] Capabilities: engine={caps.model.engine_name} "
            f"arch={caps.model.architecture} vocab={caps.model.vocab_size} "
            f"max_seq={caps.model.max_seq_len} max_batch={caps.model.max_batch_size} "
            f"kv_blocks={caps.kv.total_blocks} host_blocks={caps.kv.host_blocks} "
            f"spec_max_draft={caps.spec.max_draft_len} fp_mismatches={[str(m) for m in mismatches]}",
            flush=True,
        )
        assert not mismatches, f"CAP-02 fingerprint mismatch: {[str(m) for m in mismatches]}"
        assert caps.spec.max_draft_len == num_spec, (
            f"expected max_draft_len={num_spec}, got {caps.spec.max_draft_len}"
        )

        # Health(probe=true) live GPU 1-token probe
        h_resp = await control.health(probe=True)
        print(
            f"[spec={num_spec}] Health(probe=true): state={h_resp.state} "
            f"checks={[(c.name, c.ok) for c in h_resp.checks]}",
            flush=True,
        )
        assert h_resp.state == pb.control_pb2.HEALTH_STATE_SERVING
        assert any(c.name == "inference_probe" and c.ok for c in h_resp.checks)

        cap_cache = CapabilityCache(caps)
        session = SessionClient(
            channel,
            capabilities=cap_cache,
            frontend_label=f"gb300-e2e-spec{num_spec}",
            want_iteration_stats=True,
        )
        await session.open()
        try:
            # 1. Greedy generation checks (English + code + Chinese)
            prompts_text = [
                "The capital of France is",
                "Write a Python function to compute the nth Fibonacci number iteratively:\n```python\ndef fib(n: int) -> int:\n",
                "请用一句话解释什么是快速排序算法：",
            ]
            greedy_outputs = []
            for idx, ptext in enumerate(prompts_text):
                pids = tokenizer.encode(ptext, add_special_tokens=False)
                st = session.submit(_make_req(pids, max_tokens=64, temperature=0.0, seed=1234))
                out = await _collect_request(st)
                decoded = tokenizer.decode(out["tokens"], skip_special_tokens=False)
                print(
                    f"[spec={num_spec}] Greedy[{idx}]: {len(out['tokens'])} tok, "
                    f"ttft={out['ttft_ms']:.1f}ms, total={out['total_ms']:.1f}ms, "
                    f"finish={out['finish']} -> {decoded[:120]!r}",
                    flush=True,
                )
                assert len(out["tokens"]) > 0
                greedy_outputs.append({
                    "prompt": ptext,
                    "prompt_ids": pids,
                    "tokens": out["tokens"],
                    "text": decoded,
                    "finish": out["finish"],
                    "ttft_ms": round(out["ttft_ms"], 2),
                    "total_ms": round(out["total_ms"], 2),
                })

            # Repeat prompt 0 to verify deterministic greedy repeatability
            st_rep = session.submit(
                _make_req(greedy_outputs[0]["prompt_ids"], max_tokens=64, temperature=0.0, seed=1234)
            )
            out_rep = await _collect_request(st_rep)
            greedy_repeat_exact = out_rep["tokens"] == greedy_outputs[0]["tokens"]
            print(f"[spec={num_spec}] Greedy repeat bit-exact: {greedy_repeat_exact}", flush=True)
            assert greedy_repeat_exact, "Greedy repeat diverged!"

            # 2. Non-streaming check
            st_ns = session.submit(
                _make_req(greedy_outputs[0]["prompt_ids"], max_tokens=32, temperature=0.0, streaming=False)
            )
            out_ns = await _collect_request(st_ns)
            assert out_ns["tokens"] == greedy_outputs[0]["tokens"][: len(out_ns["tokens"])], (
                "Non-streaming tokens differ from streaming greedy prefix"
            )
            print(f"[spec={num_spec}] Non-streaming exact match ({len(out_ns['tokens'])} tok)", flush=True)

            # 3. Multi-token stop sequence check
            ref_toks = greedy_outputs[0]["tokens"]
            stop_seq = ref_toks[8:10] if len(ref_toks) >= 12 else ref_toks[:2]
            st_stop = session.submit(
                _make_req(
                    greedy_outputs[0]["prompt_ids"],
                    max_tokens=64,
                    temperature=0.0,
                    stop_sequences=[stop_seq],
                )
            )
            out_stop = await _collect_request(st_stop)
            print(
                f"[spec={num_spec}] Multi-token stop_seq={stop_seq}: got {len(out_stop['tokens'])} tok "
                f"finish={out_stop['finish']} stop_index={out_stop['stop_index']}",
                flush=True,
            )
            assert out_stop["finish"] == pb.common_pb2.FINISH_REASON_STOP_SEQUENCE
            assert out_stop["stop_index"] == 0
            assert out_stop["tokens"][-len(stop_seq) :] == stop_seq

            # 4. Prefix cache reuse check (> 512 tokens shared prefix)
            long_prefix = " ".join(
                f"Section {i}: TensorRT-LLM custom engine integration with Qwen3.6 hybrid GDN and attention."
                for i in range(60)
            )
            p1_ids = tokenizer.encode(long_prefix + "\nQuestion 1: Summarize Section 10.", add_special_tokens=False)
            p2_ids = tokenizer.encode(long_prefix + "\nQuestion 2: Summarize Section 20.", add_special_tokens=False)
            st_p1 = session.submit(_make_req(p1_ids, max_tokens=16, temperature=0.0))
            out_p1 = await _collect_request(st_p1)
            st_p2 = session.submit(_make_req(p2_ids, max_tokens=16, temperature=0.0))
            out_p2 = await _collect_request(st_p2)
            print(
                f"[spec={num_spec}] Prefix cache: p1_len={len(p1_ids)} cached={out_p1['cached_tokens']}, "
                f"p2_len={len(p2_ids)} cached={out_p2['cached_tokens']}",
                flush=True,
            )
            assert out_p2["cached_tokens"] >= 128, (
                f"Expected prefix cache hit >= 128 tokens, got {out_p2['cached_tokens']}"
            )

            # 5. Mid-stream CancelBatch check
            st_cancel = session.submit(
                _make_req(greedy_outputs[1]["prompt_ids"], max_tokens=256, temperature=0.0, ignore_eos=True)
            )
            got_before_cancel = 0
            async for row in st_cancel:
                got_before_cancel += len(row.tokens)
                if got_before_cancel >= 4:
                    session.cancel(st_cancel.handle)
                    break
            async for _ in st_cancel:
                pass
            await asyncio.sleep(0.25)
            load = await control.get_load()
            print(
                f"[spec={num_spec}] CancelBatch ok (got {got_before_cancel} tok before cancel, "
                f"load.running_requests={load.running_requests}, load.queued_requests={load.queued_requests}, "
                f"inflight_handles={load.inflight_handles})",
                flush=True,
            )
            assert load.running_requests == 0 and load.queued_requests == 0 and load.inflight_handles == 0

            results["correctness"] = {
                "capabilities": {
                    "engine_name": caps.model.engine_name,
                    "architecture": caps.model.architecture,
                    "vocab_size": caps.model.vocab_size,
                    "max_seq_len": caps.model.max_seq_len,
                    "max_batch_size": caps.model.max_batch_size,
                    "tokens_per_block": caps.kv.tokens_per_block,
                    "total_blocks": caps.kv.total_blocks,
                    "host_blocks": caps.kv.host_blocks,
                    "spec_max_draft_len": caps.spec.max_draft_len,
                },
                "health_probe_ready": True,
                "cap02_fingerprint_exact": True,
                "greedy_repeat_exact": greedy_repeat_exact,
                "non_streaming_exact": True,
                "multi_token_stop_exact": True,
                "prefix_cache_prompt_len": len(p2_ids),
                "prefix_cache_hit_tokens": out_p2["cached_tokens"],
                "cancel_batch_ok": True,
                "greedy_outputs": greedy_outputs,
            }

            # 6. Real GB300 GPU concurrency benchmark sweep
            base_tokens = tokenizer.encode(
                "Explain the architecture and performance trade-offs of sparse Mixture-of-Experts "
                "transformers combined with gated linear recurrence layers on modern accelerators. " * 6,
                add_special_tokens=False,
            )[:120]

            # Warmup B=16 so CUDA graphs settle
            w_streams = [
                session.submit(_make_req(base_tokens + [100 + i], max_tokens=32, temperature=0.0, ignore_eos=True))
                for i in range(16)
            ]
            await asyncio.gather(*(_collect_request(s) for s in w_streams))
            session.drain_iteration_stats()

            for b in batches:
                reqs = [
                    _make_req(
                        base_tokens + [1000 + b * 1000 + i, 2000 + (i % 97)],
                        max_tokens=bench_max_tokens,
                        temperature=0.0,
                        ignore_eos=True,
                    )
                    for i in range(b)
                ]
                session.drain_iteration_stats()
                cpu_before = _read_proc_thread_cpu_ticks(server_pid)
                t0 = time.monotonic()
                streams = [session.submit(r) for r in reqs]
                outs = await asyncio.gather(*(_collect_request(s) for s in streams))
                wall_s = time.monotonic() - t0
                cpu_after = _read_proc_thread_cpu_ticks(server_pid)
                iter_stats = session.drain_iteration_stats()

                total_gen_toks = sum(len(o["tokens"]) for o in outs)
                ttfts = [o["ttft_ms"] for o in outs]
                all_itls = [x for o in outs for x in o["itls_ms"]]

                engine_cpu_ms = _ticks_to_ms(cpu_after["engine_ticks"] - cpu_before["engine_ticks"])
                adaptor_cpu_ms = _ticks_to_ms(cpu_after["adaptor_ticks"] - cpu_before["adaptor_ticks"])
                wall_ms = wall_s * 1000.0

                n_iters = len(iter_stats)
                draft_sum = sum(
                    s.spec_decoding.num_draft_tokens
                    for s in iter_stats
                    if s.HasField("spec_decoding")
                )
                acc_sum = sum(
                    s.spec_decoding.num_accepted_tokens
                    for s in iter_stats
                    if s.HasField("spec_decoding")
                )
                iter_lat_ms = [s.iter_latency_ms for s in iter_stats if s.iter_latency_ms > 0]
                accept_rate = (acc_sum / draft_sum) if draft_sum > 0 else 0.0
                avg_tok_per_step = (
                    (1.0 + (acc_sum / draft_sum) * num_spec)
                    if (draft_sum > 0 and num_spec > 0)
                    else 1.0
                )

                entry = {
                    "batch_size": b,
                    "max_tokens": bench_max_tokens,
                    "prompt_len": len(reqs[0].prompt_tokens),
                    "total_gen_tokens": total_gen_toks,
                    "wall_ms": round(wall_ms, 2),
                    "output_tok_per_sec": round(total_gen_toks / wall_s, 1),
                    "per_req_tok_per_sec": round((total_gen_toks / b) / wall_s, 1),
                    "ttft_p50_ms": round(_pct(ttfts, 50), 2),
                    "ttft_p99_ms": round(_pct(ttfts, 99), 2),
                    "step_itl_p50_ms": round(_pct(all_itls, 50), 3),
                    "step_itl_p99_ms": round(_pct(all_itls, 99), 3),
                    "iter_count": n_iters,
                    "iter_latency_p50_ms": round(_pct(iter_lat_ms, 50), 3),
                    "engine_cpu_ms": round(engine_cpu_ms, 1),
                    "adaptor_cpu_ms": round(adaptor_cpu_ms, 1),
                    "adaptor_cpu_core_pct": round((adaptor_cpu_ms / wall_ms) * 100.0, 2) if wall_ms > 0 else 0.0,
                    "mtp_draft_tokens": draft_sum,
                    "mtp_accepted_tokens": acc_sum,
                    "mtp_accept_rate": round(accept_rate, 4),
                    "mtp_avg_tokens_per_step": round(avg_tok_per_step, 3),
                }
                results["benchmarks"].append(entry)
                print(
                    f"[bench spec={num_spec} B={b:3d}] {entry['output_tok_per_sec']:8.1f} tok/s "
                    f"({entry['per_req_tok_per_sec']:6.1f} tok/s/req) | wall={wall_ms:7.1f}ms | "
                    f"ttft_p50={entry['ttft_p50_ms']:5.1f}ms itl_p50={entry['step_itl_p50_ms']:5.2f}ms | "
                    f"eng_cpu={engine_cpu_ms:6.1f}ms adp_cpu={adaptor_cpu_ms:5.1f}ms ({entry['adaptor_cpu_core_pct']:4.2f}% core) | "
                    f"mtp_acc={accept_rate:.3f} ({avg_tok_per_step:.2f} tok/step)",
                    flush=True,
                )
        finally:
            await session.close()
    finally:
        await channel.close()
    return results


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--specs", default="0,5", help="Comma-separated num_spec values, e.g. 0,5")
    ap.add_argument("--batches", default="1,16,64,192", help="Comma-separated batch sizes")
    ap.add_argument("--bench-max-tokens", type=int, default=128)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--max-running", type=int, default=192)
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    specs = [int(x) for x in args.specs.split(",") if x.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]

    print(f"[gpu-e2e] Loading tokenizer from {args.model_dir}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)

    summary: dict[str, Any] = {
        "model_dir": args.model_dir,
        "binary": args.binary,
        "runs": {},
    }

    for num_spec in specs:
        log_path = log_dir / f"q36_server_spec{num_spec}.log"
        trace_path = log_dir / f"q36_step_trace_spec{num_spec}.csv"
        proc, endpoint, _tmp = await _start_server(
            args.binary,
            args.model_dir,
            num_spec=num_spec,
            max_model_len=args.max_model_len,
            max_running=max(args.max_running, max(batches)),
            extra_args=[],
            log_path=log_path,
            step_trace_path=trace_path,
        )
        try:
            res = await _run_correctness_and_bench(
                endpoint,
                proc.pid,
                tokenizer,
                args.model_dir,
                num_spec=num_spec,
                batches=batches,
                bench_max_tokens=args.bench_max_tokens,
            )
            summary["runs"][f"spec_{num_spec}"] = res
        finally:
            _stop_server(proc)
            await asyncio.sleep(2.0)

    if "spec_0" in summary["runs"] and "spec_5" in summary["runs"]:
        g0 = summary["runs"]["spec_0"]["correctness"]["greedy_outputs"]
        g5 = summary["runs"]["spec_5"]["correctness"]["greedy_outputs"]
        parity = []
        for a, b in zip(g0, g5):
            common = 0
            for x, y in zip(a["tokens"], b["tokens"]):
                if x == y:
                    common += 1
                else:
                    break
            parity.append({
                "exact": a["tokens"] == b["tokens"],
                "len_spec0": len(a["tokens"]),
                "len_spec5": len(b["tokens"]),
                "common_prefix": common,
            })
        summary["mtp0_vs_mtp5_greedy_parity"] = parity
        print(f"[gpu-e2e] MTP=0 vs MTP=5 greedy parity: {parity}", flush=True)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[gpu-e2e] Saved results to {args.out_json}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
