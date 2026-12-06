#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sustained long-window GB300 benchmark:
  - Direct gRPC (`q36-serve-grpc`, MTP=5, 512 output tokens, B=1, 16, 64, 192, 256)
  - Full-stack `trtllm-serve` (`N=1` & `N=4`, MTP=5, 512 output tokens, C=64, 192, 256)
  - Exact thread CPU breakdown (`q36-engine` vs `tokio-rt-worker` vs `trtllm-serve` frontends)
  - Step-trace host overhead extraction (`sched_ms`, `update_ms`, `post_ms`, `gpu_idle_ms`)
  - Compact 20-problem math/reasoning accuracy check (deterministic greedy `temperature=0.0`)
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import aiohttp
import grpc
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.llmapi.engine_client.grpc import (
    CapabilityCache,
    ControlClient,
    SessionClient,
)

MATH_PROBLEMS = [
    ("What is 17 * 23? Answer with just the number.", "391"),
    ("What is 144 / 12 + 35? Answer with just the number.", "47"),
    ("A train travels at 60 km/h for 2.5 hours. How many kilometers does it travel? Answer with just the number.", "150"),
    ("If 3x + 7 = 28, what is x? Answer with just the number.", "7"),
    ("What is 2^10? Answer with just the number.", "1024"),
    ("A rectangle has length 14 and width 9. What is its area? Answer with just the number.", "126"),
    ("What is the sum of the first 10 positive integers (1+2+...+10)? Answer with just the number.", "55"),
    ("If a shirt costs $80 and is discounted by 25%, what is the sale price in dollars? Answer with just the number.", "60"),
    ("What is 15% of 200? Answer with just the number.", "30"),
    ("A box holds 24 apples. How many apples are in 7 boxes? Answer with just the number.", "168"),
    ("What is the greatest common divisor of 48 and 18? Answer with just the number.", "6"),
    ("If a car uses 8 liters of fuel per 100 km, how many liters for 350 km? Answer with just the number.", "28"),
    ("What is 999 + 1001? Answer with just the number.", "2000"),
    ("How many minutes are in 3 hours and 45 minutes? Answer with just the number.", "225"),
    ("What is the square root of 225? Answer with just the number.", "15"),
    ("If 5 workers build a wall in 12 days, how many days for 10 workers at the same rate? Answer with just the number.", "6"),
    ("What is 7! / 6! ? Answer with just the number.", "7"),
    ("A triangle has angles 50 degrees and 60 degrees. What is the third angle in degrees? Answer with just the number.", "70"),
    ("What is 125 * 8? Answer with just the number.", "1000"),
    ("If you buy 3 books at $14 each and pay with a $50 bill, how much change in dollars do you get? Answer with just the number.", "8"),
]


def _proc_tree_pids(root_pid: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            raw = (p / "stat").read_text()
            rp = raw.rfind(")")
            if rp < 0:
                continue
            ppid = int(raw[rp + 2 :].split()[1])
            children.setdefault(ppid, []).append(int(p.name))
        except OSError:
            continue
    out: list[int] = []
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        out.append(cur)
        stack.extend(children.get(cur, ()))
    return out


def _read_q36_threads_ms(pid: int) -> dict[str, float]:
    hz = float(os.sysconf("SC_CLK_TCK"))
    engine = 0
    tokio = 0
    cuda_other = 0
    task_dir = Path(f"/proc/{pid}/task")
    if task_dir.is_dir():
        for tid in task_dir.iterdir():
            try:
                raw = (tid / "stat").read_text()
                lp = raw.find("(")
                rp = raw.rfind(")")
                if lp < 0 or rp < 0:
                    continue
                comm = raw[lp + 1 : rp]
                f = raw[rp + 2 :].split()
                ticks = int(f[11]) + int(f[12])
                if comm == "q36-engine":
                    engine += ticks
                elif comm.startswith("tokio"):
                    tokio += ticks
                else:
                    cuda_other += ticks
            except OSError:
                continue
    return {
        "engine_ms": (engine / hz) * 1000.0,
        "tokio_ms": (tokio / hz) * 1000.0,
        "cuda_other_ms": (cuda_other / hz) * 1000.0,
    }


def _read_tree_cpu_ms(root_pid: int) -> float:
    hz = float(os.sysconf("SC_CLK_TCK"))
    total = 0
    for pid in _proc_tree_pids(root_pid):
        try:
            raw = Path(f"/proc/{pid}/stat").read_text()
            rp = raw.rfind(")")
            if rp < 0:
                continue
            f = raw[rp + 2 :].split()
            total += int(f[11]) + int(f[12])
        except OSError:
            continue
    return (total / hz) * 1000.0


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _wait_health(port: int, proc: subprocess.Popen[str], log_path: Path, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"trtllm-serve exited rc={proc.returncode}:\n{log_path.read_text()[-4000:]}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.4)
    raise TimeoutError("trtllm-serve /health timeout")


def _stop_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=25)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.wait(timeout=10)


def _summarize_trace_rows(trace_path: Path, start_line: int) -> tuple[dict[str, float], int]:
    """Read new CSV lines from step_trace and summarize decode-only steady-state steps."""
    if not trace_path.is_file():
        return {}, start_line
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    new_lines = lines[start_line:]
    next_line = len(lines)
    decode_rows = []
    for ln in new_lines:
        if not ln or ln.startswith("t,"):
            continue
        parts = ln.split(",")
        if len(parts) < 15:
            continue
        try:
            dec = int(parts[2])
            pf_chunks = int(parts[3])
            if dec > 0 and pf_chunks == 0:
                decode_rows.append({
                    "exec_ms": float(parts[1]),
                    "decode": dec,
                    "sched_ms": float(parts[7]),
                    "update_ms": float(parts[8]),
                    "post_ms": float(parts[9]),
                    "prep_ms": float(parts[10]),
                    "launch_ms": float(parts[11]),
                    "sync_ms": float(parts[12]),
                    "gpu_idle_ms": float(parts[13]),
                })
        except ValueError:
            continue
    if not decode_rows:
        return {}, next_line
    return {
        "decode_steps": len(decode_rows),
        "exec_ms_p50": round(_pct([r["exec_ms"] for r in decode_rows], 50), 3),
        "sched_ms_p50": round(_pct([r["sched_ms"] for r in decode_rows], 50), 3),
        "update_ms_p50": round(_pct([r["update_ms"] for r in decode_rows], 50), 3),
        "post_ms_p50": round(_pct([r["post_ms"] for r in decode_rows], 50), 4),
        "gpu_idle_ms_p50": round(_pct([r["gpu_idle_ms"] for r in decode_rows], 50), 4),
    }, next_line


async def _collect_grpc(stream: Any) -> tuple[int, float, list[float]]:
    n_tok = 0
    t0 = time.monotonic()
    t_first: float | None = None
    ts: list[float] = []
    async for row in stream:
        if row.tokens:
            now = time.monotonic()
            if t_first is None:
                t_first = now
            ts.append(now)
            n_tok += len(row.tokens)
    itls = [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts))]
    return n_tok, ((t_first - t0) * 1000.0 if t_first is not None else 0.0), itls


async def _http_wave(port: int, model_id: str, concurrency: int, max_tokens: int) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/completions"
    connector = aiohttp.TCPConnector(limit=max(320, concurrency + 64))
    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=300)) as sess:

        async def _one(idx: int) -> dict[str, Any]:
            payload = {
                "model": model_id,
                "prompt": (
                    "Explain the architecture and performance trade-offs of sparse Mixture-of-Experts "
                    "transformers combined with gated linear recurrence layers on modern accelerators. "
                    f"Provide a thorough analysis for workload profile #{idx}."
                ),
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "ignore_eos": True,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            t0 = time.monotonic()
            t_first: float | None = None
            ts: list[float] = []
            comp_toks = 0
            async with sess.post(url, json=payload) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:300]}")
                async for raw in resp.content:
                    line = raw.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    b = line[5:].strip()
                    if b == "[DONE]":
                        break
                    obj = json.loads(b)
                    if obj.get("choices"):
                        txt = obj["choices"][0].get("text") or ""
                        if txt:
                            now = time.monotonic()
                            if t_first is None:
                                t_first = now
                            ts.append(now)
                    if obj.get("usage"):
                        comp_toks = int(obj["usage"].get("completion_tokens", comp_toks))
            t1 = time.monotonic()
            itls = [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts))]
            return {
                "ttft_ms": ((t_first - t0) * 1000.0) if t_first is not None else (t1 - t0) * 1000.0,
                "total_ms": (t1 - t0) * 1000.0,
                "itls_ms": itls,
                "tokens": comp_toks or max_tokens,
            }

        t_w0 = time.monotonic()
        outs = await asyncio.gather(*(_one(i) for i in range(concurrency)))
        wall_s = time.monotonic() - t_w0

    tot_toks = sum(o["tokens"] for o in outs)
    ttfts = [o["ttft_ms"] for o in outs]
    itls = [x for o in outs for x in o["itls_ms"]]
    return {
        "wall_ms": round(wall_s * 1000.0, 1),
        "total_tokens": tot_toks,
        "tok_per_sec": round(tot_toks / wall_s, 1),
        "per_req_tok_per_sec": round((tot_toks / concurrency) / wall_s, 1),
        "ttft_p50_ms": round(_pct(ttfts, 50), 2),
        "itl_p50_ms": round(_pct(itls, 50), 3),
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--log-dir", required=True)
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="q36_sustained_"))
    addr_file = tmp / "addr.txt"
    trace_path = log_dir / "sustained_step_trace.csv"
    eng_log_p = log_dir / "sustained_q36_engine.log"

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)

    eng_cmd = [
        args.binary,
        "--model",
        args.model_dir,
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--report-addr",
        str(addr_file),
        "--max-model-len",
        "32768",
        "--num-spec",
        "5",
        "--max-running",
        "256",
        "--max-seqs",
        "256",
        "--graph-precapture-max-b",
        "64",
        "--step-trace",
        str(trace_path),
    ]
    eng_log = eng_log_p.open("w", encoding="utf-8")
    t0 = time.monotonic()
    eng_proc = subprocess.Popen(
        eng_cmd, stdout=eng_log, stderr=subprocess.STDOUT, text=True, start_new_session=True
    )

    result: dict[str, Any] = {"direct_grpc_512tok": [], "trtllm_serve_512tok": {}, "math_eval": {}}
    try:
        while not addr_file.is_file():
            if eng_proc.poll() is not None:
                eng_log.close()
                raise RuntimeError(f"q36 exited rc={eng_proc.returncode}:\n{eng_log_p.read_text()[-3000:]}")
            if time.monotonic() - t0 > 300.0:
                raise TimeoutError("q36 startup timeout")
            await asyncio.sleep(0.4)
        endpoint = addr_file.read_text(encoding="utf-8").strip()
        print(f"[sustained] q36-serve-grpc ready at {endpoint} in {time.monotonic() - t0:.1f}s", flush=True)

        # Part 1: Direct gRPC sustained 512-token sweep (B=1, 16, 64, 192, 256)
        channel = grpc.aio.insecure_channel(
            endpoint,
            options=[
                ("grpc.max_receive_message_length", 64 * 1024 * 1024),
                ("grpc.max_send_message_length", 64 * 1024 * 1024),
            ],
        )
        trace_cursor = 1
        try:
            control = ControlClient(channel)
            info = await control.get_info()
            cap_cache = CapabilityCache(info.capabilities)
            session = SessionClient(
                channel, capabilities=cap_cache, frontend_label="sustained-grpc", want_iteration_stats=True
            )
            await session.open()
            try:
                base_tokens = tokenizer.encode(
                    "Explain the architecture and performance trade-offs of sparse Mixture-of-Experts "
                    "transformers combined with gated linear recurrence layers on modern accelerators. " * 6,
                    add_special_tokens=False,
                )[:120]

                # Warmup
                ws = [
                    session.submit(
                        pb.request_pb2.Request(
                            prompt_tokens=base_tokens + [100 + i],
                            streaming=True,
                            sampling=pb.request_pb2.SamplingParams(temperature=0.0, seed=42),
                            stop=pb.request_pb2.StopParams(max_tokens=32, end_id=248046, ignore_eos=True),
                        )
                    )
                    for i in range(16)
                ]
                await asyncio.gather(*(_collect_grpc(s) for s in ws))
                _, trace_cursor = _summarize_trace_rows(trace_path, trace_cursor)

                for b in (1, 16, 64, 192, 256):
                    session.drain_iteration_stats()
                    q0 = _read_q36_threads_ms(eng_proc.pid)
                    tw0 = time.monotonic()
                    streams = [
                        session.submit(
                            pb.request_pb2.Request(
                                prompt_tokens=base_tokens + [5000 + b * 100 + i, 3000 + (i % 97)],
                                streaming=True,
                                sampling=pb.request_pb2.SamplingParams(temperature=0.0, seed=42),
                                stop=pb.request_pb2.StopParams(max_tokens=512, end_id=248046, ignore_eos=True),
                            )
                        )
                        for i in range(b)
                    ]
                    outs = await asyncio.gather(*(_collect_grpc(s) for s in streams))
                    wall_s = time.monotonic() - tw0
                    q1 = _read_q36_threads_ms(eng_proc.pid)
                    istats = session.drain_iteration_stats()
                    tr_sum, trace_cursor = _summarize_trace_rows(trace_path, trace_cursor)

                    tot_toks = sum(x[0] for x in outs)
                    ttfts = [x[1] for x in outs]
                    itls = [v for x in outs for v in x[2]]
                    drafts = sum(s.spec_decoding.num_draft_tokens for s in istats if s.HasField("spec_decoding"))
                    accs = sum(s.spec_decoding.num_accepted_tokens for s in istats if s.HasField("spec_decoding"))
                    acc_rate = (accs / drafts) if drafts > 0 else 0.0
                    tok_step = 1.0 + acc_rate * 5.0 if drafts > 0 else 1.0
                    wall_ms = wall_s * 1000.0
                    eng_ms = round(q1["engine_ms"] - q0["engine_ms"], 1)
                    tokio_ms = round(q1["tokio_ms"] - q0["tokio_ms"], 1)
                    tokio_pct = round((tokio_ms / wall_ms) * 100.0, 2) if wall_ms > 0 else 0.0

                    row = {
                        "batch_size": b,
                        "max_tokens": 512,
                        "wall_ms": round(wall_ms, 1),
                        "total_tokens": tot_toks,
                        "tok_per_sec": round(tot_toks / wall_s, 1),
                        "per_req_tok_per_sec": round((tot_toks / b) / wall_s, 1),
                        "ttft_p50_ms": round(_pct(ttfts, 50), 2),
                        "itl_p50_ms": round(_pct(itls, 50), 3),
                        "mtp_accept_rate": round(acc_rate, 4),
                        "mtp_avg_tokens_per_step": round(tok_step, 3),
                        "engine_cpu_ms": eng_ms,
                        "adaptor_tokio_cpu_ms": tokio_ms,
                        "adaptor_tokio_core_pct": tokio_pct,
                        "step_trace": tr_sum,
                    }
                    result["direct_grpc_512tok"].append(row)
                    print(
                        f"[sustained grpc B={b:3d} T=512] {row['tok_per_sec']:8.1f} tok/s "
                        f"({row['per_req_tok_per_sec']:6.1f}/req) | wall={wall_ms:7.1f}ms | "
                        f"tok/step={tok_step:.2f} | tokio_adp={tokio_ms:5.1f}ms ({tokio_pct:4.2f}% core) | "
                        f"trace(exec={tr_sum.get('exec_ms_p50')} sched={tr_sum.get('sched_ms_p50')} "
                        f"upd={tr_sum.get('update_ms_p50')} post={tr_sum.get('post_ms_p50')} "
                        f"gpu_idle={tr_sum.get('gpu_idle_ms_p50')} ms)",
                        flush=True,
                    )
            finally:
                await session.close()
        finally:
            await channel.close()

        # Part 2: trtllm-serve (N=1 and N=4) sustained 512-token sweep + 20-problem math eval
        repo_root = str(Path(__file__).resolve().parents[4])
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
        env["UCX_NET_DEVICES"] = "lo"
        env["OMPI_MCA_pml"] = "ob1"
        env["OMPI_MCA_btl"] = "self,vader,tcp"

        for idx, n_fe in enumerate((1, 4)):
            port = 18380 + idx * 10
            srv_log_p = log_dir / f"sustained_serve_fe{n_fe}.log"
            srv_cmd = [
                sys.executable,
                "-m",
                "tensorrt_llm.commands.serve",
                args.model_dir,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--engine-endpoint",
                endpoint,
                "--reasoning_parser",
                "qwen3_5",
                "--tool_parser",
                "qwen3_coder",
                "--num_serve_frontends",
                str(n_fe),
            ]
            srv_log = srv_log_p.open("w", encoding="utf-8")
            srv_proc = subprocess.Popen(
                srv_cmd, stdout=srv_log, stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True
            )
            try:
                _wait_health(port, srv_proc, srv_log_p, timeout_s=180.0)
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5.0) as r:
                    model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]

                # On fe=1 run 20-problem math sanity eval via /v1/chat/completions
                if n_fe == 1:
                    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as sess:
                        async def _solve(q: str, ans: str) -> dict[str, Any]:
                            async with sess.post(
                                f"http://127.0.0.1:{port}/v1/chat/completions",
                                json={
                                    "model": model_id,
                                    "messages": [{"role": "user", "content": q}],
                                    "max_tokens": 1024,
                                    "temperature": 0.0,
                                },
                            ) as resp:
                                obj = await resp.json()
                                msg = obj["choices"][0]["message"]
                                content = (msg.get("content") or "").strip()
                                nums = re.findall(r"-?\d+(?:\.\d+)?", content)
                                ok = (ans in nums) if nums else False
                                return {
                                    "expected": ans,
                                    "content": content[:80],
                                    "reasoning_len": len((msg.get("reasoning_content") or msg.get("reasoning") or "")),
                                    "correct": ok,
                                }
                        eval_rows = await asyncio.gather(*(_solve(q, a) for q, a in MATH_PROBLEMS))
                    n_ok = sum(1 for r in eval_rows if r["correct"])
                    result["math_eval"] = {
                        "total": len(eval_rows),
                        "correct": n_ok,
                        "accuracy_pct": round((n_ok / len(eval_rows)) * 100.0, 1),
                        "samples": eval_rows[:5],
                    }
                    print(f"[sustained math-eval] {n_ok}/{len(eval_rows)} ({result['math_eval']['accuracy_pct']}%)", flush=True)

                fe_rows = []
                for c in (64, 192, 256):
                    q0 = _read_q36_threads_ms(eng_proc.pid)
                    s0 = _read_tree_cpu_ms(srv_proc.pid)
                    m = await _http_wave(port, model_id, c, 512)
                    q1 = _read_q36_threads_ms(eng_proc.pid)
                    s1 = _read_tree_cpu_ms(srv_proc.pid)

                    wall_ms = m["wall_ms"]
                    eng_ms = round(q1["engine_ms"] - q0["engine_ms"], 1)
                    tokio_ms = round(q1["tokio_ms"] - q0["tokio_ms"], 1)
                    tokio_pct = round((tokio_ms / wall_ms) * 100.0, 2) if wall_ms > 0 else 0.0
                    srv_ms = round(s1 - s0, 1)
                    row = {
                        "concurrency": c,
                        "max_tokens": 512,
                        **m,
                        "q36_engine_cpu_ms": eng_ms,
                        "q36_adaptor_tokio_cpu_ms": tokio_ms,
                        "q36_adaptor_tokio_core_pct": tokio_pct,
                        "trtllm_serve_cpu_ms": srv_ms,
                        "trtllm_serve_cores_used": round(srv_ms / wall_ms, 2) if wall_ms > 0 else 0.0,
                    }
                    fe_rows.append(row)
                    print(
                        f"[sustained serve fe={n_fe} C={c:3d} T=512] {row['tok_per_sec']:8.1f} tok/s "
                        f"({row['per_req_tok_per_sec']:6.1f}/req) | wall={wall_ms:7.1f}ms | "
                        f"ttft_p50={row['ttft_p50_ms']:5.1f}ms | "
                        f"cpu(eng={eng_ms:6.0f} tokio={tokio_ms:4.0f}ms[{tokio_pct:4.2f}%] "
                        f"serve={srv_ms:6.0f}ms[{row['trtllm_serve_cores_used']:.2f} cores])",
                        flush=True,
                    )
                result["trtllm_serve_512tok"][f"fe_{n_fe}"] = fe_rows
            finally:
                _stop_proc(srv_proc)
                srv_log.close()
                await asyncio.sleep(1.5)

        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[sustained] Saved results to {args.out_json}", flush=True)
    finally:
        _stop_proc(eng_proc)
        eng_log.close()


if __name__ == "__main__":
    asyncio.run(main())
