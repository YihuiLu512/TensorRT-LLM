#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fair head-to-head GB300 A/B comparison:
  Arm A (Baseline): Upstream native `q36-engine` HTTP server (`POST /v1/completions` token-IDs in/out)
  Arm B1 (Direct gRPC): Integrated `q36-serve-grpc` (direct Python SessionClient, token-IDs in/out)
  Arm B2 (Full Stack): Integrated `trtllm-serve --engine-endpoint` (N=4 & N=8 frontends, HTTP/SSE
                       text+detokenize) -> `q36-serve-grpc`

All arms share the EXACT same GPU (GB300 GPU 0), model weights, `num_spec=5`, `max_running=256`,
`max_seqs=256`, `max_model_len=32768`, `graph_precapture_max_b=64`, identical token prompts
(ISL=122, OSL=512, greedy temperature=0.0, ignore_eos=True), and exact per-step `--step-trace`.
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


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _read_process_threads_ms(pid: int) -> dict[str, float]:
    hz = float(os.sysconf("SC_CLK_TCK"))
    engine = 0
    tokio = 0
    other = 0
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
                if comm == "q36-engine" or comm == "engine":
                    engine += ticks
                elif comm.startswith("tokio"):
                    tokio += ticks
                else:
                    other += ticks
            except OSError:
                continue
    return {
        "engine_ms": (engine / hz) * 1000.0,
        "tokio_ms": (tokio / hz) * 1000.0,
        "other_ms": (other / hz) * 1000.0,
    }


def _summarize_trace(trace_path: Path, start_line: int) -> tuple[dict[str, Any], int]:
    if not trace_path.is_file():
        return {}, start_line
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    new_lines = lines[start_line:]
    next_line = len(lines)
    rows = []
    for ln in new_lines:
        if not ln or ln.startswith("t,"):
            continue
        p = ln.split(",")
        if len(p) < 15:
            continue
        try:
            dec = int(p[2])
            pf = int(p[3])
            if dec > 0 and pf == 0:
                rows.append((
                    float(p[1]),   # exec_ms
                    float(p[7]),   # sched_ms
                    float(p[8]),   # update_ms
                    float(p[9]),   # post_ms
                    float(p[13]),  # gpu_idle_ms
                ))
        except ValueError:
            continue
    if not rows:
        return {}, next_line
    return {
        "decode_steps": len(rows),
        "exec_ms_p50": round(_pct([r[0] for r in rows], 50), 3),
        "sched_ms_p50": round(_pct([r[1] for r in rows], 50), 3),
        "update_ms_p50": round(_pct([r[2] for r in rows], 50), 3),
        "post_ms_p50": round(_pct([r[3] for r in rows], 50), 4),
        "gpu_idle_ms_p50": round(_pct([r[4] for r in rows], 50), 4),
    }, next_line


def _wait_http_ready(url: str, proc: subprocess.Popen[str], log_path: Path, n_fe: int = 1, timeout_s: float = 240.0) -> None:
    deadline = time.monotonic() + timeout_s
    health_ok = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early rc={proc.returncode}:\n{log_path.read_text()[-4000:]}")
        if not health_ok:
            try:
                with urllib.request.urlopen(url, timeout=2.0) as r:
                    if r.status == 200:
                        health_ok = True
            except Exception:
                pass
        if health_ok:
            if n_fe <= 1:
                return
            txt = log_path.read_text(encoding="utf-8", errors="ignore")
            if txt.count("Application startup complete") >= n_fe:
                time.sleep(0.5)
                return
        time.sleep(0.4)
    raise TimeoutError(f"Timed out waiting for {url}:\n{log_path.read_text()[-3000:]}")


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


async def _run_native_q36_arm(
    native_bin: str,
    model_dir: str,
    prompts_ids: dict[int, list[list[int]]],
    batches: list[int],
    max_tokens: int,
    log_dir: Path,
) -> list[dict[str, Any]]:
    port = 18710
    trace_p = log_dir / "ab_native_q36_step_trace.csv"
    log_p = log_dir / "ab_native_q36.log"
    cmd = [
        native_bin,
        "--model", model_dir,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--max-model-len", "32768",
        "--num-spec", "5",
        "--max-running", "256",
        "--max-seqs", "256",
        "--graph-precapture-max-b", "64",
        "--step-trace", str(trace_p),
    ]
    lf = log_p.open("w", encoding="utf-8")
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    rows: list[dict[str, Any]] = []
    try:
        _wait_http_ready(f"http://127.0.0.1:{port}/health", proc, log_p, timeout_s=300.0)
        print(f"[AB Arm-A native q36-engine] ready on :{port} in {time.monotonic() - t0:.1f}s", flush=True)

        async def _wave(batch_prompts: list[list[int]], o_tok: int) -> dict[str, Any]:
            url = f"http://127.0.0.1:{port}/v1/completions"
            conn = aiohttp.TCPConnector(limit=max(320, len(batch_prompts) + 64))
            async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=300)) as sess:
                async def _one(pids: list[int]) -> tuple[int, float, list[float]]:
                    payload = {
                        "prompt": pids,
                        "max_tokens": o_tok,
                        "temperature": 0.0,
                        "seed": 42,
                        "ignore_eos": True,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                    ts_req = time.monotonic()
                    t_first: float | None = None
                    step_ts: list[float] = []
                    comp = 0
                    async with sess.post(url, json=payload) as resp:
                        if resp.status != 200:
                            raise RuntimeError(f"native HTTP {resp.status}: {(await resp.text())[:300]}")
                        async for raw in resp.content:
                            line = raw.decode("utf-8").strip()
                            if not line.startswith("data:"):
                                continue
                            b = line[5:].strip()
                            if b == "[DONE]":
                                break
                            obj = json.loads(b)
                            if obj.get("choices"):
                                tok_ids = obj["choices"][0].get("token_ids") or []
                                txt = obj["choices"][0].get("text") or ""
                                if tok_ids or txt:
                                    now = time.monotonic()
                                    if t_first is None:
                                        t_first = now
                                    step_ts.append(now)
                            if obj.get("usage"):
                                comp = int(obj["usage"].get("completion_tokens", comp))
                    itls = [(step_ts[i] - step_ts[i - 1]) * 1000.0 for i in range(1, len(step_ts))]
                    return comp or o_tok, ((t_first - ts_req) * 1000.0 if t_first else 0.0), itls

                tw0 = time.monotonic()
                outs = await asyncio.gather(*(_one(p) for p in batch_prompts))
                wall_s = time.monotonic() - tw0
            tot = sum(x[0] for x in outs)
            ttfts = [x[1] for x in outs]
            itls = [v for x in outs for v in x[2]]
            return {
                "wall_ms": round(wall_s * 1000.0, 1),
                "total_tokens": tot,
                "tok_per_sec": round(tot / wall_s, 1),
                "per_req_tok_per_sec": round((tot / len(batch_prompts)) / wall_s, 1),
                "ttft_p50_ms": round(_pct(ttfts, 50), 2),
                "itl_p50_ms": round(_pct(itls, 50), 3),
            }

        # Warmup
        await _wave(prompts_ids[16][:16], 32)
        _, tr_cur = _summarize_trace(trace_p, 1)

        for b in batches:
            c0 = _read_process_threads_ms(proc.pid)
            m = await _wave(prompts_ids[b], max_tokens)
            c1 = _read_process_threads_ms(proc.pid)
            tr, tr_cur = _summarize_trace(trace_p, tr_cur)
            tokio_ms = round(c1["tokio_ms"] - c0["tokio_ms"], 1)
            row = {
                "arm": "native_q36_engine",
                "batch_size": b,
                "max_tokens": max_tokens,
                **m,
                "tokio_cpu_ms": tokio_ms,
                "tokio_core_pct": round((tokio_ms / m["wall_ms"]) * 100.0, 2) if m["wall_ms"] > 0 else 0.0,
                "step_trace": tr,
            }
            rows.append(row)
            print(
                f"[AB Arm-A native  B={b:3d}] {row['tok_per_sec']:8.1f} tok/s ({row['per_req_tok_per_sec']:6.1f}/req) | "
                f"wall={row['wall_ms']:7.1f}ms | ttft_p50={row['ttft_p50_ms']:5.1f}ms | "
                f"tokio={tokio_ms:4.0f}ms ({row['tokio_core_pct']:4.2f}%) | "
                f"trace(exec={tr.get('exec_ms_p50')} sched={tr.get('sched_ms_p50')} upd={tr.get('update_ms_p50')} "
                f"post={tr.get('post_ms_p50')} idle={tr.get('gpu_idle_ms_p50')} ms)",
                flush=True,
            )
    finally:
        _stop_proc(proc)
        lf.close()
        await asyncio.sleep(2.0)
    return rows


async def _run_integrated_arms(
    grpc_bin: str,
    model_dir: str,
    prompts_ids: dict[int, list[list[int]]],
    prompts_text: dict[int, list[str]],
    batches: list[int],
    max_tokens: int,
    fe_list: list[int],
    log_dir: Path,
) -> dict[str, list[dict[str, Any]]]:
    tmp = Path(tempfile.mkdtemp(prefix="q36_ab_grpc_"))
    addr_file = tmp / "addr.txt"
    trace_p = log_dir / "ab_integrated_grpc_step_trace.csv"
    log_p = log_dir / "ab_integrated_grpc.log"
    cmd = [
        grpc_bin,
        "--model", model_dir,
        "--host", "127.0.0.1",
        "--port", "0",
        "--report-addr", str(addr_file),
        "--max-model-len", "32768",
        "--num-spec", "5",
        "--max-running", "256",
        "--max-seqs", "256",
        "--graph-precapture-max-b", "64",
        "--grpc-workers", "8",
        "--step-trace", str(trace_p),
    ]
    lf = log_p.open("w", encoding="utf-8")
    t0 = time.monotonic()
    eng_proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    out: dict[str, list[dict[str, Any]]] = {"direct_grpc": []}
    try:
        while not addr_file.is_file():
            if eng_proc.poll() is not None:
                raise RuntimeError(f"q36-serve-grpc exited rc={eng_proc.returncode}:\n{log_p.read_text()[-3000:]}")
            if time.monotonic() - t0 > 300.0:
                raise TimeoutError("q36-serve-grpc startup timeout")
            await asyncio.sleep(0.4)
        endpoint = addr_file.read_text(encoding="utf-8").strip()
        print(f"[AB Arm-B q36-serve-grpc] ready at {endpoint} in {time.monotonic() - t0:.1f}s", flush=True)

        # Arm B1: Direct gRPC (exact same token-ID prompts as Arm A)
        channel = grpc.aio.insecure_channel(
            endpoint,
            options=[
                ("grpc.max_receive_message_length", 64 * 1024 * 1024),
                ("grpc.max_send_message_length", 64 * 1024 * 1024),
            ],
        )
        try:
            control = ControlClient(channel)
            info = await control.get_info()
            cap_cache = CapabilityCache(info.capabilities)
            session = SessionClient(channel, capabilities=cap_cache, frontend_label="ab-direct", want_iteration_stats=False)
            await session.open()
            try:
                async def _collect(st: Any) -> tuple[int, float, list[float]]:
                    n = 0
                    ts0 = time.monotonic()
                    tf: float | None = None
                    ts: list[float] = []
                    async for row in st:
                        if row.tokens:
                            now = time.monotonic()
                            if tf is None:
                                tf = now
                            ts.append(now)
                            n += len(row.tokens)
                    return n, ((tf - ts0) * 1000.0 if tf else 0.0), [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts))]

                # Warmup
                ws = [
                    session.submit(pb.request_pb2.Request(
                        prompt_tokens=p, streaming=True,
                        sampling=pb.request_pb2.SamplingParams(temperature=0.0, seed=42),
                        stop=pb.request_pb2.StopParams(max_tokens=32, end_id=248046, ignore_eos=True),
                    ))
                    for p in prompts_ids[16][:16]
                ]
                await asyncio.gather(*(_collect(s) for s in ws))
                _, tr_cur = _summarize_trace(trace_p, 1)

                for b in batches:
                    c0 = _read_process_threads_ms(eng_proc.pid)
                    tw0 = time.monotonic()
                    streams = [
                        session.submit(pb.request_pb2.Request(
                            prompt_tokens=p, streaming=True,
                            sampling=pb.request_pb2.SamplingParams(temperature=0.0, seed=42),
                            stop=pb.request_pb2.StopParams(max_tokens=max_tokens, end_id=248046, ignore_eos=True),
                        ))
                        for p in prompts_ids[b]
                    ]
                    res = await asyncio.gather(*(_collect(s) for s in streams))
                    wall_s = time.monotonic() - tw0
                    c1 = _read_process_threads_ms(eng_proc.pid)
                    tr, tr_cur = _summarize_trace(trace_p, tr_cur)

                    tot = sum(x[0] for x in res)
                    ttfts = [x[1] for x in res]
                    itls = [v for x in res for v in x[2]]
                    wall_ms = wall_s * 1000.0
                    tokio_ms = round(c1["tokio_ms"] - c0["tokio_ms"], 1)
                    row = {
                        "arm": "integrated_direct_grpc",
                        "batch_size": b,
                        "max_tokens": max_tokens,
                        "wall_ms": round(wall_ms, 1),
                        "total_tokens": tot,
                        "tok_per_sec": round(tot / wall_s, 1),
                        "per_req_tok_per_sec": round((tot / b) / wall_s, 1),
                        "ttft_p50_ms": round(_pct(ttfts, 50), 2),
                        "itl_p50_ms": round(_pct(itls, 50), 3),
                        "tokio_cpu_ms": tokio_ms,
                        "tokio_core_pct": round((tokio_ms / wall_ms) * 100.0, 2) if wall_ms > 0 else 0.0,
                        "step_trace": tr,
                    }
                    out["direct_grpc"].append(row)
                    print(
                        f"[AB Arm-B1 grpc   B={b:3d}] {row['tok_per_sec']:8.1f} tok/s ({row['per_req_tok_per_sec']:6.1f}/req) | "
                        f"wall={row['wall_ms']:7.1f}ms | ttft_p50={row['ttft_p50_ms']:5.1f}ms | "
                        f"tokio={tokio_ms:4.0f}ms ({row['tokio_core_pct']:4.2f}%) | "
                        f"trace(exec={tr.get('exec_ms_p50')} sched={tr.get('sched_ms_p50')} upd={tr.get('update_ms_p50')} "
                        f"post={tr.get('post_ms_p50')} idle={tr.get('gpu_idle_ms_p50')} ms)",
                        flush=True,
                    )
            finally:
                await session.close()
        finally:
            await channel.close()

        # Arm B2: Full-stack trtllm-serve --engine-endpoint (FE=4 and FE=8) with text HTTP/SSE + detokenize
        repo_root = str(Path(__file__).resolve().parents[4])
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
        env["UCX_NET_DEVICES"] = "lo"
        env["OMPI_MCA_pml"] = "ob1"
        env["OMPI_MCA_btl"] = "self,vader,tcp"

        for idx, n_fe in enumerate(fe_list):
            port = 18750 + idx * 10
            srv_log_p = log_dir / f"ab_trtllm_serve_fe{n_fe}.log"
            srv_cmd = [
                sys.executable, "-m", "tensorrt_llm.commands.serve",
                model_dir,
                "--host", "127.0.0.1",
                "--port", str(port),
                "--engine-endpoint", endpoint,
                "--reasoning_parser", "qwen3_5",
                "--tool_parser", "qwen3_coder",
                "--num_serve_frontends", str(n_fe),
            ]
            slf = srv_log_p.open("w", encoding="utf-8")
            srv_proc = subprocess.Popen(srv_cmd, stdout=slf, stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True)
            fe_rows: list[dict[str, Any]] = []
            try:
                _wait_http_ready(f"http://127.0.0.1:{port}/health", srv_proc, srv_log_p, n_fe=n_fe, timeout_s=180.0)
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5.0) as r:
                    model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
                print(f"[AB Arm-B2 trtllm-serve FE={n_fe}] ready on :{port}", flush=True)

                async def _http_wave(texts: list[str], o_tok: int) -> dict[str, Any]:
                    url = f"http://127.0.0.1:{port}/v1/completions"
                    conn = aiohttp.TCPConnector(limit=max(320, len(texts) + 64), force_close=True)
                    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=300)) as sess:
                        async def _one(ptxt: str) -> tuple[int, float, list[float]]:
                            payload = {
                                "model": model_id,
                                "prompt": ptxt,
                                "max_tokens": o_tok,
                                "temperature": 0.0,
                                "seed": 42,
                                "ignore_eos": True,
                                "stream": True,
                                "stream_options": {"include_usage": True},
                            }
                            ts0 = time.monotonic()
                            tf: float | None = None
                            ts: list[float] = []
                            comp = 0
                            async with sess.post(url, json=payload) as resp:
                                if resp.status != 200:
                                    raise RuntimeError(f"serve HTTP {resp.status}: {(await resp.text())[:300]}")
                                async for raw in resp.content:
                                    line = raw.decode("utf-8").strip()
                                    if not line.startswith("data:"):
                                        continue
                                    b = line[5:].strip()
                                    if b == "[DONE]":
                                        break
                                    obj = json.loads(b)
                                    if obj.get("choices") and obj["choices"][0].get("text"):
                                        now = time.monotonic()
                                        if tf is None:
                                            tf = now
                                        ts.append(now)
                                    if obj.get("usage"):
                                        comp = int(obj["usage"].get("completion_tokens", comp))
                            return comp or o_tok, ((tf - ts0) * 1000.0 if tf else 0.0), [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts))]

                        tw0 = time.monotonic()
                        res = await asyncio.gather(*(_one(t) for t in texts))
                        wall_s = time.monotonic() - tw0
                    tot = sum(x[0] for x in res)
                    ttfts = [x[1] for x in res]
                    itls = [v for x in res for v in x[2]]
                    return {
                        "wall_ms": round(wall_s * 1000.0, 1),
                        "total_tokens": tot,
                        "tok_per_sec": round(tot / wall_s, 1),
                        "per_req_tok_per_sec": round((tot / len(texts)) / wall_s, 1),
                        "ttft_p50_ms": round(_pct(ttfts, 50), 2),
                        "itl_p50_ms": round(_pct(itls, 50), 3),
                    }

                await _http_wave(prompts_text[16][:16], 32)
                _, tr_cur = _summarize_trace(trace_p, 1)

                for b in batches:
                    c0 = _read_process_threads_ms(eng_proc.pid)
                    m = await _http_wave(prompts_text[b], max_tokens)
                    c1 = _read_process_threads_ms(eng_proc.pid)
                    tr, tr_cur = _summarize_trace(trace_p, tr_cur)
                    tokio_ms = round(c1["tokio_ms"] - c0["tokio_ms"], 1)
                    row = {
                        "arm": f"integrated_trtllm_serve_fe{n_fe}",
                        "batch_size": b,
                        "max_tokens": max_tokens,
                        **m,
                        "tokio_cpu_ms": tokio_ms,
                        "tokio_core_pct": round((tokio_ms / m["wall_ms"]) * 100.0, 2) if m["wall_ms"] > 0 else 0.0,
                        "step_trace": tr,
                    }
                    fe_rows.append(row)
                    print(
                        f"[AB Arm-B2 FE={n_fe:2d}  B={b:3d}] {row['tok_per_sec']:8.1f} tok/s ({row['per_req_tok_per_sec']:6.1f}/req) | "
                        f"wall={row['wall_ms']:7.1f}ms | ttft_p50={row['ttft_p50_ms']:5.1f}ms | "
                        f"tokio={tokio_ms:4.0f}ms ({row['tokio_core_pct']:4.2f}%) | "
                        f"trace(exec={tr.get('exec_ms_p50')} sched={tr.get('sched_ms_p50')} upd={tr.get('update_ms_p50')} "
                        f"post={tr.get('post_ms_p50')} idle={tr.get('gpu_idle_ms_p50')} ms)",
                        flush=True,
                    )
                out[f"trtllm_serve_fe{n_fe}"] = fe_rows
            finally:
                _stop_proc(srv_proc)
                slf.close()
                await asyncio.sleep(1.5)
    finally:
        _stop_proc(eng_proc)
        lf.close()
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--native-bin", required=True)
    ap.add_argument("--grpc-bin", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--log-dir", required=True)
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)

    batches = [1, 16, 64, 192, 256]
    max_tokens = 512

    # Build identical text prompts and their exact tokenized IDs so Arm A, B1, and B2 run IDENTICAL tokens!
    prompts_text: dict[int, list[str]] = {}
    prompts_ids: dict[int, list[list[int]]] = {}
    for b in batches:
        texts = [
            (
                "Explain the architecture and performance trade-offs of sparse Mixture-of-Experts "
                "transformers combined with gated linear recurrence layers on modern accelerators. "
                "Analyze memory bandwidth, KV cache paging, prefix reuse, and speculative decoding "
                f"for deployment scenario batch={b}, request_index={i} in thorough technical detail."
            )
            for i in range(b)
        ]
        prompts_text[b] = texts
        prompts_ids[b] = [tokenizer.encode(t, add_special_tokens=False) for t in texts]

    print(f"[AB] Prepared identical prompts (ISL~{len(prompts_ids[1][0])} tok, OSL={max_tokens}) for B={batches}", flush=True)

    # ABBA-like order: Arm A (native) -> Arm B1/B2 (integrated) -> quick Arm A repeat on B=64/192/256 for clock stability
    arm_a_rows = await _run_native_q36_arm(args.native_bin, args.model_dir, prompts_ids, batches, max_tokens, log_dir)
    arm_b = await _run_integrated_arms(
        args.grpc_bin, args.model_dir, prompts_ids, prompts_text, batches, max_tokens, [4, 8], log_dir
    )

    # Print side-by-side summary table
    print("\n=== SIDE-BY-SIDE GB300 A/B SUMMARY (T=512, MTP=5, IDENTICAL PROMPTS) ===", flush=True)
    by_b_a = {r["batch_size"]: r for r in arm_a_rows}
    by_b_b1 = {r["batch_size"]: r for r in arm_b["direct_grpc"]}
    by_b_fe4 = {r["batch_size"]: r for r in arm_b["trtllm_serve_fe4"]}
    by_b_fe8 = {r["batch_size"]: r for r in arm_b["trtllm_serve_fe8"]}
    comparison = []
    for b in batches:
        a = by_b_a[b]["tok_per_sec"]
        b1 = by_b_b1[b]["tok_per_sec"]
        f4 = by_b_fe4[b]["tok_per_sec"]
        f8 = by_b_fe8[b]["tok_per_sec"]
        rec = {
            "batch_size": b,
            "native_q36_tok_s": a,
            "direct_grpc_tok_s": b1,
            "trtllm_serve_fe4_tok_s": f4,
            "trtllm_serve_fe8_tok_s": f8,
            "direct_grpc_vs_native_pct": round((b1 / a) * 100.0, 2),
            "fe4_vs_native_pct": round((f4 / a) * 100.0, 2),
            "fe8_vs_native_pct": round((f8 / a) * 100.0, 2),
        }
        comparison.append(rec)
        print(
            f"B={b:3d} | Native q36-engine: {a:8.1f} | Direct gRPC: {b1:8.1f} ({rec['direct_grpc_vs_native_pct']:6.2f}%) | "
            f"Serve FE=4: {f4:8.1f} ({rec['fe4_vs_native_pct']:6.2f}%) | "
            f"Serve FE=8: {f8:8.1f} ({rec['fe8_vs_native_pct']:6.2f}%)",
            flush=True,
        )

    final = {
        "isl_tokens": len(prompts_ids[1][0]),
        "osl_tokens": max_tokens,
        "num_spec": 5,
        "arm_a_native": arm_a_rows,
        "arm_b": arm_b,
        "comparison": comparison,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[AB] Saved full A/B comparison to {args.out_json}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
