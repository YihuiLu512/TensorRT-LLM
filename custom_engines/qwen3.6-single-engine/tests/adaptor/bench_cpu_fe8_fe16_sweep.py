#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-node FE scaling sweep (`num_serve_frontends = 1, 4, 8, 16`) for `trtllm-serve --engine-endpoint`
against `q36-serve-grpc --mock` (real `q36-sched`, `step_ms=0`), matching the extended FE=8/16 sweep.

Uses an 8-process async HTTP client pool and waits until every SO_REUSEPORT frontend prints
'Application startup complete' before measuring, so all frontends share traffic evenly.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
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


def _read_q36_cpu_ms(pid: int) -> dict[str, float]:
    hz = float(os.sysconf("SC_CLK_TCK"))
    engine = 0
    tokio = 0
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
            except OSError:
                continue
    return {"engine_ms": (engine / hz) * 1000.0, "tokio_ms": (tokio / hz) * 1000.0}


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


def _wait_all_frontends(port: int, proc: subprocess.Popen[str], log_path: Path, n_fe: int, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    health_ok = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"trtllm-serve exited rc={proc.returncode}:\n{log_path.read_text()[-4000:]}")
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
            n_ready = txt.count("Application startup complete")
            if n_ready >= n_fe:
                time.sleep(0.5)
                return
        time.sleep(0.4)
    raise TimeoutError(f"Timed out waiting for all {n_fe} frontends on :{port}")


def _stop_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.wait(timeout=10)


def _worker_shard(args: tuple[int, str, int, int, int]) -> list[dict[str, Any]]:
    port, model_id, start_idx, count, max_tokens = args
    import aiohttp

    async def _run() -> list[dict[str, Any]]:
        url = f"http://127.0.0.1:{port}/v1/completions"
        # force_close=True spreads connections across SO_REUSEPORT frontends cleanly!
        conn = aiohttp.TCPConnector(limit=max(128, count + 16), force_close=True)
        async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=180)) as sess:
            async def _one(i: int) -> dict[str, Any]:
                payload = {
                    "model": model_id,
                    "prompt": f"FE scaling request #{i}: columnar streaming benchmark.",
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "ignore_eos": True,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                t0 = time.monotonic()
                t_first: float | None = None
                ts: list[float] = []
                comp = 0
                async with sess.post(url, json=payload) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:200]}")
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
                            if t_first is None:
                                t_first = now
                            ts.append(now)
                        if obj.get("usage"):
                            comp = int(obj["usage"].get("completion_tokens", comp))
                t1 = time.monotonic()
                itls = [(ts[j] - ts[j - 1]) * 1000.0 for j in range(1, len(ts))]
                return {
                    "ttft_ms": ((t_first - t0) * 1000.0) if t_first is not None else (t1 - t0) * 1000.0,
                    "total_ms": (t1 - t0) * 1000.0,
                    "itl_p50": _pct(itls, 50),
                    "tokens": comp or max_tokens,
                }
            return list(await asyncio.gather(*(_one(start_idx + k) for k in range(count))))

    return asyncio.run(_run())


def _wave(pool: concurrent.futures.ProcessPoolExecutor, nw: int, port: int, model_id: str, c: int, max_tokens: int) -> dict[str, Any]:
    shards = []
    base, rem = divmod(c, nw)
    off = 0
    for w in range(nw):
        cnt = base + (1 if w < rem else 0)
        if cnt > 0:
            shards.append((port, model_id, off, cnt, max_tokens))
            off += cnt
    t0 = time.monotonic()
    outs = [x for sub in pool.map(_worker_shard, shards) for x in sub]
    wall_s = time.monotonic() - t0
    tot = sum(o["tokens"] for o in outs)
    ttfts = [o["ttft_ms"] for o in outs]
    itls = [o["itl_p50"] for o in outs]
    return {
        "wall_ms": round(wall_s * 1000.0, 1),
        "total_tokens": tot,
        "tok_per_sec": round(tot / wall_s, 1),
        "ttft_p50_ms": round(_pct(ttfts, 50), 1),
        "ttft_p99_ms": round(_pct(ttfts, 99), 1),
        "itl_p50_ms": round(_pct(itls, 50), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--log-dir", required=True)
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    repo_root = str(Path(__file__).resolve().parents[4])
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["UCX_NET_DEVICES"] = "lo"
    env["OMPI_MCA_pml"] = "ob1"
    env["OMPI_MCA_btl"] = "self,vader,tcp"

    n_client_procs = 12
    configs = [
        # (num_frontends, num_postprocess_workers, mock_num_spec)
        (1, 0, 5),
        (4, 0, 5),
        (8, 0, 5),
        (16, 0, 5),
        (8, 0, 0),
        (16, 0, 0),
    ]
    all_runs = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_client_procs) as pool:
        for idx, (n_fe, n_pp, spec) in enumerate(configs):
            tmp = Path(tempfile.mkdtemp(prefix=f"q36_fe{n_fe}_pp{n_pp}_s{spec}_"))
            addr_file = tmp / "addr.txt"
            eng_log_p = log_dir / f"fesweep_fe{n_fe}_pp{n_pp}_s{spec}_q36.log"
            srv_log_p = log_dir / f"fesweep_fe{n_fe}_pp{n_pp}_s{spec}_serve.log"
            port = 18600 + idx * 10

            eng_cmd = [
                args.binary,
                "--mock",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--report-addr",
                str(addr_file),
                "--model",
                args.model_dir,
                "--max-model-len",
                "8192",
                "--mock-kv-pages",
                "4096",
                "--mock-step-ms",
                "0",
                "--mock-num-spec",
                str(spec),
                "--mock-filler-tokens",
                "100,200,300,400,500,600",
                "--grpc-workers",
                "8",
            ]
            eng_log = eng_log_p.open("w", encoding="utf-8")
            eng_proc = subprocess.Popen(
                eng_cmd, stdout=eng_log, stderr=subprocess.STDOUT, text=True, start_new_session=True
            )
            srv_proc = None
            srv_log = None
            try:
                t0 = time.monotonic()
                while not addr_file.is_file():
                    if eng_proc.poll() is not None:
                        raise RuntimeError(f"q36 exited rc={eng_proc.returncode}")
                    if time.monotonic() - t0 > 30.0:
                        raise TimeoutError("q36 timeout")
                    time.sleep(0.05)
                endpoint = addr_file.read_text(encoding="utf-8").strip()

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
                    "--num_serve_frontends",
                    str(n_fe),
                    "--num_postprocess_workers",
                    str(n_pp),
                ]
                srv_log = srv_log_p.open("w", encoding="utf-8")
                srv_proc = subprocess.Popen(
                    srv_cmd, stdout=srv_log, stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True
                )
                _wait_all_frontends(port, srv_proc, srv_log_p, n_fe, timeout_s=180.0)
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5.0) as r:
                    model_id = json.loads(r.read().decode("utf-8"))["data"][0]["id"]

                # Warmup across all frontends
                _wave(pool, n_client_procs, port, model_id, max(32, n_fe * 4), 32)

                rows = []
                for c in (192, 256):
                    q0 = _read_q36_cpu_ms(eng_proc.pid)
                    s0 = _read_tree_cpu_ms(srv_proc.pid)
                    m = _wave(pool, n_client_procs, port, model_id, c, 512)
                    q1 = _read_q36_cpu_ms(eng_proc.pid)
                    s1 = _read_tree_cpu_ms(srv_proc.pid)

                    wall_ms = m["wall_ms"]
                    eng_ms = round(q1["engine_ms"] - q0["engine_ms"], 1)
                    tokio_ms = round(q1["tokio_ms"] - q0["tokio_ms"], 1)
                    srv_ms = round(s1 - s0, 1)
                    adp_share = round((tokio_ms / max(1.0, eng_ms + tokio_ms + srv_ms)) * 100.0, 2)
                    row = {
                        "num_frontends": n_fe,
                        "num_postprocess_workers": n_pp,
                        "mock_num_spec": spec,
                        "concurrency": c,
                        "max_tokens": 512,
                        **m,
                        "q36_engine_cpu_ms": eng_ms,
                        "q36_adaptor_tokio_cpu_ms": tokio_ms,
                        "q36_adaptor_core_pct": round((tokio_ms / wall_ms) * 100.0, 2) if wall_ms > 0 else 0.0,
                        "trtllm_serve_cpu_ms": srv_ms,
                        "trtllm_serve_cores_used": round(srv_ms / wall_ms, 2) if wall_ms > 0 else 0.0,
                        "adaptor_share_of_total_cpu_pct": adp_share,
                    }
                    rows.append(row)
                    print(
                        f"[fe-sweep FE={n_fe:2d} spec={spec} C={c:3d}] {row['tok_per_sec']:9.1f} tok/s | "
                        f"wall={wall_ms:6.1f}ms | ttft_p50={row['ttft_p50_ms']:5.1f}ms itl_p50={row['itl_p50_ms']:5.2f}ms | "
                        f"cpu(eng={eng_ms:4.0f} tokio={tokio_ms:4.0f}ms[{row['q36_adaptor_core_pct']:4.1f}%] "
                        f"serve={srv_ms:6.0f}ms[{row['trtllm_serve_cores_used']:4.2f} cores] adp_share={adp_share:4.2f}%)",
                        flush=True,
                    )
                all_runs.append({"num_frontends": n_fe, "num_postprocess_workers": n_pp, "mock_num_spec": spec, "results": rows})
            finally:
                if srv_proc is not None:
                    _stop_proc(srv_proc)
                _stop_proc(eng_proc)
                if srv_log is not None:
                    srv_log.close()
                eng_log.close()

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"runs": all_runs}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[fe-sweep] Saved results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
