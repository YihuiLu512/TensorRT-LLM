#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Process-level smoke test of the trtllm-openengine-host skeleton against a fake rank0.

The fake rank0 binds the request socket and pushes HMAC-signed frames into the host's result
lane, exactly as the multi-frontend classic executor does (tensorrt_llm/executor/ipc.py). Checks:
READY on the inherited pipe, grpc.health.v1 statuses, Generate answering UNIMPLEMENTED without a
template, Control without a launcher (forwarded calls UNAVAILABLE, LoRA UNIMPLEMENTED), bad frames
counted, the [None] lane sentinel stopping the host, SIGTERM, the parent dying, and
startup failures (bad attach info, port in use, missing template) exiting non-zero without READY.
host_smoke_control.py adds the control-plane checks against a fake launcher (and, with --template,
the startup validation, Control.Abort and the SIGTERM drain with streams in flight).
Needs grpcio, grpcio-health-checking and pyzmq (all in the image); does not import tensorrt_llm.
"""

import argparse
import hashlib
import hmac
import json
import os
import pickle
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import grpc
import zmq
from grpc_health.v1 import health_pb2, health_pb2_grpc


class FakeRank0:
    def __init__(self, ipc_dir):
        self.key = os.urandom(32)
        self.ctx = zmq.Context()
        self.request_addr = f"ipc://{ipc_dir}/request.sock"
        self.lanes = [f"ipc://{ipc_dir}/result_{i}.sock" for i in range(2)]
        self.pull = self.ctx.socket(zmq.PULL)
        self.pull.bind(self.request_addr)
        self.push = None

    def attach_info(self):
        return json.dumps(
            {
                "mode": "classic",
                "request_addr": self.request_addr,
                "result_addrs": self.lanes,
                "hmac_key": self.key.hex(),
                "model_world_size": 1,
                "rpc_addr": "ipc:///nonexistent/rpc.sock",
                "rpc_hmac_key": os.urandom(32).hex(),
            }
        )

    def send(self, obj, key=None, raw=None):
        if self.push is None:
            self.push = self.ctx.socket(zmq.PUSH)
            self.push.setsockopt(zmq.LINGER, 1000)
            self.push.connect(self.lanes[1])
        payload = raw if raw is not None else pickle.dumps(obj)
        self.push.send(payload + hmac.new(key or self.key, payload, hashlib.sha256).digest())

    def requests_received(self):
        n = 0
        while self.pull.poll(0):
            self.pull.recv()
            n += 1
        return n

    def close(self):
        for s in (self.push, self.pull):
            if s is not None:
                s.close(0)
        self.ctx.term()


def start_host(binary, args, env_extra, log_path, attach=True, rank0=None):
    r, w = os.pipe()
    env = dict(os.environ)
    env["TLLM_FRONTEND_READY_FD"] = str(w)
    env["TLLM_EXECUTOR_FRONTEND_ID"] = "1"
    if attach:
        env["TLLM_EXECUTOR_ATTACH_INFO"] = rank0.attach_info()
    env.update(env_extra)
    log = open(log_path, "wb")
    proc = subprocess.Popen(
        [binary, *args], env=env, pass_fds=(w,), stdout=log, stderr=subprocess.STDOUT
    )
    os.close(w)
    return proc, r, log


def wait_ready(r, timeout):
    """b"R" on READY, b"" on EOF, None on timeout."""
    import select

    ready, _, _ = select.select([r], [], [], timeout)
    if not ready:
        return None
    data = os.read(r, 1)
    os.close(r)
    return data


def port_from_log(path):
    m = re.search(r"event=ready port=(\d+)", Path(path).read_text(errors="replace"))
    return int(m.group(1)) if m else None


def health(port, service):
    with grpc.insecure_channel(f"127.0.0.1:{port}") as ch:
        try:
            resp = health_pb2_grpc.HealthStub(ch).Check(
                health_pb2.HealthCheckRequest(service=service), timeout=5
            )
            return health_pb2.HealthCheckResponse.ServingStatus.Name(resp.status)
        except grpc.RpcError as e:
            return e.code().name


def call_code(port, method, streaming):
    with grpc.insecure_channel(f"127.0.0.1:{port}") as ch:
        ident = lambda b: b  # noqa: E731 - raw bytes in and out
        try:
            if streaming:
                list(
                    ch.unary_stream(method, request_serializer=ident, response_deserializer=ident)(
                        b"", timeout=5
                    )
                )
            else:
                ch.unary_unary(method, request_serializer=ident, response_deserializer=ident)(
                    b"", timeout=5
                )
            return "OK"
        except grpc.RpcError as e:
            return e.code().name


def wait_exit(proc, timeout):
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        return None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--bin", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ready-timeout", type=float, default=120.0)
    ap.add_argument("--template", type=Path, default=None, help="W5 template bundle directory")
    ap.add_argument(
        "--startup-requests",
        type=Path,
        default=Path(__file__).resolve().parent / "w5_startup_requests.jsonl",
        help="the startup corpus compiled into the binary (only its line count is used)",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": str(detail)})
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)

    with tempfile.TemporaryDirectory(prefix="d1smoke-") as ipc_dir:
        # 1) normal start, health, UNIMPLEMENTED, bad frames, a batch, then the lane sentinel.
        rank0 = FakeRank0(ipc_dir)
        log1 = args.out / "host-normal.log"
        t0 = time.monotonic()
        proc, r, log = start_host(
            args.bin,
            [
                "--listen",
                "127.0.0.1:0",
                "--diag-out",
                str(args.out / "diag"),
                "--log-level",
                "debug",
            ],
            {},
            log1,
            rank0=rank0,
        )
        got = wait_ready(r, args.ready_timeout)
        check("ready_byte", got == b"R", f"got={got!r} after {time.monotonic() - t0:.2f}s")
        port = port_from_log(log1)
        check("ready_port_logged", port is not None, port)
        if port:
            check(
                "health_inference_serving",
                health(port, "inference") == "SERVING",
                health(port, "inference"),
            )
            check("health_default_serving", health(port, "") == "SERVING")
            check("health_liveness_serving", health(port, "liveness") == "SERVING")
            check(
                "health_unknown_not_found",
                health(port, "bogus") == "NOT_FOUND",
                health(port, "bogus"),
            )
            code = call_code(port, "/openengine.v1.Inference/Generate", True)
            check("generate_unimplemented", code == "UNIMPLEMENTED", code)
            code = call_code(port, "/openengine.v1.Control/GetServerInfo", False)
            check("control_forward_without_launcher", code == "UNAVAILABLE", code)
            code = call_code(port, "/openengine.v1.Control/LoadLora", False)
            check("control_lora_unimplemented", code == "UNIMPLEMENTED", code)
        meta = args.out / "diag" / "meta.json"
        names = (
            [t["name"] for t in json.loads(meta.read_text())["threads"]] if meta.exists() else []
        )
        check(
            "meta_thread_names",
            {"d1-main", "d1-ipc-send", "d1-ipc-recv", "d1-ctl", "d1-diag"} <= set(names),
            names,
        )
        rank0.send(None, key=os.urandom(32), raw=pickle.dumps([1]))
        rank0.send(None, raw=b"\x80\x04P0\n.")
        rank0.send([{"not": "a response"}])
        time.sleep(0.5)
        check("host_alive_after_bad_frames", proc.poll() is None)
        rank0.send([None])
        rc = wait_exit(proc, 15)
        log.close()
        text = log1.read_text(errors="replace")
        check("sentinel_exit_code_0", rc == 0, rc)
        check("sentinel_logged", "event=engine_shutdown_sentinel" in text)
        counters = re.search(r"event=ipc_counters (.*)", text)
        c = dict(kv.split("=", 1) for kv in counters.group(1).split()) if counters else {}
        check("bad_hmac_counted", c.get("bad_hmac") == "1", c)
        check("decode_error_counted", c.get("decode_errors") == "1", c)
        check("batch_delivered", c.get("batches") == "1", c)
        check("nothing_sent_to_rank0", rank0.requests_received() == 0 and c.get("sent") == "0")
        rank0.close()

        # 2) SIGTERM after READY.
        rank0 = FakeRank0(ipc_dir)
        log2 = args.out / "host-sigterm.log"
        proc, r, log = start_host(args.bin, ["--listen", "127.0.0.1:0"], {}, log2, rank0=rank0)
        ok = wait_ready(r, args.ready_timeout) == b"R"
        proc.send_signal(signal.SIGTERM)
        rc = wait_exit(proc, 10)
        log.close()
        check("sigterm_exit_0", ok and rc == 0, rc)
        rank0.close()

        # 3) Parent dies: the host notices within a few seconds.
        rank0 = FakeRank0(ipc_dir)
        log3 = args.out / "host-orphan.log"
        r, w = os.pipe()
        env = dict(
            os.environ,
            TLLM_EXECUTOR_ATTACH_INFO=rank0.attach_info(),
            TLLM_EXECUTOR_FRONTEND_ID="1",
            TLLM_FRONTEND_READY_FD=str(w),
        )
        wrapper = subprocess.Popen(
            [
                "bash",
                "-c",
                '"$0" --listen 127.0.0.1:0 >"$1" 2>&1 & echo $! >"$2"; sleep 3',
                args.bin,
                str(log3),
                str(args.out / "orphan.pid"),
            ],
            env=env,
            pass_fds=(w,),
        )
        os.close(w)
        ready = wait_ready(r, args.ready_timeout)
        wrapper.wait()
        pid = int((args.out / "orphan.pid").read_text())
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and Path(f"/proc/{pid}").exists():
            time.sleep(0.2)
        gone = not Path(f"/proc/{pid}").exists()
        check(
            "parent_gone_exit",
            ready == b"R" and gone and "event=launcher_gone" in log3.read_text(errors="replace"),
            f"ready={ready!r} gone={gone}",
        )
        rank0.close()

        # 4) Startup failures: non-zero exit and no READY byte.
        rank0 = FakeRank0(ipc_dir)
        busy = socket.socket()
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        cases = [
            ("fail_missing_attach", ["--listen", "127.0.0.1:0"], {}, False, 3),
            (
                "fail_bad_attach",
                ["--listen", "127.0.0.1:0"],
                {"TLLM_EXECUTOR_ATTACH_INFO": '{"mode": "ray"}'},
                False,
                3,
            ),
            (
                "fail_lane_zero",
                ["--listen", "127.0.0.1:0"],
                {"TLLM_EXECUTOR_FRONTEND_ID": "0"},
                True,
                3,
            ),
            ("fail_port_in_use", ["--listen", f"127.0.0.1:{busy.getsockname()[1]}"], {}, True, 4),
            (
                "fail_missing_template",
                ["--listen", "127.0.0.1:0", "--template", "/nonexistent/t.pkl"],
                {},
                True,
                4,
            ),
            ("fail_bad_cli", ["--listen", "127.0.0.1:0", "--grpc-threads", "0"], {}, True, 2),
        ]
        for name, cli, env_extra, attach, want in cases:
            logp = args.out / f"host-{name}.log"
            proc, r, log = start_host(args.bin, cli, env_extra, logp, attach=attach, rank0=rank0)
            rc = wait_exit(proc, 60)
            got = wait_ready(r, 1)
            log.close()
            check(name, rc == want and got == b"", f"rc={rc} want={want} ready={got!r}")
        busy.close()
        rank0.close()

    # 5) Control plane against a fake launcher (host_smoke_control.py).
    import host_smoke_control

    host_smoke_control.run(args, check, sys.modules[__name__])

    failed = [c for c in checks if not c["ok"]]
    (args.out / "host_smoke.json").write_text(
        json.dumps({"checks": checks, "failed": len(failed)}, indent=1)
    )
    print(f"host smoke: {len(checks) - len(failed)}/{len(checks)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
