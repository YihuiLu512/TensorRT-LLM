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
"""Process-level control-plane checks of trtllm-openengine-host (used by host_smoke.py).

A fake launcher private port (grpc.health.v1, openengine.v1.Control and
trtllm.private.v1.CppHostSupport, all scripted) and a scripted rank0 that decodes the host's
request frames without importing tensorrt_llm. Covers the capability rewrite through the binary,
launcher health supervision and loss (exit code 5), the diag self-report files, the startup
validation (including a wrong HMAC key), Control.Abort and the SIGTERM drain with in-flight
streams (every stream gets its terminal event before the host exits; the host never sends None).
"""

import copyreg
import hashlib
import hmac
import io
import json
import pickle
import sys
import threading
import time
from concurrent import futures
from pathlib import Path

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

_REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(_REPO / "tensorrt_llm" / "grpc" / "openengine"))
from _generated import generation_pb2 as gen_pb2  # noqa: E402
from _generated import kv_pb2, lifecycle_pb2, lora_pb2, model_pb2, server_pb2  # noqa: E402
from _generated import openengine_pb2_grpc as oe_grpc  # noqa: E402
from _private_generated import cpp_host_support_pb2 as priv_pb2  # noqa: E402
from _private_generated import cpp_host_support_pb2_grpc as priv_grpc  # noqa: E402

_BUILTINS = {("builtins", "frozenset"): frozenset, ("builtins", "set"): set}


class _Stub:
    """An object of a class that only exists by name (module, qualname)."""

    _g = None

    def __init__(self, *args):
        self.args = args

    def __setstate__(self, state):
        self.state = state

    def __reduce_ex__(self, protocol):
        if hasattr(self, "state"):
            return (copyreg.__newobj__, (type(self),), self.state)
        return (type(self), self.args)


_STUB_CLASSES = {}


def _stub_class(module, name):
    key = (module, name)
    if key not in _STUB_CLASSES:
        cls = type(name.split(".")[-1], (_Stub,), {"_g": key})
        cls.__module__ = module
        cls.__qualname__ = name
        _STUB_CLASSES[key] = cls
    return _STUB_CLASSES[key]


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _BUILTINS:
            return _BUILTINS[(module, name)]
        if module == "_codecs" and name == "encode":
            import codecs

            return codecs.encode
        return _stub_class(module, name)


class _Pickler(pickle._Pickler):
    def save_global(self, obj, name=None):
        if isinstance(obj, type) and issubclass(obj, _Stub) and obj is not _Stub:
            module, qualname = obj._g
            self.save(module)
            self.save(qualname)
            self.write(pickle.STACK_GLOBAL)
            self.memoize(obj)
            return
        super().save_global(obj, name)


def loads(data):
    return _Unpickler(io.BytesIO(data)).load()


def dumps(obj):
    out = io.BytesIO()
    _Pickler(out, protocol=4).dump(obj)
    return out.getvalue()


class ScriptedRank0:
    """rank0 stand-in on top of host_smoke.FakeRank0's sockets.

    Requests stay in flight until the host cancels them; a CancellingRequest is answered with the
    bundle's sample final LlmResponse, re-addressed to the cancelled client id.
    """

    def __init__(self, base, template_dir):
        self.base = base
        sample = loads((Path(template_dir) / "response_sample.pkl").read_bytes())
        self.final = next(
            e
            for e in sample
            if getattr(e, "_g", (None, ""))[1] == "LlmResponse" and e.state["result"]
        )
        self.requests = []
        self.cancels = []
        self.none_frames = 0
        self.bad_frames = 0
        self.answered = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _answer(self, client_id):
        self.final.state["client_id"] = client_id
        self.base.send(None, raw=dumps([self.final]))
        self.answered += 1

    def _loop(self):
        poller = self.base.pull
        while not self._stop.is_set():
            if not poller.poll(50):
                continue
            frame = poller.recv()
            payload, mac = frame[:-32], frame[-32:]
            if not hmac.compare_digest(
                mac, hmac.new(self.base.key, payload, hashlib.sha256).digest()
            ):
                self.bad_frames += 1
                continue
            obj = loads(payload)
            with self._lock:
                if obj is None:
                    self.none_frames += 1
                    continue
                name = obj._g[1]
                cid = obj.state["id"]
                if name == "CancellingRequest":
                    self.cancels.append(cid)
                    self._answer(cid)
                else:
                    self.requests.append(cid)

    def close(self):
        self._stop.set()
        self._thread.join()


class FakeLauncher:
    """The launcher's private port with scripted answers."""

    def __init__(self, hmac_key):
        self.hmac_key = hmac_key
        self.validate_calls = 0
        self.health = health.HealthServicer()
        self.health.set("", health_pb2.HealthCheckResponse.SERVING)
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
        health_pb2_grpc.add_HealthServicer_to_server(self.health, self.server)
        oe_grpc.add_ControlServicer_to_server(_Control(), self.server)
        priv_grpc.add_CppHostSupportServicer_to_server(_Support(self), self.server)
        self.port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()

    @property
    def endpoint(self):
        return f"127.0.0.1:{self.port}"

    def set_serving(self, serving):
        self.health.set(
            "",
            health_pb2.HealthCheckResponse.SERVING
            if serving
            else health_pb2.HealthCheckResponse.NOT_SERVING,
        )

    def stop(self):
        self.server.stop(0).wait()


class _Control(oe_grpc.ControlServicer):
    def GetServerInfo(self, request, context):
        info = server_pb2.ServerInfo(
            engine_name="tensorrt_llm", engine_version="fake", instance_id="fake-instance"
        )
        info.capacity.max_loras = 4
        info.capacity.max_running_requests = 64
        info.extra.update(
            {
                "trtllm.conventions_version": 3,
                "trtllm_supports_dp_rank_targeting": True,
                "trtllm_supports_subagent_affinity": False,
                "trtllm.future.key": True,
            }
        )
        return info

    def GetModelInfo(self, request, context):
        info = model_pb2.ModelInfo(
            model_id="fake-model",
            served_model_name="fake-model",
            supports_text_input=True,
            supports_token_ids_input=True,
            supports_lora=False,
            max_context_length=4096,
        )
        info.extra.update(
            {
                "trtllm.stopping.stop_text": True,
                "trtllm.request.conversation_id": True,
                "trtllm.sampling.seed_scope": "batch_dependent",
                "trtllm_supported_modalities": ["image"],
            }
        )
        g = info.generation
        g.output_logprobs.supported = True
        g.output_logprobs.max_top_n = 100
        g.max_num_sequences = 16
        g.supports_stop_in_output = True
        g.supports_cache_salt = True
        g.supports_priority = False
        return info

    def GetLoad(self, request, context):
        load = server_pb2.LoadInfo(instance_id="fake-instance", running_requests=0)
        load.attributes.update({"trtllm.counters.generate_received": 1234})
        return load

    def Health(self, request, context):
        return lifecycle_pb2.HealthResponse(
            state=lifecycle_pb2.HEALTH_STATE_READY,
            checks=[
                lifecycle_pb2.HealthCheck(name="grpc", state=lifecycle_pb2.HEALTH_STATE_READY),
                lifecycle_pb2.HealthCheck(
                    name="model", state=lifecycle_pb2.HEALTH_STATE_READY, message="fake-model"
                ),
            ],
        )

    def GetKvEventSources(self, request, context):
        return kv_pb2.GetKvEventSourcesResponse()


class _Support(priv_grpc.CppHostSupportServicer):
    """Accepts every correctly signed frame (the comparison itself is W5's ValidateRequestBytes)."""

    def __init__(self, launcher):
        self.launcher = launcher

    def ValidateRequestBytes(self, request, context):
        self.launcher.validate_calls += 1
        verdict = priv_pb2.ValidateRequestBytesResponse
        frame = request.frame
        if not frame:
            return verdict(verdict=verdict.VERDICT_MISSING_FRAME)
        payload, mac = frame[:-32], frame[-32:]
        good = hmac.new(self.launcher.hmac_key, payload, hashlib.sha256).digest()
        if not hmac.compare_digest(mac, good):
            return verdict(verdict=verdict.VERDICT_BAD_FRAME, detail="HMAC verification failed")
        obj = loads(payload)
        if obj is None or obj._g[1] != "GenerationRequest":
            return verdict(verdict=verdict.VERDICT_BAD_FRAME, detail="not a GenerationRequest")
        return verdict(verdict=verdict.VERDICT_EQUAL)


def _channel(port):
    return grpc.insecure_channel(f"127.0.0.1:{port}")


def _health(port, service=""):
    with _channel(port) as ch:
        try:
            r = health_pb2_grpc.HealthStub(ch).Check(
                health_pb2.HealthCheckRequest(service=service), timeout=5
            )
            return health_pb2.HealthCheckResponse.ServingStatus.Name(r.status)
        except grpc.RpcError as e:
            return e.code().name


def _wait(predicate, timeout, step=0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def _events(log_path):
    text = Path(log_path).read_text(errors="replace")
    return [
        line.split("event=", 1)[1].split(" ", 1)[0]
        for line in text.splitlines()
        if "event=" in line
    ]


def _code(fn):
    try:
        result = fn()
        if hasattr(result, "__iter__") and not hasattr(result, "SerializeToString"):
            list(result)
        return "OK"
    except grpc.RpcError as e:
        return e.code().name


def _consume(port, request_id, out):
    req = gen_pb2.GenerateRequest(request_id=request_id, model="smoke-model")
    req.token_ids.ids.extend([1, 2, 3])
    req.extra.update({"detokenize": False})
    msgs = []
    with _channel(port) as ch:
        try:
            for m in oe_grpc.InferenceStub(ch).Generate(req, timeout=60):
                msgs.append(m)
            out[request_id] = ("OK", msgs)
        except grpc.RpcError as e:
            out[request_id] = (e.code().name, msgs)


def run(args, check, h):
    """h: host_smoke's helpers (FakeRank0, start_host, wait_ready, wait_exit, port_from_log)."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="d1ctl-") as ipc_dir:
        _launcher_section(args, check, h, ipc_dir)
        if args.template:
            _generate_section(args, check, h, ipc_dir)
            _bad_key_section(args, check, h, ipc_dir)
        else:
            print("NOT RUN ctl_generate_* (no --template)", flush=True)


def _launcher_section(args, check, h, ipc_dir):
    rank0 = h.FakeRank0(ipc_dir)
    launcher = FakeLauncher(rank0.key)
    diag = args.out / "ctl-diag"
    log_path = args.out / "host-ctl.log"
    cli = [
        "--listen",
        "127.0.0.1:0",
        "--launcher-endpoint",
        launcher.endpoint,
        "--diag-out",
        str(diag),
    ]
    proc, r, log = h.start_host(args.bin, cli, {}, log_path, rank0=rank0)
    got = h.wait_ready(r, args.ready_timeout)
    check("ctl_ready", got == b"R", got)
    port = h.port_from_log(log_path)
    if port:
        check("ctl_health_serving", _health(port) == "SERVING", _health(port))
        with _channel(port) as ch:
            stub = oe_grpc.ControlStub(ch)
            si = stub.GetServerInfo(server_pb2.GetServerInfoRequest(), timeout=10)
            check(
                "ctl_server_info_rewritten",
                si.instance_id == "fake-instance"
                and si.extra["trtllm_supports_dp_rank_targeting"] is False
                and si.extra["trtllm.conventions_version"] == 3
                and "trtllm.future.key" not in si.extra
                and not si.capacity.HasField("max_loras")
                and si.capacity.max_running_requests == 64,
                si,
            )
            mi = stub.GetModelInfo(model_pb2.GetModelInfoRequest(), timeout=10)
            g = mi.generation
            check(
                "ctl_model_info_rewritten",
                g.max_num_sequences == 1
                and not g.output_logprobs.supported
                and not g.output_logprobs.HasField("max_top_n")
                and g.supports_stop_in_output
                and g.supports_cache_salt
                and mi.HasField("supports_text_input")
                and not mi.supports_text_input
                and mi.extra["trtllm.stopping.stop_text"] is False
                and mi.extra["trtllm.request.conversation_id"] is False
                and list(mi.extra["trtllm_supported_modalities"]) == []
                and mi.extra["trtllm.sampling.seed_scope"] == "batch_dependent"
                and mi.max_context_length == 4096,
                mi,
            )
            load = stub.GetLoad(server_pb2.GetLoadRequest(), timeout=10)
            check(
                "ctl_load_local_counters",
                load.instance_id == "fake-instance"
                and load.running_requests == 0
                and load.attributes["trtllm.counters.generate_received"] == 0,
                load,
            )
            hr = stub.Health(lifecycle_pb2.HealthRequest(), timeout=10)
            check("ctl_control_health_ready", hr.state == lifecycle_pb2.HEALTH_STATE_READY, hr)
            codes = {
                "LoadLora": _code(lambda: stub.LoadLora(lora_pb2.LoadLoraRequest(), timeout=5)),
                "UnloadLora": _code(
                    lambda: stub.UnloadLora(lora_pb2.UnloadLoraRequest(), timeout=5)
                ),
                "ListLoras": _code(lambda: stub.ListLoras(lora_pb2.ListLorasRequest(), timeout=5)),
                "SubscribeKvEvents": _code(
                    lambda: stub.SubscribeKvEvents(kv_pb2.SubscribeKvEventsRequest(), timeout=5)
                ),
            }
            check("ctl_unimplemented", set(codes.values()) == {"UNIMPLEMENTED"}, codes)
            sources = stub.GetKvEventSources(kv_pb2.GetKvEventSourcesRequest(), timeout=5)
            check("ctl_kv_sources_forwarded", len(sources.sources) == 0)
        launcher.set_serving(False)
        check(
            "ctl_health_follows_launcher",
            _wait(lambda: _health(port) == "NOT_SERVING", 5),
            _health(port),
        )
        launcher.set_serving(True)
        check("ctl_health_recovers", _wait(lambda: _health(port) == "SERVING", 5), _health(port))
    meta_path = diag / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    names = {t["name"] for t in meta.get("threads", [])}
    check(
        "ctl_meta_json",
        {"d1-main", "d1-ipc-send", "d1-ipc-recv", "d1-watchdog", "d1-ctl", "d1-diag"} <= names
        and meta.get("profile") == "v1"
        and meta.get("control", {}).get("launcher_endpoint") == launcher.endpoint
        and "trtllm_version" in meta.get("build", {}),
        sorted(names),
    )
    time.sleep(2.2)
    t0 = time.monotonic()
    launcher.stop()
    rc = h.wait_exit(proc, 20)
    dt = time.monotonic() - t0
    log.close()
    text = log_path.read_text(errors="replace")
    check(
        "ctl_launcher_loss_exit_5",
        rc == 5 and "event=launcher_gone" in text and "reason=launcher_unreachable" in text,
        f"rc={rc} after {dt:.2f}s",
    )
    jsonl = diag / "diag.jsonl"
    lines = [json.loads(x) for x in jsonl.read_text().splitlines()] if jsonl.exists() else []
    keys = {
        "schema",
        "seq",
        "final",
        "ts_unix_ns",
        "counters",
        "ipc",
        "queues",
        "health",
        "inject",
        "threads",
    }
    check(
        "ctl_diag_jsonl",
        len(lines) >= 3
        and all(keys <= set(x) for x in lines)
        and lines[-1]["final"]
        and [x["seq"] for x in lines] == list(range(len(lines)))
        and lines[-1]["health"]["gone"],
        f"{len(lines)} lines",
    )
    rank0.close()


def _generate_section(args, check, h, ipc_dir):
    rank0 = h.FakeRank0(ipc_dir)
    scripted = ScriptedRank0(rank0, args.template)
    launcher = FakeLauncher(rank0.key)
    log_path = args.out / "host-ctl-generate.log"
    cli = [
        "--listen",
        "127.0.0.1:0",
        "--launcher-endpoint",
        launcher.endpoint,
        "--template",
        str(args.template),
        "--diag-out",
        str(args.out / "ctl-generate-diag"),
    ]
    proc, r, log = h.start_host(args.bin, cli, {}, log_path, rank0=rank0)
    got = h.wait_ready(r, args.ready_timeout)
    expected = sum(1 for x in args.startup_requests.read_text().splitlines() if x.strip())
    check(
        "ctl_startup_validation",
        got == b"R" and launcher.validate_calls == expected,
        f"ready={got!r} validate_calls={launcher.validate_calls}/{expected}",
    )
    port = h.port_from_log(log_path)
    if got != b"R" or not port:
        proc.kill()
        h.wait_exit(proc, 10)
        log.close()
        scripted.close()
        launcher.stop()
        rank0.close()
        return
    out = {}
    threads = [
        threading.Thread(target=_consume, args=(port, rid, out)) for rid in ("abort-1", "drain-1")
    ]
    for t in threads:
        t.start()
    check("ctl_two_in_flight", _wait(lambda: len(scripted.requests) == 2, 10), scripted.requests)
    with _channel(port) as ch:
        stub = oe_grpc.ControlStub(ch)
        running = stub.GetLoad(server_pb2.GetLoadRequest(), timeout=10).running_requests
        check("ctl_load_running_2", running == 2, running)
        resp = stub.Abort(lifecycle_pb2.AbortRequest(request_id="abort-1"), timeout=10)
        check("ctl_abort_aborted", resp.status == lifecycle_pb2.ABORT_STATUS_ABORTED, resp)
        threads[0].join(10)
        status, msgs = out.get("abort-1", ("MISSING", []))
        check(
            "ctl_abort_stream_terminal",
            status == "OK" and msgs and msgs[-1].HasField("finished"),
            f"{status} {[m.WhichOneof('event') for m in msgs]}",
        )
        check(
            "ctl_abort_lowers_running",
            _wait(
                lambda: stub.GetLoad(server_pb2.GetLoadRequest(), timeout=10).running_requests == 1,
                5,
            ),
        )
    t0 = time.monotonic()
    proc.send_signal(15)
    rc = h.wait_exit(proc, 15)
    dt = time.monotonic() - t0
    threads[1].join(10)
    log.close()
    status, msgs = out.get("drain-1", ("MISSING", []))
    check(
        "ctl_sigterm_drain_terminal_event",
        status == "OK" and msgs and msgs[-1].HasField("finished"),
        f"{status} {[m.WhichOneof('event') for m in msgs]}",
    )
    check("ctl_sigterm_exit_0_within_5s", rc == 0 and dt < 5.0, f"rc={rc} after {dt:.2f}s")
    events = _events(log_path)
    order = ["shutdown_begin", "drain_begin", "drain_end", "exit"]
    idx = [events.index(e) if e in events else -1 for e in order]
    check("ctl_sigterm_order", -1 not in idx and idx == sorted(idx), dict(zip(order, idx)))
    scripted.close()
    check(
        "ctl_never_sends_none",
        scripted.none_frames == 0 and scripted.bad_frames == 0 and len(scripted.cancels) == 2,
        f"none={scripted.none_frames} bad={scripted.bad_frames} cancels={len(scripted.cancels)}",
    )
    launcher.stop()
    rank0.close()


def _bad_key_section(args, check, h, ipc_dir):
    import os

    rank0 = h.FakeRank0(ipc_dir)
    launcher = FakeLauncher(os.urandom(32))
    log_path = args.out / "host-ctl-badkey.log"
    cli = [
        "--listen",
        "127.0.0.1:0",
        "--launcher-endpoint",
        launcher.endpoint,
        "--template",
        str(args.template),
    ]
    proc, r, log = h.start_host(args.bin, cli, {}, log_path, rank0=rank0)
    rc = h.wait_exit(proc, 60)
    got = h.wait_ready(r, 1)
    log.close()
    text = log_path.read_text(errors="replace")
    check(
        "ctl_fail_startup_validation_bad_key",
        rc == 4 and got == b"" and "VERDICT_BAD_FRAME" in text,
        f"rc={rc} ready={got!r}",
    )
    launcher.stop()
    rank0.close()
