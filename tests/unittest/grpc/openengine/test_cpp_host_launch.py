# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI, launcher ordering and process spawning of --openengine-host-impl cpp."""

import json
import socket
import sys
import textwrap
from types import SimpleNamespace
from unittest import mock

import pytest

grpc = pytest.importorskip(  # noqa: E402
    "grpc", reason='gRPC runtime not installed (pip install "grpcio>=1.73.1,<2")'
)
pytest.importorskip("grpc_health", reason="gRPC health runtime not installed")

import click  # noqa: E402

import tensorrt_llm.grpc.openengine.server as oe_server  # noqa: E402
from tensorrt_llm.grpc.openengine import cpp_host  # noqa: E402
from tensorrt_llm.serve import _frontend_processes  # noqa: E402

pytestmark = pytest.mark.cpu_only


class _StopLaunch(Exception):
    pass


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def host_binary(tmp_path, monkeypatch) -> str:
    path = tmp_path / "trtllm-openengine-host"
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(0o755)
    monkeypatch.setenv(cpp_host.CPP_HOST_BIN_ENV, str(path))
    monkeypatch.delenv(cpp_host.CPP_HOST_ARGS_ENV, raising=False)
    return str(path)


def _invoke_serve(tmp_path, *arguments: str):
    """Run the serve CLI up to launch_server, which is mocked."""
    from tensorrt_llm.commands import serve as serve_cmd

    with (
        mock.patch.object(serve_cmd, "get_is_diffusion_only_model", return_value=False),
        mock.patch.object(serve_cmd, "device_count", return_value=1),
        mock.patch.object(oe_server, "launch_server") as launch,
    ):
        serve_cmd.main(args=[str(tmp_path), *arguments], standalone_mode=False)
    return launch


def test_cli_default_keeps_the_python_host(tmp_path) -> None:
    """Without the hidden option the launch is what it was: Python host, one frontend."""
    launch = _invoke_serve(tmp_path, "--grpc", "--grpc-protocol", "openengine")
    assert launch.call_args.kwargs["host_impl"] == "python"
    assert launch.call_args.args[2]["num_serve_frontends"] == 1


@pytest.mark.parametrize("frontends", [[], ["--num_serve_frontends", "2"]])
def test_cli_cpp_runs_two_frontends(tmp_path, frontends) -> None:
    launch = _invoke_serve(
        tmp_path,
        "--grpc",
        "--grpc-protocol",
        "openengine",
        "--openengine-host-impl",
        "cpp",
        *frontends,
    )
    assert launch.call_args.kwargs["host_impl"] == "cpp"
    assert launch.call_args.args[2]["num_serve_frontends"] == 2


@pytest.mark.parametrize("value", ["1", "4"])
def test_cli_cpp_rejects_another_frontend_count(tmp_path, value) -> None:
    with pytest.raises(click.UsageError, match="exactly 2 frontends"):
        _invoke_serve(
            tmp_path,
            "--grpc",
            "--grpc-protocol",
            "openengine",
            "--openengine-host-impl",
            "cpp",
            "--num_serve_frontends",
            value,
        )


def test_cli_cpp_rejects_a_yaml_frontend_count(tmp_path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("num_serve_frontends: 3\n")
    with pytest.raises(click.UsageError, match="num_serve_frontends=3"):
        _invoke_serve(
            tmp_path,
            "--grpc",
            "--grpc-protocol",
            "openengine",
            "--openengine-host-impl",
            "cpp",
            "--config",
            str(config),
        )


@pytest.mark.parametrize(
    "arguments",
    [
        ["--openengine-host-impl", "cpp"],
        ["--grpc", "--openengine-host-impl", "cpp"],
    ],
)
def test_cli_cpp_requires_the_openengine_grpc_server(arguments) -> None:
    from click.testing import CliRunner

    from tensorrt_llm.commands.serve import serve

    result = CliRunner().invoke(serve, ["nonexistent-model", *arguments])
    assert result.exit_code == 2
    assert "--openengine-host-impl requires --grpc --grpc-protocol openengine" in result.output


def test_cli_option_is_hidden() -> None:
    from tensorrt_llm.commands.serve import serve

    option = next(p for p in serve.params if p.name == "openengine_host_impl")
    assert option.hidden and option.default == "python"


def test_resolve_num_frontends() -> None:
    llm_args = {"num_serve_frontends": 1}
    cpp_host.resolve_cpp_host_num_frontends(llm_args, requested=False)
    assert llm_args["num_serve_frontends"] == 2
    cpp_host.resolve_cpp_host_num_frontends(llm_args, requested=True)
    with pytest.raises(ValueError, match="got num_serve_frontends=8"):
        cpp_host.resolve_cpp_host_num_frontends({"num_serve_frontends": 8}, requested=True)


def test_launcher_prerequisites_are_listed_together() -> None:
    cpp_host.check_cpp_host_llm_args({"num_serve_frontends": 2}, perf_metrics_enabled=False)
    with pytest.raises(ValueError) as error:
        cpp_host.check_cpp_host_llm_args(
            {
                "num_serve_frontends": 2,
                "num_postprocess_workers": 1,
                "orchestrator_type": "ray",
                "enable_resource_governor": True,
                "skip_tokenizer_init": True,
                "speculative_config": {"decoding_type": "Eagle3", "max_draft_len": 3},
            },
            perf_metrics_enabled=True,
        )
    message = str(error.value)
    for needle in (
        "num_postprocess_workers=0",
        "orchestrator_type",
        "enable_resource_governor",
        "return_perf_metrics",
        "tokenizer",
        "no speculative decoding",
    ):
        assert needle in message


@pytest.mark.parametrize(
    "speculative_config",
    [
        {"decoding_type": "Eagle3", "max_draft_len": 3},
        {"decoding_type": "MTP", "num_nextn_predict_layers": 1},
        SimpleNamespace(decoding_type="Eagle3"),
    ],
)
def test_launcher_prerequisites_reject_speculative_decoding(speculative_config) -> None:
    with pytest.raises(ValueError, match="no speculative decoding"):
        cpp_host.check_cpp_host_llm_args(
            {"num_serve_frontends": 2, "speculative_config": speculative_config},
            perf_metrics_enabled=False,
        )
    cpp_host.check_cpp_host_llm_args(
        {"num_serve_frontends": 2, "speculative_config": None}, perf_metrics_enabled=False
    )


def test_resolve_binary(tmp_path, monkeypatch) -> None:
    executable = tmp_path / "host"
    executable.write_text("#!/bin/sh\n")
    executable.chmod(0o755)
    assert cpp_host.resolve_cpp_host_binary({cpp_host.CPP_HOST_BIN_ENV: str(executable)}) == str(
        executable
    )
    plain = tmp_path / "plain"
    plain.write_text("")
    with pytest.raises(FileNotFoundError, match="not an executable"):
        cpp_host.resolve_cpp_host_binary({cpp_host.CPP_HOST_BIN_ENV: str(plain)})
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=cpp_host.CPP_HOST_BIN_ENV):
        cpp_host.resolve_cpp_host_binary({})
    (tmp_path / cpp_host.CPP_HOST_BINARY).symlink_to(executable)
    assert cpp_host.resolve_cpp_host_binary({}) == str(tmp_path / cpp_host.CPP_HOST_BINARY)


def test_command_line(monkeypatch) -> None:
    monkeypatch.setenv(cpp_host.CPP_HOST_ARGS_ENV, "--grpc-threads 8 --diag-out '/tmp/d 1'")
    command = cpp_host.cpp_host_command(
        "/bin/host", listen=("::", 50051), launcher_port=40000, template_dir="/t"
    )
    assert command == [
        "/bin/host",
        "--listen",
        "[::]:50051",
        "--launcher-endpoint",
        "127.0.0.1:40000",
        "--template",
        "/t",
        "--grpc-threads",
        "8",
        "--diag-out",
        "/tmp/d 1",
    ]
    with pytest.raises(ValueError, match="--listen"):
        cpp_host.cpp_host_command(
            "/bin/host",
            listen=("0.0.0.0", 1),
            launcher_port=2,
            template_dir="/t",
            extra_args=["--listen=0.0.0.0:9"],
        )


def _launch_cpp(monkeypatch, tmp_path, events, spawn, llm_args=None, port=None):
    """Run launch_server in cpp mode with the engine, server and support stubbed."""

    class _Llm:
        def __init__(self, **kwargs) -> None:
            events.append(("llm", kwargs["num_serve_frontends"]))
            self._executor = SimpleNamespace(_fatal_error=None, _engine_dead=False)

        def _check_health(self) -> bool:
            return True

        def shutdown(self) -> None:
            events.append(("llm.shutdown",))

    class _Support:
        @classmethod
        def for_llm(cls, llm, model):
            events.append(("support", model))
            return cls()

        async def write_bundle(self) -> str:
            events.append(("bundle",))
            return str(tmp_path / "bundle")

        def add_to_server(self, server) -> None:
            events.append(("add_to_server",))

        def close(self) -> None:
            events.append(("support.close",))

    class _Server:
        def __init__(self, **kwargs) -> None:
            events.append(("server", kwargs["host"], kwargs["port"], kwargs.get("frontend")))
            self.port = 45678

        def add_service(self, register) -> None:
            register(self)

        async def start(self) -> None:
            events.append(("server.start",))

        async def stop(self) -> None:
            events.append(("server.stop",))

    def _terminate(children) -> None:
        events.append(("terminate", len(children)))

    monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
    monkeypatch.setattr(oe_server, "PyTorchLLM", _Llm)
    monkeypatch.setattr(oe_server, "OpenEngineServer", _Server)
    monkeypatch.setattr(oe_server, "_spawn_attached_frontends", spawn)
    monkeypatch.setattr(oe_server, "_terminate_attached_frontends", _terminate)
    monkeypatch.setattr(
        oe_server,
        "Coordinator",
        mock.Mock(side_effect=AssertionError("cpp mode has no Coordinator")),
    )
    monkeypatch.setattr(cpp_host, "CppHostSupport", _Support)
    args = {"model": "m", "backend": "pytorch", "num_serve_frontends": 2, **(llm_args or {})}
    oe_server.launch_server("127.0.0.1", port or _free_port(), args, host_impl="cpp")


def test_launcher_serves_its_private_port_before_starting_the_cpp_host(
    host_binary, monkeypatch, tmp_path
) -> None:
    """Template and loopback port come first; the C++ host gets both on its command line."""
    events = []
    port = _free_port()

    def spawn(llm, num_frontends, **kwargs):
        events.append(("spawn", num_frontends, kwargs["command"]))
        raise _StopLaunch

    with pytest.raises(_StopLaunch):
        _launch_cpp(monkeypatch, tmp_path, events, spawn, port=port)
    assert [event[0] for event in events] == [
        "llm",
        "support",
        "bundle",
        "server",
        "add_to_server",
        "server.start",
        "spawn",
        "server.stop",
        "llm.shutdown",
        "support.close",
    ]
    assert events[0] == ("llm", 2)
    assert events[3][1:] == ("127.0.0.1", 0, None)
    assert events[6][1] == 2
    assert events[6][2] == [
        host_binary,
        "--listen",
        f"127.0.0.1:{port}",
        "--launcher-endpoint",
        "127.0.0.1:45678",
        "--template",
        str(tmp_path / "bundle"),
    ]


def test_launcher_stops_the_cpp_host_before_its_server(host_binary, monkeypatch, tmp_path) -> None:
    events = []
    exited = SimpleNamespace(poll=lambda: 1, pid=4242)

    def spawn(llm, num_frontends, **kwargs):
        events.append(("spawn",))
        return [exited]

    # The supervisor or the post-spawn check, whichever sees the exit first, fails the group.
    with pytest.raises(RuntimeError, match="frontend exited"):
        _launch_cpp(monkeypatch, tmp_path, events, spawn)
    names = [event[0] for event in events]
    assert names[names.index("spawn") :] == [
        "spawn",
        "terminate",
        "server.stop",
        "llm.shutdown",
        "support.close",
    ]


@pytest.mark.parametrize(
    ("llm_args", "message"),
    [
        ({"num_postprocess_workers": 2}, "num_postprocess_workers=0"),
        ({"return_perf_metrics": True}, "return_perf_metrics"),
        ({"num_serve_frontends": 3}, "num_serve_frontends=2"),
        (
            {"speculative_config": {"decoding_type": "Eagle3", "max_draft_len": 3}},
            "no speculative decoding",
        ),
    ],
)
def test_launcher_rejects_unsupported_settings_before_loading(
    host_binary, monkeypatch, tmp_path, llm_args, message
) -> None:
    events = []
    with pytest.raises(click.UsageError, match=message):
        _launch_cpp(monkeypatch, tmp_path, events, mock.Mock(), llm_args=llm_args)
    assert events == []


def test_launcher_requires_the_cpp_host_binary(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(cpp_host.CPP_HOST_BIN_ENV, str(tmp_path / "missing"))
    events = []
    with pytest.raises(click.UsageError, match="not an executable"):
        _launch_cpp(monkeypatch, tmp_path, events, mock.Mock())
    assert events == []


_READY_CHILD = textwrap.dedent(
    """
    import json, os, sys, time
    keys = ["TLLM_EXECUTOR_ATTACH_INFO", "TLLM_EXECUTOR_FRONTEND_ID", "TLLM_DISABLE_MPI"]
    with open(sys.argv[1], "w") as file:
        json.dump({key: os.environ.get(key) for key in keys}, file)
    fd = int(os.environ["TLLM_FRONTEND_READY_FD"])
    os.write(fd, b"R")
    os.close(fd)
    time.sleep(60)
    """
)


def test_spawn_group_runs_the_given_command(tmp_path) -> None:
    """A non-Python child attaches through the same environment and READY pipe."""
    out = tmp_path / "env.json"
    children = _frontend_processes._spawn_frontend_group(
        2,
        extra_env={"TLLM_EXECUTOR_ATTACH_INFO": '{"mode": "classic"}'},
        command=[sys.executable, "-c", _READY_CHILD, str(out)],
    )
    try:
        assert len(children) == 1
        assert json.loads(out.read_text()) == {
            "TLLM_EXECUTOR_ATTACH_INFO": '{"mode": "classic"}',
            "TLLM_EXECUTOR_FRONTEND_ID": "1",
            "TLLM_DISABLE_MPI": "1",
        }
    finally:
        _frontend_processes._terminate_attached_frontends(children)


def test_spawn_group_fails_when_the_command_exits_before_ready() -> None:
    failures = []
    with pytest.raises(RuntimeError, match="before signaling READY"):
        _frontend_processes._spawn_frontend_group(
            2,
            command=[sys.executable, "-c", "import sys; sys.exit(3)"],
            report_failure=lambda *args: failures.append(args),
        )
    assert failures == [(3, "server", "model_initialization")]


def test_spawn_group_reexecs_this_command_line_by_default(monkeypatch) -> None:
    seen = []

    def popen(argv, **kwargs):
        seen.append(argv)
        raise _StopLaunch

    monkeypatch.setattr(_frontend_processes.subprocess, "Popen", popen)
    with pytest.raises(_StopLaunch):
        _frontend_processes._spawn_frontend_group(2)
    assert seen == [[sys.executable] + sys.argv]


def test_spawn_attached_frontends_passes_the_command_through(monkeypatch) -> None:
    from tensorrt_llm.executor.proxy import GenerationExecutorProxy

    class _Proxy(GenerationExecutorProxy):
        def __init__(self) -> None:
            pass

        def __del__(self) -> None:
            pass

        def multi_frontend_attach_info(self) -> dict:
            return {"mode": "classic", "hmac_key": "00"}

    group = mock.Mock(return_value=["child"])
    monkeypatch.setattr(_frontend_processes, "_spawn_frontend_group", group)
    children = _frontend_processes._spawn_attached_frontends(
        SimpleNamespace(_executor=_Proxy()), 2, command=["/bin/host", "--x"]
    )
    assert children == ["child"]
    assert group.call_args.kwargs["command"] == ["/bin/host", "--x"]
    env = group.call_args.kwargs["extra_env"]
    assert json.loads(env["TLLM_EXECUTOR_ATTACH_INFO"]) == {"mode": "classic", "hmac_key": "00"}
