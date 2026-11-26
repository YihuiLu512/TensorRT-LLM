#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate or verify Python/gRPC bindings for tensorrt_llm/contracts/serve_engine/v1."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

_PROTO_NAMES = (
    "common",
    "disagg",
    "stats",
    "request",
    "output",
    "capabilities",
    "session",
    "control",
)
_GRPC_PROTO_NAMES = ("session", "control")
_BINDINGS_PACKAGE = "tensorrt_llm.contracts._generated.serve_engine.v1"
_COPYRIGHT_HEADER = (
    "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
    "All rights reserved.\n"
    "# SPDX-License-Identifier: Apache-2.0\n\n"
)
_MARKER_NAME = ".contracts-generated"
_MARKER_CONTENT = "Owned by scripts/generate_contract_protos.py; safe to replace.\n"
_INIT_CONTENT = (
    _COPYRIGHT_HEADER
    + '"""Generated Python bindings for trtllm.serve_engine.v1 (protocol v1.1)."""\n'
)


def _sha256_tree(proto_root: Path) -> tuple[dict[str, str], str]:
    per_file: dict[str, str] = {}
    h = hashlib.sha256()
    for name in sorted(_PROTO_NAMES):
        rel = f"trtllm/serve_engine/v1/{name}.proto"
        data = (proto_root / rel).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        per_file[rel] = digest
        h.update(f"{rel}\0{digest}\n".encode("utf-8"))
    return per_file, f"sha256-tree-v1:{h.hexdigest()}"


def _rewrite_generated(path: Path, bindings_pkg: str) -> None:
    text = path.read_text(encoding="utf-8")
    text = re.sub(
        r"^from trtllm\.serve_engine\.v1 import ([A-Za-z0-9_]+) as ",
        r"from . import \1 as ",
        text,
        flags=re.MULTILINE,
    )
    for name in _PROTO_NAMES:
        text = text.replace(
            f"'trtllm.serve_engine.v1.{name}_pb2'",
            f"'{bindings_pkg}.{name}_pb2'",
        )
    if re.search(
        r"^(?:from\s+trtllm\.serve_engine|import\s+trtllm\.serve_engine)",
        text,
        flags=re.MULTILINE,
    ):
        raise RuntimeError(f"Retained top-level trtllm.serve_engine import in {path}")
    if text.startswith("# -*- coding: utf-8 -*-\n"):
        text = text.replace(
            "# -*- coding: utf-8 -*-\n",
            f"# -*- coding: utf-8 -*-\n{_COPYRIGHT_HEADER}",
            1,
        )
    else:
        text = _COPYRIGHT_HEADER + text
    path.write_text(text, encoding="utf-8", newline="\n")


def generate_to_dir(
    proto_root: Path,
    out_dir: Path,
    bindings_pkg: str = _BINDINGS_PACKAGE,
) -> dict[str, bytes]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        proto_files = [
            str(proto_root / f"trtllm/serve_engine/v1/{name}.proto") for name in _PROTO_NAMES
        ]
        cmd = [
            sys.executable,
            "-m",
            "grpc_tools.protoc",
            f"-I{proto_root}",
            f"--python_out={tmp_path}",
            f"--pyi_out={tmp_path}",
            f"--grpc_python_out={tmp_path}",
            *proto_files,
        ]
        subprocess.run(cmd, check=True)
        pkg_dir = tmp_path / "trtllm/serve_engine/v1"
        artifacts: dict[str, bytes] = {}
        for name in _PROTO_NAMES:
            for suffix in ("_pb2.py", "_pb2.pyi"):
                p = pkg_dir / f"{name}{suffix}"
                _rewrite_generated(p, bindings_pkg)
                artifacts[p.name] = p.read_bytes()
        for name in _GRPC_PROTO_NAMES:
            p = pkg_dir / f"{name}_pb2_grpc.py"
            _rewrite_generated(p, bindings_pkg)
            artifacts[p.name] = p.read_bytes()
        artifacts["__init__.py"] = _INIT_CONTENT.encode("utf-8")
        artifacts[_MARKER_NAME] = _MARKER_CONTENT.encode("utf-8")
    return artifacts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--proto-root",
        type=Path,
        default=None,
        help="Override proto root directory (contains trtllm/serve_engine/v1/*.proto).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Override generated Python output directory.",
    )
    parser.add_argument(
        "--bindings-package",
        type=str,
        default=_BINDINGS_PACKAGE,
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    proto_root = args.proto_root or (project_root / "tensorrt_llm/contracts/serve_engine/v1/proto")
    out_dir = args.out_dir or (project_root / "tensorrt_llm/contracts/_generated/serve_engine/v1")
    manifest_path = project_root / "tensorrt_llm/contracts/serve_engine/v1/manifest.json"

    per_file, tree_digest = _sha256_tree(proto_root)
    artifacts = generate_to_dir(proto_root, out_dir, args.bindings_package)

    if args.check:
        if not out_dir.is_dir():
            print(f"Missing generated dir: {out_dir}", file=sys.stderr)
            return 1
        expected_names = set(artifacts.keys())
        actual_names = {p.name for p in out_dir.iterdir() if p.is_file()}
        if expected_names != actual_names:
            print(
                f"File mismatch: extra={actual_names - expected_names} missing={expected_names - actual_names}",
                file=sys.stderr,
            )
            return 1
        for name, expected in artifacts.items():
            actual = (out_dir / name).read_bytes()
            if actual != expected:
                print(f"Drift in {out_dir / name}", file=sys.stderr)
                return 1
        if args.proto_root is None and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("tree_digest") != tree_digest:
                print(
                    f"Manifest tree_digest drift: {manifest.get('tree_digest')} != {tree_digest}",
                    file=sys.stderr,
                )
                return 1
        print(f"OK: {len(artifacts)} generated files match ({tree_digest})")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in list(out_dir.iterdir()):
        if old.is_file():
            old.unlink()
    for name, content in artifacts.items():
        (out_dir / name).write_bytes(content)

    if args.proto_root is None:
        import google.protobuf
        import grpc

        manifest = {
            "contract": "trtllm.serve_engine.v1",
            "protocol_version": {"major": 1, "minor": 1},
            "tree_digest": tree_digest,
            "files": per_file,
            "generator": {
                "grpcio": grpc.__version__,
                "protobuf": google.protobuf.__version__,
            },
            "runtime_floors": {
                "protobuf": "5.27.2",
                "grpcio": "1.67.1",
            },
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(f"Generated {len(artifacts)} files into {out_dir} ({tree_digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
