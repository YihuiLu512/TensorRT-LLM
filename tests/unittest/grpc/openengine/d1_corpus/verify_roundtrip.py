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
"""V-03 check: streams re-encoded by the C++ pickle encoder load in Python and equal the originals.

For every corpus item marked ``v03`` (GenerationRequest, CancellingRequest), loads the original
stream and the C++ re-encoded stream (``oehostPickleCorpusTest`` writes them to D1_V03_OUT_DIR)
with the real ``pickle.loads`` and compares them field by field (``vars()`` recursively; numpy
arrays by dtype, shape and value; floats by bit pattern). A positive control first checks that
the comparison reports a changed field. Run with the image's Python and the source tree on
PYTHONPATH. Exit code 0 only when every item matches and the control fired.
"""

import argparse
import copy
import json
import math
import pickle
import struct
import sys
from pathlib import Path


def diff(a, b, path="$"):
    """First difference between two unpickled values, or None."""
    if type(a) is not type(b):
        return f"{path}: type {type(a).__name__} != {type(b).__name__}"
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - the image always has numpy
        np = None
    if np is not None and isinstance(a, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
            return f"{path}: ndarray differs"
        return None
    if isinstance(a, float):
        if struct.pack(">d", a) != struct.pack(">d", b) and not (math.isnan(a) and math.isnan(b)):
            return f"{path}: {a!r} != {b!r}"
        return None
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, dict):
        if list(a.keys()) != list(b.keys()):
            return f"{path}: keys {list(a.keys())} != {list(b.keys())}"
        for k in a:
            d = diff(a[k], b[k], f"{path}[{k!r}]")
            if d:
                return d
        return None
    if isinstance(a, (set, frozenset)):
        return None if a == b else f"{path}: {a!r} != {b!r}"
    if hasattr(a, "__dict__") and not isinstance(a, type):
        return diff(vars(a), vars(b), f"{path}.__dict__")
    return None if a == b else f"{path}: {a!r} != {b!r}"


def positive_control(original):
    """The comparison must notice a one-field change (otherwise a pass means nothing)."""
    changed = copy.deepcopy(original)
    if hasattr(changed, "sampling_params"):
        changed.sampling_params.temperature = (changed.sampling_params.temperature or 0.0) + 0.5
    else:
        changed.id = (changed.id or 0) + 1
    return diff(original, changed) is not None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument(
        "--reencoded", required=True, type=Path, help="D1_V03_OUT_DIR of oehostPickleCorpusTest"
    )
    ap.add_argument("--out", type=Path, help="JSON result file")
    args = ap.parse_args()

    manifest = json.loads((args.corpus / "MANIFEST.json").read_text())
    index = {e["name"]: e for e in json.loads((args.reencoded / "index.json").read_text())}
    results, failures, control = [], 0, None
    for item in manifest["items"]:
        if not item.get("v03"):
            continue
        name = item["name"]
        entry = {"name": name, "group": item["group"]}
        if name not in index:
            entry["result"] = "missing"
            failures += 1
            results.append(entry)
            continue
        original = pickle.loads((args.corpus / item["file"]).read_bytes())  # nosec B301 - own corpus
        again_bytes = (args.reencoded / index[name]["file"]).read_bytes()
        entry["protocol"] = again_bytes[1] if again_bytes[:1] == b"\x80" else None
        try:
            again = pickle.loads(again_bytes)  # nosec B301 - produced by the test from the corpus
        except Exception as e:  # noqa: BLE001 - any load failure is a V-03 failure, reported per item
            entry["result"] = f"load_error: {type(e).__name__}: {e}"
            failures += 1
            results.append(entry)
            continue
        if control is None:
            control = positive_control(original)
        d = diff(original, again)
        entry["result"] = "equal" if d is None else f"differs: {d}"
        failures += d is not None
        results.append(entry)
    summary = {
        "items": len(results),
        "equal": sum(r["result"] == "equal" for r in results),
        "failures": failures,
        "positive_control_detected_change": control,
    }
    print(json.dumps(summary))
    if args.out:
        args.out.write_text(json.dumps({"summary": summary, "items": results}, indent=1))
    ok = failures == 0 and control is True and summary["items"] > 0
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
