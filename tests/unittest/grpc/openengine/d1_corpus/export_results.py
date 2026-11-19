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
"""Python reference values for the C++ host's ResponseDecoder (V-06).

For every ``response_batch`` item of a corpus written by ``gen_corpus.py``, loads the batch with
``pickle.loads`` and records, per element, what the Python host reads from it: the client id,
``LlmResult.is_final`` / ``cached_tokens`` and every field of
``tensorrt_llm.bindings.executor.deserialize_result(LlmResult._result)`` (the same call as
``LlmResult.deserialize``), or the error text ``str(RequestError(error_msg))``.

Run it with the Python of the target image (tensorrt_llm importable):
``python3 export_results.py --corpus <corpus dir> --out <file.json>``.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path


def _enum_value(value):
    for attr in ("value", "__int__"):
        if hasattr(value, attr):
            got = getattr(value, attr)
            return int(got() if callable(got) else got)
    return int(value)


def _error_text(error_msg):
    from tensorrt_llm.executor.utils import RequestError

    if isinstance(error_msg, RequestError):
        return {"message": str(error_msg), "fatal_in_python": False}
    if isinstance(error_msg, str):
        return {"message": str(RequestError(error_msg)), "fatal_in_python": False}
    return {"message": repr(error_msg), "fatal_in_python": True}


def _element(element):
    from tensorrt_llm.bindings import executor as tllm
    from tensorrt_llm.executor.result import ResponseWrapper
    from tensorrt_llm.executor.utils import ErrorResponse

    if element is None:
        return {"kind": "none"}
    wrapped = isinstance(element, ResponseWrapper)
    if wrapped:
        element = element._response
    if isinstance(element, ErrorResponse):
        out = {"kind": "error", "client_id": element.client_id, "request_id": element.request_id}
        out.update(_error_text(element.error_msg))
        return out
    out = {"kind": "result", "client_id": element.client_id, "request_id": element.request_id}
    out["wrapped"] = wrapped
    if element.error_msg is not None:
        out["kind"] = "error"
        out.update(_error_text(element.error_msg))
        return out
    llm_result = element.result
    result = tllm.deserialize_result(llm_result._result)
    out.update(
        {
            "is_final": bool(llm_result.is_final),
            "cached_tokens": int(llm_result.cached_tokens),
            "result": {
                "is_final": bool(result.is_final),
                "output_token_ids": [list(beam) for beam in result.output_token_ids],
                "finish_reasons": [_enum_value(r) for r in result.finish_reasons],
                "sequence_index": int(result.sequence_index),
                "is_sequence_final": bool(result.is_sequence_final),
                "decoding_iter": int(result.decoding_iter),
                "avg_decoded_tokens_per_iter": float(result.avg_decoded_tokens_per_iter),
                "has_context_phase_params": result.context_phase_params is not None,
                "has_request_perf_metrics": result.request_perf_metrics is not None,
            },
        }
    )
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--corpus", required=True, type=Path, help="corpus directory (MANIFEST.json)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    manifest = json.loads((args.corpus / "MANIFEST.json").read_text(encoding="utf-8"))
    batches = {}
    for item in manifest["items"]:
        if item["group"] != "response_batch":
            continue
        data = (args.corpus / item["file"]).read_bytes()
        batches[item["name"]] = {
            "file": item["file"],
            "sha256": item["sha256"],
            "elements": [_element(e) for e in pickle.loads(data)],
        }
    if not batches:
        sys.exit("no response_batch items in the corpus")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"corpus": str(args.corpus), "batches": batches}, indent=1, sort_keys=True),
        encoding="utf-8",
    )
    elements = sum(len(b["elements"]) for b in batches.values())
    print(f"export_results: {len(batches)} batches, {elements} elements -> {args.out}")


if __name__ == "__main__":
    main()
