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
"""V-25: independent Python check of the frames the S-ZR replay stub wrote.

S-ZR (cpp/tensorrt_llm/openengine_host/tools/szr) shares the pickle code of trtllm-openengine-host,
so its output is checked here with CPython only:

1. Every sampled frame (S-ZR --dump-dir: 1/N systematic plus a reservoir per tier) is verified
   with HMAC-SHA256 and loaded with pickle.loads.
2. Its planned time must be a point of the S-NX step grid (capstubs.null_executor.StepClock).
3. Every response in it is compared with the reference S-NX produces for the same request number
   at the same iteration: the request bytes S-ZR received are unpickled, turned into the executor
   request by the product worker's BaseWorker._enqueue_request, enqueued into a NullExecutor with
   the product adapter (capstubs.snx_product.ProductAdapter, i.e. LlmRequest.create_response())
   under request number req_seq, and stepped (cancel_request for a cancelled response) until that
   iteration. Fields compared: class, client_id, request_id, token ids, is_final (LlmResult and
   executor Result), finish reasons; plus the whole element (pickle.dumps of both objects).
4. Count reconciliation: S-ZR's summary against the receiver's (szr_fake_frontend.py, or the D1
   self-report when available: --receiver-summary with frames/responses keys).

--expect-different is the positive control (S-ZR --debug-corrupt-client-id): every sampled frame
must then be judged different. Exit code 0 when the verdict is the expected one.
"""

import argparse
import collections
import hashlib
import hmac
import json
import os
import pickle
import sys


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class Reference:
    """S-NX reference responses, one NullExecutor per request number."""

    def __init__(self, capkit_tools, snx_config, max_seq_len):
        sys.path.insert(0, capkit_tools)
        from capcommon.tiers import TierTable
        from capstubs.null_executor import NullExecutor, SnxConfig, StepClock
        from capstubs.snx_product import ProductAdapter

        from tensorrt_llm.executor.base_worker import BaseWorker

        doc = dict(snx_config)
        doc["out_dir"] = ""
        doc["schema"] = "capkit.snx_config/1"
        self.cfg = SnxConfig.from_doc(doc)
        self.tt = TierTable.load(self.cfg.tier_table) if self.cfg.tier_table else None
        self.clock = (
            StepClock(self.cfg.beat_ns, 0, self.tt, self.cfg.origin_ns, self.cfg.outside_beat_ns)
            if self.tt
            else None
        )
        self.NullExecutor, self.adapter = NullExecutor, ProductAdapter()
        self.enqueue = BaseWorker._enqueue_request
        self.max_seq_len = max_seq_len

    def executor_request(self, gen_request):
        class _Engine:
            kv_cache_transceiver = None
            last = None

            def enqueue_request(self, r, result_wait_queue=None):
                self.last = r
                return 1

        class _Worker:
            pass

        w = _Worker()
        w._lora_manager = None
        w.engine = _Engine()
        w.max_seq_len = self.max_seq_len
        self.enqueue(w, gen_request)
        return w.engine.last

    def responses(self, req_seq, raw_request, take_seq, last_iter, cancel_iter):
        """({iteration: response}, cancel response or None) of one request replayed through S-NX.

        The request is taken on the first step (k of tier take_seq) and advances one iteration per
        step; with cancel_iter it is cancelled once that many iterations are done.
        """
        ne = self.NullExecutor(self.cfg, self.adapter, tier_table=self.tt, start=False)
        ne._next_id = req_seq
        ne.enqueue_request(self.executor_request(pickle.loads(raw_request)))
        emitted, cancel_resp, it, step = {}, None, 0, 0
        pending = False
        if cancel_iter == 0:
            ne.cancel_request(req_seq)
            pending = True
        while True:
            ne._step(step, 0, take_seq if step == 0 else -1, 1)
            step += 1
            got = ne.await_responses(timeout=0)
            if pending:
                if len(got) != 1:
                    raise RuntimeError("cancel step released %d responses" % len(got))
                cancel_resp = got[0]
                break
            it += 1
            if len(got) > 1:
                raise RuntimeError("one request released %d responses in one step" % len(got))
            if got:
                emitted[it] = got[0]
            if req_seq not in ne._active:
                break
            if cancel_iter is not None and it == cancel_iter:
                ne.cancel_request(req_seq)
                pending = True
            elif cancel_iter is None and it >= last_iter:
                break
        return emitted, cancel_resp


def fields_of(resp, deserialize_result):
    """The V-25 fields of one response (LlmResponse; ErrorResponse / ResponseWrapper by type)."""
    out = {"class": type(resp).__module__ + "." + type(resp).__qualname__}
    for name in ("client_id", "request_id"):
        out[name] = getattr(resp, name, None)
    res = getattr(resp, "result", None)
    if res is not None:
        out["llm_result_is_final"] = res.is_final
        r = deserialize_result(res._result)
        out["result_is_final"] = r.is_final
        out["token_ids"] = [list(beam) for beam in r.output_token_ids]
        out["finish_reasons"] = [str(x) for x in r.finish_reasons]
    return out


def check_frame(rec, payload_and_mac, key, requests, ref, deserialize_result):
    """(frame verdict, [difference strings]) for one sampled frame."""
    diffs = []
    payload, mac = payload_and_mac[:-32], payload_and_mac[-32:]
    if not hmac.compare_digest(hmac.new(key, payload, hashlib.sha256).digest(), mac):
        return "bad_hmac", ["HMAC verification failed"]
    batch = pickle.loads(payload)
    if not isinstance(batch, list):
        return "different", ["frame is a %s, not a list" % type(batch).__name__]
    elems = rec["elements"]
    if len(batch) != len(elems):
        diffs.append("frame has %d responses, S-ZR recorded %d" % (len(batch), len(elems)))
    if ref.clock is not None:
        planned, seq, _beat = ref.clock.at_or_after(rec["planned_ns"])
        if planned != rec["planned_ns"] or seq != rec["tier_seq"]:
            diffs.append(
                "planned %d (tier %d) is not an S-NX grid point (next: %d, tier %d)"
                % (rec["planned_ns"], rec["tier_seq"], planned, seq)
            )
    for got, e in zip(batch, elems):
        req_seq, cid, it, state = e[0], e[1], e[2], e[3]
        take_seq = e[7]
        try:
            emitted, cancel_resp = ref.responses(
                req_seq, requests[req_seq], take_seq, it, it if state == "cancelled" else None
            )
            want_obj = cancel_resp if state == "cancelled" else emitted.get(it)
        except (KeyError, RuntimeError) as exc:
            diffs.append("req %d iter %d: no reference (%s)" % (req_seq, it, exc))
            continue
        if want_obj is None:
            diffs.append("req %d: S-NX releases no response at iteration %d" % (req_seq, it))
            continue
        a, b = fields_of(got, deserialize_result), fields_of(want_obj, deserialize_result)
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                diffs.append(
                    "req %d iter %d %s: S-ZR %r, S-NX %r" % (req_seq, it, k, a.get(k), b.get(k))
                )
        if a["client_id"] != cid:
            diffs.append("req %d: client_id %r, S-ZR recorded %r" % (req_seq, a["client_id"], cid))
        if pickle.dumps(got) != pickle.dumps(want_obj):
            diffs.append("req %d iter %d: whole element pickles differently" % (req_seq, it))
    return ("different" if diffs else "equal"), diffs


def reconcile(szr_summary, receiver):
    """Rows (check, S-ZR value, receiver value, ok) of the count reconciliation."""
    c = szr_summary["counters"]
    rows = [
        ("frames", c["frames"], receiver.get("frames")),
        ("responses", c["responses"], receiver.get("responses")),
        ("requests", c["requests"], receiver.get("requests_sent")),
        ("final_responses", c["final_responses"], receiver.get("finals")),
    ]
    out = [(name, s, r, s == r) for name, s, r in rows if r is not None]
    for name in ("bad_hmac", "decode_errors", "send_errors", "template_misses"):
        out.append(("szr." + name, c[name], 0, c[name] == 0))
    for name in ("bad_hmac", "unknown_client", "after_final"):
        if name in receiver:
            out.append(("receiver." + name, None, receiver[name], receiver[name] == 0))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--szr-dir",
        required=True,
        help="S-ZR out dir (szr_launch.json, hmac_key.hex, szr.summary.json, dump/)",
    )
    p.add_argument("--capkit-tools", required=True, help="capkit tools dir (capstubs, capcommon)")
    p.add_argument("--receiver-summary", help="szr_fake_frontend.py --out (or a D1 summary)")
    p.add_argument("--max-seq-len", type=int, default=131072)
    p.add_argument("--min-per-tier", type=int, default=200)
    p.add_argument("--max-frames", type=int, default=0, help="check at most this many (0 = all)")
    p.add_argument("--expect-different", action="store_true", help="positive control run")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    from tensorrt_llm.bindings.executor import deserialize_result

    with open(os.path.join(a.szr_dir, "szr_launch.json"), "r", encoding="utf-8") as f:
        launch = json.load(f)
    with open(os.path.join(a.szr_dir, "hmac_key.hex"), "r", encoding="utf-8") as f:
        key = bytes.fromhex(f.read().strip())
    dump = os.path.join(a.szr_dir, "dump")
    idx = load_jsonl(os.path.join(dump, "frames.jsonl"))
    with open(os.path.join(dump, "frames.bin"), "rb") as f:
        frames_bin = f.read()
    with open(os.path.join(dump, "requests.bin"), "rb") as f:
        req_bin = f.read()
    requests = {
        r["req_seq"]: req_bin[r["offset"] : r["offset"] + r["length"]]
        for r in load_jsonl(os.path.join(dump, "requests.jsonl"))
    }
    ref = Reference(a.capkit_tools, launch["snx_config"], a.max_seq_len)
    if a.max_frames:
        idx = idx[: a.max_frames]
    verdicts = collections.Counter()
    per_tier = collections.Counter()
    examples, elements = [], 0
    for rec in idx:
        data = frames_bin[rec["offset"] : rec["offset"] + rec["length"]]
        verdict, diffs = check_frame(rec, data, key, requests, ref, deserialize_result)
        verdicts[verdict] += 1
        per_tier[rec["tier_seq"]] += 1
        elements += len(rec["elements"])
        if diffs and len(examples) < 20:
            examples.append({"frame_seq": rec["frame_seq"], "diffs": diffs[:5]})
    result = {
        "schema": "d1.v25_result/1",
        "frames_checked": len(idx),
        "elements_checked": elements,
        "verdicts": dict(verdicts),
        "per_tier_frames": {str(k): v for k, v in per_tier.items()},
        "tiers_below_min": sorted(str(k) for k, v in per_tier.items() if v < a.min_per_tier),
        "examples": examples,
        "expect_different": a.expect_different,
    }
    if a.expect_different:
        frames_ok = verdicts["different"] == len(idx) and len(idx) > 0
    else:
        frames_ok = verdicts["equal"] == len(idx) and len(idx) > 0
    recon_ok = True
    summary_path = os.path.join(a.szr_dir, "szr.summary.json")
    if a.receiver_summary and os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            szr_summary = json.load(f)
        with open(a.receiver_summary, "r", encoding="utf-8") as f:
            receiver = json.load(f)
        rows = reconcile(szr_summary, receiver)
        result["reconciliation"] = [
            {"check": n, "szr": s, "receiver": r, "ok": ok} for n, s, r, ok in rows
        ]
        recon_ok = all(ok for *_x, ok in rows)
    result["frames_ok"] = frames_ok
    result["reconciliation_ok"] = recon_ok
    # The positive control corrupts client ids on the wire, so the receiver cannot reconcile there.
    result["pass"] = frames_ok and (recon_ok or a.expect_different)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, sort_keys=True)
    print(
        "V25 frames=%d elements=%d verdicts=%s tiers_below_min=%s reconciliation_ok=%s PASS=%s"
        % (len(idx), elements, dict(verdicts), result["tiers_below_min"], recon_ok, result["pass"])
    )
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
