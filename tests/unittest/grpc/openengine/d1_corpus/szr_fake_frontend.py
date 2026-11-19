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
"""Python stand-in for the attached frontend (lane 1) in front of the S-ZR replay stub.

Reads the attach info S-ZR's launcher wrote (attach.json: request_addr, result_addrs, hmac_key),
PUSH-connects to the request entry and binds lane 1 like trtllm-openengine-host. Sends real
GenerationRequest pickles (ids in frontend 1's namespace, pre-built before the clock starts) at a
fixed rate, optionally a CancellingRequest for every --cancel-every-th request, and counts the
signed result frames it gets back (HMAC verified on every frame; with --decode all, every frame is
unpickled and its responses are counted and matched to the requests). Writes a JSON summary used
by szr_verify.py for the count reconciliation.
"""

import argparse
import hashlib
import hmac
import json
import pickle
import threading
import time

import zmq

FRONTEND_ID = 1


def build_requests(count, max_tokens, first_index):
    from tensorrt_llm.executor.request import CancellingRequest, GenerationRequest
    from tensorrt_llm.executor.utils import namespace_client_id
    from tensorrt_llm.sampling_params import SamplingParams

    reqs, cancels = [], {}
    for i in range(count):
        cid = namespace_client_id(FRONTEND_ID, first_index + i)
        gr = GenerationRequest(
            [1, 2, 3, 4], SamplingParams(max_tokens=max_tokens, detokenize=False), streaming=True
        )
        gr.set_id(cid)
        reqs.append((cid, pickle.dumps(gr)))
        cancels[cid] = pickle.dumps(CancellingRequest(cid))
    return reqs, cancels


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--attach", required=True, help="attach.json written by szr_launch run")
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--rate", type=float, default=1000.0, help="requests per second")
    p.add_argument("--max-tokens", type=int, default=33)
    p.add_argument("--cancel-every", type=int, default=0)
    p.add_argument("--cancel-delay-s", type=float, default=0.05)
    p.add_argument("--decode", choices=("all", "none"), default="all")
    p.add_argument("--drain-timeout-s", type=float, default=60.0)
    p.add_argument("--first-index", type=int, default=1)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    with open(a.attach, "r", encoding="utf-8") as f:
        info = json.load(f)
    key = bytes.fromhex(info["hmac_key"])
    reqs, cancel_bytes = build_requests(a.count, a.max_tokens, a.first_index)
    ctx = zmq.Context()
    pull = ctx.socket(zmq.PULL)
    pull.bind(info["result_addrs"][FRONTEND_ID])
    push = ctx.socket(zmq.PUSH)
    push.connect(info["request_addr"])

    def sign(data):
        return data + hmac.new(key, data, hashlib.sha256).digest()

    sent = {"requests": 0, "cancels": 0}
    done_sending = threading.Event()

    def sender():
        t0 = time.monotonic()
        pending_cancels = []
        for i, (cid, data) in enumerate(reqs):
            due = t0 + i / a.rate
            while True:
                now = time.monotonic()
                while pending_cancels and pending_cancels[0][0] <= now:
                    push.send(sign(cancel_bytes[pending_cancels.pop(0)[1]]))
                    sent["cancels"] += 1
                if now >= due:
                    break
                time.sleep(min(due - now, 0.001))
            push.send(sign(data))
            sent["requests"] += 1
            if a.cancel_every and (i + 1) % a.cancel_every == 0:
                pending_cancels.append((time.monotonic() + a.cancel_delay_s, cid))
        for when, cid in pending_cancels:
            time.sleep(max(0.0, when - time.monotonic()))
            push.send(sign(cancel_bytes[cid]))
            sent["cancels"] += 1
        done_sending.set()

    th = threading.Thread(target=sender, daemon=True)
    th.start()
    known = {cid for cid, _ in reqs}
    st = {
        "frames": 0,
        "bytes": 0,
        "bad_hmac": 0,
        "responses": 0,
        "finals": 0,
        "unknown_client": 0,
        "after_final": 0,
        "class_names": {},
    }
    finals = set()
    deadline = None
    poller = zmq.Poller()
    poller.register(pull, zmq.POLLIN)
    t_start = time.monotonic()
    while True:
        if done_sending.is_set() and deadline is None:
            deadline = time.monotonic() + a.drain_timeout_s
        if deadline is not None and (
            time.monotonic() > deadline or (a.decode == "all" and len(finals) >= len(reqs))
        ):
            break
        if not poller.poll(100):
            continue
        while True:
            try:
                msg = pull.recv(zmq.NOBLOCK)
            except zmq.Again:
                break
            st["frames"] += 1
            st["bytes"] += len(msg)
            body, mac = msg[:-32], msg[-32:]
            if not hmac.compare_digest(hmac.new(key, body, hashlib.sha256).digest(), mac):
                st["bad_hmac"] += 1
                continue
            if a.decode == "none":
                continue
            for r in pickle.loads(body):
                st["responses"] += 1
                name = type(r).__module__ + "." + type(r).__qualname__
                st["class_names"][name] = st["class_names"].get(name, 0) + 1
                if r.client_id not in known:
                    st["unknown_client"] += 1
                if r.client_id in finals:
                    st["after_final"] += 1
                if r.result.is_final:
                    st["finals"] += 1
                    finals.add(r.client_id)
    th.join(timeout=5)
    st.update(
        {
            "schema": "d1.szr_fake_frontend/1",
            "requests_sent": sent["requests"],
            "cancels_sent": sent["cancels"],
            "requests_finalized": len(finals),
            "elapsed_s": time.monotonic() - t_start,
            "decode": a.decode,
            "rate": a.rate,
            "count": a.count,
            "max_tokens": a.max_tokens,
        }
    )
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=1, sort_keys=True)
    print(
        json.dumps(
            {k: st[k] for k in ("requests_sent", "frames", "responses", "finals", "bad_hmac")}
        )
    )
    pull.close(0)
    push.close(0)
    ctx.term()


if __name__ == "__main__":
    main()
