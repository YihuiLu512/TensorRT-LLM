"""Random-batch stress of attn.decode_dl_rk on a 2-die Rubin GPU (run on a GPU node):

  PYTHONPATH=<dir of _q36k.abi3.so> python3 stress_attn_dl_rk.py [--iters N] [--seed S] [--hashes out.json]

Every iteration draws a decode batch the engine can produce: 1-256 sequences, kv lengths from 1 to 165K tokens (a
fifth inside the FP8 window, so ring-only streams, C-half blocks and sink items all occur), q_len 6 or 1-6 per
sequence. Launches go back to back (PDL between consecutive launches) on one workspace; every 8th batch (every batch
with --repeat R: R more times) runs again and must repeat bitwise. The per-iteration output hashes (--hashes) compare
builds bitwise on the same seed.
"""
import argparse
import json
import math
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import rk_pack as RP  # noqa: E402
import test_attn as T  # noqa: E402
from bench_attn_dl_rk import NTILE, SCALE, fill_e4m3, halves  # noqa: E402
from q36k import attn, ptr, stream  # noqa: E402
from test_die import domain_count, probe  # noqa: E402

DEV = "cuda"
S = 256          # slots (sequences per batch, at most)
HALF = 168_000   # compressed pages per die
MAX_KV = 165_000


def build_store():
    raw, base = halves(HALF * RP.SLAB * 2)
    pages = raw[base:base + 2 * HALF * 2 * RP.SLAB].view(2 * HALF, 2, RP.SLAB)
    g = torch.Generator(device=DEV).manual_seed(3)
    delta = torch.zeros(2, 256, device=DEV)
    delta[:, 128:] = torch.randint(0, 2, (2, 128), device=DEV, generator=g).float()
    tile = torch.empty(NTILE, 2, RP.SLAB, dtype=torch.uint8, device=DEV)
    for i in range(NTILE):
        for h in range(2):
            ck = (torch.randn(128, 256, device=DEV, generator=g) * 8).to(RP.FP8).float()
            cv = (torch.randn(128, 256, device=DEV, generator=g) * 8).to(RP.FP8).float()
            tile[i, h] = RP.encode_block(ck, cv, delta[h])[0]
    for p0 in range(0, 2 * HALF, NTILE):
        p1 = min(2 * HALF, p0 + NTILE)
        pages[p0:p1] = tile[:p1 - p0]
    ring_half = S * (RP.RING // 2) * 2 * RP.PAGE * 512
    wraw, wbase = halves(ring_half)
    fill_e4m3(wraw, 9)
    sinks = torch.empty(S, 2, RP.SINKS, 512, dtype=torch.uint8, device=DEV)
    fill_e4m3(sinks, 11)
    def kv(wpt):  # the layer's storage with a batch's window page table
        return attn.RkKv(pages.data_ptr(), 2 * HALF, wraw.data_ptr() + wbase, RP.RING * S, wpt.data_ptr(),
                         sinks.data_ptr(), S)

    return dict(raw=raw, wraw=wraw, sinks=sinks, kv=kv)


def draw(rng):
    B = rng.choice([1, 2, 3, 5, 8, 13, 23, 40, 64, 100, 154, 175, 200, 232, 256, rng.randint(1, S)])
    kv = [rng.randint(1, 1100) if rng.random() < 0.2 else rng.randint(1100, MAX_KV) for _ in range(B)]
    q = [6] * B if rng.random() < 0.5 else [rng.randint(1, 6) for _ in range(B)]
    q = [min(a, b) for a, b in zip(q, kv)]
    stride = max(1, max(math.ceil(k / RP.PAGE) for k in kv)) + 3
    pt = torch.full((B, stride), -1, dtype=torch.int32)
    for b in range(B):
        n = math.ceil(RP.ws_of(kv[b] - q[b]) / RP.PAGE)
        for k in range(n):
            pt[b, k] = (k & 1) * HALF + rng.randrange(HALF)
    slots = torch.tensor(rng.sample(range(S), B), dtype=torch.int32)
    cu = [0]
    for ql in q:
        cu.append(cu[-1] + ql)
    wpt = RP.window_table(slots.tolist(), kv, q, S, stride).to(DEV)
    return dict(B=B, kv=kv, q=q, pt=pt.to(DEV), stride=stride, slots=slots.to(DEV), wpt=wpt, Tq=cu[-1],
                cu=torch.tensor(cu, dtype=torch.int32, device=DEV), kvt=torch.tensor(kv, dtype=torch.int32, device=DEV))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hashes", default=None)
    ap.add_argument("--sync", action="store_true", help="synchronize after every launch; print the failing batch")
    ap.add_argument("--start", type=int, default=0, help="draw but skip the batches before this iteration")
    ap.add_argument("--repeat", type=int, default=0, help="run every batch this many extra times (all must repeat)")
    a = ap.parse_args()
    assert domain_count() == 2, "needs a 2-die GPU"
    sm_die = probe()[0]
    st = build_store()
    rng = random.Random(a.seed)
    qbuf = T.random_q(S * 6, seed=5)
    w = torch.arange(1, T.OUT_DIM + 1, device=DEV, dtype=torch.int64)
    hashes, bad, live = [], [], []
    for it in range(a.iters):
        bt = draw(rng)
        if it < a.start:
            continue
        out = torch.zeros(bt["Tq"], T.OUT_DIM, dtype=torch.bfloat16, device=DEV)

        def run(o):
            attn.decode_dl_rk(
                out=ptr(o), q_fp8=ptr(qbuf), kv=st["kv"](bt["wpt"]),
                seqs=attn.PagedSeqs(ptr(bt["pt"]), bt["stride"], ptr(bt["kvt"]), ptr(bt["cu"])),
                slots=ptr(bt["slots"]), sm_die=ptr(sm_die), num_seqs=bt["B"], num_tokens=bt["Tq"],
                max_q_len=max(bt["q"]), chunks_per_sm=1, softmax_scale=SCALE, workspace=ptr(T.WORKSPACE),
                workspace_bytes=T.WS_BYTES, stream=stream())

        run(out)
        if a.sync:
            try:
                torch.cuda.synchronize()
            except RuntimeError:
                print(json.dumps(dict(failed_iter=it, B=bt["B"], kv=bt["kv"], q=bt["q"])), flush=True)
                raise
        h = (out.view(torch.int16).to(torch.int64) * w).sum()
        for _ in range(a.repeat if a.repeat else 1 if it % 8 == 0 else 0):
            o2 = torch.zeros_like(out)
            run(o2)
            live.append((it, out, o2))
        hashes.append(h)
        live.append(bt)  # keep the batch's tensors alive until the launches are done
        if it % 64 == 63:
            torch.cuda.synchronize()
            for x in live:
                if isinstance(x, tuple) and not torch.equal(x[1], x[2]):
                    bad.append(x[0])
            live = []
            print(f"iter {it + 1}: ok, not repeatable {len(bad)}", flush=True)
    torch.cuda.synchronize()
    for x in live:
        if isinstance(x, tuple) and not torch.equal(x[1], x[2]):
            bad.append(x[0])
    hs = [int(h) for h in hashes]
    print(json.dumps(dict(iters=a.iters, seed=a.seed, not_repeatable=bad)), flush=True)
    if a.hashes:
        with open(a.hashes, "w") as f:
            json.dump(hs, f)


if __name__ == "__main__":
    main()
