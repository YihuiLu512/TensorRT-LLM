"""Decode router: moe_router_logits, moe_route_warp, and the routing inside moe_dispatch_small.

Checks: logits vs an fp32 reference and bitwise run-to-run; moe_route_warp bitwise equal to
moe_route (the rank kernel) on the kernel's logits, on duplicated experts (ties) and on coarsely
quantized logits (many equal choice values); moe_dispatch_small with routing equal to moe_route +
moe_dispatch_small (ids / weights bitwise, offsets / work items exactly, rows per pair
consistent). --time: per-call time inside a CUDA graph of the decode MoE front end, old
(cuBLASLt GEMM + moe_route + dispatch) vs new (logits kernel + dispatch with routing).
"""
import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import _glm5  # noqa: E402
from test_ops import P, S  # noqa: E402

ops = _glm5.ops
dev = "cuda"
TOPK, SCALE = 8, 2.5


def make(T, E, H, ties=False, seed=0):
    g = torch.Generator(device=dev).manual_seed(1000 * seed + T)
    x = torch.randn(T, H, device=dev, generator=g).to(torch.bfloat16)
    W = (torch.randn(E, H, device=dev, generator=g) * 0.02).to(torch.bfloat16)
    bias = torch.randn(E, device=dev, generator=g) * 0.1
    if ties:  # identical choice values: the lower expert index must win
        for a, b in ((5, 17), (40, 41), (100, E - 1), (63, 64)):
            W[b] = W[a]
            bias[b] = bias[a]
    return x, W, bias


def route_ref(logits, bias, T, E):
    K1 = TOPK + 1
    ids = torch.full((T, K1), -7, device=dev, dtype=torch.int32)
    w = torch.full((T, K1), -7.0, device=dev)
    ops.moe_route(P(ids), P(w), P(logits), P(bias), T, E, TOPK, SCALE, S(), shared_id=E)
    return ids, w


def route_warp(logits, bias, T, E):
    K1 = TOPK + 1
    ids = torch.full((T, K1), -7, device=dev, dtype=torch.int32)
    w = torch.full((T, K1), -7.0, device=dev)
    ops.moe_route_warp(P(ids), P(w), P(logits), P(bias), T, E, TOPK, SCALE, S(), E)
    return ids, w


def same_bits(a, b):
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


def check_logits(T, E=288, H=4096, ties=False):
    x, W, bias = make(T, E, H, ties)
    lg = torch.full((T, E), float("nan"), device=dev)
    assert ops.moe_router_logits(P(lg), P(x), P(W), T, E, H, S())
    lg2 = torch.zeros_like(lg)
    ops.moe_router_logits(P(lg2), P(x), P(W), T, E, H, S())
    torch.cuda.synchronize()
    ref = x.float() @ W.float().t()
    rel = ((lg - ref).abs().max() / ref.abs().max()).item()
    det = same_bits(lg, lg2)
    ids_r, w_r = route_ref(lg, bias, T, E)
    ids_w, w_w = route_warp(lg, bias, T, E)
    torch.cuda.synchronize()
    good = rel < 1e-5 and det and torch.equal(ids_r, ids_w) and same_bits(w_r, w_w)
    print(f"{'OK ' if good else 'BAD'} logits+route T={T:2d} E={E} H={H} ties={int(ties)}: "
          f"rel {rel:.2e}, deterministic {det}, ids equal {torch.equal(ids_r, ids_w)}, "
          f"weights bitwise {same_bits(w_r, w_w)}")
    return good


def check_route_ties(T, E, step):
    g = torch.Generator(device=dev).manual_seed(T + E)
    # coarse logits and biases: many exactly equal choice values
    lg = (torch.randn(T, E, device=dev, generator=g) / step).round() * step
    bias = (torch.randn(E, device=dev, generator=g) * 4).round() / 4 * 0.05
    ids_r, w_r = route_ref(lg, bias, T, E)
    ids_w, w_w = route_warp(lg, bias, T, E)
    torch.cuda.synchronize()
    good = torch.equal(ids_r, ids_w) and same_bits(w_r, w_w)
    print(f"{'OK ' if good else 'BAD'} route ties T={T:4d} E={E} step={step}: ids equal "
          f"{torch.equal(ids_r, ids_w)}, weights bitwise {same_bits(w_r, w_w)}")
    return good


def dispatch(ids, T, E, ep, rank, mt, route=None):
    K1 = TOPK + 1
    n = T * K1
    out = {k: torch.full((sz,), -9, device=dev, dtype=torch.int32) for k, sz in
           (("pos", n), ("rsrc", n), ("off", E // ep + 2), ("act", E // ep + 1 + n), ("na", 1))}
    kw = {}
    if route is not None:
        kw = dict(logits=P(route["lg"]), bias=P(route["bias"]), scale=SCALE,
                  ids_out=P(route["ids"]), w_out=P(route["w"]))
    ops.moe_dispatch_small(P(out["pos"]), P(out["rsrc"]), P(out["off"]), P(out["act"]),
                           P(out["na"]), P(ids), T, K1, E + 1, S(), mt_rows=mt, ep=ep,
                           ep_rank=rank, shared_dyn=1, **kw)
    return out


def check_dispatch(T, E=288, H=4096, ep=4):
    x, W, bias = make(T, E, H, seed=1)
    lg = torch.empty(T, E, device=dev)
    ops.moe_router_logits(P(lg), P(x), P(W), T, E, H, S())
    ids_r, w_r = route_ref(lg, bias, T, E)
    mt = 8 if T <= 8 else 16
    good = True
    for rank in range(ep):
        a = dispatch(ids_r, T, E, ep, rank, mt)
        rt = {"lg": lg, "bias": bias, "ids": torch.full_like(ids_r, -5),
              "w": torch.full_like(w_r, -5.0)}
        b = dispatch(torch.zeros_like(ids_r), T, E, ep, rank, mt, route=rt)
        torch.cuda.synchronize()
        na = a["na"].item()
        ok = (torch.equal(rt["ids"], ids_r) and same_bits(rt["w"], w_r) and
              torch.equal(a["off"], b["off"]) and a["na"].item() == b["na"].item() and
              torch.equal(a["act"][:na], b["act"][:na]) and
              torch.equal(a["pos"] >= 0, b["pos"] >= 0))
        # every pair's row holds its token
        for d in (a, b):
            pos = d["pos"]
            m = pos >= 0
            tok = torch.arange(T * (TOPK + 1), device=dev, dtype=torch.int32) // (TOPK + 1)
            ok &= torch.equal(d["rsrc"][pos[m].long()], tok[m])
        good &= ok
    print(f"{'OK ' if good else 'BAD'} dispatch with routing T={T:2d} (EP{ep}, all ranks)")
    return good


def time_paths(T, E=288, H=4096, ep=4, n=45, reps=20):
    """The decode MoE front end of n layers (distinct router weights): old vs new."""
    x, W, bias = make(T, E, H)
    K1 = TOPK + 1
    Ws = [W.clone() for _ in range(n)]
    lg = torch.empty(T, E, device=dev)
    ids = torch.zeros(T, K1, device=dev, dtype=torch.int32)
    w = torch.empty(T, K1, device=dev)
    gemm = ops.Gemm()
    mt = 8 if T <= 8 else 16
    rt = {"lg": lg, "bias": bias, "ids": ids, "w": w}

    def old(i):
        gemm.bf16(P(x), H, P(Ws[i]), H, P(lg), E, True, T, E, H, S())
        ops.moe_route(P(ids), P(w), P(lg), P(bias), T, E, TOPK, SCALE, S(), shared_id=E)
        dispatch(ids, T, E, ep, 0, mt)

    def warp_route(i):
        ops.moe_router_logits(P(lg), P(x), P(Ws[i]), T, E, H, S())
        ops.moe_route_warp(P(ids), P(w), P(lg), P(bias), T, E, TOPK, SCALE, S(), E)
        dispatch(ids, T, E, ep, 0, mt)

    def new(i):
        ops.moe_router_logits(P(lg), P(x), P(Ws[i]), T, E, H, S())
        dispatch(ids, T, E, ep, 0, mt, route=rt)

    res = {}
    s = torch.cuda.Stream()
    for name, fn in (("old", old), ("logits+route_warp", warp_route), ("logits+dispatch", new)):
        with torch.cuda.stream(s):
            for i in range(3):
                fn(i)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for i in range(n):
                fn(i)
        g.replay()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3 / n)
        ts.sort()
        res[name] = ts[len(ts) // 2]
    print(f"T={T:2d}: " + ", ".join(f"{k} {v:.2f}" for k, v in res.items()) + " us/layer")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--time-only", action="store_true")
    args = ap.parse_args()
    if not args.time_only:
        good = True
        for T in (1, 2, 3, 4, 5, 8, 12, 16, 31, 32):
            good &= check_logits(T)
        for T in (1, 4, 16):
            good &= check_logits(T, ties=True)
        good &= check_logits(4, E=256, H=2048)
        good &= check_logits(8, E=384, H=8192)
        for T, E, step in ((32, 288, 0.5), (1000, 288, 0.25), (8192, 288, 0.25), (64, 384, 0.5),
                            (7, 288, 2.0)):
            good &= check_route_ties(T, E, step)
        z = torch.zeros(33, 288, device=dev)
        xx = torch.zeros(33, 4096, device=dev, dtype=torch.bfloat16)
        ww = torch.zeros(288, 4096, device=dev, dtype=torch.bfloat16)
        declined = not ops.moe_router_logits(P(z), P(xx), P(ww), 33, 288, 4096, S())
        print(f"{'OK ' if declined else 'BAD'} T=33 declined")
        good &= declined
        for T in (1, 4, 8, 13, 32):
            good &= check_dispatch(T)
        print("ALL OK" if good else "FAILURES")
        if not good:
            sys.exit(1)
    if args.time or args.time_only:
        for T in (1, 4, 8, 16, 32):
            time_paths(T)
