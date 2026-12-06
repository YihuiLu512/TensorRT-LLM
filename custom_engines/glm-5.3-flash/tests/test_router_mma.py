"""Decode router logits on the tensor cores (moe_router_mma) for 1-32 tokens.

Checks: logits vs an fp32 reference of the same bf16 operands (max abs error relative to the largest logit) and
bitwise run to run; the partials' exchange by st.async + mbarrier (xb 1) vs DSMEM stores + cluster barrier (xb 0)
bitwise, for the logits and moe_router_mma_ks's {key, score} words (1-8 tokens); the routing of the new logits (moe_route) vs the routing of the cluster kernel's / cuBLAS
logits (ids equal except near-ties: the sums run in another order); T = 33 and H != 4096 declined; the RF form
(moe_router_mma_ks_rf, 1-4 tokens, modes 1 / 2): x polled in per-group copies (-0.0 written as +0.0, the rows present
or written late by another stream) -> moe_router_mma_ks's {key, score} words bitwise, the copies reset to the sentinel.
--time: us per call inside a CUDA graph (24 launches, 6 rotating weight sets, PDL), moe_router_mma vs
moe_router_logits (the cluster kernel) vs torch.matmul (cuBLAS).
"""
import argparse
import os
import statistics as st
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.environ.get("GLM5_PKG_DIR")
sys.path.insert(0, os.path.join(PKG, "glm5_serve") if PKG else os.path.join(ROOT, "python", "glm5_serve"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import _glm5  # noqa: E402
from test_ops import P, S  # noqa: E402

ops = _glm5.ops
dev = "cuda"
TOPK, SCALE = 8, 2.5


def make(T, E, H, seed=0):
    g = torch.Generator(device=dev).manual_seed(1000 * seed + T)
    x = torch.randn(T, H, device=dev, generator=g).to(torch.bfloat16)
    W = (torch.randn(E, H, device=dev, generator=g) * 0.02).to(torch.bfloat16)
    bias = torch.randn(E, device=dev, generator=g) * 0.1
    return x, W, bias


def route(logits, bias, T, E):
    ids = torch.full((T, TOPK + 1), -7, device=dev, dtype=torch.int32)
    w = torch.full((T, TOPK + 1), -7.0, device=dev)
    ops.moe_route(P(ids), P(w), P(logits), P(bias), T, E, TOPK, SCALE, S(), shared_id=E)
    return ids, w


def same_bits(a, b):
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


def check(T, E=288, H=4096, seed=0):
    x, W, bias = make(T, E, H, seed)
    lg = torch.full((T, E), float("nan"), device=dev)
    assert ops.moe_router_mma(P(lg), P(x), P(W), T, E, H, S())
    lg2 = torch.full((T, E), float("nan"), device=dev)
    ops.moe_router_mma(P(lg2), P(x), P(W), T, E, H, S())
    ref = x.double() @ W.double().t()
    torch.cuda.synchronize()
    err = ((lg.double() - ref).abs().max() / ref.abs().max()).item()
    det = same_bits(lg, lg2)
    finite = bool(torch.isfinite(lg).all())
    ids_n, _ = route(lg, bias, T, E)
    ids_r, _ = route(ref.float().contiguous(), bias, T, E)
    torch.cuda.synchronize()
    same_rows = int((ids_n == ids_r).all(dim=1).sum())
    good = finite and det and err < 1e-5
    print(f"{'OK ' if good else 'BAD'} T={T:2d} E={E} H={H}: max err / max |logit| {err:.2e}, deterministic {det}, "
          f"routing = fp64-reference routing in {same_rows}/{T} tokens")
    return good


RF_GROUPS, RF_T = 18, 4  # (k::kRouterRfGroups, k::kRouterRfT)


def check_rf(T, mode, late, E=288, H=4096):
    """RF form (moe_router_mma_ks_rf): x rows polled in the attention-side boundary's copies (one per expert group, the
    sentinel -0.0 elsewhere; the boundary writes -0.0 as +0.0) -> the {key, score} words bitwise moe_router_mma_ks's of
    the original x (with its -0.0 elements: about 1/8 of them, and token 0's k 512-639 all +-0.0), and every copy back
    to the sentinel afterwards. late: the router launched first, polling, the rows written by another stream after a
    delay."""
    x, W, bias = make(T, E, H, seed=3)
    g = torch.Generator(device=dev).manual_seed(77 + T)
    neg0 = torch.rand(T, H, device=dev, generator=g) < 0.125
    x[neg0] = -0.0
    x[0, 512:640] = torch.where(torch.rand(128, device=dev, generator=g) < 0.5, -0.0, 0.0).to(torch.bfloat16)
    ref = torch.zeros(T, E, device=dev, dtype=torch.int64)
    assert ops.moe_router_mma_ks(P(ref), P(x), P(W), P(bias), T, E, H, S())
    xr = torch.empty(RF_GROUPS, RF_T, H, device=dev, dtype=torch.bfloat16)
    ops.moe_router_rf_init(P(xr), xr.numel(), S())
    rows = torch.where(x == 0, torch.zeros_like(x), x)  # (-0.0 as +0.0)
    ks = torch.zeros(T, E, device=dev, dtype=torch.int64)
    if late:
        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        # (the writer's kernels run once first: with lazy module loading (CUDA_MODULE_LOADING=LAZY) a kernel's first
        # launch loads its module, which waits for the running kernels -- the router polling for these rows)
        if not os.environ.get("RF_LATE_NOWARM"):  # (RF_LATE_NOWARM=1: the hang's repro, with lazy loading)
            with torch.cuda.stream(s2):
                torch.cuda._sleep(1)
                torch.empty_like(xr[0, :T]).copy_(rows)
        torch.cuda.synchronize()
        with torch.cuda.stream(s1):
            assert ops.moe_router_mma_ks_rf(P(ks), P(xr), P(W), P(bias), T, E, H, s1.cuda_stream, mode)
        with torch.cuda.stream(s2):
            torch.cuda._sleep(2_000_000)  # (~1 ms: the router polls meanwhile)
            for gg in range(RF_GROUPS):
                xr[gg, :T].copy_(rows)
        torch.cuda.synchronize()
    else:
        for gg in range(RF_GROUPS):
            xr[gg, :T].copy_(rows)
        assert ops.moe_router_mma_ks_rf(P(ks), P(xr), P(W), P(bias), T, E, H, S(), mode)
        torch.cuda.synchronize()
    same = torch.equal(ks, ref)
    clear = bool((xr.view(torch.int16) == -32768).all())
    ok = same and clear
    print(f"{'OK ' if ok else 'BAD'} T={T}: RF mode {mode}{' (rows written late)' if late else ''}: ks words bitwise "
          f"moe_router_mma_ks's {same}, copies reset to the sentinel {clear}")
    return ok


def time_one(fn, iters=20):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    fn()
    torch.cuda.synchronize()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            fn()
    torch.cuda.synchronize()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    return st.median(ts)


def timing(E=288, H=4096):
    ws = [(torch.randn(E, H, device=dev) * 0.02).to(torch.bfloat16) for _ in range(6)]
    for T in (4, 8, 12, 16, 24, 32):
        x = torch.randn(T, H, device=dev).to(torch.bfloat16)
        lg = torch.empty(T, E, device=dev)
        res = {}
        for name in ("mma", "cluster", "cublas"):
            def run():
                for _ in range(4):
                    for w in ws:
                        if name == "mma":
                            ops.moe_router_mma(P(lg), P(x), P(w), T, E, H, S())
                        elif name == "cluster":
                            ops.moe_router_logits(P(lg), P(x), P(w), T, E, H, S())
                        else:
                            torch.matmul(x, w.t())
            res[name] = time_one(run) / 24
        print(f"T={T:2d}: " + "  ".join(f"{k} {v:6.2f} us" for k, v in res.items()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", action="store_true")
    a = ap.parse_args()
    good = True
    for T in (1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 16, 17, 24, 25, 31, 32):
        good &= check(T)
    for T in (8, 32):
        good &= check(T, seed=1)
    good &= check(12, E=384)
    z = torch.zeros(33, 288, device=dev)
    xx = torch.zeros(33, 8192, device=dev, dtype=torch.bfloat16)
    ww = torch.zeros(288, 8192, device=dev, dtype=torch.bfloat16)
    dec = (not ops.moe_router_mma(P(z), P(xx), P(ww), 33, 288, 4096, S())) and \
        (not ops.moe_router_mma(P(z), P(xx), P(ww), 8, 288, 8192, S())) and \
        (not ops.moe_router_mma(P(z), P(xx), P(ww), 8, 280, 4096, S()))
    print(f"{'OK ' if dec else 'BAD'} T=33 / H=8192 / E=280 declined")
    good &= dec
    for T in (1, 2, 4, 5, 8, 9, 12, 16, 17, 24, 32):  # (the exchange: xb 1 vs 0, bitwise)
        x, W, bias = make(T, 288, 4096, seed=2)
        out = []
        for xb in (0, 1):
            lg = torch.full((T, 288), float("nan"), device=dev)
            assert ops.moe_router_mma(P(lg), P(x), P(W), T, 288, 4096, S(), xb=xb)
            ks = torch.zeros(T, 288, device=dev, dtype=torch.int64)
            if T <= 8:
                assert ops.moe_router_mma_ks(P(ks), P(x), P(W), P(bias), T, 288, 4096, S(), xb=xb)
            out.append((lg, ks))
        torch.cuda.synchronize()
        same = same_bits(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])
        print(f"{'OK ' if same else 'BAD'} T={T:2d}: exchange xb 1 vs 0 bitwise (logits{', ks words' if T <= 8 else ''})")
        good &= same
    for T in (1, 2, 3, 4):  # (RF: the router's x by the Lamport protocol)
        for mode in (1, 2):
            for late in (False, True):
                good &= check_rf(T, mode, late)
    rfd = not ops.moe_router_mma_ks_rf(0, 0, 0, 0, 5, 288, 4096, S()) and \
        not ops.moe_router_mma_ks_rf(0, 0, 0, 0, 4, 304, 4096, S())
    print(f"{'OK ' if rfd else 'BAD'} RF T=5 / E=304 declined")
    good &= rfd
    print("ALL OK" if good else "FAILURES")
    if a.time:
        timing()
    if not good:
        sys.exit(1)
