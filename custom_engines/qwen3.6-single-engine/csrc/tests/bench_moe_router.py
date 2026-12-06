"""MoE block small-kernel timing (run on a GPU node under --gpu-lock):
  * fused router (moe.forward with RouteSrc.Gate / moe.router_topk) vs the router GEMM (gemm.bf16) + trtllm routing it
    replaces (same library);
  * moe.combine_add_rmsnorm_quant_mxfp8 after the MoE call that fills its workspace (any library version,
    for before/after comparisons of the combine kernel).

  PYTHONPATH=<dir of _q36k.abi3.so> python3 bench_moe_router.py [--ts 8,64,320,640,2048] [--combine-ts 320,3400]
      [--out results.json]

Router (per T; random weights at the real shapes): graph us = mean of 20 back-to-back calls captured in one CUDA
graph, min over replays. Each call is preceded by gemm.add_rmsnorm_quant_mxfp8 producing x, as in the engine,
so PDL overlap with the producer counts; `norm` (the producer alone) is subtracted in the printout.
  old_router = norm + router GEMM            new_router_v<i> = norm + moe.router_topk_with_tactic(i)
  old_route  = norm + router GEMM + moe.forward(out=None)        new_route = norm + moe.forward(RouteSrc.Gate)
The gate weight rotates over 64 copies (64 MiB; L2-cold like 40 layers interleaved with the experts).
Per-kernel us: torch profiler over eager calls (kernel durations; launch gaps not included).
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from q36k import gemm, moe, ptr, stream  # noqa: E402

DEV = "cuda"
E, TOPK, H, I = 256, 8, 2048, 512
NGATE = 64
moe.init()


class Experts:
    """MXFP8 routed experts (random, real shapes) + a workspace for max_t."""

    def __init__(self, max_t):
        g = torch.Generator(device=DEV).manual_seed(0)
        gate_up = (torch.randn(E, 2 * I, H, generator=g, device=DEV) * 0.02).bfloat16()
        down = (torch.randn(E, H, I, generator=g, device=DEV) * 0.02).bfloat16()
        self.w13 = torch.empty(moe.w13_bytes(E, H, I, moe.Quant.Mxfp8), dtype=torch.uint8, device=DEV)
        self.w13_sf = torch.empty(moe.w13_sf_bytes(E, H, I), dtype=torch.uint8, device=DEV)
        self.w2 = torch.empty(moe.w2_bytes(E, H, I, moe.Quant.Mxfp8), dtype=torch.uint8, device=DEV)
        self.w2_sf = torch.empty(moe.w2_sf_bytes(E, H, I), dtype=torch.uint8, device=DEV)
        moe.prepare_w13(w13=ptr(self.w13), w13_sf=ptr(self.w13_sf), gate_up=ptr(gate_up), num_experts=E, hidden=H,
                        inter=I, quant=moe.Quant.Mxfp8, stream=stream())
        moe.prepare_w2(w2=ptr(self.w2), w2_sf=ptr(self.w2_sf), down=ptr(down), num_experts=E, hidden=H, inter=I,
                       quant=moe.Quant.Mxfp8, stream=stream())
        self.ws_bytes = moe.workspace_bytes(max_t, E, TOPK, H, I)
        self.ws = torch.empty(self.ws_bytes, dtype=torch.uint8, device=DEV)
        del gate_up, down

    def forward(self, x, route, t):
        """moe.forward without finalize (out None) over these experts and workspace."""
        moe.forward(out=None, x=ptr(x), route=route, w13=ptr(self.w13), w13_sf=ptr(self.w13_sf), w2=ptr(self.w2),
                    w2_sf=ptr(self.w2_sf), num_tokens=t, num_experts=E, top_k=TOPK, hidden=H, inter=I,
                    quant=moe.Quant.Mxfp8, workspace=ptr(self.ws), workspace_bytes=self.ws_bytes, stream=stream())


def timeit_graph(fn, iters=20, repeats=7):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        fn(0)
        with torch.cuda.graph(g, stream=s):
            for j in range(iters):
                fn(j)
    torch.cuda.current_stream().wait_stream(s)
    g.replay()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeats):
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        g.replay()
        en.record()
        torch.cuda.synchronize()
        best = min(best, st.elapsed_time(en) / iters * 1e3)
    return best


def kernel_table(fn, reps=10):
    from torch.profiler import ProfilerActivity, profile
    fn(0)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for j in range(reps):
            fn(j)
        torch.cuda.synchronize()
    out = {}
    for ev in prof.key_averages():
        if ev.device_type.name != "CUDA" or ev.count == 0:
            continue
        us = getattr(ev, "device_time_total", None) or ev.cuda_time_total
        key = ev.key.replace("<unnamed>::", "").replace("(anonymous namespace)::", "")
        name = key.split("(")[0].split("<")[0].replace("void ", "")[-60:]
        out[name] = round(out.get(name, 0) + us / reps, 2)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


class Case:
    def __init__(self, ex, t):
        self.ex, self.t = ex, t
        g = torch.Generator(device=DEV).manual_seed(t)
        self.h = torch.randn(t, H, generator=g, device=DEV).bfloat16()
        self.wn = (torch.randn(H, generator=g, device=DEV) * 0.1).bfloat16()
        self.xn2 = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
        self.xq = torch.empty(t, H, dtype=torch.uint8, device=DEV)
        self.xsf = torch.empty(gemm.mxfp8_act_sf_bytes(t, 12288, H), dtype=torch.uint8, device=DEV)
        self.gates = (torch.randn(NGATE, E, H, generator=g, device=DEV) * 0.02).bfloat16()
        self.logits = torch.empty(t, E, dtype=torch.bfloat16, device=DEV)
        self.packed = torch.empty(t, TOPK, dtype=torch.int32, device=DEV)
        self.rq = torch.empty(t, H, dtype=torch.uint8, device=DEV)
        self.rsf = torch.empty(t, H // 32, dtype=torch.uint8, device=DEV)
        # combine inputs
        self.res = (torch.randn(t, H, generator=g, device=DEV) * 4).bfloat16()
        self.shared = (torch.randn(t, H, generator=g, device=DEV) * 0.5).bfloat16()
        self.wg = (torch.randn(H, generator=g, device=DEV) * 0.02).bfloat16()

    def gate(self, j):
        return self.gates[j % NGATE]

    def norm(self, j=0):
        gemm.add_rmsnorm_quant_mxfp8(ptr(self.xq), ptr(self.xsf), ptr(self.xn2), None, ptr(self.h), ptr(self.wn),
                                     self.t, 1024, H, 1e-6, stream())

    def router_gemm(self, j):
        gemm.bf16(ptr(self.logits), E, ptr(self.xn2), H, ptr(self.gate(j)), self.t, E, H, stream())

    def moe_logits(self, j):
        self.ex.forward(self.xn2, moe.RouteSrc.Logits(ptr(self.logits)), self.t)

    def moe_gate(self, j):
        self.ex.forward(self.xn2, moe.RouteSrc.Gate(ptr(self.gate(j))), self.t)

    def router(self, j, tactic):
        a = dict(packed=ptr(self.packed), logits=None, xq=moe.Mxfp8Out(ptr(self.rq), ptr(self.rsf)), x=ptr(self.xn2),
                 gate=ptr(self.gate(j)), num_tokens=self.t, top_k=TOPK, hidden=H, stream=stream())
        if tactic is None:
            moe.router_topk(**a)
        else:
            moe.router_topk_with_tactic(tactic, **a)

    def combine(self, j):
        ex = self.ex
        moe.combine_add_rmsnorm_quant_mxfp8(
            xq=moe.Mxfp8Out(ptr(self.xq), ptr(self.xsf)), y=None, residual=ptr(self.res), shared=ptr(self.shared),
            x=ptr(self.xn2), w_gate=ptr(self.wg), w_norm=ptr(self.wn), num_tokens=self.t, num_experts=E, top_k=TOPK,
            hidden=H, inter=I, n_next=12288, eps=1e-6, workspace=ptr(ex.ws), workspace_bytes=ex.ws_bytes,
            stream=stream())


def bench_router(ex, t, kernels):
    c = Case(ex, t)
    tactics = moe.router_topk_tactics(t, TOPK, H)
    r = {"t": t}
    r["norm"] = timeit_graph(lambda j: c.norm(j))
    r["old_router"] = timeit_graph(lambda j: (c.norm(j), c.router_gemm(j)))
    for v in tactics:
        r[f"new_router_v{v}"] = timeit_graph(lambda j, v=v: (c.norm(j), c.router(j, v)))
    r["new_router_auto"] = timeit_graph(lambda j: (c.norm(j), c.router(j, None)))
    r["old_route"] = timeit_graph(lambda j: (c.norm(j), c.router_gemm(j), c.moe_logits(j)))
    r["new_route"] = timeit_graph(lambda j: (c.norm(j), c.moe_gate(j)))
    if kernels:
        r["kernels_old"] = kernel_table(lambda j: (c.norm(j), c.router_gemm(j), c.moe_logits(j)))
        r["kernels_new"] = kernel_table(lambda j: (c.norm(j), c.moe_gate(j)))
    n = r["norm"]
    best_v = min(tactics, key=lambda v: r[f"new_router_v{v}"])
    print(f"T={t:5d}: norm {n:6.2f} | +router GEMM {r['old_router'] - n:6.2f} | +fused router auto "
          f"{r['new_router_auto'] - n:6.2f} best v{best_v} {r[f'new_router_v{best_v}'] - n:6.2f} | "
          f"MoE old {r['old_route'] - n:7.2f} new {r['new_route'] - n:7.2f} ({r['new_route'] - r['old_route']:+.2f})",
          flush=True)
    print("   tactics: " + " ".join(f"{moe.router_topk_tactic_name(v)}={r[f'new_router_v{v}'] - n:.2f}"
                                    for v in tactics))
    if kernels:
        for name in ("kernels_old", "kernels_new"):
            print(f"   {name}: " + "; ".join(f"{k} {us}" for k, us in r[name].items()))
    return r


def bench_combine(ex, t):
    c = Case(ex, t)
    c.norm()
    c.router_gemm(0)
    r = {"t": t}
    # graph: MoE call + combine vs MoE call alone (FC2 rows freshly written, as in the engine)
    r["moe"] = timeit_graph(lambda j: (c.router_gemm(j), c.moe_logits(j)), iters=10)
    r["moe_combine"] = timeit_graph(lambda j: (c.router_gemm(j), c.moe_logits(j), c.combine(j)), iters=10)
    k = kernel_table(lambda j: (c.router_gemm(j), c.moe_logits(j), c.combine(j)))
    r["combine_kernel"] = next(us for name, us in k.items() if "moe_combine_norm_kernel" in name)
    print(f"combine T={t:5d}: kernel {r['combine_kernel']:6.2f} us | graph MoE+combine - MoE "
          f"{r['moe_combine'] - r['moe']:6.2f} us", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts", default="8,55,64,128,320,640,1024,2048")
    ap.add_argument("--combine-ts", default="64,320,640,2048,3400")
    ap.add_argument("--out")
    ap.add_argument("--no-kernels", action="store_true")
    a = ap.parse_args()
    ts = [int(x) for x in a.ts.split(",") if x]
    cts = [int(x) for x in a.combine_ts.split(",") if x]
    ex = Experts(max(ts + cts))
    res = {"router": [bench_router(ex, t, not a.no_kernels) for t in ts],
           "combine": [bench_combine(ex, t) for t in cts]}
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
