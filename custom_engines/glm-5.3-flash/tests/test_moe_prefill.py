"""The fused NVFP4 MoE prefill kernel (moe_fp4_prefill: gate / up GEMM, SwiGLU + NVFP4, down GEMM in one
launch) against the grouped-GEMM path it replaces (grouped GEMM, swiglu_quant_nvfp4, grouped GEMM) and a
float reference, at the GLM-5.3 shapes (E 288, top-8, EP4 rank-local experts, H 4096, I 2048).
Usage: test_moe_prefill.py [--time] [T ...]   (env SKEW=x: per-expert popularity bias of the routing)"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ops import P, S, ops, report  # noqa: E402
from test_nvfp4 import dequant, gs_of, gu64_perm, quant  # noqa: E402

dev = "cuda"
SMS = torch.cuda.get_device_properties(0).multi_processor_count


def swiglu_ref(h, Il, limit=10.0):
    g, u = h[..., :Il], h[..., Il:]
    g = g.clamp(max=limit)
    u = u.clamp(-limit, limit)
    return (g * torch.sigmoid(g) * u).to(torch.bfloat16).float()


def ref_quant(a, gs):
    q, sf = quant(a.to(torch.bfloat16), gs, False)
    return dequant(q, sf, a.shape[0], a.shape[1], gs, False)


class Experts:
    """n local experts with NVFP4 weights as the engine loads them (w13 gate / up interleaved by 64)"""

    def __init__(self, n, H, Il, seed=0):
        torch.manual_seed(seed)
        perm, self.inv = gu64_perm(Il), None
        self.inv = torch.argsort(perm)
        q13, s13, q2, s2, g13s, g2s = [], [], [], [], [], []
        self.d13, self.d2 = [], []
        for g in range(n):
            w13 = (torch.randn(2 * Il, H, device=dev) * 0.05).to(torch.bfloat16)
            w2 = (torch.randn(H, Il, device=dev) * 0.05).to(torch.bfloat16)
            g13, g2 = gs_of(w13), gs_of(w2)
            a, b = quant(w13[perm].contiguous(), g13, True)
            q13.append(a)
            s13.append(b)
            a2, b2 = quant(w2, g2, True)
            q2.append(a2)
            s2.append(b2)
            g13s.append(g13)
            g2s.append(g2)
            if g < 4:  # (float references of a few experts)
                self.d13.append(dequant(a, b, 2 * Il, H, g13, True)[self.inv])
                self.d2.append(dequant(a2, b2, H, Il, g2, True))
        self.q13, self.s13, self.q2, self.s2 = [torch.stack(v) for v in (q13, s13, q2, s2)]
        self.g13 = torch.tensor(g13s, device=dev)
        self.g2 = torch.tensor(g2s, device=dev)


def run(T, ex, n=72, E=288, ep=4, er=0, H=4096, Il=2048, timing=False, skew=0.0, iters=10):
    K1, topk = 9, 8
    lo = er * n
    torch.manual_seed(T + 7)
    logits = torch.randn(T, E, device=dev) + skew * torch.randn(E, device=dev)
    ids8 = logits.topk(topk, dim=-1).indices.to(torch.int32)
    ids = torch.cat([ids8, torch.full((T, 1), E, device=dev, dtype=torch.int32)], 1).contiguous()
    x = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
    gs1 = gs_of(x)
    xq, xsf = quant(x, gs1, True)
    xrows = dequant(xq, xsf, T, H, gs1, True)
    R = T * K1
    xp = torch.empty(R * H // 2, device=dev, dtype=torch.uint8)
    sfp = torch.zeros((R + 128 * n) * H // 16, device=dev, dtype=torch.uint8)
    pos = torch.empty(R, device=dev, dtype=torch.int32)
    counts = torch.empty(n, device=dev, dtype=torch.int32)
    off = torch.empty(n + 1, device=dev, dtype=torch.int32)
    pad = torch.empty(n + 1, device=dev, dtype=torch.int32)
    ops.moe_permute_rows(P(xp), P(sfp), P(pos), P(counts), P(off), P(pad), P(xq), P(xsf), P(ids), T, K1, E, n,
                         lo, ep, er, 1, T * topk, n, H, True, S())
    gs2 = 100.0 / (6 * 448)
    a13 = (gs1 * ex.g13).float().contiguous()
    a2 = (gs2 * ex.g2).float().contiguous()
    # reference path: grouped GEMM, SwiGLU + NVFP4 (per-group scales), grouped GEMM
    h13 = torch.empty(R, 2 * Il, device=dev, dtype=torch.bfloat16)
    hq = torch.zeros(R, Il // 2, device=dev, dtype=torch.uint8)
    hs = torch.zeros((R + 128 * n) * Il // 16, device=dev, dtype=torch.uint8)
    y_ref = torch.zeros(R + T, H, device=dev, dtype=torch.bfloat16)
    g1 = ops.Nvfp4GroupedGemm(n, 2 * Il, H, 0)
    g2 = ops.Nvfp4GroupedGemm(n, H, Il, 0)
    hint = T * topk // E

    def ref_path():
        g1.run(P(xp), P(sfp), P(ex.q13), P(ex.s13), P(a13), P(h13), P(off), P(pad), S(), hint)
        ops.swiglu_quant_nvfp4(P(hq), P(hs), P(h13), R, Il, 10.0, gs2, S(), P(off), P(pad), n, P(off) + 4 * n,
                               True)
        g2.run(P(hq), P(hs), P(ex.q2), P(ex.s2), P(a2), P(y_ref), P(off), P(pad), S(), hint)
    # fused
    h_rows = R + 128
    hs_items = ops.moe_fp4_prefill_items(h_rows, n)
    hq2 = torch.zeros(h_rows, Il // 2, device=dev, dtype=torch.uint8)
    hsa = torch.zeros(hs_items * 256 * Il // 16, device=dev, dtype=torch.uint8)
    y = torch.zeros(R + T, H, device=dev, dtype=torch.bfloat16)
    ctr = torch.zeros(ops.moe_pf_ctr_size, device=dev, dtype=torch.int32)

    def fused():
        ops.moe_fp4_prefill(P(off), P(pad), P(xp), P(sfp), R, P(ex.q13), P(ex.s13), P(a13), P(ex.q2), P(ex.s2),
                            P(a2), P(hq2), P(hsa), h_rows, hs_items, P(y), P(ctr), H, Il, n, 10.0, gs2, SMS, S())
    ref_path()
    fused()
    torch.cuda.synchronize()
    rows = int(off[-1].item())
    ok = bool((ctr == 0).all())
    tag = f"T={T} skew={skew} rows={rows} ({rows / n:.0f}/expert)"
    print(f"{'OK ' if ok else 'BAD'} moe_fp4_prefill {tag}: counters restored")
    ok &= report(f"fused vs grouped-GEMM path {tag}", y[:rows], y_ref[:rows], 2e-2)
    # float reference for the rows of experts 0..3
    offh = off.cpu()
    sel, refs = [], []
    pos_h, ids_h = pos.cpu().view(T, K1), ids.cpu()
    for t in range(T):
        for s in range(topk):
            e = ids_h[t, s].item()
            g = e - lo
            if 0 <= g < len(ex.d13):
                p = pos_h[t, s].item()
                h = (xrows[t] @ ex.d13[g].T).to(torch.bfloat16).float()
                a = ref_quant(swiglu_ref(h, Il)[None], gs2)[0]
                sel.append(p)
                refs.append(a @ ex.d2[g].T)
    if sel:
        rr = torch.tensor(sel, device=dev, dtype=torch.long)
        ok &= report(f"fused vs float reference {tag}", y[rr], torch.stack(refs), 3e-2)
        ok &= report(f"grouped path vs float reference {tag}", y_ref[rr], torch.stack(refs), 3e-2)
    if timing:
        def timed(f):
            f()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                f()
            e1.record()
            torch.cuda.synchronize()
            return e0.elapsed_time(e1) / iters * 1e3
        tr, tf = timed(ref_path), timed(fused)
        wb = n * 3 * H * Il * (0.5 + 1 / 16)
        print(f"   {tag}: grouped GEMMs + SwiGLU {tr:.1f} us ({wb / tr / 1e6:.2f} TB/s) | fused {tf:.1f} us "
              f"({wb / tf / 1e6:.2f} TB/s) | {100 * (tf / tr - 1):+.1f}%", flush=True)
    return ok


if __name__ == "__main__":
    timing = "--time" in sys.argv
    Ts = [int(a) for a in sys.argv[1:] if not a.startswith("--")] or [512, 2048, 4096]
    skew = float(os.environ.get("SKEW", "0"))
    ex = Experts(72, 4096, 2048)
    ok = True
    for T in Ts:
        ok &= run(T, ex, timing=timing, skew=skew)
    print("ALL OK" if ok else "FAILURES")
    sys.exit(0 if ok else 1)
