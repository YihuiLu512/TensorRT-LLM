"""moe_fused_small (one persistent kernel: gate/up GEMV, SwiGLU + FP8 quantization, down GEMV) vs
the separate kernels it replaces (fp8_small_gemm w13 -> swiglu_quant_fp8 -> fp8_small_gemm w2), on
moe_dispatch_small's work items: expert-parallel (4 ranks) and MoE tensor-parallel layouts,
decode-sized token counts. Bitwise equal hidden rows, scales and outputs expected; the kernel's
counters must be zero again after every launch.
Usage: test_moe_fused.py [--time]
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.environ["GLM5_PKG_DIR"], "glm5_serve") if os.environ.get("GLM5_PKG_DIR")
                else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402
from test_ops import P, S  # noqa: E402

ops = _glm5.ops
dev = "cuda"
torch.manual_seed(0)
E, TOPK, H, I = 288, 8, 4096, 2048
K1 = TOPK + 1
LIMIT = 10.0
SMS = torch.cuda.get_device_properties(0).multi_processor_count
ws = torch.zeros(4096 * 8192, device=dev)
counters = torch.zeros(1 << 20, device=dev, dtype=torch.int32)
ctr = torch.zeros(2 + 4096, device=dev, dtype=torch.int32)


def quant(x):
    M, K = x.shape
    q = torch.empty(M, K, device=dev, dtype=torch.float8_e4m3fn)
    s = torch.empty(M, K // 128, device=dev)
    ops.quant_fp8_1x128(P(q), P(s), P(x), K, M, K, False, S())
    return q, s


def weights(G, Il):
    w13 = (torch.randn(G, 2 * Il, H, device=dev) * 0.05).to(torch.float8_e4m3fn)
    s13 = torch.rand(G, 2 * Il // 128, H // 128, device=dev) * 0.2 + 0.2
    w2 = (torch.randn(G, H, Il, device=dev) * 0.05).to(torch.float8_e4m3fn)
    s2 = torch.rand(G, H // 128, Il // 128, device=dev) * 0.2 + 0.1
    return w13, s13, w2, s2


def run(T, ep, ep_rank, Wt, Il, timing=False):
    w13, s13, w2, s2 = Wt
    G = E // ep + 1
    R = T * K1
    ids = torch.stack([torch.cat([torch.randperm(E, device=dev)[:TOPK], torch.tensor([E], device=dev)])
                       for _ in range(T)]).to(torch.int32)
    x = torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 3
    xq, xs = quant(x)
    mt = 8 if T <= 8 else 16
    pos = torch.empty(R, device=dev, dtype=torch.int32)
    rsrc = torch.empty(R, device=dev, dtype=torch.int32)
    off = torch.empty(G + 1, device=dev, dtype=torch.int32)
    act = torch.full((G + R,), -1, device=dev, dtype=torch.int32)
    na = torch.empty(1, device=dev, dtype=torch.int32)
    ops.moe_dispatch_small(P(pos), P(rsrc), P(off), P(act), P(na), P(ids), T, K1, E + 1, S(), mt,
                           ep, ep_rank, 1)
    groups_y = min(G, R) + (R + mt - 1) // mt
    # reference: the three kernels
    h13 = torch.zeros(R, 2 * Il, device=dev, dtype=torch.bfloat16)
    hq_r = torch.zeros(R, Il, device=dev, dtype=torch.float8_e4m3fn)
    hs_r = torch.zeros(R, Il // 128, device=dev)
    y_r = torch.zeros(R, H, device=dev, dtype=torch.bfloat16)

    def ref():
        ops.fp8_small_gemm(P(xq), P(xs), P(w13), P(s13), P(h13), 2 * Il, P(off), P(act), P(na), R,
                           2 * Il, H, 1, P(ws), P(counters), groups_y, T, S(), P(rsrc))
        ops.swiglu_quant_fp8(P(hq_r), P(hs_r), P(h13), R, Il, LIMIT, False, S())
        ops.fp8_small_gemm(P(hq_r), P(hs_r), P(w2), P(s2), P(y_r), H, P(off), P(act), P(na), R, H,
                           Il, 1, P(ws), P(counters), groups_y, T, S())
    hq_f = torch.zeros(R, Il, device=dev, dtype=torch.float8_e4m3fn)
    hs_f = torch.zeros(R, Il // 128, device=dev)
    y_f = torch.zeros(R, H, device=dev, dtype=torch.bfloat16)

    def fused():
        ops.moe_fused_small(P(act), P(na), P(off), P(rsrc), P(xq), P(xs), P(w13), P(s13), P(w2), P(s2),
                            P(hq_f), P(hs_f), P(y_f), P(ctr), H, Il, LIMIT, mt, SMS, S(), G)
    ref()
    fused()
    torch.cuda.synchronize()
    nrows = off[G].item()
    good = torch.equal(hq_f[:nrows].view(torch.uint8), hq_r[:nrows].view(torch.uint8))
    good &= torch.equal(hs_f[:nrows], hs_r[:nrows])
    good &= torch.equal(y_f[:nrows], y_r[:nrows])
    good &= bool((ctr == 0).all())
    if not good:
        d = (y_f[:nrows].float() - y_r[:nrows].float()).abs().max().item()
        print(f"   hq eq {torch.equal(hq_f[:nrows].view(torch.uint8), hq_r[:nrows].view(torch.uint8))} "
              f"hs eq {torch.equal(hs_f[:nrows], hs_r[:nrows])} y max diff {d} ctr zero {bool((ctr == 0).all())}")
    t_ref = t_fused = 0.0
    if timing:
        def tm(f, n=20):
            for _ in range(3):
                f()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(n):
                f()
            e1.record()
            torch.cuda.synchronize()
            return e0.elapsed_time(e1) / n * 1e3
        t_ref, t_fused = tm(ref), tm(fused)
    return good, nrows, na.item(), t_ref, t_fused


def main():
    timing = "--time" in sys.argv
    ok = True
    for name, ep, Il in (("EP4", 4, I), ("MoE-TP4", 1, I // 4)):
        G = E // ep + 1
        Wt = weights(G, Il)
        for T in (1, 2, 4, 8, 12, 16, 24, 32, 64):
            for rank in ((0, 3) if ep > 1 else (0,)):
                for rep in range(2):
                    good, nrows, items, tr, tf = run(T, ep, rank, Wt, Il, timing and rep == 1)
                    ok &= good
                    if rep == 1:
                        msg = f"{'OK ' if good else 'BAD'} {name} rank {rank} T={T:3d}: rows {nrows:4d} items {items:4d}"
                        if timing:
                            msg += f"  separate {tr:7.1f} us  fused {tf:7.1f} us"
                        print(msg, flush=True)
                    elif not good:
                        print(f"BAD {name} rank {rank} T={T} rep {rep}")
    print("ALL OK" if ok else "FAILURES")


if __name__ == "__main__":
    main()
