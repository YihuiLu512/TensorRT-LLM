"""moe_fp4_dense (a dense NVFP4 MLP of T <= 16 tokens as one always-selected expert of the fused kernel: the
decode steps' dense layers) vs the separate kernels it replaces: nvfp4_gemm (gate / up) -> swiglu_quant_nvfp4 ->
nvfp4_gemm (down). The gate / up rows are interleaved by 64 (kGu64, the layout the loader now uses); the
separate path is also run on the old [gate; up] layout (swiglu_quant_nvfp4 without gu64) to show the re-layout
is bitwise for the large steps. Bitwise equal hidden rows, hidden-row scales and outputs expected; after every
launch the counter buffer of the next launch must be zero.
Usage: test_mlp_dense.py [--time]
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.environ["GLM5_PKG_DIR"], "glm5_serve") if os.environ.get("GLM5_PKG_DIR")
                else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402
from test_ops import P, S  # noqa: E402
from test_nvfp4 import gs_of, gu64_perm, quant  # noqa: E402

ops = _glm5.ops
dev = "cuda"
torch.manual_seed(3)
H = 4096
LIMIT = 10.0
WS = torch.zeros(64 << 20, device=dev, dtype=torch.uint8)
ctr = torch.zeros(ops.moe_fp4_ctr_size, device=dev, dtype=torch.int32)


def ctr_ok():
    par, hdr, sz = int(ctr[0]) & 1, ops.moe_fp4_ctr_hdr, ops.moe_fp4_ctr_buf
    return bool((ctr[1:hdr] == 0).all()) and bool((ctr[hdr + par * sz:hdr + (par + 1) * sz] == 0).all())


def run(Il, Wt, T, timing=False):
    w13q, s13, w13i, s13i, w2q, s2, a13, a2 = Wt
    x = (torch.randn(T, H, device=dev) * (torch.rand(T, 1, device=dev) * 3 + 0.2)).to(torch.bfloat16)
    gx = gs_of(x) * (0.8 + 0.4 * torch.rand(1).item())  # (a calibrated input scale: not the batch's amax)
    gh = 0.05 / (6 * 448) * (1 + torch.rand(1).item())
    xq = torch.zeros(128, H // 2, device=dev, dtype=torch.uint8)
    xs = torch.zeros(ops.nvfp4_sf_bytes(128, H), device=dev, dtype=torch.uint8)
    ops.nvfp4_quant(P(xq), P(xs), P(x), H, T, H, gx, True, S())
    alpha = torch.tensor([gx * a13, gh * a2], device=dev, dtype=torch.float32)
    # separate kernels (interleaved rows / the old [gate; up] rows)
    gu = torch.zeros(T, 2 * Il, device=dev, dtype=torch.bfloat16)
    hq_r = torch.zeros(128, Il // 2, device=dev, dtype=torch.uint8)
    hs_r = torch.zeros(ops.nvfp4_sf_bytes(128, Il), device=dev, dtype=torch.uint8)
    y_r = torch.zeros(T, H, device=dev, dtype=torch.bfloat16)

    def separate(w, s, gu64, hq, hs, y):
        ops.nvfp4_gemm(P(xq), P(xs), P(w), P(s), P(gu), 2 * Il, T, 2 * Il, H, alpha[0].item(), P(WS), WS.numel(),
                       S())
        ops.swiglu_quant_nvfp4(P(hq), P(hs), P(gu), T, Il, LIMIT, gh, S(), gu64=gu64)
        ops.nvfp4_gemm(P(hq), P(hs), P(w2q), P(s2), P(y), H, T, H, Il, alpha[1].item(), P(WS), WS.numel(), S())
    separate(w13i, s13i, True, hq_r, hs_r, y_r)
    hq_o = torch.zeros_like(hq_r)
    hs_o = torch.zeros_like(hs_r)
    y_o = torch.zeros_like(y_r)
    separate(w13q, s13, False, hq_o, hs_o, y_o)
    hq_f = torch.zeros_like(hq_r)
    hs_f = torch.zeros_like(hs_r)
    y_f = torch.zeros(128, H, device=dev, dtype=torch.bfloat16)

    def fused():
        ops.moe_fp4_dense(P(xq), P(xs), 128, P(w13i), P(s13i), P(alpha), P(w2q), P(s2), P(hq_f), P(hs_f), 128,
                          P(y_f), P(ctr), H, Il, LIMIT, gh, T, S())
    good = True
    for rep in range(2):
        fused()
        torch.cuda.synchronize()
        good &= ctr_ok()
    same_old = torch.equal(hq_o, hq_r) and torch.equal(hs_o, hs_r) and torch.equal(y_o.view(torch.int16),
                                                                                   y_r.view(torch.int16))
    eq_h = torch.equal(hq_f[:T], hq_r[:T]) and torch.equal(hs_f, hs_r)
    eq_y = torch.equal(y_f[:T].view(torch.int16), y_r.view(torch.int16))
    good &= same_old and eq_h and eq_y
    msg = (f"{'OK ' if good else 'BAD'} Il={Il} T={T}: old layout {'=' if same_old else '!='}, hidden "
           f"{'=' if eq_h else '!='}, out {'=' if eq_y else '!='}")
    if not eq_y:
        d = (y_f[:T].float() - y_r.float()).abs().max().item()
        msg += f" (max |diff| {d:.3g}, ref max {y_r.float().abs().max().item():.3g})"
    if timing:
        def tm(f, n=50):
            for _ in range(5):
                f()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(n):
                f()
            e1.record()
            torch.cuda.synchronize()
            return e0.elapsed_time(e1) / n * 1e3
        msg += (f"  separate {tm(lambda: separate(w13i, s13i, True, hq_r, hs_r, y_r)):6.1f} us, "
                f"fused {tm(fused):6.1f} us")
    print(msg, flush=True)
    return good


def weights(Il):
    W13 = (torch.randn(2 * Il, H, device=dev) * 0.02).to(torch.bfloat16)  # [gate; up]
    W2 = (torch.randn(H, Il, device=dev) * 0.02).to(torch.bfloat16)
    g13, g2 = gs_of(W13), gs_of(W2)
    w13q, s13 = quant(W13, g13, True)
    w13i, s13i = quant(W13[gu64_perm(Il)].contiguous(), g13, True)
    w2q, s2 = quant(W2, g2, True)
    return w13q, s13, w13i, s13i, w2q, s2, g13, g2


def main():
    timing = "--time" in sys.argv
    ok = True
    for Il in (3072, 512, 1536):
        Wt = weights(Il)
        for T in range(1, 17):
            ok &= run(Il, Wt, T, timing and Il == 3072 and T in (1, 4, 8, 12, 16))
    print("ALL OK" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
