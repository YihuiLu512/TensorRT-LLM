"""The tensor-core cluster boundary (mhc_tc_cluster_kernel, 13..64 tokens, 1 GPU, no all-reduce): post-mapping,
comb / post and x against the PyTorch reference (as test_ops.test_mhc_fused), its FP8 output bitwise
quant_fp8_1x128(x) and its NVFP4 output bitwise nvfp4_quant(x) (as test_mhc_q4), for full and partial tiles of
4 and 8 tokens."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ops import HC, FakeCk, P, S, dev, ops, report, rmsnorm  # noqa: E402

torch.manual_seed(7)


class C:
    hc_mult, rms_eps, hc_eps, hc_iters = 4, 1e-5, 1e-6, 20


H, n = 4096, 4
gs = 100.0 / (6 * 448)
ok = True
for T in [int(x) for x in os.environ.get("TC_TS", "13,16,20,24,25,28,32,33,40,48,49,56,63,64").split(",")]:
    fn = (torch.randn(24, n * H, device=dev) * 0.02).to(torch.bfloat16)
    base = torch.randn(24, device=dev) * 0.5
    scale = torch.rand(3, device=dev) + 0.5
    hc = HC(FakeCk({"x_fn": fn, "x_base": base, "x_scale": scale}), "x", C, dev)
    res = torch.randn(T, n, H, device=dev, dtype=torch.bfloat16)
    norm_w = torch.randn(H, device=dev, dtype=torch.bfloat16)
    y = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
    post0 = torch.rand(T, n, device=dev) * 2
    comb0 = torch.softmax(torch.randn(T, n, n, device=dev), -1)
    ref_res = HC.post(y, res, post0, comb0)
    s = res.clone()
    post, comb = post0.clone(), comb0.clone()
    x = torch.empty(T, H, device=dev, dtype=torch.bfloat16)
    partial = torch.empty(T * 16 * 32, device=dev)
    counter = torch.zeros(T, device=dev, dtype=torch.int32)
    for rep in range(2):  # second call: pre-mapping only
        if rep == 1:
            s = ref_res.clone()
        xq = torch.empty(T, H, device=dev, dtype=torch.float8_e4m3fn)
        xs = torch.empty(T, H // 128, device=dev)
        x4 = torch.zeros(T, H // 2, device=dev, dtype=torch.uint8)
        x4s = torch.zeros(ops.nvfp4_sf_bytes(T, H), device=dev, dtype=torch.uint8)
        got = ops.mhc_fused(P(s), P(y) if rep == 0 else 0, P(post), P(comb), P(x), P(fn), P(base), P(scale),
                            P(norm_w), P(partial), P(counter), T, H, n, 1e-5, 1e-6, 20, 2.0, 1e-5, S(), xq=P(xq),
                            xs=P(xs), x4=P(x4), x4s=P(x4s), q4_gs=gs)
        q2 = torch.empty_like(xq)
        s2 = torch.empty_like(xs)
        ops.quant_fp8_1x128(P(q2), P(s2), P(x), H, T, H, False, S())
        r4 = torch.zeros_like(x4)
        r4s = torch.zeros_like(x4s)
        ops.nvfp4_quant(P(r4), P(r4s), P(x), H, T, H, gs, True, S())
        torch.cuda.synchronize()
        same8 = torch.equal(q2.view(torch.uint8), xq.view(torch.uint8)) and torch.equal(s2, xs)
        same4 = bool(got) and torch.equal(x4, r4) and torch.equal(x4s, r4s)
        print(f"{'OK ' if same8 else 'BAD'} T={T} rep={rep} fp8 output matches quant kernel")
        print(f"{'OK ' if same4 else 'BAD'} T={T} rep={rep} nvfp4 output matches nvfp4_quant (written {got})")
        ok &= same8 and same4
        ok &= report(f"T={T} rep={rep} streams", s, ref_res, 1e-2)
        rpost, rcomb, rx = hc.pre(s)  # the reference pre-mapping of the kernel's own streams
        ok &= report(f"T={T} rep={rep} post", post, rpost, 1e-4)
        ok &= report(f"T={T} rep={rep} comb", comb, rcomb, 1e-4)
        ok &= report(f"T={T} rep={rep} x", x, rmsnorm(rx, norm_w, 1e-5), 1e-2)
print("ALL OK" if ok else "FAILURES")
