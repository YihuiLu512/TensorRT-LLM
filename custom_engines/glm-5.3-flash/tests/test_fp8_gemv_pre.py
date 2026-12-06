"""fp8_gemv_pre (FP8 block-scaled GEMV with the weights preloaded before the PDL wait, M <= 16) vs
fp8_small_gemm (dense, one split) and a float64 reference, at the engine's decode shapes.
Usage: test_fp8_gemv_pre.py [--time]"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ops import P, S, ops  # noqa: E402

dev = "cuda"
torch.manual_seed(0)
SMS = torch.cuda.get_device_properties(0).multi_processor_count
ws = torch.zeros(4096 * 8192, device=dev)
counters = torch.zeros(1 << 20, device=dev, dtype=torch.int32)


def quant(x):
    M, K = x.shape
    q = torch.empty(M, K, device=dev, dtype=torch.float8_e4m3fn)
    s = torch.empty(M, K // 128, device=dev)
    ops.quant_fp8_1x128(P(q), P(s), P(x), K, M, K, False, S())
    return q, s


def timed(fn, n=50):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n * 1e3


ok = True
timing = "--time" in sys.argv
for name, N, K in (("mla qkv_a", 2048, 4096), ("mla q_b", 4096, 1536), ("mla o_proj", 4096, 4096),
                   ("mlp gate_up", 6144, 4096), ("mlp down", 4096, 3072)):
    W = (torch.randn(N, K, device=dev) * 0.05).to(torch.float8_e4m3fn)
    sw = torch.rand(N // 128, K // 128, device=dev) * 0.2 + 0.05
    Wf = W.double() * sw.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
    for M in (1, 4, 8, 12, 16):
        for ctas in (SMS - 20, 96):
            if not ops.fp8_gemv_pre_fits(M, N, K, ctas):
                print(f"  {name} M={M} ctas={ctas}: not supported")
                continue
            x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
            xq, xs = quant(x)
            ref = (xq.double() * xs.double().repeat_interleave(128, 1)) @ Wf.t()
            d_pre = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
            d_sm = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
            pre = lambda: ops.fp8_gemv_pre(P(xq), K, P(xs), K // 128, P(W), P(sw), P(d_pre), N, M, N, K,
                                           ctas, True, S())
            small = lambda: ops.fp8_small_gemm(P(xq), P(xs), P(W), P(sw), P(d_sm), N, 0, 0, 0, M, N, K, 1,
                                               P(ws), P(counters), 1, M, S())
            pre(); small()
            torch.cuda.synchronize()
            e_pre = ((d_pre.double() - ref).abs().max() / ref.abs().max()).item()
            e_sm = ((d_sm.double() - ref).abs().max() / ref.abs().max()).item()
            good = e_pre < 8e-3 and e_pre <= 2 * e_sm + 1e-6
            ok &= good
            msg = f"{'OK ' if good else 'BAD'} {name} M={M:2d} ctas={ctas}: rel err pre {e_pre:.2e} small {e_sm:.2e}"
            if timing:
                msg += f"  pre {timed(pre):6.1f} us  small(1 split) {timed(small):6.1f} us"
            print(msg, flush=True)
print("ALL OK" if ok else "FAILURES")
