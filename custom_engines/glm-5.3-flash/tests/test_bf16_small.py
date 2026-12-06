"""bf16_small (swap-AB tensor-core GEMM for few rows) vs torch, plus timing vs cuBLAS."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ops import P, S, report, ops  # noqa: E402

dev = "cuda"
torch.manual_seed(0)
sm = torch.cuda.get_device_properties(0).multi_processor_count
ws = torch.zeros(64 << 20, device=dev)  # floats
ctr = torch.zeros(1 << 16, device=dev, dtype=torch.int32)


def run(A, W, f32, splits):
    M, K = A.shape
    N = W.shape[0]
    D = torch.empty(M, N, device=dev, dtype=torch.float32 if f32 else torch.bfloat16)
    ops.bf16_small(P(A), A.stride(0), P(W), W.stride(0), P(D), D.stride(0), f32, M, N, K, splits,
                   P(ws), P(ctr), S())
    return D


def bench(fn, iters=64):
    """fn(i) uses weight copy i % copies (copies exceed L2, so weights stream from HBM)."""
    for i in range(10):
        fn(i)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(iters):
            fn(i)
    torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    g.replay()
    t1.record()
    torch.cuda.synchronize()
    return t0.elapsed_time(t1) / iters * 1e3  # us


gemm = ops.Gemm()


def run_lt(A, W, f32, D):
    M, K = A.shape
    N = W.shape[0]
    gemm.bf16(P(A), A.stride(0), P(W), W.stride(0), P(D), D.stride(0), f32, M, N, K, S())


ok = True
shapes = [("kda in_proj tp8", 3336, 4096, False), ("kda o_proj tp8", 4096, 1024, False),
          ("router/kgw", 288, 4096, True), ("eh_proj", 4096, 8192, False),
          ("lm_head tp8", 19360, 4096, True), ("idx_wq", 4096, 1536, False),
          ("kda in_proj tp4", 6416, 4096, False)]
for name, N, K, f32 in shapes:
    W = (torch.randn(N, K, device=dev) * K ** -0.5).to(torch.bfloat16)
    copies = max(2, (512 << 20) // (N * K * 2))
    Ws = [W.clone() for _ in range(copies)]
    for M in [1, 2, 4, 8, 16, 32, 64]:
        A = torch.randn(M, K, device=dev).to(torch.bfloat16)
        ref = (A.float() @ W.float().t())
        sp = ops.bf16_small_splits(M, N, K, sm)
        D = run(A, W, f32, sp)
        good = report(f"{name} M={M} splits={sp}", D, ref, 1e-2 if not f32 else 1e-4)
        ok &= good
        D2 = run(A, W, f32, sp)
        if not torch.equal(D, D2):
            print("  NONDETERMINISTIC")
            ok = False
        t_ours = bench(lambda i: run(A, Ws[i % copies], f32, sp))
        if f32:
            t_cub = bench(lambda i: torch.matmul(A, Ws[i % copies].t()).float())
        else:
            t_cub = bench(lambda i: torch.matmul(A, Ws[i % copies].t()))
        Dl = torch.empty(M, N, device=dev, dtype=torch.float32 if f32 else torch.bfloat16)
        t_lt = bench(lambda i: run_lt(A, Ws[i % copies], f32, Dl))
        gb = N * K * 2 / 1e9
        print(f"    ours {t_ours:6.1f} us ({gb / t_ours * 1e6 / 1e3:5.2f} TB/s)  torch {t_cub:6.1f} us"
              f"  engine-cublasLt {t_lt:6.1f} us")
print("ALL OK" if ok else "FAILURES")
