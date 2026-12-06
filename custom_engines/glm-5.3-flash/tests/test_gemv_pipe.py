"""gemv_pipe (pipelined BF16 GEMV of <= 16 rows) against an fp32 reference: the decode shapes it serves
(KDA in_proj / o_proj, MLA qkv_a / q_b / o_proj, indexer wq / kgw, MTP eh_proj), row counts 1-16, ragged N,
fp32 output, strided activations; repeated calls give identical results; gemv_pipe8 (<= 8 rows) bitwise gemv_pipe.
Usage: test_gemv_pipe.py   (GLM5_PKG_DIR selects a frozen package)"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.environ.get("GLM5_PKG_DIR")
sys.path.insert(0, os.path.join(PKG, "glm5_serve") if PKG else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402

ops = _glm5.ops
torch.manual_seed(0)
ok = True
st = torch.cuda.current_stream().cuda_stream
for (N, K, f32, ctas) in ((6416, 4096, False, 148), (4096, 2048, False, 148), (2048, 4096, False, 148),
                          (4096, 4096, False, 148), (4096, 1536, False, 148), (288, 4096, True, 148),
                          (4096, 8192, False, 148), (100, 1024, False, 148), (6400, 1024, False, 128)):
    for M in (1, 4, 5, 7, 8, 9, 12, 13, 16):
        lda = K + 64  # strided activation rows
        A = torch.randn(M, lda, dtype=torch.bfloat16, device="cuda")
        W = (torch.randn(N, K, device="cuda") * 0.05).to(torch.bfloat16)
        D = torch.full((M, N), float("nan"), dtype=torch.float32 if f32 else torch.bfloat16, device="cuda")
        if not ops.gemv_pipe_fits(M, N, K, ctas):
            print(f"N={N} K={K} M={M}: not supported")
            continue
        ops.gemv_pipe(A.data_ptr(), lda, W.data_ptr(), K, D.data_ptr(), N, f32, M, N, K, ctas, st)
        ref = A[:, :K].float() @ W.float().t()
        out = D.float()
        err = ((out - ref).abs() / (ref.abs() + 1e-2)).max().item()
        tol = 1e-3 if f32 else 1e-2  # fp32 sums in another order (K up to 4096); bf16 rounding
        D2 = torch.empty_like(D)
        ops.gemv_pipe(A.data_ptr(), lda, W.data_ptr(), K, D2.data_ptr(), N, f32, M, N, K, ctas, st)
        same = torch.equal(D, D2)
        good = err < tol and same and not torch.isnan(out).any().item()
        p8 = ""
        if hasattr(ops, "gemv_pipe8") and ops.gemv_pipe8_fits(M, N, K, ctas):  # (bitwise gemv_pipe at <= 8 rows)
            D3 = torch.full_like(D, float("nan"))
            ops.gemv_pipe8(A.data_ptr(), lda, W.data_ptr(), K, D3.data_ptr(), N, f32, M, N, K, ctas, st)
            torch.cuda.synchronize()
            b8 = torch.equal(D, D3)
            good &= b8
            p8 = f" pipe8 bitwise {b8}"
        ok &= good
        print(f"N={N} K={K} M={M} ctas<={ctas} {'f32' if f32 else 'bf16'}: max rel err {err:.2e} repeatable {same}{p8} "
              f"{'OK' if good else 'FAIL'}")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
