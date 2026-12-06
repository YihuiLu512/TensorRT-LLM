"""gemv_pre_lean (128-thread CTAs of 32 weight rows, K 2048, two k-slices per warp) against gemv_pre: bitwise at the
KDA o_proj's shape (N 4096, K 2048) and ragged N, M 1-8, strided activations; plus an fp32 reference check.
Usage: test_gemv_pre_lean.py   (GLM5_PKG_DIR selects a frozen package)"""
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
K = 2048
for N in (4096, 4000, 100, 6416):
    for M in (1, 2, 3, 4, 5, 8):
        for lda in (K, K + 64):
            A = torch.randn(M, lda, dtype=torch.bfloat16, device="cuda")
            W = (torch.randn(N, K, device="cuda") * 0.05).to(torch.bfloat16)
            D = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device="cuda")
            R = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device="cuda")
            assert ops.gemv_pre_lean_fits(M, N, K)
            ops.gemv_pre_lean(A.data_ptr(), lda, W.data_ptr(), K, D.data_ptr(), N, M, N, K, st)
            ops.gemv_pre(A.data_ptr(), lda, W.data_ptr(), K, R.data_ptr(), N, False, M, N, K, 4096, st)  # (16-row CTAs)
            torch.cuda.synchronize()
            ref = A[:, :K].float() @ W.float().t()
            err = ((D.float() - ref).abs() / (ref.abs() + 1e-2)).max().item()
            same = torch.equal(D, R)
            good = same and err < 1e-2 and not torch.isnan(D.float()).any().item()
            ok &= good
            print(f"N={N} K={K} M={M} lda={lda}: bitwise vs gemv_pre {same}, max rel err {err:.2e} "
                  f"{'OK' if good else 'FAIL'}")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
