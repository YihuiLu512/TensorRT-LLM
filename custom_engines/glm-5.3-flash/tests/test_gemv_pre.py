"""gemv_pre (BF16 GEMV of <= 16 rows, weights preloaded into shared memory) against an fp32 reference:
the decode shapes it serves (KDA o_proj, indexer wq / kgw), row counts 1-8, ragged N, fp32 output,
strided activations; repeated calls give identical results.
Usage: test_gemv_pre.py   (GLM5_PKG_DIR selects a frozen package)"""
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
for (N, K, f32, ctas) in ((4096, 2048, False, 128), (4096, 2048, False, 96), (4096, 1536, False, 96),
                          (288, 4096, True, 96), (100, 1024, False, 96), (6400, 1024, False, 128)):
    for M in (1, 2, 3, 4, 8, 9, 12, 16):
        lda = K + 64  # strided activation rows
        A = torch.randn(M, lda, dtype=torch.bfloat16, device="cuda")
        W = (torch.randn(N, K, device="cuda") * 0.05).to(torch.bfloat16)
        D = torch.full((M, N), float("nan"), dtype=torch.float32 if f32 else torch.bfloat16, device="cuda")
        if not ops.gemv_pre_fits(M, N, K, ctas):
            print(f"N={N} K={K} M={M}: not supported (as expected for the largest shapes)")
            continue
        ops.gemv_pre(A.data_ptr(), lda, W.data_ptr(), K, D.data_ptr(), N, f32, M, N, K, ctas, st)
        ref = A[:, :K].float() @ W.float().t()
        out = D.float()
        err = ((out - ref).abs() / (ref.abs() + 1e-2)).max().item()
        tol = 1e-3 if f32 else 1e-2  # fp32 sums in another order (K up to 4096); bf16 rounding
        D2 = torch.empty_like(D)
        ops.gemv_pre(A.data_ptr(), lda, W.data_ptr(), K, D2.data_ptr(), N, f32, M, N, K, ctas, st)
        same = torch.equal(D, D2)
        good = err < tol and same and not torch.isnan(out).any().item()
        ok &= good
        print(f"N={N} K={K} M={M} ctas<={ctas} {'f32' if f32 else 'bf16'}: max rel err {err:.2e} repeatable {same} "
              f"{'OK' if good else 'FAIL'}")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
