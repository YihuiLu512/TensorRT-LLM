"""gemv_tma_uneven (the last nl CTAs own rl rows each, the others the rest) against gemv_tma: bitwise at the TP KDA
in_proj's shape (6416 x 4096) with 148 CTAs and nl / rl = 32 / 32, 32 / 27, 32 / 16, 0 / -, and ragged shapes with
empty CTAs; M 1-8, bf16 / fp32 output, strided activations; plus an fp32 reference check. Each case also with the
paced ring (pd 1-5: gemv_tma_kernel's PD form, c1r12pk) and the register-staged form (rw 3-5, RW) where they fit (the
others run the default form).
Usage: test_gemv_tma_uneven.py   (GLM5_PKG_DIR selects a frozen package)"""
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
for (N, K, f32, ctas, nl, rl) in ((6416, 4096, False, 148, 32, 32), (6416, 4096, False, 148, 32, 27),
                                  (6416, 4096, False, 148, 32, 16), (6416, 4096, False, 148, 1, 0),
                                  (100, 1024, False, 148, 32, 32), (6400, 1024, True, 20, 5, 100), (17, 1024, False, 4, 2, 1)):
    for M in (1, 2, 4, 5, 8):
        lda = K + 64
        A = torch.randn(M, lda, dtype=torch.bfloat16, device="cuda")
        W = (torch.randn(N, K, device="cuda") * 0.05).to(torch.bfloat16)
        dt = torch.float32 if f32 else torch.bfloat16
        D = torch.full((M, N), float("nan"), dtype=dt, device="cuda")
        R = torch.full((M, N), float("nan"), dtype=dt, device="cuda")
        for late in (False, True):
          for pd, rw in ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (3, 3), (0, 3), (3, 4), (0, 4), (3, 5), (0, 5), (12, 3), (13, 4), (12, 4), (13, 3)):
            D.fill_(float("nan"))
            ops.gemv_tma_uneven(A.data_ptr(), lda, W.data_ptr(), K, D.data_ptr(), N, f32, M, N, K, ctas, nl, rl, late, st,
                                pd, rw)
            ops.gemv_tma(A.data_ptr(), lda, W.data_ptr(), K, R.data_ptr(), N, f32, M, N, K, 148, late, st)
            torch.cuda.synchronize()
            ref = A[:, :K].float() @ W.float().t()
            err = ((D.float() - ref).abs() / (ref.abs() + 1e-2)).max().item()
            same = torch.equal(D, R)
            good = same and err < (1e-3 if f32 else 1e-2) and not torch.isnan(D.float()).any().item()
            ok &= good
            print(f"N={N} K={K} M={M} ctas={ctas} nl={nl} rl={rl} late={late} pd={pd} rw={rw}: bitwise vs gemv_tma {same}, "
                  f"max rel err {err:.2e} {'OK' if good else 'FAIL'}")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
