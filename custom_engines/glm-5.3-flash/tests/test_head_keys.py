"""head_keys (the fused vocab-parallel LM head of <= 8 rows: gemv_tma's stream with the argmax keys in its epilogue)
against argmax_keys over gemv_tma's fp32 logits -- bitwise equal keys, greedy and Gumbel-max sampling rows, nonzero
vocabulary offsets, any CTA count, repeated calls (the last CTA resets its counter) -- and the tokens against
argmax_keys over cuBLAS's logits (equal unless the top two logits are within the two sums' rounding).
Usage: test_head_keys.py   (GLM5_PKG_DIR selects a frozen package)"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.environ.get("GLM5_PKG_DIR")
sys.path.insert(0, os.path.join(PKG, "glm5_serve") if PKG else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402

ops = _glm5.ops
torch.manual_seed(0)
st = torch.cuda.current_stream().cuda_stream
g = ops.Gemm()
ok = True


def tok(keys):
    return [0xFFFFFFFF - (int(k) & 0xFFFFFFFF) for k in keys.tolist()]


for (N, K, off, ctas) in ((38720, 4096, 0, 148), (38720, 4096, 3 * 38720, 148), (154880, 4096, 0, 148),
                          (1000, 4096, 38720, 148), (4100, 1024, 8, 7), (38720, 4096, 38720, 100)):
    W = (torch.randn(N, K, device="cuda") * 0.05).to(torch.bfloat16)
    for M in (1, 2, 3, 4, 5, 8):
        if not ops.head_keys_fits(M, N, K):
            print(f"N={N} K={K} M={M}: not supported")
            ok = False
            continue
        lda = K + 64
        A = torch.randn(M, lda, dtype=torch.bfloat16, device="cuda")
        L = torch.empty(M, N, dtype=torch.float32, device="cuda")
        ops.gemv_tma(A.data_ptr(), lda, W.data_ptr(), K, L.data_ptr(), N, True, M, N, K, 148, True, st)
        for sampling in (False, True):
            temps = [0.6 + 0.1 * m if (m % 3 != 2) else 0.0 for m in range(M)] if sampling else []
            seeds = [1234 + 77 * m for m in range(M)] if sampling else []
            steps = [5 + m for m in range(M)] if sampling else []
            ref = torch.zeros(M, dtype=torch.int64, device="cuda")
            ops.argmax_keys(ref.data_ptr(), L.data_ptr(), M, N, off, st, temps, seeds, steps)
            got = torch.zeros(M, dtype=torch.int64, device="cuda")
            tks = torch.full((M,), -1, dtype=torch.int32, device="cuda")
            for rep in range(3):  # repeated calls: the counter is reset by each call's last CTA
                got.zero_()
                ops.head_keys(A.data_ptr(), lda, W.data_ptr(), K, got.data_ptr(), M, N, K, off, ctas, st,
                              temps, seeds, steps, tks.data_ptr(), rep % 2 == 0)
                torch.cuda.synchronize()
                same = torch.equal(got, ref)
                tok_ok = tks.tolist() == tok(got)
                good = same and tok_ok
                ok &= good
                if rep == 0 or not good:
                    print(f"N={N} K={K} off={off} ctas={ctas} M={M} {'sampling' if sampling else 'greedy  '} rep {rep}: "
                          f"keys == argmax_keys(gemv_tma logits) {same}, tokens {tok_ok} {'OK' if good else 'FAIL'}")
        # cuBLAS logits (another fp32 summation order): the greedy tokens agree unless the top two are a near tie
        Lc = torch.empty(M, N, dtype=torch.float32, device="cuda")
        g.bf16(A.data_ptr(), lda, W.data_ptr(), K, Lc.data_ptr(), N, True, M, N, K, st)
        kc = torch.zeros(M, dtype=torch.int64, device="cuda")
        ops.argmax_keys(kc.data_ptr(), Lc.data_ptr(), M, N, off, st, [], [], [])
        kg = torch.zeros(M, dtype=torch.int64, device="cuda")
        ops.head_keys(A.data_ptr(), lda, W.data_ptr(), K, kg.data_ptr(), M, N, K, off, ctas, st)
        torch.cuda.synchronize()
        diff = [m for m in range(M) if tok(kc)[m] != tok(kg)[m]]
        for m in diff:
            top2 = torch.topk(Lc[m], 2).values
            near = (top2[0] - top2[1]).abs().item() <= 1e-4 * top2[0].abs().item() + 1e-5
            ok &= near
            print(f"  N={N} M={M} row {m}: token differs from cuBLAS's (top-2 gap {(top2[0] - top2[1]).item():.2e}: "
                  f"{'near tie' if near else 'FAIL'})")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
