"""gemv_tma's pushed form with the o_proj's paced ring (pace D > 0: the PACE instance) == without (pace 0), bitwise: the
stored rows and all four pushed Lamport buffers. The MLA o_proj (N 4096, K 4096) at M 1-8 on 128 / 148 / 64 CTAs, depths
1-4, N 4000 on 84 CTAs (48 rows each, the last CTA 16), K 8192; repeated calls identical. (The pushed form needs whole
16-row tiles per CTA; the PACE instance runs where the 4-stage ring is the deepest that fits: every case here.)
Usage: GLM5_PKG_DIR=<pkg> python tests/test_gemv_tma_pace.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ops import P, S, ops  # noqa: E402

dev = "cuda"
torch.manual_seed(11)
ok = True
ME = 8 * 4096


def run(M, N, K, A, W, ctas, pace, rank=1):
    D = torch.zeros(M, N, device=dev, dtype=torch.bfloat16)
    bufs = [torch.zeros(13 * ME, device=dev, dtype=torch.bfloat16) for _ in range(4)]
    state = torch.zeros(8, device=dev, dtype=torch.int32)
    ops.gemv_tma_push_pace(P(A), K, P(W), K, P(D), N, M, N, K, ctas, 4, [P(b) for b in bufs], P(state), rank, ME,
                           pace, S())
    torch.cuda.synchronize()
    return [D] + bufs


cases = [(4096, 4096, 128), (4096, 4096, 148), (4096, 4096, 64), (4000, 4096, 84), (4096, 8192, 128)]
for N, K, ctas in cases:
    W = (torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16)
    for M in (1, 2, 3, 4, 8):
        if K == 8192 and M > 4:
            continue
        A = torch.randn(M, K, device=dev).to(torch.bfloat16)
        A[0, :8] = 0.0  # (zero products: -0.0 sums mapped to +0.0 in the pushed copies)
        ref = run(M, N, K, A, W, ctas, 0)
        exp = A.float() @ W.float().t()
        err = ((ref[0].float() - exp).abs() / (exp.abs() + 1e-2)).max().item()
        good = err < 1e-2
        for pace in (1, 2, 3, 4):
            out = run(M, N, K, A, W, ctas, pace)
            out2 = run(M, N, K, A, W, ctas, pace)
            same = (all(torch.equal(x, y) for x, y in zip(ref, out))
                    and all(torch.equal(x, y) for x, y in zip(out, out2)))
            good &= same
            if not same:
                print(f"  N={N} K={K} ctas={ctas} M={M} pace={pace}: DIFFERS from pace 0")
        ok &= good
        print(f"N={N} K={K} ctas={ctas} M={M}: max rel err vs fp32 {err:.2e}, pace 1-4 bitwise "
              f"{'OK' if good else 'FAIL'}")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
