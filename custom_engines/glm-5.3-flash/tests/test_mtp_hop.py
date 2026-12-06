"""The MTP passes without kernels between them (GLM_MTP_HOP), one GPU, bitwise:
(1) gemv_tma's pushed form building its input rows (GemvEhArgs mode 1: from the previous pass's keys and head-norm
rows) == mtp_next writing the rows (MtpEhArgs) + the pushed gemv_tma loading them: the stored columns and all four
pushed Lamport buffers, M 1-8, two ring depths;
(2) the pushed gemv_tma in 8-row tiles (GLM_MTP_EH_RT8) == in 16-row tiles;
(3) head_keys' strided tokens (tokens_ld) == its contiguous tokens.
(mtp_accept's bookkeeping in the summing consumer: tests/test_mtp_ln.py, 4 GPUs.)
Usage: GLM5_PKG_DIR=<pkg> python tests/test_mtp_hop.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ops import P, S, ops  # noqa: E402

dev = "cuda"
H, V = 4096, 2048
Hc, K = H // 4, 2 * H
torch.manual_seed(7)
ok = True
embed = (torch.randn(V, H, device=dev) * 0.5).to(torch.bfloat16)
enorm = (1 + 0.1 * torch.randn(H, device=dev)).to(torch.bfloat16)
enorm[::7] = -enorm[::7]  # (negative weights: -0.0 products of the zero row)
hnorm = (1 + 0.1 * torch.randn(H, device=dev)).to(torch.bfloat16)
W = (torch.randn(Hc, K, device=dev) * 0.02).to(torch.bfloat16)
ME = 8 * H
sms = torch.cuda.get_device_properties(0).multi_processor_count


def run_gemv(M, A, mode, rank, ns, rt=16, **kw):
    D = torch.zeros(M, H, device=dev, dtype=torch.bfloat16)
    bufs = [torch.zeros(13 * ME, device=dev, dtype=torch.bfloat16) for _ in range(4)]
    state = torch.zeros(8, device=dev, dtype=torch.int32)
    z = 0
    ops.gemv_tma_push(P(A) if A is not None else 0, K, P(W), K, P(D) + rank * Hc * 2, H, M, Hc, K, sms, ns,
                      [P(b) + rank * Hc * 2 for b in bufs], P(state), rank, ME, mode,
                      kw.get("keys", z), P(embed), kw.get("hid", z), P(enorm), P(hnorm), 1e-5, S(), rt)
    torch.cuda.synchronize()
    return [D] + bufs


for M in range(1, 9):
    for ns in (6, 4):
        rank = M % 4
        # mode 1: the chained passes
        g = torch.randn(M, H, device=dev).to(torch.bfloat16)
        toks = torch.randint(0, V, (M,), device=dev)
        keys = ((torch.randint(1, 2**30, (M,), device=dev) << 32) | (0xFFFFFFFF - toks)).to(torch.int64)
        drafts = torch.zeros(M, 3, device=dev, dtype=torch.int32)
        nid = torch.zeros(M, device=dev, dtype=torch.int32)
        npos = torch.randint(1, 1000, (M,), device=dev, dtype=torch.int32)
        eh = torch.zeros(M, K, device=dev, dtype=torch.bfloat16)
        ops.mtp_next(P(drafts), 3, 2, P(nid), P(npos), 0, P(keys), P(g), M, H, P(eh), P(embed), P(enorm),
                     P(hnorm), 1e-5, S())
        ref = run_gemv(M, eh, 0, rank, ns)
        new = run_gemv(M, None, 1, rank, ns, keys=P(keys), hid=P(g))
        same = all(torch.equal(a, b) for a, b in zip(ref, new))
        nz = int((ref[1] != 0).sum())
        ok &= same and nz > 0
        print(f"{'OK ' if same else 'BAD'} mode 1 M={M} ns={ns}: bitwise {same} (pushed nonzero {nz})")
        # 8-row tiles of loaded rows
        r8 = run_gemv(M, eh, 0, rank, ns, rt=8)
        same = all(torch.equal(a, b) for a, b in zip(ref, r8))
        ok &= same
        print(f"{'OK ' if same else 'BAD'} 8-row tiles M={M}: bitwise {same}")
        # built rows in 8-row tiles (GLM_MTP_EH_R8B: every k-chunk loaded before the wait, at most 4 rows)
        if M <= 4 and ns == 6:
            b8 = run_gemv(M, None, 1, rank, ns, rt=8, keys=P(keys), hid=P(g))
            same = all(torch.equal(a, b) for a, b in zip(ref, b8))
            ok &= same
            print(f"{'OK ' if same else 'BAD'} built rows in 8-row tiles M={M}: bitwise {same}")

# head_keys' strided tokens
Vh = 4096
Wh = (torch.randn(Vh, H, device=dev) * 0.02).to(torch.bfloat16)
for M in (1, 2, 3, 8):
    A = torch.randn(M, H, device=dev).to(torch.bfloat16)
    k1 = torch.zeros(M, device=dev, dtype=torch.int64)
    k2 = torch.zeros(M, device=dev, dtype=torch.int64)
    t1 = torch.zeros(M, device=dev, dtype=torch.int32)
    t2 = torch.full((M, 3), -5, device=dev, dtype=torch.int32)
    ops.head_keys(P(A), H, P(Wh), H, P(k1), M, Vh, H, 0, sms, S(), tokens=P(t1))
    ops.head_keys(P(A), H, P(Wh), H, P(k2), M, Vh, H, 0, sms, S(), tokens=P(t2) + 4, tokens_ld=3)
    torch.cuda.synchronize()
    same = torch.equal(k1, k2) and torch.equal(t1, t2[:, 1]) and bool((t2[:, 0] == -5).all()) and \
        bool((t2[:, 2] == -5).all())
    ok &= same
    print(f"{'OK ' if same else 'BAD'} head_keys tokens_ld M={M}: {same}")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
