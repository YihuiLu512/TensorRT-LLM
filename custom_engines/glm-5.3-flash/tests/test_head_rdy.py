"""head_keys' RDY instance (the MTP heads after the combine norm: the rows' readiness polled on a count instead of the
PDL wait) vs the PDL instance: bitwise equal keys and tokens (1) with the count already complete, (2) with a PDL
predecessor that lets the head launch at its start and stores the rows (and then adds to the count) only after a spin
(pdl_late_copy): a head that read the rows before the count would read the stale rows planted there (checked to change
the keys); the count is reset to zero by each call's last CTA. Greedy rows (the drafts).
Usage: test_head_rdy.py   (GLM5_PKG_DIR selects a frozen package)"""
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
ok = True
nrun = 0
for (N, K, off, ctas) in ((38720, 4096, 0, 148), (38720, 4096, 3 * 38720, 148), (4100, 1024, 8, 7)):
    W = (torch.randn(N, K, device="cuda") * 0.05).to(torch.bfloat16)
    for M in (1, 2, 3, 4, 8):
        if not ops.head_keys_fits(M, N, K):
            continue
        A_true = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        ref = torch.zeros(M, dtype=torch.int64, device="cuda")
        rtk = torch.full((M,), -1, dtype=torch.int32, device="cuda")
        ops.head_keys(A_true.data_ptr(), K, W.data_ptr(), K, ref.data_ptr(), M, N, K, off, ctas, st, tokens=rtk.data_ptr())
        stale = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 3
        chk = torch.zeros(M, dtype=torch.int64, device="cuda")
        ops.head_keys(stale.data_ptr(), K, W.data_ptr(), K, chk.data_ptr(), M, N, K, off, ctas, st)
        torch.cuda.synchronize()
        sens = not torch.equal(chk, ref)
        cnt = torch.zeros(1, dtype=torch.int32, device="cuda")
        for rep in range(4):
            A = stale.clone()
            got = torch.zeros(M, dtype=torch.int64, device="cuda")
            tks = torch.full((M,), -1, dtype=torch.int32, device="cuda")
            torch.cuda.synchronize()
            if rep == 0:  # the count complete before the head starts
                A.copy_(A_true)
                cnt.fill_(M)
            else:
                ops.pdl_late_copy(A.data_ptr(), A_true.data_ptr(), M * K * 2, 15000 * rep, st, cnt.data_ptr(), M)
            ops.head_keys(A.data_ptr(), K, W.data_ptr(), K, got.data_ptr(), M, N, K, off, ctas, st,
                          tokens=tks.data_ptr(), late=rep % 2 == 0, ready=cnt.data_ptr())
            torch.cuda.synchronize()
            nrun += 1
            if not (torch.equal(got, ref) and torch.equal(tks, rtk)) or int(cnt.item()) != 0:
                print(f"N={N} K={K} M={M} rep={rep}: keys {torch.equal(got, ref)} tokens {torch.equal(tks, rtk)} "
                      f"count after {int(cnt.item())} (stale rows change the keys: {sens})")
                ok = False
        if not sens:
            print(f"N={N} K={K} M={M}: (stale rows do not change the keys)")
print(f"runs: {nrun}")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
