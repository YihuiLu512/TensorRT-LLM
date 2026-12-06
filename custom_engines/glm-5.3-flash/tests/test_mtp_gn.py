"""GN (k::mtp_gn_qkv: the chained MTP passes' column-parallel input projection exchange + input norm folded into the
attention's qkv_a GEMV) vs the gathering form of k::mtp_lamport_norm + gemv_pre on rank 0's buffers (one GPU; the other
ranks' pushes written into rank 0's one-shot Lamport buffer as their eh_proj would): BITWISE qkva, x, the residual's
rows, the whole Lamport buffer after the call (the previous call's region cleared, this call's untouched) and the call
state; T = 1 .. 4 rows; the pushes present before the launch, or landing after a spin of a PDL predecessor that lets
the kernel launch at its start (pdl_late_copy).
Usage: test_mtp_gn.py   (GLM5_PKG_DIR selects a frozen package)"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.environ.get("GLM5_PKG_DIR")
sys.path.insert(0, os.path.join(PKG, "glm5_serve") if PKG else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402

ops = _glm5.ops
dev = "cuda"
torch.manual_seed(0)
H, TP, NQ = 4096, 4, 2048  # hidden, ranks, qkv_a rows (q_lora 1536 + kv_lora 512)
MAXE, MAXB = 1 << 16, 64  # one-shot max elements, flag blocks (the state sits at epochs + MAXB)
EPS = 1e-5
st = torch.cuda.current_stream().cuda_stream
SENT = -0.0
ok = True
W = (torch.randn(NQ, H, device=dev) * 0.02).to(torch.bfloat16)
w = (1.0 + 0.1 * torch.randn(H, device=dev)).to(torch.bfloat16)


def bf16_no_negzero(t):
    t = t.to(torch.bfloat16)
    return torch.where(t == 0, torch.zeros_like(t), t)  # (-0.0 -> +0.0, as the producers push)


def setup(T, e0, gen):
    bufs = [torch.full((3 * TP * MAXE,), SENT, device=dev, dtype=torch.bfloat16) for _ in range(TP)]
    epochs = torch.zeros(MAXB + 8, device=dev, dtype=torch.int32)
    prev_n = 3 * H
    epochs[MAXB + 0] = e0
    epochs[MAXB + 1] = prev_n
    epochs[MAXB + 3] = 1
    cur, old = (e0 + 1) % 3, (e0 + 3) % 3
    b0 = bufs[0].view(3, TP, MAXE)
    b0[old, :, :prev_n] = (torch.randn(TP, prev_n, device=dev, generator=gen)).to(torch.bfloat16)  # previous call
    rows = bf16_no_negzero(torch.randn(T, H, device=dev, generator=gen) * 2.0)
    resid = (torch.randn(T, H, device=dev, generator=gen) * 5).to(torch.bfloat16)
    resid[:, :H // TP] = rows[:, :H // TP]  # (rank 0's own columns, stored by its eh_proj)
    return bufs, epochs, rows, resid, cur


def push(bufs, rows, cur, T):
    b0 = bufs[0].view(3, TP, MAXE)
    for o in range(TP):
        c = slice(o * H // TP, (o + 1) * H // TP)
        for m in range(T):
            b0[cur, o, m * H + c.start:m * H + c.stop] = rows[m, c]


gen = torch.Generator(device=dev)
gen.manual_seed(5)
nrun = 0
for T in (1, 2, 3, 4):
    for e0 in (4, 5, 6):
        for late in (False, True):
            bufs, epochs, rows, resid, cur = setup(T, e0, gen)
            # reference: the gathering form + gemv_pre
            push(bufs, rows, cur, T)
            rb = [b.clone() for b in bufs]
            re = epochs.clone()
            rr = resid.clone()
            xr = torch.full((T, H), float("nan"), device=dev, dtype=torch.bfloat16)
            ops.mtp_lamport_gather(T, H, [b.data_ptr() for b in rb], re.data_ptr(), 0, MAXE, MAXB, rr.data_ptr(),
                                   w.data_ptr(), xr.data_ptr(), EPS, st)
            qr = torch.full((T, NQ), float("nan"), device=dev, dtype=torch.bfloat16)
            ops.gemv_pre(xr.data_ptr(), H, W.data_ptr(), H, qr.data_ptr(), NQ, False, T, NQ, H, 136, st)
            # GN (fresh copies; the pushes before the launch, or landing late behind a PDL predecessor)
            gb = [b.clone() for b in bufs]
            if late:
                gv = gb[0].view(3, TP, MAXE)
                pushed = gv[cur].clone()
                gv[cur] = SENT
            ge = epochs.clone()
            gr = resid.clone()
            xg = torch.full((T, H), float("nan"), device=dev, dtype=torch.bfloat16)
            qg = torch.full((T, NQ), float("nan"), device=dev, dtype=torch.bfloat16)
            torch.cuda.synchronize()
            if late:
                ops.pdl_late_copy(gv[cur].data_ptr(), pushed.data_ptr(), pushed.numel() * 2, 30000, st)
            ops.mtp_gn_qkv(W.data_ptr(), H, qg.data_ptr(), NQ, T, NQ, H, True, [b.data_ptr() for b in gb],
                           ge.data_ptr() + 4 * MAXB, 0, MAXE, gr.data_ptr(), w.data_ptr(), xg.data_ptr(), EPS, st)
            torch.cuda.synchronize()
            nrun += 1
            res = dict(qkva=torch.equal(qg, qr), x=torch.equal(xg, xr), resid=torch.equal(gr, rr),
                       buf=torch.equal(gb[0].view(torch.int16), rb[0].view(torch.int16)),
                       state=torch.equal(ge[MAXB:MAXB + 4], re[MAXB:MAXB + 4]))
            if not all(res.values()) or not torch.isfinite(qr.float()).all():
                print(f"T={T} e0={e0} late={late}: {res} (state ref {re[MAXB:MAXB + 4].tolist()} "
                      f"gn {ge[MAXB:MAXB + 4].tolist()})")
                ok = False
print(f"runs: {nrun}")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
