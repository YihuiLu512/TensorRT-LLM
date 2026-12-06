"""SR (k::mtp_sr_router: the chained MTP passes' summing form -- the o_proj's pushed all-reduce + the residual add + the
post-attention norm -- folded into the tensor-core router) vs the summing form of k::mtp_lamport_norm + moe_router_mma on
rank 0's buffers (one GPU; the 4 ranks' partial rows written into rank 0's one-shot Lamport buffer as their o_proj
pushes them): BITWISE logits, x, the residual's rows, the whole Lamport buffer after each call (the previous call's
region cleared, this call's untouched) and the call state; T = 1 .. 4 rows, E = 288 / 256 experts; the pushes present
before the launch, or landing after a spin of a PDL predecessor that lets the kernel launch at its start
(pdl_late_copy); two calls in a row (the second polls the region the first's record selects and clears the first's).
Usage: test_mtp_sr.py   (GLM5_PKG_DIR selects a frozen package)"""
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
H, TP = 4096, 4
MAXE, MAXB = 1 << 16, 64  # one-shot max elements, flag blocks (the state sits at epochs + MAXB)
EPS = 1e-5
st = torch.cuda.current_stream().cuda_stream
SENT = -0.0
ok = True
w = (1.0 + 0.1 * torch.randn(H, device=dev)).to(torch.bfloat16)


def nz(t):
    t = t.to(torch.bfloat16)
    return torch.where(t == 0, torch.zeros_like(t), t)  # (-0.0 -> +0.0, as the producers push)


def push_into(view, parts, T):
    for r in range(TP):
        view[r, :T * H] = parts[r].reshape(-1)


gen = torch.Generator(device=dev)
gen.manual_seed(7)
nrun = 0
for E in (288, 256):
    WR = (torch.randn(E, H, device=dev, generator=gen) * 0.02).to(torch.bfloat16)
    for T in (1, 2, 3, 4):
        assert ops.mtp_sr_ok(T, H, TP, MAXE, E)
        for e0 in (4, 5, 6):
            for late in (False, True):
                bufs = [torch.full((3 * TP * MAXE,), SENT, device=dev, dtype=torch.bfloat16) for _ in range(TP)]
                epochs = torch.zeros(MAXB + 8, device=dev, dtype=torch.int32)
                epochs[MAXB + 0] = e0
                epochs[MAXB + 1] = 3 * H
                epochs[MAXB + 3] = 1
                bufs[0].view(3, TP, MAXE)[(e0 + 3) % 3, :, :3 * H] = \
                    torch.randn(TP, 3 * H, device=dev, generator=gen).to(torch.bfloat16)  # (the previous call's)
                resid = (torch.randn(T, H, device=dev, generator=gen) * 3).to(torch.bfloat16)
                rb = [b.clone() for b in bufs]
                re = epochs.clone()
                rr = resid.clone()
                gb = [b.clone() for b in bufs]
                ge = epochs.clone()
                gr = resid.clone()
                for call in range(2):
                    cur = (e0 + 1 + call) % 3
                    parts = nz(torch.randn(TP, T, H, device=dev, generator=gen) * 0.5)
                    # reference: the summing form + moe_router_mma
                    push_into(rb[0].view(3, TP, MAXE)[cur], parts, T)
                    xr = torch.full((T, H), float("nan"), device=dev, dtype=torch.bfloat16)
                    ops.mtp_lamport_sum(T, H, [b.data_ptr() for b in rb], re.data_ptr(), 0, MAXE, MAXB, rr.data_ptr(),
                                        w.data_ptr(), xr.data_ptr(), EPS, st)
                    lr = torch.full((T, E), float("nan"), device=dev)
                    assert ops.moe_router_mma(lr.data_ptr(), xr.data_ptr(), WR.data_ptr(), T, E, H, st, 1)
                    # SR (the pushes before the launch, or landing late behind a PDL predecessor)
                    gv = gb[0].view(3, TP, MAXE)[cur]
                    if late:
                        pushed = gv.clone()
                        push_into(pushed, parts, T)
                    else:
                        push_into(gv, parts, T)
                    xg = torch.full((T, H), float("nan"), device=dev, dtype=torch.bfloat16)
                    lg = torch.full((T, E), float("nan"), device=dev)
                    torch.cuda.synchronize()
                    if late:
                        ops.pdl_late_copy(gv.data_ptr(), pushed.data_ptr(), pushed.numel() * 2, 30000, st)
                    ops.mtp_sr_router(lg.data_ptr(), WR.data_ptr(), T, E, H, [b.data_ptr() for b in gb],
                                      ge.data_ptr() + 4 * MAXB, 0, MAXE, gr.data_ptr(), w.data_ptr(), xg.data_ptr(),
                                      EPS, st)
                    torch.cuda.synchronize()
                    nrun += 1
                    res = dict(logits=torch.equal(lg.view(torch.int32), lr.view(torch.int32)), x=torch.equal(xg, xr),
                               resid=torch.equal(gr, rr),
                               buf=torch.equal(gb[0].view(torch.int16), rb[0].view(torch.int16)),
                               state=torch.equal(ge[MAXB:MAXB + 4], re[MAXB:MAXB + 4]))
                    if not all(res.values()) or not torch.isfinite(lr).all():
                        print(f"E={E} T={T} e0={e0} late={late} call={call}: {res} (state ref "
                              f"{re[MAXB:MAXB + 4].tolist()} sr {ge[MAXB:MAXB + 4].tolist()})")
                        ok = False
print(f"runs: {nrun}")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
