"""The chained MTP passes' PRE attention (sparse_mla_attn_cl with vis and pre: the row table and the row gathers before
the PDL wait, the token's own row and the query after it) vs the CLW instance (mode 3) on the same inputs: BITWISE.

Per case (context x tokens x the pass's distance from the last accepted position): the shared selection (512 pools of
the visible ones) and the rows since; outputs compared bitwise (1) on final inputs, (2) with a PDL predecessor that
lets the attention launch at its start and writes the query and every token's own cache row only after a spin
(pdl_late_copy, chained): a PRE kernel that gathered the own row or loaded the query before its wait would read the
stale values planted there (checked to change the output). Also the same-launch determinism.
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.environ.get("GLM5_PKG_DIR")
sys.path.insert(0, os.path.join(PKG, "glm5_serve") if PKG else os.path.join(ROOT, "python", "glm5_serve"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ops import P, S  # noqa: E402

import _glm5  # noqa: E402

ops = _glm5.ops
dev = "cuda"
BLK, LAT, KP, SEL, H = 64, 512, 4, 512, 16
torch.manual_seed(0)
MAXCTX = 110016
pages = (MAXCTX + BLK - 1) // BLK
TMAX = 3
npages = TMAX * pages + 8
bt = (torch.randperm(npages - 1, device=dev, dtype=torch.int32)[:TMAX * pages] + 1).view(TMAX, pages).contiguous()
lc = (torch.randn(npages * BLK, LAT, device=dev) * 0.5).to(torch.bfloat16)
scale = 1.0 / 16


def phys(t, p):
    return int(bt[t, p // BLK]) * BLK + p % BLK


def run(out, q, sel, ts, pos, vis, T, pre):
    return ops.sparse_mla_attn_cl(P(out), P(q), P(lc), P(sel), P(ts), P(pos), P(bt), pages, T, H, scale, S(), 16, 0,
                                  P(vis), 1 if pre else 0)


def main():
    ok = True
    ops.set_attn_clw(3)
    gen = torch.Generator(device=dev)
    gen.manual_seed(3)
    ncase = nhaz = 0
    # contexts: short (no selection: every row), around the selection's start, long; T tokens of T sequences
    for ctx in (6, 17, 100, 1000, 2046, 2049, 2050, 2051, 2052, 2053, 2056, 2600, 9001, 27999, 64002, 110000):
        for T in (1, 2, 3):
            for dist in (1, 2):  # (chained pass 2 / 3: the token's position past the last accepted one)
                pos_l = [max(dist, ctx - 1 - 3 * j) for j in range(T)]
                vis_l = [(p - dist + 1) // KP for p in pos_l]
                pos = torch.tensor(pos_l, device=dev, dtype=torch.int32)
                vis = torch.tensor(vis_l, device=dev, dtype=torch.int32)
                ts = torch.arange(T, device=dev, dtype=torch.int32)
                sel = torch.full((T, SEL), -1, device=dev, dtype=torch.int32)
                for t in range(T):
                    if vis_l[t] > SEL:
                        sel[t] = torch.sort(torch.randperm(vis_l[t], device=dev, generator=gen)[:SEL]).values.int()
                q = (torch.randn(T, H, LAT, device=dev, generator=gen) * 0.05).to(torch.bfloat16)
                own = [phys(t, pos_l[t]) for t in range(T)]
                true_rows = [lc[r].clone() for r in own]
                # (1) final inputs: PRE vs CLW, and PRE twice
                ref = torch.full((T, H, LAT), float("nan"), device=dev, dtype=torch.bfloat16)
                assert run(ref, q, sel, ts, pos, vis, T, False)
                outs = []
                for _ in range(2):
                    o = torch.full_like(ref, float("nan"))
                    assert run(o, q, sel, ts, pos, vis, T, True)
                    outs.append(o)
                torch.cuda.synchronize()
                ncase += 1
                if not (torch.equal(outs[0], ref) and torch.equal(outs[1], ref) and torch.isfinite(ref).all()):
                    d = (outs[0].float() - ref.float()).abs().max().item()
                    print(f"ctx={ctx} T={T} dist={dist}: PRE vs CLW not bitwise (max |diff| {d:.3e}) "
                          f"or not deterministic {torch.equal(outs[0], outs[1])}")
                    ok = False
                # (2) the hazard: stale own rows and query until a late PDL predecessor writes them
                stale_rows = [(torch.randn(LAT, device=dev, generator=gen) * 3.0).to(torch.bfloat16) for _ in own]
                q_true = q.clone()
                q_stale = (torch.randn(T, H, LAT, device=dev, generator=gen) * 0.05).to(torch.bfloat16)
                # (the stale values change the output: the check can see a wrong order)
                for t in range(T):
                    lc[own[t]] = stale_rows[t]
                chk = torch.full_like(ref, float("nan"))
                assert run(chk, q, sel, ts, pos, vis, T, False)
                torch.cuda.synchronize()
                sens = not torch.equal(chk, ref)
                for rep in range(3):
                    for t in range(T):
                        lc[own[t]] = stale_rows[t]
                    q.copy_(q_stale)
                    o = torch.full_like(ref, float("nan"))
                    torch.cuda.synchronize()
                    spin = 20000 * (rep + 1)
                    ops.pdl_late_copy(P(q), P(q_true), q.numel() * 2, spin, S())
                    for t in range(T):
                        ops.pdl_late_copy(P(lc[own[t]]), P(true_rows[t]), LAT * 2, spin, S())
                    assert run(o, q, sel, ts, pos, vis, T, True)
                    torch.cuda.synchronize()
                    nhaz += 1
                    if not torch.equal(o, ref):
                        print(f"ctx={ctx} T={T} dist={dist} rep={rep}: PRE after a late predecessor differs "
                              f"(stale values visible; the stale inputs change the output: {sens})")
                        ok = False
                for t in range(T):
                    lc[own[t]] = true_rows[t]
                q.copy_(q_true)
                if not sens:
                    print(f"ctx={ctx} T={T} dist={dist}: (stale own rows do not change the output)")
    print(f"cases: {ncase}, late-predecessor runs: {nhaz}")
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
