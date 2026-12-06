"""sparse_mla_attn_sel (the decode top-k inside the CLW attention's 16-CTA clusters) vs kpool_topk + the CLW attention.

Per case (score distribution x context x tokens): the selected set equals the range top-k's (ties at the 512th value:
the lowest pool indices, checked against the scores), the selection is in ascending pool order and deterministic, the
attention output is BITWISE the CLW instance (sparse_mla_attn_cl, mode 3, 16 splits) run on the kernel's own selection,
and within tolerance of the CLW instance on the range top-k's selection (another row order); the q-path counter is
left zeroed. Then the q-path protocol: the kernel launched first on one stream, mla_qba's SIG instance on another
(the kernel waits for its CTAs), vs mla_qba + the CLW attention in order.
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
from test_ops import P, S  # noqa: E402

import _glm5  # noqa: E402

ops = _glm5.ops
dev = "cuda"
BLK, LAT, KP, SEL, H = 64, 512, 4, 512, 16
torch.manual_seed(0)
MAXCTX = 110016
MAXP = MAXCTX // KP + 1
pages = (MAXCTX + BLK - 1) // BLK
npages = pages + 8
bt = (torch.randperm(npages - 1, device=dev, dtype=torch.int32)[:pages] + 1).view(1, pages).contiguous()
lc = (torch.randn(npages * BLK, LAT, device=dev) * 0.5).to(torch.bfloat16)
q = (torch.randn(4, H, LAT, device=dev) * 0.05).to(torch.bfloat16)
cnt = torch.zeros(2, device=dev, dtype=torch.int32)
scale = 1.0 / 16


def scores_for(kind, n_max, T, gen, ctxs=None):
    if kind == "gauss":
        sc = torch.randn(T, MAXP, device=dev, generator=gen)
    elif kind == "tail":  # heavy upper tail (a few very large scores)
        sc = torch.empty(T, MAXP, device=dev).exponential_(1.0, generator=gen) ** 3
    elif kind == "ties":  # few distinct values: crowded bins and ties at the 512th value
        sc = torch.randint(0, 40, (T, MAXP), device=dev, generator=gen).float() * 0.25
    elif kind == "flat":  # every score equal
        sc = torch.full((T, MAXP), 1.5, device=dev)
    elif kind == "neg":  # negative scores, one outlier
        sc = -torch.rand(T, MAXP, device=dev, generator=gen) * 100
        sc[:, 7] = 1e30
    elif kind == "outl":  # distinct values packed into one bin by two outliers per warp: the radix select
        sc = 50 + torch.arange(MAXP, device=dev, dtype=torch.float32).repeat(T, 1) * 1e-6
        sc += torch.rand(T, MAXP, device=dev, generator=gen) * 1e-7
        for t in range(T):
            n = (int(ctxs[t]) + 1) // KP
            for c in range(16):
                for w in range(8):
                    for j in (0, 1):
                        p = 32 * (16 * w + c) + j  # (slot 0 of warp w of CTA c: the kernel's pool interleave)
                        if p < n:
                            sc[t, p] = 1e6 + 1000 * c + 10 * w + j
    else:
        raise ValueError(kind)
    return sc.contiguous()


def check_set(sel_f, sc, n):
    """selection of n scores: every score above the 512th value, the rest of the 512 equal to it; order: CTA-major
    ((pool / 32) % 16), then ascending (the kernel's interleave)."""
    s = sc[:n]
    v = torch.sort(s, descending=True).values[SEL - 1].item()
    f = sel_f.long()
    sv = s[f]
    ok = bool((f >= 0).all() and (f < n).all() and len(set(f.tolist())) == SEL and (sv >= v).all()
              and int((s > v).sum()) == int((sv > v).sum()))
    # (order: the keys above the boundary bin CTA-major ascending, then the boundary bin's selected keys by (key, pool);
    # crowded boundary bins: every key CTA-major ascending. Checked here: the first 256 entries are CTA-major ascending)
    key = ((f >> 5) & 15) * (1 << 20) + f
    return ok, bool(torch.all(key[1:256] > key[:255]))


def cmp_clw(out_f, out_c, pos):
    """vs the CLW instance on the same selection: bitwise for tokens without rows past 16 x 128 ((pos + 1) % 4 == 0 or
    no selection); the others (MG: the 1-8 rows past them merged into the last tile iteration of the splits that hold
    them, another fp32 order) by the per-token max relative difference"""
    same, worst = True, 0.0
    for t in range(out_f.shape[0]):
        p1 = int(pos[t]) + 1
        nrows = SEL * KP + p1 % KP if p1 // KP > SEL else p1
        if not (nrows > 16 * 128 and nrows <= 16 * 128 + 8):  # (MG: the 1-8 rows past 16 splits x 2 tiles)
            same &= torch.equal(out_f[t], out_c[t])
        else:
            worst = max(worst, ((out_f[t].float() - out_c[t].float()).abs().amax() /
                                out_c[t].float().abs().amax().clamp_min(1e-6)).item())
    return same, worst


def main():
    ok = True
    worst_fw = [0.0]
    gen = torch.Generator(device=dev)
    gen.manual_seed(1)
    ts = torch.zeros(4, device=dev, dtype=torch.int32)
    ncase = 0
    worst = 0.0
    ops.set_attn_clw(3)
    for kind in ("gauss", "tail", "ties", "flat", "neg", "outl"):
        for ctx in (2051, 2052, 2600, 9001, 27999, 64002, 110000):
            for T in (1, 2, 4):
                pos = torch.tensor([ctx - T + j for j in range(T)], device=dev, dtype=torch.int32)
                if os.environ.get("SK_VERBOSE"):
                    print(kind, ctx, T, flush=True)
                sc = scores_for(kind, MAXP, T, gen, pos.tolist())
                sel_r = torch.full((T, SEL), -1, device=dev, dtype=torch.int32)
                ops.kpool_topk(P(sel_r), P(sc), P(ts), P(pos), T, MAXP, S(), 1)
                outs, sels = [], []
                for rep in range(2):
                    out_f = torch.full((T, H, LAT), float("nan"), device=dev, dtype=torch.bfloat16)
                    sel_f = torch.full((T, SEL), -1, device=dev, dtype=torch.int32)
                    cnt[0] = 4 * H
                    cnt[1] = 0
                    assert ops.sparse_mla_attn_sel(P(out_f), P(q), P(lc), P(sel_f), P(ts), P(pos), P(bt), pages, T, H,
                                                   scale, S(), P(sc), MAXP, MAXP, P(cnt), 4 * H, 1)
                    torch.cuda.synchronize()
                    outs.append(out_f)
                    sels.append(sel_f)
                    if cnt.tolist() != [0, 0]:
                        print(f"{kind} ctx={ctx} T={T}: counters not reset: {cnt.tolist()}")
                        ok = False
                out_f, sel_f = outs[0], sels[0]
                if not (torch.equal(outs[0], outs[1]) and torch.equal(sels[0], sels[1])):
                    print(f"{kind} ctx={ctx} T={T}: not deterministic")
                    ok = False
                sparse = False
                for t in range(T):
                    n = (int(pos[t]) + 1) // KP
                    if n <= SEL:
                        continue
                    sparse = True
                    good, asc = check_set(sel_f[t], sc[t], n)
                    rs = set(sel_r[t].tolist())
                    fs = set(sel_f[t].tolist())
                    v = torch.sort(sc[t, :n], descending=True).values[SEL - 1].item()
                    tie_only = all(sc[t, p].item() == v for p in rs ^ fs)
                    if not (good and asc and tie_only):
                        print(f"{kind} ctx={ctx} T={T} t={t}: set {good} ascending {asc} vs range top-k (ties only) "
                              f"{tie_only}")
                        ok = False
                # bitwise the CLW instance on the kernel's own selection
                out_c = torch.full_like(out_f, float("nan"))
                assert ops.sparse_mla_attn_cl(P(out_c), P(q), P(lc), P(sel_f), P(ts), P(pos), P(bt), pages, T, H,
                                              scale, S(), 16, 1)
                # tolerance vs the CLW instance on the range top-k's selection (another row order)
                out_r = torch.full_like(out_f, float("nan"))
                assert ops.sparse_mla_attn_cl(P(out_r), P(q), P(lc), P(sel_r), P(ts), P(pos), P(bt), pages, T, H,
                                              scale, S(), 16, 1)
                torch.cuda.synchronize()
                ncase += 1
                rel = ((out_f.float() - out_r.float()).norm() / out_r.float().norm()).item()
                if kind not in ("ties", "flat", "outl"):  # (ties: another selected set is as valid)
                    worst = max(worst, rel)
                same, fwrel = cmp_clw(out_f, out_c, pos)
                worst_fw[0] = max(worst_fw[0], fwrel)
                if not same or fwrel > 2e-2 or not torch.isfinite(out_f).all() or \
                        (kind not in ("ties", "flat", "outl") and rel > 1e-2):
                    print(f"{kind} ctx={ctx} T={T} sparse={sparse}: vs CLW on its selection: bitwise where no rows "
                          f"fold {same}, folded tokens' max rel {fwrel:.3e}; rel vs CLW on the range top-k {rel:.3e}")
                    ok = False
    print(f"cases: {ncase}, worst rel vs the range top-k's order {worst:.3e}, folded tokens' worst per-token max rel "
          f"vs CLW {worst_fw[0]:.3e}")

    # the q-path protocol: the kernel first (stream a), mla_qba's SIG instance on stream b
    M = 4
    ql, nope = 1536, 256
    qr = (torch.randn(M, ql, device=dev) * 0.5).to(torch.bfloat16)
    wqb = (torch.randn(H * nope, ql, device=dev) * 0.02).to(torch.bfloat16)
    wkcT = (torch.randn(H, LAT, nope, device=dev) * 0.05).to(torch.bfloat16)
    pos = torch.tensor([110000 - M + j for j in range(M)], device=dev, dtype=torch.int32)
    sc = scores_for("gauss", MAXP, M, gen)
    # (both kernels loaded before a launch waits: lazy module loading waits for a running kernel)
    q0 = torch.zeros(M, H, LAT, device=dev, dtype=torch.bfloat16)
    assert ops.mla_qba(P(qr), ql, P(wqb), P(wkcT), P(q0), H * LAT, M, H, S())
    torch.cuda._sleep(10)
    torch.cuda.synchronize()
    nproto = 0
    for rep in range(20):
        qlat = torch.zeros(M, H, LAT, device=dev, dtype=torch.bfloat16)
        out_f = torch.full((M, H, LAT), float("nan"), device=dev, dtype=torch.bfloat16)
        sel_f = torch.full((M, SEL), -1, device=dev, dtype=torch.int32)
        cnt.zero_()
        sa, sb = torch.cuda.Stream(), torch.cuda.Stream()
        torch.cuda.synchronize()
        with torch.cuda.stream(sa):
            assert ops.sparse_mla_attn_sel(P(out_f), P(qlat), P(lc), P(sel_f), P(ts), P(pos), P(bt), pages, M, H,
                                           scale, S(), P(sc), MAXP, MAXP, P(cnt), 4 * H, 1)
        with torch.cuda.stream(sb):
            torch.cuda._sleep(20000 * (rep % 3))
            assert ops.mla_qba(P(qr), ql, P(wqb), P(wkcT), P(qlat), H * LAT, M, H, S(), P(cnt))
        torch.cuda.synchronize()
        q2 = torch.zeros_like(qlat)
        assert ops.mla_qba(P(qr), ql, P(wqb), P(wkcT), P(q2), H * LAT, M, H, S())
        out_c = torch.full_like(out_f, float("nan"))
        assert ops.sparse_mla_attn_cl(P(out_c), P(q2), P(lc), P(sel_f), P(ts), P(pos), P(bt), pages, M, H, scale,
                                      S(), 16, 1)
        torch.cuda.synchronize()
        nproto += 1
        same, fwrel = cmp_clw(out_f, out_c, pos)
        if not (torch.equal(qlat, q2) and same and fwrel < 2e-2) or cnt.tolist() != [0, 0]:
            print(f"protocol rep {rep}: q bitwise {torch.equal(qlat, q2)}, attention vs CLW {same} / {fwrel:.3e}, "
                  f"counters {cnt.tolist()}")
            ok = False
    print(f"protocol runs: {nproto}")
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
