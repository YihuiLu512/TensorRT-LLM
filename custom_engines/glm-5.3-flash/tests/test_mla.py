"""Sparse MLA kernels (append, kpool keys, scoring/top-k, attention) vs a torch reference.

Two sequences on shuffled cache pages, one long enough (> 2051 tokens) to use the sparse
selection, prefilled in chunks and then decoded token by token.
"""
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
from test_ops import P, S, report  # noqa: E402

import _glm5  # noqa: E402

ops = _glm5.ops
dev = "cuda"
torch.manual_seed(0)
BLK, LAT, IHD, KP, IH, H = 64, 512, 128, 4, 32, 16
SEL = 512


class Seq:
    def __init__(self, L, pages):
        self.L = L
        self.pages = pages
        self.latent = (torch.randn(L, LAT, device=dev)).to(torch.bfloat16)
        self.kgw = torch.randn(L, 288, device=dev) * 2
        self.q_idx = (torch.randn(L, IH, IHD, device=dev) * 0.5).to(torch.bfloat16)
        self.q_lat = (torch.randn(L, H, LAT, device=dev) * 0.05).to(torch.bfloat16)


def ref_pool_keys(kn, gate, ape, npool):
    kk = kn[: npool * KP].float().view(npool, KP, IHD)
    gg = gate[: npool * KP].float().view(npool, KP, IHD) + ape.float().unsqueeze(0)
    probs = torch.softmax(gg, dim=1).to(torch.bfloat16).float()
    return (probs * kk).to(torch.bfloat16).float().sum(1).to(torch.bfloat16).float()


def main():
    n_pages = 128
    max_blocks = 64
    perm = torch.randperm(n_pages).tolist()
    # seq 2: prefill chunks of 650 tokens (not a multiple of 4): each chunk completes the pool the
    # previous chunk left open while its own last 16 positions refill the same ring entries
    seqs = [Seq(3000, perm[:60]), Seq(700, perm[60:80]), Seq(2700, perm[80:123])]
    lat_cache = torch.zeros(n_pages * BLK, LAT, device=dev, dtype=torch.bfloat16)
    # indexer caches: pool keys (16 per page), per-sequence ring of the latest [k | gate] rows,
    # the step's [k | gate] rows
    pool_cache = torch.zeros(n_pages * (BLK // KP), IHD, device=dev, dtype=torch.bfloat16)
    kg_ring = torch.zeros(len(seqs), 16, 2 * IHD, device=dev, dtype=torch.bfloat16)
    kg_step = torch.zeros(4096, 2 * IHD, device=dev, dtype=torch.bfloat16)
    bt = torch.zeros(len(seqs), max_blocks, device=dev, dtype=torch.int32)
    for i, s in enumerate(seqs):
        bt[i, : len(s.pages)] = torch.tensor(s.pages, dtype=torch.int32)
    kn_w = (torch.randn(IHD, device=dev) * 0.3 + 1).to(torch.bfloat16)
    kn_b = (torch.randn(IHD, device=dev) * 0.1).to(torch.bfloat16)
    ape = (torch.randn(KP, IHD, device=dev) * 0.5).to(torch.bfloat16)
    # reference-side full tensors
    for s in seqs:
        kb = s.kgw[:, :IHD].to(torch.bfloat16).float()
        s.kn = F.layer_norm(kb, (IHD,), kn_w.float(), kn_b.float(), 1e-6).to(torch.bfloat16)
        s.gate = s.kgw[:, IHD : 2 * IHD].to(torch.bfloat16)
        s.w = s.kgw[:, 2 * IHD :]
    max_pools = 3000 // KP + 8
    # schedule: chunks of (seq, start, end)
    steps = []
    for k, start in enumerate(range(0, 2900, 700)):
        steps.append([(0, start, min(start + 700, 2900)), (1, min(start, 690), min(start + 700, 690)),
                      (2, min(650 * k, 2600), min(650 * k + 650, 2600))])
    for p in range(2900, 3000):
        steps.append([(0, p, p + 1), (1, min(690 + p - 2900, 699), min(691 + p - 2900, 700)),
                      (2, min(2600 + p - 2900, 2699), min(2601 + p - 2900, 2700))])
    ok = True
    worst = 0.0
    worst_tiled = [0.0]
    worst_umma = [0.0]
    worst_fmla = [0.0]
    nsparse = 0
    ncl = [0]
    ncl_tok = [0]
    ntma = [0]
    nclw = [0]
    worst_clw = [0.0, 0.0]
    # (the cluster checks below assume mode 1: the FA cluster form at the given split count when its clusters fit; the
    # engine default 3 runs the CLW instance at 16 splits instead, checked by the mode-2 CLW checks)
    ops.set_attn_clw(1)
    for step in steps:
        parts = [(i, a, b) for (i, a, b) in step if b > a]
        tok_seq, pos, lat, kgw, qi, ql = [], [], [], [], [], []
        for i, a, b in parts:
            s = seqs[i]
            tok_seq += [i] * (b - a)
            pos += list(range(a, b))
            lat.append(s.latent[a:b])
            kgw.append(s.kgw[a:b])
            qi.append(s.q_idx[a:b])
            ql.append(s.q_lat[a:b])
        T = len(pos)
        ts = torch.tensor(tok_seq, device=dev, dtype=torch.int32)
        ps = torch.tensor(pos, device=dev, dtype=torch.int32)
        lat = torch.cat(lat)
        kgw = torch.cat(kgw).contiguous()
        qi = torch.cat(qi).contiguous()
        ql = torch.cat(ql).contiguous()
        ops.mla_append(P(lat_cache), P(kg_step), P(lat), P(kgw), 288, P(kn_w), P(kn_b), P(ts), P(ps),
                       P(bt), max_blocks, T, S())
        ops.kpool_update(P(pool_cache), P(kg_ring), P(kg_step), P(ape), P(ts), P(ps), P(bt), max_blocks,
                         T, S())
        ops.kg_ring_store(P(kg_ring), P(kg_step), P(ts), P(ps), P(bt), max_blocks, T, S())
        sel = torch.full((T, SEL), -1, device=dev, dtype=torch.int32)
        scores = torch.empty(T, max_pools, device=dev)
        w = kgw[:, 2 * IHD :]
        ops.kpool_select(P(sel), P(scores), P(qi), P(kgw) + 2 * IHD * 4, 288, P(pool_cache), P(ts),
                         P(ps), P(bt), max_blocks, T, max_pools, IH, S())
        # query-tiled scoring (8-token tiles per sequence part) must select the same pools
        tiles8, tt = [], 0
        for i, a, b in parts:
            for x in range(a, b, 8):
                tiles8.append((tt + x - a, min(8, b - x)))
            tt += b - a
        tl8 = torch.tensor(tiles8, device=dev, dtype=torch.int32)
        # mma.sync tiles, then (with the buffer sizes) the tcgen05 / TMA kernel
        # (tcgen05_pre: metadata read before the PDL wait)
        for name, rows in (("tiled", (0, 0, 0)), ("tcgen05", (qi.numel() // 128, pool_cache.numel() // 128, 0)),
                           ("tcgen05_pre", (qi.numel() // 128, pool_cache.numel() // 128, 1))):
            sel_t = torch.full((T, SEL), -1, device=dev, dtype=torch.int32)
            scores_t = torch.zeros(T, max_pools, device=dev)
            ops.kpool_select(P(sel_t), P(scores_t), P(qi), P(kgw) + 2 * IHD * 4, 288, P(pool_cache),
                             P(ts), P(ps), P(bt), max_blocks, T, max_pools, IH, S(), P(tl8),
                             len(tiles8), *rows)
            torch.cuda.synchronize()
            bad_rows, worst = 0, 0.0
            for r in range(T):
                nc = (pos[r] + 1) // KP
                if nc <= SEL:
                    continue
                ref_s, got_s = scores[r, :nc], scores_t[r, :nc]
                worst = max(worst, ((got_s - ref_s).abs().max() / ref_s.abs().max().clamp_min(1e-6)).item())
                if set(sel_t[r].tolist()) != set(sel[r].tolist()):
                    d = len(set(sel_t[r].tolist()) ^ set(sel[r].tolist()))
                    if d > 4:  # allow near-tie swaps from summation order
                        print(f"{name} selection mismatch token {r}: {d} differ")
                        bad_rows += 1
            print(f"{name} scoring: max relative score difference {worst:.2e}, {bad_rows} rows off")
            ok &= bad_rows == 0 and worst < 1e-2
        out = torch.empty(T, H, LAT, device=dev, dtype=torch.bfloat16)
        ops.sparse_mla_attn(P(out), P(ql), P(lat_cache), P(sel), P(ts), P(ps), P(bt), max_blocks,
                            T, H, 1.0 / 16, S())
        # split-KV (flash-decoding) variant: same outputs
        for ns in (2, 5, 8, 10, 16):
            ws = torch.empty(T * ns * 16 * (LAT + 2), device=dev)
            o_s = torch.empty_like(out)
            ops.sparse_mla_attn(P(o_s), P(ql), P(lat_cache), P(sel), P(ts), P(ps), P(bt),
                                max_blocks, T, H, 1.0 / 16, S(), ns, P(ws))
            o_p = torch.empty_like(out)  # metadata before the PDL wait: bitwise the same
            ops.sparse_mla_attn(P(o_p), P(ql), P(lat_cache), P(sel), P(ts), P(ps), P(bt),
                                max_blocks, T, H, 1.0 / 16, S(), ns, P(ws), 1)
            torch.cuda.synchronize()
            e = ((o_s.float() - out.float()).norm() / out.float().norm()).item()
            if e > 1e-2 or not torch.equal(o_p, o_s):
                print(f"split-KV mismatch nsplit={ns} T={T}: rel {e:.3e}, pre bitwise {torch.equal(o_p, o_s)}")
                ok = False
            # the same splits in thread-block clusters that combine in place (decode-sized T): bitwise for
            # the tokens whose row tiles both forms split alike (the cluster form takes ceil(tiles / nsplit)
            # per split, the split form tiles / nsplit with the remainder to the last splits: equal when
            # nsplit divides the tile count), the same math in another order (tolerance) for the others
            same = []
            for r in range(T):
                nc = (pos[r] + 1) // KP
                nrows = SEL * KP + (pos[r] + 1 - nc * KP) if nc > SEL else pos[r] + 1
                same.append((nrows + 63) // 64 % ns == 0)
            same = torch.tensor(same, device=dev)
            o_c0 = None
            for pre in (0, 1):
                o_c = torch.full_like(out, float("nan"))
                if 16 % ns == 0 and ops.sparse_mla_attn_cl(P(o_c), P(ql), P(lat_cache), P(sel), P(ts), P(ps), P(bt),
                                                            max_blocks, T, H, 1.0 / 16, S(), ns, pre):
                    torch.cuda.synchronize()
                    ncl[0] += 1
                    ncl_tok[0] += int(same.sum().item())
                    ec = ((o_c.float() - out.float()).norm() / out.float().norm()).item()
                    if not torch.equal(o_c[same], o_s[same]) or ec > 1e-2 or \
                            (o_c0 is not None and not torch.equal(o_c, o_c0)):
                        d = (o_c[same].float() - o_s[same].float()).abs().max().item() if same.any() else 0.0
                        print(f"cluster split-KV mismatch nsplit={ns} T={T} pre={pre}: max |diff| (alike tokens) "
                              f"{d:.3e}, rel vs unsplit {ec:.3e}")
                        ok = False
                    o_c0 = o_c
            # CLW (the FA cluster form with a receive area of two heads per CTA, each split nrows / nsplit rows as a
            # partial first tile + full tiles) at any split count: the same math in another fp32 order (the online
            # softmax over other row groups): tolerance vs unsplit and per token vs the split form, finite, pre 0 / 1
            # bitwise
            ops.set_attn_clw(2)
            o_w0 = None
            for pre in (0, 1):
                o_w = torch.full_like(out, float("nan"))
                if ops.sparse_mla_attn_cl(P(o_w), P(ql), P(lat_cache), P(sel), P(ts), P(ps), P(bt),
                                          max_blocks, T, H, 1.0 / 16, S(), ns, pre):
                    torch.cuda.synchronize()
                    nclw[0] += 1
                    ew = ((o_w.float() - out.float()).norm() / out.float().norm()).item()
                    dw = ((o_w.float() - o_s.float()).abs().amax(dim=(1, 2)) /
                          o_s.float().abs().amax(dim=(1, 2)).clamp_min(1e-6)).max().item()
                    worst_clw[0] = max(worst_clw[0], ew)
                    worst_clw[1] = max(worst_clw[1], dw)
                    if ew > 1e-2 or dw > 2e-2 or not torch.isfinite(o_w).all() or \
                            (o_w0 is not None and not torch.equal(o_w, o_w0)):
                        print(f"CLW mismatch nsplit={ns} T={T} pre={pre}: rel vs unsplit {ew:.3e}, per-token max rel "
                              f"vs split {dw:.3e}, pre bitwise {o_w0 is None or torch.equal(o_w, o_w0)}")
                        ok = False
                    o_w0 = o_w
            ops.set_attn_clw(1)
            # the attention's forms vs the default (TMA row copies in both forms, FA scores in the cluster form):
            # bitwise (form 0: the cp.async forms; 1: TMA without FA)
            for form in (0, 1):
                ops.set_attn_tma(form)
                o_s1 = torch.empty_like(out)
                ops.sparse_mla_attn(P(o_s1), P(ql), P(lat_cache), P(sel), P(ts), P(ps), P(bt),
                                    max_blocks, T, H, 1.0 / 16, S(), ns, P(ws))
                o_c1 = torch.full_like(out, float("nan"))
                cl1 = ops.sparse_mla_attn_cl(P(o_c1), P(ql), P(lat_cache), P(sel), P(ts), P(ps), P(bt),
                                             max_blocks, T, H, 1.0 / 16, S(), ns, 1)
                torch.cuda.synchronize()
                ntma[0] += 1
                if not torch.equal(o_s1, o_s) or (cl1 and o_c0 is not None and not torch.equal(o_c1, o_c0)):
                    print(f"attention form {form} vs the default mismatch nsplit={ns} T={T}: split "
                          f"{torch.equal(o_s1, o_s)}, cluster {cl1 and o_c0 is not None and torch.equal(o_c1, o_c0)}")
                    ok = False
            ops.set_attn_tma(3)
            worst_tiled[0] = max(worst_tiled[0], e)
        # query-tiled kernels (mma.sync; tcgen05 with the union workspace): same outputs
        # (H = 16 -> 4 tokens per tile; 8 -> 8; 64 -> 1, the attention-DP case)
        for Ht in (H, 8, 64):
            qt = ops.sparse_mla_tile_tokens(Ht)
            tiles, t = [], 0
            for i, a, b in parts:
                for x in range(a, b, qt):
                    tiles.append((t + x - a, min(qt, b - x)))
                t += b - a
            tl = torch.tensor(tiles, device=dev, dtype=torch.int32)
            if Ht <= H:
                qh = ql[:, :Ht].contiguous()
            else:
                qh = (torch.randn(T, Ht, LAT, device=dev) * ql.float().std()).to(torch.bfloat16)
            o_ref = out if Ht == H else torch.empty(T, Ht, LAT, device=dev, dtype=torch.bfloat16)
            if Ht != H:
                ops.sparse_mla_attn(P(o_ref), P(qh), P(lat_cache), P(sel), P(ts), P(ps), P(bt),
                                    max_blocks, T, Ht, 1.0 / 16, S())
            ws = torch.empty(64 << 20, device=dev, dtype=torch.uint8)
            for name, extra in (("tiled", (0, 0, 0, 0)),
                                ("tcgen05", (T * Ht, lat_cache.shape[0], P(ws), ws.numel()))):
                o_t = torch.empty(T, Ht, LAT, device=dev, dtype=torch.bfloat16)
                ops.sparse_mla_attn_tiled(P(o_t), P(qh), P(lat_cache), P(sel), P(ts), P(ps), P(bt),
                                          max_blocks, P(tl), len(tiles), Ht, max_pools, 1.0 / 16,
                                          S(), *extra)
                torch.cuda.synchronize()
                e = ((o_t.float() - o_ref.float()).norm() / o_ref.float().norm()).item()
                emax = (o_t.float() - o_ref.float()).abs().max().item()
                if e > 1e-2 or emax > 0.05:
                    print(f"{name} attention mismatch H={Ht} T={T}: rel {e:.3e} max {emax:.3e}")
                    ok = False
                worst_tiled[0] = max(worst_tiled[0], e)
                if name == "tcgen05":
                    worst_umma[0] = max(worst_umma[0], e)
            # FlashMLA's kernel on the query tiles (64 / Ht tokens per CTA over the tile's pool union)
            wsu = torch.empty(64 << 20, device=dev, dtype=torch.uint8)
            o_u = torch.empty(T, Ht, LAT, device=dev, dtype=torch.bfloat16)
            oku = ops.sparse_mla_attn_fmla_tiled(P(o_u), P(qh), T * Ht, P(lat_cache), lat_cache.shape[0], P(sel),
                                                 P(ts), P(ps), P(bt), max_blocks, P(tl), len(tiles), Ht,
                                                 max_pools, 1.0 / 16, P(wsu), wsu.numel(), S())
            torch.cuda.synchronize()
            e = ((o_u.float() - o_ref.float()).norm() / o_ref.float().norm()).item()
            emax = (o_u.float() - o_ref.float()).abs().max().item()
            if not oku or e > 1e-2 or emax > 0.05:
                print(f"FlashMLA tiled attention mismatch H={Ht} T={T}: launched {oku} rel {e:.3e} max {emax:.3e}")
                ok = False
            worst_fmla[0] = max(worst_fmla[0], e)
            if Ht == 64:  # attention DP: FlashMLA's sparse prefill kernel (rows expanded per token)
                wsf = torch.empty(ops.sparse_mla_fmla_ws_bytes(T, Ht), device=dev, dtype=torch.uint8)
                o_f = torch.empty(T, Ht, LAT, device=dev, dtype=torch.bfloat16)
                okf = ops.sparse_mla_attn_fmla(P(o_f), P(qh), P(lat_cache), lat_cache.shape[0], P(sel),
                                               P(ts), P(ps), P(bt), max_blocks, T, Ht, 1.0 / 16, P(wsf),
                                               wsf.numel(), S())
                torch.cuda.synchronize()
                e = ((o_f.float() - o_ref.float()).norm() / o_ref.float().norm()).item()
                emax = (o_f.float() - o_ref.float()).abs().max().item()
                if not okf or e > 1e-2 or emax > 0.05:
                    print(f"FlashMLA attention mismatch H={Ht} T={T}: launched {okf} rel {e:.3e} max {emax:.3e}")
                    ok = False
                worst_fmla[0] = max(worst_fmla[0], e)
        torch.cuda.synchronize()
        # reference for a sample of tokens
        sample = list(range(0, T, max(1, T // 13))) + [T - 1]
        for r in sample:
            i, p = tok_seq[r], pos[r]
            s = seqs[i]
            vis = p + 1
            ncand = vis // KP
            if ncand > SEL:
                nsparse += 1
                pk = ref_pool_keys(s.kn, s.gate, ape, ncand)
                sc = torch.einsum("hd,pd->hp", s.q_idx[p].float(), pk) * IHD ** -0.5
                sc = (torch.relu(sc) * (s.w[p] * IH ** -0.5).unsqueeze(-1)).sum(0)
                ref_sel = set(torch.topk(sc, SEL).indices.tolist())
                got = set(sel[r].tolist())
                if ref_sel != got:
                    print(f"selection mismatch token {r} pos {p}: {len(ref_sel ^ got)} differ")
                    ok = False
                pools = torch.tensor(sorted(got), device=dev)
                rows = (pools.unsqueeze(-1) * KP + torch.arange(KP, device=dev)).flatten()
                rows = torch.cat([rows, torch.arange(ncand * KP, vis, device=dev)])
            else:
                rows = torch.arange(vis, device=dev)
            kv = s.latent[rows].float()
            logits = torch.einsum("hl,sl->hs", s.q_lat[p].float(), kv) / 16
            ref = torch.softmax(logits, -1) @ kv
            err = ((out[r].float() - ref).norm() / ref.norm()).item()
            worst = max(worst, err)
            if err > 2e-2:
                print(f"attn mismatch token {r} pos {p} rel {err:.3e}")
                ok = False
    print(f"cluster split-KV launches checked: {ncl[0]} (tokens bitwise vs the split form: {ncl_tok[0]})")
    print(f"attention form checks (bitwise vs the default form): {ntma[0]}")
    ok &= ncl[0] > 0
    print(f"CLW launches checked: {nclw[0]}, worst rel vs unsplit {worst_clw[0]:.3e}, worst per-token max rel "
          f"diff vs the split form {worst_clw[1]:.3e}")
    ok &= nclw[0] > 0
    print(f"sparse tokens checked: {nsparse}, worst attention rel err {worst:.3e}, "
          f"worst tiled vs untiled rel diff {worst_tiled[0]:.3e}, tcgen05 {worst_umma[0]:.3e}, "
          f"FlashMLA {worst_fmla[0]:.3e}")
    print("ALL OK" if ok else "FAILURES")


if __name__ == "__main__":
    main()
