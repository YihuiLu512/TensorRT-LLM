"""kpool scoring's PQ instance (GLM_KPOOL_PQ: the key tiles of pools complete before the step issued before the PDL wait,
the query tile by cp.async after it) vs the previous form, bitwise: decode-shaped tiles of 1-4 tokens per sequence (MTP
verification), 1-4 sequences on shuffled pages, positions whose newest pool completes in the step or not, contexts
around the 512-pool threshold and tile boundaries, and tiles of 6-8 tokens (the previous query path); scores of every
candidate pool and the selected sets.
Usage: test_kpool_pq.py   (GLM5_PKG_DIR selects a frozen package)"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.environ.get("GLM5_PKG_DIR")
sys.path.insert(0, os.path.join(PKG, "glm5_serve") if PKG else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402

ops = _glm5.ops
dev = "cuda"
BLK, IHD, KP, IH, SEL = 64, 128, 4, 32, 512
g = torch.Generator(device=dev).manual_seed(0)


def P(t):
    return t.data_ptr()


def S():
    return torch.cuda.current_stream().cuda_stream


n_pages, max_blocks = 8192, 1800  # (4 sequences of up to 110K tokens: 1720 pages each, disjoint page sets)
pool_cache = (torch.randn(n_pages * (BLK // KP), IHD, device=dev, generator=g) * 0.5).to(torch.bfloat16)
ok = True
ncase = 0
for nseq, ntok, ctxs in ((1, 4, (2051, 2052, 2053, 2054, 2560, 16383, 16384, 16385, 16386, 65537, 109999)),
                         (1, 1, (2055, 30001)), (1, 2, (40002,)), (1, 3, (50003,)),
                         (2, 4, (70000, 2100)), (3, 4, (110000, 5000, 20480)), (4, 4, (2048, 60000, 33333, 100001)),
                         (1, 8, (30005, 2050)), (2, 8, (90003, 4000)), (2, 6, (12345, 54321))):
    for rot in range(2):
        T = nseq * ntok
        perm = torch.randperm(n_pages, generator=torch.Generator().manual_seed(17 + rot + nseq)).tolist()
        span = n_pages // nseq
        bt = torch.zeros(nseq, max_blocks, device=dev, dtype=torch.int32)
        tok_seq, pos, tiles = [], [], []
        maxpos = 0
        for i in range(nseq):
            ctx = ctxs[(i + rot) % len(ctxs)]
            npg = (ctx + ntok + BLK - 1) // BLK
            assert npg <= min(max_blocks, span)
            bt[i, :npg] = torch.tensor(perm[i * span:i * span + npg], dtype=torch.int32)
            tiles.append((len(pos), ntok))
            for k in range(ntok):
                tok_seq.append(i)
                pos.append(ctx + k - 1)
            maxpos = max(maxpos, ctx + ntok)
        max_pools = maxpos // KP + 8
        ts = torch.tensor(tok_seq, device=dev, dtype=torch.int32)
        ps = torch.tensor(pos, device=dev, dtype=torch.int32)
        tl = torch.tensor(tiles, device=dev, dtype=torch.int32)
        qi = (torch.randn(T + 8, IH, IHD, device=dev, generator=g) * 0.5).to(torch.bfloat16)
        kgw = torch.randn(T + 8, 288, device=dev, generator=g) * 2
        res = {}
        for pq in (0, 1):
            ops.set_kpool_pq(pq)
            sel = torch.full((T, SEL), -1, device=dev, dtype=torch.int32)
            sc = torch.full((T, max_pools), -7.0, device=dev)
            ops.kpool_select(P(sel), P(sc), P(qi), P(kgw) + 2 * IHD * 4, 288, P(pool_cache), P(ts), P(ps), P(bt),
                             max_blocks, T, max_pools, IH, S(), P(tl), len(tiles), qi.numel() // IHD,
                             pool_cache.numel() // IHD, 1)
            torch.cuda.synchronize()
            res[pq] = (sc, sel)
        bad = []
        for r in range(T):
            nc = (pos[r] + 1) // KP
            if nc <= SEL:
                continue
            a, b = res[0][0][r, :nc], res[1][0][r, :nc]
            if not torch.equal(a, b):
                bad.append(f"token {r} scores ({int((a != b).sum())} of {nc} differ)")
            if not torch.equal(res[0][1][r].sort().values, res[1][1][r].sort().values):
                bad.append(f"token {r} selection")
        ncase += 1
        ok &= not bad
        print(f"PQ {nseq} seq x {ntok} tok, ctx {[ctxs[(i + rot) % len(ctxs)] for i in range(nseq)]}: "
              f"{'BITWISE' if not bad else 'DIFFERENT: ' + '; '.join(bad[:4])}")
ops.set_kpool_pq(1)
print(f"{ncase} cases: {'ALL OK' if ok else 'FAILED'}")
sys.exit(0 if ok else 1)
