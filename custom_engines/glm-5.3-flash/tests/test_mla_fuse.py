"""Fused MLA decode kernels against the separate ones, bitwise: mla_qkv_norm (q / latent rmsnorm + the
FP8 1x128 quantization of q) vs rmsnorm x2 + quant_fp8_1x128, and mla_cache_update vs mla_append +
kpool_update + kg_ring_store (latent cache, pool keys, rings) for decode steps of 1-8 sequences x 1-4
tokens at positions that complete pools from ring entries and from the step's own tokens; also the early
form (the cache update's indexer part only, then mla_qkv_norm writing the latent rows into the cache).
Usage: test_mla_fuse.py   (GLM5_PKG_DIR selects a frozen package)"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.environ.get("GLM5_PKG_DIR")
sys.path.insert(0, os.path.join(PKG, "glm5_serve") if PKG else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402

ops = _glm5.ops
dev = "cuda"
st = torch.cuda.current_stream().cuda_stream
g = torch.Generator(device=dev).manual_seed(0)
ok = True


def P(t):
    return t.data_ptr()


# ---- mla_qkv_norm
Dq, Dkv, eps = 1536, 512, 1e-6
for T in (1, 2, 4, 8, 16):
    x = (torch.randn(T, Dq + Dkv, device=dev, generator=g) * 3).to(torch.bfloat16)
    wq = (1 + 0.1 * torch.randn(Dq, device=dev, generator=g)).to(torch.bfloat16)
    wkv = (1 + 0.1 * torch.randn(Dkv, device=dev, generator=g)).to(torch.bfloat16)
    out = {}
    for mode in ("sep", "fused"):
        q = torch.empty(T, Dq, dtype=torch.bfloat16, device=dev)
        kv = torch.empty(T, Dkv, dtype=torch.bfloat16, device=dev)
        qq = torch.empty(T, Dq, dtype=torch.uint8, device=dev)
        qs = torch.empty(T, Dq // 128, device=dev)
        if mode == "sep":
            ops.rmsnorm(P(q), Dq, P(x), Dq + Dkv, P(wq), T, Dq, eps, st)
            ops.rmsnorm(P(kv), Dkv, P(x) + Dq * 2, Dq + Dkv, P(wkv), T, Dkv, eps, st)
            ops.quant_fp8_1x128(P(qq), P(qs), P(q), Dq, T, Dq, False, st)
        else:
            ops.mla_qkv_norm(P(q), Dq, P(qq), P(qs), P(kv), Dkv, P(x), Dq + Dkv, P(wq), P(wkv), T, Dq,
                             Dkv, eps, st)
        out[mode] = (q, kv, qq, qs)
    same = all(torch.equal(a, b) for a, b in zip(out["sep"], out["fused"]))
    ok &= same
    print(f"mla_qkv_norm T={T}: {'identical' if same else 'DIFFERENT'}")

# ---- mla_cache_update
kMlaBlock, kLatent, kIdx, kKgRow, kRing, kPoolsPerPage = 64, 512, 128, 256, 16, 16
pages, maxb = 256, 24  # positions up to ~1100: block index <= 17
for (nseq, tps, base) in ((1, 4, 1000), (1, 4, 1002), (1, 1, 1003), (1, 2, 1001), (2, 4, 997), (4, 4, 130),
                          (4, 1, 131), (3, 3, 66), (1, 4, 3), (5, 4, 997), (6, 4, 66), (8, 4, 1000),
                          (8, 4, 131), (8, 3, 1001), (8, 1, 1003), (7, 4, 2)):
    T = nseq * tps
    seqs, poss = [], []
    for b in range(nseq):
        for i in range(tps):
            seqs.append(b)
            poss.append(base + 13 * b + i)
    ts = torch.tensor(seqs, dtype=torch.int32, device=dev)
    pos = torch.tensor(poss, dtype=torch.int32, device=dev)
    bt = torch.randperm(pages, generator=torch.Generator().manual_seed(T + base))[: nseq * maxb]
    bt = bt.reshape(nseq, maxb).to(torch.int32).to(dev)
    # the latent rows: the norms' output of a random [q | kv] projection (early: the norms write them
    # into the cache themselves, the cache update does the indexer's part only)
    xqkv = (torch.randn(T, Dq + Dkv, device=dev, generator=g) * 3).to(torch.bfloat16)
    wq = (1 + 0.1 * torch.randn(Dq, device=dev, generator=g)).to(torch.bfloat16)
    wkv = (1 + 0.1 * torch.randn(Dkv, device=dev, generator=g)).to(torch.bfloat16)
    qn = torch.empty(T, Dq, dtype=torch.bfloat16, device=dev)
    lat = torch.empty(T, kLatent, dtype=torch.bfloat16, device=dev)
    ops.mla_qkv_norm(P(qn), Dq, 0, 0, P(lat), Dkv, P(xqkv), Dq + Dkv, P(wq), P(wkv), T, Dq, Dkv, eps, st)
    ld = 2 * kIdx + 32
    kgw = torch.randn(T, ld, device=dev, generator=g) * 2
    knw = (1 + 0.1 * torch.randn(kIdx, device=dev, generator=g)).to(torch.bfloat16)
    knb = (0.1 * torch.randn(kIdx, device=dev, generator=g)).to(torch.bfloat16)
    ape = (0.1 * torch.randn(4 * kIdx, device=dev, generator=g)).to(torch.bfloat16)
    lc0 = torch.randn(pages * kMlaBlock, kLatent, device=dev, generator=g).to(torch.bfloat16)
    pc0 = torch.randn(pages * kPoolsPerPage, kIdx, device=dev, generator=g).to(torch.bfloat16)
    ring0 = torch.randn(nseq * kRing, kKgRow, device=dev, generator=g).to(torch.bfloat16)
    res = {}
    modes = ("sep", "fused", "fused_pre", "early", "early_pre")
    for mode in modes:
        lc, pc, ring = lc0.clone(), pc0.clone(), ring0.clone()
        kgs = torch.empty(T, kKgRow, dtype=torch.bfloat16, device=dev)
        if mode == "sep":
            ops.mla_append(P(lc), P(kgs), P(lat), P(kgw), ld, P(knw), P(knb), P(ts), P(pos), P(bt), maxb, T, st)
            ops.kpool_update(P(pc), P(ring), P(kgs), P(ape), P(ts), P(pos), P(bt), maxb, T, st)
            ops.kg_ring_store(P(ring), P(kgs), P(ts), P(pos), P(bt), maxb, T, st)
        elif mode.startswith("early"):  # indexer part first, then the norms into the cache
            pre = int(mode == "early_pre")
            assert ops.mla_cache_update(P(lc), P(pc), P(ring), 0, P(kgw), ld, P(knw), P(knb), P(ape),
                                        P(ts), P(pos), P(bt), maxb, T, st, pre)
            q2 = torch.empty(T, Dq, dtype=torch.bfloat16, device=dev)
            ops.mla_qkv_norm(P(q2), Dq, 0, 0, 0, Dkv, P(xqkv), Dq + Dkv, P(wq), P(wkv), T, Dq, Dkv, eps, st,
                             P(lc), P(ts), P(pos), P(bt), maxb, pre)
            torch.cuda.synchronize()
            if not torch.equal(q2, qn):
                print(f"  {mode}: q norms DIFFERENT")
                ok = False
        else:  # (fused_pre: metadata and ring rows read before the PDL wait)
            assert ops.mla_cache_update(P(lc), P(pc), P(ring), P(lat), P(kgw), ld, P(knw), P(knb), P(ape),
                                        P(ts), P(pos), P(bt), maxb, T, st, int(mode == "fused_pre"))
        res[mode] = (lc, pc, ring)
    torch.cuda.synchronize()
    names = ("latent cache", "pool keys", "rings")
    diffs = []
    for m in modes[1:]:
        diffs += [f"{n} ({m})" for n, a, b in zip(names, res["sep"], res[m]) if not torch.equal(a, b)]
    changed = [n for n, a, b in zip(names, res["sep"], (lc0, pc0, ring0)) if not torch.equal(a, b)]
    ok &= not diffs
    print(f"mla_cache_update {nseq} seq x {tps} tokens from {base}: "
          f"{'identical' if not diffs else 'DIFFERENT ' + str(diffs)} (written: {changed})")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
