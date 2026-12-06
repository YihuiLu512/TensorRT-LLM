"""Decode top-k of long rows (kpool_topk at decode token counts, the range select's LONG instance, GLM_TOPK_LONG): rows of
32,768 < n <= 131,072 pools by the range select with up to 16 keys per thread (set_topk_long(1)) vs the radix select
(set_topk_long(0), g2's instance) and torch.topk: set equality up to ties at the 512th value, over random and adversarial
rows of 30K-250K pools (n just above 32,768 / 65,536 / 131,072, ties at the 512th key, constant rows, +-inf, tiny and
negative values, an outlier, a hot block of neighbouring pools, a smooth row, crowded boundary keys in one CTA: the radix
select inside the LONG instance), at T = 1 / 4 / 12 (the range kernel), with a serving-sized score stride (max_seq_len
996595: 249,149). Both instances must also select the same pools whenever the 512th value is not tied.
Usage: test_topk_long.py [--quick]"""
import os, sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.environ["GLM5_PKG_DIR"], "glm5_serve") if os.environ.get("GLM5_PKG_DIR")
                else os.path.join(ROOT, "python", "glm5_serve"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import _glm5  # noqa: E402
from test_ops import P, S  # noqa: E402
ops = _glm5.ops
dev = "cuda"
SEL = 512
STRIDE = 996595 // 4 + 1
quick = "--quick" in sys.argv
g = torch.Generator(device="cpu").manual_seed(0)


def run(rows, long_on):
    T = len(rows)
    n = [r.numel() for r in rows]
    stride = max(STRIDE, max(n) + 8)
    sc = torch.full((T, stride), float("nan"), device=dev)
    for i, r in enumerate(rows):
        sc[i, :r.numel()] = r.to(dev)
    pos = torch.tensor([4 * x + 1 for x in n], device=dev, dtype=torch.int32)  # (pos + 1) / 4 = n
    ts = torch.zeros(T, device=dev, dtype=torch.int32)
    sel = torch.full((T, SEL), -1, device=dev, dtype=torch.int32)
    ops.set_topk_long(1 if long_on else 0)
    ops.kpool_topk(P(sel), P(sc), P(ts), P(pos), T, stride, S())
    torch.cuda.synchronize()
    return sc, sel


def check_rows(sc, sel, n):
    """per row: 0 ok, 1 bad (vs torch.topk up to ties at the 512th value); and whether the 512th value is tied"""
    res = []
    for t in range(len(n)):
        row = sc[t, :n[t]]
        got = sel[t].long()
        if (got < 0).any() or (got >= n[t]).any() or got.unique().numel() != SEL:
            res.append((1, False))
            continue
        thr = torch.topk(row, SEL).values[-1]
        gv = row[got]
        bad = bool((gv < thr).any() or (gv > thr).sum() != (row > thr).sum())
        tied = int((row == thr).sum()) > int((gv == thr).sum())
        res.append((int(bad), tied))
    return res


def check(rows, label):
    n = [r.numel() for r in rows]
    sc1, s1 = run(rows, True)
    sc0, s0 = run(rows, False)
    r1, r0 = check_rows(sc1, s1, n), check_rows(sc0, s0, n)
    bad1 = sum(b for b, _ in r1)
    bad0 = sum(b for b, _ in r0)
    diff = 0  # untied rows whose sets differ between the instances
    for t in range(len(n)):
        if n[t] > SEL and not r1[t][1] and not r0[t][1]:
            a = torch.sort(s1[t]).values
            b = torch.sort(s0[t]).values
            diff += int(not torch.equal(a, b))
    print(f"{label:44s} T={len(rows):2d} n={min(n)}..{max(n)}: LONG {bad1} bad, radix {bad0} bad, {diff} untied rows differ")
    return bad1 + bad0 + diff


def randn(n, scale=1.0, shift=0.0):
    return torch.randn(n, generator=g) * scale + shift


tot = 0
lengths = [32769, 33000, 40000, 65535, 65536, 65537, 97500, 131071, 131072, 131073, 180000, 250000]
Ts = (1, 4) if quick else (1, 4, 12)
for T in Ts:
    for n in lengths:  # (a decode step's rows: consecutive positions, n and n + 1)
        tot += check([randn(n + j % 2, 30) for j in range(T)], "normal * 30")
    if T == 12:  # (three sequences: rows on both sides of the edges)
        tot += check([randn(n, 30) for n in (30000, 32768, 32769, 40000, 65536, 65537, 97500, 131072, 131073, 27521,
                                              180000, 600)], "mixed lengths")
    for n in (32769, 40000, 65537, 97500, 131072):
        tot += check([torch.exp(randn(n, 2.0)) for _ in range(T)], "lognormal (heavy tail)")
        tot += check([randn(n) - 100 for _ in range(T)], "all negative")
        tot += check([torch.full((n,), 1.5) for _ in range(T)], "constant rows (all ties)")
        r = randn(n); r[:5000] = 7.0; r[5000:5100] = 8.0
        tot += check([r.clone() for _ in range(T)], "5000 ties at the boundary")
        r = randn(n); v = torch.topk(r, SEL).values[-1].item(); r[torch.randperm(n, generator=g)[:7]] = v
        tot += check([r.clone() for _ in range(T)], "a few ties at the 512th value")
        tot += check([randn(n) * 1e-30 for _ in range(T)], "tiny values")
        r = randn(n); r[17] = float("inf"); r[100] = -float("inf"); r[n - 1] = float("inf")
        tot += check([r.clone() for _ in range(T)], "with +-inf")
        tot += check([torch.randint(0, 3, (n,), generator=g).float() for _ in range(T)], "three values (heavy ties)")
        r = torch.rand(n, generator=g) * 1e-3; r[5] = 1e30
        tot += check([r.clone() for _ in range(T)], "one outlier, the rest tiny")
        r = randn(n); r[n // 3:n // 3 + 3000] += 6.0
        tot += check([r.clone() for _ in range(T)], "a hot block of 3000 pools")
        tot += check([torch.sin(torch.arange(n).float() / 700.0) * 5 + randn(n) * 0.01 for _ in range(T)], "smooth row")
        r = randn(n); r[0] = 1e4; r[1:64] += 50.0
        tot += check([r.clone() for _ in range(T)], "a sink + the first pools high")
        if quick:
            break


# boundary keys crowded in one CTA (chunk g -> CTA g % 8): m keys just above the 512th value in CTA 0's chunks; m = 20
# fits its 24 slots, 40 does not (-> the radix select inside the LONG instance)
def crowd(m, n):
    r = randn(n, 30)
    v = torch.topk(r, SEL).values[-1].item()
    idx = [p for gi in range(0, n // 32, 8) for p in range(32 * gi, 32 * gi + 32)][:m]
    for j, p in enumerate(idx):
        r[p] = v + 1e-3 * (j + 1)
    return r


for T in (1, 4):
    for n in (40000, 97500):
        for m in (20, 40):
            tot += check([crowd(m, n) for _ in range(T)], f"{m} boundary keys in one CTA")
print("ALL OK" if tot == 0 else f"FAILED: {tot} bad rows")
sys.exit(1 if tot else 0)
