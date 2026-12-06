"""Decode top-k (kpool_topk) edge cases: the selected set vs torch.topk (up to ties at the 512th value) for short
rows (lb = 0), rows beyond 32768 pools (cluster-select fallback), crowded boundary bins (ties, constant rows),
negative rows, +-inf and tiny values, at T = 1 / 4 / 12 (the range select) and 16+ (the register select).
Usage: test_topk_edge.py"""
import os, sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import _glm5
from test_ops import P, S
ops = _glm5.ops
dev = "cuda"
SEL = 512
torch.manual_seed(0)
def check(rows, label):
    T = len(rows)
    n = [r.numel() for r in rows]
    stride = max(n) + 8
    sc = torch.full((T, stride), float("nan"), device=dev)
    for i, r in enumerate(rows):
        sc[i, :r.numel()] = r.to(dev)
    pos = torch.tensor([4 * x + 1 for x in n], device=dev, dtype=torch.int32)  # (pos + 1) / 4 = n
    ts = torch.zeros(T, device=dev, dtype=torch.int32)
    sel = torch.full((T, SEL), -1, device=dev, dtype=torch.int32)
    ops.kpool_topk(P(sel), P(sc), P(ts), P(pos), T, stride, S())
    torch.cuda.synchronize()
    bad = 0
    for t in range(T):
        row = sc[t, :n[t]]
        if n[t] <= SEL:
            continue
        ref = torch.topk(row, SEL)
        got = sel[t].long()
        if (got < 0).any() or (got >= n[t]).any() or got.unique().numel() != SEL:
            bad += 1
            continue
        thr = ref.values[-1]
        gv = row[got]
        if (gv < thr).any() or (gv > thr).sum() != (ref.values > thr).sum():
            bad += 1
    print(f"{label:40s} T={T:2d}: {bad} bad")
    return bad
tot = 0
for T in (1, 4, 12, 16):
    tot += check([torch.randn(n) * 30 for n in ([513, 777, 2047, 4096, 8191, 8193, 12000, 27521, 32767, 32768, 32769, 50000] * 2)[:T]], "mixed lengths (normal * 30)")
    tot += check([torch.randn(n) - 100 for n in ([27521, 600, 40000, 9000] * 3)[:T]], "all negative")
    tot += check([torch.full((27521,), 1.5) for _ in range(T)], "constant rows (all ties)")
    r = torch.randn(27521); r[:5000] = 7.0; r[5000:5100] = 8.0
    tot += check([r.clone() for _ in range(T)], "5000 ties at the boundary")
    r2 = torch.randn(30000) * 1e-30
    tot += check([r2.clone() for _ in range(T)], "tiny values")
    r3 = torch.randn(30000); r3[17] = float("inf"); r3[100] = -float("inf")
    tot += check([r3.clone() for _ in range(T)], "with +-inf")
    r4 = torch.randint(0, 3, (27521,)).float()
    tot += check([r4.clone() for _ in range(T)], "three values (heavy ties)")
# boundary keys crowded in one CTA of the range select's cluster (pools are dealt in chunks of 32: chunk g -> CTA
# g % 8): m keys just above the 512th value in CTA 0's chunks (m = 20: stored by slot; 40: beyond its 24 slots ->
# the radix select), and a smooth row (neighbouring pools alike)
def crowd(m, n=27521):
    r = torch.randn(n) * 30
    v = torch.topk(r, SEL).values[-1].item()
    idx = [p for g in range(0, n // 32, 8) for p in range(32 * g, 32 * g + 32)][:m]
    for j, p in enumerate(idx):
        r[p] = v + 1e-3 * (j + 1)
    return r
for T in (1, 4):
    for m in (20, 40):
        tot += check([crowd(m) for _ in range(T)], f"{m} boundary keys in one CTA")
    tot += check([torch.sin(torch.arange(27521).float() / 700.0) * 5 + torch.randn(27521) * 0.01 for _ in range(T)],
                 "smooth row")
print("ALL OK" if tot == 0 else f"FAILED: {tot} bad rows")
sys.exit(1 if tot else 0)
