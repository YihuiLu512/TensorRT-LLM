"""Edge cases of the indexer top-512 selection (kpool_topk: the launch_topk dispatch) against torch.topk:
equal scores, +-0, an outlier far above the rest (boundary below the row kernel's 32-octave window), integer
ties, negative rows, rows just above 512 pools and rows longer than the register capacity, at decode (cluster
form), mid and prefill token counts. Set equality up to ties at the 512th value.
Usage: test_topk_rows.py"""
import os, sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import _glm5  # noqa: E402
from test_ops import P, S  # noqa: E402
ops = _glm5.ops
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(0)


def rows_of(kind, T, n):
    if kind == "normal":
        return torch.randn(T, n, device=dev, generator=g) * 20 + 20
    if kind == "equal":
        return torch.full((T, n), 3.25, device=dev)
    if kind == "zeros":  # +0 / -0 and a few positives
        x = torch.zeros(T, n, device=dev)
        x[:, ::7] = -0.0
        x[:, ::97] = torch.rand(T, len(range(0, n, 97)), device=dev, generator=g)
        return x
    if kind == "outlier":  # one huge value, the rest tiny: the boundary is far below the window
        x = torch.rand(T, n, device=dev, generator=g) * 1e-12
        x[:, 5] = 1e30
        return x
    if kind == "ints":
        return torch.randint(0, 50, (T, n), device=dev, generator=g).float()
    if kind == "negative":
        return -torch.rand(T, n, device=dev, generator=g) * 100 - 1
    if kind == "expo":
        return torch.exp(torch.randn(T, n, device=dev, generator=g) * 8)
    raise ValueError(kind)


bad_total = 0
for T in (4, 12, 13, 64, 300):
    for n in (513, 700, 16384, 27648, 32768, 32775, 40000, 70000):
        for kind in ("normal", "equal", "zeros", "outlier", "ints", "negative", "expo"):
            if T == 300 and n > 32775 and kind not in ("normal", "ints"):
                continue
            stride = n + 9
            sc = torch.full((T, stride), float("nan"), device=dev)
            sc[:, :n] = rows_of(kind, T, n)
            pos = torch.full((T,), 4 * n + 1, device=dev, dtype=torch.int32)  # (pos + 1) // 4 = n
            ts = torch.zeros(T, device=dev, dtype=torch.int32)
            sel = torch.full((T, 512), -1, device=dev, dtype=torch.int32)
            ops.kpool_topk(P(sel), P(sc), P(ts), P(pos), T, stride, S())
            torch.cuda.synchronize()
            bad = 0
            for t in range(T):
                row = sc[t, :n]
                got = sel[t].long()
                if (got < 0).any() or (got >= n).any() or got.unique().numel() != 512:
                    bad += 1
                    continue
                thr = torch.topk(row, 512).values[-1]
                gv = row[got]
                if (gv < thr).any() or (gv > thr).sum() != (row > thr).sum():
                    bad += 1
            if bad:
                print(f"FAIL T={T} n={n} {kind}: {bad} rows")
            bad_total += bad
print("ALL OK" if bad_total == 0 else f"FAILED rows: {bad_total}")
