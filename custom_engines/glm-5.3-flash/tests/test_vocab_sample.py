"""Vocab-parallel argmax keys and Gumbel-max sampling (argmax_keys with sampling params).

Checks: greedy keys give torch's argmax (lowest index among ties), also as the max over 4 vocab
shards; sampled tokens are identical whether the vocab is one shard or 4 (the noise is keyed by
the global index), and their frequencies match softmax(logits / T) (chi-square, several
temperatures).
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ops import P, S, ops  # noqa: E402

dev = "cuda"


def tokens_of(keys):
    return (0xFFFFFFFF - (keys & 0xFFFFFFFF)).to(torch.int64)


def keys_for(logits, shards, temps=None, seeds=None, steps=None):
    """Max over shards of the per-shard keys (as the cross-rank max all-reduce)."""
    rows, V = logits.shape
    Vl = V // shards
    best = None
    for r in range(shards):
        part = logits[:, r * Vl:(r + 1) * Vl].contiguous()
        k = torch.zeros(rows, device=dev, dtype=torch.int64)
        kw = {}
        if temps is not None:
            kw = dict(temps=temps, seeds=seeds, steps=steps)
        ops.argmax_keys(P(k), P(part), rows, Vl, r * Vl, S(), **kw)
        best = k if best is None else torch.where(_ukey(k) > _ukey(best), k, best)
    torch.cuda.synchronize()
    return best


def _ukey(k):
    # unsigned compare of int64-stored u64 keys: flip the sign bit
    return k ^ (-0x8000000000000000)


ok = True
torch.manual_seed(0)
V = 154880
# ---- greedy: torch argmax (ties to the lowest index), single shard and 4 shards
for rows in (1, 4, 37):
    lg = torch.randn(rows, V, device=dev)
    lg[0, 1000] = lg[0, 5000] = 100.0  # tie: index 1000 must win
    ref = lg.argmax(dim=1)
    for shards in (1, 4):
        t = tokens_of(keys_for(lg, shards))
        good = torch.equal(t, ref)
        ok &= good
        print(f"{'OK ' if good else 'BAD'} greedy rows={rows} shards={shards}")
# ---- sampling: the same tokens from 1 or 4 shards
rows = 64
lg = torch.randn(rows, V, device=dev) * 3
temps = [1.0] * rows
seeds = [1234 + i for i in range(rows)]
steps = [7 * i for i in range(rows)]
t1 = tokens_of(keys_for(lg, 1, temps, seeds, steps))
t4 = tokens_of(keys_for(lg, 4, temps, seeds, steps))
good = torch.equal(t1, t4)
ok &= good
print(f"{'OK ' if good else 'BAD'} sampled tokens identical over 1 / 4 shards")
# ---- sampling distribution: 32 live tokens (others at -1e4), many draws (steps)
for T in (1.0, 0.7, 1.5):
    n_live, Vs = 32, 4096
    base = torch.full((Vs,), -1e4, device=dev)
    live = torch.randperm(Vs, device=dev)[:n_live]
    base[live] = torch.randn(n_live, device=dev) * 1.5
    p = torch.softmax(base.double() / T, 0)
    draws = 0
    counts = torch.zeros(Vs, device=dev, dtype=torch.float64)
    R = 2048
    for rep in range(16):
        lgr = base.unsqueeze(0).expand(R, Vs).contiguous()
        t = tokens_of(keys_for(lgr, 4, [T] * R, [99 + rep] * R, list(range(rep * R, rep * R + R))))
        counts += torch.bincount(t, minlength=Vs).double()
        draws += R
    exp = p * draws
    m = exp > 5
    chi2 = (((counts - exp) ** 2) / exp.clamp_min(1e-12))[m].sum().item()
    dof = int(m.sum().item()) - 1
    # chi-square p < 1e-3 threshold: dof + 3.1 sqrt(2 dof) (normal approximation)
    lim = dof + 3.1 * math.sqrt(2 * dof)
    outside = counts[~m].sum().item()
    good = chi2 < lim and outside <= max(5, 3 * exp[~m].sum().item() + 3)
    ok &= good
    print(f"{'OK ' if good else 'BAD'} sampling T={T}: chi2 {chi2:.1f} (dof {dof}, limit {lim:.1f}), "
          f"draws {draws}")
print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
