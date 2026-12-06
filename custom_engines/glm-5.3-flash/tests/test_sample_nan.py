"""The full sampler (k::sample, head mode 2: rows with top-p / top-k / min-p or logprobs) on rows with NaN logits.

A row whose logits are all NaN used to come out as token 0x7fffffff (the argmax's initial index: no comparison with a NaN
succeeds), which MTP pass 1 then used as an embedding row (an illegal memory access 16 TB past the table; the top-p crash
of 2026-10-22). Checks, over 4 vocab shards of 38720: every token is a vocabulary index; an all-NaN row gives token 0 (as
the vocabulary-parallel argmax keys do) at greedy, temperature 1 / top-p 0.95 and temperature 1 / top-p 1; a row with
some NaN logits gives the argmax of the others when greedy and a token among the others when sampled; NaN-free rows give
torch's argmax when greedy, and the same tokens on a second call (deterministic) when sampled. Then the
vocabulary-parallel argmax keys (k::argmax_keys: greedy / temperature rows and the MTP drafts whenever the fused head
does not run), greedy and Gumbel-max: an all-NaN row gives token 0 (it gave 0x7fffffff the same way), a row whose first
two shards are all NaN a token of the others, NaN-free rows their argmax as before.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ops import P, S, ops  # noqa: E402

dev = "cuda"
torch.manual_seed(0)
SH, VL = 4, 38720
V = SH * VL


def sample(lg, temps, top_ps, seeds, steps):
    """lg [B, V] -> tokens [B] through k::sample over SH shards ([SH][B][VL] layout)."""
    B = lg.shape[0]
    shards = lg.view(B, SH, VL).transpose(0, 1).contiguous()
    tok = torch.full((B,), -7, device=dev, dtype=torch.int32)
    ops.sample(P(tok), P(shards), SH, VL, B, temps, top_ps, seeds, steps, S())
    torch.cuda.synchronize()
    return tok.long()


ok = True
nan = float("nan")
lg = torch.randn(12, V, device=dev) * 3
lg[0:3] = nan  # all-NaN rows: greedy, top-p 0.95, top-p 1
part = torch.rand(V, device=dev) < 0.5
lg[3:6][:, part] = nan  # half NaN: greedy, top-p 0.95, top-p 1
lg[6, 1000] = lg[6, 5000] = 100.0  # tie: the lowest index
temps = [0.0, 1.0, 1.0] * 4
top_ps = [1.0, 0.95, 1.0] * 4
seeds = [1234 + i for i in range(12)]
steps = [7 * i for i in range(12)]
t = sample(lg, temps, top_ps, seeds, steps)
t2 = sample(lg, temps, top_ps, seeds, steps)
valid = bool(((t >= 0) & (t < V)).all())
ok &= valid
print(f"{'OK ' if valid else 'BAD'} every token a vocabulary index: {t.tolist()}")
good = t[0:3].tolist() == [0, 0, 0]
ok &= good
print(f"{'OK ' if good else 'BAD'} all-NaN rows (greedy, top-p 0.95, top-p 1) -> token 0: {t[0:3].tolist()}")
fin = lg[3].clone()
fin[part] = -float("inf")
good = int(t[3]) == int(fin.argmax())
ok &= good
print(f"{'OK ' if good else 'BAD'} half-NaN greedy row -> argmax of the finite logits ({int(t[3])} vs {int(fin.argmax())})")
good = all(0 <= int(t[i]) < V and not bool(part[int(t[i])]) for i in (4, 5))
ok &= good
print(f"{'OK ' if good else 'BAD'} half-NaN sampled rows -> finite-logit tokens: {t[4:6].tolist()}")
ref = lg[6:].argmax(dim=1)
good = int(t[6]) == 1000 and int(t[9]) == int(ref[3])
ok &= good
print(f"{'OK ' if good else 'BAD'} NaN-free greedy rows -> torch argmax ({int(t[6])}, {int(t[9])} vs {int(ref[3])})")
good = torch.equal(t, t2)
ok &= good
print(f"{'OK ' if good else 'BAD'} deterministic: the same tokens on a second call")


def keys_tokens(lg, temps=None):
    """lg [B, V] -> tokens [B] through k::argmax_keys per shard and the max over the shards (the cross-rank max)."""
    B = lg.shape[0]
    best = None
    for r in range(SH):
        part = lg[:, r * VL:(r + 1) * VL].contiguous()
        k = torch.zeros(B, device=dev, dtype=torch.int64)
        kw = {} if temps is None else dict(temps=temps, seeds=[99 + i for i in range(B)],
                                           steps=[3 * i for i in range(B)])
        ops.argmax_keys(P(k), P(part), B, VL, r * VL, S(), **kw)
        flip = -0x8000000000000000  # (unsigned compare of the int64-stored u64 keys)
        best = k if best is None else torch.where((k ^ flip) > (best ^ flip), k, best)
    torch.cuda.synchronize()
    return (0xFFFFFFFF - (best & 0xFFFFFFFF)).to(torch.int64)


lk = torch.randn(4, V, device=dev) * 3
lk[0] = nan  # every shard all NaN
lk[1, :2 * VL] = nan  # shards 0 and 1 all NaN
lk[3, 77] = 100.0
for mode, kt in (("greedy", None), ("temperature 1", [1.0] * 4)):
    tk = keys_tokens(lk, kt)
    good = bool(((tk >= 0) & (tk < V)).all()) and int(tk[0]) == 0 and 2 * VL <= int(tk[1]) < V
    if kt is None:
        fin = lk[1].clone()
        fin[:2 * VL] = -float("inf")
        good &= int(tk[1]) == int(fin.argmax()) and int(tk[2]) == int(lk[2].argmax()) and int(tk[3]) == 77
    ok &= good
    print(f"{'OK ' if good else 'BAD'} argmax_keys {mode}: all-NaN row -> 0, all-NaN shards -> a token of the others, "
          f"NaN-free rows as before: {tk.tolist()}")
print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
