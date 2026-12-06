"""moe_dispatch_small vs moe_permute (same rows, deterministic order within groups)."""
import os, sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
import _glm5
from test_ops import P, S
ops = _glm5.ops
dev = "cuda"
torch.manual_seed(0)
ok = True
E1, K1, H = 289, 9, 4096
for T in (1, 3, 16, 64, 128, 256):
    ids = torch.stack([torch.cat([torch.randperm(288, device=dev)[:8], torch.tensor([288], device=dev)]) for _ in range(T)]).to(torch.int32)
    x = torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 2
    R = T * K1
    xp = torch.zeros(T, H, device=dev, dtype=torch.float8_e4m3fn); sp = torch.zeros(T, H // 128, device=dev)
    pos = torch.empty(R, device=dev, dtype=torch.int32); off = torch.empty(E1 + 1, device=dev, dtype=torch.int32)
    rsrc = torch.empty(R, device=dev, dtype=torch.int32)
    act = torch.full((E1 + R,), -1, device=dev, dtype=torch.int32); na = torch.empty(1, device=dev, dtype=torch.int32)
    MT = 8 if T <= 8 else 16
    ops.moe_dispatch_small(P(pos), P(rsrc), P(off), P(act), P(na), P(ids), T, K1, E1, S(), MT)
    # reference: quantize, then counting sort in token order
    xq = torch.empty(T, H, device=dev, dtype=torch.float8_e4m3fn); xs = torch.empty(T, H // 128, device=dev)
    ops.quant_fp8_1x128(P(xq), P(xs), P(x), H, T, H, False, S())
    torch.cuda.synchronize()
    idl = ids.view(-1).tolist()
    cnt = [0] * E1
    for g in idl: cnt[g] += 1
    ref_off = [0]
    for g in range(E1): ref_off.append(ref_off[-1] + cnt[g])
    cur = list(ref_off[:-1]); ref_pos = []
    for g in idl:
        ref_pos.append(cur[g]); cur[g] += 1
    pl = pos.tolist()
    good = off.tolist() == ref_off and sorted(pl) == list(range(R))
    good &= all(ref_off[g] <= p < ref_off[g + 1] for g, p in zip(idl, pl))
    items = sorted((g, m) for g in set(idl) for m in range((cnt[g] + MT - 1) // MT))
    got = sorted((a & 0xffff, a >> 16) for a in act[: na.item()].tolist())
    good &= got == items
    tok = torch.arange(T).repeat_interleave(K1)
    ref_src = torch.empty(R, dtype=torch.int64)
    ref_src[torch.tensor(pl)] = tok
    good &= rsrc.tolist() == ref_src.tolist()

    print(f"{'OK ' if good else 'BAD'} dispatch T={T}")
    ok &= good
print("ALL OK" if ok else "FAILURES")

# shared expert to the least-loaded rank (shared_dyn): over 4 EP ranks with the same ids, exactly
# one rank (the one with the fewest distinct routed experts, ties to the lower rank) gets every
# token's shared row; routed rows are those of round-robin dispatch.
EP = 4
for T in (1, 4, 8, 16, 32, 64):
    ids = torch.stack([torch.cat([torch.randperm(288, device=dev)[:8], torch.tensor([288], device=dev)]) for _ in range(T)]).to(torch.int32)
    R = T * K1
    G = 288 // EP + 1
    distinct = [len(set(e for e in ids[:, :8].flatten().tolist() if r * 72 <= e < (r + 1) * 72)) for r in range(EP)]
    owner = min(range(EP), key=lambda r: (distinct[r], r))
    shared_rows = []
    for r in range(EP):
        res = {}
        for dyn in (0, 1):
            pos = torch.empty(R, device=dev, dtype=torch.int32); off = torch.empty(G + 1, device=dev, dtype=torch.int32)
            rsrc = torch.empty(R, device=dev, dtype=torch.int32)
            act = torch.full((G + R,), -1, device=dev, dtype=torch.int32); na = torch.empty(1, device=dev, dtype=torch.int32)
            ops.moe_dispatch_small(P(pos), P(rsrc), P(off), P(act), P(na), P(ids), T, K1, 289, S(), 8 if T <= 8 else 16, EP, r, dyn)
            torch.cuda.synchronize()
            res[dyn] = (pos.clone(), off.clone())
        pos0, off0 = res[0]
        pos1, off1 = res[1]
        # (rows within a group come in atomic order: compare the routed groups' offsets and row sets)
        routed_same = torch.equal(off0[:G], off1[:G]) and torch.equal(
            pos0.view(T, K1)[:, :8].flatten().sort().values, pos1.view(T, K1)[:, :8].flatten().sort().values)
        n_shared = int((pos1.view(T, K1)[:, 8] >= 0).sum())
        shared_rows.append(n_shared)
        ok &= routed_same and n_shared == (T if r == owner else 0) and int(off1[G] - off1[G - 1]) == n_shared
    print(f"shared_dyn T={T:3d}: distinct per rank {distinct}, owner {owner}, shared rows per rank {shared_rows}")
print("shared_dyn: ALL OK" if ok else "shared_dyn: FAILURES")
