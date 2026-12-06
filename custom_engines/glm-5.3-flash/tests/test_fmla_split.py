"""Decode attention split-KV over query tiles (sparse_mla_attn_fmla_split: FlashMLA's union kernel over
sparse_mla_union_dec's pool unions) vs sparse_mla_attn.

B sequences of 4 tokens (MTP 3 verification) on shuffled cache pages: short contexts (the dense
prefix) and long ones (512 selected pools per token, overlapping like real ones, plus the tail pool),
1 .. 16 splits, splits left without KV tiles included.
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
torch.manual_seed(0)
BLK, LAT, KP, H, SEL = 64, 512, 4, 16, 512


def case(B, lens, nsplit, overlap):
    max_seq = max(lens) + 64
    ppseq = (max_seq + BLK - 1) // BLK
    npages = B * ppseq + 1
    perm = torch.randperm(npages - 1, device=dev, dtype=torch.int32) + 1
    bt = perm[: B * ppseq].view(B, ppseq).contiguous()
    T = 4 * B
    ts = torch.tensor([b for b in range(B) for _ in range(4)], device=dev, dtype=torch.int32)
    pos = torch.tensor([lens[b] - 4 + j for b in range(B) for j in range(4)], device=dev,
                       dtype=torch.int32)
    lc = (torch.randn(npages * BLK, LAT, device=dev) * 0.5).to(torch.bfloat16)
    q = (torch.randn(T, H, LAT, device=dev) * 0.05).to(torch.bfloat16)
    sel = torch.full((T, SEL), -1, device=dev, dtype=torch.int32)
    for b in range(B):
        nc = (lens[b] - 4 + 1) // KP  # complete pools of the first token
        if (lens[b] + 0) // KP <= SEL:
            continue  # dense prefix
        # the 4 tokens pick from a shared candidate set (real verify groups: union ~46% of 4 x 512)
        cand = torch.randperm(nc, device=dev)[: min(nc, overlap)]
        for j in range(4):
            sel[4 * b + j] = cand[torch.randperm(cand.numel(), device=dev)[:SEL]].to(torch.int32)
    tiles = torch.tensor([(4 * b, 4) for b in range(B)], device=dev, dtype=torch.int32)
    max_pools = max_seq // KP + 8
    scale = 1.0 / 13.86
    ref = torch.empty(T, H, LAT, device=dev, dtype=torch.bfloat16)
    ops.sparse_mla_attn(P(ref), P(q), P(lc), P(sel), P(ts), P(pos), P(bt), ppseq, T, H, scale, S())
    ws = torch.empty(B * 32768, device=dev, dtype=torch.uint8)
    pws = torch.full((T * nsplit * 16 * (LAT + 2),), float("nan"), device=dev)
    out = torch.full((T, H, LAT), float("nan"), device=dev, dtype=torch.bfloat16)
    fn = ops.sparse_mla_attn_fmla_split
    ok = fn(P(out), P(q), P(lc), P(sel), P(ts), P(pos), P(bt), ppseq, P(tiles), B, T, H, max_pools,
            scale, S(), T * H, lc.shape[0], P(ws), ws.numel(), P(pws), T * nsplit, nsplit)
    torch.cuda.synchronize()
    if nsplit < 2:
        return ok is False, 0.0
    e = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    emax = (out.float() - ref.float()).abs().max().item()
    good = bool(ok) and e < 1e-2 and emax < 0.05 and not torch.isnan(out.float()).any().item()
    if not good:
        print(f"MISMATCH B={B} lens={lens} nsplit={nsplit}: launched {ok} rel {e:.3e} max {emax:.3e}")
    return good, e


def main():
    all_ok, worst, n = True, 0.0, 0
    cases = [
        (1, [100], 16, 0), (1, [37], 2, 0), (1, [2051], 16, 0), (1, [2050], 4, 0),
        (1, [110001], 16, 980), (2, [65537, 30001], 16, 980), (4, [110000, 110037, 5000, 1999], 16, 980),
        (8, [70000 + 37 * i for i in range(8)], 9, 980), (16, [60000 + 101 * i for i in range(16)], 4, 980),
        (3, [40003, 40004, 40005], 7, 600), (2, [20000, 8000], 16, 2048), (1, [9999], 3, 520),
        (12, [50000 + 77 * i for i in range(12)], 12, 980), (16, [100000 + 33 * i for i in range(16)], 9, 980),
    ]
    for B, lens, ns, ov in cases:
        good, e = case(B, lens, ns, ov)
        all_ok &= good
        worst = max(worst, e)
        n += 1
    # nsplit 1 is refused (nothing launched)
    good, _ = case(1, [3000], 1, 700)
    all_ok &= good
    n += 1
    print(f"FlashMLA split decode: {n} cases, worst rel {worst:.2e}: {'ALL OK' if all_ok else 'FAILED'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
