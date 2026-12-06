"""Split-KV FlashMLA decode attention (sparse_mla_attn_fmla_decode, 64 heads per token, attention DP)
vs the engine's split-KV decode kernel (sparse_mla_attn) and a torch reference: decode tokens of several
sequences (4 per sequence: the MTP verify step) at sparse (> 512 complete pools) and dense contexts, every
split count, the chained MTP passes' shared selection (vis) included.
Usage: test_mla_fmla_dec.py"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.environ.get("GLM5_PKG_DIR")
sys.path.insert(0, os.path.join(PKG, "glm5_serve") if PKG else os.path.join(ROOT, "python", "glm5_serve"))
from test_ops import P, S  # noqa: E402

import _glm5  # noqa: E402

ops = _glm5.ops
dev = "cuda"
torch.manual_seed(0)
BLK, LAT, KP, SEL, H = 64, 512, 4, 512, 64


def main():
    ok = True
    worst_ref, worst_old = 0.0, 0.0
    # sequences: (context length before the step's 4 tokens)
    ctxs = [70000, 2100, 9000, 1500, 130001, 2046]
    B = len(ctxs)
    max_seq = max(ctxs) + 8
    pages_per_seq = (max_seq + BLK - 1) // BLK
    npages = B * pages_per_seq + 3
    perm = torch.randperm(npages - 1, device=dev, dtype=torch.int32) + 1
    bt = perm[: B * pages_per_seq].view(B, pages_per_seq).contiguous()
    lat_cache = (torch.randn(npages * BLK, LAT, device=dev) * 0.7).to(torch.bfloat16)
    for nseq in (1, 2, 4, 6):
        T = 4 * nseq
        ts = torch.tensor([b for b in range(nseq) for _ in range(4)], device=dev, dtype=torch.int32)
        pos = torch.tensor([ctxs[b] + j for b in range(nseq) for j in range(4)], device=dev, dtype=torch.int32)
        ncand = (pos + 1) // KP
        sel = torch.full((T, SEL), -1, device=dev, dtype=torch.int32)
        for t in range(T):
            nc = int(ncand[t])
            if nc > SEL:
                sel[t] = torch.sort(torch.randperm(nc, device=dev)[:SEL]).values.to(torch.int32)
        q = (torch.randn(T, H, LAT, device=dev) * 0.06).to(torch.bfloat16)
        scale = 1.0 / 16
        for use_vis in (False, True):
            vis = None
            if use_vis:  # the shared selection of the draft loop: visible pools of an earlier position
                vis = torch.clamp(ncand - torch.tensor([0, 1, 1, 2] * nseq, device=dev, dtype=torch.int32), min=0)
                # keep dense tokens dense, sparse tokens sparse (as the engine's share does)
                vis = torch.where(ncand > SEL, torch.clamp(vis, min=SEL + 1), vis).to(torch.int32).contiguous()
            # the engine's kernel (one split and several)
            ref_out = torch.empty(T, H, LAT, device=dev, dtype=torch.bfloat16)
            ws_old = torch.empty(T * 4 * 16 * 16 * (LAT + 2), device=dev)
            vis_p = P(vis) if vis is not None else 0
            if vis is None:
                ops.sparse_mla_attn(P(ref_out), P(q), P(lat_cache), P(sel), P(ts), P(pos), P(bt), pages_per_seq,
                                    T, H, scale, S(), 4, P(ws_old))
            else:
                ref_out = None
            # torch reference
            ref = torch.empty(T, H, LAT, device=dev)
            for t in range(T):
                b, p = int(ts[t]), int(pos[t])
                nc = int(vis[t]) if vis is not None else int(ncand[t])
                if nc > SEL:
                    pools = sel[t].long()
                    rows = (pools.unsqueeze(-1) * KP + torch.arange(KP, device=dev)).flatten()
                    rows = torch.cat([rows, torch.arange(nc * KP, p + 1, device=dev)])
                else:
                    rows = torch.arange(p + 1, device=dev)
                phys = bt[b, rows // BLK].long() * BLK + rows % BLK
                kv = lat_cache[phys].float()
                logits = torch.einsum("hl,sl->hs", q[t].float(), kv) * scale
                ref[t] = torch.softmax(logits, -1) @ kv
            for ns in sorted({1, 2, 3, 5, 8, 16, ops.sparse_mla_fmla_dec_splits(T, 148)}):
                nsp = ops.sparse_mla_fmla_dec_splits(T, 148) if ns == 0 else ns
                # (split counts are recounted by the base rounding: use the decode's own choice too)
                part = torch.full((T * 4 * nsp, 16, LAT + 2), float("nan"), device=dev)
                wsb = ops.sparse_mla_fmla_dec_ws_bytes(T, nsp)
                ws = torch.empty(wsb, device=dev, dtype=torch.uint8)
                out = torch.empty(T, H, LAT, device=dev, dtype=torch.bfloat16)
                done = ops.sparse_mla_attn_fmla_decode(P(out), P(q), P(lat_cache), lat_cache.shape[0], P(sel),
                                                       P(ts), P(pos), P(bt), pages_per_seq, T, H, scale, nsp,
                                                       P(part), T * 4 * nsp, P(ws), wsb, vis_p, 0, S())
                torch.cuda.synchronize()
                if not done:
                    print(f"not launched: T={T} nsplit={nsp}")
                    ok = False
                    continue
                e = ((out.float() - ref).norm() / ref.norm()).item()
                emax = (out.float() - ref).abs().max().item()
                worst_ref = max(worst_ref, e)
                line = f"T={T:2d} vis={int(use_vis)} nsplit={nsp:2d}: vs torch rel {e:.3e} max {emax:.3e}"
                if ref_out is not None:
                    eo = ((out.float() - ref_out.float()).norm() / ref_out.float().norm()).item()
                    worst_old = max(worst_old, eo)
                    line += f", vs engine kernel rel {eo:.3e}"
                print(line)
                if e > 1e-2 or emax > 0.05 or not torch.isfinite(out.float()).all():
                    print("  MISMATCH")
                    ok = False
    print(f"worst rel err vs torch {worst_ref:.3e}, vs the engine's decode kernel {worst_old:.3e}")
    print("ALL OK" if ok else "FAILURES")


if __name__ == "__main__":
    main()
