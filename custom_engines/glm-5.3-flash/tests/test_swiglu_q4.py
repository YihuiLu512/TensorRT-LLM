"""Grouped SwiGLU + NVFP4 quantization: the coalesced kernel (GLM_SWIGLU_Q4_V2, default) bitwise against the
warp-per-row kernel, and the permutation's scale copies bitwise against the byte-wise copy. Each run dumps its
outputs to <dir>/<tag>.pt; `compare` checks two dumps. Usage: test_swiglu_q4.py dump <dir> <tag> | compare <a> <b>"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ops import P, S, ops  # noqa: E402
from test_nvfp4 import gs_of, quant  # noqa: E402

dev = "cuda"


def dump(path):
    out = {}
    for T, E, ep, er, H, Il in [(8192, 288, 4, 0, 4096, 2048), (300, 64, 4, 3, 1024, 512), (7, 64, 4, 1, 1024, 256),
                                (2048, 288, 1, 0, 4096, 512)]:
        torch.manual_seed(T + Il)
        n, K1 = E // ep, 9
        ids8 = torch.randn(T, E, device=dev).topk(8, dim=-1).indices.to(torch.int32)
        ids = torch.cat([ids8, torch.full((T, 1), E, device=dev, dtype=torch.int32)], 1).contiguous()
        x = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
        xq, xsf = quant(x, gs_of(x), True)
        R = T * K1
        xp = torch.zeros(R * H // 2, device=dev, dtype=torch.uint8)
        sfp = torch.zeros((R + 128 * n) * H // 16, device=dev, dtype=torch.uint8)
        pos = torch.empty(R, device=dev, dtype=torch.int32)
        counts = torch.empty(n, device=dev, dtype=torch.int32)
        off = torch.empty(n + 1, device=dev, dtype=torch.int32)
        pad = torch.empty(n + 1, device=dev, dtype=torch.int32)
        ops.moe_permute_rows(P(xp), P(sfp), P(pos), P(counts), P(off), P(pad), P(xq), P(xsf), P(ids), T, K1, E, n,
                             er * n, ep, er, 1, T * 8, n, H, True, S())
        gu = (torch.randn(R, 2 * Il, device=dev) * 3).to(torch.bfloat16)
        hq = torch.zeros(R, Il // 2, device=dev, dtype=torch.uint8)
        hs = torch.zeros((R + 128 * n) * Il // 16, device=dev, dtype=torch.uint8)
        ops.swiglu_quant_nvfp4(P(hq), P(hs), P(gu), R, Il, 10.0, 100.0 / (6 * 448), S(), P(off), P(pad), n,
                               P(off) + 4 * n, True)
        torch.cuda.synchronize()
        rows = int(off[-1].item())
        # pair rows are claimed by atomics (order within a group varies): compare per (token, slot) pair
        p = pos.view(T, K1)[:, :8].reshape(-1)
        loc = p >= 0
        key = f"{T}_{E}_{ep}_{H}_{Il}"
        out[key + "_off"] = off.cpu()
        out[key + "_rows"] = torch.tensor(rows)
        # packed rows by pair; the scale bytes of each pair's row in its group layout
        pr = p[loc].long()
        out[key + "_xp"] = xp.view(R, H // 2)[pr].cpu()
        out[key + "_hq_by_row"] = hq[:rows].cpu()
        out[key + "_hs"] = hs.cpu()
        out[key + "_gu"] = gu[:rows].cpu()
        out[key + "_sfp"] = sfp.cpu()
        out[key + "_pos"] = pos.cpu()
        # self-check of the permutation: every local pair's row = its token's packed row, its scales (in the
        # group's CUTLASS layout) = the token's scales
        nb = H // 16
        kb = torch.arange(nb, device=dev)

        def sf_off(m, kbv, K):
            katoms = (K // 16 + 3) // 4
            return ((m >> 7) * katoms + (kbv >> 2)) * 512 + (m & 31) * 16 + ((m >> 5) & 3) * 4 + (kbv & 3)
        tok = torch.arange(T, device=dev).repeat_interleave(K1).view(T, K1)[:, :8].reshape(-1)[loc]
        g = torch.searchsorted(off[1:].long(), pr, right=True)
        rr = pr - off[g].long()
        sel = torch.randperm(pr.numel(), device=dev)[:512]
        got = sfp[(pad[g[sel]].long() * nb)[:, None] + sf_off(rr[sel][:, None], kb[None], H)]
        want = xsf[sf_off(tok[sel][:, None], kb[None], H)]
        rows_ok = torch.equal(xp.view(R, H // 2)[pr[sel]], xq[tok[sel]])
        sf_ok = torch.equal(got, want)
        print(f"{'OK ' if rows_ok and sf_ok else 'BAD'} permute {key}: rows {rows_ok}, scales {sf_ok}", flush=True)
    torch.save(out, path)


def compare(a, b):
    A, B = torch.load(a), torch.load(b)
    ok = True
    for k in A:
        if k.endswith("_gu") or k.endswith("_pos") or k.endswith("_sfp") or k.endswith("_xp"):
            continue
        same = torch.equal(A[k], B[k])
        ok &= same
        print(f"{'OK ' if same else 'BAD'} {k}")
    print("ALL OK" if ok else "FAILURES")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        os.makedirs(sys.argv[2], exist_ok=True)
        dump(os.path.join(sys.argv[2], sys.argv[3] + ".pt"))
    else:
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
