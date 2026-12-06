"""NVFP4 kernels against PyTorch references: activation quantization (TRT-LLM's recipe), the dense
CUTLASS GEMM, the MoE permutation into per-group scale layouts with the grouped GEMMs (+ SwiGLU
quantization in between), the BF16 grouped GEMM and the shared-slot pair rows.
Usage: test_nvfp4.py
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.environ["GLM5_PKG_DIR"], "glm5_serve") if os.environ.get("GLM5_PKG_DIR")
                else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402
from test_ops import P, S, report  # noqa: E402

ops = _glm5.ops
dev = "cuda"
torch.manual_seed(0)
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev)


def round_e2m1(v):
    """nearest e2m1 value (ties to the even code), saturating at 6"""
    a = v.abs().clamp(max=6.0)
    d = (a[..., None] - E2M1).abs()
    best = d.min(-1, keepdim=True).values
    cand = (d == best)
    # ties: prefer the even code (index)
    idx = torch.arange(8, device=dev)
    score = cand.int() * 16 + (idx % 2 == 0).int()
    code = score.argmax(-1)
    return torch.sign(v) * E2M1[code]


def ref_quant(x, gs):
    """x [M, K] f32 -> dequantized NVFP4 values (TRT-LLM recipe without its rcp approximations)"""
    M, K = x.shape
    xb = x.view(M, K // 16, 16)
    amax = xb.abs().amax(-1)
    sf = ((amax / 6.0) / gs).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    osc = torch.where(amax != 0, 1.0 / (sf * gs), torch.zeros_like(sf))
    q = round_e2m1(xb * osc[..., None])
    return (q * sf[..., None] * gs).view(M, K)


def quant(x, gs, swz):
    M, K = x.shape
    q = torch.empty(M, K // 2, device=dev, dtype=torch.uint8)
    sf = torch.zeros(ops.nvfp4_sf_bytes(M, K) if swz else M * K // 16, device=dev, dtype=torch.uint8)
    ops.nvfp4_quant(P(q), P(sf), P(x), K, M, K, gs, swz, S())
    return q, sf


def dequant(q, sf, M, K, gs, swz):
    out = torch.empty(M, K, device=dev)
    ops.nvfp4_dequant(P(out), P(q), P(sf), M, K, gs, swz, S())
    return out


def gs_of(x):
    return x.float().abs().max().item() / (6 * 448)


def gu64_perm(Il, device=dev):
    """row order of an NVFP4 expert w13 (gate / up interleaved by 64): operand row d holds source row
    perm[d] of [gate (Il rows); up (Il rows)]"""
    d = torch.arange(2 * Il, device=device)
    c, w = d // 128, d % 128
    return torch.where(w < 64, c * 64 + w, Il + c * 64 + (w - 64))


def test_quant():
    ok = True
    for M, K in [(7, 4096), (130, 2048), (1, 512)]:
        x = (torch.randn(M, K, device=dev) * torch.rand(M, 1, device=dev) * 4).to(torch.bfloat16)
        gs = gs_of(x)
        q, sf = quant(x, gs, False)
        d = dequant(q, sf, M, K, gs, False)
        r = ref_quant(x.float(), gs)
        mism = (d != r).float().mean().item()
        print(f"{'OK ' if mism < 1e-3 else 'BAD'} quant {M}x{K}: mismatch frac {mism:.2e}")
        ok &= mism < 1e-3
        ok &= report(f"quant {M}x{K} vs x", d, x.float(), 0.12)
        # swizzled scales: same values
        q2, sf2 = quant(x, gs, True)
        d2 = dequant(q2, sf2, M, K, gs, True)
        ok &= bool(torch.equal(q, q2)) and bool(torch.equal(d, d2))
        print(f"{'OK ' if torch.equal(d, d2) else 'BAD'} swizzled scales {M}x{K}")
    return ok


WS = torch.empty(64 << 20, device=dev, dtype=torch.uint8)


def test_dense():
    ok = True
    for M, N, K in [(1, 4096, 4096), (37, 6144, 4096), (300, 4096, 3072), (1024, 2048, 4096)]:
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        w = (torch.randn(N, K, device=dev) * 0.05).to(torch.bfloat16)
        gx, gw = gs_of(x), gs_of(w)
        xq, xsf = quant(x, gx, True)
        wq, wsf = quant(w, gw, True)
        D = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        ops.nvfp4_gemm(P(xq), P(xsf), P(wq), P(wsf), P(D), N, M, N, K, gx * gw, P(WS), WS.numel(), S())
        ref = dequant(xq, xsf, M, K, gx, True) @ dequant(wq, wsf, N, K, gw, True).T
        ok &= report(f"nvfp4_gemm {M}x{N}x{K}", D, ref, 5e-3)
    return ok


def run_moe(T, E, ep, ep_rank, K1, H, Il, nvfp4, shared_mode, rows_hint=-1):
    n = E // ep
    lo = ep_rank * n
    ids = torch.stack([torch.cat([torch.randperm(E, device=dev)[:K1 - 1], torch.tensor([E], device=dev)])
                       for _ in range(T)]).to(torch.int32)
    x = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
    R = T * K1
    gs1 = gs_of(x)
    if nvfp4:
        xq, xsf = quant(x, gs1, True)  # (token scales in the CUTLASS layout)
        xrows = dequant(xq, xsf, T, H, gs1, True)
    else:
        xq, xsf = x, torch.zeros(1, device=dev, dtype=torch.uint8)
        xrows = x.float()
    xp = torch.empty(R * (H // 2 if nvfp4 else 2 * H), device=dev, dtype=torch.uint8)
    sfp = torch.zeros((R + 128 * n) * H // 16, device=dev, dtype=torch.uint8)
    pos = torch.empty(R, device=dev, dtype=torch.int32)
    counts = torch.empty(n, device=dev, dtype=torch.int32)
    off = torch.empty(n + 1, device=dev, dtype=torch.int32)
    pad = torch.empty(n + 1, device=dev, dtype=torch.int32)
    shared_rows = T * (K1 - 1)
    ops.moe_permute_rows(P(xp), P(sfp), P(pos), P(counts), P(off), P(pad), P(xq), P(xsf), P(ids), T, K1,
                         E, n, lo, ep, ep_rank, shared_mode, shared_rows, n, H, nvfp4, S())
    torch.cuda.synchronize()
    ok = True
    # pair rows: routed pairs on this rank -> a row of their expert's group; shared slot per mode
    off_h, pos_h, ids_h = off.cpu(), pos.cpu().view(T, K1), ids.cpu()
    for t in range(T):
        for s in range(K1):
            e = ids_h[t, s].item()
            p = pos_h[t, s].item()
            if e == E:
                ok &= p == (shared_rows + t if shared_mode == 1 else -1)
            elif lo <= e < lo + n:
                g = e - lo
                ok &= off_h[g].item() <= p < off_h[g + 1].item()
            else:
                ok &= p == -1
    print(f"{'OK ' if ok else 'BAD'} permute pair rows T={T} ep={ep} mode={shared_mode}")
    # weights
    w13 = (torch.randn(n, 2 * Il, H, device=dev) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(n, H, Il, device=dev) * 0.05).to(torch.bfloat16)
    h13 = torch.empty(R, 2 * Il, device=dev, dtype=torch.bfloat16)
    y = torch.zeros(R, H, device=dev, dtype=torch.bfloat16)
    if nvfp4:
        q13, s13, q2, s2, a13, a2, d13, d2 = [], [], [], [], [], [], [], []
        perm = gu64_perm(Il)
        inv = torch.argsort(perm)
        for g in range(n):
            g13, g2 = gs_of(w13[g]), gs_of(w2[g])
            a, b = quant(w13[g][perm].contiguous(), g13, True)
            q13.append(a)
            s13.append(b)
            d13.append(dequant(a, b, 2 * Il, H, g13, True)[inv])
            a, b = quant(w2[g], g2, True)
            q2.append(a)
            s2.append(b)
            d2.append(dequant(a, b, H, Il, g2, True))
            a13.append(gs1 * g13)
            a2.append(g2)
        q13, s13, q2, s2 = [torch.stack(v) for v in (q13, s13, q2, s2)]
        a13 = torch.tensor(a13, device=dev)
        g1 = ops.Nvfp4GroupedGemm(n, 2 * Il, H, 0)
        g1.run(P(xp), P(sfp), P(q13), P(s13), P(a13), P(h13), P(off), P(pad), S(), rows_hint)
        # SwiGLU -> NVFP4 (per-group scales) -> down GEMM
        gs2 = 100.0 / (6 * 448)
        hq = torch.empty(R, Il // 2, device=dev, dtype=torch.uint8)
        hs = torch.zeros((R + 128 * n) * Il // 16, device=dev, dtype=torch.uint8)
        ops.swiglu_quant_nvfp4(P(hq), P(hs), P(h13), R, Il, 10.0, gs2, S(), P(off), P(pad), n, P(off) + 4 * n,
                               True)
        a2 = torch.tensor([gs2 * v for v in a2], device=dev)
        g2 = ops.Nvfp4GroupedGemm(n, H, Il, 0)
        g2.run(P(hq), P(hs), P(q2), P(s2), P(a2), P(y), P(off), P(pad), S(), rows_hint)
    else:
        d13 = [w13[g].float() for g in range(n)]
        d2 = [w2[g].float() for g in range(n)]
        g1 = ops.Bf16GroupedGemm(n, 2 * Il, H, 0)
        g1.run(P(xp), P(w13), P(h13), P(off), S())
        h16 = torch.empty(R, Il, device=dev, dtype=torch.bfloat16)
        ops.swiglu_bf16(P(h16), P(h13), R, Il, 10.0, S())
        g2 = ops.Bf16GroupedGemm(n, H, Il, 0)
        g2.run(P(h16), P(w2), P(y), P(off), S())
    torch.cuda.synchronize()
    # reference per routed pair of this rank
    rows, ref1, ref2 = [], [], []
    for t in range(T):
        for s in range(K1):
            e = ids_h[t, s].item()
            p = pos_h[t, s].item()
            if e == E or not (lo <= e < lo + n):
                continue
            g = e - lo
            h = (xrows[t] @ d13[g].T).to(torch.bfloat16).float()
            gg, uu = h[:Il].clamp(max=10.0), h[Il:].clamp(-10.0, 10.0)
            a = (gg * torch.sigmoid(gg) * uu).to(torch.bfloat16).float()
            if nvfp4:
                a = ref_quant(a[None], gs2)[0]
            rows.append(p)
            ref1.append(h)
            ref2.append(a @ d2[g].T)
    if rows:
        rr = torch.tensor(rows, device=dev, dtype=torch.long)
        h13c = h13[rr][:, inv] if nvfp4 else h13[rr]
        ok &= report(f"{'nvfp4' if nvfp4 else 'bf16'} grouped gate/up T={T} ep={ep}", h13c, torch.stack(ref1),
                     5e-3)
        ok &= report(f"{'nvfp4' if nvfp4 else 'bf16'} grouped down T={T} ep={ep}", y[rr], torch.stack(ref2),
                     3e-2 if nvfp4 else 5e-3)
    return ok


def test_moe():
    ok = True
    for T, ep, er, mode in [(1, 4, 1, 1), (4, 4, 2, 1), (16, 4, 0, 2), (300, 4, 3, 1), (64, 1, 0, 1)]:
        ok &= run_moe(T, 64 if ep > 1 else 16, ep, er, 9, 1024, 512, True, mode)
    # the small-tile grouped GEMMs (1-SM 128 x 128, picked by the expected rows per expert)
    for T, ep, er, mode in [(300, 4, 3, 1), (64, 1, 0, 1), (1000, 4, 1, 1)]:
        ok &= run_moe(T, 64 if ep > 1 else 16, ep, er, 9, 1024, 512, True, mode, rows_hint=0)
    for T, ep, er, mode in [(3, 4, 1, 1), (200, 4, 0, 2)]:
        ok &= run_moe(T, 64, ep, er, 9, 1024, 512, False, mode)
    return ok


def test_add_rows():
    a = torch.randn(5, 4096, device=dev, dtype=torch.bfloat16)
    b = torch.randn(5, 4096, device=dev, dtype=torch.bfloat16)
    ref = (a.float() + b.float()).to(torch.bfloat16)
    ops.add_rows_bf16(P(a), P(b), 5, 4096, S())
    torch.cuda.synchronize()
    ok = torch.equal(a, ref)
    print(f"{'OK ' if ok else 'BAD'} add_rows_bf16")
    return ok


if __name__ == "__main__":
    results = [test_quant(), test_dense(), test_moe(), test_add_rows()]
    print("ALL OK" if all(results) else "FAILURES")
    sys.exit(0 if all(results) else 1)
