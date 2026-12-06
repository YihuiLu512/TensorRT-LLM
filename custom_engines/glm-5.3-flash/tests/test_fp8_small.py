"""fp8_small_gemm (dense / grouped, split-K) vs dequantized torch reference."""
import os, sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
sys.path.insert(0, os.path.join(ROOT, "reference"))
import _glm5
from ref_model import dequant_block, fake_quant_act
from test_ops import P, S, report
ops = _glm5.ops
dev = "cuda"
torch.manual_seed(0)
ok = True
ws = torch.zeros(4096 * 8192, device=dev)
counters = torch.zeros(1 << 20, device=dev, dtype=torch.int32)

def quant(x):
    M, K = x.shape
    q = torch.empty(M, K, device=dev, dtype=torch.float8_e4m3fn)
    s = torch.empty(M, K // 128, device=dev)
    ops.quant_fp8_1x128(P(q), P(s), P(x), K, M, K, False, S())
    return q, s

# dense
for M, N, K in [(1, 2048, 4096), (5, 4096, 1536), (16, 1024, 4096), (33, 4096, 512), (64, 6144, 4096)]:
    for splits in (1, 4):
        if splits > K // 128: continue
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        w = (torch.randn(N, K, device=dev) * 0.05).to(torch.float8_e4m3fn)
        sw = torch.rand(N // 128, K // 128, device=dev) * 0.2 + 0.1
        q, s = quant(x)
        d = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        ops.fp8_small_gemm(P(q), P(s), P(w), P(sw), P(d), N, 0, 0, 0, M, N, K, splits, P(ws), P(counters), 1, M, S())
        ref = fake_quant_act(x).float() @ dequant_block(w, sw).t()
        ok &= report(f"dense M={M} N={N} K={K} splits={splits}", d, ref, 1e-2)
# grouped (MoE)
E, top_k, hidden, Il = 288, 8, 4096, 512
for T in (1, 4, 16, 64):
    ids = torch.stack([torch.randperm(E, device=dev)[:top_k] for _ in range(T)]).to(torch.int32)
    x = torch.randn(T, hidden, device=dev, dtype=torch.bfloat16)
    xq, xs = quant(x)
    R = T * top_k
    xp = torch.empty(R, hidden, device=dev, dtype=torch.float8_e4m3fn)
    sp = torch.empty(R, hidden // 128, device=dev)
    pos = torch.empty(R, device=dev, dtype=torch.int32)
    counts = torch.empty(E, device=dev, dtype=torch.int32)
    offsets = torch.empty(E + 1, device=dev, dtype=torch.int32)
    active = torch.empty(E, device=dev, dtype=torch.int32)
    nact = torch.empty(1, device=dev, dtype=torch.int32)
    ops.moe_permute(P(xp), P(sp), P(pos), P(counts), P(offsets), P(xq), P(xs), P(ids), T, top_k, E, hidden, S(), P(active), P(nact))
    w13 = (torch.randn(E, 2 * Il, hidden, device=dev) * 0.05).to(torch.float8_e4m3fn)
    s13 = torch.rand(E, 2 * Il // 128, hidden // 128, device=dev) * 0.2 + 0.2
    # work items: one per (group, m-tile)
    MT = 8 if T <= 8 else 16
    offl = offsets.tolist()
    items = [g | (m << 16) for g in active[: nact.item()].tolist()
             for m in range((offl[g + 1] - offl[g] + MT - 1) // MT)]
    act_items = torch.tensor(items, device=dev, dtype=torch.int32)
    nitems = torch.tensor([len(items)], device=dev, dtype=torch.int32)
    for splits in (1, 2):
        h = torch.zeros(R, 2 * Il, device=dev, dtype=torch.bfloat16)
        ops.fp8_small_gemm(P(xp), P(sp), P(w13), P(s13), P(h), 2 * Il, P(offsets), P(act_items), P(nitems),
                           R, 2 * Il, hidden, splits, P(ws), P(counters), len(items), T, S())
        off = offsets.tolist()
        ref = torch.empty(R, 2 * Il, device=dev)
        for e in range(E):
            if off[e + 1] > off[e]:
                xa = (xp[off[e]:off[e + 1]].float().view(-1, hidden // 128, 128) * sp[off[e]:off[e + 1]].unsqueeze(-1)).view(-1, hidden)
                ref[off[e]:off[e + 1]] = xa @ dequant_block(w13[e], s13[e]).t()
        ok &= report(f"grouped T={T} splits={splits}", h, ref, 1e-2)
torch.cuda.synchronize()
print("ws still zero:", bool((ws == 0).all()), "counters zero:", bool((counters == 0).all()))
print("ALL OK" if ok else "FAILURES")
