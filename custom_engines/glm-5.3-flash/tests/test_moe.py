"""MoE kernels vs the PyTorch reference (routing, permute, grouped GEMMs, combine)."""
import os, sys
import torch
import torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
sys.path.insert(0, os.path.join(ROOT, "reference"))
import _glm5
from ref_model import dequant_block, fake_quant_act, swiglu_clamp
from test_ops import P, S, report
ops = _glm5.ops
dev = "cuda"
torch.manual_seed(0)

def run(T, E=288, top_k=8, hidden=4096, Il=512):
    x = torch.randn(T, hidden, device=dev, dtype=torch.bfloat16)
    router = torch.randn(E, hidden, device=dev) * 0.02
    bias = torch.randn(E, device=dev) * 0.1
    logits = x.float() @ router.t()
    ids = torch.empty(T, top_k, device=dev, dtype=torch.int32)
    w = torch.empty(T, top_k, device=dev)
    ops.moe_route(P(ids), P(w), P(logits), P(bias), T, E, top_k, 2.5, S())
    sc = torch.sigmoid(logits)
    ridx = torch.topk(sc + bias, top_k, dim=-1).indices
    rw = sc.gather(1, ridx)
    rw = rw / (rw.sum(-1, keepdim=True) + 1e-20) * 2.5
    same = torch.equal(torch.sort(ids.long(), -1).values, torch.sort(ridx, -1).values)
    print(f"{'OK ' if same else 'BAD'} routing ids T={T}")
    ok = same and report("routing weights", torch.sort(w, -1).values, torch.sort(rw, -1).values, 1e-5)
    # expert weights
    w13 = (torch.randn(E, 2 * Il, hidden, device=dev) * 0.05).to(torch.float8_e4m3fn)
    s13 = torch.rand(E, 2 * Il // 128, hidden // 128, device=dev) * 0.2 + 0.2
    w2 = (torch.randn(E, hidden, Il, device=dev) * 0.05).to(torch.float8_e4m3fn)
    s2 = torch.rand(E, hidden // 128, Il // 128, device=dev) * 0.5 + 0.5
    # quantize x
    xq = torch.empty(T, hidden, device=dev, dtype=torch.float8_e4m3fn)
    xs = torch.empty(T, hidden // 128, device=dev)
    ops.quant_fp8_1x128(P(xq), P(xs), P(x), hidden, T, hidden, False, S())
    R = T * top_k
    xp = torch.empty(R, hidden, device=dev, dtype=torch.float8_e4m3fn)
    sp = torch.empty(R, hidden // 128, device=dev)
    pos = torch.empty(R, device=dev, dtype=torch.int32)
    counts = torch.empty(E, device=dev, dtype=torch.int32)
    offsets = torch.empty(E + 1, device=dev, dtype=torch.int32)
    ops.moe_permute(P(xp), P(sp), P(pos), P(counts), P(offsets), P(xq), P(xs), P(ids), T, top_k, E, hidden, S())
    g1 = ops.MoeGroupedGemm(E, 2 * Il, hidden, R, 0)
    g2 = ops.MoeGroupedGemm(E, hidden, Il, R, 0)
    h = torch.empty(R, 2 * Il, device=dev, dtype=torch.bfloat16)
    g1.run(P(xp), P(sp), P(w13), P(s13), P(h), P(offsets), S())
    aq = torch.empty(R, Il, device=dev, dtype=torch.float8_e4m3fn)
    asc = torch.empty(R, Il // 128, device=dev)
    ops.swiglu_quant_fp8(P(aq), P(asc), P(h), R, Il, 10.0, False, S())
    y = torch.empty(R, hidden, device=dev, dtype=torch.bfloat16)
    g2.run(P(aq), P(asc), P(w2), P(s2), P(y), P(offsets), S())
    shared = torch.randn(T, hidden, device=dev, dtype=torch.bfloat16) * 0.01
    out = torch.empty(T, hidden, device=dev, dtype=torch.bfloat16)
    ops.moe_combine(P(out), P(y), P(w), P(pos), P(shared), T, top_k, hidden, S())
    # reference
    ref = torch.zeros(T, hidden, device=dev)
    xin = fake_quant_act(x)
    ids_l = ids.long()
    for e in torch.unique(ids_l).tolist():
        tok, slot = (ids_l == e).nonzero(as_tuple=True)
        xe = xin[tok]
        wd13 = dequant_block(w13[e], s13[e]).to(torch.bfloat16)
        hh = F.linear(xe, wd13)
        hm = fake_quant_act(swiglu_clamp(hh[:, :Il], hh[:, Il:], 10.0))
        ye = F.linear(hm, dequant_block(w2[e], s2[e]).to(torch.bfloat16))
        ref.index_add_(0, tok, ye.float() * w[tok, slot].unsqueeze(-1))
    ref = (ref + shared.float()).to(torch.bfloat16)
    print(f"    moe out rms={out.float().pow(2).mean().sqrt().item():.3f}")
    return ok and report(f"moe output T={T}", out, ref, 2e-2)

if __name__ == "__main__":
    res = [run(T) for T in (1, 7, 64, 1000)]
    torch.cuda.synchronize()
    print("ALL OK" if all(res) else "FAILURES")
