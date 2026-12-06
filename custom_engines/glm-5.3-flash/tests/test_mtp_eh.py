"""mtp_next writing the next pass's MTP input rows (MtpEhArgs) == mtp_next copying the hidden rows then
mtp_eh_norm on them, bitwise (B sequences, hidden 4096); and hc_head_norm's output for fixed inputs is
saved to $HC_OUT (to compare two builds byte for byte)."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ops import P, S, ops  # noqa: E402

dev = "cuda"
H, V = 4096, 1024
torch.manual_seed(1)
ok = True
embed = (torch.randn(V, H, device=dev) * 0.5).to(torch.bfloat16)
enorm = (1 + 0.1 * torch.randn(H, device=dev)).to(torch.bfloat16)
hnorm = (1 + 0.1 * torch.randn(H, device=dev)).to(torch.bfloat16)
for B in (1, 3, 8, 16):
    g = torch.randn(B, H, device=dev).to(torch.bfloat16)
    toks = torch.randint(0, V, (B,), device=dev)
    keys = ((torch.randint(1, 2**30, (B,), device=dev) << 32) | (0xFFFFFFFF - toks)).to(torch.int64)
    pos0 = torch.randint(0, 1000, (B,), device=dev, dtype=torch.int32)
    outs = []
    for fused in (False, True):
        drafts = torch.zeros(B, 3, device=dev, dtype=torch.int32)
        nid = torch.zeros(B, device=dev, dtype=torch.int32)
        npos = pos0.clone()
        nh = torch.zeros(B, H, device=dev, dtype=torch.bfloat16)
        eh = torch.zeros(B, 2 * H, device=dev, dtype=torch.bfloat16)
        if fused:
            ops.mtp_next(P(drafts), 3, 2, P(nid), P(npos), 0, P(keys), P(g), B, H, P(eh), P(embed), P(enorm),
                         P(hnorm), 1e-5, S())
        else:
            ops.mtp_next(P(drafts), 3, 2, P(nid), P(npos), P(nh), P(keys), P(g), B, H, 0, 0, 0, 0, 0.0, S())
            ops.mtp_eh_norm(P(eh), P(embed), P(nid), 0, 0, P(npos), P(nh), P(enorm), P(hnorm), B, H, 1e-5, S())
        torch.cuda.synchronize()
        outs.append((eh, drafts, nid, npos))
    same = all(torch.equal(a, b) for a, b in zip(outs[0], outs[1]))
    ok &= same
    print(f"{'OK ' if same else 'BAD'} mtp_next + eh rows B={B}: bitwise {same}")
T, hc = 37, 4
st = (torch.randn(T, hc, H, device=dev) * 2).to(torch.bfloat16)
w = (1 + 0.1 * torch.randn(H, device=dev)).to(torch.bfloat16)
out = torch.zeros(T, H, device=dev, dtype=torch.bfloat16)
ops.hc_head_norm(P(out), P(st), P(w), T, H, hc, 1e-5, S())
torch.cuda.synchronize()
if os.environ.get("HC_OUT"):
    torch.save(out.cpu(), os.environ["HC_OUT"])
    print("saved hc_head_norm output to", os.environ["HC_OUT"])
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
