"""The cluster mHC boundary's NVFP4 output (x4 / x4s, q4_gs) must be bitwise nvfp4_quant(x_out, swz) for
every token count the cluster kernel takes (fast, two-CTA fast and plain forms)."""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.environ["GLM5_PKG_DIR"], "glm5_serve") if os.environ.get("GLM5_PKG_DIR")
                else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402
from test_ops import P, S  # noqa: E402

ops = _glm5.ops
dev = "cuda"
torch.manual_seed(5)
H, hc = 4096, 4
fn = (torch.randn(24, hc * H, device=dev) * 0.01).to(torch.bfloat16)
base = torch.randn(24, device=dev) * 0.1
scale = torch.ones(3, device=dev)
nw = (1 + 0.1 * torch.randn(H, device=dev)).to(torch.bfloat16)
partial = torch.zeros(256 * 16 * 32, device=dev)
counter = torch.zeros(256, device=dev, dtype=torch.int32)
gs = 100.0 / (6 * 448)
ok = True
for T in (1, 2, 4, 8, 12, 13, 16, 20, 24, 25, 31):
    streams = torch.randn(T, hc, H, device=dev).to(torch.bfloat16)
    x_prev = torch.randn(T, H, device=dev).to(torch.bfloat16)
    post = torch.rand(T, hc, device=dev)
    comb = torch.rand(T, hc, hc, device=dev) / 4
    x_out = torch.empty(T, H, device=dev, dtype=torch.bfloat16)
    x4 = torch.zeros(T, H // 2, device=dev, dtype=torch.uint8)
    nsf = ops.nvfp4_sf_bytes(T, H)
    x4s = torch.zeros(nsf, device=dev, dtype=torch.uint8)
    got = ops.mhc_fused(P(streams), P(x_prev), P(post), P(comb), P(x_out), P(fn), P(base), P(scale), P(nw),
                        P(partial), P(counter), T, H, hc, 1e-6, 1e-6, 20, 2.0, 1e-5, S(), x4=P(x4), x4s=P(x4s),
                        q4_gs=gs)
    ref_q = torch.zeros_like(x4)
    ref_s = torch.zeros_like(x4s)
    ops.nvfp4_quant(P(ref_q), P(ref_s), P(x_out), H, T, H, gs, True, S())
    torch.cuda.synchronize()
    same = bool(got) and torch.equal(x4, ref_q) and torch.equal(x4s, ref_s)
    print(f"{'OK ' if same else 'BAD'} T={T:3d}: written {got}, packed values equal {torch.equal(x4, ref_q)}, "
          f"scales equal {torch.equal(x4s, ref_s)}")
    ok &= same
print("ALL OK" if ok else "FAILURES")
