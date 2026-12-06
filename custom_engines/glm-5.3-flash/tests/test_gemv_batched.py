"""Head-batched gemv_pre (the decode MLA absorb: 16 heads, N = 512, K = 256, T = 1..16) vs a loop of single
launches (bitwise) and vs torch (fp32 reference)."""
import os, sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.environ.get("GLM5_PKG_DIR")
sys.path.insert(0, os.path.join(PKG, "glm5_serve") if PKG else os.path.join(ROOT, "python", "glm5_serve"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import _glm5  # noqa: E402
from test_ops import P, S  # noqa: E402
ops = _glm5.ops
dev = "cuda"
torch.manual_seed(0)
ok = True
KL = 512
H, NOPE = 16, 256
for T in (1, 4, 8, 16):
    q = (torch.randn(T, H * NOPE, device=dev)).to(torch.bfloat16)
    wkc = (torch.randn(H, NOPE, KL, device=dev) * 0.05).to(torch.bfloat16)
    wkcT = wkc.transpose(1, 2).contiguous()  # [H, KL, NOPE]
    got = torch.empty(T, H * KL, device=dev, dtype=torch.bfloat16)
    if not ops.gemv_pre_fits(T, KL, NOPE, 148, H):
        print(f"batched T={T}: does not fit"); ok = False; continue
    ops.gemv_pre(P(q), H * NOPE, P(wkcT), NOPE, P(got), H * KL, False, T, KL, NOPE, 148, S(), batch=H, sA=NOPE,
                 sW=KL * NOPE, sD=KL)
    one = torch.empty_like(got)
    for h in range(H):
        ops.gemv_pre(P(q) + 2 * h * NOPE, H * NOPE, P(wkcT) + 2 * h * KL * NOPE, NOPE, P(one) + 2 * h * KL, H * KL,
                     False, T, KL, NOPE, 148 // H, S())
    torch.cuda.synchronize()
    ref = torch.einsum("thk,hkc->thc", q.view(T, H, NOPE).float(), wkc.float()).reshape(T, H * KL)
    e = ((got.float() - ref).norm() / ref.norm()).item()
    if not torch.equal(got, one) or e > 5e-3:
        print(f"batched T={T}: equal to single launches {torch.equal(got, one)}, rel {e:.2e}"); ok = False
print("ALL OK" if ok else "FAILED")
