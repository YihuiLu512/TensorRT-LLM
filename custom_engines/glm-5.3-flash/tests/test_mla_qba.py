"""mla_qba (the decode MLA's q_b + absorb in one launch: 16 local heads, q_lora 1536, nope 256, kv_lora 512, T = 1..8)
vs gemv_pre(q_b) + the head-batched gemv_pre(absorb) as the engine launches them (bitwise), and vs torch (fp32
reference with the intermediate bf16 rounding)."""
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
QL, KL = 1536, 512
H, NOPE = 16, 256
for trial in range(3):
    wqb = (torch.randn(H * NOPE, QL, device=dev) * 0.03).to(torch.bfloat16)
    wkc = (torch.randn(H, NOPE, KL, device=dev) * 0.05).to(torch.bfloat16)
    wkcT = wkc.transpose(1, 2).contiguous()  # [H, KL, NOPE]
    for T in range(1, 9):
        # (rows of a larger buffer, as b.q_resid / b.q_lat: max tokens x width)
        qr = (torch.randn(16, QL, device=dev) * (1.0 + trial)).to(torch.bfloat16)
        got = torch.full((16, H * KL), float("nan"), device=dev, dtype=torch.bfloat16)
        if not ops.mla_qba(P(qr), QL, P(wqb), P(wkcT), P(got), H * KL, T, H, S()):
            print(f"T={T}: not launched"); ok = False; continue
        for ctas in (96, 148):  # (gemv_pre's rows per CTA do not change a row's sums)
            q = torch.empty(16, H * NOPE, device=dev, dtype=torch.bfloat16)
            ref = torch.empty(16, H * KL, device=dev, dtype=torch.bfloat16)
            ops.gemv_pre(P(qr), QL, P(wqb), QL, P(q), H * NOPE, False, T, H * NOPE, QL, ctas, S())
            ops.gemv_pre(P(q), H * NOPE, P(wkcT), NOPE, P(ref), H * KL, False, T, KL, NOPE, 148, S(), batch=H,
                         sA=NOPE, sW=KL * NOPE, sD=KL)
            torch.cuda.synchronize()
            if not torch.equal(got[:T], ref[:T]):
                d = (got[:T] != ref[:T]).sum().item()
                print(f"trial {trial} T={T} ctas {ctas}: {d} of {T * H * KL} values differ from gemv_pre x 2")
                ok = False
        if not torch.isnan(got[T:].float()).all():
            print(f"T={T}: rows past T written"); ok = False
        qn = (qr[:T].float() @ wqb.float().t()).to(torch.bfloat16).float()
        tr = torch.einsum("thk,hkc->thc", qn.view(T, H, NOPE), wkc.float()).reshape(T, H * KL)
        e = ((got[:T].float() - tr).norm() / tr.norm()).item()
        if e > 5e-3:
            print(f"trial {trial} T={T}: rel err vs torch {e:.2e}"); ok = False
print("ALL OK" if ok else "FAILED")
