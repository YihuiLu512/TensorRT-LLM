"""Decode MLA w_vc as one head-batched gemv_pre (the engine's GLM_MLA_VC_HEAD_GEMV path): o[t, h] =
o_lat[t, h] w_vc[h]^T for 16 local heads (N = v_head 256, K = kv_lora 512) at 1-12 tokens, with the
engine's strides (o_lat [T, 16 x 512], o [T, 16 x 256]): against an fp32 reference and cuBLASLt's batched
GEMM (tolerance: fp32 sums in another order, bf16 output), against single-head launches (bitwise) and
repeatable. Usage: test_mla_vc.py   (GLM5_PKG_DIR selects a frozen package)"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.environ.get("GLM5_PKG_DIR")
sys.path.insert(0, os.path.join(PKG, "glm5_serve") if PKG else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402

ops = _glm5.ops
torch.manual_seed(0)
st = torch.cuda.current_stream().cuda_stream
H, KL, VH = 16, 512, 256
sms = torch.cuda.get_device_properties(0).multi_processor_count
ok = True
for T in (1, 2, 3, 4, 5, 8, 12):
    ol = (torch.randn(T, H * KL, device="cuda") * 0.5).to(torch.bfloat16)
    w = (torch.randn(H, VH, KL, device="cuda") * 0.05).to(torch.bfloat16)  # [h][v][kv_lora]
    if not ops.gemv_pre_fits(T, VH, KL, sms, H):
        print(f"T={T}: gemv_pre does not take the shape"); ok = False; continue
    got = torch.full((T, H * VH), float("nan"), device="cuda", dtype=torch.bfloat16)
    ops.gemv_pre(ol.data_ptr(), H * KL, w.data_ptr(), KL, got.data_ptr(), H * VH, False, T, VH, KL, sms, st,
                 batch=H, sA=KL, sW=VH * KL, sD=VH)
    again = torch.empty_like(got)
    ops.gemv_pre(ol.data_ptr(), H * KL, w.data_ptr(), KL, again.data_ptr(), H * VH, False, T, VH, KL, sms, st,
                 batch=H, sA=KL, sW=VH * KL, sD=VH)
    one = torch.empty_like(got)
    for h in range(H):
        ops.gemv_pre(ol.data_ptr() + 2 * h * KL, H * KL, w.data_ptr() + 2 * h * VH * KL, KL,
                     one.data_ptr() + 2 * h * VH, H * VH, False, T, VH, KL, max(1, sms // H), st)
    torch.cuda.synchronize()
    ref = torch.einsum("thk,hvk->thv", ol.view(T, H, KL).float(), w.float()).reshape(T, H * VH)
    blas = torch.einsum("thk,hvk->thv", ol.view(T, H, KL), w).reshape(T, H * VH).float()
    e = ((got.float() - ref).norm() / ref.norm()).item()
    emax = ((got.float() - ref).abs() / (ref.abs() + 1e-2)).max().item()
    eb = ((got.float() - blas).norm() / blas.norm()).item()
    good = (e < 5e-3 and emax < 2e-2 and eb < 5e-3 and torch.equal(got, again) and torch.equal(got, one)
            and not torch.isnan(got.float()).any().item())
    ok &= good
    print(f"T={T}: rel {e:.2e} (max {emax:.2e}), vs torch bf16 batched {eb:.2e}, repeatable {torch.equal(got, again)}, "
          f"single-head launches bitwise {torch.equal(got, one)} {'OK' if good else 'FAIL'}")
print("ALL OK" if ok else "FAILED")
