"""mla_qba's NQ instance (the chained MTP passes with the shared selection: qkv_a's raw rows normalized inside mla_qba,
the latent rows written into the cache by one of its CTAs; GLM_MTP_QN) vs mla_qkv_norm (latent rows into the cache) +
mla_qba on its q_resid, as the engine launches them: BITWISE q_lat and cache rows, the rest of the cache untouched; T = 1
.. 8, the cache metadata before / after the PDL wait (pre 1 / 0), several scales of the rows."""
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
BLK, PAGES, NSEQ = 64, 64, 8
eps = 1e-5
bt = (torch.randperm(NSEQ * PAGES, device=dev, dtype=torch.int32) + 1).view(NSEQ, PAGES).contiguous()
ncase = 0
for trial in range(3):
    wqb = (torch.randn(H * NOPE, QL, device=dev) * 0.03).to(torch.bfloat16)
    wkc = (torch.randn(H, NOPE, KL, device=dev) * 0.05).to(torch.bfloat16)
    wkcT = wkc.transpose(1, 2).contiguous()  # [H, KL, NOPE]
    wq = (1.0 + 0.1 * torch.randn(QL, device=dev)).to(torch.bfloat16)
    wkv = (1.0 + 0.1 * torch.randn(KL, device=dev)).to(torch.bfloat16)
    for T in range(1, 9):
        for pre in (0, 1):
            # (rows of larger buffers, as b.qkva / b.q_lat: max tokens x width)
            qkva = (torch.randn(16, QL + KL, device=dev) * (0.3 + trial)).to(torch.bfloat16)
            ts = torch.randperm(NSEQ, device=dev, dtype=torch.int32)[:T].contiguous()
            pos = torch.randint(0, PAGES * BLK, (T,), device=dev, dtype=torch.int32)
            cache0 = torch.randn((NSEQ * PAGES + 1) * BLK, KL, device=dev).to(torch.bfloat16)
            # reference: mla_qkv_norm (q_resid; the latent rows into the cache) + mla_qba
            cref = cache0.clone()
            qres = torch.full((16, QL), float("nan"), device=dev, dtype=torch.bfloat16)
            ops.mla_qkv_norm(P(qres), QL, 0, 0, 0, KL, P(qkva), QL + KL, P(wq), P(wkv), T, QL, KL, eps, S(), P(cref),
                             P(ts), P(pos), P(bt), PAGES, pre)
            ref = torch.full((16, H * KL), float("nan"), device=dev, dtype=torch.bfloat16)
            assert ops.mla_qba(P(qres), QL, P(wqb), P(wkcT), P(ref), H * KL, T, H, S())
            # NQ
            cnq = cache0.clone()
            got = torch.full((16, H * KL), float("nan"), device=dev, dtype=torch.bfloat16)
            assert ops.mla_qba(P(qkva), QL + KL, P(wqb), P(wkcT), P(got), H * KL, T, H, S(), 0, P(wq),
                               qkva.data_ptr() + QL * 2, P(wkv), P(cnq), P(ts), P(pos), P(bt), PAGES, pre, eps)
            torch.cuda.synchronize()
            ncase += 1
            if not torch.equal(got[:T], ref[:T]):
                d = (got[:T] != ref[:T]).sum().item()
                print(f"trial {trial} T={T} pre={pre}: q_lat {d} of {T * H * KL} values differ")
                ok = False
            if not torch.equal(cnq, cref):
                d = (cnq != cref).any(dim=1).sum().item()
                print(f"trial {trial} T={T} pre={pre}: cache rows differ ({d} rows)")
                ok = False
            if not torch.isnan(got[T:].float()).all():
                print(f"trial {trial} T={T}: rows past T written")
                ok = False
print(f"cases: {ncase}")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
