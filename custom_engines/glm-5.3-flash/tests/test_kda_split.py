"""kda_decode_fused's column-split forms (GLM_KDA_SPLIT=2: a cluster of 4 / 2 CTAs per head while B x H x 4 / 2
fit on the SMs; the default 1 takes only the 4-CTA one) vs the one-CTA-per-head form (GLM_KDA_SPLIT=0) on identical
inputs: B 1..4 sequences, H 8 / 16 / 64
local heads, 1..4 tokens per sequence, 0..3 replayed drafts, fresh and continuing slots. The state dot products
are summed in another order, so the state (fp32), the outputs (bf16) and the replay records' u (the drafts' update
vectors, from each form's token pass) may differ in the last bits; the conv windows, draft inputs and the records'
k / decay / beta must be bitwise equal.
Usage: test_kda_split.py   (runs both forms in child processes and compares)"""
import os
import subprocess
import sys

import torch

CASES = [(B, H, NT) for H in (8, 16, 64) for B in (1, 2, 3, 4) for NT in (1, 2, 3, 4)]


def dump(path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_ops import P, S, ops  # noqa: E402
    dev = "cuda"
    D, W, ndr, KREC = 128, 4, 3, 3 * 128 + 4
    res = {}
    for (B, H, NT) in CASES:
        g = torch.Generator(device=dev).manual_seed(1000 * B + 10 * H + NT)
        HD = H * D
        ld = 3 * HD + H + 2 * D
        rn = lambda *s, sc=1.0: torch.randn(*s, device=dev, generator=g) * sc  # noqa: E731
        proj = rn(B * NT, ld, sc=0.5).to(torch.bfloat16)
        conv_w = rn(3 * HD, W, sc=0.3).to(torch.bfloat16)
        conv_state = rn(B, 3 * HD, W - 1, sc=0.3).to(torch.bfloat16)
        f_b = rn(HD, D, sc=0.05).to(torch.bfloat16)
        g_b = rn(HD, D, sc=0.05).to(torch.bfloat16)
        a_log = rn(H, sc=0.1)
        dt_bias = rn(HD, sc=0.1)
        o_norm = (1 + rn(D, sc=0.1)).to(torch.bfloat16)
        state = rn(B, H, D, D, sc=0.05)
        rec = rn(B, ndr, H, KREC, sc=0.1)
        rec[:, :, :, 2 * 128:3 * 128] = torch.rand(B, ndr, H, 128, device=dev, generator=g) * 0.5 + 0.5  # decays
        rec[:, :, :, 3 * 128] = torch.rand(B, ndr, H, device=dev, generator=g)                          # betas
        crec = rn(B, ndr, 3 * HD, sc=0.3).to(torch.bfloat16)
        out = torch.zeros(B * NT, HD, device=dev, dtype=torch.bfloat16)
        cu = torch.arange(0, (B + 1) * NT, NT, device=dev, dtype=torch.int32)
        sl = torch.arange(B, device=dev, dtype=torch.int32)
        hs = torch.tensor([1 if b != 1 else 0 for b in range(B)], device=dev, dtype=torch.int32)  # seq 1 fresh
        rp = torch.tensor([b % 4 for b in range(B)], device=dev, dtype=torch.int32)
        ops.kda_decode_fused(P(out), P(proj), ld, P(conv_w), P(conv_state), P(f_b), P(g_b), P(a_log),
                             P(dt_bias), P(o_norm), P(state), P(cu), P(sl), P(hs), B, H, D, -5.0, 1e-5, S(),
                             NT, P(rp), P(rec), P(crec), ndr, 0, 0)
        torch.cuda.synchronize()
        res[(B, H, NT)] = [x.cpu() for x in (out, state, conv_state, rec, crec)]
    torch.save(res, path)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "dump":
        dump(sys.argv[2])
        return
    tmp = os.environ.get("TMPDIR", "/tmp")
    paths = {}
    for v in ("0", "2"):
        paths[v] = os.path.join(tmp, f"kda_split_{v}_{os.getpid()}.pt")
        env = dict(os.environ, GLM_KDA_SPLIT=v)
        subprocess.run([sys.executable, os.path.abspath(__file__), "dump", paths[v]], env=env, check=True)
    a, b = torch.load(paths["0"]), torch.load(paths["2"])
    ok = True
    for key in CASES:
        oa, sa, ca, ra, cra = a[key]
        ob, sb, cb, rb, crb = b[key]
        ua, ub = ra[..., 128:256].clone(), rb[..., 128:256].clone()  # u: compared with a tolerance
        ra, rb = ra.clone(), rb.clone()
        ra[..., 128:256] = 0
        rb[..., 128:256] = 0
        exact = torch.equal(ca, cb) and torch.equal(ra, rb) and torch.equal(cra, crb)
        urel = ((ua - ub).norm() / ua.norm().clamp_min(1e-30)).item()
        srel = max(((sa - sb).norm() / sa.norm()).item(), urel)
        odiff = (oa.float() - ob.float()).abs()
        omis = (odiff > 0).float().mean().item()
        orel = (odiff.norm() / oa.float().norm().clamp_min(1e-30)).item()
        good = exact and srel < 1e-5 and orel < 5e-3
        ok &= good
        print(f"{'OK ' if good else 'BAD'} B={key[0]} H={key[1]:2d} NT={key[2]}: conv/records exact {exact}, "
              f"state rel {srel:.2e}, out mismatch {omis:.2e} rel {orel:.2e}", flush=True)
    for p in paths.values():
        os.remove(p)
    print("ALL OK" if ok else "FAILURES")


if __name__ == "__main__":
    main()
