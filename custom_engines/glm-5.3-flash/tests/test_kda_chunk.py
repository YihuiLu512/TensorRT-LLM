"""Chunked KDA prefill vs the token-recurrent kernel (multi-sequence, with initial state)."""
import os, sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
import _glm5
from test_ops import P, S, report
ops = _glm5.ops
dev = "cuda"
torch.manual_seed(0)
H, D = 8, 128
HD = H * D
lens = [1, 63, 64, 65, 300, 1000]
has = [0, 1, 0, 1, 1, 0]
B = len(lens)
T = sum(lens)
cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32)
qkv = (torch.randn(T, 3 * HD, device=dev) * 0.5).to(torch.bfloat16)
beta = (torch.randn(T, H + 7, device=dev)).to(torch.bfloat16)   # ld_beta = H + 7
g1 = (torch.randn(T, HD, device=dev) * 2).to(torch.bfloat16)
a_log = torch.randn(H, device=dev) * 0.5
dt_bias = torch.randn(HD, device=dev) * 0.5
slots = torch.arange(B, dtype=torch.int32, device=dev)
st0 = torch.randn(B, H, D, D, device=dev) * 0.1
chunks, seq_chunks = [], [0]
for b in range(B):
    for t in range(int(cu[b]), int(cu[b + 1]), 64):
        chunks.append((t, min(64, int(cu[b + 1]) - t)))
    seq_chunks.append(len(chunks))
chunks_t = torch.tensor(chunks, dtype=torch.int32, device=dev)
seqc = torch.tensor(seq_chunks, dtype=torch.int32, device=dev)
cu_d = cu.to(dev)
hs = torch.tensor(has, dtype=torch.int32, device=dev)
scratch = torch.empty(ops.kda_chunk_scratch_floats(len(chunks), H), device=dev)
o_ref = torch.empty(T, HD, device=dev, dtype=torch.bfloat16)
o_chk = torch.empty_like(o_ref)
s_ref, s_chk = st0.clone(), st0.clone()
ops.kda_recurrent(P(o_ref), P(qkv), P(beta), H + 7, P(g1), P(a_log), P(dt_bias), P(s_ref), P(cu_d),
                  P(slots), P(hs), B, H, D, -5.0, S())
ops.kda_chunked(P(o_chk), P(qkv), P(beta), H + 7, P(g1), P(a_log), P(dt_bias), P(s_chk), P(cu_d),
                P(slots), P(hs), P(chunks_t), P(seqc), len(chunks), P(scratch), B, H, D, -5.0, S())
torch.cuda.synchronize()
ok = True
for b in range(B):
    a, e = int(cu[b]), int(cu[b + 1])
    ok &= report(f"chunked out seq{b} len={lens[b]} has_state={has[b]}", o_chk[a:e], o_ref[a:e], 1e-2)
    # tensor-core state pass: bf16 MMA operands (as in the FLA reference kernels) -> ~2.4e-3
    # relative rounding, bounded (independent of length); GLM_KDA_STATE_FP32=1 gives ~1e-5
    ok &= report(f"chunked state seq{b}", s_chk[b], s_ref[b], 5e-3)
# tensor-core prep (TF32, re-centered decays, blocked T^-1; compact blocks) vs the fp32 scalar
# prep: every component of every chunk, relative to the block's largest entry
C, Dh = 64, D
CD = C * Dh
old_blk = 5 * CD + C * C + Dh  # fp32 W | U0 | Qh | Kd | M | eG, then bf16 W | Kd^T
new_blk = CD + Dh + (4 * CD + C * C) // 2  # fp32 U0 | eG, then bf16 W | Kd^T | Qh | M | U
outs = []
for impl, blk in ((0, old_blk), (1, new_blk)):
    scr = torch.zeros_like(scratch)
    ops.kda_chunked(P(o_chk), P(qkv), P(beta), H + 7, P(g1), P(a_log), P(dt_bias), P(s_chk), P(cu_d),
                    P(slots), P(hs), P(chunks_t), P(seqc), len(chunks), P(scr), B, H, D, -5.0, S(),
                    impl=impl)
    outs.append(scr[: len(chunks) * H * blk].view(len(chunks) * H, blk))
torch.cuda.synchronize()
old, new = outs
old16 = old[:, 4 * CD + C * C + Dh:].contiguous().view(torch.bfloat16).float()
new16 = new[:, CD + Dh:].contiguous().view(torch.bfloat16).float()
pairs = {"U0": (old[:, CD:2 * CD], new[:, :CD]),
         "eG": (old[:, 4 * CD + C * C:4 * CD + C * C + Dh], new[:, CD:CD + Dh]),
         "W (bf16)": (old16[:, :CD], new16[:, :CD]),
         "Kd^T (bf16)": (old16[:, CD:2 * CD], new16[:, CD:2 * CD]),
         "Qh (bf16)": (old[:, 2 * CD:3 * CD], new16[:, 2 * CD:3 * CD]),
         "M (bf16)": (old[:, 4 * CD:4 * CD + C * C], new16[:, 3 * CD:3 * CD + C * C])}
for name, (ref, got) in pairs.items():
    err = ((got - ref).abs().amax(1) / ref.abs().amax(1).clamp_min(1e-20)).max().item()
    print(f"prep {name}: max relative difference {err:.2e}")
    ok &= err < 2e-2
print("ALL OK" if ok else "FAILURES")
