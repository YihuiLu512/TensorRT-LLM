"""KDA kernels (conv, recurrence, gated norm) vs the reference KDA layer, multi-sequence."""
import os, sys
import torch
import torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
sys.path.insert(0, os.path.join(ROOT, "reference"))
import _glm5
from ref_model import KDA, KdaCache
from test_ops import P, S, report, FakeCk
ops = _glm5.ops
dev = "cuda"
torch.manual_seed(0)
H, D, hidden, W = 8, 128, 4096, 4
HD = H * D

class Cfg:
    kda_heads, kda_head_dim, kda_conv, kda_lower_bound, rms_eps = H, D, W, -5.0, 1e-5

def rnd(*s, scale=1.0):
    return (torch.randn(*s, device=dev) * scale).to(torch.bfloat16)

wts = {
    "q_proj.weight": rnd(HD, hidden, scale=hidden ** -0.5), "k_proj.weight": rnd(HD, hidden, scale=hidden ** -0.5),
    "v_proj.weight": rnd(HD, hidden, scale=hidden ** -0.5), "b_proj.weight": rnd(H, hidden, scale=hidden ** -0.5),
    "f_a_proj.weight": rnd(D, hidden, scale=hidden ** -0.5), "f_b_proj.weight": rnd(HD, D, scale=D ** -0.5),
    "g_a_proj.weight": rnd(D, hidden, scale=hidden ** -0.5), "g_b_proj.weight": rnd(HD, D, scale=D ** -0.5),
    "q_conv1d.weight": rnd(HD, 1, W, scale=0.5), "k_conv1d.weight": rnd(HD, 1, W, scale=0.5),
    "v_conv1d.weight": rnd(HD, 1, W, scale=0.5), "A_log": torch.randn(H, device=dev) * 0.5,
    "dt_bias": torch.randn(HD, device=dev) * 0.5, "o_norm.weight": rnd(D),
    "o_proj.weight": rnd(hidden, HD, scale=HD ** -0.5),
}
kda = KDA(FakeCk(wts), "", Cfg, dev)

def engine_kda(xs, conv_state, state, slots, has_state):
    """Run the engine kernels on packed sequences xs (list of [t, hidden])."""
    x = torch.cat(xs, 0)
    T = x.shape[0]
    lens = [t.shape[0] for t in xs]
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device=dev, dtype=torch.int32)
    B = len(xs)
    sl = torch.tensor(slots, device=dev, dtype=torch.int32)
    hs = torch.tensor(has_state, device=dev, dtype=torch.int32)
    w_in = torch.cat([wts["q_proj.weight"], wts["k_proj.weight"], wts["v_proj.weight"], wts["b_proj.weight"],
                      wts["f_a_proj.weight"], wts["g_a_proj.weight"]], 0)
    proj = F.linear(x, w_in)  # [T, 3HD + H + 2D]
    N_in = proj.shape[1]
    fa = proj[:, 3 * HD + H: 3 * HD + H + D]
    ga = proj[:, 3 * HD + H + D:]
    g1 = F.linear(fa, wts["f_b_proj.weight"])
    g2 = F.linear(ga, wts["g_b_proj.weight"])
    conv_w = torch.cat([wts["q_conv1d.weight"], wts["k_conv1d.weight"], wts["v_conv1d.weight"]], 0).squeeze(1).contiguous()
    conv_out = torch.empty(T, 3 * HD, device=dev, dtype=torch.bfloat16)
    ops.kda_conv(P(conv_out), P(proj), N_in, P(conv_w), P(conv_state), P(cu), P(sl), P(hs), B, 3 * HD, W, S(), T)
    o = torch.empty(T, HD, device=dev, dtype=torch.bfloat16)
    beta = proj[:, 3 * HD:]
    ops.kda_recurrent(P(o), P(conv_out), P(beta), N_in, P(g1), P(wts["A_log"]), P(wts["dt_bias"]), P(state),
                      P(cu), P(sl), P(hs), B, H, D, -5.0, S())
    on = torch.empty_like(o)
    ops.kda_out_norm(P(on), P(o), P(g2), P(wts["o_norm.weight"]), T, H, D, 1e-5, S())
    return o, F.linear(on, wts["o_proj.weight"])

nslots = 4
conv_state = torch.zeros(nslots, 3 * HD, W - 1, device=dev, dtype=torch.bfloat16)
state = torch.zeros(nslots, H, D, D, device=dev, dtype=torch.float32)
lens1 = [5, 1, 37]
xs1 = [rnd(n, hidden) for n in lens1]
caches = [KdaCache() for _ in lens1]
ok = True
# step 1: fresh sequences in slots 2, 0, 3
o_e, out_e = engine_kda(xs1, conv_state, state, [2, 0, 3], [0, 0, 0])
for i, x in enumerate(xs1):
    d = {}
    ref = kda(x, caches[i], d)
    off = sum(lens1[:i])
    ok &= report(f"kda core step1 seq{i}", o_e[off: off + lens1[i]].view(-1, H, D), d["kda_core"], 2e-2)
    ok &= report(f"kda out step1 seq{i}", out_e[off: off + lens1[i]], ref, 2e-2)
# step 2: continue (decode-like and chunk) with existing state
lens2 = [1, 3, 1]
xs2 = [rnd(n, hidden) for n in lens2]
o_e, out_e = engine_kda(xs2, conv_state, state, [2, 0, 3], [1, 1, 1])
for i, x in enumerate(xs2):
    d = {}
    ref = kda(x, caches[i], d)
    off = sum(lens2[:i])
    ok &= report(f"kda core step2 seq{i}", o_e[off: off + lens2[i]].view(-1, H, D), d["kda_core"], 2e-2)
    ok &= report(f"kda out step2 seq{i}", out_e[off: off + lens2[i]], ref, 2e-2)
torch.cuda.synchronize()
# 8-channel conv kernel == per-channel kernel, bitwise: runs of 16 tokens crossing sequences
# (empty ones included), fresh and continued states, tokens after an offset (decode rows first)
C, ld = 3 * HD, 3 * HD + 40
lens3 = [3, 0, 17, 1, 40, 16, 5]
has3 = [1, 0, 0, 1, 1, 0, 1]
B3, T3, off3 = len(lens3), sum(lens3), 7
cu3 = torch.tensor([off3] + list(off3 + torch.tensor(lens3).cumsum(0)), device=dev, dtype=torch.int32)
inp = rnd(off3 + T3, ld)
cw = rnd(C, W, scale=0.5)
cst = rnd(B3 + 2, C, W - 1)
sl3 = torch.tensor([5, 0, 2, 1, 6, 3, 4], device=dev, dtype=torch.int32)
hs3 = torch.tensor(has3, device=dev, dtype=torch.int32)
outs = []
for impl in (0, 1):
    out = torch.zeros(off3 + T3, C, device=dev, dtype=torch.bfloat16)
    cs = cst.clone()
    ops.kda_conv(P(out), P(inp), ld, P(cw), P(cs), P(cu3), P(sl3), P(hs3), B3, C, W, S(), T3,
                 t_begin=off3, impl=impl)
    outs.append((out, cs))
torch.cuda.synchronize()
same = torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])
print(f"conv 8-channel vs per-channel: {'identical' if same else 'DIFFERENT'}")
ok &= same
print("ALL OK" if ok else "FAILURES")
