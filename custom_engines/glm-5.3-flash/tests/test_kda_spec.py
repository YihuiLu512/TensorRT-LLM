"""Fused KDA decode with several tokens per sequence (MTP verification) and draft rollback by
replay, vs the reference KDA layer. The kernel writes the state after the first (committed)
token and replay records for the drafts; the next step re-applies the accepted drafts."""
import copy
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_kda import (H, D, HD, W, wts, kda, rnd, engine_kda, KdaCache, ops, P, S, report,  # noqa: E402
                      dev, hidden)

conv_w = torch.cat([wts["q_conv1d.weight"], wts["k_conv1d.weight"], wts["v_conv1d.weight"]],
                   0).squeeze(1).contiguous()
w_in = torch.cat([wts["q_proj.weight"], wts["k_proj.weight"], wts["v_proj.weight"], wts["b_proj.weight"],
                  wts["f_a_proj.weight"], wts["g_a_proj.weight"]], 0)
KREC = 3 * 128 + 4


def fused(xs, conv_state, state, slots, replay, ntok, rec, crec, ndr):
    """kda_decode_fused over sequences of ntok tokens each; returns the o_proj output."""
    x = torch.cat(xs, 0)
    B = len(xs)
    proj = F.linear(x, w_in).contiguous()
    cu = torch.arange(0, (B + 1) * ntok, ntok, device=dev, dtype=torch.int32)
    sl = torch.tensor(slots, device=dev, dtype=torch.int32)
    hs = torch.ones(B, device=dev, dtype=torch.int32)
    rp = torch.tensor(replay, device=dev, dtype=torch.int32)
    out = torch.empty(x.shape[0], HD, device=dev, dtype=torch.bfloat16)
    ops.kda_decode_fused(P(out), P(proj), proj.shape[1], P(conv_w), P(conv_state), P(wts["f_b_proj.weight"]),
                         P(wts["g_b_proj.weight"]), P(wts["A_log"]), P(wts["dt_bias"]), P(wts["o_norm.weight"]),
                         P(state), P(cu), P(sl), P(hs), B, H, D, -5.0, 1e-5, S(), ntok, P(rp), P(rec), P(crec),
                         ndr)
    return F.linear(out, wts["o_proj.weight"])


ok = True
for ntok in (2, 3, 4):
    ndr = ntok - 1
    nslots = 3
    conv_state = torch.zeros(nslots, 3 * HD, W - 1, device=dev, dtype=torch.bfloat16)
    state = torch.zeros(nslots, H, D, D, device=dev, dtype=torch.float32)
    rec = torch.zeros(nslots, ndr, H, KREC, device=dev)
    crec = torch.zeros(nslots, ndr, 3 * HD, device=dev, dtype=torch.bfloat16)
    lens = [7, 3, 20]
    xs = [rnd(n, hidden) for n in lens]
    caches = [KdaCache() for _ in lens]
    engine_kda(xs, conv_state, state, list(range(nslots)), [0, 0, 0])
    for i, x in enumerate(xs):
        kda(x, caches[i], {})
    replay = [0] * nslots
    for step in range(4):
        xv = [rnd(ntok, hidden) for _ in range(nslots)]
        out = fused(xv, conv_state, state, list(range(nslots)), replay, ntok, rec, crec, ndr)
        for s in range(nslots):
            prefix = []
            c = caches[s]
            for i in range(ntok):
                c = copy.deepcopy(c)
                r = kda(xv[s][i:i + 1], c, {})
                prefix.append(c)
                ok &= report(f"ntok={ntok} step{step} seq{s} tok{i} out", out[ntok * s + i], r[0], 2e-2)
            # the kernel stores the state / conv window after the first token
            ok &= report(f"ntok={ntok} step{step} seq{s} state after tok0", state[s], prefix[0].state, 1e-2)
            ok &= report(f"ntok={ntok} step{step} seq{s} conv after tok0", conv_state[s], prefix[0].conv, 1e-2)
            a = (s + step) % ntok  # accepted drafts
            caches[s] = prefix[a]
            replay[s] = a
torch.cuda.synchronize()
print("ALL OK" if ok else "FAILURES")
