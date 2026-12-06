"""The KDA decode's LP form (kda_split_body.inc LP: this step's projections read from the TP in_proj's Lamport copy) against
the PDL form, at one sequence (the late co instance's G8 form), H 8 / 16, NT 1-4:
1. bitwise: B = 1 chains of 6 steps (replays 0 / 3 / 1 / 2 / 3 / 0 clipped to NT - 1, and a chain from a fresh slot), the
   copies' parity alternating per step as across KDA layers: out, state, conv state, records, draft conv inputs equal;
2. the protocol: before each step the copy of its parity is all sentinel (0xFFFF); after it, its rows' q / k / v / beta
   words are the sentinel again, its f_a / g_a words still the step's, the other copy's f_a / g_a rows 0-3 the sentinel
   and nothing else of either copy touched;
3. a late writer: the decode launched while its copy is still all sentinel, the rows copied in from another stream after
   a ~50 us sleep: the same outputs;
4. the sentinel is never written by the in_proj GEMV (gemv_tma_uneven, the EF / RW 4 / PD 3 form of the TP in_proj) even
   for NaN sums of either sign (its conversions give the canonical NaN 0x7FFF).
Usage: test_kda_lp.py   (GLM5_PKG_DIR selects a frozen package; prints ALL OK / FAILED)"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.environ.get("GLM5_PKG_DIR")
sys.path.insert(0, os.path.join(PKG, "glm5_serve") if PKG else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402

ops = _glm5.ops
dev = "cuda"
P = lambda t: t.data_ptr()  # noqa: E731
S = lambda: torch.cuda.current_stream().cuda_stream  # noqa: E731
D, W, ndr, KREC = 128, 4, 3, 3 * 128 + 4
SENT = -1  # int16 view of 0xFFFF
ok = True


def check(cond, msg):
    global ok
    if not cond:
        ok = False
        print("FAIL:", msg, flush=True)


def inputs(H, NT, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    HD = H * D
    rn = lambda *s, sc=1.0: torch.randn(*s, device=dev, generator=g) * sc  # noqa: E731
    d = dict(conv_w=rn(3 * HD, W, sc=0.3).to(torch.bfloat16), conv_state=rn(1, 3 * HD, W - 1, sc=0.3).to(torch.bfloat16),
             f_b=rn(HD, D, sc=0.05).to(torch.bfloat16), g_b=rn(HD, D, sc=0.05).to(torch.bfloat16), a_log=rn(H, sc=0.1),
             dt_bias=rn(HD, sc=0.1), o_norm=(1 + rn(D, sc=0.1)).to(torch.bfloat16), state=rn(1, H, D, D, sc=0.05),
             rec=rn(1, ndr, H, KREC, sc=0.1), crec=rn(1, ndr, 3 * HD, sc=0.3).to(torch.bfloat16))
    d["rec"][:, :, :, 2 * 128:3 * 128] = torch.rand(1, ndr, H, 128, device=dev, generator=g) * 0.5 + 0.5
    d["rec"][:, :, :, 3 * 128] = torch.rand(1, ndr, H, device=dev, generator=g)
    return d, g


def run(H, NT, d, proj, hs, rp, lp=None, lpfg=None):
    """one decode step on d's tensors (in place); proj: the projections (PDL form) or the copy (LP form, lpfg set)"""
    HD = H * D
    ld = 3 * HD + H + 2 * D
    cu = torch.tensor([0, NT], device=dev, dtype=torch.int32)
    sl = torch.zeros(1, device=dev, dtype=torch.int32)
    out = torch.zeros(NT, HD, device=dev, dtype=torch.bfloat16)
    ops.kda_decode_fused(P(out), P(proj), ld, P(d["conv_w"]), P(d["conv_state"]), P(d["f_b"]), P(d["g_b"]), P(d["a_log"]),
                         P(d["dt_bias"]), P(d["o_norm"]), P(d["state"]), P(cu), P(sl), P(hs), 1, H, D, -5.0, 1e-5, S(), NT,
                         P(rp), P(d["rec"]), P(d["crec"]), ndr, 0, 0, P(lpfg) if lpfg is not None else 0)
    return out


def snapshot(d, out):
    return [x.clone() for x in (out, d["state"], d["conv_state"], d["rec"], d["crec"])]


# 1 + 2: chains
for H in (8, 16):
    HD = H * D
    ld = 3 * HD + H + 2 * D
    FG0 = 3 * HD + H  # the f_a / g_a columns
    for NT in (1, 2, 3, 4):
        if not ops.kda_decode_lp_path(1, H, D, NT, ld, 0):
            print(f"H={H} NT={NT}: LP path not taken here (skipped)")
            continue
        for chain in (1, 2):
            rs = [0, 3, 1, 2, 3, 0] if chain == 1 else [0, 0, 2, 3, 1, 3]
            ref, g = inputs(H, NT, 9000 + 10 * H + NT + 1000 * chain)
            lpd = {k: v.clone() for k, v in ref.items()}
            lp = torch.full((2, 4, ld), 0, dtype=torch.int16, device=dev).fill_(SENT).view(torch.bfloat16)
            bad = 0
            for step in range(6):
                p = step % 2
                proj = (torch.randn(NT, ld, device=dev, generator=g) * 0.5).to(torch.bfloat16)
                hs = torch.tensor([1 if (chain == 1 or step > 0) else 0], device=dev, dtype=torch.int32)
                rp = torch.tensor([min(rs[step], NT - 1)], device=dev, dtype=torch.int32)
                li = lp.view(torch.int16)
                check(bool((li[p] == SENT).all()), f"H={H} NT={NT} chain {chain} step {step}: copy {p} not all sentinel before")
                before_other = li[1 - p].clone()
                lp[p, :NT] = proj  # (the in_proj's role)
                a = snapshot(ref, run(H, NT, ref, proj, hs, rp))
                b = snapshot(lpd, run(H, NT, lpd, lp[p], hs, rp, lpfg=lp[1 - p, 0, FG0:]))
                torch.cuda.synchronize()
                names = ("out", "state", "conv_state", "rec", "crec")
                diff = [n for n, u, v in zip(names, a, b) if not torch.equal(u, v)]
                if diff:
                    bad += 1
                    check(False, f"H={H} NT={NT} chain {chain} step {step}: differ {diff}")
                pi = proj.view(torch.int16)
                check(bool((li[p, :NT, :FG0] == SENT).all()), f"H={H} NT={NT} step {step}: q / k / v / beta not reset")
                check(torch.equal(li[p, :NT, FG0:], pi[:, FG0:]), f"H={H} NT={NT} step {step}: f / g of its copy changed")
                check(bool((li[p, NT:] == SENT).all()), f"H={H} NT={NT} step {step}: rows past NT touched")
                exp_other = before_other.clone()
                exp_other[:, FG0:] = SENT
                check(torch.equal(li[1 - p], exp_other), f"H={H} NT={NT} step {step}: other copy not as expected")
            print(f"H={H} NT={NT} chain {chain}: 6 steps, {bad} differ", flush=True)

# 3: a late writer (the decode polls while its copy is still all sentinel)
torch.cuda._sleep(1000)  # (warm the writer's kernels before any poller runs: lazy module loading)
side = torch.cuda.Stream()
for H, NT in ((16, 4), (8, 2)):
    HD = H * D
    ld = 3 * HD + H + 2 * D
    FG0 = 3 * HD + H
    if not ops.kda_decode_lp_path(1, H, D, NT, ld, 0):
        continue
    ref, g = inputs(H, NT, 4242 + H)
    lpd = {k: v.clone() for k, v in ref.items()}
    proj = (torch.randn(NT, ld, device=dev, generator=g) * 0.5).to(torch.bfloat16)
    hs = torch.ones(1, device=dev, dtype=torch.int32)
    rp = torch.tensor([NT - 1], device=dev, dtype=torch.int32)
    lp = torch.full((2, 4, ld), 0, dtype=torch.int16, device=dev).fill_(SENT).view(torch.bfloat16)
    tmp = torch.empty_like(lp[0, :NT])
    tmp.copy_(proj)  # (warm copy_)
    a = snapshot(ref, run(H, NT, ref, proj, hs, rp))
    torch.cuda.synchronize()
    ev = torch.cuda.Event()
    ev.record()
    with torch.cuda.stream(side):
        side.wait_event(ev)
        torch.cuda._sleep(100000)  # (~50 us at ~1.9 GHz)
        lp[0, :NT].copy_(proj)
    b = snapshot(lpd, run(H, NT, lpd, lp[0], hs, rp, lpfg=lp[1, 0, FG0:]))
    torch.cuda.synchronize()
    diff = [n for n, u, v in zip(("out", "state", "conv_state", "rec", "crec"), a, b) if not torch.equal(u, v)]
    check(not diff, f"late writer H={H} NT={NT}: differ {diff}")
    print(f"late writer H={H} NT={NT}: {'same' if not diff else diff}", flush=True)

# 4: the in_proj GEMV never writes the sentinel (NaN sums of either sign)
N, K, M = 6416, 4096, 4
A = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
Wt = (torch.randn(N, K, device=dev) * 0.05).to(torch.bfloat16)
Wi = Wt.view(torch.int16)
for r, bits in ((0, -1), (1, 0x7FFF), (2, -64), (3, 0x7FC1), (100, -32767)):  # (0xFFFF, 0x7FFF, 0xFFC0, 0x7FC1, 0x8001)
    Wi[r, :] = bits
Wi[5, 7] = -1  # (one NaN element)
Wt[6, :] = float("inf")
Wt[6, 1::2] = float("-inf")  # (inf - inf: NaN)
Dm = torch.zeros(M, N, dtype=torch.bfloat16, device=dev)
ops.gemv_tma_uneven(P(A), K, P(Wt), K, P(Dm), N, False, M, N, K, 148, 32, 32, True, S(), 3, 4)
torch.cuda.synchronize()
nsent = int((Dm.view(torch.int16) == SENT).sum().item())
nnan = int(torch.isnan(Dm.float()).sum().item())
check(nsent == 0 and nnan >= 4 * 5, f"in_proj GEMV: {nsent} sentinel words, {nnan} NaN")
print(f"in_proj GEMV with NaN sums: {nnan} NaN words, {nsent} sentinel words", flush=True)

print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
