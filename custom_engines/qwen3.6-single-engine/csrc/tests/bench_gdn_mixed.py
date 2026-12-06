"""GDN of a mixed step (decode/verify sequences + prefill chunks) on one stream vs forked onto two streams.

  PYTHONPATH=<dir of _q36k.abi3.so> python3 bench_gdn_mixed.py [--out results.json] [--cases "1500;2x800;..."]

Per case: B decode sequences of T tokens (pending counts 1..T, as after a verify step) and prefill chunks of the
given lengths starting at position --pos0 with the engine's checkpoint pattern (last crossed boundary only), both
writing the MXFP8 out_proj input of one [td + tp]-row step. The state pools rotate over enough copies ("layers")
that L2 holds none of a call's states. Modes (us per layer, CUDA events over --layers back-to-back layers):
  seq        decode, then prefill, one stream (the engine before the fork)
  fork_pf    prefill on a high-priority side stream (launched first), decode on the main stream
  fork_conv  as fork_pf, the decode waits for the prefill's conv launch (conv_done event; the engine since PrefillMixed)
  fork_dec   decode on a side stream, prefill on the main stream
Each fork mode is checked bitwise against seq (MXFP8 output and final states).
"""
import argparse
import contextlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from q36k import gdn
from test_gdn import (BA, CONV_ROWS, DECODE, OUT_PROJ_N, QKVZ, TACTICS, Pools, QBuf, Weights, force_tactic, i32,  # noqa
                      make_batch, vptr, dec_ba)

DEV = "cuda"


def case(W, B, lens, pos0, layers, T, modes):
    td, tp = B * T, sum(lens)
    rows = td + tp
    n = len(lens)
    gen = torch.Generator(device=DEV).manual_seed(rows)
    qkvz = torch.randn(rows, QKVZ, device=DEV, generator=gen).bfloat16()
    ba = torch.randn(rows, BA, device=DEV, generator=gen).bfloat16()
    # slots: decode 0..B-1, prefill B..B+n-1
    pools = []
    g = torch.Generator().manual_seed(7)
    ncommit = torch.randint(1, T + 1, (B + n,), generator=g, dtype=torch.int32)
    ncommit[B:] = 0
    for _ in range(layers):
        P = Pools(B + n)
        P.ssm.normal_(0, 0.05)
        P.conv.normal_()
        pools.append(P)
    # decode batch
    cu_d = i32([i * T for i in range(B + 1)])
    pos_d = torch.cat([torch.arange(50000 + 300 * i, 50000 + 300 * i + T, dtype=torch.int32) for i in range(B)])
    # prefill batch (positions continue the decode rows' array: one positions array for the whole step)
    cu_p_l = [td]
    for L in lens:
        cu_p_l.append(cu_p_l[-1] + L)
    pos_p = torch.cat([torch.arange(pos0 + 7000 * i, pos0 + 7000 * i + L, dtype=torch.int32) for i, L in enumerate(lens)])
    positions = torch.cat([pos_d, pos_p]).to(DEV)
    starts, dsts = [], []
    for i, L in enumerate(lens):
        p = pos0 + 7000 * i
        nb = (p + L) // 128 - p // 128
        starts.append(len(dsts))
        dsts += ([-1] * (nb - 1) + [B + i]) if nb else []
    ck_start, ck_dst = i32(starts), i32(dsts + [-1])
    bd, kd = make_batch(cu_d, positions, i32(list(range(B))))
    bp, kp = make_batch(i32(cu_p_l), positions, i32(list(range(B, B + n))), ck_start, ck_dst)
    wsb = gdn.prefill_workspace_bytes(n, tp)
    gws = torch.empty(wsb, dtype=torch.uint8, device=DEV)
    mix = torch.empty(rows, 4096, dtype=torch.bfloat16, device=DEV)
    qb = QBuf(rows)
    main = torch.cuda.current_stream()
    side_hi = torch.cuda.Stream(priority=-100)  # clamped to the highest priority
    side = torch.cuda.Stream()

    def dec(P, s):
        DECODE(out=None, ld_out=4096, quant=qb.arg(), state=P.state(), ckpt=P.ckpt(), qkvz=vptr(qkvz), ld_qkvz=QKVZ,
               **dec_ba(ba), params=vptr(W.params), batch=bd, num_commit=vptr(P.n_commit), num_seqs=B, max_q_len=T,
               stream=s.cuda_stream)

    def pre(P, s, conv_done=None):
        gdn.prefill(out=vptr(mix), ld_out=4096, quant=qb.arg(), state=P.state(), ckpt=P.ckpt(),
                    num_commit=vptr(P.n_commit), qkvz=vptr(qkvz), ld_qkvz=QKVZ, ba=vptr(ba), ld_ba=BA,
                    params=vptr(W.params), batch=bp, num_seqs=n, row0=td, num_rows=tp,
                    conv_done=None if conv_done is None else conv_done.cuda_event, workspace=vptr(gws),
                    workspace_bytes=wsb, stream=s.cuda_stream)

    def reset():
        for P in pools:
            P.n_commit.copy_(ncommit)

    def run(mode):
        with_conv = mode == "fork_conv"
        for P in pools:
            if mode == "seq":
                dec(P, main)
                pre(P, main)
            else:
                first, second = (side, main) if mode == "fork_dec" else (side_hi, main)
                ev = torch.cuda.Event()
                ev.record(main)
                first.wait_event(ev)
                if mode == "fork_dec":
                    dec(P, first)
                    pre(P, second)
                else:
                    conv = torch.cuda.Event() if with_conv else None
                    if conv is not None:
                        conv.record(first)  # creates the event; gdn.prefill re-records it after the conv
                    pre(P, first, conv)
                    if conv is not None:
                        second.wait_event(conv)
                    dec(P, second)
                done = torch.cuda.Event()
                done.record(first)
                main.wait_event(done)

    res = {"B": B, "T": T, "lens": lens, "pos0": pos0, "layers": layers}
    ref = None
    init = (pools[0].ssm.clone(), pools[0].conv.clone(), pools[0].pend.clone())
    for mode in modes:
        # correctness: same inputs -> bitwise same output and states
        for P in pools:
            P.ssm.copy_(init[0])
            P.conv.copy_(init[1])
            P.pend.copy_(init[2])
            P.ck_ssm.zero_()
        reset()
        run(mode)
        torch.cuda.synchronize()
        got = (qb.xq.clone(), qb.xsf.clone(), pools[0].ssm.clone(), pools[0].ck_ssm.clone())
        if ref is None:
            ref = got
        else:
            res[f"{mode}_bitwise"] = all(torch.equal(a, b) for a, b in zip(ref, got))
        best = float("inf")
        for _ in range(5):
            reset()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            s.record()
            run(mode)
            e.record()
            torch.cuda.synchronize()
            best = min(best, s.elapsed_time(e) * 1e3 / layers)
        res[f"{mode}_us"] = round(best, 1)
    # parts alone
    for name, fn in (("decode_us", lambda P: dec(P, main)), ("prefill_us", lambda P: pre(P, main))):
        best = float("inf")
        for _ in range(5):
            reset()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            s.record()
            for P in pools:
                fn(P)
            e.record()
            torch.cuda.synchronize()
            best = min(best, s.elapsed_time(e) * 1e3 / layers)
        res[name] = round(best, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--B", type=int, default=70)
    ap.add_argument("--T", type=int, default=6, help="verify rows per decode sequence (1 + MTP drafts)")
    ap.add_argument("--pos0", type=int, default=40000)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--cases", default="300;700;1000;1500;2000;3000;2x800;2x1500;3x700;4x300;4x700;300,2500")
    ap.add_argument("--paths", default="auto",
                    help="prefill paths (comma list of auto,ours,fi,fi-vs2; forced via the q36k test hook)")
    ap.add_argument("--modes", default="seq,fork_pf,fork_conv,fork_dec",
                    help="comma list; the first is the bitwise reference of the others")
    args = ap.parse_args()
    gdn.init()
    W = Weights()
    out = []
    for c in args.cases.split(";"):
        if "x" in c:
            k, L = c.split("x")
            lens = [int(L)] * int(k)
        else:
            lens = [int(x) for x in c.split(",")]
        for pname in args.paths.split(","):
            with contextlib.nullcontext() if pname == "auto" else force_tactic(TACTICS[pname]):
                r = case(W, args.B, lens, args.pos0, args.layers, args.T, args.modes.split(","))
            r["tokens"] = sum(lens)
            r["path"] = pname
            print(json.dumps(r), flush=True)
            out.append(r)
    if args.out:
        json.dump({"device": torch.cuda.get_device_name(), "sms": torch.cuda.get_device_properties(0).multi_processor_count,
                   "results": out}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
