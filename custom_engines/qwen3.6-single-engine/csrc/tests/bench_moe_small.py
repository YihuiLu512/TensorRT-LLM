"""MoE block at decode T (1-4 decoders x 6 verify rows, MTP draft rows): the engine's small-T paths, timed as a chain
of L blocks in one CUDA graph (us per block = graph time / L, min over replays; arms interleaved per round):

  norm (gemm.add_rmsnorm_quant_mxfp8: xn2 bf16 + its MXFP8 for the dense shared-expert GEMM)
  side4  MXFP4 routed experts (moe.forward, RouteSrc.Gate) + the MXFP8 shared expert on a side stream (gate_up GEMM,
         SiLU-mul -> MXFP8, down GEMM), joined before the combine (main dc23438 at T <= 12 with MXFP4 experts)
  fold4  MXFP4 routed experts with an MXFP4 copy of the shared expert folded in (moe.forward, RouteSrc.GateShared)
  fold8  MXFP8 routed experts, MXFP8 shared expert folded in (main before 8742dbc at T <= 12)
  pfold4 / pfold8  fold4 / fold8 + the expert-history L2 prefetch (FC1 weights) on a side stream forked before the
         norm (moe.prefetch_hist; the engine forks it after the mixer's attention / GDN kernels; the bench replays
         identical routing, so the history is exact: an upper bound of the engine's gain)
  combine (moe.combine_add_rmsnorm_quant_mxfp8)

Block j reads its own MoE input (rows built so that the routing has the skew of real decode routing: per-call
expert popularity + rows of one decoder sharing experts, as the MoE autotuner's synthetic logits, runs/moe-highm)
and uses router gate j % NGATE and weight set j % NSETS (L2-cold weights, as in the 40-layer forward). The graph
chain is the stream order; the data does not flow between blocks. Tactics: the engine's autotune cache dir.

  PYTHONPATH=<dir of _q36k.abi3.so> python3 bench_moe_small.py [--ts 1,2,4,6,12,18,24] [--arms side4,fold4] [--hot]
      [--out f]
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from q36k import gemm, moe, ptr  # noqa: E402

DEV = "cuda"
E, TOPK, H, I, SI = 256, 8, 2048, 512, 512
NGATE, NSETS, L = 40, 3, 40
HOT = False
MXFP8, MXFP4 = moe.Quant.Mxfp8, moe.Quant.Mxfp4
HIST_INTS = moe.HIST_INTS
moe.init()

MAX_T = 64


def u8(n):
    return torch.empty(n, dtype=torch.uint8, device=DEV)


def dense(w, n, k):
    wq, wsf = u8(gemm.mxfp8_weight_bytes(n, k)), u8(gemm.mxfp8_weight_sf_bytes(n, k))
    gemm.prepare_mxfp8_weight(ptr(wq), ptr(wsf), ptr(w.contiguous()), n, k, None)
    return wq, wsf


def sizes(q, e):
    """(w13, w13_sf, w2, w2_sf) bytes of `e` experts of format `q`."""
    return (moe.w13_bytes(e, H, I, q), moe.w13_sf_bytes(e, H, I), moe.w2_bytes(e, H, I, q), moe.w2_sf_bytes(e, H, I))


class Set:
    """257 experts of format q (routed + the shared expert at index 256) and the shared expert's dense MXFP8
    weights (the same bf16 shared expert in every format)."""

    def __init__(self, q, seed):
        g = torch.Generator(device=DEV).manual_seed(seed)
        self.w = [u8(n) for n in sizes(q, E + 1)]
        for lo in range(0, E + 1, 64):  # in chunks: the bf16 staging of 257 experts would be 1.6 GB
            n = min(64, E + 1 - lo)
            gu = (torch.randn(n, 2 * I, H, generator=g, device=DEV) * 0.02).bfloat16()
            dn = (torch.randn(n, H, I, generator=g, device=DEV) * 0.02).bfloat16()
            w13, w13_sf, w2, w2_sf = (b[o:] for b, o in zip(self.w, sizes(q, lo)))
            moe.prepare_w13(w13=ptr(w13), w13_sf=ptr(w13_sf), gate_up=ptr(gu), num_experts=n, hidden=H, inter=I,
                            quant=q, stream=None)
            moe.prepare_w2(w2=ptr(w2), w2_sf=ptr(w2_sf), down=ptr(dn), num_experts=n, hidden=H, inter=I, quant=q,
                           stream=None)
            if lo + n == E + 1:
                self.gu = dense(gu[-1], 2 * SI, H)
                self.dn = dense(dn[-1], H, SI)
        torch.cuda.synchronize()

    def weights(self):
        """The expert-weight keyword arguments of moe.forward."""
        return dict(w13=ptr(self.w[0]), w13_sf=ptr(self.w[1]), w2=ptr(self.w[2]), w2_sf=ptr(self.w[3]))


def decode_rows(t, g, seq_rows=6):
    """MoE input rows with real-decode routing skew: 0.5 * per-call vector + 0.5 * per-decoder vector + row noise
    (logit = x . gate inherits the autotuner's z + 0.5 b + 0.5 s structure)."""
    call = torch.randn(H, generator=g, device=DEV)
    seqs = torch.randn((t + seq_rows - 1) // seq_rows, H, generator=g, device=DEV)
    rows = torch.randn(t, H, generator=g, device=DEV)
    return (rows + 0.5 * call + 0.5 * seqs.repeat_interleave(seq_rows, 0)[:t]).bfloat16()


class Chain:
    def __init__(self, sets, t):
        self.sets, self.t = sets, t
        g = torch.Generator(device=DEV).manual_seed(100 + t)
        # HOT (--hot): every block the same routing (input rows of block 0 on a zero residual: the norm input k * hin
        # normalizes to the same rows; the combine writes a scratch residual), gate and weight set, so the touched
        # experts stay in L2 (the L2-warm bound of the cold chain).
        self.hin = [decode_rows(t, g) for _ in range(L)]
        self.res = (torch.randn(t, H, generator=g, device=DEV) * 4).bfloat16()
        if HOT:
            self.hin = [self.hin[0]] * L
            self.res.zero_()
        self.res_out = self.res.clone() if HOT else self.res
        self.y = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
        self.wn = (torch.randn(H, generator=g, device=DEV) * 0.1).bfloat16()
        self.wg = (torch.randn(H, generator=g, device=DEV) * 0.02).bfloat16()
        self.gates = (torch.randn(NGATE, E, H, generator=g, device=DEV) * 0.02).bfloat16()
        self.xn2 = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
        self.xq, self.xsf = u8(MAX_T * H), u8(gemm.mxfp8_act_sf_max_bytes(MAX_T, H))
        self.sxq, self.sxsf = u8(MAX_T * SI), u8(gemm.mxfp8_act_sf_max_bytes(MAX_T, SI))
        self.sh_gu = torch.empty(t, 2 * SI, dtype=torch.bfloat16, device=DEV)
        self.sh_out = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
        self.gws_bytes = max(gemm.mxfp8_workspace_bytes(MAX_T, 2 * SI, H), gemm.mxfp8_workspace_bytes(MAX_T, H, SI), 1)
        self.gws = u8(self.gws_bytes)
        self.ws_bytes = moe.workspace_bytes(MAX_T, E, TOPK, H, I)
        self.ws = u8(self.ws_bytes)
        self.hist = torch.zeros(L, HIST_INTS, dtype=torch.int32, device=DEV)  # per block (= layer)

    def block(self, j, arm, main, side, ev_fork, ev_join):
        t = self.t
        q = MXFP8 if arm.endswith("8") else MXFP4
        s = self.sets[q][0 if HOT else j % NSETS]
        ms = main.cuda_stream
        prefetch = "fold" in arm and arm.startswith("p")
        if prefetch:  # expert-history L2 prefetch on the side stream, joined before the combine (the engine's order)
            ev_fork.record(main)
            side.wait_event(ev_fork)
            moe.prefetch_hist(hist=ptr(self.hist[j]), w13=ptr(s.w[0]), w13_sf=ptr(s.w[1]), num_tokens=t,
                              num_experts=E + 1, top_k=TOPK, hidden=H, inter=I, quant=q, stream=side.cuda_stream)
            ev_join.record(side)
        gemm.add_rmsnorm_quant_mxfp8(ptr(self.xq), ptr(self.xsf), ptr(self.xn2), ptr(self.res), ptr(self.hin[j]),
                                     ptr(self.wn), t, 2 * SI, H, 1e-6, ms)
        gate = ptr(self.gates[0 if HOT else j % NGATE])
        folded = True
        fwd = dict(out=None, x=ptr(self.xn2), **s.weights(), num_tokens=t, num_experts=E, top_k=TOPK, hidden=H,
                   inter=I, quant=q, workspace=ptr(self.ws), workspace_bytes=self.ws_bytes, stream=ms)
        if "fold" in arm:
            moe.forward(route=moe.RouteSrc.GateShared(gate=gate, hist=ptr(self.hist[j])), **fwd)
            if prefetch:
                main.wait_event(ev_join)
        else:
            folded = False
            ev_fork.record(main)
            side.wait_event(ev_fork)
            ss = side.cuda_stream
            gemm.mxfp8(ptr(self.sh_gu), ptr(self.xq), ptr(self.xsf), ptr(s.gu[0]), ptr(s.gu[1]), t, 2 * SI, H,
                       ptr(self.gws), self.gws_bytes, ss)
            gemm.silu_mul_quant_mxfp8(ptr(self.sxq), ptr(self.sxsf), ptr(self.sh_gu), 2 * SI, t, H, SI, ss)
            gemm.mxfp8(ptr(self.sh_out), ptr(self.sxq), ptr(self.sxsf), ptr(s.dn[0]), ptr(s.dn[1]), t, H, SI,
                       ptr(self.gws), self.gws_bytes, ss)
            ev_join.record(side)
            moe.forward(route=moe.RouteSrc.Gate(gate), **fwd)
            main.wait_event(ev_join)
        moe.combine_add_rmsnorm_quant_mxfp8(
            xq=moe.Mxfp8Out(ptr(self.xq), ptr(self.xsf)), y=ptr(self.y), residual=ptr(self.res_out),
            shared=None if folded else ptr(self.sh_out), x=ptr(self.xn2), w_gate=ptr(self.wg), w_norm=ptr(self.wn),
            num_tokens=t, num_experts=E, top_k=TOPK, hidden=H, inter=I, n_next=12288, eps=1e-6, workspace=ptr(self.ws),
            workspace_bytes=self.ws_bytes, stream=ms)

    def graph(self, arm):
        main, side = torch.cuda.Stream(), torch.cuda.Stream()
        evs = [(torch.cuda.Event(), torch.cuda.Event()) for _ in range(L)]
        main.wait_stream(torch.cuda.current_stream())
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(main):
            self.block(0, arm, main, side, *evs[0])
            main.wait_stream(side)
            with torch.cuda.graph(g, stream=main):
                for j in range(L):
                    self.block(j, arm, main, side, *evs[j])
        torch.cuda.current_stream().wait_stream(main)
        return g

    def touched(self):
        """Mean distinct experts per block (top-k of the router logits of the normalized inputs)."""
        n = 0
        for j, x in enumerate(self.hin):
            s = x.float() + self.res.float()
            xn = s / s.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * (1 + self.wn.float())
            lg = xn @ self.gates[j % NGATE].float().t()
            n += len(torch.unique(lg.topk(TOPK, -1).indices))
        return n / L

    @staticmethod
    def time(g, repeats=9):
        best = float("inf")
        for _ in range(repeats):
            torch.cuda.synchronize()
            st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            st.record()
            g.replay()
            en.record()
            torch.cuda.synchronize()
            best = min(best, st.elapsed_time(en) / L * 1e3)
        return best


def tune(cache, quants):
    shapes = [gemm.Mxfp8TuneShape(2 * SI, H, MAX_T, 0), gemm.Mxfp8TuneShape(H, SI, MAX_T, 0)]
    r = gemm.mxfp8_autotune(shapes, cache, 0)
    for q in quants:
        r = moe.forward_autotune(moe.ForwardTuneShape(E, TOPK, H, I, MAX_T, q), cache, 0)
    print(f"autotune done ({r.points} moe points)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts", default="1,2,4,6,12,18,24")
    ap.add_argument("--arms", default="side4,fold4,fold8")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out")
    ap.add_argument("--hot", action="store_true", help="L2-warm chain: every block the same input, gate and weights")
    a = ap.parse_args()
    global HOT
    HOT = a.hot
    arms = a.arms.split(",")
    quants = sorted({MXFP8 if x.endswith("8") else MXFP4 for x in arms}, key=int)
    home = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.environ.get("HOME", ""), ".cache")
    tune(os.path.join(home, "q36k") if home else None, quants)
    sets = {q: [Set(q, s) for s in range(NSETS)] for q in quants}
    res = []
    for t in [int(v) for v in a.ts.split(",")]:
        c = Chain(sets, t)
        graphs = {}
        for arm in arms:
            try:
                graphs[arm] = c.graph(arm)
            except RuntimeError as ex:
                print(f"T={t}: {arm} unavailable ({ex})", flush=True)
        times = {arm: [] for arm in graphs}
        for _ in range(a.rounds):  # interleaved rounds against node drift
            for arm, g in graphs.items():
                times[arm].append(Chain.time(g))
        row = {"t": t, "experts": c.touched(), "us": times}
        res.append(row)
        print(f"T={t:3d} ({row['experts']:.1f} experts): " +
              "  ".join(f"{arm} {min(v):6.2f}" for arm, v in times.items()) + " us/block", flush=True)
        del c, graphs
    if a.out:
        json.dump({"blocks": L, "sets": NSETS, "results": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
