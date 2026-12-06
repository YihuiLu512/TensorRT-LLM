"""MoE block at decode T with the shared expert as separate GEMMs on a side stream (the engine's path above
--shared-fold-max-t) vs folded into the routed experts (moe.forward with RouteSrc.GateShared). Run on a GPU node under
--gpu-lock:

  PYTHONPATH=<dir of _q36k.abi3.so> python3 bench_shared_fold.py [--ts 1,2,4,5,6,12,18,24,30,64,330] [--quant 1]
      [--out results.json]

One CUDA graph replays a chain of L MoE blocks as the engine runs them (us per block = graph time / L, min over
replays):
  norm (gemm.add_rmsnorm_quant_mxfp8: xn2 bf16 + its MXFP8 for the shared gate_up GEMM)
  unfolded: fork -> side stream: shared gate_up GEMM, SiLU-mul -> MXFP8, down GEMM; main: moe.forward
            (RouteSrc.Gate, out = None); join
  folded:   moe.forward (RouteSrc.GateShared)
  combine (moe.combine_add_rmsnorm_quant_mxfp8: its bf16 output is the next block's norm input)
Block j uses router gate j % 16 and expert set j % NSETS (NSETS = 3 copies of 257 experts + the shared
expert's dense MXFP8 weights, ~2.6 GB: L2-cold weights as in the 40-layer forward). Random weights and inputs: the
routing is near uniform, so more experts are touched than with real routing at the same T (runs/moe-highm).
The dense GEMM and MoE tactics come from the startup autotuners (engine cache dir, $HOME/.cache/q36k).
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
NGATE, NSETS, L = 16, 3, 32
moe.init()

MAX_T = 64  # set from --ts
Q = moe.Quant.Mxfp8  # expert format (--quant)


def sizes(e):
    """(w13, w13_sf, w2, w2_sf) bytes of `e` experts of format Q."""
    return (moe.w13_bytes(e, H, I, Q), moe.w13_sf_bytes(e, H, I), moe.w2_bytes(e, H, I, Q), moe.w2_sf_bytes(e, H, I))


def u8(n):
    return torch.empty(n, dtype=torch.uint8, device=DEV)


class Set:
    """257 experts (MXFP8 or MXFP4) (routed + shared at index 256) and the shared expert's dense MXFP8 weights."""

    def __init__(self, seed):
        g = torch.Generator(device=DEV).manual_seed(seed)
        self.w = [u8(n) for n in sizes(E + 1)]
        for lo in range(0, E + 1, 64):  # in chunks: the bf16 staging of 257 experts would be 1.6 GB
            n = min(64, E + 1 - lo)
            gu = (torch.randn(n, 2 * I, H, generator=g, device=DEV) * 0.02).bfloat16()
            dn = (torch.randn(n, H, I, generator=g, device=DEV) * 0.02).bfloat16()
            w13, w13_sf, w2, w2_sf = (b[o:] for b, o in zip(self.w, sizes(lo)))
            moe.prepare_w13(w13=ptr(w13), w13_sf=ptr(w13_sf), gate_up=ptr(gu), num_experts=n, hidden=H, inter=I,
                            quant=Q, stream=None)
            moe.prepare_w2(w2=ptr(w2), w2_sf=ptr(w2_sf), down=ptr(dn), num_experts=n, hidden=H, inter=I, quant=Q,
                           stream=None)
            if lo + n == E + 1:  # the shared expert, also as dense weights
                self.gu = self.dense(gu[-1], 2 * SI, H)
                self.dn = self.dense(dn[-1], H, SI)
        torch.cuda.synchronize()

    @staticmethod
    def dense(w, n, k):
        wq, wsf = u8(gemm.mxfp8_weight_bytes(n, k)), u8(gemm.mxfp8_weight_sf_bytes(n, k))
        gemm.prepare_mxfp8_weight(ptr(wq), ptr(wsf), ptr(w.contiguous()), n, k, None)
        return wq, wsf, n, k

    def weights(self):
        """The expert-weight keyword arguments of moe.forward."""
        return dict(w13=ptr(self.w[0]), w13_sf=ptr(self.w[1]), w2=ptr(self.w[2]), w2_sf=ptr(self.w[3]))


class Chain:
    def __init__(self, sets, t):
        self.sets, self.t = sets, t
        g = torch.Generator(device=DEV).manual_seed(100 + t)
        self.h = torch.randn(t, H, generator=g, device=DEV).bfloat16()
        self.h0 = self.h.clone()
        self.res = (torch.randn(t, H, generator=g, device=DEV) * 4).bfloat16()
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

    def block(self, j, folded, main, side, ev_fork, ev_join):
        t, s = self.t, self.sets[j % len(self.sets)]
        ms = main.cuda_stream
        gemm.add_rmsnorm_quant_mxfp8(ptr(self.xq), ptr(self.xsf), ptr(self.xn2), None, ptr(self.h), ptr(self.wn),
                                     t, 2 * SI, H, 1e-6, ms)
        gate = ptr(self.gates[j % NGATE])
        fwd = dict(out=None, x=ptr(self.xn2), **s.weights(), num_tokens=t, num_experts=E, top_k=TOPK, hidden=H,
                   inter=I, quant=Q, workspace=ptr(self.ws), workspace_bytes=self.ws_bytes, stream=ms)
        if folded:
            moe.forward(route=moe.RouteSrc.GateShared(gate=gate, hist=None), **fwd)
        else:
            ev_fork.record(main)
            side.wait_event(ev_fork)
            ss = side.cuda_stream
            gwq, gwsf, gn, gk = s.gu
            gemm.mxfp8(ptr(self.sh_gu), ptr(self.xq), ptr(self.xsf), ptr(gwq), ptr(gwsf), t, gn, gk, ptr(self.gws),
                       self.gws_bytes, ss)
            dwq, dwsf, dn, dk = s.dn
            gemm.silu_mul_quant_mxfp8(ptr(self.sxq), ptr(self.sxsf), ptr(self.sh_gu), 2 * SI, t, dn, SI, ss)
            gemm.mxfp8(ptr(self.sh_out), ptr(self.sxq), ptr(self.sxsf), ptr(dwq), ptr(dwsf), t, dn, dk, ptr(self.gws),
                       self.gws_bytes, ss)
            ev_join.record(side)
            # the engine's routed call (s.weights() holds 257 experts; the routed call reads the first 256)
            moe.forward(route=moe.RouteSrc.Gate(gate), **fwd)
            main.wait_event(ev_join)
        moe.combine_add_rmsnorm_quant_mxfp8(
            xq=moe.Mxfp8Out(ptr(self.xq), ptr(self.xsf)), y=ptr(self.h), residual=ptr(self.res),
            shared=None if folded else ptr(self.sh_out), x=ptr(self.xn2), w_gate=ptr(self.wg), w_norm=ptr(self.wn),
            num_tokens=t, num_experts=E, top_k=TOPK, hidden=H, inter=I, n_next=12288, eps=1e-6, workspace=ptr(self.ws),
            workspace_bytes=self.ws_bytes, stream=ms)

    def time(self, folded, repeats=9):
        main, side = torch.cuda.Stream(), torch.cuda.Stream()
        evs = [(torch.cuda.Event(), torch.cuda.Event()) for _ in range(L)]
        main.wait_stream(torch.cuda.current_stream())
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(main):
            self.block(0, folded, main, side, *evs[0])
            main.wait_stream(side)
            with torch.cuda.graph(g, stream=main):
                for j in range(L):
                    self.block(j, folded, main, side, *evs[j])
        torch.cuda.current_stream().wait_stream(main)
        best = float("inf")
        for _ in range(repeats):
            self.h.copy_(self.h0)
            torch.cuda.synchronize()
            st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            st.record()
            g.replay()
            en.record()
            torch.cuda.synchronize()
            best = min(best, st.elapsed_time(en) / L * 1e3)
        return best


def tune(cache):
    shapes = [gemm.Mxfp8TuneShape(2 * SI, H, MAX_T, 0), gemm.Mxfp8TuneShape(H, SI, MAX_T, 0)]
    r = gemm.mxfp8_autotune(shapes, cache, 0)
    print(f"gemm autotune: {r.points} points, {r.measured} measured", flush=True)
    r = moe.forward_autotune(moe.ForwardTuneShape(E, TOPK, H, I, MAX_T, Q), cache, 0)
    print(f"moe autotune: {r.points} points, {r.measured} measured", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts", default="1,2,3,4,5,6,12,18,24,30,32")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out")
    ap.add_argument("--quant", type=int, default=0, help="routed-expert format: 0 = MXFP8, 1 = MXFP4")
    a = ap.parse_args()
    global MAX_T, Q
    Q = moe.Quant.Mxfp4 if a.quant else moe.Quant.Mxfp8
    MAX_T = max(64, *(int(v) for v in a.ts.split(",")))
    home = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.environ.get("HOME", ""), ".cache")
    tune(os.path.join(home, "q36k") if home else None)
    sets = [Set(s) for s in range(NSETS)]
    res = []
    for t in [int(v) for v in a.ts.split(",")]:
        c = Chain(sets, t)
        base, fold = [], []
        for _ in range(a.rounds):  # interleaved rounds against node drift
            base.append(c.time(False))
            fold.append(c.time(True))
        b, f = min(base), min(fold)
        res.append({"t": t, "unfolded_us": base, "folded_us": fold})
        print(f"T={t:3d}: MoE block (norm .. combine) unfolded {b:7.2f} us  folded {f:7.2f} us  ({f - b:+.2f}, "
              f"{100 * (f - b) / b:+.1f}%)", flush=True)
        del c
    if a.out:
        json.dump({"blocks": L, "sets": NSETS, "results": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
