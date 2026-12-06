"""Mixed-step attention layer: decode/verify attention + KF prefill attention, serial vs on two streams
(run on a GPU node, --gpu-lock).

  PYTHONPATH=<dir of _q36k.abi3.so> python3 bench_attn_mixed.py [--out results.json] [--cases name,...]

One attention layer of a mixed step: Bd decode sequences x q rows (MTP verify) on long KV (lengths spread like the
agentic batches, sorted longest first as the engine orders them) plus 1-5 prefill chunks on 30K-200K cached KV
planned with KF (the engine's choice at these shapes). The decode kernel is the engine's: trtllm-gen
attn.decode below 24 decoders, the die-aware attn.decode_dl from 24 (here with sm_die = NULL: one work
queue over interleaved KV, as the bench's KV is not die-localized). The engine never forks next to the dl kernel
(Fwd::plan_prefill: both it and KF need all their CTAs resident; concurrently they can deadlock, the bench's dl rows
are for reference only). Modes, us per layer:
  serial       decode then prefill on one stream (engine before this change)
  pf_first_hi  prefill on a high-priority stream launched first, decode on the main stream (fork/join by events)
  dec_first_hi decode on the high-priority stream launched first, prefill on the main stream
  pf_first     both at normal priority, prefill launched first
The prefill launches use their own attention workspace (KF work list, counters and partials), as two concurrent
streams need. Times: CUDA-event mean over back-to-back layers behind a sleep kernel, min over passes run
round-robin. Outputs of every concurrent mode are compared bitwise with serial.
"""
import argparse
import json
import math
import os
import random
import socket
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from q36k import attn, ptr  # noqa: E402
from test_attn import D, DEV, FP8, HKV, HQ, KF, KF_STRIDE, OUT_DIM, PAGE  # noqa: E402

K = 1000
MAX_KV = 262144
# Engine workspace (decode) and the prefill stream's own workspace (attn.workspace_bytes(1, 1, 1): counters,
# KF work list and the largest KF/generation-kernel prefill partials).
WS_BYTES = attn.workspace_bytes(256, 16, MAX_KV)
PF_WS_BYTES = attn.workspace_bytes(1, 1, 1)
# The engine's die-aware decode threshold (q36-engine --die-attn-min-decoders; env BENCH_DL_MIN_DECODERS overrides it,
# e.g. 1000 = trtllm-gen decode everywhere) and its attn.decode_dl arguments.
DL_MIN_DECODERS = int(os.environ.get("BENCH_DL_MIN_DECODERS", "24"))
DL_MAX_Q = 8


def ws(nbytes):
    t = torch.empty(nbytes, dtype=torch.uint8, device=DEV)
    attn.workspace_init(ptr(t), nbytes, torch.cuda.current_stream().cuda_stream)
    return t


# (name, decoders, verify rows per decoder, mean decode KV, prefill new tokens per chunk, cached KV per chunk)
CASES = [
    # C32 (mini harness N=8): 1-3 decoders, one short prefill chunk on a long cached prefix
    ("c32:1x6@70K+1x[300]", 1, 6, 70 * K, [300], [70 * K]),
    ("c32:2x6@70K+1x[1000]", 2, 6, 70 * K, [1000], [70 * K]),
    ("c32:3x6@90K+1x[2500]", 3, 6, 90 * K, [2500], [90 * K]),
    ("d8:8x6@70K+1x[1500]", 8, 6, 70 * K, [1500], [70 * K]),
    ("d16:16x6@70K+2x[800,1500]", 16, 6, 70 * K, [800, 1500], [50 * K, 70 * K]),
    ("n128:60x6@68K+4x[300,800,1500,1800]", 60, 6, 68 * K, [300, 800, 1500, 1800], [30 * K, 70 * K, 120 * K, 60 * K]),
    ("n128:60x6@68K+2x[1500,1500]", 60, 6, 68 * K, [1500, 1500], [70 * K, 90 * K]),
    ("n128:60x6@68K+1x[1500]", 60, 6, 68 * K, [1500], [70 * K]),
    ("n256:130x6@59K+5x[300,700,800,1000,1500]", 130, 6, 59 * K, [300, 700, 800, 1000, 1500],
     [40 * K, 60 * K, 120 * K, 30 * K, 80 * K]),
    ("n256:130x6@59K+2x[1000,1000]", 130, 6, 59 * K, [1000, 1000], [60 * K, 100 * K]),
    ("n64:27x6@79K+1x[1400]", 27, 6, 79 * K, [1400], [80 * K]),
    ("d27:27x6@70K+4x[300,800,1500,1800]", 27, 6, 70 * K, [300, 800, 1500, 1800], [30 * K, 70 * K, 120 * K, 60 * K]),
    ("d40:40x6@70K+4x[300,800,1500,1800]", 40, 6, 70 * K, [300, 800, 1500, 1800], [30 * K, 70 * K, 120 * K, 60 * K]),
    ("d40:40x6@70K+1x[1500]", 40, 6, 70 * K, [1500], [70 * K]),
    ("d50:50x6@70K+1x[1500]", 50, 6, 70 * K, [1500], [70 * K]),
    ("d50:50x6@70K+2x[1500,1500]", 50, 6, 70 * K, [1500, 1500], [70 * K, 90 * K]),
]


def decode_lengths(n, mean, seed):
    """Agentic-like spread: log-uniform-ish between ~0.25x and ~3x mean, rescaled to the mean, capped at 250K."""
    r = random.Random(seed)
    x = [math.exp(r.uniform(math.log(0.25), math.log(3.0))) for _ in range(n)]
    s = mean * n / sum(x)
    return sorted((min(int(v * s), 250 * K) for v in x), reverse=True)


class Case:
    def __init__(self, name, bd, q, mean_kv, pf_q, pf_cached, seed=0):
        self.name = name
        dec_kv = decode_lengths(bd, mean_kv, seed)
        pf_kv = [c + n for c, n in zip(pf_cached, pf_q)]
        q_lens = [q] * bd + list(pf_q)
        kv_lens = dec_kv + pf_kv
        self.bd, self.B = bd, len(q_lens)
        self.td = q * bd
        self.T = sum(q_lens)
        self.max_q = q
        self.skew = -(-max(dec_kv) * bd // sum(dec_kv))
        pages = [math.ceil(k / PAGE) for k in kv_lens]
        self.num_pages = sum(pages) + 7
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(self.num_pages, generator=g).to(torch.int32)
        pt = torch.full((self.B, KF_STRIDE), -1, dtype=torch.int32)
        o = 0
        for b, n in enumerate(pages):
            pt[b, :n] = perm[o : o + n]
            o += n
        self.pt = pt.to(DEV)
        cu = [0]
        for x in q_lens:
            cu.append(cu[-1] + x)
        self.cu = torch.tensor(cu, dtype=torch.int32, device=DEV)
        self.kv = torch.tensor(kv_lens, dtype=torch.int32, device=DEV)
        gd = torch.Generator(device=DEV).manual_seed(seed + 1)
        self.cache = torch.empty(self.num_pages, HKV, PAGE, 2 * D, dtype=FP8, device=DEV)
        for p0 in range(0, self.num_pages, 4096):
            p1 = min(self.num_pages, p0 + 4096)
            self.cache[p0:p1] = torch.randn(p1 - p0, HKV, PAGE, 2 * D, device=DEV, generator=gd).to(FP8)
        self.q = torch.randn(self.T, HQ, D, device=DEV, generator=gd).to(FP8)
        self.out = torch.zeros(self.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
        self.pf_q, self.pf_kv = list(pf_q), pf_kv
        self.dec_kv = dec_kv
        staging = torch.empty(attn.prefill_plan_host_bytes(), dtype=torch.uint8, pin_memory=True)
        self.dec_ws, self.pf_ws = ws(WS_BYTES), ws(PF_WS_BYTES)
        # Serial mode runs both on one stream with one workspace (engine before the change): its own plan copy.
        self.plan_serial = attn.prefill_plan_make(ptr(staging), pf_q, pf_kv, self.td, KF_STRIDE, WS_BYTES)
        s = torch.cuda.current_stream().cuda_stream
        attn.prefill_plan_upload(self.plan_serial, ptr(staging), ptr(self.dec_ws), WS_BYTES, s)
        torch.cuda.synchronize()
        self.plan = attn.prefill_plan_make(ptr(staging), pf_q, pf_kv, self.td, KF_STRIDE, PF_WS_BYTES)
        attn.prefill_plan_upload(self.plan, ptr(staging), ptr(self.pf_ws), PF_WS_BYTES, s)
        torch.cuda.synchronize()
        assert self.plan.tactic == KF and self.plan_serial.tactic == KF, "KF not chosen"

    def decode(self, st):
        if self.bd >= DL_MIN_DECODERS and self.max_q <= DL_MAX_Q:
            attn.decode_dl(
                out=ptr(self.out), q_fp8=ptr(self.q), kv_cache=ptr(self.cache), num_pages=self.num_pages, v4=None,
                seqs=attn.PagedSeqs(ptr(self.pt), KF_STRIDE, ptr(self.kv), ptr(self.cu)),
                sm_die=None, num_seqs=self.bd, num_tokens=self.T, max_q_len=self.max_q, die_split_page=0,
                chunks_per_sm=1, steal=False, softmax_scale=attn.SOFTMAX_SCALE, workspace=ptr(self.dec_ws),
                workspace_bytes=WS_BYTES, stream=st.cuda_stream)
            return
        attn.decode(
            out=ptr(self.out), q_fp8=ptr(self.q), kv_cache=ptr(self.cache), num_pages=self.num_pages,
            seqs=attn.PagedSeqs(ptr(self.pt), KF_STRIDE, ptr(self.kv), ptr(self.cu)),
            num_seqs=self.bd, num_tokens=self.T, max_q_len=self.max_q, max_kv_len=MAX_KV, kv_skew=self.skew,
            softmax_scale=attn.SOFTMAX_SCALE, workspace=ptr(self.dec_ws), workspace_bytes=WS_BYTES,
            stream=st.cuda_stream)

    def prefill(self, st, serial=False):
        n = self.B - self.bd
        plan, w, wb = (self.plan_serial, self.dec_ws, WS_BYTES) if serial else (self.plan, self.pf_ws, PF_WS_BYTES)
        attn.prefill(
            out=ptr(self.out), q_fp8=ptr(self.q), kv_cache=ptr(self.cache), num_pages=self.num_pages,
            seqs=attn.PagedSeqs(ptr(self.pt[self.bd:]), KF_STRIDE, ptr(self.kv[self.bd:]), ptr(self.cu[self.bd:])),
            num_seqs=n, num_tokens=self.T, max_q_len=max(self.pf_q),
            max_kv_len=max(self.pf_kv), plan=plan, softmax_scale=attn.SOFTMAX_SCALE, workspace=ptr(w),
            workspace_bytes=wb, stream=st.cuda_stream)


MAIN = None
HI = None
LO2 = None


def layer(c, mode):
    """One attention layer on MAIN (forks join back into MAIN)."""
    if mode == "serial":
        c.decode(MAIN)
        c.prefill(MAIN, serial=True)
        return
    if mode == "decode_only":
        c.decode(MAIN)
        return
    if mode == "prefill_only":
        c.prefill(MAIN)
        return
    side = HI if mode in ("pf_first_hi", "dec_first_hi") else LO2
    fork, join = torch.cuda.Event(), torch.cuda.Event()
    fork.record(MAIN)
    side.wait_event(fork)
    if mode in ("pf_first_hi", "pf_first"):
        c.prefill(side)
        c.decode(MAIN)
    else:
        c.decode(side)
        c.prefill(MAIN)
    join.record(side)
    MAIN.wait_event(join)


MODES = ["serial", "pf_first_hi", "dec_first_hi", "pf_first", "decode_only", "prefill_only"]


def timeit(fn, n, repeats=3, sleep_cycles=20_000_000):
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeats):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(MAIN):
            torch.cuda._sleep(sleep_cycles)
        s.record(MAIN)
        for _ in range(n):
            fn()
        e.record(MAIN)
        torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) / n * 1e3)
    return best


def main():
    global MAIN, HI, LO2
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--cases", default=None, help="';'-separated case names")
    ap.add_argument("--layers", type=int, default=20)
    ap.add_argument("--passes", type=int, default=3)
    args = ap.parse_args()
    MAIN = torch.cuda.Stream()
    HI = torch.cuda.Stream(priority=-5)
    LO2 = torch.cuda.Stream()
    props = torch.cuda.get_device_properties(0)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,pstate", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    meta = {"node": socket.gethostname(), "sms": props.multi_processor_count, "clocks": smi,
            "ws_bytes": WS_BYTES, "pf_ws_bytes": PF_WS_BYTES, "lib": sys.modules["_q36k"].__file__}
    print(json.dumps(meta), flush=True)
    rows = []
    for name, bd, q, mean_kv, pf_q, pf_c in CASES:
        if args.cases and name not in args.cases.split(";"):
            continue
        c = Case(name, bd, q, mean_kv, pf_q, pf_c)
        dl = c.bd >= DL_MIN_DECODERS and c.max_q <= DL_MAX_Q
        # dl next to KF can deadlock (see above): concurrent modes only with BENCH_DL_CONCURRENT=1
        conc = MODES[1:4] if not dl or os.environ.get("BENCH_DL_CONCURRENT") == "1" else []
        modes = ["serial"] + conc + MODES[4:]
        outs = {}
        for m in ["serial"] + conc:
            c.out.zero_()
            torch.cuda.synchronize()  # zeroed on the default stream; the layer runs on MAIN and its forks
            with torch.cuda.stream(MAIN):
                layer(c, m)
            torch.cuda.synchronize()
            outs[m] = c.out.clone()
        same = {m: bool(torch.equal(outs[m], outs["serial"])) for m in conc}
        runs = {m: [] for m in modes}
        for _ in range(args.passes):
            for m in modes:
                runs[m].append(timeit(lambda: layer(c, m), args.layers))
        t = {m: min(v) for m, v in runs.items()}
        r = {"name": name, "decoders": bd, "q": q, "dec_kv_mean": sum(c.dec_kv) / bd, "dec_kv_max": max(c.dec_kv),
             "skew": c.skew, "pf_q": c.pf_q, "pf_kv": c.pf_kv, "plan_kf_tactic": c.plan.kf_tactic,
             "decode_kernel": "dl" if dl else "trtllm",
             "times_us": t, "pass_times_us": runs, "bitwise_equal_serial": same,
             "best_concurrent_saving_us": t["serial"] - min(t[m] for m in conc) if conc else None}
        rows.append(r)
        print(f"{name:45s} " + " ".join(f"{m} {v:.1f}" for m, v in t.items()) + f" | equal {same}", flush=True)
        del c, outs
        torch.cuda.empty_cache()
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"meta": meta, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
