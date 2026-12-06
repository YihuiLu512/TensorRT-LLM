"""attn.decode_dl_rk (RubiKV compressed pages + FP8 window ring + sinks) vs attn.decode_dl (FP8 KV) at serving step
shapes, one target layer (run on a 2-die Rubin GPU node):

  PYTHONPATH=<dir of _q36k.abi3.so> python3 bench_attn_dl_rk.py [--shape c256 c320 ...] [--out results.json]
                                                                   [--dump out.pt] [--only rk|fp8]

Shapes: B decode sequences of q_len 6 (MTP 5 drafts + 1) whose kv lengths are uniform in [lo, hi] (fixed seed; mean
~83K, the C256 serving point's context per turn). Pools are die-localized as the engine's: block k of a sequence on
die k % 2 (compressed and FP8 pages, ring page r of a slot on die r % 2), the probed SM -> die table, one chunk per SM,
no stealing (forward.rs DL_CHUNKS_PER_SM, DL_STEAL).

Bytes read per launch (effective bandwidth = bytes / time):
  RubiKV  per (sequence, kv head): compressed items (C and C-half) 2 x 21,504 B (K and V parts), ring items 4 x 128 x
          128 B, the sink item 4 x 16 x 128 B; q rows and outputs are not counted (< 0.1 %).
  FP8     per (sequence, kv head, page): 2 x 32 KiB.
Compressed slabs are 32 distinct encodings (rk_pack, the format spec) tiled over the pool; the ring and sinks hold
finite e4m3 codes. Times: every timed launch follows a separator kernel (sep: waits before it triggers, then copies
SEP_BYTES, as prep_rk precedes the attention in serving); the time reported is the mean added time per launch over
the separator alone (CUDA events, min over repeats).
--dump writes the RubiKV (and FP8) outputs of every shape for bitwise comparison between builds.
"""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import rk_pack as RP  # noqa: E402
import test_attn as T  # noqa: E402
from q36k import attn, misc, ptr, stream  # noqa: E402
from test_die import domain_count, localized, probe  # noqa: E402

DEV = "cuda"
SCALE = 1.0 / 256
QLEN = 6
NTILE = 32
SHAPES = {  # name: (B, kv lo, kv hi)
    "c256": (175, 6_000, 160_000),
    "c320": (232, 6_000, 160_000),
    "c256s": (175, 2_000, 40_000),
}


# decode_dl_rk claims its first chunk before its PDL wait, so its immediate predecessor must not be another attn_dl
# launch on the same workspace (attn::decode_dl_rk # Safety): back-to-back launches would race on the chunk queue.
# The separator is a q36k kernel that waits before it triggers (misc.copy_batch) and then copies SEP_BYTES, a
# stand-in for prep_rk, whose work after its trigger the attention's pre-wait part overlaps in serving.
SEP_BYTES = 8 << 20
_sep = []


def sep():
    if not _sep:
        buf = torch.empty(2 * SEP_BYTES, dtype=torch.uint8, device=DEV)
        _sep.extend([buf, [misc.CopyRegion(buf.data_ptr() + SEP_BYTES, buf.data_ptr(), SEP_BYTES)]])
    misc.copy_batch(_sep[1], stream())


def timed(fn, iters, repeats=5):
    """Mean added time (us) of fn per launch over the separator alone; each fn launch follows a separator."""
    def loop(f):
        best = float("inf")
        for _ in range(repeats):
            f()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(iters):
                f()
            b.record()
            torch.cuda.synchronize()
            best = min(best, a.elapsed_time(b) * 1000.0 / iters)
        return best

    def pair():
        sep()
        fn()

    return loop(pair) - loop(sep)


def kv_lengths(B, lo, hi, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(lo, hi + 1, (B,), generator=g).tolist()


def rk_item_counts(kv, ql):
    """(C + C-half items, ring items, sink items) of one (sequence, kv head) stream (attn_dl.cu rk_items)."""
    ws = RP.ws_of(kv - ql)
    nb, kc = math.ceil(kv / RP.PAGE), ws // RP.PAGE
    return kc + (1 if ws % RP.PAGE else 0), nb - kc, 1 if ws > 0 else 0


def fill_e4m3(t, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    f = t.view(-1, 4096)
    for i in range(0, f.shape[0], 1 << 16):
        j = min(f.shape[0], i + (1 << 16))
        f[i:j] = (torch.randn(j - i, 4096, device=DEV, generator=g) * 8).to(RP.FP8).view(torch.uint8)


def striped_pages(npages, seed):
    """Page ids for sequences with npages[b] blocks on a [2 x half] die-localized pool: block k from die k % 2's
    half, random order within a half."""
    need = [sum((n + 1) // 2 for n in npages), sum(n // 2 for n in npages)]
    half = -(-(max(need) + 16) // 16) * 16
    g = torch.Generator().manual_seed(seed)
    free = [torch.randperm(half, generator=g), torch.randperm(half, generator=g) + half]
    used = [0, 0]
    stride = max(1, max(npages)) + 3
    pt = torch.full((len(npages), stride), -1, dtype=torch.int32)
    for b, n in enumerate(npages):
        for d in range(2):
            m = (n + 1 - d) // 2
            pt[b, d:n:2] = free[d][used[d]:used[d] + m].to(torch.int32)
            used[d] += m
    return pt.to(DEV), half, stride


class Shape:
    def __init__(self, B, lo, hi, seed=0):
        self.kv_lens = kv_lengths(B, lo, hi, seed)
        self.q_lens = [QLEN] * B
        self.B, self.T = B, B * QLEN
        cu = [0]
        for q in self.q_lens:
            cu.append(cu[-1] + q)
        self.cu = torch.tensor(cu, dtype=torch.int32, device=DEV)
        self.kv = torch.tensor(self.kv_lens, dtype=torch.int32, device=DEV)
        self.q = T.random_q(self.T, seed=seed + 1)
        cnt = [rk_item_counts(k, QLEN) for k in self.kv_lens]
        self.rk_bytes = 2 * sum(c * 2 * 21504 + w * 4 * 128 * 128 + s * 4 * 16 * 128 for c, w, s in cnt)
        self.fp8_bytes = 2 * sum(math.ceil(k / RP.PAGE) for k in self.kv_lens) * 2 * 32768
        self.items = [sum(x) for x in zip(*cnt)]


def halves(half_bytes):
    """(die-localized tensor, byte offset of a [2 x half_bytes] region whose first half ends at the die boundary)
    (the engine's layout: executor.rs, a die piece rounded up to the VMM granularity, the region starting at
    piece - half)."""
    raw = localized(half_bytes)
    return raw, raw.numel() // 2 - half_bytes


def build_fp8(sh, seed):
    pt, half, stride = striped_pages([math.ceil(k / RP.PAGE) for k in sh.kv_lens], seed)
    raw = localized(half * RP.PAGE * 2 * 512)  # half a multiple of 16 pages = 2 MiB: the halves meet at the dies'
    fill_e4m3(raw, seed + 7)
    return dict(pool=raw, pt=pt, stride=stride, num_pages=2 * half)


def build_rk(sh, seed):
    npc = [math.ceil(RP.ws_of(k - QLEN) / RP.PAGE) for k in sh.kv_lens]
    pt, half, stride = striped_pages(npc, seed)
    raw, base = halves(half * RP.SLAB * 2)
    pages = raw[base:base + 2 * half * 2 * RP.SLAB].view(2 * half, 2, RP.SLAB)
    g = torch.Generator(device=DEV).manual_seed(seed + 3)
    delta = torch.zeros(2, 256, device=DEV)
    delta[:, 128:] = torch.randint(0, 2, (2, 128), device=DEV, generator=g).float()
    tile = torch.empty(NTILE, 2, RP.SLAB, dtype=torch.uint8, device=DEV)
    sig = torch.empty(2, 256, device=DEV).uniform_(2.0, 40.0, generator=g)
    for i in range(NTILE):
        for h in range(2):
            ck = (torch.randn(128, 256, device=DEV, generator=g) * sig[0]).to(RP.FP8).float()
            cv = (torch.randn(128, 256, device=DEV, generator=g) * sig[1]).to(RP.FP8).float()
            tile[i, h] = RP.encode_block(ck, cv, delta[h])[0]
    for p0 in range(0, 2 * half, NTILE):
        p1 = min(2 * half, p0 + NTILE)
        pages[p0:p1] = tile[:p1 - p0]
    S = sh.B
    gc = torch.Generator().manual_seed(seed + 5)
    slots = torch.randperm(S, generator=gc).to(torch.int32).to(DEV)
    ring_half = S * (RP.RING // 2) * 2 * RP.PAGE * 512
    wraw, wbase = halves(ring_half)
    fill_e4m3(wraw, seed + 9)
    sinks = torch.empty(S, 2, RP.SINKS, 512, dtype=torch.uint8, device=DEV)
    fill_e4m3(sinks, seed + 11)
    nb = max(math.ceil(k / RP.PAGE) for k in sh.kv_lens)
    if nb + 1 > stride:  # the window page table shares the page table's stride
        pt = torch.nn.functional.pad(pt, (0, nb + 1 - stride), value=-1)
        stride = nb + 1
    wpt = RP.window_table(slots.tolist(), sh.kv_lens, [QLEN] * S, S, stride).to(DEV)
    kv = attn.RkKv(pages.data_ptr(), 2 * half, wraw.data_ptr() + wbase, RP.RING * S, wpt.data_ptr(), sinks.data_ptr(),
                   S)
    return dict(raw=raw, wraw=wraw, sinks=sinks, kv=kv, pt=pt, stride=stride, slots=slots, wpt=wpt)


# Q36K_DL_TRACE=1: per-CTA diagnostics of the last launch (attn_dl.cu Params::trace; the softmax / MMA-warp cycle
# counters need a build with -DQ36K_DL_TRACE_SOFTMAX=1).
TRACE = os.environ.get("Q36K_DL_TRACE", "0") not in ("", "0")
TRACE_OFFSET = 3584 * 1024 + 32768
TRACE_SLOTS = 26


def trace_summary():
    """Medians / maxima over CTAs of the trace slots (us from globaltimer ns, cycles as recorded)."""
    n = torch.cuda.get_device_properties(0).multi_processor_count
    t = T.WORKSPACE[TRACE_OFFSET:TRACE_OFFSET + n * TRACE_SLOTS * 8].view(torch.int64).view(n, TRACE_SLOTS).cpu()
    t0 = t[:, 1].min()

    def us(c):
        return ((c - t0).double() / 1e3)

    def st(x):
        x = x.double()
        return dict(med=round(float(x.median()), 3), max=round(float(x.max()), 3), min=round(float(x.min()), 3))

    clk = t[:, 19].double()
    s = dict(end=st(us(t[:, 4])), producer_done=st(us(t[:, 3])), softmax_done=st(us(t[:, 8])),
             first_k=st(us(t[:, 6])), pdl_wait=st(us(t[:, 15])), pages=st(t[:, 5] & 0xFFFFFFFF),
             segments=st(t[:, 5] >> 32), merges=st(t[:, 7]), merge_us=st(t[:, 10].double() / 1e3),
             merge_wait_us=st(t[:, 9].double() / 1e3), clk=st(clk))
    if int(t[:, 18].max()) > 0:  # -DQ36K_DL_TRACE_SOFTMAX=1: fractions of the CTA's clock64 span
        cyc = {16: "sx_busy", 17: "sx_wait", 20: "mma_wait_k", 21: "mma_wait_sfree", 22: "mma_wait_v",
               23: "mma_wait_p", 24: "mma_qk", 25: "mma_pv"}
        for i, nm in cyc.items():
            s[nm] = st(t[:, i].double() / clk)
        s["sx_busy_per_page_clk"] = st(t[:, 16].double() / t[:, 18].double().clamp_min(1))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", nargs="*", default=["c256", "c320"])
    ap.add_argument("--only", choices=["rk", "fp8"], default=None)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump", default=None)
    a = ap.parse_args()
    assert domain_count() == 2, "needs a 2-die GPU"
    sm_die = probe()[0]
    res, dump = {}, {}
    for name in a.shape:
        B, lo, hi = SHAPES[name]
        sh = Shape(B, lo, hi)
        r = dict(B=B, kv_lo=lo, kv_hi=hi, kv_mean=sum(sh.kv_lens) / B, q_len=QLEN, rk_items=sh.items,
                 rk_bytes=sh.rk_bytes, fp8_bytes=sh.fp8_bytes)
        out = torch.zeros(sh.T, T.OUT_DIM, dtype=torch.bfloat16, device=DEV)
        if a.only != "fp8":
            st = build_rk(sh, 100)

            def run_rk():
                attn.decode_dl_rk(
                    out=ptr(out), q_fp8=ptr(sh.q), kv=st["kv"],
                    seqs=attn.PagedSeqs(ptr(st["pt"]), st["stride"], ptr(sh.kv), ptr(sh.cu)),
                    slots=ptr(st["slots"]), sm_die=ptr(sm_die), num_seqs=B, num_tokens=sh.T, max_q_len=QLEN,
                    chunks_per_sm=1, softmax_scale=SCALE, workspace=ptr(T.WORKSPACE), workspace_bytes=T.WS_BYTES,
                    stream=stream())

            run_rk()
            torch.cuda.synchronize()
            o1 = out.clone()
            us = timed(run_rk, a.iters)
            r.update(rk_us=us, rk_tbs=sh.rk_bytes / us / 1e6, rk_finite=bool(torch.isfinite(o1).all()),
                     rk_repeatable=bool(torch.equal(out, o1)))
            dump[name + "/rk"] = o1.cpu()
            if TRACE:
                sep()
                run_rk()
                torch.cuda.synchronize()
                r["rk_trace"] = trace_summary()
            del st
            torch.cuda.empty_cache()
        if a.only != "rk":
            f = build_fp8(sh, 200)

            def run_fp8():
                attn.decode_dl(
                    out=ptr(out), q_fp8=ptr(sh.q), kv_cache=f["pool"].data_ptr(), num_pages=f["num_pages"], v4=None,
                    seqs=attn.PagedSeqs(ptr(f["pt"]), f["stride"], ptr(sh.kv), ptr(sh.cu)),
                    sm_die=ptr(sm_die), num_seqs=B, num_tokens=sh.T, max_q_len=QLEN,
                    die_split_page=0, chunks_per_sm=1, steal=False, softmax_scale=SCALE,
                    workspace=ptr(T.WORKSPACE), workspace_bytes=T.WS_BYTES, stream=stream())

            run_fp8()
            torch.cuda.synchronize()
            dump[name + "/fp8"] = out.cpu()
            us = timed(run_fp8, a.iters)
            r.update(fp8_us=us, fp8_tbs=sh.fp8_bytes / us / 1e6)
            if TRACE:
                sep()
                run_fp8()
                torch.cuda.synchronize()
                r["fp8_trace"] = trace_summary()
            del f
            torch.cuda.empty_cache()
        if "rk_us" in r and "fp8_us" in r:
            r["rk_over_fp8_time"] = r["rk_us"] / r["fp8_us"]
        res[name] = r
        print(name, json.dumps(r), flush=True)
    if a.out:
        with open(a.out, "w") as fo:
            json.dump(res, fo, indent=1)
    if a.dump:
        torch.save(dump, a.dump)


if __name__ == "__main__":
    main()
