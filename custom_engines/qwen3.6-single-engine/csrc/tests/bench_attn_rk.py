"""RubiKV write-path kernel times at the engine's step shapes (run on a GPU node).

  Q36K_RUBIKV_RECIPE=<recipe> PYTHONPATH=<dir of _q36k.abi3.so> python3 bench_attn_rk.py [--out results.json]
      [--parts rot,asm,enc,pf] [--dump <prefix>]

Parts of a RubiKV step, one target layer each:
  rot  the rotations alone: prep_rk (decode rows into their window pages, prefill chunks from 0 into their images: no
       history to assemble) and out_rk (no commit) for 175 / 256 decode sequences of 4 rows plus 0-12 prefill chunks
       of 512 rows. --dump saves each shape's outputs (q'', window pages, sinks, images, counters, o_proj input and
       scales) to <prefix>-<D>-<P>.pt, for a bitwise comparison of two builds.
  asm  prep_rk with prefill chunks of 512 new tokens on H cached tokens (B chunks): the rotation plus the image
       assembly (sinks, compressed units decoded to FP8, ring rows). `asm_us` = time - time of the same chunks at
       H = 0 (no history to assemble).
  enc  out_rk with its commit for D decode sequences (1 new row each) of which U complete a 64-token unit (encoder
       tasks); `enc_us` = time - time with U = 0.
  pf   one prefill chunk of T rows on H cached tokens as the engine runs it (compressed storage, the chunk imaged):
       prep_rk (rotations + image assembly) and out_rk (de-rotation, gate, quant + commit: MX encoder, window page /
       sink copies). --dump saves each shape's outputs (q'', image, window pages, sinks, compressed pages, counters,
       o_proj input and scales) to <prefix>-pf-<T>-<H>.pt.
Compressed pages, ring and sinks hold random bytes (decode cost does not depend on the values). Times are CUDA-event
means over back-to-back launches; min over repeats.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from q36k import BUNDLE_SM, attn, gemm, ptr, stream  # noqa: E402
from test_attn import (D, DEV, FP8, HQ, O_PROJ_N, OUT_DIM, PAGE, QKV_DIM, RK_SINK_BYTES, RECIPE, Batch,  # noqa: E402
                       RkStore, rk_inputs, rk_load, rk_scratch_pt, rk_wpt)

CHUNK = 512


def timed(fn, iters, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        fn()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            fn()
        b.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) * 1000.0 / iters)
    return best


def fill_random(st, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    for t in (st.pages, st.window, st.sinks):
        t.copy_(torch.randint(0, 256, t.shape, dtype=torch.uint8, device=DEV, generator=g))


def bench_asm(rec, dev, B, H):
    q_lens, kv_lens = [CHUNK] * B, [H + CHUNK] * B
    batch = Batch(q_lens, kv_lens, seed=5, extra_pages=1)
    st = RkStore(batch.num_pages, slots=B, scratch_pages=batch.num_pages)
    fill_random(st, 7)
    slots = torch.arange(B, dtype=torch.int32, device=DEV)
    qkv, qw, kw = rk_inputs(batch.T, 11, rec)
    spt = rk_scratch_pt(batch)
    pf = st.scratch(spt, batch.stride)
    q8 = torch.zeros(batch.T, HQ, D, dtype=FP8, device=DEV)
    wpt = rk_wpt(st, batch, 0, slots)  # held: kv carries its raw pointer
    kv = st.kv(wpt)

    def run():
        attn.prep_rk(
            q_fp8=ptr(q8), kv=kv, pf=pf, counters=ptr(st.counters), qkv=ptr(qkv), q_norm_w=ptr(qw), k_norm_w=ptr(kw),
            rk=dev.ref(), positions=ptr(batch.positions), page_table=ptr(batch.page_table),
            page_table_stride=batch.stride, cu_seqlens_q=ptr(batch.cu), slots=ptr(slots), num_seqs=batch.B,
            num_decode_seqs=0, num_tokens=batch.T, stream=stream())

    return timed(run, 20)


def bench_enc(rec, dev, D_, U, L=40960):
    # Sequence b completes unit (L / 64 - 1) when its new row is position L - 1 (kv_len L), else kv_len L + 2.
    kv_lens = [L if b < U else L + 2 for b in range(D_)]
    batch = Batch([1] * D_, kv_lens, seed=5, extra_pages=1)
    st = RkStore(batch.num_pages, slots=D_, scratch_pages=1)
    fill_random(st, 7)
    slots = torch.arange(D_, dtype=torch.int32, device=DEV)
    qkv, _, _ = rk_inputs(batch.T, 11, rec)
    o = torch.zeros(batch.T, HQ * D, dtype=torch.bfloat16, device=DEV)
    xq = torch.zeros(batch.T, OUT_DIM, dtype=torch.uint8, device=DEV)
    xsf = torch.zeros(gemm.mxfp8_act_sf_bytes(batch.T, O_PROJ_N, OUT_DIM), dtype=torch.uint8, device=DEV)
    snap_t = torch.zeros(1, dtype=torch.int32, device=DEV)
    # Commit CTAs as the engine sizes them (16 encoder tasks per completed unit; the host clamps to 4 x SMs).
    wpt = rk_wpt(st, batch, batch.B, slots)
    commit = attn.CommitRkArgs(
        kv=st.kv(wpt), pf=None, ckpt_snap_base=st.snap.data_ptr(), ckpt_bytes=RK_SINK_BYTES,
        counters=st.counters.data_ptr(),
        seqs=attn.PagedSeqs(batch.page_table.data_ptr(), batch.stride, batch.kv.data_ptr(), batch.cu.data_ptr()),
        slots=slots.data_ptr(), snap=snap_t.data_ptr(),
        num_seqs=batch.B, num_decode_seqs=batch.B, num_snap=0, enc_ctas=16 * max(U, 1))

    def run():
        attn.out_rk(xq=ptr(xq), xsf=ptr(xsf), o=ptr(o), gate=ptr(qkv), ld_gate=QKV_DIM, rk=dev.ref(), m=batch.T,
                    n=O_PROJ_N, commit=commit, stream=stream())

    return timed(run, 50)


def bench_rot(rec, dev, D_, P, dump=None):
    """The rotation path alone: prep_rk (decode rows into their window pages, prefill chunks from 0 into their images:
    no history to assemble) and out_rk (no commit) for D_ decode sequences of 4 rows (MTP verify) plus P prefill chunks
    of 512 rows. Returns (T, prep us, out us); `dump`: the outputs of one launch each (bitwise comparison across
    builds)."""
    q_lens = [4] * D_ + [CHUNK] * P
    kv_lens = [2048] * D_ + [CHUNK] * P
    batch = Batch(q_lens, kv_lens, seed=5, extra_pages=1)
    blocks = CHUNK // PAGE
    st = RkStore(batch.num_pages, slots=batch.B, scratch_pages=P * blocks)
    slots = torch.arange(batch.B, dtype=torch.int32, device=DEV)
    spt = torch.zeros(batch.B, batch.stride, dtype=torch.int32)
    spt[D_:, :blocks] = torch.arange(P * blocks, dtype=torch.int32).view(P, blocks)
    spt = spt.to(DEV)
    # Chunks from 0: nothing to assemble, so prep_rk runs prep_rk_kernel alone, as the engine's (fresh_rows False,
    # decode_rows 0).
    pf = (attn.RkScratch(st.img.data_ptr(), st.img.shape[0], spt.data_ptr(), batch.stride, D_, fresh_rows=False,
                         decode_rows=0) if P else None)
    wpt = rk_wpt(st, batch, D_, slots)  # held: kv carries its raw pointer
    kv = st.kv(wpt)
    qkv, qw, kw = rk_inputs(batch.T, 11, rec)
    q8 = torch.zeros(batch.T, HQ, D, dtype=FP8, device=DEV)
    g = torch.Generator(device=DEV).manual_seed(13)
    o = (torch.randn(batch.T, HQ * D, device=DEV, generator=g) * 40).to(torch.bfloat16)
    xq = torch.zeros(batch.T, OUT_DIM, dtype=torch.uint8, device=DEV)
    xsf = torch.zeros(gemm.mxfp8_act_sf_bytes(batch.T, O_PROJ_N, OUT_DIM), dtype=torch.uint8, device=DEV)

    def prep():
        attn.prep_rk(
            q_fp8=ptr(q8), kv=kv, pf=pf, counters=ptr(st.counters), qkv=ptr(qkv), q_norm_w=ptr(qw), k_norm_w=ptr(kw),
            rk=dev.ref(), positions=ptr(batch.positions), page_table=ptr(batch.page_table),
            page_table_stride=batch.stride, cu_seqlens_q=ptr(batch.cu), slots=ptr(slots), num_seqs=batch.B,
            num_decode_seqs=D_, num_tokens=batch.T, stream=stream())

    def out():
        attn.out_rk(xq=ptr(xq), xsf=ptr(xsf), o=ptr(o), gate=ptr(qkv), ld_gate=QKV_DIM, rk=dev.ref(), m=batch.T,
                    n=O_PROJ_N, commit=None, stream=stream())

    if dump:
        prep()
        out()
        torch.cuda.synchronize()
        torch.save({"q8": q8.view(torch.uint8).cpu(), "window": st.window.cpu(), "sinks": st.sinks.cpu(),
                    "img": st.img.cpu(), "counters": st.counters.cpu(), "xq": xq.cpu(), "xsf": xsf.cpu()}, dump)
    return batch.T, timed(prep, 20), timed(out, 20)


# (decode sequences, prefill chunks of 512): a graph decode step at C256 (~175 x 4 rows) and mixed steps.
ROT_SHAPES = ((175, 0), (175, 2), (175, 5), (256, 12))
# Prefill chunks (rows T, cached tokens H): the engine's default step budget is 8192 tokens.
PF_SHAPES = ((8192, 0), (8192, 16384), (3808, 8192))


def bench_pf(rec, dev, T, H, dump=None):
    """One prefill chunk as the engine runs it: prep_rk (rotations, the chunk's rows into its image, image assembly of
    keys [0, H)) and out_rk with its commit (MX encoder, window page / sink copies). Returns (prep us, out us); `dump`:
    the outputs of one prep + out each (bitwise comparison across builds)."""
    batch = Batch([T], [H + T], seed=5, extra_pages=1)
    st = RkStore(batch.num_pages, slots=1, scratch_pages=batch.num_pages)
    fill_random(st, 7)
    slots = torch.zeros(1, dtype=torch.int32, device=DEV)
    qkv, qw, kw = rk_inputs(T, 11, rec)
    spt = rk_scratch_pt(batch)
    pf = st.scratch(spt, batch.stride)
    wpt = rk_wpt(st, batch, 0, slots)  # held: kv carries its raw pointer
    kv = st.kv(wpt)
    q8 = torch.zeros(T, HQ, D, dtype=FP8, device=DEV)
    g = torch.Generator(device=DEV).manual_seed(13)
    o = (torch.randn(T, HQ * D, device=DEV, generator=g) * 40).to(torch.bfloat16)
    xq = torch.zeros(T, OUT_DIM, dtype=torch.uint8, device=DEV)
    xsf = torch.zeros(gemm.mxfp8_act_sf_bytes(T, O_PROJ_N, OUT_DIM), dtype=torch.uint8, device=DEV)
    snap_t = torch.zeros(1, dtype=torch.int32, device=DEV)
    units = (H + T) // 64 - H // 64
    commit = attn.CommitRkArgs(
        kv=kv, pf=pf, ckpt_snap_base=st.snap.data_ptr(), ckpt_bytes=RK_SINK_BYTES, counters=st.counters.data_ptr(),
        seqs=attn.PagedSeqs(batch.page_table.data_ptr(), batch.stride, batch.kv.data_ptr(), batch.cu.data_ptr()),
        slots=slots.data_ptr(), snap=snap_t.data_ptr(), num_seqs=1,
        num_decode_seqs=0, num_snap=0, enc_ctas=16 * max(units, 1))

    def prep():
        attn.prep_rk(
            q_fp8=ptr(q8), kv=kv, pf=pf, counters=ptr(st.counters), qkv=ptr(qkv), q_norm_w=ptr(qw), k_norm_w=ptr(kw),
            rk=dev.ref(), positions=ptr(batch.positions), page_table=ptr(batch.page_table),
            page_table_stride=batch.stride, cu_seqlens_q=ptr(batch.cu), slots=ptr(slots), num_seqs=1,
            num_decode_seqs=0, num_tokens=T, stream=stream())

    def out():
        attn.out_rk(xq=ptr(xq), xsf=ptr(xsf), o=ptr(o), gate=ptr(qkv), ld_gate=QKV_DIM, rk=dev.ref(), m=T, n=O_PROJ_N,
                    commit=commit, stream=stream())

    if dump:
        prep()
        out()
        torch.cuda.synchronize()
        torch.save({"q8": q8.view(torch.uint8).cpu(), "img": st.img.cpu(), "window": st.window.cpu(),
                    "sinks": st.sinks.cpu(), "pages": st.pages.cpu(), "counters": st.counters.cpu(), "xq": xq.cpu(),
                    "xsf": xsf.cpu()}, dump)
    return timed(prep, 20), timed(out, 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--parts", default="rot,asm,enc", help="comma list of rot, asm, enc, pf")
    ap.add_argument("--dump", help="rot / pf: save each shape's outputs to <dump>-<D>-<P>.pt / <dump>-pf-<T>-<H>.pt")
    args = ap.parse_args()
    assert RECIPE, "set Q36K_RUBIKV_RECIPE"
    parts = args.parts.split(",")
    rec, dev = rk_load(args.layer)
    res = {"sm": BUNDLE_SM, "gpu": torch.cuda.get_device_name(), "rot": [], "asm": [], "enc": [], "pf": []}
    for D_, P in ROT_SHAPES if "rot" in parts else ():
        T, tp, to = bench_rot(rec, dev, D_, P, f"{args.dump}-{D_}-{P}.pt" if args.dump else None)
        res["rot"].append({"D": D_, "P": P, "T": T, "prep_us": tp, "out_us": to})
        print(f"rot D {D_} P {P} (T {T}): prep_rk {tp:.1f} us, out_rk {to:.1f} us", flush=True)
    for B in (1, 4) if "asm" in parts else ():
        base = bench_asm(rec, dev, B, 0)
        for H in (8192, 40960):
            t = bench_asm(rec, dev, B, H)
            r = {"B": B, "H": H, "us": t, "base_us": base, "asm_us": t - base, "ns_per_hist_token": (t - base) * 1e3 / (B * H)}
            res["asm"].append(r)
            print(f"asm B {B} H {H}: prep_rk {t:.1f} us (H 0: {base:.1f}), assembly {t - base:.1f} us, "
                  f"{r['ns_per_hist_token']:.3f} ns / history token / layer", flush=True)
    for D_ in (64, 256) if "enc" in parts else ():
        base = bench_enc(rec, dev, D_, 0)
        for U in (1, 16, D_):
            t = bench_enc(rec, dev, D_, U)
            res["enc"].append({"D": D_, "U": U, "us": t, "base_us": base, "enc_us": t - base})
            print(f"enc D {D_} U {U}: out_rk {t:.1f} us (U 0: {base:.1f}), encoder {t - base:.1f} us", flush=True)
    for T, H in PF_SHAPES if "pf" in parts else ():
        tp, to = bench_pf(rec, dev, T, H, f"{args.dump}-pf-{T}-{H}.pt" if args.dump else None)
        res["pf"].append({"T": T, "H": H, "prep_us": tp, "out_us": to})
        print(f"pf T {T} H {H}: prep_rk {tp:.1f} us, out_rk {to:.1f} us", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
