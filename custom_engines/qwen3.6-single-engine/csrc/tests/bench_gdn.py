"""Timing of the gdn kernels vs the vLLM VR recipe kernels on the same GPU (run on a GPU node, --gpu-lock).

  PYTHONPATH=<dir of _q36k.abi3.so> python3 bench_gdn.py --recipe-src <dir with gdn_mtp_cuda.py, gdn_conv_cuda.py>
      [--out results.json]

Recipe kernels (vLLM d48687fdee + FlashInfer 0.6.18.post1 of the image):
  decode/verify: Triton causal_conv1d_update (spec window, image vLLM) + gdn_mtp_cuda (tune RS=1+PF=212; WY kernel,
                 used by the recipe for >= 36 requests), built from the d48687fdee sources with torch cpp_extension.
  prefill:       gdn_conv_cuda (fused conv+prep, CUDA) + flashinfer.gdn_prefill.chunk_gated_delta_rule (bf16 state
                 pool via state_indices, in place).
Per-kernel times are CUDA-event means over many back-to-back launches (state buffers mutate between iterations,
as in serving).
Q36K_GDN_DECODE=small: the decode rows time gdn.decode_small (test_gdn.DECODE).
"""
import argparse
import ast
import hashlib
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from q36k import gdn, gemm
from test_gdn import (BA, CONV, CONV_ROWS, D, DECODE, HK, HV, MAXQ, OUT, OUT_PROJ_N, QKVZ, TACTICS, Pools, QBuf,  # noqa
                      Weights, force_tactic, i32, make_batch, ref_gated_norm, ref_run, rel, stream, vptr, dec_ba)

DEV = "cuda"
CKPT_MODE = "last"


def timeit(fn, iters=50, warmup=5, repeats=5):
    """Mean us per call over `iters` back-to-back calls; min over `repeats` (the node is shared)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeats):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) / iters * 1e3)
    return best


def timeit_graph(fn, iters=20, repeats=5):
    """Mean us per call of `iters` calls captured in one CUDA graph (GPU time incl. the gaps between kernels, no
    host launch cost); min over `repeats` replays."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        fn()  # warm-up outside the capture
        with torch.cuda.graph(g, stream=s):
            for _ in range(iters):
                fn()
    torch.cuda.current_stream().wait_stream(s)
    g.replay()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeats):
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        g.replay()
        en.record()
        torch.cuda.synchronize()
        best = min(best, st.elapsed_time(en) / iters * 1e3)
    return best


def src_const(path, name):
    tree = ast.parse(open(path).read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def build_ext(source, name, extra=()):
    import torch.utils.cpp_extension as cpp
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}a"
    bdir = os.path.join(os.environ.get("QE_LOCAL", "/tmp"), "gdn-bench-ext", arch)
    os.makedirs(bdir, exist_ok=True)
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    src = os.path.join(bdir, f"{name}_{digest}.cu")
    if not os.path.exists(src):
        open(src, "w").write(source)
    orig = cpp._get_cuda_arch_flags
    cpp._get_cuda_arch_flags = lambda cflags=None: [f"-gencode=arch=compute_{arch},code=sm_{arch}"]
    try:
        return cpp.load(name=f"{name}_{digest}", sources=[src], extra_cuda_cflags=["-O3", "-std=c++20"] + list(extra),
                        extra_cflags=["-O3", "-std=c++20"], build_directory=bdir, verbose=False)
    finally:
        cpp._get_cuda_arch_flags = orig


class Recipe:
    def __init__(self, src_dir):
        mtp = os.path.join(src_dir, "gdn_mtp_cuda.py")
        s = src_const(mtp, "_SOURCE")
        self.mtp = build_ext("#define GMR_RS 1\n#define GMR_PF 212\n" + s, "gmr_tuned")
        self.wy = build_ext("#define GWY_PDL 0\n" + src_const(mtp, "_WY_SOURCE"), "gwy")
        conv = os.path.join(src_dir, "gdn_conv_cuda.py")
        self.conv = build_ext(src_const(conv, "_SOURCE"), "gk2", ["-fmad=false", "-DGK2_MIXED_ADD=1"])
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
        self.conv_update = causal_conv1d_update
        from flashinfer.gdn_prefill import chunk_gated_delta_rule
        self.chunk = chunk_gated_delta_rule


# ---------------------------------------------------------------------------------------------------------------


def bench_decode(Wt, R, B, T=5, n_acc=3, cold=False, fold=False):
    """T tokens per sequence (max_q = T). n_acc: pending tokens per slot (int; "T": = T, the steady state of fully
    accepted steps), or "rand" (uniform 1..T per slot, fixed seed). cold: rotate over enough copies of the state
    pools (one per "layer") that L2 holds none of a call's states, as in serving. fold: b / a formed in the kernel
    (in_proj_ba from xn, as the engine's decode-only batches) instead of ba rows."""
    if n_acc == "T":
        n_acc = T
    rows = B * T
    gen = torch.Generator(device=DEV).manual_seed(B)
    qkvz = torch.randn(rows, QKVZ, device=DEV, generator=gen).bfloat16()
    ba = torch.randn(rows, BA, device=DEV, generator=gen).bfloat16()
    gate = dec_ba(ba)
    if fold:
        xn = torch.randn(rows, 2048, device=DEV, generator=gen).bfloat16()
        w_ba = (torch.randn(BA, 2048, device=DEV, generator=gen) * 0.033).bfloat16()
        gate = dec_ba(None, xn, w_ba)
    res = {"B": B, "T": T, "n_commit": n_acc, "cold": cold, "fold": fold}
    # ours: one slot per request (slots spread over a pool of 2B)
    nl = max(2, -(-480 // B)) if cold else 1
    pools = []
    for _ in range(nl):
        P = Pools(2 * B)
        P.ssm.normal_(0, 0.05)
        P.conv.normal_()
        if n_acc == "rand":
            g = torch.Generator().manual_seed(7)
            P.n_commit.copy_(torch.randint(1, T + 1, (2 * B,), generator=g, dtype=torch.int32))
        else:
            P.n_commit.fill_(n_acc)
        pools.append((P, P.state(), P.ckpt()))
    slots = list(range(0, 2 * B, 2))
    cu = i32([i * T for i in range(B + 1)])
    positions = torch.arange(rows, dtype=torch.int32, device=DEV) + 1000
    b, keep = make_batch(cu, positions, i32(slots))
    qb = QBuf(rows)
    it = [0]

    def ours():
        P, st, ck = pools[it[0] % nl]
        it[0] += 1
        DECODE(out=None, ld_out=OUT, quant=qb.arg(), state=st, ckpt=ck, qkvz=vptr(qkvz), ld_qkvz=QKVZ, **gate,
               params=vptr(Wt.params), batch=b, num_commit=vptr(P.n_commit), num_seqs=B, max_q_len=T,
               stream=stream())
    res["ours_total_us"] = timeit(ours)
    res["ours_kernels"] = kernel_times(ours)
    # the unfused path's extra kernel: MXFP8 quantization of the bf16 output rows for out_proj
    out = torch.randn(rows, OUT, device=DEV).bfloat16()
    res["act_quant_kernels"] = kernel_times(
        lambda: gemm.quant_mxfp8(vptr(qb.xq), vptr(qb.xsf), vptr(out), OUT, rows, OUT_PROJ_N, OUT, stream()))
    if cold:
        # one CUDA graph of 20 calls over rotating pools: GPU time incl. the overlap of programmatic dependent
        # launches, which the per-kernel sum above double counts
        res["ours_graph_us"] = timeit_graph(ours)
        res["ours_gpu_us"] = sum(res["ours_kernels"].values())
        return res

    # recipe: 5 state slots per request, conv window [slots, 8192, 7] (dim-stride 1)
    if R is not None:
        nslot = B * T + 1
        state = (torch.randn(nslot, HV, D, D, device=DEV) * 0.05).bfloat16()
        si = torch.arange(1, nslot, dtype=torch.int32, device=DEV).view(B, T)
        acc = torch.full((B,), n_acc, dtype=torch.int32, device=DEV)
        conv_pool = torch.randn(B + 1, 3 + T - 1, CONV, device=DEV).bfloat16()
        conv_state = conv_pool.transpose(1, 2)
        conv_idx = torch.arange(1, B + 1, dtype=torch.int32, device=DEV)
        w = Wt.conv_w_hf.view(CONV, 4)
        x = qkvz[:, :CONV]
        z = qkvz[:, CONV:].view(rows, HV, D)
        bb, aa = ba[:, :HV], ba[:, HV:]
        a_log = Wt.a_log_hf.float()
        dtb = Wt.dt_bias_hf.float()
        qkv = torch.empty(rows, CONV, dtype=torch.bfloat16, device=DEV)
        o = torch.empty(rows, HV, D, dtype=torch.bfloat16, device=DEV)

        def conv():
            R.conv_update(x, conv_state, w, None, "silu", conv_state_indices=conv_idx, num_accepted_tokens=acc,
                          query_start_loc=cu, max_query_len=T, null_block_id=0, out=qkv)
        res["recipe_conv_us"] = timeit(conv)

        def mtp():
            assert R.mtp.run(qkv, aa, bb, a_log, dtb, si, cu, acc, state, z, Wt.normw, o, D ** -0.5, 1e-6, False)

        def wy():
            assert R.wy.run(qkv, aa, bb, a_log, dtb, si, cu, acc, state, z, Wt.normw, o, D ** -0.5, 1e-6, False)
        res["recipe_mtp_tuned_us"] = timeit(mtp)
        res["recipe_wy_us"] = timeit(wy)
        res["recipe_total_us"] = res["recipe_conv_us"] + (res["recipe_wy_us"] if B >= 36 else res["recipe_mtp_tuned_us"])
        # GPU kernel time only (no host launch gaps; what a CUDA graph replay costs)
        res["recipe_gpu_conv_us"] = gpu_sum(conv)
        res["recipe_gpu_mtp_tuned_us"] = gpu_sum(mtp)
        res["recipe_gpu_wy_us"] = gpu_sum(wy)
        res["recipe_gpu_us"] = res["recipe_gpu_conv_us"] + (res["recipe_gpu_wy_us"] if B >= 36 else
                                                           res["recipe_gpu_mtp_tuned_us"])
    res["ours_gpu_us"] = sum(res["ours_kernels"].values())
    return res


def gpu_sum(fn):
    return round(sum(kernel_times(fn).values()), 2)


def short_name(name):
    if "GatedDeltaNet" in name:
        return "fi_chunk"
    for short in ("decode_conv_kernel", "rec_kernel", "prefill_conv_kernel", "chunk_prep_kernel", "chunk_state_kernel",
                  "gated_norm_kernel", "fi_meta_kernel"):
        if short in name:
            return short
    return name


def kernel_times(fn, iters=20, repeats=3):
    """Mean CUDA time per call of each kernel launched by fn (torch profiler); min over `repeats`."""
    from torch.profiler import ProfilerActivity, profile
    fn()
    torch.cuda.synchronize()
    best = {}
    for _ in range(repeats):
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
        cur = {}
        for ev in prof.key_averages():
            if ev.device_type is not None and str(ev.device_type).endswith("CUDA") and ev.count:
                name = short_name(ev.key)
                t = ev.device_time_total if hasattr(ev, "device_time_total") else ev.cuda_time_total
                cur[name] = cur.get(name, 0.0) + t / iters
        for name, t in cur.items():
            best[name] = min(best.get(name, float("inf")), round(t, 2))
    return best


def prefill_positions(lens, pos0):
    """Start position of each sequence: pos0 + 10007 i (unaligned, distinct 128-phases)."""
    return [pos0 + 10007 * i for i in range(len(lens))]


def bench_prefill(Wt, R, lens, pos0=4096, tactics=None):
    """tactics: label -> forced gdn.PrefillTactic (None: automatic); default the automatic choice alone."""
    tactics = tactics or {"auto": None}
    n = len(lens)
    rows = sum(lens)
    gen = torch.Generator(device=DEV).manual_seed(rows)
    qkvz = torch.randn(rows, QKVZ, device=DEV, generator=gen).bfloat16()
    ba = torch.randn(rows, BA, device=DEV, generator=gen).bfloat16()
    p0s = prefill_positions(lens, pos0)
    res = {"lens": lens, "pos0s": p0s}
    P = Pools(n + 1)
    P.ssm.normal_(0, 0.05)
    cu_l = [0]
    for L in lens:
        cu_l.append(cu_l[-1] + L)
    cu = i32(cu_l)
    positions = torch.cat([torch.arange(p, p + L, dtype=torch.int32) for p, L in zip(p0s, lens)]).to(DEV)
    slots = i32(list(range(1, n + 1)))
    ck_start = ck_dst = None
    if CKPT_MODE == "last":
        # as the engine calls it: one entry per crossed boundary, only the last one requested (-1 elsewhere)
        starts, dsts = [], []
        for i, (p, L) in enumerate(zip(p0s, lens)):
            nb = (p + L) // 128 - p // 128
            starts.append(len(dsts))
            dsts += [-1] * (nb - 1) + [i] if nb else []
        ck_start, ck_dst = i32(starts), i32(dsts + [-1])
    res["ckpt"] = CKPT_MODE
    b, keep = make_batch(cu, positions, slots, ck_start, ck_dst)
    out = torch.empty(rows, OUT, dtype=torch.bfloat16, device=DEV)
    wsb = gdn.prefill_workspace_bytes(n, rows)
    ws = torch.empty(wsb, dtype=torch.uint8, device=DEV)
    st, ck = P.state(), P.ckpt()

    def ours():
        gdn.prefill(out=vptr(out), ld_out=OUT, quant=None, state=st, ckpt=ck, num_commit=None, qkvz=vptr(qkvz),
                    ld_qkvz=QKVZ, ba=vptr(ba), ld_ba=BA, params=vptr(Wt.params), batch=b, num_seqs=n, row0=0,
                    num_rows=rows, conv_done=None, workspace=vptr(ws), workspace_bytes=wsb, stream=stream())

    def measure():
        return {"total_us": timeit(ours, iters=20), "graph_us": timeit_graph(ours), "kernels": kernel_times(ours)}

    gdn.init()
    res["paths"] = {}
    for name, tactic in tactics.items():
        if tactic is None:  # automatic dispatch: no hook needed (libraries before the hook)
            r = measure()
        else:
            with force_tactic(tactic):
                r = measure()
        r["gpu_us"] = round(sum(r["kernels"].values()), 2)
        res["paths"][name] = r
    if R is not None:
        x = qkvz[:, :CONV]
        conv_pool = torch.randn(n + 1, CONV_ROWS, CONV, device=DEV).bfloat16()
        # gk2 conv-state view [slots, dim, tok] with dim stride 1 (vectorized path)
        cs = conv_pool.transpose(1, 2)
        cidx = slots
        hinit = torch.ones(n, dtype=torch.bool, device=DEV)
        bb, aa = ba[:, :HV], ba[:, HV:]
        q = torch.empty(rows, HK, D, dtype=torch.bfloat16, device=DEV)
        k = torch.empty_like(q)
        v = torch.empty(rows, HV, D, dtype=torch.bfloat16, device=DEV)
        g = torch.empty(rows, HV, dtype=torch.float32, device=DEV)
        beta = torch.empty_like(g)
        a_log = Wt.a_log_hf.float()
        dtb = Wt.dt_bias_hf.float()
        tph = 4 if 1024 * n > rows else 8

        def conv():
            assert R.conv.run(x, Wt.conv_w_hf.view(CONV, 4), cs, cidx, hinit, cu, n, aa, bb, a_log, dtb, q, k, v, g, beta,
                              HK, tph, 0)
        res["recipe_conv_us"] = timeit(conv, iters=20)
        pool = (torch.randn(n + 1, HV, D, D, device=DEV) * 0.05).bfloat16()
        o = torch.empty(rows, HV, D, dtype=torch.bfloat16, device=DEV)

        def chunk():
            R.chunk(q, k, v, g, beta, D ** -0.5, initial_state=pool, output_final_state=True, cu_seqlens=cu,
                    use_qk_l2norm_in_kernel=False, output=o, output_state=pool, state_indices=slots)
        res["recipe_chunk_us"] = timeit(chunk, iters=20)
        res["recipe_chunk_kernels"] = kernel_times(chunk)
        res["recipe_total_us"] = res["recipe_conv_us"] + res["recipe_chunk_us"]
        res["recipe_gpu_us"] = gpu_sum(conv) + sum(res["recipe_chunk_kernels"].values())
    return res


def accuracy_vs_flashinfer(Wt, R, L=512):
    """Post-norm output error vs the fp32 recurrent reference: ours vs FlashInfer chunk (same q/k/v/g/beta prep)."""
    gen = torch.Generator(device=DEV).manual_seed(1)
    qkvz = torch.randn(L, QKVZ, device=DEV, generator=gen).bfloat16()
    ba = torch.randn(L, BA, device=DEV, generator=gen).bfloat16()
    S0 = (torch.randn(HV, D, D, device=DEV, generator=gen) * 0.05).bfloat16()
    hist = torch.randn(3, CONV, device=DEV, generator=gen).bfloat16()
    ref, S, _, _ = ref_run(Wt, S0.float(), hist.float(), qkvz, ba)
    P = Pools(2)
    P.ssm[1] = S0
    P.conv[1, :3] = hist
    b, keep = make_batch(i32([0, L]), torch.arange(1000, 1000 + L, dtype=torch.int32, device=DEV), i32([1]))
    out = torch.empty(L, OUT, dtype=torch.bfloat16, device=DEV)
    wsb = gdn.prefill_workspace_bytes(1, L)
    ws = torch.empty(wsb, dtype=torch.uint8, device=DEV)
    gdn.prefill(out=vptr(out), ld_out=OUT, quant=None, state=P.state(), ckpt=P.ckpt(), num_commit=None,
                qkvz=vptr(qkvz),
                ld_qkvz=QKVZ, ba=vptr(ba), ld_ba=BA, params=vptr(Wt.params), batch=b, num_seqs=1, row0=0, num_rows=L,
                conv_done=None, workspace=vptr(ws), workspace_bytes=wsb, stream=stream())
    torch.cuda.synchronize()
    res = {"L": L, "ours_out_rel": rel(out, ref), "ours_state_rel": rel(P.ssm[1], S)}
    if R is not None:
        # FlashInfer on the reference's prep (fp32 conv -> bf16), g as decay factor exp(g)
        x = torch.cat([hist.float(), qkvz[:, :CONV].float()])
        y = F.silu(sum(Wt.w[:, j] * x[j:j + L] for j in range(4))).bfloat16().float()
        q = y[:, :2048].view(L, HK, D)
        k = y[:, 2048:4096].view(L, HK, D)
        q = (q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6)).bfloat16()
        k = (k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)).bfloat16()
        v = y[:, 4096:].view(L, HV, D).bfloat16()
        g = torch.exp(Wt.neg_a * F.softplus(ba[:, HV:].float() + Wt.dtb)).contiguous()
        beta = torch.sigmoid(ba[:, :HV].float()).contiguous()
        pool = torch.zeros(2, HV, D, D, dtype=torch.bfloat16, device=DEV)
        pool[1] = S0
        o = torch.empty(L, HV, D, dtype=torch.bfloat16, device=DEV)
        R.chunk(q, k, v, g, beta, D ** -0.5, initial_state=pool, output_final_state=True,
                cu_seqlens=i32([0, L]), use_qk_l2norm_in_kernel=False, output=o, output_state=pool,
                state_indices=i32([1]))
        torch.cuda.synchronize()
        fo = ref_gated_norm(o.float(), qkvz[:, CONV:], Wt.normw).bfloat16()
        res["flashinfer_out_rel"] = rel(fo, ref)
        res["flashinfer_state_rel"] = rel(pool[1], S)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe-src", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ckpt", choices=["none", "last"], default="last",
                    help="prefill checkpoint requests: none (ckpt_dst NULL) or the engine's (last boundary)")
    ap.add_argument("--only", choices=["decode", "prefill"], default=None)
    ap.add_argument("--prefill", default=None,
                    help="comma list of prefill cases: L, NxL or L1+L2+... (mixed lengths)")
    ap.add_argument("--pos0", type=int, default=4096,
                    help="prefill: start position of sequence 0 (sequence i: pos0 + 10007 i), with initial state")
    ap.add_argument("--paths", default="auto",
                    help="prefill paths to time: comma list of auto,ours,fi,fi-vs2,fi-cp (forced via the test hook)")
    ap.add_argument("--cp-m", type=int, default=0, help="segments of the fi-cp path (0 = cost model)")
    ap.add_argument("--decode-b", default=None, help="comma list of decode batch sizes (default 16,64,128)")
    ap.add_argument("--decode-t", default="5", help="comma list of tokens per decode sequence (max_q; default 5)")
    ap.add_argument("--nacc", default=None,
                    help="comma list of pending counts: 1..6 (1..7 for T = 7), T (= tokens per sequence) or rand "
                         "(default 1,3,5)")
    ap.add_argument("--cold", action="store_true", help="decode: rotate state pools so L2 holds none (no recipe)")
    ap.add_argument("--fold", action="store_true", help="decode: in-kernel in_proj_ba (ba = NULL, from xn)")
    args = ap.parse_args()
    global CKPT_MODE
    CKPT_MODE = args.ckpt
    Wt = Weights()
    R = Recipe(args.recipe_src) if args.recipe_src else None
    props = torch.cuda.get_device_properties(0)
    result = {"device": props.name, "sms": props.multi_processor_count, "node": os.uname().nodename,
              "real_weights": Wt.real, "cp_m": args.cp_m, "decode": [], "prefill": []}
    if args.only != "prefill":
        if not args.cold:
            result["accuracy"] = accuracy_vs_flashinfer(Wt, R)
            print(json.dumps(result["accuracy"]))
        bs = [int(x) for x in args.decode_b.split(",")] if args.decode_b else ([64] if args.quick else [16, 64, 128])
        naccs = ([x if x in ("rand", "T") else int(x) for x in args.nacc.split(",")] if args.nacc else
                 ([3] if args.quick else [1, 3, 5]))
        for B in bs:
            for T in [int(x) for x in args.decode_t.split(",")]:
                for nacc in naccs:
                    r = bench_decode(Wt, None if args.cold else R, B, T=T, n_acc=nacc, cold=args.cold, fold=args.fold)
                    print(json.dumps(r))
                    result["decode"].append(r)
    if args.only != "decode":
        cases = [[512], [2048], [8192]] if not args.quick else [[2048]]
        if not args.quick:
            cases += [[1024] * 8, [256] * 16]
        if args.prefill:
            cases = [[int(x) for x in c.split("+")] if "+" in c else
                     [int(c.split("x")[1])] * int(c.split("x")[0]) if "x" in c else [int(c)]
                     for c in args.prefill.split(",")]
        tactics = {name: TACTICS[name] for name in args.paths.split(",")}
        if "fi-cp" in tactics:
            tactics["fi-cp"] = gdn.PrefillTactic.ContextParallel(num_segments=args.cp_m)
        result["pos0"] = args.pos0
        for lens in cases:
            r = bench_prefill(Wt, R, lens, pos0=args.pos0, tactics=tactics)
            r.pop("recipe_chunk_kernels", None)
            print(json.dumps(r))
            result["prefill"].append(r)
    if args.out:
        json.dump(result, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
