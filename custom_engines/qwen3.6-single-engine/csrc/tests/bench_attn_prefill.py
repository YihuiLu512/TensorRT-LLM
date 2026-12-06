"""Prefill attention kernel choice at the engine's mixed-step shapes (run on a GPU node, --gpu-lock).

  PYTHONPATH=<dir of _q36k.abi3.so> python3 bench_attn_prefill.py [--out results.json] [--shapes name,...]

For every shape (1-4 prefill chunks of 300-3000 new tokens on 30K-200K cached KV, FP8 pages of 128 tokens,
page-table stride 2057 as in the engine) it times attn.prefill with each applicable kernel:
  kf        attn.prefill_plan_make with host staging (what the engine runs), work list uploaded once
  ctx       trtllm-gen context kernel
  gen_s<S>  trtllm-gen generation kernel with S KV splits (sm_count = S x grid CTAs)
and records which one the planner picks with staging (engine) and without it (trtllm-gen cost model).
KV pages are random, disjoint per rotation: consecutive launches read different page sets (>= 512 MB in
total, more than the 120 MB L2), as consecutive layers do in the engine. Times are CUDA-event means over
back-to-back launches queued behind a sleep kernel (no host gaps); min over repeats (the node is shared).
Host cost of plan_make (binding call included) and GPU time of the work-list upload are reported separately.
"""
import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from q36k import attn, ptr, stream  # noqa: E402
from test_attn import D, DEV, FP8, GENERATION, HKV, HQ, KF, KF_STRIDE, OUT_DIM, PAGE, Plan  # noqa: E402

GROUP = HQ // HKV
GEN_TOKENS_PER_CTA = 128 // GROUP
GEN_SPLITS = range(1, 9)  # kPrefillMaxSplits in attn_fmha.cu
ROTATE_BYTES = 512 << 20

# Engine workspace: crates/q36-model/src/workspace.rs sizes it with (max_seqs, DECODE_MAX_Q_LEN, max_model_len).
WS_BYTES = attn.workspace_bytes(160, 16, 262144)
WORKSPACE = torch.empty(WS_BYTES, dtype=torch.uint8, device=DEV)
attn.workspace_init(ptr(WORKSPACE), WS_BYTES, stream())
STAGING = torch.empty(attn.prefill_plan_host_bytes(), dtype=torch.uint8, pin_memory=True)
# Generation-kernel split-KV CTAs that fit (attn_fmha.cu: scratch after 4 MiB / (128 rows x 1032 B), 16384 semaphores).
GEN_MAX_CTAS = min((WS_BYTES - (4 << 20)) // (128 * (4 * D + 8)), 16384)

K = 1000
# (name, new tokens per chunk, cached KV per chunk); kv_len after the step = cached + new.
SHAPES = [
    ("1x300@30K", [300], [30 * K]),
    ("1x300@200K", [300], [200 * K]),
    ("1x800@40K", [800], [40 * K]),
    ("1x1500@70K", [1500], [70 * K]),
    ("1x1500@150K", [1500], [150 * K]),
    ("1x3000@30K", [3000], [30 * K]),
    ("1x3000@200K", [3000], [200 * K]),
    ("2x800@40K,150K", [800, 800], [40 * K, 150 * K]),
    ("2x300,2500@100K,60K", [300, 2500], [100 * K, 60 * K]),
    ("2x1500@70K,70K", [1500, 1500], [70 * K, 70 * K]),
    ("3x500,1500,2500@35K,90K,180K", [500, 1500, 2500], [35 * K, 90 * K, 180 * K]),
    ("4x300,800,1500,3000@30K,70K,120K,200K", [300, 800, 1500, 3000], [30 * K, 70 * K, 120 * K, 200 * K]),
    ("4x3000,1500,800,300@30K,70K,120K,200K", [3000, 1500, 800, 300], [30 * K, 70 * K, 120 * K, 200 * K]),
    ("4x300@50K,100K,150K,200K", [300] * 4, [50 * K, 100 * K, 150 * K, 200 * K]),
    ("4x700@40K,60K,80K,100K", [700] * 4, [40 * K, 60 * K, 80 * K, 100 * K]),
]
# The MTP layer sees the same chunks shifted by one token (one more row and KV token per chunk).
MTP_OF = ["1x1500@70K", "2x800@40K,150K", "4x300,800,1500,3000@30K,70K,120K,200K", "1x300@30K"]
SHARED_PAGES = 250  # 32,000 tokens; capped below the shortest chunk's KV


def timeit(fn, n_launch, repeats=5, sleep_cycles=20_000_000):
    """Mean us per launch over n_launch back-to-back launches queued behind a sleep kernel; min over repeats."""
    fn(0)
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeats):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(sleep_cycles)
        s.record()
        for i in range(n_launch):
            fn(i)
        e.record()
        torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) / n_launch * 1e3)
    return best


class Setup:
    """R disjoint random page sets of one shape in one FP8 pool; q, out and length buffers. shared_pages > 0:
    within a set, every sequence's first shared_pages pages are the same physical pages (a common system prompt
    in the prefix cache)."""

    def __init__(self, q_lens, kv_lens, seed=0, shared_pages=0):
        self.q_lens, self.kv_lens = list(q_lens), list(kv_lens)
        self.B, self.T = len(q_lens), sum(q_lens)
        pages = [math.ceil(k / PAGE) for k in kv_lens]
        shared_pages = min(shared_pages, min(pages) - 1)
        self.shared = shared_pages
        set_pages = shared_pages + sum(pages) - shared_pages * self.B
        self.R = max(2, min(16, math.ceil(ROTATE_BYTES / (set_pages * HKV * PAGE * 2 * D))))
        self.num_pages = self.R * set_pages + 7
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(self.num_pages, generator=g).to(torch.int32)
        self.pts = []
        o = 0
        for _ in range(self.R):
            pt = torch.full((self.B, KF_STRIDE), -1, dtype=torch.int32)
            shared = perm[o : o + shared_pages]
            o += shared_pages
            for b, n in enumerate(pages):
                pt[b, :shared_pages] = shared
                pt[b, shared_pages:n] = perm[o : o + n - shared_pages]
                o += n - shared_pages
            self.pts.append(pt.to(DEV))
        gd = torch.Generator(device=DEV).manual_seed(seed + 1)
        self.cache = torch.empty(self.num_pages, HKV, PAGE, 2 * D, dtype=FP8, device=DEV)
        for p0 in range(0, self.num_pages, 2048):
            p1 = min(self.num_pages, p0 + 2048)
            self.cache[p0:p1] = torch.randn(p1 - p0, HKV, PAGE, 2 * D, device=DEV, generator=gd).to(FP8)
        cu = [0]
        for q in q_lens:
            cu.append(cu[-1] + q)
        self.cu = torch.tensor(cu, dtype=torch.int32, device=DEV)
        self.kv = torch.tensor(kv_lens, dtype=torch.int32, device=DEV)
        self.q = torch.randn(self.T, HQ, D, device=DEV, generator=gd).to(FP8)
        self.out = torch.zeros(self.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)

    def plan(self, kf):
        return attn.prefill_plan_make(ptr(STAGING) if kf else None, self.q_lens, self.kv_lens, 0, KF_STRIDE, WS_BYTES)

    def launch(self, plan, r):
        attn.prefill(
            out=ptr(self.out), q_fp8=ptr(self.q), kv_cache=ptr(self.cache), num_pages=self.num_pages,
            seqs=attn.PagedSeqs(ptr(self.pts[r % self.R]), KF_STRIDE, ptr(self.kv), ptr(self.cu)),
            num_seqs=self.B, num_tokens=self.T, max_q_len=max(self.q_lens),
            max_kv_len=max(self.kv_lens), plan=plan, softmax_scale=attn.SOFTMAX_SCALE, workspace=ptr(WORKSPACE),
            workspace_bytes=WS_BYTES, stream=stream())

    def grid_ctas(self):
        return math.ceil(max(self.q_lens) / GEN_TOKENS_PER_CTA) * HKV * self.B


def describe(p, grid):
    if p.tactic == GENERATION:
        return f"gen_s{p.sm_count // grid}" if p.sm_count % grid == 0 else f"gen_sm{p.sm_count}"
    if p.tactic == KF:
        return f"kf(t{p.kf_tactic},nwork {p.kf_num_work_rows},nslot {p.kf_num_slots})"
    return "ctx"


def host_costs(st):
    """us per plan_make call (binding call included; a trivial binding call is reported for reference) and upload."""
    n = 200
    t0 = time.perf_counter()
    for _ in range(n):
        attn.prefill_plan_host_bytes()
    noop = (time.perf_counter() - t0) / n * 1e6
    res = {"call_noop_us": noop}
    for kf in (True, False):
        st.plan(kf)
        t0 = time.perf_counter()
        for _ in range(n):
            st.plan(kf)
        res["plan_make_us_kf" if kf else "plan_make_us_nokf"] = (time.perf_counter() - t0) / n * 1e6
    p = st.plan(True)
    if p.tactic == KF:
        res["upload_bytes"] = (p.kf_num_work_rows * 12 * 4 + p.kf_num_cta_bins * 4 + p.kf_num_merge_rows * 8 * 4
                               + p.kf_num_merge_bins * 4)
        res["upload_gpu_us"] = timeit(lambda i: attn.prefill_plan_upload(
            p, ptr(STAGING), ptr(WORKSPACE), WS_BYTES, stream()), 50)
    return res


def bench_shape(name, q_lens, cached, n_launch, passes, shared_pages=0):
    kv_lens = [c + q for c, q in zip(cached, q_lens)]
    st = Setup(q_lens, kv_lens, shared_pages=shared_pages)
    grid = st.grid_ctas()
    p_kf, p_nokf = st.plan(True), st.plan(False)
    cands = {"ctx": Plan()}
    for s in GEN_SPLITS:
        if s * grid <= GEN_MAX_CTAS:  # the planner's cap (split-KV scratch and semaphores)
            cands[f"gen_s{s}"] = Plan(GENERATION, s * grid)
    if p_kf.tactic == KF:
        cands["kf"] = p_kf
        # The work list has one device location; upload it once (the gen/ctx launches do not touch it).
        attn.prefill_plan_upload(p_kf, ptr(STAGING), ptr(WORKSPACE), WS_BYTES, stream())
    err, runs = {}, {c: [] for c in cands}
    ref = None
    for cname, p in cands.items():
        st.out.zero_()
        st.launch(p, 0)
        torch.cuda.synchronize()
        o = st.out.float()
        if ref is None:
            ref = o
        else:
            err[cname] = ((o - ref).norm() / ref.norm()).item()
    for _ in range(passes):  # round robin, so a transient neighbour on the shared GPU hits all candidates
        for cname, p in cands.items():
            runs[cname].append(timeit(lambda i: st.launch(p, i), n_launch))
    times = {c: min(v) for c, v in runs.items()}
    chosen = "kf" if p_kf.tactic == KF else describe(p_kf, grid)
    nokf = describe(p_nokf, grid)
    best = min(times, key=times.get)
    tok_k = sum(q_lens) / 1000
    r = {
        "name": name, "q_lens": q_lens, "kv_lens": kv_lens, "tokens": sum(q_lens), "rotations": st.R,
        "shared_prefix_pages": st.shared,
        "grid_ctas_gen": grid, "engine_choice": chosen, "engine_plan": describe(p_kf, grid),
        "costmodel_choice": nokf, "times_us": times, "pass_times_us": runs, "rel_l2_vs_ctx": err, "best": best,
        "engine_over_best": times.get(chosen, float("nan")) / times[best],
        "costmodel_over_best_trtllm": times.get(nokf, float("nan")) / min(
            v for k, v in times.items() if k != "kf"),
        "engine_us_per_1k_tok_per_layer": times.get(chosen, float("nan")) / tok_k,
        "best_us_per_1k_tok_per_layer": times[best] / tok_k,
        "host": host_costs(st),
    }
    del st
    torch.cuda.empty_cache()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--shapes", default=None, help="';'-separated shape names (default: all + MTP)")
    ap.add_argument("--launches", type=int, default=40)
    ap.add_argument("--passes", type=int, default=3)
    args = ap.parse_args()
    shapes = [(n, list(q), list(c), 0) for n, q, c in SHAPES]
    shapes += [("mtp:" + n, [x + 1 for x in q], c, 0) for n, q, c in SHAPES if n in MTP_OF]
    # Multi-chunk launches whose chunks share a ~32K-token system prompt (the workload's per-workflow prefix).
    shapes += [("shared32K:" + n, q, c, SHARED_PAGES) for n, q, c in SHAPES if len(q) > 1]
    if args.shapes:
        want = set(args.shapes.split(";"))
        shapes = [s for s in shapes if s[0] in want]
    props = torch.cuda.get_device_properties(0)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,pstate", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    meta = {"node": socket.gethostname(), "sms": props.multi_processor_count, "gpu": props.name,
            "clocks_before": smi, "workspace_bytes": WS_BYTES, "launches_per_timing": args.launches,
            "passes": args.passes,
            "lib": sys.modules["_q36k"].__file__}
    print(json.dumps(meta))
    rows = []
    for name, q, c, sp in shapes:
        r = bench_shape(name, q, c, args.launches, args.passes, sp)
        rows.append(r)
        t = " ".join(f"{k} {v:.1f}" for k, v in r["times_us"].items())
        print(f"{name:40s} eng={r['engine_choice']:4s} cm={r['costmodel_choice']:7s} best={r['best']:7s} "
              f"eng/best={r['engine_over_best']:.3f} eng us/1Ktok={r['engine_us_per_1k_tok_per_layer']:.1f} | {t}"
              f" | plan {r['host']['plan_make_us_kf']:.1f} us | kf relL2 vs ctx {r['rel_l2_vs_ctx'].get('kf', 0):.4f}",
              flush=True)
    meta["clocks_after"] = subprocess.run(
        ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,pstate", "--format=csv,noheader"],
        capture_output=True, text=True).stdout.strip()
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"meta": meta, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
