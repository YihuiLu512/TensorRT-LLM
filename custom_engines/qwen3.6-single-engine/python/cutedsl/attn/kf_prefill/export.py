"""AOT-export the Kernel Factory paged-FP8 prefill attention kernel forms to C (build step).

kernel.py is the KF solution as vendored in CentML vLLM d48687fdee
(vllm/third_party/kf_prefill_attn/kernel.py, KF candidate 511e91b9), with one change: the
``stream`` argument of ``PagedFp8Attn.__call__`` is annotated (``CUstream``) so that
``export_to_c`` can generate the C launcher. The variant list and the compile-time arguments mirror
vLLM's v1/attention/ops/kf_prefill_attn/runtime.py (``reachable_variants``, ``warmup``).

Writes into --out-dir (N = the SM count of the visible GPU, which sizes the persistent grids; names carry it so that
libq36k can embed the sets of several SM counts, csrc/CMakeLists.txt q36k_cute_export):
  kf_smN_v<id>.h / .o         CuTe DSL C export of each kernel form (cubin + host launcher)
  kf_dispatch.inc             C++: per form, module load + launch from a KfLaunchArgs; the set kKfSet_smN
Needs a GPU (compiles for the visible device) and the CuTe DSL (dev image).
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HQ, HKV, HDIM, PAGE = 16, 2, 256, 128


def reachable_variants(nops):
    """runtime.py reachable_variants(nops, precise=False): modes 0..5, packed/long forms."""
    out = []
    for m in range(6):
        b = 10 * m
        out += [b + k for k in (0, 4, 5, 9)]
        out += [nops + b + k for k in (0, 4, 5, 9)]
        out += [2 * nops + b + k for k in (1, 2, 6, 7)]
    return sorted(out)


LAUNCH_TEMPLATE = """
static {p}_Kernel_Module_t g_{p}_mod;
static void {p}_load() {{ {p}_Kernel_Module_Load(&g_{p}_mod); }}
static int32_t {p}_launch(const KfLaunchArgs& a) {{
  {p}_Tensor_rQ_t rQ = {{a.q, {{a.ntok, {hq}, {hd}}}, {{{hq} * {hd}, {hd}}}}};
  {p}_Tensor_rKV_t rKV = {{a.kv, {{a.npage, {hkv}, {page}, 2 * {hd}}},
                          {{{hkv} * {page} * 2 * {hd}, {page} * 2 * {hd}, 2 * {hd}}}}};
  {p}_Tensor_rBT_t rBT = {{a.bt, {{a.nreq, {maxp}}}, {{{maxp}}}}};
  {p}_Tensor_rO_t rO = {{a.out, {{a.ntok, {hq}, {hd}}}, {{{hq} * {hd}, {hd}}}}};
  {p}_Tensor_rPlan_t rPlan = {{a.plan, {{a.nwork, {plan_f}}}, {{{plan_f}}}}};
  {p}_Tensor_rBin_t rBin = {{a.bins, {{a.nbins}}}};
  {p}_Tensor_rPO_t rPO = {{a.po, {{a.nslot, {hd}, {mrow}}}, {{{hd} * {mrow}, {mrow}}}}};
  {p}_Tensor_rPML_t rPML = {{a.pml, {{a.nslot, 2, {mrow}}}, {{2 * {mrow}, {mrow}}}}};
  {p}_Tensor_rMrg_t rMrg = {{a.mrg, {{a.nmrg, {mrg_f}}}, {{{mrg_f}}}}};
  {p}_Tensor_rMBin_t rMBin = {{a.mbin, {{a.nmbin}}}};
  return cute_dsl_{p}_wrapper(&g_{p}_mod, &rQ, &rKV, &rBT, &rO, &rPlan, &rBin, &rPO, &rPML, &rMrg, &rMBin,
                              a.cnt_base, a.scale_log2, a.out_scale, a.nwork, a.nslot, a.stream);
}}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--maxp", type=int, default=2057, help="page-table row stride (pages)")
    ap.add_argument("--variants", default=None, help="comma list (default: all reachable)")
    args = ap.parse_args()

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    import kernel as k

    k.MAXP = args.maxp  # read at trace time by the block-table layout
    os.makedirs(args.out_dir, exist_ok=True)
    dev = "cuda"
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    fp8 = torch.float8_e4m3fn

    def dyn(t, d):
        return from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=d)

    dq = torch.zeros(16, HQ, HDIM, dtype=fp8, device=dev)
    dkv = torch.zeros(2, HKV, PAGE, 2 * HDIM, dtype=fp8, device=dev)
    dbt = torch.zeros(1, args.maxp, dtype=torch.int32, device=dev)
    do = torch.zeros(16, HQ, HDIM, dtype=torch.bfloat16, device=dev)
    plan = torch.zeros(1, k.PLAN_F, dtype=torch.int32, device=dev)
    bins = torch.zeros(nsm + 2, dtype=torch.int32, device=dev)
    po = torch.zeros(1, HDIM, k.MROW, dtype=torch.float32, device=dev)
    pml = torch.zeros(1, 2, k.MROW, dtype=torch.float32, device=dev)
    mrg = torch.zeros(1, k.MRG_F, dtype=torch.int32, device=dev)
    mbin = torch.zeros(nsm + 2, dtype=torch.int32, device=dev)
    cnt = torch.zeros(64, dtype=torch.int32, device=dev)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    variants = (
        [int(v) for v in args.variants.split(",")] if args.variants else reachable_variants(k.NOPS)
    )
    t0 = time.time()
    for v in variants:
        mode = (v % k.NOPS) // 10
        grid = nsm if mode == 0 else (nsm // 2) * 2
        fn = cute.compile(
            k._OPS[v], dyn(dq, 2), dyn(dkv, 3), dyn(dbt, 1), dyn(do, 2), dyn(plan, 1),
            dyn(bins, 0), dyn(po, 2), dyn(pml, 2), dyn(mrg, 1), dyn(mbin, 0),
            cutlass.Int64(cnt.data_ptr()), cutlass.Float32(0.0625), cutlass.Float32(1.0),
            cutlass.Int32(1), cutlass.Int32(1), grid, stream,
        )
        fn.export_to_c(args.out_dir, f"kf_sm{nsm}_v{v}", function_prefix=f"q36k_kf_sm{nsm}_v{v}")

    fmt = dict(hq=HQ, hkv=HKV, hd=HDIM, page=PAGE, maxp=args.maxp, plan_f=k.PLAN_F,
               mrg_f=k.MRG_F, mrow=k.MROW)
    names = {v: f"q36k_kf_sm{nsm}_v{v}" for v in variants}
    inc = ["// Generated by python/cutedsl/attn/kf_prefill/export.py -- do not edit."]
    inc += [f'#include "kf_sm{nsm}_v{v}.h"' for v in variants]
    for v in variants:
        inc.append(LAUNCH_TEMPLATE.format(p=names[v], **fmt))
    inc.append(f"static const KfVariant kKfVariants_sm{nsm}[] = {{")
    inc += [f"    {{{v}, {names[v]}_load, {names[v]}_launch}}," for v in variants]
    inc.append("};")
    # KfSet: nsm, maxp, nslot_cap, mrow, plan_f, mrg_f, forms (csrc/attn/attn_kf.cpp)
    inc.append(f"static const KfSet kKfSet_sm{nsm} = {{{nsm}, {args.maxp}, {k.NSLOT_CAP}, {k.MROW}, {k.PLAN_F}, "
               f"{k.MRG_F}, kKfVariants_sm{nsm}, {len(variants)}}};")
    with open(os.path.join(args.out_dir, "kf_dispatch.inc"), "w") as f:
        f.write("\n".join(inc) + "\n")
    print(f"exported {len(variants)} KF prefill forms (nsm {nsm}, maxp {args.maxp}) "
          f"in {time.time() - t0:.1f}s to {args.out_dir}")


if __name__ == "__main__":
    main()
