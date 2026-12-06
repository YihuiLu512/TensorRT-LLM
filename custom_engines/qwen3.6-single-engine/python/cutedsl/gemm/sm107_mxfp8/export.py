"""AOT-export the SM107 CuTe DSL MXFP8 dense GEMM tactics q36k dispatches (build step of csrc/gemm).

The kernel is FlashInfer v0.7.2.post1's Sm107BlockScaledPersistentDenseGemmKernel (what
``mm_mxfp8(backend="cute-dsl")`` runs on Rubin), vendored here with one q36k change: the weight operand is
read in trtllm-gen ``shuffle_matrix_a`` row order through a permuted TMA layout, so it shares q36k's prepared
weights with the trtllm-gen kernels (see dense_blockscaled_gemm_sm107.py, "q36k:"). Compile-time arguments
mirror FlashInfer's ``_cute_dsl_gemm_mxfp8_sm107_runner``: sf_vec_size 32, MMA instruction
(inst_m, tile_n, 64), MMA tiler (tile_m, tile_n, 128), e4m3 A/B, e8m0 scales, bf16 C, both operands
K-major, alpha = 1 (device scalar), prefetch off, max_active_clusters from the build GPU. A tactic is
(mma_tiler_mn, cluster_shape_mn, swap_ab, mma_inst_shape_m) as in FlashInfer; swap_ab = the weight is kernel
operand A (tokens are kernel N). m, n, k are runtime arguments.

TACTICS: the union of the 2 fastest SM107 tactics per (op, M) of the exact-M sweep over every tactic FlashInfer
enumerates (cluster size <= 4) for the model's dense MXFP8 GEMMs (in_proj_qkvz, out_proj/o_proj, qkv_proj,
shared gate_up / down at M 160-640, 2048, 4096, 8192; draft lm_head at M 64-256) on w2u1g-lc-0144, 216 SMs
($E/runs/kernel-upgrade/gemm/README.md, sweep-0144.json). The startup autotuner picks among them and the
trtllm-gen kernels per (N, K, M bucket).

Every tactic is exported twice from the same kernel: launched with programmatic dependent launch (``mx107_t<i>``)
and without it (``mx107_n<i>``, used while q36k_pdl_enabled() is off, Q36K_PDL=0).

Writes into --out-dir (N = the SM count of the visible GPU, which sizes the persistent grids; names carry it so that
libq36k can embed the sets of several SM counts, csrc/CMakeLists.txt q36k_cute_export):
  mx107_smN_{t,n}<i>.h / .o  CuTe DSL C export (cubin + host launcher), function prefix q36k_mx107_smN_{t,n}<i>
  mx107_dispatch.inc         per-tactic module load / launch, the tactic table and the set kMx107Set_smN
Needs a GPU (compiles for, and sizes persistent grids by, the visible device) and the CuTe DSL (dev image).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TACTICS = [
    ((128, 64), (1, 1), False, 128),
    ((128, 64), (1, 1), True, 128),
    ((128, 64), (2, 1), True, 128),
    ((128, 128), (1, 1), False, 128),
    ((128, 128), (1, 1), True, 128),
    ((128, 128), (1, 2), False, 128),
    ((128, 128), (2, 1), True, 128),
    ((128, 192), (1, 1), False, 128),
    ((128, 192), (1, 1), True, 128),
    ((128, 192), (2, 1), True, 128),
    ((128, 256), (1, 1), False, 128),
    ((256, 64), (2, 1), False, 256),
    ((256, 64), (2, 1), True, 256),
    ((256, 64), (2, 2), False, 256),
    ((256, 64), (2, 2), True, 256),
    ((256, 64), (4, 1), True, 256),
    ((256, 128), (2, 1), False, 256),
    ((256, 128), (2, 1), True, 256),
    ((256, 128), (2, 2), False, 256),
    ((256, 192), (2, 1), False, 256),
    ((256, 192), (2, 1), True, 256),
    ((256, 192), (2, 2), False, 256),
    ((256, 192), (2, 2), True, 256),
    ((256, 256), (2, 1), False, 256),
    ((256, 256), (2, 1), True, 256),
    ((256, 256), (2, 2), False, 256),
    ((256, 256), (2, 2), True, 256),
    ((256, 256), (4, 1), False, 256),
    ((512, 64), (4, 1), True, 256),
    ((512, 192), (2, 1), False, 256),
    ((512, 192), (2, 1), True, 256),
]

LAUNCH_TEMPLATE = """
static q36k_{v}_Kernel_Module_t g_{v}_mod;
static void {v}_load() {{ q36k_{v}_Kernel_Module_Load(&g_{v}_mod); }}
static int32_t {v}_launch(Mx107Args const& a) {{
  q36k_{v}_Tensor_alpha_tensor_t alpha = {{a.alpha}};
  return cute_dsl_q36k_{v}_wrapper(&g_{v}_mod, a.m, a.n, a.k, a.sf_m, a.sf_n, a.sf_k, a.a, a.b, a.a_sf, a.b_sf, a.c,
                                   &alpha, 0, a.stream);
}}
"""
VARIANTS = (("t", True), ("n", False))  # (export name letter, use_pdl)


def tactic_name(t):
    (tm, tn), (cm, cn), swap, inst_m = t
    return f"cutedsl_sm107_mxfp8_t{tm}x{tn}_c{cm}x{cn}_swap{int(swap)}_i{inst_m}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import torch
    from cutlass.cute.runtime import from_dlpack, make_ptr

    from sm107_mxfp8.dense_blockscaled_gemm_sm107 import Sm107BlockScaledPersistentDenseGemmKernel as Kernel

    os.makedirs(args.out_dir, exist_ok=True)
    nsm = torch.cuda.get_device_properties("cuda").multi_processor_count
    hw = cutlass.utils.HardwareInfo()
    e4, sf, bf16 = cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU, cutlass.BFloat16
    ptr = lambda dt: make_ptr(dt, 16, cute.AddressSpace.gmem, assumed_align=16)  # noqa: E731
    alpha = from_dlpack(torch.ones(1, dtype=torch.float32, device="cuda"), assumed_align=4)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    dim = cutlass.Int64(1)  # m, n, k, sf_m, sf_n, sf_k: runtime
    t0 = time.time()
    for i, t in enumerate(TACTICS):
        (tm, tn), cluster, swap, inst_m = t
        mac = hw.get_max_active_clusters(cluster[0] * cluster[1])
        for letter, use_pdl in VARIANTS:
            kernel = Kernel(32, (inst_m, tn, 64), (tm, tn, 128), cluster, q36k_shuffled_weight="a" if swap else "b",
                            q36k_use_pdl=use_pdl)
            fn = cute.compile(kernel.wrapper_ptrs, dim, dim, dim, dim, dim, dim, 1, ptr(e4), ptr(e4), ptr(sf),
                              ptr(sf), ptr(bf16), alpha, cutlass.Int64(0), mac, stream, swap)
            v = f"mx107_sm{nsm}_{letter}{i}"
            fn.export_to_c(args.out_dir, v, function_prefix=f"q36k_{v}")

    p = f"mx107_sm{nsm}"
    names = [f"{p}_{letter}{i}" for i in range(len(TACTICS)) for letter, _ in VARIANTS]
    inc = ["// Generated by python/cutedsl/gemm/sm107_mxfp8/export.py -- do not edit."]
    inc += [f'#include "{v}.h"' for v in names]
    inc += [LAUNCH_TEMPLATE.format(v=v) for v in names]
    inc.append(f"static const Mx107Tactic kMx107Tactics_sm{nsm}[] = {{")
    inc += [f'    {{"{tactic_name(t)}", {"true" if t[2] else "false"}, {p}_t{i}_load, {p}_t{i}_launch, {p}_n{i}_load, '
            f'{p}_n{i}_launch}},'
            for i, t in enumerate(TACTICS)]
    inc.append("};")
    inc.append(f"static const Mx107Set kMx107Set_sm{nsm} = {{{nsm}, kMx107Tactics_sm{nsm}, {len(TACTICS)}}};")
    with open(os.path.join(args.out_dir, "mx107_dispatch.inc"), "w") as f:
        f.write("\n".join(inc) + "\n")
    print(f"exported {len(TACTICS)} SM107 MXFP8 GEMM tactics x {len(VARIANTS)} launch variants (nsm {nsm}) in "
          f"{time.time() - t0:.1f}s to {args.out_dir}")


if __name__ == "__main__":
    main()
