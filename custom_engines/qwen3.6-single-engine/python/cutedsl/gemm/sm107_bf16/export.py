"""AOT-export the CuTe DSL BF16 dense GEMM tactics q36k dispatches (crate::gemm::bf16, crate::cute::bf16).

The kernel is CUTLASS v4.8.0's PersistentDenseGemmKernel (the SM100 tcgen05 persistent dense GEMM example, which runs
unchanged on SM107), vendored in dense_gemm_persistent.py with a pointer entry point, programmatic dependent launch,
in-cluster split-K and an A/B stage cap ("q36k:" there). Compile-time arguments: bf16 A / B / C, fp32 accumulation,
both operands K-major, TMA store, swizzle_size 1, max_active_clusters from the build GPU. A tactic is (mma_tiler_mn,
cluster_shape_mn, use_2cta_instrs, swap_ab, raster order, split_k, max A/B stages); swap_ab = the weight is kernel
operand A (tokens are kernel N, C is written column-major); split_k > 1 = the K tiles of every output tile split over
split_k CTAs of one (cluster_m, cluster_n, split_k) cluster, the fp32 partials summed in distributed shared memory
before the bf16 rounding; max A/B stages 0 = as many as fit. m, n, k and the leading dimensions of X and Y are runtime
arguments.

TACTICS: the tactics crate::gemm::bf16 dispatches the engine's BF16 GEMMs (lm_head, in_proj_ba, mtp.fc, MoE router
logits) to, per (n, k, m), on a 208-SM GR100: for lm_head the fastest (or within a few % of the fastest) of a sweep of
168 candidates (1-CTA tile_m 64 / 128, 2-CTA tile_m 128 / 256, tile_n 32-256, clusters up to 4, both swap_ab and
raster orders) and, above 128 rows, of tile_n 128-256 in steps of 32; for in_proj_ba, mtp.fc and the router a set
within 3% of the fastest of ~400 candidates at 32-16384 rows (also split_k 2-8, tile_n 48 / 80 / 96 / 160 / 192 for
whole waves of clusters on 208 SMs, an 8-stage cap; runs/bf16-tune of the cubin-port experiment).

Every tactic is exported twice from the same kernel: launched with programmatic dependent launch (``bf16_sm<N>_t<i>``)
and without it (``bf16_sm<N>_n<i>``, used while q36k::pdl_enabled() is off, Q36K_PDL=0).

Writes into --out-dir (N = the SM count of the visible GPU, which sizes the persistent grids):
  bf16_smN_{t,n}<i>.h / .o  CuTe DSL C export (cubin + host launcher), function prefix q36k_bf16_smN_{t,n}<i>
  bf16_tactics.json         the tactic table: per tactic its name, tuple and the two export names
Needs a GPU (compiles for, and sizes persistent grids by, the visible device) and the CuTe DSL (dev image).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# (tile_m, tile_n, cluster_m, cluster_n, use_2cta_instrs, swap_ab, raster, split_k, max A/B stages)
TACTICS = [
    # lm_head
    (128, 32, 2, 1, False, True, "m", 1, 0),
    (128, 128, 2, 2, True, False, "n", 1, 0),
    (256, 160, 4, 1, True, True, "n", 1, 0),
    (256, 192, 4, 1, True, True, "n", 1, 0),
    (256, 224, 4, 1, True, True, "n", 1, 0),
    (256, 256, 4, 1, True, True, "n", 1, 0),
    # in_proj_ba, the router, mtp.fc
    (64, 32, 1, 1, False, True, "m", 3, 8),
    (128, 64, 2, 1, True, False, "m", 1, 8),
    (128, 64, 1, 1, False, False, "m", 1, 0),
    (128, 48, 2, 1, True, False, "m", 2, 8),
    (128, 96, 2, 1, True, False, "m", 2, 8),
    (128, 96, 2, 1, True, False, "m", 1, 8),
    (256, 96, 2, 1, True, False, "m", 1, 8),
    (256, 160, 2, 1, True, False, "n", 1, 0),
    (256, 256, 2, 1, True, False, "n", 1, 0),
    (128, 256, 2, 1, True, False, "n", 1, 0),
]

VARIANTS = (("t", True), ("n", False))  # (export name letter, use_pdl)


def tactic_name(t):
    tm, tn, cm, cn, two, swap, raster, sk, st = t
    return (f"cutedsl_sm107_bf16_t{tm}x{tn}_c{cm}x{cn}_{2 if two else 1}cta_swap{int(swap)}_r{raster}"
            + (f"_k{sk}" if sk > 1 else "") + (f"_s{st}" if st else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import torch
    from cutlass.cute.runtime import make_ptr

    from sm107_bf16.dense_gemm_persistent import PersistentDenseGemmKernel as Kernel

    os.makedirs(args.out_dir, exist_ok=True)
    nsm = torch.cuda.get_device_properties("cuda").multi_processor_count
    hw = cutlass.utils.HardwareInfo()
    ptr = lambda: make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)  # noqa: E731
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    dim = cutlass.Int64(8)  # m, n, k, ldx, ldy: runtime
    t0 = time.time()
    table = []
    for i, t in enumerate(TACTICS):
        tm, tn, cm, cn, two, swap, raster, sk, st = t
        mac = hw.get_max_active_clusters(cm * cn * sk)
        names = {}
        for letter, use_pdl in VARIANTS:
            kernel = Kernel(cutlass.Float32, two, (tm, tn), (cm, cn), True, 1, raster, q36k_use_pdl=use_pdl,
                            q36k_weight="a" if swap else "b", q36k_split_k=sk, q36k_max_ab_stages=st)
            fn = cute.compile(kernel.wrapper_ptrs, dim, dim, dim, dim, dim, ptr(), ptr(), ptr(), mac, stream, swap)
            v = f"bf16_sm{nsm}_{letter}{i}"
            fn.export_to_c(args.out_dir, v, function_prefix=f"q36k_{v}")
            names[letter] = v
        table.append({"tactic": i, "name": tactic_name(t), "tile_m": tm, "tile_n": tn, "cluster_m": cm,
                      "cluster_n": cn, "two_cta": two, "swap": swap, "raster": raster, "split_k": sk,
                      "max_ab_stages": st, "t": names["t"], "n": names["n"]})
    with open(os.path.join(args.out_dir, "bf16_tactics.json"), "w") as f:
        json.dump({"nsm": nsm, "tactics": table}, f, indent=1)
    print(f"exported {len(TACTICS)} BF16 GEMM tactics x {len(VARIANTS)} launch variants (nsm {nsm}) in "
          f"{time.time() - t0:.1f}s to {args.out_dir}")


if __name__ == "__main__":
    main()
