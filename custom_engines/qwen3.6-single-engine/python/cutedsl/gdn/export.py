"""AOT-export the Blackwell chunked GDN prefill kernel (FlashInfer, V-split patch) to C (build step of csrc/gdn).

fi_chunked/ holds gdn_chunked_vs.py and gdn_sched_vs.py from CentML vLLM d48687fdee
(vllm/third_party/flashinfer_gdn_vsplit/): FlashInfer 0.6.18.post1's flashinfer/gdn_kernels/blackwell/
gated_delta_net_chunked.py and gated_delta_net_tile_scheduler.py (BSD-3-Clause, NVIDIA) plus a `v_split` option
(work item = (sequence, v head, DV / v_split value rows); v_split=1 is the stock kernel, v_split=2 is bitwise
identical to it). Local patches (`q36k:` in gdn_chunked_vs.py): in-kernel checkpoints go through a slot
indirection (cu_checkpoints[cu_checkpoints[b] + i], skipped if negative) and to the CTA's V slice; `cu_seqlens`
holds the start rows then the end rows of the sequences (2B entries, ranges may overlap) and `s_indices` the
initial-state slots (of s_in) then the final-state slots (of s_out, negative = not stored). The kernel
configuration mirrors vLLM's vllm/third_party/flashinfer_gdn_vsplit/adapter.py (itself FlashInfer's gdn_prefill.py
`chunk_gated_delta_rule_sm100`) for the model's shapes: bf16 q/k/v/o, fp32 gate (decay factor exp(g)) and beta,
bf16 state pools addressed through state indices,
persistent schedule over the device's SMs; in addition in-kernel checkpoints every checkpoint_every_n_tokens
(runtime; q36k passes 128 with sequences front-padded to their 128-phase) into a bf16 checkpoint pool.
Compute group 1 runs as two warpgroups (cg1_warpgroups=2, the q36k cg1 split: 16 warps per CTA), and v_split 2
uses vLLM's opt-in cg0_split (the two V-slice CTAs of a head form a 2-CTA cluster and split the A-inverse / W_qkv
work of the pairs; c1_reorder stays off). Both are bitwise identical to the stock kernel (runs/chunk-cg1).
At v_split 2 the CG1 warps write O themselves (o_store="cg1": 16-byte st.global from the SMEM stage while the next
chunk's QKV GEMM runs, no epilogue-warp TMA store; same bytes). v_split 1 keeps the TMA store: there o_store="cg1"
made some multi-sequence calls 2-9% slower (CG0 has no cg0_split and is the critical path; runs/kf-exp, gdn.md).
On SM107 the Rubin subclass from FlashInfer #6507 (fi_chunked/gdn_chunked_vs_sm107.py) is exported; set
Q36K_GDN_FI_KERNEL=sm100 to export the base class instead (A/B; outputs are bitwise identical).

Writes into --out-dir, for v_split in (1, 2) (N = the SM count of the visible GPU, which sizes the persistent schedule;
names carry it so that libq36k can embed the sets of several SM counts, csrc/CMakeLists.txt q36k_cute_export):
  gdn_fi<v>_smN_kernel.h / .o   CuTe DSL C export (cubin + host launcher), function prefix q36k_gdn_fi<v>_smN
  gdn_fi.inc                    includes + Q36K_GDN_FI_SET(N, tensormap workspace bytes) (csrc/gdn/gdn_fi.cpp)
Needs a GPU (compiles for the visible device) and the CuTe DSL (dev image).
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HK, HV, D = 16, 32, 128
V_SPLITS = (1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from fi_chunked.gdn_chunked_vs import GatedDeltaNetChunkedKernel
    from fi_chunked.gdn_chunked_vs_sm107 import RubinGatedDeltaNetChunkedKernel

    os.makedirs(args.out_dir, exist_ok=True)
    dev = "cuda"
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    # FlashInfer #6507: the Rubin subclass on SM107 (Q36K_GDN_FI_KERNEL=sm100 forces the Blackwell class, for A/B)
    cc = torch.cuda.get_device_capability(dev)
    variant = os.environ.get("Q36K_GDN_FI_KERNEL") or ("sm107" if cc == (10, 7) else "sm100")
    if variant == "sm107" and cc != (10, 7):
        sys.exit(f"gdn export: Q36K_GDN_FI_KERNEL=sm107 needs an SM107 GPU (this one is CC {cc[0]}.{cc[1]})")
    kernel_cls = {"sm100": GatedDeltaNetChunkedKernel, "sm107": RubinGatedDeltaNetChunkedKernel}[variant]
    bf = torch.bfloat16
    T, N = 256, 3
    q = torch.zeros(T, HK, D, dtype=bf, device=dev)
    k = torch.zeros(T, HK, D, dtype=bf, device=dev)
    v = torch.zeros(T, HV, D, dtype=bf, device=dev)
    gate = torch.ones(T, HV, dtype=torch.float32, device=dev)
    beta = torch.zeros(T, HV, dtype=torch.float32, device=dev)
    o = torch.zeros(T, HV, D, dtype=bf, device=dev)
    cu = torch.tensor([0, 128, 128, T], dtype=torch.int32, device=dev)  # starts, then ends
    pool = torch.zeros(N, HV, D, D, dtype=bf, device=dev)
    idx = torch.tensor([1, 2, 1, 2], dtype=torch.int32, device=dev)  # initial-state slots, then final-state slots
    # persistent schedule: per-CTA tensormaps, size depends on the SM count only (same for every v_split)
    ws_bytes = GatedDeltaNetChunkedKernel.get_workspace_size(nsm, 2, HK, HV, True)
    ws = torch.zeros(ws_bytes, dtype=torch.int8, device=dev)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def tok_dyn(t):
        c = from_dlpack(t, assumed_align=16)
        c.mark_compact_shape_dynamic(mode=0, stride_order=tuple(range(t.dim())), divisibility=1)
        return c

    t0 = time.time()
    for vs in V_SPLITS:
        dv = D // vs
        gdn = kernel_cls(
            io_dtype=cutlass.BFloat16, inverse_dtype=cutlass.BFloat16, acc_dtype=cutlass.Float32,
            state_dtype=cutlass.BFloat16, mma_tiler_qk=(64, 64, 128), mma_tiler_qs=(dv, 64, 128),
            mma_tiler_qkv=(dv, 64, 64), mma_tiler_kv=(dv, 128, 64), max_active_clusters=nsm, num_sm=nsm,
            is_GQA=False, use_initial_state=True, store_final_state=True, enable_checkpoints=True,
            is_persistent=True, v_split=vs, cg0_split=vs == 2, c1_reorder=False, cg1_warpgroups=2,
            o_store="cg1" if vs == 2 else "tma")
        s_in = from_dlpack(pool, assumed_align=16)
        s_in.mark_layout_dynamic()
        s_out = from_dlpack(pool, assumed_align=16)
        s_out.mark_layout_dynamic()
        s_idx = from_dlpack(idx, assumed_align=4).mark_layout_dynamic()
        s_ck = from_dlpack(pool, assumed_align=16)
        s_ck.mark_layout_dynamic()
        ck_idx = from_dlpack(cu, assumed_align=4).mark_layout_dynamic()
        fn = cute.compile(
            gdn, tok_dyn(q), tok_dyn(k), tok_dyn(v), tok_dyn(gate), tok_dyn(beta), tok_dyn(o),
            from_dlpack(cu, assumed_align=4).mark_layout_dynamic(), s_in, s_out, s_idx, s_ck, ck_idx,
            cutlass.Int32(128), cutlass.Float32(1.0), from_dlpack(ws, assumed_align=16), stream,
            options="--opt-level 3")
        fn.export_to_c(args.out_dir, f"gdn_fi{vs}_sm{nsm}_kernel", function_prefix=f"q36k_gdn_fi{vs}_sm{nsm}")

    inc = ["// Generated by python/cutedsl/gdn/export.py -- do not edit."]
    inc += [f'#include "gdn_fi{vs}_sm{nsm}_kernel.h"' for vs in V_SPLITS]
    inc.append(f"Q36K_GDN_FI_SET({nsm}, {ws_bytes})")
    with open(os.path.join(args.out_dir, "gdn_fi.inc"), "w") as f:
        f.write("\n".join(inc) + "\n")
    print(f"exported the chunked GDN kernel ({kernel_cls.__name__}), v_split {V_SPLITS} (nsm {nsm}, ws {ws_bytes} B) "
          f"in {time.time() - t0:.1f}s to {args.out_dir}")


if __name__ == "__main__":
    main()
