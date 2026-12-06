"""AOT-export the Kernel Factory paged-FP8 prefill attention forms for sm_103a (GB300): export.py with the kernel
adapted to the sm_100-family tensor core (build step; csrc/cubins/cute/export_set.sh runs this instead of export.py for
an sm_103a set). Same arguments, outputs and variant ids as export.py.

kernel.py (the verbatim KF solution, written for Rubin) and export.py are not changed: the sm_107a set stamps hash
them, so Rubin sets stay current and Rubin exports byte-identical. Before any form is traced, adapt() changes the
imported kernel module:
- MMAs. kernel.py builds K=64 FP8 MMAs with cutlass.utils.rubin_helpers (SM107MmaFP8Op, sm_107a only). Here every MMA
  is the sm_100-family K=32 tcgen05 kind::f8f6f4 atom (cutlass.utils.blackwell_helpers -> MmaF8F6F4Op). The MMA loops
  iterate over the K modes of the operand fragments, so each Q*K^T issues 8 MMAs per 128-key tile (head dim 256) and
  each P*V or row-sum UMMA 4 (128 keys), instead of 4 and 2. The TMEM A operand P (4 e4m3 per column) advances
  8 columns per K=32 block: the same TMEM bytes as before.
- The P*V atoms' B-collector hints (FILL / LASTUSE, which keep V in the collector across the residual-P MMAs) exist
  only on Rubin; plain MMAs re-read V from shared memory.
- Forms. Every plan of CTA pairs (modes 1-5) runs the mode 1 form, the multicast one-CTA pipeline (3-stage ring); the
  ids of modes 2-5 get that form (their plans and grids are the same). Mode 2 (4-stage ring of 128-key K|V tiles)
  needs 288 KiB of shared memory, above the 227 KiB per-block limit. The 2-CTA forms (modes 3-5) keep Q in TMEM
  (qtm) and their row-sum UMMA accumulator (tsum) in a second allocation past the 512 TMEM columns of an
  sm_100-family SM (Rubin: 576); without both they compile and are exact here, but measured 1-6% slower than mode 1
  on every launch shape tried on GB300. Row predication (forms 5-9 of a mode: only the rows whose lazy max moved
  replay exp2 and the FP8 packing) measured 3-7% slower than the unconditional replay on every shape on GB300, so
  those ids get the form without it (forms 0-4).
- PTX. The mixed-precision packed add `add.rn.f32x2.f16x2.f32x2` of the register row sum (_acc_f16x2) is not an
  sm_103a instruction; the two fp16 lanes are converted to fp32 (exact) and added with `add.rn.f32x2`, the same result.
"""
import os
import sys

import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@dsl_user_op
def _acc_f16x2(acc: Int64, h: Int32, *, loc=None, ip=None) -> Int64:
    """kernel._acc_f16x2 on sm_103a: promote two fp16 probabilities and accumulate them into fp32x2."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(acc).ir_value(loc=loc, ip=ip), Int32(h).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 hl, hh;\n\t"
            ".reg .f32 fl, fh;\n\t"
            ".reg .b64 u;\n\t"
            "mov.b32 {hl, hh}, $2;\n\t"
            "cvt.f32.f16 fl, hl;\n\t"
            "cvt.f32.f16 fh, hh;\n\t"
            "mov.b64 u, {fl, fh};\n\t"
            "add.rn.f32x2 $0, u, $1; }",
            "=l,l,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


def _make_trivial_tiled_mma(a_dtype, b_dtype, a_leading_mode, b_leading_mode, acc_dtype, cta_group, mma_tiler,
                            a_source=None, a_collector_op=None, b_collector_op=None):
    """rubin_helpers.make_trivial_tiled_mma for sm_103a: the K=32 atom; the collector ops are dropped."""
    return sm100_utils.make_trivial_tiled_mma(
        a_dtype, b_dtype, a_leading_mode, b_leading_mode, acc_dtype, cta_group, tuple(mma_tiler[:2]),
        tcgen05.OperandSource.SMEM if a_source is None else a_source)


class _Sm100MmaHelpers:
    make_trivial_tiled_mma = staticmethod(_make_trivial_tiled_mma)


def adapt(k):
    """Adapt the kernel module `k` (kernel.py, imported, nothing traced yet) to sm_103a; see the module docstring."""
    if getattr(k, "_SM103", False):
        return
    k.rubin_utils = _Sm100MmaHelpers
    k._acc_f16x2 = _acc_f16x2
    ops = k._OPS

    def form(v):  # the id's form: mode 0 (flat plans) or 1 (pairs), without row predication (forms 5-9 = 0-4 + it)
        mode, f = divmod(v % k.NOPS, 10)
        return v - 10 * (mode - min(mode, 1)) - 5 * (f // 5)

    k._OPS = [ops[form(v)] for v in range(len(ops))]
    k._SM103 = True


if __name__ == "__main__":
    import torch

    cc = torch.cuda.get_device_capability()
    if cc != (10, 3):
        sys.exit(f"export_sm103: the visible GPU is sm_{cc[0]}{cc[1]}, not sm_103")
    import kernel
    import export

    adapt(kernel)
    export.main()
