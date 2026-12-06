"""Bitwise test of the MTP layer's producer-pushed exchanges (k::mtp_lamport_norm) on 4 GPUs: ops.mtp_ln_test runs a
sequence of calls -- the column-parallel input projection pushed by gemv_tma + the gathering norm, and the o_proj
pushing per-rank partial sums (gemv_tma, or gemv_stream with prod 1) + the summing norm with the residual add -- with
a plain all-reduce and a fused mHC boundary between some of them (the shared buffer rotation), against the replicated
GEMV + add_rmsnorm and the unpushed GEMV + custom_allreduce + add_rmsnorm (fused 0); every rank's residual, output and
FP8 rows after every call must be the same bytes.
Usage: GLM5_PKG_DIR=<pkg> python tests/test_mtp_ln.py [T list]"""
import os
import sys

sys.path.insert(0, os.path.join(os.environ.get("GLM5_PKG_DIR", ""), "glm5_serve"))
import _glm5  # noqa: E402

Ts = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1, 2, 3, 4, 5, 8, 12, 16, 33, 63]
ok = True
for prod in (0, 1):
    for T in Ts:
        a = _glm5.ops.mtp_ln_test(T, 12, 4321 + T, 0, prod)
        b = _glm5.ops.mtp_ln_test(T, 12, 4321 + T, 1, prod)
        same = a == b
        tag = "gemv_stream" if prod else "gemv_tma"
        if not same:
            n = sum(1 for x, y in zip(a, b) if x != y)
            print(f"T={T} o_proj {tag}: DIFF ({n} of {len(a)} bytes)")
        else:
            print(f"T={T} o_proj {tag}: bitwise ({len(a)} bytes)")
        ok &= same
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
