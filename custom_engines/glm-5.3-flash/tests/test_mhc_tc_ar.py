"""The fused all-reduce of the tensor-core cluster boundary (4 GPUs, csrc/mhc_ar_test.cpp: calls alternating
partial sums and MoE combines, standalone all-reduces in between sharing the buffer rotation) against the
per-token cluster kernel (a subprocess with GLM_MHC_TC_MAX_T=0 GLM_MHC_TILE_MIN_T=65): the first call's
post-mapped streams and every standalone all-reduce bitwise, everything else within bf16 tolerance (later calls
see comb / post that differ in the last bits). Usage: test_mhc_tc_ar.py [T,...] [calls]"""
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H, hc = 4096, 4


def run(T, calls, env_extra):
    code = ("import os, sys; sys.path.insert(0, os.path.join(os.environ.get('GLM5_PKG_DIR', '%s/python'), "
            "'glm5_serve')); import _glm5; sys.stdout.buffer.write(_glm5.ops.mhc_ar_test(4, %d, %d, 1234))"
            % (ROOT, T, calls))
    env = dict(os.environ, **env_extra)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, check=True).stdout


def split(buf, T, calls):
    sizes = [("streams", T * hc * H * 2, np.uint16), ("x", T * H * 2, np.uint16), ("xq", T * H, np.uint8),
             ("xs", T * (H // 128) * 4, np.float32), ("post", T * hc * 4, np.float32),
             ("comb", T * hc * hc * 4, np.float32), ("ar", T * H * 2, np.uint16), ("moe", T * H * 2, np.uint16)]
    per = sum(s for _, s, _ in sizes)
    assert len(buf) == 4 * calls * per, (len(buf), per)
    out = []
    for i in range(4 * calls):
        o, d = i * per, {}
        for name, s, dt in sizes:
            d[name] = np.frombuffer(buf[o:o + s], dtype=dt)
            o += s
        out.append(d)
    return out


def bf(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


Ts = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [13, 16, 24, 25, 28, 32, 40, 49, 63, 64]
calls = int(sys.argv[2]) if len(sys.argv) > 2 else 8
ok = True
for T in Ts:
    a = split(run(T, calls, dict(x.split("=") for x in os.environ.get("TC_ENV", "").split(",") if x)), T, calls)
    b = split(run(T, calls, {"GLM_MHC_TC_MAX_T": "0", "GLM_MHC_TILE_MIN_T": "65"}), T, calls)
    bit_ok = True
    first, later = {}, {}
    for i, (da, db) in enumerate(zip(a, b)):
        c = i % calls
        for name in ("ar", "moe"):
            bit_ok &= np.array_equal(da[name], db[name])
        if c == 0:
            bit_ok &= np.array_equal(da["streams"], db["streams"])
        worst = first if c == 0 else later
        for name in ("streams", "x"):
            fa, fb = bf(da[name]), bf(db[name])
            rel = np.linalg.norm(fa - fb) / (np.linalg.norm(fb) + 1e-12)
            worst[name] = max(worst.get(name, 0.0), rel)
        for name in ("post", "comb", "xs"):
            rel = np.abs(da[name] - db[name]).max() / (np.abs(db[name]).max() + 1e-12)
            worst[name] = max(worst.get(name, 0.0), rel)
        worst["xq_mismatch"] = max(worst.get("xq_mismatch", 0.0), float(np.mean(da["xq"] != db["xq"])))
    # the first call sees identical inputs: mixes differ only in their fp32 summation order; later calls
    # see streams / comb / post that differ in the last bits (the differences propagate)
    good = bit_ok and first["x"] < 1e-2 and first["post"] < 1e-5 and first["comb"] < 1e-5 and \
        first["xs"] < 1e-2 and first["xq_mismatch"] < 0.02 and later["streams"] < 1e-2 and later["x"] < 1e-2 and \
        later["post"] < 5e-3 and later["comb"] < 5e-3
    ok &= good
    print(f"{'OK ' if good else 'BAD'} T={T}: bitwise (first streams, standalone ARs) {bit_ok}; first call: "
          + ", ".join(f"{k} {v:.2e}" for k, v in first.items()) + "; later calls: "
          + ", ".join(f"{k} {v:.2e}" for k, v in later.items()))
print("ALL OK" if ok else "FAILURES")
