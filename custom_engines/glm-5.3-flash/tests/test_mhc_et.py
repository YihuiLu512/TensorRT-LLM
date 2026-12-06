"""The early-triggering MoE-side boundary instances (c1r12pk kEt 1 / 2 / 3: GLM_PK_ET / GLM_PK_ET_MLA) on 4 GPUs:
csrc/mhc_ar_test.cpp with GLM_MHC_ET_TEST=<mode> (k::mhc_set_et around every MoE-combine call) against the same run
with mode 0, with the deferred Sinkhorn (GLM_MHC_SK_TEST=1: the boundary's kMoe form) and pair-position / token-major
MoE outputs (GLM_MHC_TM_TEST=0 / 1: the kMp / kTm instances): every rank's bytes after every call identical (kEt moves
only griddepcontrol.launch_dependents), and the kEt instances taken (stderr "ET_USED n of N", n > 0).
Usage: test_mhc_et.py [T,...] [calls]"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(T, calls, env_extra):
    code = ("import os, sys; sys.path.insert(0, os.path.join(os.environ.get('GLM5_PKG_DIR', '%s/python'), "
            "'glm5_serve')); import _glm5; sys.stdout.buffer.write(_glm5.ops.mhc_ar_test(4, %d, %d, 1234))"
            % (ROOT, T, calls))
    env = dict(os.environ, **env_extra)
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, check=True)
    m = re.search(rb"ET_USED (\d+) of (\d+)", p.stderr)
    return p.stdout, (int(m.group(1)), int(m.group(2))) if m else None


Ts = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1, 2, 4, 8]
calls = int(sys.argv[2]) if len(sys.argv) > 2 else 8
ok = True
for T in Ts:
    for tm in (0, 1):
        env = {"GLM_MHC_SK_TEST": "1", "GLM_MHC_TM_TEST": str(tm)}
        base, _ = run(T, calls, env)
        for mode in (1, 2, 3):
            out, used = run(T, calls, dict(env, GLM_MHC_ET_TEST=str(mode)))
            same = len(base) > 0 and out == base
            good = same and used is not None and used[0] > 0
            ok &= good
            print(f"{'OK ' if good else 'BAD'} T={T} tm={tm} kEt {mode}: bytes {'identical' if same else 'DIFFER'} "
                  f"({len(out)} B), kEt instances taken {used[0] if used else '?'} of {used[1] if used else '?'} "
                  f"MoE-combine calls", flush=True)
print("ALL OK" if ok else "FAILURES")
