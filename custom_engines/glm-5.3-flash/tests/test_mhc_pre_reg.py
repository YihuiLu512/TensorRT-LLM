"""mhc_pre_apply: the register-resident kernel (default) vs the original (GLM_HC_PRE_REG=0), bitwise
on post / comb / x / xq / xs, at prefill token counts; --time: both kernels' times.
The original runs in a child process (the switch is read once per process).
Usage: test_mhc_pre_reg.py [--T 257,2050,8198] [--time]"""
import argparse
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ops import P, S, ops  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--T", default="257,300,2050,8191,8198")
ap.add_argument("--time", action="store_true")
ap.add_argument("--dump", default="")
a = ap.parse_args()
dev = "cuda"
H, hc = 4096, 4
mix = (2 + hc) * hc
args = (1e-5, 1e-6, 20, 2.0, 1e-5)  # rms_eps, hc_eps, iters, post_mult, norm_eps


def run(T, timing):
    g = torch.Generator(device=dev).manual_seed(T)
    streams = (torch.randn(T, hc, H, device=dev, generator=g) * 0.5).to(torch.bfloat16)
    mixes = torch.randn(T, mix, device=dev, generator=g) * 3
    base = torch.randn(mix, device=dev, generator=g) * 0.1
    scale = torch.rand(3, device=dev, generator=g) + 0.5
    nw = (torch.rand(H, device=dev, generator=g) + 0.5).to(torch.bfloat16)
    post = torch.empty(T, hc, device=dev)
    comb = torch.empty(T, hc, hc, device=dev)
    x = torch.empty(T, H, device=dev, dtype=torch.bfloat16)
    xq = torch.empty(T, H, device=dev, dtype=torch.float8_e4m3fn)
    xs = torch.empty(T, H // 128, device=dev)
    rs = torch.empty(T, device=dev)

    def go():
        ops.mhc_pre_apply(P(post), P(comb), P(x), P(streams), P(mixes), P(base), P(scale), P(nw), T, H, hc,
                          *args, S(), xq=P(xq), xs=P(xs), rs=P(rs))
    go()
    torch.cuda.synchronize()
    us = 0.0
    if timing:
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(20):
            go()
        e1.record()
        torch.cuda.synchronize()
        us = e0.elapsed_time(e1) / 20 * 1e3
    return {"post": post.cpu(), "comb": comb.cpu(), "x": x.cpu(), "xq": xq.view(torch.uint8).cpu(),
            "xs": xs.cpu()}, us


Ts = [int(t) for t in a.T.split(",")]
if a.dump:
    torch.save({T: run(T, a.time) for T in Ts}, a.dump)
    sys.exit(0)
ref_file = "/tmp/test_mhc_pre_reg_ref_%d.pt" % os.getpid()
env = dict(os.environ, GLM_HC_PRE_REG="0")
os.environ["GLM_HC_PRE_REG"] = "1"  # (this process: the new kernel at every T)
subprocess.check_call([sys.executable, __file__, "--T", a.T, "--dump", ref_file] + (["--time"] if a.time else []),
                      env=env)
ref = torch.load(ref_file)
os.unlink(ref_file)
ok_all = True
for T in Ts:
    new, us = run(T, a.time)
    old, us_old = ref[T]
    same = {k: torch.equal(new[k], old[k]) for k in new}
    ok = all(same.values())
    ok_all &= ok
    t = f" time {us_old:.1f} -> {us:.1f} us" if a.time else ""
    print(f"{'OK ' if ok else 'BAD'} T={T}: bitwise {same}{t}")
print("ALL OK" if ok_all else "FAILURES")
