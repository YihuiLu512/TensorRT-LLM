"""sparse_mla_attn_sel under GPU time-slicing: its output must not depend on another process's kernels.

The selection's mbarriers used to sit in the first 40 bytes of its scratch (SkSmem), which is aliased on the first KV
buffer: the first row tile's bulk copies overwrote them while they were still valid mbarrier objects (no
mbarrier.inval). With a second CUDA context on the GPU (the engine's context then time-sliced out at random points),
mbarrier state landed on those bytes after the tile had -- latent values 0-19 of the first row of every split, in every
CTA of the launch -- and the output came out NaN / huge (the NaN rows seen in serving under a co-runner). The
mbarriers now have their own storage (AttnSmemClW::skmb).

Per case (context x tokens): a reference output without the co-runner, then back-to-back launches for SECS seconds
while a co-runner process spins the same GPU for 300 us every 0.5-2 ms; every launch's selection and output must be
bitwise the reference's. As in serving, each launch waits for its query on the q path's counter, which a kernel on a
second stream raises QWAIT_NS after the launch (mla_qba's place: pdl_late_copy), with the row tiles landed meanwhile.
Every kernel the child launches runs once before the first launch that waits on the counter: under lazy module loading
the first launch of the counter's writer would otherwise load its function while the waiting launch runs, and wait for
it (a test-only deadlock; the engine preloads mla_qba for the same reason). Each case runs in a child process under a
KILL timeout (a hang or CUDA error fails the case, not the runner).
Usage: test_sel_preempt.py [--child ctx T secs | --noise secs]
"""
import os
import random
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = [(4100, 4), (9001, 4), (20001, 4), (12001, 1)]  # (radix select below 16K tokens, float bins above)
SECS = 15
BATCH = 64
QWAIT_NS = 8000


def noise(secs):  # the co-runner: a 300 us spin kernel, then 0.5-2 ms idle on the host
    import torch

    random.seed(1)
    torch.zeros(1, device="cuda")
    cycles = int(300 * 1965)
    t0, n = time.time(), 0
    while time.time() - t0 < secs:
        torch.cuda._sleep(cycles)
        torch.cuda.synchronize()
        n += 1
        time.sleep(random.uniform(0.0005, 0.002))
    print(f"NOISE {n} spins", flush=True)
    return 0


def child(ctx, T, secs):
    import torch

    sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
    from test_ops import P, S  # noqa: E402

    import _glm5  # noqa: E402

    ops = _glm5.ops
    dev = "cuda"
    BLK, LAT, KP, SEL, H = 64, 512, 4, 512, 16
    torch.manual_seed(0)
    MAXCTX = 24576
    MAXP = MAXCTX // KP + 1
    pages = (MAXCTX + BLK - 1) // BLK
    npages = pages + 8
    bt = (torch.randperm(npages - 1, device=dev, dtype=torch.int32)[:pages] + 1).view(1, pages).contiguous()
    lc = (torch.randn(npages * BLK, LAT, device=dev) * 0.5).to(torch.bfloat16)
    q = (torch.randn(4, H, LAT, device=dev) * 0.05).to(torch.bfloat16)
    cnt = torch.zeros(2, device=dev, dtype=torch.int32)
    zero2 = torch.zeros(2, device=dev, dtype=torch.int32)
    ready = torch.tensor([4 * H, 0], device=dev, dtype=torch.int32)  # (the q path done: no wait)
    qd, qs = torch.zeros(4, device=dev, dtype=torch.int32), torch.zeros(4, device=dev, dtype=torch.int32)
    sb = torch.cuda.Stream()  # (the q path's stream: its counter raised QWAIT_NS after each launch)
    evs = [torch.cuda.Event() for _ in range(BATCH)]
    scale = 1.0 / 16
    ts = torch.zeros(4, device=dev, dtype=torch.int32)
    gen = torch.Generator(device=dev)
    gen.manual_seed(ctx * 10 + T)
    pos = torch.tensor([ctx - T + j for j in range(T)], device=dev, dtype=torch.int32)
    sc = (torch.randn(T, MAXP, device=dev, generator=gen).abs() * 3).contiguous()
    outs = torch.empty((BATCH, T, H, LAT), device=dev, dtype=torch.bfloat16)
    sels = torch.empty((BATCH, T, SEL), device=dev, dtype=torch.int32)

    def launch(k):
        cnt.copy_(zero2)
        evs[k].record()
        assert ops.sparse_mla_attn_sel(P(outs[k]), P(q), P(lc), P(sels[k]), P(ts), P(pos), P(bt), pages, T, H, scale,
                                       S(), P(sc), MAXP, MAXP, P(cnt), 4 * H, 1, 0)
        sb.wait_event(evs[k])  # (after the counter's reset; the launch's last CTA zeroes it again)
        ops.pdl_late_copy(P(qd), P(qs), 16, QWAIT_NS, sb.cuda_stream, P(cnt), 4 * H)

    # every kernel once, none of them waiting: the counter's writer, the copies / fills, then a launch with the counter
    # already raised (no lazy load can then happen while a launch waits on the counter)
    outs.fill_(float("nan"))
    sels.fill_(-1)
    cnt.copy_(zero2)
    ops.pdl_late_copy(P(qd), P(qs), 16, 0, S(), 0, 0)
    with torch.cuda.stream(sb):
        ops.pdl_late_copy(P(qd), P(qs), 16, 0, sb.cuda_stream, 0, 0)
    torch.cuda.synchronize()
    cnt.copy_(ready)
    assert ops.sparse_mla_attn_sel(P(outs[0]), P(q), P(lc), P(sels[0]), P(ts), P(pos), P(bt), pages, T, H, scale, S(),
                                   P(sc), MAXP, MAXP, P(cnt), 4 * H, 1, 0)
    torch.cuda.synchronize()
    print(f"ctx={ctx} T={T}: warm-up done (counters {cnt.tolist()})", flush=True)
    outs.fill_(float("nan"))
    sels.fill_(-1)
    launch(0)
    torch.cuda.synchronize()
    out_r, sel_r = outs[0].clone(), sels[0].clone()
    ok = cnt.tolist() == [0, 0] and bool(torch.isfinite(out_r.float()).all())
    for t in range(T):  # (the reference selection: the top 512 of the token's pools)
        n = (int(pos[t]) + 1) // KP
        f = sel_r[t].long()
        v = torch.sort(sc[t, :n], descending=True).values[SEL - 1].item()
        ok &= bool((f >= 0).all() and (f < n).all() and len(set(f.tolist())) == SEL and (sc[t, f] >= v).all())
    print(f"ctx={ctx} T={T}: reference {'ok' if ok else 'BAD'}", flush=True)
    co = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--noise", str(secs + 2)],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(2.0)  # (the co-runner's context up and spinning)
    n_l = n_out = n_sel = n_nf = 0
    t0 = time.time()
    while time.time() - t0 < secs:
        outs.fill_(float("nan"))
        sels.fill_(-1)
        for k in range(BATCH):
            launch(k)
        torch.cuda.synchronize()
        n_l += BATCH
        d_out = (outs != out_r.unsqueeze(0)).reshape(BATCH, -1).any(1)  # (NaN != NaN: a NaN output differs too)
        d_sel = (sels != sel_r.unsqueeze(0)).reshape(BATCH, -1).any(1)
        nf = ~torch.isfinite(outs.float()).reshape(BATCH, -1).all(1)
        n_out += int(d_out.sum())
        n_sel += int(d_sel.sum())
        n_nf += int(nf.sum())
        ok &= cnt.tolist() == [0, 0]
    co.wait(timeout=60)
    co_out = (co.stdout.read() or "").strip().splitlines()
    spins = [x for x in co_out if x.startswith("NOISE")]
    print(f"ctx={ctx} T={T}: {n_l} launches under the co-runner ({spins[0] if spins else 'co-runner: no report'}): "
          f"{n_out} outputs not bitwise the reference ({n_nf} with NaN / inf), {n_sel} selections differ", flush=True)
    ok &= bool(spins) and n_out == 0 and n_sel == 0
    print("CHILD OK" if ok else "CHILD MISMATCH", flush=True)
    return 0 if ok else 1


def main():
    ok = True
    for ctx, T in CASES:
        cmd = [sys.executable, os.path.abspath(__file__), "--child", str(ctx), str(T), str(SECS)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=SECS + 90)
            tail = (r.stdout + r.stderr).strip().splitlines()
            verdict = "OK" if r.returncode == 0 and "CHILD OK" in r.stdout else \
                ("MISMATCH" if "CHILD MISMATCH" in r.stdout else f"ERROR (exit {r.returncode})")
            for line in r.stdout.strip().splitlines():
                print("  " + line)
            if verdict.startswith("ERROR"):
                err = [x for x in tail if "CUDA error" in x or "illegal" in x] or [x for x in tail if "rror" in x]
                print("  " + (err[0] if err else tail[-1] if tail else "(no output)")[:300])
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            for line in out.strip().splitlines():
                print("  " + line)
            verdict = f"HANG (killed after {SECS + 90} s)"
        print(f"ctx={ctx} T={T}: {verdict}", flush=True)
        ok &= verdict == "OK"
    print("ALL OK" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        sys.exit(child(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])))
    if len(sys.argv) > 1 and sys.argv[1] == "--noise":
        sys.exit(noise(float(sys.argv[2])))
    main()
