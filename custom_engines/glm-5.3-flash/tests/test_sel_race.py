"""sparse_mla_attn_sel's radix select against a slow CTA.

Below 4096 pools (16K tokens of context) most half-warps of the cluster hold no key, so the lower bound of the
float-linear bins is key 0 (not finite as a float) and the bins fall back to key bins of one sign and two exponents
each: the boundary bin then usually crowds (more than 16 keys of one CTA; for non-negative scores at every context
here) and the call runs the radix select (sk_fallback), whose rounds read every CTA's histogram through distributed
shared memory. Its scratch (SkSmem) is aliased on the first KV buffer, which the CTA overwrites with its first row
tile's bulk copies once its own selection list is complete -- which needs only the CTAs that cover its list entries,
not the whole cluster. A CTA still reading a histogram of the last round then reads KV data as counts: a wrong
selection, a push to an out-of-range cluster rank (illegal instruction), a list that never completes (hang), or a list
completed early with a late push landing in a KV tile.

race_ns (tests only, 0 in the engine) makes the cluster's last CTA read the last round's histograms that many ns after
the round's barrier. Per case (context x tokens, non-negative scores): the selection and the attention output with
race_ns are bitwise those without it, and the q-path counters are left zeroed. Each case runs in a child process: a
hang (timeout) or a CUDA error fails the case, not the runner. Usage: test_sel_race.py [--child ctx T race_ns reps]
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = [(4100, 4), (4100, 1), (2600, 2), (9001, 4), (4387, 3), (12001, 4)]
RACE_NS = 20000
REPS = 4


def child(ctx, T, race_ns, reps):
    import torch

    sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
    from test_ops import P, S  # noqa: E402

    import _glm5  # noqa: E402

    ops = _glm5.ops
    dev = "cuda"
    BLK, LAT, KP, SEL, H = 64, 512, 4, 512, 16
    torch.manual_seed(0)
    MAXCTX = 16384
    MAXP = MAXCTX // KP + 1
    pages = (MAXCTX + BLK - 1) // BLK
    npages = pages + 8
    bt = (torch.randperm(npages - 1, device=dev, dtype=torch.int32)[:pages] + 1).view(1, pages).contiguous()
    lc = (torch.randn(npages * BLK, LAT, device=dev) * 0.5).to(torch.bfloat16)
    q = (torch.randn(4, H, LAT, device=dev) * 0.05).to(torch.bfloat16)
    cnt = torch.zeros(2, device=dev, dtype=torch.int32)
    scale = 1.0 / 16
    ts = torch.zeros(4, device=dev, dtype=torch.int32)
    gen = torch.Generator(device=dev)
    gen.manual_seed(ctx * 10 + T)
    pos = torch.tensor([ctx - T + j for j in range(T)], device=dev, dtype=torch.int32)
    # (non-negative scores, as the indexer's ReLU terms mostly give: below 4096 pools the 512th lands in a crowded key
    # bin at every one of these contexts -- the radix select runs)
    sc = (torch.randn(T, MAXP, device=dev, generator=gen).abs() * 3).contiguous()

    def run(rns):
        out = torch.full((T, H, LAT), float("nan"), device=dev, dtype=torch.bfloat16)
        sel = torch.full((T, SEL), -1, device=dev, dtype=torch.int32)
        cnt[0] = 4 * H  # (the q path done: no mla_qba in this test)
        cnt[1] = 0
        assert ops.sparse_mla_attn_sel(P(out), P(q), P(lc), P(sel), P(ts), P(pos), P(bt), pages, T, H, scale, S(),
                                       P(sc), MAXP, MAXP, P(cnt), 4 * H, 1, rns)
        torch.cuda.synchronize()
        return out, sel, cnt.tolist()

    out_r, sel_r, cnt_r = run(0)
    ok = cnt_r == [0, 0] and bool(torch.isfinite(out_r.float()).all())
    for t in range(T):  # (the reference selection: the top 512 of the token's pools)
        n = (int(pos[t]) + 1) // KP
        f = sel_r[t].long()
        v = torch.sort(sc[t, :n], descending=True).values[SEL - 1].item()
        ok &= bool((f >= 0).all() and (f < n).all() and len(set(f.tolist())) == SEL and (sc[t, f] >= v).all())
    print(f"ctx={ctx} T={T}: reference (race_ns 0) {'ok' if ok else 'BAD'}", flush=True)
    for rep in range(reps):
        out, sel, c = run(race_ns)
        same_sel, same_out = torch.equal(sel, sel_r), torch.equal(out, out_r)
        print(f"ctx={ctx} T={T} race_ns={race_ns} rep {rep}: selection bitwise {same_sel}, output bitwise {same_out}, "
              f"counters {c}", flush=True)
        ok &= same_sel and same_out and c == [0, 0]
    print("CHILD OK" if ok else "CHILD MISMATCH", flush=True)
    return 0 if ok else 1


def main():
    ok = True
    for ctx, T in CASES:
        cmd = [sys.executable, os.path.abspath(__file__), "--child", str(ctx), str(T), str(RACE_NS), str(REPS)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=40)
            tail = (r.stdout + r.stderr).strip().splitlines()
            verdict = "OK" if r.returncode == 0 and "CHILD OK" in r.stdout else \
                ("MISMATCH" if "CHILD MISMATCH" in r.stdout else f"ERROR (exit {r.returncode})")
            for line in r.stdout.strip().splitlines():
                print("  " + line)
            if verdict.startswith("ERROR"):
                err = [x for x in tail if "CUDA error" in x or "illegal" in x] or [x for x in tail if "rror" in x]
                print("  " + (err[0] if err else tail[-1] if tail else "(no output)")[:300])
        except subprocess.TimeoutExpired:
            verdict = "HANG (killed after 40 s)"
        print(f"ctx={ctx} T={T} race_ns={RACE_NS}: {verdict}", flush=True)
        ok &= verdict == "OK"
    print("ALL OK" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        sys.exit(child(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])))
    main()
