"""Prompt-prefix reuse (block reuse) on the engine: reused prefixes, KDA snapshot points (prompt
end, branch point), multi-turn extension, a concurrent shared-prefix wave and cache eviction.

Phase 1 runs every prompt on an engine without reuse (references); phase 2 replays them in an
order that exercises the cache and checks the reported cached tokens and that the greedy outputs
match the references (one request at a time, so only the prefix reuse differs).
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

PAGE = 64


def make_engine(args, reuse, kv_frac):
    eng = _glm5.Engine({"model_dir": args.model, "tp_size": args.tp, "max_batch_size": 32,
                        "max_num_tokens": 8192, "max_seq_len": 16384,
                        "kv_cache_free_gpu_memory_fraction": kv_frac,
                        "mtp_num_draft_tokens": args.mtp, "ep_size": args.ep,
                        "enable_attention_dp": args.adp, "enable_block_reuse": reuse,
                        "adp_conversation_affinity": args.affinity,
                        **({"host_cache_size": int(args.host_gb * 2**30)} if reuse and args.host_gb > 0 else {}),
                        **({"num_snapshots": args.snapshots} if args.snapshots >= 0 else {})})
    eng.start()
    return eng


def run(eng, reqs, ids):
    """Submit reqs[i] for i in ids at once; returns {i: (tokens, cached)}."""
    out = {i: [[], 0] for i in ids}
    for i in ids:
        eng.add_request(i, reqs[i], {"max_tokens": 48, "temperature": 0.0, "ignore_eos": True})
    done = set()
    while len(done) < len(ids):
        for r in eng.get_responses(100):
            o = out[r["request_id"]]
            o[0] += r["token_ids"]
            o[1] = r.get("cached_tokens", 0)
            if r["finished"]:
                assert not r.get("error"), r.get("error")
                done.add(r["request_id"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/raid/kevxie/GLM-5.3-Flash")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--mtp", type=int, default=0)
    ap.add_argument("--ep", type=int, default=0)
    ap.add_argument("--adp", action="store_true")
    ap.add_argument("--affinity", action="store_true", help="attention-DP conversation affinity")
    ap.add_argument("--host-gb", type=float, default=0.0,
                    help="prefix cache host tier per GPU (GiB): evicted pages / snapshots go there")
    ap.add_argument("--snapshots", type=int, default=24)
    ap.add_argument("--kv-frac", type=float, default=0.0,
                    help="KV cache fraction of the reuse engine (small -> evictions; 0: auto)")
    args = ap.parse_args()
    if not args.kv_frac:
        args.kv_frac = 0.06 if args.adp else 0.012
    tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))

    def text(seed, n):
        words = ["alpha", "river", "stone", "garden", "seven", "light", "cloud", "paper",
                 "window", "silver", "number", "forest", "engine", "music", "orange", "bridge"]
        s, x = [], seed * 7919 + 13
        while len(s) < n * 2:
            x = (x * 1103515245 + 12345) & 0x7fffffff
            s.append(words[x % len(words)])
        return tok.encode(" ".join(s) + ".", add_special_tokens=False).ids[:n]

    P = text(1, 3000)
    reqs = {
        0: P,                                  # first: nothing cached
        1: P,                                  # same prompt: reuse up to the prompt-end snapshot
        2: P[:2000] + text(2, 500),            # shares 31 pages, no snapshot there -> branch point
        3: P[:2000] + text(3, 400),            # reuses the branch snapshot (31 pages)
        4: P[:1000],                           # prefix of P: 15 pages + prompt-end snapshot
        5: P[:2000] + text(4, 300) + P[:500],  # branch again
    }
    # multi-turn: turn 2 extends turn 1's prompt (+ its output, filled in below)
    T1 = text(5, 1500)
    reqs[6] = T1
    # three concurrent waves of 8 requests sharing a 2500-token system prompt
    SYS = text(6, 2500)
    for i in range(8):
        reqs[10 + i] = SYS + text(100 + i, 200)
        reqs[20 + i] = SYS + text(200 + i, 150)
        reqs[50 + i] = SYS + text(500 + i, 100)
    # eviction: distinct long prompts (small KV cache), then the earliest again
    for i in range(12):
        reqs[30 + i] = text(300 + i, 6000)

    ref_eng = make_engine(args, False, 0.3)
    order = [[0], [1], [2], [3], [4], [5], [6]]
    ref = {}
    for ids in order:
        ref.update(run(ref_eng, reqs, ids))
    reqs[7] = T1 + ref[6][0] + text(7, 300)
    ref.update(run(ref_eng, reqs, [7]))
    for w in (list(range(10, 18)), list(range(20, 28)), list(range(50, 58))):
        ref.update(run(ref_eng, reqs, w))
    for i in range(30, 42):
        ref.update(run(ref_eng, reqs, [i]))
    ref.update(run(ref_eng, reqs, [30]))
    ref_eng.shutdown()
    del ref_eng

    eng = make_engine(args, True, args.kv_frac)  # small cache: the eviction phase evicts
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        print(("OK  " if cond else "BAD ") + name + ("" if cond else f"  ({info})"), flush=True)
        ok &= bool(cond)

    def agree(a, b):
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        return n

    def expect(i, out, cached):
        toks, got = out[i]
        n = agree(toks, ref[i][0])
        check(f"req {i}: cached {got} (expected {cached}), output agrees with the reference on "
              f"{n}/{len(toks)} tokens", got == cached and n >= min(16, len(toks)),
              (got, cached, n))

    for ids in order:
        out = run(eng, reqs, ids)
        i = ids[0]
        exp = {0: 0, 1: (3000 - 1) // PAGE * PAGE, 2: 0, 3: 2000 // PAGE * PAGE, 4: 0,
               5: 2000 // PAGE * PAGE, 6: 0}[i]
        if i == 4:  # P[:1000] matches P's pages, but P has no snapshot inside -> branch, not reuse
            exp = 0
        expect(i, out, exp)
    out = run(eng, reqs, [7])
    expect(7, out, (len(T1) - 1) // PAGE * PAGE)
    out = run(eng, reqs, list(range(10, 18)))
    for i in range(10, 18):  # first wave: the shared prompt is not cached yet when they start
        n = agree(out[i][0], ref[i][0])
        check(f"wave 1 req {i}: output agrees on {n} tokens", n >= 16, n)
    # wave 1 registered the shared pages and (late matching) a branch snapshot at 2496; with
    # attention DP the waves spread over the ranks, so each rank gets its snapshot in wave 2
    for w0, wave in ((20, 2), (50, 3)):
        out = run(eng, reqs, list(range(w0, w0 + 8)))
        hits = sum(out[i][1] == 2496 for i in range(w0, w0 + 8))
        if wave == 3 or not args.adp:
            check(f"wave {wave}: {hits}/8 requests reuse the shared prompt", hits >= 7,
                  [out[i][1] for i in range(w0, w0 + 8)])
        for i in range(w0, w0 + 8):
            n = agree(out[i][0], ref[i][0])
            check(f"wave {wave} req {i}: cached {out[i][1]}, output agrees on {n} tokens", n >= 16,
                  n)
    for i in range(30, 42):
        out = run(eng, reqs, [i])
        n = agree(out[i][0], ref[i][0])
        check(f"evict req {i}: cached {out[i][1]}, output agrees on {n} tokens", n >= 16, n)
    out = run(eng, reqs, [30])
    n = agree(out[30][0], ref[30][0])
    check(f"req 30 again after evictions: cached {out[30][1]}, agrees on {n} tokens", n >= 16, n)
    if args.host_gb > 0:
        # host tier: the evicted prompts come back from host memory (pages and prompt-end snapshot)
        full = (6000 - 1) // PAGE * PAGE
        check(f"host tier: req 30 reused {out[30][1]} of {full} tokens", out[30][1] == full, out[30][1])
        for rnd in (1, 2):  # every evicted prompt again (onboarding while others are offloaded)
            for i in range(30, 42):
                out = run(eng, reqs, [i])
                n = agree(out[i][0], ref[i][0])
                check(f"host round {rnd} req {i}: cached {out[i][1]}, agrees on {n} tokens",
                      n >= 16 and out[i][1] == full, (out[i][1], n))
    st = eng.stats()
    kv = st[-1].get("kv_cache_stats", {}) if st else {}
    print("kv cache stats:", kv)
    kvi = [x.get("kv_cache_iteration_stats", {}).get("0", {}) for x in st] if st else []
    if any(kvi):
        print("host tier traffic (last %d steps): offload %.1f MB, onboard %.1f MB" % (
            len(kvi), sum(x.get("iter_offload_bytes", 0) for x in kvi) / 1e6,
            sum(x.get("iter_onboard_bytes", 0) for x in kvi) / 1e6))
    eng.shutdown()
    print("ALL OK" if ok else "FAILURES")


if __name__ == "__main__":
    main()
