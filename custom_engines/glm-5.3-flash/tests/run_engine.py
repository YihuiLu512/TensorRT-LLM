"""Smoke test of the C++ engine: greedy generation for a few prompts."""

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

GSM8K_PROMPT = (
    "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many "
    "clips to her friends in May. How many clips did Natalia sell altogether in April and May?\n"
    "Answer:"
)
REF = (" Natalia sold 48/2 = 24 clips in May.\nNatalia sold 48+24 = 72 clips altogether in April "
       "and May.\nThe answer is 72\n\nQuestion: Weng earns $12 an hour for babysitting.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/raid/kevxie/GLM-5.3-Flash")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--n", type=int, default=1, help="concurrent copies of the prompt")
    ap.add_argument("--kv-frac", type=float, default=0.5)
    ap.add_argument("--mtp", type=int, default=0, help="MTP draft tokens per step")
    args = ap.parse_args()
    eng = _glm5.Engine({
        "model_dir": args.model, "tp_size": args.tp, "max_batch_size": 64,
        "max_num_tokens": 4096, "max_seq_len": 16384,
        "kv_cache_free_gpu_memory_fraction": args.kv_frac, "mtp_num_draft_tokens": args.mtp,
    })
    t0 = time.time()
    eng.start()
    print(f"start {time.time() - t0:.1f}s", eng.info(), flush=True)
    tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
    ids = tok.encode(GSM8K_PROMPT, add_special_tokens=False).ids
    outs = {}
    t0 = time.time()
    for i in range(args.n):
        eng.add_request(i, ids, {"max_tokens": args.max_new, "temperature": 0.0})
        outs[i] = []
    done = set()
    while len(done) < args.n:
        for r in eng.get_responses(100):
            outs[r["request_id"]] += r["token_ids"]
            if r["finished"]:
                done.add(r["request_id"])
                if r.get("error"):
                    print("ERROR", r["error"])
    dt = time.time() - t0
    text = tok.decode(outs[0])
    print(repr(text))
    ntok = sum(len(v) for v in outs.values())
    print(f"{ntok} tokens in {dt:.2f}s ({ntok / dt:.1f} tok/s)")
    print("MATCHES REFERENCE PREFIX" if REF.startswith(text[: len(REF)]) or text.startswith(REF[: len(text)])
          else "DIFFERS FROM REFERENCE")
    same = all(outs[i] == outs[0] for i in outs)
    print("all copies identical:", same)
    if not same:
        for i in outs:
            a, b = outs[0], outs[i]
            d = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), None)
            if d is not None:
                print(f"copy {i} diverges at token {d}: {tok.decode(b)[:400]!r}")
    stats = eng.stats()
    for s in stats[-3:]:
        print(s)
    nd = sum(s.get("num_draft_tokens", 0) for s in stats)
    na = sum(s.get("num_accepted_draft_tokens", 0) for s in stats)
    if nd:
        print(f"MTP acceptance: {na}/{nd} = {na / nd:.3f}")
    eng.shutdown()


if __name__ == "__main__":
    main()
