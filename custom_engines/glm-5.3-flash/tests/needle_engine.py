"""Needle-in-a-haystack check of the long-context (sparse indexer) path on the engine."""

import argparse
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# GLM5_PKG_DIR: a frozen package (dev/agentx/freeze_pkg.sh) instead of the editable build
PKG = os.environ.get("GLM5_PKG_DIR")
sys.path.insert(0, os.path.join(PKG, "glm5_serve") if PKG else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

FILLER = [
    "The grass is green and the sky is blue on a clear day in the valley.",
    "Rivers flow from the mountains toward the sea, carving canyons over millennia.",
    "A library holds thousands of books on history, science, poetry and art.",
    "Merchants traded spices, silk and porcelain along the ancient caravan routes.",
    "The orchestra rehearsed the symphony twice before the evening performance.",
    "Engineers measured the bridge's deflection under a series of heavy loads.",
    "In the garden, tomatoes ripened slowly under the late summer sun.",
    "The committee reviewed the budget proposal and requested further details.",
]


def build(tok, n_tokens, needle_frac, code, rng):
    needle = f"Remember this: the secret access code is {code}. "
    parts, cur = [], 0
    needle_at = int(n_tokens * needle_frac)
    placed = False
    while cur < n_tokens:
        if not placed and cur >= needle_at:
            parts.append(needle)
            placed = True
        s = rng.choice(FILLER) + " "
        parts.append(s)
        cur += len(tok.encode(s, add_special_tokens=False).ids)
    if not placed:
        parts.append(needle)
    text = "".join(parts)
    return text + "\nQuestion: What is the secret access code mentioned above?\nAnswer: The secret access code is"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/raid/kevxie/GLM-5.3-Flash")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--lengths", default="4000,8000,16000,30000")
    ap.add_argument("--mtp", type=int, default=0, help="MTP draft tokens per step")
    args = ap.parse_args()
    tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
    lengths = [int(x) for x in args.lengths.split(",")]
    eng = _glm5.Engine({"model_dir": args.model, "tp_size": args.tp, "max_batch_size": 16,
                        "max_num_tokens": 8192, "max_seq_len": max(lengths) + 512,
                        "kv_cache_free_gpu_memory_fraction": 0.5,
                        "mtp_num_draft_tokens": args.mtp})
    eng.start()
    rng = random.Random(0)
    jobs = {}
    rid = 0
    for n in lengths:
        for frac in (0.1, 0.5, 0.9):
            code = rng.randrange(1000, 9999)
            ids = tok.encode(build(tok, n, frac, code, rng), add_special_tokens=False).ids
            eng.add_request(rid, ids, {"max_tokens": 8, "temperature": 0.0})
            jobs[rid] = (n, frac, code, len(ids), [])
            rid += 1
    done = 0
    t0 = time.time()
    while done < len(jobs):
        for r in eng.get_responses(200):
            jobs[r["request_id"]][4].extend(r["token_ids"])
            if r["finished"]:
                done += 1
    ok = 0
    for rid, (n, frac, code, plen, out) in sorted(jobs.items()):
        text = tok.decode(out)
        hit = str(code) in text
        ok += hit
        print(f"len={plen:6d} needle@{frac:.1f} code={code} -> {text!r} {'OK' if hit else 'MISS'}")
    print(f"{ok}/{len(jobs)} retrieved in {time.time() - t0:.1f}s")
    eng.shutdown()


if __name__ == "__main__":
    main()
