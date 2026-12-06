"""GSM8K (lm-eval protocol: 5-shot, no chat template, greedy, 256 tokens) run directly on the
engine, for quick accuracy checks without the HTTP server."""

import argparse
import os
import re
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# GLM5_PKG_DIR: a frozen package (dev/agentx/freeze_pkg.sh) instead of the editable build
PKG = os.environ.get("GLM5_PKG_DIR")
sys.path.insert(0, os.path.join(PKG, "glm5_serve") if PKG else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

DATA = "/home/scratch.trt_llm_data_ci/llm-models/datasets/openai/gsm8k/main"
STOPS = ["Question:", "</s>", "<|im_end|>"]
IGNORE = [",", r"\$", r"(?s).*#### ", r"\.$"]


def norm(s):
    for r in IGNORE:
        s = re.sub(r, "", s)
    return s.strip().lower()


def strict(text):
    m = re.findall(r"#### (\-?[0-9\.\,]+)", text)
    return m[0] if m else "[invalid]"


def flexible(text):
    m = re.findall(r"(-?[$0-9.,]{2,})|(-?[0-9]+)", text)
    if not m:
        return "[invalid]"
    g = m[-1]
    return g[0] if g[0] else g[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/raid/kevxie/GLM-5.3-Flash")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-batch", type=int, default=128)
    ap.add_argument("--max-num-tokens", type=int, default=8192,
                    help="token budget per step (65536: ~70 five-shot prompts prefilled in one step)")
    ap.add_argument("--mtp", type=int, default=0, help="MTP draft tokens per step")
    ap.add_argument("--ep", type=int, default=0, help="MoE expert parallel size (0: tensor parallel)")
    ap.add_argument("--adp", action="store_true", help="attention data parallelism")
    ap.add_argument("--reuse", action="store_true", help="prompt-prefix reuse (block reuse)")
    ap.add_argument("--balance", action="store_true", help="attention-DP balance")
    ap.add_argument("--mix-temp", type=float, default=0.0,
                    help="odd questions sample at this temperature, even ones at 1e-4 (scored: even "
                         "ones only): checks that every row gets its own sample parameters")
    args = ap.parse_args()
    train = pd.read_parquet(os.path.join(DATA, "train-00000-of-00001.parquet"))
    test = pd.read_parquet(os.path.join(DATA, "test-00000-of-00001.parquet"))
    shots = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in
                    zip(train["question"][:5], train["answer"][:5]))
    docs = list(zip(test["question"], test["answer"]))
    if args.limit:
        docs = docs[: args.limit]
    tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
    eng = _glm5.Engine({"model_dir": args.model, "tp_size": args.tp,
                        "max_batch_size": args.max_batch, "max_num_tokens": args.max_num_tokens,
                        "max_seq_len": 8192, "kv_cache_free_gpu_memory_fraction": 0.5,
                        "mtp_num_draft_tokens": args.mtp, "ep_size": args.ep,
                        "enable_attention_dp": args.adp, "enable_block_reuse": args.reuse,
                        "adp_balance": args.balance})
    eng.start()
    t0 = time.time()
    outs = {}
    for i, (q, _) in enumerate(docs):
        ids = tok.encode(shots + f"Question: {q}\nAnswer:", add_special_tokens=False).ids
        temp = 0.0 if not args.mix_temp else (1e-4 if i % 2 == 0 else args.mix_temp)
        eng.add_request(i, ids, {"max_tokens": 256, "temperature": temp, "seed": 7 + i})
        outs[i] = []
    done = set()
    texts = {}
    gen_tokens = 0
    cached = {}
    while len(done) < len(docs):
        for r in eng.get_responses(100):
            i = r["request_id"]
            cached[i] = r.get("cached_tokens", 0)
            if i in done:
                continue
            outs[i] += r["token_ids"]
            gen_tokens += len(r["token_ids"])
            text = tok.decode(outs[i])
            cut = min([text.find(s) for s in STOPS if s in text], default=-1)
            if cut >= 0:
                text = text[:cut]
                eng.abort_request(i)
                done.add(i)
            elif r["finished"]:
                done.add(i)
            if i in done:
                texts[i] = text
    dt = time.time() - t0
    s_ok = f_ok = 0
    scored = [i for i in range(len(docs)) if not args.mix_temp or i % 2 == 0]
    for i in scored:
        gold = norm(docs[i][1])
        s_ok += norm(strict(texts[i])) == gold
        f_ok += norm(flexible(texts[i])) == gold
    n = len(scored)
    print(f"strict-match {100 * s_ok / n:.2f}  flexible-extract {100 * f_ok / n:.2f}  "
          f"mean {50 * (s_ok + f_ok) / n:.2f}  (n={n}, {dt:.1f}s, {gen_tokens / dt:.0f} gen tok/s)")
    if args.reuse:
        hit = sum(1 for v in cached.values() if v > 0)
        print(f"prefix reuse: {hit}/{n} requests reused a cached prefix, "
              f"{sum(cached.values()) / max(1, n):.0f} cached prompt tokens per request")
    for i in range(2):
        print(repr(texts[i][:300]))
    stats = eng.stats()
    nd = sum(s.get("num_draft_tokens", 0) for s in stats)
    na = sum(s.get("num_accepted_draft_tokens", 0) for s in stats)
    if nd:
        print(f"MTP acceptance (last {len(stats)} steps): {na}/{nd} = {na / nd:.3f}")
    eng.shutdown()


if __name__ == "__main__":
    main()
