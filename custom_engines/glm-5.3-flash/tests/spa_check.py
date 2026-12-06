"""Long prompts prefilled by one attention-DP rank while every rank decodes (the steps where the
sequence-parallel prefill engages: DEP4, max_num_tokens 4096, MTP 3): needle retrieval at 8K-60K and
the first tokens' top-8 logprobs of random-token prompts, one request at a time, greedy. Run it with
GLM_ADP_SPA=0 and =1 (GLM5_PKG_DIR selects a package; SPA_BG=0: no background decoders, the
other ranks run idle dummy tokens) and compare:
Usage: spa_check.py <out.json> | spa_check.py --cmp a.json b.json"""
import json
import os
import random
import sys
import time

if sys.argv[1] == "--cmp":
    a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
    same_tok = sum(a[k]["tokens"] == b[k]["tokens"] for k in a)
    print(f"{same_tok}/{len(a)} requests with identical tokens")
    worst = 0.0
    for k in a:
        la, lb = a[k]["logprobs"], b[k]["logprobs"]
        for pa, pb in zip(la, lb):
            da, db = dict((t, v) for t, v in pa), dict((t, v) for t, v in pb)
            if pa and pb and pa[0][0] == pb[0][0]:
                worst = max(worst, abs(pa[0][1] - pb[0][1]))
            common = set(da) & set(db)
            d = max((abs(da[t] - db[t]) for t in common), default=0.0)
            if pa and pb and pa[0][0] != pb[0][0]:
                print(f"  {k}: top-1 differs {pa[:3]} vs {pb[:3]}")
            worst = max(worst, d)
        if a[k]["tokens"] != b[k]["tokens"]:
            print(f"  {k}: tokens {a[k]['tokens']} vs {b[k]['tokens']}")
    print(f"max |logprob diff| over shared top-8 entries: {worst:.4f}")
    for k in a:
        if "hit" in a[k]:
            print(f"  {k}: needle {'OK' if a[k]['hit'] else 'MISS'} / {'OK' if b[k]['hit'] else 'MISS'}")
    sys.exit(0)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.environ.get("GLM5_PKG_DIR")
sys.path.insert(0, os.path.join(PKG, "glm5_serve") if PKG else os.path.join(ROOT, "python", "glm5_serve"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import _glm5  # noqa: E402
import needle_engine as ne  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

model = os.environ.get("MODEL", "/raid/kevxie/GLM-5.3-Flash-NVFP4")
tok = Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
eng = _glm5.Engine({"model_dir": model, "tp_size": 4, "ep_size": 4, "enable_attention_dp": True,
                    "adp_balance": True, "max_batch_size": 32, "max_num_tokens": 4096,
                    "max_seq_len": 70000, "kv_cache_free_gpu_memory_fraction": 0.5,
                    "mtp_num_draft_tokens": 3, "enable_block_reuse": False})
eng.start()
rng = random.Random(11)
# one long decoder per rank (the balance spreads them), so that every rank decodes during the probes
BG = list(range(1000, 1000 + int(os.environ.get("SPA_BG", "4"))))  # SPA_BG=0: the other ranks idle
for i in BG:
    eng.add_request(i, [rng.randrange(1000, 150000) for _ in range(64)],
                    {"max_tokens": 60000, "temperature": 0.0, "ignore_eos": True})
seen = set()
t0 = time.time()
while len(seen) < len(BG) and time.time() - t0 < 600:
    for r in eng.get_responses(50):
        if r["request_id"] in BG and r["token_ids"]:
            seen.add(r["request_id"])
probes = {}
for n in (8000, 20000, 40000, 60000):
    for frac in (0.2, 0.7):
        code = rng.randrange(1000, 9999)
        ids = tok.encode(ne.build(tok, n, frac, code, rng), add_special_tokens=False).ids
        probes[f"needle{n}_{frac}"] = (ids, code)
for n in (5000, 12000, 30000):
    probes[f"rand{n}"] = ([rng.randrange(1000, 150000) for _ in range(n)], None)
out = {}
for rid, (key, (ids, code)) in enumerate(probes.items()):
    eng.add_request(rid, ids, {"max_tokens": 8, "temperature": 0.0, "logprobs": 8})
    o = {"tokens": [], "logprobs": []}
    done = False
    while not done:
        for r in eng.get_responses(50):
            if r["request_id"] != rid:
                continue
            o["tokens"] += r["token_ids"]
            if r.get("logprobs"):
                o["logprobs"] += [sorted(((int(t), float(v)) for t, v in (p.items() if isinstance(p, dict) else p)),
                                         key=lambda x: -x[1]) for p in r["logprobs"]]
            done = r["finished"]
    if code is not None:
        o["hit"] = str(code) in tok.decode(o["tokens"])
    out[key] = o
    print(key, len(ids), o["tokens"], o.get("hit", ""), flush=True)
for i in BG:
    eng.abort_request(i)
json.dump(out, open(sys.argv[1], "w"))
print("needles", sum(v.get("hit", False) for v in out.values()), "of", sum("hit" in v for v in out.values()))
os._exit(0)
