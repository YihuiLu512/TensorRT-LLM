"""First-token logprobs of long prompts prefilled together (TP4 + EP4: one prefill step of >= GLM_SP_MIN_T tokens,
so the sequence-parallel boundaries run), greedy, no MTP: for bitwise comparisons of prefill numerics between
builds or switches. Usage: prefill_det.py <out.json> [--cmp a.json b.json]   (GLM5_PKG_DIR selects a package)"""
import json
import os
import sys

if sys.argv[1] == "--cmp":
    a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
    same = sum(a[k] == b[k] for k in a)
    print(f"{same}/{len(a)} requests bitwise identical (tokens + top logprobs)")
    for k in a:
        if a[k] != b[k]:
            print(f"  {k}: {str(a[k])[:160]}\n  {' ' * len(k)}  {str(b[k])[:160]}")
    sys.exit(0 if same == len(a) else 1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.environ.get("GLM5_PKG_DIR")
sys.path.insert(0, os.path.join(PKG, "glm5_serve") if PKG else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402
import random  # noqa: E402

model = os.environ.get("MODEL", "/raid/kevxie/GLM-5.3-Flash-NVFP4")
adp = os.environ.get("PD_ADP", "0") == "1"
eng = _glm5.Engine({"model_dir": model, "tp_size": 4, "ep_size": 4, "max_batch_size": 16,
                    "max_num_tokens": 4096 if adp else 8192, "max_seq_len": 32768,
                    "kv_cache_free_gpu_memory_fraction": 0.3, "mtp_num_draft_tokens": 0,
                    "enable_block_reuse": False,
                    **({"enable_attention_dp": True} if adp else {})})
eng.start()
rng = random.Random(7)
reqs = {i: [rng.randrange(1000, 150000) for _ in range(n)] for i, n in enumerate([5000, 2600, 7300, 3100])}
for i, ids in reqs.items():
    eng.add_request(i, ids, {"max_tokens": 2, "temperature": 0.0, "logprobs": 8})
out, left = {}, set(reqs)
while left:
    for r in eng.get_responses(200):
        o = out.setdefault(str(r["request_id"]), {"tokens": [], "logprobs": []})
        o["tokens"] += r["token_ids"]
        if r.get("logprobs"):
            o["logprobs"] += [sorted(((int(t), float(v)) for t, v in (p.items() if isinstance(p, dict) else p)),
                                     key=lambda x: -x[1]) for p in r["logprobs"]]
        if r["finished"]:
            left.discard(r["request_id"])
json.dump(out, open(sys.argv[1], "w"))
print({k: v["tokens"] for k, v in out.items()})
os._exit(0)
