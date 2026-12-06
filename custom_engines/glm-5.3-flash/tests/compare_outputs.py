"""Greedy outputs of the engine for fixed prompts (TP4 + EP4, MTP 3 with real acceptance), for
bitwise comparisons between builds: compare_outputs.py <out.json> [--cmp a.json b.json]
(GLM5_PKG_DIR selects a frozen package, as bench_steps.py; GLM_CMP_EP: MoE expert parallelism, default 4)."""
import json
import os
import sys

if sys.argv[1] == "--cmp":
    a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
    same = sum(a[k] == b[k] for k in a)
    first = [next((i for i, (x, y) in enumerate(zip(a[k], b[k])) if x != y), None) for k in a]
    print(f"{same}/{len(a)} sequences identical; first differing positions: "
          f"{[f for f in first if f is not None][:10]}")
    sys.exit(0 if same == len(a) else 1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.environ.get("GLM5_PKG_DIR")
sys.path.insert(0, os.path.join(PKG, "glm5_serve") if PKG else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402
import pandas as pd  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

model = "/raid/kevxie/GLM-5.3-Flash"
tok = Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
df = pd.read_parquet("/home/scratch.trt_llm_data_ci/llm-models/datasets/openai/gsm8k/main/test-00000-of-00001.parquet")
prompts = [tok.encode(f"Question: {q}\nAnswer:", add_special_tokens=False).ids for q in df["question"][:24]]
eng = _glm5.Engine({"model_dir": model, "tp_size": 4, "ep_size": int(os.environ.get("GLM_CMP_EP", "4")), "max_batch_size": 32, "max_num_tokens": 8192,
                    "max_seq_len": 4096, "kv_cache_free_gpu_memory_fraction": 0.3, "cuda_graph_max_batch_size": 32,
                    "mtp_num_draft_tokens": 3, "enable_block_reuse": False,
                    # GLM_CMP_ADP=1: attention DP + EP4 (uneven ranks: CUDA-graph padding)
                    **({"enable_attention_dp": True, "max_num_tokens": 4096}
                       if os.environ.get("GLM_CMP_ADP") == "1" else {})})
eng.start()
out = {}
# one at a time (B = 1 graphs) and then all together (larger batches)
modes = (("b1", range(8)), ("batch", range(8, 21 if os.environ.get("GLM_CMP_ADP") == "1" else 24)))
if os.environ.get("GLM_CMP_MODE") == "b1":  # one request at a time only
    modes = modes[:1]
for mode, ids in modes:
    for i in ids:
        eng.add_request(i, prompts[i], {"max_tokens": 96, "temperature": float(os.environ.get("GLM_CMP_TEMP", "0")), "seed": 1000 + i})
        if mode == "b1":
            done = False
            while not done:
                for r in eng.get_responses(50):
                    out.setdefault(str(r["request_id"]), []).extend(r["token_ids"])
                    done |= r["finished"]
    if mode == "batch":
        n = 0
        while n < len(ids):
            for r in eng.get_responses(50):
                out.setdefault(str(r["request_id"]), []).extend(r["token_ids"])
                n += r["finished"]
eng.shutdown()
json.dump(out, open(sys.argv[1], "w"))
print("saved", len(out), "sequences")
