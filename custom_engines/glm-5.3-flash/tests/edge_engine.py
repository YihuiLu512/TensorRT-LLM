"""Engine edge cases with MTP: prompts ending at max_seq_len (draft positions past the context),
1-token prompts, max_tokens = 1, logprobs with multi-token steps, many tiny requests."""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402


def run(eng, reqs):
    """reqs: {id: (prompt ids, params)} -> {id: (tokens, finish_reason, logprobs)}"""
    out = {i: [[], None, []] for i in reqs}
    for i, (p, sp) in reqs.items():
        eng.add_request(i, p, sp)
    done = set()
    while len(done) < len(reqs):
        for r in eng.get_responses(100):
            o = out[r["request_id"]]
            o[0] += r["token_ids"]
            if r.get("logprobs"):
                o[2] += r["logprobs"]
            if r["finished"]:
                o[1] = r["finish_reason"]
                if r.get("error"):
                    o[1] = "ERROR " + r["error"]
                done.add(r["request_id"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/raid/kevxie/GLM-5.3-Flash")
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--mtp", type=int, default=3)
    args = ap.parse_args()
    max_seq = 2048
    eng = _glm5.Engine({"model_dir": args.model, "tp_size": args.tp, "max_batch_size": 32,
                        "max_num_tokens": 4096, "max_seq_len": max_seq,
                        "kv_cache_free_gpu_memory_fraction": 0.3, "mtp_num_draft_tokens": args.mtp})
    eng.start()
    tok = Tokenizer.from_file(os.path.join(args.model, "tokenizer.json"))
    text = tok.encode("The quick brown fox jumps over the lazy dog. " * 400, add_special_tokens=False).ids
    greedy = {"temperature": 0.0}
    reqs = {
        # prompt ends 3 / 8 / 1 tokens before max_seq_len
        0: (text[: max_seq - 3], dict(greedy, max_tokens=100, ignore_eos=True)),
        1: (text[: max_seq - 8], dict(greedy, max_tokens=100, ignore_eos=True)),
        2: (text[: max_seq - 1], dict(greedy, max_tokens=100, ignore_eos=True)),
        3: ([100], dict(greedy, max_tokens=20, ignore_eos=True)),        # 1-token prompt
        4: (text[:50], dict(greedy, max_tokens=1)),                      # single token
        5: (text[:50], dict(greedy, max_tokens=17, logprobs=3, ignore_eos=True)),
        6: (text[:50], {"temperature": 0.8, "top_p": 0.9, "seed": 7, "max_tokens": 40,
                        "logprobs": 1, "ignore_eos": True}),
    }
    for i in range(7, 40):  # many tiny requests
        reqs[i] = (text[i: i + 3], dict(greedy, max_tokens=5, ignore_eos=True))
    out = run(eng, reqs)
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        print(("OK  " if cond else "BAD ") + name + ("" if cond else f"  ({info})"))
        ok &= bool(cond)

    for i, room in ((0, 3), (1, 8), (2, 1)):
        n, fr = len(out[i][0]), out[i][1]
        check(f"req {i}: stops at max_seq_len ({room} tokens of room)", n == room and fr == "length",
              (n, fr))
    check("1-token prompt", len(out[3][0]) == 20 and out[3][1] == "length", out[3][:2])
    check("max_tokens = 1", len(out[4][0]) == 1, out[4][:2])
    check("logprobs per token (greedy)", len(out[5][2]) == 17 and all(
        lp[0][0] == t for lp, t in zip(out[5][2], out[5][0])), (len(out[5][2]), len(out[5][0])))
    check("logprobs per token (sampled)", len(out[6][2]) == 40 and len(out[6][0]) == 40,
          (len(out[6][2]), len(out[6][0])))
    check("tiny requests", all(len(out[i][0]) == 5 and out[i][1] == "length" for i in range(7, 40)),
          [out[i][:2] for i in range(7, 12)])
    print(repr(tok.decode(out[3][0])))
    eng.shutdown()
    print("ALL OK" if ok else "FAILURES")


if __name__ == "__main__":
    main()
