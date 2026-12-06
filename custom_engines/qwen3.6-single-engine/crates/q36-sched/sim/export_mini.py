"""Export the agentic workload to the flat binary read by `cargo run --example sched_sim`.

    python export_mini.py <mini-dir> <out.bin>
    python export_mini.py --full <agentic_combined_v6.jsonl> <tokenizer-dir> <events_samples.csv> <out.bin>

The first form converts the tokenized mini workload (runs/mini of the synthetic-iteration-benchmark experiment).
The second tokenizes the full MLPerf dataset (all 613 conversations) exactly as the mini builder does
(`runs/build_mini.py` there: chat template with tools, add_generation_prompt, preserve_thinking; one request per
user/tool row; teacher-forced history; per-turn delta beyond the previous request's tokens) and needs
`transformers` plus the Qwen3.6 tokenizer/template directory. `osl_obs` / `slot_s` per turn come from the
reference run's `events_samples.csv` (`runs/extract_events.py`). 256 repeat salts are written (MLPerf
repeat ids start at 1; a 45-minute run at C=1024 issues ~40 dataset passes).

Layout (little-endian u32 unless noted): magic b"Q36W", n_conv, then per conversation:
domain (0 coding, 1 workflow), salt_s, salt_e, n_turns, and per turn: reuse, isl, delay_s (f32),
slot_s (f32, NaN if absent), n_osl, osl[n_osl], n_delta, delta[n_delta]; then n_salts and per salt: len, ids[len].
Values are stored exactly as in conversations.jsonl.gz (salt substitution happens in the reader, as in
workload.py's `Workload.turns`).
"""
import collections
import gzip
import hashlib
import json
import math
import os
import struct
import sys

N_FULL_SALTS = 256


def u32s(xs):
    return struct.pack(f"<{len(xs)}I", *xs)


def write_bin(convs, salts, out):
    with open(out, "wb") as f:
        f.write(b"Q36W")
        f.write(struct.pack("<I", len(convs)))
        for c in convs:
            s, e = c["salt_span"]
            f.write(struct.pack("<4I", 0 if c["domain"] == "coding" else 1, s, e, len(c["turns"])))
            for t in c["turns"]:
                slot = t["slot_s"]
                f.write(struct.pack("<2I2f", t["reuse"], t["isl"], t["delay_s"], math.nan if slot is None else slot))
                f.write(struct.pack("<I", len(t["osl_obs"])))
                f.write(u32s(t["osl_obs"]))
                f.write(struct.pack("<I", len(t["delta_ids"])))
                f.write(u32s(t["delta_ids"]))
        f.write(struct.pack("<I", len(salts)))
        for ids in salts:
            f.write(struct.pack("<I", len(ids)))
            f.write(u32s(ids))
    n_req = sum(len(c["turns"]) for c in convs)
    print(f"{len(convs)} conversations, {n_req} requests -> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


def export_mini(root, out):
    with gzip.open(os.path.join(root, "conversations.jsonl.gz"), "rt") as f:
        convs = [json.loads(line) for line in f]
    salts = json.load(open(os.path.join(root, "repeat_salts.json")))["repeat_salt_ids"]
    write_bin(convs, salts, out)


# ---- full dataset (tokenization copied from runs/build_mini.py of the synthetic-iteration-benchmark experiment) ----
_tok = None
_tokdir = None


def _init(tokdir):
    global _tok
    from transformers import AutoTokenizer

    _tok = AutoTokenizer.from_pretrained(tokdir)


def _salt(s):
    return hashlib.blake2b(s.encode(), digest_size=2).hexdigest()


def _row_msgs(r):
    if r["role"] == "tool":
        return [{"role": "tool", "tool_call_id": t["tool_call_id"], "content": t["content"]} for t in r["tool_results"]]
    m = {"role": r["role"], "content": r.get("content") or ""}
    if r.get("reasoning_content") is not None:
        m["reasoning_content"] = r["reasoning_content"]
    if r.get("tool_calls"):
        m["tool_calls"] = [dict(tc, function=dict(tc["function"])) for tc in r["tool_calls"]]
        for tc in m["tool_calls"]:
            if isinstance(tc["function"].get("arguments"), str):
                tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    return [m]


def _render(msgs, tools):
    return _tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True,
                                    preserve_thinking=True)


def _build(item):
    cid, rows, osl_obs, slot_s = item
    rows = sorted(rows, key=lambda r: r["turn"])
    system = next(r["system"] for r in rows if r.get("system"))
    tools = next((r["tools"] for r in rows if r.get("tools")), None)
    rsalt0 = f"[salt: {_salt('0')}]"
    sys_msg = {"role": "system", "content": f"{rsalt0}\n\n{system}\n\n[salt: {_salt(cid)}]"}
    history, prev, turns, salt_span = [sys_msg], [], [], None
    for r in rows:
        msgs = _row_msgs(r)
        if r["role"] in ("user", "tool"):
            text = _render(history + msgs, tools)
            if salt_span is None:
                enc = _tok(text, add_special_tokens=False, return_offsets_mapping=True)
                ids = enc["input_ids"]
                c0 = text.index(rsalt0)
                c1 = c0 + len(rsalt0)
                offs = enc["offset_mapping"]
                s = next(k for k, (a, b) in enumerate(offs) if a == c0)
                e = next(k for k, (a, b) in enumerate(offs) if b == c1) + 1
                salt_span = [s, e]
                for rep in (1, 7, 255):
                    t2 = text.replace(rsalt0, f"[salt: {_salt(str(rep))}]", 1)
                    want = _tok(t2, add_special_tokens=False)["input_ids"]
                    got = ids[:s] + _tok(f"[salt: {_salt(str(rep))}]", add_special_tokens=False)["input_ids"] + ids[e:]
                    assert want == got, (cid, rep)
            else:
                ids = _tok(text, add_special_tokens=False)["input_ids"]
            n = 0
            while n < min(len(prev), len(ids)) and prev[n] == ids[n]:
                n += 1
            t = int(r["turn"])
            turns.append({"turn": t, "reuse": n, "isl": len(ids), "delta_ids": ids[n:],
                          "delay_s": float(r.get("delay_seconds") or 0.0),
                          "osl_obs": osl_obs.get(t, []), "slot_s": slot_s.get(t)})
            prev = ids
        history = history + msgs
    return {"conversation_id": cid, "domain": "workflow" if rows[0].get("_source") == "Workato" else "coding",
            "salt_span": salt_span, "turns": turns}


def export_full(data, tokdir, events_csv, out):
    import csv
    from multiprocessing import Pool

    rows = [json.loads(line) for line in open(data)][1:]
    convs = collections.defaultdict(list)
    for r in rows:
        convs[r["conversation_id"]].append(r)
    # Reference-run output lengths and slot times per (conversation, turn), as runs/build_mini.py computes them.
    ev = collections.defaultdict(list)
    for r in csv.DictReader(open(events_csv)):
        if r["osl"]:
            ev[(r["conversation_id"], r["repeat"])].append(
                (int(r["turn"]), int(r["issued_ns"]), int(r["complete_ns"]), int(float(r["osl"]))))
    osl = collections.defaultdict(lambda: collections.defaultdict(list))
    slot = collections.defaultdict(lambda: collections.defaultdict(list))
    for (cid, _), xs in ev.items():
        xs.sort()
        for i, (t, iss, comp, o) in enumerate(xs):
            osl[cid][t].append(o)
            nxt = xs[i + 1][1] if i + 1 < len(xs) else comp
            slot[cid][t].append((nxt - iss) / 1e9)
    items = [(c, convs[c], dict(osl[c]), {t: sum(v) / len(v) for t, v in slot[c].items()}) for c in sorted(convs)]
    with Pool(int(os.environ.get("NPROC", "22")), initializer=_init, initargs=(tokdir,)) as p:
        built = p.map(_build, items, chunksize=1)
    missing = sum(not t["osl_obs"] for c in built for t in c["turns"])
    assert missing == 0, f"{missing} turns without a reference output length"
    bad = sum(t["reuse"] != (c["turns"][i - 1]["isl"] if i else 0) for c in built for i, t in enumerate(c["turns"]))
    print(f"turns whose reuse is not the previous isl: {bad}")
    _init(tokdir)
    salts = [_tok(f"[salt: {_salt(str(r))}]", add_special_tokens=False)["input_ids"] for r in range(N_FULL_SALTS)]
    write_bin(built, salts, out)


if __name__ == "__main__":
    if sys.argv[1] == "--full":
        export_full(*sys.argv[2:6])
    else:
        export_mini(sys.argv[1], sys.argv[2])
