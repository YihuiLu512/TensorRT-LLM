"""sample area tests.

* exactness vs a torch/numpy reference of the full pipeline (penalties, temperature, top-k by (value desc, id asc),
  top-p, Philox acceptance uniforms, murmur3 Gumbel noise) at the real vocab, every parameter mode. Rows without
  top-k (top-p only, full vocab) draw x_j by inverse CDF + rejection and accept a draft iff x_j == draft: the
  reference checks the structure (accepted drafts and the final token are survivors, a rejected draft is not
  emitted) and the distribution tests cover the law;
* greedy exactness; argmax ties; dense / flat / near-flat / tied rows; rejection-acceptance logic cases; history
  bitmap updates; graph capture;
* distribution tests (chi-square) for plain sampling and for speculative verification, incl. flat rows and small
  top_p (further proposal rounds);
* sampled MTP drafts (sample.draft): draft tokens and laws vs the reference transform, verification with
  sampled-draft laws vs the reference (accept with min(1, p/q), residual max(0, p - q)), chi-square of the draft law,
  the first token, the acceptance rate (sum min(p, q)) and the second token given the first, draft parity
  (identical draft and target logits accept every draft), graph capture.

Run on a GPU node:  cd csrc/tests && python -m pytest -q test_sample.py
"""
import math

import numpy as np
import pytest
import torch

from q36k import InvalidArgError, engine, ptr, sample, stream

DEV = "cuda"
V = 248320
MAXR = 5  # 1 + 4 MTP drafts
PARAM_DTYPE = np.dtype([("temperature", "<f4"), ("top_k", "<i4"), ("top_p", "<f4"), ("presence", "<f4"),
                        ("repetition", "<f4"), ("reserved", "<u4"), ("seed", "<u8")])
DRAFT_K = 32  # sample::DRAFT_TOP_K
DRAFT_SALT = 0x5DEECE66DA3B9F27  # sample::DRAFT_SALT


def dev_i32(x):
    if torch.is_tensor(x):
        return x.to(device=DEV, dtype=torch.int32)
    return torch.tensor(np.asarray(x, dtype=np.int32), device=DEV)


class Sampler:
    """Slot state + verify / draft wrapper around the sample API."""

    def __init__(self, num_slots, vocab):
        n = sample.state_bytes(num_slots, vocab)
        self.buf = torch.zeros(n, dtype=torch.uint8, device=DEV)
        self.state = sample.State.view(ptr(self.buf), num_slots, vocab)
        self.vocab, self.num_slots = vocab, num_slots
        self.ws = torch.empty(0, dtype=torch.uint8, device=DEV)
        self.draft_q = None  # one-hot drafts

    def enable_dq(self, max_drafts=MAXR - 1):
        n = sample.draft_q_bytes(self.num_slots, max_drafts)
        self.dq_buf = torch.zeros(n, dtype=torch.uint8, device=DEV)
        self.draft_q = sample.DraftQ.view(ptr(self.dq_buf), self.num_slots, max_drafts)

    def records(self, slot, j):
        """Law record (slot, j) as (ids list, logq np.float32 array); ([], []) = one-hot."""
        md = self.draft_q.max_drafts
        base = self.dq_buf.data_ptr()
        rec = slot * md + j
        n = int(self.dq_buf[self.draft_q.n - base:].view(torch.int32)[rec].item())
        ids = self.dq_buf[self.draft_q.id - base:].view(torch.int32)[rec * DRAFT_K:rec * DRAFT_K + n].cpu().numpy()
        lq = self.dq_buf[self.draft_q.logq - base:].view(torch.float32)[rec * DRAFT_K:rec * DRAFT_K + n].cpu().numpy()
        return ids.tolist(), lq

    def draft(self, logits, i, slots, positions, prev=None, strm=None):
        """One draft pass: out[r] = d_{i+1} of row r; prev: device int32 [i, num_rows] (d_1..d_i)."""
        rows = logits.shape[0]
        need = sample.draft_workspace_bytes(rows, self.vocab)
        if self.ws.numel() < need:
            self.ws = torch.empty(need, dtype=torch.uint8, device=DEV)
        out = torch.full((rows,), -7, dtype=torch.int32, device=DEV)
        t = lambda x: x if (x is None or torch.is_tensor(x)) else dev_i32(x)  # noqa: E731
        self._dkeep = [t(slots), t(positions), t(prev)]
        sl, pos, pv = self._dkeep
        sample.draft(out=ptr(out), draft_q=self.draft_q, logits=ptr(logits), ld_logits=logits.stride(0), prev=ptr(pv),
                     ld_prev=pv.stride(0) if pv is not None else 0, state=self.state, slots=ptr(sl), positions=ptr(pos),
                     num_rows=rows, vocab=self.vocab, draft_pass=i, workspace=ptr(self.ws),
                     workspace_bytes=self.ws.numel(), stream=strm or stream())
        return out

    def bits(self, which):
        p = getattr(self.state, which)
        off = p - self.buf.data_ptr()
        n = self.num_slots * self.state.bits_stride
        return self.buf[off:off + 4 * n].view(torch.int32).view(self.num_slots, self.state.bits_stride)

    def init_slots(self, slots, params, prompts, outputs=None):
        rec = np.zeros(len(slots), dtype=PARAM_DTYPE)
        for i, p in enumerate(params):
            rec[i] = (p.get("temperature", 1.0), p.get("top_k", 0), p.get("top_p", 1.0), p.get("presence", 0.0),
                      p.get("repetition", 1.0), 0, p.get("seed", 0))
        rec_dev = torch.tensor(rec.view(np.uint8), device=DEV)

        def packed(lists):
            cu = np.zeros(len(lists) + 1, dtype=np.int32)
            cu[1:] = np.cumsum([len(x) for x in lists])
            ids = np.concatenate([np.asarray(x, dtype=np.int32) for x in lists] + [np.zeros(1, np.int32)])
            return dev_i32(cu), dev_i32(ids)

        cu_p, ids_p = packed(prompts)
        prompt = sample.TokenLists(ptr(cu_p), ptr(ids_p))
        if outputs is not None:
            cu_o, ids_o = packed(outputs)
            output = sample.TokenLists(ptr(cu_o), ptr(ids_o))
        else:
            output = None
        sample.slot_init(state=self.state, params=ptr(rec_dev), prompt=prompt, output=output, slots=ptr(dev_i32(slots)),
                         num_inits=len(slots), stream=stream())

    def verify(self, logits, cu_rows, slots, kv_lens, drafts, max_rows, req_seq=None, n_commit=None, strm=None):
        num_reqs = len(cu_rows) - 1 if not torch.is_tensor(cu_rows) else cu_rows.numel() - 1
        num_rows = logits.shape[0]
        need = sample.verify_workspace_bytes(num_reqs, num_rows, self.vocab)
        if self.ws.numel() < need:
            self.ws = torch.empty(need, dtype=torch.uint8, device=DEV)
        self.out = torch.full((num_reqs, max_rows), -7, dtype=torch.int32, device=DEV)
        self.num = torch.full((num_reqs,), -7, dtype=torch.int32, device=DEV)
        t = lambda x: x if (x is None or torch.is_tensor(x)) else dev_i32(x)  # noqa: E731
        self._keep = [t(cu_rows), t(slots), t(kv_lens), t(drafts), t(req_seq)]
        cu, sl, kv, dr, rs = self._keep
        sample.verify(out_tokens=ptr(self.out), ld_out_tokens=max_rows, num_out=ptr(self.num),
                      slot_num_out=ptr(n_commit), state=self.state, logits=ptr(logits), ld_logits=logits.stride(0),
                      drafts=ptr(dr), ld_drafts=dr.shape[1] if dr is not None else 0, draft_q=self.draft_q,
                      cu_rows=ptr(cu), req_seq=ptr(rs), slots=ptr(sl), kv_lens=ptr(kv), num_reqs=num_reqs,
                      num_rows=num_rows, max_rows_per_req=max_rows, vocab=self.vocab, workspace=ptr(self.ws),
                      workspace_bytes=self.ws.numel(), stream=strm or stream())
        return self.out, self.num


# ------------------------------------------------------------------ reference (vLLM semantics)

M32 = 0xFFFFFFFF


def philox_u(seed, offset):
    """Triton tl.rand(seed, int64 offset), clamped as vLLM tl_rand32(includes_zero=False)."""
    seed, offset = int(seed), int(offset)
    c0, c1, c2, c3 = offset & M32, (offset >> 32) & M32, 0, 0
    k0, k1 = seed & M32, (seed >> 32) & M32
    for _ in range(10):
        a0, a2 = c0, c2
        c0 = (((0xCD9E8D57 * a2) >> 32) ^ c1 ^ k0) & M32
        c2 = (((0xD2511F53 * a0) >> 32) ^ c3 ^ k1) & M32
        c1 = (0xCD9E8D57 * a2) & M32
        c3 = (0xD2511F53 * a0) & M32
        k0, k1 = (k0 + 0x9E3779B9) & M32, (k1 + 0xBB67AE85) & M32
    x = c0 - (1 << 32) if c0 >= (1 << 31) else c0
    if x < 0:
        x = ~x
    u = np.float32(x) * np.float32(4.6566127342e-10)
    return max(u, np.float32(4.6566127342e-10))


def _mix(h, k):
    k = k * np.uint32(0xCC9E2D51)
    k = (k << np.uint32(15)) | (k >> np.uint32(17))
    k = k * np.uint32(0x1B873593)
    h = h ^ k
    h = (h << np.uint32(13)) | (h >> np.uint32(19))
    return h * np.uint32(5) + np.uint32(0xE6546B64)


def _fmix(h):
    h = h ^ (h >> np.uint32(16))
    h = h * np.uint32(0x85EBCA6B)
    h = h ^ (h >> np.uint32(13))
    h = h * np.uint32(0xC2B2AE35)
    return h ^ (h >> np.uint32(16))


def _fma32(a, b, c):
    return (a.astype(np.float64) * b + c).astype(np.float32)


def gumbel_np(seed, pos, ids):
    """vLLM gumbel.py fp32 noise for token ids (numpy uint32/float32 arithmetic)."""
    ids = np.asarray(ids, dtype=np.uint32)
    seed, pos = int(seed), int(pos)
    h = np.zeros_like(ids)
    h = _mix(h, np.full_like(ids, seed & M32))
    h = _mix(h, np.full_like(ids, (seed >> 32) & M32))
    h = _mix(h, np.full_like(ids, pos & M32))
    r = _fmix(_mix(h, ids) ^ np.uint32(16))
    u = (r >> np.uint32(16)).astype(np.float32) * np.float32(1.52587890625e-05) + \
        ((r & np.uint32(0xFFFF)).astype(np.float32) + np.float32(0.5)) * np.float32(2.3283064365386963e-10)
    p = np.full_like(u, np.float32(1.0 / 8.0))
    for c in (1 / 7, 1 / 6, 1 / 5, 1 / 4, 1 / 3, 1 / 2, 1.0):
        p = _fma32(u, p, np.float32(c))
    series = (-u) * p
    with np.errstate(divide="ignore"):
        direct = np.log(np.maximum(np.float32(1.0) - u, np.float32(5.960464477539063e-08)))
    lg = np.where(u < np.float32(0.25), series, direct).astype(np.float32)
    return (-np.log(-lg)).astype(np.float32)


def ref_process(row, out_ids, prompt_ids, p):
    x = row.float().clone()
    x[torch.isnan(x)] = -math.inf
    rep, pres, temp = p.get("repetition", 1.0), p.get("presence", 0.0), max(p.get("temperature", 1.0), 0.0)
    if rep != 1.0 or pres != 0.0:
        om = torch.zeros(x.numel(), dtype=torch.bool, device=x.device)
        if out_ids:
            om[torch.tensor(sorted(out_ids), device=x.device, dtype=torch.long)] = True
        if rep != 1.0:
            pm = torch.zeros_like(om)
            if prompt_ids:
                pm[torch.tensor(sorted(prompt_ids), device=x.device, dtype=torch.long)] = True
            scale = torch.where(pm | om, torch.tensor(rep, dtype=torch.float32, device=x.device),
                                torch.tensor(1.0, device=x.device))
            x = x * torch.where(x > 0, 1.0 / scale, scale)
        x = x - torch.tensor(pres, dtype=torch.float32) * om.float()
    if temp != 0.0 and temp != 1.0:
        x = x / torch.tensor(temp, dtype=torch.float32)
    return x


def ref_survivors(x, top_k, top_p):
    vocab = x.numel()
    vals, idx = torch.sort(x, descending=True, stable=True)  # value desc, id asc
    nvalid = int((vals > -math.inf).sum())
    k = top_k if 0 < top_k < vocab else vocab
    n = min(k, nvalid)
    vals, idx = vals[:n], idx[:n]
    keep = n
    if top_p < 1.0 and n > 0:
        # float64 (the kernel's full-row path sums exact fixed-point masses); top_p as the fp32 the kernel sees
        e = torch.exp(vals.double() - float(vals[0]))
        cum = torch.cumsum(e, 0) / e.sum()
        below = (torch.arange(n, device=x.device) < n - 1) & (cum < float(np.float32(top_p)))
        keep = min(int(below.sum()) + 1, n)
    vals, idx = vals[:keep], idx[:keep]
    lse = (vals[0] + torch.log(torch.exp(vals - vals[0]).sum())).item() if keep else -math.inf
    return vals, idx, np.float32(lse)


def sample_mode(p, vocab):
    """Rows sampled by inverse CDF (no top-k, T > 0, top_p > 0): accept a draft iff the row's own sample equals it."""
    k = p.get("top_k", 0)
    return max(p.get("temperature", 1.0), 0.0) > 0 and not (0 < k < vocab) and p.get("top_p", 1.0) > 0


def ref_resid(v, lse, lq):
    """Residual log-weight v + log(1 - q/p) (float32), -inf if q >= p (kernel resid())."""
    ratio = np.float32(np.exp(np.float32(lq - np.float32(v - lse))))
    return np.float32(v + np.float32(np.log1p(-ratio))) if ratio < 1 else np.float32(-np.inf)


def ref_request(rows, drafts, p, out_set, prompt_set, pos0, recs=None):
    """Tokens emitted for one request (list), mirroring vLLM fused_rejection + gumbel. In sample_mode the result is
    a dict with the survivor masks of every row (the kernel's tokens are random but must be consistent with them).
    recs[j]: law of d_{j+1} as (ids, logq), or None / empty: one-hot."""
    n = len(rows)
    temp = max(p.get("temperature", 1.0), 0.0)
    seed = p.get("seed", 0)
    if sample_mode(p, rows[0].numel()):
        masks = []
        for j in range(n):
            out_ids = set(out_set) | {d for d in drafts[:j] if d >= 0}
            x = ref_process(rows[j], out_ids, prompt_set, p)
            _, idx, _ = ref_survivors(x, p.get("top_k", 0), p.get("top_p", 1.0))
            m = np.zeros(x.numel(), dtype=bool)
            m[idx.cpu().numpy()] = True
            masks.append(m)
        return dict(masks=masks, drafts=list(drafts[:n - 1]))
    toks = []
    for j in range(n):
        out_ids = set(out_set) | {d for d in drafts[:j] if d >= 0}
        x = ref_process(rows[j], out_ids, prompt_set, p)
        last = j == n - 1
        d = drafts[j] if not last else -1
        if temp == 0.0:
            am = int(torch.argmax(x))  # first max
            if not last and d >= 0 and am == d:
                toks.append(d)
                continue
            toks.append(am)
            return toks
        vals, idx, lse = ref_survivors(x, p.get("top_k", 0), p.get("top_p", 1.0))
        excl = -1
        rec = recs[j] if (recs is not None and not last and recs[j] is not None and len(recs[j][0])) else None
        if rec is not None and d not in rec[0]:
            rec = None
        if not last and d >= 0:
            hit = (idx == d).nonzero()
            logp = np.float32(vals[hit[0, 0]].item()) - lse if hit.numel() else -np.inf
            lqd = np.float32(rec[1][rec[0].index(d)]) if rec is not None else np.float32(0.0)
            u = philox_u(seed, pos0 + j)
            if np.float32(logp - lqd) > np.log(np.float32(u)):
                toks.append(d)
                continue
            excl = d if rec is None else -1
        ids = idx.cpu().numpy()
        v = vals.cpu().numpy().astype(np.float32)
        if rec is not None:
            for s, t in enumerate(rec[0]):
                v[ids == t] = [ref_resid(x, lse, np.float32(rec[1][s])) for x in v[ids == t]]
        noised = v + gumbel_np(seed, pos0 + j, ids)
        noised[ids == excl] = -np.inf
        noised[v == -np.inf] = -np.inf
        best = noised.max()
        toks.append(int(ids[noised == best].min()) if best > -np.inf else (int(ids[0]) if len(ids) else 0))
        return toks
    return toks


def same(got, ref):
    """Kernel tokens vs reference: equal lists, or (sample_mode) consistent with the survivor masks."""
    if not isinstance(ref, dict):
        return got == ref
    masks, drafts = ref["masks"], ref["drafts"]
    f = len(got) - 1
    if f < 0 or f >= len(masks):
        return False
    for i in range(f):  # accepted drafts: x_i == d_i, a survivor of row i
        if got[i] != drafts[i] or drafts[i] < 0 or not masks[i][drafts[i]]:
            return False
    last = got[f]
    if not (0 <= last < len(masks[f])) or not masks[f][last]:
        return False
    return f == len(masks) - 1 or last != drafts[f]


# ------------------------------------------------------------------ helpers


def make_logits(rows, vocab, peak_ids=None, scale=1.0, gen=None):
    x = torch.randn(rows, vocab, device=DEV, generator=gen) * scale
    if peak_ids is not None:
        for r, ids in enumerate(peak_ids):
            x[r, ids] += torch.linspace(3.0, -1.0, len(ids), device=DEV) + math.log(vocab)
    return x.to(torch.bfloat16)


PARAM_MIX = [
    dict(temperature=1.0, top_k=20, top_p=0.95, presence=1.5),  # benchmark default
    dict(temperature=0.0),
    dict(temperature=0.0, presence=1.5, repetition=1.3),
    dict(temperature=0.7, top_k=50, top_p=1.0, repetition=1.3, presence=0.4),
    dict(temperature=1.0, top_k=1),
    dict(temperature=1.3, top_k=256, top_p=0.8),
    dict(temperature=1.0, top_k=0, top_p=1.0),  # full vocab (inverse CDF)
    dict(temperature=0.9, top_k=V, top_p=1.0, presence=1.0),  # top_k == vocab: off
    dict(temperature=1.0, top_k=1000, top_p=1.0),  # exact top-k from sub-block maxima
    dict(temperature=1.0, top_k=0, top_p=0.9),  # top-p proposals
    dict(temperature=0.8, top_k=5000, top_p=0.5, repetition=1.2, presence=0.5),  # full-row cut (top_k > 4096)
    dict(temperature=1.0, top_k=257, top_p=0.95, presence=1.5),  # exact top-k, fixed-point top-p
    dict(temperature=1.0, top_k=20, top_p=0.0),  # keeps 1
    dict(temperature=2.0, top_k=-1, top_p=0.99, repetition=0.8),
    dict(temperature=1.0, top_k=0, top_p=0.0),  # top-p 0 without top-k: keeps 1 (as top_k = 1)
    dict(temperature=1.1, top_k=0, top_p=0.3, presence=1.5),  # 8 proposals
]


def build_batch(num_reqs, rows_per_req, vocab, params, gen, accept_bias=True, slot_offset=3):
    """Random logits with peaked tokens; drafts chosen among the peaks so that acceptances happen."""
    cu = np.zeros(num_reqs + 1, dtype=np.int32)
    cu[1:] = np.cumsum(rows_per_req)
    nrows = int(cu[-1])
    peaks = [torch.randint(0, vocab, (6,), generator=gen, device=DEV).tolist() for _ in range(nrows)]
    logits = make_logits(nrows, vocab, peaks, gen=gen)
    drafts = np.full((num_reqs, MAXR - 1), -1, dtype=np.int32)
    rng = np.random.default_rng(int(torch.randint(0, 2**31, (1,), generator=gen, device=DEV).item()))
    for r in range(num_reqs):
        for j in range(rows_per_req[r] - 1):
            row = cu[r] + j
            drafts[r, j] = peaks[row][rng.integers(0, 3)] if accept_bias else rng.integers(0, vocab)
            if rng.random() < 0.05:
                drafts[r, j] = -1
    slots = np.arange(num_reqs, dtype=np.int32) + slot_offset
    kv = rng.integers(100, 200000, num_reqs).astype(np.int32)
    prompts = [rng.integers(0, vocab, rng.integers(1, 3000)).tolist() for _ in range(num_reqs)]
    outputs = [rng.integers(0, vocab, rng.integers(0, 50)).tolist() + peaks[cu[r]][3:5] for r in range(num_reqs)]
    ps = [dict(params[r % len(params)], seed=int(rng.integers(0, 2**63))) for r in range(num_reqs)]
    return dict(cu=cu, logits=logits, drafts=drafts, slots=slots, kv=kv, prompts=prompts, outputs=outputs, params=ps)


def run_ref(b):
    res = []
    for r in range(len(b["cu"]) - 1):
        lo, hi = b["cu"][r], b["cu"][r + 1]
        rows = [b["logits"][i] for i in range(lo, hi)]
        res.append(ref_request(rows, b["drafts"][r].tolist(), b["params"][r], set(b["outputs"][r]),
                               set(b["prompts"][r]), int(b["kv"][r]) - (hi - lo)))
    return res


def run_kernel(b, vocab, n_commit=None):
    s = Sampler(len(b["slots"]) + 8, vocab)
    s.init_slots(b["slots"], b["params"], b["prompts"], b["outputs"])
    out, num = s.verify(b["logits"], b["cu"], b["slots"], b["kv"], b["drafts"], MAXR, n_commit=n_commit)
    torch.cuda.synchronize()
    num = num.cpu().numpy()
    out = out.cpu().numpy()
    return [out[r, :num[r]].tolist() for r in range(len(num))], s


# ------------------------------------------------------------------ tests


def test_philox_matches_triton():
    triton = pytest.importorskip("triton")
    import triton.language as tl

    @triton.jit
    def k(out_ptr, seed_ptr, pos_ptr, n):
        i = tl.program_id(0)
        seed = tl.load(seed_ptr + i)
        pos = tl.load(pos_ptr + i)
        u = tl.rand(seed, pos)
        tl.store(out_ptr + i, tl.maximum(u, 4.6566127342e-10))

    rng = np.random.default_rng(1)
    seeds = rng.integers(0, 2**63, 64, dtype=np.int64)
    pos = rng.integers(0, 2**20, 64, dtype=np.int64)
    out = torch.empty(64, dtype=torch.float32, device=DEV)
    k[(64,)](out, torch.tensor(seeds, device=DEV), torch.tensor(pos, device=DEV), 64)
    ref = np.array([philox_u(int(s), int(p)) for s, p in zip(seeds, pos)], dtype=np.float32)
    assert np.array_equal(out.cpu().numpy(), ref)


@pytest.mark.parametrize("seed", [0, 1])
def test_verify_exact_vs_reference(seed):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    num_reqs = 3 * len(PARAM_MIX)
    rows = [MAXR] * num_reqs
    rows[1] = 1  # prefill-finishing rows
    rows[7] = 1
    rows[10] = 3
    b = build_batch(num_reqs, rows, V, PARAM_MIX, gen)
    n_commit = torch.full((num_reqs + 16,), -1, dtype=torch.int32, device=DEV)
    got, s = run_kernel(b, V, n_commit)
    ref = run_ref(b)
    bad = [(r, b["params"][r], got[r], ref[r]) for r in range(num_reqs) if not same(got[r], ref[r])]
    assert not bad, f"{len(bad)} mismatches: {[x[:3] for x in bad[:4]]}"
    # Coverage only: the batch must exercise acceptances. Seed 0 accepts 7 drafts in rows checked token by token
    # plus 3.4 expected in rows without top-k (random stream; measured 3.37 over 4000 seeds, runs/draft-sampling).
    acc = sum(len(t) - 1 for t in got)
    assert acc >= num_reqs // 8, "drafts should be accepted sometimes"
    nc = n_commit.cpu().numpy()
    for r in range(num_reqs):
        assert nc[b["slots"][r]] == len(got[r])
    # committed tokens land in the output bitmap; prompt bitmap untouched
    ob = s.bits("output_bits").cpu().numpy().view(np.uint32)
    for r in range(num_reqs):
        for t in got[r] + b["outputs"][r]:
            assert (ob[b["slots"][r], t >> 5] >> (t & 31)) & 1


def test_ties_and_heavy_duplicates():
    """Integer-valued logits: many exact ties; top-k must keep exactly k by (value desc, id asc)."""
    gen = torch.Generator(device=DEV).manual_seed(5)
    params = [dict(temperature=1.0, top_k=k, top_p=p) for k, p in
              [(20, 1.0), (256, 0.9), (300, 1.0), (4000, 0.7), (0, 0.6), (3, 1.0)]] + [dict(temperature=0.0)]
    num_reqs = 2 * len(params)
    b = build_batch(num_reqs, [MAXR] * num_reqs, V, params, gen)
    b["logits"] = torch.randint(-4, 3, (b["logits"].shape[0], V), device=DEV, generator=gen).to(torch.bfloat16)
    for r in range(num_reqs):  # drafts among the max-valued ids
        for j in range(MAXR - 1):
            row = b["cu"][r] + j
            b["drafts"][r, j] = int((b["logits"][row] == 2).nonzero()[j * 3, 0])
    got, _ = run_kernel(b, V)
    ref = run_ref(b)
    bad = [(r, got[r], ref[r]) for r in range(num_reqs) if not same(got[r], ref[r])]
    assert not bad, [x[:2] for x in bad[:4]]


DENSE_PARAMS = [dict(temperature=1.0, top_k=0, top_p=0.9), dict(temperature=1.0, top_k=20, top_p=0.95, presence=1.5),
                dict(temperature=1.0, top_k=1000, top_p=0.7), dict(temperature=0.7, top_k=3000, top_p=1.0),
                dict(temperature=1.0, top_k=0, top_p=1.0), dict(temperature=0.0), dict(temperature=1.0, top_k=200),
                dict(temperature=1.0, top_k=0, top_p=0.1)]


@pytest.mark.parametrize("kind", ["flat", "integer", "near_flat", "hot", "tiny", "neg_inf"])
def test_dense_rows_exact(kind):
    """Rows that defeat value-based candidate selection, mixed with default requests in one batch: constant logits,
    few integer values, near-flat randn*5e-4 (few distinct BF16 values), T=5, randn*1e-6, and rows with -inf / NaN
    stretches (fewer valid tokens than top_k)."""
    gen = torch.Generator(device=DEV).manual_seed(21)
    params = DENSE_PARAMS + [dict(p, temperature=5.0) for p in DENSE_PARAMS[:3]] if kind == "hot" else DENSE_PARAMS
    num_reqs = 2 * len(params)
    b = build_batch(num_reqs, [MAXR] * num_reqs, V, params, gen)
    rows = b["logits"].shape[0]
    if kind == "flat":
        x = torch.zeros(rows, V, device=DEV)
    elif kind == "integer":
        x = torch.randint(-3, 2, (rows, V), device=DEV, generator=gen).float()
    elif kind == "near_flat":
        x = torch.randn(rows, V, device=DEV, generator=gen) * 5e-4
    elif kind == "hot":
        x = torch.randn(rows, V, device=DEV, generator=gen)
    elif kind == "tiny":
        x = torch.randn(rows, V, device=DEV, generator=gen) * 1e-6
    else:
        x = torch.randn(rows, V, device=DEV, generator=gen)
        x[:, 500:] = -math.inf
        x[:, 100:120] = math.nan
    b["logits"] = x.to(torch.bfloat16)
    lg = b["logits"].float().nan_to_num(nan=-math.inf)
    for r in range(num_reqs):  # drafts among the largest values, so that some are accepted
        for j in range(MAXR - 1):
            row = b["cu"][r] + j
            b["drafts"][r, j] = int(torch.topk(lg[row], 8).indices[j % 8])
    got, _ = run_kernel(b, V)
    ref = run_ref(b)
    bad = [(r, b["params"][r], got[r]) for r in range(num_reqs) if not same(got[r], ref[r])]
    assert not bad, f"{len(bad)} mismatches: {bad[:4]}"



def test_greedy_exact_large_batch():
    gen = torch.Generator(device=DEV).manual_seed(7)
    num_reqs = 128
    params = [dict(temperature=0.0), dict(temperature=0.0, presence=1.5), dict(temperature=0.0, repetition=1.5)]
    b = build_batch(num_reqs, [MAXR] * num_reqs, V, params, gen)
    got, _ = run_kernel(b, V)
    ref = run_ref(b)
    assert got == ref


def test_acceptance_logic():
    """Hand-built cases: greedy accept prefix, rejection -> argmax, all accepted -> bonus; top_k=1 sampling is
    deterministic; invalid draft stops verification; padding slot skipped."""
    vocab = 4096
    n = 6
    logits = torch.full((n * MAXR, vocab), -5.0, device=DEV)
    am = torch.arange(n * MAXR, device=DEV) * 7 % vocab
    logits[torch.arange(n * MAXR), am] = 5.0
    logits = logits.to(torch.bfloat16)
    am = am.view(n, MAXR).cpu().numpy()
    drafts = am[:, :MAXR - 1].copy()
    drafts[0, 2] = (drafts[0, 2] + 1) % vocab  # reject at row 2
    drafts[2, 0] = (drafts[2, 0] + 1) % vocab  # reject at row 0
    drafts[4, 1] = -1  # invalid draft at row 1
    params = [dict(temperature=0.0), dict(temperature=0.0), dict(temperature=1.0, top_k=1),
              dict(temperature=1.0, top_k=1), dict(temperature=0.5, top_k=1), dict(temperature=0.0)]
    slots = [0, 1, 2, 3, 4, -1]
    s = Sampler(8, vocab)
    s.init_slots(slots[:5], params[:5], [[1]] * 5)
    cu = np.arange(n + 1) * MAXR
    n_commit = torch.full((8,), -1, dtype=torch.int32, device=DEV)
    out, num = s.verify(logits, cu, slots, [1000] * n, drafts, MAXR, n_commit=n_commit)
    torch.cuda.synchronize()
    out, num = out.cpu().numpy(), num.cpu().numpy()
    assert num.tolist() == [3, 5, 1, 5, 2, 0]
    assert out[0, :3].tolist() == [am[0, 0], am[0, 1], am[0, 2]]
    assert out[1, :5].tolist() == am[1].tolist()
    assert out[2, :1].tolist() == [am[2, 0]]
    assert out[3, :5].tolist() == am[3].tolist()
    assert out[4, :2].tolist() == [am[4, 0], am[4, 1]]
    assert n_commit.cpu().tolist()[:6] == [3, 5, 1, 5, 2, -1]


def test_req_seq_indexing_and_history_across_steps():
    """req_seq maps sampling requests into batch arrays; step 2 sees step 1's committed tokens (presence)."""
    vocab = 8192
    gen = torch.Generator(device=DEV).manual_seed(11)
    s = Sampler(16, vocab)
    p = dict(temperature=0.0, presence=100.0)
    s.init_slots([5, 9], [p, p], [[1, 2], [3]])
    logits = torch.zeros(2, vocab, device=DEV)
    logits[:, 100] = 10.0
    logits[:, 200] = 9.0
    logits[:, 300] = 8.0
    logits = logits.to(torch.bfloat16)
    slots_b = [-1, 9, 5]  # batch arrays: seq 0 is not sampled
    kv_b = [7, 50, 60]
    drafts_b = np.full((3, 1), -1, np.int32)
    seen = []
    for _ in range(3):
        out, num = s.verify(logits, [0, 1, 2], slots_b, kv_b, drafts_b, 1, req_seq=[2, 1])
        torch.cuda.synchronize()
        assert num.cpu().tolist() == [1, 1]
        seen.append(out[:, 0].cpu().tolist())
    assert seen == [[100, 100], [200, 200], [300, 300]]
    del gen


def test_argmax():
    rows = 128
    x = torch.randn(rows, V, device=DEV).to(torch.bfloat16)
    x[3, 1000] = x[3, 77] = 50.0  # tie -> lowest id
    x[4, V - 1] = 60.0
    x[5, :] = -math.inf
    ws = torch.empty(sample.argmax_workspace_bytes(rows, V), dtype=torch.uint8, device=DEV)
    out = torch.empty(rows, dtype=torch.int32, device=DEV)
    sample.argmax(ptr(out), ptr(x), V, rows, V, V, V, ptr(ws), ws.numel(), stream())
    torch.cuda.synchronize()
    ref = torch.argmax(x.float(), dim=1).to(torch.int32)
    ref[5] = 0
    assert torch.equal(out, ref)
    assert out[3].item() == 77


@pytest.mark.parametrize("rows", [1, 77])
def test_argmax_vocab_subset(rows):
    """Draft lm_head over a vocabulary subset: columns [0, split) are ids [0, split), the rest ids from split_base."""
    split, tail, base = 32768, 128, 248044
    n = split + tail
    x = torch.randn(rows, n, device=DEV).to(torch.bfloat16)
    x[0, split + 2] = 40.0  # tail column -> id base + 2
    if rows > 3:
        x[1, split - 1] = 40.0
        x[2, 5] = x[2, split + 7] = 45.0  # tie -> lower column (= lower id)
        x[3, :] = -math.inf
    ws = torch.empty(sample.argmax_workspace_bytes(rows, n), dtype=torch.uint8, device=DEV)
    out = torch.empty(rows, dtype=torch.int32, device=DEV)
    sample.argmax(ptr(out), ptr(x), n, rows, n, split, base, ptr(ws), ws.numel(), stream())
    torch.cuda.synchronize()
    col = torch.argmax(x.float(), dim=1)
    ref = torch.where(col < split, col, col - split + base).to(torch.int32)
    if rows > 3:
        ref[3] = 0
        assert out[1].item() == split - 1 and out[2].item() == 5
    assert torch.equal(out, ref)
    assert out[0].item() == base + 2
    with pytest.raises(InvalidArgError):  # split_base < split
        sample.argmax(ptr(out), ptr(x), n, rows, n, split, split - 1, ptr(ws), ws.numel(), stream())


def test_graph_capture_replay():
    gen = torch.Generator(device=DEV).manual_seed(3)
    num_reqs = 16
    b = build_batch(num_reqs, [MAXR] * num_reqs, V, PARAM_MIX, gen)
    for key in ("cu", "slots", "kv", "drafts"):  # no H2D copies inside capture
        b[key] = dev_i32(b[key])
    s = Sampler(32, V)
    s.init_slots(b["slots"], b["params"], b["prompts"], b["outputs"])
    s.verify(b["logits"], b["cu"], b["slots"], b["kv"], b["drafts"], MAXR)  # allocate workspace, warm up
    torch.cuda.synchronize()
    s.init_slots(b["slots"], b["params"], b["prompts"], b["outputs"])
    eager = s.verify(b["logits"], b["cu"], b["slots"], b["kv"], b["drafts"], MAXR)
    eager = (eager[0].clone(), eager[1].clone())
    s.init_slots(b["slots"], b["params"], b["prompts"], b["outputs"])
    torch.cuda.synchronize()
    st = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(st):
        with torch.cuda.graph(g, stream=st):
            out, num = s.verify(b["logits"], b["cu"], b["slots"], b["kv"], b["drafts"], MAXR,
                                strm=st.cuda_stream)
    s.init_slots(b["slots"], b["params"], b["prompts"], b["outputs"])
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(num, eager[1]) and torch.equal(out, eager[0])


# ------------------------------------------------------------------ distributions


def chi2_pvalue(counts, probs, n):
    exp = probs * n
    big = exp >= 5
    obs = np.append(counts[big], counts[~big].sum())
    e = np.append(exp[big], exp[~big].sum())
    if e[-1] < 5:  # fold the tail into the last big bin
        obs[-2] += obs[-1]
        e[-2] += e[-1]
        obs, e = obs[:-1], e[:-1]
    stat = float(((obs - e) ** 2 / e).sum())
    df = len(e) - 1
    if df == 0:  # one survivor: nothing to test beyond "no non-survivor sampled"
        return 1.0, stat, df
    return float(torch.special.gammaincc(torch.tensor(df / 2.0, dtype=torch.float64),
                                         torch.tensor(stat / 2.0, dtype=torch.float64))), stat, df


def target_probs(row, p, out_set, prompt_set):
    x = ref_process(row, out_set, prompt_set, p)
    vals, idx, lse = ref_survivors(x, p.get("top_k", 0), p.get("top_p", 1.0))
    probs = np.zeros(row.numel())
    probs[idx.cpu().numpy()] = torch.exp(vals.double() - float(lse)).cpu().numpy()
    return probs / probs.sum()


DIST_CASES = [
    dict(temperature=1.0, top_k=20, top_p=0.95, presence=1.5),
    dict(temperature=1.5, top_k=0, top_p=0.9, repetition=1.3),
    dict(temperature=1.0, top_k=0, top_p=1.0),
    dict(temperature=0.8, top_k=600, top_p=1.0, presence=0.7),
    dict(temperature=2.5, top_k=0, top_p=0.25),  # often every proposal rejected: further rounds
    dict(temperature=1.0, top_k=2000, top_p=0.8, presence=0.5),
]


@pytest.mark.parametrize("vocab", [4096, V])
@pytest.mark.parametrize("case", range(len(DIST_CASES)))
def test_distribution_plain(vocab, case):
    p = DIST_CASES[case]
    n = 20000 if vocab == 4096 else 4000
    gen = torch.Generator(device=DEV).manual_seed(100 + case)
    peaks = torch.randint(0, vocab, (12,), generator=gen, device=DEV)
    row = torch.randn(vocab, device=DEV, generator=gen) * 0.5
    row[peaks] += torch.linspace(3.0, 0.0, 12, device=DEV) + math.log(vocab) - 3.0
    row = row.to(torch.bfloat16)
    out_set, prompt_set = set(peaks[:3].tolist()), set(peaks[2:6].tolist())
    s = Sampler(n, vocab)
    rng = np.random.default_rng(case)
    ps = [dict(p, seed=int(x)) for x in rng.integers(0, 2**63, n)]
    s.init_slots(np.arange(n), ps, [list(prompt_set)] * n, [list(out_set)] * n)
    logits = row[None, :].expand(n, vocab).contiguous()
    out, num = s.verify(logits, np.arange(n + 1), np.arange(n), [500] * n, None, 1)
    torch.cuda.synchronize()
    assert bool((num == 1).all())
    counts = np.bincount(out[:, 0].cpu().numpy(), minlength=vocab).astype(np.float64)
    probs = target_probs(row, p, out_set, prompt_set)
    assert counts[probs == 0].sum() == 0, "sampled a non-survivor"
    pv, stat, df = chi2_pvalue(counts, probs, n)
    print(f"plain vocab={vocab} case={case}: chi2 {stat:.1f} df {df} p {pv:.3f} survivors {(probs > 0).sum()}")
    assert pv > 1e-4, f"chi2 {stat:.1f} df {df} p {pv:.2e}"


@pytest.mark.parametrize("case", range(len(DIST_CASES)))
def test_distribution_speculative(case):
    """2 rows/request, fixed draft d: P(first token) = p0, P(accept) = p0(d), second token | accept ~ p1 (d counted
    as output for row 1's penalties)."""
    vocab = 4096
    p = DIST_CASES[case]
    n = 30000
    gen = torch.Generator(device=DEV).manual_seed(200 + case)
    peaks = torch.randint(0, vocab, (12,), generator=gen, device=DEV)
    rows = torch.randn(2, vocab, device=DEV, generator=gen) * 0.5
    rows[:, peaks] += torch.linspace(3.0, 0.0, 12, device=DEV) + math.log(vocab) - 3.0
    rows = rows.to(torch.bfloat16)
    out_set, prompt_set = {int(peaks[5])}, {int(peaks[1])}
    p0 = target_probs(rows[0], p, out_set, prompt_set)
    d = int(peaks[1])  # moderately likely draft
    p1 = target_probs(rows[1], p, out_set | {d}, prompt_set)
    s = Sampler(n, vocab)
    rng = np.random.default_rng(10 + case)
    ps = [dict(p, seed=int(x)) for x in rng.integers(0, 2**63, n)]
    s.init_slots(np.arange(n), ps, [list(prompt_set)] * n, [list(out_set)] * n)
    logits = rows.repeat(n, 1)
    drafts = np.full((n, 1), d, np.int32)
    out, num = s.verify(logits, np.arange(n + 1) * 2, np.arange(n), [900] * n, drafts, 2)
    torch.cuda.synchronize()
    out, num = out.cpu().numpy(), num.cpu().numpy()
    first = out[:, 0]
    pv, stat, df = chi2_pvalue(np.bincount(first, minlength=vocab).astype(np.float64), p0, n)
    print(f"spec case={case}: first chi2 {stat:.1f} df {df} p {pv:.3f}; accept {np.mean(num == 2):.4f} vs "
          f"p0(d) {p0[d]:.4f}")
    assert pv > 1e-4, f"first token chi2 {stat:.1f} df {df} p {pv:.2e}"
    acc = num == 2
    z = (acc.sum() - n * p0[d]) / math.sqrt(n * p0[d] * (1 - p0[d]) + 1e-12)
    assert abs(z) < 4.5, f"acceptance {acc.mean():.4f} vs {p0[d]:.4f}"
    assert bool((first[acc] == d).all())
    if acc.sum() > 1000:
        pv, stat, df = chi2_pvalue(np.bincount(out[acc, 1], minlength=vocab).astype(np.float64), p1, int(acc.sum()))
        print(f"spec case={case}: second|accept chi2 {stat:.1f} df {df} p {pv:.3f}")
        assert pv > 1e-4, f"second token chi2 {stat:.1f} df {df} p {pv:.2e}"


def bucket_chi2(counts, probs, n, nb=40):
    """Chi-square over nb id-ordered buckets of the survivors (for near-uniform laws over many tokens)."""
    ids = np.nonzero(probs > 0)[0]
    edges = np.linspace(0, len(ids), min(len(ids), nb) + 1).astype(np.int64)
    bc = np.add.reduceat(counts[ids], edges[:-1])
    bp = np.add.reduceat(probs[ids], edges[:-1])
    return chi2_pvalue(bc, bp / bp.sum(), n)


@pytest.mark.parametrize("kind", ["flat", "near_flat"])
@pytest.mark.parametrize("p", [dict(temperature=1.0, top_k=0, top_p=0.3), dict(temperature=1.0, top_k=3000, top_p=1.0),
                               dict(temperature=1.0, top_k=100, top_p=0.335), dict(temperature=1.0, top_k=20),
                               dict(temperature=1.0, top_k=0, top_p=0.05), dict(temperature=1.0, top_k=1000, top_p=0.95),
                               dict(temperature=1.0, top_k=0, top_p=1.0)])
def test_distribution_flat(kind, p):
    """Constant (or randn*5e-4) logits at the real vocab: the survivors are the lowest ids (top-k count, or the
    shortest top-p prefix), sampled (near-)uniformly. top_p=0.05 rejects most proposals (further rounds). The top_p
    values avoid exact cumulative ties: the 1 <= top_k <= 256 path sums probabilities in FP32 like vLLM."""
    n = 6000
    gen = torch.Generator(device=DEV).manual_seed(31)
    row = torch.zeros(V, device=DEV) if kind == "flat" else torch.randn(V, device=DEV, generator=gen) * 5e-4
    row = row.to(torch.bfloat16)
    s = Sampler(n, V)
    rng = np.random.default_rng(5)
    s.init_slots(np.arange(n), [dict(p, seed=int(x)) for x in rng.integers(0, 2**63, n)], [[]] * n, [[]] * n)
    out, num = s.verify(row[None, :].expand(n, V).contiguous(), np.arange(n + 1), np.arange(n), [77] * n, None, 1)
    torch.cuda.synchronize()
    counts = np.bincount(out[:, 0].cpu().numpy(), minlength=V).astype(np.float64)
    probs = target_probs(row, p, set(), set())
    assert counts[probs == 0].sum() == 0, "sampled a non-survivor"
    pv, stat, df = bucket_chi2(counts, probs, n)
    print(f"{kind} {p}: survivors {(probs > 0).sum()} chi2 {stat:.1f} df {df} p {pv:.3f}")
    assert pv > 1e-4, f"chi2 {stat:.1f} df {df} p {pv:.2e}"


# ------------------------------------------------------------------ sampled MTP drafts


def draft_k(p, vocab):
    """Draft law support cap: min(top_k, DRAFT_K) for sampled drafts (T > 0, top-k on), 0 = argmax draft."""
    k = p.get("top_k", 0)
    k_on = 0 < k < vocab
    if not k_on and p.get("top_p", 1.0) <= 0:
        k, k_on = 1, True
    return min(k, DRAFT_K) if max(p.get("temperature", 1.0), 0.0) > 0 and k_on else 0


def ref_draft(row, p, out_set, prompt_set, prev, pos):
    """(draft token, law ids, law logq) of one draft pass, mirroring sample.draft."""
    x = ref_process(row, set(out_set) | set(prev), prompt_set, p)
    k = draft_k(p, x.numel())
    if k == 0:
        return int(torch.argmax(x)), [], np.zeros(0, np.float32)
    vals, idx, lse = ref_survivors(x, k, p.get("top_p", 1.0))
    if vals.numel() == 0:  # no finite token: token 0, one-hot law
        return 0, [], np.zeros(0, np.float32)
    ids = idx.cpu().numpy()
    v = vals.cpu().numpy().astype(np.float32)
    noised = v + gumbel_np(p.get("seed", 0) ^ DRAFT_SALT, pos, ids)
    best = noised.max()
    return int(ids[noised == best].min()), ids.tolist(), (v - lse).astype(np.float32)


def draft_law(row, p, out_set, prompt_set, prev):
    """Probability vector of the draft law (one-hot at the argmax for argmax drafts)."""
    x = ref_process(row, set(out_set) | set(prev), prompt_set, p)
    q = np.zeros(x.numel())
    k = draft_k(p, x.numel())
    if k == 0:
        q[int(torch.argmax(x))] = 1.0
        return q
    vals, idx, lse = ref_survivors(x, k, p.get("top_p", 1.0))
    q[idx.cpu().numpy()] = torch.exp(vals.double() - float(lse)).cpu().numpy()
    return q / q.sum()


DRAFT_PARAMS = PARAM_MIX + [dict(temperature=1.0, top_k=40, top_p=0.9, presence=1.5)]


@pytest.mark.parametrize("seed", [0, 1])
def test_draft_exact_vs_reference(seed):
    """4 draft passes (each counting the earlier drafts for the penalties): tokens and laws equal the reference."""
    gen = torch.Generator(device=DEV).manual_seed(40 + seed)
    rng = np.random.default_rng(seed)
    R = 2 * len(DRAFT_PARAMS) + 1
    k = MAXR - 1
    L = [make_logits(R, V, [torch.randint(0, V, (6,), generator=gen, device=DEV).tolist() for _ in range(R)],
                     gen=gen) for _ in range(k)]
    slots = np.arange(R, dtype=np.int32) + 2
    slots[5] = -1  # padding row
    params = [dict(DRAFT_PARAMS[r % len(DRAFT_PARAMS)], seed=int(rng.integers(0, 2**63))) for r in range(R)]
    prompts = [rng.integers(0, V, rng.integers(1, 2000)).tolist() for _ in range(R)]
    outputs = [rng.integers(0, V, rng.integers(0, 40)).tolist() for _ in range(R)]
    for r in range(R):  # the peaks are likely draws: put some of them in the history
        outputs[r] += torch.topk(L[0][r].float(), 3).indices[1:].tolist()
    base = rng.integers(100, 100000, R).astype(np.int32)
    s = Sampler(R + 4, V)
    live = [r for r in range(R) if slots[r] >= 0]
    s.init_slots(slots[live], [params[r] for r in live], [prompts[r] for r in live], [outputs[r] for r in live])
    s.enable_dq()
    prev = torch.zeros((k, R), dtype=torch.int32, device=DEV)
    for i in range(k):
        prev[i] = s.draft(L[i], i, slots, base + i, prev)
    torch.cuda.synchronize()
    got = prev.cpu().numpy()
    assert (got[:, 5] == 0).all()
    sampled = 0
    for r in live:
        for i in range(k):
            d, ids, lq = ref_draft(L[i][r], params[r], outputs[r], prompts[r], got[:i, r].tolist(), int(base[r]) + i)
            gids, glq = s.records(int(slots[r]), i)
            assert got[i, r] == d, (r, i, params[r], got[i, r], d)
            assert gids == ids, (r, i, gids, ids)
            assert np.allclose(glq, lq, atol=3e-5, rtol=0), (r, i, glq, lq)
            sampled += len(ids) > 1
    assert sampled > R  # most top-k rows have a non-trivial law


# Draft-mode parameter mix whose top_p never sits on a cumulative tie boundary of flat rows (k * top_p not an integer),
# where the fp32 kernel and the float64 reference could disagree on the kept prefix.
DRAFT_EDGE_PARAMS = [
    dict(temperature=1.0, top_k=20, top_p=0.93, presence=1.5),
    dict(temperature=0.7, top_k=50, top_p=1.0, repetition=1.3, presence=0.4),  # law capped at 32
    dict(temperature=1.0, top_k=1),
    dict(temperature=1.3, top_k=32, top_p=0.81),
    dict(temperature=1.0, top_k=7, top_p=0.33, presence=0.5),
    dict(temperature=1.0, top_k=5000, top_p=0.55),  # law capped at 32
    dict(temperature=0.0),
    dict(temperature=0.0, presence=1.5, repetition=1.3),
    dict(temperature=1.0, top_k=0, top_p=0.0),  # keeps 1 (as top_k = 1)
    dict(temperature=1.0, top_k=0, top_p=0.9),  # no top-k: argmax draft
]


@pytest.mark.parametrize("kind", ["flat", "integer", "near_flat", "clustered", "neg_inf", "one_valid", "all_nan"])
def test_draft_dense_rows_exact(kind):
    """Draft passes on rows that defeat value-based candidate selection: constant rows, few integer values (ties in
    value, broken by id), near-flat randn * 5e-4, the 40 largest tokens consecutive (one sub-block group), -inf / NaN
    stretches (fewer valid tokens than top_k), a single finite token, an all-NaN row. Every parameter mode incl. greedy
    rows with penalties: tokens and laws equal the reference."""
    gen = torch.Generator(device=DEV).manual_seed(77)
    rng = np.random.default_rng(3)
    params = list(DRAFT_EDGE_PARAMS)
    R = len(params)
    if kind == "flat":
        x = torch.zeros(R, V, device=DEV)
    elif kind == "integer":
        x = torch.randint(-3, 2, (R, V), device=DEV, generator=gen).float()
    elif kind == "near_flat":
        x = torch.randn(R, V, device=DEV, generator=gen) * 5e-4
    elif kind == "clustered":
        x = torch.randn(R, V, device=DEV, generator=gen)
        x[:, 1000:1040] = 6.0 + torch.rand(R, 40, device=DEV, generator=gen)
    elif kind == "neg_inf":
        x = torch.randn(R, V, device=DEV, generator=gen)
        x[:, 25:] = -math.inf
        x[:, 3:9] = math.nan
    elif kind == "one_valid":
        x = torch.full((R, V), -math.inf, device=DEV)
        x[:, V - 5] = 0.5
    else:
        x = torch.full((R, V), math.nan, device=DEV)
    k = 3
    L = [(x + (0 if i == 0 or kind in ("flat", "one_valid", "all_nan") else
               torch.randn(R, V, device=DEV, generator=gen) * 1e-3)).to(torch.bfloat16) for i in range(k)]
    slots = np.arange(R, dtype=np.int32) + 1
    params = [dict(p, seed=int(rng.integers(0, 2**63))) for p in params]
    prompts = [rng.integers(0, 30, rng.integers(1, 20)).tolist() for _ in range(R)]
    outputs = [rng.integers(0, 30, rng.integers(0, 10)).tolist() + [1001, 1003] for _ in range(R)]
    base = rng.integers(100, 100000, R).astype(np.int32)
    s = Sampler(R + 2, V)
    s.init_slots(slots, params, prompts, outputs)
    s.enable_dq()
    prev = torch.zeros((k, R), dtype=torch.int32, device=DEV)
    for i in range(k):
        prev[i] = s.draft(L[i], i, slots, base + i, prev)
    torch.cuda.synchronize()
    got = prev.cpu().numpy()
    for r in range(R):
        for i in range(k):
            d, ids, lq = ref_draft(L[i][r], params[r], outputs[r], prompts[r], got[:i, r].tolist(), int(base[r]) + i)
            gids, glq = s.records(int(slots[r]), i)
            assert got[i, r] == d, (kind, r, i, params[r], got[i, r], d)
            assert gids == ids, (kind, r, i, gids, ids)
            assert np.allclose(glq, lq, atol=3e-5, rtol=0), (kind, r, i, glq, lq)


@pytest.mark.parametrize("vocab", [1024, 2056, 24576, 262144])
def test_draft_vocab_sizes(vocab):
    """Draft passes at other vocabulary sizes: below one 8192-token prep chunk, a partial 8-token tail, a few
    chunks, and the largest vocabulary (2^18). Every parameter mode; half of the rows with integer values (ties
    broken by id). Tokens and laws equal the reference."""
    gen = torch.Generator(device=DEV).manual_seed(vocab)
    rng = np.random.default_rng(vocab)
    params = list(DRAFT_EDGE_PARAMS)
    R = 2 * len(params)
    k = 2
    L = []
    for i in range(k):
        x = torch.randn(R, vocab, device=DEV, generator=gen) * 2
        x[::2] = torch.round(x[::2])  # ties in value, broken by id
        L.append(x.to(torch.bfloat16))
    slots = np.arange(R, dtype=np.int32) + 1
    params = [dict(params[r % len(params)], seed=int(rng.integers(0, 2**63))) for r in range(R)]
    prompts = [rng.integers(0, vocab, 20).tolist() for _ in range(R)]
    outputs = [rng.integers(0, vocab, 8).tolist() for _ in range(R)]
    base = rng.integers(100, 100000, R).astype(np.int32)
    s = Sampler(R + 2, vocab)
    s.init_slots(slots, params, prompts, outputs)
    s.enable_dq()
    prev = torch.zeros((k, R), dtype=torch.int32, device=DEV)
    for i in range(k):
        prev[i] = s.draft(L[i], i, slots, base + i, prev)
    torch.cuda.synchronize()
    got = prev.cpu().numpy()
    for r in range(R):
        for i in range(k):
            d, ids, lq = ref_draft(L[i][r], params[r], outputs[r], prompts[r], got[:i, r].tolist(), int(base[r]) + i)
            gids, glq = s.records(int(slots[r]), i)
            assert got[i, r] == d, (vocab, r, i, params[r], got[i, r], d)
            assert gids == ids, (vocab, r, i, gids, ids)
            assert np.allclose(glq, lq, atol=3e-5, rtol=0), (vocab, r, i, glq, lq)


def run_sampled_batch(seed, params, rows_per_req, noise=0.4):
    """Drafts from sample.draft on perturbed target rows, then verification with their laws."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    num_reqs = len(rows_per_req)
    b = build_batch(num_reqs, rows_per_req, V, params, gen)
    s = Sampler(num_reqs + 8, V)
    s.init_slots(b["slots"], b["params"], b["prompts"], b["outputs"])
    s.enable_dq()
    k = MAXR - 1
    cu = b["cu"]
    prev = torch.zeros((k, num_reqs), dtype=torch.int32, device=DEV)
    for i in range(k):  # draft row i of request r: target row min(i, n_r - 1) + noise
        src = [cu[r] + min(i, rows_per_req[r] - 1) for r in range(num_reqs)]
        dl = (b["logits"][src].float() + noise * torch.randn(num_reqs, V, device=DEV, generator=gen))
        pos = b["kv"] - np.asarray(rows_per_req) + i
        prev[i] = s.draft(dl.to(torch.bfloat16), i, b["slots"], pos, prev)
    drafts = prev.t().contiguous()
    b["drafts"] = drafts.cpu().numpy()
    out, num = s.verify(b["logits"], cu, b["slots"], b["kv"], drafts, MAXR)
    torch.cuda.synchronize()
    out, num = out.cpu().numpy(), num.cpu().numpy()
    got = [out[r, :num[r]].tolist() for r in range(num_reqs)]
    recs = [[s.records(int(b["slots"][r]), j) for j in range(k)] for r in range(num_reqs)]
    return b, got, recs


@pytest.mark.parametrize("seed", [0, 1])
def test_verify_sampled_drafts_vs_reference(seed):
    num_reqs = 3 * len(DRAFT_PARAMS)
    rows = [MAXR] * num_reqs
    rows[1] = 1
    rows[9] = 3
    b, got, recs = run_sampled_batch(seed, DRAFT_PARAMS, rows)
    bad = []
    for r in range(num_reqs):
        lo, hi = b["cu"][r], b["cu"][r + 1]
        ref = ref_request([b["logits"][i] for i in range(lo, hi)], b["drafts"][r].tolist(), b["params"][r],
                          set(b["outputs"][r]), set(b["prompts"][r]), int(b["kv"][r]) - (hi - lo), recs[r])
        if not same(got[r], ref):
            bad.append((r, b["params"][r], got[r], ref))
    assert not bad, f"{len(bad)} mismatches: {bad[:4]}"
    assert sum(len(t) - 1 for t in got) >= num_reqs, "drafts should be accepted"
    assert sum(len(rc[0][0]) > 1 for rc in recs) >= num_reqs // 3, "sampled laws expected"


def test_verify_sampled_drafts_flat_rows():
    """Constant target logits for top-k rows that need the full-row cut (top_k > 4096 and flat): the residual pass
    leaves out the support of q and finalize adds it with its residual weights."""
    params = [dict(temperature=1.0, top_k=5000, top_p=1.0), dict(temperature=1.0, top_k=20, top_p=0.95, presence=1.5),
              dict(temperature=0.8, top_k=8000, top_p=0.5, presence=0.5)]
    num_reqs = 12
    gen = torch.Generator(device=DEV).manual_seed(77)
    b = build_batch(num_reqs, [MAXR] * num_reqs, V, params, gen)
    b["logits"] = torch.zeros_like(b["logits"])
    b["logits"][:, :64] = 0.5  # q's support likely here
    s = Sampler(num_reqs + 8, V)
    s.init_slots(b["slots"], b["params"], b["prompts"], b["outputs"])
    s.enable_dq()
    prev = torch.zeros((MAXR - 1, num_reqs), dtype=torch.int32, device=DEV)
    dl = b["logits"][b["cu"][:-1]].clone()
    dl[:, :64] = torch.randn(num_reqs, 64, device=DEV, generator=gen).to(torch.bfloat16) + 3.0
    for i in range(MAXR - 1):
        prev[i] = s.draft(dl, i, b["slots"], b["kv"] - MAXR + i, prev)
    drafts = prev.t().contiguous()
    out, num = s.verify(b["logits"], b["cu"], b["slots"], b["kv"], drafts, MAXR)
    torch.cuda.synchronize()
    out, num, dr = out.cpu().numpy(), num.cpu().numpy(), drafts.cpu().numpy()
    for r in range(num_reqs):
        lo, hi = b["cu"][r], b["cu"][r + 1]
        recs = [s.records(int(b["slots"][r]), j) for j in range(MAXR - 1)]
        ref = ref_request([b["logits"][i] for i in range(lo, hi)], dr[r].tolist(), b["params"][r],
                          set(b["outputs"][r]), set(b["prompts"][r]), int(b["kv"][r]) - MAXR, recs)
        assert out[r, :num[r]].tolist() == ref, (r, b["params"][r], out[r, :num[r]], ref)


SPEC_SAMPLED_CASES = [
    dict(temperature=1.0, top_k=20, top_p=0.95, presence=1.5),  # benchmark default
    dict(temperature=0.7, top_k=20, top_p=0.9, repetition=1.3),
    dict(temperature=1.0, top_k=50, top_p=1.0),  # draft law capped at 32 tokens
    dict(temperature=0.8, top_k=600, top_p=1.0, presence=0.7),  # exact top-k target path
    dict(temperature=1.0, top_k=5000, top_p=0.8, presence=0.5),  # full-row cut target path
    dict(temperature=1.5, top_k=0, top_p=0.9, repetition=1.3),  # top-p only: argmax drafts
    dict(temperature=1.0, top_k=0, top_p=1.0),  # full vocab: argmax drafts
]


def _dist_rows(gen, vocab, n_rows):
    peaks = torch.randint(0, vocab, (16,), generator=gen, device=DEV)
    rows = torch.randn(n_rows, vocab, device=DEV, generator=gen) * 0.5
    rows[:, peaks] += torch.linspace(3.0, 0.0, 16, device=DEV) + math.log(vocab) - 3.0
    return rows, peaks


@pytest.mark.parametrize("case", range(len(SPEC_SAMPLED_CASES)))
def test_distribution_sampled_drafts(case):
    """3 target rows / 2 sampled drafts per request, n requests with their own seeds: draft d1 ~ q1, first token ~
    p0, P(accept d1) = sum min(p0, q1), and given first token t (accepted): second token ~ p1(.|t) and
    P(accept d2) = sum min(p1, q2) (d1 = t counts for both laws' penalties)."""
    vocab = 8192
    p = SPEC_SAMPLED_CASES[case]
    n = 30000
    gen = torch.Generator(device=DEV).manual_seed(300 + case)
    rows, peaks = _dist_rows(gen, vocab, 3)
    drows = rows[:2] + 0.6 * torch.randn(2, vocab, device=DEV, generator=gen)  # draft rows: perturbed target
    rows, drows = rows.to(torch.bfloat16), drows.to(torch.bfloat16)
    out_set, prompt_set = {int(peaks[5])}, {int(peaks[1])}
    s = Sampler(n, vocab)
    rng = np.random.default_rng(20 + case)
    ps = [dict(p, seed=int(x)) for x in rng.integers(0, 2**63, n)]
    s.init_slots(np.arange(n), ps, [list(prompt_set)] * n, [list(out_set)] * n)
    s.enable_dq(2)
    slots = dev_i32(np.arange(n))
    pos0 = 1000
    prev = torch.zeros((2, n), dtype=torch.int32, device=DEV)
    prev[0] = s.draft(drows[0:1].expand(n, vocab).contiguous(), 0, slots, np.full(n, pos0), prev)
    prev[1] = s.draft(drows[1:2].expand(n, vocab).contiguous(), 1, slots, np.full(n, pos0 + 1), prev)
    drafts = prev.t().contiguous()
    out, num = s.verify(rows.repeat(n, 1), np.arange(n + 1) * 3, slots, np.full(n, pos0 + 3), drafts, 3)
    torch.cuda.synchronize()
    out, num, d = out.cpu().numpy(), num.cpu().numpy(), drafts.cpu().numpy()
    q1 = draft_law(drows[0], p, out_set, prompt_set, [])
    p0 = target_probs(rows[0], p, out_set, prompt_set)
    msg = [f"spec-sampled case={case}"]
    if (q1 > 0).sum() > 1:
        pv, stat, df = chi2_pvalue(np.bincount(d[:, 0], minlength=vocab).astype(np.float64), q1, n)
        msg.append(f"d1 chi2 {stat:.1f} df {df} p {pv:.3f}")
        assert pv > 1e-4, f"draft chi2 {stat:.1f} df {df} p {pv:.2e}"
    else:
        assert (d[:, 0] == int(np.argmax(q1))).all()
    first = out[:, 0]
    pv, stat, df = chi2_pvalue(np.bincount(first, minlength=vocab).astype(np.float64), p0, n)
    msg.append(f"first chi2 {stat:.1f} df {df} p {pv:.3f}")
    assert pv > 1e-4, f"first token chi2 {stat:.1f} df {df} p {pv:.2e}"
    acc = num >= 2
    assert bool((first[acc] == d[acc, 0]).all())
    pa = float(np.minimum(p0, q1).sum())
    z = (acc.sum() - n * pa) / math.sqrt(n * pa * (1 - pa) + 1e-12)
    msg.append(f"accept1 {acc.mean():.4f} vs {pa:.4f}")
    assert abs(z) < 4.5, f"acceptance {acc.mean():.4f} vs sum min(p, q) {pa:.4f}"
    t = int(np.bincount(first[acc], minlength=vocab).argmax()) if acc.any() else -1
    sel = acc & (first == t)
    if sel.sum() > 1000:
        p1 = target_probs(rows[1], p, out_set | {t}, prompt_set)
        q2 = draft_law(drows[1], p, out_set, prompt_set, [t])
        pv, stat, df = chi2_pvalue(np.bincount(out[sel, 1], minlength=vocab).astype(np.float64), p1, int(sel.sum()))
        msg.append(f"second|t chi2 {stat:.1f} df {df} p {pv:.3f}")
        assert pv > 1e-4, f"second token chi2 {stat:.1f} df {df} p {pv:.2e}"
        acc2 = num[sel] >= 3
        pa2 = float(np.minimum(p1, q2).sum())
        z = (acc2.sum() - sel.sum() * pa2) / math.sqrt(sel.sum() * pa2 * (1 - pa2) + 1e-12)
        msg.append(f"accept2|t {acc2.mean():.4f} vs {pa2:.4f}")
        assert abs(z) < 4.5, f"acceptance 2 {acc2.mean():.4f} vs {pa2:.4f}"
    print("; ".join(msg))


@pytest.mark.parametrize("p", [dict(temperature=1.0, top_k=20, top_p=0.95, presence=1.5),
                               dict(temperature=0.7, top_k=20, top_p=0.9, repetition=1.3, presence=0.5)])
def test_draft_parity_accepts_all(p):
    """Draft rows equal to the target rows: q == p (same transform, drafts counted for the penalties), so every
    draft is accepted up to float rounding."""
    vocab = 8192
    n = 4000
    gen = torch.Generator(device=DEV).manual_seed(55)
    rows, peaks = _dist_rows(gen, vocab, 3)
    rows = rows.to(torch.bfloat16)
    s = Sampler(n, vocab)
    rng = np.random.default_rng(3)
    s.init_slots(np.arange(n), [dict(p, seed=int(x)) for x in rng.integers(0, 2**63, n)], [[int(peaks[2])]] * n,
                 [[int(peaks[0])]] * n)
    s.enable_dq(2)
    slots = dev_i32(np.arange(n))
    prev = torch.zeros((2, n), dtype=torch.int32, device=DEV)
    for i in range(2):
        prev[i] = s.draft(rows[i:i + 1].expand(n, vocab).contiguous(), i, slots, np.full(n, 500 + i), prev)
    out, num = s.verify(rows.repeat(n, 1), np.arange(n + 1) * 3, slots, np.full(n, 503), prev.t().contiguous(), 3)
    torch.cuda.synchronize()
    frac = float((num == 3).float().mean())
    print(f"parity {p}: all accepted {frac:.5f}")
    assert frac >= 0.999


# ------------------------------------------------------------------ engine draft-count transitions

# Drafts per step (`StepPlan::num_draft` under --spec-tiers): falls and rises, so a step often may verify fewer drafts
# than its own count because its sequences hold drafts of a smaller earlier pass.
TRANSITION_KS = [4, 1, 4, 2, 3, 4, 1, 4, 4]


def run_draft_transitions(p, n, pad, vocab=4096, seed=0):
    """The executor's draft flow over len(TRANSITION_KS) steps on the real kernels, n independent requests: a slot
    buffer (`slot_drafts`) and the per-slot laws are left behind by the slots' previous occupants; step 0 is the
    prompt-finishing sample (no drafts held: one row, as for a one-token prompt tail); every step verifies through
    engine.fill_drafts from the slot buffer, commits, and runs k draft passes (sample.draft at the
    executor's positions) stored with engine.store_drafts. The draft count verified is min(k, drafts held) as
    the scheduler plans it; `pad` instead verifies k rows (vLLM before aae3a007: rows padded with slots the latest
    draft pass did not propose). Target and draft logits depend only on the absolute position and there are no
    penalties, so in exact speculative sampling the committed tokens are independent with the target law of their
    position. Returns (committed [n, npos] int64, -1 = not reached; target rows; positions every request reached)."""
    gen = torch.Generator(device=DEV).manual_seed(500 + seed)
    k_max = MAXR - 1
    npos = len(TRANSITION_KS) * MAXR + MAXR + 1
    peaks = torch.randint(0, vocab, (24,), generator=gen, device=DEV)
    tgt = torch.randn(npos, vocab, device=DEV, generator=gen) * 0.5
    tgt[:, peaks] += torch.rand(npos, 24, device=DEV, generator=gen) * 3.0 + math.log(vocab) - 3.0
    drf = tgt + 0.7 * torch.randn(npos, vocab, device=DEV, generator=gen)
    old = tgt.flip(0) + 0.7 * torch.randn(npos, vocab, device=DEV, generator=gen)
    tgt, drf, old = tgt.to(torch.bfloat16), drf.to(torch.bfloat16), old.to(torch.bfloat16)
    x0 = 777  # absolute position of each request's last prompt token
    rng = np.random.default_rng(seed)
    s = Sampler(n, vocab)
    s.enable_dq(k_max)
    slot_ids = np.arange(n)
    slots = dev_i32(slot_ids)
    slot_drafts = torch.zeros((n, k_max), dtype=torch.int32, device=DEV)

    def draft_pass(k, start, rows):
        # Pass i of a request whose last committed token sits at x0 + start: query/key x0 + start + i, the draft
        # for position x0 + start + 1 + i (the key of the verify row that will check it).
        prev = torch.zeros((k, n), dtype=torch.int32, device=DEV)
        for i in range(k):
            prev[i] = s.draft(rows[start + 1 + i].contiguous(), i, slots, (x0 + start + i).to(torch.int32), prev)
        engine.store_drafts(slot_drafts=ptr(slot_drafts), ld_slot_drafts=k_max, drafts=ptr(prev), slots=ptr(slots),
                            num_seqs=n, num_drafts=k, stream=stream())

    # Previous occupants: own seeds, other draft rows; their 4 drafts and laws stay in the slots.
    s.init_slots(slot_ids, [dict(p, seed=int(x)) for x in rng.integers(0, 2**63, n)], [[1]] * n)
    start = torch.zeros(n, dtype=torch.long, device=DEV)
    draft_pass(k_max, start, old)
    # The requests under test take over the slots (slot init leaves the slot buffer and the laws alone).
    s.init_slots(slot_ids, [dict(p, seed=int(x)) for x in rng.integers(0, 2**63, n)], [[1]] * n)
    committed = torch.full((n, npos), -1, dtype=torch.long, device=DEV)
    rows_n = torch.arange(n, device=DEV)
    held = 0
    for k in TRANSITION_KS:
        nv = k if pad else min(k, held)
        q = nv + 1
        ids = torch.zeros((n, q), dtype=torch.int32, device=DEV)
        engine.fill_drafts(ids=ptr(ids), slot_drafts=ptr(slot_drafts), ld_slot_drafts=k_max, slots=ptr(slots),
                           num_decodes=n, q_len=q, stream=stream())
        rows = tgt[(start[:, None] + 1 + torch.arange(q, device=DEV)).reshape(-1)]
        drafts = ids[:, 1:].contiguous() if nv > 0 else None
        out, num = s.verify(rows, dev_i32(np.arange(n + 1) * q), slots, (x0 + start + q).to(torch.int32), drafts, q)
        out, num = out.long(), num.long()
        assert bool(((num >= 1) & (num <= q)).all())
        for j in range(q):
            m = num > j
            committed[rows_n[m], start[m] + 1 + j] = out[m, j]
        start = start + num
        draft_pass(k, start, drf)
        held = k
    torch.cuda.synchronize()
    reached = int(start.min())
    return committed.cpu().numpy(), tgt, reached


def transition_stats(p, committed, tgt, reached):
    """(worst per-position chi-square p-value, z of the pairwise match count) over positions 1..reached."""
    n = committed.shape[0]
    vocab = tgt.shape[1]
    probs = [None] + [target_probs(tgt[x], p, set(), set()) for x in range(1, reached + 1)]
    worst = 1.0
    for x in range(1, reached + 1):
        pv, _, _ = chi2_pvalue(np.bincount(committed[:, x], minlength=vocab).astype(np.float64), probs[x], n)
        worst = min(worst, pv)
    # Independence across positions: equal tokens at positions x < y happen with probability sum_v p_x(v) p_y(v).
    obs = exp = var = 0.0
    for x in range(1, reached + 1):
        for y in range(x + 1, reached + 1):
            e = float(np.dot(probs[x], probs[y]))
            obs += float((committed[:, x] == committed[:, y]).sum())
            exp += n * e
            var += n * e * (1 - e)
    return worst, (obs - exp) / math.sqrt(var)


@pytest.mark.parametrize("p", [dict(temperature=1.0, top_k=20, top_p=0.95),
                               dict(temperature=0.7, top_k=50, top_p=1.0)])  # draft law capped at 32 tokens
def test_distribution_draft_count_transitions(p):
    """Exactness of sampled drafts across the engine's draft-count transitions (prompt end -> first decode, draft
    count falling and rising under --spec-tiers, slots holding another request's drafts and laws): every committed
    position ~ the target law (chi-square) and positions independent (pairwise match count). Negative control: the
    same flow verifying k padded rows reads stale slot entries and fails the independence test."""
    n = 20000
    committed, tgt, reached = run_draft_transitions(p, n, pad=False)
    assert reached >= len(TRANSITION_KS), reached  # every step commits >= 1 token
    worst, z = transition_stats(p, committed, tgt, reached)
    tps = float((committed >= 0).sum(1).mean()) / len(TRANSITION_KS)
    print(f"transitions {p}: {tps:.2f} tokens/step, positions 1..{reached}, worst chi2 p {worst:.4f}, "
          f"pair-match z {z:.2f}")
    assert worst > 1e-4 / reached, f"chi2 p {worst:.2e}"
    assert abs(z) < 5, f"pairwise match z {z:.2f}"
    pc, ptgt, preached = run_draft_transitions(p, n, pad=True)
    pworst, pz = transition_stats(p, pc, ptgt, preached)
    print(f"padded control {p}: positions 1..{preached}, worst chi2 p {pworst:.2e}, pair-match z {pz:.2f}")
    assert pworst < 1e-6 or abs(pz) > 8, "padded verify rows should be detectably biased"


def test_draft_graph_capture_replay():
    """4 draft passes + verification with their laws, captured in one graph: same results as eager."""
    gen = torch.Generator(device=DEV).manual_seed(9)
    num_reqs = 16
    k = MAXR - 1
    b = build_batch(num_reqs, [MAXR] * num_reqs, V, DRAFT_PARAMS, gen)
    dl = [make_logits(num_reqs, V, gen=gen) for _ in range(k)]
    slots, kv, cu = dev_i32(b["slots"]), dev_i32(b["kv"]), dev_i32(b["cu"])
    pos = [dev_i32(b["kv"] - MAXR + i) for i in range(k)]
    s = Sampler(32, V)
    s.enable_dq()
    prev = torch.zeros((k, num_reqs), dtype=torch.int32, device=DEV)
    drafts = torch.zeros((num_reqs, k), dtype=torch.int32, device=DEV)

    def step(strm=None):
        for i in range(k):
            prev[i] = s.draft(dl[i], i, slots, pos[i], prev, strm=strm)
        drafts.copy_(prev.t())
        return s.verify(b["logits"], cu, slots, kv, drafts, MAXR, strm=strm)

    s.init_slots(b["slots"], b["params"], b["prompts"], b["outputs"])
    step()  # workspace, warm-up
    s.init_slots(b["slots"], b["params"], b["prompts"], b["outputs"])
    out, num = step()
    torch.cuda.synchronize()
    eager = (out.clone(), num.clone(), prev.clone(), s.dq_buf.clone())
    s.init_slots(b["slots"], b["params"], b["prompts"], b["outputs"])
    s.dq_buf.zero_()
    prev.zero_()
    torch.cuda.synchronize()
    st = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(st):
        with torch.cuda.graph(g, stream=st):
            out, num = step(strm=st.cuda_stream)
    s.init_slots(b["slots"], b["params"], b["prompts"], b["outputs"])
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(prev, eager[2]) and torch.equal(s.dq_buf, eager[3])
    assert torch.equal(num, eager[1]) and torch.equal(out, eager[0])
