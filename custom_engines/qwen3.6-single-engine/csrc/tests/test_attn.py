"""Tests for the attn area (q36k::attn, via _q36k.attn): torch references on dequantized FP8 KV.

Run on a GPU node:  PYTHONPATH=<dir of _q36k.abi3.so> python3 -m pytest -q csrc/tests/test_attn.py
"""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from q36k import BUNDLE_SM, attn, gemm, ptr, stream  # noqa: E402

HQ, HKV, D, ROT, PAGE = attn.NUM_Q_HEADS, attn.NUM_KV_HEADS, attn.HEAD_DIM, 64, attn.PAGE_TOKENS
QKV_DIM, OUT_DIM = attn.QKV_DIM, attn.OUT_DIM
SCALE = attn.SOFTMAX_SCALE
FP8 = torch.float8_e4m3fn
DEV = "cuda"

CONTEXT, GENERATION, KF = attn.PrefillTactic.Context, attn.PrefillTactic.Generation, attn.PrefillTactic.Kf
KF_STRIDE = 2057  # page-table stride the KF kernel is compiled for


def Plan(tactic=CONTEXT, sm_count=0):
    """A hand-made prefill plan (the context kernel by default; the KF fields zero)."""
    return attn.PrefillPlan(tactic, sm_count, 0, 0, 0, 0, 0, 0, 0, 0)


attn.init()

MAX_KV = 262144
WS_BYTES = attn.workspace_bytes(256, 5, MAX_KV)
WORKSPACE = torch.empty(WS_BYTES, dtype=torch.uint8, device=DEV)
attn.workspace_init(ptr(WORKSPACE), WS_BYTES, stream())


# ----------------------------------------------------------------------------------------------
# Batch construction helpers


class Batch:
    """Sequences with (q_len, kv_len) on a random, non-contiguous page assignment."""

    def __init__(self, q_lens, kv_lens, pad_tokens=0, seed=0, extra_pages=7, stride=None):
        g = torch.Generator().manual_seed(seed)
        self.q_lens, self.kv_lens = list(q_lens), list(kv_lens)
        self.B = len(q_lens)
        self.T_valid = sum(q_lens)
        self.T = self.T_valid + pad_tokens
        pages_per_seq = [math.ceil(k / PAGE) for k in kv_lens]
        self.num_pages = sum(pages_per_seq) + extra_pages
        perm = torch.randperm(self.num_pages, generator=g)
        self.stride = stride or max(max(pages_per_seq), 1) + 3
        pt = torch.full((self.B, self.stride), -1, dtype=torch.int32)
        o = 0
        for b, n in enumerate(pages_per_seq):
            pt[b, :n] = perm[o : o + n].to(torch.int32)
            o += n
        self.page_table = pt.to(DEV)
        cu = [0]
        for q in q_lens:
            cu.append(cu[-1] + q)
        self.cu = torch.tensor(cu, dtype=torch.int32, device=DEV)
        self.kv = torch.tensor(kv_lens, dtype=torch.int32, device=DEV)
        pos = []
        for q, k in zip(q_lens, kv_lens):
            pos += list(range(k - q, k))
        pos += [0] * pad_tokens
        self.positions = torch.tensor(pos, dtype=torch.int32, device=DEV)

    def offset(self, first_seq):
        """Pointers for sequences [first_seq, B) (mixed-batch split)."""
        return (
            self.page_table[first_seq:],
            self.kv[first_seq:],
            self.cu[first_seq:],
            self.B - first_seq,
        )


def random_kv_cache(num_pages, seed=1):
    g = torch.Generator(device=DEV).manual_seed(seed)
    cache = torch.empty(num_pages, HKV, PAGE, 2 * D, dtype=FP8, device=DEV)
    for p0 in range(0, num_pages, 4096):  # bounded fp32 temporaries for big pools
        p1 = min(num_pages, p0 + 4096)
        cache[p0:p1] = torch.randn(p1 - p0, HKV, PAGE, 2 * D, device=DEV, generator=g).to(FP8)
    return cache


def gather_kv(cache, batch, b):
    """Dequantized K, V of sequence b: [HKV, kv_len, D] fp32."""
    n = batch.kv_lens[b]
    pages = batch.page_table[b, : math.ceil(n / PAGE)].long()
    kv = cache.index_select(0, pages).float()  # [n_pages, HKV, PAGE, 2D]
    kv = kv.permute(1, 0, 2, 3).reshape(HKV, -1, 2 * D)[:, :n]
    return kv[..., :D], kv[..., D:]


def ref_attention(q_fp8, cache, batch, seqs=None, v4=None):
    """fp32 causal attention over dequantized FP8 q/K/V (V from the FP4-V side pool `v4` if given). Returns [T, HQ*D]
    fp32 (rows of `seqs`)."""
    out = torch.zeros(batch.T, HQ, D, device=DEV)
    cu = batch.cu.tolist()
    for b in seqs if seqs is not None else range(batch.B):
        q0, q1, n = cu[b], cu[b + 1], batch.kv_lens[b]
        k, v = gather_kv(cache, batch, b)
        if v4 is not None:
            v = gather_v4(v4, batch, b)
        q = q_fp8[q0:q1].float().view(q1 - q0, HKV, HQ // HKV, D).permute(1, 0, 2, 3)
        prefix = n - (q1 - q0)
        rows = max(1, (1 << 24) // (n * HQ))
        for r0 in range(0, q1 - q0, rows):
            r1 = min(q1 - q0, r0 + rows)
            s = torch.einsum("hngd,hkd->hngk", q[:, r0:r1], k) * SCALE
            lim = prefix + torch.arange(r0, r1, device=DEV)
            mask = torch.arange(n, device=DEV)[None, :] > lim[:, None]
            s.masked_fill_(mask[None, :, None, :], float("-inf"))
            o = torch.einsum("hngk,hkd->hngd", torch.softmax(s, -1), v)
            out[q0 + r0 : q0 + r1] = o.permute(1, 0, 2, 3).reshape(r1 - r0, HQ, D)
    return out.view(batch.T, HQ * D)


def assert_close_attn(out, ref, rows, rel_l2=0.03, rel_max=0.03):
    """trtllm-gen multiplies FP8-quantized softmax probabilities by FP8 V, so errors are ~1e-2
    relative (relL2 over the rows; max |diff| relative to max |ref|)."""
    o, r = out[rows].float(), ref[rows]
    assert torch.isfinite(o).all()
    err = ((o - r).norm() / r.norm().clamp_min(1e-6)).item()
    mx = (o - r).abs().max().item() / r.abs().max().clamp_min(1e-6).item()
    if os.environ.get("Q36K_TEST_VERBOSE"):
        print(f" [relL2 {err:.4g} max|d|/max|ref| {mx:.4g}]", end="")
    assert err < rel_l2 and mx < rel_max, f"relL2 {err:.4g} max|d|/max|ref| {mx:.4g}"
    return err, mx


def valid_rows(batch, seqs):
    cu = batch.cu.tolist()
    return torch.cat([torch.arange(cu[b], cu[b + 1]) for b in seqs]).to(DEV)


def kv_skew(kv_lens):
    """The engine's kv_skew hint: max / mean KV length, rounded up."""
    return -(-max(kv_lens) * len(kv_lens) // sum(kv_lens))


def run_decode(out, q, cache, batch, first=0, last=None, max_q_len=5, max_kv=MAX_KV, skew=0):
    last = batch.B if last is None else last
    attn.decode(
        out=ptr(out), q_fp8=ptr(q), kv_cache=ptr(cache), num_pages=cache.shape[0],
        seqs=attn.PagedSeqs(ptr(batch.page_table[first:]), batch.stride, ptr(batch.kv[first:]), ptr(batch.cu[first:])),
        num_seqs=last - first, num_tokens=batch.T, max_q_len=max_q_len,
        max_kv_len=max_kv, kv_skew=skew, softmax_scale=attn.SOFTMAX_SCALE,
        workspace=ptr(WORKSPACE), workspace_bytes=WS_BYTES, stream=stream(),
    )


def decode_splits(nseq, max_q_len, max_kv=MAX_KV, skew=0):
    s = attn.decode_splits(nseq, max_q_len, max_kv, skew, WS_BYTES)
    assert s >= 1, s
    return s


STAGING = torch.empty(attn.prefill_plan_host_bytes(), dtype=torch.uint8, pin_memory=True)


def make_plan(batch, first, use_plan, kf=False):
    """Host plan for sequences [first, B); kf=True offers the KF kernel (and uploads its work list)."""
    plan = Plan()
    if use_plan:
        first_row = sum(batch.q_lens[:first])
        plan = attn.prefill_plan_make(
            host_staging=ptr(STAGING) if kf else None, q_lens=batch.q_lens[first:],
            kv_lens=batch.kv_lens[first:], first_row=first_row, page_table_stride=batch.stride,
            workspace_bytes=WS_BYTES)
        attn.prefill_plan_upload(plan, ptr(STAGING), ptr(WORKSPACE), WS_BYTES, stream())
        torch.cuda.current_stream().synchronize()  # STAGING is reused by the next plan
    return plan


def run_prefill(out, q, cache, batch, first=0, plan=None, max_q_len=None, max_kv=None):
    pt, kv, cu, n = batch.offset(first)
    max_q_len = max_q_len or max(batch.q_lens[first:])
    max_kv = max_kv or max(batch.kv_lens[first:])
    attn.prefill(
        out=ptr(out), q_fp8=ptr(q), kv_cache=ptr(cache), num_pages=cache.shape[0],
        seqs=attn.PagedSeqs(ptr(pt), batch.stride, ptr(kv), ptr(cu)), num_seqs=n, num_tokens=batch.T,
        max_q_len=max_q_len, max_kv_len=max_kv, plan=plan, softmax_scale=attn.SOFTMAX_SCALE,
        workspace=ptr(WORKSPACE), workspace_bytes=WS_BYTES, stream=stream(),
    )


def random_q(T, seed=2):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randn(T, HQ, D, device=DEV, generator=g).to(FP8)


# ----------------------------------------------------------------------------------------------
# Pre-attention op


def ref_prep(qkv, qw, kw, positions):
    """vLLM token-tile kernel numerics: returns q (bf16), k (bf16), v (bf16) post norm/rope."""
    T = qkv.shape[0]
    x = qkv.float()
    q = x[:, : HQ * 2 * D].view(T, HQ, 2, D)[:, :, 0]
    k = x[:, HQ * 2 * D : HQ * 2 * D + HKV * D].view(T, HKV, D)
    v = qkv[:, HQ * 2 * D + HKV * D :].view(T, HKV, D)
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, ROT, 2, dtype=torch.float32) / ROT))
    freqs = positions.cpu().float()[:, None] * inv_freq[None, :]
    cos = freqs.cos().to(torch.bfloat16).float().to(DEV)[:, None, :]
    sin = freqs.sin().to(torch.bfloat16).float().to(DEV)[:, None, :]

    def norm_rope(h, w):
        inv = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
        h = (h * inv * (w.float() + 1.0)).to(torch.bfloat16).float()
        x1, x2 = h[..., : ROT // 2], h[..., ROT // 2 : ROT]
        o1 = (x1 * cos - x2 * sin).to(torch.bfloat16).float()
        o2 = (x2 * cos + x1 * sin).to(torch.bfloat16).float()
        return torch.cat([o1, o2, h[..., ROT:]], -1).to(torch.bfloat16)

    return norm_rope(q, qw), norm_rope(k, kw), v


def kernel_prep(qkv, qw, kw, positions):
    """The prep kernels' own QK-norm / RoPE rows (attn_prep_kernel, prep_rk_kernel), bit for bit, on the GPU: per row
    the sum of squares in the kernels' order (lane l sums its 8 dims [8l, 8l+8) in order; products of bf16 values are
    exact in fp32, so fused or not), then the xor-butterfly warp_sum (16, 8, 4, 2, 1); rsqrtf(ss / 256 + 1e-6);
    bf16(x inv_rms (w + 1)); RoPE tables bf16(cos / sin(pos * (1 / powf(1e7, 2i / 64)))) in fp32; RoPE pairs
    bf16(x c -/+ p s) (exact products). Returns q, k (bf16) and v (bf16, untouched)."""
    T = qkv.shape[0]
    x = qkv.float()
    q = x[:, : HQ * 2 * D].view(T, HQ, 2, D)[:, :, 0]
    k = x[:, HQ * 2 * D : HQ * 2 * D + HKV * D].view(T, HKV, D)
    v = qkv[:, HQ * 2 * D + HKV * D :].view(T, HKV, D)
    expo = torch.arange(0, ROT, 2, dtype=torch.float32, device=DEV) / ROT
    inv_freq = 1.0 / torch.pow(torch.tensor(1e7, dtype=torch.float32, device=DEV), expo)
    freqs = positions.to(DEV).float()[:, None] * inv_freq[None, :]
    cos = freqs.cos().to(torch.bfloat16).float()[:, None, :]
    sin = freqs.sin().to(torch.bfloat16).float()[:, None, :]
    lane = torch.arange(32, device=DEV)

    def norm_rope(h, w):
        sq = (h * h).view(*h.shape[:-1], 32, 8)
        ss = torch.zeros(sq.shape[:-1], dtype=torch.float32, device=DEV)
        for i in range(8):
            ss = ss + sq[..., i]
        for m in (16, 8, 4, 2, 1):
            ss = ss + ss[..., lane ^ m]
        inv = torch.rsqrt(ss[..., :1] / D + torch.tensor(1e-6, dtype=torch.float32, device=DEV))
        h = ((h * inv) * (w.float() + 1.0)).to(torch.bfloat16).float()
        x1, x2 = h[..., : ROT // 2], h[..., ROT // 2 : ROT]
        o1 = (x1 * cos - x2 * sin).to(torch.bfloat16).float()
        o2 = (x2 * cos + x1 * sin).to(torch.bfloat16).float()
        return torch.cat([o1, o2, h[..., ROT:]], -1).to(torch.bfloat16)

    return norm_rope(q, qw), norm_rope(k, kw), v


def fp8_ulp_diff(a, b):
    """Max distance in e4m3 code points (same sign assumed for near-equal values)."""
    ai = a.view(torch.uint8).to(torch.int32)
    bi = b.view(torch.uint8).to(torch.int32)
    sa, sb = ai >> 7, bi >> 7
    ma, mb = ai & 0x7F, bi & 0x7F
    d = torch.where(sa == sb, (ma - mb).abs(), ma + mb)
    return d


@pytest.mark.parametrize("pad", [0, 3])
def test_prep(pad):
    q_lens = [5, 5, 1, 300, 129]
    kv_lens = [128, 70000, 1, 300, 262144]
    batch = Batch(q_lens, kv_lens, pad_tokens=pad, seed=3)
    g = torch.Generator(device=DEV).manual_seed(4)
    qkv = (torch.randn(batch.T, QKV_DIM, device=DEV, generator=g) * 3).to(torch.bfloat16)
    qw = (torch.randn(D, device=DEV, generator=g) * 0.3).to(torch.bfloat16)
    kw = (torch.randn(D, device=DEV, generator=g) * 0.3).to(torch.bfloat16)
    sentinel = 0x7E  # 448 in e4m3, never produced by the inputs at these magnitudes
    cache = torch.full((batch.num_pages, HKV, PAGE, 2 * D), sentinel, dtype=torch.uint8, device=DEV)
    q_out = torch.zeros(batch.T, HQ, D, dtype=FP8, device=DEV)
    attn.prep(
        q_fp8=ptr(q_out), kv_cache=ptr(cache), qkv=ptr(qkv), q_norm_w=ptr(qw), k_norm_w=ptr(kw),
        positions=ptr(batch.positions), page_table=ptr(batch.page_table), page_table_stride=batch.stride,
        cu_seqlens_q=ptr(batch.cu), num_seqs=batch.B, num_tokens=batch.T, v4_cache=None, stream=stream(),
    )
    torch.cuda.synchronize()
    rq, rk, rv = ref_prep(qkv, qw, kw, batch.positions)
    # bf16 rounding of slightly different fp32 rsqrt/sincos can flip one bf16 ulp, which moves the
    # e4m3 value by at most one code point (and only rarely).
    dq = fp8_ulp_diff(q_out, rq.to(FP8))
    assert dq.max() <= 1 and (dq > 0).float().mean() < 1e-3
    # KV cache contents at each valid token; sentinel everywhere else.
    expect = torch.full_like(cache, sentinel)
    cu = batch.cu.tolist()
    pos = batch.positions.tolist()
    pt = batch.page_table.cpu()
    for b in range(batch.B):
        for t in range(cu[b], cu[b + 1]):
            p = pos[t]
            page = pt[b, p // PAGE].item()
            expect[page, :, p % PAGE, :D] = rk[t].to(FP8).view(torch.uint8)
            expect[page, :, p % PAGE, D:] = rv[t].to(FP8).view(torch.uint8)
    written = expect != sentinel
    assert (cache[~written] == sentinel).all(), "prep wrote outside the step's KV slots"
    dk = fp8_ulp_diff(cache.view(FP8)[written], expect.view(FP8)[written])
    assert dk.max() <= 1 and (dk > 0).float().mean() < 1e-3


def test_gate():
    g = torch.Generator(device=DEV).manual_seed(5)
    T = 37
    qkv = (torch.randn(T, QKV_DIM, device=DEV, generator=g) * 4).to(torch.bfloat16)
    out = torch.randn(T, OUT_DIM, device=DEV, generator=g).to(torch.bfloat16)
    gate = qkv[:, : HQ * 2 * D].view(T, HQ, 2, D)[:, :, 1].reshape(T, OUT_DIM)
    ref = (out.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
    attn.gate(ptr(out), ptr(qkv), T, stream())
    torch.cuda.synchronize()
    assert (out.float() - ref.float()).abs().max() <= 2 ** -7 * ref.float().abs().max()


# ----------------------------------------------------------------------------------------------
# Decode / verify


DECODE_CASES = {
    # page boundaries around 128, q_len 1..5 ragged
    "boundaries": ([5, 5, 5, 4, 3, 2, 1, 5, 5], [5, 127, 128, 129, 255, 256, 257, 1000, 4096]),
    "single_long": ([5], [100_000]),
    "long_ragged": ([1, 2, 3, 4, 5, 5], [65_536, 3, 131_072, 70_001, 129, 262_144]),
}


@pytest.mark.parametrize("case", list(DECODE_CASES))
def test_decode(case):
    q_lens, kv_lens = DECODE_CASES[case]
    batch = Batch(q_lens, kv_lens, pad_tokens=2, seed=6)
    cache = random_kv_cache(batch.num_pages)
    q = random_q(batch.T)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    run_decode(out, q, cache, batch)
    torch.cuda.synchronize()
    ref = ref_attention(q, cache, batch)
    assert_close_attn(out, ref, valid_rows(batch, range(batch.B)))


@pytest.mark.parametrize("nseq", [64, 128, 256])
def test_decode_batch(nseq):
    g = torch.Generator().manual_seed(nseq)
    kv_lens = torch.randint(1000, 12000, (nseq,), generator=g).tolist()
    batch = Batch([5] * nseq, kv_lens, seed=7)
    cache = random_kv_cache(batch.num_pages)
    q = random_q(batch.T)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    for max_kv in (MAX_KV, max(kv_lens)):  # graph-bucket bound and exact bound
        out.zero_()
        run_decode(out, q, cache, batch, max_kv=max_kv)
        torch.cuda.synchronize()
        seqs = range(0, nseq, 9)
        assert_close_attn(out, ref_attention(q, cache, batch, seqs), valid_rows(batch, seqs))


@pytest.mark.parametrize("q_len", [5, 1])
def test_decode_ragged_long(q_len):
    """Serving shape: ~60 sequences with 30K-230K KV ordered longest first (the engine's decode order)
    at the graph bound max_kv (bandwidth-bound KV split)."""
    g = torch.Generator().manual_seed(11 + q_len)
    kv_lens = sorted(torch.randint(30_000, 230_000, (60,), generator=g).tolist(), reverse=True)
    kv_lens[-1] = 129  # one short sequence (fewer tiles than splits)
    batch = Batch([q_len] * len(kv_lens), kv_lens, seed=12)
    cache = random_kv_cache(batch.num_pages)
    q = random_q(batch.T)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    run_decode(out, q, cache, batch, max_q_len=q_len)
    torch.cuda.synchronize()
    seqs = [0, 1, 29, 58, 59]
    assert_close_attn(out, ref_attention(q, cache, batch, seqs), valid_rows(batch, seqs))


@pytest.mark.parametrize("q_len", [5, 1])
def test_decode_outlier(q_len):
    """One 262K sequence among 127 of 30-36K (max/mean ~7.5, above the default bound 4): its kv_skew
    hint raises the KV split toward the latency policy (the outlier's chunks are no longer the critical
    path); outputs are correct with and without the hint."""
    g = torch.Generator().manual_seed(21 + q_len)
    kv_lens = [MAX_KV] + sorted(torch.randint(30_000, 36_000, (127,), generator=g).tolist(), reverse=True)
    skew = kv_skew(kv_lens)
    assert skew >= 7
    B = len(kv_lens)
    default, hinted = decode_splits(B, q_len), decode_splits(B, q_len, skew=skew)
    latency = decode_splits(B, q_len, skew=1 << 20)  # an unbounded skew leaves the latency policy
    assert decode_splits(B, q_len, skew=3) == decode_splits(B, q_len, skew=4) == default
    assert default < hinted <= latency
    # The longest sequence's chunk stays within one SM's share of the batch: max_kv / S <= 2 sum / SMs,
    # i.e. S >= skew x SMs / grid with grid = 2 B CTAs per split (q tiles x kv heads x B).
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    assert hinted >= min(latency, math.ceil(skew * sms / (2 * B)))
    batch = Batch([q_len] * B, kv_lens, seed=22)
    cache = random_kv_cache(batch.num_pages)
    q = random_q(batch.T)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    seqs = [0, 1, 64, 127]
    ref = ref_attention(q, cache, batch, seqs)
    for s in (0, skew):
        out.zero_()
        run_decode(out, q, cache, batch, max_q_len=q_len, skew=s)
        torch.cuda.synchronize()
        # FP8 P x V noise at every split (0144, S = 4 / 7 / 16: relL2 0.023-0.026, max 0.018-0.030 per sequence);
        # 128 rows of 33K-262K random KV put the max-element metric at the default bound's edge.
        assert_close_attn(out, ref, valid_rows(batch, seqs), rel_max=0.035)


def test_decode_graph_replay():
    """One captured decode graph serves new lengths/pages written into the same device buffers."""
    nseq = 32
    batch = Batch([5] * nseq, [20000] * nseq, seed=8)
    cache = random_kv_cache(batch.num_pages)
    q = random_q(batch.T)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run_decode(out, q, cache, batch)  # warm-up outside capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            run_decode(out, q, cache, batch)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.Generator().manual_seed(9)
    for it in range(3):
        q_lens = torch.randint(1, 6, (nseq,), generator=g).tolist()
        kv_lens = torch.randint(5, 20000, (nseq,), generator=g).tolist()
        new = Batch(q_lens, kv_lens, seed=10 + it)
        new.num_pages = batch.num_pages
        new.page_table = new.page_table % batch.num_pages  # still valid page ids
        w = min(new.stride, batch.stride)
        batch.page_table.fill_(0)
        batch.page_table[:, :w].copy_(new.page_table[:, :w])
        batch.kv.copy_(new.kv)
        batch.cu.copy_(new.cu)
        q.copy_(random_q(batch.T, seed=20 + it))
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        new.page_table = batch.page_table
        new.T = batch.T
        assert_close_attn(out, ref_attention(q, cache, new), valid_rows(new, range(nseq)))


# ----------------------------------------------------------------------------------------------
# Die-aware decode (attn.decode_dl)

assert WS_BYTES >= attn.decode_dl_workspace_bytes(256)


def run_decode_dl(out, q, cache, batch, max_q_len=8, sm_die=None, die_split=0, chunks=2, steal=1, scale=SCALE,
                  v4=None):
    attn.decode_dl(
        out=ptr(out), q_fp8=ptr(q), kv_cache=ptr(cache), num_pages=cache.shape[0], v4=ptr(v4),
        seqs=attn.PagedSeqs(ptr(batch.page_table), batch.stride, ptr(batch.kv), ptr(batch.cu)),
        sm_die=ptr(sm_die), num_seqs=batch.B, num_tokens=batch.T, max_q_len=max_q_len,
        die_split_page=die_split, chunks_per_sm=chunks, steal=bool(steal), softmax_scale=scale,
        workspace=ptr(WORKSPACE), workspace_bytes=WS_BYTES, stream=stream())


def poison_fp8_tails(cache, batch):
    """K and V bytes past each sequence's end in its last page := NaN (0x7F): masked keys must not reach the
    softmax or P V (0 x NaN)."""
    u8 = cache.view(torch.uint8)
    for b, n in enumerate(batch.kv_lens):
        if n % PAGE:
            u8[batch.page_table[b, n // PAGE].item(), :, n % PAGE:, :] = 0x7F


DL_CASES = dict(DECODE_CASES)
DL_CASES.update({
    "q8_q6": ([8, 6, 7, 1, 6, 8], [9, 300, 128 * 5, 70_000, 6, 129]),
    "one_short": ([1], [1]),
    "q6_mid": ([6] * 12, [40_000 + 997 * i for i in range(12)]),
})


@pytest.mark.parametrize("chunks", [1, 4])
@pytest.mark.parametrize("case", list(DL_CASES))
def test_decode_dl(case, chunks):
    q_lens, kv_lens = DL_CASES[case]
    batch = Batch(q_lens, kv_lens, pad_tokens=2, seed=16)
    cache = random_kv_cache(batch.num_pages, seed=3)
    poison_fp8_tails(cache, batch)
    q = random_q(batch.T, seed=4)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    run_decode_dl(out, q, cache, batch, max_q_len=max(q_lens), chunks=chunks)
    torch.cuda.synchronize()
    ref = ref_attention(q, cache, batch)
    assert_close_attn(out, ref, valid_rows(batch, range(batch.B)), rel_l2=0.01, rel_max=0.02)
    assert (out[batch.T_valid:] == 0).all(), "wrote padding rows"


@pytest.mark.parametrize("nseq", [60, 150, 256])
def test_decode_dl_batch(nseq):
    g = torch.Generator().manual_seed(100 + nseq)
    kv_lens = torch.randint(1000, 12000, (nseq,), generator=g).tolist()
    batch = Batch([6] * nseq, kv_lens, seed=nseq)
    cache = random_kv_cache(batch.num_pages, seed=5)
    poison_fp8_tails(cache, batch)
    q = random_q(batch.T, seed=6)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    run_decode_dl(out, q, cache, batch, max_q_len=6)
    torch.cuda.synchronize()
    seqs = list(range(0, nseq, max(1, nseq // 16)))
    assert_close_attn(out, ref_attention(q, cache, batch, seqs), valid_rows(batch, seqs), rel_l2=0.01, rel_max=0.02)


@pytest.mark.parametrize("chunks", [1, 2])
def test_decode_dl_masked_piece(chunks):
    """A piece that holds no key some rows may see: one q6 sequence of 80-87 pages + 1 token on interleaved KV (8-page
    chunks), so for one of the lengths kv head 0's last page (one token, past the causal limit of queries 0-4) is a
    piece of its own whatever the virtual pages the work split puts before each stream. Merged with the stream's other
    pieces (in row parts), those rows must ignore it (its row max is -inf)."""
    for pages in range(80, 88):
        batch = Batch([6], [pages * PAGE + 1], pad_tokens=2, seed=19)
        cache = random_kv_cache(batch.num_pages, seed=7)
        poison_fp8_tails(cache, batch)
        q = random_q(batch.T, seed=8)
        out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
        run_decode_dl(out, q, cache, batch, max_q_len=6, chunks=chunks)
        torch.cuda.synchronize()
        assert torch.isfinite(out.float()).all(), pages
        assert_close_attn(out, ref_attention(q, cache, batch), valid_rows(batch, [0]), rel_l2=0.01, rel_max=0.02)


def test_decode_dl_ragged_long_deterministic():
    """Serving-shaped verify batch (60 x q6, 30K-230K): split streams merge in a fixed order, so two launches
    agree bitwise; spot-checked against the reference."""
    g = torch.Generator().manual_seed(11)
    kv_lens = torch.randint(30_000, 230_000, (60,), generator=g).tolist()
    batch = Batch([6] * 60, kv_lens, seed=12)
    cache = random_kv_cache(batch.num_pages, seed=7)
    q = random_q(batch.T, seed=8)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    out2 = torch.zeros_like(out)
    run_decode_dl(out, q, cache, batch, max_q_len=6)
    run_decode_dl(out2, q, cache, batch, max_q_len=6)
    torch.cuda.synchronize()
    assert torch.equal(out, out2)
    seqs = [0, 17, 33, 59]
    assert_close_attn(out, ref_attention(q, cache, batch, seqs), valid_rows(batch, seqs), rel_l2=0.01, rel_max=0.02)


def test_decode_dl_graph_replay():
    """One captured graph serves new lengths, q_lens and pages (the KV split is derived on the device)."""
    nseq = 32
    batch = Batch([6] * nseq, [20000] * nseq, seed=18)
    cache = random_kv_cache(batch.num_pages)
    q = random_q(batch.T)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run_decode_dl(out, q, cache, batch, max_q_len=6)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            run_decode_dl(out, q, cache, batch, max_q_len=6)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.Generator().manual_seed(19)
    for it in range(3):
        q_lens = torch.randint(1, 7, (nseq,), generator=g).tolist()
        kv_lens = torch.randint(5, 20000, (nseq,), generator=g).tolist()
        new = Batch(q_lens, kv_lens, seed=30 + it)
        new.page_table = new.page_table % batch.num_pages
        w = min(new.stride, batch.stride)
        batch.page_table.fill_(0)
        batch.page_table[:, :w].copy_(new.page_table[:, :w])
        batch.kv.copy_(new.kv)
        batch.cu.copy_(new.cu)
        q.copy_(random_q(batch.T, seed=40 + it))
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        new.page_table = batch.page_table
        new.T = batch.T
        assert_close_attn(out, ref_attention(q, cache, new), valid_rows(new, range(nseq)), rel_l2=0.01, rel_max=0.02)


def die_batch(q_lens, kv_lens, spilled=(), seed=0, extra_pages=16, seq_dies=None):
    """Batch on a 2 x half page pool laid out as the engine's die-local KV (pages [0, half) on die 0, [half, 2 half)
    on die 1; half a multiple of 16 pages = 2 MiB VMM granules): striped, page i of every sequence from die i % 2's
    half; with seq_dies (per-sequence placement), all pages of sequence b from die seq_dies[b]'s half. Sequences in
    `spilled` take their pages (striped) or their pages after the first (per sequence) from the other die instead
    (correct, read remotely)."""
    batch = Batch(q_lens, kv_lens, seed=seed, extra_pages=0)
    need = [0, 0]
    for b, n in enumerate(kv_lens):
        p = math.ceil(n / PAGE)
        if seq_dies is not None:
            need[seq_dies[b]] += p
        else:
            need[0] += (p + 1) // 2
            need[1] += p // 2
    half = -(-(max(need) + extra_pages) // 16) * 16
    g = torch.Generator().manual_seed(seed + 1)
    free = [torch.randperm(half, generator=g).tolist(), (torch.randperm(half, generator=g) + half).tolist()]
    pt = torch.full((batch.B, batch.stride), -1, dtype=torch.int32)
    for b, n in enumerate(kv_lens):
        for i in range(math.ceil(n / PAGE)):
            if seq_dies is not None:
                d = seq_dies[b] ^ (1 if b in spilled and i > 0 else 0)
            else:
                d = (i & 1) ^ (1 if b in spilled else 0)
            pt[b, i] = free[d].pop() if free[d] else free[1 - d].pop()
    batch.page_table = pt.to(DEV)
    batch.num_pages = 2 * half
    return batch, half


def die_cache(half, seed=1):
    """FP8 KV pool [2 * half pages]: pages [0, half) in die 0's HBM, [half, 2 half) in die 1's."""
    from test_die import localized

    raw = localized(half * PAGE * HKV * 2 * D)
    cache = raw.view(FP8).view(2 * half, HKV, PAGE, 2 * D)
    cache.copy_(random_kv_cache(2 * half, seed=seed))
    cache._owner = raw._owner
    return cache


@pytest.mark.parametrize("per_seq", [False, True])
@pytest.mark.parametrize("steal", [0, 1])
@pytest.mark.parametrize("chunks", [1, 2, 4])
def test_decode_dl_dies(chunks, steal, per_seq):
    from test_die import domain_count, probe

    if domain_count() != 2:
        pytest.skip("needs a 2-die GPU")
    sm_die, _, _ = probe()
    g = torch.Generator().manual_seed(21 + chunks)
    nseq = 40
    kv_lens = torch.randint(100, 30_000, (nseq,), generator=g).tolist() + [1, 128, 129, 300]
    q_lens = torch.randint(1, 7, (nseq,), generator=g).tolist() + [1, 3, 6, 8]
    nseq += 4
    seq_dies = [b & 1 for b in range(nseq)] if per_seq else None
    batch, half = die_batch(q_lens, kv_lens, spilled=(5, 6), seed=22, seq_dies=seq_dies)
    cache = die_cache(half)
    poison_fp8_tails(cache, batch)
    q = random_q(batch.T, seed=23)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    split = half if per_seq else 0
    run_decode_dl(out, q, cache, batch, max_q_len=8, sm_die=sm_die, die_split=split, chunks=chunks, steal=steal)
    torch.cuda.synchronize()
    ref = ref_attention(q, cache, batch)
    assert_close_attn(out, ref, valid_rows(batch, range(nseq)), rel_l2=0.01, rel_max=0.02)
    # Repeatable (merge list and counters reset themselves), then the same lengths without the die table (one
    # queue): same values up to the KV split.
    out2 = torch.zeros_like(out)
    run_decode_dl(out2, q, cache, batch, max_q_len=8, sm_die=sm_die, die_split=split, chunks=chunks, steal=steal)
    torch.cuda.synchronize()
    assert torch.equal(out, out2)
    out2.zero_()
    run_decode_dl(out2, q, cache, batch, max_q_len=8, chunks=chunks)
    torch.cuda.synchronize()
    assert_close_attn(out2, ref, valid_rows(batch, range(nseq)), rel_l2=0.01, rel_max=0.02)


@pytest.mark.parametrize("q_len", [6, 1])
@pytest.mark.parametrize("nseq", [1, 2, 4, 8, 23])
def test_decode_tg_dies(nseq, q_len):
    """trtllm-gen decode (attn.decode) on the engine's die-localized, striped target pool: what the engine runs for
    decode batches below --die-attn-min-decoders in die mode (pages reached through the page table, incl. spilled
    sequences and page-boundary lengths)."""
    from test_die import domain_count

    if domain_count() != 2:
        pytest.skip("needs a 2-die GPU")
    g = torch.Generator().manual_seed(31 + nseq)
    kv_lens = torch.randint(30_000, 230_000, (nseq,), generator=g).tolist()
    if nseq > 1:  # shortest sequence at an edge: 129 tokens / 40 full pages / q_len tokens (first query sees 1 key)
        kv_lens[-1] = {2: 129, 4: 128 * 40, 8: q_len, 23: 129}[nseq]
    kv_lens = sorted(kv_lens, reverse=True)
    batch, half = die_batch([q_len] * nseq, kv_lens, spilled=(nseq - 1,) if nseq > 2 else (), seed=32)
    cache = die_cache(half)
    q = random_q(batch.T, seed=33)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    run_decode(out, q, cache, batch, max_q_len=q_len, skew=kv_skew(kv_lens))
    torch.cuda.synchronize()
    seqs = sorted({0, nseq // 2, nseq - 1})
    # sm_103a [23-1]: max|d|/max|ref| 0.0321 (relL2 0.025) on GB300, all from the 129-key sequence (one KV tile): the
    # kernel's e4m3 softmax probabilities (P x 448 rounded; a torch model of that matches the output to relL2 0.004 and
    # gives the same 0.0321), unchanged by the KV split (S = 1..32) and reduction mode. Same sm_100f cubin as Rubin, but
    # other data (torch sizes its CUDA RNG grid by the SM count): over 40 cache seeds on GB300 the metric exceeds 0.03
    # in 15% (max 0.034).
    rel_max = 0.035 if BUNDLE_SM == 103 and (nseq, q_len) == (23, 1) else 0.03
    assert_close_attn(out, ref_attention(q, cache, batch, seqs), valid_rows(batch, seqs), rel_max=rel_max)


# ----------------------------------------------------------------------------------------------
# Prefill / chunked prefill


PREFILL_CASES = {
    "fresh_ragged": ([1, 7, 128, 129, 300], [1, 7, 128, 129, 300]),
    "chunk_on_prefix": ([512, 1, 200], [70_000, 4097, 128 * 9 + 1]),
    "long_chunk": ([8192], [40_000]),
    "multi_long": ([2048, 1024, 64], [100_000, 66_000, 262_144]),
}


@pytest.mark.parametrize("use_plan", [False, True])
@pytest.mark.parametrize("case", list(PREFILL_CASES))
def test_prefill(case, use_plan):
    q_lens, kv_lens = PREFILL_CASES[case]
    batch = Batch(q_lens, kv_lens, pad_tokens=5, seed=11)
    cache = random_kv_cache(batch.num_pages)
    q = random_q(batch.T)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    plan = make_plan(batch, 0, use_plan)
    run_prefill(out, q, cache, batch, plan=plan)
    torch.cuda.synchronize()
    ref = ref_attention(q, cache, batch)
    assert_close_attn(out, ref, valid_rows(batch, range(batch.B)))


def test_prefill_generation_kernel_forced():
    """The generation-kernel prefill path with a forced split, on a long cached prefix."""
    batch = Batch([512, 300], [100_000, 50_000], seed=12)
    cache = random_kv_cache(batch.num_pages)
    q = random_q(batch.T)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    for splits in (1, 3):
        plan = Plan(GENERATION, splits * 2 * 32 * 2)  # splits x (32 tiles of 16 tokens x 2 kv heads x 2 seqs)
        out.zero_()
        run_prefill(out, q, cache, batch, plan=plan)
        torch.cuda.synchronize()
        assert_close_attn(out, ref_attention(q, cache, batch), valid_rows(batch, range(batch.B)))


@pytest.mark.parametrize("q_lens", [[1449], [1745, 300, 2033]])
def test_prefill_context_repeatable(q_lens):
    """Run-to-run determinism of the trtllm-gen context prefill kernel (the fresh-prompt path below the KF gate): 50
    launches on unchanged inputs agree bitwise. On w2u1g-lc-0082 this kernel (persistent and static scheduler) changed
    single (row, head) outputs at rows 25 mod 32 between launches on captured engine inputs (runs/det-bisect); random
    inputs need not hit that, so a failure here lists the (row, head) pairs to compare with that pattern."""
    batch = Batch(q_lens, q_lens, pad_tokens=5, seed=31)
    cache = random_kv_cache(batch.num_pages, seed=32)
    q = random_q(batch.T, seed=33)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    run_prefill(out, q, cache, batch)
    first = out.clone()
    bad = set()
    for _ in range(50):
        out.zero_()
        run_prefill(out, q, cache, batch)
        diff = (out != first).view(batch.T, HQ, D).any(-1).nonzero().tolist()
        bad.update((r, h) for r, h in diff)
    torch.cuda.synchronize()
    assert not bad, f"(row, head) outputs that changed between launches: {sorted(bad)[:16]}"
    assert_close_attn(first, ref_attention(q, cache, batch), valid_rows(batch, range(batch.B)))


KF_CASES = {
    "one_chunk": ([512], [40_000]),
    "ragged": ([1, 37, 128, 129, 2048], [4096, 5000, 70_000, 131_072, 100_000]),
    "mid_chunk": ([4096], [4096 + 32_768]),
    "long_chunk": ([8192], [8192 + 32_768]),
    "many_short": ([64] * 40, [4096 + 997 * i for i in range(40)]),
}
# GB300 plans KF only where trtllm-gen would run its generation kernel; this long chunk gets the context kernel there.
KF_GB300_CONTEXT = {"long_chunk"}


@pytest.mark.parametrize("case", [
    pytest.param(c, marks=pytest.mark.skipif(BUNDLE_SM == 103 and c in KF_GB300_CONTEXT,
                                             reason="GB300 plans the context kernel (test_prefill_kf_fallback)"))
    for c in KF_CASES])
def test_prefill_kf(case):
    q_lens, kv_lens = KF_CASES[case]
    batch = Batch(q_lens, kv_lens, pad_tokens=3, seed=21, stride=KF_STRIDE)
    cache = random_kv_cache(batch.num_pages)
    q = random_q(batch.T)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    plan = make_plan(batch, 0, True, kf=True)
    assert plan.tactic == KF, "KF prefill not selected (library built with Q36K_ATTN_KF=OFF?)"
    run_prefill(out, q, cache, batch, plan=plan)
    torch.cuda.synchronize()
    assert_close_attn(out, ref_attention(q, cache, batch), valid_rows(batch, range(batch.B)))
    assert (out[batch.T_valid:] == 0).all(), "KF wrote padding rows"


def test_prefill_kf_fallback():
    """KF is skipped for short KV (recipe gate), other page-table strides and without staging; on GB300 also where
    the trtllm-gen cost model picks the context kernel."""
    b = Batch([512], [3000], stride=KF_STRIDE)
    assert make_plan(b, 0, True, kf=True).tactic != KF
    b = Batch([512], [40_000])
    assert make_plan(b, 0, True, kf=True).tactic != KF
    b = Batch([512], [40_000], stride=KF_STRIDE)
    assert make_plan(b, 0, True, kf=False).tactic != KF
    if BUNDLE_SM == 103:
        for c in KF_GB300_CONTEXT:
            assert make_plan(Batch(*KF_CASES[c], stride=KF_STRIDE), 0, True, kf=True).tactic == CONTEXT


def test_prefill_plan_choice():
    def plan_for(q_lens, kv_lens):
        b = Batch(q_lens, kv_lens)
        return make_plan(b, 0, True)

    assert plan_for([8192], [9000]).tactic == CONTEXT  # not prefix dominated
    assert plan_for([512], [100_000]).tactic == GENERATION  # short chunk, long prefix


# ----------------------------------------------------------------------------------------------
# Mixed batch: decode seqs first, then prefill chunks; prep -> attention -> gate end to end.


@pytest.mark.parametrize("mode", ["context", "plan", "kf"])
def test_mixed_end_to_end(mode):
    q_lens = [5, 5, 3, 1, 512, 77, 1]
    kv_lens = [300, 66_000, 129, 128, 70_000, 4173, 4096]
    nd = 4
    batch = Batch(q_lens, kv_lens, pad_tokens=4, seed=13,
                  stride=KF_STRIDE if mode == "kf" else None)
    # Cache holds random history; prep overwrites this step's slots.
    cache = random_kv_cache(batch.num_pages, seed=14)
    g = torch.Generator(device=DEV).manual_seed(15)
    qkv = (torch.randn(batch.T, QKV_DIM, device=DEV, generator=g) * 2).to(torch.bfloat16)
    qw = (torch.randn(D, device=DEV, generator=g) * 0.2).to(torch.bfloat16)
    kw = (torch.randn(D, device=DEV, generator=g) * 0.2).to(torch.bfloat16)
    q = torch.zeros(batch.T, HQ, D, dtype=FP8, device=DEV)
    attn.prep(
        q_fp8=ptr(q), kv_cache=ptr(cache), qkv=ptr(qkv), q_norm_w=ptr(qw), k_norm_w=ptr(kw),
        positions=ptr(batch.positions), page_table=ptr(batch.page_table), page_table_stride=batch.stride,
        cu_seqlens_q=ptr(batch.cu), num_seqs=batch.B, num_tokens=batch.T, v4_cache=None, stream=stream(),
    )
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    run_decode(out, q, cache, batch, first=0, last=nd)
    plan = make_plan(batch, nd, mode != "context", kf=mode == "kf")
    assert (plan.tactic == KF) == (mode == "kf")
    run_prefill(out, q, cache, batch, first=nd, plan=plan)
    attn.gate(ptr(out), ptr(qkv), batch.T, stream())
    torch.cuda.synchronize()

    # Reference: K/V of the step from the torch prep reference written into a copy of the cache.
    rq, rk, rv = ref_prep(qkv, qw, kw, batch.positions)
    ref_cache = cache.clone()
    cu, pos, pt = batch.cu.tolist(), batch.positions.tolist(), batch.page_table.cpu()
    for b in range(batch.B):
        for t in range(cu[b], cu[b + 1]):
            p = pos[t]
            ref_cache[pt[b, p // PAGE].item(), :, p % PAGE, :D] = rk[t].to(FP8)
            ref_cache[pt[b, p // PAGE].item(), :, p % PAGE, D:] = rv[t].to(FP8)
    ref = ref_attention(rq.to(FP8), ref_cache, batch)
    gate = qkv[:, : HQ * 2 * D].view(batch.T, HQ, 2, D)[:, :, 1].reshape(batch.T, OUT_DIM)
    ref = ref * torch.sigmoid(gate.float())
    # sm_103a: max|d|/max|ref| 0.0399 (relL2 0.024) on GB300, from the e4m3 softmax probabilities of the q3 / 129-key
    # decode sequence's first row (0.031 before the gate, which scales the max|ref| row down more), unchanged by the
    # decode KV split. The random data differ from Rubin's (torch sizes its CUDA RNG grid by the SM count): over 60
    # cache / qkv seeds on GB300 the metric has median 0.022 and exceeds 0.03 in 5%; this draw is the largest.
    rel_max = 0.045 if BUNDLE_SM == 103 else 0.03
    assert_close_attn(out, ref, valid_rows(batch, range(batch.B)), rel_max=rel_max)


# ----------------------------------------------------------------------------------------------
# NVFP4 MTP-layer KV (attn.prep_kv4 / attn.decode_kv4)

KV4_HEAD, KV4_PAGE = attn.KV4_HEAD_BYTES, attn.KV4_PAGE_BYTES
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], device=DEV)
# K row t: logical 16-byte chunk c at c ^ (t & 7). V pair row p: chunk c at c ^ h(p & 3).
_SWZ = (torch.arange(8, device=DEV)[None, :] ^ (torch.arange(PAGE, device=DEV)[:, None] & 7)).long()
_HV = torch.tensor([0, 1, 4, 5], device=DEV)
_SWZV = (torch.arange(16, device=DEV)[None, :] ^ _HV[torch.arange(PAGE // 2, device=DEV) & 3][:, None]).long()
KV4_VOFF, KV4_KSOFF, KV4_VSOFF = PAGE * D // 2, PAGE * D, PAGE * D + PAGE * D // 16


def kv4_dequant(pages_u8):
    """[n, page_bytes] uint8 pages -> K, V fp32 [n, HKV, PAGE, D] (the q36k/attn.h KV4 layout)."""
    n = pages_u8.shape[0]
    blk = pages_u8[:, :KV4_PAGE].reshape(n, HKV, KV4_HEAD)

    def scales(off):
        sf = blk[..., off : off + PAGE * D // 16].reshape(n, HKV, PAGE, D // 16)
        return sf.view(FP8).float().repeat_interleave(16, -1)

    phys = blk[..., :KV4_VOFF].reshape(n, HKV, PAGE, 8, 16)
    b = torch.gather(phys, 3, _SWZ[None, None, :, :, None].expand(n, HKV, PAGE, 8, 16))
    b = b.reshape(n, HKV, PAGE, D // 2).long()
    k = torch.stack([E2M1[b & 15], E2M1[b >> 4]], -1).reshape(n, HKV, PAGE, D) * scales(KV4_KSOFF)
    phys = blk[..., KV4_VOFF:KV4_KSOFF].reshape(n, HKV, PAGE // 2, 16, 16)
    b = torch.gather(phys, 3, _SWZV[None, None, :, :, None].expand(n, HKV, PAGE // 2, 16, 16))
    b = b.reshape(n, HKV, PAGE // 2, D).long()
    v = torch.stack([E2M1[b & 15], E2M1[b >> 4]], 3).reshape(n, HKV, PAGE, D) * scales(KV4_VSOFF)
    return k, v


def kv4_quant_ref(x):
    """NVFP4 reference of x [..., D] (fp32): (codes [..., D] int, scale bytes [..., D/16] uint8)."""
    xb = x.reshape(*x.shape[:-1], D // 16, 16)
    s8 = (xb.abs().amax(-1) / 6.0).to(FP8)
    s = s8.float()
    y = torch.where(s[..., None] > 0, xb / s[..., None].clamp_min(1e-30), torch.zeros_like(xb))
    mag = E2M1[:8]
    a = y.abs().clamp(max=6.0)
    d = (a[..., None] - mag).abs()
    best = d.min(-1, keepdim=True).values
    cand = (d == best) & ((torch.arange(8, device=DEV) % 2) == 0)  # ties to the even code
    code = torch.where(cand.any(-1), cand.float().argmax(-1), d.argmin(-1))
    code = code + 8 * ((y < 0) & (code > 0)).long()
    return code.reshape(x.shape), s8.view(torch.uint8)


def random_kv4_cache(num_pages, page_bytes=KV4_PAGE, seed=11):
    """Random nibbles everywhere, e4m3 scales in [2^-3, 2^2] (sane magnitudes for K and V)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    cache = torch.randint(0, 256, (num_pages, page_bytes), dtype=torch.uint8, device=DEV, generator=g)
    blk = cache[:, :KV4_PAGE].view(num_pages, HKV, KV4_HEAD)
    sf = torch.randint(0x18, 0x48, (num_pages, HKV, 2 * PAGE * D // 16), dtype=torch.uint8, device=DEV, generator=g)
    blk[..., PAGE * D :] = sf
    return cache


def poison_tails(cache, batch):
    """Scales of the tokens past each sequence's end in its last page := NaN (0x7F): the kernel must mask
    them out, not just weight them by zero."""
    blk = cache[:, :KV4_PAGE].view(cache.shape[0], HKV, KV4_HEAD)
    for b, n in enumerate(batch.kv_lens):
        if n % PAGE:
            page = batch.page_table[b, n // PAGE].item()
            for off in (PAGE * D, PAGE * D + PAGE * D // 16):
                blk[page, :, off + (n % PAGE) * 16 : off + PAGE * 16] = 0x7F


def ref_attention_kv4(q_fp8, cache, batch, seqs=None):
    out = torch.zeros(batch.T, HQ, D, device=DEV)
    cu = batch.cu.tolist()
    for b in seqs if seqs is not None else range(batch.B):
        n = batch.kv_lens[b]
        pages = batch.page_table[b, : math.ceil(n / PAGE)].long()
        k, v = kv4_dequant(cache.index_select(0, pages))
        k = k.permute(1, 0, 2, 3).reshape(HKV, -1, D)[:, :n]
        v = v.permute(1, 0, 2, 3).reshape(HKV, -1, D)[:, :n]
        r = cu[b]
        q = q_fp8[r].float().view(HKV, HQ // HKV, D)
        s = torch.einsum("hgd,hkd->hgk", q, k) * SCALE
        out[r] = torch.einsum("hgk,hkd->hgd", torch.softmax(s, -1), v).reshape(HQ, D)
    return out.view(batch.T, HQ * D)


def kv4_ws():
    return max(WS_BYTES, attn.decode_kv4_workspace_bytes())


KV4_WS = torch.empty(kv4_ws(), dtype=torch.uint8, device=DEV)
attn.workspace_init(ptr(KV4_WS), KV4_WS.numel(), stream())
# attn.KV4_COUNTER_OFFSET / _BYTES: the arrival counters must be back to zero after every launch.
KV4_CTR = KV4_WS[attn.KV4_COUNTER_OFFSET : attn.KV4_COUNTER_OFFSET + attn.KV4_COUNTER_BYTES]


def run_decode_kv4(out, q, cache, batch, page_bytes=KV4_PAGE):
    attn.decode_kv4(
        out=ptr(out), q_fp8=ptr(q), kv_cache=ptr(cache), page_bytes=page_bytes,
        seqs=attn.PagedSeqs(ptr(batch.page_table), batch.stride, ptr(batch.kv), ptr(batch.cu)), num_seqs=batch.B,
        workspace=ptr(KV4_WS), workspace_bytes=KV4_WS.numel(), stream=stream(),
    )


@pytest.mark.parametrize("page_bytes", [KV4_PAGE, 131072])
def test_prep_kv4(page_bytes):
    q_lens = [5, 5, 1, 300, 129]
    kv_lens = [128, 70000, 1, 300, 262144]
    batch = Batch(q_lens, kv_lens, pad_tokens=3, seed=3)
    g = torch.Generator(device=DEV).manual_seed(4)
    qkv = (torch.randn(batch.T, QKV_DIM, device=DEV, generator=g) * 3).to(torch.bfloat16)
    qw = (torch.randn(D, device=DEV, generator=g) * 0.3).to(torch.bfloat16)
    kw = (torch.randn(D, device=DEV, generator=g) * 0.3).to(torch.bfloat16)
    sentinel = 0xA5
    cache = torch.full((batch.num_pages, page_bytes), sentinel, dtype=torch.uint8, device=DEV)
    q_out = torch.zeros(batch.T, HQ, D, dtype=FP8, device=DEV)
    attn.prep_kv4(
        q_fp8=ptr(q_out), kv_cache=ptr(cache), qkv=ptr(qkv), q_norm_w=ptr(qw), k_norm_w=ptr(kw),
        positions=ptr(batch.positions), page_table=ptr(batch.page_table), page_table_stride=batch.stride,
        cu_seqlens_q=ptr(batch.cu), num_seqs=batch.B, num_tokens=batch.T, page_bytes=page_bytes, stream=stream(),
    )
    torch.cuda.synchronize()
    rq, rk, rv = ref_prep(qkv, qw, kw, batch.positions)
    dq = fp8_ulp_diff(q_out, rq.to(FP8))
    assert dq.max() <= 1 and (dq > 0).float().mean() < 1e-3
    # Every written byte (codes, scales, swizzle) against the torch NVFP4 reference; untouched bytes
    # keep the sentinel. bf16 one-ulp flips of k (see test_prep) may move a code or a scale rarely.
    expect = torch.full_like(cache, sentinel)
    written = torch.zeros_like(cache, dtype=torch.bool)
    blk = expect[:, :KV4_PAGE].view(batch.num_pages, HKV, KV4_HEAD)
    wblk = written[:, :KV4_PAGE].view(batch.num_pages, HKV, KV4_HEAD)
    cu, pos, pt = batch.cu.tolist(), batch.positions.tolist(), batch.page_table.cpu()
    ck, sk = kv4_quant_ref(rk.float())
    cv, sv = kv4_quant_ref(rv.float())
    for b in range(batch.B):
        for t in range(cu[b], cu[b + 1]):
            p = pos[t]
            page, tok = pt[b, p // PAGE].item(), p % PAGE
            by = (ck[t, :, 0::2] | (ck[t, :, 1::2] << 4)).to(torch.uint8).view(HKV, 8, 16)
            phys = torch.empty_like(by)
            phys[:, _SWZ[tok]] = by
            blk[page, :, tok * 128 : tok * 128 + 128] = phys.view(HKV, 128)
            wblk[page, :, tok * 128 : tok * 128 + 128] = True
            # V: this token's nibble of every byte of its pair row; the partner nibble is untouched.
            pr, sh = tok // 2, 4 * (tok % 2)
            idx = (_SWZV[pr][:, None] * 16 + torch.arange(16, device=DEV)[None, :]).reshape(D)
            # logical byte i lives at physical position idx[i] of the pair row
            row = blk[page, :, KV4_VOFF + pr * D : KV4_VOFF + pr * D + D]
            cur = row[:, idx].long()
            new = (cur & (0xF0 >> sh)) | (cv[t].long() << sh)
            row[:, idx] = new.to(torch.uint8)
            wblk[page, :, KV4_VOFF + pr * D : KV4_VOFF + pr * D + D] = True
            for sf_off, s in ((KV4_KSOFF, sk), (KV4_VSOFF, sv)):
                blk[page, :, sf_off + tok * 16 : sf_off + tok * 16 + 16] = s[t]
                wblk[page, :, sf_off + tok * 16 : sf_off + tok * 16 + 16] = True
    assert (cache[~written] == sentinel).all(), "prep wrote outside the step's KV slots"
    # Element bytes compare with -0 (code 8) folded into +0; scale bytes exactly.
    is_row = torch.zeros(KV4_HEAD, dtype=torch.bool, device=DEV)
    is_row[:KV4_KSOFF] = True
    is_row = torch.cat([is_row.repeat(HKV), torch.zeros(page_bytes - KV4_PAGE, dtype=torch.bool, device=DEV)])
    is_row = is_row[None, :].expand_as(cache)

    def fold(x):
        lo, hi = x & 15, x >> 4
        return torch.where(lo == 8, 0, lo) | (torch.where(hi == 8, 0, hi) << 4)

    got = torch.where(is_row, fold(cache), cache)
    want = torch.where(is_row, fold(expect), expect)
    mism = (got[written] != want[written]).float().mean().item()
    assert mism < 2e-3, f"NVFP4 bytes differ from the reference: {mism:.2e}"
    # Dequantized values: within one e2m1 step of the bf16 inputs (|err| <= scale) at the written slots.
    kd, vd = kv4_dequant(cache)
    for b in range(batch.B):
        for t in range(cu[b], cu[b + 1]):
            p = pos[t]
            page, tok = pt[b, p // PAGE].item(), p % PAGE
            for deq, ref in ((kd, rk), (vd, rv)):
                x = ref[t].float()
                bound = (x.view(HKV, D // 16, 16).abs().amax(-1) / 6.0 * 1.07).repeat_interleave(16, -1)
                assert ((deq[page, :, tok] - x).abs() <= bound + 1e-6).all()


KV4_DECODE_CASES = {
    "boundaries": [1, 5, 127, 128, 129, 255, 256, 257, 1000, 4096],
    "single_long": [100_000],
    "pair": [150_000, 20_000],
    "long_ragged": [65_536, 3, 131_072, 70_001, 129, 262_144],
    "serving": None,  # 96 ragged 10K-200K, longest first
    # one (sequence, kv head) split over ~half the SMs (a long merge) next to tiny whole units
    "skewed": [262_144] + [100] * 7,
    "zero_len": [0, 3000, 0, 129, 0],  # kv_len 0: zero output
}


@pytest.mark.parametrize("page_bytes", [KV4_PAGE, 131072])
@pytest.mark.parametrize("case", list(KV4_DECODE_CASES))
def test_decode_kv4(case, page_bytes):
    kv_lens = KV4_DECODE_CASES[case]
    if kv_lens is None:
        g = torch.Generator().manual_seed(12)
        kv_lens = sorted(torch.randint(10_000, 200_000, (96,), generator=g).tolist(), reverse=True)
    # pad_tokens: q/out rows past the batch's rows (as the first MTP pass, which selects rows)
    batch = Batch([1] * len(kv_lens), kv_lens, pad_tokens=3, seed=6)
    cache = random_kv4_cache(batch.num_pages, page_bytes)
    poison_tails(cache, batch)
    q = random_q(batch.T)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    out[: batch.T_valid] = 7.0  # every row of the batch must be written
    run_decode_kv4(out, q, cache, batch, page_bytes)
    torch.cuda.synchronize()
    ref = ref_attention_kv4(q, cache, batch)
    # exact dequantization; f16 probabilities and the bf16 output only
    assert_close_attn(out, ref, valid_rows(batch, range(batch.B)), rel_l2=4e-3, rel_max=1e-2)
    assert (out[batch.T_valid :] == 0).all(), "rows past the batch must stay untouched"
    assert (KV4_CTR == 0).all(), "arrival counters must reset"
    first = out.clone()
    run_decode_kv4(out, q, cache, batch, page_bytes)
    torch.cuda.synchronize()
    assert torch.equal(out, first), "fixed merge order: bitwise reproducible"


def test_decode_kv4_selected_rows():
    """First-MTP-pass shape: q rows cu[b] are scattered over a larger q/out buffer."""
    kv_lens = [3000, 129, 70_000, 1]
    batch = Batch([1] * 4, kv_lens, seed=13)
    T = 40
    rows = [7, 0, 33, 12]
    batch.cu = torch.tensor(rows + [T], dtype=torch.int32, device=DEV)
    batch.T = T
    cache = random_kv4_cache(batch.num_pages)
    q = random_q(T)
    out = torch.zeros(T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    run_decode_kv4(out, q, cache, batch)
    torch.cuda.synchronize()
    ref = torch.zeros(T, OUT_DIM, device=DEV)
    for b, r in enumerate(rows):
        one = Batch([1], [kv_lens[b]], seed=0)
        one.page_table, one.cu, one.T = batch.page_table[b : b + 1], torch.tensor([0, 1], device=DEV), 1
        ref[r] = ref_attention_kv4(q[r : r + 1], cache, one)[0]
    assert_close_attn(out, ref, torch.tensor(rows, device=DEV), rel_l2=4e-3, rel_max=1e-2)
    others = torch.ones(T, dtype=torch.bool, device=DEV)
    others[rows] = False
    assert (out[others] == 0).all()


@pytest.mark.parametrize("nseq", [64, 256, 1024])
def test_decode_kv4_batch(nseq):
    g = torch.Generator().manual_seed(nseq)
    kv_lens = torch.randint(1, 6000, (nseq,), generator=g).tolist()
    batch = Batch([1] * nseq, kv_lens, seed=7)
    cache = random_kv4_cache(batch.num_pages)
    poison_tails(cache, batch)
    q = random_q(batch.T)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    run_decode_kv4(out, q, cache, batch)
    torch.cuda.synchronize()
    seqs = list(range(0, nseq, max(1, nseq // 48)))
    ref = ref_attention_kv4(q, cache, batch, seqs)
    assert_close_attn(out, ref, valid_rows(batch, seqs), rel_l2=4e-3, rel_max=1e-2)


def test_decode_kv4_graph_replay():
    """The work split is computed on the device: one captured graph serves new lengths."""
    nseq = 48
    batch = Batch([1] * nseq, [30000] * nseq, seed=8)
    cache = random_kv4_cache(batch.num_pages)
    q = random_q(batch.T)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run_decode_kv4(out, q, cache, batch)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            run_decode_kv4(out, q, cache, batch)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.Generator().manual_seed(9)
    for it, hi in enumerate((30000, 300, 30000)):
        kv_lens = torch.randint(1, hi, (nseq,), generator=g).tolist()
        new = Batch([1] * nseq, kv_lens, seed=10 + it)
        new.page_table = new.page_table % batch.num_pages
        w = min(new.stride, batch.stride)
        batch.page_table.fill_(0)
        batch.page_table[:, :w].copy_(new.page_table[:, :w])
        batch.kv.copy_(new.kv)
        q.copy_(random_q(batch.T, seed=20 + it))
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        new.page_table = batch.page_table
        assert_close_attn(out, ref_attention_kv4(q, cache, new), valid_rows(new, range(nseq)), rel_l2=4e-3,
                          rel_max=1e-2)


def test_kv4_end_to_end():
    """prep_kv4 + decode_kv4 vs fp32 attention on the unquantized bf16 K/V: the NVFP4 error itself
    (documented, loose bound) and the exact path on the dequantized cache."""
    kv_lens = [2000, 777, 129]
    batch = Batch(kv_lens, kv_lens, seed=14)  # fresh prompts: every KV token written by prep
    g = torch.Generator(device=DEV).manual_seed(15)
    qkv = (torch.randn(batch.T, QKV_DIM, device=DEV, generator=g) * 2).to(torch.bfloat16)
    qw = (torch.randn(D, device=DEV, generator=g) * 0.3).to(torch.bfloat16)
    kw = (torch.randn(D, device=DEV, generator=g) * 0.3).to(torch.bfloat16)
    cache = torch.zeros(batch.num_pages, KV4_PAGE, dtype=torch.uint8, device=DEV)
    q8 = torch.zeros(batch.T, HQ, D, dtype=FP8, device=DEV)
    attn.prep_kv4(
        q_fp8=ptr(q8), kv_cache=ptr(cache), qkv=ptr(qkv), q_norm_w=ptr(qw), k_norm_w=ptr(kw),
        positions=ptr(batch.positions), page_table=ptr(batch.page_table), page_table_stride=batch.stride,
        cu_seqlens_q=ptr(batch.cu), num_seqs=batch.B, num_tokens=batch.T, page_bytes=KV4_PAGE, stream=stream())
    # decode the last token of each sequence (as a draft pass would)
    last = Batch([1] * batch.B, kv_lens, seed=14)
    last.page_table = batch.page_table
    last_rows = (batch.cu[1:] - 1).to(torch.int32)
    last.cu = torch.cat([last_rows, batch.cu[-1:]]).to(torch.int32)
    last.T = batch.T
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    run_decode_kv4(out, q8, cache, last)
    torch.cuda.synchronize()
    rows = last_rows.long()
    assert_close_attn(out, ref_attention_kv4(q8, cache, last), rows, rel_l2=4e-3, rel_max=1e-2)
    rq, rk, rv = ref_prep(qkv, qw, kw, batch.positions)
    ref = torch.zeros(batch.T, OUT_DIM, device=DEV)
    cu = batch.cu.tolist()
    for b in range(batch.B):
        k, v = rk[cu[b] : cu[b + 1]].float(), rv[cu[b] : cu[b + 1]].float()  # [n, HKV, D]
        q = q8[cu[b + 1] - 1].float().view(HKV, HQ // HKV, D)
        s = torch.einsum("hgd,khd->hgk", q, k) * SCALE
        ref[cu[b + 1] - 1] = torch.einsum("hgk,khd->hgd", torch.softmax(s, -1), v).reshape(OUT_DIM)
    err, _ = assert_close_attn(out, ref, rows, rel_l2=0.2, rel_max=0.3)
    print(f" [NVFP4 KV vs bf16 KV: relL2 {err:.3f}]", end="")


# ----------------------------------------------------------------------------------------------
# FP4 KV-cache simulation (attn.prep_rto / attn.kv_sim; q36-engine --kv-sim)

SIM_2D, SIM_1D, SIM_NV = attn.KvSimFormat.Mxfp4TwoD, attn.KvSimFormat.Mxfp4OneD, attn.KvSimFormat.Nvfp4
SIM_K, SIM_V, SIM_KV = attn.KvParts.K, attn.KvParts.V, attn.KvParts.KV


def e4m3_rto(x):
    """fp32 -> e4m3 rounded to odd (truncate, set the lowest code bit if inexact), saturating."""
    rn = x.clamp(-448, 448).to(FP8)
    back = rn.float()
    code = rn.view(torch.uint8).to(torch.int32)
    inexact = (back != x) & (x.abs() < 448)
    mag = torch.where(inexact & (back.abs() > x.abs()), (code & 0x7F) - 1, code & 0x7F)
    return torch.where(inexact, (code & 0x80) | mag | 1, code).to(torch.uint8).view(FP8)


def e2m1_rne(y):
    a = y.abs().clamp(max=6.0)
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    return torch.copysign(torch.round(a / step) * step, y)


def fp4_round_ref(x, fmt):
    """FP4 rounding of a history x [n, HKV, D] fp32 (row 0 = position 0) as e4m3 (python/ref model.kv_fp4_round)."""
    n = x.shape[0]
    if fmt == SIM_NV:
        g = x.view(n, HKV, D // 16, 16)
        s = (g.abs().amax(-1, keepdim=True) / 6.0).clamp(max=448).to(FP8).float()
        return torch.where(s > 0, e2m1_rne(g / torch.where(s > 0, s, 1.0)) * s, 0.0).view_as(x).to(FP8)
    if fmt == SIM_1D:
        g = x.view(n, HKV, D // 32, 1, 32)
    else:
        pad = (-n) % 32
        g = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, pad)).view(-1, 32, HKV, D // 32, 32).permute(0, 2, 3, 1, 4)
    amax = g.abs().amax((-2, -1), keepdim=True)
    scale = torch.ldexp(torch.ones_like(amax), torch.frexp(amax)[1] - 3)
    q = torch.where(amax > 0, e2m1_rne(g / scale) * scale, 0.0)
    if fmt != SIM_1D:
        q = q.permute(0, 3, 1, 2, 4).reshape(-1, HKV, D)[:n]
    return q.reshape(x.shape).to(FP8)


def test_fp4_of_rto_equals_direct():
    """Rounding the e4m3 round-to-odd copy to the MXFP4 grids equals rounding the bf16 values (the reason prep_rto
    exists; plain e4m3 RN would double-round ~1/8 of the values)."""
    g = torch.Generator(device=DEV).manual_seed(21)
    x = (torch.randn(96, HKV, D, device=DEV, generator=g) * torch.rand(96, HKV, 1, device=DEV, generator=g) * 8)
    x = x.to(torch.bfloat16).float()
    for fmt in (SIM_2D, SIM_1D):
        direct = fp4_round_ref(x, fmt)
        assert torch.equal(fp4_round_ref(e4m3_rto(x).float(), fmt).view(torch.uint8), direct.view(torch.uint8))
        rn = fp4_round_ref(x.to(FP8).float(), fmt)
        assert (rn.view(torch.uint8) != direct.view(torch.uint8)).any()  # RN double rounding is visible


@pytest.mark.parametrize("parts", [SIM_V, SIM_KV])
def test_prep_rto(parts):
    """prep_rto = prep except that the K/V parts in `parts` are e4m3 rounded to odd."""
    q_lens, kv_lens = [5, 1, 300, 129], [128, 70000, 300, 4096]
    batch = Batch(q_lens, kv_lens, pad_tokens=2, seed=23)
    g = torch.Generator(device=DEV).manual_seed(24)
    qkv = (torch.randn(batch.T, QKV_DIM, device=DEV, generator=g) * 3).to(torch.bfloat16)
    qw = (torch.randn(D, device=DEV, generator=g) * 0.3).to(torch.bfloat16)
    kw = (torch.randn(D, device=DEV, generator=g) * 0.3).to(torch.bfloat16)
    outs = []
    for rto in (None, parts):
        cache = torch.zeros(batch.num_pages, HKV, PAGE, 2 * D, dtype=torch.uint8, device=DEV)
        q8 = torch.zeros(batch.T, HQ, D, dtype=FP8, device=DEV)
        args = dict(q_fp8=ptr(q8), kv_cache=ptr(cache), qkv=ptr(qkv), q_norm_w=ptr(qw), k_norm_w=ptr(kw),
                    positions=ptr(batch.positions), page_table=ptr(batch.page_table), page_table_stride=batch.stride,
                    cu_seqlens_q=ptr(batch.cu), num_seqs=batch.B, num_tokens=batch.T, stream=stream())
        if rto is None:
            attn.prep(**args, v4_cache=None)
        else:
            attn.prep_rto(**args, rto_parts=rto)
        outs.append((cache, q8))
    torch.cuda.synchronize()
    (c_rn, q_rn), (c_rto, q_rto) = outs
    assert torch.equal(q_rn.view(torch.uint8), q_rto.view(torch.uint8))
    if not parts.k:
        assert torch.equal(c_rn[..., :D], c_rto[..., :D])
    rq, rk, rv = ref_prep(qkv, qw, kw, batch.positions)
    pt, cu, pos = batch.page_table.cpu(), batch.cu.tolist(), batch.positions.tolist()
    for b in range(batch.B):
        for t in range(cu[b], cu[b + 1]):
            page, slot = pt[b, pos[t] // PAGE].item(), pos[t] % PAGE
            got = c_rto[page, :, slot]
            # V is the raw bf16 input: exact. K: the reference's norm/rope may differ by one bf16 ulp (test_prep).
            assert torch.equal(got[:, D:], e4m3_rto(rv[t].float()).view(torch.uint8))
            if parts.k:
                d = (got[:, :D].to(torch.int32) - e4m3_rto(rk[t].float()).view(torch.uint8).to(torch.int32)).abs()
                assert d.max() <= 2 and (d > 0).float().mean() < 2e-2


@pytest.mark.parametrize("fmt", [SIM_2D, SIM_1D, SIM_NV])
@pytest.mark.parametrize("parts", [SIM_V, SIM_KV])
def test_kv_sim_steps(fmt, parts):
    """Engine-like steps (prefill chunks, single-token decodes, MTP verify rows rewound after rejections, chunks
    spanning >= 3 blocks that start inside one): after every step each sequence's cache equals the FP4 rounding of its
    whole history (unfinished 32-position blocks with the amax of the positions written so far)."""
    slots = [5, 0, 2]
    # per step and sequence: (start position, rows); None = idle this step
    sched = [
        [(0, 45), (0, 128), (0, 3)],
        [(45, 1), (128, 5), (3, 31)],
        [(46, 6), (130, 5), None],
        [(48, 6), (131, 6), (34, 1)],  # rewinds: rows of a step overwrite rejected drafts of the previous one
        [(51, 16), (135, 1), (35, 100)],  # 35..134: starts inside a block, spans 4 blocks, ends inside one
        [(60, 6), (136, 1), (135, 6)],
        [(61, 2), None, (136, 2)],
        [(63, 1), (137, 60), (138, 1)],
    ]
    max_len = 256
    nseq = len(slots)
    g = torch.Generator(device=DEV).manual_seed(31 + int(fmt) * 2 + parts.bits())
    pages_per_seq = max_len // PAGE + 1
    num_pages = nseq * pages_per_seq + 3
    perm = torch.randperm(num_pages, generator=torch.Generator().manual_seed(32))
    pt = perm[: nseq * pages_per_seq].view(nseq, pages_per_seq).to(torch.int32).to(DEV)
    sentinel = 0x7E
    cache = torch.full((num_pages, HKV, PAGE, 2 * D), sentinel, dtype=torch.uint8, device=DEV)
    staging = torch.full((attn.kv_sim_staging_bytes(8),), 0x55, dtype=torch.uint8, device=DEV)
    orig = torch.zeros(nseq, max_len, HKV, 2 * D, device=DEV)  # latest bf16 originals per position
    end = [0] * nseq
    simk, simv = parts.k, parts.v
    for step in sched:
        seqs = [b for b in range(nseq) if step[b] is not None]
        pos, cu = [], [0]
        for b in seqs:
            s0, n = step[b]
            pos += list(range(s0, s0 + n))
            cu.append(cu[-1] + n)
            x = (torch.randn(n, HKV, 2 * D, device=DEV, generator=g) *
                 torch.rand(n, HKV, 1, device=DEV, generator=g) * 6).to(torch.bfloat16).float()
            orig[b, s0 : s0 + n] = x
            end[b] = s0 + n
            # what attn.prep_rto writes
            k8 = e4m3_rto(x[..., :D]) if simk else x[..., :D].to(FP8)
            v8 = e4m3_rto(x[..., D:]) if simv else x[..., D:].to(FP8)
            for i in range(n):
                p = s0 + i
                cache[pt[b, p // PAGE].long(), :, p % PAGE] = torch.cat([k8[i], v8[i]], -1).view(torch.uint8)
        T = len(pos)
        # (named: ptr() of a temporary would let the allocator hand its memory to the next argument)
        slots_t = torch.tensor([slots[b] for b in seqs], dtype=torch.int32, device=DEV)
        pos_t = torch.tensor(pos + [0, 0], dtype=torch.int32, device=DEV)
        cu_t = torch.tensor(cu, dtype=torch.int32, device=DEV)
        pt_t = pt[seqs].contiguous()
        attn.kv_sim(
            kv_cache=ptr(cache), staging=ptr(staging) if fmt == SIM_2D else None, positions=ptr(pos_t),
            page_table=ptr(pt_t), page_table_stride=pages_per_seq, cu_seqlens_q=ptr(cu_t), slots=ptr(slots_t),
            num_seqs=len(seqs), num_tokens=T + 2, format=fmt, parts=parts, stream=stream())
        torch.cuda.synchronize()
        for b in range(nseq):
            n = end[b]
            h = orig[b, :n]
            # the kernel rounds the e4m3 (RTO) copies; for MXFP4 that equals rounding h itself
            kin = e4m3_rto(h[..., :D]).float() if simk else None
            vin = e4m3_rto(h[..., D:]).float() if simv else None
            ek = fp4_round_ref(kin, fmt) if simk else h[..., :D].to(FP8)
            ev = fp4_round_ref(vin, fmt) if simv else h[..., D:].to(FP8)
            want = torch.cat([ek, ev], -1).view(torch.uint8)
            idx = torch.arange(n, device=DEV)
            got = cache[pt[b, idx // PAGE].long(), :, idx % PAGE]
            bad = (got != want).any(-1).any(-1).nonzero().flatten().tolist()
            if bad:
                p = bad[0]
                dk = (got[p, :, :D] != want[p, :, :D]).sum().item()
                dv = (got[p, :, D:] != want[p, :, D:]).sum().item()
                j = (got[p, :, D:] != want[p, :, D:]).flatten().nonzero()[:4].flatten()
                gv, wv = got[p, :, D:].flatten()[j].view(FP8).float(), want[p, :, D:].flatten()[j].view(FP8).float()
                raise AssertionError(f"seq {b} step {sched.index(step)}: {len(bad)} positions differ, first {bad[:8]}; "
                                     f"pos {p}: {dk} K / {dv} V bytes, V got {gv.tolist()} want {wv.tolist()}")
    used = torch.zeros(num_pages, dtype=torch.bool)
    used[pt.flatten().long().cpu()] = True
    assert (cache[~used.to(DEV)] == sentinel).all()


# ----------------------------------------------------------------------------------------------
# RubiKV 4-bit KV (attn.prep_rk / attn.out_rk; q36-engine --kv-format rubikv:<recipe>)
#
# References recompose Stanley Phoong's kv_emulation.py RubiKV functions (vllm-megadecode wip/UNION4B-STACK-ALL-opus
# 8e96832f): e4m3, _rk_e2m3 / _rk_e2m1, rk_tree_sum, rk_mx, rubikv_window / encode / query / output and serve.wstart.
# The tensor-core rotations (three bf16 parts, fp32 accumulation) are compared with the exact rotation (fp64 sums,
# rounded once to fp32): equal or one e4m3 code / bf16 ulp apart, rarely.


RK_UNIT, RK_WINDOW, RK_SINK = 64, 16, attn.RK_SINKS
CNT_K_SAT, CNT_V_SAT, CNT_Q_SAT, CNT_QPRE_SAT, CNT_DEMOTE_SAT = (
    attn.RK_CNT_K_SAT, attn.RK_CNT_V_SAT, attn.RK_CNT_Q_SAT, attn.RK_CNT_QPRE_SAT, attn.RK_CNT_DEMOTE_SAT)
# A RubiKV recipe: a directory of layer-<i>.safetensors (the engine's built-in crates/q36-model/recipes/e8-wo128) or
# one .safetensors.
RECIPE = os.environ.get("Q36K_RUBIKV_RECIPE")
needs_recipe = pytest.mark.skipif(not RECIPE, reason="set Q36K_RUBIKV_RECIPE to a RubiKV recipe")
O_PROJ_N = 2048  # o_proj output rows (the MXFP8 scale layout of out_rk follows the GEMM shape)


def bf16_parts(x):
    """x (f32) = p0 + p1 + p2 in bf16 (RN-even remainders), exactly (the engine's recipe loader)."""
    parts, r = [], x
    for _ in range(3):
        p = r.to(torch.bfloat16)
        parts.append(p.contiguous())
        r = r - p.float()
    assert (r == 0).all()
    return parts


def rot_pieces(p):
    """bf16 [2 h][256][256] in the kernels' piece layout (attn::rot_part_offset): per head and 128-row half, 16
    pieces of 32 B columns, each the core-matrix image [r / 8][16 B half][r % 8][8 elements]."""
    return p.reshape(2, 2, 16, 8, 16, 2, 8).permute(0, 1, 4, 2, 5, 3, 6).contiguous()


class RkDev:
    """Device recipe of one layer as attn.RkLayer (tensors kept alive)."""

    def __init__(self, rec):
        rk, rv = rec["k"]["R"], rec["v"]["R"]
        self.parts = [[rot_pieces(p) for p in bf16_parts(m)]
                      for m in (rk, rv, (rv / rec["v"]["d8"][:, :, None]).transpose(1, 2))]
        self.d_max = rec["k"]["d"].max().item()
        rmu = {s: torch.einsum("hed,hd->he", rec[s]["R"].double(), rec[s]["mu"].double()).float() for s in "kv"}
        self.vec = {"rmu_k": rmu["k"], "rmu_v": rmu["v"], "d_k": rec["k"]["d"], "d_v": rec["v"]["d"],
                    "d8_k": rec["k"]["d8"], "d8_v": rec["v"]["d8"], "qpre": self.d_max / rec["k"]["d"],
                    "mu_v": rec["v"]["mu"]}
        self.vec = {k: v.contiguous() for k, v in self.vec.items()}
        self.s = attn.RkLayer(*[[p.data_ptr() for p in ps] for ps in self.parts],
                              *[self.vec[k].data_ptr() for k in ("rmu_k", "rmu_v", "d_k", "d_v", "d8_k", "d8_v", "qpre",
                                                                 "mu_v")],
                              SCALE / self.d_max)

    def ref(self):
        return self.s


def rk_load(layer):
    """Recipe of target layer `layer`: {'k'|'v': {R [2,256,256], mu, d, d8 [2,256]}} f32 on the GPU, and RkDev."""
    import json

    files = [os.path.join(RECIPE, f) for f in sorted(os.listdir(RECIPE)) if f.endswith(".safetensors")] \
        if os.path.isdir(RECIPE) else [RECIPE]
    tensors = {}
    for path in files:
        raw = open(path, "rb").read()
        n = int.from_bytes(raw[:8], "little")
        hdr = json.loads(raw[8 : 8 + n])
        data = memoryview(raw)[8 + n :]
        tensors.update({k: (h, data) for k, h in hdr.items() if k != "__metadata__"})

    def t(name):
        h, data = tensors[name]
        b, e = h["data_offsets"]
        return torch.frombuffer(bytearray(data[b:e]), dtype=torch.float32).view(h["shape"]).to(DEV)

    rec = {s: {f: t(f"layer.{layer}.{s}.{f}") for f in ("R", "mu", "d", "d8")} for s in ("k", "v")}
    return rec, RkDev(rec)


def rk_e4m3(x):
    return x.clamp(-448, 448).to(FP8).float()


def rk_floor_log2(a):
    return (torch.frexp(a)[1] - 1).to(a.dtype)


def rk_grid(x, mbits, vmax):
    a = x.abs()
    e = rk_floor_log2(a.clamp(min=2.0**-100)).clamp(min=0.0)
    step = torch.exp2(e - float(mbits))
    return torch.sign(x) * (torch.round(a / step) * step).clamp(max=vmax) + 0.0


def rk_tree_sum(x):
    while x.shape[-1] > 1:
        x = x[..., 0::2] + x[..., 1::2]
    return x[..., 0]


def rk_mx(x, fp6, with_exp=False):
    """x [..., 32] -> dequantized blocks (rk_mx: E in {E0-1, E0, E0+1}, least tree-summed squared error, ties smaller);
    with_exp: also the chosen E [..., 1]."""
    mbits, vmax = (3, 7.5) if fp6 else (1, 6.0)
    amax = x.abs().amax(-1, keepdim=True).clamp(min=2.0**-100)
    e0 = rk_floor_log2(amax) - 2.0
    best = berr = bexp = None
    for de in (-1.0, 0.0, 1.0):
        s = torch.exp2(e0 + de)
        q = rk_grid(x / s, mbits, vmax) * s
        err = rk_tree_sum((q - x).square())[..., None]
        if best is None:
            best, berr, bexp = q, err, e0 + de
        else:
            m = err < berr
            best, berr, bexp = torch.where(m, q, best), torch.where(m, err, berr), torch.where(m, e0 + de, bexp)
    return (best, bexp) if with_exp else best


def rk_mx_unit(codes, rec, h, side):
    """MX encode + decode of one unit [64, 256] of window codes (uint8) of kv head h, side 'k'|'v', back in window
    codes: the rows the image assembly decodes from the compressed pages."""
    d, d8 = rec[side]["d"][h], rec[side]["d8"][h]
    zs = codes.view(FP8).float() * (1.0 / d8) * d
    out = torch.empty_like(zs)
    for lo, fp6 in ((0, True), (128, False)):
        z = zs[:, lo : lo + 128]
        if side == "k":
            q = rk_mx(z.reshape(RK_UNIT, 4, 32), fp6).reshape(RK_UNIT, 128)
        else:
            q = rk_mx(z.reshape(2, 32, 128).transpose(1, 2), fp6).transpose(1, 2).reshape(RK_UNIT, 128)
        out[:, lo : lo + 128] = q
    return (out / d * d8).clamp(-448, 448).to(FP8).view(torch.uint8)


def rk_wstart(p):
    return RK_UNIT * max(0, (p + 1) // RK_UNIT - RK_WINDOW)


def rot_exact(x, r):
    """x [M, 256] (bf16 values) times R^T ([256 e][256 d] f32): fp64 sums of the exact products, rounded once to f32."""
    return (x.double() @ r.double().t()).float()


def rk_inputs(T, seed, rec, v_scale=0.5):
    """qkv rows with V = mu_v + noise (model-space V around the recipe's mean), norm weights."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    qkv = (torch.randn(T, QKV_DIM, device=DEV, generator=g) * 3).to(torch.bfloat16)
    v = rec["v"]["mu"].reshape(1, HKV * D) + torch.randn(T, HKV * D, device=DEV, generator=g) * v_scale
    qkv[:, HQ * 2 * D + HKV * D :] = v.to(torch.bfloat16)
    qw = (torch.randn(D, device=DEV, generator=g) * 0.3).to(torch.bfloat16)
    kw = (torch.randn(D, device=DEV, generator=g) * 0.3).to(torch.bfloat16)
    return qkv, qw, kw


def code_diff_stats(got, want):
    """(max e4m3 code distance, fraction of differing codes)."""
    d = fp8_ulp_diff(got.view(FP8), want.view(FP8))
    return d.max().item(), (d > 0).float().mean().item()


def gate_quant(x, gate, T):
    """gemm.attn_gate_quant_mxfp8 of x (bf16 [T, 4096]) with the gate columns of qkv-shaped `gate` (o_proj n)."""
    xq = torch.zeros(T, OUT_DIM, dtype=torch.uint8, device=DEV)
    xsf = torch.full((gemm.mxfp8_act_sf_bytes(T, O_PROJ_N, OUT_DIM),), 0xAB, dtype=torch.uint8, device=DEV)
    gemm.attn_gate_quant_mxfp8(ptr(xq), ptr(xsf), ptr(x), ptr(gate), QKV_DIM, T, O_PROJ_N, OUT_DIM, stream())
    return xq, xsf


def out_rk(o, gate, T, dev):
    xq = torch.zeros(T, OUT_DIM, dtype=torch.uint8, device=DEV)
    xsf = torch.full((gemm.mxfp8_act_sf_bytes(T, O_PROJ_N, OUT_DIM),), 0xCD, dtype=torch.uint8, device=DEV)
    attn.out_rk(xq=ptr(xq), xsf=ptr(xsf), o=ptr(o), gate=ptr(gate), ld_gate=QKV_DIM, rk=dev.ref(), m=T, n=O_PROJ_N,
                commit=None, stream=stream())
    return xq, xsf


def rk_out_ref(o, rec):
    """Model-space attention output bf16(mu_v + R_v^T (o / d8_v)) per q head: fp64 sums, rounded once to f32."""
    out = torch.empty_like(o)
    for h in range(HKV):
        a = o[:, h * 8 : h * 8 + 8].float().reshape(-1, D) / rec["v"]["d8"][h]
        y = (a.double() @ rec["v"]["R"][h].double()).float() + rec["v"]["mu"][h]
        out[:, h * 8 : h * 8 + 8] = y.to(torch.bfloat16).view(-1, 8, D)
    return out


def sf_index(T, n=O_PROJ_N, k=OUT_DIM):
    """Byte offsets of the MXFP8 activation scales [T, k / 32] in the layout of the GEMM shape (gemm area sf_offset)."""
    layout = gemm.mxfp8_act_sf_layout(T, n, k)
    r = torch.arange(T)[:, None]
    c = torch.arange(k // 32)[None, :]
    kb = k // 32
    kt = (kb + 3) // 4
    if layout == gemm.ActSfLayout.R8c4:
        return ((r >> 3) * kt + (c >> 2)) * 32 + (r & 7) * 4 + (c & 3)
    return ((r >> 7) * kt + (c >> 2)) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (c & 3)


def mxfp8_values(xq, xsf, T):
    """Dequantized [T, 4096] of an MXFP8 activation (e4m3 x 2^(scale - 127))."""
    sf = xsf[sf_index(T).to(DEV)].float()
    return (xq.view(FP8).float().view(T, OUT_DIM // 32, 32) * torch.exp2(sf - 127)[..., None]).view(T, OUT_DIM)


@needs_recipe
@pytest.mark.parametrize("layer", [0, 9])
@pytest.mark.parametrize("T", [1, 45, 300])
def test_rubikv_out_rk(layer, T):
    """out_rk = gemm.attn_gate_quant_mxfp8 of the exact de-rotation (scale layout of the o_proj shape, pad scales
    0): bytes equal except rarely one e4m3 code / one scale (the tensor-core sum's last bit)."""
    rec, dev = rk_load(layer)
    g = torch.Generator(device=DEV).manual_seed(31 + T)
    o = (torch.randn(T, HQ, D, device=DEV, generator=g) * 20).to(torch.bfloat16)
    gate = (torch.randn(T, QKV_DIM, device=DEV, generator=g) * 2).to(torch.bfloat16)
    xq, xsf = out_rk(o, gate, T, dev)
    rq, rsf = gate_quant(rk_out_ref(o, rec).view(T, OUT_DIM), gate, T)
    torch.cuda.synchronize()
    idx = sf_index(T).flatten().to(DEV)
    pad = torch.ones(xsf.numel(), dtype=torch.bool, device=DEV)
    pad[idx] = False
    assert (xsf[pad] == 0).all() and torch.equal(xsf[pad], rsf[pad]), "pad scales"
    sf_diff = (xsf[idx] != rsf[idx]).view(T, OUT_DIM // 32)
    same = ~sf_diff.repeat_interleave(32, 1)
    mx, rate = code_diff_stats(xq[same], rq[same])
    print(f"\n[layer {layer} T {T}] scales differing {sf_diff.float().mean().item():.2e}, xq of equal-scale blocks "
          f"(max code diff, rate) ({mx}, {rate:.2e})")
    assert sf_diff.float().mean().item() < 1e-3 and mx <= 1 and rate < 1e-3
    deq, ref = mxfp8_values(xq, xsf, T), mxfp8_values(rq, rsf, T)
    assert ((deq - ref).abs() <= ref.abs().amax() * 2**-5).all()


# RubiKV compressed storage (--kv-format rubikv): prep_rk with the window pages / sinks / images, out_rk's commit
# (encoder, prefill window page / sink copies, checkpoint sinks). The packer below follows Stanley Phoong's rkformat.py
# (canon, pack6, pack4, scale_image, e2m3_codes / e2m1_codes) with the V scale bytes + log2(d8 / d) (window-code units).

RK_SLAB, RK_PAGE, RK_RING, RK_SINK_BYTES = attn.RK_SLAB_BYTES, attn.RK_PAGE_BYTES, 10, attn.RK_SINK_BYTES


def rk_canon(m):
    *lead, R, Kb = m.shape
    nl = len(lead)
    v = m.reshape(*lead, R // 8, 8, Kb // 16, 16)
    return v.permute(*range(nl), nl, nl + 2, nl + 1, nl + 3).reshape(*lead, R * Kb)


def rk_pack6(c):
    *lead, K = c.shape
    w = c.reshape(*lead, K // 4, 4).to(torch.int32)
    w = w[..., 0] | (w[..., 1] << 6) | (w[..., 2] << 12) | (w[..., 3] << 18)
    return torch.stack([(w >> (8 * b)) & 0xFF for b in range(3)], -1).reshape(*lead, 3 * K // 4).to(torch.uint8)


def rk_pack4(c):
    *lead, K = c.shape
    w = c.reshape(*lead, K // 2, 2).to(torch.int32)
    return (w[..., 0] | (w[..., 1] << 4)).to(torch.uint8)


def rk_scale_image(by):
    return by.reshape(4, 32, 4).transpose(0, 1).reshape(512)


def rk_e2m3_codes(y):
    a = y.abs()
    e = torch.floor(torch.log2(a.clamp(min=1.0)))
    mag = torch.where(a < 1, a * 8, (e + 1) * 8 + (a / torch.exp2(e) - 1) * 8).to(torch.int32)
    return (mag | (torch.signbit(y).to(torch.int32) << 5)).to(torch.uint8)


def rk_e2m1_codes(y):
    a = y.abs()
    e = torch.floor(torch.log2(a.clamp(min=1.0)))
    mag = torch.where(a < 1, a * 2, (e + 1) * 2 + (a / torch.exp2(e) - 1) * 2).to(torch.int32)
    return (mag | (torch.signbit(y).to(torch.int32) << 3)).to(torch.uint8)


def rk_encode_parts(codes, rec, h):
    """Window codes [64 tok, 512] of kv head h -> slab parts of the unit: K codes [64, 256] (E2M3 | E2M1), K scale
    bytes [64, 8]; V codes [64 tok, 256 ch], V scale bytes [2 token blocks, 256 ch] (+ log2(d8 / d))."""
    out = {}
    for side, c0 in (("k", 0), ("v", D)):
        d, d8 = rec[side]["d"][h], rec[side]["d8"][h]
        zs = codes[:, c0 : c0 + D].view(FP8).float() * (1.0 / d8) * d
        blocks = zs.reshape(RK_UNIT, 8, 32) if side == "k" else zs.reshape(2, 32, D).transpose(1, 2)
        fp6 = (torch.arange(8) < 4) if side == "k" else (torch.arange(D) < 128)
        q6, e6 = rk_mx(blocks, True, True)
        q4, e4 = rk_mx(blocks, False, True)
        m = fp6.to(DEV)[None, :, None]
        q, e = torch.where(m, q6, q4), torch.where(m, e6, e4)
        g = q / torch.exp2(e)
        cd = torch.where(m, rk_e2m3_codes(g), rk_e2m1_codes(g))
        if side == "k":
            out["kc"], out["ks"] = cd.reshape(RK_UNIT, D), (127 + e[..., 0]).to(torch.int32)
        else:
            delta = torch.log2(d8 / d).round().to(torch.int32)
            out["vc"] = cd.transpose(1, 2).reshape(RK_UNIT, D)
            out["vs"] = 127 + e[..., 0].to(torch.int32) + delta[None, :]
    return out


def rk_slab(halves):
    """Slab bytes of one (page, head) from per-half unit parts (None = not encoded: codes 0, scales 0)."""
    kc = torch.zeros(PAGE, D, dtype=torch.uint8, device=DEV)
    ks = torch.zeros(PAGE, 8, dtype=torch.int32, device=DEV)
    vc = torch.zeros(PAGE, D, dtype=torch.uint8, device=DEV)
    vs = torch.zeros(4, D, dtype=torch.int32, device=DEV)
    for hf, part in enumerate(halves):
        if part is None:
            continue
        kc[64 * hf : 64 * hf + 64], ks[64 * hf : 64 * hf + 64] = part["kc"], part["ks"]
        vc[64 * hf : 64 * hf + 64], vs[2 * hf : 2 * hf + 2] = part["vc"], part["vs"]
    u8 = lambda x: x.to(torch.uint8)
    vct = vc.t().contiguous()  # [256 ch][128 tok]
    return torch.cat([
        rk_canon(rk_pack6(kc[:, :128])), rk_scale_image(u8(ks[:, :4])),
        rk_canon(rk_pack4(kc[:, 128:])), rk_scale_image(u8(ks[:, 4:])),
        rk_canon(rk_pack6(vct[:128])), rk_scale_image(u8(vs[:, :128].t())),
        rk_canon(rk_pack4(vct[128:])), rk_scale_image(u8(vs[:, 128:].t())),
    ])


def rk_owned(hf):
    """Bytes of a slab that half hf's unit determines (the other half's values do not change them)."""
    def fill(v6, v4, sv):
        return {"kc": torch.where(torch.arange(D, device=DEV) < 128, v6, v4).to(torch.uint8).expand(64, D),
                "ks": torch.full((64, 8), sv, dtype=torch.int32, device=DEV),
                "vc": torch.where(torch.arange(D, device=DEV) < 128, v6, v4).to(torch.uint8).expand(64, D),
                "vs": torch.full((2, D), sv, dtype=torch.int32, device=DEV)}
    a = rk_slab([fill(0, 0, 0) if i != hf else fill(21, 5, 100) for i in range(2)])
    b = rk_slab([fill(63, 15, 255) if i != hf else fill(21, 5, 100) for i in range(2)])
    return a == b


class RkStore:
    """Compressed pools of one layer for a test: pages, window pages (RK_RING per slot, ids as rk_pack.window_page),
    sinks, image scratch, checkpoint sinks, counters."""

    def __init__(self, num_pages, slots, scratch_pages, ckpts=2):
        self.pages = torch.zeros(num_pages, 2, RK_SLAB, dtype=torch.uint8, device=DEV)
        self.window = torch.zeros(2, slots * 5, HKV, PAGE, 2 * D, dtype=torch.uint8, device=DEV)
        self.sinks = torch.zeros(slots, HKV, 16, 2 * D, dtype=torch.uint8, device=DEV)
        self.img = torch.zeros(scratch_pages, HKV, PAGE, 2 * D, dtype=torch.uint8, device=DEV)
        self.snap = torch.zeros(ckpts, RK_SINK_BYTES, dtype=torch.uint8, device=DEV)
        self.counters = torch.zeros(8, dtype=torch.int64, device=DEV)
        self.slots = slots

    def kv(self, wpt):
        """The layer's storage with a step's window page table (i32 [B][stride])."""
        return attn.RkKv(self.pages.data_ptr(), self.pages.shape[0], self.window.data_ptr(), RK_RING * self.slots,
                         wpt.data_ptr(), self.sinks.data_ptr(), self.slots)

    def ring(self, slot, k):
        r = k % RK_RING
        return self.window[r & 1, slot * 5 + r // 2]

    def scratch(self, pt, stride):
        return attn.RkScratch(self.img.data_ptr(), self.img.shape[0], pt.data_ptr(), stride, 0)


def rk_scratch_pt(batch):
    pt = torch.zeros(batch.B, batch.stride, dtype=torch.int32)
    nxt = 0
    for b, k in enumerate(batch.kv_lens):
        n = -(-k // PAGE)
        pt[b, :n] = torch.arange(nxt, nxt + n, dtype=torch.int32)
        nxt += n
    return pt.to(DEV)


def rk_wpt(st, batch, bd, slots):
    """Window page table of a step as the scheduler gives it (q36-sched grow_win): decode sequences (b < bd) the blocks
    [ws(p0) / 128, ceil(L / 128)); prefill chunks the blocks they read, [ws(p0) / 128, p0 / 128), and those they write
    into the window, [max(ws(L), p0) / 128, ceil(L / 128)) (the tests' saves lie in their next step's window)."""
    t = torch.full((batch.B, batch.stride), -1, dtype=torch.int32)
    sl = slots.cpu().tolist()
    for b, (L, q) in enumerate(zip(batch.kv_lens, batch.q_lens)):
        p0, nb = L - q, -(-L // PAGE)
        ks = range(rk_wstart(p0) // PAGE, nb) if b < bd else \
            [*range(rk_wstart(p0) // PAGE, p0 // PAGE), *range(max(rk_wstart(L), p0) // PAGE, nb)]
        for k in ks:
            r = k % RK_RING
            t[b, k] = (r & 1) * st.slots * (RK_RING // 2) + sl[b] * (RK_RING // 2) + r // 2
    return t.to(DEV)


def rk_step(st, dev, batch, bd, slots, qkv, qw, kw, snap=None):
    """One layer of an engine step: prep_rk (every sequence imaged) and out_rk with the commit; returns the scratch
    page table."""
    spt = rk_scratch_pt(batch)
    pf = st.scratch(spt, batch.stride)
    wpt = rk_wpt(st, batch, bd, slots)
    kv = st.kv(wpt)
    q8 = torch.zeros(batch.T, HQ, D, dtype=FP8, device=DEV)
    attn.prep_rk(
        q_fp8=ptr(q8), kv=kv, pf=pf, counters=ptr(st.counters), qkv=ptr(qkv), q_norm_w=ptr(qw), k_norm_w=ptr(kw),
        rk=dev.ref(), positions=ptr(batch.positions), page_table=ptr(batch.page_table), page_table_stride=batch.stride,
        cu_seqlens_q=ptr(batch.cu), slots=ptr(slots), num_seqs=batch.B, num_decode_seqs=bd, num_tokens=batch.T,
        stream=stream())
    o = torch.zeros(batch.T, HQ * D, dtype=torch.bfloat16, device=DEV)
    xq = torch.zeros(batch.T, OUT_DIM, dtype=torch.uint8, device=DEV)
    xsf = torch.zeros(gemm.mxfp8_act_sf_bytes(batch.T, O_PROJ_N, OUT_DIM), dtype=torch.uint8, device=DEV)
    snap_t = torch.tensor(snap or [0], dtype=torch.int32, device=DEV)
    commit = attn.CommitRkArgs(
        kv=kv, pf=pf, ckpt_snap_base=st.snap.data_ptr(), ckpt_bytes=RK_SINK_BYTES, counters=st.counters.data_ptr(),
        seqs=attn.PagedSeqs(batch.page_table.data_ptr(), batch.stride, batch.kv.data_ptr(), batch.cu.data_ptr()),
        slots=slots.data_ptr(), snap=snap_t.data_ptr(), num_seqs=batch.B,
        num_decode_seqs=bd, num_snap=len(snap or []) // 3, enc_ctas=64)
    attn.out_rk(xq=ptr(xq), xsf=ptr(xsf), o=ptr(o), gate=ptr(qkv), ld_gate=QKV_DIM, rk=dev.ref(), m=batch.T,
                n=O_PROJ_N, commit=commit, stream=stream())
    torch.cuda.synchronize()
    return spt


def rk_check_units(st, rec, batch, b, codes_of_unit, units):
    """Compressed bytes of the units of sequence b vs the packer (only the bytes each unit owns)."""
    pt = batch.page_table.cpu()
    for u in units:
        page, hf = pt[b, u // 2].item(), u % 2
        for h in range(HKV):
            want = rk_slab([rk_encode_parts(codes_of_unit(u, h), rec, h) if i == hf else None for i in range(2)])
            own = rk_owned(hf)
            assert own.sum().item() == RK_SLAB // 2
            got = st.pages[page, h]
            assert torch.equal(got[own], want[own]), f"seq {b} unit {u} head {h}: {(got[own] != want[own]).sum()} bytes"


@needs_recipe
@pytest.mark.parametrize("layer", [0, 9])
def test_rubikv_prep_rk(layer):
    """prep_rk: window codes of the valid rows (decode sequences: into their window pages, and the sinks of positions
    < 16; prefill chunks: into their images), q'' of all rows, counters; vs the exact rotation of the kernel's own
    norm / RoPE rows (kernel_prep, bitwise): equal or one e4m3 code apart, rarely."""
    rec, dev = rk_load(layer)
    # Decode sequences 0, 1 (kv 1300 / 1); prefill chunks 2 (from 0) and 3 (on 4871 cached keys: image assembly).
    bd = 2
    batch = Batch([5, 1, 300, 129], [1300, 1, 300, 5000], pad_tokens=3, seed=11)
    qkv, qw, kw = rk_inputs(batch.T, 12, rec)
    qkv[7, HQ * 2 * D + HKV * D :] = 300.0  # one token whose V window codes saturate
    rq, rkk, rvv = kernel_prep(qkv, qw, kw, batch.positions)
    trq, trk, _ = ref_prep(qkv, qw, kw, batch.positions)
    # How often the torch prep (vLLM's arithmetic) differs from the kernels' rows (informational).
    prep_diff = {"q": (rq != trq).float().mean().item(), "k": (rkk != trk).float().mean().item()}
    slots = torch.arange(batch.B, dtype=torch.int32, device=DEV)
    spt = rk_scratch_pt(batch)
    st = RkStore(batch.num_pages, slots=batch.B, scratch_pages=int(spt.max()) + 1)
    sentinel = 0x7E
    for t in (st.window, st.sinks, st.img):
        t.fill_(sentinel)
    wpt = rk_wpt(st, batch, bd, slots)
    pf = attn.RkScratch(st.img.data_ptr(), st.img.shape[0], spt.data_ptr(), batch.stride, bd)
    q_out = torch.zeros(batch.T, HQ, D, dtype=FP8, device=DEV)
    attn.prep_rk(
        q_fp8=ptr(q_out), kv=st.kv(wpt), pf=pf, counters=ptr(st.counters), qkv=ptr(qkv), q_norm_w=ptr(qw),
        k_norm_w=ptr(kw), rk=dev.ref(), positions=ptr(batch.positions), page_table=ptr(batch.page_table),
        page_table_stride=batch.stride, cu_seqlens_q=ptr(batch.cu), slots=ptr(slots), num_seqs=batch.B,
        num_decode_seqs=bd, num_tokens=batch.T, stream=stream())
    torch.cuda.synchronize()
    n_valid = batch.T_valid
    codes = torch.empty(batch.T, HKV, 2 * D, dtype=torch.uint8, device=DEV)
    sat = torch.zeros(8, dtype=torch.int64)
    stats = {}
    for h in range(HKV):
        zq = rot_exact(rq[:, h * 8 : h * 8 + 8].float().reshape(-1, D), rec["k"]["R"][h]).view(batch.T, 8, D)
        y = rk_e4m3(zq) * dev.vec["qpre"][h]
        stats[f"q{h}"] = code_diff_stats(q_out[:, h * 8 : h * 8 + 8], y.clamp(-448, 448).to(FP8))
        sat[CNT_Q_SAT] += int((zq.abs() > 448).sum())
        sat[CNT_QPRE_SAT] += int((y.abs() > 448).sum())
        ck = (rot_exact(rkk[:, h].float(), rec["k"]["R"][h]) - dev.vec["rmu_k"][h]) * rec["k"]["d8"][h]
        cv = (rot_exact(rvv[:, h].float(), rec["v"]["R"][h]) - dev.vec["rmu_v"][h]) * rec["v"]["d8"][h]
        sat[CNT_K_SAT] += int((ck[:n_valid].abs() > 448).sum())
        sat[CNT_V_SAT] += int((cv[:n_valid].abs() > 448).sum())
        codes[:, h, :D] = ck.clamp(-448, 448).to(FP8).view(torch.uint8)
        codes[:, h, D:] = cv.clamp(-448, 448).to(FP8).view(torch.uint8)
    # Where each valid row's codes go: decode rows into window page wpt[b, p / 128] (and positions < 16 into the
    # sinks of slots[b]), prefill rows into image page spt[b, p / 128]; row p % 128.
    seq = torch.repeat_interleave(torch.arange(batch.B), torch.tensor(batch.q_lens))
    p = batch.positions[:n_valid].long().cpu()
    tok = torch.arange(n_valid)
    dec, snk = seq < bd, (seq < bd) & (p < RK_SINK)
    window = st.window.view(-1, HKV, PAGE, 2 * D)
    wp, wr = wpt.cpu()[seq[dec], p[dec] // PAGE].long(), p[dec] % PAGE
    sl, sr = slots.cpu()[seq[snk]].long(), p[snk]
    ip, ir = spt.cpu()[seq[~dec], p[~dec] // PAGE].long(), p[~dec] % PAGE
    want_win, want_sinks = torch.full_like(window, sentinel), torch.full_like(st.sinks, sentinel)
    want_win[wp, :, wr] = codes[tok[dec]]
    want_sinks[sl, :, sr] = codes[tok[snk]]
    assert torch.equal(window != sentinel, want_win != sentinel), "window codes written at other rows"
    assert torch.equal(st.sinks != sentinel, want_sinks != sentinel), "sinks written at other rows"
    got = torch.cat([window[wp, :, wr], st.sinks[sl, :, sr], st.img[ip, :, ir]])
    want = torch.cat([codes[tok[dec]], codes[tok[snk]], codes[tok[~dec]]])
    stats["k"] = code_diff_stats(got[..., :D], want[..., :D])
    stats["v"] = code_diff_stats(got[..., D:], want[..., D:])
    print(f"\n[layer {layer}] (max code diff, rate): {stats}; torch-prep rows differing: {prep_diff}")
    # v rows: the same bf16 inputs; q / k rows: the kernel's own prep rows (kernel_prep); the rotation is exact here
    # and three-part bf16 MMAs with fp32 accumulation in the kernel, which can move a code by one, rarely.
    for name, (mx, rate) in stats.items():
        assert mx <= 1 and rate < (2e-3 if name[0] in "qk" else 1e-3), (name, mx, rate)
    got_cnt = st.counters.cpu()
    assert got_cnt[CNT_V_SAT] > 0 and got_cnt[CNT_DEMOTE_SAT:].sum() == 0
    assert (got_cnt[:CNT_DEMOTE_SAT] - sat[:CNT_DEMOTE_SAT]).abs().max() <= 2, (got_cnt.tolist(), sat.tolist())


@needs_recipe
@pytest.mark.parametrize("layer", [0, 9])
def test_rubikv_storage(layer):
    """Prefill chunks (images, encoder, window page / sink copies, checkpoint sinks), a bring-up decode step (image
    assembly: sinks, MX units decoded == the reference MX round trip (rk_mx_unit), window rows; window + sink writes; a
    completed unit encoded, one of its K blocks all zero), then a rewind (rejected drafts) re-encoding that unit from
    the rewritten rows.
    Model layers 3 (layer 0) and 39 (layer 9)."""
    rec, dev = rk_load(layer)
    final = Batch([1345, 73], [1345, 73], seed=61, extra_pages=3)
    st = RkStore(final.num_pages, slots=4, scratch_pages=32)
    slots = torch.tensor([3, 1], dtype=torch.int32, device=DEV)

    def step(q_lens, kv_lens, seed, bd, snap=None):
        b = Batch(q_lens, kv_lens, seed=61)
        b.page_table, b.stride, b.num_pages = final.page_table, final.stride, final.num_pages
        qkv, qw, kw = rk_inputs(b.T, seed, rec)
        return b, rk_step(st, dev, b, bd, slots, qkv, qw, kw, snap)

    # Step 1: two prefill chunks from 0 (1340 and 70 rows), a save of seq 0 at 1280 into checkpoint 1 (its sinks).
    b1, spt1 = step([1340, 70], [1340, 70], 62, 0, snap=[0, 1280, 1])
    img1 = st.img.clone()
    pt1 = spt1.cpu()
    w0 = img1[pt1[0, :11].long()].permute(1, 0, 2, 3).reshape(HKV, 11 * PAGE, 2 * D)  # window codes of seq 0
    w1 = img1[pt1[1, :1].long()].permute(1, 0, 2, 3).reshape(HKV, PAGE, 2 * D)
    unit_codes = lambda w: (lambda u, h: w[h, u * RK_UNIT : (u + 1) * RK_UNIT])
    rk_check_units(st, rec, b1, 0, unit_codes(w0), range(1340 // 64))
    rk_check_units(st, rec, b1, 1, unit_codes(w1), range(70 // 64))
    for b, slot, w, L in ((0, 3, w0, 1340), (1, 1, w1, 70)):
        for k in range(rk_wstart(L) // PAGE, -(-L // PAGE)):
            assert torch.equal(st.ring(slot, k), img1[pt1[b, k]]), f"ring seq {b} block {k}"
        assert torch.equal(st.sinks[slot], img1[pt1[b, 0], :, :16]), f"sinks seq {b}"
    assert torch.equal(st.snap[1], img1[pt1[0, 0], :, :16].flatten()), "checkpoint sinks"
    assert torch.equal(st.snap[0], torch.zeros_like(st.snap[0]))
    # All-zero K block in unit 20 (rows 1280..1339 are in seq 0's ring now): K dims 0..31 of head 0.
    st.ring(3, 10)[0, :60, :32] = 0
    w0[0, 1280:1340, :32] = 0
    # Step 2: bring-up decode (5 rows of seq 0 complete unit 20; 3 rows of seq 1).
    b2, spt2 = step([5, 3], [1345, 73], 63, 2)
    pt2 = spt2.cpu()
    img2 = st.img.clone()
    ws = rk_wstart(1340)
    got0 = img2[pt2[0, :11].long()].permute(1, 0, 2, 3).reshape(HKV, 11 * PAGE, 2 * D)
    want = w0.clone()
    for u in range(ws // RK_UNIT):
        for h in range(HKV):
            for side, c0 in (("k", 0), ("v", D)):
                dec = rk_mx_unit(w0[h, u * 64 : u * 64 + 64, c0 : c0 + D], rec, h, side)
                r0 = RK_SINK if u == 0 else 0
                want[h, u * 64 + r0 : u * 64 + 64, c0 : c0 + D] = dec[r0:]
    assert torch.equal(got0[:, :1340], want[:, :1340]), f"seq 0 image: {(got0[:, :1340] != want[:, :1340]).sum()} bytes"
    got1 = img2[pt2[1, 0]]
    assert torch.equal(got1[:, :70], w1[:, :70])
    for b, slot, k0, rows in ((0, 3, 1340, 5), (1, 1, 70, 3)):
        img_rows = img2[pt2[b, k0 // PAGE], :, k0 % PAGE : k0 % PAGE + rows]
        assert torch.equal(st.ring(slot, k0 // PAGE)[:, k0 % PAGE : k0 % PAGE + rows], img_rows)
    w0[:, 1340:1345] = got0[:, 1340:1345]
    rk_check_units(st, rec, b2, 0, unit_codes(w0), [20])
    assert st.counters[CNT_DEMOTE_SAT].item() == 0
    # Step 3: rewind to 1342 (rows 1342..1344 were rejected drafts): 2 new rows re-encode unit 20.
    b3, spt3 = step([2], [1344], 64, 1)
    got3 = st.img[spt3.cpu()[0, 10]]
    w0[:, 1342:1344] = got3[:, 62:64]
    rk_check_units(st, rec, b3, 0, unit_codes(w0), [20])
    rk_check_units(st, rec, b1, 0, unit_codes(w0), range(20))  # earlier units untouched


@needs_recipe
def test_rubikv_attention():
    """Engine order for one layer on the compressed storage: a history prefill (prep_rk into images, out_rk's commit:
    units encoded, window pages, sinks), then a verify step (prep_rk into the window pages, attn.decode_dl_rk with
    softmax scale (1/16) / d_max, out_rk) vs the spec's attn_step (fp32 softmax) over the keys the step reads (window
    codes / encoded units by the first-row rule), gate +30 (sigmoid 1), MXFP8 dequantized."""
    rec, dev = rk_load(3)
    q_dec, kv_lens = [1, 5, 3], [1100, 3000, 9000]
    n_hist = [k - q for k, q in zip(kv_lens, q_dec)]
    hist = Batch(n_hist, n_hist, seed=41)
    step = Batch(q_dec, kv_lens, seed=41)
    step.page_table, step.stride, step.num_pages = hist.page_table, hist.stride, hist.num_pages
    qkv_h, qw, kw = rk_inputs(hist.T, 42, rec)
    qkv_s, _, _ = rk_inputs(step.T, 43, rec)
    qkv_s[:, : HQ * 2 * D].view(step.T, HQ, 2, D)[:, :, 1] = 30.0
    slots = torch.arange(step.B, dtype=torch.int32, device=DEV)
    st = RkStore(hist.num_pages, slots=step.B, scratch_pages=int(rk_scratch_pt(hist).max()) + 1)
    rk_step(st, dev, hist, 0, slots, qkv_h, qw, kw)  # the history: prefill chunks from 0
    wpt = rk_wpt(st, step, step.B, slots)  # held: kv carries its raw pointer
    kv = st.kv(wpt)
    q_s = torch.zeros(step.T, HQ, D, dtype=FP8, device=DEV)
    attn.prep_rk(
        q_fp8=ptr(q_s), kv=kv, pf=None, counters=ptr(st.counters), qkv=ptr(qkv_s), q_norm_w=ptr(qw), k_norm_w=ptr(kw),
        rk=dev.ref(), positions=ptr(step.positions), page_table=ptr(step.page_table), page_table_stride=step.stride,
        cu_seqlens_q=ptr(step.cu), slots=ptr(slots), num_seqs=step.B, num_decode_seqs=step.B, num_tokens=step.T,
        stream=stream())
    out = torch.zeros(step.T, HQ * D, dtype=torch.bfloat16, device=DEV)
    attn.decode_dl_rk(
        out=ptr(out), q_fp8=ptr(q_s), kv=kv,
        seqs=attn.PagedSeqs(ptr(step.page_table), step.stride, ptr(step.kv), ptr(step.cu)),
        slots=ptr(slots), sm_die=None, num_seqs=step.B,
        num_tokens=step.T, max_q_len=max(q_dec), chunks_per_sm=1, softmax_scale=SCALE / dev.d_max,
        workspace=ptr(WORKSPACE), workspace_bytes=WS_BYTES, stream=stream())
    xq, xsf = out_rk(out, qkv_s, step.T, dev)
    torch.cuda.synchronize()
    assert st.counters[: CNT_DEMOTE_SAT + 1].sum().item() == 0, st.counters.tolist()
    deq = mxfp8_values(xq, xsf, step.T)
    # Reference: spec functions from the torch prep rows (fp32 einsum rotations, fp32 softmax).
    rq_h, rk_h, rv_h = ref_prep(qkv_h, qw, kw, hist.positions)
    rq_s, rk_s, rv_s = ref_prep(qkv_s, qw, kw, step.positions)
    ref = torch.zeros(step.T, HQ, D, device=DEV)
    for b in range(step.B):
        h0, h1, s0, s1 = hist.cu[b].item(), hist.cu[b + 1].item(), step.cu[b].item(), step.cu[b + 1].item()
        L, p0, ws = n_hist[b] + q_dec[b], n_hist[b], rk_wstart(n_hist[b])
        k = torch.cat([rk_h[h0:h1], rk_s[s0:s1]]).float()
        v = torch.cat([rv_h[h0:h1], rv_s[s0:s1]]).float()
        q = rq_s[s0:s1].float()
        seen = {}
        for side, x in (("k", k), ("v", v)):
            r = rec[side]
            w = rk_e4m3(torch.einsum("thd,hed->the", x - r["mu"], r["R"]) * r["d8"]) / r["d8"]
            enc = w.clone()
            for u in range(ws // RK_UNIT):
                for h in range(HKV):
                    c = (w[u * RK_UNIT : (u + 1) * RK_UNIT, h] * r["d8"][h]).to(FP8).view(torch.uint8)
                    enc[u * RK_UNIT : (u + 1) * RK_UNIT, h] = rk_mx_unit(c, rec, h, side).view(FP8).float() / r["d8"][h]
            j = torch.arange(L, device=DEV)[:, None, None]
            seen[side] = torch.where((j < RK_SINK) | (j >= ws), w, enc)
        qz = rk_e4m3(torch.einsum("thgd,hed->thge", q.reshape(q_dec[b], HKV, HQ // HKV, D), rec["k"]["R"]))
        s = torch.einsum("rhgd,thd->rhgt", qz, seen["k"]) * SCALE
        lim = torch.arange(p0, p0 + q_dec[b], device=DEV)
        s.masked_fill_(torch.arange(L, device=DEV)[None, None, None, :] > lim[:, None, None, None], float("-inf"))
        o = torch.einsum("rhgt,thd->rhgd", torch.softmax(s, -1), seen["v"])
        y = torch.einsum("rhge,hed->rhgd", o, rec["v"]["R"]) + rec["v"]["mu"][None, :, None, :]
        ref[s0:s1] = y.reshape(q_dec[b], HQ, D)
    assert_close_attn(deq, ref.view(step.T, HQ * D), valid_rows(step, range(step.B)), rel_l2=0.04, rel_max=0.08)


# FP8-K / FP4-V side pool (--kv-dtype fp8_k8v4pt): attn.prep with a v4_cache, attn.decode_dl with v4

V4_HEAD, V4_SOFF = attn.V4PT_HEAD_BYTES, 16384
V4_PAGE = attn.V4PT_PAGE_BYTES
# decode_dl with v4 vs fp32 attention over the same FP4 V: P' is one e4m3 per element (no hi/lo split), ~3.6%
# relative per element, so ~2.7e-2 relL2 of O on zero-mean random V (harness: 2.6-2.7e-2 at B 6..160).
V4_REL_L2, V4_REL_MAX = 0.04, 0.06
# V^T row n (dim n, 64 B = 128 tokens): logical 16-byte chunk c stored at chunk c ^ ((n >> 1) & 3).
_SWZ64 = (torch.arange(4, device=DEV)[None, :] ^ ((torch.arange(D, device=DEV)[:, None] >> 1) & 3)).long()


def v4_quant_ref(v):
    """fp32 V [..., D] -> (codes [..., D] int64, s [...] fp32): s = amax / 6 (IEEE), e2m1(v * rcp(s)) RN ties to the
    even code, saturating at 6; s = 0: codes 0. Negative values that round to 0 get code 0 (compare with
    v4_norm_codes)."""
    amax = v.abs().amax(-1)
    s = amax / torch.full_like(amax, 6.0)  # tensor / tensor: IEEE division (a Python scalar divisor multiplies by 1/6)
    inv = torch.where(s > 0, torch.reciprocal(s), torch.zeros_like(s))
    y = v * inv[..., None]
    a = y.abs().clamp(max=6.0)
    one, half, two = torch.ones_like(a), torch.full_like(a, 0.5), torch.full_like(a, 2.0)
    step = torch.where(a < 2, half, torch.where(a < 4, one, two))
    m = torch.round(a / step) * step  # half to even = ties to the even code on every segment of the grid
    code = torch.where(m < 2, m * 2, torch.where(m < 4, m + 2, m / 2 + 4)).long()
    code = code + 8 * ((y < 0) & (code > 0)).long()
    return code, s


def v4_norm_codes(c):
    """-0 (code 8) -> 0."""
    return torch.where(c == 8, torch.zeros_like(c), c)


def v4_unpack(pool):
    """uint8 [n, >= V4_PAGE] side-pool pages -> (codes [n, HKV, PAGE, D] int64, s [n, HKV, PAGE] fp32)."""
    n = pool.shape[0]
    blk = pool[:, :V4_PAGE].reshape(n, HKV, V4_HEAD)
    phys = blk[..., :V4_SOFF].reshape(n, HKV, D, 4, 16)
    b = torch.gather(phys, 3, _SWZ64[None, None, :, :, None].expand(n, HKV, D, 4, 16)).reshape(n, HKV, D, PAGE // 2)
    b = b.long()
    codes = torch.stack([b & 15, b >> 4], -1).reshape(n, HKV, D, PAGE).transpose(-1, -2)
    s = blk[..., V4_SOFF:].contiguous().view(torch.float32)
    return codes, s


def v4_pack(codes, s):
    """Inverse of v4_unpack: codes [n, HKV, PAGE, D], s [n, HKV, PAGE] -> uint8 [n, V4_PAGE]."""
    n = codes.shape[0]
    ct = codes.transpose(-1, -2)  # [n, HKV, D, PAGE]
    b = (ct[..., 0::2] | (ct[..., 1::2] << 4)).to(torch.uint8).reshape(n, HKV, D, 4, 16)
    phys = torch.empty_like(b)
    phys.scatter_(3, _SWZ64[None, None, :, :, None].expand(n, HKV, D, 4, 16), b)
    out = torch.empty(n, HKV, V4_HEAD, dtype=torch.uint8, device=DEV)
    out[..., :V4_SOFF] = phys.reshape(n, HKV, V4_SOFF)
    out[..., V4_SOFF:] = s.float().contiguous().view(torch.uint8).reshape(n, HKV, PAGE * 4)
    return out.reshape(n, V4_PAGE)


def v4_dequant(pool):
    codes, s = v4_unpack(pool)
    return E2M1[codes] * s[..., None]


def gather_v4(pool, batch, b):
    """Dequantized side-pool V of sequence b: [HKV, kv_len, D] fp32."""
    n = batch.kv_lens[b]
    pages = batch.page_table[b, : math.ceil(n / PAGE)].long()
    v = v4_dequant(pool.index_select(0, pages))  # [n_pages, HKV, PAGE, D]
    return v.permute(1, 0, 2, 3).reshape(HKV, -1, D)[:, :n]


def random_v4_cache(num_pages, seed=41, spread=2.0):
    """Side pool quantized from random V rows whose per-token magnitudes vary by ~e^(+-2 spread)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    out = torch.empty(num_pages, V4_PAGE, dtype=torch.uint8, device=DEV)
    for p0 in range(0, num_pages, 2048):
        p1 = min(num_pages, p0 + 2048)
        mag = torch.exp(torch.randn(p1 - p0, HKV, PAGE, 1, device=DEV, generator=g) * spread / 2)
        v = (torch.randn(p1 - p0, HKV, PAGE, D, device=DEV, generator=g) * mag).to(torch.bfloat16).float()
        codes, s = v4_quant_ref(v)
        out[p0:p1] = v4_pack(codes, s)
    return out


def poison_v4(cache, v4, batch):
    """The FP8 pool's V halves := NaN everywhere (the v4 kernel must not read them), K past each sequence's end
    := NaN; side-pool scales of the tokens past each sequence's end := NaN, their nibbles random."""
    u8 = cache.view(torch.uint8)
    u8[..., D:] = 0x7F
    poison_fp8_tails(cache, batch)
    blk = v4.view(v4.shape[0], HKV, V4_HEAD)
    for b, n in enumerate(batch.kv_lens):
        if n % PAGE:
            page = batch.page_table[b, n // PAGE].item()
            blk[page, :, V4_SOFF + (n % PAGE) * 4 :] = 0xFF  # fp32 NaN


@pytest.mark.parametrize("pad", [0, 3])
def test_prep_v4pt(pad):
    """prep with a v4_cache: the FP8 pool is written exactly as without it; the side pool holds every step token's V
    (s = amax / 6 bitwise, e2m1 codes exact) and nothing else changes (other tokens' nibbles of shared bytes kept)."""
    q_lens = [5, 5, 1, 300, 129, 6]
    kv_lens = [128, 70000, 1, 300, 262144, 133]
    batch = Batch(q_lens, kv_lens, pad_tokens=pad, seed=43)
    g = torch.Generator(device=DEV).manual_seed(44)
    qkv = (torch.randn(batch.T, QKV_DIM, device=DEV, generator=g) * 3).to(torch.bfloat16)
    # per-token V magnitudes over many octaves, some all-zero rows
    vcols = slice(HQ * 2 * D + HKV * D, QKV_DIM)
    qkv[:, vcols] = (qkv[:, vcols].float() * torch.exp(torch.randn(batch.T, 1, device=DEV, generator=g) * 3)).to(
        torch.bfloat16)
    qkv[1, vcols] = 0
    qw = (torch.randn(D, device=DEV, generator=g) * 0.3).to(torch.bfloat16)
    kw = (torch.randn(D, device=DEV, generator=g) * 0.3).to(torch.bfloat16)
    caches, q8s = [], []
    v4 = torch.randint(0, 256, (batch.num_pages, V4_PAGE), dtype=torch.uint8, device=DEV, generator=g)
    v4_before = v4.clone()
    for side in (None, v4):
        cache = torch.zeros(batch.num_pages, HKV, PAGE, 2 * D, dtype=torch.uint8, device=DEV)
        q8 = torch.zeros(batch.T, HQ, D, dtype=FP8, device=DEV)
        attn.prep(
            q_fp8=ptr(q8), kv_cache=ptr(cache), qkv=ptr(qkv), q_norm_w=ptr(qw), k_norm_w=ptr(kw),
            positions=ptr(batch.positions), page_table=ptr(batch.page_table), page_table_stride=batch.stride,
            cu_seqlens_q=ptr(batch.cu), num_seqs=batch.B, num_tokens=batch.T, v4_cache=ptr(side), stream=stream(),
        )
        caches.append(cache)
        q8s.append(q8)
    torch.cuda.synchronize()
    assert torch.equal(caches[0], caches[1]) and torch.equal(q8s[0].view(torch.uint8), q8s[1].view(torch.uint8))
    _, _, rv = ref_prep(qkv, qw, kw, batch.positions)
    want_c, want_s = v4_unpack(v4_before)
    cu, pos, pt = batch.cu.tolist(), batch.positions.tolist(), batch.page_table.cpu()
    rc, rs = v4_quant_ref(rv.float())  # [T, HKV, D], [T, HKV]
    for b in range(batch.B):
        for t in range(cu[b], cu[b + 1]):
            page = pt[b, pos[t] // PAGE].item()
            want_c[page, :, pos[t] % PAGE] = rc[t]
            want_s[page, :, pos[t] % PAGE] = rs[t]
    got_c, got_s = v4_unpack(v4)
    assert torch.equal(got_s.view(torch.int32), want_s.contiguous().view(torch.int32)), "scales differ"
    bad = (v4_norm_codes(got_c) != v4_norm_codes(want_c)).sum().item()
    assert bad == 0, f"{bad} e2m1 codes differ"


def run_v4_case(q_lens, kv_lens, seed, chunks=2, sm_die=None, die_split=0, steal=1, seqs=None, batch=None,
                cache=None, v4=None):
    batch = batch or Batch(q_lens, kv_lens, pad_tokens=2, seed=seed)
    cache = random_kv_cache(batch.num_pages, seed=seed + 1) if cache is None else cache
    v4 = random_v4_cache(batch.num_pages, seed=seed + 2) if v4 is None else v4
    poison_v4(cache, v4, batch)
    q = random_q(batch.T, seed=seed + 3)
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    run_decode_dl(out, q, cache, batch, max_q_len=max(batch.q_lens), sm_die=sm_die, die_split=die_split,
                  chunks=chunks, steal=steal, v4=v4)
    torch.cuda.synchronize()
    seqs = list(range(batch.B)) if seqs is None else seqs
    ref = ref_attention(q, cache, batch, seqs, v4=v4)
    # P' is one e4m3 per element (3 mantissa bits, power-of-two scale per 32 tokens): ~1e-2 relative vs fp32 P.
    err = assert_close_attn(out, ref, valid_rows(batch, seqs), rel_l2=V4_REL_L2, rel_max=V4_REL_MAX)
    assert (out[batch.T_valid:] == 0).all(), "wrote padding rows"
    return out, err, (q, cache, v4, batch)


@pytest.mark.skipif(BUNDLE_SM != 107, reason="FP4-V decode is sm_107a only")
@pytest.mark.parametrize("chunks", [1, 4])
@pytest.mark.parametrize("case", list(DL_CASES))
def test_decode_dl_v4(case, chunks):
    """V from the side pool against fp32 attention over the same dequantized FP4 V (K from the FP8 pool, whose V is
    NaN)."""
    q_lens, kv_lens = DL_CASES[case]
    run_v4_case(q_lens, kv_lens, seed=50, chunks=chunks)


@pytest.mark.skipif(BUNDLE_SM != 107, reason="FP4-V decode is sm_107a only")
@pytest.mark.parametrize("spread", [0.0, 6.0, 12.0])
def test_decode_dl_v4_scale_range(spread):
    """Per-token V magnitudes over ~e^(+-2 spread) (block exponents far from 0 and from each other in one 32-token
    block)."""
    q_lens, kv_lens = [6, 6, 1], [5000, 129, 40_000]
    batch = Batch(q_lens, kv_lens, pad_tokens=2, seed=60)
    v4 = random_v4_cache(batch.num_pages, seed=61, spread=spread)
    run_v4_case(q_lens, kv_lens, seed=62, batch=batch, v4=v4)


@pytest.mark.skipif(BUNDLE_SM != 107, reason="FP4-V decode is sm_107a only")
@pytest.mark.parametrize("nseq", [32, 160])
def test_decode_dl_v4_batch(nseq):
    g = torch.Generator().manual_seed(200 + nseq)
    kv_lens = torch.randint(1000, 12000, (nseq,), generator=g).tolist()
    run_v4_case([6] * nseq, kv_lens, seed=70 + nseq, seqs=list(range(0, nseq, max(1, nseq // 16))))


@pytest.mark.skipif(BUNDLE_SM != 107, reason="FP4-V decode is sm_107a only")
def test_decode_dl_v4_ragged_long_deterministic():
    """C384-shaped verify batch (32 x q6, 30K-160K): bitwise repeatable, spot-checked against the reference."""
    g = torch.Generator().manual_seed(81)
    kv_lens = torch.randint(30_000, 160_000, (32,), generator=g).tolist()
    out, _, (q, cache, v4, batch) = run_v4_case([6] * 32, kv_lens, seed=82, seqs=[0, 11, 31])
    out2 = torch.zeros_like(out)
    run_decode_dl(out2, q, cache, batch, max_q_len=6, v4=v4)
    torch.cuda.synchronize()
    assert torch.equal(out, out2)


@pytest.mark.skipif(BUNDLE_SM != 107, reason="FP4-V decode is sm_107a only")
def test_decode_dl_v4_end_to_end():
    """prep (FP8 pool + side pool) of a verify step on random history, then decode_dl with v4: matches fp32 attention
    over the side pool's V, and the step's own tokens are read from it."""
    q_lens, kv_lens = [6, 6, 1, 6], [129, 70_000, 5, 1000]
    batch = Batch(q_lens, kv_lens, seed=90)
    cache = random_kv_cache(batch.num_pages, seed=91)
    v4 = random_v4_cache(batch.num_pages, seed=92)
    g = torch.Generator(device=DEV).manual_seed(93)
    qkv = (torch.randn(batch.T, QKV_DIM, device=DEV, generator=g) * 2).to(torch.bfloat16)
    qw = (torch.randn(D, device=DEV, generator=g) * 0.2).to(torch.bfloat16)
    kw = (torch.randn(D, device=DEV, generator=g) * 0.2).to(torch.bfloat16)
    q = torch.zeros(batch.T, HQ, D, dtype=FP8, device=DEV)
    attn.prep(
        q_fp8=ptr(q), kv_cache=ptr(cache), qkv=ptr(qkv), q_norm_w=ptr(qw), k_norm_w=ptr(kw),
        positions=ptr(batch.positions), page_table=ptr(batch.page_table), page_table_stride=batch.stride,
        cu_seqlens_q=ptr(batch.cu), num_seqs=batch.B, num_tokens=batch.T, v4_cache=ptr(v4), stream=stream(),
    )
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    run_decode_dl(out, q, cache, batch, max_q_len=6, v4=v4)
    torch.cuda.synchronize()
    _, _, rv = ref_prep(qkv, qw, kw, batch.positions)
    rc, rs = v4_quant_ref(rv.float())
    vq = E2M1[rc] * rs[..., None]  # the step's own V as the side pool must hold it
    cu, pos = batch.cu.tolist(), batch.positions.tolist()
    for b in range(batch.B):
        got = gather_v4(v4, batch, b)
        for t in range(cu[b], cu[b + 1]):
            assert torch.equal(got[:, pos[t]], vq[t]), (b, t)
    assert_close_attn(out, ref_attention(q, cache, batch, v4=v4), valid_rows(batch, range(batch.B)), rel_l2=V4_REL_L2,
                      rel_max=V4_REL_MAX)


@pytest.mark.skipif(BUNDLE_SM != 107, reason="FP4-V decode is sm_107a only")
@pytest.mark.parametrize("per_seq", [False, True])
def test_decode_dl_v4_dies(per_seq):
    """Die-local work split (FP8 pool die-localized, side pool interleaved: correct either way)."""
    from test_die import domain_count, probe

    if domain_count() != 2:
        pytest.skip("needs a 2-die GPU")
    sm_die, _, _ = probe()
    g = torch.Generator().manual_seed(95)
    nseq = 40
    kv_lens = torch.randint(100, 30_000, (nseq,), generator=g).tolist() + [1, 128, 129, 300]
    q_lens = torch.randint(1, 7, (nseq,), generator=g).tolist() + [1, 3, 6, 8]
    nseq += 4
    seq_dies = [b & 1 for b in range(nseq)] if per_seq else None
    batch, half = die_batch(q_lens, kv_lens, spilled=(5, 6), seed=96, seq_dies=seq_dies)
    cache = die_cache(half)
    run_v4_case(q_lens, kv_lens, seed=97, chunks=1, sm_die=sm_die, die_split=half if per_seq else 0, steal=0,
                batch=batch, cache=cache)


# Single store (--kv-dtype fp8_k8v4pt_single): attn.prep_k8v4, attn.image_k8v4, attn.decode_dl_k8v4

K8_PAGE = attn.K8_PAGE_BYTES


def k8v4_image_pt(batch, first):
    """Image page table of the prefill sequences [first, B): consecutive pages per sequence (the engine's layout),
    rows below `first` unused (-1); returns (pt [B, stride] int32, number of image pages)."""
    pt = torch.full((batch.B, batch.stride), -1, dtype=torch.int32)
    nxt = 0
    for b in range(first, batch.B):
        n = math.ceil(batch.kv_lens[b] / PAGE)
        pt[b, :n] = torch.arange(nxt, nxt + n, dtype=torch.int32)
        nxt += n
    return pt.to(DEV), nxt


def k8v4_image_ref(kpool, v4, batch, first, img_pt, image):
    """`image` (uint8 [n, HKV, PAGE, 2D], modified in place) as attn.image_k8v4 leaves it: for each sequence b >= first
    and page j below p0 = kv_len - q_len: rows < p0 K from the K pool, V = e4m3(fp32(e2m1) * s) (RN), rows >= p0 of
    that page zero."""
    codes, s = v4_unpack(v4)
    # e4m3 RN, saturating (torch's cast gives NaN above the e4m3 range)
    vdeq = (E2M1[codes] * s[..., None]).clamp(-448, 448).to(FP8).view(torch.uint8)  # [n, HKV, PAGE, D]
    kp = kpool.view(torch.uint8)
    for b in range(first, batch.B):
        p0 = batch.kv_lens[b] - batch.q_lens[b]
        for j in range(math.ceil(p0 / PAGE)):
            src, dst = batch.page_table[b, j].item(), img_pt[b, j].item()
            rows = min(PAGE, p0 - j * PAGE)
            image[dst] = 0
            image[dst, :, :rows, :D] = kp[src, :, :rows]
            image[dst, :, :rows, D:] = vdeq[src, :, :rows]
    return image


def run_image_k8v4(image, kpool, v4, batch, first, img_pt):
    attn.image_k8v4(
        image=attn.K8v4Image(ptr(image), image.shape[0], ptr(img_pt), first), k_cache=ptr(kpool), v4_cache=ptr(v4),
        num_pages=kpool.shape[0],
        seqs=attn.PagedSeqs(ptr(batch.page_table), batch.stride, ptr(batch.kv), ptr(batch.cu)), num_seqs=batch.B,
        max_kv_len=max(batch.kv_lens), stream=stream())


def k8v4_qkv(batch, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    qkv = (torch.randn(batch.T, QKV_DIM, device=DEV, generator=g) * 2).to(torch.bfloat16)
    qw = (torch.randn(D, device=DEV, generator=g) * 0.2).to(torch.bfloat16)
    kw = (torch.randn(D, device=DEV, generator=g) * 0.2).to(torch.bfloat16)
    return qkv, qw, kw


def run_prep(fn, q8, cache, qkv, qw, kw, batch, **extra):
    fn(q_fp8=ptr(q8), kv_cache=ptr(cache), qkv=ptr(qkv), q_norm_w=ptr(qw), k_norm_w=ptr(kw),
       positions=ptr(batch.positions), page_table=ptr(batch.page_table), page_table_stride=batch.stride,
       cu_seqlens_q=ptr(batch.cu), num_seqs=batch.B, num_tokens=batch.T, stream=stream(), **extra)


@pytest.mark.parametrize("pad", [0, 3])
def test_prep_k8v4(pad):
    """prep_k8v4: the K pool holds the bytes prep writes into the FP8 pool's K halves, the side pool and q_fp8 are
    prep's (with a v4_cache) bitwise, and the image rows of sequences >= first are prep's FP8 K | V rows; nothing else
    is written."""
    q_lens = [6, 1, 300, 129, 6, 2000]
    kv_lens = [128, 70000, 300, 262144, 133, 5000]
    first = 2
    batch = Batch(q_lens, kv_lens, pad_tokens=pad, seed=143)
    qkv, qw, kw = k8v4_qkv(batch, 144)
    cache = torch.zeros(batch.num_pages, HKV, PAGE, 2 * D, dtype=torch.uint8, device=DEV)
    v4a = torch.zeros(batch.num_pages, V4_PAGE, dtype=torch.uint8, device=DEV)
    q8a = torch.zeros(batch.T, HQ, D, dtype=FP8, device=DEV)
    run_prep(attn.prep, q8a, cache, qkv, qw, kw, batch, v4_cache=ptr(v4a))
    img_pt, n_img = k8v4_image_pt(batch, first)
    image = torch.full((n_img, HKV, PAGE, 2 * D), 0x3C, dtype=torch.uint8, device=DEV)
    kpool = torch.zeros(batch.num_pages, HKV, PAGE, D, dtype=torch.uint8, device=DEV)
    v4b = torch.zeros_like(v4a)
    q8b = torch.zeros_like(q8a)
    run_prep(attn.prep_k8v4, q8b, kpool, qkv, qw, kw, batch, v4_cache=ptr(v4b),
             image=attn.K8v4Image(ptr(image), n_img, ptr(img_pt), first))
    torch.cuda.synchronize()
    assert torch.equal(q8a.view(torch.uint8), q8b.view(torch.uint8))
    assert torch.equal(kpool, cache[..., :D])
    assert torch.equal(v4a, v4b)
    want = torch.full_like(image, 0x3C)
    cu, pos = batch.cu.tolist(), batch.positions.tolist()
    for b in range(first, batch.B):
        for t in range(cu[b], cu[b + 1]):
            src, dst = batch.page_table[b, pos[t] // PAGE].item(), img_pt[b, pos[t] // PAGE].item()
            want[dst, :, pos[t] % PAGE] = cache[src, :, pos[t] % PAGE]
    assert torch.equal(image, want)


@pytest.mark.parametrize("first", [0, 1])
def test_image_k8v4(first):
    """image_k8v4 against the torch reference, bitwise: histories ending mid-page, on a page boundary, empty; the rows
    from p0 on of the page holding p0 zero, the step's own pages untouched."""
    q_lens = [6, 1, 300, 129, 64, 5, 2048]
    kv_lens = [70_000, 128 * 3 + 1, 300, 128 * 9 + 129, 128 * 50 + 64, 1000, 140_000]
    batch = Batch(q_lens, kv_lens, seed=150)
    g = torch.Generator(device=DEV).manual_seed(151)
    kpool = torch.randn(batch.num_pages, HKV, PAGE, D, device=DEV, generator=g).to(FP8)
    v4 = random_v4_cache(batch.num_pages, seed=152, spread=6.0)
    img_pt, n_img = k8v4_image_pt(batch, first)
    image = torch.randint(0, 0x70, (n_img, HKV, PAGE, 2 * D), dtype=torch.uint8, device=DEV, generator=g)
    want = k8v4_image_ref(kpool, v4, batch, first, img_pt, image.clone())
    run_image_k8v4(image, kpool, v4, batch, first, img_pt)
    torch.cuda.synchronize()
    bad = (image != want).sum().item()
    assert bad == 0, f"{bad} image bytes differ"


@pytest.mark.skipif(BUNDLE_SM != 107, reason="FP4-V decode is sm_107a only")
@pytest.mark.parametrize("case", ["one", "c384", "ragged"])
def test_decode_dl_k8v4(case):
    """decode_dl_k8v4 over the K pool equals decode_dl over an FP8 pool holding the same K (its V NaN), bitwise, and
    matches fp32 attention over the side pool's V."""
    g = torch.Generator().manual_seed(160)
    q_lens, kv_lens = {
        "one": ([6], [70_000]),
        "c384": ([6] * 32, torch.randint(30_000, 160_000, (32,), generator=g).tolist()),
        "ragged": ([1, 6, 3, 8, 6], [1, 129, 5000, 128 * 7, 262_144]),
    }[case]
    out, _, (q, cache, v4, batch) = run_v4_case(q_lens, kv_lens, seed=161, seqs=[0, len(q_lens) - 1])
    kpool = cache.view(torch.uint8)[..., :D].contiguous()
    out2 = torch.zeros_like(out)
    attn.decode_dl_k8v4(
        out=ptr(out2), q_fp8=ptr(q), kv_cache=ptr(kpool), num_pages=kpool.shape[0], v4=ptr(v4),
        seqs=attn.PagedSeqs(ptr(batch.page_table), batch.stride, ptr(batch.kv), ptr(batch.cu)),
        sm_die=None, num_seqs=batch.B, num_tokens=batch.T, max_q_len=max(batch.q_lens), die_split_page=0,
        chunks_per_sm=2, steal=True, softmax_scale=SCALE, workspace=ptr(WORKSPACE), workspace_bytes=WS_BYTES,
        stream=stream())
    torch.cuda.synchronize()
    assert torch.equal(out, out2)


@pytest.mark.parametrize("kf", [False, True])
def test_prefill_k8v4_end_to_end(kf):
    """A mixed step on the single store: image_k8v4, prep_k8v4 (pools + images), then prefill attention (trtllm-gen /
    KF) over the images: the image holds the dequantized history and the step's own FP8 rows, and the prefill matches
    fp32 attention over the image; decode_dl_k8v4 reads the step's own rows from the pools."""
    bd = 2
    if kf:
        q_lens, kv_lens = [6, 6, 512, 37, 2048], [5000, 70_000, 40_000, 4096 + 37, 100_000]
    else:
        q_lens, kv_lens = [6, 6, 512, 37, 300], [5000, 70_000, 900, 128 * 5 + 37, 300]
    batch = Batch(q_lens, kv_lens, pad_tokens=3, seed=170, stride=KF_STRIDE if kf else None)
    g = torch.Generator(device=DEV).manual_seed(171)
    kpool = torch.randn(batch.num_pages, HKV, PAGE, D, device=DEV, generator=g).to(FP8)
    v4 = random_v4_cache(batch.num_pages, seed=172)
    qkv, qw, kw = k8v4_qkv(batch, 173)
    img_pt, n_img = k8v4_image_pt(batch, bd)
    image = torch.zeros(n_img, HKV, PAGE, 2 * D, dtype=torch.uint8, device=DEV)
    q = torch.zeros(batch.T, HQ, D, dtype=FP8, device=DEV)
    want = k8v4_image_ref(kpool, v4, batch, bd, img_pt, image.clone())
    fp8 = torch.zeros(batch.num_pages, HKV, PAGE, 2 * D, dtype=torch.uint8, device=DEV)  # prep's own FP8 rows
    run_prep(attn.prep, torch.zeros_like(q), fp8, qkv, qw, kw, batch, v4_cache=None)
    run_image_k8v4(image, kpool, v4, batch, bd, img_pt)
    run_prep(attn.prep_k8v4, q, kpool, qkv, qw, kw, batch, v4_cache=ptr(v4),
             image=attn.K8v4Image(ptr(image), n_img, ptr(img_pt), bd))
    torch.cuda.synchronize()
    cu, pos = batch.cu.tolist(), batch.positions.tolist()
    for b in range(bd, batch.B):
        for t in range(cu[b], cu[b + 1]):
            src, dst = batch.page_table[b, pos[t] // PAGE].item(), img_pt[b, pos[t] // PAGE].item()
            want[dst, :, pos[t] % PAGE] = fp8[src, :, pos[t] % PAGE]
    assert torch.equal(image, want), "image bytes differ"
    img = image.view(FP8)
    ib = Batch(q_lens, kv_lens, pad_tokens=3, seed=170, stride=batch.stride)
    ib.page_table = img_pt
    out = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
    plan = make_plan(ib, bd, True, kf=kf)
    assert (plan.tactic == KF) == kf
    run_prefill(out, q, img, ib, first=bd, plan=plan)
    torch.cuda.synchronize()
    assert_close_attn(out, ref_attention(q, img, ib, range(bd, batch.B)), valid_rows(batch, range(bd, batch.B)))
    if BUNDLE_SM == 107:
        db = Batch(q_lens[:bd], kv_lens[:bd], seed=170)
        db.page_table, db.stride = batch.page_table[:bd].contiguous(), batch.stride
        dout = torch.zeros(batch.T, OUT_DIM, dtype=torch.bfloat16, device=DEV)
        attn.decode_dl_k8v4(
            out=ptr(dout), q_fp8=ptr(q), kv_cache=ptr(kpool), num_pages=kpool.shape[0], v4=ptr(v4),
            seqs=attn.PagedSeqs(ptr(db.page_table), db.stride, ptr(db.kv), ptr(db.cu)), sm_die=None, num_seqs=bd,
            num_tokens=batch.T, max_q_len=6, die_split_page=0, chunks_per_sm=2, steal=True, softmax_scale=SCALE,
            workspace=ptr(WORKSPACE), workspace_bytes=WS_BYTES, stream=stream())
        torch.cuda.synchronize()
        kfp8 = torch.zeros(batch.num_pages, HKV, PAGE, 2 * D, dtype=torch.uint8, device=DEV)
        kfp8[..., :D] = kpool.view(torch.uint8)
        assert_close_attn(dout, ref_attention(q, kfp8.view(FP8), db, range(bd), v4=v4), valid_rows(db, range(bd)),
                          rel_l2=V4_REL_L2, rel_max=V4_REL_MAX)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"] + sys.argv[1:]))
