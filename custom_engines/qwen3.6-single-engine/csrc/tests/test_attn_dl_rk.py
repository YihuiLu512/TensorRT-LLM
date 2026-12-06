"""attn.decode_dl_rk (attn_dl over RubiKV compressed pages + FP8 window ring + sinks) against attn.decode_dl on the
equivalent FP8 image (every key / value the RubiKV kernel reads, at the same value) and an fp32 reference. Pages are
built by rk_pack.py from the format spec, independently of the engine's encoder.

Run on a GPU node with the _q36k extension (csrc/tests/q36k.py):  python3 -m pytest -q csrc/tests/test_attn_dl_rk.py
"""
import json
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import rk_pack as RP  # noqa: E402
import test_attn as T  # noqa: E402
from q36k import attn, ptr, stream  # noqa: E402

DEV = "cuda"
SCALE = 1.0 / 256  # (1/16) / D, D = 16 in every layer of the 4-bit recipe


class Case:
    """Sequences (first row p0, q_len) as the engine stores them under RubiKV, plus the FP8 image of the same keys."""

    def __init__(self, p0s, q_lens, seed=0, with_delta=True, sigma=(2.0, 40.0)):
        g = torch.Generator(device=DEV).manual_seed(seed)
        gc = torch.Generator().manual_seed(seed)
        self.q_lens = list(q_lens)
        self.kv_lens = [p + q for p, q in zip(p0s, q_lens)]
        B = len(p0s)
        self.batch = T.Batch(self.q_lens, self.kv_lens, seed=seed)  # FP8 image page table / rows
        S = B + 3
        self.slots = torch.randperm(S, generator=gc)[:B].to(torch.int32)
        npc = [math.ceil(RP.ws_of(p) / RP.PAGE) for p in p0s]
        P = sum(npc) + 2
        perm = torch.randperm(P, generator=gc).tolist()

        def garbage(*shape):
            return torch.randint(0, 256, shape, dtype=torch.uint8, device=DEV, generator=g)

        self.pages = garbage(P, 2, RP.SLAB)
        self.window = garbage(RP.RING * S, 2, RP.PAGE, 512)  # window page pool (ids spread like the former ring)
        self.sinks = garbage(S, 2, RP.SINKS, 512)
        self.image = garbage(self.batch.num_pages, 2, RP.PAGE, 512).view(RP.FP8)
        width = max(1, max(npc), max(math.ceil(L / RP.PAGE) for L in self.kv_lens)) + 1
        self.pt = torch.full((B, width), -1, dtype=torch.int32)
        self.wpt = torch.full((B, width), -1, dtype=torch.int32)  # window page table, same rows / stride
        sig_k = torch.empty(2, 256, device=DEV).uniform_(*sigma, generator=g)
        sig_v = torch.empty(2, 256, device=DEV).uniform_(*sigma, generator=g)
        delta = torch.zeros(2, 256, device=DEV)
        delta[:, 128:] = torch.randint(0, 2, (2, 128), device=DEV, generator=g).float()
        img_pt = self.batch.page_table.cpu()
        o = 0
        self.mx_keys = 0
        for b, (p0, L) in enumerate(zip(p0s, self.kv_lens)):
            ws, nb, s = RP.ws_of(p0), math.ceil(L / RP.PAGE), int(self.slots[b])
            ck = (torch.randn(L, 2, 256, device=DEV, generator=g) * sig_k).to(RP.FP8).float()
            cv = (torch.randn(L, 2, 256, device=DEV, generator=g) * sig_v).to(RP.FP8).float()
            kimg, vimg = ck.clone(), cv.clone()
            for k in range(npc[b]):
                pid = perm[o]
                o += 1
                self.pt[b, k] = pid
                for h in range(2):
                    slab, dk, dv = RP.encode_block(ck[128 * k:128 * k + 128, h], cv[128 * k:128 * k + 128, h], delta[h],
                                                   with_delta)
                    if (ws & 127) and k == ws // 128:
                        RP.stale_unit1(slab, g)
                    self.pages[pid, h] = slab
                    lo, hi = max(128 * k, RP.SINKS), min(128 * k + 128, ws)
                    kimg[lo:hi, h] = dk[lo - 128 * k:hi - 128 * k]
                    vimg[lo:hi, h] = dv[lo - 128 * k:hi - 128 * k]
                self.mx_keys += max(0, min(128 * k + 128, ws) - max(128 * k, RP.SINKS))
            assert torch.equal(kimg.to(RP.FP8).float(), kimg) and torch.equal(vimg.to(RP.FP8).float(), vimg)
            for k in range(ws // 128, nb):  # window pages: codes of blocks with keys >= ws (rows below L)
                r = k % RP.RING
                wp = (r & 1) * S * (RP.RING // 2) + s * (RP.RING // 2) + r // 2
                self.wpt[b, k] = wp
                n = min(128, L - 128 * k)
                self.window[wp, :, :n] = RP.fp8_page_rows(ck[128 * k:128 * k + n], cv[128 * k:128 * k + n]).permute(
                    1, 0, 2).view(torch.uint8)
            if ws > 0:
                self.sinks[s] = RP.fp8_page_rows(ck[:RP.SINKS], cv[:RP.SINKS]).permute(1, 0, 2).view(torch.uint8)
            for k in range(nb):
                n = min(128, L - 128 * k)
                self.image[img_pt[b, k], :, :n] = RP.fp8_page_rows(kimg[128 * k:128 * k + n],
                                                                    vimg[128 * k:128 * k + n]).permute(1, 0, 2)
        self.pt = self.pt.to(DEV)
        self.wpt = self.wpt.to(DEV)
        self.slots = self.slots.to(DEV)
        self.kv = attn.RkKv(self.pages.data_ptr(), P, self.window.data_ptr(), RP.RING * S, self.wpt.data_ptr(),
                            self.sinks.data_ptr(), S)
        self.q = T.random_q(self.batch.T, seed=seed + 1)


def run_rk(out, case, max_q_len=6, sm_die=None, chunks=1):
    b = case.batch
    attn.decode_dl_rk(
        out=ptr(out), q_fp8=ptr(case.q), kv=case.kv,
        seqs=attn.PagedSeqs(ptr(case.pt), case.pt.shape[1], ptr(b.kv), ptr(b.cu)),
        slots=ptr(case.slots), sm_die=ptr(sm_die), num_seqs=b.B,
        num_tokens=b.T, max_q_len=max_q_len, chunks_per_sm=chunks, softmax_scale=SCALE, workspace=ptr(T.WORKSPACE),
        workspace_bytes=T.WS_BYTES, stream=stream())


def run_fp8(out, case, max_q_len=6, sm_die=None, chunks=1):
    T.run_decode_dl(out, case.q, case.image, case.batch, max_q_len=max_q_len, sm_die=sm_die, chunks=chunks, steal=0,
                    scale=SCALE)


def ref_attention(case, seqs=None):
    """fp32 causal attention over the image's dequantized keys (the values both kernels read)."""
    b = case.batch
    out = torch.zeros(b.T, T.HQ, T.D, device=DEV)
    cu = b.cu.tolist()
    for s in seqs if seqs is not None else range(b.B):
        q0, q1, n = cu[s], cu[s + 1], b.kv_lens[s]
        k, v = T.gather_kv(case.image, b, s)
        q = case.q[q0:q1].float().view(q1 - q0, T.HKV, T.HQ // T.HKV, T.D).permute(1, 0, 2, 3)
        sc = torch.einsum("hngd,hkd->hngk", q, k) * SCALE
        lim = n - (q1 - q0) + torch.arange(q1 - q0, device=DEV)
        sc.masked_fill_((torch.arange(n, device=DEV)[None, :] > lim[:, None])[None, :, None, :], float("-inf"))
        out[q0:q1] = torch.einsum("hngk,hkd->hngd", torch.softmax(sc, -1), v).permute(1, 0, 2, 3).reshape(
            q1 - q0, T.HQ, T.D)
    return out.view(b.T, T.HQ * T.D)


def compare(a, b, rows):
    """a vs b (bf16 outputs) on rows: differing elements, elements more than one bf16 ulp of their magnitude apart,
    largest difference / its row's max |b|, relL2."""
    a, b = a[rows].float(), b[rows].float()
    mag = torch.maximum(a.abs(), b.abs())
    ulp = torch.exp2(torch.floor(torch.log2(mag.clamp_min(1e-30))) - 7)
    d = (a - b).abs()
    return dict(n=a.numel(), neq=int((d > 0).sum()), gt1ulp=int((d > ulp).sum()),
                maxrowrel=float((d / b.abs().amax(1, keepdim=True).clamp_min(1e-30)).max()),
                rel=float((a - b).norm() / b.norm().clamp_min(1e-30)), finite=bool(torch.isfinite(a).all()))


def valid_rows(case):
    return T.valid_rows(case.batch, range(case.batch.B))


# p0 (first row) per sequence: every window-start shape (ws(p0) = 0; 64 = a C-half page 0; 128; 192 = C-half page 1;
# whole pages; C-half far in; long), q_len 6 / 1 alternating
P0S = [1000, 1100, 1200, 1250, 3967, 5000, 9180, 20000, 70000]


def metrics_case(p0s, q_lens, seed, dies, with_delta=True):
    from test_die import domain_count, probe

    sm_die = probe()[0] if dies and domain_count() == 2 else None
    case = Case(p0s, q_lens, seed=seed, with_delta=with_delta)
    rows = valid_rows(case)
    o_rk = torch.zeros(case.batch.T, T.OUT_DIM, dtype=torch.bfloat16, device=DEV)
    o_f8 = torch.zeros_like(o_rk)
    o_rk2 = torch.zeros_like(o_rk)
    mq = max(q_lens)
    run_rk(o_rk, case, mq, sm_die)
    run_rk(o_rk2, case, mq, sm_die)
    run_fp8(o_f8, case, mq, sm_die)
    torch.cuda.synchronize()
    ref = ref_attention(case)
    per_seq = [dict(p0=p, ws=RP.ws_of(p), **compare(o_rk, o_f8, T.valid_rows(case.batch, [b])))
               for b, p in enumerate(p0s)] if len(p0s) <= 16 else []
    return dict(rk_vs_fp8=compare(o_rk, o_f8, rows), rk_vs_ref=compare(o_rk, ref, rows),
                fp8_vs_ref=compare(o_f8, ref, rows), repeat_equal=bool(torch.equal(o_rk, o_rk2)),
                mx_keys=case.mx_keys, per_seq=per_seq)


def assert_good(m):
    """The RubiKV kernel reads the same key / value values as the FP8 kernel on the image, but through other items (a
    separate 16-key sink item, compressed pages, ring pages) in another order and other chunk boundaries, so its lazy
    row max differs and with it the FP8 rounding of P (~2^-9 relative per probability): measured ~25 % of the outputs
    differ, ~6 % by more than one bf16 ulp, at most ~1.7 ulps of the row's largest output. Checked here: as accurate as
    the FP8 kernel against fp32 (relL2 and worst element) and within 2 bf16 ulps of the row max of the FP8 kernel's
    rows. Bitwise equality needs equal chunk boundaries, which depend on the whole batch's item count (a sink item and
    C-half items add to it): test_decode_dl_rk_window_bitwise checks it on batches without compressed keys."""
    a, r, f = m["rk_vs_fp8"], m["rk_vs_ref"], m["fp8_vs_ref"]
    assert a["finite"] and m["repeat_equal"], m
    assert r["rel"] < 1.1 * f["rel"] + 1e-4 and r["maxrowrel"] < 1.5 * f["maxrowrel"] + 5e-4, m
    assert a["maxrowrel"] < 2 ** -7, m


@pytest.mark.parametrize("dies", [False, True])
@pytest.mark.parametrize("qmode", ["q6q1", "q1"])
def test_decode_dl_rk(qmode, dies):
    q_lens = [6 if i % 2 == 0 else 1 for i in range(len(P0S))] if qmode == "q6q1" else [1] * len(P0S)
    m = metrics_case(P0S, q_lens, seed=3, dies=dies)
    if os.environ.get("Q36K_TEST_VERBOSE"):
        print(json.dumps(m))
    assert m["mx_keys"] > 0
    assert_good(m)


@pytest.mark.parametrize("dies", [False, True])
def test_decode_dl_rk_window_bitwise(dies):
    """Every sequence inside the FP8 window (ws = 0: no sink item, no compressed items): the RubiKV kernel's item list
    is the FP8 kernel's page list (ring pages for image pages), so chunks, merges and MMAs are the same: bitwise equal,
    with and without a die table."""
    p0s = [0, 10, 63, 64, 127, 128, 500, 1000, 1086, 700, 255, 300]
    m = metrics_case(p0s, [6 if i % 2 == 0 else 1 for i in range(len(p0s))], seed=7, dies=dies)
    assert m["mx_keys"] == 0 and all(s["ws"] == 0 for s in m["per_seq"])
    assert m["rk_vs_fp8"]["neq"] == 0, m["rk_vs_fp8"]


def test_decode_dl_rk_batch():
    """64 sequences of 2K-40K at q_len 6 (the many-decoder kernel)."""
    g = torch.Generator().manual_seed(5)
    p0s = torch.randint(2000, 40000, (64,), generator=g).tolist()
    assert_good(metrics_case(p0s, [6] * 64, seed=5, dies=True))


def test_decode_dl_rk_missing_delta():
    """Pages packed without the V scale offset delta (Stanley's byte-exact V scales) against the c-unit reference."""
    m = metrics_case(P0S, [6, 1] * 4 + [6], seed=3, dies=True, with_delta=False)
    with pytest.raises(AssertionError):
        assert_good(m)
