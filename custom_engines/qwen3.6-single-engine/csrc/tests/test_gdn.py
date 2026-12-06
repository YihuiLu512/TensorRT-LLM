"""GDN kernels vs a torch fp32 reference of the recurrent form (notes/model-and-recipe.md §2.3-2.5).

Run on a GPU node: PYTHONPATH=<dir of _q36k.abi3.so> python3 -m pytest -q csrc/tests/test_gdn.py
Uses the real layer-0 GDN weights (conv1d, A_log, dt_bias, norm) when the HF checkpoint is reachable
(Q36_MODEL_DIR or the ComputeLab HF cache), else random ones.
"""
import glob
import json
import os
import random
import time

import pytest
import torch
import torch.nn.functional as F

from q36k import InvalidArgError, gdn, gemm, stream

DEV = "cuda"
HK, HV, D = gdn.NUM_K_HEADS, gdn.NUM_V_HEADS, gdn.HEAD_DIM
CONV, QKVZ, BA, OUT = gdn.CONV_DIM, gdn.CONV_DIM + HV * D, gdn.BA_DIM, HV * D
MAXQ, CONV_ROWS, CKPT = gdn.MAX_Q_LEN, gdn.CONV_ROWS, gdn.CKPT_EVERY
PEND_BYTES = gdn.PEND_BYTES
MODEL_DIR = os.environ.get(
    "Q36_MODEL_DIR",
    "/home/scratch.yibaim_coreai_1/cache/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots/"
    "995ad96eacd98c81ed38be0c5b274b04031597b0",
)

# Tolerances (relative L2 error vs the fp32 reference). The decode kernel keeps the state in fp32 registers
# (only bf16 rounding of the output and of the stored state); the chunked prefill uses bf16 tensor-core
# operands (T, W, U, S, V', Aqk), as FLA / FlashInfer do.
TOL_DECODE_OUT = 1e-2
TOL_PREFILL_OUT = 2.5e-2
TOL_STATE = 1.5e-2


OUT_PROJ_N = 2048  # N of the out_proj GEMM that consumes the MXFP8 output
# Q36K_GDN_DECODE=small | mid | mid3 runs every decode test against gdn.decode_small / decode_mid / decode_mid3 (same
# arguments and contract; small: up to rounding, mid / mid3: bitwise; mid3: max_q <= 6); DECODE_DEFAULT stays the
# persistent kernel's entry.
DECODE_DEFAULT = gdn.decode
DECODE = {"small": gdn.decode_small, "mid": gdn.decode_mid, "mid3": gdn.decode_mid3}.get(
    os.environ.get("Q36K_GDN_DECODE"), gdn.decode)
# test / bench hook of the prefill: the forced tactic by label (None: automatic): ours (the chunk passes), FlashInfer
# v_split 1 / 2, the context-parallel FlashInfer tactic (single sequences; num_segments 0: the cost model's count)
TACTICS = {"auto": None, "ours": gdn.PrefillTactic.Chunked(), "fi": gdn.PrefillTactic.FlashInfer(v_split=1),
           "fi-vs2": gdn.PrefillTactic.FlashInfer(v_split=2),
           "fi-cp": gdn.PrefillTactic.ContextParallel(num_segments=0)}


def pend_bound(mq):
    """The largest pending count a decode call of bound mq folds (Q36K_GDN_PEND_BOUND)."""
    return mq if mq > 6 else 6


def dec_ba(ba, xn=None, w_ba=None):
    """Gate arguments of a decode call (keywords): the ba rows, or (ba None) the in_proj_ba input rows xn
    [rows, HIDDEN] and weight w_ba [64, HIDDEN] (in-kernel in_proj_ba)."""
    if ba is not None:
        return dict(ba=vptr(ba), ld_ba=BA, xn=None, ld_xn=0, w_ba=None)
    return dict(ba=None, ld_ba=BA, xn=vptr(xn), ld_xn=xn.stride(0), w_ba=vptr(w_ba))


class force_tactic:
    """Context manager: gdn.prefill calls inside use prefill tactic t (a gdn.PrefillTactic; None: automatic)."""

    def __init__(self, t):
        self.t = t

    def __enter__(self):
        self.prev = gdn.prefill_force_tactic(self.t)
        return self

    def __exit__(self, *exc):
        gdn.prefill_force_tactic(self.prev)


def vptr(t):
    return None if t is None else t.data_ptr()


# ---------------------------------------------------------------------------------------------------------------
# weights


class Weights:
    def __init__(self, layer=0, seed=0):
        t = self._load(layer)
        if t is None:
            g = torch.Generator().manual_seed(seed)
            t = {
                "conv1d.weight": (torch.randn(CONV, 1, 4, generator=g) * 0.3),
                "A_log": torch.log(torch.rand(HV, generator=g) * 15 + 1),
                "dt_bias": torch.randn(HV, generator=g) * 0.5,
                "norm.weight": 1 + 0.1 * torch.randn(D, generator=g),
            }
            self.real = False
        else:
            self.real = True
        self.conv_w_hf = t["conv1d.weight"].to(DEV, torch.bfloat16).contiguous()
        self.a_log_hf = t["A_log"].to(DEV, torch.bfloat16).contiguous()
        self.dt_bias_hf = t["dt_bias"].to(DEV, torch.bfloat16).contiguous()
        self.norm_hf = t["norm.weight"].to(DEV, torch.bfloat16).contiguous()
        self.w = self.conv_w_hf.float().view(CONV, 4)
        self.neg_a = -torch.exp(self.a_log_hf.float())
        self.dtb = self.dt_bias_hf.float()
        self.normw = self.norm_hf.float()
        self.params = torch.empty(gdn.LAYER_PARAMS_BYTES, dtype=torch.uint8, device=DEV)
        gdn.prepare_layer(params=vptr(self.params), conv1d_weight=vptr(self.conv_w_hf), a_log=vptr(self.a_log_hf),
                          dt_bias=vptr(self.dt_bias_hf), norm_weight=vptr(self.norm_hf), stream=stream())

    @staticmethod
    def _load(layer):
        idx = os.path.join(MODEL_DIR, "model.safetensors.index.json")
        if not os.path.exists(idx):
            return None
        from safetensors import safe_open
        wm = json.load(open(idx))["weight_map"]
        pre = f"model.language_model.layers.{layer}.linear_attn."
        out = {}
        for name in ("conv1d.weight", "A_log", "dt_bias", "norm.weight"):
            with safe_open(os.path.join(MODEL_DIR, wm[pre + name]), framework="pt") as f:
                out[name] = f.get_tensor(pre + name)
        return out


@pytest.fixture(scope="module")
def W():
    return Weights()


# ---------------------------------------------------------------------------------------------------------------
# reference (fp32, recurrent form)


def ref_gated_norm(o, z, normw):
    """o: [L, 32, 128] (bf16 values), z: [L, 4096]."""
    L = o.shape[0]
    zz = z.float().view(L, HV, D)
    n = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * normw
    return (n * F.silu(zz)).reshape(L, OUT)


def ref_run(Wt, S, hist, qkvz, ba, snap_at=()):
    """Process tokens qkvz/ba [L, *] (bf16) from state S [32,128,128] f32 and conv history hist [3, 8192] (f32 of
    bf16). Returns out [L, 4096] f32 (the bf16-rounded output), the final S (f32, unrounded), the new history
    (last 3 inputs) and {j: S after j tokens} for j in snap_at."""
    L = qkvz.shape[0]
    x = qkvz[:, :CONV].float()
    full = torch.cat([hist, x], 0)
    y = sum(Wt.w[:, j] * full[j:j + L] for j in range(4))
    y = F.silu(y).bfloat16().float()
    q = y[:, :2048].view(L, HK, D)
    k = y[:, 2048:4096].view(L, HK, D)
    v = y[:, 4096:].view(L, HV, D)
    q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * D ** -0.5
    k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
    q = q.repeat_interleave(HV // HK, dim=1)
    k = k.repeat_interleave(HV // HK, dim=1)
    b = ba[:, :HV].float()
    a = ba[:, HV:].float()
    g = Wt.neg_a * F.softplus(a + Wt.dtb)
    beta = torch.sigmoid(b)
    dec = torch.exp(g)
    S = S.clone()
    outs = []
    snaps = {}
    if 0 in snap_at:
        snaps[0] = S.clone()
    for t in range(L):
        S.mul_(dec[t][:, None, None])
        u = beta[t][:, None] * (v[t] - torch.einsum("hvk,hk->hv", S, k[t]))
        S.add_(u[:, :, None] * k[t][:, None, :])
        outs.append(torch.einsum("hvk,hk->hv", S, q[t]))
        if t + 1 in snap_at:
            snaps[t + 1] = S.clone()
    o = torch.stack(outs).bfloat16().float() if L else torch.zeros(0, HV, D, device=DEV)
    out = ref_gated_norm(o, qkvz[:, CONV:], Wt.normw)
    return out, S, full[-3:].clone(), snaps


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


# ---------------------------------------------------------------------------------------------------------------
# harness


class Pools:
    def __init__(self, nslots):
        self.ssm = torch.zeros(nslots, HV, D, D, dtype=torch.bfloat16, device=DEV)
        self.conv = torch.zeros(nslots, CONV_ROWS, CONV, dtype=torch.bfloat16, device=DEV)
        self.pend = torch.zeros(nslots, PEND_BYTES, dtype=torch.uint8, device=DEV)
        self.n_commit = torch.zeros(nslots, dtype=torch.int32, device=DEV)
        self.ck_ssm = torch.zeros(nslots, HV, D, D, dtype=torch.bfloat16, device=DEV)
        self.ck_conv = torch.zeros(nslots, 3, CONV, dtype=torch.bfloat16, device=DEV)

    def state(self):
        return gdn.State(vptr(self.ssm), HV * D * D, vptr(self.conv), CONV_ROWS * CONV, vptr(self.pend), PEND_BYTES)

    def ckpt(self):
        return gdn.Ckpt(vptr(self.ck_ssm), HV * D * D, vptr(self.ck_conv), 3 * CONV)


def i32(x):
    return torch.tensor(x, dtype=torch.int32, device=DEV)


def make_batch(cu, positions, slots, ckpt_start=None, ckpt_dst=None):
    keep = [cu, positions, slots, ckpt_start, ckpt_dst]
    b = gdn.Batch(*[vptr(t) for t in keep])
    return b, keep


class QBuf:
    """MXFP8 output buffers for the out_proj GEMM of m rows (filled with garbage to check every byte is written)."""

    def __init__(self, m):
        self.m = m
        self.xq = torch.full((m, OUT), 0x7F, dtype=torch.uint8, device=DEV)
        self.xsf = torch.full((gemm.mxfp8_act_sf_bytes(m, OUT_PROJ_N, OUT),), 0xAB, dtype=torch.uint8,
                              device=DEV)

    def arg(self):
        return gdn.Mxfp8(vptr(self.xq), vptr(self.xsf), self.m, OUT_PROJ_N)

    @staticmethod
    def of(x):
        """What gemm.quant_mxfp8 makes of bf16 rows x (the reference of the fused output)."""
        q = QBuf(x.shape[0])
        gemm.quant_mxfp8(vptr(q.xq), vptr(q.xsf), vptr(x), x.stride(0), q.m, OUT_PROJ_N, OUT, stream())
        torch.cuda.synchronize()
        return q


def run_prefill(Wt, P, qkvz, ba, seqs, row0=0, rows=None, ckpts=None, quant=None):
    """seqs: list of (row_start, len, pos0, slot). ckpts: per seq list of destination ckpt slots (or None).
    quant: QBuf receiving the MXFP8 output (out rows are then scratch)."""
    n = len(seqs)
    rows = rows if rows is not None else qkvz.shape[0] - row0
    cu = [s[0] for s in seqs] + [seqs[-1][0] + seqs[-1][1]]
    assert all(cu[i] + seqs[i][1] == cu[i + 1] for i in range(n))
    positions = torch.zeros(qkvz.shape[0], dtype=torch.int32)
    for (r, L, p0, _) in seqs:
        positions[r:r + L] = torch.arange(p0, p0 + L, dtype=torch.int32)
    ck_start, ck_dst = None, None
    if ckpts is not None:
        starts, dsts = [], []
        for c in ckpts:
            starts.append(len(dsts))
            dsts.extend(c)
        ck_start, ck_dst = i32(starts), i32(dsts + [-1])
    b, keep = make_batch(i32(cu), positions.to(DEV), i32([s[3] for s in seqs]), ck_start, ck_dst)
    out = torch.full((qkvz.shape[0], OUT), float("nan"), dtype=torch.bfloat16, device=DEV)
    wsb = gdn.prefill_workspace_bytes(n, rows)
    ws = torch.empty(wsb, dtype=torch.uint8, device=DEV)
    gdn.prefill(out=vptr(out), ld_out=OUT, quant=quant.arg() if quant else None, state=P.state(), ckpt=P.ckpt(),
                num_commit=vptr(P.n_commit), qkvz=vptr(qkvz), ld_qkvz=QKVZ, ba=vptr(ba), ld_ba=BA, params=vptr(Wt.params),
                batch=b, num_seqs=n, row0=row0, num_rows=rows, conv_done=None, workspace=vptr(ws), workspace_bytes=wsb,
                stream=stream())
    torch.cuda.synchronize()
    return out


def run_decode(Wt, P, qkvz, ba, seqs, ckpt_dst=None, quant=None, bf16_out=True, max_q=None, fn=None):
    """seqs: list of (row_start, T, pos_first, slot). quant: QBuf receiving the MXFP8 output; bf16_out=False
    passes out = NULL (returns None). max_q: the call's bound on T (default: the largest T, clamped to 1..MAXQ). fn: the
    entry point (default DECODE)."""
    n = len(seqs)
    if max_q is None:
        max_q = min(MAXQ, max(1, max(s[1] for s in seqs)))
    cu = [s[0] for s in seqs] + [seqs[-1][0] + seqs[-1][1]]
    positions = torch.zeros(qkvz.shape[0], dtype=torch.int32)
    for (r, T, p0, _) in seqs:
        positions[r:r + T] = torch.arange(p0, p0 + T, dtype=torch.int32)
    ck_start = i32(list(range(n))) if ckpt_dst is not None else None
    b, keep = make_batch(i32(cu), positions.to(DEV), i32([s[3] for s in seqs]), ck_start,
                         i32(ckpt_dst) if ckpt_dst is not None else None)
    out = torch.full((qkvz.shape[0], OUT), float("nan"), dtype=torch.bfloat16, device=DEV) if bf16_out else None
    fn = fn or DECODE
    fn(out=vptr(out), ld_out=OUT, quant=quant.arg() if quant else None, state=P.state(), ckpt=P.ckpt(),
       qkvz=vptr(qkvz), ld_qkvz=QKVZ, **dec_ba(ba), params=vptr(Wt.params), batch=b, num_commit=vptr(P.n_commit),
       num_seqs=n, max_q_len=max_q, stream=stream())
    torch.cuda.synchronize()
    return out


def run_commit(P, slots, pos_after, ckpt_dst=None, reset=True):
    """gdn.commit of one layer; n_commit must come back unchanged (it is shared by all layers). reset: then
    set n_commit[slot] = 0 as the caller does after the last layer."""
    n = len(slots)
    ck_start = i32(list(range(n))) if ckpt_dst is not None else None
    b, keep = make_batch(None, i32(pos_after), i32(slots), ck_start, i32(ckpt_dst) if ckpt_dst is not None else None)
    before = P.n_commit.clone()
    gdn.commit(state=P.state(), ckpt=P.ckpt(), batch=b, num_commit=vptr(P.n_commit), num_seqs=n, stream=stream())
    torch.cuda.synchronize()
    assert torch.equal(P.n_commit, before), "gdn.commit must not write n_commit"
    if reset:
        P.n_commit[i32(slots).long()] = 0


def rand_tokens(L, gen=None):
    qkvz = torch.randn(L, QKVZ, device=DEV, generator=gen).bfloat16()
    ba = (torch.randn(L, BA, device=DEV, generator=gen) * 1.5).bfloat16()
    return qkvz, ba


def rand_state(gen=None):
    S = (torch.randn(HV, D, D, device=DEV, generator=gen) * 0.05).bfloat16()
    hist = torch.randn(3, CONV, device=DEV, generator=gen).bfloat16()
    return S, hist


# ---------------------------------------------------------------------------------------------------------------
# tests


def test_prepare(W):
    p = W.params
    convw = p[: 4 * CONV * 2].view(torch.bfloat16).view(4, CONV)
    assert torch.equal(convw, W.conv_w_hf.view(CONV, 4).t())
    f = p[4 * CONV * 2:].view(torch.float32)
    assert torch.allclose(f[:HV], W.neg_a, rtol=1e-6)
    assert torch.equal(f[HV:2 * HV], W.dtb)
    assert torch.equal(f[2 * HV:2 * HV + D], W.normw)


def test_prefill_workspace_bytes_covers_fewer_seqs():
    """The engine sizes the workspace once for (max sequences, max rows); every smaller call must fit, including
    calls with few sequences that take the FlashInfer path (its padding rows are only reserved for n <= 16)."""
    for rows in (512, 8192, 32768):
        for nmax in (1, 4, 16, 17, 64, 160):
            big = gdn.prefill_workspace_bytes(nmax, rows)
            for n in range(1, nmax + 1):
                assert gdn.prefill_workspace_bytes(n, rows) <= big, (rows, nmax, n)


def test_gated_norm(W):
    for L in (1, 7, 300):
        o = torch.randn(L, OUT, device=DEV).bfloat16()
        qkvz, _ = rand_tokens(L)
        out = torch.empty(L, OUT, dtype=torch.bfloat16, device=DEV)
        gdn.gated_norm(out=vptr(out), ld_out=OUT, o=vptr(o), ld_o=OUT, z=vptr(qkvz[:, CONV:]), ld_z=QKVZ,
                       params=vptr(W.params), num_rows=L, stream=stream())
        torch.cuda.synchronize()
        ref = ref_gated_norm(o.float().view(L, HV, D), qkvz[:, CONV:], W.normw)
        assert rel(out, ref) < 4e-3, rel(out, ref)


@pytest.mark.parametrize("L", [1, 2, 3, 7, 63, 64, 65, 129, 333])
def test_prefill_fresh(W, L):
    gen = torch.Generator(device=DEV).manual_seed(L)
    P = Pools(4)
    qkvz, ba = rand_tokens(L, gen)
    out = run_prefill(W, P, qkvz, ba, [(0, L, 0, 2)])
    ref, S, hist, _ = ref_run(W, torch.zeros(HV, D, D, device=DEV), torch.zeros(3, CONV, device=DEV), qkvz, ba)
    e_out, e_s = rel(out, ref), rel(P.ssm[2], S)
    print(f"prefill fresh L={L}: out rel {e_out:.2e}, state rel {e_s:.2e}")
    assert e_out < TOL_PREFILL_OUT and e_s < TOL_STATE
    assert torch.equal(P.conv[2, :3].float(), hist)
    assert P.n_commit[2].item() == 0


@pytest.mark.parametrize("tactic", ["auto", "fi-vs2"])
def test_prefill_ragged_with_history(W, tactic):
    """Several sequences, initial state + conv history from the slot (pos0 > 0, unaligned), rows offset by row0,
    trailing rows outside every sequence; automatic path and FlashInfer v_split 2 (padded layout)."""
    gen = torch.Generator(device=DEV).manual_seed(7)
    lens = [1, 63, 64, 65, 300, 2]
    pos0s = [5, 0, 128, 1000, 77, 64]
    slots = [3, 0, 5, 1, 4, 2]
    row0 = 11
    total = row0 + sum(lens) + 9  # trailing padding rows
    qkvz, ba = rand_tokens(total, gen)
    P = Pools(6)
    inits = {}
    for s, p0 in zip(slots, pos0s):
        S, hist = rand_state(gen)
        P.ssm[s] = S
        P.conv[s, :3] = hist
        P.conv[s, 3:] = torch.randn(CONV_ROWS - 3, CONV, device=DEV).bfloat16()  # junk rows must be ignored
        P.n_commit[s] = 7  # overwritten with 0
        inits[s] = (S.float(), hist.float()) if p0 > 0 else (torch.zeros(HV, D, D, device=DEV),
                                                             torch.zeros(3, CONV, device=DEV))
    seqs, r = [], row0
    for L, p0, s in zip(lens, pos0s, slots):
        seqs.append((r, L, p0, s))
        r += L
    with force_tactic(TACTICS[tactic]):
        out = run_prefill(W, P, qkvz, ba, seqs, row0=row0, rows=total - row0)
    for (r, L, p0, s) in seqs:
        ref, S, hist, _ = ref_run(W, inits[s][0], inits[s][1], qkvz[r:r + L], ba[r:r + L])
        e_out, e_s = rel(out[r:r + L], ref), rel(P.ssm[s], S)
        print(f"ragged seq len={L} pos0={p0}: out rel {e_out:.2e}, state rel {e_s:.2e}")
        assert e_out < TOL_PREFILL_OUT and e_s < TOL_STATE
        assert torch.equal(P.conv[s, :3].float(), hist)
    assert torch.all(P.n_commit == 0)
    assert torch.isnan(out[:row0].float()).all()  # rows outside the call untouched


@pytest.mark.parametrize("lens", [[0, 300, 0, 650, 0], [0, 0]], ids=["mixed", "all_empty"])
@pytest.mark.parametrize("tactic", ["fi", "fi-vs2"])
def test_prefill_fi_empty_seqs(W, tactic, lens):
    """FlashInfer path with empty sequences (first, middle, last; or all), rows offset by row0 + trailing rows: the
    other sequences match the reference, an empty sequence's slot (state, conv rows) is left as it was."""
    gen = torch.Generator(device=DEV).manual_seed(9)
    pos0s = [500, 30017, 0, 128, 7][:len(lens)]
    slots = [3, 0, 5, 1, 4][:len(lens)]
    row0 = 5
    total = row0 + sum(lens) + 7  # trailing rows outside every sequence
    qkvz, ba = rand_tokens(total, gen)
    P = Pools(6)
    inits = {}
    for s in slots:
        S, hist = rand_state(gen)
        P.ssm[s] = S
        P.conv[s, :3] = hist
        inits[s] = (S.float(), hist.float())
    before = (P.ssm.clone(), P.conv.clone())
    seqs, r = [], row0
    for L, p0, s in zip(lens, pos0s, slots):
        seqs.append((r, L, p0, s))
        r += L
    with force_tactic(TACTICS[tactic]):
        out = run_prefill(W, P, qkvz, ba, seqs, row0=row0, rows=total - row0)
    for (r, L, p0, s) in seqs:
        if L == 0:
            assert torch.equal(P.ssm[s], before[0][s]) and torch.equal(P.conv[s], before[1][s])
            continue
        assert p0 > 0
        ref, S, hist, _ = ref_run(W, inits[s][0], inits[s][1], qkvz[r:r + L], ba[r:r + L])
        e_out, e_s = rel(out[r:r + L], ref), rel(P.ssm[s], S)
        print(f"fi empty-seq case: len={L} pos0={p0}: out rel {e_out:.2e}, state rel {e_s:.2e}")
        assert e_out < TOL_PREFILL_OUT and e_s < TOL_STATE
        assert torch.equal(P.conv[s, :3].float(), hist)
    assert torch.isnan(out[:row0].float()).all()  # rows outside the call untouched


def test_prefill_checkpoints_and_resume(W):
    """One 700-token prefill with checkpoints at 128..640; resume from the 256 checkpoint; chunked == whole."""
    gen = torch.Generator(device=DEV).manual_seed(11)
    L = 700
    qkvz, ba = rand_tokens(L, gen)
    P = Pools(8)
    bounds = [128, 256, 384, 512, 640]
    out = run_prefill(W, P, qkvz, ba, [(0, L, 0, 0)], ckpts=[[2, 3, -1, 4, 5]])
    ref, S, hist, snaps = ref_run(W, torch.zeros(HV, D, D, device=DEV), torch.zeros(3, CONV, device=DEV), qkvz, ba,
                                  snap_at=bounds)
    assert rel(out, ref) < TOL_PREFILL_OUT
    for B, dst in zip(bounds, [2, 3, -1, 4, 5]):
        if dst < 0:
            continue
        e = rel(P.ck_ssm[dst], snaps[B])
        print(f"ckpt B={B}: state rel {e:.2e}")
        assert e < TOL_STATE
        assert torch.equal(P.ck_conv[dst], qkvz[B - 3:B, :CONV])
    assert P.ck_ssm[6].abs().sum().item() == 0  # the skipped boundary 384 wrote nothing extra
    # resume from boundary 256 (ckpt slot 3) into slot 1
    P.ssm[1] = P.ck_ssm[3]
    P.conv[1, :3] = P.ck_conv[3]
    out2 = run_prefill(W, P, qkvz[256:], ba[256:], [(0, L - 256, 256, 1)])
    e = rel(out2, ref[256:])
    print(f"resume@256: out rel {e:.2e}, state rel {rel(P.ssm[1], S):.2e}")
    assert e < TOL_PREFILL_OUT and rel(P.ssm[1], S) < TOL_STATE
    # same sequence in odd chunks [0,100) [100,357) [357,700), each a separate call with the state in slot 7
    outs = []
    for a, b_ in [(0, 100), (100, 357), (357, 700)]:
        outs.append(run_prefill(W, P, qkvz[a:b_], ba[a:b_], [(0, b_ - a, a, 7)]))
    outc = torch.cat(outs)
    e = rel(outc, ref)
    print(f"3 chunks: out rel {e:.2e}, state rel {rel(P.ssm[7], S):.2e}")
    assert e < TOL_PREFILL_OUT and rel(P.ssm[7], S) < TOL_STATE
    assert torch.equal(P.conv[7, :3].float(), hist)


class RefSeq:
    """Reference committed state of one sequence across decode steps (bf16 at the kernel's rounding points)."""

    def __init__(self, S_bf16, hist):
        self.S = S_bf16.float()
        self.hist = hist.float()
        self.pending = None  # (qkvz rows, ba rows)
        self.n = 0

    def fold(self, snap_at=()):
        snaps = {}
        S, hist = self.S, self.hist
        if self.n > 0:
            q, b = self.pending
            _, S, hist, snaps = ref_run(self.W, self.S, self.hist, q[:self.n], b[:self.n], snap_at)
            self.S = S.bfloat16().float()
            self.hist = hist
        return S, hist, snaps


def crossed(p, n):
    """Boundary crossed by committing the n tokens at positions [p - n, p): local index 1..n, else 0."""
    if n <= 0:
        return 0
    b = p - p % CKPT
    return b - (p - n) if b > p - n else 0


# verify steps (largest T, max_q) or T = max_q: the 16-column instantiation only, the 24-column one only, switching
# between them (pending counts up to 6 left by a 6-token step folded by max_q 5 / 4 calls), as a load-adaptive draft
# count does; the 7-token instantiation; a k = 6 engine (max_q 7 on every call, verify T varying)
MQ_SCHEDULES = {"q5": [5] * 6, "q6": [6] * 6, "mixed": [6, 5, 6, 6, 4, 5, 6], "q7": [7] * 6,
                "k6": [(7, 7), (6, 7), (7, 7), (5, 7), (3, 7), (7, 7), (1, 7)]}


# decode entry per verify step: DECODE, gdn.decode_small, alternating (the persistent kernel's
# states, windows and pending records continued by the small one and back, as when the decode batch size changes), or
# alternating with gdn.decode_mid
ENTRY_SCHEDULES = {"default": lambda step: None, "small": lambda step: gdn.decode_small,
                   "alt": lambda step: (DECODE_DEFAULT, gdn.decode_small)[step % 2],
                   "alt_mid": lambda step: (gdn.decode_mid, gdn.decode_small)[step % 2]}


@pytest.mark.parametrize("entry", list(ENTRY_SCHEDULES))
@pytest.mark.parametrize("sched", list(MQ_SCHEDULES))
def test_decode_verify_partial_accept(W, sched, entry):
    """Prefill, then verify steps of 1..T tokens (ragged) with random acceptance (one sequence per step accepts all
    its tokens, so n = 6 reaches max_q < 6 steps in the mixed schedule, n = 7 the max_q 7 ones); outputs of every
    position vs the fp32 reference that commits only the accepted prefix; then gdn.commit; decode checkpoints
    across 128."""
    mqs = MQ_SCHEDULES[sched]
    gen = torch.Generator(device=DEV).manual_seed(3)
    rnd = random.Random(3)
    B = 6
    slots = [4, 0, 7, 2, 9, 5]
    P = Pools(10)
    prefill_lens = [120, 126, 5, 300, 64, 1]
    refs, pos = [], []
    for L, s in zip(prefill_lens, slots):
        q, b = rand_tokens(L, gen)
        run_prefill(W, P, q, b, [(0, L, 0, s)])
        _, S, hist, _ = ref_run(W, torch.zeros(HV, D, D, device=DEV), torch.zeros(3, CONV, device=DEV), q, b)
        r = RefSeq(S.bfloat16(), hist)
        r.W = W
        refs.append(r)
        pos.append(L)
        assert rel(P.ssm[s], S) < TOL_STATE
    worst = 0.0
    ck_seen = 0
    for step, e in enumerate(mqs):
        tmax, mq = e if isinstance(e, tuple) else (e, e)
        Ts = [rnd.randint(1, tmax) if step else tmax for _ in range(B)]
        Ts[step % B] = tmax
        rows = sum(Ts) + 3
        qkvz, ba = rand_tokens(rows, gen)
        seqs, r = [], 0
        for i in range(B):
            seqs.append((r, Ts[i], pos[i], slots[i]))
            r += Ts[i]
        # checkpoint destination for each seq (slot index into the ckpt pool = i)
        out = run_decode(W, P, qkvz, ba, seqs, ckpt_dst=list(range(B)), max_q=mq, fn=ENTRY_SCHEDULES[entry](step))
        for i, (r0, T, p0, s) in enumerate(seqs):
            ref = refs[i]
            n_prev = ref.n
            jb = crossed(p0, n_prev)
            S_f, hist_f, snaps = ref.fold(snap_at=(jb,) if jb else ())
            if jb:
                e = rel(P.ck_ssm[i], snaps[jb])
                assert e < TOL_STATE, e
                ck_seen += 1
            o_ref, _, _, _ = ref_run(W, S_f, hist_f, qkvz[r0:r0 + T], ba[r0:r0 + T])
            e = rel(out[r0:r0 + T], o_ref)
            worst = max(worst, e)
            assert e < TOL_DECODE_OUT, (step, i, T, n_prev, e)
            # committed state after the fold (the slot started from the prefill kernel's state)
            if n_prev:
                assert rel(P.ssm[s], ref.S) < TOL_STATE
            n = T if i == step % B else rnd.randint(1, T)
            ref.pending = (qkvz[r0:r0 + T], ba[r0:r0 + T])
            ref.n = n
            P.n_commit[s] = n
            pos[i] = p0 + n
    print(f"decode worst out rel {worst:.2e}, decode checkpoints checked: {ck_seen}")
    assert ck_seen >= 1
    # commit everything and compare canonical state
    run_commit(P, slots, pos, ckpt_dst=list(range(B)))
    for i, s in enumerate(slots):
        S_f, hist_f, _ = refs[i].fold()
        refs[i].n = 0
        assert rel(P.ssm[s], S_f) < TOL_STATE
        assert torch.equal(P.conv[s, :3].float(), hist_f)
        assert P.n_commit[s].item() == 0
    # after commit, a prefill continues the sequence
    q, b = rand_tokens(77, gen)
    out = run_prefill(W, P, q, b, [(0, 77, pos[0], slots[0])])
    o_ref, S, _, _ = ref_run(W, refs[0].S, refs[0].hist, q, b)
    assert rel(out, o_ref) < TOL_PREFILL_OUT


def test_decode_ckpt_conv(W):
    """Decode-time checkpoint: conv rows of the boundary = the 3 inputs before it; ssm vs reference."""
    gen = torch.Generator(device=DEV).manual_seed(5)
    P = Pools(4)
    L = 125
    q0, b0 = rand_tokens(L, gen)
    run_prefill(W, P, q0, b0, [(0, L, 0, 1)])
    _, S, hist, _ = ref_run(W, torch.zeros(HV, D, D, device=DEV), torch.zeros(3, CONV, device=DEV), q0, b0)
    q1, b1 = rand_tokens(5, gen)
    run_decode(W, P, q1, b1, [(0, 5, L, 1)], ckpt_dst=[2])  # positions 125..129; nothing pending yet
    assert P.ck_ssm[2].abs().sum().item() == 0
    P.n_commit[1] = 5  # all accepted: positions 125..129 committed, boundary 128 after 3 of them
    q2, b2 = rand_tokens(2, gen)
    run_decode(W, P, q2, b2, [(0, 2, L + 5, 1)], ckpt_dst=[2])
    _, _, _, snaps = ref_run(W, S.bfloat16().float(), hist, q1, b1, snap_at=(3,))
    assert rel(P.ck_ssm[2], snaps[3]) < TOL_STATE
    allx = torch.cat([q0[:, :CONV], q1[:, :CONV]])
    assert torch.equal(P.ck_conv[2], allx[125:128])


def test_commit_layers_share_n_commit(W):
    """The engine commits every GDN layer against ONE n_commit array (per slot, shared by the layers), so
    gdn.commit must only read it: each layer folds the same pending tokens and writes its checkpoint. Two
    layers (own pools and tokens), shared n_commit, reset once after both commits; each layer's state, conv window
    and checkpoint (ssm + conv) vs the reference."""
    gen = torch.Generator(device=DEV).manual_seed(17)
    L, slot, nacc = 125, 2, 4  # pending positions 125..128 committed: boundary 128 after 3 of them
    nc = torch.zeros(4, dtype=torch.int32, device=DEV)
    layers = []
    for _ in range(2):
        P = Pools(4)
        P.n_commit = nc
        q0, b0 = rand_tokens(L, gen)
        run_prefill(W, P, q0, b0, [(0, L, 0, slot)])
        _, S, hist, _ = ref_run(W, torch.zeros(HV, D, D, device=DEV), torch.zeros(3, CONV, device=DEV), q0, b0)
        q1, b1 = rand_tokens(5, gen)
        run_decode(W, P, q1, b1, [(0, 5, L, slot)])
        layers.append((P, S.bfloat16().float(), hist, q0, q1, b1))
    nc[slot] = nacc
    for P, *_ in layers:
        run_commit(P, [slot], [L + nacc], ckpt_dst=[1], reset=False)
    nc[slot] = 0
    for li, (P, S, hist, q0, q1, b1) in enumerate(layers):
        _, Sn, hist_n, snaps = ref_run(W, S, hist, q1[:nacc], b1[:nacc], snap_at=(3,))
        assert rel(P.ssm[slot], Sn) < TOL_STATE, li
        assert torch.equal(P.conv[slot, :3].float(), hist_n), li
        assert rel(P.ck_ssm[1], snaps[3]) < TOL_STATE, li
        allx = torch.cat([q0[:, :CONV], q1[:, :CONV]])
        assert torch.equal(P.ck_conv[1], allx[125:128]), li


@pytest.mark.parametrize("max_q", [5, 6, 7])
def test_decode_oversize_and_empty(W, max_q):
    """T > max_q gives zero output and leaves the state (T = 6 is oversize for max_q 5, T = 8 for 7); T == 0 is
    skipped; max_q outside 1..MAXQ is rejected."""
    gen = torch.Generator(device=DEV).manual_seed(9)
    P = Pools(3)
    S, hist = rand_state(gen)
    P.ssm[0] = S
    P.conv[0, :3] = hist
    snap_ssm, snap_conv = P.ssm.clone(), P.conv.clone()
    T = max_q + 1
    q, b = rand_tokens(T, gen)
    out = run_decode(W, P, q, b, [(0, T, 50, 0), (T, 0, 9, 1)], max_q=max_q)
    assert torch.all(out[:T].float() == 0)
    assert torch.equal(P.ssm, snap_ssm) and torch.equal(P.conv, snap_conv)
    for bad in (0, MAXQ + 1):
        with pytest.raises(InvalidArgError):
            run_decode(W, P, q, b, [(0, 1, 50, 0)], max_q=bad)


# (pending n, position of the first new token mod 128): folds crossing a boundary at local index 1, 2, 4, 6 and 3;
# the commits of the new tokens of the sequences at 122..127 cross one. PEND_CASES_7: n = 7 (max_q 7 calls only)
PEND_CASES = [(0, 125), (1, 0), (2, 127), (3, 1), (4, 0), (5, 124), (6, 0), (6, 3), (6, 122)]
PEND_CASES_7 = [(7, 0), (7, 6), (7, 123)]


@pytest.mark.parametrize("mq,T", [(6, 6), (5, 5), (6, 2), (4, 4), (5, 1), (7, 7), (7, 3)])
def test_decode_pending_counts(W, mq, T):
    """Every pending count n = 0..pend_bound(mq) (n > 0 left by a previous verify step of up to pend_bound(mq)
    tokens, n = 6 / 7 by a step accepted entirely) folded by one call of bound mq with up to T new tokens per sequence
    (ragged), incl. mq < 6: the 16-column instantiation with n = 6; outputs, folded states and fold checkpoints (ssm,
    conv rows) vs the reference, no stray checkpoint writes; then gdn.commit of all new tokens (n up to 7) with
    checkpoints."""
    gen = torch.Generator(device=DEV).manual_seed(40 + 10 * mq + T)
    cases = PEND_CASES + (PEND_CASES_7 if mq > 6 else [])
    mq1 = pend_bound(mq)
    B = len(cases)
    slots = [3, 9, 0, 5, 11, 7, 1, 10, 2, 4, 13, 8][:B]
    P = Pools(14)
    P.ck_ssm = torch.zeros(2 * B, HV, D, D, dtype=torch.bfloat16, device=DEV)
    P.ck_conv = torch.zeros(2 * B, 3, CONV, dtype=torch.bfloat16, device=DEV)
    refs, pos, xs = [], [], []
    for i, (n, c) in enumerate(cases):
        S, hist = rand_state(gen)
        P.ssm[slots[i]] = S
        P.conv[slots[i], :3] = hist
        P.conv[slots[i], 3:] = torch.randn(CONV_ROWS - 3, CONV, device=DEV, generator=gen).bfloat16()  # junk
        r = RefSeq(S, hist)
        r.W = W
        refs.append(r)
        pos.append(CKPT * (i + 3) + c)
        xs.append({pos[-1] - n - 3 + j: hist[j] for j in range(3)})  # committed pre-conv inputs by position
    # the previous verify step (bound mq1) of the sequences with n > 0: T1 >= n tokens from position p - n
    s1 = [i for i, (n, _) in enumerate(cases) if n > 0]
    T1 = {i: mq1 if cases[i][0] >= 6 or i % 2 == 0 else max(cases[i][0], 4) for i in s1}
    q1, b1 = rand_tokens(sum(T1.values()), gen)
    seqs1, r = [], 0
    for i in s1:
        seqs1.append((r, T1[i], pos[i] - cases[i][0], slots[i]))
        r += T1[i]
    out1 = run_decode(W, P, q1, b1, seqs1, max_q=mq1)
    for i, (r0, t1, p0, s) in zip(s1, seqs1):
        o_ref, _, _, _ = ref_run(W, refs[i].S, refs[i].hist, q1[r0:r0 + t1], b1[r0:r0 + t1])
        assert rel(out1[r0:r0 + t1], o_ref) < TOL_DECODE_OUT, i
        n = cases[i][0]
        refs[i].pending, refs[i].n = (q1[r0:r0 + t1], b1[r0:r0 + t1]), n
        P.n_commit[s] = n
        xs[i].update({p0 + t: q1[r0 + t, :CONV] for t in range(n)})
    # this step: bound mq, ragged T
    Ts = [T if i % 3 != 1 else max(1, T - 2) for i in range(B)]
    q2, b2 = rand_tokens(sum(Ts) + 2, gen)  # 2 trailing rows outside the call
    seqs2, r = [], 0
    for i in range(B):
        seqs2.append((r, Ts[i], pos[i], slots[i]))
        r += Ts[i]
    out2 = run_decode(W, P, q2, b2, seqs2, ckpt_dst=list(range(B)), max_q=mq)
    folds = 0
    for i, (r0, t2, p0, s) in enumerate(seqs2):
        n = refs[i].n
        jb = crossed(p0, n)
        S_f, hist_f, snaps = refs[i].fold(snap_at=(jb,) if jb else ())
        if jb:
            bnd = p0 - n + jb
            assert rel(P.ck_ssm[i], snaps[jb]) < TOL_STATE, (i, n, jb)
            assert torch.equal(P.ck_conv[i], torch.stack([xs[i][bnd - 3 + j] for j in range(3)])), (i, n, jb)
            folds += 1
        else:
            assert P.ck_ssm[i].abs().sum().item() == 0 and P.ck_conv[i].abs().sum().item() == 0, i
        o_ref, _, _, _ = ref_run(W, S_f, hist_f, q2[r0:r0 + t2], b2[r0:r0 + t2])
        e = rel(out2[r0:r0 + t2], o_ref)
        assert e < TOL_DECODE_OUT, (i, n, t2, e)
        if n:
            assert rel(P.ssm[s], refs[i].S) < TOL_STATE, (i, n)
        refs[i].pending, refs[i].n = (q2[r0:r0 + t2], b2[r0:r0 + t2]), t2
        P.n_commit[s] = t2
        xs[i].update({p0 + t: q2[r0 + t, :CONV] for t in range(t2)})
    assert folds == (7 if mq > 6 else 5)
    assert torch.isnan(out2[sum(Ts):].float()).all()
    # commit every new token (n = T_i, up to 7)
    pos_after = [pos[i] + Ts[i] for i in range(B)]
    run_commit(P, slots, pos_after, ckpt_dst=[B + i for i in range(B)])
    commits = 0
    for i, s in enumerate(slots):
        n = refs[i].n
        jb = crossed(pos_after[i], n)
        S_f, hist_f, snaps = refs[i].fold(snap_at=(jb,) if jb else ())
        refs[i].n = 0
        assert rel(P.ssm[s], S_f) < TOL_STATE, i
        assert torch.equal(P.conv[s, :3].float(), hist_f), i
        assert P.n_commit[s].item() == 0
        if jb:
            bnd = pos_after[i] - n + jb
            assert rel(P.ck_ssm[B + i], snaps[jb]) < TOL_STATE, (i, n, jb)
            assert torch.equal(P.ck_conv[B + i], torch.stack([xs[i][bnd - 3 + j] for j in range(3)])), (i, n, jb)
            commits += 1
        else:
            assert P.ck_ssm[B + i].abs().sum().item() == 0 and P.ck_conv[B + i].abs().sum().item() == 0, i
    assert commits >= 1


@pytest.mark.parametrize("mq,T", [(6, 6), (6, 1), (5, 5), (5, 1), (7, 7), (7, 1)])
def test_decode_single_seq_after_six(W, mq, T):
    """M = 1: a pend_bound(mq)-token verify step accepted entirely (n = 6 / 7, its fold crossing a boundary after the
    last token), then a call of bound mq with T tokens (checkpoint ssm and conv rows), then one folding those T tokens."""
    gen = torch.Generator(device=DEV).manual_seed(60 + 10 * mq + T)
    n0 = pend_bound(mq)
    P = Pools(3)
    S, hist = rand_state(gen)
    P.ssm[1] = S
    P.conv[1, :3] = hist
    r = RefSeq(S, hist)
    r.W = W
    p = 2 * CKPT  # first token of the second call; the n0 pending tokens sit at p - n0 .. p - 1
    q1, b1 = rand_tokens(n0, gen)
    out = run_decode(W, P, q1, b1, [(0, n0, p - n0, 1)], max_q=n0)
    assert rel(out, ref_run(W, r.S, r.hist, q1, b1)[0]) < TOL_DECODE_OUT
    r.pending, r.n = (q1, b1), n0
    P.n_commit[1] = n0
    q2, b2 = rand_tokens(T, gen)
    out = run_decode(W, P, q2, b2, [(0, T, p, 1)], ckpt_dst=[0], max_q=mq)
    S_f, hist_f, snaps = r.fold(snap_at=(n0,))
    assert rel(P.ck_ssm[0], snaps[n0]) < TOL_STATE
    assert torch.equal(P.ck_conv[0], q1[n0 - 3:n0, :CONV])
    assert rel(P.ssm[1], r.S) < TOL_STATE
    assert rel(out, ref_run(W, S_f, hist_f, q2, b2)[0]) < TOL_DECODE_OUT
    r.pending, r.n = (q2, b2), T
    P.n_commit[1] = T
    q3, b3 = rand_tokens(1, gen)
    out = run_decode(W, P, q3, b3, [(0, 1, p + T, 1)], max_q=mq)
    S_f, hist_f, _ = r.fold()
    assert rel(P.ssm[1], r.S) < TOL_STATE
    assert rel(out, ref_run(W, S_f, hist_f, q3, b3)[0]) < TOL_DECODE_OUT


def rand_pend(P, gen):
    """Valid pending records in every slot (as a MAXQ-token verify step leaves them): unit-norm f32 keys (in the record
    of v head 2 kh), bf16 values, exp(g) in (0.5, 1), beta in (0, 1)."""
    ns = P.pend.shape[0]
    rec = P.pend.view(ns, HV, PEND_BYTES // HV)

    def put(off, x):
        x = x.contiguous().view(torch.uint8).view(ns, HV, -1)
        rec[:, :, off:off + x.shape[-1]] = x

    k = torch.randn(ns, HV, MAXQ, D, device=DEV, generator=gen)
    put(0, k / k.norm(dim=-1, keepdim=True))
    put(MAXQ * D * 4, torch.randn(ns, HV, MAXQ, D, device=DEV, generator=gen).bfloat16())
    put(MAXQ * D * 6, 0.5 + 0.5 * torch.rand(ns, HV, 8, device=DEV, generator=gen))
    put(MAXQ * D * 6 + 32, torch.rand(ns, HV, 8, device=DEV, generator=gen))


def wait_or_fail(what, secs=30):
    """Synchronize with a deadline: a kernel that never finishes fails the test instead of blocking the run."""
    ev = torch.cuda.Event()
    ev.record()
    t0 = time.time()
    while not ev.query():
        assert time.time() - t0 < secs, f"{what}: kernel did not finish within {secs} s (hang)"
        time.sleep(1e-4)


class BatchCase:
    """B sequences in random slots of a pool with random states, conv windows, pending records and pending counts
    0..pend_bound(mq); every other sequence's fold crosses a 128-boundary (checkpoint slot i for sequence i).
    check(op) compares op(range(B)) (one call: several units per CTA, the S_0 stages recycled) with op([i]) for every
    i (one unit per CTA: no stage is reused), bitwise, over repeated runs; the pools are restored and L2 evicted
    before each run."""

    def __init__(self, B, seed, mq=MAXQ):
        gen = torch.Generator(device=DEV).manual_seed(seed)
        rnd = random.Random(seed)
        nslot = B + 8
        P = Pools(nslot)
        P.ssm.normal_(0, 0.05, generator=gen)
        P.conv.normal_(generator=gen)
        rand_pend(P, gen)
        P.n_commit.copy_(torch.randint(0, pend_bound(mq) + 1, (nslot,), device=DEV, generator=gen, dtype=torch.int32))
        P.ck_ssm = torch.zeros(B, HV, D, D, dtype=torch.bfloat16, device=DEV)
        P.ck_conv = torch.zeros(B, 3, CONV, dtype=torch.bfloat16, device=DEV)
        n = P.n_commit.tolist()
        self.slots = rnd.sample(range(nslot), B)
        # commit: position after the n pending tokens; decode: first new position (pos % 128 < n: the fold crosses)
        self.pos = [CKPT * rnd.randrange(10, 400) + (rnd.randrange(max(n[s], 1)) if i % 2 == 0 else 37 + i % 50)
                    for i, s in enumerate(self.slots)]
        self.crossing = sum(crossed(p, n[s]) > 0 for p, s in zip(self.pos, self.slots))
        self.P, self.B = P, B
        self.init = {k: getattr(P, k).clone() for k in ("ssm", "conv", "pend", "n_commit")}
        self.flush = torch.empty(256 << 20, dtype=torch.uint8, device=DEV)

    def restore(self, outs):
        for k, v in self.init.items():
            getattr(self.P, k).copy_(v)
        self.P.ck_ssm.zero_()
        self.P.ck_conv.zero_()
        for o in outs.values():
            o.fill_(float("nan"))
        self.flush.fill_(1)

    def check(self, op, runs, outs={}):
        P = self.P
        names = ("ssm", "conv", "pend", "ck_ssm", "ck_conv", "n_commit")
        snap = lambda: {**{k: getattr(P, k).clone() for k in names}, **{k: o.clone() for k, o in outs.items()}}
        self.restore(outs)
        for i in range(self.B):
            op([i])
        ref = snap()
        for r in range(runs):
            self.restore(outs)
            op(list(range(self.B)))
            got = snap()
            bad = [k for k in ref if not torch.equal(got[k].view(torch.uint8), ref[k].view(torch.uint8))]
            items = [(s, h) for s in self.slots for h in range(HV) if not torch.equal(
                got["ssm"][s, h].view(torch.int16), ref["ssm"][s, h].view(torch.int16))] if "ssm" in bad else []
            assert not bad, f"run {r}: batched != per-sequence in {bad}; wrong (slot, v head) states {items[:8]}"


@pytest.mark.parametrize("B", [64, 128, 150])
def test_commit_batched_bitwise(B):
    """gdn.commit of B sequences in one call == each sequence committed alone, bitwise, over repeated runs:
    states, conv windows and the checkpoints of crossed boundaries. Regression: the S_0 ring has 3 stages, so the two
    consumer groups take turns on a stage; with one stage-full barrier shared by both, a group's parity wait passed
    while the other group's S_0 load into that stage was still in flight (wrong states and checkpoints of a few items
    in most runs at B >= 64; hangs when a load lands late; runs/gdn-commit-race)."""
    c = BatchCase(B, 300 + B)
    assert c.crossing >= B // 4

    def op(idx):
        b, keep = make_batch(None, i32([c.pos[i] for i in idx]), i32([c.slots[i] for i in idx]),
                             i32(list(range(len(idx)))), i32(list(idx)))
        gdn.commit(state=c.P.state(), ckpt=c.P.ckpt(), batch=b, num_commit=vptr(c.P.n_commit), num_seqs=len(idx),
                   stream=stream())
        wait_or_fail(f"commit of {len(idx)} sequences")

    c.check(op, runs=5)


@pytest.mark.parametrize("B", [64, 150])
@pytest.mark.parametrize("mq", [5, 6, 7])
def test_decode_batched_bitwise(W, B, mq):
    """The same for a verify step of mq tokens per sequence (max_q mq): outputs, folded states, crossed-boundary
    checkpoints, conv windows and new pending records of B sequences in one call == each sequence alone, bitwise."""
    c = BatchCase(B, 400 + B + mq, mq)
    gen = torch.Generator(device=DEV).manual_seed(B + mq)
    qkvz, ba = rand_tokens(B * mq, gen)
    positions = i32([c.pos[i] + t for i in range(B) for t in range(mq)])
    out = torch.empty(B * mq, OUT, dtype=torch.bfloat16, device=DEV)

    def op(idx):  # idx: consecutive sequences
        cu = i32([mq * i for i in idx] + [mq * (idx[-1] + 1)])
        b, keep = make_batch(cu, positions, i32([c.slots[i] for i in idx]), i32(list(range(len(idx)))), i32(list(idx)))
        DECODE(out=vptr(out), ld_out=OUT, quant=None, state=c.P.state(), ckpt=c.P.ckpt(), qkvz=vptr(qkvz),
               ld_qkvz=QKVZ, **dec_ba(ba), params=vptr(W.params), batch=b, num_commit=vptr(c.P.n_commit),
               num_seqs=len(idx), max_q_len=mq, stream=stream())
        wait_or_fail(f"decode of {len(idx)} sequences")

    c.check(op, runs=3, outs={"out": out})


@pytest.mark.parametrize("B", [1, 2, 13, 26, 40, 150])
@pytest.mark.parametrize("mq", [5, 6, 7])
def test_decode_fold_ba_bitwise(W, B, mq):
    """In-kernel in_proj_ba (ba = NULL: b / a from xn and the [64, 2048] weight) == the ba rows of
    gemm.bf16_skinny (the engine's separate GEMM) passed in, bitwise: outputs, states, crossed-boundary
    checkpoints, conv windows and pending records (they hold the gates). Ragged T with empty and oversize sequences;
    from B = 28 on (216 SMs) CTAs also take units past their first two (b / a formed after the PDL wait)."""
    K = 2048
    c = BatchCase(B, 500 + B + mq, mq)
    gen = torch.Generator(device=DEV).manual_seed(7 * B + mq)
    Ts = [0 if i % 11 == 5 else mq + 1 if i % 13 == 7 and mq < MAXQ else 1 + (3 * i) % mq for i in range(B)]
    cu = [0]
    for T in Ts:
        cu.append(cu[-1] + T)
    rows = max(cu[-1], 1)
    qkvz, _ = rand_tokens(rows, gen)
    xn = torch.randn(rows, K, device=DEV, generator=gen).bfloat16()
    w_ba = (torch.randn(BA, K, device=DEV, generator=gen) * 0.033).bfloat16()
    ba = torch.empty(rows, BA, dtype=torch.bfloat16, device=DEV)
    for r0 in range(0, rows, 64):  # the skinny GEMM takes <= 64 rows; its rows do not depend on the call's row count
        gemm.bf16_skinny(vptr(ba[r0:]), BA, vptr(xn[r0:]), K, vptr(w_ba), min(64, rows - r0), BA, K, False, stream())
    positions = i32([c.pos[i] + t for i in range(B) for t in range(Ts[i])] or [0])
    out = torch.empty(rows, OUT, dtype=torch.bfloat16, device=DEV)
    b, keep = make_batch(i32(cu), positions, i32(c.slots), i32(list(range(B))), i32(list(range(B))))
    names = ("ssm", "conv", "pend", "ck_ssm", "ck_conv", "n_commit")

    def run(fold):
        c.restore({"out": out})
        torch.cuda.synchronize()  # xn complete long before the call (the kernel reads it before its PDL wait)
        gate = dec_ba(None, xn, w_ba) if fold else dec_ba(ba)
        DECODE(out=vptr(out), ld_out=OUT, quant=None, state=c.P.state(), ckpt=c.P.ckpt(), qkvz=vptr(qkvz),
               ld_qkvz=QKVZ, **gate, params=vptr(W.params), batch=b, num_commit=vptr(c.P.n_commit), num_seqs=B,
               max_q_len=mq, stream=stream())
        wait_or_fail(f"decode of {B} sequences (fold {fold})")
        return {**{k: getattr(c.P, k).clone() for k in names}, "out": out.clone()}

    ref = run(False)
    for r in range(2):
        got = run(True)
        bad = [k for k in ref if not torch.equal(got[k].view(torch.uint8), ref[k].view(torch.uint8))]
        assert not bad, f"run {r}: in-kernel in_proj_ba != skinny GEMM ba rows in {bad}"


@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("B", [1, 2, 4, 9])
@pytest.mark.parametrize("mq", [5, 6, 7])
def test_decode_small_vs_default(W, mq, B, fold):
    """gdn.decode_small vs gdn.decode on the same inputs (random states, conv windows, pending records and
    counts 0..6, crossed checkpoints, ragged T with empty and oversize sequences, bf16 + MXFP8 outputs; ba rows or the
    in-kernel in_proj_ba): conv windows, conv checkpoints, pending values and gates bitwise; pending keys, states,
    checkpoints and outputs equal up to rounding; the MXFP8 output is what gemm.quant_mxfp8 makes of the bf16
    one; repeated runs of the small kernel are bitwise equal."""
    K = 2048
    c = BatchCase(B, 700 + 10 * B + mq, mq)
    gen = torch.Generator(device=DEV).manual_seed(11 * B + mq)
    Ts = [0 if i % 5 == 3 else mq + 1 if i % 7 == 5 and mq < MAXQ else mq - i % mq for i in range(B)]
    cu = [0]
    for T in Ts:
        cu.append(cu[-1] + T)
    rows = max(cu[-1], 1)
    qkvz, ba = rand_tokens(rows, gen)
    xn = torch.randn(rows, K, device=DEV, generator=gen).bfloat16()
    w_ba = (torch.randn(BA, K, device=DEV, generator=gen) * 0.033).bfloat16()
    gate = dec_ba(None, xn, w_ba) if fold else dec_ba(ba)
    positions = i32([c.pos[i] + t for i in range(B) for t in range(Ts[i])] or [0])
    b, keep = make_batch(i32(cu), positions, i32(c.slots), i32(list(range(B))), i32(list(range(B))))
    out = torch.empty(rows, OUT, dtype=torch.bfloat16, device=DEV)
    qb = QBuf(rows)
    names = ("ssm", "conv", "pend", "ck_ssm", "ck_conv", "n_commit")

    def run(fn):
        c.restore({"out": out})
        qb.xq.fill_(0x7F)
        qb.xsf.fill_(0xAB)
        torch.cuda.synchronize()
        fn(out=vptr(out), ld_out=OUT, quant=qb.arg(), state=c.P.state(), ckpt=c.P.ckpt(), qkvz=vptr(qkvz),
           ld_qkvz=QKVZ, **gate, params=vptr(W.params), batch=b, num_commit=vptr(c.P.n_commit), num_seqs=B,
           max_q_len=mq, stream=stream())
        wait_or_fail(f"decode of {B} sequences")
        return {**{k: getattr(c.P, k).clone() for k in names}, "out": out.clone(), "xq": qb.xq.clone(),
                "xsf": qb.xsf.clone()}

    ref = run(DECODE_DEFAULT)
    got = run(gdn.decode_small)
    again = run(gdn.decode_small)
    for k in got:
        assert torch.equal(got[k].view(torch.uint8), again[k].view(torch.uint8)), f"small kernel not repeatable: {k}"
    for k in ("conv", "ck_conv", "n_commit"):
        assert torch.equal(got[k], ref[k]), k
    pg, pr = (x["pend"].view(-1, HV, PEND_BYTES // HV) for x in (got, ref))
    keys = MAXQ * D * 4
    assert torch.equal(pg[..., keys:], pr[..., keys:]), "pending values / gates"
    e_key = rel(pg[..., :keys].contiguous().view(torch.float32), pr[..., :keys].contiguous().view(torch.float32))
    e_out, e_ssm, e_ck = rel(got["out"], ref["out"]), rel(got["ssm"], ref["ssm"]), rel(got["ck_ssm"], ref["ck_ssm"])
    print(f"small vs default: out {e_out:.2e} ssm {e_ssm:.2e} ckpt {e_ck:.2e} keys {e_key:.2e}")
    assert e_key < 1e-5 and e_out < 5e-3 and e_ssm < 5e-3 and e_ck < 5e-3
    q = QBuf.of(got["out"])
    assert torch.equal(got["xq"], q.xq) and torch.equal(got["xsf"], q.xsf), "MXFP8 output"


@pytest.mark.parametrize("kern", ["mid", "mid3"])
@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("B", [1, 4, 13, 39, 40, 150])
@pytest.mark.parametrize("mq", [5, 6, 7])
def test_decode_mid_vs_default(W, mq, B, fold, kern):
    """gdn.decode_mid / decode_mid3 vs gdn.decode on the same inputs (random states, conv windows, pending records and
    counts 0..6, crossed checkpoints, ragged T with empty and oversize sequences, bf16 + MXFP8 outputs; ba rows or the
    in-kernel in_proj_ba): every output, state, window, pending record and checkpoint bitwise equal, repeatedly."""
    if kern == "mid3" and mq > 6:
        with pytest.raises(Exception, match="max_q"):
            gdn.decode_mid3(out=0, ld_out=OUT, quant=None, state=Pools(1).state(), ckpt=Pools(1).ckpt(), qkvz=0,
                            ld_qkvz=QKVZ, ba=0, ld_ba=BA, xn=0, ld_xn=2048, w_ba=0, params=0,
                            batch=make_batch(i32([0, 1]), i32([0]), i32([0]))[0], num_commit=0, num_seqs=1,
                            max_q_len=mq, stream=stream())
        return
    fn = {"mid": gdn.decode_mid, "mid3": gdn.decode_mid3}[kern]
    K = 2048
    c = BatchCase(B, 900 + 10 * B + mq, mq)
    gen = torch.Generator(device=DEV).manual_seed(13 * B + mq)
    Ts = [0 if i % 5 == 3 else mq + 1 if i % 7 == 5 and mq < MAXQ else mq - i % mq for i in range(B)]
    cu = [0]
    for T in Ts:
        cu.append(cu[-1] + T)
    rows = max(cu[-1], 1)
    qkvz, ba = rand_tokens(rows, gen)
    xn = torch.randn(rows, K, device=DEV, generator=gen).bfloat16()
    w_ba = (torch.randn(BA, K, device=DEV, generator=gen) * 0.033).bfloat16()
    gate = dec_ba(None, xn, w_ba) if fold else dec_ba(ba)
    positions = i32([c.pos[i] + t for i in range(B) for t in range(Ts[i])] or [0])
    b, keep = make_batch(i32(cu), positions, i32(c.slots), i32(list(range(B))), i32(list(range(B))))
    out = torch.empty(rows, OUT, dtype=torch.bfloat16, device=DEV)
    qb = QBuf(rows)
    names = ("ssm", "conv", "pend", "ck_ssm", "ck_conv", "n_commit")

    def run(fn):
        c.restore({"out": out})
        qb.xq.fill_(0x7F)
        qb.xsf.fill_(0xAB)
        torch.cuda.synchronize()
        fn(out=vptr(out), ld_out=OUT, quant=qb.arg(), state=c.P.state(), ckpt=c.P.ckpt(), qkvz=vptr(qkvz),
           ld_qkvz=QKVZ, **gate, params=vptr(W.params), batch=b, num_commit=vptr(c.P.n_commit), num_seqs=B,
           max_q_len=mq, stream=stream())
        wait_or_fail(f"decode of {B} sequences")
        return {**{k: getattr(c.P, k).clone() for k in names}, "out": out.clone(), "xq": qb.xq.clone(),
                "xsf": qb.xsf.clone()}

    ref = run(DECODE_DEFAULT)
    for r in range(2):
        got = run(fn)
        bad = [k for k in ref if not torch.equal(got[k].view(torch.uint8), ref[k].view(torch.uint8))]
        assert not bad, f"run {r}: {kern} kernel != persistent kernel in {bad}"


@pytest.mark.parametrize("B", [1, 3, 256])
def test_prefetch_state(W, B):
    """gdn.prefetch_state (an L2 hint) leaves the state pools, w_ba and params untouched, eagerly and replayed from
    a CUDA graph, with and without the weight regions; invalid arguments are rejected."""
    gen = torch.Generator(device=DEV).manual_seed(40 + B)
    P = Pools(B + 3)
    P.ssm.normal_(generator=gen)
    P.conv.normal_(generator=gen)
    rand_pend(P, gen)
    slots = i32(random.Random(B).sample(range(B + 3), B))
    w_ba = torch.randn(BA, 2048, device=DEV, generator=gen).bfloat16()
    keep = [t.clone() for t in (P.ssm, P.conv, P.pend, w_ba, W.params)]

    def call(st, wb, par):
        gdn.prefetch_state(state=P.state(), w_ba=wb, params=par, slots=vptr(slots), num_seqs=B, stream=st)

    call(stream(), vptr(w_ba), vptr(W.params))
    call(stream(), None, None)
    gdn.prefetch_state(state=P.state(), w_ba=None, params=None, slots=None, num_seqs=0, stream=stream())
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            call(s.cuda_stream, vptr(w_ba), vptr(W.params))
    torch.cuda.current_stream().wait_stream(s)
    g.replay()
    wait_or_fail("prefetch_state")
    assert all(torch.equal(a, b) for a, b in zip((P.ssm, P.conv, P.pend, w_ba, W.params), keep))
    ok = dict(state=P.state(), w_ba=None, params=None, slots=vptr(slots), num_seqs=B)
    bad = [{**ok, "num_seqs": -1}, {**ok, "num_seqs": 257}, {**ok, "slots": None}, {**ok, "w_ba": vptr(w_ba) + 8},
           {**ok, "state": gdn.State(None, 0, None, 0, None, 0)}]
    for a in bad:
        with pytest.raises(InvalidArgError):
            gdn.prefetch_state(**a, stream=stream())




LONG_CASES = [
    ("multi", [1100, 1300, 1200], [0, 256, 100]),   # several requested checkpoints per sequence
    ("last", [1100, 1300, 1200], [0, 256, 100]),    # the engine's pattern: the last crossed boundary only
    ("none", [1630, 1500], [128, 0]),               # nothing requested
    ("last", [6500], [128]),                        # one long sequence
    # single chunks of 1000-3000 tokens late in a context: unaligned / aligned resume, fresh
    ("last", [1000], [30017]),
    ("last", [2000], [30080]),
    ("last", [3000], [0]),
    ("multi", [1500], [30100]),
    ("none", [1200], [30001]),
    # 2-4 short chunks; incl. a sequence crossing no boundary (20 @ 30001) and one ending on a boundary (208 @ 30000)
    ("last", [300, 500], [30001, 45000]),
    ("last", [300, 1500, 700], [0, 31000, 40077]),
    ("multi", [500, 400, 300, 1000], [128, 33333, 0, 50000]),
    ("last", [20, 208, 1300, 777], [30001, 30000, 0, 40000]),
    ("none", [600, 900, 1500], [30000, 0, 35555]),
    ("null", [1630, 1500], [128, 0]),               # no checkpoint arrays at all (ckpt_dst NULL)
    ("null", [2000], [30001]),
]


def long_case(W, mode, lens, pos0s, lead=0, trail=0):
    """Inputs of a long-chunk case: random tokens, random initial states (ignored for sequences at position 0),
    checkpoint requests by mode (multi: every third boundary + the last; last: the last crossed boundary; none: all
    -1; null: no checkpoint arrays); the call's rows start `lead` rows into the token buffer (row0, as behind the
    decode rows of a mixed step) and end `trail` rows after the last sequence.
    Returns run(tactic) -> (pools, out) (tactic: a gdn.PrefillTactic or None) and the reference check."""
    gen = torch.Generator(device=DEV).manual_seed(21)
    slots = [2, 5, 7, 1][:len(lens)]
    rows = sum(lens)
    qkvz, ba = rand_tokens(lead + rows + trail, gen)
    inits = {}
    for s, p0 in zip(slots, pos0s):
        inits[s] = rand_state(gen)
    seqs, ckpts, r = [], [], lead
    want = {}
    for L, p0, s in zip(lens, pos0s, slots):
        seqs.append((r, L, p0, s))
        nb = (p0 + L) // CKPT - p0 // CKPT
        dl = []
        for kk in range(nb):
            if (mode == "multi" and kk % 3 == 1) or (mode in ("multi", "last") and kk == nb - 1):
                dl.append(len(want))
                want[(s, kk)] = dl[-1]
            else:
                dl.append(-1)
        ckpts.append(dl)
        r += L
    assert len(want) <= 16

    def run(tactic):
        P = Pools(8)
        for s in slots:
            P.ssm[s], P.conv[s, :3] = inits[s]
        P.ck_ssm = torch.zeros(16, HV, D, D, dtype=torch.bfloat16, device=DEV)
        P.ck_conv = torch.zeros(16, 3, CONV, dtype=torch.bfloat16, device=DEV)
        with force_tactic(tactic):
            out = run_prefill(W, P, qkvz, ba, seqs, row0=lead, ckpts=None if mode == "null" else ckpts)
        return P, out

    def check_ref(P, out, tag):
        for (r0, L, p0, s) in seqs:
            S0, h0 = (inits[s][0].float(), inits[s][1].float()) if p0 > 0 else (
                torch.zeros(HV, D, D, device=DEV), torch.zeros(3, CONV, device=DEV))
            first = (p0 // CKPT + 1) * CKPT - p0
            bounds = list(range(first, L + 1, CKPT))
            ref, S, hist, snaps = ref_run(W, S0, h0, qkvz[r0:r0 + L], ba[r0:r0 + L], snap_at=bounds)
            e_out, e_s = rel(out[r0:r0 + L], ref), rel(P.ssm[s], S)
            print(f"{tag} len={L} pos0={p0}: out rel {e_out:.2e}, state rel {e_s:.2e}")
            assert e_out < TOL_PREFILL_OUT and e_s < TOL_STATE
            assert torch.equal(P.conv[s, :3].float(), hist)
            x = torch.cat([h0.bfloat16(), qkvz[r0:r0 + L, :CONV]])
            for kk, j in enumerate(bounds):
                if (s, kk) in want:
                    dst = want[(s, kk)]
                    e = rel(P.ck_ssm[dst], snaps[j])
                    assert e < TOL_STATE, (s, kk, e)
                    assert torch.equal(P.ck_conv[dst], x[j:j + 3])
        # nothing written beyond the requested checkpoint slots
        assert P.ck_ssm[len(want):].abs().sum().item() == 0 and P.ck_conv[len(want):].abs().sum().item() == 0

    return run, check_ref


@pytest.mark.parametrize("tactic", ["auto", "ours", "fi", "fi-vs2"])
@pytest.mark.parametrize("mode,lens,pos0s", LONG_CASES)
def test_prefill_long(W, mode, lens, pos0s, tactic):
    """Long chunks on every prefill tactic (auto dispatch, ours, FlashInfer v_split 1 / 2 on front-padded sequences
    with in-kernel checkpoints): fresh,
    aligned / unaligned resume with history (slot contents of fresh sequences must be ignored), checkpoint
    requests several / last / none; outputs, final states, conv windows and checkpoints vs the reference."""
    run, check_ref = long_case(W, mode, lens, pos0s)
    P, out = run(TACTICS[tactic])
    check_ref(P, out, f"{tactic} {mode}")


@pytest.mark.parametrize("mode,lens,pos0s", [c for c in LONG_CASES if len(c[1]) > 1 or c[1][0] <= 3000])
def test_prefill_fi_vsplit_bitwise(W, mode, lens, pos0s):
    """The V-split FlashInfer kernel (v_split=2) is bitwise identical to v_split=1 through the whole prefill path."""
    run, _ = long_case(W, mode, lens, pos0s)
    P1, o1 = run(TACTICS["fi"])
    P2, o2 = run(TACTICS["fi-vs2"])
    assert torch.equal(o1, o2)
    for a in ("ssm", "conv", "ck_ssm", "ck_conv", "n_commit"):
        assert torch.equal(getattr(P1, a), getattr(P2, a)), a


# Single sequences on the context-parallel FlashInfer path: the LONG_CASES singles plus a 384-row minimum (3 segments
# of one 128-block each after 5 padding rows), a long multi-checkpoint resume and a long fresh sequence; some behind
# leading / trailing call rows.
CP_CASES = [c + (0, 0) for c in LONG_CASES if len(c[1]) == 1] + [
    ("last", [384], [5], 0, 0),
    ("multi", [5000], [30017], 37, 11),
    ("last", [9000], [0], 0, 0),
    ("none", [4096], [256], 300, 0),
]


@pytest.mark.parametrize("m", [3, 4, 6])
@pytest.mark.parametrize("mode,lens,pos0s,lead,trail", CP_CASES)
def test_prefill_cp(W, mode, lens, pos0s, lead, trail, m):
    """Context-parallel path (m segments, capped by rows / 128): outputs, final state, conv window and checkpoints vs
    the fp32 reference; close to the sequential FlashInfer path (v_split 2)."""
    run, check_ref = long_case(W, mode, lens, pos0s, lead, trail)
    P, out = run(gdn.PrefillTactic.ContextParallel(num_segments=m))
    check_ref(P, out, f"fi-cp m={m} {mode}")
    P2, o2 = run(TACTICS["fi-vs2"])
    rows = slice(lead, lead + sum(lens))
    e_out, e_s = rel(out[rows], o2[rows]), rel(P.ssm, P2.ssm)
    print(f"fi-cp m={m} vs fi-vs2: out rel {e_out:.2e}, states rel {e_s:.2e}")
    assert e_out < 1e-2 and e_s < 1e-2
    assert torch.equal(P.conv, P2.conv) and torch.equal(P.ck_conv, P2.ck_conv) and torch.equal(P.n_commit, P2.n_commit)


def test_prefill_cp_graph(W):
    """The context-parallel path captured in a CUDA graph: replay == eager (bitwise)."""
    gen = torch.Generator(device=DEV).manual_seed(17)
    L, p0 = 3000, 30017
    qp, bp = rand_tokens(L, gen)
    S, hist = rand_state(gen)

    def fresh_pools():
        P = Pools(2)
        P.ssm[1] = S
        P.conv[1, :3] = hist
        return P

    nb = (p0 + L) // CKPT - p0 // CKPT
    b, keep = make_batch(i32([0, L]), torch.arange(p0, p0 + L, dtype=torch.int32, device=DEV), i32([1]), i32([0]),
                         i32([-1] * (nb - 1) + [0]))
    wsb = gdn.prefill_workspace_bytes(1, L)
    ws = torch.empty(wsb, dtype=torch.uint8, device=DEV)
    gdn.init()

    def call(P, o):
        gdn.prefill(out=vptr(o), ld_out=OUT, quant=None, state=P.state(), ckpt=P.ckpt(),
                    num_commit=vptr(P.n_commit),
                    qkvz=vptr(qp), ld_qkvz=QKVZ, ba=vptr(bp), ld_ba=BA, params=vptr(W.params), batch=b, num_seqs=1,
                    row0=0, num_rows=L, conv_done=None, workspace=vptr(ws), workspace_bytes=wsb, stream=stream())

    cp4 = gdn.PrefillTactic.ContextParallel(num_segments=4)
    Pe, oe = fresh_pools(), torch.zeros(L, OUT, dtype=torch.bfloat16, device=DEV)
    with force_tactic(cp4):
        call(Pe, oe)
    torch.cuda.synchronize()
    Pg, og = fresh_pools(), torch.zeros_like(oe)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), force_tactic(cp4):
        with torch.cuda.graph(g, stream=s):
            call(Pg, og)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(og, oe) and torch.equal(Pg.ssm, Pe.ssm) and torch.equal(Pg.ck_ssm, Pe.ck_ssm)
    assert Pe.ck_ssm[0].abs().sum() > 0


# Multi-sequence calls of the FlashInfer path as mixed engine steps make them: 2-16 ragged chunks behind decode rows
# (row0 > 0, trailing rows), fresh (pos0 0, slot garbage ignored), resumed at a checkpoint (pos0 % 128 == 0) and
# unaligned starts, sequences crossing no / one / several 128-boundaries, a checkpoint requested at every one.
MANY_CASES = [
    (2, [300, 260], [30001, 0]),
    (4, [700, 5, 380, 129], [0, 256, 30001, 127]),
    (5, [300, 300, 300, 300, 300], [0, 128, 0, 40001, 384]),
    (6, [1, 640, 64, 900, 130, 250], [999, 0, 4096, 77, 30000, 0]),
    (8, [256] * 8, [0, 0, 128, 896, 50, 1000, 30005, 0]),
    (8, [37, 900, 211, 128, 1200, 3, 500, 640], [0, 384, 30127, 256, 0, 125, 41000, 7]),
    (12, [180, 220, 90, 400, 310, 128, 64, 500, 260, 333, 20, 700], [0, 30000, 5, 128, 0, 300, 0, 17, 50000, 0, 120,
                                                                     1024]),
    (16, [127, 129, 255, 257, 1, 2, 400, 128, 300, 64, 65, 640, 200, 100, 513, 50],
     [1, 127, 0, 128, 255, 0, 30000, 40000, 33, 64, 63, 0, 1000, 2000, 30001, 126]),
]


def rowwise_rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-30)).max().item()


@pytest.mark.parametrize("n,lens,pos0s", MANY_CASES, ids=lambda c: str(c) if isinstance(c, int) else None)
def test_prefill_fi_many_seqs(W, n, lens, pos0s):
    """2-16 ragged sequences in one call on the FlashInfer path (v_split 1 and 2) and on ours: outputs (whole sequence
    and worst row), final states, conv windows and every checkpoint vs the fp32 reference; FlashInfer's errors no
    larger than our passes' beyond rounding; no stray checkpoint writes; v_split 2 bitwise == v_split 1."""
    assert len(lens) == n == len(pos0s)
    gen = torch.Generator(device=DEV).manual_seed(100 + n + sum(lens))
    row0, tail = 13, 5
    total = row0 + sum(lens) + tail
    qkvz, ba = rand_tokens(total, gen)
    nslots = n + 3
    slots = torch.randperm(nslots, generator=torch.Generator().manual_seed(n))[:n].tolist()
    inits = {s: rand_state(gen) for s in range(nslots)}
    seqs, ckpts, r, nck = [], [], row0, 0
    for L, p0, s in zip(lens, pos0s, slots):
        seqs.append((r, L, p0, s))
        nb = (p0 + L) // CKPT - p0 // CKPT
        ckpts.append(list(range(nck, nck + nb)))
        nck += nb
        r += L

    def run(tactic):
        P = Pools(nslots)
        for s in range(nslots):
            P.ssm[s], P.conv[s, :3] = inits[s]
        P.ck_ssm = torch.zeros(nck + 2, HV, D, D, dtype=torch.bfloat16, device=DEV)
        P.ck_conv = torch.zeros(nck + 2, 3, CONV, dtype=torch.bfloat16, device=DEV)
        with force_tactic(TACTICS[tactic]):
            out = run_prefill(W, P, qkvz, ba, seqs, row0=row0, rows=total - row0, ckpts=ckpts)
        return P, out

    res = {tactic: run(tactic) for tactic in ("ours", "fi", "fi-vs2")}
    errs = {}
    for si, (r0, L, p0, s) in enumerate(seqs):
        S0, h0 = (inits[s][0].float(), inits[s][1].float()) if p0 > 0 else (
            torch.zeros(HV, D, D, device=DEV), torch.zeros(3, CONV, device=DEV))
        first = (p0 // CKPT + 1) * CKPT - p0
        bounds = list(range(first, L + 1, CKPT))
        ref, S, hist, snaps = ref_run(W, S0, h0, qkvz[r0:r0 + L], ba[r0:r0 + L], snap_at=bounds)
        x = torch.cat([h0.bfloat16(), qkvz[r0:r0 + L, :CONV]])
        for tactic, (P, out) in res.items():
            e = {"out": rel(out[r0:r0 + L], ref), "row": rowwise_rel(out[r0:r0 + L], ref), "state": rel(P.ssm[s], S),
                 "ck": max([rel(P.ck_ssm[d], snaps[j]) for d, j in zip(ckpts[si], bounds)], default=0.0)}
            errs[(si, tactic)] = e
            print(f"{tactic} seq {si} len={L} pos0={p0}: out {e['out']:.2e} worst row {e['row']:.2e} "
                  f"state {e['state']:.2e} ckpts({len(bounds)}) {e['ck']:.2e}")
            assert e["out"] < TOL_PREFILL_OUT and e["state"] < TOL_STATE and e["ck"] < TOL_STATE, (tactic, si, e)
            assert torch.equal(P.conv[s, :3].float(), hist), (tactic, si)
            for d, j in zip(ckpts[si], bounds):
                assert torch.equal(P.ck_conv[d], x[j:j + 3]), (tactic, si, j)
    for tactic, (P, out) in res.items():
        assert P.ck_ssm[nck:].abs().sum().item() == 0 and P.ck_conv[nck:].abs().sum().item() == 0, tactic
        assert torch.isnan(out[:row0].float()).all(), tactic
        untouched = [s for s in range(nslots) if s not in slots]
        for s in untouched:
            assert torch.equal(P.ssm[s], inits[s][0]), (tactic, s)
    # FlashInfer vs our passes: same error level (both bf16 tensor-core chunk forms; a wrong sequence/chunk/slot
    # mapping shows as an error far above ours)
    for si in range(n):
        for k in ("out", "row", "state", "ck"):
            assert errs[(si, "fi")][k] <= 2.0 * errs[(si, "ours")][k] + 2e-3, (si, k, errs[(si, "ours")],
                                                                              errs[(si, "fi")])
    P1, o1 = res["fi"]
    P2, o2 = res["fi-vs2"]
    assert torch.equal(o1[row0:row0 + sum(lens)], o2[row0:row0 + sum(lens)])
    for a in ("ssm", "conv", "ck_ssm", "ck_conv"):
        assert torch.equal(getattr(P1, a), getattr(P2, a)), a


@pytest.mark.parametrize("T", [5, 6, 7])
@pytest.mark.parametrize("tactic", ["auto", "fi", "fi-vs2"])
def test_cuda_graph_capture(W, tactic, T):
    """Prefill + verify decode (T tokens per sequence, max_q = T) + commit of all T captured in one CUDA graph;
    replay == eager (bitwise). Prefill tactic: auto, FlashInfer v_split 1 / 2 (when built)."""
    gen = torch.Generator(device=DEV).manual_seed(13)
    lens, pos0s, slots = [1600, 1530], [0, 300], [1, 3]
    rows_p = sum(lens)
    qp, bp = rand_tokens(rows_p, gen)
    qd, bd = rand_tokens(2 * T, gen)
    S, hist = rand_state(gen)

    def fresh_pools():
        P = Pools(4)
        P.ssm[3] = S
        P.conv[3, :3] = hist
        return P

    cu_p = i32([0, lens[0], rows_p])
    pos_p = torch.cat([torch.arange(p, p + L, dtype=torch.int32) for p, L in zip(pos0s, lens)]).to(DEV)
    cu_d = i32([0, T, 2 * T])
    pos_d = torch.cat([torch.arange(p + L, p + L + T, dtype=torch.int32) for p, L in zip(pos0s, lens)]).to(DEV)
    sl = i32(slots)
    pos_c = torch.tensor([p + L + T for p, L in zip(pos0s, lens)], dtype=torch.int32, device=DEV)
    wsp_b = gdn.prefill_workspace_bytes(2, rows_p)
    wsp = torch.empty(wsp_b, dtype=torch.uint8, device=DEV)
    # the last crossed boundary of each sequence requested (the engine's pattern); slots 0 / 2 of the ckpt pool
    nbs = [(p + L) // CKPT - p // CKPT for p, L in zip(pos0s, lens)]
    ck_dst = i32([-1] * (nbs[0] - 1) + [0] + [-1] * (nbs[1] - 1) + [2])
    bpre, k1 = make_batch(cu_p, pos_p, sl, i32([0, nbs[0]]), ck_dst)
    gdn.init()
    bdec, k2 = make_batch(cu_d, pos_d, sl)
    bcom, k3 = make_batch(None, pos_c, sl)

    sl_long = sl.long()

    def step(P, out_p, out_d, qd_buf):
        gdn.prefill(out=vptr(out_p), ld_out=OUT, quant=None, state=P.state(), ckpt=P.ckpt(),
                    num_commit=vptr(P.n_commit), qkvz=vptr(qp), ld_qkvz=QKVZ, ba=vptr(bp), ld_ba=BA,
                    params=vptr(W.params), batch=bpre, num_seqs=2, row0=0, num_rows=rows_p, conv_done=None,
                    workspace=vptr(wsp), workspace_bytes=wsp_b, stream=stream())
        DECODE(out=vptr(out_d), ld_out=OUT, quant=qd_buf.arg(), state=P.state(), ckpt=P.ckpt(), qkvz=vptr(qd),
               ld_qkvz=QKVZ, **dec_ba(bd), params=vptr(W.params), batch=bdec, num_commit=vptr(P.n_commit), num_seqs=2,
               max_q_len=T, stream=stream())
        P.n_commit.index_fill_(0, sl_long, T)  # as the sampler would (a device op, captured)
        gdn.commit(state=P.state(), ckpt=P.ckpt(), batch=bcom, num_commit=vptr(P.n_commit), num_seqs=2,
                   stream=stream())
        P.n_commit.index_fill_(0, sl_long, 0)  # the caller's reset after the last layer's commit

    Pe = fresh_pools()
    oe_p = torch.zeros(rows_p, OUT, dtype=torch.bfloat16, device=DEV)
    oe_d = torch.zeros(2 * T, OUT, dtype=torch.bfloat16, device=DEV)
    qe_d = QBuf(2 * T)
    with force_tactic(TACTICS[tactic]):
        step(Pe, oe_p, oe_d, qe_d)
    torch.cuda.synchronize()

    Pg = fresh_pools()
    og_p = torch.zeros_like(oe_p)
    og_d = torch.zeros_like(oe_d)
    qg_d = QBuf(2 * T)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), force_tactic(TACTICS[tactic]):
        with torch.cuda.graph(g, stream=s):
            step(Pg, og_p, og_d, qg_d)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    assert Pg.ssm[1].abs().sum().item() == 0  # capture executed nothing
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(og_p, oe_p) and torch.equal(og_d, oe_d)
    assert torch.equal(qg_d.xq, qe_d.xq) and torch.equal(qg_d.xsf, qe_d.xsf)
    ref = QBuf.of(oe_d)
    assert torch.equal(qe_d.xq, ref.xq) and torch.equal(qe_d.xsf, ref.xsf)
    assert torch.equal(Pg.ssm, Pe.ssm) and torch.equal(Pg.conv[:, :3], Pe.conv[:, :3])
    assert torch.equal(Pg.ck_ssm, Pe.ck_ssm) and Pe.ck_ssm[0].abs().sum() > 0 and Pe.ck_ssm[2].abs().sum() > 0
    assert torch.all(Pg.n_commit == 0)


@pytest.mark.parametrize("mq", [5, 6, 7])
@pytest.mark.parametrize("nd,lens", [(3, [40]), (40, [1600, 1530])])
def test_mxfp8_output(W, nd, lens, mq):
    """Fused gated norm -> MXFP8 as the engine uses it: decode rows (mq tokens per sequence, pending counts
    1..pend_bound(mq)) then prefill rows of one step into the input of one out_proj GEMM of m rows (R8c4 scales for
    small m, R128c4 for large m; the second prefill takes the FlashInfer path when built). Bitwise
    gemm.quant_mxfp8 of the bf16 outputs incl. scale padding; decode with out = NULL; states unchanged by the
    output mode."""
    gen = torch.Generator(device=DEV).manual_seed(31)
    td = nd * mq
    rows = td + sum(lens)
    q0, b0 = rand_tokens(nd * MAXQ, gen)
    qkvz, ba = rand_tokens(rows, gen)
    nslot = nd + len(lens)
    S0 = (torch.randn(nslot, HV, D, D, device=DEV, generator=gen) * 0.05).bfloat16()
    C0 = torch.randn(nslot, CONV_ROWS, CONV, device=DEV, generator=gen).bfloat16()
    seqs_d = [(i * mq, mq, 1000 + 7 * i, i) for i in range(nd)]
    seqs_p, r = [], td
    for j, L in enumerate(lens):
        seqs_p.append((r, L, 256, nd + j))
        r += L
    res = []
    for fused in (False, True):
        P = Pools(nslot)
        P.ssm.copy_(S0)
        P.conv.copy_(C0)
        run_decode(W, P, q0, b0, [(i * MAXQ, MAXQ, 1000 + 7 * i - MAXQ, i) for i in range(nd)])  # pending records
        P.n_commit[:nd] = torch.arange(nd, dtype=torch.int32, device=DEV) % pend_bound(mq) + 1
        if fused:
            qb = QBuf(rows)
            run_decode(W, P, qkvz, ba, seqs_d, quant=qb, bf16_out=False)
            run_prefill(W, P, qkvz, ba, seqs_p, row0=td, quant=qb)
            res.append((qb, P))
        else:
            od = run_decode(W, P, qkvz, ba, seqs_d)
            op = run_prefill(W, P, qkvz, ba, seqs_p, row0=td)
            res.append((torch.cat([od[:td], op[td:]]), P))
    (o, Pa), (qb, Pb) = res
    ref = QBuf.of(o)
    print(f"mxfp8 output m={rows}: scale layout {gemm.mxfp8_act_sf_layout(rows, OUT_PROJ_N, OUT)}")
    assert torch.equal(qb.xq, ref.xq) and torch.equal(qb.xsf, ref.xsf)
    assert torch.equal(Pa.ssm, Pb.ssm) and torch.equal(Pa.conv, Pb.conv) and torch.equal(Pa.pend, Pb.pend)


class PaddedPools(Pools):
    """Pools whose ssm / checkpoint-ssm slots sit at a padded slot stride (elements, multiple of 8), as the engine's
    checkpoint pool does (one checkpoint holds every layer)."""

    def __init__(self, nslots, ssm_stride, ck_stride):
        super().__init__(nslots)
        self.ssm_stride, self.ck_stride = ssm_stride, ck_stride
        self.ssm_buf = torch.zeros(nslots, ssm_stride, dtype=torch.bfloat16, device=DEV)
        self.ck_buf = torch.zeros(nslots, ck_stride, dtype=torch.bfloat16, device=DEV)
        self.ssm = self.ssm_buf[:, :HV * D * D].view(nslots, HV, D, D)
        self.ck_ssm = self.ck_buf[:, :HV * D * D].view(nslots, HV, D, D)

    def state(self):
        return gdn.State(vptr(self.ssm), self.ssm_stride, vptr(self.conv), CONV_ROWS * CONV, vptr(self.pend),
                         PEND_BYTES)

    def ckpt(self):
        return gdn.Ckpt(vptr(self.ck_ssm), self.ck_stride, vptr(self.ck_conv), 3 * CONV)


@pytest.mark.parametrize("tactic", ["fi", "fi-vs2"])
def test_prefill_fi_padded_slot_strides(W, tactic):
    """FlashInfer path with non-compact ssm / checkpoint slot strides: bitwise equal to compact pools, padding never
    written (the kernel views the pools with static [32][128][128] inner strides and a runtime slot stride)."""
    gen = torch.Generator(device=DEV).manual_seed(77)
    lens, pos0s, slots = [1300, 700], [30001, 256], [2, 5]
    qkvz, ba = rand_tokens(sum(lens), gen)
    inits = {s: rand_state(gen) for s in slots}
    seqs, ckpts, r, nck = [], [], 0, 0
    for L, p0, s in zip(lens, pos0s, slots):
        seqs.append((r, L, p0, s))
        nb = (p0 + L) // CKPT - p0 // CKPT
        ckpts.append(list(range(nck, nck + nb)))
        nck += nb
        r += L
    res = []
    for P in (Pools(16), PaddedPools(16, HV * D * D + 136, 3 * HV * D * D + 8)):
        for s in slots:
            P.ssm[s], P.conv[s, :3] = inits[s]
        with force_tactic(TACTICS[tactic]):
            out = run_prefill(W, P, qkvz, ba, seqs, ckpts=ckpts)
        res.append((out, P))
    (o1, P1), (o2, P2) = res
    assert nck == 15
    assert torch.equal(o1, o2)
    assert torch.equal(P1.ssm, P2.ssm) and torch.equal(P1.ck_ssm[:nck], P2.ck_ssm[:nck])
    assert P2.ssm_buf[:, HV * D * D:].abs().sum().item() == 0 and P2.ck_buf[:, HV * D * D:].abs().sum().item() == 0


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q", "-s"] + sys.argv[1:]))
