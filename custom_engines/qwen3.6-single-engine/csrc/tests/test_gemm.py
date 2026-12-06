"""gemm area: MXFP8 quant / weight prepare / MXFP8 GEMM / BF16 GEMM vs torch and FlashInfer references.

Run on a GPU node: PYTHONPATH=<dir of _q36k.abi3.so> python3 -m pytest -q -s csrc/tests/test_gemm.py
Prints max / mean abs and relative-L2 errors per case (-s).
"""
import time

import pytest
import torch

from q36k import BUNDLE_SM, InvalidArgError, attn, gemm, misc, ptr, set_pdl, stream, tune

DEV = "cuda"

# (N, K) of the MXFP8 dense GEMMs: in_proj_qkvz, out_proj/o_proj, qkv_proj, shared gate_up, shared down,
# and the optional MXFP8 draft lm_head.
MX_SHAPES = [(12288, 2048), (2048, 4096), (9216, 2048), (1024, 2048), (2048, 512)]
LM_HEAD = (248320, 2048)
MS = [1, 5, 64, 100, 256, 257, 640, 2048, 8192]

gemm.init()


# ------------------------------------------------------------------------------------------------
# helpers


def sf_to_linear(buf, rows, kb, layout):
    """Decode a q36k/trtllm-gen scale buffer (uint8, 1-D) to [rows, kb]."""
    r = torch.arange(rows, device=buf.device)[:, None]
    c = torch.arange(kb, device=buf.device)[None, :]
    kt = (kb + 3) // 4
    if layout == "linear":
        off = r * kb + c
    elif layout == "r8c4":
        off = ((r // 8) * kt + c // 4) * 32 + (r % 8) * 4 + c % 4
    else:
        off = ((r // 128) * kt + c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4
    return buf[off.reshape(-1)].reshape(rows, kb)


def linear_to_sf(sf_lin, layout):
    """Encode [rows, kb] scales into the padded r8c4 / r128c4 buffer (pad entries 0)."""
    rows, kb = sf_lin.shape
    pr = (rows + 7) // 8 * 8 if layout == "r8c4" else (rows + 127) // 128 * 128
    kbp = (kb + 3) // 4 * 4
    full = torch.zeros(pr, kbp, dtype=torch.uint8, device=sf_lin.device)
    full[:rows, :kb] = sf_lin
    buf = torch.zeros(pr * kbp, dtype=torch.uint8, device=sf_lin.device)
    r = torch.arange(pr, device=buf.device)[:, None]
    c = torch.arange(kbp, device=buf.device)[None, :]
    kt = kbp // 4
    if layout == "r8c4":
        off = ((r // 8) * kt + c // 4) * 32 + (r % 8) * 4 + c % 4
    else:
        off = ((r // 128) * kt + c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4
    buf[off.reshape(-1)] = full.reshape(-1)
    return buf


def act_layout(m, n, k):
    return "r8c4" if gemm.mxfp8_act_sf_layout(m, n, k) == gemm.ActSfLayout.R8c4 else "r128c4"


def dequant(q_u8, sf_lin):
    """q: uint8 view of e4m3 [R, K]; sf: uint8 [R, K/32] -> fp32."""
    x = q_u8.view(torch.float8_e4m3fn).float()
    s = torch.exp2(sf_lin.float() - 127.0)
    return (x.view(x.shape[0], -1, 32) * s[..., None]).view(x.shape)


def quant_vllm_torch(x):
    """vLLM `_mxfp8_e4m3_quantize_torch` (the formula of the recipe's torch fallback)."""
    xb = x.float().view(x.shape[0], -1, 32)
    amax = xb.abs().amax(-1).clamp(min=torch.finfo(torch.float32).tiny)
    sb = (torch.ceil(torch.log2(amax / 448.0)) + 127.0).clamp(0, 254)
    q = (xb / torch.exp2(sb - 127.0)[..., None]).view(x.shape).to(torch.float8_e4m3fn)
    return q.view(torch.uint8), sb.to(torch.uint8)


def fi_quant(x):
    """FlashInfer mxfp8_quantize(cute-dsl, linear scales): the quantizer the vLLM recipe runs on sm10x."""
    import flashinfer

    q, s = flashinfer.mxfp8_quantize(x, is_sf_swizzled_layout=False, backend="cute-dsl")
    return q.view(torch.uint8), s.view(torch.uint8).reshape(x.shape[0], -1)


def q36k_quant(x, n):
    """Quantize x [m, k] for the GEMM with output width n."""
    m, k = x.shape
    xq = torch.empty(m, k, dtype=torch.uint8, device=DEV)
    xsf = torch.empty(gemm.mxfp8_act_sf_bytes(m, n, k), dtype=torch.uint8, device=DEV)
    gemm.quant_mxfp8(ptr(xq), ptr(xsf), ptr(x), x.stride(0), m, n, k, stream())
    return xq, xsf


def q36k_prepare(w):
    n, k = w.shape
    wq = torch.empty(gemm.mxfp8_weight_bytes(n, k), dtype=torch.uint8, device=DEV)
    wsf = torch.empty(gemm.mxfp8_weight_sf_bytes(n, k), dtype=torch.uint8, device=DEV)
    gemm.prepare_mxfp8_weight(ptr(wq), ptr(wsf), ptr(w), n, k, stream())
    return wq.view(n, k), wsf


def unshuffle_rows(n):
    """Inverse of FlashInfer shuffle_matrix_a(epilogue_tile_m=128): kernel row d holds source row src[d]."""
    d = torch.arange(n)
    j = d % 32
    return (d - j + (j % 8) * 4 + j // 8).to(DEV)


def weight_ref(n, k, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(n, k, generator=g, device=DEV) * 0.02).to(torch.bfloat16)


def act(m, k, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(m, k, generator=g, device=DEV)
    # heavy-tailed rows/blocks like real activations (outlier channels)
    x[:, ::97] *= 20.0
    return x.to(torch.bfloat16)


def errs(y, ref):
    d = (y.float() - ref).abs()
    rel = (d.norm() / ref.norm().clamp(min=1e-30)).item()
    return d.max().item(), d.mean().item(), rel


def mx_gemm(xq, xsf, wq, wsf, m, n, k, tactic=None):
    y = torch.empty(m, n, dtype=torch.bfloat16, device=DEV)
    wsb = gemm.mxfp8_workspace_bytes(m, n, k)
    ws = torch.empty(max(wsb, 1), dtype=torch.uint8, device=DEV)
    if tactic is None:
        gemm.mxfp8(ptr(y), ptr(xq), ptr(xsf), ptr(wq), ptr(wsf), m, n, k, ptr(ws), wsb, stream())
    else:
        gemm.mxfp8_with_tactic(tactic, ptr(y), ptr(xq), ptr(xsf), ptr(wq), ptr(wsf), m, n, k, ptr(ws), wsb, stream())
    return y


# ------------------------------------------------------------------------------------------------
# quantization


@pytest.mark.parametrize("n", [1024, 12288])
@pytest.mark.parametrize("m,k", [(1, 2048), (7, 2048), (64, 4096), (300, 512), (2048, 2048), (8191, 4096)])
def test_quant_matches_flashinfer(m, k, n):
    x = act(m, k, seed=m)
    x[0, :32] = 0  # all-zero block
    x[-1, 32:64] = torch.tensor([448.0 * 2 ** -3] + [1e-3] * 31).to(torch.bfloat16)  # amax exactly 448*2^e
    xq, xsf = q36k_quant(x, n)
    sf = sf_to_linear(xsf, m, k // 32, act_layout(m, n, k))
    assert torch.equal(linear_to_sf(sf, act_layout(m, n, k)), xsf)  # layout round trip incl. zero padding
    fq, fs = fi_quant(x)
    q_mis = (xq != fq).sum().item()
    s_mis = (sf != fs).sum().item()
    tq, ts = quant_vllm_torch(x)
    t_q_mis = (xq != tq).sum().item()
    t_s_mis = (sf != ts).sum().item()
    print(f"\nquant m={m} n={n} k={k} ({act_layout(m, n, k)}): vs FlashInfer cute-dsl q/sf mismatches {q_mis}/{s_mis}; "
          f"vs vLLM torch formula {t_q_mis}/{t_s_mis} of {xq.numel()}/{sf.numel()}")
    assert q_mis == 0 and s_mis == 0
    # The torch formula (fp32 log2 + division) may differ only on blocks whose amax/448 sits within
    # rounding of a power of two; dequantized values must agree to e4m3 precision there.
    assert t_s_mis <= max(1, sf.numel() // 1000)
    if k == 2048 and m in (1, 2048):
        # pad rows of the swizzled scale buffer are zero
        rows = (m + 7) // 8 * 8 if act_layout(m, n, k) == "r8c4" else (m + 127) // 128 * 128
        if rows > m:
            pad = sf_to_linear(xsf, rows, k // 32, act_layout(m, n, k))[m:]
            assert (pad == 0).all()


def test_quant_strided_input():
    m, k = 37, 2048
    big = act(m, 3 * k, seed=3)
    x = big[:, k : 2 * k]
    xq, xsf = q36k_quant(x, 2048)
    xq2, xsf2 = q36k_quant(x.contiguous(), 2048)
    assert torch.equal(xq, xq2) and torch.equal(xsf, xsf2)


# ------------------------------------------------------------------------------------------------
# weight preparation


@pytest.mark.parametrize("n,k", MX_SHAPES)
def test_prepare_matches_flashinfer_shuffle(n, k):
    import flashinfer
    from flashinfer import shuffle_matrix_a, shuffle_matrix_sf_a

    w = weight_ref(n, k, seed=n + k)
    wq, wsf = q36k_prepare(w)
    fq, fs = fi_quant(w)
    ref_q = shuffle_matrix_a(fq, 128)
    ref_s = shuffle_matrix_sf_a(fs.reshape(n, k // 32), 128, 32).view(torch.uint8).reshape(-1)
    assert torch.equal(wq, ref_q), "weight bytes differ from flashinfer.shuffle_matrix_a"
    half = wsf.numel() // 2
    assert torch.equal(wsf[: ref_s.numel()], ref_s), "scales differ from flashinfer.shuffle_matrix_sf_a"
    # second half: natural-row-order 128x4 scales for the CuTe DSL kernels (= mxfp8_quantize swizzled)
    _, nat = flashinfer.mxfp8_quantize(w, is_sf_swizzled_layout=True, backend="cute-dsl")
    assert torch.equal(wsf[half: half + nat.numel()], nat.view(torch.uint8).reshape(-1)), "natural scales"


def test_prepare_rows_matches_full():
    n, k = 9216, 2048  # qkv_proj = [q 8192; k 512; v 512]
    w = weight_ref(n, k, seed=11)
    full_q, full_s = q36k_prepare(w)
    wq = torch.zeros_like(full_q)
    wsf = torch.zeros_like(full_s)
    for b, e in [(0, 8192), (8192, 8704), (8704, 9216)]:
        part = w[b:e].contiguous()
        gemm.prepare_mxfp8_weight_rows(ptr(wq), ptr(wsf), ptr(part), n, k, b, e - b, stream())
    assert torch.equal(wq, full_q) and torch.equal(wsf, full_s)


# ------------------------------------------------------------------------------------------------
# MXFP8 GEMM


def gemm_ref(x, w):
    """fp32 product of the dequantized MXFP8 operands (same quantizer as the kernels)."""
    fq, fs = fi_quant(x)
    wq, ws = fi_quant(w)
    return dequant(fq, fs) @ dequant(wq, ws).t()


@pytest.mark.parametrize("n,k", MX_SHAPES)
@pytest.mark.parametrize("m", MS)
def test_mxfp8_gemm(m, n, k):
    x = act(m, k, seed=m * 7 + k)
    w = weight_ref(n, k, seed=n)
    wq, wsf = q36k_prepare(w)
    xq, xsf = q36k_quant(x, n)
    y = mx_gemm(xq, xsf, wq, wsf, m, n, k)
    ref = gemm_ref(x, w)
    mx, mean, rel = errs(y, ref)
    tac = gemm.mxfp8_default_tactic(m, n, k)
    print(f"\nmxfp8 gemm m={m} n={n} k={k}: max {mx:.3e} mean {mean:.3e} relL2 {rel:.2e} "
          f"[{gemm.mxfp8_tactic_name(tac)}]")
    assert torch.isfinite(y).all()
    assert rel < 4e-3  # bf16 output rounding (~2e-3 rel) + fp32 accumulation order


def test_mxfp8_gemm_large_m():
    m, (n, k) = 32768, MX_SHAPES[0]
    x = act(m, k, seed=5)
    w = weight_ref(n, k, seed=5)
    wq, wsf = q36k_prepare(w)
    xq, xsf = q36k_quant(x, n)
    y = mx_gemm(xq, xsf, wq, wsf, m, n, k)
    mx, mean, rel = errs(y[:4096], gemm_ref(x[:4096], w))
    print(f"\nmxfp8 gemm m={m} n={n} k={k} (first 4096 rows checked): max {mx:.3e} relL2 {rel:.2e}")
    assert rel < 4e-3
    mx2, _, rel2 = errs(y[-512:], gemm_ref(x[-512:], w))
    assert rel2 < 4e-3


@pytest.mark.parametrize("m", [1, 40, 160, 640])
def test_mxfp8_lm_head_draft(m):
    n, k = LM_HEAD
    x = act(m, k, seed=m)
    w = weight_ref(n, k, seed=17)
    wq, wsf = q36k_prepare(w)
    xq, xsf = q36k_quant(x, n)
    y = mx_gemm(xq, xsf, wq, wsf, m, n, k)
    mx, mean, rel = errs(y, gemm_ref(x, w))
    print(f"\nmxfp8 lm_head m={m}: max {mx:.3e} relL2 {rel:.2e}")
    assert rel < 4e-3


def tactic_ids(m, n, k):
    ids = gemm.mxfp8_tactics(m, n, k)
    assert 0 < len(ids) <= 512
    return ids


def is_cute(t):
    return gemm.mxfp8_tactic_name(t).startswith("cutedsl_")


@pytest.mark.parametrize("m,n,k", [(1, 2048, 4096), (64, 12288, 2048), (300, 9216, 2048), (2048, 2048, 512)])
def test_every_tactic(m, n, k):
    """Every kernel valid for the shape, trtllm-gen and CuTe DSL (the autotuner may pick any of them)."""
    ids = tactic_ids(m, n, k)
    cnt = len(ids)
    x = act(m, k, seed=1)
    w = weight_ref(n, k, seed=2)
    wq, wsf = q36k_prepare(w)
    xq, xsf = q36k_quant(x, n)
    ref = gemm_ref(x, w)
    sf_lin = sf_to_linear(xsf, m, k // 32, act_layout(m, n, k))
    sfs = {gemm.ActSfLayout.R8c4: linear_to_sf(sf_lin, "r8c4"), gemm.ActSfLayout.R128c4: linear_to_sf(sf_lin, "r128c4")}
    worst = 0.0
    for t in ids:
        y = mx_gemm(xq, sfs[gemm.mxfp8_tactic_act_sf_layout(t)], wq, wsf, m, n, k, tactic=t)
        _, _, rel = errs(y, ref)
        worst = max(worst, rel)
        assert rel < 4e-3, gemm.mxfp8_tactic_name(t)
    print(f"\nall {cnt} tactics m={m} n={n} k={k}: worst relL2 {worst:.2e}")


CUTE_MS = [1, 7, 160, 333, 640, 2048]


@pytest.mark.parametrize("n,k", MX_SHAPES + [LM_HEAD])
def test_cute_tactics_real_shapes(n, k):
    """Every exported SM107 CuTe DSL tactic (shuffled weight rows read through the permuted TMA layout,
    natural-order weight scales, R128c4 activation scales) at the model's shapes, odd and decode/prefill M."""
    probe = tactic_ids(256, n, k)
    cute = [t for t in probe if is_cute(t)]
    if not cute:
        pytest.skip("library built without the CuTe DSL tactics (or for another SM count)")
    w = weight_ref(n, k, seed=n + 3)
    wq, wsf = q36k_prepare(w)
    wref = dequant(*fi_quant(w))
    worst = 0.0
    for m in [mm for mm in CUTE_MS if n != LM_HEAD[0] or mm <= 256]:
        x = act(m, k, seed=m + 1)
        fq, fs = fi_quant(x)
        ref = dequant(fq, fs) @ wref.t()
        xq, xsf = q36k_quant(x, n)
        sf = linear_to_sf(sf_to_linear(xsf, m, k // 32, act_layout(m, n, k)), "r128c4")
        for t in cute:
            y = mx_gemm(xq, sf, wq, wsf, m, n, k, tactic=t)
            _, _, rel = errs(y, ref)
            worst = max(worst, rel)
            assert torch.isfinite(y).all() and rel < 4e-3, (m, gemm.mxfp8_tactic_name(t))
    print(f"\n{len(cute)} CuTe DSL tactics n={n} k={k} m={CUTE_MS}: worst relL2 {worst:.2e}")


def is_skinny(t):
    return gemm.mxfp8_tactic_name(t).startswith("skinny_")


SKINNY_MS = [1, 2, 5, 6, 8, 9, 12, 16, 17, 24, 25, 31, 32]


def skinny_grid_fits(n, m=1):
    """The skinny tactics keep to one CTA per SM: N / 128 weight-row CTAs times the K split. sm_107a splits K at least
    in 2: every model shape fits on VR200 (212 SMs). sm_103a adds the unsplit form (M <= 16): in_proj_qkvz (N 12288:
    96 CTAs unsplit, 192 split) fits on GB300 (152 SMs) up to M = 16 only."""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    return n // 128 * 2 <= sms or (BUNDLE_SM == 103 and m <= 16 and n // 128 <= sms)


def r8c4_scales(xsf, m, n, k):
    return linear_to_sf(sf_to_linear(xsf, m, k // 32, act_layout(m, n, k)), "r8c4")


@pytest.mark.parametrize("n,k", MX_SHAPES)
def test_skinny_tactics_real_shapes(n, k):
    """Every small-M weight-streaming tactic (shuffled weight rows and scales, R8c4 activation scales, cluster split-K
    reduction) at the model's shapes and every token-tile fill M <= 32 it takes (its footprint limit drops the larger
    M of the wide shapes); outputs beyond row m stay untouched and repeated calls are bitwise equal."""
    w = weight_ref(n, k, seed=n + 5)
    wq, wsf = q36k_prepare(w)
    wref = dequant(*fi_quant(w))
    worst, ran, ms = 0.0, set(), []
    for m in SKINNY_MS:
        sk = [t for t in tactic_ids(m, n, k) if is_skinny(t)]
        if not skinny_grid_fits(n, m):
            assert not sk, (m, n, k)
            continue
        assert sk or m > 8, (m, n, k)
        if not sk:
            continue
        ms.append(m)
        x = act(m, k, seed=m + 11)
        fq, fs = fi_quant(x)
        ref = dequant(fq, fs) @ wref.t()
        xq, xsf = q36k_quant(x, n)
        sf = r8c4_scales(xsf, m, n, k)
        for t in sk:
            ran.add(t)
            y = torch.full((m + 3, n), 7.0, dtype=torch.bfloat16, device=DEV)
            gemm.mxfp8_with_tactic(t, ptr(y), ptr(xq), ptr(sf), ptr(wq), ptr(wsf), m, n, k, None, 0, stream())
            _, _, rel = errs(y[:m], ref)
            worst = max(worst, rel)
            name = gemm.mxfp8_tactic_name(t)
            assert torch.isfinite(y[:m]).all() and rel < 4e-3, (m, name)
            assert (y[m:] == 7.0).all(), (m, name)
            y2 = mx_gemm(xq, sf, wq, wsf, m, n, k, tactic=t)
            assert torch.equal(y2, y[:m]), (m, name)
    if not ran:
        pytest.skip(f"n={n}: the skinny tactics need more CTAs than the GPU's SMs")
    print(f"\n{len(ran)} skinny tactics n={n} k={k} m={ms}: worst relL2 {worst:.2e}")


def test_skinny_limits():
    """The skinny tactics stop at M = 32, need N % 128 == 0 and whole 256-element K stages per split, and keep to one
    CTA per SM and half its shared memory (in_proj_qkvz at M = 24: K split 2 needs more, 4 needs 384 CTAs; the
    unsplit sm_103a form stops at M = 16). The unsplit tactics exist on sm_103a only."""
    assert not [t for t in tactic_ids(33, 2048, 4096) if is_skinny(t)]
    assert not [t for t in tactic_ids(24, 12288, 2048) if is_skinny(t)]
    names = {gemm.mxfp8_tactic_name(t) for t in tactic_ids(8, 2048, 512) if is_skinny(t)}
    split = {"_s2_"} | ({"_s1_"} if BUNDLE_SM == 103 else set())
    assert names and all(any(x in s for x in split) for s in names), names
    assert any("_s1_" in s for s in names) == (BUNDLE_SM == 103), names
    assert not [t for t in tactic_ids(17, 12288, 2048) if is_skinny(t)]


@pytest.mark.parametrize("pdl", [0, 1])
def test_skinny_graph_chain(pdl):
    """CUDA graph of quant -> GEMM pairs (PDL edges when enabled) over every skinny tactic of out_proj at M = 12:
    the pre-wait weight prefetch and the cluster reduction under graph replay with new inputs."""
    m, n, k = 12, 2048, 4096
    assert act_layout(m, n, k) == "r8c4"  # the quantizer writes what the skinny tactics read
    w = weight_ref(n, k, seed=21)
    wq, wsf = q36k_prepare(w)
    sk = [t for t in tactic_ids(m, n, k) if is_skinny(t)]
    x = act(m, k, seed=22)
    xq = torch.empty(m, k, dtype=torch.uint8, device=DEV)
    xsf = torch.empty(gemm.mxfp8_act_sf_max_bytes(m, k), dtype=torch.uint8, device=DEV)
    ys = [torch.empty(m, n, dtype=torch.bfloat16, device=DEV) for _ in sk]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    set_pdl(bool(pdl))
    try:
        with torch.cuda.stream(s):
            with torch.cuda.graph(g, stream=s):
                sh = s.cuda_stream
                for t, y in zip(sk, ys):
                    gemm.quant_mxfp8(ptr(xq), ptr(xsf), ptr(x), k, m, n, k, sh)
                    gemm.mxfp8_with_tactic(t, ptr(y), ptr(xq), ptr(xsf), ptr(wq), ptr(wsf), m, n, k, None, 0, sh)
    finally:
        set_pdl(True)
    for seed in (23, 24):
        x.copy_(act(m, k, seed=seed))
        g.replay()
        torch.cuda.synchronize()
        ref = gemm_ref(x, w)
        for t, y in zip(sk, ys):
            _, _, rel = errs(y, ref)
            assert rel < 4e-3, gemm.mxfp8_tactic_name(t)


@pytest.mark.parametrize("m,n,k", [(64, 12288, 2048), (640, 2048, 4096), (2048, 1024, 2048)])
def test_vs_flashinfer_mm_mxfp8(m, n, k):
    """Same operands through flashinfer.mm_mxfp8 (cute-dsl = the vLLM recipe path)."""
    import flashinfer

    x = act(m, k, seed=9)
    w = weight_ref(n, k, seed=10)
    a, a_sf = flashinfer.mxfp8_quantize(x, is_sf_swizzled_layout=True, backend="cute-dsl")
    b, b_sf = flashinfer.mxfp8_quantize(w, is_sf_swizzled_layout=True, backend="cute-dsl")
    y_fi = flashinfer.mm_mxfp8(a, b.t(), a_sf, b_sf, out_dtype=torch.bfloat16, backend="cute-dsl")
    wq, wsf = q36k_prepare(w)
    xq, xsf = q36k_quant(x, n)
    y = mx_gemm(xq, xsf, wq, wsf, m, n, k)
    ref = gemm_ref(x, w)
    _, _, rel_q = errs(y, ref)
    _, _, rel_f = errs(y_fi, ref)
    mx, mean, rel = errs(y, y_fi.float())
    print(f"\nvs mm_mxfp8(cute-dsl) m={m} n={n} k={k}: max {mx:.3e} mean {mean:.3e} relL2 {rel:.2e}; "
          f"relL2 to fp32 ref q36k {rel_q:.2e} flashinfer {rel_f:.2e}")
    assert rel < 5e-3


def test_mxfp8_graph_capture():
    m, n, k = 320, 12288, 2048
    x = act(m, k, seed=4)
    w = weight_ref(n, k, seed=4)
    wq, wsf = q36k_prepare(w)
    xq = torch.empty(m, k, dtype=torch.uint8, device=DEV)
    xsf = torch.empty(gemm.mxfp8_act_sf_bytes(m, n, k), dtype=torch.uint8, device=DEV)
    y = torch.empty(m, n, dtype=torch.bfloat16, device=DEV)
    wsb = gemm.mxfp8_workspace_bytes(m, n, k)
    ws = torch.empty(max(wsb, 1), dtype=torch.uint8, device=DEV)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            sh = s.cuda_stream
            gemm.quant_mxfp8(ptr(xq), ptr(xsf), ptr(x), k, m, n, k, sh)
            gemm.mxfp8(ptr(y), ptr(xq), ptr(xsf), ptr(wq), ptr(wsf), m, n, k, ptr(ws), wsb, sh)
    x.copy_(act(m, k, seed=40))
    g.replay()
    torch.cuda.synchronize()
    _, _, rel = errs(y, gemm_ref(x, w))
    assert rel < 4e-3


def bf16_ulp(v):
    """Spacing of bf16 numbers at |v| (fp64 tensor)."""
    e = torch.floor(torch.log2(v.abs().clamp(min=2.0**-126)))
    return torch.exp2(e - 7)


def rounding_tol(ref, absref, ulps=1):
    """ulps bf16 ulps of the exact value plus a bound of fp32 summation error (sqrt(K)-like, generous)."""
    return bf16_ulp(ref) * ulps * 1.001 + 4e-6 * absref


def check_rounded(y, ref, absref, what):
    """y = bf16 of an fp32 sum of the exact products: within one bf16 ulp of the fp64 value (+ fp32 summation
    slack) and its correct rounding almost everywhere (all but 0.5% of the elements, or one; a split-K tactic's other
    fp32 summation order can flip a near-tie of a 64-element output)."""
    d = (y.double() - ref).abs()
    assert torch.isfinite(y).all(), what
    assert (d <= rounding_tol(ref, absref)).all(), (what, (d / bf16_ulp(ref)).max().item())
    bad = (y != ref.to(torch.bfloat16)).sum().item()
    assert bad <= max(1, 0.005 * y.numel()), (what, bad, y.numel())
    same = 1 - bad / y.numel()
    return same


# ------------------------------------------------------------------------------------------------
# BF16 GEMM


# Engine shapes (lm_head, router, in_proj_ba, mtp.fc) and others (n not a multiple of 8, small k).
BF16_SHAPES = [(248320, 2048), (256, 2048), (64, 2048), (2048, 4096), (40, 2048), (1000, 520)]


def bf16_case(m, n, k, seed):
    """x [m, k] inside a wider buffer (row stride k + 64), w [n, k], y [m, n] inside a wider buffer filled with 7."""
    xs = act(m, k + 64, seed=seed) * 0.1
    x = xs[:, 32:32 + k]
    w = weight_ref(n, k, seed=n + 1)
    ldy = (n + 15) // 8 * 8
    y = torch.full((m, ldy), 7.0, dtype=torch.bfloat16, device=DEV)
    return x, xs.stride(0), w, y, ldy


@pytest.mark.parametrize("n,k", BF16_SHAPES)
@pytest.mark.parametrize("m", [1, 5, 33, 129, 640, 1300])
def test_bf16_gemm(m, n, k):
    """gemm.bf16 (the dispatched tactic) with strided input and output vs torch: bf16 rounding of an fp32-accumulated
    product (relative L2 error < 4e-3); the output padding is untouched."""
    x, ldx, w, y, ldy = bf16_case(m, n, k, m + n)
    gemm.bf16(ptr(y), ldy, ptr(x), ldx, ptr(w), m, n, k, stream())
    mx, mean, rel = errs(y[:, :n], x.float() @ w.float().t())
    name = gemm.bf16_tactic_name(gemm.bf16_default_tactic(m, n, k))
    print(f"\nbf16 gemm m={m} n={n} k={k} ({name}): max {mx:.3e} relL2 {rel:.2e}")
    assert rel < 4e-3
    assert (y[:, n:] == 7.0).all()


@pytest.mark.parametrize("m,n,k", [(1, 64, 2048), (77, 2048, 4096), (300, 256, 2048), (1000, 520, 1024),
                                   (2, 2056, 512)])
def test_bf16_every_tactic(m, n, k):
    """Every tactic, strided input and output: within one bf16 ulp of the fp64 product (+ fp32 summation slack),
    correctly rounded almost everywhere, padding untouched; launched with and without PDL, same bits."""
    x, ldx, w, y, ldy = bf16_case(m, n, k, m + n + k)
    ref, absref = x.double() @ w.double().t(), x.double().abs() @ w.double().abs().t()
    tactics = gemm.bf16_tactics(m, n, k)
    assert len(tactics) > 0
    for t in tactics:
        name = gemm.bf16_tactic_name(t)
        y.fill_(7.0)
        set_pdl(True)
        gemm.bf16_with_tactic(t, ptr(y), ldy, ptr(x), ldx, ptr(w), m, n, k, stream())
        y1 = y.clone()
        set_pdl(False)
        try:
            gemm.bf16_with_tactic(t, ptr(y), ldy, ptr(x), ldx, ptr(w), m, n, k, stream())
        finally:
            set_pdl(True)
        same = check_rounded(y[:, :n], ref, absref, (name, m, n, k))
        assert (y[:, n:] == 7.0).all(), name
        assert torch.equal(y, y1), name
        print(f"\nbf16 {name} m={m} n={n} k={k}: correctly rounded {same:.5f}")


def test_bf16_graph_capture():
    """gemm.bf16 calls captured in a CUDA graph (no loads or allocations during capture) replay to the eager bits."""
    gemm.init()  # loads the kernels (before any capture)
    shapes = [(129, 248320, 2048), (900, 256, 2048), (40, 64, 2048), (3000, 2048, 4096)]
    cases = [bf16_case(m, n, k, m) for m, n, k in shapes]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            for (m, n, k), (x, ldx, w, y, ldy) in zip(shapes, cases):
                gemm.bf16(ptr(y), ldy, ptr(x), ldx, ptr(w), m, n, k, s.cuda_stream)
    for (m, n, k), (x, ldx, w, y, ldy) in zip(shapes, cases):
        x.copy_(act(m, k, seed=m + 1) * 0.1)
        y.fill_(7.0)
    g.replay()
    torch.cuda.synchronize()
    for (m, n, k), (x, ldx, w, y, ldy) in zip(shapes, cases):
        y2 = torch.full_like(y, 7.0)
        gemm.bf16(ptr(y2), ldy, ptr(x), ldx, ptr(w), m, n, k, stream())
        torch.cuda.synchronize()
        assert torch.equal(y, y2), (m, n, k)


def test_bf16_limits():
    x = torch.zeros(64, 2112, dtype=torch.bfloat16, device=DEV)
    w = torch.zeros(256, 2048, dtype=torch.bfloat16, device=DEV)
    y = torch.empty(64, 264, dtype=torch.bfloat16, device=DEV)
    good = (ptr(y), 256, ptr(x), 2048, ptr(w), 64, 256, 2048)
    gemm.bf16(*good, stream())
    bad = [
        (ptr(y), 256, ptr(x), 2044, ptr(w), 64, 256, 2048),  # ldx < k
        (ptr(y), 256, ptr(x), 2052, ptr(w), 64, 256, 2048),  # ldx % 8
        (ptr(y), 260, ptr(x), 2048, ptr(w), 64, 256, 2048),  # ldy % 8
        (ptr(y), 248, ptr(x), 2048, ptr(w), 64, 256, 2048),  # ldy < n
        (ptr(y), 256, ptr(x), 2048, ptr(w), 64, 256, 2044),  # k % 8
        (ptr(y), 256, ptr(x[:, 4:]), 2112, ptr(w), 64, 256, 2048),  # x not 16-byte aligned
        (None, 256, ptr(x), 2048, ptr(w), 64, 256, 2048),  # null y
    ]
    for a in bad:
        with pytest.raises(InvalidArgError):
            gemm.bf16(*a, stream())
    gemm.bf16(ptr(y), 256, ptr(x), 2048, ptr(w), 0, 256, 2048, stream())  # m = 0: no-op
    with pytest.raises(InvalidArgError):
        gemm.bf16_with_tactic(len(gemm.bf16_tactics(64, 256, 2048)), *good, stream())
    assert gemm.bf16_tactic_name(-1) is None


@pytest.mark.parametrize("pdl", [0, 1])
@pytest.mark.parametrize("n,k", [(64, 2048), (128, 2048), (2048, 4096), (256, 512)])
@pytest.mark.parametrize("m", [1, 6, 12, 18, 24, 30, 40, 64])
def test_bf16_skinny(m, n, k, pdl):
    """Small-M BF16 GEMM (in_proj_ba: n 64, k 2048) with strided input and output: within one bf16 ulp of the fp64
    product (+ fp32 summation slack), correctly rounded almost everywhere, bitwise reproducible, and within two ulps
    of gemm.bf16's."""
    xs = act(m, k + 64, seed=m + n + 1) * 0.1  # row stride k + 64 (xn rows inside a wider buffer)
    x = xs[:, 32:32 + k]
    w = weight_ref(n, k, seed=n + 3)
    ldy = n + 64
    y = torch.full((m, ldy), 7.0, dtype=torch.bfloat16, device=DEV)
    gemm.bf16_skinny(ptr(y), ldy, ptr(x), xs.stride(0), ptr(w), m, n, k, bool(pdl), stream())
    ref, absref = x.double() @ w.double().t(), x.double().abs() @ w.double().abs().t()
    same = check_rounded(y[:, :n], ref, absref, (m, n, k))
    assert (y[:, n:] == 7.0).all()
    y2 = torch.empty_like(y)
    gemm.bf16_skinny(ptr(y2), ldy, ptr(x), xs.stride(0), ptr(w), m, n, k, not pdl, stream())
    assert torch.equal(y[:, :n], y2[:, :n])
    yc = torch.empty(m, n, dtype=torch.bfloat16, device=DEV)
    gemm.bf16(ptr(yc), n, ptr(x), xs.stride(0), ptr(w), m, n, k, stream())
    assert ((y[:, :n].double() - yc.double()).abs() <= rounding_tol(ref, absref, ulps=2)).all()
    print(f"\nbf16 skinny m={m} n={n} k={k}: correctly rounded {same:.5f}, "
          f"equal to gemm.bf16 {(y[:, :n] == yc).float().mean().item():.5f}")


def test_bf16_skinny_limits():
    x = torch.zeros(65, 2048, dtype=torch.bfloat16, device=DEV)
    w = torch.zeros(64, 2048, dtype=torch.bfloat16, device=DEV)
    y = torch.empty(65, 64, dtype=torch.bfloat16, device=DEV)
    with pytest.raises(InvalidArgError):
        gemm.bf16_skinny(ptr(y), 64, ptr(x), 2048, ptr(w), 65, 64, 2048, True, stream())
    with pytest.raises(InvalidArgError):
        gemm.bf16_skinny(ptr(y), 64, ptr(x), 2048, ptr(w), 8, 48, 2048, True, stream())


@pytest.mark.parametrize("pdl", [0, 1])
def test_bf16_skinny_graph_chain(pdl):
    """Captured producer -> skinny -> consumer chain (add+RMSNorm writes x, the GEMM reads it, a second GEMM reads
    the first's output), replayed with new inputs: the pre-wait weight copy never reads data of the step."""
    m, n, k = 24, 64, 2048
    w1 = weight_ref(n, k, seed=91)
    w2 = weight_ref(256, n, seed=92)
    r = act(m, k, seed=93)
    x = torch.empty(m, k, dtype=torch.bfloat16, device=DEV)
    nw = (torch.randn(k, device=DEV) * 0.1).bfloat16()
    xq = torch.empty(m, k, dtype=torch.uint8, device=DEV)
    xsf = torch.zeros(gemm.mxfp8_act_sf_max_bytes(m, k), dtype=torch.uint8, device=DEV)
    y1 = torch.empty(m, n, dtype=torch.bfloat16, device=DEV)
    y2 = torch.empty(m, 256, dtype=torch.bfloat16, device=DEV)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            sh = s.cuda_stream
            gemm.add_rmsnorm_quant_mxfp8(xq=ptr(xq), xsf=ptr(xsf), y=ptr(x), residual=None, x=ptr(r), w=ptr(nw), m=m,
                                         n=1024, k=k, eps=1e-6, stream=sh)
            gemm.bf16_skinny(ptr(y1), n, ptr(x), k, ptr(w1), m, n, k, bool(pdl), sh)
            gemm.bf16_skinny(ptr(y2), 256, ptr(y1), n, ptr(w2), m, 256, n, bool(pdl), sh)
    for rep in range(3):
        r.copy_(act(m, k, seed=100 + rep))
        g.replay()
        torch.cuda.synchronize()
        xe = torch.empty_like(x)
        gemm.add_rmsnorm_quant_mxfp8(ptr(xq), ptr(xsf), ptr(xe), None, ptr(r), ptr(nw), m, 1024, k, 1e-6, stream())
        e1 = torch.empty_like(y1)
        gemm.bf16_skinny(ptr(e1), n, ptr(xe), k, ptr(w1), m, n, k, False, stream())
        e2 = torch.empty_like(y2)
        gemm.bf16_skinny(ptr(e2), 256, ptr(e1), n, ptr(w2), m, 256, n, False, stream())
        torch.cuda.synchronize()
        assert torch.equal(x, xe) and torch.equal(y1, e1) and torch.equal(y2, e2), rep
    del g


# ------------------------------------------------------------------------------------------------
# fused producers

@pytest.mark.parametrize("with_residual", [True, False])
@pytest.mark.parametrize("n", [1024, 12288])
@pytest.mark.parametrize("m", [1, 64, 300, 2048, 4099])
def test_add_rmsnorm_quant(m, n, with_residual):
    k, eps = 2048, 1e-6
    x = act(m, k, seed=m)
    r = act(m, k, seed=m + 1) if with_residual else None
    w = (torch.randn(k, device=DEV) * 0.1).to(torch.bfloat16)
    r_in = r.clone() if with_residual else None
    y = torch.empty(m, k, dtype=torch.bfloat16, device=DEV)
    xq = torch.empty(m, k, dtype=torch.uint8, device=DEV)
    xsf = torch.empty(gemm.mxfp8_act_sf_bytes(m, n, k), dtype=torch.uint8, device=DEV)
    gemm.add_rmsnorm_quant_mxfp8(ptr(xq), ptr(xsf), ptr(y), ptr(r_in), ptr(x), ptr(w), m, n, k, eps, stream())
    s = x.float() + (r.float() if with_residual else 0)
    if with_residual:
        assert torch.equal(r_in, s.to(torch.bfloat16))
    rstd = torch.rsqrt(s.pow(2).sum(-1, keepdim=True) / k + eps)
    y_ref = ((s * rstd) * (w.float() + 1.0)).to(torch.bfloat16)
    mis = (y != y_ref).float().mean().item()
    ulp = ((y.float() - y_ref.float()).abs() / y_ref.float().abs().clamp(min=1e-30)).max().item()
    # quantization is exactly gemm.quant_mxfp8 of the kernel's own y
    q2, s2 = q36k_quant(y, n)
    print(f"\nadd+rmsnorm+quant m={m} n={n} res={with_residual}: y mismatch vs torch {mis:.2e} (max rel {ulp:.1e})")
    assert torch.equal(xq, q2) and torch.equal(xsf, s2)
    assert mis < 1e-3 and ulp <= 2 ** -7  # at most 1 bf16 ulp on rare rows (fp32 summation order)


@pytest.mark.parametrize("k,m", [(2048, 1), (2048, 5), (2048, 300), (2048, 2048), (2048, 4099), (256, 3), (768, 7),
                                 (2304, 2), (4096, 9), (8192, 2)])
def test_rmsnorm_quant_matches_misc(m, k):
    """Without a residual (the MTP fc output norm), y and its MXFP8 are bitwise misc.rmsnorm + quant: the same
    fp32 summation order (one-row and ring kernels; k with 1, 3, 9, 16 and 32 warps)."""
    n, eps = 9216, 1e-6
    x = act(m, k, seed=k + m) * 3.0
    w = (torch.randn(k, device=DEV) * 0.1).to(torch.bfloat16)
    y = torch.empty(m, k, dtype=torch.bfloat16, device=DEV)
    xq = torch.empty(m, k, dtype=torch.uint8, device=DEV)
    xsf = torch.empty(gemm.mxfp8_act_sf_bytes(m, n, k), dtype=torch.uint8, device=DEV)
    gemm.add_rmsnorm_quant_mxfp8(ptr(xq), ptr(xsf), ptr(y), None, ptr(x), ptr(w), m, n, k, eps, stream())
    y2 = torch.empty_like(y)
    misc.rmsnorm(ptr(y2), k, ptr(x), k, ptr(w), m, k, eps, stream())
    q2, s2 = q36k_quant(y2, n)
    assert torch.equal(y, y2)
    assert torch.equal(xq, q2) and torch.equal(xsf, s2)


@pytest.mark.parametrize("n", [2048])
@pytest.mark.parametrize("m", [1, 64, 640, 4096])
def test_silu_mul_quant(m, n):
    k = 512
    gu = act(m, 2 * k, seed=m) * 0.3
    xq = torch.empty(m, k, dtype=torch.uint8, device=DEV)
    xsf = torch.empty(gemm.mxfp8_act_sf_bytes(m, n, k), dtype=torch.uint8, device=DEV)
    gemm.silu_mul_quant_mxfp8(ptr(xq), ptr(xsf), ptr(gu), 2 * k, m, n, k, stream())
    g, u = gu[:, :k].float(), gu[:, k:].float()
    a = ((g / (1.0 + torch.exp(-g))).to(torch.bfloat16).float() * u).to(torch.bfloat16)
    q2, s2 = q36k_quant(a, n)
    qmis = (xq != q2).float().mean().item()
    smis = (xsf != s2).float().mean().item()
    print(f"\nsilu*mul+quant m={m}: byte mismatch vs quant(torch silu*mul) q {qmis:.2e} sf {smis:.2e}")
    assert qmis < 1e-3 and smis < 1e-3  # expf vs torch.exp last-bit differences only


@pytest.mark.parametrize("m", [1, 7, 64, 383, 640, 2048])
def test_attn_gate_quant(m):
    """= attn.gate followed by gemm.quant_mxfp8 for o_proj (n=2048, k=4096)."""
    n, k, ld = 2048, 4096, 9216
    o = act(m, k, seed=m)
    qkv = act(m, ld, seed=m + 3)
    xq = torch.empty(m, k, dtype=torch.uint8, device=DEV)
    xsf = torch.empty(gemm.mxfp8_act_sf_bytes(m, n, k), dtype=torch.uint8, device=DEV)
    gemm.attn_gate_quant_mxfp8(ptr(xq), ptr(xsf), ptr(o), ptr(qkv), ld, m, n, k, stream())
    gated = o.clone()
    attn.gate(ptr(gated), ptr(qkv), m, stream())
    q2, s2 = q36k_quant(gated, n)
    assert torch.equal(xq, q2) and torch.equal(xsf, s2)


# ------------------------------------------------------------------------------------------------
# startup autotuning


def gemm_autotune(shapes, cache_dir, flags=0):
    """shapes: (n, k, max_m) or (n, k, max_m, max_ctas) tuples (max_ctas 0 = any grid)."""
    ts = [gemm.Mxfp8TuneShape(*s, *(0,) * (4 - len(s))) for s in shapes]
    return gemm.mxfp8_autotune(ts, None if cache_dir is None else str(cache_dir), flags)


def tune_grid(max_m):
    ms = [1, 4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480,
          512, 576, 640, 704, 768, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 4096, 6144, 8192, 12288, 16384, 24576,
          32768]
    return [m for m in ms if m < max_m] + [max_m]


@pytest.fixture
def tuned_reset():
    yield
    gemm.mxfp8_autotune_reset()


def test_autotune_cache_and_install(tmp_path, tuned_reset):
    """Cold run measures every grid point and writes the cache; a second run measures nothing; the
    installed picks drive gemm.mxfp8 (correct results) and the quantizer's scale layout."""
    shapes = [(2048, 512, 400), (1024, 2048, 300)]
    points = sum(len(tune_grid(mm)) for _, _, mm in shapes)
    rep = gemm_autotune(shapes, tmp_path)
    print(f"\ncold: {rep.points} points, {rep.measured} measured, {rep.changed} changed, {rep.seconds:.2f} s, "
          f"grid sum shipped {rep.sum_us_shipped:.1f} us -> tuned {rep.sum_us_tuned:.1f} us")
    assert rep.points == points and rep.measured == points
    assert rep.sum_us_tuned <= rep.sum_us_shipped * 1.03
    files = list(tmp_path.glob("q36k-gemm-*.txt"))
    assert len(files) == 1
    lines = files[0].read_text().splitlines()
    assert lines[0].startswith("key gemm v") and "sms=" in lines[0]
    assert len(lines) == 1 + points
    picks = {(n, k, m): gemm.mxfp8_default_tactic(m, n, k) for n, k, mm in shapes for m in tune_grid(mm)}
    for line in lines[1:]:
        _, n, k, m, name, us, us_shipped = line.split()
        assert gemm.mxfp8_tactic_name(picks[(int(n), int(k), int(m))]) == name
        assert float(us) <= float(us_shipped) or float(us_shipped) == 0
    gemm.mxfp8_autotune_reset()
    rep2 = gemm_autotune(shapes, tmp_path)
    print(f"cached: {rep2.points} points, {rep2.measured} measured, {rep2.seconds:.3f} s")
    assert rep2.points == points and rep2.measured == 0 and rep2.seconds < 1.0
    assert rep2.changed == rep.changed
    for n, k, mm in shapes:
        grid = tune_grid(mm)
        for m in grid:
            assert gemm.mxfp8_default_tactic(m, n, k) == picks[(n, k, m)]
        # Bucket semantics (pick of the first grid M >= m), scale layout = the pick's layout, results.
        for m in [1, 2, 5, 33, 129, 257, 299, 300, mm]:
            if m > mm:
                continue
            g = next(x for x in grid if x >= m)
            tac = gemm.mxfp8_default_tactic(m, n, k)
            if tac != picks[(n, k, g)]:  # the grid pick may be invalid at this m (then: shipped table)
                print(f"  m={m} n={n} k={k}: grid pick invalid here, fallback {gemm.mxfp8_tactic_name(tac)}")
            assert gemm.mxfp8_act_sf_layout(m, n, k) == gemm.mxfp8_tactic_act_sf_layout(tac)
            assert gemm.mxfp8_act_sf_bytes(m, n, k) <= gemm.mxfp8_act_sf_max_bytes(mm, k)
            x = act(m, k, seed=m + 3)
            w = weight_ref(n, k, seed=n + 1)
            wq, wsf = q36k_prepare(w)
            xq, xsf = q36k_quant(x, n)
            y = mx_gemm(xq, xsf, wq, wsf, m, n, k)
            _, _, rel = errs(y, gemm_ref(x, w))
            assert rel < 4e-3, (m, n, k, rel)
    # Above max_m the shipped table still decides.
    gemm.mxfp8_autotune_reset()
    shipped = gemm.mxfp8_default_tactic(4096, 2048, 512)
    gemm_autotune(shapes, tmp_path)
    assert gemm.mxfp8_default_tactic(4096, 2048, 512) == shipped


def test_autotune_refresh_without_cache(tmp_path, tuned_reset):
    shapes = [(2048, 512, 16)]
    rep = gemm_autotune(shapes, None)
    assert rep.measured == rep.points == len(tune_grid(16))
    assert not list(tmp_path.iterdir())
    gemm_autotune(shapes, tmp_path)
    rep2 = gemm_autotune(shapes, tmp_path, flags=tune.TUNE_REFRESH)
    assert rep2.measured == rep2.points


def test_autotune_skinny_first_small_m(tuned_reset):
    """Grid points M <= 8 pick among the skinny tactics where one is valid (qkv: s2 and, on sm_103a, s1; qkvz: s2
    where its 192 CTAs fit the SMs, else the sm_103a s1 form), above any family."""
    shapes = [(12288, 2048, 16), (9216, 2048, 16)]
    gemm_autotune(shapes, None)
    for n, k, _ in shapes:
        for m in (1, 4, 6, 8):
            name = gemm.mxfp8_tactic_name(gemm.mxfp8_default_tactic(m, n, k))
            assert name.startswith("skinny_mxfp8_") == skinny_grid_fits(n, m), (m, n, k, name)


def test_autotune_cta_cap(tmp_path, tuned_reset):
    """max_ctas: the capped points are cached apart from the unconstrained ones (same file, extra "cap ctas"
    fields) with picks within the cap (smallest grid otherwise); a capped rerun measures nothing; the picks compute
    the same GEMM."""
    cap = 32
    gemm_autotune([(2048, 512, 16)], tmp_path)
    shapes = [(2048, 512, 400, cap), (1024, 2048, 300, cap)]
    rep = gemm_autotune(shapes, tmp_path)
    points = sum(len(tune_grid(s[2])) for s in shapes)
    assert rep.points == rep.measured == points
    lines = next(tmp_path.glob("q36k-gemm-*.txt")).read_text().splitlines()[1:]
    plain = [ln.split() for ln in lines if len(ln.split()) == 7]
    capped = [ln.split() for ln in lines if len(ln.split()) == 9]
    assert len(plain) == len(tune_grid(16)) and len(capped) == points
    picks = {}
    for _, n, k, m, name, _, _, c, ctas in capped:
        assert int(c) == cap and int(ctas) > 0
        if int(m) <= 64:  # the CuTe 128x64 / skinny tiles stay within 32 CTAs here
            assert int(ctas) <= cap, (n, k, m, name, ctas)
        tac = gemm.mxfp8_default_tactic(int(m), int(n), int(k))
        assert gemm.mxfp8_tactic_name(tac) == name
        picks[(int(n), int(k), int(m))] = name
    print("\n" + "\n".join(f"  {key}: {v}" for key, v in sorted(picks.items())))
    gemm.mxfp8_autotune_reset()
    rep2 = gemm_autotune(shapes, tmp_path)
    assert rep2.measured == 0 and rep2.points == points
    for n, k, mm, _ in shapes:
        for m in [1, 33, 129, mm]:
            x = act(m, k, seed=m + 5)
            w = weight_ref(n, k, seed=n + 2)
            wq, wsf = q36k_prepare(w)
            xq, xsf = q36k_quant(x, n)
            y = mx_gemm(xq, xsf, wq, wsf, m, n, k)
            _, _, rel = errs(y, gemm_ref(x, w))
            assert rel < 4e-3, (m, n, k, rel)


# ------------------------------------------------------------------------------------------------
# NVFP4 draft lm_head (gemm.nvfp4_head)

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def nvfp4_ref(w):
    """Torch NVFP4 quantization as the prepare kernel: row scale = amax / 2688 (1 for a zero row), e4m3 block scale
    (16 elements) = RN(bmax / 6 / row scale), e2m1 = RN-even of w / (block scale * row scale), saturating.
    Returns codes uint8 [n, k] (sign in bit 3), block scales e4m3 [n, k / 16], row scales fp32 [n]."""
    n, k = w.shape
    f = w.float()
    amax = f.abs().amax(1)
    # Tensor divisors: torch divides by a python scalar as a multiplication by its reciprocal.
    rs = torch.where(amax > 0, amax / torch.full_like(amax, 6.0 * 448.0), torch.ones_like(amax))
    blk = f.view(n, k // 16, 16)
    bmax = blk.abs().amax(2)
    sc = (bmax / torch.full_like(bmax, 6.0) / rs[:, None]).to(torch.float8_e4m3fn)
    sd = sc.float()
    inv = torch.where(sd > 0, torch.ones_like(sd) / (sd * rs[:, None]), torch.zeros_like(sd))
    v = blk * inv[..., None]
    a = v.abs()
    code = torch.zeros_like(a, dtype=torch.uint8)
    for lim, c, le in [(0.25, 1, False), (0.75, 2, True), (1.25, 3, False), (1.75, 4, True), (2.5, 5, False),
                       (3.5, 6, True), (5.0, 7, False)]:
        code += ((a >= lim) if le else (a > lim)).to(torch.uint8)
    code = torch.where((v < 0) & (code > 0), code | 8, code)
    return code.view(n, k), sc, rs


def nvfp4_pack(code, sc):
    """Kernel order of nvfp4_ref's output: (wq, wsf) as the prepare kernel writes them."""
    n, k = code.shape
    kc = k // 64
    # code[rb*16 + hi*8 + g, c*64 + s*16 + khi*8 + 2t + e] -> wq[rb, c, g*4 + t, s, khi*2 + hi] nibble e
    c6 = code.view(n // 16, 2, 8, kc, 4, 2, 4, 2).to(torch.int32)  # rb hi g c s khi t e
    byte = c6[..., 0] | (c6[..., 1] << 4)  # rb hi g c s khi t
    wq = byte.permute(0, 3, 2, 6, 4, 5, 1).reshape(-1).to(torch.uint8)  # rb c g t s khi hi
    s8 = sc.view(torch.uint8).view(n // 16, 2, 8, kc, 4)  # rb hi g c s
    wsf = s8.permute(0, 3, 2, 4, 1).reshape(-1)  # rb c g s hi
    return wq, wsf


def nvfp4_unpack(wq, wsf, n, k):
    """Inverse of nvfp4_pack: (codes [n, k], e4m3 block scales [n, k / 16]) of kernel-order buffers."""
    kc = k // 64
    b = wq.view(n // 16, kc, 8, 4, 4, 2, 2).to(torch.int32)  # rb c g t s khi hi
    e = torch.stack([b & 15, b >> 4], -1)  # rb c g t s khi hi e
    code = e.permute(0, 6, 2, 1, 4, 5, 3, 7).reshape(n, k).to(torch.uint8)  # rb hi g c s khi t e
    sc = wsf.view(n // 16, kc, 8, 4, 2).permute(0, 4, 2, 1, 3).reshape(n, k // 16)  # rb hi g c s
    return code, sc.contiguous().view(torch.float8_e4m3fn)


def nvfp4_dequant(code, sc, rs):
    lut = torch.tensor(E2M1 + [-v for v in E2M1], dtype=torch.float64, device=code.device)
    n, k = code.shape
    v = lut[code.long()].view(n, k // 16, 16) * sc.double()[..., None] * rs.double()[:, None, None]
    return v.view(n, k)


def nvfp4_prepare(w, splits=1):
    n, k = w.shape
    wq = torch.empty(gemm.nvfp4_head_weight_bytes(n, k), dtype=torch.uint8, device=DEV)
    wsf = torch.empty(gemm.nvfp4_head_sf_bytes(n, k), dtype=torch.uint8, device=DEV)
    rs = torch.empty(n, dtype=torch.float32, device=DEV)
    step = n // splits
    for b in range(0, n, step):
        gemm.prepare_nvfp4_head_rows(ptr(wq), ptr(wsf), ptr(rs), ptr(w[b:b + step]), n, k, b, min(step, n - b),
                                     stream())
    return wq, wsf, rs


def special_weight(n, k, seed):
    w = weight_ref(n, k, seed).float()
    w[0] = 0.0  # zero row
    w[1] = 0.0
    w[1, 5] = -3.0  # one non-zero element
    w[2] *= 1e-6  # tiny row
    w[3, :16] = 0.0  # zero block in a normal row
    w[4, 16:32] = torch.linspace(-1, 1, 16, device=DEV)  # exact ties after scaling
    w[5, ::33] *= 50.0  # outliers: small blocks far below the row amax
    return w.to(torch.bfloat16)


@pytest.mark.parametrize("n,k,splits", [(256, 2048, 2), (4096, 512, 1), (LM_HEAD[0], LM_HEAD[1], 2)])
def test_nvfp4_head_prepare_exact(n, k, splits):
    """Prepared bytes equal the torch reference quantization in kernel order (also when prepared in row blocks)."""
    w = special_weight(n, k, seed=n + k)
    wq, wsf, rs = nvfp4_prepare(w, splits)
    code, sc, rs_ref = nvfp4_ref(w)
    wq_ref, wsf_ref = nvfp4_pack(code, sc)
    torch.cuda.synchronize()
    assert torch.equal(rs, rs_ref)
    assert torch.equal(wsf, wsf_ref)
    assert torch.equal(wq, wq_ref)
    code_u, sc_u = nvfp4_unpack(wq, wsf, n, k)
    assert torch.equal(code_u, code) and torch.equal(sc_u.view(torch.uint8), sc.view(torch.uint8))
    deq = nvfp4_dequant(code, sc, rs_ref)
    rel = ((deq - w.double()).norm() / w.double().norm()).item()
    print(f"\nnvfp4 prepare n={n} k={k}: weight relL2 {rel:.3e}")
    assert rel < 0.12


def nvfp4_head(y, ldy, x, ldx, wq, wsf, rs, m, n, k, st=None):
    gemm.nvfp4_head(ptr(y), ldy, ptr(x), ldx, ptr(wq), ptr(wsf), ptr(rs), m, n, k, st if st is not None else stream())


@pytest.fixture(scope="module")
def head4():
    n, k = LM_HEAD
    w = special_weight(n, k, seed=23)
    wq, wsf, rs = nvfp4_prepare(w)
    code, sc = nvfp4_unpack(wq, wsf, n, k)
    return w, wq, wsf, rs, (code, sc, rs)


def nvfp4_head_refs(x, w, ref4, rows=16384):
    """fp64 references in row chunks (the dequantized lm_head would be 4 GB): f16 activations x NVFP4 weights,
    the same with absolute values, and bf16 activations x the bf16 weights."""
    code, sc, rs = ref4
    xh, xd = x.half().double(), x.double()
    out = [[], [], []]
    for b in range(0, w.shape[0], rows):
        deq = nvfp4_dequant(code[b:b + rows], sc[b:b + rows], rs[b:b + rows])
        out[0].append(xh @ deq.t())
        out[1].append(xh.abs() @ deq.abs().t())
        out[2].append(xd @ w[b:b + rows].double().t())
    return [torch.cat(o, 1) for o in out]


@pytest.mark.parametrize("m", [1, 2, 5, 8, 9, 13, 16, 17, 24, 25, 32])
def test_nvfp4_head_lm_head(m, head4):
    """Full lm_head shape, strided input / output: bf16 of the fp32 sum of the exact products (f16 activations x
    dequantized weights, times the row scale) within one bf16 ulp + summation slack, correctly rounded almost
    everywhere, bitwise reproducible; untouched columns beyond N and rows beyond M."""
    w, wq, wsf, rs, ref4 = head4
    n, k = LM_HEAD
    xs = act(m, k + 64, seed=m + 5)
    x = xs[:, 32:32 + k]
    ldy = n + 16
    y = torch.full((m + 1, ldy), 7.0, dtype=torch.bfloat16, device=DEV)
    nvfp4_head(y, ldy, x, xs.stride(0), wq, wsf, rs, m, n, k)
    ref, absref, exact = nvfp4_head_refs(x, w, ref4)
    d = (y[:m, :n].double() - ref).abs()
    tol = bf16_ulp(ref) * 1.001 + 2e-6 * absref
    assert torch.isfinite(y[:m, :n]).all()
    assert (d <= tol).all(), (d / bf16_ulp(ref)).max().item()
    same = (y[:m, :n] == ref.to(torch.bfloat16)).float().mean().item()
    assert same > 0.99, same
    assert (y[:m, n:] == 7.0).all() and (y[m] == 7.0).all()
    y2 = torch.empty_like(y)
    nvfp4_head(y2, ldy, x, xs.stride(0), wq, wsf, rs, m, n, k)
    assert torch.equal(y[:m, :n], y2[:m, :n])
    rel = ((y[:m, :n].double() - exact).norm() / exact.norm()).item()
    agree = (y[:m, :n].float().argmax(1) == exact.argmax(1)).float().mean().item()
    print(f"\nnvfp4 head m={m}: correctly rounded {same:.5f}; vs bf16 weights relL2 {rel:.3e}, argmax agree {agree:.2f}")


@pytest.mark.parametrize("n,k", [(16, 512), (4096 + 16, 1024), (3 * 4096, 1536)])
@pytest.mark.parametrize("m", [1, 7, 16, 32])
def test_nvfp4_head_shapes(m, n, k):
    """Other shapes: one row block (most warps idle), K splits 1 / 2 (by the row-block count), K = 1536."""
    w = special_weight(n, k, seed=m + n)
    wq, wsf, rs = nvfp4_prepare(w)
    deq = nvfp4_dequant(*nvfp4_unpack(wq, wsf, n, k), rs)
    x = act(m, k, seed=m + k)
    y = torch.empty(m, n, dtype=torch.bfloat16, device=DEV)
    nvfp4_head(y, n, x, k, wq, wsf, rs, m, n, k)
    xh = x.half().double()
    ref, absref = xh @ deq.t(), xh.abs() @ deq.abs().t()
    assert ((y.double() - ref).abs() <= bf16_ulp(ref) * 1.001 + 2e-6 * absref).all()


def test_nvfp4_head_saturation():
    """Activations beyond the f16 range saturate to +-65504 (finite logits)."""
    m, n, k = 2, 256, 512
    w = special_weight(n, k, seed=3)
    wq, wsf, rs = nvfp4_prepare(w)
    x = act(m, k, seed=4)
    x[0, 7] = 1e6
    x[1, 9] = -3e38
    y = torch.empty(m, n, dtype=torch.bfloat16, device=DEV)
    nvfp4_head(y, n, x, k, wq, wsf, rs, m, n, k)
    deq = nvfp4_dequant(*nvfp4_unpack(wq, wsf, n, k), rs)
    xh = x.float().clamp(-65504, 65504).half().double()
    ref, absref = xh @ deq.t(), xh.abs() @ deq.abs().t()
    assert torch.isfinite(y).all()
    assert ((y.double() - ref).abs() <= bf16_ulp(ref) * 1.001 + 2e-6 * absref).all()


def test_nvfp4_head_limits():
    w = torch.zeros(64, 512, dtype=torch.bfloat16, device=DEV)
    wq, wsf, rs = nvfp4_prepare(w)
    x = torch.zeros(33, 512, dtype=torch.bfloat16, device=DEV)
    y = torch.empty(33, 64, dtype=torch.bfloat16, device=DEV)
    with pytest.raises(InvalidArgError):  # M > 32
        nvfp4_head(y, 64, x, 512, wq, wsf, rs, 33, 64, 512)
    with pytest.raises(InvalidArgError):  # N % 16
        nvfp4_head(y, 64, x, 512, wq, wsf, rs, 4, 56, 512)
    with pytest.raises(InvalidArgError):  # K % 512
        nvfp4_head(y, 64, x, 512, wq, wsf, rs, 4, 64, 448)
    nvfp4_head(y, 64, x, 512, wq, wsf, rs, 0, 64, 512)  # M = 0: no-op
    with pytest.raises(InvalidArgError):
        gemm.prepare_nvfp4_head_rows(ptr(wq), ptr(wsf), ptr(rs), ptr(w), 64, 512, 48, 32, stream())


def test_nvfp4_head_graph_chain():
    """Captured producer -> nvfp4 head chain with PDL (add+RMSNorm writes x, the head reads it), replayed with new
    inputs: the pre-wait weight loads never read data of the step."""
    m, n, k = 16, LM_HEAD[0] // 8, 2048
    w = special_weight(n, k, seed=41)
    wq, wsf, rs = nvfp4_prepare(w)
    r = act(m, k, seed=42)
    x = torch.empty(m, k, dtype=torch.bfloat16, device=DEV)
    nw = (torch.randn(k, device=DEV) * 0.1).bfloat16()
    xq = torch.empty(m, k, dtype=torch.uint8, device=DEV)
    xsf = torch.zeros(gemm.mxfp8_act_sf_max_bytes(m, k), dtype=torch.uint8, device=DEV)
    y = torch.empty(m, n, dtype=torch.bfloat16, device=DEV)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            sh = s.cuda_stream
            gemm.add_rmsnorm_quant_mxfp8(xq=ptr(xq), xsf=ptr(xsf), y=ptr(x), residual=None, x=ptr(r), w=ptr(nw), m=m,
                                         n=1024, k=k, eps=1e-6, stream=sh)
            nvfp4_head(y, n, x, k, wq, wsf, rs, m, n, k, sh)
    for rep in range(3):
        r.copy_(act(m, k, seed=50 + rep))
        g.replay()
        torch.cuda.synchronize()
        xe = torch.empty_like(x)
        gemm.add_rmsnorm_quant_mxfp8(ptr(xq), ptr(xsf), ptr(xe), None, ptr(r), ptr(nw), m, 1024, k, 1e-6, stream())
        ye = torch.empty_like(y)
        nvfp4_head(ye, n, xe, k, wq, wsf, rs, m, n, k)
        torch.cuda.synchronize()
        assert torch.equal(x, xe) and torch.equal(y, ye), rep
    del g
