"""moe area: routing, routed-expert weight prep and the trtllm-gen MoE (MXFP8 and MXFP4 expert weights, MXFP8
activations) vs torch and FlashInfer.

Run on a GPU node: PYTHONPATH=<dir of _q36k.abi3.so> python3 -m pytest -q -s csrc/tests/test_moe.py
References:
  * torch: fp32 math on the dequantized operands (x quantized with the recipe MXFP8 quantizer; w13, w2 with
    the recipe MXFP8 quantizer or the MXFP4 reference below; SwiGLU output re-quantized to MXFP8 with the
    same ceil scale rule, like the FC1 epilogue of the trtllm-gen batched-GEMM pack 8ee50456), routing
    softmax->top8->renorm.
  * FlashInfer, fed with the same prepared weights: trtllm_fp8_block_scale_moe(MxFp8, shuffled MajorK,
    RenormalizeNaive) -- the vLLM recipe op -- for MXFP8 weights; trtllm_fp4_block_scale_moe with MXFP8
    hidden states (vLLM's TrtLlmMxfp4Experts pairing) for MXFP4 weights.
Uses random weights at the real shapes (E=256, top-8, H=2048, I=512); set Q36K_MOE_REAL=1 to use
layer 0 of the checkpoint (Q36_MODEL_DIR) instead.
"""
import json
import os

import pytest
import torch
import torch.nn.functional as F

from q36k import InvalidArgError, UnsupportedError, gemm, misc, moe, ptr, set_pdl, stream

DEV = "cuda"
E, TOPK, H, I = 256, 8, 2048, 512
MODEL_DIR = os.environ.get(
    "Q36_MODEL_DIR",
    "/home/scratch.yibaim_coreai_1/cache/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots/"
    "995ad96eacd98c81ed38be0c5b274b04031597b0",
)

MXFP8, MXFP4 = moe.Quant.Mxfp8, moe.Quant.Mxfp4
QNAME = {MXFP8: "mxfp8", MXFP4: "mxfp4"}
moe.init()

TS = [1, 5, 64, 128, 320, 640, 2048, 8192]
MAX_T = 32768


# ------------------------------------------------------------------------------------------------
# helpers


def quant_ref(x):
    """FlashInfer cute-dsl MXFP8 quantizer (the recipe's) in torch, on fp32 input -> (fp32 dequant). Scale: the
    E8M0 of amax / 448 rounded up (ceil); also the rule the FC1 epilogue of the batched-GEMM pack 8ee50456 uses
    when it re-quantizes the SwiGLU output."""
    xb = x.float().reshape(*x.shape[:-1], -1, 32)
    v = xb.abs().amax(-1) * torch.tensor(1.0 / 448.0, dtype=torch.float32)
    bits = v.view(torch.int32)
    e = (bits >> 23) & 255
    mant = bits & 0x7FFFFF
    bump = ((mant != 0) & ~((e == 0) & (mant <= 0x400000))).int()
    s = torch.where(v > 0, (e + bump).clamp(max=254), torch.zeros_like(e))
    inv = torch.where(s == 0, torch.zeros_like(v), torch.exp2(127.0 - s.float()))
    q = (xb * inv[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * torch.exp2(s.float() - 127.0)[..., None]).reshape(x.shape)


E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def ue8m0_ceil(v):
    """FlashInfer float_to_ue8m0_fast on fp32 v >= 0: biased exponent of v rounded up, clamped to 254."""
    bits = v.view(torch.int32)
    e = (bits >> 23) & 255
    mant = bits & 0x7FFFFF
    bump = ((mant != 0) & ~((e == 0) & (mant <= 0x400000))).int()
    return torch.where(v > 0, (e + bump).clamp(max=254), torch.zeros_like(e))


def e2m1_code(a):
    """|value| (fp32, already scaled) -> E2M1 magnitude code 0..7, round to nearest even, saturating."""
    c = torch.zeros_like(a, dtype=torch.int32)
    for thr, code, incl in ((0.25, 1, False), (0.75, 2, True), (1.25, 3, False), (1.75, 4, True), (2.5, 5, False),
                            (3.5, 6, True), (5.0, 7, False)):
        c = torch.where(a >= thr if incl else a > thr, code, c)  # ties go to the even code
    return c


def mxfp4_ref(w):
    """MXFP4 weight quantizer of moe/mxfp4_prep.cu in torch: per 32-block scale s_hi = ue8m0_ceil(amax / 6) or
    s_hi - 1, whichever has the smaller squared error (tie -> s_hi). Returns (codes int32 [..., K] with the sign
    in bit 3, scales int32 [..., K/32], dequantized fp32 [..., K])."""
    xb = w.float().reshape(*w.shape[:-1], -1, 32)
    s_hi = ue8m0_ceil(xb.abs().amax(-1) / 6.0)
    s_lo = torch.where(s_hi > 1, s_hi - 1, s_hi)
    mag = torch.tensor(E2M1_MAG, device=w.device)

    def q(s):
        inv = torch.where(s == 0, torch.zeros_like(s, dtype=torch.float32), torch.exp2(127.0 - s.float()))
        c = e2m1_code(xb.abs() * inv[..., None])
        d = mag[c] * torch.exp2(s.float() - 127.0)[..., None]
        d = torch.where(xb < 0, -d, d)
        return c | torch.where(xb < 0, 8, 0).int(), d, ((xb - d) ** 2).sum(-1)

    c_hi, d_hi, e_hi = q(s_hi)
    c_lo, d_lo, e_lo = q(s_lo)
    lo = e_lo < e_hi
    c = torch.where(lo[..., None], c_lo, c_hi).reshape(w.shape)
    d = torch.where(lo[..., None], d_lo, d_hi).reshape(w.shape)
    return c, torch.where(lo, s_lo, s_hi), d


def mxfp4_decode(packed, scales):
    """Packed e2m1 bytes [..., K/2] (low nibble first) + E8M0 bytes [..., K/32] -> fp32 [..., K]."""
    mag = torch.tensor(E2M1_MAG, device=packed.device)
    p = packed.int()
    c = torch.stack((p & 15, p >> 4), -1).reshape(*packed.shape[:-1], -1)
    v = torch.where(c >= 8, -mag[c & 7], mag[c & 7])
    s = torch.exp2(scales.float() - 127.0)
    return (v.reshape(*v.shape[:-1], -1, 32) * s[..., None]).reshape(v.shape)


def route_ref(logits, k=TOPK):
    p = torch.softmax(logits.float(), -1)
    order = torch.sort(-p, dim=-1, stable=True).indices[:, :k]  # ties -> lower expert id
    w = torch.gather(p, 1, order)
    return order.int(), w / w.sum(-1, keepdim=True)


def moe_ref(x, ids, wts, w13d, w2d):
    """x [T,H] bf16; w13d [E,2I,H] fp32 (HF row order gate|up); w2d [E,H,I] fp32."""
    xd = quant_ref(x)
    out = torch.zeros(x.shape[0], H, dtype=torch.float32, device=DEV)
    for e in torch.unique(ids).tolist():
        tok, slot = (ids == e).nonzero(as_tuple=True)
        h = xd[tok] @ w13d[e].t()
        a = F.silu(h[:, :I]) * h[:, I:]
        y = quant_ref(a) @ w2d[e].t()  # FC1 epilogue requant rule (ceil scale)
        out.index_add_(0, tok, y * wts[tok, slot][:, None].float())
    return out


def load_weights():
    if os.environ.get("Q36K_MOE_REAL") == "1":
        from safetensors import safe_open

        idx = json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"]
        pre = "model.language_model.layers.0.mlp."
        out = {}
        for name in ("experts.gate_up_proj", "experts.down_proj", "gate.weight"):
            with safe_open(os.path.join(MODEL_DIR, idx[pre + name]), "pt", device="cuda") as f:
                out[name] = f.get_tensor(pre + name)
        return out["experts.gate_up_proj"], out["experts.down_proj"], out["gate.weight"]
    g = torch.Generator(device=DEV).manual_seed(0)
    gate_up = (torch.randn(E, 2 * I, H, generator=g, device=DEV) * 0.02).to(torch.bfloat16)
    down = (torch.randn(E, H, I, generator=g, device=DEV) * 0.02).to(torch.bfloat16)
    gate = (torch.randn(E, H, generator=g, device=DEV) * 0.02).to(torch.bfloat16)
    return gate_up, down, gate


_WEIGHTS = None


def shared_weights():
    global _WEIGHTS
    if _WEIGHTS is None:
        _WEIGHTS = load_weights()
    return _WEIGHTS


def weights_kw(w13, w13_sf, w2, w2_sf):
    """The expert-weight keyword arguments of moe.forward / moe.forward_with_tactic."""
    return dict(w13=ptr(w13), w13_sf=ptr(w13_sf), w2=ptr(w2), w2_sf=ptr(w2_sf))


def sizes(q, e):
    """(w13, w13_sf, w2, w2_sf) bytes of `e` experts of format `q`."""
    return (moe.w13_bytes(e, H, I, q), moe.w13_sf_bytes(e, H, I), moe.w2_bytes(e, H, I, q), moe.w2_sf_bytes(e, H, I))


def prepare(q, w13, w13_sf, w2, w2_sf, gate_up, down, e):
    moe.prepare_w13(w13=ptr(w13), w13_sf=ptr(w13_sf), gate_up=ptr(gate_up), num_experts=e, hidden=H, inter=I,
                    quant=q, stream=stream())
    moe.prepare_w2(w2=ptr(w2), w2_sf=ptr(w2_sf), down=ptr(down), num_experts=e, hidden=H, inter=I, quant=q,
                   stream=stream())


class Prepared:
    def __init__(self, q):
        self.q = q
        self.gate_up, self.down, self.gate = shared_weights()
        self.w13, self.w13_sf, self.w2, self.w2_sf = (torch.empty(n, dtype=torch.uint8, device=DEV)
                                                      for n in sizes(q, E))
        prepare(q, self.w13, self.w13_sf, self.w2, self.w2_sf, self.gate_up, self.down, E)
        if q == MXFP4:
            self.w13d = mxfp4_ref(self.gate_up)[2]
            self.w2d = mxfp4_ref(self.down)[2]
        else:
            self.w13d = quant_ref(self.gate_up)
            self.w2d = quant_ref(self.down)
        self.ws_bytes = moe.workspace_bytes(max_tokens=MAX_T, num_experts=E, top_k=TOPK, hidden=H, inter=I)
        assert self.ws_bytes > 0
        self.ws = torch.empty(self.ws_bytes, dtype=torch.uint8, device=DEV)
        self.wkw = weights_kw(self.w13, self.w13_sf, self.w2, self.w2_sf)

    def forward(self, out, x, route, t, k=TOPK, tactic=None, s=None):
        """moe.forward (or moe.forward_with_tactic) over this preparation and workspace."""
        a = dict(out=ptr(out), x=ptr(x), route=route, **self.wkw, num_tokens=t, num_experts=E, top_k=k, hidden=H,
                 inter=I, quant=self.q, workspace=ptr(self.ws), workspace_bytes=self.ws_bytes,
                 stream=stream() if s is None else s)
        if tactic is None:
            moe.forward(**a)
        else:
            moe.forward_with_tactic(tactic, **a)


@pytest.fixture(scope="module")
def prep():
    return Prepared(MXFP8)


@pytest.fixture(scope="module")
def prep4():
    return Prepared(MXFP4)


@pytest.fixture(params=[MXFP8, MXFP4], ids=["mxfp8", "mxfp4"])
def anyprep(request):
    """Each test once per expert weight format (module-scoped preparations)."""
    return request.getfixturevalue("prep" if request.param == MXFP8 else "prep4")


def inputs(t, prep, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(t, H, generator=g, device=DEV).to(torch.bfloat16)
    logits = (x.float() @ prep.gate.float().t()).to(torch.bfloat16)  # router GEMM output (bf16)
    return x, logits


def q36k_forward(prep, x, logits, tactic=None):
    t = x.shape[0]
    out = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
    prep.forward(out, x, moe.RouteSrc.Logits(ptr(logits)), t, tactic=tactic)
    return out


def errs(y, ref):
    d = (y.float() - ref).abs()
    return d.max().item(), d.mean().item(), (d.norm() / ref.norm().clamp(min=1e-30)).item()


# ------------------------------------------------------------------------------------------------
# weight preparation vs the vLLM recipe (_shuffle_mxfp8_moe_weights + swap_w13_to_w31)


def test_prepare_matches_vllm_recipe(prep):
    import flashinfer
    from flashinfer.fused_moe.core import get_reorder_rows_for_gated_act_gemm_row_indices
    from flashinfer.quantization.fp4_quantization import block_scale_interleave
    from flashinfer.utils import get_shuffle_matrix_a_row_indices

    ne = 4  # a few experts are enough: the transforms are per-expert row permutations
    def q(w):
        a, s = flashinfer.mxfp8_quantize(w.reshape(-1, w.shape[-1]), is_sf_swizzled_layout=False, backend="cute-dsl")
        return a.view(torch.uint8).reshape(w.shape), s.view(torch.uint8).reshape(*w.shape[:-1], -1)

    w13, s13 = q(prep.gate_up[:ne])
    w2, s2 = q(prep.down[:ne])
    # swap_w13_to_w31
    w13 = w13.reshape(ne, 2, I, H).flip(1).reshape(ne, 2 * I, H)
    s13 = s13.reshape(ne, 2, I, -1).flip(1).reshape(ne, 2 * I, -1)
    gidx = get_reorder_rows_for_gated_act_gemm_row_indices(w13[0]).to(DEV)
    w13, s13 = w13[:, gidx], s13[:, gidx]

    def shuf(t):
        idx = get_shuffle_matrix_a_row_indices(t[0], 128).to(DEV)
        return t[:, idx]

    def shuf_s(s):
        idx = get_shuffle_matrix_a_row_indices(s[0].reshape(s.shape[1], -1), 128).to(DEV)
        return block_scale_interleave(s[:, idx]).reshape(-1)

    ref = [shuf(w13).reshape(-1), shuf_s(s13), shuf(w2).reshape(-1), shuf_s(s2)]
    mine = [prep.w13[: ref[0].numel()], prep.w13_sf[: ref[1].numel()], prep.w2[: ref[2].numel()],
            prep.w2_sf[: ref[3].numel()]]
    for name, a, b in zip(("w13", "w13_sf", "w2", "w2_sf"), mine, ref):
        assert torch.equal(a, b.view(torch.uint8)), name


def test_mxfp4_prepare_matches_reference(prep4):
    """MXFP4 prep vs mxfp4_ref + the layout of vLLM's MXFP4 trtllm path (row permutations of FlashInfer on the
    packed rows and on the scale rows, then the 128x4 scale interleave)."""
    from flashinfer.fused_moe.core import get_reorder_rows_for_gated_act_gemm_row_indices
    from flashinfer.quantization.fp4_quantization import block_scale_interleave
    from flashinfer.utils import get_shuffle_matrix_a_row_indices

    ne = 4
    for name, src, rows, k, wq, wsf, gated in (
            ("w13", prep4.gate_up[:ne], 2 * I, H, prep4.w13, prep4.w13_sf, True),
            ("w2", prep4.down[:ne], H, I, prep4.w2, prep4.w2_sf, False)):
        c, s, d = mxfp4_ref(src)
        rel = ((d - src.float()).norm() / src.float().norm()).item()
        if gated:  # [gate; up] -> [up; gate] -> gated-act interleave
            c = c.reshape(ne, 2, I, k).flip(1).reshape(ne, rows, k)
            s = s.reshape(ne, 2, I, -1).flip(1).reshape(ne, rows, -1)
            d = d.reshape(ne, 2, I, k).flip(1).reshape(ne, rows, k)
            g = get_reorder_rows_for_gated_act_gemm_row_indices(c[0]).to(DEV)
            c, s, d = c[:, g], s[:, g], d[:, g]
        idx = get_shuffle_matrix_a_row_indices(c[0].to(torch.uint8), 128).to(DEV)
        c, s, d = c[:, idx], s[:, idx], d[:, idx]
        packed_ref = (c[..., 0::2] | (c[..., 1::2] << 4)).to(torch.uint8)
        sf_ref = block_scale_interleave(s.to(torch.uint8)).reshape(-1)
        mine_q = wq[: ne * rows * k // 2].view(ne, rows, k // 2)
        mine_sf = wsf[: sf_ref.numel()]
        # The scale choice compares two fp32 block errors summed in different orders: allow rare near-tie flips.
        sf_diff = (mine_sf != sf_ref).float().mean().item()
        # Values of the kernel's packed rows under the reference scales: equal wherever the scale choice agrees
        # (+-0 compare equal, so the sign bit of a zero code is not a difference).
        blk_diff = (mxfp4_decode(mine_q, s.to(torch.uint8)) != d).reshape(ne, rows, -1, 32).any(-1)
        byte_diff = (mine_q != packed_ref).float().mean().item()
        print(f"\nmxfp4 {name}: scale choice mismatches {sf_diff:.2e}, value-mismatching blocks "
              f"{blk_diff.float().mean().item():.2e}, byte mismatches {byte_diff:.2e}; quantization relL2 vs bf16 {rel:.4f}")
        assert sf_diff < 1e-4, (name, sf_diff)
        assert blk_diff.float().mean().item() <= sf_diff + 1e-6, name
        assert byte_diff < 1e-3, name


# ------------------------------------------------------------------------------------------------
# routing


@pytest.mark.parametrize("t", [1, 7, 640, 8192])
@pytest.mark.parametrize("ties", [False, True])
def test_route(t, ties):
    g = torch.Generator(device=DEV).manual_seed(t)
    logits = torch.randn(t, E, generator=g, device=DEV)
    if ties:
        logits = (logits * 2).round() / 2  # many exact ties at the 8th/9th place
    logits = logits.to(torch.bfloat16)
    ids = torch.empty(t, TOPK, dtype=torch.int32, device=DEV)
    w = torch.empty(t, TOPK, dtype=torch.float32, device=DEV)
    moe.route(topk_ids=ptr(ids), topk_weights=ptr(w), logits=ptr(logits), num_tokens=t, num_experts=E, top_k=TOPK,
              stream=stream())
    rid, rw = route_ref(logits)
    assert torch.equal(ids, rid)
    assert (w - rw).abs().max().item() < 1e-6


# ------------------------------------------------------------------------------------------------
# routed experts


@pytest.mark.parametrize("t", TS)
def test_moe_forward_vs_torch(anyprep, t):
    prep = anyprep
    x, logits = inputs(t, prep, seed=t)
    y = q36k_forward(prep, x, logits)
    ids, wts = route_ref(logits)
    ref = moe_ref(x, ids, wts.to(torch.bfloat16).float(), prep.w13d, prep.w2d)
    mx, mean, rel = errs(y, ref)
    tile, cfg = moe.forward_default_tactic(t, E, TOPK, H, I, prep.q)
    print(f"\nmoe {QNAME[prep.q]} T={t}: vs torch max {mx:.3e} mean {mean:.3e} relL2 {rel:.2e} "
          f"[tile {tile} cfg {cfg}]")
    assert torch.isfinite(y).all()
    # Remaining differences: bf16 output, fp32 accumulation order, MXFP8 re-quantization of the SwiGLU
    # output at rounding ties (and for MXFP4 rare near-tie scale choices); a routing or layout bug gives
    # relL2 ~ 1.
    assert rel < 5e-3


@pytest.mark.parametrize("t", [1, 64, 320, 2048])
def test_moe_forward_vs_flashinfer(prep, t):
    import flashinfer
    from flashinfer.fused_moe import Fp8QuantizationType

    x, logits = inputs(t, prep, seed=100 + t)
    y = q36k_forward(prep, x, logits)
    xq, xs = flashinfer.mxfp8_quantize(x, is_sf_swizzled_layout=False, backend="cute-dsl")
    y_fi = flashinfer.fused_moe.trtllm_fp8_block_scale_moe(
        routing_logits=logits, routing_bias=None, hidden_states=xq, hidden_states_scale=xs.view(torch.uint8).reshape(t, H // 32),
        gemm1_weights=prep.w13.view(torch.float8_e4m3fn).view(E, 2 * I, H),
        gemm1_weights_scale=prep.w13_sf.view(E, 2 * I, H // 32),
        gemm2_weights=prep.w2.view(torch.float8_e4m3fn).view(E, H, I),
        gemm2_weights_scale=prep.w2_sf.view(E, H, I // 32),
        num_experts=E, top_k=TOPK, n_group=None, topk_group=None, intermediate_size=I, local_expert_offset=0,
        local_num_experts=E, routed_scaling_factor=None, routing_method_type=4, use_shuffled_weight=True,
        weight_layout=0, fp8_quantization_type=Fp8QuantizationType.MxFp8)
    if isinstance(y_fi, (list, tuple)):
        y_fi = y_fi[0]
    mx, mean, rel = errs(y, y_fi.float())
    print(f"\nmoe T={t}: vs flashinfer trtllm_fp8_block_scale_moe max {mx:.3e} mean {mean:.3e} relL2 {rel:.2e}")
    assert rel < 1e-2


@pytest.mark.parametrize("t", [1, 64, 320, 2048])
def test_mxfp4_forward_vs_flashinfer(prep4, t):
    """vLLM's MXFP4-weight trtllm op (trtllm_fp4_block_scale_moe, MxE2m1 weights x MXFP8 hidden states, no
    bias/alpha/beta/clamp) on the same prepared weights."""
    import flashinfer

    prep = prep4
    x, logits = inputs(t, prep, seed=200 + t)
    y = q36k_forward(prep, x, logits)
    xq, xs = flashinfer.mxfp8_quantize(x, is_sf_swizzled_layout=False, backend="cute-dsl")
    y_fi = flashinfer.fused_moe.trtllm_fp4_block_scale_moe(
        routing_logits=logits, routing_bias=None, hidden_states=xq,
        hidden_states_scale=xs.view(torch.uint8).reshape(t, H // 32).view(torch.float8_e4m3fn),
        gemm1_weights=prep.w13.view(E, 2 * I, H // 2),
        gemm1_weights_scale=prep.w13_sf.view(E, 2 * I, H // 32).view(torch.float8_e4m3fn),
        gemm1_bias=None, gemm1_alpha=None, gemm1_beta=None, gemm1_clamp_limit=None,
        gemm2_weights=prep.w2.view(E, H, I // 2),
        gemm2_weights_scale=prep.w2_sf.view(E, H, I // 32).view(torch.float8_e4m3fn),
        gemm2_bias=None, output1_scale_scalar=None, output1_scale_gate_scalar=None, output2_scale_scalar=None,
        num_experts=E, top_k=TOPK, n_group=None, topk_group=None, intermediate_size=I, local_expert_offset=0,
        local_num_experts=E, routed_scaling_factor=None, routing_method_type=4)
    if isinstance(y_fi, (list, tuple)):
        y_fi = y_fi[0]
    mx, mean, rel = errs(y, y_fi.float())
    print(f"\nmoe mxfp4 T={t}: vs flashinfer trtllm_fp4_block_scale_moe max {mx:.3e} mean {mean:.3e} relL2 {rel:.2e}")
    assert rel < 1e-2


@pytest.mark.parametrize("t,ties", [(333, False), (769, True), (2048, False), (4097, True), (32768, False)])
def test_moe_topk_path_matches_fused(anyprep, t, ties):
    """Logits routing (FlashInfer routingCustom up to T = 768, q36k route_logits above) vs the precomputed top-k path
    (FlashInfer permutation of moe.route's ids): same experts, so only the bf16 vs fp32 routing weights differ."""
    prep = anyprep
    x, logits = inputs(t, prep, seed=7)
    if ties:  # exact ties at the 8th / 9th place: both must pick the lower expert id
        logits = (logits.float() * 4).round().div(4).to(torch.bfloat16)
    y = q36k_forward(prep, x, logits)
    ids = torch.empty(t, TOPK, dtype=torch.int32, device=DEV)
    w = torch.empty(t, TOPK, dtype=torch.float32, device=DEV)
    moe.route(topk_ids=ptr(ids), topk_weights=ptr(w), logits=ptr(logits), num_tokens=t, num_experts=E, top_k=TOPK,
              stream=stream())
    y2 = torch.empty_like(y)
    prep.forward(y2, x, moe.RouteSrc.TopK(ids=ptr(ids), weights=ptr(w)), t)
    _, _, rel = errs(y2, y.float())
    print(f"\nmoe {QNAME[prep.q]} T={t} ties={ties}: topk-path vs logits routing relL2 {rel:.2e} (fp32 vs bf16 "
          f"routing weights)")
    assert rel < 5e-3


@pytest.mark.parametrize("t", [1, 64, 640, 4096])
def test_every_moe_kernel(anyprep, t):
    """Every (tile, FC1 kernel) and (tile, FC2 kernel) valid for T at least once (the tuned table may
    pick any combination)."""
    prep = anyprep
    tactics = moe.forward_tactics(t, E, TOPK, H, I, prep.q)
    n = len(tactics)
    assert 0 < n <= 4096
    seen, todo = set(), []
    for tile, cfg in tactics:
        k1 = (tile, moe.forward_tactic_name((tile, cfg), moe.Fc.Fc1, prep.q))
        k2 = (tile, moe.forward_tactic_name((tile, cfg), moe.Fc.Fc2, prep.q))
        if k1 not in seen or k2 not in seen:
            seen.update((k1, k2))
            todo.append((tile, cfg))
    x, logits = inputs(t, prep, seed=t + 5)
    ids, wts = route_ref(logits)
    ref = moe_ref(x, ids, wts.to(torch.bfloat16).float(), prep.w13d, prep.w2d)
    worst = 0.0
    for tile, cfg in todo:
        y = q36k_forward(prep, x, logits, tactic=(tile, cfg))
        _, _, rel = errs(y, ref)
        worst = max(worst, rel)
        assert rel < 5e-3, (tile, moe.forward_tactic_name((tile, cfg), moe.Fc.Fc1, prep.q),
                            moe.forward_tactic_name((tile, cfg), moe.Fc.Fc2, prep.q))
    print(f"\nmoe {QNAME[prep.q]} T={t}: {n} tactics, {len(todo)} runs covering every FC1/FC2 kernel, "
          f"worst relL2 {worst:.2e}")


def test_moe_graph_capture(anyprep):
    prep = anyprep
    t = 320
    x, logits = inputs(t, prep, seed=1)
    out = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            prep.forward(out, x, moe.RouteSrc.Logits(ptr(logits)), t, s=s.cuda_stream)
    x2, l2 = inputs(t, prep, seed=2)
    x.copy_(x2)
    logits.copy_(l2)
    g.replay()
    torch.cuda.synchronize()
    y = q36k_forward(prep, x, logits)
    assert torch.equal(out, y)


@pytest.mark.parametrize("path", ["topk", "logits", "gate"])
def test_moe_pdl_ordering_poisoned(prep, path):
    """FlashInfer #8610 regression (routing kernels triggering the PDL launch of FC1 before all their writes
    landed): back-to-back calls with PDL, the workspace filled with 0xFF before each call so that a read of a
    routing output before it is written returns garbage, bit-equal to the same calls without PDL. The paths
    run FlashInfer's routing kernels: topk = RouteSrc.TopK (post-top-k cluster kernel, T 2560..8192 as in the
    upstream repro), logits = RouteSrc.Logits (routingCustom from logits, T <= 768), gate = RouteSrc.Gate (q36k's
    fused router + the post-top-k cluster kernel, 32 < T <= 768)."""
    ts = {"topk": [2560, 4096, 8192], "logits": [64, 320, 768], "gate": [33, 320, 768]}[path]
    rounds = 100
    calls = []
    for i, t in enumerate(ts):
        x, logits = inputs(t, prep, seed=900 + i)
        ids = torch.empty(t, TOPK, dtype=torch.int32, device=DEV)
        w = torch.empty(t, TOPK, dtype=torch.float32, device=DEV)
        moe.route(topk_ids=ptr(ids), topk_weights=ptr(w), logits=ptr(logits), num_tokens=t, num_experts=E,
                  top_k=TOPK, stream=stream())
        calls.append((t, x, logits, ids, w, torch.empty(t, H, dtype=torch.bfloat16, device=DEV)))

    def run(c):
        t, x, logits, ids, w, y = c
        prep.ws.fill_(0xFF)
        if path == "topk":
            route = moe.RouteSrc.TopK(ids=ptr(ids), weights=ptr(w))
        elif path == "logits":
            route = moe.RouteSrc.Logits(ptr(logits))
        else:
            route = moe.RouteSrc.Gate(ptr(prep.gate))
        prep.forward(y, x, route, t)
        return y

    set_pdl(False)
    try:
        refs = [run(c).clone() for c in calls]
    finally:
        set_pdl(True)
    wrong = 0
    for _ in range(rounds):
        outs = [run(c).clone() for c in calls]
        wrong += sum(not torch.equal(o, r) for o, r in zip(outs, refs))
    torch.cuda.synchronize()
    print(f"\nmoe pdl ordering {path} T={ts}: {wrong} / {rounds * len(calls)} calls differ from PDL off")
    assert wrong == 0


# ------------------------------------------------------------------------------------------------
# finalize + shared combine + add + RMSNorm + MXFP8 (moe.combine_add_rmsnorm_quant_mxfp8)
EPS = 1e-6


def combine_inputs(t, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    shared = (torch.randn(t, H, generator=g, device=DEV) * 0.5).to(torch.bfloat16)
    res = (torch.randn(t, H, generator=g, device=DEV) * 4).to(torch.bfloat16)
    wg = (torch.randn(H, generator=g, device=DEV) * 0.02).to(torch.bfloat16)
    wn = (torch.randn(H, generator=g, device=DEV) * 0.1).to(torch.bfloat16)
    return shared, res, wg, wn


def unfused_combine(prep, x, logits, shared, res, wg, wn, n_next, tactic=None):
    t = x.shape[0]
    routed = q36k_forward(prep, x, logits, tactic)
    r = res.clone()
    y = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
    misc.shared_combine_add_rmsnorm(ptr(y), H, ptr(r), H, ptr(routed), H, ptr(shared), H, ptr(x), H, ptr(wg), ptr(wn),
                                    t, H, EPS, stream())
    xq = torch.empty(t, H, dtype=torch.uint8, device=DEV)
    xsf = torch.zeros(gemm.mxfp8_act_sf_bytes(t, n_next, H), dtype=torch.uint8, device=DEV)
    gemm.quant_mxfp8(ptr(xq), ptr(xsf), ptr(y), H, t, n_next, H, stream())
    return r, y, xq, xsf


def fused_combine(prep, x, logits, shared, res, wg, wn, n_next, tactic=None, quant=True, bf16_out=True):
    t = x.shape[0]
    prep.forward(None, x, moe.RouteSrc.Logits(ptr(logits)), t, tactic=tactic)
    r = res.clone()
    y = torch.empty(t, H, dtype=torch.bfloat16, device=DEV) if bf16_out else None
    xq = torch.empty(t, H, dtype=torch.uint8, device=DEV) if quant else None
    xsf = torch.zeros(gemm.mxfp8_act_sf_bytes(t, n_next, H), dtype=torch.uint8, device=DEV) if quant else None
    moe.combine_add_rmsnorm_quant_mxfp8(
        xq=moe.Mxfp8Out(ptr(xq), ptr(xsf)) if quant else None, y=ptr(y), residual=ptr(r), shared=ptr(shared),
        x=ptr(x), w_gate=ptr(wg), w_norm=ptr(wn), num_tokens=t, num_experts=E, top_k=TOPK, hidden=H, inter=I,
        n_next=n_next, eps=EPS, workspace=ptr(prep.ws), workspace_bytes=prep.ws_bytes, stream=stream())
    return r, y, xq, xsf


def frac_diff(a, b):
    return (a != b).float().mean().item()


@pytest.mark.parametrize("t", [1, 5, 64, 129, 320, 383, 511, 513, 640, 2048, 8192])
@pytest.mark.parametrize("n_next", [12288, 9216])
def test_moe_combine_matches_unfused(anyprep, t, n_next):
    prep = anyprep
    x, logits = inputs(t, prep, seed=40 + t)
    shared, res, wg, wn = combine_inputs(t, seed=t)
    r0, y0, q0, s0 = unfused_combine(prep, x, logits, shared, res, wg, wn, n_next)
    r1, y1, q1, s1 = fused_combine(prep, x, logits, shared, res, wg, wn, n_next)
    # Same math and op order; only the fp32 top-k sum may contract differently (ulp-level, rare bf16 flips).
    fr, fy, fq = frac_diff(r0, r1), frac_diff(y0, y1), frac_diff(q0, q1)
    print(f"\ncombine {QNAME[prep.q]} T={t} n={n_next}: differing residual {fr:.2e} y {fy:.2e} xq {fq:.2e} "
          f"sf {frac_diff(s0, s1):.2e}; max |dy| {(y0.float() - y1.float()).abs().max().item():.3e}")
    assert fr < 1e-3 and fy < 2e-3 and fq < 2e-3 and frac_diff(s0, s1) < 1e-3
    assert (r0.float() - r1.float()).abs().max().item() <= 0.07  # one bf16 ulp at |r| < 16
    _, _, rel = errs(y1, y0.float())
    assert rel < 1e-3


def test_moe_combine_any_tactic_and_optional_outputs(anyprep):
    """The FC2 rows sit at a tactic-independent workspace offset; y / xq outputs are optional."""
    prep = anyprep
    t = 333
    x, logits = inputs(t, prep, seed=9)
    shared, res, wg, wn = combine_inputs(t, seed=9)
    r0, y0, q0, s0 = unfused_combine(prep, x, logits, shared, res, wg, wn, 12288)
    tactics = moe.forward_tactics(t, E, TOPK, H, I, prep.q)
    for tile in sorted({tile for tile, _ in tactics}):
        cfg = next(c for tl, c in tactics if tl == tile)
        r1, y1, q1, s1 = fused_combine(prep, x, logits, shared, res, wg, wn, 12288, tactic=(tile, cfg))
        _, _, rel = errs(y1, y0.float())
        assert rel < 1e-3, tile
    r2, y2, _, _ = fused_combine(prep, x, logits, shared, res, wg, wn, 12288, quant=False)
    r3, _, q3, s3 = fused_combine(prep, x, logits, shared, res, wg, wn, 12288, bf16_out=False)
    assert torch.equal(r2, r3) and torch.equal(y2, fused_combine(prep, x, logits, shared, res, wg, wn, 12288)[1])
    assert frac_diff(q3, q0) < 2e-3


# ------------------------------------------------------------------------------------------------
# startup autotuning


MOE_TUNE_TS = [1, 2, 4, 6, 8, 12, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320, 352, 384,
               416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1152, 1280, 1408, 1536, 2048, 3072, 4096,
               6144, 8192, 12288, 16384, 24576, 32768]


def moe_autotune(q, max_tokens, cache_dir, flags=0):
    return moe.forward_autotune(moe.ForwardTuneShape(E, TOPK, H, I, max_tokens, q), str(cache_dir), flags)


def default_tactic(q, t):
    return moe.forward_default_tactic(t, E, TOPK, H, I, q)


def moe_tactics_at(q, t):
    tactics = moe.forward_tactics(t, E, TOPK, H, I, q)
    assert 0 < len(tactics) <= 4096
    return set(tactics)


def test_moe_autotune(anyprep, tmp_path):
    prep = anyprep
    q = prep.q
    max_t = 400
    grid = [t for t in MOE_TUNE_TS if t < max_t] + [max_t]
    try:
        rep = moe_autotune(q, max_t, tmp_path)
        print(f"\nmoe {QNAME[q]} cold: {rep.points} points, {rep.measured} measured, {rep.changed} changed, "
              f"{rep.seconds:.2f} s, grid sum shipped {rep.sum_us_shipped:.1f} us -> tuned {rep.sum_us_tuned:.1f} us")
        assert rep.points == rep.measured == len(grid)
        assert rep.sum_us_tuned <= rep.sum_us_shipped * 1.03
        files = list(tmp_path.glob("q36k-moe-*.txt"))
        assert len(files) == 1
        lines = files[0].read_text().splitlines()
        assert lines[0].startswith("key moe v") and len(lines) == 1 + len(grid)
        picks = {t: default_tactic(q, t) for t in grid}
        for line in lines[1:]:
            f = line.split()  # moe q e k h i t tile fc1 fc2 us_tuned us_shipped
            assert int(f[1]) == int(q)
            t, tile = int(f[6]), int(f[7])
            assert picks[t][0] == tile
            assert moe.forward_tactic_name((tile, picks[t][1]), moe.Fc.Fc1, q) == f[8]
            assert moe.forward_tactic_name((tile, picks[t][1]), moe.Fc.Fc2, q) == f[9]
        moe.forward_autotune_reset()
        rep2 = moe_autotune(q, max_t, tmp_path)
        assert rep2.measured == 0 and rep2.points == len(grid) and rep2.seconds < 1.0
        assert {t: default_tactic(q, t) for t in grid} == picks
        # Installed picks drive moe.forward (the nearest grid T, ties to the larger; the other neighbour if
        # the nearest pick is invalid at t); results stay correct.
        for t in [1, 3, 37, 300, 303, 391, max_t]:
            hi = next(x for x in grid if x >= t)
            lo = max([x for x in grid if x <= t], default=hi)
            near, other = (lo, hi) if t - lo < hi - t else (hi, lo)
            assert default_tactic(q, t) in (picks[near], picks[other])
            assert default_tactic(q, t) == picks[near] or picks[near] not in moe_tactics_at(q, t)
            x, logits = inputs(t, prep, seed=t + 11)
            y = q36k_forward(prep, x, logits)
            assert torch.equal(y, q36k_forward(prep, x, logits, tactic=default_tactic(q, t)))
            ids, wts = route_ref(logits)
            _, _, rel = errs(y, moe_ref(x, ids, wts.to(torch.bfloat16).float(), prep.w13d, prep.w2d))
            assert rel < 5e-3, (t, rel)
    finally:
        moe.forward_autotune_reset()


# ------------------------------------------------------------------------------------------------
# fewer routed experts (MTP draft passes, q36-engine --draft-top-k): the router's top k, renormalized over them;
# workspace sized for top-8


@pytest.mark.parametrize("k", [4, 6])
@pytest.mark.parametrize("t", [1, 77, 160])
def test_moe_fewer_experts(anyprep, k, t):
    prep = anyprep
    x, logits = inputs(t, prep, seed=900 + t + k)
    ids, wts = route_ref(logits, k)
    ref = moe_ref(x, ids, wts.to(torch.bfloat16).float(), prep.w13d, prep.w2d)
    out = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
    prep.forward(out, x, moe.RouteSrc.Logits(ptr(logits)), t, k=k)
    _, _, rel = errs(out, ref)
    assert rel < 5e-3, rel
    # Engine path: forward without finalize, then the fused combine with the same k.
    shared, res, wg, wn = combine_inputs(t, seed=t + k)
    r0, y0 = res.clone(), torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
    misc.shared_combine_add_rmsnorm(out=ptr(y0), ld_out=H, residual=ptr(r0), ld_residual=H, routed=ptr(out),
                                    ld_routed=H, shared=ptr(shared), ld_shared=H, x=ptr(x), ld_x=H, w_gate=ptr(wg),
                                    w_norm=ptr(wn), num_tokens=t, hidden=H, eps=EPS, stream=stream())
    prep.forward(None, x, moe.RouteSrc.Logits(ptr(logits)), t, k=k)
    r1, y1 = res.clone(), torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
    moe.combine_add_rmsnorm_quant_mxfp8(
        xq=None, y=ptr(y1), residual=ptr(r1), shared=ptr(shared), x=ptr(x), w_gate=ptr(wg), w_norm=ptr(wn),
        num_tokens=t, num_experts=E, top_k=k, hidden=H, inter=I, n_next=0, eps=EPS, workspace=ptr(prep.ws),
        workspace_bytes=prep.ws_bytes, stream=stream())
    assert errs(y1, y0.float())[2] < 1e-3


# ------------------------------------------------------------------------------------------------
# fused router: router GEMM + top-k + softmax + MXFP8 input quant (moe.router_topk) and
# moe.forward with RouteSrc.Gate (fused router for T <= 768, router GEMM (gemm.bf16) + trtllm routing above)

ROUTER_FUSED_MAX_TOKENS = moe.ROUTER_FUSED_MAX_TOKENS


def router_topk(x, gate, k=TOPK, tactic=None):
    """-> (ids int32 [T, k], weights bf16 [T, k], logits bf16 [T, E], xq uint8 [T, H], xsf uint8 [T, H/32])."""
    t = x.shape[0]
    packed = torch.empty(t, k, dtype=torch.int32, device=DEV)
    logits = torch.empty(t, E, dtype=torch.bfloat16, device=DEV)
    xq = torch.empty(t, H, dtype=torch.uint8, device=DEV)
    xsf = torch.empty(t, H // 32, dtype=torch.uint8, device=DEV)
    a = dict(packed=ptr(packed), logits=ptr(logits), xq=moe.Mxfp8Out(ptr(xq), ptr(xsf)), x=ptr(x), gate=ptr(gate),
             num_tokens=t, top_k=k, hidden=H, stream=stream())
    if tactic is None:
        moe.router_topk(**a)
    else:
        moe.router_topk_with_tactic(tactic, **a)
    halves = packed.view(torch.int16).reshape(t, k, 2)  # little endian: [weight bits, expert id]
    return halves[..., 1].int() & 0xFFFF, halves[..., 0].contiguous().view(torch.bfloat16), logits, xq, xsf


def flashinfer_weights(logits, ids):
    """routingCustom TopK -> calcSoftmax numerics: fp32 exp(s - max) / sum over the selected bf16 logits, bf16."""
    s = torch.gather(logits.float(), 1, ids.long())
    e = torch.exp(s - s[:, :1])
    return (e / e.sum(-1, keepdim=True)).to(torch.bfloat16)


def gate_inputs(t, seed, tied=False):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(t, H, generator=g, device=DEV).to(torch.bfloat16)
    gate = shared_weights()[2]
    if tied:  # experts 2j and 2j+1 identical: every logit has an exact tie with its neighbour
        gate = gate.clone()
        gate[1::2] = gate[0::2]
    return x, gate


def gemm_logits(x, gate):
    t = x.shape[0]
    logits = torch.empty(t, E, dtype=torch.bfloat16, device=DEV)
    gemm.bf16(ptr(logits), E, ptr(x), H, ptr(gate), t, E, H, stream())
    return logits


def forward_gate(prep, x, gate, k=TOPK, out=True):
    t = x.shape[0]
    y = torch.empty(t, H, dtype=torch.bfloat16, device=DEV) if out else None
    prep.forward(y, x, moe.RouteSrc.Gate(ptr(gate)), t, k=k)
    return y


@pytest.mark.parametrize("t", [1, 2, 7, 8, 9, 31, 64, 320, 640, 1024, 2048])
@pytest.mark.parametrize("tied", [False, True])
def test_router_topk_vs_torch(t, tied):
    x, gate = gate_inputs(t, seed=300 + t, tied=tied)
    ids, w, logits, xq, xsf = router_topk(x, gate)
    ref = x.float() @ gate.float().t()
    # Router GEMM: fp32 accumulation, bf16 output (order differs from torch: at most one bf16 ulp off).
    d = (logits.float() - ref).abs()
    assert (d <= ref.abs() * 2.0 ** -7 + 1e-5).all(), d.max().item()
    assert (logits != ref.to(torch.bfloat16)).float().mean().item() < 0.02
    # Selection on the kernel's own bf16 logits: exact (ties -> lower expert id); weights: FlashInfer numerics.
    rid, _ = route_ref(logits)
    assert torch.equal(ids, rid)
    wr = flashinfer_weights(logits, ids)
    assert ((w.float() - wr.float()).abs() <= wr.float() * 2.0 ** -7).all()
    assert (w != wr).float().mean().item() < 1e-2
    # MXFP8 of x (Linear scales): the recipe quantizer exactly.
    deq = xq.view(torch.float8_e4m3fn).float().reshape(t, H // 32, 32) * torch.exp2(xsf.float() - 127.0)[..., None]
    assert torch.equal(deq.reshape(t, H), quant_ref(x))


@pytest.mark.parametrize("t", [1, 37, 320, 1024])
def test_router_topk_every_tactic(t):
    x, gate = gate_inputs(t, seed=500 + t)
    ref = x.float() @ gate.float().t()
    ids0, w0, l0, q0, s0 = router_topk(x, gate)
    for v in moe.router_topk_tactics(t, TOPK, H):
        assert moe.router_topk_tactic_name(v)
        ids, w, logits, xq, xsf = router_topk(x, gate, tactic=v)
        assert ((logits.float() - ref).abs() <= ref.abs() * 2.0 ** -7 + 1e-5).all(), v
        assert torch.equal(ids, route_ref(logits)[0]), v
        assert torch.equal(xq, q0) and torch.equal(xsf, s0), v


@pytest.mark.parametrize("t", [1, 4, 5, 16, 17, 24, 48, 56, 57, 64, 65, 192, 193, 256, 257, 320, 448, 449, 640, 768,
                               769, 2048])
def test_moe_forward_gate_matches_logits_path(anyprep, t):
    """Bitwise equal to the router-logits path fed with the same bf16 logits: the fused router's own logits for
    T <= 768 (same selection, routing weights and MXFP8 input; T <= 64 also builds the routing metadata in the router
    kernel), gemm.bf16 logits above."""
    prep = anyprep
    x, gate = gate_inputs(t, seed=700 + t)
    y = forward_gate(prep, x, gate)
    logits = router_topk(x, gate)[2] if t <= ROUTER_FUSED_MAX_TOKENS else gemm_logits(x, gate)
    y_ref = q36k_forward(prep, x, logits)
    assert torch.equal(y, y_ref)
    ids, wts = route_ref(logits)
    _, _, rel = errs(y, moe_ref(x, ids, wts.to(torch.bfloat16).float(), prep.w13d, prep.w2d))
    assert rel < 5e-3


@pytest.mark.parametrize("t", [5, 24, 320])
def test_moe_forward_gate_ties_and_combine(prep, t):
    """Exact logit ties (duplicated gate rows) and the engine path: RouteSrc.Gate forward (out None) + fused combine
    equals the router-logits path bitwise."""
    x, gate = gate_inputs(t, seed=900 + t, tied=True)
    logits = router_topk(x, gate)[2]
    assert torch.equal(forward_gate(prep, x, gate), q36k_forward(prep, x, logits))
    shared, res, wg, wn = combine_inputs(t, seed=t)
    r0, y0, q0, s0 = fused_combine(prep, x, logits, shared, res, wg, wn, 12288)
    forward_gate(prep, x, gate, out=False)
    r1 = res.clone()
    y1 = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
    q1 = torch.empty(t, H, dtype=torch.uint8, device=DEV)
    s1 = torch.zeros_like(s0)
    moe.combine_add_rmsnorm_quant_mxfp8(
        xq=moe.Mxfp8Out(ptr(q1), ptr(s1)), y=ptr(y1), residual=ptr(r1), shared=ptr(shared), x=ptr(x), w_gate=ptr(wg),
        w_norm=ptr(wn), num_tokens=t, num_experts=E, top_k=TOPK, hidden=H, inter=I, n_next=12288, eps=EPS,
        workspace=ptr(prep.ws), workspace_bytes=prep.ws_bytes, stream=stream())
    assert torch.equal(r0, r1) and torch.equal(y0, y1) and torch.equal(q0, q1) and torch.equal(s0, s1)


@pytest.mark.parametrize("k", [4, 6])
@pytest.mark.parametrize("t", [1, 77, 1500])
def test_moe_forward_gate_fewer_experts(anyprep, k, t):
    prep = anyprep
    x, gate = gate_inputs(t, seed=1100 + t + k)
    logits = router_topk(x, gate, k=k)[2] if t <= ROUTER_FUSED_MAX_TOKENS else gemm_logits(x, gate)
    ref = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
    prep.forward(ref, x, moe.RouteSrc.Logits(ptr(logits)), t, k=k)
    assert torch.equal(forward_gate(prep, x, gate, k=k), ref)


@pytest.mark.parametrize("t", [8, 320, 780])
def test_moe_forward_gate_graph_capture(anyprep, t):
    prep = anyprep
    x, gate = gate_inputs(t, seed=1)
    out = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            prep.forward(out, x, moe.RouteSrc.Gate(ptr(gate)), t, s=s.cuda_stream)
    x.copy_(gate_inputs(t, seed=2)[0])
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, forward_gate(prep, x, gate))


# ------------------------------------------------------------------------------------------------
# shared expert folded into the routed experts (moe.forward with RouteSrc.GateShared: router_route for T <= 32,
# router logits + route_logits above)

HIST_MAX_TOKENS = moe.HIST_MAX_TOKENS
HIST_INTS = moe.HIST_INTS
FOLD_TEST_MAX_T = 2048


class FoldPrepared:
    """`prep`'s routed experts plus a random shared expert as expert E (prepared once for E + 1 experts, and as the
    engine does: the E routed ones, then the shared one alone at the next expert offset), and the shared expert alone
    as expert 0 of a 4-expert tensor for the unfolded reference."""

    def __init__(self, prep):
        q = self.q = prep.q
        self.prep = prep
        g = torch.Generator(device=DEV).manual_seed(77)
        self.sh_gu = (torch.randn(2 * I, H, generator=g, device=DEV) * 0.02).to(torch.bfloat16)  # [gate; up]
        self.sh_dn = (torch.randn(H, I, generator=g, device=DEV) * 0.02).to(torch.bfloat16)
        self.sh_gate = (torch.randn(H, generator=g, device=DEV) * 0.02).to(torch.bfloat16)  # shared_expert_gate

        def alloc(e):
            return [torch.empty(n, dtype=torch.uint8, device=DEV) for n in sizes(q, e)]

        def prepare_at(bufs, gu, dn, e, off=(0, 0, 0, 0)):
            prepare(q, *(b[o:] for b, o in zip(bufs, off)), gu, dn, e)

        self.whole = alloc(E + 1)
        prepare_at(self.whole, torch.cat([prep.gate_up, self.sh_gu[None]]), torch.cat([prep.down, self.sh_dn[None]]),
                   E + 1)
        self.w = alloc(E + 1)
        prepare_at(self.w, prep.gate_up, prep.down, E)
        prepare_at(self.w, self.sh_gu[None], self.sh_dn[None], 1, sizes(q, E))
        self.solo = alloc(4)
        prepare_at(self.solo, self.sh_gu[None].expand(4, -1, -1).contiguous(),
                   self.sh_dn[None].expand(4, -1, -1).contiguous(), 4)
        self.solo_ws_bytes = moe.workspace_bytes(max_tokens=FOLD_TEST_MAX_T, num_experts=4, top_k=1, hidden=H, inter=I)
        self.solo_ws = torch.empty(self.solo_ws_bytes, dtype=torch.uint8, device=DEV)
        if q == MXFP4:
            self.sh_gud, self.sh_dnd = mxfp4_ref(self.sh_gu)[2], mxfp4_ref(self.sh_dn)[2]
        else:
            self.sh_gud, self.sh_dnd = quant_ref(self.sh_gu), quant_ref(self.sh_dn)

    def forward_args(self, x, gate, k=TOPK, w=None, ws=None, hist=None, s=None):
        """The keyword arguments of moe.forward with the shared expert folded in (RouteSrc.GateShared)."""
        p = self.prep
        ws = p.ws if ws is None else ws
        return dict(out=None, x=ptr(x), route=moe.RouteSrc.GateShared(gate=ptr(gate), hist=ptr(hist)),
                    **weights_kw(*(self.w if w is None else w)), num_tokens=x.shape[0], num_experts=E, top_k=k,
                    hidden=H, inter=I, quant=self.q, workspace=ptr(ws), workspace_bytes=ws.numel(),
                    stream=stream() if s is None else s)

    def forward(self, x, gate, k=TOPK, w=None, ws=None, hist=None, s=None):
        moe.forward(**self.forward_args(x, gate, k, w, ws, hist, s))

    def shared_alone(self, x):
        """The shared expert through the same routed kernels, unfolded: every token on expert 0 of `solo`, weight 1."""
        t = x.shape[0]
        out = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
        ids = torch.zeros(t, 1, dtype=torch.int32, device=DEV)
        wts = torch.ones(t, 1, dtype=torch.float32, device=DEV)
        moe.forward(out=ptr(out), x=ptr(x), route=moe.RouteSrc.TopK(ids=ptr(ids), weights=ptr(wts)),
                    **weights_kw(*self.solo), num_tokens=t, num_experts=4, top_k=1, hidden=H, inter=I, quant=self.q,
                    workspace=ptr(self.solo_ws), workspace_bytes=self.solo_ws_bytes, stream=stream())
        return out


@pytest.fixture(scope="module")
def fold8(prep):
    return FoldPrepared(prep)


@pytest.fixture(scope="module")
def fold4(prep4):
    return FoldPrepared(prep4)


@pytest.fixture(params=[MXFP8, MXFP4], ids=["mxfp8", "mxfp4"])
def anyfold(request):
    return request.getfixturevalue("fold8" if request.param == MXFP8 else "fold4")


def combine(fp, x, shared, res, wn, k=TOPK, n_next=12288):
    t = x.shape[0]
    r = res.clone()
    y = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
    xq = torch.empty(t, H, dtype=torch.uint8, device=DEV)
    xsf = torch.zeros(gemm.mxfp8_act_sf_bytes(t, n_next, H), dtype=torch.uint8, device=DEV)
    moe.combine_add_rmsnorm_quant_mxfp8(
        xq=moe.Mxfp8Out(ptr(xq), ptr(xsf)), y=ptr(y), residual=ptr(r), shared=ptr(shared), x=ptr(x),
        w_gate=ptr(fp.sh_gate), w_norm=ptr(wn), num_tokens=t, num_experts=E, top_k=k, hidden=H, inter=I,
        n_next=n_next, eps=EPS, workspace=ptr(fp.prep.ws), workspace_bytes=fp.prep.ws_bytes, stream=stream())
    return r, y, xq, xsf


def test_shared_fold_prepare(anyfold):
    """Experts are prepared independently: E + 1 at once == E routed, then the shared one at the next expert offset
    (the engine's load), and the routed prefix == the plain E-expert preparation."""
    fp = anyfold
    for a, b in zip(fp.whole, fp.w):
        assert torch.equal(a, b)
    for a, b in zip(fp.w, (fp.prep.w13, fp.prep.w13_sf, fp.prep.w2, fp.prep.w2_sf)):
        assert torch.equal(a[:b.numel()], b)


@pytest.mark.parametrize("k", [TOPK, 4])
@pytest.mark.parametrize("t", [1, 2, 5, 6, 7, 8, 9, 12, 16, 17, 18, 24, 30, 31, 32, 33, 57, 130, 300, 768, 769, 2048])
def test_shared_fold_vs_unfolded(anyfold, t, k):
    """Folded forward (RouteSrc.GateShared) + combine(shared = NULL) vs RouteSrc.Gate + combine(shared = the shared
    expert through the same routed kernels unfolded): same math, same op order (bitwise up to the FC kernels' tile
    choice); and vs the torch reference of the whole block (routed + sigmoid-gated shared expert + residual)."""
    fp = anyfold
    x, gate = gate_inputs(t, seed=1300 + t + k)
    _, res, _, wn = combine_inputs(t, seed=1400 + t)
    sh = fp.shared_alone(x)
    forward_gate(fp.prep, x, gate, k=k, out=False)
    r0, y0, q0, s0 = combine(fp, x, sh, res, wn, k=k)
    fp.forward(x, gate, k=k)
    r1, y1, q1, s1 = combine(fp, x, None, res, wn, k=k)
    fr, fy, fq = frac_diff(r0, r1), frac_diff(y0, y1), frac_diff(q0, q1)
    print(f"\nfold {QNAME[fp.q]} T={t} k={k}: differing residual {fr:.2e} y {fy:.2e} xq {fq:.2e}")
    assert fr < 2e-3 and fy < 4e-3 and fq < 4e-3 and frac_diff(s0, s1) < 2e-3
    assert errs(y1, y0.float())[2] < 1e-3
    # torch: routed MoE on the router's own logits + shared expert (same dequantized operands) + gate + residual
    logits = router_topk(x, gate, k=k)[2] if t <= ROUTER_FUSED_MAX_TOKENS else gemm_logits(x, gate)
    ids, wts = route_ref(logits, k=k)
    routed = moe_ref(x, ids, flashinfer_weights(logits, ids).float(), fp.prep.w13d, fp.prep.w2d)
    shared = moe_ref(x, torch.zeros(t, 1, dtype=torch.int32, device=DEV), torch.ones(t, 1, device=DEV),
                     fp.sh_gud[None], fp.sh_dnd[None])
    g = (x.float() @ fp.sh_gate.float()).to(torch.bfloat16).float()
    m_ref = routed + torch.sigmoid(g)[:, None] * shared
    # zero residual: the combine's residual output is then bf16(routed + gated shared) itself
    m = combine(fp, x, None, torch.zeros_like(res), wn, k=k)[0]
    _, _, rel = errs(m, m_ref)
    print(f"   vs torch: rel {rel:.2e}")
    assert rel < 5e-3, rel


def test_shared_fold_limits(fold8):
    """moe.workspace_bytes(max_tokens) covers the fold at max_tokens on both routing paths; shapes the fused router
    does not cover are unsupported."""
    fp = fold8
    x, gate = gate_inputs(1000, seed=4)
    for max_tokens in (1, 8, HIST_MAX_TOKENS, HIST_MAX_TOKENS + 1, 200, 1000):
        ws = torch.empty(moe.workspace_bytes(max_tokens, E, TOPK, H, I), dtype=torch.uint8, device=DEV)
        fp.forward(x[:max_tokens], gate, ws=ws)
    a = fp.forward_args(x[:8], gate)
    a["num_experts"] = E - 4
    with pytest.raises(UnsupportedError):
        moe.forward(**a)


def test_shared_fold_graph_capture(fold8):
    fp = fold8
    t = 24
    x, gate = gate_inputs(t, seed=5)
    _, res, _, wn = combine_inputs(t, seed=5)
    r = res.clone()
    y = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            fp.forward(x, gate, s=s.cuda_stream)
            moe.combine_add_rmsnorm_quant_mxfp8(
                xq=None, y=ptr(y), residual=ptr(r), shared=None, x=ptr(x), w_gate=ptr(fp.sh_gate), w_norm=ptr(wn),
                num_tokens=t, num_experts=E, top_k=TOPK, hidden=H, inter=I, n_next=0, eps=EPS,
                workspace=ptr(fp.prep.ws), workspace_bytes=fp.prep.ws_bytes, stream=s.cuda_stream)
    x.copy_(gate_inputs(t, seed=6)[0])
    r.copy_(res)
    g.replay()
    torch.cuda.synchronize()
    fp.forward(x, gate)
    r_ref, y_ref, _, _ = combine(fp, x, None, res, wn)
    assert torch.equal(r, r_ref) and torch.equal(y, y_ref)


@pytest.mark.parametrize("t", [1, 6, 9, 12, 32, 33, 300])
def test_shared_fold_hist(anyfold, t):
    """hist of the folded forward = the routed-GEMM tiles' experts (ascending routed experts, ceil(rows / tile) tiles
    each, then the shared expert E; unchanged above moe.HIST_MAX_TOKENS); the call's outputs do not depend on it;
    moe.prefetch_hist (grids of 2 .. 288 CTAs) on that list and on garbage (out-of-range count and ids) runs and leaves
    the outputs alone; num_tokens 0 is a no-op."""
    fp = anyfold
    x, gate = gate_inputs(t, seed=1500 + t)
    _, res, _, wn = combine_inputs(t, seed=1600 + t)
    fp.forward(x, gate)
    ref = combine(fp, x, None, res, wn)
    hist = torch.full((HIST_INTS,), -7, dtype=torch.int32, device=DEV)
    fp.forward(x, gate, hist=hist)
    for a, b in zip(ref, combine(fp, x, None, res, wn)):
        assert torch.equal(a, b)
    tile, cfg = moe.forward_default_tactic(t, E, TOPK, H, I, fp.q)
    ids = route_ref(router_topk(x, gate)[2])[0]
    want = []
    for e, n in zip(*torch.unique(ids, return_counts=True)):
        want += [int(e)] * -(-int(n) // tile)
    want += [E] * -(-t // tile)
    h = hist.tolist()
    if t > HIST_MAX_TOKENS:  # route_logits path: the history is left alone
        assert all(v == -7 for v in h)
    else:
        assert h[0] == len(want) and h[1:1 + len(want)] == want and all(v == -7 for v in h[1 + len(want):])
    s = torch.cuda.current_stream().cuda_stream
    w13, w13_sf = ptr(fp.w[0]), ptr(fp.w[1])

    def prefetch(hist, num_tokens, top_k, quant=fp.q):
        moe.prefetch_hist(hist=hist, w13=w13, w13_sf=w13_sf, num_tokens=num_tokens, num_experts=E + 1, top_k=top_k,
                          hidden=H, inter=I, quant=quant, stream=s)

    for pt, pk in ((t, TOPK), (1, 1), (32, 8), (1000, 8)):  # grid min(288, t * k + 1): strided entries at 2 CTAs
        prefetch(ptr(hist), pt, pk)
    junk = torch.randint(-1000, 1000, (HIST_INTS,), dtype=torch.int32, device=DEV)
    for j0 in (HIST_INTS + 5, -3, 40):
        junk[0] = j0
        prefetch(ptr(junk), t, TOPK)
    prefetch(ptr(hist), 0, TOPK)
    torch.cuda.synchronize()
    with pytest.raises(TypeError):
        prefetch(ptr(hist), t, TOPK, quant=7)
    with pytest.raises(InvalidArgError):
        prefetch(None, t, TOPK)
    fp.forward(x, gate)
    for a, b in zip(ref, combine(fp, x, None, res, wn)):
        assert torch.equal(a, b)


@pytest.mark.parametrize("t", [6, 12])
def test_combine_riders_graph_chain(fold8, t):
    """PDL riders (csrc/common/pdl.cuh, two launches back) in the decode layer order: add+RMSNorm (residual += h,
    writes the MoE input x) -> router + FC1 + FC2 (folded shared expert) -> combine (reads routing, x and the residual
    before its wait) -> two stand-in mixer kernels (norms of h2 without residual) -> add+RMSNorm (reads the residual
    before its wait). Captured with PDL, replayed with new inputs many times: bitwise equal to the same chain run
    eagerly with PDL off."""
    fp = fold8
    gate = gate_inputs(t, seed=7)[1]
    g0 = torch.Generator(device=DEV).manual_seed(31)
    pn = (torch.randn(H, generator=g0, device=DEV) * 0.1).to(torch.bfloat16)
    wn = (torch.randn(H, generator=g0, device=DEV) * 0.1).to(torch.bfloat16)
    n_next, sh_n = 12288, 1024

    def bufs():
        return dict(r=torch.empty(t, H, dtype=torch.bfloat16, device=DEV),
                    x=torch.empty(t, H, dtype=torch.bfloat16, device=DEV),
                    y=torch.empty(t, H, dtype=torch.bfloat16, device=DEV),
                    z=torch.empty(t, H, dtype=torch.bfloat16, device=DEV),
                    q1=torch.empty(t, H, dtype=torch.uint8, device=DEV),
                    s1=torch.zeros(gemm.mxfp8_act_sf_bytes(t, sh_n, H), dtype=torch.uint8, device=DEV),
                    q2=torch.empty(t, H, dtype=torch.uint8, device=DEV),
                    s2=torch.zeros(gemm.mxfp8_act_sf_bytes(t, n_next, H), dtype=torch.uint8, device=DEV),
                    q3=torch.empty(t, H, dtype=torch.uint8, device=DEV),
                    s3=torch.zeros(gemm.mxfp8_act_sf_bytes(t, sh_n, H), dtype=torch.uint8, device=DEV),
                    m=torch.empty(t, H, dtype=torch.bfloat16, device=DEV),
                    q4=torch.empty(t, H, dtype=torch.uint8, device=DEV),
                    s4=torch.zeros(gemm.mxfp8_act_sf_bytes(t, sh_n, H), dtype=torch.uint8, device=DEV),
                    hist=torch.zeros(HIST_INTS, dtype=torch.int32, device=DEV))

    h1 = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
    h2 = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
    side = torch.cuda.Stream()
    ev_fork, ev_join = torch.cuda.Event(), torch.cuda.Event()

    def chain(b, ts):
        s = ts.cuda_stream
        # Expert-history L2 prefetch on a side stream forked before the post-mixer norm (the engine forks it after the
        # mixer's attention / GDN kernels), joined after FC2 (the engine's order).
        ev_fork.record(ts)
        side.wait_event(ev_fork)
        moe.prefetch_hist(hist=ptr(b["hist"]), w13=ptr(fp.w[0]), w13_sf=ptr(fp.w[1]), num_tokens=t, num_experts=E + 1,
                          top_k=TOPK, hidden=H, inter=I, quant=fp.q, stream=side.cuda_stream)
        ev_join.record(side)
        gemm.add_rmsnorm_quant_mxfp8(xq=ptr(b["q1"]), xsf=ptr(b["s1"]), y=ptr(b["x"]), residual=ptr(b["r"]), x=ptr(h1),
                                     w=ptr(pn), m=t, n=sh_n, k=H, eps=EPS, stream=s)
        fp.forward(b["x"], gate, hist=b["hist"], s=s)
        ts.wait_event(ev_join)
        moe.combine_add_rmsnorm_quant_mxfp8(
            xq=moe.Mxfp8Out(ptr(b["q2"]), ptr(b["s2"])), y=ptr(b["y"]), residual=ptr(b["r"]), shared=None,
            x=ptr(b["x"]), w_gate=ptr(fp.sh_gate), w_norm=ptr(wn), num_tokens=t, num_experts=E, top_k=TOPK, hidden=H,
            inter=I, n_next=n_next, eps=EPS, workspace=ptr(fp.prep.ws), workspace_bytes=fp.prep.ws_bytes, stream=s)
        for _ in range(2):  # the mixer between a combine and the next add+RMSNorm (two launches at least)
            gemm.add_rmsnorm_quant_mxfp8(xq=ptr(b["q4"]), xsf=ptr(b["s4"]), y=ptr(b["m"]), residual=None, x=ptr(h2),
                                         w=ptr(pn), m=t, n=sh_n, k=H, eps=EPS, stream=s)
        gemm.add_rmsnorm_quant_mxfp8(xq=ptr(b["q3"]), xsf=ptr(b["s3"]), y=ptr(b["z"]), residual=ptr(b["r"]), x=ptr(h2),
                                     w=ptr(pn), m=t, n=sh_n, k=H, eps=EPS, stream=s)

    gb = bufs()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            chain(gb, s)
    eb = bufs()
    for rep in range(24):
        gr = torch.Generator(device=DEV).manual_seed(500 + rep)
        res = (torch.randn(t, H, generator=gr, device=DEV) * 4).to(torch.bfloat16)
        h1.copy_((torch.randn(t, H, generator=gr, device=DEV) * 2).to(torch.bfloat16))
        h2.copy_((torch.randn(t, H, generator=gr, device=DEV) * 2).to(torch.bfloat16))
        gb["r"].copy_(res)
        g.replay()
        torch.cuda.synchronize()
        eb["r"].copy_(res)
        set_pdl(False)
        try:
            chain(eb, torch.cuda.current_stream())
            torch.cuda.synchronize()
        finally:
            set_pdl(True)
        for k in ("r", "x", "y", "z", "m", "q2", "q3", "hist"):
            assert torch.equal(gb[k], eb[k]), (rep, k)
