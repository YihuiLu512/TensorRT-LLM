"""Plain PyTorch reference of the GLM-5.3-Flash text decoder.

Readable, unoptimized math used to validate the C++/CUDA engine. Layers are
placed on several GPUs (pipeline style, no tensor parallelism); FP8 block
weights stay FP8 in memory and are dequantized per use. Supports incremental
decoding through an explicit per-request cache.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from safetensors import safe_open

PREFIX = "model.language_model."


@dataclass
class Cfg:
    hidden: int
    vocab: int
    num_layers: int
    layer_types: list
    mlp_types: list
    rms_eps: float
    hc_mult: int
    hc_eps: float
    hc_iters: int
    # KDA
    kda_heads: int
    kda_head_dim: int
    kda_conv: int
    kda_lower_bound: float
    # MLA / DSA
    num_heads: int
    q_lora: int
    kv_lora: int
    qk_nope: int
    v_head: int
    idx_heads: int
    idx_head_dim: int
    idx_topk: int
    idx_kpool: int
    # MLP / MoE
    inter: int
    moe_inter: int
    n_experts: int
    top_k: int
    routed_scale: float
    swiglu_limit: float

    @staticmethod
    def load(path: str) -> "Cfg":
        c = json.load(open(os.path.join(path, "config.json")))["text_config"]
        la = c["linear_attn_config"]
        return Cfg(
            hidden=c["hidden_size"],
            vocab=c["vocab_size"],
            num_layers=c["num_hidden_layers"],
            layer_types=c["layer_types"],
            mlp_types=c["mlp_layer_types"],
            rms_eps=c["rms_norm_eps"],
            hc_mult=c["hc_mult"],
            hc_eps=c["hc_eps"],
            hc_iters=c["hc_sinkhorn_iters"],
            kda_heads=la["num_heads"],
            kda_head_dim=la["head_dim"],
            kda_conv=la["short_conv_kernel_size"],
            kda_lower_bound=la["gate_lower_bound"],
            num_heads=c["num_attention_heads"],
            q_lora=c["q_lora_rank"],
            kv_lora=c["kv_lora_rank"],
            qk_nope=c["qk_nope_head_dim"],
            v_head=c["v_head_dim"],
            idx_heads=c["index_n_heads"],
            idx_head_dim=c["index_head_dim"],
            idx_topk=c["index_topk"],
            idx_kpool=c["index_kpool"],
            inter=c["intermediate_size"],
            moe_inter=c["moe_intermediate_size"],
            n_experts=c["n_routed_experts"],
            top_k=c["num_experts_per_tok"],
            routed_scale=c["routed_scaling_factor"],
            swiglu_limit=c["swiglu_limit"],
        )


class Ckpt:
    def __init__(self, path: str):
        self.path = path
        self.wm = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        self.handles = {}

    def get(self, name: str, device) -> torch.Tensor:
        f = self.wm[name]
        h = self.handles.get(f)
        if h is None:
            h = safe_open(os.path.join(self.path, f), framework="pt", device="cpu")
            self.handles[f] = h
        return h.get_tensor(name).to(device)

    def has(self, name: str) -> bool:
        return name in self.wm


def dequant_block(w: torch.Tensor, s: torch.Tensor, block: int = 128) -> torch.Tensor:
    """FP8 [N, K] with [ceil(N/b), ceil(K/b)] scales -> fp32."""
    n, k = w.shape
    se = s.repeat_interleave(block, 0)[:n].repeat_interleave(block, 1)[:, :k]
    return w.float() * se


def fake_quant_act(x: torch.Tensor, block: int = 128) -> torch.Tensor:
    """Per-token 1x128 dynamic FP8 quantize/dequantize (the serving numerics)."""
    t, k = x.shape
    xf = x.float().view(t, k // block, block)
    amax = xf.abs().amax(-1, keepdim=True).clamp(min=1e-12)
    scale = amax / 448.0
    q = (xf / scale).to(torch.float8_e4m3fn).float() * scale
    return q.view(t, k).to(x.dtype)


class Lin:
    """y = x @ W^T. BF16 weight, or FP8 block weight dequantized per call."""

    def __init__(self, ck: Ckpt, name: str, device, fake_quant: bool):
        w = ck.get(name + ".weight", device)
        self.fp8 = w.dtype == torch.float8_e4m3fn
        self.w = w
        self.s = ck.get(name + ".weight_scale_inv", device) if self.fp8 else None
        self.fake_quant = fake_quant

    def weight(self) -> torch.Tensor:
        return dequant_block(self.w, self.s).to(torch.bfloat16) if self.fp8 else self.w

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.fp8 and self.fake_quant:
            x = fake_quant_act(x)
        return F.linear(x, self.weight())


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (xf * w.float()).to(torch.bfloat16)


def swiglu_clamp(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    g = gate.float().clamp(max=limit)
    u = up.float().clamp(min=-limit, max=limit)
    return (F.silu(g) * u).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# mHC
# ---------------------------------------------------------------------------


class HC:
    def __init__(self, ck: Ckpt, prefix: str, cfg: Cfg, device):
        self.fn = ck.get(prefix + "_fn", device).float()  # [24, n*d]
        self.base = ck.get(prefix + "_base", device).float()  # [24]
        self.scale = ck.get(prefix + "_scale", device).float()  # [3]
        self.n = cfg.hc_mult
        self.rms_eps = cfg.rms_eps
        self.eps = cfg.hc_eps
        self.iters = cfg.hc_iters

    def pre(self, res: torch.Tensor):
        """res [T, n, d] bf16 -> post [T, n], comb [T, n, n], layer_input [T, d] bf16."""
        n = self.n
        t = res.shape[0]
        x = res.reshape(t, -1).float()
        mixes = x @ self.fn.t()
        mixes = mixes * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.rms_eps)
        pre = torch.sigmoid(mixes[:, :n] * self.scale[0] + self.base[:n]) + self.eps
        post = torch.sigmoid(mixes[:, n : 2 * n] * self.scale[1] + self.base[n : 2 * n]) * 2.0
        comb = mixes[:, 2 * n :].view(t, n, n) * self.scale[2] + self.base[2 * n :].view(1, n, n)
        comb = torch.softmax(comb, dim=-1) + self.eps
        comb = comb / (comb.sum(-2, keepdim=True) + self.eps)
        for _ in range(self.iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + self.eps)
            comb = comb / (comb.sum(-2, keepdim=True) + self.eps)
        layer_input = (pre.unsqueeze(-1) * res.float()).sum(1).to(torch.bfloat16)
        return post, comb, layer_input

    @staticmethod
    def post(x: torch.Tensor, res: torch.Tensor, post: torch.Tensor, comb: torch.Tensor):
        """new_res[j] = sum_i comb[i, j] res[i] + post[j] x."""
        mixed = torch.einsum("tij,tid->tjd", comb, res.float())
        return (mixed + post.unsqueeze(-1) * x.float().unsqueeze(1)).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# KDA
# ---------------------------------------------------------------------------


@dataclass
class KdaCache:
    conv: torch.Tensor | None = None  # [3*HD, conv-1] pre-conv inputs (bf16)
    state: torch.Tensor | None = None  # [H, K, V] fp32


class KDA:
    def __init__(self, ck: Ckpt, prefix: str, cfg: Cfg, device):
        g = lambda n: ck.get(prefix + n, device)  # noqa: E731
        self.wq, self.wk, self.wv = g("q_proj.weight"), g("k_proj.weight"), g("v_proj.weight")
        self.wb = g("b_proj.weight")
        self.wfa, self.wfb = g("f_a_proj.weight"), g("f_b_proj.weight")
        self.wga, self.wgb = g("g_a_proj.weight"), g("g_b_proj.weight")
        self.conv = torch.cat(
            [g("q_conv1d.weight"), g("k_conv1d.weight"), g("v_conv1d.weight")], 0
        ).squeeze(1)  # [3*HD, W]
        self.a_log = g("A_log").float()  # [H]
        self.dt_bias = g("dt_bias").float()  # [H*D]
        self.o_norm = g("o_norm.weight")
        self.wo = g("o_proj.weight")
        self.h = cfg.kda_heads
        self.d = cfg.kda_head_dim
        self.w = cfg.kda_conv
        self.lb = cfg.kda_lower_bound
        self.eps = cfg.rms_eps

    def __call__(self, x: torch.Tensor, cache: KdaCache, dump: dict | None = None) -> torch.Tensor:
        t = x.shape[0]
        h, d, w = self.h, self.d, self.w
        qkv = torch.cat([F.linear(x, self.wq), F.linear(x, self.wk), F.linear(x, self.wv)], -1)
        # causal depthwise conv over [prev conv-1 inputs | new tokens]
        prev = (
            cache.conv
            if cache.conv is not None
            else torch.zeros(3 * h * d, w - 1, dtype=qkv.dtype, device=x.device)
        )
        seq = torch.cat([prev, qkv.t()], dim=1)  # [C, w-1+t]
        cache.conv = seq[:, -(w - 1) :].clone()
        win = seq.unfold(1, w, 1)  # [C, t, w]
        conv = (win.float() * self.conv.float().unsqueeze(1)).sum(-1)  # [C, t]
        conv = F.silu(conv).to(torch.bfloat16).t()  # [t, C]
        q, k, v = conv.split(h * d, dim=-1)
        q = q.float().view(t, h, d)
        k = k.float().view(t, h, d)
        v = v.float().view(t, h, d)
        q = q / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        q = q * (d**-0.5)
        beta = torch.sigmoid(F.linear(x, self.wb).float())  # [t, h]
        g1 = F.linear(F.linear(x, self.wfa), self.wfb).float().view(t, h, d)
        gate = self.lb * torch.sigmoid(
            torch.exp(self.a_log).view(1, h, 1) * (g1 + self.dt_bias.view(1, h, d))
        )  # log-decay in [lb, 0]
        s = (
            cache.state
            if cache.state is not None
            else torch.zeros(h, d, d, dtype=torch.float32, device=x.device)
        )
        outs = []
        for i in range(t):
            s = s * torch.exp(gate[i]).unsqueeze(-1)  # decay along K
            kv = torch.einsum("hk,hkv->hv", k[i], s)
            u = beta[i].unsqueeze(-1) * (v[i] - kv)
            s = s + k[i].unsqueeze(-1) * u.unsqueeze(-2)
            outs.append(torch.einsum("hk,hkv->hv", q[i], s))
        cache.state = s
        o = torch.stack(outs, 0).to(torch.bfloat16)  # [t, h, d]
        if dump is not None:
            dump["kda_core"] = o
        g2 = F.linear(F.linear(x, self.wga), self.wgb).float().view(t, h, d)
        on = rmsnorm(o, self.o_norm, self.eps).float() * torch.sigmoid(g2)
        return F.linear(on.to(torch.bfloat16).reshape(t, h * d), self.wo)


# ---------------------------------------------------------------------------
# Sparse MLA (DSA with pool-compressed indexer)
# ---------------------------------------------------------------------------


@dataclass
class MlaCache:
    latent: torch.Tensor | None = None  # [L, kv_lora] bf16
    idx_k: torch.Tensor | None = None  # [L, idx_hd] bf16
    idx_gate: torch.Tensor | None = None  # [L, idx_hd] bf16


def _cat(a, b):
    return b if a is None else torch.cat([a, b], 0)


class MLA:
    def __init__(self, ck: Ckpt, prefix: str, cfg: Cfg, device, fake_quant: bool):
        L = lambda n: Lin(ck, prefix + n, device, fake_quant)  # noqa: E731
        g = lambda n: ck.get(prefix + n, device)  # noqa: E731
        self.q_a = L("q_a_proj")
        self.kv_a = L("kv_a_proj_with_mqa")
        self.q_a_norm = g("q_a_layernorm.weight")
        self.kv_a_norm = g("kv_a_layernorm.weight")
        self.q_b = L("q_b_proj")
        kv_b = g("kv_b_proj.weight").view(cfg.num_heads, cfg.qk_nope + cfg.v_head, cfg.kv_lora)
        self.w_k = kv_b[:, : cfg.qk_nope, :].contiguous()  # [H, nope, lora]
        self.w_v = kv_b[:, cfg.qk_nope :, :].contiguous()  # [H, v, lora]
        self.o = L("o_proj")
        self.wq_idx = g("indexer.wq_b.weight")
        self.wk_idx = g("indexer.wk.weight")
        self.wg_idx = g("indexer.index_kpool_compress_gate")
        self.wp_idx = g("indexer.weights_proj.weight")
        self.kn_w = g("indexer.k_norm.weight")
        self.kn_b = g("indexer.k_norm.bias")
        self.ape = g("indexer.index_kpool_compress_ape").float()  # [kpool, hd]
        self.cfg = cfg

    def __call__(self, x: torch.Tensor, cache: MlaCache, dump: dict | None = None) -> torch.Tensor:
        cfg = self.cfg
        t = x.shape[0]
        H, kp, ihd = cfg.num_heads, cfg.idx_kpool, cfg.idx_head_dim
        q_resid = rmsnorm(self.q_a(x), self.q_a_norm, cfg.rms_eps)
        latent = rmsnorm(self.kv_a(x), self.kv_a_norm, cfg.rms_eps)
        q = self.q_b(q_resid).view(t, H, cfg.qk_nope)
        # indexer projections
        q_idx = F.linear(q_resid, self.wq_idx).view(t, cfg.idx_heads, ihd).float()
        k_idx = F.layer_norm(F.linear(x, self.wk_idx).float(), (ihd,), self.kn_w.float(),
                             self.kn_b.float(), 1e-6).to(torch.bfloat16)
        gate = F.linear(x, self.wg_idx)
        w_idx = F.linear(x.float(), self.wp_idx.float())  # fp32 head weights [t, idx_heads]
        start = 0 if cache.latent is None else cache.latent.shape[0]
        cache.latent = _cat(cache.latent, latent)
        cache.idx_k = _cat(cache.idx_k, k_idx)
        cache.idx_gate = _cat(cache.idx_gate, gate)
        total = cache.latent.shape[0]
        npool = total // kp
        # pool keys over complete pools: per-channel softmax of gate + ape over members
        kk = cache.idx_k[: npool * kp].float().view(npool, kp, ihd)
        gg = cache.idx_gate[: npool * kp].float().view(npool, kp, ihd) + self.ape.unsqueeze(0)
        probs = torch.softmax(gg, dim=1).to(torch.bfloat16).float()
        pool_keys = (probs * kk).to(torch.bfloat16).float().sum(1).to(torch.bfloat16).float()
        # pool scores [t, npool]
        sc = torch.einsum("thd,pd->thp", q_idx, pool_keys) * (ihd**-0.5)
        sc = torch.relu(sc)
        sc = (sc * (w_idx * cfg.idx_heads**-0.5).unsqueeze(-1)).sum(1)
        # absorbed query
        q_lat = torch.einsum("thn,hnl->thl", q.float(), self.w_k.float())  # [t, H, lora]
        lat = cache.latent.float()
        select_k = cfg.idx_topk // kp
        outs = []
        sel_dump = []
        for i in range(t):
            pos = start + i
            vis = pos + 1
            ncand = vis // kp
            if ncand > select_k:
                pools = torch.topk(sc[i, :ncand], select_k).indices
                pools = torch.sort(pools).values
                rows = (pools.unsqueeze(-1) * kp + torch.arange(kp, device=x.device)).flatten()
                tail = torch.arange(ncand * kp, vis, device=x.device)
                rows = torch.cat([rows, tail])
            else:
                rows = torch.arange(vis, device=x.device)
            sel_dump.append(rows)
            kvr = lat[rows]  # [S, lora]
            logits = torch.einsum("hl,sl->hs", q_lat[i], kvr) * (cfg.qk_nope**-0.5)
            p = torch.softmax(logits, dim=-1)
            outs.append(p @ kvr)  # [H, lora]
        o_lat = torch.stack(outs, 0)  # [t, H, lora]
        o = torch.einsum("thl,hvl->thv", o_lat, self.w_v.float()).to(torch.bfloat16)
        if dump is not None:
            dump["mla_sel"] = sel_dump
            dump["mla_scores"] = sc
        return self.o(o.reshape(t, H * cfg.v_head))


# ---------------------------------------------------------------------------
# MLP / MoE
# ---------------------------------------------------------------------------


class MLP:
    def __init__(self, ck: Ckpt, prefix: str, cfg: Cfg, device, fake_quant: bool):
        self.gate = Lin(ck, prefix + "gate_proj", device, fake_quant)
        self.up = Lin(ck, prefix + "up_proj", device, fake_quant)
        self.down = Lin(ck, prefix + "down_proj", device, fake_quant)
        self.limit = cfg.swiglu_limit

    def __call__(self, x):
        return self.down(swiglu_clamp(self.gate(x), self.up(x), self.limit))


class MoE:
    def __init__(self, ck: Ckpt, prefix: str, cfg: Cfg, device, fake_quant: bool):
        self.cfg = cfg
        self.router = ck.get(prefix + "gate.weight", device).float()
        self.bias = ck.get(prefix + "gate.e_score_correction_bias", device).float()
        self.shared = MLP(ck, prefix + "shared_experts.", cfg, device, fake_quant)
        E = cfg.n_experts
        ew = lambda e, p: ck.get(f"{prefix}experts.{e}.{p}", device)  # noqa: E731
        self.wg = torch.stack([ew(e, "gate_proj.weight") for e in range(E)])
        self.sg = torch.stack([ew(e, "gate_proj.weight_scale_inv") for e in range(E)])
        self.wu = torch.stack([ew(e, "up_proj.weight") for e in range(E)])
        self.su = torch.stack([ew(e, "up_proj.weight_scale_inv") for e in range(E)])
        self.wd = torch.stack([ew(e, "down_proj.weight") for e in range(E)])
        self.sd = torch.stack([ew(e, "down_proj.weight_scale_inv") for e in range(E)])
        self.fake_quant = fake_quant

    def route(self, x):
        cfg = self.cfg
        logits = x.float() @ self.router.t()
        scores = torch.sigmoid(logits)
        choice = scores + self.bias
        idx = torch.topk(choice, cfg.top_k, dim=-1).indices
        w = scores.gather(1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * cfg.routed_scale
        return idx, w

    def __call__(self, x, dump: dict | None = None):
        idx, w = self.route(x)
        if dump is not None:
            dump["moe_idx"] = idx
            dump["moe_w"] = w
        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        xin = fake_quant_act(x) if self.fake_quant else x
        for e in torch.unique(idx).tolist():
            tok, slot = (idx == e).nonzero(as_tuple=True)
            xe = xin[tok]
            g = F.linear(xe, dequant_block(self.wg[e], self.sg[e]).to(torch.bfloat16))
            u = F.linear(xe, dequant_block(self.wu[e], self.su[e]).to(torch.bfloat16))
            hmid = swiglu_clamp(g, u, self.cfg.swiglu_limit)
            if self.fake_quant:
                hmid = fake_quant_act(hmid)
            y = F.linear(hmid, dequant_block(self.wd[e], self.sd[e]).to(torch.bfloat16))
            out.index_add_(0, tok, y.float() * w[tok, slot].unsqueeze(-1))
        out = out + self.shared(x).float()
        return out.to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass
class ReqCache:
    layers: list = field(default_factory=list)
    length: int = 0


class Layer:
    def __init__(self, ck: Ckpt, i: int, cfg: Cfg, device, fake_quant: bool):
        p = f"{PREFIX}layers.{i}."
        self.i = i
        self.device = device
        self.kind = cfg.layer_types[i]
        self.hc_attn = HC(ck, p + "hc_attn", cfg, device)
        self.hc_ffn = HC(ck, p + "hc_ffn", cfg, device)
        self.in_norm = ck.get(p + "input_layernorm.weight", device)
        self.post_norm = ck.get(p + "post_attention_layernorm.weight", device)
        if self.kind == "linear_attention":
            self.attn = KDA(ck, p + "self_attn.", cfg, device)
        else:
            self.attn = MLA(ck, p + "self_attn.", cfg, device, fake_quant)
        if cfg.mlp_types[i] == "sparse":
            self.mlp = MoE(ck, p + "mlp.", cfg, device, fake_quant)
        else:
            self.mlp = MLP(ck, p + "mlp.", cfg, device, fake_quant)
        self.eps = cfg.rms_eps

    def new_cache(self):
        return KdaCache() if self.kind == "linear_attention" else MlaCache()

    def __call__(self, streams, cache, dump: dict | None = None):
        streams = streams.to(self.device)
        d = {} if dump is not None else None
        post, comb, x = self.hc_attn.pre(streams)
        x = rmsnorm(x, self.in_norm, self.eps)
        if d is not None:
            d["attn_in"] = x
        a = self.attn(x, cache, d)
        if d is not None:
            d["attn_out"] = a
        streams = HC.post(a, streams, post, comb)
        post, comb, x = self.hc_ffn.pre(streams)
        x = rmsnorm(x, self.post_norm, self.eps)
        if d is not None:
            d["mlp_in"] = x
        m = self.mlp(x, d) if isinstance(self.mlp, MoE) else self.mlp(x)
        if d is not None:
            d["mlp_out"] = m
        streams = HC.post(m, streams, post, comb)
        if d is not None:
            d["streams"] = streams
            dump[self.i] = d
        return streams


class RefModel:
    def __init__(self, path: str, devices: list, fake_quant: bool = False, num_layers=None):
        self.cfg = cfg = Cfg.load(path)
        ck = Ckpt(path)
        n = cfg.num_layers if num_layers is None else num_layers
        self.devices = devices
        self.dev0 = devices[0]
        self.devN = devices[-1]
        self.embed = ck.get(PREFIX + "embed_tokens.weight", self.dev0)
        self.layers = []
        for i in range(n):
            dev = devices[i * len(devices) // n]
            self.layers.append(Layer(ck, i, cfg, dev, fake_quant))
            print(f"loaded layer {i} on {dev}", flush=True)
        self.norm = ck.get(PREFIX + "norm.weight", self.devN)
        self.lm_head = ck.get("lm_head.weight", self.devN)

    def new_cache(self) -> ReqCache:
        return ReqCache(layers=[layer.new_cache() for layer in self.layers])

    @torch.no_grad()
    def forward(self, ids: list, cache: ReqCache, dump: dict | None = None, all_logits=False):
        x = self.embed[torch.tensor(ids, device=self.dev0)]
        streams = x.unsqueeze(1).expand(-1, self.cfg.hc_mult, -1).contiguous()
        if dump is not None:
            dump["embed"] = x
        for layer, c in zip(self.layers, cache.layers):
            streams = layer(streams, c, dump)
        h = streams.to(self.devN).float().mean(1).to(torch.bfloat16)
        h = rmsnorm(h, self.norm, self.cfg.rms_eps)
        if dump is not None:
            dump["final_hidden"] = h
        if not all_logits:
            h = h[-1:]
        logits = F.linear(h.float(), self.lm_head.float())
        cache.length += len(ids)
        return logits

    @torch.no_grad()
    def generate(self, ids: list, max_new: int, eos: set, stream_cb=None) -> list:
        cache = self.new_cache()
        out = []
        logits = self.forward(ids, cache)
        for _ in range(max_new):
            tok = int(logits[-1].argmax())
            out.append(tok)
            if stream_cb:
                stream_cb(tok)
            if tok in eos:
                break
            logits = self.forward([tok], cache)
        return out
