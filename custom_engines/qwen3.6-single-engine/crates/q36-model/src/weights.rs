// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Model weights: load the BF16 HF checkpoint, prepare kernel-ready formats with the areas' `prepare_*`
//! entry points (MXFP8 quantization, layout changes), keep BF16 tensors that stay BF16.
//!
//! All prepared weights live in one device arena. BF16 checkpoint tensors that need preparation are first
//! uploaded into a device staging buffer (two buffers alternate so the reads of layer L+1 overlap the prepare
//! kernels of layer L).

use std::path::Path;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use q36_cuda::{DevPtr, DeviceBuffer, Event, Stream};
use q36k as qk;

use crate::config::*;
use crate::safetensors::{Checkpoint, TensorInfo, Upload, Uploader};

const ALIGN: usize = 256;

/// Routed-expert weight format (`--expert-quant`). The routed-expert activations are MXFP8 in both; the shared
/// expert, attention, GDN, lm_head and the MTP layer's non-routed weights keep their formats.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpertQuant {
    /// e4m3 + E8M0 scale per 32 (vLLM's format).
    #[default]
    Mxfp8,
    /// OCP MXFP4: e2m1 + E8M0 scale per 32, round-to-nearest from the BF16 checkpoint (trtllm-gen MxE2m1 x
    /// MxE4m3 kernels).
    Mxfp4A8,
}

impl ExpertQuant {
    /// The q36k routed-expert format.
    pub fn kernel_quant(self) -> qk::moe::Quant {
        match self {
            ExpertQuant::Mxfp8 => qk::moe::Quant::Mxfp8,
            ExpertQuant::Mxfp4A8 => qk::moe::Quant::Mxfp4,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ExpertQuant::Mxfp8 => "mxfp8",
            ExpertQuant::Mxfp4A8 => "mxfp4-a8",
        }
    }

    /// Per-target-layer formats: `self` everywhere except the target layers in `mxfp8_layers`, which keep MXFP8
    /// experts (`--expert-mxfp8-layers`; only meaningful with a non-MXFP8 `self`).
    pub fn per_layer(self, mxfp8_layers: &[usize]) -> Result<Vec<ExpertQuant>> {
        ensure!(
            mxfp8_layers.is_empty() || self != ExpertQuant::Mxfp8,
            "--expert-mxfp8-layers needs a non-mxfp8 --expert-quant"
        );
        let mut v = vec![self; LAYERS];
        for &l in mxfp8_layers {
            ensure!(l < LAYERS, "--expert-mxfp8-layers: layer {l} out of range 0..{LAYERS}");
            ensure!(v[l] != ExpertQuant::Mxfp8, "--expert-mxfp8-layers: layer {l} listed twice");
            v[l] = ExpertQuant::Mxfp8;
        }
        Ok(v)
    }

    /// Log form of per-layer formats: the majority format, plus the layers in the other one.
    pub fn describe(per_layer: &[ExpertQuant]) -> String {
        let n8 = per_layer.iter().filter(|&&q| q == ExpertQuant::Mxfp8).count();
        let base = if 2 * n8 > per_layer.len() { ExpertQuant::Mxfp8 } else { ExpertQuant::Mxfp4A8 };
        let other: Vec<String> =
            per_layer.iter().enumerate().filter(|&(_, &q)| q != base).map(|(l, _)| l.to_string()).collect();
        if other.is_empty() {
            base.name().to_string()
        } else {
            let o = if base == ExpertQuant::Mxfp8 { ExpertQuant::Mxfp4A8 } else { ExpertQuant::Mxfp8 };
            format!("{} ({} in layers {})", base.name(), o.name(), other.join(","))
        }
    }
}

impl std::str::FromStr for ExpertQuant {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "mxfp8" => Ok(ExpertQuant::Mxfp8),
            "mxfp4-a8" => Ok(ExpertQuant::Mxfp4A8),
            _ => Err(format!("unknown expert quant {s:?} (mxfp8 | mxfp4-a8)")),
        }
    }
}

/// MXFP8 linear weight (N x K): e4m3 data + opaque scale buffer.
#[derive(Clone, Copy, Debug)]
pub struct Mx {
    pub wq: DevPtr,
    pub wsf: DevPtr,
    pub n: usize,
    pub k: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct GdnW {
    /// in_proj_qkvz MXFP8 [12288, 2048] = rows [in_proj_qkv; in_proj_z].
    pub qkvz: Mx,
    /// in_proj_ba BF16 [64, 2048] = rows [in_proj_b; in_proj_a].
    pub ba: DevPtr,
    /// gdn::prepare_layer output.
    pub params: DevPtr,
    pub out: Mx,
}

#[derive(Clone, Copy, Debug)]
pub struct AttnW {
    /// Fused qkv MXFP8 [9216, 2048] = rows [q_proj 8192; k_proj 512; v_proj 512].
    pub qkv: Mx,
    /// BF16 [256] Gemma weights (raw HF).
    pub q_norm: DevPtr,
    pub k_norm: DevPtr,
    pub o: Mx,
}

#[derive(Clone, Copy, Debug)]
pub struct MoeW {
    /// Router BF16 [256, 2048].
    pub gate: DevPtr,
    /// Shared-expert gate BF16 [1, 2048].
    pub shared_gate: DevPtr,
    /// Routed experts, format `quant`, opaque moe::prepare_* layouts.
    pub quant: qk::moe::Quant,
    /// w13/w2 also hold the shared expert as expert `EXPERTS` (after the routed ones; moe::RouteSrc::GateShared).
    pub shared_fold: bool,
    pub w13: DevPtr,
    pub w13_sf: DevPtr,
    pub w2: DevPtr,
    pub w2_sf: DevPtr,
    /// Shared expert MXFP8 gate_up [1024, 2048] = rows [gate_proj; up_proj], down [2048, 512].
    pub sh_gate_up: Mx,
    pub sh_down: Mx,
    /// Not a weight: int32 [moe::HIST_INTS] (zeroed at load), the experts of this layer's last folded MoE call
    /// (moe::forward with RouteSrc::GateShared), read by the next call's L2 prefetch (moe::prefetch_hist).
    pub hist: DevPtr,
}

#[derive(Clone, Copy, Debug)]
pub enum Mixer {
    Gdn(GdnW),
    Attn(AttnW),
}

#[derive(Clone, Copy, Debug)]
pub struct LayerW {
    pub in_norm: DevPtr,
    pub post_norm: DevPtr,
    pub mixer: Mixer,
    pub moe: MoeW,
}

#[derive(Clone, Copy, Debug)]
pub struct MtpW {
    pub pre_fc_norm_embedding: DevPtr,
    pub pre_fc_norm_hidden: DevPtr,
    /// BF16 [2048, 4096].
    pub fc: DevPtr,
    pub layer: LayerW,
    pub norm: DevPtr,
}

/// Token ids of the MTP draft lm_head's logit columns: column c < `split` is token c, column c >= `split` is token
/// `base + c - split`; `n` columns. The full vocabulary is `split = base = n = VOCAB`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftVocab {
    pub split: usize,
    pub base: usize,
    pub n: usize,
}

impl DraftVocab {
    pub const FULL: DraftVocab = DraftVocab { split: VOCAB, base: VOCAB, n: VOCAB };

    /// Vocabulary subset chosen from the tokenizer alone: the first `prefix` ids of the byte-level BPE vocabulary
    /// (ids follow merge rank, i.e. the tokenizer's training-corpus frequency order) plus the tokenizer's added
    /// tokens (chat / tool-call / special tokens, at the end of the id range), padded to whole 128-row tiles with
    /// the ids that follow them. `prefix` = 0 or >= the first added id: full vocabulary.
    pub fn from_tokenizer(model_dir: &Path, prefix: usize) -> Result<Self> {
        if prefix == 0 {
            return Ok(Self::FULL);
        }
        let path = model_dir.join("tokenizer.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        let tok: serde_json::Value = serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
        let ids: Vec<usize> = tok["added_tokens"]
            .as_array()
            .context("tokenizer.json: no added_tokens")?
            .iter()
            .map(|t| t["id"].as_u64().map(|v| v as usize).context("tokenizer.json: added token without id"))
            .collect::<Result<_>>()?;
        let (lo, hi) = (*ids.iter().min().context("no added tokens")?, *ids.iter().max().unwrap());
        if prefix >= lo {
            return Ok(Self::FULL);
        }
        ensure!(prefix.is_multiple_of(128), "draft vocabulary prefix {prefix} is not a multiple of 128");
        let tail = (hi + 1 - lo).div_ceil(128) * 128;
        ensure!(lo + tail <= VOCAB, "added tokens {lo}..={hi} do not fit the {VOCAB}-row lm_head");
        Ok(Self { split: prefix, base: lo, n: prefix + tail })
    }
}

/// MXFP8 lm_head rows for the MTP draft passes: the rows of `vocab`'s columns (the full vocabulary also serves a
/// non-BF16 `--target-lm-head`).
#[derive(Clone, Copy, Debug)]
pub struct DraftHead {
    pub w: Mx,
    pub vocab: DraftVocab,
}

/// NVFP4 full-vocabulary lm_head for the MTP draft passes (draft-only precision, `gemm::nvfp4_head`) and for
/// small target lm_head calls with `--target-lm-head nvfp4`: e2m1 elements, e4m3 scales per 16 K elements, fp32
/// scales per row, in kernel order.
#[derive(Clone, Copy, Debug)]
pub struct Fp4Head {
    pub wq: DevPtr,
    pub wsf: DevPtr,
    pub row_scale: DevPtr,
}

pub struct Weights {
    _arena: DeviceBuffer,
    pub arena_bytes: usize,
    pub embed: DevPtr,
    pub lm_head: DevPtr,
    /// MXFP8 lm_head (rows of a draft vocabulary) for the MTP draft passes and an MXFP8 / NVFP4 target lm_head, if
    /// enabled at load.
    pub draft_head: Option<DraftHead>,
    /// NVFP4 lm_head for the MTP draft passes and an NVFP4 target lm_head, if enabled at load.
    pub draft_head_fp4: Option<Fp4Head>,
    pub final_norm: DevPtr,
    pub layers: Vec<LayerW>,
    pub mtp: MtpW,
    /// Format of each target layer's routed-expert weights.
    pub expert_quant: Vec<ExpertQuant>,
    /// Format of the MTP layer's routed-expert weights (draft-only precision when it differs).
    pub mtp_expert_quant: ExpertQuant,
    pub load_seconds: f64,
    pub bytes_read: u64,
}

/// Sizes of the opaque prepared formats (queried from the kernel library).
struct Sizes {
    gdn_params: usize,
    moe_quant: qk::moe::Quant,
    /// The routed-expert tensors get one more expert: the shared expert, folded (MXFP8 experts only).
    shared_fold: bool,
    w13: usize,
    w13_sf: usize,
    w2: usize,
    w2_sf: usize,
}

fn mx_bytes(n: usize, k: usize) -> (usize, usize) {
    (qk::gemm::mxfp8_weight_bytes(n as i64, k as i64), qk::gemm::mxfp8_weight_sf_bytes(n as i64, k as i64))
}

/// Bump allocator: first pass counts, second pass hands out addresses in the same order.
struct Arena {
    base: DevPtr,
    off: usize,
}
impl Arena {
    fn take(&mut self, bytes: usize) -> DevPtr {
        let p = self.base.add(self.off);
        self.off += bytes.div_ceil(ALIGN) * ALIGN;
        p
    }
    fn mx(&mut self, n: usize, k: usize) -> Mx {
        let (a, b) = mx_bytes(n, k);
        Mx { wq: self.take(a), wsf: self.take(b), n, k }
    }
}

const BF16: usize = 2;

fn alloc_layer(a: &mut Arena, attn: bool, s: &Sizes) -> LayerW {
    let in_norm = a.take(HIDDEN * BF16);
    let post_norm = a.take(HIDDEN * BF16);
    let mixer = if attn {
        Mixer::Attn(AttnW {
            qkv: a.mx(QKV_PROJ, HIDDEN),
            q_norm: a.take(HEAD_DIM * BF16),
            k_norm: a.take(HEAD_DIM * BF16),
            o: a.mx(HIDDEN, ATTN_OUT_IN),
        })
    } else {
        Mixer::Gdn(GdnW {
            qkvz: a.mx(GDN_QKVZ, HIDDEN),
            ba: a.take(GDN_BA * HIDDEN * BF16),
            params: a.take(s.gdn_params),
            out: a.mx(HIDDEN, GDN_VALUE_DIM),
        })
    };
    let moe = MoeW {
        gate: a.take(EXPERTS * HIDDEN * BF16),
        shared_gate: a.take(HIDDEN * BF16),
        quant: s.moe_quant,
        shared_fold: s.shared_fold,
        w13: a.take(s.w13),
        w13_sf: a.take(s.w13_sf),
        w2: a.take(s.w2),
        w2_sf: a.take(s.w2_sf),
        sh_gate_up: a.mx(2 * SHARED_INTER, HIDDEN),
        sh_down: a.mx(HIDDEN, SHARED_INTER),
        hist: a.take(qk::moe::HIST_INTS as usize * 4),
    };
    LayerW { in_norm, post_norm, mixer, moe }
}

struct Layout {
    embed: DevPtr,
    lm_head: DevPtr,
    draft_head: Option<DraftHead>,
    final_norm: DevPtr,
    layers: Vec<LayerW>,
    mtp: MtpW,
    draft_head_fp4: Option<Fp4Head>,
}

/// `s`: sizes of each target layer (by its routed-expert format).
fn alloc_all(a: &mut Arena, s: &[&Sizes], s_mtp: &Sizes, draft_vocab: Option<DraftVocab>, draft_fp4: bool) -> Layout {
    let embed = a.take(VOCAB * HIDDEN * BF16);
    let lm_head = a.take(VOCAB * HIDDEN * BF16);
    let draft_head = draft_vocab.map(|vocab| DraftHead { w: a.mx(vocab.n, HIDDEN), vocab });
    let draft_head_fp4 = draft_fp4.then(|| {
        let (n, k) = (VOCAB as i64, HIDDEN as i64);
        let (wq, wsf) = (qk::gemm::nvfp4_head_weight_bytes(n, k), qk::gemm::nvfp4_head_sf_bytes(n, k));
        Fp4Head { wq: a.take(wq), wsf: a.take(wsf), row_scale: a.take(VOCAB * 4) }
    });
    let final_norm = a.take(HIDDEN * BF16);
    let layers = (0..LAYERS).map(|i| alloc_layer(a, is_attn_layer(i), s[i])).collect();
    let mtp = MtpW {
        pre_fc_norm_embedding: a.take(HIDDEN * BF16),
        pre_fc_norm_hidden: a.take(HIDDEN * BF16),
        fc: a.take(HIDDEN * 2 * HIDDEN * BF16),
        layer: alloc_layer(a, true, s_mtp),
        norm: a.take(HIDDEN * BF16),
    };
    Layout { embed, lm_head, draft_head, final_norm, layers, mtp, draft_head_fp4 }
}

/// Work for one layer: direct BF16 uploads into the arena plus staged tensors that prepare kernels consume.
struct Group<'a> {
    direct: Vec<Upload<'a>>,
    staged: Vec<(&'a TensorInfo, usize)>, // tensor, offset in staging
    staged_bytes: usize,
}

impl<'a> Group<'a> {
    fn new() -> Self {
        Self { direct: vec![], staged: vec![], staged_bytes: 0 }
    }
    fn stage(&mut self, t: &'a TensorInfo) -> usize {
        let off = self.staged_bytes;
        self.staged.push((t, off));
        self.staged_bytes += t.bytes.div_ceil(ALIGN) * ALIGN;
        off
    }
}

/// Prepare calls recorded per group and issued after its staging upload completes.
enum Prep {
    MxRows { w: Mx, src: usize, row_begin: usize, rows: usize },
    Moe13 { quant: qk::moe::Quant, w: DevPtr, sf: DevPtr, src: usize, experts: usize },
    Moe2 { quant: qk::moe::Quant, w: DevPtr, sf: DevPtr, src: usize, experts: usize },
    GdnParams { params: DevPtr, conv: usize, a_log: usize, dt_bias: usize, norm: usize },
}

fn layer_group<'a>(
    ck: &'a Checkpoint,
    p: &str,
    l: &LayerW,
    g: &mut Group<'a>,
    preps: &mut Vec<Prep>,
) -> Result<()> {
    g.direct.push(Upload { t: ck.bf16(&format!("{p}input_layernorm.weight"), &[HIDDEN])?, dst: l.in_norm });
    g.direct.push(Upload { t: ck.bf16(&format!("{p}post_attention_layernorm.weight"), &[HIDDEN])?, dst: l.post_norm });
    let mx_rows = |g: &mut Group<'a>, preps: &mut Vec<Prep>, w: Mx, name: String, rows: usize, row_begin: usize| {
        let t = ck.bf16(&name, &[rows, w.k])?;
        let src = g.stage(t);
        preps.push(Prep::MxRows { w, src, row_begin, rows });
        anyhow::Ok(())
    };
    match &l.mixer {
        Mixer::Gdn(m) => {
            let la = format!("{p}linear_attn.");
            mx_rows(g, preps, m.qkvz, format!("{la}in_proj_qkv.weight"), GDN_CONV_DIM, 0)?;
            mx_rows(g, preps, m.qkvz, format!("{la}in_proj_z.weight"), GDN_VALUE_DIM, GDN_CONV_DIM)?;
            mx_rows(g, preps, m.out, format!("{la}out_proj.weight"), HIDDEN, 0)?;
            let half = GDN_V_HEADS * HIDDEN * BF16;
            g.direct.push(Upload { t: ck.bf16(&format!("{la}in_proj_b.weight"), &[GDN_V_HEADS, HIDDEN])?, dst: m.ba });
            g.direct
                .push(Upload { t: ck.bf16(&format!("{la}in_proj_a.weight"), &[GDN_V_HEADS, HIDDEN])?, dst: m.ba.add(half) });
            let conv = g.stage(ck.bf16(&format!("{la}conv1d.weight"), &[GDN_CONV_DIM, 1, GDN_CONV_K])?);
            let a_log = g.stage(ck.bf16(&format!("{la}A_log"), &[GDN_V_HEADS])?);
            let dt_bias = g.stage(ck.bf16(&format!("{la}dt_bias"), &[GDN_V_HEADS])?);
            let norm = g.stage(ck.bf16(&format!("{la}norm.weight"), &[GDN_HEAD_DIM])?);
            preps.push(Prep::GdnParams { params: m.params, conv, a_log, dt_bias, norm });
        }
        Mixer::Attn(m) => {
            let sa = format!("{p}self_attn.");
            mx_rows(g, preps, m.qkv, format!("{sa}q_proj.weight"), Q_PROJ, 0)?;
            mx_rows(g, preps, m.qkv, format!("{sa}k_proj.weight"), KV_PROJ, Q_PROJ)?;
            mx_rows(g, preps, m.qkv, format!("{sa}v_proj.weight"), KV_PROJ, Q_PROJ + KV_PROJ)?;
            mx_rows(g, preps, m.o, format!("{sa}o_proj.weight"), HIDDEN, 0)?;
            g.direct.push(Upload { t: ck.bf16(&format!("{sa}q_norm.weight"), &[HEAD_DIM])?, dst: m.q_norm });
            g.direct.push(Upload { t: ck.bf16(&format!("{sa}k_norm.weight"), &[HEAD_DIM])?, dst: m.k_norm });
        }
    }
    let mp = format!("{p}mlp.");
    let moe = &l.moe;
    g.direct.push(Upload { t: ck.bf16(&format!("{mp}gate.weight"), &[EXPERTS, HIDDEN])?, dst: moe.gate });
    g.direct.push(Upload { t: ck.bf16(&format!("{mp}shared_expert_gate.weight"), &[1, HIDDEN])?, dst: moe.shared_gate });
    let gu = g.stage(ck.bf16(&format!("{mp}experts.gate_up_proj"), &[EXPERTS, 2 * EXPERT_INTER, HIDDEN])?);
    preps.push(Prep::Moe13 { quant: moe.quant, w: moe.w13, sf: moe.w13_sf, src: gu, experts: EXPERTS });
    let dn = g.stage(ck.bf16(&format!("{mp}experts.down_proj"), &[EXPERTS, HIDDEN, EXPERT_INTER])?);
    preps.push(Prep::Moe2 { quant: moe.quant, w: moe.w2, sf: moe.w2_sf, src: dn, experts: EXPERTS });
    let sh_g = g.stage(ck.bf16(&format!("{mp}shared_expert.gate_proj.weight"), &[SHARED_INTER, HIDDEN])?);
    let sh_u = g.stage(ck.bf16(&format!("{mp}shared_expert.up_proj.weight"), &[SHARED_INTER, HIDDEN])?);
    let sh_d = g.stage(ck.bf16(&format!("{mp}shared_expert.down_proj.weight"), &[HIDDEN, SHARED_INTER])?);
    preps.push(Prep::MxRows { w: moe.sh_gate_up, src: sh_g, row_begin: 0, rows: SHARED_INTER });
    preps.push(Prep::MxRows { w: moe.sh_gate_up, src: sh_u, row_begin: SHARED_INTER, rows: SHARED_INTER });
    preps.push(Prep::MxRows { w: moe.sh_down, src: sh_d, row_begin: 0, rows: HIDDEN });
    if moe.shared_fold {
        // The shared expert as expert EXPERTS of the routed tensors: gate_up = [gate_proj; up_proj] (staged back to
        // back), same shapes as a routed expert.
        ensure!(SHARED_INTER == EXPERT_INTER && sh_u == sh_g + SHARED_INTER * HIDDEN * BF16, "shared expert fold layout");
        let (q, e, h, i) = (moe.quant, EXPERTS as i64, HIDDEN as i64, EXPERT_INTER as i64);
        let at = |p: DevPtr, bytes: usize| p.add(bytes);
        preps.push(Prep::Moe13 {
            quant: q,
            w: at(moe.w13, qk::moe::w13_bytes(e, h, i, q)),
            sf: at(moe.w13_sf, qk::moe::w13_sf_bytes(e, h, i)),
            src: sh_g,
            experts: 1,
        });
        preps.push(Prep::Moe2 {
            quant: q,
            w: at(moe.w2, qk::moe::w2_bytes(e, h, i, q)),
            sf: at(moe.w2_sf, qk::moe::w2_sf_bytes(e, h, i)),
            src: sh_d,
            experts: 1,
        });
    }
    Ok(())
}

/// q36k's view of a device address.
fn dp(p: DevPtr) -> qk::DevPtr {
    qk::DevPtr::new(p.0)
}

fn run_preps(preps: &[Prep], staging: DevPtr, s: &Stream) -> Result<()> {
    let st = qk::Stream::from_raw(s.raw());
    let at = |o: usize| dp(staging.add(o));
    for p in preps {
        match *p {
            Prep::MxRows { w, src, row_begin, rows } => unsafe {
                qk::gemm::prepare_mxfp8_weight_rows(
                    dp(w.wq),
                    dp(w.wsf),
                    at(src),
                    w.n as i64,
                    w.k as i64,
                    row_begin as i64,
                    rows as i64,
                    st,
                )?
            },
            Prep::Moe13 { quant, w, sf, src, experts } => unsafe {
                qk::moe::prepare_w13(
                    dp(w),
                    dp(sf),
                    at(src),
                    experts as i64,
                    HIDDEN as i64,
                    EXPERT_INTER as i64,
                    quant,
                    st,
                )?
            },
            Prep::Moe2 { quant, w, sf, src, experts } => unsafe {
                qk::moe::prepare_w2(dp(w), dp(sf), at(src), experts as i64, HIDDEN as i64, EXPERT_INTER as i64, quant, st)?
            },
            Prep::GdnParams { params, conv, a_log, dt_bias, norm } => unsafe {
                qk::gdn::prepare_layer(dp(params), at(conv), at(a_log), at(dt_bias), at(norm), st)?
            },
        }
    }
    Ok(())
}

impl Weights {
    /// `draft_vocab`: also prepare an MXFP8 lm_head over these columns (MTP draft logits). `draft_fp4`: also prepare
    /// an NVFP4 full-vocabulary lm_head ([`Fp4Head`]). `expert_quant` (one per target layer, [`ExpertQuant::per_layer`])
    /// / `mtp_expert_quant`: format of the routed experts of the target layers / of the MTP layer. `shared_fold`: also
    /// store the shared expert as one more routed expert in the MoE layers with MXFP8 experts (an extra 3.2 MB per
    /// layer; `MoeW::shared_fold`), with `shared_fold_fp4` also in the MXFP4 layers (an MXFP4 copy, 1.6 MB).
    pub fn load(
        ck: &Checkpoint,
        threads: usize,
        draft_vocab: Option<DraftVocab>,
        draft_fp4: bool,
        expert_quant: &[ExpertQuant],
        mtp_expert_quant: ExpertQuant,
        shared_fold: bool,
        shared_fold_fp4: bool,
        s: &Stream,
    ) -> Result<Self> {
        let t0 = Instant::now();
        qk::gemm::init()?;
        qk::moe::init()?;
        let (h, i) = (HIDDEN as i64, EXPERT_INTER as i64);
        let sizes = |q: qk::moe::Quant| {
            let fold = shared_fold && (q == qk::moe::Quant::Mxfp8 || shared_fold_fp4);
            let e = (EXPERTS + usize::from(fold)) as i64;
            Sizes {
                gdn_params: qk::gdn::LAYER_PARAMS_BYTES,
                moe_quant: q,
                shared_fold: fold,
                w13: qk::moe::w13_bytes(e, h, i, q),
                w13_sf: qk::moe::w13_sf_bytes(e, h, i),
                w2: qk::moe::w2_bytes(e, h, i, q),
                w2_sf: qk::moe::w2_sf_bytes(e, h, i),
            }
        };
        ensure!(expert_quant.len() == LAYERS, "{} target-layer expert formats for {LAYERS} layers", expert_quant.len());
        let (s8, s4) = (sizes(qk::moe::Quant::Mxfp8), sizes(qk::moe::Quant::Mxfp4));
        let pick = |q: ExpertQuant| match q {
            ExpertQuant::Mxfp8 => &s8,
            ExpertQuant::Mxfp4A8 => &s4,
        };
        let (sizes, sizes_mtp): (Vec<&Sizes>, _) = (expert_quant.iter().map(|&q| pick(q)).collect(), pick(mtp_expert_quant));
        let mut count = Arena { base: DevPtr(0), off: 0 };
        alloc_all(&mut count, &sizes, sizes_mtp, draft_vocab, draft_fp4);
        let arena_bytes = count.off;
        let arena = DeviceBuffer::alloc(arena_bytes).context("weight arena")?;
        let mut a = Arena { base: arena.ptr(), off: 0 };
        let lay = alloc_all(&mut a, &sizes, sizes_mtp, draft_vocab, draft_fp4);

        // Groups: globals first, then each target layer, then MTP.
        let mut groups: Vec<(Group, Vec<Prep>)> = Vec::new();
        let mut g0 = Group::new();
        g0.direct.push(Upload { t: ck.bf16("model.language_model.embed_tokens.weight", &[VOCAB, HIDDEN])?, dst: lay.embed });
        g0.direct.push(Upload { t: ck.bf16("lm_head.weight", &[VOCAB, HIDDEN])?, dst: lay.lm_head });
        g0.direct.push(Upload { t: ck.bf16("model.language_model.norm.weight", &[HIDDEN])?, dst: lay.final_norm });
        g0.direct.push(Upload { t: ck.bf16("mtp.pre_fc_norm_embedding.weight", &[HIDDEN])?, dst: lay.mtp.pre_fc_norm_embedding });
        g0.direct.push(Upload { t: ck.bf16("mtp.pre_fc_norm_hidden.weight", &[HIDDEN])?, dst: lay.mtp.pre_fc_norm_hidden });
        g0.direct.push(Upload { t: ck.bf16("mtp.fc.weight", &[HIDDEN, 2 * HIDDEN])?, dst: lay.mtp.fc });
        g0.direct.push(Upload { t: ck.bf16("mtp.norm.weight", &[HIDDEN])?, dst: lay.mtp.norm });
        groups.push((g0, vec![]));
        for (li, l) in lay.layers.iter().enumerate() {
            let (mut g, mut p) = (Group::new(), Vec::new());
            layer_group(ck, &layer_prefix(li), l, &mut g, &mut p)?;
            groups.push((g, p));
        }
        let (mut g, mut p) = (Group::new(), Vec::new());
        layer_group(ck, MTP_LAYER_PREFIX, &lay.mtp.layer, &mut g, &mut p)?;
        groups.push((g, p));

        let stage_bytes = groups.iter().map(|(g, _)| g.staged_bytes).max().unwrap_or(0);
        let staging = [DeviceBuffer::alloc(stage_bytes)?, DeviceBuffer::alloc(stage_bytes)?];
        let done = [Event::new(false)?, Event::new(false)?];
        let up = Uploader::new(threads, 32 << 20)?;
        for (gi, (g, preps)) in groups.iter().enumerate() {
            let b = gi & 1;
            if gi >= 2 {
                done[b].synchronize()?; // prepares that read this staging buffer are finished
            }
            let mut jobs: Vec<Upload> = g.direct.iter().map(|u| Upload { t: u.t, dst: u.dst }).collect();
            jobs.extend(g.staged.iter().map(|&(t, o)| Upload { t, dst: staging[b].ptr().add(o) }));
            up.run(ck, &jobs)?;
            run_preps(preps, staging[b].ptr(), s)?;
            done[b].record(s)?;
        }
        if let Some(DraftHead { w, vocab }) = lay.draft_head {
            // Columns [0, split) = rows [0, split), the rest = rows [base, base + n - split) of lm_head.
            let row = |id: usize| dp(lay.lm_head.add(id * HIDDEN * BF16));
            for (begin, src, rows) in [(0, 0, vocab.split), (vocab.split, vocab.base, vocab.n - vocab.split)] {
                if rows > 0 {
                    unsafe {
                        qk::gemm::prepare_mxfp8_weight_rows(
                            dp(w.wq),
                            dp(w.wsf),
                            row(src),
                            vocab.n as i64,
                            HIDDEN as i64,
                            begin as i64,
                            rows as i64,
                            qk::Stream::from_raw(s.raw()),
                        )?
                    };
                }
            }
        }
        if let Some(h) = lay.draft_head_fp4 {
            unsafe {
                qk::gemm::prepare_nvfp4_head_rows(
                    dp(h.wq),
                    dp(h.wsf),
                    dp(h.row_scale),
                    dp(lay.lm_head),
                    VOCAB as i64,
                    HIDDEN as i64,
                    0,
                    VOCAB as i64,
                    qk::Stream::from_raw(s.raw()),
                )?
            };
        }
        for l in lay.layers.iter().chain(std::iter::once(&lay.mtp.layer)) {
            unsafe { s.memset(l.moe.hist, 0, qk::moe::HIST_INTS as usize * 4)? };
        }
        s.synchronize()?;
        q36_cuda::last_error()?;
        let bytes_read = up.bytes.load(std::sync::atomic::Ordering::Relaxed);
        ensure!(a.off == arena_bytes);
        Ok(Self {
            _arena: arena,
            arena_bytes,
            embed: lay.embed,
            lm_head: lay.lm_head,
            draft_head: lay.draft_head,
            draft_head_fp4: lay.draft_head_fp4,
            final_norm: lay.final_norm,
            layers: lay.layers,
            mtp: lay.mtp,
            expert_quant: expert_quant.to_vec(),
            mtp_expert_quant,
            load_seconds: t0.elapsed().as_secs_f64(),
            bytes_read,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::ExpertQuant::{Mxfp4A8, Mxfp8};
    use super::*;

    #[test]
    fn per_layer_formats() {
        assert_eq!(Mxfp8.per_layer(&[]).unwrap(), vec![Mxfp8; LAYERS]);
        assert_eq!(Mxfp4A8.per_layer(&[]).unwrap(), vec![Mxfp4A8; LAYERS]);
        let v = Mxfp4A8.per_layer(&[39, 0, 21]).unwrap();
        for (l, q) in v.iter().enumerate() {
            assert_eq!(*q, if [0, 21, 39].contains(&l) { Mxfp8 } else { Mxfp4A8 }, "layer {l}");
        }
        assert_eq!(ExpertQuant::describe(&v), "mxfp4-a8 (mxfp8 in layers 0,21,39)");
        assert_eq!(ExpertQuant::describe(&vec![Mxfp8; LAYERS]), "mxfp8");
        let all: Vec<usize> = (0..LAYERS).collect();
        assert_eq!(Mxfp4A8.per_layer(&all).unwrap(), vec![Mxfp8; LAYERS]);
        assert!(Mxfp8.per_layer(&[3]).is_err(), "mxfp8 layers need a non-mxfp8 base");
        assert!(Mxfp4A8.per_layer(&[LAYERS]).is_err(), "out of range");
        assert!(Mxfp4A8.per_layer(&[5, 5]).is_err(), "duplicate");
    }
}
