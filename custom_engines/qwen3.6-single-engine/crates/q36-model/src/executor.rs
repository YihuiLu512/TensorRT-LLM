// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Model executor: owns device memory (weights, caches, workspace) and runs one [`StepPlan`] per call:
//! cache ops, slot initialization, target forward, sampling / draft verification, MTP draft loop.
//!
//! No host round trip inside a step: all metadata that depends on the sampler output (MTP rows, draft positions)
//! is completed on the device, so decode-only steps replay CUDA graphs. MTP drafts never leave the device (a
//! per-slot buffer feeds the next step's verify rows), so `execute` returns as soon as the sampler's committed
//! tokens are on the host: the caller updates the scheduler and prepares the next step while the GPU still runs
//! this step's MTP draft loop. Metadata arenas, staging and result buffers alternate between consecutive steps.

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use q36_cuda::{DevPtr, DeviceBuffer, DeviceInfo, LocalizedBuffer, PinnedBuffer, RegisteredHostBuffer, Stream};
use q36k as qk;
use q36_sched::{CacheConfig, CacheOp, GdnInit, SeqResult, StepPlan, StepResult, WorkKind};

use crate::config::*;
use crate::forward::{decode_dl, Batch, DecodeAttn, Fwd, GdnDecode, MoeOpts, MtpRows, Pools};
use crate::memory::*;
use crate::meta::MetaArena;
use crate::rubikv::RubiKv;
use crate::safetensors::Checkpoint;
use crate::weights::{DraftHead, DraftVocab, Fp4Head, Weights};
use crate::workspace::Workspace;

/// Bytes of one page of one FP4-V side pool (`--kv-dtype fp8_k8v4pt`).
const V4_PAGE: usize = qk::attn::V4PT_PAGE_BYTES;

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub model_dir: PathBuf,
    pub max_model_len: usize,
    pub gpu_memory_utilization: f64,
    /// Max sequences per step (decode batch); clamped to `max_running`.
    pub max_seqs: usize,
    /// Max resident sequences = GDN state slots + sampler state rows (the scheduler admits at most this many).
    pub max_running: usize,
    pub max_step_tokens: usize,
    pub num_spec: usize,
    /// Pinned host offload tier (KV pages + GDN checkpoints), bytes.
    pub host_cache_bytes: usize,
    pub cuda_graphs: bool,
    /// Decode graphs of decode-only steps of up to this many sequences are captured at engine start, one per KV-split
    /// key a length skew can give (`precapture_batches`; 0 = all on first use).
    pub graph_precapture_max_b: usize,
    /// Above `graph_precapture_max_b` and up to this many sequences (clamped to `max_seqs`), the graph of the
    /// equal-length key (max/mean KV within the split policy's bound) is captured at start too; others on first use.
    pub graph_precapture_equal_max_b: usize,
    pub load_threads: usize,
    /// Fraction of device cache memory given to GDN checkpoints.
    pub ckpt_fraction: f64,
    /// Fraction of the host tier given to GDN checkpoints.
    pub host_ckpt_fraction: f64,
    /// MTP draft lm_head in MXFP8 (an extra 0.5 GiB weight copy) for draft passes with at most this many rows;
    /// 0 = always BF16. Ignored with `draft_vocab` (always MXFP8).
    pub draft_lm_head_mxfp8_max_m: usize,
    /// MTP draft lm_head in NVFP4 (an extra 0.27 GiB weight copy; own small-M kernel, gemm::nvfp4_head) for
    /// draft passes with at most this many rows (<= 32; 0 = off); takes precedence over the MXFP8 head there.
    /// Draft-only precision: changes acceptance only. Needs the full draft vocabulary.
    pub draft_lm_head_fp4_max_m: usize,
    /// Format of the target (verify / prefill-logit) lm_head (`--target-lm-head`). Not BF16: the full-vocabulary
    /// MXFP8 (and with NVFP4 also the NVFP4) lm_head copies the draft passes use serve it as well; changes target
    /// numerics.
    pub target_lm_head: TargetHead,
    /// MTP draft vocabulary (0 = full): drafts are the argmax over token ids [0, draft_vocab) (BPE merge-rank order)
    /// plus the tokenizer's added tokens, from an MXFP8 lm_head over those rows only. Changes acceptance only.
    pub draft_vocab: usize,
    /// Routed experts per token in the MTP layer's MoE (top of the router's ranking, weights renormalized; 8 =
    /// exact). Changes acceptance only.
    pub draft_top_k: usize,
    /// Run the MTP layer's shared expert (false: skip it). Changes acceptance only.
    pub draft_shared_expert: bool,
    /// MTP draft attention window (tokens; 0 = whole context): the single-token draft passes attend only to the
    /// sink pages plus the pages covering the last `mtp_window` tokens before the step. Drafts only change which
    /// tokens get accepted, never the outputs.
    pub mtp_window: usize,
    /// Leading tokens (rounded up to whole pages) every windowed draft pass also attends to.
    pub mtp_sink: usize,
    /// Also window the attention of the first MTP pass (each drafting sequence's last verify / prompt row).
    pub mtp_window_first: bool,
    /// Time the MXFP8 GEMM / MoE kernel candidates on this board at startup (gemm::mxfp8_autotune,
    /// moe::forward_autotune) instead of using only the shipped tables (tuned on one board).
    pub autotune: bool,
    /// Directory of the autotuning cache (keyed by GPU, SM count, memory clock, driver, kernel set); None = no
    /// cache (measure at every start).
    pub autotune_cache: Option<PathBuf>,
    /// Routed-expert weight format of the target layers; MXFP8 = vLLM's format.
    pub expert_quant: crate::weights::ExpertQuant,
    /// Target layers whose routed experts stay MXFP8 with a non-MXFP8 `expert_quant` (per-layer mixed precision,
    /// `--expert-mxfp8-layers`).
    pub expert_mxfp8_layers: Vec<usize>,
    /// Routed-expert weight format of the MTP layer (draft-only precision; None = `expert_quant`).
    pub mtp_expert_quant: Option<crate::weights::ExpertQuant>,
    /// How MTP drafts are chosen (outputs keep the target distribution either way).
    pub draft_sampling: DraftSampling,
    /// Precision of the MTP layer's KV cache (draft-only; outputs keep the target distribution either way).
    pub mtp_kv: MtpKv,
    /// MoE calls (target and MTP layers, MXFP8 experts) of at most this many rows run the shared expert as one more
    /// routed expert of every token instead of as separate GEMMs on the side stream (0 = never).
    pub shared_fold_max_t: usize,
    /// The fold also holds an MXFP4 copy of the shared expert in the MXFP4 layers (changes the shared expert's
    /// numerics in folded calls; on by default, `--no-shared-fold-fp4` runs it on the side stream from MXFP8 weights).
    pub shared_fold_fp4: bool,
    /// The shared expert's side-stream GEMMs (gate_up, down; unfolded MoE calls) are tuned among the tactics
    /// launching at most this many CTAs (0 = any grid), so that they leave the SMs to the router / routed experts
    /// running beside them.
    pub side_gemm_max_ctas: usize,
    /// Folded MoE calls of at least this many rows L2-prefetch the FC1 weights of the experts the layer used in its
    /// previous folded call, on the side stream from the end of the layer's attention / GDN kernels (0 = never).
    pub expert_prefetch_min_t: usize,
    /// Calls of `weight_prefetch_min_t..=weight_prefetch_max_t` rows L2-prefetch each layer's out_proj / o_proj
    /// weights on the side stream during the layer's GDN / attention kernels.
    pub weight_prefetch_min_t: usize,
    pub weight_prefetch_max_t: usize,
    /// Die-aware target decode attention on dual-die GPUs (on by default, `--no-die-attn` turns it off): the target
    /// layers' KV pools are die-localized (pages [0, P/2) in die 0's memory, [P/2, P) in die 1's), the scheduler puts
    /// block i of every sequence on die i % 2, and decode / verify attention of the target layers runs
    /// attn::decode_dl (each die's SMs read their die's pages) for batches of at least `die_attn_min_decoders`
    /// decode sequences. Ignored with a warning on single-die devices; off on GB300 (`qk::attn::die_attn_pays`).
    pub die_attn: bool,
    /// Fewest decode sequences for which die-aware attention runs attn::decode_dl; smaller decode batches run
    /// trtllm-gen attn::decode on the same die-localized pools. The own kernel cuts every stream into chunks of
    /// >= 8 pages over all SMs and merges each split stream on one CTA, so at few sequences the merges dominate.
    pub die_attn_min_decoders: usize,
    /// Target-layer KV cache format (`--kv-dtype`): fp8 (default) or fp8_k8v4pt (FP8 K, V also kept as e2m1 with an
    /// fp32 scale per token in a side pool that the die-aware decode / verify kernel reads; needs die-aware
    /// attention and then runs attn::decode_dl at every decode batch size).
    pub kv_dtype: KvDtype,
    /// Debug / quality study only (`--kv-sim`): FP4-round the target layers' KV cache values (attn::kv_sim);
    /// None = the default FP8 KV.
    pub kv_sim: Option<KvSim>,
    /// Mixed steps whose attention prefill is a `kf` plan and whose decode attention is trtllm-gen run the decode
    /// attention on the high-priority `pf` stream concurrently with the `kf` prefill attention (`--mixed-attn-fork`,
    /// off by default). Off: the two run in order on the main stream and the 205 MB
    /// `Workspace::attn_pf_ws` is not allocated. The `kf` grid's CTAs spin on other CTAs of the grid, and a `kf` grid
    /// next to high-priority decode kernels hung the device on the overlap lane.
    pub mixed_attn_fork: bool,
    /// Overlap lane (0 = none): rows of its own workspace, i.e. the most tokens of one prefill-only plan run on
    /// low-priority streams concurrently with decode-only steps (`Executor::prefill_launch`).
    /// The decode lane's streams then get a priority above the default one.
    pub overlap_prefill_tokens: usize,
    /// KV format of the 10 target layers (`--kv-format`; the MTP layer keeps `mtp_kv`).
    pub kv_format: KvFormat,
    /// `--kv-format rubikv`: FP8 page-layers of the step's image scratch (`--rubikv-scratch-pages`): the keys
    /// [0, L) of every prefill chunk's sequence of a step must fit (decodes read the compressed storage).
    pub rk_scratch_pages: usize,
    /// `--kv-format rubikv` (`--rubikv-keep-pages`): FP8 pages per target layer for kept images (the scratch grows by
    /// 10 x this many page-layers): a prefill chunk that does not end its prompt gets its image there when it fits,
    /// and the sequence's next chunk reuses it, decoding only the units that left the window since (otherwise each
    /// chunk re-decodes every key below its window). 0 = none.
    pub rk_keep_pages: usize,
    /// `--kv-format rubikv` (`--rubikv-window-pages-per-ckpt`): FP8 window pages planned per device checkpoint on top
    /// of `memory::RK_WIN_PAGES_PER_SLOT` per slot (a checkpoint's hit reads 8 window blocks, shared by reference
    /// with the other checkpoints and the sequence of the same conversation).
    pub rk_win_per_ckpt: f64,
    /// `--kv-dtype fp8_k8v4pt_single` (`--k8v4-scratch-pages`): FP8 page-layers of the step's prefill image scratch
    /// (prefill attention reads FP8 images of keys [0, L) of every prefill chunk's sequence, attn::image_k8v4 +
    /// attn::prep_k8v4; shared by the layers of a step): one max_model_len sequence must fit.
    pub k8v4_scratch_pages: usize,
}

/// KV format of the target layers (`--kv-format`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KvFormat {
    /// FP8 e4m3 pages (scale 1.0).
    Fp8,
    /// `rubikv:<recipe>`: Stanley Phoong's RubiKV recipe for 4-bit KV ([`qk::attn::prep_rk`]): compressed pages
    /// of rotated MXFP6 / MXFP4 units below the window, a per-slot FP8 window ring + sinks, window snapshots in the
    /// checkpoints; decode / verify attention reads the compressed storage, prefill an FP8 image assembled per step.
    RubiKv(PathBuf),
}

impl std::str::FromStr for KvFormat {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.strip_prefix("rubikv:") {
            Some(p) => Ok(KvFormat::RubiKv(PathBuf::from(p))),
            None if s == "fp8" => Ok(KvFormat::Fp8),
            None => Err(format!("unknown --kv-format {s:?} (fp8 | rubikv:<recipe>)")),
        }
    }
}

/// FP4 KV-cache simulation of the 10 target attention layers (`--kv-sim <format>-<parts>`;
/// `attn::kv_sim`): the FP8 cache holds FP4-rounded values of K and V (`kv`) or of V only (`v`). Formats:
/// `mxfp4-2d` (power-of-two scale per 32 positions x 32 dims), `mxfp4-1d` (per token and 32 dims), `nvfp4` (e4m3
/// scale per token and 16 dims). The MTP layer is unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvSim {
    pub format: qk::attn::KvSimFormat,
    pub parts: qk::attn::KvParts,
}

impl std::str::FromStr for KvSim {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        let err = || format!("unknown --kv-sim {s:?} (<mxfp4-2d | mxfp4-1d | nvfp4>-<v | kv>)");
        let (f, p) = s.rsplit_once('-').ok_or_else(err)?;
        let format = match f {
            "mxfp4-2d" => qk::attn::KvSimFormat::Mxfp4TwoD,
            "mxfp4-1d" => qk::attn::KvSimFormat::Mxfp4OneD,
            "nvfp4" => qk::attn::KvSimFormat::Nvfp4,
            _ => return Err(err()),
        };
        let parts = match p {
            "v" => qk::attn::KvParts::V,
            "kv" => qk::attn::KvParts::KV,
            _ => return Err(err()),
        };
        Ok(KvSim { format, parts })
    }
}

/// MTP-layer KV cache format (`--mtp-kv`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpKv {
    /// FP8 e4m3 (scale 1.0), as the target layers.
    Fp8,
    /// NVFP4 (e2m1, e4m3 scale per 16 elements; attn::KV4_*): draft attention reads 288 instead of 512 bytes per
    /// token and kv head. In the 128 KiB FP8 page slots with FP8 target KV; in pages of attn::KV4_PAGE_BYTES with
    /// `--kv-format rubikv` (its pools have per-pool page sizes, [`KvSizes`]).
    Nvfp4,
}

impl MtpKv {
    pub fn name(self) -> &'static str {
        match self {
            MtpKv::Fp8 => "fp8",
            MtpKv::Nvfp4 => "nvfp4",
        }
    }
}

impl std::str::FromStr for MtpKv {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "fp8" => Ok(MtpKv::Fp8),
            "nvfp4" => Ok(MtpKv::Nvfp4),
            _ => Err(format!("unknown MTP KV format {s:?} (fp8 | nvfp4)")),
        }
    }
}

/// Target-layer KV cache format (`--kv-dtype`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvDtype {
    /// FP8 e4m3 K and V (scale 1.0).
    #[default]
    Fp8,
    /// FP8 K; V as e2m1 with one fp32 scale per (token, kv head) (s = amax / 6) in a side pool per target layer
    /// (attn::V4PT_*), which decode / verify attention (attn::decode_dl) reads instead of the FP8 V: 388 instead of
    /// 512 bytes per token and kv head. The FP8 V stays in the main pool for prefill attention (trtllm-gen / `kf`
    /// read FP8 only), so decode / verify queries see FP4 V and prefill queries FP8 V.
    Fp8K8v4pt,
    /// Single store: FP8 K in K-only target pools (attn::K8_PAGE_BYTES per page), V only as e2m1 + fp32 scale in the
    /// side pools (388 bytes per token and kv head). Decode / verify attention reads both (attn::decode_dl_k8v4);
    /// prefill attention reads an FP8 image per step (keys before the chunk dequantized, the chunk's own rows FP8 of
    /// the bf16 values: attn::image_k8v4, attn::prep_k8v4).
    Fp8K8v4ptSingle,
}

impl KvDtype {
    pub fn name(self) -> &'static str {
        match self {
            KvDtype::Fp8 => "fp8",
            KvDtype::Fp8K8v4pt => "fp8_k8v4pt",
            KvDtype::Fp8K8v4ptSingle => "fp8_k8v4pt_single",
        }
    }

    /// The target layers have FP4-V side pools (read by attn::decode_dl / decode_dl_k8v4 at every decode batch size).
    pub fn side_pools(self) -> bool {
        self != KvDtype::Fp8
    }

    /// The target pools hold K only (single store).
    pub fn k_only(self) -> bool {
        self == KvDtype::Fp8K8v4ptSingle
    }

    /// Bytes of one page of the FP4-V side pools (all target layers); 0 without them.
    pub fn v4_page_bytes_all(self) -> usize {
        if self.side_pools() {
            ATTN_LAYERS * qk::attn::V4PT_PAGE_BYTES
        } else {
            0
        }
    }
}

impl std::str::FromStr for KvDtype {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "fp8" => Ok(KvDtype::Fp8),
            "fp8_k8v4pt" => Ok(KvDtype::Fp8K8v4pt),
            "fp8_k8v4pt_single" => Ok(KvDtype::Fp8K8v4ptSingle),
            _ => Err(format!("unknown KV dtype {s:?} (fp8 | fp8_k8v4pt | fp8_k8v4pt_single)")),
        }
    }
}

/// Target lm_head format (`--target-lm-head`): the logits of the verify rows and of prompt-finishing prefill rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TargetHead {
    /// BF16 weights, gemm::bf16.
    #[default]
    Bf16,
    /// MXFP8 weights (the full-vocabulary MXFP8 draft head copy): act quant + gemm::mxfp8 (autotuned).
    Mxfp8,
    /// NVFP4 weights (the NVFP4 draft head copy, gemm::nvfp4_head) for calls of at most
    /// `TARGET_HEAD_FP4_MAX_M` rows, MXFP8 above.
    Nvfp4,
}

/// Most rows of a target lm_head call that `TargetHead::Nvfp4` runs in NVFP4 (above it MXFP8 act quant + GEMM is
/// faster).
pub const TARGET_HEAD_FP4_MAX_M: usize = 24;

impl TargetHead {
    pub fn name(self) -> &'static str {
        match self {
            TargetHead::Bf16 => "bf16",
            TargetHead::Mxfp8 => "mxfp8",
            TargetHead::Nvfp4 => "nvfp4",
        }
    }
}

impl std::str::FromStr for TargetHead {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "bf16" => Ok(TargetHead::Bf16),
            "mxfp8" => Ok(TargetHead::Mxfp8),
            "nvfp4" => Ok(TargetHead::Nvfp4),
            _ => Err(format!("unknown target lm_head format {s:?} (bf16 | mxfp8 | nvfp4)")),
        }
    }
}

const _: () =
    assert!(KV_PAGE_BYTES >= qk::attn::KV4_PAGE_BYTES, "NVFP4 MTP pages fit the FP8 page slots");

/// MTP draft choice (`--draft-sampling`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftSampling {
    /// Argmax of the MTP logits; verification against a one-hot draft law.
    Greedy,
    /// Requests with T > 0 and top-k: drafts sampled from the request's own transform of the MTP logits
    /// (penalties incl. this step's earlier drafts, temperature, top-k capped at sample::DRAFT_TOP_K, top-p),
    /// verified by exact speculative sampling against that law. Other requests: argmax of the penalized logits.
    Probabilistic,
}

impl DraftSampling {
    pub fn name(self) -> &'static str {
        match self {
            DraftSampling::Greedy => "greedy",
            DraftSampling::Probabilistic => "probabilistic",
        }
    }
}

impl std::str::FromStr for DraftSampling {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "greedy" => Ok(DraftSampling::Greedy),
            "probabilistic" => Ok(DraftSampling::Probabilistic),
            _ => Err(format!("unknown draft sampling {s:?} (greedy | probabilistic)")),
        }
    }
}

/// Default autotuning cache directory: `$XDG_CACHE_HOME/q36k` or `$HOME/.cache/q36k`.
pub fn default_autotune_cache() -> Option<PathBuf> {
    std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|h| PathBuf::from(h).join(".cache")))
        .map(|d| d.join("q36k"))
}

/// Startup autotuning of every MXFP8 GEMM shape of the loaded weights (M up to `rows`; the MXFP8 draft lm_head up
/// to its row limit, or to `logit_rows` when it also serves the target lm_head) and of the routed MoE (T up to
/// `rows`). Installs the picks for all later calls, so it runs before any GEMM call and graph capture.
fn autotune_kernels(w: &Weights, cfg: &EngineConfig, rows: usize, logit_rows: usize) -> Result<()> {
    use std::collections::BTreeMap;
    // (n, k) -> (max_m, max_ctas); max_ctas (0 = any grid) only for the shared expert's GEMMs, which run on the side
    // stream (a shape also called elsewhere would stay unconstrained).
    let mut shapes: BTreeMap<(usize, usize), (usize, usize)> = BTreeMap::new();
    let mut add = |m: &crate::weights::Mx, max_m: usize, max_ctas: usize| {
        let e = shapes.entry((m.n, m.k)).or_insert((0, usize::MAX));
        e.0 = e.0.max(max_m);
        e.1 = e.1.min(max_ctas);
    };
    for l in w.layers.iter().chain(std::iter::once(&w.mtp.layer)) {
        match &l.mixer {
            crate::weights::Mixer::Gdn(g) => {
                add(&g.qkvz, rows, 0);
                add(&g.out, rows, 0);
            }
            crate::weights::Mixer::Attn(a) => {
                add(&a.qkv, rows, 0);
                add(&a.o, rows, 0);
            }
        }
        add(&l.moe.sh_gate_up, rows, cfg.side_gemm_max_ctas);
        add(&l.moe.sh_down, rows, cfg.side_gemm_max_ctas);
    }
    if let Some(h) = &w.draft_head {
        let max_m = if h.vocab == DraftVocab::FULL { cfg.draft_lm_head_mxfp8_max_m } else { cfg.max_seqs };
        let max_m = max_m.min(cfg.max_seqs);
        let target = match cfg.target_lm_head {
            TargetHead::Bf16 => 0,
            TargetHead::Mxfp8 => logit_rows,
            TargetHead::Nvfp4 if logit_rows > TARGET_HEAD_FP4_MAX_M => logit_rows,
            TargetHead::Nvfp4 => 0,
        };
        add(&h.w, max_m.max(target).max(1), 0);
    }
    let shapes: Vec<qk::gemm::Mxfp8TuneShape> = shapes
        .into_iter()
        .map(|((n, k), (max_m, max_ctas))| qk::gemm::Mxfp8TuneShape {
            n: n as i64,
            k: k as i64,
            max_m: max_m as i64,
            max_ctas: max_ctas as i64,
        })
        .collect();
    let log = |what: &str, r: &qk::tune::TuneReport| {
        tracing::info!(
            "autotune {what}: {} points ({} measured, rest cached), {} differ from the shipped table, grid sum \
             {:.1} -> {:.1} us, {:.1} s",
            r.points,
            r.measured,
            r.changed,
            r.sum_us_shipped,
            r.sum_us_tuned,
            r.seconds
        );
    };
    let dir = cfg.autotune_cache.as_deref().map(|d| d.to_string_lossy());
    let r = qk::gemm::mxfp8_autotune(&shapes, dir.as_deref(), 0).context("GEMM autotune")?;
    log("mxfp8 gemm", &r);
    // Target layers (each format present) at T up to `rows`; the MTP layer's draft top-k / expert format (if
    // different) at T up to the drafting batch.
    let mut moe: Vec<(usize, usize, crate::weights::ExpertQuant)> = Vec::new();
    for &q in &w.expert_quant {
        if !moe.iter().any(|m| m.2 == q) {
            moe.push((TOP_K, rows, q));
        }
    }
    if cfg.draft_top_k != TOP_K || !w.expert_quant.contains(&w.mtp_expert_quant) {
        moe.push((cfg.draft_top_k, cfg.max_seqs, w.mtp_expert_quant));
    }
    for (top_k, max_t, quant) in moe {
        let shape = qk::moe::ForwardTuneShape {
            num_experts: EXPERTS as i64,
            top_k: top_k as i64,
            hidden: HIDDEN as i64,
            inter: EXPERT_INTER as i64,
            max_tokens: max_t as i64,
            quant: quant.kernel_quant(),
        };
        // A cache directory that is not UTF-8 disables the MoE cache.
        let dir = cfg.autotune_cache.as_deref().and_then(|d| d.to_str());
        let r = qk::moe::forward_autotune(&shape, dir, 0).context("MoE autotune")?;
        log(&format!("moe top_k {top_k} {}", quant.name()), &r);
    }
    Ok(())
}

/// The NVFP4 draft lm_head, if the draft passes over `m` sequences use it (`m <= draft_lm_head_fp4_max_m`).
fn draft_head_fp4_of<'a>(w: &'a Weights, cfg: &EngineConfig, m: usize) -> Option<&'a Fp4Head> {
    w.draft_head_fp4.as_ref().filter(|_| m <= cfg.draft_lm_head_fp4_max_m)
}

/// The MXFP8 draft lm_head (vocabulary subset, or full vocabulary when `m` is small enough: faster there) the draft
/// passes over `m` sequences use; None: the NVFP4 head ([`draft_head_fp4_of`]) or the BF16 lm_head.
fn draft_head_of<'a>(w: &'a Weights, cfg: &EngineConfig, m: usize) -> Option<&'a DraftHead> {
    if draft_head_fp4_of(w, cfg, m).is_some() {
        return None;
    }
    w.draft_head.as_ref().filter(|h| h.vocab != DraftVocab::FULL || m <= cfg.draft_lm_head_mxfp8_max_m)
}

pub trait Executor {
    fn cache_config(&self) -> CacheConfig;
    /// Run one step; returns once the step's committed tokens are known (device work of the step may still be
    /// running: later steps and `audit` are ordered after it).
    fn execute(&mut self, plan: &StepPlan) -> Result<StepResult>;
    /// Prometheus lines with executor counters.
    fn prometheus(&self) -> String;
    /// Host time split and GPU idle gap of the last executed step.
    fn step_timing(&self) -> StepTiming;
    /// Device-state invariants, checked between steps (synchronizes): the GDN pending-token counts on the device
    /// match the host mirror, and the attention workspace's self-resetting counters are all back at zero (a
    /// leftover count makes a later split-KV/`kf` launch merge early or spin). Returns the violations.
    fn audit(&mut self) -> Result<Vec<String>>;
    /// Overlap lane: start the forward of a prefill-only plan (`q36_sched::Scheduler::
    /// schedule_prefill`) on low-priority streams, concurrently with the decode steps that follow. Its cache ops
    /// and slot inits are ordered after every step launched before it. At most one plan in flight.
    fn prefill_launch(&mut self, _plan: &StepPlan) -> Result<()> {
        bail!("this executor has no overlap lane")
    }
    /// The in-flight prefill-only plan's results once its device work completed (None while it runs; `wait`: block
    /// until then). `plan` is the plan given to `prefill_launch`.
    fn prefill_poll(&mut self, _plan: &StepPlan, _wait: bool) -> Result<Option<StepResult>> {
        bail!("this executor has no overlap lane")
    }
    /// GPU time (ms) of the last completed prefill-only plan, from its start on the overlap stream to its end.
    fn prefill_gpu_ms(&self) -> f64 {
        0.0
    }
}

/// Executor time split (seconds, cumulative).
#[derive(Clone, Copy, Debug, Default)]
pub struct ExecStats {
    /// Host metadata build + upload + cache ops + slot inits.
    pub prepare: f64,
    /// Kernel enqueue (eager) or graph launch, until the wait for the sampler output starts.
    pub launch: f64,
    /// Waiting for the device's sampler output (the step's MTP draft loop overlaps the next step's host work).
    pub sync: f64,
    /// Compute-stream idle between steps: from the end of a step's last op to the start of the next step's first op
    /// (the host had not submitted it yet, or it waited for host-tier loads).
    pub gpu_idle: f64,
    pub graph_steps: u64,
    pub eager_steps: u64,
    pub graph_captures: u64,
    /// Prefill-only plans run on the overlap lane, and host wall time from their launch to their observed end.
    pub overlap_plans: u64,
    pub overlap_seconds: f64,
    /// Decode steps that first waited for the in-flight overlap plan (they carried prefill rows or would run
    /// attn::decode_dl; see `ModelExecutor::lane_conflict`).
    pub overlap_drains: u64,
}

/// One step's [`ExecStats`] time split (seconds); `gpu_idle` is the gap before this step and `prev_tail` the GPU time
/// of the previous step after its committed tokens were ready (its MTP draft loop and post-op copies): the host work
/// between the two steps (update, scheduling, prepare) is hidden while it stays below `prev_tail`. Both 0 for the
/// first step.
#[derive(Clone, Copy, Debug, Default)]
pub struct StepTiming {
    pub prepare: f64,
    pub launch: f64,
    pub sync: f64,
    pub gpu_idle: f64,
    pub prev_tail: f64,
}

/// Host mirror of per-slot executor state.
#[derive(Clone, Copy, Debug, Default)]
struct SlotHost {
    /// Pending verify tokens not yet folded into the GDN state (= device n_commit[slot]).
    pending: u32,
    /// Tokens whose KV/GDN state is committed for this slot's sequence.
    len: u32,
    /// Position whose target hidden is stored in the hidden pool (MTP continuation of prefill chunks), or -1.
    hidden_pos: i64,
}

/// Offload backups (post-op D2H copies of immutable cached KV pages / GDN checkpoints) run on their own stream so
/// they overlap the next steps' compute. The scheduler orders post_ops before the next step's pre_ops; the executor
/// keeps that ordering per resource instead: a compute-stream op that writes a device page / checkpoint an in-flight
/// backup reads, or reads/writes a host page / checkpoint it writes, first waits for the backups (`wait`).
/// Resources of in-flight backups are marked with the current generation; completion clears all marks at once.
struct Backups {
    s: Stream,
    /// Recorded on `s` after every backup op (covers all earlier ones: the stream is in order).
    done: q36_cuda::Event,
    /// Recorded on the compute stream before a run of backups, which wait on it (they see the step's writes).
    after_compute: q36_cuda::Event,
    gen: u32,
    any: bool,
    page: Vec<u32>,
    ckpt: Vec<u32>,
    host_page: Vec<u32>,
    host_ckpt: Vec<u32>,
    waits: u64,
    ops: u64,
}

impl Backups {
    fn new(plan: &MemPlan) -> Result<Self> {
        Ok(Self {
            s: Stream::new()?,
            done: q36_cuda::Event::new(false)?,
            after_compute: q36_cuda::Event::new(false)?,
            gen: 1,
            any: false,
            page: vec![0; plan.kv_pages],
            ckpt: vec![0; plan.ckpts],
            host_page: vec![0; plan.host_kv_pages],
            host_ckpt: vec![0; plan.host_ckpts],
            waits: 0,
            ops: 0,
        })
    }
    fn clear(&mut self) {
        self.gen = self.gen.wrapping_add(1).max(1);
        self.any = false;
    }
    /// Forget completed backups (start of a step).
    fn refresh(&mut self) -> Result<()> {
        if self.any && self.done.is_done()? {
            self.clear();
        }
        Ok(())
    }
    /// Order the compute stream after every issued backup.
    fn wait(&mut self, compute: &Stream) -> Result<()> {
        compute.wait_event(&self.done)?;
        self.clear();
        self.waits += 1;
        Ok(())
    }
    /// Start a run of backups after everything enqueued on the compute stream so far.
    fn follow(&self, compute: &Stream) -> Result<()> {
        self.after_compute.record(compute)?;
        Ok(self.s.wait_event(&self.after_compute)?)
    }
    fn busy(&self, v: &[u32], i: u32) -> bool {
        self.any && v.get(i as usize) == Some(&self.gen)
    }
    fn page_busy(&self, p: u32) -> bool {
        self.busy(&self.page, p)
    }
    fn ckpt_busy(&self, c: u32) -> bool {
        self.busy(&self.ckpt, c)
    }
    fn host_page_busy(&self, p: u32) -> bool {
        self.busy(&self.host_page, p)
    }
    fn host_ckpt_busy(&self, c: u32) -> bool {
        self.busy(&self.host_ckpt, c)
    }
    fn mark_page(&mut self, page: u32, host_page: u32) -> Result<()> {
        ensure!((page as usize) < self.page.len() && (host_page as usize) < self.host_page.len(), "bad KvToHost");
        self.page[page as usize] = self.gen;
        self.host_page[host_page as usize] = self.gen;
        self.any = true;
        self.ops += 1;
        Ok(())
    }
    fn mark_ckpt(&mut self, ckpt: u32, host_ckpt: u32) -> Result<()> {
        ensure!((ckpt as usize) < self.ckpt.len() && (host_ckpt as usize) < self.host_ckpt.len(), "bad CkptToHost");
        self.ckpt[ckpt as usize] = self.gen;
        self.host_ckpt[host_ckpt as usize] = self.gen;
        self.any = true;
        self.ops += 1;
        Ok(())
    }
}

/// Cache resource a copy reads or writes.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Res {
    Page(u32),
    Ckpt(u32),
    HostPage(u32),
    HostCkpt(u32),
}

/// Compute-stream cache copies of the current batch and the resources they touch (true = written).
#[derive(Default)]
struct Copies {
    b: q36_cuda::CopyBatch,
    touched: HashMap<Res, bool>,
}

/// Where a cache op's copies run.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CopyQueue {
    Compute,
    /// Post-op D2H backup ([`Backups`]).
    Backup,
    /// Post-op H2D load ([`Loads`]).
    Load,
}

/// Host-to-device loads in a step's post_ops (KV pages / checkpoints of sequences that first run in the next step)
/// run on their own stream, so they overlap this step's forward instead of following it on the compute stream. They
/// start after the step's pre-op copies (`start`, recorded on the compute stream: a load destination may have been
/// freed after earlier steps' work or read by a pre-op eviction copy; this step's forward touches none of them) and
/// after the in-flight backups they conflict with. The next step's compute stream waits for them (`done`) before its
/// first op, which keeps the scheduler's contract that post_ops complete before the next step's pre_ops.
struct Loads {
    s: Stream,
    start: q36_cuda::Event,
    done: q36_cuda::Event,
    copies: q36_cuda::CopyBatch,
    /// `s` already waits for this step's `start`.
    started: bool,
    /// Loads issued that the compute stream has not waited for yet.
    pending: bool,
    ops: u64,
}

impl Loads {
    fn new() -> Result<Self> {
        Ok(Self {
            s: Stream::new()?,
            start: q36_cuda::Event::new(false)?,
            done: q36_cuda::Event::new(false)?,
            copies: Default::default(),
            started: false,
            pending: false,
            ops: 0,
        })
    }
}

/// Device memory of RubiKV per-slot storage (die-localized or plain).
enum RkMem {
    Plain { _buf: DeviceBuffer },
    Dies { _buf: LocalizedBuffer },
}

/// Device memory of the KV pools.
enum KvMem {
    /// All pools in one cudaMalloc buffer (die-interleaved memory).
    Plain { _buf: DeviceBuffer },
    /// Die-aware attention: the target pools die-localized, the MTP pool interleaved; `--kv-dtype fp8_k8v4pt` adds the
    /// die-localized FP4-V side pools.
    Dies { _target: LocalizedBuffer, _mtp: DeviceBuffer, _v4: Option<LocalizedBuffer> },
}

/// Pinned host array of `n` items of `unit` bytes, in chunks of whole items (~16 MiB, at least one item), each
/// populated outside the CUDA driver and then registered ([`RegisteredHostBuffer`]): one registration holds the driver
/// lock only briefly, so the background allocation ([`HostTier::fill`]) delays the serving thread's launches by at most
/// that much. Chunks become usable one by one, lowest items first (the scheduler hands out the lowest
/// free host ids first), so an early offload waits at most for its own chunk, not for the whole tier.
#[derive(Clone, Default)]
struct HostTier {
    shared: std::sync::Arc<HostTierShared>,
    n: usize,
    unit: usize,
    per_chunk: usize,
}

#[derive(Default)]
struct HostTierShared {
    chunks: Vec<std::sync::OnceLock<RegisteredHostBuffer>>,
    /// Chunks allocated so far (in order) or the allocation error.
    progress: std::sync::Mutex<(usize, Option<String>)>,
    cv: std::sync::Condvar,
    /// 1 + the highest chunk [`HostTier::at`] was asked for: the background allocation serves the tier whose
    /// allocated chunks are closest to being used up first.
    used: std::sync::atomic::AtomicUsize,
}

impl HostTier {
    /// An empty tier of `n` items; [`HostTier::fill`] allocates its chunks.
    fn new(n: usize, unit: usize) -> Self {
        let per_chunk = ((16usize << 20) / unit).max(1);
        let chunks = (0..n.div_ceil(per_chunk)).map(|_| std::sync::OnceLock::new()).collect();
        let shared = std::sync::Arc::new(HostTierShared { chunks, ..Default::default() });
        Self { shared, n, unit, per_chunk }
    }
    fn bytes(&self) -> usize {
        self.n * self.unit
    }
    /// Allocates chunk `c` (in order: c == the number allocated so far); false once all are.
    fn fill_next(&self) -> Result<bool> {
        let sh = &*self.shared;
        let c = sh.progress.lock().unwrap().0;
        if c == sh.chunks.len() {
            return Ok(false);
        }
        let r = RegisteredHostBuffer::alloc((self.n - c * self.per_chunk).min(self.per_chunk) * self.unit);
        let mut p = sh.progress.lock().unwrap();
        match r {
            Ok(b) => {
                let _ = sh.chunks[c].set(b);
                p.0 += 1;
            }
            Err(e) => p.1 = Some(e.to_string()),
        }
        sh.cv.notify_all();
        match &p.1 {
            Some(e) => bail!("host tier: {e}"),
            None => Ok(true),
        }
    }
    /// Allocates the chunks of `tiers` in the background: next, a chunk of the tier with the fewest allocated chunks
    /// left beyond the highest one in use (ties: the lowest allocated fraction); logs the total when done.
    fn fill(tiers: Vec<HostTier>) -> Result<()> {
        let t = Instant::now();
        let gib = tiers.iter().map(|h| h.bytes()).sum::<usize>() as f64 / (1u64 << 30) as f64;
        std::thread::Builder::new().name("host-tier-alloc".into()).spawn(move || {
            let done = |h: &HostTier| h.shared.progress.lock().unwrap().0;
            let key = |h: &HostTier| {
                let d = done(h);
                let headroom = d as i64 - h.shared.used.load(std::sync::atomic::Ordering::Relaxed) as i64;
                (headroom, d as f64 / h.shared.chunks.len() as f64)
            };
            loop {
                let next = tiers
                    .iter()
                    .filter(|h| done(h) < h.shared.chunks.len())
                    .min_by(|a, b| {
                        let (ka, kb) = (key(a), key(b));
                        ka.0.cmp(&kb.0).then(ka.1.total_cmp(&kb.1))
                    });
                match next.map(|h| h.fill_next()) {
                    None => break,
                    Some(Ok(_)) => {}
                    Some(Err(e)) => {
                        tracing::error!("{e:#}");
                        return;
                    }
                }
            }
            tracing::info!("pinned host tier ({gib:.1} GiB) allocated in {:.1} s", t.elapsed().as_secs_f64());
        })?;
        Ok(())
    }
    /// Host address of item `i`; waits for its chunk if the background allocation has not reached it yet.
    fn at(&self, i: u32) -> Result<*mut u8> {
        let i = i as usize;
        ensure!(i < self.n, "host tier item {i} out of range ({})", self.n);
        let (c, sh) = (i / self.per_chunk, &*self.shared);
        sh.used.fetch_max(c + 1, std::sync::atomic::Ordering::Relaxed);
        if sh.chunks[c].get().is_none() {
            let t = Instant::now();
            let p = sh.cv.wait_while(sh.progress.lock().unwrap(), |p| p.0 <= c && p.1.is_none()).unwrap();
            if let Some(e) = &p.1 {
                bail!("host tier: {e}");
            }
            tracing::info!("host tier item {i}: waited {:.1} ms for its chunk", t.elapsed().as_secs_f64() * 1e3);
        }
        Ok(unsafe { sh.chunks[c].get().expect("allocated chunk").as_ptr().add(i % self.per_chunk * self.unit) })
    }
}

/// Overlap lane (`EngineConfig::overlap_prefill_tokens` > 0): the forward of one prefill-only
/// plan at a time on least-priority streams with its own workspace, metadata arena, staging and result buffers and
/// fork/join events, concurrent with the decode lane's steps (whose streams have a higher priority). The plan's cache
/// ops, checkpoint restores and sampler slot inits run on the decode stream `s` (ordered after every step launched
/// before it: pages freed by those steps may still be written by their MTP loops); `start` is recorded there after
/// them and the lane stream waits for it. The forward is launched in stages ([`LaneJob`]) from the host's waits for
/// decode steps, so the ~900 eager launches never delay a decode graph launch.
struct Lane {
    s: Stream,
    side: Stream,
    pf: Stream,
    fork: q36_cuda::Event,
    join: q36_cuda::Event,
    rk_side: Stream,
    rk_join: q36_cuda::Event,
    pf_conv: q36_cuda::Event,
    ws: Workspace,
    meta: MetaArena,
    out_host: PinnedBuffer,
    attn_staging: PinnedBuffer,
    up_done: q36_cuda::Event,
    /// Recorded on `s` (decode stream) after the plan's cache ops and slot inits; timing.
    start: q36_cuda::Event,
    /// Recorded on the lane stream after its last op; timing.
    done: q36_cuda::Event,
    job: Option<LaneJob>,
    last_gpu_ms: f64,
}

/// The in-flight plan of the overlap lane: device description, batch order, next stage to launch of `stages`
/// (embedding, one per target layer, final norm + head + sampler, the MTP passes, result copy + `done`).
struct LaneJob {
    d: StepDev,
    order: Vec<usize>,
    stage: usize,
    stages: usize,
    launched: Instant,
}

/// Streams, events, workspace and attention-plan staging of one forward chain: the decode lane's (fields of
/// [`ModelExecutor`]) or the overlap lane's ([`Lane`]).
#[derive(Clone, Copy)]
struct LaneRef<'a> {
    s: &'a Stream,
    side: &'a Stream,
    pf: &'a Stream,
    fork: &'a q36_cuda::Event,
    join: &'a q36_cuda::Event,
    rk_side: &'a Stream,
    rk_join: &'a q36_cuda::Event,
    pf_conv: &'a q36_cuda::Event,
    ws: &'a Workspace,
    staging: *mut c_void,
    /// [`Fwd::prefill_kf`]: false on the overlap lane.
    prefill_kf: bool,
}

impl Lane {
    fn new(rows: usize, max_seqs: usize, logit_rows: usize, max_model_len: usize, out_bytes: usize) -> Result<Self> {
        let s = Stream::new()?;
        let ws = Workspace::new(rows, max_seqs, logit_rows, max_model_len, false, &s)?;
        let stage_bytes = qk::attn::prefill_plan_host_bytes().max(16);
        Ok(Self {
            side: Stream::new()?,
            pf: Stream::new()?,
            fork: q36_cuda::Event::new(false)?,
            join: q36_cuda::Event::new(false)?,
            rk_side: Stream::new()?,
            rk_join: q36_cuda::Event::new(false)?,
            pf_conv: q36_cuda::Event::new(false)?,
            ws,
            meta: MetaArena::new(32 << 20)?,
            out_host: PinnedBuffer::alloc(out_bytes)?,
            attn_staging: PinnedBuffer::alloc(stage_bytes)?,
            up_done: q36_cuda::Event::new(false)?,
            start: q36_cuda::Event::new(true)?,
            done: q36_cuda::Event::new(true)?,
            job: None,
            last_gpu_ms: 0.0,
            s,
        })
    }

    fn lref(&self) -> LaneRef<'_> {
        LaneRef {
            s: &self.s,
            side: &self.side,
            pf: &self.pf,
            fork: &self.fork,
            join: &self.join,
            rk_side: &self.rk_side,
            rk_join: &self.rk_join,
            pf_conv: &self.pf_conv,
            ws: &self.ws,
            staging: self.attn_staging.as_ptr() as *mut c_void,
            prefill_kf: false,
        }
    }
}

pub struct ModelExecutor {
    cfg: EngineConfig,
    pub dev: DeviceInfo,
    s: Stream,
    w: Weights,
    ws: Workspace,
    pools: Pools,
    pub plan: MemPlan,
    /// KV pools; keeps the device memory alive.
    _kv: KvMem,
    /// Probed SM -> die table of a dual-die GPU (when a die-aware feature is on: die attention).
    pub dies: Option<crate::die::DieMap>,
    _gdn: DeviceBuffer,
    ckpt_buf: DeviceBuffer,
    ssm_pool: DevPtr,
    conv_pool: DevPtr,
    /// Pinned host offload tier (allocated in the background, chunk by chunk: [`HostTier::at`] waits if needed).
    host_kv: HostTier,
    host_ckpt: HostTier,
    _ncommit: DeviceBuffer,
    /// MXFP4-2D `--kv-sim` staging of the target layers ([layer][slot] originals of unfinished blocks).
    _kv_sim_staging: Option<DeviceBuffer>,
    /// RubiKV (`--kv-format rubikv:<recipe>`): the device recipe and the counters.
    rubikv: Option<RubiKv>,
    /// `--kv-format rubikv`: window rings and sinks ([`crate::rubikv::RkPools`]), the image scratch.
    _rk_mem: Vec<RkMem>,
    _rk_scratch: Option<DeviceBuffer>,
    /// `--kv-dtype fp8_k8v4pt_single`: the step's prefill image scratch ([`crate::forward::K8v4Scratch`]).
    _k8v4_scratch: Option<DeviceBuffer>,
    _sample_buf: DeviceBuffer,
    sample_st: qk::sample::State,
    hidden_pool: DeviceBuffer,
    slots: Vec<SlotHost>,
    /// MTP drafts per GDN slot, int32 [slots][num_spec] (device only; written by the step that drafts them, the
    /// first `StepPlan::num_draft` of a row; a step verifies a prefix).
    slot_drafts: DeviceBuffer,
    /// Laws of `slot_drafts` (probabilistic draft sampling; written by the same draft passes).
    _draft_q_buf: Option<DeviceBuffer>,
    draft_q: Option<qk::sample::DraftQ>,
    /// Per-step buffers, alternating (`par`): step n+1 is prepared while step n's MTP loop still reads its own.
    meta: [MetaArena; 2],
    /// Committed tokens of a step (D2H right after the sampler).
    out_host: [PinnedBuffer; 2],
    /// Pinned staging of the target batch's attention prefill work list, per parity.
    attn_staging: [PinnedBuffer; 2],
    par: usize,
    /// Decode CUDA graphs by [`GraphKey`]: metadata-arena base they were captured against, and one graph of the whole
    /// step (target part, the `verified` event-record node, MTP draft loop): a separate MTP graph left a bubble
    /// between the two launches on the device.
    graphs: HashMap<GraphKey, (DevPtr, q36_cuda::GraphExec)>,
    pt_stride: usize,
    /// `--rubikv-keep-pages` > 0: the kept images of prefill sequences across their chunks.
    rk_keep: Option<crate::rubikv::ImageKeep>,
    /// Host page-table rows of the step being prepared ([b][pt_stride]), reused across steps.
    pt_host: Vec<i32>,
    /// Metadata H2D stream and its completion event (`prepare`).
    up: Stream,
    up_done: q36_cuda::Event,
    rng: u64,
    pub steps: u64,
    pub stats: ExecStats,
    /// Recorded after each step's result copy (the host waits for it, with a watchdog), per parity: the GPU time from
    /// a step's `verified` to its `gap_start` is the tail (MTP draft loop + post-op copies) the host work for the next
    /// step hides behind. Recorded on `vcopy`.
    verified: [q36_cuda::Event; 2],
    /// Result-copy stream: the step's result D2H and `verified`, forked from the compute stream after the sampler
    /// (`vfork`) and joined back at the end of the step (`vjoin`), so that the MTP part does not wait for the copy.
    vcopy: Stream,
    vfork: q36_cuda::Event,
    vjoin: q36_cuda::Event,
    /// Compute-stream timestamps per parity: `gap_start` after a step's last op, `gap_end` before the next step's
    /// first op (recorded once host metadata is ready, `mark_gap_end`). Their difference is the GPU idle gap.
    gap_start: [q36_cuda::Event; 2],
    gap_end: [q36_cuda::Event; 2],
    gap_end_marked: bool,
    last_timing: StepTiming,
    /// Shared-expert stream + fork/join events of `Fwd::moe`; high-priority stream of a mixed batch's GDN
    /// prefill (`Fwd::gdn`) and the event after its conv launch that the decode GDN waits for.
    side: Stream,
    pf: Stream,
    fork: q36_cuda::Event,
    join: q36_cuda::Event,
    /// RubiKV decode-only steps: the commit of each target layer, forked after out_rk and joined by the layer's
    /// `Fwd::moe` (a stream of its own, so that the shared expert does not queue behind it; prefill steps fork the
    /// commit onto `side`).
    rk_side: Stream,
    rk_join: q36_cuda::Event,
    pf_conv: q36_cuda::Event,
    bk: Backups,
    ld: Loads,
    /// Collected cache copies: compute stream / backup stream.
    copies: Copies,
    bk_copies: q36_cuda::CopyBatch,
    /// Overlap lane, when `EngineConfig::overlap_prefill_tokens` > 0.
    lane: Option<Lane>,
}

/// A step that has not completed after this long is reported as a device hang.
const STEP_TIMEOUT_S: u64 = 120;

/// The KV split attn::decode uses for these arguments ([`qk::attn::decode_splits`]); the error status (positive)
/// for arguments it rejects, which keeps such batches apart in the graph keys.
fn decode_splits(num_seqs: i64, max_q_len: i64, max_kv_len: i64, kv_skew: i64, workspace_bytes: usize) -> i64 {
    qk::attn::decode_splits(num_seqs, max_q_len, max_kv_len, kv_skew, workspace_bytes)
        .unwrap_or_else(|e| i64::from(e.status()))
}

fn ip(p: DevPtr) -> *mut i32 {
    p.as_ptr()
}
/// q36k's view of a device address.
fn dp(p: DevPtr) -> qk::DevPtr {
    qk::DevPtr::new(p.0)
}
/// q36k's view of a stream.
fn qs(s: &Stream) -> qk::Stream {
    qk::Stream::from_raw(s.raw())
}

/// `kv_skew` hint of attn::decode for these KV lengths: max / mean rounded up (0 for none).
fn kv_skew(lens: impl Iterator<Item = i64>) -> i64 {
    let (mut n, mut sum, mut max) = (0i64, 0i64, 0i64);
    for l in lens {
        n += 1;
        sum += l;
        max = max.max(l);
    }
    if sum <= 0 { 0 } else { (max * n + sum - 1) / sum }
}

/// Device memory planned per decode graph pre-captured at start (instantiated executable), about the same at every
/// batch size.
const GRAPH_BYTES: usize = 13 << 19;

/// Synthetic decode-only batches of the start-up graph pre-capture (prepared for each metadata parity), as
/// (sequences, KV length of the first sequence; the others are one page long, which sets the batch's max/mean KV
/// skew). Up to `graph_precapture_max_b` sequences: one batch per distinct (target, MTP) KV-split pair a skew can give
/// (only the equal-length one with the MTP attention window, whose key depends on the window too). Above that, up to
/// `graph_precapture_equal_max_b`: the equal-length batch, whose key every batch within the split policy's max/mean
/// bound shares. `dl(b)`: the target attention of b decoders is die-aware (KV split on the device, not in the key).
fn precapture_batches(cfg: &EngineConfig, attn_ws_bytes: usize, dl: impl Fn(usize) -> bool) -> Vec<(usize, usize)> {
    if !cfg.cuda_graphs {
        return Vec::new();
    }
    let max_b = cfg.graph_precapture_max_b.min(cfg.max_seqs);
    let equal_max_b = cfg.graph_precapture_equal_max_b.min(cfg.max_seqs).max(max_b);
    let (k, q) = (cfg.num_spec, cfg.num_spec + 1);
    let short = PAGE_TOKENS;
    let longest = cfg.max_model_len - q - k;
    let window = mtp_window_stride(cfg) != 0;
    let lens = |b: usize, long: usize| (0..b).map(move |i| if i == 0 { long + q } else { short + q } as i64);
    let mut out = Vec::new();
    for b in 1..=equal_max_b {
        out.push((b, short));
        if window || b > max_b {
            continue;
        }
        // The skews 2..=b, each realized by the shortest long sequence that gives it; only skews that change the KV
        // splits (target verify, MTP passes) get a batch.
        let dl = dl(b);
        let split_pair = |skew: i64| {
            let ml = cfg.max_model_len as i64;
            let target = if dl { 0 } else { decode_splits(b as i64, q as i64, ml, skew, attn_ws_bytes) };
            // NVFP4 MTP KV: attn::decode_kv4 splits the KV on the device (no MTP split in the key, as graph_key).
            let mtp = k > 0 && cfg.mtp_kv != MtpKv::Nvfp4;
            (target, if mtp { decode_splits(b as i64, 1, ml, skew, attn_ws_bytes) } else { 0 })
        };
        let mut pairs = vec![split_pair(1)];
        for skew in 2..=b as i64 {
            if pairs.contains(&split_pair(skew)) {
                continue;
            }
            let (mut lo, mut hi) = (short, longest);
            if kv_skew(lens(b, hi)) < skew {
                break;
            }
            while lo < hi {
                let mid = (lo + hi) / 2;
                if kv_skew(lens(b, mid)) >= skew { hi = mid } else { lo = mid + 1 }
            }
            if kv_skew(lens(b, lo)) == skew {
                pairs.push(split_pair(skew));
                out.push((b, lo));
            }
        }
    }
    out
}

/// Page-table row stride of the MTP attention window (sink pages + window pages + the pages a step's queries and
/// drafts can add), 0 when the window is off.
fn mtp_window_stride(cfg: &EngineConfig) -> usize {
    if cfg.mtp_window == 0 || cfg.num_spec == 0 {
        return 0;
    }
    cfg.mtp_sink.div_ceil(PAGE_TOKENS) + cfg.mtp_window.div_ceil(PAGE_TOKENS) + 3
}

impl ModelExecutor {
    pub fn new(cfg: &EngineConfig) -> Result<Self> {
        let dev = q36_cuda::init_device(0)?;
        tracing::info!(
            "device {} cc {}.{} SMs {} HBM {:.1} GiB free {:.1} GiB, runtime {} driver {}",
            dev.name,
            dev.cc.0,
            dev.cc.1,
            dev.sms,
            dev.mem_total as f64 / (1u64 << 30) as f64,
            dev.mem_free as f64 / (1u64 << 30) as f64,
            dev.runtime_version,
            dev.driver_version
        );
        ensure!(cfg.num_spec + 1 <= qk::gdn::MAX_Q_LEN as usize, "num_spec {} > GDN verify limit", cfg.num_spec);
        ensure!(
            cfg.draft_vocab == 0 || cfg.num_spec == 0 || cfg.draft_sampling == DraftSampling::Greedy,
            "--draft-vocab needs --draft-sampling greedy (sampled drafts use the full draft vocabulary)"
        );
        ensure!(cfg.draft_lm_head_fp4_max_m <= 32, "--draft-lm-head-fp4-max-m {} > 32", cfg.draft_lm_head_fp4_max_m);
        ensure!(
            cfg.draft_vocab == 0 || cfg.draft_lm_head_fp4_max_m == 0,
            "--draft-lm-head-fp4-max-m (default 8) needs --draft-vocab 0 (or --draft-lm-head-fp4-max-m 0)"
        );
        ensure!(
            cfg.draft_vocab == 0 || cfg.target_lm_head == TargetHead::Bf16,
            "--target-lm-head {} needs --draft-vocab 0 (it uses the full-vocabulary MXFP8 lm_head)",
            cfg.target_lm_head.name()
        );
        // Both replace the target layers' KV storage: RubiKV's compressed pages and the FP4-V side pools of the FP8
        // pages are two different formats, and no kernel reads a combination.
        ensure!(
            cfg.kv_dtype == KvDtype::Fp8 || cfg.kv_format == KvFormat::Fp8,
            "--kv-dtype {} and --kv-format rubikv:<recipe> exclude each other (use one 4-bit V format)",
            cfg.kv_dtype.name()
        );
        // With an overlap lane the decode lane's streams sit one priority level above the default (lane) priority;
        // `pf` keeps the greatest.
        let overlap = cfg.overlap_prefill_tokens > 0;
        let dstream = || if overlap { Stream::new_below_greatest(1) } else { Stream::new() };
        let s = dstream()?;
        // A build for another GPU arch fails here, before any area init (CuTe DSL set selection, module loads).
        qk::check_device()?;
        let free0 = q36_cuda::mem_info()?.0;
        qk::attn::init()?;
        qk::gdn::init()?;
        // q36k's kernels loaded now, not on their first launch (a step would otherwise wait for each large module).
        // The kernels of a non-default KV layout (RubiKV, FP4-V) only when this engine runs it: in FP8 KV engines their
        // code would move every later allocation, and that layout cost the FP8 1-decoder step 40 us (RKWO-PROD-FP8LAT).
        let kv_formats = cfg.kv_format != KvFormat::Fp8 || cfg.kv_dtype != KvDtype::Fp8;
        let t_pre = Instant::now();
        let preloaded = qk::preload_kernels(kv_formats)?;
        tracing::info!(
            "preloaded {preloaded} q36k kernels{} in {:.2} s; area init + preload took {:.1} MiB of device memory",
            if kv_formats { " (with the RubiKV / FP4-V kernels)" } else { "" },
            t_pre.elapsed().as_secs_f64(),
            free0.saturating_sub(q36_cuda::mem_info()?.0) as f64 / (1u64 << 20) as f64
        );
        // SM -> die table, probed on the still idle device (a few ms, 128 MiB of scratch). Everything die-aware (die
        // map, die-local KV pools, attn::decode_dl) follows `dies`.
        let dies = if cfg.die_attn && qk::attn::die_attn_pays() {
            match crate::die::DieMap::probe(0, &s).map_err(|e| anyhow::anyhow!("die probe: {e}"))? {
                Some(d) => {
                    tracing::info!(
                        "die map: {} + {} SMs, min far/near load latency {:.2}",
                        d.sms_per_die[0],
                        d.sms_per_die[1],
                        d.min_far_near
                    );
                    ensure!(d.sms_per_die[0] > 0 && d.sms_per_die[1] > 0, "die probe found SMs on one die only");
                    Some(d)
                }
                None => {
                    tracing::warn!("die-aware attention off: the device has one locality domain");
                    None
                }
            }
        } else {
            if cfg.die_attn {
                tracing::info!("die-aware attention off: attn::decode_dl does not pay on this GPU (GB300)");
            }
            None
        };

        let ck = Checkpoint::open(&cfg.model_dir)?;
        ensure!((1..=TOP_K).contains(&cfg.draft_top_k), "draft_top_k {} not in 1..={TOP_K}", cfg.draft_top_k);
        let draft_vocab = DraftVocab::from_tokenizer(&cfg.model_dir, cfg.draft_vocab)?;
        if draft_vocab != DraftVocab::FULL {
            tracing::info!(
                "MTP draft vocabulary: ids [0, {}) + [{}, {}) ({} rows)",
                draft_vocab.split,
                draft_vocab.base,
                draft_vocab.base + draft_vocab.n - draft_vocab.split,
                draft_vocab.n
            );
        }
        // The full-vocabulary MXFP8 copy also serves a non-BF16 target lm_head (with NVFP4: calls of > 24 rows).
        let draft_vocab = (draft_vocab != DraftVocab::FULL
            || cfg.draft_lm_head_mxfp8_max_m > 0
            || cfg.target_lm_head != TargetHead::Bf16)
            .then_some(draft_vocab);
        let mtp_eq = cfg.mtp_expert_quant.unwrap_or(cfg.expert_quant);
        let layer_eq = cfg.expert_quant.per_layer(&cfg.expert_mxfp8_layers)?;
        let fold = cfg.shared_fold_max_t > 0;
        let draft_fp4 =
            (cfg.draft_lm_head_fp4_max_m > 0 && cfg.num_spec > 0) || cfg.target_lm_head == TargetHead::Nvfp4;
        let w = Weights::load(&ck, cfg.load_threads, draft_vocab, draft_fp4, &layer_eq, mtp_eq, fold, cfg.shared_fold_fp4, &s)
            .context("load weights")?;
        let gb = w.bytes_read as f64 / 1e9;
        tracing::info!(
            "weights: read {:.2} GB in {:.1} s ({:.2} GB/s), prepared arena {:.2} GiB, routed experts {} (MTP layer {}), \
             MTP KV {}",
            gb,
            w.load_seconds,
            gb / w.load_seconds,
            w.arena_bytes as f64 / (1u64 << 30) as f64,
            crate::weights::ExpertQuant::describe(&w.expert_quant),
            w.mtp_expert_quant.name(),
            cfg.mtp_kv.name()
        );
        drop(ck);

        let k = cfg.num_spec;
        ensure!(cfg.max_running > 0 && cfg.max_seqs > 0, "max_running and max_seqs must be positive");
        let mut cfg = cfg.clone();
        cfg.max_seqs = cfg.max_seqs.min(cfg.max_running);
        let v4 = cfg.kv_dtype.side_pools();
        let k_only = cfg.kv_dtype.k_only();
        if v4 {
            // Only attn::decode_dl (decode_dl_k8v4) reads the FP4-V side pool: it runs every target decode / verify
            // attention.
            ensure!(
                dies.is_some() && cfg.die_attn,
                "--kv-dtype {} needs die-aware attention (sm_107a build, dual-die GPU, no --no-die-attn)",
                cfg.kv_dtype.name()
            );
            ensure!(cfg.kv_sim.is_none(), "--kv-dtype {} and --kv-sim exclude each other", cfg.kv_dtype.name());
            ensure!(
                cfg.overlap_prefill_tokens == 0,
                "--kv-dtype {} runs attn::decode_dl at every batch size: no prefill/decode overlap lane",
                cfg.kv_dtype.name()
            );
            ensure!(
                cfg.num_spec < qk::attn::DECODE_DL_MAX_Q_LEN as usize,
                "--kv-dtype {}: verify rows (num_spec + 1 = {}) beyond attn::decode_dl's {}",
                cfg.kv_dtype.name(),
                cfg.num_spec + 1,
                qk::attn::DECODE_DL_MAX_Q_LEN
            );
            cfg.die_attn_min_decoders = 1;
            if k_only {
                ensure!(
                    cfg.k8v4_scratch_pages > cfg.max_model_len.div_ceil(PAGE_TOKENS),
                    "--k8v4-scratch-pages {} cannot hold one max_model_len sequence ({} pages)",
                    cfg.k8v4_scratch_pages,
                    cfg.max_model_len.div_ceil(PAGE_TOKENS) + 1
                );
                tracing::info!(
                    "target KV {}: FP8 K pools ({} B/page per layer) + V only as e2m1 + fp32 scale per token in side \
                     pools ({} B/page over the layers); attn::decode_dl_k8v4 at every decode batch size, prefill \
                     attention on FP8 images in {} scratch pages",
                    cfg.kv_dtype.name(),
                    qk::attn::K8_PAGE_BYTES,
                    cfg.kv_dtype.v4_page_bytes_all(),
                    cfg.k8v4_scratch_pages
                );
            } else {
                tracing::info!(
                    "target KV {}: FP8 K + V, V also e2m1 + fp32 scale per token in side pools ({} B/page over the \
                     layers); attn::decode_dl reads K FP8 + V FP4 at every decode batch size",
                    cfg.kv_dtype.name(),
                    cfg.kv_dtype.v4_page_bytes_all()
                );
            }
        }
        let rows = cfg.max_step_tokens + cfg.max_seqs;
        // Largest GEMM M: the MTP batch (step tokens + one continuation row per prefill chunk); the MXFP8 GEMM
        // accepts M <= 32768.
        ensure!(
            rows <= 32768,
            "max_step_tokens {} + max_seqs {} = {rows} rows per step exceeds the GEMM limit of 32768",
            cfg.max_step_tokens,
            cfg.max_seqs
        );
        let logit_rows = cfg.max_seqs * (k + 1);
        if cfg.autotune {
            autotune_kernels(&w, &cfg, rows, logit_rows)?;
        }
        let ws = Workspace::new(rows, cfg.max_seqs, logit_rows, cfg.max_model_len, cfg.mixed_attn_fork, &s)?;
        let out_bytes = (logit_rows + cfg.max_seqs * (k + 2)) * 4 + 4096;
        let lane = if overlap {
            let lrows = cfg.overlap_prefill_tokens + cfg.max_seqs;
            ensure!(lrows <= rows, "--overlap-prefill-tokens {} > max_step_tokens", cfg.overlap_prefill_tokens);
            let lane = Lane::new(lrows, cfg.max_seqs, logit_rows, cfg.max_model_len, out_bytes)?;
            tracing::info!(
                "overlap lane: prefill-only plans of <= {} tokens, workspace {:.2} GiB",
                cfg.overlap_prefill_tokens,
                lane.ws.bytes as f64 / (1u64 << 30) as f64
            );
            lane.s.synchronize()?;
            Some(lane)
        } else {
            None
        };
        s.synchronize()?;

        let slots = cfg.max_running;
        let sample_bytes = qk::sample::state_bytes(slots as i64, VOCAB as i64);
        let sampled_drafts = k > 0 && cfg.draft_sampling == DraftSampling::Probabilistic;
        let draft_q_bytes =
            if sampled_drafts { qk::sample::draft_q_bytes(slots as i64, k as i64) } else { 0 };
        let reserve = 3usize << 30;
        // Decode graphs pre-captured at start: two metadata parities per batch, planned before the pools exist.
        let die_dl = cfg.die_attn && dies.is_some();
        let precap = precapture_batches(&cfg, ws.attn_ws_bytes, |b| {
            decode_dl(die_dl, cfg.die_attn_min_decoders, b, cfg.num_spec + 1)
        });
        let graph_bytes = 2 * precap.len() * GRAPH_BYTES;
        // RubiKV (--kv-format rubikv): the device recipe (23 MiB) before the memory plan sees the free memory, and the
        // image scratch.
        let rk_format = match &cfg.kv_format {
            KvFormat::RubiKv(p) => Some(p.clone()),
            KvFormat::Fp8 => None,
        };
        // RubiKV's encoder (`.pzo` narrowing) and decode attention (attn::decode_dl_rk) exist on sm_107 only.
        ensure!(
            rk_format.is_none() || qk::BUNDLE_SM == 107,
            "--kv-format rubikv needs the sm_107a (Rubin) kernel bundle; this build's is sm_{}a",
            qk::BUNDLE_SM
        );
        ensure!(rk_format.is_none() || cfg.kv_sim.is_none(), "--kv-format rubikv and --kv-sim are exclusive");
        // RubiKV decode attention is the die-aware kernel's: the overlap lane never runs next to it, and
        // --mixed-attn-fork would pair decode attention with the `kf` prefill (both persistent grids): both refused.
        ensure!(
            rk_format.is_none() || cfg.overlap_prefill_tokens == 0,
            "--kv-format rubikv refuses the prefill overlap lane (--overlap-prefill-max-decoders)"
        );
        ensure!(rk_format.is_none() || !cfg.mixed_attn_fork, "--kv-format rubikv refuses --mixed-attn-fork");
        ensure!(
            rk_format.is_none() || cfg.rk_scratch_pages >= cfg.max_model_len.div_ceil(PAGE_TOKENS) + 1,
            "--rubikv-scratch-pages {} cannot hold one max_model_len sequence ({} pages)",
            cfg.rk_scratch_pages,
            cfg.max_model_len.div_ceil(PAGE_TOKENS) + 1
        );
        let rubikv = match &rk_format {
            Some(p) => {
                let r = RubiKv::load(p, &s)?;
                tracing::info!(
                    "--kv-format rubikv:{}: target-layer KV compressed (RubiKV 4-bit); d_max {:?}",
                    p.display(),
                    r.layers.iter().map(|l| l.d_max).collect::<Vec<_>>()
                );
                Some(r)
            }
            None => None,
        };
        let rk_scratch = if rk_format.is_some() {
            ensure!(cfg.rk_scratch_pages > 0, "--rubikv-scratch-pages must be positive");
            let pages = cfg.rk_scratch_pages + ATTN_LAYERS * cfg.rk_keep_pages;
            let b = DeviceBuffer::alloc(pages * KV_PAGE_BYTES).context("RubiKV image scratch")?;
            // Finite e4m3 everywhere: attention kernels may multiply masked rows' V by P = 0.
            unsafe { s.memset(b.ptr(), 0, b.len())? };
            Some(b)
        } else {
            None
        };
        // Single store: the step's prefill images (attn::image_k8v4 / prep_k8v4), zeroed (finite e4m3: attention
        // kernels may multiply masked rows' V by P = 0).
        let k8v4_scratch = if k_only {
            let b = DeviceBuffer::alloc(cfg.k8v4_scratch_pages * KV_PAGE_BYTES).context("single-store image scratch")?;
            unsafe { s.memset(b.ptr(), 0, b.len())? };
            Some(b)
        } else {
            None
        };
        let (free, total) = q36_cuda::mem_info()?;
        let extra = sample_bytes + draft_q_bytes + slots * HIDDEN * 2 + slots * 4 + (64 << 20);
        let cpage = rk_format.as_ref().map(|_| qk::attn::RK_PAGE_BYTES);
        let sizes = KvSizes::new(cfg.mtp_kv == MtpKv::Nvfp4, cpage, v4, k_only);
        let scratch_bytes = rk_scratch.as_ref().map_or(0, |b| b.len()) + k8v4_scratch.as_ref().map_or(0, |b| b.len());
        let mut plan = MemPlan::new(
            total,
            free.saturating_sub(extra),
            cfg.gpu_memory_utilization,
            w.arena_bytes,
            ws.bytes + lane.as_ref().map_or(0, |l| l.ws.bytes) + scratch_bytes,
            reserve,
            graph_bytes,
            slots,
            cfg.ckpt_fraction,
            cfg.host_cache_bytes,
            cfg.host_ckpt_fraction,
            sizes,
            cfg.rk_win_per_ckpt,
        )?;
        // Die-localized target pools: each pool's two halves are VMM-granule pieces (die 0's padded at its start, so
        // that its last page ends where die 1's first page starts); an even page count whose padded pieces fit the
        // planned bytes.
        let gran = if dies.is_some() { LocalizedBuffer::granularity(0)? } else { 1 };
        let piece = |pages: usize| (pages / 2 * sizes.target_page).next_multiple_of(gran);
        if dies.is_some() {
            if rk_format.is_some() {
                let planned = plan.kv_pages * sizes.target_page;
                plan.kv_pages -= plan.kv_pages % 2;
                while plan.kv_pages > 0 && 2 * piece(plan.kv_pages) > planned {
                    plan.kv_pages -= 2;
                }
            } else {
                // FP8 / K-only pages: both halves whole granules without padding (a page count of whole half units).
                let half_unit = (1..=gran).find(|n| n * sizes.target_page % gran == 0).expect("granule");
                plan.kv_pages -= plan.kv_pages % (2 * half_unit);
            }
            ensure!(plan.kv_pages >= 64, "only {} KV pages fit", plan.kv_pages);
        }
        tracing::info!("memory plan: {plan}");

        // KV pools: [pool][page][page bytes of the pool]; with die-aware attention the target pools are one
        // die-localized range (each pool's pages [0, P/2) on die 0, [P/2, P) on die 1) and the MTP pool stays
        // interleaved.
        let (kv_mem, kv, kv_v4) = if dies.is_some() {
            let (half, pc) = (plan.kv_pages / 2 * sizes.target_page, piece(plan.kv_pages));
            let pieces: Vec<(usize, u8)> = (0..ATTN_LAYERS).flat_map(|_| [(pc, 0u8), (pc, 1u8)]).collect();
            let target = LocalizedBuffer::alloc(0, &pieces).context("die-localized KV pools")?;
            let mtp = DeviceBuffer::alloc(plan.kv_pages * sizes.mtp_page).context("MTP KV pool")?;
            let mut kv: Vec<DevPtr> = (0..ATTN_LAYERS).map(|l| target.ptr().add(l * 2 * pc + pc - half)).collect();
            kv.push(mtp.ptr());
            let allocs = [(target.ptr().0, target.len()), (mtp.ptr().0, mtp.len())];
            audit_pools(&kv.iter().map(|p| p.0).collect::<Vec<_>>(), &sizes, plan.kv_pages, &allocs)?;
            tracing::info!(
                "die-aware attention: target KV pages [0, {p2}) on die 0, [{p2}, {p}) on die 1 (block i of a sequence \
                 on die i % 2); attn::decode_dl from {m} decoders, trtllm-gen below",
                p2 = plan.kv_pages / 2,
                p = plan.kv_pages,
                m = cfg.die_attn_min_decoders
            );
            // FP4-V side pools [layer][page][V4PT_PAGE_BYTES], die-localized like the FP8 pools: each layer's two
            // halves rounded up to whole granules (page p at p * V4PT_PAGE_BYTES, so the first pages of [P/2, P), up
            // to one granule, sit at the end of die 0's piece: read remotely, correctly).
            let (v4_mem, kv_v4) = if v4 {
                let g = LocalizedBuffer::granularity(0)?;
                let half4 = (plan.kv_pages / 2 * qk::attn::V4PT_PAGE_BYTES).div_ceil(g) * g;
                let pieces: Vec<(usize, u8)> = (0..ATTN_LAYERS).flat_map(|_| [(half4, 0u8), (half4, 1u8)]).collect();
                let buf = LocalizedBuffer::alloc(0, &pieces).context("die-localized FP4-V side pools")?;
                let ptrs = (0..ATTN_LAYERS).map(|l| buf.ptr().add(l * 2 * half4)).collect();
                (Some(buf), ptrs)
            } else {
                (None, Vec::new())
            };
            (KvMem::Dies { _target: target, _mtp: mtp, _v4: v4_mem }, kv, kv_v4)
        } else {
            let buf = DeviceBuffer::alloc(plan.kv_pages * sizes.page_all()).context("KV pool")?;
            let kv: Vec<DevPtr> = (0..KV_POOLS).map(|l| buf.ptr().add(plan.kv_pages * sizes.pool_offset(l))).collect();
            audit_pools(&kv.iter().map(|p| p.0).collect::<Vec<_>>(), &sizes, plan.kv_pages, &[(buf.ptr().0, buf.len())])?;
            (KvMem::Plain { _buf: buf }, kv, Vec::new())
        };
        // GDN slot state: [ssm: layer][slot] | [conv: layer][slot] | [pend: layer][slot].
        let ssm_b = qk::gdn::SSM_BYTES;
        let conv_b = qk::gdn::CONV_BYTES;
        let pend_b = qk::gdn::PEND_BYTES;
        let gdn_buf = DeviceBuffer::alloc(slots * SLOT_BYTES).context("GDN state pool")?;
        let ssm_pool = gdn_buf.ptr();
        let conv_pool = ssm_pool.add(GDN_LAYERS * slots * ssm_b);
        let pend_pool = conv_pool.add(GDN_LAYERS * slots * conv_b);
        // Checkpoint records of sizes.ckpt bytes: the GDN state, then (RubiKV) the window snapshot of every target layer.
        let ckpt_buf = DeviceBuffer::alloc(plan.ckpts * sizes.ckpt).context("GDN checkpoint pool")?;
        let gdn_state = (0..GDN_LAYERS)
            .map(|l| qk::gdn::State {
                ssm: dp(ssm_pool.add(l * slots * ssm_b)),
                ssm_stride: (ssm_b / 2) as i64,
                conv: dp(conv_pool.add(l * slots * conv_b)),
                conv_stride: (conv_b / 2) as i64,
                pend: dp(pend_pool.add(l * slots * pend_b)),
                pend_stride: pend_b as i64,
            })
            .collect();
        // Checkpoints: [ckpt][layer][ssm | conv rows 0..2].
        let gdn_ckpt = (0..GDN_LAYERS)
            .map(|l| qk::gdn::Ckpt {
                ssm: dp(ckpt_buf.ptr().add(l * CKPT_LAYER_BYTES)),
                ssm_stride: (sizes.ckpt / 2) as i64,
                conv: dp(ckpt_buf.ptr().add(l * CKPT_LAYER_BYTES + ssm_b)),
                conv_stride: (sizes.ckpt / 2) as i64,
            })
            .collect();
        let ncommit = DeviceBuffer::alloc(slots * 4)?;
        unsafe { s.memset(ncommit.ptr(), 0, slots * 4)? };
        // --kv-sim mxfp4-2d: per target layer a staging buffer of the slots' unfinished 32-position blocks.
        let sim_stage_bytes = match cfg.kv_sim {
            Some(sim) if sim.format == qk::attn::KvSimFormat::Mxfp4TwoD => {
                qk::attn::kv_sim_staging_bytes(slots as i64)
            }
            _ => 0,
        };
        let kv_sim_staging = if sim_stage_bytes > 0 {
            Some(DeviceBuffer::alloc(ATTN_LAYERS * sim_stage_bytes).context("--kv-sim staging")?)
        } else {
            None
        };
        if let Some(sim) = cfg.kv_sim {
            tracing::warn!(
                "--kv-sim {sim:?}: target-layer KV values FP4-rounded (quality experiment, not a deployable configuration); \
                 staging {:.1} MiB",
                (ATTN_LAYERS * sim_stage_bytes) as f64 / (1u64 << 20) as f64
            );
        }
        let kv_sim_staging_ptrs = kv_sim_staging
            .as_ref()
            .map_or(Vec::new(), |b| (0..ATTN_LAYERS).map(|l| b.ptr().add(l * sim_stage_bytes)).collect());
        // RubiKV: per target layer the window page pool (die-localized halves like the target pools: window pages
        // [0, P/2) on die 0, the rest on die 1; the scheduler places block i on die i % 2) and the sinks; both zeroed
        // (finite codes).
        let mut rk_mem: Vec<RkMem> = Vec::new();
        let rk_pools = if let Some(scratch) = &rk_scratch {
            let wp = if dies.is_some() { plan.win_pages & !1 } else { plan.win_pages };
            ensure!(wp >= 2 * slots, "only {wp} RubiKV window pages for {slots} slots");
            let mut window = Vec::with_capacity(ATTN_LAYERS);
            if dies.is_some() {
                let half = wp / 2 * KV_PAGE_BYTES;
                let pc = half.next_multiple_of(gran);
                let pieces: Vec<(usize, u8)> = (0..ATTN_LAYERS).flat_map(|_| [(pc, 0u8), (pc, 1u8)]).collect();
                let b = LocalizedBuffer::alloc(0, &pieces).context("RubiKV window pages")?;
                unsafe { s.memset(b.ptr(), 0, b.len())? };
                window.extend((0..ATTN_LAYERS).map(|l| b.ptr().add(l * 2 * pc + pc - half)));
                rk_mem.push(RkMem::Dies { _buf: b });
            } else {
                let b = DeviceBuffer::alloc(ATTN_LAYERS * wp * KV_PAGE_BYTES).context("RubiKV window pages")?;
                unsafe { s.memset(b.ptr(), 0, b.len())? };
                window.extend((0..ATTN_LAYERS).map(|l| b.ptr().add(l * wp * KV_PAGE_BYTES)));
                rk_mem.push(RkMem::Plain { _buf: b });
            }
            let sink_bytes = slots * qk::attn::RK_SINK_BYTES;
            let sb = DeviceBuffer::alloc(ATTN_LAYERS * sink_bytes).context("RubiKV sinks")?;
            unsafe { s.memset(sb.ptr(), 0, sb.len())? };
            let sinks = (0..ATTN_LAYERS).map(|l| sb.ptr().add(l * sink_bytes)).collect();
            rk_mem.push(RkMem::Plain { _buf: sb });
            tracing::info!(
                "RubiKV storage: compressed pages {} B per layer, {} window pages ({:.2} MiB each, {} per slot + {} per \
                 checkpoint planned), sinks {:.2} MiB per slot and checkpoint, image scratch {} pages + {} kept-image \
                 pages per layer ({:.0} MiB)",
                sizes.target_page,
                wp,
                sizes.win_page as f64 / (1u64 << 20) as f64,
                crate::memory::RK_WIN_PAGES_PER_SLOT,
                cfg.rk_win_per_ckpt,
                (ATTN_LAYERS * qk::attn::RK_SINK_BYTES) as f64 / (1u64 << 20) as f64,
                cfg.rk_scratch_pages,
                cfg.rk_keep_pages,
                scratch.len() as f64 / (1u64 << 20) as f64
            );
            Some(crate::rubikv::RkPools {
                window,
                num_win_pages: wp,
                win_die_split: if dies.is_some() { wp / 2 } else { 0 },
                sinks,
                num_slots: slots,
                snap: (0..ATTN_LAYERS)
                    .map(|l| ckpt_buf.ptr().add(CKPT_BYTES + l * qk::attn::RK_SINK_BYTES))
                    .collect(),
                ckpt_bytes: sizes.ckpt,
                scratch: scratch.ptr(),
                scratch_pages: cfg.rk_scratch_pages,
                keep_pages: cfg.rk_keep_pages,
            })
        } else {
            None
        };
        let pools = Pools {
            kv,
            kv_v4,
            kv_pages: plan.kv_pages,
            sizes,
            gdn_state,
            gdn_ckpt,
            n_commit: ncommit.ptr(),
            kv_sim_staging: kv_sim_staging_ptrs,
            rubikv: rubikv.as_ref().map_or(Vec::new(), |r| r.layers.clone()),
            rubikv_counters: rubikv.as_ref().map_or(DevPtr::NULL, |r| r.counters.ptr()),
            rk: rk_pools,
            k8v4: k8v4_scratch
                .as_ref()
                .map(|b| crate::forward::K8v4Scratch { pages: b.ptr(), num_pages: cfg.k8v4_scratch_pages }),
        };

        let sample_buf = DeviceBuffer::alloc(sample_bytes)?;
        unsafe { s.memset(sample_buf.ptr(), 0, sample_bytes)? };
        let sample_st = qk::sample::State::view(dp(sample_buf.ptr()), slots as i64, VOCAB as i64)?;
        let hidden_pool = DeviceBuffer::alloc(slots * HIDDEN * 2)?;
        let slot_drafts = DeviceBuffer::alloc(slots * k.max(1) * 4)?;
        unsafe { s.memset(slot_drafts.ptr(), 0, slots * k.max(1) * 4)? };
        // Draft laws start one-hot (n = 0), matching the zeroed drafts.
        let (draft_q_buf, draft_q) = if sampled_drafts {
            let buf = DeviceBuffer::alloc(draft_q_bytes)?;
            unsafe { s.memset(buf.ptr(), 0, draft_q_bytes)? };
            let dq = qk::sample::DraftQ::view(dp(buf.ptr()), slots as i64, k as i64)?;
            (Some(buf), Some(dq))
        } else {
            (None, None)
        };

        // The pinned host tier is only needed once the scheduler offloads; it is allocated in the background (started
        // below, after the graph pre-capture) so the engine starts serving immediately. Its registered chunks keep the
        // driver lock short and become usable one by one (large cudaHostAlloc calls would delay every CUDA call of the
        // serving thread, and the first offload would wait for the whole tier).
        let host_kv = HostTier::new(plan.host_kv_pages, sizes.page_all());
        let host_ckpt = HostTier::new(plan.host_ckpts, sizes.ckpt);
        s.synchronize()?;

        // Page-table row stride: max_model_len pages + slack for draft positions past the end (vLLM: +9; the `kf`
        // prefill kernel is compiled for 2057 = 262144/128 + 9).
        let pt_stride = cfg.max_model_len.div_ceil(PAGE_TOKENS) + 9;
        ensure!(pt_stride * PAGE_TOKENS >= cfg.max_model_len + 2 * k + 2);
        let stage_bytes = qk::attn::prefill_plan_host_bytes().max(16);
        let stage = || PinnedBuffer::alloc(stage_bytes);
        let rng = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos() as u64 | 1;
        let bk = Backups::new(&plan)?;
        let rk_keep =
            (pools.rk.is_some() && cfg.rk_keep_pages > 0).then(|| crate::rubikv::ImageKeep::new(cfg.rk_keep_pages));
        let mut ex = Self {
            cfg,
            dev,
            s,
            bk,
            w,
            ws,
            pools,
            plan,
            _kv: kv_mem,
            dies,
            _gdn: gdn_buf,
            ckpt_buf,
            ssm_pool,
            conv_pool,
            host_kv,
            host_ckpt,
            _ncommit: ncommit,
            _kv_sim_staging: kv_sim_staging,
            _rk_mem: rk_mem,
            _rk_scratch: rk_scratch,
            _k8v4_scratch: k8v4_scratch,
            rubikv,
            _sample_buf: sample_buf,
            sample_st,
            hidden_pool,
            slot_drafts,
            _draft_q_buf: draft_q_buf,
            draft_q,
            slots: vec![SlotHost { hidden_pos: -1, ..Default::default() }; slots],
            meta: [MetaArena::new(32 << 20)?, MetaArena::new(32 << 20)?],
            out_host: [PinnedBuffer::alloc(out_bytes)?, PinnedBuffer::alloc(out_bytes)?],
            graphs: HashMap::new(),
            attn_staging: [stage()?, stage()?],
            par: 0,
            pt_stride,
            rk_keep,
            pt_host: Vec::new(),
            up: Stream::new()?,
            up_done: q36_cuda::Event::new(false)?,
            rng,
            steps: 0,
            stats: ExecStats::default(),
            verified: [q36_cuda::Event::new(true)?, q36_cuda::Event::new(true)?],
            vcopy: dstream()?,
            vfork: q36_cuda::Event::new(false)?,
            vjoin: q36_cuda::Event::new(false)?,
            gap_start: [q36_cuda::Event::new(true)?, q36_cuda::Event::new(true)?],
            gap_end: [q36_cuda::Event::new(true)?, q36_cuda::Event::new(true)?],
            gap_end_marked: false,
            last_timing: StepTiming::default(),
            side: dstream()?,
            pf: Stream::new_high_priority()?,
            fork: q36_cuda::Event::new(false)?,
            join: q36_cuda::Event::new(false)?,
            rk_side: dstream()?,
            rk_join: q36_cuda::Event::new(false)?,
            pf_conv: q36_cuda::Event::new(false)?,
            copies: Copies::default(),
            bk_copies: Default::default(),
            ld: Loads::new()?,
            lane,
        };
        // Before the host tier's background allocation: its chunk registrations hold the driver lock that every
        // capture call takes.
        ex.precapture_graphs(&precap)?;
        HostTier::fill(vec![ex.host_kv.clone(), ex.host_ckpt.clone()])?;
        Ok(ex)
    }

    fn fwd(&self) -> Fwd<'_> {
        self.fwd_on(self.main_ref(self.par))
    }

    /// The decode lane's [`LaneRef`] with the attention-plan staging of parity `par`.
    fn main_ref(&self, par: usize) -> LaneRef<'_> {
        LaneRef {
            s: &self.s,
            side: &self.side,
            pf: &self.pf,
            fork: &self.fork,
            join: &self.join,
            rk_side: &self.rk_side,
            rk_join: &self.rk_join,
            pf_conv: &self.pf_conv,
            ws: &self.ws,
            staging: self.attn_staging[par].as_ptr() as *mut c_void,
            prefill_kf: true,
        }
    }

    fn fwd_on<'a>(&'a self, l: LaneRef<'a>) -> Fwd<'a> {
        Fwd {
            w: &self.w,
            ws: l.ws,
            pools: &self.pools,
            s: l.s,
            side: l.side,
            pf: l.pf,
            fork: l.fork,
            side_open: std::cell::Cell::new(false),
            join: l.join,
            rk_side: l.rk_side,
            rk_join: l.rk_join,
            rk_open: std::cell::Cell::new(false),
            pf_conv: l.pf_conv,
            max_model_len: self.cfg.max_model_len,
            draft_moe: MoeOpts { top_k: self.cfg.draft_top_k, shared: self.cfg.draft_shared_expert },
            mtp_kv4: self.cfg.mtp_kv == MtpKv::Nvfp4,
            shared_fold_max_t: self.cfg.shared_fold_max_t,
            expert_prefetch_min_t: self.cfg.expert_prefetch_min_t,
            weight_prefetch_min_t: self.cfg.weight_prefetch_min_t,
            weight_prefetch_max_t: self.cfg.weight_prefetch_max_t,
            sm_die: self.dies.as_ref().map_or(std::ptr::null(), |d| d.sm_die.ptr().as_ptr::<u8>() as *const u8),
            die_attn: self.cfg.die_attn && self.dies.is_some(),
            dl_min_decoders: self.cfg.die_attn_min_decoders,
            kv_sim: self.cfg.kv_sim,
            prefill_kf: l.prefill_kf,
            mixed_attn_fork: l.ws.attn_pf_ws_bytes > 0,
            max_verify: self.cfg.num_spec + 1,
            gdn_decode: GdnDecode::for_sms(self.dev.sms as usize),
        }
    }

    fn next_seed(&mut self) -> u64 {
        // xorshift64*
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        self.rng.wrapping_mul(0x2545F4914F6CDD1D)
    }

    /// Collect one cache op's copies (one per KV pool for a page) for queue `q`: `Backup` = a post-op D2H backup
    /// (KvToHost / CkptToHost) that runs on the backup stream and overlaps later steps; `Load` = a post-op H2D load
    /// (KvFromHost / CkptFromHost) on the load stream ([`Loads`]); `Compute` = every other op, on the compute stream.
    /// Compute and load ops run after the in-flight backups they conflict with (they write a device page /
    /// checkpoint a backup reads, or touch a host page / checkpoint it writes). Copies are enqueued in batches (one
    /// API call each): `flush_copies` / `flush_backups` / `flush_loads` issue them.
    fn cache_op(&mut self, op: &CacheOp, q: CopyQueue) -> Result<()> {
        let bk = &mut self.bk;
        let conflict = match *op {
            CacheOp::GdnSave { .. } => false,
            CacheOp::KvToHost { host_page, .. } => bk.host_page_busy(host_page),
            CacheOp::KvFromHost { host_page, page } => bk.host_page_busy(host_page) || bk.page_busy(page),
            CacheOp::KvCopy { dst, .. } => bk.page_busy(dst),
            CacheOp::CkptToHost { host_ckpt, .. } => bk.host_ckpt_busy(host_ckpt),
            CacheOp::CkptFromHost { host_ckpt, ckpt } => bk.host_ckpt_busy(host_ckpt) || bk.ckpt_busy(ckpt),
        };
        match q {
            CopyQueue::Backup => match *op {
                CacheOp::KvToHost { page, host_page } => bk.mark_page(page, host_page)?,
                CacheOp::CkptToHost { ckpt, host_ckpt } => bk.mark_ckpt(ckpt, host_ckpt)?,
                _ => bail!("background cache op {op:?}"),
            },
            CopyQueue::Load => {
                ensure!(matches!(op, CacheOp::KvFromHost { .. } | CacheOp::CkptFromHost { .. }), "load op {op:?}");
                if !self.ld.started {
                    self.ld.s.wait_event(&self.ld.start)?;
                    self.ld.started = true;
                }
                if conflict {
                    // Order the load stream (not the compute stream) after the backups; their marks stay.
                    self.flush_backups()?;
                    self.ld.s.wait_event(&self.bk.done)?;
                }
                self.ld.ops += 1;
            }
            CopyQueue::Compute => {
                if conflict {
                    self.wait_backups()?;
                }
                // Copies inside one batch are unordered: an op touching what an earlier op of the batch writes (or
                // writing what it reads) starts a new batch.
                let (r, w) = match *op {
                    CacheOp::GdnSave { .. } => unreachable!("GDN saves are mapped onto GDN kernels"),
                    CacheOp::KvToHost { page, host_page } => (Res::Page(page), Res::HostPage(host_page)),
                    CacheOp::KvFromHost { host_page, page } => (Res::HostPage(host_page), Res::Page(page)),
                    CacheOp::KvCopy { src, dst } => (Res::Page(src), Res::Page(dst)),
                    CacheOp::CkptToHost { ckpt, host_ckpt } => (Res::Ckpt(ckpt), Res::HostCkpt(host_ckpt)),
                    CacheOp::CkptFromHost { host_ckpt, ckpt } => (Res::HostCkpt(host_ckpt), Res::Ckpt(ckpt)),
                };
                if self.copies.touched.contains_key(&w) || self.copies.touched.get(&r) == Some(&true) {
                    self.flush_copies()?;
                }
                self.copies.touched.entry(r).or_insert(false);
                self.copies.touched.insert(w, true);
            }
        }
        let b = match q {
            CopyQueue::Compute => &mut self.copies.b,
            CopyQueue::Backup => &mut self.bk_copies,
            CopyQueue::Load => &mut self.ld.copies,
        };
        let kvp = self.plan.kv_pages;
        unsafe {
            match *op {
                CacheOp::GdnSave { .. } => unreachable!("GDN saves are mapped onto GDN kernels"),
                CacheOp::KvToHost { page, host_page } => {
                    ensure!((page as usize) < kvp);
                    let h = self.host_kv.at(host_page)?;
                    for (l, base) in self.pools.kv.iter().enumerate() {
                        let n = self.pools.sizes.pool_page(l);
                        b.push(h.add(self.pools.sizes.pool_offset(l)), base.add(page as usize * n).as_ptr(), n);
                    }
                    // FP4-V side pools after the FP8 pools in the host page.
                    let h4 = h.add(self.pools.sizes.v4_offset());
                    for (l, base) in self.pools.kv_v4.iter().enumerate() {
                        b.push(h4.add(l * V4_PAGE), base.add(page as usize * V4_PAGE).as_ptr(), V4_PAGE);
                    }
                }
                CacheOp::KvFromHost { host_page, page } => {
                    ensure!((page as usize) < kvp);
                    let h = self.host_kv.at(host_page)?;
                    for (l, base) in self.pools.kv.iter().enumerate() {
                        let n = self.pools.sizes.pool_page(l);
                        b.push(base.add(page as usize * n).as_ptr(), h.add(self.pools.sizes.pool_offset(l)), n);
                    }
                    let h4 = h.add(self.pools.sizes.v4_offset());
                    for (l, base) in self.pools.kv_v4.iter().enumerate() {
                        b.push(base.add(page as usize * V4_PAGE).as_ptr(), h4.add(l * V4_PAGE), V4_PAGE);
                    }
                }
                CacheOp::KvCopy { src, dst } => {
                    ensure!((src as usize) < kvp && (dst as usize) < kvp);
                    for (l, base) in self.pools.kv.iter().enumerate() {
                        let n = self.pools.sizes.pool_page(l);
                        b.push(base.add(dst as usize * n).as_ptr(), base.add(src as usize * n).as_ptr(), n);
                    }
                    for base in &self.pools.kv_v4 {
                        b.push(base.add(dst as usize * V4_PAGE).as_ptr(), base.add(src as usize * V4_PAGE).as_ptr(), V4_PAGE);
                    }
                }
                CacheOp::CkptToHost { ckpt, host_ckpt } => {
                    ensure!((ckpt as usize) < self.plan.ckpts);
                    let n = self.plan.sizes.ckpt;
                    b.push(self.host_ckpt.at(host_ckpt)?, self.ckpt_buf.ptr().add(ckpt as usize * n).as_ptr(), n);
                }
                CacheOp::CkptFromHost { host_ckpt, ckpt } => {
                    ensure!((ckpt as usize) < self.plan.ckpts);
                    let n = self.plan.sizes.ckpt;
                    b.push(self.ckpt_buf.ptr().add(ckpt as usize * n).as_ptr(), self.host_ckpt.at(host_ckpt)?, n);
                }
            }
        }
        Ok(())
    }

    /// Enqueue the collected compute-stream cache copies.
    fn flush_copies(&mut self) -> Result<()> {
        unsafe { self.s.copy_batch(&mut self.copies.b)? };
        self.copies.touched.clear();
        Ok(())
    }

    /// Enqueue the collected backups on the backup stream (`bk.done` then covers them).
    fn flush_backups(&mut self) -> Result<()> {
        if !self.bk_copies.is_empty() {
            unsafe { self.bk.s.copy_batch(&mut self.bk_copies)? };
            self.bk.done.record(&self.bk.s)?;
        }
        Ok(())
    }

    /// Enqueue the collected loads on the load stream; the next step's compute stream waits for them.
    fn flush_loads(&mut self) -> Result<()> {
        if !self.ld.copies.is_empty() {
            unsafe { self.ld.s.copy_batch(&mut self.ld.copies)? };
            self.ld.done.record(&self.ld.s)?;
            self.ld.pending = true;
        }
        Ok(())
    }

    /// Order the compute stream after every backup issued so far (collected compute copies go first).
    fn wait_backups(&mut self) -> Result<()> {
        self.flush_backups()?;
        self.flush_copies()?;
        self.bk.wait(&self.s)
    }

    /// End of the GPU idle gap before this step: recorded on the compute stream just before the step's first device
    /// work (once per step), so it completes when that work could start.
    fn mark_gap_end(&mut self) -> Result<()> {
        if !self.gap_end_marked {
            self.gap_end[self.par].record(&self.s)?;
            self.gap_end_marked = true;
        }
        Ok(())
    }

    /// Copy checkpoint `c` into GDN slot `slot` (SSM + conv rows 0..2 of every layer; RubiKV: the sinks of every target
    /// layer; the window blocks below `pos` are the hit's shared window pages) for every (c, slot, pos) of `restores`,
    /// in one SM copy launch (cheaper than one copy-engine memcpy per state).
    fn restore_ckpts(&mut self, restores: &[(u32, u32, u32)]) -> Result<()> {
        if restores.is_empty() {
            return Ok(());
        }
        let ssm_b = qk::gdn::SSM_BYTES;
        let conv_b = qk::gdn::CONV_BYTES;
        let ns = self.plan.slots;
        let mut list = Vec::with_capacity(restores.len() * 2 * GDN_LAYERS);
        for &(c, slot, _pos) in restores {
            if let Some(rk) = &self.pools.rk {
                for l in 0..ATTN_LAYERS {
                    list.push(qk::misc::CopyRegion {
                        dst: dp(rk.sink(l, slot as usize)),
                        src: dp(rk.ckpt_sink(l, c as usize)),
                        bytes: qk::attn::RK_SINK_BYTES as i64,
                    });
                }
            }
            let base = self.ckpt_buf.ptr().add(c as usize * self.plan.sizes.ckpt);
            for l in 0..GDN_LAYERS {
                let src = base.add(l * CKPT_LAYER_BYTES);
                let ssm = self.ssm_pool.add((l * ns + slot as usize) * ssm_b);
                let conv = self.conv_pool.add((l * ns + slot as usize) * conv_b);
                list.push(qk::misc::CopyRegion { dst: dp(ssm), src: dp(src), bytes: ssm_b as i64 });
                list.push(qk::misc::CopyRegion { dst: dp(conv), src: dp(src.add(ssm_b)), bytes: CKPT_CONV_BYTES as i64 });
            }
        }
        // Collected cache copies stay ordered before the restores.
        self.flush_copies()?;
        unsafe { qk::misc::copy_batch(&list, qs(&self.s))? };
        Ok(())
    }

    /// Build the host metadata of one step (target batch, sampling, MTP batch) into the arena, upload it, run the
    /// cache ops / commits / slot inits, and return the device-side description of the step. `lane`: a prefill-only
    /// plan of the overlap lane: metadata in the lane's arena; cache ops and slot inits still on the decode stream,
    /// after which the lane stream waits for them ([`Lane`]).
    fn prepare(&mut self, plan: &StepPlan, lane: bool) -> Result<(StepDev, Vec<usize>)> {
        // k: drafts this step produces per sampling sequence; q: verify rows per decode sequence (1 + the drafts it
        // verifies, the same for every decode of the step, <= 1 + k_max).
        let k = plan.num_draft as usize;
        ensure!(k <= self.cfg.num_spec, "step drafts {k} > num_spec {}", self.cfg.num_spec);
        let q = plan.seqs.iter().find(|w| w.kind == WorkKind::Decode).map_or(1, |w| w.tokens.len());
        ensure!(q <= self.cfg.num_spec + 1, "decode seq verifies {} drafts > num_spec", q - 1);
        let stride = self.pt_stride;
        // ---- batch order: decode seqs (longest KV first), then prefill chunks (prompt-finishing ones first).
        // Longest-first decode order lets the attention decode kernel start the biggest KV-split chunks first
        // (its CTAs launch sequence-major in batch order; see attn::decode).
        let is_last = |i: usize| plan.seqs[i].kind == (WorkKind::Prefill { last: true });
        let mut order: Vec<usize> = (0..plan.seqs.len()).filter(|&i| plan.seqs[i].kind == WorkKind::Decode).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(plan.seqs[i].start_pos as usize + plan.seqs[i].tokens.len()));
        let bd = order.len();
        order.extend((0..plan.seqs.len()).filter(|&i| is_last(i)));
        let bpl = order.len() - bd;
        order.extend((0..plan.seqs.len()).filter(|&i| plan.seqs[i].kind == (WorkKind::Prefill { last: false })));
        let b = order.len();
        ensure!(b <= self.cfg.max_seqs, "step has {b} seqs > max_seqs");
        let t: usize = plan.num_tokens();
        ensure!(t <= self.cfg.max_step_tokens, "step has {t} tokens > max_step_tokens");
        if lane {
            let lt = self.lane.as_ref().expect("lane").ws.rows - self.cfg.max_seqs;
            ensure!(bd == 0 && t <= lt, "overlap plan with {bd} decode seqs / {t} tokens (lane holds {lt})");
        }
        for &i in &order[..bd] {
            ensure!(plan.seqs[i].tokens.len() == q, "decode seq with {} tokens, expected {q}", plan.seqs[i].tokens.len());
        }

        // The previous step's post-op loads complete before this step's first stream op.
        if self.ld.pending {
            self.s.wait_event(&self.ld.done)?;
            self.ld.pending = false;
        }

        // ---- GDN saves: pre_ops (decode boundaries of the previous step), post_ops (prefill chunk boundaries).
        // `backup_conflict`: this step's forward writes a checkpoint or KV page that an in-flight backup reads.
        self.bk.refresh()?;
        let mut backup_conflict = false;
        let mut pre_saves: HashMap<u32, (u32, u32)> = HashMap::new();
        let mut post_saves: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
        // Pre-op copies are this step's first device work.
        if !lane && plan.pre_ops.iter().any(|o| !matches!(o, CacheOp::GdnSave { .. })) {
            self.mark_gap_end()?;
        }
        for op in &plan.pre_ops {
            match *op {
                CacheOp::GdnSave { slot, pos, ckpt } => {
                    ensure!(pre_saves.insert(slot, (pos, ckpt)).is_none(), "two pre-op saves for slot {slot}");
                    backup_conflict |= self.bk.ckpt_busy(ckpt);
                }
                ref o => self.cache_op(o, CopyQueue::Compute)?,
            }
        }
        self.flush_copies()?;
        // This step's post-op loads may start here (see `Loads`).
        self.ld.started = false;
        if plan.post_ops.iter().any(|o| matches!(o, CacheOp::KvFromHost { .. } | CacheOp::CkptFromHost { .. })) {
            self.ld.start.record(&self.s)?;
        }
        for op in &plan.post_ops {
            if let CacheOp::GdnSave { slot, pos, ckpt } = *op {
                post_saves.entry(slot).or_default().push((pos, ckpt));
                backup_conflict |= self.bk.ckpt_busy(ckpt);
            }
        }

        // ---- target metadata
        let mut ids = Vec::with_capacity(t);
        let mut pos = Vec::with_capacity(t);
        let mut cu = vec![0i32];
        let mut kv_lens = Vec::with_capacity(b);
        let mut slots = Vec::with_capacity(b);
        // Reused across steps (a fresh multi-MiB zeroed allocation per step page-faults on every 4 KiB): each row
        // is the sequence's pages followed by zeros.
        let mut pt = std::mem::take(&mut self.pt_host);
        pt.clear();
        let kv_pages = self.plan.kv_pages;
        let mut ck_start = Vec::with_capacity(b);
        let mut ck_dst: Vec<i32> = Vec::new();
        let mut prefill_q = Vec::new();
        let mut prefill_kv = Vec::new();
        let mut decoding = vec![false; self.plan.slots];
        for (bi, &i) in order.iter().enumerate() {
            let w = &plan.seqs[i];
            let s0 = w.start_pos as usize;
            let len = w.tokens.len();
            let slot = w.slot as usize;
            ensure!(slot < self.plan.slots, "slot {slot} out of range");
            ensure!(
                w.pages.len() * PAGE_TOKENS >= s0 + len && w.pages.len() <= stride,
                "page table of seq {} has {} pages for {} tokens",
                w.req,
                w.pages.len(),
                s0 + len
            );
            ids.extend(w.tokens.iter().map(|&x| x as i32));
            pos.extend((s0..s0 + len).map(|p| p as i32));
            cu.push(cu.last().unwrap() + len as i32);
            kv_lens.push((s0 + len) as i32);
            slots.push(slot as i32);
            pt.extend(w.pages.iter().map(|&p| p as i32));
            ensure!(w.pages.iter().all(|&p| (p as usize) < kv_pages), "page out of range in seq {}", w.req);
            pt.resize((bi + 1) * stride, 0);
            // KV written this step (target + MTP layer, draft positions included): positions [s0-1, s0+len+k].
            if self.bk.any {
                let (lo, hi) = (s0.saturating_sub(1) / PAGE_TOKENS, (s0 + len + k) / PAGE_TOKENS);
                backup_conflict |= (lo..=hi.min(w.pages.len() - 1)).any(|j| self.bk.page_busy(w.pages[j]));
            }
            ck_start.push(ck_dst.len() as i32);
            if w.kind == WorkKind::Decode {
                decoding[slot] = true;
                // The GDN decode kernel first folds the slot's pending tokens (positions s0-n .. s0-1); at most one
                // boundary is crossed. Always one entry per decode seq (fixed layout for CUDA graphs).
                let n = self.slots[slot].pending as usize;
                ensure!(
                    self.slots[slot].len as usize == s0,
                    "slot {slot}: executor len {} != start_pos {s0}",
                    self.slots[slot].len
                );
                let crossed = s0 / PAGE_TOKENS - (s0 - n) / PAGE_TOKENS;
                let mut dst = -1i32;
                if let Some((p, c)) = pre_saves.remove(&w.slot) {
                    ensure!(
                        crossed == 1 && p as usize == s0 / PAGE_TOKENS * PAGE_TOKENS,
                        "bad decode GdnSave pos {p} (start {s0}, pending {n})"
                    );
                    dst = c as i32;
                }
                ck_dst.push(dst);
            } else {
                let crossed = (s0 + len) / PAGE_TOKENS - s0 / PAGE_TOKENS;
                let mut dst = vec![-1i32; crossed];
                for &(p, c) in post_saves.get(&w.slot).map(|v| v.as_slice()).unwrap_or(&[]) {
                    let kk = (p as usize / PAGE_TOKENS) as i64 - (s0 / PAGE_TOKENS) as i64 - 1;
                    ensure!(
                        p as usize % PAGE_TOKENS == 0 && kk >= 0 && (kk as usize) < crossed,
                        "bad prefill GdnSave pos {p} (chunk {s0}+{len})"
                    );
                    dst[kk as usize] = c as i32;
                }
                ck_dst.extend(dst);
                prefill_q.push(len as i32);
                prefill_kv.push((s0 + len) as i32);
            }
        }
        if ck_dst.is_empty() {
            ck_dst.push(-1);
        }
        // Remaining pre-op saves: slots not decoding this step -> standalone commit.
        let (mut c_slots, mut c_pos, mut c_start, mut c_dst) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (&slot, &(p, c)) in &pre_saves {
            ensure!(!decoding[slot as usize]);
            let sh = self.slots[slot as usize];
            let (len, n) = (sh.len as usize, sh.pending as usize);
            let crossed = len / PAGE_TOKENS - (len - n) / PAGE_TOKENS;
            let kk = (p as usize / PAGE_TOKENS) as i64 - ((len - n) / PAGE_TOKENS) as i64 - 1;
            ensure!(
                p as usize % PAGE_TOKENS == 0 && kk >= 0 && (kk as usize) < crossed,
                "bad commit GdnSave pos {p} (len {len}, pending {n})"
            );
            c_slots.push(slot as i32);
            c_pos.push(len as i32);
            c_start.push(c_dst.len() as i32);
            let mut dst = vec![-1i32; crossed];
            dst[kk as usize] = c as i32;
            c_dst.extend(dst);
        }
        // Logit rows: all decode rows, then the last row of each prompt-finishing prefill chunk.
        let mut lrows: Vec<i32> = (0..bd * q).map(|r| r as i32).collect();
        lrows.extend((bd..bd + bpl).map(|bi| cu[bi + 1] - 1));
        let pl_seq: Vec<i32> = (bd..bd + bpl).map(|bi| bi as i32).collect();
        let cu_rows_d: Vec<i32> = (0..=bd).map(|r| (r * q) as i32).collect();
        let cu_rows_p: Vec<i32> = (0..=bpl).map(|r| r as i32).collect();

        // ---- MTP batch: decode seqs (all q verify rows; ids/last rows/draft positions completed on the device
        // from the sampler output), prompt-finishing prefills, other prefill chunks. The first MTP pass writes the KV
        // of every row and runs the rest of the layer only on each drafting sequence's last row (`Fwd::mtp_first`).
        // Per drafting sequence s < bs and pass i < k, the query position step_pos[i*bs+s] and its KV length
        // step_kv[i*bs+s] = step_pos + 1: pass 0 = that last row, pass i >= 1 = draft i.
        let bs = bd + bpl;
        let mut m_ids = Vec::new();
        let mut m_pos = Vec::new();
        let mut m_src = Vec::new(); // source row in the (extended) target hidden buffer
        let mut pool_slots = Vec::new(); // hidden-pool rows appended after the target rows
        let mut m_cu = vec![0i32];
        let mut m_bi: Vec<usize> = Vec::new(); // target batch index of each MTP sequence
        let mut store_hidden: Vec<(u32, usize)> = Vec::new(); // (slot, target row)
        let mut last_rows = vec![0i32; bs];
        let mut pl_rows = Vec::with_capacity(bpl);
        let mut step_pos = vec![0i32; k * bs];
        let mut step_kv = vec![0i32; k * bs];
        // engine::mtp_meta puts pass i of decode seq b at pos0[b] + n_b - 1 + (i + 1): pass 0 at the last
        // committed row needs pos0 = first verify position - 1.
        let mut pos0 = Vec::with_capacity(bd);
        let mut mb = 0;
        if k > 0 {
            for (bi, &i) in order.iter().enumerate() {
                let w = &plan.seqs[i];
                let s0 = w.start_pos as usize;
                let row0 = cu[bi] as usize;
                let len = w.tokens.len();
                let before = m_ids.len();
                if bi < bd {
                    ensure!(s0 > 0, "decode seq {} at position 0", w.req);
                    pos0.push(s0 as i32 - 1);
                    for j in 0..q {
                        m_ids.push(0); // set by engine::mtp_meta
                        m_pos.push((s0 + j) as i32);
                        m_src.push((row0 + j) as i32);
                    }
                } else {
                    let sh = self.slots[w.slot as usize];
                    // Continuation of a chunked prompt: position s0-1 pairs the previous chunk's last hidden with
                    // this chunk's first token.
                    if s0 > 0 && sh.hidden_pos == s0 as i64 - 1 && w.init.is_none() {
                        m_ids.push(w.tokens[0] as i32);
                        m_pos.push((s0 - 1) as i32);
                        m_src.push((t + pool_slots.len()) as i32);
                        pool_slots.push(w.slot as i32);
                    }
                    for j in 0..len - 1 {
                        m_ids.push(w.tokens[j + 1] as i32);
                        m_pos.push((s0 + j) as i32);
                        m_src.push((row0 + j) as i32);
                    }
                    if bi < bs {
                        pl_rows.push(m_ids.len() as i32);
                        m_ids.push(0); // the sampled token, set on the device
                        m_pos.push((s0 + len - 1) as i32);
                        m_src.push((row0 + len - 1) as i32);
                    } else {
                        store_hidden.push((w.slot, row0 + len - 1));
                    }
                }
                let n = m_ids.len() - before;
                if n == 0 {
                    continue;
                }
                let end_pos = *m_pos.last().unwrap() as usize + 1;
                if bi < bs {
                    ensure!(
                        w.pages.len() * PAGE_TOKENS >= s0 + len + k,
                        "seq {}: pages cover {} < draft end {}",
                        w.req,
                        w.pages.len() * PAGE_TOKENS,
                        s0 + len + k
                    );
                }
                if (bd..bs).contains(&bi) {
                    let si = bi;
                    last_rows[si] = m_ids.len() as i32 - 1;
                    let lp = end_pos - 1;
                    for st in 0..k {
                        step_pos[st * bs + si] = (lp + st) as i32;
                        step_kv[st * bs + si] = (lp + st + 1) as i32;
                    }
                }
                m_cu.push(m_ids.len() as i32);
                m_bi.push(bi);
                mb += 1;
            }
        }
        let mt = m_ids.len();
        let step_cu: Vec<i32> = (0..=bs).map(|x| x as i32).collect();

        // ---- MTP attention window (EngineConfig::mtp_window): per drafting sequence a remapped page-table row
        // (sink pages, then the pages from the window start through the draft end) and the token offset `off`
        // between the real KV positions and that view (a position p >= window start is token p - off of the view).
        let wstride = mtp_window_stride(&self.cfg);
        let mut win_pt: Vec<i32> = Vec::new();
        let mut win_off: Vec<i32> = Vec::new();
        if wstride > 0 && mt > 0 && bs > 0 {
            let sink = self.cfg.mtp_sink.div_ceil(PAGE_TOKENS);
            win_pt = vec![0; bs * wstride];
            for (bi, &i) in order[..bs].iter().enumerate() {
                let w = &plan.seqs[i];
                let (s0, len) = (w.start_pos as usize, w.tokens.len());
                // First windowed query: the first verify row (decode); at a prompt end the first draft position, or
                // the last prompt row when the first pass is windowed too.
                let qmin = if bi < bd {
                    s0
                } else if self.cfg.mtp_window_first {
                    s0 + len - 1
                } else {
                    s0 + len
                };
                let last = (s0 + len + k - 1) / PAGE_TOKENS;
                let sk = sink.min(last + 1);
                let p0 = (qmin.saturating_sub(self.cfg.mtp_window) / PAGE_TOKENS).max(sk);
                let n = sk + last + 1 - p0;
                ensure!(n <= wstride && last < w.pages.len(), "MTP window row of seq {} has {n} pages", w.req);
                let row = &mut win_pt[bi * wstride..(bi + 1) * wstride];
                for (j, &p) in w.pages[..sk].iter().chain(&w.pages[p0..=last]).enumerate() {
                    row[j] = p as i32;
                }
                let off = ((p0 - sk) * PAGE_TOKENS) as i32;
                win_off.push(off);
            }
        }
        // ---- attention KV-split hints (attn::decode kv_skew): decode verify rows, the first MTP pass (drafting
        // sequences' full KV), the windowed MTP passes (view lengths).
        let skew_target = kv_skew(kv_lens[..bd].iter().map(|&l| l as i64));
        let skew_mtp = kv_skew(kv_lens[..bs].iter().map(|&l| l as i64));
        let skew_win = kv_skew(kv_lens[..bs].iter().zip(&win_off).map(|(&l, &o)| (l - o).max(1) as i64));

        // ---- RubiKV (--kv-format rubikv): every prefill sequence's FP8 image of keys [0, L) in the step's scratch
        // (rows bi >= bd of the scratch page table: consecutive shared scratch pages, or the sequence's kept pages,
        // rubikv::ImageKeep; decode sequences read the compressed storage, attn::decode_dl_rk), the window page table
        // (rows of the batch page table, -1 where a block has none), the checkpoint saves of this step's prefill chunks
        // (batch index, position, checkpoint: their sinks) and the commit CTAs (an upper bound of its tasks: decode
        // sequences complete at most one unit per step, so decode-only steps depend on the batch size only, as graphs
        // need). The scratch page tables hold the imaged rows [bd, b) only: one table, or one per target layer when some
        // image is kept (kept pages are per layer); with them, kept rows per imaged row.
        let mut rk_pt: Vec<i32> = Vec::new();
        let mut rk_wpt: Vec<i32> = Vec::new();
        let mut rk_snap: Vec<i32> = Vec::new();
        let mut rk_keep: Vec<i32> = Vec::new();
        let mut rk_enc = 0usize;
        let (mut rk_tables, mut rk_fresh, mut rk_decode) = (1usize, false, 0i64);
        if let Some(rk) = &self.pools.rk {
            rk_wpt = vec![-1; b * stride];
            for (bi, &i) in order[..b].iter().enumerate() {
                let wp = &plan.seqs[i].win_pages;
                ensure!(wp.len() <= stride, "window page table of seq {} longer than its page table", plan.seqs[i].req);
                for (x, &w) in rk_wpt[bi * stride..].iter_mut().zip(wp) {
                    *x = if w == q36_sched::WIN_NONE { -1 } else { w as i32 };
                }
            }
            let rows = b - bd;
            let kept = match self.rk_keep.as_mut() {
                Some(k) if !lane => {
                    let chunks: Vec<crate::rubikv::KeepChunk> = order[bd..]
                        .iter()
                        .map(|&i| {
                            let w = &plan.seqs[i];
                            let p0 = w.start_pos as usize;
                            crate::rubikv::KeepChunk {
                                req: w.req,
                                slot: w.slot,
                                init: w.init.is_some(),
                                p0,
                                l: p0 + w.tokens.len(),
                                last: w.kind == (WorkKind::Prefill { last: true }),
                            }
                        })
                        .collect();
                    k.plan(&chunks)
                }
                _ => Vec::new(),
            };
            if kept.iter().any(Option::is_some) {
                rk_tables = ATTN_LAYERS;
                rk_keep = vec![-1; rows];
            }
            rk_pt = vec![0; rk_tables * rows * stride];
            let mut next = 0usize;
            for bi in bd..b {
                let r = bi - bd;
                let l = kv_lens[bi] as usize;
                let p0 = plan.seqs[order[bi]].start_pos as usize;
                let n = l.div_ceil(PAGE_TOKENS);
                let kw = match bi.checked_sub(bd).and_then(|x| kept[..].get(x)).and_then(Option::as_ref) {
                    Some(img) => {
                        for t in 0..rk_tables {
                            let base = rk.scratch_pages + t * rk.keep_pages;
                            let row = &mut rk_pt[(t * rows + r) * stride..][..n];
                            for (x, &j) in row.iter_mut().zip(&img.pages) {
                                *x = (base + j as usize) as i32;
                            }
                        }
                        rk_keep[r] = img.kw;
                        img.kw
                    }
                    None => {
                        ensure!(
                            next + n <= rk.scratch_pages,
                            "RubiKV image scratch exhausted: step needs more than {} pages (--rubikv-scratch-pages)",
                            rk.scratch_pages
                        );
                        for t in 0..rk_tables {
                            for (j, x) in rk_pt[(t * rows + r) * stride..][..n].iter_mut().enumerate() {
                                *x = (next + j) as i32;
                            }
                        }
                        next += n;
                        -1
                    }
                };
                rk_fresh |= kw < 0 && p0 > 0;
                rk_decode += crate::rubikv::window_start(p0).saturating_sub((kw.max(0) as usize).max(16)) as i64;
            }
            // Commit tasks: 16 per completed unit (2 kv heads x 8 parts, attn_rk.cu encode_part), 8 per image block
            // copied to its window page and one for the sinks of a prefill chunk (rk_commit_kernel).
            rk_enc = 16 * bd;
            for (bi, &i) in order.iter().enumerate().skip(bd) {
                let w = &plan.seqs[i];
                let (p0, l) = (w.start_pos as usize, w.start_pos as usize + w.tokens.len());
                rk_enc += 16 * (l / 64 - p0 / 64) + 8 * (l.div_ceil(PAGE_TOKENS) - p0 / PAGE_TOKENS) + 1;
                for &(p, c) in post_saves.get(&w.slot).map(|v| v.as_slice()).unwrap_or(&[]) {
                    rk_snap.extend([bi as i32, p as i32, c as i32]);
                    rk_enc += 1;
                }
            }
        }
        // ---- single store (--kv-dtype fp8_k8v4pt_single): every prefill sequence's FP8 image of keys [0, L) in
        // consecutive scratch pages (rows bi >= bd of the image page table; the scheduler caps a step's image pages at
        // the scratch, CacheConfig::image_scratch_pages).
        let mut k8v4_pt: Vec<i32> = Vec::new();
        if let Some(sc) = &self.pools.k8v4 {
            k8v4_pt = vec![0; (b - bd) * stride];
            let mut next = 0usize;
            for bi in bd..b {
                let n = (kv_lens[bi] as usize).div_ceil(PAGE_TOKENS);
                ensure!(
                    next + n <= sc.num_pages,
                    "single-store image scratch exhausted: step needs more than {} pages (--k8v4-scratch-pages)",
                    sc.num_pages
                );
                for (j, x) in k8v4_pt[(bi - bd) * stride..][..n].iter_mut().enumerate() {
                    *x = (next + j) as i32;
                }
                next += n;
            }
        }

        // ---- slot inits (sampler state)
        let inits: Vec<(u32, &q36_sched::SlotInit)> =
            plan.seqs.iter().filter_map(|w| w.init.as_ref().map(|i| (w.slot, i))).collect();
        let init_ids: usize = inits.iter().map(|(_, i)| i.prompt.len() + i.output_tokens.len()).sum();

        // ---- push everything (sizes bound the arena; each push pads to 16 bytes)
        let bound = 64 * 1024
            + (t + mt) * 16
            + (b + mb) * (stride + 16) * 4
            + ck_dst.len() * 4
            + c_dst.len() * 4
            + init_ids * 4
            + inits.len() * 64
            + (k + 1) * bs * 32
            + pool_slots.len() * 4
            + (win_pt.len() + win_off.len() + k * bs) * 4
            + (rk_pt.len() + rk_wpt.len() + rk_snap.len() + rk_keep.len() + k8v4_pt.len()) * 4
            + 64;
        let m = if lane { &mut self.lane.as_mut().expect("lane").meta } else { &mut self.meta[self.par] };
        m.begin(bound)?;
        let d_ids = m.push(&ids)?;
        let d_pos = m.push(&pos)?;
        let d_cu = m.push(&cu)?;
        let d_kv = m.push(&kv_lens)?;
        let d_slots = m.push(&slots)?;
        let d_pt = m.push(&pt)?;
        let rk_step = if self.pools.rk.is_some() {
            // Device views indexed by batch row (rows < bd are never read).
            let back = |p: DevPtr, elems: usize| DevPtr(p.0 - (elems * 4) as u64);
            crate::forward::RkStep {
                pt: back(m.push(&rk_pt)?, bd * stride),
                pt_layer: if rk_tables > 1 { (b - bd) * stride } else { 0 },
                keep: if rk_keep.is_empty() { DevPtr::NULL } else { back(m.push(&rk_keep)?, bd) },
                fresh_rows: rk_fresh,
                decode_rows: rk_decode,
                wpt: m.push(&rk_wpt)?,
                snap: if rk_snap.is_empty() { DevPtr::NULL } else { m.push(&rk_snap)? },
                num_snap: rk_snap.len() / 3,
                enc_ctas: rk_enc,
            }
        } else {
            Default::default()
        };
        // Indexed by batch row (rows < bd are never read).
        let k8v4_dpt = if k8v4_pt.is_empty() {
            DevPtr::NULL
        } else {
            DevPtr(m.push(&k8v4_pt)?.0 - (bd * stride * 4) as u64)
        };
        let d_ckst = m.push(&ck_start)?;
        let d_ckdst = m.push(&ck_dst)?;
        let d_lrows = m.push(&lrows)?;
        let d_cu_rows_d = m.push(&cu_rows_d)?;
        let d_cu_rows_p = m.push(&cu_rows_p)?;
        let d_pl_seq = m.push(if pl_seq.is_empty() { &[0] } else { &pl_seq })?;
        // Outputs: out_d [bd*q] | nout_d [bd] | out_p [bpl] | nout_p [bpl] (one D2H of `res_len` after the sampler)
        // | drafts [k*bs] (device only).
        let res_len = bd * q + bd + 2 * bpl;
        let d_res = m.zeros((res_len + k * bs).max(1))?;
        let d_out_d = d_res;
        let d_nout_d = d_res.add(bd * q * 4);
        let d_out_p = d_nout_d.add(bd * 4);
        let d_nout_p = d_out_p.add(bpl * 4);
        let d_drafts = d_nout_p.add(bpl * 4);
        let mtp = if k > 0 && mt > 0 {
            let d_mids = m.push(&m_ids)?;
            let d_mpos = m.push(&m_pos)?;
            let d_src = m.push(&m_src)?;
            let d_pool = m.push(if pool_slots.is_empty() { &[0] } else { &pool_slots })?;
            let d_mcu = m.push(&m_cu)?;
            // The MTP batch normally holds every target sequence in target order: share its page table.
            let d_mpt = if m_bi.len() == b {
                d_pt
            } else {
                let rows: Vec<i32> =
                    m_bi.iter().flat_map(|&bi| pt[bi * stride..(bi + 1) * stride].iter().copied()).collect();
                m.push(&rows)?
            };
            let d_last = m.push(if last_rows.is_empty() { &[0] } else { &last_rows })?;
            let d_pl_rows = m.push(if pl_rows.is_empty() { &[0] } else { &pl_rows })?;
            let d_pos0 = m.push(if pos0.is_empty() { &[0] } else { &pos0 })?;
            let d_step_pos = m.push(if step_pos.is_empty() { &[0] } else { &step_pos })?;
            let d_step_kv = m.push(if step_kv.is_empty() { &[0] } else { &step_kv })?;
            let d_step_cu = m.push(&step_cu)?;
            let win = if win_off.is_empty() {
                None
            } else {
                Some(WinDev {
                    d_pt: m.push(&win_pt)?,
                    stride: wstride,
                    d_off: m.push(&win_off)?,
                    d_step_kv: m.zeros((k * bs).max(1))?,
                    kv_skew: skew_win,
                })
            };
            let mbd = bd;
            Some(MtpDev {
                batch: Batch {
                    t: mt,
                    b: mb,
                    bd: mbd,
                    td: mbd * q,
                    ids: ip(d_mids),
                    positions: ip(d_mpos),
                    cu: ip(d_mcu),
                    kv_lens: std::ptr::null(),
                    slots: std::ptr::null(),
                    page_table: ip(d_mpt),
                    pt_stride: stride,
                    ckpt_start: std::ptr::null(),
                    ckpt_dst: std::ptr::null(),
                    max_q_decode: q,
                    kv_skew: skew_mtp,
                    prefill_q_lens: vec![],
                    prefill_kv_lens: vec![],
                    prefill_plan: Default::default(),
                    prefill_fork: false,
                    decode_attn: None,
                    rk: Default::default(),
                    k8v4_pt: DevPtr::NULL,
                },
                d_src,
                d_pool,
                n_pool: pool_slots.len(),
                store_hidden: store_hidden.clone(),
                d_last,
                d_pl_rows,
                d_pos0,
                d_step_pos,
                d_step_kv,
                d_step_cu,
                bs,
                kv_skew: skew_mtp,
                win,
            })
        } else {
            None
        };
        let commit = if c_slots.is_empty() {
            None
        } else {
            Some((m.push(&c_slots)?, m.push(&c_pos)?, m.push(&c_start)?, m.push(&c_dst)?, c_slots.len()))
        };
        let mut sinit = None;
        if !inits.is_empty() {
            let mut sl = Vec::new();
            let mut params = Vec::new();
            let (mut cup, mut pid, mut cuo, mut oid) = (vec![0i32], Vec::new(), vec![0i32], Vec::new());
            let mut seeds = Vec::new();
            for &(_, init) in &inits {
                seeds.push(init.sampling.seed);
            }
            let seeds: Vec<u64> = seeds.into_iter().map(|s| s.unwrap_or_else(|| self.next_seed())).collect();
            for (&(slot, init), &seed) in inits.iter().zip(&seeds) {
                let sp = &init.sampling;
                sl.push(slot as i32);
                params.push(qk::sample::SlotParams {
                    temperature: sp.temperature,
                    top_k: sp.top_k,
                    top_p: sp.top_p,
                    presence_penalty: sp.presence_penalty,
                    repetition_penalty: sp.repetition_penalty,
                    reserved: 0,
                    seed,
                });
                if sp.repetition_penalty != 1.0 {
                    pid.extend(init.prompt.iter().map(|&x| x as i32));
                }
                cup.push(pid.len() as i32);
                oid.extend(init.output_tokens.iter().map(|&x| x as i32));
                cuo.push(oid.len() as i32);
            }
            let m = if lane { &mut self.lane.as_mut().expect("lane").meta } else { &mut self.meta[self.par] };
            sinit = Some((
                m.push(&sl)?,
                m.push_t(&params)?,
                m.push(&cup)?,
                m.push(if pid.is_empty() { &[0] } else { &pid })?,
                m.push(&cuo)?,
                m.push(if oid.is_empty() { &[0] } else { &oid })?,
                sl.len(),
            ));
        }
        // Metadata H2D on its own stream: it overlaps the previous step's MTP draft loop, which reads the other
        // parity's arena. The compute stream waits for it before this step's first use of the arena.
        if let Some(l) = self.lane.as_ref().filter(|_| lane) {
            l.meta.upload(&self.up)?;
            l.up_done.record(&self.up)?;
            self.s.wait_event(&l.up_done)?;
        } else {
            self.meta[self.par].upload(&self.up)?;
            self.up_done.record(&self.up)?;
            self.s.wait_event(&self.up_done)?;
            self.mark_gap_end()?;
        }
        if backup_conflict {
            self.wait_backups()?;
        }
        self.pt_host = pt;
        let st = qs(&self.s);

        // ---- RubiKV sinks of the pre-op saves (decode boundaries, standalone commits) into their checkpoint records,
        // before slot re-initialisations restore other checkpoints into reused slots (the window blocks are shared
        // window pages, referenced by the scheduler).
        if let Some(rk) = &self.pools.rk {
            let mut list = Vec::new();
            for op in &plan.pre_ops {
                if let CacheOp::GdnSave { slot, ckpt, .. } = *op {
                    for l in 0..ATTN_LAYERS {
                        list.push(qk::misc::CopyRegion {
                            dst: dp(rk.ckpt_sink(l, ckpt as usize)),
                            src: dp(rk.sink(l, slot as usize)),
                            bytes: qk::attn::RK_SINK_BYTES as i64,
                        });
                    }
                }
            }
            if !list.is_empty() {
                self.flush_copies()?;
                unsafe { qk::misc::copy_batch(&list, qs(&self.s))? };
            }
        }
        // ---- commits (before slot re-initialisation), slot inits
        let had_commit = commit.is_some();
        ensure!(!(lane && had_commit), "overlap plan with standalone GDN commits");
        if let Some((cs, cp, cst, cd, n)) = commit {
            // Every layer folds the same pending count n_commit[slot]: gdn::commit leaves n_commit alone and it
            // is reset once after the layer loop.
            let batch = qk::gdn::Batch {
                cu_seqlens: qk::DevPtr::NULL,
                positions: dp(cp),
                slots: dp(cs),
                ckpt_start: dp(cst),
                ckpt_dst: dp(cd),
            };
            for l in 0..GDN_LAYERS {
                unsafe {
                    qk::gdn::commit(
                        self.pools.gdn_state[l],
                        self.pools.gdn_ckpt[l],
                        batch,
                        dp(self.pools.n_commit),
                        n as i64,
                        st,
                    )?
                };
            }
            for &s in &c_slots {
                self.slots[s as usize].pending = 0;
                unsafe { self.s.memset(self.pools.n_commit.add(s as usize * 4), 0, 4)? };
            }
        }
        let mut restores = Vec::new();
        for w in &plan.seqs {
            if let Some(init) = &w.init {
                self.slots[w.slot as usize] = SlotHost { pending: 0, len: w.start_pos, hidden_pos: -1 };
                unsafe { self.s.memset(self.pools.n_commit.add(w.slot as usize * 4), 0, 4)? };
                match init.gdn {
                    GdnInit::Zero => ensure!(w.start_pos == 0, "GdnInit::Zero with start_pos {}", w.start_pos),
                    GdnInit::FromCkpt(c) => {
                        ensure!((c as usize) < self.plan.ckpts && w.start_pos as usize % PAGE_TOKENS == 0);
                        restores.push((c, w.slot, w.start_pos));
                    }
                }
            }
        }
        self.restore_ckpts(&restores)?;
        if let Some((sl, params, cup, pid, cuo, oid, n)) = sinit {
            unsafe {
                qk::sample::slot_init(
                    self.sample_st,
                    dp(params),
                    Some(qk::sample::TokenLists { cu: dp(cup), ids: dp(pid) }),
                    Some(qk::sample::TokenLists { cu: dp(cuo), ids: dp(oid) }),
                    dp(sl),
                    n as i64,
                    qs(&self.s),
                )?
            };
        }
        for &i in &order[bd..] {
            let w = &plan.seqs[i];
            let sh = self.slots[w.slot as usize];
            ensure!(
                sh.pending == 0 && sh.len == w.start_pos,
                "prefill on slot {} with pending {} len {} (start {})",
                w.slot,
                sh.pending,
                sh.len,
                w.start_pos
            );
        }
        if let Some(l) = self.lane.as_ref().filter(|_| lane) {
            l.start.record(&self.s)?;
            l.s.wait_event(&l.start)?;
        }

        let graphable = bpl == 0 && b == bd && !had_commit && plan.seqs.iter().all(|w| w.init.is_none());
        let dev = StepDev {
            target: Batch {
                t,
                b,
                bd,
                td: bd * q,
                ids: ip(d_ids),
                positions: ip(d_pos),
                cu: ip(d_cu),
                kv_lens: ip(d_kv),
                slots: ip(d_slots),
                page_table: ip(d_pt),
                pt_stride: stride,
                ckpt_start: ip(d_ckst),
                ckpt_dst: ip(d_ckdst),
                max_q_decode: q,
                kv_skew: skew_target,
                prefill_q_lens: prefill_q,
                prefill_kv_lens: prefill_kv,
                prefill_plan: Default::default(),
                prefill_fork: false,
                decode_attn: None,
                rk: rk_step,
                k8v4_pt: k8v4_dpt,
            },
            bpl,
            kd: k,
            nrows: lrows.len(),
            d_lrows,
            d_cu_rows_d,
            d_cu_rows_p,
            d_pl_seq,
            d_out_d,
            d_nout_d,
            d_out_p,
            d_nout_p,
            d_drafts,
            d_res,
            res_len,
            par: self.par,
            mtp,
            graphable,
        };
        Ok((dev, order))
    }

    /// Graph key of a graphable step: its decode attention launches' KV splits are fixed at capture (they depend
    /// on the kv_skew hints), so batches whose lengths need another split get their own graphs.
    fn graph_key(&self, d: &StepDev) -> GraphKey {
        let ws = self.ws.attn_ws_bytes;
        let splits = |n: usize, q: usize, max_kv: usize, skew: i64| -> i64 {
            if n == 0 {
                return 0;
            }
            decode_splits(n as i64, q as i64, max_kv as i64, skew, ws)
        };
        let t = &d.target;
        // The MTP passes' attention with NVFP4 MTP KV (attn::decode_kv4, first pass and windowed passes too) splits the
        // KV on the device: no split in the key.
        let (mtp, win) = match &d.mtp {
            Some(m) if self.cfg.mtp_kv != MtpKv::Nvfp4 => (
                splits(m.bs, 1, self.cfg.max_model_len, m.kv_skew),
                m.win.as_ref().map_or(0, |w| splits(m.bs, 1, w.stride * PAGE_TOKENS, w.kv_skew)),
            ),
            _ => (0, 0),
        };
        // attn::decode_dl (die-aware attention) splits the KV on the device: no split in the key.
        let target = if self.fwd().uses_decode_dl(t.bd, t.max_q_decode) {
            0
        } else {
            splits(t.bd, t.max_q_decode, self.cfg.max_model_len, t.kv_skew)
        };
        GraphKey { b: t.b, q: t.max_q_decode, kd: d.kd, par: self.par, splits: [target, mtp, win] }
    }

    /// Capture the decode graph of the prepared graphable step `d` (key `key`, metadata arena base `base`) and keep
    /// its executable; nothing is launched. Returns the seconds it took.
    fn capture_graph(&mut self, d: &StepDev, key: GraphKey, base: DevPtr) -> Result<f64> {
        let t0 = Instant::now();
        self.s.begin_capture()?;
        // The verified event of this parity (graphs are keyed by parity) as an event-record node.
        let v = &self.verified[self.par];
        let r = self.device_target(d).and_then(|_| v.record_external(&self.vcopy).map_err(Into::into));
        let r = r.and_then(|_| self.device_mtp(d)).and_then(|_| self.join_result());
        let g = self.s.end_capture();
        r?;
        let g = g?;
        if let Some(dir) = std::env::var_os("Q36_GRAPH_AUDIT") {
            let a = g.pdl_audit()?;
            tracing::info!(
                "graph {key:?}: {} kernels, kernel->kernel edges {} programmatic / {} full",
                a.kernels,
                a.programmatic,
                a.full
            );
            let path = std::path::Path::new(&dir).join(format!("graph-{}.txt", self.stats.graph_captures));
            std::fs::write(&path, format!("{key:?}\n{}\n", a.lines.join("\n")))?;
        }
        let exec = g.instantiate()?;
        self.graphs.insert(key, (base, exec));
        self.stats.graph_captures += 1;
        Ok(t0.elapsed().as_secs_f64())
    }

    /// Before serving: the decode graphs of the synthetic decode-only `batches` ([`precapture_batches`]; both metadata
    /// parities; prepared and captured, never launched). Their memory is in the memory plan ([`GRAPH_BYTES`] per
    /// graph). A step whose graph is missing captures it on first use (inside the step).
    fn precapture_graphs(&mut self, batches: &[(usize, usize)]) -> Result<()> {
        if batches.is_empty() {
            return Ok(());
        }
        let t0 = Instant::now();
        let (free0, _) = q36_cuda::mem_info()?;
        let (k, q) = (self.cfg.num_spec, self.cfg.num_spec + 1);
        let saved = (self.par, self.slots.clone());
        let before = self.graphs.len();
        for par in 0..2 {
            self.par = par;
            for &(b, long) in batches {
                let seqs = (0..b)
                    .map(|i| {
                        let s0 = if i == 0 { long } else { PAGE_TOKENS };
                        q36_sched::SeqWork {
                            req: i as u64,
                            slot: i as u32,
                            init: None,
                            tokens: vec![0; q],
                            start_pos: s0 as u32,
                            pages: vec![0; (s0 + q + k).div_ceil(PAGE_TOKENS)],
                            // RubiKV: window page 0 for every block (nothing is cached yet at capture time).
                            win_pages: if self.pools.rk.is_some() {
                                vec![0; (s0 + q + k).div_ceil(PAGE_TOKENS)]
                            } else {
                                Vec::new()
                            },
                            kind: WorkKind::Decode,
                        }
                    })
                    .collect::<Vec<_>>();
                for w in &seqs {
                    self.slots[w.slot as usize] = SlotHost { pending: 0, len: w.start_pos, hidden_pos: -1 };
                }
                let plan = StepPlan { pre_ops: Vec::new(), seqs, post_ops: Vec::new(), num_draft: k as u32 };
                let (d, _) = self.prepare(&plan, false)?;
                ensure!(d.graphable, "synthetic decode batch of {b} not graphable");
                let key = self.graph_key(&d);
                let base = self.meta[self.par].base();
                if !matches!(self.graphs.get(&key), Some((bse, _)) if *bse == base) {
                    self.capture_graph(&d, key, base)?;
                }
            }
        }
        self.s.synchronize()?;
        (self.par, self.slots) = saved;
        let (free1, _) = q36_cuda::mem_info()?;
        let mib = |b: usize| b as f64 / (1u64 << 20) as f64;
        let n = self.graphs.len() - before;
        let used = free0.saturating_sub(free1);
        tracing::info!(
            "pre-captured {n} decode graphs (all KV-split keys up to {} sequences, the equal-length key up to {}; both \
             parities) in {:.2} s: {:.0} MiB of device memory ({:.2} MiB per graph), {:.0} MiB planned",
            self.cfg.graph_precapture_max_b.min(self.cfg.max_seqs),
            batches.last().map_or(0, |&(b, _)| b),
            t0.elapsed().as_secs_f64(),
            mib(used),
            mib(used) / n.max(1) as f64,
            mib(2 * batches.len() * GRAPH_BYTES)
        );
        if used > 2 * batches.len() * GRAPH_BYTES {
            tracing::warn!("pre-captured decode graphs exceed their memory plan; the excess comes out of the reserve");
        }
        Ok(())
    }

    /// Enqueue the target part of a step: draft ids of the verify rows, target forward, logits, verification and
    /// the copy of the committed tokens to `out_host[d.par]`. Contains no host synchronization and no
    /// host-dependent control flow beyond `d`, so it can be captured.
    fn device_target(&self, d: &StepDev) -> Result<()> {
        let b = &d.target;
        let q = b.max_q_decode;
        let bd = b.bd;
        let st = qs(&self.s);
        let l = self.main_ref(d.par);
        unsafe {
            qk::engine::fill_drafts(
                b.ids.into(),
                dp(self.slot_drafts.ptr()),
                self.cfg.num_spec.max(1) as i64,
                b.slots.into(),
                bd as i64,
                q as i64,
                st,
            )?
        };
        if b.b > 0 {
            let mut tb = b.clone();
            self.fwd_on(l).target(&mut tb, l.staging)?;
        }
        self.target_head(d, l)?;
        // The result copy goes to `vcopy`, forked here (joined by `join_result` at the end of the step): the MTP part
        // goes on right after the sampler. A memcpy node on the compute stream ends the PDL chain: the kernel after it
        // launches only once the copy completed, so the copy sat on the critical path.
        self.vfork.record(&self.s)?;
        self.vcopy.wait_event(&self.vfork)?;
        if d.res_len > 0 {
            unsafe { self.vcopy.d2h(self.out_host[d.par].as_ptr(), d.d_res, d.res_len * 4)? };
        }
        Ok(())
    }

    /// Logits of the step's logit rows (from the final hidden in `l.ws.h`) and the samplers: verification of the
    /// decode rows, one token per prompt-finishing prefill chunk.
    fn target_head(&self, d: &StepDev, l: LaneRef<'_>) -> Result<()> {
        let b = &d.target;
        let q = b.max_q_decode;
        let bd = b.bd;
        let st = l.s.raw();
        let ws = l.ws;
        let hd = HIDDEN as i64;
        if d.nrows > 0 {
            // Logit rows: the decode rows [0, bd * q) are rows [0, bd * q) of ws.h, read in place; only the last rows
            // of prompt-finishing prefill chunks need a gather.
            let x = if d.bpl == 0 {
                ws.h
            } else {
                unsafe {
                    qk::misc::gather_rows(dp(ws.hl), hd, dp(ws.h), hd, dp(d.d_lrows), d.nrows as i64, hd, st.into())?
                };
                ws.hl
            };
            self.target_logits(l, x, d.nrows)?;
            if bd > 0 {
                unsafe {
                    qk::sample::verify(
                        &qk::sample::VerifyArgs {
                            out_tokens: dp(d.d_out_d),
                            ld_out_tokens: q as i64,
                            num_out: dp(d.d_nout_d),
                            slot_num_out: Some(dp(self.pools.n_commit)),
                            state: self.sample_st,
                            logits: dp(ws.logits),
                            ld_logits: VOCAB as i64,
                            drafts: Some(b.ids.wrapping_add(1).into()),
                            ld_drafts: q as i64,
                            draft_q: self.draft_q,
                            cu_rows: dp(d.d_cu_rows_d),
                            req_seq: None,
                            slots: b.slots.into(),
                            kv_lens: b.kv_lens.into(),
                            num_reqs: bd as i64,
                            num_rows: (bd * q) as i64,
                            max_rows_per_req: q as i64,
                            vocab: VOCAB as i64,
                            workspace: dp(ws.sample_ws),
                            workspace_bytes: ws.sample_ws_bytes,
                        },
                        st.into(),
                    )?
                };
            }
            if d.bpl > 0 {
unsafe {
                    qk::sample::verify(
                        &qk::sample::VerifyArgs {
                            out_tokens: dp(d.d_out_p),
                            ld_out_tokens: 1,
                            num_out: dp(d.d_nout_p),
                            slot_num_out: None,
                            state: self.sample_st,
                            logits: dp(ws.logits.add(bd * q * VOCAB * 2)),
                            ld_logits: VOCAB as i64,
                            drafts: None,
                            ld_drafts: 0,
                            draft_q: self.draft_q,
                            cu_rows: dp(d.d_cu_rows_p),
                            req_seq: Some(dp(d.d_pl_seq)),
                            slots: b.slots.into(),
                            kv_lens: b.kv_lens.into(),
                            num_reqs: d.bpl as i64,
                            num_rows: d.bpl as i64,
                            max_rows_per_req: 1,
                            vocab: VOCAB as i64,
                            workspace: dp(ws.sample_ws),
                            workspace_bytes: ws.sample_ws_bytes,
                        },
                        st.into(),
                    )?
                };
            }
        }
        Ok(())
    }

    /// Join the result-copy stream back into the compute stream (end of a step's device work).
    fn join_result(&self) -> Result<()> {
        self.vjoin.record(&self.vcopy)?;
        self.s.wait_event(&self.vjoin)?;
        Ok(())
    }

    /// Enqueue the MTP part of a step (draft loop over the sequences that sampled a token; their drafts go to
    /// `slot_drafts`). Capturable like [`Self::device_target`], which it follows on the stream.
    fn device_mtp(&self, d: &StepDev) -> Result<()> {
        let l = self.main_ref(d.par);
        if let Some(m) = &d.mtp {
            self.mtp_begin(d, m, l)?;
            if m.bs > 0 {
                for i in 1..d.kd {
                    self.mtp_pass(d, m, i, l)?;
                }
                self.mtp_end(d, m, l)?;
            }
        }
        Ok(())
    }

    /// MTP part, first stage: the MTP batch metadata from the sampler output, the hidden inputs, the first MTP pass
    /// and draft 1 of every drafting sequence.
    fn mtp_begin(&self, d: &StepDev, m: &MtpDev, l: LaneRef<'_>) -> Result<()> {
        let k = d.kd;
        let b = &d.target;
        let q = b.max_q_decode;
        let bd = b.bd;
        let st = l.s.raw();
        let ws = l.ws;
        let fwd = self.fwd_on(l);
        let hd = HIDDEN as i64;
        {
            let bs = m.bs;
            // Complete the MTP ids / last rows / per-pass query positions (and their window KV lengths) from the
            // sampler output.
            let (kv_off, step_kv_win) = match &m.win {
                Some(w) => (Some(dp(w.d_off)), Some(dp(w.d_step_kv))),
                None => (None, None),
            };
            unsafe {
                qk::engine::mtp_meta(
                    &qk::engine::MtpMetaArgs {
                        ids: m.batch.ids.into(),
                        last_rows: dp(m.d_last),
                        step_pos: dp(m.d_step_pos),
                        step_kv: dp(m.d_step_kv),
                        step_kv_win,
                        ld_step: bs as i64,
                        out_tokens: dp(d.d_out_d),
                        ld_out_tokens: q as i64,
                        num_out: dp(d.d_nout_d),
                        prefill_tokens: dp(d.d_out_p),
                        pos0: dp(m.d_pos0),
                        prefill_rows: dp(m.d_pl_rows),
                        kv_off,
                        num_decodes: bd as i64,
                        q_len: q as i64,
                        num_prefills: d.bpl as i64,
                        num_steps: k as i64,
                    },
                    st.into(),
                )?
            };
            // Hidden inputs: append hidden-pool rows after the target rows (the first MTP pass reads MTP row r's
            // hidden at ws.h row d_src[r]), then keep the last hidden of every non-final prefill chunk for its next
            // chunk.
            let t = b.t;
            if m.n_pool > 0 {
                unsafe {
                    qk::misc::gather_rows(
                        dp(ws.h.add(t * HIDDEN * 2)),
                        hd,
                        dp(self.hidden_pool.ptr()),
                        hd,
                        dp(m.d_pool),
                        m.n_pool as i64,
                        hd,
                        st.into(),
                    )?
                };
            }
            for &(slot, row) in &m.store_hidden {
                unsafe {
                    l.s.d2d(
                        self.hidden_pool.ptr().add(slot as usize * HIDDEN * 2),
                        ws.h.add(row * HIDDEN * 2),
                        HIDDEN * 2,
                    )?
                };
            }
            // Pass 0: the KV of every MTP row, the rest of the layer only for each drafting sequence's last row.
            let attn_view = |i: usize| m.win.as_ref().map(|w| w.attn(w.d_step_kv.add(i * bs * 4)));
            let sel = MtpRows {
                n: bs,
                rows: ip(m.d_last),
                cu: ip(m.d_step_cu),
                kv_lens: ip(m.d_step_kv),
                kv_skew: m.kv_skew,
                attn: if self.cfg.mtp_window_first { attn_view(0) } else { None },
            };
            let head = self.draft_head(bs).map(|h| &h.w);
            fwd.mtp_first(&m.batch, ws.h, ip(m.d_src), &sel, head)?;
            if bs > 0 {
                self.draft_tokens(l, d.d_drafts, 0, ws.h, bs, b.slots, m.d_step_kv)?;
            }
        }
        Ok(())
    }

    /// MTP draft pass `i` (1 <= i < kd): draft i + 1 of every drafting sequence.
    fn mtp_pass(&self, d: &StepDev, m: &MtpDev, i: usize, l: LaneRef<'_>) -> Result<()> {
        let bs = m.bs;
        let attn_view = |i: usize| m.win.as_ref().map(|w| w.attn(w.d_step_kv.add(i * bs * 4)));
        let head = self.draft_head(bs).map(|h| &h.w);
        let step = Batch {
            t: bs,
            b: bs,
            bd: bs,
            td: bs,
            ids: ip(d.d_drafts.add((i - 1) * bs * 4)),
            positions: ip(m.d_step_pos.add(i * bs * 4)),
            cu: ip(m.d_step_cu),
            kv_lens: ip(m.d_step_kv.add(i * bs * 4)),
            slots: std::ptr::null(),
            page_table: m.batch.page_table,
            pt_stride: m.batch.pt_stride,
            ckpt_start: std::ptr::null(),
            ckpt_dst: std::ptr::null(),
            max_q_decode: 1,
            kv_skew: m.kv_skew,
            prefill_q_lens: vec![],
            prefill_kv_lens: vec![],
            prefill_plan: Default::default(),
            prefill_fork: false,
            decode_attn: attn_view(i),
            rk: Default::default(),
            k8v4_pt: DevPtr::NULL,
        };
        self.fwd_on(l).mtp(&step, l.ws.h, head)?;
        self.draft_tokens(l, d.d_drafts, i, l.ws.h, bs, d.target.slots, m.d_step_kv)
    }

    /// MTP part, last stage: the step's drafts into the sequences' `slot_drafts` rows.
    fn mtp_end(&self, d: &StepDev, m: &MtpDev, l: LaneRef<'_>) -> Result<()> {
        unsafe {
            qk::engine::store_drafts(
                dp(self.slot_drafts.ptr()),
                self.cfg.num_spec as i64,
                dp(d.d_drafts),
                d.target.slots.into(),
                m.bs as i64,
                d.kd as i64,
                qs(l.s),
            )?
        };
        Ok(())
    }

    fn run_step(&mut self, plan: &StepPlan) -> Result<StepResult> {
        let t0 = Instant::now();
        self.gap_end_marked = false;
        let _step_range = Nvtx::push(&step_label(self.steps, plan));
        if self.lane_conflict(plan) {
            self.lane_drain()?;
            self.stats.overlap_drains += 1;
        }
        let prep_range = Nvtx::push(c"prepare");
        let (d, order) = self.prepare(plan, false)?;
        let use_graph = self.cfg.cuda_graphs && d.graphable && d.target.b > 0;
        let t1 = Instant::now();
        self.stats.prepare += (t1 - t0).as_secs_f64();
        drop(prep_range);
        let launch_range = Nvtx::push(if use_graph { c"graph" } else { c"eager" });
        if use_graph {
            let key = self.graph_key(&d);
            let base = self.meta[self.par].base();
            let ok = matches!(self.graphs.get(&key), Some((bse, _)) if *bse == base);
            if !ok {
                let dt = self.capture_graph(&d, key, base)?;
                tracing::info!("captured decode graph {key:?} in {:.1} ms", dt * 1e3);
            }
            self.graphs[&key].1.launch(&self.s)?;
            self.stats.graph_steps += 1;
        } else {
            self.device_target(&d)?;
            self.verified[self.par].record(&self.vcopy)?;
            self.device_mtp(&d)?;
            self.join_result()?;
            self.stats.eager_steps += 1;
        }
        self.post_ops(plan)?;
        self.gap_start[self.par].record(&self.s)?;
        drop(launch_range);
        let sync_range = Nvtx::push(c"sync");
        let t2 = Instant::now();
        // Wait for the committed tokens only (the MTP draft loop keeps running), with a watchdog instead of a
        // blocking synchronize: a device hang becomes an error naming the step.
        while !self.verified[self.par].is_done()? {
            if t2.elapsed().as_secs() >= STEP_TIMEOUT_S {
                bail!(
                    "step {} did not finish within {STEP_TIMEOUT_S} s (device hang?): {} decode seqs, {} prefill seqs \
                     ({} prompt-finishing), {} tokens, max kv {}, {}",
                    self.steps,
                    d.target.bd,
                    d.target.b - d.target.bd,
                    d.bpl,
                    d.target.t,
                    d.target.prefill_kv_lens.iter().max().copied().unwrap_or(0),
                    if use_graph { "graph" } else { "eager" }
                );
            }
            // Launch the next stage of the overlap lane's plan while the step runs: one stage (one layer's
            // launches) between polls keeps the next step's launch well inside its slack.
            if !self.lane_pump()? {
                std::thread::yield_now();
            }
        }
        let sync = t2.elapsed().as_secs_f64();
        // The previous step's events and this step's gap end completed before this step's sampler output.
        let (gpu_idle, prev_tail) = if self.steps > 0 {
            let p = self.par ^ 1;
            let idle = f64::from(self.gap_end[self.par].elapsed_ms(&self.gap_start[p])?).max(0.0) * 1e-3;
            let tail = f64::from(self.gap_start[p].elapsed_ms(&self.verified[p])?).max(0.0) * 1e-3;
            (idle, tail)
        } else {
            (0.0, 0.0)
        };
        self.last_timing = StepTiming {
            prepare: (t1 - t0).as_secs_f64(),
            launch: (t2 - t1).as_secs_f64(),
            sync,
            gpu_idle,
            prev_tail,
        };
        self.stats.launch += self.last_timing.launch;
        self.stats.sync += sync;
        self.stats.gpu_idle += gpu_idle;
        drop(sync_range);

        let oh = &self.out_host[d.par].as_slice::<i32>()[..d.res_len];
        let results = Self::results(&mut self.slots, plan, &d, &order, oh)?;
        self.par ^= 1;
        Ok(StepResult { seqs: results })
    }

    /// Post ops (GDN saves are done by the GDN kernels). D2H backups go to the backup stream, after everything the
    /// compute stream has enqueued so far; H2D loads go to the load stream (started after this step's pre-op copies,
    /// waited for by the next step).
    fn post_ops(&mut self, plan: &StepPlan) -> Result<()> {
        let mut following = false;
        for op in &plan.post_ops {
            match op {
                CacheOp::GdnSave { .. } => {}
                CacheOp::KvToHost { .. } | CacheOp::CkptToHost { .. } => {
                    if !following {
                        self.flush_copies()?;
                        self.bk.follow(&self.s)?;
                        following = true;
                    }
                    self.cache_op(op, CopyQueue::Backup)?;
                }
                CacheOp::KvFromHost { .. } | CacheOp::CkptFromHost { .. } => self.cache_op(op, CopyQueue::Load)?,
                CacheOp::KvCopy { .. } => {
                    self.cache_op(op, CopyQueue::Compute)?;
                    following = false;
                }
            }
        }
        self.flush_loads()?;
        self.flush_copies()?;
        self.flush_backups()
    }

    /// Step results from the committed-token outputs `oh` (drafts stay on the device: placeholders for the
    /// scheduler) and the host slot mirror update.
    fn results(
        slots: &mut [SlotHost],
        plan: &StepPlan,
        d: &StepDev,
        order: &[usize],
        oh: &[i32],
    ) -> Result<Vec<SeqResult>> {
        let (k, q) = (d.kd, d.target.max_q_decode);
        let bd = d.target.bd;
        let bs = bd + d.bpl;
        let mut results: Vec<SeqResult> = vec![SeqResult::default(); plan.seqs.len()];
        for (bi, &i) in order.iter().enumerate() {
            let w = &plan.seqs[i];
            let r = &mut results[i];
            if bi < bd {
                let n = oh[bd * q + bi] as usize;
                ensure!((1..=q).contains(&n), "sampler returned {n} tokens for decode seq {}", w.req);
                r.tokens = oh[bi * q..bi * q + n].iter().map(|&x| x as u32).collect();
            } else if bi < bs {
                r.tokens = vec![oh[bd * q + bd + (bi - bd)] as u32];
            }
            if bi < bs && k > 0 {
                r.drafts = vec![0; k];
            }
            let sh = &mut slots[w.slot as usize];
            if bi < bd {
                sh.pending = r.tokens.len() as u32;
                sh.len = w.start_pos + r.tokens.len() as u32;
                sh.hidden_pos = -1;
            } else {
                sh.pending = 0;
                sh.len = w.start_pos + w.tokens.len() as u32;
                sh.hidden_pos = if bi < bs || k == 0 { -1 } else { (sh.len - 1) as i64 };
            }
        }
        Ok(results)
    }

    /// A decode-lane step must not run concurrently with the overlap lane's in-flight plan: it carries prefill
    /// rows (a second prefill attention: two `kf` grids, or a `kf` grid next to the mixed step's own forks) or its
    /// target attention would run attn::decode_dl. `kf` and DL are persistent grids whose CTAs wait on other CTAs
    /// of their grid, so each needs all its CTAs resident; concurrently each can hold SMs the other needs (device
    /// hang). Every other kernel of a decode step retires its CTAs unconditionally. This holds whatever the
    /// scheduler's overlap threshold is.
    fn lane_conflict(&self, plan: &StepPlan) -> bool {
        if self.lane.as_ref().is_none_or(|l| l.job.is_none()) {
            return false;
        }
        let decode: Vec<&q36_sched::SeqWork> = plan.seqs.iter().filter(|w| w.kind == WorkKind::Decode).collect();
        let q = decode.first().map_or(1, |w| w.tokens.len());
        decode.len() < plan.seqs.len() || self.fwd().uses_decode_dl(decode.len(), q)
    }

    /// Launch every remaining stage of the overlap lane's plan and order the decode stream after its end.
    fn lane_drain(&mut self) -> Result<()> {
        while self.lane_pump()? {}
        if let Some(l) = &self.lane {
            if l.job.is_some() {
                self.s.wait_event(&l.done)?;
            }
        }
        Ok(())
    }

    /// Launch the next stage of the overlap lane's plan; false if there is none.
    fn lane_pump(&mut self) -> Result<bool> {
        let Some(mut job) = self.lane.as_mut().and_then(|l| l.job.take()) else { return Ok(false) };
        let r = if job.stage < job.stages { self.lane_stage(&mut job).map(|_| true) } else { Ok(false) };
        if r.as_ref().is_ok_and(|&x| x) {
            job.stage += 1;
        }
        self.lane.as_mut().expect("lane").job = Some(job);
        r
    }

    /// [`Executor::prefill_launch`]: the plan's cache ops and slot inits on the decode stream, its post-op loads on
    /// the load stream, then the first stage of its forward on the lane (the rest from [`Self::lane_pump`]).
    fn lane_launch(&mut self, plan: &StepPlan) -> Result<()> {
        let _r = Nvtx::push(c"overlap launch");
        let Some(lane) = &self.lane else { bail!("no overlap lane (--overlap-prefill-tokens 0)") };
        ensure!(lane.job.is_none(), "overlap plan launched while another is in flight");
        ensure!(
            plan.seqs.iter().all(|w| w.kind != WorkKind::Decode),
            "overlap plan with decode work"
        );
        ensure!(
            plan.post_ops.iter().all(|o| !matches!(o, CacheOp::KvCopy { .. })),
            "overlap plan with post-op page copies (they would run before its forward)"
        );
        let (d, order) = self.prepare(plan, true)?;
        self.post_ops(plan)?;
        let stages = Self::lane_stages(&d);
        let job = LaneJob { d, order, stage: 0, stages, launched: Instant::now() };
        self.lane.as_mut().expect("lane").job = Some(job);
        self.stats.overlap_plans += 1;
        self.lane_pump()?;
        Ok(())
    }

    /// Stages of a lane plan: embedding, the target layers, final norm + head + sampler, the MTP part (first pass,
    /// passes 1..kd, draft store), result copy + `done`.
    fn lane_stages(d: &StepDev) -> usize {
        let mtp = d.mtp.as_ref().map_or(0, |m| if m.bs > 0 { d.kd.max(1) + 1 } else { 1 });
        LAYERS + 3 + mtp
    }

    fn lane_stage(&self, job: &mut LaneJob) -> Result<()> {
        let lane = self.lane.as_ref().expect("lane");
        let l = lane.lref();
        let fwd = self.fwd_on(l);
        let i = job.stage;
        let d = &mut job.d;
        let mtp0 = LAYERS + 2;
        if i == 0 {
            fwd.target_begin(&d.target)?;
        } else if i <= LAYERS {
            fwd.target_layer(&mut d.target, i - 1, l.staging)?;
        } else if i == LAYERS + 1 {
            fwd.target_end(&d.target)?;
            self.target_head(d, l)?;
        } else if i + 1 < job.stages {
            let m = d.mtp.as_ref().expect("MTP stage without an MTP batch");
            match i - mtp0 {
                0 => self.mtp_begin(d, m, l)?,
                p if p < d.kd => self.mtp_pass(d, m, p, l)?,
                _ => self.mtp_end(d, m, l)?,
            }
        } else {
            if d.res_len > 0 {
                unsafe { l.s.d2h(lane.out_host.as_ptr(), d.d_res, d.res_len * 4)? };
            }
            lane.done.record(l.s)?;
        }
        Ok(())
    }
}

/// Decode CUDA graph key: batch size, verify rows / draft count, parity (metadata arena), KV splits of the decode attention launches (target,
/// MTP passes over the full KV, windowed MTP passes; `attn::decode_splits`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct GraphKey {
    b: usize,
    /// Verify rows per decode sequence and drafts per sampling sequence of the step.
    q: usize,
    kd: usize,
    par: usize,
    splits: [i64; 3],
}

/// Device-side description of one step (pointers into the metadata arena + host sizes).
struct StepDev {
    target: Batch,
    bpl: usize,
    /// MTP drafts per sampling sequence (`StepPlan::num_draft`); verify rows per decode = `target.max_q_decode`.
    kd: usize,
    nrows: usize,
    d_lrows: DevPtr,
    d_cu_rows_d: DevPtr,
    d_cu_rows_p: DevPtr,
    d_pl_seq: DevPtr,
    d_out_d: DevPtr,
    d_nout_d: DevPtr,
    d_out_p: DevPtr,
    d_nout_p: DevPtr,
    d_drafts: DevPtr,
    d_res: DevPtr,
    /// Int32 entries of the committed-token outputs copied to `out_host[par]`.
    res_len: usize,
    /// Metadata arena / staging / result buffer set of this step.
    par: usize,
    mtp: Option<MtpDev>,
    /// Decode-only step without slot inits or commits: capturable as CUDA graphs keyed by batch size and parity.
    graphable: bool,
}

struct MtpDev {
    batch: Batch,
    d_src: DevPtr,
    d_pool: DevPtr,
    n_pool: usize,
    store_hidden: Vec<(u32, usize)>,
    d_last: DevPtr,
    d_pl_rows: DevPtr,
    d_pos0: DevPtr,
    d_step_pos: DevPtr,
    d_step_kv: DevPtr,
    d_step_cu: DevPtr,
    bs: usize,
    /// kv_skew of the drafting sequences' full KV (first pass and unwindowed draft passes).
    kv_skew: i64,
    win: Option<WinDev>,
}

/// MTP attention window of a step: remapped page-table rows [bs][stride], token offsets [bs], per-pass KV lengths
/// in view tokens [k][bs] (pass 0 = the first pass's last rows; written by `qk::engine::mtp_meta`), kv_skew of the
/// view lengths.
struct WinDev {
    d_pt: DevPtr,
    stride: usize,
    d_off: DevPtr,
    d_step_kv: DevPtr,
    kv_skew: i64,
}

impl WinDev {
    fn attn(&self, kv_lens: DevPtr) -> DecodeAttn {
        DecodeAttn {
            page_table: ip(self.d_pt),
            pt_stride: self.stride,
            kv_lens: ip(kv_lens),
            max_kv: self.stride * PAGE_TOKENS,
            kv_skew: self.kv_skew,
        }
    }
}

/// NVTX range guard: visible on the nsys timeline, a no-op without a profiler.
pub struct Nvtx;

impl Nvtx {
    pub fn push(msg: &std::ffi::CStr) -> Self {
        qk::engine::nvtx_push(msg);
        Nvtx
    }
}

impl Drop for Nvtx {
    fn drop(&mut self) {
        qk::engine::nvtx_pop();
    }
}

/// NVTX label of a step: `step <n> bd=<decode seqs> bpl=<prompt-finishing chunks> bp=<other chunks> t=<tokens>
/// kv=<max KV length>`.
fn step_label(n: u64, plan: &StepPlan) -> std::ffi::CString {
    let (mut bd, mut bpl, mut bp, mut kv) = (0, 0, 0, 0);
    for w in &plan.seqs {
        match w.kind {
            WorkKind::Decode => bd += 1,
            WorkKind::Prefill { last: true } => bpl += 1,
            WorkKind::Prefill { last: false } => bp += 1,
        }
        kv = kv.max(w.start_pos as usize + w.tokens.len());
    }
    let s = format!("step {n} bd={bd} bpl={bpl} bp={bp} t={} kv={kv}", plan.num_tokens());
    std::ffi::CString::new(s).expect("no NUL in step label")
}

impl ModelExecutor {
    /// Target logits `ws.logits[m, VOCAB]` of the final hidden rows `x[m]` (row stride HIDDEN), in the
    /// `--target-lm-head` format: BF16 (gemm::bf16), MXFP8 (the full-vocabulary MXFP8 lm_head copy; act quant into
    /// ws.xq/xsf + gemm::mxfp8), or NVFP4 (the NVFP4 lm_head copy, gemm::nvfp4_head) for m <=
    /// `TARGET_HEAD_FP4_MAX_M` and MXFP8 above.
    fn target_logits(&self, l: LaneRef<'_>, x: DevPtr, m: usize) -> Result<()> {
        let ws = l.ws;
        let fwd = self.fwd_on(l);
        let fp4 = self.w.draft_head_fp4.as_ref().filter(|_| m <= TARGET_HEAD_FP4_MAX_M);
        let mx = || self.w.draft_head.as_ref().filter(|h| h.vocab == DraftVocab::FULL).context("no MXFP8 lm_head");
        match (self.cfg.target_lm_head, fp4) {
            (TargetHead::Bf16, _) => {
                fwd.bf16_gemm(ws.logits, VOCAB, x, HIDDEN, self.w.lm_head, m, VOCAB, HIDDEN)?;
            }
            (TargetHead::Nvfp4, Some(h)) => {
                unsafe {
                    qk::gemm::nvfp4_head(
                        dp(ws.logits),
                        VOCAB as i64,
                        dp(x),
                        HIDDEN as i64,
                        dp(h.wq),
                        dp(h.wsf),
                        dp(h.row_scale),
                        m as i64,
                        VOCAB as i64,
                        HIDDEN as i64,
                        qs(l.s),
                    )?
                };
            }
            (TargetHead::Mxfp8 | TargetHead::Nvfp4, _) => fwd.mx_gemm(ws.logits, x, HIDDEN, &mx()?.w, m)?,
        }
        Ok(())
    }

    /// The NVFP4 draft lm_head, if the draft passes over `m` sequences use it ([`draft_head_fp4_of`]).
    fn draft_head_fp4(&self, m: usize) -> Option<&Fp4Head> {
        draft_head_fp4_of(&self.w, &self.cfg, m)
    }

    /// The MXFP8 draft lm_head the draft passes over `m` sequences use ([`draft_head_of`]).
    fn draft_head(&self, m: usize) -> Option<&DraftHead> {
        draft_head_of(&self.w, &self.cfg, m)
    }

    /// Draft `i + 1` of the `m` drafting sequences into `drafts[i * m ..]` (`drafts`: int32 [k][m], earlier passes'
    /// drafts in rows < i) from the draft logits of hidden rows `x` (row stride HIDDEN). With an MXFP8 draft head
    /// ([`Self::draft_head`]) the MTP pass already quantized `x` for it into ws.xq/xsf; its logits are `ws.logits[m,
    /// n]` (a vocabulary subset: argmax mapped back to token ids). The NVFP4 head ([`Self::draft_head_fp4`]) reads
    /// `x` directly, BF16 lm_head otherwise. Greedy drafts: argmax.
    /// Sampled drafts (full vocabulary only): `qk::sample::draft` with the sequences' slots (`slots[s]`) and the
    /// position of the verify row that will check the draft, `step_kv[i * m + s]` (= the pass's query position + 1);
    /// it writes the draft laws per slot.
    fn draft_tokens(
        &self,
        l: LaneRef<'_>,
        drafts: DevPtr,
        i: usize,
        x: DevPtr,
        m: usize,
        slots: *const i32,
        step_kv: DevPtr,
    ) -> Result<()> {
        let fwd = self.fwd_on(l);
        let ws = l.ws;
        let out = ip(drafts.add(i * m * 4));
        let vocab = match (self.draft_head_fp4(m), self.draft_head(m)) {
            (Some(h), _) => {
                unsafe {
                    qk::gemm::nvfp4_head(
                        dp(ws.logits),
                        VOCAB as i64,
                        dp(x),
                        HIDDEN as i64,
                        dp(h.wq),
                        dp(h.wsf),
                        dp(h.row_scale),
                        m as i64,
                        VOCAB as i64,
                        HIDDEN as i64,
                        qs(l.s),
                    )?
                };
                DraftVocab::FULL
            }
            (None, Some(h)) => {
                fwd.mx_gemm_quantized(ws.logits, &h.w, m)?;
                h.vocab
            }
            (None, None) => {
                fwd.bf16_gemm(ws.logits, VOCAB, x, HIDDEN, self.w.lm_head, m, VOCAB, HIDDEN)?;
                DraftVocab::FULL
            }
        };
        match &self.draft_q {
            None => unsafe {
                qk::sample::argmax(
                    out.into(),
                    dp(ws.logits),
                    vocab.n as i64,
                    m as i64,
                    vocab.n as i64,
                    vocab.split as i64,
                    vocab.base as i64,
                    dp(ws.sample_ws),
                    ws.sample_ws_bytes,
                    qs(l.s),
                )?
            },
            Some(dq) => unsafe {
                qk::sample::draft(
                    &qk::sample::DraftArgs {
                        out: out.into(),
                        draft_q: Some(*dq),
                        logits: dp(ws.logits),
                        ld_logits: VOCAB as i64,
                        prev: Some(dp(drafts)),
                        ld_prev: m as i64,
                        state: self.sample_st,
                        slots: slots.into(),
                        positions: dp(step_kv.add(i * m * 4)),
                        num_rows: m as i64,
                        vocab: VOCAB as i64,
                        draft_pass: i as i64,
                        workspace: dp(ws.sample_ws),
                        workspace_bytes: ws.sample_ws_bytes,
                    },
                    qs(l.s),
                )?
            },
        }
        Ok(())
    }

    /// Debug: the first `n` target logit rows of the last step as f32 (rows ordered decode rows first, then
    /// prompt-finishing prefill rows; `lane`: of the overlap lane's last plan, read on the decode stream, so call it
    /// after `prefill_poll` returned it). Only meaningful with `num_spec == 0` (the MTP loop reuses the buffer).
    pub fn debug_logits(&mut self, n: usize, lane: bool) -> Result<Vec<f32>> {
        let ws = if lane { &self.lane.as_ref().context("no overlap lane")?.ws } else { &self.ws };
        ensure!(n <= ws.logit_rows);
        let mut host = PinnedBuffer::alloc(n * VOCAB * 2)?;
        unsafe { self.s.d2h(host.as_mut_slice::<u8>().as_mut_ptr(), ws.logits, n * VOCAB * 2)? };
        self.s.synchronize()?;
        Ok(host.as_slice::<u16>().iter().map(|&b| f32::from_bits((b as u32) << 16)).collect())
    }

    /// `--kv-format rubikv`: the kernels' diagnostic counters so far ([`crate::rubikv::COUNTER_NAMES`]; synchronizes
    /// the main stream), None with FP8 KV.
    pub fn rubikv_counters(&self) -> Result<Option<[u64; qk::attn::RK_COUNTERS]>> {
        self.rubikv.as_ref().map(|r| r.read_counters(&self.s)).transpose()
    }

    /// `--rubikv-keep-pages`: what [`crate::rubikv::ImageKeep`] decided (None without kept images).
    pub fn rk_keep_report(&self) -> Option<String> {
        let k = self.rk_keep.as_ref()?;
        Some(format!("kept images: {}", k.stats()))
    }

    /// Debug: GDN checkpoint slot `c` (every layer: bf16 ssm [32][128][128], then conv rows 0..2), synchronizes.
    pub fn debug_ckpt(&mut self, c: u32) -> Result<Vec<u16>> {
        ensure!((c as usize) < self.plan.ckpts);
        let mut host = PinnedBuffer::alloc(CKPT_BYTES)?;
        let src = self.ckpt_buf.ptr().add(c as usize * self.plan.sizes.ckpt);
        unsafe { self.s.d2h(host.as_mut_slice::<u8>().as_mut_ptr(), src, CKPT_BYTES)? };
        self.s.synchronize()?;
        Ok(host.as_slice::<u16>().to_vec())
    }
}

/// Bytes of self-resetting int32 counters at the start of the attention workspace (split-KV semaphores and `kf`
/// merge group counters; mirrors q36k's attention workspace layout).
const ATTN_COUNTER_BYTES: usize = 64 << 10;

impl Executor for ModelExecutor {
    fn cache_config(&self) -> CacheConfig {
        CacheConfig {
            page_size: PAGE_TOKENS as u32,
            num_kv_pages: self.plan.kv_pages as u32,
            num_slots: self.plan.slots as u32,
            num_ckpts: self.plan.ckpts as u32,
            num_host_kv_pages: self.plan.host_kv_pages as u32,
            num_host_ckpts: self.plan.host_ckpts as u32,
            num_spec: self.cfg.num_spec as u32,
            max_step_tokens: self.cfg.max_step_tokens as u32,
            max_seqs: self.cfg.max_seqs as u32,
            kv_page_bytes: self.plan.sizes.page_all() as u64,
            ckpt_bytes: self.plan.sizes.ckpt as u64,
            // RubiKV / single store: every prefill chunk is imaged; decodes read the KV storage (attn::decode_dl_rk,
            // decode_dl_k8v4).
            image_scratch_pages: match (&self.pools.rk, &self.pools.k8v4) {
                (Some(r), _) => r.scratch_pages as u32,
                (None, Some(k)) => k.num_pages as u32,
                (None, None) => 0,
            },
            num_win_pages: self.pools.rk.as_ref().map_or(0, |r| r.num_win_pages as u32),
            win_die_split: match &self.pools.rk {
                Some(r) if self.dies.is_some() && self.cfg.die_attn => r.win_die_split as u32,
                _ => 0,
            },
            die_split_page: if self.dies.is_some() && self.cfg.die_attn { (self.plan.kv_pages / 2) as u32 } else { 0 },
        }
    }

    fn prometheus(&self) -> String {
        let st = &self.stats;
        let mut o = String::new();
        for (name, kind, v) in [
            ("q36:exec_prepare_seconds_total", "counter", st.prepare),
            ("q36:exec_launch_seconds_total", "counter", st.launch),
            ("q36:exec_sync_seconds_total", "counter", st.sync),
            ("q36:exec_gpu_idle_seconds_total", "counter", st.gpu_idle),
            ("q36:exec_graph_steps_total", "counter", st.graph_steps as f64),
            ("q36:exec_eager_steps_total", "counter", st.eager_steps as f64),
            ("q36:exec_graph_captures_total", "counter", st.graph_captures as f64),
            ("q36:exec_backup_ops_total", "counter", self.bk.ops as f64),
            ("q36:exec_backup_waits_total", "counter", self.bk.waits as f64),
            ("q36:exec_load_ops_total", "counter", self.ld.ops as f64),
            ("q36:exec_overlap_plans_total", "counter", st.overlap_plans as f64),
            ("q36:exec_overlap_seconds_total", "counter", st.overlap_seconds),
            ("q36:exec_overlap_drains_total", "counter", st.overlap_drains as f64),
        ] {
            o.push_str(&format!("# TYPE {name} {kind}\n{name}{{engine=\"0\"}} {v}\n"));
        }
        o
    }

    fn step_timing(&self) -> StepTiming {
        self.last_timing
    }

    fn execute(&mut self, plan: &StepPlan) -> Result<StepResult> {
        let r = self.run_step(plan);
        self.steps += 1;
        if r.is_err() {
            if let Err(e) = q36_cuda::last_error() {
                bail!("{:#} (CUDA: {e})", r.unwrap_err());
            }
        }
        r
    }

    fn prefill_launch(&mut self, plan: &StepPlan) -> Result<()> {
        let r = self.lane_launch(plan);
        if r.is_err() {
            if let Err(e) = q36_cuda::last_error() {
                bail!("{:#} (CUDA: {e})", r.unwrap_err());
            }
        }
        r
    }

    fn prefill_poll(&mut self, plan: &StepPlan, wait: bool) -> Result<Option<StepResult>> {
        let _r = Nvtx::push(c"overlap poll");
        let Some(lane) = &self.lane else { bail!("no overlap lane (--overlap-prefill-tokens 0)") };
        let Some(job) = &lane.job else { bail!("no overlap plan in flight") };
        let launched = job.launched;
        if wait {
            while self.lane_pump()? {}
        } else if self.lane_pump()? {
            return Ok(None);
        }
        let lane = self.lane.as_ref().expect("lane");
        while !lane.done.is_done()? {
            if launched.elapsed().as_secs() >= STEP_TIMEOUT_S {
                bail!("overlap prefill plan did not finish within {STEP_TIMEOUT_S} s (device hang?)");
            }
            if !wait {
                return Ok(None);
            }
            std::thread::yield_now();
        }
        let lane = self.lane.as_mut().expect("lane");
        let job = lane.job.take().expect("job");
        lane.last_gpu_ms = f64::from(lane.done.elapsed_ms(&lane.start)?);
        let oh = &lane.out_host.as_slice::<i32>()[..job.d.res_len];
        let seqs = Self::results(&mut self.slots, plan, &job.d, &job.order, oh)?;
        self.stats.overlap_seconds += launched.elapsed().as_secs_f64();
        Ok(Some(StepResult { seqs }))
    }

    fn prefill_gpu_ms(&self) -> f64 {
        self.lane.as_ref().map_or(0.0, |l| l.last_gpu_ms)
    }

    fn audit(&mut self) -> Result<Vec<String>> {
        let ns = self.slots.len();
        let cnt = ATTN_COUNTER_BYTES.min(self.ws.attn_ws_bytes);
        // + the die-aware decode kernel's and the NVFP4 draft attention's counters (zero between launches as well)
        // and the forked prefill attention's (Workspace::attn_pf_ws, `--mixed-attn-fork` only).
        let dl = if self.fwd().die_attn { qk::attn::DL_COUNTER_BYTES } else { 0 };
        let kv4 = if self.fwd().mtp_kv4 { qk::attn::KV4_COUNTER_BYTES } else { 0 };
        let pcnt = ATTN_COUNTER_BYTES.min(self.ws.attn_pf_ws_bytes);
        // + the overlap lane's attention workspaces when no plan is in flight there.
        let lane = self.lane.as_ref().filter(|l| l.job.is_none());
        let lcnt = lane.map_or(0, |l| ATTN_COUNTER_BYTES.min(l.ws.attn_ws_bytes));
        let lpcnt = lane.map_or(0, |l| ATTN_COUNTER_BYTES.min(l.ws.attn_pf_ws_bytes));
        let host = PinnedBuffer::alloc(ns * 4 + cnt + dl + kv4 + pcnt + lcnt + lpcnt)?;
        unsafe {
            self.s.d2h(host.as_ptr(), self.pools.n_commit, ns * 4)?;
            self.s.d2h(host.as_ptr().add(ns * 4), self.ws.attn_ws, cnt)?;
            if dl > 0 {
                self.s.d2h(host.as_ptr().add(ns * 4 + cnt), self.ws.attn_ws.add(qk::attn::DL_COUNTER_OFFSET), dl)?;
            }
            if kv4 > 0 {
                let o = ns * 4 + cnt + dl;
                self.s.d2h(host.as_ptr().add(o), self.ws.attn_ws.add(qk::attn::KV4_COUNTER_OFFSET), kv4)?;
            }
            if pcnt > 0 {
                self.s.d2h(host.as_ptr().add(ns * 4 + cnt + dl + kv4), self.ws.attn_pf_ws, pcnt)?;
            }
            if let Some(l) = lane {
                let o = ns * 4 + cnt + dl + kv4 + pcnt;
                self.s.d2h(host.as_ptr().add(o), l.ws.attn_ws, lcnt)?;
                if lpcnt > 0 {
                    self.s.d2h(host.as_ptr().add(o + lcnt), l.ws.attn_pf_ws, lpcnt)?;
                }
            }
        }
        self.s.synchronize()?;
        let v = host.as_slice::<i32>();
        let mut issues = Vec::new();
        for (slot, sh) in self.slots.iter().enumerate() {
            if v[slot] != sh.pending as i32 && issues.len() < 16 {
                issues.push(format!("slot {slot}: device n_commit {} != host pending {}", v[slot], sh.pending));
            }
        }
        let nz: Vec<(usize, i32)> = v[ns..].iter().copied().enumerate().filter(|&(_, x)| x != 0).collect();
        if !nz.is_empty() {
            issues.push(format!(
                "{} attention split-KV/KF/die-aware/kv4 counters not reset (index, value): {:?}",
                nz.len(),
                &nz[..nz.len().min(8)]
            ));
        }
        // --kv-format rubikv: the saturation counters with every audit (idle audits come within 10 s of a run's end).
        if let Some(c) = self.rubikv_counters()? {
            tracing::info!("rubikv counters: {}", crate::rubikv::format_counters(&c));
        }
        Ok(issues)
    }
}
