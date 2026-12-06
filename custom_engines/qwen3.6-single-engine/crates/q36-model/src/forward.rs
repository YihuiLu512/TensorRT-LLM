// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Layer-level forward: one decoder layer (GDN or attention mixer + MoE) over a packed batch, the target layer
//! stack, and the MTP layer. Enqueued on the main stream, with forks to side streams (shared expert, GDN prefill
//! of a mixed batch) that join back before the function that forked returns; no host synchronization.

use std::cell::Cell;
use std::ffi::c_void;

use anyhow::Result;
use q36_cuda::{DevPtr, Event, Stream};
use q36k as qk;

use crate::config::*;
use crate::weights::{AttnW, GdnW, LayerW, Mixer, MoeW, Mx, Weights};
use crate::workspace::Workspace;

/// GDN decode kernel choice by batch size (decode sequences per step), from the device's SM count
/// ([`GdnDecode::for_sms`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnDecode {
    /// Decode-only batches of up to this many sequences form in_proj_ba inside gdn::decode (ba = None: b / a from
    /// xn, bitwise the skinny GEMM's), with the first two (sequence, k head) units of each CTA before its PDL wait.
    /// That covers every unit while the grid (two units per CTA, one CTA per SM) is one wave. No side-stream GEMM and
    /// no join, so the decode kernel launches early behind the qkvz GEMM.
    pub ba_fold_max: usize,
    /// Decode-only batches of up to this many sequences run gdn::decode_small (one 8-CTA cluster per (sequence, k
    /// head): pending fold and b / a before the PDL wait, token-by-token recurrence after it) instead of the
    /// persistent kernel. Not beyond: its CTAs (two per SM) do not all fit beside the qkvz GEMM, which holds part of
    /// the SMs whole, so most of them start only when the GEMM retires and the decode ends later than the mid kernel's.
    pub small_max: usize,
    /// Folded decode-only batches (`ba_fold_max`) of more than `small_max` and up to this many sequences run
    /// gdn::decode_mid (the persistent kernel's arithmetic, bitwise, as one 512-thread CTA per (sequence, k head), two
    /// per SM) instead of the persistent kernel: faster while its grid is one wave.
    pub mid_max: usize,
    /// Calls with ba rows (in_proj_ba on the side stream: decode-only batches past `ba_fold_max`, and every mixed
    /// step) of up to this many decode sequences run gdn::decode_mid too. Its grid is two waves there, but the
    /// persistent kernel's ~6-8 us fill before its first state pass costs more while each CTA has only 2-4 units.
    pub mid_ba_max: usize,
    /// Decode-only calls with ba rows of more than `mid_max` and up to this many sequences at max_q <= 6 run
    /// gdn::decode_mid3 (decode_mid's arithmetic, bitwise, three 256-thread CTAs per SM: one wave up to 3 SMs / 16
    /// sequences), ahead of `mid_ba_max`. Not in mixed steps: its one wave holds every SM's shared
    /// memory while the prefill chain runs beside it.
    pub mid3_max: usize,
}

/// [`GdnDecode::ba_fold_max`] / [`GdnDecode::mid_max`] as measured on VR200 (212 SMs), the cap of the one-wave bound.
const GDN_ONE_WAVE_MAX_SEQ: usize = 26;
/// [`GdnDecode::mid_ba_max`] on 208-216-SM boards, measured on VR200 (runs/GdnDecodeB of the C384 push, bench cold,
/// T = 6, random pending counts, CUDA graph of PDL-chained calls; four boards): decode_mid vs the persistent kernel
/// -1.3..-7.3% per call at 28-36 sequences, -2.2..-3.9% at 40-48 (+1.9 / +5.9% at 37 / 39 with one slot layout, -5.0 /
/// +3.5% with another: no per-size exceptions), +0.2..+4.8% from 50 on.
/// Mixed steps (bench_gdn_mixed fork_conv over 5 prefill shapes): geomean -3..-10% at 12-44 decode sequences (-19..+7%
/// by shape), -0.7% at 48, +0.6 / +1.0% at 8 / 4 (within the shapes' +-3%). Other boards: 0 (unmeasured; mixed steps
/// and decode-only batches with ba rows keep the persistent kernel).
const GDN_MID_BA_MAX_SEQ: usize = 48;
/// (sequence, k head) units per SM of gdn::decode_mid3 ([`GdnDecode::mid3_max`]). decode_mid3 on VR200 (runs/GdnWave3
/// of the C384 push, bench as for [`GDN_MID_BA_MAX_SEQ`], four boards): -10..-21% per call at 27-39 sequences against
/// the previous choice there (decode_mid in two waves; the persistent kernel at 39), +11..+17% vs decode_mid at 24-26
/// (both one wave; its CTA has half the warps for the same unit) and +11..+16% from 40 (two waves). Mixed steps
/// (bench_gdn_mixed fork_conv, 5 prefill shapes, one board): +7..+10% geomean at 28-39 decode sequences, so they keep
/// decode_mid.
const GDN_MID3_UNITS_PER_SM: usize = 3;
/// CTAs of the in_proj_qkvz GEMM at decode batch sizes (one per 128 weight rows) and SMs the small kernel's CTAs of one
/// sequence take (16 k heads x an 8-CTA cluster, two CTAs per SM).
const QKVZ_CTAS: usize = GDN_QKVZ / 128;
const SMALL_SMS_PER_SEQ: usize = GDN_K_HEADS * 8 / 2;

impl GdnDecode {
    /// The limits on a GPU with `sms` SMs:
    /// - fold / mid: the one-wave bound ⌊2 sms / 16⌋ (two (sequence, k head) units per SM), at most 26 (VR200's
    ///   measured value; 208-216-SM boards keep 26). GB300 (152 SMs): 19; from 20 sequences the fold's units beyond two
    ///   per CTA wait behind the PDL wait (+6-9 us per call isolated).
    /// - small: up to the first batch whose small-kernel CTAs (64 SMs per sequence) cover the SMs the qkvz GEMM (96
    ///   CTAs) leaves free: ⌈(sms - 96) / 64⌉, at least 1. VR200: 2 (116 free SMs), GB300: 1 (56 free; two sequences
    ///   ran 5% slower steps than gdn::decode_mid).
    /// - mid with ba rows: [`GDN_MID_BA_MAX_SEQ`] on 208-216 SMs, else none.
    /// - mid3: its one-wave bound ⌊3 sms / 16⌋ on 208-216 SMs (39 on VR200), else none (unmeasured).
    pub fn for_sms(sms: usize) -> Self {
        let one_wave = (2 * sms / GDN_K_HEADS).clamp(1, GDN_ONE_WAVE_MAX_SEQ);
        let vr200 = (208..=216).contains(&sms);
        GdnDecode {
            ba_fold_max: one_wave,
            small_max: sms.saturating_sub(QKVZ_CTAS).div_ceil(SMALL_SMS_PER_SEQ).clamp(1, one_wave),
            mid_max: one_wave,
            mid_ba_max: if vr200 { GDN_MID_BA_MAX_SEQ } else { 0 },
            mid3_max: if vr200 { GDN_MID3_UNITS_PER_SM * sms / GDN_K_HEADS } else { 0 },
        }
    }

    /// Whether a decode-only call with ba rows of `bd` sequences and bound `max_q` runs gdn::decode_mid3.
    fn mid3(&self, bd: usize, max_q: usize) -> bool {
        bd > self.mid_max && bd <= self.mid3_max && max_q as i64 <= qk::gdn::DECODE_MID3_MAX_Q_LEN
    }

    /// Whether a call with ba rows (not folded) of `bd` decode sequences runs gdn::decode_mid.
    fn mid_ba(&self, bd: usize) -> bool {
        bd <= self.mid_ba_max
    }
}

#[cfg(test)]
mod tests {
    use super::GdnDecode;

    #[test]
    fn gdn_decode_limits() {
        // VR200 boards: the values measured there; GB300: one wave of 152 SMs, small at 1 sequence, no mid with ba rows.
        for sms in [208, 212, 216] {
            assert_eq!(
                GdnDecode::for_sms(sms),
                GdnDecode {
                    ba_fold_max: 26,
                    small_max: 2,
                    mid_max: 26,
                    mid_ba_max: 48,
                    mid3_max: 3 * sms / 16,
                },
                "{sms}"
            );
            let d = GdnDecode::for_sms(sms);
            assert!(d.mid_ba(39) && d.mid_ba(48) && !d.mid_ba(49));
        }
        let d = GdnDecode::for_sms(212);
        assert!(!d.mid3(26, 6) && d.mid3(27, 6) && d.mid3(39, 6) && !d.mid3(40, 6) && !d.mid3(30, 7));
        let gb300 =
            GdnDecode { ba_fold_max: 19, small_max: 1, mid_max: 19, mid_ba_max: 0, mid3_max: 0 };
        assert_eq!(GdnDecode::for_sms(152), gb300);
    }
}

/// MTP inputs of up to this many rows run mtp.fc (BF16 2048 x 4096) on gemm::bf16_skinny instead of gemm::bf16
/// (isolated on GR100: skinny 3.7-5.1 us vs 5.2-5.3 us up to 24 rows; bf16 ahead from 25).
pub(crate) const MTP_FC_SKINNY_MAX_T: usize = 24;

/// Signature shared by gdn::decode, gdn::decode_small, gdn::decode_mid and gdn::decode_mid3.
type GdnDecodeFn = unsafe fn(&qk::gdn::DecodeArgs, qk::Stream) -> qk::Result<()>;

/// Rows up to which a separate in_proj_ba (mixed batches, large decode batches) runs on gemm::bf16_skinny instead
/// of gemm::bf16 (isolated on GR100: skinny 2.4-3.0 us vs 3.1-3.7 us up to 24 rows; bf16 ahead from 32).
pub(crate) const BA_SKINNY_MAX_T: usize = 24;

/// Device views of one batch (all int32 device arrays) plus host sizes. Sequences: `bd` decode/verify
/// sequences first (rows `[0, td)`), then prefill chunks.
#[derive(Clone, Debug)]
pub struct Batch {
    pub t: usize,
    pub b: usize,
    pub bd: usize,
    pub td: usize,
    pub ids: *const i32,
    pub positions: *const i32,
    pub cu: *const i32,
    pub kv_lens: *const i32,
    pub slots: *const i32,
    pub page_table: *const i32,
    pub pt_stride: usize,
    pub ckpt_start: *const i32,
    pub ckpt_dst: *const i32,
    /// Decode part: max q_len (<= 16).
    pub max_q_decode: usize,
    /// Decode part: bound of max / mean KV length of the decode sequences (attn::decode `kv_skew`; 0 =
    /// unknown). Ignored when `decode_attn` is set (it carries its own).
    pub kv_skew: i64,
    /// Prefill part: host lengths (plan inputs) and the attention prefill plan (set by `Fwd::plan_prefill`).
    pub prefill_q_lens: Vec<i32>,
    pub prefill_kv_lens: Vec<i32>,
    pub prefill_plan: qk::attn::PrefillPlan,
    /// Mixed batch with a `kf` prefill plan: its decode attention runs on the `pf` stream concurrently with the prefill
    /// attention, which uses `Workspace::attn_pf_ws` (set by `Fwd::plan_prefill`; see [`Fwd::attn`]).
    pub prefill_fork: bool,
    /// Decode part: attend through this page table / these KV lengths instead (MTP attention window); the KV
    /// writes of the batch still use `page_table`.
    pub decode_attn: Option<DecodeAttn>,
    /// `--kv-format rubikv`: the step's image scratch page table and commit work (target batch only).
    pub rk: RkStep,
    /// `--kv-dtype fp8_k8v4pt_single`: the step's prefill image page table [b][pt_stride] (rows of prefill sequences
    /// b >= bd, pages of [`Pools::k8v4`]; indexed by batch row, rows < bd are never read); null otherwise.
    pub k8v4_pt: DevPtr,
}

/// `--kv-dtype fp8_k8v4pt_single`: the prefill image scratch (FP8 pages, attn::K8v4Image::pages), shared by the
/// layers of a step.
#[derive(Clone, Copy, Debug)]
pub struct K8v4Scratch {
    pub pages: DevPtr,
    pub num_pages: usize,
}

/// RubiKV step metadata (attn::RkScratch / RkKv / CommitRkArgs): `pt` = image scratch page table [b][pt_stride] (rows
/// of imaged sequences) of target layer 0, layer l's at `pt + 4 l pt_layer` (`pt_layer` 0: one table for all layers;
/// kept images have pages per layer), `keep` = kept image rows per batch row (RkScratch::keep; NULL: none),
/// `fresh_rows` / `decode_rows` = RkScratch's, `wpt` = window page table [b][pt_stride] (-1: none), `snap` = (batch
/// index, position, checkpoint) of the prefill saves, `enc_ctas` = commit CTAs.
#[derive(Clone, Copy, Debug, Default)]
pub struct RkStep {
    pub pt: DevPtr,
    pub pt_layer: usize,
    pub keep: DevPtr,
    pub fresh_rows: bool,
    pub decode_rows: i64,
    pub wpt: DevPtr,
    pub snap: DevPtr,
    pub num_snap: usize,
    pub enc_ctas: usize,
}

impl RkStep {
    /// Image scratch page table of target layer `l`.
    pub fn pt(&self, l: usize) -> DevPtr {
        self.pt.add(4 * l * self.pt_layer)
    }
}

/// Decode attention over a remapped KV view: row `b` of `page_table` lists the pages the sequence attends to (window
/// pages in order) and `kv_lens[b]` counts the tokens of that view; `max_kv` bounds it and `kv_skew` bounds max / mean
/// of the view lengths (KV split choice).
#[derive(Clone, Copy, Debug)]
pub struct DecodeAttn {
    pub page_table: *const i32,
    pub pt_stride: usize,
    pub kv_lens: *const i32,
    pub max_kv: usize,
    pub kv_skew: i64,
}

impl Batch {
    fn bp(&self) -> usize {
        self.b - self.bd
    }
    fn off(p: *const i32, n: usize) -> *const i32 {
        unsafe { p.add(n) }
    }
}

/// Device cache pools the forward reads and writes.
pub struct Pools {
    /// KV pool base of attention pool `i` (0..10 target, 10 = MTP layer).
    pub kv: Vec<DevPtr>,
    /// FP4-V side pool base of target pool `i` (`--kv-dtype fp8_k8v4pt`, qk::attn::V4PT_PAGE_BYTES per page, same
    /// page ids as `kv`); empty otherwise.
    pub kv_v4: Vec<DevPtr>,
    pub kv_pages: usize,
    /// Page bytes of the pools.
    pub sizes: crate::memory::KvSizes,
    /// Per GDN layer state pool and checkpoint pool descriptors.
    pub gdn_state: Vec<qk::gdn::State>,
    pub gdn_ckpt: Vec<qk::gdn::Ckpt>,
    /// int32 [slots]
    pub n_commit: DevPtr,
    /// `--kv-sim mxfp4-2d` staging per target attention layer (attn::kv_sim); empty otherwise.
    pub kv_sim_staging: Vec<DevPtr>,
    /// RubiKV (`--kv-format rubikv`): per target attention layer the device recipe (attn::RkLayer); empty otherwise.
    pub rubikv: Vec<crate::rubikv::RubiKvLayer>,
    /// RubiKV: the kernels' u64 [attn::RK_COUNTERS] diagnostic counters.
    pub rubikv_counters: DevPtr,
    /// `--kv-format rubikv`: ring, sinks, snapshots, image scratch (the target pools `kv` hold compressed pages).
    pub rk: Option<crate::rubikv::RkPools>,
    /// `--kv-dtype fp8_k8v4pt_single`: the prefill image scratch (the target pools `kv` hold K only, V is in
    /// `kv_v4`).
    pub k8v4: Option<K8v4Scratch>,
}

pub struct Fwd<'a> {
    pub w: &'a Weights,
    pub ws: &'a Workspace,
    pub pools: &'a Pools,
    pub s: &'a Stream,
    /// Second stream for the shared expert, forked from / joined back into `s` around the routed MoE of each
    /// layer with `fork` / `join` (both joined before `moe` returns, so graph captures stay closed).
    pub side: &'a Stream,
    /// High-priority stream for the prefill part of a mixed batch's GDN layers and the decode part of its attention
    /// layers (forked/joined with `fork` / `join` inside `gdn` / `attn`); `pf_conv` marks the end of its conv launch.
    pub pf: &'a Stream,
    pub fork: &'a Event,
    /// The side stream holds work forked from `s` ([`Fwd::fork_side`]) that the layer's [`Fwd::moe`] has not joined
    /// yet. False at the start of every layer.
    pub side_open: Cell<bool>,
    pub join: &'a Event,
    /// RubiKV: the target layer's commit in decode-only steps, forked after out_rk; `rk_open` until the layer's
    /// [`Fwd::moe`] joins `rk_join` (recorded after it).
    pub rk_side: &'a Stream,
    pub rk_join: &'a Event,
    pub rk_open: Cell<bool>,
    pub pf_conv: &'a Event,
    pub max_model_len: usize,
    /// MoE of the MTP layer's passes (draft-only approximations; target layers always use [`MoeOpts::FULL`]).
    pub draft_moe: MoeOpts,
    /// MTP-layer KV (pool `ATTN_LAYERS`) in NVFP4 instead of FP8 (`--mtp-kv nvfp4`, draft-only precision): its KV
    /// writes and its single-token attention use the `attn::*_kv4` kernels.
    pub mtp_kv4: bool,
    /// MoE calls of at most this many rows (with the shared expert, in layers whose expert tensors hold it: MXFP8,
    /// and MXFP4 with `--shared-fold-fp4`) run the shared expert as one more routed expert
    /// (moe::forward with RouteSrc::GateShared) instead of on the side stream.
    pub shared_fold_max_t: usize,
    /// Folded MXFP4 MoE calls of at least this many rows L2-prefetch the weights of the experts the layer used in its
    /// previous folded call on the side stream (moe::prefetch_hist; 0 = never; see [`Fwd::mixer_prefetch`]).
    pub expert_prefetch_min_t: usize,
    /// Calls of `weight_prefetch_min_t..=weight_prefetch_max_t` rows L2-prefetch out_proj / o_proj (MXFP8 weight +
    /// scales) on the side stream during the mixer's GDN / attention kernels ([`Fwd::prefetch_side`]).
    pub weight_prefetch_min_t: usize,
    pub weight_prefetch_max_t: usize,
    /// Device SM -> die table (`qk::die::probe`) of a dual-die GPU, null when not probed.
    pub sm_die: *const u8,
    /// Target-layer decode / verify attention of batches with at least `dl_min_decoders` decode sequences runs
    /// attn::decode_dl on die-localized pools (striped placement: block i of every sequence on die i % 2); needs
    /// `sm_die`. Smaller batches run trtllm-gen (attn::decode), which reads the same pools through the page table.
    pub die_attn: bool,
    pub dl_min_decoders: usize,
    /// Target-layer FP4 KV-cache simulation (`--kv-sim`, debug only): K/V written round-to-odd by
    /// attn::prep_rto, FP4-rounded by attn::kv_sim after each layer's attention.
    pub kv_sim: Option<crate::executor::KvSim>,
    /// Prefill attention may use the `kf` kernel (persistent; its CTAs wait on other CTAs of the grid). False on the
    /// overlap lane: next to decode-only graph steps a `kf` grid hung the device, the trtllm-gen kernels never did. A
    /// partly resident grid of this kind deadlocks when a pending higher-priority cluster grid does not fit the SMs
    /// freed meanwhile (the dispatcher then holds back its missing CTAs), and a higher-priority PDL chain starves it:
    /// the lane plans trtllm-gen.
    pub prefill_kf: bool,
    /// `--mixed-attn-fork` (off by default; `Workspace::attn_pf_ws` allocated): mixed batches may set
    /// `Batch::prefill_fork` ([`Fwd::plan_prefill`]).
    pub mixed_attn_fork: bool,
    /// Most tokens any decode sequence of this engine verifies in one step (`num_spec + 1`): its GDN decode calls pass
    /// a `max_q` whose pending bound covers it ([`Fwd::gdn_max_q`]).
    pub max_verify: usize,
    /// Decode-only GDN kernel choice by batch size ([`GdnDecode::for_sms`] of the device).
    pub gdn_decode: GdnDecode,
}

/// Work chunks per SM of attn::decode_dl (1 was fastest at serving shapes); no stealing
/// (remote reads add link traffic to the busier die's memory).
const DL_CHUNKS_PER_SM: i64 = 1;
const DL_STEAL: bool = false;

/// Experts a MoE call runs: the router's `top_k` best routed experts (weights renormalized over them; the model's
/// TOP_K = 8 is exact) and, with `shared`, the shared expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeOpts {
    pub top_k: usize,
    pub shared: bool,
}

impl MoeOpts {
    pub const FULL: MoeOpts = MoeOpts { top_k: TOP_K, shared: true };
}

/// q36k's view of a device address.
fn dp(p: DevPtr) -> qk::DevPtr {
    qk::DevPtr::new(p.0)
}
/// q36k's view of an optional device array (null = None).
fn opt<T>(p: *const T) -> Option<qk::DevPtr> {
    qk::DevPtr::from(p).non_null()
}
/// q36k's view of a stream.
fn qs(s: &Stream) -> qk::Stream {
    qk::Stream::from_raw(s.raw())
}

/// The target decode attention of a batch with `bd` decode sequences of q_len up to `max_q_decode` runs
/// attn::decode_dl, with die-aware attention on (`die_attn`) from `dl_min_decoders` decoders.
pub fn decode_dl(die_attn: bool, dl_min_decoders: usize, bd: usize, max_q_decode: usize) -> bool {
    die_attn && bd >= dl_min_decoders && max_q_decode <= qk::attn::DECODE_DL_MAX_Q_LEN as usize
}

impl Fwd<'_> {
    fn qs(&self) -> qk::Stream {
        qs(self.s)
    }

    /// The target decode attention of this batch runs attn::decode_dl ([`decode_dl`]).
    pub fn uses_decode_dl(&self, bd: usize, max_q_decode: usize) -> bool {
        decode_dl(self.die_attn, self.dl_min_decoders, bd, max_q_decode)
    }

    /// `max_q` of the GDN decode call of a batch whose decodes verify up to `q` tokens: the pending counts left by
    /// earlier steps (up to `max_verify`) must be within its pending bound, so an engine verifying more than
    /// `gdn::pend_bound(q)` tokens in some steps passes its `max_verify` to every call.
    pub fn gdn_max_q(&self, q: usize) -> usize {
        if self.max_verify as i64 > qk::gdn::pend_bound(q as i64) { self.max_verify } else { q }
    }

    /// y[t, n] = MXFP8(x[t, k]) @ W^T; x row stride ldx.
    pub fn mx_gemm(&self, y: DevPtr, x: DevPtr, ldx: usize, w: &Mx, t: usize) -> Result<()> {
        let ws = self.ws;
        unsafe {
            qk::gemm::quant_mxfp8(dp(ws.xq), dp(ws.xsf), dp(x), ldx as i64, t as i64, w.n as i64, w.k as i64, self.qs())?
        };
        self.mx_gemm_quantized(y, w, t)
    }

    /// y[t, n] = (ws.xq, ws.xsf) @ W^T with the activations already quantized for `w` (fused producers).
    pub fn mx_gemm_quantized(&self, y: DevPtr, w: &Mx, t: usize) -> Result<()> {
        self.mx_gemm_quantized_on(y, w, t, self.qs())
    }

    fn mx_gemm_quantized_on(&self, y: DevPtr, w: &Mx, t: usize, st: qk::Stream) -> Result<()> {
        let ws = self.ws;
        unsafe {
            qk::gemm::mxfp8(
                dp(y),
                dp(ws.xq),
                dp(ws.xsf),
                dp(w.wq),
                dp(w.wsf),
                t as i64,
                w.n as i64,
                w.k as i64,
                dp(ws.gemm_ws),
                ws.gemm_ws_bytes,
                st,
            )?
        };
        Ok(())
    }

    /// BF16 GEMM y[t, n] (row stride ldy) = x[t, k] @ W[n, k]^T.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm(&self, y: DevPtr, ldy: usize, x: DevPtr, ldx: usize, w: DevPtr, t: usize, n: usize, kk: usize) -> Result<()> {
        self.bf16_gemm_on(y, ldy, x, ldx, w, t, n, kk, self.qs())
    }

    /// [`Fwd::bf16_gemm`] on stream `st`.
    #[allow(clippy::too_many_arguments)]
    fn bf16_gemm_on(&self, y: DevPtr, ldy: usize, x: DevPtr, ldx: usize, w: DevPtr, t: usize, n: usize, kk: usize, st: qk::Stream) -> Result<()> {
        unsafe { qk::gemm::bf16(dp(y), ldy as i64, dp(x), ldx as i64, dp(w), t as i64, n as i64, kk as i64, st)? };
        Ok(())
    }

    /// Fork the side stream from `s` here (its next work starts after everything enqueued on `s` so far), for work
    /// enqueued on it right after; joined by the layer's [`Fwd::moe`]. Never without that work: in a graph capture the
    /// fork point stays among the side stream's dependencies until its next node, so the unfolded shared expert
    /// (forked again after the post-mixer norm) got a second programmatic edge from the qkvz / qkv GEMM, and a folded
    /// MoE's join an edge from it into the main stream. In the 3-decoder graphs (no out_proj prefetch, shared expert
    /// unfolded) the GDN decode then started later after its qkvz GEMM, and so did the next graph.
    fn fork_side(&self) -> Result<()> {
        self.fork.record(self.s)?;
        self.side.wait_event(self.fork)?;
        self.side_open.set(true);
        Ok(())
    }

    /// L2 prefetch of `w` (MXFP8 weight + scales) on the side stream, forked here from the main stream, in calls of
    /// `weight_prefetch_min_t..=weight_prefetch_max_t` rows `t`: it starts once the kernel enqueued last on the main
    /// stream completed and overlaps the main stream's next (latency-bound) kernel, so that `w`'s GEMM after it reads
    /// L2. A hint only (results do not depend on it). Joined by the layer's MoE ([`Fwd::moe`]).
    /// Outside the default window (24..=90 rows) it does not pay: at 2-3 verify decoders the
    /// small-M GEMM streams its weights itself and the prefetch delays the expert-history prefetch queued behind it;
    /// from ~16 decoders on the decode steps were faster without it.
    fn prefetch_side(&self, w: &Mx, t: usize) -> Result<()> {
        if t < self.weight_prefetch_min_t || t > self.weight_prefetch_max_t {
            return Ok(());
        }
        self.fork_side()?;
        let sf = qk::gemm::mxfp8_weight_sf_bytes(w.n as i64, w.k as i64) as i64;
        let r = [
            qk::misc::PrefetchRegion { p: dp(w.wq), bytes: (w.n * w.k) as i64 },
            qk::misc::PrefetchRegion { p: dp(w.wsf), bytes: sf },
        ];
        unsafe { qk::misc::prefetch_l2(&r, qs(self.side))? };
        Ok(())
    }

    /// Small decode batches: L2 prefetch of GDN layer `gi`'s state for the decode sequences of `b` (ssm, conv window,
    /// pending records of their slots) and of its w_ba / params, on the side stream, forked here from the main stream
    /// (gdn::prefetch_state; joined by the current layer's MoE). gdn::decode_small loads these before its PDL
    /// wait while the qkvz GEMM streams its weights, and its last CTAs reach that wait after the GEMM ended. Launched
    /// after the previous GDN layer's decode (for layer 0: before its qkvz GEMM): the decode ends earlier at 1
    /// decoder, no change at 2. A hint only (results do not depend on it).
    fn gdn_state_prefetch(&self, gi: usize, b: &Batch) -> Result<()> {
        let Some(m) = self.w.layers.iter().filter_map(|l| if let Mixer::Gdn(m) = &l.mixer { Some(m) } else { None }).nth(gi)
        else {
            anyhow::bail!("GDN layer {gi} out of range");
        };
        self.fork_side()?;
        unsafe {
            qk::gdn::prefetch_state(
                self.pools.gdn_state[gi],
                dp(m.ba).non_null(),
                dp(m.params).non_null(),
                b.slots.into(),
                b.bd as i64,
                qs(self.side),
            )?
        };
        Ok(())
    }

    /// GDN mixer: xn -> h. `xq_ready`: ws.xq/xsf already hold xn quantized for in_proj_qkvz (fused producer).
    /// `experts`: the layer's expert prefetch, launched before out_proj ([`Fwd::mixer_prefetch`]).
    /// The GDN kernels write out_proj's MXFP8 input (ws.xq / ws.xsf) directly. In a mixed batch the prefill chunks
    /// run on the high-priority `pf` stream concurrently with the decode part on the main stream; both only read
    /// qkvz/ba and write disjoint xq/xsf rows and state slots. Joined before out_proj. The persistent decode kernel
    /// (one CTA per SM, all resident until it ends; up to `gdn_decode.mid_ba_max` sequences the mid kernel, two CTAs per
    /// SM) waits for the prefill conv (`pf_conv`): otherwise its CTAs take every SM first and the prefill chain, the
    /// longer path, starts only after them; ordered this way the decode CTAs share the SMs with the latency-bound chunk
    /// kernel instead.
    fn gdn(&self, gi: usize, m: &GdnW, b: &Batch, xq_ready: bool, experts: Option<(&MoeW, MoeOpts)>) -> Result<()> {
        let ws = self.ws;
        let t = b.t;
        // in_proj_ba: decode-only batches of <= gdn_decode.ba_fold_max sequences inside the decode kernel (from xn,
        // before its PDL wait: the qkvz GEMM comes in between). Otherwise (BF16) on the side stream, concurrent with
        // in_proj_qkvz; both only read xn (or its MXFP8 copy). Small batches: q36k's small-M kernel, launched without
        // PDL so that it starts once the input norm completed, after the qkvz GEMM (persistent, launched early) holds
        // its SMs (an early launch delays that GEMM); larger batches: gemm::bf16.
        let fold = b.bp() == 0 && b.bd <= self.gdn_decode.ba_fold_max;
        if !fold {
            self.fork.record(self.s)?;
            self.side.wait_event(self.fork)?;
            let side = qs(self.side);
            if t <= BA_SKINNY_MAX_T {
                unsafe {
                    qk::gemm::bf16_skinny(
                        dp(ws.ba),
                        GDN_BA as i64,
                        dp(ws.xn),
                        HIDDEN as i64,
                        dp(m.ba),
                        t as i64,
                        GDN_BA as i64,
                        HIDDEN as i64,
                        false,
                        side,
                    )?
                };
            } else {
                self.bf16_gemm_on(ws.ba, GDN_BA, ws.xn, HIDDEN, m.ba, t, GDN_BA, HIDDEN, side)?;
            }
            self.join.record(self.side)?;
        }
        // decode-only batches of <= gdn_decode.small_max sequences: the small-batch kernel (same arguments), its state
        // prefetched into L2 (by the previous GDN layer)
        let small = fold && b.bd > 0 && b.bd <= self.gdn_decode.small_max;
        if small && gi == 0 {
            self.gdn_state_prefetch(0, b)?;
        }
        if xq_ready {
            self.mx_gemm_quantized(ws.big, &m.qkvz, t)?;
        } else {
            self.mx_gemm(ws.big, ws.xn, HIDDEN, &m.qkvz, t)?;
        }
        self.prefetch_side(&m.out, t)?;
        // Small decode batches: the expert prefetch right behind the out_proj one (if any), so that it is done before
        // the router (forked after the decode it ended after the post-mixer norm once out_proj got short, and FC1 paid
        // for it). The persistent decode keeps it after its kernels.
        if small {
            self.mixer_prefetch(experts, t)?;
        }
        if !fold {
            self.s.wait_event(self.join)?;
        }
        let state = self.pools.gdn_state[gi];
        let ckpt = self.pools.gdn_ckpt[gi];
        let nc = dp(self.pools.n_commit);
        let quant = qk::gdn::Mxfp8 { xq: dp(ws.xq), xsf: dp(ws.xsf), m: t as i64, n: m.out.n as i64 };
        let quant = quant.xq.non_null().map(|_| quant);
        let fork = b.bd > 0 && b.bp() > 0;
        if b.bp() > 0 {
            let st = if fork {
                self.fork.record(self.s)?;
                self.pf.wait_event(self.fork)?;
                qs(self.pf)
            } else {
                self.qs()
            };
            let batch = qk::gdn::Batch {
                cu_seqlens: Batch::off(b.cu, b.bd).into(),
                positions: b.positions.into(),
                slots: Batch::off(b.slots, b.bd).into(),
                ckpt_start: Batch::off(b.ckpt_start, b.bd).into(),
                ckpt_dst: b.ckpt_dst.into(),
            };
            unsafe {
                qk::gdn::prefill(
                    &qk::gdn::PrefillArgs {
                        out: dp(ws.mix),
                        ld_out: GDN_VALUE_DIM as i64,
                        quant,
                        state,
                        ckpt,
                        num_commit: nc.non_null(),
                        qkvz: dp(ws.big),
                        ld_qkvz: GDN_QKVZ as i64,
                        ba: dp(ws.ba),
                        ld_ba: GDN_BA as i64,
                        params: dp(m.params),
                        batch,
                        num_seqs: b.bp() as i64,
                        row0: b.td as i64,
                        num_rows: (t - b.td) as i64,
                        conv_done: if fork { Some(self.pf_conv.raw()) } else { None },
                        workspace: dp(ws.gdn_ws),
                        workspace_bytes: ws.gdn_ws_bytes,
                    },
                    st,
                )?
            };
            if fork {
                self.join.record(self.pf)?;
                self.s.wait_event(self.pf_conv)?;
            }
        }
        if b.bd > 0 {
            let batch = qk::gdn::Batch {
                cu_seqlens: b.cu.into(),
                positions: b.positions.into(),
                slots: b.slots.into(),
                ckpt_start: b.ckpt_start.into(),
                ckpt_dst: b.ckpt_dst.into(),
            };
            let max_q = self.gdn_max_q(b.max_q_decode);
            let decode: GdnDecodeFn = if small {
                qk::gdn::decode_small
            } else if !fold && b.bp() == 0 && self.gdn_decode.mid3(b.bd, max_q) {
                qk::gdn::decode_mid3
            } else if if fold { b.bd <= self.gdn_decode.mid_max } else { self.gdn_decode.mid_ba(b.bd) } {
                qk::gdn::decode_mid
            } else {
                qk::gdn::decode
            };
            unsafe {
                decode(
                    &qk::gdn::DecodeArgs {
                        out: None,
                        ld_out: GDN_VALUE_DIM as i64,
                        quant,
                        state,
                        ckpt,
                        qkvz: dp(ws.big),
                        ld_qkvz: GDN_QKVZ as i64,
                        ba: if fold { None } else { dp(ws.ba).non_null() },
                        ld_ba: GDN_BA as i64,
                        xn: dp(ws.xn).non_null(),
                        ld_xn: HIDDEN as i64,
                        w_ba: dp(m.ba).non_null(),
                        params: dp(m.params),
                        batch,
                        num_commit: nc,
                        num_seqs: b.bd as i64,
                        max_q_len: max_q as i64,
                    },
                    self.qs(),
                )?
            };
        }
        if fork {
            self.s.wait_event(self.join)?;
        }
        if !small {
            self.mixer_prefetch(experts, t)?;
        }
        if small && gi + 1 < GDN_LAYERS {
            self.gdn_state_prefetch(gi + 1, b)?;
        }
        self.mx_gemm_quantized(ws.h, &m.out, t)
    }

    /// qkv_proj of xn into ws.big (`xq_ready`: ws.xq/xsf already hold xn quantized for qkv_proj; fused producer,
    /// xn itself is then not read), then QK-norm/RoPE, the KV write of every row of `b` into pool `pool` and the
    /// FP8 queries into ws.q8.
    fn attn_qkv(&self, pool: usize, m: &AttnW, b: &Batch, xq_ready: bool) -> Result<()> {
        let ws = self.ws;
        let t = b.t;
        if xq_ready {
            self.mx_gemm_quantized(ws.big, &m.qkv, t)?;
        } else {
            self.mx_gemm(ws.big, ws.xn, HIDDEN, &m.qkv, t)?;
        }
        let prep = qk::attn::PrepArgs {
            q_fp8: dp(ws.q8),
            kv_cache: dp(self.pools.kv[pool]).non_null(),
            qkv: dp(ws.big),
            q_norm_w: dp(m.q_norm),
            k_norm_w: dp(m.k_norm),
            positions: b.positions.into(),
            page_table: opt(b.page_table),
            page_table_stride: b.pt_stride as i64,
            cu_seqlens_q: b.cu.into(),
            num_seqs: b.b as i64,
            num_tokens: t as i64,
        };
        if self.kv4(pool) {
            unsafe { qk::attn::prep_kv4(&prep, self.pools.sizes.mtp_page, self.qs())? };
            return Ok(());
        }
        if let (Some(r), Some(rp)) = (self.pools.rubikv.get(pool), &self.pools.rk) {
            // RubiKV: norm / RoPE, rotated window codes and prescaled queries: decode rows into their window pages
            // (+ sinks), prefill rows into their image, whose keys [0, p0) the same launch assembles.
            let kv = rp.kv(pool, self.pools.kv[pool], self.pools.kv_pages, b.rk.wpt);
            let pf = self.rk_scratch(b, pool);
            unsafe {
                qk::attn::prep_rk(
                    &qk::attn::PrepRkArgs {
                        q_fp8: dp(ws.q8),
                        kv,
                        pf: Some(pf),
                        counters: dp(self.pools.rubikv_counters),
                        qkv: dp(ws.big),
                        q_norm_w: dp(m.q_norm),
                        k_norm_w: dp(m.k_norm),
                        rk: r.rk(),
                        positions: b.positions.into(),
                        page_table: opt(b.page_table),
                        page_table_stride: b.pt_stride as i64,
                        cu_seqlens_q: b.cu.into(),
                        slots: b.slots.into(),
                        num_seqs: b.b as i64,
                        num_decode_seqs: b.bd as i64,
                        num_tokens: t as i64,
                    },
                    self.qs(),
                )?
            };
            return Ok(());
        }
        if let (Some(sc), Some(v4)) = (self.k8v4_scratch(pool), self.v4_pool(pool)) {
            // Single store: the FP8 images of the prefill sequences' keys before their chunks, then the step's rows
            // into the K pool, the side pool and (prefill rows) the images.
            let image = (b.bp() > 0).then(|| qk::attn::K8v4Image {
                pages: dp(sc.pages),
                num_pages: sc.num_pages as i64,
                page_table: dp(b.k8v4_pt),
                first_seq: b.bd as i64,
            });
            if let Some(image) = image {
                let max_kv_len = *b.prefill_kv_lens.iter().max().expect("prefill rows") as i64;
                unsafe {
                    qk::attn::image_k8v4(
                        &qk::attn::ImageK8v4Args {
                            image,
                            k_cache: dp(self.pools.kv[pool]),
                            v4_cache: v4,
                            num_pages: self.pools.kv_pages as i64,
                            seqs: qk::attn::PagedSeqs {
                                page_table: b.page_table.into(),
                                page_table_stride: b.pt_stride as i64,
                                kv_lens: b.kv_lens.into(),
                                cu_seqlens_q: b.cu.into(),
                            },
                            num_seqs: b.b as i64,
                            max_kv_len,
                        },
                        self.qs(),
                    )?
                };
            }
            unsafe { qk::attn::prep_k8v4(&prep, v4, image, self.qs())? };
            return Ok(());
        }
        let sim = self.kv_sim.filter(|_| pool < ATTN_LAYERS);
        if let Some(sim) = sim {
            unsafe { qk::attn::prep_rto(&prep, sim.parts, self.qs())? };
            return Ok(());
        }
        unsafe { qk::attn::prep(&prep, self.v4_pool(pool), self.qs())? };
        Ok(())
    }

    /// Pool `pool` holds NVFP4 KV (the MTP layer with `mtp_kv4`; page stride `Pools::sizes.mtp_page`).
    fn kv4(&self, pool: usize) -> bool {
        self.mtp_kv4 && pool == ATTN_LAYERS
    }

    /// The single store's prefill image scratch for target pool `pool` (`--kv-dtype fp8_k8v4pt_single`), else None.
    fn k8v4_scratch(&self, pool: usize) -> Option<K8v4Scratch> {
        self.pools.k8v4.filter(|_| pool < ATTN_LAYERS)
    }

    /// The FP4-V side pool of target pool `pool` (`--kv-dtype fp8_k8v4pt*`), else None.
    fn v4_pool(&self, pool: usize) -> Option<qk::DevPtr> {
        self.pools.kv_v4.get(pool).map(|&p| dp(p))
    }

    /// Single-token decode attention of the MTP layer over NVFP4 KV (sequences [0, n), q rows `cu`).
    fn attn_decode_kv4(&self, q: DevPtr, pt: *const i32, pt_stride: i64, kv_lens: *const i32, cu: *const i32, n: usize) -> Result<()> {
        let ws = self.ws;
        unsafe {
            qk::attn::decode_kv4(
                dp(ws.mix),
                dp(q),
                dp(self.pools.kv[ATTN_LAYERS]),
                self.pools.sizes.mtp_page,
                qk::attn::PagedSeqs {
                    page_table: pt.into(),
                    page_table_stride: pt_stride,
                    kv_lens: kv_lens.into(),
                    cu_seqlens_q: cu.into(),
                },
                n as i64,
                dp(ws.attn_ws),
                ws.attn_ws_bytes,
                self.qs(),
            )?
        };
        Ok(())
    }

    /// o_proj input = attention output (ws.mix rows [0, t)) * sigmoid(gate of the qkv rows at `qkv`), quantized for
    /// o_proj in one kernel; o_proj into ws.h.
    fn attn_out(&self, m: &AttnW, qkv: DevPtr, t: usize) -> Result<()> {
        let ws = self.ws;
        unsafe {
            qk::gemm::attn_gate_quant_mxfp8(
                dp(ws.xq),
                dp(ws.xsf),
                dp(ws.mix),
                dp(qkv),
                QKV_PROJ as i64,
                t as i64,
                m.o.n as i64,
                ATTN_OUT_IN as i64,
                self.qs(),
            )?
        };
        self.mx_gemm_quantized(ws.h, &m.o, t)
    }

    /// Attention mixer over KV pool `pool`: xn -> h (see [`Fwd::attn_qkv`] for `xq_ready`; `experts`: the layer's
    /// expert prefetch, launched before the output gate and o_proj, [`Fwd::mixer_prefetch`]).
    pub fn attn(&self, pool: usize, m: &AttnW, b: &Batch, xq_ready: bool, experts: Option<(&MoeW, MoeOpts)>) -> Result<()> {
        let ws = self.ws;
        let t = b.t;
        let kv = self.pools.kv[pool];
        let np = self.pools.kv_pages as i64;
        let stride = b.pt_stride as i64;
        self.attn_qkv(pool, m, b, xq_ready)?;
        let rubikv = self.pools.rubikv.get(pool);
        let scale = rubikv.map_or(qk::attn::SOFTMAX_SCALE, |r| r.softmax_scale());
        // RubiKV storage: decode / verify rows read the compressed pages, window pages and sinks (attn::decode_dl_rk);
        // prefill rows read the step's FP8 images (scratch page table). Otherwise both read the FP8 pool.
        let rk_store = self.pools.rk.as_ref().filter(|_| pool < ATTN_LAYERS);
        // Single store: prefill rows read the step's FP8 images, decode / verify rows the K and side pools
        // (attn::decode_dl_k8v4).
        let k8v4 = self.k8v4_scratch(pool);
        let prefill_kv = match (rk_store, k8v4) {
            (Some(rp), _) => {
                (rp.scratch, rp.scratch_pages + ATTN_LAYERS * rp.keep_pages, b.rk.pt(pool).0 as usize as *const i32)
            }
            (None, Some(sc)) => (sc.pages, sc.num_pages, b.k8v4_pt.0 as usize as *const i32),
            (None, None) => (kv, self.pools.kv_pages, b.page_table),
        };
        // o_proj weights to L2 on the side stream while the decode attention runs.
        self.prefetch_side(&m.o, t)?;
        if self.kv4(pool) {
            // MTP draft passes: single-token decode rows only.
            anyhow::ensure!(b.bp() == 0 && b.max_q_decode == 1, "NVFP4 MTP KV: draft passes must be q_len 1 decodes");
            let (pt, pt_stride, kv_lens) = match &b.decode_attn {
                Some(a) => (a.page_table, a.pt_stride as i64, a.kv_lens),
                None => (b.page_table, stride, b.kv_lens),
            };
            self.attn_decode_kv4(ws.q8, pt, pt_stride, kv_lens, b.cu, b.bd)?;
            self.mixer_prefetch(experts, t)?;
            return self.attn_out(m, ws.big, t);
        }
        // Mixed batches with a `kf` prefill plan and trtllm-gen decode under `--mixed-attn-fork` (`Batch::prefill_fork`,
        // off by default): the decode attention runs on the high-priority `pf` stream, launched first, and the prefill
        // attention on the main stream with its own workspace (`attn_pf_ws`); joined before the output gate. Both only
        // read q8 / the KV pool and write disjoint rows of ws.mix, and the prefill plan is the one the serial order ran
        // (outputs bitwise equal). The `kf` grid fills the SMs the few decode CTAs leave instead of waiting for their
        // tail. Otherwise decode, then prefill attention on the main stream.
        let fork = b.prefill_fork && b.bd > 0 && b.bp() > 0 && pool < ATTN_LAYERS;
        let dst = if fork {
            self.fork.record(self.s)?;
            self.pf.wait_event(self.fork)?;
            qs(self.pf)
        } else {
            self.qs()
        };
        if let Some(rp) = rk_store.filter(|_| b.bd > 0) {
            anyhow::ensure!(b.decode_attn.is_none(), "RubiKV target layers: no remapped decode view");
            let kvs = rp.kv(pool, kv, self.pools.kv_pages, b.rk.wpt);
            unsafe {
                qk::attn::decode_dl_rk(
                    &qk::attn::DecodeDlRkArgs {
                        out: dp(ws.mix),
                        q_fp8: dp(ws.q8),
                        kv: kvs,
                        seqs: qk::attn::PagedSeqs {
                            page_table: b.page_table.into(),
                            page_table_stride: stride,
                            kv_lens: b.kv_lens.into(),
                            cu_seqlens_q: b.cu.into(),
                        },
                        slots: b.slots.into(),
                        sm_die: opt(self.sm_die),
                        num_seqs: b.bd as i64,
                        num_tokens: t as i64,
                        max_q_len: b.max_q_decode as i64,
                        chunks_per_sm: DL_CHUNKS_PER_SM,
                        softmax_scale: scale,
                        workspace: dp(ws.attn_ws),
                        workspace_bytes: ws.attn_ws_bytes,
                    },
                    self.qs(),
                )?
            };
        } else if b.bd > 0 && pool < ATTN_LAYERS && b.decode_attn.is_none() && self.uses_decode_dl(b.bd, b.max_q_decode) {
            let decode_dl: unsafe fn(&qk::attn::DecodeDlArgs, qk::Stream) -> qk::Result<()> =
                if k8v4.is_some() { qk::attn::decode_dl_k8v4 } else { qk::attn::decode_dl };
            unsafe {
                decode_dl(
                    &qk::attn::DecodeDlArgs {
                        out: dp(ws.mix),
                        q_fp8: dp(ws.q8),
                        kv_cache: dp(kv),
                        num_pages: np,
                        v4: self.v4_pool(pool),
                        seqs: qk::attn::PagedSeqs {
                            page_table: b.page_table.into(),
                            page_table_stride: stride,
                            kv_lens: b.kv_lens.into(),
                            cu_seqlens_q: b.cu.into(),
                        },
                        sm_die: opt(self.sm_die),
                        num_seqs: b.bd as i64,
                        num_tokens: t as i64,
                        max_q_len: b.max_q_decode as i64,
                        die_split_page: 0,
                        chunks_per_sm: DL_CHUNKS_PER_SM,
                        steal: DL_STEAL,
                        softmax_scale: scale,
                        workspace: dp(ws.attn_ws),
                        workspace_bytes: ws.attn_ws_bytes,
                    },
                    self.qs(),
                )?
            };
        } else if b.bd > 0 {
            anyhow::ensure!(k8v4.is_none(), "single-store target KV: decode / verify attention must be attn::decode_dl_k8v4");
            let (pt, pt_stride, kv_lens, max_kv, skew) = match &b.decode_attn {
                Some(a) => (a.page_table, a.pt_stride as i64, a.kv_lens, a.max_kv as i64, a.kv_skew),
                None => (b.page_table, stride, b.kv_lens, self.max_model_len as i64, b.kv_skew),
            };
            unsafe {
                qk::attn::decode(
                    &qk::attn::DecodeArgs {
                        out: dp(ws.mix),
                        q_fp8: dp(ws.q8),
                        kv_cache: dp(kv),
                        num_pages: np,
                        seqs: qk::attn::PagedSeqs {
                            page_table: pt.into(),
                            page_table_stride: pt_stride,
                            kv_lens: kv_lens.into(),
                            cu_seqlens_q: b.cu.into(),
                        },
                        num_seqs: b.bd as i64,
                        num_tokens: t as i64,
                        max_q_len: b.max_q_decode as i64,
                        max_kv_len: max_kv,
                        kv_skew: skew,
                        softmax_scale: scale,
                        workspace: dp(ws.attn_ws),
                        workspace_bytes: ws.attn_ws_bytes,
                    },
                    dst,
                )?
            };
        }
        if fork {
            self.join.record(self.pf)?;
            self.attn_prefill(prefill_kv, b, scale, ws.attn_pf_ws, ws.attn_pf_ws_bytes, self.qs())?;
            self.s.wait_event(self.join)?;
        } else if b.bp() > 0 {
            self.attn_prefill(prefill_kv, b, scale, ws.attn_ws, ws.attn_ws_bytes, self.qs())?;
        }
        if let Some(sim) = self.kv_sim.filter(|_| pool < ATTN_LAYERS) {
            // After the attention launches: the step's queries read its own KV in FP8, earlier KV FP4-rounded.
            let staging = self.pools.kv_sim_staging.get(pool).and_then(|p| dp(*p).non_null());
            unsafe {
                qk::attn::kv_sim(
                    dp(kv),
                    staging,
                    b.positions.into(),
                    b.page_table.into(),
                    stride,
                    b.cu.into(),
                    opt(b.slots),
                    b.b as i64,
                    t as i64,
                    sim.format,
                    sim.parts,
                    self.qs(),
                )?
            };
        }
        if let (Some(r), Some(rp)) = (rubikv, rk_store) {
            let rk = r.rk();
            let kvs = rp.kv(pool, kv, self.pools.kv_pages, b.rk.wpt);
            let pf = self.rk_scratch(b, pool);
            // The commit CTAs encode the units this step completed, copy the prefill chunks' window blocks into their
            // window pages and their sinks into the slots and this step's checkpoint saves.
            let commit = qk::attn::CommitRkArgs {
                kv: kvs,
                pf: Some(pf),
                ckpt_snap_base: dp(rp.snap[pool]),
                ckpt_bytes: rp.ckpt_bytes,
                counters: dp(self.pools.rubikv_counters),
                seqs: qk::attn::PagedSeqs {
                    page_table: dp(DevPtr(b.page_table as usize as u64)),
                    page_table_stride: stride,
                    kv_lens: dp(DevPtr(b.kv_lens as usize as u64)),
                    cu_seqlens_q: dp(DevPtr(b.cu as usize as u64)),
                },
                slots: dp(DevPtr(b.slots as usize as u64)),
                snap: dp(b.rk.snap),
                num_seqs: b.b as i64,
                num_decode_seqs: b.bd as i64,
                num_snap: b.rk.num_snap as i64,
                enc_ctas: b.rk.enc_ctas as i64,
            };
            // The commit runs on a second stream, forked right after out_rk. It reads only the step's storage, image
            // scratch and metadata (not out_rk's outputs), so it overlaps o_proj, the post-attention norm and the MoE;
            // the layer's MoE joins it, before the next attention layer's prep_rk reuses the image scratch. Steps with
            // prefill rows put it on the shared expert's side stream (on `rk_side` it overlapped o_proj and the norm
            // instead: e14 +0.4-0.6 us per layer); decode-only steps on `rk_side` (P0 C1024: -166 us per step vs the
            // main stream, -85 on the shared side stream, where the shared expert queues behind it).
            let side = commit.num_seqs > 0 && commit.enc_ctas > 0;
            let own = side && b.bp() == 0;
            self.mixer_prefetch(experts, t)?;
            unsafe {
                qk::attn::out_rk(
                    dp(ws.xq),
                    dp(ws.xsf),
                    dp(ws.mix),
                    dp(ws.big),
                    QKV_PROJ as i64,
                    rk,
                    t as i64,
                    m.o.n as i64,
                    if side { None } else { Some(commit) },
                    self.qs(),
                )?
            };
            if own {
                self.fork.record(self.s)?;
                self.rk_side.wait_event(self.fork)?;
                self.rk_open.set(true);
                unsafe { qk::attn::commit_rk(rk, &commit, qs(self.rk_side))? };
                self.rk_join.record(self.rk_side)?;
            } else if side {
                self.fork_side()?;
                unsafe { qk::attn::commit_rk(rk, &commit, qs(self.side))? };
            }
            self.mx_gemm_quantized(ws.h, &m.o, t)?;
            return Ok(());
        }
        self.mixer_prefetch(experts, t)?;
        self.attn_out(m, ws.big, t)
    }

    /// The layer's expert prefetch ([`Fwd::expert_prefetch`]: `experts` = the layer's MoE), on the side stream forked
    /// right after the mixer's attention / GDN kernels (GDN layers with the small decode kernel: right after the
    /// qkvz GEMM, behind the out_proj prefetch), so that it runs during the output projection, the post-mixer norm and
    /// the router (at the router it overlaps FC1 and its gain is gone; launched with the
    /// persistent GDN decode it waits for that grid's SMs and slows out_proj). Joined by [`Fwd::moe`].
    fn mixer_prefetch(&self, experts: Option<(&MoeW, MoeOpts)>, t: usize) -> Result<()> {
        let Some((m, o)) = experts else { return Ok(()) };
        self.fork_side()?;
        unsafe {
            qk::moe::prefetch_hist(
                dp(m.hist),
                dp(m.w13),
                dp(m.w13_sf),
                t as i64,
                (EXPERTS + 1) as i64,
                o.top_k as i64,
                HIDDEN as i64,
                EXPERT_INTER as i64,
                m.quant,
                qs(self.side),
            )?
        };
        Ok(())
    }

    /// Choose the attention prefill kernel for the prefill part of `b` and build its work list in `staging`
    /// (host only; once per batch, all attention layers of the batch reuse it). `staging` = pinned buffer of
    /// `attn::prefill_plan_host_bytes()` bytes (4-byte aligned) that stays untouched until the stream passed the
    /// batch's [`Fwd::upload_prefill_plan`].
    pub fn plan_prefill(&self, b: &mut Batch, staging: *mut c_void) -> Result<()> {
        b.prefill_plan = qk::attn::PrefillPlan::default();
        b.prefill_fork = false;
        if b.bp() == 0 {
            return Ok(());
        }
        let ws = self.ws;
        // Planned against the main attention workspace as in the serial order (the trtllm-gen kernels' KV split
        // depends on the workspace size); a `kf` plan never needs more than `attn_pf_ws` holds (its partials are
        // capped at the size that workspace was made for). Without staging the planner never picks `kf` (`prefill_kf`).
        let staging = if self.prefill_kf && !staging.is_null() {
            // SAFETY: the caller's pinned buffer of prefill_plan_host_bytes() bytes, not otherwise accessed here.
            Some(unsafe { std::slice::from_raw_parts_mut(staging.cast::<i32>(), qk::attn::prefill_plan_host_bytes() / 4) })
        } else {
            None
        };
        b.prefill_plan = qk::attn::prefill_plan_make(
            staging,
            &b.prefill_q_lens,
            &b.prefill_kv_lens,
            b.td as i64,
            b.pt_stride as i64,
            ws.attn_ws_bytes,
        )?;
        // Opt-in only (`--mixed-attn-fork`): the `kf` grid's resident CTAs spin on arrivals of other CTAs of the grid,
        // so it must get its missing CTAs placed; a pending grid of a higher-priority stream that cannot be placed (the
        // decode kernel's CGA cluster variants) can keep them from being dispatched. Never next to
        // attn::decode_dl: both it and `kf` are persistent grids whose CTAs spin on work of other CTAs of the same
        // grid, so each can hold SMs the other still needs (a large mixed step hung the device).
        b.prefill_fork = self.mixed_attn_fork
            && b.bd > 0
            && b.prefill_plan.tactic == qk::attn::PrefillTactic::Kf
            && !self.uses_decode_dl(b.bd, b.max_q_decode);
        Ok(())
    }

    /// Enqueue the upload of `b`'s prefill work list (built by [`Fwd::plan_prefill`] into `staging`) into the
    /// workspace its launches use (`attn_pf_ws` when forked). The `kf` work list has one device location per
    /// workspace, so every batch's upload must sit on the stream between the previous batch's last and its own first
    /// prefill attention launch (all on the main stream).
    pub fn upload_prefill_plan(&self, b: &Batch, staging: *const c_void) -> Result<()> {
        if b.bp() == 0 {
            return Ok(());
        }
        let ws = self.ws;
        let (w, wb) = if b.prefill_fork { (ws.attn_pf_ws, ws.attn_pf_ws_bytes) } else { (ws.attn_ws, ws.attn_ws_bytes) };
        let staging = (!staging.is_null()).then(|| {
            // SAFETY: the pinned buffer `plan_prefill` wrote, prefill_plan_host_bytes() bytes.
            unsafe { std::slice::from_raw_parts(staging.cast::<i32>(), qk::attn::prefill_plan_host_bytes() / 4) }
        });
        unsafe { qk::attn::prefill_plan_upload(&b.prefill_plan, staging, dp(w), wb, self.qs())? };
        Ok(())
    }

    /// The step's RubiKV image scratch in target layer `l` (prefill sequences imaged; decode sequences read the
    /// compressed storage).
    fn rk_scratch(&self, b: &Batch, l: usize) -> qk::attn::RkScratch {
        let rp = self.pools.rk.as_ref().expect("RubiKV storage");
        qk::attn::RkScratch {
            pages: dp(rp.scratch),
            num_pages: (rp.scratch_pages + ATTN_LAYERS * rp.keep_pages) as i64,
            page_table: dp(b.rk.pt(l)),
            page_table_stride: b.pt_stride as i64,
            first_seq: b.bd as i64,
            keep: dp(b.rk.keep),
            fresh_rows: b.rk.fresh_rows,
            decode_rows: b.rk.decode_rows,
        }
    }

    /// Prefill attention of `b`'s prefill chunks over FP8 pages `(base, pages, page table)` (the KV pool and the
    /// batch page table, or the RubiKV images; plan `b.prefill_plan`, uploaded into `w`).
    fn attn_prefill(
        &self,
        (kv, np, pt): (DevPtr, usize, *const i32),
        b: &Batch,
        scale: f32,
        w: DevPtr,
        wb: usize,
        st: qk::Stream,
    ) -> Result<()> {
        let ws = self.ws;
        let max_q = *b.prefill_q_lens.iter().max().unwrap() as i64;
        let max_kv = *b.prefill_kv_lens.iter().max().unwrap() as i64;
        unsafe {
            qk::attn::prefill(
                &qk::attn::PrefillArgs {
                    out: dp(ws.mix),
                    q_fp8: dp(ws.q8),
                    kv_cache: dp(kv),
                    num_pages: np as i64,
                    seqs: qk::attn::PagedSeqs {
                        page_table: Batch::off(pt, b.bd * b.pt_stride).into(),
                        page_table_stride: b.pt_stride as i64,
                        kv_lens: Batch::off(b.kv_lens, b.bd).into(),
                        cu_seqlens_q: Batch::off(b.cu, b.bd).into(),
                    },
                    num_seqs: b.bp() as i64,
                    num_tokens: b.t as i64,
                    max_q_len: max_q,
                    max_kv_len: max_kv,
                    plan: Some(b.prefill_plan),
                    softmax_scale: scale,
                    workspace: dp(w),
                    workspace_bytes: wb,
                },
                st,
            )?
        };
        Ok(())
    }

    /// The MoE call over `t` rows runs the shared expert folded into the routed experts.
    fn folded(&self, m: &MoeW, t: usize, o: MoeOpts) -> bool {
        o.shared && m.shared_fold && t <= self.shared_fold_max_t
    }

    /// The MoE call over `t` rows L2-prefetches the FC1 weights of the experts the layer's previous folded call used
    /// (folded MXFP4 calls of at least `expert_prefetch_min_t` and at most moe::HIST_MAX_TOKENS rows, the calls that
    /// write the history; MXFP8: 2 MB per expert, slower at 12 rows). Launched by [`Fwd::mixer_prefetch`].
    fn expert_prefetch(&self, m: &MoeW, t: usize, o: MoeOpts) -> bool {
        self.expert_prefetch_min_t > 0
            && t >= self.expert_prefetch_min_t
            && t <= qk::moe::HIST_MAX_TOKENS as usize
            && m.quant == qk::moe::Quant::Mxfp4
            && self.folded(m, t, o)
    }

    /// MoE on xn2: routed experts up to FC2 (finalized by the next `combine_norm`), shared expert -> sh_out. On
    /// entry ws.xq/xsf hold xn2 quantized for the shared expert's gate_up GEMM (fused post-mixer norm in `layer`).
    /// The shared expert (latency-bound small GEMMs; ws.xq/xsf, sh_gu, sh_out, gemm_ws) runs on the side stream
    /// while the routed experts (router included; moe_ws only) run on the main stream; joined before returning.
    /// Folded ([`Fwd::folded`]): the shared expert runs as one more routed expert in the MoE workspace instead (and
    /// with [`Fwd::expert_prefetch`] the side stream already prefetched the experts of the layer's previous folded
    /// call, [`Fwd::mixer_prefetch`]). Without the shared expert (`o.shared` false) sh_out is zeroed instead. Earlier
    /// side-stream work of the layer ([`Fwd::fork_side`]: prefetches) is joined too.
    fn moe(&self, m: &MoeW, t: usize, o: MoeOpts) -> Result<()> {
        let ws = self.ws;
        let folded = self.folded(m, t, o);
        if o.shared && !folded {
            self.fork_side()?;
            let side = qs(self.side);
            self.mx_gemm_quantized_on(ws.sh_gu, &m.sh_gate_up, t, side)?;
            unsafe {
                qk::gemm::silu_mul_quant_mxfp8(
                    dp(ws.xq),
                    dp(ws.xsf),
                    dp(ws.sh_gu),
                    (2 * SHARED_INTER) as i64,
                    t as i64,
                    m.sh_down.n as i64,
                    SHARED_INTER as i64,
                    side,
                )?
            };
            self.mx_gemm_quantized_on(ws.sh_out, &m.sh_down, t, side)?;
            self.join.record(self.side)?;
        } else {
            if self.side_open.get() {
                // Joins the mixer's side-stream prefetches.
                self.join.record(self.side)?;
            }
            if !o.shared {
                unsafe { self.s.memset(ws.sh_out, 0, t * HIDDEN * 2)? };
            }
        }
        // Folded: router GEMM + top-k + MXFP8 input quant + routing (shared expert appended to every token), FC1, FC2.
        // Else: router GEMM + top-k + MXFP8 input quant (one fused kernel for t <= 768), routing permutation, FC1, FC2.
        let route = if folded {
            qk::moe::RouteSrc::GateShared { gate: dp(m.gate), hist: dp(m.hist).non_null() }
        } else {
            qk::moe::RouteSrc::Gate(dp(m.gate))
        };
        let args = qk::moe::ForwardArgs {
            out: None,
            x: dp(ws.xn2),
            route,
            w13: dp(m.w13),
            w13_sf: dp(m.w13_sf),
            w2: dp(m.w2),
            w2_sf: dp(m.w2_sf),
            num_tokens: t as i64,
            num_experts: EXPERTS as i64,
            top_k: o.top_k as i64,
            hidden: HIDDEN as i64,
            inter: EXPERT_INTER as i64,
            quant: m.quant,
            workspace: dp(ws.moe_ws),
            workspace_bytes: ws.moe_ws_bytes,
        };
        unsafe { qk::moe::forward(&args, self.qs())? };
        if self.side_open.replace(false) {
            self.s.wait_event(self.join)?;
        }
        if self.rk_open.replace(false) {
            self.s.wait_event(self.rk_join)?;
        }
        Ok(())
    }

    /// Finalize the previous layer's MoE (routed FC2 rows in the MoE workspace + gated sh_out or, folded, the shared
    /// expert's FC2 rows; gate from xn2 and `prev`; `o` as in that MoE call), add it to the residual and apply the
    /// norm `w_norm`: bf16 into `out` (if any) and, with `next`, the MXFP8 quantization for `next`'s GEMM into
    /// ws.xq/xsf, in one kernel.
    #[allow(clippy::too_many_arguments)]
    fn combine_norm(
        &self,
        prev: &MoeW,
        o: MoeOpts,
        w_norm: DevPtr,
        out: Option<DevPtr>,
        next: Option<&Mx>,
        t: usize,
    ) -> Result<()> {
        let ws = self.ws;
        let xq = next.and_then(|_| dp(ws.xq).non_null()).map(|xq| qk::moe::Mxfp8Out { xq, xsf: dp(ws.xsf) });
        let args = qk::moe::CombineAddRmsnormQuantMxfp8Args {
            xq,
            y: out.and_then(|p| dp(p).non_null()),
            residual: dp(ws.residual),
            shared: if self.folded(prev, t, o) { None } else { dp(ws.sh_out).non_null() },
            x: dp(ws.xn2),
            w_gate: dp(prev.shared_gate),
            w_norm: dp(w_norm),
            num_tokens: t as i64,
            num_experts: EXPERTS as i64,
            top_k: o.top_k as i64,
            hidden: HIDDEN as i64,
            inter: EXPERT_INTER as i64,
            n_next: next.map_or(0, |w| w.n as i64),
            eps: RMS_EPS,
            workspace: dp(ws.moe_ws),
            workspace_bytes: ws.moe_ws_bytes,
        };
        unsafe { qk::moe::combine_add_rmsnorm_quant_mxfp8(&args, self.qs())? };
        Ok(())
    }

    /// One decoder layer; on entry xn = input-norm output (and, with `xq_ready`, its MXFP8 quantization for the
    /// mixer's input projection in ws.xq/xsf), residual updated; on exit the MoE workspace / sh_out / xn2 hold the
    /// MoE parts (combined by the next `combine_norm`).
    fn layer(&self, l: &LayerW, gdn_index: Option<usize>, attn_pool: usize, b: &Batch, xq_ready: bool, o: MoeOpts) -> Result<()> {
        let experts = self.expert_prefetch(&l.moe, b.t, o).then_some((&l.moe, o));
        match (&l.mixer, gdn_index) {
            (Mixer::Gdn(m), Some(gi)) => self.gdn(gi, m, b, xq_ready, experts)?,
            (Mixer::Attn(m), _) => self.attn(attn_pool, m, b, xq_ready, experts)?,
            _ => unreachable!("layer type mismatch"),
        }
        self.ffn(l, b.t, o)
    }

    /// Second half of a layer over rows [0, t): residual += h; xn2 = norm (bf16, read by the router and the routed
    /// experts) and its MXFP8 quantization for the shared expert's gate_up GEMM, in one kernel; then the MoE.
    fn ffn(&self, l: &LayerW, t: usize, o: MoeOpts) -> Result<()> {
        let ws = self.ws;
        unsafe {
            qk::gemm::add_rmsnorm_quant_mxfp8(
                dp(ws.xq),
                dp(ws.xsf),
                dp(ws.xn2).non_null(),
                dp(ws.residual).non_null(),
                dp(ws.h),
                dp(l.post_norm),
                t as i64,
                l.moe.sh_gate_up.n as i64,
                HIDDEN as i64,
                RMS_EPS,
                self.qs(),
            )?
        };
        self.moe(&l.moe, t, o)
    }

    /// Target model: embedding -> 40 layers -> final norm into `ws.h` (post-final-norm hidden, rows [0, t)).
    /// The prefill attention plan of `b` is built (host) and uploaded right before the first attention layer, so
    /// the host planning overlaps the GPU running the layers before it. `staging`: see [`Fwd::plan_prefill`].
    /// The same as [`Fwd::target_begin`], [`Fwd::target_layer`] for every layer and [`Fwd::target_end`] (the overlap
    /// lane launches them as separate stages).
    pub fn target(&self, b: &mut Batch, staging: *mut c_void) -> Result<()> {
        self.target_begin(b)?;
        for i in 0..LAYERS {
            self.target_layer(b, i, staging)?;
        }
        self.target_end(b)
    }

    /// Embedding and the first layer's input norm.
    pub fn target_begin(&self, b: &Batch) -> Result<()> {
        let ws = self.ws;
        let w = self.w;
        let hd = HIDDEN as i64;
        unsafe {
            qk::misc::embedding_rmsnorm(
                dp(ws.xn),
                hd,
                dp(ws.residual),
                hd,
                dp(w.embed),
                dp(w.layers[0].in_norm),
                b.ids.into(),
                b.t as i64,
                hd,
                RMS_EPS,
                self.qs(),
            )?
        };
        Ok(())
    }

    /// Target layer `i` (after [`Fwd::target_begin`] and layers 0..i): the previous layer's MoE combine + this
    /// layer's input norm, then the layer.
    pub fn target_layer(&self, b: &mut Batch, i: usize, staging: *mut c_void) -> Result<()> {
        let ws = self.ws;
        let w = self.w;
        let l = &w.layers[i];
        if i > 0 {
            // GDN layers also read the bf16 xn (in_proj_ba); attention layers only the quantized one.
            let (xn, next) = match &l.mixer {
                Mixer::Gdn(m) => (Some(ws.xn), &m.qkvz),
                Mixer::Attn(m) => (None, &m.qkv),
            };
            self.combine_norm(&w.layers[i - 1].moe, MoeOpts::FULL, l.in_norm, xn, Some(next), b.t)?;
        }
        let ai = (0..i).filter(|&j| is_attn_layer(j)).count();
        if is_attn_layer(i) {
            if ai == 0 {
                self.plan_prefill(b, staging)?;
                self.upload_prefill_plan(b, staging)?;
            }
            self.layer(l, None, ai, b, i > 0, MoeOpts::FULL)
        } else {
            self.layer(l, Some(i - ai), 0, b, i > 0, MoeOpts::FULL)
        }
    }

    /// Final MoE combine + final norm into `ws.h` (after every [`Fwd::target_layer`]).
    pub fn target_end(&self, b: &Batch) -> Result<()> {
        let w = self.w;
        self.combine_norm(&w.layers[LAYERS - 1].moe, MoeOpts::FULL, w.final_norm, Some(self.ws.h), None, b.t)
    }

    /// MTP input over rows [0, t): pre-fc norms of embed(ids) and the hidden rows `h_rows[r]` of `h` (row stride
    /// HIDDEN; `h_rows` null: rows [0, t)), fc into `res` (row stride HIDDEN), and the layer's input norm of `res`
    /// quantized for qkv_proj into ws.xq/xsf (one kernel; xn itself is not needed: the MTP layer's mixer is an
    /// attention mixer, which reads only the quantized input). Up to `MTP_FC_SKINNY_MAX_T` rows the fc is the skinny
    /// BF16 GEMM (draft-only: the fc's fp32 summation order differs from gemm::bf16's).
    fn mtp_in(&self, t: usize, ids: *const i32, h: DevPtr, h_rows: *const i32, res: DevPtr) -> Result<()> {
        let ws = self.ws;
        let m = &self.w.mtp;
        let Mixer::Attn(a) = &m.layer.mixer else { unreachable!("MTP layer is an attention layer") };
        let hd = HIDDEN as i64;
        unsafe {
            qk::misc::mtp_prep(
                &qk::misc::MtpPrepArgs {
                    out: dp(ws.big),
                    ld_out: 2 * hd,
                    h: dp(h),
                    ld_h: hd,
                    table: dp(self.w.embed),
                    w_emb: dp(m.pre_fc_norm_embedding),
                    w_hidden: dp(m.pre_fc_norm_hidden),
                    ids: ids.into(),
                    h_rows: qk::DevPtr::from(h_rows).non_null(),
                    num_tokens: t as i64,
                    hidden: hd,
                    eps: RMS_EPS,
                },
                self.qs(),
            )?
        };
        // fc output is the decoder layer input; with residual=None the layer's first norm sets residual = x.
        if t <= MTP_FC_SKINNY_MAX_T {
            unsafe {
                qk::gemm::bf16_skinny(dp(res), hd, dp(ws.big), 2 * hd, dp(m.fc), t as i64, hd, 2 * hd, true, self.qs())?
            };
        } else {
            self.bf16_gemm(res, HIDDEN, ws.big, 2 * HIDDEN, m.fc, t, HIDDEN, 2 * HIDDEN)?;
        }
        unsafe {
            qk::gemm::add_rmsnorm_quant_mxfp8(
                dp(ws.xq),
                dp(ws.xsf),
                None,
                None,
                dp(res),
                dp(m.layer.in_norm),
                t as i64,
                a.qkv.n as i64,
                hd,
                RMS_EPS,
                self.qs(),
            )?
        };
        Ok(())
    }

    /// MTP layer over `b` (ids = next tokens, `hsrc` rows = target/MTP hidden at the same positions, row stride
    /// HIDDEN). Output: post-`mtp.norm` hidden in `ws.h` rows [0, t) and, with `head`, its MXFP8 quantization for
    /// that GEMM (the MXFP8 draft lm_head) in ws.xq/xsf (fused into the final norm). `hsrc` may be `ws.h` (read
    /// before ws.h is written).
    pub fn mtp(&self, b: &Batch, hsrc: DevPtr, head: Option<&Mx>) -> Result<()> {
        let m = &self.w.mtp;
        self.mtp_in(b.t, b.ids, hsrc, std::ptr::null(), self.ws.residual)?;
        self.layer(&m.layer, None, ATTN_LAYERS, b, true, self.draft_moe)?;
        self.combine_norm(&m.layer.moe, self.draft_moe, m.norm, Some(self.ws.h), head, b.t)
    }

    /// First MTP pass over the verified / prompt rows `b` (as [`Fwd::mtp`]; the hidden input of MTP row r is row
    /// `h_rows[r]` of `h`, row stride HIDDEN, not ws.hm), computing only what is needed: every row's MTP-layer KV (its
    /// input, fc, norm, qkv_proj and KV write), and for the `sel.n` rows that give draft 1 (`sel.rows`) also attention
    /// (single-token queries), o_proj, MoE and the final norm. Output: post-`mtp.norm` hidden of the selected rows in
    /// `ws.h` rows [0, sel.n), in `sel` order (and quantized for `head`, as [`Fwd::mtp`]).
    pub fn mtp_first(&self, b: &Batch, h: DevPtr, h_rows: *const i32, sel: &MtpRows, head: Option<&Mx>) -> Result<()> {
        let ws = self.ws;
        let m = &self.w.mtp;
        let Mixer::Attn(a) = &m.layer.mixer else { unreachable!("MTP layer is an attention layer") };
        let (t, n) = (b.t, sel.n);
        // The fc output of all t rows goes to ws.hm; the selected rows' residual is gathered from there below.
        self.mtp_in(t, b.ids, h, h_rows, ws.hm)?;
        self.attn_qkv(ATTN_LAYERS, a, b, true)?;
        if n == 0 {
            return Ok(());
        }
        // Compact the selected rows in one launch: FP8 queries -> ws.xq (free until the gate quantization), qkv rows
        // (for the gate) -> ws.big after the t rows, residual -> residual rows [0, n).
        anyhow::ensure!((t + n) * QKV_PROJ <= ws.rows * GDN_QKVZ, "MTP: {t} + {n} qkv rows exceed ws.big");
        let st = self.qs();
        let qkv_sel = ws.big.add(t * QKV_PROJ * 2);
        let q8_cols = (Q_HEADS * HEAD_DIM / 2) as i64; // e4m3 row as bf16 elements
        let (qc, hd) = (QKV_PROJ as i64, HIDDEN as i64);
        let g = |out: DevPtr, input: DevPtr, cols: i64| qk::misc::Gather {
            out: dp(out),
            ld_out: cols,
            input: dp(input),
            ld_in: cols,
            cols,
        };
        let gathers = [g(ws.xq, ws.q8, q8_cols), g(qkv_sel, ws.big, qc), g(ws.residual, ws.hm, hd)];
        unsafe { qk::misc::gather_rows_batch(&gathers, sel.rows.into(), n as i64, st)? };
        let (pt, pt_stride, kv_lens, max_kv, skew) = match &sel.attn {
            Some(w) => (w.page_table, w.pt_stride as i64, w.kv_lens, w.max_kv as i64, w.kv_skew),
            None => (b.page_table, b.pt_stride as i64, sel.kv_lens, self.max_model_len as i64, sel.kv_skew),
        };
        if self.mtp_kv4 {
            self.attn_decode_kv4(ws.xq, pt, pt_stride, kv_lens, sel.cu, n)?;
        } else {
            unsafe {
                qk::attn::decode(
                    &qk::attn::DecodeArgs {
                        out: dp(ws.mix),
                        q_fp8: dp(ws.xq),
                        kv_cache: dp(self.pools.kv[ATTN_LAYERS]),
                        num_pages: self.pools.kv_pages as i64,
                        seqs: qk::attn::PagedSeqs {
                            page_table: pt.into(),
                            page_table_stride: pt_stride,
                            kv_lens: kv_lens.into(),
                            cu_seqlens_q: sel.cu.into(),
                        },
                        num_seqs: n as i64,
                        num_tokens: n as i64,
                        max_q_len: 1,
                        max_kv_len: max_kv,
                        kv_skew: skew,
                        softmax_scale: qk::attn::SOFTMAX_SCALE,
                        workspace: dp(ws.attn_ws),
                        workspace_bytes: ws.attn_ws_bytes,
                    },
                    st,
                )?
            };
        }
        self.attn_out(a, qkv_sel, n)?;
        self.ffn(&m.layer, n, self.draft_moe)?;
        self.combine_norm(&m.layer.moe, self.draft_moe, m.norm, Some(ws.h), head, n)
    }
}

/// Selected rows of a first MTP pass ([`Fwd::mtp_first`]): sequence s < n of the batch (its first n sequences;
/// their page-table rows are the batch's rows [0, n)) continues from MTP row `rows[s]`, whose query attends to
/// `kv_lens[s]` = its position + 1 tokens (through `attn` instead when set: the window view, `kv_lens` then in view
/// tokens); `kv_skew` bounds max / mean of `kv_lens`. Device int32 arrays; `cu` = 0, 1, ..., n.
pub struct MtpRows {
    pub n: usize,
    pub rows: *const i32,
    pub cu: *const i32,
    pub kv_lens: *const i32,
    pub kv_skew: i64,
    pub attn: Option<DecodeAttn>,
}
