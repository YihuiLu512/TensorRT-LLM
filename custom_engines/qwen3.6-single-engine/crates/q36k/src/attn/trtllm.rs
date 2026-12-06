// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions derived from FlashInfer 0.7.4 csrc/trtllm_fmha_kernel_launcher.cu (trtllm_paged_attention_launcher;
// https://github.com/flashinfer-ai/flashinfer, Apache-2.0): translated from C++ to Rust and modified.

//! FP8 decode / verify and prefill attention on the trtllm-gen FMHA cubins: [`decode`], [`decode_splits`],
//! [`prefill`], and the prefill tactic choice [`prefill_plan_make`] (trtllm-gen context / generation kernel or the
//! `kf` family's kernel). KV split: the generation kernel splits each (sequence, kv head) across CTAs; q36k chooses
//! the split through the runner's SM count (`mMultiProcessorCount`), from the decode policy ([`decode_splits`]) or the
//! prefill cost model of the vLLM recipe, both capped by the workspace's scratch and split-KV semaphores.
//!
//! Kernels: cubin `attn_fmha` (`csrc/attn/attn_fmha.cu`: cum_kv_lens_kernel) and the trtllm-gen FMHA cubins of
//! FlashInfer 0.7.4 (Apache-2.0) through the vendored runner `fmha`.

use std::ffi::c_int;

use super::{
    check_seq_dims, device_state, fmha, kf, scale_log2, scratch_bytes, PagedSeqs, PrefillPlan, PrefillTactic,
    COUNTER_SLOTS, CUM_KV_OFFSET, DECODE_MAX_Q_LEN, GROUP, HEAD_DIM, MAX_SEQS, NOT_INITIALIZED, NUM_KV_HEADS,
    NUM_Q_HEADS, SCRATCH_OFFSET,
};
use crate::common::{ensure, sm_count};
use crate::cubins::k::attn_fmha;
use crate::launch::{dim1, launch, LaunchConfig, Launches};
use crate::{div_up, DevPtr, Error, Result, Stream};

// ---- Public types ---------------------------------------------------------------------------------------------------

/// Arguments of [`decode`].
#[derive(Clone, Copy, Debug)]
pub struct DecodeArgs {
    pub out: DevPtr,
    pub q_fp8: DevPtr,
    pub kv_cache: DevPtr,
    pub num_pages: i64,
    pub seqs: PagedSeqs,
    pub num_seqs: i64,
    pub num_tokens: i64,
    pub max_q_len: i64,
    pub max_kv_len: i64,
    pub kv_skew: i64,
    pub softmax_scale: f32,
    pub workspace: DevPtr,
    pub workspace_bytes: usize,
}

/// Arguments of [`prefill`].
#[derive(Clone, Copy, Debug)]
pub struct PrefillArgs {
    pub out: DevPtr,
    pub q_fp8: DevPtr,
    pub kv_cache: DevPtr,
    pub num_pages: i64,
    pub seqs: PagedSeqs,
    pub num_seqs: i64,
    pub num_tokens: i64,
    pub max_q_len: i64,
    pub max_kv_len: i64,
    pub plan: Option<PrefillPlan>,
    pub softmax_scale: f32,
    pub workspace: DevPtr,
    pub workspace_bytes: usize,
}

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// A tactic of the trtllm-gen FMHA runner (the host-level kernel choice; the runner then selects the cubin
/// kernel from its metainfo table).
#[derive(Debug)]
pub(crate) struct FmhaTactic {
    /// Stable name (tests, Debug).
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    /// The prefill tactic it is ([`decode`] runs `Generation`).
    pub prefill: PrefillTactic,
    /// TllmGenFmhaRunnerParams::mKernelType, mTileScheduler.
    kernel_type: i32,
    tile_scheduler: i32,
    /// mMultiCtasKvMode: the KV of a (sequence, kv head) split across CTAs, merged through the workspace's semaphores
    /// and scratch, the split set by the runner's SM count. Otherwise (context kernel) the runner sees the device's
    /// SM count and reads cumulative KV lengths, computed into the workspace by cum_kv_lens_kernel.
    multi_ctas_kv: bool,
}

/// The trtllm-gen tactics of [`decode`] and [`prefill`] ([`PrefillTactic::Kf`] is the `kf` family).
pub(crate) const FMHA_TACTICS: &[FmhaTactic] = &[
    FmhaTactic {
        name: "context",
        prefill: PrefillTactic::Context,
        kernel_type: fmha::KERNEL_CONTEXT,
        tile_scheduler: fmha::SCHEDULER_PERSISTENT,
        multi_ctas_kv: false,
    },
    FmhaTactic {
        name: "generation",
        prefill: PrefillTactic::Generation,
        kernel_type: fmha::KERNEL_GENERATION,
        tile_scheduler: fmha::SCHEDULER_STATIC,
        multi_ctas_kv: true,
    },
];

/// The trtllm-gen tactic of `tactic` (Context or Generation).
fn fmha_tactic(tactic: PrefillTactic) -> &'static FmhaTactic {
    FMHA_TACTICS
        .iter()
        .find(|t| t.prefill == tactic)
        .expect("a trtllm-gen prefill tactic")
}

/// Split-KV scratch per CTA of a generation kernel: tileQ rows of partial O (<= fp32) + float2 stats.
const PARTIAL_BYTES_PER_ROW: usize = 4 * HEAD_DIM as usize + 8;
/// Decode: at most this many KV tokens per CTA (the SM107 default for trtllm-gen decode).
const DECODE_MAX_KV_PER_CTA: i64 = 16384;
/// Decode, bandwidth-bound batches: max(kv_len) / mean(kv_len) assumed when the caller passes no kv_skew.
const DECODE_MAX_OVER_MEAN_KV: i64 = 4;
const DECODE_MIN_SPLITS: i64 = 2;
/// Prefill on the generation kernel: relative cost of S splits (cost model, measured for this geometry).
const PREFILL_SPLIT_COST: [f64; 9] = [0.0, 1.0, 1.123, 1.151, 1.184, 1.235, 1.273, 1.315, 1.355];
const PREFILL_MAX_SPLITS: i64 = PREFILL_SPLIT_COST.len() as i64 - 1;
const PREFILL_MIN_KV_PER_SPLIT: i64 = 8192;
/// Rows (q tokens x heads of a kv head) of a prefill generation tile.
const GEN_ROWS_PER_CTA: i64 = 128;

/// Grouped generation tile (rows = q tokens x GROUP heads per kv head), as FlashInfer selects it.
fn gen_tile_q(max_q_len: i64) -> i64 {
    let rows = max_q_len * GROUP;
    let mut tile = 8;
    while tile < rows && tile < 128 {
        tile *= 2;
    }
    tile
}

/// KV split S (CTAs per (sequence, kv head)) of a decode launch (the latency and bandwidth policies, capped by the
/// scratch and the semaphores; S < 2 -> 1). The latency policy fills one wave (sms / grid splits): small batches use
/// every SM, each CTA reading the smallest KV share.
fn decode_splits_for(num_seqs: i64, max_q_len: i64, max_kv_len: i64, kv_skew: i64, sms: i32, scratch: usize) -> i64 {
    let sms = i64::from(sms);
    let tile = gen_tile_q(max_q_len);
    let bytes_per_cta = tile * PARTIAL_BYTES_PER_ROW as i64;
    let max_ctas = (scratch as i64 / bytes_per_cta).min(COUNTER_SLOTS);
    let grid = div_up(max_q_len * GROUP, tile) * NUM_KV_HEADS * num_seqs;
    let latency = div_up(max_kv_len, DECODE_MAX_KV_PER_CTA).max(sms / grid);
    let skew = kv_skew.max(DECODE_MAX_OVER_MEAN_KV);
    let bandwidth = div_up(skew * sms, grid).max(DECODE_MIN_SPLITS);
    let splits = latency.min(bandwidth).min(max_ctas / grid);
    if splits < 2 {
        1
    } else {
        splits
    }
}

/// The runner SM count that makes it split a decode launch [`decode_splits_for`] ways.
fn decode_sm_count(num_seqs: i64, max_q_len: i64, max_kv_len: i64, kv_skew: i64, sms: i32, scratch: usize) -> i32 {
    let grid = div_up(max_q_len * GROUP, gen_tile_q(max_q_len)) * NUM_KV_HEADS * num_seqs;
    (decode_splits_for(num_seqs, max_q_len, max_kv_len, kv_skew, sms, scratch) * grid) as i32
}

/// The trtllm-gen tactic of a prefill launch by the vLLM recipe's cost model (CentML vLLM d48687fdee,
/// v1/attention/backends/flashinfer.py trtllm_gen_prefill_sm_count) for these lengths (one entry per sequence, at
/// least one) with `scratch` bytes of split scratch on `sms` SMs, and the runner SM count of its KV split: the
/// generation kernel with that count, or the context kernel (count 0: the runner sees the device's).
fn select_prefill_fmha(q_lens: &[i32], kv_lens: &[i32], scratch: usize, sms: i32) -> (&'static FmhaTactic, i32) {
    let context = (fmha_tactic(PrefillTactic::Context), 0);
    let num_seqs = q_lens.len() as i64;
    let (ql, kl) = (q_lens, kv_lens);
    // One request must be prefix dominated (cached prefix >= 8x the chunk).
    if num_seqs == 1 && i64::from(kl[0] - ql[0]) < 8 * i64::from(ql[0]) {
        return context;
    }
    let sms = i64::from(sms);
    let tokens_per_cta = GEN_ROWS_PER_CTA / GROUP;
    let (mut sum_gen_tiles, mut max_gen_tiles, mut sum_ctx_tiles, mut max_kv) = (0i64, 0i64, 0i64, 0i64);
    let (mut gen_kv_w, mut ctx_kv_w) = (0.0f64, 0.0f64);
    for i in 0..num_seqs as usize {
        let gt = div_up(i64::from(ql[i]), tokens_per_cta);
        let ct = div_up(i64::from(ql[i]), GEN_ROWS_PER_CTA);
        sum_gen_tiles += gt;
        max_gen_tiles = max_gen_tiles.max(gt);
        sum_ctx_tiles += ct;
        gen_kv_w += gt as f64 * f64::from(kl[i]);
        ctx_kv_w += ct as f64 * f64::from(kl[i]);
        max_kv = max_kv.max(i64::from(kl[i]));
    }
    let gen_ctas = sum_gen_tiles * NUM_KV_HEADS;
    let (gen_kv, ctx_kv) = (gen_kv_w / sum_gen_tiles as f64, ctx_kv_w / sum_ctx_tiles as f64);
    let grid_ctas = max_gen_tiles * NUM_KV_HEADS * num_seqs;
    let bytes_per_cta = GEN_ROWS_PER_CTA * PARTIAL_BYTES_PER_ROW as i64;
    let max_ctas = (scratch as i64 / bytes_per_cta).min(COUNTER_SLOTS);
    let max_splits = PREFILL_MAX_SPLITS
        .min(1i64.max(max_kv / PREFILL_MIN_KV_PER_SPLIT))
        .min(max_ctas / grid_ctas);
    let mut best = (div_up(sum_ctx_tiles * NUM_Q_HEADS, sms) as f64 * ctx_kv).max(max_kv as f64);
    let mut best_splits = 0i64;
    for s in 1..=max_splits {
        let cost = PREFILL_SPLIT_COST[s as usize]
            * (div_up(s * gen_ctas, sms) as f64 * gen_kv / s as f64).max(max_kv as f64 / s as f64);
        if cost < best {
            best = cost;
            best_splits = s;
        }
    }
    if best_splits > 0 {
        (fmha_tactic(PrefillTactic::Generation), (best_splits * grid_ctas) as i32)
    } else {
        context
    }
}

/// Scratch bytes the trtllm-gen kernels need for decode launches with up to `max_seqs` sequences, q_len <=
/// `max_q_len`, kv_lens <= `max_kv_len` on `sms` SMs: room for the decode split policy without its scratch cap, and
/// for the device-SM-count split FlashInfer picks by itself (also used by short prefill launches on the generation
/// kernel).
pub(super) fn scratch_need(max_seqs: i64, max_q_len: i64, max_kv_len: i64, sms: i32) -> usize {
    let sms = i64::from(sms);
    let tile = gen_tile_q(max_q_len);
    let grid = div_up(max_q_len * GROUP, tile) * NUM_KV_HEADS * max_seqs;
    let splits = div_up(max_kv_len, DECODE_MAX_KV_PER_CTA).max(1);
    let ctas = (splits * grid).max(sms).min(COUNTER_SLOTS);
    let decode = ctas * tile * PARTIAL_BYTES_PER_ROW as i64;
    let prefill = sms * GEN_ROWS_PER_CTA * PARTIAL_BYTES_PER_ROW as i64;
    decode.max(prefill) as usize
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Decode / MTP verify: per sequence b, q_len_b = cu_seqlens_q[b+1] - cu_seqlens_q[b] in [1, max_q_len] query rows
/// attend causally to the sequence's kv_lens[b] cached tokens (row i of the sequence sees KV positions < kv_lens[b] -
/// q_len_b + 1 + i). out rows of the sequences are written. The trtllm-gen generation kernel (`generation` of
/// `FMHA_TACTICS`) with the KV split of [`decode_splits`]. Needs [`init`](super::init) on the current device.
/// - `max_kv_len`: host upper bound of kv_lens (graph buckets: the model max); with num_seqs, kv_skew and the SM count
///   it sets the KV split (CTAs per sequence and kv head).
/// - `kv_skew`: host upper bound of max(kv_lens) / mean(kv_lens) over the sequences, rounded up; 0 = unknown, assume
///   4 (agentic multi-turn decode batches measure ~3). A larger value splits long KV finer so that one sequence far
///   above the mean does not become the critical path. Graph replays keep the split of their capture: key graphs by
///   it.
/// - `softmax_scale`: softmax(softmax_scale q.k): [`SOFTMAX_SCALE`](super::SOFTMAX_SCALE) (a RubiKV recipe's
///   prescaled queries need the recipe's).
///
/// Performance: for batches of many long sequences the split assumes max/mean KV <= max(kv_skew, 4) and that
/// sequences are ordered by kv_lens, longest first (CTAs launch in batch order); any order, any lengths and any
/// kv_skew are correct.
///
/// # Shapes
/// - `out`: `[num_tokens, OUT_DIM]` bf16
/// - `q_fp8`: `[num_tokens, NUM_Q_HEADS, HEAD_DIM]` e4m3
/// - `kv_cache`: `[num_pages, PAGE_BYTES]` u8 (layout: area doc), `num_pages` in `1..=i32::MAX`
/// - `seqs`: [`PagedSeqs`]
/// - `num_seqs` in `0..=`[`MAX_SEQS`]; `num_tokens` in `0..=i32::MAX` (>= 1 when `num_seqs` >= 1); `max_q_len` in
///   `1..=min(num_tokens,`[`DECODE_MAX_Q_LEN`]`)`; `max_kv_len` in `max_q_len..=i32::MAX`
/// - `kv_skew` >= 0; `softmax_scale` > 0
/// - `workspace`: `[workspace_bytes]` u8, 256-byte aligned, an attention workspace
///   ([`workspace_init`](super::workspace_init)), `workspace_bytes` >= 4 MiB
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn decode(args: &DecodeArgs, stream: Stream) -> Result<()> {
    const OP: &str = "attn::decode";
    let a = args;
    check_seq_dims(
        OP,
        a.num_seqs,
        a.num_tokens,
        a.max_q_len,
        i64::from(i32::MAX),
        DECODE_MAX_Q_LEN,
    )?;
    check_dims(OP, a.num_pages, a.max_kv_len, a.softmax_scale)?;
    ensure!(a.kv_skew >= 0, Error::invalid_arg(OP, "kv_skew >= 0"));
    if a.num_seqs == 0 {
        return Ok(());
    }
    check_arrays(
        OP,
        a.out,
        a.q_fp8,
        a.kv_cache,
        &a.seqs,
        a.num_tokens,
        a.max_q_len,
        a.max_kv_len,
        a.workspace,
        a.workspace_bytes,
    )?;
    let state = device_state().ok_or_else(|| Error::invalid_arg(OP, NOT_INITIALIZED))?;
    let tactic = fmha_tactic(PrefillTactic::Generation);
    let sms = decode_sm_count(
        a.num_seqs,
        a.max_q_len,
        a.max_kv_len,
        a.kv_skew,
        state.sm_count,
        scratch_bytes(a.workspace_bytes),
    );
    let p = runner_params(
        tactic,
        a.out,
        a.q_fp8,
        a.kv_cache,
        a.num_pages,
        &a.seqs,
        a.num_seqs,
        a.num_tokens,
        a.max_q_len,
        a.max_kv_len,
        a.softmax_scale,
        sms,
        a.workspace,
        stream,
    );
    state.runner.run(&p).map_err(|e| e.into_error(OP))
}

/// The KV split (CTAs per sequence and kv head; 1 = unsplit) [`decode`] requests for these arguments on the current
/// device. The runner launches fewer when FlashInfer's rules cut it: at most one split per two KV steps of the
/// kernel (ceil(max_kv_len / 512) for the SwapsAb tiles), and more than 16 splits become 16 (CGA reduction) for
/// max_q_len 1 and max_kv_len <= 65536. Host only. Needs [`init`](super::init) on the current device.
///
/// # Shapes
/// - `num_seqs` >= 1; `max_q_len` in `1..=`[`DECODE_MAX_Q_LEN`]; `max_kv_len` >= 1; `kv_skew` >= 0; `workspace_bytes`
///   as [`decode`]'s
pub fn decode_splits(
    num_seqs: i64,
    max_q_len: i64,
    max_kv_len: i64,
    kv_skew: i64,
    workspace_bytes: usize,
) -> Result<i64> {
    const OP: &str = "attn::decode_splits";
    ensure!(
        num_seqs > 0 && (1..=DECODE_MAX_Q_LEN).contains(&max_q_len) && max_kv_len >= 1 && kv_skew >= 0,
        Error::invalid_arg(
            OP,
            format!("num_seqs >= 1, max_q_len in 1..={DECODE_MAX_Q_LEN}, max_kv_len >= 1, kv_skew >= 0")
        )
    );
    let state = device_state().ok_or_else(|| Error::invalid_arg(OP, NOT_INITIALIZED))?;
    Ok(decode_splits_for(
        num_seqs,
        max_q_len,
        max_kv_len,
        kv_skew,
        state.sm_count,
        scratch_bytes(workspace_bytes),
    ))
}

/// Chooses the prefill tactic from host-side lengths of the launch's sequences (`q_lens` = new tokens, `kv_lens` = KV
/// length after the step, one entry per sequence). Host only (no GPU work, no allocation).
/// - [`PrefillTactic::Kf`] when `host_staging` is given, the library was built with it, `page_table_stride` equals
///   its compiled stride (2057), the device has enough SMs, every kv_len >= 4096 (the recipe's gate) and its
///   partials fit the workspace; on GB300 (`BUNDLE_SM` 103) only where the cost model below picks the generation
///   kernel. The work list is written to `host_staging` and must be uploaded with
///   [`prefill_plan_upload`](super::prefill_plan_upload) before the launches; it is only valid for exactly these
///   lengths (the KF kernel reads lengths from the work list, not from kv_lens).
/// - Otherwise [`PrefillTactic::Generation`] or [`PrefillTactic::Context`] by the vLLM recipe's cost model (CentML
///   vLLM d48687fdee, v1/attention/backends/flashinfer.py trtllm_gen_prefill_sm_count).
///
/// No sequences: the context kernel.
///
/// # Shapes
/// - `host_staging`: `[prefill_plan_host_bytes() / 4]` i32 or longer (pinned host memory)
/// - `q_lens`, `kv_lens`: `[num_seqs]` i32 (host), num_seqs in `0..=`[`MAX_SEQS`], `1 <= q_lens[b] <= kv_lens[b]`
/// - `first_row` >= 0; `page_table_stride`, `workspace_bytes`: those of the [`prefill`] launches
pub fn prefill_plan_make(
    host_staging: Option<&mut [i32]>,
    q_lens: &[i32],
    kv_lens: &[i32],
    first_row: i64,
    page_table_stride: i64,
    workspace_bytes: usize,
) -> Result<PrefillPlan> {
    const OP: &str = "attn::prefill_plan_make";
    ensure!(
        q_lens.len() == kv_lens.len(),
        Error::invalid_arg(OP, "q_lens and kv_lens of the same length")
    );
    if q_lens.is_empty() {
        return Ok(PrefillPlan::default());
    }
    let num_seqs = q_lens.len() as i64;
    ensure!(
        num_seqs <= MAX_SEQS
            && first_row >= 0
            && host_staging.as_ref().is_none_or(|h| h.len() * 4 >= kf::STAGING_BYTES),
        Error::invalid_arg(
            OP,
            format!("at most {MAX_SEQS} sequences, first_row >= 0, host_staging of prefill_plan_host_bytes()")
        )
    );
    ensure!(
        q_lens.iter().zip(kv_lens).all(|(&q, &kv)| q >= 1 && kv >= q),
        Error::invalid_arg(OP, "1 <= q_lens[b] <= kv_lens[b]")
    );
    let plan = PrefillPlan {
        first_row,
        num_seqs,
        ..PrefillPlan::default()
    };
    let scratch = scratch_bytes(workspace_bytes);
    let kf_set = || kf::usable(device_state().as_deref());
    if crate::BUNDLE_SM == 103 {
        // GB300: KF only replaces the generation kernel (short chunks on long cached prefixes, as in agentic mixed
        // steps, where KF measured 1.1-1.5x faster). Where the cost model picks the context kernel (long chunks), KF
        // was slower on most launches (0.76-0.97x with several requests or a prefix >= 32K tokens).
        let fmha = select_prefill_fmha(q_lens, kv_lens, scratch, sm_count().map_err(|r| Error::cuda(OP, r))?);
        if fmha.0.multi_ctas_kv {
            if let Some(kf_plan) =
                kf::select_prefill_kf(kf_set, host_staging, q_lens, kv_lens, page_table_stride, scratch, plan)
            {
                return Ok(kf_plan);
            }
        }
        return Ok(with_fmha(plan, fmha));
    }
    if let Some(kf_plan) =
        kf::select_prefill_kf(kf_set, host_staging, q_lens, kv_lens, page_table_stride, scratch, plan)
    {
        return Ok(kf_plan);
    }
    let fmha = select_prefill_fmha(q_lens, kv_lens, scratch, sm_count().map_err(|r| Error::cuda(OP, r))?);
    Ok(with_fmha(plan, fmha))
}

/// `plan` with the trtllm-gen tactic and runner SM count [`select_prefill_fmha`] chose.
fn with_fmha(mut plan: PrefillPlan, (tactic, sm_count): (&'static FmhaTactic, i32)) -> PrefillPlan {
    plan.tactic = tactic.prefill;
    plan.sm_count = sm_count;
    plan
}

/// Prefill / chunked prefill: sequences with q_len_b >= 1 new tokens on top of kv_lens[b] - q_len_b cached tokens,
/// causal. Arguments as [`decode`] (`softmax_scale` too); `max_q_len` / `max_kv_len` are host upper bounds of the
/// launch's q_len_b / kv_lens. `plan` None = context kernel (graph capturable with any lengths); a KF plan needs its
/// uploaded work list ([`prefill_plan_upload`](super::prefill_plan_upload)) and is not meant for graph replay with
/// new lengths. Needs [`init`](super::init) on the current device.
///
/// # Shapes
/// - `out`, `q_fp8`, `kv_cache`, `num_pages`, `seqs`, `num_seqs`, `num_tokens`, `max_kv_len`, `softmax_scale`,
///   `workspace`: as [`decode`]
/// - `max_q_len` in `1..=min(num_tokens, i32::MAX)`
/// - `plan`: from [`prefill_plan_make`] for these sequences (KF: `page_table_stride` the compiled stride)
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn prefill(args: &PrefillArgs, stream: Stream) -> Result<()> {
    const OP: &str = "attn::prefill";
    let a = args;
    check_seq_dims(
        OP,
        a.num_seqs,
        a.num_tokens,
        a.max_q_len,
        i64::from(i32::MAX),
        i64::from(i32::MAX),
    )?;
    check_dims(OP, a.num_pages, a.max_kv_len, a.softmax_scale)?;
    if a.num_seqs == 0 {
        return Ok(());
    }
    check_arrays(
        OP,
        a.out,
        a.q_fp8,
        a.kv_cache,
        &a.seqs,
        a.num_tokens,
        a.max_q_len,
        a.max_kv_len,
        a.workspace,
        a.workspace_bytes,
    )?;
    let state = device_state().ok_or_else(|| Error::invalid_arg(OP, NOT_INITIALIZED))?;
    let tactic = a.plan.map_or(PrefillTactic::Context, |p| p.tactic);
    if let (PrefillTactic::Kf, Some(plan)) = (tactic, &a.plan) {
        let set = kf::usable(Some(&state))
            .ok_or_else(|| Error::unsupported(OP, "KF prefill tactics not usable on this device"))?;
        kf::check_plan(OP, set, a, plan)?;
        return kf::launch(OP, set, a, plan, stream);
    }
    let tactic = fmha_tactic(tactic);
    let sms = if tactic.multi_ctas_kv {
        let sms = a.plan.map_or(0, |p| p.sm_count);
        ensure!(sms > 0, Error::invalid_arg(OP, "a generation plan has sm_count > 0"));
        sms
    } else {
        state.sm_count
    };
    let p = runner_params(
        tactic,
        a.out,
        a.q_fp8,
        a.kv_cache,
        a.num_pages,
        &a.seqs,
        a.num_seqs,
        a.num_tokens,
        a.max_q_len,
        a.max_kv_len,
        a.softmax_scale,
        sms,
        a.workspace,
        stream,
    );
    let mut launches = Launches::default();
    if !tactic.multi_ctas_kv {
        // No PDL: cum_kv_lens_kernel does not wait on griddepcontrol.
        let cfg = LaunchConfig::plain(dim1(1), dim1(1024), 0, stream);
        let (kv_lens, cum, num_seqs) = (a.seqs.kv_lens, a.workspace.add(CUM_KV_OFFSET), a.num_seqs as c_int);
        launches.add(launch!(attn_fmha::CUM_KV_LENS_KERNEL, &cfg; kv_lens, cum, num_seqs));
    }
    // The runner's own failures (a CUDA error carries its CUresult); cudaPeekAtLastError after it also reports a
    // failed cum_kv_lens launch.
    state.runner.run(&p).map_err(|e| e.into_error(OP))?;
    launches.result(OP)
}

/// The dimension checks of [`decode`] and [`prefill`] beyond [`check_seq_dims`](super::check_seq_dims).
fn check_dims(op: &'static str, num_pages: i64, max_kv_len: i64, softmax_scale: f32) -> Result<()> {
    ensure!(
        (1..=i64::from(i32::MAX)).contains(&num_pages) && max_kv_len <= i64::from(i32::MAX) && softmax_scale > 0.0,
        Error::invalid_arg(
            op,
            "num_pages in 1..=i32::MAX, max_kv_len <= i32::MAX, softmax_scale > 0"
        )
    );
    Ok(())
}

/// The pointer and workspace checks of [`decode`] and [`prefill`] (a launch with sequences).
#[allow(clippy::too_many_arguments)]
fn check_arrays(
    op: &'static str,
    out: DevPtr,
    q_fp8: DevPtr,
    kv_cache: DevPtr,
    seqs: &PagedSeqs,
    num_tokens: i64,
    max_q_len: i64,
    max_kv_len: i64,
    workspace: DevPtr,
    workspace_bytes: usize,
) -> Result<()> {
    seqs.check(op)?;
    ensure!(
        !out.is_null()
            && !q_fp8.is_null()
            && !kv_cache.is_null()
            && num_tokens >= 1
            && max_q_len <= num_tokens
            && max_kv_len >= max_q_len
            && workspace.is_aligned(256),
        Error::invalid_arg(
            op,
            "out, q_fp8 and kv_cache non-null, num_tokens >= 1, max_q_len <= num_tokens, max_kv_len >= max_q_len, \
             workspace 256-byte aligned"
        )
    );
    ensure!(
        !workspace.is_null() && workspace_bytes >= SCRATCH_OFFSET,
        Error::workspace(op, format!("an attention workspace of at least {SCRATCH_OFFSET} bytes"))
    );
    Ok(())
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// The runner parameters of one launch of `tactic` over `kv_cache` / `seqs`: `sms` = the SM count the runner sees
/// (with `multi_ctas_kv`: the KV split; `workspace` then holds its semaphores and scratch, otherwise the cumulative KV
/// lengths).
#[allow(clippy::too_many_arguments)]
fn runner_params(
    tactic: &FmhaTactic,
    out: DevPtr,
    q_fp8: DevPtr,
    kv_cache: DevPtr,
    num_pages: i64,
    seqs: &PagedSeqs,
    num_seqs: i64,
    num_tokens: i64,
    max_q_len: i64,
    max_kv_len: i64,
    softmax_scale: f32,
    sms: i32,
    workspace: DevPtr,
    stream: Stream,
) -> fmha::RunnerParams {
    let (counter, scratch, cum_kv) = if tactic.multi_ctas_kv {
        (
            workspace.as_ptr(),
            workspace.add(SCRATCH_OFFSET).as_ptr(),
            std::ptr::null(),
        )
    } else {
        (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            workspace.add(CUM_KV_OFFSET).as_ptr::<i32>().cast_const(),
        )
    };
    fmha::RunnerParams {
        kernel_type: tactic.kernel_type,
        tile_scheduler: tactic.tile_scheduler,
        multi_ctas_kv_mode: tactic.multi_ctas_kv,
        q: q_fp8.as_ptr(),
        // K|V packed per token: K at byte 0, V at byte HEAD_DIM of each 2 * HEAD_DIM-byte token row.
        k: kv_cache.as_ptr(),
        v: kv_cache.add(HEAD_DIM as usize).as_ptr(),
        o: out.as_ptr(),
        page_idx: seqs.page_table.as_ptr(),
        seq_lens_kv: seqs.kv_lens.as_ptr(),
        cum_seq_lens_q: seqs.cu_seqlens_q.as_ptr(),
        cum_seq_lens_kv: cum_kv,
        multi_ctas_kv_counter: counter,
        multi_ctas_kv_scratch: scratch,
        batch_size: num_seqs as i32,
        max_seq_len_q: max_q_len as i32,
        max_seq_len_kv: max_kv_len as i32,
        max_num_pages_per_seq_kv: seqs.page_table_stride as i32,
        num_pages_in_mem_pool: num_pages as i32,
        sum_of_seq_lens_q: num_tokens as i32,
        multi_processor_count: sms,
        scale_softmax_log2: scale_log2(softmax_scale),
        stream: stream.as_raw(),
        enable_pdl: crate::pdl_enabled(),
    }
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmha_tactics_names_unique() {
        for (i, t) in FMHA_TACTICS.iter().enumerate() {
            assert!(
                FMHA_TACTICS[..i]
                    .iter()
                    .all(|u| u.name != t.name && u.prefill != t.prefill),
                "{}",
                t.name
            );
        }
    }

    #[test]
    fn fmha_tactics_covers_domain() {
        // Every trtllm-gen prefill tactic has a trtllm-gen tactic; KF is the kf family's.
        assert_eq!(fmha_tactic(PrefillTactic::Context).name, "context");
        assert_eq!(fmha_tactic(PrefillTactic::Generation).name, "generation");
        assert!(!FMHA_TACTICS.iter().any(|t| t.prefill == PrefillTactic::Kf));
    }

    #[test]
    fn fmha_tactics_boundaries() {
        let big = usize::MAX / 2;
        // One request without a dominating prefix: context.
        let (t, sm) = select_prefill_fmha(&[4096], &[8192], big, 148);
        assert_eq!((t.name, sm), ("context", 0));
        // Short chunks on long prefixes: generation, with a split.
        let (t, sm) = select_prefill_fmha(&[64; 4], &[65536; 4], big, 148);
        assert_eq!(t.name, "generation");
        assert!(sm > 0 && sm % (4 * NUM_KV_HEADS as i32) == 0);
        // No scratch for a split: context.
        assert_eq!(select_prefill_fmha(&[64; 4], &[65536; 4], 0, 148).0.name, "context");
    }

    #[test]
    fn fmha_tactics_reachable() {
        let big = usize::MAX / 2;
        let picks = [
            select_prefill_fmha(&[4096], &[8192], big, 148).0,
            select_prefill_fmha(&[64; 4], &[65536; 4], big, 148).0,
        ];
        for t in FMHA_TACTICS {
            assert!(picks.iter().any(|p| p.name == t.name), "{}", t.name);
        }
    }

    #[test]
    fn gen_tile_q_is_the_grouped_power_of_two() {
        assert_eq!(gen_tile_q(1), 8);
        assert_eq!(gen_tile_q(2), 16);
        assert_eq!(gen_tile_q(3), 32);
        assert_eq!(gen_tile_q(DECODE_MAX_Q_LEN), 128);
    }

    #[test]
    fn decode_split_policy() {
        let big = usize::MAX / 2;
        // One short sequence fills the SMs (latency policy): 148 SMs / 2 CTAs per split.
        assert_eq!(decode_splits_for(1, 1, 1000, 0, 148, big), 74);
        // Many sequences: the bandwidth policy (skew 4 x SMs over the grid), at least 2.
        assert_eq!(decode_splits_for(512, 1, 1000, 0, 148, big), 1);
        assert_eq!(decode_splits_for(512, 1, 100_000, 0, 148, big), 2);
        // Capped by the scratch: no room for two CTAs per (sequence, kv head) -> unsplit.
        let per_cta = gen_tile_q(1) as usize * PARTIAL_BYTES_PER_ROW;
        assert_eq!(decode_splits_for(1, 1, 1000, 0, 148, 3 * per_cta), 1);
        assert_eq!(decode_splits_for(1, 1, 1000, 0, 148, 4 * per_cta), 2);
        // Capped by the semaphores.
        let s = decode_splits_for(MAX_SEQS, 1, 1 << 30, 1 << 20, 1 << 20, big);
        assert!(s * MAX_SEQS * NUM_KV_HEADS <= COUNTER_SLOTS);
        assert_eq!(decode_sm_count(1, 1, 1000, 0, 148, big), 148);
    }
}
