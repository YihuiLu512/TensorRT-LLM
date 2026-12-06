// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Long-KV prefill on the Kernel Factory CuTe DSL kernel ([`PrefillTactic::Kf`]): its work list (planned by
//! [`planner`] when [`prefill_plan_make`](super::prefill_plan_make) selects it), the work list's upload
//! ([`prefill_plan_upload`]) and the launch from [`prefill`](super::prefill).
//!
//! Kernels: CuTe DSL kernel set `kf` (`crate::cute::kf`; `python/cutedsl/attn/kf_prefill/kernel.py`).

mod planner;

use super::{
    scale_log2, DeviceState, PrefillArgs, PrefillPlan, PrefillTactic, COUNTER_SLOTS, HEAD_DIM, KF_PLAN_OFFSET,
    NUM_Q_HEADS, SCRATCH_OFFSET,
};
use crate::common::{context, cuda, ensure};
use crate::cute::kf::{self, KfArgs};
use crate::cute::KfSet;
use crate::ffi::*;
use crate::{DevPtr, Error, Result, Stream};

// ---- Kernel parameters ----------------------------------------------------------------------------------------------
// The work list, in the workspace at KF_PLAN_OFFSET and in the same layout in its host staging buffer: work rows
// [MAX_WORK_ROWS][WORK_ROW_FIELDS] i32 | CTA bins [MAX_CTA_BINS] i32 | merge rows [MAX_MERGE_ROWS][MERGE_ROW_FIELDS]
// i32 | merge bins [MAX_MERGE_BINS] i32. The partials go in the scratch: f32 O [num_slots][HEAD_DIM][slot_rows], then
// f32 row max / sum [num_slots][2][slot_rows].

/// Most work rows (device: `kKfCapWork`).
pub(crate) const MAX_WORK_ROWS: usize = 32768;
/// Most CTA bin offsets (device: `kKfCapBins`).
pub(crate) const MAX_CTA_BINS: usize = 1024;
/// Most merge-task rows (device: `kKfCapMrg`).
pub(crate) const MAX_MERGE_ROWS: usize = 32768;
/// Most merge bin offsets (device: `kKfCapMbin`).
pub(crate) const MAX_MERGE_BINS: usize = 1024;
/// i32 fields of a work row (one KV piece of one (query tile, kv head) item): first token row, rows, kv head,
/// sequence, first KV token, KV pages, KV tokens before the first row, partial slot (-1 unsplit), first slot of its
/// group, pieces of its group, group (-1 unsplit), residual-P mask (device: `kKfPlanF`).
pub(crate) const WORK_ROW_FIELDS: usize = 12;
/// i32 fields of a merge-task row: first token row, rows, kv head, first slot, slots, group, first merge band, merge
/// tasks of the group (device: `kKfMrgF`).
pub(crate) const MERGE_ROW_FIELDS: usize = 8;
const I32_BYTES: usize = 4;
const F32_BYTES: usize = 4;
/// Offsets of the work list's arrays (device: `kKfBinsOffset`, `kKfMrgOffset`, `kKfMbinOffset`).
pub(crate) const CTA_BINS_OFFSET: usize = MAX_WORK_ROWS * WORK_ROW_FIELDS * I32_BYTES;
pub(crate) const MERGE_ROWS_OFFSET: usize = CTA_BINS_OFFSET + MAX_CTA_BINS * I32_BYTES;
pub(crate) const MERGE_BINS_OFFSET: usize = MERGE_ROWS_OFFSET + MAX_MERGE_ROWS * MERGE_ROW_FIELDS * I32_BYTES;
/// Bytes of the work list and of its host staging buffer (device: `kKfStagingBytes`).
pub(crate) const STAGING_BYTES: usize = MERGE_BINS_OFFSET + MAX_MERGE_BINS * I32_BYTES;
/// Split-KV counter slots of a plan: GROUP_COUNTER_SLOTS per split group (arrivals, departures) plus
/// EXTRA_COUNTER_SLOTS.
const GROUP_COUNTER_SLOTS: i64 = 4;
const EXTRA_COUNTER_SLOTS: i64 = 4;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// The KF tactics are selected only when every sequence has at least this much KV (the recipe's gate).
const PREFILL_KF_MIN_KV_LEN: i64 = 4096;

/// The device's KF set when the KF tactics are usable on the device of `state` (built with them, enough SMs for the
/// compiled grid).
pub(super) fn usable(state: Option<&DeviceState>) -> Option<&'static KfSet> {
    kf::set().filter(|set| state.is_some_and(|s| s.sm_count >= set.sms))
}

/// `plan` with a KF tactic and the work list of these lengths written into `host_staging`, or None: no staging, KF
/// not usable (`set`, asked only with staging), another page-table stride than the compiled one, a sequence below
/// [`PREFILL_KF_MIN_KV_LEN`], or a plan whose partials or counters do not fit.
pub(super) fn select_prefill_kf(
    set: impl FnOnce() -> Option<&'static KfSet>,
    host_staging: Option<&mut [i32]>,
    q_lens: &[i32],
    kv_lens: &[i32],
    page_table_stride: i64,
    scratch_bytes: usize,
    plan: PrefillPlan,
) -> Option<PrefillPlan> {
    let staging = host_staging?;
    let set = set().filter(|set| page_table_stride == set.page_table_stride)?;
    if kv_lens.iter().any(|&l| i64::from(l) < PREFILL_KF_MIN_KV_LEN) {
        return None;
    }
    let (work_rows, rest) = staging.split_at_mut(CTA_BINS_OFFSET / I32_BYTES);
    let (cta_bins, rest) = rest.split_at_mut((MERGE_ROWS_OFFSET - CTA_BINS_OFFSET) / I32_BYTES);
    let (merge_rows, rest) = rest.split_at_mut((MERGE_BINS_OFFSET - MERGE_ROWS_OFFSET) / I32_BYTES);
    let merge_bins = &mut rest[..MAX_MERGE_BINS];
    let p = planner::plan(work_rows, cta_bins, merge_rows, merge_bins, q_lens, kv_lens, set.sms).ok()?;
    if p.num_work_rows == 0
        || p.num_slots > set.max_slots
        || GROUP_COUNTER_SLOTS * p.num_groups.max(1) + EXTRA_COUNTER_SLOTS > COUNTER_SLOTS
        || partial_bytes(p.num_slots, set.slot_rows) > scratch_bytes
        || !kf::has_tactic(p.tactic)
    {
        return None;
    }
    Some(PrefillPlan {
        tactic: PrefillTactic::Kf,
        kf_tactic: p.tactic,
        kf_num_work_rows: p.num_work_rows as i32,
        kf_num_cta_bins: p.num_cta_bins as i32,
        kf_num_merge_rows: p.num_merge_rows as i32,
        kf_num_merge_bins: p.num_merge_bins as i32,
        kf_num_slots: p.num_slots.max(1) as i32,
        ..plan
    })
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Bytes of the partials of `num_slots` split slots of `slot_rows` rows.
fn partial_bytes(num_slots: i64, slot_rows: i64) -> usize {
    (num_slots as usize)
        .wrapping_mul(slot_rows as usize)
        .wrapping_mul((HEAD_DIM + 2) as usize * F32_BYTES)
}

/// Scratch bytes of the largest partials any plan may use (0 without KF tactics).
pub(super) fn scratch_need() -> usize {
    kf::set().map_or(0, |set| partial_bytes(set.max_slots, set.slot_rows))
}

/// Bytes of the host staging buffer of a KF work list, for the shapes of [`prefill_plan_make`](super::prefill_plan_make)
/// (allocate pinned, reuse across steps).
pub fn prefill_plan_host_bytes() -> usize {
    STAGING_BYTES
}

/// Copies a KF work list from `host_staging` into the workspace (async H2D on `stream`; keep the staging buffer
/// unchanged until the copy has executed). No-op for other tactics. Once per step: all layers with the same lengths
/// (target layers and the MTP layer) reuse it.
///
/// # Shapes
/// - `host_staging`: `[prefill_plan_host_bytes() / 4]` i32 or longer (host), as
///   [`prefill_plan_make`](super::prefill_plan_make) wrote it for `plan`
/// - `workspace`: `[workspace_bytes]` u8, an attention workspace, `workspace_bytes` >= 4 MiB
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
/// For a KF plan: `plan` as [`prefill_plan_make`](super::prefill_plan_make) wrote it into `host_staging` (its
/// work-list sizes are not checked against the buffer).
/// `host_staging` unchanged and alive until the copy has executed.
pub unsafe fn prefill_plan_upload(
    plan: &PrefillPlan,
    host_staging: Option<&[i32]>,
    workspace: DevPtr,
    workspace_bytes: usize,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "attn::prefill_plan_upload";
    if plan.tactic != PrefillTactic::Kf {
        return Ok(());
    }
    let Some(staging) = host_staging.filter(|h| h.len() * I32_BYTES >= STAGING_BYTES) else {
        return Err(Error::invalid_arg(
            OP,
            "a KF plan needs host_staging of prefill_plan_host_bytes()",
        ));
    };
    ensure!(
        !workspace.is_null() && workspace_bytes >= SCRATCH_OFFSET,
        Error::workspace(OP, format!("an attention workspace of at least {SCRATCH_OFFSET} bytes"))
    );
    context(OP)?;
    let src = staging.as_ptr().cast::<u8>();
    let dst = workspace.add(KF_PLAN_OFFSET);
    let parts = [
        (
            0usize,
            (plan.kf_num_work_rows as usize).wrapping_mul(WORK_ROW_FIELDS * I32_BYTES),
        ),
        (CTA_BINS_OFFSET, (plan.kf_num_cta_bins as usize).wrapping_mul(I32_BYTES)),
        (
            MERGE_ROWS_OFFSET,
            (plan.kf_num_merge_rows as usize).wrapping_mul(MERGE_ROW_FIELDS * I32_BYTES),
        ),
        (
            MERGE_BINS_OFFSET,
            (plan.kf_num_merge_bins as usize).wrapping_mul(I32_BYTES),
        ),
    ];
    for (offset, bytes) in parts {
        // cudaMemcpyAsync(H2D) of 0 bytes is a no-op success; the driver call is only made for a copy.
        if bytes == 0 {
            continue;
        }
        cuda(
            OP,
            cuMemcpyHtoDAsync(
                dst.add(offset).addr(),
                src.wrapping_add(offset).cast(),
                bytes,
                stream.as_raw(),
            ),
        )?;
    }
    Ok(())
}

/// [`prefill`](super::prefill)'s checks of a KF plan: made for the compiled page-table stride, these sequences and
/// rows, with its partials in the workspace.
pub(super) fn check_plan(op: &'static str, set: &KfSet, a: &PrefillArgs, plan: &PrefillPlan) -> Result<()> {
    ensure!(
        a.seqs.page_table_stride == set.page_table_stride
            && plan.num_seqs == a.num_seqs
            && plan.first_row < a.num_tokens
            && partial_bytes(i64::from(plan.kf_num_slots), set.slot_rows) <= super::scratch_bytes(a.workspace_bytes),
        Error::invalid_arg(
            op,
            "a KF plan needs page_table_stride = the compiled stride, the plan's num_seqs, first_row < num_tokens \
             and its partials in the workspace"
        )
    );
    Ok(())
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// Launches the KF tactic of `plan` over the prefill arguments `a` (checked by [`prefill`](super::prefill) and
/// [`check_plan`]).
///
/// # Safety
/// As [`prefill`](super::prefill): every device array is valid for its shapes in the current context, and `stream` is
/// a valid stream of that context.
/// The work list of `plan` was uploaded into `a.workspace` ([`prefill_plan_upload`]).
pub(super) unsafe fn launch(
    op: &'static str,
    set: &KfSet,
    a: &PrefillArgs,
    plan: &PrefillPlan,
    stream: Stream,
) -> Result<()> {
    let ws = a.workspace;
    let scratch = ws.add(SCRATCH_OFFSET);
    let row = (plan.first_row * NUM_Q_HEADS * HEAD_DIM) as usize;
    let args = KfArgs {
        q: a.q_fp8.add(row),
        kv_cache: a.kv_cache,
        page_table: a.seqs.page_table,
        // bf16: 2 bytes per element
        out: a.out.add(row.wrapping_mul(2)),
        work_rows: ws.add(KF_PLAN_OFFSET),
        cta_bins: ws.add(KF_PLAN_OFFSET + CTA_BINS_OFFSET),
        merge_rows: ws.add(KF_PLAN_OFFSET + MERGE_ROWS_OFFSET),
        merge_bins: ws.add(KF_PLAN_OFFSET + MERGE_BINS_OFFSET),
        partial_o: scratch,
        partial_ml: scratch
            .add((plan.kf_num_slots as usize).wrapping_mul(HEAD_DIM as usize * set.slot_rows as usize * F32_BYTES)),
        num_tokens: a.num_tokens - plan.first_row,
        num_pages: a.num_pages,
        num_seqs: a.num_seqs,
        num_work_rows: i64::from(plan.kf_num_work_rows),
        num_slots: i64::from(plan.kf_num_slots),
        num_merge_rows: i64::from(plan.kf_num_merge_rows),
        counters: ws,
        scale_log2: scale_log2(a.softmax_scale),
        out_scale: 1.0,
    };
    kf::launch(op, plan.kf_tactic, &args, stream)
}
