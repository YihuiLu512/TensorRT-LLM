// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine glue: the small metadata transforms the executor needs on the device so a whole decode step (target
//! forward, verification, MTP draft loop) runs without host round trips and can be captured in one CUDA graph; NVTX
//! ranges.
//!
//! Kernels:
//! - family `engine.rs`: cubin `engine` (`csrc/common/engine.cu`): [`mtp_meta`], [`fill_drafts`], [`store_drafts`]
//! - family `engine.rs`: `crates/q36k/nvtx.c` (no cubin; the NVTX v3 header-only C API): [`nvtx_push`], [`nvtx_pop`]
//!
//! Layouts: the device-resident MTP drafts (the host never sees them) are `slot_drafts` i32
//! `[num_slots, ld_slot_drafts]`, `ld_slot_drafts` = the engine's most drafts per step; a step stores
//! `num_drafts <= ld_slot_drafts` of a slot's drafts and verifies `q_len - 1 <= ld_slot_drafts` of them, a prefix of
//! the row. All metadata arrays are i32.
//!
//! Signatures: `num_decodes`, `q_len`, `num_prefills`, `num_steps`; `num_seqs`, `num_drafts`.
//!
//! Graph capture: Every operation is CUDA-graph capturable; none allocates or synchronizes (the NVTX ranges are host
//! only).

use std::ffi::{c_char, CStr};

use crate::common::{cuda, ensure};
use crate::cubins::k::engine;
use crate::launch::{dim1, launch, LaunchConfig};
use crate::{div_up, DevPtr, Error, Result, Stream};

// ---- Public types ---------------------------------------------------------------------------------------------------

/// Arguments of [`mtp_meta`].
#[derive(Clone, Copy, Debug)]
pub struct MtpMetaArgs {
    pub ids: DevPtr,
    pub last_rows: DevPtr,
    pub step_pos: DevPtr,
    pub step_kv: DevPtr,
    pub step_kv_win: Option<DevPtr>,
    pub ld_step: i64,
    pub out_tokens: DevPtr,
    pub ld_out_tokens: i64,
    pub num_out: DevPtr,
    pub prefill_tokens: DevPtr,
    pub pos0: DevPtr,
    pub prefill_rows: DevPtr,
    pub kv_off: Option<DevPtr>,
    pub num_decodes: i64,
    pub q_len: i64,
    pub num_prefills: i64,
    pub num_steps: i64,
}

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// mtp_meta_kernel threads (host only: the kernel indexes by blockDim).
const MTP_META_THREADS: u32 = 128;
/// fill_drafts_kernel threads (host only: the kernel indexes by blockDim).
const FILL_DRAFTS_THREADS: u32 = 256;
/// store_drafts_kernel threads (host only: the kernel indexes by blockDim).
const STORE_DRAFTS_THREADS: u32 = 256;

// ---- Operations -----------------------------------------------------------------------------------------------------

/// MTP metadata that depends on the sampler output of the same step.
///
/// Decode sequence b < num_decodes owns the MTP rows `b*q_len .. b*q_len + q_len` at positions `pos0[b] + j` (the
/// target verify rows):
/// - `ids[b*q_len + j]` = `out_tokens[b*ld_out_tokens + min(j, n_b - 1)]`, n_b = `num_out[b]` (committed tokens,
///   >= 1) (rows j >= n_b only write KV that is overwritten before it is read)
/// - `last_rows[b]` = b*q_len + n_b - 1 (the row whose MTP output gives draft 1)
/// - `step_pos[i*ld_step + b]` = pos0[b] + n_b - 1 + (i + 1), `step_kv[i*ld_step + b]` = step_pos + 1,
///   i < num_steps
///
/// Prompt-finishing prefill sequence r < num_prefills: `ids[prefill_rows[r]]` = `prefill_tokens[r]` (its sampled
/// token).
///
/// MTP attention window (`step_kv_win` given, with `kv_off`): `step_kv_win[i*ld_step + s]` =
/// `step_kv[i*ld_step + s] - kv_off[s]` for the decode sequences (s < num_decodes, from the values above) and the
/// prompt-finishing ones (s = num_decodes + r, host-uploaded step_kv). All other entries are left as uploaded by the
/// host.
///
/// # Shapes
/// - `ids`: `[*]` i32 (the MTP batch's token ids, at least `num_decodes * q_len` rows and every `prefill_rows[r]`)
/// - `last_rows`: `[num_decodes]` i32
/// - `step_pos`, `step_kv`, `step_kv_win`: `[num_steps, num_decodes + num_prefills]` i32, row stride `ld_step`
/// - `out_tokens`: `[num_decodes, q_len]` i32, row stride `ld_out_tokens`; `num_out`: `[num_decodes]` i32
/// - `prefill_tokens`, `prefill_rows`: `[num_prefills]` i32
/// - `pos0`: `[num_decodes]` i32; `kv_off`: `[num_decodes + num_prefills]` i32
/// - `q_len >= 1`
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn mtp_meta(args: &MtpMetaArgs, stream: Stream) -> Result<()> {
    const OP: &str = "engine::mtp_meta";
    let MtpMetaArgs {
        ids,
        last_rows,
        step_pos,
        step_kv,
        step_kv_win,
        ld_step,
        out_tokens,
        ld_out_tokens,
        num_out,
        prefill_tokens,
        pos0,
        prefill_rows,
        kv_off,
        num_decodes,
        q_len,
        num_prefills,
        num_steps,
    } = *args;
    let (kv_off, step_kv_win) = (DevPtr::from(kv_off), DevPtr::from(step_kv_win));
    ensure!(
        num_decodes >= 0 && num_prefills >= 0 && num_steps >= 0 && q_len >= 1,
        Error::invalid_arg(OP, "num_decodes, num_prefills, num_steps >= 0, q_len >= 1")
    );
    let num_seqs = num_decodes + num_prefills;
    if num_seqs == 0 {
        return Ok(());
    }
    ensure!(!ids.is_null(), Error::invalid_arg(OP, "ids required"));
    ensure!(
        num_decodes == 0
            || !(last_rows.is_null()
                || out_tokens.is_null()
                || num_out.is_null()
                || pos0.is_null()
                || (num_steps > 0 && (step_pos.is_null() || step_kv.is_null()))),
        Error::invalid_arg(OP, "decode arrays required when num_decodes > 0")
    );
    ensure!(
        num_prefills == 0 || !(prefill_rows.is_null() || prefill_tokens.is_null()),
        Error::invalid_arg(OP, "prefill_rows, prefill_tokens required when num_prefills > 0")
    );
    ensure!(
        step_kv_win.is_null() || num_steps == 0 || !(kv_off.is_null() || step_kv.is_null()),
        Error::invalid_arg(OP, "kv_off, step_kv required with step_kv_win")
    );
    let step_kv_win = if num_steps == 0 { DevPtr::NULL } else { step_kv_win };
    let grid = dim1(div_up(num_seqs, i64::from(MTP_META_THREADS)) as u32);
    let cfg = LaunchConfig::pdl(grid, dim1(MTP_META_THREADS), 0, stream);
    cuda(
        OP,
        launch!(
            engine::MTP_META_KERNEL,
            &cfg;
            ids, last_rows, step_pos, step_kv, ld_step, num_steps, out_tokens, ld_out_tokens, num_out, pos0,
            num_decodes, q_len, prefill_rows, prefill_tokens, num_prefills, kv_off, step_kv_win
        ),
    )
}

/// The verify rows' drafts from the slot buffer: `ids[b*q_len + 1 + j]` = `slot_drafts[slots[b]*ld_slot_drafts + j]`
/// for decode sequence b < num_decodes and j < q_len - 1. Nothing to do when `num_decodes == 0` or `q_len == 1`.
///
/// # Shapes
/// - `ids`: `[num_decodes, q_len]` i32 (the verify rows' token ids)
/// - `slot_drafts`: `[num_slots, ld_slot_drafts]` i32 (layout: area doc), `ld_slot_drafts >= q_len - 1`
/// - `slots`: `[num_decodes]` i32
/// - `q_len >= 1`
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn fill_drafts(
    ids: DevPtr,
    slot_drafts: DevPtr,
    ld_slot_drafts: i64,
    slots: DevPtr,
    num_decodes: i64,
    q_len: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "engine::fill_drafts";
    ensure!(
        num_decodes >= 0 && q_len >= 1,
        Error::invalid_arg(OP, "num_decodes >= 0, q_len >= 1")
    );
    if num_decodes == 0 || q_len == 1 {
        return Ok(());
    }
    ensure!(
        ld_slot_drafts >= q_len - 1 && !ids.is_null() && !slots.is_null() && !slot_drafts.is_null(),
        Error::invalid_arg(OP, "ld_slot_drafts >= q_len - 1, ids, slots, slot_drafts")
    );
    let num_items = num_decodes.wrapping_mul(q_len - 1);
    let grid = dim1(div_up(num_items, i64::from(FILL_DRAFTS_THREADS)) as u32);
    let cfg = LaunchConfig::pdl(grid, dim1(FILL_DRAFTS_THREADS), 0, stream);
    cuda(
        OP,
        launch!(
            engine::FILL_DRAFTS_KERNEL,
            &cfg;
            ids, num_decodes, q_len, slots, slot_drafts, ld_slot_drafts
        ),
    )
}

/// The step's drafts into the slot buffer: `slot_drafts[slots[b]*ld_slot_drafts + j]` = `drafts[j*num_seqs + b]` for
/// sequence b < num_seqs and j < num_drafts (see [`fill_drafts`]). Nothing to do when `num_seqs == 0` or
/// `num_drafts == 0`.
///
/// # Shapes
/// - `slot_drafts`: `[num_slots, ld_slot_drafts]` i32 (layout: area doc), `ld_slot_drafts >= num_drafts`
/// - `drafts`: `[num_drafts, num_seqs]` i32
/// - `slots`: `[num_seqs]` i32
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn store_drafts(
    slot_drafts: DevPtr,
    ld_slot_drafts: i64,
    drafts: DevPtr,
    slots: DevPtr,
    num_seqs: i64,
    num_drafts: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "engine::store_drafts";
    ensure!(
        num_seqs >= 0 && num_drafts >= 0,
        Error::invalid_arg(OP, "num_seqs, num_drafts >= 0")
    );
    if num_seqs == 0 || num_drafts == 0 {
        return Ok(());
    }
    ensure!(
        ld_slot_drafts >= num_drafts && !slot_drafts.is_null() && !drafts.is_null() && !slots.is_null(),
        Error::invalid_arg(OP, "ld_slot_drafts >= num_drafts, slot_drafts, drafts, slots")
    );
    let num_items = num_seqs.wrapping_mul(num_drafts);
    let grid = dim1(div_up(num_items, i64::from(STORE_DRAFTS_THREADS)) as u32);
    let cfg = LaunchConfig::pdl(grid, dim1(STORE_DRAFTS_THREADS), 0, stream);
    cuda(
        OP,
        launch!(
            engine::STORE_DRAFTS_KERNEL,
            &cfg;
            slot_drafts, ld_slot_drafts, num_drafts, drafts, num_seqs, slots
        ),
    )
}

extern "C" {
    // nvtx.c (NVTX v3, header-only C).
    fn q36k_nvtx_range_push(message: *const c_char);
    fn q36k_nvtx_range_pop();
}

/// Push an NVTX range (host only) for profiling the engine loop; a no-op unless a tool such as nsys injects NVTX.
pub fn nvtx_push(message: &CStr) {
    // SAFETY: a NUL-terminated string, read during the call.
    unsafe { q36k_nvtx_range_push(message.as_ptr()) }
}

/// Pop the innermost NVTX range of [`nvtx_push`].
pub fn nvtx_pop() {
    // SAFETY: no arguments.
    unsafe { q36k_nvtx_range_pop() }
}
