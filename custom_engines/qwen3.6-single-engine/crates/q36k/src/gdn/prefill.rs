// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! GDN chunked prefill ([`prefill`]): our chunk passes, the FlashInfer CuTe DSL kernel with v_split 1 / 2, or its
//! context-parallel use for one long sequence; the workspace layout and the test hook.
//!
//! Kernels: cubin `gdn_prefill` (`csrc/gdn/gdn_prefill.cu`); the FlashInfer kernel through `crate::cute::gdn`.

use std::ffi::c_int;
use std::sync::{LazyLock, Mutex};

use super::{
    launch_gated_norm, Batch, Ckpt, GatedNormRows, Mxfp8, QuantLayout, State, BA_DIM, CKPT_EVERY, CONV_DIM, HEAD_DIM,
    NUM_K_HEADS, NUM_V_HEADS, Z_COL,
};
use crate::common::{context, cuda, ensure, ld_ok, ld_ok_msg, lock, sm_count};
use crate::cubins::k::gdn_prefill;
use crate::cubins::{FuncAttr, Kernel};
use crate::cute::gdn::{self as cute_gdn, GdnArgs};
use crate::ffi::*;
use crate::launch::{dim1, launch, launch_struct, LaunchConfig, Launches};
use crate::{div_up, DevPtr, Error, Result, Stream};

// ---- Public types ---------------------------------------------------------------------------------------------------

/// Arguments of [`prefill`] (shapes: [`prefill`]).
#[derive(Clone, Copy, Debug)]
pub struct PrefillArgs {
    pub out: DevPtr,
    pub ld_out: i64,
    pub quant: Option<Mxfp8>,
    pub state: State,
    pub ckpt: Ckpt,
    pub num_commit: Option<DevPtr>,
    pub qkvz: DevPtr,
    pub ld_qkvz: i64,
    pub ba: DevPtr,
    pub ld_ba: i64,
    pub params: DevPtr,
    pub batch: Batch,
    pub num_seqs: i64,
    pub row0: i64,
    pub num_rows: i64,
    pub conv_done: Option<CUevent>,
    pub workspace: DevPtr,
    pub workspace_bytes: usize,
}

/// A prefill tactic: the backend that runs the chunk work, with that backend's own tactic ([`prefill_force_tactic`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillTactic {
    /// The q36k chunk passes (chunk prep + sequential state pass; their kernels are selected per call).
    Chunked,
    /// The FlashInfer CuTe DSL kernel with V split `v_split` (1 or 2: the id of the CuTe DSL set's kernel).
    FlashInfer { v_split: i32 },
    /// The FlashInfer kernel context-parallel over `num_segments` segments (3..=6, at most num_rows / [`CKPT_EVERY`])
    /// of one sequence; the V split of its two kernel calls comes from the cost model.
    ContextParallel { num_segments: i64 },
}

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// Tables of the FlashInfer tactics, written by the conv kernel (i32 arrays).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct FiMeta {
    pub ck: DevPtr,
    pub omap: DevPtr,
    pub bounds: DevPtr,
    pub sidx: DevPtr,
}

/// Tables of the context-parallel tactic; m = 0: off.
#[repr(C)]
#[allow(non_snake_case)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CpMeta {
    pub m: i32,
    pub pool: DevPtr,
    pub bA: DevPtr,
    pub sA: DevPtr,
    pub ckA: DevPtr,
    pub bC: DevPtr,
    pub sC: DevPtr,
    pub ckC: DevPtr,
}

/// Kernel parameters of every prefill kernel (by value; 384 bytes).
#[repr(C)]
#[allow(non_snake_case)]
#[derive(Clone, Copy)]
pub(crate) struct PrefillParams {
    pub qkvz: DevPtr,
    pub ld_qkvz: i64,
    pub ba: DevPtr,
    pub ld_ba: i64,
    pub out: DevPtr,
    pub ld_out: i64,
    pub par: DevPtr,
    pub st: State,
    pub ck: Ckpt,
    pub b: Batch,
    pub n_commit: DevPtr,
    pub n: i32,
    pub row0: i64,
    pub rows: i64,
    pub fm: FiMeta,
    pub cp: CpMeta,
    pub wq: DevPtr,
    pub wk: DevPtr,
    pub wv: DevPtr,
    pub wg: DevPtr,
    pub wb: DevPtr,
    pub wa: DevPtr,
    pub cT: DevPtr,
    pub cA: DevPtr,
    pub cgc: DevPtr,
    pub cbeta: DevPtr,
}

/// prefill_conv_kernel threads (device: `kConvThreads`).
pub(crate) const PREFILL_CONV_THREADS: u32 = 128;
/// prefill_conv_kernel channel blocks (device: `kConvBlocks`).
pub(crate) const CONV_BLOCKS: i64 = 8;
/// prefill_conv_kernel longest tile, log2 tokens (device: `kConvMaxTileLog`).
pub(crate) const CONV_MAX_TILE_LOG: i64 = 6;
/// prefill_conv_kernel dynamic shared memory for rings of 6 rows (device: `conv_smem_bytes<6>()`).
pub(crate) const PREFILL_CONV_RING6_SMEM_BYTES: u32 = 24576;
/// ... for rings of 12 rows (device: `conv_smem_bytes<12>()`).
pub(crate) const PREFILL_CONV_RING12_SMEM_BYTES: u32 = 36864;
/// chunk_prep_kernel threads (host only: the kernel's `__launch_bounds__(128)`).
const CHUNK_PREP_THREADS: u32 = 128;
/// chunk_prep_kernel dynamic shared memory (device: `sizeof(PrepSmem)`).
pub(crate) const CHUNK_PREP_SMEM_BYTES: u32 = 112640;
/// chunk_state_kernel threads (host only: the kernel's `__launch_bounds__(128)`).
const CHUNK_STATE_THREADS: u32 = 128;
/// chunk_state_kernel<32, 1> dynamic shared memory (device: `sizeof(StateSmem<32, 1>)`).
pub(crate) const CHUNK_STATE_1_SMEM_BYTES: u32 = 109572;
/// chunk_state_kernel<32, 2> dynamic shared memory (device: `sizeof(StateSmem<32, 2>)`).
pub(crate) const CHUNK_STATE_2_SMEM_BYTES: u32 = 141828;
/// cp_combine_kernel threads (host only: the kernel's `__launch_bounds__(256)`).
const CP_COMBINE_THREADS: u32 = 256;
/// cp_combine_kernel dynamic shared memory (device: `kCpCombineSmem`).
pub(crate) const CP_COMBINE_SMEM_BYTES: u32 = 73728;
/// cp_prep_kernel threads (device: `kCpPrepThreads`).
pub(crate) const CP_PREP_THREADS: u32 = 256;
/// cp_prep_kernel blocks per (slot, value head) (device: `kCpPrepParts`).
pub(crate) const CP_PREP_PARTS: i64 = 8;
/// cp_combine_kernel state rows per block (device: `kCpRows`).
pub(crate) const CP_ROWS: i64 = 16;
/// Context-parallel scratch state slots (device: `kCpSlots`).
pub(crate) const CP_SLOTS: i64 = 16;
/// Stride of the context-parallel scratch slots, bf16 elements (device: `kCpSlot`).
pub(crate) const CP_POOL_STRIDE: i64 = 32 * 128 * 128;
/// Context-parallel segment bound (device: `kCpMaxSeg`).
pub(crate) const CP_MAX_SEG: i64 = 6;
/// FlashInfer tactics: sequence bound (device: `kFiMaxSeqs`).
pub(crate) const FI_MAX_SEQS: i64 = 16;
/// FlashInfer tactics: padding / gap rows per sequence (device: `kFiGap`).
pub(crate) const FI_GAP: i64 = 127;
/// Chunk rows of the chunk passes (device: `kC`).
pub(crate) const CHUNK_ROWS: i64 = 64;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// Largest `num_rows` the FlashInfer tactics take (the kernel's i32 row extents).
const FI_MAX_ROWS: i64 = 1 << 30;
/// The automatic choice keeps [`PrefillTactic::Chunked`] below max(FI_MIN_ROWS, FI_MIN_ROWS_PER_SEQ * num_seqs) rows.
const FI_MIN_ROWS: i64 = 192;
const FI_MIN_ROWS_PER_SEQ: i64 = 64;
/// Fewest context-parallel segments.
const CP_MIN_SEG: i64 = 3;
/// Context-parallel cost model: FlashInfer makespan scale, fixed cost and cost per segment beyond 2 (us).
const CP_FI_SCALE: f64 = 1.05;
const CP_FIXED_US: f64 = 6.0;
const CP_STEP_US: f64 = 6.0;
/// Extra cost of the context-parallel tactic next to a concurrent decode (the prefill forked from a mixed step),
/// linear in the decode token rows that share the GPU with it: CP_FORK_US + CP_FORK_US_PER_ROW * rows. Fitted on 212
/// SMs to the measured FlashInfer v_split 2 / context-parallel crossover next to a decode of 6 rows per sequence: 6.6K
/// prefill rows at 180 decode rows, ~8.5K at 360, 10K at 600, 12K at 900.
const CP_FORK_US: f64 = 14.0;
const CP_FORK_US_PER_ROW: f64 = 0.06;

/// Launch parameters of a selected prefill tactic: the v_split of the context-parallel phases A / C (0 otherwise).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PrefillPlan {
    v_split_a: i32,
    v_split_c: i32,
}

/// Makespan (us) of the FlashInfer kernel's persistent schedule for `num_seqs` sequences of equal length `len`.
fn fi_makespan(v_split: i32, num_seqs: i64, len: f64, sms: i32) -> f64 {
    let (a, b) = if v_split == 1 { (11.5, 0.0224) } else { (8.6, 0.0191) };
    let items = num_seqs * NUM_V_HEADS * i64::from(v_split);
    div_up(items, i64::from(sms)) as f64 * (a + b * len)
}

/// Context-parallel cost (us) of `num_segments` segments over `len` rows and the v_split of phases A / C.
fn cp_cost(num_segments: i64, len: f64, sms: i32) -> (f64, i32, i32) {
    let seg = len / num_segments as f64;
    let (na, nc) = (1 + 2 * (num_segments - 2), num_segments - 1);
    let (a1, a2) = (fi_makespan(1, na, seg, sms), fi_makespan(2, na, seg, sms));
    let (c1, c2) = (fi_makespan(1, nc, seg, sms), fi_makespan(2, nc, seg, sms));
    let v_split_a = if a2 <= a1 { 2 } else { 1 };
    let v_split_c = if c2 <= c1 { 2 } else { 1 };
    let us = CP_FI_SCALE * (a1.min(a2) + c1.min(c2)) + CP_FIXED_US + CP_STEP_US * (num_segments - 2) as f64;
    (us, v_split_a, v_split_c)
}

/// The prefill tactic and plan from host ints only, for a call that may take the FlashInfer tactics.
/// `concurrent_rows`: the token rows of a decode that runs concurrently with this prefill (None: no concurrent
/// decode). `force`: [`prefill_force_tactic`]'s setting. A forced context-parallel tactic whose segment count does not
/// apply takes the cost model's count; a forced tactic whose backend does not apply (context-parallel for several
/// sequences or fewer than 3 [`CKPT_EVERY`] rows, a v_split other than 1 or 2) falls back to the FlashInfer choice.
fn select_prefill(
    num_seqs: i64,
    num_rows: i64,
    concurrent_rows: Option<i64>,
    force: Option<PrefillTactic>,
    sms: i32,
) -> (PrefillTactic, PrefillPlan) {
    use PrefillTactic::*;
    let max_segments = CP_MAX_SEG.min(num_rows / CKPT_EVERY);
    let forced_segments = match force {
        Some(ContextParallel { num_segments }) => Some(num_segments),
        _ => None,
    };
    if num_seqs == 1 && (force.is_none() || forced_segments.is_some()) && max_segments >= CP_MIN_SEG {
        // A forced segment count that applies is the only candidate.
        let only = forced_segments.filter(|m| (CP_MIN_SEG..=max_segments).contains(m));
        let len = num_rows as f64 + 64.0; // + the mean front padding
        let mut best: Option<(f64, i64, PrefillPlan)> = None;
        for m in CP_MIN_SEG..=max_segments {
            if only.is_some_and(|o| o != m) {
                continue;
            }
            let (us, v_split_a, v_split_c) = cp_cost(m, len, sms);
            if best.is_none_or(|(best_us, _, _)| us < best_us) {
                best = Some((us, m, PrefillPlan { v_split_a, v_split_c }));
            }
        }
        let one = fi_makespan(1, 1, len, sms).min(fi_makespan(2, 1, len, sms));
        let fork_us = concurrent_rows.map_or(0.0, |r| CP_FORK_US + CP_FORK_US_PER_ROW * r as f64);
        if let Some((us, num_segments, plan)) = best {
            if forced_segments.is_some() || us + fork_us < one {
                return (ContextParallel { num_segments }, plan);
            }
        }
    }
    if let Some(t @ (Chunked | FlashInfer { v_split: 1 | 2 })) = force {
        return (t, PrefillPlan::default());
    }
    if force.is_none() && num_rows < FI_MIN_ROWS.max(FI_MIN_ROWS_PER_SEQ * num_seqs) {
        return (Chunked, PrefillPlan::default());
    }
    let len = num_rows as f64 / num_seqs as f64;
    let v_split = if fi_makespan(2, num_seqs, len, sms) <= fi_makespan(1, num_seqs, len, sms) {
        2
    } else {
        1
    };
    (FlashInfer { v_split }, PrefillPlan::default())
}

/// [`prefill_force_tactic`]'s setting.
static FORCE_TACTIC: Mutex<Option<PrefillTactic>> = Mutex::new(None);

/// prefill_conv_kernel<FI, RING> (conv + prep): tiles of up to 2^max_tile_log tokens take a ring of RING rows.
#[derive(Debug)]
struct ConvTactic {
    /// Stable name (tests).
    #[cfg_attr(not(test), allow(dead_code))]
    name: &'static str,
    kernel: Kernel,
    threads: u32,
    smem_bytes: u32,
    /// The FlashInfer tactics' layout (FI).
    fi: bool,
    /// Largest tile (log2 tokens) it serves.
    max_tile_log: i64,
}

/// Ring of 6 rows for tiles of up to 8 tokens, else 12.
const CONV_TACTICS: &[ConvTactic] = &[
    ConvTactic {
        name: "conv_ring6",
        kernel: gdn_prefill::Q36K_GDN_PREFILL_CONV_KERNEL_FALSE_6,
        threads: PREFILL_CONV_THREADS,
        smem_bytes: PREFILL_CONV_RING6_SMEM_BYTES,
        fi: false,
        max_tile_log: 3,
    },
    ConvTactic {
        name: "conv_ring12",
        kernel: gdn_prefill::Q36K_GDN_PREFILL_CONV_KERNEL_FALSE_12,
        threads: PREFILL_CONV_THREADS,
        smem_bytes: PREFILL_CONV_RING12_SMEM_BYTES,
        fi: false,
        max_tile_log: CONV_MAX_TILE_LOG,
    },
    ConvTactic {
        name: "fi_conv_ring6",
        kernel: gdn_prefill::Q36K_GDN_PREFILL_CONV_KERNEL_TRUE_6,
        threads: PREFILL_CONV_THREADS,
        smem_bytes: PREFILL_CONV_RING6_SMEM_BYTES,
        fi: true,
        max_tile_log: 3,
    },
    ConvTactic {
        name: "fi_conv_ring12",
        kernel: gdn_prefill::Q36K_GDN_PREFILL_CONV_KERNEL_TRUE_12,
        threads: PREFILL_CONV_THREADS,
        smem_bytes: PREFILL_CONV_RING12_SMEM_BYTES,
        fi: true,
        max_tile_log: CONV_MAX_TILE_LOG,
    },
];

/// The conv tactic of layout `fi` for tiles of 2^`tile_log` tokens (tile_log in 2..=CONV_MAX_TILE_LOG).
fn select_conv(fi: bool, tile_log: i64) -> &'static ConvTactic {
    CONV_TACTICS
        .iter()
        .find(|t| t.fi == fi && tile_log <= t.max_tile_log)
        .expect("every conv tile has a conv tactic")
}

/// chunk_state_kernel<32, NA>: grid (num_seqs, NUM_V_HEADS, HEAD_DIM / 32).
#[derive(Debug)]
struct ChunkStateTactic {
    /// Stable name (tests).
    #[cfg_attr(not(test), allow(dead_code))]
    name: &'static str,
    kernel: Kernel,
    threads: u32,
    smem_bytes: u32,
    /// Selected when the grid fits one CTA per SM.
    one_wave: bool,
}

const CHUNK_STATE_TACTICS: &[ChunkStateTactic] = &[
    ChunkStateTactic {
        name: "chunk_state_na1",
        kernel: gdn_prefill::Q36K_GDN_CHUNK_STATE_KERNEL_32_1,
        threads: CHUNK_STATE_THREADS,
        smem_bytes: CHUNK_STATE_1_SMEM_BYTES,
        one_wave: false,
    },
    ChunkStateTactic {
        name: "chunk_state_na2",
        kernel: gdn_prefill::Q36K_GDN_CHUNK_STATE_KERNEL_32_2,
        threads: CHUNK_STATE_THREADS,
        smem_bytes: CHUNK_STATE_2_SMEM_BYTES,
        one_wave: true,
    },
];

/// The chunk state tactic of `num_seqs` sequences on `sms` SMs.
fn select_chunk_state(num_seqs: i64, sms: i32) -> &'static ChunkStateTactic {
    let one_wave = num_seqs * NUM_V_HEADS * (HEAD_DIM / 32) <= i64::from(sms);
    CHUNK_STATE_TACTICS
        .iter()
        .find(|t| t.one_wave == one_wave)
        .expect("both chunk state tactics exist")
}

/// A single-kernel step of the prefill chain and its launch geometry (the grid depends on the call).
struct StepTactic {
    /// Stable name (tests).
    #[cfg_attr(not(test), allow(dead_code))]
    name: &'static str,
    kernel: Kernel,
    threads: u32,
    smem_bytes: u32,
}

/// chunk_prep_kernel: grid (chunks, NUM_K_HEADS).
const CHUNK_PREP_TACTIC: StepTactic = StepTactic {
    name: "chunk_prep",
    kernel: gdn_prefill::Q36K_GDN_CHUNK_PREP_KERNEL,
    threads: CHUNK_PREP_THREADS,
    smem_bytes: CHUNK_PREP_SMEM_BYTES,
};
/// cp_prep_kernel: grid 3 NUM_V_HEADS CP_PREP_PARTS + 1.
const CP_PREP_TACTIC: StepTactic = StepTactic {
    name: "cp_prep",
    kernel: gdn_prefill::Q36K_GDN_CP_PREP_KERNEL,
    threads: CP_PREP_THREADS,
    smem_bytes: 0,
};
/// cp_combine_kernel: grid (HEAD_DIM / CP_ROWS, NUM_V_HEADS).
const CP_COMBINE_TACTIC: StepTactic = StepTactic {
    name: "cp_combine",
    kernel: gdn_prefill::Q36K_GDN_CP_COMBINE_KERNEL,
    threads: CP_COMBINE_THREADS,
    smem_bytes: CP_COMBINE_SMEM_BYTES,
};

/// Pushes the prefill kernels' function attributes (max dynamic shared memory), from the tactic tables.
pub(super) fn func_attrs(out: &mut Vec<FuncAttr>) {
    let steps = [&CHUNK_PREP_TACTIC, &CP_PREP_TACTIC, &CP_COMBINE_TACTIC];
    let kernels = (CONV_TACTICS.iter().map(|t| (t.kernel, t.smem_bytes)))
        .chain(steps[..1].iter().map(|t| (t.kernel, t.smem_bytes)))
        .chain(CHUNK_STATE_TACTICS.iter().map(|t| (t.kernel, t.smem_bytes)))
        .chain(steps[1..].iter().map(|t| (t.kernel, t.smem_bytes)));
    for (kernel, smem_bytes) in kernels {
        if smem_bytes > 0 {
            out.push(FuncAttr::max_dynamic_smem(kernel, smem_bytes));
        }
    }
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Byte offsets of the workspace regions (256-byte aligned) and the total size. `fi`: the FlashInfer regions exist.
#[derive(Debug, Default)]
struct WsLayout {
    wq: usize,
    wk: usize,
    wv: usize,
    wg: usize,
    wb: usize,
    wa: usize,
    c_t: usize,
    c_a: usize,
    cgc: usize,
    cbeta: usize,
    fm: usize,
    omap: usize,
    ows: usize,
    fi_tm: usize,
    cp_meta: usize,
    cp_pool: usize,
    fi: bool,
    total: usize,
}

/// The FlashInfer kernel's tensormap workspace bytes, None if this device has no FlashInfer set.
fn fi_workspace() -> Option<usize> {
    cute_gdn::available().then(cute_gdn::workspace_bytes)
}

/// Workspace layout of a call with `num_seqs` sequences and `num_rows` rows (negative: 0). `fi_tm_bytes`:
/// [`fi_workspace`]; the FlashInfer regions exist with it for num_seqs <= FI_MAX_SEQS.
fn ws_layout(num_seqs: i64, num_rows: i64, fi_tm_bytes: Option<usize>) -> WsLayout {
    let al = |x: usize| x.wrapping_add(255) / 256 * 256;
    let r = num_rows.max(0) as usize;
    let nn = num_seqs.max(0) as usize;
    let (hk, hv, d, c, ck) = (
        NUM_K_HEADS as usize,
        NUM_V_HEADS as usize,
        HEAD_DIM as usize,
        CHUNK_ROWS as usize,
        CKPT_EVERY as usize,
    );
    let ch = r.div_ceil(c) + 2 * nn;
    let fi_tm_bytes = fi_tm_bytes.filter(|_| nn <= FI_MAX_SEQS as usize);
    let rp = if fi_tm_bytes.is_some() {
        r + FI_GAP as usize * nn
    } else {
        r
    };
    let mut l = WsLayout {
        fi: fi_tm_bytes.is_some(),
        ..WsLayout::default()
    };
    let mut off = 0usize;
    let mut region = |at: &mut usize, bytes: usize| {
        *at = off;
        off += al(bytes);
    };
    region(&mut l.wq, rp * hk * d * 2);
    region(&mut l.wk, rp * hk * d * 2);
    region(&mut l.wv, rp * hv * d * 2);
    region(&mut l.wg, rp * hv * 4);
    region(&mut l.wb, rp * hv * 4);
    region(&mut l.wa, rp * hv * 4);
    region(&mut l.c_t, ch * hv * c * c * 2);
    region(&mut l.c_a, ch * hv * c * c * 2);
    region(&mut l.cgc, ch * hv * c * 4);
    region(&mut l.cbeta, ch * hv * c * 4);
    if let Some(tm_bytes) = fi_tm_bytes {
        region(&mut l.fm, (nn + r / ck + 2 * nn + 4 * nn) * 4); // ck, bounds, sidx
        region(&mut l.omap, r * 4);
        region(&mut l.ows, rp * hv * d * 2);
        region(&mut l.fi_tm, tm_bytes);
        // context-parallel (any num_seqs bound): bA, sA, bC, sC, ckA, ckC + scratch slots
        region(&mut l.cp_meta, (96 + 3 * (r / ck)) * 4);
        region(&mut l.cp_pool, (CP_SLOTS * CP_POOL_STRIDE * 2) as usize);
    }
    l.total = off;
    l
}

/// Workspace bytes for every call with at most `max_seqs` sequences and `max_rows` rows: ws_layout grows with both
/// except where num_seqs crosses FI_MAX_SEQS, so the larger of the two regimes.
fn max_workspace_bytes(max_seqs: i64, max_rows: i64, fi_tm_bytes: Option<usize>) -> usize {
    let many = ws_layout(max_seqs, max_rows, fi_tm_bytes).total;
    many.max(ws_layout(max_seqs.min(FI_MAX_SEQS), max_rows, fi_tm_bytes).total)
}

/// Sequence counts of the context-parallel tables: phase A / C kernel sequences, boundary and block bounds of the one
/// sequence.
struct CpCounts {
    na: i64,
    nc: i64,
    nb: i64,
    nblk: i64,
}

impl CpCounts {
    fn new(num_segments: i64, num_rows: i64) -> Self {
        CpCounts {
            na: 1 + 2 * (num_segments - 2),
            nc: num_segments - 1,
            nb: num_rows / CKPT_EVERY + 1,
            nblk: num_rows / CKPT_EVERY + 2,
        }
    }
}

/// Workspace bytes that suffice for every [`prefill`] call with at most `max_seqs` sequences and `max_rows` rows, for
/// the shapes of [`prefill`].
pub fn prefill_workspace_bytes(max_seqs: i64, max_rows: i64) -> usize {
    max_workspace_bytes(max_seqs, max_rows, fi_workspace())
}

/// Chunked prefill of `num_seqs` sequences (prefill chunks) whose token rows lie in [row0, row0 + num_rows); out rows
/// of that range that belong to no sequence (padding) receive garbage. Initial state from the slot (num_commit[slot]
/// must be 0; zero state if the chunk starts at position 0), final state to the slot, checkpoints at crossed
/// 128-boundaries. Sets num_commit[slot] = 0 (when `num_commit` is given). Internally conv+prep, chunk prep, state pass,
/// gated norm. For all but very short chunks (chosen from num_seqs and num_rows only, see select_prefill;
/// num_seqs <= 16) the chunk work is FlashInfer's tcgen05 chunked kernel instead (AOT-exported CuTe DSL with vLLM's
/// V-split patch, v_split 1 or 2, checkpoints written in-kernel; it reads and writes the slots of all sequences, so
/// their slot indices must be valid even for empty sequences); a single long sequence (from ~3.5K rows; with
/// `conv_done`, i.e. next to a concurrent decode of the `row0` rows before it, from ~6.6K rows at 180 decode rows to
/// ~12K at 900) runs it context-parallel (segments in two kernel calls, segment start states combined in f32). Results
/// and checkpoints are the same up to rounding.
///
/// `quant` on: rows [row0, row0 + num_rows) of xq / xsf receive the MXFP8 output and out rows of that range are
/// scratch (unspecified contents).
///
/// `conv_done`: recorded on `stream` right after the conv+prep launch (num_seqs or num_rows 0: right away), so a
/// concurrent stream can order work after it (mixed steps: the decode GDN, a persistent one-CTA-per-SM launch, waits
/// for it so that the prefill chain is not queued behind all of its CTAs).
///
/// # Shapes
/// - `out`: `[row0 + num_rows, NUM_V_HEADS * HEAD_DIM]` bf16, row stride `ld_out` (a multiple of 8,
///   `>= NUM_V_HEADS * HEAD_DIM`), 16-byte aligned
/// - `quant`: [`Mxfp8`] of `[quant.m, NUM_V_HEADS * HEAD_DIM]` (None: off)
/// - `state`, `ckpt`: pools covering every slot the batch names ([`State`]; pend unused, [`Ckpt`])
/// - `num_commit`: `[slots]` i32, indexed by slot (None: not reset)
/// - `qkvz`: `[row0 + num_rows, CONV_DIM + NUM_V_HEADS * HEAD_DIM]` bf16, row stride `ld_qkvz` (a multiple of 8,
///   `>= CONV_DIM + NUM_V_HEADS * HEAD_DIM`), 16-byte aligned
/// - `ba`: `[row0 + num_rows, BA_DIM]` bf16, row stride `ld_ba` (a multiple of 8, `>= BA_DIM`), 16-byte aligned
/// - `params`: `[LAYER_PARAMS_BYTES]` u8 ([`prepare_layer`](super::prepare_layer))
/// - `batch`: cu_seqlens `[num_seqs + 1]`, positions `[row0 + num_rows]`, slots `[num_seqs]` i32 ([`Batch`])
/// - `workspace`: `[workspace_bytes]` u8, 256-byte aligned, at least [`prefill_workspace_bytes`]`(num_seqs, num_rows)`
/// - `num_seqs`, `row0`, `num_rows` >= 0 (num_seqs or num_rows 0: only `conv_done` is recorded)
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
/// `conv_done` is a valid event of that context.
pub unsafe fn prefill(args: &PrefillArgs, stream: Stream) -> Result<()> {
    const OP: &str = "gdn::prefill";
    let a = args;
    ensure!(
        a.num_seqs >= 0 && a.row0 >= 0 && a.num_rows >= 0,
        Error::invalid_arg(OP, "num_seqs, row0 and num_rows must be >= 0")
    );
    if a.num_seqs == 0 || a.num_rows == 0 {
        if let Some(ev) = a.conv_done {
            record(OP, ev, stream)?;
        }
        return Ok(());
    }
    let ql = a.check(OP)?;
    let layout = ws_layout(a.num_seqs, a.num_rows, fi_workspace());
    ensure!(
        a.workspace_bytes >= layout.total && a.workspace.is_aligned(256),
        Error::workspace(
            OP,
            format!("workspace must be 256-byte aligned and hold {} bytes", layout.total)
        )
    );
    let sms = sm_count().map_err(|r| Error::cuda(OP, r))?;
    let (tactic, plan) = if layout.fi && a.num_rows <= FI_MAX_ROWS {
        let force = *lock(&FORCE_TACTIC);
        select_prefill(a.num_seqs, a.num_rows, a.conv_done.map(|_| a.row0), force, sms)
    } else {
        (PrefillTactic::Chunked, PrefillPlan::default())
    };
    let p = a.params(&layout, tactic);
    launch_prefill(OP, a, ql, &layout, tactic, &plan, &p, sms, stream)
}

/// Testing / benchmark hook: forces the tactic of later [`prefill`] calls (None: automatic; a FlashInfer tactic is
/// ignored when the FlashInfer kernel is not available or num_seqs > 16; see select_prefill for a forced tactic that
/// does not apply). Returns the previous setting.
pub fn prefill_force_tactic(tactic: Option<PrefillTactic>) -> Option<PrefillTactic> {
    std::mem::replace(&mut *lock(&FORCE_TACTIC), tactic)
}

impl PrefillArgs {
    /// Pointer, leading-dimension and alignment checks of a call with num_seqs, num_rows >= 1; the output format.
    fn check(&self, op: &'static str) -> Result<QuantLayout> {
        let ql = Mxfp8::layout(self.quant, op)?;
        ensure!(
            !(self.out.is_null() || self.qkvz.is_null() || self.ba.is_null() || self.params.is_null()),
            Error::invalid_arg(op, "out, qkvz, ba and params must be non-null")
        );
        self.batch.check(op, true)?;
        self.state.check(op, false)?;
        self.ckpt.check(op, &self.batch)?;
        ensure!(
            ld_ok(self.ld_qkvz, CONV_DIM + NUM_V_HEADS * HEAD_DIM, 8)
                && ld_ok(self.ld_out, NUM_V_HEADS * HEAD_DIM, 8)
                && self.qkvz.is_aligned(16)
                && self.out.is_aligned(16),
            Error::invalid_arg(
                op,
                format!(
                    "{}; {}; qkvz and out 16-byte aligned",
                    ld_ok_msg("ld_qkvz", "CONV_DIM + NUM_V_HEADS * HEAD_DIM", 8),
                    ld_ok_msg("ld_out", "NUM_V_HEADS * HEAD_DIM", 8)
                )
            )
        );
        ensure!(
            ld_ok(self.ld_ba, BA_DIM, 8) && self.ba.is_aligned(16),
            Error::invalid_arg(op, format!("{}; ba 16-byte aligned", ld_ok_msg("ld_ba", "BA_DIM", 8)))
        );
        Ok(ql)
    }

    /// The kernel parameters of a checked call: workspace regions of `l`, the FlashInfer and context-parallel tables
    /// of `tactic`.
    fn params(&self, l: &WsLayout, tactic: PrefillTactic) -> PrefillParams {
        let at = |off: usize| self.workspace.add(off);
        // i32 element `k` of `base`.
        let i32_at = |base: DevPtr, k: i64| base.add((k as usize).wrapping_mul(4));
        let (num_seqs, num_rows) = (self.num_seqs, self.num_rows);
        let mut p = PrefillParams {
            qkvz: self.qkvz,
            ld_qkvz: self.ld_qkvz,
            ba: self.ba,
            ld_ba: self.ld_ba,
            out: self.out,
            ld_out: self.ld_out,
            par: self.params,
            st: self.state,
            ck: self.ckpt,
            b: self.batch,
            n_commit: DevPtr::from(self.num_commit),
            n: num_seqs as i32,
            row0: self.row0,
            rows: num_rows,
            fm: FiMeta::default(),
            cp: CpMeta::default(),
            wq: at(l.wq),
            wk: at(l.wk),
            wv: at(l.wv),
            wg: at(l.wg),
            wb: at(l.wb),
            wa: at(l.wa),
            cT: at(l.c_t),
            cA: at(l.c_a),
            cgc: at(l.cgc),
            cbeta: at(l.cbeta),
        };
        if tactic != PrefillTactic::Chunked {
            // ck [num_seqs + nb_max], bounds [2 num_seqs], sidx [2 num_seqs]
            let nb_max = max_boundaries(num_seqs, num_rows);
            let fm = at(l.fm);
            p.fm = FiMeta {
                ck: fm,
                omap: at(l.omap),
                bounds: i32_at(fm, num_seqs + nb_max),
                sidx: i32_at(fm, num_seqs + nb_max + 2 * num_seqs),
            };
        }
        if let PrefillTactic::ContextParallel { num_segments } = tactic {
            // bA [2 nA], sA [2 nA], bC [2 nC], sC [2 nC], ckA [nA + boundaries + blocks], ckC [nC + boundaries]
            let c = CpCounts::new(num_segments, num_rows);
            let cm = at(l.cp_meta);
            let ck_a = i32_at(cm, 4 * c.na + 4 * c.nc);
            p.cp = CpMeta {
                m: num_segments as i32,
                pool: at(l.cp_pool),
                bA: cm,
                sA: i32_at(cm, 2 * c.na),
                ckA: ck_a,
                bC: i32_at(cm, 4 * c.na),
                sC: i32_at(cm, 4 * c.na + 2 * c.nc),
                ckC: i32_at(ck_a, c.na + c.nb + c.nblk),
            };
        }
        p
    }
}

/// Bound of the checkpoint boundaries `num_seqs` sequences over `num_rows` rows cross.
const fn max_boundaries(num_seqs: i64, num_rows: i64) -> i64 {
    num_rows / CKPT_EVERY + 2 * num_seqs
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// The prefill chain of a checked call with its selected `tactic` and `plan`: conv (+ `conv_done`), the chunk work,
/// gated norm.
///
/// # Safety
/// As [`prefill`]: every device array is valid for its shapes in the current context, and `stream` is a valid stream
/// of that context.
/// `a.conv_done` is a valid event of that context.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_prefill(
    op: &'static str,
    a: &PrefillArgs,
    ql: QuantLayout,
    l: &WsLayout,
    tactic: PrefillTactic,
    plan: &PrefillPlan,
    p: &PrefillParams,
    sms: i32,
    stream: Stream,
) -> Result<()> {
    let fi = tactic != PrefillTactic::Chunked;
    launch_conv(op, p, fi, a.num_rows, a.num_seqs, sms, stream)?;
    if let Some(ev) = a.conv_done {
        record(op, ev, stream)?;
    }
    // bf16 element offsets
    let z = a.qkvz.add(((a.row0 * a.ld_qkvz + Z_COL) as usize).wrapping_mul(2));
    let o = a.out.add(((a.row0 * a.ld_out) as usize).wrapping_mul(2));
    let mut rows = GatedNormRows {
        out: o,
        ld_out: a.ld_out,
        o,
        ld_o: a.ld_out,
        z,
        ld_z: a.ld_qkvz,
        num_rows: a.num_rows,
        omap: DevPtr::NULL,
    };
    let ows = a.workspace.add(l.ows);
    let tensormap_ws = a.workspace.add(l.fi_tm);
    match tactic {
        PrefillTactic::Chunked => launch_chunk_passes(op, p, a.num_seqs, a.num_rows, sms, stream)?,
        PrefillTactic::FlashInfer { v_split } => launch_flashinfer(op, a, v_split, p, ows, tensormap_ws, stream)?,
        PrefillTactic::ContextParallel { num_segments } => {
            launch_context_parallel(op, a, num_segments, plan, p, ows, tensormap_ws, stream)?
        }
    }
    if fi {
        (rows.o, rows.ld_o, rows.omap) = (ows, NUM_V_HEADS * HEAD_DIM, p.fm.omap);
    }
    launch_gated_norm(op, &rows, a.params, ql, a.quant, a.row0, stream)
}

/// Conv launch: tiles of 2^tile_log tokens, the longest whose CTAs still fill the given fraction of a wave of resident
/// CTAs (occupancy of the ring-12 conv kernel of the layout, queried once per process and layout).
///
/// # Safety
/// As [`prefill`]: every device array is valid for its shapes in the current context, and `stream` is a valid stream
/// of that context.
unsafe fn launch_conv(
    op: &'static str,
    p: &PrefillParams,
    fi: bool,
    num_rows: i64,
    num_seqs: i64,
    sms: i32,
    stream: Stream,
) -> Result<()> {
    fn per_sm(t: &ConvTactic) -> i32 {
        let mut b = 0;
        if let Ok(f) = crate::cubins::function(t.kernel) {
            unsafe {
                cuOccupancyMaxActiveBlocksPerMultiprocessor(&mut b, f, t.threads as c_int, t.smem_bytes as usize);
            }
        }
        b
    }
    static PER_SM: [LazyLock<i32>; 2] = [
        LazyLock::new(|| per_sm(select_conv(false, CONV_MAX_TILE_LOG))),
        LazyLock::new(|| per_sm(select_conv(true, CONV_MAX_TILE_LOG))),
    ];
    let wave = i64::from(*PER_SM[usize::from(fi)]) * i64::from(sms);
    let fills = |tile_log: i64| {
        let ctas = CONV_BLOCKS * (num_rows >> tile_log);
        if tile_log >= 5 {
            4 * ctas >= 3 * wave
        } else if tile_log == 4 {
            2 * ctas >= wave
        } else {
            8 * ctas >= wave
        }
    };
    let mut tile_log = CONV_MAX_TILE_LOG;
    while tile_log > 2 && !fills(tile_log) {
        tile_log -= 1;
    }
    let tactic = select_conv(fi, tile_log);
    let tiles = ((num_rows - 1) >> tile_log) + 1 + num_seqs;
    // No PDL: the prefill kernels do not wait on griddepcontrol.
    let cfg = LaunchConfig::plain(
        [tiles as u32, (1 + CONV_BLOCKS) as u32, 1],
        dim1(tactic.threads),
        tactic.smem_bytes,
        stream,
    );
    let (kernel, p, rlog) = (tactic.kernel, *p, tile_log as i32);
    cuda(op, launch!(kernel, &cfg; p, rlog))
}

/// Chunk prep + sequential state pass.
///
/// # Safety
/// As [`prefill`]: every device array is valid for its shapes in the current context, and `stream` is a valid stream
/// of that context.
unsafe fn launch_chunk_passes(
    op: &'static str,
    p: &PrefillParams,
    num_seqs: i64,
    num_rows: i64,
    sms: i32,
    stream: Stream,
) -> Result<()> {
    let chunks = (div_up(num_rows, CHUNK_ROWS) + 2 * num_seqs) as u32;
    let mut l = Launches::default();
    let step = &CHUNK_PREP_TACTIC;
    // No PDL: the prefill kernels do not wait on griddepcontrol.
    let cfg = LaunchConfig::plain(
        [chunks, NUM_K_HEADS as u32, 1],
        dim1(step.threads),
        step.smem_bytes,
        stream,
    );
    l.add(launch_struct(step.kernel, &cfg, p));
    let tactic = select_chunk_state(num_seqs, sms);
    let grid = [num_seqs as u32, NUM_V_HEADS as u32, (HEAD_DIM / 32) as u32];
    // No PDL: the prefill kernels do not wait on griddepcontrol.
    let cfg = LaunchConfig::plain(grid, dim1(tactic.threads), tactic.smem_bytes, stream);
    l.add(launch_struct(tactic.kernel, &cfg, p));
    l.result(op)
}

/// The FlashInfer kernel's arguments shared by its tactics: the conv kernel's q / k / v / gate rows, output rows `ows`,
/// the checkpoint pool and the tensormap workspace; the sequence tables and state pools are the caller's.
fn fi_args(a: &PrefillArgs, p: &PrefillParams, ows: DevPtr, tensormap_ws: DevPtr) -> GdnArgs {
    /// ck_every without checkpoints: never reached.
    const NO_CKPT_EVERY: i32 = 1 << 30;
    let has_ck = !a.batch.ckpt_dst.is_null();
    GdnArgs {
        q: p.wq,
        k: p.wk,
        v: p.wv,
        alpha: p.wa,
        beta: p.wb,
        o: ows,
        num_rows: (a.num_rows + FI_GAP * a.num_seqs) as i32,
        bounds: DevPtr::NULL,
        n: 0,
        in_pool: DevPtr::NULL,
        in_stride: 0,
        out_pool: DevPtr::NULL,
        out_stride: 0,
        slots: DevPtr::NULL,
        ck_pool: if has_ck { a.ckpt.ssm } else { a.state.ssm },
        ck_stride: if has_ck { a.ckpt.ssm_stride } else { a.state.ssm_stride },
        ck_idx: DevPtr::NULL,
        ck_idx_len: 0,
        ck_every: if has_ck { CKPT_EVERY as i32 } else { NO_CKPT_EVERY },
        tensormap_ws,
    }
}

/// The FlashInfer chunk work with V split `v_split`: one kernel call over every sequence. `ows`: the kernel's output
/// rows; `tensormap_ws`: its tensormap workspace.
///
/// # Safety
/// As [`prefill`]: every device array is valid for its shapes in the current context, and `stream` is a valid stream
/// of that context.
unsafe fn launch_flashinfer(
    op: &'static str,
    a: &PrefillArgs,
    v_split: i32,
    p: &PrefillParams,
    ows: DevPtr,
    tensormap_ws: DevPtr,
    stream: Stream,
) -> Result<()> {
    let (state, num_seqs) = (a.state, a.num_seqs);
    let mut g = fi_args(a, p, ows, tensormap_ws);
    g.bounds = p.fm.bounds;
    g.n = num_seqs as i32;
    g.in_pool = state.ssm;
    g.out_pool = state.ssm;
    g.in_stride = state.ssm_stride;
    g.out_stride = state.ssm_stride;
    g.slots = p.fm.sidx;
    g.ck_idx = p.fm.ck;
    g.ck_idx_len = (num_seqs + max_boundaries(num_seqs, a.num_rows)) as i32;
    cute_gdn::launch(op, v_split, &g, stream)
}

/// The context-parallel FlashInfer chunk work over `num_segments` segments: prep, phase A, combine, phase C (V splits
/// from `plan`). `ows`, `tensormap_ws`: as [`launch_flashinfer`].
///
/// # Safety
/// As [`prefill`]: every device array is valid for its shapes in the current context, and `stream` is a valid stream
/// of that context.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_context_parallel(
    op: &'static str,
    a: &PrefillArgs,
    num_segments: i64,
    plan: &PrefillPlan,
    p: &PrefillParams,
    ows: DevPtr,
    tensormap_ws: DevPtr,
    stream: Stream,
) -> Result<()> {
    let state = a.state;
    let mut g = fi_args(a, p, ows, tensormap_ws);
    let c = CpCounts::new(num_segments, a.num_rows);
    let mut l = Launches::default();
    let step = &CP_PREP_TACTIC;
    // No PDL: the prefill kernels do not wait on griddepcontrol.
    let cfg = LaunchConfig::plain(
        dim1((3 * NUM_V_HEADS * CP_PREP_PARTS + 1) as u32),
        dim1(step.threads),
        step.smem_bytes,
        stream,
    );
    l.add(launch_struct(step.kernel, &cfg, p));
    // phase A: segment 0 from the slot's state, the middle segments from 0 and c I (scratch slots in and out)
    g.bounds = p.cp.bA;
    g.n = c.na as i32;
    g.in_pool = p.cp.pool;
    g.out_pool = p.cp.pool;
    g.in_stride = CP_POOL_STRIDE;
    g.out_stride = CP_POOL_STRIDE;
    g.slots = p.cp.sA;
    g.ck_idx = p.cp.ckA;
    g.ck_idx_len = (c.na + c.nb + c.nblk) as i32;
    cute_gdn::launch(op, plan.v_split_a, &g, stream)?;
    if num_segments > 2 {
        let step = &CP_COMBINE_TACTIC;
        // No PDL: the prefill kernels do not wait on griddepcontrol.
        let cfg = LaunchConfig::plain(
            [(HEAD_DIM / CP_ROWS) as u32, NUM_V_HEADS as u32, 1],
            dim1(step.threads),
            step.smem_bytes,
            stream,
        );
        l.add(launch_struct(step.kernel, &cfg, p));
    }
    // phase C: segments 1 .. m-1 from S_s; the last one writes the slot's final state
    g.bounds = p.cp.bC;
    g.n = c.nc as i32;
    g.out_pool = state.ssm;
    g.out_stride = state.ssm_stride;
    g.slots = p.cp.sC;
    g.ck_idx = p.cp.ckC;
    g.ck_idx_len = (c.nc + c.nb) as i32;
    cute_gdn::launch(op, plan.v_split_c, &g, stream)?;
    l.result(op)
}

/// cudaEventRecord(conv_done, stream) (the runtime makes a context current first).
fn record(op: &'static str, ev: CUevent, stream: Stream) -> Result<()> {
    context(op)?;
    cuda(op, unsafe { cuEventRecord(ev, stream.as_raw()) })
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use PrefillTactic::*;

    const SMS: i32 = 212;

    fn auto(num_seqs: i64, num_rows: i64) -> PrefillTactic {
        select_prefill(num_seqs, num_rows, None, None, SMS).0
    }

    fn is_cp(t: PrefillTactic) -> bool {
        matches!(t, ContextParallel { .. })
    }

    #[test]
    fn select_prefill_short_chunks() {
        // Below max(FI_MIN_ROWS, FI_MIN_ROWS_PER_SEQ * num_seqs): the chunk passes.
        assert_eq!(auto(1, 191), Chunked);
        assert_ne!(auto(1, 192), Chunked);
        assert_eq!(auto(2, 191), Chunked);
        assert_ne!(auto(2, 192), Chunked);
        assert_eq!(auto(4, 255), Chunked);
        assert_ne!(auto(4, 256), Chunked);
        assert_eq!(auto(16, 1023), Chunked);
        assert_ne!(auto(16, 1024), Chunked);
    }

    #[test]
    fn select_prefill_flashinfer_v_split() {
        for (num_seqs, num_rows) in [(2, 512), (4, 4096), (16, 8192), (1, 300)] {
            let len = num_rows as f64 / num_seqs as f64;
            let v_split = if fi_makespan(2, num_seqs, len, SMS) <= fi_makespan(1, num_seqs, len, SMS) {
                2
            } else {
                1
            };
            assert_eq!(
                select_prefill(num_seqs, num_rows, None, None, SMS),
                (FlashInfer { v_split }, PrefillPlan::default()),
                "{num_seqs} x {num_rows}"
            );
        }
    }

    #[test]
    fn select_prefill_context_parallel() {
        let cp = |num_segments| Some(ContextParallel { num_segments });
        // Fewer than CP_MIN_SEG boundaries: never context-parallel, even forced.
        assert!(!is_cp(auto(1, 3 * CKPT_EVERY - 1)));
        assert!(!is_cp(select_prefill(1, 3 * CKPT_EVERY - 1, None, cp(3), SMS).0));
        // Only one sequence.
        assert!(!is_cp(select_prefill(2, 1 << 16, None, cp(3), SMS).0));
        // A long sequence alone.
        let (t, plan) = select_prefill(1, 1 << 16, None, None, SMS);
        let ContextParallel { num_segments } = t else {
            panic!("{t:?}");
        };
        assert!((CP_MIN_SEG..=CP_MAX_SEG).contains(&num_segments));
        assert!([1, 2].contains(&plan.v_split_a) && [1, 2].contains(&plan.v_split_c));
        // Forced segment count; forced at the shortest length it applies to.
        assert_eq!(
            select_prefill(1, 1 << 16, None, cp(4), SMS).0,
            ContextParallel { num_segments: 4 }
        );
        assert_eq!(
            select_prefill(1, 3 * CKPT_EVERY, None, cp(3), SMS).0,
            ContextParallel { num_segments: 3 }
        );
        // A forced count above the rows' cap (or 0): the cost model's count.
        assert_eq!(
            select_prefill(1, 3 * CKPT_EVERY, None, cp(6), SMS).0,
            ContextParallel { num_segments: 3 }
        );
        assert!(is_cp(select_prefill(1, 3 * CKPT_EVERY, None, cp(0), SMS).0));
        // A concurrent decode moves the crossover up.
        let crossover = |concurrent| {
            (384..1 << 16)
                .step_by(64)
                .find(|&r| is_cp(select_prefill(1, r, concurrent, None, SMS).0))
        };
        let (alone, forked) = (crossover(None).unwrap(), crossover(Some(900)).unwrap());
        assert!(alone < forked, "{alone} {forked}");
    }

    #[test]
    fn select_prefill_forced() {
        for t in [Chunked, FlashInfer { v_split: 1 }, FlashInfer { v_split: 2 }] {
            assert_eq!(select_prefill(3, 100, None, Some(t), SMS), (t, PrefillPlan::default()));
            assert_eq!(
                select_prefill(1, 1 << 16, None, Some(t), SMS),
                (t, PrefillPlan::default())
            );
        }
        // A v_split the kernel set does not have: the FlashInfer choice.
        assert!(matches!(
            select_prefill(1, 100, None, Some(FlashInfer { v_split: 3 }), SMS).0,
            FlashInfer { v_split: 1 | 2 }
        ));
    }

    #[test]
    fn cp_cost_v_split() {
        // 3 segments of 1000 / 3 rows on 212 SMs: phase A (3 sequences) and C (2) fit one wave either way, v_split 2
        // is cheaper per wave.
        let (us, v_split_a, v_split_c) = cp_cost(3, 1000.0, 212);
        let wave2 = 8.6 + 0.0191 * 1000.0 / 3.0;
        assert_eq!((v_split_a, v_split_c), (2, 2));
        assert!((us - (CP_FI_SCALE * 2.0 * wave2 + CP_FIXED_US + CP_STEP_US)).abs() < 1e-9);
        // On 128 SMs phase A takes 1 wave at v_split 1 (96 items) but 2 at v_split 2 (192); phase C 1 either way.
        let (_, v_split_a, v_split_c) = cp_cost(3, 1000.0, 128);
        assert_eq!((v_split_a, v_split_c), (1, 2));
    }

    #[test]
    fn ws_layout_regions() {
        const TM: usize = 1000;
        for fi_tm in [None, Some(TM)] {
            for num_seqs in [0, 1, 2, 16, 17, 64] {
                for num_rows in [0, 1, 63, 64, 128, 1000, 8192] {
                    let l = ws_layout(num_seqs, num_rows, fi_tm);
                    assert_eq!(l.fi, fi_tm.is_some() && num_seqs <= FI_MAX_SEQS);
                    let offs = [
                        l.wq, l.wk, l.wv, l.wg, l.wb, l.wa, l.c_t, l.c_a, l.cgc, l.cbeta, l.fm, l.omap, l.ows, l.fi_tm,
                        l.cp_meta, l.cp_pool, l.total,
                    ];
                    assert!(offs.iter().all(|o| o % 256 == 0));
                    // Negative sizes are 0.
                    let z = ws_layout(-num_seqs - 1, -num_rows - 1, fi_tm);
                    assert_eq!(z.total, ws_layout(0, 0, fi_tm).total);
                    // At most num_seqs sequences and num_rows rows fit the advertised size.
                    let max = max_workspace_bytes(num_seqs, num_rows, fi_tm);
                    for m in 0..=num_seqs {
                        for r in [0, num_rows / 2, num_rows] {
                            assert!(
                                ws_layout(m, r, fi_tm).total <= max,
                                "{m} x {r} > {num_seqs} x {num_rows}"
                            );
                        }
                    }
                }
            }
        }
        // Crossing FI_MAX_SEQS drops the FlashInfer regions.
        assert!(ws_layout(16, 8192, Some(TM)).total > ws_layout(17, 8192, Some(TM)).total);
    }

    #[test]
    fn conv_tactics_names_unique() {
        let names: std::collections::BTreeSet<_> = CONV_TACTICS.iter().map(|t| t.name).collect();
        assert_eq!(names.len(), CONV_TACTICS.len());
    }

    #[test]
    fn conv_tactics_covers_domain() {
        for fi in [false, true] {
            for tile_log in 2..=CONV_MAX_TILE_LOG {
                let t = select_conv(fi, tile_log);
                assert_eq!(t.fi, fi);
                assert!(tile_log <= t.max_tile_log, "{}", t.name);
            }
        }
    }

    #[test]
    fn conv_tactics_boundaries() {
        for fi in [false, true] {
            for tile_log in 2..=CONV_MAX_TILE_LOG {
                let t = select_conv(fi, tile_log);
                assert_eq!(t.name.ends_with("ring6"), tile_log <= 3, "{}", t.name);
            }
        }
    }

    #[test]
    fn conv_tactics_reachable() {
        for t in CONV_TACTICS {
            assert_eq!(select_conv(t.fi, t.max_tile_log).name, t.name);
        }
    }

    #[test]
    fn chunk_state_tactics_names_unique() {
        let names: std::collections::BTreeSet<_> = CHUNK_STATE_TACTICS.iter().map(|t| t.name).collect();
        assert_eq!(names.len(), CHUNK_STATE_TACTICS.len());
    }

    #[test]
    fn chunk_state_tactics_covers_domain() {
        for num_seqs in [1, 2, 16, 1 << 20] {
            for sms in [0, 1, 128, 212] {
                let t = select_chunk_state(num_seqs, sms);
                assert_eq!(t.one_wave, num_seqs * 128 <= i64::from(sms), "{}", t.name);
            }
        }
    }

    #[test]
    fn chunk_state_tactics_boundaries() {
        // One CTA per SM: num_seqs * 128 CTAs <= SMs.
        assert_eq!(select_chunk_state(1, 128).name, "chunk_state_na2");
        assert_eq!(select_chunk_state(1, 127).name, "chunk_state_na1");
        assert_eq!(select_chunk_state(2, 212).name, "chunk_state_na1");
    }

    #[test]
    fn chunk_state_tactics_reachable() {
        for t in CHUNK_STATE_TACTICS {
            let sms = if t.one_wave { 128 } else { 1 };
            assert_eq!(select_chunk_state(1, sms).name, t.name);
        }
    }

    #[test]
    fn step_tactics_names_unique() {
        let names = [CHUNK_PREP_TACTIC.name, CP_PREP_TACTIC.name, CP_COMBINE_TACTIC.name];
        assert_eq!(
            names.iter().collect::<std::collections::BTreeSet<_>>().len(),
            names.len()
        );
    }
}
