// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Die-aware paged decode / MTP verify over FP8 KV, optionally with V from the FP4-V side pool ([`decode_dl`]), and
//! over the RubiKV compressed storage ([`decode_dl_rk`]): a persistent tcgen05 kernel that reads the KV pools through
//! host-encoded TMA tensor maps (one encode per launch, no allocation).
//!
//! Kernels: cubin `attn_dl` (`csrc/attn/attn_dl.cu`; adapts Kernel Factory decode candidate 34c2c89d, Apache-2.0).
use std::ffi::c_int;
use std::sync::LazyLock;

use super::{
    check_seq_dims, scale_log2, PagedSeqs, RkKv, DECODE_DL_MAX_CHUNKS_PER_SM, DECODE_DL_MAX_Q_LEN,
    DECODE_DL_MAX_TOKENS, DL_COUNTER_OFFSET, GROUP, HEAD_DIM, MAX_SEQS, NUM_KV_HEADS, PAGE_TOKENS, RK_PAGE_BYTES,
    RK_SINKS, RK_SLAB_BYTES, SCRATCH_OFFSET,
};
use crate::common::{cuda, ensure, sm_count};
use crate::cubins::k::attn_dl;
use crate::cubins::{FuncAttr, Kernel};
use crate::ffi::*;
use crate::launch::{dim1, launch, LaunchConfig};
use crate::{DevPtr, Error, Result, Stream};

// ---- Public types ---------------------------------------------------------------------------------------------------

/// Arguments of [`decode_dl`].
#[derive(Clone, Copy, Debug)]
pub struct DecodeDlArgs {
    pub out: DevPtr,
    pub q_fp8: DevPtr,
    pub kv_cache: DevPtr,
    pub num_pages: i64,
    pub v4: Option<DevPtr>,
    pub seqs: PagedSeqs,
    pub sm_die: Option<DevPtr>,
    pub num_seqs: i64,
    pub num_tokens: i64,
    pub max_q_len: i64,
    pub die_split_page: i64,
    pub chunks_per_sm: i64,
    pub steal: bool,
    pub softmax_scale: f32,
    pub workspace: DevPtr,
    pub workspace_bytes: usize,
}

/// Arguments of [`decode_dl_rk`].
#[derive(Clone, Copy, Debug)]
pub struct DecodeDlRkArgs {
    pub out: DevPtr,
    pub q_fp8: DevPtr,
    pub kv: RkKv,
    pub seqs: PagedSeqs,
    pub slots: DevPtr,
    pub sm_die: Option<DevPtr>,
    pub num_seqs: i64,
    pub num_tokens: i64,
    pub max_q_len: i64,
    pub chunks_per_sm: i64,
    pub softmax_scale: f32,
    pub workspace: DevPtr,
    pub workspace_bytes: usize,
}

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// Partial rows per stream: q row i x head in group.
const ROWS: usize = (DECODE_DL_MAX_Q_LEN * GROUP) as usize;
/// Threads of the FP8 and RubiKV tactics of attn_dl_kernel: 8 softmax warps, producer, MMA issuer (device: `kThreads`).
pub(crate) const ATTN_DL_THREADS: u32 = 320;
/// Threads of the FP4-V tactic: + the V4 scale warp (device: `kThreadsV4`).
pub(crate) const ATTN_DL_V4_THREADS: u32 = 352;
const STAGE_BYTES: usize = 32768;
const STAGES: usize = 6;
/// RubiKV: 9 stages of 21 KiB in the same ring (more compressed items in flight); the barrier space is sized for it.
const MAX_STAGES: usize = 9;
/// Rows of 256 B of one K or V part of a compressed slab (the compressed pool's tensor-map box).
const CMP_ROWS: usize = 21504 / 256;
const _: () = assert!(RK_PAGE_BYTES == 2 * RK_SLAB_BYTES && RK_SLAB_BYTES == 2 * CMP_ROWS * 256);
/// Few-decoder kernel from this many CTAs per split stream (wide merge cuts) (device: `kWideMin`).
pub(crate) const WIDE_MIN: i64 = 8;
/// FP4-V tactic: K slots (4 x 32 KiB) and V^T slots (4 x 16 KiB) fill the stage ring; scale slots (8 x 512 B), their
/// barriers (three per slot: copied, prepared by the scale warp, read by the softmax) and the 11-warp scan scratch
/// are a tail after the layout of the other tactics.
const V4_K_SLOTS: usize = 4;
const V4_V_SLOTS: usize = 4;
const V4_SC_SLOTS: usize = 8;
const _: () = assert!(V4_K_SLOTS + V4_V_SLOTS <= MAX_STAGES);
const _: () = assert!(V4_K_SLOTS * STAGE_BYTES + V4_V_SLOTS * 16384 <= STAGES * STAGE_BYTES);
const SEG_RING: usize = 8;
const MERGE_RING: usize = 8;
/// Partial slot: O fp32 [ROWS][HEAD_DIM], then m [ROWS], l [ROWS] (device: `kSlotFloats`).
pub(crate) const SLOT_FLOATS: usize = ROWS * HEAD_DIM as usize + 2 * ROWS;
/// Diagnostics: die::MAX_SMS x 26 u64 timestamps per CTA (device: `kTraceOffset`).
pub(crate) const TRACE_OFFSET: usize = DL_COUNTER_OFFSET + 32768;
// Shared memory (offsets from a 1024-byte aligned base).
const SM_INCL: usize = STAGES * STAGE_BYTES;
const SM_KV: usize = SM_INCL + 2 * MAX_SEQS as usize * 4;
const SM_QI: usize = SM_KV + MAX_SEQS as usize * 4;
const SM_CNT: usize = SM_QI + MAX_SEQS as usize * 4;
const SM_MERGE: usize = SM_CNT + 2 * MAX_SEQS as usize * 2;
const ML_BYTES: usize = 2 * ROWS * 4;
const SM_MX: usize = SM_MERGE + MERGE_RING * ML_BYTES;
const SM_LP: usize = SM_MX + 2048;
const SM_SEG: usize = SM_LP + 1024;
const SM_BAR: usize = SM_SEG + SEG_RING * 64;
const NUM_BARS: usize = 2 * MAX_STAGES + 2 + 2 + 3 + 2 * SEG_RING + MERGE_RING;
const SM_SCAL: usize = SM_BAR + NUM_BARS * 8;
const SM_DIE: usize = SM_SCAL + 128;
const SM_END: usize = SM_DIE + crate::die::MAX_SMS as usize;
/// Dynamic shared memory of the FP8 and RubiKV tactics of attn_dl_kernel (+ alignment slack) (device: `kSmBytes`).
pub(crate) const ATTN_DL_SMEM_BYTES: u32 = (SM_END + 1024) as u32;
const _: () = assert!(ATTN_DL_SMEM_BYTES <= 227 * 1024);
/// ... of the FP4-V tactic: + its tail (scale slots, their barriers, the scan scratch) (device: `kSmBytesV4`).
pub(crate) const ATTN_DL_V4_SMEM_BYTES: u32 =
    (SM_END.next_multiple_of(128) + V4_SC_SLOTS * 512 + 3 * V4_SC_SLOTS * 8 + 128 + 1024) as u32;
const _: () = assert!(ATTN_DL_V4_SMEM_BYTES <= 227 * 1024);

/// attn_dl_kernel's `Params` (by value after the three tensor maps).
#[repr(C)]
pub(crate) struct Params {
    pub out: DevPtr,
    pub q: DevPtr,
    pub page_table: DevPtr,
    pub pt_stride: i64,
    pub kv_lens: DevPtr,
    pub cu_q: DevPtr,
    pub sm_die: DevPtr,
    pub part: DevPtr,
    pub ctr: DevPtr,
    pub trace: DevPtr,
    pub scale_log2: f32,
    pub num_seqs: c_int,
    pub chunks_per_sm: c_int,
    pub steal: c_int,
    pub die_split: c_int,
    /// RubiKV: the compressed pool; FP4-V: the side pool (the kernel's `union { rk_pages; v4; }`).
    pub rk_pages: DevPtr,
    pub slots: DevPtr,
    pub win_pt: DevPtr,
}

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// The KV storage an attn_dl_kernel tactic reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DlKv {
    /// FP8 pages ([`decode_dl`]).
    Fp8,
    /// FP8 K, V from the FP4-V side pool ([`decode_dl`] with `v4`; sm_107a bundles only).
    Fp4V,
    /// RubiKV storage ([`decode_dl_rk`]; sm_107a bundles only).
    Rk,
}

/// One instantiation of attn_dl_kernel<FEW, RK, V4>.
#[derive(Debug)]
pub(crate) struct DecodeDlTactic {
    /// Stable name (tests, Debug).
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    pub kernel: Kernel,
    pub threads: u32,
    /// Dynamic shared memory.
    pub smem_bytes: u32,
    pub kv: DlKv,
    /// Few-decoder tactic: wide merge cuts (the stream's merge is cut into column blocks and row ranges merged by
    /// per-thread L2 loads), merged in another order than the many-decoder tactic (rounding).
    pub few: bool,
}

impl DecodeDlTactic {
    /// Serves a KV layout other than the default FP8 one ([`crate::attn::kv_format_kernel`]).
    pub(crate) fn kv_format(&self) -> bool {
        self.kv != DlKv::Fp8
    }
}

/// The tactics of [`decode_dl`] and [`decode_dl_rk`]. FP8 and FP4-V always run the many-decoder tactic (full-width
/// merges: the outputs of every batch size stay those of the former single-tactic kernel).
pub(crate) const DECODE_DL_TACTICS: &[DecodeDlTactic] = &[
    DecodeDlTactic {
        name: "fp8",
        kernel: attn_dl::ATTN_DL_KERNEL_FALSE_FALSE_FALSE,
        threads: ATTN_DL_THREADS,
        smem_bytes: ATTN_DL_SMEM_BYTES,
        kv: DlKv::Fp8,
        few: false,
    },
    DecodeDlTactic {
        name: "rk",
        kernel: attn_dl::ATTN_DL_KERNEL_FALSE_TRUE_FALSE,
        threads: ATTN_DL_THREADS,
        smem_bytes: ATTN_DL_SMEM_BYTES,
        kv: DlKv::Rk,
        few: false,
    },
    DecodeDlTactic {
        name: "rk_few",
        kernel: attn_dl::ATTN_DL_KERNEL_TRUE_TRUE_FALSE,
        threads: ATTN_DL_THREADS,
        smem_bytes: ATTN_DL_SMEM_BYTES,
        kv: DlKv::Rk,
        few: true,
    },
    DecodeDlTactic {
        name: "fp4v",
        kernel: attn_dl::ATTN_DL_KERNEL_FALSE_FALSE_TRUE,
        threads: ATTN_DL_V4_THREADS,
        smem_bytes: ATTN_DL_V4_SMEM_BYTES,
        kv: DlKv::Fp4V,
        few: false,
    },
];

/// The tactic for `kv` with `num_seqs` (>= 1) sequences on `sms` SMs. RubiKV batches small enough that a wide cut
/// holds even with all 2 num_seqs streams split ((sms + num_seqs) / (2 num_seqs) >= WIDE_MIN, the kernel's
/// dl_merge_cut share) run the few-decoder tactic; larger batches keep the full-width cuts whatever their lengths.
fn select_decode_dl(kv: DlKv, num_seqs: i64, sms: i32) -> &'static DecodeDlTactic {
    let few = kv == DlKv::Rk && (i64::from(sms) + num_seqs) / (2 * num_seqs) >= WIDE_MIN;
    DECODE_DL_TACTICS
        .iter()
        .find(|t| t.kv == kv && t.few == few)
        .expect("a decode_dl tactic")
}

/// Pushes the maximum dynamic shared memory of every [`DECODE_DL_TACTICS`] kernel.
pub(super) fn func_attrs(out: &mut Vec<FuncAttr>) {
    for t in DECODE_DL_TACTICS {
        out.push(FuncAttr::max_dynamic_smem(t.kernel, t.smem_bytes));
    }
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Workspace bytes for the shapes of [`decode_dl`] / [`decode_dl_rk`] with up to `max_seqs` sequences (clamped to
/// `1..=`[`MAX_SEQS`]) on the current device (an attention workspace, [`workspace_bytes`](super::workspace_bytes) /
/// [`workspace_init`](super::workspace_init), of at least this size).
pub fn decode_dl_workspace_bytes(max_seqs: i64) -> usize {
    SCRATCH_OFFSET
        + partial_bytes(
            max_seqs.clamp(1, MAX_SEQS),
            DECODE_DL_MAX_CHUNKS_PER_SM,
            sm_count().unwrap_or(0),
        )
}

/// Whether engines run die-aware decode attention ([`decode_dl`] on die-localized KV pools) on this build's GPU: on
/// sm_107a (Rubin), where each die streaming its own HBM beats interleaved reads. Not on sm_103a (GB300): the kernel
/// runs there (K = 32 FP8 MMAs) at about trtllm-gen's speed, since interleaved reads already reach ~7.3 TB/s, and an
/// engine with it served no faster.
pub const fn die_attn_pays() -> bool {
    crate::cubins::BUNDLE_SM == 107
}

/// Die-aware decode / MTP verify: the computation of [`decode`](super::decode) for q_len <= [`DECODE_DL_MAX_Q_LEN`],
/// with a persistent grid (one CTA per SM) that splits the KV of every (sequence, kv head) on the device from kv_lens
/// (graph replays with any lengths stay balanced; no kv_skew or max_kv_len hint, any batch order).
/// - `sm_die`: device SM -> die table from [`die::probe`](crate::die::probe): die-local mode, where the KV pages are in
///   die-localized memory (e.g. one pool with die 0's pages in its first half and die 1's in the second) placed as
///   `die_split_page` says; each die's SMs read only their die's pages. A page on the other die is still read
///   correctly (remotely). None: one work queue for all SMs (interleaved KV).
/// - `die_split_page`: with `sm_die`: 0 = striped placement, page p of every sequence (its page_table[b][p]) expected
///   on die p % 2 (every step's KV balanced between the dies whatever the batch); > 0 = per-sequence placement, the
///   whole sequence on the die of its first page (pages >= die_split_page on die 1). Ignored without `sm_die`.
/// - `chunks_per_sm`: work chunks per SM of a die: each die's pages are cut into chunks of equal size taken from a
///   per-die queue; more chunks balance better and write more partials.
/// - `steal`: a CTA whose die queue is empty takes the other die's remaining chunks (remote reads).
/// - `softmax_scale`: the model's [`SOFTMAX_SCALE`](super::SOFTMAX_SCALE), or a RubiKV recipe's (q'' queries).
/// - `v4`: the FP4-V side pool of this layer (`--kv-dtype fp8_k8v4pt`; the same page ids as `kv_cache`, written by
///   [`prep`](fn@super::prep) with its `v4_cache`): V is read from there instead of the FP8 pool (K still from
///   `kv_cache`), the per-token V scale folded into P (power-of-two block scale per 32 tokens of a row, block-scaled
///   e4m3 x e2m1 MMA). sm_107a bundles only.
///
/// Output rows of sequences with q_len 0 or kv_len 0 are not written. All CTAs of the grid must become resident (split
/// streams are merged at the end by CTAs that wait for pieces still in flight on other CTAs).
/// Numerics: P keeps ~8 significant bits (hi/lo e4m3 split; with `v4` P' = P x V scale / 2^E, rounded once to e4m3),
/// V and Q are as stored; rows of split streams are merged in a fixed order (bitwise reproducible for the same lengths,
/// die table, placement and chunks_per_sm).
/// PDL: cu_seqlens_q, kv_lens and (die_split_page > 0) each sequence's first page_table entry are read before
/// griddepcontrol.wait (L2 loads): they must be step metadata, not written by the launch's immediate predecessor.
///
/// # Shapes
/// - `out`: `[num_tokens, OUT_DIM]` bf16, 16-byte aligned
/// - `q_fp8`: `[num_tokens, NUM_Q_HEADS, HEAD_DIM]` e4m3, 16-byte aligned
/// - `kv_cache`: `[num_pages, PAGE_BYTES]` u8 (layout: area doc), 128-byte aligned; `num_pages` in `1..=i32::MAX`
/// - `v4`: `[num_pages, V4PT_PAGE_BYTES]` u8, 128-byte aligned
/// - `seqs`: [`PagedSeqs`]
/// - `sm_die`: `[die::MAX_SMS]` u8 ([`die::probe`](crate::die::probe))
/// - `num_seqs` in `0..=`[`MAX_SEQS`]; `num_tokens` in `0..=`[`DECODE_DL_MAX_TOKENS`] (>= 1 when `num_seqs` >= 1);
///   `max_q_len` in `1..=`[`DECODE_DL_MAX_Q_LEN`]
/// - `die_split_page` in `0..num_pages`; `chunks_per_sm` in `1..=`[`DECODE_DL_MAX_CHUNKS_PER_SM`]; `softmax_scale` > 0
/// - `workspace`: `[workspace_bytes]` u8, 256-byte aligned, an initialized attention workspace, `workspace_bytes` >=
///   [`decode_dl_workspace_bytes`]`(num_seqs)`
/// - the device: at most [`die::MAX_SMS`](crate::die::MAX_SMS) SMs
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn decode_dl(args: &DecodeDlArgs, stream: Stream) -> Result<()> {
    const OP: &str = "attn::decode_dl";
    decode_dl_impl(OP, args, false, stream)
}

/// [`decode_dl`] over the single store (`--kv-dtype fp8_k8v4pt_single`, area doc: Layouts): `kv_cache` is the K pool
/// (`[num_pages, K8_PAGE_BYTES]`, K rows of HEAD_DIM bytes) and `v4` (required) the FP4-V side pool; the kernel is
/// [`decode_dl`]'s FP4-V tactic (only its K tensor map differs), so outputs equal [`decode_dl`]'s over an FP8 pool
/// holding the same K bytes and the same side pool, bitwise.
///
/// # Shapes
/// - as [`decode_dl`], except `kv_cache`: `[num_pages, K8_PAGE_BYTES]` u8, 128-byte aligned; `v4` required
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn decode_dl_k8v4(args: &DecodeDlArgs, stream: Stream) -> Result<()> {
    const OP: &str = "attn::decode_dl_k8v4";
    ensure!(args.v4.is_some(), Error::invalid_arg(OP, "v4 (the FP4-V side pool) required"));
    decode_dl_impl(OP, args, true, stream)
}

/// [`decode_dl`] (`k_only` false: kv_cache in the FP8 K | V layout) and [`decode_dl_k8v4`] (`k_only`: the K pool).
///
/// # Safety
/// As [`decode_dl`]: every device array is valid for its shapes in the current context, and `stream` is a valid stream
/// of that context.
unsafe fn decode_dl_impl(op: &'static str, a: &DecodeDlArgs, k_only: bool, stream: Stream) -> Result<()> {
    check_dims(
        op,
        a.num_seqs,
        a.num_tokens,
        a.max_q_len,
        a.chunks_per_sm,
        a.softmax_scale,
    )?;
    ensure!(
        (1..=i64::from(i32::MAX)).contains(&a.num_pages) && a.die_split_page >= 0,
        Error::invalid_arg(op, "num_pages in 1..=i32::MAX, die_split_page >= 0")
    );
    if a.num_seqs == 0 {
        return Ok(());
    }
    ensure!(
        !a.kv_cache.is_null()
            && a.die_split_page < a.num_pages
            && a.kv_cache.is_aligned(128)
            && a.v4.is_none_or(|p| p.is_aligned(128)),
        Error::invalid_arg(
            op,
            "kv_cache non-null (128-byte aligned), v4 (128-byte aligned), die_split_page < num_pages"
        )
    );
    let sms = check_arrays(
        op,
        a.out,
        a.q_fp8,
        &a.seqs,
        a.num_seqs,
        a.num_tokens,
        a.chunks_per_sm,
        a.workspace,
        a.workspace_bytes,
    )?;
    ensure!(
        a.v4.is_none() || crate::cubins::BUNDLE_SM == 107,
        Error::unsupported(
            op,
            "the FP4-V side pool (v4) needs an sm_107a bundle (packed e2m1 K = 64 MMAs)"
        )
    );
    let tactic = select_decode_dl(if a.v4.is_some() { DlKv::Fp4V } else { DlKv::Fp8 }, a.num_seqs, sms);
    // The FP4-V tactic loads only the K chunks 0, 1 of a row through this map: K | V rows (4 chunks) or K rows (2).
    let row_chunks = if k_only { 2 } else { 4 };
    let map = pool_map(op, a.kv_cache, a.num_pages, PAGE_TOKENS as usize, row_chunks, 2)?;
    let mut prm = common_params(
        a.out,
        a.q_fp8,
        &a.seqs,
        a.sm_die,
        a.num_seqs,
        a.chunks_per_sm,
        a.softmax_scale,
        a.workspace,
    );
    prm.steal = c_int::from(a.steal);
    prm.die_split = a.die_split_page as c_int;
    // The kernel's `v4` (FP4-V side pool) shares this field.
    prm.rk_pages = DevPtr::from(a.v4);
    // Max dynamic shared memory: func_attrs, at load.
    let cfg = LaunchConfig::pdl(dim1(sms as u32), dim1(tactic.threads), tactic.smem_bytes, stream);
    cuda(op, launch!(tactic.kernel, &cfg; map, map, map, prm))
}

/// Die-aware decode / MTP verify over the RubiKV compressed storage (area doc: Layouts): [`decode_dl`]'s computation
/// with q_fp8 = q'' and the keys of each sequence from sinks / compressed pages / window pages (slots[b]: the
/// sequence's sinks; `seqs.page_table`: compressed pages, read for blocks below ws(p0) / 128 only;
/// `kv.win_page_table`: the window pages, same rows and stride). `softmax_scale`: the recipe layer's. Striped die
/// placement (`sm_die`: [`die::probe`](crate::die::probe)'s table, or None: one queue), no stealing. Small batches run
/// the few-decoder tactic (`DECODE_DL_TACTICS`). Block-scaled E2M3 / E2M1 MMAs (kind::mxf8f6f4, K = 64): Rubin
/// (sm_107) only.
///
/// Requirements beyond [`decode_dl`]'s: every compressed unit read is encoded, every window page row read below kv_len
/// finite (window codes), the sinks of sequences with ws > 0 written. The two share the workspace's counters and
/// partials and never run concurrently on one workspace.
///
/// # Shapes
/// - `out`, `q_fp8`, `seqs`, `sm_die`, `num_seqs`, `num_tokens`, `max_q_len`, `chunks_per_sm`, `softmax_scale`,
///   `workspace`: as [`decode_dl`]
/// - `kv`: [`RkKv`]: `pages` 16-byte aligned, `window` and `sinks` 128-byte aligned; `kv.num_pages` and
///   `kv.num_win_pages` in `1..=i32::MAX`, `kv.num_slots` >= 1
/// - `slots`: `[num_seqs]` i32
/// - the device: an sm_107 (Rubin) bundle, at most [`die::MAX_SMS`](crate::die::MAX_SMS) SMs
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
/// With PDL on, the launch's immediate predecessor on `stream` is not an attn_dl launch ([`decode_dl`],
/// `decode_dl_rk`) on the same workspace: the kernel claims its first chunk on the workspace's DL counters before its
/// PDL wait (csrc/common/pdl.cuh, exception "DL chunk claim"), while such a predecessor's claims and counter reset
/// could still be in flight. Put a kernel that waits before it triggers in between (serving: prep_rk; timing loops: a
/// copy).
pub unsafe fn decode_dl_rk(args: &DecodeDlRkArgs, stream: Stream) -> Result<()> {
    const OP: &str = "attn::decode_dl_rk";
    let a = args;
    let kv = &a.kv;
    check_dims(
        OP,
        a.num_seqs,
        a.num_tokens,
        a.max_q_len,
        a.chunks_per_sm,
        a.softmax_scale,
    )?;
    ensure!(
        (1..=i64::from(i32::MAX)).contains(&kv.num_pages)
            && (1..=i64::from(i32::MAX)).contains(&kv.num_win_pages)
            && kv.num_slots >= 1,
        Error::invalid_arg(
            OP,
            "kv.num_pages and kv.num_win_pages in 1..=i32::MAX, kv.num_slots >= 1"
        )
    );
    if a.num_seqs == 0 {
        return Ok(());
    }
    ensure!(
        !a.slots.is_null()
            && !kv.pages.is_null()
            && !kv.window.is_null()
            && !kv.win_page_table.is_null()
            && !kv.sinks.is_null()
            && kv.pages.is_aligned(16)
            && kv.window.is_aligned(128)
            && kv.sinks.is_aligned(128),
        Error::invalid_arg(
            OP,
            "slots, window page table non-null, kv pages (16-byte aligned), window and sinks (128-byte aligned) \
             non-null"
        )
    );
    let sms = check_arrays(
        OP,
        a.out,
        a.q_fp8,
        &a.seqs,
        a.num_seqs,
        a.num_tokens,
        a.chunks_per_sm,
        a.workspace,
        a.workspace_bytes,
    )?;
    ensure!(
        crate::cubins::BUNDLE_SM == 107,
        Error::unsupported(OP, "RubiKV attention needs the sm_107 (Rubin) bundle")
    );
    let tactic = select_decode_dl(DlKv::Rk, a.num_seqs, sms);
    let win = pool_map(OP, kv.window, kv.num_win_pages, PAGE_TOKENS as usize, 4, 1)?;
    let sinks = pool_map(OP, kv.sinks, kv.num_slots, RK_SINKS as usize, 4, 1)?;
    let cmp = rows_map(OP, kv.pages, kv.num_pages * NUM_KV_HEADS * 2 * CMP_ROWS as i64)?;
    let mut prm = common_params(
        a.out,
        a.q_fp8,
        &a.seqs,
        a.sm_die,
        a.num_seqs,
        a.chunks_per_sm,
        a.softmax_scale,
        a.workspace,
    );
    prm.rk_pages = kv.pages;
    prm.slots = a.slots;
    prm.win_pt = kv.win_page_table;
    let cfg = LaunchConfig::pdl(dim1(sms as u32), dim1(tactic.threads), tactic.smem_bytes, stream);
    cuda(OP, launch!(tactic.kernel, &cfg; win, sinks, cmp, prm))
}

/// The dimension checks both operations share.
fn check_dims(
    op: &'static str,
    num_seqs: i64,
    num_tokens: i64,
    max_q_len: i64,
    chunks_per_sm: i64,
    softmax_scale: f32,
) -> Result<()> {
    check_seq_dims(
        op,
        num_seqs,
        num_tokens,
        max_q_len,
        DECODE_DL_MAX_TOKENS,
        DECODE_DL_MAX_Q_LEN,
    )?;
    ensure!(
        (1..=DECODE_DL_MAX_CHUNKS_PER_SM).contains(&chunks_per_sm) && softmax_scale > 0.0,
        Error::invalid_arg(
            op,
            format!("chunks_per_sm in 1..={DECODE_DL_MAX_CHUNKS_PER_SM}, softmax_scale > 0")
        )
    );
    Ok(())
}

/// The pointer and workspace checks both operations share (a launch with sequences); the SM count.
#[allow(clippy::too_many_arguments)]
fn check_arrays(
    op: &'static str,
    out: DevPtr,
    q_fp8: DevPtr,
    seqs: &PagedSeqs,
    num_seqs: i64,
    num_tokens: i64,
    chunks_per_sm: i64,
    workspace: DevPtr,
    workspace_bytes: usize,
) -> Result<i32> {
    seqs.check(op)?;
    ensure!(
        num_tokens >= 1
            && !out.is_null()
            && !q_fp8.is_null()
            && q_fp8.is_aligned(16)
            && out.is_aligned(16)
            && workspace.is_aligned(256),
        Error::invalid_arg(
            op,
            "num_tokens >= 1, out, q_fp8 (16-byte aligned) non-null, workspace 256-byte aligned"
        )
    );
    let sms = sm_count().map_err(|r| Error::cuda(op, r))?;
    ensure!(
        i64::from(sms) <= crate::die::MAX_SMS,
        Error::unsupported(op, format!("{sms} SMs, at most {}", crate::die::MAX_SMS))
    );
    let need = SCRATCH_OFFSET + partial_bytes(num_seqs, chunks_per_sm, sms);
    ensure!(
        !workspace.is_null() && workspace_bytes >= need,
        Error::workspace(op, format!("{need} bytes needed, {workspace_bytes} given"))
    );
    Ok(sms)
}

/// Partial slots: per die R_d + 2 x sequences (R_0 + R_1 <= chunks_per_sm x SMs).
fn partial_bytes(num_seqs: i64, chunks_per_sm: i64, sms: i32) -> usize {
    (chunks_per_sm * i64::from(sms) + 4 * num_seqs) as usize * SLOT_FLOATS * 4
}

/// C atoi: leading whitespace, optional sign, decimal digits.
fn atoi(s: &str) -> i64 {
    let s = s.trim_start_matches([' ', '\t', '\n', '\x0b', '\x0c', '\r']);
    let (neg, digits) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let mut v: i64 = 0;
    for c in digits.bytes().take_while(u8::is_ascii_digit) {
        v = v.saturating_mul(10).saturating_add(i64::from(c - b'0'));
    }
    if neg {
        -v
    } else {
        v
    }
}

/// Q36K_DL_TRACE=1 (diagnostics): per-CTA timestamps into the workspace header (read once).
static TRACE: LazyLock<bool> = LazyLock::new(|| std::env::var("Q36K_DL_TRACE").is_ok_and(|v| atoi(&v) as c_int > 0));

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// The kernel parameters both operations share (the caller sets `steal`, `die_split` and the KV-format fields).
#[allow(clippy::too_many_arguments)]
fn common_params(
    out: DevPtr,
    q_fp8: DevPtr,
    seqs: &PagedSeqs,
    sm_die: Option<DevPtr>,
    num_seqs: i64,
    chunks_per_sm: i64,
    softmax_scale: f32,
    workspace: DevPtr,
) -> Params {
    Params {
        out,
        q: q_fp8,
        page_table: seqs.page_table,
        pt_stride: seqs.page_table_stride,
        kv_lens: seqs.kv_lens,
        cu_q: seqs.cu_seqlens_q,
        sm_die: DevPtr::from(sm_die),
        part: workspace.add(SCRATCH_OFFSET),
        ctr: workspace.add(DL_COUNTER_OFFSET),
        trace: if *TRACE {
            workspace.add(TRACE_OFFSET)
        } else {
            DevPtr::NULL
        },
        scale_log2: scale_log2(softmax_scale),
        num_seqs: num_seqs as c_int,
        chunks_per_sm: chunks_per_sm as c_int,
        steal: 0,
        die_split: 0,
        rk_pages: DevPtr::NULL,
        slots: DevPtr::NULL,
        win_pt: DevPtr::NULL,
    }
}

/// A pool of pages of `rows` token rows of `row_chunks` 128-byte column chunks per kv head ([2 kv head][rows][row]:
/// today's FP8 page format K 256 | V 256 = chunks K0 K1 V0 V1, or the single store's K pool, K0 K1) as a 5-D tensor:
/// [128 B column][token][column chunk][kv head][page], boxes of `rows` tokens x `chunks` column chunks (128B swizzle:
/// one box lands MMA-ready in a stage).
///
/// # Safety
/// As [`decode_dl`]: every device array is valid for its shapes in the current context, and `stream` is a valid stream
/// of that context.
unsafe fn pool_map(
    op: &'static str,
    base: DevPtr,
    num_pages: i64,
    rows: usize,
    row_chunks: u32,
    chunks: u32,
) -> Result<CUtensorMap> {
    let mut map = CUtensorMap::default();
    let row_bytes = 128 * row_chunks as usize;
    let dims: [u64; 5] = [128, rows as u64, u64::from(row_chunks), 2, num_pages as u64];
    let strides: [u64; 4] = [
        row_bytes as u64,
        128,
        (rows * row_bytes) as u64,
        (rows * row_bytes * NUM_KV_HEADS as usize) as u64,
    ];
    let boxd: [u32; 5] = [128, rows as u32, chunks, 1, 1];
    let es: [u32; 5] = [1; 5];
    cuda(
        op,
        cuTensorMapEncodeTiled(
            &mut map,
            CU_TENSOR_MAP_DATA_TYPE_UINT8,
            5,
            base.as_ptr(),
            dims.as_ptr(),
            strides.as_ptr(),
            boxd.as_ptr(),
            es.as_ptr(),
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        ),
    )?;
    Ok(map)
}

/// The compressed pool as [rows][256 B], boxes of CMP_ROWS rows (one K or V part of a slab, 21,504 B; no swizzle: the
/// slab's planes are laid out MMA-ready).
///
/// # Safety
/// As [`decode_dl_rk`]: every device array is valid for its shapes in the current context, and `stream` is a valid
/// stream of that context.
unsafe fn rows_map(op: &'static str, base: DevPtr, rows: i64) -> Result<CUtensorMap> {
    let mut map = CUtensorMap::default();
    let dims: [u64; 2] = [256, rows as u64];
    let strides: [u64; 1] = [256];
    let boxd: [u32; 2] = [256, CMP_ROWS as u32];
    let es: [u32; 2] = [1; 2];
    cuda(
        op,
        cuTensorMapEncodeTiled(
            &mut map,
            CU_TENSOR_MAP_DATA_TYPE_UINT8,
            2,
            base.as_ptr(),
            dims.as_ptr(),
            strides.as_ptr(),
            boxd.as_ptr(),
            es.as_ptr(),
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        ),
    )?;
    Ok(map)
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const KVS: [DlKv; 3] = [DlKv::Fp8, DlKv::Fp4V, DlKv::Rk];

    #[test]
    fn decode_dl_tactics_names_unique() {
        for (i, t) in DECODE_DL_TACTICS.iter().enumerate() {
            assert!(DECODE_DL_TACTICS[..i].iter().all(|u| u.name != t.name), "{}", t.name);
        }
    }

    #[test]
    fn decode_dl_tactics_covers_domain() {
        // Every KV storage at every batch size has a tactic, of that storage.
        for kv in KVS {
            for n in 1..=MAX_SEQS {
                assert_eq!(select_decode_dl(kv, n, 160).kv, kv);
            }
        }
    }

    #[test]
    fn decode_dl_tactics_boundaries() {
        // FP8 and FP4-V: the many-decoder tactic at every batch size.
        for n in [1, 2, 100, MAX_SEQS] {
            assert_eq!(select_decode_dl(DlKv::Fp8, n, 160).name, "fp8");
            assert_eq!(select_decode_dl(DlKv::Fp4V, n, 160).name, "fp4v");
        }
        // RubiKV: few-decoder tactic while (sms + n) / (2 n) >= WIDE_MIN.
        assert_eq!(select_decode_dl(DlKv::Rk, 1, 160).name, "rk_few");
        assert_eq!(select_decode_dl(DlKv::Rk, 10, 160).name, "rk_few"); // 170 / 20 = 8
        assert_eq!(select_decode_dl(DlKv::Rk, 11, 160).name, "rk"); // 171 / 22 = 7
        assert_eq!(select_decode_dl(DlKv::Rk, MAX_SEQS, 160).name, "rk");
    }

    #[test]
    fn decode_dl_tactics_reachable() {
        // Every entry reachable; only the FP8 tactic is loaded by default FP8 engines.
        for t in DECODE_DL_TACTICS {
            assert!(
                KVS.iter()
                    .any(|&kv| (1..=MAX_SEQS).any(|n| select_decode_dl(kv, n, 160).name == t.name)),
                "{}",
                t.name
            );
            assert_eq!(t.kv_format(), t.name != "fp8");
        }
    }

    /// The table lists every kernel of the attn_dl cubin (its kernels' KV-format flag and attributes come from it).
    #[test]
    fn decode_dl_tactics_cover_the_cubin() {
        use crate::cubins::{CUBINS, KERNELS};
        let cubin = KERNELS
            .iter()
            .enumerate()
            .filter(|(_, d)| CUBINS[d.cubin].0 == "attn_dl")
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        assert_eq!(cubin.len(), DECODE_DL_TACTICS.len());
        for i in cubin {
            assert!(DECODE_DL_TACTICS.iter().any(|t| t.kernel.0 == i));
        }
    }
}
