// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The work-list planner of the `kf` prefill ([`plan`]): which KV pieces of which (query tile, kv head) items each
//! persistent CTA runs, how the pieces of a split item are merged, and the tactic. Bit-identical to the kernel's
//! Python planner (planner.py): the same IEEE double operations in the same order (no fused multiply-add: Rust never
//! contracts), the same CPython `sum()` (Neumaier) emulation, the same libm calls (`exp`, `log`, `pow`, `sqrt`,
//! `ceil`), and sorts whose comparators are strict total orders (so every correct sort gives the same order).
//! Exception: sm_107a bundles (Rubin) break flat / multicast-pair ties toward flat and skip the medium replay tactics
//! ([`RUBIN`]).
//!
//! Kernels: none of its own (plans the work list of the CuTe DSL kernel set `kf`, `attn/kf.rs`).

use std::cell::RefCell;
use std::cmp::Ordering;

use super::{MERGE_ROW_FIELDS, WORK_ROW_FIELDS};
use crate::attn::{NUM_KV_HEADS, PAGE_TOKENS};

// ---- Public types ---------------------------------------------------------------------------------------------------

/// The work list [`plan`] wrote: its sizes (entries of the four output arrays) and its tactic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Plan {
    /// Work rows (one KV piece of one item each).
    pub num_work_rows: i64,
    /// CTA bin offsets into the work rows, the end entry included.
    pub num_cta_bins: i64,
    /// Merge-task rows (at least 1: an all-zero row when nothing is split).
    pub num_merge_rows: i64,
    /// Merge bin offsets into the merge rows, the end entry included.
    pub num_merge_bins: i64,
    /// Partial slots of the split pieces (at least 1).
    pub num_slots: i64,
    /// Split groups (one per split item; at least 1): two self-resetting counters each.
    pub num_groups: i64,
    /// The kernel set's tactic id.
    pub tactic: i32,
    /// The tactic with FP32 exp / sum math for the same work list (not launched by q36k).
    pub precise_tactic: i32,
    /// Persistent CTAs of the launch.
    pub num_ctas: i64,
    /// 2-CTA pair layout (multicast pairs or the collective tile), else flat.
    pub pair: bool,
}

/// Why [`plan`] wrote no work list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NoPlan {
    /// A length outside `0 <= q_len <= kv_len`, `sms < 1`, or no packing within the planner's bounds.
    Invalid,
    /// Every `q_len` is 0.
    NoWork,
    /// The plan needs more rows or bins than the output arrays hold.
    Capacity,
}

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// Query rows (tokens) of a flat work item: the kernel's 128 MMA rows over [`GROUP`](crate::attn::GROUP) heads.
const Q_TILE_ROWS: i64 = 16;
/// Query rows of a pair work item (two CTAs of [`Q_TILE_ROWS`] each).
const PAIR_Q_TILE_ROWS: i64 = 2 * Q_TILE_ROWS;
/// Column bands a split group's partials are cut into; a merge task owns `MERGE_BANDS / tasks` of them (kernel.py:
/// `NMRG`).
const MERGE_BANDS: i64 = 4;
/// Most partial slots of one plan (kernel.py: `NSLOT_CAP`).
const MAX_SLOTS: i64 = 1520;
/// Work-row fields ([`WORK_ROW_FIELDS`]) the planner reads back: the piece's KV pages, the residual-P mask (the last).
const ROW_NUM_PAGES: usize = 5;
const ROW_MASK: usize = 11;
/// The mask of every work row before [`Planner::plan`] sets the residual-P schedule's (kernel.py `_resid_mask`).
const PLACEHOLDER_MASK: i32 = 7;

// ---- Tactics --------------------------------------------------------------------------------------------------------
// Tactic id = TACTIC_MODE_IDS * mode + kind (+ TACTIC_REPLAY) (+ TACTIC_SET_IDS or 2 * TACTIC_SET_IDS).

/// Ids per mode.
const TACTIC_MODE_IDS: i64 = 10;
/// Modes: flat 128-row tile; 1-CTA multicast pair; the same, deep ring; collective (2-CTA) tile; the same, deep
/// ring; collective tile with the two-tile Q*K^T lead.
const MODE_FLAT: i64 = 0;
const MODE_PAIR: i64 = 1;
const MODE_PAIR_DEEP: i64 = 2;
const MODE_TWO_CTA: i64 = 3;
const MODE_TWO_CTA_DEEP: i64 = 4;
const MODE_TWO_CTA_LEAD: i64 = 5;
/// Kinds: the residual-P schedule; long and very long launches; FP32 exp / sum (precise); the uniform 1-in-5 cadence.
const TACTIC_RESIDUAL: i64 = 0;
const TACTIC_LONG: i64 = 1;
const TACTIC_VERY_LONG: i64 = 2;
const TACTIC_PRECISE: i64 = 3;
const TACTIC_UNIFORM: i64 = 4;
/// Offset of the row-predicated replay tactics.
const TACTIC_REPLAY: i64 = 5;
/// Ids of one tactic set (kernel.py: `NOPS`): the skew-load set (next QK page ahead of the older V page) starts at
/// TACTIC_SET_IDS, the set with half of Q in TMEM at 2 * TACTIC_SET_IDS.
const TACTIC_SET_IDS: i64 = 60;

/// Cost model, in units of one 128-key KV tile: per work item, per split piece, per whole split partial merged, per
/// partial of a merge task's row max / sum pre-pass, per merge task (kernel.py `C_*`).
const COST_ITEM: f64 = 2.5;
const COST_SPLIT: f64 = 0.5;
const COST_MERGE: f64 = 5.0;
const COST_MERGE_PREPASS: f64 = 0.2;
const COST_MERGE_TASK: f64 = 10.0;
/// Extra cost of a KV tile that also runs the residual-P correction, relative to a plain one.
const RESID_ALPHA: f64 = 0.36;
/// Deepest thinning of the residual-P correction (1 in 2^RESID_MAX_K tiles).
const RESID_MAX_K: i64 = 10;
/// Most tiles (fraction) a schedule may correct more densely than the uniform cadence.
const RESID_DENSE_FRAC: f64 = 0.15;
const LN2: f64 = std::f64::consts::LN_2; // 0.6931471805599453
/// Power-law exponents of the residual-P schedule search.
const RESID_EXPONENTS: [f64; 11] = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0];
/// Half-octave scale steps of the schedule search on either side of the reference.
const RESID_SCALE_STEPS: i32 = 40;
/// The schedule's scale is in units of 1/RESID_SCALE_UNIT.
const RESID_SCALE_UNIT: f64 = 16.0;
/// Uniform residual-P cadence (fraction of corrected tiles) of long launches and of the others.
const LONG_UNIFORM_FRAC: f64 = 1.0 / 16.0;
const UNIFORM_FRAC: f64 = 1.0 / 8.0;
/// Query rows of a long launch (half of Q in TMEM, the long kinds, the long uniform cadence).
const LONG_Q_ROWS: i64 = 24 * 1024;
/// Mean query rows per sequence of a very long launch.
const VERY_LONG_MEAN_Q: i64 = 4 * 1024;
/// Most query rows of a skew-load launch.
const SKEW_Q_ROWS: i64 = 2 * 1024;
/// Query rows from which every launch replays row-predicated, and from which a balanced collective-tile launch does.
const REPLAY_Q_ROWS: i64 = 10 * 1024;
const BALANCED_REPLAY_Q_ROWS: i64 = 2 * 1024;
/// The pair layout's makespan, scaled by this, must beat the flat one's (its measured per-tile gain).
const MCAST_TILE_RATIO: f64 = 0.98;
/// KV tiles per CTA pair from which the collective tile runs (deep ring: [`DEEP_TILES_PER_CTA`]).
const TWO_CTA_TILES_PER_CTA: f64 = 1800.0;
/// Rubin (sm_107a bundles) deviates from the reference twice, both measured on VR200. Where the reference runs a 1-CTA
/// multicast pair (modes 1, 2), the flat 128-row tile is 1.5-3% faster at the same numerics (same 1-CTA MMA path), so
/// the pair layout there needs a makespan RUBIN_PAIR_RATIO better than the flat one (the reference picks the pair on
/// every makespan tie); collective-tile launches (modes 3-5) stay as in the reference (the 2-CTA path is the more
/// accurate one on peaked softmax rows). And the row-predicated replay tactics of medium collective-tile launches are
/// ~4% slower than the plain ones (same outputs to within rounding): not used.
const RUBIN: bool = crate::cubins::BUNDLE_SM == 107;
const RUBIN_PAIR_RATIO: f64 = 1.03;
/// Work-weighted mean KV tiles per piece from which the collective tile takes the two-tile lead.
const LEAD_PIECE: f64 = 900.0;
/// KV tiles per CTA pair from which the collective tile runs the deep ring.
const DEEP_TILES_PER_CTA: f64 = 4000.0;
/// Work-weighted mean KV tiles per piece from which a multicast pair runs the deep ring.
const DEEP_PIECE: f64 = 500.0;
/// Smallest chunk (KV pages per piece) of the chunk search.
const MIN_CHUNK: i64 = 80;
/// Acceptance of the dense-wave plan: makespan at most DENSE_WIN of the base plan's, or DENSE_WIN_UNDERFILLED of it
/// when it keeps fewer CTAs busy.
const DENSE_WIN: f64 = 0.99;
const DENSE_WIN_UNDERFILLED: f64 = 0.95;
/// Acceptance of a filler cut: makespan below FILLER_WIN of the best plan's.
const FILLER_WIN: f64 = 0.995;
/// Piece counts of the filler cuts.
const FILLER_PIECES: [i64; 5] = [2, 3, 4, 6, 8];
/// Acceptance of the stream order: makespan at most STREAM_ORDER_LOSS of the plan's, from at least
/// STREAM_ORDER_MIN_STREAMS effective streams, at least halving them.
const STREAM_ORDER_LOSS: f64 = 1.01;
const STREAM_ORDER_MIN_STREAMS: f64 = 4.0;
/// Merge tasks a split group may be reduced by.
const MERGE_TASK_COUNTS: [i64; 3] = [1, 2, 4];
/// The waves of the default search space (r3): the base wave grid 1/4..4, no chunk grid, no dense grid, no filler.
const BASE_WAVES: [f64; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];
const FNV_OFFSET: u64 = 1469598103934665603;
const FNV_PRIME: u64 = 1099511628211;
const INF: f64 = f64::INFINITY;

/// Python's `a // b` (floor division).
fn floor_div(a: i64, b: i64) -> i64 {
    let mut q = a / b;
    if (a % b != 0) && ((a < 0) != (b < 0)) {
        q -= 1;
    }
    q
}

/// CPython 3.12 `sum()` over floats: Neumaier compensated summation.
#[derive(Clone, Copy, Default)]
struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }
    fn get(&self) -> f64 {
        if self.comp != 0.0 && self.comp.is_finite() {
            self.sum + self.comp
        } else {
            self.sum
        }
    }
}

/// log2 of the residual-P correction period of a stream of `num_pages` KV tiles under the schedule (`scale`,
/// `alpha`) (kernel.py `_mask_k`).
fn mask_k(num_pages: i64, scale: f64, alpha: f64) -> i64 {
    let want = scale / (num_pages as f64).powf(alpha);
    if want >= 1.0 {
        return 0;
    }
    let mut k = 0;
    while k < RESID_MAX_K && (1.0 / (1i64 << (k + 1)) as f64) >= want {
        k += 1;
    }
    k
}

/// Effective number of concurrent streams of these stream costs: `sum^2 / sum of squares`.
fn effective_streams(costs: &[f64]) -> f64 {
    let (mut tot, mut sq) = (0.0f64, 0.0f64);
    for &x in costs {
        tot += x;
        sq += x * x;
    }
    if sq > 0.0 {
        tot * tot / sq
    } else {
        1.0
    }
}

/// One (query tile, kv head) of one sequence: the unit the pieces of a work list cut.
#[derive(Clone, Copy)]
struct Item {
    first_row: i64,
    num_rows: i64,
    kv_head: i64,
    seq: i64,
    /// KV tokens before its first row.
    causal: i64,
    num_pages: i64,
    /// Index of the (sequence, kv head) KV stream in first-appearance order.
    stream: i32,
    /// `mask_k(max(1, num_pages), schedule)` (0 without a residual-P schedule).
    mask_k: i64,
    /// Cost weight of one of its KV tiles (1.0 without a residual-P schedule).
    weight: f64,
}

/// A piece of an item: a range of its KV pages.
#[derive(Clone, Copy, Default)]
struct Piece {
    cost: f64,
    item: i32,
    first_page: i32,
    num_pages: i32,
    /// Partial slot (-1: unsplit).
    slot: i32,
    first_slot: i32,
    /// Pieces of its item.
    num_pieces: i32,
    /// Split group (-1: unsplit).
    group: i32,
}

/// A sort key: cost, then a unique position, and a value carried along.
#[derive(Clone, Copy, Default)]
struct CostKey {
    cost: f64,
    pos: i32,
    value: i32,
}

/// (cost desc, pos asc): a strict total order (pos is unique).
fn by_cost_desc(a: &CostKey, b: &CostKey) -> Ordering {
    if a.cost != b.cost {
        if a.cost > b.cost {
            Ordering::Less
        } else {
            Ordering::Greater
        }
    } else {
        a.pos.cmp(&b.pos)
    }
}

/// Ordering from a strict `less` predicate, for keys that never compare equal (unique tie breakers).
fn from_less(lt: bool) -> Ordering {
    if lt {
        Ordering::Less
    } else {
        Ordering::Greater
    }
}

/// The outcome of packing pieces onto the persistent CTAs.
#[derive(Clone, Copy)]
struct Packing {
    makespan: f64,
    num_slots: i64,
    num_groups: i64,
    num_pieces: i64,
    /// CTAs (bins) with work.
    active_bins: i64,
    /// Effective concurrent KV streams ([`effective_streams`]).
    streams: f64,
}

impl Default for Packing {
    fn default() -> Self {
        Packing {
            makespan: 0.0,
            num_slots: 0,
            num_groups: 1,
            num_pieces: 0,
            active_bins: 0,
            streams: 1.0,
        }
    }
}

/// How the items are cut into pieces: by a chunk of KV pages, or by per-item piece counts; optionally in stream order.
#[derive(Clone, Default)]
struct Cut {
    chunk: i64,
    use_splits: bool,
    splits: Vec<i64>,
    stream_order: bool,
}

impl Cut {
    fn set(&mut self, chunk: i64, splits: Option<&[i64]>) {
        self.chunk = chunk;
        self.use_splits = splits.is_some();
        if let Some(splits) = splits {
            self.splits.clear();
            self.splits.extend_from_slice(splits);
        }
        self.stream_order = false;
    }
    fn splits(&self) -> Option<&[i64]> {
        if self.use_splits {
            Some(&self.splits)
        } else {
            None
        }
    }
}

/// The best packing of one layout and its cut.
#[derive(Clone, Default)]
struct Build {
    packing: Packing,
    cut: Cut,
}

/// The cuts a build searches: waves of pieces per CTA, chunk divisors, dense waves, filler cuts.
struct SearchSpace {
    chunk_divisors: &'static [f64],
    base_waves: &'static [f64],
    dense_waves: &'static [f64],
    filler: bool,
}

/// How a packing's merges are scored: one merger per group (kernel.py `_score_last`), or the group's merge bands
/// spread over merge tasks (`_score_bins`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum MergeModel {
    Single,
    Banded,
}

/// Tournament tree over n slots ordered by (key, index). Indices are unique, so its minimum is exactly what heapq
/// pops from a heap of (key, index) tuples, and the pop-then-push-same-index pattern of the Python planner is one
/// leaf update.
#[derive(Default)]
struct MinTree {
    size: i32,
    /// `nodes[1]` root; leaves at `nodes[size + i]`: (key, index).
    nodes: Vec<(f64, i32)>,
}

impl MinTree {
    fn lt(a: (f64, i32), b: (f64, i32)) -> bool {
        a.0 < b.0 || (a.0 == b.0 && a.1 < b.1)
    }
    fn init(&mut self, n: i64, fill: f64) {
        self.size = 1;
        while i64::from(self.size) < n {
            self.size <<= 1;
        }
        self.nodes.resize(2 * self.size as usize, (0.0, 0));
        for i in 0..self.size {
            self.nodes[(self.size + i) as usize] = (if i64::from(i) < n { fill } else { INF }, i);
        }
        self.rebuild();
    }
    fn rebuild(&mut self) {
        for v in (1..self.size as usize).rev() {
            let (l, r) = (self.nodes[2 * v], self.nodes[2 * v + 1]);
            self.nodes[v] = if Self::lt(l, r) { l } else { r };
        }
    }
    /// Direct leaf write: rebuild() after.
    fn set_key(&mut self, i: i32, key: f64) {
        self.nodes[(self.size + i) as usize].0 = key;
    }
    fn top(&self) -> i32 {
        self.nodes[1].1
    }
    fn top_key(&self) -> f64 {
        self.nodes[1].0
    }
    fn update(&mut self, i: i32, key: f64) {
        let mut v = (self.size + i) as usize;
        let (mut ck, mut ci) = (key, i);
        self.nodes[v] = (ck, ci);
        while v > 1 {
            let s = self.nodes[v ^ 1];
            if (s.0 < ck) | ((s.0 == ck) & (s.1 < ci)) {
                ck = s.0;
                ci = s.1;
            }
            v >>= 1;
            self.nodes[v] = (ck, ci);
        }
    }
}

/// A piece in its CTA's queue.
#[derive(Clone, Copy)]
struct Job {
    cost: f64,
    num_pieces: i32,
    group: i32,
}

/// A memoized packing: the hash and offset of its piece key in `Planner::memo_keys`.
struct MemoEntry {
    hash: u64,
    key_offset: usize,
    ok: bool,
    packing: Packing,
}

/// A query tile of the residual-P schedule search.
#[derive(Clone, Copy)]
struct ResidTile {
    num_pages: i64,
    seq: i32,
    num_rows: i64,
    /// Keys it attends (at least 1).
    num_keys: i64,
}

/// Which item list a build / pack works on (the planner owns both).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    Flat,
    Pair,
}

/// The planner with its scratch buffers (thread-local, reused across calls; no result depends on what earlier calls
/// left in them).
#[derive(Default)]
struct Planner {
    items_flat: Vec<Item>,
    items_pair: Vec<Item>,
    // pack scratch
    pieces: Vec<Piece>,
    stream_acc: Vec<NeumaierSum>,
    stream_cost: Vec<f64>,
    group_costs: Vec<f64>,
    cta_free: Vec<f64>,
    group_ready: Vec<f64>,
    cta_time: Vec<f64>,
    stream_count: Vec<i32>,
    stream_start: Vec<i32>,
    stream_cursor: Vec<i32>,
    stream_pieces: Vec<i32>,
    stream_order: Vec<i32>,
    bin_of: Vec<i32>,
    bin_count: Vec<i32>,
    bin_start: Vec<i32>,
    bin_cursor: Vec<i32>,
    bin_pieces: Vec<i32>,
    arrived: Vec<i32>,
    cta_pos: Vec<i32>,
    group_order: Vec<i32>,
    merge_count: Vec<i32>,
    stream_groups: Vec<(i32, i32)>,
    keys: Vec<CostKey>,
    runs: Vec<CostKey>,
    order: Vec<i32>,
    jobs: Vec<Job>,
    tree: MinTree,
    // Memo of packings within one build (see pack()).
    memo: Vec<MemoEntry>,
    memo_keys: Vec<i32>,
    piece_key: Vec<i32>,
    group_seen: Vec<u8>,
    /// Per group: first row, rows, kv head, first slot, pieces.
    group_info: Vec<[i64; 5]>,
    merge_tasks: Vec<(i32, [i32; MERGE_ROW_FIELDS])>,
    merge_failed: bool,
    // build scratch
    splits: Vec<i64>,
    fill_order: Vec<i64>,
    seen_chunks: Vec<i64>,
    wave_raw: Vec<f64>,
    wave_frac: Vec<f64>,
    wave_order: Vec<i32>,
    best_cut: Cut,
    dense_cut: Cut,
    flat: Build,
    pair: Build,
    // materialized plan
    work_rows: Vec<i32>,
    work_row_item: Vec<i32>,
    cta_bins: Vec<i32>,
    merge_rows: Vec<i32>,
    merge_bins: Vec<i32>,
    // resid_schedule scratch
    resid_tiles: Vec<ResidTile>,
    bucket_pages: Vec<i64>,
    bucket_min_keys: Vec<i64>,
    bucket_var: Vec<f64>,
    bucket_tiles: Vec<f64>,
}

impl Planner {
    fn items(&self, layout: Layout) -> &[Item] {
        match layout {
            Layout::Flat => &self.items_flat,
            Layout::Pair => &self.items_pair,
        }
    }

    /// The cheapest power-law residual-P schedule (scale, alpha) no worse than the uniform cadence `uniform` (kernel.py
    /// `_resid_scale`); None: keep the uniform cadence.
    fn resid_schedule(&mut self, q_lens: &[i32], kv_lens: &[i32], uniform: f64) -> Option<(f64, f64)> {
        self.resid_tiles.clear();
        let mut seq = 0i32;
        for (&q_len, &kv_len) in q_lens.iter().zip(kv_lens) {
            let (q_len, kv_len) = (i64::from(q_len), i64::from(kv_len));
            let mut row = 0i64;
            while row < q_len {
                let num_rows = Q_TILE_ROWS.min(q_len - row);
                let causal = kv_len - q_len + row;
                let num_pages = 1i64.max(floor_div(causal + num_rows + PAGE_TOKENS - 1, PAGE_TOKENS));
                let num_keys = (causal + num_rows).max(1);
                self.resid_tiles.push(ResidTile {
                    num_pages,
                    seq,
                    num_rows,
                    num_keys,
                });
                seq += 1;
                row += Q_TILE_ROWS;
            }
        }
        if self.resid_tiles.is_empty() {
            return None;
        }
        self.resid_tiles.sort_by(|a, b| {
            if a.num_pages != b.num_pages {
                a.num_pages.cmp(&b.num_pages)
            } else {
                a.seq.cmp(&b.seq)
            }
        });
        self.bucket_pages.clear();
        self.bucket_min_keys.clear();
        self.bucket_var.clear();
        self.bucket_tiles.clear();
        for e in &self.resid_tiles {
            let var = e.num_rows as f64 / e.num_keys as f64;
            let tiles = (e.num_rows * e.num_pages) as f64;
            if self.bucket_pages.last() != Some(&e.num_pages) {
                self.bucket_pages.push(e.num_pages);
                self.bucket_var.push(var);
                self.bucket_tiles.push(tiles);
                self.bucket_min_keys.push(e.num_keys);
            } else {
                *self.bucket_var.last_mut().unwrap() += var;
                *self.bucket_tiles.last_mut().unwrap() += tiles;
                let last = self.bucket_min_keys.last_mut().unwrap();
                if e.num_keys < *last {
                    *last = e.num_keys;
                }
            }
        }
        let num_buckets = self.bucket_pages.len();
        let ref_pages = *self.bucket_pages.last().unwrap() as f64;
        let (mut var_acc, mut tiles_acc) = (NeumaierSum::default(), NeumaierSum::default());
        let mut worst0 = 0.0f64;
        for g in 0..num_buckets {
            var_acc.add(self.bucket_var[g]);
            tiles_acc.add(self.bucket_tiles[g]);
            let w = ((1.0 - uniform) / self.bucket_min_keys[g] as f64).sqrt();
            if g == 0 || w > worst0 {
                worst0 = w;
            }
        }
        let var_total = var_acc.get();
        let tiles = tiles_acc.get();
        let dense_cap = RESID_DENSE_FRAC * tiles;
        let lim = (1.0 - uniform).sqrt();
        let mut best_cost = tiles * uniform;
        let mut found = None;
        for alpha in RESID_EXPONENTS {
            let base = alpha * ref_pages.ln();
            for e in -RESID_SCALE_STEPS..=RESID_SCALE_STEPS {
                let scale = (base + (f64::from(e) / 2.0) * LN2).exp() / RESID_SCALE_UNIT;
                let (mut rem, mut cost, mut worst, mut dense) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                let mut bad = false;
                for g in 0..num_buckets {
                    let f = 1.0 / (1i64 << mask_k(self.bucket_pages[g], scale, alpha)) as f64;
                    rem += self.bucket_var[g] * f;
                    cost += self.bucket_tiles[g] * f;
                    if f > uniform {
                        dense += self.bucket_tiles[g];
                    }
                    let om = 1.0 - f;
                    let w = ((if om > 0.0 { om } else { 0.0 }) / self.bucket_min_keys[g] as f64).sqrt();
                    if w > worst {
                        worst = w;
                    }
                    // cost, worst and dense never decrease: once rejected, stay rejected
                    if cost >= best_cost || worst > worst0 || dense > dense_cap {
                        bad = true;
                        break;
                    }
                }
                if bad {
                    continue;
                }
                let x = 1.0 - rem / var_total;
                if (if x > 0.0 { x } else { 0.0 }).sqrt() <= lim {
                    found = Some((scale, alpha));
                    best_cost = cost;
                }
            }
        }
        found
    }

    /// Pieces of packing `items` by `chunk`, or None where that packing fails (too many slots).
    fn count_pieces(items: &[Item], chunk: i64, bin_ctas: i64) -> Option<i64> {
        let (mut num_slots, mut num_pieces) = (0i64, 0i64);
        for it in items {
            let mut ns = floor_div(it.num_pages + chunk - 1, chunk);
            if ns <= 1 {
                num_pieces += 1;
                continue;
            }
            let per = floor_div(it.num_pages + ns - 1, ns);
            ns = floor_div(it.num_pages + per - 1, per);
            num_slots += bin_ctas * ns;
            if num_slots > MAX_SLOTS {
                return None;
            }
            num_pieces += ns;
        }
        Some(num_pieces)
    }

    /// The makespan of the packed bins with the merges spread over merge tasks (kernel.py `_score_bins`); fills
    /// `merge_rows` / `merge_bins` when `materialize`.
    fn score_banded(
        &mut self,
        layout: Layout,
        num_bins: i64,
        bin_ctas: i64,
        num_groups: i64,
        materialize: bool,
    ) -> f64 {
        let num_ctas = num_bins * bin_ctas;
        self.cta_free.clear();
        self.cta_free.resize(num_ctas as usize, 0.0);
        let gg = num_groups * bin_ctas;
        self.group_seen.clear();
        self.group_seen.resize(gg as usize, 0);
        self.group_ready.clear();
        self.group_ready.resize(gg as usize, 0.0);
        self.group_info.resize(gg as usize, [0; 5]);
        let mut num_info = 0i64;
        for i in 0..num_bins as usize {
            let mut cum = 0.0f64;
            for j in self.bin_start[i]..self.bin_start[i + 1] {
                let p = self.pieces[self.bin_pieces[j as usize] as usize];
                cum += p.cost;
                if p.num_pieces > 1 {
                    let it = self.items(layout)[p.item as usize];
                    for r in 0..bin_ctas {
                        let g = (i64::from(p.group) * bin_ctas + r) as usize;
                        let (mut num_rows, mut first_row) = (it.num_rows, it.first_row);
                        if bin_ctas > 1 {
                            if num_rows > Q_TILE_ROWS {
                                first_row += r * Q_TILE_ROWS;
                            }
                            num_rows -= r * Q_TILE_ROWS;
                            if num_rows > Q_TILE_ROWS {
                                num_rows = Q_TILE_ROWS;
                            }
                        }
                        if self.group_seen[g] == 0 {
                            self.group_seen[g] = 1;
                            self.group_info[g] = [
                                first_row,
                                num_rows,
                                it.kv_head,
                                i64::from(p.first_slot) + r * i64::from(p.num_pieces),
                                i64::from(p.num_pieces),
                            ];
                            num_info += 1;
                        }
                        if cum > self.group_ready[g] {
                            self.group_ready[g] = cum;
                        }
                    }
                }
            }
            for r in 0..bin_ctas as usize {
                self.cta_free[i * bin_ctas as usize + r] = cum;
            }
        }
        if materialize {
            self.merge_rows.clear();
            self.merge_bins.clear();
            self.merge_bins.resize(num_ctas as usize + 1, 0);
        }
        if num_info == 0 {
            return max_of(&self.cta_free);
        }
        if num_ctas < MERGE_BANDS {
            self.merge_failed = true;
            return 0.0;
        }
        self.tree.init(num_ctas, 0.0);
        for c in 0..num_ctas as usize {
            self.tree.set_key(c as i32, self.cta_free[c]);
        }
        self.tree.rebuild();
        self.group_order.clear();
        for g in 0..gg as usize {
            if self.group_seen[g] != 0 {
                self.group_order.push(g as i32);
            }
        }
        {
            let ready = &self.group_ready;
            self.group_order.sort_by(|&a, &b| {
                let (ra, rb) = (ready[a as usize], ready[b as usize]);
                from_less(if ra != rb { ra < rb } else { a < b })
            });
        }
        if materialize {
            self.merge_tasks.clear();
        }
        let num_ordered = self.group_order.len() as i64;
        for gi in 0..num_ordered {
            let rem = num_ordered - gi;
            let g = self.group_order[gi as usize];
            let info = self.group_info[g as usize];
            let ns = info[4];
            let band = COST_MERGE * ns as f64 / MERGE_BANDS as f64 + COST_MERGE_PREPASS * ns as f64;
            let ready = self.group_ready[g as usize];
            let mut cand = [0i32; MERGE_BANDS as usize];
            let mut cand_free = [0.0f64; MERGE_BANDS as usize];
            for k in 0..MERGE_BANDS as usize {
                cand[k] = self.tree.top();
                cand_free[k] = self.tree.top_key();
                self.tree.update(cand[k], INF);
            }
            let (mut best_fin, mut best_cost) = (0.0f64, 0.0f64);
            let mut num_tasks = 0i64;
            for tasks in MERGE_TASK_COUNTS {
                let cost = band * (MERGE_BANDS / tasks) as f64 + COST_MERGE_TASK;
                let free = cand_free[(tasks - 1) as usize];
                let mut fin = (if free > ready { free } else { ready }) + cost;
                fin += (rem * tasks) as f64 * cost / num_ctas as f64;
                if num_tasks == 0 || fin < best_fin {
                    best_fin = fin;
                    num_tasks = tasks;
                    best_cost = cost;
                }
            }
            let bands_per_task = MERGE_BANDS / num_tasks;
            for k in 0..num_tasks {
                let free = cand_free[k as usize];
                let c = cand[k as usize];
                let fin = (if free > ready { free } else { ready }) + best_cost;
                if materialize {
                    self.merge_tasks.push((
                        c,
                        [
                            info[0] as i32,
                            info[1] as i32,
                            info[2] as i32,
                            info[3] as i32,
                            ns as i32,
                            g,
                            (k * bands_per_task) as i32,
                            num_tasks as i32,
                        ],
                    ));
                }
                self.cta_free[c as usize] = fin;
                self.tree.update(c, fin);
            }
            for k in num_tasks..MERGE_BANDS {
                self.tree.update(cand[k as usize], cand_free[k as usize]);
            }
        }
        let makespan = max_of(&self.cta_free);
        if materialize {
            self.merge_count.clear();
            self.merge_count.resize(num_ctas as usize, 0);
            for e in &self.merge_tasks {
                self.merge_count[e.0 as usize] += 1;
            }
            for c in 0..num_ctas as usize {
                self.merge_bins[c + 1] = self.merge_bins[c] + self.merge_count[c];
            }
            self.merge_rows.resize(self.merge_tasks.len() * MERGE_ROW_FIELDS, 0);
            for c in 0..num_ctas as usize {
                self.merge_count[c] = self.merge_bins[c];
            }
            for e in &self.merge_tasks {
                let q = self.merge_count[e.0 as usize] as usize;
                self.merge_count[e.0 as usize] += 1;
                self.merge_rows[q * MERGE_ROW_FIELDS..(q + 1) * MERGE_ROW_FIELDS].copy_from_slice(&e.1);
            }
        }
        makespan
    }

    /// The makespan of the packed bins with one merger per group (kernel.py `_score_last`). Only split pieces
    /// interact across CTAs, and heapq pops events in increasing (time, cta) order with every time computed by the
    /// same per-CTA running sum, so the queue need only hold each CTA's next split piece; the unsplit pieces in
    /// between are summed in order. Times strictly increase along a CTA, so the makespan is the largest final CTA time.
    fn score_single(&mut self, num_bins: i64, num_groups: i64) -> f64 {
        self.arrived.clear();
        self.arrived.resize(num_groups as usize, 0);
        self.cta_pos.clear();
        self.cta_pos.resize(num_bins as usize, 0);
        self.cta_time.clear();
        self.cta_time.resize(num_bins as usize, 0.0);
        self.tree.init(num_bins, INF);
        for c in 0..num_bins as i32 {
            let key = self.advance(c);
            self.tree.set_key(c, key);
        }
        self.tree.rebuild();
        loop {
            let c = self.tree.top();
            let mut t = self.tree.top_key();
            if t == INF {
                break;
            }
            let p = self.jobs[(self.bin_start[c as usize] + self.cta_pos[c as usize]) as usize];
            self.arrived[p.group as usize] += 1;
            if self.arrived[p.group as usize] == p.num_pieces {
                t += COST_MERGE * f64::from(p.num_pieces);
            }
            self.cta_pos[c as usize] += 1;
            self.cta_time[c as usize] = t;
            let key = self.advance(c);
            self.tree.update(c, key);
        }
        let mut makespan = 0.0f64;
        for c in 0..num_bins as usize {
            if self.cta_time[c] > makespan {
                makespan = self.cta_time[c];
            }
        }
        makespan
    }

    /// Runs CTA `c` over its unsplit jobs; the time its next split job ends (INF: none left).
    fn advance(&mut self, c: i32) -> f64 {
        let c = c as usize;
        let end = self.bin_count[c];
        let jobs = &self.jobs[self.bin_start[c] as usize..];
        let mut q = self.cta_pos[c];
        let mut t = self.cta_time[c];
        while q < end && jobs[q as usize].num_pieces <= 1 {
            t += jobs[q as usize].cost;
            q += 1;
        }
        self.cta_pos[c] = q;
        self.cta_time[c] = t;
        if q < end {
            t + jobs[q as usize].cost
        } else {
            INF
        }
    }

    /// [`pack_uncached`](Self::pack_uncached) through the per-build memo (plain, non-materializing packs only). The
    /// pieces (hence the result) are a function of each item's piece length alone, so different chunk / wave / filler
    /// cuts that cut every item the same way are packed once.
    #[allow(clippy::too_many_arguments)]
    fn pack(
        &mut self,
        layout: Layout,
        chunk: i64,
        splits: Option<&[i64]>,
        num_bins: i64,
        bin_ctas: i64,
        stream_order: bool,
        model: MergeModel,
        materialize: bool,
        out: &mut Packing,
    ) -> bool {
        if stream_order || materialize {
            return self.pack_uncached(
                layout,
                chunk,
                splits,
                num_bins,
                bin_ctas,
                stream_order,
                model,
                materialize,
                out,
            );
        }
        let n = self.items(layout).len();
        self.piece_key.resize(n, 0);
        let mut hash = FNV_OFFSET;
        for idx in 0..n {
            let num_pages = self.items(layout)[idx].num_pages;
            let ns = match splits {
                Some(s) => s[idx],
                None => floor_div(num_pages + chunk - 1, chunk),
            };
            let k = if ns <= 1 {
                0
            } else {
                floor_div(num_pages + ns - 1, ns) as i32
            };
            self.piece_key[idx] = k;
            hash = (hash ^ u64::from(k as u32)).wrapping_mul(FNV_PRIME);
        }
        for e in &self.memo {
            if e.hash == hash && self.piece_key[..] == self.memo_keys[e.key_offset..e.key_offset + n] {
                *out = e.packing;
                return e.ok;
            }
        }
        let ok = self.pack_uncached(layout, chunk, splits, num_bins, bin_ctas, false, model, false, out);
        if self.merge_failed {
            return false;
        }
        self.memo.push(MemoEntry {
            hash,
            key_offset: self.memo_keys.len(),
            ok,
            packing: *out,
        });
        let piece_key = std::mem::take(&mut self.piece_key);
        self.memo_keys.extend_from_slice(&piece_key);
        self.piece_key = piece_key;
        ok
    }

    /// Cuts the items into pieces (by `chunk`, or by `splits` pieces per item) and packs them LPT onto `num_bins` bins
    /// of `bin_ctas` CTAs (kernel.py `_pack`); false where that returns None.
    #[allow(clippy::too_many_arguments)]
    fn pack_uncached(
        &mut self,
        layout: Layout,
        chunk: i64,
        splits: Option<&[i64]>,
        num_bins: i64,
        bin_ctas: i64,
        stream_order: bool,
        model: MergeModel,
        materialize: bool,
        out: &mut Packing,
    ) -> bool {
        self.pieces.clear();
        let (mut num_slots, mut group) = (0i64, 0i64);
        let n = self.items(layout).len();
        for idx in 0..n {
            let it = self.items(layout)[idx];
            let mut ns = match splits {
                Some(s) => s[idx],
                None => floor_div(it.num_pages + chunk - 1, chunk),
            };
            if ns <= 1 {
                self.pieces.push(Piece {
                    cost: it.num_pages as f64 * it.weight + COST_ITEM,
                    item: idx as i32,
                    first_page: 0,
                    num_pages: it.num_pages as i32,
                    slot: -1,
                    first_slot: 0,
                    num_pieces: 1,
                    group: -1,
                });
            } else {
                let per = floor_div(it.num_pages + ns - 1, ns);
                ns = floor_div(it.num_pages + per - 1, per);
                let first_slot = num_slots;
                num_slots += bin_ctas * ns;
                if num_slots > MAX_SLOTS {
                    return false;
                }
                for s in 0..ns {
                    let first_page = s * per;
                    let num_pages = per.min(it.num_pages - first_page);
                    self.pieces.push(Piece {
                        cost: num_pages as f64 * it.weight + COST_ITEM + COST_SPLIT,
                        item: idx as i32,
                        first_page: first_page as i32,
                        num_pages: num_pages as i32,
                        slot: (first_slot + s) as i32,
                        first_slot: first_slot as i32,
                        num_pieces: ns as i32,
                        group: group as i32,
                    });
                }
                group += 1;
            }
        }
        let num_pieces = self.pieces.len() as i32;
        let num_streams = self.items(layout).last().unwrap().stream + 1;
        self.stream_acc.clear();
        self.stream_acc.resize(num_streams as usize, NeumaierSum::default());
        self.stream_count.clear();
        self.stream_count.resize(num_streams as usize, 0);
        for j in 0..num_pieces as usize {
            let p = self.pieces[j];
            let s = self.items(layout)[p.item as usize].stream as usize;
            self.stream_acc[s].add(p.cost);
            self.stream_count[s] += 1;
        }
        self.stream_cost.resize(num_streams as usize, 0.0);
        for s in 0..num_streams as usize {
            self.stream_cost[s] = self.stream_acc[s].get();
        }
        let streams;
        if !stream_order {
            // Stable sort by cost, descending. An item's pieces are consecutive and take at most two cost values
            // (full pieces, then a shorter last one), so sorting those runs by (cost desc, first piece) is the same
            // order.
            self.runs.clear();
            let mut j = 0i32;
            while j < num_pieces {
                let mut e = j + 1;
                while e < num_pieces
                    && self.pieces[e as usize].item == self.pieces[j as usize].item
                    && self.pieces[e as usize].cost == self.pieces[j as usize].cost
                {
                    e += 1;
                }
                self.runs.push(CostKey {
                    cost: self.pieces[j as usize].cost,
                    pos: j,
                    value: e - j,
                });
                j = e;
            }
            self.runs.sort_by(by_cost_desc);
            self.order.resize(num_pieces as usize, 0);
            let mut off = 0usize;
            for r in &self.runs {
                for q in 0..r.value {
                    self.order[off] = r.pos + q;
                    off += 1;
                }
            }
            streams = effective_streams(&self.stream_cost[..num_streams as usize]);
        } else {
            self.keys.resize(num_pieces as usize, CostKey::default());
            self.order.resize(num_pieces as usize, 0);
            self.stream_start.clear();
            self.stream_start.resize(num_streams as usize + 1, 0);
            for s in 0..num_streams as usize {
                self.stream_start[s + 1] = self.stream_start[s] + self.stream_count[s];
            }
            self.stream_cursor.clear();
            self.stream_cursor
                .extend_from_slice(&self.stream_start[..num_streams as usize]);
            self.stream_pieces.resize(num_pieces as usize, 0);
            for j in 0..num_pieces as usize {
                let s = self.items(layout)[self.pieces[j].item as usize].stream as usize;
                let q = self.stream_cursor[s] as usize;
                self.stream_cursor[s] += 1;
                self.stream_pieces[q] = j as i32;
            }
            self.stream_order.clear();
            self.stream_order.extend(0..num_streams);
            {
                let stream_cost = &self.stream_cost;
                self.stream_order.sort_by(|&a, &b| {
                    let (ca, cb) = (stream_cost[a as usize], stream_cost[b as usize]);
                    from_less(if ca != cb { ca > cb } else { a < b })
                });
            }
            self.stream_groups.clear();
            let mut cur = 0i64;
            let mut group_begin = 0i32;
            for t in 0..num_streams {
                cur += i64::from(self.stream_count[self.stream_order[t as usize] as usize]);
                if cur >= num_bins {
                    self.stream_groups.push((group_begin, t + 1));
                    group_begin = t + 1;
                    cur = 0;
                }
            }
            if group_begin < num_streams {
                if let Some(last) = self.stream_groups.last_mut() {
                    last.1 = num_streams;
                } else {
                    self.stream_groups.push((group_begin, num_streams));
                }
            }
            let (mut tot, mut weighted) = (0.0f64, 0.0f64);
            let mut off = 0i32;
            for gi in 0..self.stream_groups.len() {
                let (begin, end) = self.stream_groups[gi];
                let first = off;
                self.group_costs.clear();
                for t in begin..end {
                    let s = self.stream_order[t as usize] as usize;
                    for q in self.stream_start[s]..self.stream_start[s + 1] {
                        let j = self.stream_pieces[q as usize];
                        self.keys[off as usize] = CostKey {
                            cost: self.pieces[j as usize].cost,
                            pos: off,
                            value: j,
                        };
                        off += 1;
                    }
                    self.group_costs.push(self.stream_cost[s]);
                }
                self.keys[first as usize..off as usize].sort_by(by_cost_desc);
                let mut acc = NeumaierSum::default();
                for &v in &self.group_costs {
                    acc.add(v);
                }
                let wv = acc.get();
                tot += wv;
                weighted += wv * effective_streams(&self.group_costs);
            }
            streams = if tot > 0.0 { weighted / tot } else { 1.0 };
            for j in 0..num_pieces as usize {
                self.order[j] = self.keys[j].value;
            }
        }
        // LPT over the persistent bins, waves in order.
        self.tree.init(num_bins, 0.0);
        self.bin_of.resize(num_pieces as usize, 0);
        self.bin_count.clear();
        self.bin_count.resize(num_bins as usize, 0);
        for j in 0..num_pieces as usize {
            let c = self.tree.top();
            self.bin_of[j] = c;
            self.bin_count[c as usize] += 1;
            let key = self.tree.top_key() + self.pieces[self.order[j] as usize].cost;
            self.tree.update(c, key);
        }
        self.bin_start.clear();
        self.bin_start.resize(num_bins as usize + 1, 0);
        let mut active_bins = 0i64;
        for i in 0..num_bins as usize {
            self.bin_start[i + 1] = self.bin_start[i] + self.bin_count[i];
            if self.bin_count[i] != 0 {
                active_bins += 1;
            }
        }
        self.bin_cursor.clear();
        self.bin_cursor.extend_from_slice(&self.bin_start[..num_bins as usize]);
        self.bin_pieces.resize(num_pieces as usize, 0);
        self.jobs.resize(
            num_pieces as usize,
            Job {
                cost: 0.0,
                num_pieces: 0,
                group: 0,
            },
        );
        for j in 0..num_pieces as usize {
            let b = self.bin_of[j] as usize;
            let q = self.bin_cursor[b] as usize;
            self.bin_cursor[b] += 1;
            let p = self.pieces[self.order[j] as usize];
            self.bin_pieces[q] = self.order[j];
            self.jobs[q] = Job {
                cost: p.cost,
                num_pieces: p.num_pieces,
                group: p.group,
            };
        }
        let mut makespan = 0.0f64;
        if model == MergeModel::Banded || materialize {
            let banded = self.score_banded(layout, num_bins, bin_ctas, group, materialize);
            if self.merge_failed {
                return false;
            }
            makespan = banded;
        }
        if model == MergeModel::Single {
            makespan = self.score_single(num_bins, group);
        }
        if materialize {
            self.work_rows.resize(num_pieces as usize * WORK_ROW_FIELDS, 0);
            self.work_row_item.resize(num_pieces as usize, 0);
            self.cta_bins.clear();
            self.cta_bins.extend_from_slice(&self.bin_start);
            for q in 0..num_pieces as usize {
                let p = self.pieces[self.bin_pieces[q] as usize];
                let it = self.items(layout)[p.item as usize];
                self.work_rows[q * WORK_ROW_FIELDS..(q + 1) * WORK_ROW_FIELDS].copy_from_slice(&[
                    it.first_row as i32,
                    it.num_rows as i32,
                    it.kv_head as i32,
                    it.seq as i32,
                    (i64::from(p.first_page) * PAGE_TOKENS) as i32,
                    p.num_pages,
                    it.causal as i32,
                    p.slot,
                    p.first_slot,
                    p.num_pieces,
                    p.group,
                    PLACEHOLDER_MASK,
                ]);
                self.work_row_item[q] = p.item;
            }
        }
        out.makespan = makespan;
        out.num_slots = num_slots;
        out.num_groups = group.max(1);
        out.num_pieces = i64::from(num_pieces);
        out.active_bins = active_bins;
        out.streams = streams;
        true
    }

    /// Per-item piece counts (`self.splits`) totalling `wave` pieces per bin, in proportion to each item's KV pages
    /// (largest-remainder rounding; kernel.py `_wave_splits`); false without KV pages.
    fn wave_splits(&mut self, layout: Layout, num_bins: i64, wave: f64) -> bool {
        let total: i64 = self.items(layout).iter().map(|it| it.num_pages).sum();
        if total <= 0 {
            return false;
        }
        let target = wave * num_bins as f64;
        let n = self.items(layout).len();
        self.wave_raw.resize(n, 0.0);
        self.splits.resize(n, 0);
        let mut sum = 0i64;
        for i in 0..n {
            let num_pages = self.items(layout)[i].num_pages;
            self.wave_raw[i] = num_pages as f64 * target / total as f64;
            self.splits[i] = 1i64.max(num_pages.min(self.wave_raw[i] as i64));
            sum += self.splits[i];
        }
        let mut short = target - sum as f64;
        if short > 0.0 {
            self.wave_frac.resize(n, 0.0);
            self.wave_order.resize(n, 0);
            for i in 0..n {
                self.wave_frac[i] = self.wave_raw[i] - (self.wave_raw[i] as i64) as f64;
                self.wave_order[i] = i as i32;
            }
            {
                let frac = &self.wave_frac;
                self.wave_order.sort_by(|&a, &b| {
                    let (fa, fb) = (frac[a as usize], frac[b as usize]);
                    from_less(if fa != fb { fa > fb } else { a < b })
                });
            }
            let mut k = 0usize;
            while short > 0.0 && k < n {
                let i = self.wave_order[k] as usize;
                if self.splits[i] < self.items(layout)[i].num_pages {
                    self.splits[i] += 1;
                    short -= 1.0;
                }
                k += 1;
            }
        }
        true
    }

    /// Piece counts (`self.splits`) cutting the `k` longest items into `num_pieces` filler pieces (kernel.py
    /// `_filler_splits`); false when that cuts nothing.
    fn filler_splits(&mut self, layout: Layout, k: i64, num_pieces: i64) -> bool {
        let n = self.items(layout).len();
        if k <= 0 || num_pieces <= 1 || n == 0 {
            return false;
        }
        self.splits.clear();
        self.splits.resize(n, 1);
        let mut cut = false;
        let lim = (k as usize).min(n);
        for q in 0..lim {
            let i = self.fill_order[q] as usize;
            if self.items(layout)[i].num_pages >= num_pieces {
                self.splits[i] = num_pieces;
                cut = true;
            }
        }
        cut
    }

    /// pack() with the current wave / filler splits (`self.splits`).
    fn pack_splits(
        &mut self,
        layout: Layout,
        num_bins: i64,
        bin_ctas: i64,
        model: MergeModel,
        out: &mut Packing,
    ) -> bool {
        let splits = std::mem::take(&mut self.splits);
        let ok = self.pack(layout, 0, Some(&splits), num_bins, bin_ctas, false, model, false, out);
        self.splits = splits;
        ok
    }

    /// The best cut of one layout over `space` (kernel.py `_build_plan`; items non-empty).
    fn build(&mut self, layout: Layout, sms: i64, model: MergeModel, space: &SearchSpace) -> Option<Build> {
        self.memo.clear();
        self.memo_keys.clear();
        let pair = layout == Layout::Pair;
        let bin_ctas: i64 = if pair { 2 } else { 1 };
        let num_bins = if pair { 1i64.max(sms / 2) } else { sms };
        let mut total_acc = NeumaierSum::default();
        for it in self.items(layout) {
            total_acc.add(it.num_pages as f64 + COST_ITEM);
        }
        let total = total_acc.get();
        let mut have = false;
        let mut best = Packing::default();
        let mut res = Packing::default();
        for &wave in space.base_waves {
            if !self.wave_splits(layout, num_bins, wave) {
                continue;
            }
            if self.pack_splits(layout, num_bins, bin_ctas, model, &mut res) && (!have || res.makespan < best.makespan)
            {
                best = res;
                have = true;
                let splits = std::mem::take(&mut self.splits);
                self.best_cut.set(0, Some(&splits));
                self.splits = splits;
            }
            if self.merge_failed {
                return None;
            }
        }
        self.seen_chunks.clear();
        let mut floor_state = -1;
        for &divisor in space.chunk_divisors {
            let raw_chunk = 1i64.max(((total / num_bins as f64) / divisor).ceil() as i64);
            let mut chunk = MIN_CHUNK.max(raw_chunk);
            if chunk != raw_chunk {
                if floor_state < 0 {
                    floor_state = match Self::count_pieces(self.items(layout), chunk, bin_ctas) {
                        Some(num_pieces) if num_pieces < num_bins => 1,
                        _ => 0,
                    };
                }
                if floor_state == 1 {
                    chunk = raw_chunk;
                }
            }
            if self.seen_chunks.contains(&chunk) {
                continue;
            }
            self.seen_chunks.push(chunk);
            if self.pack(layout, chunk, None, num_bins, bin_ctas, false, model, false, &mut res)
                && (!have || res.makespan < best.makespan)
            {
                best = res;
                have = true;
                self.best_cut.set(chunk, None);
            }
            if self.merge_failed {
                return None;
            }
        }
        if !have {
            let mut max_pages = self.items(layout)[0].num_pages;
            for it in self.items(layout) {
                if it.num_pages > max_pages {
                    max_pages = it.num_pages;
                }
            }
            self.best_cut.set(max_pages, None);
            if !self.pack(
                layout, max_pages, None, num_bins, bin_ctas, false, model, false, &mut best,
            ) {
                return None;
            }
        }
        let base = best;
        let mut dense = best;
        self.dense_cut = self.best_cut.clone();
        for &wave in space.dense_waves {
            if !self.wave_splits(layout, num_bins, wave) {
                continue;
            }
            if self.pack_splits(layout, num_bins, bin_ctas, model, &mut res) && res.makespan < dense.makespan {
                dense = res;
                let splits = std::mem::take(&mut self.splits);
                self.dense_cut.set(0, Some(&splits));
                self.splits = splits;
            }
            if self.merge_failed {
                return None;
            }
        }
        if dense.makespan <= base.makespan * DENSE_WIN
            && dense.num_slots <= base.num_slots
            && (dense.active_bins >= base.active_bins || dense.makespan <= base.makespan * DENSE_WIN_UNDERFILLED)
        {
            best = dense;
            self.best_cut = self.dense_cut.clone();
        }
        if space.filler && self.items(layout).len() as i64 >= num_bins {
            let n = self.items(layout).len();
            self.fill_order.clear();
            self.fill_order.extend(0..n as i64);
            {
                let items = match layout {
                    Layout::Flat => &self.items_flat,
                    Layout::Pair => &self.items_pair,
                };
                self.fill_order.sort_by(|&a, &b| {
                    let (na, nb) = (items[a as usize].num_pages, items[b as usize].num_pages);
                    from_less(if na != nb { na > nb } else { a < b })
                });
            }
            let filler_items = [1i64.max(num_bins / 4), 1i64.max(num_bins / 2), num_bins, 2 * num_bins];
            for k in filler_items {
                for num_pieces in FILLER_PIECES {
                    if !self.filler_splits(layout, k, num_pieces) {
                        continue;
                    }
                    if self.pack_splits(layout, num_bins, bin_ctas, model, &mut res)
                        && res.makespan < best.makespan * FILLER_WIN
                    {
                        best = res;
                        let splits = std::mem::take(&mut self.splits);
                        self.best_cut.set(0, Some(&splits));
                        self.splits = splits;
                    }
                    if self.merge_failed {
                        return None;
                    }
                }
            }
        }
        let mut alt = Packing::default();
        let cut = self.best_cut.clone();
        if self.pack(
            layout,
            cut.chunk,
            cut.splits(),
            num_bins,
            bin_ctas,
            true,
            model,
            false,
            &mut alt,
        ) && alt.makespan <= best.makespan * STREAM_ORDER_LOSS
            && alt.num_slots <= best.num_slots
            && best.streams >= STREAM_ORDER_MIN_STREAMS
            && alt.streams * 2.0 <= best.streams
        {
            best = alt;
            self.best_cut.stream_order = true;
        }
        if self.merge_failed {
            return None;
        }
        Some(Build {
            packing: best,
            cut: self.best_cut.clone(),
        })
    }

    /// The items of every sequence: query tiles of `tile_rows` rows times kv heads, weighted by the residual-P
    /// schedule `resid` (normalized by `weight_norm`).
    fn make_items(
        q_lens: &[i32],
        kv_lens: &[i32],
        tile_rows: i64,
        resid: Option<(f64, f64)>,
        weight_norm: f64,
        items: &mut Vec<Item>,
    ) {
        items.clear();
        let mut off = 0i64;
        let mut num_streams = 0i32;
        for (seq, (&q_len, &kv_len)) in q_lens.iter().zip(kv_lens).enumerate() {
            let (q_len, kv_len) = (i64::from(q_len), i64::from(kv_len));
            if q_len > 0 {
                let mut row = 0i64;
                while row < q_len {
                    let num_rows = tile_rows.min(q_len - row);
                    let causal = kv_len - q_len + row;
                    let num_pages = floor_div(causal + num_rows + PAGE_TOKENS - 1, PAGE_TOKENS);
                    let mask_k = match resid {
                        Some((scale, alpha)) => mask_k(1i64.max(num_pages), scale, alpha),
                        None => 0,
                    };
                    let weight = if resid.is_some() {
                        (1.0 + RESID_ALPHA / (1i64 << mask_k) as f64) / weight_norm
                    } else {
                        1.0
                    };
                    for kv_head in 0..NUM_KV_HEADS {
                        items.push(Item {
                            first_row: off + row,
                            num_rows,
                            kv_head,
                            seq: seq as i64,
                            causal,
                            num_pages,
                            stream: num_streams + kv_head as i32,
                            mask_k,
                            weight,
                        });
                    }
                    row += tile_rows;
                }
                num_streams += NUM_KV_HEADS as i32;
            }
            off += q_len;
        }
    }

    /// The pair layout (else flat) from the two builds' makespans (`has_pair`: sms >= 2). Rubin: a pair launch that
    /// would run the 1-CTA tactics (modes 1, 2; [`two_cta`] false for the pair items' KV tiles) also needs a makespan
    /// RUBIN_PAIR_RATIO better than the flat one.
    fn choose_pair(&self, rubin: bool, has_pair: bool, sms: i64, total_q: i64, max_kv: i64, num_seqs: i64) -> bool {
        let (pair, flat) = (self.pair.packing.makespan, self.flat.packing.makespan);
        let choose = has_pair && pair * MCAST_TILE_RATIO < flat;
        if !rubin || !choose {
            return choose;
        }
        // KV tiles per CTA pair of the pair layout (what `plan` derives from the packed work list).
        let tiles: i64 = self.items_pair.iter().map(|it| it.num_pages).sum();
        let tiles_per_cta = tiles as f64 / (sms / 2).max(1) as f64;
        two_cta(tiles_per_cta, total_q, max_kv, num_seqs) || pair * RUBIN_PAIR_RATIO < flat
    }

    /// [`plan`] for a bundle of either arch (`rubin`: [`RUBIN`]), over `space`.
    #[allow(clippy::too_many_arguments)]
    fn plan(
        &mut self,
        work_rows: &mut [i32],
        cta_bins: &mut [i32],
        merge_rows: &mut [i32],
        merge_bins: &mut [i32],
        q_lens: &[i32],
        kv_lens: &[i32],
        space: &SearchSpace,
        rubin: bool,
        sms: i64,
    ) -> Result<Plan, NoPlan> {
        let num_seqs = q_lens.len() as i64;
        let (max_work_rows, max_cta_bins, max_merge_rows, max_merge_bins) = (
            (work_rows.len() / WORK_ROW_FIELDS) as i64,
            cta_bins.len() as i64,
            (merge_rows.len() / MERGE_ROW_FIELDS) as i64,
            merge_bins.len() as i64,
        );
        self.merge_failed = false;
        let (mut total_q, mut max_q, mut max_kv) = (0i64, 0i64, 0i64);
        let mut bad = sms < 1;
        for b in 0..q_lens.len() {
            let (q, kv) = (i64::from(q_lens[b]), i64::from(kv_lens[b]));
            if q < 0 || kv < q {
                bad = true;
            }
            total_q += q;
            if b == 0 || q > max_q {
                max_q = q;
            }
            if b == 0 || kv > max_kv {
                max_kv = kv;
            }
        }
        if bad {
            return Err(NoPlan::Invalid);
        }
        let uniform = if total_q >= LONG_Q_ROWS {
            LONG_UNIFORM_FRAC
        } else {
            UNIFORM_FRAC
        };
        let resid = self.resid_schedule(q_lens, kv_lens, uniform);
        let mut uniform_k = 0;
        while (1.0 / (1i64 << (uniform_k + 1)) as f64) >= uniform {
            uniform_k += 1;
        }
        let weight_norm = 1.0 + RESID_ALPHA * uniform;
        Self::make_items(q_lens, kv_lens, Q_TILE_ROWS, resid, weight_norm, &mut self.items_flat);
        if self.items_flat.is_empty() {
            return Err(NoPlan::NoWork);
        }
        Self::make_items(
            q_lens,
            kv_lens,
            PAIR_Q_TILE_ROWS,
            resid,
            weight_norm,
            &mut self.items_pair,
        );
        let has_pair = sms >= 2;
        let builds = |p: &mut Planner, model: MergeModel| -> bool {
            match p.build(Layout::Flat, sms, model, space) {
                Some(b) => p.flat = b,
                None => return false,
            }
            if has_pair {
                match p.build(Layout::Pair, sms, model, space) {
                    Some(b) => p.pair = b,
                    None => return false,
                }
            }
            true
        };
        if !builds(self, MergeModel::Single) {
            return Err(NoPlan::Invalid);
        }
        // The single-merger model is too coarse where it left the grid visibly idle: re-search with banded merges.
        let first_pair = self.choose_pair(rubin, has_pair, sms, total_q, max_kv, num_seqs);
        let first_bins = if first_pair { sms / 2 } else { sms };
        let first_active = if first_pair {
            self.pair.packing.active_bins
        } else {
            self.flat.packing.active_bins
        };
        if first_active * 4 < first_bins * 3 && !builds(self, MergeModel::Banded) {
            return Err(NoPlan::Invalid);
        }
        let pair = self.choose_pair(rubin, has_pair, sms, total_q, max_kv, num_seqs);
        let chosen = if pair { self.pair.clone() } else { self.flat.clone() };
        let layout = if pair { Layout::Pair } else { Layout::Flat };
        let bin_ctas = if pair { 2 } else { 1 };
        let num_bins = if pair { 1i64.max(sms / 2) } else { sms };
        let mut fin = Packing::default();
        if !self.pack(
            layout,
            chosen.cut.chunk,
            chosen.cut.splits(),
            num_bins,
            bin_ctas,
            chosen.cut.stream_order,
            MergeModel::Banded,
            true,
            &mut fin,
        ) {
            return Err(NoPlan::Invalid);
        }
        let num_work_rows = fin.num_pieces;
        let num_slots = fin.num_slots.max(1);
        let num_groups = fin.num_groups;
        let mut tiles_total = 0i64;
        let (mut t1, mut t2) = (NeumaierSum::default(), NeumaierSum::default());
        for q in 0..num_work_rows as usize {
            let pages = i64::from(self.work_rows[q * WORK_ROW_FIELDS + ROW_NUM_PAGES]);
            tiles_total += pages;
            let t = pages as f64;
            t2.add(t * t);
            t1.add(t);
        }
        let tiles_sum = t1.get();
        let piece_len = t2.get() / (if tiles_sum >= 1.0 { tiles_sum } else { 1.0 });
        let deep = pair && piece_len >= DEEP_PIECE;
        let tiles_per_cta = tiles_total as f64 / (sms / 2).max(1) as f64;
        let mode = if pair {
            if tiles_per_cta >= DEEP_TILES_PER_CTA {
                MODE_TWO_CTA_DEEP
            } else if two_cta(tiles_per_cta, total_q, max_kv, num_seqs) {
                if piece_len >= LEAD_PIECE {
                    MODE_TWO_CTA_LEAD
                } else {
                    MODE_TWO_CTA
                }
            } else if deep {
                MODE_PAIR_DEEP
            } else {
                MODE_PAIR
            }
        } else {
            MODE_FLAT
        };
        let mode_base = TACTIC_MODE_IDS * mode;
        let mut tactic = mode_base
            + if resid.is_some() {
                TACTIC_RESIDUAL
            } else {
                TACTIC_UNIFORM
            };
        if total_q >= LONG_Q_ROWS {
            tactic = mode_base
                + if total_q >= VERY_LONG_MEAN_Q * num_seqs {
                    TACTIC_VERY_LONG
                } else {
                    TACTIC_LONG
                };
        }
        // Rubin: the row-predicated replay tactics measured ~4% slower than the plain ones on medium collective-tile
        // launches (2-8K rows, see [`RUBIN`]).
        let balanced_two_cta_replay = !rubin
            && mode >= MODE_TWO_CTA
            && total_q >= BALANCED_REPLAY_Q_ROWS
            && (num_seqs == 1 || 2 * max_q <= total_q);
        if total_q >= REPLAY_Q_ROWS || balanced_two_cta_replay {
            tactic += TACTIC_REPLAY;
        }
        let mut precise_tactic = mode_base + TACTIC_PRECISE;
        if total_q <= SKEW_Q_ROWS {
            tactic += TACTIC_SET_IDS;
            precise_tactic += TACTIC_SET_IDS;
        }
        if total_q >= LONG_Q_ROWS {
            tactic += 2 * TACTIC_SET_IDS;
            precise_tactic += 2 * TACTIC_SET_IDS;
        }
        let num_merge_tasks = (self.merge_rows.len() / MERGE_ROW_FIELDS) as i64;
        let out = Plan {
            num_work_rows,
            num_cta_bins: num_bins + 1,
            num_merge_rows: num_merge_tasks.max(1),
            num_merge_bins: self.merge_bins.len() as i64,
            num_slots,
            num_groups,
            tactic: tactic as i32,
            precise_tactic: precise_tactic as i32,
            num_ctas: if pair { (sms / 2) * 2 } else { sms },
            pair,
        };
        if out.num_work_rows > max_work_rows
            || out.num_cta_bins > max_cta_bins
            || out.num_merge_rows > max_merge_rows
            || out.num_merge_bins > max_merge_bins
        {
            return Err(NoPlan::Capacity);
        }
        let uniform_mask = ((1i64 << uniform_k) - 1) as i32;
        for q in 0..num_work_rows as usize {
            let row = &mut work_rows[q * WORK_ROW_FIELDS..(q + 1) * WORK_ROW_FIELDS];
            row[..ROW_MASK].copy_from_slice(&self.work_rows[q * WORK_ROW_FIELDS..q * WORK_ROW_FIELDS + ROW_MASK]);
            row[ROW_MASK] = if resid.is_some() {
                ((1i64 << self.items(layout)[self.work_row_item[q] as usize].mask_k) - 1) as i32
            } else {
                uniform_mask
            };
        }
        cta_bins[..out.num_cta_bins as usize].copy_from_slice(&self.cta_bins[..out.num_cta_bins as usize]);
        if num_merge_tasks == 0 {
            merge_rows[..MERGE_ROW_FIELDS].fill(0);
        } else {
            merge_rows[..self.merge_rows.len()].copy_from_slice(&self.merge_rows);
        }
        merge_bins[..out.num_merge_bins as usize].copy_from_slice(&self.merge_bins[..out.num_merge_bins as usize]);
        Ok(out)
    }
}

/// The collective (2-CTA) tile for a pair launch of `tiles_per_cta` KV tiles per CTA pair (reference gates:
/// underfilled launches, long-prefix tails, single short sequences, long queries).
fn two_cta(tiles_per_cta: f64, total_q: i64, max_kv: i64, num_seqs: i64) -> bool {
    let underfilled = total_q < 6000 && tiles_per_cta >= 1500.0;
    let long_prefix_tail = total_q < 3000 && max_kv >= 160000 && tiles_per_cta >= 1100.0;
    let single_short = num_seqs == 1 && total_q <= 128 && max_kv >= 8192;
    let long_query = tiles_per_cta >= 600.0 && total_q >= 2048;
    tiles_per_cta >= TWO_CTA_TILES_PER_CTA || underfilled || long_prefix_tail || single_short || long_query
}

fn max_of(v: &[f64]) -> f64 {
    let mut m = v[0];
    for &x in &v[1..] {
        if x > m {
            m = x;
        }
    }
    m
}

thread_local! {
    static PLANNER: RefCell<Planner> = RefCell::new(Planner::default());
}

/// The work list of one KF launch for sequences of `q_lens` new tokens on `kv_lens` KV tokens each, on `sms`
/// persistent CTAs, written into the four output arrays (their lengths are the capacities): work rows of
/// [`WORK_ROW_FIELDS`], CTA bins, merge rows of [`MERGE_ROW_FIELDS`], merge bins. Search space: the default r3
/// ([`BASE_WAVES`]).
pub(super) fn plan(
    work_rows: &mut [i32],
    cta_bins: &mut [i32],
    merge_rows: &mut [i32],
    merge_bins: &mut [i32],
    q_lens: &[i32],
    kv_lens: &[i32],
    sms: i32,
) -> Result<Plan, NoPlan> {
    plan_arch(work_rows, cta_bins, merge_rows, merge_bins, q_lens, kv_lens, RUBIN, sms)
}

/// [`plan`] for a bundle of either arch (`rubin`: [`RUBIN`]).
#[allow(clippy::too_many_arguments)]
fn plan_arch(
    work_rows: &mut [i32],
    cta_bins: &mut [i32],
    merge_rows: &mut [i32],
    merge_bins: &mut [i32],
    q_lens: &[i32],
    kv_lens: &[i32],
    rubin: bool,
    sms: i32,
) -> Result<Plan, NoPlan> {
    let space = SearchSpace {
        chunk_divisors: &[],
        base_waves: &BASE_WAVES,
        dense_waves: &[],
        filler: false,
    };
    PLANNER.with(|p| {
        p.borrow_mut().plan(
            work_rows,
            cta_bins,
            merge_rows,
            merge_bins,
            q_lens,
            kv_lens,
            &space,
            rubin,
            i64::from(sms),
        )
    })
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn::kf::{MAX_CTA_BINS, MAX_MERGE_BINS, MAX_MERGE_ROWS, MAX_WORK_ROWS};

    /// Value of every output entry before a plan: entries the planner did not write keep it.
    const SENTINEL: i32 = 0x5a5a_5a5a;
    /// Output capacities of the engine's work list: work rows, CTA bins, merge rows, merge bins.
    const CAPS: [usize; 4] = [
        MAX_WORK_ROWS * WORK_ROW_FIELDS,
        MAX_CTA_BINS,
        MAX_MERGE_ROWS * MERGE_ROW_FIELDS,
        MAX_MERGE_BINS,
    ];
    /// The SM counts of the shipped KF sets.
    const SMS: [i32; 5] = [148, 152, 160, 208, 212];

    /// FNV-1a, 64 bit.
    struct Fnv(u64);

    impl Fnv {
        fn bytes(&mut self, b: &[u8]) {
            for &x in b {
                self.0 = (self.0 ^ u64::from(x)).wrapping_mul(0x100_0000_01b3);
            }
        }
        fn i64(&mut self, v: i64) {
            self.bytes(&v.to_le_bytes());
        }
        fn i32s(&mut self, v: &[i32]) {
            for x in v {
                self.bytes(&x.to_le_bytes());
            }
        }
    }

    /// SplitMix64.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        /// Uniform in `lo..=hi`.
        fn range(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() % (hi - lo + 1) as u64) as i64
        }
    }

    struct Case {
        q_lens: Vec<i32>,
        kv_lens: Vec<i32>,
        sms: i32,
        /// Lengths of the four output arrays given to the planner.
        caps: [usize; 4],
    }

    impl Case {
        /// A sequence of `q_len` new tokens on `prefix` cached ones.
        fn seq(&mut self, q_len: i64, prefix: i64) {
            self.q_lens.push(q_len as i32);
            self.kv_lens.push((q_len + prefix) as i32);
        }
    }

    /// The pinned inputs: short, long-KV, ragged, single-sequence, many-sequence, page-boundary, long-query, skewed,
    /// capacity-too-small, invalid, empty and tiny-grid launches over the shipped SM counts.
    fn cases() -> Vec<Case> {
        let mut rng = Rng(0x6b66_706c_616e_6e72);
        let mut out = Vec::new();
        for i in 0..384 {
            let mut c = Case {
                q_lens: Vec::new(),
                kv_lens: Vec::new(),
                sms: SMS[i % SMS.len()],
                caps: CAPS,
            };
            match i % 12 {
                0 => {
                    for _ in 0..rng.range(1, 4) {
                        c.seq(rng.range(1, 64), rng.range(0, 4096));
                    }
                }
                1 => {
                    for _ in 0..rng.range(1, 3) {
                        c.seq(rng.range(16, 512), rng.range(4096, 200_000));
                    }
                }
                2 => {
                    for _ in 0..rng.range(4, 32) {
                        c.seq(rng.range(1, 600), rng.range(0, 65_536));
                    }
                }
                3 => c.seq(rng.range(1, 4096), rng.range(0, 160_000)),
                4 => {
                    for _ in 0..rng.range(64, 256) {
                        c.seq(rng.range(1, 32), rng.range(0, 20_000));
                    }
                }
                5 => {
                    const Q_LENS: [i64; 10] = [1, 15, 16, 17, 31, 32, 33, 127, 128, 129];
                    for _ in 0..rng.range(1, 8) {
                        let q_len = Q_LENS[rng.range(0, 9) as usize];
                        let kv_len = (rng.range(1, 200) * 128 + rng.range(-1, 1)).max(q_len);
                        c.seq(q_len, kv_len - q_len);
                    }
                }
                6 => {
                    let num_seqs = rng.range(1, 4);
                    for _ in 0..num_seqs {
                        c.seq(rng.range(10_240, 30_720) / num_seqs, rng.range(0, 65_536));
                    }
                }
                7 => {
                    c.seq(rng.range(2048, 8192), rng.range(0, 100_000));
                    for _ in 0..rng.range(1, 40) {
                        c.seq(rng.range(1, 64), rng.range(4096, 100_000));
                    }
                }
                8 => {
                    for _ in 0..rng.range(1, 16) {
                        c.seq(rng.range(1, 2048), rng.range(4096, 120_000));
                    }
                    let k = rng.range(0, 3) as usize;
                    c.caps[k] = match k {
                        0 => rng.range(0, 64) as usize * WORK_ROW_FIELDS,
                        2 => rng.range(0, 8) as usize * MERGE_ROW_FIELDS,
                        _ => rng.range(0, i64::from(c.sms)) as usize,
                    };
                }
                9 => {
                    for _ in 0..rng.range(1, 6) {
                        c.seq(rng.range(1, 256), rng.range(0, 30_000));
                    }
                    let b = rng.range(0, c.q_lens.len() as i64 - 1) as usize;
                    match rng.range(0, 3) {
                        0 => c.kv_lens[b] = c.q_lens[b] - 1,
                        1 => c.q_lens[b] = -1,
                        2 => c.kv_lens[b] = -5,
                        _ => c.sms = 0,
                    }
                }
                10 => {
                    let all_empty = i % 24 == 10;
                    for _ in 0..rng.range(1, 8) {
                        let q_len = if all_empty || rng.range(0, 1) == 0 {
                            0
                        } else {
                            rng.range(1, 128)
                        };
                        c.seq(q_len, rng.range(0, 50_000));
                    }
                }
                _ => {
                    c.sms = rng.range(1, 8) as i32;
                    for _ in 0..rng.range(0, 4) {
                        c.seq(rng.range(1, 300), rng.range(0, 40_000));
                    }
                }
            }
            out.push(c);
        }
        out
    }

    /// FNV-1a over every case's result fields and output arrays (the written prefix, then the count of entries
    /// written beyond it), with the outcome counts [ok flat, ok pair, capacity, no work, invalid].
    fn fingerprint(rubin: bool) -> (u64, [i64; 5]) {
        let mut bufs = CAPS.map(|n| vec![SENTINEL; n]);
        let mut h = Fnv(0xcbf2_9ce4_8422_2325);
        let mut counts = [0i64; 5];
        for c in cases() {
            for b in &mut bufs {
                b.fill(SENTINEL);
            }
            let [work_rows, cta_bins, merge_rows, merge_bins] = &mut bufs;
            let r = plan_arch(
                &mut work_rows[..c.caps[0]],
                &mut cta_bins[..c.caps[1]],
                &mut merge_rows[..c.caps[2]],
                &mut merge_bins[..c.caps[3]],
                &c.q_lens,
                &c.kv_lens,
                rubin,
                c.sms,
            );
            let used = match r {
                Err(e) => {
                    // The planner's original status codes.
                    let code = match e {
                        NoPlan::Capacity => -1,
                        NoPlan::NoWork => -2,
                        NoPlan::Invalid => -3,
                    };
                    counts[(1 - code) as usize] += 1;
                    h.i64(code);
                    [0; 4]
                }
                Ok(p) => {
                    counts[usize::from(p.pair)] += 1;
                    for v in [
                        p.num_work_rows,
                        p.num_cta_bins,
                        p.num_merge_rows,
                        p.num_merge_bins,
                        p.num_slots,
                        p.num_groups,
                        i64::from(p.tactic),
                        i64::from(p.precise_tactic),
                        p.num_ctas,
                    ] {
                        h.i64(v);
                    }
                    h.i64(i64::from(p.pair));
                    [
                        p.num_work_rows as usize * WORK_ROW_FIELDS,
                        p.num_cta_bins as usize,
                        p.num_merge_rows as usize * MERGE_ROW_FIELDS,
                        p.num_merge_bins as usize,
                    ]
                }
            };
            for (k, b) in bufs.iter().enumerate() {
                h.i32s(&b[..used[k]]);
                h.i64(b[used[k]..].iter().filter(|&&x| x != SENTINEL).count() as i64);
            }
        }
        (h.0, counts)
    }

    /// The planner's outputs over [`cases`] are pinned: any change of arithmetic, order or tie breaking changes the
    /// fingerprint. Both bundle arches ([`RUBIN`]); the values were computed by the planner as first ported (with
    /// `RUBIN` set each way).
    #[test]
    fn plan_fingerprint() {
        assert_eq!(fingerprint(false), (0xdadf_f29e_67bb_6b64, [100, 200, 20, 31, 33]));
        assert_eq!(fingerprint(true), (0xa862_e442_8784_09b2, [195, 105, 20, 31, 33]));
    }
}
