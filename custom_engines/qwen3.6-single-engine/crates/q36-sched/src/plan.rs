// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scheduler <-> executor interface.
//!
//! Engine loop: `add_request`/`abort` -> `schedule()` -> executor runs the [`StepPlan`] -> `update(plan, result)`.
//! Prefill overlap lane (`SchedPolicy::overlap_max_decoders`): `schedule_prefill()` (called only between a decode
//! plan's `update` and the next `schedule`) may return a prefill-only plan, answered by `update_prefill(plan, result)`
//! once it completes, while decode plans keep cycling. Its `pre_ops` and slot inits must run after all work of the
//! decode plans scheduled before it, its forward and `post_ops` may overlap later decode plans: until
//! `update_prefill`, no decode plan touches the pages, checkpoints, slots or copies of its sequences.
//!
//! Execution-order contract for one step (the executor relies on it, the scheduler guarantees the rest):
//! 1. `pre_ops`, in order. They must complete before the forward touches any cache memory. They may evict a page
//!    to host that this step's forward then overwrites, and save a slot's GDN state from the previous step's
//!    verify sub-states before the slot is re-initialised.
//! 2. `SlotInit` of every `SeqWork` that has one (`GdnInit::FromCkpt` copies a device checkpoint into the slot).
//! 3. The forward over `seqs`.
//! 4. `post_ops`, in order. They must complete before step N+1's `pre_ops` start; they may overlap the host's
//!    scheduling of step N+1 (D2H backups of immutable cached pages, H2D prefetch for sequences that run in
//!    step N+1, GDN saves at prefill chunk positions). The executor may keep D2H backups running into later
//!    steps; it then orders every later access that conflicts with them (a write to the device page/checkpoint
//!    they read, any use of the host page/checkpoint they write) after them, so the guarantee holds per resource.
//!
//! Page ids index both the 10-layer target KV pool and the MTP-layer KV pool (one page table per sequence).

pub type ReqId = u64;

/// Sizes fixed at startup from the executor's memory plan.
#[derive(Clone, Debug)]
pub struct CacheConfig {
    /// Tokens per KV page (= prefix-cache block); 128.
    pub page_size: u32,
    /// Device KV pages (ids `0..n`); the same id indexes the target pool and the MTP-layer pool.
    pub num_kv_pages: u32,
    /// Dual-die target KV: pages `[0, die_split_page)` are in die 0's memory, the rest in die 1's (0 = one die). The
    /// scheduler stripes page tables by block position (block `i` on die `i % 2`); a page on the other die (a spill,
    /// counted in `CacheStats::kv_die_spills`) only when its die has neither free nor evictable pages.
    pub die_split_page: u32,
    /// Resident-sequence slots: GDN working state (+ spec sub-slots) + per-request sampler state.
    pub num_slots: u32,
    /// Device GDN checkpoints (SSM + conv window of all 30 GDN layers at a block boundary).
    pub num_ckpts: u32,
    /// Pinned-host KV pages (offload tier); 0 disables KV offload.
    pub num_host_kv_pages: u32,
    /// Pinned-host GDN checkpoints; 0 disables checkpoint offload.
    pub num_host_ckpts: u32,
    /// Max MTP draft tokens per decode step (page reservations). A step drafts and verifies at most
    /// this many, fewer under `SchedPolicy::spec_tiers`.
    pub num_spec: u32,
    /// Token budget per step (sum of `tokens.len()` over all `SeqWork`).
    pub max_step_tokens: u32,
    /// Max `SeqWork` per step (decode graph bucket max).
    pub max_seqs: u32,
    /// Bytes of one KV page over all KV pools (target + MTP); metrics and offload accounting only.
    pub kv_page_bytes: u64,
    /// Bytes of one GDN checkpoint; metrics and offload accounting only.
    pub ckpt_bytes: u64,
    /// Per-step image scratch of a compressed KV format (q36-engine `--kv-format rubikv`), in pages: every prefill
    /// chunk of a step needs ceil(L / page_size) of them (L = its KV length after the step). Work beyond it waits a
    /// step (`SchedMetrics::scratch_deferrals`). 0 = no limit.
    pub image_scratch_pages: u32,
    /// Window pages of a compressed KV format's FP8 window (q36-engine `--kv-format rubikv`; cache.rs module doc),
    /// ids `0..n`; 0 = none. Needs `num_host_ckpts` 0.
    pub num_win_pages: u32,
    /// Window pages `[0, win_die_split)` are in die 0's memory, the rest in die 1's (0 = one die); block `i` on die
    /// `i % 2` as KV pages.
    pub win_die_split: u32,
}

/// Scheduling and cache-retention policy. All knobs are general (no workload offsets).
#[derive(Clone, Debug)]
pub struct SchedPolicy {
    /// Max prefill tokens per prefill step (after decode tokens are taken from `max_step_tokens`).
    pub max_prefill_tokens: u32,
    /// Prefill runs on every n-th step while decodes are running (1 = every step); the lower bound of the
    /// load-adaptive interval below. Steps without decodes always prefill.
    pub prefill_interval: u32,
    /// Load-adaptive prefill interval (0 = off): while D sequences decode, prefill runs every
    /// `clamp(1 + min(D, 2 * peak - D) / prefill_interval_per_decoders, prefill_interval, prefill_interval_max)`-th
    /// step (peak = `prefill_interval_peak_decoders`). A prefill-carrying (mixed) step stalls every decoder by its
    /// prefill time; at mid-size decode batches that time is concave in the prefill tokens, so merging prefills saves
    /// decoder time, and deferring costs the pending requests a few short steps. At small batches the deferral costs
    /// more than it saves, and at large decode batches the per-token prefill cost is linear, so merging only removes
    /// decoders; hence the fall-off.
    pub prefill_interval_per_decoders: u32,
    /// Upper bound of the load-adaptive prefill interval.
    pub prefill_interval_max: u32,
    /// Decoders at which the adaptive interval peaks; it falls back to 1 at twice this many (0 = no fall-off).
    pub prefill_interval_peak_decoders: u32,
    /// Executor can export GDN state at a 128-aligned position inside a prefill chunk. If false, the
    /// scheduler ends the prompt's second-to-last chunk at the prompt's last block boundary instead.
    pub interior_prefill_saves: bool,
    /// Minimum distance (tokens) between checkpoints saved at ordinary prefill chunk ends. The prompt-tail
    /// boundary and branch points are always saved.
    pub prefill_ckpt_min_spacing: u32,
    /// Save a GDN checkpoint every n-th block boundary crossed during decode (0 disables decode saves).
    pub decode_ckpt_interval_blocks: u32,
    /// Drop a sequence's previous decode checkpoint when it saves a newer one, unless it was reused.
    pub drop_superseded_decode_ckpts: bool,
    /// When a request that resumed from checkpoint X saves its own prompt-tail checkpoint deeper on the same
    /// path, X becomes a preferred eviction victim unless more than one request resumed from it.
    pub supersede_resumed_ckpts: bool,
    /// Save a checkpoint at the end of a cached KV run that is longer than its deepest checkpoint (the point
    /// where a new prompt branches off a cached path).
    pub branch_ckpts: bool,
    /// Free+evictable pages kept in reserve when admitting a request.
    pub admission_watermark_pages: u32,
    /// Mark a new request's cached prefix as used when the request arrives, not only when it is admitted: a queued
    /// request's prefix then stays ahead of the LRU victims while it waits.
    pub touch_on_arrival: bool,
    /// Order of device KV and host KV eviction among unreferenced blocks of the same class (uncovered blocks always
    /// go first).
    pub kv_evict_order: EvictOrder,
    /// Keep the oldest n evictable covered device KV pages backed up on host (async D2H in `post_ops`).
    pub backup_window_pages: u32,
    /// Keep the oldest n evictable ordinary (not preferred-victim) device checkpoints backed up on host.
    pub backup_window_ckpts: u32,
    /// Bytes of background backup copies issued per step, for KV pages and for checkpoints each (a shared budget
    /// let KV backups starve checkpoints, whose evictions then copied synchronously in `pre_ops`). Raised per
    /// kind to twice the recent per-step eviction rate of ordinary victims.
    pub max_backup_bytes_per_step: u64,
    /// Load-adaptive MTP draft count: `(D, k)` pairs, ascending in D; a step with more than D decoding sequences
    /// drafts and verifies at most k tokens, k of the last such pair (`num_spec` below the first D; k is capped at
    /// `num_spec`). Each extra draft costs a draft pass plus a verify row per decoder: at a few decoders the draft
    /// pass dominates, at many the verify rows, so the best count need not be monotone in load (e.g. `0:5,4:6`
    /// with `num_spec` 6 drafts 5 at 1..4 decoders). Empty = always `num_spec`.
    pub spec_tiers: Vec<(u32, u32)>,
    /// Prefill overlap lane (0 = off): while 1 to `overlap_max_decoders - 1` sequences are ready to decode, prefills
    /// leave the decode steps and run as prefill-only plans (`Scheduler::schedule_prefill`), which the executor
    /// runs on a low-priority stream concurrently with decode-only steps, so decoders no longer stall for the
    /// prefill time of mixed steps. One prefill-only plan is in flight at a time; decode
    /// steps carry no prefills while it is, nor while the decoder count is in that range. With no decoders, or at
    /// least `overlap_max_decoders`, prefills go into decode steps (`prefill_interval*`).
    pub overlap_max_decoders: u32,
    /// Token budget of one prefill-only plan (also capped by `max_prefill_tokens` and `max_step_tokens`); the
    /// executor's overlap workspace holds this many rows.
    pub overlap_max_tokens: u32,
    /// Fewest ready decoders for prefill-only plans (default 1; 0 also sends prefills without any decoder to the
    /// lane: tests and reference runs of the lane path, no use in serving).
    pub overlap_min_decoders: u32,
}

/// Eviction order of cached KV blocks (device and host). Paths are always ranked leaf below prefix, so a path
/// loses its tail first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvictOrder {
    /// Least recently used path first.
    Lru,
    /// Idle-time aware: a path counts as used one observed return gap after its last use. The gap is the time (in
    /// cache touches) between the release of the path a request resumes from and that request's arrival, so
    /// sessions that come back after long pauses outrank recently idle paths whose sessions returned quickly in the
    /// past (or never).
    IdleGap,
    /// Recompute-cost aware (GreedyDual): a path touched at eviction level L ranks at L + cost, cost = prefill time
    /// per block at the path's depth relative to a shallow block (1 + depth / 115K tokens: attention over the
    /// context equals the rest of the per-token prefill cost at ~115K); the level rises to each
    /// victim's rank. Equal costs give LRU.
    Cost,
}

impl Default for SchedPolicy {
    fn default() -> Self {
        Self {
            max_prefill_tokens: 8192,
            prefill_interval: 1,
            prefill_interval_per_decoders: 12,
            prefill_interval_max: 8,
            prefill_interval_peak_decoders: 80,
            interior_prefill_saves: true,
            prefill_ckpt_min_spacing: 4096,
            decode_ckpt_interval_blocks: 1,
            drop_superseded_decode_ckpts: true,
            supersede_resumed_ckpts: true,
            branch_ckpts: true,
            admission_watermark_pages: 16,
            touch_on_arrival: false,
            kv_evict_order: EvictOrder::Lru,
            backup_window_pages: 2048,
            backup_window_ckpts: 64,
            max_backup_bytes_per_step: 256 << 20,
            spec_tiers: Vec::new(),
            overlap_max_decoders: 0,
            overlap_max_tokens: 8192,
            overlap_min_decoders: 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: -1,
            top_p: 1.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Request {
    pub id: ReqId,
    pub prompt: Vec<u32>,
    pub max_tokens: u32,
    pub sampling: SamplingParams,
    /// Applied by the scheduler on every committed token. The server adds the model's EOS ids here unless
    /// `ignore_eos` is set.
    pub stop_token_ids: Vec<u32>,
    pub ignore_eos: bool,
    /// Chain hashes of the prompt's full blocks (`hash::extend_hashes` at `CacheConfig::page_size`), computed by the
    /// submitter off the engine thread (hashing a long prompt is not free). Empty: the scheduler computes them; a list of
    /// any other length than the prompt's full blocks is ignored.
    pub block_hashes: Vec<crate::hash::BlockHash>,
}

#[derive(Clone, Debug, Default)]
pub struct StepPlan {
    /// Run before the forward, in order.
    pub pre_ops: Vec<CacheOp>,
    /// Any order; results come back in the same order.
    pub seqs: Vec<SeqWork>,
    /// Run after the forward, in order; complete before the next step's `pre_ops`.
    pub post_ops: Vec<CacheOp>,
    /// MTP drafts each sampling sequence (`Decode`, `Prefill { last: true }`) produces for its next step (<=
    /// `CacheConfig::num_spec`). Decode works verify `tokens.len() - 1` drafts, the same count for every decode of
    /// a step (at most this step's `num_draft`).
    pub num_draft: u32,
}

impl StepPlan {
    pub fn is_empty(&self) -> bool {
        self.pre_ops.is_empty() && self.seqs.is_empty() && self.post_ops.is_empty()
    }
    pub fn num_tokens(&self) -> usize {
        self.seqs.iter().map(|s| s.tokens.len()).sum()
    }
}

#[derive(Clone, Debug)]
pub struct SeqWork {
    pub req: ReqId,
    /// Stable while the sequence is resident.
    pub slot: u32,
    /// First step on this slot (new request or resumed after preemption).
    pub init: Option<SlotInit>,
    /// Prefill chunk, or `[last_committed, d1..dk]` for decode.
    pub tokens: Vec<u32>,
    /// Absolute position of `tokens[0]`; KV and GDN state cover exactly `[0, start_pos)`.
    pub start_pos: u32,
    /// Page table covering `[0, start_pos + tokens.len())`, plus `num_spec` more positions for sequences that
    /// sample (`Decode`, `Prefill { last: true }`): the draft loop writes MTP-layer KV up to there.
    pub pages: Vec<u32>,
    /// With window pages (`CacheConfig::num_win_pages`): the window page of each block of `pages` (`WIN_NONE`
    /// where none). Blocks of the keys the step reads from the window ([ws(start_pos), start_pos)) and of every
    /// row it writes into the window have one; the step writes window rows only into blocks at or after
    /// `start_pos / page_size` (pages private to this sequence). Empty without window pages.
    pub win_pages: Vec<u32>,
    pub kind: WorkKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkKind {
    /// `last` => the chunk ends the known tokens: sample one token and produce drafts.
    Prefill { last: bool },
    /// Verify `tokens[1..]` as drafts.
    Decode,
}

#[derive(Clone, Debug)]
pub struct SlotInit {
    pub sampling: SamplingParams,
    /// Full original prompt for a request with a repetition penalty (its penalty token set; cached prefix tokens
    /// never reach the executor otherwise), empty for other requests (no copy).
    pub prompt: std::sync::Arc<[u32]>,
    pub prompt_len: u32,
    /// Already committed output (non-empty only on resume) -> penalty state.
    pub output_tokens: Vec<u32>,
    pub gdn: GdnInit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnInit {
    /// `start_pos == 0`: zero SSM and conv state.
    Zero,
    /// Restore the device checkpoint taken at `start_pos`.
    FromCkpt(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheOp {
    /// Save the slot's GDN state as of absolute position `pos` (= tokens consumed) into device checkpoint
    /// `ckpt`. In `pre_ops`: `pos` is one of the verify positions the slot committed in the previous step.
    /// In `post_ops`: `pos` is a multiple of `page_size` in `(start_pos, start_pos + len]` of this step's
    /// prefill chunk for that slot (interior only if `SchedPolicy::interior_prefill_saves`).
    GdnSave {
        slot: u32,
        pos: u32,
        ckpt: u32,
    },
    /// Copy a device page (target + MTP pools) to a host page.
    KvToHost {
        page: u32,
        host_page: u32,
    },
    KvFromHost {
        host_page: u32,
        page: u32,
    },
    /// Device page to device page (copy-on-write of a shared partial page).
    KvCopy {
        src: u32,
        dst: u32,
    },
    CkptToHost {
        ckpt: u32,
        host_ckpt: u32,
    },
    CkptFromHost {
        host_ckpt: u32,
        ckpt: u32,
    },
}

/// Same order as `plan.seqs`.
#[derive(Clone, Debug, Default)]
pub struct StepResult {
    pub seqs: Vec<SeqResult>,
}

#[derive(Clone, Debug, Default)]
pub struct SeqResult {
    /// Newly committed tokens (accepted drafts + bonus/sample); empty for a non-last prefill chunk.
    pub tokens: Vec<u32>,
    /// MTP drafts for the next decode step (len `StepPlan::num_draft` when `tokens` is non-empty); they (or the
    /// first ones, see `StepPlan::num_draft`) become `tokens[1..]` of the sequence's next `Decode` work. An executor that keeps drafts on the device (ModelExecutor does, so
    /// it can return before its draft loop finishes) returns placeholders and fills those verify rows itself.
    pub drafts: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Abort,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// Newly committed output tokens of a running request.
    Tokens { id: ReqId, tokens: Vec<u32> },
    /// Final event of a request; `tokens` are the last committed tokens (not repeated in a `Tokens` event).
    Finished {
        id: ReqId,
        tokens: Vec<u32>,
        reason: FinishReason,
        prompt_tokens: u32,
        completion_tokens: u32,
        /// Prefix-cache hit tokens of the request's first admission.
        cached_tokens: u32,
    },
}
