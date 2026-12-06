// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Continuous-batching scheduler over the prefix cache.
//!
//! Per step: every resident decode sequence verifies `1 + k` tokens (oldest first; k <= num_spec drafts, fewer at
//! high decoder counts, see `SchedPolicy::spec_tiers`); on prefill steps
//! (every step without decodes; while D sequences decode, every k-th step with k growing with D up to a peak and
//! falling back to 1 beyond it, see `SchedPolicy::prefill_interval_per_decoders`) the remaining token budget,
//! capped by `max_prefill_tokens`, goes to resident prefills oldest first, then to new admissions in FCFS order. The
//! head of the waiting queue is never bypassed (TTFT fairness).
//!
//! Prefill overlap lane (`SchedPolicy::overlap_max_decoders`): while 1 to `overlap_max_decoders - 1` sequences
//! are ready to decode, the prefill section above (same order, budget `overlap_max_tokens`) goes to prefill-only
//! plans (`schedule_prefill` / `update_prefill`, one in flight) that run beside decode-only steps. Until its
//! `update_prefill`, decode steps carry no prefills or admissions, never preempt its sequences (also those it
//! admitted to run later), defer their aborts, and leave its host-load copies uncommitted.
//!
//! Admission: longest cached prefix whose GDN checkpoint exists (block-aligned, at most `len - 1`), host-resident
//! parts loaded (prefetched in `post_ops` when other work runs this step), then admitted only if the rest of
//! the prompt fits next to the remaining prefill reservations of resident sequences.
//!
//! Preemption: when a resident sequence cannot get a page, the youngest resident sequence not already in the
//! plan is preempted (or the requester itself if it is the youngest). Preemption releases the sequence into
//! the prefix cache: its full blocks and checkpoints stay cached (and go to host under pressure), so resuming
//! recomputes only the tail after its last checkpoint.
//!
//! GDN checkpoint placement (block-aligned, general): the last block boundary of the known tokens when a prefill
//! reaches them (prompt tail), ordinary prefill chunk ends at least `prefill_ckpt_min_spacing` apart, the end
//! of a cached KV run that extends past its deepest checkpoint (branch point), and every
//! `decode_ckpt_interval_blocks`-th boundary crossed during decode (a sequence's previous unreused decode
//! checkpoint is dropped when superseded).
//!
//! Checkpoint retention (eviction preference, nothing is dropped early except superseded decode checkpoints):
//! prompt tails and branch points carry a reuse credit. When a request resumes from checkpoint X saved by an
//! earlier request, the other resume points that earlier request left (e.g. its decode tail when the client
//! sent re-tokenised or replaced history, or its prompt tail when the client continued from the model's
//! output) become preferred victims; when the resuming request saves its own prompt tail, X does too (pin own
//! checkpoint, retire superseded), unless several requests resumed from it.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::cache::{block_die, window_start, Cache, CacheStats, NodeId, Ops, WIN_NONE};
use crate::hash::{extend_hashes, BlockHash, FastMap};
use crate::plan::*;

#[derive(Clone, Debug, Default)]
pub struct SchedMetrics {
    pub running: u32,
    pub waiting: u32,
    pub steps: u64,
    pub requests_finished: u64,
    /// Prompt tokens of first admissions (== prefix-cache query tokens).
    pub prompt_tokens: u64,
    /// Prefix-cache hit tokens of first admissions.
    pub prefix_hit_tokens: u64,
    /// Hit tokens when resuming preempted sequences.
    pub resume_hit_tokens: u64,
    pub computed_prefill_tokens: u64,
    pub preemptions: u64,
    /// Decode verify steps (one per sequence per step).
    pub spec_drafts: u64,
    pub spec_draft_tokens: u64,
    pub spec_accepted_tokens: u64,
    pub kv_pages_total: u32,
    pub kv_pages_free: u32,
    /// Unreferenced cached pages (reclaimable).
    pub kv_pages_cached: u32,
    pub ckpts_total: u32,
    pub ckpts_used: u32,
    pub host_kv_pages_used: u32,
    pub host_ckpts_used: u32,
    pub kv_page_bytes: u64,
    pub ckpt_bytes: u64,
    /// Prefill chunks deferred by `CacheConfig::image_scratch_pages`.
    pub scratch_deferrals: u64,
    /// Window pages (`CacheConfig::num_win_pages`): total and free.
    pub win_pages_total: u32,
    pub win_pages_free: u32,
    pub cache: CacheStats,
}

impl SchedMetrics {
    pub fn offload_bytes_d2h(&self) -> u64 {
        self.cache.kv_to_host * self.kv_page_bytes + self.cache.ckpt_to_host * self.ckpt_bytes
    }
    pub fn offload_bytes_h2d(&self) -> u64 {
        self.cache.kv_from_host * self.kv_page_bytes + self.cache.ckpt_from_host * self.ckpt_bytes
    }

    /// Prometheus text exposition; vLLM names where they exist, `q36:` otherwise.
    pub fn prometheus(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        let mut m = |name: &str, kind: &str, help: &str, v: f64| {
            let _ = writeln!(
                s,
                "# HELP {name} {help}\n# TYPE {name} {kind}\n{name}{{engine=\"0\"}} {v}"
            );
        };
        let usage = if self.kv_pages_total == 0 {
            0.0
        } else {
            1.0 - (self.kv_pages_free + self.kv_pages_cached) as f64 / self.kv_pages_total as f64
        };
        m(
            "vllm:num_requests_running",
            "gauge",
            "Requests resident on the engine.",
            self.running as f64,
        );
        m(
            "vllm:num_requests_waiting",
            "gauge",
            "Requests waiting for admission.",
            self.waiting as f64,
        );
        m(
            "vllm:prompt_tokens_total",
            "counter",
            "Prompt tokens.",
            self.prompt_tokens as f64,
        );
        m(
            "vllm:prefix_cache_queries_total",
            "counter",
            "Prefix cache queried tokens.",
            self.prompt_tokens as f64,
        );
        m(
            "vllm:prefix_cache_hits_total",
            "counter",
            "Prefix cache hit tokens.",
            self.prefix_hit_tokens as f64,
        );
        m(
            "vllm:num_preemptions_total",
            "counter",
            "Preemptions.",
            self.preemptions as f64,
        );
        m(
            "vllm:spec_decode_num_drafts_total",
            "counter",
            "Speculative verify steps.",
            self.spec_drafts as f64,
        );
        m(
            "vllm:spec_decode_num_draft_tokens_total",
            "counter",
            "Draft tokens.",
            self.spec_draft_tokens as f64,
        );
        m(
            "vllm:spec_decode_num_accepted_tokens_total",
            "counter",
            "Accepted draft tokens.",
            self.spec_accepted_tokens as f64,
        );
        m(
            "vllm:kv_cache_usage_perc",
            "gauge",
            "Fraction of KV pages referenced by resident requests.",
            usage,
        );
        m(
            "q36:requests_finished_total",
            "counter",
            "Finished requests.",
            self.requests_finished as f64,
        );
        m(
            "q36:steps_total",
            "counter",
            "Scheduled steps.",
            self.steps as f64,
        );
        m(
            "q36:resume_hit_tokens_total",
            "counter",
            "Prefix hit tokens on resume after preemption.",
            self.resume_hit_tokens as f64,
        );
        m(
            "q36:image_scratch_deferrals_total",
            "counter",
            "Prefill chunks deferred a step because their FP8 images exceeded the step's image scratch (compressed KV).",
            self.scratch_deferrals as f64,
        );
        m(
            "q36:computed_prefill_tokens_total",
            "counter",
            "Prefill tokens computed.",
            self.computed_prefill_tokens as f64,
        );
        m(
            "q36:kv_pages_total",
            "gauge",
            "Device KV pages.",
            self.kv_pages_total as f64,
        );
        m(
            "q36:kv_pages_free",
            "gauge",
            "Free device KV pages.",
            self.kv_pages_free as f64,
        );
        m(
            "q36:kv_pages_cached",
            "gauge",
            "Unreferenced cached device KV pages.",
            self.kv_pages_cached as f64,
        );
        m(
            "q36:gdn_ckpts_total",
            "gauge",
            "Device GDN checkpoints.",
            self.ckpts_total as f64,
        );
        m(
            "q36:gdn_ckpts_used",
            "gauge",
            "Device GDN checkpoints in use.",
            self.ckpts_used as f64,
        );
        m(
            "q36:host_kv_pages_used",
            "gauge",
            "Host KV pages in use.",
            self.host_kv_pages_used as f64,
        );
        m(
            "q36:host_gdn_ckpts_used",
            "gauge",
            "Host GDN checkpoints in use.",
            self.host_ckpts_used as f64,
        );
        m(
            "q36:kv_bytes_used",
            "gauge",
            "Device KV bytes allocated.",
            ((self.kv_pages_total - self.kv_pages_free) as u64 * self.kv_page_bytes) as f64,
        );
        m(
            "q36:gdn_ckpt_bytes_used",
            "gauge",
            "Device GDN checkpoint bytes allocated.",
            (self.ckpts_used as u64 * self.ckpt_bytes) as f64,
        );
        m(
            "q36:offload_d2h_bytes_total",
            "counter",
            "Bytes copied device to host.",
            self.offload_bytes_d2h() as f64,
        );
        m(
            "q36:offload_h2d_bytes_total",
            "counter",
            "Bytes copied host to device.",
            self.offload_bytes_h2d() as f64,
        );
        m(
            "q36:evict_kv_copies_total",
            "counter",
            "Device KV pages copied to host at eviction (pre-step D2H on the compute stream: no backup existed).",
            self.cache.kv_evict_copies as f64,
        );
        m(
            "q36:evict_ckpt_copies_total",
            "counter",
            "GDN checkpoints copied to host at eviction (pre-step D2H on the compute stream: no backup existed).",
            self.cache.ckpt_evict_copies as f64,
        );
        m(
            "q36:kv_pages_dropped_total",
            "counter",
            "Cached KV pages dropped without host copy.",
            self.cache.kv_dropped as f64,
        );
        m(
            "q36:gdn_ckpts_dropped_total",
            "counter",
            "GDN checkpoints dropped from all tiers.",
            self.cache.ckpt_dropped as f64,
        );
        m(
            "q36:gdn_ckpts_superseded_dropped_total",
            "counter",
            "Of gdn_ckpts_dropped_total: superseded decode checkpoints dropped when their sequence saved a newer one.",
            self.cache.ckpt_superseded_dropped as f64,
        );
        m(
            "q36:kv_die_spills_total",
            "counter",
            "Die-local KV: device pages allocated on the other die than their block position's.",
            self.cache.kv_die_spills as f64,
        );
        if self.win_pages_total > 0 {
            m(
                "q36:win_pages_total",
                "gauge",
                "Window pages (FP8 window of the compressed KV format).",
                self.win_pages_total as f64,
            );
            m("q36:win_pages_free", "gauge", "Free window pages.", self.win_pages_free as f64);
            m(
                "q36:win_die_spills_total",
                "counter",
                "Window pages allocated on the other die than their block position's.",
                self.cache.win_die_spills as f64,
            );
            m(
                "q36:win_ckpt_evictions_total",
                "counter",
                "Device GDN checkpoints evicted to free a window page.",
                self.cache.win_ckpt_evictions as f64,
            );
        }
        s
    }
}

/// Result of [`Scheduler::audit`].
#[derive(Clone, Debug, Default)]
pub struct AuditReport {
    /// Nothing resident, waiting or pending.
    pub idle: bool,
    /// Violated invariants (empty = consistent).
    pub issues: Vec<String>,
    pub kv_pages_total: u32,
    pub kv_pages_free: u32,
    /// Unreferenced cached pages (reclaimable).
    pub kv_pages_cached: u32,
    pub ckpts_total: u32,
    pub ckpts_free: u32,
    pub ckpts_cached: u32,
    pub host_kv_pages_used: u32,
    pub host_ckpts_used: u32,
    pub slots_total: u32,
    pub slots_free: u32,
}

struct Seq {
    req: Request,
    prompt_len: u32,
    /// `SlotInit::prompt`: the prompt for a request with a repetition penalty, else empty (no copy).
    penalty_prompt: Arc<[u32]>,
    tokens: Vec<u32>,
    hashes: Vec<BlockHash>,
    running: bool,
    decode: bool,
    num_computed: u32,
    pages: Vec<u32>,
    /// Blocks registered in the cache; `last_node` is the node of block `registered - 1`.
    registered: u32,
    last_node: Option<(NodeId, BlockHash)>,
    slot: Option<u32>,
    drafts: Vec<u32>,
    init_pending: Option<GdnInit>,
    restore_pin: Option<u32>,
    ready_step: u64,
    admit_step: u64,
    admit_order: u64,
    last_ckpt_pos: u32,
    branch_pos: u32,
    /// (pos, device ckpt, kind) saved by this step's post_ops.
    prefill_save: Option<(u32, u32, SaveKind)>,
    decode_ckpt: Option<(NodeId, BlockHash)>,
    /// Checkpoint node this residency restored from.
    restore_node: Option<(NodeId, BlockHash)>,
    cached_tokens: Option<u32>,
    aborted: bool,
    preempted_step: u64,
    /// Observed return gap of the session in cache ticks (`EvictOrder::IdleGap`), 0 when unknown.
    gap: u64,
    /// Window pages per block (`WIN_NONE` where none; empty without window pages): referenced by this sequence.
    wpages: Vec<u32>,
    /// Blocks below this hold no window page of this sequence.
    wtrim: u32,
}

impl Seq {
    fn completion_len(&self) -> u32 {
        self.tokens.len() as u32 - self.prompt_len
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SaveKind {
    /// Ordinary prefill chunk end.
    Plain,
    /// End of a cached KV run the request branched off.
    Branch,
    /// Last block boundary of the known tokens.
    Tail,
}

struct PendingSave {
    slot: u32,
    pos: u32,
    hash: BlockHash,
    seq: Option<ReqId>,
    release_slot: bool,
    prev_decode: Option<(NodeId, BlockHash)>,
    creator: ReqId,
    /// Window pages of the blocks a hit at `pos` reads, referenced until the save is flushed.
    win: Vec<u32>,
}

pub struct Scheduler {
    cfg: CacheConfig,
    pol: SchedPolicy,
    cache: Cache,
    seqs: FastMap<ReqId, Seq>,
    waiting: VecDeque<ReqId>,
    /// Resident sequences in admission order.
    running: Vec<ReqId>,
    free_slots: Vec<u32>,
    pending_saves: Vec<PendingSave>,
    /// Checkpoints saved per request (branch points excluded), for sibling superseding.
    created: FastMap<ReqId, Vec<(NodeId, BlockHash)>>,
    events: Vec<Event>,
    step: u64,
    steps_since_prefill: u32,
    inflight: bool,
    /// A prefill-only plan (`schedule_prefill`) awaits `update_prefill`: its sequences (also those it admitted
    /// without running them) and its host-load copies, committed when it completes.
    prefill_inflight: bool,
    prefill_ids: Vec<ReqId>,
    prefill_copies: Vec<(NodeId, BlockHash)>,
    admit_counter: u64,
    m: SchedMetrics,
}

fn blocks(tokens: u32, b: u32) -> u32 {
    tokens.div_ceil(b)
}

/// Returns whether a prompt of length `prompt_len` fits in the KV pool under `cfg` and `pol`,
/// using the exact admission check performed by [`Scheduler::add_request`].
pub fn prompt_fits_kv(prompt_len: u32, cfg: &CacheConfig, pol: &SchedPolicy) -> bool {
    if prompt_len == 0 || cfg.page_size == 0 {
        return false;
    }
    let Some(needed_tokens) = prompt_len
        .checked_add(1)
        .and_then(|v| v.checked_add(cfg.num_spec.saturating_mul(2)))
    else {
        return false;
    };
    blocks(needed_tokens, cfg.page_size)
        .checked_add(pol.admission_watermark_pages)
        .is_some_and(|need| need <= cfg.num_kv_pages)
}

impl Scheduler {
    pub fn new(cfg: CacheConfig, pol: SchedPolicy) -> Self {
        assert!(cfg.page_size > 0 && cfg.num_spec + 1 < cfg.page_size);
        assert!(cfg.max_step_tokens > cfg.num_spec && cfg.max_seqs > 0 && cfg.num_slots > 0);
        let mut cache = Cache::new(
            cfg.num_kv_pages,
            cfg.die_split_page,
            cfg.num_ckpts,
            cfg.num_host_kv_pages,
            cfg.num_host_ckpts,
            pol.kv_evict_order,
        );
        if cfg.num_win_pages > 0 {
            // A step reads at most 9 window blocks below its first row and writes up to its end, so a sequence
            // holds about 10 between steps.
            assert!(cfg.num_host_ckpts == 0, "window pages keep checkpoints on device (num_host_ckpts 0)");
            assert!(cfg.num_win_pages >= 11 * cfg.num_slots, "window pages: at least 11 per slot");
            cache.set_window(cfg.num_win_pages, cfg.win_die_split, cfg.page_size);
        }
        let m = SchedMetrics {
            win_pages_total: cfg.num_win_pages,
            kv_pages_total: cfg.num_kv_pages,
            ckpts_total: cfg.num_ckpts,
            kv_page_bytes: cfg.kv_page_bytes,
            ckpt_bytes: cfg.ckpt_bytes,
            ..Default::default()
        };
        Self {
            free_slots: (0..cfg.num_slots).rev().collect(),
            cfg,
            pol,
            cache,
            seqs: FastMap::default(),
            waiting: VecDeque::new(),
            running: Vec::new(),
            pending_saves: Vec::new(),
            created: FastMap::default(),
            events: Vec::new(),
            step: 0,
            steps_since_prefill: 0,
            inflight: false,
            prefill_inflight: false,
            prefill_ids: Vec::new(),
            prefill_copies: Vec::new(),
            admit_counter: 0,
            m,
        }
    }

    pub fn config(&self) -> &CacheConfig {
        &self.cfg
    }
    pub fn policy(&self) -> &SchedPolicy {
        &self.pol
    }
    pub fn num_running(&self) -> usize {
        self.running.len()
    }
    pub fn num_waiting(&self) -> usize {
        self.waiting.len()
    }
    pub fn has_work(&self) -> bool {
        !self.running.is_empty() || !self.waiting.is_empty() || !self.pending_saves.is_empty() || self.prefill_inflight
    }

    /// Steps between prefill steps while `decoders` sequences decode (`SchedPolicy::prefill_interval_per_decoders`).
    fn prefill_interval(&self, decoders: usize) -> u32 {
        let lo = self.pol.prefill_interval.max(1);
        let d = decoders as u32;
        let d = match self.pol.prefill_interval_peak_decoders {
            0 => d,
            peak => d.min((2 * peak).saturating_sub(d)),
        };
        match self.pol.prefill_interval_per_decoders {
            0 => lo,
            per => (1 + d / per).clamp(lo, self.pol.prefill_interval_max.max(lo)),
        }
    }

    /// MTP drafts of a step with `decoders` decoding sequences (`SchedPolicy::spec_tiers`): the k of the last tier
    /// whose D is below `decoders`, `num_spec` below the first.
    pub fn draft_count(&self, decoders: u32) -> u32 {
        self.pol
            .spec_tiers
            .iter()
            .rev()
            .find(|&&(d, _)| decoders > d)
            .map_or(self.cfg.num_spec, |&(_, k)| k.min(self.cfg.num_spec))
    }

    pub fn add_request(&mut self, r: Request) {
        assert!(
            !self.seqs.contains_key(&r.id),
            "duplicate request id {}",
            r.id
        );
        let id = r.id;
        let plen = r.prompt.len() as u32;
        let fits = prompt_fits_kv(plen, &self.cfg, &self.pol);
        if plen == 0 || !fits || r.max_tokens == 0 {
            let reason = if r.max_tokens == 0 && plen > 0 && fits {
                FinishReason::Length
            } else {
                FinishReason::Abort
            };
            self.events.push(Event::Finished {
                id,
                tokens: vec![],
                reason,
                prompt_tokens: plen,
                completion_tokens: 0,
                cached_tokens: 0,
            });
            return;
        }
        let penalty_prompt: Arc<[u32]> =
            if r.sampling.repetition_penalty != 1.0 { r.prompt.as_slice().into() } else { Arc::new([]) };
        let mut req = r;
        let tokens = std::mem::take(&mut req.prompt);
        let mut hashes = std::mem::take(&mut req.block_hashes);
        if hashes.len() != tokens.len() / self.cfg.page_size as usize {
            hashes.clear();
        }
        let mut gap = 0;
        let idle_gap = self.pol.kv_evict_order == EvictOrder::IdleGap;
        if self.pol.touch_on_arrival || idle_gap {
            let b = self.cfg.page_size;
            extend_hashes(&mut hashes, &tokens, b as usize);
            let path = self.cache.lookup(&hashes[..((plen - 1) / b) as usize]);
            if let Some(&leaf) = path.last() {
                if idle_gap {
                    // Return gap of this session: since the cached path it continues was last used.
                    gap = self.cache.now() - self.cache.last_touch(leaf);
                }
                if self.pol.touch_on_arrival {
                    // The queued request will restore from its cached prefix: make that path the most recently
                    // used now, so the eviction it waits behind does not pick it.
                    self.cache.touch_path(leaf, gap);
                }
            }
        }
        self.seqs.insert(
            id,
            Seq {
                req,
                prompt_len: plen,
                penalty_prompt,
                tokens,
                hashes,
                running: false,
                decode: false,
                num_computed: 0,
                pages: Vec::new(),
                registered: 0,
                last_node: None,
                slot: None,
                drafts: Vec::new(),
                init_pending: None,
                restore_pin: None,
                ready_step: 0,
                admit_step: 0,
                admit_order: 0,
                last_ckpt_pos: 0,
                branch_pos: 0,
                prefill_save: None,
                decode_ckpt: None,
                restore_node: None,
                cached_tokens: None,
                aborted: false,
                preempted_step: 0,
                gap,
                wpages: Vec::new(),
                wtrim: 0,
            },
        );
        self.waiting.push_back(id);
    }

    /// Aborts a request. The `Finished { reason: Abort }` event is delivered by the next `update` (if the
    /// request is in the plan being executed) or by `drain_events`.
    pub fn abort(&mut self, id: ReqId) -> bool {
        let Some(seq) = self.seqs.get_mut(&id) else {
            return false;
        };
        if !seq.running {
            self.waiting.retain(|&w| w != id);
            let seq = self.seqs.remove(&id).expect("seq");
            self.push_finished(&seq, vec![], FinishReason::Abort);
        } else if self.inflight || self.prefill_ids.contains(&id) {
            seq.aborted = true;
        } else {
            self.finish(id, vec![], FinishReason::Abort);
        }
        true
    }

    pub fn drain_events(&mut self) -> Vec<Event> {
        std::mem::take(&mut self.events)
    }

    /// One line per resident/waiting sequence plus pool state, for diagnostics.
    pub fn state_dump(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        let _ = writeln!(
            s,
            "step {} inflight {} prefill_inflight {} running {} waiting {} free_slots {} pending_saves {} pages free {} \
             evictable {} ckpts used {} free {} evictable {}",
            self.step,
            self.inflight,
            self.prefill_inflight,
            self.running.len(),
            self.waiting.len(),
            self.free_slots.len(),
            self.pending_saves.len(),
            self.cache.free_pages(),
            self.cache.evictable_pages(),
            self.cache.used_ckpts(),
            self.cache.free_ckpts(),
            self.cache.evictable_ckpts(),
        );
        for id in self.running.iter().chain(&self.waiting) {
            let q = &self.seqs[id];
            let _ = writeln!(
                s,
                "  req {id} running {} decode {} tokens {} prompt {} computed {} pages {} slot {:?} drafts {} \
                 ready_step {} admit_step {} branch {} last_ckpt {}",
                q.running,
                q.decode,
                q.tokens.len(),
                q.prompt_len,
                q.num_computed,
                q.pages.len(),
                q.slot,
                q.drafts.len(),
                q.ready_step,
                q.admit_step,
                q.branch_pos,
                q.last_ckpt_pos,
            );
        }
        s
    }

    /// Checks the scheduler and cache-pool invariants between steps: every device page / checkpoint reference is
    /// held by the prefix tree or by a resident sequence (page tables, pinned restores and saves), every slot is
    /// free or owned exactly once, host-tier entries have one owner, eviction sets match node state. When idle
    /// (nothing resident, waiting or pending) this means every device page and checkpoint is free or reclaimable.
    pub fn audit(&self) -> AuditReport {
        let mut issues = Vec::new();
        let mut bad = |msg: String| {
            if issues.len() < crate::cache::MAX_AUDIT_ISSUES {
                issues.push(msg);
            }
        };
        if self.inflight {
            bad("audit while a plan is in flight".into());
        }
        let cfg = &self.cfg;
        let mut page_refs = vec![0u32; cfg.num_kv_pages as usize];
        let mut pins = vec![0u32; cfg.num_ckpts as usize];
        let mut slot_owners = vec![0u32; cfg.num_slots as usize];
        let mut win_refs = vec![0u32; cfg.num_win_pages as usize];
        for id in &self.running {
            let Some(q) = self.seqs.get(id) else {
                bad(format!("running req {id} has no sequence"));
                continue;
            };
            if !q.running || q.slot.is_none() {
                bad(format!("running req {id}: running {} slot {:?}", q.running, q.slot));
            }
            if let Some(s) = q.slot {
                slot_owners[s as usize] += 1;
            }
            if q.num_computed > q.tokens.len() as u32
                || (q.pages.len() as u32) < blocks(q.num_computed, cfg.page_size)
            {
                bad(format!(
                    "running req {id}: computed {} of {} tokens with {} pages",
                    q.num_computed,
                    q.tokens.len(),
                    q.pages.len()
                ));
            }
            for &p in &q.pages {
                page_refs[p as usize] += 1;
            }
            if let Some(g) = q.restore_pin {
                pins[g as usize] += 1;
            }
            if let Some((_, g, _)) = q.prefill_save {
                pins[g as usize] += 1;
            }
            for (k, &w) in q.wpages.iter().enumerate() {
                if w != WIN_NONE {
                    win_refs[w as usize] += 1;
                    if (k as u32) < q.wtrim {
                        bad(format!("running req {id}: window page of block {k} below its trim {}", q.wtrim));
                    }
                }
            }
        }
        for id in &self.prefill_ids {
            if !self.seqs.get(id).is_some_and(|q| q.running) {
                bad(format!("prefill-plan req {id} is not resident"));
            }
        }
        for id in &self.waiting {
            match self.seqs.get(id) {
                Some(q) if !q.running
                    && q.slot.is_none()
                    && q.pages.is_empty()
                    && q.restore_pin.is_none()
                    && q.prefill_save.is_none()
                    && q.wpages.is_empty() => {}
                _ => bad(format!("waiting req {id} holds resources or is missing")),
            }
        }
        if self.seqs.len() != self.running.len() + self.waiting.len() {
            bad(format!(
                "{} sequences, {} running + {} waiting",
                self.seqs.len(),
                self.running.len(),
                self.waiting.len()
            ));
        }
        for &s in &self.free_slots {
            slot_owners[s as usize] += 1;
        }
        for ps in &self.pending_saves {
            if ps.release_slot {
                slot_owners[ps.slot as usize] += 1;
            }
            for &w in &ps.win {
                win_refs[w as usize] += 1;
            }
        }
        for (s, &n) in slot_owners.iter().enumerate() {
            if n != 1 {
                bad(format!("slot {s}: {n} owners (free list, resident sequences, pending saves)"));
            }
        }
        // The in-flight prefill plan's host loads complete with it (`update_prefill`).
        self.cache.audit(Some((&page_refs, &pins, &win_refs)), &self.prefill_copies, &mut issues);
        let idle = self.running.is_empty()
            && self.waiting.is_empty()
            && self.pending_saves.is_empty()
            && !self.prefill_inflight;
        let mut r = AuditReport {
            idle,
            issues,
            kv_pages_total: cfg.num_kv_pages,
            kv_pages_free: self.cache.free_pages(),
            kv_pages_cached: self.cache.evictable_pages(),
            ckpts_total: cfg.num_ckpts,
            ckpts_free: self.cache.free_ckpts(),
            ckpts_cached: self.cache.evictable_ckpts(),
            host_kv_pages_used: self.cache.used_host_pages(),
            host_ckpts_used: self.cache.used_host_ckpts(),
            slots_total: cfg.num_slots,
            slots_free: self.free_slots.len() as u32,
        };
        if idle {
            if r.kv_pages_free + r.kv_pages_cached != r.kv_pages_total {
                r.issues.push(format!(
                    "idle: {} free + {} cached of {} KV pages (leak)",
                    r.kv_pages_free, r.kv_pages_cached, r.kv_pages_total
                ));
            }
            if r.ckpts_free + r.ckpts_cached != r.ckpts_total {
                r.issues.push(format!(
                    "idle: {} free + {} cached of {} checkpoints (leak)",
                    r.ckpts_free, r.ckpts_cached, r.ckpts_total
                ));
            }
            if r.slots_free != r.slots_total {
                r.issues.push(format!("idle: {} of {} slots free", r.slots_free, r.slots_total));
            }
        }
        r
    }

    pub fn metrics(&self) -> SchedMetrics {
        let mut m = self.m.clone();
        m.running = self.running.len() as u32;
        m.waiting = self.waiting.len() as u32;
        m.kv_pages_free = self.cache.free_pages();
        m.kv_pages_cached = self.cache.evictable_pages();
        m.ckpts_used = self.cache.used_ckpts();
        m.win_pages_free = self.cache.free_win();
        m.host_kv_pages_used = self.cache.used_host_pages();
        m.host_ckpts_used = self.cache.used_host_ckpts();
        m.cache = self.cache.stats;
        m
    }

    // ---------------------------------------------------------------------------------------------------
    /// Builds the next step. `None` when there is nothing to do. Every returned plan must be followed by
    /// `update` (also plans with ops only).
    pub fn schedule(&mut self) -> Option<StepPlan> {
        assert!(
            !self.inflight,
            "schedule() called before update() of the previous plan"
        );
        self.step += 1;
        let mut ops = Ops::default();
        let mut works: Vec<SeqWork> = Vec::new();
        let mut in_plan: Vec<ReqId> = Vec::new();
        let mut budget = self.cfg.max_step_tokens;
        let mut scratch = self.scratch_budget();

        for ps in std::mem::take(&mut self.pending_saves) {
            self.flush_save(ps, &mut ops);
        }

        // Decodes, oldest first. Draft count of the step from the number of sequences ready to decode
        // (`SchedPolicy::spec_tiers`); every decode verifies the same number of drafts, the step's count or the
        // fewest any of them holds (drafted by an earlier step with a smaller count), whichever is smaller.
        let ready = self.ready_decoders(self.step);
        let num_draft = self.draft_count(ready.min(self.cfg.max_seqs));
        let ntok = 1 + num_draft;
        for id in self.running.clone() {
            if works.len() as u32 >= self.cfg.max_seqs || budget < ntok {
                break;
            }
            let Some(seq) = self.seqs.get(&id) else {
                continue;
            };
            if !seq.running || !seq.decode || seq.ready_step > self.step {
                continue;
            }
            let end = seq.num_computed + ntok + self.cfg.num_spec;
            let p0 = seq.num_computed;
            if self.grow_pages(id, end, &mut ops, &in_plan) < blocks(end, self.cfg.page_size)
                || !self.grow_win(id, p0, p0 + ntok, None, &mut ops, &in_plan)
            {
                if self.youngest_victim(id, &in_plan).is_none()
                    && works.is_empty()
                    && self.running.len() == 1
                {
                    self.finish(id, vec![], FinishReason::Length);
                } else {
                    self.preempt(id);
                }
                continue;
            }
            let seq = &self.seqs[&id];
            debug_assert!(seq.drafts.len() as u32 <= self.cfg.num_spec);
            let mut tokens = Vec::with_capacity(ntok as usize);
            tokens.push(*seq.tokens.last().expect("token"));
            tokens.extend_from_slice(&seq.drafts[..seq.drafts.len().min(num_draft as usize)]);
            works.push(SeqWork {
                req: id,
                slot: seq.slot.expect("slot"),
                init: None,
                tokens,
                start_pos: seq.num_computed,
                pages: seq.pages.clone(),
                win_pages: self.work_wins(seq, seq.pages.len()),
                kind: WorkKind::Decode,
            });
            in_plan.push(id);
            budget -= ntok;
        }
        let verify = works.iter().map(|w| w.tokens.len() as u32).min().unwrap_or(0);
        for w in &mut works {
            budget += ntok - verify;
            w.tokens.truncate(verify as usize);
        }

        // Overlap lane: while a prefill-only plan is in flight, or while the decoder count is in its range (the
        // engine called `schedule_prefill` first), decode steps carry no prefills.
        let overlap = self.prefill_inflight || self.overlap_lane(ready);
        if !overlap {
            let prefill_step =
                works.is_empty() || self.steps_since_prefill + 1 >= self.prefill_interval(works.len());
            if prefill_step {
                self.steps_since_prefill = 0;
                self.add_prefills(
                    budget.min(self.pol.max_prefill_tokens),
                    &mut scratch,
                    &mut ops,
                    &mut works,
                    &mut in_plan,
                );
            } else {
                self.steps_since_prefill += 1;
            }
        }

        let kvb = self.cfg.kv_page_bytes.max(1);
        let ckb = self.cfg.ckpt_bytes.max(1);
        self.cache.backup(
            &mut ops,
            self.pol.backup_window_pages,
            self.pol.backup_window_ckpts,
            kvb,
            ckb,
            self.pol.max_backup_bytes_per_step,
        );

        let plan = StepPlan {
            pre_ops: ops.pre,
            seqs: works,
            post_ops: ops.post,
            num_draft,
        };
        // Invariant: the oldest resident sequence can always make progress (it may preempt every younger one
        // and prompts larger than the pool are rejected at add_request), so an empty step while sequences are
        // resident and none is waiting for a host load is a scheduler bug. Fail loudly instead of stalling.
        // Overlap lane: the resident prefills run (or ran out of pages) in prefill-only plans.
        if plan.seqs.is_empty()
            && !overlap
            && !self.running.is_empty()
            && self
                .running
                .iter()
                .all(|id| self.seqs[id].ready_step <= self.step)
        {
            panic!(
                "q36-sched stalled: no work for resident sequences\n{}",
                self.state_dump()
            );
        }
        if plan.is_empty() {
            return None;
        }
        self.inflight = true;
        self.m.steps += 1;
        Some(plan)
    }

    /// Applies the executed step's results; returns token/finish events (plus any queued ones).
    pub fn update(&mut self, plan: &StepPlan, res: &StepResult) -> Vec<Event> {
        assert!(self.inflight, "update() without an executed plan");
        assert_eq!(plan.seqs.len(), res.seqs.len(), "result count mismatch");
        self.inflight = false;
        self.cache.commit();
        if self.step.is_multiple_of(4096) {
            let cache = &self.cache;
            self.created.retain(|_, v| {
                v.retain(|&(n, h)| cache.alive(n, h) && cache.has_ckpt(n));
                !v.is_empty()
            });
        }
        for (w, r) in plan.seqs.iter().zip(&res.seqs) {
            self.apply_result(w, r);
        }
        std::mem::take(&mut self.events)
    }

    /// Builds a prefill-only plan for the overlap lane (`SchedPolicy::overlap_max_decoders`): chunks of resident
    /// prefills oldest first, then FCFS admissions, under `overlap_max_tokens`. `None` when the lane is off, a
    /// prefill plan is in flight, the number of sequences ready to decode is outside `1..overlap_max_decoders`, or
    /// there is no prefill work. Call it between a decode plan's `update` and the next `schedule`; every returned
    /// plan must be followed by `update_prefill`, while decode plans keep cycling. It flushes no pending decode
    /// checkpoint saves and issues no backups (decode plans do), and its host-load copies are committed by
    /// `update_prefill` only.
    pub fn schedule_prefill(&mut self) -> Option<StepPlan> {
        assert!(
            !self.inflight,
            "schedule_prefill() called before update() of the previous decode plan"
        );
        if self.prefill_inflight {
            return None;
        }
        let step = self.step + 1;
        let ready = self.ready_decoders(step);
        if !self.overlap_lane(ready)
            || (self.waiting.is_empty() && self.running.iter().all(|id| self.seqs[id].decode))
        {
            return None;
        }
        self.step = step;
        let mut ops = Ops::default();
        let mut works: Vec<SeqWork> = Vec::new();
        let mut in_plan: Vec<ReqId> = Vec::new();
        let budget = self
            .pol
            .overlap_max_tokens
            .min(self.pol.max_prefill_tokens)
            .min(self.cfg.max_step_tokens);
        let mut scratch = self.scratch_budget();
        self.add_prefills(budget, &mut scratch, &mut ops, &mut works, &mut in_plan);
        let plan = StepPlan {
            pre_ops: ops.pre,
            seqs: works,
            post_ops: ops.post,
            num_draft: self.draft_count(ready.min(self.cfg.max_seqs)),
        };
        if plan.is_empty() {
            return None;
        }
        self.prefill_inflight = true;
        // Sequences admitted without running (host loads in `post_ops`) belong to the plan as well.
        self.prefill_ids = in_plan;
        self.prefill_copies = self.cache.take_pending();
        self.m.steps += 1;
        Some(plan)
    }

    /// Applies the results of the prefill-only plan from `schedule_prefill`; returns token/finish events (plus any
    /// queued ones).
    pub fn update_prefill(&mut self, plan: &StepPlan, res: &StepResult) -> Vec<Event> {
        assert!(
            self.prefill_inflight,
            "update_prefill() without a prefill plan in flight"
        );
        assert_eq!(plan.seqs.len(), res.seqs.len(), "result count mismatch");
        self.prefill_inflight = false;
        let copies = std::mem::take(&mut self.prefill_copies);
        self.cache.commit_copies(copies);
        for (w, r) in plan.seqs.iter().zip(&res.seqs) {
            self.apply_result(w, r);
        }
        // Aborts deferred for sequences the plan admitted without running them.
        for id in std::mem::take(&mut self.prefill_ids) {
            if self.seqs.get(&id).is_some_and(|s| s.aborted) {
                self.finish(id, vec![], FinishReason::Abort);
            }
        }
        std::mem::take(&mut self.events)
    }

    /// Is a prefill-only plan (`schedule_prefill`) awaiting `update_prefill`?
    pub fn prefill_inflight(&self) -> bool {
        self.prefill_inflight
    }

    /// Sequences ready to decode at `step`.
    fn ready_decoders(&self, step: u64) -> u32 {
        self.running
            .iter()
            .filter(|id| self.seqs.get(id).is_some_and(|s| s.running && s.decode && s.ready_step <= step))
            .count() as u32
    }

    /// Do prefills go to prefill-only plans with `ready` sequences ready to decode
    /// (`SchedPolicy::overlap_min_decoders..overlap_max_decoders`)?
    fn overlap_lane(&self, ready: u32) -> bool {
        ready >= self.pol.overlap_min_decoders && ready < self.pol.overlap_max_decoders
    }

    /// Applies one executed work's result.
    fn apply_result(&mut self, w: &SeqWork, r: &SeqResult) {
        let b = self.cfg.page_size;
        let id = w.req;
        let Some(seq) = self.seqs.get_mut(&id) else {
            return;
        };
        if let Some(g) = seq.restore_pin.take() {
            self.cache.unref_ckpt(g);
        }
        let mut finish = None;
        let mut kept = Vec::new();
        match w.kind {
            WorkKind::Prefill { last } => {
                seq.num_computed = w.start_pos + w.tokens.len() as u32;
                self.m.computed_prefill_tokens += w.tokens.len() as u64;
                register_blocks(&mut self.cache, seq, b);
                if let Some((pos, g, kind)) = seq.prefill_save.take() {
                    let node = self.cache.node_of(seq.hashes[(pos / b - 1) as usize]);
                    if let Some(n) = node {
                        let creator = seq.req.id;
                        let win = if self.cache.win_on() {
                            seq.wpages[(window_start(pos) / b) as usize..(pos / b) as usize].to_vec()
                        } else {
                            Vec::new()
                        };
                        if self.cache.attach_ckpt(n, g, false, u32::from(kind != SaveKind::Plain), creator, &win)
                            && kind != SaveKind::Branch
                        {
                            self.created
                                .entry(creator)
                                .or_default()
                                .push((n, seq.hashes[(pos / b - 1) as usize]));
                        }
                        seq.last_ckpt_pos = pos;
                        // Pin own checkpoint, retire the one this request resumed from.
                        if kind == SaveKind::Tail && self.pol.supersede_resumed_ckpts {
                            if let Some((r, rh)) = seq.restore_node {
                                if r != n && self.cache.alive(r, rh) {
                                    self.cache.supersede(r, 1);
                                }
                            }
                        }
                    }
                    self.cache.unref_ckpt(g);
                }
                if last {
                    assert!(!r.tokens.is_empty(), "last prefill chunk must sample a token");
                    finish = commit_tokens(seq, &r.tokens, &mut kept);
                    seq.drafts.clone_from(&r.drafts);
                    seq.decode = true;
                }
            }
            WorkKind::Decode => {
                assert!(!r.tokens.is_empty() && r.tokens.len() <= w.tokens.len());
                self.m.spec_drafts += 1;
                self.m.spec_draft_tokens += w.tokens.len() as u64 - 1;
                self.m.spec_accepted_tokens += r.tokens.len() as u64 - 1;
                finish = commit_tokens(seq, &r.tokens, &mut kept);
                seq.num_computed = w.start_pos + kept.len() as u32;
                seq.drafts.clone_from(&r.drafts);
                register_blocks(&mut self.cache, seq, b);
                let boundary = seq.num_computed / b * b;
                let iv = self.pol.decode_ckpt_interval_blocks;
                if iv > 0 && boundary > w.start_pos && (boundary / b).is_multiple_of(iv) {
                    self.pending_saves.push(PendingSave {
                        slot: w.slot,
                        pos: boundary,
                        hash: seq.hashes[(boundary / b - 1) as usize],
                        seq: Some(id),
                        release_slot: false,
                        prev_decode: seq.decode_ckpt,
                        creator: id,
                        win: Self::take_wins(&mut self.cache, seq, boundary, b),
                    });
                }
            }
        }
        if seq.aborted {
            self.finish(id, vec![], FinishReason::Abort);
        } else if let Some(reason) = finish {
            self.finish(id, kept, reason);
        } else {
            if !kept.is_empty() {
                self.events.push(Event::Tokens { id, tokens: kept });
            }
            self.trim_win(id);
        }
    }

    // ---------------------------------------------------------------------------------------------------
    fn flush_save(&mut self, ps: PendingSave, ops: &mut Ops) {
        let mut new_decode = ps.prev_decode;
        if let Some(id) = self.cache.node_of(ps.hash) {
            if self.cache.ckpt_gpu(id).is_none() {
                if let Some(g) = self.cache.alloc_ckpt(ops) {
                    ops.pre.push(CacheOp::GdnSave {
                        slot: ps.slot,
                        pos: ps.pos,
                        ckpt: g,
                    });
                    if self.cache.attach_ckpt(id, g, true, 0, ps.creator, &ps.win) {
                        self.created
                            .entry(ps.creator)
                            .or_default()
                            .push((id, ps.hash));
                    }
                    self.cache.unref_ckpt(g);
                    if let Some((pid, ph)) = ps.prev_decode {
                        if self.pol.drop_superseded_decode_ckpts
                            && pid != id
                            && self.cache.alive(pid, ph)
                            && self.cache.ckpt_is_decode_unshared(pid)
                        {
                            self.cache.drop_ckpt(pid);
                            self.cache.stats.ckpt_superseded_dropped += 1;
                        }
                    }
                    new_decode = Some((id, ps.hash));
                }
            }
        }
        if let Some(seq) = ps.seq.and_then(|s| self.seqs.get_mut(&s)) {
            seq.decode_ckpt = new_decode;
            seq.last_ckpt_pos = seq.last_ckpt_pos.max(ps.pos);
        }
        if ps.release_slot {
            self.free_slots.push(ps.slot);
        }
        for w in ps.win {
            self.cache.unref_win(w);
        }
    }

    /// Youngest resident sequence that may be preempted for `id`: not in the plan, not admitted this step,
    /// and younger than `id`, nor in the in-flight prefill plan.
    fn youngest_victim(&self, id: ReqId, in_plan: &[ReqId]) -> Option<ReqId> {
        let me = self.seqs[&id].admit_order;
        self.running
            .iter()
            .rev()
            .copied()
            .find(|v| {
                *v != id
                    && !in_plan.contains(v)
                    && !self.prefill_ids.contains(v)
                    && self.seqs[v].admit_step != self.step
            })
            .filter(|v| self.seqs[v].admit_order > me)
    }

    /// Extends `id`'s page table towards `end` positions, preempting younger sequences when memory runs out.
    /// Returns the number of blocks now covered.
    fn grow_pages(&mut self, id: ReqId, end: u32, ops: &mut Ops, in_plan: &[ReqId]) -> u32 {
        let b = self.cfg.page_size;
        let need = blocks(end, b);
        // Copy-on-write if the partial block about to be appended to is shared; pages go to their block's die.
        let seq = &self.seqs[&id];
        let start_block = (seq.num_computed / b) as usize;
        if !seq.num_computed.is_multiple_of(b) && start_block < seq.pages.len() {
            let p = seq.pages[start_block];
            match self.cache.ensure_writable(p, ops, block_die(start_block)) {
                Some(q) => self.seqs.get_mut(&id).expect("seq").pages[start_block] = q,
                None => return start_block as u32,
            }
        }
        loop {
            let have = self.seqs[&id].pages.len() as u32;
            if have >= need {
                return have;
            }
            match self.cache.alloc_page(ops, block_die(have as usize)) {
                Some(p) => self.seqs.get_mut(&id).expect("seq").pages.push(p),
                None => match self.youngest_victim(id, in_plan) {
                    Some(v) => self.preempt(v),
                    None => return have,
                },
            }
        }
    }

    /// Window pages (`CacheConfig::num_win_pages`) for a step of `id` whose rows are [p0, end). The blocks it reads
    /// from the window ([ws(p0), p0)) have theirs already; a block it writes gets a private page if a later read
    /// needs it: for a decode (`prefill` None) every block up to `end`, for a prefill chunk (`prefill` Some(the
    /// position of the chunk's checkpoint save, if any)) the blocks of the window at its end ([ws(end), end): what
    /// the next step reads) and of the save's hit ([ws(save), save)). Preempts younger sequences when no page can be
    /// had; false if there is still none (the pages taken stay with the sequence).
    fn grow_win(
        &mut self,
        id: ReqId,
        p0: u32,
        end: u32,
        prefill: Option<Option<u32>>,
        ops: &mut Ops,
        in_plan: &[ReqId],
    ) -> bool {
        if !self.cache.win_on() {
            return true;
        }
        let b = self.cfg.page_size;
        let lo = match prefill {
            None => p0 / b,
            Some(save) => {
                let lo = save.map_or(window_start(end), |s| window_start(end).min(window_start(s)));
                (lo / b).max(p0 / b)
            }
        };
        let hi = blocks(end, b);
        let seq = self.seqs.get_mut(&id).expect("seq");
        if seq.wpages.len() < hi as usize {
            seq.wpages.resize(hi as usize, WIN_NONE);
        }
        debug_assert!(
            (window_start(p0) / b..p0 / b).all(|k| seq.wpages[k as usize] != WIN_NONE),
            "req {id}: a window block below the step's first row {p0} has no page"
        );
        for k in lo..hi {
            while self.seqs[&id].wpages[k as usize] == WIN_NONE {
                match self.cache.alloc_win(ops, block_die(k as usize)) {
                    Some(w) => self.seqs.get_mut(&id).expect("seq").wpages[k as usize] = w,
                    None => match self.youngest_victim(id, in_plan) {
                        Some(v) => self.preempt(v),
                        None => return false,
                    },
                }
            }
        }
        true
    }

    /// `SeqWork::win_pages` of `seq` for its first `n` blocks (empty without window pages).
    fn work_wins(&self, seq: &Seq, n: usize) -> Vec<u32> {
        if !self.cache.win_on() {
            return Vec::new();
        }
        (0..n).map(|k| seq.wpages.get(k).copied().unwrap_or(WIN_NONE)).collect()
    }

    /// Window pages of `seq`'s blocks [ws(pos), pos) (a hit at block boundary `pos`), referenced for the caller.
    fn take_wins(cache: &mut Cache, seq: &Seq, pos: u32, b: u32) -> Vec<u32> {
        if !cache.win_on() {
            return Vec::new();
        }
        let v: Vec<u32> = seq.wpages[(window_start(pos) / b) as usize..(pos / b) as usize].to_vec();
        for &w in &v {
            assert!(w != WIN_NONE, "req {}: no window page below the save at {pos}", seq.req.id);
            cache.ref_win(w);
        }
        v
    }

    /// Drops `id`'s window pages below the window of its next step (first row at `num_computed`).
    fn trim_win(&mut self, id: ReqId) {
        if !self.cache.win_on() {
            return;
        }
        let b = self.cfg.page_size;
        let Some(seq) = self.seqs.get_mut(&id) else {
            return;
        };
        let lo = (window_start(seq.num_computed) / b).min(seq.wpages.len() as u32);
        let mut gone = Vec::new();
        for k in seq.wtrim..lo {
            let w = std::mem::replace(&mut seq.wpages[k as usize], WIN_NONE);
            if w != WIN_NONE {
                gone.push(w);
            }
        }
        seq.wtrim = seq.wtrim.max(lo);
        for w in gone {
            self.cache.unref_win(w);
        }
    }

    /// Image scratch pages of a step (`CacheConfig::image_scratch_pages`; no limit: u32::MAX).
    fn scratch_budget(&self) -> u32 {
        if self.cfg.image_scratch_pages == 0 {
            u32::MAX
        } else {
            self.cfg.image_scratch_pages
        }
    }

    /// Prefill works under `pbudget` tokens and `scratch` image pages: chunks of resident prefills oldest first, then
    /// admissions in FCFS order without bypass.
    fn add_prefills(
        &mut self,
        mut pbudget: u32,
        scratch: &mut u32,
        ops: &mut Ops,
        works: &mut Vec<SeqWork>,
        in_plan: &mut Vec<ReqId>,
    ) {
        for id in self.running.clone() {
            if pbudget == 0 || works.len() as u32 >= self.cfg.max_seqs {
                break;
            }
            let Some(seq) = self.seqs.get(&id) else {
                continue;
            };
            if !seq.running || seq.decode || seq.ready_step > self.step || in_plan.contains(&id) {
                continue;
            }
            if let Some(w) = self.prefill_chunk(id, pbudget, scratch, ops, in_plan) {
                pbudget -= w.tokens.len() as u32;
                in_plan.push(id);
                works.push(w);
            }
        }
        while pbudget > 0 && (works.len() as u32) < self.cfg.max_seqs && !self.free_slots.is_empty() {
            let Some(&id) = self.waiting.front() else {
                break;
            };
            if self.seqs[&id].preempted_step == self.step {
                break;
            }
            if !self.admit(id, ops, works.is_empty()) {
                break;
            }
            self.waiting.pop_front();
            in_plan.push(id);
            if self.seqs[&id].ready_step <= self.step {
                if let Some(w) = self.prefill_chunk(id, pbudget, scratch, ops, in_plan) {
                    pbudget -= w.tokens.len() as u32;
                    works.push(w);
                }
            }
        }
    }

    /// The next prefill chunk of resident sequence `id` under `budget` tokens; None (counted in
    /// `scratch_deferrals`) when its image of keys [0, chunk end) does not fit the `scratch` pages left, which it
    /// then takes.
    fn prefill_chunk(
        &mut self,
        id: ReqId,
        budget: u32,
        scratch: &mut u32,
        ops: &mut Ops,
        in_plan: &[ReqId],
    ) -> Option<SeqWork> {
        let b = self.cfg.page_size;
        let seq = &self.seqs[&id];
        let s = seq.num_computed;
        let target = seq.tokens.len() as u32;
        debug_assert!(s.is_multiple_of(b) && s < target);
        let tail = (target - 1) / b * b;
        let mut e = target.min(s + budget);
        if e < target {
            e = e / b * b;
        }
        if seq.branch_pos > s && seq.branch_pos < e {
            e = seq.branch_pos;
        }
        if !self.pol.interior_prefill_saves && e == target && tail > s {
            e = tail;
        }
        if e <= s {
            return None;
        }
        if blocks(e, b) > *scratch {
            self.m.scratch_deferrals += 1;
            return None;
        }
        let want = if e == target {
            e + self.cfg.num_spec
        } else {
            e
        };
        let have = self.grow_pages(id, want, ops, in_plan);
        if have < blocks(want, b) {
            // Not enough pages for the whole chunk (plus draft positions if it would sample): shrink to whole
            // blocks short of the last token.
            e = e.min(have * b);
            if e == target {
                e -= 1;
            }
            e = e / b * b;
            if e <= s {
                return None;
            }
        }
        let seq = &self.seqs[&id];
        let last = e == target;
        let save_pos = if e == seq.branch_pos || (!last && e == tail) {
            Some(e)
        } else if last {
            (self.pol.interior_prefill_saves && tail > s && tail > seq.last_ckpt_pos)
                .then_some(tail)
        } else {
            (e - seq.last_ckpt_pos >= self.pol.prefill_ckpt_min_spacing).then_some(e)
        };
        let save_pos = save_pos.filter(|&p| {
            let h = seq.hashes[(p / b - 1) as usize];
            !self
                .cache
                .node_of(h)
                .is_some_and(|n| self.cache.has_ckpt(n))
        });
        // Branch points and the tail of the known tokens are where clients resume or branch (re-tokenised
        // history, edits, retries): they get a reuse credit, so a deeper checkpoint alone does not make them
        // preferred victims.
        let kind = if save_pos == Some(tail) {
            SaveKind::Tail
        } else if save_pos == Some(seq.branch_pos) {
            SaveKind::Branch
        } else {
            SaveKind::Plain
        };
        let slot = seq.slot.expect("slot");
        if !self.grow_win(id, s, e, Some(save_pos), ops, in_plan) {
            return None;
        }
        if let Some(pos) = save_pos {
            if let Some(g) = self.cache.alloc_ckpt(ops) {
                ops.post.push(CacheOp::GdnSave { slot, pos, ckpt: g });
                self.seqs.get_mut(&id).expect("seq").prefill_save = Some((pos, g, kind));
            }
        }
        let wins = self.work_wins(&self.seqs[&id], blocks(if last { e + self.cfg.num_spec } else { e }, b) as usize);
        let seq = self.seqs.get_mut(&id).expect("seq");
        let init = seq.init_pending.take().map(|gdn| SlotInit {
            sampling: seq.req.sampling.clone(),
            prompt: seq.penalty_prompt.clone(),
            prompt_len: seq.prompt_len,
            output_tokens: seq.tokens[seq.prompt_len as usize..].to_vec(),
            gdn,
        });
        *scratch = scratch.saturating_sub(blocks(e, b));
        let npages = blocks(if last { e + self.cfg.num_spec } else { e }, b) as usize;
        Some(SeqWork {
            req: id,
            slot,
            init,
            tokens: seq.tokens[s as usize..e as usize].to_vec(),
            start_pos: s,
            pages: seq.pages[..npages].to_vec(),
            win_pages: wins,
            kind: WorkKind::Prefill { last },
        })
    }

    /// Pages still to be allocated by resident prefills to reach their sampling step.
    fn prefill_reservation(&self) -> u32 {
        let b = self.cfg.page_size;
        self.running
            .iter()
            .map(|id| &self.seqs[id])
            .filter(|s| !s.decode)
            .map(|s| {
                blocks(s.tokens.len() as u32 + 2 * self.cfg.num_spec + 1, b)
                    .saturating_sub(s.pages.len() as u32)
            })
            .sum()
    }

    /// Tries to make waiting sequence `id` resident. `now`: no other work in this plan, so host loads go to
    /// `pre_ops` and the sequence runs in this step.
    fn admit(&mut self, id: ReqId, ops: &mut Ops, now: bool) -> bool {
        let b = self.cfg.page_size;
        let seq = self.seqs.get_mut(&id).expect("seq");
        extend_hashes(&mut seq.hashes, &seq.tokens, b as usize);
        let len = seq.tokens.len() as u32;
        let max_blocks = ((len - 1) / b) as usize;
        let path = self.cache.lookup(&seq.hashes[..max_blocks]);
        // Deepest restorable checkpoint: on device, or on host with a device checkpoint obtainable.
        let ck_room = self.cache.free_ckpts() + self.cache.evictable_ckpts() > 0;
        let restore = (0..path.len()).rev().find(|&i| {
            self.cache.ckpt_gpu(path[i]).is_some() || (ck_room && self.cache.has_ckpt(path[i]))
        });
        let hit_blocks = restore.map_or(0, |i| i + 1);

        // Reference device-resident path pages first so evictions below cannot touch them; protect host-only ones.
        for &n in &path[..hit_blocks] {
            match self.cache.gpu_page(n) {
                Some(p) => self.cache.ref_page(p),
                None => self.cache.set_protect(n, true),
            }
        }
        if let Some(i) = restore {
            self.cache.set_protect(path[i], true);
        }
        let loads = path[..hit_blocks]
            .iter()
            .filter(|&&n| self.cache.gpu_page(n).is_none())
            .count() as u32;
        let need = loads + blocks(len + 2 * self.cfg.num_spec + 1, b) - hit_blocks as u32
            + self.pol.admission_watermark_pages;
        let avail = (self.cache.free_pages() + self.cache.evictable_pages())
            .saturating_sub(self.prefill_reservation());
        let ok = avail >= need;
        if !ok {
            for &n in &path[..hit_blocks] {
                match self.cache.gpu_page(n) {
                    Some(p) => self.cache.unref_page(p),
                    None => self.cache.set_protect(n, false),
                }
            }
            if let Some(i) = restore {
                self.cache.set_protect(path[i], false);
            }
            return false;
        }
        let mut pages = Vec::with_capacity(blocks(len + 2 * self.cfg.num_spec + 1, b) as usize);
        for &n in &path[..hit_blocks] {
            let p = match self.cache.gpu_page(n) {
                Some(p) => p,
                None => {
                    let p = self
                        .cache
                        .load_kv(n, ops, now)
                        .expect("admission accounted the load");
                    self.cache.set_protect(n, false);
                    p
                }
            };
            pages.push(p);
        }
        let gdn = match restore {
            Some(i) => {
                let x = path[i];
                let g = self
                    .cache
                    .restore_ckpt(x, ops, now)
                    .expect("checkpoint room checked");
                self.cache.set_protect(x, false);
                // The earlier request that saved X left other resume points (e.g. its prompt tail and its
                // decode tail). This request resumed from X, so those siblings were not where its client
                // continued: they become preferred victims unless something else resumed from them.
                let creator = self.cache.ckpt_creator(x).expect("ckpt");
                if self.pol.supersede_resumed_ckpts && creator != id {
                    for (n, h) in self.created.remove(&creator).unwrap_or_default() {
                        if n != x
                            && self.cache.alive(n, h)
                            && self.cache.ckpt_creator(n) == Some(creator)
                        {
                            self.cache.supersede(n, 0);
                        }
                    }
                }
                Some(g)
            }
            None => None,
        };
        let ready = path[..hit_blocks].iter().all(|&n| self.cache.gpu_ready(n))
            && restore.is_none_or(|i| self.cache.ckpt_gpu_ready(path[i]));
        if let Some(&leaf) = path[..hit_blocks].last() {
            let gap = self.seqs[&id].gap;
            self.cache.touch_path(leaf, gap);
        }

        let hit = hit_blocks as u32 * b;
        let matched = path.len() as u32 * b;
        // Window pages of the hit (blocks [ws(hit), hit)), shared with the checkpoint's nodes.
        let mut wpages = Vec::new();
        if let (Some(i), true) = (restore, self.cache.win_on()) {
            let wins = self.cache.node_wins(path[i]);
            for &w in &wins {
                self.cache.ref_win(w);
            }
            wpages = vec![WIN_NONE; hit_blocks - wins.len()];
            wpages.extend(wins);
        }
        let slot = self.free_slots.pop().expect("free slot");
        self.admit_counter += 1;
        let step = self.step;
        let seq = self.seqs.get_mut(&id).expect("seq");
        seq.wtrim = (hit_blocks - wpages.iter().filter(|&&w| w != WIN_NONE).count()) as u32;
        seq.wpages = wpages;
        seq.running = true;
        seq.decode = false;
        seq.num_computed = hit;
        seq.pages = pages;
        seq.registered = hit_blocks as u32;
        seq.last_node = path[..hit_blocks]
            .last()
            .map(|&n| (n, seq.hashes[hit_blocks - 1]));
        seq.slot = Some(slot);
        seq.drafts.clear();
        seq.init_pending = Some(gdn.map_or(GdnInit::Zero, GdnInit::FromCkpt));
        seq.restore_pin = gdn;
        seq.ready_step = if ready { step } else { step + 1 };
        seq.admit_step = step;
        seq.admit_order = self.admit_counter;
        seq.last_ckpt_pos = hit;
        seq.branch_pos = if self.pol.branch_ckpts && matched > hit {
            matched
        } else {
            0
        };
        seq.prefill_save = None;
        seq.decode_ckpt = None;
        seq.restore_node = restore.map(|i| (path[i], seq.hashes[i]));
        match seq.cached_tokens {
            None => {
                seq.cached_tokens = Some(hit);
                self.m.prompt_tokens += len as u64;
                self.m.prefix_hit_tokens += hit as u64;
            }
            Some(_) => self.m.resume_hit_tokens += hit as u64,
        }
        self.running.push(id);
        true
    }

    /// Releases a sequence's cache references (its blocks stay cached).
    fn release(&mut self, id: ReqId) {
        let seq = self.seqs.get_mut(&id).expect("seq");
        if let Some((n, h)) = seq.last_node.take() {
            if self.cache.alive(n, h) {
                self.cache.touch_path(n, seq.gap);
            }
        }
        for p in seq.pages.drain(..) {
            self.cache.unref_page(p);
        }
        if let Some(g) = seq.restore_pin.take() {
            self.cache.unref_ckpt(g);
        }
        if let Some((_, g, _)) = seq.prefill_save.take() {
            self.cache.unref_ckpt(g);
        }
        for w in seq.wpages.drain(..) {
            if w != WIN_NONE {
                self.cache.unref_win(w);
            }
        }
        seq.wtrim = 0;
        seq.registered = 0;
        seq.running = false;
        if let Some(slot) = seq.slot.take() {
            match self.pending_saves.iter_mut().find(|p| p.slot == slot) {
                Some(p) => {
                    p.release_slot = true;
                    p.seq = None;
                }
                None => self.free_slots.push(slot),
            }
        }
        self.running.retain(|&r| r != id);
    }

    fn preempt(&mut self, id: ReqId) {
        self.release(id);
        let seq = self.seqs.get_mut(&id).expect("seq");
        seq.decode = false;
        seq.num_computed = 0;
        seq.drafts.clear();
        seq.init_pending = None;
        seq.decode_ckpt = None;
        self.m.preemptions += 1;
        seq.preempted_step = self.step;
        self.waiting.push_front(id);
    }

    fn finish(&mut self, id: ReqId, tokens: Vec<u32>, reason: FinishReason) {
        self.release(id);
        let seq = self.seqs.remove(&id).expect("seq");
        self.push_finished(&seq, tokens, reason);
    }

    fn push_finished(&mut self, seq: &Seq, tokens: Vec<u32>, reason: FinishReason) {
        self.m.requests_finished += 1;
        self.events.push(Event::Finished {
            id: seq.req.id,
            tokens,
            reason,
            prompt_tokens: seq.prompt_len,
            completion_tokens: seq.completion_len(),
            cached_tokens: seq.cached_tokens.unwrap_or(0),
        });
    }
}

/// Appends committed tokens, stopping at a stop token or `max_tokens`.
fn commit_tokens(seq: &mut Seq, new: &[u32], kept: &mut Vec<u32>) -> Option<FinishReason> {
    for &t in new {
        seq.tokens.push(t);
        kept.push(t);
        if seq.req.stop_token_ids.contains(&t) {
            return Some(FinishReason::Stop);
        }
        if seq.completion_len() >= seq.req.max_tokens {
            return Some(FinishReason::Length);
        }
    }
    None
}

/// Registers every fully computed block of `seq` in the cache (prompt and generated tokens alike).
fn register_blocks(cache: &mut Cache, seq: &mut Seq, b: u32) {
    extend_hashes(&mut seq.hashes, &seq.tokens, b as usize);
    let full = (seq.num_computed / b).min(seq.hashes.len() as u32);
    if let Some((n, h)) = seq.last_node {
        if !cache.alive(n, h) {
            // An ancestor was evicted: re-register the whole path from this sequence's pages.
            seq.registered = 0;
            seq.last_node = None;
        }
    }
    let mut parent = seq.last_node.map(|(n, _)| n);
    for j in seq.registered..full {
        let h = seq.hashes[j as usize];
        let n = cache.register(parent, h, seq.pages[j as usize]);
        parent = Some(n);
        seq.last_node = Some((n, h));
    }
    seq.registered = seq.registered.max(full);
}

#[cfg(test)]
impl Scheduler {
    pub(crate) fn check(&self) {
        let r = self.audit();
        assert!(r.issues.is_empty(), "scheduler invariants: {:#?}\n{}", r.issues, self.state_dump());
    }
}
