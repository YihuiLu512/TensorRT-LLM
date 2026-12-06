// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scheduler tests against a mock executor that simulates KV pages, GDN slots and checkpoints by content and
//! checks every plan: the KV and GDN state a step reads must equal what the request's tokens imply.

use std::collections::{HashMap, HashSet};

use crate::*;

const B: u32 = 128;
const EMPTY: u32 = u32::MAX;
const GARBAGE: u32 = u32::MAX - 1;
const STOP: u32 = 7;

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

/// The "model": token at position `p` of request `r`.
fn oracle(r: ReqId, p: u32) -> u32 {
    1000 + (mix(r.wrapping_mul(0x9e37) ^ p as u64) % 50_000) as u32
}

type State = (u32, u64);
fn state_push(s: State, t: u32) -> State {
    (s.0 + 1, mix(s.1 ^ t as u64).wrapping_add(s.0 as u64))
}
fn state_of(tokens: &[u32]) -> State {
    tokens.iter().fold((0, 0), |s, &t| state_push(s, t))
}

/// Which draft pass wrote a `slot_drafts` entry (coverage of the verify-after-X transitions).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DraftSrc {
    Decode,
    /// Prompt-finishing chunk of `len` tokens; `resumed`: the sequence restored a checkpoint (prefix hit or resume
    /// after preemption) in this residency.
    PrefillLast {
        len: u32,
        resumed: bool,
    },
}

/// One proposed draft: request, the position it proposes a token for, the token, the draft pass that wrote it.
type DraftEntry = (ReqId, u32, u32, DraftSrc);

struct Exec {
    num_spec: u32,
    kv: Vec<Vec<u32>>,
    host_kv: Vec<Vec<u32>>,
    ckpt: Vec<Option<State>>,
    host_ckpt: Vec<Option<State>>,
    slot: Vec<Option<State>>,
    /// Per slot: states at positions committed by the last step that ran on it.
    hist: Vec<HashMap<u32, State>>,
    /// Committed tokens per live request (prompt + outputs), kept in sync from events.
    record: HashMap<ReqId, Vec<u32>>,
    /// Percent of drafts that are correct.
    draft_ok: u64,
    step: u64,
    /// Device draft buffer as in the real executor (`slot_drafts` + the per-slot draft laws): [slot][num_spec],
    /// entries 0..k written by each draft pass of k drafts and never cleared, so it holds stale suffixes, the
    /// previous occupant's drafts and nothing at all. Verify rows read it like `q36k::engine::fill_drafts`; every
    /// verified entry must be a draft the request's latest draft pass proposed for exactly that position.
    slot_drafts: Vec<Vec<Option<DraftEntry>>>,
    /// Per slot: the sequence restored a checkpoint in its current residency.
    slot_resumed: Vec<bool>,
    /// Decodes that verified >= 1 draft, by the source of their first draft.
    verified_from: HashMap<DraftSrc, u64>,
    /// Decodes whose slot held an older draft of the same request right after the verified prefix (a pass with
    /// more drafts than the latest one): the stale-suffix case the verify count must stop short of.
    stale_suffix: u64,
    /// Window pages (`CacheConfig::num_win_pages`): one token per row, like `kv`.
    win: Vec<Vec<u32>>,
}

impl Exec {
    fn new(cfg: &CacheConfig, draft_ok: u64) -> Self {
        Self {
            num_spec: cfg.num_spec,
            kv: vec![vec![EMPTY; B as usize]; cfg.num_kv_pages as usize],
            host_kv: vec![vec![EMPTY; B as usize]; cfg.num_host_kv_pages as usize],
            ckpt: vec![None; cfg.num_ckpts as usize],
            host_ckpt: vec![None; cfg.num_host_ckpts as usize],
            slot: vec![None; cfg.num_slots as usize],
            hist: vec![HashMap::new(); cfg.num_slots as usize],
            record: HashMap::new(),
            draft_ok,
            step: 0,
            slot_drafts: vec![vec![None; cfg.num_spec as usize]; cfg.num_slots as usize],
            slot_resumed: vec![false; cfg.num_slots as usize],
            verified_from: HashMap::new(),
            stale_suffix: 0,
            win: vec![vec![EMPTY; B as usize]; cfg.num_win_pages as usize],
        }
    }

    /// `q36k::engine::store_drafts`: the first `d.len()` entries of the slot, `d[i]` proposed for position `from + i`.
    fn store_drafts(&mut self, slot: u32, req: ReqId, from: u32, d: &[u32], src: DraftSrc) {
        for (i, &t) in d.iter().enumerate() {
            self.slot_drafts[slot as usize][i] = Some((req, from + i as u32, t, src));
        }
    }

    /// `q36k::engine::fill_drafts` plus the check that every verified slot entry is a draft of request `req` for
    /// position `s + 1 + j`, i.e. written by the request's latest draft pass (not a stale suffix of an earlier pass
    /// with more drafts, not the previous occupant's, not a never-written placeholder).
    fn verified_drafts(&mut self, w: &SeqWork) -> Vec<u32> {
        let s = w.start_pos;
        let mut got = Vec::with_capacity(w.tokens.len() - 1);
        for j in 0..w.tokens.len() - 1 {
            let pos = s + 1 + j as u32;
            let Some((r, p, t, src)) = self.slot_drafts[w.slot as usize][j] else {
                panic!(
                    "req {} verify row {} at pos {pos}: slot {} draft {j} never proposed",
                    w.req,
                    j + 1,
                    w.slot
                );
            };
            assert!(
                r == w.req && p == pos,
                "req {} verify row {} at pos {pos}: slot {} draft {j} was proposed by req {r} for pos {p} ({src:?})",
                w.req,
                j + 1,
                w.slot
            );
            if j == 0 {
                *self.verified_from.entry(src).or_default() += 1;
            }
            got.push(t);
        }
        let nv = got.len();
        if let Some(Some((r, p, _, _))) = self.slot_drafts[w.slot as usize].get(nv) {
            if *r == w.req && *p != s + 1 + nv as u32 {
                self.stale_suffix += 1;
            }
        }
        got
    }

    fn drafts(&self, r: ReqId, from: u32, k: u32) -> Vec<u32> {
        (0..k)
            .map(|i| {
                let p = from + i;
                if mix(self.step ^ (r << 20) ^ p as u64) % 100 < self.draft_ok {
                    oracle(r, p)
                } else {
                    3
                }
            })
            .collect()
    }

    fn op(&mut self, op: &CacheOp, prev_hist: &[HashMap<u32, State>]) {
        match *op {
            CacheOp::GdnSave { slot, pos, ckpt } => {
                let s = prev_hist[slot as usize].get(&pos).copied();
                assert!(
                    s.is_some(),
                    "GdnSave slot {slot} pos {pos}: state not available"
                );
                self.ckpt[ckpt as usize] = s;
            }
            CacheOp::KvToHost { page, host_page } => {
                self.host_kv[host_page as usize] = self.kv[page as usize].clone()
            }
            CacheOp::KvFromHost { host_page, page } => {
                self.kv[page as usize] = self.host_kv[host_page as usize].clone()
            }
            CacheOp::KvCopy { src, dst } => self.kv[dst as usize] = self.kv[src as usize].clone(),
            CacheOp::CkptToHost { ckpt, host_ckpt } => {
                assert!(self.ckpt[ckpt as usize].is_some());
                self.host_ckpt[host_ckpt as usize] = self.ckpt[ckpt as usize];
            }
            CacheOp::CkptFromHost { host_ckpt, ckpt } => {
                assert!(self.host_ckpt[host_ckpt as usize].is_some());
                self.ckpt[ckpt as usize] = self.host_ckpt[host_ckpt as usize];
            }
        }
    }

    fn write_kv(&mut self, pages: &[u32], pos: u32, t: u32) {
        let page = pages[(pos / B) as usize];
        self.kv[page as usize][(pos % B) as usize] = t;
    }

    fn run(&mut self, plan: &StepPlan) -> StepResult {
        self.step += 1;
        let old_hist = std::mem::take(&mut self.hist);
        self.hist = vec![HashMap::new(); old_hist.len()];
        for op in &plan.pre_ops {
            self.op(op, &old_hist);
        }
        self.forward(plan)
    }

    /// Overlap lane, at `schedule_prefill`: the prefill-only plan's `pre_ops` run on the decode stream, ordered after
    /// the decode plans before it. They never save GDN state (no slot history across lanes).
    fn lane_pre(&mut self, plan: &StepPlan) {
        for op in &plan.pre_ops {
            assert!(!matches!(op, CacheOp::GdnSave { .. }), "GdnSave in a prefill-only plan's pre_ops");
            self.op(op, &[]);
        }
    }

    /// Overlap lane, at `update_prefill` (after the decode plans that ran meanwhile, so anything they changed of the
    /// plan's resources shows): slot inits, forward and `post_ops`. The decode lane's slot history is kept.
    fn lane_run(&mut self, plan: &StepPlan) -> StepResult {
        self.step += 1;
        let decode_hist = std::mem::replace(&mut self.hist, vec![HashMap::new(); self.slot.len()]);
        let res = self.forward(plan);
        self.hist = decode_hist;
        res
    }

    /// Slot inits, forward and `post_ops` of a plan whose `pre_ops` ran.
    fn forward(&mut self, plan: &StepPlan) -> StepResult {
        let mut slots_seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        let k = plan.num_draft;
        assert!(k <= self.num_spec, "step drafts {k} > num_spec");
        let verify: Vec<usize> = plan
            .seqs
            .iter()
            .filter(|w| w.kind == WorkKind::Decode)
            .map(|w| w.tokens.len() - 1)
            .collect();
        assert!(verify.windows(2).all(|v| v[0] == v[1]), "ragged verify counts {verify:?}");
        assert!(verify.first().is_none_or(|&v| v as u32 <= k), "verify {verify:?} > step drafts {k}");
        let mut win_written: HashMap<u32, ReqId> = HashMap::new();
        for w in &plan.seqs {
            assert!(slots_seen.insert(w.slot), "slot used twice in one step");
            let toks = self.record[&w.req].clone();
            let s = w.start_pos;
            if let Some(init) = &w.init {
                if init.sampling.repetition_penalty != 1.0 {
                    assert_eq!(&*init.prompt, &toks[..init.prompt_len as usize]);
                } else {
                    // Without a repetition penalty the scheduler passes no prompt copy.
                    assert!(init.prompt.is_empty() && init.prompt_len as usize <= toks.len());
                }
                assert_eq!(init.output_tokens, toks[init.prompt_len as usize..]);
                self.slot[w.slot as usize] = match init.gdn {
                    GdnInit::Zero => {
                        assert_eq!(s, 0);
                        Some((0, 0))
                    }
                    GdnInit::FromCkpt(g) => self.ckpt[g as usize],
                };
                self.slot_resumed[w.slot as usize] = matches!(init.gdn, GdnInit::FromCkpt(_));
            }
            assert_eq!(
                self.slot[w.slot as usize],
                Some(state_of(&toks[..s as usize])),
                "GDN state mismatch req {}",
                w.req
            );
            for p in 0..s {
                let page = w.pages[(p / B) as usize];
                assert_eq!(
                    self.kv[page as usize][(p % B) as usize],
                    toks[p as usize],
                    "KV mismatch req {} pos {p}",
                    w.req
                );
            }
            if !self.win.is_empty() {
                // The window the step reads ([ws(s), s)) holds the request's tokens; written window pages are
                // private to one sequence of the step.
                assert_eq!(w.win_pages.len(), w.pages.len(), "window table length req {}", w.req);
                for p in window_start(s)..s {
                    let wp = w.win_pages[(p / B) as usize];
                    assert!(wp != WIN_NONE, "req {} pos {p}: no window page", w.req);
                    assert_eq!(self.win[wp as usize][(p % B) as usize], toks[p as usize], "window mismatch req {} pos {p}", w.req);
                }
                let rows: Vec<(u32, u32)> = match w.kind {
                    WorkKind::Prefill { .. } => w.tokens.iter().enumerate().map(|(i, &t)| (s + i as u32, t)).collect(),
                    WorkKind::Decode => {
                        let dv = self.slot_drafts[w.slot as usize][..w.tokens.len() - 1].iter().map(|d| d.unwrap().2);
                        std::iter::once(w.tokens[0]).chain(dv).enumerate().map(|(i, t)| (s + i as u32, t)).collect()
                    }
                };
                for (p, t) in rows {
                    let wp = w.win_pages[(p / B) as usize];
                    if wp == WIN_NONE {
                        assert!(matches!(w.kind, WorkKind::Prefill { .. }), "req {} decode row {p}: no window page", w.req);
                        continue;
                    }
                    let owner = *win_written.entry(wp).or_insert(w.req);
                    assert_eq!(owner, w.req, "window page {wp} written by req {owner} and req {} in one step", w.req);
                    self.win[wp as usize][(p % B) as usize] = t;
                }
            }
            let sampling = !matches!(w.kind, WorkKind::Prefill { last: false });
            let need = s + w.tokens.len() as u32 + if sampling { self.num_spec } else { 0 };
            assert!(
                w.pages.len() as u32 >= need.div_ceil(B),
                "page table too short"
            );
            match w.kind {
                WorkKind::Prefill { last } => {
                    let e = s + w.tokens.len() as u32;
                    assert_eq!(&w.tokens[..], &toks[s as usize..e as usize]);
                    assert_eq!(last, e as usize == toks.len());
                    let mut st = self.slot[w.slot as usize].unwrap();
                    for (i, &t) in w.tokens.iter().enumerate() {
                        let p = s + i as u32;
                        self.write_kv(&w.pages, p, t);
                        st = state_push(st, t);
                        if (p + 1).is_multiple_of(B) || p + 1 == e {
                            self.hist[w.slot as usize].insert(p + 1, st);
                        }
                    }
                    self.slot[w.slot as usize] = Some(st);
                    if last {
                        let t = oracle(w.req, e);
                        let d = self.drafts(w.req, e + 1, k);
                        for p in e..e + k {
                            self.write_kv(&w.pages, p, GARBAGE);
                        }
                        let src = DraftSrc::PrefillLast {
                            len: w.tokens.len() as u32,
                            resumed: self.slot_resumed[w.slot as usize],
                        };
                        self.store_drafts(w.slot, w.req, e + 1, &d, src);
                        // Like the executor: drafts stay in the slot buffer, the scheduler gets placeholders.
                        out.push(SeqResult {
                            tokens: vec![t],
                            drafts: vec![0; d.len()],
                        });
                    } else {
                        out.push(SeqResult::default());
                    }
                }
                WorkKind::Decode => {
                    let nv = w.tokens.len() - 1;
                    assert!(nv as u32 <= self.num_spec);
                    assert_eq!(toks.len() as u32, s + 1);
                    assert_eq!(w.tokens[0], toks[s as usize]);
                    let dv = self.verified_drafts(w);
                    let mut committed = Vec::new();
                    let mut st = self.slot[w.slot as usize].unwrap();
                    self.write_kv(&w.pages, s, w.tokens[0]);
                    for (i, &t) in dv.iter().enumerate() {
                        self.write_kv(&w.pages, s + 1 + i as u32, t);
                    }
                    st = state_push(st, w.tokens[0]);
                    self.hist[w.slot as usize].insert(s + 1, st);
                    for i in 1..=nv {
                        let want = oracle(w.req, s + i as u32);
                        committed.push(want);
                        if dv[i - 1] != want {
                            break;
                        }
                        st = state_push(st, want);
                        self.hist[w.slot as usize].insert(s + i as u32 + 1, st);
                    }
                    if committed.len() == nv && (nv == 0 || *committed.last().unwrap() == dv[nv - 1]) {
                        committed.push(oracle(w.req, s + 1 + nv as u32));
                    }
                    let end = s + committed.len() as u32;
                    for p in end..end + k {
                        self.write_kv(&w.pages, p, GARBAGE);
                    }
                    self.slot[w.slot as usize] = Some(st);
                    let d = self.drafts(w.req, end + 1, k);
                    self.store_drafts(w.slot, w.req, end + 1, &d, DraftSrc::Decode);
                    out.push(SeqResult {
                        tokens: committed,
                        drafts: vec![0; d.len()],
                    });
                }
            }
        }
        let new_hist = self.hist.clone();
        for op in &plan.post_ops {
            self.op(op, &new_hist);
        }
        StepResult { seqs: out }
    }
}

#[derive(Debug, Clone)]
struct Done {
    output: Vec<u32>,
    reason: FinishReason,
    cached: u32,
}

struct Harness {
    s: Scheduler,
    x: Exec,
    done: HashMap<ReqId, Done>,
    outputs: HashMap<ReqId, Vec<u32>>,
    prompts: HashMap<ReqId, Vec<u32>>,
    plans: Vec<(usize, usize, usize)>, // (decode seqs, prefill tokens, total tokens)
    drafts: Vec<(usize, usize, u32)>,  // (decode seqs, drafts verified per decode, plan.num_draft)
    saw_ops: Vec<CacheOp>,
    /// Two dies: planned page-table entries per die, how many of them sit on their block position's die, and the
    /// distinct (page, block) entries that do not (each one a spill allocation).
    die_entries: [u64; 2],
    parity_entries: u64,
    off_parity: HashSet<(u32, usize)>,
    /// Prefill-only plans run (overlap lane), and those with host loads in `post_ops` (for sequences they admit to
    /// run later: the loads complete with the plan, at `update_prefill`).
    lane_plans: u64,
    lane_post_loads: u64,
}

fn cfg(pages: u32, ckpts: u32, host_pages: u32, host_ckpts: u32) -> CacheConfig {
    CacheConfig {
        page_size: B,
        num_kv_pages: pages,
        die_split_page: 0,
        num_slots: 8,
        num_ckpts: ckpts,
        num_host_kv_pages: host_pages,
        num_host_ckpts: host_ckpts,
        num_spec: 4,
        max_step_tokens: 1024,
        max_seqs: 8,
        kv_page_bytes: 128 * 11 * 1024,
        ckpt_bytes: 30 << 20,
        image_scratch_pages: 0,
        num_win_pages: 0,
        win_die_split: 0,
    }
}

fn pol() -> SchedPolicy {
    SchedPolicy {
        admission_watermark_pages: 1,
        max_prefill_tokens: 512,
        ..Default::default()
    }
}

impl Harness {
    fn new(c: CacheConfig, p: SchedPolicy) -> Self {
        Self {
            x: Exec::new(&c, 70),
            s: Scheduler::new(c, p),
            done: HashMap::new(),
            outputs: HashMap::new(),
            prompts: HashMap::new(),
            plans: Vec::new(),
            drafts: Vec::new(),
            saw_ops: Vec::new(),
            die_entries: [0; 2],
            parity_entries: 0,
            off_parity: HashSet::new(),
            lane_plans: 0,
            lane_post_loads: 0,
        }
    }

    fn add(&mut self, id: ReqId, prompt: Vec<u32>, max_tokens: u32) {
        self.add_with(id, prompt, max_tokens, SamplingParams::default(), vec![]);
    }

    fn add_with(
        &mut self,
        id: ReqId,
        prompt: Vec<u32>,
        max_tokens: u32,
        sampling: SamplingParams,
        block_hashes: Vec<crate::hash::BlockHash>,
    ) {
        self.x.record.insert(id, prompt.clone());
        self.prompts.insert(id, prompt.clone());
        self.s.add_request(Request {
            id,
            prompt,
            max_tokens,
            sampling,
            stop_token_ids: vec![STOP],
            ignore_eos: false,
            block_hashes,
        });
    }

    fn handle(&mut self, evs: Vec<Event>) {
        for e in evs {
            match e {
                Event::Tokens { id, tokens } => {
                    self.x
                        .record
                        .get_mut(&id)
                        .unwrap()
                        .extend_from_slice(&tokens);
                    self.outputs.entry(id).or_default().extend(tokens);
                }
                Event::Finished {
                    id,
                    tokens,
                    reason,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                } => {
                    let mut out = self.outputs.remove(&id).unwrap_or_default();
                    out.extend(tokens);
                    if reason != FinishReason::Abort {
                        assert_eq!(out.len() as u32, completion_tokens);
                        let pl = prompt_tokens;
                        for (i, &t) in out.iter().enumerate() {
                            assert_eq!(
                                t,
                                oracle(id, pl + i as u32),
                                "output token {i} of req {id}"
                            );
                        }
                    }
                    self.x.record.remove(&id);
                    self.done.insert(
                        id,
                        Done {
                            output: out,
                            reason,
                            cached: cached_tokens,
                        },
                    );
                }
            }
        }
    }

    /// One step; false if idle.
    fn step(&mut self) -> bool {
        let Some(plan) = self.s.schedule() else {
            let ev = self.s.drain_events();
            self.handle(ev);
            return false;
        };
        let c = self.s.config();
        assert!(
            plan.num_tokens() as u32 <= c.max_step_tokens,
            "token budget exceeded"
        );
        assert!(plan.seqs.len() as u32 <= c.max_seqs);
        let nd = plan
            .seqs
            .iter()
            .filter(|w| w.kind == WorkKind::Decode)
            .count();
        let pt: usize = plan
            .seqs
            .iter()
            .filter(|w| w.kind != WorkKind::Decode)
            .map(|w| w.tokens.len())
            .sum();
        self.plans.push((nd, pt, plan.num_tokens()));
        if c.image_scratch_pages > 0 {
            let img: u32 = plan
                .seqs
                .iter()
                .filter(|w| w.kind != WorkKind::Decode)
                .map(|w| (w.start_pos + w.tokens.len() as u32).div_ceil(c.page_size))
                .sum();
            assert!(img <= c.image_scratch_pages, "image scratch exceeded: {img}");
        }
        let nv = plan.seqs.iter().find(|w| w.kind == WorkKind::Decode).map_or(0, |w| w.tokens.len() - 1);
        self.drafts.push((nd, nv, plan.num_draft));
        self.saw_ops
            .extend(plan.pre_ops.iter().chain(&plan.post_ops).copied());
        let split = c.die_split_page;
        if split > 0 {
            for w in &plan.seqs {
                for (i, &p) in w.pages.iter().enumerate() {
                    let die = u8::from(p >= split);
                    self.die_entries[die as usize] += 1;
                    if die == (i & 1) as u8 {
                        self.parity_entries += 1;
                    } else {
                        self.off_parity.insert((p, i));
                    }
                }
            }
        }
        let res = self.x.run(&plan);
        let ev = self.s.update(&plan, &res);
        self.s.check();
        self.handle(ev);
        true
    }

    /// Overlap lane: `schedule_prefill`, the plan checked and its `pre_ops` run (on the decode stream).
    fn lane_launch(&mut self) -> Option<StepPlan> {
        let plan = self.s.schedule_prefill()?;
        assert!(self.s.prefill_inflight() && self.s.has_work());
        let (c, p) = (self.s.config(), self.s.policy());
        let cap = c.max_step_tokens.min(p.overlap_max_tokens).min(p.max_prefill_tokens);
        assert!(plan.num_tokens() as u32 <= cap, "prefill-only plan over budget");
        assert!(plan.seqs.len() as u32 <= c.max_seqs);
        assert!(plan.seqs.iter().all(|w| w.kind != WorkKind::Decode), "decode in a prefill-only plan");
        self.lane_plans += 1;
        let load = |o: &CacheOp| matches!(o, CacheOp::KvFromHost { .. } | CacheOp::CkptFromHost { .. });
        self.lane_post_loads += u64::from(plan.post_ops.iter().any(load));
        self.saw_ops.extend(plan.pre_ops.iter().chain(&plan.post_ops).copied());
        self.x.lane_pre(&plan);
        self.s.check();
        Some(plan)
    }

    fn lane_finish(&mut self, plan: &StepPlan) {
        let res = self.x.lane_run(plan);
        let ev = self.s.update_prefill(plan, &res);
        assert!(!self.s.prefill_inflight());
        self.s.check();
        self.handle(ev);
    }

    /// One engine-loop iteration with the overlap lane: a prefill-only plan completes after `lat` decode plans (at
    /// once when none runs). False if idle.
    fn overlap_step(&mut self, lane: &mut Option<(StepPlan, u32)>, lat: u32) -> bool {
        if lane.as_ref().is_some_and(|&(_, age)| age >= lat) {
            let (plan, _) = lane.take().expect("lane");
            self.lane_finish(&plan);
        }
        if lane.is_none() {
            *lane = self.lane_launch().map(|p| (p, 0));
        }
        let n = self.plans.len();
        let ran = self.step();
        let Some((_, age)) = lane else {
            return ran;
        };
        if ran {
            assert_eq!(self.plans[n].1, 0, "prefill in a decode plan while a prefill-only plan is in flight");
            *age += 1;
        } else {
            *age = lat;
        }
        true
    }

    fn run_overlap(&mut self, lat: u32) {
        let mut lane = None;
        let mut n = 0;
        while self.s.has_work() {
            assert!(self.overlap_step(&mut lane, lat), "stalled with work");
            n += 1;
            assert!(n < 100_000, "did not finish");
        }
        self.step();
    }

    fn run(&mut self) {
        let mut n = 0;
        while self.s.has_work() {
            assert!(self.step(), "stalled with work");
            n += 1;
            assert!(n < 100_000, "did not finish");
        }
        self.step();
    }

    fn turn(&mut self, id: ReqId, prompt: Vec<u32>, max_tokens: u32) -> Done {
        self.add(id, prompt, max_tokens);
        self.run();
        self.done[&id].clone()
    }
}

fn toks(seed: u64, n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| 100 + (mix(seed.wrapping_mul(7919).wrapping_add(i as u64)) % 900) as u32)
        .collect()
}

#[test]
fn prefix_hits_across_turns() {
    let mut h = Harness::new(cfg(256, 32, 0, 0), pol());
    let p1 = toks(1, 1000);
    let d1 = h.turn(1, p1.clone(), 300);
    assert_eq!(d1.cached, 0);
    assert_eq!(d1.output.len(), 300);
    assert_eq!(d1.reason, FinishReason::Length);
    let full: Vec<u32> = p1.iter().chain(&d1.output).copied().collect(); // 1300 tokens, 1299 computed

    // Real agentic client: next prompt contains the model's own output -> hit at the last decode boundary.
    let mut p2 = full.clone();
    p2.extend(toks(2, 200));
    assert_eq!(h.turn(2, p2, 5).cached, 1280);

    // Teacher-forced history (output replaced) -> hit at the prompt-tail checkpoint (last boundary <= 999).
    let mut p3 = p1.clone();
    p3.extend(toks(3, 300));
    assert_eq!(h.turn(3, p3, 5).cached, 896);

    // Prompt diverges one token before the previous end: still the 896 checkpoint.
    let mut p4 = p1[..999].to_vec();
    p4.extend(toks(4, 50));
    assert_eq!(h.turn(4, p4, 5).cached, 896);

    // Previous prompt length a multiple of 128 (1024): tail checkpoint at 896 serves both the extension and the
    // one-token-short re-tokenisation; never more than one block short.
    let p5 = toks(5, 1024);
    h.turn(5, p5.clone(), 3);
    let mut p6 = p5[..1023].to_vec();
    p6.extend(toks(6, 10));
    assert_eq!(h.turn(6, p6, 3).cached, 896);
    let mut p7 = p5.clone();
    p7.extend(toks(7, 10));
    assert_eq!(h.turn(7, p7, 3).cached, 896);

    // Identical prompt resubmitted: hit capped at len-1, rounded down to a checkpoint.
    assert_eq!(h.turn(8, p1.clone(), 3).cached, 896);
    let m = h.s.metrics();
    assert!(m.prefix_hit_tokens > 0 && m.prompt_tokens > m.prefix_hit_tokens);
}

#[test]
fn checkpoint_limited_hit_and_branch_checkpoint() {
    // No ordinary chunk-end checkpoints: only prompt tails, decode boundaries and branch points.
    let p = SchedPolicy {
        prefill_ckpt_min_spacing: u32::MAX,
        ..pol()
    };
    let mut h = Harness::new(cfg(256, 32, 0, 0), p);
    let shared = toks(10, 1500);
    let mut a = shared.clone();
    a.extend(toks(11, 500)); // 2000 tokens: tail checkpoint at 1920 only
    h.turn(1, a, 1);
    // Shares 1500 tokens = 11 full blocks of cached KV, but no checkpoint at or below 1408: no hit.
    let mut b = shared.clone();
    b.extend(toks(12, 300));
    assert_eq!(h.turn(2, b, 1).cached, 0);
    // Request 2 saved a branch checkpoint at the end of the shared KV run (1408): the next sibling hits it.
    let mut c = shared.clone();
    c.extend(toks(13, 300));
    assert_eq!(h.turn(3, c, 1).cached, 1408);
}

#[test]
fn chunk_end_checkpoints_respect_spacing() {
    let p = SchedPolicy {
        prefill_ckpt_min_spacing: 1024,
        ..pol()
    };
    let mut h = Harness::new(cfg(256, 32, 0, 0), p);
    let a = toks(20, 3000);
    h.turn(1, a.clone(), 1);
    // Chunks of 512: checkpoints at 1024, 2048 and the tail 2944.
    for (cut, want) in [(1100, 1024), (2100, 2048), (2990, 2944), (1000, 0)] {
        let mut b = a[..cut].to_vec();
        b.extend(toks(cut as u64, 20));
        let id = 100 + cut as u64;
        let got = h.turn(id, b, 1).cached;
        assert!(got >= want, "cut {cut}: hit {got} < {want}");
    }
}

#[test]
fn eviction_lru_and_uncovered_first() {
    // 40 pages: each 1000-token request needs 8 pages + drafts; cache holds only a few finished ones.
    let mut h = Harness::new(cfg(40, 8, 0, 0), pol());
    let prompts: Vec<Vec<u32>> = (0..8).map(|i| toks(30 + i, 1000)).collect();
    for (i, p) in prompts.iter().enumerate() {
        h.turn(i as u64, p.clone(), 2);
    }
    // Oldest prompt evicted, newest still cached.
    let mut old = prompts[0].clone();
    old.push(5);
    assert_eq!(h.turn(100, old, 1).cached, 0);
    let mut new = prompts[7].clone();
    new.push(5);
    assert_eq!(h.turn(101, new, 1).cached, 896);
    assert!(h.s.metrics().cache.kv_dropped > 0);
}

#[test]
fn offload_round_trip() {
    let mut h = Harness::new(cfg(40, 4, 400, 32), pol());
    let a = toks(40, 1000);
    h.turn(1, a.clone(), 40);
    for i in 0..6 {
        h.turn(10 + i, toks(50 + i, 1000), 2);
    }
    let m = h.s.metrics();
    assert!(
        m.cache.kv_to_host > 0 && m.cache.ckpt_to_host > 0,
        "{:?}",
        m.cache
    );
    assert_eq!(m.cache.kv_dropped, 0);
    let mut b = a.clone();
    b.extend(toks(41, 30));
    let d = h.turn(2, b, 3);
    assert_eq!(d.cached, 896);
    let m = h.s.metrics();
    assert!(
        m.cache.kv_from_host > 0 && m.cache.ckpt_from_host > 0,
        "{:?}",
        m.cache
    );
    assert!(h
        .saw_ops
        .iter()
        .any(|o| matches!(o, CacheOp::KvFromHost { .. })));
    assert!(h
        .saw_ops
        .iter()
        .any(|o| matches!(o, CacheOp::CkptFromHost { .. })));
    assert!(m.offload_bytes_h2d() > 0 && m.offload_bytes_d2h() > 0);
}

#[test]
fn two_die_page_tables_stripe_by_block_position() {
    // As `offload_round_trip`, with the device pages split over two dies: every page-table entry of every plan sits
    // on its block position's die (block i on die i % 2), including blocks reloaded from the host tier.
    let mut c = cfg(40, 4, 400, 32);
    c.die_split_page = 20;
    let mut h = Harness::new(c, pol());
    let a = toks(40, 1000);
    h.turn(1, a.clone(), 40);
    for i in 0..6 {
        h.turn(10 + i, toks(50 + i, 1000), 2);
    }
    let mut b = a.clone();
    b.extend(toks(41, 30));
    assert_eq!(h.turn(2, b, 3).cached, 896);
    let m = h.s.metrics();
    assert!(m.cache.kv_to_host > 0 && m.cache.kv_from_host > 0, "{:?}", m.cache);
    assert!(h.saw_ops.iter().any(|o| matches!(o, CacheOp::KvFromHost { .. })));
    assert!(h.die_entries[0] > 0 && h.die_entries[1] > 0, "{:?}", h.die_entries);
    assert_eq!(m.cache.kv_die_spills, 0);
    assert!(h.off_parity.is_empty(), "{:?}", h.off_parity);
    assert_eq!(h.parity_entries, h.die_entries[0] + h.die_entries[1]);
    let a = h.s.audit();
    assert!(a.idle && a.issues.is_empty(), "{a:#?}");
}

#[test]
fn preemption_and_resume() {
    // Two long generations that cannot both stay resident.
    let mut c = cfg(30, 16, 0, 0);
    c.num_slots = 4;
    let mut h = Harness::new(c, pol());
    h.add(1, toks(60, 600), 1500);
    h.add(2, toks(61, 600), 1500);
    h.run();
    for id in [1, 2] {
        let d = &h.done[&id];
        assert_eq!(d.reason, FinishReason::Length);
        assert_eq!(d.output.len(), 1500);
    }
    let m = h.s.metrics();
    assert!(m.preemptions > 0);
    assert!(
        m.resume_hit_tokens > 0,
        "resume should hit the preempted sequence's own checkpoints"
    );
}

#[test]
fn image_scratch_cap_defers_prefills() {
    // 10 pages of image scratch: prompts of 900 tokens (8 pages each at the end) cannot prefill side by side.
    let mut c = cfg(400, 64, 0, 0);
    c.max_step_tokens = 2048;
    c.image_scratch_pages = 10;
    let p = SchedPolicy { max_prefill_tokens: 2048, ..pol() };
    let mut h = Harness::new(c.clone(), p.clone());
    for i in 0..4 {
        h.add(i, toks(90 + i, 900), 60);
    }
    h.run();
    let m = h.s.metrics();
    assert!(m.scratch_deferrals > 0);
    assert_eq!(m.computed_prefill_tokens, 4 * 900);
    assert!(m.prometheus().contains("q36:image_scratch_deferrals_total"));
    // Same work without the cap: no deferrals, and the outputs are the same tokens (deferral only reorders steps).
    let mut c0 = c;
    c0.image_scratch_pages = 0;
    let mut h0 = Harness::new(c0, p);
    for i in 0..4 {
        h0.add(i, toks(90 + i, 900), 60);
    }
    h0.run();
    assert_eq!(h0.s.metrics().scratch_deferrals, 0);
    assert_eq!(h.outputs, h0.outputs);
}

#[test]
fn budget_and_prefill_interval() {
    let mut c = cfg(400, 64, 0, 0);
    c.max_step_tokens = 600;
    let p = SchedPolicy {
        prefill_interval: 3,
        max_prefill_tokens: 384,
        ..pol()
    };
    let mut h = Harness::new(c, p);
    for i in 0..6 {
        h.add(i, toks(70 + i, 900), 60);
    }
    h.run();
    let mut since = 0;
    for &(nd, pt, total) in &h.plans {
        assert!(total <= 600);
        assert!(pt <= 384);
        if nd > 0 && pt > 0 {
            assert!(
                since >= 2,
                "prefill ran {since} steps after the previous prefill step while decoding"
            );
        }
        since = if pt > 0 || nd == 0 { 0 } else { since + 1 };
    }
    assert!(
        h.plans.iter().any(|&(nd, pt, _)| nd > 0 && pt > 0),
        "expected mixed steps"
    );
    let m = h.s.metrics();
    assert_eq!(m.computed_prefill_tokens, 6 * 900);
    assert!(m.spec_accepted_tokens > 0 && m.spec_accepted_tokens < m.spec_draft_tokens);
}

#[test]
fn prefill_interval_adapts_to_decoders() {
    // interval = clamp(1 + min(D, 2 * peak - D) / 2, 1, 3): every step with one decoder, every 3rd step with four
    // (capped), and every step again with six when the peak is 3 (min(6, 0) = 0). A 3000-token prompt needs
    // several 1000-token chunks; their steps show the interval.
    let mixed_steps = |decoders: u64, peak: u32| -> Vec<usize> {
        let mut c = cfg(400, 64, 0, 0);
        c.max_step_tokens = 1024;
        let p = SchedPolicy {
            prefill_interval_per_decoders: 2,
            prefill_interval_max: 3,
            prefill_interval_peak_decoders: peak,
            max_prefill_tokens: 1000,
            ..pol()
        };
        let mut h = Harness::new(c, p);
        for i in 0..decoders {
            h.add(i, toks(90 + i, 200), 400);
        }
        while h.plans.last().is_none_or(|&(nd, _, _)| nd < decoders as usize) {
            assert!(h.step());
        }
        let first = h.plans.len();
        h.add(10, toks(300, 3000), 3);
        while !h.done.contains_key(&10) {
            assert!(h.step());
        }
        // Steps after the prompt was added (0 = the first one) that carried prefill.
        let steps: Vec<usize> = (first..h.plans.len())
            .filter(|&i| h.plans[i].1 > 0)
            .collect();
        for &i in &steps {
            assert_eq!(h.plans[i].0, decoders as usize, "decoders changed during the test");
        }
        h.run();
        assert!(steps.len() >= 3, "{steps:?}");
        steps.iter().map(|i| i - first).collect()
    };
    let s1 = mixed_steps(1, 80);
    assert_eq!(s1[0], 0);
    assert!(s1.windows(2).all(|w| w[1] - w[0] == 1), "{s1:?}");
    let s4 = mixed_steps(4, 80);
    assert!(s4[0] <= 2, "first chunk waited more than the interval: {s4:?}");
    assert!(s4.windows(2).all(|w| w[1] - w[0] == 3), "{s4:?}");
    let s6 = mixed_steps(6, 3);
    assert_eq!(s6[0], 0);
    assert!(s6.windows(2).all(|w| w[1] - w[0] == 1), "{s6:?}");
}

#[test]
fn load_adaptive_draft_count() {
    // spec_tiers: 4 drafts with <= 2 decoders, 3 with 3..4, 1 above 4. Eight requests of different lengths: the
    // count follows the number of decoders as they arrive and finish; a step after a smaller count verifies only the
    // drafts its sequences hold, and every output stays the oracle's.
    let mut c = cfg(400, 64, 0, 0);
    c.max_step_tokens = 2048;
    let p = SchedPolicy {
        spec_tiers: vec![(2, 3), (4, 1)],
        max_prefill_tokens: 2000,
        ..pol()
    };
    let mut h = Harness::new(c, p);
    for i in 0..8u64 {
        h.add(i, toks(500 + i, 150 + 40 * i as usize), 30 + 25 * i as u32);
    }
    h.run();
    for i in 0..8u64 {
        assert_eq!(h.done[&i].output.len() as u32, 30 + 25 * i as u32, "req {i}");
    }
    let mut prev = None;
    for &(nd, nv, k) in &h.drafts {
        let want = if nd > 4 { 1 } else if nd > 2 { 3 } else { 4 };
        assert_eq!(k, want, "decoders {nd}");
        if nd > 0 {
            assert!(nv as u32 <= k && prev.is_none_or(|p| nv as u32 <= p), "verify {nv}, step {k}, previous {prev:?}");
        }
        prev = Some(k);
    }
    for k in [1, 3, 4] {
        assert!(h.drafts.iter().any(|&(nd, nv, _)| nd > 0 && nv == k), "no step verified {k} drafts");
    }
}

#[test]
fn non_monotone_draft_count() {
    // spec_tiers where the count rises with load and falls again (fewer drafts at a few decoders): 2 drafts
    // with 1..2 decoders, 4 (num_spec) with 3..4, 1 above 4. A step whose count rose verifies only the drafts its
    // sequences hold (at most the previous step's count); outputs stay the oracle's.
    let mut c = cfg(400, 64, 0, 0);
    c.max_step_tokens = 2048;
    let p = SchedPolicy {
        spec_tiers: vec![(0, 2), (2, 4), (4, 1)],
        max_prefill_tokens: 2000,
        ..pol()
    };
    let mut h = Harness::new(c, p);
    for i in 0..8u64 {
        h.add(i, toks(600 + i, 150 + 40 * i as usize), 30 + 25 * i as u32);
    }
    h.run();
    for i in 0..8u64 {
        assert_eq!(h.done[&i].output.len() as u32, 30 + 25 * i as u32, "req {i}");
    }
    let mut prev = None;
    for &(nd, nv, k) in &h.drafts {
        let want = if nd > 4 { 1 } else if nd > 2 { 4 } else if nd > 0 { 2 } else { 4 };
        assert_eq!(k, want, "decoders {nd}");
        if nd > 0 {
            assert!(nv as u32 <= k && prev.is_none_or(|p| nv as u32 <= p), "verify {nv}, step {k}, previous {prev:?}");
        }
        prev = Some(k);
    }
    for k in [1, 2, 4] {
        assert!(h.drafts.iter().any(|&(nd, nv, _)| nd > 0 && nv == k), "no step verified {k} drafts");
    }
}

#[test]
fn verify_rows_read_only_proposed_drafts() {
    // Verify rows padded with never-proposed draft slots are exact only for greedy drafts
    // (a sampled draft is accepted with min(1, p/q) under the law it was drawn from). The mock executor keeps drafts
    // in a per-slot buffer that is never cleared and hands the scheduler placeholders, like the real executor, and
    // checks that every verify row reads the request's latest proposal for exactly that position (`verified_drafts`).
    // Drive the transitions where a stale entry sits in the slot: the draft count falling under spec_tiers (stale
    // suffix of a pass with more drafts), one-token prompt tails on a full prefix hit and other prompt-finishing
    // chunks next to decodes, slot reuse, preemption and resume.
    let tiers = vec![(1, 2), (3, 1)];

    // Phase 1: one-token tails and other prompt ends while 1..6 sequences decode.
    let mut c = cfg(256, 64, 0, 0);
    c.num_slots = 6;
    c.max_seqs = 6;
    let p = SchedPolicy {
        spec_tiers: tiers.clone(),
        ..pol()
    };
    let mut h = Harness::new(c, p);
    let base = toks(700, 1025);
    h.turn(1, base.clone(), 40); // alone: 4 drafts per pass; prompt-tail checkpoint at 1024
    for i in 0..10u64 {
        let mut q = base[..1024].to_vec();
        q.push(200 + i as u32); // 1024 cached tokens + 1: the last prefill chunk is one token
        if i % 3 == 2 {
            q.extend(toks(710 + i, 37)); // a longer tail
        }
        h.add(10 + i, q, 20 + 23 * i as u32);
        for _ in 0..(3 + 5 * i) {
            h.step();
        }
    }
    h.run();
    for i in 0..10u64 {
        assert_eq!(h.done[&(10 + i)].output.len() as u32, 20 + 23 * i as u32, "req {}", 10 + i);
    }
    let tail1 = h
        .x
        .verified_from
        .iter()
        .filter(|(s, _)| matches!(s, DraftSrc::PrefillLast { len: 1, resumed: true }))
        .map(|(_, &n)| n)
        .sum::<u64>();
    assert!(tail1 >= 5, "decodes verifying one-token-tail drafts: {:?}", h.x.verified_from);
    assert!(h.x.stale_suffix > 0, "no decode verified fewer drafts than its slot held from an earlier pass");
    for k in [1, 2, 4] {
        assert!(h.drafts.iter().any(|&(nd, nv, _)| nd > 0 && nv == k), "no step verified {k} drafts");
    }

    // Phase 2: preemption and resume (two long generations that cannot both stay resident) under the same tiers.
    let mut c = cfg(30, 16, 0, 0);
    c.num_slots = 4;
    let p = SchedPolicy {
        spec_tiers: tiers,
        ..pol()
    };
    let mut h = Harness::new(c, p);
    h.add(1, toks(60, 600), 1500);
    h.add(2, toks(61, 600), 1500);
    h.run();
    for id in [1, 2] {
        assert_eq!(h.done[&id].output.len(), 1500);
    }
    assert!(h.s.metrics().preemptions > 0);
    let resumed = h
        .x
        .verified_from
        .iter()
        .filter(|(s, _)| matches!(s, DraftSrc::PrefillLast { resumed: true, .. }))
        .map(|(_, &n)| n)
        .sum::<u64>();
    assert!(resumed > 0, "no decode verified drafts of a resumed prompt end: {:?}", h.x.verified_from);
    assert!(h.x.stale_suffix > 0);
}

#[test]
fn stop_tokens_and_abort() {
    let mut h = Harness::new(cfg(64, 8, 0, 0), pol());
    // Find a request id whose oracle emits STOP: force via a prompt and patch oracle? Instead use max_tokens=1.
    let d = h.turn(1, toks(80, 200), 1);
    assert_eq!((d.output.len(), d.reason), (1, FinishReason::Length));
    h.add(2, toks(81, 300), 1000);
    h.add(3, toks(82, 300), 1000);
    for _ in 0..5 {
        h.step();
    }
    assert!(h.s.abort(2));
    assert!(h.s.abort(3));
    h.run();
    assert_eq!(h.done[&2].reason, FinishReason::Abort);
    assert_eq!(h.done[&3].reason, FinishReason::Abort);
    assert_eq!(h.s.num_running(), 0);
    // Too large for the KV pool: rejected immediately.
    h.add(4, toks(83, 64 * 128), 4);
    h.run();
    assert_eq!(h.done[&4].reason, FinishReason::Abort);
}

#[test]
fn stop_token_truncates_accepted_tokens() {
    // Request whose oracle hits STOP is unlikely; emulate with stop id = an oracle token.
    let mut h = Harness::new(cfg(64, 8, 0, 0), pol());
    let id = 9;
    let prompt = toks(90, 300);
    let stop_at = oracle(id, 300 + 7);
    h.x.record.insert(id, prompt.clone());
    h.s.add_request(Request {
        id,
        prompt,
        max_tokens: 100,
        sampling: SamplingParams::default(),
        stop_token_ids: vec![stop_at],
        ignore_eos: false,
        block_hashes: vec![],
    });
    h.run();
    let d = &h.done[&id];
    assert_eq!(d.reason, FinishReason::Stop);
    assert_eq!(*d.output.last().unwrap(), stop_at);
    assert!(d.output.len() <= 8);
}

#[test]
fn submitter_block_hashes_and_penalty_prompt() {
    // The server hashes prompts on its HTTP threads: precomputed block hashes give the same (content-checked) prefix
    // hits as the scheduler's own, and a list of the wrong length is ignored. Only a request with a repetition
    // penalty passes its prompt to the executor (checked by the mock executor).
    let mut h = Harness::new(cfg(64, 8, 0, 0), pol());
    let prompt = toks(91, 700);
    let mut hashes = Vec::new();
    crate::hash::extend_hashes(&mut hashes, &prompt, B as usize);
    let cases = [(1, hashes.clone(), 1.3), (2, hashes, 1.0), (3, vec![7; 2], 1.0), (4, Vec::new(), 1.3)];
    for (id, block_hashes, rep) in cases {
        let sampling = SamplingParams { repetition_penalty: rep, ..Default::default() };
        h.add_with(id, prompt.clone(), 3, sampling, block_hashes);
        h.run();
        let want = if id == 1 { 0 } else { (700 - 1) / B * B };
        assert_eq!(h.done[&id].cached, want, "request {id}");
    }
}

#[test]
fn checkpoint_retention_keeps_resume_points() {
    // Device pool of 7 checkpoints for 3 interleaved conversations with teacher-forced history: each turn
    // leaves a prompt-tail and a decode-tail checkpoint. Resuming from the prompt tail retires its decode-tail
    // sibling and the previous resume point, so every conversation keeps its own resume point under LRU.
    for supersede in [true, false] {
        let p = SchedPolicy {
            supersede_resumed_ckpts: supersede,
            prefill_ckpt_min_spacing: u32::MAX,
            ..pol()
        };
        let mut h = Harness::new(cfg(400, 7, 0, 0), p);
        let mut convs: Vec<Vec<u32>> = (0..3).map(|i| toks(200 + i, 400)).collect();
        let mut misses = 0;
        let mut id = 1;
        for round in 0..6 {
            for (ci, conv) in convs.iter_mut().enumerate() {
                let d = h.turn(id, conv.clone(), 300);
                if round > 0 && d.cached != (conv.len() as u32 - 301) / B * B {
                    misses += 1;
                }
                conv.extend(toks(id * 31 + ci as u64, 300)); // dataset's assistant turn, not ours
                id += 1;
            }
        }
        if supersede {
            assert_eq!(misses, 0);
        } else {
            assert!(
                misses > 0,
                "plain LRU should lose resume points in this setting"
            );
        }
    }
}

#[test]
fn superseded_checkpoints_are_not_copied_at_eviction() {
    // As above, with a host checkpoint tier and no fixed backup budget (backups follow only the eviction rate of
    // ordinary victims). Resuming retires the previous turn's other checkpoints: they jump to the front of the
    // eviction order in the plan that admits the resuming request, which then needs a checkpoint, so no backup can
    // have reached them. They used to be copied to host synchronously in pre_ops; they are dropped now.
    let p = SchedPolicy {
        prefill_ckpt_min_spacing: u32::MAX,
        max_backup_bytes_per_step: 0,
        ..pol()
    };
    let mut h = Harness::new(cfg(400, 7, 0, 64), p);
    let mut convs: Vec<Vec<u32>> = (0..3).map(|i| toks(300 + i, 400)).collect();
    let mut misses = 0;
    let mut id = 1;
    for round in 0..6 {
        for (ci, conv) in convs.iter_mut().enumerate() {
            let d = h.turn(id, conv.clone(), 300);
            if round > 0 && d.cached != (conv.len() as u32 - 301) / B * B {
                misses += 1;
            }
            conv.extend(toks(id * 37 + ci as u64, 300));
            id += 1;
        }
    }
    let m = h.s.metrics().cache;
    assert_eq!(misses, 0);
    // The superseded checkpoints were evicted (dropped beyond the superseded-decode drops), never copied.
    assert!(m.ckpt_dropped > m.ckpt_superseded_dropped, "{m:?}");
    assert_eq!(m.ckpt_evict_copies, 0, "{m:?}");
}

#[test]
fn random_multiturn_stress() {
    // Random agentic-like traffic on a small device pool with a host tier; the mock executor verifies every
    // KV/GDN read. Conversations continue with either their own output or replaced (teacher-forced) history,
    // sometimes one token short. The last two runs split the device pages over two dies.
    let mut totals = (0u64, 0u64, 0u64, 0u64);
    for (seed, host, split) in [
        (1u64, true, 0),
        (2, false, 0),
        (3, true, 0),
        (4, true, 0),
        (5, true, 36),
        (6, false, 36),
    ] {
        let mut c = cfg(
            72,
            10,
            if host { 240 } else { 0 },
            if host { 20 } else { 0 },
        );
        c.die_split_page = split;
        let mut h = Harness::new(
            c,
            SchedPolicy {
                prefill_interval: 2,
                ..pol()
            },
        );
        // A shared "system prompt" makes conversations branch off a common cached path.
        let sys = toks(seed, 700);
        let fresh = |k: u64| -> Vec<u32> {
            let mut v = sys.clone();
            v.extend(toks(seed * 1000 + k, 50 + (mix(k) % 400) as usize));
            v
        };
        let mut convs: Vec<Vec<u32>> = (0..10).map(&fresh).collect();
        let mut started = 10u64;
        let mut next_id = 1u64;
        let mut live: HashMap<ReqId, usize> = HashMap::new();
        let mut hits = 0u64;
        for round in 0..3000u64 {
            for (ci, conv) in convs.iter().enumerate() {
                if live.values().any(|&c| c == ci)
                    || !mix(seed ^ (round << 8) ^ ci as u64).is_multiple_of(5)
                {
                    continue;
                }
                let id = next_id;
                next_id += 1;
                live.insert(id, ci);
                h.add(id, conv.clone(), 1 + (mix(id) % 300) as u32);
            }
            h.step();
            let finished: Vec<ReqId> = live
                .keys()
                .copied()
                .filter(|id| h.done.contains_key(id))
                .collect();
            for id in finished {
                let ci = live.remove(&id).unwrap();
                let d = &h.done[&id];
                hits += d.cached as u64;
                let r = mix(id ^ seed);
                let conv = &mut convs[ci];
                match r % 3 {
                    0 => conv.extend_from_slice(&d.output),
                    1 => conv.extend(toks(r, d.output.len())),
                    _ => {
                        conv.pop();
                    }
                }
                conv.extend(toks(r >> 8, 20 + (r % 300) as usize));
                if conv.len() > 3500 {
                    started += 1;
                    *conv = fresh(started);
                }
            }
        }
        h.run();
        // Drained: every device page and checkpoint is free or reclaimable, every slot free (no leak).
        let a = h.s.audit();
        assert!(a.idle && a.issues.is_empty(), "{a:#?}");
        assert_eq!(a.kv_pages_free + a.kv_pages_cached, a.kv_pages_total);
        assert_eq!(a.ckpts_free + a.ckpts_cached, a.ckpts_total);
        assert_eq!(a.slots_free, a.slots_total);
        assert!(hits > 0);
        let m = h.s.metrics();
        assert!(h.done.len() > 100, "{}", h.done.len());
        totals.0 += m.preemptions;
        totals.1 += m.cache.kv_from_host;
        totals.2 += m.cache.ckpt_from_host;
        totals.3 += m.cache.kv_dropped;
        if split > 0 {
            // Both dies hold KV; under this pressure a few pages spill, and every page-table entry off its block
            // position's die came from a spill.
            let all = h.die_entries[0] + h.die_entries[1];
            assert!(h.die_entries[0] > 0 && h.die_entries[1] > 0, "{:?}", h.die_entries);
            assert!(
                m.cache.kv_die_spills > 0 && h.off_parity.len() as u64 <= m.cache.kv_die_spills,
                "{} off-parity pages, {} spills",
                h.off_parity.len(),
                m.cache.kv_die_spills
            );
            assert!(h.parity_entries * 100 >= all * 99, "{} of {all} on parity", h.parity_entries);
        } else {
            assert_eq!(m.cache.kv_die_spills, 0);
        }
    }
    assert!(
        totals.0 > 0 && totals.1 > 0 && totals.2 > 0 && totals.3 > 0,
        "{totals:?}"
    );
}

#[test]
fn window_pages_multiturn_stress() {
    // Window pages (compressed KV format with an FP8 window): the mock executor checks that every step reads the
    // request's tokens from the window pages of [ws(start), start) and that written window pages are private.
    // Conversations grow past the 1,024-token window. A tight window pool forces checkpoint evictions for pages;
    // host KV pages stay on, host checkpoints are off (window pages keep checkpoints on device).
    for (seed, host, split, extra) in [(11u64, true, 0, 8), (12, false, 0, 200), (13, true, 36, 8), (14, false, 36, 40)] {
        let mut c = cfg(72, 30, if host { 240 } else { 0 }, 0);
        c.die_split_page = split;
        c.num_win_pages = 11 * c.num_slots + extra;
        c.win_die_split = if split > 0 { c.num_win_pages / 2 } else { 0 };
        let mut h = Harness::new(c, SchedPolicy { prefill_interval: 2, ..pol() });
        let sys = toks(seed, 700);
        let fresh = |k: u64| -> Vec<u32> {
            let mut v = sys.clone();
            v.extend(toks(seed * 1000 + k, 300 + (mix(k) % 900) as usize));
            v
        };
        let mut convs: Vec<Vec<u32>> = (0..10).map(&fresh).collect();
        let mut started = 10u64;
        let mut next_id = 1u64;
        let mut live: HashMap<ReqId, usize> = HashMap::new();
        let mut hits = 0u64;
        for round in 0..3000u64 {
            for (ci, conv) in convs.iter().enumerate() {
                if live.values().any(|&c| c == ci) || !mix(seed ^ (round << 8) ^ ci as u64).is_multiple_of(5) {
                    continue;
                }
                let id = next_id;
                next_id += 1;
                live.insert(id, ci);
                h.add(id, conv.clone(), 1 + (mix(id) % 300) as u32);
            }
            h.step();
            let finished: Vec<ReqId> = live.keys().copied().filter(|id| h.done.contains_key(id)).collect();
            for id in finished {
                let ci = live.remove(&id).unwrap();
                let d = &h.done[&id];
                hits += d.cached as u64;
                let r = mix(id ^ seed);
                let conv = &mut convs[ci];
                match r % 3 {
                    0 => conv.extend_from_slice(&d.output),
                    1 => conv.extend(toks(r, d.output.len())),
                    _ => {
                        conv.pop();
                    }
                }
                conv.extend(toks(r >> 8, 20 + (r % 300) as usize));
                if conv.len() > 4000 {
                    started += 1;
                    *conv = fresh(started);
                }
            }
        }
        h.run();
        let a = h.s.audit();
        assert!(a.idle && a.issues.is_empty(), "{a:#?}");
        let m = h.s.metrics();
        assert!(hits > 0 && h.done.len() > 50, "hits {hits}, {} done", h.done.len());
        // Idle: the window pages in use are exactly the windows of the cached device checkpoints (audit), shared.
        assert!(m.win_pages_free < m.win_pages_total, "no checkpoint window left");
        if extra == 8 {
            assert!(m.cache.win_ckpt_evictions > 0, "a tight window pool evicts checkpoints");
        }
        if split > 0 {
            assert!(h.die_entries[0] > 0 && h.die_entries[1] > 0, "{:?}", h.die_entries);
        }
    }
}

fn overlap_pol(max_decoders: u32) -> SchedPolicy {
    SchedPolicy {
        overlap_max_decoders: max_decoders,
        ..pol()
    }
}

/// Staggered arrivals: driven by the plain loop (`lat` None) or the overlap-lane loop.
fn staggered(h: &mut Harness, lat: Option<u32>) {
    let mut lane = None;
    for round in 0..400u64 {
        if round % 25 == 0 && round < 200 {
            h.add(round + 1, toks(round, 300 + 3 * round as usize), 40);
        }
        match lat {
            None => {
                h.step();
            }
            Some(lat) => {
                h.overlap_step(&mut lane, lat);
            }
        }
    }
    match lat {
        None => h.run(),
        Some(lat) => {
            while h.s.has_work() {
                assert!(h.overlap_step(&mut lane, lat), "stalled with work");
            }
        }
    }
}

#[test]
fn overlap_off_plans_unchanged() {
    // Lane off (0) or with an empty decoder range (1): `schedule_prefill` never plans and the decode plans are those
    // of the plain loop.
    let mut base = Harness::new(cfg(256, 32, 0, 0), pol());
    staggered(&mut base, None);
    for max_decoders in [0, 1] {
        let mut h = Harness::new(cfg(256, 32, 0, 0), overlap_pol(max_decoders));
        staggered(&mut h, Some(1));
        assert_eq!(h.lane_plans, 0);
        assert_eq!(h.plans, base.plans);
        assert_eq!(h.drafts, base.drafts);
        assert_eq!(h.done.len(), 8);
        for (id, d) in &base.done {
            assert_eq!(h.done[id].output, d.output);
        }
    }
}

#[test]
fn overlap_prefill_runs_beside_decodes() {
    let mut h = Harness::new(cfg(256, 32, 0, 0), overlap_pol(4));
    h.add(1, toks(60, 300), 100);
    // No decoder yet: the prefill goes into a decode step.
    assert!(h.lane_launch().is_none());
    assert!(h.step());
    assert_eq!(h.plans[0].1, 300);
    assert_eq!(h.outputs[&1].len(), 1);

    h.add(2, toks(61, 400), 20);
    let plan = h.lane_launch().expect("prefill-only plan");
    assert_eq!(plan.seqs.len(), 1);
    assert_eq!(plan.seqs[0].req, 2);
    assert_eq!(plan.seqs[0].kind, WorkKind::Prefill { last: true });
    assert_eq!(plan.seqs[0].tokens.len(), 400);
    // One prefill-only plan at a time.
    assert!(h.s.schedule_prefill().is_none());
    // Request 1 keeps decoding in decode-only plans while the prefill is in flight.
    for i in 0..4 {
        let n = h.plans.len();
        assert!(h.step());
        assert_eq!(h.plans[n].0, 1);
        assert_eq!(h.plans[n].1, 0);
        assert!(h.outputs[&1].len() > 1 + i);
        assert!(!h.outputs.contains_key(&2));
    }
    h.lane_finish(&plan);
    assert_eq!(h.outputs[&2].len(), 1);
    // The new sequence decodes in the next decode plan.
    let n = h.plans.len();
    assert!(h.step());
    assert_eq!(h.plans[n], (2, 0, h.plans[n].2));
    h.run_overlap(2);
    assert_eq!(h.done[&1].output.len(), 100);
    assert_eq!(h.done[&2].output.len(), 20);
    assert_eq!(h.lane_plans, 1);
}

#[test]
fn overlap_abort_is_deferred_to_update_prefill() {
    let mut h = Harness::new(cfg(256, 32, 0, 0), overlap_pol(4));
    h.add(1, toks(62, 300), 50);
    assert!(h.step());
    h.add(2, toks(63, 400), 20);
    let plan = h.lane_launch().expect("prefill-only plan");
    assert!(h.s.abort(2));
    assert!(h.step());
    assert!(!h.done.contains_key(&2));
    assert_eq!(h.s.num_running(), 2);
    h.lane_finish(&plan);
    assert_eq!(h.done[&2].reason, FinishReason::Abort);
    assert!(h.done[&2].output.is_empty());
    assert_eq!(h.s.num_running(), 1);
    h.run_overlap(1);
    assert_eq!(h.done[&1].output.len(), 50);
}

#[test]
fn overlap_decode_growth_never_preempts_inflight_prefill() {
    // 12 pages: request 2's prompt takes 8 of them in the prefill-only plan; request 1's decode growth runs out
    // of pages while it is in flight and preempts itself, not the (younger) in-flight request.
    let p = SchedPolicy {
        max_prefill_tokens: 1024,
        ..overlap_pol(4)
    };
    let mut h = Harness::new(cfg(12, 8, 0, 0), p);
    h.add(1, toks(64, 200), 400);
    while h.outputs.get(&1).is_none_or(|o| o.len() < 30) {
        assert!(h.step());
    }
    h.add(2, toks(65, 1000), 20);
    let plan = h.lane_launch().expect("prefill-only plan");
    assert_eq!(plan.seqs[0].tokens.len(), 1000);
    // Decode-only plans until request 1 runs out of pages and preempts itself; then nothing decodes and the lane is
    // busy: no plan, no stall.
    let mut n = 0;
    while h.step() {
        n += 1;
        assert!(n < 1000, "no memory pressure");
    }
    assert_eq!(h.s.metrics().preemptions, 1);
    assert_eq!(h.s.num_running(), 1);
    assert_eq!(h.s.num_waiting(), 1);
    assert!(!h.step());
    h.lane_finish(&plan);
    assert_eq!(h.outputs[&2].len(), 1);
    h.run_overlap(1);
    assert_eq!(h.done[&1].output.len(), 400);
    assert_eq!(h.done[&2].output.len(), 20);
}

#[test]
fn overlap_lane_only_inside_decoder_range() {
    // No decoders: prefills go into decode steps (512-token budget: request 2's first chunk ends at a block).
    let mut h = Harness::new(cfg(256, 32, 0, 0), overlap_pol(2));
    h.add(1, toks(66, 300), 30);
    h.add(2, toks(67, 300), 30);
    assert!(h.lane_launch().is_none());
    assert!(h.step());
    assert_eq!(h.plans[0], (0, 428, 428));
    // One decoder (inside 1..2): the rest of request 2 goes to a prefill-only plan, the decode plan carries none.
    let plan = h.lane_launch().expect("prefill-only plan");
    assert_eq!(plan.seqs.len(), 1);
    assert_eq!((plan.seqs[0].req, plan.seqs[0].start_pos), (2, 128));
    assert!(h.step());
    assert_eq!(h.plans[1].1, 0);
    h.lane_finish(&plan);
    // Two decoders = `overlap_max_decoders`: mixed steps again.
    h.add(3, toks(68, 200), 30);
    assert!(h.lane_launch().is_none());
    let n = h.plans.len();
    assert!(h.step());
    assert_eq!(h.plans[n].0, 2);
    assert_eq!(h.plans[n].1, 200);
    h.run_overlap(1);
    assert_eq!(h.lane_plans, 1);
    assert_eq!(h.done.len(), 3);
}

#[test]
fn random_overlap_stress() {
    // Random multi-turn traffic through the overlap-lane loop with prefill latencies of 1-4 decode plans, on a small
    // pool with and without a host tier (preemptions, evictions, host loads in prefill-only plans). The mock runs a
    // prefill-only plan's forward and post_ops at `update_prefill`, after the decode plans that ran beside it.
    let (mut lanes, mut post_loads, mut preemptions) = (0, 0, 0);
    for (seed, host) in [(11u64, true), (12, false), (13, true)] {
        let c = cfg(72, 10, if host { 240 } else { 0 }, if host { 20 } else { 0 });
        let p = SchedPolicy {
            prefill_interval: 2,
            overlap_max_tokens: 384,
            ..overlap_pol(6)
        };
        let mut h = Harness::new(c, p);
        let sys = toks(seed, 700);
        let fresh = |k: u64| -> Vec<u32> {
            let mut v = sys.clone();
            v.extend(toks(seed * 1000 + k, 50 + (mix(k) % 400) as usize));
            v
        };
        let mut convs: Vec<Vec<u32>> = (0..10).map(&fresh).collect();
        let mut started = 10u64;
        let mut next_id = 1u64;
        let mut live: HashMap<ReqId, usize> = HashMap::new();
        let mut lane = None;
        for round in 0..3000u64 {
            for (ci, conv) in convs.iter().enumerate() {
                if live.values().any(|&c| c == ci) || !mix(seed ^ (round << 8) ^ ci as u64).is_multiple_of(5) {
                    continue;
                }
                let id = next_id;
                next_id += 1;
                live.insert(id, ci);
                h.add(id, conv.clone(), 1 + (mix(id) % 300) as u32);
            }
            h.overlap_step(&mut lane, 1 + (mix(seed ^ round) % 4) as u32);
            let finished: Vec<ReqId> = live.keys().copied().filter(|id| h.done.contains_key(id)).collect();
            for id in finished {
                let ci = live.remove(&id).unwrap();
                let d = &h.done[&id];
                let r = mix(id ^ seed);
                let conv = &mut convs[ci];
                match r % 3 {
                    0 => conv.extend_from_slice(&d.output),
                    1 => conv.extend(toks(r, d.output.len())),
                    _ => {
                        conv.pop();
                    }
                }
                conv.extend(toks(r >> 8, 20 + (r % 300) as usize));
                if conv.len() > 3500 {
                    started += 1;
                    *conv = fresh(started);
                }
            }
        }
        while h.s.has_work() {
            assert!(h.overlap_step(&mut lane, 2), "stalled with work");
        }
        let a = h.s.audit();
        assert!(a.idle && a.issues.is_empty(), "{a:#?}");
        assert_eq!(a.slots_free, a.slots_total);
        assert!(h.done.len() > 100, "{}", h.done.len());
        lanes += h.lane_plans;
        post_loads += h.lane_post_loads;
        preemptions += h.s.metrics().preemptions;
    }
    assert!(lanes > 100 && preemptions > 0, "{lanes} prefill-only plans, {preemptions} preemptions");
    assert!(post_loads > 0, "{post_loads} prefill-only plans with host loads in post_ops");
}
