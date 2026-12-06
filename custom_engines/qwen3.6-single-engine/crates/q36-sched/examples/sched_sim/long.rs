//! Long-run MLPerf replay: cold start, full dataset, all engines of a node, wall-clock buckets.
//!
//!     python crates/q36-sched/sim/export_mini.py --full <dataset.jsonl> <tokenizer-dir> <events_samples.csv> full.bin
//!     cargo run --release -p q36-sched --example sched_sim -- long full.bin <C> <minutes> <config,...>
//!
//! Client semantics (mlcommons/endpoints d3c57f2 `AgenticInferenceStrategy`): at t=0 the client starts C
//! conversations at turn 1 (cold start, no warm-up); a conversation issues its next turn when the previous one
//! completes plus the row's `delay_seconds`; a finished conversation's slot starts the next trajectory of a seeded
//! without-replacement order over the 613 conversations, re-shuffled each pass; pass p (0-based) carries repeat
//! salt p + 1. Output length = seeded choice of the reference run's `osl_obs` for the turn (EOS ignored); MTP k=4
//! with i.i.d. per-draft acceptance `ACCEPT` (Hecate C512 run: 2.78 accepted per verify). `SIM_TRAJ` > 0 bounds the
//! trajectory budget (`num_trajectories_to_issue`; default unbounded, i.e. a run longer than `<minutes>`).
//!
//! Routing (Dynamo frontend of the recipe and dynamo/q36_dynamo: `--router-mode round-robin` with session
//! affinity): each new conversation goes to the next of `SIM_ENGINES` (4) engines in rotation and stays there. The
//! engines are simulated together on one clock, so per-engine load drifts as it does on the node (an engine whose
//! conversations run longer holds more of them).
//!
//! Step time: `step_ms` (current main on VR200 at the Hecate memory clock; constants and calibration in the
//! README of runs/longrun-sim). Synchronous host copies in `pre_ops` add bytes / `C2C_GBPS`.
//!
//! Output per configuration: one row per `SIM_BUCKET_S` (300 s) bucket, per-GPU means over the engines and
//! requests attributed to the bucket of their issue time; a per-engine table and a loss table (lost hit tokens by
//! domain and by the idle gap before the turn) over [`SIM_SKIP_MIN` (10), end); and one summary row per
//! configuration over the same window. Configurations run in parallel threads (`SIM_THREADS`).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Mutex;

use q36_sched::*;

use crate::workload::*;

const PAGE: u64 = 128 * 11 * 1024;
const CKPT: u64 = 30 * (32 * 128 * 128 * 2 + 3 * 8192 * 2);
/// GDN working state + spec sub-slots + sampler row per resident sequence (engine memory plan: 36.9 MiB).
const SLOT: u64 = 38_692_454;
const GIB: f64 = (1u64 << 30) as f64;
const BLOCK: u32 = 128;

/// Engine on hecate0357 (main 78860d4, VR200 278.5 GiB, `--gpu-memory-utilization 0.92`, 160 running): KV pages and
/// checkpoints of the memory plan in the engine log; the cache pool for other slot counts / splits follows
/// `MemPlan::new` from these bytes.
const HECATE_KV_PAGES: u64 = 124_155;
const HECATE_CKPTS: u64 = 1_358;
const HECATE_SLOTS: u64 = 160;
/// Default host tier on Hecate: min(192, 0.5 x 1312 GiB MemAvailable / 4 GPUs) = 163 GiB.
const HECATE_HOST_GIB: f64 = 163.0;

/// Per-draft acceptance giving 2.78 accepted tokens per 4-draft verify (p + p^2 + p^3 + p^4).
const ACCEPT: f64 = 0.86;

// Step-time model (ms), current main 78860d4 at memory clock 3186 MHz (runs/profile2, w2u1g-lc-0144 decode-only step
// at 55.7 decoders, 12.06 ms; mixed-step prefill cost per token), bandwidth-bound terms scaled to the Hecate
// memory clock 4752 MHz.
const MEM_SCALE: f64 = 3186.0 / 4752.0;
/// Latency-bound per-step work: dense GEMMs at decode M, shared expert, routing, norms, MTP glue, sampling.
const STEP_FIXED: f64 = 1.43;
/// Weight reads per step: routed experts (target + MTP; every expert is touched above ~40 decoders) and lm_heads.
const STEP_WEIGHTS_BW: f64 = 3.62;
/// Per decoding sequence: GDN verify state read/write and per-row work.
const STEP_PER_DECODER: f64 = 0.028;
/// Decode attention, target (10 layers) + 4 MTP passes, per 1M context tokens of decoding sequences.
const STEP_DECODE_ATTN_BW: f64 = 1.41;
/// Mixed (prefill-carrying) step: fixed, per chunk, per prefill token, and attention per (token x context token).
const MIXED_FIXED: f64 = 0.7;
const MIXED_PER_CHUNK: f64 = 0.3;
const PREFILL_PER_TOKEN: f64 = 2.76e-3;
const PREFILL_ATTN: f64 = 2.39e-8;
/// Synchronous host<->device copies in `pre_ops` (eviction copies, loads of a plan without other work), GB/s.
const C2C_GBPS: f64 = 90.0;

fn step_ms(plan: &StepPlan) -> f64 {
    let mut ms = STEP_FIXED + MEM_SCALE * STEP_WEIGHTS_BW;
    let (mut dec_ctx, mut chunks, mut ptok, mut pattn) = (0.0, 0u32, 0.0, 0.0);
    for w in &plan.seqs {
        let len = w.tokens.len() as f64;
        match w.kind {
            WorkKind::Decode => {
                ms += STEP_PER_DECODER;
                dec_ctx += w.start_pos as f64 + len;
            }
            WorkKind::Prefill { .. } => {
                chunks += 1;
                ptok += len;
                pattn += len * (w.start_pos as f64 + len / 2.0);
            }
        }
    }
    ms += MEM_SCALE * STEP_DECODE_ATTN_BW * dec_ctx / 1e6;
    if chunks > 0 {
        ms += MIXED_FIXED + MIXED_PER_CHUNK * chunks as f64 + PREFILL_PER_TOKEN * ptok + PREFILL_ATTN * pattn;
    }
    let sync_bytes: u64 = plan
        .pre_ops
        .iter()
        .map(|op| match op {
            CacheOp::KvToHost { .. } | CacheOp::KvFromHost { .. } => PAGE,
            CacheOp::CkptToHost { .. } | CacheOp::CkptFromHost { .. } => CKPT,
            _ => 0,
        })
        .sum();
    ms + sync_bytes as f64 / (C2C_GBPS * 1e6)
}

/// One engine's configuration: memory plan inputs and scheduler policy.
#[derive(Clone)]
pub struct Cfg {
    pub name: String,
    pub slots: u64,
    pub ckpt_fraction: f64,
    pub host_gib: f64,
    pub host_ckpt_fraction: f64,
    pub pol: SchedPolicy,
}

impl Cfg {
    /// Hecate engine defaults (server flags all default).
    fn hecate(name: &str) -> Self {
        let max_step_tokens = 32768 - HECATE_SLOTS as u32;
        Cfg {
            name: name.into(),
            slots: HECATE_SLOTS,
            ckpt_fraction: 0.2,
            host_gib: HECATE_HOST_GIB,
            host_ckpt_fraction: 0.1,
            pol: SchedPolicy {
                max_prefill_tokens: max_step_tokens,
                ..SchedPolicy::default()
            },
        }
    }

    /// `MemPlan::new` over the Hecate cache pool (KV + checkpoints + slots).
    pub fn cache(&self) -> CacheConfig {
        let pool = HECATE_KV_PAGES * PAGE + HECATE_CKPTS * CKPT + HECATE_SLOTS * SLOT - self.slots * SLOT;
        let ckpts = ((pool as f64 * self.ckpt_fraction) as u64 / CKPT).max(self.slots);
        let kv = (pool - ckpts * CKPT) / PAGE;
        let host = (self.host_gib * GIB) as u64;
        let hck = (host as f64 * self.host_ckpt_fraction) as u64 / CKPT;
        let hkv = (host - hck * CKPT) / PAGE;
        let step_tokens = 32768 - self.slots as u32;
        CacheConfig {
            page_size: BLOCK,
            num_kv_pages: kv as u32,
            die_split_page: 0,
            num_slots: self.slots as u32,
            num_ckpts: ckpts as u32,
            num_host_kv_pages: hkv as u32,
            num_host_ckpts: hck as u32,
            num_spec: 4,
            max_step_tokens: step_tokens,
            max_seqs: self.slots as u32,
            kv_page_bytes: PAGE,
            ckpt_bytes: CKPT,
            image_scratch_pages: 0,
            num_win_pages: 0,
            win_die_split: 0,
        }
    }
}

/// Configuration from its name: `base` (Hecate defaults) or `+`-joined modifiers applied to it (general policy
/// knobs only):
/// `ck<f>` device checkpoint fraction, `h<GiB>` host tier, `hc<f>` host checkpoint fraction, `run<n>` resident
/// slots (`--max-running`), `sp<K>` prefill checkpoint spacing in K tokens, `dec<n>` decode checkpoint interval in
/// blocks, `wm<n>` admission watermark pages, `touch` touch-on-arrival, `idle` / `cost` KV eviction order.
pub fn config(name: &str) -> Cfg {
    let mut c = Cfg::hecate(name);
    for m in name.split('+').filter(|m| *m != "base") {
        let num = |p: &str| -> f64 {
            m[p.len()..]
                .parse()
                .unwrap_or_else(|_| panic!("bad modifier {m}"))
        };
        match m {
            "touch" => c.pol.touch_on_arrival = true,
            "idle" => c.pol.kv_evict_order = EvictOrder::IdleGap,
            "cost" => c.pol.kv_evict_order = EvictOrder::Cost,
            _ if m.starts_with("hc") => c.host_ckpt_fraction = num("hc"),
            _ if m.starts_with("ck") => c.ckpt_fraction = num("ck"),
            _ if m.starts_with("h") => c.host_gib = num("h"),
            _ if m.starts_with("run") => c.slots = num("run") as u64,
            _ if m.starts_with("sp") => c.pol.prefill_ckpt_min_spacing = (num("sp") * 1024.0) as u32,
            _ if m.starts_with("dec") => c.pol.decode_ckpt_interval_blocks = num("dec") as u32,
            _ if m.starts_with("wm") => c.pol.admission_watermark_pages = num("wm") as u32,
            _ => panic!("unknown modifier {m}"),
        }
    }
    c
}

/// The client's global trajectory order.
struct Stream {
    n_conv: usize,
    perms: Vec<Vec<usize>>,
    rng: Rng,
    started: usize,
    budget: usize,
}

impl Stream {
    /// Next (conversation, repeat salt index), or None when the trajectory budget is used up.
    fn next(&mut self) -> Option<(usize, usize)> {
        let g = self.started;
        if g >= self.budget {
            return None;
        }
        self.started += 1;
        let pass = g / self.n_conv;
        while self.perms.len() <= pass {
            let mut p: Vec<usize> = (0..self.n_conv).collect();
            for i in (1..p.len()).rev() {
                p.swap(i, self.rng.below(i + 1));
            }
            self.perms.push(p);
        }
        Some((self.perms[pass][g % self.n_conv], pass + 1))
    }
}

struct Req {
    slot: usize,
    eng: usize,
    issue: f64,
    isl: u32,
    reuse: u32,
    domain: u32,
    /// Seconds between the previous turn's completion and this issue (NaN for turn 1).
    gap: f64,
    first_token: bool,
}

/// One engine's statistics for one time bucket.
#[derive(Default, Clone)]
struct Bucket {
    reqs: u64,
    prompt: [u64; 2],
    hit: [u64; 2],
    reuse: u64,
    lost: u64,
    ttft: Vec<f64>,
    steps: u64,
    decoders: u64,
    out_tokens: u64,
    // Per-step sums.
    seq_pages: f64,
    cached_pages: f64,
    free_pages: f64,
    ckpts: f64,
    host_kv: f64,
    host_ck: f64,
    running: f64,
    waiting: f64,
    live_tokens: f64,
    convs: f64,
    coding: f64,
    m0: Option<SchedMetrics>,
    m1: Option<SchedMetrics>,
}

impl Bucket {
    fn per_step(&self, x: f64) -> f64 {
        x / self.steps.max(1) as f64
    }
    fn diff(&self, f: fn(&SchedMetrics) -> u64) -> f64 {
        (f(self.m1.as_ref().unwrap()) - f(self.m0.as_ref().unwrap())) as f64
    }
}

const GAP_EDGES: [f64; 5] = [1.0, 5.0, 20.0, 60.0, f64::INFINITY];
const GAP_NAMES: [&str; 5] = ["< 1 s", "1-5 s", "5-20 s", "20-60 s", "> 60 s"];

#[derive(Default, Clone, Copy)]
struct Loss {
    reqs: u64,
    prompt: u64,
    reuse: u64,
    lost: u64,
}

/// How the frontend places a new conversation (later turns follow session affinity).
#[derive(Clone, Copy, PartialEq)]
enum Route {
    /// Next engine in rotation (the recipe's `--router-mode round-robin`).
    RoundRobin,
    /// Engine with the fewest requests in flight (running + waiting), rotation among ties (`least-loaded`).
    LeastRequests,
    /// Engine with the fewest prompt tokens in flight, rotation among ties (the vLLM VR C1024 recipe: `kv` router with
    /// overlap credit 0, no KV events).
    LeastTokens,
}

struct Opts {
    c: usize,
    seconds: f64,
    seed: u64,
    engines: usize,
    route: Route,
    traj: usize,
    bucket_s: f64,
    skip_s: f64,
}

struct Eng {
    s: Scheduler,
    /// Start time of the engine's next step (or its last idle time).
    clock: f64,
    b: Vec<Bucket>,
    cur: usize,
    /// Conversations pinned here, of them coding, and the summed length of their current prompts.
    convs: u32,
    coding: u32,
    live: u64,
    /// Prompt tokens of requests in flight (issued, not finished).
    inflight_tokens: u64,
}

impl Eng {
    /// Closes buckets up to `bi` (exclusive) with metric snapshots.
    fn advance(&mut self, bi: usize) {
        while self.cur < bi {
            let m = self.s.metrics();
            self.b[self.cur].m1 = Some(m.clone());
            self.cur += 1;
            self.b[self.cur].m0 = Some(m);
        }
    }
}

struct Slot {
    inst: Inst,
    eng: usize,
}

struct Out {
    table: String,
    summary: String,
}

fn run(w: &Workload, o: &Opts, cfg: &Cfg) -> Out {
    let cc = cfg.cache();
    let nb = (o.seconds / o.bucket_s).ceil() as usize;
    let mut engs: Vec<Eng> = (0..o.engines)
        .map(|_| {
            let s = Scheduler::new(cc.clone(), cfg.pol.clone());
            let mut b = vec![Bucket::default(); nb];
            b[0].m0 = Some(s.metrics());
            Eng {
                s,
                clock: 0.0,
                b,
                cur: 0,
                convs: 0,
                coding: 0,
                live: 0,
                inflight_tokens: 0,
            }
        })
        .collect();
    let bucket_of = |t: f64| ((t / o.bucket_s) as usize).min(nb - 1);
    let mut rng = Rng(o.seed);
    let mut out_rng = Rng(o.seed ^ 0xabcdef);
    let mut stream = Stream {
        n_conv: w.convs.len(),
        perms: Vec::new(),
        rng: Rng(o.seed ^ 0x5eed),
        started: 0,
        budget: if o.traj > 0 { o.traj } else { usize::MAX },
    };
    let mut rr = 0usize;
    // Pending issues: (time bits, slot); a slot has at most one. `pend[slot]` = (reuse, gap).
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    let mut pend: Vec<(u32, f64)> = vec![(0, f64::NAN); o.c];
    let mut slots: Vec<Option<Slot>> = Vec::with_capacity(o.c);
    // Starts the next trajectory on `slot` at time `t` (engine chosen by `o.route`), queueing its first turn.
    let mut start = |slot: usize,
                     t: f64,
                     engs: &mut Vec<Eng>,
                     heap: &mut BinaryHeap<Reverse<(u64, usize)>>,
                     pend: &mut Vec<(u32, f64)>|
     -> Option<Slot> {
        let (conv, repeat) = stream.next()?;
        assert!(repeat < w.salts.len(), "more dataset passes than repeat salts");
        let ne = engs.len();
        let eng = match o.route {
            Route::RoundRobin => rr % ne,
            Route::LeastRequests => (0..ne)
                .map(|k| (rr + k) % ne)
                .min_by_key(|&k| engs[k].s.num_running() + engs[k].s.num_waiting())
                .unwrap(),
            Route::LeastTokens => (0..ne)
                .map(|k| (rr + k) % ne)
                .min_by_key(|&k| engs[k].inflight_tokens)
                .unwrap(),
        };
        rr += 1;
        let mut inst = Inst {
            conv,
            repeat,
            turn: 0,
            prompt: Vec::new(),
        };
        inst.build(w);
        let e = &mut engs[eng];
        e.convs += 1;
        e.coding += u32::from(w.convs[conv].domain == 0);
        e.live += inst.prompt.len() as u64;
        let due = t + w.convs[conv].turns[0].delay as f64;
        heap.push(Reverse((due.to_bits(), slot)));
        pend[slot] = (0, f64::NAN);
        Some(Slot { inst, eng })
    };
    for i in 0..o.c {
        let s = start(i, 0.0, &mut engs, &mut heap, &mut pend);
        slots.push(s);
    }
    let mut loss = [[Loss::default(); 5]; 2];
    let mut reqs: HashMap<ReqId, Req> = HashMap::new();
    let mut next_id: ReqId = 1;
    let wall = std::time::Instant::now();
    loop {
        let tp = heap.peek().map_or(f64::INFINITY, |r| f64::from_bits(r.0 .0));
        let (te, ei) = engs
            .iter()
            .enumerate()
            .filter(|(_, e)| e.s.has_work())
            .map(|(i, e)| (e.clock, i))
            .fold((f64::INFINITY, usize::MAX), |a, b| if b.0 < a.0 { b } else { a });
        if tp.min(te) >= o.seconds {
            break;
        }
        if tp <= te {
            let Reverse((_, slot)) = heap.pop().unwrap();
            let sl = slots[slot].as_ref().expect("active slot");
            let (reuse, gap) = pend[slot];
            let osl_obs = &w.convs[sl.inst.conv].turns[sl.inst.turn].osl;
            let osl = osl_obs[rng.below(osl_obs.len())].max(1);
            let e = &mut engs[sl.eng];
            if !e.s.has_work() {
                e.clock = e.clock.max(tp);
            }
            e.inflight_tokens += sl.inst.prompt.len() as u64;
            let id = next_id;
            next_id += 1;
            e.s.add_request(Request {
                id,
                prompt: sl.inst.prompt.clone(),
                max_tokens: osl,
                sampling: SamplingParams::default(),
                stop_token_ids: vec![],
                ignore_eos: true,
                block_hashes: vec![],
            });
            reqs.insert(
                id,
                Req {
                    slot,
                    eng: sl.eng,
                    issue: tp,
                    isl: sl.inst.prompt.len() as u32,
                    reuse,
                    domain: w.convs[sl.inst.conv].domain,
                    gap,
                    first_token: false,
                },
            );
            continue;
        }
        let e = &mut engs[ei];
        let bi = bucket_of(e.clock);
        e.advance(bi);
        let Some(plan) = e.s.schedule() else {
            // Nothing runnable before the next arrival.
            e.clock = tp;
            continue;
        };
        let res = StepResult {
            seqs: plan
                .seqs
                .iter()
                .map(|wk| {
                    if matches!(wk.kind, WorkKind::Prefill { last: false }) {
                        return SeqResult::default();
                    }
                    let mut acc = 0;
                    if wk.kind == WorkKind::Decode {
                        while acc < 4 && out_rng.f64() < ACCEPT {
                            acc += 1;
                        }
                    }
                    SeqResult {
                        tokens: (0..=acc)
                            .map(|_| (out_rng.next() % 248_000) as u32)
                            .collect(),
                        drafts: vec![0; 4],
                    }
                })
                .collect(),
        };
        let dt = step_ms(&plan) / 1000.0;
        {
            let m = e.s.metrics();
            let bk = &mut e.b[bi];
            bk.steps += 1;
            bk.decoders += plan.seqs.iter().filter(|w| w.kind == WorkKind::Decode).count() as u64;
            let free = m.kv_pages_free as f64;
            let cached = m.kv_pages_cached as f64;
            bk.free_pages += free;
            bk.cached_pages += cached;
            bk.seq_pages += cc.num_kv_pages as f64 - free - cached;
            bk.ckpts += m.ckpts_used as f64;
            bk.host_kv += m.host_kv_pages_used as f64;
            bk.host_ck += m.host_ckpts_used as f64;
            bk.running += m.running as f64;
            bk.waiting += m.waiting as f64;
            bk.live_tokens += e.live as f64;
            bk.convs += e.convs as f64;
            bk.coding += e.coding as f64;
        }
        e.clock += dt;
        let now = e.clock;
        for ev in e.s.update(&plan, &res) {
            let (id, ntok, fin) = match &ev {
                Event::Tokens { id, tokens } => (*id, tokens.len(), None),
                Event::Finished {
                    id,
                    tokens,
                    cached_tokens,
                    ..
                } => (*id, tokens.len(), Some(*cached_tokens)),
            };
            engs[ei].b[bi].out_tokens += ntok as u64;
            let r = reqs.get_mut(&id).unwrap();
            if !r.first_token {
                r.first_token = true;
                let ib = bucket_of(r.issue);
                engs[ei].b[ib].ttft.push(now - r.issue);
            }
            let Some(hit) = fin else { continue };
            let r = reqs.remove(&id).unwrap();
            engs[r.eng].inflight_tokens -= r.isl as u64;
            let ideal = r.reuse.min(r.isl - 1) / BLOCK * BLOCK;
            let lost = ideal.saturating_sub(hit) as u64;
            let d = r.domain as usize;
            let rb = &mut engs[r.eng].b[bucket_of(r.issue)];
            rb.reqs += 1;
            rb.prompt[d] += r.isl as u64;
            rb.hit[d] += hit as u64;
            rb.reuse += r.reuse as u64;
            rb.lost += lost;
            if r.issue >= o.skip_s && r.gap.is_finite() {
                let g = GAP_EDGES.iter().position(|&x| r.gap < x).unwrap();
                let l = &mut loss[d][g];
                l.reqs += 1;
                l.prompt += r.isl as u64;
                l.reuse += r.reuse as u64;
                l.lost += lost;
            }
            // Next turn of this conversation, or the slot's next trajectory.
            let slot = r.slot;
            let sl = slots[slot].as_mut().unwrap();
            let old_len = sl.inst.prompt.len() as u64;
            sl.inst.turn += 1;
            let c = &w.convs[sl.inst.conv];
            if sl.inst.turn < c.turns.len() {
                let reuse = sl.inst.build(w);
                let delay = c.turns[sl.inst.turn].delay as f64;
                let e = &mut engs[sl.eng];
                e.live = e.live - old_len + sl.inst.prompt.len() as u64;
                heap.push(Reverse(((now + delay).to_bits(), slot)));
                pend[slot] = (reuse, delay);
            } else {
                let e = &mut engs[sl.eng];
                e.convs -= 1;
                e.coding -= u32::from(c.domain == 0);
                e.live -= old_len;
                slots[slot] = start(slot, now, &mut engs, &mut heap, &mut pend);
            }
        }
    }
    let last = bucket_of(o.seconds - 1e-9);
    let mut audit = 0;
    for e in &mut engs {
        e.advance(last);
        e.b[last].m1 = Some(e.s.metrics());
        audit += e.s.audit().issues.len();
    }
    format_run(cfg, &cc, o, &engs, last + 1, &loss, wall.elapsed().as_secs_f64(), audit)
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p) as usize] * 1000.0
}

/// Per-GPU view of buckets `range` of every engine.
struct Agg {
    reqs: u64,
    prompt: [u64; 2],
    hit: [u64; 2],
    reuse: u64,
    lost: u64,
    ttft: Vec<f64>,
    out_tokens: u64,
    steps: u64,
    // Means over engines of per-step means.
    decoders: f64,
    seq_pages: f64,
    cached_pages: f64,
    free_pages: f64,
    ckpts: f64,
    host_kv: f64,
    host_ck: f64,
    running: f64,
    waiting: f64,
    live_tokens: f64,
    convs: f64,
    coding: f64,
    convs_min: f64,
    convs_max: f64,
    // Sums over engines of metric differences.
    computed: f64,
    d2h: f64,
    h2d: f64,
    kv_copies: f64,
    ck_copies: f64,
    preempt: f64,
}

fn agg<'a>(bs: impl Iterator<Item = &'a [Bucket]>) -> Agg {
    let mut a = Agg {
        reqs: 0,
        prompt: [0; 2],
        hit: [0; 2],
        reuse: 0,
        lost: 0,
        ttft: Vec::new(),
        out_tokens: 0,
        steps: 0,
        decoders: 0.0,
        seq_pages: 0.0,
        cached_pages: 0.0,
        free_pages: 0.0,
        ckpts: 0.0,
        host_kv: 0.0,
        host_ck: 0.0,
        running: 0.0,
        waiting: 0.0,
        live_tokens: 0.0,
        convs: 0.0,
        coding: 0.0,
        convs_min: f64::INFINITY,
        convs_max: 0.0,
        computed: 0.0,
        d2h: 0.0,
        h2d: 0.0,
        kv_copies: 0.0,
        ck_copies: 0.0,
        preempt: 0.0,
    };
    let mut ne = 0.0;
    for eb in bs {
        ne += 1.0;
        let mut e = Bucket::default();
        for b in eb {
            a.reqs += b.reqs;
            for d in 0..2 {
                a.prompt[d] += b.prompt[d];
                a.hit[d] += b.hit[d];
            }
            a.reuse += b.reuse;
            a.lost += b.lost;
            a.ttft.extend_from_slice(&b.ttft);
            a.out_tokens += b.out_tokens;
            e.steps += b.steps;
            e.decoders += b.decoders;
            e.seq_pages += b.seq_pages;
            e.cached_pages += b.cached_pages;
            e.free_pages += b.free_pages;
            e.ckpts += b.ckpts;
            e.host_kv += b.host_kv;
            e.host_ck += b.host_ck;
            e.running += b.running;
            e.waiting += b.waiting;
            e.live_tokens += b.live_tokens;
            e.convs += b.convs;
            e.coding += b.coding;
            a.computed += b.diff(|m| m.computed_prefill_tokens);
            a.d2h += b.diff(|m| m.offload_bytes_d2h());
            a.h2d += b.diff(|m| m.offload_bytes_h2d());
            a.kv_copies += b.diff(|m| m.cache.kv_evict_copies);
            a.ck_copies += b.diff(|m| m.cache.ckpt_evict_copies);
            a.preempt += b.diff(|m| m.preemptions);
        }
        a.steps += e.steps;
        a.decoders += e.per_step(e.decoders as f64);
        a.seq_pages += e.per_step(e.seq_pages);
        a.cached_pages += e.per_step(e.cached_pages);
        a.free_pages += e.per_step(e.free_pages);
        a.ckpts += e.per_step(e.ckpts);
        a.host_kv += e.per_step(e.host_kv);
        a.host_ck += e.per_step(e.host_ck);
        a.running += e.per_step(e.running);
        a.waiting += e.per_step(e.waiting);
        a.live_tokens += e.per_step(e.live_tokens);
        let c = e.per_step(e.convs);
        a.convs += c;
        a.convs_min = a.convs_min.min(c);
        a.convs_max = a.convs_max.max(c);
        a.coding += e.per_step(e.coding);
    }
    for x in [
        &mut a.decoders,
        &mut a.seq_pages,
        &mut a.cached_pages,
        &mut a.free_pages,
        &mut a.ckpts,
        &mut a.host_kv,
        &mut a.host_ck,
        &mut a.running,
        &mut a.waiting,
        &mut a.live_tokens,
        &mut a.convs,
        &mut a.coding,
    ] {
        *x /= ne;
    }
    a
}

impl Agg {
    fn hit_pct(&self) -> f64 {
        100.0 * (self.hit[0] + self.hit[1]) as f64 / (self.prompt[0] + self.prompt[1]).max(1) as f64
    }
    fn prompt(&self) -> f64 {
        (self.prompt[0] + self.prompt[1]).max(1) as f64
    }
    fn dom_hit(&self, d: usize) -> f64 {
        100.0 * self.hit[d] as f64 / self.prompt[d].max(1) as f64
    }
}

#[allow(clippy::too_many_arguments)]
fn format_run(
    cfg: &Cfg,
    cc: &CacheConfig,
    o: &Opts,
    engs: &[Eng],
    nb: usize,
    loss: &[[Loss; 5]; 2],
    wall_s: f64,
    audit: usize,
) -> Out {
    let gib = |n: f64, bytes: u64| n * bytes as f64 / GIB;
    let ne = engs.len() as f64;
    let mut t = format!(
        "#### {} (C={}, {} engines; per engine: device KV {} pages = {:.1} GiB, {} ckpts = {:.1} GiB, {} slots, host {:.0} GiB = {} KV pages + {} ckpts)\n\n",
        cfg.name,
        o.c,
        engs.len(),
        cc.num_kv_pages,
        gib(cc.num_kv_pages as f64, PAGE),
        cc.num_ckpts,
        gib(cc.num_ckpts as f64, CKPT),
        cc.num_slots,
        cfg.host_gib,
        cc.num_host_kv_pages,
        cc.num_host_ckpts
    );
    t += "Per GPU (mean over engines; requests by issue time):\n\n";
    t += "| min | reqs | hit % | ideal % | lost % | coding / workflow hit % | prompt Ktok/s | prefill computed Ktok/s | out tok/s | steps/s | decoders/step | running / waiting | TTFT p50 / p99 ms | KV seq / cached / free GiB | ckpt GiB | host KV / ckpt GiB | D2H / H2D GB/s | evict copies KV / ckpt per step | preempt | live Mtok | convs (min-max engine) | coding convs |\n";
    t += "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---|---|---:|---:|---|---:|\n";
    for i in 0..nb {
        let span = o.bucket_s.min(o.seconds - i as f64 * o.bucket_s);
        let mut a = agg(engs.iter().map(|e| &e.b[i..=i]));
        let st = a.steps.max(1) as f64;
        t += &format!(
            "| {:.0}-{:.0} | {} | {:.2} | {:.2} | {:.2} | {:.2} / {:.2} | {:.0} | {:.1} | {:.0} | {:.1} | {:.1} | {:.0} / {:.1} | {:.0} / {:.0} | {:.0} / {:.0} / {:.0} | {:.1} | {:.0} / {:.1} | {:.2} / {:.2} | {:.2} / {:.3} | {} | {:.1} | {:.0} ({:.0}-{:.0}) | {:.0} |\n",
            i as f64 * o.bucket_s / 60.0,
            (i as f64 * o.bucket_s + span) / 60.0,
            a.reqs,
            a.hit_pct(),
            100.0 * a.reuse as f64 / a.prompt(),
            100.0 * a.lost as f64 / a.prompt(),
            a.dom_hit(0),
            a.dom_hit(1),
            a.prompt() / span / 1e3 / ne,
            a.computed / span / 1e3 / ne,
            a.out_tokens as f64 / span / ne,
            st / span / ne,
            a.decoders,
            a.running,
            a.waiting,
            pct(&mut a.ttft, 0.5),
            pct(&mut a.ttft, 0.99),
            gib(a.seq_pages, PAGE),
            gib(a.cached_pages, PAGE),
            gib(a.free_pages, PAGE),
            gib(a.ckpts, CKPT),
            gib(a.host_kv, PAGE),
            gib(a.host_ck, CKPT),
            a.d2h / span / 1e9 / ne,
            a.h2d / span / 1e9 / ne,
            a.kv_copies / st,
            a.ck_copies / st,
            a.preempt,
            a.live_tokens / 1e6,
            a.convs,
            a.convs_min,
            a.convs_max,
            a.coding,
        );
    }
    t += "\nPer engine (engine 0 / 1 / 2 / ...):\n\n";
    t += "| min | in flight (running + waiting) | waiting | convs | hit % | out tok/s | H2D GB/s |\n|---|---|---|---|---|---|---|\n";
    for i in 0..nb {
        let span = o.bucket_s.min(o.seconds - i as f64 * o.bucket_s);
        let col = |f: &dyn Fn(&Bucket) -> String| engs.iter().map(|e| f(&e.b[i])).collect::<Vec<_>>().join(" / ");
        t += &format!(
            "| {:.0}-{:.0} | {} | {} | {} | {} | {} | {} |\n",
            i as f64 * o.bucket_s / 60.0,
            (i as f64 * o.bucket_s + span) / 60.0,
            col(&|b| format!("{:.0}", b.per_step(b.running + b.waiting))),
            col(&|b| format!("{:.1}", b.per_step(b.waiting))),
            col(&|b| format!("{:.0}", b.per_step(b.convs))),
            col(&|b| format!("{:.2}", 100.0 * (b.hit[0] + b.hit[1]) as f64 / (b.prompt[0] + b.prompt[1]).max(1) as f64)),
            col(&|b| format!("{:.0}", b.out_tokens as f64 / span)),
            col(&|b| format!("{:.1}", b.diff(|m| m.offload_bytes_h2d()) / span / 1e9)),
        );
    }
    let first = ((o.skip_s / o.bucket_s).ceil() as usize).min(nb);
    let span = o.seconds - first as f64 * o.bucket_s;
    t += &format!("\nPer engine over [{:.0} min, end):\n\n", o.skip_s / 60.0);
    t += "| engine | convs | coding convs | live Mtok | hit % | lost % | out tok/s | decoders/step | waiting | TTFT p50 / p99 ms | host KV GiB | H2D GB/s | preempt |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|\n";
    for (i, e) in engs.iter().enumerate() {
        if first >= nb {
            break;
        }
        let mut a = agg(std::iter::once(&e.b[first..nb]));
        t += &format!(
            "| {i} | {:.0} | {:.0} | {:.1} | {:.2} | {:.3} | {:.0} | {:.1} | {:.1} | {:.0} / {:.0} | {:.0} | {:.2} | {} |\n",
            a.convs,
            a.coding,
            a.live_tokens / 1e6,
            a.hit_pct(),
            100.0 * a.lost as f64 / a.prompt(),
            a.out_tokens as f64 / span,
            a.decoders,
            a.waiting,
            pct(&mut a.ttft, 0.5),
            pct(&mut a.ttft, 0.99),
            gib(a.host_kv, PAGE),
            a.h2d / span / 1e9,
            a.preempt
        );
    }
    t += "\nLost hit tokens by domain and idle gap before the turn (requests issued after the skip window):\n\n";
    t += "| domain | gap | reqs | prompt Mtok | intra reuse % | lost % of prompt | share of all lost |\n|---|---|---:|---:|---:|---:|---:|\n";
    let lost_all: u64 = loss.iter().flatten().map(|l| l.lost).sum::<u64>().max(1);
    for (d, name) in ["coding", "workflow"].iter().enumerate() {
        for (g, gname) in GAP_NAMES.iter().enumerate() {
            let l = loss[d][g];
            if l.reqs == 0 {
                continue;
            }
            t += &format!(
                "| {name} | {gname} | {} | {:.1} | {:.2} | {:.3} | {:.1}% |\n",
                l.reqs,
                l.prompt as f64 / 1e6,
                100.0 * l.reuse as f64 / l.prompt.max(1) as f64,
                100.0 * l.lost as f64 / l.prompt.max(1) as f64,
                100.0 * l.lost as f64 / lost_all as f64
            );
        }
    }
    t += &format!("\n<!-- sim wall {wall_s:.0}s, audit issues {audit} -->\n");
    let summary = if first < nb {
        let mut a = agg(engs.iter().map(|e| &e.b[first..nb]));
        let hits: Vec<f64> = (first..nb)
            .map(|i| agg(engs.iter().map(|e| &e.b[i..=i])))
            .filter(|a| a.reqs > 0)
            .map(|a| a.hit_pct())
            .collect();
        let min_hit = hits.iter().copied().fold(f64::INFINITY, f64::min);
        let st = a.steps.max(1) as f64;
        format!(
            "| {} | {} | {:.2} | {:.3} | {:.2} / {:.2} | {:.2} | {:.2} / {:.2} | {:.1} | {:.0} | {:.0} / {:.0} | {:.1} | {:.1} | {:.2} / {:.2} | {:.2} / {:.3} | {} | {:.1} | {:.0} ({:.0}-{:.0}) |",
            cfg.name,
            o.c,
            a.hit_pct(),
            100.0 * a.lost as f64 / a.prompt(),
            a.dom_hit(0),
            a.dom_hit(1),
            min_hit,
            hits.first().copied().unwrap_or(f64::NAN),
            hits.last().copied().unwrap_or(f64::NAN),
            a.computed / span / 1e3 / ne,
            a.out_tokens as f64 / span / ne,
            pct(&mut a.ttft, 0.5),
            pct(&mut a.ttft, 0.99),
            a.decoders,
            a.waiting,
            a.d2h / span / 1e9 / ne,
            a.h2d / span / 1e9 / ne,
            a.kv_copies / st,
            a.ck_copies / st,
            a.preempt,
            a.live_tokens / 1e6,
            a.convs,
            a.convs_min,
            a.convs_max,
        )
    } else {
        format!("| {} | {} | (run shorter than the skip window) |", cfg.name, o.c)
    };
    Out { table: t, summary }
}

pub fn main(args: &[String]) {
    let usage = "usage: sched_sim long <full.bin> <C> <minutes> <config,...> (see `config`)";
    let path = args.first().expect(usage);
    let c: usize = args.get(1).expect(usage).parse().expect("C");
    let minutes: f64 = args.get(2).expect(usage).parse().expect("minutes");
    let filter = args.get(3).expect(usage);
    let env = |k: &str, d: f64| std::env::var(k).map_or(d, |v| v.parse().expect(k));
    let o = Opts {
        c,
        seconds: minutes * 60.0,
        seed: env("SIM_SEED", 20261025.0) as u64,
        engines: env("SIM_ENGINES", 4.0) as usize,
        route: match std::env::var("SIM_ROUTE").as_deref() {
            Err(_) | Ok("rr") => Route::RoundRobin,
            Ok("least") => Route::LeastRequests,
            Ok("tokens") => Route::LeastTokens,
            Ok(r) => panic!("SIM_ROUTE {r}: rr | least | tokens"),
        },
        traj: env("SIM_TRAJ", 0.0) as usize,
        bucket_s: env("SIM_BUCKET_S", 300.0),
        skip_s: env("SIM_SKIP_MIN", 10.0) * 60.0,
    };
    let cfgs: Vec<Cfg> = filter.split(',').map(config).collect();
    let w = load(path);
    let threads = env("SIM_THREADS", 12.0) as usize;
    let next = Mutex::new(0usize);
    let results: Mutex<Vec<Option<Out>>> = Mutex::new((0..cfgs.len()).map(|_| None).collect());
    std::thread::scope(|sc| {
        for _ in 0..threads.min(cfgs.len()) {
            sc.spawn(|| loop {
                let i = {
                    let mut g = next.lock().unwrap();
                    let i = *g;
                    *g += 1;
                    i
                };
                let Some(cfg) = cfgs.get(i) else { break };
                let out = run(&w, &o, cfg);
                eprintln!("{}", out.summary);
                results.lock().unwrap()[i] = Some(out);
            });
        }
    });
    println!(
        "C={c} ({} engines, {} routing of new conversations), {minutes} min, seed {}, trajectory budget {}, buckets {} s, summary over [{} min, end)\n",
        o.engines,
        match o.route {
            Route::RoundRobin => "round-robin",
            Route::LeastRequests => "least-requests",
            Route::LeastTokens => "least-tokens",
        },
        o.seed,
        if o.traj > 0 { o.traj.to_string() } else { "unbounded".into() },
        o.bucket_s,
        o.skip_s / 60.0
    );
    let results = results.into_inner().unwrap();
    println!("{SUMMARY_HEADER}");
    for r in results.iter().flatten() {
        println!("{}", r.summary);
    }
    println!();
    for r in results.iter().flatten() {
        println!("{}", r.table);
    }
}

/// Columns of the per-configuration summary row (per-GPU means over the window).
pub const SUMMARY_HEADER: &str = "| config | C | hit % | lost % | coding / workflow hit % | min bucket hit % | first / last bucket hit % | prefill computed Ktok/s | out tok/s | TTFT p50 / p99 ms | decoders/step | waiting | D2H / H2D GB/s | evict copies KV / ckpt per step | preempt | live Mtok | convs (min-max engine) |\n|---|---:|---:|---:|---|---:|---|---:|---:|---|---:|---:|---|---|---:|---:|---|";
