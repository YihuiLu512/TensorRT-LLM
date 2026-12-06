//! CPU simulator: replays the agentic workload's token streams through the real `Scheduler` with a synthetic
//! executor (no GPU) and reports prefix-hit ratio, checkpoint memory and offload traffic per memory budget.
//!
//!     python crates/q36-sched/sim/export_mini.py <mini-dir> mini.bin
//!     cargo run --release -p q36-sched --example sched_sim -- mini.bin [N=128] [measure_s=180] [filter]
//!
//! Workload semantics follow the mini README: closed loop over N slots, prompt = previous prompt[:reuse] +
//! delta (teacher-forced history, the engine's output is discarded), `delay_s` after the previous turn
//! completes, fixed output mode (osl = seeded choice of `osl_obs`), warm start at a turn sampled ∝ `slot_s`,
//! then settle 60 s and measure. Step time is synthetic (see `step_ms`), so latencies/throughput are only
//! comparable between configurations of this simulator.
//!
//! `sched_sim long ...` is the cold-start, full-length MLPerf replay of one engine (see `long.rs`).

mod long;
mod workload;

use std::collections::HashMap;

use q36_sched::*;
use workload::*;

#[derive(Clone)]
struct Budget {
    name: String,
    kv_gib: f64,
    ckpt_gib: f64,
    host_kv_gib: f64,
    host_ckpt_gib: f64,
    pol: SchedPolicy,
    /// Exact engine configuration (overrides the GiB sizes).
    exact: Option<CacheConfig>,
    /// Step time from `engine_step_ms` (fitted to the engine) and draft acceptance 0.8 instead of the synthetic
    /// model (prefill policy rows `pol-*`).
    engine_model: bool,
}

const KV_PAGE_BYTES: u64 = 128 * 11 * 1024; // 10 attention layers + MTP layer, FP8 K+V, 2 kv heads x 256
const CKPT_BYTES: u64 = 30 * (32 * 128 * 128 * 2 + 3 * 8192 * 2); // 30 GDN layers: BF16 SSM + 3-token conv window
// RubiKV (q36-engine --kv-format rubikv, --mtp-kv nvfp4): 86,016 B compressed target pages + the 73,728 B MTP page;
// checkpoints + the window snapshots (10 layers x (8 FP8 pages + sinks)); slots + the window rings (10 layers x (10
// FP8 pages + sinks)); a 4,096-page image scratch per step (prefill chunks' FP8 images).
const RK_PAGE_BYTES: u64 = 10 * 86_016 + 73_728;
const RK_CKPT_BYTES: u64 = CKPT_BYTES + 10 * (8 * 131_072 + 16_384);
const RK_SLOT_EXTRA: u64 = 10 * (10 * 131_072 + 16_384);
const RK_SCRATCH_PAGES: u32 = 4096;

/// Synthetic step time: base + per decode-verify token + per prefill token + attention reads over context.
fn step_ms(plan: &StepPlan) -> f64 {
    let mut ms = 2.5;
    for w in &plan.seqs {
        let ctx = (w.start_pos as f64 + w.tokens.len() as f64) / 1e6;
        match w.kind {
            WorkKind::Decode => ms += 0.022 * w.tokens.len() as f64 + 0.6 * ctx,
            WorkKind::Prefill { .. } => {
                ms += 0.012 * w.tokens.len() as f64 + 0.15 * ctx * w.tokens.len() as f64 / 128.0
            }
        }
    }
    ms
}

/// Step period of q36-engine at N=128 on w2u1g-lc-0130 (runs/sched-policy, least squares over the measure-window
/// step trace of the interval-1 run, R² 0.94): 6.51 ms + 0.092 ms per decoding sequence, plus for a step that
/// carries P prefill tokens 0.75 ms + 3.45 ms * P/1K + 2.48 ms * sqrt(P/1K) (concave: larger prefill batches cost
/// less per token).
fn engine_step_ms(plan: &StepPlan) -> f64 {
    let dec = plan
        .seqs
        .iter()
        .filter(|w| w.kind == WorkKind::Decode)
        .count() as f64;
    let p = (plan.num_tokens() as f64 - 5.0 * dec) / 1000.0;
    let mut ms = 6.51 + 0.092 * dec;
    if p > 0.0 {
        ms += 0.75 + 3.45 * p + 2.48 * p.sqrt();
    }
    ms
}

struct Req {
    slot: usize,
    issue: f64,
    isl: u32,
    reuse: u32,
    first_token: Option<f64>,
}

#[derive(Default)]
struct Window {
    reqs: u64,
    prompt: u64,
    hit: u64,
    reuse: u64,
    out_tokens: u64,
    ttft: Vec<f64>,
    ckpt_used_sum: f64,
    ckpt_used_max: u32,
    host_kv_max: u32,
    host_ck_max: u32,
    steps: u64,
    decodes: u64,
    /// Host time of `schedule()` / `update()` over the window's steps (seconds).
    sched_s: f64,
    update_s: f64,
}

fn run(w: &Workload, n: usize, warm_seed: u64, measure_s: f64, b: &Budget) -> String {
    let gib = (1u64 << 30) as f64;
    let cfg = b.exact.clone().unwrap_or(CacheConfig {
        page_size: 128,
        num_kv_pages: (b.kv_gib * gib / KV_PAGE_BYTES as f64) as u32,
        die_split_page: 0,
        num_slots: n as u32,
        num_ckpts: (b.ckpt_gib * gib / CKPT_BYTES as f64) as u32,
        num_host_kv_pages: (b.host_kv_gib * gib / KV_PAGE_BYTES as f64) as u32,
        num_host_ckpts: (b.host_ckpt_gib * gib / CKPT_BYTES as f64) as u32,
        num_spec: 4,
        max_step_tokens: b.pol.max_prefill_tokens + 5 * n as u32,
        max_seqs: n as u32 + 8,
        kv_page_bytes: KV_PAGE_BYTES,
        ckpt_bytes: CKPT_BYTES,
        image_scratch_pages: 0,
        num_win_pages: 0,
        win_die_split: 0,
    });
    let mut s = Scheduler::new(cfg.clone(), b.pol.clone());
    let mut rng = Rng(warm_seed);

    // Warm start: (conversation, turn) sampled ∝ slot_s.
    let cands: Vec<(usize, usize, f64)> = w
        .convs
        .iter()
        .enumerate()
        .flat_map(|(ci, c)| {
            c.turns
                .iter()
                .enumerate()
                .filter(|t| t.1.slot_s.is_finite())
                .map(move |(ti, t)| (ci, ti, t.slot_s as f64))
        })
        .collect();
    let total: f64 = cands.iter().map(|c| c.2).sum();
    let mut warm_repeat = vec![63usize; w.convs.len()];
    let mut slots: Vec<Inst> = Vec::new();
    for _ in 0..n {
        let mut x = rng.f64() * total;
        let &(ci, ti, _) = cands
            .iter()
            .find(|c| {
                x -= c.2;
                x <= 0.0
            })
            .unwrap_or(cands.last().unwrap());
        let rep = warm_repeat[ci];
        warm_repeat[ci] -= 1;
        let mut inst = Inst {
            conv: ci,
            repeat: rep,
            turn: 0,
            prompt: Vec::new(),
        };
        for t in 0..=ti {
            inst.turn = t;
            inst.build(w);
        }
        slots.push(inst);
    }
    let mut order: Vec<usize> = (0..w.convs.len()).collect();
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i + 1));
    }
    let mut next_in_order = 0usize;

    let mut clock = 0.0f64;
    let mut pending: Vec<(f64, usize, u32)> = Vec::new(); // (issue time, slot, reuse)
    for (i, inst) in slots.iter().enumerate() {
        let _ = inst;
        pending.push((0.0, i, 0));
    }
    let mut reqs: HashMap<ReqId, Req> = HashMap::new();
    let mut next_id: ReqId = 1;
    let mut warm_left = n;
    let mut warm_end = f64::INFINITY;
    let (mut win_start, mut win_end) = (f64::INFINITY, f64::INFINITY);
    let mut win = Window::default();
    let mut win_ids: std::collections::HashSet<ReqId> = Default::default();
    let mut m0: Option<SchedMetrics> = None;
    let mut m1: Option<SchedMetrics> = None;
    let mut out_rng = Rng(warm_seed ^ 0xabcdef);
    let mut steps = 0u64;
    let wall = std::time::Instant::now();

    loop {
        // Issue due requests.
        let mut i = 0;
        while i < pending.len() {
            if pending[i].0 <= clock {
                let (t, slot, reuse) = pending.swap_remove(i);
                let inst = &slots[slot];
                let osl_obs = &w.convs[inst.conv].turns[inst.turn].osl;
                let osl = osl_obs[rng.below(osl_obs.len())].max(1);
                let id = next_id;
                next_id += 1;
                // The server hashes prompts and reserves room for the output on its HTTP threads, outside the
                // engine loop.
                let mut block_hashes = Vec::new();
                hash::extend_hashes(&mut block_hashes, &inst.prompt, cfg.page_size as usize);
                let mut prompt = Vec::with_capacity(inst.prompt.len() + osl as usize);
                prompt.extend_from_slice(&inst.prompt);
                s.add_request(Request {
                    id,
                    prompt,
                    max_tokens: osl,
                    sampling: SamplingParams::default(),
                    stop_token_ids: vec![],
                    ignore_eos: true,
                    block_hashes,
                });
                reqs.insert(
                    id,
                    Req {
                        slot,
                        issue: t,
                        isl: inst.prompt.len() as u32,
                        reuse,
                        first_token: None,
                    },
                );
                if t >= win_start && t < win_end {
                    win_ids.insert(id);
                }
            } else {
                i += 1;
            }
        }
        if clock >= win_end && win_ids.is_empty() {
            break;
        }
        if clock >= win_start && m0.is_none() {
            m0 = Some(s.metrics());
        }
        if clock >= win_end && m1.is_none() {
            m1 = Some(s.metrics());
        }
        let t_sched = std::time::Instant::now();
        let planned = s.schedule();
        let sched_s = t_sched.elapsed().as_secs_f64();
        let Some(plan) = planned else {
            let ev = s.drain_events();
            assert!(ev.is_empty());
            clock = pending
                .iter()
                .map(|p| p.0)
                .fold(f64::INFINITY, f64::min)
                .max(clock);
            assert!(clock.is_finite(), "idle with nothing pending");
            continue;
        };
        steps += 1;
        let res = StepResult {
            seqs: plan
                .seqs
                .iter()
                .map(|wk| {
                    let sample = !matches!(wk.kind, WorkKind::Prefill { last: false });
                    if !sample {
                        return SeqResult::default();
                    }
                    let mut acc = 0;
                    if wk.kind == WorkKind::Decode {
                        let p = if b.engine_model { 0.8 } else { 0.75 };
                        while acc < 4 && out_rng.f64() < p {
                            acc += 1;
                        }
                    }
                    let toks = (0..=acc)
                        .map(|_| (out_rng.next() % 248_000) as u32)
                        .collect();
                    SeqResult {
                        tokens: toks,
                        drafts: vec![0; plan.num_draft as usize],
                    }
                })
                .collect(),
        };
        clock += if b.engine_model {
            engine_step_ms(&plan)
        } else {
            step_ms(&plan)
        } / 1000.0;
        let in_window = clock >= win_start && clock < win_end;
        if in_window {
            win.decodes += plan
                .seqs
                .iter()
                .filter(|w| w.kind == WorkKind::Decode)
                .count() as u64;
        }
        if in_window {
            win.sched_s += sched_s;
            let m = s.metrics();
            win.steps += 1;
            win.ckpt_used_sum += m.ckpts_used as f64;
            win.ckpt_used_max = win.ckpt_used_max.max(m.ckpts_used);
            win.host_kv_max = win.host_kv_max.max(m.host_kv_pages_used);
            win.host_ck_max = win.host_ck_max.max(m.host_ckpts_used);
        }
        let t_upd = std::time::Instant::now();
        let events = s.update(&plan, &res);
        if in_window {
            win.update_s += t_upd.elapsed().as_secs_f64();
        }
        for e in events {
            let (id, ntok, fin) = match &e {
                Event::Tokens { id, tokens } => (*id, tokens.len(), None),
                Event::Finished {
                    id,
                    tokens,
                    cached_tokens,
                    ..
                } => (*id, tokens.len(), Some(*cached_tokens)),
            };
            if in_window {
                win.out_tokens += ntok as u64;
            }
            let r = reqs.get_mut(&id).unwrap();
            if r.first_token.is_none() {
                r.first_token = Some(clock);
                if win_ids.contains(&id) {
                    win.ttft.push(clock - r.issue);
                }
                if warm_left > 0 && id <= n as u64 {
                    warm_left -= 1;
                    if warm_left == 0 {
                        warm_end = clock;
                        win_start = warm_end + 60.0;
                        win_end = win_start + measure_s;
                    }
                }
            }
            let Some(cached) = fin else { continue };
            let r = reqs.remove(&id).unwrap();
            if win_ids.remove(&id) {
                win.reqs += 1;
                win.prompt += r.isl as u64;
                win.hit += cached as u64;
                win.reuse += r.reuse as u64;
            }
            // Next turn of this slot's instance, or a new instance.
            let inst = &mut slots[r.slot];
            inst.turn += 1;
            if inst.turn >= w.convs[inst.conv].turns.len() {
                let p = next_in_order / order.len();
                let ci = order[next_in_order % order.len()];
                next_in_order += 1;
                *inst = Inst {
                    conv: ci,
                    repeat: p % 63,
                    turn: 0,
                    prompt: Vec::new(),
                };
            }
            let reuse = inst.build(w);
            let delay = w.convs[inst.conv].turns[inst.turn].delay as f64;
            pending.push((clock + delay, r.slot, reuse));
        }
    }
    let (m0, m1) = (m0.unwrap(), m1.unwrap_or_else(|| s.metrics()));
    let mut tt = win.ttft.clone();
    tt.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| {
        if tt.is_empty() {
            f64::NAN
        } else {
            tt[((tt.len() - 1) as f64 * p) as usize] * 1000.0
        }
    };
    let gb = |x: f64| x / 1e9;
    let (c0, c1) = (&m0.cache, &m1.cache);
    let st = (m1.steps - m0.steps).max(1) as f64;
    format!(
        "| {} | {:.0} | {:.0} | {:.0}/{:.0} | {} | {:.2}% | {:.2}% | {:.1} / {:.1} | {:.2} / {:.2} | {:.0} | {} | {:.1} / {:.1} | {:.3} / {:.3} | {:.1} | {:.0} / {:.0} | {:.0} | {:.0}s |",
        b.name,
        b.kv_gib,
        b.ckpt_gib,
        b.host_kv_gib,
        b.host_ckpt_gib,
        win.reqs,
        100.0 * win.hit as f64 / win.prompt.max(1) as f64,
        100.0 * win.reuse as f64 / win.prompt.max(1) as f64,
        gb(win.ckpt_used_sum / win.steps.max(1) as f64 * CKPT_BYTES as f64),
        gb(win.ckpt_used_max as f64 * CKPT_BYTES as f64),
        gb(win.host_kv_max as f64 * KV_PAGE_BYTES as f64),
        gb(win.host_ck_max as f64 * CKPT_BYTES as f64),
        (m1.computed_prefill_tokens - m0.computed_prefill_tokens) as f64 / measure_s,
        m1.preemptions - m0.preemptions,
        gb((m1.offload_bytes_d2h() - m0.offload_bytes_d2h()) as f64) / measure_s,
        gb((m1.offload_bytes_h2d() - m0.offload_bytes_h2d()) as f64) / measure_s,
        (c1.kv_evict_copies - c0.kv_evict_copies) as f64 / st,
        (c1.ckpt_evict_copies - c0.ckpt_evict_copies) as f64 / st,
        (m1.offload_bytes_h2d() - m0.offload_bytes_h2d()) as f64 / 1e6 / st,
        pct(0.5),
        pct(0.99),
        win.out_tokens as f64 / measure_s,
        wall.elapsed().as_secs_f64(),
    ) + &format!(
        " <!-- steps {steps} warm_end {warm_end:.0}s decode seqs/step {:.1} window steps/s {:.1} schedule / update \
         us/step {:.0} / {:.0} -->",
        win.decodes as f64 / win.steps.max(1) as f64,
        win.steps as f64 / measure_s,
        win.sched_s * 1e6 / win.steps.max(1) as f64,
        win.update_s * 1e6 / win.steps.max(1) as f64,
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).is_some_and(|a| a == "long") {
        long::main(&args[2..]);
        return;
    }
    let path = args
        .get(1)
        .expect("usage: sched_sim <mini.bin> [N] [measure_s] [filter]");
    let n: usize = args.get(2).map_or(128, |a| a.parse().unwrap());
    let measure: f64 = args.get(3).map_or(180.0, |a| a.parse().unwrap());
    let filter = args.get(4).cloned().unwrap_or_default();
    let w = load(path);
    let d = SchedPolicy::default();
    let mut budgets = Vec::new();
    let mk = |name: String, kv: f64, ck: f64, hkv: f64, hck: f64, pol: SchedPolicy| Budget {
        name,
        kv_gib: kv,
        ckpt_gib: ck,
        host_kv_gib: hkv,
        host_ckpt_gib: hck,
        pol,
        exact: None,
        engine_model: false,
    };
    for kv in [40.0, 80.0, 120.0, 160.0] {
        for ck in [8.0, 16.0, 32.0] {
            budgets.push(mk(format!("kv{kv}-ck{ck}"), kv, ck, 0.0, 0.0, d.clone()));
        }
    }
    for kv in [40.0, 80.0, 120.0] {
        budgets.push(mk(
            format!("kv{kv}-ck8+host"),
            kv,
            8.0,
            400.0,
            40.0,
            d.clone(),
        ));
    }
    let base =
        |name: &str, pol: SchedPolicy| mk(format!("kv120-ck16-{name}"), 120.0, 16.0, 0.0, 0.0, pol);
    budgets.push(base(
        "pi3",
        SchedPolicy {
            prefill_interval: 3,
            max_prefill_tokens: 16384,
            ..d.clone()
        },
    ));
    budgets.push(base(
        "nodrop",
        SchedPolicy {
            drop_superseded_decode_ckpts: false,
            ..d.clone()
        },
    ));
    budgets.push(base(
        "nobranch",
        SchedPolicy {
            branch_ckpts: false,
            ..d.clone()
        },
    ));
    budgets.push(base(
        "nodecodeckpt",
        SchedPolicy {
            decode_ckpt_interval_blocks: 0,
            ..d.clone()
        },
    ));
    budgets.push(base(
        "interior-off",
        SchedPolicy {
            interior_prefill_saves: false,
            ..d.clone()
        },
    ));
    // Exact engine sizes (ModelExecutor memory plans, 279 GiB board): first bring-up run (EngineCore,
    // runs/engine-bringup/n128-try1), default --gpu-memory-utilization 0.92 and the offload reproduction 0.565
    // (160 slots = --max-running), each with the 64 GiB host tier split 80/20 (KV/ckpt).
    let exact = |name: &str, pages: u32, slots: u32, ckpts: u32, hpages: u32, hckpts: u32, pol: &SchedPolicy| {
        let gb = |n: u32, bytes: u64| n as f64 * bytes as f64 / (1u64 << 30) as f64;
        Budget {
            name: name.into(),
            kv_gib: gb(pages, KV_PAGE_BYTES),
            ckpt_gib: gb(ckpts, CKPT_BYTES),
            host_kv_gib: gb(hpages, KV_PAGE_BYTES),
            host_ckpt_gib: gb(hckpts, CKPT_BYTES),
            pol: pol.clone(),
            exact: Some(CacheConfig {
                page_size: 128,
                num_kv_pages: pages,
                die_split_page: 0,
                num_slots: slots,
                num_ckpts: ckpts,
                num_host_kv_pages: hpages,
                num_host_ckpts: hckpts,
                num_spec: 4,
                max_step_tokens: 8192,
                max_seqs: slots,
                kv_page_bytes: KV_PAGE_BYTES,
                ckpt_bytes: CKPT_BYTES,
                image_scratch_pages: 0,
                num_win_pages: 0,
                win_die_split: 0,
            }),
            engine_model: false,
        }
    };
    budgets.push(exact("engine-try1", 67303, 256, 736, 38137, 417, &d));
    // RubiKV on eng-u92's memory (MemPlan: the checkpoint count kept, the slots' rings and the checkpoints' snapshots
    // taken from the KV pages; host tier in the same bytes).
    let rk = |name: &str, fp8_pages: u64, slots: u64, ckpts: u64, hpages: u64, hckpts: u64| {
        let dev = fp8_pages * KV_PAGE_BYTES + ckpts * CKPT_BYTES - slots * RK_SLOT_EXTRA - ckpts * RK_CKPT_BYTES;
        let host = hpages * KV_PAGE_BYTES + hckpts * CKPT_BYTES;
        let hck = hckpts.min(host / RK_CKPT_BYTES);
        let (pages, hpages) = (dev / RK_PAGE_BYTES, (host - hck * RK_CKPT_BYTES) / RK_PAGE_BYTES);
        let gb = |n: u64, bytes: u64| (n * bytes) as f64 / (1u64 << 30) as f64;
        let mut b = exact(name, pages as u32, slots as u32, ckpts as u32, hpages as u32, hck as u32, &d);
        (b.kv_gib, b.ckpt_gib) = (gb(pages, RK_PAGE_BYTES), gb(ckpts, RK_CKPT_BYTES));
        (b.host_kv_gib, b.host_ckpt_gib) = (gb(hpages, RK_PAGE_BYTES), gb(hck, RK_CKPT_BYTES));
        let c = b.exact.as_mut().expect("exact");
        c.kv_page_bytes = RK_PAGE_BYTES;
        c.ckpt_bytes = RK_CKPT_BYTES;
        c.image_scratch_pages = RK_SCRATCH_PAGES;
        b
    };
    budgets.push(rk("eng-u92-rubikv", 126144, 160, 1380, 38137, 417));
    budgets.push(exact("eng-u92", 126144, 160, 1380, 38137, 417, &d));
    budgets.push(exact("eng-u565", 67145, 160, 734, 38137, 417, &d));
    // Host tier size / KV-checkpoint split sweep (MemPlan: host checkpoints = fraction x bytes / ckpt size).
    for (dev, pages, ckpts) in [("u92", 126144, 1380), ("u565", 67145, 734)] {
        for gib in [32u64, 64, 128, 256] {
            for frac in [0.05, 0.1, 0.2, 0.35] {
                let bytes = gib << 30;
                let hck = (bytes as f64 * frac) as u64 / CKPT_BYTES;
                let hkv = (bytes - hck * CKPT_BYTES) / KV_PAGE_BYTES;
                let name = format!("host-{dev}-h{gib}-c{frac}");
                budgets.push(exact(&name, pages, 160, ckpts, hkv as u32, hck as u32, &d));
            }
        }
    }
    // Prefill policies on the engine step model (exact sizes of w2u1g-lc-0130 at 0.92: 116,995 KV pages, 1,280
    // checkpoints; 192 GiB host tier, 0.1 for checkpoints; 160 slots).
    let hck = ((192u64 << 30) as f64 * 0.1) as u64 / CKPT_BYTES;
    let hkv = ((192u64 << 30) - hck * CKPT_BYTES) / KV_PAGE_BYTES;
    let eng = |name: String, step_tokens: u32, pol: SchedPolicy| Budget {
        name,
        kv_gib: 0.0,
        ckpt_gib: 0.0,
        host_kv_gib: 0.0,
        host_ckpt_gib: 0.0,
        pol: SchedPolicy {
            max_prefill_tokens: step_tokens,
            ..pol
        },
        exact: Some(CacheConfig {
            page_size: 128,
            num_kv_pages: 116_995,
            die_split_page: 0,
            num_slots: 160,
            num_ckpts: 1280,
            num_host_kv_pages: hkv as u32,
            num_host_ckpts: hck as u32,
            num_spec: 4,
            max_step_tokens: step_tokens,
            max_seqs: 160,
            kv_page_bytes: KV_PAGE_BYTES,
            ckpt_bytes: CKPT_BYTES,
            image_scratch_pages: 0,
            num_win_pages: 0,
            win_die_split: 0,
        }),
        engine_model: true,
    };
    for (k, tok) in [
        (1, 8192),
        (2, 8192),
        (3, 8192),
        (1, 32608),
        (2, 32608),
        (3, 32608),
        (4, 32608),
        (6, 32608),
        (8, 32608),
        (12, 32608),
    ] {
        let pol = SchedPolicy {
            prefill_interval: k,
            prefill_interval_per_decoders: 0,
            ..d.clone()
        };
        budgets.push(eng(format!("pol-pi{k}-{}k", tok / 1000), tok, pol));
    }
    for per in [8, 12, 16, 24] {
        for max in [6, 8, 12] {
            let pol = SchedPolicy {
                prefill_interval_per_decoders: per,
                prefill_interval_max: max,
                prefill_interval_peak_decoders: 0,
                ..d.clone()
            };
            budgets.push(eng(format!("pol-ad{per}-m{max}-32k"), 32608, pol));
        }
    }
    // SchedPolicy::default() (adaptive interval with fall-off) at the engine's default 32608-token budget.
    budgets.push(eng("pol-default-32k".into(), 32608, d.clone()));
    // The long C1024 lane's engine (runs/mlperf-lanes: --max-running 256 on hecate0360, 121,677 KV pages, 1,331
    // checkpoints, 109,938 host KV pages; 192 GiB host tier, 0.1 for checkpoints), for host scheduling cost
    // (runs/host-sched) at N=256.
    budgets.push(Budget {
        name: "eng-c1024".into(),
        kv_gib: 0.0,
        ckpt_gib: 0.0,
        host_kv_gib: 0.0,
        host_ckpt_gib: 0.0,
        pol: SchedPolicy { max_prefill_tokens: 32512, ..d.clone() },
        exact: Some(CacheConfig {
            page_size: 128,
            num_kv_pages: 121_677,
            die_split_page: 0,
            num_slots: 256,
            num_ckpts: 1331,
            num_host_kv_pages: 109_938,
            num_host_ckpts: hck as u32,
            num_spec: 4,
            max_step_tokens: 32512,
            max_seqs: 256,
            kv_page_bytes: KV_PAGE_BYTES,
            ckpt_bytes: CKPT_BYTES,
            image_scratch_pages: 0,
            num_win_pages: 0,
            win_die_split: 0,
        }),
        engine_model: true,
    });
    println!("N={n}, measure {measure}s, KV page {KV_PAGE_BYTES} B, GDN ckpt {CKPT_BYTES} B");
    println!("| config | KV GiB | ckpt GiB | host KV/ckpt GiB | reqs | prefix hit | intra-instance reuse | dev ckpt GB mean / max | host KV / ckpt GB max | prefill tok/s | preempt | D2H / H2D GB/s | evict copies KV / ckpt per step | H2D MB/step | TTFT p50 / p99 ms | out tok/s | sim wall |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for b in budgets
        .iter()
        .filter(|b| filter.is_empty() || b.name.contains(filter.as_str()))
    {
        let seed = std::env::var("SIM_SEED").map_or(20261025, |s| s.parse().expect("SIM_SEED"));
        println!("{}", run(&w, n, seed, measure, b));
    }
}
