// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure-CPU mock executor (`MockExec`) implementing [`EngineExec`] on top of the real `q36-sched::Scheduler`.
//!
//! Requires zero CUDA, zero GPU, and zero cubin bundles, while exercising continuous batching,
//! paged KV cache allocation, prefix-cache hits, chunked prefill, preemption, aborts, and optional
//! multi-token MTP speculative decode steps.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use q36_sched::{CacheConfig, CacheOp, SeqResult, StepPlan, StepResult, WorkKind};

use crate::engine_loop::EngineExec;
use crate::MODEL_PAGE_TOKENS;

/// Picks a request's output tokens from its full prompt: `(script, filler)`.
/// Output is `script` followed by `filler` repeated until a stop token or `max_tokens`.
pub type Chooser = Box<dyn Fn(&[u32]) -> (Vec<u32>, Vec<u32>) + Send>;

#[derive(Clone, Debug)]
pub struct MockConfig {
    pub num_kv_pages: u32,
    pub num_host_kv_pages: u32,
    pub num_slots: u32,
    pub num_ckpts: u32,
    pub num_spec: u32,
    pub max_step_tokens: u32,
    pub max_seqs: u32,
    pub step_delay: Duration,
    /// Optional fault injection: fail `execute()` after this many steps (tests `ENGINE_DEAD`).
    pub fail_after_steps: Option<u64>,
}

impl Default for MockConfig {
    fn default() -> Self {
        Self {
            num_kv_pages: 4096,
            num_host_kv_pages: 0,
            num_slots: 64,
            num_ckpts: 256,
            num_spec: 0,
            max_step_tokens: 32768,
            max_seqs: 64,
            step_delay: Duration::from_millis(1),
            fail_after_steps: None,
        }
    }
}

/// Default deterministic chooser: generates safe non-EOS token IDs `[100, 101, ...]` derived from prompt.
pub fn default_chooser() -> Chooser {
    Box::new(|prompt: &[u32]| {
        let seed: u32 = prompt.iter().fold(17u32, |acc, &t| acc.wrapping_mul(31).wrapping_add(t));
        let base = 100 + (seed % 500);
        let filler: Vec<u32> = (0..64).map(|i| base + i).collect();
        (Vec::new(), filler)
    })
}

/// Fixed scripted chooser: emits `script`, then repeats `filler`.
pub fn scripted_chooser(script: Vec<u32>, filler: Vec<u32>) -> Chooser {
    let filler = if filler.is_empty() { vec![42] } else { filler };
    Box::new(move |_prompt: &[u32]| (script.clone(), filler.clone()))
}

struct SeqState {
    prompt_len: u32,
    script: Vec<u32>,
    filler: Vec<u32>,
}

impl SeqState {
    fn token(&self, k: u32) -> u32 {
        let k = k as usize;
        match self.script.get(k) {
            Some(&t) => t,
            None => self.filler[(k - self.script.len()) % self.filler.len()],
        }
    }
}

pub struct MockExec {
    cfg: MockConfig,
    choose: Chooser,
    seqs: HashMap<u64, SeqState>,
    kv: HashMap<u32, Vec<u32>>,
    steps_run: u64,
    fail_trigger: Option<Arc<AtomicBool>>,
}

impl MockExec {
    pub fn new(cfg: MockConfig, choose: Chooser) -> Self {
        Self {
            cfg,
            choose,
            seqs: HashMap::new(),
            kv: HashMap::new(),
            steps_run: 0,
            fail_trigger: None,
        }
    }

    pub fn with_fail_trigger(mut self, trigger: Arc<AtomicBool>) -> Self {
        self.fail_trigger = Some(trigger);
        self
    }

    fn write(&mut self, pages: &[u32], start: u32, tokens: &[u32]) {
        let ps = MODEL_PAGE_TOKENS as usize;
        for (i, &t) in tokens.iter().enumerate() {
            let p = start as usize + i;
            let page_idx = p / ps;
            if page_idx < pages.len() {
                self.kv
                    .entry(pages[page_idx])
                    .or_insert_with(|| vec![0; ps])[p % ps] = t;
            }
        }
    }

    fn read(&self, pages: &[u32], len: u32) -> Vec<u32> {
        let ps = MODEL_PAGE_TOKENS as usize;
        (0..len as usize)
            .map(|p| {
                pages
                    .get(p / ps)
                    .and_then(|page_id| self.kv.get(page_id))
                    .map_or(0, |v| v[p % ps])
            })
            .collect()
    }

    fn apply_ops(&mut self, ops: &[CacheOp]) {
        let ps = MODEL_PAGE_TOKENS as usize;
        for op in ops {
            if let CacheOp::KvCopy { src, dst } = *op {
                let v = self.kv.get(&src).cloned().unwrap_or_else(|| vec![0; ps]);
                self.kv.insert(dst, v);
            }
        }
    }
}

impl EngineExec for MockExec {
    fn cache_config(&self) -> CacheConfig {
        CacheConfig {
            page_size: MODEL_PAGE_TOKENS,
            num_kv_pages: self.cfg.num_kv_pages,
            die_split_page: 0,
            num_slots: self.cfg.num_slots,
            num_ckpts: self.cfg.num_ckpts,
            num_host_kv_pages: self.cfg.num_host_kv_pages,
            num_host_ckpts: 0,
            num_spec: self.cfg.num_spec,
            max_step_tokens: self.cfg.max_step_tokens,
            max_seqs: self.cfg.max_seqs,
            kv_page_bytes: 1,
            ckpt_bytes: 1,
            image_scratch_pages: 0,
            num_win_pages: 0,
            win_die_split: 0,
        }
    }

    fn execute(&mut self, plan: &StepPlan) -> anyhow::Result<StepResult> {
        if self
            .fail_trigger
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            anyhow::bail!("injected mock engine fatal error");
        }
        if let Some(limit) = self.cfg.fail_after_steps {
            if self.steps_run >= limit {
                anyhow::bail!("injected mock engine fatal error after {limit} steps");
            }
        }
        self.steps_run += 1;

        if !plan.seqs.is_empty() && !self.cfg.step_delay.is_zero() {
            std::thread::sleep(self.cfg.step_delay);
        }
        self.apply_ops(&plan.pre_ops);

        let mut out = Vec::with_capacity(plan.seqs.len());
        for w in &plan.seqs {
            if let Some(init) = &w.init {
                let seq = self.seqs.entry(w.req).or_insert_with(|| SeqState {
                    prompt_len: init.prompt_len,
                    script: Vec::new(),
                    filler: Vec::new(),
                });
                seq.prompt_len = init.prompt_len;
            }
            self.write(&w.pages, w.start_pos, &w.tokens);
            let end = w.start_pos + w.tokens.len() as u32;
            let (tokens, drafts) = match w.kind {
                WorkKind::Prefill { last: false } => (Vec::new(), Vec::new()),
                WorkKind::Prefill { last: true } => {
                    let prompt_len = self.seqs[&w.req].prompt_len;
                    if self.seqs[&w.req].filler.is_empty() {
                        let prompt = self.read(&w.pages, prompt_len);
                        let (script, filler) = (self.choose)(&prompt);
                        anyhow::ensure!(!filler.is_empty(), "mock chooser returned empty filler");
                        let seq = self.seqs.get_mut(&w.req).unwrap();
                        seq.script = script;
                        seq.filler = filler;
                    }
                    let seq = &self.seqs[&w.req];
                    let base = end.saturating_sub(prompt_len);
                    let tok = seq.token(base);
                    let drafts = (1..=plan.num_draft).map(|k| seq.token(base + k)).collect();
                    (vec![tok], drafts)
                }
                WorkKind::Decode => {
                    let seq = self.seqs.get(&w.req).expect("decode without init");
                    let base = (w.start_pos + 1).saturating_sub(seq.prompt_len);
                    let count = w.tokens.len() as u32;
                    let toks: Vec<u32> = (0..count).map(|k| seq.token(base + k)).collect();
                    let drafts = (0..plan.num_draft)
                        .map(|k| seq.token(base + count + k))
                        .collect();
                    (toks, drafts)
                }
            };
            out.push(SeqResult { tokens, drafts });
        }

        self.apply_ops(&plan.post_ops);
        Ok(StepResult { seqs: out })
    }
}
