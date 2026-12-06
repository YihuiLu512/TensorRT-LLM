// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Startup autotuning of the forward's tactic per `num_tokens` ([`forward_autotune`]) on the helpers of
//! [`crate::tune`]: the tuned stage of [`super::select_forward`].
//!
//! Kernels: cubin `moe` (`csrc/moe/moe.cu`; q36k): tune_logits_kernel, the synthetic router logits.

use std::collections::BTreeMap;
use std::time::Instant;

use super::shipped::FORWARD_SHIPPED;
use super::workspace::{workspace_bytes, Shape};
use super::{
    bmm_name, default_config, forward_impl, heuristic_tile, init_locked, runner, state, untuned_forward, valid_configs,
    ForwardArgs, ForwardTactic, RouteSrc, Tuned, TILES,
};
use crate::common::{cuda, ensure};
use crate::cubins::k::moe;
use crate::launch::{dim1, launch, LaunchConfig};
use crate::moe::{w13_bytes, w13_sf_bytes, w2_bytes, w2_sf_bytes, Quant, MAX_TOKENS};
use crate::trtllm;
use crate::tune::{self as tu, DevBuf};
use crate::tune::{TuneReport, TUNE_REFRESH};
use crate::{DevPtr, Error, Result, Stream};

const OP: &str = "moe::forward_autotune";

// ---- Public types ---------------------------------------------------------------------------------------------------

/// The shape [`forward_autotune`] tunes (layout mirrored by `q36k_moe_tune_shape`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForwardTuneShape {
    pub num_experts: i64,
    pub top_k: i64,
    pub hidden: i64,
    pub inter: i64,
    /// Largest `num_tokens` the caller runs (`1..=`[`MAX_TOKENS`]; device: `max_t`).
    pub max_tokens: i64,
    pub quant: Quant,
}

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// Router-logit sets rotated over a timed segment's calls (device: `kLogitSets`).
pub(crate) const LOGIT_SETS: i64 = 8;
/// CTAs of a tune_logits_kernel launch (grid-stride beyond; host only).
const TUNE_LOGITS_CTAS: u32 = 1024;
/// Threads of a tune_logits_kernel CTA (host only).
const TUNE_LOGITS_THREADS: u32 = 256;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// The tuned `num_tokens` grid (plus the caller's largest): dense for decode, every 32-64 rows from 256 to 1536,
/// sparse for prefill.
const TUNE_NUM_TOKENS: [i64; 49] = [
    1, 2, 4, 6, 8, 12, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480,
    512, 576, 640, 704, 768, 832, 896, 960, 1024, 1152, 1280, 1408, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384,
    24576, 32768,
];
/// A tuned tactic replaces the shipped one only when clearly (this fraction) faster.
const MARGIN: f64 = 0.005;
/// The tuning method's revision, part of the cache's manifest hash.
const TUNER_REV: &str =
    "tuner4: dense decode grid, skewed logits per T, margin 0.5%, route_logits, two tiles at every T";

/// A candidate config of a tile and its FC1 / FC2 kernel names.
struct Cand {
    cfg: i64,
    fc1: String,
    fc2: String,
}

/// One tuned grid point: the tuned and the shipped tactic with their times.
#[derive(Clone, Copy)]
struct Point {
    num_tokens: i64,
    tuned: Option<ForwardTactic>,
    shipped: Option<ForwardTactic>,
    us_tuned: f64,
    us_shipped: f64,
}

impl Point {
    fn new(num_tokens: i64) -> Self {
        Point {
            num_tokens,
            tuned: None,
            shipped: None,
            us_tuned: 0.0,
            us_shipped: 0.0,
        }
    }
}

/// (tile, cfg) for the log, -1 when absent.
fn log_tc(x: Option<ForwardTactic>) -> (i32, i32) {
    x.map_or((-1, -1), |x| (x.tile, x.cfg))
}

/// The tuner's device buffers.
#[derive(Default)]
struct Bufs {
    w13: DevBuf,
    w13_sf: DevBuf,
    w2: DevBuf,
    w2_sf: DevBuf,
    x: DevBuf,
    logits: DevBuf,
    ws: DevBuf,
    ws_bytes: usize,
}

/// The baseline tactic of a point: [`untuned_forward`] (the shipped stage, else the heuristic stage).
fn baseline(s: &super::State, sh: &Shape, num_tokens: i64) -> Result<ForwardTactic> {
    untuned_forward(s, sh, num_tokens)
        .map_err(|e| e.into_error(OP))?
        .ok_or_else(|| Error::unsupported(OP, "no tactic for this shape and num_tokens"))
}

/// One forward call of the tuner's timed / warm-up segments (logits source, out None).
fn issue(b: &Bufs, sh: &Shape, tactic: ForwardTactic, logits: DevPtr, num_tokens: i64, stream: Stream) -> Result<()> {
    let args = ForwardArgs {
        out: None,
        x: b.x.p,
        route: RouteSrc::Logits(logits),
        w13: b.w13.p,
        w13_sf: b.w13_sf.p,
        w2: b.w2.p,
        w2_sf: b.w2_sf.p,
        num_tokens,
        num_experts: sh.num_experts,
        top_k: sh.top_k,
        hidden: sh.hidden,
        inter: sh.inter,
        quant: sh.quant,
        workspace: b.ws.p,
        workspace_bytes: b.ws_bytes,
    };
    unsafe { forward_impl(OP, &args, Some(tactic), stream) }
}

/// Tunes grid point `p`: token tiles around FlashInfer's heuristic, then FC1 and FC2 kernel sweeps on the best two
/// tiles, then a final re-timing of the best three against the shipped tactic.
fn tune_point(b: &Bufs, sh: &Shape, stream: Stream, p: &mut Point) -> Result<()> {
    let t = p.num_tokens;
    let exc = |e: trtllm::Error| e.into_error(OP);
    unsafe { tune_logits(b.logits.p, t, sh.num_experts, stream)? };
    let mut by_tile: BTreeMap<i32, Vec<Cand>> = BTreeMap::new();
    let mut dflt: BTreeMap<i32, i64> = BTreeMap::new();
    let shipped;
    {
        let mut guard = state();
        let s = &mut *guard;
        shipped = baseline(s, sh, t)?;
        let h = heuristic_tile(sh, t);
        for tile in TILES {
            if (tile < h / 2 || tile > 4 * h) && tile != shipped.tile {
                continue;
            }
            for c in valid_configs(s, sh.quant, tile, sh, t).map_err(exc)? {
                let comp = runner(s, sh.quant, tile)
                    .and_then(|r| r.get_config_components(c))
                    .map_err(exc)?;
                by_tile.entry(tile).or_default().push(Cand {
                    cfg: c,
                    fc1: bmm_name(comp.gemm1_config).to_string(),
                    fc2: bmm_name(comp.gemm2_config).to_string(),
                });
            }
            if by_tile.contains_key(&tile) {
                dflt.insert(tile, default_config(s, sh.quant, tile, sh, t).map_err(exc)?);
            }
        }
    }
    p.shipped = Some(shipped);
    if by_tile.is_empty() {
        return Ok(());
    }
    let tactic = |tile: i32, cfg: i64| ForwardTactic { tile, cfg: cfg as i32 };
    let find = |x: ForwardTactic| -> Option<&Cand> { by_tile.get(&x.tile)?.iter().find(|c| c.cfg == i64::from(x.cfg)) };
    let calls: i64 = if t <= 2048 {
        LOGIT_SETS
    } else if t <= 8192 {
        2
    } else {
        1
    };
    let timed =
        |set: &[ForwardTactic], reps: i32, us: &mut Vec<f64>, samples: Option<&mut Vec<Vec<f64>>>| -> Result<()> {
            tu::time_segments(
                OP,
                stream,
                set.len() as i32,
                &mut |seg| {
                    for c in 0..calls {
                        let logits = b.logits.p.add(((c % LOGIT_SETS) * t * sh.num_experts * 2) as usize);
                        issue(b, sh, set[seg as usize], logits, t, stream)?;
                    }
                    Ok(())
                },
                reps,
                us,
                samples,
            )?;
            for u in us.iter_mut() {
                *u /= calls as f64;
            }
            Ok(())
        };
    let mut all: Vec<(f64, ForwardTactic)> = Vec::new();
    // (A) tiles.
    let mut a: Vec<ForwardTactic> = by_tile.keys().map(|&tile| tactic(tile, dflt[&tile])).collect();
    let shipped_ok = find(shipped).is_some();
    if shipped_ok && !a.contains(&shipped) {
        a.push(shipped);
    }
    let mut us = Vec::new();
    timed(&a, 3, &mut us, None)?;
    let mut tile_us: BTreeMap<i32, f64> = BTreeMap::new();
    for (j, x) in a.iter().enumerate() {
        match tile_us.get(&x.tile) {
            Some(&u) if us[j] >= u => {}
            _ => {
                tile_us.insert(x.tile, us[j]);
            }
        }
        all.push((us[j], *x));
    }
    let mut ranked: Vec<(f64, i32)> = tile_us.iter().map(|(&tile, &u)| (u, tile)).collect();
    ranked.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let kept: Vec<i32> = ranked.iter().take(2).map(|&(_, tile)| tile).collect();
    // (B) FC1 sweep, (C) FC2 sweep.
    let mut base: BTreeMap<i32, ForwardTactic> = BTreeMap::new();
    for &tile in &kept {
        let start = if shipped.tile == tile && shipped_ok {
            shipped
        } else {
            tactic(tile, dflt[&tile])
        };
        base.insert(tile, start);
    }
    for phase in 0..2 {
        let mut set: Vec<ForwardTactic> = Vec::new();
        for &tile in &kept {
            let bc = find(base[&tile]).expect("base tactic among the candidates");
            for c in &by_tile[&tile] {
                if if phase == 0 { c.fc2 == bc.fc2 } else { c.fc1 == bc.fc1 } {
                    set.push(tactic(tile, c.cfg));
                }
            }
        }
        timed(&set, 2, &mut us, None)?;
        let mut best_us: BTreeMap<i32, f64> = BTreeMap::new();
        for (j, x) in set.iter().enumerate() {
            all.push((us[j], *x));
            if best_us.get(&x.tile).is_none_or(|&u| us[j] < u) {
                best_us.insert(x.tile, us[j]);
                base.insert(x.tile, *x);
            }
        }
    }
    // Final round (std::sort of (us, (tile, cfg)) pairs: lexicographic).
    all.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let mut fin: Vec<ForwardTactic> = Vec::new();
    for &(_, x) in &all {
        if fin.len() < 3 && !fin.contains(&x) {
            fin.push(x);
        }
    }
    if shipped_ok && !fin.contains(&shipped) {
        fin.push(shipped);
    }
    let mut samples: Vec<Vec<f64>> = Vec::new();
    timed(&fin, 7, &mut us, Some(&mut samples))?;
    let mut best = 0usize;
    for j in 1..fin.len() {
        if us[j] < us[best] {
            best = j;
        }
    }
    p.tuned = Some(fin[best]);
    p.us_tuned = us[best];
    if shipped_ok {
        let si = fin.iter().position(|&x| x == shipped).unwrap();
        p.us_shipped = us[si];
        if si != best && !tu::clearly_faster(&samples[best], &samples[si], MARGIN) {
            p.tuned = Some(shipped);
            p.us_tuned = p.us_shipped;
        }
    }
    Ok(())
}

/// The tune cache's manifest hash: the bundle's batched-GEMM kernels, the shipped table and [`TUNER_REV`].
fn manifest_hash() -> u64 {
    let kernels = (0..).map(bmm_name).take_while(|n| !n.is_empty());
    let table = FORWARD_SHIPPED
        .iter()
        .map(|r| format!("{},{}{}{}", r.max_tokens, r.tile, r.fc1, r.fc2));
    tu::manifest_hash(kernels, table, TUNER_REV)
}

/// The key (tag + 6 integers) of a cache line "moe q e k h i t tile fc1 fc2 us_tuned us_shipped", read as C++
/// `is >> ...` does.
fn parse_key(line: &str) -> Option<[i64; 6]> {
    let mut it = line.split_whitespace();
    if it.next()? != "moe" {
        return None;
    }
    let mut key = [0i64; 6];
    for v in key.iter_mut() {
        *v = it.next()?.parse().ok()?;
    }
    Some(key)
}

/// The rest of a cache line: tile, FC1 / FC2 kernel names, us_tuned, us_shipped.
fn parse_entry(line: &str) -> Option<(i32, String, String, f64, f64)> {
    let mut it = line.split_whitespace();
    it.next()?;
    for _ in 0..6 {
        it.next()?.parse::<i64>().ok()?;
    }
    let tile: i32 = it.next()?.parse().ok()?;
    let fc1 = it.next()?.to_string();
    let fc2 = it.next()?.to_string();
    let a: f64 = it.next()?.parse().ok()?;
    let c: f64 = it.next()?.parse().ok()?;
    Some((tile, fc1, fc2, a, c))
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Startup autotuning of the [`super::forward`] tactic per `num_tokens` for one weight format (init time only).
/// Cache, flags and report as [`crate::gemm::mxfp8_autotune`]: cache file `<cache_dir>/q36k-moe-<hash>.txt`, `flags`
/// [`crate::tune::TUNE_REFRESH`]. Grid: 1..1536 (decode; every 32-64 rows from 256) and 2048..32768 (prefill) plus
/// `shape.max_tokens`; a forward uses the tactic of the nearest grid point. Random experts of the format with unit
/// scales and synthetic router logits with the skew of real decode routing (per-call expert popularity + rows of one
/// decoder sharing experts; [`LOGIT_SETS`] (8) logit sets rotated over the timed calls). Per point: token tiles
/// around FlashInfer's heuristic, then FC1 and FC2 kernel sweeps on the best 2 tiles, final re-timing against the
/// shipped tactic (kept unless the best is clearly > 0.5% faster; the shipped table covers MXFP8 only, the other
/// format starts from FlashInfer's heuristic). Allocates its own buffers and stream and synchronizes.
///
/// # Shapes
/// - `shape.max_tokens` in `1..=`[`MAX_TOKENS`]; the expert shape as [`super::forward`] (area doc)
pub fn forward_autotune(shape: &ForwardTuneShape, cache_dir: Option<&str>, flags: i32) -> Result<TuneReport> {
    let t0 = Instant::now();
    let exc = |e: trtllm::Error| e.into_error(OP);
    let sh = Shape::new(shape.num_experts, shape.top_k, shape.hidden, shape.inter, shape.quant);
    let max_tokens = shape.max_tokens;
    sh.check(OP)?;
    ensure!(
        (1..=MAX_TOKENS).contains(&max_tokens),
        Error::invalid_arg(OP, format!("max_tokens in 1..={MAX_TOKENS}"))
    );
    init_locked(&mut state(), OP)?;
    let mut cache = tu::CacheFile::new(cache_dir, "moe", tu::device_key("moe", manifest_hash()));
    if flags & TUNE_REFRESH == 0 {
        cache.load();
    }
    let q = sh.quant as i64;
    let mut lines: BTreeMap<[i64; 6], String> = BTreeMap::new();
    for line in &cache.lines {
        if let Some(key) = parse_key(line) {
            lines.insert(key, line.clone());
        }
    }
    let grid = tu::grid(&TUNE_NUM_TOKENS, max_tokens);

    let mut points: Vec<Point> = Vec::new();
    let mut todo: Vec<usize> = Vec::new();
    {
        let mut guard = state();
        let s = &mut *guard;
        for &t in &grid {
            let mut p = Point::new(t);
            if let Some(line) = lines.get(&[q, sh.num_experts, sh.top_k, sh.hidden, sh.inter, t]) {
                if let Some((tile, fc1, fc2, a, c)) = parse_entry(line).filter(|e| TILES.contains(&e.0)) {
                    for cfg in valid_configs(s, sh.quant, tile, &sh, t).map_err(exc)? {
                        let comp = runner(s, sh.quant, tile)
                            .and_then(|r| r.get_config_components(cfg))
                            .map_err(exc)?;
                        if bmm_name(comp.gemm1_config) == fc1 && bmm_name(comp.gemm2_config) == fc2 {
                            p.tuned = Some(ForwardTactic { tile, cfg: cfg as i32 });
                            p.us_tuned = a;
                            p.us_shipped = c;
                            p.shipped = Some(baseline(s, &sh, t)?);
                            break;
                        }
                    }
                }
            }
            if p.tuned.is_none() {
                todo.push(points.len());
            }
            points.push(p);
        }
    }

    if !todo.is_empty() {
        let mut b = Bufs::default();
        let (e, h, i, quant) = (sh.num_experts, sh.hidden, sh.inter, sh.quant);
        let w13 = w13_bytes(e, h, i, quant) as i64;
        let w13_sf = w13_sf_bytes(e, h, i) as i64;
        let w2 = w2_bytes(e, h, i, quant) as i64;
        let w2_sf = w2_sf_bytes(e, h, i) as i64;
        b.ws_bytes = workspace_bytes(max_tokens, e, sh.top_k, h, i)?;
        cuda(OP, b.w13.alloc(w13))?;
        cuda(OP, b.w13_sf.alloc(w13_sf))?;
        cuda(OP, b.w2.alloc(w2))?;
        cuda(OP, b.w2_sf.alloc(w2_sf))?;
        cuda(OP, b.x.alloc(max_tokens * h * 2))?;
        cuda(OP, b.logits.alloc(LOGIT_SETS * max_tokens * e * 2))?;
        cuda(OP, b.ws.alloc(b.ws_bytes as i64))?;
        let tune_stream = tu::TuneStream::new(OP)?;
        let stream = tune_stream.stream();
        cuda(OP, tu::fill_e4m3(b.w13.p, w13, 11, stream))?;
        cuda(OP, tu::fill_e4m3(b.w2.p, w2, 12, stream))?;
        cuda(OP, tu::fill_byte(b.w13_sf.p, w13_sf, 127, stream))?;
        cuda(OP, tu::fill_byte(b.w2_sf.p, w2_sf, 127, stream))?;
        cuda(OP, tu::fill_bf16(b.x.p, max_tokens * h, 13, stream))?;
        let last = points[*todo.last().unwrap()].num_tokens;
        unsafe { tune_logits(b.logits.p, last, e, stream)? };
        tune_stream.sync(OP)?;
        {
            let tactic = baseline(&state(), &sh, last)?;
            tu::warm_up(
                OP,
                stream,
                &mut |_| issue(&b, &sh, tactic, b.logits.p, last, stream),
                200.0,
            )?;
        }
        let log = tu::log_enabled();
        for &j in &todo {
            let p = &mut points[j];
            tune_point(&b, &sh, stream, p)?;
            if log {
                let ((tile, cfg), (s_tile, s_cfg)) = (log_tc(p.tuned), log_tc(p.shipped));
                eprintln!(
                    "q36k tune moe t={}: {:.2} us tile {} cfg {} | shipped {:.2} us tile {} cfg {}",
                    p.num_tokens, p.us_tuned, tile, cfg, p.us_shipped, s_tile, s_cfg
                );
            }
        }
    }

    {
        let mut guard = state();
        let s = &mut *guard;
        let mut v: Vec<Tuned> = Vec::new();
        for p in &points {
            let Some(tuned) = p.tuned else {
                continue;
            };
            v.push(Tuned {
                num_tokens: p.num_tokens,
                tactic: tuned,
            });
            if !todo.is_empty() {
                let comp = runner(s, sh.quant, tuned.tile)
                    .and_then(|r| r.get_config_components(i64::from(tuned.cfg)))
                    .map_err(exc)?;
                let line = format!(
                    "moe {} {} {} {} {} {} {} {} {} {:.3} {:.3}",
                    q,
                    sh.num_experts,
                    sh.top_k,
                    sh.hidden,
                    sh.inter,
                    p.num_tokens,
                    tuned.tile,
                    bmm_name(comp.gemm1_config),
                    bmm_name(comp.gemm2_config),
                    p.us_tuned,
                    p.us_shipped
                );
                lines.insert([q, sh.num_experts, sh.top_k, sh.hidden, sh.inter, p.num_tokens], line);
            }
        }
        v.sort_by_key(|x| x.num_tokens);
        s.tuned
            .insert((sh.quant, sh.num_experts, sh.top_k, sh.hidden, sh.inter), v);
        s.chosen.clear();
    }
    if !todo.is_empty() && cache.enabled() {
        cache.store(lines.into_values().collect());
    }
    let tuned = points.iter().filter_map(|p| Some((p.tuned?, p)));
    Ok(tu::report(
        t0,
        points.len(),
        todo.len(),
        tuned.map(|(tactic, p)| (Some(tactic) != p.shipped, p.us_shipped, p.us_tuned)),
    ))
}

/// Forgets the autotuned tactics (and the cached selections): forwards use the shipped table again.
pub fn forward_autotune_reset() {
    let mut s = state();
    s.tuned.clear();
    s.chosen.clear();
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// tune_logits_kernel: [`LOGIT_SETS`] sets of synthetic router logits `[num_tokens, num_experts]` bf16 with the skew
/// of real decode routing into `logits`.
///
/// # Safety
/// As [`forward_autotune`]: every device array is valid for its shapes in the current context, and `stream` is a
/// valid stream of that context.
unsafe fn tune_logits(logits: DevPtr, num_tokens: i64, num_experts: i64, stream: Stream) -> Result<()> {
    // No PDL: tune_logits_kernel does not wait on griddepcontrol (setup outside the timed segments).
    let cfg = LaunchConfig::plain(dim1(TUNE_LOGITS_CTAS), dim1(TUNE_LOGITS_THREADS), 0, stream);
    let seed: u64 = 0x51ed_270b_2a3c_1e45u64.wrapping_add(num_tokens as u64);
    cuda(
        OP,
        launch!(moe::TUNE_LOGITS_KERNEL, &cfg; logits, num_tokens, num_experts, seed),
    )
}
