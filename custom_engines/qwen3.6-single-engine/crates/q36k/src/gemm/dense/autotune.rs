// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Startup autotuning of the dense MXFP8 GEMM ([`mxfp8_autotune`]) over crate::tune: the
//! tuned stage of [`super::select_mxfp8`].

use std::collections::BTreeMap;
use std::ffi::CStr;

use super::{
    find_by_name, heuristic_mxfp8, is_skinny, load_op, lock, mxfp8_impl, nk_msg, nk_ok, num_trtllm, shipped,
    shipped_mxfp8, tactic_name, tactic_valid, tactic_workspace_bytes, valid_tactics, workspace_bytes, State,
};
use crate::common::{cuda, current_device, ensure, Error, Result};
use crate::ffi::*;
use crate::gemm::mxfp8::{sf_bytes, SfLayout};
use crate::gemm::{mxfp8_weight_sf_bytes, MXFP8_MAX_M};
use crate::tune::{TuneReport, TUNE_REFRESH};
use crate::{cute, div_up, trtllm, tune, Stream};

// ---- Public types ---------------------------------------------------------------------------------------------------

/// One GEMM shape of [`mxfp8_autotune`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mxfp8TuneShape {
    /// GEMM output width.
    pub n: i64,
    /// GEMM depth.
    pub k: i64,
    /// Largest m the caller runs (1..=[`MXFP8_MAX_M`]).
    pub max_m: i64,
    /// 0: any grid; else the CTA cap (see [`mxfp8_autotune`]).
    pub max_ctas: i64,
}

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// m grid: every decode step shape up to 768 rows at 32-row resolution in the 256..512 band, then the prefill /
/// mixed-step buckets. A shape's grid is the points below its max_m plus max_m itself.
const TUNE_MS: [i64; 42] = [
    1, 4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576,
    640, 704, 768, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768,
];
/// Keep the shipped tactic unless the best is clearly more than this fraction faster ...
const MARGIN: f64 = 0.02;
/// ... and faster by at least this much (us per call).
const MIN_GAIN_US: f64 = 0.15;
/// Round-2 candidates: within this fraction of the round-1 best ...
const SURVIVOR: f64 = 0.08;
/// ... at most this many (+ the shipped tactic).
const MAX_SURVIVORS: usize = 5;
/// Weight copies rotated per segment (graph size bound).
const MAX_COPIES: i64 = 64;
/// Grid points up to this m tune among the skinny tactics only, where one is valid.
const SKINNY_FIRST_MAX_M: i64 = 8;
/// Longest tuning-cache line (bytes; longer lines are cut at a char boundary).
const MAX_LINE_BYTES: usize = 511;

/// The tactic [`super::mxfp8`] runs for (m, n, k) without the tuned stage, the baseline a tuned tactic must beat:
/// [`shipped_mxfp8`], then [`heuristic_mxfp8`].
fn untuned_mxfp8(s: &State, m: i64, n: i64, k: i64) -> std::result::Result<Option<i32>, trtllm::Error> {
    match shipped_mxfp8(s, m, n, k)? {
        Some(t) => Ok(Some(t)),
        None => heuristic_mxfp8(s, m, n, k),
    }
}

fn manifest_hash() -> u64 {
    let trtllm = super::configs().iter().map(|c| c.function_name.to_string_lossy());
    // count() names are never null.
    let cute = (0..cute::mx107::count()).map(|i| cute::mx107::name(i).map_or("".into(), CStr::to_string_lossy));
    let skinny =
        (0..super::mxskinny::count()).map(|i| super::mxskinny::name(i).map_or("".into(), CStr::to_string_lossy));
    let table = shipped::MXFP8_SHIPPED
        .iter()
        .map(|e| format!("{},{},{}{}", e.n, e.k, e.max_m, e.tactic));
    // The tuning-method revision (cache key).
    let revision = format!("skinny-first-m{SKINNY_FIRST_MAX_M};band-lo-round2");
    tune::manifest_hash(trtllm.chain(cute).chain(skinny), table, &revision)
}

#[derive(Clone)]
struct TunePoint {
    n: i64,
    k: i64,
    m: i64,
    /// Smallest m the tuned tactic serves (previous grid point + 1; tuned_mxfp8 rounds m up to the grid).
    m_lo: i64,
    /// Mxfp8TuneShape::max_ctas.
    cap: i64,
    tuned: Option<i32>,
    shipped: Option<i32>,
    /// Grid of the tuned tactic (measured points with a cap).
    ctas: i64,
    us_tuned: f64,
    us_shipped: f64,
}

#[derive(Default)]
struct TuneBuffers {
    w: tune::DevBuf,
    wsf: tune::DevBuf,
    xq: tune::DevBuf,
    xsf: tune::DevBuf,
    y: tune::DevBuf,
    workspace: tune::DevBuf,
    workspace_bytes: usize,
    rotate_bytes: i64,
}

fn copies_for(b: &TuneBuffers, n: i64, k: i64) -> i64 {
    div_up(b.rotate_bytes, n * k).clamp(1, MAX_COPIES)
}

/// Times every valid tactic for one (m, n, k) (two rounds, CUDA-graph segments, weights rotated) and takes the
/// fastest, keeping the shipped tactic unless the best beats it by more than [`MARGIN`]. With a CTA cap only the
/// tactics within it compete (else the smallest grids). Round 2 times the survivors at both ends of the band the point
/// serves, m_lo and m, and ranks them by the mean: a tactic can be fast at the grid point and much slower a few rows
/// below it (the draft lm_head's trtllm-gen 128x64 tile: 42 us at m = 48, 50-60 us at m = 33..47 on VR200). Errors as
/// `op`'s.
fn tune_point(op: &'static str, b: &TuneBuffers, stream: Stream, p: &mut TunePoint) -> Result<()> {
    let exc = |e: trtllm::Error| e.into_error(op);
    let (m, n, k) = (p.m, p.n, p.k);
    let mut cands: Vec<i32> = Vec::new();
    {
        let s = lock();
        p.shipped = untuned_mxfp8(&s, m, n, k).map_err(exc)?;
        for t in valid_tactics(&s, m, n, k, SfLayout::R8c4, true).map_err(exc)? {
            if tactic_workspace_bytes(t, m, n, k) <= b.workspace_bytes {
                cands.push(t);
            }
        }
    }
    if m <= SKINNY_FIRST_MAX_M {
        let skinny: Vec<i32> = cands.iter().copied().filter(|&t| is_skinny(t)).collect();
        if !skinny.is_empty() {
            cands = skinny;
        }
    }
    let ws_bytes = b.workspace_bytes;
    let mut ctas: BTreeMap<i32, i64> = BTreeMap::new();
    if p.cap > 0 && !cands.is_empty() {
        let mut least = i64::MAX;
        for &t in &cands {
            let c = tune::launch_ctas(op, stream, &mut || unsafe {
                mxfp8_impl(
                    op,
                    Some(t),
                    b.y.p,
                    b.xq.p,
                    b.xsf.p,
                    b.w.p,
                    b.wsf.p,
                    m,
                    n,
                    k,
                    b.workspace.p,
                    ws_bytes,
                    stream,
                )
            })?;
            ctas.insert(t, c);
            least = least.min(c);
        }
        let limit = p.cap.max(least);
        cands.retain(|t| ctas[t] <= limit);
    }
    if cands.is_empty() {
        return Ok(());
    }
    let copies = copies_for(b, n, k);
    // Small m: the weight read dominates, rotate over all copies. Large m is compute-bound.
    let calls = if m <= 2048 { copies.max(8) } else { copies.min(4) };
    let wb = n * k;
    let sfb = mxfp8_weight_sf_bytes(n, k) as i64;
    let timed =
        |set: &[i32], reps: i32, m: i64, us: &mut Vec<f64>, samples: Option<&mut Vec<Vec<f64>>>| -> Result<()> {
            let r = tune::time_segments(
                op,
                stream,
                set.len() as i32,
                &mut |seg: i32| {
                    for c in 0..calls {
                        let j = c % copies;
                        unsafe {
                            mxfp8_impl(
                                op,
                                Some(set[seg as usize]),
                                b.y.p,
                                b.xq.p,
                                b.xsf.p,
                                b.w.p.add((j * wb) as usize),
                                b.wsf.p.add((j * sfb) as usize),
                                m,
                                n,
                                k,
                                b.workspace.p,
                                ws_bytes,
                                stream,
                            )
                        }?;
                    }
                    Ok(())
                },
                reps,
                us,
                samples,
            );
            for u in us.iter_mut() {
                *u /= calls as f64;
            }
            r
        };
    let mut us: Vec<f64> = Vec::new();
    timed(&cands, 3, m, &mut us, None)?;
    let mut order: Vec<usize> = (0..cands.len()).collect();
    order.sort_by(|&a, &c| us[a].partial_cmp(&us[c]).unwrap_or(std::cmp::Ordering::Equal));
    let mut round2: Vec<i32> = Vec::new();
    for &i in &order {
        if round2.len() < MAX_SURVIVORS && us[i] <= us[order[0]] * (1.0 + SURVIVOR) {
            round2.push(cands[i]);
        }
    }
    if let Some(shipped) = p.shipped.filter(|t| cands.contains(t) && !round2.contains(t)) {
        round2.push(shipped);
    }
    let m_lo = p.m_lo.clamp(1, m);
    if m_lo < m {
        let s = lock();
        let lo_ok: Vec<i32> = round2
            .iter()
            .copied()
            .filter(|&t| tactic_valid(&s, t, m_lo, n, k).unwrap_or(false))
            .collect();
        if !lo_ok.is_empty() {
            round2 = lo_ok;
        }
    }
    let shipped_in_round2 = p.shipped.and_then(|t| round2.iter().position(|&r| r == t));
    let mut us2: Vec<f64> = Vec::new();
    let mut samples: Vec<Vec<f64>> = Vec::new();
    if round2.len() > 1 {
        timed(&round2, 7, m, &mut us2, Some(&mut samples))?;
        if m_lo < m {
            let (mut lo, mut lo_samples) = (Vec::new(), Vec::new());
            timed(&round2, 7, m_lo, &mut lo, Some(&mut lo_samples))?;
            for (u, l) in us2.iter_mut().zip(&lo) {
                *u = 0.5 * (*u + l);
            }
            for (s, l) in samples.iter_mut().zip(&lo_samples) {
                for (a, c) in s.iter_mut().zip(l) {
                    *a += c;
                }
            }
        }
    } else {
        us2 = vec![us[cands.iter().position(|&c| c == round2[0]).unwrap_or(order[0])]];
    }
    let mut best = 0;
    for i in 1..round2.len() {
        if us2[i] < us2[best] {
            best = i;
        }
    }
    p.tuned = Some(round2[best]);
    p.us_tuned = us2[best];
    if let Some(si) = shipped_in_round2 {
        p.us_shipped = us2[si];
        if si != best
            && (us2[si] - us2[best] < MIN_GAIN_US || !tune::clearly_faster(&samples[best], &samples[si], MARGIN))
        {
            p.tuned = p.shipped;
            p.us_tuned = p.us_shipped;
        }
    }
    if p.cap > 0 {
        p.ctas = p.tuned.and_then(|t| ctas.get(&t)).copied().unwrap_or(0);
    }
    Ok(())
}

/// `line` cut to [`MAX_LINE_BYTES`] at a char boundary.
fn truncate_line(mut line: String) -> String {
    if line.len() > MAX_LINE_BYTES {
        let mut n = MAX_LINE_BYTES;
        while !line.is_char_boundary(n) {
            n -= 1;
        }
        line.truncate(n);
    }
    line
}

/// For logs: trtllm-gen names without their common 41-character prefix.
fn short_name(t: Option<i32>) -> String {
    let Some(t) = t else {
        return "-".into();
    };
    let name = tactic_name(t).map_or(&[][..], CStr::to_bytes);
    let s = if t >= num_trtllm() || name.len() <= 41 {
        name
    } else {
        &name[41..]
    };
    String::from_utf8_lossy(s).into_owned()
}

/// Tuning cache entry: (n, k, m, max_ctas) -> (tactic name, us_tuned, us_shipped, ctas).
type CacheKey = (i64, i64, i64, i64);
type CacheVal = (String, f64, f64, i64);

/// The cached points of `lines`: "gemm n k m tactic us_tuned us_shipped [max_ctas ctas]" (the bracket for points with
/// a CTA cap).
fn parse_cache(lines: &[String]) -> BTreeMap<CacheKey, CacheVal> {
    let mut cached = BTreeMap::new();
    for line in lines {
        let mut toks = line.split_whitespace();
        let tag = toks.next();
        let n = toks.next().and_then(|t| t.parse::<i64>().ok());
        let k = toks.next().and_then(|t| t.parse::<i64>().ok());
        let m = toks.next().and_then(|t| t.parse::<i64>().ok());
        let name = toks.next();
        let a = toks.next().and_then(|t| t.parse::<f64>().ok());
        let c = toks.next().and_then(|t| t.parse::<f64>().ok());
        let (Some(tag), Some(n), Some(k), Some(m), Some(name), Some(a), Some(c)) = (tag, n, k, m, name, a, c) else {
            continue;
        };
        if tag != "gemm" {
            continue;
        }
        let cap = toks.next().and_then(|t| t.parse::<i64>().ok());
        let ctas = toks.next().and_then(|t| t.parse::<i64>().ok());
        let (cap, ctas) = match (cap, ctas) {
            (Some(cap), Some(ctas)) => (cap, ctas),
            _ => (0, 0),
        };
        cached.insert((n, k, m, cap), (name.to_string(), a, c, ctas));
    }
    cached
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Startup autotuning (init time only). The shipped tables were tuned on one board; the best tactic depends on the SM
/// count (wave quantization) and memory clock. Times every valid tactic per (n, k) on an m grid (decode: 1..768, finer
/// in 256..512; prefill: 1024..32768; plus max_m itself; each grid m covers the m bucket (previous grid m, grid m]) on
/// the current device: CUDA-graph replay, weights rotated over >= max(512 MiB, 4 x L2) of copies (at most 64 per
/// measurement) so they come from HBM, synthetic finite MXFP8 operands. The best tactic replaces the shipped one where
/// it is more than 2% and 0.15 us faster by median and faster in >= 80% of the paired graph replays (robust to other
/// load on the GPU). The tuned tactics are installed for every later [`mxfp8`](fn@super::mxfp8) / quant call
/// (m <= max_m; larger m keep the shipped table) and cached in `<cache_dir>/q36k-gemm-<hash>.txt`, keyed by GPU name,
/// SM count, memory clock, L2 size, driver / runtime versions and the tactic manifest; a later call with a valid cache
/// entry measures nothing. `cache_dir` None or "": no cache. `flags`: [`TUNE_REFRESH`].
///
/// Not thread-safe against concurrent GEMM calls: call after [`init`](super::super::init) and before any GEMM / quant
/// call or graph capture whose choice should follow it. Allocates (and frees) temporary device memory and
/// synchronizes. [`mxfp8_autotune_reset`] restores the shipped tables (benchmarks). Env Q36K_TUNE_LOG=1: one stderr
/// line per measured point.
///
/// max_ctas > 0 (GEMMs that run on a side stream next to latency-critical kernels): at each grid m only tactics whose
/// grid has at most max_ctas CTAs are candidates (the tactics with the smallest grid if none has), the shipped one
/// included; such points are cached apart from the unconstrained ones. Several shapes with the same (n, k): the
/// largest max_m and the smallest nonzero max_ctas apply.
pub fn mxfp8_autotune(shapes: &[Mxfp8TuneShape], cache_dir: Option<&str>, flags: i32) -> Result<TuneReport> {
    const OP: &str = "gemm::mxfp8_autotune";
    let exc = |e: trtllm::Error| e.into_error(OP);
    let t0 = std::time::Instant::now();
    // Unique (n, k) with the largest max_m and the smallest nonzero max_ctas.
    let mut uniq: BTreeMap<(i64, i64), (i64, i64)> = BTreeMap::new();
    for sh in shapes {
        ensure!(
            nk_ok(sh.n, sh.k) && (1..=MXFP8_MAX_M).contains(&sh.max_m) && sh.max_ctas >= 0,
            Error::invalid_arg(
                OP,
                format!("shapes: {}; 1 <= max_m <= {MXFP8_MAX_M}; max_ctas >= 0", nk_msg())
            )
        );
        let e = uniq.entry((sh.n, sh.k)).or_insert((0, 0));
        e.0 = e.0.max(sh.max_m);
        if sh.max_ctas > 0 {
            e.1 = if e.1 > 0 { e.1.min(sh.max_ctas) } else { sh.max_ctas };
        }
    }
    load_op(&mut lock(), OP)?;
    let mut cache = tune::CacheFile::new(cache_dir, "gemm", tune::device_key("gemm", manifest_hash()));
    if flags & TUNE_REFRESH == 0 {
        cache.load();
    }
    let mut cached = parse_cache(&cache.lines);

    let mut points: Vec<TunePoint> = Vec::new();
    let mut todo: Vec<usize> = Vec::new();
    {
        let s = lock();
        for (&(n, k), &(max_m, cap)) in &uniq {
            let mut prev = 0;
            for m in tune::grid(&TUNE_MS, max_m) {
                let mut p = TunePoint {
                    n,
                    k,
                    m,
                    m_lo: prev + 1,
                    cap,
                    tuned: None,
                    shipped: None,
                    ctas: 0,
                    us_tuned: 0.0,
                    us_shipped: 0.0,
                };
                if let Some((name, a, c, ctas)) = cached.get(&(n, k, m, cap)) {
                    if let Some(t) = find_by_name(name.as_bytes()) {
                        if tactic_valid(&s, t, m, n, k).map_err(exc)? {
                            p.tuned = Some(t);
                            p.us_tuned = *a;
                            p.us_shipped = *c;
                            p.ctas = *ctas;
                            p.shipped = untuned_mxfp8(&s, m, n, k).map_err(exc)?;
                        }
                    }
                }
                if p.tuned.is_none() {
                    todo.push(points.len());
                }
                points.push(p);
                prev = m;
            }
        }
    }

    if !todo.is_empty() {
        let mut l2 = 0;
        unsafe {
            cuDeviceGetAttribute(
                &mut l2,
                CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
                current_device().unwrap_or(0),
            )
        };
        let mut b = TuneBuffers {
            rotate_bytes: (512i64 << 20).max(4 * l2 as i64),
            ..Default::default()
        };
        let (mut wmax, mut sfmax, mut xmax, mut xsfmax, mut ymax) = (0i64, 0i64, 0i64, 0i64, 0i64);
        for (&(n, k), &(max_m, _)) in &uniq {
            let c = copies_for(&b, n, k);
            wmax = wmax.max(c * n * k);
            sfmax = sfmax.max(c * mxfp8_weight_sf_bytes(n, k) as i64);
            xmax = xmax.max(max_m * k);
            xsfmax = xsfmax
                .max(sf_bytes(SfLayout::R8c4, max_m, k))
                .max(sf_bytes(SfLayout::R128c4, max_m, k));
            ymax = ymax.max(max_m * n * 2);
            b.workspace_bytes = b.workspace_bytes.max(workspace_bytes(OP, max_m, n, k)?);
        }
        cuda(OP, b.w.alloc(wmax))?;
        cuda(OP, b.wsf.alloc(sfmax))?;
        cuda(OP, b.xq.alloc(xmax))?;
        cuda(OP, b.xsf.alloc(xsfmax))?;
        cuda(OP, b.y.alloc(ymax))?;
        cuda(OP, b.workspace.alloc(b.workspace_bytes as i64))?;
        let tune_stream = tune::TuneStream::new(OP)?;
        let stream = tune_stream.stream();
        // Unit E8M0 scales (127) in every layout, finite pseudo-random e4m3 values.
        cuda(OP, tune::fill_e4m3(b.w.p, wmax, 1, stream))?;
        cuda(OP, tune::fill_e4m3(b.xq.p, xmax, 2, stream))?;
        cuda(OP, tune::fill_byte(b.wsf.p, sfmax, 127, stream))?;
        cuda(OP, tune::fill_byte(b.xsf.p, xsfmax, 127, stream))?;
        tune_stream.sync(OP)?;
        let ws_bytes = b.workspace_bytes;
        {
            // Clock ramp-up on the first shape's largest grid point (default tactic).
            let p = points[*todo.last().unwrap()].clone();
            let tactic = {
                let s = lock();
                untuned_mxfp8(&s, p.m, p.n, p.k).map_err(exc)?
            };
            if let Some(t) = tactic {
                tune::warm_up(
                    OP,
                    stream,
                    &mut |_| unsafe {
                        mxfp8_impl(
                            OP,
                            Some(t),
                            b.y.p,
                            b.xq.p,
                            b.xsf.p,
                            b.w.p,
                            b.wsf.p,
                            p.m,
                            p.n,
                            p.k,
                            b.workspace.p,
                            ws_bytes,
                            stream,
                        )
                    },
                    200.0,
                )?;
            }
        }
        let log = tune::log_enabled();
        for &i in &todo {
            let p = &mut points[i];
            tune_point(OP, &b, stream, p)?;
            if log {
                let mut line = format!(
                    "q36k tune gemm n={} k={} m={}: {:.2} us {} | shipped {:.2} us {}",
                    p.n,
                    p.k,
                    p.m,
                    p.us_tuned,
                    short_name(p.tuned),
                    p.us_shipped,
                    short_name(p.shipped),
                );
                if p.cap > 0 {
                    line += &format!(" | cap {} CTAs: tuned {}", p.cap, p.ctas);
                }
                eprintln!("{line}");
            }
        }
    }

    {
        let mut s = lock();
        for p in points.iter().filter(|p| p.tuned.is_some()) {
            s.tuned.entry((p.n, p.k)).or_default().clear();
        }
        for p in &points {
            if let Some(t) = p.tuned {
                s.tuned.entry((p.n, p.k)).or_default().push((p.m, t));
            }
        }
        for v in s.tuned.values_mut() {
            v.sort();
        }
        s.chosen.clear();
    }
    if !todo.is_empty() && cache.enabled() {
        // Merge: keep cached points of other shapes, replace this call's points.
        for p in &points {
            if let Some(t) = p.tuned {
                let name = tactic_name(t).map_or(String::new(), |s| s.to_string_lossy().into_owned());
                cached.insert((p.n, p.k, p.m, p.cap), (name, p.us_tuned, p.us_shipped, p.ctas));
            }
        }
        let mut lines = Vec::with_capacity(cached.len());
        for (key, val) in &cached {
            let mut line = truncate_line(format!(
                "gemm {} {} {} {} {:.3} {:.3}",
                key.0, key.1, key.2, val.0, val.1, val.2
            ));
            if key.3 > 0 && line.len() < MAX_LINE_BYTES {
                line = truncate_line(format!("{line} {} {}", key.3, val.3));
            }
            lines.push(line);
        }
        cache.store(lines);
    }
    let tuned = points.iter().filter(|p| p.tuned.is_some());
    Ok(tune::report(
        t0,
        points.len(),
        todo.len(),
        tuned.map(|p| (p.tuned != p.shipped, p.us_shipped, p.us_tuned)),
    ))
}

/// Restores the shipped tables (drops every [`mxfp8_autotune`] tactic).
pub fn mxfp8_autotune_reset() {
    let mut s = lock();
    s.tuned.clear();
    s.chosen.clear();
}
