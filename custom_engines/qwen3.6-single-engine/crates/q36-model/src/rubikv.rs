// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! RubiKV 4-bit KV cache: the recipe file, its checks and the device copy the kernels read (`attn::prep_rk`,
//! `attn::out_rk`), and the extra device storage of `--kv-format rubikv:<recipe>` ([`RkPools`]).
//!
//! Recipe: safetensors files holding F32 tensors `layer.<i>.<s>.{R [2,256,256], mu [2,256], d [2,256], d8 [2,256]}`
//! for target attention layer i = 0..9 and side s in {k, v} (per kv head: rotation with rows = stored dims, mean in
//! model coordinates, power-of-two storage / window scales per stored dim), the tensors of Stanley Phoong's vLLM
//! recipes (vllm-megadecode `attn_rubikv/recipes/<name>/`) in one file per layer. `rubikv:<recipe>` names a file, a
//! directory of files, or the recipe built into the binary (`e8-wo128`).

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use q36_cuda::{DevPtr, DeviceBuffer, Stream};
use q36k as qk;
use qk::attn::{RkKv, RkLayer, RK_COUNTERS, RK_SINK_BYTES};

use crate::config::{ATTN_LAYERS, HEAD_DIM, KV_HEADS, PAGE_TOKENS, SOFTMAX_SCALE};

/// One target layer's device recipe ([`RkLayer`], at [`RubiKvLayer::base`]: the rotation parts in bf16
/// `[part][2 h][256][256]` for R_k, R_v, R_v^T / d8_v, then f32 `[2][256]` R_k mu_k, R_v mu_v, d_k, d_v, d8_k, d8_v,
/// D / d_k, mu_v) and the largest K storage scale D = d_max: the queries are written prescaled by D / d_k, so the
/// layer's attention runs with softmax scale (1/16) / D.
#[derive(Clone, Copy, Debug)]
pub struct RubiKvLayer {
    pub base: DevPtr,
    pub d_max: f32,
}

const PLANE: usize = KV_HEADS * HEAD_DIM * HEAD_DIM;
const VEC: usize = KV_HEADS * HEAD_DIM;
/// bf16 rotation parts: 3 matrices (rk, rv, rvt) x 3 parts.
const PARTS_BYTES: usize = 9 * PLANE * 2;
const FLOATS: usize = 8 * VEC;
const LAYER_BYTES: usize = PARTS_BYTES + FLOATS * 4;

impl RubiKvLayer {
    pub fn softmax_scale(&self) -> f32 {
        SOFTMAX_SCALE / self.d_max
    }
    /// The kernels' view of the layer.
    pub fn rk(&self) -> RkLayer {
        let part = |m: usize, p: usize| qk::DevPtr::new(self.base.add((m * 3 + p) * PLANE * 2).0);
        let f = |i: usize| qk::DevPtr::new(self.base.add(PARTS_BYTES + i * VEC * 4).0);
        RkLayer {
            rk: [part(0, 0), part(0, 1), part(0, 2)],
            rv: [part(1, 0), part(1, 1), part(1, 2)],
            rvt: [part(2, 0), part(2, 1), part(2, 2)],
            rmu_k: f(0),
            rmu_v: f(1),
            d_k: f(2),
            d_v: f(3),
            d8_k: f(4),
            d8_v: f(5),
            qpre: f(6),
            mu_v: f(7),
            softmax_scale: self.softmax_scale(),
        }
    }
}

/// Device recipe of the 10 target layers plus the kernels' diagnostic counters.
pub struct RubiKv {
    _buf: DeviceBuffer,
    pub counters: DeviceBuffer,
    pub layers: Vec<RubiKvLayer>,
}

/// Names of the diagnostic counters (`attn::RK_CNT_*`, in order).
pub const COUNTER_NAMES: [&str; RK_COUNTERS] = ["k_sat", "v_sat", "q_sat", "qpre_sat", "demote_sat"];

/// "name value, ..." of the counters (q36-golden at its end, q36-engine with every audit).
pub fn format_counters(c: &[u64]) -> String {
    COUNTER_NAMES.iter().zip(c).map(|(n, v)| format!("{n} {v}")).collect::<Vec<_>>().join(", ")
}

/// First position a step whose first row is at `p` reads from the FP8 window (the newest 16 64-token units plus the
/// partial one; q36k/attn.h ws(p)): keys [16, window_start(p)) are read from the compressed units.
pub fn window_start(p: usize) -> usize {
    64 * ((p + 1) / 64).saturating_sub(16)
}

fn pow2_exp(x: f32) -> Option<i32> {
    (x > 0.0 && x.is_finite() && x.to_bits() & 0x007f_ffff == 0 && x.is_normal())
        .then(|| ((x.to_bits() >> 23) as i32) - 127)
}

fn bf16_rn(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// x = p0 + p1 + p2 in bf16 (RN-even remainders), exactly; None if three parts do not hold x.
fn bf16_parts(x: f32) -> Option<[u16; 3]> {
    let mut r = x;
    let mut p = [0u16; 3];
    for v in &mut p {
        *v = bf16_rn(r);
        r -= f32::from_bits((*v as u32) << 16);
    }
    (r == 0.0).then_some(p)
}

/// The recipe built into the engine: `rubikv:e8-wo128`, the serving recipe (data-free: weights only,
/// no activations or text): rows = the eigenvectors of the weights-only K / V covariance of each KV head (input-norm
/// gain, W_k / W_v, QK-norm gain; K ordered by energy times the query energy along it, RoPE pairs phase-averaged), the
/// 128 highest first (the MXFP6 half), each 128-row band mixed by a seeded Haar rotation (seed 8000000 + 1000 i + 100
/// s + 10 h + band); mu = 0; d = d8 = power-of-two scales from weights-only bounds. Built by qwen-megakernel
/// tools/kvsens/kvsens/recipe.py `build --scales head` from the BF16 checkpoint (revision 995ad96e). Other recipes
/// load by path (`rubikv:<file|dir>`).
const BUILTIN: [(&str, [&[u8]; ATTN_LAYERS]); 1] = [(
    "e8-wo128",
    [
        include_bytes!("../recipes/e8-wo128/layer-0.safetensors"),
        include_bytes!("../recipes/e8-wo128/layer-1.safetensors"),
        include_bytes!("../recipes/e8-wo128/layer-2.safetensors"),
        include_bytes!("../recipes/e8-wo128/layer-3.safetensors"),
        include_bytes!("../recipes/e8-wo128/layer-4.safetensors"),
        include_bytes!("../recipes/e8-wo128/layer-5.safetensors"),
        include_bytes!("../recipes/e8-wo128/layer-6.safetensors"),
        include_bytes!("../recipes/e8-wo128/layer-7.safetensors"),
        include_bytes!("../recipes/e8-wo128/layer-8.safetensors"),
        include_bytes!("../recipes/e8-wo128/layer-9.safetensors"),
    ],
)];

type RecipeFile = (String, std::borrow::Cow<'static, [u8]>);

/// The safetensors files of recipe `spec`: an existing file, an existing directory (its `*.safetensors`), or the name
/// of a built-in recipe ([`BUILTIN`]).
pub(crate) fn recipe_files(spec: &Path) -> Result<Vec<RecipeFile>> {
    let read = |p: &Path| -> Result<RecipeFile> {
        let b = std::fs::read(p).with_context(|| format!("RubiKV recipe {}", p.display()))?;
        Ok((p.display().to_string(), b.into()))
    };
    if spec.is_dir() {
        let mut paths: Vec<_> = std::fs::read_dir(spec)
            .with_context(|| format!("RubiKV recipe {}", spec.display()))?
            .map(|e| e.map(|e| e.path()))
            .collect::<std::io::Result<_>>()?;
        paths.retain(|p| p.extension().is_some_and(|e| e == "safetensors"));
        paths.sort();
        ensure!(!paths.is_empty(), "RubiKV recipe {}: no .safetensors files", spec.display());
        return paths.iter().map(|p| read(p)).collect();
    }
    if spec.exists() || spec.components().count() > 1 {
        return Ok(vec![read(spec)?]);
    }
    let name = spec.to_string_lossy();
    let Some((_, files)) = BUILTIN.iter().find(|(n, _)| *n == name) else {
        bail!(
            "RubiKV recipe {name:?}: no such file or directory and no built-in recipe of that name (built in: {:?})",
            BUILTIN.iter().map(|b| b.0).collect::<Vec<_>>()
        )
    };
    Ok(files.iter().enumerate().map(|(i, b)| (format!("{name}/layer-{i}"), std::borrow::Cow::Borrowed(*b))).collect())
}

impl RubiKv {
    /// Read and check recipe `path` (a file, a directory of files or a built-in name: [`recipe_files`]), upload it
    /// (stream-ordered on `s`, synchronized) and zero the counters.
    pub fn load(path: &Path, s: &Stream) -> Result<Self> {
        let mut files = Vec::new();
        let recipe = recipe_files(path)?;
        // Which recipe this is: a path can shadow a built-in name, so say where the bytes came from.
        let builtin = recipe.first().is_some_and(|(_, b)| matches!(b, std::borrow::Cow::Borrowed(_)));
        let mut fnv: u64 = 0xcbf2_9ce4_8422_2325;
        for b in recipe.iter().flat_map(|(_, b)| b.iter()) {
            fnv = (fnv ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
        }
        tracing::info!(
            "RubiKV recipe {}: {} ({} files, FNV-1a {fnv:016x})",
            path.display(),
            if builtin { "built in" } else { "read from disk" },
            recipe.len()
        );
        for (name, bytes) in recipe {
            ensure!(bytes.len() >= 8, "{name}: not a safetensors file");
            let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
            ensure!(8 + hlen <= bytes.len(), "{name}: bad header length");
            let hdr: serde_json::Value =
                serde_json::from_slice(&bytes[8..8 + hlen]).with_context(|| format!("{name}: recipe header"))?;
            files.push((hdr, bytes, hlen));
        }
        let tensor = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
            let mut hits = files.iter().filter_map(|(h, b, l)| h.get(name).map(|t| (t, &b[8 + l..])));
            let (t, data) = hits.next().with_context(|| format!("recipe has no tensor {name}"))?;
            ensure!(hits.next().is_none(), "recipe has tensor {name} twice");
            let sh: Vec<usize> =
                t["shape"].as_array().context("shape")?.iter().map(|d| d.as_u64().unwrap_or(0) as usize).collect();
            ensure!(t["dtype"] == "F32" && sh == shape, "{name}: expected F32 {shape:?}, got {} {sh:?}", t["dtype"]);
            let off = t["data_offsets"].as_array().context("data_offsets")?;
            let (b, e) = (off[0].as_u64().unwrap_or(0) as usize, off[1].as_u64().unwrap_or(0) as usize);
            ensure!(
                b <= e && e <= data.len() && e - b == shape.iter().product::<usize>() * 4,
                "{name}: bad data offsets"
            );
            Ok(data[b..e].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
        };
        let n = HEAD_DIM;
        let mut host = vec![0u8; ATTN_LAYERS * LAYER_BYTES];
        let mut d_max = Vec::with_capacity(ATTN_LAYERS);
        for l in 0..ATTN_LAYERS {
            let blob = &mut host[l * LAYER_BYTES..(l + 1) * LAYER_BYTES];
            // i: row-major index into [2 h][256][256]; stored in the kernels' piece layout.
            let mut put_part = |m: usize, i: usize, x: f32| -> Result<()> {
                let p = bf16_parts(x).with_context(|| format!("layer {l}: rotation entry {x} not three bf16 parts"))?;
                for (k, v) in p.iter().enumerate() {
                    let o = ((m * 3 + k) * PLANE + qk::attn::rot_part_offset(i)) * 2;
                    blob[o..o + 2].copy_from_slice(&v.to_le_bytes());
                }
                Ok(())
            };
            let mut floats = vec![0f32; FLOATS];
            let mut sides = Vec::new();
            for (si, s) in ["k", "v"].iter().enumerate() {
                let r = tensor(&format!("layer.{l}.{s}.R"), &[KV_HEADS, n, n])?;
                let mu = tensor(&format!("layer.{l}.{s}.mu"), &[KV_HEADS, n])?;
                let d = tensor(&format!("layer.{l}.{s}.d"), &[KV_HEADS, n])?;
                let d8 = tensor(&format!("layer.{l}.{s}.d8"), &[KV_HEADS, n])?;
                for (i, (&a, &b)) in d.iter().zip(&d8).enumerate() {
                    let (Some(ea), Some(eb)) = (pow2_exp(a), pow2_exp(b)) else {
                        bail!("layer {l} {s}: d / d8 of row {i} not a power of two ({a}, {b})")
                    };
                    // K window codes are read as keys with the q prescale d_max / d (d8 == d); V needs d8 / d in {1, 2}.
                    ensure!(
                        if si == 0 { eb == ea } else { eb == ea || eb == ea + 1 },
                        "layer {l} {s}: d8 / d of row {i}"
                    );
                }
                for h in 0..KV_HEADS {
                    for e in 0..n {
                        let row = &r[(h * n + e) * n..(h * n + e + 1) * n];
                        // R mu in fp64, rounded once.
                        let rmu: f64 = row.iter().zip(&mu[h * n..(h + 1) * n]).map(|(&a, &b)| a as f64 * b as f64).sum();
                        floats[si * VEC + h * n + e] = rmu as f32;
                        for (c, &x) in row.iter().enumerate() {
                            put_part(si, (h * n + e) * n + c, x)?;
                            if si == 1 {
                                // R_v^T / d8_v: [h][d = c][e]
                                put_part(2, (h * n + c) * n + e, x / d8[h * n + e])?;
                            }
                        }
                    }
                }
                floats[(2 + si) * VEC..][..VEC].copy_from_slice(&d);
                floats[(4 + si) * VEC..][..VEC].copy_from_slice(&d8);
                if si == 1 {
                    floats[7 * VEC..][..VEC].copy_from_slice(&mu);
                }
                sides.push(d);
            }
            let dk = &sides[0];
            let m = dk.iter().copied().fold(0f32, f32::max);
            ensure!(
                dk.iter().all(|&x| m / x == 1.0 || m / x == 2.0),
                "layer {l}: d_max / d_k not in {{1, 2}} (q'' could saturate beyond the recipe's prescale)"
            );
            for (i, &x) in dk.iter().enumerate() {
                floats[6 * VEC + i] = m / x;
            }
            for (i, f) in floats.iter().enumerate() {
                blob[PARTS_BYTES + i * 4..][..4].copy_from_slice(&f.to_le_bytes());
            }
            d_max.push(m);
        }
        let buf = DeviceBuffer::alloc(host.len()).context("RubiKV recipe")?;
        let counters = DeviceBuffer::alloc(RK_COUNTERS * 8)?;
        unsafe {
            s.h2d(buf.ptr(), host.as_ptr(), host.len())?;
            s.memset(counters.ptr(), 0, counters.len())?;
        }
        s.synchronize()?;
        let layers =
            (0..ATTN_LAYERS).map(|l| RubiKvLayer { base: buf.ptr().add(l * LAYER_BYTES), d_max: d_max[l] }).collect();
        Ok(Self { _buf: buf, counters, layers })
    }

    /// The counters (synchronizes `s`).
    pub fn read_counters(&self, s: &Stream) -> Result<[u64; RK_COUNTERS]> {
        let mut c = [0u64; RK_COUNTERS];
        unsafe { s.d2h(c.as_mut_ptr() as *mut u8, self.counters.ptr(), std::mem::size_of_val(&c))? };
        s.synchronize()?;
        Ok(c)
    }
}

/// Device storage of `--kv-format rubikv` beyond the compressed target pools (`Pools::kv`, pages of
/// attn::RK_PAGE_BYTES): per target layer the window page pool ([num_win_pages] FP8 pages, ids from the
/// scheduler's window pages; die-localized halves with die-aware attention) and the sinks ([slots][2][16][512]), the
/// sinks copy of every checkpoint (inside the checkpoint record) and the FP8 image scratch: `scratch_pages` pages
/// shared by the layers of a step, then per target layer `keep_pages` pages of kept images (layer l's kept page j is
/// scratch page `scratch_pages + l * keep_pages + j`).
pub struct RkPools {
    pub window: Vec<DevPtr>,
    pub num_win_pages: usize,
    /// Window pages `[0, win_die_split)` on die 0, the rest on die 1 (0: one die).
    pub win_die_split: usize,
    pub sinks: Vec<DevPtr>,
    pub num_slots: usize,
    /// Sinks copy of layer l of checkpoint c at `snap[l] + c * ckpt_bytes`.
    pub snap: Vec<DevPtr>,
    pub ckpt_bytes: usize,
    pub scratch: DevPtr,
    pub scratch_pages: usize,
    pub keep_pages: usize,
}

impl RkPools {
    /// The storage of target layer `l` over its compressed pool `pages`, with the step's window page table `wpt`
    /// (rows and stride of the batch page table).
    pub fn kv(&self, l: usize, pages: DevPtr, num_pages: usize, wpt: DevPtr) -> RkKv {
        RkKv {
            pages: qk::DevPtr::new(pages.0),
            num_pages: num_pages as i64,
            window: qk::DevPtr::new(self.window[l].0),
            num_win_pages: self.num_win_pages as i64,
            win_page_table: qk::DevPtr::new(wpt.0),
            sinks: qk::DevPtr::new(self.sinks[l].0),
            num_slots: self.num_slots as i64,
        }
    }
    pub fn sink(&self, l: usize, slot: usize) -> DevPtr {
        self.sinks[l].add(slot * RK_SINK_BYTES as usize)
    }
    /// Sinks copy of layer `l` in checkpoint `ckpt`.
    pub fn ckpt_sink(&self, l: usize, ckpt: usize) -> DevPtr {
        self.snap[l].add(ckpt * self.ckpt_bytes)
    }
}

/// Kept prefill images (`--rubikv-keep-pages`, [`RkPools::keep_pages`] pages per target layer): a prefill chunk that
/// does not end its prompt gets its image in kept pages when they fit; the sequence's next chunk (same slot, no slot
/// init, starting at that chunk's end) takes them over. Its image then already holds the decoded keys below the
/// previous chunk's window start kw and the window rows above it (the window rows are the image rows the commit copied
/// into the window pages, and the compressed units below kw do not change), so that chunk only decodes the units
/// that left the window since: [kw, ws(p0)). Images of sequences absent from a step stay held (prefill may skip steps)
/// until their kept pages are needed, oldest first. Page ids are per layer (`j` in `0..keep_pages`).
pub struct ImageKeep {
    free: Vec<u32>,
    held: Vec<Kept>,
    tick: u64,
    stats: KeepStats,
}

/// Counts of [`ImageKeep::plan`] decisions since the start (test tooling logs them to show which paths ran).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeepStats {
    /// Non-last chunks that got fresh kept pages (assembled whole).
    pub fresh: u64,
    /// Chunks that continued a kept image (decode only [kw, ws(p0))).
    pub continued: u64,
    /// Continuing chunks whose added blocks did not fit (pages freed, image assembled whole).
    pub continue_failed: u64,
    /// Non-last chunks without a kept image that did not fit (shared scratch).
    pub fresh_failed: u64,
    /// Held images dropped because their next chunk did not continue them (slot, init or position mismatch).
    pub dropped: u64,
    /// Held images evicted for another chunk's pages.
    pub evicted: u64,
}

impl std::fmt::Display for KeepStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "fresh {} continued {} continue_failed {} fresh_failed {} dropped {} evicted {}",
            self.fresh, self.continued, self.continue_failed, self.fresh_failed, self.dropped, self.evicted
        )
    }
}

struct Kept {
    req: u64,
    slot: u32,
    end: usize,
    kw: usize,
    pages: Vec<u32>,
    tick: u64,
}

/// One prefill chunk of a step: request, slot, a slot init in this step (new or resumed sequence), first row p0,
/// KV length l after the chunk, and whether it ends the prompt.
#[derive(Clone, Copy, Debug)]
pub struct KeepChunk {
    pub req: u64,
    pub slot: u32,
    pub init: bool,
    pub p0: usize,
    pub l: usize,
    pub last: bool,
}

/// Where a chunk's image goes: `kw` -1 (assembled whole) or the kept rows (see [`ImageKeep`]); `pages` its kept
/// pages for blocks 0.. of [0, l).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeptImage {
    pub kw: i32,
    pub pages: Vec<u32>,
}

impl ImageKeep {
    pub fn new(pages: usize) -> Self {
        Self { free: (0..pages as u32).rev().collect(), held: Vec::new(), tick: 0, stats: KeepStats::default() }
    }

    pub fn stats(&self) -> KeepStats {
        self.stats
    }

    /// Take `n` free pages, evicting held images (oldest first) as needed; None (nothing evicted or taken) if the
    /// free and held pages together are fewer.
    fn take(&mut self, n: usize) -> Option<Vec<u32>> {
        if self.free.len() + self.held.iter().map(|k| k.pages.len()).sum::<usize>() < n {
            return None;
        }
        while self.free.len() < n {
            let i = (0..self.held.len()).min_by_key(|&i| self.held[i].tick).unwrap();
            let k = self.held.swap_remove(i);
            self.free.extend(k.pages);
            self.stats.evicted += 1;
        }
        Some(self.free.split_off(self.free.len() - n))
    }

    /// The images of a step's prefill chunks (None: the shared scratch, assembled whole). The kept pages of the step
    /// return to the free list after chunks that end their prompt (the next step runs after this one).
    pub fn plan(&mut self, chunks: &[KeepChunk]) -> Vec<Option<KeptImage>> {
        self.tick += 1;
        let blocks = |l: usize| l.div_ceil(PAGE_TOKENS);
        let mut out: Vec<Option<KeptImage>> = vec![None; chunks.len()];
        // Continuing sequences first: they reuse their pages and add the blocks of this chunk.
        let mut cont: Vec<(usize, Kept)> = Vec::new();
        for (i, c) in chunks.iter().enumerate() {
            if let Some(x) = self.held.iter().position(|k| k.req == c.req) {
                let k = self.held.swap_remove(x);
                if k.slot == c.slot && !c.init && k.end == c.p0 {
                    cont.push((i, k));
                } else {
                    self.free.extend(k.pages);
                    self.stats.dropped += 1;
                }
            }
        }
        for (i, mut k) in cont {
            match self.take(blocks(chunks[i].l) - k.pages.len()) {
                Some(more) => {
                    k.pages.extend(more);
                    out[i] = Some(KeptImage { kw: k.kw as i32, pages: k.pages });
                    self.stats.continued += 1;
                }
                None => {
                    self.free.extend(k.pages);
                    self.stats.continue_failed += 1;
                }
            }
        }
        for (i, c) in chunks.iter().enumerate() {
            if out[i].is_none() && !c.last {
                match self.take(blocks(c.l)) {
                    Some(pages) => {
                        out[i] = Some(KeptImage { kw: -1, pages });
                        self.stats.fresh += 1;
                    }
                    None => self.stats.fresh_failed += 1,
                }
            }
        }
        let mut done = Vec::new();
        for (c, o) in chunks.iter().zip(&out) {
            let Some(img) = o else { continue };
            if c.last {
                done.extend_from_slice(&img.pages);
            } else {
                let (kw, pages) = (window_start(c.p0), img.pages.clone());
                self.held.push(Kept { req: c.req, slot: c.slot, end: c.l, kw, pages, tick: self.tick });
            }
        }
        self.free.extend(done);
        out
    }
}

#[cfg(test)]
mod keep_tests {
    use super::*;

    fn ch(req: u64, p0: usize, l: usize, last: bool) -> KeepChunk {
        KeepChunk { req, slot: req as u32, init: p0 == 0, p0, l, last }
    }

    #[test]
    fn chunks_reuse_their_pages() {
        let mut k = ImageKeep::new(100);
        let a = k.plan(&[ch(1, 0, 8192, false)]);
        let a = a[0].clone().unwrap();
        assert_eq!((a.kw, a.pages.len()), (-1, 64));
        let b = k.plan(&[ch(1, 8192, 12000, true)]);
        let b = b[0].clone().unwrap();
        assert_eq!(b.kw, window_start(0) as i32);
        assert_eq!(&b.pages[..64], &a.pages[..]);
        assert_eq!(b.pages.len(), 94);
        // The last chunk returned every page.
        assert_eq!(k.free.len(), 100);
        assert!(k.held.is_empty());
    }

    #[test]
    fn kw_is_the_previous_chunks_window_start() {
        let mut k = ImageKeep::new(1000);
        k.plan(&[ch(7, 0, 8192, false)]);
        k.plan(&[ch(7, 8192, 16384, false)]);
        let c = k.plan(&[ch(7, 16384, 20000, true)]);
        assert_eq!(c[0].as_ref().unwrap().kw, window_start(8192) as i32);
    }

    #[test]
    fn mismatch_and_last_chunks_go_to_the_shared_scratch() {
        let mut k = ImageKeep::new(1000);
        assert_eq!(k.plan(&[ch(1, 0, 4096, true)]), vec![None]);
        k.plan(&[ch(2, 0, 4096, false)]);
        // Resumed (slot init) or not at the previous end: assembled whole, pages freed.
        let r = k.plan(&[KeepChunk { req: 2, slot: 2, init: true, p0: 4096, l: 8192, last: true }]);
        assert_eq!(r, vec![None]);
        assert_eq!(k.free.len(), 1000);
        k.plan(&[ch(3, 0, 4096, false)]);
        let r = k.plan(&[ch(3, 4000, 8192, false)]);
        assert_eq!(r[0].as_ref().unwrap().kw, -1);
    }

    #[test]
    fn absent_images_stay_until_their_pages_are_needed() {
        let mut k = ImageKeep::new(100);
        k.plan(&[ch(1, 0, 6400, false)]); // 50 pages
        k.plan(&[ch(2, 0, 3200, false)]); // 25 pages, 1 still held
        let r = k.plan(&[ch(1, 6400, 7000, false)]); // 1 continues (+5 pages)
        assert_eq!(r[0].as_ref().unwrap().kw, 0);
        // 3 needs 40: 2 (oldest, absent) is evicted.
        let r = k.plan(&[ch(3, 0, 5120, false)]);
        assert_eq!(r[0].as_ref().unwrap().pages.len(), 40);
        assert!(k.held.iter().all(|h| h.req != 2));
        // More than the free and held pages together: shared scratch, and nothing is evicted for it.
        let r = k.plan(&[ch(4, 0, 128 * 101, false)]);
        assert_eq!(r, vec![None]);
        assert_eq!(k.held.len(), 2);
    }

    #[test]
    fn slot_mismatch_alone_drops_the_image() {
        let mut k = ImageKeep::new(100);
        k.plan(&[ch(1, 0, 4096, false)]);
        // Same request, no init, at the previous end, but another slot: not continued.
        let r = k.plan(&[KeepChunk { req: 1, slot: 9, init: false, p0: 4096, l: 8192, last: false }]);
        assert_eq!(r[0].as_ref().unwrap().kw, -1);
        assert_eq!(k.stats().dropped, 1);
        assert_eq!(k.held.len(), 1);
        assert_eq!(k.free.len() + k.held[0].pages.len(), 100);
    }

    #[test]
    fn pages_freed_by_a_failed_continue_reach_the_next_sequence() {
        let mut k = ImageKeep::new(100);
        k.plan(&[ch(1, 0, 60 * 128, false)]); // 60 pages
        k.plan(&[ch(2, 0, 30 * 128, false)]); // 30 pages, 10 free
        // 1 needs 50 more (only 10 free, and 2 is in the step): fails, its 60 pages go free; 2 takes 40 of them.
        let r = k.plan(&[ch(1, 60 * 128, 110 * 128, false), ch(2, 30 * 128, 70 * 128, false)]);
        assert_eq!(r[0], None);
        let b = r[1].as_ref().unwrap();
        assert_eq!((b.kw, b.pages.len()), (window_start(0) as i32, 70));
        assert_eq!(k.stats().continue_failed, 1);
        assert_eq!(k.stats().fresh_failed, 1);
        assert_eq!(k.free.len(), 30);
        assert_eq!(k.held.len(), 1);
    }

    #[test]
    fn an_aborted_image_is_evicted_when_its_pages_are_needed() {
        let mut k = ImageKeep::new(100);
        let a = k.plan(&[ch(1, 0, 80 * 128, false)])[0].clone().unwrap(); // request 1 never returns
        for req in 2..6 {
            let r = k.plan(&[ch(req, 0, 50 * 128, false)]);
            let p = &r[0].as_ref().unwrap().pages;
            assert_eq!(p.len(), 50);
            if req == 2 {
                // The only held image is the oldest: evicted, its pages reused.
                assert!(p.iter().any(|x| a.pages.contains(x)));
                assert!(k.held.iter().all(|h| h.req != 1));
            }
            k.plan(&[ch(req, 50 * 128, 50 * 128 + 1, true)]);
        }
        assert_eq!(k.stats().evicted, 1);
        assert_eq!(k.free.len(), 100);
    }

    #[test]
    fn a_continuing_prompt_larger_than_the_pool_falls_back() {
        let mut k = ImageKeep::new(100);
        k.plan(&[ch(1, 0, 64 * 128, false)]);
        let r = k.plan(&[ch(1, 64 * 128, 128 * 101, false)]);
        assert_eq!(r, vec![None]);
        assert!(k.held.is_empty());
        assert_eq!(k.free.len(), 100);
        let s = k.stats();
        assert_eq!((s.continue_failed, s.fresh_failed), (1, 1));
    }

    /// Free, held and returned pages after every `plan` call of a random sequence of starts, continues, last chunks,
    /// resumes (init), slot changes, position skips and aborts: free and held disjoint and together the pool; returned
    /// images disjoint, of `blocks(l)` pages, held (non-last) or free (last); a continued image is exactly the held
    /// image of the same request, slot and end, extended, with that image's kw.
    #[test]
    fn random_plans_keep_pages_disjoint() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let blocks = |l: usize| l.div_ceil(PAGE_TOKENS);
        for _case in 0..200 {
            let pool = 20 + rnd(200) as usize;
            let mut k = ImageKeep::new(pool);
            // Active requests: (req, slot, progress, prompt length).
            let mut active: Vec<(u64, u32, usize, usize)> = Vec::new();
            let mut next_req = 1u64;
            for _step in 0..60 {
                while active.len() < 5 && rnd(3) > 0 {
                    active.push((next_req, next_req as u32, 0, 1 + rnd(40_000) as usize));
                    next_req += 1;
                }
                let mut chunks = Vec::new();
                let mut abort = Vec::new();
                for (ai, a) in active.iter_mut().enumerate() {
                    match rnd(10) {
                        0 => continue, // absent from this step
                        1 => {
                            abort.push(ai); // aborted: never returns
                            continue;
                        }
                        _ => {}
                    }
                    let mut init = a.2 == 0;
                    match rnd(12) {
                        0 => init = true,           // preempted and resumed at its position
                        1 => a.1 += 1000,           // another slot
                        2 => a.2 = a.2.min(a.3 - 1) / 2, // rewound (position mismatch)
                        _ => {}
                    }
                    let p0 = a.2;
                    let l = (p0 + 1 + rnd(9000) as usize).min(a.3);
                    chunks.push(KeepChunk { req: a.0, slot: a.1, init, p0, l, last: l == a.3 });
                    a.2 = l;
                }
                let before: Vec<(u64, u32, usize, usize, Vec<u32>)> =
                    k.held.iter().map(|h| (h.req, h.slot, h.end, h.kw, h.pages.clone())).collect();
                let out = k.plan(&chunks);
                assert_eq!(out.len(), chunks.len());
                let mut seen = vec![0u8; pool];
                for &p in &k.free {
                    seen[p as usize] += 1;
                }
                for h in &k.held {
                    for &p in &h.pages {
                        seen[p as usize] += 1;
                    }
                }
                assert!(seen.iter().all(|&c| c == 1), "free and held pages are not a partition of the pool");
                let mut ret = vec![false; pool];
                for (c, o) in chunks.iter().zip(&out) {
                    let Some(img) = o else { continue };
                    assert!(!c.last || img.kw >= 0, "a last chunk only uses kept pages it continues");
                    assert_eq!(img.pages.len(), blocks(c.l));
                    for &p in &img.pages {
                        assert!(!std::mem::replace(&mut ret[p as usize], true), "page {p} in two images");
                    }
                    if c.last {
                        assert!(img.pages.iter().all(|p| k.free.contains(p)));
                    } else {
                        let h = k.held.iter().find(|h| h.req == c.req).expect("held");
                        assert_eq!(h.pages, img.pages);
                        assert_eq!((h.end, h.kw, h.slot), (c.l, window_start(c.p0), c.slot));
                    }
                    if img.kw >= 0 {
                        let b = before.iter().find(|b| b.0 == c.req).expect("continued image was held");
                        assert!(b.1 == c.slot && b.2 == c.p0 && !c.init);
                        assert_eq!(img.kw, b.3 as i32);
                        assert_eq!(&img.pages[..b.4.len()], &b.4[..]);
                    }
                }
                for ai in abort.into_iter().rev() {
                    active.swap_remove(ai);
                }
                active.retain(|a| a.2 < a.3);
            }
        }
    }
}
