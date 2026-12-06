// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Memory plan: after weights and step workspace are allocated, split the remaining device memory (within the
//! utilization budget) into GDN sequence slots, the GDN checkpoint pool and the paged KV pools.

use std::fmt;

use q36k as qk;

use crate::config::*;

/// Bytes of one GDN working slot over all 30 layers (SSM + conv window + pending verify record).
pub const SLOT_LAYER_BYTES: usize = qk::gdn::SSM_BYTES + qk::gdn::CONV_BYTES + qk::gdn::PEND_BYTES;
pub const SLOT_BYTES: usize = GDN_LAYERS * SLOT_LAYER_BYTES;
/// Checkpoint per layer: SSM + conv rows 0..2.
pub const CKPT_CONV_BYTES: usize = 3 * GDN_CONV_DIM * 2;
pub const CKPT_LAYER_BYTES: usize = qk::gdn::SSM_BYTES + CKPT_CONV_BYTES;
pub const CKPT_BYTES: usize = GDN_LAYERS * CKPT_LAYER_BYTES;
/// KV pools: 10 target layers + the MTP layer.
pub const KV_POOLS: usize = ATTN_LAYERS + 1;

/// RubiKV (`--kv-format rubikv`) window pages a sequence slot is planned with (the window's 8 blocks, the partial one
/// and the blocks a step writes).
pub const RK_WIN_PAGES_PER_SLOT: usize = 11;

/// Per-page bytes of the KV pools and the per-slot / per-checkpoint state of the configured KV formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvSizes {
    /// Bytes per page of each target pool (`--kv-dtype fp8_k8v4pt_single`: the K pool, attn::K8_PAGE_BYTES).
    pub target_page: usize,
    /// Bytes per page of the MTP pool (`--mtp-kv nvfp4` with RubiKV or the single store: attn::KV4_PAGE_BYTES; with
    /// FP8 target pages the NVFP4 MTP pages keep the FP8 page stride, as the FP8 format's plan always had).
    pub mtp_page: usize,
    /// One sequence slot (GDN state of every layer; RubiKV: + the sinks of every target layer).
    pub slot: usize,
    /// One checkpoint (GDN state of every layer; RubiKV: + the sinks of every target layer).
    pub ckpt: usize,
    /// One window page over all target layers (RubiKV; 0 otherwise).
    pub win_page: usize,
    /// One page of the FP4-V side pools over all target layers (`--kv-dtype fp8_k8v4pt` / `fp8_k8v4pt_single`:
    /// attn::V4PT_PAGE_BYTES per layer, same page ids as the target pools; 0 otherwise).
    pub v4_page: usize,
}

impl KvSizes {
    /// `compressed` Some(page bytes) (`--kv-format rubikv`: attn::RK_PAGE_BYTES): compressed target pages,
    /// per-slot / per-checkpoint sinks, FP8 window pages and (`mtp_kv4`) the NVFP4 MTP page stride. FP8 target KV:
    /// every pool 128 KiB pages, the GDN slot and checkpoint; `v4` (`--kv-dtype fp8_k8v4pt*`, FP8 target KV only):
    /// + the FP4-V side pools per page; `k_only` (with `v4`: `--kv-dtype fp8_k8v4pt_single`): target pools of K only
    /// (attn::K8_PAGE_BYTES) and (`mtp_kv4`) the NVFP4 MTP page stride.
    pub fn new(mtp_kv4: bool, compressed: Option<usize>, v4: bool, k_only: bool) -> Self {
        let rubikv = compressed.is_some();
        assert!(!(rubikv && v4), "RubiKV and FP4-V side pools exclude each other");
        assert!(v4 || !k_only, "K-only target pools need the FP4-V side pools");
        let sinks = if rubikv { ATTN_LAYERS * qk::attn::RK_SINK_BYTES } else { 0 };
        let target_page = match compressed {
            Some(b) => b,
            None if k_only => qk::attn::K8_PAGE_BYTES,
            None => KV_PAGE_BYTES,
        };
        Self {
            target_page,
            mtp_page: if (rubikv || k_only) && mtp_kv4 { qk::attn::KV4_PAGE_BYTES } else { KV_PAGE_BYTES },
            slot: SLOT_BYTES + sinks,
            ckpt: CKPT_BYTES + sinks,
            win_page: if rubikv { ATTN_LAYERS * KV_PAGE_BYTES } else { 0 },
            v4_page: if v4 { ATTN_LAYERS * qk::attn::V4PT_PAGE_BYTES } else { 0 },
        }
    }
    /// Page bytes of pool `l` (0..10 target, 10 = MTP).
    pub fn pool_page(&self, l: usize) -> usize {
        if l < ATTN_LAYERS {
            self.target_page
        } else {
            self.mtp_page
        }
    }
    /// One page id over all pools (the host tier's unit: pool `l` at [`KvSizes::pool_offset`], then the FP4-V side
    /// pools at [`KvSizes::v4_offset`]).
    pub fn page_all(&self) -> usize {
        ATTN_LAYERS * self.target_page + self.mtp_page + self.v4_page
    }
    pub fn pool_offset(&self, l: usize) -> usize {
        l.min(ATTN_LAYERS) * self.target_page
    }
    /// Offset of the FP4-V side pools (target layer l at + l * attn::V4PT_PAGE_BYTES) in a host-tier page.
    pub fn v4_offset(&self) -> usize {
        ATTN_LAYERS * self.target_page + self.mtp_page
    }
}

/// Pool audit at startup: every pool `l` (base `bases[l]`, `pages` pages of [`KvSizes::pool_page`]) lies inside one
/// of the allocations `allocs` (start address, bytes) and no two pools overlap. Returns the total pool bytes.
pub fn audit_pools(bases: &[u64], sizes: &KvSizes, pages: usize, allocs: &[(u64, usize)]) -> anyhow::Result<usize> {
    let mut spans: Vec<(u64, u64, usize)> =
        bases.iter().enumerate().map(|(l, &b)| (b, b + (pages * sizes.pool_page(l)) as u64, l)).collect();
    for &(a, e, l) in &spans {
        anyhow::ensure!(
            allocs.iter().any(|&(s, n)| a >= s && e <= s + n as u64),
            "KV pool {l} [{a:#x}, {e:#x}) outside its allocation"
        );
    }
    spans.sort_unstable();
    for w in spans.windows(2) {
        anyhow::ensure!(w[0].1 <= w[1].0, "KV pools {} and {} overlap", w[0].2, w[1].2);
    }
    Ok(spans.iter().map(|&(a, e, _)| (e - a) as usize).sum())
}

#[derive(Clone, Debug)]
pub struct MemPlan {
    pub total: usize,
    pub budget: usize,
    pub weights: usize,
    pub workspace: usize,
    pub reserve: usize,
    /// Decode graphs pre-captured at start (planned bytes).
    pub graphs: usize,
    pub slots: usize,
    pub ckpts: usize,
    pub kv_pages: usize,
    /// RubiKV window pages (0 without).
    pub win_pages: usize,
    pub host_kv_pages: usize,
    pub host_ckpts: usize,
    pub sizes: KvSizes,
}

impl MemPlan {
    /// `free_now` = device free bytes after weights and workspace. `reserve` covers lazily captured CUDA graphs and
    /// allocator slack; `graphs` the decode graphs pre-captured at start (estimate). `ckpt_fraction` of
    /// the device cache memory and `host_ckpt_fraction` of the `host_bytes` pinned host tier go to GDN checkpoints,
    /// the rest to KV pages. The checkpoint counts are those of the FP8 KV format's sizes whatever `sizes` (formats
    /// with larger slots or checkpoints keep the checkpoint count and give up KV pages). Formats with window pages
    /// (`sizes.win_page` > 0) get [`RK_WIN_PAGES_PER_SLOT`] per slot plus `win_per_ckpt` per device checkpoint.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        total: usize,
        free_now: usize,
        util: f64,
        weights: usize,
        workspace: usize,
        reserve: usize,
        graphs: usize,
        slots: usize,
        ckpt_fraction: f64,
        host_bytes: usize,
        host_ckpt_fraction: f64,
        sizes: KvSizes,
        win_per_ckpt: f64,
    ) -> anyhow::Result<Self> {
        let budget = (total as f64 * util) as usize;
        let used = total - free_now;
        let avail = budget
            .saturating_sub(used + graphs)
            .min(free_now.saturating_sub(reserve + graphs));
        let slot_bytes = slots * sizes.slot;
        anyhow::ensure!(
            avail > slot_bytes,
            "no memory for {slots} sequence slots ({avail} bytes available)"
        );
        let cache = avail - slot_bytes;
        let ckpts = ((avail.saturating_sub(slots * SLOT_BYTES) as f64 * ckpt_fraction) as usize / CKPT_BYTES).max(slots);
        let win_pages = if sizes.win_page > 0 {
            slots * RK_WIN_PAGES_PER_SLOT + (ckpts as f64 * win_per_ckpt) as usize
        } else {
            0
        };
        anyhow::ensure!(
            cache > ckpts * sizes.ckpt + win_pages * sizes.win_page,
            "no memory for {ckpts} checkpoints and {win_pages} window pages"
        );
        let kv_pages = (cache - ckpts * sizes.ckpt - win_pages * sizes.win_page) / sizes.page_all();
        anyhow::ensure!(kv_pages >= 64, "only {kv_pages} KV pages fit");
        // Window pages live on the device only, so checkpoints that read them never go to the host tier.
        let host_ckpts = if sizes.win_page > 0 {
            0
        } else {
            ((host_bytes as f64 * host_ckpt_fraction) as usize / CKPT_BYTES).min(host_bytes / sizes.ckpt)
        };
        let host_kv_pages = (host_bytes - host_ckpts * sizes.ckpt) / sizes.page_all();
        Ok(Self {
            total,
            budget,
            weights,
            workspace,
            reserve,
            graphs,
            slots,
            ckpts,
            kv_pages,
            win_pages,
            host_kv_pages,
            host_ckpts,
            sizes,
        })
    }
}

impl fmt::Display for MemPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let g = |b: usize| b as f64 / (1u64 << 30) as f64;
        write!(
            f,
            "HBM {:.1} GiB, budget {:.1} GiB: weights {:.2} GiB, workspace {:.2} GiB, reserve {:.2} GiB, \
             decode graphs {:.2} GiB, slots {} x {:.1} MiB = {:.2} GiB, checkpoints {} x {:.1} MiB = {:.2} GiB, \
             KV pages {} x {:.3} MiB (target {} B, MTP {} B per layer) = {:.2} GiB ({} tokens), window pages {} x \
             {:.2} MiB = {:.2} GiB; host: {} KV pages + {} ckpts",
            g(self.total),
            g(self.budget),
            g(self.weights),
            g(self.workspace),
            g(self.reserve),
            g(self.graphs),
            self.slots,
            self.sizes.slot as f64 / (1 << 20) as f64,
            g(self.slots * self.sizes.slot),
            self.ckpts,
            self.sizes.ckpt as f64 / (1 << 20) as f64,
            g(self.ckpts * self.sizes.ckpt),
            self.kv_pages,
            self.sizes.page_all() as f64 / (1 << 20) as f64,
            self.sizes.target_page,
            self.sizes.mtp_page,
            g(self.kv_pages * self.sizes.page_all()),
            self.kv_pages * PAGE_TOKENS,
            self.win_pages,
            self.sizes.win_page as f64 / (1 << 20) as f64,
            g(self.win_pages * self.sizes.win_page),
            self.host_kv_pages,
            self.host_ckpts
        )
    }
}
