// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Paged-KV block manager + content-addressed prefix cache + GDN checkpoints + host offload tier.
//!
//! The cache is a tree of full 128-token blocks keyed by their chain hash (a node's parent is the block before
//! it, so every cached path is a prefix). A node may hold a device page, a host page, or both, and optionally a
//! GDN checkpoint (state after the node's last token) on device and/or host.
//!
//! Reference counts:
//! * device page: one per sequence page table that contains it, plus one if a tree node owns it. A page whose
//!   only reference is its node is evictable. Pages a sequence computed while an identical node already had a
//!   device page stay private to that sequence.
//! * device checkpoint: one if a node owns it, plus one per pin (pending save, pending restore).
//!
//! Eviction (device KV): unreferenced pages, uncovered first (no checkpoint at or below the node, so the KV
//! can never produce a hit), then by rank: (`prio`, tick), `prio` set by the [`EvictOrder`] when a path is touched
//! (0 for LRU, so the tick decides). Paths are touched leaf-to-root and a prefix never ranks below its tail, so
//! every order evicts tails first. A covered victim without a host copy is copied to host in `pre_ops` (on the
//! compute stream) when the host tier has room or holds lower-ranked data (normally the background backup already
//! copied it); otherwise the node and its subtree are dropped.
//!
//! Eviction (device checkpoints): preferred victims first (marked superseded by the scheduler, or a deeper
//! checkpoint exists below it and it has no reuse credit), then least recently used. Preferred victims without a
//! host copy are dropped; ordinary ones follow the KV rule.
//!
//! Host tier: same rank as device KV (checkpoints: LRU by their tick); an entry is replaced only by higher-ranked
//! data. Background backups (`post_ops`, D2H overlapping later steps) cover the lowest-ranked ordinary device
//! victims, at least twice their recent eviction rate per plan, and never replace the host copy of a device page /
//! checkpoint that is itself evictable (it leaves the device first and then needs that copy).
//!
//! Dies (`CacheConfig::die_split_page`): device pages `[0, split)` live in die 0's memory, the rest in die 1's.
//! Placement is striped by block position: block `i` of a sequence (node depth `i + 1`) belongs on die `i % 2`, so
//! every decode step reads half its KV from each die, and a cached block, always at the same position, stays put.
//! A page for die `d` comes from `d`'s free pages, then `d`'s own lowest-ranked KV victim (per-die eviction set),
//! and only when `d` has neither, from the other die's free pages (a "spill", counted in
//! `CacheStats::kv_die_spills`: still correct, the page is read across the die link) or the global victim. With one
//! die, allocation is exactly the single free list + global victim order.
//!
//! Window pages (`CacheConfig::num_win_pages` > 0; q36-engine `--kv-format rubikv`): a compressed KV format whose
//! newest keys stay in an FP8 copy (the window: keys [ws(p), p) of a step whose first row is p, [`window_start`])
//! keeps that copy in window pages, one per block, of their own pool (die striping as KV pages). A sequence holds
//! the window pages of the blocks it reads or writes; a node holds the window page of its block while a device
//! checkpoint whose hit reads that block exists (`wcover` > 0: a hit at block boundary B reads blocks
//! [ws(B) / 128, B)). Window pages nothing needs are freed at once, so the window store holds exactly the windows
//! of resumable checkpoints and of resident sequences, shared by reference (a decode checkpoint and the prompt tail
//! of the same sequence share most blocks). A window page is written only while its block is at or after the
//! first row of one sequence's step (private to it), never once a node holds it. When the pool is empty, device
//! checkpoints are evicted in their usual order until one frees a page. Checkpoints then never go to the host tier
//! (`num_host_ckpts` must be 0); host KV pages are unaffected.

use std::collections::BTreeSet;

use crate::hash::{BlockHash, FastMap};
use crate::plan::{CacheOp, EvictOrder};

pub(crate) type NodeId = u32;

pub(crate) struct IdPool {
    free: Vec<u32>,
    total: u32,
}

impl IdPool {
    fn new(n: u32) -> Self {
        Self {
            free: (0..n).rev().collect(),
            total: n,
        }
    }
    fn alloc(&mut self) -> Option<u32> {
        self.free.pop()
    }
    fn release(&mut self, id: u32) {
        debug_assert!(id < self.total && !self.free.contains(&id));
        self.free.push(id);
    }
    fn free_count(&self) -> u32 {
        self.free.len() as u32
    }
}

/// Device pages `0..total`, one free list per die: ids below `split` are die 0's (`split == total`: one die). Each
/// list pops its lowest id first, so one die allocates in exactly the order of a single [`IdPool`].
struct Pages {
    free: [Vec<u32>; 2],
    total: u32,
    split: u32,
}

impl Pages {
    fn new(total: u32, split: u32) -> Self {
        let split = if split == 0 || split >= total { total } else { split };
        Self {
            free: [(0..split).rev().collect(), (split..total).rev().collect()],
            total,
            split,
        }
    }
    fn two_dies(&self) -> bool {
        self.split < self.total
    }
    fn die_of(&self, page: u32) -> u8 {
        u8::from(page >= self.split)
    }
    fn alloc(&mut self, die: u8) -> Option<u32> {
        self.free[die as usize].pop()
    }
    fn release(&mut self, page: u32) {
        let l = &mut self.free[self.die_of(page) as usize];
        debug_assert!(page < self.total && !l.contains(&page));
        l.push(page);
    }
    fn free_count(&self) -> u32 {
        (self.free[0].len() + self.free[1].len()) as u32
    }
}

/// Die of block position `block` (0-based index in a sequence's page table) under striped placement.
pub(crate) fn block_die(block: usize) -> u8 {
    (block & 1) as u8
}

/// Window of the compressed KV format with window pages (q36k include/q36k/attn.h ws(p)): a step whose first row of
/// a sequence is at position `p` reads keys [ws(p), p) from the FP8 window, ws(p) = 64 max(0, floor((p + 1) / 64) -
/// 16) (the newest 16 units of 64 keys plus the partial one).
pub fn window_start(p: u32) -> u32 {
    64 * ((p + 1) / 64).saturating_sub(16)
}

/// No window page (`SeqWork::win_pages`).
pub const WIN_NONE: u32 = u32::MAX;

struct Ck {
    gpu: Option<u32>,
    gpu_ready: bool,
    host: Option<u32>,
    host_ready: bool,
    /// Reuse credit: restores served, plus 1 for anchors (prompt tails, branch points).
    hits: u32,
    restores: u32,
    /// A request restored from here and then checkpointed deeper on the same path; evicted first unless
    /// restored again.
    superseded: bool,
    tick: u64,
    /// Saved during decode (subject to superseded-drop).
    decode: bool,
    /// Request that saved it.
    creator: u64,
}

/// KV eviction rank (lowest first): (`Node::prio`, tick).
type Rank = (u64, u64);

#[derive(Default, Clone, Copy, PartialEq)]
struct Keys {
    /// (class, rank, die of the page)
    kv: Option<(u8, Rank, u8)>,
    host: Option<Rank>,
    ck: Option<(u8, u64)>,
    ck_host: Option<u64>,
}

struct Node {
    hash: BlockHash,
    parent: Option<NodeId>,
    children: Vec<NodeId>,
    gpu: Option<u32>,
    gpu_ready: bool,
    host: Option<u32>,
    host_ready: bool,
    /// Excluded from host eviction while an admission is loading its path.
    protect: u32,
    /// Checkpoints in this node's subtree, itself included.
    cover: u32,
    tick: u64,
    /// Rank set by the eviction order at the last touch (0 for LRU); never below a child's.
    prio: u64,
    /// Blocks from the root, itself included.
    depth: u32,
    ck: Option<Ck>,
    keys: Keys,
    /// Window page of this block (window pages on), held while `wcover` > 0.
    win: Option<u32>,
    /// Device checkpoints whose hit reads this block's window (this node or up to `win_span` - 1 levels below).
    wcover: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CacheStats {
    pub kv_to_host: u64,
    pub kv_from_host: u64,
    pub ckpt_to_host: u64,
    pub ckpt_from_host: u64,
    /// Of `kv_to_host` / `ckpt_to_host`: copies made at eviction (pre_ops) because no backup existed yet.
    pub kv_evict_copies: u64,
    pub ckpt_evict_copies: u64,
    /// Device KV pages dropped without a host copy (node removed).
    pub kv_dropped: u64,
    /// Checkpoints dropped from every tier.
    pub ckpt_dropped: u64,
    pub ckpt_superseded_dropped: u64,
    /// Device pages allocated on the other die than their block position's (two dies only).
    pub kv_die_spills: u64,
    /// Window pages allocated on the other die than their block's.
    pub win_die_spills: u64,
    /// Device checkpoints evicted to free a window page.
    pub win_ckpt_evictions: u64,
}

/// Device-side ops produced while building one plan.
#[derive(Default)]
pub(crate) struct Ops {
    pub pre: Vec<CacheOp>,
    pub post: Vec<CacheOp>,
}

pub(crate) struct Cache {
    nodes: Vec<Option<Node>>,
    free_nodes: Vec<NodeId>,
    map: FastMap<BlockHash, NodeId>,
    pages: Pages,
    page_refs: Vec<u32>,
    page_node: Vec<Option<NodeId>>,
    ckpts: IdPool,
    ckpt_refs: Vec<u32>,
    ckpt_node: Vec<Option<NodeId>>,
    host_pages: IdPool,
    host_ckpts: IdPool,
    kv_evict: BTreeSet<(u8, Rank, NodeId)>,
    /// `kv_evict` split by the die of the page (maintained only with two dies).
    kv_evict_die: [BTreeSet<(u8, Rank, NodeId)>; 2],
    host_evict: BTreeSet<(Rank, NodeId)>,
    ck_evict: BTreeSet<(u8, u64, NodeId)>,
    ck_host_evict: BTreeSet<(u64, NodeId)>,
    tick: u64,
    order: EvictOrder,
    /// `EvictOrder::Cost`: rank of the last KV victim (GreedyDual inflation level).
    level: u64,
    /// Nodes with copies issued in the current plan; marked ready at `commit`.
    pending: Vec<(NodeId, BlockHash)>,
    /// Ordinary (class 1) device KV / checkpoint victims since the last `backup` call, and their per-plan moving
    /// averages: the eviction rate the background backup has to keep ahead of.
    kv_victims: u32,
    ck_victims: u32,
    kv_victim_rate: f64,
    ck_victim_rate: f64,
    pub stats: CacheStats,
    /// Window pages (module doc); total 0: off.
    win: Pages,
    win_refs: Vec<u32>,
    page_size: u32,
}

impl Cache {
    /// `die_split`: device pages below it are on die 0, the rest on die 1 (0 or `>= num_pages`: one die).
    pub fn new(
        num_pages: u32,
        die_split: u32,
        num_ckpts: u32,
        num_host_pages: u32,
        num_host_ckpts: u32,
        order: EvictOrder,
    ) -> Self {
        Self {
            nodes: Vec::new(),
            free_nodes: Vec::new(),
            map: FastMap::default(),
            pages: Pages::new(num_pages, die_split),
            page_refs: vec![0; num_pages as usize],
            page_node: vec![None; num_pages as usize],
            ckpts: IdPool::new(num_ckpts),
            ckpt_refs: vec![0; num_ckpts as usize],
            ckpt_node: vec![None; num_ckpts as usize],
            host_pages: IdPool::new(num_host_pages),
            host_ckpts: IdPool::new(num_host_ckpts),
            kv_evict: BTreeSet::new(),
            kv_evict_die: [BTreeSet::new(), BTreeSet::new()],
            host_evict: BTreeSet::new(),
            ck_evict: BTreeSet::new(),
            ck_host_evict: BTreeSet::new(),
            tick: 0,
            order,
            level: 0,
            pending: Vec::new(),
            kv_victims: 0,
            ck_victims: 0,
            kv_victim_rate: 0.0,
            ck_victim_rate: 0.0,
            stats: CacheStats::default(),
            win: Pages::new(0, 0),
            win_refs: Vec::new(),
            page_size: 128,
        }
    }

    /// Turns window pages on: `num` pages, `[0, split)` on die 0 (0: one die), blocks of `page_size` tokens. Before
    /// any other use.
    pub fn set_window(&mut self, num: u32, split: u32, page_size: u32) {
        assert!(self.nodes.is_empty() && self.host_ckpts.total == 0, "window pages need a fresh cache, no host ckpts");
        self.win = Pages::new(num, split);
        self.win_refs = vec![0; num as usize];
        self.page_size = page_size;
    }

    fn n(&self, id: NodeId) -> &Node {
        self.nodes[id as usize].as_ref().expect("live node")
    }
    fn nm(&mut self, id: NodeId) -> &mut Node {
        self.nodes[id as usize].as_mut().expect("live node")
    }
    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    pub fn alive(&self, id: NodeId, hash: BlockHash) -> bool {
        matches!(self.nodes.get(id as usize), Some(Some(n)) if n.hash == hash)
    }
    pub fn node_of(&self, hash: BlockHash) -> Option<NodeId> {
        self.map.get(&hash).copied()
    }
    pub fn gpu_page(&self, id: NodeId) -> Option<u32> {
        self.n(id).gpu
    }
    pub fn has_ckpt(&self, id: NodeId) -> bool {
        self.n(id)
            .ck
            .as_ref()
            .is_some_and(|c| c.gpu.is_some() || c.host.is_some())
    }
    pub fn ckpt_gpu(&self, id: NodeId) -> Option<u32> {
        self.n(id).ck.as_ref().and_then(|c| c.gpu)
    }
    pub fn ckpt_is_decode_unshared(&self, id: NodeId) -> bool {
        self.n(id).ck.as_ref().is_some_and(|c| {
            c.decode && c.hits == 0 && c.gpu.is_none_or(|g| self.ckpt_refs[g as usize] <= 1)
        })
    }

    // ---- accounting -------------------------------------------------------------------------------------
    pub fn free_pages(&self) -> u32 {
        self.pages.free_count()
    }
    pub fn evictable_pages(&self) -> u32 {
        self.kv_evict.len() as u32
    }
    pub fn free_ckpts(&self) -> u32 {
        self.ckpts.free_count()
    }
    pub fn evictable_ckpts(&self) -> u32 {
        self.ck_evict.len() as u32
    }
    pub fn used_host_pages(&self) -> u32 {
        self.host_pages.total - self.host_pages.free_count()
    }
    pub fn used_host_ckpts(&self) -> u32 {
        self.host_ckpts.total - self.host_ckpts.free_count()
    }
    pub fn used_ckpts(&self) -> u32 {
        self.ckpts.total - self.ckpts.free_count()
    }
    #[cfg(test)]
    pub fn num_nodes(&self) -> usize {
        self.map.len()
    }
    #[cfg(test)]
    pub fn page_refcount(&self, page: u32) -> u32 {
        self.page_refs[page as usize]
    }
    /// Is the node's device page (if any) usable by this plan's forward?
    pub fn gpu_ready(&self, id: NodeId) -> bool {
        let n = self.n(id);
        n.gpu.is_some() && n.gpu_ready
    }

    // ---- window pages (module doc) --------------------------------------------------------------------
    pub fn win_on(&self) -> bool {
        self.win.total > 0
    }
    pub fn free_win(&self) -> u32 {
        self.win.free_count()
    }
    /// First window block of a hit at block boundary `blocks` (a node of that depth): it reads blocks
    /// [win_lo, blocks).
    pub fn win_lo(&self, blocks: u32) -> u32 {
        window_start(blocks * self.page_size) / self.page_size
    }
    pub fn ref_win(&mut self, w: u32) {
        self.win_refs[w as usize] += 1;
    }
    pub fn unref_win(&mut self, w: u32) {
        let r = &mut self.win_refs[w as usize];
        *r -= 1;
        if *r == 0 {
            self.win.release(w);
        }
    }

    /// A fresh window page with refcount 1 (the caller's) for a block on die `die`: a free page of that die, then of
    /// the other (a spill), then device checkpoints evicted in their order until one frees a page. None when no
    /// checkpoint is left to evict.
    pub fn alloc_win(&mut self, ops: &mut Ops, die: u8) -> Option<u32> {
        let two = self.win.two_dies();
        let die = if two { die } else { 0 };
        loop {
            let mut w = self.win.alloc(die);
            if w.is_none() && two {
                w = self.win.alloc(1 - die);
                if w.is_some() {
                    self.stats.win_die_spills += 1;
                }
            }
            if let Some(w) = w {
                self.win_refs[w as usize] = 1;
                return Some(w);
            }
            if !self.evict_ck(ops) {
                return None;
            }
            self.stats.win_ckpt_evictions += 1;
        }
    }

    /// A device checkpoint now exists at node `id`: the nodes of the blocks its hit reads take window pages from
    /// `pages` (blocks [win_lo(depth), depth) in order) unless they hold one already.
    fn win_cover(&mut self, id: NodeId, pages: &[u32]) {
        let d = self.n(id).depth;
        assert_eq!(pages.len() as u32, d - self.win_lo(d), "window pages of a checkpoint at block {d}");
        let mut cur = Some(id);
        for &w in pages.iter().rev() {
            let n = self.nm(cur.expect("window block node"));
            n.wcover += 1;
            let take = n.win.is_none();
            if take {
                n.win = Some(w);
            }
            cur = n.parent;
            if take {
                assert!(w != WIN_NONE, "missing window page of a checkpoint at block {d}");
                self.ref_win(w);
            }
        }
    }

    /// The device checkpoint at node `id` goes: its window blocks' nodes drop pages no other checkpoint needs.
    fn win_uncover(&mut self, id: NodeId) {
        let d = self.n(id).depth;
        let mut cur = Some(id);
        for _ in self.win_lo(d)..d {
            let n = self.nm(cur.expect("window block node"));
            n.wcover -= 1;
            let gone = if n.wcover == 0 { n.win.take() } else { None };
            cur = n.parent;
            if let Some(w) = gone {
                self.unref_win(w);
            }
        }
    }

    /// Window pages of a hit at node `id` (blocks [win_lo(depth), depth) in order; not referenced for the caller).
    pub fn node_wins(&self, id: NodeId) -> Vec<u32> {
        let d = self.n(id).depth;
        let mut v = Vec::with_capacity((d - self.win_lo(d)) as usize);
        let mut cur = Some(id);
        for _ in self.win_lo(d)..d {
            let n = self.n(cur.expect("window block node"));
            v.push(n.win.expect("window page of a resumable checkpoint"));
            cur = n.parent;
        }
        v.reverse();
        v
    }

    // ---- eviction-set maintenance ----------------------------------------------------------------------
    /// Eviction-set keys of a node, from its current state.
    fn keys_of(&self, n: &Node) -> Keys {
        let kv = match n.gpu {
            Some(p) if n.gpu_ready && self.page_refs[p as usize] == 1 => {
                Some((u8::from(n.cover > 0), (n.prio, n.tick), self.pages.die_of(p)))
            }
            _ => None,
        };
        // A host copy that is the source of an in-flight load, or on a path being admitted, stays.
        let host = (n.host.is_some()
            && n.host_ready
            && n.protect == 0
            && (n.gpu.is_none() || n.gpu_ready))
            .then_some((n.prio, n.tick));
        let (ck, ck_host) = match &n.ck {
            None => (None, None),
            Some(c) => {
                let ck = match c.gpu {
                    Some(g) if c.gpu_ready && self.ckpt_refs[g as usize] == 1 => Some((
                        u8::from(!(c.superseded || (n.cover > 1 && c.hits == 0))),
                        c.tick,
                    )),
                    _ => None,
                };
                let ck_host = (c.host.is_some()
                    && c.host_ready
                    && n.protect == 0
                    && (c.gpu.is_none() || c.gpu_ready))
                    .then_some(c.tick);
                (ck, ck_host)
            }
        };
        Keys {
            kv,
            host,
            ck,
            ck_host,
        }
    }

    fn refresh(&mut self, id: NodeId) {
        let n = self.n(id);
        let new = self.keys_of(n);
        let old = n.keys;
        if old == new {
            return;
        }
        if let Some((c, t, d)) = old.kv {
            self.kv_evict.remove(&(c, t, id));
            if self.pages.two_dies() {
                self.kv_evict_die[d as usize].remove(&(c, t, id));
            }
        }
        if let Some(t) = old.host {
            self.host_evict.remove(&(t, id));
        }
        if let Some((c, t)) = old.ck {
            self.ck_evict.remove(&(c, t, id));
        }
        if let Some(t) = old.ck_host {
            self.ck_host_evict.remove(&(t, id));
        }
        if let Some((c, t, d)) = new.kv {
            self.kv_evict.insert((c, t, id));
            if self.pages.two_dies() {
                self.kv_evict_die[d as usize].insert((c, t, id));
            }
        }
        if let Some(t) = new.host {
            self.host_evict.insert((t, id));
        }
        if let Some((c, t)) = new.ck {
            self.ck_evict.insert((c, t, id));
        }
        if let Some(t) = new.ck_host {
            self.ck_host_evict.insert((t, id));
        }
        self.nm(id).keys = new;
    }

    fn add_cover(&mut self, from: NodeId, delta: i64) {
        let mut cur = Some(from);
        while let Some(id) = cur {
            let n = self.nm(id);
            let old = n.cover;
            n.cover = (old as i64 + delta) as u32;
            let new = n.cover;
            cur = n.parent;
            // The eviction keys see the cover only as cover > 0 (KV class) and cover > 1 (checkpoint class): on a
            // deep path most ancestors stay above both and need no refresh. `from` itself is always refreshed (its
            // caller just attached or dropped its checkpoint).
            if id == from || old.min(new) <= 1 {
                self.refresh(id);
            }
        }
    }

    /// Marks a path used: leaf first, so prefixes end up newer than their tails. `gap`: the session's observed
    /// return gap in ticks (`EvictOrder::IdleGap`).
    pub fn touch_path(&mut self, leaf: NodeId, gap: u64) {
        let order = self.order;
        let base = match order {
            EvictOrder::Lru => None,
            EvictOrder::IdleGap => Some(gap),
            EvictOrder::Cost => Some(self.level + cost(self.n(leaf).depth)),
        };
        let mut floor = 0;
        let mut cur = Some(leaf);
        while let Some(id) = cur {
            let t = self.next_tick();
            let n = self.nm(id);
            n.tick = t;
            if let Some(b) = base {
                let p = if order == EvictOrder::IdleGap { t + b } else { b };
                n.prio = n.prio.max(p).max(floor);
                floor = n.prio;
            }
            cur = n.parent;
            self.refresh(id);
        }
    }

    /// Current tick (cache touches so far): the clock of `EvictOrder::IdleGap`.
    pub fn now(&self) -> u64 {
        self.tick
    }

    /// Tick of the node's last touch.
    pub fn last_touch(&self, id: NodeId) -> u64 {
        self.n(id).tick
    }

    pub fn set_protect(&mut self, id: NodeId, on: bool) {
        let n = self.nm(id);
        if on {
            n.protect += 1;
        } else {
            n.protect -= 1;
        }
        self.refresh(id);
    }

    // ---- pages ----------------------------------------------------------------------------------------
    pub fn ref_page(&mut self, page: u32) {
        self.page_refs[page as usize] += 1;
        if let Some(id) = self.page_node[page as usize] {
            self.refresh(id);
        }
    }

    pub fn unref_page(&mut self, page: u32) {
        let r = &mut self.page_refs[page as usize];
        *r -= 1;
        if *r == 0 {
            debug_assert!(self.page_node[page as usize].is_none());
            self.pages.release(page);
        } else if let Some(id) = self.page_node[page as usize] {
            self.refresh(id);
        }
    }

    /// A fresh device page with refcount 1 (the caller's) for die `die` (ignored with one die), evicting if needed;
    /// see the module doc for the spill order.
    pub fn alloc_page(&mut self, ops: &mut Ops, die: u8) -> Option<u32> {
        if !self.pages.two_dies() {
            loop {
                if let Some(p) = self.pages.alloc(0) {
                    self.page_refs[p as usize] = 1;
                    return Some(p);
                }
                if !self.evict_kv(ops, None) {
                    return None;
                }
            }
        }
        loop {
            if let Some(p) = self.pages.alloc(die) {
                self.page_refs[p as usize] = 1;
                return Some(p);
            }
            if self.evict_kv(ops, Some(die)) {
                continue;
            }
            if let Some(p) = self.pages.alloc(1 - die) {
                self.page_refs[p as usize] = 1;
                self.stats.kv_die_spills += 1;
                return Some(p);
            }
            if !self.evict_kv(ops, None) {
                return None;
            }
        }
    }

    /// Copy-on-write for a page about to be written: returns the page to write (a private copy for die `die`, the
    /// die of the page's block position, if shared).
    pub fn ensure_writable(&mut self, page: u32, ops: &mut Ops, die: u8) -> Option<u32> {
        if self.page_refs[page as usize] == 1 && self.page_node[page as usize].is_none() {
            return Some(page);
        }
        let dst = self.alloc_page(ops, die)?;
        ops.pre.push(CacheOp::KvCopy { src: page, dst });
        self.unref_page(page);
        Some(dst)
    }

    fn drop_gpu_copy(&mut self, id: NodeId) {
        let p = self.nm(id).gpu.take().expect("gpu copy");
        self.page_node[p as usize] = None;
        self.unref_page(p);
        self.refresh(id);
    }

    /// Evicts the lowest-ranked evictable device page (of die `die` if given; `Some` only with two dies).
    fn evict_kv(&mut self, ops: &mut Ops, die: Option<u8>) -> bool {
        let set = match die {
            Some(d) => &self.kv_evict_die[d as usize],
            None => &self.kv_evict,
        };
        let Some(&(class, rank, id)) = set.first() else {
            return false;
        };
        let hash = self.n(id).hash;
        if class == 1 {
            self.kv_victims += 1;
            self.level = self.level.max(rank.0);
        }
        if self.n(id).host.is_some() {
            debug_assert!(self.n(id).host_ready);
            self.drop_gpu_copy(id);
            return true;
        }
        if class == 1 {
            // Same admission rule as the background backup: the host tier takes the victim only in place of
            // lower-ranked data.
            if let Some(h) = self.alloc_host_page(rank, false) {
                if !self.alive(id, hash) {
                    self.host_pages.release(h);
                    return true;
                }
                let page = self.n(id).gpu.expect("gpu copy");
                ops.pre.push(CacheOp::KvToHost { page, host_page: h });
                self.stats.kv_to_host += 1;
                self.stats.kv_evict_copies += 1;
                let n = self.nm(id);
                n.host = Some(h);
                n.host_ready = true;
                self.drop_gpu_copy(id);
                return true;
            }
            if !self.alive(id, hash) {
                return true;
            }
        }
        self.remove_subtree(id);
        true
    }

    /// A host page in place of host data ranked below `older_than` (rank of the entry that will own it). For a
    /// background backup (`backup`), the host copy of a device page that is itself evictable is not replaced: that
    /// page leaves the device before the candidate does and then needs its copy.
    fn alloc_host_page(&mut self, older_than: Rank, backup: bool) -> Option<u32> {
        loop {
            if let Some(h) = self.host_pages.alloc() {
                return Some(h);
            }
            let &(t, id) = self.host_evict.first()?;
            if t >= older_than || backup && self.n(id).keys.kv.is_some() {
                return None;
            }
            if self.n(id).gpu.is_some() {
                let h = self.nm(id).host.take().expect("host copy");
                self.host_pages.release(h);
                self.refresh(id);
            } else {
                self.remove_subtree(id);
            }
        }
    }

    /// Removes a node and everything below it from every tier. Pages still referenced by sequences become
    /// private to them.
    fn remove_subtree(&mut self, root: NodeId) {
        if self.win_on() {
            // Windows of the subtree's device checkpoints first, while their nodes are all still linked.
            let mut stack = vec![root];
            let mut cks = Vec::new();
            while let Some(id) = stack.pop() {
                let n = self.n(id);
                if n.ck.as_ref().is_some_and(|c| c.gpu.is_some()) {
                    cks.push(id);
                }
                stack.extend_from_slice(&n.children);
            }
            for id in cks {
                self.win_uncover(id);
            }
        }
        let cover = self.n(root).cover;
        if let Some(p) = self.n(root).parent {
            self.nm(p).children.retain(|&c| c != root);
            if cover > 0 {
                self.add_cover(p, -(cover as i64));
            }
        }
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            let n = self.nodes[id as usize].take().expect("live node");
            if let Some((c, t, d)) = n.keys.kv {
                self.kv_evict.remove(&(c, t, id));
                if self.pages.two_dies() {
                    self.kv_evict_die[d as usize].remove(&(c, t, id));
                }
            }
            if let Some(t) = n.keys.host {
                self.host_evict.remove(&(t, id));
            }
            if let Some((c, t)) = n.keys.ck {
                self.ck_evict.remove(&(c, t, id));
            }
            if let Some(t) = n.keys.ck_host {
                self.ck_host_evict.remove(&(t, id));
            }
            self.map.remove(&n.hash);
            stack.extend_from_slice(&n.children);
            debug_assert!(n.win.is_none() && n.wcover == 0, "window page of a removed node");
            if let Some(p) = n.gpu {
                self.page_node[p as usize] = None;
                if self.page_refs[p as usize] == 1 {
                    self.stats.kv_dropped += 1;
                }
                self.unref_page(p);
            }
            if let Some(h) = n.host {
                self.host_pages.release(h);
            }
            if let Some(c) = n.ck {
                self.stats.ckpt_dropped += 1;
                if let Some(g) = c.gpu {
                    self.ckpt_node[g as usize] = None;
                    self.unref_ckpt(g);
                }
                if let Some(h) = c.host {
                    self.host_ckpts.release(h);
                }
            }
            self.free_nodes.push(id);
        }
    }

    // ---- tree -----------------------------------------------------------------------------------------
    /// Longest cached path (any tier) along `hashes`.
    pub fn lookup(&self, hashes: &[BlockHash]) -> Vec<NodeId> {
        let mut path = Vec::new();
        let mut parent = None;
        for h in hashes {
            match self.map.get(h) {
                Some(&id) if self.n(id).parent == parent => {
                    path.push(id);
                    parent = Some(id);
                }
                _ => break,
            }
        }
        path
    }

    /// Registers a computed block (device `page`, already referenced by the caller's page table). Returns the
    /// node for `hash`; if it already exists with a device page, `page` stays private to the caller.
    pub fn register(&mut self, parent: Option<NodeId>, hash: BlockHash, page: u32) -> NodeId {
        if let Some(&id) = self.map.get(&hash) {
            if self.n(id).gpu.is_none() {
                let n = self.nm(id);
                n.gpu = Some(page);
                n.gpu_ready = true;
                self.page_refs[page as usize] += 1;
                self.page_node[page as usize] = Some(id);
                self.refresh(id);
            }
            return id;
        }
        let tick = self.next_tick();
        let depth = parent.map_or(1, |p| self.n(p).depth + 1);
        let prio = match self.order {
            EvictOrder::Lru => 0,
            EvictOrder::IdleGap => tick,
            EvictOrder::Cost => self.level + cost(depth),
        };
        let node = Node {
            hash,
            parent,
            children: Vec::new(),
            gpu: Some(page),
            gpu_ready: true,
            host: None,
            host_ready: false,
            protect: 0,
            cover: 0,
            tick,
            prio,
            depth,
            ck: None,
            keys: Keys::default(),
            win: None,
            wcover: 0,
        };
        let id = match self.free_nodes.pop() {
            Some(id) => {
                self.nodes[id as usize] = Some(node);
                id
            }
            None => {
                self.nodes.push(Some(node));
                (self.nodes.len() - 1) as NodeId
            }
        };
        if let Some(p) = parent {
            self.nm(p).children.push(id);
        }
        self.map.insert(hash, id);
        self.page_refs[page as usize] += 1;
        self.page_node[page as usize] = Some(id);
        self.refresh(id);
        id
    }

    /// Makes a host-only node's KV resident on device: allocates a page on the die of the node's block position
    /// (depth - 1) and emits the H2D copy into `pre_ops` (`now`, usable by this plan) or `post_ops` (usable from the
    /// next plan). The caller gets a reference.
    pub fn load_kv(&mut self, id: NodeId, ops: &mut Ops, now: bool) -> Option<u32> {
        let hash = self.n(id).hash;
        if let Some(p) = self.n(id).gpu {
            self.ref_page(p);
            return Some(p);
        }
        let die = block_die(self.n(id).depth as usize - 1);
        let page = self.alloc_page(ops, die)?;
        assert!(self.alive(id, hash), "load target must be protected");
        let host_page = self.n(id).host.expect("host copy");
        let op = CacheOp::KvFromHost { host_page, page };
        if now {
            ops.pre.push(op)
        } else {
            ops.post.push(op)
        }
        self.stats.kv_from_host += 1;
        let n = self.nm(id);
        n.gpu = Some(page);
        n.gpu_ready = now;
        // page_refs: 1 from alloc (the caller) + 1 for the node.
        self.page_refs[page as usize] += 1;
        self.page_node[page as usize] = Some(id);
        if !now {
            self.pending.push((id, hash));
        }
        self.refresh(id);
        Some(page)
    }

    // ---- checkpoints ----------------------------------------------------------------------------------
    pub fn pin_ckpt(&mut self, g: u32) {
        self.ckpt_refs[g as usize] += 1;
        if let Some(id) = self.ckpt_node[g as usize] {
            self.refresh(id);
        }
    }

    pub fn unref_ckpt(&mut self, g: u32) {
        let r = &mut self.ckpt_refs[g as usize];
        *r -= 1;
        if *r == 0 {
            debug_assert!(self.ckpt_node[g as usize].is_none());
            self.ckpts.release(g);
        } else if let Some(id) = self.ckpt_node[g as usize] {
            self.refresh(id);
        }
    }

    /// A fresh device checkpoint with refcount 1 (the caller's pin), evicting if needed.
    pub fn alloc_ckpt(&mut self, ops: &mut Ops) -> Option<u32> {
        loop {
            if let Some(g) = self.ckpts.alloc() {
                self.ckpt_refs[g as usize] = 1;
                return Some(g);
            }
            if !self.evict_ck(ops) {
                return None;
            }
        }
    }

    fn drop_ck_gpu(&mut self, id: NodeId) {
        if self.win_on() {
            self.win_uncover(id);
        }
        let g = self
            .nm(id)
            .ck
            .as_mut()
            .and_then(|c| c.gpu.take())
            .expect("gpu ckpt");
        self.ckpt_node[g as usize] = None;
        self.unref_ckpt(g);
        self.refresh(id);
    }

    /// Removes the node's checkpoint from every tier.
    pub fn drop_ckpt(&mut self, id: NodeId) {
        if self.win_on() && self.ckpt_gpu(id).is_some() {
            self.win_uncover(id);
        }
        let c = self.nm(id).ck.take().expect("ckpt");
        self.stats.ckpt_dropped += 1;
        if let Some(g) = c.gpu {
            self.ckpt_node[g as usize] = None;
            self.unref_ckpt(g);
        }
        if let Some(h) = c.host {
            self.host_ckpts.release(h);
        }
        self.add_cover(id, -1);
    }

    /// Evicts the first device checkpoint of the eviction order. One without a host copy is copied to host (in
    /// `pre_ops`, on the compute stream) only if it is an ordinary LRU victim the host tier takes (room, or
    /// older data to replace); preferred victims (superseded, or shadowed by a deeper checkpoint without reuse)
    /// are dropped: they jump to the front of the order when they are marked, usually in the plan that then
    /// needs a checkpoint, so the background backup never sees them, and they are not worth a synchronous copy.
    fn evict_ck(&mut self, ops: &mut Ops) -> bool {
        let Some(&(class, tick, id)) = self.ck_evict.first() else {
            return false;
        };
        if class == 1 {
            self.ck_victims += 1;
        }
        if self.n(id).ck.as_ref().is_some_and(|c| c.host.is_some()) {
            self.drop_ck_gpu(id);
            return true;
        }
        if class == 1 {
            if let Some(h) = self.alloc_host_ckpt(tick, false) {
                let g = self.ckpt_gpu(id).expect("gpu ckpt");
                ops.pre.push(CacheOp::CkptToHost {
                    ckpt: g,
                    host_ckpt: h,
                });
                self.stats.ckpt_to_host += 1;
                self.stats.ckpt_evict_copies += 1;
                let c = self.nm(id).ck.as_mut().expect("ckpt");
                c.host = Some(h);
                c.host_ready = true;
                self.drop_ck_gpu(id);
                return true;
            }
        }
        self.drop_ckpt(id);
        true
    }

    /// Host checkpoint counterpart of [`Self::alloc_host_page`].
    fn alloc_host_ckpt(&mut self, older_than: u64, backup: bool) -> Option<u32> {
        loop {
            if let Some(h) = self.host_ckpts.alloc() {
                return Some(h);
            }
            let &(t, id) = self.ck_host_evict.first()?;
            if t >= older_than || backup && self.n(id).keys.ck.is_some() {
                return None;
            }
            if self.ckpt_gpu(id).is_some() {
                let h = self
                    .nm(id)
                    .ck
                    .as_mut()
                    .and_then(|c| c.host.take())
                    .expect("host ckpt");
                self.host_ckpts.release(h);
                self.refresh(id);
            } else {
                self.drop_ckpt(id);
            }
        }
    }

    /// Attaches a just-saved device checkpoint `g` (pinned by the caller) to node `id`. Returns false if the
    /// node already has a device checkpoint (the caller's unpin then frees `g`). `win`: with window pages, the
    /// saving sequence's window pages of the blocks a hit at `id` reads (blocks [win_lo(depth), depth)).
    pub fn attach_ckpt(
        &mut self,
        id: NodeId,
        g: u32,
        decode: bool,
        hits: u32,
        creator: u64,
        win: &[u32],
    ) -> bool {
        let tick = self.next_tick();
        self.ckpt_refs[g as usize] += 1;
        self.ckpt_node[g as usize] = Some(id);
        match &mut self.nm(id).ck {
            Some(c) if c.gpu.is_some() => {
                self.ckpt_refs[g as usize] -= 1;
                self.ckpt_node[g as usize] = None;
                return false;
            }
            Some(c) => {
                c.gpu = Some(g);
                c.gpu_ready = true;
                c.tick = tick;
                c.hits += hits;
                self.refresh(id);
                if self.win_on() {
                    self.win_cover(id, win);
                }
            }
            None => {
                self.nm(id).ck = Some(Ck {
                    gpu: Some(g),
                    gpu_ready: true,
                    host: None,
                    host_ready: false,
                    hits,
                    restores: 0,
                    superseded: false,
                    tick,
                    decode,
                    creator,
                });
                self.add_cover(id, 1);
                if self.win_on() {
                    self.win_cover(id, win);
                }
            }
        }
        true
    }

    /// Device checkpoint for a restore from node `id`, loading it from host if needed (H2D in `pre_ops` if
    /// `now`, else `post_ops`). Returns the device id, pinned for the caller; counts a hit.
    pub fn restore_ckpt(&mut self, id: NodeId, ops: &mut Ops, now: bool) -> Option<u32> {
        let tick = self.next_tick();
        if let Some(g) = self.ckpt_gpu(id) {
            let c = self.nm(id).ck.as_mut().expect("ckpt");
            c.hits += 1;
            c.restores += 1;
            c.superseded = false;
            c.tick = tick;
            self.pin_ckpt(g);
            return Some(g);
        }
        let hash = self.n(id).hash;
        let g = self.alloc_ckpt(ops)?;
        assert!(
            self.alive(id, hash) && self.has_ckpt(id),
            "restore source must be protected"
        );
        let h = self
            .n(id)
            .ck
            .as_ref()
            .and_then(|c| c.host)
            .expect("host ckpt");
        let op = CacheOp::CkptFromHost {
            host_ckpt: h,
            ckpt: g,
        };
        if now {
            ops.pre.push(op)
        } else {
            ops.post.push(op)
        }
        self.stats.ckpt_from_host += 1;
        let c = self.nm(id).ck.as_mut().expect("ckpt");
        c.gpu = Some(g);
        c.gpu_ready = now;
        c.hits += 1;
        c.restores += 1;
        c.superseded = false;
        c.tick = tick;
        self.ckpt_refs[g as usize] += 1;
        self.ckpt_node[g as usize] = Some(id);
        if !now {
            self.pending.push((id, hash));
        }
        self.refresh(id);
        Some(g)
    }

    /// Marks node `id`'s checkpoint as a preferred eviction victim if at most `max_restores` requests resumed
    /// from it. Cleared when a request resumes from it.
    pub fn supersede(&mut self, id: NodeId, max_restores: u32) {
        if let Some(c) = self.nm(id).ck.as_mut() {
            if c.restores <= max_restores {
                c.superseded = true;
                self.refresh(id);
            }
        }
    }

    /// Request that saved node `id`'s checkpoint.
    pub fn ckpt_creator(&self, id: NodeId) -> Option<u64> {
        self.n(id).ck.as_ref().map(|c| c.creator)
    }

    pub fn ckpt_gpu_ready(&self, id: NodeId) -> bool {
        self.n(id)
            .ck
            .as_ref()
            .is_some_and(|c| c.gpu.is_some() && c.gpu_ready)
    }

    // ---- host backup ----------------------------------------------------------------------------------
    /// Background D2H backup (into `post_ops`) of the oldest ordinary evictable device pages / checkpoints (the
    /// first `kv_window` / `ck_window` of them) that have no host copy, so their later eviction needs no copy. Only
    /// covered KV and non-preferred checkpoints are worth backing up. Host entries are replaced only by newer data
    /// and never when they back an evictable device entry. Per kind at least `budget` bytes, more when evictions
    /// run faster ([`Self::backup_budget`]). Returns bytes issued.
    pub fn backup(
        &mut self,
        ops: &mut Ops,
        kv_window: u32,
        ck_window: u32,
        kv_bytes: u64,
        ck_bytes: u64,
        budget: u64,
    ) -> u64 {
        let kv_budget = Self::backup_budget(&mut self.kv_victim_rate, &mut self.kv_victims, kv_bytes, budget);
        let ck_budget = Self::backup_budget(&mut self.ck_victim_rate, &mut self.ck_victims, ck_bytes, budget);
        let mut used = 0u64;
        if self.host_pages.total > 0 {
            let cands: Vec<NodeId> = self
                .kv_evict
                .range((1, (0, 0), 0)..)
                .take(kv_window as usize)
                .filter(|&&(_, _, id)| self.n(id).host.is_none())
                .map(|&(_, _, id)| id)
                .collect();
            for id in cands {
                if used + kv_bytes > kv_budget {
                    break;
                }
                if !self.nodes[id as usize]
                    .as_ref()
                    .is_some_and(|n| n.keys.kv.is_some() && n.host.is_none())
                {
                    continue;
                }
                let (hash, rank) = (self.n(id).hash, (self.n(id).prio, self.n(id).tick));
                // Later candidates rank higher: they may still replace data this one may not.
                let Some(h) = self.alloc_host_page(rank, true) else {
                    continue;
                };
                if !self.alive(id, hash) {
                    self.host_pages.release(h);
                    continue;
                }
                let page = self.n(id).gpu.expect("gpu copy");
                ops.post.push(CacheOp::KvToHost { page, host_page: h });
                self.stats.kv_to_host += 1;
                let n = self.nm(id);
                n.host = Some(h);
                n.host_ready = false;
                self.pending.push((id, hash));
                self.refresh(id);
                used += kv_bytes;
            }
        }
        let mut used_ck = 0u64;
        if self.host_ckpts.total > 0 {
            let cands: Vec<NodeId> = self
                .ck_evict
                .range((1, 0, 0)..)
                .take(ck_window as usize)
                .filter(|&&(_, _, id)| self.n(id).ck.as_ref().is_some_and(|c| c.host.is_none()))
                .map(|&(_, _, id)| id)
                .collect();
            for id in cands {
                if used_ck + ck_bytes > ck_budget {
                    break;
                }
                let tick = self.n(id).ck.as_ref().expect("ckpt").tick;
                let Some(h) = self.alloc_host_ckpt(tick, true) else {
                    continue;
                };
                if !self
                    .n(id)
                    .ck
                    .as_ref()
                    .is_some_and(|c| c.gpu.is_some() && c.host.is_none())
                {
                    self.host_ckpts.release(h);
                    continue;
                }
                let g = self.ckpt_gpu(id).expect("gpu ckpt");
                ops.post.push(CacheOp::CkptToHost {
                    ckpt: g,
                    host_ckpt: h,
                });
                self.stats.ckpt_to_host += 1;
                let hash = self.n(id).hash;
                let c = self.nm(id).ck.as_mut().expect("ckpt");
                c.host = Some(h);
                c.host_ready = false;
                self.pending.push((id, hash));
                self.refresh(id);
                used_ck += ck_bytes;
            }
        }
        used + used_ck
    }

    /// Backup bytes for one kind this plan: the policy budget, raised to twice the recent eviction rate of ordinary
    /// victims so the backups stay ahead of evictions (a victim without a backup is copied on the compute stream).
    fn backup_budget(rate: &mut f64, victims: &mut u32, unit: u64, budget: u64) -> u64 {
        *rate = 0.75 * *rate + 0.25 * f64::from(std::mem::take(victims));
        budget.max((2.0 * *rate).ceil() as u64 * unit)
    }

    /// The plan's copies have completed: mark them usable.
    pub fn commit(&mut self) {
        let copies = std::mem::take(&mut self.pending);
        self.commit_copies(copies);
    }

    /// Takes the copies issued since the last `commit` out of it: they belong to a plan that completes on its own
    /// (the prefill overlap lane) and are committed by `commit_copies` when it does. Until then their nodes stay
    /// not ready (not evictable, host copies kept) however many other plans commit.
    pub fn take_pending(&mut self) -> Vec<(NodeId, BlockHash)> {
        std::mem::take(&mut self.pending)
    }

    /// Marks copies taken by `take_pending` usable.
    pub fn commit_copies(&mut self, copies: Vec<(NodeId, BlockHash)>) {
        for (id, hash) in copies {
            if !self.alive(id, hash) {
                continue;
            }
            let n = self.nm(id);
            n.gpu_ready = true;
            n.host_ready = true;
            if let Some(c) = &mut n.ck {
                c.gpu_ready = true;
                c.host_ready = true;
            }
            self.refresh(id);
        }
    }

    /// Tree, pool and eviction-set invariants, appended to `out` (at most `MAX_AUDIT_ISSUES`). Call between plans
    /// (no copies pending, except `inflight`: copies of a plan still running, taken by `take_pending`, whose nodes
    /// may be not ready). `ext`: references held outside the tree, `(page refs [num_pages], checkpoint pins
    /// [num_ckpts], window page refs [num_win_pages])` from sequence page tables, pinned saves/restores and pending
    /// window references; with it reference counts must match exactly, without it they must only cover the tree's
    /// own references.
    pub fn audit(
        &self,
        ext: Option<(&[u32], &[u32], &[u32])>,
        inflight: &[(NodeId, BlockHash)],
        out: &mut Vec<String>,
    ) {
        let mut bad = |msg: String| {
            if out.len() < MAX_AUDIT_ISSUES {
                out.push(msg);
            }
        };
        let np = self.page_refs.len();
        let nc = self.ckpt_refs.len();
        let mut node_pages = vec![0u32; np];
        let mut node_ckpts = vec![0u32; nc];
        let mut host_pages = vec![0u32; self.host_pages.total as usize];
        let mut host_ckpts = vec![0u32; self.host_ckpts.total as usize];
        let (mut n_kv, mut n_host, mut n_ck, mut n_ck_host) = (0usize, 0usize, 0usize, 0usize);
        if !self.pending.is_empty() {
            bad(format!("{} copies pending outside a plan", self.pending.len()));
        }
        for (i, slot) in self.nodes.iter().enumerate() {
            let Some(n) = slot else { continue };
            let id = i as NodeId;
            // Copies of a plan still in flight may leave the node not ready.
            let settled = !inflight.iter().any(|&(x, _)| x == id);
            if self.map.get(&n.hash) != Some(&id) {
                bad(format!("node {i}: hash map entry {:?}", self.map.get(&n.hash)));
            }
            if let Some(p) = n.parent {
                if !matches!(self.nodes.get(p as usize), Some(Some(pn)) if pn.children.contains(&id)) {
                    bad(format!("node {i}: parent {p} does not list it"));
                }
            }
            let mut cover = u32::from(n.ck.is_some());
            for &c in &n.children {
                match self.nodes.get(c as usize) {
                    Some(Some(cn)) if cn.parent == Some(id) => cover += cn.cover,
                    _ => bad(format!("node {i}: child {c} dead or with another parent")),
                }
            }
            if cover != n.cover {
                bad(format!("node {i}: cover {} != {cover}", n.cover));
            }
            if n.gpu.is_none() && n.host.is_none() {
                bad(format!("node {i}: resident nowhere"));
            }
            if n.protect != 0 {
                bad(format!("node {i}: protected ({}) outside an admission", n.protect));
            }
            if let Some(p) = n.gpu {
                node_pages[p as usize] += 1;
                if self.page_node[p as usize] != Some(id) {
                    bad(format!("node {i}: page {p} owner {:?}", self.page_node[p as usize]));
                }
                if settled && !n.gpu_ready {
                    bad(format!("node {i}: page {p} not ready outside a plan"));
                }
            }
            if let Some(h) = n.host {
                host_pages[h as usize] += 1;
                if settled && !n.host_ready {
                    bad(format!("node {i}: host page {h} not ready outside a plan"));
                }
            }
            if let Some(c) = &n.ck {
                if c.gpu.is_none() && c.host.is_none() {
                    bad(format!("node {i}: checkpoint resident nowhere"));
                }
                if let Some(g) = c.gpu {
                    node_ckpts[g as usize] += 1;
                    if self.ckpt_node[g as usize] != Some(id) {
                        bad(format!("node {i}: ckpt {g} owner {:?}", self.ckpt_node[g as usize]));
                    }
                    if settled && !c.gpu_ready {
                        bad(format!("node {i}: ckpt {g} not ready outside a plan"));
                    }
                }
                if let Some(h) = c.host {
                    host_ckpts[h as usize] += 1;
                    if settled && !c.host_ready {
                        bad(format!("node {i}: host ckpt {h} not ready outside a plan"));
                    }
                }
            }
            let k = self.keys_of(n);
            if k != n.keys {
                bad(format!("node {i}: stale eviction keys"));
            }
            if let Some((c, t, d)) = n.keys.kv {
                n_kv += 1;
                if !self.kv_evict.contains(&(c, t, id)) {
                    bad(format!("node {i}: missing from the KV eviction set"));
                }
                if self.pages.two_dies() && !self.kv_evict_die[d as usize].contains(&(c, t, id)) {
                    bad(format!("node {i}: missing from die {d}'s KV eviction set"));
                }
            }
            if let Some(t) = n.keys.host {
                n_host += 1;
                if !self.host_evict.contains(&(t, id)) {
                    bad(format!("node {i}: missing from the host eviction set"));
                }
            }
            if let Some((c, t)) = n.keys.ck {
                n_ck += 1;
                if !self.ck_evict.contains(&(c, t, id)) {
                    bad(format!("node {i}: missing from the ckpt eviction set"));
                }
            }
            if let Some(t) = n.keys.ck_host {
                n_ck_host += 1;
                if !self.ck_host_evict.contains(&(t, id)) {
                    bad(format!("node {i}: missing from the host ckpt eviction set"));
                }
            }
        }
        if self.map.len() != self.nodes.iter().filter(|n| n.is_some()).count() {
            bad(format!("hash map has {} entries for {} nodes", self.map.len(), self.nodes.len() - self.free_nodes.len()));
        }
        let per_die = if self.pages.two_dies() {
            self.kv_evict_die[0].len() + self.kv_evict_die[1].len()
        } else {
            self.kv_evict_die[0].len() + self.kv_evict_die[1].len() + n_kv
        };
        for (set, len, count) in [
            ("KV", self.kv_evict.len(), n_kv),
            ("per-die KV", per_die, n_kv),
            ("host KV", self.host_evict.len(), n_host),
            ("ckpt", self.ck_evict.len(), n_ck),
            ("host ckpt", self.ck_host_evict.len(), n_ck_host),
        ] {
            if len != count {
                bad(format!("{set} eviction set has {len} entries for {count} keyed nodes"));
            }
        }
        let free = |pool: &IdPool| {
            let mut f = vec![false; pool.total as usize];
            for &x in &pool.free {
                f[x as usize] = true;
            }
            (f, pool.free.len())
        };
        let mut pf = vec![false; self.pages.total as usize];
        for (d, l) in self.pages.free.iter().enumerate() {
            for &x in l {
                if self.pages.die_of(x) as usize != d {
                    bad(format!("page {x} on die {d}'s free list"));
                }
                pf[x as usize] = true;
            }
        }
        if self.pages.free_count() as usize != pf.iter().filter(|&&x| x).count() {
            bad("page free list has duplicates".into());
        }
        for p in 0..np {
            let r = self.page_refs[p];
            let want = node_pages[p] + ext.map_or(0, |(e, _, _)| e[p]);
            if ext.is_some() && r != want || r < want {
                bad(format!("page {p}: refs {r}, expected {want} (tree {})", node_pages[p]));
            }
            if (r == 0) != pf[p] {
                bad(format!("page {p}: refs {r} but free-listed {}", pf[p]));
            }
            if let Some(id) = self.page_node[p] {
                if !matches!(self.nodes.get(id as usize), Some(Some(n)) if n.gpu == Some(p as u32)) {
                    bad(format!("page {p}: owner node {id} does not hold it"));
                }
            }
        }
        let (cf, cfn) = free(&self.ckpts);
        if cfn != cf.iter().filter(|&&x| x).count() {
            bad("ckpt free list has duplicates".into());
        }
        for g in 0..nc {
            let r = self.ckpt_refs[g];
            let want = node_ckpts[g] + ext.map_or(0, |(_, e, _)| e[g]);
            if ext.is_some() && r != want || r < want {
                bad(format!("ckpt {g}: refs {r}, expected {want} (tree {})", node_ckpts[g]));
            }
            if (r == 0) != cf[g] {
                bad(format!("ckpt {g}: refs {r} but free-listed {}", cf[g]));
            }
            if let Some(id) = self.ckpt_node[g] {
                if !matches!(self.nodes.get(id as usize), Some(Some(n)) if n.ck.as_ref().and_then(|c| c.gpu) == Some(g as u32)) {
                    bad(format!("ckpt {g}: owner node {id} does not hold it"));
                }
            }
        }
        for (what, pool, owners) in [("host page", &self.host_pages, &host_pages), ("host ckpt", &self.host_ckpts, &host_ckpts)] {
            let (f, fnum) = free(pool);
            if fnum != f.iter().filter(|&&x| x).count() {
                bad(format!("{what} free list has duplicates"));
            }
            for (h, &o) in owners.iter().enumerate() {
                if o > 1 || (o == 1) == f[h] {
                    bad(format!("{what} {h}: {o} owners, free-listed {}", f[h]));
                }
            }
        }
        if !self.win_on() {
            return;
        }
        // Window pages: every node's wcover counts the device checkpoints whose hit reads its block, it holds a
        // window page exactly while that count is > 0, and page refs = node + external holders.
        let mut wcover = vec![0u32; self.nodes.len()];
        let mut node_wins = vec![0u32; self.win_refs.len()];
        for (i, slot) in self.nodes.iter().enumerate() {
            let Some(n) = slot else { continue };
            if n.ck.as_ref().is_some_and(|c| c.gpu.is_some()) {
                let mut cur = Some(i as NodeId);
                for _ in self.win_lo(n.depth)..n.depth {
                    let Some(id) = cur else {
                        bad(format!("node {i}: checkpoint window above the root"));
                        break;
                    };
                    wcover[id as usize] += 1;
                    cur = self.n(id).parent;
                }
            }
            if let Some(w) = n.win {
                node_wins[w as usize] += 1;
            }
        }
        for (i, slot) in self.nodes.iter().enumerate() {
            let Some(n) = slot else { continue };
            if n.wcover != wcover[i] || n.win.is_some() != (n.wcover > 0) {
                bad(format!("node {i}: wcover {} (expected {}), window page {:?}", n.wcover, wcover[i], n.win));
            }
        }
        let mut wf = vec![false; self.win.total as usize];
        for (d, l) in self.win.free.iter().enumerate() {
            for &x in l {
                if self.win.die_of(x) as usize != d {
                    bad(format!("window page {x} on die {d}'s free list"));
                }
                wf[x as usize] = true;
            }
        }
        if self.win.free_count() as usize != wf.iter().filter(|&&x| x).count() {
            bad("window page free list has duplicates".into());
        }
        for (w, &r) in self.win_refs.iter().enumerate() {
            let want = node_wins[w] + ext.map_or(0, |(_, _, e)| e[w]);
            if ext.is_some() && r != want || r < want {
                bad(format!("window page {w}: refs {r}, expected {want} (tree {})", node_wins[w]));
            }
            if (r == 0) != wf[w] {
                bad(format!("window page {w}: refs {r} but free-listed {}", wf[w]));
            }
        }
    }

    /// Debug invariant check (tests).
    #[cfg(test)]
    pub fn check(&self) {
        let mut v = Vec::new();
        self.audit(None, &[], &mut v);
        assert!(v.is_empty(), "cache invariants: {v:#?}");
    }
}

/// `EvictOrder::Cost`: prefill cost of a block at `depth` blocks, relative units (2^20 = a block at depth 0). Per
/// token, attention over the context costs as much as the rest of the prefill at ~115K tokens of context.
fn cost(depth: u32) -> u64 {
    const UNIT: u64 = 1 << 20;
    UNIT + UNIT * depth as u64 * 128 / 115_000
}

/// Issues reported by one audit at most.
pub(crate) const MAX_AUDIT_ISSUES: usize = 32;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_on_write_of_shared_page() {
        let mut c = Cache::new(4, 0, 1, 0, 0, EvictOrder::Lru);
        let mut ops = Ops::default();
        let p = c.alloc_page(&mut ops, 0).unwrap();
        // Second table shares the partial page (fork).
        c.ref_page(p);
        let q = c.ensure_writable(p, &mut ops, 0).unwrap();
        assert_ne!(p, q);
        assert_eq!(ops.pre, vec![CacheOp::KvCopy { src: p, dst: q }]);
        assert_eq!(c.page_refcount(p), 1);
        // Now private: no further copy.
        assert_eq!(c.ensure_writable(q, &mut ops, 0).unwrap(), q);
        assert_eq!(ops.pre.len(), 1);
        c.check();
    }

    #[test]
    fn uncovered_evicted_before_covered_and_tail_first() {
        let mut c = Cache::new(4, 0, 2, 0, 0, EvictOrder::Lru);
        let mut ops = Ops::default();
        // Path a0 -> a1 with a checkpoint at a0; separate uncovered b0.
        let pa0 = c.alloc_page(&mut ops, 0).unwrap();
        let a0 = c.register(None, 1, pa0);
        let pa1 = c.alloc_page(&mut ops, 0).unwrap();
        let a1 = c.register(Some(a0), 2, pa1);
        let pb0 = c.alloc_page(&mut ops, 0).unwrap();
        let b0 = c.register(None, 3, pb0);
        let g = c.alloc_ckpt(&mut ops).unwrap();
        assert!(c.attach_ckpt(a0, g, false, 0, 0, &[]));
        c.unref_ckpt(g);
        for p in [pa0, pa1, pb0] {
            c.unref_page(p);
        }
        c.touch_path(a1, 0);
        c.touch_path(b0, 0);
        c.check();
        // Free page 3 first, then: a1 (uncovered, older than b0) , b0 (uncovered), then a0.
        let _ = c.alloc_page(&mut ops, 0).unwrap();
        assert_eq!(c.alloc_page(&mut ops, 0), Some(pa1));
        assert!(!c.alive(a1, 2));
        assert_eq!(c.alloc_page(&mut ops, 0), Some(pb0));
        assert_eq!(c.alloc_page(&mut ops, 0), Some(pa0));
        assert_eq!(c.num_nodes(), 0);
        assert_eq!(c.used_ckpts(), 0);
        c.check();
    }

    #[test]
    fn die_local_allocation_evicts_own_die_then_spills() {
        // Pages 0..3 on die 0, 3..6 on die 1.
        let mut c = Cache::new(6, 3, 1, 0, 0, EvictOrder::Lru);
        let mut ops = Ops::default();
        assert!(c.pages.two_dies());
        let d1 = c.alloc_page(&mut ops, 1).unwrap();
        assert_eq!(c.pages.die_of(d1), 1);
        // Die 0: two cached (evictable) blocks, the third page held by a sequence.
        let p0 = c.alloc_page(&mut ops, 0).unwrap();
        let n0 = c.register(None, 1, p0);
        let p1 = c.alloc_page(&mut ops, 0).unwrap();
        let n1 = c.register(None, 2, p1);
        let held = c.alloc_page(&mut ops, 0).unwrap();
        assert!([p0, p1, held].iter().all(|&p| c.pages.die_of(p) == 0));
        c.unref_page(p0);
        c.unref_page(p1);
        c.touch_path(n0, 0);
        c.touch_path(n1, 0);
        c.check();
        // Die 0 is full: its own lowest-ranked block goes although die 1 has free pages.
        assert_eq!(c.alloc_page(&mut ops, 0), Some(p0));
        assert!(!c.alive(n0, 1) && c.alive(n1, 2));
        assert_eq!(c.alloc_page(&mut ops, 0), Some(p1));
        assert_eq!(c.stats.kv_die_spills, 0);
        // Nothing left on die 0: spill to die 1's free pages.
        let s = c.alloc_page(&mut ops, 0).unwrap();
        assert_eq!(c.pages.die_of(s), 1);
        assert_eq!(c.stats.kv_die_spills, 1);
        assert_eq!(c.free_pages(), 1);
        // A copy-on-write copy lands on the requested die when it can.
        c.unref_page(held);
        c.ref_page(d1);
        let w = c.ensure_writable(d1, &mut ops, 0).unwrap();
        assert_eq!((w, c.pages.die_of(w)), (held, 0));
        c.check();
    }

    #[test]
    fn one_die_allocation_order_unchanged() {
        // A split of 0 or >= the page count is one die: ids come out in ascending order whatever die is asked for.
        for split in [0, 4, 9] {
            let mut c = Cache::new(4, split, 0, 0, 0, EvictOrder::Lru);
            let mut ops = Ops::default();
            assert!(!c.pages.two_dies());
            let got: Vec<u32> = (0..4).map(|i| c.alloc_page(&mut ops, (i & 1) as u8).unwrap()).collect();
            assert_eq!(got, vec![0, 1, 2, 3]);
            assert_eq!(c.stats.kv_die_spills, 0);
            c.check();
        }
    }

    #[test]
    fn host_reload_lands_on_block_position_die() {
        // Pages 0..2 on die 0, 2..4 on die 1; path r (block 0) -> d (block 1), checkpoint at d (covered KV).
        let mut c = Cache::new(4, 2, 1, 2, 0, EvictOrder::Lru);
        let mut ops = Ops::default();
        let pr = c.alloc_page(&mut ops, block_die(0)).unwrap();
        let r = c.register(None, 1, pr);
        let pd = c.alloc_page(&mut ops, block_die(1)).unwrap();
        let d = c.register(Some(r), 2, pd);
        assert_eq!((c.pages.die_of(pr), c.pages.die_of(pd)), (0, 1));
        let g = c.alloc_ckpt(&mut ops).unwrap();
        assert!(c.attach_ckpt(d, g, false, 0, 0, &[]));
        c.unref_ckpt(g);
        c.unref_page(pr);
        c.unref_page(pd);
        c.touch_path(d, 0);
        c.check();
        // Fill both dies: each die's cached block is copied to host and leaves its own die.
        let held: Vec<u32> = [0u8, 1, 1, 0].iter().map(|&die| c.alloc_page(&mut ops, die).unwrap()).collect();
        assert!(held.iter().zip([0u8, 1, 1, 0]).all(|(&p, die)| c.pages.die_of(p) == die));
        assert!(c.gpu_page(r).is_none() && c.gpu_page(d).is_none() && c.alive(d, 2));
        assert_eq!((c.stats.kv_to_host, c.stats.kv_die_spills), (2, 0));
        c.commit();
        // Free one page per die, then reload: each block returns to its position's die.
        c.unref_page(held[0]);
        c.unref_page(held[1]);
        let mut ops = Ops::default();
        let ld = c.load_kv(d, &mut ops, true).unwrap();
        let lr = c.load_kv(r, &mut ops, true).unwrap();
        assert_eq!((c.pages.die_of(lr), c.pages.die_of(ld)), (0, 1));
        assert_eq!(c.stats.kv_die_spills, 0);
        c.check();
    }

    /// A root node with its own checkpoint (covered KV, ordinary checkpoint victim), unreferenced.
    fn covered_leaf(c: &mut Cache, hash: BlockHash) -> (NodeId, u32) {
        let mut ops = Ops::default();
        let p = c.alloc_page(&mut ops, 0).unwrap();
        let id = c.register(None, hash, p);
        let g = c.alloc_ckpt(&mut ops).unwrap();
        assert!(c.attach_ckpt(id, g, false, 1, 0, &[]));
        c.unref_ckpt(g);
        c.unref_page(p);
        assert!(ops.pre.is_empty() && ops.post.is_empty());
        (id, p)
    }

    #[test]
    fn idle_gap_order_ranks_by_last_use_plus_gap() {
        for (order, victim) in [(EvictOrder::Lru, 1), (EvictOrder::IdleGap, 2)] {
            let mut c = Cache::new(3, 0, 2, 0, 0, order);
            let (a, pa) = covered_leaf(&mut c, 1);
            let (b, pb) = covered_leaf(&mut c, 2);
            // `a`'s session came back after a long pause last time; `b` was used later, without an observed gap.
            c.touch_path(a, 1000);
            c.touch_path(b, 0);
            c.check();
            let mut ops = Ops::default();
            let _ = c.alloc_page(&mut ops, 0).unwrap();
            let p = c.alloc_page(&mut ops, 0).unwrap();
            assert_eq!(p, if victim == 1 { pa } else { pb }, "{order:?}");
            assert_eq!(c.alive(a, 1), victim == 2);
            assert_eq!(c.alive(b, 2), victim == 1);
            c.check();
        }
    }

    #[test]
    fn cost_order_keeps_deeper_paths_and_evicts_tails_first() {
        for order in [EvictOrder::Lru, EvictOrder::Cost] {
            let mut c = Cache::new(4, 0, 2, 0, 0, order);
            let mut ops = Ops::default();
            // Deep path r -> d (checkpoint at d), then a shallow covered leaf s used later.
            let pr = c.alloc_page(&mut ops, 0).unwrap();
            let r = c.register(None, 10, pr);
            let pd = c.alloc_page(&mut ops, 0).unwrap();
            let d = c.register(Some(r), 11, pd);
            let g = c.alloc_ckpt(&mut ops).unwrap();
            assert!(c.attach_ckpt(d, g, false, 1, 0, &[]));
            c.unref_ckpt(g);
            c.unref_page(pr);
            c.unref_page(pd);
            c.touch_path(d, 0);
            let (s, ps) = covered_leaf(&mut c, 12);
            c.touch_path(s, 0);
            c.check();
            let _ = c.alloc_page(&mut ops, 0).unwrap();
            let p = c.alloc_page(&mut ops, 0).unwrap();
            match order {
                // LRU: the deep path is older; its tail goes first.
                EvictOrder::Lru => assert!(p == pd && !c.alive(d, 11) && c.alive(r, 10) && c.alive(s, 12)),
                // Cost: the shallow path is cheaper to recompute per block.
                _ => assert!(p == ps && !c.alive(s, 12) && c.alive(d, 11)),
            }
            c.check();
        }
    }

    #[test]
    fn backup_keeps_staged_host_copies() {
        let mut c = Cache::new(3, 0, 3, 1, 0, EvictOrder::Lru);
        let (a, pa) = covered_leaf(&mut c, 1);
        let (b, pb) = covered_leaf(&mut c, 2);
        c.touch_path(a, 0);
        c.touch_path(b, 0);
        let mut ops = Ops::default();
        c.backup(&mut ops, 8, 0, 1, 1, 1);
        assert_eq!(ops.post, vec![CacheOp::KvToHost { page: pa, host_page: 0 }]);
        c.commit();
        // The only host page holds the backup of `a`, which leaves the device before `b`: `b` must not take it.
        let mut ops = Ops::default();
        c.backup(&mut ops, 8, 0, 1, 1, 8);
        assert!(ops.post.is_empty(), "{:?}", ops.post);
        c.check();
        // Free page, then `a` (backed up: no copy), then `b`, whose eviction copy replaces the older host data.
        let _ = c.alloc_page(&mut ops, 0).unwrap();
        assert_eq!(c.alloc_page(&mut ops, 0), Some(pa));
        assert!(ops.pre.is_empty());
        assert_eq!(c.alloc_page(&mut ops, 0), Some(pb));
        assert_eq!(ops.pre, vec![CacheOp::KvToHost { page: pb, host_page: 0 }]);
        assert!(!c.alive(a, 1) && c.alive(b, 2));
        c.check();
    }

    #[test]
    fn eviction_copy_only_replaces_older_host_data() {
        let mut c = Cache::new(2, 0, 2, 1, 0, EvictOrder::Lru);
        let (a, _) = covered_leaf(&mut c, 1);
        let mut ops = Ops::default();
        c.backup(&mut ops, 8, 0, 1, 1, 1);
        c.commit();
        // Move `a` to host only.
        let p = c.alloc_page(&mut ops, 0).unwrap();
        let q = c.alloc_page(&mut ops, 0).unwrap();
        assert!(c.gpu_page(a).is_none() && c.alive(a, 1));
        c.unref_page(p);
        c.unref_page(q);
        // `b` is older than the host's `a`: evicting it drops it instead of replacing `a` on host.
        let (b, _) = covered_leaf(&mut c, 2);
        c.touch_path(a, 0);
        let mut ops = Ops::default();
        let _ = c.alloc_page(&mut ops, 0).unwrap();
        let _ = c.alloc_page(&mut ops, 0).unwrap();
        assert!(ops.pre.is_empty(), "{:?}", ops.pre);
        assert!(!c.alive(b, 2) && c.alive(a, 1));
        assert_eq!(c.stats.kv_evict_copies, 0);
    }

    #[test]
    fn backup_window_skips_uncovered_pages() {
        let mut c = Cache::new(4, 0, 2, 4, 0, EvictOrder::Lru);
        let mut ops = Ops::default();
        let pu = c.alloc_page(&mut ops, 0).unwrap();
        let u = c.register(None, 1, pu);
        c.unref_page(pu);
        let (a, pa) = covered_leaf(&mut c, 2);
        c.touch_path(u, 0);
        c.touch_path(a, 0);
        // Window of one: the uncovered page in front of the order is never backed up and must not use it up.
        c.backup(&mut ops, 1, 0, 1, 1, 8);
        assert_eq!(ops.post, vec![CacheOp::KvToHost { page: pa, host_page: 0 }]);
        c.commit();
        c.check();
    }

    #[test]
    fn preferred_checkpoint_victims_are_dropped_not_copied() {
        let mut c = Cache::new(4, 0, 2, 0, 4, EvictOrder::Lru);
        let mut ops = Ops::default();
        // a0 -> a1, plain checkpoint at a0 (no reuse) shadowed by a deeper one at a1: a0 is a preferred victim.
        let pa0 = c.alloc_page(&mut ops, 0).unwrap();
        let a0 = c.register(None, 1, pa0);
        let pa1 = c.alloc_page(&mut ops, 0).unwrap();
        let a1 = c.register(Some(a0), 2, pa1);
        let g0 = c.alloc_ckpt(&mut ops).unwrap();
        assert!(c.attach_ckpt(a0, g0, false, 0, 0, &[]));
        c.unref_ckpt(g0);
        let g1 = c.alloc_ckpt(&mut ops).unwrap();
        assert!(c.attach_ckpt(a1, g1, false, 1, 0, &[]));
        c.unref_ckpt(g1);
        // The backup covers only the ordinary victim.
        c.backup(&mut ops, 0, 8, 1, 1, 8);
        assert_eq!(ops.post, vec![CacheOp::CkptToHost { ckpt: g1, host_ckpt: 0 }]);
        c.commit();
        // Evicting the preferred victim drops it (no synchronous copy).
        let mut ops = Ops::default();
        assert_eq!(c.alloc_ckpt(&mut ops), Some(g0));
        assert!(ops.pre.is_empty(), "{:?}", ops.pre);
        assert!(!c.has_ckpt(a0) && c.has_ckpt(a1));
        assert_eq!(c.stats.ckpt_evict_copies, 0);
        c.unref_ckpt(g0);
        c.unref_page(pa0);
        c.unref_page(pa1);
        c.check();
    }
}
