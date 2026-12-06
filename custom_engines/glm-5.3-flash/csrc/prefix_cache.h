// Host-side KV page pool with prompt-prefix reuse (block reuse) for one attention-DP group.
//
// Pages hold kMlaBlock tokens of the sparse-MLA latent / indexer caches of every MLA layer. A full
// prompt page whose content is final can be registered under the chain hash of the prompt prefix
// it completes; requests whose prompt starts with the same tokens then reference the page instead
// of recomputing it. Unreferenced registered pages stay cached in LRU order and are evicted only
// when fresh pages run out.
//
// The KDA layers are recurrent, so reusing a prefix also needs the recurrent state at the reuse
// point: snapshot slots hold the state of all KDA layers at the end of a registered page (taken
// while a request's prefill passes that page boundary). A cached prefix is reusable up to the
// deepest matched page that has a snapshot.
//
// Host tier (kv_cache_config.host_cache_size): a registered page or snapshot that the GPU evicts
// is copied to host memory instead of being dropped, under the same chain hash; a later prompt
// that continues past the GPU-resident pages into host-resident ones gets fresh GPU pages (and
// snapshot slot) filled from host memory before its step. The copies are queued here
// (page_out / snap_out: GPU -> host, page_in / snap_in: host -> GPU) and run at the start of the
// coming step, GPU -> host first, so a GPU page or slot evicted and reused within one scheduling
// pass is saved before it is overwritten. Host pages and slots read in a step are pinned until
// end_step().
#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace glm {

class PrefixCache {
 public:
  static constexpr int kPage = 64;  // tokens per page (k::kMlaBlock)

  // num_snapshots: KDA state snapshot slots (ids 0..num_snapshots-1); reuse: prefix caching on.
  void init(int num_pages, int num_snapshots, bool reuse);
  bool reuse() const { return reuse_; }
  int num_pages() const { return num_pages_; }

  // ---- pages
  int available() const { return (int)free_.size() + num_evictable_; }
  int num_free_uncached() const { return (int)free_.size(); }
  // A page for new content (evicts the least recently used cached page if needed); -1 if none.
  int alloc();
  // Take / drop a reference to a page in use by a request. At refcount 0 a registered page
  // becomes evictable (most recently used), any other page free.
  void ref(int page);
  void unref(int page);
  bool registered(int page) const { return reuse_ && hash_[page] != 0; }
  int refs(int page) const { return refcnt_[page]; }

  // ---- prefix lookup / registration
  // Chain hashes of the full pages of `tokens` (n_pages = tokens.size() / kPage).
  static void chain_hashes(const std::vector<int>& tokens, std::vector<uint64_t>& out);
  // Leading pages of a prompt that are cached: pages[i] holds page i (i < returned count). Stops
  // at the first missing page or at max_pages.
  int match(const std::vector<int>& tokens, const std::vector<uint64_t>& hashes, int max_pages,
            std::vector<int>& pages) const;
  // Register `page` as the cached copy of prompt page `index` (tokens [index * kPage, +kPage))
  // with chain hash h. Returns false if another page already holds this content.
  bool register_page(int page, uint64_t h, const int* tokens);
  int lookup(uint64_t h) const {
    auto it = table_.find(h);
    return it == table_.end() ? -1 : it->second;
  }

  // ---- KDA state snapshots (attached to the registered page whose end they represent)
  int snapshot_of(int page) const { return page >= 0 ? snap_of_page_[page] : -1; }
  // A free snapshot slot for a save in the coming step (evicts the least recently used unpinned
  // snapshot if needed); -1 if every slot is pinned. The slot stays detached until attach().
  int alloc_snapshot();
  // Attach a saved snapshot to its page (false: the page already has one -> slot freed).
  bool attach_snapshot(int snap, int page);
  void free_snapshot(int snap);  // detach (if attached) and free
  bool snapshot_slot_available() const;  // alloc_snapshot() would find a slot
  void pin_snapshot(int snap) { ++snap_pins_[snap]; touch_snapshot(snap); }
  // A request restored this snapshot and will take a deeper one (its own prompt end): the
  // conversation has moved on, so it is evicted before snapshots that are still a conversation's
  // latest (TRT-LLM keeps the latest turn per conversation for the same reason).
  void supersede_snapshot(int snap) { snap_superseded_[snap] = 1; }
  void unpin_snapshot(int snap) { --snap_pins_[snap]; }
  void touch_snapshot(int snap) { snap_used_[snap] = ++clock_; }
  int num_snapshots() const { return (int)snap_page_.size(); }

  // ---- host tier
  void init_host(int num_host_pages, int num_host_snapshots);
  bool host() const { return !hhash_.empty(); }
  int num_host_pages() const { return (int)hhash_.size(); }
  int num_host_snapshots() const { return (int)hsnap_hash_.size(); }
  // GPU / host page caching the prompt page content (h, 64 tokens); -1 if none.
  int find(uint64_t h, const int* tokens) const;
  int find_host(uint64_t h, const int* tokens) const;
  // Host snapshot slot holding the state at the end of the page with chain hash h (-1: none).
  int host_snapshot(uint64_t h) const {
    auto it = hsnap_table_.find(h);
    return it == hsnap_table_.end() ? -1 : it->second;
  }
  // Fill GPU page `page` (allocated, unregistered) from host page hp in the coming step and
  // register it as prompt page content (h, tokens). False if the page cannot be registered.
  bool onboard_page(int hp, int page, uint64_t h, const int* tokens);
  // A GPU snapshot slot filled from host slot hs in the coming step, attached to GPU page `page`
  // (registered); -1 if no slot is free.
  int onboard_snapshot(int hs, int page);
  // Copies queued for the coming step: (GPU page / slot, host page / slot)
  std::vector<std::pair<int, int>> page_out, page_in, snap_out, snap_in;
  void end_step();  // after the step: unpin the host pages / slots read in it

  // ---- statistics (cumulative)
  int64_t reused_pages = 0, missed_pages = 0, alloc_new = 0;
  int64_t host_reused_pages = 0, offloaded_pages = 0, onboarded_pages = 0, offloaded_snaps = 0,
          onboarded_snaps = 0;

 private:
  void lru_remove(int page);
  void lru_push_back(int page);
  void evict(int page);  // drop the registration (and snapshot) of a cached page
  // host tier
  void offload(int page);            // copy a GPU page (and its snapshot) to the host tier
  void offload_snapshot(int snap);   // copy an attached GPU snapshot to the host tier
  int halloc();                      // free host page (evicts the least recently used one)
  int halloc_snapshot();             // free host snapshot slot (evicts the least recently used)
  void hlru_remove(int hp);
  void hlru_push_back(int hp);

  bool reuse_ = false;
  int num_pages_ = 0;
  std::vector<int> refcnt_;
  std::vector<uint64_t> hash_;     // chain hash of a registered page, 0 = not registered
  std::vector<int> tokens_;        // [num_pages * kPage] content of registered pages (verification)
  std::unordered_map<uint64_t, int> table_;
  std::vector<int> free_;          // unregistered free pages
  std::vector<int> prev_, next_;   // LRU list of evictable pages (head = least recently used)
  int head_ = -1, tail_ = -1, num_evictable_ = 0;
  // snapshots
  std::vector<int> snap_of_page_;  // per page
  std::vector<int> snap_page_;     // per snapshot slot: page it is attached to (-1 detached)
  std::vector<char> snap_busy_;    // allocated (detached save in flight, or attached)
  std::vector<int> snap_pins_;
  std::vector<uint64_t> snap_used_;
  std::vector<char> snap_superseded_;
  uint64_t clock_ = 0;
  // host tier
  std::vector<uint64_t> hhash_;    // per host page: chain hash, 0 = free
  std::vector<int> htokens_;       // [host pages * kPage] content (verification)
  std::unordered_map<uint64_t, int> htable_;
  std::vector<int> hfree_;
  std::vector<int> hprev_, hnext_;  // LRU list of host pages (head = least recently used)
  int hhead_ = -1, htail_ = -1;
  std::vector<char> hpinned_;       // read in the coming step
  std::vector<uint64_t> hsnap_hash_;  // per host snapshot slot: page chain hash, 0 = free
  std::unordered_map<uint64_t, int> hsnap_table_;
  std::vector<uint64_t> hsnap_used_;
  std::vector<char> hsnap_pinned_;
  std::vector<int> pinned_hp_, pinned_hs_;  // pinned for the coming step
};

}  // namespace glm
