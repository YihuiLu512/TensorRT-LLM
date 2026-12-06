#include "prefix_cache.h"

#include <algorithm>
#include <cstring>

#include "common.h"

namespace glm {

namespace {
inline uint64_t mix64(uint64_t x) {  // splitmix64 finalizer
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  x ^= x >> 31;
  return x;
}
}  // namespace

void PrefixCache::init(int num_pages, int num_snapshots, bool reuse) {
  reuse_ = reuse;
  num_pages_ = num_pages;
  refcnt_.assign(num_pages, 0);
  hash_.assign(num_pages, 0);
  tokens_.assign(reuse ? (size_t)num_pages * kPage : 0, 0);
  table_.clear();
  free_.clear();
  for (int p = num_pages - 1; p >= 0; --p) free_.push_back(p);
  prev_.assign(num_pages, -1);
  next_.assign(num_pages, -1);
  head_ = tail_ = -1;
  num_evictable_ = 0;
  snap_of_page_.assign(num_pages, -1);
  snap_page_.assign(num_snapshots, -1);
  snap_busy_.assign(num_snapshots, 0);
  snap_pins_.assign(num_snapshots, 0);
  snap_used_.assign(num_snapshots, 0);
  snap_superseded_.assign(num_snapshots, 0);
}

void PrefixCache::lru_remove(int p) {
  if (prev_[p] >= 0) next_[prev_[p]] = next_[p]; else head_ = next_[p];
  if (next_[p] >= 0) prev_[next_[p]] = prev_[p]; else tail_ = prev_[p];
  prev_[p] = next_[p] = -1;
  --num_evictable_;
}

void PrefixCache::lru_push_back(int p) {
  prev_[p] = tail_;
  next_[p] = -1;
  if (tail_ >= 0) next_[tail_] = p; else head_ = p;
  tail_ = p;
  ++num_evictable_;
}

void PrefixCache::evict(int p) {
  if (host()) offload(p);  // (copies the page and its snapshot before they are dropped)
  table_.erase(hash_[p]);
  hash_[p] = 0;
  if (snap_of_page_[p] >= 0) free_snapshot(snap_of_page_[p]);
}

// ---- host tier

void PrefixCache::init_host(int nh, int ns) {
  hhash_.assign(nh, 0);
  htokens_.assign((size_t)nh * kPage, 0);
  htable_.clear();
  hfree_.clear();
  for (int p = nh - 1; p >= 0; --p) hfree_.push_back(p);
  hprev_.assign(nh, -1);
  hnext_.assign(nh, -1);
  hhead_ = htail_ = -1;
  hpinned_.assign(nh, 0);
  hsnap_hash_.assign(ns, 0);
  hsnap_table_.clear();
  hsnap_used_.assign(ns, 0);
  hsnap_pinned_.assign(ns, 0);
}

void PrefixCache::hlru_remove(int hp) {
  if (hprev_[hp] >= 0) hnext_[hprev_[hp]] = hnext_[hp]; else hhead_ = hnext_[hp];
  if (hnext_[hp] >= 0) hprev_[hnext_[hp]] = hprev_[hp]; else htail_ = hprev_[hp];
  hprev_[hp] = hnext_[hp] = -1;
}

void PrefixCache::hlru_push_back(int hp) {
  hprev_[hp] = htail_;
  hnext_[hp] = -1;
  if (htail_ >= 0) hnext_[htail_] = hp; else hhead_ = hp;
  htail_ = hp;
}

int PrefixCache::halloc() {
  if (!hfree_.empty()) {
    const int hp = hfree_.back();
    hfree_.pop_back();
    return hp;
  }
  int hp = hhead_;
  while (hp >= 0 && hpinned_[hp]) hp = hnext_[hp];  // (pinned: read in the coming step)
  if (hp < 0) return -1;
  hlru_remove(hp);
  const uint64_t h = hhash_[hp];
  htable_.erase(h);
  hhash_[hp] = 0;
  // its snapshot is useless without the page (unless the page is still on the GPU)
  auto it = hsnap_table_.find(h);
  if (it != hsnap_table_.end() && !table_.count(h) && !hsnap_pinned_[it->second]) {
    hsnap_hash_[it->second] = 0;
    hsnap_table_.erase(it);
  }
  return hp;
}

int PrefixCache::halloc_snapshot() {
  const int n = num_host_snapshots();
  int best = -1;
  for (int s = 0; s < n; ++s) {
    if (hsnap_hash_[s] == 0) return s;
    if (!hsnap_pinned_[s] && (best < 0 || hsnap_used_[s] < hsnap_used_[best])) best = s;
  }
  if (best >= 0) {
    hsnap_table_.erase(hsnap_hash_[best]);
    hsnap_hash_[best] = 0;
  }
  return best;
}

void PrefixCache::offload(int p) {
  const uint64_t h = hash_[p];
  if (h == 0) return;
  auto it = htable_.find(h);
  if (it != htable_.end()) {  // already on the host (onboarded earlier): refresh it
    hlru_remove(it->second);
    hlru_push_back(it->second);
  } else {
    const int hp = halloc();
    if (hp >= 0) {
      hhash_[hp] = h;
      htable_[h] = hp;
      memcpy(&htokens_[(size_t)hp * kPage], &tokens_[(size_t)p * kPage], kPage * sizeof(int));
      hlru_push_back(hp);
      page_out.emplace_back(p, hp);
      ++offloaded_pages;
    }
  }
  if (snap_of_page_[p] >= 0) offload_snapshot(snap_of_page_[p]);
}

void PrefixCache::offload_snapshot(int s) {
  const int p = snap_page_[s];
  if (p < 0 || hash_[p] == 0 || !host()) return;
  const uint64_t h = hash_[p];
  auto it = hsnap_table_.find(h);
  if (it != hsnap_table_.end()) {
    hsnap_used_[it->second] = ++clock_;
    return;
  }
  const int hs = halloc_snapshot();
  if (hs < 0) return;
  hsnap_hash_[hs] = h;
  hsnap_table_[h] = hs;
  hsnap_used_[hs] = ++clock_;
  snap_out.emplace_back(s, hs);
  ++offloaded_snaps;
}

int PrefixCache::find(uint64_t h, const int* tokens) const {
  auto it = table_.find(h);
  if (it == table_.end()) return -1;
  return memcmp(&tokens_[(size_t)it->second * kPage], tokens, kPage * sizeof(int)) == 0 ? it->second
                                                                                    : -1;
}

int PrefixCache::find_host(uint64_t h, const int* tokens) const {
  auto it = htable_.find(h);
  if (it == htable_.end()) return -1;
  return memcmp(&htokens_[(size_t)it->second * kPage], tokens, kPage * sizeof(int)) == 0
             ? it->second
             : -1;
}

bool PrefixCache::snapshot_slot_available() const {
  for (int s = 0; s < num_snapshots(); ++s)
    if (!snap_busy_[s] || (snap_pins_[s] == 0 && snap_page_[s] >= 0)) return true;
  return false;
}

bool PrefixCache::onboard_page(int hp, int p, uint64_t h, const int* tokens) {
  if (!register_page(p, h, tokens)) return false;
  page_in.emplace_back(p, hp);
  hpinned_[hp] = 1;
  pinned_hp_.push_back(hp);
  hlru_remove(hp);
  hlru_push_back(hp);
  ++onboarded_pages;
  return true;
}

int PrefixCache::onboard_snapshot(int hs, int p) {
  hsnap_pinned_[hs] = 1;  // (alloc_snapshot may offload others: keep this one)
  const int s = alloc_snapshot();
  if (s < 0 || !attach_snapshot(s, p)) {
    hsnap_pinned_[hs] = 0;
    return -1;
  }
  pinned_hs_.push_back(hs);
  snap_in.emplace_back(s, hs);
  hsnap_used_[hs] = ++clock_;
  ++onboarded_snaps;
  return s;
}

void PrefixCache::end_step() {
  for (int hp : pinned_hp_) hpinned_[hp] = 0;
  for (int hs : pinned_hs_) hsnap_pinned_[hs] = 0;
  pinned_hp_.clear();
  pinned_hs_.clear();
}

int PrefixCache::alloc() {
  int p = -1;
  if (!free_.empty()) {
    p = free_.back();
    free_.pop_back();
  } else if (head_ >= 0) {
    p = head_;
    lru_remove(p);
    evict(p);
  } else {
    return -1;
  }
  refcnt_[p] = 1;
  ++alloc_new;
  return p;
}

void PrefixCache::ref(int p) {
  if (refcnt_[p]++ == 0 && hash_[p] != 0) lru_remove(p);
}

void PrefixCache::unref(int p) {
  CHECK(refcnt_[p] > 0, "page refcount underflow");
  if (--refcnt_[p] > 0) return;
  if (hash_[p] != 0)
    lru_push_back(p);
  else
    free_.push_back(p);
}

void PrefixCache::chain_hashes(const std::vector<int>& tokens, std::vector<uint64_t>& out) {
  const size_t n = tokens.size() / kPage;
  out.resize(n);
  uint64_t h = 0x6a09e667f3bcc909ull;
  for (size_t i = 0; i < n; ++i) {
    for (int j = 0; j < kPage; ++j)
      h = (h ^ (uint64_t)(uint32_t)tokens[i * kPage + j]) * 0x100000001b3ull;
    h = mix64(h + i);
    out[i] = h | 1;  // 0 marks unregistered pages
  }
}

int PrefixCache::match(const std::vector<int>& tokens, const std::vector<uint64_t>& hashes,
                       int max_pages, std::vector<int>& pages) const {
  pages.clear();
  if (!reuse_) return 0;
  const int n = std::min<int>(max_pages, (int)hashes.size());
  for (int i = 0; i < n; ++i) {
    auto it = table_.find(hashes[i]);
    if (it == table_.end()) break;
    const int p = it->second;
    if (memcmp(&tokens_[(size_t)p * kPage], &tokens[(size_t)i * kPage], kPage * sizeof(int)) != 0)
      break;  // hash collision
    pages.push_back(p);
  }
  return (int)pages.size();
}

bool PrefixCache::register_page(int p, uint64_t h, const int* tokens) {
  if (!reuse_ || hash_[p] != 0) return false;
  if (table_.count(h)) return false;
  table_[h] = p;
  hash_[p] = h;
  memcpy(&tokens_[(size_t)p * kPage], tokens, kPage * sizeof(int));
  if (refcnt_[p] == 0) {  // (registered pages are normally still referenced by their writer)
    auto it = std::find(free_.begin(), free_.end(), p);
    if (it != free_.end()) free_.erase(it);
    lru_push_back(p);
  }
  return true;
}

int PrefixCache::alloc_snapshot() {
  // a free slot, else the least recently used unpinned snapshot, superseded ones first
  const int n = num_snapshots();
  int best = -1;
  for (int s = 0; s < n; ++s) {
    if (!snap_busy_[s]) {
      best = s;
      break;
    }
    if (snap_pins_[s] == 0 && snap_page_[s] >= 0 &&
        (best < 0 || snap_superseded_[s] > snap_superseded_[best] ||
         (snap_superseded_[s] == snap_superseded_[best] && snap_used_[s] < snap_used_[best])))
      best = s;
  }
  if (best < 0) return -1;
  if (snap_busy_[best]) {  // evict the least recently used attached one (to the host tier)
    offload_snapshot(best);
    free_snapshot(best);
  }
  snap_busy_[best] = 1;
  snap_page_[best] = -1;
  snap_used_[best] = ++clock_;
  return best;
}

bool PrefixCache::attach_snapshot(int s, int p) {
  if (p < 0 || snap_of_page_[p] >= 0 || hash_[p] == 0) {
    free_snapshot(s);
    return false;
  }
  snap_of_page_[p] = s;
  snap_page_[s] = p;
  snap_superseded_[s] = 0;
  touch_snapshot(s);
  return true;
}

void PrefixCache::free_snapshot(int s) {
  if (snap_page_[s] >= 0) snap_of_page_[snap_page_[s]] = -1;
  snap_page_[s] = -1;
  snap_busy_[s] = 0;
  snap_pins_[s] = 0;
  snap_superseded_[s] = 0;
}

}  // namespace glm
