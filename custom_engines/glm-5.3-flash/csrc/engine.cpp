#include "engine.h"

#include <cuda_profiler_api.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <random>
#include <set>

#include "kernels/allreduce.h"

namespace glm {

#define NCCL_CHECK(expr)                                                                \
  do {                                                                                  \
    ncclResult_t _r = (expr);                                                           \
    if (_r != ncclSuccess) {                                                            \
      fprintf(stderr, "NCCL error %s at %s:%d\n", ncclGetErrorString(_r), __FILE__, __LINE__); \
      throw std::runtime_error("NCCL error");                                           \
    }                                                                                   \
  } while (0)

namespace {
constexpr int kPage = k::kMlaBlock;
// attention-DP conversation affinity: a request with at least this many cached prompt tokens on
// one group only runs there
constexpr int kAffinityMinTokens = 8192;
static_assert(kPage == PrefixCache::kPage, "prefix cache pages are KV cache pages");
int pages_for(int tokens) { return (int)cdiv(tokens, kPage); }
// Step handshake waits: spin (with a pause) for up to this long before blocking on the condition
// variable. Workers wait for the next step (the scheduler's turnaround is microseconds while
// requests run); the scheduler waits for a whole step (milliseconds; prefill steps longer).
// GLM_STEP_SPIN=0: block right away.
double step_spin_s(bool scheduler) {
  static const bool on = [] {
    const char* e = getenv("GLM_STEP_SPIN");
    return !(e && e[0] == '0');
  }();
  return on ? (scheduler ? 2.0 : 0.02) : 0.0;
}
inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");  // (Grace hosts: GB200 / GB300)
#endif
}
}  // namespace

Engine::Engine(EngineConfig cfg) : cfg_(std::move(cfg)) {
  mcfg_ = ModelConfig::load(cfg_.model_dir);
  const int tp = cfg_.tp_size;
  if (cfg_.devices.empty())
    for (int i = 0; i < tp; ++i) cfg_.devices.push_back(i);
  CHECK((int)cfg_.devices.size() == tp, "devices must match tp_size");
  // MoE layout (TRT-LLM Mapping): moe_tp * moe_ep = tp; default all tensor parallel
  int ep = cfg_.ep_size, mtp = cfg_.moe_tp_size;
  if (ep <= 0 && mtp <= 0) {
    ep = 1;
    mtp = tp;
  } else if (ep <= 0) {
    CHECK(tp % mtp == 0, "tp_size must be a multiple of moe_tensor_parallel_size");
    ep = tp / mtp;
  } else if (mtp <= 0) {
    CHECK(tp % ep == 0, "tp_size must be a multiple of moe_expert_parallel_size");
    mtp = tp / ep;
  }
  CHECK(ep * mtp == tp, "moe_tensor_parallel_size * moe_expert_parallel_size must equal tp_size");
  pc_moe_tp_ = mtp;
  pc_moe_ep_ = ep;
  dp_ = cfg_.enable_attention_dp ? tp : 1;
  max_seq_len_ = cfg_.max_seq_len > 0 ? std::min(cfg_.max_seq_len, mcfg_.max_position)
                                      : mcfg_.max_position;
  if (cfg_.mtp_num_draft_tokens > 0) {
    CHECK(mcfg_.num_mtp_layers > 0, "the checkpoint has no MTP layer");
    mtp_n_ = std::min(cfg_.mtp_num_draft_tokens, 3);
    if (mtp_n_ != cfg_.mtp_num_draft_tokens)
      LOG_WARN("mtp_num_draft_tokens=%d: at most 3 drafts per step are supported; using 3",
               cfg_.mtp_num_draft_tokens);
  }
  if (cfg_.snapshot_interval > 0)
    cfg_.snapshot_interval = (int)round_up(cfg_.snapshot_interval, kPage);
  eos_.insert(mcfg_.eos_ids.begin(), mcfg_.eos_ids.end());
  {
    const char* e = getenv("GLM_OVERLAP");  // overlap scheduling of steady decode steps (0: off)
    ov_env_ = !(e && e[0] == '0');
  }
  // MTP draft passes write up to 2N positions past the context
  max_blocks_ = (int)cdiv(max_seq_len_ + 2 * mtp_n_ + 1, k::kMlaBlock);
  CHECK(cfg_.max_num_tokens >= 1, "bad max_num_tokens");
}

Engine::~Engine() { shutdown(); }

void Engine::start() {
  const double t0 = now_sec();
  const int tp = cfg_.tp_size;
  LOG_INFO("loading %s with tp=%d (attention %s, MoE tp=%d x ep=%d; max_batch=%d, "
           "max_num_tokens=%d%s, max_seq_len=%d)",
           cfg_.model_dir.c_str(), tp, dp_ > 1 ? "data parallel" : "tensor parallel", pc_moe_tp_,
           pc_moe_ep_, cfg_.max_batch_size, cfg_.max_num_tokens, dp_ > 1 ? " per rank" : "",
           max_seq_len_);
  ck_ = std::make_unique<Checkpoint>(cfg_.model_dir);
  comms_.resize(tp);
  if (tp > 1) NCCL_CHECK(ncclCommInitAll(comms_.data(), tp, cfg_.devices.data()));
  runners_.resize(tp);
  // load weights in parallel, one thread per rank
  {
    std::vector<std::thread> ts;
    std::mutex err_mu;
    std::string err;
    for (int r = 0; r < tp; ++r) {
      ts.emplace_back([&, r] {
        try {
          ParallelConfig pc;
          pc.tp = tp;
          pc.rank = r;
          pc.adp = dp_ > 1;
          pc.moe_tp = pc_moe_tp_;
          pc.moe_ep = pc_moe_ep_;
          runners_[r] = std::make_unique<ModelRunner>(mcfg_, pc, cfg_.devices[r], comms_[r], mtp_n_);
          runners_[r]->load_weights(*ck_);
        } catch (const std::exception& e) {
          std::lock_guard<std::mutex> lk(err_mu);
          err = e.what();
        }
      });
    }
    for (auto& t : ts) t.join();
    CHECK(err.empty(), "weight loading failed: " + err);
  }
  LOG_INFO("weights loaded in %.1fs (%.1f GB per rank)", now_sec() - t0,
           runners_[0]->weight_bytes() / 1e9);
  // memory planning: equal on all ranks; take the minimum
  RunnerConfig rc;
  rc.max_num_tokens = cfg_.max_num_tokens;
  rc.max_batch = cfg_.max_batch_size;
  rc.max_seq_len = max_seq_len_;
  rc.max_blocks_per_seq = max_blocks_;
  rc.dp = dp_;
  int64_t min_pages = INT64_MAX, min_snaps = INT64_MAX;
  for (int r = 0; r < tp; ++r) {
    CUDA_CHECK(cudaSetDevice(cfg_.devices[r]));
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const size_t ws = runners_[r]->workspace_bytes(rc);
    const size_t slots = (size_t)(rc.max_batch + 1) * runners_[r]->slot_bytes();
    const size_t reserve = 3ull << 30;  // cuBLAS / NCCL / CUTLASS / fragmentation
    CHECK(free_b > ws + slots + reserve,
          "not enough GPU memory for workspace and state slots (free " +
              std::to_string(free_b >> 20) + " MiB after the weights; workspace " +
              std::to_string(ws >> 20) + " MiB for max_num_tokens " +
              std::to_string(rc.max_num_tokens) + (dp_ > 1 ? " per rank" : "") + ", state slots " +
              std::to_string(slots >> 20) + " MiB, reserve " + std::to_string(reserve >> 20) +
              " MiB): lower max_num_tokens or max_batch_size");
    double budget =
        (double)(free_b - ws - slots - reserve) * cfg_.kv_cache_free_gpu_memory_fraction;
    // prefix reuse: KDA state snapshots take up to 20% of the cache budget (at most two per
    // request slot), the rest is KV pages
    int64_t snaps = 0;
    if (cfg_.enable_block_reuse) {
      const double sb = (double)runners_[r]->snapshot_bytes();
      if (cfg_.num_snapshots >= 0)
        snaps = cfg_.num_snapshots;
      else
        snaps = std::min<int64_t>(2 * (int64_t)rc.max_batch,
                                  std::max<int64_t>(std::min<int64_t>(16, (int64_t)(budget * 0.5 / sb)),
                                                    (int64_t)(budget * 0.2 / sb)));
      budget -= snaps * sb;
    }
    min_snaps = std::min(min_snaps, snaps);
    min_pages =
        std::min<int64_t>(min_pages, (int64_t)(budget / runners_[r]->page_bytes()) - 1);
    LOG_INFO("rank %d: free %.1f GB, workspace %.1f GB, state slots %.1f GB", r, free_b / 1e9,
             ws / 1e9, slots / 1e9);
  }
  CHECK(min_pages > 0, "no GPU memory left for the KV cache");
  num_pages_ = (int)std::min<int64_t>(min_pages, (int64_t)INT32_MAX / k::kMlaBlock);
  num_snaps_ = (int)min_snaps;
  rc.num_pages = num_pages_;
  rc.num_snapshots = num_snaps_;
  {
    std::vector<std::thread> ts;
    for (int r = 0; r < tp; ++r) ts.emplace_back([&, r] { runners_[r]->allocate(rc); });
    for (auto& t : ts) t.join();
  }
  LOG_INFO("KV cache: %d pages of %d tokens (%.2fM tokens)%s; %d state slots%s", num_pages_,
           k::kMlaBlock, num_pages_ * (double)k::kMlaBlock / 1e6, dp_ > 1 ? " per rank" : "",
           cfg_.max_batch_size, dp_ > 1 ? " per rank" : "");
  if (cfg_.enable_block_reuse)
    LOG_INFO("prefix reuse on: %d KDA state snapshots%s (%.1f MB each)", num_snaps_,
             dp_ > 1 ? " per rank" : "", runners_[0]->snapshot_bytes() / 1e6);
  // with attention-DP balance the ranks prefill in the same steps, so prefill takes whole
  // max_num_tokens chunks (AgentX DEP4 32 sessions, balance: 1024-token chunks 90.9 tok/s/user
  // p90, 33975 total tok/s/GPU; max_num_tokens chunks 92.2 / 36239)
  if (const char* c = getenv("GLM_ADP_PREFILL_CHUNK"))
    adp_prefill_chunk_ = std::max(0, atoi(c));
  else if (cfg_.adp_balance)
    adp_prefill_chunk_ = 0;
  if (dp_ > 1 && adp_prefill_chunk_ > 0)
    LOG_INFO("attention DP: prefill chunks of up to %d tokens while sessions decode", adp_prefill_chunk_);
  // custom all-reduce over NVLink peer memory (falls back to NCCL if peers are not reachable)
  const char* no_car = getenv("GLM_DISABLE_CUSTOM_AR");
  if (tp > 1 && tp <= k::kMaxTp && !(no_car && no_car[0] == '1')) {
    bool p2p = true;
    for (int a = 0; a < tp; ++a)
      for (int b = 0; b < tp; ++b) {
        if (a == b) continue;
        int ok = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&ok, cfg_.devices[a], cfg_.devices[b]));
        p2p &= ok != 0;
      }
    if (p2p) {
      for (int a = 0; a < tp; ++a) {
        CUDA_CHECK(cudaSetDevice(cfg_.devices[a]));
        for (int b = 0; b < tp; ++b) {
          if (a == b) continue;
          cudaError_t e = cudaDeviceEnablePeerAccess(cfg_.devices[b], 0);
          if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
          else CUDA_CHECK(e);
        }
      }
      k::ArPeers peers{};
      // custom all-reduce capacity in tokens (larger steps use NCCL)
      const char* ar_tok = getenv("GLM_AR_MAX_TOKENS");
      const size_t max_elems = (size_t)(ar_tok && *ar_tok ? atoi(ar_tok) : 1024) * mcfg_.hidden;
      for (int r = 0; r < tp; ++r)
        runners_[r]->alloc_custom_allreduce(max_elems, 128, &peers.buf[r], &peers.flags[r],
                                            &peers.keys[r]);
      for (int r = 0; r < tp; ++r) runners_[r]->set_ar_peers(peers);
      LOG_INFO("custom all-reduce enabled (one-shot up to %zu elements)", max_elems);
      if (dp_ == 1 && tp <= k::kSpMaxTp) {  // sequence-parallel boundaries over peer memory
        k::SpPeers sp{};
        for (int r = 0; r < tp; ++r) {
          auto [o, x, f] = runners_[r]->alloc_sp_p2p();
          sp.out[r] = o;
          sp.x[r] = x;
          sp.flags[r] = f;
          auto [xq, xs] = runners_[r]->sp_q_bufs();
          sp.xq[r] = xq;
          sp.xs[r] = xs;
        }
        for (int r = 0; r < tp; ++r) runners_[r]->set_sp_peers(sp);
        k::TsPeers ts{};  // (token-split MLA prefill attention: the same buffers, own counters)
        for (int r = 0; r < tp; ++r) {
          ts.out[r] = sp.out[r];
          ts.x[r] = sp.x[r];
          ts.flags[r] = runners_[r]->alloc_ts_flags();
        }
        for (int r = 0; r < tp; ++r) runners_[r]->set_ts_peers(ts);
      }
    } else {
      CHECK(dp_ == 1, "attention data parallelism needs GPU peer access");
      LOG_WARN("GPU peer access unavailable; using NCCL all-reduce only");
    }
  }
  if (dp_ > 1) {
    // MoE token exchange buffers (peer memory) for attention data parallelism
    CHECK(tp <= k::kDpMax, "attention DP supports at most 8 ranks");
    k::DpPeers peers{};
    peers.row_bytes_max = runners_[0]->dp_lamport_row_bytes();
    for (int r = 0; r < tp; ++r) {
      auto [g, rs] = runners_[r]->alloc_dp_exchange();
      peers.gather[r] = g;
      peers.rs[r] = rs;
    }
    for (int r = 0; r < tp; ++r) runners_[r]->set_dp_peers(peers);
    // decode: the KDA in_proj sharded over the ranks (kda_shard.h; every rank's receive rows or none)
    k::KpxPeers kpx{};
    bool kpx_all = true;
    for (int r = 0; r < tp; ++r) kpx_all &= (kpx.recv[r] = runners_[r]->kpx_buf()) != nullptr;
    if (kpx_all)
      for (int r = 0; r < tp; ++r) runners_[r]->set_kpx_peers(kpx);
    // KDA prefill split: every rank's KDA state / conv-state pools for the head-slice transfers
    k::KdaPoolPeers kp{};
    for (int r = 0; r < tp && r < k::kKdaMaxPeers; ++r) {
      auto [st, cv] = runners_[r]->kda_pools();
      kp.state[r] = st;
      kp.conv[r] = cv;
    }
    for (int r = 0; r < tp; ++r) runners_[r]->set_kda_peers(kp);
    // large-step exchanges (prefill chunks) over peer memory
    CHECK(tp <= k::kXMax, "attention-DP exchanges support at most 8 ranks");
    k::XPeers xp{};
    for (int r = 0; r < tp; ++r) runners_[r]->xchg_bufs(xp, r);
    for (int r = 0; r < tp; ++r) runners_[r]->set_x_peers(xp);
  }
  groups_.resize(dp_);
  for (auto& G : groups_) {
    for (int s = cfg_.max_batch_size - 1; s >= 0; --s) G.free_slots.push_back(s);
    G.cache.init(num_pages_, num_snaps_, cfg_.enable_block_reuse);
  }
  if (cfg_.enable_block_reuse && cfg_.host_cache_size > 0) {
    // host tier: KDA snapshots take up to 15% of it (at most 1024), pages the rest; every GPU
    // keeps its own copy of what it holds on the GPU
    const double hb = (double)cfg_.host_cache_size, pb = (double)runners_[0]->page_bytes(),
                 sb = (double)runners_[0]->snapshot_bytes();
    num_hsnaps_ = (int)std::min(1024.0, hb * 0.15 / sb);
    num_hpages_ = (int)std::min((double)INT32_MAX / kPage, (hb - num_hsnaps_ * sb) / pb);
    const double t1 = now_sec();
    std::vector<std::thread> ts;
    std::mutex err_mu;
    std::string err;
    for (int r = 0; r < tp; ++r)
      ts.emplace_back([&, r] {
        try {
          runners_[r]->alloc_host(num_hpages_, num_hsnaps_);
        } catch (const std::exception& e) {
          std::lock_guard<std::mutex> lk(err_mu);
          err = e.what();
        }
      });
    for (auto& t : ts) t.join();
    CHECK(err.empty(), "host tier allocation failed: " + err);
    for (auto& G : groups_) G.cache.init_host(num_hpages_, num_hsnaps_);
    LOG_INFO("prefix cache host tier: %d pages (%.2fM tokens) + %d KDA snapshots%s, %.1f GB pinned "
             "per GPU (%.1fs)", num_hpages_, num_hpages_ * (double)kPage / 1e6, num_hsnaps_,
             dp_ > 1 ? " per rank" : "", (num_hpages_ * pb + num_hsnaps_ * sb) / 1e9, now_sec() - t1);
  }
  if (mtp_n_) LOG_INFO("MTP speculative decoding: %d draft token(s) per step", mtp_n_);
  if (cfg_.cuda_graph_max_batch_size > 0) {
    // decode graphs hold (1 + drafts) tokens per sequence
    const int mx = std::min({cfg_.cuda_graph_max_batch_size, cfg_.max_batch_size,
                             cfg_.max_num_tokens / (1 + mtp_n_)});
    // every batch up to 8 and steps of 2 / 4 to 32: a decode step padded to the next size pays for
    // its dummy sequences (their tokens go through the MoE: more distinct experts' weights read;
    // decode 110K context, TP4, MTP 3: B3 / B5 / B6 / B7 -6.7 / -9.2 / -6.9 / -4.4% vs padded to
    // 4 / 8 / 8 / 8)
    std::vector<int> sizes{1,  2,  3,  4,  5,  6,   7,   8,   10,  12,  14,  16,  20,  24,  28,
                           32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448,
                           512};
    if (const char* e = getenv("GLM_GRAPH_SIZES")) {  // (A/B: comma-separated batch sizes)
      sizes.clear();
      for (const char* p = e; *p;) {
        sizes.push_back(atoi(p));
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
      }
      std::sort(sizes.begin(), sizes.end());
    }
    for (int b : sizes)
      if (b > 0 && b < mx && (graph_sizes_.empty() || b > graph_sizes_.back()))
        graph_sizes_.push_back(b);
    graph_sizes_.push_back(mx);
  }
  for (int r = 0; r < tp; ++r) workers_.emplace_back(&Engine::worker_loop, this, r);
  if (cfg_.warmup) warmup();
  sched_ = std::thread(&Engine::scheduler_loop, this);
  LOG_INFO("engine ready in %.1fs", now_sec() - t0);
}

void Engine::shutdown() {
  if (shutdown_called_.exchange(true)) return;
  stop_.store(true, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lk(step_mu_);
    step_cv_.notify_all();
  }
  in_cv_.notify_all();
  if (sched_.joinable()) sched_.join();
  for (auto& w : workers_)
    if (w.joinable()) w.join();
  runners_.clear();
  for (auto c : comms_)
    if (c) ncclCommDestroy(c);
  comms_.clear();
  out_cv_.notify_all();
}

void Engine::add_request(int64_t id, std::vector<int> prompt, SamplingConfig params) {
  if (prompt.empty()) throw std::invalid_argument("empty prompt");
  if ((int)prompt.size() >= max_seq_len_)
    throw std::invalid_argument("prompt length " + std::to_string(prompt.size()) +
                                " exceeds max_seq_len " + std::to_string(max_seq_len_));
  for (int t : prompt)
    if (t < 0 || t >= mcfg_.vocab) throw std::invalid_argument("token id out of range");
  auto r = std::make_unique<Request>();
  r->id = id;
  r->prompt = std::move(prompt);
  r->params = std::move(params);
  r->params.max_tokens =
      std::max(1, std::min(r->params.max_tokens, max_seq_len_ - (int)r->prompt.size()));
  r->seed = r->params.seed >= 0 ? (uint64_t)r->params.seed : std::random_device{}();
  r->ban_ids = min_tokens_ban_ids(r->params.min_tokens, r->params.ignore_eos, r->params.stop_token_ids,
                                  mcfg_.eos_ids, mcfg_.vocab);
  if ((int)r->ban_ids.size() > kMaxMinTokensBanIds)
    throw std::invalid_argument("min_tokens with " + std::to_string(r->ban_ids.size()) +
                                " stop token ids (at most " + std::to_string(kMaxMinTokensBanIds) + ")");
  {
    std::lock_guard<std::mutex> lk(in_mu_);
    inbox_.push_back(std::move(r));
  }
  in_cv_.notify_one();
}

void Engine::abort_request(int64_t id) {
  {
    std::lock_guard<std::mutex> lk(in_mu_);
    aborts_.push_back(id);
  }
  in_cv_.notify_one();
}

std::vector<Response> Engine::get_responses(int timeout_ms) {
  std::unique_lock<std::mutex> lk(out_mu_);
  out_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                   [&] { return !outbox_.empty() || stop_; });
  std::vector<Response> out(std::make_move_iterator(outbox_.begin()),
                            std::make_move_iterator(outbox_.end()));
  outbox_.clear();
  return out;
}

std::vector<EngineStats> Engine::drain_stats() {
  std::lock_guard<std::mutex> lk(out_mu_);
  std::vector<EngineStats> s;
  s.swap(stats_);
  return s;
}

void Engine::emit(std::vector<Response>&& rs) {
  if (rs.empty()) return;
  {
    std::lock_guard<std::mutex> lk(out_mu_);
    for (auto& r : rs) outbox_.push_back(std::move(r));
  }
  out_cv_.notify_all();
}

void Engine::worker_loop(int rank) {
  int64_t seen = 0;
  const int g = group_of_rank(rank);
  const double spin = step_spin_s(false);
  while (true) {
    const StepInput* in = nullptr;
    StepOutput* out = nullptr;
    const double t0 = spin > 0 ? now_sec() : 0.0;
    for (int i = 0; spin > 0 && step_gen_.load(std::memory_order_acquire) <= seen && !stop_; ++i) {
      cpu_relax();
      if ((i & 1023) == 1023 && now_sec() - t0 > spin) break;
    }
    if (step_gen_.load(std::memory_order_acquire) <= seen) {
      std::unique_lock<std::mutex> lk(step_mu_);
      step_cv_.wait(lk, [&] { return stop_ || step_gen_.load() > seen; });
    }
    if (stop_ && step_gen_.load() <= seen) return;
    seen = step_gen_.load(std::memory_order_acquire);
    in = &(*cur_in_)[g];
    if (runners_[rank]->out_rank()) out = &cur_out_[g];
    std::string err;
    try {
      if (cur_kind_ == 2)
        runners_[rank]->forward_next(ov_next_, out);
      else
        runners_[rank]->forward(*in, out, cur_kind_ == 1);
    } catch (const std::exception& e) {
      err = e.what();
    }
    if (!err.empty()) {
      std::lock_guard<std::mutex> lk(step_mu_);
      worker_error_ = err;
    }
    if (done_count_.fetch_add(1, std::memory_order_acq_rel) + 1 == cfg_.tp_size) {
      std::lock_guard<std::mutex> lk(step_mu_);  // (a scheduler that stopped spinning)
      done_cv_.notify_all();
    }
  }
}

void Engine::run_step(const std::vector<StepInput>& in, std::vector<StepOutput>& out) {
  run_job(0, in, out);
}

void Engine::run_job(int kind, const std::vector<StepInput>& in, std::vector<StepOutput>& out) {
  cur_kind_ = kind;
  cur_in_ = &in;
  cur_out_.assign(in.size(), StepOutput());
  done_count_.store(0, std::memory_order_relaxed);
  step_gen_.fetch_add(1, std::memory_order_release);  // publishes cur_in_ / cur_out_
  {
    std::lock_guard<std::mutex> lk(step_mu_);  // (workers that stopped spinning)
    step_cv_.notify_all();
  }
  const double spin = step_spin_s(true);
  const double t0 = spin > 0 ? now_sec() : 0.0;
  for (int i = 0; spin > 0 && done_count_.load(std::memory_order_acquire) < cfg_.tp_size; ++i) {
    cpu_relax();
    if ((i & 1023) == 1023 && now_sec() - t0 > spin) break;
  }
  if (done_count_.load(std::memory_order_acquire) < cfg_.tp_size) {
    std::unique_lock<std::mutex> lk(step_mu_);
    done_cv_.wait(lk, [&] { return done_count_.load() == cfg_.tp_size; });
  }
  {
    std::lock_guard<std::mutex> lk(step_mu_);
    if (!worker_error_.empty()) throw std::runtime_error(worker_error_);
  }
  out = std::move(cur_out_);
  cur_out_.clear();
}

void Engine::release(Request* r) {
  if (r->group >= 0) {
    Group& G = groups_[r->group];
    if (r->slot >= 0) G.free_slots.push_back(r->slot);
    for (int p : r->pages) G.cache.unref(p);
    if (r->restore_snap >= 0) G.cache.unpin_snapshot(r->restore_snap);
  }
  r->restore_snap = -1;
  r->slot = -1;
  r->group = -1;
  r->pages.clear();
}

void Engine::finish(Request* r, const std::string& reason, int stop_tok,
                    std::vector<Response>& outv) {
  Response resp;
  resp.request_id = r->id;
  resp.finished = true;
  resp.finish_reason = reason;
  resp.stop_token_id = stop_tok;
  resp.num_prompt_tokens = (int)r->prompt.size();
  resp.num_generated_tokens = (int)r->output.size();
  resp.num_cached_tokens = std::max(0, r->cached);
  outv.push_back(std::move(resp));
}

// Longest cached prefix of r's prompt in group G that ends at a KDA snapshot (the reuse point,
// returned in tokens): its pages and snapshot. branch: a further page boundary up to which the
// prompt matches the cache but no snapshot exists (0 if none) -> a snapshot is taken there.
int Engine::prefix_match(Group& G, Request* r, Match& m) {
  m = Match();
  if (!G.cache.reuse()) return 0;
  const int ctx = (int)(r->prompt.size() + r->output.size());
  // at least one token is computed (its logits are sampled)
  const int max_pages = std::min((int)r->hashes.size(), (ctx - 1) / kPage);
  G.cache.match(r->prompt, r->hashes, max_pages, m.pages);
  if (G.cache.host()) {
    // continue page by page: on the GPU, else in the host tier (a released prompt's pages leave
    // the GPU in LRU order, leading pages first)
    for (int i = (int)m.pages.size(); i < max_pages; ++i) {
      const int* tok = &r->prompt[(size_t)i * kPage];
      const int p = G.cache.find(r->hashes[i], tok);
      // (a GPU page under this hash with other content: a hash collision, stop)
      if (p < 0 && G.cache.lookup(r->hashes[i]) >= 0) break;
      const int hp = p >= 0 ? -1 : G.cache.find_host(r->hashes[i], tok);
      if (p < 0 && hp < 0) break;
      m.pages.push_back(p);
      m.hpages.resize(m.pages.size(), -1);
      m.hpages.back() = hp;
    }
  }
  m.hpages.resize(m.pages.size(), -1);
  const int M = (int)m.pages.size();
  // reusable up to the deepest page with a snapshot (a host one needs a free GPU slot)
  const bool host_snap = G.cache.host() && G.cache.snapshot_slot_available();
  int k = M;
  for (; k > 0; --k) {
    const int i = k - 1;
    if (m.pages[i] >= 0 && G.cache.snapshot_of(m.pages[i]) >= 0) {
      m.snap = G.cache.snapshot_of(m.pages[i]);
      break;
    }
    if (host_snap && (m.hsnap = G.cache.host_snapshot(r->hashes[i])) >= 0) break;
  }
  if (M > k) m.branch = M * kPage;
  m.pages.resize(k);
  m.hpages.resize(k);
  for (int p : m.pages) m.on_gpu += p >= 0;
  m.reuse = k * kPage;
  return m.reuse;
}

void Engine::take_match(Group& G, Request* r, const Match& m) {
  for (size_t i = 0; i < m.pages.size(); ++i)
    if (m.pages[i] < 0)
      CHECK(G.cache.onboard_page(m.hpages[i], r->pages[i], r->hashes[i], &r->prompt[i * kPage]),
            "host tier: prompt page cached twice");
  int snap = m.snap;
  if (m.hsnap >= 0) snap = G.cache.onboard_snapshot(m.hsnap, r->pages[m.pages.size() - 1]);
  CHECK(m.reuse == 0 || snap >= 0, "host tier: no GPU slot for a reused snapshot");
  if (r->restore_snap >= 0) G.cache.unpin_snapshot(r->restore_snap);
  r->restore_snap = snap;
  if (snap >= 0) G.cache.pin_snapshot(snap);
}

bool Engine::admit(Request* r) {
  const int ctx = (int)(r->prompt.size() + r->output.size());
  const int extra = 2 * mtp_n_;
  const int need_total = pages_for(ctx + 1 + extra);
  if (cfg_.enable_block_reuse && r->hashes.empty() && (int)r->prompt.size() >= kPage)
    PrefixCache::chain_hashes(r->prompt, r->hashes);
  // pick the group: among groups that can take it, prefer the longest reusable prefix within a
  // small load imbalance, then the least loaded. Conversation affinity (attention DP, TRT-LLM's
  // kv_cache_routing_conversation_affinity; here inferred from the cached prefix instead of a
  // session id): a long cached prefix on one group (agentic sessions: 100K+ tokens) is worth
  // waiting for, since recomputing it elsewhere costs far more than a busy group.
  // (each group's match once: the scheduler runs between steps, on the critical path)
  std::vector<Match> mm(dp_);
  std::vector<int> mreuse(dp_);
  for (int g = 0; g < dp_; ++g) mreuse[g] = prefix_match(groups_[g], r, mm[g]);
  r->affinity_wait = false;
  int aff = -1;
  if (dp_ > 1 && cfg_.enable_block_reuse && cfg_.adp_conversation_affinity)
    for (int g = 0; g < dp_; ++g)
      if (mreuse[g] >= kAffinityMinTokens &&
          (aff < 0 || mreuse[g] > mreuse[aff] ||
           (mreuse[g] == mreuse[aff] && groups_[g].running.size() < groups_[aff].running.size())))
        aff = g;
  r->affinity_group = aff;
  int min_load = INT32_MAX;
  for (auto& G : groups_) min_load = std::min(min_load, (int)G.running.size());
  const int slack = std::max(2, cfg_.max_batch_size / 16);
  int best = -1, best_reuse = -1, best_load = 0;
  for (int g = 0; g < dp_; ++g) {
    Group& G = groups_[g];
    if (aff >= 0 && g != aff) continue;
    // a group an earlier request is waiting for takes no later requests in this scan
    if (g < (int)adm_reserved_.size() && adm_reserved_[g]) continue;
    if (G.free_slots.empty()) continue;
    const Match& m = mm[g];
    const int reuse = mreuse[g];
    int evictable = 0;  // matched GPU pages counted as available but taken by this request
    for (int p : m.pages) evictable += p >= 0 && G.cache.refs(p) == 0;
    const int need_new = need_total - m.on_gpu;  // (host-matched pages need GPU pages too)
    // one page of headroom per running request (decode growth)
    if (need_new > G.cache.available() - evictable - (int)G.running.size()) continue;
    const int load = (int)G.running.size();
    const bool balanced = load <= min_load + slack;
    const bool better =
        best < 0 ||
        (balanced && (best_load > min_load + slack || reuse > best_reuse ||
                      (reuse == best_reuse && load < best_load))) ||
        (!balanced && best_load > min_load + slack && load < best_load);
    if (better) {
      best = g;
      best_reuse = reuse;
      best_load = load;
    }
  }
  if (best < 0) {
    r->affinity_wait = aff >= 0;
    return false;
  }
  Group& G = groups_[best];
  const Match& m = mm[best];
  r->group = best;
  r->slot = G.free_slots.back();
  G.free_slots.pop_back();
  // the matched GPU pages first (the allocations below may evict unreferenced cached pages), then
  // pages for the rest of the context; host-matched pages are filled before the step
  for (int p : m.pages)
    if (p >= 0) G.cache.ref(p);
  r->pages.clear();
  const int total = pages_for(ctx);
  for (int i = 0; i < total; ++i)
    r->pages.push_back(i < (int)m.pages.size() && m.pages[i] >= 0 ? m.pages[i] : G.cache.alloc());
  r->pages_on_device = 0;
  r->num_computed = best_reuse;
  r->kda_replay = 0;
  r->restore_snap = -1;
  take_match(G, r, m);
  r->started = false;
  set_snap_points(r, best_reuse, m.branch);
  G.running.push_back(nullptr);  // filled by the caller (owns the unique_ptr)
  return true;
}

// KDA snapshots to take while prefilling: prompt end (last page boundary before it), the branch
// point and the periodic points, past the reuse point.
void Engine::set_snap_points(Request* r, int reuse, int branch) {
  r->snap_points.clear();
  r->registered = reuse / kPage;
  if (!cfg_.enable_block_reuse) return;
  const int L = (int)r->prompt.size();
  std::vector<int> pts;
  pts.push_back((L - 1) / kPage * kPage);
  if (branch > 0) pts.push_back(branch);
  if (cfg_.snapshot_interval > 0)
    for (int p = cfg_.snapshot_interval; p <= L; p += cfg_.snapshot_interval) pts.push_back(p);
  std::sort(pts.begin(), pts.end());
  for (int p : pts)
    if (p > reuse && p <= L && p / kPage <= (int)r->hashes.size() &&
        (r->snap_points.empty() || r->snap_points.back() != p))
      r->snap_points.push_back(p);
}

// Late prefix matching: requests admitted together (or waiting behind others' chunks) match the
// cache again right before their first chunk, picking up pages and snapshots that requests
// scheduled before them have produced since.
void Engine::rematch(Group& G, Request* r) {
  Match m;
  const int reuse = prefix_match(G, r, m);
  if (reuse <= r->num_computed) {
    if (reuse == r->num_computed) set_snap_points(r, reuse, m.branch);  // (deeper branch point)
    return;
  }
  // GPU-cached pages replace the request's own; host-matched ones are filled into its own pages
  // (beyond its earlier match: fresh and unregistered)
  for (size_t i = 0; i < m.pages.size(); ++i) {
    if (m.pages[i] < 0 || r->pages[i] == m.pages[i]) continue;
    G.cache.ref(m.pages[i]);
    G.cache.unref(r->pages[i]);
    r->pages[i] = m.pages[i];
  }
  take_match(G, r, m);
  r->pages_on_device = 0;  // re-upload the block table
  r->num_computed = reuse;
  set_snap_points(r, reuse, m.branch);
}

// Register r's completed prompt pages in the prefix cache.
void Engine::register_pages(Request* r) {
  if (!cfg_.enable_block_reuse || r->group < 0) return;
  Group& G = groups_[r->group];
  const int done = std::min((int)r->hashes.size(), r->num_computed / kPage);
  for (int i = r->registered; i < done; ++i)
    G.cache.register_page(r->pages[i], r->hashes[i], &r->prompt[(size_t)i * kPage]);
  r->registered = std::max(r->registered, done);
}

void Engine::add_dummy_seq(StepInput& in, int ntok, bool sampled) {
  // a sequence on the reserved dummy slot / page (graph padding, idle attention-DP ranks)
  const int dummy = cfg_.max_batch_size;
  const int t0 = (int)in.token_ids.size();
  for (int j = 0; j < ntok; ++j) {
    in.token_ids.push_back(0);
    in.positions.push_back(j);
    in.token_slot.push_back(dummy);
    if (sampled) {
      in.sample_idx.push_back(t0 + j);
      k::SampleParams sp{};
      sp.temperature = 0.f;
      sp.top_p = 1.f;
      sp.num_logprobs = -1;
      in.sample_params.push_back(sp);
    }
    if (mtp_n_) {
      in.mtp_ids.push_back(0);
      in.mtp_src.push_back(-1);
    }
  }
  if (mtp_n_ && sampled) {
    in.spec_row0.push_back((int)in.sample_idx.size() - ntok);
    in.spec_nrows.push_back(ntok);
  }
  in.slots.push_back(dummy);
  in.kda_slots.push_back(dummy);
  in.kda_replay.push_back(0);
  in.has_state.push_back(0);
  if (in.cu_seqlens.empty()) in.cu_seqlens.push_back(0);
  in.cu_seqlens.push_back(t0 + ntok);
  in.max_kv_len = std::max(in.max_kv_len, ntok);
}

bool Engine::schedule_step(std::vector<StepInput>& ins, std::vector<std::vector<SeqStep>>& seqs) {
  // admission (FCFS) while some group has a slot and the prompt's pages; with attention DP a
  // request that waits for the group holding its cached prefix does not block the ones behind it
  // (that group is reserved for it until the next step)
  adm_reserved_.assign(dp_, 0);
  for (size_t i = 0; i < waiting_.size();) {
    Request* r = waiting_[i].get();
    const int ctx = (int)(r->prompt.size() + r->output.size());
    if (pages_for(ctx + 1 + 2 * mtp_n_) > num_pages_) {
      std::vector<Response> outv;
      Response resp;
      resp.request_id = r->id;
      resp.finished = true;
      resp.finish_reason = "error";
      resp.error = "request needs more KV cache than available";
      outv.push_back(std::move(resp));
      emit(std::move(outv));
      waiting_.erase(waiting_.begin() + i);
      continue;
    }
    if (!admit(r)) {
      if (r->affinity_wait) {
        adm_reserved_[r->affinity_group] = 1;
        ++i;
        continue;
      }
      break;
    }
    groups_[r->group].running.back() = std::move(waiting_[i]);
    waiting_.erase(waiting_.begin() + i);
  }
  // attention-DP balance (TRT-LLM's attention_dp_config.enable_balance, PyExecutor
  // _balance_adp_requests): prefill work (new prompts and further chunks) runs only in steps where
  // every rank has some, so ranks prefill together instead of one rank's chunk stalling the others'
  // decodes at the MoE exchanges; while not every rank has prefill work it is held back, for up to
  // timeout_iters steps or right away when some rank has nothing to decode. The wait counter also
  // runs while no rank has prefill work, as TRT-LLM's does. GLM_ADP_BALANCE=start: the earlier form
  // (only new prompts held, the counter runs only while one waits).
  hold_prefills_ = false;
  if (dp_ > 1 && cfg_.adp_balance) {
    auto ctx_len = [](const Request* r) { return (int)(r->prompt.size() + r->output.size()); };
    static const bool start_only = [] {
      const char* e = getenv("GLM_ADP_BALANCE");
      return e && std::string(e) == "start";
    }();
    bool all_ctx = true, all_gen = true, all_free = true, any_new = false;
    for (auto& G : groups_) {
      int nctx = 0, ngen = 0;
      for (auto& up : G.running) {
        const int rem = ctx_len(up.get()) - up->num_computed;
        if (start_only ? !up->started : rem > 1) ++nctx;
        else if (rem == 1) ++ngen;
      }
      any_new |= nctx > 0;
      all_ctx &= nctx > 0;
      all_gen &= ngen > 0;
      all_free &= ngen < cfg_.max_batch_size;
    }
    if (start_only) {
      if (any_new) {
        if (all_ctx) {
          adp_wait_ = 0;
          if (all_gen && adp_batch_wait_ < cfg_.adp_batching_wait_iters) {
            ++adp_batch_wait_;
            hold_prefills_ = true;
          } else {
            adp_batch_wait_ = 0;
          }
        } else if (all_gen && ++adp_wait_ < cfg_.adp_timeout_iters) {
          hold_prefills_ = true;
        } else {
          adp_wait_ = 0;
        }
      }
    } else if (all_free && all_ctx) {
      adp_wait_ = 0;
      if (all_gen) {
        if (adp_batch_wait_ < cfg_.adp_batching_wait_iters) {
          ++adp_batch_wait_;
          hold_prefills_ = true;
        } else {
          adp_batch_wait_ = 0;
        }
      }
    } else {
      hold_prefills_ = true;
      if (++adp_wait_ >= cfg_.adp_timeout_iters || !all_gen) {
        adp_wait_ = 0;
        hold_prefills_ = false;
      }
    }
    hold_started_ = !start_only;
  }
  // attention DP: while any GPU has a decoding session, prefill goes in smaller chunks (one GPU's
  // chunk stalls every GPU's decodes at the MoE exchanges: 4K tokens at 100K+ context take ~0.4 s)
  adp_decoding_ = false;
  if (dp_ > 1 && adp_prefill_chunk_ > 0)
    for (auto& G : groups_)
      for (auto& up : G.running)
        adp_decoding_ |= up && up->started &&
                         (int)(up->prompt.size() + up->output.size()) - up->num_computed == 1;
  ins.assign(dp_, StepInput());
  seqs.assign(dp_, {});
  bool any = false;
  for (int g = 0; g < dp_; ++g) {
    schedule_group(g, ins[g], seqs[g]);
    any |= !ins[g].token_ids.empty();
  }
  for (int g = 0; g < dp_; ++g) {
    const StepInput& in = ins[g];
    if (!in.page_out.empty() || !in.page_in.empty() || !in.snap_out.empty() || !in.snap_in.empty()) {
      if (!any && in.token_ids.empty()) add_dummy_seq(ins[g], 1, false);
      any = true;
    }
  }
  return any;
}

void Engine::schedule_group(int g, StepInput& in, std::vector<SeqStep>& seqs) {
  Group& G = groups_[g];
  auto& running = G.running;
  // A request's context is prompt + output; tokens [num_computed, ctx) still have to be run
  // through the model (1 for a decode step; more for a (re)prefill). KV pages are allocated on
  // demand; when decode growth runs out of pages the newest running request is preempted and
  // later recomputed from its full context (its generated tokens are not emitted again).
  // With N MTP drafts a decode step also runs the drafts at positions ctx .. ctx + N - 1 and the
  // chained draft passes write up to position ctx + 2N - 1 (scratch, overwritten later).
  auto ctx_len = [](const Request* r) { return (int)(r->prompt.size() + r->output.size()); };
  auto ctx_tok = [](const Request* r, int pos) {
    return pos < (int)r->prompt.size() ? r->prompt[pos] : r->output[pos - r->prompt.size()];
  };
  auto grow = [&](Request* r, int tokens) -> bool {
    const int need = pages_for(tokens) - (int)r->pages.size();
    if (need <= 0) return true;
    if (need > G.cache.available()) return false;
    for (int i = 0; i < need; ++i) r->pages.push_back(G.cache.alloc());
    return true;
  };
  const int extra = 2 * mtp_n_;  // page headroom past the context for verification / drafting
  // decode growth: preempt the newest requests until every decoding request has its pages
  while (!running.empty()) {
    int need = 0;
    for (auto& up : running)
      if (ctx_len(up.get()) - up->num_computed == 1)
        need += std::max(0, pages_for(ctx_len(up.get()) + extra) - (int)up->pages.size());
    if (need <= G.cache.available()) break;
    if (running.size() <= 1) {
      // a single request has exhausted the KV cache: stop it
      std::vector<Response> outv;
      finish(running.back().get(), "length", -1, outv);
      release(running.back().get());
      running.pop_back();
      emit(std::move(outv));
      break;
    }
    std::unique_ptr<Request> victim = std::move(running.back());
    running.pop_back();
    register_pages(victim.get());
    release(victim.get());
    victim->num_computed = 0;
    victim->pages_on_device = 0;
    victim->kda_replay = 0;
    victim->started = false;
    LOG_WARN("KV cache full: preempting request %lld (%d tokens) for recompute",
             (long long)victim->id, ctx_len(victim.get()));
    waiting_.push_front(std::move(victim));
  }
  int budget = cfg_.max_num_tokens;
  // KDA chunked prefill handles up to max_num_tokens / 64 + 64 chunks per step
  int chunks_left = cfg_.max_num_tokens / 64 + 64;
  // n context tokens from `start` (then ndraft MTP drafts); sampled at the last context token
  // and at every draft
  auto add_seq = [&](Request* r, int start, int n, bool sample, int ndraft) {
    const int t0 = (int)in.token_ids.size();
    const int ntok = n + ndraft;
    const int row = sample ? (int)in.sample_idx.size() : -1;
    const int seq = (int)in.slots.size();
    for (int i = 0; i < ntok; ++i) {
      const int pos = start + i;
      in.token_ids.push_back(i < n ? ctx_tok(r, pos)
                                   : (i - n < (int)r->drafts.size() ? r->drafts[i - n] : 0));
      in.positions.push_back(pos);
      in.token_slot.push_back(r->slot);
      if (mtp_n_) {
        // the MTP input at position pos is the token at pos + 1: from the context, or the
        // token sampled in this step (at the last context token / a draft)
        if (i < n && pos + 1 < ctx_len(r)) {
          in.mtp_ids.push_back(ctx_tok(r, pos + 1));
          in.mtp_src.push_back(-1);
        } else {
          in.mtp_ids.push_back(0);
          in.mtp_src.push_back(row + i - (n - 1));
        }
      }
    }
    in.slots.push_back(r->slot);
    in.kda_slots.push_back(r->slot);
    in.kda_replay.push_back(ndraft > 0 && start > 0 ? r->kda_replay : 0);
    in.has_state.push_back(start > 0 ? 1 : 0);
    in.cu_seqlens.push_back(t0 + ntok);
    in.max_kv_len = std::max(in.max_kv_len, start + ntok);
    if (r->restore_snap >= 0) {  // reused prefix: load its KDA state before this step
      in.kda_restore.emplace_back(r->restore_snap, r->slot);
      // (a request whose prompt reaches further takes a deeper snapshot: this one is superseded)
      if (!r->snap_points.empty()) G.cache.supersede_snapshot(r->restore_snap);
      G.unpin_after_step.push_back(r->restore_snap);
      r->restore_snap = -1;
    }
    if (!r->started) {
      r->started = true;
      if (r->cached < 0) {  // first admission: report the reused prompt tokens
        r->cached = start;
        G.cache.reused_pages += start / kPage;
        G.cache.missed_pages += std::max(0, (int)r->hashes.size() - start / kPage);
      }
    }
    if (r->pages_on_device < (int)r->pages.size()) {
      BlockTableUpdate u;
      u.slot = r->slot;
      u.start = r->pages_on_device;
      u.pages.assign(r->pages.begin() + r->pages_on_device, r->pages.end());
      in.bt_updates.push_back(std::move(u));
      r->pages_on_device = (int)r->pages.size();
    }
    int spec = -1;
    if (sample) {
      if (mtp_n_) {
        spec = (int)in.spec_row0.size();
        in.spec_row0.push_back(row);
        in.spec_nrows.push_back(1 + ndraft);
      }
      append_min_tokens_bans(in.bans, (int)in.sample_idx.size(), 1 + ndraft, (int)r->output.size(),
                             r->params.min_tokens, r->ban_ids);
      for (int i = 0; i < 1 + ndraft; ++i) {
        in.sample_idx.push_back(t0 + n - 1 + i);
        k::SampleParams sp;
        sp.temperature = r->params.temperature;
        sp.top_p = r->params.top_p;
        sp.top_k = r->params.top_k;
        sp.min_p = r->params.min_p;
        sp.seed = r->seed;
        sp.step = (uint64_t)r->output.size() + i;
        sp.num_logprobs = r->params.logprobs;
        in.sample_params.push_back(sp);
      }
    }
    SeqStep ss{r, n, row, ndraft, spec, {}};
    // KDA state snapshots at page boundaries in (start, start + n] (prefill chunks only)
    if (ndraft == 0 && n > 1)
      for (int p : r->snap_points) {
        if (p <= start || p > start + n) continue;
        if ((p - start) % 64 != 0 && p != start + n) continue;
        const int page = G.cache.lookup(r->hashes[p / kPage - 1]);
        if (page >= 0 && G.cache.snapshot_of(page) >= 0) continue;  // already cached
        const int snap = G.cache.alloc_snapshot();
        if (snap < 0) break;
        in.kda_save.push_back({seq, p - start, snap});
        ss.snaps.emplace_back(p, snap);
      }
    seqs.push_back(std::move(ss));
  };
  in.cu_seqlens.push_back(0);
  // decode requests first (one token each, plus the MTP drafts)
  for (auto& up : running) {
    Request* r = up.get();
    if (ctx_len(r) - r->num_computed != 1 || budget < 1 + mtp_n_) continue;
    grow(r, ctx_len(r) + extra);  // guaranteed by the preemption loop above
    add_seq(r, r->num_computed, 1, true, mtp_n_);
    budget -= 1 + mtp_n_;
  }
  in.num_decode = (int)in.slots.size();
  in.decode_tokens = 1 + mtp_n_;
  if (adp_decoding_) budget = std::min(budget, adp_prefill_chunk_);
  // then (re)prefill chunks, limited by the token budget, the free pages and the KDA chunks
  for (auto& up : running) {
    Request* r = up.get();
    if (hold_prefills_ && (hold_started_ || !r->started)) continue;  // attention-DP balance
    if (!r->started && cfg_.enable_block_reuse && budget > 0) rematch(G, r);
    const int remaining = ctx_len(r) - r->num_computed;
    if (remaining <= 1 || budget <= 0 || chunks_left <= 0) continue;
    if (!cfg_.enable_chunked_prefill && remaining > budget) continue;
    int n = std::min({remaining, budget, chunks_left * 64});
    // with prefix reuse, chunks end on page boundaries (snapshots at page boundaries); a chunk
    // that cannot reach one waits for the next step
    auto align = [&](int m) {
      if (cfg_.enable_block_reuse && m < remaining && cfg_.max_num_tokens >= kPage)
        return (r->num_computed + m) / kPage * kPage - r->num_computed;
      return m;
    };
    n = align(n);
    // the final chunk also needs room for the chained MTP draft positions
    auto room = [&](int m) { return r->num_computed + m + (m == remaining ? mtp_n_ : 0); };
    while (n > 0 && !grow(r, room(n))) {
      if (!cfg_.enable_chunked_prefill) {
        n = 0;
        break;
      }
      n = (int)(r->pages.size() + G.cache.available()) * kPage - r->num_computed;
      n = align(std::min(n, remaining));
    }
    if (n <= 0) continue;
    add_seq(r, r->num_computed, n, n == remaining, 0);
    budget -= n;
    chunks_left -= (int)cdiv(n, 64);
  }
  in.greedy_only = true;
  in.vocab_sample = true;
  for (const auto& sp : in.sample_params) {
    const bool g = (sp.temperature <= 0.f || sp.top_k == 1) && sp.num_logprobs < 0;
    in.greedy_only &= g;
    in.vocab_sample &= g || (sp.num_logprobs < 0 && sp.top_p >= 1.f && sp.top_k <= 0 &&
                             sp.min_p <= 0.f);
  }
  // host tier copies queued while scheduling (admission, page and snapshot allocation)
  in.page_out.swap(G.cache.page_out);
  in.page_in.swap(G.cache.page_in);
  in.snap_out.swap(G.cache.snap_out);
  in.snap_in.swap(G.cache.snap_in);
  G.cache.page_out.clear();
  G.cache.page_in.clear();
  G.cache.snap_out.clear();
  G.cache.snap_in.clear();
}

// Startup warmup on the reserved dummy slot / page: one large prefill (lazy library init, NCCL
// large-message setup) and every decode CUDA graph (short- and long-context variants).
void Engine::warmup() {
  const double t0 = now_sec();
  const int dummy = cfg_.max_batch_size;
  k::SampleParams greedy{};
  greedy.temperature = 0.f;
  greedy.top_p = 1.f;
  greedy.num_logprobs = -1;
  auto set_dp = [&](std::vector<StepInput>& ins) {
    if (dp_ > 1) set_dp_counts(ins);
  };
  {
    StepInput in;
    const int n = std::min({cfg_.max_num_tokens, 2048, max_seq_len_ - 1});
    for (int i = 0; i < n; ++i) {
      in.token_ids.push_back(100 + i % 1000);
      in.positions.push_back(i);
      in.token_slot.push_back(dummy);
      if (mtp_n_) {
        in.mtp_ids.push_back(100 + (i + 1) % 1000);
        in.mtp_src.push_back(i == n - 1 ? 0 : -1);
      }
    }
    if (mtp_n_) {
      in.spec_row0 = {0};
      in.spec_nrows = {1};
    }
    in.cu_seqlens = {0, n};
    in.slots = {dummy};
    in.kda_slots = {dummy};
    in.kda_replay = {0};
    in.has_state = {0};
    in.sample_idx = {n - 1};
    in.sample_params = {greedy};
    in.max_kv_len = n;
    std::vector<StepInput> ins(dp_, in);
    set_dp(ins);
    std::vector<StepOutput> out;
    run_step(ins, out);
  }
  const int dt = 1 + mtp_n_;  // tokens per decode sequence
  k::SampleParams sampled = greedy;
  sampled.temperature = 1.f;
  for (bool long_ctx : {false, true}) {
    for (bool greedy_steps : {true, false}) {
      for (int bs : graph_sizes_) {
        StepInput in;
        in.greedy_only = greedy_steps;
        in.vocab_sample = true;  // (greedy, or temperature 1 without filters)
        in.cu_seqlens.push_back(0);
        for (int i = 0; i < bs; ++i) {
          for (int j = 0; j < dt; ++j) {
            in.token_ids.push_back(100);
            in.positions.push_back(j);
            in.token_slot.push_back(dummy);
            in.sample_idx.push_back(i * dt + j);
            in.sample_params.push_back(greedy_steps ? greedy : sampled);
            if (mtp_n_) {
              in.mtp_ids.push_back(100);
              in.mtp_src.push_back(-1);
            }
          }
          if (mtp_n_) {
            in.spec_row0.push_back(i * dt);
            in.spec_nrows.push_back(dt);
          }
          in.slots.push_back(dummy);
          in.kda_slots.push_back(dummy);
          in.kda_replay.push_back(0);
          in.has_state.push_back(0);
          in.cu_seqlens.push_back((i + 1) * dt);
        }
        in.num_decode = bs;
        in.decode_tokens = dt;
        in.max_kv_len = long_ctx ? 4 * (k::kSelPools + 1) : dt;
        in.use_graph = true;
        std::vector<StepInput> ins(dp_, in);
        set_dp(ins);
        std::vector<StepOutput> out;
        run_step(ins, out);
      }
    }
  }
  LOG_INFO("warmup done in %.1fs (%zu decode graph sizes x 4)", now_sec() - t0,
           graph_sizes_.size());
}

// Attention DP: what every rank's step needs to know about the others: token counts (MoE
// exchange), MTP draft sequences, sampled rows and their sample parameters (vocabulary-parallel
// head); the head mode is the most general any rank needs, so all ranks run the same head.
void Engine::set_dp_counts(std::vector<StepInput>& ins) {
  std::vector<int> toks(dp_), spec(dp_), samp(dp_);
  std::vector<k::SampleParams> params;
  std::vector<int> bans;  // (row over all ranks' sampled rows, token id)
  bool greedy = true, vocab = true;
  for (int g = 0; g < dp_; ++g) {
    const StepInput& in = ins[g];
    toks[g] = (int)in.token_ids.size();
    spec[g] = (int)in.spec_row0.size();
    samp[g] = (int)in.sample_idx.size();
    for (size_t i = 0; i < in.bans.size(); i += 2) {
      bans.push_back((int)params.size() + in.bans[i]);
      bans.push_back(in.bans[i + 1]);
    }
    params.insert(params.end(), in.sample_params.begin(), in.sample_params.end());
    greedy &= in.greedy_only || in.sample_idx.empty();
    vocab &= in.vocab_sample || in.sample_idx.empty();
  }
  // every rank's prefill sequences (after its num_decode decode sequences) in rank order, for the
  // KDA prefill split and the indexer split: rows, owner, tokens, state slot, has_state, snapshot
  // saves, first position; and their token ids (sequence-parallel prefill)
  std::vector<int> row0(dp_), ptok(dp_), prank, plen, pslot, phas, ppos0, pids;
  std::vector<SnapSave> psaves;
  for (int g = 0; g < dp_; ++g) {
    const StepInput& in = ins[g];
    const int B = (int)in.cu_seqlens.size() - 1, nd = in.num_decode;
    const int base = (int)prank.size();
    row0[g] = B >= 0 && nd <= B ? in.cu_seqlens[std::max(0, nd)] : 0;
    ptok[g] = (int)in.token_ids.size() - row0[g];
    pids.insert(pids.end(), in.token_ids.begin() + row0[g], in.token_ids.end());
    for (int i = nd; i < B; ++i) {
      prank.push_back(g);
      plen.push_back(in.cu_seqlens[i + 1] - in.cu_seqlens[i]);
      pslot.push_back(in.kda_slots.empty() ? in.slots[i] : in.kda_slots[i]);
      phas.push_back(in.has_state[i]);
      ppos0.push_back(in.positions[in.cu_seqlens[i]]);
    }
    for (const SnapSave& sv : in.kda_save)
      psaves.push_back(SnapSave{base + sv.seq - nd, sv.offset, sv.snap});
  }
  for (auto& in : ins) {
    in.dp_tokens = toks;
    in.dp_spec = spec;
    in.dp_samples = samp;
    in.dp_sample_params = params;
    in.dp_bans = bans;
    in.greedy_only = greedy;
    in.vocab_sample = vocab;
    in.dp_pf_row0 = row0;
    in.dp_pf_tokens = ptok;
    in.dp_pf_rank = prank;
    in.dp_pf_len = plen;
    in.dp_pf_slot = pslot;
    in.dp_pf_has = phas;
    in.dp_pf_saves = psaves;
    in.dp_pf_pos0 = ppos0;
    in.dp_pf_ids = pids;
  }
}

// Decode-only steps (every sequence contributes decode_tokens sampled tokens) are padded with
// dummy sequences up to the next captured batch size and run as a CUDA graph. With attention DP
// every rank must be decode-only (or idle) and all are padded to the same size.
void Engine::pad_for_graph(std::vector<StepInput>& ins) {
  if (graph_sizes_.empty()) return;
  // min_tokens bans: the whole step runs eagerly on every rank (the captured graphs' heads mask
  // nothing), hence not overlapped either
  for (const auto& in : ins)
    if (!in.bans.empty()) return;
  int bmax = 0;
  for (const auto& in : ins) {
    const int B = (int)in.slots.size(), dt = in.decode_tokens;
    if (B == 0) continue;
    if (in.num_decode != B || (int)in.token_ids.size() != B * dt ||
        (int)in.sample_idx.size() != B * dt || B > graph_sizes_.back() || dt != 1 + mtp_n_)
      return;
    bmax = std::max(bmax, B);
  }
  if (bmax == 0) return;
  const int bs = *std::lower_bound(graph_sizes_.begin(), graph_sizes_.end(), bmax);
  for (auto& in : ins) {
    if (in.slots.empty()) {
      in.cu_seqlens.assign(1, 0);
      in.decode_tokens = 1 + mtp_n_;
      in.greedy_only = true;
    }
    const int B = (int)in.slots.size();
    for (int i = B; i < bs; ++i) add_dummy_seq(in, in.decode_tokens, true);
    in.num_decode = bs;
    in.use_graph = true;
  }
}

void Engine::process_outputs(int g, const StepInput& in, const StepOutput& out,
                             std::vector<SeqStep>& seqs, EngineStats& st,
                             std::vector<Response>& outv, std::set<Request*>& done) {
  Group& G = groups_[g];
  for (size_t si = 0; si < seqs.size(); ++si) {
    SeqStep& sq = seqs[si];
    Request* r = sq.r;
    const bool is_decode = (int)si < in.num_decode;
    (is_decode ? st.num_gen_tokens : st.num_ctx_tokens) += sq.n;
    (is_decode ? st.num_gen_requests : st.num_ctx_requests) += 1;
    if (sq.row < 0) {  // prefill chunk that does not reach the end of the context
      r->num_computed += sq.n;
    } else {
      // tokens to emit (sample rows): the sampled token, then for every accepted draft (the
      // target sampled exactly the fed draft) the token sampled after it. The device's count is
      // authoritative: it seeded the next drafts, and a forced acceptance (benchmark mode) differs
      // from the token comparison.
      int nrows = 1;
      if (sq.ndraft > 0) {
        st.num_draft_tokens += sq.ndraft;
        int a = 0;
        if (!out.accepted.empty()) {
          a = std::min(out.accepted[sq.spec], sq.ndraft);
        } else {
          while (a < sq.ndraft &&
                 out.tokens[sq.row + a] == in.token_ids[in.sample_idx[sq.row + a + 1]])
            ++a;
        }
        st.num_accepted_tokens += a;
        nrows += a;
        // the accepted drafts' KDA updates are re-applied at the start of the next step
        r->kda_replay = a;
      }
      if (mtp_n_ && sq.spec >= 0)
        r->drafts.assign(out.drafts.begin() + (size_t)sq.spec * mtp_n_,
                         out.drafts.begin() + (size_t)(sq.spec + 1) * mtp_n_);
      const int advance = sq.n + nrows - 1;  // accepted drafts hold valid state now
      r->num_computed += advance;
      Response resp;
      resp.request_id = r->id;
      for (int q = 0; q < nrows && !resp.finished; ++q) {
        const int i = sq.row + q;
        const int tok = out.tokens[i];
        r->output.push_back(tok);
        resp.token_ids.push_back(tok);
        if (r->params.logprobs >= 0 && !out.logprobs.empty()) {
          std::vector<std::pair<int, float>> lp;
          const float* l = &out.logprobs[i * (1 + k::kMaxLogprobs)];
          const int* ids = &out.logprob_ids[i * k::kMaxLogprobs];
          lp.emplace_back(tok, l[0]);
          for (int j = 0; j < std::min(r->params.logprobs, k::kMaxLogprobs); ++j)
            lp.emplace_back(ids[j], l[1 + j]);
          resp.logprobs.push_back(std::move(lp));
        }
        const int ngen = (int)r->output.size();
        const bool min_ok = ngen > r->params.min_tokens;
        bool is_stop = false;
        if (min_ok) {
          if (!r->params.ignore_eos && eos_.count(tok)) is_stop = true;
          for (int s2 : r->params.stop_token_ids) is_stop |= s2 == tok;
        }
        if (is_stop) {
          resp.finished = true;
          resp.finish_reason = "stop";
          resp.stop_token_id = tok;
        } else if (ngen >= r->params.max_tokens ||
                   (int)(r->prompt.size() + r->output.size()) >= max_seq_len_) {
          resp.finished = true;
          resp.finish_reason = "length";
        }
      }
      resp.num_prompt_tokens = (int)r->prompt.size();
      resp.num_generated_tokens = (int)r->output.size();
      resp.num_cached_tokens = std::max(0, r->cached);
      if (resp.finished) done.insert(r);
      outv.push_back(std::move(resp));
    }
    // prefix cache: register the completed prompt pages, attach the snapshots saved here
    if (cfg_.enable_block_reuse) {
      register_pages(r);
      for (const auto& [pos, snap] : sq.snaps)
        G.cache.attach_snapshot(snap, G.cache.lookup(r->hashes[pos / kPage - 1]));
    }
  }
  for (int s : G.unpin_after_step) G.cache.unpin_snapshot(s);
  G.unpin_after_step.clear();
}

bool Engine::ov_eligible(const std::vector<StepInput>& ins,
                         const std::vector<std::vector<SeqStep>>& seqs) {
  if (!ov_env_ || dp_ != 1 || ins.size() != 1 || seqs.size() != 1 || seqs[0].empty()) return false;
  const StepInput& in = ins[0];
  // every running request decodes in this CUDA-graph step, none waits for admission
  if (!in.use_graph || groups_[0].running.size() != seqs[0].size() || !waiting_.empty()) return false;
  for (const SeqStep& sq : seqs[0])
    if (sq.n != 1 || sq.ndraft != mtp_n_ || sq.row < 0 || (mtp_n_ && sq.spec < 0)) return false;
  return runners_[0]->overlap_ok(in);
}

// The next step of the in-flight batch: nothing to admit, abort or release, the same CUDA graph (the indexer
// selection on or off for every context it can reach), and its pages: it writes up to 2N positions past its
// context (draft passes), which is at most 1 + N past the in-flight step's, i.e. 1 + 3N past the context the
// host has processed. The new pages' block-table entries go to the device with the step (no eviction copies:
// with the host tier only uncached free pages are taken).
bool Engine::ov_continue(StepNext& nx) {
  nx.bt.clear();
  if (!ov_done_.empty() || stop_) return false;
  {
    std::lock_guard<std::mutex> lk(in_mu_);
    if (!inbox_.empty() || !aborts_.empty()) return false;
  }
  if (!waiting_.empty()) return false;
  Group& G = groups_[0];
  const std::vector<SeqStep>& seqs = ov_seqs_[0];
  if (G.running.size() != seqs.size()) return false;
  const int N = mtp_n_, dt = 1 + N;
  int smax = 0;
  for (const SeqStep& sq : seqs) smax = std::max(smax, sq.r->num_computed);
  auto sel = [&](int kv) { return (kv + 2 * N) / k::kKpool > k::kSelPools; };
  if (sel(smax + 1 + dt) != ov_sel_ || sel(smax + 1 + N + dt) != ov_sel_) return false;
  int need = 0, nbt = 0;
  for (const SeqStep& sq : seqs) {
    const Request* r = sq.r;
    const int np = pages_for((int)(r->prompt.size() + r->output.size()) + 1 + 3 * N);
    if (np > max_blocks_) return false;
    need += std::max(0, np - (int)r->pages.size());
    nbt += std::max(np, (int)r->pages.size()) - r->pages_on_device;
  }
  if (nbt > k::kAdvMaxBt ||
      need > (num_hpages_ > 0 ? G.cache.num_free_uncached() : G.cache.available()))
    return false;
  for (const SeqStep& sq : seqs) {
    Request* r = sq.r;
    const int np = pages_for((int)(r->prompt.size() + r->output.size()) + 1 + 3 * N);
    while ((int)r->pages.size() < np) r->pages.push_back(G.cache.alloc());
    for (int i = r->pages_on_device; i < (int)r->pages.size(); ++i)
      nx.bt.push_back(make_int3(r->slot, i, r->pages[i]));
    r->pages_on_device = (int)r->pages.size();
  }
  CHECK(G.cache.page_out.empty() && G.cache.snap_out.empty(), "overlap: page allocation queued copies");
  return true;
}

void Engine::ov_step() {
  const double ts0 = now_sec();
  Group& G = groups_[0];
  StepNext nx;
  const bool next = ov_continue(nx);
  nx.nseq = next ? ov_ins_[0].num_decode : 0;
  ov_next_ = std::move(nx);
  const double t0 = now_sec();
  std::vector<StepOutput> outs;
  run_job(2, ov_ins_, outs);
  const double t1 = now_sec();
  if (!next) ov_live_ = false;
  // the completed step's outputs (of requests that finished in an earlier step: dropped)
  std::vector<SeqStep> seqs;
  for (const SeqStep& sq : ov_seqs_[0])
    if (!ov_done_.count(sq.r)) seqs.push_back(sq);
  std::vector<Response> outv;
  std::set<Request*> done;
  EngineStats st;
  st.sched_ms = ov_sched_ms_;
  st.post_ms = ov_post_ms_;
  process_outputs(0, ov_ins_[0], outs[0], seqs, st, outv, done);
  StepInput& in = ov_ins_[0];
  if (num_hpages_ > 0) {  // (the launch step's host tier traffic; the overlapped ones have none)
    G.cache.end_step();
    const int64_t pb = (int64_t)runners_[0]->page_bytes(), sb = (int64_t)runners_[0]->snapshot_bytes();
    const int gpus = cfg_.tp_size;
    st.iter_offload_blocks += gpus * (int64_t)in.page_out.size();
    st.iter_onboard_blocks += gpus * (int64_t)in.page_in.size();
    st.iter_offload_bytes += gpus * ((int64_t)in.page_out.size() * pb + (int64_t)in.snap_out.size() * sb);
    st.iter_onboard_bytes += gpus * ((int64_t)in.page_in.size() * pb + (int64_t)in.snap_in.size() * sb);
  }
  in.page_out.clear();
  in.page_in.clear();
  in.snap_out.clear();
  in.snap_in.clear();
  emit(std::move(outv));
  ov_done_.insert(done.begin(), done.end());
  if (!ov_live_) {  // drained: release the finished requests
    for (auto it = G.running.begin(); it != G.running.end();) {
      if (ov_done_.count(it->get())) {
        release(it->get());
        it = G.running.erase(it);
      } else {
        ++it;
      }
    }
    ov_done_.clear();
  }
  st.free_pages = G.cache.available();
  st.total_pages = num_pages_;
  st.reused_pages = G.cache.reused_pages;
  st.missed_pages = G.cache.missed_pages;
  st.alloc_new_pages = G.cache.alloc_new;
  st.iter = ++iter_;
  st.num_active = (int)G.running.size() - (int)ov_done_.size();
  st.num_waiting = (int)waiting_.size();
  st.iter_latency_ms = (t1 - ov_t_) * 1e3;  // (outputs to outputs: the step's period)
  const double t2 = now_sec();
  st.timestamp_us = (int64_t)(t2 * 1e6);
  ov_t_ = t1;
  fwd_end_ = t1;
  ov_sched_ms_ = (t0 - ts0) * 1e3;  // (the launch of the step now in flight)
  ov_post_ms_ = (t2 - t1) * 1e3;    // (this step's output processing, before the next launch)
  {
    std::lock_guard<std::mutex> lk(out_mu_);
    stats_.push_back(st);
    if (stats_.size() > 1000) stats_.erase(stats_.begin(), stats_.begin() + 500);
  }
}

void Engine::scheduler_loop() {
  // Nsight Systems window of a running server (nsys profile --capture-range=cudaProfilerApi):
  // when the file GLM_PROFILE_TRIGGER exists, the next GLM_PROFILE_ITERS steps (default 400)
  // run between cudaProfilerStart / cudaProfilerStop (once per server)
  const char* prof_trigger = getenv("GLM_PROFILE_TRIGGER");
  const int prof_iters = getenv("GLM_PROFILE_ITERS") ? atoi(getenv("GLM_PROFILE_ITERS")) : 400;
  int64_t prof_end = -1;
  bool prof_done = false;
  while (!stop_) {
    if (prof_trigger && !prof_done) {
      if (prof_end < 0 && iter_ % 32 == 0 && access(prof_trigger, F_OK) == 0) {
        CUDA_CHECK(cudaSetDevice(cfg_.devices[0]));
        CUDA_CHECK(cudaProfilerStart());
        prof_end = iter_ + prof_iters;
        LOG_INFO("profiler range started at iteration %lld", (long long)iter_);
      } else if (prof_end >= 0 && iter_ >= prof_end) {
        CUDA_CHECK(cudaSetDevice(cfg_.devices[0]));
        CUDA_CHECK(cudaProfilerStop());
        prof_done = true;
        LOG_INFO("profiler range stopped at iteration %lld", (long long)iter_);
      }
    }
    if (ov_live_) {  // overlapped decode steps: the next one, or the drain
      try {
        ov_step();
      } catch (const std::exception& e) {
        LOG_ERROR("engine step failed: %s", e.what());
        std::vector<Response> outv;
        for (auto& G : groups_)
          for (auto& r : G.running) {
            Response resp;
            resp.request_id = r->id;
            resp.finished = true;
            resp.finish_reason = "error";
            resp.error = e.what();
            outv.push_back(std::move(resp));
          }
        {
          std::lock_guard<std::mutex> lk(out_mu_);
          fatal_ = e.what();
          has_fatal_.store(true, std::memory_order_release);
          for (auto& resp : outv) outbox_.push_back(std::move(resp));
          stop_.store(true, std::memory_order_release);
        }
        {
          std::lock_guard<std::mutex> lk(step_mu_);
          step_cv_.notify_all();
        }
        out_cv_.notify_all();
        break;
      }
      continue;
    }
    // intake
    {
      std::unique_lock<std::mutex> lk(in_mu_);
      bool idle = waiting_.empty() && inbox_.empty() && aborts_.empty();
      for (auto& G : groups_) idle &= G.running.empty();
      if (idle) in_cv_.wait_for(lk, std::chrono::milliseconds(50));
      while (!inbox_.empty()) {
        waiting_.push_back(std::move(inbox_.front()));
        inbox_.pop_front();
      }
      if (!aborts_.empty()) {
        std::vector<Response> outv;
        for (int64_t id : aborts_) {
          for (auto it = waiting_.begin(); it != waiting_.end(); ++it)
            if ((*it)->id == id) {
              finish(it->get(), "abort", -1, outv);
              waiting_.erase(it);
              break;
            }
          for (auto& G : groups_)
            for (auto it = G.running.begin(); it != G.running.end(); ++it)
              if ((*it)->id == id) {
                finish(it->get(), "abort", -1, outv);
                register_pages(it->get());
                release(it->get());
                G.running.erase(it);
                break;
              }
        }
        aborts_.clear();
        emit(std::move(outv));
      }
    }
    if (stop_) break;
    std::vector<StepInput> ins;
    std::vector<std::vector<SeqStep>> seqs;
    const double ts0 = now_sec();
    if (!schedule_step(ins, seqs)) continue;
    std::vector<int> num_decode(dp_);
    for (int g = 0; g < dp_; ++g) num_decode[g] = ins[g].num_decode;
    pad_for_graph(ins);
    if (dp_ > 1) {
      // every attention-DP rank takes part in the MoE exchange of every layer: idle ranks run a
      // dummy token (decode-only steps: dummy sequences up to the common graph batch instead)
      for (auto& in : ins)
        if (in.token_ids.empty()) add_dummy_seq(in, 1, false);
      set_dp_counts(ins);
    }
    const double t0 = now_sec();
    std::vector<StepOutput> outs;
    const bool launch = ov_eligible(ins, seqs);
    try {
      if (launch)
        run_job(1, ins, outs);
      else
        run_step(ins, outs);
    } catch (const std::exception& e) {
      LOG_ERROR("engine step failed: %s", e.what());
      std::vector<Response> outv;
      for (auto& G : groups_)
        for (auto& r : G.running) {
          Response resp;
          resp.request_id = r->id;
          resp.finished = true;
          resp.finish_reason = "error";
          resp.error = e.what();
          outv.push_back(std::move(resp));
        }
      {
        std::lock_guard<std::mutex> lk(out_mu_);
        fatal_ = e.what();
        has_fatal_.store(true, std::memory_order_release);
        for (auto& resp : outv) outbox_.push_back(std::move(resp));
        stop_.store(true, std::memory_order_release);
      }
      {
        std::lock_guard<std::mutex> lk(step_mu_);
        step_cv_.notify_all();
      }
      out_cv_.notify_all();
      break;
    }
    if (launch) {  // (its outputs come with the next step's launch: ov_step)
      ov_live_ = true;
      ins[0].num_decode = num_decode[0];
      ov_sel_ = (ins[0].max_kv_len + 2 * mtp_n_) / k::kKpool > k::kSelPools;
      ov_ins_ = std::move(ins);
      ov_seqs_ = std::move(seqs);
      ov_t_ = t0;
      ov_sched_ms_ = (t0 - ts0) * 1e3;
      ov_post_ms_ = fwd_end_ > 0 ? (ts0 - fwd_end_) * 1e3 : 0.0;
      continue;
    }
    const double t1 = now_sec(), dt = t1 - t0;
    std::vector<Response> outv;
    std::set<Request*> done;
    EngineStats st;
    st.sched_ms = (t0 - ts0) * 1e3;
    st.post_ms = fwd_end_ > 0 ? (ts0 - fwd_end_) * 1e3 : 0.0;
    fwd_end_ = t1;
    if (dp_ > 1) {
      st.dp_ranks.resize(dp_);
      for (int g = 0; g < dp_; ++g) {
        EngineStats::DpRank& d = st.dp_ranks[g];
        d.graph_batch = ins[g].use_graph ? ins[g].num_decode : 0;
        d.tokens = (int)ins[g].token_ids.size();
        for (size_t si = 0; si < seqs[g].size(); ++si) {
          const Request* r = seqs[g][si].r;
          if ((int)si < num_decode[g]) {
            const int ctx = (int)(r->prompt.size() + r->output.size());
            ++d.gen_requests;
            d.gen_ctx_sum += ctx;
            d.gen_ctx_max = std::max(d.gen_ctx_max, ctx);
          } else {
            ++d.ctx_requests;
            d.ctx_tokens += seqs[g][si].n;
          }
        }
      }
    }
    for (int g = 0; g < dp_; ++g) {
      // (num_decode before graph padding: the padded sequences are not in seqs)
      ins[g].num_decode = num_decode[g];
      process_outputs(g, ins[g], outs[g], seqs[g], st, outv, done);
    }
    if (num_hpages_ > 0) {
      // host tier: release the per-step pins; traffic of this step summed over GPUs
      const int64_t pb = (int64_t)runners_[0]->page_bytes(), sb = (int64_t)runners_[0]->snapshot_bytes();
      const int gpus = dp_ > 1 ? 1 : cfg_.tp_size;
      for (int g = 0; g < dp_; ++g) {
        groups_[g].cache.end_step();
        const StepInput& in = ins[g];
        st.iter_offload_blocks += gpus * (int64_t)in.page_out.size();
        st.iter_onboard_blocks += gpus * (int64_t)in.page_in.size();
        st.iter_offload_bytes += gpus * ((int64_t)in.page_out.size() * pb + (int64_t)in.snap_out.size() * sb);
        st.iter_onboard_bytes += gpus * ((int64_t)in.page_in.size() * pb + (int64_t)in.snap_in.size() * sb);
      }
    }
    emit(std::move(outv));
    int active = 0;
    for (auto& G : groups_) {
      if (!done.empty()) {
        for (auto it = G.running.begin(); it != G.running.end();) {
          if (done.count(it->get())) {
            release(it->get());
            it = G.running.erase(it);
          } else {
            ++it;
          }
        }
      }
      active += (int)G.running.size();
      st.free_pages += G.cache.available();
      st.total_pages += num_pages_;
      st.reused_pages += G.cache.reused_pages;
      st.missed_pages += G.cache.missed_pages;
      st.alloc_new_pages += G.cache.alloc_new;
    }
    st.iter = ++iter_;
    st.num_active = active;
    st.num_waiting = (int)waiting_.size();
    st.iter_latency_ms = dt * 1e3;
    st.timestamp_us = (int64_t)(now_sec() * 1e6);
    {
      std::lock_guard<std::mutex> lk(out_mu_);
      stats_.push_back(st);
      if (stats_.size() > 1000) stats_.erase(stats_.begin(), stats_.begin() + 500);
    }
  }
}

}  // namespace glm
