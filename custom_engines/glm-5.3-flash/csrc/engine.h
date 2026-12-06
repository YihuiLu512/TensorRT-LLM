// Serving engine: request scheduling (continuous batching + chunked prefill), cache/slot
// management (with prompt-prefix reuse) and one worker thread per GPU. Without attention data
// parallelism all GPUs run the same batch (tensor parallel); with it every GPU runs its own batch
// (one scheduling group per GPU) and only the MoE layers exchange tokens.
#pragma once

#include <nccl.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "config.h"
#include "min_tokens.h"
#include "model.h"
#include "prefix_cache.h"
#include "safetensors.h"

namespace glm {

struct EngineConfig {
  std::string model_dir;
  int tp_size = 1;
  int ep_size = 0;      // MoE expert parallel size (0: tp_size / moe_tp_size, else 1)
  int moe_tp_size = 0;  // MoE tensor parallel size (0: tp_size / ep_size)
  bool enable_attention_dp = false;  // attention data parallelism (one batch per GPU)
  // attention_dp_config (TRT-LLM semantics): hold new prompts until every rank has one, then up to
  // batching_wait_iters more steps, so that ranks prefill together (one rank's prefill stalls all
  // ranks at every MoE exchange); released after timeout_iters or when a rank has no decodes
  bool adp_balance = false;
  int adp_batching_wait_iters = 10;
  int adp_timeout_iters = 50;
  // attention_dp_config.kv_cache_routing_conversation_affinity: a request whose cached prefix on
  // one rank is long (a conversation's earlier turns) only runs on that rank
  bool adp_conversation_affinity = false;
  int max_batch_size = 256;   // per attention-DP rank
  int max_num_tokens = 8192;  // per attention-DP rank
  int max_seq_len = 0;  // 0 -> model max
  float kv_cache_free_gpu_memory_fraction = 0.9f;
  bool enable_chunked_prefill = true;
  bool enable_block_reuse = false;  // prompt-prefix reuse
  int snapshot_interval = 0;   // also snapshot the KDA state every this many prompt tokens (0: off)
  int num_snapshots = -1;      // KDA state snapshot slots per DP rank (-1: from the memory budget)
  // kv_cache_config.host_cache_size: bytes of pinned host memory per GPU for the host tier of the
  // prefix cache (pages and KDA snapshots evicted from the GPU); 0: off
  int64_t host_cache_size = 0;
  std::vector<int> devices;  // empty -> 0..tp-1
  int cuda_graph_max_batch_size = 128;  // 0 disables CUDA graphs for decode steps
  bool warmup = true;  // run a prefill and capture all decode graphs at startup
  int mtp_num_draft_tokens = 0;  // MTP speculative decoding: drafts per step (0 = off, <= 3)
};

struct SamplingConfig {
  int max_tokens = 16;
  float temperature = 1.f;
  float top_p = 1.f;
  int top_k = 0;
  float min_p = 0.f;
  int64_t seed = -1;
  float repetition_penalty = 1.f;
  float presence_penalty = 0.f;
  float frequency_penalty = 0.f;
  std::vector<int> stop_token_ids;
  bool ignore_eos = false;
  int min_tokens = 0;
  int logprobs = -1;  // -1: none
};

struct Response {
  int64_t request_id = 0;
  std::vector<int> token_ids;
  std::vector<std::vector<std::pair<int, float>>> logprobs;  // per token: sampled, then top-N
  bool finished = false;
  std::string finish_reason;  // "", "stop", "length", "abort", "error"
  int stop_token_id = -1;
  int num_prompt_tokens = 0;
  int num_generated_tokens = 0;
  int num_cached_tokens = 0;  // prompt tokens reused from the prefix cache
  std::string error;
};

struct EngineStats {
  int64_t iter = 0;
  int num_active = 0;
  int num_waiting = 0;
  int num_ctx_tokens = 0;
  int num_gen_tokens = 0;
  double iter_latency_ms = 0;
  int free_pages = 0;
  int total_pages = 0;
  int num_draft_tokens = 0;     // MTP drafts verified in this step
  int num_accepted_tokens = 0;  // of which accepted
  int num_ctx_requests = 0;
  int num_gen_requests = 0;
  int64_t timestamp_us = 0;
  // prefix cache (cumulative, all DP ranks)
  int64_t reused_pages = 0, missed_pages = 0, alloc_new_pages = 0;
  // host tier traffic of this step (per GPU: pages / snapshots, bytes)
  int64_t iter_offload_blocks = 0, iter_onboard_blocks = 0, iter_offload_bytes = 0,
          iter_onboard_bytes = 0;
  // host time around the step: scheduling (before the forward) and output processing of the
  // previous step (after its forward, until this step's scheduling started)
  double sched_ms = 0, post_ms = 0;
  // attention DP: this step's work per rank
  struct DpRank {
    int gen_requests = 0, ctx_tokens = 0, ctx_requests = 0;
    int graph_batch = 0;      // decode sequences after CUDA-graph padding (0: eager step)
    int tokens = 0;           // tokens through the model (padding and idle dummies included)
    int64_t gen_ctx_sum = 0;  // context lengths of the decoding requests (sum, max)
    int gen_ctx_max = 0;
  };
  std::vector<DpRank> dp_ranks;
};

class Engine {
 public:
  explicit Engine(EngineConfig cfg);
  ~Engine();
  void start();
  void add_request(int64_t id, std::vector<int> prompt, SamplingConfig params);
  void abort_request(int64_t id);
  std::vector<Response> get_responses(int timeout_ms);
  std::vector<EngineStats> drain_stats();
  void shutdown();
  const ModelConfig& model_config() const { return mcfg_; }
  int max_seq_len() const { return max_seq_len_; }
  int total_pages() const { return num_pages_; }  // per DP rank
  int host_pages() const { return num_hpages_; }  // per DP rank
  int max_batch_size() const { return cfg_.max_batch_size; }
  int max_num_tokens() const { return cfg_.max_num_tokens; }
  int tp_size() const { return cfg_.tp_size; }
  int dp_size() const { return dp_; }
  int moe_ep_size() const { return pc_moe_ep_; }
  int moe_tp_size() const { return pc_moe_tp_; }
  bool block_reuse() const { return cfg_.enable_block_reuse; }
  int num_snapshots() const { return num_snaps_; }
  int mtp_num_draft_tokens() const { return mtp_n_; }
  // Why the scheduler stopped on its own: the error of the step that failed; "" while it runs,
  // and after a shutdown() that found it running. Synchronized via out_mu_.
  std::string fatal_error() const {
    std::lock_guard<std::mutex> lk(out_mu_);
    return fatal_;
  }
  bool has_fatal_error() const noexcept {
    return has_fatal_.load(std::memory_order_acquire);
  }

 private:
  struct Request {
    int64_t id;
    std::vector<int> prompt;
    std::vector<int> output;
    SamplingConfig params;
    std::vector<int> ban_ids;  // masked until min_tokens tokens are generated (min_tokens.h)
    int group = -1;           // DP group running it
    int slot = -1;
    std::vector<int> pages;
    int pages_on_device = 0;  // block-table entries already uploaded for this slot
    int num_computed = 0;
    uint64_t seed = 0;
    std::vector<int> drafts;  // MTP drafts for the tokens after the last one (verified next)
    int kda_replay = 0;       // drafts accepted in the last verify step (re-applied to KDA)
    // prefix reuse
    std::vector<uint64_t> hashes;  // chain hashes of the prompt's full pages
    int cached = -1;               // prompt tokens reused at the first admission (-1: not yet)
    int restore_snap = -1;         // snapshot to load into the state slot before the first step
    int registered = 0;            // leading prompt pages offered to the prefix cache
    std::vector<int> snap_points;  // page boundaries where to save the KDA state (ascending)
    bool started = false;          // computed tokens since (re)admission
    bool affinity_wait = false;    // not admitted: waits for the group holding its cached prefix
    int affinity_group = -1;
  };
  // One sequence of a step: n context tokens from position num_computed, then `ndraft` MTP
  // drafts (decode steps); `row` is its first sampled row (-1: not sampled), `spec` its index
  // among the step's sampled sequences.
  struct SeqStep {
    Request* r;
    int n;
    int row;
    int ndraft;
    int spec;
    std::vector<std::pair<int, int>> snaps;  // (position, snapshot slot) saved in this step
  };
  // Scheduling state of one DP group (all GPUs without attention DP, else one GPU).
  struct Group {
    std::vector<std::unique_ptr<Request>> running;
    std::vector<int> free_slots;
    PrefixCache cache;
    std::vector<int> unpin_after_step;  // snapshots restored in the current step
  };
  void worker_loop(int rank);
  void scheduler_loop();
  bool schedule_step(std::vector<StepInput>& in, std::vector<std::vector<SeqStep>>& seqs);
  void schedule_group(int g, StepInput& in, std::vector<SeqStep>& seqs);
  bool admit(Request* r);
  // The reusable prefix of a request's prompt in one group: per reused prompt page its GPU page,
  // or -1 with the host page in hpages; the snapshot that ends it (GPU slot snap, or host slot
  // hsnap); branch: matched pages beyond the deepest snapshot (a snapshot is taken there).
  struct Match {
    std::vector<int> pages, hpages;
    int snap = -1, hsnap = -1, branch = 0, reuse = 0, on_gpu = 0;
  };
  int prefix_match(Group& G, Request* r, Match& m);
  // Take a match for r: reference its GPU pages, fill pages from the host tier, pin the snapshot
  // (r->pages[0..reuse pages) must be the request's own pages for the host-matched entries).
  void take_match(Group& G, Request* r, const Match& m);
  void set_snap_points(Request* r, int reuse, int branch);
  void rematch(Group& G, Request* r);
  void run_step(const std::vector<StepInput>& in, std::vector<StepOutput>& out);
  // the workers' job for one step: 0 forward, 1 launch only (overlapped decode steps), 2 forward_next (ov_next_)
  void run_job(int kind, const std::vector<StepInput>& in, std::vector<StepOutput>& out);
  // Overlap scheduling of steady decode steps (GLM_OVERLAP, default on): a CUDA-graph decode step whose batch
  // can continue (ov_eligible) is launched without waiting; each later step of the same batch is derived on the
  // device from its predecessor's outputs and launched before the host processes those (ov_step), one step
  // behind. Anything else (an arrival, abort or finish, a page the host must copy, a graph change) drains the
  // in-flight step and returns to the synchronous path. A request that finished in a processed step still runs
  // in the in-flight one (its outputs dropped; its slot and pages stay its own until the drain releases them).
  bool ov_eligible(const std::vector<StepInput>& ins, const std::vector<std::vector<SeqStep>>& seqs);
  bool ov_continue(StepNext& nx);  // the next step of the in-flight batch can launch (pages allocated)
  void ov_step();                  // process the in-flight step's outputs (launching the next, or draining)
  void finish(Request* r, const std::string& reason, int stop_tok, std::vector<Response>& outv);
  void release(Request* r);
  void register_pages(Request* r);
  void emit(std::vector<Response>&& rs);
  void pad_for_graph(std::vector<StepInput>& in);
  void set_dp_counts(std::vector<StepInput>& ins);
  void add_dummy_seq(StepInput& in, int ntok, bool sampled);
  void warmup();
  void process_outputs(int g, const StepInput& in, const StepOutput& out,
                       std::vector<SeqStep>& seqs, EngineStats& st, std::vector<Response>& outv,
                       std::set<Request*>& done);
  int group_of_rank(int rank) const { return dp_ > 1 ? rank : 0; }
  std::vector<int> graph_sizes_;
  int mtp_n_ = 0;             // MTP drafts per step
  int dp_ = 1;                // DP groups
  int pc_moe_tp_ = 1, pc_moe_ep_ = 1;
  int num_snaps_ = 0;         // KDA state snapshot slots per group
  int num_hpages_ = 0, num_hsnaps_ = 0;  // host tier pages / snapshot slots per group
  int adp_wait_ = 0, adp_batch_wait_ = 0;  // attention-DP balance counters
  bool hold_prefills_ = false;             // this step: no prefill chunks (balance)
  bool hold_started_ = true;               // ... including further chunks of started prompts
  // attention DP: prefill tokens per GPU and step while sessions decode on any GPU (one GPU's
  // prefill chunk stalls every GPU at the MoE exchanges); 0: max_num_tokens (default with balance)
  int adp_prefill_chunk_ = 1024;
  bool adp_decoding_ = false;              // this step: some GPU has a decoding session
  std::set<int> eos_;

  EngineConfig cfg_;
  ModelConfig mcfg_;
  int max_seq_len_ = 0;
  int num_pages_ = 0;
  int max_blocks_ = 0;
  std::unique_ptr<Checkpoint> ck_;
  std::vector<ncclComm_t> comms_;
  std::vector<std::unique_ptr<ModelRunner>> runners_;
  std::vector<std::thread> workers_;
  std::thread sched_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> shutdown_called_{false};
  std::atomic<bool> has_fatal_{false};
  std::string fatal_;

  // step handshake: the waiters spin on the atomics first (a condition-variable wake took ~175 us
  // per direction on the B200 nodes), then block on the condition variables
  std::mutex step_mu_;
  std::condition_variable step_cv_, done_cv_;
  std::atomic<int64_t> step_gen_{0};
  std::atomic<int> done_count_{0};
  const std::vector<StepInput>* cur_in_ = nullptr;
  std::vector<StepOutput> cur_out_;
  int cur_kind_ = 0;  // run_job's kind
  // overlap scheduling state (scheduler-owned)
  bool ov_env_ = true;
  bool ov_live_ = false;                       // a step launched by the scheduler is in flight
  std::vector<StepInput> ov_ins_;              // its batch (num_decode: the real sequences)
  std::vector<std::vector<SeqStep>> ov_seqs_;
  std::set<Request*> ov_done_;                 // finished in a processed step, still in the in-flight one
  bool ov_sel_ = false;                        // the in-flight graph's need_sel
  StepNext ov_next_;
  double ov_t_ = 0;                            // when the last outputs arrived (or the launch was issued)
  double ov_sched_ms_ = 0, ov_post_ms_ = 0;    // host time of the in-flight step's launch (stats)
  std::string worker_error_;

  // inbox
  std::mutex in_mu_;
  std::condition_variable in_cv_;
  std::deque<std::unique_ptr<Request>> inbox_;
  std::vector<int64_t> aborts_;

  // scheduler-owned state
  std::deque<std::unique_ptr<Request>> waiting_;
  std::vector<char> adm_reserved_;  // per group: reserved for an affinity-waiting request (this scan)
  std::vector<Group> groups_;
  int64_t iter_ = 0;
  double fwd_end_ = 0;  // when the previous step's forward returned (host time accounting)

  // outbox
  mutable std::mutex out_mu_;
  std::condition_variable out_cv_;
  std::deque<Response> outbox_;
  std::vector<EngineStats> stats_;
};

}  // namespace glm
