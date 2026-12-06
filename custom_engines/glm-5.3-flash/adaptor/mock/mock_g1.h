/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// GPU-less C++ substitute for glm::Engine with a fixed-beat step timetable: an absolute
// step grid, one batch of responses per step, fixed ordinary token ids, finish_reason "length" at
// max_tokens. Host-only (no CUDA): glm::MockG1Engine (mock_g1_engine.h) instantiates it with the
// engine's own SamplingConfig / Response / EngineStats.
//
// Timetable (step_ns = the beat):
//   * the step thread ("glm-mock-step") sleeps until step j is due at t0 + j * step_ns (absolute, never
//     drifting; CLOCK_MONOTONIC, timer slack 1 ns); a late step runs at once and the grid does not move (the steps it
//     is behind are reported);
//   * a step takes the requests added and aborted since the previous step, emits an "abort" response for
//     every aborted request it knows (no tokens), then advances every running request by tokens_per_step
//     tokens: a request's first tokens come in the first step after add_request returned;
//   * token ids cycle through `pattern`: position i of every request is pattern[i % len(pattern)];
//     the response that reaches max_tokens is the last one (finished, "length"), shortened if needed;
//   * all responses of a step are handed to get_responses() at once (one notify per step).
// Stop tokens, ignore_eos, min_tokens and sampling parameters have no effect; a request asking for
// logprobs is refused.
//
// Self-report (snapshot()): steps, steps that emitted responses, responses, wake lag (actual wake - due
// time; sum, max, histogram), the step thread's CPU time per step's work (sum, max) and in total, steps
// behind the grid (lag / step_ns; max and sum).
#pragma once

#include <pthread.h>
#include <sys/prctl.h>
#include <time.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "config.h"
#include "nlohmann/json.hpp"

namespace glm::mock
{

inline constexpr char const* kMockKind = "g1cpp";
inline constexpr char const* kMockVersion = "glm-mock-g1cpp-1";
inline constexpr int kMockVocab = 154880; // engine_api.py MockEngine.info()["vocab_size"]
inline constexpr int64_t kMockKvBlocks = 32768;
inline constexpr int kMockTokensPerBlock = 32;
// wake-lag histogram bucket upper bounds (us); the last bucket counts everything above
inline constexpr std::array<int64_t, 10> kLagBucketsUs = {10, 50, 100, 250, 500, 1000, 2000, 5000, 10000, 50000};
inline constexpr int kNumLagBuckets = static_cast<int>(kLagBucketsUs.size()) + 1;

inline int lag_bucket(int64_t lag_us)
{
    for (int i = 0; i < static_cast<int>(kLagBucketsUs.size()); ++i)
        if (lag_us <= kLagBucketsUs[i])
            return i;
    return static_cast<int>(kLagBucketsUs.size());
}

inline int64_t mono_ns()
{
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

inline int64_t thread_cpu_ns()
{
    timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

inline void sleep_until_mono(int64_t t_ns)
{
    timespec ts;
    ts.tv_sec = static_cast<time_t>(t_ns / 1000000000LL);
    ts.tv_nsec = static_cast<long>(t_ns % 1000000000LL);
    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
}

// Configuration: JSON object of engine and mock keys (unknown keys are ignored).
//   mock_step_us: int             the beat in microseconds, or
//   mock_step_ms: float = 2.0     the beat in milliseconds; if both are given they must agree
//   mock_tokens_per_step: int = 1
//   mock_pattern: [int] = [1, 2, 3]   ordinary token ids: not an eos id, within the vocabulary
//   eos_token_ids: [int] = [154820, 154827, 154829]
//   max_seq_len: int = 8192 (null / 0: 8192)   prompts of at least this length are refused
//   max_batch_size: int = 256, max_num_tokens: int = 8192, tp_size: int = 1   reported only
//   mock_report_path: str          append a JSON line of the self-report every mock_report_interval_ms
//   mock_report_interval_ms: int = 1000
struct MockG1Config
{
    int64_t step_ns = 2000000;
    int tokens_per_step = 1;
    std::vector<int> pattern{1, 2, 3};
    std::vector<int> eos_token_ids{154820, 154827, 154829};
    int max_seq_len = 8192;
    int max_batch_size = 256;
    int max_num_tokens = 8192;
    int tp_size = 1;
    std::string report_path;
    int report_interval_ms = 1000;
    // tests only (not read from JSON): step number test_stall_step spins test_stall_ns more on its thread
    int64_t test_stall_step = -1;
    int64_t test_stall_ns = 0;

    void validate() const
    {
        if (step_ns <= 0)
            throw std::invalid_argument("mock: the step must be > 0");
        if (tokens_per_step < 1)
            throw std::invalid_argument("mock: mock_tokens_per_step must be >= 1");
        if (pattern.empty())
            throw std::invalid_argument("mock: mock_pattern is empty");
        for (int t : pattern)
        {
            if (t < 0 || t >= kMockVocab)
                throw std::invalid_argument(
                    "mock: mock_pattern token " + std::to_string(t) + " is outside the vocabulary");
            if (std::find(eos_token_ids.begin(), eos_token_ids.end(), t) != eos_token_ids.end())
                throw std::invalid_argument("mock: mock_pattern token " + std::to_string(t) + " is an eos token id");
        }
        if (max_seq_len <= 1)
            throw std::invalid_argument("mock: max_seq_len must be > 1");
        if (report_interval_ms <= 0)
            throw std::invalid_argument("mock: mock_report_interval_ms must be > 0");
    }

    static MockG1Config from_json(nlohmann::json const& c)
    {
        if (!c.is_object())
            throw std::invalid_argument("mock: the config must be a JSON object");
        MockG1Config m;
        auto has = [&](char const* k) { return c.contains(k) && !c[k].is_null(); };
        auto get = [&](char const* k, auto dflt)
        {
            using T = decltype(dflt);
            if (!has(k))
                return dflt;
            try
            {
                return c[k].template get<T>();
            }
            catch (const nlohmann::json::exception& e)
            {
                throw std::invalid_argument(std::string("mock: bad value for ") + k + ": " + e.what());
            }
        };
        int64_t step_us_ns = -1, step_ms_ns = -1;
        if (has("mock_step_us"))
            step_us_ns = get("mock_step_us", int64_t{0}) * 1000;
        if (has("mock_step_ms"))
            step_ms_ns = std::llround(get("mock_step_ms", 0.0) * 1e6);
        if (step_us_ns >= 0 && step_ms_ns >= 0 && step_us_ns != step_ms_ns)
            throw std::invalid_argument("mock: mock_step_us and mock_step_ms disagree");
        m.step_ns = step_us_ns >= 0 ? step_us_ns : step_ms_ns >= 0 ? step_ms_ns : m.step_ns;
        m.tokens_per_step = get("mock_tokens_per_step", m.tokens_per_step);
        m.pattern = get("mock_pattern", m.pattern);
        m.eos_token_ids = get("eos_token_ids", m.eos_token_ids);
        int const msl = get("max_seq_len", 0);
        m.max_seq_len = msl > 0 ? msl : 8192;
        m.max_batch_size = get("max_batch_size", m.max_batch_size);
        m.max_num_tokens = get("max_num_tokens", m.max_num_tokens);
        m.tp_size = get("tp_size", m.tp_size);
        m.report_path = get("mock_report_path", m.report_path);
        m.report_interval_ms = get("mock_report_interval_ms", m.report_interval_ms);
        m.validate();
        return m;
    }

    // The parameters that define the substitute's behaviour (not where it reports): identical in every
    // server that runs the same substitute. Keys sorted, no spaces.
    nlohmann::json params() const
    {
        return {{"kind", kMockKind}, {"version", kMockVersion}, {"step_ns", step_ns},
            {"tokens_per_step", tokens_per_step}, {"pattern", pattern}, {"eos_token_ids", eos_token_ids},
            {"vocab_size", kMockVocab}, {"max_seq_len", max_seq_len}, {"max_batch_size", max_batch_size},
            {"max_num_tokens", max_num_tokens}, {"tp_size", tp_size}};
    }

    std::string params_line() const
    {
        return "GLM_MOCK_PARAMS " + params().dump();
    }
};

// The self-report. Counters are cumulative since start(); the max_* fields cover the time since the last
// snapshot(reset_max = true).
struct MockG1Snapshot
{
    int64_t steps = 0;        // steps run
    int64_t busy_steps = 0;   // steps that emitted at least one response
    int64_t responses = 0;    // responses emitted
    int64_t finished = 0;     // requests finished with "length"
    int64_t aborted = 0;      // abort responses emitted
    int64_t wake_lag_ns = 0;  // sum over steps of (wake - due)
    int64_t cpu_ns = 0;       // sum over steps of the step thread's CPU time for the step's work
    int64_t behind_steps = 0; // sum over steps of lag / step_ns
    int64_t max_wake_lag_ns = 0;
    int64_t max_cpu_ns = 0;
    int64_t max_behind = 0;
    int64_t thread_cpu_ns = 0; // the step thread's CPU time in total (sleeping overhead included)
    int64_t active = 0;        // running requests after the last step
    int64_t t0_ns = 0;         // CLOCK_MONOTONIC due time of step 0 (0: not started)
    int64_t step_ns = 0;
    int tokens_per_step = 0;
    std::array<int64_t, kNumLagBuckets> lag_hist{};

    nlohmann::json to_json() const
    {
        return {{"kind", kMockKind}, {"steps", steps}, {"busy_steps", busy_steps}, {"responses", responses},
            {"finished", finished}, {"aborted", aborted}, {"wake_lag_ns", wake_lag_ns}, {"cpu_ns", cpu_ns},
            {"behind_steps", behind_steps}, {"max_wake_lag_ns", max_wake_lag_ns}, {"max_cpu_ns", max_cpu_ns},
            {"max_behind", max_behind}, {"thread_cpu_ns", thread_cpu_ns}, {"active", active}, {"t0_ns", t0_ns},
            {"step_ns", step_ns}, {"tokens_per_step", tokens_per_step}, {"lag_hist", lag_hist},
            {"lag_buckets_us", kLagBucketsUs}};
    }
};

// Written by the step thread only (relaxed stores); read by snapshot() from any thread.
struct MockG1Counters
{
    std::atomic<int64_t> steps{0}, busy_steps{0}, responses{0}, finished{0}, aborted{0}, wake_lag_ns{0}, cpu_ns{0},
        behind_steps{0}, max_wake_lag_ns{0}, max_cpu_ns{0}, max_behind{0}, thread_cpu_ns{0}, active{0}, t0_ns{0};
    std::array<std::atomic<int64_t>, kNumLagBuckets> lag_hist{};

    static void add(std::atomic<int64_t>& a, int64_t v)
    {
        a.store(a.load(std::memory_order_relaxed) + v, std::memory_order_relaxed);
    }

    static void raise(std::atomic<int64_t>& a, int64_t v)
    {
        if (v > a.load(std::memory_order_relaxed))
            a.store(v, std::memory_order_relaxed);
    }
};

// The substitute. Types provides Sampling (max_tokens, logprobs), Response (the glm::Response fields) and
// Stats (the glm::EngineStats fields drain_stats() fills); glm::MockG1Engine uses the engine's own types.
// The methods are glm::Engine's: add_request / abort_request (any thread; a short lock), get_responses,
// drain_stats, the info getters, start, shutdown, fatal_error.
template <typename Types>
class MockG1EngineT
{
public:
    using Sampling = typename Types::Sampling;
    using Response = typename Types::Response;
    using Stats = typename Types::Stats;
    static constexpr char const* kVersion = kMockVersion;

    // on_step_thread: run first on the step thread (after it is named "glm-mock-step"), e.g. to register the
    // thread with a host; an exception from it makes start() throw.
    explicit MockG1EngineT(MockG1Config cfg, std::function<void()> on_step_thread = {})
        : cfg_(std::move(cfg))
        , on_step_thread_(std::move(on_step_thread))
    {
        cfg_.validate();
        mcfg_.vocab = kMockVocab;
        mcfg_.eos_ids = cfg_.eos_token_ids;
        const size_t p = cfg_.pattern.size();
        chunks_.resize(p);
        for (size_t s = 0; s < p; ++s)
            for (int i = 0; i < cfg_.tokens_per_step; ++i)
                chunks_[s].push_back(cfg_.pattern[(s + i) % p]);
    }

    explicit MockG1EngineT(nlohmann::json const& config, std::function<void()> on_step_thread = {})
        : MockG1EngineT(MockG1Config::from_json(config), std::move(on_step_thread))
    {
    }

    MockG1EngineT(MockG1EngineT const&) = delete;
    MockG1EngineT& operator=(MockG1EngineT const&) = delete;

    ~MockG1EngineT()
    {
        shutdown();
    }

    // Starts the step thread (and the report thread); returns once step 0's due time is set.
    void start()
    {
        std::lock_guard<std::mutex> lk(life_mu_);
        if (started_)
            throw std::logic_error("mock: start() called twice");
        started_ = true;
        if (!cfg_.report_path.empty())
        {
            report_file_ = std::fopen(cfg_.report_path.c_str(), "a");
            if (!report_file_)
                throw std::runtime_error("mock: cannot open mock_report_path " + cfg_.report_path);
        }
        step_thread_ = std::thread([this] { step_loop(); });
        {
            std::unique_lock<std::mutex> rl(ready_mu_);
            ready_cv_.wait(rl, [&] { return ready_state_ != 0; });
        }
        if (ready_state_ < 0)
        {
            step_thread_.join();
            throw std::runtime_error("mock: the step thread failed to start: " + ready_error_);
        }
        if (report_file_)
            report_thread_ = std::thread([this] { report_loop(); });
    }

    // "" accepts; otherwise the refusal add_request raises (std::invalid_argument).
    std::string precheck(int prompt_len, Sampling const& p) const
    {
        if (p.logprobs >= 0)
            return "the G1 substitute does not produce logprobs";
        if (p.max_tokens < 1)
            return "max_tokens must be >= 1";
        if (prompt_len >= cfg_.max_seq_len)
            return "prompt length " + std::to_string(prompt_len) + " exceeds max_seq_len";
        return std::string();
    }

    void add_request(int64_t id, std::vector<int> prompt, Sampling params)
    {
        const std::string err = precheck(static_cast<int>(prompt.size()), params);
        if (!err.empty())
            throw std::invalid_argument(err);
        std::lock_guard<std::mutex> lk(in_mu_);
        new_.push_back(NewReq{id, params.max_tokens, static_cast<int>(prompt.size())});
    }

    void abort_request(int64_t id)
    {
        std::lock_guard<std::mutex> lk(in_mu_);
        aborts_.push_back(id);
    }

    // Blocks up to timeout_ms for the next step's responses; returns everything queued.
    std::vector<Response> get_responses(int timeout_ms)
    {
        std::vector<Response> r;
        std::unique_lock<std::mutex> lk(out_mu_);
        if (out_.empty() && timeout_ms > 0)
            out_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                [&] { return !out_.empty() || stop_.load(std::memory_order_relaxed); });
        r.swap(out_);
        return r;
    }

    // One record of the current state if a step emitted responses since the last call, else none.
    std::vector<Stats> drain_stats()
    {
        std::vector<Stats> v;
        const int64_t busy = counters_.busy_steps.load(std::memory_order_relaxed);
        if (busy == drained_busy_.exchange(busy))
            return v;
        int const n = static_cast<int>(counters_.active.load(std::memory_order_relaxed));
        Stats s;
        s.iter = busy;
        s.num_active = n;
        s.num_waiting = 0;
        s.num_gen_requests = n;
        s.iter_latency_ms = static_cast<double>(cfg_.step_ns) / 1e6;
        s.total_pages = static_cast<int>(kMockKvBlocks);
        s.free_pages = static_cast<int>(kMockKvBlocks) - n;
        timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        s.timestamp_us = static_cast<int64_t>(ts.tv_sec) * 1000000 + ts.tv_nsec / 1000;
        v.push_back(std::move(s));
        return v;
    }

    void shutdown()
    {
        std::lock_guard<std::mutex> lk(life_mu_);
        stop_.store(true);
        {
            std::lock_guard<std::mutex> ol(out_mu_);
        }
        out_cv_.notify_all();
        if (step_thread_.joinable())
            step_thread_.join();
        {
            std::lock_guard<std::mutex> rl(rep_mu_);
            rep_stop_ = true;
        }
        rep_cv_.notify_all();
        if (report_thread_.joinable())
            report_thread_.join();
        if (report_file_)
        {
            std::fclose(report_file_);
            report_file_ = nullptr;
        }
    }

    std::string fatal_error() const
    {
        return std::string();
    }

    bool has_fatal_error() const noexcept
    {
        return false;
    }

    // glm::Engine's info getters (engine_api.py info() keys)
    ModelConfig const& model_config() const
    {
        return mcfg_;
    }

    int max_seq_len() const
    {
        return cfg_.max_seq_len;
    }

    int total_pages() const
    {
        return static_cast<int>(kMockKvBlocks);
    }

    int host_pages() const
    {
        return 0;
    }

    int max_batch_size() const
    {
        return cfg_.max_batch_size;
    }

    int max_num_tokens() const
    {
        return cfg_.max_num_tokens;
    }

    int tp_size() const
    {
        return cfg_.tp_size;
    }

    int dp_size() const
    {
        return 1;
    }

    int moe_ep_size() const
    {
        return 1;
    }

    int moe_tp_size() const
    {
        return 1;
    }

    bool block_reuse() const
    {
        return false;
    }

    int num_snapshots() const
    {
        return 0;
    }

    int mtp_num_draft_tokens() const
    {
        return 0;
    }

    int64_t kv_cache_tokens() const
    {
        return int64_t{1} << 20;
    }

    MockG1Config const& config() const
    {
        return cfg_;
    }

    // "GLM_MOCK_PARAMS <json>": the substitute's parameters, the same bytes in every server running it.
    std::string params_line() const
    {
        return cfg_.params_line();
    }

    MockG1Snapshot snapshot(bool reset_max = false)
    {
        MockG1Counters& c = counters_;
        auto ld = [](std::atomic<int64_t>& a) { return a.load(std::memory_order_relaxed); };
        auto mx = [&](std::atomic<int64_t>& a) { return reset_max ? a.exchange(0) : ld(a); };
        MockG1Snapshot s;
        s.steps = ld(c.steps);
        s.busy_steps = ld(c.busy_steps);
        s.responses = ld(c.responses);
        s.finished = ld(c.finished);
        s.aborted = ld(c.aborted);
        s.wake_lag_ns = ld(c.wake_lag_ns);
        s.cpu_ns = ld(c.cpu_ns);
        s.behind_steps = ld(c.behind_steps);
        s.max_wake_lag_ns = mx(c.max_wake_lag_ns);
        s.max_cpu_ns = mx(c.max_cpu_ns);
        s.max_behind = mx(c.max_behind);
        s.thread_cpu_ns = ld(c.thread_cpu_ns);
        s.active = ld(c.active);
        s.t0_ns = ld(c.t0_ns);
        s.step_ns = cfg_.step_ns;
        s.tokens_per_step = cfg_.tokens_per_step;
        for (int i = 0; i < kNumLagBuckets; ++i)
            s.lag_hist[i] = ld(c.lag_hist[i]);
        return s;
    }

    nlohmann::json self_report(bool reset_max = false)
    {
        return snapshot(reset_max).to_json();
    }

private:
    struct NewReq
    {
        int64_t id;
        int max_tokens;
        int num_prompt;
    };

    struct Slot
    {
        int64_t id;
        int pos; // tokens emitted
        int n;   // max_tokens
        int num_prompt;
    };

    void emit(std::vector<Response>& out, Slot const& s, int const* b, int const* e, int generated, bool finished,
        char const* reason)
    {
        Response r;
        r.request_id = s.id;
        r.token_ids.assign(b, e);
        r.finished = finished;
        r.finish_reason = reason;
        r.stop_token_id = -1;
        r.num_prompt_tokens = s.num_prompt;
        r.num_generated_tokens = generated;
        out.push_back(std::move(r));
    }

    // One step's work (step thread only).
    void run_step(std::vector<Response>& out)
    {
        {
            std::lock_guard<std::mutex> lk(in_mu_);
            new_.swap(new_work_);
            aborts_.swap(abort_work_);
        }
        for (NewReq const& a : new_work_)
        {
            auto it = idx_.find(a.id);
            if (it != idx_.end())
            {
                *it->second = Slot{a.id, 0, a.max_tokens, a.num_prompt}; // a reused id restarts in place
            }
            else
            {
                act_.push_back(Slot{a.id, 0, a.max_tokens, a.num_prompt});
                idx_.emplace(a.id, std::prev(act_.end()));
            }
        }
        new_work_.clear();
        int64_t aborted = 0, done = 0;
        for (int64_t id : abort_work_)
        {
            auto it = idx_.find(id);
            if (it == idx_.end())
                continue; // unknown or already finished: no response
            emit(out, *it->second, nullptr, nullptr, it->second->pos, true, "abort");
            act_.erase(it->second);
            idx_.erase(it);
            ++aborted;
        }
        abort_work_.clear();
        int const k = cfg_.tokens_per_step;
        const size_t p = chunks_.size();
        for (auto it = act_.begin(); it != act_.end();)
        {
            Slot& s = *it;
            std::vector<int> const& chunk = chunks_[static_cast<size_t>(s.pos) % p];
            int const left = s.n - s.pos;
            if (left <= k)
            {
                emit(out, s, chunk.data(), chunk.data() + left, s.n, true, "length");
                idx_.erase(s.id);
                it = act_.erase(it);
                ++done;
            }
            else
            {
                s.pos += k;
                emit(out, s, chunk.data(), chunk.data() + k, s.pos, false, "");
                ++it;
            }
        }
        MockG1Counters::add(counters_.finished, done);
        MockG1Counters::add(counters_.aborted, aborted);
        counters_.active.store(static_cast<int64_t>(act_.size()), std::memory_order_relaxed);
    }

    void set_ready(int state, std::string err = std::string())
    {
        {
            std::lock_guard<std::mutex> lk(ready_mu_);
            ready_state_ = state;
            ready_error_ = std::move(err);
        }
        ready_cv_.notify_all();
    }

    // The step thread runs on an absolute CLOCK_MONOTONIC grid.
    void step_loop()
    {
        pthread_setname_np(pthread_self(), "glm-mock-step");
        prctl(PR_SET_TIMERSLACK, 1UL); // wake at the due time, not up to the default 50 us later
        if (on_step_thread_)
        {
            try
            {
                on_step_thread_();
            }
            catch (std::exception const& e)
            {
                set_ready(-1, e.what());
                return;
            }
            catch (...)
            {
                set_ready(-1, "unknown exception");
                return;
            }
        }
        MockG1Counters& c = counters_;
        const int64_t step = cfg_.step_ns;
        int64_t due = mono_ns() + step;
        c.t0_ns.store(due);
        set_ready(1);
        std::vector<Response> out;
        while (!stop_.load(std::memory_order_relaxed))
        {
            int64_t now = mono_ns();
            while (now < due)
            {
                sleep_until_mono(due);
                now = mono_ns();
            }
            if (stop_.load(std::memory_order_relaxed))
                break;
            const int64_t lag = now - due;
            const int64_t c0 = thread_cpu_ns();
            if (c.steps.load(std::memory_order_relaxed) == cfg_.test_stall_step)
            {
                const int64_t until = c0 + cfg_.test_stall_ns;
                while (thread_cpu_ns() < until)
                {
                }
            }
            run_step(out);
            const int64_t nout = static_cast<int64_t>(out.size());
            if (nout > 0)
            {
                {
                    std::lock_guard<std::mutex> lk(out_mu_);
                    if (out_.empty())
                    {
                        out_.swap(out);
                    }
                    else
                    {
                        for (Response& r : out)
                            out_.push_back(std::move(r));
                    }
                }
                out_cv_.notify_one();
                out.clear();
                MockG1Counters::add(c.busy_steps, 1);
                MockG1Counters::add(c.responses, nout);
            }
            const int64_t c1 = thread_cpu_ns();
            const int64_t cpu = c1 - c0;
            const int64_t behind = lag / step;
            MockG1Counters::add(c.steps, 1);
            MockG1Counters::add(c.wake_lag_ns, lag);
            MockG1Counters::add(c.cpu_ns, cpu);
            MockG1Counters::add(c.behind_steps, behind);
            MockG1Counters::add(c.lag_hist[lag_bucket(lag / 1000)], 1);
            MockG1Counters::raise(c.max_wake_lag_ns, lag);
            MockG1Counters::raise(c.max_cpu_ns, cpu);
            MockG1Counters::raise(c.max_behind, behind);
            c.thread_cpu_ns.store(c1, std::memory_order_relaxed);
            due += step;
        }
    }

    // The report thread ("glm-mock-rpt", only with mock_report_path): one JSON line per interval and a
    // final one at shutdown; the max_* fields cover the interval.
    void report_loop()
    {
        pthread_setname_np(pthread_self(), "glm-mock-rpt");
        std::unique_lock<std::mutex> lk(rep_mu_);
        bool final_line = false;
        while (!final_line)
        {
            final_line
                = rep_cv_.wait_for(lk, std::chrono::milliseconds(cfg_.report_interval_ms), [&] { return rep_stop_; });
            timespec rt;
            clock_gettime(CLOCK_REALTIME, &rt);
            nlohmann::json j = {{"event", "glm_mock_report"}, {"t_mono_ns", mono_ns()},
                {"t_unix_ns", static_cast<int64_t>(rt.tv_sec) * 1000000000LL + rt.tv_nsec}, {"final", final_line},
                {"mock", snapshot(true).to_json()}};
            const std::string line = j.dump() + "\n";
            std::fwrite(line.data(), 1, line.size(), report_file_);
            std::fflush(report_file_);
        }
    }

    MockG1Config cfg_;
    std::function<void()> on_step_thread_;
    ModelConfig mcfg_;
    std::vector<std::vector<int>> chunks_; // chunks_[s]: the tokens of a step that starts at position s (mod p)

    std::mutex life_mu_;
    bool started_ = false;
    std::atomic<bool> stop_{false};
    std::thread step_thread_, report_thread_;
    std::mutex ready_mu_;
    std::condition_variable ready_cv_;
    int ready_state_ = 0; // 0: starting, 1: running, -1: failed
    std::string ready_error_;

    std::mutex in_mu_; // inbox
    std::vector<NewReq> new_;
    std::vector<int64_t> aborts_;

    // step-thread state
    std::vector<NewReq> new_work_;
    std::vector<int64_t> abort_work_;
    std::list<Slot> act_; // running requests in arrival order
    std::unordered_map<int64_t, typename std::list<Slot>::iterator> idx_;

    std::mutex out_mu_; // outbox
    std::condition_variable out_cv_;
    std::vector<Response> out_;

    MockG1Counters counters_;
    std::atomic<int64_t> drained_busy_{0};

    std::mutex rep_mu_;
    std::condition_variable rep_cv_;
    bool rep_stop_ = false;
    FILE* report_file_ = nullptr;
};

} // namespace glm::mock
