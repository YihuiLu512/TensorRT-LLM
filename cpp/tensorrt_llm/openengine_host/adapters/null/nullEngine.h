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

#pragma once

//! The engine of the null adapter (libnull_oeh_adapter.so): an in-process engine stand-in with the step schedule and
//! token encoding of the E18 S-IN test mode, producing oeh_event_batch columns instead of ResponseItems.
//!
//! Steps follow an absolute schedule on CLOCK_MONOTONIC: step s is due at origin + s * step. Token i of step s is
//! (s * tpm + i) mod 2^31, so the tokens of one request are consecutive integers and a reader recovers each event's
//! due time as origin + (token / tpm) * step. A request asks for steps = ceil(max_tokens / tpm) steps; each step
//! gives it one event with tpm tokens, the last one finishing with LENGTH. A cancelled request gets one CANCELLED
//! event without tokens at its next step. Requests are sharded over the step threads by handle (handle % threads);
//! each step thread hands the events of one step to on_events in one batch. A late step thread runs the next step at
//! once (no step is skipped).
//!
//! Configuration (the adapter's JSON config) and the S-IN flags it replaces, one to one:
//!
//!   JSON key          S-IN flag          meaning (same range and default as the flag)
//!   step_us           --sin-step-us      step period in us, 1..10000000 (default 2000; S-IN: 0 = mode off)
//!   threads           --sin-threads      step threads, 1..64 (1)
//!   tpm               --sin-tpm          tokens per event, 1..1024 (1)
//!   burn_us           --sin-burn-us      busy CPU per step and thread before the batch is handed over, 0..1000000 (0)
//!   cpus              --sin-cpus         CPUs of the step threads, round robin: [A, B, ...] or "A,B,..." (inherit)
//!   origin_ns         --sin-origin-ns    CLOCK_MONOTONIC origin of the schedule, 0 = when started (0)
//!   stats             --sin-stats        jsonl path, one line per second (none)
//!   emitted           --sin-emitted      json path written at stop: events by due second (none)
//!
//! N (steps per request) comes from each request's stopping.max_tokens, as in S-IN. Test-only key (no S-IN flag):
//! fault: {"dead_after_items": K}: once K events have been handed over, on_engine_dead is called and no further
//! event is produced. The keys the host writes into every adapter's config (template, launcher_endpoint, parent_pid,
//! log_level, inject, segtime, git_sha, startup_fields) are ignored; any other unknown key is rejected.

#include "tensorrt_llm/openengine_host/oehost_adapter.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace tensorrt_llm::oehost::nulladapter
{

struct NullConfig
{
    std::int64_t stepNs = 2'000'000;
    std::uint32_t threads = 1;
    std::uint32_t tokensPerItem = 1;
    std::int64_t burnNsPerStep = 0;
    std::vector<int> cpus;
    std::int64_t originNs = 0;
    std::string statsPath;
    std::string emittedPath;
    std::uint64_t deadAfterItems = 0; //!< fault.dead_after_items; 0: off.
};

//! Parses the adapter config (JSON object; empty text = defaults). Throws std::invalid_argument with a message that
//! names the key.
[[nodiscard]] NullConfig parseNullConfig(std::string_view json);

class NullEngine
{
public:
    struct Callbacks
    {
        std::function<void(oeh_event_batch const&)> onEvents;
        std::function<void(std::string_view reason)> onDead;
        std::function<void(char const* name)> registerThread;
        std::function<void()> injectHd; //!< Per event, before the batch is handed over.
        std::function<void(int level, std::string_view event, oeh::Pairs const& fields)> log;
    };

    NullEngine(NullConfig config, Callbacks callbacks);
    NullEngine(NullEngine const&) = delete;
    NullEngine& operator=(NullEngine const&) = delete;
    ~NullEngine();

    void start();
    //! Stops the step threads (requests in flight get no further event) and writes the emitted file. No callback
    //! after it returns.
    void stop();

    //! Queues a request of steps steps (at least 1). false once stopped.
    bool submit(std::uint64_t handle, std::uint32_t steps);
    //! The request ends with a CANCELLED event at its shard's next step (nothing when it has already ended).
    bool cancel(std::uint64_t handle);

    [[nodiscard]] std::int64_t originNs() const noexcept;
    [[nodiscard]] NullConfig const& getConfig() const noexcept;
    [[nodiscard]] std::string sampleJson() const; //!< OEH_STATS_SAMPLE
    [[nodiscard]] std::string metaJson() const;   //!< OEH_STATS_META

    [[nodiscard]] static std::int64_t monotonicNs() noexcept;
    //! Steps a request of max_tokens tokens asks for.
    [[nodiscard]] static std::uint32_t stepsFor(std::uint32_t maxTokens, std::uint32_t tpm) noexcept;

private:
    struct Request
    {
        std::uint64_t handle = 0;
        std::uint32_t remaining = 0;
    };

    struct Shard
    {
        std::mutex mutex;
        std::vector<Request> pending;
        std::vector<std::uint64_t> cancels;
        std::vector<Request> active; //!< Owned by the step thread.
        std::thread thread;
        std::atomic<std::uint64_t> steps{0};
        std::atomic<std::uint64_t> nonEmptySteps{0};
        std::atomic<std::uint64_t> items{0};
        std::atomic<std::uint64_t> activeCount{0};
        std::atomic<std::int64_t> maxLateNs{0};
        std::atomic<std::int64_t> lastStep{-1};
        std::vector<std::atomic<std::uint64_t>> emittedBySecond;

        explicit Shard(std::size_t seconds)
            : emittedBySecond(seconds)
        {
        }
    };

    void stepLoop(Shard& shard, std::size_t index);
    void statsLoop();
    void writeEmitted() const;
    void hand(Shard& shard, oeh::EventBatchBuilder& batch);

    NullConfig mConfig;
    Callbacks mCb;
    std::int64_t mOriginNs = 0;
    std::vector<std::unique_ptr<Shard>> mShards;
    std::atomic<bool> mStop{false};
    std::atomic<bool> mDead{false};
    std::shared_mutex mDeadMutex; //!< Only taken when fault.dead_after_items is set.
    std::atomic<std::uint64_t> mHanded{0};
    std::atomic<std::uint64_t> mBatches{0};
    std::thread mStats;
    std::atomic<std::uint64_t> mSubmitted{0};
    std::atomic<std::uint64_t> mCancelled{0};
    bool mStarted = false;
    std::mutex mStopMutex;
};

} // namespace tensorrt_llm::oehost::nulladapter
