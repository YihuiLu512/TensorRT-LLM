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

#include "tensorrt_llm/openengine_host/adapters/null/nullEngine.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <ctime>
#include <fstream>
#include <limits>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <unordered_set>

namespace tensorrt_llm::oehost::nulladapter
{

namespace
{

constexpr std::size_t kEmittedSeconds = 6 * 3600;
constexpr std::int64_t kSecondNs = 1'000'000'000;
constexpr std::uint32_t kTokenMask = 0x7fffffffU;

void sleepUntil(std::int64_t ns)
{
    timespec ts{static_cast<time_t>(ns / kSecondNs), static_cast<long>(ns % kSecondNs)};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR)
    {
    }
}

void burn(std::int64_t ns)
{
    if (ns <= 0)
    {
        return;
    }
    auto const until = NullEngine::monotonicNs() + ns;
    while (NullEngine::monotonicNs() < until)
    {
    }
}

void atomicMax(std::atomic<std::int64_t>& a, std::int64_t v)
{
    auto cur = a.load(std::memory_order_relaxed);
    while (v > cur && !a.compare_exchange_weak(cur, v, std::memory_order_relaxed))
    {
    }
}

std::uint64_t number(nlohmann::json const& v, std::string const& key, std::uint64_t max)
{
    if (!v.is_number_integer() || (v.is_number_integer() && !v.is_number_unsigned() && v.get<std::int64_t>() < 0))
    {
        throw std::invalid_argument(key + ": expected a non-negative integer");
    }
    auto const n = v.get<std::uint64_t>();
    if (n > max)
    {
        throw std::invalid_argument(key + ": " + std::to_string(n) + " is above " + std::to_string(max));
    }
    return n;
}

std::vector<int> parseCpus(nlohmann::json const& v)
{
    std::vector<int> cpus;
    if (v.is_array())
    {
        for (auto const& c : v)
        {
            cpus.push_back(static_cast<int>(number(c, "cpus", 4095)));
        }
        return cpus;
    }
    if (!v.is_string())
    {
        throw std::invalid_argument("cpus: expected an array of CPU numbers or \"A,B,...\"");
    }
    auto const text = v.get<std::string>();
    std::size_t pos = 0;
    while (pos <= text.size())
    {
        auto const comma = text.find(',', pos);
        auto const end = comma == std::string::npos ? text.size() : comma;
        auto const item = text.substr(pos, end - pos);
        if (item.empty() || item.find_first_not_of("0123456789") != std::string::npos || item.size() > 4)
        {
            throw std::invalid_argument("cpus: \"" + item + "\" is not a CPU number");
        }
        cpus.push_back(static_cast<int>(number(nlohmann::json(std::stoull(item)), "cpus", 4095)));
        if (comma == std::string::npos)
        {
            break;
        }
        pos = comma + 1;
    }
    return cpus;
}

//! Keys trtllm-openengine-host puts into every adapter's config before --adapter-config (main.cpp adapterConfig).
bool isHostKey(std::string const& key)
{
    static char const* const kHostKeys[] = {
        "template", "launcher_endpoint", "parent_pid", "log_level", "inject", "segtime", "git_sha", "startup_fields"};
    for (auto const* k : kHostKeys)
    {
        if (key == k)
        {
            return true;
        }
    }
    return false;
}

} // namespace

NullConfig parseNullConfig(std::string_view json)
{
    NullConfig c;
    if (json.find_first_not_of(" \t\r\n") == std::string_view::npos)
    {
        return c;
    }
    nlohmann::json j;
    try
    {
        j = nlohmann::json::parse(json);
    }
    catch (nlohmann::json::exception const& e)
    {
        throw std::invalid_argument(std::string("config is not JSON: ") + e.what());
    }
    if (!j.is_object())
    {
        throw std::invalid_argument("config must be a JSON object");
    }
    for (auto const& [key, v] : j.items())
    {
        if (key == "step_us")
        {
            c.stepNs = static_cast<std::int64_t>(number(v, key, 10'000'000)) * 1000;
            if (c.stepNs == 0)
            {
                throw std::invalid_argument("step_us must be at least 1");
            }
        }
        else if (key == "threads")
        {
            c.threads = static_cast<std::uint32_t>(number(v, key, 64));
            if (c.threads == 0)
            {
                throw std::invalid_argument("threads must be at least 1");
            }
        }
        else if (key == "tpm")
        {
            c.tokensPerItem = static_cast<std::uint32_t>(number(v, key, 1024));
            if (c.tokensPerItem == 0)
            {
                throw std::invalid_argument("tpm must be at least 1");
            }
        }
        else if (key == "burn_us")
        {
            c.burnNsPerStep = static_cast<std::int64_t>(number(v, key, 1'000'000)) * 1000;
        }
        else if (key == "cpus")
        {
            c.cpus = parseCpus(v);
        }
        else if (key == "origin_ns")
        {
            c.originNs = static_cast<std::int64_t>(number(v, key, std::numeric_limits<std::int64_t>::max()));
        }
        else if (key == "stats" || key == "emitted")
        {
            if (!v.is_string())
            {
                throw std::invalid_argument(key + ": expected a path string");
            }
            (key == "stats" ? c.statsPath : c.emittedPath) = v.get<std::string>();
        }
        else if (key == "fault")
        {
            if (!v.is_object())
            {
                throw std::invalid_argument("fault: expected an object");
            }
            for (auto const& [fk, fv] : v.items())
            {
                if (fk != "dead_after_items")
                {
                    throw std::invalid_argument("fault: unknown key " + fk);
                }
                c.deadAfterItems = number(fv, "fault.dead_after_items", std::numeric_limits<std::uint64_t>::max());
            }
        }
        else if (isHostKey(key))
        {
            // Written by trtllm-openengine-host into every adapter's config; nothing for the null engine.
        }
        else
        {
            throw std::invalid_argument("unknown key " + key);
        }
    }
    return c;
}

std::int64_t NullEngine::monotonicNs() noexcept
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<std::int64_t>(ts.tv_sec) * kSecondNs + ts.tv_nsec;
}

std::uint32_t NullEngine::stepsFor(std::uint32_t maxTokens, std::uint32_t tpm) noexcept
{
    auto const steps = (static_cast<std::uint64_t>(maxTokens) + tpm - 1) / tpm;
    return std::max<std::uint32_t>(static_cast<std::uint32_t>(steps), 1);
}

NullEngine::NullEngine(NullConfig config, Callbacks callbacks)
    : mConfig(std::move(config))
    , mCb(std::move(callbacks))
{
    if (mConfig.stepNs <= 0 || mConfig.threads == 0 || mConfig.tokensPerItem == 0)
    {
        throw std::invalid_argument("null adapter: step, threads and tokens per event must be positive");
    }
    if (!mCb.onEvents)
    {
        throw std::invalid_argument("null adapter: no event sink");
    }
    for (std::uint32_t i = 0; i < mConfig.threads; ++i)
    {
        mShards.push_back(std::make_unique<Shard>(kEmittedSeconds));
    }
}

NullEngine::~NullEngine()
{
    stop();
}

std::int64_t NullEngine::originNs() const noexcept
{
    return mOriginNs;
}

NullConfig const& NullEngine::getConfig() const noexcept
{
    return mConfig;
}

bool NullEngine::submit(std::uint64_t handle, std::uint32_t steps)
{
    if (mStop.load(std::memory_order_relaxed))
    {
        return false;
    }
    auto& shard = *mShards[handle % mShards.size()];
    std::lock_guard<std::mutex> lock(shard.mutex);
    shard.pending.push_back(Request{handle, std::max<std::uint32_t>(steps, 1)});
    mSubmitted.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool NullEngine::cancel(std::uint64_t handle)
{
    if (mStop.load(std::memory_order_relaxed))
    {
        return false;
    }
    auto& shard = *mShards[handle % mShards.size()];
    std::lock_guard<std::mutex> lock(shard.mutex);
    shard.cancels.push_back(handle);
    mCancelled.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void NullEngine::start()
{
    std::lock_guard<std::mutex> lock(mStopMutex);
    if (mStarted)
    {
        return;
    }
    mStarted = true;
    mOriginNs = mConfig.originNs > 0 ? mConfig.originNs : monotonicNs();
    for (std::size_t k = 0; k < mShards.size(); ++k)
    {
        mShards[k]->thread = std::thread([this, k] { stepLoop(*mShards[k], k); });
    }
    if (!mConfig.statsPath.empty())
    {
        mStats = std::thread([this] { statsLoop(); });
    }
    if (mCb.log)
    {
        mCb.log(OEH_LOG_INFO, "null_started",
            {{"origin_ns", std::to_string(mOriginNs)}, {"step_ns", std::to_string(mConfig.stepNs)},
                {"threads", std::to_string(mConfig.threads)}, {"tpm", std::to_string(mConfig.tokensPerItem)},
                {"burn_ns", std::to_string(mConfig.burnNsPerStep)},
                {"dead_after_items", std::to_string(mConfig.deadAfterItems)}});
    }
}

void NullEngine::stop()
{
    std::lock_guard<std::mutex> lock(mStopMutex);
    if (!mStarted || mStop.exchange(true))
    {
        mStop.store(true);
        return;
    }
    for (auto& shard : mShards)
    {
        if (shard->thread.joinable())
        {
            shard->thread.join();
        }
    }
    if (mStats.joinable())
    {
        mStats.join();
    }
    writeEmitted();
}

void NullEngine::hand(Shard& /*shard*/, oeh::EventBatchBuilder& batch)
{
    auto const n = static_cast<std::uint64_t>(batch.size());
    if (mConfig.deadAfterItems == 0)
    {
        mCb.onEvents(batch.view());
        mBatches.fetch_add(1, std::memory_order_relaxed);
        mHanded.fetch_add(n, std::memory_order_relaxed);
        return;
    }
    std::uint64_t total = 0;
    {
        std::shared_lock<std::shared_mutex> lock(mDeadMutex);
        if (mDead.load())
        {
            return;
        }
        mCb.onEvents(batch.view());
        mBatches.fetch_add(1, std::memory_order_relaxed);
        total = mHanded.fetch_add(n) + n;
    }
    if (total >= mConfig.deadAfterItems && !mDead.exchange(true))
    {
        // Waits for every on_events call in progress: none follows on_engine_dead (B-10).
        std::unique_lock<std::shared_mutex> lock(mDeadMutex);
        if (mCb.log)
        {
            mCb.log(OEH_LOG_WARNING, "null_fault_engine_dead", {{"events", std::to_string(total)}});
        }
        if (mCb.onDead)
        {
            mCb.onDead("null adapter fault: dead_after_items");
        }
    }
}

void NullEngine::stepLoop(Shard& shard, std::size_t index)
{
    if (mCb.registerThread)
    {
        mCb.registerThread(("d1-sin-" + std::to_string(index)).c_str());
    }
    if (!mConfig.cpus.empty())
    {
        auto const cpu = mConfig.cpus[index % mConfig.cpus.size()];
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0 && mCb.log)
        {
            mCb.log(OEH_LOG_WARNING, "sin_pin_failed", {{"cpu", std::to_string(cpu)}});
        }
    }
    auto const step = mConfig.stepNs;
    auto const tpm = mConfig.tokensPerItem;
    auto const now0 = monotonicNs();
    std::int64_t s = now0 <= mOriginNs ? 0 : (now0 - mOriginNs + step - 1) / step;
    std::vector<Request> pending;
    std::vector<std::uint64_t> cancels;
    std::unordered_set<std::uint64_t> cancelSet;
    std::vector<std::int32_t> tokens(tpm);
    oeh::EventBatchBuilder batch;
    while (!mStop.load(std::memory_order_relaxed))
    {
        auto const due = mOriginNs + s * step;
        sleepUntil(due);
        atomicMax(shard.maxLateNs, monotonicNs() - due);
        {
            std::lock_guard<std::mutex> lock(shard.mutex);
            pending.swap(shard.pending);
            cancels.swap(shard.cancels);
        }
        if (mDead.load(std::memory_order_relaxed))
        {
            pending.clear();
            cancels.clear();
            shard.active.clear();
            ++s;
            continue;
        }
        shard.active.insert(shard.active.end(), pending.begin(), pending.end());
        pending.clear();
        cancelSet.clear();
        cancelSet.insert(cancels.begin(), cancels.end());
        cancels.clear();
        burn(mConfig.burnNsPerStep);
        batch.clear();
        std::size_t keep = 0;
        auto const base = static_cast<std::uint64_t>(s) * tpm;
        for (std::size_t r = 0; r < shard.active.size(); ++r)
        {
            auto req = shard.active[r];
            oeh::EventBatchBuilder::Event e;
            e.handle = req.handle;
            if (!cancelSet.empty() && cancelSet.count(req.handle) != 0)
            {
                e.finish = OEH_FINISH_CANCELLED;
                batch.add(e);
                if (mCb.injectHd)
                {
                    mCb.injectHd();
                }
                continue;
            }
            for (std::uint32_t i = 0; i < tpm; ++i)
            {
                tokens[i] = static_cast<std::int32_t>((base + i) & kTokenMask);
            }
            --req.remaining;
            bool const last = req.remaining == 0;
            e.tokens = tokens.data();
            e.tokenCount = tpm;
            e.finish = last ? OEH_FINISH_LENGTH : OEH_FINISH_NONE;
            batch.add(e);
            if (mCb.injectHd)
            {
                mCb.injectHd();
            }
            if (!last)
            {
                shard.active[keep++] = req;
            }
        }
        shard.active.resize(keep);
        auto const n = batch.size();
        shard.steps.fetch_add(1, std::memory_order_relaxed);
        shard.lastStep.store(s, std::memory_order_relaxed);
        shard.activeCount.store(keep, std::memory_order_relaxed);
        if (n != 0)
        {
            shard.nonEmptySteps.fetch_add(1, std::memory_order_relaxed);
            shard.items.fetch_add(n, std::memory_order_relaxed);
            auto const sec = static_cast<std::size_t>((s * step) / kSecondNs);
            if (sec < shard.emittedBySecond.size())
            {
                shard.emittedBySecond[sec].fetch_add(n, std::memory_order_relaxed);
            }
            hand(shard, batch);
        }
        ++s;
    }
}

void NullEngine::statsLoop()
{
    if (mCb.registerThread)
    {
        mCb.registerThread("d1-sin-stats");
    }
    std::ofstream out(mConfig.statsPath, std::ios::app);
    auto next = monotonicNs() + kSecondNs;
    while (!mStop.load(std::memory_order_relaxed))
    {
        sleepUntil(next);
        next += kSecondNs;
        nlohmann::json j;
        j["t_ns"] = monotonicNs();
        std::uint64_t steps = 0;
        std::uint64_t items = 0;
        std::uint64_t active = 0;
        std::int64_t late = 0;
        std::int64_t minStep = -1;
        nlohmann::json perShard = nlohmann::json::array();
        for (auto& shard : mShards)
        {
            auto const sl = shard->maxLateNs.exchange(0, std::memory_order_relaxed);
            steps += shard->steps.load(std::memory_order_relaxed);
            items += shard->items.load(std::memory_order_relaxed);
            active += shard->activeCount.load(std::memory_order_relaxed);
            late = std::max(late, sl);
            auto const ls = shard->lastStep.load(std::memory_order_relaxed);
            minStep = minStep < 0 ? ls : std::min(minStep, ls);
            perShard.push_back(
                {{"items", shard->items.load(std::memory_order_relaxed)}, {"late_ns", sl}, {"last_step", ls}});
        }
        auto const dueNow = (j["t_ns"].get<std::int64_t>() - mOriginNs) / mConfig.stepNs;
        j["steps"] = steps;
        j["items"] = items;
        j["active"] = active;
        j["max_late_ns"] = late;
        j["behind_steps"] = minStep < 0 ? 0 : dueNow - minStep;
        j["submitted"] = mSubmitted.load(std::memory_order_relaxed);
        j["cancelled"] = mCancelled.load(std::memory_order_relaxed);
        j["shards"] = perShard;
        out << j.dump() << '\n';
        out.flush();
    }
}

void NullEngine::writeEmitted() const
{
    if (mConfig.emittedPath.empty())
    {
        return;
    }
    std::vector<std::uint64_t> total(kEmittedSeconds, 0);
    std::size_t last = 0;
    for (auto const& shard : mShards)
    {
        for (std::size_t i = 0; i < kEmittedSeconds; ++i)
        {
            auto const v = shard->emittedBySecond[i].load(std::memory_order_relaxed);
            total[i] += v;
            if (v != 0)
            {
                last = std::max(last, i + 1);
            }
        }
    }
    total.resize(last);
    // Same schema as the S-IN file, so that the E18 readout reads both.
    nlohmann::json j{{"schema", "d1-sin-emitted/1"}, {"origin_ns", mOriginNs}, {"step_ns", mConfig.stepNs},
        {"tpm", mConfig.tokensPerItem}, {"threads", mConfig.threads}, {"burn_ns", mConfig.burnNsPerStep},
        {"submitted", mSubmitted.load()}, {"cancelled", mCancelled.load()}, {"items_by_due_second", total},
        {"adapter", "null"}};
    std::ofstream(mConfig.emittedPath) << j.dump() << '\n';
}

std::string NullEngine::sampleJson() const
{
    std::uint64_t steps = 0;
    std::uint64_t items = 0;
    std::uint64_t active = 0;
    for (auto const& shard : mShards)
    {
        steps += shard->steps.load(std::memory_order_relaxed);
        items += shard->items.load(std::memory_order_relaxed);
        active += shard->activeCount.load(std::memory_order_relaxed);
    }
    nlohmann::json j{{"null",
        {{"steps", steps}, {"items", items}, {"active", active}, {"batches", mBatches.load()},
            {"submitted", mSubmitted.load()}, {"cancelled", mCancelled.load()}, {"dead", mDead.load()}}}};
    return j.dump();
}

std::string NullEngine::metaJson() const
{
    // The keys of the S-IN "sin" object of meta.json.
    nlohmann::json j{{"null",
        {{"step_ns", mConfig.stepNs}, {"threads", mConfig.threads}, {"tpm", mConfig.tokensPerItem},
            {"burn_ns", mConfig.burnNsPerStep}, {"cpus", mConfig.cpus}, {"origin_ns", mOriginNs},
            {"dead_after_items", mConfig.deadAfterItems}}}};
    return j.dump();
}

} // namespace tensorrt_llm::oehost::nulladapter
