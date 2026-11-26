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

#include "tensorrt_llm/openengine_host/diag.h"

#include "tensorrt_llm/openengine_host/segTime.h"

#include "tensorrt_llm/executor/version.h"
#include "tensorrt_llm/openengine_host/coreRuntime.h"
#include "tensorrt_llm/openengine_host/hostLog.h"

#include <dirent.h>
#include <unistd.h>

#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <future>
#include <sstream>
#include <stdexcept>

namespace tensorrt_llm::oehost
{

namespace detail
{
std::atomic<bool> gInjectEnabled{false};
} // namespace detail

namespace
{

constexpr char const* kInjectEnv = "TLLM_D1_INJECT";
constexpr char const* kDiagSchema = "d1-diag/1";
constexpr char const* kJsonlFile = "diag.jsonl";
constexpr char const* kMetaFile = "meta.json";

std::array<std::atomic<std::uint64_t>, kInjectSiteCount> gBusyNs{};
std::array<std::atomic<bool>, kInjectSiteCount> gSleep{};
std::array<std::atomic<std::uint64_t>, kInjectSiteCount> gApplied{};

std::uint64_t threadCpuNow() noexcept
{
    timespec ts{};
    ::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<std::uint64_t>(ts.tv_sec) * 1'000'000'000ULL + static_cast<std::uint64_t>(ts.tv_nsec);
}

bool readSmallFile(std::string const& path, std::string& out)
{
    std::ifstream in(path);
    if (!in)
    {
        return false;
    }
    std::ostringstream os;
    os << in.rdbuf();
    out = os.str();
    return true;
}

//! Fields of /proc/<pid>/task/<tid>/stat; the comm field may contain spaces and parentheses.
bool parseStat(std::string const& text, ThreadCpu& t)
{
    auto const open = text.find('(');
    auto const close = text.rfind(')');
    if (open == std::string::npos || close == std::string::npos || close < open)
    {
        return false;
    }
    t.name = text.substr(open + 1, close - open - 1);
    std::istringstream rest(text.substr(close + 1));
    std::string token;
    // Field 3 (state) is the first token after ')'; utime and stime are fields 14 and 15.
    for (int field = 3; field <= 15 && rest >> token; ++field)
    {
        if (field == 14)
        {
            t.utimeTicks = std::strtoull(token.c_str(), nullptr, 10);
        }
        else if (field == 15)
        {
            t.stimeTicks = std::strtoull(token.c_str(), nullptr, 10);
            return true;
        }
    }
    return false;
}

std::uint64_t rssBytes()
{
    std::string statm;
    if (!readSmallFile("/proc/self/statm", statm))
    {
        return 0;
    }
    std::istringstream is(statm);
    std::uint64_t size = 0;
    std::uint64_t resident = 0;
    is >> size >> resident;
    return resident * static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
}

} // namespace

char const* injectSiteName(InjectSite site) noexcept
{
    switch (site)
    {
    case InjectSite::kHs: return "hs";
    case InjectSite::kHd: return "hd";
    case InjectSite::kHr: return "hr";
    case InjectSite::kSd: return "sd";
    case InjectSite::kRq: return "rq";
    case InjectSite::kEv: return "ev";
    case InjectSite::kGr: return "gr";
    }
    return "?";
}

void detail::injectSlow(InjectSite site) noexcept
{
    auto const index = static_cast<std::size_t>(site);
    auto const ns = gBusyNs[index].load(std::memory_order_relaxed);
    if (ns == 0)
    {
        return;
    }
    if (gSleep[index].load(std::memory_order_relaxed))
    {
        timespec ts{static_cast<time_t>(ns / 1'000'000'000ULL), static_cast<long>(ns % 1'000'000'000ULL)};
        while (::nanosleep(&ts, &ts) != 0)
        {
        }
    }
    else
    {
        busyThreadCpu(ns);
    }
    gApplied[index].fetch_add(1, std::memory_order_relaxed);
}

bool InjectConfig::any() const noexcept
{
    for (auto const ns : busyNs)
    {
        if (ns != 0)
        {
            return true;
        }
    }
    return false;
}

InjectConfig parseInjectSpec(std::string const& spec)
{
    InjectConfig config;
    std::istringstream entries(spec);
    std::string entry;
    while (std::getline(entries, entry, ','))
    {
        if (entry.empty())
        {
            continue;
        }
        auto const first = entry.find(':');
        auto const second = first == std::string::npos ? std::string::npos : entry.find(':', first + 1);
        if (second == std::string::npos)
        {
            throw std::invalid_argument(std::string(kInjectEnv) + ": '" + entry + "' is not <site>:<mode>:<ns>");
        }
        auto const site = entry.substr(0, first);
        auto const mode = entry.substr(first + 1, second - first - 1);
        auto const value = entry.substr(second + 1);
        std::size_t index = kInjectSiteCount;
        for (std::size_t i = 0; i < kInjectSiteCount; ++i)
        {
            if (site == injectSiteName(static_cast<InjectSite>(i)))
            {
                index = i;
            }
        }
        if (index == kInjectSiteCount)
        {
            throw std::invalid_argument(
                std::string(kInjectEnv) + ": unknown site '" + site + "' (hs, hd, hr, sd, rq, ev or gr)");
        }
        // hs, hd and hr spin (their positive controls count CPU); the other sites may also sleep.
        bool const sleepAllowed = index >= static_cast<std::size_t>(InjectSite::kSd);
        if (mode != "busy" && !(mode == "sleep" && sleepAllowed))
        {
            throw std::invalid_argument(std::string(kInjectEnv) + ": unknown mode '" + mode + "' for site '" + site
                + "' (busy" + (sleepAllowed ? " or sleep)" : ")"));
        }
        config.sleep[index] = mode == "sleep";
        char* end = nullptr;
        auto const ns = std::strtoull(value.c_str(), &end, 10);
        if (value.empty() || end == nullptr || *end != '\0' || value[0] == '-')
        {
            throw std::invalid_argument(std::string(kInjectEnv) + ": '" + value + "' is not a nanosecond count");
        }
        config.busyNs[index] = ns;
    }
    return config;
}

void configureInjection(InjectConfig const& config)
{
    for (std::size_t i = 0; i < kInjectSiteCount; ++i)
    {
        gBusyNs[i].store(config.busyNs[i], std::memory_order_relaxed);
        gSleep[i].store(config.sleep[i], std::memory_order_relaxed);
        gApplied[i].store(0, std::memory_order_relaxed);
    }
    detail::gInjectEnabled.store(config.any(), std::memory_order_release);
}

InjectConfig configureInjectionFromEnvironment()
{
    InjectConfig config;
    if (char const* v = std::getenv(kInjectEnv); v != nullptr && *v != '\0')
    {
        config = parseInjectSpec(v);
    }
    configureInjection(config);
    return config;
}

InjectConfig currentInjection()
{
    InjectConfig config;
    for (std::size_t i = 0; i < kInjectSiteCount; ++i)
    {
        config.busyNs[i] = gBusyNs[i].load(std::memory_order_relaxed);
        config.sleep[i] = gSleep[i].load(std::memory_order_relaxed);
    }
    return config;
}

std::string injectSpecText(InjectConfig const& config)
{
    std::string text;
    for (std::size_t i = 0; i < kInjectSiteCount; ++i)
    {
        if (config.busyNs[i] != 0)
        {
            text += (text.empty() ? "" : ",") + std::string(injectSiteName(static_cast<InjectSite>(i)))
                + (config.sleep[i] ? ":sleep:" : ":busy:") + std::to_string(config.busyNs[i]);
        }
    }
    return text;
}

std::uint64_t injectApplied(InjectSite site) noexcept
{
    return gApplied[static_cast<std::size_t>(site)].load(std::memory_order_relaxed);
}

void busyThreadCpu(std::uint64_t ns) noexcept
{
    auto const start = threadCpuNow();
    while (threadCpuNow() - start < ns)
    {
    }
}

std::vector<ThreadCpu> readThreadCpu()
{
    std::vector<ThreadCpu> threads;
    DIR* dir = ::opendir("/proc/self/task");
    if (dir == nullptr)
    {
        return threads;
    }
    while (dirent* e = ::readdir(dir))
    {
        if (e->d_name[0] < '0' || e->d_name[0] > '9')
        {
            continue;
        }
        std::string const base = std::string("/proc/self/task/") + e->d_name;
        ThreadCpu t;
        t.tid = std::strtol(e->d_name, nullptr, 10);
        std::string text;
        if (!readSmallFile(base + "/stat", text) || !parseStat(text, t))
        {
            continue; // the thread exited
        }
        if (readSmallFile(base + "/schedstat", text))
        {
            std::istringstream is(text);
            if (is >> t.cpuNs >> t.runDelayNs >> t.timeslices)
            {
                t.schedstat = true;
            }
        }
        threads.push_back(std::move(t));
    }
    ::closedir(dir);
    return threads;
}

std::uint64_t threadCpuNs(ThreadCpu const& t) noexcept
{
    if (t.schedstat)
    {
        return t.cpuNs;
    }
    static long const ticksPerSecond = ::sysconf(_SC_CLK_TCK);
    return (t.utimeTicks + t.stimeTicks) * (1'000'000'000ULL / static_cast<std::uint64_t>(ticksPerSecond));
}

nlohmann::json buildInfo()
{
    nlohmann::json sanitizers = nlohmann::json::array();
#if defined(__SANITIZE_ADDRESS__)
    sanitizers.push_back("address");
#endif
#if defined(__SANITIZE_THREAD__)
    sanitizers.push_back("thread");
#endif
#if defined(NDEBUG)
    bool const ndebug = true;
#else
    bool const ndebug = false;
#endif
#if defined(__OPTIMIZE__)
    bool const optimized = true;
#else
    bool const optimized = false;
#endif
    return {{"binary", "trtllm-openengine-host"}, {"trtllm_version", tensorrt_llm::executor::kTensorRtLlmVersion},
        {"compiler", __VERSION__}, {"cplusplus", __cplusplus}, {"ndebug", ndebug}, {"optimized", optimized},
        {"compiler_sanitizers", sanitizers}, {"clk_tck", ::sysconf(_SC_CLK_TCK)},
        {"page_size", ::sysconf(_SC_PAGESIZE)}};
}

namespace
{

//! [[lo, hi, count], ...] over GenerateCounters::tokensPerTokenMsg; hi is null for the open last bucket.
nlohmann::json tokensPerTokenMsgJson(GenerateCounters const& g)
{
    nlohmann::json out = nlohmann::json::array();
    auto const buckets = GenerateCounters::tokensPerTokenMsgBuckets();
    for (std::size_t i = 0; i < buckets.size(); ++i)
    {
        auto const [lo, hi] = buckets[i];
        out.push_back({lo, hi == 0 ? nlohmann::json(nullptr) : nlohmann::json(hi),
            g.tokensPerTokenMsg[i].load(std::memory_order_relaxed)});
    }
    return out;
}

} // namespace

nlohmann::json sampleCore(CoreRuntime const* runtime)
{
    auto n = [](std::atomic<std::uint64_t> const& a) { return a.load(std::memory_order_relaxed); };
    nlohmann::json j = nlohmann::json::object();
    if (runtime != nullptr)
    {
        auto const& g = runtime->getCounters();
        j["counters"] = {{"received", n(g.received)}, {"accepted", n(g.accepted)}, {"hr", n(g.hr)}, {"hf", n(g.hf)},
            {"hd", n(g.hd)}, {"hs", n(g.hs)}, {"rejected", n(g.rejected)}, {"submit_failed", n(g.submitFailed)},
            {"decode_errors", n(g.decodeErrors)}, {"unroutable", n(g.unroutable)},
            {"late_responses", n(g.lateResponses)}, {"stalls", n(g.stalls)}, {"completed", n(g.completed)},
            {"engine_errors", n(g.engineErrors)}, {"cancels_sent", n(g.cancelsSent)},
            {"cancels_refused", n(g.cancelsRefused)}, {"cancel_timeouts", n(g.cancelTimeouts)},
            {"max_queue_depth", n(g.maxQueueDepth)}, {"max_queue_messages", n(g.maxQueueMessages)},
            {"hs_token_msgs", n(g.hsTokenMsgs)}, {"hs_tokens", n(g.hsTokens)}, {"hs_events", n(g.hsEvents)},
            {"coalesced", n(g.coalesced)}, {"tokens_per_token_msg", tokensPerTokenMsgJson(g)},
            {"aborts",
                {{"client_cancel", n(g.abortsClientCancel)}, {"stall", n(g.abortsStall)},
                    {"queue_full", n(g.abortsQueueFull)}, {"engine_dead", n(g.abortsEngineDead)},
                    {"shutdown", n(g.abortsShutdown)}, {"control", n(g.abortsControl)},
                    {"host_error", n(g.abortsHostError)}}}};
        auto const q = runtime->queueStats();
        j["queues"] = {{"in_flight", runtime->getTable().size()}, {"live_streams", runtime->liveStreams()},
            {"active_request_ids", runtime->getTable().activeRequestIds()}, {"outbound_queued", q.queued},
            {"outbound_max_stream", q.maxQueued}, {"outbound_queued_events", q.queuedEvents}, {"writing", q.writing},
            {"dispatch_queued_frames", q.dispatchQueuedFrames}};
        j["engine_dead"] = runtime->isEngineDead();
        j["adapter"] = {{"on_events_calls", runtime->adapterEventCalls()}, {"events", runtime->adapterEvents()}};
    }
    else
    {
        // Generate is disabled (no --template): the keys stay, so every line has the same shape.
        j["counters"] = nullptr;
        j["queues"] = nlohmann::json::object();
        j["engine_dead"] = nullptr;
    }
    return j;
}

void mergeJson(nlohmann::json& dst, nlohmann::json const& src)
{
    if (!dst.is_object() || !src.is_object())
    {
        dst = src;
        return;
    }
    for (auto it = src.begin(); it != src.end(); ++it)
    {
        if (dst.contains(it.key()) && dst[it.key()].is_object() && it.value().is_object())
        {
            mergeJson(dst[it.key()], it.value());
        }
        else
        {
            dst[it.key()] = it.value();
        }
    }
}

DiagWriter::DiagWriter(std::string dir, Sampler sample, std::chrono::milliseconds period)
    : mDir(std::move(dir))
    , mSample(std::move(sample))
    , mPeriod(period)
    , mStart(std::chrono::steady_clock::now())
{
}

DiagWriter::~DiagWriter()
{
    stop();
}

std::string DiagWriter::jsonlPath() const
{
    return (std::filesystem::path(mDir) / kJsonlFile).string();
}

void DiagWriter::writeMeta(nlohmann::json const& meta) const
{
    std::filesystem::create_directories(mDir);
    auto const path = std::filesystem::path(mDir) / kMetaFile;
    std::ofstream out(path);
    out << meta.dump(1) << "\n";
    if (!out)
    {
        throw std::runtime_error("cannot write " + path.string());
    }
}

nlohmann::json DiagWriter::line(bool final)
{
    nlohmann::json j = mSample ? mSample() : nlohmann::json::object();
    auto const now = std::chrono::system_clock::now();
    j["schema"] = kDiagSchema;
    j["seq"] = mSeq++;
    j["final"] = final;
    j["ts_unix_ns"] = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
    j["uptime_s"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - mStart).count();
    j["rss_bytes"] = rssBytes();
    auto const config = currentInjection();
    nlohmann::json inject = nlohmann::json::object();
    for (std::size_t i = 0; i < kInjectSiteCount; ++i)
    {
        if (config.busyNs[i] == 0)
        {
            continue;
        }
        auto const site = static_cast<InjectSite>(i);
        std::uint64_t hits = 0;
        if (j.contains("counters") && j["counters"].contains(injectSiteName(site)))
        {
            hits = j["counters"][injectSiteName(site)].get<std::uint64_t>();
        }
        inject[injectSiteName(site)]
            = {{"mode", "busy"}, {"ns", config.busyNs[i]}, {"applied", injectApplied(site)}, {"hits", hits}};
    }
    j["inject"] = std::move(inject);
    if (segTimeEnabled())
    {
        j["segtime"] = segTimeReport();
    }
    nlohmann::json threads = nlohmann::json::array();
    for (auto const& t : readThreadCpu())
    {
        threads.push_back({{"tid", t.tid}, {"name", t.name}, {"utime_ticks", t.utimeTicks},
            {"stime_ticks", t.stimeTicks}, {"cpu_ns", t.schedstat ? nlohmann::json(t.cpuNs) : nlohmann::json()},
            {"run_delay_ns", t.schedstat ? nlohmann::json(t.runDelayNs) : nlohmann::json()},
            {"timeslices", t.schedstat ? nlohmann::json(t.timeslices) : nlohmann::json()}});
    }
    j["threads"] = std::move(threads);
    return j;
}

void DiagWriter::start()
{
    if (mThread.joinable())
    {
        return;
    }
    std::filesystem::create_directories(mDir);
    auto named = std::make_shared<std::promise<void>>();
    auto namedFuture = named->get_future();
    mThread = std::thread(
        [this, named]
        {
            setCurrentThreadName("d1-diag");
            named->set_value();
            loop();
        });
    namedFuture.wait();
}

void DiagWriter::stop()
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (mStopped)
        {
            return;
        }
        mStop = true;
    }
    mCv.notify_all();
    if (mThread.joinable())
    {
        mThread.join();
    }
    std::lock_guard<std::mutex> lock(mMutex);
    mStopped = true;
}

void DiagWriter::loop()
{
    std::ofstream out(jsonlPath(), std::ios::app);
    if (!out)
    {
        logEvent(LogLevel::kError, "diag_open_failed", {{"path", jsonlPath()}});
        return;
    }
    std::unique_lock<std::mutex> lock(mMutex);
    auto next = std::chrono::steady_clock::now();
    while (true)
    {
        bool const final = mStop;
        lock.unlock();
        out << line(final).dump() << "\n";
        out.flush();
        lock.lock();
        if (final)
        {
            return;
        }
        next += mPeriod;
        mCv.wait_until(lock, next, [this] { return mStop; });
    }
}

} // namespace tensorrt_llm::oehost
