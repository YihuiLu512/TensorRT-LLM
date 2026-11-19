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

//! Diagnostics of trtllm-openengine-host (D-22): fault-injection points and the self-report files.
//!
//! Injection points: TLLM_D1_INJECT="<site>:busy:<ns>[,<site>:busy:<ns>...]" with site hs (before each gRPC write is
//! started), hd (after each response item is decoded, before it is dispatched) or hr (before each request is
//! encoded). "busy" spins on the calling thread's CPU clock until it has consumed <ns> of CPU. Without the variable
//! every site costs one relaxed atomic load and a not-taken branch.
//!
//! Self-report (--diag-out DIR): meta.json at startup, then diag.jsonl with one JSON object per second (schema
//! "d1-diag/1"): counters, queue depths, injection counts and per-thread CPU time from /proc/self/task.

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace tensorrt_llm::oehost
{

class ControlPlane;
class GenerateRuntime;
struct IpcCounters;

enum class InjectSite : std::size_t
{
    kHs = 0, //!< Before a GenerateResponse write is started.
    kHd = 1, //!< After a response item is decoded from the lane.
    kHr = 2, //!< Before a GenerationRequest is encoded.
};

inline constexpr std::size_t kInjectSiteCount = 3;

[[nodiscard]] char const* injectSiteName(InjectSite site) noexcept;

namespace detail
{
extern std::atomic<bool> gInjectEnabled;
void injectSlow(InjectSite site) noexcept;
} // namespace detail

//! The injection point at site: a no-op unless TLLM_D1_INJECT configured it.
inline void injectPoint(InjectSite site) noexcept
{
    if (detail::gInjectEnabled.load(std::memory_order_relaxed)) [[unlikely]]
    {
        detail::injectSlow(site);
    }
}

struct InjectConfig
{
    std::array<std::uint64_t, kInjectSiteCount> busyNs{}; //!< 0: site not injected.

    [[nodiscard]] bool any() const noexcept;
};

//! Parses a TLLM_D1_INJECT value; throws std::invalid_argument naming the bad entry.
[[nodiscard]] InjectConfig parseInjectSpec(std::string const& spec);

//! Installs config (an all-zero config disables injection) and resets the applied counts. Call before the threads
//! that reach the sites start, or while they are idle (tests).
void configureInjection(InjectConfig const& config);

//! Reads TLLM_D1_INJECT (unset or empty: injection off). Returns the installed config.
InjectConfig configureInjectionFromEnvironment();

[[nodiscard]] InjectConfig currentInjection();
[[nodiscard]] std::uint64_t injectApplied(InjectSite site) noexcept;

//! Busy-waits until the calling thread has consumed ns of CPU time (CLOCK_THREAD_CPUTIME_ID).
void busyThreadCpu(std::uint64_t ns) noexcept;

//! One thread of this process as /proc/self/task/<tid> reports it.
struct ThreadCpu
{
    long tid = 0;
    std::string name;             //!< comm (at most 15 bytes).
    std::uint64_t utimeTicks = 0; //!< stat field 14.
    std::uint64_t stimeTicks = 0; //!< stat field 15.
    std::uint64_t cpuNs = 0;      //!< schedstat field 1 (time on CPU); 0 when schedstat is unavailable.
    std::uint64_t runDelayNs = 0; //!< schedstat field 2 (time runnable but waiting for a CPU).
    std::uint64_t timeslices = 0; //!< schedstat field 3.
    bool schedstat = false;       //!< Whether the schedstat fields were read.
};

//! Every thread of the calling process. Threads that exit while being read are skipped.
[[nodiscard]] std::vector<ThreadCpu> readThreadCpu();

//! CPU nanoseconds of a thread: schedstat when available, else (utime + stime) ticks.
[[nodiscard]] std::uint64_t threadCpuNs(ThreadCpu const& t) noexcept;

//! Build information for meta.json: binary, version, git commit, compiler, build options.
[[nodiscard]] nlohmann::json buildInfo();

//! The host-specific part of a diag.jsonl line: "counters" (GenerateCounters, with hr / hd / hs that the injection
//! points count against; null without a Generate runtime), "ipc" (IpcCounters), "queues" and "health". Any argument
//! may be nullptr.
[[nodiscard]] nlohmann::json sampleHost(
    GenerateRuntime const* runtime, IpcCounters const* ipc, ControlPlane const* control);

//! Writes the per-second self-report. sample() is called on the d1-diag thread and returns the variable part of a
//! line; DiagWriter adds ts_unix_ns, uptime_s, seq, inject and threads.
class DiagWriter
{
public:
    using Sampler = std::function<nlohmann::json()>;

    DiagWriter(std::string dir, Sampler sample, std::chrono::milliseconds period = std::chrono::milliseconds{1000});
    DiagWriter(DiagWriter const&) = delete;
    DiagWriter& operator=(DiagWriter const&) = delete;
    ~DiagWriter();

    //! Writes dir/meta.json (creating dir). Throws std::runtime_error when it cannot be written.
    void writeMeta(nlohmann::json const& meta) const;

    //! Starts the d1-diag thread (first line right away). Returns once the thread is named.
    void start();
    //! Writes a last line with "final": true and stops the thread. Idempotent.
    void stop();

    //! One line as the thread writes it (also used by tests).
    [[nodiscard]] nlohmann::json line(bool final);

    [[nodiscard]] std::string jsonlPath() const;

private:
    void loop();

    std::string mDir;
    Sampler mSample;
    std::chrono::milliseconds mPeriod;
    std::chrono::steady_clock::time_point mStart;
    std::uint64_t mSeq = 0;
    std::mutex mMutex;
    std::condition_variable mCv;
    bool mStop = false;
    bool mStopped = false;
    std::thread mThread;
};

} // namespace tensorrt_llm::oehost
