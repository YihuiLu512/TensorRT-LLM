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

//! Segment timers of trtllm-openengine-host (diagnostics, off by default). Enabled with --segtime or
//! TLLM_D1_SEGTIME=1; each SegScope then adds its wall-clock duration (steady_clock) to its segment: count, total ns
//! and a log2 histogram, all relaxed atomics. Disabled, a scope costs one relaxed load and a not-taken branch. The
//! self-report (--diag-out) carries the accumulated values as "segtime".

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace tensorrt_llm::oehost
{

//! Segments. kPoll .. kDecode: d1-ipc-recv, once per result frame. kAllowScan .. kStartWriteRecv: d1-ipc-recv, once
//! per response element / item (kDispatch .. kStartWriteRecv run on d1-dispatch-<k> when dispatch threads are on).
//! kWriteDone, kStartWriteGrpc: gRPC callback threads. kDispatchWait: d1-ipc-recv, per wait. kCoalesce: the thread
//! that dispatches, per folded event.
enum class Seg : std::size_t
{
    kPoll = 0,       //!< zmq::poll (includes the wait for a frame).
    kRecv,           //!< socket recv of one frame.
    kHmac,           //!< HMAC check of one frame.
    kPickle,         //!< pickle decode of one frame.
    kOnBatch,        //!< GenerateRuntime::onBatch of one frame (everything below).
    kFrame,          //!< recv + HMAC + pickle + onBatch: the busy time of one frame.
    kDecode,         //!< ResponseDecoder::decode of one frame.
    kAllowScan,      //!< findForeignGlobal over one element.
    kResultBytes,    //!< executor::Result bytes -> ResultFields (deserializeResult) of one element.
    kDispatch,       //!< dispatch() of one item.
    kFind,           //!< StreamTable::find of one item.
    kLockWait,       //!< acquiring StreamState::mutex in dispatch.
    kFormat,         //!< StreamFormatter::format of one item.
    kEnqueue,        //!< queueing the formatted messages of one item.
    kPumpRecv,       //!< pumpLocked called from dispatch (startWrite when the stream is idle).
    kStartWriteRecv, //!< StreamSink::startWrite from dispatch (d1-ipc-recv or d1-dispatch-<k>).
    kWriteDone,      //!< GenerateRuntime::onWriteDone.
    kStartWriteGrpc, //!< StreamSink::startWrite from onWriteDone.
    kDispatchWait,   //!< d1-ipc-recv waiting for room in a full dispatch queue.
    kCoalesce,       //!< folding one token event into the stream's queued tail message (only when it is folded).
    kCalibrate,      //!< Scopes timed by the overhead calibration only.
    kCount
};

inline constexpr std::size_t kSegCount = static_cast<std::size_t>(Seg::kCount);
inline constexpr std::size_t kSegBuckets = 40; //!< bucket b: [2^b, 2^(b+1)) ns; 0 also holds 0 ns.

[[nodiscard]] char const* segName(Seg seg) noexcept;

namespace detail
{
extern std::atomic<bool> gSegTimeEnabled;

struct SegCell
{
    std::atomic<std::uint64_t> count{0};
    std::atomic<std::uint64_t> totalNs{0};
    std::array<std::atomic<std::uint64_t>, kSegBuckets> hist{};
};

void segAdd(Seg seg, std::uint64_t ns) noexcept;
} // namespace detail

[[nodiscard]] inline bool segTimeEnabled() noexcept
{
    return detail::gSegTimeEnabled.load(std::memory_order_relaxed);
}

//! Times its own lifetime into seg when segment timing is on.
class SegScope
{
public:
    explicit SegScope(Seg seg) noexcept
        : mSeg(seg)
    {
        if (segTimeEnabled()) [[unlikely]]
        {
            mStart = std::chrono::steady_clock::now().time_since_epoch().count();
            mOn = true;
        }
    }

    SegScope(SegScope const&) = delete;
    SegScope& operator=(SegScope const&) = delete;

    ~SegScope()
    {
        stop();
    }

    //! Ends the scope early (idempotent).
    void stop() noexcept
    {
        if (mOn) [[unlikely]]
        {
            mOn = false;
            auto const end = std::chrono::steady_clock::now().time_since_epoch().count();
            detail::segAdd(mSeg, static_cast<std::uint64_t>(end - mStart));
        }
    }

private:
    Seg mSeg;
    bool mOn = false;
    std::chrono::steady_clock::rep mStart = 0;
};

//! Turns segment timing on or off and clears the accumulated values. On, it first measures the cost of one scope
//! (enter + leave, kCalibrate) and keeps it for segTimeReport().
void configureSegTime(bool enabled);

//! --segtime given, or TLLM_D1_SEGTIME set to anything but "" / "0": configureSegTime(true). Returns whether on.
bool configureSegTimeFromEnvironment(bool flag);

//! {"overhead_ns_per_scope": x, "segments": {name: {"n", "ns", "hist": [[bucket, count], ...]}}}; null when off.
[[nodiscard]] nlohmann::json segTimeReport();

} // namespace tensorrt_llm::oehost
