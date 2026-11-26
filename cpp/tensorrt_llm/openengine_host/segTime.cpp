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

#include "tensorrt_llm/openengine_host/segTime.h"

#include <bit>
#include <cstdlib>
#include <string_view>

namespace tensorrt_llm::oehost
{

namespace detail
{
std::atomic<bool> gSegTimeEnabled{false};
} // namespace detail

namespace
{

std::array<detail::SegCell, kSegCount> gCells;
std::atomic<double> gOverheadNs{0.0};

constexpr int kCalibrationScopes = 200000;

void clearCells() noexcept
{
    for (auto& c : gCells)
    {
        c.count.store(0, std::memory_order_relaxed);
        c.totalNs.store(0, std::memory_order_relaxed);
        for (auto& b : c.hist)
        {
            b.store(0, std::memory_order_relaxed);
        }
    }
}

} // namespace

char const* segName(Seg seg) noexcept
{
    switch (seg)
    {
    case Seg::kPoll: return "poll";
    case Seg::kRecv: return "recv";
    case Seg::kHmac: return "hmac";
    case Seg::kPickle: return "pickle";
    case Seg::kOnBatch: return "on_batch";
    case Seg::kFrame: return "frame";
    case Seg::kDecode: return "decode";
    case Seg::kAllowScan: return "allow_scan";
    case Seg::kResultBytes: return "result_bytes";
    case Seg::kDispatch: return "dispatch";
    case Seg::kFind: return "find";
    case Seg::kLockWait: return "lock_wait";
    case Seg::kFormat: return "format";
    case Seg::kEnqueue: return "enqueue";
    case Seg::kPumpRecv: return "pump_recv";
    case Seg::kStartWriteRecv: return "start_write_recv";
    case Seg::kWriteDone: return "write_done";
    case Seg::kStartWriteGrpc: return "start_write_grpc";
    case Seg::kDispatchWait: return "dispatch_wait";
    case Seg::kCoalesce: return "coalesce";
    case Seg::kCalibrate: return "calibrate";
    case Seg::kCount: break;
    }
    return "?";
}

void detail::segAdd(Seg seg, std::uint64_t ns) noexcept
{
    auto& c = gCells[static_cast<std::size_t>(seg)];
    c.count.fetch_add(1, std::memory_order_relaxed);
    c.totalNs.fetch_add(ns, std::memory_order_relaxed);
    std::size_t const b = ns == 0 ? 0 : static_cast<std::size_t>(std::bit_width(ns) - 1);
    c.hist[b < kSegBuckets ? b : kSegBuckets - 1].fetch_add(1, std::memory_order_relaxed);
}

void configureSegTime(bool enabled)
{
    detail::gSegTimeEnabled.store(false);
    clearCells();
    gOverheadNs.store(0.0);
    if (!enabled)
    {
        return;
    }
    detail::gSegTimeEnabled.store(true);
    auto const t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kCalibrationScopes; ++i)
    {
        SegScope s(Seg::kCalibrate);
    }
    auto const ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
    gOverheadNs.store(ns / kCalibrationScopes);
}

bool configureSegTimeFromEnvironment(bool flag)
{
    char const* env = std::getenv("TLLM_D1_SEGTIME");
    bool const on = flag || (env != nullptr && std::string_view(env) != "" && std::string_view(env) != "0");
    configureSegTime(on);
    return on;
}

nlohmann::json segTimeReport()
{
    if (!segTimeEnabled())
    {
        return nullptr;
    }
    nlohmann::json segs = nlohmann::json::object();
    for (std::size_t i = 0; i < kSegCount; ++i)
    {
        auto const& c = gCells[i];
        auto const n = c.count.load(std::memory_order_relaxed);
        if (n == 0)
        {
            continue;
        }
        nlohmann::json hist = nlohmann::json::array();
        for (std::size_t b = 0; b < kSegBuckets; ++b)
        {
            auto const v = c.hist[b].load(std::memory_order_relaxed);
            if (v != 0)
            {
                hist.push_back({b, v});
            }
        }
        segs[segName(static_cast<Seg>(i))]
            = {{"n", n}, {"ns", c.totalNs.load(std::memory_order_relaxed)}, {"hist", std::move(hist)}};
    }
    return {{"overhead_ns_per_scope", gOverheadNs.load()}, {"segments", std::move(segs)}};
}

} // namespace tensorrt_llm::oehost
