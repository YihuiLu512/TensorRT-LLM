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

#include "tensorrt_llm/openengine_host/adapterShim.h"

#include "tensorrt_llm/openengine_host/diag.h"
#include "tensorrt_llm/openengine_host/oehost_adapter.hpp"

#include <atomic>
#include <stdexcept>

namespace tensorrt_llm::oehost
{

namespace
{

std::atomic<oeh_host const*> gHost{nullptr};
std::atomic<int> gLevel{static_cast<int>(LogLevel::kInfo)};

int oehLevel(LogLevel level) noexcept
{
    switch (level)
    {
    case LogLevel::kError: return OEH_LOG_ERROR;
    case LogLevel::kWarning: return OEH_LOG_WARNING;
    case LogLevel::kInfo: return OEH_LOG_INFO;
    case LogLevel::kDebug:
    default: return OEH_LOG_DEBUG;
    }
}

} // namespace

namespace adapter_shim
{

void install(oeh_host const* host, LogLevel level, bool inject) noexcept
{
    gHost.store(host);
    gLevel.store(static_cast<int>(level));
    detail::gInjectEnabled.store(inject, std::memory_order_release);
}

} // namespace adapter_shim

LogLevel parseLogLevel(std::string_view text)
{
    if (text == "error")
    {
        return LogLevel::kError;
    }
    if (text == "warning")
    {
        return LogLevel::kWarning;
    }
    if (text == "info")
    {
        return LogLevel::kInfo;
    }
    if (text == "debug")
    {
        return LogLevel::kDebug;
    }
    throw std::invalid_argument("log level must be error, warning, info or debug");
}

void setLogLevel(LogLevel level) noexcept
{
    gLevel.store(static_cast<int>(level));
}

void logEvent(LogLevel level, std::string_view event, LogFields const& fields)
{
    auto const* host = gHost.load();
    if (host == nullptr || host->log == nullptr || static_cast<int>(level) > gLevel.load(std::memory_order_relaxed))
    {
        return;
    }
    std::string encoded;
    for (auto const& [key, value] : fields)
    {
        oeh::appendPair(encoded, key, value);
    }
    host->log(host->ctx, oehLevel(level), oeh::bytesOf(event), oeh::bytesOf(encoded));
}

void setCurrentThreadName(std::string const& name)
{
    auto const* host = gHost.load();
    if (host != nullptr && host->register_thread != nullptr)
    {
        host->register_thread(host->ctx, name.c_str());
    }
}

void nameGrpcThreadOnce() {}

std::vector<std::pair<std::string, long>> threadRegistry()
{
    return {}; // the host's registry lists the adapter's threads (register_thread)
}

namespace detail
{

std::atomic<bool> gInjectEnabled{false};

void injectSlow(InjectSite site) noexcept
{
    auto const* host = gHost.load();
    if (host != nullptr && host->inject_point != nullptr)
    {
        host->inject_point(host->ctx, static_cast<int>(site));
    }
}

} // namespace detail

} // namespace tensorrt_llm::oehost
