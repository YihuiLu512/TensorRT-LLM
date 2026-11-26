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

#include "tensorrt_llm/openengine_host/hostLog.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <mutex>
#include <pthread.h>
#include <stdexcept>
#include <sys/syscall.h>
#include <unistd.h>

namespace tensorrt_llm::oehost
{

namespace
{

std::atomic<LogLevel> sLevel{LogLevel::kInfo};

std::mutex& logMutex()
{
    static std::mutex m;
    return m;
}

std::vector<std::pair<std::string, long>>& registry()
{
    static std::vector<std::pair<std::string, long>> r;
    return r;
}

char const* levelName(LogLevel level)
{
    switch (level)
    {
    case LogLevel::kError: return "ERROR";
    case LogLevel::kWarning: return "WARNING";
    case LogLevel::kInfo: return "INFO";
    case LogLevel::kDebug: return "DEBUG";
    }
    return "?";
}

void appendValue(std::string& line, std::string const& v)
{
    bool const plain = !v.empty() && v.find_first_of(" \t\n\"=\\") == std::string::npos;
    if (plain)
    {
        line += v;
        return;
    }
    line.push_back('"');
    for (char const c : v)
    {
        if (c == '"' || c == '\\')
        {
            line.push_back('\\');
            line.push_back(c);
        }
        else if (c == '\n')
        {
            line += "\\n";
        }
        else
        {
            line.push_back(c);
        }
    }
    line.push_back('"');
}

} // namespace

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
    sLevel.store(level);
}

void logEvent(LogLevel level, std::string_view event, LogFields const& fields)
{
    if (static_cast<int>(level) > static_cast<int>(sLevel.load()))
    {
        return;
    }
    auto const now = std::chrono::system_clock::now();
    auto const secs = std::chrono::system_clock::to_time_t(now);
    auto const micros
        = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count() % 1'000'000;
    std::tm tm{};
    gmtime_r(&secs, &tm);
    char stamp[40];
    std::snprintf(stamp, sizeof(stamp), "%04d-%02d-%02dT%02d:%02d:%02d.%06lldZ", tm.tm_year + 1900, tm.tm_mon + 1,
        tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec, static_cast<long long>(micros));
    std::string line = std::string(stamp) + " " + levelName(level) + " d1 event=" + std::string(event);
    for (auto const& [k, v] : fields)
    {
        line.push_back(' ');
        line.append(k);
        line.push_back('=');
        appendValue(line, v);
    }
    line.push_back('\n');
    std::lock_guard<std::mutex> lock(logMutex());
    std::fwrite(line.data(), 1, line.size(), stderr);
    std::fflush(stderr);
}

void setCurrentThreadName(std::string const& name)
{
    constexpr std::size_t kMaxThreadName = 15;
    std::string const shortName = name.substr(0, kMaxThreadName);
    pthread_setname_np(pthread_self(), shortName.c_str());
    auto const tid = static_cast<long>(::syscall(SYS_gettid));
    std::lock_guard<std::mutex> lock(logMutex());
    registry().emplace_back(shortName, tid);
}

void nameGrpcThreadOnce()
{
    thread_local bool named = false;
    if (named)
    {
        return;
    }
    named = true;
    static std::atomic<int> counter{0};
    setCurrentThreadName("d1-grpc-" + std::to_string(counter.fetch_add(1)));
}

std::vector<std::pair<std::string, long>> threadRegistry()
{
    std::lock_guard<std::mutex> lock(logMutex());
    return registry();
}

} // namespace tensorrt_llm::oehost
