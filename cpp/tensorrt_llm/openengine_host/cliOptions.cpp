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

#include "tensorrt_llm/openengine_host/cliOptions.h"

#include <charconv>
#include <limits>

namespace tensorrt_llm::oehost
{

namespace
{

std::uint64_t parseNumber(std::string const& name, std::string const& text, std::uint64_t maxValue)
{
    std::uint64_t v = 0;
    auto const [end, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
    if (text.empty() || ec != std::errc() || end != text.data() + text.size() || v > maxValue)
    {
        throw CliError(name + ": expected an integer in 0.." + std::to_string(maxValue) + ", got '" + text + "'");
    }
    return v;
}

} // namespace

CliOptions parseCli(std::vector<std::string> const& args)
{
    CliOptions o;
    for (std::size_t i = 0; i < args.size(); ++i)
    {
        std::string name = args[i];
        std::string value;
        bool hasValue = false;
        if (auto const eq = name.find('='); eq != std::string::npos)
        {
            value = name.substr(eq + 1);
            name = name.substr(0, eq);
            hasValue = true;
        }
        auto const takeValue = [&]() -> std::string
        {
            if (hasValue)
            {
                return value;
            }
            if (i + 1 >= args.size())
            {
                throw CliError(name + ": missing value");
            }
            return args[++i];
        };
        auto const noValue = [&]
        {
            if (hasValue)
            {
                throw CliError(name + " takes no value");
            }
        };
        if (name == "--listen")
        {
            o.listen = takeValue();
        }
        else if (name == "--launcher-endpoint")
        {
            o.launcherEndpoint = takeValue();
        }
        else if (name == "--template")
        {
            o.templatePath = takeValue();
        }
        else if (name == "--grpc-threads")
        {
            constexpr std::uint64_t kMaxThreads = 1024;
            o.grpcThreads = static_cast<int>(parseNumber(name, takeValue(), kMaxThreads));
            if (o.grpcThreads == 0)
            {
                throw CliError("--grpc-threads must be at least 1");
            }
        }
        else if (name == "--dispatch-threads")
        {
            constexpr std::uint64_t kMaxDispatchThreads = 64;
            o.dispatchThreads = static_cast<std::uint32_t>(parseNumber(name, takeValue(), kMaxDispatchThreads));
        }
        else if (name == "--max-inflight")
        {
            o.maxInflight
                = static_cast<std::uint32_t>(parseNumber(name, takeValue(), std::numeric_limits<std::uint32_t>::max()));
        }
        else if (name == "--coalesce-on-backlog")
        {
            noValue();
            o.coalesceOnBacklog = true;
        }
        else if (name == "--no-coalesce-on-backlog")
        {
            noValue();
            o.coalesceOnBacklog = false;
        }
        else if (name == "--coalesce-max-tokens")
        {
            o.coalesceMaxTokens = static_cast<std::size_t>(parseNumber(name, takeValue(), kMaxCoalesceMaxTokens));
            if (o.coalesceMaxTokens == 0)
            {
                throw CliError("--coalesce-max-tokens must be at least 1");
            }
        }
        else if (name == "--diag-out")
        {
            o.diagOut = takeValue();
        }
        else if (name == "--segtime")
        {
            noValue();
            o.segTime = true;
        }
        else if (name == "--log-level")
        {
            try
            {
                o.logLevel = parseLogLevel(takeValue());
            }
            catch (std::invalid_argument const& e)
            {
                throw CliError(std::string("--log-level: ") + e.what());
            }
        }
        else if (name == "--port")
        {
            constexpr std::uint64_t kMaxPort = 65535;
            o.listen = "0.0.0.0:" + std::to_string(parseNumber(name, takeValue(), kMaxPort));
        }
        else if (name == "--adapter")
        {
            o.adapterPath = takeValue();
        }
        else if (name == "--adapter-config")
        {
            o.adapterConfig = takeValue();
        }
        else if (name == "--ready-file")
        {
            o.readyFile = takeValue();
        }
        else if (name == "--stats-dump")
        {
            o.statsDump = takeValue();
        }
        else if (name == "--inject-file")
        {
            o.injectFile = takeValue();
        }
        else if (name == "--help" || name == "-h")
        {
            noValue();
            o.help = true;
        }
        else
        {
            throw CliError("unknown option '" + args[i] + "'");
        }
    }
    if (!o.help && o.listen.empty())
    {
        throw CliError("--listen HOST:PORT is required");
    }
    return o;
}

std::string cliUsage()
{
    return "usage: trtllm-openengine-host --listen HOST:PORT [--launcher-endpoint HOST:PORT] [--template PATH]\n"
           "         [--grpc-threads N (4)] [--dispatch-threads N (2; 0 = on d1-ipc-recv)]\n"
           "         [--max-inflight N (0 = unlimited)] [--coalesce-on-backlog (default) | --no-coalesce-on-backlog]\n"
           "         [--coalesce-max-tokens N (64)]\n"
           "         [--diag-out DIR] [--segtime] [--log-level error|warning|info|debug (info)]\n"
           "         [--adapter PATH (libtrtllm_oeh_adapter.so beside this binary)] [--adapter-config JSON|PATH]\n"
           "         [--port N (= --listen 0.0.0.0:N)] [--ready-file PATH] [--stats-dump PATH] [--inject-file PATH]\n"
           "Attach information is read from TLLM_EXECUTOR_ATTACH_INFO and TLLM_EXECUTOR_FRONTEND_ID; READY is\n"
           "written to the pipe in TLLM_FRONTEND_READY_FD.\n";
}

} // namespace tensorrt_llm::oehost
