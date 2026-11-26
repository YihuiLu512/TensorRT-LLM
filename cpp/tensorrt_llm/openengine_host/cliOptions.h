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

//! Command line of trtllm-openengine-host. Attach information is never taken from the command line; it comes
//! from TLLM_EXECUTOR_ATTACH_INFO (attach.h).

#include "tensorrt_llm/openengine_host/coalesce.h"
#include "tensorrt_llm/openengine_host/hostLog.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace tensorrt_llm::oehost
{

class CliError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

struct CliOptions
{
    std::string listen;                //!< --listen HOST:PORT, the external gRPC endpoint (port 0 picks a free port).
    std::string launcherEndpoint;      //!< --launcher-endpoint HOST:PORT, the launcher's private gRPC port.
    std::string templatePath;          //!< --template PATH, the request template bundle written by the launcher.
    int grpcThreads = 4;               //!< --grpc-threads N.
    std::uint32_t dispatchThreads = 2; //!< --dispatch-threads N; 0: d1-ipc-recv dispatches every response itself.
    std::uint32_t maxInflight = 0;     //!< --max-inflight N; 0 means unlimited.
    bool coalesceOnBacklog = true;     //!< --coalesce-on-backlog (default) / --no-coalesce-on-backlog.
    std::size_t coalesceMaxTokens = kDefaultCoalesceMaxTokens; //!< --coalesce-max-tokens N (1 .. 65536).
    std::string diagOut;                                       //!< --diag-out DIR.
    bool segTime = false;                //!< --segtime: segment timers on (also TLLM_D1_SEGTIME=1).
    LogLevel logLevel = LogLevel::kInfo; //!< --log-level error|warning|info|debug.
    bool help = false;                   //!< --help.
    std::string
        adapterPath;   //!< --adapter PATH: the engine adapter (default: libtrtllm_oeh_adapter.so beside the binary).
    std::string
        adapterConfig; //!< --adapter-config JSON|PATH: the adapter's configuration (inline JSON object or file).
    std::string readyFile;  //!< --ready-file PATH: written with the port once the host serves.
    std::string statsDump;  //!< --stats-dump PATH: final counters (JSON) written at exit.
    std::string injectFile; //!< --inject-file PATH: TLLM_D1_INJECT spec re-read every second (empty file: off).
};

//! Parses argv (both "--opt value" and "--opt=value"). Throws CliError on unknown options, missing values or
//! out-of-range numbers; --listen (or --port N, which listens on 0.0.0.0:N) is required unless --help is given.
[[nodiscard]] CliOptions parseCli(std::vector<std::string> const& args);

[[nodiscard]] std::string cliUsage();

} // namespace tensorrt_llm::oehost
