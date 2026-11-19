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

//! trtllm-openengine-host: attaches to rank0 as multi-frontend frontend TLLM_EXECUTOR_FRONTEND_ID and serves
//! OpenEngine over gRPC. Startup: attach info -> libtensorrt_llm Result codec check -> ZeroMQ sockets -> external
//! port -> Health SERVING -> 'R' on TLLM_FRONTEND_READY_FD. Any failure before READY exits non-zero with the reason
//! on stderr; the launcher then fails the whole group.

#include "tensorrt_llm/openengine_host/attach.h"
#include "tensorrt_llm/openengine_host/cliOptions.h"
#include "tensorrt_llm/openengine_host/hostLog.h"
#include "tensorrt_llm/openengine_host/hostServices.h"
#include "tensorrt_llm/openengine_host/ipcChannel.h"
#include "tensorrt_llm/openengine_host/resultCodec.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <pthread.h>
#include <thread>
#include <unistd.h>

#if !defined(OEHOST_GIT_SHA)
#define OEHOST_GIT_SHA "unknown"
#endif
#if !defined(OEHOST_SANITIZE_INFO)
#define OEHOST_SANITIZE_INFO ""
#endif

namespace oeh = tensorrt_llm::oehost;
using oeh::LogLevel;
using oeh::logEvent;

namespace
{

constexpr int kExitUsage = 2;
constexpr int kExitAttach = 3;
constexpr int kExitStartup = 4;
constexpr std::chrono::milliseconds kShutdownGrace{5000};
constexpr std::chrono::seconds kCtlPeriod{1};

void requestShutdown()
{
    ::kill(::getpid(), SIGTERM);
}

void writeMeta(oeh::CliOptions const& o, oeh::AttachConfig const& a, int port)
{
    nlohmann::json threads = nlohmann::json::array();
    for (auto const& [name, tid] : oeh::threadRegistry())
    {
        threads.push_back({{"name", name}, {"tid", tid}});
    }
    nlohmann::json const meta = {{"binary", "trtllm-openengine-host"}, {"git_sha", OEHOST_GIT_SHA},
        {"sanitize", OEHOST_SANITIZE_INFO}, {"pid", ::getpid()}, {"frontend_id", a.frontendId}, {"listen", o.listen},
        {"port", port}, {"grpc_threads", o.grpcThreads}, {"max_inflight", o.maxInflight},
        {"coalesce_on_backlog", o.coalesceOnBacklog}, {"threads", threads}};
    std::filesystem::create_directories(o.diagOut);
    std::ofstream(std::filesystem::path(o.diagOut) / "meta.json") << meta.dump(1) << "\n";
}

} // namespace

int main(int argc, char** argv)
{
    auto const t0 = std::chrono::steady_clock::now();
    // Termination signals are handled synchronously by the main thread; block them before any thread starts so
    // every thread inherits the mask.
    sigset_t signals;
    sigemptyset(&signals);
    for (int const s : {SIGTERM, SIGINT, SIGHUP})
    {
        sigaddset(&signals, s);
    }
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);
    std::signal(SIGPIPE, SIG_IGN);
    oeh::setCurrentThreadName("d1-main");

    oeh::CliOptions opts;
    try
    {
        opts = oeh::parseCli(std::vector<std::string>(argv + 1, argv + argc));
    }
    catch (oeh::CliError const& e)
    {
        std::fprintf(stderr, "trtllm-openengine-host: %s\n%s", e.what(), oeh::cliUsage().c_str());
        return kExitUsage;
    }
    if (opts.help)
    {
        std::fputs(oeh::cliUsage().c_str(), stdout);
        return 0;
    }
    oeh::setLogLevel(opts.logLevel);

    int readyFd = -1;
    oeh::AttachConfig attach;
    try
    {
        readyFd = oeh::takeReadyFd();
        attach = oeh::attachConfigFromEnvironment();
    }
    catch (oeh::AttachError const& e)
    {
        logEvent(LogLevel::kError, "attach_config_invalid", {{"error", e.what()}});
        return kExitAttach;
    }
    pid_t const parent = ::getppid();
    logEvent(LogLevel::kInfo, "startup",
        {{"pid", std::to_string(::getpid())}, {"ppid", std::to_string(parent)}, {"git_sha", OEHOST_GIT_SHA},
            {"frontend_id", std::to_string(attach.frontendId)}, {"request_addr", attach.requestAddr},
            {"result_addr", attach.resultAddr()}, {"listen", opts.listen}, {"launcher_endpoint", opts.launcherEndpoint},
            {"template", opts.templatePath}, {"grpc_threads", std::to_string(opts.grpcThreads)},
            {"max_inflight", std::to_string(opts.maxInflight)},
            {"coalesce_on_backlog", opts.coalesceOnBacklog ? "true" : "false"}, {"diag_out", opts.diagOut}});

    std::atomic<bool> stopCtl{false};
    std::thread ctl;
    int exitCode = 0;
    try
    {
        if (!opts.templatePath.empty() && !std::filesystem::is_regular_file(opts.templatePath))
        {
            throw std::runtime_error("--template " + opts.templatePath + " is not a readable file");
        }
        auto const codecBytes = oeh::probeResultCodec();
        logEvent(LogLevel::kInfo, "result_codec_ok", {{"serialized_bytes", std::to_string(codecBytes)}});

        oeh::HostServices services;
        std::atomic<std::uint64_t> batches{0};
        oeh::IpcChannel ipc(
            attach,
            [&batches](tensorrt_llm::oehost::pkl::Document&& /*batch*/)
            {
                // Response handling (ResponseDecoder / StreamTable) is not wired in this skeleton.
                batches.fetch_add(1);
            },
            [&services]
            {
                services.setServing(false);
                requestShutdown();
            });
        ipc.start();
        logEvent(
            LogLevel::kInfo, "ipc_attached", {{"request_addr", attach.requestAddr}, {"lane", attach.resultAddr()}});
        int const port = services.start(opts.listen);
        logEvent(LogLevel::kInfo, "listening", {{"listen", opts.listen}, {"port", std::to_string(port)}});

        std::promise<void> ctlNamed;
        ctl = std::thread(
            [&stopCtl, &ctlNamed, parent]
            {
                oeh::setCurrentThreadName("d1-ctl");
                ctlNamed.set_value();
                while (!stopCtl.load())
                {
                    std::this_thread::sleep_for(kCtlPeriod);
                    if (::getppid() != parent)
                    {
                        logEvent(LogLevel::kError, "launcher_gone", {{"ppid", std::to_string(::getppid())}});
                        requestShutdown();
                        return;
                    }
                }
            });
        ctlNamed.get_future().wait(); // meta.json lists every host thread
        if (!opts.diagOut.empty())
        {
            writeMeta(opts, attach, port);
        }
        services.setServing(true);
        if (!oeh::signalReady(readyFd))
        {
            throw std::runtime_error("cannot write READY to TLLM_FRONTEND_READY_FD");
        }
        auto const startupMs
            = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        logEvent(LogLevel::kInfo, "ready", {{"port", std::to_string(port)}, {"startup_ms", std::to_string(startupMs)}});

        int sig = 0;
        while (sig <= 0)
        {
            timespec const timeout{1, 0};
            sig = sigtimedwait(&signals, nullptr, &timeout);
        }
        logEvent(LogLevel::kInfo, "shutdown_begin", {{"signal", std::to_string(sig)}});
        services.shutdown(kShutdownGrace);
        auto const& c = ipc.getCounters();
        ipc.stop();
        logEvent(LogLevel::kInfo, "ipc_counters",
            {{"submitted", std::to_string(c.requestsSubmitted.load())},
                {"refused", std::to_string(c.requestsRefused.load())}, {"sent", std::to_string(c.framesSent.load())},
                {"received", std::to_string(c.framesReceived.load())}, {"bad_hmac", std::to_string(c.badHmac.load())},
                {"decode_errors", std::to_string(c.decodeErrors.load())},
                {"sentinels", std::to_string(c.sentinels.load())}, {"batches", std::to_string(batches.load())}});
    }
    catch (std::exception const& e)
    {
        logEvent(LogLevel::kError, "startup_failed", {{"error", e.what()}});
        exitCode = kExitStartup;
    }
    stopCtl.store(true);
    if (ctl.joinable())
    {
        ctl.join();
    }
    logEvent(LogLevel::kInfo, "exit", {{"code", std::to_string(exitCode)}});
    return exitCode;
}
