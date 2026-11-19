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
//! OpenEngine over gRPC. Startup: attach info -> libtensorrt_llm Result codec check -> template bundle -> ZeroMQ
//! sockets -> external port -> Health SERVING -> 'R' on TLLM_FRONTEND_READY_FD. Any failure before READY exits
//! non-zero with the reason on stderr; the launcher then fails the whole group. Shutdown (SIGTERM, or the engine's
//! lane sentinel): Health NOT_SERVING, cancel every in-flight request and wait for its terminal event, stop the
//! server, close the sockets.

#include "tensorrt_llm/openengine_host/attach.h"
#include "tensorrt_llm/openengine_host/cliOptions.h"
#include "tensorrt_llm/openengine_host/formatter.h"
#include "tensorrt_llm/openengine_host/generateReactor.h"
#include "tensorrt_llm/openengine_host/hostLog.h"
#include "tensorrt_llm/openengine_host/hostServices.h"
#include "tensorrt_llm/openengine_host/ipcChannel.h"
#include "tensorrt_llm/openengine_host/requestBuilder.h"
#include "tensorrt_llm/openengine_host/responseDecoder.h"
#include "tensorrt_llm/openengine_host/resultCodec.h"

#include "openengine/v1/generation.pb.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <pthread.h>
#include <sstream>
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
constexpr std::chrono::milliseconds kDrainGrace{3000};
constexpr std::chrono::milliseconds kIpcFlushGrace{500};
constexpr std::chrono::milliseconds kServerGrace{1000};
constexpr std::chrono::seconds kCtlPeriod{1};
constexpr char const* kFieldsFile = "fields.json";

void requestShutdown()
{
    ::kill(::getpid(), SIGTERM);
}

std::string readFile(std::filesystem::path const& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("cannot read " + path.string());
    }
    std::ostringstream os;
    os << in.rdbuf();
    return os.str();
}

//! The Generate configuration; TLLM_D1_STALL_TIMEOUT_MS overrides the 30 s stall timeout (tests only).
oeh::GenerateConfig generateConfig(oeh::CliOptions const& o)
{
    oeh::GenerateConfig c;
    c.maxInflight = o.maxInflight;
    if (char const* v = std::getenv("TLLM_D1_STALL_TIMEOUT_MS"); v != nullptr && *v != '\0')
    {
        c.stallTimeout = std::chrono::milliseconds{std::stoll(v)};
        logEvent(LogLevel::kWarning, "stall_timeout_override", {{"ms", v}});
    }
    return c;
}

void logCounters(oeh::IpcCounters const& c, oeh::GenerateCounters const& g)
{
    auto n = [](std::atomic<std::uint64_t> const& a) { return std::to_string(a.load()); };
    logEvent(LogLevel::kInfo, "ipc_counters",
        {{"submitted", n(c.requestsSubmitted)}, {"refused", n(c.requestsRefused)}, {"sent", n(c.framesSent)},
            {"received", n(c.framesReceived)}, {"bad_hmac", n(c.badHmac)}, {"decode_errors", n(c.decodeErrors)},
            {"sentinels", n(c.sentinels)}, {"batches", n(g.hf)}});
    logEvent(LogLevel::kInfo, "generate_counters",
        {{"received", n(g.received)}, {"accepted", n(g.accepted)}, {"hr", n(g.hr)}, {"hf", n(g.hf)}, {"hd", n(g.hd)},
            {"hs", n(g.hs)}, {"rejected", n(g.rejected)}, {"completed", n(g.completed)},
            {"engine_errors", n(g.engineErrors)}, {"stalls", n(g.stalls)},
            {"aborts_client_cancel", n(g.abortsClientCancel)}, {"aborts_queue_full", n(g.abortsQueueFull)},
            {"aborts_engine_dead", n(g.abortsEngineDead)}, {"aborts_shutdown", n(g.abortsShutdown)},
            {"cancels_sent", n(g.cancelsSent)}, {"cancel_timeouts", n(g.cancelTimeouts)},
            {"late_responses", n(g.lateResponses)}, {"unroutable", n(g.unroutable)},
            {"decode_errors", n(g.decodeErrors)}, {"max_queue_depth", n(g.maxQueueDepth)}});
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
        auto const codecBytes = oeh::probeResultCodec();
        logEvent(LogLevel::kInfo, "result_codec_ok", {{"serialized_bytes", std::to_string(codecBytes)}});

        // Template bundle (written by the launcher): request template, response class allowlist, model constants.
        std::shared_ptr<oeh::RequestBuilder const> builder;
        oeh::ResponseAllowlist allowlist = oeh::ResponseAllowlist::defaults();
        oeh::FormatDefaults formatDefaults;
        if (!opts.templatePath.empty())
        {
            if (!std::filesystem::is_directory(opts.templatePath))
            {
                throw std::runtime_error("--template " + opts.templatePath + " is not a directory");
            }
            builder = oeh::RequestBuilder::load(opts.templatePath);
            auto const fields = readFile(std::filesystem::path(opts.templatePath) / kFieldsFile);
            allowlist = oeh::ResponseAllowlist::fromTemplateFields(fields);
            formatDefaults = oeh::FormatDefaults::fromTemplateFields(fields);
            logEvent(LogLevel::kInfo, "template_loaded",
                {{"path", opts.templatePath}, {"response_classes", std::to_string(allowlist.size())}});
        }
        else
        {
            logEvent(LogLevel::kWarning, "no_template", {{"generate", "UNIMPLEMENTED"}});
        }

        oeh::IpcChannel* ipcForSubmit = nullptr;
        oeh::RequestEncoder encoder;
        if (builder)
        {
            encoder.build = [builder](openengine::v1::GenerateRequest const& request, std::uint64_t clientId)
            {
                auto built = builder->build(request, clientId);
                return oeh::EngineRequest{std::move(built.status), std::move(built.frame)};
            };
            encoder.buildCancel = [builder](std::uint64_t clientId)
            {
                auto built = builder->buildCancel(clientId);
                if (!built.status.ok())
                {
                    throw std::runtime_error("CancellingRequest: " + built.status.error_message());
                }
                return std::move(built.frame);
            };
        }
        oeh::GenerateRuntime runtime(
            std::move(encoder), formatDefaults, oeh::ResponseDecoder(std::move(allowlist)),
            [&ipcForSubmit](std::string pickle)
            { return ipcForSubmit != nullptr && ipcForSubmit->submit(std::move(pickle)); },
            generateConfig(opts));
        oeh::HostServices services(builder ? &runtime : nullptr);
        oeh::IpcChannel ipc(
            attach, [&runtime](tensorrt_llm::oehost::pkl::Document&& batch) { runtime.onBatch(std::move(batch)); },
            [&services, &runtime]
            {
                services.setServing(false);
                runtime.onEngineDead();
                requestShutdown();
            });
        ipcForSubmit = &ipc;
        ipc.start();
        logEvent(
            LogLevel::kInfo, "ipc_attached", {{"request_addr", attach.requestAddr}, {"lane", attach.resultAddr()}});
        runtime.start();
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
        // D-06: stop taking streams, cancel what is in flight and let the terminal events reach the clients while
        // the lane is still open, then stop the server (remaining calls are cancelled) and close the sockets.
        services.setServing(false);
        runtime.beginDrain();
        bool const drained = runtime.waitDrained(oeh::SteadyClock::now() + kDrainGrace);
        auto const& c = ipc.getCounters();
        auto const flushDeadline = oeh::SteadyClock::now() + kIpcFlushGrace;
        while (c.framesSent.load() < c.requestsSubmitted.load() && oeh::SteadyClock::now() < flushDeadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds{5});
        }
        services.shutdown(kServerGrace);
        runtime.stop();
        ipc.stop();
        logEvent(LogLevel::kInfo, "drain_end",
            {{"drained", drained ? "true" : "false"}, {"left_in_flight", std::to_string(runtime.getTable().size())}});
        logCounters(c, runtime.getCounters());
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
