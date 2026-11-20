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
//! OpenEngine over gRPC. Startup: attach info -> injection config -> libtensorrt_llm Result codec check -> template
//! bundle -> ZeroMQ sockets -> request validation against the launcher -> external port -> launcher supervision ->
//! self-report -> Health SERVING -> 'R' on TLLM_FRONTEND_READY_FD. Any failure before READY exits non-zero with the
//! reason on stderr; the launcher then fails the whole group. Shutdown (SIGTERM, the engine's lane sentinel, or the
//! launcher gone): Health NOT_SERVING, cancel every in-flight request and wait for its terminal event, stop the
//! server, close the sockets. The host never sends the engine shutdown sentinel.

#include "tensorrt_llm/openengine_host/attach.h"
#include "tensorrt_llm/openengine_host/cliOptions.h"
#include "tensorrt_llm/openengine_host/control.h"
#include "tensorrt_llm/openengine_host/diag.h"
#include "tensorrt_llm/openengine_host/formatter.h"
#include "tensorrt_llm/openengine_host/generateReactor.h"
#include "tensorrt_llm/openengine_host/hmacFrame.h"
#include "tensorrt_llm/openengine_host/hostLog.h"
#include "tensorrt_llm/openengine_host/hostServices.h"
#include "tensorrt_llm/openengine_host/ipcChannel.h"
#include "tensorrt_llm/openengine_host/requestBuilder.h"
#include "tensorrt_llm/openengine_host/responseDecoder.h"
#include "tensorrt_llm/openengine_host/resultCodec.h"
#include "tensorrt_llm/openengine_host/segTime.h"
#include "tensorrt_llm/openengine_host/startupValidation.h"

#include "openengine/v1/generation.pb.h"

#include <grpc/grpc.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <pthread.h>
#include <sstream>
#include <string_view>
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
constexpr int kExitLauncherGone = 5;
constexpr std::chrono::milliseconds kDrainGrace{3000};
constexpr std::chrono::milliseconds kIpcFlushGrace{500};
constexpr std::chrono::milliseconds kServerGrace{1000};
constexpr char const* kFieldsFile = "fields.json";
constexpr std::size_t kMaxFailuresLogged = 5;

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

//! The Generate configuration; TLLM_D1_STALL_TIMEOUT_MS overrides the 30 s stall timeout and
//! TLLM_D1_DEBUG_DROP_CANCELS=1 keeps cancellations from reaching rank0 (tests only).
oeh::GenerateConfig generateConfig(oeh::CliOptions const& o)
{
    oeh::GenerateConfig c;
    c.maxInflight = o.maxInflight;
    c.dispatchThreads = o.dispatchThreads;
    c.coalesce = o.coalesceOnBacklog;
    c.coalesceMaxTokens = o.coalesceMaxTokens;
    if (char const* v = std::getenv("TLLM_D1_STALL_TIMEOUT_MS"); v != nullptr && *v != '\0')
    {
        c.stallTimeout = std::chrono::milliseconds{std::stoll(v)};
        logEvent(LogLevel::kWarning, "stall_timeout_override", {{"ms", v}});
    }
    if (char const* v = std::getenv("TLLM_D1_DEBUG_DROP_CANCELS"); v != nullptr && std::string_view(v) == "1")
    {
        c.dropCancels = true;
        logEvent(LogLevel::kWarning, "debug_drop_cancels", {});
    }
    return c;
}

//! The request set of the startup validation: TLLM_D1_STARTUP_REQUESTS (a jsonl path, tests) or the built-in one.
std::string startupRequests()
{
    if (char const* v = std::getenv("TLLM_D1_STARTUP_REQUESTS"); v != nullptr && *v != '\0')
    {
        logEvent(LogLevel::kWarning, "startup_requests_override", {{"path", v}});
        return readFile(v);
    }
    return oeh::builtinStartupRequests();
}

oeh::FormatParams formatParams(oeh::DerivedParams const& d)
{
    oeh::FormatParams p;
    p.promptTokens = d.promptTokens;
    if (d.endId >= 0)
    {
        p.endId = d.endId;
    }
    p.stopTokenIds = d.stopTokenIds;
    p.includeStopInOutput = d.includeStopStrInOutput;
    return p;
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
            {"aborts_control", n(g.abortsControl)}, {"cancels_sent", n(g.cancelsSent)},
            {"cancel_timeouts", n(g.cancelTimeouts)}, {"late_responses", n(g.lateResponses)},
            {"unroutable", n(g.unroutable)}, {"decode_errors", n(g.decodeErrors)},
            {"max_queue_depth", n(g.maxQueueDepth)}, {"max_queue_messages", n(g.maxQueueMessages)},
            {"hs_token_msgs", n(g.hsTokenMsgs)}, {"hs_tokens", n(g.hsTokens)}, {"hs_events", n(g.hsEvents)},
            {"coalesced", n(g.coalesced)}});
}

nlohmann::json metaJson(oeh::CliOptions const& o, oeh::AttachConfig const& a, int port,
    oeh::ControlPlane const& control, oeh::InjectConfig const& inject, std::string const& templateModel)
{
    nlohmann::json threads = nlohmann::json::array();
    for (auto const& [name, tid] : oeh::threadRegistry())
    {
        threads.push_back({{"name", name}, {"tid", tid}});
    }
    nlohmann::json injectJson = nlohmann::json::object();
    for (std::size_t i = 0; i < oeh::kInjectSiteCount; ++i)
    {
        if (inject.busyNs[i] != 0)
        {
            injectJson[oeh::injectSiteName(static_cast<oeh::InjectSite>(i))]
                = {{"mode", "busy"}, {"ns", inject.busyNs[i]}};
        }
    }
    auto build = oeh::buildInfo();
    build["git_sha"] = OEHOST_GIT_SHA;
    build["sanitize"] = OEHOST_SANITIZE_INFO;
    return {{"schema", "d1-meta/1"}, {"binary", "trtllm-openengine-host"}, {"build", build},
        {"git_sha", OEHOST_GIT_SHA}, {"sanitize", OEHOST_SANITIZE_INFO}, {"pid", ::getpid()}, {"ppid", ::getppid()},
        {"frontend_id", a.frontendId}, {"listen", o.listen}, {"port", port}, {"launcher_endpoint", o.launcherEndpoint},
        {"template", o.templatePath}, {"template_model", templateModel}, {"grpc_threads", o.grpcThreads},
        {"dispatch_threads", o.dispatchThreads}, {"max_inflight", o.maxInflight},
        {"coalesce_on_backlog", o.coalesceOnBacklog}, {"coalesce_max_tokens", o.coalesceMaxTokens},
        {"inject", injectJson}, {"segtime", oeh::segTimeEnabled()}, {"control", control.describe()},
        {"profile", oeh::kCapabilityProfileName}, {"diag_jsonl", "diag.jsonl"}, {"threads", threads}};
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
    if (!oeh::HmacFrame::initCryptoWithoutExitCleanup())
    {
        logEvent(LogLevel::kError, "startup_failed", {{"error", "libcrypto initialization failed"}});
        return kExitStartup;
    }

    // Holds the gRPC library for all of main and releases it synchronously on every return path, after every gRPC
    // object of main is gone: gRPC's own threads are then joined before exit() runs, instead of being torn down by
    // an asynchronous shutdown while the process exits.
    struct GrpcLibrary
    {
        GrpcLibrary()
        {
            grpc_init();
        }

        ~GrpcLibrary()
        {
            grpc_shutdown_blocking();
        }

        GrpcLibrary(GrpcLibrary const&) = delete;
        GrpcLibrary& operator=(GrpcLibrary const&) = delete;
    } const grpcLibrary;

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
            {"dispatch_threads", std::to_string(opts.dispatchThreads)},
            {"max_inflight", std::to_string(opts.maxInflight)},
            {"coalesce_on_backlog", opts.coalesceOnBacklog ? "true" : "false"},
            {"coalesce_max_tokens", std::to_string(opts.coalesceMaxTokens)}, {"diag_out", opts.diagOut}});

    std::atomic<bool> launcherGone{false};
    int exitCode = 0;
    try
    {
        // Before any thread that reaches an injection point starts.
        auto const inject = oeh::configureInjectionFromEnvironment();
        if (oeh::configureSegTimeFromEnvironment(opts.segTime))
        {
            logEvent(LogLevel::kWarning, "segtime_enabled", {});
        }
        if (inject.any())
        {
            logEvent(LogLevel::kWarning, "inject_enabled",
                {{"hs_ns", std::to_string(inject.busyNs[0])}, {"hd_ns", std::to_string(inject.busyNs[1])},
                    {"hr_ns", std::to_string(inject.busyNs[2])}});
        }
        auto const codecBytes = oeh::probeResultCodec();
        logEvent(LogLevel::kInfo, "result_codec_ok", {{"serialized_bytes", std::to_string(codecBytes)}});

        // Template bundle (written by the launcher): request template, response class allowlist, model constants.
        std::shared_ptr<oeh::RequestBuilder const> builder;
        oeh::ResponseAllowlist allowlist = oeh::ResponseAllowlist::defaults();
        std::string templateModel;
        if (!opts.templatePath.empty())
        {
            if (!std::filesystem::is_directory(opts.templatePath))
            {
                throw std::runtime_error("--template " + opts.templatePath + " is not a directory");
            }
            builder = oeh::RequestBuilder::load(opts.templatePath);
            auto const fields = readFile(std::filesystem::path(opts.templatePath) / kFieldsFile);
            allowlist = oeh::ResponseAllowlist::fromTemplateFields(fields);
            auto const parsed = nlohmann::json::parse(fields);
            if (parsed.contains("template_request") && parsed["template_request"].contains("model"))
            {
                templateModel = parsed["template_request"]["model"].get<std::string>();
            }
            logEvent(LogLevel::kInfo, "template_loaded",
                {{"path", opts.templatePath}, {"response_classes", std::to_string(allowlist.size())},
                    {"model", templateModel}});
        }
        else
        {
            logEvent(LogLevel::kWarning, "no_template", {{"generate", "UNIMPLEMENTED"}});
        }

        oeh::IpcChannel* ipcForSubmit = nullptr;
        oeh::RequestEncoder encoder;
        if (builder)
        {
            encoder.build = [builder](openengine::v1::GenerateRequest const& request, std::uint64_t clientId,
                                oeh::RequestMetadata const& metadata)
            {
                auto built = builder->build(request, clientId, metadata);
                if (!built.status.ok())
                {
                    return oeh::EngineRequest{std::move(built.status), {}, {}};
                }
                return oeh::EngineRequest{std::move(built.status), std::move(built.frame), formatParams(built.derived)};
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
            std::move(encoder), oeh::ResponseDecoder(std::move(allowlist)),
            [&ipcForSubmit](std::string pickle)
            { return ipcForSubmit != nullptr && ipcForSubmit->submit(std::move(pickle)); },
            generateConfig(opts));
        oeh::GenerateRuntime* const generate = builder ? &runtime : nullptr;

        oeh::ControlConfig controlConfig;
        controlConfig.launcherEndpoint = opts.launcherEndpoint;
        controlConfig.probeModel = templateModel;
        controlConfig.parentPid = parent;
        oeh::ControlPlane control(controlConfig, generate,
            [&launcherGone](std::string const&)
            {
                launcherGone.store(true);
                requestShutdown(); // D-05: NOT_SERVING is already published; the drain cancels what is in flight
            });
        oeh::IpcChannel ipc(
            attach, [&runtime](oeh::pkl::Document&& batch) { runtime.onBatch(std::move(batch)); },
            [&runtime, &control]
            {
                runtime.onEngineDead();
                control.onEngineDead();
                requestShutdown();
            });
        oeh::HostServices services(generate, control.service());
        control.bind(&services);

        // Stops the probe and forwarded calls before the server goes, on every exit path.
        struct ControlStop
        {
            oeh::ControlPlane& plane;

            ~ControlStop()
            {
                plane.shutdown();
            }
        } controlStop{control};

        ipcForSubmit = &ipc;
        ipc.start();
        logEvent(
            LogLevel::kInfo, "ipc_attached", {{"request_addr", attach.requestAddr}, {"lane", attach.resultAddr()}});
        runtime.start();

        // D-04 step 4: the launcher must find this host's frames equal to the Python host's before READY.
        if (builder && !opts.launcherEndpoint.empty())
        {
            auto const tv = std::chrono::steady_clock::now();
            auto const result = oeh::validateWithLauncher(
                *builder, oeh::HmacFrame(attach.hmacKey), opts.launcherEndpoint, startupRequests());
            auto const ms
                = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - tv);
            logEvent(result.ok() ? LogLevel::kInfo : LogLevel::kError, "startup_validation",
                {{"total", std::to_string(result.total)}, {"equal", std::to_string(result.equal)},
                    {"both_rejected", std::to_string(result.bothRejected)},
                    {"failed", std::to_string(result.failures.size())}, {"ms", std::to_string(ms.count())}});
            if (!result.ok())
            {
                std::string reasons;
                for (std::size_t i = 0; i < result.failures.size() && i < kMaxFailuresLogged; ++i)
                {
                    logEvent(LogLevel::kError, "startup_validation_failure", {{"detail", result.failures[i]}});
                    reasons += (i == 0 ? "" : " | ") + result.failures[i];
                }
                throw std::runtime_error("startup validation against the launcher failed for "
                    + std::to_string(result.failures.size()) + " of " + std::to_string(result.total)
                    + " requests: " + (reasons.empty() ? "no request was validated" : reasons));
            }
        }
        else
        {
            logEvent(LogLevel::kWarning, "startup_validation_skipped",
                {{"reason", builder ? "no --launcher-endpoint" : "no --template"}});
        }

        int const port = services.start(opts.listen);
        logEvent(LogLevel::kInfo, "listening", {{"listen", opts.listen}, {"port", std::to_string(port)}});
        control.start(); // d1-ctl; the first launcher check has completed when this returns

        std::unique_ptr<oeh::DiagWriter> diag;
        if (!opts.diagOut.empty())
        {
            auto& ipcCounters = ipc.getCounters();
            diag = std::make_unique<oeh::DiagWriter>(opts.diagOut,
                [generate, &ipcCounters, &control] { return oeh::sampleHost(generate, &ipcCounters, &control); });
            diag->start(); // names d1-diag before meta.json lists the threads
            diag->writeMeta(metaJson(opts, attach, port, control, inject, templateModel));
        }
        control.setReady(true);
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
        logEvent(LogLevel::kInfo, "shutdown_begin",
            {{"signal", std::to_string(sig)}, {"launcher_gone", launcherGone.load() ? "true" : "false"}});
        // D-06: stop taking streams, cancel what is in flight and let the terminal events reach the clients while
        // the lane is still open, then stop the server (remaining calls are cancelled) and close the sockets.
        control.setDraining();
        runtime.beginDrain();
        bool const drained = runtime.waitDrained(oeh::SteadyClock::now() + kDrainGrace);
        std::size_t const leftInFlight = runtime.getTable().size();
        if (!drained && !runtime.isEngineDead())
        {
            // The engine answered none of the remaining cancellations within the grace (rank0 is gone or stuck):
            // treat it as dead so each stream left ends with an INTERNAL error event while the server still runs,
            // instead of the UNAVAILABLE that the server shutdown would give it.
            logEvent(LogLevel::kWarning, "drain_timeout", {{"left_in_flight", std::to_string(leftInFlight)}});
            runtime.onEngineDead();
            control.onEngineDead();
        }
        auto const& c = ipc.getCounters();
        auto const flushDeadline = oeh::SteadyClock::now() + kIpcFlushGrace;
        while (c.framesSent.load() < c.requestsSubmitted.load() && oeh::SteadyClock::now() < flushDeadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds{5});
        }
        control.shutdown();
        services.shutdown(kServerGrace);
        runtime.stop();
        ipc.stop();
        if (diag)
        {
            diag->stop();
        }
        logEvent(LogLevel::kInfo, "drain_end",
            {{"drained", drained ? "true" : "false"}, {"left_in_flight", std::to_string(leftInFlight)}});
        logCounters(c, runtime.getCounters());
        exitCode = launcherGone.load() ? kExitLauncherGone : 0;
    }
    catch (std::exception const& e)
    {
        logEvent(LogLevel::kError, "startup_failed", {{"error", e.what()}});
        exitCode = kExitStartup;
    }
    logEvent(LogLevel::kInfo, "exit", {{"code", std::to_string(exitCode)}});
    return exitCode;
}
