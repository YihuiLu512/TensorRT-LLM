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

//! trtllm-openengine-host: the engine host core. It serves OpenEngine over gRPC and drives one engine adapter
//! (oehost_adapter.h) loaded from a shared object: --adapter PATH, by default libtrtllm_oeh_adapter.so beside this
//! binary (the TRT-LLM adapter, which attaches to rank0 as multi-frontend frontend TLLM_EXECUTOR_FRONTEND_ID).
//! Startup: command line -> injection config -> load the adapter (adapter_loaded) -> adapter start (TRT-LLM: attach
//! info, result codec check, template bundle, ZeroMQ sockets, request validation against the launcher, launcher
//! supervision) -> external port -> self-report -> Health SERVING -> adapter on_serving (TRT-LLM: 'R' on
//! TLLM_FRONTEND_READY_FD) -> --ready-file. Any failure before READY exits non-zero with the reason in the log.
//! Shutdown (SIGTERM, the engine gone, or the engine side lost): Health NOT_SERVING, cancel every in-flight request
//! and wait for its terminal event, quiesce the adapter, stop the server, stop the adapter. The host never sends the
//! engine shutdown sentinel.

#include "tensorrt_llm/openengine_host/adapterLoader.h"
#include "tensorrt_llm/openengine_host/cliOptions.h"
#include "tensorrt_llm/openengine_host/coreControl.h"
#include "tensorrt_llm/openengine_host/coreRuntime.h"
#include "tensorrt_llm/openengine_host/diag.h"
#include "tensorrt_llm/openengine_host/hmacFrame.h"
#include "tensorrt_llm/openengine_host/hostLog.h"
#include "tensorrt_llm/openengine_host/hostServiceTable.h"
#include "tensorrt_llm/openengine_host/hostServices.h"
#include "tensorrt_llm/openengine_host/segTime.h"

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
#include <optional>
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
constexpr int kExitStartup = 4;
constexpr std::chrono::milliseconds kDrainGrace{3000};
constexpr std::chrono::milliseconds kServerGrace{1000};
constexpr char const* kDefaultAdapter = "libtrtllm_oeh_adapter.so";

std::string bytesText(oeh_bytes b)
{
    return b.data != nullptr ? std::string(reinterpret_cast<char const*>(b.data), b.len) : std::string();
}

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

char const* logLevelName(LogLevel level)
{
    switch (level)
    {
    case LogLevel::kError: return "error";
    case LogLevel::kWarning: return "warning";
    case LogLevel::kInfo: return "info";
    case LogLevel::kDebug:
    default: return "debug";
    }
}

//! The Generate configuration; TLLM_D1_STALL_TIMEOUT_MS overrides the 30 s stall timeout and
//! TLLM_D1_DEBUG_DROP_CANCELS=1 keeps cancellations from reaching the engine (tests only).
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

//! The adapter's configuration: what the host knows (TRT-LLM adapter keys from the original command line, log
//! level, injection, segment timing, startup log fields), overridden key by key by --adapter-config (inline JSON
//! object, or the path of a file holding one).
std::string adapterConfig(oeh::CliOptions const& o, bool inject, bool segtime, pid_t parent)
{
    nlohmann::json c = nlohmann::json::object();
    if (!o.templatePath.empty())
    {
        c["template"] = o.templatePath;
    }
    if (!o.launcherEndpoint.empty())
    {
        c["launcher_endpoint"] = o.launcherEndpoint;
    }
    c["parent_pid"] = parent;
    c["log_level"] = logLevelName(o.logLevel);
    c["inject"] = inject;
    c["segtime"] = segtime;
    c["git_sha"] = OEHOST_GIT_SHA;
    c["startup_fields"] = nlohmann::json::array({{"listen", o.listen}, {"launcher_endpoint", o.launcherEndpoint},
        {"template", o.templatePath}, {"grpc_threads", std::to_string(o.grpcThreads)},
        {"dispatch_threads", std::to_string(o.dispatchThreads)}, {"max_inflight", std::to_string(o.maxInflight)},
        {"coalesce_on_backlog", o.coalesceOnBacklog ? "true" : "false"},
        {"coalesce_max_tokens", std::to_string(o.coalesceMaxTokens)}, {"diag_out", o.diagOut}});
    if (!o.adapterConfig.empty())
    {
        auto const first = o.adapterConfig.find_first_not_of(" \t\r\n");
        auto const text
            = first != std::string::npos && o.adapterConfig[first] == '{' ? o.adapterConfig : readFile(o.adapterConfig);
        auto const user = nlohmann::json::parse(text);
        if (!user.is_object())
        {
            throw std::runtime_error("--adapter-config must be a JSON object");
        }
        c.update(user);
    }
    return c.dump();
}

//! The adapter's stats of kind (a JSON object); an empty object when it has none or they do not parse.
nlohmann::json adapterStats(oeh_adapter const* adapter, int kind)
{
    if (adapter == nullptr || adapter->stats == nullptr)
    {
        return nlohmann::json::object();
    }
    oeh_bytes json{};
    if (adapter->stats(adapter->self, kind, &json) != 0)
    {
        return nlohmann::json::object();
    }
    auto parsed = nlohmann::json::parse(
        std::string_view(reinterpret_cast<char const*>(json.data), json.data != nullptr ? json.len : 0), nullptr,
        false);
    if (adapter->release != nullptr)
    {
        adapter->release(adapter->self, json);
    }
    return parsed.is_object() ? parsed : nlohmann::json::object();
}

void logCounters(oeh::GenerateCounters const& g)
{
    auto n = [](std::atomic<std::uint64_t> const& a) { return std::to_string(a.load()); };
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

//! The self-report sample: the core's part, the health state, and the adapter's part (OEH_STATS_SAMPLE) merged in.
nlohmann::json sample(oeh::CoreRuntime const* generate, oeh::CoreControl const& control, oeh_adapter const* adapter)
{
    auto j = oeh::sampleCore(generate);
    j["health"] = {{"serving", control.state().serving}};
    oeh::mergeJson(j, adapterStats(adapter, OEH_STATS_SAMPLE));
    return j;
}

nlohmann::json metaJson(oeh::CliOptions const& o, int port, oeh::CoreControl const& control,
    oeh::InjectConfig const& inject, oeh::LoadedAdapter const& adapter, nlohmann::json const& adapterMeta)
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
                = {{"mode", inject.sleep[i] ? "sleep" : "busy"}, {"ns", inject.busyNs[i]}};
        }
    }
    auto build = oeh::buildInfo();
    build["git_sha"] = OEHOST_GIT_SHA;
    build["sanitize"] = OEHOST_SANITIZE_INFO;
    nlohmann::json meta = {{"schema", "d1-meta/1"}, {"binary", "trtllm-openengine-host"}, {"build", build},
        {"git_sha", OEHOST_GIT_SHA}, {"sanitize", OEHOST_SANITIZE_INFO}, {"pid", ::getpid()}, {"ppid", ::getppid()},
        {"listen", o.listen}, {"port", port}, {"launcher_endpoint", o.launcherEndpoint}, {"template", o.templatePath},
        {"grpc_threads", o.grpcThreads}, {"dispatch_threads", o.dispatchThreads}, {"max_inflight", o.maxInflight},
        {"coalesce_on_backlog", o.coalesceOnBacklog}, {"coalesce_max_tokens", o.coalesceMaxTokens},
        {"inject", injectJson}, {"segtime", oeh::segTimeEnabled()}, {"control", control.describe()},
        {"diag_jsonl", "diag.jsonl"}, {"threads", threads}, {"adapter", adapter.describe()}};
    auto extra = adapterMeta;
    extra.erase("generate_enabled");
    extra.erase("probe_token_id");
    extra.erase("probe_model");
    extra.erase("engine_dead_code");
    oeh::mergeJson(meta, extra);
    return meta;
}

//! --inject-file: re-reads the file (TLLM_D1_INJECT syntax; missing or empty: injection off) and installs it when its
//! text changed. A malformed spec is logged and the current injection stays.
void pollInjectFile(std::string const& path, std::string& lastText)
{
    std::string text;
    {
        std::ifstream in(path, std::ios::binary);
        if (in)
        {
            std::ostringstream os;
            os << in.rdbuf();
            text = os.str();
        }
    }
    auto const first = text.find_first_not_of(" \t\r\n");
    text
        = first == std::string::npos ? std::string() : text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
    if (text == lastText)
    {
        return;
    }
    lastText = text;
    try
    {
        auto const config = text.empty() ? oeh::InjectConfig{} : oeh::parseInjectSpec(text);
        oeh::configureInjection(config);
        logEvent(LogLevel::kWarning, "inject_switch", {{"file", path}, {"spec", oeh::injectSpecText(config)}});
    }
    catch (std::invalid_argument const& e)
    {
        logEvent(LogLevel::kError, "inject_file_invalid", {{"file", path}, {"error", e.what()}});
    }
}

//! --stats-dump: the final counters at exit (sample() plus k = hs_tokens / hs_token_msgs).
void writeStatsDump(std::string const& path, nlohmann::json stats)
{
    auto const& counters = stats["counters"];
    if (counters.is_object() && counters.value("hs_token_msgs", 0ULL) > 0)
    {
        stats["k"] = static_cast<double>(counters.value("hs_tokens", 0ULL))
            / static_cast<double>(counters.value("hs_token_msgs", 0ULL));
    }
    else
    {
        stats["k"] = nullptr;
    }
    std::ofstream out(path + ".tmp", std::ios::binary | std::ios::trunc);
    out << stats.dump(1) << "\n";
    out.close();
    std::error_code ec;
    std::filesystem::rename(path + ".tmp", path, ec);
    logEvent(ec ? LogLevel::kWarning : LogLevel::kInfo, "stats_dump",
        {{"path", path}, {"ok", (!ec && out) ? "true" : "false"}});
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
    pid_t const parent = ::getppid();

    std::atomic<bool> engineSideGone{false};
    std::atomic<int> goneExitCode{0};
    int exitCode = 0;
    // The host service table outlives the adapter; the adapter's table outlives everything that calls into it.
    oeh::HostServiceTable hostTable;
    oeh::LoadedAdapter adapter;

    struct AdapterRelease
    {
        oeh::LoadedAdapter& adapter;

        ~AdapterRelease()
        {
            oeh::releaseAdapter(adapter);
        }
    } adapterRelease{adapter};

    try
    {
        // Before any thread that reaches an injection point starts.
        auto const inject = oeh::configureInjectionFromEnvironment();
        bool const segtime = oeh::configureSegTimeFromEnvironment(opts.segTime);
        if (segtime)
        {
            logEvent(LogLevel::kWarning, "segtime_enabled", {});
        }
        if (inject.any())
        {
            logEvent(LogLevel::kWarning, "inject_enabled",
                {{"hs_ns", std::to_string(inject.busyNs[0])}, {"hd_ns", std::to_string(inject.busyNs[1])},
                    {"hr_ns", std::to_string(inject.busyNs[2])}, {"spec", oeh::injectSpecText(inject)}});
        }

        auto const adapterPath = opts.adapterPath.empty() ? oeh::besideExecutable(kDefaultAdapter) : opts.adapterPath;
        // With --inject-file the adapter forwards every injection point to the host, which decides per site.
        adapter = oeh::loadAdapter(adapterPath,
            adapterConfig(opts, inject.any() || !opts.injectFile.empty(), segtime, parent), hostTable.get());
        logEvent(LogLevel::kInfo, "adapter_loaded",
            {{"path", adapter.path}, {"sha256", adapter.sha256}, {"name", adapter.name}, {"version", adapter.version},
                {"abi_major", std::to_string(adapter.abiMajor)}, {"abi_minor", std::to_string(adapter.abiMinor)}});

        oeh::CoreRuntime runtime(adapter.table, generateConfig(opts));
        // Declared before adapterStop: the adapter's threads reach the control plane through the engine-side hooks,
        // so on every exit path the adapter stops before the control plane is destroyed.
        oeh::CoreControl control(oeh::CoreControlConfig{}, &runtime, oeh::adapterControl(adapter.table),
            [&engineSideGone](std::string const&)
            {
                engineSideGone.store(true);
                requestShutdown(); // NOT_SERVING is already published; the drain cancels what is in flight
            });

        // Stops the adapter (its threads call into the runtime and, through the hooks, the control plane) before
        // either goes, on every exit path.
        struct AdapterStop
        {
            oeh_adapter const* table;
            bool done = false;

            void operator()()
            {
                if (!done && table->stop != nullptr)
                {
                    table->stop(table->self);
                }
                done = true;
            }

            ~AdapterStop()
            {
                (*this)();
            }
        } adapterStop{adapter.table};

        oeh::EngineSideHooks hooks;
        hooks.engineDead = [&control]
        {
            control.onEngineDead();
            requestShutdown();
        };
        hooks.health = [&control](bool serving) { control.setEngineHealth(serving); };
        hooks.gone = [&control, &goneExitCode](std::string const& reason, std::string const& message, int code)
        {
            goneExitCode.store(code);
            control.markGone(reason, message);
        };
        runtime.setEngineSideHooks(std::move(hooks));

        oeh_bytes err{};
        int const started = adapter.table->start(adapter.table->self, runtime.sink(), &err);
        if (started != 0)
        {
            std::string const why = bytesText(err);
            if (started == kExitStartup)
            {
                logEvent(LogLevel::kError, "startup_failed", {{"error", why}});
            }
            else
            {
                logEvent(LogLevel::kError, "adapter_start_failed", {{"code", std::to_string(started)}, {"error", why}});
            }
            logEvent(LogLevel::kInfo, "exit", {{"code", std::to_string(started)}});
            return started;
        }
        auto const adapterMeta = adapterStats(adapter.table, OEH_STATS_META);
        bool const generateEnabled = adapterMeta.value("generate_enabled", true);
        runtime.setEngineDeadCode(adapterMeta.value("engine_dead_code", 13));
        control.setProbe(adapterMeta.value("probe_model", std::string()),
            adapterMeta.value("probe_token_id", static_cast<std::uint32_t>(1)));
        oeh::CoreRuntime* const generate = generateEnabled ? &runtime : nullptr;
        oeh::HostServices services(generate, control.service());
        control.bind(&services);

        // Stops the probe, the engine side's supervision and its pending control calls before the server goes, on
        // every exit path.
        struct ControlStop
        {
            oeh::CoreControl& control;
            oeh_adapter const* table;
            bool done = false;

            void operator()()
            {
                if (!done && table->quiesce != nullptr)
                {
                    table->quiesce(table->self);
                }
                done = true;
                control.shutdown();
            }

            ~ControlStop()
            {
                (*this)();
            }
        } controlStop{control, adapter.table};

        runtime.start();

        int const port = services.start(opts.listen);
        logEvent(LogLevel::kInfo, "listening", {{"listen", opts.listen}, {"port", std::to_string(port)}});

        std::unique_ptr<oeh::DiagWriter> diag;
        if (!opts.diagOut.empty())
        {
            auto const* table = adapter.table;
            diag = std::make_unique<oeh::DiagWriter>(
                opts.diagOut, [generate, &control, table] { return sample(generate, control, table); });
            diag->start(); // names d1-diag before meta.json lists the threads
            diag->writeMeta(metaJson(opts, port, control, inject, adapter, adapterMeta));
        }
        control.setReady(true);
        if (int const rc = adapter.table->on_serving(adapter.table->self, static_cast<std::uint32_t>(port), &err);
            rc != 0)
        {
            throw std::runtime_error(bytesText(err));
        }
        if (!opts.readyFile.empty())
        {
            std::ofstream ready(opts.readyFile + ".tmp", std::ios::trunc);
            ready << port << "\n";
            ready.close();
            std::filesystem::rename(opts.readyFile + ".tmp", opts.readyFile);
        }
        auto const startupMs
            = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        logEvent(LogLevel::kInfo, "ready", {{"port", std::to_string(port)}, {"startup_ms", std::to_string(startupMs)}});

        int sig = 0;
        std::string injectText = oeh::injectSpecText(inject);
        while (sig <= 0)
        {
            if (!opts.injectFile.empty())
            {
                pollInjectFile(opts.injectFile, injectText);
            }
            timespec const timeout{1, 0};
            sig = sigtimedwait(&signals, nullptr, &timeout);
        }
        logEvent(LogLevel::kInfo, "shutdown_begin",
            {{"signal", std::to_string(sig)}, {"launcher_gone", engineSideGone.load() ? "true" : "false"}});
        // D-06: stop taking streams, cancel what is in flight and let the terminal events reach the clients while
        // the engine side is still open, then quiesce the adapter, stop the server (remaining calls are cancelled)
        // and stop the adapter.
        control.setDraining();
        runtime.beginDrain();
        bool const drained = runtime.waitDrained(oeh::SteadyClock::now() + kDrainGrace);
        std::size_t const leftInFlight = runtime.getTable().size();
        if (!drained && !runtime.isEngineDead())
        {
            // The engine answered none of the remaining cancellations within the grace (it is gone or stuck): treat
            // it as dead so each stream left ends with an INTERNAL error event while the server still runs, instead
            // of the UNAVAILABLE that the server shutdown would give it.
            logEvent(LogLevel::kWarning, "drain_timeout", {{"left_in_flight", std::to_string(leftInFlight)}});
            runtime.onEngineDead();
            control.onEngineDead();
        }
        controlStop();
        services.shutdown(kServerGrace);
        runtime.stop();
        auto finalStats = sample(generate, control, adapter.table);
        adapterStop();
        if (diag)
        {
            diag->stop();
        }
        logEvent(LogLevel::kInfo, "drain_end",
            {{"drained", drained ? "true" : "false"}, {"left_in_flight", std::to_string(leftInFlight)}});
        logCounters(runtime.getCounters());
        if (!opts.statsDump.empty())
        {
            oeh::mergeJson(finalStats, adapterStats(adapter.table, OEH_STATS_SAMPLE));
            writeStatsDump(opts.statsDump, std::move(finalStats));
        }
        exitCode = engineSideGone.load() ? goneExitCode.load() : 0;
    }
    catch (oeh::AdapterLoadError const& e)
    {
        logEvent(LogLevel::kError, "startup_failed", {{"error", e.what()}});
        exitCode = kExitStartup;
    }
    catch (std::exception const& e)
    {
        logEvent(LogLevel::kError, "startup_failed", {{"error", e.what()}});
        exitCode = kExitStartup;
    }
    logEvent(LogLevel::kInfo, "exit", {{"code", std::to_string(exitCode)}});
    return exitCode;
}
