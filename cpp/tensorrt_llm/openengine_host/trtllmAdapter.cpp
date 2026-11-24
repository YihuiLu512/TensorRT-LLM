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

//! libtrtllm_oeh_adapter.so: the TRT-LLM engine adapter (oehost_adapter.h) of trtllm-openengine-host. It attaches
//! to rank0 as multi-frontend frontend TLLM_EXECUTOR_FRONTEND_ID (attach.h), turns requests into GenerationRequest
//! frames (requestBuilder.h, trtllmBridge.h), carries them over ZeroMQ (ipcChannel.h), turns rank0's results into
//! event batches, validates its frames against the launcher before the host listens (startupValidation.h), forwards
//! the engine-specific Control calls to the launcher and supervises it (launcherControl.h), and writes 'R' on
//! TLLM_FRONTEND_READY_FD once the host serves.
//!
//! Configuration (JSON object, every key optional): template (template bundle directory; none: Generate is
//! UNIMPLEMENTED), launcher_endpoint (HOST:PORT), parent_pid (watched by the supervision; 0: not watched),
//! log_level (error / warning / info / debug), inject (the host has injection points configured), segtime (segment
//! timing on), git_sha, startup_fields ([[key, value], ...] appended to the startup log line).

#include "tensorrt_llm/openengine_host/adapterShim.h"
#include "tensorrt_llm/openengine_host/attach.h"
#include "tensorrt_llm/openengine_host/capability.h"
#include "tensorrt_llm/openengine_host/diag.h"
#include "tensorrt_llm/openengine_host/formatter.h"
#include "tensorrt_llm/openengine_host/hmacFrame.h"
#include "tensorrt_llm/openengine_host/hostLog.h"
#include "tensorrt_llm/openengine_host/ipcChannel.h"
#include "tensorrt_llm/openengine_host/launcherControl.h"
#include "tensorrt_llm/openengine_host/oehost_adapter.hpp"
#include "tensorrt_llm/openengine_host/requestBuilder.h"
#include "tensorrt_llm/openengine_host/responseDecoder.h"
#include "tensorrt_llm/openengine_host/resultCodec.h"
#include "tensorrt_llm/openengine_host/segTime.h"
#include "tensorrt_llm/openengine_host/startupValidation.h"
#include "tensorrt_llm/openengine_host/trtllmBridge.h"
#include "tensorrt_llm/openengine_host/trtllmDiag.h"

#include "openengine/v1/generation.pb.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <unistd.h>

namespace tensorrt_llm::oehost
{

namespace
{

constexpr int kExitAttach = 3;
constexpr int kExitStartup = 4;
constexpr std::chrono::milliseconds kIpcFlushGrace{500};
constexpr char const* kFieldsFile = "fields.json";
constexpr std::size_t kMaxFailuresLogged = 5;
constexpr char const* kAdapterName = "trtllm-pickle-ipc";
constexpr char const* kAdapterVersion = "1.0";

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

//! The request set of the startup validation: TLLM_D1_STARTUP_REQUESTS (a jsonl path, tests) or the built-in one.
std::string startupRequests()
{
    if (char const* v = std::getenv("TLLM_D1_STARTUP_REQUESTS"); v != nullptr && *v != '\0')
    {
        logEvent(LogLevel::kWarning, "startup_requests_override", {{"path", v}});
        return readFile(v);
    }
    return builtinStartupRequests();
}

FormatParams formatParams(DerivedParams const& d)
{
    FormatParams p;
    p.promptTokens = d.promptTokens;
    if (d.endId >= 0)
    {
        p.endId = d.endId;
    }
    p.stopTokenIds = d.stopTokenIds;
    p.includeStopInOutput = d.includeStopStrInOutput;
    return p;
}

struct AdapterConfig
{
    std::string templatePath;
    std::string launcherEndpoint;
    pid_t parentPid = 0;
    LogLevel logLevel = LogLevel::kInfo;
    bool inject = false;
    bool segtime = false;
    std::string gitSha = "unknown";
    std::vector<std::pair<std::string, std::string>> startupFields;

    static AdapterConfig parse(std::string_view text)
    {
        AdapterConfig c;
        if (text.find_first_not_of(" \t\r\n") == std::string_view::npos)
        {
            return c;
        }
        auto const j = nlohmann::json::parse(text);
        if (!j.is_object())
        {
            throw std::invalid_argument("the adapter configuration must be a JSON object");
        }
        c.templatePath = j.value("template", std::string());
        c.launcherEndpoint = j.value("launcher_endpoint", std::string());
        c.parentPid = static_cast<pid_t>(j.value("parent_pid", 0));
        c.logLevel = parseLogLevel(j.value("log_level", std::string("info")));
        c.inject = j.value("inject", false);
        c.segtime = j.value("segtime", false);
        c.gitSha = j.value("git_sha", std::string("unknown"));
        if (j.contains("startup_fields"))
        {
            for (auto const& kv : j.at("startup_fields"))
            {
                c.startupFields.emplace_back(kv.at(0).get<std::string>(), kv.at(1).get<std::string>());
            }
        }
        return c;
    }
};

class TrtllmAdapter final : public oeh::Adapter
{
public:
    TrtllmAdapter(AdapterConfig config, oeh_host const* host)
        : Adapter(kAdapterName, kAdapterVersion, host)
        , mConfig(std::move(config))
        , mHostTable(host)
    {
    }

    ~TrtllmAdapter() override
    {
        stop();
    }

    std::optional<Failure> start(oeh_sink const& sink) override
    {
        mSink = &sink;
        try
        {
            mReadyFd = takeReadyFd();
            mAttach = attachConfigFromEnvironment();
        }
        catch (AttachError const& e)
        {
            logEvent(LogLevel::kError, "attach_config_invalid", {{"error", e.what()}});
            return Failure{kExitAttach, e.what()};
        }
        LogFields startup{{"pid", std::to_string(::getpid())}, {"ppid", std::to_string(::getppid())},
            {"git_sha", mConfig.gitSha}, {"frontend_id", std::to_string(mAttach.frontendId)},
            {"request_addr", mAttach.requestAddr}, {"result_addr", mAttach.resultAddr()}};
        for (auto const& [k, v] : mConfig.startupFields)
        {
            startup.emplace_back(k, v);
        }
        logEvent(LogLevel::kInfo, "startup", startup);
        try
        {
            startEngineSide(sink);
        }
        catch (std::exception const& e)
        {
            return Failure{kExitStartup, e.what()};
        }
        return std::nullopt;
    }

    std::optional<Failure> onServing(std::uint32_t /*port*/) override
    {
        if (!signalReady(mReadyFd))
        {
            return Failure{kExitStartup, "cannot write READY to TLLM_FRONTEND_READY_FD"};
        }
        return std::nullopt;
    }

    std::variant<Prepared, Failure> prepare(std::uint64_t handle, std::string_view request, oeh_bytes metadata) override
    {
        return mBridge->prepare(handle, request, metadata);
    }

    int submit(std::uint64_t handle, void* prepared) override
    {
        return mBridge->submit(handle, prepared);
    }

    void discard(void* prepared) override
    {
        mBridge->discard(prepared);
    }

    int cancel(std::uint64_t handle) override
    {
        return mBridge->cancel(handle);
    }

    bool control(std::string_view method, std::string_view request, std::int64_t deadlineUnixNs, oeh_call_done done,
        void* doneCtx) override
    {
        return mLauncher != nullptr && mLauncher->control(method, request, deadlineUnixNs, done, doneCtx);
    }

    std::optional<std::string> stats(int kind) override
    {
        nlohmann::json j = nlohmann::json::object();
        if (kind == OEH_STATS_SAMPLE)
        {
            if (mIpc)
            {
                j = sampleIpc(mIpc->getCounters());
            }
            if (mLauncher)
            {
                j.update(sampleLauncher(mLauncher->state()));
            }
            if (segTimeEnabled())
            {
                j["segtime"] = segTimeReport();
            }
            return j.dump();
        }
        if (kind == OEH_STATS_META)
        {
            j["generate_enabled"] = mBuilder != nullptr;
            j["frontend_id"] = mAttach.frontendId;
            j["launcher_endpoint"] = mConfig.launcherEndpoint;
            j["template"] = mConfig.templatePath;
            j["template_model"] = mTemplateModel;
            j["probe_model"] = mTemplateModel;
            j["probe_token_id"] = 1;
            j["profile"] = kCapabilityProfileName;
            if (mLauncher)
            {
                j["control"] = mLauncher->describe();
            }
            return j.dump();
        }
        return std::nullopt;
    }

    void quiesce() override
    {
        if (mIpc)
        {
            auto const& c = mIpc->getCounters();
            auto const flushDeadline = std::chrono::steady_clock::now() + kIpcFlushGrace;
            while (c.framesSent.load() < c.requestsSubmitted.load() && std::chrono::steady_clock::now() < flushDeadline)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds{5});
            }
        }
        if (mLauncher)
        {
            mLauncher->shutdown();
        }
    }

    void stop() override
    {
        std::lock_guard<std::mutex> lock(mStopMutex);
        if (mStopped)
        {
            return;
        }
        mStopped = true;
        if (mLauncher)
        {
            mLauncher->shutdown();
        }
        if (mIpc)
        {
            mIpc->stop();
            auto n = [](std::atomic<std::uint64_t> const& a) { return std::to_string(a.load()); };
            auto const& c = mIpc->getCounters();
            logEvent(LogLevel::kInfo, "ipc_counters",
                {{"submitted", n(c.requestsSubmitted)}, {"refused", n(c.requestsRefused)}, {"sent", n(c.framesSent)},
                    {"received", n(c.framesReceived)}, {"bad_hmac", n(c.badHmac)}, {"decode_errors", n(c.decodeErrors)},
                    {"sentinels", n(c.sentinels)},
                    {"batches", std::to_string(mBridge ? mBridge->framesDelivered() : 0)}});
        }
    }

private:
    void startEngineSide(oeh_sink const& sink);
    bool validate();

    AdapterConfig mConfig;
    oeh_host const* mHostTable;
    oeh_sink const* mSink = nullptr;
    int mReadyFd = -1;
    AttachConfig mAttach;
    std::shared_ptr<RequestBuilder const> mBuilder;
    std::string mTemplateModel;
    std::unique_ptr<TrtllmBridge> mBridge;
    std::unique_ptr<LauncherControl> mLauncher;
    std::unique_ptr<IpcChannel> mIpc;
    std::atomic<IpcChannel*> mIpcForSubmit{nullptr};
    std::mutex mStopMutex;
    bool mStopped = false;
};

void TrtllmAdapter::startEngineSide(oeh_sink const& sink)
{
    auto const codecBytes = probeResultCodec();
    logEvent(LogLevel::kInfo, "result_codec_ok", {{"serialized_bytes", std::to_string(codecBytes)}});

    // Template bundle (written by the launcher): request template, response class allowlist, model constants.
    ResponseAllowlist allowlist = ResponseAllowlist::defaults();
    if (!mConfig.templatePath.empty())
    {
        if (!std::filesystem::is_directory(mConfig.templatePath))
        {
            throw std::runtime_error("--template " + mConfig.templatePath + " is not a directory");
        }
        mBuilder = RequestBuilder::load(mConfig.templatePath);
        auto const fields = readFile(std::filesystem::path(mConfig.templatePath) / kFieldsFile);
        allowlist = ResponseAllowlist::fromTemplateFields(fields);
        auto const parsed = nlohmann::json::parse(fields);
        if (parsed.contains("template_request") && parsed["template_request"].contains("model"))
        {
            mTemplateModel = parsed["template_request"]["model"].get<std::string>();
        }
        logEvent(LogLevel::kInfo, "template_loaded",
            {{"path", mConfig.templatePath}, {"response_classes", std::to_string(allowlist.size())},
                {"model", mTemplateModel}});
    }
    else
    {
        logEvent(LogLevel::kWarning, "no_template", {{"generate", "UNIMPLEMENTED"}});
    }

    RequestEncoder encoder;
    if (mBuilder)
    {
        auto builder = mBuilder;
        encoder.build = [builder](openengine::v1::GenerateRequest const& request, std::uint64_t clientId,
                            RequestMetadata const& metadata)
        {
            auto built = builder->build(request, clientId, metadata);
            if (!built.status.ok())
            {
                return EngineRequest{std::move(built.status), {}, {}};
            }
            return EngineRequest{std::move(built.status), std::move(built.frame), formatParams(built.derived)};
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
    mBridge = std::make_unique<TrtllmBridge>(
        std::move(encoder), ResponseDecoder(std::move(allowlist)),
        [this](std::string pickle)
        {
            auto* ipc = mIpcForSubmit.load(std::memory_order_acquire);
            return ipc != nullptr && ipc->submit(std::move(pickle));
        },
        0);
    mBridge->setSink(&sink);

    LauncherControlConfig launcher;
    launcher.launcherEndpoint = mConfig.launcherEndpoint;
    launcher.parentPid = mConfig.parentPid;
    mLauncher = std::make_unique<LauncherControl>(launcher, mHostTable);
    mLauncher->setSink(&sink);

    auto* bridge = mBridge.get();
    auto const* sinkPtr = &sink;
    mIpc = std::make_unique<IpcChannel>(
        mAttach, [bridge](pkl::Document&& batch) { bridge->onBatch(std::move(batch)); },
        [sinkPtr]
        {
            if (sinkPtr->on_engine_dead != nullptr)
            {
                sinkPtr->on_engine_dead(sinkPtr->ctx, oeh::bytesOf("engine_shutdown_sentinel"));
            }
        });
    mIpcForSubmit.store(mIpc.get(), std::memory_order_release);
    mIpc->start();
    logEvent(LogLevel::kInfo, "ipc_attached", {{"request_addr", mAttach.requestAddr}, {"lane", mAttach.resultAddr()}});

    // D-04 step 4: the launcher must find this host's frames equal to the Python host's before READY.
    if (mBuilder && !mConfig.launcherEndpoint.empty())
    {
        if (!validate())
        {
            return; // unreachable: validate throws
        }
    }
    else
    {
        logEvent(LogLevel::kWarning, "startup_validation_skipped",
            {{"reason", mBuilder ? "no --launcher-endpoint" : "no --template"}});
    }
    mLauncher->start(); // d1-ctl; the first launcher check has completed when this returns
}

bool TrtllmAdapter::validate()
{
    auto const& hostRef = host();
    std::string const endpoint = mConfig.launcherEndpoint;
    ValidateCall call = [&hostRef, endpoint](std::string const& request, std::int64_t deadlineUnixNs,
                            std::string& reply, std::string& error) -> int
    {
        struct Result
        {
            int code = 0;
            std::string reply;
            std::string error;
        };
        auto promise = std::make_shared<std::promise<Result>>();
        auto future = promise->get_future();
        hostRef.callUnary(endpoint.c_str(), kValidateRequestBytesMethod, request, deadlineUnixNs,
            [promise](int code, std::string_view r, std::string_view e) {
                promise->set_value(Result{code, std::string(r), std::string(e)});
            });
        auto result = future.get();
        reply = std::move(result.reply);
        error = std::move(result.error);
        return result.code;
    };
    auto const tv = std::chrono::steady_clock::now();
    auto const result = validateWithLauncher(*mBuilder, HmacFrame(mAttach.hmacKey), call, startupRequests());
    auto const ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - tv);
    logEvent(result.ok() ? LogLevel::kInfo : LogLevel::kError, "startup_validation",
        {{"total", std::to_string(result.total)}, {"equal", std::to_string(result.equal)},
            {"both_rejected", std::to_string(result.bothRejected)}, {"failed", std::to_string(result.failures.size())},
            {"ms", std::to_string(ms.count())}});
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
    return true;
}

} // namespace

} // namespace tensorrt_llm::oehost

extern "C" OEH_ADAPTER_EXPORT oeh_adapter const* oeh_adapter_create(
    std::uint32_t abiMajor, oeh_bytes config, oeh_host const* host, oeh_bytes* err)
{
    namespace o = tensorrt_llm::oehost;
    static std::string error;
    auto fail = [err](std::string message)
    {
        error = std::move(message);
        if (err != nullptr)
        {
            *err = oeh::bytesOf(error);
        }
        return static_cast<oeh_adapter const*>(nullptr);
    };
    if (abiMajor != OEH_ABI_MAJOR)
    {
        return fail("libtrtllm_oeh_adapter implements ABI " + std::to_string(OEH_ABI_MAJOR) + ", the host asked for "
            + std::to_string(abiMajor));
    }
    if (host == nullptr || host->struct_size < sizeof(oeh_host))
    {
        return fail("the host service table is missing or too small");
    }
    try
    {
        auto cfg = o::AdapterConfig::parse(oeh::viewOf(config));
        o::adapter_shim::install(host, cfg.logLevel, cfg.inject);
        o::configureSegTime(cfg.segtime);
        auto* adapter = new o::TrtllmAdapter(std::move(cfg), host);
        return adapter->table();
    }
    catch (std::exception const& e)
    {
        return fail(std::string("invalid adapter configuration: ") + e.what());
    }
}
