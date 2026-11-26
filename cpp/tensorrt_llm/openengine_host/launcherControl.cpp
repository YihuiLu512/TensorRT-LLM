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

#include "tensorrt_llm/openengine_host/launcherControl.h"

#include "tensorrt_llm/openengine_host/capability.h"
#include "tensorrt_llm/openengine_host/hostLog.h"

#include "grpc/health/v1/health.pb.h"
#include "openengine/v1/lifecycle.pb.h"
#include "openengine/v1/model.pb.h"
#include "openengine/v1/server.pb.h"

#include <cstddef>
#include <ctime>
#include <future>
#include <memory>
#include <unistd.h>
#include <vector>

namespace tensorrt_llm::oehost
{

namespace
{

namespace hv1 = grpc::health::v1;
namespace oe = openengine::v1;

//! The launcher's declaration rewritten to what this host implements (capability profile v1). A reply that does not
//! parse is passed on unchanged, so the core reports it as it would any malformed reply.
template <typename Message>
std::string rewrittenToProfile(std::string_view reply, std::size_t (*rewrite)(Message&))
{
    Message info;
    if (!info.ParseFromArray(reply.data(), static_cast<int>(reply.size())))
    {
        return std::string(reply);
    }
    rewrite(info);
    return info.SerializeAsString();
}

constexpr std::chrono::milliseconds kCancelWait{2000};
constexpr int kExitLauncherGone = 5;
constexpr int kStatusUnknown = 2;
constexpr int kStatusUnavailable = 14;
constexpr char const* kHealthCheckMethod = "/grpc.health.v1.Health/Check";

std::int64_t unixNanos()
{
    timespec ts{};
    ::clock_gettime(CLOCK_REALTIME, &ts);
    return static_cast<std::int64_t>(ts.tv_sec) * 1'000'000'000LL + ts.tv_nsec;
}

std::int64_t nanos(std::chrono::milliseconds d)
{
    return static_cast<std::int64_t>(d.count()) * 1'000'000LL;
}

} // namespace

LauncherControl::LauncherControl(LauncherControlConfig config, oeh_host const* host)
    : mConfig(std::move(config))
    , mHost(host)
{
    if (!mConfig.currentParent)
    {
        mConfig.currentParent = [] { return ::getppid(); };
    }
    mState.launcherConfigured = !mConfig.launcherEndpoint.empty();
}

LauncherControl::~LauncherControl()
{
    shutdown();
}

void LauncherControl::setSink(oeh_sink const* sink)
{
    mSink = sink;
    reportHealth();
}

void LauncherControl::reportHealth()
{
    bool ok = true;
    {
        std::lock_guard<std::mutex> lock(mStateMutex);
        ok = !mState.launcherConfigured || mState.launcherServing;
    }
    // A sink of an older minor version ends before on_health / on_gone: those are absent (A-5).
    if (mSink != nullptr && mSink->struct_size >= offsetof(oeh_sink, on_health) + sizeof(mSink->on_health)
        && mSink->on_health != nullptr)
    {
        mSink->on_health(mSink->ctx, ok ? 1 : 0);
    }
}

bool LauncherControl::startCall(char const* method, std::string const& request, std::int64_t deadlineUnixNs,
    std::function<void(int, std::string_view, std::string_view)> done)
{
    {
        std::lock_guard<std::mutex> lock(mCallsMutex);
        if (mCallsClosed)
        {
            return false;
        }
        ++mPendingStarts;
    }

    // id and finished are read and written under mCallsMutex: the completion may run before callUnary returns.
    struct Slot
    {
        std::uint64_t id = 0;
        bool finished = false;
    };

    auto slot = std::make_shared<Slot>();
    auto const id = mHost.callUnary(mConfig.launcherEndpoint.c_str(), method, request, deadlineUnixNs,
        [this, slot, done = std::move(done)](int code, std::string_view reply, std::string_view error)
        {
            done(code, reply, error);
            {
                std::lock_guard<std::mutex> lock(mCallsMutex);
                slot->finished = true;
                if (slot->id != 0)
                {
                    mCalls.erase(slot->id);
                }
            }
            mCallsCv.notify_all();
        });
    bool cancelNow = false;
    {
        std::lock_guard<std::mutex> lock(mCallsMutex);
        --mPendingStarts;
        if (!slot->finished && id != 0)
        {
            slot->id = id;
            mCalls.insert(id);
            // shutdown() closed the set while this call was starting and has not seen it: cancel it here, so that
            // shutdown()'s wait ends with the call's completion instead of leaving it running.
            cancelNow = mCallsClosed;
        }
    }
    if (cancelNow)
    {
        mHost.cancelCall(id);
    }
    mCallsCv.notify_all();
    return true;
}

bool LauncherControl::control(
    std::string_view method, std::string_view request, std::int64_t deadlineUnixNs, oeh_call_done done, void* doneCtx)
{
    if (mConfig.launcherEndpoint.empty())
    {
        if (method == OEH_CONTROL_GET_LOAD || method == OEH_CONTROL_HEALTH)
        {
            return false; // the host answers from its own state
        }
        std::string const message = "no launcher endpoint is configured";
        done(doneCtx, kStatusUnavailable, oeh_bytes{}, oeh::bytesOf(message));
        return true;
    }
    auto deadline = unixNanos() + nanos(mConfig.forwardTimeout);
    if (deadlineUnixNs > 0 && deadlineUnixNs < deadline)
    {
        deadline = deadlineUnixNs;
    }
    bool const isHealth = method == OEH_CONTROL_HEALTH;
    bool const isServerInfo = method == OEH_CONTROL_GET_SERVER_INFO;
    bool const isModelInfo = method == OEH_CONTROL_GET_MODEL_INFO;
    std::string const full = "/openengine.v1.Control/" + std::string(method);
    bool const started = startCall(full.c_str(), std::string(request), deadline,
        [done, doneCtx, isHealth, isServerInfo, isModelInfo](int code, std::string_view reply, std::string_view error)
        {
            if (code == 0 && (isServerInfo || isModelInfo))
            {
                std::string const rewritten = isServerInfo
                    ? rewrittenToProfile<oe::ServerInfo>(reply, &rewriteServerInfo)
                    : rewrittenToProfile<oe::ModelInfo>(reply, &rewriteModelInfo);
                done(doneCtx, 0, oeh::bytesOf(rewritten), oeh::bytesOf(error));
                return;
            }
            if (!isHealth)
            {
                done(doneCtx, code, oeh::bytesOf(reply), oeh::bytesOf(error));
                return;
            }
            if (code != 0)
            {
                std::string const message = "launcher health check failed: " + std::string(error);
                done(doneCtx, code, oeh_bytes{}, oeh::bytesOf(message));
                return;
            }
            oe::HealthResponse launcher;
            if (launcher.ParseFromArray(reply.data(), static_cast<int>(reply.size())))
            {
                for (auto const& c : launcher.checks())
                {
                    if (c.name() == "model")
                    {
                        done(doneCtx, 0, oeh::bytesOf(reply), oeh_bytes{});
                        return;
                    }
                }
            }
            std::string const message = "the launcher reported no model check";
            done(doneCtx, kStatusUnknown, oeh_bytes{}, oeh::bytesOf(message));
        });
    if (!started)
    {
        std::string message = "trtllm-openengine-host is shutting down";
        if (isHealth)
        {
            message = "launcher health check failed: " + message;
        }
        done(doneCtx, kStatusUnavailable, oeh_bytes{}, oeh::bytesOf(message));
    }
    return true;
}

void LauncherControl::markGone(std::string const& reason, oeh::Pairs fields)
{
    {
        std::lock_guard<std::mutex> lock(mStateMutex);
        if (mState.gone)
        {
            return;
        }
        mState.gone = true;
        mState.goneReason = reason;
    }
    fields.emplace_back("reason", reason);
    LogFields logFields(fields.begin(), fields.end());
    logEvent(LogLevel::kError, "launcher_gone", logFields);
    if (mSink != nullptr && mSink->struct_size >= offsetof(oeh_sink, on_gone) + sizeof(mSink->on_gone)
        && mSink->on_gone != nullptr)
    {
        std::string const message = "the launcher is gone (" + reason + ")";
        mSink->on_gone(mSink->ctx, oeh::bytesOf(reason), oeh::bytesOf(message), kExitLauncherGone);
    }
}

void LauncherControl::tick()
{
    {
        std::lock_guard<std::mutex> lock(mStateMutex);
        if (mState.gone)
        {
            return;
        }
    }
    if (mConfig.parentPid != 0)
    {
        auto const parent = mConfig.currentParent();
        if (parent != mConfig.parentPid)
        {
            markGone(
                "parent_gone", {{"ppid", std::to_string(parent)}, {"expected", std::to_string(mConfig.parentPid)}});
            return;
        }
    }
    if (!mConfig.launcherEndpoint.empty())
    {
        hv1::HealthCheckRequest request;
        request.set_service("");

        struct Result
        {
            int code = 0;
            std::string reply;
            std::string error;
        };

        auto promise = std::make_shared<std::promise<Result>>();
        auto future = promise->get_future();
        bool const started
            = startCall(kHealthCheckMethod, request.SerializeAsString(), unixNanos() + nanos(mConfig.monitorTimeout),
                [promise](int code, std::string_view reply, std::string_view error) {
                    promise->set_value(Result{code, std::string(reply), std::string(error)});
                });
        if (!started)
        {
            return;
        }
        auto result = future.get();
        hv1::HealthCheckResponse response;
        if (result.code == 0 && !response.ParseFromString(result.reply))
        {
            result.code = 13; // INTERNAL, as a client stub reports an unparsable reply
            result.error = "the launcher's health reply could not be parsed";
        }
        bool const ok = result.code == 0;
        bool unreachable = false;
        int failuresNow = 0;
        {
            std::lock_guard<std::mutex> lock(mStateMutex);
            ++mState.checks;
            if (ok)
            {
                bool const serving = response.status() == hv1::HealthCheckResponse::SERVING;
                if (serving != mState.launcherServing || mState.consecutiveFailures > 0)
                {
                    logEvent(LogLevel::kInfo, "launcher_health",
                        {{"status", hv1::HealthCheckResponse::ServingStatus_Name(response.status())}});
                }
                mState.consecutiveFailures = 0;
                mState.launcherServing = serving;
            }
            else
            {
                ++mState.failures;
                failuresNow = ++mState.consecutiveFailures;
                mState.launcherServing = false;
                unreachable = mState.consecutiveFailures >= mConfig.monitorFailureLimit;
            }
        }
        if (!ok)
        {
            logEvent(LogLevel::kWarning, "launcher_health_failed",
                {{"code", std::to_string(result.code)}, {"error", result.error},
                    {"consecutive", std::to_string(failuresNow)}});
        }
        if (unreachable)
        {
            markGone("launcher_unreachable", {{"endpoint", mConfig.launcherEndpoint}});
            return;
        }
    }
    reportHealth();
}

void LauncherControl::monitorLoop()
{
    std::unique_lock<std::mutex> lock(mMonitorMutex);
    while (!mMonitorStop)
    {
        mMonitorCv.wait_for(lock, mConfig.monitorPeriod, [this] { return mMonitorStop; });
        if (mMonitorStop)
        {
            return;
        }
        lock.unlock();
        tick();
        lock.lock();
    }
}

void LauncherControl::start()
{
    if (mMonitorThread.joinable())
    {
        return;
    }
    tick();
    auto named = std::make_shared<std::promise<void>>();
    auto namedFuture = named->get_future();
    mMonitorThread = std::thread(
        [this, named]
        {
            mHost.registerThread("d1-ctl");
            named->set_value();
            monitorLoop();
        });
    namedFuture.wait();
}

void LauncherControl::shutdown()
{
    {
        std::lock_guard<std::mutex> lock(mMonitorMutex);
        if (mShutDown)
        {
            return;
        }
        mShutDown = true;
        mMonitorStop = true;
    }
    mMonitorCv.notify_all();
    std::vector<std::uint64_t> pending;
    {
        std::lock_guard<std::mutex> lock(mCallsMutex);
        mCallsClosed = true;
        pending.assign(mCalls.begin(), mCalls.end());
    }
    for (auto const id : pending)
    {
        mHost.cancelCall(id);
    }
    {
        std::unique_lock<std::mutex> lock(mCallsMutex);
        if (!mCallsCv.wait_for(lock, kCancelWait, [this] { return mCalls.empty() && mPendingStarts == 0; }))
        {
            logEvent(LogLevel::kWarning, "control_calls_left", {{"count", std::to_string(mCalls.size())}});
        }
    }
    if (mMonitorThread.joinable())
    {
        mMonitorThread.join();
    }
}

LauncherControl::State LauncherControl::state() const
{
    std::lock_guard<std::mutex> lock(mStateMutex);
    return mState;
}

nlohmann::json LauncherControl::describe() const
{
    auto const& c = mConfig;
    nlohmann::json rules = nlohmann::json::array();
    for (auto const& r : capabilityProfileV1())
    {
        rules.push_back({{"section", r.section}, {"key", r.key}, {"declare", r.declare}});
    }
    return {{"launcher_endpoint", c.launcherEndpoint}, {"monitor_period_ms", c.monitorPeriod.count()},
        {"monitor_timeout_ms", c.monitorTimeout.count()}, {"monitor_failure_limit", c.monitorFailureLimit},
        {"forward_timeout_ms", c.forwardTimeout.count()}, {"parent_pid", c.parentPid},
        {"profile", kCapabilityProfileName}, {"profile_rules", rules}};
}

} // namespace tensorrt_llm::oehost
