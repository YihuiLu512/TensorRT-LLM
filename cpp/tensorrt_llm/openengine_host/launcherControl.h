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

//! The TRT-LLM adapter's side of Control (D-05, D-17): forwards the engine-specific Control calls
//! (oeh_adapter.control) to the launcher's private port, rewriting the launcher's ServerInfo / ModelInfo to the
//! TRT-LLM adapter's capability profile v1 (capability.h) before they reach the core, and supervises the launcher
//! (thread d1-ctl): every monitorPeriod the launcher's grpc.health.v1 Check("") with monitorTimeout; after
//! monitorFailureLimit consecutive failures, or when the parent process changes, the launcher is gone
//! (oeh_sink.on_gone, exit status 5). The launcher's SERVING state is reported after every check (oeh_sink.on_health).
//! All calls go through the host's unary call service (oeh_host.call_unary), so this code does not link gRPC.

#include "tensorrt_llm/openengine_host/oehost_adapter.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <thread>

namespace tensorrt_llm::oehost
{

struct LauncherControlConfig
{
    std::string launcherEndpoint; //!< HOST:PORT of the launcher; empty: no launcher (tests).
    std::chrono::milliseconds monitorPeriod{1000};
    std::chrono::milliseconds monitorTimeout{2000};
    int monitorFailureLimit = 3;
    std::chrono::milliseconds forwardTimeout{30000}; //!< Upper bound for forwarded calls.
    pid_t parentPid = 0;                             //!< 0: the parent process is not watched.
    std::function<pid_t()> currentParent;            //!< Defaults to getppid (tests replace it).
};

class LauncherControl
{
public:
    //! host: call_unary for the launcher; sink: where health and loss are reported (may be set later).
    LauncherControl(LauncherControlConfig config, oeh_host const* host);
    LauncherControl(LauncherControl const&) = delete;
    LauncherControl& operator=(LauncherControl const&) = delete;
    ~LauncherControl();

    void setSink(oeh_sink const* sink);

    //! oeh_adapter.control: false when the call is not handled here (no launcher for GetLoad / Health).
    bool control(std::string_view method, std::string_view request, std::int64_t deadlineUnixNs, oeh_call_done done,
        void* doneCtx);

    //! Checks the launcher once (so the first status is known), then starts d1-ctl. Returns once it is named.
    void start();
    //! Stops d1-ctl and cancels forwarded calls. Idempotent.
    void shutdown();
    //! One supervision pass (d1-ctl runs it every monitorPeriod; public for tests).
    void tick();

    struct State
    {
        bool launcherConfigured = false;
        bool launcherServing = false; //!< Last check answered SERVING.
        int consecutiveFailures = 0;
        std::uint64_t checks = 0;
        std::uint64_t failures = 0;
        bool gone = false;
        std::string goneReason;
    };

    [[nodiscard]] State state() const;
    //! For meta.json: endpoint, supervision parameters, capability profile and its rules.
    [[nodiscard]] nlohmann::json describe() const;

private:
    void markGone(std::string const& reason, oeh::Pairs fields);
    void reportHealth();
    void monitorLoop();
    //! Starts a launcher call; false (done not called) once shut down.
    bool startCall(char const* method, std::string const& request, std::int64_t deadlineUnixNs,
        std::function<void(int, std::string_view, std::string_view)> done);

    LauncherControlConfig mConfig;
    oeh::Host mHost;
    oeh_sink const* mSink = nullptr;

    std::mutex mCallsMutex;
    std::condition_variable mCallsCv;
    std::set<std::uint64_t> mCalls;
    std::uint64_t mPendingStarts = 0; //!< Calls being started (their id is not known yet).
    bool mCallsClosed = false;

    mutable std::mutex mStateMutex;
    State mState;

    std::mutex mMonitorMutex;
    std::condition_variable mMonitorCv;
    bool mMonitorStop = false;
    bool mShutDown = false;
    std::thread mMonitorThread;
};

} // namespace tensorrt_llm::oehost
