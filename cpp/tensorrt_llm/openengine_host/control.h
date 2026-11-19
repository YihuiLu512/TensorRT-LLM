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

//! Control plane of trtllm-openengine-host (D-05, D-17).
//!
//! openengine.v1.Control:
//!   - Health, Abort and the grpc.health.v1 statuses are answered here. Serving means: the launcher answered its last
//!     health check with SERVING, the engine lane has not been shut down, the host is ready and not draining.
//!     Health.inference_probe sends a one-token Generate through this host's own data plane.
//!   - GetLoad combines this host's in-flight count and Generate counters with the launcher's KV occupancy fields
//!     (cached for loadCacheTtl, as the Python host caches its snapshot).
//!   - GetServerInfo / GetModelInfo / GetKvEventSources are forwarded to the launcher's private port; the capability
//!     declarations of the first two are rewritten to profile v1 (capabilityProfileV1()).
//!   - LoRA methods and SubscribeKvEvents answer UNIMPLEMENTED with the Python host's messages.
//! Supervision (thread d1-ctl): every monitorPeriod the launcher's grpc.health.v1 Check("") with monitorTimeout; after
//! monitorFailureLimit consecutive failures, or when the parent process changes, the host reports NOT_SERVING and
//! calls the gone handler (which shuts the host down).

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <sys/types.h>
#include <vector>

namespace grpc
{
class Service;
} // namespace grpc

namespace openengine::v1
{
class ModelInfo;
class ServerInfo;
} // namespace openengine::v1

namespace tensorrt_llm::oehost
{

class GenerateRuntime;
class HostServices;

inline constexpr char const* kCapabilityProfileName = "v1";
//! Request-id prefix of the Health inference probe (the Python host's prefix).
inline constexpr char const* kHealthProbePrefix = "__openengine_health_probe__";

//! One entry of profile v1 (W1 profile.json). declare holds the profile's value: false, true, "passthrough",
//! "absent", "unset", [] , {"supported": false, ...}, a number, or "local" for this host's own counters.
struct CapabilityRule
{
    std::string section; //!< model_info_extra, model_info_fields, generation_capabilities, server_info_extra,
                         //!< server_info_fields or load_info_attributes.
    std::string key;     //!< Struct key or proto field name(s) as written in profile.json.
    nlohmann::json declare;
};

[[nodiscard]] std::vector<CapabilityRule> const& capabilityProfileV1();

//! Rewrites a launcher ModelInfo / ServerInfo to what this host implements: the intersection of profile v1 and the
//! launcher's declaration. Struct keys that profile v1 does not list are removed; returns how many were removed.
std::size_t rewriteModelInfo(openengine::v1::ModelInfo& info);
std::size_t rewriteServerInfo(openengine::v1::ServerInfo& info);

struct ControlConfig
{
    std::string launcherEndpoint; //!< HOST:PORT of the launcher; empty: no launcher (tests).
    std::chrono::milliseconds monitorPeriod{1000};
    std::chrono::milliseconds monitorTimeout{2000};
    int monitorFailureLimit = 3;
    std::chrono::milliseconds forwardTimeout{30000}; //!< Upper bound for forwarded calls.
    std::chrono::milliseconds loadCacheTtl{100};     //!< _LOAD_SNAPSHOT_CACHE_SECONDS.
    std::chrono::milliseconds probeTimeout{30000};   //!< _INFERENCE_PROBE_TIMEOUT_SECONDS.
    std::string probeModel;                          //!< GenerateRequest.model of the probe when Health has none.
    pid_t parentPid = 0;                             //!< 0: the parent process is not watched.
    std::function<pid_t()> currentParent;            //!< Defaults to getppid (tests replace it).
};

class ControlPlane
{
public:
    //! Called once, on d1-ctl, when the launcher is considered gone; reason is "parent_gone" or
    //! "launcher_unreachable".
    using GoneHandler = std::function<void(std::string const& reason)>;

    //! runtime may be nullptr (no Generate: Abort finds nothing, GetLoad reports 0 in flight).
    ControlPlane(ControlConfig config, GenerateRuntime* runtime, GoneHandler onGone = {});
    ControlPlane(ControlPlane const&) = delete;
    ControlPlane& operator=(ControlPlane const&) = delete;
    ~ControlPlane();

    //! The openengine.v1.Control service to register (HostServices constructor).
    [[nodiscard]] grpc::Service* service();

    //! The server whose health statuses this plane drives and whose in-process channel the probe uses.
    void bind(HostServices* services);

    //! Checks the launcher once (so the first status is known), then starts d1-ctl. Returns once it is named.
    void start();
    //! Stops d1-ctl and cancels forwarded calls and the probe. Call before shutting the server down. Idempotent.
    void shutdown();

    void setReady(bool ready);
    //! Shutdown begun: NOT_SERVING from now on.
    void setDraining();
    //! The engine lane was shut down (runtime->onEngineDead() already ran): NOT_SERVING, liveness NOT_SERVING.
    void onEngineDead();

    struct MonitorState
    {
        bool launcherConfigured = false;
        bool launcherServing = false; //!< Last check answered SERVING.
        int consecutiveFailures = 0;
        std::uint64_t checks = 0;
        std::uint64_t failures = 0;
        bool gone = false;
        std::string goneReason;
        bool serving = false; //!< What grpc.health.v1 "" / "inference" report.
    };

    [[nodiscard]] MonitorState monitorState() const;

    //! One supervision pass (d1-ctl runs it every monitorPeriod; public for tests).
    void monitorTick();

    //! For meta.json: endpoint, supervision parameters, profile.
    [[nodiscard]] nlohmann::json describe() const;

    struct Impl;

private:
    std::unique_ptr<Impl> mImpl;
};

} // namespace tensorrt_llm::oehost
