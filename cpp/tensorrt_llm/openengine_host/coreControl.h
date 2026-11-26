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

//! openengine.v1.Control of the core host. Engine-specific methods (GetServerInfo, GetModelInfo, GetLoad, Health's
//! model check, GetKvEventSources) go to the adapter (oeh_adapter.control) as serialized requests; the adapter's
//! ServerInfo / ModelInfo declarations are published narrowed only to what the core itself can deliver
//! (coreCapability.h); engine-specific narrowing is the adapter's (the TRT-LLM adapter applies its capability profile
//! v1, capability.h). The core adds its own load counters, the host state of Health, the
//! inference probe, and serves Abort / LoRA / SubscribeKvEvents itself. The adapter's health (oeh_sink.on_health) and
//! loss (oeh_sink.on_gone) are inputs of the grpc.health.v1 state published through HostServices.

#include "tensorrt_llm/openengine_host/oehost_adapter.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace grpc
{
class Service;
} // namespace grpc

namespace tensorrt_llm::oehost
{

class CoreRuntime;
class HostServices;

inline constexpr char const* kHealthProbePrefix = "__openengine_health_probe__";

struct CoreControlConfig
{
    std::chrono::milliseconds loadCacheTtl{100};   //!< _LOAD_SNAPSHOT_CACHE_SECONDS.
    std::chrono::milliseconds probeTimeout{30000}; //!< _INFERENCE_PROBE_TIMEOUT_SECONDS.
    std::string probeModel;                        //!< GenerateRequest.model of the probe when Health has none.
    std::uint32_t probeTokenId = 1;                //!< The probe's one prompt token (META "probe_token_id").
};

//! One engine Control call: method is an OEH_CONTROL_* name, request the serialized request message, deadline the
//! caller's deadline (unix ns; 0: none). Returns false when the engine does not handle the method (done is then
//! not called); otherwise done is called exactly once with (grpc status code, serialized reply, error message).
using EngineControlFn = std::function<bool(std::string_view method, std::string request, std::int64_t deadlineUnixNs,
    std::function<void(int code, std::string reply, std::string error)> done)>;

//! EngineControlFn over oeh_adapter.control (empty when the adapter has no control function).
[[nodiscard]] EngineControlFn adapterControl(oeh_adapter const* adapter);

class CoreControl
{
public:
    using GoneHandler = std::function<void(std::string const& reason)>;

    CoreControl(CoreControlConfig config, CoreRuntime* runtime, EngineControlFn engine, GoneHandler onGone = {});
    CoreControl(CoreControl const&) = delete;
    CoreControl& operator=(CoreControl const&) = delete;
    ~CoreControl();

    [[nodiscard]] grpc::Service* service();

    //! Where the health state is published and the probe connects; set before the server starts.
    void bind(HostServices* services);

    //! Cancels the probe and joins its thread. Idempotent.
    void shutdown();

    void setReady(bool ready);
    void setDraining();
    void onEngineDead();
    //! oeh_sink.on_health: whether the engine side can serve.
    void setEngineHealth(bool serving);
    //! The probe's model (when Health names none) and prompt token; call before the server starts.
    void setProbe(std::string model, std::uint32_t tokenId);
    //! oeh_sink.on_gone: the engine side is lost; Health reports message, onGone(reason) is called once.
    void markGone(std::string const& reason, std::string const& message);

    struct State
    {
        bool engineHealthy = true;
        bool gone = false;
        std::string goneReason;
        bool serving = false; //!< What grpc.health.v1 "" / "inference" report.
    };

    [[nodiscard]] State state() const;
    //! For meta.json: load cache TTL and inference probe timeout.
    [[nodiscard]] nlohmann::json describe() const;

    struct Impl;

private:
    std::unique_ptr<Impl> mImpl;
};

} // namespace tensorrt_llm::oehost
