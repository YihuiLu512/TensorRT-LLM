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

// Pure C++ gRPC Callback server for GLM-5.3-Flash serving trtllm.engine.v1 (v1.1 + P-1/P-2).
// Statically links glm5_core (or glm::MockG1Engine for CPU tests): zero Python, zero GIL, zero C ABI.

#pragma once

#include <grpcpp/server.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

#include "engine_port.h"
#include "protocol.h"

namespace glm::serve_engine
{

struct GrpcServerOptions
{
    std::string bind_address = "127.0.0.1:0";
    std::string grpc_cores; // optional CPU affinity list (isolates from GLM_STEP_SPIN cores)
    int max_message_bytes = 64 * 1024 * 1024;
    pb::SessionLimits session_limits = default_session_limits();
};

class GlmServeEngineGrpcServer
{
public:
    GlmServeEngineGrpcServer(std::shared_ptr<EnginePort> engine, GrpcServerOptions opts);
    ~GlmServeEngineGrpcServer();

    GlmServeEngineGrpcServer(GlmServeEngineGrpcServer const&) = delete;
    GlmServeEngineGrpcServer& operator=(GlmServeEngineGrpcServer const&) = delete;

    // Starts the underlying engine, response/stats pump threads, and gRPC Callback server.
    // Returns bound port (> 0).
    int start();

    // Transitions into DRAINING, waits briefly for active streams, stops gRPC & engine.
    void stop(double grace_seconds = 5.0);

    void wait();

    int port() const;
    uint64_t coalesced_frames() const;
    pb::Capabilities capabilities() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace glm::serve_engine
