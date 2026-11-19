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

//! External gRPC surface of trtllm-openengine-host: grpc.health.v1, openengine.v1.Inference and
//! openengine.v1.Control. Generate is served by a GenerateRuntime and Control by a ControlPlane (control.h); without
//! one, the corresponding methods answer UNIMPLEMENTED.

#include <chrono>
#include <memory>
#include <string>

namespace grpc
{
class Channel;
class Server;
class Service;
} // namespace grpc

namespace tensorrt_llm::oehost
{

class GenerateRuntime;

class HostServices
{
public:
    //! generate serves Inference.Generate and control serves openengine.v1.Control (both must outlive the server);
    //! nullptr answers UNIMPLEMENTED.
    explicit HostServices(GenerateRuntime* generate = nullptr, grpc::Service* control = nullptr);
    HostServices(HostServices const&) = delete;
    HostServices& operator=(HostServices const&) = delete;
    ~HostServices();

    //! Binds listen (HOST:PORT, port 0 picks one) with SO_REUSEPORT disabled, so a port already in use is an error
    //! rather than a silent second listener. Health starts NOT_SERVING for "" and "inference", SERVING for
    //! "liveness". Returns the bound port; throws std::runtime_error when the bind fails.
    int start(std::string const& listen);

    //! Sets "" and "inference" (the same status, as the Python host does).
    void setServing(bool serving);

    //! Sets "liveness" (the Python host drops it on a fatal engine failure).
    void setLiveness(bool serving);

    //! A channel to this server that bypasses the network (the Health inference probe). nullptr before start().
    [[nodiscard]] std::shared_ptr<grpc::Channel> inProcessChannel();

    //! Health to NOT_SERVING, then stops accepting calls and waits up to grace for running ones.
    void shutdown(std::chrono::milliseconds grace);

private:
    struct Impl;
    std::unique_ptr<Impl> mImpl;
};

} // namespace tensorrt_llm::oehost
