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

#include "tensorrt_llm/openengine_host/hostServices.h"

#include "tensorrt_llm/openengine_host/generateReactor.h"
#include "tensorrt_llm/openengine_host/hostLog.h"

#include "openengine/v1/openengine.grpc.pb.h"

#include <grpcpp/grpcpp.h>
#include <grpcpp/health_check_service_interface.h>

#include <stdexcept>

namespace tensorrt_llm::oehost
{

namespace
{

namespace oe = openengine::v1;

//! Ends a stream at once with the given status.
class FinishedWriter final : public grpc::ServerWriteReactor<oe::GenerateResponse>
{
public:
    explicit FinishedWriter(grpc::Status status)
    {
        Finish(std::move(status));
    }

    void OnDone() override
    {
        delete this;
    }
};

class InferenceService final : public oe::Inference::CallbackService
{
public:
    explicit InferenceService(GenerateRuntime* generate)
        : mGenerate(generate)
    {
    }

    grpc::ServerWriteReactor<oe::GenerateResponse>* Generate(
        grpc::CallbackServerContext* context, oe::GenerateRequest const* request) override
    {
        if (mGenerate != nullptr)
        {
            return mGenerate->generate(context, request);
        }
        nameGrpcThreadOnce();
        return new FinishedWriter(
            grpc::Status(grpc::StatusCode::UNIMPLEMENTED, "trtllm-openengine-host: Generate is not configured"));
    }

private:
    GenerateRuntime* mGenerate;
};

} // namespace

struct HostServices::Impl
{
    explicit Impl(GenerateRuntime* generate)
        : inference(generate)
    {
    }

    InferenceService inference;
    oe::Control::CallbackService control; // every method answers UNIMPLEMENTED
    std::unique_ptr<grpc::Server> server;
};

HostServices::HostServices(GenerateRuntime* generate)
    : mImpl(std::make_unique<Impl>(generate))
{
}

HostServices::~HostServices()
{
    if (mImpl->server)
    {
        mImpl->server->Shutdown();
    }
}

int HostServices::start(std::string const& listen)
{
    grpc::EnableDefaultHealthCheckService(true);
    grpc::ServerBuilder builder;
    int port = 0;
    builder.AddListeningPort(listen, grpc::InsecureServerCredentials(), &port);
    builder.AddChannelArgument(GRPC_ARG_ALLOW_REUSEPORT, 0);
    builder.RegisterService(&mImpl->inference);
    builder.RegisterService(&mImpl->control);
    mImpl->server = builder.BuildAndStart();
    if (!mImpl->server || port == 0)
    {
        mImpl->server.reset();
        throw std::runtime_error("cannot listen on " + listen + " (address in use or invalid)");
    }
    auto* health = mImpl->server->GetHealthCheckService();
    health->SetServingStatus("", false);
    health->SetServingStatus("inference", false);
    health->SetServingStatus("liveness", true);
    return port;
}

void HostServices::setServing(bool serving)
{
    if (!mImpl->server)
    {
        return;
    }
    auto* health = mImpl->server->GetHealthCheckService();
    health->SetServingStatus("", serving);
    health->SetServingStatus("inference", serving);
}

void HostServices::shutdown(std::chrono::milliseconds grace)
{
    if (!mImpl->server)
    {
        return;
    }
    mImpl->server->GetHealthCheckService()->Shutdown();
    mImpl->server->Shutdown(std::chrono::system_clock::now() + grace);
    mImpl->server->Wait();
    mImpl->server.reset();
}

} // namespace tensorrt_llm::oehost
