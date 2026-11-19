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

#include <mutex>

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
    Impl(GenerateRuntime* generate, grpc::Service* controlService)
        : inference(generate)
        , control(controlService)
    {
    }

    InferenceService inference;
    oe::Control::CallbackService unimplementedControl; // every method answers UNIMPLEMENTED
    grpc::Service* control;
    std::unique_ptr<grpc::Server> server;
    std::mutex healthMutex; // the health service is shut down under it, so no update races the shutdown
    bool healthShutdown = false;
};

HostServices::HostServices(GenerateRuntime* generate, grpc::Service* control)
    : mImpl(std::make_unique<Impl>(generate, control))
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
    builder.RegisterService(mImpl->control != nullptr ? mImpl->control : &mImpl->unimplementedControl);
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
    std::lock_guard<std::mutex> lock(mImpl->healthMutex);
    if (mImpl->healthShutdown || !mImpl->server)
    {
        return;
    }
    auto* health = mImpl->server->GetHealthCheckService();
    health->SetServingStatus("", serving);
    health->SetServingStatus("inference", serving);
}

void HostServices::setLiveness(bool serving)
{
    std::lock_guard<std::mutex> lock(mImpl->healthMutex);
    if (mImpl->healthShutdown || !mImpl->server)
    {
        return;
    }
    mImpl->server->GetHealthCheckService()->SetServingStatus("liveness", serving);
}

std::shared_ptr<grpc::Channel> HostServices::inProcessChannel()
{
    if (!mImpl->server)
    {
        return nullptr;
    }
    return mImpl->server->InProcessChannel(grpc::ChannelArguments());
}

void HostServices::shutdown(std::chrono::milliseconds grace)
{
    if (!mImpl->server)
    {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mImpl->healthMutex);
        mImpl->healthShutdown = true;
        mImpl->server->GetHealthCheckService()->Shutdown();
    }
    mImpl->server->Shutdown(std::chrono::system_clock::now() + grace);
    mImpl->server->Wait();
    mImpl->server.reset();
}

} // namespace tensorrt_llm::oehost
