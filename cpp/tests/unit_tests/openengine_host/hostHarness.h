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

//! The host wired as main() wires it, inside the test process: GenerateRuntime + IpcChannel (real ipc:// sockets) +
//! FakeRank0 + ControlPlane + HostServices on 127.0.0.1:0, with client stubs for the external port.

#include "fakeEngine.h"

#include "tensorrt_llm/openengine_host/control.h"
#include "tensorrt_llm/openengine_host/hostServices.h"
#include "tensorrt_llm/openengine_host/ipcChannel.h"

#include "grpc/health/v1/health.grpc.pb.h"
#include "openengine/v1/openengine.grpc.pb.h"

#include <grpcpp/grpcpp.h>

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <unistd.h>

namespace tensorrt_llm::oehost::test
{

struct StreamOutcome
{
    std::vector<oe::GenerateResponse> messages;
    grpc::Status status;
};

class HostHarness
{
public:
    HostHarness() = default;
    HostHarness(HostHarness const&) = delete;
    HostHarness& operator=(HostHarness const&) = delete;

    ~HostHarness()
    {
        stop();
    }

    //! startMonitor=false leaves d1-ctl off, so tests drive ControlPlane::monitorTick() themselves.
    void start(ControlConfig control = {}, GenerateConfig config = {}, bool startMonitor = false,
        std::chrono::microseconds tick = std::chrono::microseconds{1000})
    {
        char dirTemplate[] = "/tmp/d1w78-XXXXXX";
        if (::mkdtemp(dirTemplate) == nullptr)
        {
            throw std::runtime_error("mkdtemp failed");
        }
        mDir = dirTemplate;
        mAttach.requestAddr = "ipc://" + mDir + "/request.sock";
        mAttach.resultAddrs = {"ipc://" + mDir + "/result_0.sock", "ipc://" + mDir + "/result_1.sock"};
        mAttach.hmacKey = std::string(32, '\0');
        for (auto& c : mAttach.hmacKey)
        {
            c = static_cast<char>(std::rand() & 0xff);
        }
        mAttach.frontendId = 1;
        auto encoder = fakeEncoder();
        auto build = encoder.build;
        encoder.build
            = [this, build](oe::GenerateRequest const& req, std::uint64_t clientId, RequestMetadata const& metadata)
        {
            {
                std::lock_guard<std::mutex> lock(mMetadataMutex);
                mLastMetadata = metadata;
            }
            return build(req, clientId, metadata);
        };
        runtime = std::make_unique<GenerateRuntime>(
            std::move(encoder), ResponseDecoder(),
            [this](std::string pickle) { return ipc->submit(std::move(pickle)); }, config);
        plane = std::make_unique<ControlPlane>(
            control, runtime.get(), [this](std::string const& reason) { goneReasons.push_back(reason); });
        ipc = std::make_unique<IpcChannel>(
            mAttach, [this](pkl::Document&& batch) { runtime->onBatch(std::move(batch)); },
            [this]
            {
                runtime->onEngineDead();
                plane->onEngineDead();
            });
        ipc->start();
        rank0 = std::make_unique<FakeRank0>(mAttach, tick);
        runtime->start();
        services = std::make_unique<HostServices>(runtime.get(), plane->service());
        plane->bind(services.get());
        port = services->start("127.0.0.1:0");
        if (startMonitor)
        {
            plane->start();
        }
        grpc::ChannelArguments args;
        args.SetInt(GRPC_ARG_HTTP2_BDP_PROBE, 0);
        channel
            = grpc::CreateCustomChannel("127.0.0.1:" + std::to_string(port), grpc::InsecureChannelCredentials(), args);
        inference = oe::Inference::NewStub(channel);
        controlStub = oe::Control::NewStub(channel);
        health = grpc::health::v1::Health::NewStub(channel);
    }

    void stop()
    {
        if (plane)
        {
            plane->shutdown();
        }
        if (services)
        {
            services->shutdown(std::chrono::milliseconds{2000});
        }
        services.reset();
        if (runtime)
        {
            runtime->stop();
        }
        rank0.reset();
        if (ipc)
        {
            ipc->stop();
        }
        ipc.reset();
        plane.reset();
        runtime.reset();
        if (!mDir.empty())
        {
            std::filesystem::remove_all(mDir);
            mDir.clear();
        }
    }

    StreamOutcome generate(
        oe::GenerateRequest const& req, std::vector<std::pair<std::string, std::string>> const& metadata = {})
    {
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds{60});
        for (auto const& [k, v] : metadata)
        {
            ctx.AddMetadata(k, v);
        }
        auto reader = inference->Generate(&ctx, req);
        StreamOutcome r;
        oe::GenerateResponse m;
        while (reader->Read(&m))
        {
            r.messages.push_back(m);
        }
        r.status = reader->Finish();
        return r;
    }

    //! grpc.health.v1 Check of service on the host's port: the status name, or the error code name.
    std::string healthOf(std::string const& service)
    {
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds{5});
        grpc::health::v1::HealthCheckRequest req;
        req.set_service(service);
        grpc::health::v1::HealthCheckResponse resp;
        auto const s = health->Check(&ctx, req, &resp);
        if (!s.ok())
        {
            return "ERROR_" + std::to_string(s.error_code());
        }
        return grpc::health::v1::HealthCheckResponse::ServingStatus_Name(resp.status());
    }

    RequestMetadata lastMetadata()
    {
        std::lock_guard<std::mutex> lock(mMetadataMutex);
        return mLastMetadata;
    }

    template <typename Pred>
    static bool waitFor(Pred pred, std::chrono::milliseconds timeout = std::chrono::milliseconds{5000})
    {
        auto const deadline = std::chrono::steady_clock::now() + timeout;
        while (!pred())
        {
            if (std::chrono::steady_clock::now() > deadline)
            {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds{5});
        }
        return true;
    }

    std::unique_ptr<GenerateRuntime> runtime;
    std::unique_ptr<ControlPlane> plane;
    std::unique_ptr<IpcChannel> ipc;
    std::unique_ptr<FakeRank0> rank0;
    std::unique_ptr<HostServices> services;
    int port = 0;
    std::shared_ptr<grpc::Channel> channel;
    std::unique_ptr<oe::Inference::Stub> inference;
    std::unique_ptr<oe::Control::Stub> controlStub;
    std::unique_ptr<grpc::health::v1::Health::Stub> health;
    std::vector<std::string> goneReasons; //!< Gone-handler calls (written on the thread that ticks).

private:
    std::string mDir;
    AttachConfig mAttach;
    std::mutex mMetadataMutex;
    RequestMetadata mLastMetadata;
};

} // namespace tensorrt_llm::oehost::test
