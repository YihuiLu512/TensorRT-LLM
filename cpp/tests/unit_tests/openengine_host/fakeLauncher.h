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

//! The launcher's private port as the C++ host sees it: grpc.health.v1 and openengine.v1.Control with scripted
//! answers, for the control-plane tests.

#include "grpc/health/v1/health.grpc.pb.h"
#include "openengine/v1/openengine.grpc.pb.h"

#include <grpcpp/ext/health_check_service_server_builder_option.h>
#include <grpcpp/grpcpp.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace tensorrt_llm::oehost::test
{

class FakeLauncher
{
public:
    enum class HealthMode
    {
        kServing,
        kNotServing,
        kError, //!< Check answers UNAVAILABLE.
        kSlow,  //!< Check answers SERVING after slowMs.
    };

    std::atomic<HealthMode> healthMode{HealthMode::kServing};
    std::atomic<int> slowMs{0};
    std::atomic<int> healthChecks{0};
    std::atomic<int> getLoadCalls{0};
    std::atomic<int> getServerInfoCalls{0};

    FakeLauncher()
    {
        start();
    }

    ~FakeLauncher()
    {
        stop();
    }

    void start()
    {
        grpc::ServerBuilder builder;
        int p = 0;
        builder.AddListeningPort(
            port == 0 ? "127.0.0.1:0" : "127.0.0.1:" + std::to_string(port), grpc::InsecureServerCredentials(), &p);
        // Only this file's Health service (the default one would also register grpc.health.v1).
        builder.SetOption(std::make_unique<grpc::HealthCheckServiceServerBuilderOption>(nullptr));
        builder.RegisterService(&mHealth);
        builder.RegisterService(&mControl);
        mServer = builder.BuildAndStart();
        port = p;
    }

    void stop()
    {
        if (mServer)
        {
            mServer->Shutdown(std::chrono::system_clock::now() + std::chrono::milliseconds{200});
            mServer->Wait();
            mServer.reset();
        }
        std::vector<std::thread> threads;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            threads.swap(mThreads);
        }
        for (auto& t : threads)
        {
            t.join();
        }
    }

    [[nodiscard]] std::string endpoint() const
    {
        return "127.0.0.1:" + std::to_string(port);
    }

    void setServerInfo(openengine::v1::ServerInfo info)
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mServerInfo = std::move(info);
    }

    void setModelInfo(openengine::v1::ModelInfo info)
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mModelInfo = std::move(info);
    }

    void setLoad(openengine::v1::LoadInfo info, grpc::Status status = grpc::Status::OK)
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mLoad = std::move(info);
        mLoadStatus = std::move(status);
    }

    void setModelCheck(openengine::v1::HealthState state, std::string message)
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mModelState = state;
        mModelMessage = std::move(message);
    }

    void setKvSources(openengine::v1::GetKvEventSourcesResponse sources)
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mKvSources = std::move(sources);
    }

    int port = 0;

private:
    class HealthService final : public grpc::health::v1::Health::CallbackService
    {
    public:
        explicit HealthService(FakeLauncher* owner)
            : mOwner(owner)
        {
        }

        grpc::ServerUnaryReactor* Check(grpc::CallbackServerContext* ctx, grpc::health::v1::HealthCheckRequest const*,
            grpc::health::v1::HealthCheckResponse* resp) override
        {
            mOwner->healthChecks.fetch_add(1);
            auto* reactor = ctx->DefaultReactor();
            switch (mOwner->healthMode.load())
            {
            case HealthMode::kServing: resp->set_status(grpc::health::v1::HealthCheckResponse::SERVING); break;
            case HealthMode::kNotServing: resp->set_status(grpc::health::v1::HealthCheckResponse::NOT_SERVING); break;
            case HealthMode::kError:
                reactor->Finish(grpc::Status(grpc::StatusCode::UNAVAILABLE, "fake launcher error"));
                return reactor;
            case HealthMode::kSlow:
            {
                resp->set_status(grpc::health::v1::HealthCheckResponse::SERVING);
                int const ms = mOwner->slowMs.load();
                std::lock_guard<std::mutex> lock(mOwner->mMutex);
                mOwner->mThreads.emplace_back(
                    [reactor, ms]
                    {
                        std::this_thread::sleep_for(std::chrono::milliseconds{ms});
                        reactor->Finish(grpc::Status::OK);
                    });
                return reactor;
            }
            }
            reactor->Finish(grpc::Status::OK);
            return reactor;
        }

    private:
        FakeLauncher* mOwner;
    };

    class ControlService final : public openengine::v1::Control::CallbackService
    {
    public:
        explicit ControlService(FakeLauncher* owner)
            : mOwner(owner)
        {
        }

        grpc::ServerUnaryReactor* GetServerInfo(grpc::CallbackServerContext* ctx,
            openengine::v1::GetServerInfoRequest const*, openengine::v1::ServerInfo* resp) override
        {
            mOwner->getServerInfoCalls.fetch_add(1);
            std::lock_guard<std::mutex> lock(mOwner->mMutex);
            *resp = mOwner->mServerInfo;
            return finish(ctx, grpc::Status::OK);
        }

        grpc::ServerUnaryReactor* GetModelInfo(grpc::CallbackServerContext* ctx,
            openengine::v1::GetModelInfoRequest const*, openengine::v1::ModelInfo* resp) override
        {
            std::lock_guard<std::mutex> lock(mOwner->mMutex);
            *resp = mOwner->mModelInfo;
            return finish(ctx, grpc::Status::OK);
        }

        grpc::ServerUnaryReactor* GetLoad(grpc::CallbackServerContext* ctx, openengine::v1::GetLoadRequest const*,
            openengine::v1::LoadInfo* resp) override
        {
            mOwner->getLoadCalls.fetch_add(1);
            std::lock_guard<std::mutex> lock(mOwner->mMutex);
            *resp = mOwner->mLoad;
            return finish(ctx, mOwner->mLoadStatus);
        }

        grpc::ServerUnaryReactor* Health(grpc::CallbackServerContext* ctx, openengine::v1::HealthRequest const*,
            openengine::v1::HealthResponse* resp) override
        {
            std::lock_guard<std::mutex> lock(mOwner->mMutex);
            auto* grpcCheck = resp->add_checks();
            grpcCheck->set_name("grpc");
            grpcCheck->set_state(openengine::v1::HEALTH_STATE_READY);
            auto* model = resp->add_checks();
            model->set_name("model");
            model->set_state(mOwner->mModelState);
            model->set_message(mOwner->mModelMessage);
            resp->set_state(mOwner->mModelState);
            return finish(ctx, grpc::Status::OK);
        }

        grpc::ServerUnaryReactor* GetKvEventSources(grpc::CallbackServerContext* ctx,
            openengine::v1::GetKvEventSourcesRequest const*, openengine::v1::GetKvEventSourcesResponse* resp) override
        {
            std::lock_guard<std::mutex> lock(mOwner->mMutex);
            *resp = mOwner->mKvSources;
            return finish(ctx, grpc::Status::OK);
        }

    private:
        static grpc::ServerUnaryReactor* finish(grpc::CallbackServerContext* ctx, grpc::Status status)
        {
            auto* reactor = ctx->DefaultReactor();
            reactor->Finish(std::move(status));
            return reactor;
        }

        FakeLauncher* mOwner;
    };

    std::mutex mMutex;
    std::vector<std::thread> mThreads;
    openengine::v1::ServerInfo mServerInfo;
    openengine::v1::ModelInfo mModelInfo;
    openengine::v1::LoadInfo mLoad;
    grpc::Status mLoadStatus;
    openengine::v1::HealthState mModelState = openengine::v1::HEALTH_STATE_READY;
    std::string mModelMessage = "fake-model";
    openengine::v1::GetKvEventSourcesResponse mKvSources;
    HealthService mHealth{this};
    ControlService mControl{this};
    std::unique_ptr<grpc::Server> mServer;
};

} // namespace tensorrt_llm::oehost::test
