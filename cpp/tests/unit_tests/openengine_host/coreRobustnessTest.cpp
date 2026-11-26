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

// Shutdown and engine-loss orderings of the core host: calls that arrive while the host stops, and an engine that
// dies between the checks of a Generate call and its submission.

#include "tensorrt_llm/openengine_host/coreControl.h"
#include "tensorrt_llm/openengine_host/coreRuntime.h"
#include "tensorrt_llm/openengine_host/hostServices.h"
#include "tensorrt_llm/openengine_host/ipcChannel.h"
#include "tensorrt_llm/openengine_host/launcherControl.h"

#include "openengine/v1/openengine.grpc.pb.h"

#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace
{

using namespace tensorrt_llm::oehost;
namespace oe = openengine::v1;
using namespace std::chrono_literals;

std::unique_ptr<oe::Control::Stub> controlStub(int port)
{
    return oe::Control::NewStub(
        grpc::CreateChannel("127.0.0.1:" + std::to_string(port), grpc::InsecureChannelCredentials()));
}

// A Health call with the inference probe that arrives after CoreControl::shutdown() (the host's controlStop, before
// the server stops) gets a DEGRADED probe check and starts no probe thread; destroying the control plane afterwards
// must not find a thread left to join.
TEST(CoreControlShutdown, ProbeAfterShutdownStartsNoThread)
{
    auto core = std::make_unique<CoreControl>(CoreControlConfig{}, nullptr, EngineControlFn{});
    HostServices services(nullptr, core->service());
    core->bind(&services);
    int const port = services.start("127.0.0.1:0");
    core->setReady(true);
    core->shutdown();
    auto stub = controlStub(port);
    for (int i = 0; i < 3; ++i)
    {
        oe::HealthRequest request;
        request.set_include_inference_probe(true);
        oe::HealthResponse response;
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + 10s);
        auto const status = stub->Health(&ctx, request, &response);
        ASSERT_TRUE(status.ok()) << status.error_message();
        bool found = false;
        for (auto const& c : response.checks())
        {
            if (c.name() == "inference_probe")
            {
                found = true;
                EXPECT_EQ(c.state(), oe::HEALTH_STATE_DEGRADED);
                EXPECT_EQ(c.message(), "trtllm-openengine-host is shutting down");
            }
        }
        EXPECT_TRUE(found);
    }
    services.shutdown(2000ms);
    core.reset(); // would std::terminate on a probe thread started after shutdown()
}

//! An adapter whose engine dies while the core prepares a request: prepare() reports on_engine_dead (the core sweeps
//! its table) and then succeeds, as when the death lands between the core's checks and the stream's insertion.
struct DyingAdapter
{
    oeh_adapter table{};
    CoreRuntime* runtime = nullptr;
    std::atomic<int> submits{0};
    std::atomic<int> discards{0};

    DyingAdapter()
    {
        table.struct_size = sizeof(oeh_adapter);
        table.abi_major = OEH_ABI_MAJOR;
        table.abi_minor = OEH_ABI_MINOR;
        table.name = "dying";
        table.version = "1";
        table.self = this;
        table.prepare = [](void* self, std::uint64_t, oeh_bytes, oeh_bytes, std::uint32_t* promptTokens,
                            void** prepared, oeh_bytes*) -> int
        {
            auto* a = static_cast<DyingAdapter*>(self);
            oeh_sink const* sink = a->runtime->sink();
            sink->on_engine_dead(sink->ctx, oeh_bytes{});
            *promptTokens = 3;
            *prepared = new int(0);
            return 0;
        };
        table.submit = [](void* self, std::uint64_t, void* prepared) -> int
        {
            static_cast<DyingAdapter*>(self)->submits.fetch_add(1);
            delete static_cast<int*>(prepared);
            return 0; // a dead engine never ends the request
        };
        table.discard = [](void* self, void* prepared)
        {
            static_cast<DyingAdapter*>(self)->discards.fetch_add(1);
            delete static_cast<int*>(prepared);
        };
        table.cancel = [](void*, std::uint64_t) -> int { return 0; };
    }
};

// The engine dies after Generate passed the core's engine-dead check but before the stream is in the table: the
// stream still ends with the engine-dead error event (once), and the prepared request is discarded, not submitted.
TEST(CoreRuntimeEngineDeath, DeathBeforeInsertEndsTheStream)
{
    DyingAdapter adapter;
    CoreRuntime runtime(&adapter.table);
    adapter.runtime = &runtime;
    runtime.start();
    HostServices services(&runtime, nullptr);
    int const port = services.start("127.0.0.1:0");
    auto stub = oe::Inference::NewStub(
        grpc::CreateChannel("127.0.0.1:" + std::to_string(port), grpc::InsecureChannelCredentials()));
    oe::GenerateRequest request;
    request.set_request_id("dies-before-insert");
    request.mutable_token_ids()->add_ids(1);
    request.mutable_stopping()->set_max_tokens(4);
    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() + 10s);
    auto reader = stub->Generate(&ctx, request);
    oe::GenerateResponse message;
    int errors = 0;
    std::string errorText;
    while (reader->Read(&message))
    {
        if (message.has_error())
        {
            ++errors;
            errorText = message.error().message();
        }
    }
    auto const status = reader->Finish();
    EXPECT_NE(status.error_code(), grpc::StatusCode::DEADLINE_EXCEEDED) << "the stream was never ended";
    EXPECT_EQ(errors, 1);
    EXPECT_EQ(errorText, "the engine is shut down");
    EXPECT_EQ(adapter.submits.load(), 0);
    EXPECT_EQ(adapter.discards.load(), 1);
    EXPECT_EQ(runtime.getTable().size(), 0U);
    services.shutdown(2000ms);
    runtime.stop();
}

//! An oeh_host whose call_unary never completes on its own (only cancel_call completes it, with CANCELLED), and
//! which runs LauncherControl::shutdown() on another thread while the first call is still starting.
struct RacingHost
{
    oeh_host table{};
    LauncherControl* launcher = nullptr;
    std::thread shutdownThread;
    std::chrono::steady_clock::duration shutdownTook{};
    std::mutex mutex;
    oeh_call_done done = nullptr;
    void* doneCtx = nullptr;
    std::atomic<int> cancels{0};

    RacingHost()
    {
        table.struct_size = sizeof(oeh_host);
        table.ctx = this;
        table.log = [](void*, int, oeh_bytes, oeh_bytes) {};
        table.register_thread = [](void*, char const*) {};
        table.inject_point = [](void*, int) {};
        table.now_ns = [](void*) -> std::int64_t { return 0; };
        table.call_unary = [](void* ctx, char const*, char const*, oeh_bytes, std::int64_t, oeh_call_done done,
                               void* doneCtx) -> std::uint64_t
        {
            auto* h = static_cast<RacingHost*>(ctx);
            {
                std::lock_guard<std::mutex> lock(h->mutex);
                h->done = done;
                h->doneCtx = doneCtx;
            }
            h->shutdownThread = std::thread(
                [h]
                {
                    auto const t0 = std::chrono::steady_clock::now();
                    h->launcher->shutdown();
                    h->shutdownTook = std::chrono::steady_clock::now() - t0;
                });
            // shutdown() closes the call set and waits for this start to finish before this returns the id.
            std::this_thread::sleep_for(200ms);
            return 1;
        };
        table.cancel_call = [](void* ctx, std::uint64_t) { static_cast<RacingHost*>(ctx)->complete(true); };
    }

    void complete(bool cancelled)
    {
        oeh_call_done d = nullptr;
        void* c = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex);
            std::swap(d, done);
            std::swap(c, doneCtx);
        }
        if (cancelled)
        {
            cancels.fetch_add(1);
        }
        if (d != nullptr)
        {
            char const message[] = "cancelled";
            d(c, 1, oeh_bytes{}, oeh_bytes{reinterpret_cast<std::uint8_t const*>(message), sizeof(message) - 1});
        }
    }
};

// A forwarded Control call that starts while LauncherControl::shutdown() runs is cancelled too: shutdown() returns
// once the call completes (well before its 2 s give-up), and the call's done reports CANCELLED.
TEST(LauncherControlShutdown, CallStartingDuringShutdownIsCancelled)
{
    RacingHost host;
    LauncherControlConfig config;
    config.launcherEndpoint = "127.0.0.1:1";
    auto launcher = std::make_unique<LauncherControl>(config, &host.table);
    host.launcher = launcher.get();

    struct Result
    {
        std::atomic<int> calls{0};
        std::atomic<int> code{-1};
    } result;

    bool const handled = launcher->control(
        OEH_CONTROL_GET_SERVER_INFO, "", 0,
        [](void* ctx, int code, oeh_bytes, oeh_bytes)
        {
            auto* r = static_cast<Result*>(ctx);
            r->code.store(code);
            r->calls.fetch_add(1);
        },
        &result);
    EXPECT_TRUE(handled);
    ASSERT_TRUE(host.shutdownThread.joinable());
    host.shutdownThread.join();
    EXPECT_EQ(host.cancels.load(), 1) << "the call that started during shutdown() was not cancelled";
    EXPECT_LT(host.shutdownTook, 1500ms) << "shutdown() waited out its give-up instead of the call's completion";
    host.complete(false); // completes the call if nothing cancelled it, before the launcher goes away
    EXPECT_EQ(result.calls.load(), 1);
    EXPECT_EQ(result.code.load(), 1);
    launcher.reset();
}

// rank0 does not read its request socket (here: nobody binds it), so the pipe fills and d1-ipc-send blocks in its
// send. stop() must still return promptly instead of joining a thread blocked forever.
TEST(IpcChannelStop, StopReturnsWhileRank0DoesNotRead)
{
    char dirTemplate[] = "/tmp/oehost-ipc-stop-XXXXXX";
    ASSERT_NE(::mkdtemp(dirTemplate), nullptr);
    std::string const dir = dirTemplate;
    AttachConfig attach;
    attach.requestAddr = "ipc://" + dir + "/request.sock"; // never bound: frames queue up to the high-water mark
    attach.resultAddrs = {"ipc://" + dir + "/result_0.sock", "ipc://" + dir + "/result_1.sock"};
    attach.hmacKey = std::string(32, 'k');
    attach.frontendId = 1;
    auto channel = std::make_unique<IpcChannel>(
        attach, [](pkl::Document&&) {}, [] {}, /*verifyBeforeSend=*/false);
    channel->start();
    for (int i = 0; i < 5000; ++i)
    {
        ASSERT_TRUE(channel->submit("frame"));
    }
    // Let d1-ipc-send fill the pipe (1000 frames by default) and block on the next send.
    auto const deadline = std::chrono::steady_clock::now() + 5s;
    while (channel->getCounters().framesSent.load() < 1000 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(10ms);
    }
    std::this_thread::sleep_for(300ms);
    EXPECT_LT(channel->getCounters().framesSent.load(), 5000U) << "the pipe never filled; the test proves nothing";
    auto stopped = std::async(std::launch::async, [&channel] { channel->stop(); });
    if (stopped.wait_for(3s) != std::future_status::ready)
    {
        ADD_FAILURE() << "IpcChannel::stop() still blocked after 3 s (d1-ipc-send stuck in a send)";
        std::_Exit(1); // the blocked thread would hang the test process
    }
    channel.reset();
    std::filesystem::remove_all(dir);
}

} // namespace
