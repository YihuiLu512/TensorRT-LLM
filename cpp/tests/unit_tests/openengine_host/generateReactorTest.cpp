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

// Generate data plane end to end inside one process: a gRPC client -> HostServices / GenerateRuntime -> IpcChannel
// (real ZeroMQ ipc:// sockets, HMAC frames, pickle) -> a fake rank0 that streams scripted LlmResponse batches back on
// lane 1. Covers V-09-style streams (max_tokens 1 / 33 / 128), cancellation (V-16), the stall watchdog (V-18,
// timeout shortened to 1 s), the queue bound, engine errors, the lane sentinel and the shutdown drain.

#include "fakeEngine.h"
#include "responseTreeUtils.h"

#include "tensorrt_llm/openengine_host/attach.h"
#include "tensorrt_llm/openengine_host/generateReactor.h"
#include "tensorrt_llm/openengine_host/hmacFrame.h"
#include "tensorrt_llm/openengine_host/hostServices.h"
#include "tensorrt_llm/openengine_host/ipcChannel.h"
#include "tensorrt_llm/openengine_host/pickle/decoder.h"
#include "tensorrt_llm/openengine_host/pickle/encoder.h"

#include "openengine/v1/openengine.grpc.pb.h"

#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>
#include <zmq.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <unistd.h>

namespace
{

using namespace tensorrt_llm::oehost;
namespace t = tensorrt_llm::oehost::test;
namespace oe = openengine::v1;
using namespace std::chrono_literals;

using t::fakeEncoder;
using t::FakeRank0;
using t::makeRequest;
using t::Mode;

struct StreamResult
{
    std::vector<oe::GenerateResponse> messages;
    grpc::Status status;
};

//! Every test runs with dispatch on d1-ipc-recv (parameter 0) and with two d1-dispatch threads (parameter 2).
class GenerateTest : public ::testing::TestWithParam<std::uint32_t>
{
protected:
    void start(GenerateConfig config = {}, std::chrono::microseconds tick = 1000us)
    {
        config.dispatchThreads = GetParam();
        char dirTemplate[] = "/tmp/d1w6-XXXXXX";
        ASSERT_NE(::mkdtemp(dirTemplate), nullptr);
        mDir = dirTemplate;
        mAttach.requestAddr = "ipc://" + mDir + "/request.sock";
        mAttach.resultAddrs = {"ipc://" + mDir + "/result_0.sock", "ipc://" + mDir + "/result_1.sock"};
        mAttach.hmacKey = std::string(32, '\0');
        for (auto& c : mAttach.hmacKey)
        {
            c = static_cast<char>(std::rand() & 0xff);
        }
        mAttach.frontendId = 1;
        mRuntime = std::make_unique<GenerateRuntime>(
            fakeEncoder(), ResponseDecoder(), [this](std::string pickle) { return mIpc->submit(std::move(pickle)); },
            config);
        mIpc = std::make_unique<IpcChannel>(
            mAttach, [this](pkl::Document&& batch) { mRuntime->onBatch(std::move(batch)); },
            [this] { mRuntime->onEngineDead(); });
        mIpc->start();
        mRank0 = std::make_unique<FakeRank0>(mAttach, tick);
        mRuntime->start();
        mServices = std::make_unique<HostServices>(mRuntime.get());
        mPort = mServices->start("127.0.0.1:0");
        grpc::ChannelArguments args;
        args.SetInt(GRPC_ARG_HTTP2_BDP_PROBE, 0);
        args.SetInt(GRPC_ARG_HTTP2_STREAM_LOOKAHEAD_BYTES, 1024);
        mChannel
            = grpc::CreateCustomChannel("127.0.0.1:" + std::to_string(mPort), grpc::InsecureChannelCredentials(), args);
        mStub = oe::Inference::NewStub(mChannel);
    }

    void TearDown() override
    {
        if (mServices)
        {
            mServices->shutdown(2000ms);
        }
        mServices.reset();
        if (mRuntime)
        {
            mRuntime->stop();
        }
        mRank0.reset();
        if (mIpc)
        {
            mIpc->stop();
        }
        mIpc.reset();
        mRuntime.reset();
        if (!mDir.empty())
        {
            std::filesystem::remove_all(mDir);
        }
    }

    StreamResult generate(oe::GenerateRequest const& req)
    {
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + 60s);
        auto reader = mStub->Generate(&ctx, req);
        StreamResult r;
        oe::GenerateResponse m;
        while (reader->Read(&m))
        {
            r.messages.push_back(m);
        }
        r.status = reader->Finish();
        return r;
    }

    template <typename Pred>
    bool waitFor(Pred pred, std::chrono::milliseconds timeout = 5000ms)
    {
        auto const deadline = std::chrono::steady_clock::now() + timeout;
        while (!pred())
        {
            if (std::chrono::steady_clock::now() > deadline)
            {
                return false;
            }
            std::this_thread::sleep_for(5ms);
        }
        return true;
    }

    std::string mDir;
    AttachConfig mAttach;
    std::unique_ptr<GenerateRuntime> mRuntime;
    std::unique_ptr<IpcChannel> mIpc;
    std::unique_ptr<FakeRank0> mRank0;
    std::unique_ptr<HostServices> mServices;
    int mPort = 0;
    std::shared_ptr<grpc::Channel> mChannel;
    std::unique_ptr<oe::Inference::Stub> mStub;
};

//! Token ids, finish reason and usage of one stream, checked against the fake engine's deterministic plan.
void expectNormalStream(StreamResult const& r, std::uint32_t maxTokens, std::uint32_t base, std::uint32_t perStep = 1)
{
    ASSERT_TRUE(r.status.ok()) << r.status.error_message();
    std::uint32_t const steps = (maxTokens + perStep - 1) / perStep;
    ASSERT_EQ(r.messages.size(), steps + 1); // E-08: the last step is a token event and a separate finished event
    std::uint32_t expect = base;
    for (std::uint32_t i = 0; i < steps; ++i)
    {
        auto const& m = r.messages[i];
        ASSERT_TRUE(m.has_token()) << m.ShortDebugString();
        EXPECT_FALSE(m.has_usage());
        for (auto const& tok : m.token().tokens())
        {
            EXPECT_EQ(tok.token_id(), expect++);
        }
    }
    EXPECT_EQ(expect, base + maxTokens);
    auto const& last = r.messages.back();
    ASSERT_TRUE(last.has_finished());
    EXPECT_EQ(last.finished().reason(), oe::FINISH_REASON_LENGTH);
    EXPECT_EQ(last.usage().prompt_tokens(), 2U);
    EXPECT_EQ(last.usage().completion_tokens(), maxTokens);
    EXPECT_EQ(last.usage().cached_prompt_tokens(), 3U);
}

TEST_P(GenerateTest, StreamsWithMaxTokens)
{
    start();
    for (std::uint32_t maxTokens : {1U, 33U, 128U})
    {
        SCOPED_TRACE(maxTokens);
        expectNormalStream(generate(makeRequest("m" + std::to_string(maxTokens), maxTokens, 1000)), maxTokens, 1000);
    }
    // Several tokens per step: same accounting.
    expectNormalStream(generate(makeRequest("multi", 33, 500, Mode::kNormal, 4)), 33, 500, 4);
}

TEST_P(GenerateTest, ConcurrentStreamsDoNotMix)
{
    GenerateConfig config;
    config.dispatchQueueFrames = 1; // with dispatch threads, d1-ipc-recv often waits for a free queue slot
    start(config);
    constexpr int kStreams = 64;
    std::vector<StreamResult> results(kStreams);
    std::vector<std::thread> clients;
    for (int i = 0; i < kStreams; ++i)
    {
        clients.emplace_back(
            [&, i]
            {
                std::uint32_t const maxTokens = 1 + (i * 37) % 128;
                results[i] = generate(makeRequest("c" + std::to_string(i), maxTokens, 10000U * (i + 1)));
            });
    }
    for (auto& c : clients)
    {
        c.join();
    }
    std::uint64_t messages = 0;
    for (int i = 0; i < kStreams; ++i)
    {
        SCOPED_TRACE(i);
        expectNormalStream(results[i], 1 + (i * 37) % 128, 10000U * (i + 1));
        messages += results[i].messages.size();
    }
    auto const& c = mRuntime->getCounters();
    EXPECT_TRUE(waitFor([&] { return mRuntime->liveStreams() == 0; }));
    // D-22 accounting: hr = requests the engine saw, hd = items it sent, hs = messages the clients read.
    EXPECT_EQ(c.hr.load(), static_cast<std::uint64_t>(kStreams));
    EXPECT_EQ(mRank0->requests(), c.hr.load());
    EXPECT_EQ(c.hd.load(), mRank0->itemsSent());
    EXPECT_EQ(c.hs.load(), messages);
    EXPECT_EQ(c.completed.load(), static_cast<std::uint64_t>(kStreams));
    EXPECT_EQ(mRuntime->getTable().size(), 0U);
    EXPECT_EQ(mRuntime->getTable().activeRequestIds(), 0U);
    EXPECT_EQ(mRank0->badFrames(), 0U);
}

TEST_P(GenerateTest, RejectionsBeforeSubmission)
{
    start();
    auto empty = generate(makeRequest("", 4, 1));
    EXPECT_EQ(empty.status.error_code(), grpc::StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(empty.status.error_message(), "request_id must be non-empty");
    auto rejected = generate(makeRequest("reject-1", 4, 1));
    EXPECT_EQ(rejected.status.error_code(), grpc::StatusCode::INVALID_ARGUMENT);
    EXPECT_TRUE(rejected.messages.empty());

    // A second stream with an active request id is refused; the first one is unaffected.
    grpc::ClientContext ctx;
    auto reader = mStub->Generate(&ctx, makeRequest("dup", 400, 1));
    oe::GenerateResponse first;
    ASSERT_TRUE(reader->Read(&first));
    auto dup = generate(makeRequest("dup", 4, 1));
    EXPECT_EQ(dup.status.error_code(), grpc::StatusCode::ALREADY_EXISTS);
    EXPECT_EQ(dup.status.error_message(), "request_id 'dup' is already active");
    std::size_t n = 1;
    oe::GenerateResponse m;
    while (reader->Read(&m))
    {
        ++n;
    }
    EXPECT_TRUE(reader->Finish().ok());
    EXPECT_EQ(n, 401U);
    EXPECT_TRUE(waitFor([&] { return mRuntime->getTable().activeRequestIds() == 0; }));
    expectNormalStream(generate(makeRequest("dup", 4, 1)), 4, 1); // the id is free again
    EXPECT_EQ(mRuntime->getCounters().rejected.load(), 3U);
}

TEST_P(GenerateTest, ClientCancelSendsCancellingRequest)
{
    start();
    grpc::ClientContext ctx;
    auto reader = mStub->Generate(&ctx, makeRequest("cancel-me", 1000000, 1));
    oe::GenerateResponse m;
    for (int i = 0; i < 3; ++i)
    {
        ASSERT_TRUE(reader->Read(&m));
    }
    auto const clientId = mRuntime->getTable().findRequestId("cancel-me");
    ASSERT_TRUE(clientId.has_value());
    ctx.TryCancel();
    while (reader->Read(&m))
    {
    }
    EXPECT_EQ(reader->Finish().error_code(), grpc::StatusCode::CANCELLED);
    EXPECT_TRUE(waitFor([&] { return mRank0->cancels().count(*clientId) == 1; }));
    // The engine's cancelled response clears the entry well before the grace period.
    EXPECT_TRUE(waitFor([&] { return mRuntime->getTable().size() == 0; }, 2000ms));
    EXPECT_EQ(mRuntime->getCounters().abortsClientCancel.load(), 1U);
    EXPECT_EQ(mRuntime->getCounters().cancelTimeouts.load(), 0U);
    expectNormalStream(generate(makeRequest("cancel-me", 2, 7)), 2, 7); // request id released
}

TEST_P(GenerateTest, CancelGracePeriodDropsSilentRequests)
{
    GenerateConfig config;
    config.cancelGrace = 300ms;
    start(config);
    grpc::ClientContext ctx;
    auto reader = mStub->Generate(&ctx, makeRequest("silent", 1000000, 1, Mode::kIgnoreCancel));
    oe::GenerateResponse m;
    ASSERT_TRUE(reader->Read(&m));
    ctx.TryCancel();
    while (reader->Read(&m))
    {
    }
    (void) reader->Finish();
    EXPECT_TRUE(waitFor([&] { return mRuntime->getTable().size() == 0; }, 3000ms));
    EXPECT_EQ(mRuntime->getCounters().cancelTimeouts.load(), 1U);
    // The engine keeps streaming into the dropped entry.
    EXPECT_TRUE(waitFor([&] { return mRuntime->getCounters().lateResponses.load() > 0; }));
}

TEST_P(GenerateTest, ControlAbortEndsWithCancelledEvent)
{
    start();
    grpc::ClientContext ctx;
    auto reader = mStub->Generate(&ctx, makeRequest("abort-me", 1000000, 1));
    oe::GenerateResponse m;
    ASSERT_TRUE(reader->Read(&m));
    EXPECT_TRUE(mRuntime->abortRequest("abort-me"));
    EXPECT_FALSE(mRuntime->abortRequest("unknown"));
    oe::GenerateResponse last;
    while (reader->Read(&m))
    {
        last = m;
    }
    EXPECT_TRUE(reader->Finish().ok());
    ASSERT_TRUE(last.has_finished());
    EXPECT_EQ(last.finished().reason(), oe::FINISH_REASON_CANCELLED);
    EXPECT_TRUE(last.has_usage());
}

TEST_P(GenerateTest, EngineErrorEndsStreamAndAbortsRequest)
{
    start();
    auto r = generate(makeRequest("err", 10, 1, Mode::kError));
    ASSERT_TRUE(r.status.ok());
    ASSERT_EQ(r.messages.size(), 1U);
    auto const& e = r.messages[0];
    ASSERT_TRUE(e.has_error());
    EXPECT_EQ(e.error().code(), oe::ERROR_CODE_INTERNAL);
    EXPECT_EQ(e.error().message(), "boom");
    EXPECT_FALSE(e.error().retryable());
    EXPECT_EQ(e.usage().completion_tokens(), 0U);
    EXPECT_TRUE(waitFor([&] { return mRank0->cancels().size() == 1; })); // the Python host aborts here too
    EXPECT_EQ(mRuntime->getCounters().engineErrors.load(), 1U);
}

//! V-18 with a 1 s timeout: a client that stops reading gets, once it reads again, the message that was stuck and
//! then a retryable OVERLOADED error; the engine request is cancelled; a concurrent stream is unaffected.
TEST_P(GenerateTest, SlowReaderWatchdog)
{
    GenerateConfig config;
    config.stallTimeout = 1000ms;
    config.maxQueuedMessages = 1000000; // only the watchdog may end this stream
    start(config);
    grpc::ClientContext ctx;
    auto reader = mStub->Generate(&ctx, makeRequest("slow", 50000000, 1, Mode::kNormal, 64));
    oe::GenerateResponse m;
    ASSERT_TRUE(reader->Read(&m));
    auto const clientId = mRuntime->getTable().findRequestId("slow");
    ASSERT_TRUE(clientId.has_value());
    auto const t0 = std::chrono::steady_clock::now();
    EXPECT_TRUE(waitFor([&] { return mRuntime->getCounters().stalls.load() == 1; }, 10000ms));
    auto const stallAfter = std::chrono::steady_clock::now() - t0;
    EXPECT_GE(stallAfter, 1000ms);
    EXPECT_TRUE(waitFor([&] { return mRank0->cancels().count(*clientId) == 1; }));
    // The id is released at once (E-10), and other streams keep working while the slow one is stuck.
    EXPECT_FALSE(mRuntime->getTable().findRequestId("slow").has_value());
    expectNormalStream(generate(makeRequest("fast", 33, 9)), 33, 9);

    std::vector<oe::GenerateResponse> rest;
    while (reader->Read(&m))
    {
        rest.push_back(m);
    }
    EXPECT_TRUE(reader->Finish().ok());
    ASSERT_FALSE(rest.empty());
    auto const& e = rest.back();
    ASSERT_TRUE(e.has_error()) << e.ShortDebugString();
    EXPECT_EQ(e.error().code(), oe::ERROR_CODE_OVERLOADED);
    EXPECT_TRUE(e.error().retryable());
    EXPECT_EQ(e.error().message(), "response consumer stalled");
    for (std::size_t i = 0; i + 1 < rest.size(); ++i)
    {
        EXPECT_TRUE(rest[i].has_token()); // nothing but already-written tokens before the error
    }
    std::printf("stall detected after %lld ms; %zu messages after the first\n",
        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(stallAfter).count()), rest.size());
}

TEST_P(GenerateTest, QueueBoundOverloadsStream)
{
    GenerateConfig config;
    config.stallTimeout = 60000ms;
    config.maxQueuedMessages = 16;
    start(config);
    grpc::ClientContext ctx;
    auto reader = mStub->Generate(&ctx, makeRequest("backlog", 50000000, 1, Mode::kNormal, 64));
    oe::GenerateResponse m;
    ASSERT_TRUE(reader->Read(&m));
    EXPECT_TRUE(waitFor([&] { return mRuntime->getCounters().abortsQueueFull.load() == 1; }, 10000ms));
    oe::GenerateResponse last;
    while (reader->Read(&m))
    {
        last = m;
    }
    EXPECT_TRUE(reader->Finish().ok());
    ASSERT_TRUE(last.has_error());
    EXPECT_EQ(last.error().code(), oe::ERROR_CODE_OVERLOADED);
    EXPECT_LE(mRuntime->getCounters().maxQueueDepth.load(), 16U);
    EXPECT_EQ(mRuntime->getCounters().stalls.load(), 0U);
}

TEST_P(GenerateTest, EngineSentinelEndsEveryStream)
{
    start();
    std::vector<std::unique_ptr<grpc::ClientContext>> ctxs;
    std::vector<std::unique_ptr<grpc::ClientReader<oe::GenerateResponse>>> readers;
    oe::GenerateResponse m;
    for (int i = 0; i < 3; ++i)
    {
        ctxs.push_back(std::make_unique<grpc::ClientContext>());
        readers.push_back(mStub->Generate(ctxs.back().get(), makeRequest("dead" + std::to_string(i), 1000000, 1)));
        ASSERT_TRUE(readers.back()->Read(&m));
    }
    mRank0->sendSentinel();
    for (auto& reader : readers)
    {
        oe::GenerateResponse last;
        while (reader->Read(&m))
        {
            last = m;
        }
        EXPECT_TRUE(reader->Finish().ok());
        ASSERT_TRUE(last.has_error());
        EXPECT_EQ(last.error().code(), oe::ERROR_CODE_INTERNAL);
        EXPECT_FALSE(last.error().retryable());
    }
    EXPECT_TRUE(mRuntime->isEngineDead());
    EXPECT_EQ(mRuntime->getCounters().abortsEngineDead.load(), 3U);
    EXPECT_EQ(generate(makeRequest("after", 1, 1)).status.error_code(), grpc::StatusCode::INTERNAL);
}

TEST_P(GenerateTest, DrainCancelsInFlightRequests)
{
    start();
    grpc::ClientContext ctx;
    auto reader = mStub->Generate(&ctx, makeRequest("drain", 1000000, 1));
    oe::GenerateResponse m;
    ASSERT_TRUE(reader->Read(&m));
    mRuntime->beginDrain();
    EXPECT_TRUE(mRuntime->waitDrained(std::chrono::steady_clock::now() + 3000ms));
    oe::GenerateResponse last;
    while (reader->Read(&m))
    {
        last = m;
    }
    EXPECT_TRUE(reader->Finish().ok());
    ASSERT_TRUE(last.has_finished());
    EXPECT_EQ(last.finished().reason(), oe::FINISH_REASON_CANCELLED);
    EXPECT_EQ(generate(makeRequest("late", 1, 1)).status.error_code(), grpc::StatusCode::UNAVAILABLE);
}

TEST_P(GenerateTest, UnansweredDrainEndsStreamsWithInternal)
{
    // The drain's cancellations never reach rank0, as when it died: main ends what is left like the lane sentinel.
    GenerateConfig config;
    config.dropCancels = true;
    start(config);
    grpc::ClientContext ctx;
    auto reader = mStub->Generate(&ctx, makeRequest("silent", 1000000, 1));
    oe::GenerateResponse m;
    ASSERT_TRUE(reader->Read(&m));
    mRuntime->beginDrain();
    EXPECT_FALSE(mRuntime->waitDrained(std::chrono::steady_clock::now() + 300ms));
    EXPECT_EQ(mRuntime->getTable().size(), 1U);
    mRuntime->onEngineDead();
    EXPECT_EQ(mRuntime->getTable().size(), 0U);
    oe::GenerateResponse last;
    while (reader->Read(&m))
    {
        last = m;
    }
    EXPECT_TRUE(reader->Finish().ok());
    ASSERT_TRUE(last.has_error());
    EXPECT_EQ(last.error().code(), oe::ERROR_CODE_INTERNAL);
    EXPECT_EQ(mRuntime->getCounters().abortsEngineDead.load(), 1U);
}

INSTANTIATE_TEST_SUITE_P(Dispatch, GenerateTest, ::testing::Values(0U, 2U),
    [](::testing::TestParamInfo<std::uint32_t> const& info)
    { return info.param == 0 ? std::string("OnRecvThread") : "Threads" + std::to_string(info.param); });

} // namespace
