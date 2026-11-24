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

//! Adapter direction of the conformance suite (report 12 §3.7): the suite plays the core and drives the adapter
//! under test through its table, with a recording sink and host. Rules: B-1..B-10 (§3.4), A-1..A-8 (§3.5), the K-4
//! reentrancy promise and struct_size evolution. Every test runs against any adapter .so (--adapter).

#include "adapterHarness.h"
#include "elfInfo.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <thread>

namespace oeh::conformance
{
namespace
{

using Clock = std::chrono::steady_clock;

std::int64_t msSince(Clock::time_point t0)
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
}

void expectNoViolations(Session& s)
{
    EXPECT_EQ(s.sink.violations.size(), 0u) << "sink:" << s.sink.violations.summary();
    EXPECT_EQ(s.host.violations.size(), 0u) << "host:" << s.host.violations.summary();
}

std::vector<std::uint64_t> submitMany(Session& s, int n, std::uint32_t maxTokens)
{
    std::vector<std::uint64_t> handles;
    auto const request = makeRequest(maxTokens);
    for (int i = 0; i < n; ++i)
    {
        auto const o = s.generate(request);
        EXPECT_TRUE(o.ok()) << "prepare " << o.prepareCode << " submit " << o.submitCode << ": " << o.error;
        if (o.ok())
        {
            handles.push_back(o.handle);
        }
    }
    return handles;
}

void expectEachEndsOnce(Session& s, std::vector<std::uint64_t> const& handles)
{
    ASSERT_TRUE(s.sink.waitTerminal(handles, params().terminalTimeoutMs))
        << "not every stream got a terminal event within " << params().terminalTimeoutMs << " ms";
    for (auto const h : handles)
    {
        auto const r = s.sink.record(h);
        ASSERT_TRUE(r.has_value()) << "handle " << h;
        EXPECT_EQ(r->terminals, 1u) << "handle " << h << " (B-3)";
        EXPECT_EQ(r->afterTerminal, 0u) << "handle " << h << " (B-3)";
    }
}

class AdapterTest : public testing::Test
{
protected:
    void SetUp() override
    {
        if (library().create == nullptr)
        {
            GTEST_FAIL() << "cannot load the adapter: " << library().error;
        }
    }
};

// ---------- Loading and the table (A-5, A-6, A-8, K-1) ----------

TEST_F(AdapterTest, ExportsOnlyTheCreateSymbol)
{
    std::string error;
    auto const elf = readElf(params().adapterPath, error);
    ASSERT_TRUE(elf.has_value()) << error;
    std::vector<std::string> extra;
    for (auto const& name : elf->exported)
    {
        if (name != OEH_ADAPTER_CREATE_SYMBOL && name != "_init" && name != "_fini")
        {
            extra.push_back(name);
        }
    }
    EXPECT_NE(std::find(elf->exported.begin(), elf->exported.end(), OEH_ADAPTER_CREATE_SYMBOL), elf->exported.end());
    std::string list;
    for (std::size_t i = 0; i < extra.size() && i < 20; ++i)
    {
        list += "\n  " + extra[i];
    }
    EXPECT_TRUE(extra.empty()) << extra.size() << " other exported symbols (A-6):" << list;
}

TEST_F(AdapterTest, DoesNotLinkGrpc)
{
    std::string error;
    auto const elf = readElf(params().adapterPath, error);
    ASSERT_TRUE(elf.has_value()) << error;
    for (auto const& lib : elf->needed)
    {
        EXPECT_EQ(lib.find("grpc"), std::string::npos) << "DT_NEEDED " << lib << " (A-6: adapters do not link gRPC)";
    }
}

TEST_F(AdapterTest, TableIsComplete)
{
    Session s;
    std::string error;
    ASSERT_TRUE(s.create(error)) << error;
    auto const* a = s.adapter();
    EXPECT_EQ(a->abi_major, static_cast<std::uint32_t>(OEH_ABI_MAJOR));
    ASSERT_NE(a->name, nullptr);
    ASSERT_NE(a->version, nullptr);
    EXPECT_GT(std::string(a->name).size(), 0u);
    EXPECT_GT(std::string(a->version).size(), 0u);
    if (!params().expectName.empty())
    {
        EXPECT_EQ(std::string(a->name), params().expectName);
    }
    EXPECT_NE(a->start, nullptr);
    EXPECT_NE(a->on_serving, nullptr);
    EXPECT_NE(a->prepare, nullptr);
    EXPECT_NE(a->submit, nullptr);
    EXPECT_NE(a->discard, nullptr);
    EXPECT_NE(a->cancel, nullptr);
    EXPECT_NE(a->control, nullptr);
    EXPECT_NE(a->stats, nullptr);
    EXPECT_NE(a->release, nullptr);
    EXPECT_NE(a->quiesce, nullptr);
    EXPECT_NE(a->stop, nullptr);
    EXPECT_NE(a->destroy, nullptr);
    std::printf("[ ADAPTER  ] name=%s version=%s abi=%u.%u struct_size=%u\n", a->name, a->version, a->abi_major,
        a->abi_minor, a->struct_size);
}

TEST_F(AdapterTest, RejectsAnotherAbiMajor)
{
    MockHost host;
    auto const& cfg = params().adapterConfig;
    for (std::uint32_t major : {0u, static_cast<std::uint32_t>(OEH_ABI_MAJOR + 1)})
    {
        oeh_bytes err{};
        auto const* a = library().create(
            major, oeh_bytes{reinterpret_cast<std::uint8_t const*>(cfg.data()), cfg.size()}, host.table(), &err);
        EXPECT_EQ(a, nullptr) << "abi_major " << major << " accepted (A-5)";
        EXPECT_GT(err.len, 0u) << "no reason for refusing abi_major " << major;
        if (a != nullptr)
        {
            a->destroy(a->self);
        }
    }
}

TEST_F(AdapterTest, RejectsMalformedConfig)
{
    Session::Options o;
    o.config = "{\"this is not\": json";
    Session s(o);
    std::string error;
    EXPECT_FALSE(s.create(error)) << "a malformed JSON config was accepted";
    EXPECT_FALSE(error.empty());
}

TEST_F(AdapterTest, CreateThenDestroyWithoutStart)
{
    for (int i = 0; i < 3; ++i)
    {
        Session s;
        std::string error;
        ASSERT_TRUE(s.create(error)) << error;
        s.destroyOnly();
        EXPECT_EQ(s.sink.batches.load(), 0u);
        expectNoViolations(s);
    }
}

TEST_F(AdapterTest, InstancesAreIndependent)
{
    // Two adapters in one process with the same handle values: each sink sees only its own streams.
    Session a;
    Session b;
    ASSERT_NO_FATAL_FAILURE(a.open());
    ASSERT_NO_FATAL_FAILURE(b.open());
    auto const ha = submitMany(a, 8, params().maxTokens);
    auto const hb = submitMany(b, 8, params().maxTokens);
    ASSERT_EQ(ha, hb);
    expectEachEndsOnce(a, ha);
    expectEachEndsOnce(b, hb);
    a.shutdown();
    b.shutdown();
    expectNoViolations(a);
    expectNoViolations(b);
}

// ---------- Lifecycle (§3.3, K-1) ----------

TEST_F(AdapterTest, StartServeQuiesceStop)
{
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    auto const handles = submitMany(s, 4, params().maxTokens);
    expectEachEndsOnce(s, handles);
    s.shutdown();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    EXPECT_EQ(s.sink.afterStop.load(), 0u) << "callbacks after stop() returned";
    expectNoViolations(s);
}

TEST_F(AdapterTest, StopWithStreamsInFlight)
{
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    auto const handles = submitMany(s, 16, params().longMaxTokens);
    ASSERT_FALSE(handles.empty());
    ASSERT_TRUE(s.sink.waitEvents(handles.front(), 1, params().terminalTimeoutMs));
    s.shutdown(); // stop() with open streams: returns, and no callback follows
    auto const batches = s.sink.batches.load();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    EXPECT_EQ(s.sink.batches.load(), batches);
    EXPECT_EQ(s.sink.afterStop.load(), 0u) << "callbacks after stop() returned";
    expectNoViolations(s);
}

// ---------- Requests (B-1, B-3, B-6..B-9, A-3, A-4) ----------

TEST_F(AdapterTest, EachSubmittedHandleEndsExactlyOnce)
{
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    constexpr int kThreads = 8;
    constexpr int kPerThread = 16;
    std::vector<std::vector<std::uint64_t>> perThread(kThreads);
    std::vector<std::vector<std::uint32_t>> prompts(kThreads);
    std::vector<std::thread> threads;
    auto const request = makeRequest(params().maxTokens);
    for (int t = 0; t < kThreads; ++t)
    {
        threads.emplace_back(
            [&, t]
            {
                for (int i = 0; i < kPerThread; ++i)
                {
                    auto const o = s.generate(request);
                    if (o.ok())
                    {
                        perThread[t].push_back(o.handle);
                        prompts[t].push_back(o.promptTokens);
                    }
                }
            });
    }
    for (auto& t : threads)
    {
        t.join();
    }
    std::vector<std::uint64_t> handles;
    for (int t = 0; t < kThreads; ++t)
    {
        handles.insert(handles.end(), perThread[t].begin(), perThread[t].end());
        for (auto const p : prompts[t])
        {
            EXPECT_EQ(p, params().promptLen) << "prompt_tokens of a token-id request (B-9)";
        }
    }
    ASSERT_EQ(handles.size(), static_cast<std::size_t>(kThreads * kPerThread)) << "some concurrent requests failed";
    expectEachEndsOnce(s, handles);
    for (auto const h : handles)
    {
        auto const r = s.sink.record(h);
        ASSERT_TRUE(r.has_value());
        EXPECT_TRUE(r->finish == OEH_FINISH_STOP || r->finish == OEH_FINISH_LENGTH)
            << "handle " << h << " ended with finish " << int(r->finish) << " " << r->errMessage;
        EXPECT_GT(r->tokens.size(), 0u) << "handle " << h << " ended without a token";
    }
    s.shutdown();
    EXPECT_EQ(s.sink.unknownHandleEvents.load(), 0u);
    EXPECT_EQ(s.sink.concurrentDelivery.load(), 0u);
    expectNoViolations(s);
}

TEST_F(AdapterTest, HandlesAreNotAssumedDense)
{
    Session::Options o;
    o.firstHandle = (std::uint64_t{1} << 32) + 7;
    Session s(o);
    ASSERT_NO_FATAL_FAILURE(s.open());
    std::vector<std::uint64_t> handles;
    auto const request = makeRequest(params().maxTokens);
    for (int i = 0; i < 8; ++i)
    {
        s.nextHandle(); // a gap, as when the core rejects a request after allocating its handle
        auto const g = s.generate(request);
        ASSERT_TRUE(g.ok()) << g.error;
        handles.push_back(g.handle);
    }
    expectEachEndsOnce(s, handles);
    s.shutdown();
    EXPECT_EQ(s.sink.unknownHandleEvents.load(), 0u) << "events with handles the core did not give (B-1)";
    expectNoViolations(s);
}

TEST_F(AdapterTest, PrepareRejectsMalformedRequest)
{
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    std::string const garbage = "\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff";
    auto const o = s.generate(garbage);
    EXPECT_NE(o.prepareCode, 0) << "a malformed GenerateRequest was accepted";
    EXPECT_GE(o.prepareCode, 1);
    EXPECT_LE(o.prepareCode, 16) << "not a gRPC status code";
    EXPECT_FALSE(o.error.empty()) << "no text for the client (B-7)";
    s.shutdown();
    expectNoViolations(s);
}

TEST_F(AdapterTest, DiscardedRequestsNeverRun)
{
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    auto const request = makeRequest(params().maxTokens);
    std::vector<std::uint64_t> discarded;
    for (int i = 0; i < 8; ++i)
    {
        auto const h = s.nextHandle();
        void* prepared = nullptr;
        std::uint32_t prompt = 0;
        oeh_bytes err{};
        auto const* a = s.adapter();
        ASSERT_EQ(
            a->prepare(a->self, h, oeh_bytes{reinterpret_cast<std::uint8_t const*>(request.data()), request.size()},
                oeh_bytes{}, &prompt, &prepared, &err),
            0);
        a->discard(a->self, prepared);
        discarded.push_back(h);
    }
    auto const after = submitMany(s, 4, params().maxTokens);
    expectEachEndsOnce(s, after);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    for (auto const h : discarded)
    {
        auto const r = s.sink.record(h);
        EXPECT_TRUE(!r.has_value() || r->events == 0) << "discarded handle " << h << " ran (B-7)";
    }
    s.shutdown();
    expectNoViolations(s);
}

TEST_F(AdapterTest, ConcurrentPrepareAndDiscard)
{
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    auto const request = makeRequest(params().maxTokens);
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 16; ++t)
    {
        threads.emplace_back(
            [&]
            {
                auto const* a = s.adapter();
                for (int i = 0; i < 64; ++i)
                {
                    void* prepared = nullptr;
                    std::uint32_t prompt = 0;
                    oeh_bytes err{};
                    if (a->prepare(a->self, s.nextHandle(),
                            oeh_bytes{reinterpret_cast<std::uint8_t const*>(request.data()), request.size()},
                            oeh_bytes{}, &prompt, &prepared, &err)
                        != 0)
                    {
                        failures.fetch_add(1);
                        continue;
                    }
                    a->discard(a->self, prepared);
                }
            });
    }
    for (auto& t : threads)
    {
        t.join();
    }
    EXPECT_EQ(failures.load(), 0) << "prepare failed under concurrency (A-3)";
    s.shutdown();
    EXPECT_EQ(s.sink.events.load(), 0u) << "prepared-then-discarded requests produced events";
    expectNoViolations(s);
}

TEST_F(AdapterTest, RequestPathDoesNotBlock)
{
    // prepare / submit / cancel / discard run on gRPC and dispatch threads and must not block (A-4), also while the
    // engine is busy with other streams.
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    auto const longs = submitMany(s, 32, params().longMaxTokens);
    auto const request = makeRequest(params().maxTokens);
    std::int64_t worst = 0;
    std::vector<std::uint64_t> handles;
    for (int i = 0; i < 64; ++i)
    {
        auto const t0 = Clock::now();
        auto const o = s.generate(request);
        worst = std::max(worst, msSince(t0));
        ASSERT_TRUE(o.ok()) << o.error;
        handles.push_back(o.handle);
    }
    for (auto const h : longs)
    {
        auto const t0 = Clock::now();
        s.cancel(h);
        worst = std::max(worst, msSince(t0));
    }
    EXPECT_LE(worst, params().nonBlockingMs) << "a request-path call took " << worst << " ms";
    expectEachEndsOnce(s, handles);
    expectEachEndsOnce(s, longs);
    s.shutdown();
    expectNoViolations(s);
}

TEST_F(AdapterTest, MetadataIsAccepted)
{
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    auto const md = encodeMetadata({{"traceparent", "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"},
        {"tracestate", "vendor=1"}, {"x-request-id", "conformance"}, {"user-agent", "oeh-conformance"}});
    auto const o = s.generate(makeRequest(params().maxTokens), md);
    ASSERT_TRUE(o.ok()) << o.error;
    expectEachEndsOnce(s, {o.handle});
    s.shutdown();
    expectNoViolations(s);
}

// ---------- Cancellation (B-4, K-3, K-4) ----------

TEST_F(AdapterTest, CancelEndsRunningStreams)
{
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    auto const handles = submitMany(s, 16, params().longMaxTokens);
    for (auto const h : handles)
    {
        ASSERT_TRUE(s.sink.waitEvents(h, 1, params().terminalTimeoutMs)) << "no first event for " << h;
    }
    for (auto const h : handles)
    {
        EXPECT_EQ(s.cancel(h), 0) << "cancel of a running stream was refused";
        s.cancel(h); // idempotent (B-4): a second call is harmless
    }
    expectEachEndsOnce(s, handles);
    int cancelled = 0;
    for (auto const h : handles)
    {
        auto const r = s.sink.record(h);
        cancelled += r->finish == OEH_FINISH_CANCELLED ? 1 : 0;
        EXPECT_NE(r->finish, OEH_FINISH_ERROR) << r->errMessage;
    }
    EXPECT_GT(cancelled, 0) << "no long stream ended as CANCELLED";
    s.shutdown();
    expectNoViolations(s);
}

TEST_F(AdapterTest, CancelRightAfterSubmit)
{
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    auto const request = makeRequest(params().longMaxTokens);
    std::vector<std::uint64_t> handles;
    for (int i = 0; i < 32; ++i)
    {
        auto const o = s.generate(request);
        ASSERT_TRUE(o.ok()) << o.error;
        s.cancel(o.handle);
        handles.push_back(o.handle);
    }
    expectEachEndsOnce(s, handles);
    s.shutdown();
    expectNoViolations(s);
}

TEST_F(AdapterTest, CancelAfterTerminalIsHarmless)
{
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    auto const handles = submitMany(s, 4, params().maxTokens);
    expectEachEndsOnce(s, handles);
    auto const events = s.sink.events.load();
    for (auto const h : handles)
    {
        s.cancel(h); // races the core's own bookkeeping in real life (K-3): must stay harmless
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    EXPECT_EQ(s.sink.events.load(), events) << "cancel of an ended stream produced events";
    s.shutdown();
    expectNoViolations(s);
}

TEST_F(AdapterTest, AbortAllFromSeveralThreads)
{
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    auto const handles = submitMany(s, 64, params().longMaxTokens);
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t)
    {
        threads.emplace_back(
            [&, t]
            {
                for (std::size_t i = t; i < handles.size(); i += 4)
                {
                    s.cancel(handles[i]);
                }
            });
    }
    for (auto& t : threads)
    {
        t.join();
    }
    expectEachEndsOnce(s, handles);
    s.shutdown();
    expectNoViolations(s);
}

TEST_F(AdapterTest, ReentrantCancelFromOnEvents)
{
    // K-4: with zero dispatch threads the core dispatches on the adapter's thread, inside on_events, and its overload
    // handling cancels there. The adapter's cancel must neither block nor deadlock on a lock held around on_events.
    Session s;
    std::mutex mutex;
    std::vector<std::uint64_t> live;
    std::atomic<std::uint64_t> reentrant{0};
    s.sink.onEventHook = [&](std::uint64_t h, std::uint8_t finish, std::uint32_t, bool)
    {
        if (finish != OEH_FINISH_NONE)
        {
            return;
        }
        std::uint64_t partner = 0;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!live.empty())
            {
                partner = live[h % live.size()];
            }
        }
        s.cancel(h);
        if (partner != 0 && partner != h)
        {
            s.cancel(partner);
        }
        reentrant.fetch_add(1);
    };
    ASSERT_NO_FATAL_FAILURE(s.open());
    std::vector<std::uint64_t> handles;
    runWithDeadline("reentrant cancel scenario", params().terminalTimeoutMs * 2,
        [&]
        {
            auto const request = makeRequest(params().longMaxTokens);
            for (int i = 0; i < 32; ++i)
            {
                auto const o = s.generate(request);
                if (o.ok())
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    live.push_back(o.handle);
                    handles.push_back(o.handle);
                }
            }
            s.sink.waitTerminal(handles, params().terminalTimeoutMs);
        });
    ASSERT_EQ(handles.size(), 32u);
    expectEachEndsOnce(s, handles);
    EXPECT_GT(reentrant.load(), 0u) << "the scenario never cancelled from inside on_events";
    s.shutdown();
    expectNoViolations(s);
}

// ---------- Backpressure (B-5) ----------

TEST_F(AdapterTest, BlockedSinkDoesNotBlockTheRequestPath)
{
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    s.sink.blockNextMs.store(1500);
    auto const a = s.generate(makeRequest(params().longMaxTokens));
    ASSERT_TRUE(a.ok()) << a.error;
    auto const t0 = Clock::now();
    while (!s.sink.blocking.load() && msSince(t0) < params().terminalTimeoutMs)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(s.sink.blocking.load()) << "on_events never ran";
    auto t1 = Clock::now();
    auto const b = s.generate(makeRequest(params().longMaxTokens));
    auto const submitMs = msSince(t1);
    ASSERT_TRUE(b.ok()) << b.error;
    t1 = Clock::now();
    s.cancel(a.handle);
    s.cancel(b.handle);
    auto const cancelMs = msSince(t1);
    EXPECT_TRUE(s.sink.blocking.load()) << "the block ended before the calls were timed; raise the block";
    EXPECT_LE(submitMs, params().nonBlockingMs) << "prepare + submit waited for the blocked on_events (B-5, A-4)";
    EXPECT_LE(cancelMs, params().nonBlockingMs) << "cancel waited for the blocked on_events (B-5, K-4)";
    expectEachEndsOnce(s, {a.handle, b.handle});
    s.shutdown();
    expectNoViolations(s);
}

// ---------- Control and stats ----------

namespace
{

struct DoneRecord
{
    std::atomic<int> calls{0};
    std::atomic<int> status{-1};
};

void onDone(void* ctx, int status, oeh_bytes, oeh_bytes)
{
    auto* d = static_cast<DoneRecord*>(ctx);
    d->status.store(status);
    d->calls.fetch_add(1);
}

std::int64_t unixNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

} // namespace

TEST_F(AdapterTest, ControlCallsCompleteExactlyOnce)
{
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    // Records outlive the test: a done that comes late must not touch freed memory.
    static std::vector<std::unique_ptr<DoneRecord>> keep;
    for (char const* method : {OEH_CONTROL_GET_SERVER_INFO, OEH_CONTROL_GET_MODEL_INFO, OEH_CONTROL_GET_LOAD,
             OEH_CONTROL_HEALTH, OEH_CONTROL_GET_KV_EVENT_SOURCES, "NoSuchMethod"})
    {
        keep.push_back(std::make_unique<DoneRecord>());
        auto* d = keep.back().get();
        auto const* a = s.adapter();
        auto const t0 = Clock::now();
        int const rc = a->control(a->self, method, oeh_bytes{}, unixNs() + 5'000'000'000LL, &onDone, d);
        EXPECT_LE(msSince(t0), params().nonBlockingMs) << method << ": control blocked (it completes through done)";
        if (rc != 0)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            EXPECT_EQ(d->calls.load(), 0) << method << ": done called although control returned " << rc;
            std::printf("[ CONTROL  ] %s: not handled (%d)\n", method, rc);
            continue;
        }
        auto const t1 = Clock::now();
        while (d->calls.load() == 0 && msSince(t1) < params().terminalTimeoutMs)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        EXPECT_EQ(d->calls.load(), 1) << method << ": done must be called exactly once";
        EXPECT_GE(d->status.load(), 0);
        EXPECT_LE(d->status.load(), 16) << method << ": not a gRPC status code";
        std::printf("[ CONTROL  ] %s: handled, status %d\n", method, d->status.load());
    }
    s.shutdown();
    expectNoViolations(s);
}

TEST_F(AdapterTest, StatsAreJsonObjects)
{
    Session s;
    std::string error;
    ASSERT_TRUE(s.create(error)) << error;
    auto check = [&](char const* when)
    {
        for (int kind : {OEH_STATS_SAMPLE, OEH_STATS_META})
        {
            auto const* a = s.adapter();
            oeh_bytes json{};
            if (a->stats(a->self, kind, &json) != 0)
            {
                continue;
            }
            ASSERT_TRUE(json.data != nullptr || json.len == 0);
            std::string const text(reinterpret_cast<char const*>(json.data), json.len);
            auto const parsed = nlohmann::json::parse(text, nullptr, false);
            EXPECT_TRUE(!parsed.is_discarded() && parsed.is_object())
                << when << " stats kind " << kind << " is not a JSON object: " << text;
            a->release(a->self, json);
        }
    };
    check("before start");
    ASSERT_EQ(s.start(error), 0) << error;
    auto const handles = submitMany(s, 4, params().maxTokens);
    expectEachEndsOnce(s, handles);
    check("after requests");
    s.shutdown();
    expectNoViolations(s);
}

// ---------- struct_size evolution (A-5) ----------

//! allowRefusal: an adapter may refuse a table older than it needs (create returns NULL, or start fails, with an
//! error text) instead of running without the missing fields; what it must never do is call through them.
void runShortTraffic(Session& s, bool allowRefusal = false)
{
    std::string error;
    bool const created = s.create(error);
    int const rc = created ? s.start(error) : -1;
    if (!created || rc != 0)
    {
        if (!allowRefusal)
        {
            FAIL() << error;
        }
        EXPECT_FALSE(error.empty()) << "refused without an error text";
        std::printf("[ STRUCT   ] refused: %s\n", error.c_str());
        expectNoViolations(s);
        return;
    }
    auto const handles = submitMany(s, 8, params().maxTokens);
    expectEachEndsOnce(s, handles);
    auto const longs = submitMany(s, 4, params().longMaxTokens);
    for (auto const h : longs)
    {
        s.cancel(h);
    }
    expectEachEndsOnce(s, longs);
    s.shutdown();
    expectNoViolations(s);
}

TEST_F(AdapterTest, OlderSinkWithoutHealthAndGone)
{
    Session::Options o;
    o.sinkStructSize = offsetof(oeh_sink, on_health); // a v1.0 draft sink: on_events and on_engine_dead only
    Session s(o);
    runShortTraffic(s, /*allowRefusal=*/true);
}

TEST_F(AdapterTest, OlderHostWithoutCallUnary)
{
    Session::Options o;
    o.hostStructSize = offsetof(oeh_host, call_unary); // log, register_thread, inject_point, now_ns only
    Session s(o);
    runShortTraffic(s, /*allowRefusal=*/true);
}

TEST_F(AdapterTest, NewerSinkAndHost)
{
    Session::Options o;
    o.sinkStructSize = sizeof(oeh_sink) + 64; // fields of a later minor version, zero
    o.hostStructSize = sizeof(oeh_host) + 64;
    Session s(o);
    runShortTraffic(s);
}

// ---------- Threads (A-3, A-7) ----------

TEST_F(AdapterTest, CallbacksComeFromRegisteredThreads)
{
    Session s;
    ASSERT_NO_FATAL_FAILURE(s.open());
    auto const handles = submitMany(s, 16, params().maxTokens);
    expectEachEndsOnce(s, handles);
    s.shutdown();
    EXPECT_EQ(s.sink.unregisteredThreadCalls.load(), 0u) << "on_events from threads not named by register_thread";
    auto const names = s.host.threadNames();
    EXPECT_FALSE(names.empty()) << "the adapter registered no thread (A-7)";
    std::string list;
    for (auto const& n : names)
    {
        list += " " + n;
    }
    std::printf("[ THREADS  ]%s\n", list.c_str());
    expectNoViolations(s);
}

// ---------- Engine death (B-3 exception, B-10) ----------

TEST_F(AdapterTest, EngineDeathIsReportedOnceAndEndsDelivery)
{
    bool const byFixture = activeFixture() != nullptr && activeFixture()->supportsEngineDeath();
    if (params().deathConfig.empty() && !byFixture)
    {
        GTEST_SKIP() << "no --death-config for this adapter and no fixture that kills its engine";
    }
    Session::Options o;
    o.config = params().deathConfig; // empty: the adapter's config, the fixture kills the engine side
    o.engineDeath = byFixture;
    Session s(o);
    ASSERT_NO_FATAL_FAILURE(s.open());
    auto const handles = submitMany(s, 32, params().longMaxTokens);
    ASSERT_TRUE(s.sink.waitDead(params().terminalTimeoutMs)) << "the engine did not die (death config / fixture)";
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    EXPECT_EQ(s.sink.deadCalls.load(), 1u) << "on_engine_dead at most once (B-10)";
    EXPECT_EQ(s.sink.eventsAfterDead.load(), 0u) << "on_events after on_engine_dead (B-10)";
    // Requests after the death may be refused; when accepted they must not produce events.
    auto const late = s.generate(makeRequest(params().maxTokens));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    EXPECT_EQ(s.sink.eventsAfterDead.load(), 0u);
    if (late.ok())
    {
        s.cancel(late.handle);
    }
    s.shutdown();
    expectNoViolations(s);
}

} // namespace
} // namespace oeh::conformance
