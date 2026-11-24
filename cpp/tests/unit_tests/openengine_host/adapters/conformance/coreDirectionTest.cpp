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

//! Core direction of the conformance suite: a fake core drives the adapter the way the host core does, keeping the
//! core's promises K-1..K-7 (§4.2) and exercising the paths where the core calls back into the adapter: dispatch on
//! the adapter's thread with overload cancels from inside on_events (K-4, zero dispatch threads), bounded dispatch
//! queues that block on_events (B-5), client aborts racing termination (K-3), control polling during traffic (K-7),
//! requests the core rejects after prepare (discard), and drain before stop (§3.3 step 5). The fake core has no gRPC;
//! the real core is checked against the same adapters by the host's own tests and the clgen smoke (W30 gate).

#include "adapterHarness.h"

#include <gtest/gtest.h>

#include <chrono>
#include <condition_variable>
#include <deque>
#include <list>
#include <random>
#include <thread>

namespace oeh::conformance
{
namespace
{

using Clock = std::chrono::steady_clock;

std::int64_t unixNowNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

class FakeCore
{
public:
    struct Config
    {
        int dispatchThreads = 0;           //!< 0: dispatch inline in on_events (the K-4 path).
        std::size_t queueEvents = 64;      //!< Per dispatch thread; on_events blocks while full (B-5).
        std::uint32_t slowLimitTokens = 0; //!< Slow readers: overload cancel above this many queued tokens.
        int dispatchDelayUs = 0;           //!< Per event on the dispatch threads (a slow core).
        bool pollControl = true;           //!< GetLoad every 100 ms, Health every 1 s (K-7).
    };

    explicit FakeCore(Config config)
        : mConfig(config)
    {
        session.sink.onEventHook = [this](std::uint64_t h, std::uint8_t finish, std::uint32_t tokens, bool terminal) {
            route(Event{h, finish, tokens, terminal});
        };
    }

    ~FakeCore()
    {
        stop();
    }

    void open()
    {
        for (int i = 0; i < mConfig.dispatchThreads; ++i)
        {
            mShards.push_back(std::make_unique<Shard>());
        }
        for (int i = 0; i < mConfig.dispatchThreads; ++i)
        {
            mShards[i]->thread = std::thread([this, i] { dispatchLoop(*mShards[i]); });
        }
        ASSERT_NO_FATAL_FAILURE(session.open());
        if (mConfig.pollControl)
        {
            mPoller = std::thread([this] { pollLoop(); });
        }
    }

    struct Call
    {
        std::uint64_t handle = 0;
        int code = 0;
        std::string error;
    };

    //! One Generate: handle (K-2), prepare, the core's own checks (reject: discard), submit.
    Call generate(std::string const& request, bool reject = false, bool slow = false)
    {
        Call c;
        if (mDraining.load())
        {
            c.code = 14; // the core refuses new calls while draining, without the adapter
            return c;
        }
        auto const* a = session.adapter();
        c.handle = session.nextHandle();
        void* prepared = nullptr;
        std::uint32_t prompt = 0;
        oeh_bytes err{};
        c.code = a->prepare(a->self, c.handle,
            oeh_bytes{reinterpret_cast<std::uint8_t const*>(request.data()), request.size()}, oeh_bytes{}, &prompt,
            &prepared, &err);
        if (c.code != 0)
        {
            c.error.assign(reinterpret_cast<char const*>(err.data), err.len);
            return c;
        }
        if (reject)
        {
            a->discard(a->self, prepared); // e.g. a request_id already in use
            c.code = 6;
            return c;
        }
        {
            std::lock_guard<std::mutex> lock(mMutex);
            auto& st = mStreams[c.handle];
            st.slow = slow;
        }
        session.sink.expect(c.handle);
        c.code = a->submit(a->self, c.handle, prepared);
        if (c.code != 0)
        {
            session.sink.forget(c.handle);
            std::lock_guard<std::mutex> lock(mMutex);
            mStreams.erase(c.handle);
        }
        return c;
    }

    //! A client abort: cancels in the adapter unless the stream has ended or was cancelled (K-3).
    void abort(std::uint64_t handle)
    {
        if (claimCancel(handle))
        {
            session.cancel(handle);
        }
    }

    //! Drain: cancel every open stream and wait for their terminal events (or the deadline). Returns the open count.
    std::size_t drain(int deadlineMs)
    {
        mDraining.store(true);
        std::vector<std::uint64_t> open;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            for (auto const& [h, st] : mStreams)
            {
                if (!st.ended)
                {
                    open.push_back(h);
                }
            }
        }
        for (auto const h : open)
        {
            abort(h);
        }
        waitAllEnded(deadlineMs);
        return openCount();
    }

    bool waitAllEnded(int timeoutMs)
    {
        std::unique_lock<std::mutex> lock(mMutex);
        return mCv.wait_for(lock, std::chrono::milliseconds(timeoutMs),
            [this]
            {
                for (auto const& [h, st] : mStreams)
                {
                    if (!st.ended)
                    {
                        return false;
                    }
                }
                return true;
            });
    }

    std::size_t openCount()
    {
        std::lock_guard<std::mutex> lock(mMutex);
        std::size_t n = 0;
        for (auto const& [h, st] : mStreams)
        {
            n += st.ended ? 0 : 1;
        }
        return n;
    }

    //! quiesce, stop, destroy (K-1), after the poller and dispatch threads.
    void stop()
    {
        if (mStopped.exchange(true))
        {
            return;
        }
        mQuit.store(true);
        if (mPoller.joinable())
        {
            mPoller.join();
        }
        // Dispatch threads first (events still queued are dropped, as a stopping core drops them), then the
        // adapter: no core thread calls into the adapter during stop().
        for (auto& s : mShards)
        {
            {
                std::lock_guard<std::mutex> lock(s->mutex);
                s->quit = true;
            }
            s->cv.notify_all();
            if (s->thread.joinable())
            {
                s->thread.join();
            }
        }
        session.shutdown();
    }

    Session session;
    std::atomic<std::uint64_t> late{0};            //!< Events after a stream ended (dropped, B-3).
    std::atomic<std::uint64_t> overloadCancels{0}; //!< Cancels the core sent for slow readers.
    std::atomic<std::uint64_t> inlineCancels{0};   //!< ... of them, from inside on_events (K-4).
    std::atomic<std::uint64_t> controlCalls{0};
    std::atomic<std::uint64_t> controlBadDone{0};  //!< done called twice, or not within 5 s.
    std::atomic<std::uint64_t> maxOnEventsBlockUs{0};

private:
    struct Event
    {
        std::uint64_t handle;
        std::uint8_t finish;
        std::uint32_t tokens;
        bool terminal;
    };

    struct Stream
    {
        bool slow = false;
        bool cancelSent = false;
        bool ended = false;
        std::uint64_t queuedTokens = 0;
    };

    struct Shard
    {
        std::mutex mutex;
        std::condition_variable cv;
        std::deque<Event> queue;
        bool quit = false;
        std::thread thread;
    };

    bool claimCancel(std::uint64_t handle)
    {
        std::lock_guard<std::mutex> lock(mMutex);
        auto const it = mStreams.find(handle);
        if (it == mStreams.end() || it->second.ended || it->second.cancelSent)
        {
            return false;
        }
        it->second.cancelSent = true;
        return true;
    }

    //! Runs inside on_events (the sink's hook), on the adapter's thread.
    void route(Event const& e)
    {
        if (mConfig.dispatchThreads == 0)
        {
            process(e, true);
            return;
        }
        auto& s = *mShards[e.handle % mShards.size()];
        auto const t0 = Clock::now();
        std::unique_lock<std::mutex> lock(s.mutex);
        s.cv.wait(lock, [&] { return s.quit || s.queue.size() < mConfig.queueEvents; }); // backpressure (B-5)
        if (s.quit)
        {
            return;
        }
        auto const us = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count());
        if (us > maxOnEventsBlockUs.load())
        {
            maxOnEventsBlockUs.store(us);
        }
        s.queue.push_back(e);
        lock.unlock();
        s.cv.notify_all();
    }

    void dispatchLoop(Shard& s)
    {
        while (true)
        {
            Event e{};
            {
                std::unique_lock<std::mutex> lock(s.mutex);
                s.cv.wait(lock, [&] { return s.quit || !s.queue.empty(); });
                if (s.quit)
                {
                    return;
                }
                e = s.queue.front();
                s.queue.pop_front();
            }
            s.cv.notify_all();
            if (mConfig.dispatchDelayUs > 0)
            {
                std::this_thread::sleep_for(std::chrono::microseconds(mConfig.dispatchDelayUs));
            }
            process(e, false);
        }
    }

    void process(Event const& e, bool inline_)
    {
        bool overload = false;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            auto const it = mStreams.find(e.handle);
            if (it == mStreams.end() || it->second.ended)
            {
                late.fetch_add(1);
                return;
            }
            auto& st = it->second;
            if (st.slow)
            {
                st.queuedTokens += e.tokens;
                if (mConfig.slowLimitTokens > 0 && st.queuedTokens > mConfig.slowLimitTokens && !st.cancelSent
                    && !e.terminal)
                {
                    st.cancelSent = true; // the core's overload handling: cancel in the engine, end the stream
                    overload = true;
                }
            }
            if (e.terminal)
            {
                st.ended = true;
            }
        }
        if (overload)
        {
            overloadCancels.fetch_add(1);
            inlineCancels.fetch_add(inline_ ? 1 : 0);
            session.cancel(e.handle); // K-4 when inline_: inside on_events
        }
        if (e.terminal)
        {
            mCv.notify_all();
        }
    }

    struct Pending
    {
        FakeCore* core = nullptr;
        std::atomic<int> calls{0};
        Clock::time_point issued;
    };

    static void onControlDone(void* ctx, int status, oeh_bytes, oeh_bytes)
    {
        auto* p = static_cast<Pending*>(ctx);
        if (p->calls.fetch_add(1) != 0 || status < 0 || status > 16)
        {
            p->core->controlBadDone.fetch_add(1);
        }
    }

    //! K-7: GetLoad at most every 100 ms, Health about every 1 s, concurrently with the data plane.
    void pollLoop()
    {
        std::list<Pending> pending; // stable addresses: done may come on any thread, any time before stop
        auto next = Clock::now();
        int tick = 0;
        while (!mQuit.load())
        {
            std::this_thread::sleep_until(next);
            next += std::chrono::milliseconds(100);
            char const* method = (tick++ % 10 == 0) ? OEH_CONTROL_HEALTH : OEH_CONTROL_GET_LOAD;
            auto& p = pending.emplace_back();
            p.core = this;
            p.issued = Clock::now();
            auto const* a = session.adapter();
            if (a->control(a->self, method, oeh_bytes{}, unixNowNs() + 1'000'000'000LL, &onControlDone, &p) != 0)
            {
                p.calls.store(1); // not handled: the core answers by itself
            }
            controlCalls.fetch_add(1);
        }
        auto const deadline = Clock::now() + std::chrono::seconds(5);
        for (auto& p : pending)
        {
            while (p.calls.load() == 0 && Clock::now() < deadline)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (p.calls.load() == 0)
            {
                controlBadDone.fetch_add(1);
            }
        }
        mPendingKeep.splice(mPendingKeep.end(), pending);
    }

    Config mConfig;
    std::mutex mMutex;
    std::condition_variable mCv;
    std::unordered_map<std::uint64_t, Stream> mStreams;
    std::vector<std::unique_ptr<Shard>> mShards;
    std::thread mPoller;
    std::list<Pending> mPendingKeep;
    std::atomic<bool> mQuit{false};
    std::atomic<bool> mStopped{false};
    std::atomic<bool> mDraining{false};
};

void expectClean(FakeCore& core)
{
    EXPECT_EQ(core.session.sink.violations.size(), 0u) << "sink:" << core.session.sink.violations.summary();
    EXPECT_EQ(core.session.host.violations.size(), 0u) << "host:" << core.session.host.violations.summary();
    EXPECT_EQ(core.late.load(), 0u) << "events after a stream ended (B-3)";
    EXPECT_EQ(core.controlBadDone.load(), 0u) << "control done not exactly once within 5 s";
}

class CoreDirectionTest : public testing::Test
{
protected:
    void SetUp() override
    {
        if (library().create == nullptr)
        {
            GTEST_FAIL() << "cannot load the adapter: " << library().error;
        }
    }

    //! threads callers issue perThread requests each (every fifth long and aborted after a short random delay).
    static std::vector<std::uint64_t> traffic(FakeCore& core, int threads, int perThread, bool slowLongs = false)
    {
        std::mutex m;
        std::vector<std::uint64_t> all;
        std::vector<std::thread> ts;
        for (int t = 0; t < threads; ++t)
        {
            ts.emplace_back(
                [&, t]
                {
                    std::mt19937 rng(1234 + t);
                    auto const shortReq = makeRequest(params().maxTokens);
                    auto const longReq = makeRequest(params().longMaxTokens);
                    for (int i = 0; i < perThread; ++i)
                    {
                        bool const isLong = i % 5 == 0;
                        auto const c = core.generate(isLong ? longReq : shortReq, false, isLong && slowLongs);
                        EXPECT_EQ(c.code, 0) << c.error;
                        if (c.code != 0)
                        {
                            continue;
                        }
                        {
                            std::lock_guard<std::mutex> lock(m);
                            all.push_back(c.handle);
                        }
                        if (isLong && !slowLongs)
                        {
                            std::this_thread::sleep_for(std::chrono::microseconds(rng() % 3000));
                            core.abort(c.handle);
                        }
                    }
                });
        }
        for (auto& t : ts)
        {
            t.join();
        }
        return all;
    }
};

TEST_F(CoreDirectionTest, SteadyTrafficInlineDispatch)
{
    FakeCore core(FakeCore::Config{});
    ASSERT_NO_FATAL_FAILURE(core.open());
    auto const handles = traffic(core, 8, 40);
    ASSERT_EQ(handles.size(), 320u);
    EXPECT_TRUE(core.waitAllEnded(params().terminalTimeoutMs)) << core.openCount() << " streams still open";
    EXPECT_TRUE(core.session.sink.waitTerminal(handles, params().terminalTimeoutMs));
    core.stop();
    EXPECT_GT(core.controlCalls.load(), 0u);
    expectClean(core);
}

TEST_F(CoreDirectionTest, SteadyTrafficDispatchThreads)
{
    FakeCore::Config c;
    c.dispatchThreads = 2;
    FakeCore core(c);
    ASSERT_NO_FATAL_FAILURE(core.open());
    auto const handles = traffic(core, 8, 40);
    ASSERT_EQ(handles.size(), 320u);
    EXPECT_TRUE(core.waitAllEnded(params().terminalTimeoutMs)) << core.openCount() << " streams still open";
    core.stop();
    expectClean(core);
}

TEST_F(CoreDirectionTest, OverloadCancelsFromInsideOnEvents)
{
    // Slow readers overflow their queue; with zero dispatch threads the core cancels them on the adapter's thread,
    // inside on_events (K-4). Nothing may deadlock and every stream still ends exactly once.
    FakeCore::Config c;
    c.slowLimitTokens = 4;
    FakeCore core(c);
    ASSERT_NO_FATAL_FAILURE(core.open());
    std::vector<std::uint64_t> handles;
    runWithDeadline("overload scenario", params().terminalTimeoutMs * 2,
        [&]
        {
            handles = traffic(core, 4, 40, true);
            core.waitAllEnded(params().terminalTimeoutMs);
        });
    EXPECT_EQ(core.openCount(), 0u);
    EXPECT_GT(core.inlineCancels.load(), 0u) << "no overload cancel ran inside on_events";
    EXPECT_TRUE(core.session.sink.waitTerminal(handles, params().terminalTimeoutMs));
    for (auto const h : handles)
    {
        EXPECT_EQ(core.session.sink.record(h)->terminals, 1u) << "handle " << h;
    }
    core.stop();
    expectClean(core);
}

TEST_F(CoreDirectionTest, BackpressureFromASlowCore)
{
    // A slow core: bounded dispatch queues fill, on_events blocks (B-5); the request path keeps answering.
    FakeCore::Config c;
    c.dispatchThreads = 1;
    c.queueEvents = 4;
    c.dispatchDelayUs = 2000;
    FakeCore core(c);
    ASSERT_NO_FATAL_FAILURE(core.open());
    std::vector<std::uint64_t> handles;
    runWithDeadline("backpressure scenario", params().terminalTimeoutMs * 2,
        [&]
        {
            handles = traffic(core, 4, 10);
            auto const t0 = Clock::now();
            auto const extra = core.generate(makeRequest(params().maxTokens));
            auto const ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
            EXPECT_EQ(extra.code, 0) << extra.error;
            EXPECT_LE(ms, params().nonBlockingMs) << "a request waited for the blocked on_events";
            core.waitAllEnded(params().terminalTimeoutMs * 2);
        });
    EXPECT_EQ(core.openCount(), 0u);
    std::printf("[ CORE     ] longest on_events block %llu us\n",
        static_cast<unsigned long long>(core.maxOnEventsBlockUs.load()));
    core.stop();
    expectClean(core);
}

TEST_F(CoreDirectionTest, RejectedAfterPrepareNeverRuns)
{
    FakeCore core(FakeCore::Config{});
    ASSERT_NO_FATAL_FAILURE(core.open());
    auto const request = makeRequest(params().maxTokens);
    std::vector<std::uint64_t> rejected;
    std::vector<std::uint64_t> accepted;
    for (int i = 0; i < 32; ++i)
    {
        auto const c = core.generate(request, i % 2 == 0);
        (i % 2 == 0 ? rejected : accepted).push_back(c.handle);
    }
    EXPECT_TRUE(core.waitAllEnded(params().terminalTimeoutMs));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    for (auto const h : rejected)
    {
        auto const r = core.session.sink.record(h);
        EXPECT_TRUE(!r.has_value() || r->events == 0) << "discarded handle " << h << " ran";
    }
    core.stop();
    expectClean(core);
}

TEST_F(CoreDirectionTest, DrainEndsEveryOpenStreamThenStop)
{
    FakeCore core(FakeCore::Config{});
    ASSERT_NO_FATAL_FAILURE(core.open());
    auto const request = makeRequest(params().longMaxTokens);
    std::vector<std::uint64_t> handles;
    for (int i = 0; i < 64; ++i)
    {
        auto const c = core.generate(request);
        ASSERT_EQ(c.code, 0) << c.error;
        handles.push_back(c.handle);
    }
    ASSERT_TRUE(core.session.sink.waitEvents(handles.back(), 1, params().terminalTimeoutMs));
    EXPECT_EQ(core.drain(5000), 0u) << "streams still open after the 5 s cancel grace (B-4)";
    EXPECT_EQ(core.generate(request).code, 14) << "the core accepted a call while draining";
    core.stop();
    auto const batches = core.session.sink.batches.load();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    EXPECT_EQ(core.session.sink.batches.load(), batches) << "callbacks after stop()";
    expectClean(core);
}

TEST_F(CoreDirectionTest, AbortRacesNormalEnd)
{
    // Aborts timed around the natural end of short streams (K-3: the cancel may still race the terminal event).
    FakeCore core(FakeCore::Config{});
    ASSERT_NO_FATAL_FAILURE(core.open());
    auto const request = makeRequest(params().maxTokens);
    std::mt19937 rng(77);
    std::vector<std::uint64_t> handles;
    for (int i = 0; i < 64; ++i)
    {
        auto const c = core.generate(request);
        ASSERT_EQ(c.code, 0) << c.error;
        handles.push_back(c.handle);
        std::this_thread::sleep_for(std::chrono::microseconds(rng() % 20000));
        core.abort(c.handle);
    }
    EXPECT_TRUE(core.waitAllEnded(params().terminalTimeoutMs));
    EXPECT_TRUE(core.session.sink.waitTerminal(handles, params().terminalTimeoutMs));
    for (auto const h : handles)
    {
        EXPECT_EQ(core.session.sink.record(h)->terminals, 1u) << "handle " << h;
    }
    core.stop();
    expectClean(core);
}

} // namespace
} // namespace oeh::conformance
