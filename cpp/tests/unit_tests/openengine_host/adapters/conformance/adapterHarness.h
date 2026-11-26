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

//! Harness of the adapter conformance suite (report 12 §3.7, W31): loads any adapter .so through the C ABI of
//! oehost_adapter.h only (dlopen + oeh_adapter_create), gives it a recording host table and a recording sink, and
//! checks the B, A and K rules on what the adapter does. Nothing here knows a particular adapter: the adapter is
//! named by --adapter / --adapter-config (conformanceMain.cpp).

#include "sessionFixture.h"

#include "tensorrt_llm/openengine_host/oehost_adapter.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace oeh::conformance
{

//! Parameters of one run of the suite (command line or environment, conformanceMain.cpp).
struct SuiteParams
{
    std::string adapterPath;     //!< --adapter: the .so under test.
    std::string adapterConfig;   //!< --adapter-config: its JSON config (inline, or @file).
    std::string deathConfig;     //!< --death-config: a config whose engine dies mid-stream (B-10 tests); empty: skip.
    std::string requestExtra;    //!< --request-extra-hex: serialized GenerateRequest fields merged into every request.
    std::uint32_t maxTokens = 8; //!< --max-tokens: tokens of a short request.
    std::uint32_t longMaxTokens = 4096; //!< --long-max-tokens: a request that is still running when cancelled.
    std::uint32_t promptLen = 4;        //!< --prompt-len: token ids per request.
    int terminalTimeoutMs = 30000;      //!< --terminal-timeout-ms: wait for terminal events.
    int nonBlockingMs = 200;            //!< --non-blocking-ms: bound of prepare/submit/discard/cancel/control (A-4).
    std::string expectName;             //!< --expect-name: the adapter table's name, when given.
};

SuiteParams& params();

//! Fails the process when fn does not return within ms (a deadlock wedges it: nothing else can recover).
void runWithDeadline(char const* what, int ms, std::function<void()> const& fn);

//! A GenerateRequest with promptLen token ids and stopping.max_tokens, followed by params().requestExtra.
std::string makeRequest(std::uint32_t maxTokens, std::uint32_t promptLen = 0);

//! Encodes metadata pairs (u32 LE key length, key, u32 LE value length, value).
std::string encodeMetadata(std::vector<std::pair<std::string, std::string>> const& pairs);

//! The .so, loaded once per process with dlopen(RTLD_NOW | RTLD_LOCAL).
struct Library
{
    void* handle = nullptr;
    oeh_adapter_create_fn create = nullptr;
    std::string error;
};

Library& library();

//! Records a violation of a rule (shown by the test that checks it).
class Violations
{
public:
    void add(std::string what);
    [[nodiscard]] std::vector<std::string> list() const;
    [[nodiscard]] std::size_t size() const;
    [[nodiscard]] std::string summary(std::size_t max = 10) const;

private:
    mutable std::mutex mMutex;
    std::vector<std::string> mList;
    std::size_t mDropped = 0;
};

//! The host table given to oeh_adapter_create. Fields beyond structSize are poisoned: a call through one is a
//! violation (the adapter read a field the host did not declare).
class MockHost
{
public:
    explicit MockHost(std::uint32_t structSize = sizeof(oeh_host));

    [[nodiscard]] oeh_host const* table() const noexcept
    {
        return &mBuf.host;
    }

    [[nodiscard]] bool isRegistered(std::thread::id id) const;
    [[nodiscard]] std::vector<std::string> threadNames() const;
    [[nodiscard]] std::uint64_t injectCount(int site) const;
    [[nodiscard]] std::uint64_t logCount() const;
    [[nodiscard]] std::vector<std::string> logEvents() const;

    Violations violations;
    std::atomic<std::uint64_t> unaryCalls{0};
    //! Serves call_unary when set (the session's fixture, e.g. a fake launcher); otherwise calls fail UNAVAILABLE.
    FixtureInstance* fixture = nullptr;

private:
    static void cLog(void* ctx, int level, oeh_bytes event, oeh_bytes fields);
    static void cRegister(void* ctx, char const* name);
    static void cInject(void* ctx, int site);
    static std::int64_t cNow(void* ctx);
    static std::uint64_t cCallUnary(void* ctx, char const* target, char const* method, oeh_bytes request,
        std::int64_t deadline, oeh_call_done done, void* doneCtx);
    static void cCancelCall(void* ctx, std::uint64_t id);

    struct Buf
    {
        oeh_host host;
        void* tail[16]; //!< Fields of a later minor version: zero.
    };

    Buf mBuf{};
    mutable std::mutex mMutex;
    std::map<std::thread::id, std::string> mThreads;
    std::vector<std::string> mLog;
    std::atomic<std::uint64_t> mLogCount{0};
    std::atomic<std::uint64_t> mInject[8] = {};
    std::atomic<std::uint64_t> mNextCall{1};
};

//! What the sink saw of one handle.
struct StreamRecord
{
    bool expected = false; //!< Submitted successfully (events of other handles are violations).
    std::vector<std::int32_t> tokens;
    std::uint32_t events = 0;
    std::uint32_t terminals = 0;
    std::uint8_t finish = OEH_FINISH_NONE;      //!< Finish of the terminal event.
    std::uint8_t firstFinish = OEH_FINISH_NONE; //!< First finish other than NONE.
    std::uint32_t errCode = 0;
    std::string errMessage;
    std::uint32_t lastCompletion = 0;
    std::uint32_t cachedTokens = 0;
    std::uint64_t afterTerminal = 0; //!< Events delivered after the terminal one.
    bool delivering = false;         //!< Inside an on_events call that carries this handle.
};

//! The sink given to start(). Validates every batch (columns, bounds, error entries), keeps per-handle records,
//! and counts rule violations: events of unknown handles, events after the terminal one, concurrent delivery of one
//! handle (B-2), on_events after on_engine_dead (B-10), callbacks after stop() returned, calls from threads the
//! adapter did not register and that are not host threads calling into it (HostThreadScope: start(), on_serving, a
//! call_unary completion) (A-7), calls through fields beyond the sink's struct_size.
class RecordingSink
{
public:
    explicit RecordingSink(MockHost const* host, std::uint32_t structSize = sizeof(oeh_sink));

    [[nodiscard]] oeh_sink const* table() const noexcept
    {
        return &mBuf.sink;
    }

    //! A handle the test submitted successfully.
    void expect(std::uint64_t handle);
    //! The submit of an expected handle failed: it must never see an event.
    void forget(std::uint64_t handle);
    //! Waits until every handle has a terminal event (or the engine died); false on timeout.
    bool waitTerminal(std::vector<std::uint64_t> const& handles, int timeoutMs);
    //! Waits until at least n events have arrived for handle; false on timeout.
    bool waitEvents(std::uint64_t handle, std::uint32_t n, int timeoutMs);
    bool waitDead(int timeoutMs);
    //! Called by the test once stop() has returned: any later callback is a violation.
    void markStopped();

    [[nodiscard]] std::optional<StreamRecord> record(std::uint64_t handle) const;
    [[nodiscard]] std::map<std::uint64_t, StreamRecord> records() const;

    //! Runs inside on_events once per event, after the batch has been validated and recorded, on the adapter's
    //! thread (K-4 reentrancy tests call cancel here). Set before start().
    std::function<void(std::uint64_t handle, std::uint8_t finish, std::uint32_t tokens, bool terminal)> onEventHook;
    //! When > 0, the next on_events call sleeps this long before returning (backpressure, B-5).
    std::atomic<int> blockNextMs{0};
    std::atomic<bool> blocking{false};

    Violations violations;
    std::atomic<std::uint64_t> batches{0};
    std::atomic<std::uint64_t> events{0};
    std::atomic<std::uint64_t> dropped{0};
    std::atomic<std::uint64_t> deadCalls{0};
    std::atomic<std::uint64_t> healthCalls{0};
    std::atomic<std::uint64_t> goneCalls{0};
    std::atomic<std::uint64_t> afterStop{0};
    std::atomic<std::uint64_t> unregisteredThreadCalls{0};
    std::atomic<std::uint64_t> unknownHandleEvents{0};
    std::atomic<std::uint64_t> eventsAfterTerminal{0};
    std::atomic<std::uint64_t> eventsAfterDead{0};
    std::atomic<std::uint64_t> concurrentDelivery{0};

private:
    static void cEvents(void* ctx, oeh_event_batch const* batch);
    static void cDead(void* ctx, oeh_bytes reason);
    static void cHealth(void* ctx, int serving);
    static void cGone(void* ctx, oeh_bytes reason, oeh_bytes message, int exitCode);
    void onEvents(oeh_event_batch const* batch);
    void checkThread(char const* where);

    struct Buf
    {
        oeh_sink sink;
        void* tail[16];
    };

    Buf mBuf{};
    MockHost const* mHost;
    mutable std::mutex mMutex;
    std::condition_variable mCv;
    std::unordered_map<std::uint64_t, StreamRecord> mStreams;
    bool mDead = false;
    std::atomic<bool> mStopped{false};
};

//! One adapter instance driven through the table, as the core drives it: create, start, on_serving, requests,
//! quiesce, stop, destroy. Handles come from a counter that starts at 1 (K-2).
class Session
{
public:
    struct Options
    {
        std::string config; //!< Defaults to params().adapterConfig.
        std::uint32_t hostStructSize = sizeof(oeh_host);
        std::uint32_t sinkStructSize = sizeof(oeh_sink);
        std::uint64_t firstHandle = 1;
        bool engineDeath = false; //!< The fixture kills the engine side while streams are open (B-10).
    };

    Session();
    explicit Session(Options options);
    ~Session();
    Session(Session const&) = delete;
    Session& operator=(Session const&) = delete;

    //! oeh_adapter_create + table checks; false with error set when the adapter refused.
    bool create(std::string& error);
    //! start + on_serving; returns start's status (0 OK).
    int start(std::string& error);
    //! create + start; fails the test on error.
    void open();

    struct Outcome
    {
        std::uint64_t handle = 0;
        int prepareCode = -1;
        int submitCode = -1;
        std::uint32_t promptTokens = 0;
        std::string error;

        [[nodiscard]] bool ok() const noexcept
        {
            return prepareCode == 0 && submitCode == 0;
        }
    };

    //! prepare then submit (the core's order), recording the handle as expected when both succeed.
    Outcome generate(std::string const& request, std::string const& metadata = {});
    std::uint64_t nextHandle() noexcept;
    int cancel(std::uint64_t handle);

    //! quiesce + stop (+ markStopped), then destroy. Idempotent.
    void shutdown();
    //! destroy without stop (only before start, K-1).
    void destroyOnly();

    [[nodiscard]] oeh_adapter const* adapter() const noexcept
    {
        return mAdapter;
    }

    MockHost host;
    RecordingSink sink;

private:
    Options mOptions;
    std::unique_ptr<FixtureInstance> mFixture; //!< Outlives the adapter (destroyed after it).
    oeh_adapter const* mAdapter = nullptr;
    std::atomic<std::uint64_t> mNextHandle{1};
    bool mStarted = false;
    bool mDone = false;
};

} // namespace oeh::conformance
