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

#include "tensorrt_llm/openengine_host/coreRuntime.h"

#include "tensorrt_llm/openengine_host/segTime.h"

#include "tensorrt_llm/openengine_host/diag.h"
#include "tensorrt_llm/openengine_host/hostLog.h"

#include <grpcpp/server_context.h>

#include "tensorrt_llm/openengine_host/oehost_adapter.hpp"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <utility>

namespace tensorrt_llm::oehost
{

namespace oe = openengine::v1;

namespace
{

constexpr char const* kStallMessage = "response consumer stalled";
constexpr char const* kEngineDeadMessage = "the engine is shut down";
constexpr std::uint64_t kLogEveryNth = 1000;

//! One Generate call. Lives until OnDone; the stream state outlives it while a cancelled request drains.
class GenerateReactor final : public grpc::ServerWriteReactor<oe::GenerateResponse>, public StreamSink
{
public:
    explicit GenerateReactor(CoreRuntime* runtime)
        : mRuntime(runtime)
    {
    }

    void bind(std::shared_ptr<StreamState> state)
    {
        mState = std::move(state);
    }

    void startWrite(oe::GenerateResponse const* message) override
    {
        StartWrite(message);
    }

    void finish(grpc::Status status) override
    {
        Finish(std::move(status));
    }

    void OnWriteDone(bool ok) override
    {
        nameGrpcThreadOnce();
        if (mState)
        {
            mRuntime->onWriteDone(mState, ok);
        }
    }

    void OnCancel() override
    {
        nameGrpcThreadOnce();
        if (mState)
        {
            mRuntime->onRpcCancel(mState);
        }
    }

    void OnDone() override
    {
        nameGrpcThreadOnce();
        if (mState)
        {
            mRuntime->onRpcDone(mState);
        }
        delete this;
    }

private:
    CoreRuntime* mRuntime;
    std::shared_ptr<StreamState> mState;
};

void countAndLog(std::atomic<std::uint64_t>& counter, LogLevel level, char const* event, LogFields fields)
{
    auto const n = counter.fetch_add(1) + 1;
    if (n == 1 || n % kLogEveryNth == 0)
    {
        fields.emplace_back("count", std::to_string(n));
        logEvent(level, event, fields);
    }
}

void raiseMax(std::atomic<std::uint64_t>& value, std::uint64_t candidate)
{
    auto current = value.load(std::memory_order_relaxed);
    while (candidate > current && !value.compare_exchange_weak(current, candidate, std::memory_order_relaxed))
    {
    }
}

std::chrono::milliseconds watchdogPeriod(GenerateConfig const& c)
{
    if (c.watchdogPeriod.count() > 0)
    {
        return c.watchdogPeriod;
    }
    return std::clamp(c.stallTimeout / 30, std::chrono::milliseconds{5}, std::chrono::milliseconds{1000});
}

} // namespace

std::array<std::pair<std::uint32_t, std::uint32_t>, 12> GenerateCounters::tokensPerTokenMsgBuckets() noexcept
{
    return {{{1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 5}, {6, 6}, {7, 7}, {8, 8}, {9, 16}, {17, 32}, {33, 64}, {65, 0}}};
}

std::size_t GenerateCounters::tokensPerTokenMsgBucket(std::size_t tokens) noexcept
{
    if (tokens <= 8)
    {
        return tokens == 0 ? 0 : tokens - 1;
    }
    if (tokens <= 16)
    {
        return 8;
    }
    if (tokens <= 32)
    {
        return 9;
    }
    return tokens <= 64 ? 10 : 11;
}

CoreRuntime::CoreRuntime(oeh_adapter const* adapter, GenerateConfig config, std::uint64_t handleBase)
    : mAdapter(adapter)
    , mConfig(config)
    , mTable(64, handleBase)
{
    mSink.struct_size = sizeof(oeh_sink);
    mSink.ctx = this;
    mSink.on_events = &CoreRuntime::sinkOnEvents;
    mSink.on_engine_dead = &CoreRuntime::sinkOnEngineDead;
    mSink.on_health = &CoreRuntime::sinkOnHealth;
    mSink.on_gone = &CoreRuntime::sinkOnGone;
    for (std::uint32_t i = 0; i < mConfig.dispatchThreads; ++i)
    {
        mShards.push_back(std::make_unique<DispatchShard>());
    }
}

oeh_sink const* CoreRuntime::sink() const noexcept
{
    return &mSink;
}

void CoreRuntime::setEngineDeadCode(int code) noexcept
{
    if (code >= 1 && code <= 16)
    {
        mEngineDeadCode.store(code, std::memory_order_relaxed);
    }
}

void CoreRuntime::setEngineSideHooks(EngineSideHooks hooks)
{
    mHooks = std::move(hooks);
}

void CoreRuntime::sinkOnEvents(void* ctx, oeh_event_batch const* batch)
{
    if (batch == nullptr)
    {
        return;
    }
    try
    {
        static_cast<CoreRuntime*>(ctx)->onEvents(*batch);
    }
    catch (std::exception const& e)
    {
        logEvent(LogLevel::kError, "on_events_failed", {{"error", e.what()}});
    }
}

void CoreRuntime::sinkOnEngineDead(void* ctx, oeh_bytes reason)
{
    auto* self = static_cast<CoreRuntime*>(ctx);
    if (self->mEngineDeadReported.exchange(true))
    {
        return;
    }
    (void) reason;
    self->onEngineDead();
    if (self->mHooks.engineDead)
    {
        self->mHooks.engineDead();
    }
}

void CoreRuntime::sinkOnHealth(void* ctx, int serving)
{
    auto* self = static_cast<CoreRuntime*>(ctx);
    if (self->mHooks.health)
    {
        self->mHooks.health(serving != 0);
    }
}

void CoreRuntime::sinkOnGone(void* ctx, oeh_bytes reason, oeh_bytes message, int exitCode)
{
    auto* self = static_cast<CoreRuntime*>(ctx);
    if (self->mHooks.gone)
    {
        self->mHooks.gone(std::string(oeh::viewOf(reason)), std::string(oeh::viewOf(message)), exitCode);
    }
}

CoreRuntime::~CoreRuntime()
{
    stop();
}

void CoreRuntime::start()
{
    if (!mWatchdog.joinable())
    {
        mWatchdogStop = false;
        mWatchdog = std::thread([this] { watchdogLoop(); });
    }
    if (!mShards.empty() && !mShardsRunning.load() && !mShards.front()->thread.joinable())
    {
        for (std::size_t k = 0; k < mShards.size(); ++k)
        {
            mShards[k]->thread = std::thread([this, k] { dispatchLoop(*mShards[k], k); });
        }
        mShardsRunning.store(true);
    }
}

void CoreRuntime::stop()
{
    {
        std::lock_guard<std::mutex> lock(mWatchdogMutex);
        mWatchdogStop = true;
    }
    mWatchdogCv.notify_all();
    if (mWatchdog.joinable())
    {
        mWatchdog.join();
    }
    mShardsRunning.store(false);
    for (auto& shard : mShards)
    {
        {
            std::lock_guard<std::mutex> lock(shard->mutex);
            shard->stop = true;
        }
        shard->work.notify_all();
        shard->space.notify_all();
    }
    for (auto& shard : mShards)
    {
        if (shard->thread.joinable())
        {
            shard->thread.join();
        }
    }
    {
        std::lock_guard<std::mutex> lock(mShardsStateMutex);
        mShardsJoined = true;
    }
    mShardsStateCv.notify_all();
}

void CoreRuntime::dispatchLoop(DispatchShard& shard, std::size_t index)
{
    setCurrentThreadName("d1-dispatch-" + std::to_string(index));
    std::unique_lock<std::mutex> lock(shard.mutex);
    while (true)
    {
        shard.work.wait(lock, [&shard] { return shard.stop || !shard.queue.empty(); });
        if (shard.queue.empty())
        {
            break; // stop, and everything queued before it is dispatched
        }
        auto batch = std::move(shard.queue.front());
        shard.queue.pop_front();
        shard.busy = true;
        lock.unlock();
        shard.space.notify_one();
        dispatchOwned(batch);
        lock.lock();
        shard.busy = false;
        if (shard.queue.empty())
        {
            shard.idle.notify_all();
        }
    }
    shard.idle.notify_all();
}

void CoreRuntime::flushDispatch()
{
    for (auto& shard : mShards)
    {
        std::unique_lock<std::mutex> lock(shard->mutex);
        shard->idle.wait(lock, [&shard] { return shard->queue.empty() && !shard->busy; });
    }
}

void CoreRuntime::watchdogLoop()
{
    setCurrentThreadName("d1-watchdog");
    auto const period = watchdogPeriod(mConfig);
    std::unique_lock<std::mutex> lock(mWatchdogMutex);
    while (!mWatchdogStop)
    {
        SteadyClock::duration wait = period;
        auto const due = SteadyClock::time_point(SteadyClock::duration(mNextStallDue.load()));
        auto const now = SteadyClock::now();
        if (due < now + wait)
        {
            wait = due > now ? due - now : SteadyClock::duration::zero();
        }
        mWatchdogCv.wait_for(lock, wait, [this] { return mWatchdogStop; });
        if (mWatchdogStop)
        {
            break;
        }
        lock.unlock();
        watchdogTick(SteadyClock::now());
        lock.lock();
    }
}

grpc::ServerWriteReactor<oe::GenerateResponse>* CoreRuntime::generate(
    grpc::CallbackServerContext* context, oe::GenerateRequest const* request)
{
    nameGrpcThreadOnce();
    mCounters.received.fetch_add(1);
    auto* reactor = new GenerateReactor(this);
    auto reject = [this, reactor](grpc::StatusCode code, std::string message)
    {
        mCounters.rejected.fetch_add(1);
        reactor->Finish(grpc::Status(code, std::move(message)));
        return reactor;
    };
    if (mDraining.load())
    {
        return reject(grpc::StatusCode::UNAVAILABLE, "trtllm-openengine-host is shutting down");
    }
    if (mEngineDead.load())
    {
        return reject(
            static_cast<grpc::StatusCode>(mEngineDeadCode.load(std::memory_order_relaxed)), kEngineDeadMessage);
    }
    auto const& requestId = request->request_id();
    if (requestId.empty())
    {
        return reject(grpc::StatusCode::INVALID_ARGUMENT, "request_id must be non-empty");
    }
    auto const clientId = mTable.nextClientId();
    if (!mTable.reserveRequestId(requestId, clientId))
    {
        return reject(grpc::StatusCode::ALREADY_EXISTS, "request_id '" + requestId + "' is already active");
    }
    if (mConfig.maxInflight > 0 && mTable.size() >= mConfig.maxInflight)
    {
        mTable.releaseRequestId(requestId, clientId);
        return reject(grpc::StatusCode::RESOURCE_EXHAUSTED, "too many requests in flight");
    }
    // Invocation metadata (traceparent / tracestate, openengine-* checks). grpc++ keeps it in a multimap: entries are
    // ordered by key, and by arrival only among equal keys.
    std::string metadata;
    if (context != nullptr)
    {
        for (auto const& [key, value] : context->client_metadata())
        {
            oeh::appendPair(
                metadata, std::string_view(key.data(), key.size()), std::string_view(value.data(), value.size()));
        }
    }
    injectPoint(InjectSite::kHr);
    std::string const requestBytes = request->SerializeAsString();
    std::uint32_t promptTokens = 0;
    void* prepared = nullptr;
    grpc::Status status;
    try
    {
        oeh_bytes err{};
        int const code = mAdapter->prepare(mAdapter->self, clientId, oeh::bytesOf(requestBytes), oeh::bytesOf(metadata),
            &promptTokens, &prepared, &err);
        if (code != 0)
        {
            status = grpc::Status(static_cast<grpc::StatusCode>(code), std::string(oeh::viewOf(err)));
        }
    }
    catch (std::exception const& e)
    {
        status = grpc::Status(grpc::StatusCode::INTERNAL, e.what());
    }
    catch (...)
    {
        status = grpc::Status(grpc::StatusCode::INTERNAL, "the adapter failed to prepare the request");
    }
    if (!status.ok())
    {
        mTable.releaseRequestId(requestId, clientId);
        mCounters.rejected.fetch_add(1);
        reactor->Finish(status);
        return reactor;
    }
    auto state = std::make_shared<StreamState>(clientId, StreamParams{requestId, promptTokens});
    reactor->bind(state);
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        state->sink = reactor;
    }
    {
        std::lock_guard<std::mutex> lock(mLiveMutex);
        mLive.emplace(state.get(), state);
    }
    mTable.insert(state);
    if (mEngineDead.load())
    {
        // The engine died after the check above: onEngineDead() may have swept the table before this stream was in
        // it. End it as a dead-engine stream here (once: engineDone decides between the two) and do not submit.
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            endForDeadEngineLocked(*state);
        }
        discardPrepared(prepared);
        return reactor;
    }
    injectPoint(InjectSite::kRq);
    int submitted = 13;
    try
    {
        submitted = mAdapter->submit(mAdapter->self, clientId, prepared);
    }
    catch (...)
    {
        submitted = 13;
    }
    if (submitted != 0)
    {
        mCounters.submitFailed.fetch_add(1);
        mTable.remove(clientId);
        std::lock_guard<std::mutex> lock(state->mutex);
        state->engineDone = true;
        auto const code
            = submitted >= 1 && submitted <= 16 ? static_cast<grpc::StatusCode>(submitted) : grpc::StatusCode::INTERNAL;
        finishLocked(*state, grpc::Status(code, "failed to submit the request to the engine"));
        return reactor;
    }
    mCounters.hr.fetch_add(1);
    mCounters.accepted.fetch_add(1);
    return reactor;
}

namespace
{

//! Event i of batch as a view (pointers into the borrowed batch).
EngineEvent eventAt(oeh_event_batch const& b, std::uint32_t i, std::vector<std::int32_t> const& errorOf)
{
    EngineEvent e;
    e.handle = b.handle[i];
    e.tokenCount = b.token_cnt != nullptr ? b.token_cnt[i] : 0;
    if (e.tokenCount > 0)
    {
        auto const off = b.token_off[i];
        e.tokens = b.tokens + off;
        e.logprobs = b.logprob != nullptr ? b.logprob + off : nullptr;
        if (b.cand_cnt != nullptr && b.cand_off != nullptr)
        {
            e.candOff = b.cand_off + off;
            e.candCnt = b.cand_cnt + off;
            e.candTokens = b.cand_token;
            e.candLogprobs = b.cand_logprob;
        }
    }
    e.finish = b.finish != nullptr ? b.finish[i] : static_cast<std::uint8_t>(OEH_FINISH_NONE);
    e.stopKind = b.stop_kind != nullptr ? b.stop_kind[i] : static_cast<std::uint8_t>(OEH_STOP_NONE);
    e.stopToken = b.stop_token != nullptr ? b.stop_token[i] : -1;
    e.cachedTokens = b.cached_tokens != nullptr ? b.cached_tokens[i] : 0;
    bool const hasFlags
        = b.struct_size >= offsetof(oeh_event_batch, event_flags) + sizeof(b.event_flags) && b.event_flags != nullptr;
    e.terminal = hasFlags ? (b.event_flags[i] & OEH_EVENT_TERMINAL) != 0 : e.finish != OEH_FINISH_NONE;
    if (e.finish == OEH_FINISH_ERROR)
    {
        e.terminal = true;
    }
    if (b.struct_size >= offsetof(oeh_event_batch, completion_tokens) + sizeof(b.completion_tokens)
        && b.completion_tokens != nullptr)
    {
        e.completionTokens = b.completion_tokens[i];
    }
    if (!errorOf.empty() && errorOf[i] >= 0)
    {
        auto const k = static_cast<std::uint32_t>(errorOf[i]);
        e.errorCode = b.err_code != nullptr ? b.err_code[k] : 0;
        e.errorFlags = b.err_flags != nullptr ? b.err_flags[k] : 0;
    }
    return e;
}

} // namespace

void CoreRuntime::onEvents(oeh_event_batch const& batch)
{
    mCounters.hf.fetch_add(1);
    mAdapterEventCalls.fetch_add(1, std::memory_order_relaxed);
    injectPoint(InjectSite::kEv);
    auto const n = batch.n_events;
    mAdapterEvents.fetch_add(n, std::memory_order_relaxed);
    if (batch.struct_size >= offsetof(oeh_event_batch, n_dropped) + sizeof(batch.n_dropped) && batch.n_dropped > 0)
    {
        mCounters.unroutable.fetch_add(batch.n_dropped);
    }
    if (n == 0)
    {
        return;
    }
    // Error entries by event.
    std::vector<std::int32_t> errorOf;
    std::vector<std::string> errorText;
    if (batch.n_errors > 0)
    {
        errorOf.assign(n, -1);
        errorText.reserve(batch.n_errors);
        for (std::uint32_t k = 0; k < batch.n_errors; ++k)
        {
            if (batch.err_event[k] < n)
            {
                errorOf[batch.err_event[k]] = static_cast<std::int32_t>(k);
            }
            errorText.emplace_back(
                batch.err_message != nullptr ? oeh::viewOf(batch.err_message[k]) : std::string_view());
        }
    }
    bool const sharded = mShardsRunning.load();
    if (!sharded)
    {
        for (std::uint32_t i = 0; i < n; ++i)
        {
            mCounters.hd.fetch_add(1);
            auto e = eventAt(batch, i, errorOf);
            if (!errorOf.empty() && errorOf[i] >= 0)
            {
                e.errorMessage = &errorText[static_cast<std::size_t>(errorOf[i])];
            }
            SegScope dispatchScope(Seg::kDispatch);
            dispatch(e);
        }
        return;
    }
    // Copy each event to its dispatch thread: handles differ in the counter bits, consecutive requests go to
    // consecutive threads, and the events of one request stay in order on one thread.
    std::vector<OwnedBatch> perShard(mShards.size());
    for (std::uint32_t i = 0; i < n; ++i)
    {
        mCounters.hd.fetch_add(1);
        auto const e = eventAt(batch, i, errorOf);
        auto& ob = perShard[(e.handle & kClientCounterMask) % perShard.size()];
        OwnedBatch::Event o;
        o.handle = e.handle;
        o.tokenOff = static_cast<std::uint32_t>(ob.tokens.size());
        o.tokenCount = e.tokenCount;
        o.finish = e.finish;
        o.stopKind = e.stopKind;
        o.stopToken = e.stopToken;
        o.cachedTokens = e.cachedTokens;
        o.terminal = e.terminal;
        o.hasCompletion = e.completionTokens.has_value();
        o.completionTokens = e.completionTokens.value_or(0);
        o.errorCode = e.errorCode;
        o.errorFlags = e.errorFlags;
        if (e.tokenCount > 0)
        {
            ob.tokens.insert(ob.tokens.end(), e.tokens, e.tokens + e.tokenCount);
            if (e.logprobs != nullptr)
            {
                ob.logprobs.resize(o.tokenOff);
                ob.logprobs.insert(ob.logprobs.end(), e.logprobs, e.logprobs + e.tokenCount);
            }
            if (e.candCnt != nullptr)
            {
                ob.candOff.resize(o.tokenOff);
                ob.candCnt.resize(o.tokenOff);
                for (std::uint32_t t = 0; t < e.tokenCount; ++t)
                {
                    ob.candOff.push_back(static_cast<std::uint32_t>(ob.candTokens.size()));
                    ob.candCnt.push_back(e.candCnt[t]);
                    for (std::uint32_t c = 0; c < e.candCnt[t]; ++c)
                    {
                        ob.candTokens.push_back(e.candTokens[e.candOff[t] + c]);
                        ob.candLogprobs.push_back(e.candLogprobs != nullptr ? e.candLogprobs[e.candOff[t] + c] : 0.F);
                    }
                }
            }
        }
        if (!errorOf.empty() && errorOf[i] >= 0)
        {
            o.errorIndex = static_cast<std::int32_t>(ob.errors.size());
            ob.errors.push_back(errorText[static_cast<std::size_t>(errorOf[i])]);
        }
        ob.events.push_back(o);
    }
    for (std::size_t k = 0; k < perShard.size(); ++k)
    {
        if (perShard[k].events.empty())
        {
            continue;
        }
        auto& shard = *mShards[k];
        bool queued = false;
        {
            std::unique_lock<std::mutex> lock(shard.mutex);
            if (shard.queue.size() >= mConfig.dispatchQueueFrames && !shard.stop)
            {
                SegScope waitScope(Seg::kDispatchWait);
                shard.space.wait(lock, [&] { return shard.stop || shard.queue.size() < mConfig.dispatchQueueFrames; });
            }
            if (!shard.stop)
            {
                shard.queue.push_back(std::move(perShard[k]));
                queued = true;
            }
        }
        if (queued)
        {
            shard.work.notify_one();
            continue;
        }
        // stop() is under way: once the dispatch threads are gone (they dispatch what they hold first), this thread
        // dispatches the rest itself, so a request's events still go out in order.
        {
            std::unique_lock<std::mutex> lock(mShardsStateMutex);
            mShardsStateCv.wait(lock, [this] { return mShardsJoined; });
        }
        dispatchOwned(perShard[k]);
    }
}

void CoreRuntime::dispatchOwned(OwnedBatch const& batch)
{
    for (auto const& o : batch.events)
    {
        EngineEvent e;
        e.handle = o.handle;
        e.tokenCount = o.tokenCount;
        if (o.tokenCount > 0)
        {
            e.tokens = batch.tokens.data() + o.tokenOff;
            if (batch.logprobs.size() >= o.tokenOff + o.tokenCount)
            {
                e.logprobs = batch.logprobs.data() + o.tokenOff;
            }
            if (batch.candCnt.size() >= o.tokenOff + o.tokenCount)
            {
                e.candOff = batch.candOff.data() + o.tokenOff;
                e.candCnt = batch.candCnt.data() + o.tokenOff;
                e.candTokens = batch.candTokens.data();
                e.candLogprobs = batch.candLogprobs.data();
            }
        }
        e.finish = o.finish;
        e.stopKind = o.stopKind;
        e.stopToken = o.stopToken;
        e.cachedTokens = o.cachedTokens;
        e.terminal = o.terminal;
        if (o.hasCompletion)
        {
            e.completionTokens = o.completionTokens;
        }
        e.errorCode = o.errorCode;
        e.errorFlags = o.errorFlags;
        if (o.errorIndex >= 0)
        {
            e.errorMessage = &batch.errors[static_cast<std::size_t>(o.errorIndex)];
        }
        SegScope dispatchScope(Seg::kDispatch);
        dispatch(e);
    }
}

void CoreRuntime::dispatch(EngineEvent const& event)
{
    SegScope findScope(Seg::kFind);
    auto state = mTable.find(event.handle);
    findScope.stop();
    if (!state)
    {
        countAndLog(
            mCounters.lateResponses, LogLevel::kDebug, "response_late", {{"client_id", std::to_string(event.handle)}});
        return;
    }
    auto& s = *state;
    bool needCancel = false;
    {
        SegScope lockScope(Seg::kLockWait);
        std::lock_guard<std::mutex> lock(s.mutex);
        lockScope.stop();
        bool const terminalEvent = event.terminal || event.finish == OEH_FINISH_ERROR;
        if (s.engineDone || s.cancelPending)
        {
            if (terminalEvent)
            {
                s.engineDone = true;
                s.cancelPending = false;
                mTable.remove(s.clientId);
            }
            return;
        }
        if (event.finish == OEH_FINISH_ERROR && (event.errorFlags & OEH_ERR_HOST_DECODE) != 0)
        {
            countAndLog(mCounters.decodeErrors, LogLevel::kError, "response_decode_error",
                {{"request_id", s.requestId},
                    {"error", event.errorMessage != nullptr ? *event.errorMessage : std::string()}});
        }
        EventFormatter::Output out;
        {
            SegScope formatScope(Seg::kFormat);
            s.formatter.format(event, out);
        }
        auto const usage = s.formatter.usage();
        SegScope enqueueScope(Seg::kEnqueue);
        for (auto& message : out.messages)
        {
            if (!enqueueLocked(s, OutboundMessage{std::move(message), false, usage}))
            {
                needCancel = overloadLocked(s, OverloadReason::kQueueFull);
                break;
            }
        }
        enqueueScope.stop();
        if (out.terminal && !s.stalled)
        {
            s.terminalQueued = true;
            s.engineDone = true;
            mTable.remove(s.clientId);
            bool const failed = event.finish == OEH_FINISH_ERROR || out.abortEngine;
            (failed ? mCounters.engineErrors : mCounters.completed).fetch_add(1);
            if (out.abortEngine)
            {
                needCancel = true;
                mCounters.abortsHostError.fetch_add(1);
            }
            if (!s.queue.empty())
            {
                s.queue.back().terminal = true;
            }
            else if (s.writing)
            {
                s.current.terminal = true; // only the flag; gRPC reads the message, not this struct field
            }
            else
            {
                finishLocked(s, grpc::Status::OK);
            }
        }
        SegScope pumpScope(Seg::kPumpRecv);
        pumpLocked(s, Seg::kStartWriteRecv);
    }
    if (needCancel)
    {
        sendCancel(s.clientId);
    }
}

bool CoreRuntime::enqueueLocked(StreamState& s, OutboundMessage msg)
{
    if (s.queuedEvents >= mConfig.maxQueuedMessages)
    {
        return false;
    }
    s.queuedEvents += msg.events;
    // Only behind a write in flight, and only into the tail: s.current (being written) is never touched, and a
    // folded event goes out with the tail, no later than it would have on its own.
    if (mConfig.coalesce && s.writing && !s.queue.empty() && !s.queue.back().terminal
        && canCoalesce(s.queue.back().message, msg.message, mConfig.coalesceMaxTokens))
    {
        SegScope coalesceScope(Seg::kCoalesce);
        auto& tail = s.queue.back();
        coalesceInto(tail.message, msg.message);
        tail.events += msg.events;
        tail.usage = msg.usage;
        mCounters.coalesced.fetch_add(msg.events, std::memory_order_relaxed);
    }
    else
    {
        s.queue.push_back(std::move(msg));
    }
    if (s.queuedEvents > s.maxDepth)
    {
        s.maxDepth = s.queuedEvents;
        raiseMax(mCounters.maxQueueDepth, s.maxDepth);
    }
    if (s.queue.size() > s.maxDepthMessages)
    {
        s.maxDepthMessages = s.queue.size();
        raiseMax(mCounters.maxQueueMessages, s.maxDepthMessages);
    }
    return true;
}

void CoreRuntime::pumpLocked(StreamState& s, Seg startWriteSeg)
{
    if (s.writing || s.finishCalled || s.sink == nullptr || s.queue.empty())
    {
        return;
    }
    s.current = std::move(s.queue.front());
    s.queue.pop_front();
    s.queuedEvents -= s.current.events;
    s.writing = true;
    injectPoint(InjectSite::kHs);
    s.writeSince = SteadyClock::now();
    SegScope writeScope(startWriteSeg);
    s.sink->startWrite(&s.current.message);
}

void CoreRuntime::finishLocked(StreamState& s, grpc::Status status)
{
    if (s.finishCalled || s.sink == nullptr)
    {
        return;
    }
    s.finishCalled = true;
    s.sink->finish(std::move(status));
}

bool CoreRuntime::overloadLocked(StreamState& s, OverloadReason reason)
{
    if (s.stalled || s.finishCalled || s.sink == nullptr)
    {
        return false;
    }
    s.stalled = true;
    auto const usage = s.writing ? s.current.usage : s.formatter.usage();
    s.queue.clear();
    if (s.writing)
    {
        s.current.terminal = false; // the error event follows it
    }
    s.queue.push_back(OutboundMessage{
        makeErrorResponse(s.requestId, kStallMessage, usage, oe::ERROR_CODE_OVERLOADED, true), true, usage});
    s.queuedEvents = 1;
    s.terminalQueued = true;
    bool const needCancel = !s.engineDone;
    s.engineDone = true;
    s.cancelPending = false;
    mTable.remove(s.clientId);
    mTable.releaseRequestId(s.requestId, s.clientId);
    if (reason == OverloadReason::kStall)
    {
        mCounters.stalls.fetch_add(1);
        mCounters.abortsStall.fetch_add(1);
    }
    else
    {
        mCounters.abortsQueueFull.fetch_add(1);
    }
    logEvent(LogLevel::kWarning, "stream_overloaded",
        {{"request_id", s.requestId}, {"reason", reason == OverloadReason::kStall ? "stall" : "queue_full"},
            {"written", std::to_string(s.written)}});
    pumpLocked(s);
    return needCancel;
}

void CoreRuntime::onWriteDone(std::shared_ptr<StreamState> const& state, bool ok)
{
    SegScope doneScope(Seg::kWriteDone);
    auto& s = *state;
    std::lock_guard<std::mutex> lock(s.mutex);
    s.writing = false;
    if (!ok)
    {
        return; // the RPC is broken; OnCancel / OnDone follow
    }
    mCounters.hs.fetch_add(1);
    mCounters.hsEvents.fetch_add(s.current.events, std::memory_order_relaxed);
    if (s.current.message.has_token())
    {
        auto const tokens = static_cast<std::size_t>(s.current.message.token().tokens_size());
        mCounters.hsTokenMsgs.fetch_add(1, std::memory_order_relaxed);
        mCounters.hsTokens.fetch_add(tokens, std::memory_order_relaxed);
        mCounters.tokensPerTokenMsg[GenerateCounters::tokensPerTokenMsgBucket(tokens)].fetch_add(
            1, std::memory_order_relaxed);
    }
    ++s.written;
    if (s.current.terminal)
    {
        finishLocked(s, grpc::Status::OK);
        return;
    }
    pumpLocked(s, Seg::kStartWriteGrpc);
}

void CoreRuntime::onRpcCancel(std::shared_ptr<StreamState> const& state)
{
    auto& s = *state;
    bool needCancel = false;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        s.queue.clear();
        s.queuedEvents = 0;
        if (!s.engineDone && !s.cancelPending)
        {
            needCancel = true;
            s.cancelPending = true;
            s.cancelDeadline = SteadyClock::now() + mConfig.cancelGrace;
            mCounters.abortsClientCancel.fetch_add(1);
        }
        finishLocked(s, grpc::Status(grpc::StatusCode::CANCELLED, "cancelled"));
    }
    mTable.releaseRequestId(s.requestId, s.clientId);
    if (needCancel)
    {
        sendCancel(s.clientId);
    }
}

void CoreRuntime::onRpcDone(std::shared_ptr<StreamState> const& state)
{
    auto& s = *state;
    bool needCancel = false;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        s.sink = nullptr;
        s.queue.clear();
        s.queuedEvents = 0;
        if (!s.engineDone && !s.cancelPending)
        {
            needCancel = true;
            s.cancelPending = true;
            s.cancelDeadline = SteadyClock::now() + mConfig.cancelGrace;
            mCounters.abortsClientCancel.fetch_add(1);
        }
    }
    mTable.releaseRequestId(s.requestId, s.clientId);
    {
        std::lock_guard<std::mutex> lock(mLiveMutex);
        mLive.erase(state.get());
    }
    if (needCancel)
    {
        sendCancel(s.clientId);
    }
}

void CoreRuntime::watchdogTick(SteadyClock::time_point now)
{
    std::vector<std::shared_ptr<StreamState>> live;
    {
        std::lock_guard<std::mutex> lock(mLiveMutex);
        live.reserve(mLive.size());
        for (auto const& [ptr, state] : mLive)
        {
            live.push_back(state);
        }
    }
    auto nextDue = SteadyClock::time_point::max();
    for (auto const& state : live)
    {
        bool needCancel = false;
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            if (state->writing && !state->finishCalled)
            {
                auto const due = state->writeSince + mConfig.stallTimeout;
                if (now >= due)
                {
                    needCancel = overloadLocked(*state, OverloadReason::kStall);
                }
                else
                {
                    nextDue = std::min(nextDue, due);
                }
            }
        }
        if (needCancel)
        {
            sendCancel(state->clientId);
        }
    }
    mNextStallDue.store(nextDue.time_since_epoch().count());
    for (auto const& state : mTable.snapshot())
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->cancelPending && now >= state->cancelDeadline)
        {
            state->cancelPending = false;
            state->engineDone = true;
            mTable.remove(state->clientId);
            countAndLog(mCounters.cancelTimeouts, LogLevel::kWarning, "cancel_timeout",
                {{"request_id", state->requestId}, {"client_id", std::to_string(state->clientId)}});
        }
    }
}

void CoreRuntime::onEngineDead()
{
    flushDispatch(); // the responses the lane delivered before the end are dispatched first
    mEngineDead.store(true);
    std::size_t ended = 0;
    for (auto const& state : mTable.snapshot())
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (endForDeadEngineLocked(*state))
        {
            ++ended;
        }
    }
    logEvent(LogLevel::kError, "engine_dead", {{"streams_ended", std::to_string(ended)}});
}

bool CoreRuntime::endForDeadEngineLocked(StreamState& s)
{
    if (s.engineDone)
    {
        return false;
    }
    s.engineDone = true;
    mTable.remove(s.clientId);
    if (s.cancelPending)
    {
        s.cancelPending = false;
        return false;
    }
    mCounters.abortsEngineDead.fetch_add(1);
    if (!s.terminalQueued && !s.finishCalled && s.sink != nullptr)
    {
        auto const usage = s.formatter.usage();
        s.queue.push_back(OutboundMessage{makeErrorResponse(s.requestId, kEngineDeadMessage, usage), true, usage});
        s.queuedEvents += 1;
        s.terminalQueued = true;
        pumpLocked(s);
    }
    return true;
}

void CoreRuntime::discardPrepared(void* prepared) noexcept
{
    if (prepared == nullptr || mAdapter->discard == nullptr)
    {
        return;
    }
    try
    {
        mAdapter->discard(mAdapter->self, prepared);
    }
    catch (...)
    {
        logEvent(LogLevel::kError, "discard_failed", {});
    }
}

CoreRuntime::AbortResult CoreRuntime::abort(std::string const& requestId)
{
    auto const clientId = mTable.findRequestId(requestId);
    if (!clientId)
    {
        return AbortResult::kNotFound;
    }
    auto state = mTable.find(*clientId);
    if (!state)
    {
        return AbortResult::kNotFound;
    }
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->engineDone || state->cancelPending)
        {
            return AbortResult::kNotFound;
        }
    }
    mCounters.abortsControl.fetch_add(1);
    return sendCancel(*clientId) ? AbortResult::kAborted : AbortResult::kFailed;
}

bool CoreRuntime::abortRequest(std::string const& requestId)
{
    return abort(requestId) == AbortResult::kAborted;
}

CoreRuntime::AbortAllResult CoreRuntime::abortAll()
{
    std::vector<std::uint64_t> toCancel;
    for (auto const& state : mTable.snapshot())
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (!state->engineDone && !state->cancelPending)
        {
            toCancel.push_back(state->clientId);
        }
    }
    AbortAllResult result;
    for (auto const id : toCancel)
    {
        mCounters.abortsControl.fetch_add(1);
        (sendCancel(id) ? result.aborted : result.failed) += 1;
    }
    return result;
}

CoreRuntime::QueueStats CoreRuntime::queueStats() const
{
    std::vector<std::shared_ptr<StreamState>> live;
    {
        std::lock_guard<std::mutex> lock(mLiveMutex);
        live.reserve(mLive.size());
        for (auto const& [ptr, state] : mLive)
        {
            live.push_back(state);
        }
    }
    QueueStats stats;
    for (auto const& state : live)
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        stats.queued += state->queue.size();
        stats.queuedEvents += state->queuedEvents;
        stats.maxQueued = std::max(stats.maxQueued, state->queue.size());
        stats.writing += state->writing ? 1 : 0;
    }
    for (auto const& shard : mShards)
    {
        std::lock_guard<std::mutex> lock(shard->mutex);
        stats.dispatchQueuedFrames += shard->queue.size();
    }
    return stats;
}

void CoreRuntime::beginDrain()
{
    mDraining.store(true);
    std::vector<std::uint64_t> toCancel;
    for (auto const& state : mTable.snapshot())
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (!state->engineDone && !state->cancelPending)
        {
            toCancel.push_back(state->clientId);
        }
    }
    for (auto const id : toCancel)
    {
        mCounters.abortsShutdown.fetch_add(1);
        sendCancel(id);
    }
    logEvent(LogLevel::kInfo, "drain_begin", {{"cancelled", std::to_string(toCancel.size())}});
}

bool CoreRuntime::waitDrained(SteadyClock::time_point deadline)
{
    while (mTable.size() > 0)
    {
        if (SteadyClock::now() >= deadline)
        {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds{10});
    }
    return true;
}

bool CoreRuntime::sendCancel(std::uint64_t clientId)
{
    bool ok = false;
    if (mConfig.dropCancels)
    {
        logEvent(LogLevel::kWarning, "cancel_dropped", {{"client_id", std::to_string(clientId)}});
        mCounters.cancelsSent.fetch_add(1);
        return true;
    }
    try
    {
        ok = mAdapter->cancel(mAdapter->self, clientId) == 0;
    }
    catch (std::exception const& e)
    {
        logEvent(
            LogLevel::kError, "cancel_build_failed", {{"client_id", std::to_string(clientId)}, {"error", e.what()}});
    }
    catch (...)
    {
        logEvent(LogLevel::kError, "cancel_build_failed", {{"client_id", std::to_string(clientId)}});
    }
    (ok ? mCounters.cancelsSent : mCounters.cancelsRefused).fetch_add(1);
    return ok;
}

GenerateCounters const& CoreRuntime::getCounters() const noexcept
{
    return mCounters;
}

StreamTable const& CoreRuntime::getTable() const noexcept
{
    return mTable;
}

std::size_t CoreRuntime::liveStreams() const
{
    std::lock_guard<std::mutex> lock(mLiveMutex);
    return mLive.size();
}

bool CoreRuntime::isEngineDead() const noexcept
{
    return mEngineDead.load();
}

std::uint64_t CoreRuntime::adapterEventCalls() const noexcept
{
    return mAdapterEventCalls.load(std::memory_order_relaxed);
}

std::uint64_t CoreRuntime::adapterEvents() const noexcept
{
    return mAdapterEvents.load(std::memory_order_relaxed);
}

} // namespace tensorrt_llm::oehost
