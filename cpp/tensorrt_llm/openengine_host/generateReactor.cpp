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

#include "tensorrt_llm/openengine_host/generateReactor.h"

#include "tensorrt_llm/openengine_host/segTime.h"

#include "tensorrt_llm/openengine_host/diag.h"
#include "tensorrt_llm/openengine_host/hostLog.h"

#include <grpcpp/server_context.h>

#include <algorithm>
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
    explicit GenerateReactor(GenerateRuntime* runtime)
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
    GenerateRuntime* mRuntime;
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

GenerateRuntime::GenerateRuntime(RequestEncoder encoder, ResponseDecoder decoder, Submit submit, GenerateConfig config)
    : mEncoder(std::move(encoder))
    , mDecoder(std::move(decoder))
    , mSubmit(std::move(submit))
    , mConfig(config)
{
    for (std::uint32_t i = 0; i < mConfig.dispatchThreads; ++i)
    {
        mShards.push_back(std::make_unique<DispatchShard>());
    }
}

GenerateRuntime::~GenerateRuntime()
{
    stop();
}

void GenerateRuntime::start()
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

void GenerateRuntime::stop()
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

void GenerateRuntime::dispatchLoop(DispatchShard& shard, std::size_t index)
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
        auto items = std::move(shard.queue.front());
        shard.queue.pop_front();
        shard.busy = true;
        lock.unlock();
        shard.space.notify_one();
        for (auto const& item : items)
        {
            SegScope dispatchScope(Seg::kDispatch);
            dispatch(item);
        }
        lock.lock();
        shard.busy = false;
        if (shard.queue.empty())
        {
            shard.idle.notify_all();
        }
    }
    shard.idle.notify_all();
}

void GenerateRuntime::flushDispatch()
{
    for (auto& shard : mShards)
    {
        std::unique_lock<std::mutex> lock(shard->mutex);
        shard->idle.wait(lock, [&shard] { return shard->queue.empty() && !shard->busy; });
    }
}

void GenerateRuntime::watchdogLoop()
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

grpc::ServerWriteReactor<oe::GenerateResponse>* GenerateRuntime::generate(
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
        return reject(grpc::StatusCode::INTERNAL, kEngineDeadMessage);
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
    RequestMetadata metadata;
    if (context != nullptr)
    {
        for (auto const& [key, value] : context->client_metadata())
        {
            metadata.emplace_back(std::string(key.data(), key.size()), std::string(value.data(), value.size()));
        }
    }
    EngineRequest built;
    injectPoint(InjectSite::kHr);
    try
    {
        built = mEncoder.build(*request, clientId, metadata);
    }
    catch (std::exception const& e)
    {
        built.status = grpc::Status(grpc::StatusCode::INTERNAL, e.what());
    }
    if (!built.status.ok())
    {
        mTable.releaseRequestId(requestId, clientId);
        mCounters.rejected.fetch_add(1);
        reactor->Finish(built.status);
        return reactor;
    }
    built.params.requestId = requestId;
    auto state = std::make_shared<StreamState>(clientId, std::move(built.params));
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
    if (!mSubmit(std::move(built.pickle)))
    {
        mCounters.submitFailed.fetch_add(1);
        mTable.remove(clientId);
        std::lock_guard<std::mutex> lock(state->mutex);
        state->engineDone = true;
        finishLocked(*state, grpc::Status(grpc::StatusCode::INTERNAL, "failed to submit the request to the engine"));
        return reactor;
    }
    mCounters.hr.fetch_add(1);
    mCounters.accepted.fetch_add(1);
    return reactor;
}

void GenerateRuntime::onBatch(pkl::Document&& batch)
{
    mCounters.hf.fetch_add(1);
    auto decoded = mDecoder.decode(batch);
    for (auto const& reason : decoded.unroutable)
    {
        countAndLog(mCounters.unroutable, LogLevel::kWarning, "response_unroutable", {{"reason", reason}});
    }
    bool const sharded = mShardsRunning.load();
    std::vector<std::vector<ResponseItem>> perShard(sharded ? mShards.size() : 0);
    for (auto& item : decoded.items)
    {
        mCounters.hd.fetch_add(1);
        injectPoint(InjectSite::kHd);
        if (!sharded)
        {
            SegScope dispatchScope(Seg::kDispatch);
            dispatch(item);
            continue;
        }
        // Client ids of this host differ in the counter bits; consecutive requests go to consecutive threads.
        perShard[(item.clientId & kClientCounterMask) % perShard.size()].push_back(std::move(item));
    }
    for (std::size_t k = 0; k < perShard.size(); ++k)
    {
        if (perShard[k].empty())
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
        // dispatches the rest itself, so a request's items still go out in lane order.
        {
            std::unique_lock<std::mutex> lock(mShardsStateMutex);
            mShardsStateCv.wait(lock, [this] { return mShardsJoined; });
        }
        for (auto const& item : perShard[k])
        {
            SegScope dispatchScope(Seg::kDispatch);
            dispatch(item);
        }
    }
}

void GenerateRuntime::dispatch(ResponseItem const& item)
{
    SegScope findScope(Seg::kFind);
    auto state = mTable.find(item.clientId);
    findScope.stop();
    if (!state)
    {
        countAndLog(
            mCounters.lateResponses, LogLevel::kDebug, "response_late", {{"client_id", std::to_string(item.clientId)}});
        return;
    }
    auto& s = *state;
    bool needCancel = false;
    {
        SegScope lockScope(Seg::kLockWait);
        std::lock_guard<std::mutex> lock(s.mutex);
        lockScope.stop();
        bool const terminalItem = item.kind == ResponseItem::Kind::kError || item.isFinal;
        if (s.engineDone || s.cancelPending)
        {
            if (terminalItem)
            {
                s.engineDone = true;
                s.cancelPending = false;
                mTable.remove(s.clientId);
            }
            return;
        }
        if (item.kind == ResponseItem::Kind::kError && item.hostDecodeError)
        {
            countAndLog(mCounters.decodeErrors, LogLevel::kError, "response_decode_error",
                {{"request_id", s.requestId}, {"error", item.errorMessage}});
        }
        StreamFormatter::Output out;
        {
            SegScope formatScope(Seg::kFormat);
            s.formatter.format(item, out);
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
            bool const failed = item.kind == ResponseItem::Kind::kError || out.abortEngine;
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

bool GenerateRuntime::enqueueLocked(StreamState& s, OutboundMessage msg)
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

void GenerateRuntime::pumpLocked(StreamState& s, Seg startWriteSeg)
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

void GenerateRuntime::finishLocked(StreamState& s, grpc::Status status)
{
    if (s.finishCalled || s.sink == nullptr)
    {
        return;
    }
    s.finishCalled = true;
    s.sink->finish(std::move(status));
}

bool GenerateRuntime::overloadLocked(StreamState& s, OverloadReason reason)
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

void GenerateRuntime::onWriteDone(std::shared_ptr<StreamState> const& state, bool ok)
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

void GenerateRuntime::onRpcCancel(std::shared_ptr<StreamState> const& state)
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

void GenerateRuntime::onRpcDone(std::shared_ptr<StreamState> const& state)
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

void GenerateRuntime::watchdogTick(SteadyClock::time_point now)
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

void GenerateRuntime::onEngineDead()
{
    flushDispatch(); // the responses the lane delivered before the end are dispatched first
    mEngineDead.store(true);
    std::size_t ended = 0;
    for (auto const& state : mTable.snapshot())
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->engineDone)
        {
            continue;
        }
        state->engineDone = true;
        mTable.remove(state->clientId);
        if (state->cancelPending)
        {
            state->cancelPending = false;
            continue;
        }
        ++ended;
        mCounters.abortsEngineDead.fetch_add(1);
        if (!state->terminalQueued && !state->finishCalled && state->sink != nullptr)
        {
            auto const usage = state->formatter.usage();
            state->queue.push_back(
                OutboundMessage{makeErrorResponse(state->requestId, kEngineDeadMessage, usage), true, usage});
            state->queuedEvents += 1;
            state->terminalQueued = true;
            pumpLocked(*state);
        }
    }
    logEvent(LogLevel::kError, "engine_dead", {{"streams_ended", std::to_string(ended)}});
}

GenerateRuntime::AbortResult GenerateRuntime::abort(std::string const& requestId)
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

bool GenerateRuntime::abortRequest(std::string const& requestId)
{
    return abort(requestId) == AbortResult::kAborted;
}

GenerateRuntime::AbortAllResult GenerateRuntime::abortAll()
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

GenerateRuntime::QueueStats GenerateRuntime::queueStats() const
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

void GenerateRuntime::beginDrain()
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

bool GenerateRuntime::waitDrained(SteadyClock::time_point deadline)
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

bool GenerateRuntime::sendCancel(std::uint64_t clientId)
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
        ok = mSubmit(mEncoder.buildCancel(clientId));
    }
    catch (std::exception const& e)
    {
        logEvent(
            LogLevel::kError, "cancel_build_failed", {{"client_id", std::to_string(clientId)}, {"error", e.what()}});
    }
    (ok ? mCounters.cancelsSent : mCounters.cancelsRefused).fetch_add(1);
    return ok;
}

GenerateCounters const& GenerateRuntime::getCounters() const noexcept
{
    return mCounters;
}

StreamTable const& GenerateRuntime::getTable() const noexcept
{
    return mTable;
}

std::size_t GenerateRuntime::liveStreams() const
{
    std::lock_guard<std::mutex> lock(mLiveMutex);
    return mLive.size();
}

bool GenerateRuntime::isEngineDead() const noexcept
{
    return mEngineDead.load();
}

} // namespace tensorrt_llm::oehost
