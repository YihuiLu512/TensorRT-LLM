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

//! The Generate data plane of the engine host core. CoreRuntime owns the in-flight table and connects an engine
//! adapter (oehost_adapter.h) to the gRPC streams:
//!   - gRPC callback threads: generate() creates one ServerWriteReactor per call, has the adapter prepare the
//!     engine request and submits it; OnWriteDone writes the next queued message (one write in flight per stream);
//!     OnCancel cancels the engine request (oeh_adapter.cancel).
//!   - the adapter's result thread (TRT-LLM: d1-ipc-recv): onEvents() takes one event batch. With
//!     GenerateConfig::dispatchThreads = 0 it also formats every event and queues the messages on its stream;
//!     otherwise it copies the events to the d1-dispatch-<k> threads, each event to thread (handle counter mod N),
//!     one batch per thread and call. Either way the events of one request are dispatched by one thread in order.
//!     onEngineDead() first waits for the dispatch threads to finish what was delivered before it, then ends every
//!     stream.
//!   - d1-dispatch-<k>: format, queue and (when the stream is idle) start the write of each event it is given.
//!     With GenerateConfig::coalesce, a token event queued while the stream has a write in flight is folded into
//!     the token event at the tail of its queue (coalesce.h); an idle stream still writes every event by itself.
//!   - d1-watchdog: stall detection (a message not written for stallTimeout) and the cancel grace period.

#include "tensorrt_llm/openengine_host/coalesce.h"
#include "tensorrt_llm/openengine_host/eventFormatter.h"
#include "tensorrt_llm/openengine_host/oehost_adapter.h"
#include "tensorrt_llm/openengine_host/segTime.h"
#include "tensorrt_llm/openengine_host/streamTable.h"

#include "openengine/v1/generation.pb.h"

#include <grpcpp/support/server_callback.h>
#include <grpcpp/support/status.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace grpc
{
class CallbackServerContext;
} // namespace grpc

namespace tensorrt_llm::oehost
{

struct GenerateConfig
{
    //! Per-stream outbound bound (front-end backlog gate value), in formatted events: a coalesced message counts
    //! once per event it carries, so coalescing does not move the point where a slow reader is overloaded.
    std::size_t maxQueuedMessages = 4096;
    std::chrono::milliseconds stallTimeout{30000}; //!< RESPONSE_STALL_TIMEOUT_SECONDS.
    std::chrono::milliseconds cancelGrace{5000};   //!< How long a cancelled request waits for its terminal response.
    std::chrono::milliseconds watchdogPeriod{0};   //!< 0: stallTimeout / 30, clamped to [5 ms, 1 s].
    std::uint32_t maxInflight = 0;                 //!< 0: unlimited.
    //! 0: d1-ipc-recv dispatches every item itself. N > 0: N d1-dispatch-<k> threads (started by start()).
    std::uint32_t dispatchThreads = 0;
    //! Frames queued per dispatch thread before d1-ipc-recv waits (and the lane backs up to rank0).
    std::size_t dispatchQueueFrames = 64;
    //! Fold token events queued behind an in-flight write into the queue's tail message (--coalesce-on-backlog).
    bool coalesce = true;
    //! Most tokens one coalesced TokenOutput carries (--coalesce-max-tokens); 1 never coalesces.
    std::size_t coalesceMaxTokens = kDefaultCoalesceMaxTokens;
    //! Tests only (V-16 positive control): cancellations are counted as sent but never reach the engine.
    bool dropCancels = false;
};

//! Monotonic counters (D-22) plus a few gauges; all relaxed atomics.
struct GenerateCounters
{
    std::atomic<std::uint64_t> received{0};      //!< Generate calls (trtllm.counters.generate_received).
    std::atomic<std::uint64_t> accepted{0};      //!< Requests submitted to the engine (generate_accepted).
    std::atomic<std::uint64_t> hr{0};            //!< Requests submitted to the engine (oeh_adapter.submit).
    std::atomic<std::uint64_t> hf{0};            //!< Event batches received (oeh_sink.on_events calls).
    std::atomic<std::uint64_t> hd{0};            //!< Events received.
    std::atomic<std::uint64_t> hs{0};            //!< GenerateResponse messages written to clients (gRPC writes).
    std::atomic<std::uint64_t> hsTokenMsgs{0};   //!< TokenOutput messages written.
    std::atomic<std::uint64_t> hsTokens{0};      //!< TokenInfo entries in the TokenOutput messages written.
    std::atomic<std::uint64_t> hsEvents{0};      //!< Formatted events in the written messages.
    std::atomic<std::uint64_t> coalesced{0};     //!< Events folded into a queued message.
    std::atomic<std::uint64_t> rejected{0};      //!< Calls failed before submission.
    std::atomic<std::uint64_t> submitFailed{0};  //!< The adapter refused a prepared request.
    std::atomic<std::uint64_t> decodeErrors{0};  //!< Error events with OEH_ERR_HOST_DECODE.
    std::atomic<std::uint64_t> unroutable{0};    //!< Results the adapter could not route (oeh_event_batch.n_dropped).
    std::atomic<std::uint64_t> lateResponses{0}; //!< Events for handles no longer in the table.
    std::atomic<std::uint64_t> stalls{0};
    std::atomic<std::uint64_t> abortsClientCancel{0};
    std::atomic<std::uint64_t> abortsStall{0};
    std::atomic<std::uint64_t> abortsQueueFull{0};
    std::atomic<std::uint64_t> abortsEngineDead{0};
    std::atomic<std::uint64_t> abortsShutdown{0};
    std::atomic<std::uint64_t> abortsControl{0};
    std::atomic<std::uint64_t> abortsHostError{0}; //!< Error events (the engine request is cancelled).
    std::atomic<std::uint64_t> cancelsSent{0};
    std::atomic<std::uint64_t> cancelsRefused{0};
    std::atomic<std::uint64_t> cancelTimeouts{0};   //!< Cancelled requests dropped after cancelGrace.
    std::atomic<std::uint64_t> completed{0};        //!< Streams whose engine request ended normally (final result).
    std::atomic<std::uint64_t> engineErrors{0};     //!< Streams ended by an engine error or a formatting error.
    std::atomic<std::uint64_t> maxQueueDepth{0};    //!< Largest per-stream outbound queue seen, in events.
    std::atomic<std::uint64_t> maxQueueMessages{0}; //!< Largest per-stream outbound queue seen, in messages.
    //! Written TokenOutput messages by token count: [1], [2], ..., [8], [9, 16], [17, 32], [33, 64], [65, inf).
    std::array<std::atomic<std::uint64_t>, 12> tokensPerTokenMsg{};

    //! Bucket bounds of tokensPerTokenMsg: {lo, hi}, hi 0 for the open last bucket.
    [[nodiscard]] static std::array<std::pair<std::uint32_t, std::uint32_t>, 12> tokensPerTokenMsgBuckets() noexcept;
    [[nodiscard]] static std::size_t tokensPerTokenMsgBucket(std::size_t tokens) noexcept;
};

//! Hooks for the parts of the adapter's sink that concern the host as a whole (Control, main). Each may be empty.
struct EngineSideHooks
{
    std::function<void()> engineDead; //!< After every stream has been ended (oeh_sink.on_engine_dead).
    std::function<void(bool)> health; //!< oeh_sink.on_health.
    std::function<void(std::string const& reason, std::string const& message, int exitCode)> gone; //!< on_gone.
};

class CoreRuntime
{
public:
    //! adapter: the adapter's function table; not owned, must outlive the runtime. handleBase: the StreamTable's
    //! handle base (0 in the host: handles 1, 2, ...).
    CoreRuntime(oeh_adapter const* adapter, GenerateConfig config = {}, std::uint64_t handleBase = 0);
    CoreRuntime(CoreRuntime const&) = delete;
    CoreRuntime& operator=(CoreRuntime const&) = delete;
    virtual ~CoreRuntime();

    //! The sink to hand to the adapter (oeh_adapter.start); valid for the runtime's life.
    [[nodiscard]] oeh_sink const* sink() const noexcept;
    //! Replaces the engine-side hooks (call before the adapter starts).
    void setEngineSideHooks(EngineSideHooks hooks);
    //! The gRPC status code (1..16) of a Generate refused because the engine is dead (META "engine_dead_code";
    //! default INTERNAL). Other values are ignored.
    void setEngineDeadCode(int code) noexcept;

    //! Starts the d1-watchdog thread and the dispatch threads (GenerateConfig::dispatchThreads).
    void start();
    //! Stops the watchdog and the dispatch threads (after they dispatched what is queued); later batches are
    //! dispatched by the caller. Streams are left as they are (shut the gRPC server down first).
    void stop();

    //! Inference.Generate handler body: returns the reactor for the call.
    grpc::ServerWriteReactor<openengine::v1::GenerateResponse>* generate(
        grpc::CallbackServerContext* context, openengine::v1::GenerateRequest const* request);

    //! oeh_sink.on_events: one batch of engine events (the adapter's result thread).
    void onEvents(oeh_event_batch const& batch);
    //! The engine is gone (oeh_sink.on_engine_dead), or a drain whose cancellations the engine left unanswered
    //! (main). Every in-flight stream ends with an INTERNAL error event; later calls fail.
    void onEngineDead();

    enum class AbortResult
    {
        kAborted,  //!< The engine request was cancelled (oeh_adapter.cancel).
        kNotFound, //!< The id is not in flight (finished, never seen, or already being cancelled).
        kFailed,   //!< The adapter could not cancel it.
    };

    //! Control.Abort for one request id: cancels the engine request, the stream stays open and ends with the engine's
    //! cancelled event.
    AbortResult abort(std::string const& requestId);
    //! abort(requestId) == kAborted.
    bool abortRequest(std::string const& requestId);

    struct AbortAllResult
    {
        std::size_t aborted = 0;
        std::size_t failed = 0;
    };

    //! Control.Abort(all_requests): abort() for every request in flight.
    AbortAllResult abortAll();

    //! Outbound queue depths over the streams whose RPC is not done (diagnostics).
    struct QueueStats
    {
        std::size_t queued = 0;               //!< Messages formatted but not yet written, over all streams.
        std::size_t queuedEvents = 0;         //!< The events those messages carry.
        std::size_t maxQueued = 0;            //!< Largest single-stream queue.
        std::size_t writing = 0;              //!< Streams with a write in flight.
        std::size_t dispatchQueuedFrames = 0; //!< Frames waiting for a dispatch thread, over all of them.
    };

    [[nodiscard]] QueueStats queueStats() const;

    //! Shutdown: new calls fail with UNAVAILABLE, every in-flight request is cancelled.
    void beginDrain();
    //! Waits until no request is in flight (or deadline). true when drained.
    bool waitDrained(SteadyClock::time_point deadline);

    //! One watchdog pass at now (public for tests).
    void watchdogTick(SteadyClock::time_point now);

    [[nodiscard]] GenerateCounters const& getCounters() const noexcept;
    [[nodiscard]] StreamTable const& getTable() const noexcept;
    [[nodiscard]] std::size_t liveStreams() const;
    [[nodiscard]] bool isEngineDead() const noexcept;
    //! Events delivered by the adapter (oeh_sink.on_events calls and events in them).
    [[nodiscard]] std::uint64_t adapterEventCalls() const noexcept;
    [[nodiscard]] std::uint64_t adapterEvents() const noexcept;

    // Reactor callbacks.
    void onWriteDone(std::shared_ptr<StreamState> const& state, bool ok);
    void onRpcCancel(std::shared_ptr<StreamState> const& state);
    void onRpcDone(std::shared_ptr<StreamState> const& state);

private:
    enum class OverloadReason
    {
        kStall,
        kQueueFull,
    };

    //! One event batch owned by a dispatch thread (copied from the adapter's borrowed batch).
    struct OwnedBatch
    {
        struct Event
        {
            std::uint64_t handle = 0;
            std::uint32_t tokenOff = 0;
            std::uint32_t tokenCount = 0;
            std::uint8_t finish = OEH_FINISH_NONE;
            std::uint8_t stopKind = OEH_STOP_NONE;
            std::int64_t stopToken = -1;
            std::uint32_t cachedTokens = 0;
            bool terminal = false;
            bool hasCompletion = false;
            std::uint32_t completionTokens = 0;
            std::uint32_t errorCode = 0;
            std::uint8_t errorFlags = 0;
            std::int32_t errorIndex = -1;
        };

        std::vector<Event> events;
        std::vector<std::int32_t> tokens;
        std::vector<float> logprobs;        //!< Parallel to tokens when the adapter gave logprobs.
        std::vector<std::uint32_t> candOff; //!< Parallel to tokens when the adapter gave candidates.
        std::vector<std::uint8_t> candCnt;
        std::vector<std::int32_t> candTokens;
        std::vector<float> candLogprobs;
        std::vector<std::string> errors;
    };

    void dispatch(EngineEvent const& event);
    void dispatchOwned(OwnedBatch const& batch);
    //! startWriteSeg: the segment timer the startWrite call is counted in (which thread pumps).
    void pumpLocked(StreamState& s, Seg startWriteSeg = Seg::kStartWriteGrpc);
    void finishLocked(StreamState& s, grpc::Status status);
    //! Ends s as a stream of a dead engine (engine-dead error event) unless its engine request already ended; removes
    //! it from the table. Returns whether it counted as ended by the engine's death.
    bool endForDeadEngineLocked(StreamState& s);
    //! oeh_adapter.discard for a prepared request that is not submitted.
    void discardPrepared(void* prepared) noexcept;
    //! Queues msg (false when it would exceed the bound; the caller then overloads the stream).
    bool enqueueLocked(StreamState& s, OutboundMessage msg);
    //! E-10: abort the engine request, release the request id, drop what is queued behind the message being written
    //! and queue a retryable OVERLOADED error after it. Returns whether a CancellingRequest must be sent.
    bool overloadLocked(StreamState& s, OverloadReason reason);
    //! true when the adapter accepted the cancellation.
    bool sendCancel(std::uint64_t clientId);
    void watchdogLoop();

    //! One dispatch thread and its queue of item batches (one batch per frame).
    struct DispatchShard
    {
        std::mutex mutex;
        std::condition_variable work;  //!< A batch was queued, or stop.
        std::condition_variable space; //!< A batch was taken off the queue.
        std::condition_variable idle;  //!< The queue is empty and no batch is being dispatched.
        std::deque<OwnedBatch> queue;
        bool busy = false;
        bool stop = false;
        std::thread thread;
    };

    void dispatchLoop(DispatchShard& shard, std::size_t index);
    //! Waits until every dispatch thread has dispatched what was queued before the call.
    void flushDispatch();

    static void sinkOnEvents(void* ctx, oeh_event_batch const* batch);
    static void sinkOnEngineDead(void* ctx, oeh_bytes reason);
    static void sinkOnHealth(void* ctx, int serving);
    static void sinkOnGone(void* ctx, oeh_bytes reason, oeh_bytes message, int exitCode);

    oeh_adapter const* mAdapter;
    oeh_sink mSink{};
    EngineSideHooks mHooks;
    GenerateConfig mConfig;
    StreamTable mTable;
    GenerateCounters mCounters;
    std::atomic<bool> mEngineDead{false};
    std::atomic<int> mEngineDeadCode{13}; //!< gRPC code of a Generate refused because the engine is dead.
    std::atomic<bool> mEngineDeadReported{false};
    std::atomic<std::uint64_t> mAdapterEventCalls{0};
    std::atomic<std::uint64_t> mAdapterEvents{0};
    std::atomic<bool> mDraining{false};

    mutable std::mutex mLiveMutex;
    std::unordered_map<StreamState*, std::shared_ptr<StreamState>> mLive; //!< Streams whose RPC is not done.

    std::mutex mWatchdogMutex;
    std::condition_variable mWatchdogCv;
    bool mWatchdogStop = false;
    //! Earliest writeSince + stallTimeout still in the future at the last tick (steady-clock ticks; max when none):
    //! the watchdog wakes then instead of at the next period, so a stall is detected on time, not up to a period late.
    std::atomic<SteadyClock::rep> mNextStallDue{SteadyClock::time_point::max().time_since_epoch().count()};
    std::thread mWatchdog;

    std::vector<std::unique_ptr<DispatchShard>> mShards;
    std::atomic<bool> mShardsRunning{false}; //!< onBatch hands items to the dispatch threads.
    std::mutex mShardsStateMutex;
    std::condition_variable mShardsStateCv;
    bool mShardsJoined = false; //!< stop() joined the dispatch threads (guarded by mShardsStateMutex).
};

} // namespace tensorrt_llm::oehost
