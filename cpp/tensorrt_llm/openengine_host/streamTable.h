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

//! In-flight request table of the engine host core: request handle <-> stream state, plus the set of active
//! OpenEngine request ids (the Python host's ActiveRequest registry). Sharded; every method is thread-safe.
//! A handle is handleBase | counter, counter starting at 1. The core uses handleBase 0 (handles 1, 2, ...; the
//! adapter maps them to engine ids); the default handleBase is the TRT-LLM host's client id namespace
//! (namespaceClientId(1, 0)), so that a table on its own hands out executor client ids.

#include "tensorrt_llm/openengine_host/eventFormatter.h"
#include "tensorrt_llm/openengine_host/formatParams.h"

#include <grpcpp/support/status.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace tensorrt_llm::oehost
{

using SteadyClock = std::chrono::steady_clock;

//! Frontend id of the host in the multi-frontend namespace (lane 1; lane 0 belongs to the launcher).
inline constexpr std::uint64_t kHostFrontendId = 1;
inline constexpr unsigned kFrontendIdShift = 57;
inline constexpr std::uint64_t kClientCounterMask = (std::uint64_t{1} << kFrontendIdShift) - 1;

//! namespace_client_id(frontendId, counter) of tensorrt_llm/executor/utils.py.
[[nodiscard]] constexpr std::uint64_t namespaceClientId(std::uint64_t frontendId, std::uint64_t counter) noexcept
{
    return (frontendId << kFrontendIdShift) | (counter & kClientCounterMask);
}

//! Where a stream's messages go; implemented by the gRPC reactor. Called with StreamState::mutex held, one write at a
//! time, never after finish().
class StreamSink
{
public:
    virtual ~StreamSink() = default;
    virtual void startWrite(openengine::v1::GenerateResponse const* message) = 0;
    virtual void finish(grpc::Status status) = 0;
};

struct OutboundMessage
{
    openengine::v1::GenerateResponse message;
    bool terminal = false;    //!< Finish the RPC with OK once this message is written.
    UsageCounts usage;        //!< Request usage when the message was formatted (for a stall error after it).
    std::uint32_t events = 1; //!< Formatted events this message carries (more than 1 once events were coalesced).
};

//! State of one Generate stream. Fields below the mutex are guarded by it.
struct StreamState
{
    StreamState(std::uint64_t clientId, StreamParams params);

    std::uint64_t const clientId; //!< The request handle.
    std::string const requestId;
    SteadyClock::time_point const startedAt;

    std::mutex mutex;
    EventFormatter formatter;
    std::deque<OutboundMessage> queue; //!< Formatted, not yet written.
    std::size_t queuedEvents = 0;      //!< Sum of the queued messages' events (what the queue bound counts).
    OutboundMessage current;           //!< The message being written while writing is true.
    bool writing = false;
    SteadyClock::time_point writeSince{};
    StreamSink* sink = nullptr;       //!< nullptr once the RPC is done.
    bool engineDone = false;          //!< No further engine response is expected; not in the client id table.
    bool cancelPending = false;       //!< RPC gone; waiting for the engine's terminal response (or the grace period).
    SteadyClock::time_point cancelDeadline{};
    bool terminalQueued = false;      //!< The stream's last message is queued or being written.
    bool stalled = false;             //!< The watchdog or the queue bound aborted the stream.
    bool finishCalled = false;
    std::size_t maxDepth = 0;         //!< Largest queuedEvents seen.
    std::size_t maxDepthMessages = 0; //!< Largest queue.size() seen.
    std::uint64_t written = 0;
};

class StreamTable
{
public:
    explicit StreamTable(std::size_t shards = 64, std::uint64_t handleBase = namespaceClientId(kHostFrontendId, 0));
    StreamTable(StreamTable const&) = delete;
    StreamTable& operator=(StreamTable const&) = delete;

    //! A fresh handle: handleBase | counter, counter starting at 1 (with the default base, namespaceClientId(1,
    //! counter)).
    [[nodiscard]] std::uint64_t nextClientId() noexcept;

    //! Marks requestId active for clientId; false when it is already active.
    [[nodiscard]] bool reserveRequestId(std::string const& requestId, std::uint64_t clientId);
    //! Releases requestId if it is still held by clientId (a later request may have reused the id).
    void releaseRequestId(std::string const& requestId, std::uint64_t clientId);
    [[nodiscard]] std::optional<std::uint64_t> findRequestId(std::string const& requestId) const;
    [[nodiscard]] std::size_t activeRequestIds() const;

    //! false when the client id is already present.
    bool insert(std::shared_ptr<StreamState> state);
    [[nodiscard]] std::shared_ptr<StreamState> find(std::uint64_t clientId) const;
    //! Removes and returns the entry; nullptr when absent.
    std::shared_ptr<StreamState> remove(std::uint64_t clientId);
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] std::vector<std::shared_ptr<StreamState>> snapshot() const;

private:
    struct Shard
    {
        mutable std::mutex mutex;
        std::unordered_map<std::uint64_t, std::shared_ptr<StreamState>> byClientId;
        std::unordered_map<std::string, std::uint64_t> byRequestId;
    };

    Shard& shardFor(std::uint64_t clientId) const;
    Shard& shardFor(std::string const& requestId) const;

    std::unique_ptr<Shard[]> mShards;
    std::size_t mShardCount;
    std::uint64_t mHandleBase;
    std::atomic<std::uint64_t> mCounter{0};
    std::atomic<std::size_t> mSize{0};
};

} // namespace tensorrt_llm::oehost
