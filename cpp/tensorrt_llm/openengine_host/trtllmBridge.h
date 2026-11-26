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

//! The data plane of the TRT-LLM adapter (oehost_adapter.h): requests become GenerationRequest frames for rank0
//! (RequestEncoder), rank0 result frames become event batches (ResponseDecoder + TrtllmEventizer). The engine id of
//! handle h is namespaceClientId(1, h), the client id namespace of this frontend (lane 1).
//!
//! Threads: prepare / submit / cancel run on the core's gRPC and dispatch threads; onBatch runs on the result thread
//! (d1-ipc-recv) and delivers one on_events call per frame. The per-request formatting state is created by submit
//! and dropped with the request's terminal event.

#include "tensorrt_llm/openengine_host/formatter.h"
#include "tensorrt_llm/openengine_host/oehost_adapter.hpp"
#include "tensorrt_llm/openengine_host/requestBuilder.h"
#include "tensorrt_llm/openengine_host/responseDecoder.h"

#include <grpcpp/support/status.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>

namespace openengine::v1
{
class GenerateRequest;
} // namespace openengine::v1

namespace tensorrt_llm::oehost
{

//! Engine request bytes for one Generate call, or the status to fail the call with.
struct EngineRequest
{
    grpc::Status status;
    std::string pickle;  //!< GenerationRequest pickle (no HMAC); set when status is OK.
    FormatParams params; //!< SamplingParams values of that pickle (RequestBuilder's DerivedParams); requestId is set
                         //!< by the bridge.
};

//! How the bridge builds the frames it sends to rank0 (RequestBuilder in the adapter, fakes in tests).
struct RequestEncoder
{
    std::function<EngineRequest(
        openengine::v1::GenerateRequest const&, std::uint64_t clientId, RequestMetadata const& metadata)>
        build;
    std::function<std::string(std::uint64_t clientId)> buildCancel; //!< CancellingRequest pickle.
};

class TrtllmBridge
{
public:
    using Submit = std::function<bool(std::string pickle)>;

    //! handleBase: the core's handle base; a result for an unknown client id is reported under handle
    //! handleBase | (client id counter bits), which the core then counts as late.
    TrtllmBridge(RequestEncoder encoder, ResponseDecoder decoder, Submit submit, std::uint64_t handleBase = 0);
    TrtllmBridge(TrtllmBridge const&) = delete;
    TrtllmBridge& operator=(TrtllmBridge const&) = delete;
    ~TrtllmBridge();

    //! Where onBatch delivers (the core's sink); set before the first frame.
    void setSink(oeh_sink const* sink) noexcept;

    using Prepared = oeh::Adapter::Prepared;
    using Failure = oeh::Adapter::Failure;

    std::variant<Prepared, Failure> prepare(std::uint64_t handle, std::string_view request, oeh_bytes metadata);
    int submit(std::uint64_t handle, void* prepared);
    void discard(void* prepared);
    int cancel(std::uint64_t handle);

    //! d1-ipc-recv: one authenticated, decoded result frame -> one on_events call.
    void onBatch(pkl::Document&& batch);

    //! An oeh_adapter table over this bridge (data plane only; start does nothing).
    [[nodiscard]] oeh_adapter const* table();

    [[nodiscard]] std::uint64_t unroutable() const noexcept;
    [[nodiscard]] std::uint64_t framesDelivered() const noexcept;

    [[nodiscard]] static std::uint64_t clientIdOf(std::uint64_t handle) noexcept;

private:
    struct RequestState
    {
        std::uint64_t handle = 0;
        TrtllmEventizer eventizer;

        RequestState(std::uint64_t h, FormatParams params)
            : handle(h)
            , eventizer(std::move(params))
        {
        }
    };

    struct Shard
    {
        std::mutex mutex;
        std::unordered_map<std::uint64_t, std::unique_ptr<RequestState>> byClientId;
    };

    static constexpr std::size_t kShards = 16;

    Shard& shardOf(std::uint64_t clientId) noexcept;

    RequestEncoder mEncoder;
    ResponseDecoder mDecoder;
    Submit mSubmit;
    std::uint64_t mHandleBase;
    oeh_sink const* mSink = nullptr;
    std::array<Shard, kShards> mShards;
    oeh::EventBatchBuilder mBuilder; //!< Used by the result thread only.
    std::atomic<std::uint64_t> mUnroutable{0};
    std::atomic<std::uint64_t> mFrames{0};
    std::unique_ptr<oeh::Adapter> mTable;
};

} // namespace tensorrt_llm::oehost
