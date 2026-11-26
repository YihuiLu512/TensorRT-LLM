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

#include "tensorrt_llm/openengine_host/trtllmBridge.h"

#include "tensorrt_llm/openengine_host/diag.h"
#include "tensorrt_llm/openengine_host/hostLog.h"
#include "tensorrt_llm/openengine_host/streamTable.h"

#include "openengine/v1/generation.pb.h"

#include <utility>

namespace tensorrt_llm::oehost
{

namespace
{

constexpr std::uint64_t kLogEveryNth = 1000;
constexpr char const* kNotConfigured = "trtllm-openengine-host: Generate is not configured";

void countAndLog(std::atomic<std::uint64_t>& counter, LogLevel level, char const* event, LogFields fields)
{
    auto const n = counter.fetch_add(1) + 1;
    if (n == 1 || n % kLogEveryNth == 0)
    {
        fields.emplace_back("count", std::to_string(n));
        logEvent(level, event, fields);
    }
}

struct PreparedRequest
{
    std::string pickle;
    FormatParams params;
};

//! The bridge as an oeh_adapter (data plane; the engine connection is the owner's business).
class BridgeAdapter final : public oeh::Adapter
{
public:
    explicit BridgeAdapter(TrtllmBridge& bridge)
        : Adapter("trtllm-pickle-ipc", "1", nullptr)
        , mBridge(bridge)
    {
    }

    std::optional<Failure> start(oeh_sink const& sink) override
    {
        mBridge.setSink(&sink);
        return std::nullopt;
    }

    std::variant<Prepared, Failure> prepare(std::uint64_t handle, std::string_view request, oeh_bytes metadata) override
    {
        return mBridge.prepare(handle, request, metadata);
    }

    int submit(std::uint64_t handle, void* prepared) override
    {
        return mBridge.submit(handle, prepared);
    }

    void discard(void* prepared) override
    {
        mBridge.discard(prepared);
    }

    int cancel(std::uint64_t handle) override
    {
        return mBridge.cancel(handle);
    }

private:
    TrtllmBridge& mBridge;
};

} // namespace

TrtllmBridge::TrtllmBridge(RequestEncoder encoder, ResponseDecoder decoder, Submit submit, std::uint64_t handleBase)
    : mEncoder(std::move(encoder))
    , mDecoder(std::move(decoder))
    , mSubmit(std::move(submit))
    , mHandleBase(handleBase)
{
    mBuilder.withFlags();
    mBuilder.withCompletionTokens();
}

TrtllmBridge::~TrtllmBridge() = default;

void TrtllmBridge::setSink(oeh_sink const* sink) noexcept
{
    mSink = sink;
}

std::uint64_t TrtllmBridge::clientIdOf(std::uint64_t handle) noexcept
{
    return namespaceClientId(kHostFrontendId, handle);
}

TrtllmBridge::Shard& TrtllmBridge::shardOf(std::uint64_t clientId) noexcept
{
    return mShards[(clientId & kClientCounterMask) % kShards];
}

std::variant<TrtllmBridge::Prepared, TrtllmBridge::Failure> TrtllmBridge::prepare(
    std::uint64_t handle, std::string_view request, oeh_bytes metadata)
{
    if (!mEncoder.build)
    {
        return Failure{static_cast<int>(grpc::StatusCode::UNIMPLEMENTED), kNotConfigured};
    }
    openengine::v1::GenerateRequest req;
    if (!req.ParseFromArray(request.data(), static_cast<int>(request.size())))
    {
        return Failure{static_cast<int>(grpc::StatusCode::INTERNAL), "cannot parse the GenerateRequest"};
    }
    RequestMetadata md;
    if (auto pairs = oeh::decodePairs(metadata))
    {
        md = std::move(*pairs);
    }
    auto built = mEncoder.build(req, clientIdOf(handle), md);
    if (!built.status.ok())
    {
        return Failure{static_cast<int>(built.status.error_code()), built.status.error_message()};
    }
    built.params.requestId = req.request_id();
    auto const promptTokens = built.params.promptTokens;
    auto* p = new PreparedRequest{std::move(built.pickle), std::move(built.params)};
    return Prepared{promptTokens, p};
}

int TrtllmBridge::submit(std::uint64_t handle, void* prepared)
{
    std::unique_ptr<PreparedRequest> p(static_cast<PreparedRequest*>(prepared));
    auto const clientId = clientIdOf(handle);
    auto& shard = shardOf(clientId);
    {
        std::lock_guard<std::mutex> lock(shard.mutex);
        shard.byClientId[clientId] = std::make_unique<RequestState>(handle, std::move(p->params));
    }
    if (!mSubmit(std::move(p->pickle)))
    {
        std::lock_guard<std::mutex> lock(shard.mutex);
        shard.byClientId.erase(clientId);
        return static_cast<int>(grpc::StatusCode::INTERNAL);
    }
    return 0;
}

void TrtllmBridge::discard(void* prepared)
{
    delete static_cast<PreparedRequest*>(prepared);
}

int TrtllmBridge::cancel(std::uint64_t handle)
{
    auto const clientId = clientIdOf(handle);
    try
    {
        return mSubmit(mEncoder.buildCancel(clientId)) ? 0 : static_cast<int>(grpc::StatusCode::UNAVAILABLE);
    }
    catch (std::exception const& e)
    {
        logEvent(
            LogLevel::kError, "cancel_build_failed", {{"client_id", std::to_string(clientId)}, {"error", e.what()}});
        return static_cast<int>(grpc::StatusCode::INTERNAL);
    }
}

void TrtllmBridge::onBatch(pkl::Document&& batch)
{
    auto decoded = mDecoder.decode(batch);
    for (auto const& reason : decoded.unroutable)
    {
        countAndLog(mUnroutable, LogLevel::kWarning, "response_unroutable", {{"reason", reason}});
        mBuilder.addDropped();
    }
    TrtllmEventizer::Event event;
    for (auto const& item : decoded.items)
    {
        injectPoint(InjectSite::kHd);
        auto& shard = shardOf(item.clientId);
        RequestState* state = nullptr;
        {
            std::lock_guard<std::mutex> lock(shard.mutex);
            auto it = shard.byClientId.find(item.clientId);
            if (it != shard.byClientId.end())
            {
                state = it->second.get();
            }
        }
        if (state == nullptr || !state->eventizer.process(item, event))
        {
            // No request of this host (finished, cancelled past its grace, or never submitted): the core counts it
            // as a late response.
            oeh::EventBatchBuilder::Event late;
            late.handle = mHandleBase | (item.clientId & kClientCounterMask);
            late.flags = (item.isFinal || item.kind == ResponseItem::Kind::kError) ? OEH_EVENT_TERMINAL : 0;
            mBuilder.add(late);
            continue;
        }
        oeh::EventBatchBuilder::Event e;
        e.handle = state->handle;
        e.tokens = event.tokenCount > 0 ? state->eventizer.getTokens().data() + event.tokenBegin : nullptr;
        e.tokenCount = event.tokenCount;
        e.finish = event.finish;
        e.stopKind = event.stopKind;
        e.stopToken = event.stopToken;
        e.cachedTokens = event.cachedTokens;
        e.flags = event.terminal ? OEH_EVENT_TERMINAL : 0;
        e.completionTokens = event.completionTokens;
        auto const index = mBuilder.add(e);
        if (event.finish == OEH_FINISH_ERROR)
        {
            mBuilder.addError(index, openengine::v1::ERROR_CODE_INTERNAL,
                event.hostDecodeError ? OEH_ERR_HOST_DECODE : 0, std::move(event.errorMessage));
        }
        if (event.terminal)
        {
            std::lock_guard<std::mutex> lock(shard.mutex);
            shard.byClientId.erase(item.clientId);
        }
    }
    mFrames.fetch_add(1, std::memory_order_relaxed);
    if (mSink != nullptr && mSink->on_events != nullptr)
    {
        mSink->on_events(mSink->ctx, &mBuilder.view());
    }
    mBuilder.clear();
}

oeh_adapter const* TrtllmBridge::table()
{
    if (!mTable)
    {
        mTable = std::make_unique<BridgeAdapter>(*this);
    }
    return mTable->table();
}

std::uint64_t TrtllmBridge::unroutable() const noexcept
{
    return mUnroutable.load(std::memory_order_relaxed);
}

std::uint64_t TrtllmBridge::framesDelivered() const noexcept
{
    return mFrames.load(std::memory_order_relaxed);
}

} // namespace tensorrt_llm::oehost
