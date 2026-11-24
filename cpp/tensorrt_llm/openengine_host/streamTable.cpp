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

#include "tensorrt_llm/openengine_host/streamTable.h"

#include <functional>
#include <stdexcept>
#include <utility>

namespace tensorrt_llm::oehost
{

StreamState::StreamState(std::uint64_t clientId_, StreamParams params)
    : clientId(clientId_)
    , requestId(params.requestId)
    , startedAt(SteadyClock::now())
    , formatter(std::move(params))
{
}

StreamTable::StreamTable(std::size_t shards, std::uint64_t handleBase)
    : mShards(std::make_unique<Shard[]>(shards == 0 ? 1 : shards))
    , mShardCount(shards == 0 ? 1 : shards)
    , mHandleBase(handleBase)
{
}

StreamTable::Shard& StreamTable::shardFor(std::uint64_t clientId) const
{
    // The counter lives in the low bits; mix so that consecutive ids spread over the shards.
    std::uint64_t h = clientId * 0x9E3779B97F4A7C15ULL;
    return mShards[(h >> 32) % mShardCount];
}

StreamTable::Shard& StreamTable::shardFor(std::string const& requestId) const
{
    return mShards[std::hash<std::string>{}(requestId) % mShardCount];
}

std::uint64_t StreamTable::nextClientId() noexcept
{
    return mHandleBase | ((mCounter.fetch_add(1) + 1) & kClientCounterMask);
}

bool StreamTable::reserveRequestId(std::string const& requestId, std::uint64_t clientId)
{
    auto& shard = shardFor(requestId);
    std::lock_guard<std::mutex> lock(shard.mutex);
    return shard.byRequestId.emplace(requestId, clientId).second;
}

void StreamTable::releaseRequestId(std::string const& requestId, std::uint64_t clientId)
{
    auto& shard = shardFor(requestId);
    std::lock_guard<std::mutex> lock(shard.mutex);
    auto it = shard.byRequestId.find(requestId);
    if (it != shard.byRequestId.end() && it->second == clientId)
    {
        shard.byRequestId.erase(it);
    }
}

std::optional<std::uint64_t> StreamTable::findRequestId(std::string const& requestId) const
{
    auto& shard = shardFor(requestId);
    std::lock_guard<std::mutex> lock(shard.mutex);
    auto it = shard.byRequestId.find(requestId);
    if (it == shard.byRequestId.end())
    {
        return std::nullopt;
    }
    return it->second;
}

std::size_t StreamTable::activeRequestIds() const
{
    std::size_t n = 0;
    for (std::size_t i = 0; i < mShardCount; ++i)
    {
        std::lock_guard<std::mutex> lock(mShards[i].mutex);
        n += mShards[i].byRequestId.size();
    }
    return n;
}

bool StreamTable::insert(std::shared_ptr<StreamState> state)
{
    if (!state)
    {
        throw std::invalid_argument("StreamTable::insert: null state");
    }
    auto& shard = shardFor(state->clientId);
    std::lock_guard<std::mutex> lock(shard.mutex);
    auto const id = state->clientId;
    bool const inserted = shard.byClientId.emplace(id, std::move(state)).second;
    if (inserted)
    {
        mSize.fetch_add(1);
    }
    return inserted;
}

std::shared_ptr<StreamState> StreamTable::find(std::uint64_t clientId) const
{
    auto& shard = shardFor(clientId);
    std::lock_guard<std::mutex> lock(shard.mutex);
    auto it = shard.byClientId.find(clientId);
    return it == shard.byClientId.end() ? nullptr : it->second;
}

std::shared_ptr<StreamState> StreamTable::remove(std::uint64_t clientId)
{
    auto& shard = shardFor(clientId);
    std::lock_guard<std::mutex> lock(shard.mutex);
    auto it = shard.byClientId.find(clientId);
    if (it == shard.byClientId.end())
    {
        return nullptr;
    }
    auto state = std::move(it->second);
    shard.byClientId.erase(it);
    mSize.fetch_sub(1);
    return state;
}

std::size_t StreamTable::size() const noexcept
{
    return mSize.load();
}

std::vector<std::shared_ptr<StreamState>> StreamTable::snapshot() const
{
    std::vector<std::shared_ptr<StreamState>> out;
    out.reserve(mSize.load());
    for (std::size_t i = 0; i < mShardCount; ++i)
    {
        std::lock_guard<std::mutex> lock(mShards[i].mutex);
        for (auto const& [id, state] : mShards[i].byClientId)
        {
            out.push_back(state);
        }
    }
    return out;
}

} // namespace tensorrt_llm::oehost
