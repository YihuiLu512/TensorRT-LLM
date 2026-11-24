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

#include "tensorrt_llm/openengine_host/adapters/null/nullAdapter.h"

#include "tensorrt_llm/openengine_host/adapters/null/protoWire.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <exception>
#include <pthread.h>

#if !defined(OEH_NULL_ADAPTER_VERSION)
#define OEH_NULL_ADAPTER_VERSION "unknown"
#endif

namespace tensorrt_llm::oehost::nulladapter
{

namespace
{

constexpr int kInvalidArgument = 3;
constexpr int kInternal = 13;
constexpr int kUnavailable = 14;
constexpr int kExitStartup = 4;

struct PreparedRequest
{
    std::uint32_t steps = 0;
};

//! True when a struct of struct_size bytes has the field that ends at end.
constexpr bool has(std::uint32_t structSize, std::size_t end) noexcept
{
    return structSize >= end;
}

} // namespace

HostCopy::HostCopy(oeh_host const* host) noexcept
{
    if (host == nullptr)
    {
        return;
    }
    auto const n = std::min<std::size_t>(host->struct_size, sizeof(oeh_host));
    std::memcpy(&mHost, host, n);
    mHost.struct_size = static_cast<std::uint32_t>(n);
    mHasHost = true;
}

NullAdapter::NullAdapter(NullConfig config, oeh_host const* host)
    : HostCopy(host)
    , oeh::Adapter("null", versionString(), hostCopy())
    , mConfig(std::move(config))
{
}

NullAdapter::~NullAdapter()
{
    if (mEngine)
    {
        mEngine->stop();
    }
}

char const* NullAdapter::versionString() noexcept
{
    return OEH_NULL_ADAPTER_VERSION;
}

std::optional<oeh::Adapter::Failure> NullAdapter::start(oeh_sink const& sink)
{
    if (mEngine)
    {
        return Failure{kExitStartup, "the null adapter is already started"};
    }
    if (!has(sink.struct_size, offsetof(oeh_sink, on_events) + sizeof(sink.on_events)) || sink.on_events == nullptr)
    {
        return Failure{kExitStartup, "the sink has no on_events"};
    }
    std::memcpy(&mSink, &sink, std::min<std::size_t>(sink.struct_size, sizeof(oeh_sink)));
    mSink.struct_size = std::min<std::uint32_t>(sink.struct_size, sizeof(oeh_sink));
    bool const hasDead = has(mSink.struct_size, offsetof(oeh_sink, on_engine_dead) + sizeof(mSink.on_engine_dead))
        && mSink.on_engine_dead != nullptr;

    NullEngine::Callbacks cb;
    oeh_sink const* s = &mSink;
    cb.onEvents = [s](oeh_event_batch const& batch) { s->on_events(s->ctx, &batch); };
    if (hasDead)
    {
        cb.onDead = [s](std::string_view reason) { s->on_engine_dead(s->ctx, oeh::bytesOf(reason)); };
    }
    oeh_host const* h = host().get();
    bool const hasRegister = h != nullptr && h->register_thread != nullptr;
    cb.registerThread = [this, hasRegister](char const* name)
    {
        if (hasRegister)
        {
            host().registerThread(name);
        }
        else
        {
            std::string shortName(name);
            shortName.resize(std::min<std::size_t>(shortName.size(), 15));
            pthread_setname_np(pthread_self(), shortName.c_str());
        }
    };
    if (h != nullptr && h->inject_point != nullptr)
    {
        cb.injectHd = [h] { h->inject_point(h->ctx, OEH_INJECT_HD); };
    }
    cb.log = [this](int level, std::string_view event, oeh::Pairs const& fields) { host().log(level, event, fields); };
    mEngine = std::make_unique<NullEngine>(mConfig, std::move(cb));
    mEngine->start();
    return std::nullopt;
}

std::variant<oeh::Adapter::Prepared, oeh::Adapter::Failure> NullAdapter::prepare(
    std::uint64_t /*handle*/, std::string_view request, oeh_bytes /*metadata*/)
{
    auto const parsed = parseGenerateRequest(request);
    if (!parsed)
    {
        return Failure{kInvalidArgument, "the null adapter cannot parse the GenerateRequest"};
    }
    if (!parsed->hasTokenIds)
    {
        return Failure{kInvalidArgument, "the null adapter needs token_ids"};
    }
    if (!parsed->hasMaxTokens || parsed->maxTokens == 0)
    {
        return Failure{kInvalidArgument, "the null adapter needs stopping.max_tokens > 0"};
    }
    auto* p = new PreparedRequest{NullEngine::stepsFor(parsed->maxTokens, mConfig.tokensPerItem)};
    return Prepared{parsed->tokenIds, p};
}

int NullAdapter::submit(std::uint64_t handle, void* prepared)
{
    std::unique_ptr<PreparedRequest> p(static_cast<PreparedRequest*>(prepared));
    if (!p)
    {
        return kInternal;
    }
    if (!mEngine || !mEngine->submit(handle, p->steps))
    {
        return kUnavailable;
    }
    return 0;
}

void NullAdapter::discard(void* prepared)
{
    delete static_cast<PreparedRequest*>(prepared);
}

int NullAdapter::cancel(std::uint64_t handle)
{
    return mEngine && mEngine->cancel(handle) ? 0 : kUnavailable;
}

std::optional<std::string> NullAdapter::stats(int kind)
{
    if (kind == OEH_STATS_SAMPLE)
    {
        if (!mEngine)
        {
            return std::nullopt;
        }
        return mEngine->sampleJson();
    }
    if (kind == OEH_STATS_META)
    {
        if (mEngine)
        {
            return mEngine->metaJson();
        }
        return NullEngine(mConfig, NullEngine::Callbacks{[](oeh_event_batch const&) {}, {}, {}, {}, {}}).metaJson();
    }
    return std::nullopt;
}

void NullAdapter::stop()
{
    if (mEngine)
    {
        mEngine->stop();
    }
}

oeh_adapter const* createNullAdapter(
    std::uint32_t abiMajor, oeh_bytes config, oeh_host const* host, std::string& error) noexcept
{
    try
    {
        if (abiMajor != OEH_ABI_MAJOR)
        {
            error = "the null adapter implements ABI major " + std::to_string(OEH_ABI_MAJOR) + ", not "
                + std::to_string(abiMajor);
            return nullptr;
        }
        auto cfg = parseNullConfig(oeh::viewOf(config));
        auto* adapter = new NullAdapter(std::move(cfg), host);
        if (host != nullptr && host->struct_size >= offsetof(oeh_host, log) + sizeof(host->log) && host->log != nullptr)
        {
            adapter->host().log(OEH_LOG_INFO, "null_adapter_created",
                {{"version", NullAdapter::versionString()}, {"config", std::string(oeh::viewOf(config))}});
        }
        return adapter->table();
    }
    catch (std::exception const& e)
    {
        error = std::string("null adapter: ") + e.what();
    }
    catch (...)
    {
        error = "null adapter: unknown error";
    }
    return nullptr;
}

} // namespace tensorrt_llm::oehost::nulladapter
