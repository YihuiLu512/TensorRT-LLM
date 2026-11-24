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

#include "tensorrt_llm/openengine_host/hostServiceTable.h"

#include "tensorrt_llm/openengine_host/diag.h"
#include "tensorrt_llm/openengine_host/hostLog.h"
#include "tensorrt_llm/openengine_host/oehost_adapter.hpp"

#include <grpcpp/generic/generic_stub.h>
#include <grpcpp/grpcpp.h>

#include <chrono>
#include <condition_variable>
#include <ctime>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace tensorrt_llm::oehost
{

namespace
{

constexpr std::chrono::milliseconds kCancelWait{2000};

} // namespace

struct HostServiceTable::Impl
{
    oeh_host table{};
    std::mutex mutex;
    std::condition_variable idle;
    std::map<std::string, std::shared_ptr<grpc::Channel>> channels;
    std::unordered_map<std::uint64_t, std::shared_ptr<grpc::ClientContext>> calls;
    std::uint64_t nextId = 1;

    struct Call
    {
        std::shared_ptr<grpc::ClientContext> ctx;
        grpc::ByteBuffer request;
        grpc::ByteBuffer response;
        std::unique_ptr<grpc::GenericStub> stub;
    };

    static Impl* self(void* ctx)
    {
        return static_cast<Impl*>(ctx);
    }

    static void log(void* /*ctx*/, int level, oeh_bytes event, oeh_bytes fields) noexcept
    {
        try
        {
            auto const pairs = oeh::decodePairs(fields).value_or(oeh::Pairs{});
            LogFields f;
            f.reserve(pairs.size());
            for (auto const& [k, v] : pairs)
            {
                f.emplace_back(k, v);
            }
            auto const lvl = level <= OEH_LOG_ERROR ? LogLevel::kError
                : level == OEH_LOG_WARNING          ? LogLevel::kWarning
                : level == OEH_LOG_INFO             ? LogLevel::kInfo
                                                    : LogLevel::kDebug;
            logEvent(lvl, oeh::viewOf(event), f);
        }
        catch (...)
        {
        }
    }

    static void registerThread(void* /*ctx*/, char const* name) noexcept
    {
        try
        {
            setCurrentThreadName(name != nullptr ? name : "oeh-adapter");
        }
        catch (...)
        {
        }
    }

    static void injectAt(void* /*ctx*/, int site) noexcept
    {
        if (site >= 0 && static_cast<std::size_t>(site) < kInjectSiteCount)
        {
            injectPoint(static_cast<InjectSite>(site));
        }
    }

    static std::int64_t monotonicNanos(void* /*ctx*/) noexcept
    {
        timespec ts{};
        ::clock_gettime(CLOCK_MONOTONIC, &ts);
        return static_cast<std::int64_t>(ts.tv_sec) * 1'000'000'000LL + ts.tv_nsec;
    }

    std::shared_ptr<grpc::Channel> channelFor(std::string const& target)
    {
        auto it = channels.find(target);
        if (it == channels.end())
        {
            it = channels.emplace(target, grpc::CreateChannel(target, grpc::InsecureChannelCredentials())).first;
        }
        return it->second;
    }

    static std::uint64_t callUnary(void* ctx, char const* target, char const* method, oeh_bytes request,
        std::int64_t deadlineUnixNs, oeh_call_done done, void* doneCtx) noexcept
    {
        auto* impl = self(ctx);
        auto call = std::make_shared<Call>();
        std::uint64_t id = 0;
        try
        {
            call->ctx = std::make_shared<grpc::ClientContext>();
            if (deadlineUnixNs > 0)
            {
                call->ctx->set_deadline(std::chrono::system_clock::time_point(
                    std::chrono::duration_cast<std::chrono::system_clock::duration>(
                        std::chrono::nanoseconds(deadlineUnixNs))));
            }
            grpc::Slice slice(request.data, request.len);
            call->request = grpc::ByteBuffer(&slice, 1);
            std::shared_ptr<grpc::Channel> channel;
            {
                std::lock_guard<std::mutex> lock(impl->mutex);
                channel = impl->channelFor(target != nullptr ? target : "");
                id = impl->nextId++;
                impl->calls.emplace(id, call->ctx);
            }
            call->stub = std::make_unique<grpc::GenericStub>(channel);
            call->stub->UnaryCall(call->ctx.get(), method != nullptr ? method : "", grpc::StubOptions(), &call->request,
                &call->response,
                [impl, call, id, done, doneCtx](grpc::Status status)
                {
                    std::string reply;
                    if (status.ok())
                    {
                        std::vector<grpc::Slice> slices;
                        if (call->response.Dump(&slices).ok())
                        {
                            for (auto const& s : slices)
                            {
                                reply.append(reinterpret_cast<char const*>(s.begin()), s.size());
                            }
                        }
                    }
                    auto const message = status.error_message();
                    done(doneCtx, static_cast<int>(status.error_code()), oeh::bytesOf(reply), oeh::bytesOf(message));
                    {
                        std::lock_guard<std::mutex> lock(impl->mutex);
                        impl->calls.erase(id);
                    }
                    impl->idle.notify_all();
                });
        }
        catch (std::exception const& e)
        {
            std::string const message = e.what();
            done(doneCtx, static_cast<int>(grpc::StatusCode::INTERNAL), oeh_bytes{}, oeh::bytesOf(message));
            if (id != 0)
            {
                std::lock_guard<std::mutex> lock(impl->mutex);
                impl->calls.erase(id);
            }
        }
        return id != 0 ? id : ~std::uint64_t{0};
    }

    static void cancelCall(void* ctx, std::uint64_t id) noexcept
    {
        auto* impl = self(ctx);
        std::shared_ptr<grpc::ClientContext> c;
        {
            std::lock_guard<std::mutex> lock(impl->mutex);
            auto it = impl->calls.find(id);
            if (it == impl->calls.end())
            {
                return;
            }
            c = it->second;
        }
        c->TryCancel();
    }
};

HostServiceTable::HostServiceTable()
    : mImpl(std::make_unique<Impl>())
{
    auto& t = mImpl->table;
    t.struct_size = sizeof(oeh_host);
    t.ctx = mImpl.get();
    t.log = &Impl::log;
    t.register_thread = &Impl::registerThread;
    t.inject_point = &Impl::injectAt;
    t.now_ns = &Impl::monotonicNanos;
    t.call_unary = &Impl::callUnary;
    t.cancel_call = &Impl::cancelCall;
}

HostServiceTable::~HostServiceTable()
{
    cancelAllCalls();
}

oeh_host const* HostServiceTable::get() const noexcept
{
    return &mImpl->table;
}

void HostServiceTable::cancelAllCalls()
{
    std::vector<std::shared_ptr<grpc::ClientContext>> pending;
    {
        std::lock_guard<std::mutex> lock(mImpl->mutex);
        for (auto const& [id, ctx] : mImpl->calls)
        {
            pending.push_back(ctx);
        }
    }
    for (auto const& ctx : pending)
    {
        ctx->TryCancel(); // a completion may run inline: no lock held here
    }
    std::unique_lock<std::mutex> lock(mImpl->mutex);
    mImpl->idle.wait_for(lock, kCancelWait, [this] { return mImpl->calls.empty(); });
}

} // namespace tensorrt_llm::oehost
