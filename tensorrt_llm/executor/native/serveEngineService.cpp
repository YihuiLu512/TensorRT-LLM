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

#include "serveEngineService.h"

#include "grpc/health/v1/health.pb.h"
#include "trtllm/serve_engine/v1/common.pb.h"
#include "trtllm/serve_engine/v1/control.pb.h"
#include "trtllm/serve_engine/v1/output.pb.h"
#include "trtllm/serve_engine/v1/session.pb.h"

#include <grpc/slice.h>
#include <grpcpp/generic/callback_generic_service.h>
#include <grpcpp/security/server_credentials.h>
#include <grpcpp/server.h>
#include <grpcpp/server_builder.h>
#include <grpcpp/support/byte_buffer.h>
#include <grpcpp/support/slice.h>
#include <grpcpp/support/status.h>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tensorrt_llm::nanobind::serve_engine_service
{
namespace
{

namespace pb = trtllm::serve_engine::v1;
namespace hpb = grpc::health::v1;

using grpc::ByteBuffer;
using grpc::Status;
using grpc::StatusCode;

constexpr std::string_view kSessionStreamMethod = "/trtllm.serve_engine.v1.SessionService/Stream";
constexpr std::string_view kControlPrefix = "/trtllm.serve_engine.v1.ControlService/";
constexpr std::string_view kBlobPrefix = "/trtllm.serve_engine.v1.BlobService/";
constexpr std::string_view kHealthCheckMethod = "/grpc.health.v1.Health/Check";
constexpr std::string_view kHealthWatchMethod = "/grpc.health.v1.Health/Watch";

constexpr int kMaxGrpcMessageBytes = 64 * 1024 * 1024;

// Event kinds delivered to Python intake threads.
enum EventKind : int
{
    kSessionOpened = 1,
    kSessionMessage = 2,
    kSessionClientEof = 3,
    kSessionCancelled = 4,
    kUnaryCall = 5,
    kServerStreamOpen = 6,
    kClientStreamMsg = 7,
    kClientStreamEof = 8,
    kCallCancelled = 9,
};

// ---------------------------------------------------------------------------
// Utility helpers (no GIL, pure C++)
// ---------------------------------------------------------------------------

std::string toString(ByteBuffer const& buffer)
{
    std::string out;
    std::vector<grpc::Slice> slices;
    if (!buffer.Dump(&slices).ok())
    {
        return out;
    }
    out.reserve(buffer.Length());
    for (auto const& slice : slices)
    {
        out.append(reinterpret_cast<char const*>(slice.begin()), slice.size());
    }
    return out;
}

ByteBuffer toBuffer(std::string_view data)
{
    grpc::Slice slice = data.empty() ? grpc::Slice() : grpc::Slice(data.data(), data.size());
    return ByteBuffer(&slice, 1);
}

uint64_t steadyNowNs()
{
    auto const now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

uint64_t wallNowNs()
{
    auto const now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

// Parse comma/range CPU list such as "0-3,8,10-11".
std::vector<int> parseCpuList(std::string const& spec)
{
    std::vector<int> cpus;
    size_t i = 0;
    while (i < spec.size())
    {
        size_t j = spec.find(',', i);
        if (j == std::string::npos)
        {
            j = spec.size();
        }
        std::string part = spec.substr(i, j - i);
        size_t dash = part.find('-');
        if (!part.empty() && part[0] >= '0' && part[0] <= '9')
        {
            int a = std::atoi(part.c_str());
            int b = (dash == std::string::npos) ? a : std::atoi(part.c_str() + dash + 1);
            for (int c = a; c <= b; ++c)
            {
                if (c >= 0 && c < CPU_SETSIZE)
                {
                    cpus.push_back(c);
                }
            }
        }
        i = j + 1;
    }
    return cpus;
}

void maybeApplyGrpcCoreAffinity(std::string const& coreList)
{
    if (coreList.empty())
    {
        return;
    }
    thread_local bool applied = false;
    if (applied)
    {
        return;
    }
    applied = true;
    auto cpus = parseCpuList(coreList);
    if (cpus.empty())
    {
        return;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cpus)
    {
        CPU_SET(c, &set);
    }
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

// Map ControlService HealthState enum to grpc.health.v1.HealthCheckResponse::ServingStatus.
bool mapHealthStatus(std::string const& service, int healthState, hpb::HealthCheckResponse::ServingStatus* out)
{
    if (service == "liveness")
    {
        *out = (healthState != static_cast<int>(pb::HEALTH_STATE_DEAD)) ? hpb::HealthCheckResponse::SERVING
                                                                        : hpb::HealthCheckResponse::NOT_SERVING;
        return true;
    }
    if (service.empty() || service == "readiness" || service == "inference")
    {
        bool ok = (healthState == static_cast<int>(pb::HEALTH_STATE_SERVING)
            || healthState == static_cast<int>(pb::HEALTH_STATE_DEGRADED));
        *out = ok ? hpb::HealthCheckResponse::SERVING : hpb::HealthCheckResponse::NOT_SERVING;
        return true;
    }
    return false;
}

// Extract lowercase invocation metadata pairs from ServerContext.
std::vector<std::pair<std::string, std::string>> extractMetadata(grpc::CallbackServerContext const* ctx)
{
    std::vector<std::pair<std::string, std::string>> out;
    if (ctx == nullptr)
    {
        return out;
    }
    for (auto const& [k, v] : ctx->client_metadata())
    {
        std::string key(k.data(), k.size());
        std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return std::tolower(c); });
        out.emplace_back(std::move(key), std::string(v.data(), v.size()));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Native Frame coalescing (merges consecutive Frame messages when backlogged)
// ---------------------------------------------------------------------------

uint32_t readU32LE(char const* p)
{
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

void appendU32LE(std::string& dst, uint32_t v)
{
    char buf[4];
    std::memcpy(buf, &v, sizeof(v));
    dst.append(buf, 4);
}

// Append a Frame's CSR offset column (u32[N+1]) onto dst (u32[M+1]).
void appendCsrOffsets(std::string& dst, std::string const& src)
{
    if (src.size() < 4)
    {
        return;
    }
    if (dst.empty())
    {
        dst = src;
        return;
    }
    uint32_t base = readU32LE(dst.data() + dst.size() - 4);
    uint32_t src0 = readU32LE(src.data());
    size_t count = src.size() / 4;
    dst.reserve(dst.size() + (count - 1) * 4);
    for (size_t i = 1; i < count; ++i)
    {
        uint32_t v = readU32LE(src.data() + i * 4);
        appendU32LE(dst, base + (v - src0));
    }
}

void padZeroBytes(std::string& dst, size_t nBytes)
{
    if (nBytes > 0)
    {
        dst.append(nBytes, '\0');
    }
}

void padRepeatU32(std::string& dst, size_t count, uint32_t val)
{
    dst.reserve(dst.size() + count * 4);
    for (size_t i = 0; i < count; ++i)
    {
        appendU32LE(dst, val);
    }
}

void padRepeatU64(std::string& dst, size_t count, uint64_t val)
{
    dst.reserve(dst.size() + count * 8);
    char buf[8];
    std::memcpy(buf, &val, sizeof(val));
    for (size_t i = 0; i < count; ++i)
    {
        dst.append(buf, 8);
    }
}

// Coalesce `src` Frame into `dst` Frame (strictly preserving CSR offsets, optional columns,
// extra_index remapping, logprobs presence alignment, and piggybacked acks/stats/lora).
// Returns false if merging would exceed row or byte limits.
bool coalesceFrameInto(pb::Frame& dst, pb::Frame const& src, uint32_t maxRows, uint32_t maxBytes)
{
    uint32_t const n1 = dst.n_rows();
    uint32_t const n2 = src.n_rows();
    if (maxRows > 0 && n1 + n2 > maxRows)
    {
        return false;
    }
    size_t const estBytes = dst.ByteSizeLong() + src.ByteSizeLong();
    if (maxBytes > 0 && estBytes > maxBytes)
    {
        return false;
    }

    uint32_t const t1 = static_cast<uint32_t>(dst.tokens().size() / 4);
    uint32_t const t2 = static_cast<uint32_t>(src.tokens().size() / 4);

    // Header
    if (dst.iter_first() == 0)
    {
        dst.set_iter_first(src.iter_first());
    }
    else if (src.iter_first() != 0)
    {
        dst.set_iter_first(std::min(dst.iter_first(), src.iter_first()));
    }
    dst.set_iter_last(std::max(dst.iter_last(), src.iter_last()));
    dst.set_emit_time_ns(std::max(dst.emit_time_ns(), src.emit_time_ns()));
    dst.set_n_rows(n1 + n2);

    // Required hot columns
    dst.mutable_handle()->append(src.handle());
    dst.mutable_finish()->append(src.finish());
    dst.mutable_row_flags()->append(src.row_flags());
    appendCsrOffsets(*dst.mutable_token_offsets(), src.token_offsets());
    dst.mutable_tokens()->append(src.tokens());

    // Optional per-row columns: materialize default values on whichever side omitted them.
    auto mergeOptionalRowCol = [n1, n2](std::string* d, std::string const& s, size_t elemBytes, uint64_t defaultVal)
    {
        if (d->empty() && s.empty())
        {
            return;
        }
        if (d->empty())
        {
            if (elemBytes == 4 && defaultVal != 0)
            {
                padRepeatU32(*d, n1, static_cast<uint32_t>(defaultVal));
            }
            else if (elemBytes == 8 && defaultVal != 0)
            {
                padRepeatU64(*d, n1, defaultVal);
            }
            else
            {
                padZeroBytes(*d, static_cast<size_t>(n1) * elemBytes);
            }
        }
        if (s.empty())
        {
            if (elemBytes == 4 && defaultVal != 0)
            {
                padRepeatU32(*d, n2, static_cast<uint32_t>(defaultVal));
            }
            else if (elemBytes == 8 && defaultVal != 0)
            {
                padRepeatU64(*d, n2, defaultVal);
            }
            else
            {
                padZeroBytes(*d, static_cast<size_t>(n2) * elemBytes);
            }
        }
        else
        {
            d->append(s);
        }
    };

    uint32_t negOneU32 = 0xFFFFFFFFu;
    double const nanD = std::numeric_limits<double>::quiet_NaN();
    uint64_t nanDBits = 0;
    std::memcpy(&nanDBits, &nanD, sizeof(nanDBits));
    mergeOptionalRowCol(dst.mutable_seq(), src.seq(), 4, 0u);
    mergeOptionalRowCol(dst.mutable_stop_index(), src.stop_index(), 4, negOneU32);
    mergeOptionalRowCol(dst.mutable_replace_from(), src.replace_from(), 4, negOneU32);
    mergeOptionalRowCol(dst.mutable_cum_logprob(), src.cum_logprob(), 8, nanDBits);
    mergeOptionalRowCol(dst.mutable_decoding_iter(), src.decoding_iter(), 4, 0u);
    mergeOptionalRowCol(dst.mutable_cached_tokens(), src.cached_tokens(), 4, 0u);

    // extra_index + extras[] remapping
    uint32_t const baseExtra = static_cast<uint32_t>(dst.extras_size());
    if (!dst.extra_index().empty() || !src.extra_index().empty() || src.extras_size() > 0)
    {
        if (dst.extra_index().empty())
        {
            padRepeatU32(*dst.mutable_extra_index(), n1, negOneU32);
        }
        if (src.extra_index().empty())
        {
            padRepeatU32(*dst.mutable_extra_index(), n2, negOneU32);
        }
        else
        {
            auto* dIdx = dst.mutable_extra_index();
            dIdx->reserve(dIdx->size() + src.extra_index().size());
            size_t count = src.extra_index().size() / 4;
            for (size_t i = 0; i < count; ++i)
            {
                uint32_t v = readU32LE(src.extra_index().data() + i * 4);
                appendU32LE(*dIdx, (v == negOneU32) ? negOneU32 : (v + baseExtra));
            }
        }
        for (auto const& ex : src.extras())
        {
            *dst.add_extras() = ex;
        }
    }

    // Optional per-token logprobs columns
    bool hasLp = !dst.lp_sampled().empty() || !src.lp_sampled().empty();
    if (hasLp)
    {
        float nanVal = std::numeric_limits<float>::quiet_NaN();
        uint32_t nanBits = 0;
        std::memcpy(&nanBits, &nanVal, 4);
        if (dst.lp_sampled().empty() && t1 > 0)
        {
            padRepeatU32(*dst.mutable_lp_sampled(), t1, nanBits);
        }
        if (src.lp_sampled().empty() && t2 > 0)
        {
            padRepeatU32(*dst.mutable_lp_sampled(), t2, nanBits);
        }
        else
        {
            dst.mutable_lp_sampled()->append(src.lp_sampled());
        }
    }

    bool hasRank = !dst.lp_rank().empty() || !src.lp_rank().empty();
    if (hasRank)
    {
        if (dst.lp_rank().empty() && t1 > 0)
        {
            padZeroBytes(*dst.mutable_lp_rank(), static_cast<size_t>(t1) * 4);
        }
        if (src.lp_rank().empty() && t2 > 0)
        {
            padZeroBytes(*dst.mutable_lp_rank(), static_cast<size_t>(t2) * 4);
        }
        else
        {
            dst.mutable_lp_rank()->append(src.lp_rank());
        }
    }

    bool hasTopk = !dst.lp_topk_offsets().empty() || !src.lp_topk_offsets().empty();
    if (hasTopk)
    {
        if (dst.lp_topk_offsets().empty())
        {
            padZeroBytes(*dst.mutable_lp_topk_offsets(), static_cast<size_t>(t1 + 1) * 4);
        }
        if (src.lp_topk_offsets().empty())
        {
            uint32_t tail = readU32LE(dst.lp_topk_offsets().data() + dst.lp_topk_offsets().size() - 4);
            padRepeatU32(*dst.mutable_lp_topk_offsets(), t2, tail);
        }
        else
        {
            appendCsrOffsets(*dst.mutable_lp_topk_offsets(), src.lp_topk_offsets());
            dst.mutable_lp_topk_ids()->append(src.lp_topk_ids());
            dst.mutable_lp_topk_logprobs()->append(src.lp_topk_logprobs());
        }
    }

    // Piggybacks
    for (auto const& ack : src.acks())
    {
        *dst.add_acks() = ack;
    }
    for (auto const& st : src.iteration_stats())
    {
        *dst.add_iteration_stats() = st;
    }
    for (auto const& ld : src.lora_set_changed())
    {
        *dst.add_lora_set_changed() = ld;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Shared Server State (all gRPC callback threads <-> Python via nanobind)
// ---------------------------------------------------------------------------

class SessionReactor;
class UnaryCallReactor;
class ServerStreamReactor;
class ClientStreamReactor;
class HealthWatchReactor;

struct EventItem
{
    int kind = 0;
    uint64_t id = 0;
    std::string method;
    std::string payload;
    std::vector<std::pair<std::string, std::string>> metadata;
};

struct OutboundSessionMsg
{
    std::string serialized;
    bool isFrame = false;
    bool isNoticeBarrier = false;
    bool isEngineDead = false;
    uint64_t frameSeq = 0;
    size_t byteSize = 0;
};

struct SessionSlot
{
    uint64_t streamId = 0;
    SessionReactor* reactor = nullptr;
    std::deque<OutboundSessionMsg> outbox;
    size_t outboxBytes = 0;

    // Backpressure & coalescing limits configured by Python after SessionOpen
    uint32_t maxRowsPerFrame = 4096;
    uint32_t maxFrameBytes = 16 * 1024 * 1024;
    uint32_t mergeUnconsumedFrames = 4;
    uint64_t mergeUnconsumedBytes = 4 * 1024 * 1024;
    uint64_t hardUnconsumedBytes = 64 * 1024 * 1024;
    uint32_t stallTimeoutMs = 30000;

    uint64_t emittedFrameSeq = 0;
    uint64_t consumedFrameSeq = 0;
    std::deque<std::pair<uint64_t, size_t>> unackedFrames;
    size_t unackedBytes = 0;
    uint64_t stallSinceNs = 0;

    bool closing = false;
    bool finishWithStatus = false;
    Status finishStatus = Status::OK;
    bool detached = false;
};

struct SharedState
{
    std::mutex mutex;
    std::condition_variable eventCv;
    std::condition_variable controlCv;
    std::condition_variable drainCv;

    std::deque<EventItem> sessionEvents;
    std::deque<EventItem> controlEvents;

    std::unordered_map<uint64_t, std::shared_ptr<SessionSlot>> sessions;
    std::unordered_map<uint64_t, UnaryCallReactor*> unaryCalls;
    std::unordered_map<uint64_t, ServerStreamReactor*> serverStreams;
    std::unordered_map<uint64_t, ClientStreamReactor*> clientStreams;
    std::vector<HealthWatchReactor*> healthWatchers;

    uint64_t nextId = 1;
    std::atomic<bool> stopped{false};
    std::atomic<bool> closing{false};

    // Fast-path C++ snapshots (Guardrail #3: Health / GetLoad answered without Python GIL)
    int healthState = static_cast<int>(pb::HEALTH_STATE_STARTING);
    std::string healthMessage;
    std::string healthTransferBackend;
    uint32_t activeHandoffs = 0;
    std::string cachedLoadBytes; // serialized pb::LoadInfo (optional; empty -> delegate to Python)
    uint64_t cachedLoadUpdatedWallNs = 0;
    bool fastHealthEnabled = true;

    std::string grpcCoreAffinity;
    std::atomic<uint64_t> activeReactors{0};
    std::atomic<uint64_t> coalescedFrameCount{0};
};

// ---------------------------------------------------------------------------
// Fast-path Health Watch Reactor (grpc.health.v1.Health/Watch, zero GIL)
// ---------------------------------------------------------------------------

class HealthWatchReactor final : public grpc::ServerGenericBidiReactor
{
public:
    explicit HealthWatchReactor(std::shared_ptr<SharedState> state)
        : mState(std::move(state))
    {
        mState->activeReactors.fetch_add(1, std::memory_order_relaxed);
        StartRead(&mReqBuf);
    }

    void OnReadDone(bool ok) override
    {
        if (!ok)
        {
            Finish(Status::OK);
            return;
        }
        hpb::HealthCheckRequest req;
        if (!req.ParseFromString(toString(mReqBuf)))
        {
            Finish(Status(StatusCode::INVALID_ARGUMENT, "invalid HealthCheckRequest"));
            return;
        }
        mService = req.service();
        ByteBuffer initial;
        bool shouldWrite = false;
        {
            std::lock_guard lock(mState->mutex);
            if (mState->stopped.load(std::memory_order_relaxed) || mCancelled)
            {
                mFinished = true;
            }
            else
            {
                mRegistered = true;
                mState->healthWatchers.push_back(this);
                hpb::HealthCheckResponse::ServingStatus st = hpb::HealthCheckResponse::SERVICE_UNKNOWN;
                mapHealthStatus(mService, mState->healthState, &st);
                mLastSent = st;
                hpb::HealthCheckResponse resp;
                resp.set_status(st);
                initial = toBuffer(resp.SerializeAsString());
                mWriting = true;
                shouldWrite = true;
            }
        }
        if (shouldWrite)
        {
            mWriteBuf = std::move(initial);
            StartWrite(&mWriteBuf);
        }
        else
        {
            Finish(Status::OK);
        }
    }

    void notifyStateLocked(int healthState, std::vector<HealthWatchReactor*>& toWrite)
    {
        if (mFinished || mCancelled)
        {
            return;
        }
        hpb::HealthCheckResponse::ServingStatus st = hpb::HealthCheckResponse::SERVICE_UNKNOWN;
        mapHealthStatus(mService, healthState, &st);
        if (st == mLastSent)
        {
            return;
        }
        mPendingStatus = st;
        mHasPending = true;
        if (!mWriting)
        {
            prepareWriteLocked();
            toWrite.push_back(this);
        }
    }

    void startPreparedWrite()
    {
        StartWrite(&mWriteBuf);
    }

    void stopLocked(std::vector<HealthWatchReactor*>& toFinish)
    {
        mStopping = true;
        if (!mWriting && !mFinished)
        {
            mFinished = true;
            toFinish.push_back(this);
        }
    }

    void finishOk()
    {
        Finish(Status::OK);
    }

    void OnWriteDone(bool ok) override
    {
        bool writeAgain = false;
        bool finishNow = false;
        {
            std::lock_guard lock(mState->mutex);
            mWriting = false;
            if (!ok || mCancelled || mStopping)
            {
                if (!mFinished)
                {
                    mFinished = true;
                    finishNow = true;
                }
            }
            else if (mHasPending)
            {
                prepareWriteLocked();
                writeAgain = true;
            }
        }
        if (writeAgain)
        {
            StartWrite(&mWriteBuf);
        }
        else if (finishNow)
        {
            Finish(Status::OK);
        }
    }

    void OnCancel() override
    {
        bool finishNow = false;
        {
            std::lock_guard lock(mState->mutex);
            mCancelled = true;
            if (!mWriting && !mFinished)
            {
                mFinished = true;
                finishNow = true;
            }
        }
        if (finishNow)
        {
            Finish(Status(StatusCode::CANCELLED, "watch cancelled"));
        }
    }

    void OnDone() override
    {
        {
            std::lock_guard lock(mState->mutex);
            if (mRegistered)
            {
                auto& vec = mState->healthWatchers;
                vec.erase(std::remove(vec.begin(), vec.end(), this), vec.end());
            }
        }
        if (mState->activeReactors.fetch_sub(1, std::memory_order_acq_rel) == 1)
        {
            mState->drainCv.notify_all();
        }
        delete this;
    }

private:
    void prepareWriteLocked()
    {
        hpb::HealthCheckResponse resp;
        resp.set_status(mPendingStatus);
        mLastSent = mPendingStatus;
        mHasPending = false;
        mWriteBuf = toBuffer(resp.SerializeAsString());
        mWriting = true;
    }

    std::shared_ptr<SharedState> mState;
    ByteBuffer mReqBuf;
    ByteBuffer mWriteBuf;
    std::string mService;
    hpb::HealthCheckResponse::ServingStatus mLastSent = hpb::HealthCheckResponse::UNKNOWN;
    hpb::HealthCheckResponse::ServingStatus mPendingStatus = hpb::HealthCheckResponse::UNKNOWN;
    bool mRegistered = false;
    bool mWriting = false;
    bool mHasPending = false;
    bool mCancelled = false;
    bool mStopping = false;
    bool mFinished = false;
};

// ---------------------------------------------------------------------------
// Fast-path Immediate Unary Reactor (e.g. grpc.health.v1.Health/Check, fast Control.Health/GetLoad)
// ---------------------------------------------------------------------------

class ImmediateUnaryReactor final : public grpc::ServerGenericBidiReactor
{
public:
    ImmediateUnaryReactor(
        std::shared_ptr<SharedState> state, std::function<Status(std::string const&, std::string*)> fn)
        : mState(std::move(state))
        , mHandler(std::move(fn))
    {
        mState->activeReactors.fetch_add(1, std::memory_order_relaxed);
        StartRead(&mReqBuf);
    }

    void OnReadDone(bool ok) override
    {
        if (!ok)
        {
            Finish(Status(StatusCode::CANCELLED, "request read failed"));
            return;
        }
        std::string respBytes;
        Status st = mHandler(toString(mReqBuf), &respBytes);
        if (!st.ok())
        {
            Finish(st);
            return;
        }
        mRespBuf = toBuffer(respBytes);
        StartWriteAndFinish(&mRespBuf, grpc::WriteOptions(), Status::OK);
    }

    void OnDone() override
    {
        if (mState->activeReactors.fetch_sub(1, std::memory_order_acq_rel) == 1)
        {
            mState->drainCv.notify_all();
        }
        delete this;
    }

private:
    std::shared_ptr<SharedState> mState;
    std::function<Status(std::string const&, std::string*)> mHandler;
    ByteBuffer mReqBuf;
    ByteBuffer mRespBuf;
};

// ---------------------------------------------------------------------------
// SessionService.Stream Bidi Reactor (with C++ coalescing + backpressure)
// ---------------------------------------------------------------------------

class SessionReactor final : public grpc::ServerGenericBidiReactor
{
public:
    SessionReactor(std::shared_ptr<SharedState> state, grpc::CallbackServerContext* ctx)
        : mState(std::move(state))
    {
        mState->activeReactors.fetch_add(1, std::memory_order_relaxed);
        maybeApplyGrpcCoreAffinity(mState->grpcCoreAffinity);

        auto meta = extractMetadata(ctx);
        {
            std::lock_guard lock(mState->mutex);
            mStreamId = mState->nextId++;
            mSlot = std::make_shared<SessionSlot>();
            mSlot->streamId = mStreamId;
            mSlot->reactor = this;
            mState->sessions[mStreamId] = mSlot;

            EventItem ev;
            ev.kind = kSessionOpened;
            ev.id = mStreamId;
            ev.method = std::string(kSessionStreamMethod);
            ev.metadata = std::move(meta);
            mState->sessionEvents.push_back(std::move(ev));
        }
        mState->eventCv.notify_one();
        StartRead(&mReadBuf);
    }

    void OnReadDone(bool ok) override
    {
        bool finishNow = false;
        Status finishSt = Status::OK;
        bool readAgain = false;

        if (!ok)
        {
            {
                std::lock_guard lock(mState->mutex);
                mReadEof = true;
                if (!mCancelled && !mFinished)
                {
                    EventItem ev;
                    ev.kind = kSessionClientEof;
                    ev.id = mStreamId;
                    mState->sessionEvents.push_back(std::move(ev));
                }
            }
            mState->eventCv.notify_one();
            return;
        }

        std::string raw = toString(mReadBuf);
        // Peek consumed_frame_seq without touching Python so C++ backpressure stays accurate in real time.
        uint64_t progressSeq = 0;
        {
            pb::ClientMessage msg;
            if (msg.ParseFromString(raw))
            {
                switch (msg.payload_case())
                {
                case pb::ClientMessage::kSubmitBatch: progressSeq = msg.submit_batch().consumed_frame_seq(); break;
                case pb::ClientMessage::kCancelBatch: progressSeq = msg.cancel_batch().consumed_frame_seq(); break;
                case pb::ClientMessage::kProgress: progressSeq = msg.progress().consumed_frame_seq(); break;
                default: break;
                }
            }
        }

        {
            std::lock_guard lock(mState->mutex);
            if (mSlot && progressSeq > 0)
            {
                advanceProgressLocked(*mSlot, progressSeq);
            }
            if (mFinished || mCancelled || (mSlot && mSlot->closing))
            {
                if (!mFinished && !mWriting && mSlot && mSlot->finishWithStatus)
                {
                    mFinished = true;
                    finishNow = true;
                    finishSt = mSlot->finishStatus;
                }
            }
            else
            {
                EventItem ev;
                ev.kind = kSessionMessage;
                ev.id = mStreamId;
                ev.payload = std::move(raw);
                mState->sessionEvents.push_back(std::move(ev));
                readAgain = true;
            }
        }
        if (readAgain)
        {
            mState->eventCv.notify_one();
            StartRead(&mReadBuf);
        }
        else if (finishNow)
        {
            Finish(finishSt);
        }
    }

    // Must be called WITHOUT mState->mutex held.
    void kickWriteOrFinish()
    {
        bool doWrite = false;
        bool doFinish = false;
        Status finishSt = Status::OK;
        {
            std::lock_guard lock(mState->mutex);
            prepareNextLocked(&doWrite, &doFinish, &finishSt);
        }
        if (doWrite)
        {
            StartWrite(&mWriteBuf);
        }
        else if (doFinish)
        {
            Finish(finishSt);
        }
    }

    void OnWriteDone(bool ok) override
    {
        bool doWrite = false;
        bool doFinish = false;
        Status finishSt = Status::OK;
        {
            std::lock_guard lock(mState->mutex);
            mWriting = false;
            if (!ok)
            {
                mCancelled = true;
                if (!mFinished)
                {
                    mFinished = true;
                    doFinish = true;
                    finishSt = Status(StatusCode::CANCELLED, "write failed");
                }
            }
            else if (mLastWriteWasEngineDead)
            {
                if (!mFinished)
                {
                    mFinished = true;
                    doFinish = true;
                    finishSt = Status::OK;
                }
            }
            else
            {
                prepareNextLocked(&doWrite, &doFinish, &finishSt);
            }
        }
        if (doWrite)
        {
            StartWrite(&mWriteBuf);
        }
        else if (doFinish)
        {
            Finish(finishSt);
        }
    }

    void OnCancel() override
    {
        bool doFinish = false;
        {
            std::lock_guard lock(mState->mutex);
            mCancelled = true;
            if (mSlot)
            {
                mSlot->closing = true;
            }
            EventItem ev;
            ev.kind = kSessionCancelled;
            ev.id = mStreamId;
            mState->sessionEvents.push_back(std::move(ev));
            if (!mWriting && !mFinished)
            {
                mFinished = true;
                doFinish = true;
            }
        }
        mState->eventCv.notify_one();
        if (doFinish)
        {
            Finish(Status(StatusCode::CANCELLED, "session cancelled"));
        }
    }

    void OnDone() override
    {
        bool notifyCancelled = false;
        {
            std::lock_guard lock(mState->mutex);
            if (mSlot)
            {
                mSlot->reactor = nullptr;
                mSlot->detached = true;
                if (!mCancelled)
                {
                    notifyCancelled = true;
                }
            }
            mState->sessions.erase(mStreamId);
            if (notifyCancelled)
            {
                EventItem ev;
                ev.kind = kSessionCancelled;
                ev.id = mStreamId;
                mState->sessionEvents.push_back(std::move(ev));
            }
        }
        if (notifyCancelled)
        {
            mState->eventCv.notify_one();
        }
        if (mState->activeReactors.fetch_sub(1, std::memory_order_acq_rel) == 1)
        {
            mState->drainCv.notify_all();
        }
        delete this;
    }

    static void advanceProgressLocked(SessionSlot& slot, uint64_t consumedSeq)
    {
        if (consumedSeq <= slot.consumedFrameSeq)
        {
            return;
        }
        slot.consumedFrameSeq = std::min(consumedSeq, slot.emittedFrameSeq);
        while (!slot.unackedFrames.empty() && slot.unackedFrames.front().first <= slot.consumedFrameSeq)
        {
            size_t sz = slot.unackedFrames.front().second;
            slot.unackedFrames.pop_front();
            slot.unackedBytes = (slot.unackedBytes > sz) ? (slot.unackedBytes - sz) : 0;
        }
        slot.stallSinceNs = 0;
        updateStallTimerLocked(slot, steadyNowNs());
    }

    static void updateStallTimerLocked(SessionSlot& slot, uint64_t currentNs)
    {
        size_t unconsumedBytes = slot.outboxBytes + slot.unackedBytes;
        bool shouldTick = (slot.emittedFrameSeq > slot.consumedFrameSeq)
            && (!slot.outbox.empty() || (slot.mergeUnconsumedBytes > 0 && unconsumedBytes > slot.mergeUnconsumedBytes));
        if (shouldTick)
        {
            if (slot.stallSinceNs == 0)
            {
                slot.stallSinceNs = currentNs;
            }
        }
        else
        {
            slot.stallSinceNs = 0;
        }
    }

    static bool checkSlowConsumerLocked(SessionSlot& slot, std::string* reason)
    {
        size_t unconsumedBytes = slot.outboxBytes + slot.unackedBytes;
        if (slot.hardUnconsumedBytes > 0 && unconsumedBytes > slot.hardUnconsumedBytes)
        {
            *reason = "slow consumer hard threshold exceeded: unconsumed_bytes=" + std::to_string(unconsumedBytes)
                + " > " + std::to_string(slot.hardUnconsumedBytes);
            return true;
        }
        uint64_t currentNs = steadyNowNs();
        updateStallTimerLocked(slot, currentNs);
        if (slot.stallTimeoutMs > 0 && slot.stallSinceNs > 0)
        {
            uint64_t elapsedMs = (currentNs - slot.stallSinceNs) / 1000000ULL;
            if (elapsedMs >= slot.stallTimeoutMs)
            {
                *reason = "slow consumer stall timeout exceeded: " + std::to_string(elapsedMs)
                    + "ms >= " + std::to_string(slot.stallTimeoutMs) + "ms";
                return true;
            }
        }
        return false;
    }

private:
    void prepareNextLocked(bool* doWrite, bool* doFinish, Status* finishSt)
    {
        *doWrite = false;
        *doFinish = false;
        if (mFinished || mWriting)
        {
            return;
        }
        if (mCancelled)
        {
            mFinished = true;
            *doFinish = true;
            *finishSt = Status(StatusCode::CANCELLED, "session cancelled");
            return;
        }
        if (!mSlot)
        {
            mFinished = true;
            *doFinish = true;
            *finishSt = Status::OK;
            return;
        }

        // Check C++ slow-consumer hard backpressure before writing next frame.
        std::string slowReason;
        if (!mSlot->finishWithStatus && checkSlowConsumerLocked(*mSlot, &slowReason))
        {
            mSlot->outbox.clear();
            mSlot->outboxBytes = 0;
            mSlot->closing = true;
            mSlot->finishWithStatus = true;
            mSlot->finishStatus = Status(StatusCode::UNAVAILABLE, slowReason);
            EventItem ev;
            ev.kind = kSessionCancelled;
            ev.id = mStreamId;
            mState->sessionEvents.push_back(std::move(ev));
            mState->eventCv.notify_one();
        }

        if (!mSlot->outbox.empty())
        {
            OutboundSessionMsg item = std::move(mSlot->outbox.front());
            mSlot->outbox.pop_front();
            mSlot->outboxBytes = (mSlot->outboxBytes > item.byteSize) ? (mSlot->outboxBytes - item.byteSize) : 0;

            // C++ backlog frame coalescing: if multiple Frame messages sit back-to-back ahead of
            // any barrier and backlog exceeds merge threshold, merge them in C++ before StartWrite.
            uint64_t unconsumedFrames = (mSlot->emittedFrameSeq > mSlot->consumedFrameSeq)
                ? (mSlot->emittedFrameSeq - mSlot->consumedFrameSeq)
                : 0;
            size_t unconsumedBytes = mSlot->outboxBytes + mSlot->unackedBytes;
            bool shouldCoalesce = item.isFrame && !mSlot->outbox.empty() && mSlot->outbox.front().isFrame
                && ((mSlot->mergeUnconsumedFrames > 0 && unconsumedFrames >= mSlot->mergeUnconsumedFrames)
                    || (mSlot->mergeUnconsumedBytes > 0 && unconsumedBytes >= mSlot->mergeUnconsumedBytes));

            if (shouldCoalesce)
            {
                pb::ServerMessage baseMsg;
                if (baseMsg.ParseFromString(item.serialized) && baseMsg.has_frame())
                {
                    uint64_t mergedCount = 0;
                    while (!mSlot->outbox.empty() && mSlot->outbox.front().isFrame)
                    {
                        pb::ServerMessage nextMsg;
                        if (!nextMsg.ParseFromString(mSlot->outbox.front().serialized) || !nextMsg.has_frame())
                        {
                            break;
                        }
                        if (!coalesceFrameInto(*baseMsg.mutable_frame(), nextMsg.frame(), mSlot->maxRowsPerFrame,
                                mSlot->maxFrameBytes))
                        {
                            break;
                        }
                        size_t nextSz = mSlot->outbox.front().byteSize;
                        mSlot->outbox.pop_front();
                        mSlot->outboxBytes = (mSlot->outboxBytes > nextSz) ? (mSlot->outboxBytes - nextSz) : 0;
                        ++mergedCount;
                    }
                    if (mergedCount > 0)
                    {
                        mState->coalescedFrameCount.fetch_add(mergedCount, std::memory_order_relaxed);
                        // Assign contiguous frame_seq on emission.
                        uint64_t seq = ++mSlot->emittedFrameSeq;
                        baseMsg.mutable_frame()->set_frame_seq(seq);
                        item.serialized = baseMsg.SerializeAsString();
                        item.byteSize = item.serialized.size();
                        item.frameSeq = seq;
                    }
                    else
                    {
                        uint64_t seq = ++mSlot->emittedFrameSeq;
                        baseMsg.mutable_frame()->set_frame_seq(seq);
                        item.serialized = baseMsg.SerializeAsString();
                        item.byteSize = item.serialized.size();
                        item.frameSeq = seq;
                    }
                }
            }
            else if (item.isFrame)
            {
                // Stamp contiguous frame_seq on the wire Frame if emitted via C++ coalescer.
                pb::ServerMessage msg;
                if (msg.ParseFromString(item.serialized) && msg.has_frame())
                {
                    uint64_t seq = ++mSlot->emittedFrameSeq;
                    if (msg.frame().frame_seq() != seq)
                    {
                        msg.mutable_frame()->set_frame_seq(seq);
                        item.serialized = msg.SerializeAsString();
                        item.byteSize = item.serialized.size();
                    }
                    item.frameSeq = seq;
                }
            }

            if (item.isFrame && item.frameSeq > 0)
            {
                mSlot->unackedFrames.emplace_back(item.frameSeq, item.byteSize);
                mSlot->unackedBytes += item.byteSize;
                updateStallTimerLocked(*mSlot, steadyNowNs());
            }

            mLastWriteWasEngineDead = item.isEngineDead;
            mWriteBuf = toBuffer(item.serialized);
            mWriting = true;
            *doWrite = true;
            return;
        }

        if (mSlot->finishWithStatus)
        {
            mFinished = true;
            *doFinish = true;
            *finishSt = mSlot->finishStatus;
            return;
        }
    }

    std::shared_ptr<SharedState> mState;
    std::shared_ptr<SessionSlot> mSlot;
    uint64_t mStreamId = 0;
    ByteBuffer mReadBuf;
    ByteBuffer mWriteBuf;
    bool mWriting = false;
    bool mFinished = false;
    bool mCancelled = false;
    bool mReadEof = false;
    bool mLastWriteWasEngineDead = false;
};

// ---------------------------------------------------------------------------
// Generic Unary Call Reactor (ControlService unary RPCs + ReleaseBlobs)
// Also handles ControlService.Health(run_probe=false) directly in C++ (zero GIL).
// ---------------------------------------------------------------------------

class UnaryCallReactor final : public grpc::ServerGenericBidiReactor
{
public:
    UnaryCallReactor(std::shared_ptr<SharedState> state, std::string method, grpc::CallbackServerContext* ctx,
        bool fastControlHealth = false)
        : mState(std::move(state))
        , mMethod(std::move(method))
        , mMetadata(extractMetadata(ctx))
        , mFastControlHealth(fastControlHealth)
    {
        mState->activeReactors.fetch_add(1, std::memory_order_relaxed);
        StartRead(&mReqBuf);
    }

    void OnReadDone(bool ok) override
    {
        if (!ok)
        {
            Finish(Status(StatusCode::CANCELLED, "call read failed"));
            return;
        }
        std::string reqData = toString(mReqBuf);

        // Guardrail #3: ControlService.Health(probe=false) answered directly in C++ without GIL.
        if (mFastControlHealth)
        {
            pb::HealthRequest hreq;
            if (hreq.ParseFromString(reqData) && !hreq.probe())
            {
                pb::HealthResponse hresp;
                {
                    std::lock_guard lock(mState->mutex);
                    int st = mState->healthState;
                    bool alive = (st != static_cast<int>(pb::HEALTH_STATE_DEAD));
                    bool healthy = (st == static_cast<int>(pb::HEALTH_STATE_SERVING)
                        || st == static_cast<int>(pb::HEALTH_STATE_DEGRADED));
                    hresp.set_state(static_cast<pb::HealthState>(st));
                    hresp.set_active_handoffs(mState->activeHandoffs);
                    auto* c1 = hresp.add_checks();
                    c1->set_name("executor_loop");
                    c1->set_ok(healthy);
                    c1->set_message(healthy
                            ? "ok"
                            : (mState->healthMessage.empty() ? "executor unhealthy" : mState->healthMessage));
                    auto* c2 = hresp.add_checks();
                    c2->set_name("adapter");
                    c2->set_ok(alive);
                    c2->set_message(alive ? "ok" : "engine dead");
                    if (!mState->healthTransferBackend.empty())
                    {
                        auto* c3 = hresp.add_checks();
                        c3->set_name("transceiver");
                        c3->set_ok(healthy);
                        c3->set_message(mState->healthTransferBackend);
                    }
                }
                mRespBuf = toBuffer(hresp.SerializeAsString());
                StartWriteAndFinish(&mRespBuf, grpc::WriteOptions(), Status::OK);
                return;
            }
        }

        bool stopped = false;
        {
            std::lock_guard lock(mState->mutex);
            if (mState->stopped.load(std::memory_order_relaxed))
            {
                stopped = true;
            }
            else
            {
                mCallId = mState->nextId++;
                mRegistered = true;
                mState->unaryCalls[mCallId] = this;
                EventItem ev;
                ev.kind = kUnaryCall;
                ev.id = mCallId;
                ev.method = mMethod;
                ev.payload = std::move(reqData);
                ev.metadata = std::move(mMetadata);
                mState->controlEvents.push_back(std::move(ev));
            }
        }
        if (stopped)
        {
            Finish(Status(StatusCode::UNAVAILABLE, "server stopped"));
            return;
        }
        mState->controlCv.notify_one();
    }

    void reply(std::string_view data)
    {
        mRespBuf = toBuffer(data);
        StartWriteAndFinish(&mRespBuf, grpc::WriteOptions(), Status::OK);
    }

    void fail(Status status)
    {
        Finish(std::move(status));
    }

    void OnCancel() override
    {
        bool finishNow = false;
        {
            std::lock_guard lock(mState->mutex);
            if (mRegistered && mState->unaryCalls.erase(mCallId) > 0)
            {
                finishNow = true;
            }
        }
        if (finishNow)
        {
            Finish(Status(StatusCode::CANCELLED, "call cancelled"));
        }
    }

    void OnDone() override
    {
        {
            std::lock_guard lock(mState->mutex);
            if (mRegistered)
            {
                mState->unaryCalls.erase(mCallId);
            }
        }
        if (mState->activeReactors.fetch_sub(1, std::memory_order_acq_rel) == 1)
        {
            mState->drainCv.notify_all();
        }
        delete this;
    }

private:
    std::shared_ptr<SharedState> mState;
    std::string mMethod;
    std::vector<std::pair<std::string, std::string>> mMetadata;
    bool mFastControlHealth = false;
    uint64_t mCallId = 0;
    bool mRegistered = false;
    ByteBuffer mReqBuf;
    ByteBuffer mRespBuf;
};

// ---------------------------------------------------------------------------
// Generic Server-Streaming Reactor (SubscribeKvEvents, FetchBlob)
// ---------------------------------------------------------------------------

class ServerStreamReactor final : public grpc::ServerGenericBidiReactor
{
public:
    ServerStreamReactor(std::shared_ptr<SharedState> state, std::string method, grpc::CallbackServerContext* ctx)
        : mState(std::move(state))
        , mMethod(std::move(method))
        , mMetadata(extractMetadata(ctx))
    {
        mState->activeReactors.fetch_add(1, std::memory_order_relaxed);
        StartRead(&mReqBuf);
    }

    void OnReadDone(bool ok) override
    {
        if (!ok)
        {
            Finish(Status(StatusCode::CANCELLED, "stream read failed"));
            return;
        }
        std::string reqData = toString(mReqBuf);
        bool stopped = false;
        {
            std::lock_guard lock(mState->mutex);
            if (mState->stopped.load(std::memory_order_relaxed))
            {
                stopped = true;
            }
            else
            {
                mCallId = mState->nextId++;
                mRegistered = true;
                mState->serverStreams[mCallId] = this;
                EventItem ev;
                ev.kind = kServerStreamOpen;
                ev.id = mCallId;
                ev.method = mMethod;
                ev.payload = std::move(reqData);
                ev.metadata = std::move(mMetadata);
                mState->controlEvents.push_back(std::move(ev));
            }
        }
        if (stopped)
        {
            Finish(Status(StatusCode::UNAVAILABLE, "server stopped"));
            return;
        }
        mState->controlCv.notify_one();
    }

    void enqueueWriteLocked(std::string data, bool* shouldWrite)
    {
        *shouldWrite = false;
        if (mFinished || mCancelled || mFinishPending)
        {
            return;
        }
        mOutbox.push_back(std::move(data));
        if (!mWriting)
        {
            mWriteBuf = toBuffer(mOutbox.front());
            mOutbox.pop_front();
            mWriting = true;
            *shouldWrite = true;
        }
    }

    void requestFinishLocked(Status status, bool* shouldFinish)
    {
        *shouldFinish = false;
        if (mFinished)
        {
            return;
        }
        mFinishPending = true;
        mFinishStatus = std::move(status);
        if (!mWriting)
        {
            mFinished = true;
            *shouldFinish = true;
        }
    }

    void startPreparedWrite()
    {
        StartWrite(&mWriteBuf);
    }

    void finishNow(Status status)
    {
        Finish(std::move(status));
    }

    void OnWriteDone(bool ok) override
    {
        bool writeAgain = false;
        bool doFinish = false;
        Status finishSt = Status::OK;
        {
            std::lock_guard lock(mState->mutex);
            mWriting = false;
            if (!ok || mCancelled)
            {
                if (!mFinished)
                {
                    mFinished = true;
                    doFinish = true;
                    finishSt = Status(StatusCode::CANCELLED, "stream write failed");
                }
            }
            else if (!mOutbox.empty())
            {
                mWriteBuf = toBuffer(mOutbox.front());
                mOutbox.pop_front();
                mWriting = true;
                writeAgain = true;
            }
            else if (mFinishPending && !mFinished)
            {
                mFinished = true;
                doFinish = true;
                finishSt = mFinishStatus;
            }
        }
        if (writeAgain)
        {
            StartWrite(&mWriteBuf);
        }
        else if (doFinish)
        {
            Finish(finishSt);
        }
    }

    void OnCancel() override
    {
        bool doFinish = false;
        {
            std::lock_guard lock(mState->mutex);
            mCancelled = true;
            if (mRegistered)
            {
                EventItem ev;
                ev.kind = kCallCancelled;
                ev.id = mCallId;
                ev.method = mMethod;
                mState->controlEvents.push_back(std::move(ev));
            }
            if (!mWriting && !mFinished)
            {
                mFinished = true;
                doFinish = true;
            }
        }
        mState->controlCv.notify_one();
        if (doFinish)
        {
            Finish(Status(StatusCode::CANCELLED, "stream cancelled"));
        }
    }

    void OnDone() override
    {
        {
            std::lock_guard lock(mState->mutex);
            if (mRegistered)
            {
                mState->serverStreams.erase(mCallId);
            }
        }
        if (mState->activeReactors.fetch_sub(1, std::memory_order_acq_rel) == 1)
        {
            mState->drainCv.notify_all();
        }
        delete this;
    }

private:
    std::shared_ptr<SharedState> mState;
    std::string mMethod;
    std::vector<std::pair<std::string, std::string>> mMetadata;
    uint64_t mCallId = 0;
    bool mRegistered = false;
    ByteBuffer mReqBuf;
    ByteBuffer mWriteBuf;
    std::deque<std::string> mOutbox;
    bool mWriting = false;
    bool mFinishPending = false;
    Status mFinishStatus = Status::OK;
    bool mCancelled = false;
    bool mFinished = false;
};

// ---------------------------------------------------------------------------
// Generic Client-Streaming Reactor (BlobService.UploadBlob)
// ---------------------------------------------------------------------------

class ClientStreamReactor final : public grpc::ServerGenericBidiReactor
{
public:
    ClientStreamReactor(std::shared_ptr<SharedState> state, std::string method, grpc::CallbackServerContext* ctx)
        : mState(std::move(state))
        , mMethod(std::move(method))
        , mMetadata(extractMetadata(ctx))
    {
        mState->activeReactors.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard lock(mState->mutex);
            mCallId = mState->nextId++;
            mRegistered = true;
            mState->clientStreams[mCallId] = this;
        }
        StartRead(&mReadBuf);
    }

    void OnReadDone(bool ok) override
    {
        bool readAgain = false;
        {
            std::lock_guard lock(mState->mutex);
            if (mFinished || mCancelled || mState->stopped.load(std::memory_order_relaxed))
            {
                return;
            }
            if (!ok)
            {
                EventItem ev;
                ev.kind = kClientStreamEof;
                ev.id = mCallId;
                ev.method = mMethod;
                mState->controlEvents.push_back(std::move(ev));
            }
            else
            {
                EventItem ev;
                ev.kind = kClientStreamMsg;
                ev.id = mCallId;
                ev.method = mMethod;
                ev.payload = toString(mReadBuf);
                if (!mSentMeta)
                {
                    ev.metadata = std::move(mMetadata);
                    mSentMeta = true;
                }
                mState->controlEvents.push_back(std::move(ev));
                readAgain = true;
            }
        }
        mState->controlCv.notify_one();
        if (readAgain)
        {
            StartRead(&mReadBuf);
        }
    }

    void reply(std::string_view data)
    {
        mRespBuf = toBuffer(data);
        StartWriteAndFinish(&mRespBuf, grpc::WriteOptions(), Status::OK);
    }

    void fail(Status status)
    {
        Finish(std::move(status));
    }

    void OnCancel() override
    {
        bool doFinish = false;
        {
            std::lock_guard lock(mState->mutex);
            mCancelled = true;
            if (mRegistered && mState->clientStreams.erase(mCallId) > 0)
            {
                EventItem ev;
                ev.kind = kCallCancelled;
                ev.id = mCallId;
                ev.method = mMethod;
                mState->controlEvents.push_back(std::move(ev));
                mFinished = true;
                doFinish = true;
            }
        }
        mState->controlCv.notify_one();
        if (doFinish)
        {
            Finish(Status(StatusCode::CANCELLED, "client stream cancelled"));
        }
    }

    void OnDone() override
    {
        {
            std::lock_guard lock(mState->mutex);
            if (mRegistered)
            {
                mState->clientStreams.erase(mCallId);
            }
        }
        if (mState->activeReactors.fetch_sub(1, std::memory_order_acq_rel) == 1)
        {
            mState->drainCv.notify_all();
        }
        delete this;
    }

private:
    std::shared_ptr<SharedState> mState;
    std::string mMethod;
    std::vector<std::pair<std::string, std::string>> mMetadata;
    uint64_t mCallId = 0;
    bool mRegistered = false;
    bool mSentMeta = false;
    bool mCancelled = false;
    bool mFinished = false;
    ByteBuffer mReadBuf;
    ByteBuffer mRespBuf;
};

class UnimplementedReactor final : public grpc::ServerGenericBidiReactor
{
public:
    explicit UnimplementedReactor(std::string method)
    {
        Finish(Status(StatusCode::UNIMPLEMENTED, "unknown method: " + method));
    }

    void OnDone() override
    {
        delete this;
    }
};

// ---------------------------------------------------------------------------
// CallbackGenericService dispatcher (zero GIL on all gRPC callback threads)
// ---------------------------------------------------------------------------

class ServeEngineGenericService final : public grpc::CallbackGenericService
{
public:
    explicit ServeEngineGenericService(std::shared_ptr<SharedState> state)
        : mState(std::move(state))
    {
    }

    grpc::ServerGenericBidiReactor* CreateReactor(grpc::GenericCallbackServerContext* ctx) override
    {
        maybeApplyGrpcCoreAffinity(mState->grpcCoreAffinity);
        std::string const method = ctx->method();

        // 1. Standard grpc.health.v1.Health (v1.1 P-1) — answered directly in C++, zero GIL.
        if (method == kHealthCheckMethod)
        {
            auto st = mState;
            return new ImmediateUnaryReactor(st,
                [st](std::string const& reqBytes, std::string* respBytes) -> Status
                {
                    hpb::HealthCheckRequest req;
                    if (!req.ParseFromString(reqBytes))
                    {
                        return Status(StatusCode::INVALID_ARGUMENT, "invalid HealthCheckRequest");
                    }
                    int healthState = 0;
                    {
                        std::lock_guard lock(st->mutex);
                        healthState = st->healthState;
                    }
                    hpb::HealthCheckResponse::ServingStatus status = hpb::HealthCheckResponse::UNKNOWN;
                    if (!mapHealthStatus(req.service(), healthState, &status))
                    {
                        return Status(StatusCode::NOT_FOUND, "unknown health service: " + req.service());
                    }
                    hpb::HealthCheckResponse resp;
                    resp.set_status(status);
                    *respBytes = resp.SerializeAsString();
                    return Status::OK;
                });
        }
        if (method == kHealthWatchMethod)
        {
            return new HealthWatchReactor(mState);
        }

        // 2. SessionService.Stream (bidirectional streaming with C++ coalescing & backpressure).
        if (method == kSessionStreamMethod)
        {
            return new SessionReactor(mState, ctx);
        }

        // 3. ControlService
        if (method.rfind(kControlPrefix, 0) == 0)
        {
            std::string const rpc = method.substr(kControlPrefix.size());

            // Fast-path C++ Health (run_probe == false answered in C++ without GIL;
            // run_probe == true falls through to Python intake).
            if (rpc == "Health")
            {
                bool useFast = false;
                {
                    std::lock_guard lock(mState->mutex);
                    useFast = mState->fastHealthEnabled;
                }
                return new UnaryCallReactor(mState, method, ctx, useFast);
            }

            // Fast-path C++ GetLoad when Python has published a fresh snapshot (<2s) — zero GIL.
            if (rpc == "GetLoad")
            {
                std::string snap;
                uint64_t updatedNs = 0;
                {
                    std::lock_guard lock(mState->mutex);
                    snap = mState->cachedLoadBytes;
                    updatedNs = mState->cachedLoadUpdatedWallNs;
                }
                if (!snap.empty() && wallNowNs() - updatedNs < 2000000000ULL)
                {
                    return new ImmediateUnaryReactor(mState,
                        [snap = std::move(snap)](std::string const&, std::string* respBytes) -> Status
                        {
                            *respBytes = snap;
                            return Status::OK;
                        });
                }
            }

            if (rpc == "SubscribeKvEvents")
            {
                return new ServerStreamReactor(mState, method, ctx);
            }
            return new UnaryCallReactor(mState, method, ctx);
        }

        // 4. BlobService
        if (method.rfind(kBlobPrefix, 0) == 0)
        {
            std::string const rpc = method.substr(kBlobPrefix.size());
            if (rpc == "FetchBlob")
            {
                return new ServerStreamReactor(mState, method, ctx);
            }
            if (rpc == "UploadBlob")
            {
                return new ClientStreamReactor(mState, method, ctx);
            }
            if (rpc == "ReleaseBlobs")
            {
                return new UnaryCallReactor(mState, method, ctx);
            }
        }

        return new UnimplementedReactor(method);
    }

private:
    std::shared_ptr<SharedState> mState;
};

// ---------------------------------------------------------------------------
// Python-facing nanobind class: NativeServeEngineGrpcServer
// ---------------------------------------------------------------------------

class NativeServeEngineGrpcServer
{
public:
    NativeServeEngineGrpcServer(std::string const& bindAddress, int maxMessageBytes, std::string const& coreAffinity)
        : mState(std::make_shared<SharedState>())
        , mService(mState)
    {
        mState->grpcCoreAffinity = coreAffinity;
        int const maxBytes = (maxMessageBytes > 0) ? maxMessageBytes : kMaxGrpcMessageBytes;

        grpc::ServerBuilder builder;
        builder.AddListeningPort(bindAddress, grpc::InsecureServerCredentials(), &mBoundPort);
        builder.RegisterCallbackGenericService(&mService);
        builder.SetMaxReceiveMessageSize(maxBytes);
        builder.SetMaxSendMessageSize(maxBytes);
        builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_TIME_MS, 30000);
        builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, 10000);
        builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1);
        builder.AddChannelArgument(GRPC_ARG_HTTP2_MAX_PINGS_WITHOUT_DATA, 0);
        builder.AddChannelArgument(GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS, 10000);
        builder.AddChannelArgument(GRPC_ARG_ALLOW_REUSEPORT, 0);

        mServer = builder.BuildAndStart();
        if (!mServer || mBoundPort <= 0)
        {
            throw std::runtime_error("Failed to bind NativeServeEngineGrpcServer on " + bindAddress);
        }
    }

    ~NativeServeEngineGrpcServer()
    {
        stop(1.0);
    }

    int port() const
    {
        return mBoundPort;
    }

    uint64_t coalescedFrameCount() const
    {
        return mState->coalescedFrameCount.load(std::memory_order_relaxed);
    }

    // Set C++ HealthState (updates standard grpc.health.v1 Check + active Watch streams, zero GIL).
    void setHealthState(
        int healthState, std::string const& message, std::string const& transferBackend, uint32_t activeHandoffs)
    {
        nb::gil_scoped_release release;
        std::vector<HealthWatchReactor*> toWrite;
        {
            std::lock_guard lock(mState->mutex);
            mState->healthState = healthState;
            mState->healthMessage = message;
            if (!transferBackend.empty())
            {
                mState->healthTransferBackend = transferBackend;
            }
            mState->activeHandoffs = activeHandoffs;
            for (auto* w : mState->healthWatchers)
            {
                w->notifyStateLocked(healthState, toWrite);
            }
        }
        for (auto* w : toWrite)
        {
            w->startPreparedWrite();
        }
    }

    // Publish serialized LoadInfo snapshot for zero-GIL GetLoad fast path (empty clears cache).
    void setLoadSnapshot(nb::bytes const& data)
    {
        std::string copy(data.c_str(), data.size());
        nb::gil_scoped_release release;
        std::lock_guard lock(mState->mutex);
        mState->cachedLoadBytes = std::move(copy);
        mState->cachedLoadUpdatedWallNs = wallNowNs();
    }

    // Configure per-session C++ coalescing & backpressure limits after SessionOpen.
    void configureSession(uint64_t streamId, uint32_t maxRowsPerFrame, uint32_t maxFrameBytes,
        uint32_t mergeUnconsumedFrames, uint64_t mergeUnconsumedBytes, uint64_t hardUnconsumedBytes,
        uint32_t stallTimeoutMs)
    {
        nb::gil_scoped_release release;
        std::lock_guard lock(mState->mutex);
        auto it = mState->sessions.find(streamId);
        if (it == mState->sessions.end())
        {
            return;
        }
        auto& s = *it->second;
        s.maxRowsPerFrame = maxRowsPerFrame;
        s.maxFrameBytes = maxFrameBytes;
        s.mergeUnconsumedFrames = mergeUnconsumedFrames;
        s.mergeUnconsumedBytes = mergeUnconsumedBytes;
        s.hardUnconsumedBytes = hardUnconsumedBytes;
        s.stallTimeoutMs = stallTimeoutMs;
    }

    // Poll next batch of SessionService events (blocks without GIL up to timeout seconds).
    nb::object takeSessionEvents(std::optional<double> timeout)
    {
        std::deque<EventItem> batch;
        bool stoppedEmpty = false;
        {
            nb::gil_scoped_release release;
            std::unique_lock lock(mState->mutex);
            auto pred = [this] { return !mState->sessionEvents.empty() || mState->stopped.load(); };
            if (timeout.has_value())
            {
                auto dur = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::duration<double>(std::max(0.0, *timeout)));
                mState->eventCv.wait_for(lock, dur, pred);
            }
            else
            {
                mState->eventCv.wait(lock, pred);
            }
            if (mState->sessionEvents.empty() && mState->stopped.load())
            {
                stoppedEmpty = true;
            }
            else
            {
                batch.swap(mState->sessionEvents);
            }
        }
        if (stoppedEmpty)
        {
            return nb::none();
        }
        return eventsToPython(batch);
    }

    // Poll next batch of ControlService / BlobService events (blocks without GIL up to timeout seconds).
    nb::object takeControlEvents(std::optional<double> timeout)
    {
        std::deque<EventItem> batch;
        bool stoppedEmpty = false;
        {
            nb::gil_scoped_release release;
            std::unique_lock lock(mState->mutex);
            auto pred = [this] { return !mState->controlEvents.empty() || mState->stopped.load(); };
            if (timeout.has_value())
            {
                auto dur = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::duration<double>(std::max(0.0, *timeout)));
                mState->controlCv.wait_for(lock, dur, pred);
            }
            else
            {
                mState->controlCv.wait(lock, pred);
            }
            if (mState->controlEvents.empty() && mState->stopped.load())
            {
                stoppedEmpty = true;
            }
            else
            {
                batch.swap(mState->controlEvents);
            }
        }
        if (stoppedEmpty)
        {
            return nb::none();
        }
        return eventsToPython(batch);
    }

    // Guardrail #2: ALL send/reply/fail/finish methods copy Python bytes FIRST, then release GIL
    // before acquiring mutex or invoking gRPC StartWrite/Finish.
    bool sendSessionMessage(
        uint64_t streamId, nb::bytes const& data, bool isFrame, bool isNoticeBarrier, bool isEngineDead)
    {
        std::string copy(data.c_str(), data.size());
        nb::gil_scoped_release release;
        SessionReactor* reactor = nullptr;
        {
            std::lock_guard lock(mState->mutex);
            auto it = mState->sessions.find(streamId);
            if (it == mState->sessions.end() || it->second->closing || it->second->reactor == nullptr)
            {
                return false;
            }
            auto& slot = *it->second;
            OutboundSessionMsg msg;
            msg.byteSize = copy.size();
            msg.serialized = std::move(copy);
            msg.isFrame = isFrame;
            msg.isNoticeBarrier = isNoticeBarrier;
            msg.isEngineDead = isEngineDead;
            slot.outboxBytes += msg.byteSize;
            slot.outbox.push_back(std::move(msg));
            reactor = slot.reactor;
        }
        if (reactor != nullptr)
        {
            reactor->kickWriteOrFinish();
        }
        return true;
    }

    void finishSession(uint64_t streamId, int grpcCode, std::string const& message)
    {
        nb::gil_scoped_release release;
        SessionReactor* reactor = nullptr;
        {
            std::lock_guard lock(mState->mutex);
            auto it = mState->sessions.find(streamId);
            if (it == mState->sessions.end() || it->second->reactor == nullptr)
            {
                return;
            }
            auto& slot = *it->second;
            slot.closing = true;
            slot.finishWithStatus = true;
            slot.finishStatus = (grpcCode == 0) ? Status::OK : Status(static_cast<StatusCode>(grpcCode), message);
            if (grpcCode != 0)
            {
                // Error aborts drop unsent messages immediately.
                slot.outbox.clear();
                slot.outboxBytes = 0;
            }
            reactor = slot.reactor;
        }
        if (reactor != nullptr)
        {
            reactor->kickWriteOrFinish();
        }
    }

    void replyUnary(uint64_t callId, nb::bytes const& data)
    {
        std::string copy(data.c_str(), data.size());
        nb::gil_scoped_release release;
        UnaryCallReactor* reactor = nullptr;
        ClientStreamReactor* clientStream = nullptr;
        {
            std::lock_guard lock(mState->mutex);
            auto it = mState->unaryCalls.find(callId);
            if (it != mState->unaryCalls.end())
            {
                reactor = it->second;
                mState->unaryCalls.erase(it);
            }
            else
            {
                auto cit = mState->clientStreams.find(callId);
                if (cit != mState->clientStreams.end())
                {
                    clientStream = cit->second;
                    mState->clientStreams.erase(cit);
                }
            }
        }
        if (reactor != nullptr)
        {
            reactor->reply(copy);
        }
        else if (clientStream != nullptr)
        {
            clientStream->reply(copy);
        }
    }

    void failCall(uint64_t callId, int grpcCode, std::string const& message)
    {
        nb::gil_scoped_release release;
        UnaryCallReactor* unary = nullptr;
        ClientStreamReactor* cstream = nullptr;
        ServerStreamReactor* sstream = nullptr;
        bool finishSstream = false;
        Status st(static_cast<StatusCode>(grpcCode), message);
        {
            std::lock_guard lock(mState->mutex);
            if (auto it = mState->unaryCalls.find(callId); it != mState->unaryCalls.end())
            {
                unary = it->second;
                mState->unaryCalls.erase(it);
            }
            else if (auto cit = mState->clientStreams.find(callId); cit != mState->clientStreams.end())
            {
                cstream = cit->second;
                mState->clientStreams.erase(cit);
            }
            else if (auto sit = mState->serverStreams.find(callId); sit != mState->serverStreams.end())
            {
                sstream = sit->second;
                sstream->requestFinishLocked(st, &finishSstream);
            }
        }
        if (unary != nullptr)
        {
            unary->fail(st);
        }
        else if (cstream != nullptr)
        {
            cstream->fail(st);
        }
        else if (sstream != nullptr && finishSstream)
        {
            sstream->finishNow(st);
        }
    }

    bool sendServerStream(uint64_t callId, nb::bytes const& data)
    {
        std::string copy(data.c_str(), data.size());
        nb::gil_scoped_release release;
        ServerStreamReactor* reactor = nullptr;
        bool shouldWrite = false;
        {
            std::lock_guard lock(mState->mutex);
            auto it = mState->serverStreams.find(callId);
            if (it == mState->serverStreams.end())
            {
                return false;
            }
            reactor = it->second;
            reactor->enqueueWriteLocked(std::move(copy), &shouldWrite);
        }
        if (shouldWrite && reactor != nullptr)
        {
            reactor->startPreparedWrite();
        }
        return true;
    }

    void finishServerStream(uint64_t callId, int grpcCode, std::string const& message)
    {
        nb::gil_scoped_release release;
        ServerStreamReactor* reactor = nullptr;
        bool shouldFinish = false;
        Status st = (grpcCode == 0) ? Status::OK : Status(static_cast<StatusCode>(grpcCode), message);
        {
            std::lock_guard lock(mState->mutex);
            auto it = mState->serverStreams.find(callId);
            if (it == mState->serverStreams.end())
            {
                return;
            }
            reactor = it->second;
            reactor->requestFinishLocked(st, &shouldFinish);
        }
        if (shouldFinish && reactor != nullptr)
        {
            reactor->finishNow(st);
        }
    }

    void stop(double graceSeconds)
    {
        if (!mServer)
        {
            return;
        }
        auto const deadline = std::chrono::system_clock::now()
            + std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::duration<double>(std::max(0.1, graceSeconds)));

        std::vector<HealthWatchReactor*> watchersToFinish;
        std::vector<UnaryCallReactor*> unariesToFail;
        std::vector<ClientStreamReactor*> cstreamsToFail;
        std::vector<std::pair<ServerStreamReactor*, Status>> sstreamsToFinish;
        std::vector<SessionReactor*> sessionsToKick;
        {
            std::lock_guard lock(mState->mutex);
            mState->closing.store(true, std::memory_order_release);
            mState->stopped.store(true, std::memory_order_release);
            for (auto* w : mState->healthWatchers)
            {
                w->stopLocked(watchersToFinish);
            }
            for (auto& [id, r] : mState->unaryCalls)
            {
                unariesToFail.push_back(r);
            }
            mState->unaryCalls.clear();
            for (auto& [id, r] : mState->clientStreams)
            {
                cstreamsToFail.push_back(r);
            }
            mState->clientStreams.clear();
            for (auto& [id, r] : mState->serverStreams)
            {
                bool fin = false;
                r->requestFinishLocked(Status(StatusCode::UNAVAILABLE, "server shutting down"), &fin);
                if (fin)
                {
                    sstreamsToFinish.emplace_back(r, Status(StatusCode::UNAVAILABLE, "server shutting down"));
                }
            }
            for (auto& [id, slot] : mState->sessions)
            {
                slot->closing = true;
                if (!slot->finishWithStatus)
                {
                    slot->finishWithStatus = true;
                    slot->finishStatus = Status::OK;
                }
                if (slot->reactor != nullptr)
                {
                    sessionsToKick.push_back(slot->reactor);
                }
            }
            mState->eventCv.notify_all();
            mState->controlCv.notify_all();
        }
        for (auto* w : watchersToFinish)
        {
            w->finishOk();
        }
        for (auto* r : unariesToFail)
        {
            r->fail(Status(StatusCode::UNAVAILABLE, "server shutting down"));
        }
        for (auto* r : cstreamsToFail)
        {
            r->fail(Status(StatusCode::UNAVAILABLE, "server shutting down"));
        }
        for (auto& [r, st] : sstreamsToFinish)
        {
            r->finishNow(st);
        }
        for (auto* r : sessionsToKick)
        {
            r->kickWriteOrFinish();
        }

        mServer->Shutdown(deadline);
        mServer->Wait();
        mServer.reset();
    }

private:
    static nb::list eventsToPython(std::deque<EventItem> const& batch)
    {
        nb::list out;
        for (auto const& ev : batch)
        {
            nb::list metaList;
            for (auto const& [k, v] : ev.metadata)
            {
                metaList.append(nb::make_tuple(k, v));
            }
            out.append(
                nb::make_tuple(ev.kind, ev.id, ev.method, nb::bytes(ev.payload.data(), ev.payload.size()), metaList));
        }
        return out;
    }

    std::shared_ptr<SharedState> mState;
    ServeEngineGenericService mService;
    std::unique_ptr<grpc::Server> mServer;
    int mBoundPort = 0;
};

} // namespace

void initBindings(nb::module_& m)
{
    m.attr("EVT_SESSION_OPENED") = static_cast<int>(kSessionOpened);
    m.attr("EVT_SESSION_MESSAGE") = static_cast<int>(kSessionMessage);
    m.attr("EVT_SESSION_CLIENT_EOF") = static_cast<int>(kSessionClientEof);
    m.attr("EVT_SESSION_CANCELLED") = static_cast<int>(kSessionCancelled);
    m.attr("EVT_UNARY_CALL") = static_cast<int>(kUnaryCall);
    m.attr("EVT_SERVER_STREAM_OPEN") = static_cast<int>(kServerStreamOpen);
    m.attr("EVT_CLIENT_STREAM_MSG") = static_cast<int>(kClientStreamMsg);
    m.attr("EVT_CLIENT_STREAM_EOF") = static_cast<int>(kClientStreamEof);
    m.attr("EVT_CALL_CANCELLED") = static_cast<int>(kCallCancelled);

    nb::class_<NativeServeEngineGrpcServer>(m, "NativeServeEngineGrpcServer",
        "Rank-0 C++ gRPC Callback server for trtllm.serve_engine.v1 (v1.1) via nanobind. "
        "All gRPC network I/O, grpc.health.v1 P-1, backlog frame coalescing, and consumed_frame_seq "
        "backpressure run on C++ callback threads without holding the Python GIL.")
        .def(nb::init<std::string const&, int, std::string const&>(), nb::arg("bind_address"),
            nb::arg("max_message_bytes") = kMaxGrpcMessageBytes, nb::arg("core_affinity") = std::string())
        .def_prop_ro("port", &NativeServeEngineGrpcServer::port)
        .def_prop_ro("coalesced_frame_count", &NativeServeEngineGrpcServer::coalescedFrameCount)
        .def("set_health_state", &NativeServeEngineGrpcServer::setHealthState, nb::arg("health_state"),
            nb::arg("message") = std::string(), nb::arg("transfer_backend") = std::string(),
            nb::arg("active_handoffs") = 0u)
        .def("set_load_snapshot", &NativeServeEngineGrpcServer::setLoadSnapshot, nb::arg("data"))
        .def("configure_session", &NativeServeEngineGrpcServer::configureSession, nb::arg("stream_id"),
            nb::arg("max_rows_per_frame"), nb::arg("max_frame_bytes"), nb::arg("merge_unconsumed_frames"),
            nb::arg("merge_unconsumed_bytes"), nb::arg("hard_unconsumed_bytes"), nb::arg("stall_timeout_ms"))
        .def("take_session_events", &NativeServeEngineGrpcServer::takeSessionEvents, nb::arg("timeout") = nb::none())
        .def("take_control_events", &NativeServeEngineGrpcServer::takeControlEvents, nb::arg("timeout") = nb::none())
        .def("send_session_message", &NativeServeEngineGrpcServer::sendSessionMessage, nb::arg("stream_id"),
            nb::arg("data"), nb::arg("is_frame") = false, nb::arg("is_notice_barrier") = false,
            nb::arg("is_engine_dead") = false)
        .def("finish_session", &NativeServeEngineGrpcServer::finishSession, nb::arg("stream_id"),
            nb::arg("grpc_code") = 0, nb::arg("message") = std::string())
        .def("reply_unary", &NativeServeEngineGrpcServer::replyUnary, nb::arg("call_id"), nb::arg("data"))
        .def("fail_call", &NativeServeEngineGrpcServer::failCall, nb::arg("call_id"), nb::arg("grpc_code"),
            nb::arg("message"))
        .def("send_server_stream", &NativeServeEngineGrpcServer::sendServerStream, nb::arg("call_id"), nb::arg("data"))
        .def("finish_server_stream", &NativeServeEngineGrpcServer::finishServerStream, nb::arg("call_id"),
            nb::arg("grpc_code") = 0, nb::arg("message") = std::string())
        .def("stop", &NativeServeEngineGrpcServer::stop, nb::arg("grace_seconds") = 5.0,
            nb::call_guard<nb::gil_scoped_release>());
}

} // namespace tensorrt_llm::nanobind::serve_engine_service

#ifdef TRTLLM_SERVE_ENGINE_NATIVE_STANDALONE_MODULE
NB_MODULE(_serve_engine_native, m)
{
    m.doc() = "Standalone nanobind C++ gRPC Callback server for trtllm.serve_engine.v1 (v1.1)";
    tensorrt_llm::nanobind::serve_engine_service::initBindings(m);
}
#endif
