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

//! C++ layer over the C ABI of oehost_adapter.h (header only, C++17, no other dependency). It adds nothing to the
//! ABI: byte views, the length-prefixed pair encoding (metadata, log fields), an event batch builder, a host wrapper
//! and a base class whose virtual functions are exported as an oeh_adapter table with exception guards.

#include "oehost_adapter.h"

#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace oeh
{

[[nodiscard]] inline oeh_bytes bytesOf(std::string_view s) noexcept
{
    return oeh_bytes{reinterpret_cast<std::uint8_t const*>(s.data()), s.size()};
}

[[nodiscard]] inline std::string_view viewOf(oeh_bytes b) noexcept
{
    return b.len == 0 ? std::string_view() : std::string_view(reinterpret_cast<char const*>(b.data), b.len);
}

using Pairs = std::vector<std::pair<std::string, std::string>>;

//! Appends (u32 LE key length, key, u32 LE value length, value).
inline void appendPair(std::string& out, std::string_view key, std::string_view value)
{
    auto put = [&out](std::string_view s)
    {
        auto const n = static_cast<std::uint32_t>(s.size());
        char le[4] = {static_cast<char>(n & 0xff), static_cast<char>((n >> 8) & 0xff),
            static_cast<char>((n >> 16) & 0xff), static_cast<char>((n >> 24) & 0xff)};
        out.append(le, 4);
        out.append(s.data(), s.size());
    };
    put(key);
    put(value);
}

[[nodiscard]] inline std::string encodePairs(Pairs const& pairs)
{
    std::string out;
    for (auto const& [k, v] : pairs)
    {
        appendPair(out, k, v);
    }
    return out;
}

//! Decodes the pair encoding; nullopt when the bytes are malformed.
[[nodiscard]] inline std::optional<Pairs> decodePairs(oeh_bytes bytes)
{
    Pairs out;
    std::size_t pos = 0;
    auto take = [&](std::string& s) -> bool
    {
        if (bytes.len - pos < 4)
        {
            return false;
        }
        std::uint32_t const n = static_cast<std::uint32_t>(bytes.data[pos])
            | (static_cast<std::uint32_t>(bytes.data[pos + 1]) << 8)
            | (static_cast<std::uint32_t>(bytes.data[pos + 2]) << 16)
            | (static_cast<std::uint32_t>(bytes.data[pos + 3]) << 24);
        pos += 4;
        if (bytes.len - pos < n)
        {
            return false;
        }
        s.assign(reinterpret_cast<char const*>(bytes.data) + pos, n);
        pos += n;
        return true;
    };
    while (pos < bytes.len)
    {
        std::pair<std::string, std::string> kv;
        if (!take(kv.first) || !take(kv.second))
        {
            return std::nullopt;
        }
        out.push_back(std::move(kv));
    }
    return out;
}

//! Builds one oeh_event_batch column by column. view() points into the builder: keep it alive (and unchanged) for
//! the on_events call; clear() reuses the storage for the next frame.
class EventBatchBuilder
{
public:
    struct Event
    {
        std::uint64_t handle = 0;
        std::int32_t const* tokens = nullptr;
        std::uint32_t tokenCount = 0;
        std::uint8_t finish = OEH_FINISH_NONE;
        std::uint8_t stopKind = OEH_STOP_NONE;
        std::int64_t stopToken = -1;
        std::uint32_t cachedTokens = 0;
        std::uint8_t flags = 0;             //!< OEH_EVENT_*; used when withFlags() is on.
        std::uint32_t completionTokens = 0; //!< used when withCompletionTokens() is on.
    };

    //! Emits the event_flags column (terminal events marked explicitly).
    void withFlags(bool on = true) noexcept
    {
        mWithFlags = on;
    }

    //! Emits the completion_tokens column.
    void withCompletionTokens(bool on = true) noexcept
    {
        mWithCompletion = on;
    }

    //! Returns the index of the event.
    std::uint32_t add(Event const& e)
    {
        auto const index = static_cast<std::uint32_t>(mHandle.size());
        mHandle.push_back(e.handle);
        mTokenOff.push_back(static_cast<std::uint32_t>(mTokens.size()));
        mTokenCnt.push_back(e.tokenCount);
        if (e.tokenCount > 0)
        {
            mTokens.insert(mTokens.end(), e.tokens, e.tokens + e.tokenCount);
        }
        mFinish.push_back(e.finish);
        mStopKind.push_back(e.stopKind);
        mStopToken.push_back(e.stopToken);
        mCached.push_back(e.cachedTokens);
        mFlags.push_back(e.flags);
        mCompletion.push_back(e.completionTokens);
        return index;
    }

    //! The error entry of event (whose finish must be OEH_FINISH_ERROR).
    void addError(std::uint32_t event, std::uint32_t code, std::uint8_t flags, std::string message)
    {
        mErrEvent.push_back(event);
        mErrCode.push_back(code);
        mErrFlags.push_back(flags);
        mErrText.push_back(std::move(message));
    }

    void addDropped(std::uint32_t n = 1) noexcept
    {
        mDropped += n;
    }

    [[nodiscard]] std::size_t size() const noexcept
    {
        return mHandle.size();
    }

    [[nodiscard]] oeh_event_batch const& view()
    {
        mErrMessage.clear();
        for (auto const& t : mErrText)
        {
            mErrMessage.push_back(bytesOf(t));
        }
        mBatch = oeh_event_batch{};
        mBatch.struct_size = sizeof(oeh_event_batch);
        mBatch.n_events = static_cast<std::uint32_t>(mHandle.size());
        mBatch.handle = mHandle.data();
        mBatch.token_off = mTokenOff.data();
        mBatch.token_cnt = mTokenCnt.data();
        mBatch.finish = mFinish.data();
        mBatch.stop_kind = mStopKind.data();
        mBatch.stop_token = mStopToken.data();
        mBatch.cached_tokens = mCached.data();
        mBatch.n_tokens = static_cast<std::uint32_t>(mTokens.size());
        mBatch.tokens = mTokens.data();
        mBatch.n_errors = static_cast<std::uint32_t>(mErrEvent.size());
        mBatch.err_event = mErrEvent.data();
        mBatch.err_code = mErrCode.data();
        mBatch.err_flags = mErrFlags.data();
        mBatch.err_message = mErrMessage.data();
        mBatch.event_flags = mWithFlags ? mFlags.data() : nullptr;
        mBatch.completion_tokens = mWithCompletion ? mCompletion.data() : nullptr;
        mBatch.n_dropped = mDropped;
        return mBatch;
    }

    void clear() noexcept
    {
        mHandle.clear();
        mTokenOff.clear();
        mTokenCnt.clear();
        mFinish.clear();
        mStopKind.clear();
        mStopToken.clear();
        mCached.clear();
        mFlags.clear();
        mCompletion.clear();
        mTokens.clear();
        mErrEvent.clear();
        mErrCode.clear();
        mErrFlags.clear();
        mErrText.clear();
        mErrMessage.clear();
        mDropped = 0;
    }

private:
    bool mWithFlags = false;
    bool mWithCompletion = false;
    std::vector<std::uint64_t> mHandle;
    std::vector<std::uint32_t> mTokenOff;
    std::vector<std::uint32_t> mTokenCnt;
    std::vector<std::uint8_t> mFinish;
    std::vector<std::uint8_t> mStopKind;
    std::vector<std::int64_t> mStopToken;
    std::vector<std::uint32_t> mCached;
    std::vector<std::uint8_t> mFlags;
    std::vector<std::uint32_t> mCompletion;
    std::vector<std::int32_t> mTokens;
    std::vector<std::uint32_t> mErrEvent;
    std::vector<std::uint32_t> mErrCode;
    std::vector<std::uint8_t> mErrFlags;
    std::vector<std::string> mErrText;
    std::vector<oeh_bytes> mErrMessage;
    std::uint32_t mDropped = 0;
    oeh_event_batch mBatch{};
};

//! The host services of oeh_host as C++ calls.
class Host
{
public:
    explicit Host(oeh_host const* host = nullptr) noexcept
        : mHost(host)
    {
    }

    [[nodiscard]] oeh_host const* get() const noexcept
    {
        return mHost;
    }

    void log(int level, std::string_view event, Pairs const& fields = {}) const
    {
        if (mHost != nullptr && mHost->log != nullptr)
        {
            auto const encoded = encodePairs(fields);
            mHost->log(mHost->ctx, level, bytesOf(event), bytesOf(encoded));
        }
    }

    void registerThread(char const* name) const
    {
        if (mHost != nullptr && mHost->register_thread != nullptr)
        {
            mHost->register_thread(mHost->ctx, name);
        }
    }

    void injectPoint(int site) const
    {
        if (mHost != nullptr && mHost->inject_point != nullptr)
        {
            mHost->inject_point(mHost->ctx, site);
        }
    }

    using CallDone = std::function<void(int status, std::string_view reply, std::string_view error)>;

    //! host->call_unary with a std::function completion. Returns the call id (0 when the host has no call_unary:
    //! done has then been called with UNIMPLEMENTED).
    std::uint64_t callUnary(char const* target, char const* method, std::string_view request,
        std::int64_t deadlineUnixNs, CallDone done) const
    {
        if (mHost == nullptr || mHost->struct_size < sizeof(oeh_host) || mHost->call_unary == nullptr)
        {
            done(12, {}, "the host has no call_unary");
            return 0;
        }
        auto* boxed = new CallDone(std::move(done));
        return mHost->call_unary(
            mHost->ctx, target, method, bytesOf(request), deadlineUnixNs,
            [](void* ctx, int status, oeh_bytes reply, oeh_bytes error)
            {
                std::unique_ptr<CallDone> fn(static_cast<CallDone*>(ctx));
                try
                {
                    (*fn)(status, viewOf(reply), viewOf(error));
                }
                catch (...)
                {
                }
            },
            boxed);
    }

    void cancelCall(std::uint64_t id) const
    {
        if (id != 0 && mHost != nullptr && mHost->cancel_call != nullptr)
        {
            mHost->cancel_call(mHost->ctx, id);
        }
    }

private:
    oeh_host const* mHost;
};

//! Base class of a C++ adapter: override the virtual functions, then hand table() to the host (from
//! oeh_adapter_create, or directly when the host and the adapter share a process). Every entry point catches
//! exceptions: start / on_serving / prepare report them as errors, the others log them through the host and return
//! the failure value. The object must outlive the host's use of the table (destroy() deletes it).
class Adapter
{
public:
    Adapter(char const* name, char const* version, oeh_host const* host)
        : mHost(host)
    {
        mTable.struct_size = sizeof(oeh_adapter);
        mTable.abi_major = OEH_ABI_MAJOR;
        mTable.abi_minor = OEH_ABI_MINOR;
        mTable.name = name;
        mTable.version = version;
        mTable.self = this;
        mTable.start = &Adapter::cStart;
        mTable.on_serving = &Adapter::cOnServing;
        mTable.prepare = &Adapter::cPrepare;
        mTable.submit = &Adapter::cSubmit;
        mTable.discard = &Adapter::cDiscard;
        mTable.cancel = &Adapter::cCancel;
        mTable.control = &Adapter::cControl;
        mTable.stats = &Adapter::cStats;
        mTable.release = &Adapter::cRelease;
        mTable.quiesce = &Adapter::cQuiesce;
        mTable.stop = &Adapter::cStop;
        mTable.destroy = &Adapter::cDestroy;
    }

    Adapter(Adapter const&) = delete;
    Adapter& operator=(Adapter const&) = delete;
    virtual ~Adapter() = default;

    [[nodiscard]] oeh_adapter const* table() const noexcept
    {
        return &mTable;
    }

    [[nodiscard]] Host const& host() const noexcept
    {
        return mHost;
    }

    //! Failure carrying a status code (gRPC code for prepare, exit status for start).
    struct Failure
    {
        int code = 0;
        std::string message;
    };

    struct Prepared
    {
        std::uint32_t promptTokens = 0;
        void* prepared = nullptr;
    };

    //! Returns the failure, or nullopt once the engine takes requests.
    virtual std::optional<Failure> start(oeh_sink const& sink) = 0;

    virtual std::optional<Failure> onServing(std::uint32_t /*port*/)
    {
        return std::nullopt;
    }

    //! Returns the prepared request or the failure (gRPC code and text for the client).
    virtual std::variant<Prepared, Failure> prepare(std::uint64_t handle, std::string_view request, oeh_bytes metadata)
        = 0;
    virtual int submit(std::uint64_t handle, void* prepared) = 0;
    virtual void discard(void* prepared) = 0;
    virtual int cancel(std::uint64_t handle) = 0;

    //! false: not handled by this adapter.
    virtual bool control(std::string_view /*method*/, std::string_view /*request*/, std::int64_t /*deadlineUnixNs*/,
        oeh_call_done /*done*/, void* /*doneCtx*/)
    {
        return false;
    }

    //! A JSON object of kind OEH_STATS_*; nullopt: none.
    virtual std::optional<std::string> stats(int /*kind*/)
    {
        return std::nullopt;
    }

    virtual void quiesce() {}

    virtual void stop() {}

private:
    static Adapter* self(void* p) noexcept
    {
        return static_cast<Adapter*>(p);
    }

    static std::string& errorText()
    {
        thread_local std::string text;
        return text;
    }

    static int report(Failure const& f, oeh_bytes* err)
    {
        errorText() = f.message;
        if (err != nullptr)
        {
            *err = bytesOf(errorText());
        }
        return f.code;
    }

    void logException(char const* where) const noexcept
    {
        try
        {
            std::string what = "unknown exception";
            try
            {
                throw;
            }
            catch (std::exception const& e)
            {
                what = e.what();
            }
            catch (...)
            {
            }
            mHost.log(OEH_LOG_ERROR, "adapter_exception", {{"where", where}, {"error", what}});
        }
        catch (...)
        {
        }
    }

    static int cStart(void* p, oeh_sink const* sink, oeh_bytes* err)
    {
        try
        {
            auto const f = self(p)->start(*sink);
            return f ? report(*f, err) : 0;
        }
        catch (std::exception const& e)
        {
            return report(Failure{4, e.what()}, err);
        }
        catch (...)
        {
            return report(Failure{4, "unknown exception in start"}, err);
        }
    }

    static int cOnServing(void* p, std::uint32_t port, oeh_bytes* err)
    {
        try
        {
            auto const f = self(p)->onServing(port);
            return f ? report(*f, err) : 0;
        }
        catch (std::exception const& e)
        {
            return report(Failure{4, e.what()}, err);
        }
        catch (...)
        {
            return report(Failure{4, "unknown exception in on_serving"}, err);
        }
    }

    static int cPrepare(void* p, std::uint64_t handle, oeh_bytes request, oeh_bytes metadata,
        std::uint32_t* promptTokens, void** prepared, oeh_bytes* err)
    {
        try
        {
            auto result = self(p)->prepare(handle, viewOf(request), metadata);
            if (auto const* f = std::get_if<Failure>(&result))
            {
                return report(*f, err);
            }
            auto const& ok = std::get<Prepared>(result);
            *promptTokens = ok.promptTokens;
            *prepared = ok.prepared;
            return 0;
        }
        catch (std::exception const& e)
        {
            return report(Failure{13, e.what()}, err); // INTERNAL
        }
        catch (...)
        {
            return report(Failure{13, "unknown exception in prepare"}, err);
        }
    }

    static int cSubmit(void* p, std::uint64_t handle, void* prepared)
    {
        try
        {
            return self(p)->submit(handle, prepared);
        }
        catch (...)
        {
            self(p)->logException("submit");
            return 13;
        }
    }

    static void cDiscard(void* p, void* prepared)
    {
        try
        {
            self(p)->discard(prepared);
        }
        catch (...)
        {
            self(p)->logException("discard");
        }
    }

    static int cCancel(void* p, std::uint64_t handle)
    {
        try
        {
            return self(p)->cancel(handle);
        }
        catch (...)
        {
            self(p)->logException("cancel");
            return 13;
        }
    }

    static int cControl(
        void* p, char const* method, oeh_bytes request, std::int64_t deadline, oeh_call_done done, void* doneCtx)
    {
        try
        {
            return self(p)->control(method, viewOf(request), deadline, done, doneCtx) ? 0 : 12;
        }
        catch (...)
        {
            self(p)->logException("control");
            return 12; // not handled: the host answers by itself
        }
    }

    static int cStats(void* p, int kind, oeh_bytes* json)
    {
        try
        {
            auto s = self(p)->stats(kind);
            if (!s)
            {
                return 1;
            }
            auto* owned = new std::string(std::move(*s));
            *json = bytesOf(*owned);
            std::lock_guard<std::mutex> lock(self(p)->mStatsMutex);
            self(p)->mStats.emplace_back(owned);
            return 0;
        }
        catch (...)
        {
            self(p)->logException("stats");
            return 1;
        }
    }

    static void cRelease(void* p, oeh_bytes bytes)
    {
        auto* a = self(p);
        std::lock_guard<std::mutex> lock(a->mStatsMutex);
        for (auto it = a->mStats.begin(); it != a->mStats.end(); ++it)
        {
            if (reinterpret_cast<std::uint8_t const*>((*it)->data()) == bytes.data)
            {
                a->mStats.erase(it);
                return;
            }
        }
    }

    static void cQuiesce(void* p)
    {
        try
        {
            self(p)->quiesce();
        }
        catch (...)
        {
            self(p)->logException("quiesce");
        }
    }

    static void cStop(void* p)
    {
        try
        {
            self(p)->stop();
        }
        catch (...)
        {
            self(p)->logException("stop");
        }
    }

    static void cDestroy(void* p)
    {
        delete self(p);
    }

    Host mHost;
    oeh_adapter mTable{};
    std::mutex mStatsMutex;
    std::vector<std::unique_ptr<std::string>> mStats;
};

} // namespace oeh
