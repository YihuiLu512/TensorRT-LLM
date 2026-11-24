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

#include "adapterHarness.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <future>
#include <sstream>
#include <stdexcept>
#include <time.h>

namespace oeh::conformance
{

namespace
{

constexpr std::size_t kMaxViolations = 200;

std::string_view view(oeh_bytes b)
{
    return b.len == 0 || b.data == nullptr ? std::string_view()
                                           : std::string_view(reinterpret_cast<char const*>(b.data), b.len);
}

void putVarint(std::string& out, std::uint64_t v)
{
    while (v >= 0x80)
    {
        out.push_back(static_cast<char>((v & 0x7f) | 0x80));
        v >>= 7;
    }
    out.push_back(static_cast<char>(v));
}

void putLen(std::string& out, std::uint32_t field, std::string const& payload)
{
    putVarint(out, (static_cast<std::uint64_t>(field) << 3) | 2);
    putVarint(out, payload.size());
    out += payload;
}

} // namespace

SuiteParams& params()
{
    static SuiteParams p;
    return p;
}

// ---------- Fixtures ----------

namespace
{

std::map<std::string, FixtureFactory>& fixtureRegistry()
{
    static std::map<std::string, FixtureFactory> r;
    return r;
}

std::unique_ptr<SessionFixture>& fixtureSlot()
{
    static std::unique_ptr<SessionFixture> f;
    return f;
}

thread_local int tHostThreadDepth = 0;

} // namespace

bool registerFixture(std::string const& name, FixtureFactory factory)
{
    fixtureRegistry()[name] = std::move(factory);
    return true;
}

std::unique_ptr<SessionFixture> makeFixture(std::string const& name, std::string const& config)
{
    auto const it = fixtureRegistry().find(name);
    if (it == fixtureRegistry().end())
    {
        std::string known;
        for (auto const& [n, f] : fixtureRegistry())
        {
            known += (known.empty() ? "" : ", ") + n;
        }
        throw std::runtime_error(
            "unknown fixture '" + name + "' (this build has: " + (known.empty() ? "none" : known) + ")");
    }
    return it->second(config);
}

SessionFixture* activeFixture()
{
    return fixtureSlot().get();
}

void setActiveFixture(std::unique_ptr<SessionFixture> fixture)
{
    fixtureSlot() = std::move(fixture);
}

HostThreadScope::HostThreadScope()
{
    ++tHostThreadDepth;
}

HostThreadScope::~HostThreadScope()
{
    --tHostThreadDepth;
}

bool HostThreadScope::active() noexcept
{
    return tHostThreadDepth > 0;
}

void runWithDeadline(char const* what, int ms, std::function<void()> const& fn)
{
    auto done = std::make_shared<std::promise<void>>();
    auto future = done->get_future();
    std::thread t(
        [fn, done]
        {
            fn();
            done->set_value();
        });
    if (future.wait_for(std::chrono::milliseconds(ms)) != std::future_status::ready)
    {
        std::fprintf(stderr, "[ DEADLOCK ] %s did not return within %d ms: the process is wedged, exiting\n", what, ms);
        std::fflush(stderr);
        std::_Exit(3);
    }
    t.join();
}

std::string makeRequest(std::uint32_t maxTokens, std::uint32_t promptLen)
{
    auto const n = promptLen == 0 ? params().promptLen : promptLen;
    // GenerateRequest.token_ids (4) = TokenIds { ids (1), packed }; GenerateRequest.stopping (6) = StoppingOptions {
    // max_tokens (1) }.
    std::string ids;
    for (std::uint32_t i = 0; i < n; ++i)
    {
        putVarint(ids, 1000 + i);
    }
    std::string tokenIds;
    putLen(tokenIds, 1, ids);
    std::string stopping;
    putVarint(stopping, (1u << 3) | 0);
    putVarint(stopping, maxTokens);
    std::string out;
    putLen(out, 4, tokenIds);
    putLen(out, 6, stopping);
    out += params().requestExtra;
    return out;
}

std::string encodeMetadata(std::vector<std::pair<std::string, std::string>> const& pairs)
{
    std::string out;
    auto put = [&out](std::string const& s)
    {
        auto const n = static_cast<std::uint32_t>(s.size());
        char le[4] = {static_cast<char>(n & 0xff), static_cast<char>((n >> 8) & 0xff),
            static_cast<char>((n >> 16) & 0xff), static_cast<char>((n >> 24) & 0xff)};
        out.append(le, 4);
        out += s;
    };
    for (auto const& [k, v] : pairs)
    {
        put(k);
        put(v);
    }
    return out;
}

Library& library()
{
    static Library lib = []
    {
        Library l;
        if (params().adapterPath.empty())
        {
            l.error = "no adapter (--adapter PATH)";
            return l;
        }
        l.handle = dlopen(params().adapterPath.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (l.handle == nullptr)
        {
            l.error = std::string("dlopen: ") + dlerror();
            return l;
        }
        l.create = reinterpret_cast<oeh_adapter_create_fn>(dlsym(l.handle, OEH_ADAPTER_CREATE_SYMBOL));
        if (l.create == nullptr)
        {
            l.error = "the adapter does not export " OEH_ADAPTER_CREATE_SYMBOL;
        }
        return l;
    }();
    return lib;
}

void Violations::add(std::string what)
{
    std::lock_guard<std::mutex> lock(mMutex);
    if (mList.size() < kMaxViolations)
    {
        mList.push_back(std::move(what));
    }
    else
    {
        ++mDropped;
    }
}

std::vector<std::string> Violations::list() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mList;
}

std::size_t Violations::size() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mList.size() + mDropped;
}

std::string Violations::summary(std::size_t max) const
{
    std::lock_guard<std::mutex> lock(mMutex);
    std::ostringstream os;
    for (std::size_t i = 0; i < mList.size() && i < max; ++i)
    {
        os << "\n  - " << mList[i];
    }
    if (mList.size() + mDropped > max)
    {
        os << "\n  ... " << (mList.size() + mDropped - max) << " more";
    }
    return os.str();
}

// ---------- MockHost ----------

namespace
{

MockHost* hostOf(void* ctx)
{
    return static_cast<MockHost*>(ctx);
}

template <typename T>
void poisonIfBeyond(oeh_host& h, std::uint32_t structSize, T oeh_host::*field, T poison)
{
    auto const end = reinterpret_cast<std::uintptr_t>(&(h.*field)) - reinterpret_cast<std::uintptr_t>(&h) + sizeof(T);
    if (end > structSize)
    {
        h.*field = poison;
    }
}

} // namespace

MockHost::MockHost(std::uint32_t structSize)
{
    auto& h = mBuf.host;
    h.struct_size = structSize;
    h.ctx = this;
    h.log = &MockHost::cLog;
    h.register_thread = &MockHost::cRegister;
    h.inject_point = &MockHost::cInject;
    h.now_ns = &MockHost::cNow;
    h.call_unary = &MockHost::cCallUnary;
    h.cancel_call = &MockHost::cCancelCall;
    poisonIfBeyond<decltype(h.log)>(h, structSize, &oeh_host::log,
        [](void* ctx, int, oeh_bytes, oeh_bytes) { hostOf(ctx)->violations.add("log beyond the host's struct_size"); });
    poisonIfBeyond<decltype(h.register_thread)>(h, structSize, &oeh_host::register_thread,
        [](void* ctx, char const*) { hostOf(ctx)->violations.add("register_thread beyond the host's struct_size"); });
    poisonIfBeyond<decltype(h.inject_point)>(h, structSize, &oeh_host::inject_point,
        [](void* ctx, int) { hostOf(ctx)->violations.add("inject_point beyond the host's struct_size"); });
    poisonIfBeyond<decltype(h.now_ns)>(h, structSize, &oeh_host::now_ns,
        [](void* ctx) -> std::int64_t
        {
            hostOf(ctx)->violations.add("now_ns beyond the host's struct_size");
            return 0;
        });
    poisonIfBeyond<decltype(h.call_unary)>(h, structSize, &oeh_host::call_unary,
        [](void* ctx, char const*, char const*, oeh_bytes, std::int64_t, oeh_call_done done,
            void* doneCtx) -> std::uint64_t
        {
            hostOf(ctx)->violations.add("call_unary beyond the host's struct_size");
            done(doneCtx, 12, oeh_bytes{}, oeh_bytes{});
            return 1;
        });
    poisonIfBeyond<decltype(h.cancel_call)>(h, structSize, &oeh_host::cancel_call,
        [](void* ctx, std::uint64_t) { hostOf(ctx)->violations.add("cancel_call beyond the host's struct_size"); });
}

void MockHost::cLog(void* ctx, int level, oeh_bytes event, oeh_bytes fields)
{
    auto* h = hostOf(ctx);
    h->mLogCount.fetch_add(1);
    if (level < OEH_LOG_ERROR || level > OEH_LOG_DEBUG)
    {
        h->violations.add("log level " + std::to_string(level) + " is not an OEH_LOG_* level");
    }
    // fields: repeated (u32 LE length, bytes) pairs; a malformed encoding is a violation.
    std::size_t pos = 0;
    std::size_t parts = 0;
    while (pos < fields.len)
    {
        if (fields.len - pos < 4)
        {
            h->violations.add("log fields: truncated length");
            break;
        }
        std::uint32_t n = 0;
        std::memcpy(&n, fields.data + pos, 4); // little-endian hosts only (x86_64, aarch64)
        pos += 4;
        if (fields.len - pos < n)
        {
            h->violations.add("log fields: length beyond the bytes");
            break;
        }
        pos += n;
        ++parts;
    }
    if (parts % 2 != 0)
    {
        h->violations.add("log fields: a key without a value");
    }
    std::lock_guard<std::mutex> lock(h->mMutex);
    if (h->mLog.size() < 1000)
    {
        h->mLog.emplace_back(view(event));
    }
}

void MockHost::cRegister(void* ctx, char const* name)
{
    auto* h = hostOf(ctx);
    if (name == nullptr)
    {
        h->violations.add("register_thread with a null name");
        return;
    }
    std::lock_guard<std::mutex> lock(h->mMutex);
    h->mThreads[std::this_thread::get_id()] = name;
}

void MockHost::cInject(void* ctx, int site)
{
    auto* h = hostOf(ctx);
    if (site < 0 || site >= 8)
    {
        h->violations.add("inject_point site " + std::to_string(site) + " out of range");
        return;
    }
    h->mInject[site].fetch_add(1, std::memory_order_relaxed);
}

std::int64_t MockHost::cNow(void*)
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<std::int64_t>(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

std::uint64_t MockHost::cCallUnary(void* ctx, char const* target, char const* method, oeh_bytes request, std::int64_t,
    oeh_call_done done, void* doneCtx)
{
    auto* h = hostOf(ctx);
    h->unaryCalls.fetch_add(1);
    if (target == nullptr || method == nullptr || done == nullptr)
    {
        h->violations.add("call_unary with a null target, method or done");
        return h->mNextCall.fetch_add(1);
    }
    if (h->fixture != nullptr && h->fixture->callUnary(target, method, view(request), done, doneCtx))
    {
        return h->mNextCall.fetch_add(1);
    }
    // No engine-side service exists in the suite: every call fails as an unreachable target would.
    static char const kText[] = "conformance host: no such service";
    done(doneCtx, 14, oeh_bytes{}, oeh_bytes{reinterpret_cast<std::uint8_t const*>(kText), sizeof(kText) - 1});
    return h->mNextCall.fetch_add(1);
}

void MockHost::cCancelCall(void*, std::uint64_t) {}

bool MockHost::isRegistered(std::thread::id id) const
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mThreads.count(id) != 0;
}

std::vector<std::string> MockHost::threadNames() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    std::vector<std::string> out;
    for (auto const& [id, name] : mThreads)
    {
        out.push_back(name);
    }
    return out;
}

std::uint64_t MockHost::injectCount(int site) const
{
    return site >= 0 && site < 8 ? mInject[site].load() : 0;
}

std::uint64_t MockHost::logCount() const
{
    return mLogCount.load();
}

std::vector<std::string> MockHost::logEvents() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mLog;
}

// ---------- RecordingSink ----------

namespace
{

RecordingSink* sinkOf(void* ctx)
{
    return static_cast<RecordingSink*>(ctx);
}

template <typename T>
void poisonSinkIfBeyond(oeh_sink& s, std::uint32_t structSize, T oeh_sink::*field, T poison)
{
    auto const end = reinterpret_cast<std::uintptr_t>(&(s.*field)) - reinterpret_cast<std::uintptr_t>(&s) + sizeof(T);
    if (end > structSize)
    {
        s.*field = poison;
    }
}

constexpr std::size_t kBatchCoreEnd = offsetof(oeh_event_batch, event_flags);

template <typename T>
bool batchHas(oeh_event_batch const& b, T const* oeh_event_batch::*field)
{
    auto const end
        = reinterpret_cast<std::uintptr_t>(&(b.*field)) - reinterpret_cast<std::uintptr_t>(&b) + sizeof(T const*);
    return b.struct_size >= end && b.*field != nullptr;
}

} // namespace

RecordingSink::RecordingSink(MockHost const* host, std::uint32_t structSize)
    : mHost(host)
{
    auto& s = mBuf.sink;
    s.struct_size = structSize;
    s.ctx = this;
    s.on_events = &RecordingSink::cEvents;
    s.on_engine_dead = &RecordingSink::cDead;
    s.on_health = &RecordingSink::cHealth;
    s.on_gone = &RecordingSink::cGone;
    poisonSinkIfBeyond<decltype(s.on_engine_dead)>(s, structSize, &oeh_sink::on_engine_dead,
        [](void* ctx, oeh_bytes) { sinkOf(ctx)->violations.add("on_engine_dead beyond the sink's struct_size"); });
    poisonSinkIfBeyond<decltype(s.on_health)>(s, structSize, &oeh_sink::on_health,
        [](void* ctx, int) { sinkOf(ctx)->violations.add("on_health beyond the sink's struct_size"); });
    poisonSinkIfBeyond<decltype(s.on_gone)>(s, structSize, &oeh_sink::on_gone,
        [](void* ctx, oeh_bytes, oeh_bytes, int)
        { sinkOf(ctx)->violations.add("on_gone beyond the sink's struct_size"); });
}

void RecordingSink::expect(std::uint64_t handle)
{
    std::lock_guard<std::mutex> lock(mMutex);
    mStreams[handle].expected = true;
}

void RecordingSink::markStopped()
{
    mStopped.store(true);
}

void RecordingSink::checkThread(char const* where)
{
    if (mStopped.load())
    {
        afterStop.fetch_add(1);
        violations.add(std::string(where) + " after stop() returned");
    }
    // A host thread calling into the adapter (start(), a call_unary completion) may carry a callback; any other
    // thread must be one the adapter named with register_thread.
    if (mHost != nullptr && !HostThreadScope::active() && !mHost->isRegistered(std::this_thread::get_id()))
    {
        if (unregisteredThreadCalls.fetch_add(1) == 0)
        {
            violations.add(std::string(where) + " from a thread the adapter did not register (A-7)");
        }
    }
}

void RecordingSink::cEvents(void* ctx, oeh_event_batch const* batch)
{
    sinkOf(ctx)->onEvents(batch);
}

void RecordingSink::cDead(void* ctx, oeh_bytes reason)
{
    auto* s = sinkOf(ctx);
    // Any thread (e.g. a call_unary completion on a host thread), so only the stop rule applies.
    if (s->mStopped.load())
    {
        s->afterStop.fetch_add(1);
        s->violations.add("on_engine_dead after stop() returned");
    }
    if (s->deadCalls.fetch_add(1) != 0)
    {
        s->violations.add("on_engine_dead called more than once (B-10)");
    }
    if (reason.len != 0 && reason.data == nullptr)
    {
        s->violations.add("on_engine_dead: reason with length and no data");
    }
    {
        std::lock_guard<std::mutex> lock(s->mMutex);
        s->mDead = true;
    }
    s->mCv.notify_all();
}

void RecordingSink::cHealth(void* ctx, int serving)
{
    auto* s = sinkOf(ctx);
    s->healthCalls.fetch_add(1);
    if (serving != 0 && serving != 1)
    {
        s->violations.add("on_health(" + std::to_string(serving) + "): expected 0 or 1");
    }
    if (s->mStopped.load())
    {
        s->afterStop.fetch_add(1);
        s->violations.add("on_health after stop() returned");
    }
}

void RecordingSink::cGone(void* ctx, oeh_bytes, oeh_bytes, int)
{
    auto* s = sinkOf(ctx);
    if (s->goneCalls.fetch_add(1) != 0)
    {
        s->violations.add("on_gone called more than once");
    }
    if (s->mStopped.load())
    {
        s->afterStop.fetch_add(1);
        s->violations.add("on_gone after stop() returned");
    }
}

void RecordingSink::forget(std::uint64_t handle)
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto& r = mStreams[handle];
    if (r.events != 0)
    {
        violations.add("handle " + std::to_string(handle) + " got events although its submit failed");
    }
    r.expected = false;
}

void RecordingSink::onEvents(oeh_event_batch const* b)
{
    checkThread("on_events");
    batches.fetch_add(1);
    if (b == nullptr)
    {
        violations.add("on_events with a null batch");
        return;
    }
    if (b->struct_size < kBatchCoreEnd)
    {
        violations.add("batch struct_size " + std::to_string(b->struct_size) + " below the v1 columns");
        return;
    }
    auto const n = b->n_events;
    if (n > 0
        && (b->handle == nullptr || b->token_off == nullptr || b->token_cnt == nullptr || b->finish == nullptr
            || b->stop_kind == nullptr || b->stop_token == nullptr))
    {
        violations.add("batch with events but a null per-event column");
        return;
    }
    if ((b->n_tokens > 0 && b->tokens == nullptr)
        || (b->n_errors > 0
            && (b->err_event == nullptr || b->err_code == nullptr || b->err_flags == nullptr
                || b->err_message == nullptr)))
    {
        violations.add("batch with tokens or errors but a null column");
        return;
    }
    bool const hasFlags = batchHas(*b, &oeh_event_batch::event_flags);
    bool const hasCompletion = batchHas(*b, &oeh_event_batch::completion_tokens);
    if (b->struct_size >= offsetof(oeh_event_batch, n_dropped) + sizeof(b->n_dropped))
    {
        dropped.fetch_add(b->n_dropped);
    }
    std::vector<int> errOf(n, -1);
    for (std::uint32_t e = 0; e < b->n_errors; ++e)
    {
        auto const ev = b->err_event[e];
        if (ev >= n)
        {
            violations.add("error entry " + std::to_string(e) + " points past the events");
        }
        else if (b->finish[ev] != OEH_FINISH_ERROR)
        {
            violations.add("error entry for an event whose finish is not ERROR");
        }
        else if (errOf[ev] >= 0)
        {
            violations.add("two error entries for one event");
        }
        else
        {
            errOf[ev] = static_cast<int>(e);
        }
        if (b->err_message[e].len != 0 && b->err_message[e].data == nullptr)
        {
            violations.add("error message with length and no data");
        }
    }

    struct Hook
    {
        std::uint64_t handle;
        std::uint8_t finish;
        std::uint32_t tokens;
        bool terminal;
    };

    std::vector<Hook> hooks;
    std::vector<std::uint64_t> marked;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (mDead && n > 0)
        {
            eventsAfterDead.fetch_add(n);
            violations.add("on_events after on_engine_dead (B-10)");
        }
        for (std::uint32_t i = 0; i < n; ++i)
        {
            auto& r = mStreams[b->handle[i]];
            if (!r.delivering)
            {
                r.delivering = true;
                marked.push_back(b->handle[i]);
            }
            else if (std::find(marked.begin(), marked.end(), b->handle[i]) == marked.end())
            {
                concurrentDelivery.fetch_add(1);
                violations.add("handle " + std::to_string(b->handle[i]) + " delivered by two threads at once (B-2)");
            }
        }
        for (std::uint32_t i = 0; i < n; ++i)
        {
            auto const h = b->handle[i];
            auto& r = mStreams[h];
            events.fetch_add(1);
            if (!r.expected)
            {
                if (unknownHandleEvents.fetch_add(1) < 3)
                {
                    violations.add("event for handle " + std::to_string(h) + " that was not submitted");
                }
            }
            auto const off = static_cast<std::uint64_t>(b->token_off[i]);
            auto const cnt = static_cast<std::uint64_t>(b->token_cnt[i]);
            if (cnt > 0 && off + cnt > b->n_tokens)
            {
                violations.add("event tokens beyond n_tokens");
                continue;
            }
            auto const finish = b->finish[i];
            if (finish > OEH_FINISH_ERROR)
            {
                violations.add("finish " + std::to_string(finish) + " is not defined in v1");
            }
            if (finish == OEH_FINISH_STOP && b->stop_kind[i] > OEH_STOP_TOKEN)
            {
                violations.add("stop_kind " + std::to_string(b->stop_kind[i]) + " is not defined");
            }
            if (finish == OEH_FINISH_ERROR && errOf[i] < 0)
            {
                violations.add("ERROR event without an error entry");
            }
            bool const terminal = finish == OEH_FINISH_ERROR
                || (hasFlags ? (b->event_flags[i] & OEH_EVENT_TERMINAL) != 0 : finish != OEH_FINISH_NONE);
            if (r.terminals > 0)
            {
                ++r.afterTerminal;
                if (eventsAfterTerminal.fetch_add(1) < 3)
                {
                    violations.add("event for handle " + std::to_string(h) + " after its terminal event (B-3)");
                }
            }
            ++r.events;
            if (cnt > 0)
            {
                r.tokens.insert(r.tokens.end(), b->tokens + off, b->tokens + off + cnt);
            }
            if (finish != OEH_FINISH_NONE && r.firstFinish == OEH_FINISH_NONE)
            {
                r.firstFinish = finish;
            }
            if (hasCompletion)
            {
                if (b->completion_tokens[i] < r.lastCompletion)
                {
                    violations.add("completion_tokens went down for handle " + std::to_string(h));
                }
                r.lastCompletion = b->completion_tokens[i];
            }
            if (b->cached_tokens != nullptr)
            {
                r.cachedTokens = b->cached_tokens[i];
            }
            if (finish == OEH_FINISH_ERROR && errOf[i] >= 0)
            {
                r.errCode = b->err_code[errOf[i]];
                r.errMessage = std::string(view(b->err_message[errOf[i]]));
            }
            if (terminal)
            {
                ++r.terminals;
                r.finish = finish;
            }
            hooks.push_back(Hook{h, finish, static_cast<std::uint32_t>(cnt), terminal});
        }
    }
    if (onEventHook)
    {
        for (auto const& k : hooks)
        {
            onEventHook(k.handle, k.finish, k.tokens, k.terminal);
        }
    }
    if (auto const ms = blockNextMs.exchange(0); ms > 0)
    {
        blocking.store(true);
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        blocking.store(false);
    }
    {
        std::lock_guard<std::mutex> lock(mMutex);
        for (auto const h : marked)
        {
            mStreams[h].delivering = false;
        }
    }
    mCv.notify_all();
}

bool RecordingSink::waitTerminal(std::vector<std::uint64_t> const& handles, int timeoutMs)
{
    std::unique_lock<std::mutex> lock(mMutex);
    return mCv.wait_for(lock, std::chrono::milliseconds(timeoutMs),
        [&]
        {
            if (mDead)
            {
                return true;
            }
            for (auto const h : handles)
            {
                auto const it = mStreams.find(h);
                if (it == mStreams.end() || it->second.terminals == 0)
                {
                    return false;
                }
            }
            return true;
        });
}

bool RecordingSink::waitEvents(std::uint64_t handle, std::uint32_t n, int timeoutMs)
{
    std::unique_lock<std::mutex> lock(mMutex);
    return mCv.wait_for(lock, std::chrono::milliseconds(timeoutMs),
        [&]
        {
            auto const it = mStreams.find(handle);
            return mDead || (it != mStreams.end() && (it->second.events >= n || it->second.terminals > 0));
        });
}

bool RecordingSink::waitDead(int timeoutMs)
{
    std::unique_lock<std::mutex> lock(mMutex);
    return mCv.wait_for(lock, std::chrono::milliseconds(timeoutMs), [&] { return mDead; });
}

std::optional<StreamRecord> RecordingSink::record(std::uint64_t handle) const
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto const it = mStreams.find(handle);
    if (it == mStreams.end())
    {
        return std::nullopt;
    }
    return it->second;
}

std::map<std::uint64_t, StreamRecord> RecordingSink::records() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    return std::map<std::uint64_t, StreamRecord>(mStreams.begin(), mStreams.end());
}

// ---------- Session ----------

Session::Session()
    : Session(Options{})
{
}

Session::Session(Options options)
    : host(options.hostStructSize)
    , sink(&host, options.sinkStructSize)
    , mOptions(std::move(options))
    , mNextHandle(mOptions.firstHandle)
{
    if (mOptions.config.empty())
    {
        mOptions.config = params().adapterConfig;
    }
    if (auto* f = activeFixture())
    {
        FixtureOptions fixtureOptions;
        fixtureOptions.engineDeath = mOptions.engineDeath;
        mFixture = f->open(fixtureOptions);
        host.fixture = mFixture.get();
    }
}

Session::~Session()
{
    if (mStarted)
    {
        shutdown();
    }
    else if (mAdapter != nullptr && !mDone)
    {
        destroyOnly();
    }
    if (mFixture)
    {
        auto const line = mFixture->summary();
        if (!line.empty())
        {
            std::printf("[ FIXTURE  ] %s\n", line.c_str());
        }
        host.fixture = nullptr;
        mFixture.reset();
    }
}

bool Session::create(std::string& error)
{
    auto& lib = library();
    if (lib.create == nullptr)
    {
        error = lib.error;
        return false;
    }
    oeh_bytes err{};
    auto const cfg = mOptions.config;
    mAdapter = lib.create(
        OEH_ABI_MAJOR, oeh_bytes{reinterpret_cast<std::uint8_t const*>(cfg.data()), cfg.size()}, host.table(), &err);
    if (mAdapter == nullptr)
    {
        error = "oeh_adapter_create returned NULL: " + std::string(view(err));
        return false;
    }
    if (mAdapter->struct_size < sizeof(oeh_adapter) || mAdapter->abi_major != OEH_ABI_MAJOR)
    {
        error = "adapter table: struct_size " + std::to_string(mAdapter->struct_size) + ", abi_major "
            + std::to_string(mAdapter->abi_major);
        return false;
    }
    return true;
}

int Session::start(std::string& error)
{
    int rc = 0;
    std::string startError;
    if (mFixture)
    {
        mFixture->beforeStart();
    }
    runWithDeadline("start", params().terminalTimeoutMs,
        [&]
        {
            HostThreadScope scope; // the core's thread inside start()
            oeh_bytes err{};
            rc = mAdapter->start(mAdapter->self, sink.table(), &err);
            // K-6: the error text is valid until the next call on this thread; this thread ends here.
            startError = std::string(view(err));
        });
    if (rc != 0)
    {
        error = "start returned " + std::to_string(rc) + ": " + startError;
        return rc;
    }
    mStarted = true;
    if (mAdapter->on_serving != nullptr)
    {
        oeh_bytes err2{};
        HostThreadScope scope;
        rc = mAdapter->on_serving(mAdapter->self, 50051, &err2);
        if (rc != 0)
        {
            error = "on_serving returned " + std::to_string(rc) + ": " + std::string(view(err2));
        }
    }
    return rc;
}

void Session::open()
{
    std::string error;
    ASSERT_TRUE(create(error)) << error;
    ASSERT_EQ(start(error), 0) << error;
}

std::uint64_t Session::nextHandle() noexcept
{
    return mNextHandle.fetch_add(1);
}

Session::Outcome Session::generate(std::string const& request, std::string const& metadata)
{
    Outcome o;
    o.handle = nextHandle();
    void* prepared = nullptr;
    oeh_bytes err{};
    o.prepareCode = mAdapter->prepare(mAdapter->self, o.handle,
        oeh_bytes{reinterpret_cast<std::uint8_t const*>(request.data()), request.size()},
        oeh_bytes{reinterpret_cast<std::uint8_t const*>(metadata.data()), metadata.size()}, &o.promptTokens, &prepared,
        &err);
    if (o.prepareCode != 0)
    {
        o.error = std::string(view(err)); // K-6: read before the next call on this thread
        return o;
    }
    sink.expect(o.handle);
    o.submitCode = mAdapter->submit(mAdapter->self, o.handle, prepared);
    if (o.submitCode != 0)
    {
        sink.forget(o.handle);
    }
    return o;
}

int Session::cancel(std::uint64_t handle)
{
    if (mAdapter == nullptr)
    {
        return -1; // after shutdown
    }
    return mAdapter->cancel(mAdapter->self, handle);
}

void Session::shutdown()
{
    if (mDone || mAdapter == nullptr)
    {
        return;
    }
    mDone = true;
    runWithDeadline("quiesce + stop", params().terminalTimeoutMs,
        [&]
        {
            if (mAdapter->quiesce != nullptr)
            {
                mAdapter->quiesce(mAdapter->self);
            }
            mAdapter->stop(mAdapter->self);
        });
    sink.markStopped();
    mAdapter->destroy(mAdapter->self);
    mAdapter = nullptr;
}

void Session::destroyOnly()
{
    if (mDone || mAdapter == nullptr)
    {
        return;
    }
    mDone = true;
    mAdapter->destroy(mAdapter->self);
    mAdapter = nullptr;
}

} // namespace oeh::conformance
