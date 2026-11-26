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

//! Unit tests of the null adapter (W30): config parsing (the --sin-* flags as JSON keys), the GenerateRequest wire
//! reader, the S-IN step schedule and token encoding, cancellation, the stats and emitted files, the engine-death
//! fault, the adapter table in process and from the .so, and the exception guards of oehost_adapter.hpp.

#include "tensorrt_llm/openengine_host/adapters/null/nullAdapter.h"
#include "tensorrt_llm/openengine_host/adapters/null/nullEngine.h"
#include "tensorrt_llm/openengine_host/adapters/null/protoWire.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <pthread.h>
#include <thread>
#include <unistd.h>

namespace nl = tensorrt_llm::oehost::nulladapter;

namespace
{

// ---------- Config: the S-IN flags as JSON keys ----------

TEST(NullConfig, DefaultsMatchSinConfig)
{
    for (char const* text : {"", "{}", "  \n"})
    {
        auto const c = nl::parseNullConfig(text);
        EXPECT_EQ(c.stepNs, 2'000'000);
        EXPECT_EQ(c.threads, 1u);
        EXPECT_EQ(c.tokensPerItem, 1u);
        EXPECT_EQ(c.burnNsPerStep, 0);
        EXPECT_TRUE(c.cpus.empty());
        EXPECT_EQ(c.originNs, 0);
        EXPECT_TRUE(c.statsPath.empty());
        EXPECT_TRUE(c.emittedPath.empty());
        EXPECT_EQ(c.deadAfterItems, 0u);
    }
}

TEST(NullConfig, EveryKeyMapsToItsSinFlag)
{
    auto const c = nl::parseNullConfig(R"({"step_us": 2500, "threads": 4, "tpm": 8, "burn_us": 30,
        "cpus": [3, 5], "origin_ns": 123456789, "stats": "/tmp/s.jsonl", "emitted": "/tmp/e.json",
        "fault": {"dead_after_items": 9}})");
    EXPECT_EQ(c.stepNs, 2'500'000);     // --sin-step-us 2500
    EXPECT_EQ(c.threads, 4u);           // --sin-threads 4
    EXPECT_EQ(c.tokensPerItem, 8u);     // --sin-tpm 8
    EXPECT_EQ(c.burnNsPerStep, 30'000); // --sin-burn-us 30
    EXPECT_EQ(c.cpus, (std::vector<int>{3, 5}));
    EXPECT_EQ(c.originNs, 123456789);
    EXPECT_EQ(c.statsPath, "/tmp/s.jsonl");
    EXPECT_EQ(c.emittedPath, "/tmp/e.json");
    EXPECT_EQ(c.deadAfterItems, 9u);
    EXPECT_EQ(nl::parseNullConfig(R"({"cpus": "7,8,9"})").cpus, (std::vector<int>{7, 8, 9})); // --sin-cpus 7,8,9
}

TEST(NullConfig, IgnoresTheKeysTheHostAdds)
{
    // trtllm-openengine-host merges --adapter-config over these keys (main.cpp adapterConfig).
    auto const c = nl::parseNullConfig(R"({"parent_pid": 7, "log_level": "info", "inject": false, "segtime": false,
        "git_sha": "abc", "startup_fields": [["listen", "0.0.0.0:1"]], "template": "/t", "launcher_endpoint": "x:1",
        "step_us": 3000})");
    EXPECT_EQ(c.stepNs, 3'000'000);
    EXPECT_THROW((void) nl::parseNullConfig(R"({"step_us": 3000, "stepus": 1})"), std::invalid_argument);
}

TEST(NullConfig, RangesMatchTheSinFlags)
{
    EXPECT_EQ(nl::parseNullConfig(R"({"step_us": 10000000})").stepNs, 10'000'000'000LL);
    EXPECT_EQ(nl::parseNullConfig(R"({"threads": 64})").threads, 64u);
    EXPECT_EQ(nl::parseNullConfig(R"({"tpm": 1024})").tokensPerItem, 1024u);
    EXPECT_EQ(nl::parseNullConfig(R"({"burn_us": 1000000})").burnNsPerStep, 1'000'000'000LL);
    EXPECT_EQ(nl::parseNullConfig(R"({"cpus": [4095]})").cpus, (std::vector<int>{4095}));
    for (char const* bad : {R"({"step_us": 10000001})", R"({"step_us": 0})", R"({"threads": 65})", R"({"threads": 0})",
             R"({"tpm": 1025})", R"({"tpm": 0})", R"({"burn_us": 1000001})", R"({"cpus": [4096]})",
             R"({"cpus": "1,,2"})", R"({"cpus": "a"})", R"({"cpus": 3})", R"({"origin_ns": -1})", R"({"step_us": 2.5})",
             R"({"step_us": "2000"})", R"({"stats": 1})", R"({"sin_step_us": 1})", R"({"fault": {"x": 1}})",
             R"({"fault": 1})", R"([1])", R"({"a":)"})
    {
        EXPECT_THROW((void) nl::parseNullConfig(bad), std::invalid_argument) << bad;
    }
}

// ---------- GenerateRequest wire reader ----------

TEST(NullProtoWire, ReadsTokenIdsAndMaxTokens)
{
    for (bool packed : {true, false})
    {
        auto const r = nl::parseGenerateRequest(nl::encodeGenerateRequest({1, 2, 300000, 4}, 17, packed));
        ASSERT_TRUE(r.has_value());
        EXPECT_TRUE(r->hasTokenIds);
        EXPECT_EQ(r->tokenIds, 4u);
        EXPECT_TRUE(r->hasMaxTokens);
        EXPECT_EQ(r->maxTokens, 17u);
    }
    auto const none = nl::parseGenerateRequest(nl::encodeGenerateRequest({5}, std::nullopt));
    ASSERT_TRUE(none.has_value());
    EXPECT_FALSE(none->hasMaxTokens);
    auto const zero = nl::parseGenerateRequest(nl::encodeGenerateRequest({5}, 0));
    ASSERT_TRUE(zero.has_value());
    EXPECT_TRUE(zero->hasMaxTokens);
    EXPECT_EQ(zero->maxTokens, 0u);
    auto const empty = nl::parseGenerateRequest("");
    ASSERT_TRUE(empty.has_value());
    EXPECT_FALSE(empty->hasTokenIds);
}

TEST(NullProtoWire, FollowsProtobufMergeRules)
{
    auto const a = nl::encodeGenerateRequest({1, 2}, 5);
    auto const b = nl::encodeGenerateRequest({3, 4, 5}, 9);
    auto const merged = nl::parseGenerateRequest(a + b);     // concatenation = merge
    ASSERT_TRUE(merged.has_value());
    EXPECT_EQ(merged->tokenIds, 5u);                         // repeated fields of a merged message append
    EXPECT_EQ(merged->maxTokens, 9u);                        // the last scalar wins
    std::string const prompt = std::string("\x1a\x02hi", 4); // prompt = 3, "hi"
    auto const cleared = nl::parseGenerateRequest(a + prompt);
    ASSERT_TRUE(cleared.has_value());
    EXPECT_FALSE(cleared->hasTokenIds); // the other oneof member clears token_ids
    auto const again = nl::parseGenerateRequest(a + prompt + b);
    ASSERT_TRUE(again.has_value());
    EXPECT_TRUE(again->hasTokenIds);
    EXPECT_EQ(again->tokenIds, 3u); // token_ids starts over after prompt
}

TEST(NullProtoWire, SkipsUnknownFieldsAndRejectsMalformed)
{
    // request_id = 1 "x", sampling = 5 { temperature (fixed64) }, a fixed32 field 99, then the known fields.
    std::string unknown = std::string("\x0a\x01x", 3) + std::string("\x2a\x09\x09", 3) + std::string(8, '\0')
        + std::string("\x9d\x06", 2) + std::string(4, '\x01');
    auto const r = nl::parseGenerateRequest(unknown + nl::encodeGenerateRequest({1, 2, 3}, 4));
    ASSERT_TRUE(r.has_value());
    EXPECT_EQ(r->tokenIds, 3u);
    EXPECT_EQ(r->maxTokens, 4u);
    auto const good = nl::encodeGenerateRequest({1, 2, 3}, 4);
    auto const boundary = nl::encodeGenerateRequest({1, 2, 3}, std::nullopt).size(); // token_ids alone is valid
    for (std::size_t cut = 1; cut < good.size(); ++cut)
    {
        EXPECT_EQ(nl::parseGenerateRequest(good.substr(0, cut)).has_value(), cut == boundary) << "cut at " << cut;
    }
    for (std::string const& bad : {std::string("\x00", 1), std::string("\x22\x05\x01", 3), std::string("\x20\x01", 2),
             std::string("\x0b", 1), std::string(11, '\xff')})
    {
        EXPECT_FALSE(nl::parseGenerateRequest(bad).has_value());
    }
}

TEST(NullProtoWire, MatchesProtocEncodings)
{
    // OEH_W30_PROTOC_GOLDEN: manifest written by the build job (protoc --encode=openengine.v1.GenerateRequest over
    // text-format requests): [{"file": ..., "has_token_ids": .., "token_ids": .., "has_max_tokens": .., ...}].
    char const* manifest = std::getenv("OEH_W30_PROTOC_GOLDEN");
    if (manifest == nullptr || *manifest == '\0')
    {
        GTEST_SKIP() << "OEH_W30_PROTOC_GOLDEN not set";
    }
    std::ifstream in(manifest);
    ASSERT_TRUE(in) << manifest;
    auto const cases = nlohmann::json::parse(in);
    ASSERT_GT(cases.size(), 0u);
    auto const dir = std::filesystem::path(manifest).parent_path();
    for (auto const& c : cases)
    {
        std::ifstream bin(dir / c["file"].get<std::string>(), std::ios::binary);
        ASSERT_TRUE(bin) << c["file"];
        std::string const bytes((std::istreambuf_iterator<char>(bin)), std::istreambuf_iterator<char>());
        auto const r = nl::parseGenerateRequest(bytes);
        ASSERT_TRUE(r.has_value()) << c["file"];
        EXPECT_EQ(r->hasTokenIds, c["has_token_ids"].get<bool>()) << c["file"];
        EXPECT_EQ(r->tokenIds, c["token_ids"].get<std::uint32_t>()) << c["file"];
        EXPECT_EQ(r->hasMaxTokens, c["has_max_tokens"].get<bool>()) << c["file"];
        EXPECT_EQ(r->maxTokens, c["max_tokens"].get<std::uint32_t>()) << c["file"];
    }
    std::printf("[ PROTOC   ] %zu protoc-encoded requests checked\n", cases.size());
}

// ---------- Engine: schedule, tokens, sharding, cancel, files, fault ----------

struct Seen
{
    std::uint64_t handle;
    std::vector<std::int32_t> tokens;
    std::uint8_t finish;
    std::int64_t recvNs;
    std::string thread;
};

class Collector
{
public:
    nl::NullEngine::Callbacks callbacks()
    {
        nl::NullEngine::Callbacks cb;
        cb.onEvents = [this](oeh_event_batch const& b)
        {
            auto const now = nl::NullEngine::monotonicNs();
            char name[16] = {};
            pthread_getname_np(pthread_self(), name, sizeof name);
            std::lock_guard<std::mutex> lock(mutex);
            ++batches;
            if (dead)
            {
                ++afterDead;
            }
            for (std::uint32_t i = 0; i < b.n_events; ++i)
            {
                Seen s{b.handle[i], {}, b.finish[i], now, name};
                s.tokens.assign(b.tokens + b.token_off[i], b.tokens + b.token_off[i] + b.token_cnt[i]);
                seen.push_back(std::move(s));
            }
            cv.notify_all();
        };
        cb.onDead = [this](std::string_view)
        {
            std::lock_guard<std::mutex> lock(mutex);
            ++deadCalls;
            dead = true;
            cv.notify_all();
        };
        cb.registerThread = [](char const* name) { pthread_setname_np(pthread_self(), name); };
        cb.injectHd = [this] { ++injected; };
        return cb;
    }

    bool waitFinish(std::uint64_t handle, int ms = 10000)
    {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, std::chrono::milliseconds(ms),
            [&]
            {
                for (auto const& s : seen)
                {
                    if (s.handle == handle && s.finish != OEH_FINISH_NONE)
                    {
                        return true;
                    }
                }
                return false;
            });
    }

    std::vector<Seen> of(std::uint64_t handle)
    {
        std::lock_guard<std::mutex> lock(mutex);
        std::vector<Seen> out;
        for (auto const& s : seen)
        {
            if (s.handle == handle)
            {
                out.push_back(s);
            }
        }
        return out;
    }

    std::mutex mutex;
    std::condition_variable cv;
    std::vector<Seen> seen;
    std::uint64_t batches = 0;
    std::uint64_t deadCalls = 0;
    std::uint64_t afterDead = 0;
    bool dead = false;
    std::atomic<std::uint64_t> injected{0};
};

TEST(NullEngine, StepsFollowTheSinRounding)
{
    EXPECT_EQ(nl::NullEngine::stepsFor(10, 4), 3u); // S-IN: ceil(max_tokens / tpm)
    EXPECT_EQ(nl::NullEngine::stepsFor(8, 4), 2u);
    EXPECT_EQ(nl::NullEngine::stepsFor(1, 1), 1u);
    EXPECT_EQ(nl::NullEngine::stepsFor(1024, 1), 1024u);
    EXPECT_EQ(nl::NullEngine::stepsFor(0, 4), 1u);
}

TEST(NullEngine, TokensEncodeTheStepScheduleOfSin)
{
    nl::NullConfig c;
    c.stepNs = 2'000'000;
    c.tokensPerItem = 3;
    c.originNs = nl::NullEngine::monotonicNs() + 20'000'000;
    Collector col;
    nl::NullEngine engine(c, col.callbacks());
    engine.start();
    EXPECT_EQ(engine.originNs(), c.originNs);
    ASSERT_TRUE(engine.submit(7, 5));
    ASSERT_TRUE(col.waitFinish(7));
    engine.stop();
    auto const events = col.of(7);
    ASSERT_EQ(events.size(), 5u);
    std::int64_t first = -1;
    for (std::size_t i = 0; i < events.size(); ++i)
    {
        auto const& e = events[i];
        ASSERT_EQ(e.tokens.size(), 3u);
        EXPECT_EQ(e.tokens[0] % 3, 0) << "the first token of an event is a multiple of tpm";
        for (std::size_t k = 1; k < e.tokens.size(); ++k)
        {
            EXPECT_EQ(e.tokens[k], e.tokens[k - 1] + 1);
        }
        if (i > 0)
        {
            EXPECT_EQ(e.tokens[0], first + static_cast<std::int64_t>(3 * i)) << "consecutive steps";
        }
        else
        {
            first = e.tokens[0];
        }
        auto const due = c.originNs + static_cast<std::int64_t>(e.tokens[0] / 3) * c.stepNs;
        EXPECT_GE(e.recvNs, due) << "an event arrived before its due time (clgen's lag would be negative)";
        EXPECT_EQ(e.finish, i + 1 == events.size() ? OEH_FINISH_LENGTH : OEH_FINISH_NONE);
    }
    EXPECT_EQ(col.injected.load(), 5u) << "one hd injection point per event";
}

TEST(NullEngine, ShardsByHandleOverStepThreads)
{
    nl::NullConfig c;
    c.stepNs = 1'000'000;
    c.threads = 3;
    Collector col;
    nl::NullEngine engine(c, col.callbacks());
    engine.start();
    for (std::uint64_t h = 1; h <= 9; ++h)
    {
        ASSERT_TRUE(engine.submit(h, 3));
    }
    for (std::uint64_t h = 1; h <= 9; ++h)
    {
        ASSERT_TRUE(col.waitFinish(h));
    }
    engine.stop();
    for (std::uint64_t h = 1; h <= 9; ++h)
    {
        for (auto const& e : col.of(h))
        {
            EXPECT_EQ(e.thread, "d1-sin-" + std::to_string(h % 3)) << "handle " << h;
        }
    }
}

TEST(NullEngine, CancelEndsWithOneCancelledEventWithoutTokens)
{
    nl::NullConfig c;
    c.stepNs = 1'000'000;
    Collector col;
    nl::NullEngine engine(c, col.callbacks());
    engine.start();
    ASSERT_TRUE(engine.submit(3, 100000));
    ASSERT_TRUE(engine.submit(4, 100000));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    ASSERT_TRUE(engine.cancel(3));
    ASSERT_TRUE(engine.cancel(3));   // a repeated cancel changes nothing
    ASSERT_TRUE(engine.cancel(999)); // unknown handle: ignored at the next step
    ASSERT_TRUE(col.waitFinish(3));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    ASSERT_TRUE(engine.cancel(4));
    ASSERT_TRUE(col.waitFinish(4));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    engine.stop();
    for (std::uint64_t h : {3, 4})
    {
        auto const events = col.of(h);
        ASSERT_FALSE(events.empty());
        EXPECT_EQ(events.back().finish, OEH_FINISH_CANCELLED);
        EXPECT_TRUE(events.back().tokens.empty());
        int terminals = 0;
        for (auto const& e : events)
        {
            terminals += e.finish != OEH_FINISH_NONE ? 1 : 0;
        }
        EXPECT_EQ(terminals, 1);
    }
    EXPECT_TRUE(col.of(999).empty());
    EXPECT_FALSE(engine.submit(5, 1)) << "submit after stop";
}

TEST(NullEngine, WritesTheSinStatsAndEmittedFiles)
{
    auto const dir = std::filesystem::temp_directory_path() / ("oeh-null-" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    nl::NullConfig c;
    c.stepNs = 1'000'000;
    c.threads = 2;
    c.statsPath = (dir / "stats.jsonl").string();
    c.emittedPath = (dir / "emitted.json").string();
    Collector col;
    nl::NullEngine engine(c, col.callbacks());
    engine.start();
    for (std::uint64_t h = 1; h <= 20; ++h)
    {
        ASSERT_TRUE(engine.submit(h, 50));
    }
    for (std::uint64_t h = 1; h <= 20; ++h)
    {
        ASSERT_TRUE(col.waitFinish(h));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1200)); // at least one stats line
    auto const sample = nlohmann::json::parse(engine.sampleJson());
    engine.stop();
    EXPECT_EQ(sample["null"]["items"].get<std::uint64_t>(), 1000u);
    EXPECT_EQ(sample["null"]["submitted"].get<std::uint64_t>(), 20u);
    std::ifstream e(c.emittedPath);
    ASSERT_TRUE(e);
    auto const emitted = nlohmann::json::parse(e);
    EXPECT_EQ(emitted["schema"], "d1-sin-emitted/1");
    EXPECT_EQ(emitted["origin_ns"].get<std::int64_t>(), engine.originNs());
    EXPECT_EQ(emitted["tpm"].get<std::uint32_t>(), 1u);
    std::uint64_t total = 0;
    for (auto const& v : emitted["items_by_due_second"])
    {
        total += v.get<std::uint64_t>();
    }
    EXPECT_EQ(total, 1000u);
    std::ifstream s(c.statsPath);
    std::string line;
    int lines = 0;
    while (std::getline(s, line))
    {
        auto const j = nlohmann::json::parse(line);
        for (char const* key :
            {"t_ns", "steps", "items", "active", "max_late_ns", "behind_steps", "submitted", "cancelled", "shards"})
        {
            EXPECT_TRUE(j.contains(key)) << key;
        }
        ++lines;
    }
    EXPECT_GE(lines, 1);
    auto const meta = nlohmann::json::parse(engine.metaJson());
    EXPECT_EQ(meta["null"]["step_ns"].get<std::int64_t>(), 1'000'000);
    EXPECT_EQ(meta["null"]["threads"].get<std::uint32_t>(), 2u);
    std::filesystem::remove_all(dir);
}

TEST(NullEngine, DeadFaultEndsDeliveryOnce)
{
    nl::NullConfig c;
    c.stepNs = 1'000'000;
    c.threads = 4;
    c.deadAfterItems = 40;
    Collector col;
    nl::NullEngine engine(c, col.callbacks());
    engine.start();
    for (std::uint64_t h = 1; h <= 16; ++h)
    {
        ASSERT_TRUE(engine.submit(h, 100000));
    }
    {
        std::unique_lock<std::mutex> lock(col.mutex);
        ASSERT_TRUE(col.cv.wait_for(lock, std::chrono::seconds(10), [&] { return col.dead; }));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    engine.stop();
    std::lock_guard<std::mutex> lock(col.mutex);
    EXPECT_EQ(col.deadCalls, 1u);
    EXPECT_EQ(col.afterDead, 0u);
    EXPECT_GE(col.seen.size(), 40u);
}

// ---------- The adapter table ----------

struct TableHost
{
    std::atomic<std::uint64_t> hd{0};
    std::atomic<std::uint64_t> logs{0};
    oeh_host host{};

    TableHost()
    {
        host.struct_size = sizeof(oeh_host);
        host.ctx = this;
        host.log = [](void* ctx, int, oeh_bytes, oeh_bytes) { static_cast<TableHost*>(ctx)->logs.fetch_add(1); };
        host.register_thread = [](void*, char const* name) { pthread_setname_np(pthread_self(), name); };
        host.inject_point = [](void* ctx, int site)
        {
            if (site == OEH_INJECT_HD)
            {
                static_cast<TableHost*>(ctx)->hd.fetch_add(1);
            }
        };
    }
};

struct TableSink
{
    std::mutex mutex;
    std::condition_variable cv;
    std::map<std::uint64_t, std::uint8_t> finish;
    std::uint64_t events = 0;
    oeh_sink sink{};

    TableSink()
    {
        sink.struct_size = sizeof(oeh_sink);
        sink.ctx = this;
        sink.on_events = [](void* ctx, oeh_event_batch const* b)
        {
            auto* s = static_cast<TableSink*>(ctx);
            std::lock_guard<std::mutex> lock(s->mutex);
            for (std::uint32_t i = 0; i < b->n_events; ++i)
            {
                ++s->events;
                if (b->finish[i] != OEH_FINISH_NONE)
                {
                    s->finish[b->handle[i]] = b->finish[i];
                }
            }
            s->cv.notify_all();
        };
    }

    bool wait(std::uint64_t h)
    {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, std::chrono::seconds(10), [&] { return finish.count(h) != 0; });
    }
};

int prepare(oeh_adapter const* a, std::uint64_t h, std::string const& req, std::uint32_t& prompt, void*& prepared,
    std::string& err)
{
    oeh_bytes e{};
    int const rc = a->prepare(a->self, h, oeh_bytes{reinterpret_cast<std::uint8_t const*>(req.data()), req.size()},
        oeh_bytes{}, &prompt, &prepared, &e);
    err.assign(reinterpret_cast<char const*>(e.data), e.len);
    return rc;
}

TEST(NullAdapter, PrepareValidatesAsSinDid)
{
    TableHost host;
    std::string error;
    auto const* a
        = nl::createNullAdapter(OEH_ABI_MAJOR, oeh::bytesOf(R"({"step_us": 1000, "tpm": 4})"), &host.host, error);
    ASSERT_NE(a, nullptr) << error;
    EXPECT_STREQ(a->name, "null");
    std::uint32_t prompt = 0;
    void* prepared = nullptr;
    std::string err;
    EXPECT_EQ(
        prepare(a, 1, std::string("\x1a\x02hi", 4) + nl::encodeGenerateRequest({}, 8).substr(2), prompt, prepared, err),
        3);
    EXPECT_EQ(err, "the null adapter needs token_ids");
    EXPECT_EQ(prepare(a, 1, nl::encodeGenerateRequest({1, 2}, std::nullopt), prompt, prepared, err), 3);
    EXPECT_EQ(err, "the null adapter needs stopping.max_tokens > 0");
    EXPECT_EQ(prepare(a, 1, nl::encodeGenerateRequest({1, 2}, 0), prompt, prepared, err), 3);
    EXPECT_EQ(prepare(a, 1, std::string(11, '\xff'), prompt, prepared, err), 3);
    EXPECT_EQ(err, "the null adapter cannot parse the GenerateRequest");
    ASSERT_EQ(prepare(a, 1, nl::encodeGenerateRequest({1, 2, 3}, 10), prompt, prepared, err), 0) << err;
    EXPECT_EQ(prompt, 3u);
    EXPECT_EQ(a->submit(a->self, 1, prepared), 14) << "submit before start: the engine does not run";
    a->destroy(a->self);
}

TEST(NullAdapter, ServesThroughTheTable)
{
    TableHost host;
    TableSink sink;
    std::string error;
    auto const* a
        = nl::createNullAdapter(OEH_ABI_MAJOR, oeh::bytesOf(R"({"step_us": 1000, "tpm": 4})"), &host.host, error);
    ASSERT_NE(a, nullptr) << error;
    oeh_bytes err{};
    ASSERT_EQ(a->start(a->self, &sink.sink, &err), 0);
    ASSERT_EQ(a->on_serving(a->self, 1234, &err), 0);
    std::uint32_t prompt = 0;
    void* prepared = nullptr;
    std::string text;
    ASSERT_EQ(prepare(a, 5, nl::encodeGenerateRequest({1, 2, 3}, 10), prompt, prepared, text), 0) << text;
    ASSERT_EQ(a->submit(a->self, 5, prepared), 0);
    ASSERT_TRUE(sink.wait(5));
    EXPECT_EQ(sink.finish[5], OEH_FINISH_LENGTH);
    EXPECT_EQ(sink.events, 3u); // ceil(10 / 4) steps
    EXPECT_EQ(host.hd.load(), 3u) << "inject_point(OEH_INJECT_HD) once per event";
    EXPECT_NE(a->control(a->self, OEH_CONTROL_HEALTH, oeh_bytes{}, 0, nullptr, nullptr), 0)
        << "the null adapter leaves Control to the host";
    oeh_bytes json{};
    ASSERT_EQ(a->stats(a->self, OEH_STATS_META, &json), 0);
    auto const meta = nlohmann::json::parse(oeh::viewOf(json));
    a->release(a->self, json);
    EXPECT_EQ(meta["null"]["tpm"].get<int>(), 4);
    EXPECT_EQ(meta["null"]["step_ns"].get<int>(), 1'000'000);
    a->quiesce(a->self);
    a->stop(a->self);
    a->destroy(a->self);
    EXPECT_GT(host.logs.load(), 0u);
}

TEST(NullAdapter, RefusesAnotherAbiAndBadConfig)
{
    std::string error;
    EXPECT_EQ(nl::createNullAdapter(OEH_ABI_MAJOR + 1, oeh::bytesOf("{}"), nullptr, error), nullptr);
    EXPECT_NE(error.find("ABI major"), std::string::npos) << error;
    EXPECT_EQ(nl::createNullAdapter(OEH_ABI_MAJOR, oeh::bytesOf(R"({"tpm": 0})"), nullptr, error), nullptr);
    EXPECT_NE(error.find("tpm"), std::string::npos) << error;
    auto const* a = nl::createNullAdapter(OEH_ABI_MAJOR, oeh::bytesOf("{}"), nullptr, error); // no host table
    ASSERT_NE(a, nullptr) << error;
    a->destroy(a->self);
}

#if defined(OEH_NULL_ADAPTER_PATH)
TEST(NullAdapter, SharedObjectLoadsServesAndUnloads)
{
    void* lib = dlopen(OEH_NULL_ADAPTER_PATH, RTLD_NOW | RTLD_LOCAL);
    ASSERT_NE(lib, nullptr) << dlerror();
    auto create = reinterpret_cast<oeh_adapter_create_fn>(dlsym(lib, OEH_ADAPTER_CREATE_SYMBOL));
    ASSERT_NE(create, nullptr);
    EXPECT_EQ(
        dlsym(lib, "_ZN12tensorrt_llm6oehost11nulladapter15parseNullConfigESt17basic_string_viewIcSt11char_traitsIcEE"),
        nullptr)
        << "internal symbols are hidden";
    TableHost host;
    TableSink sink;
    oeh_bytes err{};
    auto const* a = create(OEH_ABI_MAJOR, oeh::bytesOf(R"({"step_us": 500})"), &host.host, &err);
    ASSERT_NE(a, nullptr) << oeh::viewOf(err);
    ASSERT_EQ(a->start(a->self, &sink.sink, &err), 0);
    std::uint32_t prompt = 0;
    void* prepared = nullptr;
    std::string text;
    ASSERT_EQ(prepare(a, 1, nl::encodeGenerateRequest({9}, 4), prompt, prepared, text), 0) << text;
    ASSERT_EQ(a->submit(a->self, 1, prepared), 0);
    ASSERT_TRUE(sink.wait(1));
    a->stop(a->self);
    a->destroy(a->self);
    EXPECT_EQ(dlclose(lib), 0);
}
#endif

// ---------- Exception guards of oehost_adapter.hpp (A-2) ----------

class ThrowingAdapter final : public oeh::Adapter
{
public:
    explicit ThrowingAdapter(oeh_host const* host)
        : oeh::Adapter("throwing", "0", host)
    {
    }

    std::optional<Failure> start(oeh_sink const&) override
    {
        throw std::runtime_error("start failed");
    }

    std::variant<Prepared, Failure> prepare(std::uint64_t, std::string_view, oeh_bytes) override
    {
        throw std::runtime_error("prepare failed");
    }

    int submit(std::uint64_t, void*) override
    {
        throw 42;
    }

    void discard(void*) override
    {
        throw std::logic_error("discard");
    }

    int cancel(std::uint64_t) override
    {
        throw std::runtime_error("cancel");
    }

    bool control(std::string_view, std::string_view, std::int64_t, oeh_call_done, void*) override
    {
        throw std::runtime_error("control");
    }

    std::optional<std::string> stats(int) override
    {
        throw std::runtime_error("stats");
    }

    void quiesce() override
    {
        throw std::runtime_error("quiesce");
    }

    void stop() override
    {
        throw std::runtime_error("stop");
    }
};

TEST(AdapterHpp, ExceptionsDoNotCrossTheBoundary)
{
    TableHost host;
    auto const* a = (new ThrowingAdapter(&host.host))->table();
    TableSink sink;
    oeh_bytes err{};
    EXPECT_EQ(a->start(a->self, &sink.sink, &err), 4);
    EXPECT_EQ(oeh::viewOf(err), "start failed");
    std::uint32_t prompt = 0;
    void* prepared = nullptr;
    EXPECT_EQ(a->prepare(a->self, 1, oeh_bytes{}, oeh_bytes{}, &prompt, &prepared, &err), 13);
    EXPECT_EQ(oeh::viewOf(err), "prepare failed");
    EXPECT_EQ(a->submit(a->self, 1, nullptr), 13);
    a->discard(a->self, nullptr);
    EXPECT_EQ(a->cancel(a->self, 1), 13);
    EXPECT_NE(a->control(a->self, OEH_CONTROL_HEALTH, oeh_bytes{}, 0, nullptr, nullptr), 0);
    oeh_bytes json{};
    EXPECT_NE(a->stats(a->self, OEH_STATS_META, &json), 0);
    a->quiesce(a->self);
    a->stop(a->self);
    a->destroy(a->self);
    EXPECT_GE(host.logs.load(), 7u) << "each swallowed exception is logged through the host";
}

} // namespace
