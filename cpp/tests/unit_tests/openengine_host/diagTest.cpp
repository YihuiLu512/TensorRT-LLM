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

// Diagnostics (D-22, V-23): TLLM_D1_INJECT parsing, the diag.jsonl self-report (fields present, counters reconciled
// with what the client and the fake engine saw) and the positive control of the three injection points: applied
// equals hits (+-1) and the injected threads' CPU grows by applied x ns within 15 %.

#include "corpusUtils.h"
#include "hostHarness.h"

#include "tensorrt_llm/openengine_host/diag.h"
#include "tensorrt_llm/openengine_host/formatter.h"
#include "tensorrt_llm/openengine_host/hmacFrame.h"
#include "tensorrt_llm/openengine_host/hostLog.h"
#include "tensorrt_llm/openengine_host/pickle/decoder.h"
#include "tensorrt_llm/openengine_host/responseDecoder.h"
#include "tensorrt_llm/openengine_host/segTime.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{

using namespace tensorrt_llm::oehost;
namespace t = tensorrt_llm::oehost::test;
namespace oe = openengine::v1;
using namespace std::chrono_literals;
using t::HostHarness;
using t::makeRequest;

//! Restores "no injection" whatever a test configured.
class InjectionGuard
{
public:
    ~InjectionGuard()
    {
        configureInjection(InjectConfig{});
    }
};

TEST(DiagInject, ParsesSpecs)
{
    auto c = parseInjectSpec("hs:busy:1000");
    EXPECT_EQ(c.busyNs[static_cast<std::size_t>(InjectSite::kHs)], 1000U);
    EXPECT_TRUE(c.any());
    c = parseInjectSpec("hd:busy:5,hr:busy:7");
    EXPECT_EQ(c.busyNs[static_cast<std::size_t>(InjectSite::kHs)], 0U);
    EXPECT_EQ(c.busyNs[static_cast<std::size_t>(InjectSite::kHd)], 5U);
    EXPECT_EQ(c.busyNs[static_cast<std::size_t>(InjectSite::kHr)], 7U);
    EXPECT_FALSE(parseInjectSpec("").any());
    for (char const* bad : {"hx:busy:1", "hs:sleep:1", "hs:busy:", "hs:busy:-1", "hs:busy:1x", "hs"})
    {
        EXPECT_THROW((void) parseInjectSpec(bad), std::invalid_argument) << bad;
    }
}

TEST(DiagInject, BusyConsumesThreadCpu)
{
    timespec a{};
    ::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &a);
    busyThreadCpu(20'000'000);
    timespec b{};
    ::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &b);
    auto const ns = (b.tv_sec - a.tv_sec) * 1'000'000'000LL + (b.tv_nsec - a.tv_nsec);
    EXPECT_GE(ns, 20'000'000);
    EXPECT_LT(ns, 30'000'000);
}

TEST(DiagThreads, ReadsNamedThreads)
{
    std::atomic<bool> stop{false};
    std::thread worker(
        [&]
        {
            setCurrentThreadName("d1-test-busy");
            busyThreadCpu(30'000'000);
            while (!stop.load())
            {
                std::this_thread::sleep_for(1ms);
            }
        });
    std::this_thread::sleep_for(100ms);
    bool found = false;
    for (auto const& th : readThreadCpu())
    {
        if (th.name == "d1-test-busy")
        {
            found = true;
            EXPECT_GE(threadCpuNs(th), 25'000'000U);
        }
    }
    stop.store(true);
    worker.join();
    EXPECT_TRUE(found);
}

class DiagTest : public ::testing::Test
{
protected:
    void TearDown() override
    {
        host.stop();
        if (!mDir.empty())
        {
            std::filesystem::remove_all(mDir);
        }
    }

    std::string tempDir()
    {
        char dirTemplate[] = "/tmp/d1w78diag-XXXXXX";
        EXPECT_NE(::mkdtemp(dirTemplate), nullptr);
        mDir = dirTemplate;
        return mDir;
    }

    //! n streams of maxTokens tokens each, run concurrently; returns the messages the client read.
    std::uint64_t runStreams(int n, std::uint32_t maxTokens, std::string const& prefix)
    {
        std::vector<std::thread> clients;
        std::atomic<std::uint64_t> messages{0};
        std::atomic<int> failures{0};
        for (int i = 0; i < n; ++i)
        {
            clients.emplace_back(
                [&, i]
                {
                    auto const r = host.generate(makeRequest(prefix + std::to_string(i), maxTokens, 1));
                    messages.fetch_add(r.messages.size());
                    if (!r.status.ok())
                    {
                        failures.fetch_add(1);
                    }
                });
        }
        for (auto& c : clients)
        {
            c.join();
        }
        EXPECT_EQ(failures.load(), 0);
        return messages.load();
    }

    //! CPU nanoseconds of the threads whose name passes pick.
    static std::uint64_t cpuOf(std::function<bool(std::string const&)> const& pick)
    {
        std::uint64_t total = 0;
        for (auto const& th : readThreadCpu())
        {
            if (pick(th.name))
            {
                total += threadCpuNs(th);
            }
        }
        return total;
    }

    HostHarness host;
    std::string mDir;
};

TEST_F(DiagTest, JsonlHasEveryFieldAndReconcilesWithTheClient)
{
    host.start();
    host.plane->setReady(true);
    auto const dir = tempDir();
    DiagWriter writer(
        dir, [this] { return sampleHost(host.runtime.get(), &host.ipc->getCounters(), host.plane.get()); }, 100ms);
    writer.writeMeta({{"schema", "d1-meta/1"}, {"build", buildInfo()}});
    writer.start();
    auto const messages = runStreams(16, 40, "diag-");
    ASSERT_TRUE(HostHarness::waitFor([&] { return host.runtime->liveStreams() == 0; }));
    std::this_thread::sleep_for(250ms);
    writer.stop();
    writer.stop(); // idempotent

    std::ifstream in(writer.jsonlPath());
    ASSERT_TRUE(in);
    std::vector<nlohmann::json> lines;
    for (std::string line; std::getline(in, line);)
    {
        lines.push_back(nlohmann::json::parse(line));
    }
    ASSERT_GE(lines.size(), 3U);
    for (std::size_t i = 0; i < lines.size(); ++i)
    {
        EXPECT_EQ(lines[i]["seq"].get<std::uint64_t>(), i);
        EXPECT_EQ(lines[i]["final"].get<bool>(), i + 1 == lines.size());
    }
    auto const& last = lines.back();
    EXPECT_EQ(last["schema"], "d1-diag/1");
    for (char const* key : {"ts_unix_ns", "uptime_s", "rss_bytes", "counters", "ipc", "queues", "health", "inject",
             "threads", "engine_dead"})
    {
        EXPECT_TRUE(last.contains(key)) << key;
    }
    for (char const* key : {"received", "accepted", "hr", "hf", "hd", "hs", "rejected", "submit_failed",
             "decode_errors", "unroutable", "late_responses", "stalls", "completed", "engine_errors", "cancels_sent",
             "cancels_refused", "cancel_timeouts", "max_queue_depth", "aborts", "hs_token_msgs", "hs_tokens",
             "hs_events", "coalesced", "max_queue_messages", "tokens_per_token_msg"})
    {
        EXPECT_TRUE(last["counters"].contains(key)) << key;
    }
    for (char const* key : {"client_cancel", "stall", "queue_full", "engine_dead", "shutdown", "control", "host_error"})
    {
        EXPECT_TRUE(last["counters"]["aborts"].contains(key)) << key;
    }
    for (char const* key : {"in_flight", "live_streams", "active_request_ids", "outbound_queued", "outbound_max_stream",
             "outbound_queued_events", "writing", "send_queue_depth"})
    {
        EXPECT_TRUE(last["queues"].contains(key)) << key;
    }
    for (char const* key : {"requests_submitted", "requests_refused", "frames_sent", "frames_received", "bad_hmac",
             "decode_errors", "sentinels"})
    {
        EXPECT_TRUE(last["ipc"].contains(key)) << key;
    }
    // Reconciliation with the client (hs) and the fake engine (hr, hd).
    auto const& c = last["counters"];
    EXPECT_EQ(c["received"].get<std::uint64_t>(), 16U);
    EXPECT_EQ(c["accepted"].get<std::uint64_t>(), 16U);
    EXPECT_EQ(c["hr"].get<std::uint64_t>(), host.rank0->requests());
    EXPECT_EQ(c["hd"].get<std::uint64_t>(), host.rank0->itemsSent());
    EXPECT_EQ(c["hs"].get<std::uint64_t>(), messages);
    EXPECT_EQ(c["tokens_per_token_msg"].size(), 12U);
    std::uint64_t histogram = 0;
    for (auto const& bucket : c["tokens_per_token_msg"])
    {
        histogram += bucket[2].get<std::uint64_t>();
    }
    EXPECT_EQ(histogram, c["hs_token_msgs"].get<std::uint64_t>());
    EXPECT_EQ(c["hs"].get<std::uint64_t>() - c["hs_token_msgs"].get<std::uint64_t>(), 16U); // one finished each
    EXPECT_EQ(c["completed"].get<std::uint64_t>(), 16U);
    EXPECT_EQ(last["ipc"]["requests_submitted"].get<std::uint64_t>(), 16U);
    EXPECT_EQ(last["queues"]["in_flight"].get<std::uint64_t>(), 0U);
    EXPECT_TRUE(last["inject"].empty());
    std::set<std::string> names;
    for (auto const& th : last["threads"])
    {
        names.insert(th["name"].get<std::string>());
        EXPECT_TRUE(th.contains("tid"));
        EXPECT_TRUE(th.contains("utime_ticks"));
        EXPECT_TRUE(th.contains("cpu_ns"));
    }
    for (char const* name : {"d1-ipc-send", "d1-ipc-recv", "d1-watchdog"})
    {
        EXPECT_EQ(names.count(name), 1U) << name;
    }
    std::ifstream meta(std::filesystem::path(dir) / "meta.json");
    ASSERT_TRUE(meta);
    auto const m = nlohmann::json::parse(meta);
    EXPECT_EQ(m["build"]["binary"], "trtllm-openengine-host");
    EXPECT_FALSE(m["build"]["trtllm_version"].get<std::string>().empty());
    // Without TLLM_D1_INJECT nothing is applied.
    for (std::size_t i = 0; i < kInjectSiteCount; ++i)
    {
        EXPECT_EQ(injectApplied(static_cast<InjectSite>(i)), 0U);
    }
}

struct V23Case
{
    InjectSite site;
    std::uint64_t ns;
    int requests;
    int concurrency;
    std::uint32_t maxTokens;
    std::function<bool(std::string const&)> threads; //!< The threads that run the site.
    std::function<std::uint64_t(GenerateCounters const&)> hits;
};

class V23Test : public DiagTest, public ::testing::WithParamInterface<char const*>
{
protected:
    //! total requests over concurrency client threads, maxTokens each.
    void runRequests(int total, int concurrency, std::uint32_t maxTokens, std::string const& prefix)
    {
        std::vector<std::thread> clients;
        std::atomic<int> failures{0};
        for (int c = 0; c < concurrency; ++c)
        {
            clients.emplace_back(
                [&, c]
                {
                    for (int i = c; i < total; i += concurrency)
                    {
                        if (!host.generate(makeRequest(prefix + std::to_string(i), maxTokens, 1)).status.ok())
                        {
                            failures.fetch_add(1);
                        }
                    }
                });
        }
        for (auto& c : clients)
        {
            c.join();
        }
        EXPECT_EQ(failures.load(), 0);
        EXPECT_TRUE(HostHarness::waitFor([&] { return host.runtime->liveStreams() == 0; }));
    }

    static V23Case caseFor(std::string const& site)
    {
        auto const isGrpc = [](std::string const& n) { return n.rfind("d1-grpc-", 0) == 0; };
        if (site == "hd")
        {
            return {InjectSite::kHd, 750'000, 20, 20, 100, [](std::string const& n) { return n == "d1-ipc-recv"; },
                [](GenerateCounters const& c) { return c.hd.load(); }};
        }
        if (site == "hs")
        {
            return {InjectSite::kHs, 750'000, 20, 20, 100,
                [isGrpc](std::string const& n) { return n == "d1-ipc-recv" || isGrpc(n); },
                [](GenerateCounters const& c) { return c.hs.load(); }};
        }
        return {InjectSite::kHr, 4'000'000, 400, 8, 1, isGrpc, [](GenerateCounters const& c) { return c.hr.load(); }};
    }
};

//! V-23: each injection point once with delta ns; applied = hits (+-1) and the CPU of the threads that run the site
//! grows by applied x ns within 15 % (baseline: the same workload without injection).
TEST_P(V23Test, InjectionPointPositiveControl)
{
    InjectionGuard guard;
    std::string const site = GetParam();
    auto const c = caseFor(site);
    host.start();
    configureInjection(InjectConfig{});
    runRequests(c.requests, c.concurrency, c.maxTokens, "warm-"); // names the gRPC threads, warms the paths

    auto const cpu0 = cpuOf(c.threads);
    runRequests(c.requests, c.concurrency, c.maxTokens, "base-");
    auto const baseline = cpuOf(c.threads) - cpu0;
    EXPECT_EQ(injectApplied(c.site), 0U);

    InjectConfig config;
    config.busyNs[static_cast<std::size_t>(c.site)] = c.ns;
    configureInjection(config);
    auto const hits0 = c.hits(host.runtime->getCounters());
    auto const cpu1 = cpuOf(c.threads);
    auto const wall0 = std::chrono::steady_clock::now();
    runRequests(c.requests, c.concurrency, c.maxTokens, "inj-");
    auto const wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    auto const injected = cpuOf(c.threads) - cpu1;
    auto const hits = c.hits(host.runtime->getCounters()) - hits0;
    auto const applied = injectApplied(c.site);
    configureInjection(InjectConfig{});

    double const expected = static_cast<double>(applied) * static_cast<double>(c.ns);
    double const extra = static_cast<double>(injected) - static_cast<double>(baseline);
    double const ratio = expected > 0 ? extra / expected : 0;
    std::printf(
        "V-23 site=%s ns=%llu applied=%llu hits=%llu baseline_cpu_ns=%llu injected_cpu_ns=%llu "
        "expected_extra_ns=%.0f measured_extra_ns=%.0f ratio=%.4f wall_s=%.3f\n",
        site.c_str(), static_cast<unsigned long long>(c.ns), static_cast<unsigned long long>(applied),
        static_cast<unsigned long long>(hits), static_cast<unsigned long long>(baseline),
        static_cast<unsigned long long>(injected), expected, extra, ratio, wall);
    RecordProperty("applied", static_cast<int>(applied));
    RecordProperty("hits", static_cast<int>(hits));
    RecordProperty("ratio_x10000", static_cast<int>(ratio * 10000));
    EXPECT_GT(applied, 0U);
    EXPECT_LE(applied > hits ? applied - hits : hits - applied, 1U);
    EXPECT_NEAR(ratio, 1.0, 0.15);
}

INSTANTIATE_TEST_SUITE_P(Sites, V23Test, ::testing::Values("hs", "hd", "hr"),
    [](::testing::TestParamInfo<char const*> const& info) { return std::string(info.param); });

TEST_F(DiagTest, InjectionAppearsInTheSelfReport)
{
    InjectionGuard guard;
    host.start();
    InjectConfig config;
    config.busyNs[static_cast<std::size_t>(InjectSite::kHd)] = 1000;
    configureInjection(config);
    (void) runStreams(4, 10, "rep-");
    ASSERT_TRUE(HostHarness::waitFor([&] { return host.runtime->liveStreams() == 0; }));
    DiagWriter writer(tempDir(), [this] { return sampleHost(host.runtime.get(), &host.ipc->getCounters(), nullptr); });
    auto const line = writer.line(false);
    ASSERT_TRUE(line["inject"].contains("hd"));
    EXPECT_FALSE(line["inject"].contains("hs"));
    auto const& hd = line["inject"]["hd"];
    EXPECT_EQ(hd["mode"], "busy");
    EXPECT_EQ(hd["ns"].get<std::uint64_t>(), 1000U);
    EXPECT_EQ(hd["applied"].get<std::uint64_t>(), hd["hits"].get<std::uint64_t>());
    EXPECT_EQ(hd["hits"].get<std::uint64_t>(), host.runtime->getCounters().hd.load());
}

//! Restores "segment timing off" whatever a test configured.
class SegTimeGuard
{
public:
    ~SegTimeGuard()
    {
        configureSegTime(false);
    }
};

std::uint64_t segN(nlohmann::json const& report, char const* name)
{
    auto const& segs = report["segments"];
    return segs.contains(name) ? segs[name]["n"].get<std::uint64_t>() : 0;
}

TEST(SegTime, OffByDefaultAndCountsNothing)
{
    SegTimeGuard guard;
    configureSegTime(false);
    HostHarness host;
    host.start();
    auto const r = host.generate(makeRequest("seg-off", 5, 1));
    ASSERT_TRUE(r.status.ok());
    EXPECT_FALSE(segTimeEnabled());
    EXPECT_TRUE(segTimeReport().is_null());
    configureSegTime(true); // a report right after enabling holds only what the calibration timed
    auto const report = segTimeReport();
    EXPECT_EQ(segN(report, "dispatch"), 0U);
    EXPECT_GT(segN(report, "calibrate"), 0U);
}

TEST(SegTime, TimesEveryRecvSegmentAndReconcilesWithCounters)
{
    SegTimeGuard guard;
    configureSegTime(true);
    HostHarness host;
    host.start();
    for (int i = 0; i < 4; ++i)
    {
        auto const r = host.generate(makeRequest("seg-" + std::to_string(i), 6, 1));
        ASSERT_TRUE(r.status.ok());
    }
    auto const& g = host.runtime->getCounters();
    // Every RPC done: no write (and no OnWriteDone) is left to be timed.
    ASSERT_TRUE(HostHarness::waitFor(
        [&] { return g.hs.load() > 0 && g.completed.load() == 4 && host.runtime->liveStreams() == 0; }));

    // The runtime goes away in stop(); keep the counters the report is checked against.
    struct
    {
        std::uint64_t hd, hf, hs;
    } const c{g.hd.load(), g.hf.load(), g.hs.load()};

    host.stop();
    auto const report = segTimeReport();
    ASSERT_FALSE(report.is_null());
    auto const overhead = report["overhead_ns_per_scope"].get<double>();
    EXPECT_GT(overhead, 0.0);
    EXPECT_LT(overhead, 2000.0);
    for (char const* name : {"poll", "recv", "hmac", "pickle", "on_batch", "frame", "decode", "result_bytes",
             "dispatch", "find", "lock_wait", "format", "enqueue", "pump_recv", "write_done"})
    {
        EXPECT_GT(segN(report, name), 0U) << name;
    }
    EXPECT_EQ(segN(report, "dispatch"), c.hd);
    EXPECT_EQ(segN(report, "on_batch"), c.hf);
    EXPECT_EQ(segN(report, "decode"), c.hf);
    EXPECT_EQ(segN(report, "result_bytes"), c.hd); // every item here is an LlmResponse with a result
    // Every message write is started once, from d1-ipc-recv or from a gRPC thread (OnWriteDone).
    EXPECT_EQ(segN(report, "start_write_recv") + segN(report, "start_write_grpc"), c.hs);
    for (auto const& [name, seg] : report["segments"].items())
    {
        std::uint64_t sum = 0;
        for (auto const& b : seg["hist"])
        {
            sum += b[1].get<std::uint64_t>();
        }
        EXPECT_EQ(sum, seg["n"].get<std::uint64_t>()) << name;
    }
    // The parts of a frame add up to no more than the frame.
    auto const ns = [&](char const* name)
    { return report["segments"].contains(name) ? report["segments"][name]["ns"].get<std::uint64_t>() : 0; };
    EXPECT_LE(ns("recv") + ns("hmac") + ns("pickle") + ns("on_batch"), ns("frame"));
    EXPECT_LE(ns("decode") + ns("dispatch"), ns("on_batch"));
}

//! Offline cost of the d1-ipc-recv work per response message on the corpus batch resp_batch_64 (a real rank0
//! frame of 64 LlmResponse elements): HMAC check, pickle decode, ResponseDecoder (with its segment timers),
//! StreamFormatter and protobuf serialization (what gRPC does with each message). Prints ns per message; asserts
//! only that every round decodes all 64 items. gRPC, the stream table and locks are not in this loop.
TEST(SegTime, OfflineRecvCostPerMessage)
{
    auto const corpus = t::envPath("D1_CORPUS_DIR");
    if (corpus.empty())
    {
        GTEST_SKIP() << "D1_CORPUS_DIR not set";
    }
    std::string payload;
    auto const manifest = t::readManifest(corpus);
    for (auto const& item : manifest.at("items"))
    {
        if (item.at("name") == "resp_batch_64")
        {
            payload = t::readFile(corpus / item.at("file").get<std::string>());
        }
    }
    ASSERT_FALSE(payload.empty());
    SegTimeGuard guard;
    configureSegTime(true);
    HmacFrame const hmac(std::string(32, 'k'));
    auto const frame = hmac.seal(payload);
    pkl::Decoder const decoder;
    ResponseDecoder const responses;
    int const rounds = 400;
    std::uint64_t msgs = 0;
    std::uint64_t items = 0;
    std::uint64_t bytes = 0;
    std::chrono::nanoseconds tHmac{0};
    std::chrono::nanoseconds tPickle{0};
    std::chrono::nanoseconds tDecode{0};
    std::chrono::nanoseconds tWalk{0};
    std::chrono::nanoseconds tFormat{0};
    std::chrono::nanoseconds tSerialize{0};
    auto const now = [] { return std::chrono::steady_clock::now(); };
    for (int r = 0; r < rounds; ++r)
    {
        auto t0 = now();
        auto const opened = hmac.open(frame);
        auto t1 = now();
        ASSERT_EQ(opened.status, HmacFrame::Status::kOk);
        auto doc = decoder.decode(opened.payload);
        auto t2 = now();
        auto const walked = responses.decode(doc.getRoot()); // per-element allowlist walk
        auto t3a = now();
        auto const batch = responses.decode(doc);            // allowlist checked once per frame (what onBatch uses)
        auto t3 = now();
        ASSERT_EQ(walked.items.size(), batch.items.size());
        ASSERT_EQ(batch.items.size(), 64U);
        std::unordered_map<std::uint64_t, StreamFormatter> formatters;
        for (auto const& it : batch.items)
        {
            FormatParams params;
            params.requestId = "bench-" + std::to_string(it.clientId);
            params.promptTokens = 128;
            formatters.try_emplace(it.clientId, params);
        }
        std::vector<StreamFormatter::Output> outs(batch.items.size());
        auto t4 = now();
        for (std::size_t i = 0; i < batch.items.size(); ++i)
        {
            formatters.at(batch.items[i].clientId).format(batch.items[i], outs[i]);
        }
        auto t5 = now();
        std::string wire;
        for (auto const& out : outs)
        {
            for (auto const& m : out.messages)
            {
                wire.clear();
                m.SerializeToString(&wire);
                bytes += wire.size();
                ++msgs;
            }
        }
        auto t6 = now();
        items += batch.items.size();
        tHmac += t1 - t0;
        tPickle += t2 - t1;
        tWalk += t3a - t2;
        tDecode += t3 - t3a;
        tFormat += t5 - t4;
        tSerialize += t6 - t5;
    }
    auto const per
        = [&](std::chrono::nanoseconds d) { return static_cast<double>(d.count()) / static_cast<double>(items); };
    auto const report = segTimeReport();
    auto const segPer = [&](char const* name)
    {
        auto const& segs = report["segments"];
        return segs.contains(name) ? segs[name]["ns"].get<double>() / static_cast<double>(items) : 0.0;
    };
    std::printf(
        "OFFLINE-RECV items=%llu msgs=%llu wire_bytes_per_msg=%.1f frame_bytes=%zu ns_per_item: hmac=%.0f "
        "pickle=%.0f decode=%.0f (decode_with_element_walk=%.0f allow_scan=%.0f result_bytes=%.0f) format=%.0f "
        "serialize=%.0f "
        "total=%.0f timer_overhead_ns_per_scope=%.1f\n",
        static_cast<unsigned long long>(items), static_cast<unsigned long long>(msgs),
        msgs ? static_cast<double>(bytes) / static_cast<double>(msgs) : 0.0, frame.size(), per(tHmac), per(tPickle),
        per(tDecode), per(tWalk), segPer("allow_scan"), segPer("result_bytes") / 2, per(tFormat), per(tSerialize),
        per(tHmac + tPickle + tDecode + tFormat + tSerialize), report["overhead_ns_per_scope"].get<double>());
    EXPECT_EQ(items, static_cast<std::uint64_t>(rounds) * 64U);
}

TEST(SegTime, DiagLineCarriesTheReport)
{
    SegTimeGuard guard;
    configureSegTime(true);
    DiagWriter w(std::filesystem::temp_directory_path().string(), [] { return nlohmann::json::object(); });
    auto const line = w.line(false);
    ASSERT_TRUE(line.contains("segtime"));
    EXPECT_TRUE(line["segtime"].contains("overhead_ns_per_scope"));
    configureSegTime(false);
    EXPECT_FALSE(w.line(false).contains("segtime"));
}

} // namespace
