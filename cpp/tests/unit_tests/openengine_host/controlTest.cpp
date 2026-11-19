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

// Control plane (D-05, D-17, V-11) in one process: the host as main() wires it (HostHarness) against a scripted
// launcher private port (FakeLauncher) and a scripted rank0. Covers every Control RPC, the profile v1 capability
// rewrite (checked key by key against W1 profile.json when D1_PROFILE_JSON is set), the launcher health supervision
// (three consecutive failures), the parent-process check, Abort lowering the in-flight count and GetLoad merging.

#include "fakeLauncher.h"
#include "hostHarness.h"

#include <google/protobuf/struct.pb.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <fstream>
#include <map>
#include <set>
#include <sstream>

namespace
{

using namespace tensorrt_llm::oehost;
namespace t = tensorrt_llm::oehost::test;
namespace oe = openengine::v1;
using namespace std::chrono_literals;
using t::HostHarness;
using t::makeRequest;

class ControlTest : public ::testing::Test
{
protected:
    void start(bool withLauncher = true, ControlConfig config = {}, GenerateConfig generate = {})
    {
        if (withLauncher)
        {
            config.launcherEndpoint = launcher.endpoint();
        }
        if (config.probeModel.empty())
        {
            config.probeModel = "probe-model";
        }
        host.start(config, generate);
        host.plane->monitorTick();
        host.plane->setReady(true);
    }

    template <typename Req, typename Resp, typename Call>
    grpc::Status call(Call method, Req const& req, Resp& resp)
    {
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + 10s);
        return ((*host.controlStub).*method)(&ctx, req, &resp);
    }

    oe::HealthResponse controlHealth(bool probe = false)
    {
        oe::HealthRequest req;
        req.set_include_inference_probe(probe);
        oe::HealthResponse resp;
        EXPECT_TRUE(call(&oe::Control::Stub::Health, req, resp).ok());
        return resp;
    }

    oe::LoadInfo load(bool perRank = true, grpc::Status* status = nullptr)
    {
        oe::GetLoadRequest req;
        req.set_include_per_rank(perRank);
        oe::LoadInfo resp;
        auto const s = call(&oe::Control::Stub::GetLoad, req, resp);
        if (status != nullptr)
        {
            *status = s;
        }
        else
        {
            EXPECT_TRUE(s.ok()) << s.error_message();
        }
        return resp;
    }

    static oe::HealthCheck const* findCheck(oe::HealthResponse const& r, std::string const& name)
    {
        for (auto const& c : r.checks())
        {
            if (c.name() == name)
            {
                return &c;
            }
        }
        return nullptr;
    }

    t::FakeLauncher launcher;
    HostHarness host;
};

TEST_F(ControlTest, HealthFollowsLauncherEngineAndReadiness)
{
    ControlConfig config;
    config.launcherEndpoint = launcher.endpoint();
    host.start(config);
    EXPECT_EQ(host.healthOf("inference"), "NOT_SERVING"); // not ready, no launcher check yet
    EXPECT_EQ(host.healthOf("liveness"), "SERVING");
    host.plane->monitorTick();
    EXPECT_EQ(host.healthOf(""), "NOT_SERVING"); // launcher fine, host not ready
    host.plane->setReady(true);
    EXPECT_EQ(host.healthOf(""), "SERVING");
    EXPECT_EQ(host.healthOf("inference"), "SERVING");
    auto r = controlHealth();
    EXPECT_EQ(r.state(), oe::HEALTH_STATE_READY);
    ASSERT_NE(findCheck(r, "grpc"), nullptr);
    ASSERT_NE(findCheck(r, "model"), nullptr);
    EXPECT_EQ(findCheck(r, "model")->message(), "fake-model");
    EXPECT_EQ(findCheck(r, "inference_probe"), nullptr);

    launcher.healthMode = t::FakeLauncher::HealthMode::kNotServing;
    host.plane->monitorTick();
    EXPECT_EQ(host.healthOf("inference"), "NOT_SERVING");
    EXPECT_FALSE(host.plane->monitorState().gone); // answered, so the launcher is there
    launcher.healthMode = t::FakeLauncher::HealthMode::kServing;
    host.plane->monitorTick();
    EXPECT_EQ(host.healthOf("inference"), "SERVING");

    // Control.Health takes the launcher's model check.
    launcher.setModelCheck(oe::HEALTH_STATE_NOT_READY, "engine health check failed");
    r = controlHealth();
    EXPECT_EQ(r.state(), oe::HEALTH_STATE_NOT_READY);
    EXPECT_EQ(findCheck(r, "model")->message(), "engine health check failed");
    launcher.setModelCheck(oe::HEALTH_STATE_READY, "fake-model");

    host.plane->setDraining();
    EXPECT_EQ(host.healthOf("inference"), "NOT_SERVING");
    r = controlHealth();
    EXPECT_EQ(r.state(), oe::HEALTH_STATE_NOT_READY);
    EXPECT_EQ(findCheck(r, "model")->message(), "trtllm-openengine-host is shutting down");
}

TEST_F(ControlTest, EngineDeadIsNotServing)
{
    start();
    EXPECT_EQ(host.healthOf("inference"), "SERVING");
    host.rank0->sendSentinel();
    ASSERT_TRUE(HostHarness::waitFor([&] { return host.runtime->isEngineDead(); }));
    EXPECT_TRUE(HostHarness::waitFor([&] { return host.healthOf("inference") == "NOT_SERVING"; }));
    EXPECT_EQ(host.healthOf("liveness"), "NOT_SERVING");
    auto const r = controlHealth(true);
    EXPECT_EQ(r.state(), oe::HEALTH_STATE_NOT_READY);
    EXPECT_EQ(findCheck(r, "model")->message(), "the engine is shut down");
    ASSERT_NE(findCheck(r, "inference_probe"), nullptr);
    EXPECT_EQ(findCheck(r, "inference_probe")->state(), oe::HEALTH_STATE_DEGRADED);
}

TEST_F(ControlTest, InferenceProbeRunsThroughTheDataPlane)
{
    start();
    auto const before = host.runtime->getCounters().hr.load();
    auto const r = controlHealth(true);
    EXPECT_EQ(r.state(), oe::HEALTH_STATE_READY);
    auto const* probe = findCheck(r, "inference_probe");
    ASSERT_NE(probe, nullptr);
    EXPECT_EQ(probe->state(), oe::HEALTH_STATE_READY) << probe->message();
    EXPECT_EQ(probe->message(), "probe-model");
    EXPECT_EQ(host.runtime->getCounters().hr.load(), before + 1);
    EXPECT_TRUE(HostHarness::waitFor([&] { return host.runtime->getTable().size() == 0; }));
}

TEST_F(ControlTest, ProbeTimesOutAsDegraded)
{
    ControlConfig config;
    config.probeTimeout = 300ms;
    start(true, config);
    host.rank0.reset(); // nobody answers the probe
    auto const r = controlHealth(true);
    auto const* probe = findCheck(r, "inference_probe");
    ASSERT_NE(probe, nullptr);
    EXPECT_EQ(probe->state(), oe::HEALTH_STATE_DEGRADED);
    EXPECT_EQ(probe->message(), "probe did not complete within 0.3s");
    EXPECT_EQ(r.state(), oe::HEALTH_STATE_DEGRADED);
}

TEST_F(ControlTest, LauncherUnreachableAfterThreeConsecutiveFailures)
{
    start();
    launcher.healthMode = t::FakeLauncher::HealthMode::kError;
    host.plane->monitorTick();
    host.plane->monitorTick();
    EXPECT_EQ(host.plane->monitorState().consecutiveFailures, 2);
    EXPECT_FALSE(host.plane->monitorState().gone);
    EXPECT_EQ(host.healthOf("inference"), "NOT_SERVING");
    // One good answer resets the count.
    launcher.healthMode = t::FakeLauncher::HealthMode::kServing;
    host.plane->monitorTick();
    EXPECT_EQ(host.plane->monitorState().consecutiveFailures, 0);
    EXPECT_EQ(host.healthOf("inference"), "SERVING");
    // Now the launcher goes away entirely.
    launcher.stop();
    host.plane->monitorTick();
    host.plane->monitorTick();
    EXPECT_TRUE(host.goneReasons.empty());
    host.plane->monitorTick();
    ASSERT_EQ(host.goneReasons.size(), 1U);
    EXPECT_EQ(host.goneReasons[0], "launcher_unreachable");
    EXPECT_TRUE(host.plane->monitorState().gone);
    EXPECT_EQ(host.healthOf("inference"), "NOT_SERVING");
    EXPECT_EQ(host.healthOf("liveness"), "NOT_SERVING");
    host.plane->monitorTick(); // the handler runs once
    EXPECT_EQ(host.goneReasons.size(), 1U);
}

TEST_F(ControlTest, SlowLauncherHealthCountsAsFailure)
{
    ControlConfig config;
    config.monitorTimeout = 200ms;
    start(true, config);
    launcher.slowMs = 600;
    launcher.healthMode = t::FakeLauncher::HealthMode::kSlow;
    auto const t0 = std::chrono::steady_clock::now();
    host.plane->monitorTick();
    auto const took = std::chrono::steady_clock::now() - t0;
    EXPECT_EQ(host.plane->monitorState().consecutiveFailures, 1);
    EXPECT_LT(took, 550ms); // bounded by the timeout, not by the launcher
    host.plane->monitorTick();
    host.plane->monitorTick();
    EXPECT_EQ(host.goneReasons.size(), 1U);
}

TEST_F(ControlTest, ParentChangeMeansLauncherGone)
{
    auto parent = std::make_shared<std::atomic<pid_t>>(4242);
    ControlConfig config;
    config.parentPid = 4242;
    config.currentParent = [parent] { return parent->load(); };
    start(true, config);
    host.plane->monitorTick();
    EXPECT_TRUE(host.goneReasons.empty());
    parent->store(1);
    host.plane->monitorTick();
    ASSERT_EQ(host.goneReasons.size(), 1U);
    EXPECT_EQ(host.goneReasons[0], "parent_gone");
    EXPECT_EQ(host.healthOf("inference"), "NOT_SERVING");
}

TEST_F(ControlTest, MonitorThreadDetectsLauncherLoss)
{
    ControlConfig config;
    config.launcherEndpoint = launcher.endpoint();
    config.monitorPeriod = 100ms;
    config.monitorTimeout = 200ms;
    host.start(config, {}, /*startMonitor=*/true);
    host.plane->setReady(true);
    EXPECT_EQ(host.healthOf("inference"), "SERVING");
    auto const t0 = std::chrono::steady_clock::now();
    launcher.stop();
    ASSERT_TRUE(HostHarness::waitFor([&] { return host.plane->monitorState().gone; }, 5000ms));
    auto const ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
    RecordProperty("launcher_loss_detect_ms", static_cast<int>(ms.count()));
    EXPECT_LT(ms, 2000ms);
}

//! A launcher ModelInfo that declares everything, including keys profile v1 does not list.
oe::ModelInfo maximalModelInfo()
{
    oe::ModelInfo m;
    m.set_model_id("m");
    m.set_served_model_name("served-m");
    m.set_max_context_length(4096);
    m.set_max_output_tokens(1024);
    m.set_supports_text_input(true);
    m.set_supports_token_ids_input(true);
    m.set_supports_lora(true);
    m.set_supports_multimodal(true);
    m.set_reasoning_parser("qwen3");
    auto& g = *m.mutable_generation();
    g.mutable_output_logprobs()->set_supported(true);
    g.mutable_output_logprobs()->set_max_top_n(100);
    g.mutable_output_logprobs()->add_candidate_selection_modes(oe::CANDIDATE_TOKEN_SELECTION_MODE_TOP_N);
    *g.mutable_prompt_logprobs() = g.output_logprobs();
    g.mutable_guided_decoding()->set_supported(true);
    g.mutable_guided_decoding()->add_modes(oe::GUIDED_DECODING_MODE_JSON_SCHEMA);
    g.set_max_num_sequences(16);
    g.set_supports_priority(true);
    g.set_supports_stop_in_output(true);
    g.set_supports_cache_salt(true);
    g.set_supports_prefix_cache_bypass(true);
    auto& extra = *m.mutable_extra()->mutable_fields();
    for (auto const& rule : capabilityProfileV1())
    {
        if (rule.section == "model_info_extra")
        {
            extra[rule.key].set_string_value("launcher:" + rule.key);
        }
    }
    extra["trtllm.request.kv_hints"].set_bool_value(true);
    extra["trtllm.future.capability"].set_bool_value(true);
    return m;
}

oe::ServerInfo maximalServerInfo()
{
    oe::ServerInfo s;
    s.set_engine_name("tensorrt_llm");
    s.set_engine_version("1.4.0rc3");
    s.set_instance_id("inst-1");
    s.add_supported_models("served-m");
    s.set_schema_revision(3);
    s.mutable_parallelism()->set_tensor_parallel_size(4);
    s.mutable_capacity()->set_max_running_requests(256);
    s.mutable_capacity()->set_max_loras(8);
    s.mutable_capacity()->set_kv_block_size(32);
    s.mutable_kv_connector()->set_enabled(true);
    auto& extra = *s.mutable_extra()->mutable_fields();
    for (auto const& rule : capabilityProfileV1())
    {
        if (rule.section == "server_info_extra")
        {
            extra[rule.key].set_string_value("launcher:" + rule.key);
        }
    }
    extra["trtllm_supports_dp_rank_targeting"].set_bool_value(true);
    extra["trtllm.future.server_key"].set_number_value(1);
    return s;
}

//! The Struct-key rules of section, applied to a launcher extra that had every listed key, as the host must report.
void expectExtraFollowsProfile(google::protobuf::Struct const& extra, char const* section)
{
    std::set<std::string> listed;
    for (auto const& rule : capabilityProfileV1())
    {
        if (rule.section != section)
        {
            continue;
        }
        listed.insert(rule.key);
        SCOPED_TRACE(rule.key);
        auto const it = extra.fields().find(rule.key);
        if (rule.declare.is_boolean())
        {
            ASSERT_NE(it, extra.fields().end());
            EXPECT_EQ(it->second.kind_case(), google::protobuf::Value::kBoolValue);
            EXPECT_FALSE(it->second.bool_value()); // every Struct key declared by value is declared false
        }
        else if (rule.declare.is_array())
        {
            ASSERT_NE(it, extra.fields().end());
            EXPECT_EQ(it->second.list_value().values_size(), 0);
        }
        else if (rule.declare == "absent")
        {
            EXPECT_EQ(it, extra.fields().end());
        }
        else
        {
            ASSERT_EQ(rule.declare, "passthrough");
            ASSERT_NE(it, extra.fields().end());
            EXPECT_EQ(it->second.string_value(), "launcher:" + rule.key);
        }
    }
    for (auto const& [key, value] : extra.fields())
    {
        EXPECT_TRUE(listed.count(key) == 1) << "key outside profile v1 reported: " << key;
    }
}

TEST_F(ControlTest, GetModelInfoIsTheIntersectionWithProfileV1)
{
    launcher.setModelInfo(maximalModelInfo());
    start();
    oe::ModelInfo info;
    ASSERT_TRUE(call(&oe::Control::Stub::GetModelInfo, oe::GetModelInfoRequest(), info).ok());
    // model_info_fields
    EXPECT_EQ(info.model_id(), "m");
    EXPECT_EQ(info.served_model_name(), "served-m");
    EXPECT_TRUE(info.supports_token_ids_input());
    EXPECT_FALSE(info.supports_text_input());
    EXPECT_TRUE(info.has_supports_text_input());
    EXPECT_FALSE(info.supports_lora());
    EXPECT_FALSE(info.supports_multimodal());
    EXPECT_EQ(info.reasoning_parser(), "qwen3");
    EXPECT_EQ(info.max_context_length(), 4096U);
    EXPECT_FALSE(info.has_max_output_tokens());
    // generation_capabilities
    auto const& g = info.generation();
    EXPECT_FALSE(g.output_logprobs().supported());
    EXPECT_EQ(g.output_logprobs().candidate_selection_modes_size(), 0);
    EXPECT_FALSE(g.output_logprobs().has_max_top_n());
    EXPECT_FALSE(g.prompt_logprobs().supported());
    EXPECT_FALSE(g.guided_decoding().supported());
    EXPECT_EQ(g.guided_decoding().modes_size(), 0);
    EXPECT_EQ(g.max_num_sequences(), 1U);
    EXPECT_FALSE(g.supports_priority());
    EXPECT_TRUE(g.supports_stop_in_output());
    EXPECT_TRUE(g.supports_cache_salt());
    EXPECT_FALSE(g.supports_prefix_cache_bypass());
    expectExtraFollowsProfile(info.extra(), "model_info_extra");

    // Declared true by the profile, but only where the launcher declares it too.
    auto narrow = maximalModelInfo();
    narrow.mutable_generation()->set_supports_stop_in_output(false);
    narrow.mutable_generation()->clear_supports_cache_salt();
    launcher.setModelInfo(narrow);
    ASSERT_TRUE(call(&oe::Control::Stub::GetModelInfo, oe::GetModelInfoRequest(), info).ok());
    EXPECT_FALSE(info.generation().supports_stop_in_output());
    EXPECT_FALSE(info.generation().supports_cache_salt());
}

TEST_F(ControlTest, GetServerInfoIsTheIntersectionWithProfileV1)
{
    launcher.setServerInfo(maximalServerInfo());
    start();
    oe::ServerInfo info;
    ASSERT_TRUE(call(&oe::Control::Stub::GetServerInfo, oe::GetServerInfoRequest(), info).ok());
    EXPECT_EQ(info.engine_name(), "tensorrt_llm");
    EXPECT_EQ(info.engine_version(), "1.4.0rc3");
    EXPECT_EQ(info.instance_id(), "inst-1");
    ASSERT_EQ(info.supported_models_size(), 1);
    EXPECT_EQ(info.schema_revision(), 3U);
    EXPECT_EQ(info.parallelism().tensor_parallel_size(), 4U);
    EXPECT_EQ(info.capacity().max_running_requests(), 256U);
    EXPECT_EQ(info.capacity().kv_block_size(), 32U);
    EXPECT_FALSE(info.capacity().has_max_loras());
    EXPECT_FALSE(info.has_kv_connector());
    expectExtraFollowsProfile(info.extra(), "server_info_extra");
}

//! W1's profile.json and capabilityProfileV1() list the same keys with the same declarations.
TEST(ControlProfile, MatchesW1ProfileJson)
{
    char const* path = std::getenv("D1_PROFILE_JSON");
    if (path == nullptr || *path == '\0')
    {
        GTEST_SKIP() << "D1_PROFILE_JSON is not set";
    }
    std::ifstream in(path);
    ASSERT_TRUE(in) << path;
    auto const profile = nlohmann::json::parse(in);
    std::set<std::string> expected;
    for (char const* section : {"model_info_extra", "server_info_extra"})
    {
        for (auto const& e : profile.at(section))
        {
            expected.insert(std::string(section) + "|" + e.at("key").get<std::string>() + "|" + e.at("declare").dump());
        }
    }
    for (char const* section : {"model_info_fields", "generation_capabilities", "server_info_fields"})
    {
        for (auto const& e : profile.at(section))
        {
            expected.insert(
                std::string(section) + "|" + e.at("field").get<std::string>() + "|" + e.at("declare").dump());
        }
    }
    for (auto const& e : profile.at("load_info_attributes"))
    {
        expected.insert("load_info_attributes|" + e.at("key").get<std::string>() + "|\"local\"");
    }
    std::set<std::string> actual;
    for (auto const& r : capabilityProfileV1())
    {
        actual.insert(r.section + "|" + r.key + "|" + r.declare.dump());
    }
    for (auto const& e : expected)
    {
        EXPECT_EQ(actual.count(e), 1U) << "in profile.json, not in the host: " << e;
    }
    for (auto const& a : actual)
    {
        EXPECT_EQ(expected.count(a), 1U) << "in the host, not in profile.json: " << a;
    }
    RecordProperty("profile_entries", static_cast<int>(expected.size()));
}

TEST_F(ControlTest, GetLoadMergesLocalCountsWithLauncherOccupancy)
{
    oe::LoadInfo l;
    l.set_instance_id("inst-1");
    l.set_running_requests(0);
    l.set_used_kv_blocks(5);
    l.set_total_kv_blocks(100);
    auto* rank = l.add_ranks();
    rank->set_data_parallel_rank(0);
    rank->set_used_kv_blocks(5);
    rank->set_running_requests(0);
    (*l.mutable_attributes()->mutable_fields())["trtllm.counters.generate_received"].set_number_value(99);
    launcher.setLoad(l);
    ControlConfig config;
    config.loadCacheTtl = 300ms;
    start(true, config);

    // Two streams in flight, one finished.
    auto const done = host.generate(makeRequest("done", 3, 1));
    ASSERT_TRUE(done.status.ok());
    grpc::ClientContext c1;
    grpc::ClientContext c2;
    auto r1 = host.inference->Generate(&c1, makeRequest("long-1", 1000000, 1));
    auto r2 = host.inference->Generate(&c2, makeRequest("long-2", 1000000, 1));
    oe::GenerateResponse m;
    ASSERT_TRUE(r1->Read(&m));
    ASSERT_TRUE(r2->Read(&m));

    auto info = load();
    EXPECT_EQ(info.instance_id(), "inst-1");
    EXPECT_EQ(info.running_requests(), 2U);
    EXPECT_EQ(info.used_kv_blocks(), 5U);
    EXPECT_EQ(info.total_kv_blocks(), 100U);
    ASSERT_EQ(info.ranks_size(), 1);
    EXPECT_EQ(info.ranks(0).running_requests(), 2U);
    EXPECT_GT(info.timestamp_unix_nanos(), 0U);
    auto const& a = info.attributes().fields();
    ASSERT_EQ(a.size(), 2U);
    // Reconciled with the host's own counters and with what the client sent.
    EXPECT_EQ(a.at("trtllm.counters.generate_received").number_value(), 3.0);
    EXPECT_EQ(a.at("trtllm.counters.generate_accepted").number_value(), 3.0);
    EXPECT_EQ(host.runtime->getCounters().received.load(), 3U);
    EXPECT_EQ(load(false).ranks_size(), 0);
    EXPECT_EQ(launcher.getLoadCalls.load(), 1) << "calls within loadCacheTtl share one launcher query";
    std::this_thread::sleep_for(400ms);
    (void) load();
    EXPECT_EQ(launcher.getLoadCalls.load(), 2);

    c1.TryCancel();
    c2.TryCancel();
    while (r1->Read(&m))
    {
    }
    while (r2->Read(&m))
    {
    }
    (void) r1->Finish();
    (void) r2->Finish();
    EXPECT_TRUE(HostHarness::waitFor(
        [&]
        {
            std::this_thread::sleep_for(310ms); // past the cache
            return load().running_requests() == 0;
        }));
}

TEST_F(ControlTest, GetLoadKeepsTheLaunchersUnavailable)
{
    launcher.setLoad(oe::LoadInfo(),
        grpc::Status(grpc::StatusCode::UNAVAILABLE, "KV occupancy is enabled but no load snapshot is available"));
    start();
    grpc::Status status;
    (void) load(true, &status);
    EXPECT_EQ(status.error_code(), grpc::StatusCode::UNAVAILABLE);
    EXPECT_EQ(status.error_message(), "KV occupancy is enabled but no load snapshot is available");
}

TEST_F(ControlTest, AbortLowersTheInFlightCount)
{
    start();
    grpc::ClientContext ctx;
    auto reader = host.inference->Generate(&ctx, makeRequest("abort-me", 1000000, 1));
    oe::GenerateResponse m;
    ASSERT_TRUE(reader->Read(&m));
    EXPECT_EQ(load().running_requests(), 1U);

    oe::AbortRequest req;
    req.set_request_id("abort-me");
    oe::AbortResponse resp;
    ASSERT_TRUE(call(&oe::Control::Stub::Abort, req, resp).ok());
    EXPECT_EQ(resp.status(), oe::ABORT_STATUS_ABORTED);
    EXPECT_EQ(resp.message(), "abort-me");
    oe::GenerateResponse last;
    while (reader->Read(&m))
    {
        last = m;
    }
    EXPECT_TRUE(reader->Finish().ok());
    ASSERT_TRUE(last.has_finished());
    EXPECT_EQ(last.finished().reason(), oe::FINISH_REASON_CANCELLED);
    EXPECT_TRUE(HostHarness::waitFor([&] { return host.runtime->getTable().size() == 0; }));
    EXPECT_EQ(host.rank0->cancels().size(), 1U);
    EXPECT_EQ(host.runtime->getCounters().abortsControl.load(), 1U);

    // Finished and unknown ids are not errors.
    ASSERT_TRUE(call(&oe::Control::Stub::Abort, req, resp).ok());
    EXPECT_EQ(resp.status(), oe::ABORT_STATUS_ALREADY_FINISHED);
    req.set_request_id("never-seen");
    ASSERT_TRUE(call(&oe::Control::Stub::Abort, req, resp).ok());
    EXPECT_EQ(resp.status(), oe::ABORT_STATUS_ALREADY_FINISHED);
}

TEST_F(ControlTest, AbortAllRequestsAndInvalidTargets)
{
    start();
    std::vector<std::unique_ptr<grpc::ClientContext>> contexts;
    std::vector<std::unique_ptr<grpc::ClientReader<oe::GenerateResponse>>> readers;
    oe::GenerateResponse m;
    for (int i = 0; i < 3; ++i)
    {
        contexts.push_back(std::make_unique<grpc::ClientContext>());
        readers.push_back(
            host.inference->Generate(contexts.back().get(), makeRequest("all-" + std::to_string(i), 1000000, 1)));
        ASSERT_TRUE(readers.back()->Read(&m));
    }
    oe::AbortRequest req;
    req.mutable_all_requests();
    oe::AbortResponse resp;
    ASSERT_TRUE(call(&oe::Control::Stub::Abort, req, resp).ok());
    EXPECT_EQ(resp.status(), oe::ABORT_STATUS_ABORTED);
    EXPECT_EQ(resp.message(), "aborted 3 request(s)");
    for (auto& r : readers)
    {
        while (r->Read(&m))
        {
        }
        EXPECT_TRUE(r->Finish().ok());
    }
    EXPECT_TRUE(HostHarness::waitFor([&] { return load().running_requests() == 0; }));
    ASSERT_TRUE(call(&oe::Control::Stub::Abort, req, resp).ok());
    EXPECT_EQ(resp.status(), oe::ABORT_STATUS_ALREADY_FINISHED);
    EXPECT_EQ(resp.message(), "aborted 0 request(s)");

    oe::AbortRequest session;
    session.mutable_kv_session();
    auto s = call(&oe::Control::Stub::Abort, session, resp);
    EXPECT_EQ(s.error_code(), grpc::StatusCode::UNIMPLEMENTED);
    EXPECT_EQ(s.error_message(), "aborting by kv_session is not supported; abort by request_id");
    s = call(&oe::Control::Stub::Abort, oe::AbortRequest(), resp);
    EXPECT_EQ(s.error_code(), grpc::StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(s.error_message(), "AbortRequest has no target set");
}

TEST_F(ControlTest, LoraAndKvEventSubscriptionAreUnimplemented)
{
    oe::GetKvEventSourcesResponse sources;
    sources.add_sources()->set_topic("kv@0");
    launcher.setKvSources(sources);
    start();
    std::string const lora
        = "LoRA is not supported: the engine was started without lora_config or with several serve frontends";
    oe::LoadLoraResponse loadResp;
    auto s = call(&oe::Control::Stub::LoadLora, oe::LoadLoraRequest(), loadResp);
    EXPECT_EQ(s.error_code(), grpc::StatusCode::UNIMPLEMENTED);
    EXPECT_EQ(s.error_message(), lora);
    oe::UnloadLoraResponse unloadResp;
    s = call(&oe::Control::Stub::UnloadLora, oe::UnloadLoraRequest(), unloadResp);
    EXPECT_EQ(s.error_code(), grpc::StatusCode::UNIMPLEMENTED);
    oe::ListLorasResponse listResp;
    s = call(&oe::Control::Stub::ListLoras, oe::ListLorasRequest(), listResp);
    EXPECT_EQ(s.error_code(), grpc::StatusCode::UNIMPLEMENTED);
    EXPECT_EQ(s.error_message(), lora);

    grpc::ClientContext ctx;
    auto reader = host.controlStub->SubscribeKvEvents(&ctx, oe::SubscribeKvEventsRequest());
    oe::SubscribeKvEventsResponse event;
    EXPECT_FALSE(reader->Read(&event));
    s = reader->Finish();
    EXPECT_EQ(s.error_code(), grpc::StatusCode::UNIMPLEMENTED);
    EXPECT_EQ(s.error_message(),
        "SubscribeKvEvents is not implemented; use GetKvEventSources and subscribe directly over ZMQ");

    oe::GetKvEventSourcesResponse forwarded;
    ASSERT_TRUE(call(&oe::Control::Stub::GetKvEventSources, oe::GetKvEventSourcesRequest(), forwarded).ok());
    ASSERT_EQ(forwarded.sources_size(), 1);
    EXPECT_EQ(forwarded.sources(0).topic(), "kv@0");
}

TEST_F(ControlTest, WithoutLauncherOnlyLocalAnswers)
{
    start(/*withLauncher=*/false);
    EXPECT_EQ(host.healthOf("inference"), "SERVING");
    oe::ServerInfo info;
    EXPECT_EQ(call(&oe::Control::Stub::GetServerInfo, oe::GetServerInfoRequest(), info).error_code(),
        grpc::StatusCode::UNAVAILABLE);
    auto const l = load();
    EXPECT_EQ(l.running_requests(), 0U);
    EXPECT_EQ(l.attributes().fields().size(), 2U);
    EXPECT_EQ(controlHealth().state(), oe::HEALTH_STATE_READY);
}

TEST_F(ControlTest, GenerateMetadataReachesTheEncoder)
{
    start();
    auto const r = host.generate(makeRequest("md", 2, 1), {{"traceparent", "00-abc-01"}, {"tracestate", "k=v"}});
    ASSERT_TRUE(r.status.ok());
    auto const md = host.lastMetadata();
    std::map<std::string, std::string> seen(md.begin(), md.end());
    EXPECT_EQ(seen["traceparent"], "00-abc-01");
    EXPECT_EQ(seen["tracestate"], "k=v");
}

TEST_F(ControlTest, ShutdownCancelsForwardedCalls)
{
    launcher.slowMs = 3000;
    launcher.healthMode = t::FakeLauncher::HealthMode::kSlow;
    ControlConfig config;
    config.monitorTimeout = 5000ms;
    config.launcherEndpoint = launcher.endpoint();
    host.start(config);
    std::thread ticker([&] { host.plane->monitorTick(); });
    std::this_thread::sleep_for(200ms);
    auto const t0 = std::chrono::steady_clock::now();
    host.plane->shutdown();
    ticker.join();
    EXPECT_LT(std::chrono::steady_clock::now() - t0, 2500ms);
}

} // namespace
