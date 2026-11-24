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

// Who applies the capability profile. The core publishes an adapter's ServerInfo / ModelInfo exactly as the adapter
// returns them (CoreControl over an EngineControlFn), whatever the adapter declares. The TRT-LLM adapter's side of
// Control (LauncherControl, here through the in-process ControlPlane and a scripted launcher) applies profile v1
// exactly once: what a client receives equals the launcher's declaration passed through rewriteModelInfo /
// rewriteServerInfo, field for field.

#include "fakeLauncher.h"
#include "hostHarness.h"

#include "tensorrt_llm/openengine_host/capability.h"
#include "tensorrt_llm/openengine_host/coreControl.h"
#include "tensorrt_llm/openengine_host/hostServices.h"
#include "tensorrt_llm/openengine_host/oehost_adapter.h"

#include "openengine/v1/openengine.grpc.pb.h"

#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/io/zero_copy_stream_impl_lite.h>
#include <google/protobuf/struct.pb.h>
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>

#include <chrono>
#include <memory>
#include <string>

namespace
{

using namespace tensorrt_llm::oehost;
namespace t = tensorrt_llm::oehost::test;
namespace oe = openengine::v1;
using namespace std::chrono_literals;

//! Deterministic wire bytes (map entries sorted), so two equal messages compare equal byte for byte.
std::string canonical(google::protobuf::Message const& m)
{
    std::string bytes;
    bool ok = false;
    {
        google::protobuf::io::StringOutputStream stream(&bytes);
        google::protobuf::io::CodedOutputStream out(&stream);
        out.SetSerializationDeterministic(true);
        ok = m.SerializeToCodedStream(&out);
    }
    return ok ? bytes : std::string("<serialization failed>");
}

//! A declaration that profile v1 would narrow everywhere: every capability on, a field the profile clears, and
//! Struct keys the profile does not list.
oe::ModelInfo richModelInfo()
{
    oe::ModelInfo m;
    m.set_model_id("m");
    m.set_served_model_name("served-m");
    m.set_supports_token_ids_input(true);
    m.set_supports_text_input(true);
    m.set_supports_lora(true);
    m.set_supports_multimodal(true);
    m.set_max_context_length(8192);
    m.set_max_output_tokens(2048);
    auto& g = *m.mutable_generation();
    g.mutable_output_logprobs()->set_supported(true);
    g.mutable_output_logprobs()->add_candidate_selection_modes(oe::CANDIDATE_TOKEN_SELECTION_MODE_TOP_N);
    g.mutable_output_logprobs()->set_max_top_n(20);
    g.mutable_prompt_logprobs()->set_supported(true);
    g.mutable_prompt_logprobs()->set_max_top_n(5);
    g.mutable_guided_decoding()->set_supported(true);
    g.mutable_guided_decoding()->add_modes(oe::GUIDED_DECODING_MODE_JSON_SCHEMA);
    g.set_max_num_sequences(8);
    g.set_supports_priority(true);
    g.set_supports_stop_in_output(true);
    g.set_supports_cache_salt(true);
    g.set_supports_prefix_cache_bypass(true);
    auto& extra = *m.mutable_extra()->mutable_fields();
    extra["trtllm.stopping.stop_text"].set_bool_value(true);
    extra["trtllm.request.kv_hints"].set_bool_value(true);
    extra["trtllm_image_routing_version"].set_number_value(2);
    extra["glm5.engine_build"].set_string_value("b1");
    return m;
}

oe::ServerInfo richServerInfo()
{
    oe::ServerInfo s;
    s.set_engine_name("glm5_serve");
    s.set_engine_version("1.0");
    s.set_instance_id("inst-1");
    s.add_supported_models("served-m");
    s.mutable_capacity()->set_max_running_requests(64);
    s.mutable_capacity()->set_max_loras(4);
    s.mutable_kv_connector()->set_enabled(true);
    auto& extra = *s.mutable_extra()->mutable_fields();
    extra["trtllm.conventions_version"].set_string_value("v1");
    extra["trtllm_supports_dp_rank_targeting"].set_bool_value(true);
    extra["glm5.engine_build"].set_string_value("b1");
    return s;
}

//! The core alone, over an engine that answers GetServerInfo / GetModelInfo with fixed declarations.
class CorePassthrough : public ::testing::Test
{
protected:
    void SetUp() override
    {
        EngineControlFn engine = [this](std::string_view method, std::string, std::int64_t,
                                     std::function<void(int, std::string, std::string)> done)
        {
            if (method == OEH_CONTROL_GET_SERVER_INFO)
            {
                done(0, serverInfo.SerializeAsString(), "");
                return true;
            }
            if (method == OEH_CONTROL_GET_MODEL_INFO)
            {
                done(0, modelInfo.SerializeAsString(), "");
                return true;
            }
            return false;
        };
        core = std::make_unique<CoreControl>(CoreControlConfig{}, nullptr, std::move(engine));
        services = std::make_unique<HostServices>(nullptr, core->service());
        core->bind(services.get());
        int const port = services->start("127.0.0.1:0");
        stub = oe::Control::NewStub(
            grpc::CreateChannel("127.0.0.1:" + std::to_string(port), grpc::InsecureChannelCredentials()));
    }

    void TearDown() override
    {
        core->shutdown();
        services->shutdown(2000ms);
    }

    template <typename Req, typename Resp, typename Call>
    grpc::Status call(Call method, Req const& req, Resp& resp)
    {
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + 10s);
        return ((*stub).*method)(&ctx, req, &resp);
    }

    oe::ModelInfo modelInfo = richModelInfo();
    oe::ServerInfo serverInfo = richServerInfo();
    std::unique_ptr<CoreControl> core;
    std::unique_ptr<HostServices> services;
    std::unique_ptr<oe::Control::Stub> stub;
};

TEST_F(CorePassthrough, ModelInfoIsTheAdaptersDeclaration)
{
    oe::ModelInfo info;
    auto const status = call(&oe::Control::Stub::GetModelInfo, oe::GetModelInfoRequest(), info);
    ASSERT_TRUE(status.ok()) << status.error_message();
    EXPECT_EQ(canonical(modelInfo), canonical(info)) << "expected:\n"
                                                     << modelInfo.DebugString() << "got:\n"
                                                     << info.DebugString();
    EXPECT_TRUE(info.generation().output_logprobs().supported());
    EXPECT_EQ(info.generation().output_logprobs().max_top_n(), 20U);
    EXPECT_TRUE(info.generation().guided_decoding().supported());
    EXPECT_EQ(info.generation().max_num_sequences(), 8U);
    EXPECT_TRUE(info.generation().supports_priority());
    EXPECT_EQ(info.max_output_tokens(), 2048U);
    EXPECT_EQ(info.extra().fields().count("glm5.engine_build"), 1U);
}

TEST_F(CorePassthrough, ServerInfoIsTheAdaptersDeclaration)
{
    oe::ServerInfo info;
    auto const status = call(&oe::Control::Stub::GetServerInfo, oe::GetServerInfoRequest(), info);
    ASSERT_TRUE(status.ok()) << status.error_message();
    EXPECT_EQ(canonical(serverInfo), canonical(info)) << "expected:\n"
                                                      << serverInfo.DebugString() << "got:\n"
                                                      << info.DebugString();
    EXPECT_EQ(info.capacity().max_loras(), 4U);
    EXPECT_TRUE(info.has_kv_connector());
    EXPECT_EQ(info.extra().fields().count("glm5.engine_build"), 1U);
}

//! The TRT-LLM adapter's Control side in front of a scripted launcher: profile v1, applied once.
class TrtllmProfile : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ControlConfig config;
        config.launcherEndpoint = launcher.endpoint();
        config.probeModel = "probe-model";
        host.start(config);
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

    t::FakeLauncher launcher;
    t::HostHarness host;
};

TEST_F(TrtllmProfile, ModelInfoIsTheLaunchersDeclarationRewrittenOnce)
{
    auto const declared = richModelInfo();
    launcher.setModelInfo(declared);
    oe::ModelInfo info;
    auto const status = call(&oe::Control::Stub::GetModelInfo, oe::GetModelInfoRequest(), info);
    ASSERT_TRUE(status.ok()) << status.error_message();
    auto expected = declared;
    rewriteModelInfo(expected);
    EXPECT_EQ(canonical(expected), canonical(info)) << "expected:\n"
                                                    << expected.DebugString() << "got:\n"
                                                    << info.DebugString();
    EXPECT_FALSE(info.generation().output_logprobs().supported());
    EXPECT_EQ(info.generation().max_num_sequences(), 1U);
    EXPECT_EQ(info.extra().fields().count("glm5.engine_build"), 0U);
}

TEST_F(TrtllmProfile, ServerInfoIsTheLaunchersDeclarationRewrittenOnce)
{
    auto const declared = richServerInfo();
    launcher.setServerInfo(declared);
    oe::ServerInfo info;
    auto const status = call(&oe::Control::Stub::GetServerInfo, oe::GetServerInfoRequest(), info);
    ASSERT_TRUE(status.ok()) << status.error_message();
    auto expected = declared;
    rewriteServerInfo(expected);
    EXPECT_EQ(canonical(expected), canonical(info)) << "expected:\n"
                                                    << expected.DebugString() << "got:\n"
                                                    << info.DebugString();
    EXPECT_FALSE(info.capacity().has_max_loras());
    EXPECT_FALSE(info.has_kv_connector());
}

} // namespace
