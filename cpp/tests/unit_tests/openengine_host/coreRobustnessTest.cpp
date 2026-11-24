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

// Shutdown and engine-loss orderings of the core host: calls that arrive while the host stops, and an engine that
// dies between the checks of a Generate call and its submission.

#include "tensorrt_llm/openengine_host/coreControl.h"
#include "tensorrt_llm/openengine_host/hostServices.h"

#include "openengine/v1/openengine.grpc.pb.h"

#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>

#include <chrono>
#include <memory>
#include <string>

namespace
{

using namespace tensorrt_llm::oehost;
namespace oe = openengine::v1;
using namespace std::chrono_literals;

std::unique_ptr<oe::Control::Stub> controlStub(int port)
{
    return oe::Control::NewStub(
        grpc::CreateChannel("127.0.0.1:" + std::to_string(port), grpc::InsecureChannelCredentials()));
}

// A Health call with the inference probe that arrives after CoreControl::shutdown() (the host's controlStop, before
// the server stops) gets a DEGRADED probe check and starts no probe thread; destroying the control plane afterwards
// must not find a thread left to join.
TEST(CoreControlShutdown, ProbeAfterShutdownStartsNoThread)
{
    auto core = std::make_unique<CoreControl>(CoreControlConfig{}, nullptr, EngineControlFn{});
    HostServices services(nullptr, core->service());
    core->bind(&services);
    int const port = services.start("127.0.0.1:0");
    core->setReady(true);
    core->shutdown();
    auto stub = controlStub(port);
    for (int i = 0; i < 3; ++i)
    {
        oe::HealthRequest request;
        request.set_include_inference_probe(true);
        oe::HealthResponse response;
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + 10s);
        auto const status = stub->Health(&ctx, request, &response);
        ASSERT_TRUE(status.ok()) << status.error_message();
        bool found = false;
        for (auto const& c : response.checks())
        {
            if (c.name() == "inference_probe")
            {
                found = true;
                EXPECT_EQ(c.state(), oe::HEALTH_STATE_DEGRADED);
                EXPECT_EQ(c.message(), "trtllm-openengine-host is shutting down");
            }
        }
        EXPECT_TRUE(found);
    }
    services.shutdown(2000ms);
    core.reset(); // would std::terminate on a probe thread started after shutdown()
}

} // namespace
