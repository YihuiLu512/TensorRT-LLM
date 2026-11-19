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

#include "tensorrt_llm/openengine_host/attach.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <unistd.h>

using tensorrt_llm::oehost::AttachError;
using tensorrt_llm::oehost::parseAttachInfo;

namespace
{

// Shape of GenerationExecutorProxy.multi_frontend_attach_info() (tensorrt_llm/executor/proxy.py).
constexpr char const* kInfo = R"({"mode": "classic", "request_addr": "ipc:///tmp/x/request.sock",
 "result_addrs": ["ipc:///tmp/x/result_0.sock", "ipc:///tmp/x/result_1.sock"],
 "hmac_key": "00ff10", "model_world_size": 4, "rpc_addr": "ipc:///tmp/x/rpc.sock", "rpc_hmac_key": "AbCd"})";

std::string replaced(std::string s, std::string const& from, std::string const& to)
{
    auto const pos = s.find(from);
    EXPECT_NE(pos, std::string::npos) << from;
    return s.replace(pos, from.size(), to);
}

} // namespace

TEST(AttachInfo, ParsesTheLauncherPayload)
{
    auto const c = parseAttachInfo(kInfo, "1");
    EXPECT_EQ(c.requestAddr, "ipc:///tmp/x/request.sock");
    EXPECT_EQ(c.resultAddr(), "ipc:///tmp/x/result_1.sock");
    EXPECT_EQ(c.hmacKey, std::string("\x00\xff\x10", 3));
    EXPECT_EQ(c.rpcHmacKey, "\xab\xcd");
    EXPECT_EQ(c.modelWorldSize, 4);
    EXPECT_EQ(c.frontendId, 1);
}

TEST(AttachInfo, RejectsBadPayloads)
{
    std::string const info(kInfo);
    EXPECT_THROW((void) parseAttachInfo("not json", "1"), AttachError);
    EXPECT_THROW((void) parseAttachInfo("[]", "1"), AttachError);
    EXPECT_THROW((void) parseAttachInfo(replaced(info, "\"classic\"", "\"ray\""), "1"), AttachError);
    EXPECT_THROW((void) parseAttachInfo(replaced(info, "\"00ff10\"", "\"0g\""), "1"), AttachError);
    EXPECT_THROW(
        (void) parseAttachInfo(replaced(info, "\"model_world_size\": 4", "\"model_world_size\": 0"), "1"), AttachError);
    EXPECT_THROW((void) parseAttachInfo(replaced(info, ", \"ipc:///tmp/x/result_1.sock\"", ""), "1"), AttachError);
    EXPECT_THROW((void) parseAttachInfo(info, "0"), AttachError); // lane 0 belongs to the launcher
    EXPECT_THROW((void) parseAttachInfo(info, "2"), AttachError);
    EXPECT_THROW((void) parseAttachInfo(info, "1x"), AttachError);
    auto const noRpc
        = replaced(replaced(info, "\"rpc_addr\": \"ipc:///tmp/x/rpc.sock\", ", ""), ", \"rpc_hmac_key\": \"AbCd\"", "");
    EXPECT_TRUE(parseAttachInfo(noRpc, "1").rpcAddr.empty());
}

TEST(AttachInfo, EnvironmentIsConsumed)
{
    ::setenv("TLLM_EXECUTOR_ATTACH_INFO", kInfo, 1);
    ::setenv("TLLM_EXECUTOR_FRONTEND_ID", "1", 1);
    int fds[2];
    ASSERT_EQ(::pipe(fds), 0);
    ::setenv("TLLM_FRONTEND_READY_FD", std::to_string(fds[1]).c_str(), 1);
    auto const c = tensorrt_llm::oehost::attachConfigFromEnvironment();
    EXPECT_EQ(c.frontendId, 1);
    EXPECT_EQ(std::getenv("TLLM_EXECUTOR_ATTACH_INFO"), nullptr);
    int const fd = tensorrt_llm::oehost::takeReadyFd();
    EXPECT_EQ(fd, fds[1]);
    EXPECT_EQ(std::getenv("TLLM_FRONTEND_READY_FD"), nullptr);
    EXPECT_TRUE(tensorrt_llm::oehost::signalReady(fd));
    char got = 0;
    EXPECT_EQ(::read(fds[0], &got, 1), 1);
    EXPECT_EQ(got, 'R');
    EXPECT_EQ(::read(fds[0], &got, 1), 0); // write end closed: EOF
    ::close(fds[0]);
    EXPECT_EQ(tensorrt_llm::oehost::takeReadyFd(), -1);
    EXPECT_TRUE(tensorrt_llm::oehost::signalReady(-1));
    ::unsetenv("TLLM_EXECUTOR_FRONTEND_ID");
    EXPECT_THROW((void) tensorrt_llm::oehost::attachConfigFromEnvironment(), AttachError);
}
