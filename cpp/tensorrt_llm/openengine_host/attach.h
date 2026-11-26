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

//! Attach configuration of a multi-frontend "classic" executor frontend (tensorrt_llm/executor/proxy.py
//! multi_frontend_attach_info), passed by the launcher in TLLM_EXECUTOR_ATTACH_INFO.

#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tensorrt_llm::oehost
{

class AttachError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

struct AttachConfig
{
    std::string requestAddr;              //!< rank0 request PULL socket; frontends PUSH-connect.
    std::vector<std::string> resultAddrs; //!< Result lanes of every frontend; this frontend binds its own.
    std::string hmacKey;                  //!< Raw key bytes for request and result frames.
    std::string rpcAddr;                  //!< rank0 RPC ROUTER (stats, KV events); empty when absent.
    std::string rpcHmacKey;               //!< Raw key bytes for rpcAddr (a different key).
    int modelWorldSize = 1;
    int frontendId = 0;                   //!< From TLLM_EXECUTOR_FRONTEND_ID; 0 < frontendId < resultAddrs.size().

    //! The result lane this frontend binds.
    [[nodiscard]] std::string const& resultAddr() const
    {
        return resultAddrs.at(static_cast<std::size_t>(frontendId));
    }
};

//! Parses the attach JSON and the frontend id text. Throws AttachError naming the offending field.
[[nodiscard]] AttachConfig parseAttachInfo(std::string_view attachJson, std::string_view frontendId);

//! Reads TLLM_EXECUTOR_ATTACH_INFO and TLLM_EXECUTOR_FRONTEND_ID, then removes TLLM_EXECUTOR_ATTACH_INFO from the
//! environment (it carries the HMAC keys). Must run before any other thread starts. Throws AttachError.
[[nodiscard]] AttachConfig attachConfigFromEnvironment();

//! Reads and removes TLLM_FRONTEND_READY_FD; -1 when unset. Throws AttachError when it is not a number.
[[nodiscard]] int takeReadyFd();

//! Writes the READY byte ('R') to fd and closes it; false when the write fails. No-op returning true for fd < 0.
bool signalReady(int fd) noexcept;

} // namespace tensorrt_llm::oehost
