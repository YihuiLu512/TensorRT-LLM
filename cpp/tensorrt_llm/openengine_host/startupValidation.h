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

//! Startup validation (D-04 step 4): before signalling READY the host builds a fixed set of requests, signs each frame
//! with the executor's request key and asks the launcher (trtllm.private.v1.CppHostSupport/ValidateRequestBytes)
//! whether the frame equals what the Python host would send for the same request. A request passes when the
//! verdict is VERDICT_EQUAL, or when both hosts reject it with the same status code. Any other outcome keeps the host
//! from becoming ready.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace tensorrt_llm::oehost
{

class HmacFrame;
class RequestBuilder;

//! The request set compiled into the host (tests/unittest/grpc/openengine/d1_corpus/w5_startup_requests.jsonl): one
//! JSON object per line with request_b64 (serialized GenerateRequest), metadata ([[key, value], ...]) and name.
[[nodiscard]] std::string const& builtinStartupRequests();

struct StartupValidationResult
{
    std::size_t total = 0;
    std::size_t equal = 0;             //!< VERDICT_EQUAL.
    std::size_t bothRejected = 0;      //!< Rejected by both hosts with the same status code.
    std::vector<std::string> failures; //!< "<name>: <reason>" for every request that did not pass.

    [[nodiscard]] bool ok() const noexcept
    {
        return total > 0 && failures.empty();
    }
};

//! One blocking ValidateRequestBytes call to the launcher: serialized request in, the call's gRPC status code out
//! (0: OK, reply holds the serialized response; otherwise error holds the message). deadlineUnixNs bounds the call.
using ValidateCall = std::function<int(
    std::string const& request, std::int64_t deadlineUnixNs, std::string& reply, std::string& error)>;

//! The full method name of ValidateRequestBytes (for a generic unary call).
inline constexpr char const* kValidateRequestBytesMethod = "/trtllm.private.v1.CppHostSupport/ValidateRequestBytes";

//! Validates every request of jsonl against the launcher through call. deadline bounds the whole run; each call
//! gets at most callTimeout. Throws std::runtime_error for a malformed jsonl line.
[[nodiscard]] StartupValidationResult validateWithLauncher(RequestBuilder const& builder, HmacFrame const& frame,
    ValidateCall const& call, std::string const& jsonl,
    std::chrono::milliseconds callTimeout = std::chrono::milliseconds{30000},
    std::chrono::milliseconds deadline = std::chrono::milliseconds{120000});

//! Standard base64 (RFC 4648, padding optional). Throws std::invalid_argument on other characters.
[[nodiscard]] std::string base64Decode(std::string const& text);

} // namespace tensorrt_llm::oehost
