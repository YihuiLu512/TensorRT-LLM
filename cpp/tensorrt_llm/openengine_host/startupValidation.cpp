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

#include "tensorrt_llm/openengine_host/startupValidation.h"

#include "tensorrt_llm/openengine_host/hmacFrame.h"
#include "tensorrt_llm/openengine_host/requestBuilder.h"

#include "openengine/v1/generation.pb.h"
#include "trtllm/private/v1/cpp_host_support.pb.h"

#include <nlohmann/json.hpp>

#include <sstream>
#include <stdexcept>

namespace tensorrt_llm::oehost
{

// Defined in the file CMake generates from the startup request set.
extern char const* const kBuiltinStartupRequests;

namespace
{

namespace priv = trtllm::private_::v1;

//! Called as a generic unary method (ValidateCall): grpc_cpp_plugin emits `namespace trtllm::private` for this
//! package, which does not compile, so only the message classes are generated.
using Verdict = priv::ValidateRequestBytesResponse;

std::string describeDifferences(priv::ValidateRequestBytesResponse const& r)
{
    std::string out;
    for (int i = 0; i < r.differences_size() && i < 3; ++i)
    {
        auto const& d = r.differences(i);
        out += (i == 0 ? "" : "; ") + d.path() + " expected " + d.expected() + " actual " + d.actual();
    }
    if (r.differences_size() > 3)
    {
        out += "; +" + std::to_string(r.differences_size() - 3) + " more";
    }
    return out;
}

} // namespace

std::string const& builtinStartupRequests()
{
    static std::string const text(kBuiltinStartupRequests);
    return text;
}

std::string base64Decode(std::string const& text)
{
    std::string out;
    std::uint32_t acc = 0;
    int bits = 0;
    for (char const c : text)
    {
        int value = -1;
        if (c >= 'A' && c <= 'Z')
        {
            value = c - 'A';
        }
        else if (c >= 'a' && c <= 'z')
        {
            value = c - 'a' + 26;
        }
        else if (c >= '0' && c <= '9')
        {
            value = c - '0' + 52;
        }
        else if (c == '+')
        {
            value = 62;
        }
        else if (c == '/')
        {
            value = 63;
        }
        else if (c == '=')
        {
            break;
        }
        else
        {
            throw std::invalid_argument("invalid base64 character");
        }
        acc = (acc << 6) | static_cast<std::uint32_t>(value);
        bits += 6;
        if (bits >= 8)
        {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

StartupValidationResult validateWithLauncher(RequestBuilder const& builder, HmacFrame const& frame,
    ValidateCall const& validate, std::string const& jsonl, std::chrono::milliseconds callTimeout,
    std::chrono::milliseconds deadline)
{
    auto const end = std::chrono::system_clock::now() + deadline;
    StartupValidationResult result;
    std::istringstream lines(jsonl);
    std::string line;
    std::size_t lineNo = 0;
    while (std::getline(lines, line))
    {
        ++lineNo;
        if (line.find_first_not_of(" \t\r") == std::string::npos)
        {
            continue;
        }
        auto const entry = nlohmann::json::parse(line);
        std::string const name = entry.value("name", "line " + std::to_string(lineNo));
        priv::ValidateRequestBytesRequest call;
        if (!call.mutable_request()->ParseFromString(base64Decode(entry.at("request_b64").get<std::string>())))
        {
            throw std::runtime_error("startup request '" + name + "' is not a GenerateRequest");
        }
        RequestMetadata metadata;
        for (auto const& kv : entry.value("metadata", nlohmann::json::array()))
        {
            metadata.emplace_back(kv.at(0).get<std::string>(), kv.at(1).get<std::string>());
            auto* m = call.add_metadata();
            m->set_key(metadata.back().first);
            m->set_value(metadata.back().second);
        }
        ++result.total;
        auto const built = builder.build(call.request(), builder.clientIdFor(lineNo), metadata);
        if (built.status.ok())
        {
            call.set_frame(frame.seal(built.frame));
        }
        auto const callDeadline = std::min(end, std::chrono::system_clock::now() + callTimeout);
        priv::ValidateRequestBytesResponse response;
        std::string reply;
        std::string error;
        int code = validate(call.SerializeAsString(),
            std::chrono::duration_cast<std::chrono::nanoseconds>(callDeadline.time_since_epoch()).count(), reply,
            error);
        if (code == 0 && !response.ParseFromString(reply))
        {
            code = 13; // INTERNAL, as a client stub reports an unparsable reply
            error = "the ValidateRequestBytes reply could not be parsed";
        }
        if (code != 0)
        {
            result.failures.push_back(name + ": ValidateRequestBytes failed (" + std::to_string(code) + "): " + error);
            if (std::chrono::system_clock::now() >= end)
            {
                result.failures.push_back("deadline reached after " + std::to_string(result.total) + " requests");
                return result;
            }
            continue;
        }
        if (built.status.ok() && response.verdict() == Verdict::VERDICT_EQUAL)
        {
            ++result.equal;
        }
        else if (!built.status.ok() && response.verdict() == Verdict::VERDICT_REFERENCE_REJECTED
            && response.reference_status_code() == static_cast<int>(built.status.error_code()))
        {
            ++result.bothRejected;
        }
        else
        {
            std::string reason = Verdict::Verdict_Name(response.verdict());
            if (!built.status.ok())
            {
                reason += " (this host rejected with " + std::to_string(built.status.error_code()) + ": "
                    + built.status.error_message() + ")";
            }
            if (response.verdict() == Verdict::VERDICT_REFERENCE_REJECTED)
            {
                reason += " (Python host: " + std::to_string(response.reference_status_code()) + ": "
                    + response.reference_status_message() + ")";
            }
            if (!response.detail().empty())
            {
                reason += " " + response.detail();
            }
            if (response.differences_size() > 0)
            {
                reason += " " + describeDifferences(response);
            }
            result.failures.push_back(name + ": " + reason);
        }
    }
    return result;
}

} // namespace tensorrt_llm::oehost
