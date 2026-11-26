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

#include <nlohmann/json.hpp>

#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <unistd.h>

namespace tensorrt_llm::oehost
{

namespace
{

constexpr char const* kAttachInfoEnv = "TLLM_EXECUTOR_ATTACH_INFO";
constexpr char const* kFrontendIdEnv = "TLLM_EXECUTOR_FRONTEND_ID";
constexpr char const* kReadyFdEnv = "TLLM_FRONTEND_READY_FD";

std::string hexToBytes(std::string const& hex, char const* field)
{
    auto const nibble = [](char c) -> int
    {
        constexpr int kTen = 10;
        if (c >= '0' && c <= '9')
        {
            return c - '0';
        }
        if (c >= 'a' && c <= 'f')
        {
            return c - 'a' + kTen;
        }
        if (c >= 'A' && c <= 'F')
        {
            return c - 'A' + kTen;
        }
        return -1;
    };
    if (hex.empty() || hex.size() % 2 != 0)
    {
        throw AttachError(std::string(field) + ": expected non-empty hex with an even length");
    }
    std::string out;
    out.reserve(hex.size() / 2);
    for (std::size_t i = 0; i < hex.size(); i += 2)
    {
        int const hi = nibble(hex[i]);
        int const lo = nibble(hex[i + 1]);
        if (hi < 0 || lo < 0)
        {
            throw AttachError(std::string(field) + ": not hex");
        }
        out.push_back(static_cast<char>((hi << 4) | lo));
    }
    return out;
}

std::string requiredString(nlohmann::json const& j, char const* field)
{
    auto const it = j.find(field);
    if (it == j.end() || !it->is_string() || it->get<std::string>().empty())
    {
        throw AttachError(std::string(field) + ": missing or not a non-empty string");
    }
    return it->get<std::string>();
}

int parseInt(std::string_view text, char const* what)
{
    int v = 0;
    auto const [end, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
    if (ec != std::errc() || end != text.data() + text.size() || text.empty())
    {
        throw AttachError(std::string(what) + ": not an integer: '" + std::string(text) + "'");
    }
    return v;
}

} // namespace

AttachConfig parseAttachInfo(std::string_view attachJson, std::string_view frontendId)
{
    nlohmann::json j;
    try
    {
        j = nlohmann::json::parse(attachJson);
    }
    catch (nlohmann::json::exception const& e)
    {
        throw AttachError(std::string(kAttachInfoEnv) + ": invalid JSON: " + e.what());
    }
    if (!j.is_object())
    {
        throw AttachError(std::string(kAttachInfoEnv) + ": not a JSON object");
    }
    if (requiredString(j, "mode") != "classic")
    {
        throw AttachError("mode: only the classic IPC executor path is supported");
    }
    AttachConfig c;
    c.requestAddr = requiredString(j, "request_addr");
    auto const lanes = j.find("result_addrs");
    if (lanes == j.end() || !lanes->is_array() || lanes->size() < 2)
    {
        throw AttachError("result_addrs: missing or fewer than two lanes");
    }
    for (auto const& a : *lanes)
    {
        if (!a.is_string() || a.get<std::string>().empty())
        {
            throw AttachError("result_addrs: every lane must be a non-empty string");
        }
        c.resultAddrs.push_back(a.get<std::string>());
    }
    c.hmacKey = hexToBytes(requiredString(j, "hmac_key"), "hmac_key");
    auto const world = j.find("model_world_size");
    if (world == j.end() || !world->is_number_integer() || world->get<int>() < 1)
    {
        throw AttachError("model_world_size: missing or not a positive integer");
    }
    c.modelWorldSize = world->get<int>();
    if (auto const rpc = j.find("rpc_addr"); rpc != j.end() && !rpc->is_null())
    {
        c.rpcAddr = requiredString(j, "rpc_addr");
        c.rpcHmacKey = hexToBytes(requiredString(j, "rpc_hmac_key"), "rpc_hmac_key");
    }
    c.frontendId = parseInt(frontendId, kFrontendIdEnv);
    if (c.frontendId <= 0 || static_cast<std::size_t>(c.frontendId) >= c.resultAddrs.size())
    {
        throw AttachError(std::string(kFrontendIdEnv) + "=" + std::to_string(c.frontendId) + " outside 1.."
            + std::to_string(c.resultAddrs.size() - 1) + " (frontend 0 is the launcher)");
    }
    return c;
}

AttachConfig attachConfigFromEnvironment()
{
    char const* info = std::getenv(kAttachInfoEnv);
    if (info == nullptr)
    {
        throw AttachError(std::string(kAttachInfoEnv) + " is not set");
    }
    std::string const json(info);
    // Consumed: the HMAC keys must not leak into child processes.
    ::unsetenv(kAttachInfoEnv);
    char const* id = std::getenv(kFrontendIdEnv);
    if (id == nullptr)
    {
        throw AttachError(std::string(kFrontendIdEnv) + " is not set");
    }
    return parseAttachInfo(json, id);
}

int takeReadyFd()
{
    char const* v = std::getenv(kReadyFdEnv);
    if (v == nullptr)
    {
        return -1;
    }
    std::string const text(v);
    ::unsetenv(kReadyFdEnv);
    return parseInt(text, kReadyFdEnv);
}

bool signalReady(int fd) noexcept
{
    if (fd < 0)
    {
        return true;
    }
    char const ready = 'R';
    ssize_t n = -1;
    do
    {
        n = ::write(fd, &ready, 1);
    } while (n < 0 && errno == EINTR);
    ::close(fd);
    return n == 1;
}

} // namespace tensorrt_llm::oehost
