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

#include "tensorrt_llm/openengine_host/adapters/null/protoWire.h"

namespace tensorrt_llm::oehost::nulladapter
{

namespace
{

constexpr std::uint32_t kPrompt = 3;
constexpr std::uint32_t kTokenIds = 4;
constexpr std::uint32_t kStopping = 6;
constexpr std::uint32_t kIds = 1;
constexpr std::uint32_t kMaxTokens = 1;
constexpr std::uint32_t kVarint = 0;
constexpr std::uint32_t kLen = 2;

//! Counts TokenIds.ids into count; false when malformed.
bool countIds(std::string_view msg, std::uint32_t& count)
{
    wire::Reader r(msg);
    while (!r.done())
    {
        std::uint32_t field = 0;
        std::uint32_t wt = 0;
        if (!r.key(field, wt))
        {
            return false;
        }
        if (field == kIds && wt == kVarint)
        {
            std::uint64_t v = 0;
            if (!r.varint(v))
            {
                return false;
            }
            ++count;
        }
        else if (field == kIds && wt == kLen)
        {
            std::string_view packed;
            if (!r.bytes(packed))
            {
                return false;
            }
            wire::Reader p(packed);
            while (!p.done())
            {
                std::uint64_t v = 0;
                if (!p.varint(v))
                {
                    return false;
                }
                ++count;
            }
        }
        else if (!r.skip(wt))
        {
            return false;
        }
    }
    return true;
}

bool readStopping(std::string_view msg, WireRequest& out)
{
    wire::Reader r(msg);
    while (!r.done())
    {
        std::uint32_t field = 0;
        std::uint32_t wt = 0;
        if (!r.key(field, wt))
        {
            return false;
        }
        if (field == kMaxTokens && wt == kVarint)
        {
            std::uint64_t v = 0;
            if (!r.varint(v))
            {
                return false;
            }
            out.hasMaxTokens = true;
            out.maxTokens = static_cast<std::uint32_t>(v); // uint32 fields keep the low 32 bits
        }
        else if (!r.skip(wt))
        {
            return false;
        }
    }
    return true;
}

void putVarint(std::string& out, std::uint64_t v)
{
    while (v >= 0x80)
    {
        out.push_back(static_cast<char>((v & 0x7f) | 0x80));
        v >>= 7;
    }
    out.push_back(static_cast<char>(v));
}

void putLen(std::string& out, std::uint32_t field, std::string const& payload)
{
    putVarint(out, (static_cast<std::uint64_t>(field) << 3) | kLen);
    putVarint(out, payload.size());
    out += payload;
}

} // namespace

std::optional<WireRequest> parseGenerateRequest(std::string_view bytes)
{
    WireRequest out;
    wire::Reader r(bytes);
    while (!r.done())
    {
        std::uint32_t field = 0;
        std::uint32_t wt = 0;
        if (!r.key(field, wt))
        {
            return std::nullopt;
        }
        if ((field == kTokenIds || field == kPrompt || field == kStopping) && wt != kLen)
        {
            return std::nullopt; // wrong wire type for a known field: protobuf rejects it as well
        }
        std::string_view payload;
        if (field == kTokenIds)
        {
            if (!r.bytes(payload))
            {
                return std::nullopt;
            }
            if (!out.hasTokenIds)
            {
                out.tokenIds = 0; // a oneof member that follows the other starts empty
            }
            out.hasTokenIds = true;
            if (!countIds(payload, out.tokenIds))
            {
                return std::nullopt;
            }
        }
        else if (field == kPrompt)
        {
            if (!r.bytes(payload))
            {
                return std::nullopt;
            }
            out.hasTokenIds = false;
            out.tokenIds = 0;
        }
        else if (field == kStopping)
        {
            if (!r.bytes(payload) || !readStopping(payload, out))
            {
                return std::nullopt;
            }
        }
        else if (!r.skip(wt))
        {
            return std::nullopt;
        }
    }
    return out;
}

std::string encodeGenerateRequest(
    std::vector<std::uint32_t> const& ids, std::optional<std::uint32_t> maxTokens, bool packed)
{
    std::string tokenIds;
    if (packed)
    {
        std::string values;
        for (auto const v : ids)
        {
            putVarint(values, v);
        }
        if (!ids.empty())
        {
            putLen(tokenIds, kIds, values);
        }
    }
    else
    {
        for (auto const v : ids)
        {
            putVarint(tokenIds, (static_cast<std::uint64_t>(kIds) << 3) | kVarint);
            putVarint(tokenIds, v);
        }
    }
    std::string out;
    putLen(out, kTokenIds, tokenIds);
    if (maxTokens)
    {
        std::string stopping;
        putVarint(stopping, (static_cast<std::uint64_t>(kMaxTokens) << 3) | kVarint);
        putVarint(stopping, *maxTokens);
        putLen(out, kStopping, stopping);
    }
    return out;
}

} // namespace tensorrt_llm::oehost::nulladapter
