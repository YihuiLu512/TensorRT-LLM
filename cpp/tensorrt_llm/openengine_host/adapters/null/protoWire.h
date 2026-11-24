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

//! The few fields of openengine.v1.GenerateRequest the null adapter reads, decoded straight from the protobuf wire
//! format, so that the adapter links neither protobuf nor gRPC (A-6). Field numbers (generation.proto):
//! GenerateRequest { prompt = 3 (oneof input); TokenIds token_ids = 4 (oneof input); StoppingOptions stopping = 6 },
//! TokenIds { repeated uint32 ids = 1 }, StoppingOptions { optional uint32 max_tokens = 1 }. Protobuf parsing rules
//! apply: repeated scalars may be packed or not, embedded messages that occur twice are merged, the last scalar wins,
//! and setting one member of a oneof clears the other. The encoder is for tests.

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tensorrt_llm::oehost::nulladapter
{

struct WireRequest
{
    bool hasTokenIds = false;   //!< The input oneof holds token_ids.
    std::uint32_t tokenIds = 0; //!< Number of token_ids.ids.
    bool hasMaxTokens = false;  //!< stopping.max_tokens is present.
    std::uint32_t maxTokens = 0;
};

namespace wire
{

class Reader
{
public:
    explicit Reader(std::string_view bytes) noexcept
        : mPos(reinterpret_cast<std::uint8_t const*>(bytes.data()))
        , mEnd(mPos + bytes.size())
    {
    }

    [[nodiscard]] bool done() const noexcept
    {
        return mPos == mEnd;
    }

    bool varint(std::uint64_t& out) noexcept
    {
        out = 0;
        for (int shift = 0; shift < 70; shift += 7)
        {
            if (mPos == mEnd)
            {
                return false;
            }
            auto const b = *mPos++;
            if (shift == 63 && (b & 0x7e) != 0)
            {
                return false; // more than 64 bits
            }
            out |= static_cast<std::uint64_t>(b & 0x7f) << shift;
            if ((b & 0x80) == 0)
            {
                return true;
            }
        }
        return false;
    }

    //! A length-delimited payload.
    bool bytes(std::string_view& out) noexcept
    {
        std::uint64_t n = 0;
        if (!varint(n) || n > static_cast<std::uint64_t>(mEnd - mPos))
        {
            return false;
        }
        out = std::string_view(reinterpret_cast<char const*>(mPos), static_cast<std::size_t>(n));
        mPos += n;
        return true;
    }

    //! Skips one value of wire type wt (groups are not accepted).
    bool skip(std::uint32_t wt) noexcept
    {
        std::uint64_t v = 0;
        std::string_view s;
        switch (wt)
        {
        case 0: return varint(v);
        case 1: return advance(8);
        case 2: return bytes(s);
        case 5: return advance(4);
        default: return false;
        }
    }

    //! A field key; false at a malformed key (field number 0 or above 2^29 - 1).
    bool key(std::uint32_t& field, std::uint32_t& wt) noexcept
    {
        std::uint64_t k = 0;
        if (!varint(k) || (k >> 3) == 0 || (k >> 3) > 0x1fffffffU)
        {
            return false;
        }
        field = static_cast<std::uint32_t>(k >> 3);
        wt = static_cast<std::uint32_t>(k & 7);
        return true;
    }

private:
    bool advance(std::size_t n) noexcept
    {
        if (static_cast<std::size_t>(mEnd - mPos) < n)
        {
            return false;
        }
        mPos += n;
        return true;
    }

    std::uint8_t const* mPos;
    std::uint8_t const* mEnd;
};

} // namespace wire

//! nullopt when the bytes are not a well-formed GenerateRequest.
[[nodiscard]] std::optional<WireRequest> parseGenerateRequest(std::string_view bytes);

//! Test helper: a GenerateRequest with token_ids (packed or not) and, when set, stopping.max_tokens.
[[nodiscard]] std::string encodeGenerateRequest(
    std::vector<std::uint32_t> const& ids, std::optional<std::uint32_t> maxTokens, bool packed = true);

} // namespace tensorrt_llm::oehost::nulladapter
