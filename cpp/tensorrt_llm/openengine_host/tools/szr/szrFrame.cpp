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

#include "szrFrame.h"

#include <nlohmann/json.hpp>
#include <openssl/sha.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>

namespace tensorrt_llm::oehost::szr
{

namespace
{

constexpr char kProto = '\x80';
constexpr char kFrame = '\x95';
constexpr char kEmptyList = ']';
constexpr char kMemoize = '\x94';
constexpr char kMark = '(';
constexpr char kAppend = 'a';
constexpr char kAppends = 'e';
constexpr char kStop = '.';
constexpr std::size_t kFrameHeaderBytes = 11; // PROTO 4 + FRAME + u64 length
constexpr int kNumStates = 3;

void appendLe(std::string& out, std::uint64_t v, int nBytes)
{
    for (int i = 0; i < nBytes; ++i)
    {
        out.push_back(static_cast<char>((v >> (8 * i)) & 0xffU));
    }
}

std::string hexToBytes(std::string const& hex)
{
    if (hex.size() % 2 != 0)
    {
        throw std::runtime_error("szr templates: odd hex length");
    }
    auto const nib = [](char c) -> int
    {
        if (c >= '0' && c <= '9')
        {
            return c - '0';
        }
        if (c >= 'a' && c <= 'f')
        {
            return c - 'a' + 10;
        }
        throw std::runtime_error("szr templates: hex must be lowercase 0-9a-f");
    };
    std::string out(hex.size() / 2, '\0');
    for (std::size_t i = 0; i < out.size(); ++i)
    {
        out[i] = static_cast<char>((nib(hex[2 * i]) << 4) | nib(hex[2 * i + 1]));
    }
    return out;
}

ShapeState parseState(std::string const& s)
{
    if (s == "gen")
    {
        return ShapeState::kGenerating;
    }
    if (s == "length")
    {
        return ShapeState::kLength;
    }
    if (s == "cancelled")
    {
        return ShapeState::kCancelled;
    }
    throw std::runtime_error("szr templates: unknown state '" + s + "'");
}

ElementTemplate parseElement(nlohmann::json const& j, int nTokens, char const* which)
{
    ElementTemplate t;
    t.bytes = hexToBytes(j.at("hex").get<std::string>());
    for (auto const& s : j.at("slots"))
    {
        ElementTemplate::Slot slot{s.at(0).get<std::size_t>(), s.at(1).get<std::size_t>(), s.at(2).get<int>()};
        if (slot.len == 0 || slot.pos + slot.len > t.bytes.size() || (slot.kind != 0 && slot.kind != 1))
        {
            throw std::runtime_error(std::string("szr templates: bad slot in ") + which);
        }
        t.slots.push_back(slot);
    }
    std::sort(t.slots.begin(), t.slots.end(), [](auto const& a, auto const& b) { return a.pos < b.pos; });
    if (t.slots.size() != 2 || t.slots[0].kind == t.slots[1].kind)
    {
        throw std::runtime_error(
            std::string("szr templates: ") + which + " needs one request_id and one client_id slot");
    }
    if (t.slots[0].pos + t.slots[0].len > t.slots[1].pos)
    {
        throw std::runtime_error(std::string("szr templates: overlapping slots in ") + which);
    }
    for (auto const& o : j.at("tokens"))
    {
        auto const off = o.get<std::size_t>();
        if (off + 4 > t.bytes.size())
        {
            throw std::runtime_error(std::string("szr templates: token offset out of range in ") + which);
        }
        for (auto const& s : t.slots)
        {
            if (off < s.pos + s.len && s.pos < off + 4)
            {
                throw std::runtime_error(std::string("szr templates: token overlaps a slot in ") + which);
            }
        }
        t.tokenOffsets.push_back(off);
    }
    if (static_cast<int>(t.tokenOffsets.size()) != nTokens)
    {
        throw std::runtime_error(std::string("szr templates: token count mismatch in ") + which);
    }
    return t;
}

} // namespace

char const* toString(ShapeState state) noexcept
{
    switch (state)
    {
    case ShapeState::kGenerating: return "gen";
    case ShapeState::kLength: return "length";
    case ShapeState::kCancelled: return "cancelled";
    }
    return "?";
}

void appendPickleInt(std::string& out, std::uint64_t value)
{
    if (value <= 0xffU)
    {
        out.push_back('K');
        appendLe(out, value, 1);
    }
    else if (value <= 0xffffU)
    {
        out.push_back('M');
        appendLe(out, value, 2);
    }
    else if (value <= 0x7fffffffU)
    {
        out.push_back('J');
        appendLe(out, value, 4);
    }
    else
    {
        // LONG1: minimal two's complement, i.e. bit_length // 8 + 1 bytes for a positive value.
        int const nBits = 64 - std::countl_zero(value);
        int const nBytes = nBits / 8 + 1;
        out.push_back('\x8a');
        out.push_back(static_cast<char>(nBytes));
        appendLe(out, value, std::min(nBytes, 8));
        if (nBytes == 9)
        {
            out.push_back('\0');
        }
    }
}

TemplateSet TemplateSet::fromJson(std::string_view text)
{
    nlohmann::json j;
    try
    {
        j = nlohmann::json::parse(text);
    }
    catch (nlohmann::json::exception const& e)
    {
        throw std::runtime_error(std::string("szr templates: invalid JSON: ") + e.what());
    }
    if (j.value("schema", "") != "capkit.szr_templates/1")
    {
        throw std::runtime_error("szr templates: schema must be capkit.szr_templates/1");
    }
    TemplateSet set;
    try
    {
        set.mMaxTokens = j.at("nmax").get<int>();
        set.mMaxTokensIndex = j.at("max_tokens_index").get<int>();
        if (set.mMaxTokens < 0 || set.mMaxTokensIndex < 0)
        {
            throw std::runtime_error("szr templates: nmax and max_tokens_index must be >= 0");
        }
        set.mShapes.resize(static_cast<std::size_t>(set.mMaxTokens + 1) * kNumStates);
        for (auto const& s : j.at("shapes"))
        {
            int const n = s.at("n").get<int>();
            auto const state = parseState(s.at("state").get<std::string>());
            if (n < 0 || n > set.mMaxTokens)
            {
                throw std::runtime_error("szr templates: shape n outside 0..nmax");
            }
            Shape& shape = set.mShapes[static_cast<std::size_t>(n) * kNumStates + static_cast<int>(state)];
            shape.nTokens = n;
            shape.state = state;
            shape.head = parseElement(s.at("head"), n, "head");
            shape.tail = parseElement(s.at("tail"), n, "tail");
        }
    }
    catch (nlohmann::json::exception const& e)
    {
        throw std::runtime_error(std::string("szr templates: ") + e.what());
    }
    unsigned char md[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<unsigned char const*>(text.data()), text.size(), md);
    static char const* const kHex = "0123456789abcdef";
    for (unsigned char c : md)
    {
        set.mSha256.push_back(kHex[c >> 4]);
        set.mSha256.push_back(kHex[c & 0xfU]);
    }
    return set;
}

Shape const* TemplateSet::find(int nTokens, ShapeState state) const noexcept
{
    if (nTokens < 0 || nTokens > mMaxTokens)
    {
        return nullptr;
    }
    Shape const& s = mShapes[static_cast<std::size_t>(nTokens) * kNumStates + static_cast<int>(state)];
    return s.head.bytes.empty() ? nullptr : &s;
}

FrameAssembler::FrameAssembler(TemplateSet const& templates, std::vector<std::int32_t> tokenIds)
    : mTemplates(templates)
    , mTokenIds(std::move(tokenIds))
{
    if (mTokenIds.empty())
    {
        throw std::invalid_argument("szr: token id list is empty");
    }
}

void FrameAssembler::appendElement(ElementTemplate const& t, ElementSpec const& e, std::string& out) const
{
    std::size_t src = 0;
    std::size_t tok = 0;
    auto const n = static_cast<std::int64_t>(mTokenIds.size());
    auto const copyUpTo = [&](std::size_t end)
    {
        std::size_t const base = out.size();
        out.append(t.bytes, src, end - src);
        for (; tok < t.tokenOffsets.size() && t.tokenOffsets[tok] < end; ++tok)
        {
            auto const v = static_cast<std::uint32_t>(
                mTokenIds[static_cast<std::size_t>((e.firstTokenIndex + static_cast<std::int64_t>(tok)) % n)]);
            char* p = out.data() + base + (t.tokenOffsets[tok] - src);
            p[0] = static_cast<char>(v & 0xffU);
            p[1] = static_cast<char>((v >> 8) & 0xffU);
            p[2] = static_cast<char>((v >> 16) & 0xffU);
            p[3] = static_cast<char>((v >> 24) & 0xffU);
        }
        src = end;
    };
    for (auto const& s : t.slots)
    {
        copyUpTo(s.pos);
        appendPickleInt(out, s.kind == 0 ? e.requestId : e.clientId);
        src = s.pos + s.len;
    }
    copyUpTo(t.bytes.size());
}

void FrameAssembler::assemble(std::span<ElementSpec const> elements, std::string& out) const
{
    out.clear();
    out.push_back(kProto);
    out.push_back('\x04');
    out.push_back(kFrame);
    out.append(8, '\0');
    out.push_back(kEmptyList);
    out.push_back(kMemoize);
    std::size_t const count = elements.size();
    for (std::size_t i = 0; i < count; ++i)
    {
        auto const& e = elements[i];
        Shape const* shape = mTemplates.find(e.nTokens, e.state);
        if (shape == nullptr)
        {
            throw std::out_of_range(
                "szr: no template for " + std::to_string(e.nTokens) + " tokens, state " + toString(e.state));
        }
        if (count > 1 && i % kBatchSize == 0)
        {
            out.push_back(kMark);
        }
        appendElement(i == 0 ? shape->head : shape->tail, e, out);
        if (count == 1)
        {
            out.push_back(kAppend);
        }
        else if (i % kBatchSize == kBatchSize - 1 || i + 1 == count)
        {
            out.push_back(kAppends);
        }
    }
    out.push_back(kStop);
    std::uint64_t const frameLen = out.size() - kFrameHeaderBytes;
    for (int i = 0; i < 8; ++i)
    {
        out[3 + static_cast<std::size_t>(i)] = static_cast<char>((frameLen >> (8 * i)) & 0xffU);
    }
}

} // namespace tensorrt_llm::oehost::szr
