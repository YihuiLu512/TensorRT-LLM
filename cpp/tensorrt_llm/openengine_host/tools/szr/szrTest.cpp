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

// Unit tests of the S-ZR frame assembly and replay plan. The byte-level comparison with real product responses
// is V-25 (tests/unittest/grpc/openengine/d1_corpus/szr_verify.py); here the element template is a hand-made
// (request_id, bytes(flag + int32 token), client_id) tuple, decoded back with the pkl decoder.

#include "szrFrame.h"
#include "szrPlan.h"

#include "tensorrt_llm/openengine_host/pickle/decoder.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace szr = tensorrt_llm::oehost::szr;
namespace pkl = tensorrt_llm::oehost::pkl;

namespace
{

std::string intBytes(std::uint64_t v)
{
    std::string s;
    szr::appendPickleInt(s, v);
    return s;
}

std::string toHex(std::string const& s)
{
    static char const* const kHex = "0123456789abcdef";
    std::string out;
    for (unsigned char c : s)
    {
        out.push_back(kHex[c >> 4]);
        out.push_back(kHex[c & 0xfU]);
    }
    return out;
}

// (rid, b"\x01" + token, cid) as TUPLE3; rid slot at 0 (BININT, 5 bytes), token at 8, cid slot at 12 (LONG1 8).
std::string tupleTemplateJson(int nmax)
{
    std::string el = "J\x01\x02\x03\x04";
    el += std::string("C\x05\x01", 3) + "TTTT";
    el += std::string("\x8a\x08", 2) + std::string(8, '\x07') + "\x87";
    std::ostringstream j;
    j << R"({"schema":"capkit.szr_templates/1","max_tokens_index":3,"nmax":)" << nmax << R"(,"shapes":[)";
    bool first = true;
    for (char const* st : {"gen", "length", "cancelled"})
    {
        if (!first)
        {
            j << ",";
        }
        first = false;
        std::string const e = R"({"hex":")" + toHex(el) + R"(","slots":[[0,5,0],[12,10,1]],"tokens":[8]})";
        j << R"({"n":1,"state":")" << st << R"(","head":)" << e << R"(,"tail":)" << e << "}";
    }
    j << "]}";
    return j.str();
}

} // namespace

TEST(SzrPickleInt, MatchesCPythonOpcodes)
{
    EXPECT_EQ(intBytes(0), std::string("K\x00", 2));
    EXPECT_EQ(intBytes(255), "K\xff");
    EXPECT_EQ(intBytes(256), std::string("M\x00\x01", 3));
    EXPECT_EQ(intBytes(65535), "M\xff\xff");
    EXPECT_EQ(intBytes(65536), std::string("J\x00\x00\x01\x00", 5));
    EXPECT_EQ(intBytes(0x7fffffffULL), "J\xff\xff\xff\x7f");
    EXPECT_EQ(intBytes(0x80000000ULL), std::string("\x8a\x05\x00\x00\x00\x80\x00", 7));
    EXPECT_EQ(intBytes((1ULL << 57) | 3U), std::string("\x8a\x08\x03\x00\x00\x00\x00\x00\x00\x02", 10));
    EXPECT_EQ(intBytes(1ULL << 63), std::string("\x8a\x09\x00\x00\x00\x00\x00\x00\x00\x80\x00", 11));
    EXPECT_EQ(intBytes(~0ULL), std::string("\x8a\x09\xff\xff\xff\xff\xff\xff\xff\xff\x00", 11));
}

TEST(SzrFrame, AssembledListDecodes)
{
    auto const set = szr::TemplateSet::fromJson(tupleTemplateJson(1));
    szr::FrameAssembler as(set, {11, 22, 33});
    for (std::size_t count : {1U, 2U, 3U, 999U, 1000U, 1001U, 2001U})
    {
        std::vector<szr::ElementSpec> specs;
        for (std::size_t i = 0; i < count; ++i)
        {
            std::uint64_t const rid = i % 4 == 0 ? i : (i % 4 == 1 ? 70000 + i : (i % 4 == 2 ? (1ULL << 40) + i : 300));
            specs.push_back({rid, (1ULL << 57) | i, 1, szr::ShapeState::kGenerating, static_cast<std::int64_t>(i)});
        }
        std::string out;
        as.assemble(specs, out);
        auto const doc = pkl::Decoder().decode(out);
        auto const& items = doc.getRoot()->as<pkl::List>().items;
        ASSERT_EQ(items.size(), count);
        for (std::size_t i = 0; i < count; ++i)
        {
            auto const& t = items[i]->as<pkl::Tuple>().items;
            ASSERT_EQ(t.size(), 3U);
            EXPECT_EQ(*t[0]->as<pkl::Int>().toUint64(), specs[i].requestId);
            EXPECT_EQ(*t[2]->as<pkl::Int>().toUint64(), specs[i].clientId);
            std::string const& b = t[1]->as<pkl::Bytes>().data;
            ASSERT_EQ(b.size(), 5U);
            std::int32_t tok = 0;
            std::memcpy(&tok, b.data() + 1, 4);
            EXPECT_EQ(tok, std::vector<int>({11, 22, 33})[i % 3]);
        }
    }
}

TEST(SzrFrame, MissingShapeThrows)
{
    auto const set = szr::TemplateSet::fromJson(tupleTemplateJson(1));
    szr::FrameAssembler as(set, {1});
    std::string out;
    std::vector<szr::ElementSpec> specs{{1, 1, 2, szr::ShapeState::kGenerating, 0}};
    EXPECT_THROW(as.assemble(specs, out), std::out_of_range);
    EXPECT_THROW((void) szr::TemplateSet::fromJson(R"({"schema":"x"})"), std::runtime_error);
}

TEST(SzrPlan, FixedGrid)
{
    szr::StepClock c(10, 1000);
    EXPECT_EQ(c.atOrAfter(1000).plannedNs, 1000);
    EXPECT_EQ(c.atOrAfter(1001).plannedNs, 1010);
    EXPECT_EQ(c.atOrAfter(999).plannedNs, 1000);
    EXPECT_EQ(c.atOrAfter(985).plannedNs, 990);
    EXPECT_EQ(c.nextAfter(1010).plannedNs, 1020);
}

TEST(SzrPlan, TimetableGridMatchesStepClock)
{
    std::int64_t const o = 1'000'000;
    auto const c = szr::StepClock::fromTimetableJson(R"({"schema":"capkit.szr_timetable/1","origin_ns":1000000,
        "end_rel_ns":2000,"pre_beat_ns":50,"post_beat_ns":300,"stream_interval":2,
        "segments":[[0,0,100,5,1],[5,1000,200,3,2]],"beat_of_tier":{"1":100,"2":200},"k_of_tier":{"1":1,"2":4}})");

    struct Case
    {
        std::int64_t t, planned;
        int seq;
    };

    for (auto const& x : {Case{o - 120, o - 100, szr::kPreSeq}, Case{o - 30, o, 1}, Case{o + 150, o + 200, 1},
             Case{o + 450, o + 1000, 2}, Case{o + 1001, o + 1200, 2}, Case{o + 1500, o + 2000, szr::kPostSeq},
             Case{o + 2000, o + 2000, szr::kPostSeq}, Case{o + 2001, o + 2300, szr::kPostSeq}})
    {
        auto const g = c.atOrAfter(x.t);
        EXPECT_EQ(g.plannedNs, x.planned) << "t=" << x.t - o;
        EXPECT_EQ(g.seq, x.seq) << "t=" << x.t - o;
    }
    EXPECT_EQ(c.tokensPerStep(2, 9), 4);
    EXPECT_EQ(c.tokensPerStep(szr::kPostSeq, 9), 9);
    EXPECT_EQ(c.streamInterval(), 2);
}

TEST(SzrPlan, FrameSizes)
{
    std::vector<std::size_t> sizes;
    szr::FrameSizePolicy capped(3, "", 1);
    capped.split(7, sizes);
    EXPECT_EQ(sizes, (std::vector<std::size_t>{3, 3, 1}));
    szr::FrameSizePolicy dist(0, R"({"schema":"capkit.szr_frame_sizes/1","sizes":[[2,1.0]]})", 1);
    dist.split(5, sizes);
    EXPECT_EQ(sizes, (std::vector<std::size_t>{2, 2, 1}));
    szr::FrameSizePolicy all(0, "", 1);
    all.split(4, sizes);
    EXPECT_EQ(sizes, (std::vector<std::size_t>{4}));
}

// With SZR_TEST_TEMPLATES (templates prepared from real product responses), every shape assembles into frames the
// pkl decoder accepts, as a list of LlmResponse objects.
TEST(SzrFrame, PreparedTemplatesDecode)
{
    char const* path = std::getenv("SZR_TEST_TEMPLATES");
    if (path == nullptr)
    {
        GTEST_SKIP() << "SZR_TEST_TEMPLATES not set";
    }
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    auto const set = szr::TemplateSet::fromJson(ss.str());
    szr::FrameAssembler as(set, {1000, 2000, 3000, 4000});
    std::vector<szr::ElementSpec> specs;
    for (int n = 0; n <= set.maxTokens(); ++n)
    {
        for (auto st : {szr::ShapeState::kGenerating, szr::ShapeState::kLength, szr::ShapeState::kCancelled})
        {
            if (set.find(n, st) != nullptr)
            {
                specs.push_back({static_cast<std::uint64_t>(specs.size() + 1), (1ULL << 57) | specs.size(), n, st, n});
            }
        }
    }
    ASSERT_FALSE(specs.empty());
    std::string out;
    as.assemble(specs, out);
    auto const doc = pkl::Decoder().decode(out);
    auto const& items = doc.getRoot()->as<pkl::List>().items;
    ASSERT_EQ(items.size(), specs.size());
    for (auto const* it : items)
    {
        auto const& cls = it->as<pkl::Object>().callable->as<pkl::Global>();
        EXPECT_EQ(cls.name, "LlmResponse");
    }
}
