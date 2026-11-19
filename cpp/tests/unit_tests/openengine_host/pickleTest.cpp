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

#include "tensorrt_llm/openengine_host/pickle/ast.h"
#include "tensorrt_llm/openengine_host/pickle/decoder.h"
#include "tensorrt_llm/openengine_host/pickle/encoder.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <string>

namespace pkl = tensorrt_llm::oehost::pkl;
using Code = pkl::PickleError::Code;

namespace
{

std::string bytes(std::initializer_list<int> values)
{
    std::string s;
    for (int const v : values)
    {
        s.push_back(static_cast<char>(v));
    }
    return s;
}

Code decodeError(std::string const& data, pkl::DecodeLimits limits = {})
{
    try
    {
        (void) pkl::Decoder(limits).decode(data);
    }
    catch (pkl::PickleError const& e)
    {
        return e.getCode();
    }
    ADD_FAILURE() << "decode accepted the stream";
    return Code::kMalformed;
}

std::string canonicalOf(std::string const& data)
{
    auto doc = pkl::Decoder().decode(data);
    return pkl::toCanonicalJson(doc.getRoot());
}

} // namespace

TEST(PickleInt, TwosComplementForms)
{
    EXPECT_EQ(pkl::Int::fromInt64(0).getTwosComplement(), "");
    EXPECT_EQ(pkl::Int::fromInt64(-1).getTwosComplement(), bytes({0xff}));
    EXPECT_EQ(pkl::Int::fromInt64(255).getTwosComplement(), bytes({0xff, 0x00}));
    EXPECT_EQ(pkl::Int::fromInt64(-256).getTwosComplement(), bytes({0x00, 0xff}));
    EXPECT_EQ(pkl::Int::fromTwosComplement(bytes({0x05, 0x00, 0x00})).getTwosComplement(), bytes({0x05}));
    EXPECT_EQ(pkl::Int::fromTwosComplement(bytes({0xfb, 0xff, 0xff})).toInt64(), -5);
    auto const big = pkl::Int::fromUint64(std::numeric_limits<std::uint64_t>::max());
    EXPECT_EQ(big.getTwosComplement().size(), 9U);
    EXPECT_EQ(big.toUint64(), std::numeric_limits<std::uint64_t>::max());
    EXPECT_FALSE(big.toInt64().has_value());
    EXPECT_FALSE(pkl::Int::fromInt64(-3).toUint64().has_value());
    EXPECT_EQ(pkl::Int::fromInt64(std::numeric_limits<std::int64_t>::min()).toInt64(),
        std::numeric_limits<std::int64_t>::min());
}

TEST(PickleInt, HexMatchesPython)
{
    EXPECT_EQ(pkl::Int::fromInt64(0).toHex(), "0x0");
    EXPECT_EQ(pkl::Int::fromInt64(31).toHex(), "0x1f");
    EXPECT_EQ(pkl::Int::fromInt64(-128).toHex(), "-0x80");
    EXPECT_EQ(pkl::Int::fromInt64(-129).toHex(), "-0x81");
    EXPECT_EQ(pkl::Int::fromInt64(std::numeric_limits<std::int64_t>::min()).toHex(), "-0x8000000000000000");
    EXPECT_EQ(pkl::Int::fromUint64(1ULL << 63).toHex(), "0x8000000000000000");
}

TEST(PicklePath, ParseAndPrint)
{
    auto const p = pkl::Path::parse(".state['sampling_params'].args[0][12]['it\\'s']");
    EXPECT_EQ(p.getSteps().size(), 6U);
    EXPECT_EQ(p.toString(), ".state['sampling_params'].args[0][12]['it\\'s']");
    pkl::Path built;
    built.callable().kwargs().index(3).key("k").state().args();
    EXPECT_EQ(pkl::Path::parse(built.toString()).toString(), built.toString());
    for (char const* bad : {"state", ".bogus", "[", "[x]", "['open", "[1", "['a\\q']"})
    {
        EXPECT_THROW((void) pkl::Path::parse(bad), pkl::PickleError) << bad;
    }
}

namespace
{

//! A GenerationRequest-shaped template: NEWOBJ(cls, ()) + BUILD({"id": None, "sampling_params": REDUCE(...)}).
pkl::Node* makeTemplate(pkl::Document& doc)
{
    auto* sp = doc.makeReduce(doc.makeGlobal("tensorrt_llm.sampling_params", "_restore_sampling_params"),
        doc.makeTuple({doc.makeTuple({doc.makeFloat(1.0), doc.makeNone(), doc.makeInt(0)})}));
    auto* state = doc.makeDict({{doc.makeStr("id"), doc.makeNone()}, {doc.makeStr("sampling_params"), sp},
        {doc.makeStr("_prompt_token_ids"),
            doc.makeTuple({doc.makeStr(std::string("\0i32be", 6)), doc.makeBytes(bytes({1, 0, 0, 0}))})}});
    auto* obj = doc.makeNewObj(doc.makeGlobal("tensorrt_llm.executor.request", "GenerationRequest"), doc.makeTuple({}));
    obj->as<pkl::Object>().state = state;
    doc.setRoot(obj);
    return obj;
}

} // namespace

TEST(PickleTree, EncodeDecodeRoundTrip)
{
    pkl::Document doc;
    auto* root = makeTemplate(doc);
    auto const data = pkl::encode(root);
    EXPECT_EQ(data.substr(0, 2), bytes({0x80, 0x04}));
    EXPECT_EQ(data.back(), '.');
    pkl::DecodeStats stats;
    auto back = pkl::Decoder().decode(data, &stats);
    EXPECT_EQ(stats.protocol, 4);
    EXPECT_TRUE(pkl::deepEqual(root, back.getRoot()));
    EXPECT_EQ(pkl::toCanonicalJson(root), pkl::toCanonicalJson(back.getRoot()));
}

TEST(PickleTree, CopyOnWritePatchLeavesTemplate)
{
    pkl::Document tmpl;
    auto* root = makeTemplate(tmpl);
    auto const before = pkl::toCanonicalJson(root);
    pkl::Document req;
    auto const temperature = pkl::Path::parse(".state['sampling_params'].args[0][0]");
    auto* patched = pkl::replaceCopyOnWrite(req, root, temperature, req.makeFloat(0.25));
    patched = pkl::replaceCopyOnWrite(
        req, patched, pkl::Path::parse(".state['id']"), req.makeInt(pkl::Int::fromUint64((1ULL << 57) | 42U)));
    EXPECT_EQ(pkl::toCanonicalJson(root), before);
    EXPECT_EQ(pkl::find(patched, temperature)->as<double>(), 0.25);
    EXPECT_EQ(pkl::resolve(patched, pkl::Path::parse(".state['id']"))->as<pkl::Int>().toUint64(), (1ULL << 57) | 42U);
    // Untouched subtrees are shared with the template.
    EXPECT_EQ(pkl::find(patched, pkl::Path::parse(".state['_prompt_token_ids']")),
        pkl::find(root, pkl::Path::parse(".state['_prompt_token_ids']")));
    EXPECT_EQ(pkl::find(patched, pkl::Path::parse(".state['missing']")), nullptr);
    EXPECT_THROW((void) pkl::resolve(patched, pkl::Path::parse(".state['missing']")), pkl::PickleError);
    EXPECT_THROW((void) pkl::find(patched, pkl::Path::parse("[0]")), pkl::PickleError);
    auto* again = pkl::Decoder().decode(pkl::encode(patched)).getRoot();
    (void) again;
}

TEST(PickleTree, DeepCloneAndInPlaceReplace)
{
    pkl::Document tmpl;
    auto* root = makeTemplate(tmpl);
    pkl::Document copy;
    auto* c = pkl::deepClone(copy, root);
    EXPECT_NE(c, root);
    EXPECT_TRUE(pkl::deepEqual(c, root));
    pkl::replaceInPlace(c, pkl::Path::parse(".state['id']"), copy.makeInt(7));
    EXPECT_FALSE(pkl::deepEqual(c, root));
    EXPECT_EQ(pkl::dictGet(c->as<pkl::Object>().state, "id")->as<pkl::Int>().toInt64(), 7);
    EXPECT_EQ(pkl::dictGet(root->as<pkl::Object>().state, "nope"), nullptr);
    EXPECT_THROW(pkl::replaceInPlace(c, pkl::Path(), copy.makeNone()), pkl::PickleError);
    EXPECT_THROW((void) c->as<pkl::List>(), pkl::PickleError);
    EXPECT_EQ(c->kind(), pkl::Kind::kObject);
    EXPECT_STREQ(pkl::toString(c->kind()), "obj");
}

TEST(PickleTree, SharingAndCyclesSurviveEncoding)
{
    pkl::Document doc;
    auto* shared = doc.makeList({doc.makeStr("x")});
    auto* self = doc.makeDict({});
    self->as<pkl::Dict>().items.emplace_back(doc.makeStr("self"), self);
    auto* root = doc.makeTuple({shared, shared, self, doc.makeBool(true)});
    auto back = pkl::Decoder().decode(pkl::encode(root));
    auto const& t = back.getRoot()->as<pkl::Tuple>();
    EXPECT_EQ(t.items[0], t.items[1]);
    EXPECT_EQ(t.items[2]->as<pkl::Dict>().items[0].second, t.items[2]);
    EXPECT_TRUE(pkl::deepEqual(root, back.getRoot()));
    EXPECT_NE(pkl::toCanonicalJson(root).find("[\"cycle\"]"), std::string::npos);

    pkl::Document bad;
    auto* tup = bad.makeTuple({});
    auto* lst = bad.makeList({tup});
    tup->as<pkl::Tuple>().items.push_back(lst);
    try
    {
        (void) pkl::encode(tup);
        ADD_FAILURE() << "cycle through a tuple encoded";
    }
    catch (pkl::PickleError const& e)
    {
        EXPECT_EQ(e.getCode(), Code::kUnsupportedGraph);
    }
}

TEST(PickleTree, NoneRootIsRefusedByDefault)
{
    pkl::Document doc;
    auto* none = doc.makeNone();
    EXPECT_THROW((void) pkl::encode(none), pkl::PickleError);
    pkl::EncodeOptions allow;
    allow.allowNoneRoot = true;
    EXPECT_EQ(pkl::encode(none, allow), bytes({0x80, 0x04, 'N', '.'}));
}

TEST(PickleTree, ScalarEncodingsAndByteArray)
{
    pkl::Document doc;
    std::vector<pkl::Node*> items;
    for (std::int64_t const v : {0LL, 255LL, 256LL, 65535LL, 65536LL, -1LL, 2147483647LL, -2147483648LL, 2147483648LL,
             -2147483649LL, 9223372036854775807LL})
    {
        items.push_back(doc.makeInt(v));
    }
    items.push_back(doc.makeInt(pkl::Int::fromTwosComplement(std::string(300, '\x7f'))));
    items.push_back(doc.makeFloat(std::numeric_limits<double>::quiet_NaN()));
    items.push_back(doc.makeFloat(-0.0));
    items.push_back(doc.makeStr(std::string(70000, 'a')));
    items.push_back(doc.makeBytes(std::string(300, '\0')));
    items.push_back(doc.make(pkl::ByteArray{"ba"}));
    items.push_back(doc.make(pkl::Set{{doc.makeInt(1)}}));
    items.push_back(doc.make(pkl::FrozenSet{{doc.makeInt(2)}}));
    auto* root = doc.makeList(std::move(items));
    auto back = pkl::Decoder().decode(pkl::encode(root));
    auto const& got = back.getRoot()->as<pkl::List>().items;
    ASSERT_EQ(got.size(), 19U);
    for (std::size_t i = 0; i < got.size(); ++i)
    {
        if (i == 16)
        {
            continue;
        }
        EXPECT_TRUE(pkl::deepEqual(got[i], root->as<pkl::List>().items[i])) << i;
    }
    // Protocol 4 has no BYTEARRAY8: a bytearray comes back as builtins.bytearray(b"ba").
    auto const& ba = got[16]->as<pkl::Object>();
    EXPECT_EQ(ba.callable->as<pkl::Global>().name, "bytearray");
    EXPECT_EQ(ba.args->as<pkl::Tuple>().items[0]->as<pkl::Bytes>().data, "ba");
}

TEST(PickleDecoder, RejectsMalformedStreams)
{
    EXPECT_EQ(decodeError(""), Code::kTruncated);
    EXPECT_EQ(decodeError(bytes({0x80, 0x04})), Code::kTruncated);
    EXPECT_EQ(decodeError(bytes({0x80, 0x04, 'N', '.', 'N'})), Code::kMalformed);               // trailing bytes
    EXPECT_EQ(decodeError(bytes({0x80, 0x04, 'N', 'N', '.'})), Code::kMalformed);               // two values at STOP
    EXPECT_EQ(decodeError(bytes({0x80, 0x01, 'N', '.'})), Code::kUnsupportedOpcode);            // protocol 1
    EXPECT_EQ(decodeError(bytes({0x80, 0x04, 'h', 0x00, '.'})), Code::kMalformed);              // memo miss
    EXPECT_EQ(decodeError(bytes({0x80, 0x04, '0', '.'})), Code::kMalformed);                    // POP underflow
    EXPECT_EQ(decodeError(bytes({0x80, 0x04, 't', '.'})), Code::kMalformed);                    // TUPLE without MARK
    EXPECT_EQ(decodeError(bytes({0x80, 0x04, 'N', 'N', 'R', '.'})), Code::kMalformed);          // REDUCE non-tuple
    EXPECT_EQ(decodeError(bytes({0x80, 0x04, ']', 'N', 'b', '.'})), Code::kMalformed);          // BUILD on list
    EXPECT_EQ(decodeError(bytes({0x80, 0x04, 0x8c, 0x02, 0xc3, 0x28, '.'})), Code::kMalformed); // bad UTF-8
    EXPECT_EQ(decodeError(bytes({0x80, 0x04, 0x8c, 0x05, 'a', '.'})), Code::kTruncated);
    EXPECT_EQ(decodeError(bytes({0x80, 0x04, 'P', 'x', '\n', '.'})), Code::kUnsupportedOpcode); // PERSID
    EXPECT_EQ(decodeError(bytes({0x80, 0x04, 0x95, 0xff, 0, 0, 0, 0, 0, 0, 0, 'N', '.'})), Code::kTruncated);
    EXPECT_EQ(decodeError(bytes({0x80, 0x04, 0x8b, 0xff, 0xff, 0xff, 0xff, '.'})), Code::kMalformed); // LONG4 < 0
}

TEST(PickleDecoder, EnforcesLimits)
{
    pkl::DecodeLimits limits;
    limits.maxInputBytes = 4;
    EXPECT_EQ(decodeError(bytes({0x80, 0x04, 'N', 'N', '.'}), limits), Code::kLimitExceeded);

    std::string deep = bytes({0x80, 0x04});
    for (int i = 0; i < 70; ++i)
    {
        deep += bytes({']'});
    }
    deep += bytes({'N'});
    for (int i = 0; i < 70; ++i)
    {
        deep += bytes({'a'});
    }
    deep += ".";
    EXPECT_EQ(decodeError(deep), Code::kLimitExceeded);
    pkl::DecodeLimits deepOk;
    deepOk.maxDepth = 100;
    pkl::DecodeStats stats;
    (void) pkl::Decoder(deepOk).decode(deep, &stats);
    EXPECT_EQ(stats.depth, 71U);

    pkl::DecodeLimits fewNodes;
    fewNodes.maxNodes = 2;
    EXPECT_EQ(decodeError(bytes({0x80, 0x04, 'N', 'N', 0x86, '.'}), fewNodes), Code::kLimitExceeded);
    pkl::DecodeLimits smallMemo;
    smallMemo.maxMemo = 4;
    EXPECT_EQ(decodeError(bytes({0x80, 0x04, 'N', 'q', 0x04, '.'}), smallMemo), Code::kLimitExceeded);
    EXPECT_EQ(pkl::Decoder(smallMemo).getLimits().maxMemo, 4U);
}

TEST(PickleDecoder, MarkAndMemoSemanticsMatchCPython)
{
    // MARK then POP drops the mark; DUP shares the node; MEMOIZE uses the number of memo entries.
    auto const s = canonicalOf(
        bytes({0x80, 0x04, ']', '2', '0', '(', '0', 'q', 0x05, 0x8c, 0x01, 'a', 0x94, '0', 'h', 0x01, 0x86, '.'}));
    EXPECT_EQ(s, "[\"tuple\",[[\"list\",[]],[\"str\",\"a\"]]]");
}

TEST(PickleCanonical, EscapesBytesAndBounds)
{
    pkl::Document doc;
    auto* root = doc.makeList({doc.makeStr(std::string("a\"\\\x01\xc3\xa9", 6)), doc.makeBytes(std::string(1, '\0'))});
    EXPECT_EQ(pkl::toCanonicalJson(root),
        "[\"list\",[[\"str\",\"a\\u0022\\u005c\\u0001\\u00c3\\u00a9\"],[\"bytes\",\"\\u0000\"]]]");
    EXPECT_THROW((void) pkl::toCanonicalJson(root, 10), pkl::PickleError);
    EXPECT_THROW((void) pkl::toCanonicalJson(root, 1024, 0), pkl::PickleError);
    try
    {
        (void) pkl::toCanonicalJson(root, 10);
    }
    catch (pkl::PickleError const& e)
    {
        EXPECT_EQ(e.getCode(), Code::kLimitExceeded);
        EXPECT_EQ(e.getOffset(), pkl::PickleError::kNoOffset);
        EXPECT_STREQ(pkl::toString(e.getCode()), "limit_exceeded");
    }
}
