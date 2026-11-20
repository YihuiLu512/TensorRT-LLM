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

// V-06: executor::Result decoding (C++-built results and the real LlmResponse batches of the corpus, against the
// Python reference written by d1_corpus/export_results.py) and the ResponseDecoder element rules.

#include "corpusUtils.h"
#include "responseTreeUtils.h"

#include "tensorrt_llm/openengine_host/pickle/decoder.h"
#include "tensorrt_llm/openengine_host/pickle/encoder.h"
#include "tensorrt_llm/openengine_host/responseDecoder.h"
#include "tensorrt_llm/openengine_host/resultCodec.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>

#include <cstdio>

namespace
{

using namespace tensorrt_llm::oehost;
namespace t = tensorrt_llm::oehost::test;

void expectSameFields(ResultFields const& a, ResultFields const& b)
{
    EXPECT_EQ(a.isFinal, b.isFinal);
    EXPECT_EQ(a.outputTokenIds, b.outputTokenIds);
    EXPECT_EQ(a.finishReasons, b.finishReasons);
    EXPECT_EQ(a.sequenceIndex, b.sequenceIndex);
    EXPECT_EQ(a.isSequenceFinal, b.isSequenceFinal);
    EXPECT_EQ(a.decodingIter, b.decodingIter);
    EXPECT_EQ(a.avgDecodedTokensPerIter, b.avgDecodedTokensPerIter);
    EXPECT_EQ(a.hasContextPhaseParams, b.hasContextPhaseParams);
    EXPECT_EQ(a.hasRequestPerfMetrics, b.hasRequestPerfMetrics);
}

std::vector<ResultFields> syntheticResults()
{
    std::vector<ResultFields> cases;
    ResultFields f;
    f.outputTokenIds = {{7}};
    f.finishReasons = {0};
    cases.push_back(f); // first step
    f.isFinal = true;
    f.isSequenceFinal = true;
    f.finishReasons = {3};
    f.decodingIter = 9;
    f.avgDecodedTokensPerIter = 1.5F;
    cases.push_back(f); // final, LENGTH
    for (std::int32_t reason = 0; reason <= 5; ++reason)
    {
        f.finishReasons = {reason, 5 - reason};
        cases.push_back(f); // every finish reason, two beams' worth of reasons
    }
    f.outputTokenIds = {{}};
    cases.push_back(f); // empty step
    f.outputTokenIds = {{}, {1, 2}};
    cases.push_back(f);
    std::vector<std::int32_t> longBeam(100000);
    for (std::size_t i = 0; i < longBeam.size(); ++i)
    {
        longBeam[i] = static_cast<std::int32_t>(i * 7919 % 152064) - 3;
    }
    f.outputTokenIds = {longBeam};
    f.sequenceIndex = 3;
    cases.push_back(f);
    f.outputTokenIds = {};
    f.finishReasons = {};
    cases.push_back(f); // no beams at all
    return cases;
}

TEST(ResultCodec, SyntheticRoundTripThroughResponseDecoder)
{
    ResponseDecoder decoder;
    auto cases = syntheticResults();
    for (std::size_t i = 0; i < cases.size() * 2; ++i)
    {
        auto expected = cases[i % cases.size()];
        bool const perf = i >= cases.size();
        expected.hasRequestPerfMetrics = perf;
        std::string const bytes = encodeResultFields(expected, perf);
        expectSameFields(decodeResultBytes(bytes), expected);

        // The same bytes inside an LlmResponse, pickled and decoded again.
        pkl::Document d;
        auto const cid = (std::uint64_t{1} << 57) | (100 + i);
        d.setRoot(d.makeList({t::llmResponse(d, cid, t::llmResult(d, bytes, expected.isFinal, 11))}));
        auto const doc = pkl::Decoder().decode(pkl::encode(d.getRoot()));
        auto const batch = decoder.decode(doc.getRoot());
        ASSERT_EQ(batch.items.size(), 1U) << "case " << i;
        auto const& item = batch.items[0];
        EXPECT_EQ(item.kind, ResponseItem::Kind::kResult);
        EXPECT_EQ(item.clientId, cid);
        EXPECT_EQ(item.cachedTokens, 11U);
        expectSameFields(item.result, expected);
    }
}

TEST(ResultCodec, RejectsBoolFieldsThatAreNotZeroOrOne)
{
    ResultFields f;
    f.outputTokenIds = {{1, 2, 3}};
    f.finishReasons = {3};
    f.isFinal = true;
    f.isSequenceFinal = true;
    auto const bytes = encodeResultFields(f);
    // Layout without perf metrics: isFinal is the first byte; isSequenceFinal precedes the last byte (the empty
    // requestPerfMetrics flag).
    ASSERT_EQ(bytes.front(), '\x01');
    ASSERT_EQ(bytes[bytes.size() - 2], '\x01');
    auto badFinal = bytes;
    badFinal.front() = '\x2e';
    EXPECT_THROW((void) decodeResultBytes(badFinal), ResultCodecError);
    auto badSequenceFinal = bytes;
    badSequenceFinal[bytes.size() - 2] = '\x2e';
    EXPECT_THROW((void) decodeResultBytes(badSequenceFinal), ResultCodecError);
    auto const ok = decodeResultBytes(bytes); // positive control
    EXPECT_TRUE(ok.isFinal);
    EXPECT_TRUE(ok.isSequenceFinal);
}

TEST(ResultCodec, RejectsCountsBeyondTheBytes)
{
    ResultFields f;
    f.outputTokenIds = {{1, 2, 3}};
    f.finishReasons = {3};
    auto const bytes = encodeResultFields(f);
    // Layout: isFinal (1 byte), beam count (8), first beam token count (8), 3 tokens, reason count (8), ...
    auto setCount = [&](std::size_t offset, std::uint64_t value)
    {
        auto b = bytes;
        std::memcpy(b.data() + offset, &value, sizeof(value));
        return b;
    };
    std::uint64_t one = 0;
    std::memcpy(&one, bytes.data() + 1, sizeof(one));
    ASSERT_EQ(one, 1U); // the layout assumption holds (positive control below decodes the same bytes)
    EXPECT_THROW((void) decodeResultBytes(setCount(1, std::uint64_t{1} << 60)), ResultCodecError);
    EXPECT_THROW((void) decodeResultBytes(setCount(9, std::uint64_t{1} << 40)), ResultCodecError);
    EXPECT_THROW((void) decodeResultBytes(setCount(1 + 8 + 8 + 12, ~std::uint64_t{0})), ResultCodecError);
    auto withContext = bytes;
    withContext[1 + 8 + 8 + 12 + 8 + 4] = '\x01'; // the contextPhaseParams flag after the one finish reason
    EXPECT_THROW((void) decodeResultBytes(withContext), ResultCodecError);
    EXPECT_NO_THROW((void) decodeResultBytes(bytes));
}

TEST(ResultCodec, RejectsTruncatedAndTrailingBytes)
{
    ResultFields f;
    f.outputTokenIds = {{1, 2, 3}};
    f.finishReasons = {3};
    auto const bytes = encodeResultFields(f);
    EXPECT_THROW((void) decodeResultBytes(bytes.substr(0, bytes.size() - 1)), ResultCodecError);
    EXPECT_THROW((void) decodeResultBytes(bytes + "x"), ResultCodecError);
    EXPECT_NO_THROW((void) decodeResultBytes(bytes)); // positive control

    // Inside a response the bad bytes fail only that request.
    pkl::Document d;
    d.setRoot(d.makeList({t::llmResponse(d, 5, t::llmResult(d, bytes.substr(0, 3), true, 0)),
        t::llmResponse(d, 6, t::llmResult(d, bytes, true, 0))}));
    auto const batch = ResponseDecoder().decode(d.getRoot());
    ASSERT_EQ(batch.items.size(), 2U);
    EXPECT_EQ(batch.items[0].kind, ResponseItem::Kind::kError);
    EXPECT_TRUE(batch.items[0].hostDecodeError);
    EXPECT_EQ(batch.items[1].kind, ResponseItem::Kind::kResult);
}

TEST(ResponseDecoder, ElementKinds)
{
    pkl::Document d;
    auto* ok = t::stepResponse(d, 1001, {4, 5});
    d.setRoot(d.makeList({ok, t::responseWrapper(d, t::stepResponse(d, 1002, {6}, true, FinishReason::kLength)),
        t::errorResponse(d, 1003, d.makeStr("max_tokens must be positive")),
        t::errorResponse(d, 1004, t::requestError(d, "too long")),
        t::llmResponse(d, 1005, nullptr, d.makeStr("bad request")), t::errorResponse(d, 1006, d.makeInt(42))}));
    auto const doc = pkl::Decoder().decode(pkl::encode(d.getRoot()));
    auto const batch = ResponseDecoder().decode(doc.getRoot());
    ASSERT_EQ(batch.items.size(), 6U);
    EXPECT_TRUE(batch.unroutable.empty());
    EXPECT_EQ(batch.items[0].result.outputTokenIds, (std::vector<std::vector<std::int32_t>>{{4, 5}}));
    EXPECT_FALSE(batch.items[0].wrapped);
    EXPECT_TRUE(batch.items[1].wrapped);
    EXPECT_TRUE(batch.items[1].isFinal);
    EXPECT_EQ(batch.items[2].kind, ResponseItem::Kind::kError);
    EXPECT_EQ(batch.items[2].errorMessage, "max_tokens must be positive");
    EXPECT_EQ(batch.items[2].engineRequestId, 7);
    EXPECT_EQ(batch.items[3].errorMessage, "too long");
    EXPECT_FALSE(batch.items[3].hostDecodeError);
    EXPECT_EQ(batch.items[4].errorMessage, "bad request");
    EXPECT_TRUE(batch.items[5].fatalInPython);
    for (std::size_t i = 0; i < 6; ++i)
    {
        EXPECT_EQ(batch.items[i].clientId, 1001 + i);
    }
}

TEST(ResponseDecoder, AllowlistCoversEveryNestedClass)
{
    pkl::Document d;
    auto* foreign = d.makeReduce(d.makeGlobal("os", "system"), d.makeTuple({d.makeStr("true")}));
    ResultFields f;
    f.outputTokenIds = {{1}};
    f.finishReasons = {0};
    d.setRoot(d.makeList({t::llmResponse(d, 9, t::llmResult(d, encodeResultFields(f), false, 0, foreign)),
        t::newObj(d, "builtins", "object", d.makeDict({})), d.makeDict({}),
        t::llmResponse(d, 10, t::llmResult(d, encodeResultFields(f), false, 0))}));
    auto const batch = ResponseDecoder().decode(d.getRoot());
    ASSERT_EQ(batch.items.size(), 2U);
    EXPECT_EQ(batch.items[0].kind, ResponseItem::Kind::kError);
    EXPECT_TRUE(batch.items[0].hostDecodeError);
    EXPECT_NE(batch.items[0].errorMessage.find("os.system"), std::string::npos) << batch.items[0].errorMessage;
    EXPECT_EQ(batch.items[1].kind, ResponseItem::Kind::kResult); // positive control: same shape, no foreign class
    EXPECT_EQ(batch.unroutable.size(), 2U);

    // Without PyResult.Diff on the allowlist the nested class must be caught.
    ResponseAllowlist narrow;
    for (auto const* name : {"LlmResponse", "LlmResult", "PyResult"})
    {
        narrow.add(t::kLlmRequestModule, name);
    }
    auto const narrowBatch = ResponseDecoder(narrow).decode(d.getRoot());
    ASSERT_EQ(narrowBatch.items.size(), 2U);
    EXPECT_NE(narrowBatch.items[1].errorMessage.find("PyResult.Diff"), std::string::npos);
}

void expectSameBatch(DecodedBatch const& a, DecodedBatch const& b)
{
    ASSERT_EQ(a.items.size(), b.items.size());
    EXPECT_EQ(a.unroutable, b.unroutable);
    for (std::size_t i = 0; i < a.items.size(); ++i)
    {
        EXPECT_EQ(a.items[i].kind, b.items[i].kind) << i;
        EXPECT_EQ(a.items[i].clientId, b.items[i].clientId) << i;
        EXPECT_EQ(a.items[i].hostDecodeError, b.items[i].hostDecodeError) << i;
        EXPECT_EQ(a.items[i].errorMessage, b.items[i].errorMessage) << i;
        EXPECT_EQ(a.items[i].result.outputTokenIds, b.items[i].result.outputTokenIds) << i;
    }
}

//! decode(Document) checks the allowlist once per frame; it must give what the per-element walk gives, with and
//! without a foreign class in the frame, and with a class that only the narrower allowlist rejects.
TEST(ResponseDecoder, DocumentOverloadMatchesThePerElementWalk)
{
    ResultFields f;
    f.outputTokenIds = {{1}};
    f.finishReasons = {0};
    pkl::Document clean;
    clean.setRoot(clean.makeList({t::llmResponse(clean, 9, t::llmResult(clean, encodeResultFields(f), false, 0)),
        t::llmResponse(clean, 10, t::llmResult(clean, encodeResultFields(f), true, 0))}));
    pkl::Document dirty;
    auto* foreign = dirty.makeReduce(dirty.makeGlobal("os", "system"), dirty.makeTuple({dirty.makeStr("true")}));
    dirty.setRoot(dirty.makeList({t::llmResponse(dirty, 9, t::llmResult(dirty, encodeResultFields(f), false, 0)),
        t::llmResponse(dirty, 10, t::llmResult(dirty, encodeResultFields(f), false, 0, foreign))}));
    ResponseAllowlist narrow;
    for (auto const* name : {"LlmResponse", "LlmResult", "PyResult"})
    {
        narrow.add(t::kLlmRequestModule, name);
    }
    for (auto const* doc : {&clean, &dirty})
    {
        for (auto const& decoder : {ResponseDecoder(), ResponseDecoder(narrow)})
        {
            auto const byRoot = decoder.decode(doc->getRoot());
            auto const byDoc = decoder.decode(*doc);
            expectSameBatch(byRoot, byDoc);
        }
    }
    auto const dirtyBatch = ResponseDecoder().decode(dirty);
    ASSERT_EQ(dirtyBatch.items.size(), 2U);
    EXPECT_EQ(dirtyBatch.items[0].kind, ResponseItem::Kind::kResult);
    EXPECT_NE(dirtyBatch.items[1].errorMessage.find("os.system"), std::string::npos);
    EXPECT_EQ(ResponseDecoder(narrow).decode(clean).items[0].kind, ResponseItem::Kind::kError); // PyResult.Diff
}

TEST(ResponseDecoder, AllowlistFromTemplateFields)
{
    auto const a = ResponseAllowlist::fromTemplateFields(
        R"({"response": {"elements": [], "globals": [["m", "A"], ["m", "B.C"]]}})");
    EXPECT_EQ(a.size(), 2U);
    EXPECT_TRUE(a.contains("m", "B.C"));
    EXPECT_FALSE(a.contains("m", "B"));
    EXPECT_THROW((void) ResponseAllowlist::fromTemplateFields(R"({"response": {}})"), std::runtime_error);
}

TEST(ResponseDecoder, NotAList)
{
    pkl::Document d;
    d.setRoot(d.makeTuple({}));
    auto const batch = ResponseDecoder().decode(d.getRoot());
    EXPECT_TRUE(batch.items.empty());
    EXPECT_EQ(batch.unroutable.size(), 1U);
}

//! The real LlmResponse batches of the corpus against the Python reference (export_results.py).
TEST(ResponseDecoderCorpus, MatchesPythonReference)
{
    auto const corpus = t::envPath("D1_CORPUS_DIR");
    auto const refPath = t::envPath("D1_RESULT_REF");
    if (corpus.empty() || refPath.empty())
    {
        GTEST_SKIP() << "D1_CORPUS_DIR / D1_RESULT_REF not set";
    }
    auto const ref = nlohmann::json::parse(t::readFile(refPath));
    // The reference's allowlist is what the launcher would register; the corpus has no template bundle, so the
    // baseline defaults stand in for it here.
    ResponseDecoder decoder;
    std::size_t elements = 0;
    std::size_t batches = 0;
    for (auto const& [name, batch] : ref.at("batches").items())
    {
        SCOPED_TRACE(name);
        auto const doc = pkl::Decoder().decode(t::readFile(corpus / batch.at("file").get<std::string>()));
        auto const& expected = batch.at("elements");
        if (expected.size() == 1 && expected[0].at("kind") == "none")
        {
            continue; // the lane sentinel is IpcChannel's business
        }
        auto const got = decoder.decode(doc.getRoot());
        ASSERT_TRUE(got.unroutable.empty()) << got.unroutable.front();
        expectSameBatch(got, decoder.decode(doc));
        ASSERT_EQ(got.items.size(), expected.size());
        ++batches;
        for (std::size_t i = 0; i < expected.size(); ++i)
        {
            auto const& e = expected[i];
            auto const& item = got.items[i];
            ++elements;
            EXPECT_EQ(item.clientId, e.at("client_id").get<std::uint64_t>());
            if (e.at("kind") == "error")
            {
                EXPECT_EQ(item.kind, ResponseItem::Kind::kError);
                EXPECT_EQ(item.errorMessage, e.at("message").get<std::string>());
                EXPECT_EQ(item.fatalInPython, e.at("fatal_in_python").get<bool>());
                continue;
            }
            ASSERT_EQ(item.kind, ResponseItem::Kind::kResult) << item.errorMessage;
            EXPECT_EQ(item.isFinal, e.at("is_final").get<bool>());
            EXPECT_EQ(item.cachedTokens, e.at("cached_tokens").get<std::uint32_t>());
            EXPECT_EQ(item.wrapped, e.at("wrapped").get<bool>());
            auto const& r = e.at("result");
            ResultFields want;
            want.isFinal = r.at("is_final").get<bool>();
            want.outputTokenIds = r.at("output_token_ids").get<std::vector<std::vector<std::int32_t>>>();
            want.finishReasons = r.at("finish_reasons").get<std::vector<std::int32_t>>();
            want.sequenceIndex = r.at("sequence_index").get<std::int32_t>();
            want.isSequenceFinal = r.at("is_sequence_final").get<bool>();
            want.decodingIter = r.at("decoding_iter").get<std::int32_t>();
            want.avgDecodedTokensPerIter = static_cast<float>(r.at("avg_decoded_tokens_per_iter").get<double>());
            want.hasContextPhaseParams = r.at("has_context_phase_params").get<bool>();
            want.hasRequestPerfMetrics = r.at("has_request_perf_metrics").get<bool>();
            expectSameFields(item.result, want);
        }
    }
    std::printf("V-06 corpus: %zu batches, %zu elements compared\n", batches, elements);
    EXPECT_GE(elements, 70U); // 14 batches incl. a 64-element one; guards against an empty comparison
}

} // namespace
