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

//! V-04: RequestBuilder derivation rules. Every rule has a checker that returns the cases a builder gets wrong; the
//! real implementation must pass and each deliberately wrong variant must fail (positive control). Tests that need a
//! template bundle read D1_W5_TEMPLATE_ROOT (one sub-directory per model configuration, written by
//! tests/unittest/grpc/openengine/d1_corpus/w5_request_diff.py bundle) and skip without it.

#include "tensorrt_llm/openengine_host/requestBuilder.h"
#include "tensorrt_llm/openengine_host/pickle/decoder.h"
#include "tensorrt_llm/openengine_host/pickle/encoder.h"
#include "tensorrt_llm/openengine_host/requestBuilderImpl.h"
#include "tensorrt_llm/openengine_host/requestRules.h"

#include "corpusUtils.h"

#if __has_include("tensorrt_llm/openengine_host/formatter.h")
#include "tensorrt_llm/openengine_host/formatter.h"
#define OEHOST_W5_HAVE_FORMATTER 1
#endif

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{

namespace oe = tensorrt_llm::oehost;
namespace pkl = tensorrt_llm::oehost::pkl;
using openengine::v1::GenerateRequest;
using Failures = std::vector<std::string>;

std::string joined(Failures const& f)
{
    std::string out;
    for (auto const& s : f)
    {
        out += "\n  " + s;
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Pure rules (no template needed).

using MergeFn = std::function<std::optional<std::vector<int64_t>>(
    std::vector<int64_t> const&, std::vector<int64_t> const&, int64_t)>;

Failures checkMergeRule(MergeFn const& merge)
{
    using V = std::vector<int64_t>;

    struct Case
    {
        char const* name;
        V request;
        V eos;
        int64_t endId;
        std::optional<V> expected;
    };

    std::vector<Case> const cases = {
        {"eos merged, end_id skipped", {}, {7, 2, 9}, 2, V{7, 9}},
        {"eos equal to end_id only -> None", {}, {2}, 2, std::nullopt},
        {"empty everything -> None", {}, {}, 2, std::nullopt},
        {"request duplicates kept", {5, 5}, {7}, 2, V{5, 5, 7}},
        {"request end_id kept", {2}, {7}, 2, V{2, 7}},
        {"eos already requested not added", {9, 7}, {7, 9}, 2, V{9, 7}},
        {"eos duplicates added once", {}, {7, 7, 9, 7}, 2, V{7, 9}},
        {"request order kept before eos", {9}, {7}, 2, V{9, 7}},
        {"no eos keeps request", {3}, {}, 2, V{3}},
    };
    Failures failures;
    for (auto const& c : cases)
    {
        auto const got = merge(c.request, c.eos, c.endId);
        if (got != c.expected)
        {
            failures.emplace_back(c.name);
        }
    }
    return failures;
}

TEST(RequestRulesV04, StopTokenMerge)
{
    auto const f = checkMergeRule(oe::mergeStopTokenIds);
    EXPECT_TRUE(f.empty()) << joined(f);
}

TEST(RequestRulesV04, StopTokenMergeWrongVariantsAreRed)
{
    using V = std::vector<int64_t>;
    std::vector<std::pair<char const*, MergeFn>> const mutants = {
        {"dedupes request ids",
            [](V const& r, V const& e, int64_t end)
            {
                V u;
                for (auto x : r)
                    if (std::find(u.begin(), u.end(), x) == u.end())
                        u.push_back(x);
                return oe::mergeStopTokenIds(u, e, end);
            }},
        {"keeps end_id from eos", [](V const& r, V const& e, int64_t) { return oe::mergeStopTokenIds(r, e, -12345); }},
        {"empty list instead of None",
            [](V const& r, V const& e, int64_t end) { return oe::mergeStopTokenIds(r, e, end).value_or(V{}); }},
        {"eos before request ids",
            [](V const& r, V const& e, int64_t end) -> std::optional<V>
            {
                auto m = oe::mergeStopTokenIds({}, e, end);
                V out = m.value_or(V{});
                out.insert(out.end(), r.begin(), r.end());
                return out.empty() ? std::nullopt : std::optional<V>(out);
            }},
        {"eos appended without dedupe",
            [](V const& r, V const& e, int64_t end) -> std::optional<V>
            {
                V out = r;
                for (auto x : e)
                    if (x != end)
                        out.push_back(x);
                return out.empty() ? std::nullopt : std::optional<V>(out);
            }},
    };
    for (auto const& [name, fn] : mutants)
    {
        EXPECT_FALSE(checkMergeRule(fn).empty()) << "wrong variant not detected: " << name;
    }
}

using ReprFn = std::function<std::string(double)>;

Failures checkFloatRepr(ReprFn const& repr)
{
    std::vector<std::pair<double, char const*>> const cases
        = {{1.0, "1.0"}, {0.1, "0.1"}, {-0.0, "-0.0"}, {1e16, "1e+16"}, {1e15, "1000000000000000.0"}, {1e-5, "1e-05"},
            {0.0001, "0.0001"}, {5e-324, "5e-324"}, {1.7976931348623157e308, "1.7976931348623157e+308"}, {40.5, "40.5"},
            {0.30000000000000004, "0.30000000000000004"}, {123456789.123, "123456789.123"}, {std::nan(""), "nan"},
            {-std::numeric_limits<double>::infinity(), "-inf"}, {2.5e-7, "2.5e-07"}, {1e300, "1e+300"},
            {12345678901234567.0, "1.2345678901234568e+16"}};
    Failures failures;
    for (auto const& [value, expected] : cases)
    {
        if (repr(value) != expected)
        {
            failures.push_back(std::string(expected) + " got " + repr(value));
        }
    }
    return failures;
}

TEST(RequestRulesV04, PythonFloatRepr)
{
    auto const f = checkFloatRepr(oe::pyFloatRepr);
    EXPECT_TRUE(f.empty()) << joined(f);
    ReprFn const printfG = [](double v)
    {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", v);
        return std::string(buf);
    };
    EXPECT_FALSE(checkFloatRepr(printfG).empty()) << "wrong variant (%.17g) not detected";
}

using TraceFn
    = std::function<std::optional<std::vector<std::pair<std::string, std::string>>>(oe::RequestMetadata const&)>;

Failures checkTraceHeaders(TraceFn const& fn)
{
    using H = std::vector<std::pair<std::string, std::string>>;
    Failures failures;
    if (fn({{"x-other", "1"}}).has_value())
        failures.emplace_back("no trace keys -> None");
    if (fn({{"traceparent", "a"}, {"tracestate", "s"}, {"traceparent", "b"}})
        != H{{"traceparent", "b"}, {"tracestate", "s"}})
        failures.emplace_back("first arrival order, last value wins");
    if (fn({{"tracestate", "s"}, {"traceparent", "p"}}) != H{{"tracestate", "s"}, {"traceparent", "p"}})
        failures.emplace_back("arrival order kept");
    return failures;
}

TEST(RequestRulesV04, TraceHeaders)
{
    auto const f = checkTraceHeaders(oe::traceHeaders);
    EXPECT_TRUE(f.empty()) << joined(f);
    TraceFn const firstWins = [](oe::RequestMetadata const& md)
    {
        oe::RequestMetadata dedup;
        for (auto const& kv : md)
            if (std::none_of(dedup.begin(), dedup.end(), [&](auto const& d) { return d.first == kv.first; }))
                dedup.push_back(kv);
        return oe::traceHeaders(dedup);
    };
    TraceFn const sorted = [](oe::RequestMetadata const& md)
    {
        auto h = oe::traceHeaders(md);
        if (h)
            std::sort(h->begin(), h->end());
        return h;
    };
    EXPECT_FALSE(checkTraceHeaders(firstWins).empty()) << "wrong variant (first value wins) not detected";
    EXPECT_FALSE(checkTraceHeaders(sorted).empty()) << "wrong variant (sorted keys) not detected";
}

GenerateRequest baseRequest(std::vector<uint32_t> const& ids = {11, 12, 13})
{
    GenerateRequest req;
    req.set_request_id("v04");
    req.set_model("m");
    req.mutable_token_ids();
    for (auto id : ids)
        req.mutable_token_ids()->add_ids(id);
    return req;
}

oe::ModelConstants baseModel()
{
    oe::ModelConstants m;
    m.endId = 2;
    m.generationConfigEosTokenIds = {7, 2, 9};
    for (char const* f : {"temperature", "top_p", "top_k", "min_p", "frequency_penalty", "presence_penalty",
             "repetition_penalty", "seed"})
    {
        m.recordedRequestFields.insert(f);
        m.sampling[f] = oe::AcceptedValues{};
    }
    m.maxNumSequences = 8;
    m.maxNumTokens = 64;
    return m;
}

using ValidateFn
    = std::function<grpc::Status(GenerateRequest const&, oe::RequestMetadata const&, oe::ModelConstants const&)>;

//! Each case: how to modify the base request, metadata, expected status code, and the first words of the message.
Failures checkValidation(ValidateFn const& validate)
{
    using grpc::StatusCode;

    struct Case
    {
        char const* name;
        std::function<void(GenerateRequest&)> edit;
        oe::RequestMetadata metadata;
        StatusCode code;
        char const* messagePrefix;
    };

    auto const nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<Case> const cases = {
        {"valid", [](auto&) {}, {}, StatusCode::OK, ""},
        {"request_id empty", [](auto& r) { r.clear_request_id(); }, {}, StatusCode::INVALID_ARGUMENT,
            "request_id must"},
        {"model empty", [](auto& r) { r.clear_model(); }, {}, StatusCode::INVALID_ARGUMENT, "model must"},
        {"no input", [](auto& r) { r.clear_token_ids(); }, {}, StatusCode::INVALID_ARGUMENT, "exactly one of"},
        {"text prompt", [](auto& r) { r.set_prompt("hi"); }, {}, StatusCode::UNIMPLEMENTED, "text prompts"},
        {"text prompt + top_p 2 (Python rejects first)",
            [](auto& r)
            {
                r.set_prompt("hi");
                r.mutable_sampling()->set_top_p(2.0);
            },
            {}, StatusCode::INVALID_ARGUMENT, "require 0 <= top_p <= 1, got top_p=2.0"},
        {"temperature nan", [&](auto& r) { r.mutable_sampling()->set_temperature(nan); }, {},
            StatusCode::INVALID_ARGUMENT, "sampling.temperature must be finite, got nan"},
        {"temperature -1", [](auto& r) { r.mutable_sampling()->set_temperature(-1.0); }, {},
            StatusCode::INVALID_ARGUMENT, "require temperature >= 0, got temperature=-1.0"},
        {"top_k -1", [](auto& r) { r.mutable_sampling()->set_top_k(-1); }, {}, StatusCode::INVALID_ARGUMENT,
            "require top_k >= 0, got top_k=-1"},
        {"stop_text then temperature -1 (deferred UNIMPLEMENTED loses)",
            [](auto& r)
            {
                r.mutable_stopping()->add_conditions()->set_stop_text("x");
                r.mutable_sampling()->set_temperature(-1.0);
            },
            {}, StatusCode::INVALID_ARGUMENT, "require temperature"},
        {"stop_text alone", [](auto& r) { r.mutable_stopping()->add_conditions()->set_stop_text("x"); }, {},
            StatusCode::UNIMPLEMENTED, "stopping condition stop_text"},
        {"num_sequences 2 greedy",
            [](auto& r)
            {
                r.mutable_sampling()->set_num_sequences(2);
                r.mutable_sampling()->set_temperature(0.0);
            },
            {}, StatusCode::INVALID_ARGUMENT, "Greedy decoding"},
        {"num_sequences 2", [](auto& r) { r.mutable_sampling()->set_num_sequences(2); }, {}, StatusCode::UNIMPLEMENTED,
            "sampling.num_sequences > 1"},
        {"num_sequences 9 > launcher max", [](auto& r) { r.mutable_sampling()->set_num_sequences(9); }, {},
            StatusCode::INVALID_ARGUMENT, "sampling.num_sequences must be at most 8, got 9"},
        {"trtllm extra key", [](auto& r) { (*r.mutable_extra()->mutable_fields())["trtllm.x"].set_bool_value(true); },
            {}, StatusCode::UNIMPLEMENTED, "extra key 'trtllm.x'"},
        {"priority metadata", [](auto&) {}, {{"openengine-priority", "5"}}, StatusCode::UNIMPLEMENTED,
            "gRPC metadata key 'openengine-priority'"},
        {"dp rank not decimal", [](auto&) {}, {{"openengine-target-dp-rank", "x"}}, StatusCode::INVALID_ARGUMENT,
            "openengine-target-dp-rank must be"},
        {"empty prompt", [](auto& r) { r.mutable_token_ids()->clear_ids(); }, {}, StatusCode::INTERNAL,
            "list index out of range"},
        {"prompt too long",
            [](auto& r)
            {
                for (int i = 0; i < 62; ++i)
                    r.mutable_token_ids()->add_ids(1);
            },
            {}, StatusCode::INTERNAL, "The prompt length (65.0) should not exceed max_num_tokens (64)"},
        {"cache_salt 257 bytes", [](auto& r) { r.mutable_kv()->set_cache_salt(std::string(257, 'x')); }, {},
            StatusCode::INVALID_ARGUMENT, "cache_salt UTF-8 byte length (257)"},
        {"token above int32", [](auto& r) { r.mutable_token_ids()->add_ids(2147483648U); }, {}, StatusCode::INTERNAL,
            "Python integer 2147483648 out of bounds for int32"},
    };
    Failures failures;
    for (auto const& c : cases)
    {
        GenerateRequest req = baseRequest();
        c.edit(req);
        auto const status = validate(req, c.metadata, baseModel());
        if (status.error_code() != c.code || status.error_message().rfind(c.messagePrefix, 0) != 0)
        {
            failures.push_back(std::string(c.name) + ": got " + std::to_string(status.error_code()) + " '"
                + status.error_message() + "'");
        }
    }
    return failures;
}

TEST(RequestRulesV04, ValidationOrderAndCodes)
{
    auto const f = checkValidation(oe::validateRequest);
    EXPECT_TRUE(f.empty()) << joined(f);
    ValidateFn const unimplementedAsInvalid = [](auto const& r, auto const& md, auto const& m)
    {
        auto s = oe::validateRequest(r, md, m);
        return s.error_code() == grpc::StatusCode::UNIMPLEMENTED
            ? grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, s.error_message())
            : s;
    };
    ValidateFn const noDeferral = [](auto const& r, auto const& md, auto const& m)
    {
        for (auto const& c : r.stopping().conditions())
            if (c.has_stop_text())
                return grpc::Status(grpc::StatusCode::UNIMPLEMENTED, "stopping condition stop_text is not supported");
        return oe::validateRequest(r, md, m);
    };
    ValidateFn const offByOneBound = [](auto const& r, auto const& md, auto const& m)
    {
        auto model = m;
        model.maxNumTokens = *m.maxNumTokens - 1;
        return oe::validateRequest(r, md, model);
    };
    EXPECT_FALSE(checkValidation(unimplementedAsInvalid).empty()) << "wrong variant (codes) not detected";
    EXPECT_FALSE(checkValidation(noDeferral).empty()) << "wrong variant (no deferral) not detected";
    EXPECT_FALSE(checkValidation(offByOneBound).empty()) << "wrong variant (length bound) not detected";
}

TEST(RequestRulesV04, PromptLengthUsesCpSize)
{
    auto model = baseModel();
    model.maxNumTokens = 40;
    model.cpSize = 2;
    std::vector<uint32_t> ids(80, 1);
    EXPECT_TRUE(oe::validateRequest(baseRequest(ids), {}, model).ok());
    ids.push_back(1);
    auto const s = oe::validateRequest(baseRequest(ids), {}, model);
    EXPECT_EQ(s.error_code(), grpc::StatusCode::INTERNAL);
    EXPECT_EQ(s.error_message(), "The prompt length (40.5) should not exceed max_num_tokens (40)");
    model.enableChunkedPrefill = true;
    EXPECT_TRUE(oe::validateRequest(baseRequest(ids), {}, model).ok()) << "chunked prefill skips the bound";
}

TEST(RequestRulesV04, AcceptedValuesFollowConventions)
{
    // openengine_conventions.AcceptedValues.accepts / describe.
    oe::AcceptedValues range;
    range.form = oe::AcceptedValues::Form::kRange;
    range.min = oe::PyNumber{0.0, false, 0};
    range.max = oe::PyNumber{1.0, true, 1};
    range.maxExclusive = true;
    EXPECT_EQ(range.describe(), "values in [0.0, 1)");
    EXPECT_TRUE(range.accepts(0.0));
    EXPECT_FALSE(range.accepts(1.0));
    EXPECT_FALSE(range.accepts(std::nan("")));
    oe::AcceptedValues below;
    below.form = oe::AcceptedValues::Form::kRange;
    below.max = oe::PyNumber{2.5, false, 0};
    EXPECT_EQ(below.describe(), "values in (-inf, 2.5]");
    EXPECT_TRUE(below.accepts(-1e300));
    oe::AcceptedValues values;
    values.form = oe::AcceptedValues::Form::kValues;
    values.values = {oe::PyNumber{1.0, false, 0}, oe::PyNumber{0.0, true, 0}};
    EXPECT_EQ(values.describe(), "only 1.0, 0");
    EXPECT_TRUE(values.accepts(0.0));
    EXPECT_FALSE(values.accepts(0.5));
    EXPECT_FALSE(values.accepts(std::numeric_limits<double>::infinity()));
    oe::AcceptedValues any;
    EXPECT_TRUE(any.accepts(std::nan("")));
    oe::AcceptedValues none;
    none.form = oe::AcceptedValues::Form::kNone;
    EXPECT_EQ(none.describe(), "no value");
    EXPECT_FALSE(none.accepts(0.0));

    auto model = baseModel();
    model.sampling["min_p"] = values;
    GenerateRequest req = baseRequest();
    req.mutable_sampling()->set_min_p(0.5);
    auto const s = oe::validateRequest(req, {}, model);
    EXPECT_EQ(s.error_code(), grpc::StatusCode::UNIMPLEMENTED);
    EXPECT_EQ(s.error_message(),
        "sampling.min_p=0.5 is not supported by this engine: trtllm.params.min_p accepts only 1.0, 0");
    model.sampling.erase("seed");
    req = baseRequest();
    req.mutable_sampling()->set_seed(3);
    EXPECT_EQ(oe::validateRequest(req, {}, model).error_message(),
        "sampling.seed=3 is not supported by this engine: trtllm.params.seed accepts no value");
}

// ---------------------------------------------------------------------------------------------------------------
// Rules on the template tree (need D1_W5_TEMPLATE_ROOT).

std::filesystem::path bundleDir(char const* config)
{
    auto const root = tensorrt_llm::oehost::test::envPath("D1_W5_TEMPLATE_ROOT");
    return root.empty() ? root : root / config;
}

#define REQUIRE_BUNDLE(dir)                                                                                            \
    if ((dir).empty())                                                                                                 \
    {                                                                                                                  \
        GTEST_SKIP() << "D1_W5_TEMPLATE_ROOT is not set";                                                              \
    }

using BuildFn = std::function<pkl::Node*(pkl::Document&, GenerateRequest const&, uint64_t, oe::RequestMetadata const&)>;

pkl::Node* stateOf(pkl::Node* root, char const* key)
{
    return const_cast<pkl::Node*>(pkl::dictGet(root->as<pkl::Object>().state, key));
}

std::vector<pkl::Node*>& samplingItems(pkl::Node* root)
{
    pkl::Node* sp = stateOf(root, "sampling_params");
    return sp->as<pkl::Object>().args->as<pkl::Tuple>().items[0]->as<pkl::Tuple>().items;
}

pkl::Node* fieldOf(oe::RequestBuilderImpl const& impl, pkl::Node* root, char const* name)
{
    return samplingItems(root)[impl.samplingIndex(name)];
}

pkl::Node const* templateField(oe::RequestBuilderImpl const& impl, char const* name)
{
    return impl.getTemplateSamplingTuple()->as<pkl::Tuple>().items[impl.samplingIndex(name)];
}

BuildFn realBuild(oe::RequestBuilderImpl const& impl)
{
    return [&impl](pkl::Document& d, GenerateRequest const& r, uint64_t id, oe::RequestMetadata const& md)
    { return impl.buildTree(d, r, id, md); };
}

//! A wrong variant: the real build, then one sampling field rewritten by fix(document, request, current node).
BuildFn mutateField(oe::RequestBuilderImpl const& impl, char const* name,
    std::function<pkl::Node*(pkl::Document&, GenerateRequest const&, pkl::Node*)> fix)
{
    return [&impl, name, fix](pkl::Document& d, GenerateRequest const& r, uint64_t id, oe::RequestMetadata const& md)
    {
        pkl::Node* root = impl.buildTree(d, r, id, md);
        auto& items = samplingItems(root);
        items[impl.samplingIndex(name)] = fix(d, r, items[impl.samplingIndex(name)]);
        return root;
    };
}

Failures checkUnsetKeepsTemplate(oe::RequestBuilderImpl const& impl, BuildFn const& build)
{
    Failures failures;
    char const* const fields[] = {"temperature", "top_p", "top_k", "min_p", "frequency_penalty", "presence_penalty",
        "repetition_penalty", "seed", "min_tokens", "ignore_eos", "include_stop_str_in_output", "_stream_interval",
        "return_perf_metrics", "end_id", "pad_id", "n", "best_of"};
    pkl::Document d1;
    pkl::Node* plain = build(d1, baseRequest(), 1, {});
    for (char const* f : fields)
    {
        if (!pkl::deepEqual(fieldOf(impl, plain, f), templateField(impl, f)))
            failures.push_back(std::string("unset ") + f + " differs from the template");
    }
    GenerateRequest req = baseRequest();
    req.mutable_sampling()->set_temperature(0.25);
    pkl::Document d2;
    pkl::Node* withTemp = build(d2, req, 1, {});
    auto* t = fieldOf(impl, withTemp, "temperature");
    if (!t->is<double>() || t->as<double>() != 0.25)
        failures.emplace_back("requested temperature not applied");
    for (char const* f : {"top_p", "top_k", "repetition_penalty"})
        if (!pkl::deepEqual(fieldOf(impl, withTemp, f), templateField(impl, f)))
            failures.push_back(std::string("unset ") + f + " differs from the template when temperature is set");
    return failures;
}

Failures checkMaxTokens(oe::RequestBuilderImpl const& impl, BuildFn const& build)
{
    Failures failures;
    pkl::Document d;
    if (!fieldOf(impl, build(d, baseRequest(), 1, {}), "max_tokens")->is<pkl::None>())
        failures.emplace_back("unset max_tokens is not None");
    for (uint32_t n : {0U, 1U, 200U, 4294967295U})
    {
        GenerateRequest req = baseRequest();
        req.mutable_stopping()->set_max_tokens(n);
        pkl::Document dn;
        auto* node = fieldOf(impl, build(dn, req, 1, {}), "max_tokens");
        if (!node->is<pkl::Int>() || node->as<pkl::Int>().toUint64() != n)
            failures.push_back("max_tokens=" + std::to_string(n) + " not passed through (rank0 deduces it)");
    }
    return failures;
}

Failures checkTreeFields(oe::RequestBuilderImpl const& impl, BuildFn const& build)
{
    Failures failures;
    GenerateRequest req = baseRequest({1, 256, 2147483647U});
    req.mutable_sampling()->set_seed(18446744073709551615ULL);
    req.mutable_sampling()->set_top_k(3);
    req.mutable_kv()->set_cache_salt("");
    pkl::Document d;
    uint64_t const id = impl.clientIdFor(5);
    pkl::Node* root = build(d, req, id, {});
    auto const& tokens = stateOf(root, "_prompt_token_ids")->as<pkl::Tuple>().items;
    std::string const le("\x01\x00\x00\x00\x00\x01\x00\x00\xff\xff\xff\x7f", 12);
    if (tokens.size() != 2 || tokens[1]->as<pkl::Bytes>().data != le)
        failures.emplace_back("prompt bytes are not little-endian int32");
    auto const gotId = stateOf(root, "id")->as<pkl::Int>().toUint64();
    if (!gotId || *gotId != ((uint64_t{1} << 57) | 5))
        failures.emplace_back("id is not clientIdFor(5)");
    auto* salt = stateOf(root, "cache_salt");
    if (!salt->is<pkl::Str>() || !salt->as<pkl::Str>().utf8.empty())
        failures.emplace_back("empty cache_salt is not ''");
    auto* seed = fieldOf(impl, root, "seed");
    if (!seed->is<pkl::Int>() || seed->as<pkl::Int>().toUint64() != 18446744073709551615ULL)
        failures.emplace_back("seed is not the uint64 value");
    auto* topK = fieldOf(impl, root, "top_k");
    if (!topK->is<pkl::Int>())
        failures.emplace_back("top_k is not an int");
    auto* detok = fieldOf(impl, root, "detokenize");
    if (!detok->is<bool>() || detok->as<bool>())
        failures.emplace_back("unset detokenize is not False");
    auto const& provided = fieldOf(impl, root, "_request_provided_fields")->as<pkl::FrozenSet>().items;
    std::vector<std::string> names;
    for (auto* n : provided)
        names.push_back(n->as<pkl::Str>().utf8);
    std::sort(names.begin(), names.end());
    if (names != std::vector<std::string>{"seed", "top_k"})
        failures.emplace_back("_request_provided_fields is not {seed, top_k}");
    pkl::Document d2;
    pkl::Node* noSalt = build(d2, baseRequest(), id, {});
    if (!stateOf(noSalt, "cache_salt")->is<pkl::None>())
        failures.emplace_back("unset cache_salt is not None");
    return failures;
}

class RequestBuilderBundleTest : public ::testing::TestWithParam<char const*>
{
};

TEST_P(RequestBuilderBundleTest, LoadsAndReproducesTemplate)
{
    auto const dir = bundleDir(GetParam());
    REQUIRE_BUNDLE(dir);
    auto impl = oe::RequestBuilderImpl::load(dir.string()); // load() itself rebuilds the template and compares
    pkl::Document d;
    pkl::Node* rebuilt = impl->buildTree(d, impl->getTemplateRequest(), impl->getTemplateClientId(), {});
    EXPECT_TRUE(pkl::deepEqual(rebuilt, impl->getTemplateRoot()));
    auto const frame = impl->build(impl->getTemplateRequest(), impl->getTemplateClientId(), {});
    ASSERT_TRUE(frame.status.ok()) << frame.status.error_message();
    auto const decoded = pkl::Decoder().decode(frame.frame);
    EXPECT_TRUE(pkl::deepEqual(decoded.getRoot(), impl->getTemplateRoot()));
}

TEST_P(RequestBuilderBundleTest, UnsetSamplingKeepsTemplateValues)
{
    auto const dir = bundleDir(GetParam());
    REQUIRE_BUNDLE(dir);
    auto impl = oe::RequestBuilderImpl::load(dir.string());
    auto const f = checkUnsetKeepsTemplate(*impl, realBuild(*impl));
    EXPECT_TRUE(f.empty()) << joined(f);
    // Wrong variants: protocol default instead of the template value, launcher constants replaced.
    auto const protocolDefault = mutateField(*impl, "repetition_penalty",
        [](pkl::Document& d, GenerateRequest const& r, pkl::Node* cur)
        { return r.sampling().has_repetition_penalty() ? cur : d.makeFloat(1.0); });
    auto const streamIntervalConst = mutateField(
        *impl, "_stream_interval", [](pkl::Document& d, GenerateRequest const&, pkl::Node*) { return d.makeInt(7); });
    auto const ignoresRequest = mutateField(*impl, "temperature",
        [&impl](pkl::Document&, GenerateRequest const&, pkl::Node*)
        { return const_cast<pkl::Node*>(templateField(*impl, "temperature")); });
    EXPECT_FALSE(checkUnsetKeepsTemplate(*impl, protocolDefault).empty())
        << "wrong variant (protocol default) not detected";
    EXPECT_FALSE(checkUnsetKeepsTemplate(*impl, streamIntervalConst).empty())
        << "wrong variant (_stream_interval) not detected";
    EXPECT_FALSE(checkUnsetKeepsTemplate(*impl, ignoresRequest).empty())
        << "wrong variant (ignores request) not detected";
}

TEST_P(RequestBuilderBundleTest, MaxTokensPassThrough)
{
    auto const dir = bundleDir(GetParam());
    REQUIRE_BUNDLE(dir);
    auto impl = oe::RequestBuilderImpl::load(dir.string());
    auto const f = checkMaxTokens(*impl, realBuild(*impl));
    EXPECT_TRUE(f.empty()) << joined(f);
    auto const clipped = mutateField(*impl, "max_tokens",
        [](pkl::Document& d, GenerateRequest const& r, pkl::Node* cur)
        { return r.stopping().has_max_tokens() && r.stopping().max_tokens() > 128 ? d.makeInt(128) : cur; });
    auto const deduced = mutateField(*impl, "max_tokens",
        [](pkl::Document& d, GenerateRequest const& r, pkl::Node* cur)
        { return r.stopping().has_max_tokens() ? cur : d.makeInt(128 - r.token_ids().ids_size()); });
    EXPECT_FALSE(checkMaxTokens(*impl, clipped).empty()) << "wrong variant (clip to max_seq_len) not detected";
    EXPECT_FALSE(checkMaxTokens(*impl, deduced).empty()) << "wrong variant (deduce unset) not detected";
}

TEST_P(RequestBuilderBundleTest, TreeFields)
{
    auto const dir = bundleDir(GetParam());
    REQUIRE_BUNDLE(dir);
    auto impl = oe::RequestBuilderImpl::load(dir.string());
    auto const f = checkTreeFields(*impl, realBuild(*impl));
    EXPECT_TRUE(f.empty()) << joined(f);
    auto const detokTrue = mutateField(
        *impl, "detokenize", [](pkl::Document& d, GenerateRequest const&, pkl::Node*) { return d.makeBool(true); });
    auto const noneProvided = mutateField(*impl, "_request_provided_fields",
        [](pkl::Document& d, GenerateRequest const&, pkl::Node*) { return d.make(pkl::FrozenSet{}); });
    EXPECT_FALSE(checkTreeFields(*impl, detokTrue).empty()) << "wrong variant (detokenize) not detected";
    EXPECT_FALSE(checkTreeFields(*impl, noneProvided).empty()) << "wrong variant (provided fields) not detected";
}

TEST_P(RequestBuilderBundleTest, LauncherConstantsAndRejectedTemplates)
{
    auto const dir = bundleDir(GetParam());
    REQUIRE_BUNDLE(dir);
    auto impl = oe::RequestBuilderImpl::load(dir.string());
    auto const* rpm = templateField(*impl, "return_perf_metrics");
    ASSERT_TRUE(rpm->is<bool>());
    EXPECT_FALSE(rpm->as<bool>());
    if (std::string(GetParam()) == "auto_gc")
    {
        auto const* si = templateField(*impl, "_stream_interval");
        ASSERT_TRUE(si->is<pkl::Int>());
        EXPECT_EQ(si->as<pkl::Int>().toInt64(), 4) << "auto_gc runs with stream_interval=4";
    }
    namespace fs = std::filesystem;
    auto const tmp
        = fs::temp_directory_path() / ("w5-bad-" + std::string(GetParam()) + "-" + std::to_string(::getpid()));
    auto const copy = [&](char const* name)
    {
        fs::remove_all(tmp / name);
        fs::create_directories(tmp / name);
        for (auto const& e : fs::directory_iterator(dir))
            fs::copy_file(e.path(), tmp / name / e.path().filename());
        return tmp / name;
    };
    auto const perf = copy("perf");
    auto fields = nlohmann::json::parse(tensorrt_llm::oehost::test::readFile(perf / "fields.json"));
    fields["model"]["return_perf_metrics"] = true;
    tensorrt_llm::oehost::test::writeFile(perf / "fields.json", fields.dump());
    EXPECT_THROW(oe::RequestBuilderImpl::load(perf.string()), std::runtime_error);
    auto const tampered = copy("sha");
    std::string pkl = tensorrt_llm::oehost::test::readFile(tampered / "request_template.pkl");
    pkl[pkl.size() / 2] ^= 0x01;
    tensorrt_llm::oehost::test::writeFile(tampered / "request_template.pkl", pkl);
    EXPECT_THROW(oe::RequestBuilderImpl::load(tampered.string()), std::runtime_error);
    fs::remove_all(tmp);
}

TEST_P(RequestBuilderBundleTest, CancelFrame)
{
    auto const dir = bundleDir(GetParam());
    REQUIRE_BUNDLE(dir);
    auto builder = oe::RequestBuilder::load(dir.string());
    auto const id = builder->clientIdFor(42);
    auto const cancel = builder->buildCancel(id);
    ASSERT_TRUE(cancel.status.ok());
    auto const doc = pkl::Decoder().decode(cancel.frame);
    auto const& obj = doc.getRoot()->as<pkl::Object>();
    EXPECT_EQ(obj.op, pkl::ObjectOp::kNewObj);
    EXPECT_EQ(obj.callable->as<pkl::Global>().name, "CancellingRequest");
    EXPECT_EQ(obj.callable->as<pkl::Global>().module, "tensorrt_llm.executor.request");
    EXPECT_EQ(pkl::dictGet(obj.state, "id")->as<pkl::Int>().toUint64(), id);
    auto const rejected = builder->build(baseRequest({}), id);
    EXPECT_EQ(rejected.status.error_code(), grpc::StatusCode::INTERNAL);
    EXPECT_TRUE(rejected.frame.empty());
}

//! Requests that exercise the derived values: stop ids (with duplicates, end_id, eos ids), include_stop, ignore_eos.
std::vector<GenerateRequest> derivedCases()
{
    std::vector<GenerateRequest> out;
    std::vector<std::vector<uint32_t>> const stops = {{}, {5, 5, 2}, {7}, {9, 7, 9}, {11, 5, 3, 4}, {2, 3}};
    for (std::size_t i = 0; i < stops.size(); ++i)
    {
        GenerateRequest req = baseRequest(std::vector<uint32_t>(i + 1, 7));
        for (auto id : stops[i])
            req.mutable_stopping()->add_conditions()->set_stop_token_id(id);
        if (i % 2 == 1)
            req.mutable_stopping()->set_include_stop_in_output(i % 4 == 1);
        if (i % 3 == 2)
            req.mutable_stopping()->set_ignore_eos(true);
        if (i % 2 == 0)
            req.mutable_stopping()->set_max_tokens(static_cast<uint32_t>(9 * i));
        out.push_back(req);
    }
    return out;
}

TEST_P(RequestBuilderBundleTest, DerivedParamsMatchTheFrame)
{
    auto const dir = bundleDir(GetParam());
    REQUIRE_BUNDLE(dir);
    auto impl = oe::RequestBuilderImpl::load(dir.string());
    auto const& model = impl->getModel();
    for (auto const& req : derivedCases())
    {
        auto const built = impl->build(req, impl->clientIdFor(1), {});
        ASSERT_TRUE(built.status.ok()) << built.status.error_message();
        auto const doc = pkl::Decoder().decode(built.frame);
        auto const fromFrame = impl->derivedFrom(doc.getRoot());
        std::vector<int64_t> requested;
        for (auto const& c : req.stopping().conditions())
            requested.push_back(c.stop_token_id());
        auto const merged = oe::mergeStopTokenIds(requested, model.generationConfigEosTokenIds, model.endId);
        EXPECT_EQ(built.derived.stopTokenIds, merged.value_or(std::vector<int64_t>{}));
        EXPECT_EQ(built.derived.stopTokenIds, fromFrame.stopTokenIds);
        EXPECT_EQ(built.derived.endId, model.endId);
        EXPECT_EQ(built.derived.includeStopStrInOutput, fromFrame.includeStopStrInOutput);
        EXPECT_EQ(built.derived.ignoreEos, req.stopping().has_ignore_eos() && req.stopping().ignore_eos());
        EXPECT_EQ(built.derived.maxTokens.has_value(), req.stopping().has_max_tokens());
        EXPECT_EQ(built.derived.promptTokens, static_cast<uint32_t>(req.token_ids().ids_size()));
    }
    EXPECT_EQ(impl->build(baseRequest({}), 1, {}).derived.promptTokens, 0U) << "a rejected build has no derived values";
}

#ifdef OEHOST_W5_HAVE_FORMATTER
//! The formatter's own derivation (formatter.h deriveFormatParams) against DerivedParams of the built frame.
using DeriveFn = std::function<oe::FormatParams(GenerateRequest const&, oe::FormatDefaults const&)>;

Failures checkFormatterParity(oe::RequestBuilderImpl const& impl, oe::FormatDefaults const& defaults,
    std::vector<GenerateRequest> const& requests, DeriveFn const& derive)
{
    Failures failures;
    for (std::size_t i = 0; i < requests.size(); ++i)
    {
        auto const built = impl.build(requests[i], impl.clientIdFor(i), {});
        if (!built.status.ok())
            continue;
        auto const p = derive(requests[i], defaults);
        if (p.stopTokenIds != built.derived.stopTokenIds || p.endId.value_or(-1) != built.derived.endId
            || p.includeStopInOutput != built.derived.includeStopStrInOutput
            || p.promptTokens != built.derived.promptTokens)
        {
            failures.push_back("request " + std::to_string(i) + " (" + requests[i].request_id() + ")");
        }
    }
    return failures;
}

std::string base64Decode(std::string const& in)
{
    static std::string const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    uint32_t acc = 0;
    int bits = 0;
    for (char c : in)
    {
        auto const pos = alphabet.find(c);
        if (pos == std::string::npos)
            break;
        acc = (acc << 6) | static_cast<uint32_t>(pos);
        bits += 6;
        if (bits >= 8)
        {
            bits -= 8;
            out += static_cast<char>((acc >> bits) & 0xFF);
        }
    }
    return out;
}

TEST_P(RequestBuilderBundleTest, FormatterDerivationMatchesTheFrame)
{
    auto const dir = bundleDir(GetParam());
    REQUIRE_BUNDLE(dir);
    auto impl = oe::RequestBuilderImpl::load(dir.string());
    auto const defaults
        = oe::FormatDefaults::fromTemplateFields(tensorrt_llm::oehost::test::readFile(dir / "fields.json"));
    std::vector<GenerateRequest> requests = derivedCases();
    // With D1_W5_CORPUS_DIR: every request of the V-05 corpus as well.
    auto const corpus = tensorrt_llm::oehost::test::envPath("D1_W5_CORPUS_DIR");
    if (!corpus.empty())
    {
        std::istringstream lines(tensorrt_llm::oehost::test::readFile(corpus / "v05_requests.jsonl"));
        for (std::string line; std::getline(lines, line);)
        {
            GenerateRequest req;
            ASSERT_TRUE(
                req.ParseFromString(base64Decode(nlohmann::json::parse(line).at("request_b64").get<std::string>())));
            requests.push_back(req);
        }
    }
    auto const f = checkFormatterParity(*impl, defaults, requests, oe::deriveFormatParams);
    EXPECT_TRUE(f.empty()) << requests.size() << " requests" << joined(f);
    RecordProperty("parity_requests", static_cast<int>(requests.size()));
    DeriveFn const dedupes = [](GenerateRequest const& r, oe::FormatDefaults const& d)
    {
        auto p = oe::deriveFormatParams(r, d);
        std::vector<int64_t> u;
        for (auto id : p.stopTokenIds)
            if (std::find(u.begin(), u.end(), id) == u.end())
                u.push_back(id);
        p.stopTokenIds = u;
        return p;
    };
    DeriveFn const flipsIncludeStop = [](GenerateRequest const& r, oe::FormatDefaults const& d)
    {
        auto p = oe::deriveFormatParams(r, d);
        p.includeStopInOutput = !p.includeStopInOutput;
        return p;
    };
    EXPECT_FALSE(checkFormatterParity(*impl, defaults, requests, dedupes).empty())
        << "wrong variant (dedupe) not detected";
    EXPECT_FALSE(checkFormatterParity(*impl, defaults, requests, flipsIncludeStop).empty())
        << "wrong variant (include_stop flipped) not detected";
}
#endif

INSTANTIATE_TEST_SUITE_P(
    Configs, RequestBuilderBundleTest, ::testing::Values("base", "no_eos", "auto_gc", "cp2", "chunked"));

} // namespace
