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

// StreamFormatter, one case per branch of the Python host's behavior table (W1 inventory section 3: result.py
// _handle_sequence, streaming.py _format_result, formatting.py _finish_event / _usage / _engine_error_response,
// errata E-08 and E-09). Every case also runs as a positive control: a deliberately wrong expectation must not match.

#include "tensorrt_llm/openengine_host/formatter.h"

#include <google/protobuf/text_format.h>
#include <gtest/gtest.h>

#include <functional>
#include <string>
#include <vector>

namespace
{

using namespace tensorrt_llm::oehost;
namespace oe = openengine::v1;

struct Step
{
    ResponseItem item;
    bool terminal = false; //!< expected Output::terminal
    bool abort = false;    //!< expected Output::abortEngine
};

struct Case
{
    std::string name;
    FormatParams params;
    std::vector<Step> steps;
    std::vector<std::string> expected; //!< text-format GenerateResponse, all steps concatenated
    std::uint32_t completionTokens = 0;
};

ResponseItem result(std::vector<std::int32_t> tokens, FinishReason reason = FinishReason::kNotFinished,
    bool isFinal = false, std::uint32_t cached = 0)
{
    ResponseItem i;
    i.kind = ResponseItem::Kind::kResult;
    i.isFinal = isFinal;
    i.cachedTokens = cached;
    i.result.outputTokenIds = {std::move(tokens)};
    i.result.finishReasons = {static_cast<std::int32_t>(reason)};
    i.result.isFinal = isFinal;
    return i;
}

ResponseItem error(std::string message)
{
    ResponseItem i;
    i.kind = ResponseItem::Kind::kError;
    i.errorMessage = std::move(message);
    return i;
}

FormatParams params(std::vector<std::int64_t> stopIds = {}, bool includeStop = false)
{
    FormatParams p;
    p.requestId = "r";
    p.promptTokens = 5;
    p.endId = 2;
    p.stopTokenIds = std::move(stopIds);
    p.includeStopInOutput = includeStop;
    return p;
}

std::string tok(std::vector<int> ids)
{
    std::string s = "request_id: 'r' token { output_index: 0";
    for (int id : ids)
    {
        s += " tokens { token_id: " + std::to_string(id) + " }";
    }
    return s + " }";
}

std::string usage(int completion, int cached = 0)
{
    return " usage { prompt_tokens: 5 completion_tokens: " + std::to_string(completion) + " total_tokens: "
        + std::to_string(5 + completion) + " cached_prompt_tokens: " + std::to_string(cached) + " }";
}

std::string fin(std::string body, int completion, int cached = 0)
{
    return "request_id: 'r' finished { output_index: 0 " + body + " }" + usage(completion, cached);
}

std::string err(std::string message, int completion, int cached = 0)
{
    return "request_id: 'r' error { code: ERROR_CODE_INTERNAL message: '" + message + "' }" + usage(completion, cached);
}

std::vector<Case> cases()
{
    std::vector<Case> c;
    c.push_back(
        {"token_events_per_step", params(), {{result({11})}, {result({12, 13})}}, {tok({11}), tok({12, 13})}, 3});
    c.push_back({"empty_step_sends_nothing", params(), {{result({})}, {result({4})}}, {tok({4})}, 1});
    // E-08: the step that reaches max_tokens yields a token event and then a finished event, never merged.
    c.push_back({"max_tokens_1", params(), {{result({9}, FinishReason::kLength, true), true}},
        {tok({9}), fin("reason: FINISH_REASON_LENGTH", 1)}, 1});
    c.push_back({"length_without_new_token", params(), {{result({9})}, {result({}, FinishReason::kLength, true), true}},
        {tok({9}), fin("reason: FINISH_REASON_LENGTH", 1)}, 1});
    // END_ID: the EOS token stays in the output and usage; stop_match reports end_id.
    c.push_back({"end_id", params(), {{result({7})}, {result({2}, FinishReason::kEndId, true), true}},
        {tok({7}), tok({2}), fin("reason: FINISH_REASON_STOP stop_match { eos_token_id: 2 }", 2)}, 2});
    // E-09: STOP_WORDS trims the stop token (usage counts the trimmed list) and reports stop_token_id.
    c.push_back(
        {"stop_words_trimmed", params({50, 60}), {{result({7})}, {result({60}, FinishReason::kStopWords, true), true}},
            {tok({7}), fin("reason: FINISH_REASON_STOP stop_match { stop_token_id: 60 }", 1)}, 1});
    // include_stop_in_output (Q3): no trimming.
    c.push_back({"stop_words_kept", params({50, 60}, true),
        {{result({7})}, {result({60}, FinishReason::kStopWords, true), true}},
        {tok({7}), tok({60}), fin("reason: FINISH_REASON_STOP stop_match { stop_token_id: 60 }", 2)}, 2});
    // First matching stop word in stop_token_ids order wins.
    c.push_back({"stop_words_first_match", params({60, 60}), {{result({60}, FinishReason::kStopWords, true), true}},
        {fin("reason: FINISH_REASON_STOP stop_match { stop_token_id: 60 }", 0)}, 0});
    // STOP_WORDS whose tail matches no stop token id: stop_reason stays None, eos_token_id = end_id.
    c.push_back({"stop_words_no_match", params({50}), {{result({8}, FinishReason::kStopWords, true), true}},
        {tok({8}), fin("reason: FINISH_REASON_STOP stop_match { eos_token_id: 2 }", 1)}, 1});
    // A stop token already streamed in an earlier step is still trimmed from usage.
    c.push_back(
        {"stop_words_already_sent", params({60}), {{result({60})}, {result({}, FinishReason::kStopWords, true), true}},
            {tok({60}), fin("reason: FINISH_REASON_STOP stop_match { stop_token_id: 60 }", 0)}, 0});
    c.push_back({"timed_out", params(), {{result({3}, FinishReason::kTimedOut, true), true}},
        {tok({3}), fin("reason: FINISH_REASON_CANCELLED message: 'generation timed out'", 1)}, 1});
    c.push_back({"cancelled", params(), {{result({4})}, {result({}, FinishReason::kCancelled, true, 3), true}},
        {tok({4}), fin("reason: FINISH_REASON_CANCELLED", 1, 3)}, 1});
    // CANCELLED on a non-final result: the finished event goes out once, the stream continues until is_final.
    c.push_back({"cancelled_not_final", params(),
        {{result({4}, FinishReason::kCancelled, false)}, {result({5}, FinishReason::kCancelled, true), true}},
        {tok({4}), fin("reason: FINISH_REASON_CANCELLED", 1), tok({5})}, 2});
    // cached_tokens is overwritten by every response and always reported.
    c.push_back({"cached_tokens_latest", params(),
        {{result({1}, FinishReason::kNotFinished, false, 4)}, {result({2}, FinishReason::kLength, true, 6), true}},
        {tok({1}), tok({2}), fin("reason: FINISH_REASON_LENGTH", 2, 6)}, 2});
    // ErrorResponse / RequestError: INTERNAL, not retryable, with usage; the engine request is aborted.
    c.push_back({"engine_error", params(), {{result({1, 2})}, {error("max_tokens must be positive"), true, true}},
        {tok({1, 2}), err("max_tokens must be positive", 2)}, 2});
    // Unknown finish reason on a final result: ValueError after the tokens were appended.
    c.push_back({"not_finished_but_final", params(), {{result({5}, FinishReason::kNotFinished, true), true, true}},
        {err("Unknown finish reason: FinishReason.NOT_FINISHED", 1)}, 1});
    ResponseItem noBeams = result({});
    noBeams.result.outputTokenIds.clear();
    c.push_back({"no_output_beams", params(), {{noBeams, true, true}}, {err("list index out of range", 0)}, 0});
    // Nothing after a terminal output.
    c.push_back({"ignored_after_terminal", params(), {{result({9}, FinishReason::kLength, true), true}, {result({10})}},
        {tok({9}), fin("reason: FINISH_REASON_LENGTH", 1)}, 1});
    return c;
}

std::vector<oe::GenerateResponse> parseAll(std::vector<std::string> const& texts)
{
    std::vector<oe::GenerateResponse> out;
    for (auto const& text : texts)
    {
        oe::GenerateResponse r;
        EXPECT_TRUE(google::protobuf::TextFormat::ParseFromString(text, &r)) << text;
        out.push_back(r);
    }
    return out;
}

//! Byte equality of the serialized messages (deterministic serialization of the same message type).
bool sameMessages(std::vector<oe::GenerateResponse> const& a, std::vector<oe::GenerateResponse> const& b)
{
    if (a.size() != b.size())
    {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        if (a[i].SerializeAsString() != b[i].SerializeAsString())
        {
            return false;
        }
    }
    return true;
}

struct Run
{
    std::vector<oe::GenerateResponse> messages;
    bool flagsOk = true;
    std::uint32_t completion = 0;
};

Run runCase(Case const& c)
{
    StreamFormatter f(c.params);
    Run run;
    for (auto const& step : c.steps)
    {
        StreamFormatter::Output out;
        f.format(step.item, out);
        run.flagsOk = run.flagsOk && out.terminal == step.terminal && out.abortEngine == step.abort;
        run.messages.insert(run.messages.end(), out.messages.begin(), out.messages.end());
    }
    run.completion = f.usage().completionTokens;
    return run;
}

std::string dump(std::vector<oe::GenerateResponse> const& m)
{
    std::string s;
    for (auto const& r : m)
    {
        s += r.ShortDebugString() + "\n";
    }
    return s;
}

TEST(Formatter, PythonBehaviorTable)
{
    for (auto const& c : cases())
    {
        SCOPED_TRACE(c.name);
        auto const run = runCase(c);
        auto const want = parseAll(c.expected);
        EXPECT_TRUE(sameMessages(run.messages, want)) << "got:\n" << dump(run.messages) << "want:\n" << dump(want);
        EXPECT_TRUE(run.flagsOk);
        EXPECT_EQ(run.completion, c.completionTokens);
    }
}

//! Positive controls: the comparison must reject a wrong expectation for every case (merged max_tokens step,
//! missing trim, wrong usage, missing message).
TEST(Formatter, PositiveControls)
{
    std::vector<std::function<void(std::vector<oe::GenerateResponse>&)>> const mutations{
        [](auto& m) { m.pop_back(); },
        [](auto& m) { m.back().mutable_usage()->set_completion_tokens(m.back().usage().completion_tokens() + 1); },
        [](auto& m) { m.push_back(m.back()); },
        [](auto& m)
        {
            if (m.size() >= 2 && m[m.size() - 2].has_token() && m.back().has_finished())
            {
                // The merged form the Python host never sends: one message with tokens and usage (E-08).
                auto merged = m[m.size() - 2];
                *merged.mutable_usage() = m.back().usage();
                m.pop_back();
                m.back() = merged;
            }
            else
            {
                m.back().set_request_id("other");
            }
        },
    };
    std::size_t rejected = 0;
    std::size_t total = 0;
    for (auto const& c : cases())
    {
        auto const run = runCase(c);
        for (auto const& mutate : mutations)
        {
            auto wrong = parseAll(c.expected);
            mutate(wrong);
            ++total;
            if (!sameMessages(run.messages, wrong))
            {
                ++rejected;
            }
            else
            {
                ADD_FAILURE() << c.name << ": a wrong expectation matched";
            }
        }
    }
    EXPECT_EQ(rejected, total);
}

TEST(Formatter, ErrorResponseHelper)
{
    auto const r
        = makeErrorResponse("q", "response consumer stalled", UsageCounts{3, 4, 0}, oe::ERROR_CODE_OVERLOADED, true);
    EXPECT_EQ(r.request_id(), "q");
    EXPECT_EQ(r.error().code(), oe::ERROR_CODE_OVERLOADED);
    EXPECT_TRUE(r.error().retryable());
    EXPECT_EQ(r.usage().total_tokens(), 7U);
    EXPECT_TRUE(r.usage().has_cached_prompt_tokens());
}

TEST(Formatter, DeriveFormatParams)
{
    FormatDefaults d;
    d.endId = 2;
    d.generationConfigEos = {2, 7, 9, 5};
    oe::GenerateRequest req;
    req.set_request_id("abc");
    for (int id : {1, 2, 3})
    {
        req.mutable_token_ids()->add_ids(id);
    }
    for (int id : {5, 5, 7})
    {
        req.mutable_stopping()->add_conditions()->set_stop_token_id(id);
    }
    auto p = deriveFormatParams(req, d);
    EXPECT_EQ(p.requestId, "abc");
    EXPECT_EQ(p.promptTokens, 3U);
    EXPECT_EQ(p.stopTokenIds, (std::vector<std::int64_t>{5, 5, 7, 9})); // request order kept, eos appended once
    EXPECT_FALSE(p.includeStopInOutput);
    req.mutable_stopping()->set_include_stop_in_output(true);
    EXPECT_TRUE(deriveFormatParams(req, d).includeStopInOutput);
    d.includeStopInOutputDefault = true;
    req.mutable_stopping()->set_include_stop_in_output(false);
    EXPECT_FALSE(deriveFormatParams(req, d).includeStopInOutput);
    oe::GenerateRequest bare;
    EXPECT_EQ(deriveFormatParams(bare, d).stopTokenIds, (std::vector<std::int64_t>{7, 9, 5}));
}

TEST(Formatter, DefaultsFromTemplateFields)
{
    auto const d = FormatDefaults::fromTemplateFields(R"({
        "model": {"end_id": 151645, "generation_config_eos_token_ids": [151645, 151643]},
        "sampling_params": {"fields": [{"index": 0, "name": "end_id", "value": {"type": "int", "value": 151645}},
            {"index": 9, "name": "include_stop_str_in_output", "value": {"type": "bool", "value": false}}]}})");
    EXPECT_EQ(d.endId.value_or(-1), 151645);
    EXPECT_EQ(d.generationConfigEos, (std::vector<std::int64_t>{151645, 151643}));
    EXPECT_FALSE(d.includeStopInOutputDefault);
    EXPECT_THROW((void) FormatDefaults::fromTemplateFields(R"({"model": {"end_id": 1}})"), std::runtime_error);
}

} // namespace
