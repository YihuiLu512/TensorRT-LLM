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

#include "tensorrt_llm/openengine_host/formatter.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace tensorrt_llm::oehost
{

namespace oe = openengine::v1;

namespace
{

//! str() of a nanobind FinishReason, as the Python host prints it in "Unknown finish reason: ...".
std::string finishReasonText(std::int32_t value)
{
    switch (static_cast<FinishReason>(value))
    {
    case FinishReason::kNotFinished: return "FinishReason.NOT_FINISHED";
    case FinishReason::kEndId: return "FinishReason.END_ID";
    case FinishReason::kStopWords: return "FinishReason.STOP_WORDS";
    case FinishReason::kLength: return "FinishReason.LENGTH";
    case FinishReason::kTimedOut: return "FinishReason.TIMED_OUT";
    case FinishReason::kCancelled: return "FinishReason.CANCELLED";
    }
    return std::to_string(value);
}

void fillUsage(oe::Usage& usage, UsageCounts const& counts)
{
    usage.set_prompt_tokens(counts.promptTokens);
    usage.set_completion_tokens(counts.completionTokens);
    usage.set_total_tokens(counts.promptTokens + counts.completionTokens);
    usage.set_cached_prompt_tokens(counts.cachedTokens);
}

nlohmann::json const& requireKey(nlohmann::json const& object, char const* key, char const* where)
{
    if (!object.is_object() || !object.contains(key))
    {
        throw std::runtime_error(std::string("template fields.json: missing ") + where + key);
    }
    return object.at(key);
}

} // namespace

FormatDefaults FormatDefaults::fromTemplateFields(std::string_view fieldsJson)
{
    auto const root = nlohmann::json::parse(fieldsJson);
    auto const& model = requireKey(root, "model", "");
    FormatDefaults d;
    auto const& endId = requireKey(model, "end_id", "model.");
    if (!endId.is_null())
    {
        d.endId = endId.get<std::int64_t>();
    }
    for (auto const& id : requireKey(model, "generation_config_eos_token_ids", "model."))
    {
        d.generationConfigEos.push_back(id.get<std::int64_t>());
    }
    bool found = false;
    for (auto const& field : requireKey(requireKey(root, "sampling_params", ""), "fields", "sampling_params."))
    {
        if (field.value("name", "") == "include_stop_str_in_output")
        {
            d.includeStopInOutputDefault
                = requireKey(field.at("value"), "value", "include_stop_str_in_output.").get<bool>();
            found = true;
        }
    }
    if (!found)
    {
        throw std::runtime_error("template fields.json: no sampling_params field include_stop_str_in_output");
    }
    return d;
}

FormatParams deriveFormatParams(oe::GenerateRequest const& request, FormatDefaults const& d)
{
    FormatParams p;
    p.requestId = request.request_id();
    p.promptTokens = request.has_token_ids() ? static_cast<std::uint32_t>(request.token_ids().ids_size()) : 0;
    p.endId = d.endId;
    for (auto const& condition : request.stopping().conditions())
    {
        if (condition.has_stop_token_id())
        {
            p.stopTokenIds.push_back(condition.stop_token_id());
        }
    }
    for (auto const id : d.generationConfigEos)
    {
        if ((!d.endId || id != *d.endId)
            && std::find(p.stopTokenIds.begin(), p.stopTokenIds.end(), id) == p.stopTokenIds.end())
        {
            p.stopTokenIds.push_back(id);
        }
    }
    p.includeStopInOutput = request.stopping().has_include_stop_in_output()
        ? request.stopping().include_stop_in_output()
        : d.includeStopInOutputDefault;
    return p;
}

oe::GenerateResponse makeErrorResponse(std::string const& requestId, std::string const& message,
    UsageCounts const& usage, oe::ErrorCode code, bool retryable)
{
    oe::GenerateResponse r;
    r.set_request_id(requestId);
    auto* error = r.mutable_error();
    error->set_code(code);
    error->set_message(message);
    error->set_retryable(retryable);
    fillUsage(*r.mutable_usage(), usage);
    return r;
}

StreamFormatter::StreamFormatter(FormatParams params)
    : mParams(std::move(params))
{
}

UsageCounts StreamFormatter::usage() const
{
    return UsageCounts{mParams.promptTokens, static_cast<std::uint32_t>(mTokens.size()), mCachedTokens};
}

FormatParams const& StreamFormatter::getParams() const noexcept
{
    return mParams;
}

bool StreamFormatter::isTerminal() const noexcept
{
    return mTerminal;
}

std::vector<std::int32_t> const& StreamFormatter::getTokens() const noexcept
{
    return mTokens;
}

void StreamFormatter::fail(std::string const& message, Output& out)
{
    // The servicer's "failed after acceptance" branch: abort the engine request, then one INTERNAL error event.
    out.messages.push_back(makeErrorResponse(mParams.requestId, message, usage()));
    out.terminal = true;
    out.abortEngine = true;
    mTerminal = true;
}

void StreamFormatter::format(ResponseItem const& item, Output& out)
{
    if (mTerminal)
    {
        return;
    }
    if (item.kind == ResponseItem::Kind::kError)
    {
        // ErrorResponse / LlmResponse.error_msg: _handle_background_error raises RequestError(error_msg) and the
        // servicer reports str(error).
        fail(item.errorMessage, out);
        return;
    }
    formatResult(item, out);
}

void StreamFormatter::formatResult(ResponseItem const& item, Output& out)
{
    // GenerationResult._handle_response: cached_tokens is overwritten by every response.
    mCachedTokens = item.cachedTokens;
    auto const& result = item.result;
    if (result.outputTokenIds.empty())
    {
        fail("list index out of range", out); // output_token_ids[0] on an empty list
        return;
    }
    auto const& newTokens = result.outputTokenIds.front();
    mTokens.insert(mTokens.end(), newTokens.begin(), newTokens.end());

    // _handle_sequence: only finish_reasons[0] is read (n = 1, no beam search).
    bool const hasReason = !result.finishReasons.empty();
    std::int32_t const reason = hasReason ? result.finishReasons.front() : 0;
    if (hasReason && reason == static_cast<std::int32_t>(FinishReason::kCancelled))
    {
        mFinish = Finish::kCancelled;
    }
    bool const sequenceFinished = (hasReason && reason != static_cast<std::int32_t>(FinishReason::kNotFinished)
                                      && reason != static_cast<std::int32_t>(FinishReason::kCancelled))
        || item.isFinal;
    if (sequenceFinished)
    {
        if (!hasReason)
        {
            fail("list index out of range", out); // finish_reasons[0] on an empty list
            return;
        }
        switch (static_cast<FinishReason>(reason))
        {
        case FinishReason::kEndId: mFinish = Finish::kStop; break;
        case FinishReason::kStopWords:
            mFinish = Finish::kStop;
            // _get_stop_reasons_and_words: stop_token_ids first; each is a one-token stop word in profile v1.
            for (auto const stopId : mParams.stopTokenIds)
            {
                if (!mTokens.empty() && mTokens.back() == stopId)
                {
                    mStopReason = stopId;
                    if (!mParams.includeStopInOutput)
                    {
                        mTokens.pop_back(); // _trim_stop_word_outputs
                    }
                    break;
                }
            }
            break;
        case FinishReason::kLength: mFinish = Finish::kLength; break;
        case FinishReason::kTimedOut: mFinish = Finish::kTimeout; break;
        case FinishReason::kCancelled: break;
        default: fail("Unknown finish reason: " + finishReasonText(reason), out); return;
        }
    }

    // _format_result, token event: holdback is 0 (no stop strings), text is empty (no detokenization).
    std::size_t const sent = std::min(mSentTokens, mTokens.size());
    if (sent < mTokens.size())
    {
        oe::GenerateResponse r;
        r.set_request_id(mParams.requestId);
        auto* token = r.mutable_token();
        token->set_output_index(0);
        for (std::size_t i = sent; i < mTokens.size(); ++i)
        {
            token->add_tokens()->set_token_id(static_cast<std::uint32_t>(mTokens[i]));
        }
        out.messages.push_back(std::move(r));
    }
    mSentTokens = mTokens.size();

    // Finished event: once, with usage (n = 1, so the first finished output is the last one).
    if (mFinish != Finish::kNone && !mFinishedSent)
    {
        mFinishedSent = true;
        oe::GenerateResponse r;
        r.set_request_id(mParams.requestId);
        auto* finished = r.mutable_finished();
        finished->set_output_index(0);
        switch (mFinish)
        {
        case Finish::kStop:
            finished->set_reason(oe::FINISH_REASON_STOP);
            if (mStopReason)
            {
                finished->mutable_stop_match()->set_stop_token_id(static_cast<std::uint32_t>(*mStopReason));
            }
            else if (mParams.endId)
            {
                finished->mutable_stop_match()->set_eos_token_id(static_cast<std::uint32_t>(*mParams.endId));
            }
            break;
        case Finish::kLength: finished->set_reason(oe::FINISH_REASON_LENGTH); break;
        case Finish::kCancelled: finished->set_reason(oe::FINISH_REASON_CANCELLED); break;
        case Finish::kTimeout:
            finished->set_reason(oe::FINISH_REASON_CANCELLED);
            finished->set_message("generation timed out");
            break;
        case Finish::kNone: break;
        }
        fillUsage(*r.mutable_usage(), usage());
        out.messages.push_back(std::move(r));
    }

    // Servicer loop: result.finished (= LlmResult.is_final) ends the stream.
    if (item.isFinal)
    {
        out.terminal = true;
        mTerminal = true;
    }
}

} // namespace tensorrt_llm::oehost
