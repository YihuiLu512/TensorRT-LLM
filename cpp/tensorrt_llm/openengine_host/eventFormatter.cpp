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

#include "tensorrt_llm/openengine_host/eventFormatter.h"

#include <cmath>
#include <utility>

namespace tensorrt_llm::oehost
{

namespace oe = openengine::v1;

void fillUsage(oe::Usage& usage, UsageCounts const& counts)
{
    usage.set_prompt_tokens(counts.promptTokens);
    usage.set_completion_tokens(counts.completionTokens);
    usage.set_total_tokens(counts.promptTokens + counts.completionTokens);
    usage.set_cached_prompt_tokens(counts.cachedTokens);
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

EventFormatter::EventFormatter(StreamParams params)
    : mParams(std::move(params))
{
}

UsageCounts EventFormatter::usage() const
{
    return UsageCounts{mParams.promptTokens, mCompletionTokens, mCachedTokens};
}

StreamParams const& EventFormatter::getParams() const noexcept
{
    return mParams;
}

bool EventFormatter::isTerminal() const noexcept
{
    return mTerminal;
}

void EventFormatter::format(EngineEvent const& event, Output& out)
{
    if (mTerminal)
    {
        return;
    }
    mCachedTokens = event.cachedTokens;
    if (event.finish == OEH_FINISH_ERROR)
    {
        if (event.completionTokens)
        {
            mCompletionTokens = *event.completionTokens;
        }
        auto const code = event.errorCode != 0 ? static_cast<oe::ErrorCode>(event.errorCode) : oe::ERROR_CODE_INTERNAL;
        out.messages.push_back(
            makeErrorResponse(mParams.requestId, event.errorMessage != nullptr ? *event.errorMessage : std::string(),
                usage(), code, (event.errorFlags & OEH_ERR_RETRYABLE) != 0));
        out.terminal = true;
        out.abortEngine = true;
        mTerminal = true;
        return;
    }

    if (event.tokenCount > 0)
    {
        oe::GenerateResponse r;
        r.set_request_id(mParams.requestId);
        auto* token = r.mutable_token();
        token->set_output_index(0);
        for (std::uint32_t i = 0; i < event.tokenCount; ++i)
        {
            auto* info = token->add_tokens();
            info->set_token_id(static_cast<std::uint32_t>(event.tokens[i]));
            if (event.logprobs != nullptr && !std::isnan(event.logprobs[i]))
            {
                info->set_logprob(event.logprobs[i]);
            }
            if (event.candCnt != nullptr && event.candOff != nullptr)
            {
                auto const off = event.candOff[i];
                for (std::uint32_t c = 0; c < event.candCnt[i]; ++c)
                {
                    auto* cand = info->add_candidates();
                    cand->set_token_id(static_cast<std::uint32_t>(event.candTokens[off + c]));
                    if (event.candLogprobs != nullptr)
                    {
                        cand->set_logprob(event.candLogprobs[off + c]);
                    }
                }
            }
        }
        out.messages.push_back(std::move(r));
    }
    mCompletionTokens = event.completionTokens ? *event.completionTokens : mCompletionTokens + event.tokenCount;

    // Finished event: once, with usage (n = 1, so the first finished output is the last one).
    if (event.finish != OEH_FINISH_NONE && !mFinishedSent)
    {
        mFinishedSent = true;
        oe::GenerateResponse r;
        r.set_request_id(mParams.requestId);
        auto* finished = r.mutable_finished();
        finished->set_output_index(0);
        switch (event.finish)
        {
        case OEH_FINISH_STOP:
            finished->set_reason(oe::FINISH_REASON_STOP);
            if (event.stopKind == OEH_STOP_TOKEN)
            {
                finished->mutable_stop_match()->set_stop_token_id(static_cast<std::uint32_t>(event.stopToken));
            }
            else if (event.stopKind == OEH_STOP_EOS)
            {
                finished->mutable_stop_match()->set_eos_token_id(static_cast<std::uint32_t>(event.stopToken));
            }
            break;
        case OEH_FINISH_LENGTH: finished->set_reason(oe::FINISH_REASON_LENGTH); break;
        case OEH_FINISH_TIMEOUT:
            finished->set_reason(oe::FINISH_REASON_CANCELLED);
            finished->set_message("generation timed out");
            break;
        case OEH_FINISH_CANCELLED:
        default: finished->set_reason(oe::FINISH_REASON_CANCELLED); break;
        }
        fillUsage(*r.mutable_usage(), usage());
        out.messages.push_back(std::move(r));
    }

    if (event.terminal)
    {
        out.terminal = true;
        mTerminal = true;
    }
}

} // namespace tensorrt_llm::oehost
