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

//! Per-request formatting of rank0 responses into openengine.v1.GenerateResponse messages, matching the Python host
//! for profile v1 (n = 1, no logprobs, no stop strings, no detokenization): GenerationResult._handle_sequence
//! (tensorrt_llm/executor/result.py) followed by _format_result (grpc/openengine/streaming.py) and the helpers in
//! grpc/openengine/formatting.py.

#include "tensorrt_llm/openengine_host/responseDecoder.h"

#include "openengine/v1/error.pb.h"
#include "openengine/v1/generation.pb.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tensorrt_llm::oehost
{

//! Model constants from the template bundle that the formatter needs (fields.json "model" and the template's
//! SamplingParams).
struct FormatDefaults
{
    std::optional<std::int64_t> endId;             //!< model.end_id: the eos_token_id reported for END_ID.
    std::vector<std::int64_t> generationConfigEos; //!< model.generation_config_eos_token_ids, in order.
    bool includeStopInOutputDefault = false;       //!< Template SamplingParams.include_stop_str_in_output.

    //! Reads the fields.json text of the template bundle. Throws std::runtime_error naming a missing key.
    [[nodiscard]] static FormatDefaults fromTemplateFields(std::string_view fieldsJson);
};

//! What the formatter needs to know about one request.
struct FormatParams
{
    std::string requestId;                  //!< GenerateRequest.request_id, echoed in every response.
    std::uint32_t promptTokens = 0;         //!< len(prompt_token_ids).
    std::optional<std::int64_t> endId;      //!< SamplingParams.end_id.
    std::vector<std::int64_t> stopTokenIds; //!< SamplingParams.stop_token_ids after _setup (R4 merge).
    bool includeStopInOutput = false;       //!< SamplingParams.include_stop_str_in_output.
};

//! The SamplingParams values the Python host derives for a token-id request: stop_token_ids = the request's stop
//! token ids in order (not deduplicated), then each generation_config eos id that is not end_id and not yet in the
//! list; include_stop_str_in_output = the request's value when set, the template's otherwise.
[[nodiscard]] FormatParams deriveFormatParams(openengine::v1::GenerateRequest const& request, FormatDefaults const& d);

struct UsageCounts
{
    std::uint32_t promptTokens = 0;
    std::uint32_t completionTokens = 0;
    std::uint32_t cachedTokens = 0;
};

//! Builds an EngineError event with usage, as _engine_error_response does.
[[nodiscard]] openengine::v1::GenerateResponse makeErrorResponse(std::string const& requestId,
    std::string const& message, UsageCounts const& usage,
    openengine::v1::ErrorCode code = openengine::v1::ERROR_CODE_INTERNAL, bool retryable = false);

//! Formatting state of one request; not thread-safe.
class StreamFormatter
{
public:
    struct Output
    {
        std::vector<openengine::v1::GenerateResponse> messages;
        bool terminal = false;    //!< The request is finished (final result or error): end the stream after these.
        bool abortEngine = false; //!< The Python host would abort the engine request here (it may still run).
    };

    explicit StreamFormatter(FormatParams params);

    //! Formats one response item; appends to out. After a terminal output every further call is ignored.
    void format(ResponseItem const& item, Output& out);

    [[nodiscard]] UsageCounts usage() const;
    [[nodiscard]] FormatParams const& getParams() const noexcept;
    [[nodiscard]] bool isTerminal() const noexcept;
    //! Accumulated output tokens after stop-word trimming (what usage.completion_tokens counts).
    [[nodiscard]] std::vector<std::int32_t> const& getTokens() const noexcept;

private:
    enum class Finish
    {
        kNone,
        kStop,
        kLength,
        kCancelled,
        kTimeout,
    };

    void formatResult(ResponseItem const& item, Output& out);
    void fail(std::string const& message, Output& out);

    FormatParams mParams;
    std::vector<std::int32_t> mTokens;
    std::size_t mSentTokens = 0;
    std::uint32_t mCachedTokens = 0;
    Finish mFinish = Finish::kNone;
    std::optional<std::int64_t> mStopReason; //!< Matched stop token id (STOP_WORDS).
    bool mFinishedSent = false;
    bool mTerminal = false;
};

} // namespace tensorrt_llm::oehost
