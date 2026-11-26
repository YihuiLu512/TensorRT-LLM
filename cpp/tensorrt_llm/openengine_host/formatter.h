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

//! TRT-LLM side of response formatting, matching the Python host for profile v1 (n = 1, no logprobs, no stop strings,
//! no detokenization): GenerationResult._handle_sequence (tensorrt_llm/executor/result.py) followed by _format_result
//! (grpc/openengine/streaming.py) and the helpers in grpc/openengine/formatting.py.
//!
//! TrtllmEventizer turns rank0 response items into engine events (oehost_adapter.h): finish reasons, stop token
//! trimming and error classification are decided here; the core's EventFormatter (eventFormatter.h) builds the
//! OpenEngine messages. StreamFormatter chains the two in one object.

#include "tensorrt_llm/openengine_host/eventFormatter.h"
#include "tensorrt_llm/openengine_host/formatParams.h"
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

//! The SamplingParams values the Python host derives for a token-id request: stop_token_ids = the request's stop
//! token ids in order (not deduplicated), then each generation_config eos id that is not end_id and not yet in the
//! list; include_stop_str_in_output = the request's value when set, the template's otherwise.
[[nodiscard]] FormatParams deriveFormatParams(openengine::v1::GenerateRequest const& request, FormatDefaults const& d);

//! The TRT-LLM half of the formatting state of one request; not thread-safe.
class TrtllmEventizer
{
public:
    //! The event of one response item. Its tokens are tokens()[tokenBegin, tokenBegin + tokenCount).
    struct Event
    {
        std::size_t tokenBegin = 0;
        std::uint32_t tokenCount = 0;
        std::uint8_t finish = OEH_FINISH_NONE; //!< Set on the event that reports the finish (once per request).
        std::uint8_t stopKind = OEH_STOP_NONE;
        std::int64_t stopToken = -1;
        std::uint32_t cachedTokens = 0;
        std::uint32_t completionTokens = 0;
        bool terminal = false;
        std::string errorMessage;     //!< finish == OEH_FINISH_ERROR.
        bool hostDecodeError = false; //!< finish == OEH_FINISH_ERROR for an element the host could not interpret.
    };

    explicit TrtllmEventizer(FormatParams params);

    //! The event of item. false (and no event) once the request is terminal.
    bool process(ResponseItem const& item, Event& event);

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

    void processResult(ResponseItem const& item, Event& event);
    void fail(std::string message, Event& event);

    FormatParams mParams;
    std::vector<std::int32_t> mTokens;
    std::size_t mSentTokens = 0;
    std::uint32_t mCachedTokens = 0;
    Finish mFinish = Finish::kNone;
    std::optional<std::int64_t> mStopReason; //!< Matched stop token id (STOP_WORDS).
    bool mFinishedSent = false;
    bool mTerminal = false;
};

//! TrtllmEventizer followed by the core's EventFormatter: rank0 response items -> GenerateResponse messages.
class StreamFormatter
{
public:
    using Output = EventFormatter::Output;

    explicit StreamFormatter(FormatParams params);

    //! Formats one response item; appends to out. After a terminal output every further call is ignored.
    void format(ResponseItem const& item, Output& out);

    [[nodiscard]] UsageCounts usage() const;
    [[nodiscard]] FormatParams const& getParams() const noexcept;
    [[nodiscard]] bool isTerminal() const noexcept;
    //! Accumulated output tokens after stop-word trimming (what usage.completion_tokens counts).
    [[nodiscard]] std::vector<std::int32_t> const& getTokens() const noexcept;

private:
    TrtllmEventizer mEventizer;
    EventFormatter mFormatter;
};

//! The core's view of an eventizer event (tokens point into eventizer.getTokens()).
[[nodiscard]] EngineEvent toEngineEvent(
    TrtllmEventizer const& eventizer, TrtllmEventizer::Event const& event, std::uint64_t handle);

} // namespace tensorrt_llm::oehost
