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

//! Core side of response formatting: engine events (oehost_adapter.h) -> openengine.v1.GenerateResponse messages.
//! Engine-specific semantics (finish reasons, stop token trimming, error classification) are the adapter's; this
//! file only builds the OpenEngine messages and keeps the request's usage.

#include "tensorrt_llm/openengine_host/oehost_adapter.h"

#include "openengine/v1/error.pb.h"
#include "openengine/v1/generation.pb.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace tensorrt_llm::oehost
{

//! What the core needs to know about one request.
struct StreamParams
{
    std::string requestId;          //!< GenerateRequest.request_id, echoed in every response.
    std::uint32_t promptTokens = 0; //!< The adapter's prompt_tokens (oeh_adapter.prepare).
};

struct UsageCounts
{
    std::uint32_t promptTokens = 0;
    std::uint32_t completionTokens = 0;
    std::uint32_t cachedTokens = 0;
};

void fillUsage(openengine::v1::Usage& usage, UsageCounts const& counts);

//! Builds an EngineError event with usage.
[[nodiscard]] openengine::v1::GenerateResponse makeErrorResponse(std::string const& requestId,
    std::string const& message, UsageCounts const& usage,
    openengine::v1::ErrorCode code = openengine::v1::ERROR_CODE_INTERNAL, bool retryable = false);

//! One event of an oeh_event_batch, as the core reads it.
struct EngineEvent
{
    std::uint64_t handle = 0;
    std::int32_t const* tokens = nullptr;
    std::uint32_t tokenCount = 0;
    float const* logprobs = nullptr;        //!< [tokenCount] or nullptr.
    std::uint32_t const* candOff = nullptr; //!< [tokenCount] or nullptr (into candTokens / candLogprobs).
    std::uint8_t const* candCnt = nullptr;  //!< [tokenCount] or nullptr.
    std::int32_t const* candTokens = nullptr;
    float const* candLogprobs = nullptr;
    std::uint8_t finish = OEH_FINISH_NONE;
    std::uint8_t stopKind = OEH_STOP_NONE;
    std::int64_t stopToken = -1;
    std::uint32_t cachedTokens = 0;
    bool terminal = false;
    std::optional<std::uint32_t> completionTokens; //!< The adapter's count; nullopt: counted from emitted tokens.
    std::uint32_t errorCode = 0;                   //!< openengine.v1.ErrorCode of an OEH_FINISH_ERROR event.
    std::uint8_t errorFlags = 0;                   //!< OEH_ERR_*.
    std::string const* errorMessage = nullptr;
};

//! Formatting state of one request; not thread-safe.
class EventFormatter
{
public:
    struct Output
    {
        std::vector<openengine::v1::GenerateResponse> messages;
        bool terminal = false;    //!< End the stream after these messages.
        bool abortEngine = false; //!< An error event: the engine request is cancelled (it may still run).
    };

    explicit EventFormatter(StreamParams params);

    //! Formats one event; appends to out. After a terminal event every further call is ignored.
    void format(EngineEvent const& event, Output& out);

    [[nodiscard]] UsageCounts usage() const;
    [[nodiscard]] StreamParams const& getParams() const noexcept;
    [[nodiscard]] bool isTerminal() const noexcept;

private:
    StreamParams mParams;
    std::uint32_t mCompletionTokens = 0;
    std::uint32_t mCachedTokens = 0;
    bool mFinishedSent = false;
    bool mTerminal = false;
};

} // namespace tensorrt_llm::oehost
