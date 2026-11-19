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

//! Link to libtensorrt_llm's executor::Serialization, the codec of LlmResult._result bytes.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tensorrt_llm::oehost
{

//! executor::FinishReason values (cpp/include/tensorrt_llm/executor/types.h); a separate enum so that code which only
//! formats results does not need the TRT-LLM headers (resultCodec.cpp checks that the values agree).
enum class FinishReason : std::int32_t
{
    kNotFinished = 0,
    kEndId = 1,
    kStopWords = 2,
    kLength = 3,
    kTimedOut = 4,
    kCancelled = 5,
};

//! The fields of an executor::Result that the host reads, plus presence flags for the optional ones.
struct ResultFields
{
    bool isFinal = false;
    std::vector<std::vector<std::int32_t>> outputTokenIds; //!< Per beam; streaming: the tokens new in this step.
    std::vector<std::int32_t> finishReasons;               //!< Raw FinishReason values, per beam.
    std::int32_t sequenceIndex = 0;
    bool isSequenceFinal = false;
    std::int32_t decodingIter = 0;
    float avgDecodedTokensPerIter = 0.0F;
    bool hasContextPhaseParams = false;
    bool hasRequestPerfMetrics = false;
};

class ResultCodecError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

//! Decodes LlmResult._result bytes with executor::Serialization::deserializeResult. Throws ResultCodecError when the
//! bytes do not decode or are not consumed exactly.
[[nodiscard]] ResultFields decodeResultBytes(std::string_view bytes);

//! Inverse of decodeResultBytes for tests. withPerfMetrics attaches a default RequestPerfMetrics; the other presence
//! flags are ignored (context phase params are never set).
[[nodiscard]] std::string encodeResultFields(ResultFields const& fields, bool withPerfMetrics = false);

//! Startup self-check: serializes an executor::Result through libtensorrt_llm and reads it back. Returns the
//! serialized size; throws std::runtime_error when the round trip does not reproduce the result.
std::size_t probeResultCodec();

} // namespace tensorrt_llm::oehost
