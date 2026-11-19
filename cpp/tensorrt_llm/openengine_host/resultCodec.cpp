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

#include "tensorrt_llm/openengine_host/resultCodec.h"

#include "tensorrt_llm/executor/serialization.h"

#include <optional>
#include <sstream>
#include <stdexcept>

namespace tensorrt_llm::oehost
{

namespace tle = tensorrt_llm::executor;

static_assert(static_cast<int>(tle::FinishReason::kNOT_FINISHED) == static_cast<int>(FinishReason::kNotFinished));
static_assert(static_cast<int>(tle::FinishReason::kEND_ID) == static_cast<int>(FinishReason::kEndId));
static_assert(static_cast<int>(tle::FinishReason::kSTOP_WORDS) == static_cast<int>(FinishReason::kStopWords));
static_assert(static_cast<int>(tle::FinishReason::kLENGTH) == static_cast<int>(FinishReason::kLength));
static_assert(static_cast<int>(tle::FinishReason::kTIMED_OUT) == static_cast<int>(FinishReason::kTimedOut));
static_assert(static_cast<int>(tle::FinishReason::kCANCELLED) == static_cast<int>(FinishReason::kCancelled));

ResultFields decodeResultBytes(std::string_view bytes)
{
    std::istringstream is{std::string(bytes)};
    std::optional<tle::Result> decoded;
    try
    {
        decoded = tle::Serialization::deserializeResult(is);
    }
    catch (std::exception const& e)
    {
        throw ResultCodecError(std::string("executor::Result does not decode: ") + e.what());
    }
    if (is.fail() || is.tellg() != static_cast<std::streamoff>(bytes.size()))
    {
        throw ResultCodecError("executor::Result bytes are truncated or have trailing data");
    }
    auto const& r = *decoded;
    ResultFields f;
    f.isFinal = r.isFinal;
    f.outputTokenIds.reserve(r.outputTokenIds.size());
    for (auto const& beam : r.outputTokenIds)
    {
        f.outputTokenIds.emplace_back(beam.begin(), beam.end());
    }
    f.finishReasons.reserve(r.finishReasons.size());
    for (auto const reason : r.finishReasons)
    {
        f.finishReasons.push_back(static_cast<std::int32_t>(reason));
    }
    f.sequenceIndex = r.sequenceIndex;
    f.isSequenceFinal = r.isSequenceFinal;
    f.decodingIter = r.decodingIter;
    f.avgDecodedTokensPerIter = r.avgDecodedTokensPerIter;
    f.hasContextPhaseParams = r.contextPhaseParams.has_value();
    f.hasRequestPerfMetrics = r.requestPerfMetrics.has_value();
    return f;
}

std::string encodeResultFields(ResultFields const& fields, bool withPerfMetrics)
{
    tle::Result r;
    r.isFinal = fields.isFinal;
    for (auto const& beam : fields.outputTokenIds)
    {
        r.outputTokenIds.emplace_back(beam.begin(), beam.end());
    }
    for (auto const reason : fields.finishReasons)
    {
        r.finishReasons.push_back(static_cast<tle::FinishReason>(reason));
    }
    r.sequenceIndex = fields.sequenceIndex;
    r.isSequenceFinal = fields.isSequenceFinal;
    r.decodingIter = fields.decodingIter;
    r.avgDecodedTokensPerIter = fields.avgDecodedTokensPerIter;
    if (withPerfMetrics)
    {
        tle::RequestPerfMetrics metrics;
        metrics.firstIter = 3;
        metrics.lastIter = 7;
        r.requestPerfMetrics = metrics;
    }
    std::ostringstream os;
    tle::Serialization::serialize(r, os);
    return os.str();
}

std::size_t probeResultCodec()
{
    tle::Result r;
    r.isFinal = true;
    r.outputTokenIds = {{1, 2, 3}};
    r.finishReasons = {tle::FinishReason::kLENGTH};
    std::ostringstream os;
    tle::Serialization::serialize(r, os);
    std::string const bytes = os.str();
    std::istringstream is(bytes);
    auto const back = tle::Serialization::deserializeResult(is);
    if (!back.isFinal || back.outputTokenIds != r.outputTokenIds || back.finishReasons != r.finishReasons
        || bytes.size() != tle::Serialization::serializedSize(r))
    {
        throw std::runtime_error("libtensorrt_llm Result round trip mismatch");
    }
    return bytes.size();
}

} // namespace tensorrt_llm::oehost
