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

//! libFuzzer target for ResponseDecoder (V-21): decode arbitrary bytes as a pickle and hand the root to
//! ResponseDecoder::decode, which must never throw. HMAC is skipped on purpose: the target is the code that runs after
//! a result frame has been authenticated. Seeds are real response batches (the resp_*.pkl files of the corpus).
//!
//! Built against the host libraries, LlmResult._result goes through the real executor::Result codec. Without them
//! (OEHOST_FUZZ_STUB_RESULT_CODEC, e.g. a Clang build that does not link libtensorrt_llm) a stub decodes the bytes,
//! so that every branch of ResponseDecoder that depends on the decoded result is still reached.

#include "tensorrt_llm/openengine_host/pickle/ast.h"
#include "tensorrt_llm/openengine_host/pickle/decoder.h"
#include "tensorrt_llm/openengine_host/responseDecoder.h"
#include "tensorrt_llm/openengine_host/resultCodec.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <string_view>

namespace oeh = tensorrt_llm::oehost;
namespace pkl = tensorrt_llm::oehost::pkl;

#if defined(OEHOST_FUZZ_STUB_RESULT_CODEC)
namespace tensorrt_llm::oehost
{

//! Stub of the executor::Result codec: fewer than 4 bytes fail; otherwise byte 0 sets the flags, byte 1 the finish
//! reason (out-of-range values included) and the rest become token ids, four bytes each.
ResultFields decodeResultBytes(std::string_view bytes)
{
    if (bytes.size() < 4)
    {
        throw ResultCodecError("stub codec: short result");
    }
    ResultFields f;
    auto const flags = static_cast<std::uint8_t>(bytes[0]);
    f.isFinal = (flags & 1U) != 0;
    f.isSequenceFinal = (flags & 2U) != 0;
    f.hasRequestPerfMetrics = (flags & 4U) != 0;
    f.hasContextPhaseParams = (flags & 8U) != 0;
    if ((flags & 16U) == 0)
    {
        f.finishReasons.push_back(static_cast<std::int8_t>(bytes[1]));
    }
    f.sequenceIndex = static_cast<std::int8_t>(bytes[2]);
    f.decodingIter = static_cast<std::uint8_t>(bytes[3]);
    if ((flags & 32U) == 0)
    {
        auto& beam = f.outputTokenIds.emplace_back();
        for (std::size_t i = 4; i + 4 <= bytes.size() && beam.size() < 4096; i += 4)
        {
            std::uint32_t v = 0;
            for (std::size_t k = 0; k < 4; ++k)
            {
                v |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(bytes[i + k])) << (8 * k);
            }
            beam.push_back(static_cast<std::int32_t>(v));
        }
    }
    return f;
}

} // namespace tensorrt_llm::oehost
#endif

extern "C" int LLVMFuzzerTestOneInput(std::uint8_t const* data, std::size_t size)
{
    static oeh::ResponseDecoder const decoder{oeh::ResponseAllowlist::defaults()};
    std::string_view const input(reinterpret_cast<char const*>(data), size);
    pkl::Document doc;
    try
    {
        doc = pkl::Decoder().decode(input);
    }
    catch (pkl::PickleError const&)
    {
        return 0;
    }
    try
    {
        auto const batch = decoder.decode(doc.getRoot());
        std::size_t touched = batch.unroutable.size();
        for (auto const& item : batch.items)
        {
            touched += item.errorMessage.size() + item.result.finishReasons.size();
            for (auto const& beam : item.result.outputTokenIds)
            {
                touched += beam.size();
            }
        }
        if (touched == static_cast<std::size_t>(-1))
        {
            std::abort();
        }
    }
    catch (std::exception const&)
    {
        // ResponseDecoder::decode documents that it never throws for malformed content.
        std::abort();
    }
    return 0;
}
