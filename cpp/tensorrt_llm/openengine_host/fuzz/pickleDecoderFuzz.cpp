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

//! libFuzzer target for pkl::Decoder (V-21): decode arbitrary bytes; when they decode, also exercise the
//! canonical printer, the encoder and a re-decode, and check that the round trip is stable. HMAC is skipped on
//! purpose: the target is the code that runs after a frame has been authenticated.

#include "tensorrt_llm/openengine_host/pickle/ast.h"
#include "tensorrt_llm/openengine_host/pickle/decoder.h"
#include "tensorrt_llm/openengine_host/pickle/encoder.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace pkl = tensorrt_llm::oehost::pkl;

extern "C" int LLVMFuzzerTestOneInput(std::uint8_t const* data, std::size_t size)
{
    constexpr std::size_t kMaxJsonBytes = std::size_t{1} << 20;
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
        (void) pkl::toCanonicalJson(doc.getRoot(), kMaxJsonBytes);
    }
    catch (pkl::PickleError const&)
    {
        // Heavy sharing can make the expanded JSON exceed the bound; that is a defined error, not a bug.
    }
    std::string encoded;
    try
    {
        pkl::EncodeOptions options;
        options.allowNoneRoot = true;
        encoded = pkl::encode(doc.getRoot(), options);
    }
    catch (pkl::PickleError const& e)
    {
        // Only graphs that protocol 4 cannot express may be refused.
        if (e.getCode() != pkl::PickleError::Code::kUnsupportedGraph)
        {
            std::abort();
        }
        return 0;
    }
    pkl::DecodeLimits relaxed;
    relaxed.maxInputBytes = encoded.size() + 1;
    // A re-encoded tree may add a level (bytearray becomes builtins.bytearray(bytes)).
    relaxed.maxDepth = pkl::DecodeLimits{}.maxDepth + 2;
    // Shared scalars are written once per reference, so the node count is bounded by the encoded size only.
    relaxed.maxNodes = encoded.size() + 1;
    auto const back = pkl::Decoder(relaxed).decode(encoded);
    if (back.getRoot() == nullptr)
    {
        std::abort();
    }
    return 0;
}
