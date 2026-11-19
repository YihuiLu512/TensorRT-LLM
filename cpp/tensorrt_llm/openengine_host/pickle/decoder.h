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

//! Decoder for the pickle subset listed in pickle/README.md ("Opcodes"). Builds a pkl::Document; never executes
//! Python semantics (GLOBAL / REDUCE / NEWOBJ / BUILD only become nodes).

#include "tensorrt_llm/openengine_host/pickle/ast.h"

#include <cstddef>
#include <string_view>

namespace tensorrt_llm::oehost::pkl
{

//! Bounds checked while decoding; exceeding any of them raises PickleError(kLimitExceeded).
struct DecodeLimits
{
    std::size_t maxInputBytes = std::size_t{64} << 20; //!< Whole pickle stream.
    std::size_t maxDepth = 64;                         //!< Longest root-to-leaf chain (a lone scalar has depth 1).
    std::size_t maxNodes = std::size_t{4} << 20;       //!< Nodes created while decoding.
    std::size_t maxMemo = std::size_t{1} << 20;        //!< Memo indices must be below this bound.
};

//! Facts about one decoded stream.
struct DecodeStats
{
    int protocol = 0;         //!< Argument of the PROTO opcode; 0 when the stream has none.
    std::size_t nodes = 0;    //!< Nodes created.
    std::size_t memoSize = 0; //!< One past the largest memo index written.
    std::size_t depth = 0;    //!< Depth of the result (see DecodeLimits::maxDepth).
    std::size_t opcodes = 0;  //!< Opcodes executed, STOP included.
};

class Decoder
{
public:
    explicit Decoder(DecodeLimits limits = {});

    //! Decodes one complete pickle stream (it must end exactly at STOP) into a new Document whose root is the
    //! unpickled value. Throws PickleError on any error; the stream is either fully accepted or rejected.
    [[nodiscard]] Document decode(std::string_view data, DecodeStats* stats = nullptr) const;

    [[nodiscard]] DecodeLimits const& getLimits() const noexcept;

private:
    DecodeLimits mLimits;
};

} // namespace tensorrt_llm::oehost::pkl
