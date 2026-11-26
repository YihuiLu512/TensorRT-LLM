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

//! Encoder from a pkl tree to a protocol 4 pickle stream that CPython's pickle.loads accepts and that rebuilds an
//! equal object. Bytes are not required to match pickle.dumps.

#include "tensorrt_llm/openengine_host/pickle/ast.h"

#include <cstddef>
#include <string>

namespace tensorrt_llm::oehost::pkl
{

struct EncodeOptions
{
    //! A stream whose root is None would be read by rank0 as the engine shutdown sentinel; refuse it unless the
    //! caller explicitly allows it.
    bool allowNoneRoot = false;
    std::size_t maxDepth = 1024; //!< Recursion bound; deeper trees raise PickleError(kLimitExceeded).
};

//! Encodes the tree under root as PROTO 4 ... STOP (no FRAME opcodes). Nodes reachable more than once are written
//! once and reused through the memo, so sharing and cycles through List / Dict / Set / Object state survive the
//! round trip; a cycle through a Tuple, FrozenSet or an Object's callable / args / kwargs raises
//! PickleError(kUnsupportedGraph). A ByteArray is written as builtins.bytearray(bytes) (protocol 4 has no
//! BYTEARRAY8).
[[nodiscard]] std::string encode(Node const* root, EncodeOptions const& options = {});

} // namespace tensorrt_llm::oehost::pkl
