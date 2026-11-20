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

//! Backlog coalescing of a stream's outbound messages. While a write is in flight, a newly formatted token event is
//! folded into the token event at the tail of the stream's queue: TokenOutput is an incremental delta ("tokens and
//! text are never cumulative"), so one message with the tokens of several adjacent events of the same output says
//! the same as those events one by one. Finished, error and prompt events are never folded and never absorb one.

#include "openengine/v1/generation.pb.h"

#include <cstddef>

namespace tensorrt_llm::oehost
{

inline constexpr std::size_t kDefaultCoalesceMaxTokens = 64;
inline constexpr std::size_t kMaxCoalesceMaxTokens = 65536;

//! Whether next may be folded into tail: both are token events of the same request and output_index (both set),
//! neither carries usage, and together they hold at most maxTokens tokens.
[[nodiscard]] bool canCoalesce(
    openengine::v1::GenerateResponse const& tail, openengine::v1::GenerateResponse const& next, std::size_t maxTokens);

//! Appends next's tokens (each TokenInfo with its logprob, rank and candidates) and text to tail. Requires
//! canCoalesce(tail, next, ...); next is left empty.
void coalesceInto(openengine::v1::GenerateResponse& tail, openengine::v1::GenerateResponse& next);

} // namespace tensorrt_llm::oehost
