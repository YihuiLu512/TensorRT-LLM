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

//! FormatParams: what the TRT-LLM formatter (formatter.h) needs to know about one request, the core's StreamParams
//! plus the request's SamplingParams values. Kept apart from formatter.h so that streamTable.h users that build
//! stream states from FormatParams do not need the response decoder.

#include "tensorrt_llm/openengine_host/eventFormatter.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace tensorrt_llm::oehost
{

struct FormatParams : StreamParams
{
    std::optional<std::int64_t> endId;      //!< SamplingParams.end_id.
    std::vector<std::int64_t> stopTokenIds; //!< SamplingParams.stop_token_ids after _setup (R4 merge).
    bool includeStopInOutput = false;       //!< SamplingParams.include_stop_str_in_output.
};

} // namespace tensorrt_llm::oehost
