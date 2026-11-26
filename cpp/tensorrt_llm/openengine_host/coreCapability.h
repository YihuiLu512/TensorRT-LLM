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

//! What the engine host core itself can deliver, whatever the engine behind an adapter can do. The core publishes an
//! adapter's ModelInfo / ServerInfo as the intersection of the adapter's declaration and these limits; every other
//! field is the adapter's declaration unchanged. The limits follow from the adapter ABI (oehost_adapter.h) and from
//! the Control methods the core answers itself:
//!   - one output sequence per request: oeh_event_batch has no sequence column (generation.max_num_sequences <= 1);
//!   - no prompt logprobs: oeh_event_batch has no prompt-logprob column (generation.prompt_logprobs unsupported);
//!   - at most 255 candidates per token: oeh_event_batch.cand_cnt is uint8_t (output_logprobs.max_top_n <= 255,
//!     no CANDIDATE_TOKEN_SELECTION_MODE_ALL);
//!   - no LoRA management: LoadLora / UnloadLora / ListLoras are UNIMPLEMENTED (supports_lora false, no
//!     capacity.max_loras);
//!   - no prefill-only requests: the event ABI has no PREFILL_READY finish (kv_connector.supports_remote_prefill
//!     false);
//!   - no abort by KV session: Abort with a kv_session target is UNIMPLEMENTED (kv_connector.supports_abort_cleanup
//!     false).
//! Engine-specific narrowing (for example TRT-LLM's capability profile v1) belongs to the adapter.

#include <cstddef>
#include <cstdint>

namespace openengine::v1
{
class ModelInfo;
class ServerInfo;
} // namespace openengine::v1

namespace tensorrt_llm::oehost
{

inline constexpr std::uint32_t kCoreMaxNumSequences = 1;
inline constexpr std::uint32_t kCoreMaxCandidatesPerToken = 255;

//! Narrows info to what the core can deliver; returns how many fields it changed (0: the declaration was already
//! within the core's limits and info is unchanged).
std::size_t intersectModelInfoWithCore(openengine::v1::ModelInfo& info);
std::size_t intersectServerInfoWithCore(openengine::v1::ServerInfo& info);

} // namespace tensorrt_llm::oehost
