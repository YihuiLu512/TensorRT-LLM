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

#include "tensorrt_llm/openengine_host/coreCapability.h"

#include "tensorrt_llm/openengine_host/hostLog.h"

#include "openengine/v1/kv.pb.h"
#include "openengine/v1/model.pb.h"
#include "openengine/v1/server.pb.h"

#include <algorithm>
#include <string>

namespace tensorrt_llm::oehost
{

namespace oe = openengine::v1;

namespace
{

void logNarrowed(char const* field, std::string declared)
{
    logEvent(LogLevel::kDebug, "capability_narrowed_by_core", {{"field", field}, {"declared", std::move(declared)}});
}

} // namespace

std::size_t intersectModelInfoWithCore(oe::ModelInfo& info)
{
    std::size_t changed = 0;
    if (info.has_generation())
    {
        auto& g = *info.mutable_generation();
        if (g.has_max_num_sequences() && g.max_num_sequences() > kCoreMaxNumSequences)
        {
            logNarrowed("generation.max_num_sequences", std::to_string(g.max_num_sequences()));
            g.set_max_num_sequences(kCoreMaxNumSequences);
            ++changed;
        }
        if (g.has_prompt_logprobs() && g.prompt_logprobs().supported())
        {
            logNarrowed("generation.prompt_logprobs.supported", "true");
            g.mutable_prompt_logprobs()->Clear();
            g.mutable_prompt_logprobs()->set_supported(false);
            ++changed;
        }
        if (g.has_output_logprobs())
        {
            auto& out = *g.mutable_output_logprobs();
            if (out.has_max_top_n() && out.max_top_n() > kCoreMaxCandidatesPerToken)
            {
                logNarrowed("generation.output_logprobs.max_top_n", std::to_string(out.max_top_n()));
                out.set_max_top_n(kCoreMaxCandidatesPerToken);
                ++changed;
            }
            auto& modes = *out.mutable_candidate_selection_modes();
            auto const all = std::remove(modes.begin(), modes.end(), oe::CANDIDATE_TOKEN_SELECTION_MODE_ALL);
            if (all != modes.end())
            {
                logNarrowed("generation.output_logprobs.candidate_selection_modes", "ALL");
                modes.Truncate(static_cast<int>(all - modes.begin()));
                ++changed;
            }
        }
    }
    if (info.supports_lora())
    {
        logNarrowed("supports_lora", "true");
        info.set_supports_lora(false);
        ++changed;
    }
    return changed;
}

std::size_t intersectServerInfoWithCore(oe::ServerInfo& info)
{
    std::size_t changed = 0;
    if (info.has_capacity() && info.capacity().has_max_loras() && info.capacity().max_loras() > 0)
    {
        logNarrowed("capacity.max_loras", std::to_string(info.capacity().max_loras()));
        info.mutable_capacity()->clear_max_loras();
        ++changed;
    }
    if (info.has_kv_connector())
    {
        auto& kv = *info.mutable_kv_connector();
        if (kv.supports_remote_prefill())
        {
            logNarrowed("kv_connector.supports_remote_prefill", "true");
            kv.set_supports_remote_prefill(false);
            ++changed;
        }
        if (kv.supports_abort_cleanup())
        {
            logNarrowed("kv_connector.supports_abort_cleanup", "true");
            kv.set_supports_abort_cleanup(false);
            ++changed;
        }
    }
    return changed;
}

} // namespace tensorrt_llm::oehost
