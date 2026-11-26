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

#include "tensorrt_llm/openengine_host/capability.h"

#include "tensorrt_llm/openengine_host/hostLog.h"

#include "openengine/v1/model.pb.h"
#include "openengine/v1/server.pb.h"

#include <google/protobuf/struct.pb.h>

#include <unordered_set>

namespace tensorrt_llm::oehost
{

namespace oe = openengine::v1;
using Json = nlohmann::json;

// ---------------------------------------------------------------------------------------------------------------
// Profile v1

std::vector<CapabilityRule> const& capabilityProfileV1()
{
    static std::vector<CapabilityRule> const rules = []
    {
        Json const passthrough = "passthrough";
        std::vector<CapabilityRule> r;
        auto add = [&r](char const* section, char const* key, Json declare) {
            r.push_back(CapabilityRule{section, key, std::move(declare)});
        };
        for (char const* key :
            {"trtllm.params", "trtllm.sampling.min_p", "trtllm.sampling.frequency_penalty",
                "trtllm.sampling.presence_penalty", "trtllm.sampling.repetition_penalty", "trtllm.sampling.seed_scope"})
        {
            add("model_info_extra", key, passthrough);
        }
        for (char const* key : {"trtllm.stopping.stop_text", "trtllm.request.conversation_id",
                 "trtllm.request.thinking_token_budget", "trtllm.request.logit_bias", "trtllm.request.kv_hints",
                 "trtllm.request.scheduling", "trtllm.request.best_of"})
        {
            add("model_info_extra", key, false);
        }
        add("model_info_extra", "trtllm_supported_modalities", Json::array());
        add("model_info_extra", "trtllm_image_routing_version", "absent");
        for (char const* key : {"trtllm.tokenizer.vocab_size", "trtllm.tokenizer.eos_token_ids",
                 "trtllm.tokenizer.bos_token_id", "trtllm.tokenizer.files_sha256"})
        {
            add("model_info_extra", key, passthrough);
        }

        add("model_info_fields", "model_id / served_model_name", passthrough);
        add("model_info_fields", "supports_token_ids_input", passthrough);
        add("model_info_fields", "supports_text_input", false);
        add("model_info_fields", "supports_lora", false);
        add("model_info_fields", "supports_multimodal", false);
        add("model_info_fields", "reasoning_parser", passthrough);
        add("model_info_fields", "max_context_length", passthrough);
        add("model_info_fields", "max_output_tokens", "unset");

        add("generation_capabilities", "output_logprobs", Json{{"supported", false}});
        add("generation_capabilities", "prompt_logprobs", Json{{"supported", false}});
        add("generation_capabilities", "guided_decoding", Json{{"supported", false}, {"modes", Json::array()}});
        add("generation_capabilities", "max_num_sequences", 1);
        add("generation_capabilities", "supports_priority", false);
        add("generation_capabilities", "supports_stop_in_output", true);
        add("generation_capabilities", "supports_cache_salt", true);
        add("generation_capabilities", "supports_prefix_cache_bypass", false);

        add("server_info_extra", "trtllm.conventions_version", passthrough);
        add("server_info_extra", "trtllm_supports_dp_rank_targeting", false);
        add("server_info_extra", "trtllm_supports_subagent_affinity", false);
        add("server_info_extra", "trtllm_kv_event_hash_algo", passthrough);
        add("server_info_extra", "trtllm_node", passthrough);

        add("server_info_fields",
            "engine_name / engine_version / schema_* / instance_id / supported_models / parallelism", passthrough);
        add("server_info_fields", "capacity.max_loras", "unset");
        add("server_info_fields", "kv_connector", "absent");

        add("load_info_attributes", "trtllm.counters.generate_received", "local");
        add("load_info_attributes", "trtllm.counters.generate_accepted", "local");
        return r;
    }();
    return rules;
}

namespace
{

//! Applies the profile's Struct-key rules of section to extra; removes keys the profile does not list.
std::size_t rewriteExtra(google::protobuf::Struct& extra, char const* section)
{
    auto& fields = *extra.mutable_fields();
    std::unordered_set<std::string> listed;
    for (auto const& rule : capabilityProfileV1())
    {
        if (rule.section != section)
        {
            continue;
        }
        listed.insert(rule.key);
        if (rule.declare.is_boolean())
        {
            // Declared false: not implemented here, whatever the launcher says. (No extra key is declared true.)
            fields[rule.key].set_bool_value(rule.declare.get<bool>() && fields[rule.key].bool_value());
        }
        else if (rule.declare.is_array())
        {
            fields[rule.key].mutable_list_value()->clear_values();
        }
        else if (rule.declare == "absent")
        {
            fields.erase(rule.key);
        }
        // "passthrough": keep the launcher's value (or its absence).
    }
    std::vector<std::string> unlisted;
    for (auto const& [key, value] : fields)
    {
        if (listed.count(key) == 0)
        {
            unlisted.push_back(key);
        }
    }
    for (auto const& key : unlisted)
    {
        logEvent(LogLevel::kDebug, "capability_key_dropped", {{"section", section}, {"key", key}});
        fields.erase(key);
    }
    return unlisted.size();
}

} // namespace

std::size_t rewriteModelInfo(oe::ModelInfo& info)
{
    // model_info_fields
    info.set_supports_text_input(false);
    info.set_supports_lora(false);
    info.set_supports_multimodal(false);
    info.clear_max_output_tokens();
    // generation_capabilities
    auto& g = *info.mutable_generation();
    g.mutable_output_logprobs()->Clear();
    g.mutable_output_logprobs()->set_supported(false);
    g.mutable_prompt_logprobs()->Clear();
    g.mutable_prompt_logprobs()->set_supported(false);
    g.mutable_guided_decoding()->Clear();
    g.mutable_guided_decoding()->set_supported(false);
    g.set_max_num_sequences(1);
    g.set_supports_priority(false);
    // Declared true by the profile: true only where the launcher declares it too.
    g.set_supports_stop_in_output(g.has_supports_stop_in_output() && g.supports_stop_in_output());
    g.set_supports_cache_salt(g.has_supports_cache_salt() && g.supports_cache_salt());
    g.set_supports_prefix_cache_bypass(false);
    return rewriteExtra(*info.mutable_extra(), "model_info_extra");
}

std::size_t rewriteServerInfo(oe::ServerInfo& info)
{
    if (info.has_capacity())
    {
        info.mutable_capacity()->clear_max_loras();
    }
    info.clear_kv_connector();
    return rewriteExtra(*info.mutable_extra(), "server_info_extra");
}

} // namespace tensorrt_llm::oehost
