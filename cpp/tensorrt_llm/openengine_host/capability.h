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

//! Capability profile v1 of the TRT-LLM adapter: what the TRT-LLM engine side behind this host implements.
//! LauncherControl publishes the launcher's declaration (ModelInfo, ServerInfo) as the intersection with this profile;
//! the core then applies only its own limits (coreCapability.h), which the profile's output already satisfies.

#include <nlohmann/json.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace openengine::v1
{
class ModelInfo;
class ServerInfo;
} // namespace openengine::v1

namespace tensorrt_llm::oehost
{

inline constexpr char const* kCapabilityProfileName = "v1";

//! One entry of profile v1 (W1 profile.json). declare holds the profile's value: false, true, "passthrough",
//! "absent", "unset", [] , {"supported": false, ...}, a number, or "local" for this host's own counters.
struct CapabilityRule
{
    std::string section; //!< model_info_extra, model_info_fields, generation_capabilities, server_info_extra,
                         //!< server_info_fields or load_info_attributes.
    std::string key;     //!< Struct key or proto field name(s) as written in profile.json.
    nlohmann::json declare;
};

[[nodiscard]] std::vector<CapabilityRule> const& capabilityProfileV1();

//! Rewrites an engine-side ModelInfo / ServerInfo to what this host implements: the intersection of profile v1 and
//! the declaration. Struct keys that profile v1 does not list are removed; returns how many were removed.
std::size_t rewriteModelInfo(openengine::v1::ModelInfo& info);
std::size_t rewriteServerInfo(openengine::v1::ServerInfo& info);

} // namespace tensorrt_llm::oehost
