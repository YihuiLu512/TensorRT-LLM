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

//! The TRT-LLM adapter's parts of the per-second self-report (diag.h): "ipc" with queues.send_queue_depth, and the
//! launcher supervision keys of "health". The core merges them into its own sample (sampleCore, mergeJson).

#include "tensorrt_llm/openengine_host/launcherControl.h"

#include <nlohmann/json.hpp>

namespace tensorrt_llm::oehost
{

struct IpcCounters;

//! {"ipc": {...}, "queues": {"send_queue_depth": n}}.
[[nodiscard]] nlohmann::json sampleIpc(IpcCounters const& ipc);

//! {"health": {"launcher_configured", "launcher_serving", "launcher_consecutive_failures", "launcher_checks",
//! "launcher_failures", "gone"}} ("serving" is the core's).
[[nodiscard]] nlohmann::json sampleLauncher(LauncherControl::State const& state);

} // namespace tensorrt_llm::oehost
