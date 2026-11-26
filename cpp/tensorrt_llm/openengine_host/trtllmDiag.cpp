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

#include "tensorrt_llm/openengine_host/trtllmDiag.h"

#include "tensorrt_llm/openengine_host/ipcChannel.h"

namespace tensorrt_llm::oehost
{

nlohmann::json sampleIpc(IpcCounters const& ipc)
{
    auto n = [](std::atomic<std::uint64_t> const& a) { return a.load(std::memory_order_relaxed); };
    auto const submitted = n(ipc.requestsSubmitted);
    auto const sent = n(ipc.framesSent);
    nlohmann::json j = nlohmann::json::object();
    j["ipc"] = {{"requests_submitted", submitted}, {"requests_refused", n(ipc.requestsRefused)}, {"frames_sent", sent},
        {"frames_received", n(ipc.framesReceived)}, {"bad_hmac", n(ipc.badHmac)},
        {"decode_errors", n(ipc.decodeErrors)}, {"sentinels", n(ipc.sentinels)}};
    j["queues"] = {{"send_queue_depth", submitted >= sent ? submitted - sent : 0}};
    return j;
}

nlohmann::json sampleLauncher(LauncherControl::State const& m)
{
    nlohmann::json j = nlohmann::json::object();
    j["health"] = {{"launcher_configured", m.launcherConfigured}, {"launcher_serving", m.launcherServing},
        {"launcher_consecutive_failures", m.consecutiveFailures}, {"launcher_checks", m.checks},
        {"launcher_failures", m.failures}, {"gone", m.gone}};
    return j;
}

} // namespace tensorrt_llm::oehost
