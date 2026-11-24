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

// Test adapter for hostExitTest: start() leaves a thread behind that reports the engine dead 200 ms later and then
// fails with exit status 7, so the host leaves main() while that thread still runs; stop() joins it. The report
// reaches the host's control plane through the engine-side hooks, so the control plane must outlive stop().

#include "tensorrt_llm/openengine_host/oehost_adapter.h"

#include <chrono>
#include <cstring>
#include <thread>

namespace
{

struct DyingStart
{
    oeh_adapter table{};
    oeh_sink const* sink = nullptr;
    std::thread late;
};

char const kStartError[] = "dying-start adapter: start fails on purpose";

int start(void* self, oeh_sink const* sink, oeh_bytes* err)
{
    auto* a = static_cast<DyingStart*>(self);
    a->sink = sink;
    a->late = std::thread(
        [a]
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            a->sink->on_engine_dead(a->sink->ctx, oeh_bytes{});
        });
    err->data = reinterpret_cast<uint8_t const*>(kStartError);
    err->len = sizeof(kStartError) - 1;
    return 7;
}

void stop(void* self)
{
    auto* a = static_cast<DyingStart*>(self);
    if (a->late.joinable())
    {
        a->late.join();
    }
}

void destroy(void* self)
{
    stop(self);
    delete static_cast<DyingStart*>(self);
}

} // namespace

extern "C" OEH_ADAPTER_EXPORT oeh_adapter const* oeh_adapter_create(
    uint32_t abi_major, oeh_bytes, oeh_host const*, oeh_bytes*)
{
    if (abi_major != OEH_ABI_MAJOR)
    {
        return nullptr;
    }
    auto* a = new DyingStart;
    a->table.struct_size = sizeof(oeh_adapter);
    a->table.abi_major = OEH_ABI_MAJOR;
    a->table.abi_minor = OEH_ABI_MINOR;
    a->table.name = "dying-start";
    a->table.version = "1";
    a->table.self = a;
    a->table.start = &start;
    a->table.stop = &stop;
    a->table.destroy = &destroy;
    return &a->table;
}
