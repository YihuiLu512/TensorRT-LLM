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

// The only symbol libnull_oeh_adapter.so exports (null_oeh_adapter.map hides the rest).

#include "tensorrt_llm/openengine_host/adapters/null/nullAdapter.h"

#include <string>

extern "C" OEH_ADAPTER_EXPORT oeh_adapter const* oeh_adapter_create(
    uint32_t abi_major, oeh_bytes config, oeh_host const* host, oeh_bytes* err)
{
    // Static storage of the adapter: valid until the next failing call on this thread.
    thread_local std::string error;
    error.clear();
    auto const* table = tensorrt_llm::oehost::nulladapter::createNullAdapter(abi_major, config, host, error);
    if (table == nullptr && err != nullptr)
    {
        *err = oeh::bytesOf(error);
    }
    return table;
}
