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

//! Inside an adapter shared object (libtrtllm_oeh_adapter.so) the host facilities that adapter-side sources call
//! (hostLog.h: logEvent, setCurrentThreadName; diag.h: injectPoint) are implemented over the host service table
//! (oeh_host) by adapterShim.cpp, which replaces hostLog.cpp and diag.cpp there. install() is called by
//! oeh_adapter_create before any other adapter code runs.

#include "tensorrt_llm/openengine_host/hostLog.h"
#include "tensorrt_llm/openengine_host/oehost_adapter.h"

namespace tensorrt_llm::oehost::adapter_shim
{

//! host: valid for the adapter's lifetime; level: lines above it are not sent; inject: whether the host has
//! injection points configured (injectPoint calls reach oeh_host.inject_point only then).
void install(oeh_host const* host, LogLevel level, bool inject) noexcept;

} // namespace tensorrt_llm::oehost::adapter_shim
