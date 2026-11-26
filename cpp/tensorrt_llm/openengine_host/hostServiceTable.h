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

//! The host service table of oehost_adapter.h (oeh_host) implemented with the core's facilities: logging (hostLog.h),
//! thread naming and the thread table, injection points (diag.h), CLOCK_MONOTONIC, and unary gRPC calls through the
//! core's gRPC library (one insecure channel per target, reused).

#include "tensorrt_llm/openengine_host/oehost_adapter.h"

#include <cstdint>
#include <memory>

namespace tensorrt_llm::oehost
{

class HostServiceTable
{
public:
    HostServiceTable();
    HostServiceTable(HostServiceTable const&) = delete;
    HostServiceTable& operator=(HostServiceTable const&) = delete;
    ~HostServiceTable();

    //! Valid for the life of this object.
    [[nodiscard]] oeh_host const* get() const noexcept;

    //! Cancels every call of call_unary still running and waits (bounded) for their completions.
    void cancelAllCalls();

private:
    struct Impl;
    std::unique_ptr<Impl> mImpl;
};

} // namespace tensorrt_llm::oehost
