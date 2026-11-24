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

//! NullAdapter: the engine adapter of libnull_oeh_adapter.so (name "null"). It serves Generate from NullEngine
//! (nullEngine.h: the E18 S-IN schedule and token encoding on the C ABI of oehost_adapter.h). Requests need
//! token_ids and stopping.max_tokens > 0; prompt_tokens is the number of token ids. It handles no Control call (the
//! host answers them by itself) and has no launcher, so it never calls on_health or on_gone.

#include "tensorrt_llm/openengine_host/adapters/null/nullEngine.h"
#include "tensorrt_llm/openengine_host/oehost_adapter.hpp"

#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

namespace tensorrt_llm::oehost::nulladapter
{

//! Holds the adapter's copy of the host table (fields beyond the host's struct_size zeroed), so that the base class
//! only sees fields the host provides.
class HostCopy
{
protected:
    explicit HostCopy(oeh_host const* host) noexcept;

    [[nodiscard]] oeh_host const* hostCopy() const noexcept
    {
        return mHasHost ? &mHost : nullptr;
    }

private:
    oeh_host mHost{};
    bool mHasHost = false;
};

class NullAdapter final : private HostCopy, public oeh::Adapter
{
public:
    NullAdapter(NullConfig config, oeh_host const* host);
    ~NullAdapter() override;

    std::optional<Failure> start(oeh_sink const& sink) override;
    std::variant<Prepared, Failure> prepare(
        std::uint64_t handle, std::string_view request, oeh_bytes metadata) override;
    int submit(std::uint64_t handle, void* prepared) override;
    void discard(void* prepared) override;
    int cancel(std::uint64_t handle) override;
    std::optional<std::string> stats(int kind) override;
    void stop() override;

    //! The engine, once started (tests).
    [[nodiscard]] NullEngine* engine() noexcept
    {
        return mEngine.get();
    }

    //! The version string of the adapter table.
    static char const* versionString() noexcept;

private:
    NullConfig mConfig;
    oeh_sink mSink{};
    std::unique_ptr<NullEngine> mEngine;
};

//! What oeh_adapter_create does, without the export: the table of a new NullAdapter, or nullptr with *error set.
[[nodiscard]] oeh_adapter const* createNullAdapter(
    std::uint32_t abiMajor, oeh_bytes config, oeh_host const* host, std::string& error) noexcept;

} // namespace tensorrt_llm::oehost::nulladapter
