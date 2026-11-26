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

//! Loads an engine adapter shared object (oehost_adapter.h): dlopen(RTLD_NOW | RTLD_LOCAL), oeh_adapter_create, ABI
//! major check, table size check. The record (path, sha256, name, version, ABI) goes to the adapter_loaded log line
//! and meta.json.

#include "tensorrt_llm/openengine_host/oehost_adapter.h"

#include <nlohmann/json.hpp>

#include <stdexcept>
#include <string>

namespace tensorrt_llm::oehost
{

class AdapterLoadError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

struct LoadedAdapter
{
    void* library = nullptr;
    oeh_adapter const* table = nullptr;
    std::string path;   //!< As loaded (absolute).
    std::string sha256; //!< Of the file, hex.
    std::string name;
    std::string version;
    std::uint32_t abiMajor = 0;
    std::uint32_t abiMinor = 0;

    [[nodiscard]] nlohmann::json describe() const;
};

//! <directory of /proc/self/exe>/<fileName>.
[[nodiscard]] std::string besideExecutable(std::string const& fileName);

//! Hex SHA-256 of a file. Throws AdapterLoadError when it cannot be read.
[[nodiscard]] std::string sha256OfFile(std::string const& path);

//! Loads path and creates the adapter with config (JSON text). Throws AdapterLoadError naming the cause.
[[nodiscard]] LoadedAdapter loadAdapter(std::string const& path, std::string const& config, oeh_host const* host);

//! destroy() on the table. The library stays mapped (its threads have stopped; unmapping buys nothing at exit).
void releaseAdapter(LoadedAdapter& adapter) noexcept;

} // namespace tensorrt_llm::oehost
