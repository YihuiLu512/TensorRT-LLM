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

//! stderr logging (one line per event) and thread naming for trtllm-openengine-host.

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tensorrt_llm::oehost
{

enum class LogLevel
{
    kError,
    kWarning,
    kInfo,
    kDebug,
};

//! Throws std::invalid_argument for anything but error / warning / info / debug.
[[nodiscard]] LogLevel parseLogLevel(std::string_view text);

void setLogLevel(LogLevel level) noexcept;

using LogFields = std::vector<std::pair<std::string_view, std::string>>;

//! Writes "<UTC time> <level> d1 event=<event> key=value ..." as one line to stderr (values containing spaces,
//! quotes or '=' are double-quoted with escapes). Thread-safe.
void logEvent(LogLevel level, std::string_view event, LogFields const& fields = {});

//! pthread_setname_np on the calling thread (names are truncated to 15 bytes) and records name <-> tid for
//! threadRegistry().
void setCurrentThreadName(std::string const& name);

//! Names a gRPC callback thread "d1-grpc-<n>" the first time it runs host code; no-op afterwards.
void nameGrpcThreadOnce();

//! (name, tid) of every thread named through this file.
[[nodiscard]] std::vector<std::pair<std::string, long>> threadRegistry();

} // namespace tensorrt_llm::oehost
