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

//! Link to libtensorrt_llm's executor::Serialization, the codec of LlmResult._result bytes.

#include <cstddef>

namespace tensorrt_llm::oehost
{

//! Startup self-check: serializes an executor::Result through libtensorrt_llm and reads it back. Returns the
//! serialized size; throws std::runtime_error when the round trip does not reproduce the result.
std::size_t probeResultCodec();

} // namespace tensorrt_llm::oehost
