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

#include "tensorrt_llm/openengine_host/coalesce.h"

#include <utility>

namespace tensorrt_llm::oehost
{

namespace oe = openengine::v1;

bool canCoalesce(oe::GenerateResponse const& tail, oe::GenerateResponse const& next, std::size_t maxTokens)
{
    if (!tail.has_token() || !next.has_token() || tail.has_usage() || next.has_usage())
    {
        return false;
    }
    auto const& a = tail.token();
    auto const& b = next.token();
    if (!a.has_output_index() || !b.has_output_index() || a.output_index() != b.output_index())
    {
        return false;
    }
    if (tail.request_id() != next.request_id())
    {
        return false;
    }
    return static_cast<std::size_t>(a.tokens_size()) + static_cast<std::size_t>(b.tokens_size()) <= maxTokens;
}

void coalesceInto(oe::GenerateResponse& tail, oe::GenerateResponse& next)
{
    auto* dst = tail.mutable_token();
    auto* src = next.mutable_token();
    auto* tokens = dst->mutable_tokens();
    tokens->Reserve(tokens->size() + src->tokens_size());
    for (auto& info : *src->mutable_tokens())
    {
        *tokens->Add() = std::move(info);
    }
    if (!src->text().empty())
    {
        dst->mutable_text()->append(src->text());
    }
    next.Clear();
}

} // namespace tensorrt_llm::oehost
