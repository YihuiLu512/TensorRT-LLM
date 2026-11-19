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

//! Internal helper shared by the pickle sources; not part of the public API.

#include "tensorrt_llm/openengine_host/pickle/ast.h"

#include <type_traits>
#include <variant>

namespace tensorrt_llm::oehost::pkl::detail
{

//! Calls f(Node*&) for every child slot of node in canonical order (callable, args, kwargs, appended, setItems,
//! state for objects). Slots may hold nullptr.
template <typename F>
void forEachChildSlot(Node& node, F&& f)
{
    std::visit(
        [&](auto& v)
        {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, Tuple> || std::is_same_v<T, List> || std::is_same_v<T, Set>
                || std::is_same_v<T, FrozenSet>)
            {
                for (auto& c : v.items)
                {
                    f(c);
                }
            }
            else if constexpr (std::is_same_v<T, Dict>)
            {
                for (auto& [k, val] : v.items)
                {
                    f(k);
                    f(val);
                }
            }
            else if constexpr (std::is_same_v<T, Object>)
            {
                f(v.callable);
                f(v.args);
                f(v.kwargs);
                for (auto& c : v.appended)
                {
                    f(c);
                }
                for (auto& [k, val] : v.setItems)
                {
                    f(k);
                    f(val);
                }
                f(v.state);
            }
        },
        node.value);
}

} // namespace tensorrt_llm::oehost::pkl::detail
