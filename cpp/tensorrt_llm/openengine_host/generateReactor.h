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

//! The TRT-LLM host's Generate data plane in one object, as the tests and in-process tools use it: the core's
//! CoreRuntime (coreRuntime.h) connected, through the adapter ABI, to the data plane of the TRT-LLM adapter
//! (TrtllmBridge: RequestEncoder for requests, ResponseDecoder + TrtllmEventizer for result frames). Handles are
//! the executor client ids of this frontend (namespaceClientId(1, counter)).

#include "tensorrt_llm/openengine_host/coreRuntime.h"
#include "tensorrt_llm/openengine_host/trtllmBridge.h"

#include <memory>

namespace tensorrt_llm::oehost
{

namespace detail
{
//! Holds the bridge so that it is built before the CoreRuntime base that uses its adapter table.
struct BridgeHolder
{
    std::unique_ptr<TrtllmBridge> bridge;
};
} // namespace detail

class GenerateRuntime : private detail::BridgeHolder, public CoreRuntime
{
public:
    using Submit = TrtllmBridge::Submit;

    GenerateRuntime(RequestEncoder encoder, ResponseDecoder decoder, Submit submit, GenerateConfig config = {});
    ~GenerateRuntime() override;

    //! d1-ipc-recv: one authenticated, decoded result frame.
    void onBatch(pkl::Document&& batch);

    [[nodiscard]] TrtllmBridge& getBridge() noexcept;
};

} // namespace tensorrt_llm::oehost
