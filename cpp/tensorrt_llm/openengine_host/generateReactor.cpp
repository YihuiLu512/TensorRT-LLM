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

#include "tensorrt_llm/openengine_host/generateReactor.h"

#include <utility>

namespace tensorrt_llm::oehost
{

namespace
{

detail::BridgeHolder makeBridge(
    RequestEncoder encoder, ResponseDecoder decoder, GenerateRuntime::Submit submit, std::uint64_t handleBase)
{
    return detail::BridgeHolder{
        std::make_unique<TrtllmBridge>(std::move(encoder), std::move(decoder), std::move(submit), handleBase)};
}

constexpr std::uint64_t kLegacyHandleBase = namespaceClientId(kHostFrontendId, 0);

} // namespace

GenerateRuntime::GenerateRuntime(RequestEncoder encoder, ResponseDecoder decoder, Submit submit, GenerateConfig config)
    : detail::BridgeHolder(makeBridge(std::move(encoder), std::move(decoder), std::move(submit), kLegacyHandleBase))
    , CoreRuntime(bridge->table(), config, kLegacyHandleBase)
{
    bridge->setSink(sink());
}

GenerateRuntime::~GenerateRuntime()
{
    stop();
}

void GenerateRuntime::onBatch(pkl::Document&& batch)
{
    bridge->onBatch(std::move(batch));
}

TrtllmBridge& GenerateRuntime::getBridge() noexcept
{
    return *bridge;
}

} // namespace tensorrt_llm::oehost
