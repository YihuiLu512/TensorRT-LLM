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

//! Builds rank0 response elements as pkl trees, in the shapes of the baseline (pickle/README.md table): LlmResponse
//! with an LlmResult whose _result holds executor::Result bytes, ResponseWrapper, ErrorResponse, CancellingRequest.

#include "tensorrt_llm/openengine_host/pickle/ast.h"
#include "tensorrt_llm/openengine_host/resultCodec.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace tensorrt_llm::oehost::test
{

inline constexpr char const* kLlmRequestModule = "tensorrt_llm._torch.pyexecutor.llm_request";

inline pkl::Node* newObj(pkl::Document& d, char const* module, char const* name, pkl::Node* state)
{
    auto* n = d.makeNewObj(d.makeGlobal(module, name), d.makeTuple({}));
    n->as<pkl::Object>().state = state;
    return n;
}

inline pkl::Node* strKey(pkl::Document& d, char const* key)
{
    return d.makeStr(key);
}

//! PyResult with a nested PyResult.Diff, as create_response() pickles it (abridged).
inline pkl::Node* pyResult(pkl::Document& d)
{
    auto* diff = newObj(d, kLlmRequestModule, "PyResult.Diff",
        d.makeDict({{strKey(d, "context_logits_list"), d.makeList({})}, {strKey(d, "encoder_output"), d.makeNone()}}));
    return newObj(d, kLlmRequestModule, "PyResult",
        d.makeDict({{strKey(d, "_streaming"), d.makeBool(true)}, {strKey(d, "_chunk_size"), d.makeInt(1)},
            {strKey(d, "diff"), diff}}));
}

inline pkl::Node* llmResult(
    pkl::Document& d, std::string const& resultBytes, bool isFinal, std::int64_t cached, pkl::Node* extra = nullptr)
{
    std::vector<std::pair<pkl::Node*, pkl::Node*>> state{{strKey(d, "_result"), d.makeBytes(resultBytes)},
        {strKey(d, "_py_result"), pyResult(d)}, {strKey(d, "is_final"), d.makeBool(isFinal)},
        {strKey(d, "cached_tokens"), d.makeInt(cached)}, {strKey(d, "per_pos_drafted"), d.makeNone()},
        {strKey(d, "time_breakdown_metrics"), extra != nullptr ? extra : d.makeNone()}};
    return newObj(d, kLlmRequestModule, "LlmResult", d.makeDict(std::move(state)));
}

inline pkl::Node* llmResponse(pkl::Document& d, std::uint64_t clientId, pkl::Node* result,
    pkl::Node* errorMsg = nullptr, std::int64_t requestId = 1)
{
    return newObj(d, kLlmRequestModule, "LlmResponse",
        d.makeDict({{strKey(d, "request_id"), d.makeInt(requestId)},
            {strKey(d, "error_msg"), errorMsg != nullptr ? errorMsg : d.makeNone()},
            {strKey(d, "result"), result != nullptr ? result : d.makeNone()},
            {strKey(d, "client_id"), d.makeInt(pkl::Int::fromUint64(clientId))}}));
}

//! An LlmResponse carrying one streaming step.
inline pkl::Node* stepResponse(pkl::Document& d, std::uint64_t clientId, std::vector<std::int32_t> tokens,
    bool isFinal = false, FinishReason reason = FinishReason::kNotFinished, std::int64_t cached = 0)
{
    ResultFields f;
    f.isFinal = isFinal;
    f.isSequenceFinal = isFinal;
    f.outputTokenIds = {std::move(tokens)};
    f.finishReasons.assign(1, static_cast<std::int32_t>(reason));
    return llmResponse(d, clientId, llmResult(d, encodeResultFields(f), isFinal, cached));
}

inline pkl::Node* responseWrapper(pkl::Document& d, pkl::Node* response)
{
    auto* n = d.makeNewObj(d.makeGlobal("tensorrt_llm.executor.result", "ResponseWrapper"), d.makeTuple({}));
    n->as<pkl::Object>().state = d.makeTuple({response, d.makeNone(), d.makeNone()});
    return n;
}

inline pkl::Node* requestError(pkl::Document& d, std::string const& text)
{
    return d.makeReduce(d.makeGlobal("tensorrt_llm.executor.utils", "RequestError"), d.makeTuple({d.makeStr(text)}));
}

inline pkl::Node* errorResponse(pkl::Document& d, std::uint64_t clientId, pkl::Node* error, std::int64_t requestId = 7)
{
    return d.makeNewObj(d.makeGlobal("tensorrt_llm.executor.utils", "ErrorResponse"),
        d.makeTuple({d.makeInt(pkl::Int::fromUint64(clientId)), error, d.makeInt(requestId)}));
}

inline pkl::Node* cancellingRequest(pkl::Document& d, std::uint64_t clientId)
{
    return newObj(d, "tensorrt_llm.executor.request", "CancellingRequest",
        d.makeDict({{strKey(d, "id"), d.makeInt(pkl::Int::fromUint64(clientId))}}));
}

} // namespace tensorrt_llm::oehost::test
