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

//! Turns one decoded result-lane frame (a pickle list built by rank0's handle_for_ipc_batched) into per-request items.
//! Elements: LlmResponse, ResponseWrapper (wrapping an LlmResponse) and ErrorResponse. The lane sentinel [None] never
//! reaches this class (IpcChannel reports it separately). Nothing is executed; every class named anywhere inside an
//! element must be on the allowlist.

#include "tensorrt_llm/openengine_host/pickle/ast.h"
#include "tensorrt_llm/openengine_host/resultCodec.h"

#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tensorrt_llm::oehost
{

//! Classes that may appear inside a response element, as (module, qualified name).
class ResponseAllowlist
{
public:
    //! The classes of the baseline (W1 inventory section 5.4 and errata E-07): LlmResponse, LlmResult, PyResult,
    //! PyResult.Diff, ResponseWrapper, ErrorResponse, RequestError.
    [[nodiscard]] static ResponseAllowlist defaults();

    //! The "response.globals" list of the launcher's template bundle fields.json (schema
    //! trtllm-openengine-cpp-host-template/1). Throws std::runtime_error when the text has no such list.
    [[nodiscard]] static ResponseAllowlist fromTemplateFields(std::string_view fieldsJson);

    void add(std::string module, std::string name);
    [[nodiscard]] bool contains(std::string_view module, std::string_view name) const;
    [[nodiscard]] std::size_t size() const noexcept;

private:
    std::set<std::pair<std::string, std::string>, std::less<>> mGlobals;
};

//! One response element addressed to one request.
struct ResponseItem
{
    enum class Kind
    {
        kResult, //!< An LlmResponse without error.
        kError,  //!< ErrorResponse, LlmResponse with error_msg, or an element the host could not interpret.
    };

    Kind kind = Kind::kResult;
    std::uint64_t clientId = 0;
    std::int64_t engineRequestId = 0; //!< rank0's request id (LlmResponse.request_id / ErrorResponse.request_id).
    bool wrapped = false;             //!< The LlmResponse came inside a ResponseWrapper.

    // kResult
    bool isFinal = false;           //!< LlmResult.is_final (what the Python host uses), not Result.isFinal.
    std::uint32_t cachedTokens = 0; //!< LlmResult.cached_tokens.
    ResultFields result;            //!< executor::Result decoded from LlmResult._result.

    // kError
    std::string errorMessage;     //!< str(error) as the Python host would report it.
    bool hostDecodeError = false; //!< The host could not interpret the element (unknown class, bad shape).
    bool fatalInPython = false;   //!< error_msg had a type the Python host treats as an engine-fatal error.
};

struct DecodedBatch
{
    std::vector<ResponseItem> items;
    //! Elements without a usable client id (or the whole frame when it is not a list); one reason each.
    std::vector<std::string> unroutable;
};

class ResponseDecoder
{
public:
    using ResultBytesDecoder = std::function<ResultFields(std::string_view)>;

    explicit ResponseDecoder(
        ResponseAllowlist allowlist = ResponseAllowlist::defaults(), ResultBytesDecoder decodeResult = {});

    //! Decodes the root of one lane frame. Never throws for malformed content: an element that cannot be read
    //! becomes an kError item (hostDecodeError) when its client id is known, an unroutable entry otherwise.
    [[nodiscard]] DecodedBatch decode(pkl::Node const* root) const;
    //! decode(doc.getRoot()), checking the allowlist once per frame: when every Global the Document holds is on the
    //! allowlist no element can reach a foreign class, so the per-element walk is skipped (same result).
    [[nodiscard]] DecodedBatch decode(pkl::Document const& doc) const;

    [[nodiscard]] ResponseAllowlist const& getAllowlist() const noexcept;

private:
    [[nodiscard]] DecodedBatch decodeElements(pkl::Node const* root, bool scanElements) const;

    ResponseAllowlist mAllowlist;
    ResultBytesDecoder mDecodeResult;
};

} // namespace tensorrt_llm::oehost
