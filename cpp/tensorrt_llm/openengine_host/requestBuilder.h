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

//! RequestBuilder: turns an OpenEngine GenerateRequest into the pickled GenerationRequest frame that rank0 expects.
//!
//! The launcher writes a template package (request_template.pkl, response_sample.pkl, fields.json) into a directory.
//! load() decodes the template once; build() patches a per-request copy of the template (profile v1 fields only),
//! validates the request with the same checks and status codes as the Python OpenEngine host mapping layer, and
//! encodes the result with pickle protocol 4. The returned frame carries no HMAC; the IPC channel appends it.

#include <grpcpp/support/status.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace openengine::v1
{
class GenerateRequest;
} // namespace openengine::v1

namespace tensorrt_llm::oehost
{

//! gRPC invocation metadata of a Generate call, in arrival order (key, value).
using RequestMetadata = std::vector<std::pair<std::string, std::string>>;

//! SamplingParams values of a built frame that the response side needs, read back from the frame's own tree, so they
//! are exactly what rank0 receives (the R4 stop-token merge is done once, in RequestBuilder).
struct DerivedParams
{
    int64_t endId = -1;                  //!< SamplingParams.end_id (the template's, i.e. the tokenizer eos).
    std::vector<int64_t> stopTokenIds;   //!< SamplingParams.stop_token_ids after the merge; empty when None.
    bool includeStopStrInOutput = false; //!< SamplingParams.include_stop_str_in_output.
    bool ignoreEos = false;              //!< SamplingParams.ignore_eos (rank0 then drops end_id and stop words).
    std::optional<uint32_t> maxTokens;   //!< SamplingParams.max_tokens; nullopt is None (rank0 deduces it).
    uint32_t promptTokens = 0;           //!< len(prompt_token_ids).
};

struct BuildResult
{
    grpc::Status status;
    std::string frame;     //!< Pickle bytes (protocol 4) without HMAC; empty unless status.ok().
    DerivedParams derived; //!< Set when status.ok().
};

class RequestBuilderImpl;

class RequestBuilder
{
public:
    //! Reads the template package from templateDir. Throws std::runtime_error when a file is missing or does not
    //! have the expected shape (the host must not start with a template it cannot patch).
    static std::unique_ptr<RequestBuilder> load(std::string const& templateDir);

    ~RequestBuilder();
    RequestBuilder(RequestBuilder const&) = delete;
    RequestBuilder& operator=(RequestBuilder const&) = delete;

    //! Validates req and returns the GenerationRequest frame with id = clientId. Thread-safe (const, no shared
    //! mutable state). A failed validation returns the gRPC status the Python host would return and an empty frame.
    BuildResult build(openengine::v1::GenerateRequest const& req, uint64_t clientId) const;

    //! As build(req, clientId), with the call's invocation metadata: traceparent / tracestate become
    //! GenerationRequest.trace_headers and openengine-* / affinity keys are checked as the Python host checks them.
    BuildResult build(
        openengine::v1::GenerateRequest const& req, uint64_t clientId, RequestMetadata const& metadata) const;

    //! The client id of the counter-th request of this host: (frontend_id << shift) | (counter & counter_mask), with
    //! the values of fields.json request.client_id.
    [[nodiscard]] uint64_t clientIdFor(uint64_t counter) const;

    //! Returns the CancellingRequest frame for clientId.
    BuildResult buildCancel(uint64_t clientId) const;

    //! Implementation access for tests and the corpus driver (requestRules.h).
    [[nodiscard]] RequestBuilderImpl const& impl() const
    {
        return *mImpl;
    }

private:
    explicit RequestBuilder(std::unique_ptr<RequestBuilderImpl> impl);

    std::unique_ptr<RequestBuilderImpl> mImpl;
};

} // namespace tensorrt_llm::oehost
