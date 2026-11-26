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

//! Internal state of RequestBuilder: the decoded template, the indices into it and the model constants. Exposed for
//! the unit tests and the corpus driver; the host itself only uses RequestBuilder.

#include "tensorrt_llm/openengine_host/pickle/ast.h"
#include "tensorrt_llm/openengine_host/requestBuilder.h"
#include "tensorrt_llm/openengine_host/requestRules.h"

#include "openengine/v1/generation.pb.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace tensorrt_llm::oehost
{

class RequestBuilderImpl
{
public:
    //! Reads and checks the template package; see RequestBuilder::load.
    static std::unique_ptr<RequestBuilderImpl> load(std::string const& templateDir);

    RequestBuilderImpl() = default;
    RequestBuilderImpl(RequestBuilderImpl const&) = delete;
    RequestBuilderImpl& operator=(RequestBuilderImpl const&) = delete;

    [[nodiscard]] BuildResult build(
        openengine::v1::GenerateRequest const& req, uint64_t clientId, RequestMetadata const& metadata) const;
    [[nodiscard]] BuildResult buildCancel(uint64_t clientId) const;
    [[nodiscard]] uint64_t clientIdFor(uint64_t counter) const;

    //! The patched GenerationRequest tree for an already validated request. Unchanged parts of the template are shared
    //! with the template Document, which outlives out.
    [[nodiscard]] pkl::Node* buildTree(pkl::Document& out, openengine::v1::GenerateRequest const& req,
        uint64_t clientId, RequestMetadata const& metadata) const;

    [[nodiscard]] ModelConstants const& getModel() const noexcept
    {
        return mModel;
    }

    //! The decoded request_template.pkl (GenerationRequest object).
    [[nodiscard]] pkl::Node const* getTemplateRoot() const noexcept
    {
        return mRoot;
    }

    //! fields.json template_request: the GenerateRequest the template was built from.
    [[nodiscard]] openengine::v1::GenerateRequest const& getTemplateRequest() const noexcept
    {
        return mTemplateRequest;
    }

    //! The template's GenerationRequest.id.
    [[nodiscard]] uint64_t getTemplateClientId() const noexcept
    {
        return mTemplateClientId;
    }

    //! Index of a SamplingParams field in the _restore_sampling_params tuple; throws std::out_of_range.
    [[nodiscard]] std::size_t samplingIndex(std::string const& name) const
    {
        return mSamplingIndex.at(name);
    }

    //! DerivedParams read from a tree made by buildTree.
    [[nodiscard]] DerivedParams derivedFrom(pkl::Node const* root) const;

    //! The template's SamplingParams state tuple.
    [[nodiscard]] pkl::Node const* getTemplateSamplingTuple() const noexcept
    {
        return mSamplingTuple;
    }

private:
    void checkTemplate();

    ModelConstants mModel;
    openengine::v1::GenerateRequest mTemplateRequest;
    pkl::Document mTemplate;
    pkl::Node* mRoot = nullptr;           //!< GenerationRequest object.
    pkl::Node* mState = nullptr;          //!< Its state dict.
    pkl::Node* mSamplingObject = nullptr; //!< REDUCE(_restore_sampling_params, (tuple,)).
    pkl::Node* mSamplingTuple = nullptr;  //!< The positional field tuple.
    pkl::Node* mPromptTag = nullptr;      //!< "\x00i32be" tag string of _prompt_token_ids.
    std::map<std::string, std::size_t> mSamplingIndex;
    std::map<std::string, std::size_t> mStateIndex;
    std::string mRequestModule;
    uint64_t mFrontendId = 1;
    uint64_t mShift = 57;
    uint64_t mCounterMask = (uint64_t{1} << 57) - 1;
    uint64_t mTemplateClientId = 0;
};

} // namespace tensorrt_llm::oehost
