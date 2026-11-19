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

//! Request validation and field derivation rules of RequestBuilder, as free functions so that each rule can be
//! tested on its own (V-04). The semantics are those of the Python OpenEngine host's Generate path:
//! grpc/openengine/servicer.py (_generate), grpc/openengine/request_mapping.py (sampling_params_from_request,
//! _metadata_from_context), llmapi/llm.py (_prepare_sampling_params, _check_arguments) and
//! sampling_params.py (_setup, _validate).

#include "tensorrt_llm/openengine_host/requestBuilder.h"

#include <grpcpp/support/status.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace tensorrt_llm::oehost
{

//! A JSON number as Python wrote it: an int stays an int, a float stays a float (for repr()).
struct PyNumber
{
    double value = 0.0;
    bool isInt = false;
    int64_t intValue = 0;
};

//! One entry of ModelInfo.extra["trtllm.params"] (openengine_conventions.AcceptedValues).
struct AcceptedValues
{
    enum class Form
    {
        kAny,
        kRange,
        kValues,
        kNone,
    };

    Form form = Form::kAny;
    std::optional<PyNumber> min;
    std::optional<PyNumber> max;
    bool minExclusive = false;
    bool maxExclusive = false;
    std::vector<PyNumber> values;

    [[nodiscard]] bool accepts(double value) const;
    //! AcceptedValues.describe(): the set in words, for error messages.
    [[nodiscard]] std::string describe() const;
};

//! Model-level constants from fields.json["model"] that the rules read.
struct ModelConstants
{
    int64_t endId = 0;
    std::vector<int64_t> generationConfigEosTokenIds;
    std::set<std::string> recordedRequestFields;
    //! Sampling field name -> accepted values; a field missing here accepts no value.
    std::map<std::string, AcceptedValues> sampling;
    uint64_t maxNumSequences = 1; //!< The launcher's limit (the C++ host itself serves only 1).
    std::size_t maxStopConditions = 64;
    std::size_t maxCacheSaltUtf8Bytes = 256;
    std::optional<int64_t> maxNumTokens;
    bool enableChunkedPrefill = false;
    int64_t cpSize = 1;
};

//! Python repr() of a float ("1.0", "0.1", "1e-05", "1e+16", "nan", "inf", "-inf").
[[nodiscard]] std::string pyFloatRepr(double value);
//! Python repr() of a JSON number as written by Python.
[[nodiscard]] std::string pyNumberRepr(PyNumber const& value);

//! SamplingParams._setup rule R4 (sampling_params.py): the request's stop token ids in order (duplicates kept), then
//! each generation_config eos id that differs from endId and is not yet in the list; nullopt (None) when empty.
[[nodiscard]] std::optional<std::vector<int64_t>> mergeStopTokenIds(
    std::vector<int64_t> const& requestIds, std::vector<int64_t> const& eosIds, int64_t endId);

//! The sampling fields the request sets, intersected with recordedRequestFields (SamplingParams.
//! _set_request_provided_fields), sorted.
[[nodiscard]] std::vector<std::string> requestProvidedFields(
    openengine::v1::GenerateRequest const& req, std::set<std::string> const& recorded);

//! GenerationRequest.trace_headers from the metadata: traceparent / tracestate in order of first arrival, the last
//! value of a repeated key wins; nullopt (None) when neither is present.
[[nodiscard]] std::optional<std::vector<std::pair<std::string, std::string>>> traceHeaders(
    RequestMetadata const& metadata);

//! Validates the request in the order of the Python host's Generate path; the first failure is returned with the
//! status code and message the Python host uses. An input that the Python host accepts but the C++ host does not
//! implement (profile v1) yields UNIMPLEMENTED, but only after every check the Python host would still run has passed,
//! so that a request the Python host rejects is rejected with the same code. Checks that run on rank0 (max_tokens
//! against max_seq_len, executor::SamplingConfig ranges) are not repeated here.
[[nodiscard]] grpc::Status validateRequest(
    openengine::v1::GenerateRequest const& req, RequestMetadata const& metadata, ModelConstants const& model);

} // namespace tensorrt_llm::oehost
