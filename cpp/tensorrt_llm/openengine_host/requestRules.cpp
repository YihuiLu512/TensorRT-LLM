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

#include "tensorrt_llm/openengine_host/requestRules.h"

#include "openengine/v1/generation.pb.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>

namespace tensorrt_llm::oehost
{
namespace
{

using openengine::v1::GenerateRequest;

//! The sampling fields of GenerateRequest.sampling, in SAMPLING_PARAM_NAMES order.
constexpr std::array<char const*, 8> kSamplingNames
    = {"temperature", "top_p", "top_k", "min_p", "frequency_penalty", "presence_penalty", "repetition_penalty", "seed"};

constexpr char const* kHostName = "trtllm-openengine-host";

bool isFloatSamplingField(std::string const& name)
{
    return name != "top_k" && name != "seed";
}

//! The value of a sampling field the request sets, as a double, and its Python repr.
struct SamplingValue
{
    bool set = false;
    double value = 0.0;
    std::string repr;
};

SamplingValue samplingValue(GenerateRequest const& req, std::string const& name)
{
    SamplingValue out;
    if (!req.has_sampling())
    {
        return out;
    }
    auto const& s = req.sampling();
    auto setFloat = [&](bool has, double v)
    {
        if (has)
        {
            out = {true, v, pyFloatRepr(v)};
        }
    };
    if (name == "temperature")
        setFloat(s.has_temperature(), s.temperature());
    else if (name == "top_p")
        setFloat(s.has_top_p(), s.top_p());
    else if (name == "min_p")
        setFloat(s.has_min_p(), s.min_p());
    else if (name == "frequency_penalty")
        setFloat(s.has_frequency_penalty(), s.frequency_penalty());
    else if (name == "presence_penalty")
        setFloat(s.has_presence_penalty(), s.presence_penalty());
    else if (name == "repetition_penalty")
        setFloat(s.has_repetition_penalty(), s.repetition_penalty());
    else if (name == "top_k" && s.has_top_k())
        out = {true, static_cast<double>(s.top_k()), std::to_string(s.top_k())};
    else if (name == "seed" && s.has_seed())
        out = {true, static_cast<double>(s.seed()), std::to_string(s.seed())};
    return out;
}

bool isAsciiDecimal(std::string const& text)
{
    return !text.empty() && std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; });
}

//! A Status plus "the Python host would accept this, but the C++ host does not implement it" bookkeeping.
class Checker
{
public:
    //! A rejection the Python host makes at this point; it wins over any pending UNIMPLEMENTED.
    static grpc::Status fail(grpc::StatusCode code, std::string message)
    {
        return {code, std::move(message)};
    }

    //! An input the Python host accepts here that the C++ host does not implement. Only the first one is kept.
    void unsupported(std::string message)
    {
        if (!mPending)
        {
            mPending = std::move(message);
        }
    }

    [[nodiscard]] grpc::Status finish() const
    {
        if (mPending)
        {
            return {grpc::StatusCode::UNIMPLEMENTED, *mPending};
        }
        return grpc::Status::OK;
    }

private:
    std::optional<std::string> mPending;
};

std::string const* extraKind(GenerateRequest const& req, std::string const& key, google::protobuf::Value const** out)
{
    *out = nullptr;
    if (!req.has_extra())
    {
        return nullptr;
    }
    auto const& fields = req.extra().fields();
    auto it = fields.find(key);
    if (it == fields.end())
    {
        return nullptr;
    }
    *out = &it->second;
    return &it->first;
}

std::string candidateKind(openengine::v1::CandidateTokenSelection const& selection)
{
    switch (selection.selection_case())
    {
    case openengine::v1::CandidateTokenSelection::kTopN: return "top_n";
    case openengine::v1::CandidateTokenSelection::kTokenIds: return "token_ids";
    case openengine::v1::CandidateTokenSelection::kAll: return "all";
    default: return "";
    }
}

std::string guideName(openengine::v1::GuidedDecoding const& guided)
{
    using G = openengine::v1::GuidedDecoding;
    switch (guided.guide_case())
    {
    case G::kJsonSchema: return "json_schema";
    case G::kRegex: return "regex";
    case G::kEbnfGrammar: return "ebnf_grammar";
    case G::kStructuralTag: return "structural_tag";
    case G::kChoice: return "choice";
    case G::kJsonObject: return "json_object";
    default: return "";
    }
}

} // namespace

std::string pyFloatRepr(double value)
{
    if (std::isnan(value))
    {
        return "nan";
    }
    if (std::isinf(value))
    {
        return value < 0 ? "-inf" : "inf";
    }
    // Shortest round-trip digits in scientific form "d[.ddd]e[+-]XX", then Python's float_repr_style 'short'
    // layout: exponent notation when the decimal point position is <= -4 or > 16.
    std::array<char, 64> buf{};
    auto const res = std::to_chars(buf.data(), buf.data() + buf.size(), value, std::chars_format::scientific);
    std::string sci(buf.data(), res.ptr);
    std::string sign;
    if (!sci.empty() && sci[0] == '-')
    {
        sign = "-";
        sci.erase(0, 1);
    }
    auto const ePos = sci.find('e');
    std::string mantissa = sci.substr(0, ePos);
    int const exponent = std::stoi(sci.substr(ePos + 1));
    std::string digits;
    for (char c : mantissa)
    {
        if (c != '.')
        {
            digits.push_back(c);
        }
    }
    while (digits.size() > 1 && digits.back() == '0')
    {
        digits.pop_back();
    }
    int const decpt = exponent + 1;
    int const nDigits = static_cast<int>(digits.size());
    std::string out;
    if (decpt <= -4 || decpt > 16)
    {
        out = digits.substr(0, 1);
        if (nDigits > 1)
        {
            out += "." + digits.substr(1);
        }
        int const e = decpt - 1;
        std::string expDigits = std::to_string(e < 0 ? -e : e);
        if (expDigits.size() < 2)
        {
            expDigits.insert(0, "0");
        }
        out += std::string("e") + (e < 0 ? "-" : "+") + expDigits;
    }
    else if (decpt <= 0)
    {
        out = "0." + std::string(static_cast<std::size_t>(-decpt), '0') + digits;
    }
    else if (decpt >= nDigits)
    {
        out = digits + std::string(static_cast<std::size_t>(decpt - nDigits), '0') + ".0";
    }
    else
    {
        out = digits.substr(0, decpt) + "." + digits.substr(decpt);
    }
    return sign + out;
}

std::string pyNumberRepr(PyNumber const& value)
{
    return value.isInt ? std::to_string(value.intValue) : pyFloatRepr(value.value);
}

bool AcceptedValues::accepts(double value) const
{
    if (form == Form::kAny)
    {
        return true;
    }
    if (form == Form::kNone || !std::isfinite(value))
    {
        return false;
    }
    if (form == Form::kValues)
    {
        return std::any_of(values.begin(), values.end(), [&](PyNumber const& v) { return v.value == value; });
    }
    if (min && (value < min->value || (minExclusive && value == min->value)))
    {
        return false;
    }
    return !max || !(value > max->value || (maxExclusive && value == max->value));
}

std::string AcceptedValues::describe() const
{
    switch (form)
    {
    case Form::kAny: return "any value";
    case Form::kNone: return "no value";
    case Form::kValues:
    {
        std::string out = "only ";
        for (std::size_t i = 0; i < values.size(); ++i)
        {
            out += (i ? ", " : "") + pyNumberRepr(values[i]);
        }
        return out;
    }
    case Form::kRange: break;
    }
    std::string const low = (minExclusive || !min) ? "(" : "[";
    std::string const high = (maxExclusive || !max) ? ")" : "]";
    std::string const lowText = min ? pyNumberRepr(*min) : "-inf";
    std::string const highText = max ? pyNumberRepr(*max) : "inf";
    return "values in " + low + lowText + ", " + highText + high;
}

std::optional<std::vector<int64_t>> mergeStopTokenIds(
    std::vector<int64_t> const& requestIds, std::vector<int64_t> const& eosIds, int64_t endId)
{
    std::vector<int64_t> merged = requestIds;
    for (int64_t const id : eosIds)
    {
        if (id != endId && std::find(merged.begin(), merged.end(), id) == merged.end())
        {
            merged.push_back(id);
        }
    }
    if (merged.empty())
    {
        return std::nullopt;
    }
    return merged;
}

std::vector<std::string> requestProvidedFields(GenerateRequest const& req, std::set<std::string> const& recorded)
{
    std::vector<std::string> out;
    for (char const* name : kSamplingNames)
    {
        if (samplingValue(req, name).set && recorded.count(name) != 0)
        {
            out.emplace_back(name);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::optional<std::vector<std::pair<std::string, std::string>>> traceHeaders(RequestMetadata const& metadata)
{
    std::vector<std::pair<std::string, std::string>> headers;
    for (auto const& [key, value] : metadata)
    {
        if (key != "traceparent" && key != "tracestate")
        {
            continue;
        }
        auto it = std::find_if(headers.begin(), headers.end(), [&](auto const& h) { return h.first == key; });
        if (it == headers.end())
        {
            headers.emplace_back(key, value);
        }
        else
        {
            it->second = value;
        }
    }
    if (headers.empty())
    {
        return std::nullopt;
    }
    return headers;
}

grpc::Status validateRequest(GenerateRequest const& req, RequestMetadata const& metadata, ModelConstants const& model)
{
    using grpc::StatusCode;
    Checker check;
    auto invalid = [](std::string message) { return Checker::fail(StatusCode::INVALID_ARGUMENT, std::move(message)); };
    auto unimplemented
        = [](std::string message) { return Checker::fail(StatusCode::UNIMPLEMENTED, std::move(message)); };

    // servicer.Generate and the start of _generate.
    if (req.request_id().empty())
    {
        return invalid("request_id must be non-empty");
    }
    if (req.model().empty())
    {
        return invalid("model must be non-empty");
    }
    if (!req.lora_name().empty())
    {
        // The launcher of a C++ host runs two serve frontends, so it has no LoRA registry.
        return unimplemented(
            "LoRA is not supported: the engine was started without lora_config or with several serve frontends");
    }
    if (req.has_kv() && req.kv().has_bypass_prefix_cache() && req.kv().bypass_prefix_cache())
    {
        return unimplemented("prefix cache bypass is not supported");
    }

    // _prepare_input_from_request.
    switch (req.input_case())
    {
    case GenerateRequest::kPrompt:
        check.unsupported(std::string("text prompts are not supported by ") + kHostName + "; send token_ids");
        break;
    case GenerateRequest::kTokenIds: break;
    default: return invalid("exactly one of prompt or token_ids must be set");
    }
    if (req.media_size() > 0)
    {
        return unimplemented("media input is not supported by the loaded model");
    }

    // sampling_params_from_request: trtllm.* extra keys first (none is accepted by the C++ host).
    if (req.has_extra())
    {
        for (auto const& [key, value] : req.extra().fields())
        {
            if (key.rfind("trtllm.", 0) == 0)
            {
                return unimplemented("extra key '" + key + "' is not supported by this engine");
            }
        }
    }
    for (char const* rawName : kSamplingNames)
    {
        std::string const name(rawName);
        SamplingValue const v = samplingValue(req, name);
        if (!v.set)
        {
            continue;
        }
        if (isFloatSamplingField(name) && !std::isfinite(v.value))
        {
            return invalid("sampling." + name + " must be finite, got " + v.repr);
        }
        auto it = model.sampling.find(name);
        static AcceptedValues const kAcceptsNothing = []
        {
            AcceptedValues a;
            a.form = AcceptedValues::Form::kNone;
            return a;
        }();
        AcceptedValues const& accepted = it == model.sampling.end() ? kAcceptsNothing : it->second;
        if (!accepted.accepts(v.value))
        {
            return unimplemented("sampling." + name + "=" + v.repr + " is not supported by this engine: trtllm.params."
                + name + " accepts " + accepted.describe());
        }
    }
    uint64_t numSequences = 1;
    if (req.has_sampling() && req.sampling().has_num_sequences())
    {
        numSequences = req.sampling().num_sequences();
        if (numSequences == 0)
        {
            return invalid("sampling.num_sequences must be greater than zero");
        }
        if (numSequences > model.maxNumSequences)
        {
            return invalid("sampling.num_sequences must be at most " + std::to_string(model.maxNumSequences) + ", got "
                + std::to_string(numSequences));
        }
        if (numSequences > 1)
        {
            check.unsupported(std::string("sampling.num_sequences > 1 is not supported by ") + kHostName
                + "; ModelInfo.max_num_sequences is 1");
        }
    }
    if (req.has_stopping())
    {
        auto const& stopping = req.stopping();
        if (static_cast<std::size_t>(stopping.conditions_size()) > model.maxStopConditions)
        {
            return invalid("at most " + std::to_string(model.maxStopConditions)
                + " stopping conditions are supported, got " + std::to_string(stopping.conditions_size()));
        }
        for (auto const& condition : stopping.conditions())
        {
            switch (condition.condition_case())
            {
            case openengine::v1::StopCondition::kStopText:
                if (condition.stop_text().empty())
                {
                    return invalid("stopping condition stop_text must be non-empty");
                }
                check.unsupported(std::string("stopping condition stop_text is not supported by ") + kHostName
                    + "; the front end matches stop strings");
                break;
            case openengine::v1::StopCondition::kStopTokenId: break;
            default: return invalid("each stopping condition must set exactly one condition");
            }
        }
    }
    if (req.has_response())
    {
        auto const& response = req.response();
        if (response.has_prompt_logprob_start() && response.prompt_logprob_start() != 0)
        {
            return unimplemented("response.prompt_logprob_start is not supported");
        }
        if (response.has_return_prompt_logprobs() && response.return_prompt_logprobs())
        {
            std::string const kind = candidateKind(response.prompt_candidates());
            if (!kind.empty() && kind != "top_n")
            {
                return unimplemented("prompt candidate selection '" + kind + "' is not supported; use top_n");
            }
            check.unsupported("response.return_prompt_logprobs is not supported by this engine");
        }
        if (response.has_return_output_logprobs() && response.return_output_logprobs())
        {
            std::string const kind = candidateKind(response.output_candidates());
            if (!kind.empty() && kind != "top_n")
            {
                return unimplemented("output candidate selection '" + kind + "' is not supported; use top_n");
            }
            check.unsupported("response.return_output_logprobs is not supported by this engine");
        }
    }
    google::protobuf::Value const* value = nullptr;
    if (extraKind(req, "detokenize", &value) != nullptr)
    {
        if (value->kind_case() != google::protobuf::Value::kBoolValue)
        {
            return invalid("extra.detokenize must be a boolean");
        }
        if (value->bool_value())
        {
            check.unsupported(
                std::string("extra.detokenize=true is not supported by ") + kHostName + "; it returns token ids only");
        }
    }
    if (req.has_guided())
    {
        if (!req.guided().backend().empty())
        {
            return unimplemented("per-request guided decoding backend selection is not supported");
        }
        std::string const mode = guideName(req.guided());
        if (!mode.empty())
        {
            return unimplemented("guided decoding mode '" + mode + "' is not supported by " + kHostName);
        }
    }
    // SamplingParams._validate on the values the constructor sees (protocol defaults for unset fields).
    auto const& s = req.sampling();
    bool const hasSampling = req.has_sampling();
    double const topP = hasSampling && s.has_top_p() ? s.top_p() : 1.0;
    int64_t const topK = hasSampling && s.has_top_k() ? s.top_k() : 0;
    double const temperature = hasSampling && s.has_temperature() ? s.temperature() : 1.0;
    bool const hasMinP = hasSampling && s.has_min_p();
    if (!(0 <= topP && topP <= 1))
    {
        return invalid("require 0 <= top_p <= 1, got top_p=" + pyFloatRepr(topP));
    }
    if (topK < 0)
    {
        return invalid("require top_k >= 0, got top_k=" + std::to_string(topK));
    }
    if (hasMinP && !(0 <= s.min_p() && s.min_p() <= 1))
    {
        return invalid("require 0 <= min_p <= 1, got min_p=" + pyFloatRepr(s.min_p()));
    }
    if (!(temperature >= 0))
    {
        return invalid("require temperature >= 0, got temperature=" + pyFloatRepr(temperature));
    }
    bool const greedy = topK == 1 || topP == 0.0 || (hasMinP && s.min_p() == 1.0) || temperature == 0;
    if (numSequences > 1 && greedy)
    {
        return invalid("Greedy decoding in the LLM API does not allow multiple returns. Please set to best_of=1, got "
                       "best_of="
            + std::to_string(numSequences)
            + ". Please set to best_of=1 or set an environment variable TLLM_ALLOW_N_GREEDY_DECODING=1 to allow "
              "best_of > 1 under the greedy decoding.");
    }

    // _metadata_from_context.
    std::set<std::string> openengineKeys;
    std::set<std::string> affinityKeys;
    bool targetDpRank = false;
    for (auto const& [key, mdValue] : metadata)
    {
        if (key.rfind("openengine-", 0) == 0)
        {
            if (!openengineKeys.insert(key).second)
            {
                return invalid("gRPC metadata key '" + key + "' must not be repeated");
            }
            if (key == "openengine-routing-key")
            {
                return unimplemented("openengine-routing-key is not supported");
            }
            if (key == "openengine-priority")
            {
                return unimplemented("gRPC metadata key '" + key
                    + "' is not supported: the scheduler does not order requests by priority");
            }
            if (key == "openengine-target-dp-rank")
            {
                if (!isAsciiDecimal(mdValue))
                {
                    return invalid(
                        "openengine-target-dp-rank must be a non-negative decimal integer, got '" + mdValue + "'");
                }
                targetDpRank = true;
                check.unsupported(std::string("openengine-target-dp-rank is not supported by ") + kHostName);
                continue;
            }
            return unimplemented("gRPC metadata key '" + key + "' is not supported");
        }
        if (key == "x-trtllm-subagent-affinity-id" || key == "x-trtllm-subagent-affinity-auth")
        {
            if (!affinityKeys.insert(key).second)
            {
                return invalid("gRPC metadata key '" + key + "' must not be repeated");
            }
        }
    }

    // conversation_params_from_request, disaggregated_params_from_request.
    if (extraKind(req, "conversation_id", &value) != nullptr)
    {
        if (value->kind_case() != google::protobuf::Value::kStringValue)
        {
            return invalid("extra.conversation_id must be a string");
        }
        check.unsupported(std::string("extra.conversation_id is not supported by ") + kHostName);
    }
    if (req.has_kv() && req.kv().has_session())
    {
        check.unsupported(std::string("kv.session (disaggregated serving) is not supported by ") + kHostName);
    }
    else if (extraKind(req, "request_type", &value) != nullptr
        && value->kind_case() != google::protobuf::Value::kNullValue)
    {
        bool const isString = value->kind_case() == google::protobuf::Value::kStringValue;
        if (isString && value->string_value() == "generation_only")
        {
            return invalid(
                "a generation_only request must carry its context handoff in kv.session; extra.request_type alone "
                "cannot address one");
        }
        if (!isString || (value->string_value() != "context_only" && value->string_value() != "context_and_generation"))
        {
            return invalid("extra.request_type must be one of ['context_and_generation', 'context_only']");
        }
        check.unsupported(std::string("extra.request_type is not supported by ") + kHostName);
    }
    if (!affinityKeys.empty())
    {
        return invalid("Subagent affinity requires a configured key and signed parent ID");
    }
    if (targetDpRank && numSequences > 1)
    {
        return invalid("openengine-target-dp-rank does not support multiple output sequences");
    }

    // LLM.generate_async: _check_arguments, GenerationExecutor.generate_async, GenerationRequest.__init__ and the
    // pickling in submit. A text prompt has no token ids here.
    if (req.input_case() == GenerateRequest::kTokenIds)
    {
        auto const& ids = req.token_ids().ids();
        if (!model.enableChunkedPrefill && model.maxNumTokens && *model.maxNumTokens != 0)
        {
            double const perRank = static_cast<double>(ids.size()) / static_cast<double>(model.cpSize);
            if (perRank > static_cast<double>(*model.maxNumTokens))
            {
                return Checker::fail(StatusCode::INTERNAL,
                    "The prompt length (" + pyFloatRepr(perRank) + ") should not exceed max_num_tokens ("
                        + std::to_string(*model.maxNumTokens) + ")");
            }
        }
        if (ids.empty())
        {
            return Checker::fail(StatusCode::INTERNAL, "list index out of range");
        }
    }
    if (req.has_kv() && req.kv().has_cache_salt() && req.kv().cache_salt().size() > model.maxCacheSaltUtf8Bytes)
    {
        return invalid("cache_salt UTF-8 byte length (" + std::to_string(req.kv().cache_salt().size())
            + ") exceeds the maximum supported length (" + std::to_string(model.maxCacheSaltUtf8Bytes) + ").");
    }
    if (req.input_case() == GenerateRequest::kTokenIds)
    {
        for (uint32_t const id : req.token_ids().ids())
        {
            if (id > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))
            {
                return Checker::fail(
                    StatusCode::INTERNAL, "Python integer " + std::to_string(id) + " out of bounds for int32");
            }
        }
    }
    return check.finish();
}

} // namespace tensorrt_llm::oehost
