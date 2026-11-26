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

#include "tensorrt_llm/openengine_host/requestBuilder.h"

#include "tensorrt_llm/openengine_host/pickle/decoder.h"
#include "tensorrt_llm/openengine_host/pickle/encoder.h"
#include "tensorrt_llm/openengine_host/requestBuilderImpl.h"

#include <google/protobuf/util/json_util.h>
#include <nlohmann/json.hpp>
#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace tensorrt_llm::oehost
{
namespace
{

using nlohmann::json;
using openengine::v1::GenerateRequest;

constexpr char const* kSchema = "trtllm-openengine-cpp-host-template/1";

//! SamplingParams fields that RequestBuilder reads or writes; each must be in fields.json sampling_params.fields.
constexpr std::array<char const*, 16> kPatchedSamplingFields = {"end_id", "temperature", "top_p", "top_k", "min_p",
    "frequency_penalty", "presence_penalty", "repetition_penalty", "seed", "max_tokens", "min_tokens", "stop_token_ids",
    "ignore_eos", "include_stop_str_in_output", "detokenize", "_request_provided_fields"};

//! GenerationRequest state keys that RequestBuilder writes.
constexpr std::array<char const*, 5> kPatchedStateKeys
    = {"_prompt_token_ids", "sampling_params", "id", "trace_headers", "cache_salt"};

[[noreturn]] void fail(std::string const& message)
{
    throw std::runtime_error("request template: " + message);
}

std::string readFile(std::filesystem::path const& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        fail("cannot read " + path.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string sha256Hex(std::string const& data)
{
    std::array<unsigned char, SHA256_DIGEST_LENGTH> digest{};
    SHA256(reinterpret_cast<unsigned char const*>(data.data()), data.size(), digest.data());
    std::string hex;
    hex.reserve(2 * digest.size());
    for (unsigned char b : digest)
    {
        std::array<char, 3> buf{};
        std::snprintf(buf.data(), buf.size(), "%02x", b);
        hex += buf.data();
    }
    return hex;
}

json const& member(json const& j, char const* key, char const* where)
{
    if (!j.is_object() || !j.contains(key))
    {
        fail(std::string(where) + "." + key + " is missing");
    }
    return j.at(key);
}

PyNumber pyNumber(json const& j, char const* where)
{
    if (!j.is_number())
    {
        fail(std::string(where) + " is not a number");
    }
    PyNumber n;
    n.value = j.get<double>();
    n.isInt = j.is_number_integer();
    if (n.isInt)
    {
        n.intValue = j.get<int64_t>();
    }
    return n;
}

AcceptedValues acceptedValues(json const& j, std::string const& name)
{
    AcceptedValues a;
    std::string const where = "model.sampling_acceptance.trtllm.params." + name;
    std::string const form = member(j, "accept", where.c_str()).get<std::string>();
    if (form == "any")
    {
        a.form = AcceptedValues::Form::kAny;
    }
    else if (form == "none")
    {
        a.form = AcceptedValues::Form::kNone;
    }
    else if (form == "values")
    {
        a.form = AcceptedValues::Form::kValues;
        for (auto const& v : member(j, "values", where.c_str()))
        {
            a.values.push_back(pyNumber(v, where.c_str()));
        }
    }
    else if (form == "range")
    {
        a.form = AcceptedValues::Form::kRange;
        if (j.contains("min") && !j.at("min").is_null())
        {
            a.min = pyNumber(j.at("min"), where.c_str());
        }
        if (j.contains("max") && !j.at("max").is_null())
        {
            a.max = pyNumber(j.at("max"), where.c_str());
        }
        a.minExclusive = j.value("min_exclusive", false);
        a.maxExclusive = j.value("max_exclusive", false);
    }
    else
    {
        fail(where + ".accept is '" + form + "'");
    }
    return a;
}

ModelConstants modelConstants(json const& m)
{
    ModelConstants c;
    c.endId = member(m, "end_id", "model").get<int64_t>();
    for (auto const& id : member(m, "generation_config_eos_token_ids", "model"))
    {
        c.generationConfigEosTokenIds.push_back(id.get<int64_t>());
    }
    for (auto const& f : member(m, "recorded_request_fields", "model"))
    {
        c.recordedRequestFields.insert(f.get<std::string>());
    }
    json const& params
        = member(member(m, "sampling_acceptance", "model"), "trtllm.params", "model.sampling_acceptance");
    for (auto const& [name, value] : params.items())
    {
        c.sampling.emplace(name, acceptedValues(value, name));
    }
    c.maxNumSequences = member(m, "max_num_sequences", "model").get<uint64_t>();
    c.maxStopConditions = member(m, "max_stop_conditions", "model").get<std::size_t>();
    c.maxCacheSaltUtf8Bytes = member(m, "max_cache_salt_utf8_bytes", "model").get<std::size_t>();
    json const& maxNumTokens = member(m, "max_num_tokens", "model");
    if (!maxNumTokens.is_null())
    {
        c.maxNumTokens = maxNumTokens.get<int64_t>();
    }
    json const& chunked = member(m, "enable_chunked_prefill", "model");
    c.enableChunkedPrefill = !chunked.is_null() && chunked.get<bool>();
    json const& cp = member(m, "cp_size", "model");
    c.cpSize = cp.is_null() ? 1 : cp.get<int64_t>();
    if (c.cpSize < 1)
    {
        fail("model.cp_size must be >= 1");
    }
    if (member(m, "return_perf_metrics", "model").get<bool>())
    {
        // GenerationRequest.arrival_time would need the engine's steady clock and every response would be wrapped.
        fail("model.return_perf_metrics is true; trtllm-openengine-host requires it off");
    }
    return c;
}

bool isGlobal(pkl::Node const* node, std::string const& module, std::string const& name)
{
    if (node == nullptr || !node->is<pkl::Global>())
    {
        return false;
    }
    auto const& g = node->as<pkl::Global>();
    return g.module == module && g.name == name;
}

std::string int32LittleEndian(google::protobuf::RepeatedField<uint32_t> const& ids)
{
    std::string bytes(ids.size() * 4, '\0');
    for (int i = 0; i < ids.size(); ++i)
    {
        uint32_t const v = ids.Get(i);
        bytes[4 * i] = static_cast<char>(v & 0xFF);
        bytes[4 * i + 1] = static_cast<char>((v >> 8) & 0xFF);
        bytes[4 * i + 2] = static_cast<char>((v >> 16) & 0xFF);
        bytes[4 * i + 3] = static_cast<char>((v >> 24) & 0xFF);
    }
    return bytes;
}

} // namespace

std::unique_ptr<RequestBuilderImpl> RequestBuilderImpl::load(std::string const& templateDir)
{
    namespace fs = std::filesystem;
    auto impl = std::make_unique<RequestBuilderImpl>();
    fs::path const dir(templateDir);
    json fields;
    try
    {
        fields = json::parse(readFile(dir / "fields.json"));
    }
    catch (json::exception const& e)
    {
        fail(std::string("fields.json does not parse: ") + e.what());
    }
    try
    {
        if (member(fields, "schema", "fields").get<std::string>() != kSchema)
        {
            fail("fields.json schema is not " + std::string(kSchema));
        }
        std::string const templateFile
            = member(member(fields, "files", "fields"), "request_template", "files").get<std::string>();
        if (templateFile.find('/') != std::string::npos)
        {
            fail("files.request_template must be a file name");
        }
        std::string const payload = readFile(dir / templateFile);
        std::string const expectedSha
            = member(member(fields, "sha256", "fields"), templateFile.c_str(), "sha256").get<std::string>();
        if (sha256Hex(payload) != expectedSha)
        {
            fail(templateFile + " does not match its sha256 in fields.json");
        }
        int const protocol = member(fields, "pickle_protocol", "fields").get<int>();
        if (protocol != 4 || payload.size() < 2 || static_cast<unsigned char>(payload[0]) != 0x80 || payload[1] != 4)
        {
            fail("the template is not a protocol 4 pickle");
        }

        json const& request = member(fields, "request", "fields");
        std::string const cls = member(request, "class", "request").get<std::string>();
        auto const dot = cls.rfind('.');
        if (dot == std::string::npos || cls.substr(dot + 1) != "GenerationRequest")
        {
            fail("request.class is " + cls);
        }
        impl->mRequestModule = cls.substr(0, dot);
        json const& clientId = member(request, "client_id", "request");
        impl->mFrontendId = member(clientId, "frontend_id", "request.client_id").get<uint64_t>();
        impl->mShift = member(clientId, "shift", "request.client_id").get<uint64_t>();
        impl->mCounterMask = member(clientId, "counter_mask", "request.client_id").get<uint64_t>();
        if (impl->mShift == 0 || impl->mShift >= 64 || impl->mCounterMask != (uint64_t{1} << impl->mShift) - 1)
        {
            fail("request.client_id shift / counter_mask are inconsistent");
        }
        json const& tokens = member(request, "prompt_token_ids", "request");
        if (member(tokens, "dtype", "request.prompt_token_ids").get<std::string>() != "int32"
            || member(tokens, "byteorder", "request.prompt_token_ids").get<std::string>() != "little"
            || std::endian::native != std::endian::little)
        {
            fail("prompt token ids must be little-endian int32 on a little-endian host");
        }

        json const& sampling = member(fields, "sampling_params", "fields");
        for (auto const& f : member(sampling, "fields", "sampling_params"))
        {
            impl->mSamplingIndex.emplace(member(f, "name", "sampling_params.fields[]").get<std::string>(),
                member(f, "index", "sampling_params.fields[]").get<std::size_t>());
        }
        json const& reduce = member(sampling, "reduce", "sampling_params");
        std::size_t index = 0;
        for (auto const& key : member(request, "state_keys", "request"))
        {
            impl->mStateIndex.emplace(key.get<std::string>(), index++);
        }
        impl->mModel = modelConstants(member(fields, "model", "fields"));

        std::string const templateJson = member(fields, "template_request", "fields").dump();
        google::protobuf::json::ParseOptions options;
        if (!google::protobuf::json::JsonStringToMessage(templateJson, &impl->mTemplateRequest, options).ok())
        {
            fail("template_request is not an openengine.v1.GenerateRequest");
        }

        impl->mTemplate = pkl::Decoder().decode(payload);
        impl->mRoot = impl->mTemplate.getRoot();
        if (impl->mRoot == nullptr || !impl->mRoot->is<pkl::Object>()
            || impl->mRoot->as<pkl::Object>().op != pkl::ObjectOp::kNewObj
            || !isGlobal(impl->mRoot->as<pkl::Object>().callable, impl->mRequestModule, "GenerationRequest"))
        {
            fail("the template root is not NEWOBJ(" + cls + ")");
        }
        impl->mState = impl->mRoot->as<pkl::Object>().state;
        if (impl->mState == nullptr || !impl->mState->is<pkl::Dict>())
        {
            fail("the template has no state dict");
        }
        auto const& items = impl->mState->as<pkl::Dict>().items;
        if (items.size() != impl->mStateIndex.size())
        {
            fail("the template state keys differ from request.state_keys");
        }
        for (auto const& [key, i] : impl->mStateIndex)
        {
            if (!items[i].first->is<pkl::Str>() || items[i].first->as<pkl::Str>().utf8 != key)
            {
                fail("the template state keys differ from request.state_keys at '" + key + "'");
            }
        }
        for (char const* key : kPatchedStateKeys)
        {
            if (impl->mStateIndex.count(key) == 0)
            {
                fail(std::string("the template state has no '") + key + "'");
            }
        }
        if (auto it = impl->mStateIndex.find("arrival_time");
            it != impl->mStateIndex.end() && !items[it->second].second->is<pkl::None>())
        {
            fail("the template arrival_time is set");
        }
        pkl::Node* tokensNode = items[impl->mStateIndex.at("_prompt_token_ids")].second;
        std::string const tag = member(tokens, "tag", "request.prompt_token_ids").get<std::string>();
        if (!tokensNode->is<pkl::Tuple>() || tokensNode->as<pkl::Tuple>().items.size() != 2
            || !tokensNode->as<pkl::Tuple>().items[0]->is<pkl::Str>()
            || tokensNode->as<pkl::Tuple>().items[0]->as<pkl::Str>().utf8 != tag
            || !tokensNode->as<pkl::Tuple>().items[1]->is<pkl::Bytes>())
        {
            fail("the template _prompt_token_ids is not (tag, bytes)");
        }
        impl->mPromptTag = tokensNode->as<pkl::Tuple>().items[0];
        impl->mSamplingObject = items[impl->mStateIndex.at("sampling_params")].second;
        if (!impl->mSamplingObject->is<pkl::Object>()
            || impl->mSamplingObject->as<pkl::Object>().op != pkl::ObjectOp::kReduce
            || !isGlobal(impl->mSamplingObject->as<pkl::Object>().callable, reduce.at(0).get<std::string>(),
                reduce.at(1).get<std::string>()))
        {
            fail("the template sampling_params is not REDUCE(" + reduce.dump() + ")");
        }
        pkl::Node* args = impl->mSamplingObject->as<pkl::Object>().args;
        if (args == nullptr || args->as<pkl::Tuple>().items.size() != 1
            || !args->as<pkl::Tuple>().items[0]->is<pkl::Tuple>())
        {
            fail("the template sampling_params arguments are not (tuple,)");
        }
        impl->mSamplingTuple = args->as<pkl::Tuple>().items[0];
        if (impl->mSamplingTuple->as<pkl::Tuple>().items.size() != impl->mSamplingIndex.size())
        {
            fail("the template sampling_params tuple length differs from sampling_params.fields");
        }
        for (char const* name : kPatchedSamplingFields)
        {
            auto it = impl->mSamplingIndex.find(name);
            if (it == impl->mSamplingIndex.end() || it->second >= impl->mSamplingIndex.size())
            {
                fail(std::string("sampling_params.fields has no valid '") + name + "'");
            }
        }
        pkl::Node const* endId = impl->mSamplingTuple->as<pkl::Tuple>().items[impl->mSamplingIndex.at("end_id")];
        if (!endId->is<pkl::Int>() || endId->as<pkl::Int>().toInt64() != impl->mModel.endId)
        {
            fail("the template end_id is not model.end_id");
        }
        auto const id = items[impl->mStateIndex.at("id")].second->as<pkl::Int>().toUint64();
        if (!id || (*id >> impl->mShift) != impl->mFrontendId)
        {
            fail("the template id is not in the C++ host's client id namespace");
        }
        impl->mTemplateClientId = *id;
    }
    catch (json::exception const& e)
    {
        fail(std::string("fields.json: ") + e.what());
    }
    catch (pkl::PickleError const& e)
    {
        fail(std::string("request template pickle: ") + e.what());
    }
    impl->checkTemplate();
    return impl;
}

void RequestBuilderImpl::checkTemplate()
{
    // The template is what the Python host built for template_request, so building that request must reproduce it.
    grpc::Status const status = validateRequest(mTemplateRequest, {}, mModel);
    if (!status.ok())
    {
        fail("the template request does not validate: " + status.error_message());
    }
    pkl::Document doc;
    pkl::Node const* rebuilt = buildTree(doc, mTemplateRequest, mTemplateClientId, {});
    if (!pkl::deepEqual(rebuilt, mRoot))
    {
        fail("building template_request does not reproduce request_template.pkl");
    }
}

uint64_t RequestBuilderImpl::clientIdFor(uint64_t counter) const
{
    return (mFrontendId << mShift) | (counter & mCounterMask);
}

pkl::Node* RequestBuilderImpl::buildTree(
    pkl::Document& out, GenerateRequest const& req, uint64_t clientId, RequestMetadata const& metadata) const
{
    std::vector<pkl::Node*> sp = mSamplingTuple->as<pkl::Tuple>().items;
    auto setField = [&](char const* name, pkl::Node* value) { sp[mSamplingIndex.at(name)] = value; };
    auto const& s = req.sampling();
    bool const hasSampling = req.has_sampling();
    if (hasSampling)
    {
        if (s.has_temperature())
            setField("temperature", out.makeFloat(s.temperature()));
        if (s.has_top_p())
            setField("top_p", out.makeFloat(s.top_p()));
        if (s.has_top_k())
            setField("top_k", out.makeInt(static_cast<int64_t>(s.top_k())));
        if (s.has_min_p())
            setField("min_p", out.makeFloat(s.min_p()));
        if (s.has_frequency_penalty())
            setField("frequency_penalty", out.makeFloat(s.frequency_penalty()));
        if (s.has_presence_penalty())
            setField("presence_penalty", out.makeFloat(s.presence_penalty()));
        if (s.has_repetition_penalty())
            setField("repetition_penalty", out.makeFloat(s.repetition_penalty()));
        if (s.has_seed())
            setField("seed", out.makeInt(pkl::Int::fromUint64(s.seed())));
    }
    std::vector<pkl::Node*> provided;
    for (auto const& name : requestProvidedFields(req, mModel.recordedRequestFields))
    {
        provided.push_back(out.makeStr(name));
    }
    setField("_request_provided_fields", out.make(pkl::FrozenSet{std::move(provided)}));

    auto const& stopping = req.stopping();
    bool const hasStopping = req.has_stopping();
    setField("max_tokens",
        hasStopping && stopping.has_max_tokens() ? out.makeInt(static_cast<int64_t>(stopping.max_tokens()))
                                                 : out.makeNone());
    if (hasStopping && stopping.has_min_tokens())
        setField("min_tokens", out.makeInt(static_cast<int64_t>(stopping.min_tokens())));
    std::vector<int64_t> stopIds;
    for (auto const& condition : stopping.conditions())
    {
        if (condition.condition_case() == openengine::v1::StopCondition::kStopTokenId)
        {
            stopIds.push_back(condition.stop_token_id());
        }
    }
    auto const merged = mergeStopTokenIds(stopIds, mModel.generationConfigEosTokenIds, mModel.endId);
    if (merged)
    {
        std::vector<pkl::Node*> ids;
        ids.reserve(merged->size());
        for (int64_t id : *merged)
        {
            ids.push_back(out.makeInt(id));
        }
        setField("stop_token_ids", out.makeList(std::move(ids)));
    }
    else
    {
        setField("stop_token_ids", out.makeNone());
    }
    if (hasStopping && stopping.has_ignore_eos())
        setField("ignore_eos", out.makeBool(stopping.ignore_eos()));
    if (hasStopping && stopping.has_include_stop_in_output())
        setField("include_stop_str_in_output", out.makeBool(stopping.include_stop_in_output()));
    bool detokenize = false;
    if (req.has_extra())
    {
        auto it = req.extra().fields().find("detokenize");
        if (it != req.extra().fields().end() && it->second.kind_case() == google::protobuf::Value::kBoolValue)
        {
            detokenize = it->second.bool_value();
        }
    }
    setField("detokenize", out.makeBool(detokenize));

    pkl::Object samplingObject = mSamplingObject->as<pkl::Object>();
    samplingObject.args = out.makeTuple({out.makeTuple(std::move(sp))});

    std::vector<std::pair<pkl::Node*, pkl::Node*>> state = mState->as<pkl::Dict>().items;
    auto setState = [&](char const* key, pkl::Node* value) { state[mStateIndex.at(key)].second = value; };
    setState("sampling_params", out.make(std::move(samplingObject)));
    setState("_prompt_token_ids", out.makeTuple({mPromptTag, out.makeBytes(int32LittleEndian(req.token_ids().ids()))}));
    setState("id", out.makeInt(pkl::Int::fromUint64(clientId)));
    if (auto headers = traceHeaders(metadata))
    {
        std::vector<std::pair<pkl::Node*, pkl::Node*>> dict;
        for (auto& [key, value] : *headers)
        {
            dict.emplace_back(out.makeStr(key), out.makeStr(value));
        }
        setState("trace_headers", out.makeDict(std::move(dict)));
    }
    else
    {
        setState("trace_headers", out.makeNone());
    }
    setState(
        "cache_salt", req.has_kv() && req.kv().has_cache_salt() ? out.makeStr(req.kv().cache_salt()) : out.makeNone());

    pkl::Object root = mRoot->as<pkl::Object>();
    root.state = out.makeDict(std::move(state));
    pkl::Node* rootNode = out.make(std::move(root));
    out.setRoot(rootNode);
    return rootNode;
}

DerivedParams RequestBuilderImpl::derivedFrom(pkl::Node const* root) const
{
    auto const& items = root->as<pkl::Object>()
                            .state->as<pkl::Dict>()
                            .items[mStateIndex.at("sampling_params")]
                            .second->as<pkl::Object>()
                            .args->as<pkl::Tuple>()
                            .items[0]
                            ->as<pkl::Tuple>()
                            .items;
    auto field = [&](char const* name) { return items[mSamplingIndex.at(name)]; };
    auto boolOf = [&](char const* name) { return field(name)->is<bool>() && field(name)->as<bool>(); };
    DerivedParams d;
    d.endId = field("end_id")->as<pkl::Int>().toInt64().value_or(-1);
    if (field("stop_token_ids")->is<pkl::List>())
    {
        for (pkl::Node const* id : field("stop_token_ids")->as<pkl::List>().items)
        {
            d.stopTokenIds.push_back(id->as<pkl::Int>().toInt64().value_or(-1));
        }
    }
    d.includeStopStrInOutput = boolOf("include_stop_str_in_output");
    d.ignoreEos = boolOf("ignore_eos");
    if (field("max_tokens")->is<pkl::Int>())
    {
        d.maxTokens = static_cast<uint32_t>(field("max_tokens")->as<pkl::Int>().toUint64().value_or(0));
    }
    auto const& tokens = root->as<pkl::Object>().state->as<pkl::Dict>().items[mStateIndex.at("_prompt_token_ids")];
    d.promptTokens = static_cast<uint32_t>(tokens.second->as<pkl::Tuple>().items[1]->as<pkl::Bytes>().data.size() / 4);
    return d;
}

BuildResult RequestBuilderImpl::build(
    GenerateRequest const& req, uint64_t clientId, RequestMetadata const& metadata) const
{
    BuildResult result;
    result.status = validateRequest(req, metadata, mModel);
    if (!result.status.ok())
    {
        return result;
    }
    try
    {
        pkl::Document doc;
        pkl::Node const* root = buildTree(doc, req, clientId, metadata);
        result.frame = pkl::encode(root);
        result.derived = derivedFrom(root);
    }
    catch (pkl::PickleError const& e)
    {
        result.status = grpc::Status(grpc::StatusCode::INTERNAL, std::string("cannot encode the request: ") + e.what());
        result.frame.clear();
    }
    return result;
}

BuildResult RequestBuilderImpl::buildCancel(uint64_t clientId) const
{
    // CancellingRequest(id) pickles as copyreg.__newobj__ (NEWOBJ with no arguments) plus BUILD({"id": id}).
    pkl::Document doc;
    pkl::Node* state = doc.makeDict({{doc.makeStr("id"), doc.makeInt(pkl::Int::fromUint64(clientId))}});
    pkl::Node* obj = doc.makeNewObj(doc.makeGlobal(mRequestModule, "CancellingRequest"), doc.makeTuple({}));
    obj->as<pkl::Object>().state = state;
    doc.setRoot(obj);
    BuildResult result;
    result.frame = pkl::encode(obj);
    return result;
}

RequestBuilder::RequestBuilder(std::unique_ptr<RequestBuilderImpl> impl)
    : mImpl(std::move(impl))
{
}

RequestBuilder::~RequestBuilder() = default;

std::unique_ptr<RequestBuilder> RequestBuilder::load(std::string const& templateDir)
{
    return std::unique_ptr<RequestBuilder>(new RequestBuilder(RequestBuilderImpl::load(templateDir)));
}

BuildResult RequestBuilder::build(openengine::v1::GenerateRequest const& req, uint64_t clientId) const
{
    return mImpl->build(req, clientId, {});
}

BuildResult RequestBuilder::build(
    openengine::v1::GenerateRequest const& req, uint64_t clientId, RequestMetadata const& metadata) const
{
    return mImpl->build(req, clientId, metadata);
}

uint64_t RequestBuilder::clientIdFor(uint64_t counter) const
{
    return mImpl->clientIdFor(counter);
}

BuildResult RequestBuilder::buildCancel(uint64_t clientId) const
{
    return mImpl->buildCancel(clientId);
}

} // namespace tensorrt_llm::oehost
