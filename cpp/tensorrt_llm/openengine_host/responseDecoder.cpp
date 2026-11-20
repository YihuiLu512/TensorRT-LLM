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

#include "tensorrt_llm/openengine_host/responseDecoder.h"

#include "tensorrt_llm/openengine_host/segTime.h"

#include <nlohmann/json.hpp>

#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <variant>

namespace tensorrt_llm::oehost
{

namespace
{

constexpr char const* kLlmRequestModule = "tensorrt_llm._torch.pyexecutor.llm_request";
constexpr char const* kResultModule = "tensorrt_llm.executor.result";
constexpr char const* kUtilsModule = "tensorrt_llm.executor.utils";

//! Why an element could not be read; carries the client id when it was already known.
struct ElementError
{
    std::string reason;
};

bool isGlobal(pkl::Node const* node, std::string_view module, std::string_view name)
{
    if (node == nullptr || !node->is<pkl::Global>())
    {
        return false;
    }
    auto const& g = node->as<pkl::Global>();
    return g.module == module && g.name == name;
}

std::string globalName(pkl::Node const* node)
{
    if (node == nullptr || !node->is<pkl::Global>())
    {
        return "<not a global>";
    }
    auto const& g = node->as<pkl::Global>();
    return g.module + "." + g.name;
}

//! The class of an Object node, nullptr for anything else.
pkl::Node const* classOf(pkl::Node const* node)
{
    return node != nullptr && node->is<pkl::Object>() ? node->as<pkl::Object>().callable : nullptr;
}

//! First Global anywhere below root that is not on the allowlist, or an empty string.
std::string findForeignGlobal(pkl::Node const* root, ResponseAllowlist const& allowlist)
{
    std::unordered_set<pkl::Node const*> seen;
    std::vector<pkl::Node const*> stack{root};
    std::string found;
    auto push = [&stack](pkl::Node const* n)
    {
        if (n != nullptr)
        {
            stack.push_back(n);
        }
    };
    while (!stack.empty())
    {
        auto const* n = stack.back();
        stack.pop_back();
        if (!seen.insert(n).second)
        {
            continue;
        }
        std::visit(
            [&](auto const& v)
            {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, pkl::Global>)
                {
                    if (found.empty() && !allowlist.contains(v.module, v.name))
                    {
                        found = v.module + "." + v.name;
                    }
                }
                else if constexpr (std::is_same_v<T, pkl::Tuple> || std::is_same_v<T, pkl::List>
                    || std::is_same_v<T, pkl::Set> || std::is_same_v<T, pkl::FrozenSet>)
                {
                    for (auto const* c : v.items)
                    {
                        push(c);
                    }
                }
                else if constexpr (std::is_same_v<T, pkl::Dict>)
                {
                    for (auto const& [k, val] : v.items)
                    {
                        push(k);
                        push(val);
                    }
                }
                else if constexpr (std::is_same_v<T, pkl::Object>)
                {
                    push(v.callable);
                    push(v.args);
                    push(v.kwargs);
                    push(v.state);
                    for (auto const* c : v.appended)
                    {
                        push(c);
                    }
                    for (auto const& [k, val] : v.setItems)
                    {
                        push(k);
                        push(val);
                    }
                }
            },
            n->value);
        if (!found.empty())
        {
            return found;
        }
    }
    return {};
}

std::uint64_t requireClientId(pkl::Node const* node, char const* what)
{
    if (node == nullptr || !node->is<pkl::Int>())
    {
        throw ElementError{std::string(what) + " client_id is not an int"};
    }
    auto const id = node->as<pkl::Int>().toUint64();
    if (!id)
    {
        throw ElementError{std::string(what) + " client_id is out of range"};
    }
    return *id;
}

std::int64_t optionalInt64(pkl::Node const* node)
{
    if (node != nullptr && node->is<pkl::Int>())
    {
        return node->as<pkl::Int>().toInt64().value_or(0);
    }
    return 0;
}

pkl::Node const* requireStateDict(pkl::Node const* object, char const* what)
{
    auto const* state = object->as<pkl::Object>().state;
    if (state == nullptr || !state->is<pkl::Dict>())
    {
        throw ElementError{std::string(what) + " has no state dict"};
    }
    return state;
}

//! str(error) of an ErrorResponse / LlmResponse error_msg: a str, or a RequestError whose args[0] is the text.
void readErrorMessage(pkl::Node const* error, ResponseItem& item)
{
    item.kind = ResponseItem::Kind::kError;
    if (error->is<pkl::Str>())
    {
        item.errorMessage = error->as<pkl::Str>().utf8;
        return;
    }
    if (isGlobal(classOf(error), kUtilsModule, "RequestError"))
    {
        auto const& args = error->as<pkl::Object>().args->as<pkl::Tuple>().items;
        if (args.size() == 1 && args[0]->is<pkl::Str>())
        {
            item.errorMessage = args[0]->as<pkl::Str>().utf8;
            return;
        }
        if (args.empty())
        {
            item.errorMessage.clear(); // str(RequestError()) == ""
            return;
        }
    }
    // Any other type makes the Python host shut the whole executor down (_handle_background_error).
    item.fatalInPython = true;
    item.errorMessage = "engine reported an error of an unsupported type (" + globalName(classOf(error)) + ")";
}

} // namespace

ResponseAllowlist ResponseAllowlist::defaults()
{
    ResponseAllowlist a;
    for (char const* name : {"LlmResponse", "LlmResult", "PyResult", "PyResult.Diff"})
    {
        a.add(kLlmRequestModule, name);
    }
    a.add(kResultModule, "ResponseWrapper");
    a.add(kUtilsModule, "ErrorResponse");
    a.add(kUtilsModule, "RequestError");
    return a;
}

ResponseAllowlist ResponseAllowlist::fromTemplateFields(std::string_view fieldsJson)
{
    auto const root = nlohmann::json::parse(fieldsJson);
    if (!root.contains("response") || !root.at("response").contains("globals"))
    {
        throw std::runtime_error("template fields.json has no response.globals");
    }
    ResponseAllowlist a;
    for (auto const& entry : root.at("response").at("globals"))
    {
        if (!entry.is_array() || entry.size() != 2)
        {
            throw std::runtime_error("template fields.json: response.globals entries must be [module, name]");
        }
        a.add(entry.at(0).get<std::string>(), entry.at(1).get<std::string>());
    }
    return a;
}

void ResponseAllowlist::add(std::string module, std::string name)
{
    mGlobals.emplace(std::move(module), std::move(name));
}

bool ResponseAllowlist::contains(std::string_view module, std::string_view name) const
{
    return mGlobals.find(std::pair<std::string, std::string>(module, name)) != mGlobals.end();
}

std::size_t ResponseAllowlist::size() const noexcept
{
    return mGlobals.size();
}

ResponseDecoder::ResponseDecoder(ResponseAllowlist allowlist, ResultBytesDecoder decodeResult)
    : mAllowlist(std::move(allowlist))
    , mDecodeResult(decodeResult ? std::move(decodeResult) : ResultBytesDecoder(&decodeResultBytes))
{
}

ResponseAllowlist const& ResponseDecoder::getAllowlist() const noexcept
{
    return mAllowlist;
}

DecodedBatch ResponseDecoder::decode(pkl::Node const* root) const
{
    return decodeElements(root, true);
}

DecodedBatch ResponseDecoder::decode(pkl::Document const& doc) const
{
    bool allAllowed = true;
    for (auto const* g : doc.getGlobals())
    {
        auto const& v = g->as<pkl::Global>();
        if (!mAllowlist.contains(v.module, v.name))
        {
            allAllowed = false;
            break;
        }
    }
    return decodeElements(doc.getRoot(), !allAllowed);
}

DecodedBatch ResponseDecoder::decodeElements(pkl::Node const* root, bool scanElements) const
{
    SegScope decodeScope(Seg::kDecode);
    DecodedBatch batch;
    if (root == nullptr || !root->is<pkl::List>())
    {
        batch.unroutable.emplace_back("frame is not a list");
        return batch;
    }
    auto const& elements = root->as<pkl::List>().items;
    batch.items.reserve(elements.size());
    for (auto const* element : elements)
    {
        ResponseItem item;
        bool haveClientId = false;
        try
        {
            pkl::Node const* response = element;
            auto const* cls = classOf(response);
            if (isGlobal(cls, kResultModule, "ResponseWrapper"))
            {
                // __getstate__ -> (response, logprobs, request_perf_metrics)
                auto const* state = response->as<pkl::Object>().state;
                if (state == nullptr || !state->is<pkl::Tuple>() || state->as<pkl::Tuple>().items.size() != 3)
                {
                    throw ElementError{"ResponseWrapper state is not a 3-tuple"};
                }
                response = state->as<pkl::Tuple>().items[0];
                cls = classOf(response);
                item.wrapped = true;
            }
            if (isGlobal(cls, kUtilsModule, "ErrorResponse"))
            {
                // NamedTuple (client_id, error_msg, request_id) as NEWOBJ arguments.
                auto const& args = response->as<pkl::Object>().args->as<pkl::Tuple>().items;
                if (args.size() != 3)
                {
                    throw ElementError{"ErrorResponse does not have 3 fields"};
                }
                item.clientId = requireClientId(args[0], "ErrorResponse");
                haveClientId = true;
                item.engineRequestId = optionalInt64(args[2]);
                readErrorMessage(args[1], item);
            }
            else if (isGlobal(cls, kLlmRequestModule, "LlmResponse"))
            {
                auto const* state = requireStateDict(response, "LlmResponse");
                item.clientId = requireClientId(pkl::dictGet(state, "client_id"), "LlmResponse");
                haveClientId = true;
                item.engineRequestId = optionalInt64(pkl::dictGet(state, "request_id"));
                auto const* error = pkl::dictGet(state, "error_msg");
                if (error != nullptr && !error->is<pkl::None>())
                {
                    readErrorMessage(error, item);
                }
                else
                {
                    auto const* result = pkl::dictGet(state, "result");
                    if (!isGlobal(classOf(result), kLlmRequestModule, "LlmResult"))
                    {
                        throw ElementError{"LlmResponse.result is not an LlmResult"};
                    }
                    auto const* rs = requireStateDict(result, "LlmResult");
                    auto const* bytes = pkl::dictGet(rs, "_result");
                    if (bytes == nullptr || !bytes->is<pkl::Bytes>())
                    {
                        throw ElementError{"LlmResult._result is not bytes"};
                    }
                    auto const* isFinal = pkl::dictGet(rs, "is_final");
                    if (isFinal == nullptr || !isFinal->is<bool>())
                    {
                        throw ElementError{"LlmResult.is_final is not a bool"};
                    }
                    item.isFinal = isFinal->as<bool>();
                    auto const* cached = pkl::dictGet(rs, "cached_tokens");
                    if (cached != nullptr && cached->is<pkl::Int>())
                    {
                        auto const v = cached->as<pkl::Int>().toUint64();
                        item.cachedTokens = v && *v <= UINT32_MAX ? static_cast<std::uint32_t>(*v) : 0;
                    }
                    try
                    {
                        SegScope resultScope(Seg::kResultBytes);
                        item.result = mDecodeResult(bytes->as<pkl::Bytes>().data);
                    }
                    catch (std::exception const& e)
                    {
                        throw ElementError{e.what()};
                    }
                }
            }
            else
            {
                throw ElementError{"unsupported response element " + globalName(cls)};
            }
            std::string foreign;
            if (scanElements)
            {
                SegScope scanScope(Seg::kAllowScan);
                foreign = findForeignGlobal(element, mAllowlist);
            }
            if (!foreign.empty())
            {
                throw ElementError{"response contains a class outside the allowlist: " + foreign};
            }
        }
        catch (ElementError const& e)
        {
            if (!haveClientId)
            {
                batch.unroutable.push_back(e.reason);
                continue;
            }
            item.kind = ResponseItem::Kind::kError;
            item.hostDecodeError = true;
            item.errorMessage = "trtllm-openengine-host cannot read the engine response: " + e.reason;
        }
        catch (pkl::PickleError const& e)
        {
            if (!haveClientId)
            {
                batch.unroutable.emplace_back(e.what());
                continue;
            }
            item.kind = ResponseItem::Kind::kError;
            item.hostDecodeError = true;
            item.errorMessage = std::string("trtllm-openengine-host cannot read the engine response: ") + e.what();
        }
        batch.items.push_back(std::move(item));
    }
    return batch;
}

} // namespace tensorrt_llm::oehost
