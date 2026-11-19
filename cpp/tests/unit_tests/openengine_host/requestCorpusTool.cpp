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

//! Corpus driver of the request differential tests (V-05, V-07): reads GenerateRequest corpus lines (JSON with
//! "name", "request_b64", "metadata"), builds every request with RequestBuilder and writes one JSON line per request:
//! name, gRPC status code and message, and the frame (signed with --hmac-key-hex when given), base64. The Python side
//! (tests/unittest/grpc/openengine/d1_corpus/w5_request_diff.py) sends the frames to ValidateRequestBytes.
//!
//! Usage: oehostRequestCorpusTool --template DIR --corpus FILE --out FILE [--hmac-key-hex HEX] [--first-counter N]

#include "tensorrt_llm/openengine_host/hmacFrame.h"
#include "tensorrt_llm/openengine_host/requestBuilder.h"

#include "openengine/v1/generation.pb.h"

#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

namespace
{

constexpr std::string_view kAlphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string base64Encode(std::string_view in)
{
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    std::size_t i = 0;
    for (; i + 2 < in.size(); i += 3)
    {
        uint32_t const v = (static_cast<uint8_t>(in[i]) << 16) | (static_cast<uint8_t>(in[i + 1]) << 8)
            | static_cast<uint8_t>(in[i + 2]);
        out += kAlphabet[(v >> 18) & 63];
        out += kAlphabet[(v >> 12) & 63];
        out += kAlphabet[(v >> 6) & 63];
        out += kAlphabet[v & 63];
    }
    if (i < in.size())
    {
        uint32_t v = static_cast<uint8_t>(in[i]) << 16;
        if (i + 1 < in.size())
        {
            v |= static_cast<uint8_t>(in[i + 1]) << 8;
        }
        out += kAlphabet[(v >> 18) & 63];
        out += kAlphabet[(v >> 12) & 63];
        out += i + 1 < in.size() ? kAlphabet[(v >> 6) & 63] : '=';
        out += '=';
    }
    return out;
}

std::string base64Decode(std::string_view in)
{
    std::array<int, 256> table{};
    table.fill(-1);
    for (std::size_t i = 0; i < kAlphabet.size(); ++i)
    {
        table[static_cast<uint8_t>(kAlphabet[i])] = static_cast<int>(i);
    }
    std::string out;
    uint32_t acc = 0;
    int bits = 0;
    for (char c : in)
    {
        if (c == '=')
        {
            break;
        }
        int const v = table[static_cast<uint8_t>(c)];
        if (v < 0)
        {
            throw std::runtime_error("bad base64");
        }
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8)
        {
            bits -= 8;
            out += static_cast<char>((acc >> bits) & 0xFF);
        }
    }
    return out;
}

} // namespace

int main(int argc, char** argv)
{
    std::string templateDir;
    std::string corpusPath;
    std::string outPath;
    std::string hmacKeyHex;
    uint64_t counter = 100;
    for (int i = 1; i + 1 < argc; i += 2)
    {
        std::string const flag = argv[i];
        std::string const value = argv[i + 1];
        if (flag == "--template")
            templateDir = value;
        else if (flag == "--corpus")
            corpusPath = value;
        else if (flag == "--out")
            outPath = value;
        else if (flag == "--hmac-key-hex")
            hmacKeyHex = value;
        else if (flag == "--first-counter")
            counter = std::stoull(value);
        else
        {
            std::cerr << "unknown flag " << flag << "\n";
            return 2;
        }
    }
    if (templateDir.empty() || corpusPath.empty() || outPath.empty())
    {
        std::cerr << "usage: " << argv[0]
                  << " --template DIR --corpus FILE --out FILE [--hmac-key-hex HEX] [--first-counter N]\n";
        return 2;
    }
    try
    {
        auto builder = tensorrt_llm::oehost::RequestBuilder::load(templateDir);
        std::optional<tensorrt_llm::oehost::HmacFrame> hmac;
        if (!hmacKeyHex.empty())
        {
            hmac.emplace(tensorrt_llm::oehost::HmacFrame::fromHex(hmacKeyHex));
        }
        std::ifstream in(corpusPath);
        std::ofstream out(outPath, std::ios::trunc);
        if (!in || !out)
        {
            std::cerr << "cannot open corpus or output\n";
            return 2;
        }
        std::string line;
        std::size_t count = 0;
        double totalUs = 0.0;
        while (std::getline(in, line))
        {
            if (line.empty())
            {
                continue;
            }
            auto const entry = nlohmann::json::parse(line);
            openengine::v1::GenerateRequest req;
            if (!req.ParseFromString(base64Decode(entry.at("request_b64").get<std::string>())))
            {
                throw std::runtime_error("corpus entry " + entry.at("name").get<std::string>() + " does not parse");
            }
            tensorrt_llm::oehost::RequestMetadata metadata;
            for (auto const& kv : entry.value("metadata", nlohmann::json::array()))
            {
                metadata.emplace_back(kv.at(0).get<std::string>(), kv.at(1).get<std::string>());
            }
            uint64_t const clientId = builder->clientIdFor(counter++);
            auto const t0 = std::chrono::steady_clock::now();
            auto const result = builder->build(req, clientId, metadata);
            auto const t1 = std::chrono::steady_clock::now();
            double const us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            totalUs += us;
            nlohmann::json row;
            row["name"] = entry.at("name");
            row["code"] = static_cast<int>(result.status.error_code());
            row["message"] = result.status.error_message();
            row["client_id"] = clientId;
            row["build_us"] = us;
            std::string const frame = hmac && !result.frame.empty() ? hmac->seal(result.frame) : result.frame;
            row["frame_b64"] = base64Encode(frame);
            out << row.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << "\n";
            ++count;
        }
        nlohmann::json cancel;
        cancel["name"] = "<cancel>";
        cancel["code"] = 0;
        cancel["client_id"] = builder->clientIdFor(counter);
        cancel["frame_b64"] = base64Encode(builder->buildCancel(builder->clientIdFor(counter)).frame);
        out << cancel.dump() << "\n";
        std::cout << "built " << count << " requests, mean " << (count ? totalUs / count : 0.0) << " us\n";
    }
    catch (std::exception const& e)
    {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
