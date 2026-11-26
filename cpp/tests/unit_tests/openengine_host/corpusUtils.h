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

//! Helpers for the tests that read the Python-generated corpus (tests/unittest/grpc/openengine/d1_corpus).
//! The corpus directory comes from D1_CORPUS_DIR; without it the corpus tests are skipped.

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace tensorrt_llm::oehost::test
{

inline std::filesystem::path envPath(char const* name)
{
    char const* v = std::getenv(name);
    return v == nullptr ? std::filesystem::path() : std::filesystem::path(v);
}

inline std::string readFile(std::filesystem::path const& p)
{
    std::ifstream in(p, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("cannot read " + p.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

inline void writeFile(std::filesystem::path const& p, std::string const& data)
{
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    if (!out)
    {
        throw std::runtime_error("cannot write " + p.string());
    }
}

inline nlohmann::json readManifest(std::filesystem::path const& corpus)
{
    return nlohmann::json::parse(readFile(corpus / "MANIFEST.json"));
}

inline std::string fromHex(std::string const& hex)
{
    std::string out;
    out.reserve(hex.size() / 2);
    for (std::size_t i = 0; i + 1 < hex.size(); i += 2)
    {
        out.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
    }
    return out;
}

inline std::string toHex(unsigned char const* p, std::size_t n)
{
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string s;
    s.reserve(2 * n);
    for (std::size_t i = 0; i < n; ++i)
    {
        s.push_back(kDigits[p[i] >> 4U]);
        s.push_back(kDigits[p[i] & 0x0fU]);
    }
    return s;
}

} // namespace tensorrt_llm::oehost::test
