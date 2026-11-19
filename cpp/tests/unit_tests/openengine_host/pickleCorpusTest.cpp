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

#include "corpusUtils.h"

#include "tensorrt_llm/openengine_host/pickle/ast.h"
#include "tensorrt_llm/openengine_host/pickle/decoder.h"
#include "tensorrt_llm/openengine_host/pickle/encoder.h"

#include <gtest/gtest.h>

#include <map>

namespace pkl = tensorrt_llm::oehost::pkl;
namespace test = tensorrt_llm::oehost::test;

namespace
{

std::filesystem::path corpusOrSkip()
{
    return test::envPath("D1_CORPUS_DIR");
}

std::string firstDifference(std::string const& a, std::string const& b)
{
    std::size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i])
    {
        ++i;
    }
    std::size_t const from = i > 40 ? i - 40 : 0;
    return "at " + std::to_string(i) + ": d1=..." + a.substr(from, 100) + " ref=..." + b.substr(from, 100);
}

} // namespace

//! V-02: canonical JSON of every accepted stream equals the Python reference byte for byte; streams with opcodes
//! outside the subset are rejected with kUnsupportedOpcode.
TEST(PickleCorpus, V02CanonicalJsonMatchesPythonReference)
{
    auto const corpus = corpusOrSkip();
    if (corpus.empty())
    {
        GTEST_SKIP() << "D1_CORPUS_DIR not set";
    }
    auto const manifest = test::readManifest(corpus);
    std::map<std::string, int> okByGroup;
    std::size_t rejected = 0;
    std::size_t failures = 0;
    for (auto const& item : manifest.at("items"))
    {
        auto const name = item.at("name").get<std::string>();
        auto const data = test::readFile(corpus / item.at("file").get<std::string>());
        if (item.at("expect") == "ok")
        {
            std::string got;
            try
            {
                auto doc = pkl::Decoder().decode(data);
                got = pkl::toCanonicalJson(doc.getRoot());
            }
            catch (pkl::PickleError const& e)
            {
                ADD_FAILURE() << name << ": " << e.what();
                ++failures;
                continue;
            }
            auto const ref = test::readFile(corpus / item.at("canonical").get<std::string>());
            if (got != ref)
            {
                ADD_FAILURE() << name << ": canonical JSON differs " << firstDifference(got, ref);
                ++failures;
                continue;
            }
            ++okByGroup[item.at("group").get<std::string>()];
            continue;
        }
        try
        {
            (void) pkl::Decoder().decode(data);
            ADD_FAILURE() << name << ": accepted a stream with " << item.at("outside_subset").dump();
            ++failures;
        }
        catch (pkl::PickleError const& e)
        {
            EXPECT_EQ(e.getCode(), pkl::PickleError::Code::kUnsupportedOpcode) << name << ": " << e.what();
            ++rejected;
        }
    }
    std::string summary;
    for (auto const& [g, n] : okByGroup)
    {
        summary += g + "=" + std::to_string(n) + " ";
    }
    std::printf("V-02 identical: %s| rejected negatives=%zu | failures=%zu\n", summary.c_str(), rejected, failures);
    EXPECT_EQ(failures, 0U);
    EXPECT_GE(rejected, 3U);
}

//! Decode -> encode -> decode gives the same canonical JSON for every accepted stream (bytearray excepted: protocol
//! 4 writes it as builtins.bytearray(bytes)). V-03 inputs (request direction) are also written to D1_V03_OUT_DIR
//! for verify_roundtrip.py, which pickle.loads them in Python.
TEST(PickleCorpus, V03ReencodeRoundTrip)
{
    auto const corpus = corpusOrSkip();
    if (corpus.empty())
    {
        GTEST_SKIP() << "D1_CORPUS_DIR not set";
    }
    auto const outDir = test::envPath("D1_V03_OUT_DIR");
    if (!outDir.empty())
    {
        std::filesystem::create_directories(outDir);
    }
    auto const manifest = test::readManifest(corpus);
    nlohmann::json index = nlohmann::json::array();
    std::size_t roundTrips = 0;
    std::size_t skippedByteArray = 0;
    std::size_t written = 0;
    for (auto const& item : manifest.at("items"))
    {
        if (item.at("expect") != "ok")
        {
            continue;
        }
        auto const name = item.at("name").get<std::string>();
        auto const data = test::readFile(corpus / item.at("file").get<std::string>());
        auto const ref = test::readFile(corpus / item.at("canonical").get<std::string>());
        try
        {
            auto doc = pkl::Decoder().decode(data);
            pkl::EncodeOptions options;
            options.allowNoneRoot = true;
            auto const again = pkl::encode(doc.getRoot(), options);
            auto back = pkl::Decoder().decode(again);
            if (ref.find("[\"bytearray\"") != std::string::npos)
            {
                ++skippedByteArray;
            }
            else
            {
                EXPECT_EQ(pkl::toCanonicalJson(back.getRoot()), ref) << name;
                EXPECT_TRUE(pkl::deepEqual(doc.getRoot(), back.getRoot())) << name;
                ++roundTrips;
            }
            if (item.at("v03").get<bool>())
            {
                EXPECT_TRUE(again.compare(0, 2, "\x80\x04") == 0) << name;
                if (!outDir.empty())
                {
                    test::writeFile(outDir / (name + ".pkl"), again);
                    index.push_back({{"name", name}, {"file", name + ".pkl"}, {"bytes", again.size()}});
                    ++written;
                }
            }
        }
        catch (pkl::PickleError const& e)
        {
            ADD_FAILURE() << name << ": " << e.what();
        }
    }
    if (!outDir.empty())
    {
        test::writeFile(outDir / "index.json", index.dump(1));
    }
    std::printf(
        "V-03 c++ round trips=%zu (bytearray items not compared=%zu); request-direction streams written=%zu "
        "to %s\n",
        roundTrips, skippedByteArray, written, outDir.empty() ? "(D1_V03_OUT_DIR unset)" : outDir.c_str());
    EXPECT_GT(roundTrips, 0U);
}
