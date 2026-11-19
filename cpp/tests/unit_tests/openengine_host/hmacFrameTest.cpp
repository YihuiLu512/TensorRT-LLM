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

#include "tensorrt_llm/openengine_host/hmacFrame.h"
#include "tensorrt_llm/openengine_host/pickle/decoder.h"

#include <gtest/gtest.h>
#include <openssl/sha.h>

#include <random>

using tensorrt_llm::oehost::HmacFrame;
namespace pkl = tensorrt_llm::oehost::pkl;
namespace test = tensorrt_llm::oehost::test;

namespace
{

std::string hexOf(HmacFrame::Mac const& m)
{
    return test::toHex(m.data(), m.size());
}

//! Same payload as gen_corpus.sha256ctr: SHA-256(seed || counter_le64) blocks, truncated.
std::string sha256ctr(std::string const& seed, std::size_t length)
{
    std::string out;
    out.reserve(length + SHA256_DIGEST_LENGTH);
    std::string block = seed + std::string(8, '\0');
    unsigned char digest[SHA256_DIGEST_LENGTH];
    for (std::uint64_t counter = 0; out.size() < length; ++counter)
    {
        for (std::size_t i = 0; i < 8; ++i)
        {
            block[seed.size() + i] = static_cast<char>((counter >> (8U * i)) & 0xffU);
        }
        SHA256(reinterpret_cast<unsigned char const*>(block.data()), block.size(), digest);
        out.append(reinterpret_cast<char const*>(digest), SHA256_DIGEST_LENGTH);
    }
    out.resize(length);
    return out;
}

std::string sha256Hex(std::string const& data)
{
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<unsigned char const*>(data.data()), data.size(), digest);
    return test::toHex(digest, SHA256_DIGEST_LENGTH);
}

} // namespace

TEST(HmacFrame, Rfc4231TestCase2)
{
    HmacFrame const f(std::string("Jefe"));
    EXPECT_EQ(hexOf(f.mac("what do ya want for nothing?")),
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
}

TEST(HmacFrame, SealOpenAndRejections)
{
    auto const f = HmacFrame::fromHex("000102030405060708090a0b0c0d0e0f101112131415161718191A1B1C1D1E1F", 16);
    auto const frame = f.seal("payload");
    ASSERT_EQ(frame.size(), 7 + HmacFrame::kMacBytes);
    auto const ok = f.open(frame);
    EXPECT_EQ(ok.status, HmacFrame::Status::kOk);
    EXPECT_EQ(ok.payload, "payload");
    EXPECT_EQ(f.open(f.seal("")).status, HmacFrame::Status::kOk);
    EXPECT_EQ(f.open(frame.substr(0, 31)).status, HmacFrame::Status::kTooShort);
    EXPECT_EQ(f.open(std::string(17 + HmacFrame::kMacBytes, 'x')).status, HmacFrame::Status::kTooLarge);
    EXPECT_THROW((void) f.seal(std::string(17, 'x')), std::length_error);
    for (std::size_t bit = 0; bit < frame.size() * 8; ++bit)
    {
        std::string t = frame;
        t[bit / 8] = static_cast<char>(t[bit / 8] ^ (1 << (bit % 8)));
        EXPECT_EQ(f.open(t).status, HmacFrame::Status::kBadMac) << bit;
    }
    HmacFrame const other(std::string(32, 'k'));
    EXPECT_EQ(other.open(frame).status, HmacFrame::Status::kBadMac);
    EXPECT_EQ(f.getMaxPayloadBytes(), 16U);
    EXPECT_STREQ(tensorrt_llm::oehost::toString(HmacFrame::Status::kBadMac), "bad_mac");
    EXPECT_THROW((void) HmacFrame::fromHex("abc"), std::invalid_argument);
    EXPECT_THROW((void) HmacFrame::fromHex("zz"), std::invalid_argument);
}

//! V-01: vectors signed by ZeroMqQueue._sign_data / _prepare_data (tensorrt_llm/executor/ipc.py).
TEST(HmacFrameCorpus, V01MatchesPythonAndRejectsTampering)
{
    auto const corpus = test::envPath("D1_CORPUS_DIR");
    if (corpus.empty())
    {
        GTEST_SKIP() << "D1_CORPUS_DIR not set";
    }
    auto const manifest = test::readManifest(corpus);
    std::mt19937_64 rng(20261119);
    std::size_t vectors = 0;
    std::size_t tampered = 0;
    std::size_t decoded = 0;
    for (auto const& v : manifest.at("hmac").at("vectors"))
    {
        SCOPED_TRACE("vector " + std::to_string(v.at("id").get<int>()));
        auto const f = HmacFrame::fromHex(v.at("key_hex").get<std::string>());
        std::string frame;
        if (v.contains("frame"))
        {
            frame = test::readFile(corpus / v.at("frame").get<std::string>());
        }
        else
        {
            auto const& gen = v.at("payload_gen");
            ASSERT_EQ(gen.at("algo"), "sha256ctr");
            frame = sha256ctr(
                test::fromHex(gen.at("seed_hex").get<std::string>()), v.at("payload_len").get<std::size_t>());
            frame += test::fromHex(v.at("mac_hex").get<std::string>());
        }
        ASSERT_EQ(frame.size(), v.at("payload_len").get<std::size_t>() + HmacFrame::kMacBytes);
        std::string_view const payload(frame.data(), frame.size() - HmacFrame::kMacBytes);
        EXPECT_EQ(sha256Hex(std::string(payload)), v.at("payload_sha256").get<std::string>());
        // D1 signs byte for byte like Python.
        EXPECT_EQ(hexOf(f.mac(payload)), v.at("mac_hex").get<std::string>());
        auto const opened = f.open(frame);
        bool const expectOk = v.at("expect_open") == "ok";
        EXPECT_EQ(opened.status, expectOk ? HmacFrame::Status::kOk : HmacFrame::Status::kTooLarge);
        ++vectors;
        if (!expectOk)
        {
            continue;
        }
        EXPECT_EQ(opened.payload.size(), payload.size());
        // Flip one bit at the first byte, the last payload byte, a MAC byte and four random positions.
        std::vector<std::size_t> positions{0, frame.size() - 1, frame.size() - HmacFrame::kMacBytes};
        if (!payload.empty())
        {
            positions.push_back(payload.size() - 1);
        }
        for (int i = 0; i < 4; ++i)
        {
            positions.push_back(rng() % frame.size());
        }
        for (auto const pos : positions)
        {
            std::string t = frame;
            t[pos] = static_cast<char>(t[pos] ^ (1 << (rng() % 8)));
            EXPECT_EQ(f.open(t).status, HmacFrame::Status::kBadMac) << "pos " << pos;
            ++tampered;
        }
        if (v.at("kind") == "prepare_data")
        {
            pkl::DecodeStats stats;
            (void) pkl::Decoder().decode(opened.payload, &stats);
            EXPECT_EQ(stats.protocol, manifest.at("pickle_default_protocol").get<int>());
            ++decoded;
        }
    }
    EXPECT_GE(vectors, 100U);
    RecordProperty("vectors", static_cast<int>(vectors));
    RecordProperty("tampered_frames", static_cast<int>(tampered));
    RecordProperty("prepare_data_payloads_decoded", static_cast<int>(decoded));
    std::printf("V-01 vectors=%zu tampered=%zu prepare_data_decoded=%zu source=%s\n", vectors, tampered, decoded,
        manifest.at("hmac").at("source").get<std::string>().c_str());
}
