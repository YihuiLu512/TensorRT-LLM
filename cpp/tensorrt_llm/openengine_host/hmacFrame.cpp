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

#include "tensorrt_llm/openengine_host/hmacFrame.h"

#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <openssl/hmac.h>

#include <stdexcept>

namespace tensorrt_llm::oehost
{

bool HmacFrame::initCryptoWithoutExitCleanup() noexcept
{
    return OPENSSL_init_crypto(OPENSSL_INIT_NO_ATEXIT, nullptr) == 1;
}

HmacFrame::HmacFrame(std::string key, std::size_t maxPayloadBytes)
    : mKey(std::move(key))
    , mMaxPayloadBytes(maxPayloadBytes)
{
}

HmacFrame HmacFrame::fromHex(std::string_view hexKey, std::size_t maxPayloadBytes)
{
    auto const nibble = [](char c) -> int
    {
        if (c >= '0' && c <= '9')
        {
            return c - '0';
        }
        constexpr int kTen = 10;
        if (c >= 'a' && c <= 'f')
        {
            return c - 'a' + kTen;
        }
        if (c >= 'A' && c <= 'F')
        {
            return c - 'A' + kTen;
        }
        return -1;
    };
    if (hexKey.empty() || hexKey.size() % 2 != 0)
    {
        throw std::invalid_argument("HMAC key hex must have an even, non-zero length");
    }
    std::string key;
    key.reserve(hexKey.size() / 2);
    for (std::size_t i = 0; i < hexKey.size(); i += 2)
    {
        int const hi = nibble(hexKey[i]);
        int const lo = nibble(hexKey[i + 1]);
        if (hi < 0 || lo < 0)
        {
            throw std::invalid_argument("HMAC key is not hex");
        }
        key.push_back(static_cast<char>((hi << 4) | lo));
    }
    return HmacFrame(std::move(key), maxPayloadBytes);
}

HmacFrame::Mac HmacFrame::mac(std::string_view payload) const
{
    Mac out{};
    unsigned int len = 0;
    // An empty payload still has a valid (non-null) data pointer for OpenSSL.
    static unsigned char const kEmpty = 0;
    auto const* data = payload.empty() ? &kEmpty : reinterpret_cast<unsigned char const*>(payload.data());
    if (HMAC(EVP_sha256(), mKey.data(), static_cast<int>(mKey.size()), data, payload.size(), out.data(), &len)
            == nullptr
        || len != kMacBytes)
    {
        throw std::runtime_error("HMAC-SHA256 failed");
    }
    return out;
}

std::string HmacFrame::seal(std::string_view payload) const
{
    if (payload.size() > mMaxPayloadBytes)
    {
        throw std::length_error("IPC payload larger than the frame limit");
    }
    auto const m = mac(payload);
    std::string frame;
    frame.reserve(payload.size() + kMacBytes);
    frame.append(payload);
    frame.append(reinterpret_cast<char const*>(m.data()), m.size());
    return frame;
}

HmacFrame::Opened HmacFrame::open(std::string_view frame) const noexcept
{
    if (frame.size() < kMacBytes)
    {
        return {.status = Status::kTooShort};
    }
    std::string_view const payload = frame.substr(0, frame.size() - kMacBytes);
    if (payload.size() > mMaxPayloadBytes)
    {
        return {.status = Status::kTooLarge};
    }
    Mac expected{};
    try
    {
        expected = mac(payload);
    }
    catch (std::runtime_error const&)
    {
        return {.status = Status::kBadMac};
    }
    if (CRYPTO_memcmp(expected.data(), frame.data() + payload.size(), kMacBytes) != 0)
    {
        return {.status = Status::kBadMac};
    }
    return {.status = Status::kOk, .payload = payload};
}

std::size_t HmacFrame::getMaxPayloadBytes() const noexcept
{
    return mMaxPayloadBytes;
}

char const* toString(HmacFrame::Status status) noexcept
{
    switch (status)
    {
    case HmacFrame::Status::kOk: return "ok";
    case HmacFrame::Status::kTooShort: return "too_short";
    case HmacFrame::Status::kTooLarge: return "too_large";
    case HmacFrame::Status::kBadMac: return "bad_mac";
    }
    return "unknown";
}

} // namespace tensorrt_llm::oehost
