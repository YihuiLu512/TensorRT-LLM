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

//! IPC frame signing used between TRT-LLM executor processes (tensorrt_llm/executor/ipc.py):
//! frame = payload || HMAC-SHA256(key, payload).

#include <array>
#include <cstddef>
#include <string>
#include <string_view>

namespace tensorrt_llm::oehost
{

class HmacFrame
{
public:
    static constexpr std::size_t kMacBytes = 32;
    static constexpr std::size_t kDefaultMaxPayloadBytes = std::size_t{64} << 20;

    using Mac = std::array<unsigned char, kMacBytes>;

    enum class Status
    {
        kOk,
        kTooShort, //!< Shorter than the MAC itself.
        kTooLarge, //!< Payload above maxPayloadBytes; the MAC is not computed.
        kBadMac,   //!< Signature mismatch (constant-time comparison).
    };

    struct Opened
    {
        Status status = Status::kBadMac;
        std::string_view payload; //!< Points into the frame; set only when status == kOk.
    };

    //! key: raw key bytes (the executor uses 32 random bytes).
    explicit HmacFrame(std::string key, std::size_t maxPayloadBytes = kDefaultMaxPayloadBytes);

    //! key given as lowercase or uppercase hex, as in TLLM_EXECUTOR_ATTACH_INFO. Throws std::invalid_argument.
    [[nodiscard]] static HmacFrame fromHex(
        std::string_view hexKey, std::size_t maxPayloadBytes = kDefaultMaxPayloadBytes);

    [[nodiscard]] Mac mac(std::string_view payload) const;

    //! payload || mac(payload). Throws std::length_error when the payload is above maxPayloadBytes.
    [[nodiscard]] std::string seal(std::string_view payload) const;

    //! Verifies a received frame. Never throws.
    [[nodiscard]] Opened open(std::string_view frame) const noexcept;

    [[nodiscard]] std::size_t getMaxPayloadBytes() const noexcept;

    //! Initializes libcrypto without its exit-time cleanup. Call from main before any thread starts: gRPC threads
    //! that computed a MAC can still be running when exit() runs OPENSSL_cleanup, which then frees their
    //! thread-local error state under them (double free / crash at exit). Returns false when libcrypto fails to
    //! initialize.
    static bool initCryptoWithoutExitCleanup() noexcept;

private:
    std::string mKey;
    std::size_t mMaxPayloadBytes;
};

[[nodiscard]] char const* toString(HmacFrame::Status status) noexcept;

} // namespace tensorrt_llm::oehost
