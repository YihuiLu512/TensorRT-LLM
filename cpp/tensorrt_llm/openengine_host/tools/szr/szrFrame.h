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

//! S-ZR result frames assembled from pre-encoded response templates.
//!
//! A result frame on a lane is pickle.dumps(list_of_LlmResponse) || HMAC-SHA256. The templates come from
//! pickle.dumps of real LlmResponse objects (LlmRequest.create_response(), the S-NX product path), one per response
//! shape (number of new tokens, not final / final LENGTH / final CANCELLED), cut by the Python preparer into
//!  - a head element (the first list item; it defines the memo entries of the class names and state keys) and
//!  - a tail element (every later item; it refers to those memo entries with BINGET).
//! Each element has two variable-length int slots (request_id, client_id), written with CPython's choice of opcode,
//! and the offsets of the int32 token ids inside the executor::Result bytes, patched in place. The list wrapper
//! follows CPython's batching (one item: item APPEND; otherwise MARK items APPENDS per 1000). The whole stream is one
//! protocol 4 FRAME (CPython splits frames at 64 KiB; one frame loads to the same object).

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tensorrt_llm::oehost::szr
{

enum class ShapeState : int
{
    kGenerating = 0, //!< is_final False, FinishReason NOT_FINISHED
    kLength = 1,     //!< is_final True, FinishReason LENGTH
    kCancelled = 2,  //!< is_final True, FinishReason CANCELLED
};

[[nodiscard]] char const* toString(ShapeState state) noexcept;

//! Appends a non-negative Python int the way CPython's pickler writes it (BININT1 / BININT2 / BININT / LONG1).
void appendPickleInt(std::string& out, std::uint64_t value);

struct ElementTemplate
{
    struct Slot
    {
        std::size_t pos = 0; //!< Offset of the int opcode in bytes.
        std::size_t len = 0; //!< Length of the opcode with its argument.
        int kind = 0;        //!< 0 = request_id, 1 = client_id.
    };

    std::string bytes;                     //!< Element pickle bytes (no FRAME), as cut by the preparer.
    std::vector<Slot> slots;               //!< Sorted by pos, non-overlapping.
    std::vector<std::size_t> tokenOffsets; //!< Offsets of the int32 little-endian token ids, in order.
};

struct Shape
{
    int nTokens = 0;
    ShapeState state = ShapeState::kGenerating;
    ElementTemplate head;
    ElementTemplate tail;
};

//! One response of a frame.
struct ElementSpec
{
    std::uint64_t requestId = 0; //!< S-NX request number (LlmResponse.request_id).
    std::uint64_t clientId = 0;  //!< GenerationRequest.id (LlmResponse.client_id).
    int nTokens = 0;
    ShapeState state = ShapeState::kGenerating;
    std::int64_t firstTokenIndex = 0; //!< Index of the first new token in the request's token stream.
};

class TemplateSet
{
public:
    //! Parses a capkit.szr_templates/1 JSON document. Throws std::runtime_error naming the problem.
    [[nodiscard]] static TemplateSet fromJson(std::string_view text);

    [[nodiscard]] Shape const* find(int nTokens, ShapeState state) const noexcept;

    [[nodiscard]] int maxTokens() const noexcept
    {
        return mMaxTokens;
    }

    [[nodiscard]] int maxTokensIndex() const noexcept
    {
        return mMaxTokensIndex;
    }

    [[nodiscard]] std::string const& sha256() const noexcept
    {
        return mSha256;
    }

private:
    std::vector<Shape> mShapes; //!< Index nTokens * 3 + state; missing shapes have empty head bytes.
    int mMaxTokens = -1;
    int mMaxTokensIndex = -1;
    std::string mSha256;
};

//! Builds frame payloads (without the HMAC) from a TemplateSet and the token id cycle.
class FrameAssembler
{
public:
    FrameAssembler(TemplateSet const& templates, std::vector<std::int32_t> tokenIds);

    //! Replaces out with PROTO 4, FRAME, the list of elements and STOP. Throws std::out_of_range for a shape the
    //! template set does not have.
    void assemble(std::span<ElementSpec const> elements, std::string& out) const;

    static constexpr std::size_t kBatchSize = 1000;

private:
    void appendElement(ElementTemplate const& t, ElementSpec const& e, std::string& out) const;

    TemplateSet const& mTemplates;
    std::vector<std::int32_t> mTokenIds;
};

} // namespace tensorrt_llm::oehost::szr
