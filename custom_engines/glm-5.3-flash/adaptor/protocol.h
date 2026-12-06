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

// Capabilities builder (CAP-01..CAP-21), request validator (all 19 top-level Request fields),
// and columnar Frame encoder for GLM-5.3-Flash native C++ Protocol-1 server.

#pragma once

#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "engine/v1/capabilities.pb.h"
#include "engine/v1/common.pb.h"
#include "engine/v1/output.pb.h"
#include "engine/v1/request.pb.h"
#include "engine/v1/session.pb.h"
#include "engine/v1/stats.pb.h"
#include "engine_port.h"

namespace glm::serve_engine
{

namespace pb = trtllm::engine::v1;

inline constexpr char const* kEngineName = "glm-5.3-flash";
inline constexpr uint32_t kProtocolMajor = 1;
inline constexpr uint32_t kProtocolMinor = 1;
inline constexpr uint32_t kEngineMaxTopLogprobs = 20;
inline constexpr uint32_t kMaxStopSequences = 64;
inline constexpr uint32_t kMaxStopSequenceLen = 32;
inline constexpr size_t kMaxRequestIdBytes = 128;
inline constexpr uint32_t kIterationStatsMax = 1000;

inline constexpr uint16_t kRowFlagFirstRow = 1u << 0;
inline constexpr uint16_t kRowFlagSeqFinal = 1u << 1;
inline constexpr uint16_t kRowFlagRequestDone = 1u << 2;
inline constexpr uint16_t kRowFlagHasExtra = 1u << 3;
inline constexpr uint16_t kRowFlagHasLogprobs = 1u << 4;
inline constexpr uint16_t kRowFlagOmitFirstLogprob = 1u << 5;
inline constexpr uint16_t kRowFlagHasCumLogprob = 1u << 6;
inline constexpr int32_t kNoStopIndex = -1;
inline constexpr uint32_t kReplaceFromAppend = 0xFFFFFFFFu;

struct ValidatedRequest
{
    uint64_t handle = 0;
    uint32_t prompt_len = 0;
    std::vector<int> prompt_tokens; // moved into Engine::add_request() on submit
    bool streaming = false;
    SamplingConfig sampling;        // moved into Engine::add_request() on submit
    uint32_t effective_max_tokens = 1;
    bool max_tokens_clamped = false;
    int end_id = 0;
    bool ignore_eos = false;
    int min_tokens = 0;
    size_t max_stop_seq_len = 0;
    std::vector<std::vector<int>> stop_sequences;
    bool want_logprobs = false;
    int logprobs_top_k = 0;
    bool want_perf = false;
    bool want_decoding_stats = false;
};

struct RejectError
{
    pb::ErrorCode code = pb::ERROR_CODE_INVALID_ARGUMENT;
    std::string field;
    std::string message;
    pb::RetryScope retry_scope = pb::RETRY_SCOPE_NONE;

    pb::ErrorInfo to_proto() const
    {
        pb::ErrorInfo err;
        err.set_code(code);
        err.set_retry_scope(retry_scope);
        err.set_message(message);
        err.set_engine_fatal(false);
        if (!field.empty())
        {
            err.set_field(field);
        }
        return err;
    }
};

struct RowLogprobs
{
    bool has_token_logprobs = false;
    std::optional<double> cum_logprob;
    std::vector<float> sampled;
    std::vector<std::vector<std::pair<int32_t, float>>> topk;
};

// Compact per-row output payload (~72 bytes). Steady-state streaming decode rows (1..4 tokens,
// no logprobs, no RowExtra) perform zero heap allocations and zero heap frees on destruction.
struct FrameRow
{
    static constexpr size_t kInlineTokens = 4;

    uint64_t handle = 0;
    std::unique_ptr<std::vector<int32_t>> heap_tokens;
    std::unique_ptr<RowLogprobs> logprobs;
    std::unique_ptr<pb::RowExtra> extra;
    int32_t inline_tokens[kInlineTokens]{};
    uint32_t seq = 0;
    int32_t stop_index = kNoStopIndex;
    uint32_t replace_from = kReplaceFromAppend;
    uint32_t decoding_iter = 0;
    uint32_t cached_tokens = 0;
    uint16_t row_flags = 0;
    uint8_t inline_token_count = 0;
    uint8_t finish = 0;

    FrameRow() = default;
    FrameRow(FrameRow&&) noexcept = default;
    FrameRow& operator=(FrameRow&&) noexcept = default;

    FrameRow(FrameRow const& o)
        : handle(o.handle)
        , heap_tokens(o.heap_tokens ? std::make_unique<std::vector<int32_t>>(*o.heap_tokens) : nullptr)
        , logprobs(o.logprobs ? std::make_unique<RowLogprobs>(*o.logprobs) : nullptr)
        , extra(o.extra ? std::make_unique<pb::RowExtra>(*o.extra) : nullptr)
        , seq(o.seq)
        , stop_index(o.stop_index)
        , replace_from(o.replace_from)
        , decoding_iter(o.decoding_iter)
        , cached_tokens(o.cached_tokens)
        , row_flags(o.row_flags)
        , inline_token_count(o.inline_token_count)
        , finish(o.finish)
    {
        std::memcpy(inline_tokens, o.inline_tokens, sizeof(inline_tokens));
    }

    FrameRow& operator=(FrameRow const& o)
    {
        if (this != &o)
        {
            FrameRow copy(o);
            *this = std::move(copy);
        }
        return *this;
    }

    size_t token_count() const noexcept
    {
        return heap_tokens ? heap_tokens->size() : static_cast<size_t>(inline_token_count);
    }

    int32_t const* token_data() const noexcept
    {
        return heap_tokens ? heap_tokens->data() : inline_tokens;
    }

    bool has_extra() const noexcept
    {
        return extra != nullptr;
    }

    bool has_token_logprobs() const noexcept
    {
        return logprobs != nullptr && logprobs->has_token_logprobs;
    }

    bool has_cum_logprob() const noexcept
    {
        return logprobs != nullptr && logprobs->cum_logprob.has_value();
    }

    void set_tokens_from_ints(int const* src, size_t n)
    {
        if (n <= kInlineTokens)
        {
            heap_tokens.reset();
            inline_token_count = static_cast<uint8_t>(n);
            for (size_t i = 0; i < n; ++i)
                inline_tokens[i] = static_cast<int32_t>(src[i]);
            return;
        }
        inline_token_count = 0;
        if (!heap_tokens)
            heap_tokens = std::make_unique<std::vector<int32_t>>();
        heap_tokens->resize(n);
        if constexpr (sizeof(int) == sizeof(int32_t))
        {
            std::memcpy(heap_tokens->data(), src, n * sizeof(int32_t));
        }
        else
        {
            for (size_t i = 0; i < n; ++i)
                (*heap_tokens)[i] = static_cast<int32_t>(src[i]);
        }
    }

    void set_tokens_vec(std::vector<int32_t>&& vec)
    {
        if (vec.size() <= kInlineTokens)
        {
            heap_tokens.reset();
            inline_token_count = static_cast<uint8_t>(vec.size());
            if (!vec.empty())
                std::memcpy(inline_tokens, vec.data(), vec.size() * sizeof(int32_t));
            return;
        }
        inline_token_count = 0;
        heap_tokens = std::make_unique<std::vector<int32_t>>(std::move(vec));
    }

    void append_tokens(int32_t const* src, size_t n)
    {
        if (n == 0)
            return;
        if (!heap_tokens)
        {
            size_t const cur = inline_token_count;
            if (cur + n <= kInlineTokens)
            {
                std::memcpy(inline_tokens + cur, src, n * sizeof(int32_t));
                inline_token_count = static_cast<uint8_t>(cur + n);
                return;
            }
            heap_tokens = std::make_unique<std::vector<int32_t>>();
            heap_tokens->reserve(cur + n);
            heap_tokens->insert(heap_tokens->end(), inline_tokens, inline_tokens + cur);
            inline_token_count = 0;
        }
        heap_tokens->insert(heap_tokens->end(), src, src + n);
    }

    RowLogprobs& mutable_logprobs()
    {
        if (!logprobs)
            logprobs = std::make_unique<RowLogprobs>();
        return *logprobs;
    }

    pb::RowExtra& mutable_extra()
    {
        if (!extra)
            extra = std::make_unique<pb::RowExtra>();
        return *extra;
    }
};

static_assert(sizeof(FrameRow) <= 80, "Keep FrameRow compact for hot-path throughput");

// Populate model architecture & tokenizer SHA-256 fingerprint from checkpoint files.
void populate_disk_metadata(EngineStaticInfo& info);

pb::Capabilities build_capabilities(EngineStaticInfo const& info);
pb::SessionLimits default_session_limits();

// Returns true on success (filling `out`), false on rejection (filling `err`).
bool validate_request(pb::Request const& req, EngineStaticInfo const& info, pb::Capabilities const& caps,
    ValidatedRequest& out, RejectError& err);

// Single-pass columnar Frame encoding directly into an existing pb::Frame (MAP-02).
// Consumes `rows` extras, `acks`, and `iter_stats` via move to avoid copies on the hot path.
void encode_frame_into(pb::Frame& f, uint64_t frame_seq, uint64_t iter_first, uint64_t iter_last, uint64_t emit_time_ns,
    std::vector<FrameRow>& rows, std::vector<pb::SubmitAck>& acks, std::vector<pb::IterationStats>& iter_stats);

pb::Frame encode_frame(uint64_t frame_seq, uint64_t iter_first, uint64_t iter_last, uint64_t emit_time_ns,
    std::vector<FrameRow> const& rows, std::vector<pb::SubmitAck> const& acks,
    std::vector<pb::IterationStats> const& iter_stats);

// Fold `nxt` into `dst` in place for the same (handle, seq) during backlog merging (M-2).
void merge_row_into(FrameRow& dst, FrameRow&& nxt);
FrameRow merge_rows_same_handle(FrameRow const& prev, FrameRow const& nxt);

inline size_t estimate_row_bytes(FrameRow const& row)
{
    size_t sz = 64 + row.token_count() * 4;
    if (row.logprobs != nullptr && row.logprobs->has_token_logprobs)
    {
        sz += row.logprobs->sampled.size() * 4;
        for (auto const& c : row.logprobs->topk)
            sz += 4 + c.size() * 8;
    }
    if (row.extra != nullptr)
        sz += row.extra->ByteSizeLong();
    return sz;
}

pb::IterationStats to_iteration_stats_pb(EngineStats const& st, EngineStaticInfo const& info, uint64_t wall_ms = 0);

} // namespace glm::serve_engine
