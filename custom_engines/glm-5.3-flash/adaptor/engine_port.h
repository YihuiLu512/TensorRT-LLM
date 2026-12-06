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

// Pure C++ engine backend interface for GLM-5.3-Flash Protocol-1 (trtllm.engine.v1 v1.1).
// Directly adapts either glm::Engine (GPU, statically linked glm5_core) or glm::MockG1Engine
// (CPU-only tests) with zero Python, zero GIL, and zero C ABI.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifdef GLM_SERVE_ENGINE_HOST_ONLY
#include "config.h"

namespace glm
{
struct SamplingConfig
{
    int max_tokens = 16;
    float temperature = 1.f;
    float top_p = 1.f;
    int top_k = 0;
    float min_p = 0.f;
    int64_t seed = -1;
    float repetition_penalty = 1.f;
    float presence_penalty = 0.f;
    float frequency_penalty = 0.f;
    std::vector<int> stop_token_ids;
    bool ignore_eos = false;
    int min_tokens = 0;
    int logprobs = -1;
};

struct Response
{
    int64_t request_id = 0;
    std::vector<int> token_ids;
    std::vector<std::vector<std::pair<int, float>>> logprobs;
    bool finished = false;
    std::string finish_reason;
    int stop_token_id = -1;
    int num_prompt_tokens = 0;
    int num_generated_tokens = 0;
    int num_cached_tokens = 0;
    std::string error;
};

struct EngineStats
{
    int64_t iter = 0;
    int num_active = 0;
    int num_waiting = 0;
    int num_ctx_tokens = 0;
    int num_gen_tokens = 0;
    double iter_latency_ms = 0;
    int free_pages = 0;
    int total_pages = 0;
    int num_draft_tokens = 0;
    int num_accepted_tokens = 0;
    int num_ctx_requests = 0;
    int num_gen_requests = 0;
    int64_t timestamp_us = 0;
    int64_t reused_pages = 0, missed_pages = 0, alloc_new_pages = 0;
    int64_t iter_offload_blocks = 0, iter_onboard_blocks = 0, iter_offload_bytes = 0, iter_onboard_bytes = 0;
    double sched_ms = 0, post_ms = 0;

    struct DpRank
    {
        int gen_requests = 0, ctx_tokens = 0, ctx_requests = 0;
        int graph_batch = 0, tokens = 0;
        int64_t gen_ctx_sum = 0;
        int gen_ctx_max = 0;
    };

    std::vector<DpRank> dp_ranks;
};
} // namespace glm
#else
#include "engine.h"
#endif

namespace glm::serve_engine
{

struct EngineStaticInfo
{
    std::string model_id;
    std::string served_model_name;
    std::string model_dir;
    std::string tokenizer_dir;
    std::string instance_id;
    std::string engine_build;
    std::string host_build;
    std::string architecture;
    std::string reasoning_parser;
    std::string tool_call_parser;
    int vocab_size = 154880;
    int tokenizer_vocab_size
        = 0; // CAP-02 TokenizerFingerprint.vocab_size (from tokenizer.json; falls back to vocab_size)
    int max_seq_len = 8192;
    int max_num_tokens = 8192;
    int max_batch_size = 256;
    int tp_size = 1;
    int dp_size = 1;
    int moe_ep_size = 1;
    int total_pages = 0;
    int host_pages = 0;
    int tokens_per_block = 64;
    int mtp_num_draft_tokens = 0;
    bool enable_chunked_prefill = true;
    bool enable_block_reuse = false;
    bool enable_attention_dp = false;
    bool supports_logprobs = true;
    std::vector<int> eos_token_ids;
    int bos_token_id = -1;
    int pad_token_id = -1;
    int tokenizer_bos_token_id = -1;
    std::vector<int> tokenizer_eos_token_ids;
    std::string tokenizer_files_sha256; // 32-byte raw SHA-256 (empty if unavailable)
    std::string kv_hash_algo = "v1_block_key";
    double model_load_ms = 0.0;
};

class EnginePort
{
public:
    virtual ~EnginePort() = default;
    virtual void start() = 0;
    virtual void shutdown() = 0;
    virtual void add_request(int64_t id, std::vector<int> prompt, SamplingConfig params) = 0;
    virtual void abort_request(int64_t id) = 0;
    virtual std::vector<Response> get_responses(int timeout_ms) = 0;
    virtual std::vector<EngineStats> drain_stats() = 0;
    virtual std::string fatal_error() const = 0;

    virtual bool has_fatal_error() const
    {
        return !fatal_error().empty();
    }

    virtual EngineStaticInfo static_info() const = 0;
};

// Direct C++ template wrapper over glm::Engine or glm::MockG1Engine.
template <typename Impl>
class DirectEnginePort final : public EnginePort
{
public:
    DirectEnginePort(std::unique_ptr<Impl> impl, EngineStaticInfo info)
        : impl_(std::move(impl))
        , info_(std::move(info))
    {
    }

    void start() override
    {
        impl_->start();
        refresh_post_start();
    }

    void shutdown() override
    {
        impl_->shutdown();
    }

    void add_request(int64_t id, std::vector<int> prompt, SamplingConfig params) override
    {
        impl_->add_request(id, std::move(prompt), std::move(params));
    }

    void abort_request(int64_t id) override
    {
        impl_->abort_request(id);
    }

    std::vector<Response> get_responses(int timeout_ms) override
    {
        return impl_->get_responses(timeout_ms);
    }

    std::vector<EngineStats> drain_stats() override
    {
        return impl_->drain_stats();
    }

    std::string fatal_error() const override
    {
        return impl_->fatal_error();
    }

    bool has_fatal_error() const override
    {
        if constexpr (requires(Impl const& e) { e.has_fatal_error(); })
        {
            return impl_->has_fatal_error();
        }
        else
        {
            return !impl_->fatal_error().empty();
        }
    }

    EngineStaticInfo static_info() const override
    {
        return info_;
    }

    Impl* raw()
    {
        return impl_.get();
    }

private:
    void refresh_post_start()
    {
        info_.vocab_size = impl_->model_config().vocab;
        info_.max_seq_len = impl_->max_seq_len();
        info_.max_num_tokens = impl_->max_num_tokens();
        info_.max_batch_size = impl_->max_batch_size();
        info_.tp_size = impl_->tp_size();
        info_.dp_size = impl_->dp_size();
        info_.moe_ep_size = impl_->moe_ep_size();
        info_.total_pages = impl_->total_pages();
        info_.host_pages = impl_->host_pages();
        info_.enable_block_reuse = impl_->block_reuse();
        info_.mtp_num_draft_tokens = impl_->mtp_num_draft_tokens();
        if (info_.eos_token_ids.empty())
        {
            info_.eos_token_ids = impl_->model_config().eos_ids;
        }
    }

    std::unique_ptr<Impl> impl_;
    EngineStaticInfo info_;
};

} // namespace glm::serve_engine
