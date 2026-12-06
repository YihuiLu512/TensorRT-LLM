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

#include "protocol.h"

#include <openssl/sha.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>

#include "min_tokens.h"
#include "nlohmann/json.hpp"

namespace glm::serve_engine
{

namespace
{

constexpr float kMinSamplingTemperature = 1e-30f;
constexpr uint64_t kInt64SeedSpace = 1ULL << 63;

std::string sha256_file_hex(std::filesystem::path const& p)
{
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs)
        return {};
    SHA256_CTX ctx;
    SHA256_Init(&ctx);
    char buf[65536];
    while (ifs.good())
    {
        ifs.read(buf, sizeof(buf));
        std::streamsize n = ifs.gcount();
        if (n > 0)
            SHA256_Update(&ctx, buf, static_cast<size_t>(n));
    }
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256_Final(hash, &ctx);
    static char const kHex[] = "0123456789abcdef";
    std::string out(SHA256_DIGEST_LENGTH * 2, '\0');
    for (size_t i = 0; i < SHA256_DIGEST_LENGTH; ++i)
    {
        out[2 * i] = kHex[hash[i] >> 4];
        out[2 * i + 1] = kHex[hash[i] & 0xF];
    }
    return out;
}

void collect_int_ids(nlohmann::json const& j, std::set<int>& out)
{
    if (j.is_number_integer())
    {
        out.insert(j.get<int>());
    }
    else if (j.is_array())
    {
        for (auto const& el : j)
        {
            if (el.is_number_integer())
                out.insert(el.get<int>());
        }
    }
}

void resolve_token_field(
    nlohmann::json const& field, std::unordered_map<std::string, int> const& token_to_id, std::set<int>& out)
{
    if (field.is_null())
        return;
    if (field.is_number_integer())
    {
        out.insert(field.get<int>());
    }
    else if (field.is_string())
    {
        auto it = token_to_id.find(field.get<std::string>());
        if (it != token_to_id.end())
            out.insert(it->second);
    }
    else if (field.is_object() && field.contains("content") && field["content"].is_string())
    {
        auto it = token_to_id.find(field["content"].get<std::string>());
        if (it != token_to_id.end())
            out.insert(it->second);
    }
    else if (field.is_array())
    {
        for (auto const& el : field)
            resolve_token_field(el, token_to_id, out);
    }
}

uint32_t clamp_i64_to_u32(int64_t v)
{
    if (v <= 0)
        return 0;
    int64_t const max_u32 = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    return static_cast<uint32_t>(std::min<int64_t>(v, max_u32));
}

template <typename T>
inline void put_le(char*& dst, T val)
{
    if constexpr (std::endian::native == std::endian::little)
    {
        std::memcpy(dst, &val, sizeof(T));
        dst += sizeof(T);
    }
    else
    {
        unsigned char raw[sizeof(T)];
        std::memcpy(raw, &val, sizeof(T));
        for (size_t i = 0; i < sizeof(T); ++i)
            dst[i] = static_cast<char>(raw[sizeof(T) - 1 - i]);
        dst += sizeof(T);
    }
}

template <typename T>
inline void put_le_span(char*& dst, T const* src, size_t count)
{
    if (count == 0)
        return;
    if constexpr (std::endian::native == std::endian::little)
    {
        size_t const bytes = count * sizeof(T);
        std::memcpy(dst, src, bytes);
        dst += bytes;
    }
    else
    {
        for (size_t i = 0; i < count; ++i)
            put_le<T>(dst, src[i]);
    }
}

bool set_invalid(RejectError& err, std::string field, std::string msg)
{
    err.code = pb::ERROR_CODE_INVALID_ARGUMENT;
    err.field = std::move(field);
    err.message = std::move(msg);
    err.retry_scope = pb::RETRY_SCOPE_NONE;
    return false;
}

bool set_unsupported(RejectError& err, std::string field, std::string msg)
{
    err.code = pb::ERROR_CODE_UNSUPPORTED;
    err.field = std::move(field);
    err.message = std::move(msg) + " (not supported by " + kEngineName + ")";
    err.retry_scope = pb::RETRY_SCOPE_NONE;
    return false;
}

bool set_context_too_long(RejectError& err, std::string msg)
{
    err.code = pb::ERROR_CODE_CONTEXT_TOO_LONG;
    err.field = "prompt_tokens";
    err.message = std::move(msg);
    err.retry_scope = pb::RETRY_SCOPE_NONE;
    return false;
}

bool check_float_domain(std::string const& field, float val, pb::FloatParamDomain const& dom, RejectError& err)
{
    if (!std::isfinite(val))
    {
        return set_invalid(err, field, field + " must be a finite 32-bit float");
    }
    switch (dom.kind())
    {
    case pb::PARAM_DOMAIN_KIND_UNSUPPORTED: return set_unsupported(err, field, field + " is unsupported");
    case pb::PARAM_DOMAIN_KIND_ANY: return true;
    case pb::PARAM_DOMAIN_KIND_VALUES:
    case pb::PARAM_DOMAIN_KIND_NO_EFFECT_ONLY:
    {
        if (dom.values_size() > 0)
        {
            for (float v : dom.values())
            {
                if (val == v)
                    return true;
            }
        }
        else if (dom.has_default_value() && val == dom.default_value())
        {
            return true;
        }
        return set_unsupported(err, field, field + "=" + std::to_string(val) + " is not accepted");
    }
    case pb::PARAM_DOMAIN_KIND_RANGE:
    {
        if (dom.has_min_value())
        {
            if (dom.min_exclusive() ? (val <= dom.min_value()) : (val < dom.min_value()))
            {
                return set_unsupported(err, field, field + " below allowed range");
            }
        }
        if (dom.has_max_value())
        {
            if (dom.max_exclusive() ? (val >= dom.max_value()) : (val > dom.max_value()))
            {
                return set_unsupported(err, field, field + " above allowed range");
            }
        }
        return true;
    }
    default: return set_unsupported(err, field, field + " has unknown domain");
    }
}

uint64_t wall_ms_now()
{
    auto now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

uint64_t mono_ns_now()
{
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

} // namespace

void populate_disk_metadata(EngineStaticInfo& info)
{
    namespace fs = std::filesystem;
    if (!info.model_dir.empty())
    {
        fs::path cfg_path = fs::path(info.model_dir) / "config.json";
        if (fs::is_regular_file(cfg_path))
        {
            try
            {
                std::ifstream ifs(cfg_path);
                auto j = nlohmann::json::parse(ifs);
                if (j.is_object())
                {
                    nlohmann::json const* text_cfg = nullptr;
                    if (j.contains("text_config") && j["text_config"].is_object())
                    {
                        text_cfg = &j["text_config"];
                    }
                    if (info.architecture.empty())
                    {
                        if (j.contains("architectures") && j["architectures"].is_array() && !j["architectures"].empty()
                            && j["architectures"][0].is_string())
                        {
                            info.architecture = j["architectures"][0].get<std::string>();
                        }
                        else if (j.contains("model_type") && j["model_type"].is_string())
                        {
                            info.architecture = j["model_type"].get<std::string>();
                        }
                        else if (text_cfg != nullptr && text_cfg->contains("model_type")
                            && (*text_cfg)["model_type"].is_string())
                        {
                            info.architecture = (*text_cfg)["model_type"].get<std::string>();
                        }
                    }
                    auto read_int_with_fallback = [&](char const* key, int& dst)
                    {
                        if (j.contains(key) && j[key].is_number_integer())
                        {
                            dst = j[key].get<int>();
                        }
                        else if (text_cfg != nullptr && text_cfg->contains(key) && (*text_cfg)[key].is_number_integer())
                        {
                            dst = (*text_cfg)[key].get<int>();
                        }
                    };
                    read_int_with_fallback("bos_token_id", info.bos_token_id);
                    read_int_with_fallback("pad_token_id", info.pad_token_id);
                }
            }
            catch (std::exception const&)
            {
            }
        }
    }

    std::string tok_dir = info.tokenizer_dir.empty() ? info.model_dir : info.tokenizer_dir;
    if (tok_dir.empty())
        return;

    std::set<int> model_eos_set(info.eos_token_ids.begin(), info.eos_token_ids.end());
    std::set<int> gen_eos_set;
    fs::path gen_cfg = fs::path(tok_dir) / "generation_config.json";
    if (!fs::is_regular_file(gen_cfg) && !info.model_dir.empty() && info.model_dir != tok_dir)
    {
        gen_cfg = fs::path(info.model_dir) / "generation_config.json";
    }
    if (fs::is_regular_file(gen_cfg))
    {
        try
        {
            std::ifstream ifs(gen_cfg);
            auto j = nlohmann::json::parse(ifs);
            if (j.is_object() && j.contains("eos_token_id"))
            {
                collect_int_ids(j["eos_token_id"], model_eos_set);
                collect_int_ids(j["eos_token_id"], gen_eos_set);
            }
        }
        catch (std::exception const&)
        {
        }
    }
    info.eos_token_ids.assign(model_eos_set.begin(), model_eos_set.end());

    // Parse tokenizer.json for CAP-02 vocab_size (matching HuggingFace `len(tokenizer)`)
    // and token-string -> id lookup used to resolve tokenizer_config.json bos_token/eos_token.
    std::unordered_map<std::string, int> token_to_id;
    fs::path tok_json = fs::path(tok_dir) / "tokenizer.json";
    if (fs::is_regular_file(tok_json))
    {
        try
        {
            std::ifstream ifs(tok_json);
            auto j = nlohmann::json::parse(ifs);
            if (j.is_object())
            {
                std::set<int> ids;
                if (j.contains("model") && j["model"].is_object() && j["model"].contains("vocab"))
                {
                    auto const& v = j["model"]["vocab"];
                    if (v.is_object())
                    {
                        for (auto it = v.begin(); it != v.end(); ++it)
                        {
                            if (it.value().is_number_integer())
                            {
                                int tid = it.value().get<int>();
                                ids.insert(tid);
                                token_to_id[it.key()] = tid;
                            }
                        }
                    }
                    else if (v.is_array())
                    {
                        for (int idx = 0; idx < static_cast<int>(v.size()); ++idx)
                        {
                            ids.insert(idx);
                            auto const& el = v[static_cast<size_t>(idx)];
                            if (el.is_string())
                            {
                                token_to_id[el.get<std::string>()] = idx;
                            }
                            else if (el.is_array() && !el.empty() && el[0].is_string())
                            {
                                token_to_id[el[0].get<std::string>()] = idx;
                            }
                        }
                    }
                }
                if (j.contains("added_tokens") && j["added_tokens"].is_array())
                {
                    for (auto const& at : j["added_tokens"])
                    {
                        if (at.is_object() && at.contains("id") && at["id"].is_number_integer())
                        {
                            int tid = at["id"].get<int>();
                            ids.insert(tid);
                            if (at.contains("content") && at["content"].is_string())
                            {
                                token_to_id[at["content"].get<std::string>()] = tid;
                            }
                        }
                    }
                }
                if (info.tokenizer_vocab_size <= 0 && !ids.empty())
                {
                    info.tokenizer_vocab_size = static_cast<int>(ids.size());
                }
            }
        }
        catch (std::exception const&)
        {
        }
    }

    // Parse tokenizer_config.json independently from config.json to match frontend
    // `compute_local_tokenizer_fingerprint()` (`hf_tokenizer.bos_token_id` and
    // `hf_tokenizer.eos_token_id` union `generation_config.json:eos_token_id`).
    std::set<int> tok_eos_set = gen_eos_set;
    bool parsed_tokenizer_config = false;
    info.tokenizer_bos_token_id = -1;
    fs::path tok_cfg = fs::path(tok_dir) / "tokenizer_config.json";
    if (fs::is_regular_file(tok_cfg))
    {
        try
        {
            std::ifstream ifs(tok_cfg);
            auto j = nlohmann::json::parse(ifs);
            if (j.is_object())
            {
                parsed_tokenizer_config = true;
                if (j.contains("added_tokens_decoder") && j["added_tokens_decoder"].is_object())
                {
                    for (auto it = j["added_tokens_decoder"].begin(); it != j["added_tokens_decoder"].end(); ++it)
                    {
                        if (it.value().is_object() && it.value().contains("content")
                            && it.value()["content"].is_string())
                        {
                            try
                            {
                                int tid = std::stoi(it.key());
                                token_to_id.emplace(it.value()["content"].get<std::string>(), tid);
                            }
                            catch (std::exception const&)
                            {
                            }
                        }
                    }
                }
                std::set<int> bos_ids;
                if (j.contains("bos_token_id") && j["bos_token_id"].is_number_integer())
                {
                    bos_ids.insert(j["bos_token_id"].get<int>());
                }
                else if (j.contains("bos_token"))
                {
                    resolve_token_field(j["bos_token"], token_to_id, bos_ids);
                }
                if (!bos_ids.empty())
                {
                    info.tokenizer_bos_token_id = *bos_ids.begin();
                }
                if (j.contains("eos_token_id"))
                {
                    collect_int_ids(j["eos_token_id"], tok_eos_set);
                }
                if (j.contains("eos_token"))
                {
                    resolve_token_field(j["eos_token"], token_to_id, tok_eos_set);
                }
            }
        }
        catch (std::exception const&)
        {
        }
    }
    if (!tok_eos_set.empty())
    {
        info.tokenizer_eos_token_ids.assign(tok_eos_set.begin(), tok_eos_set.end());
    }
    else if (!parsed_tokenizer_config)
    {
        info.tokenizer_eos_token_ids = info.eos_token_ids;
    }
    else
    {
        info.tokenizer_eos_token_ids.clear();
    }

    static char const* kHashedFiles[] = {
        "chat_template.jinja",
        "chat_template.json",
        "tokenizer.json",
        "tokenizer_config.json",
    };
    std::map<std::string, std::string> hashes;
    for (char const* name : kHashedFiles)
    {
        fs::path p = fs::path(tok_dir) / name;
        if (fs::is_regular_file(p))
        {
            std::string h = sha256_file_hex(p);
            if (!h.empty())
                hashes[name] = std::move(h);
        }
    }
    if (!hashes.empty())
    {
        SHA256_CTX agg;
        SHA256_Init(&agg);
        for (auto const& [name, hex] : hashes)
        {
            SHA256_Update(&agg, name.data(), name.size());
            char nul = '\0';
            SHA256_Update(&agg, &nul, 1);
            SHA256_Update(&agg, hex.data(), hex.size());
            char nl = '\n';
            SHA256_Update(&agg, &nl, 1);
        }
        unsigned char digest[SHA256_DIGEST_LENGTH];
        SHA256_Final(digest, &agg);
        info.tokenizer_files_sha256.assign(reinterpret_cast<char const*>(digest), SHA256_DIGEST_LENGTH);
    }
}

pb::Capabilities build_capabilities(EngineStaticInfo const& info)
{
    pb::Capabilities caps;
    int const dp = std::max(1, info.dp_size);
    int const tp = std::max(1, info.tp_size);
    int const ep = std::max(1, info.moe_ep_size);

    // CAP-01 ModelCapabilities
    auto* m = caps.mutable_model();
    m->set_name(info.model_id);
    const std::string served = info.served_model_name.empty() ? info.model_id : info.served_model_name;
    m->add_served_names(served);
    if (!info.model_id.empty() && info.model_id != served)
    {
        m->add_served_names(info.model_id);
    }
    m->set_architecture(info.architecture);
    m->set_engine_name(kEngineName);
    m->set_engine_build(info.engine_build);
    m->set_vocab_size(static_cast<uint32_t>(info.vocab_size));
    m->set_is_encoder_decoder(false);
    m->set_max_seq_len(static_cast<uint32_t>(info.max_seq_len));
    m->set_max_num_tokens(static_cast<uint32_t>(info.max_num_tokens));
    m->set_max_batch_size(static_cast<uint32_t>(info.max_batch_size * dp));
    m->set_chunked_prefill(info.enable_chunked_prefill);
    for (int eos : info.eos_token_ids)
        m->add_eos_token_ids(eos);
    m->set_stream_interval(1);
    if (info.bos_token_id >= 0)
        m->set_bos_token_id(info.bos_token_id);
    if (info.pad_token_id >= 0)
        m->set_pad_token_id(info.pad_token_id);
    if (!info.reasoning_parser.empty())
        m->set_reasoning_parser(info.reasoning_parser);
    if (!info.tool_call_parser.empty())
        m->set_tool_call_parser(info.tool_call_parser);

    // CAP-02 TokenizerFingerprint
    auto* tok = caps.mutable_tokenizer();
    int const tok_vocab = info.tokenizer_vocab_size > 0 ? info.tokenizer_vocab_size : info.vocab_size;
    tok->set_vocab_size(static_cast<uint32_t>(tok_vocab));
    auto const& fp_eos = (!info.tokenizer_eos_token_ids.empty() || !info.tokenizer_files_sha256.empty())
        ? info.tokenizer_eos_token_ids
        : info.eos_token_ids;
    for (int eos : fp_eos)
        tok->add_eos_token_ids(eos);
    if (!info.tokenizer_files_sha256.empty())
        tok->set_files_sha256(info.tokenizer_files_sha256);
    if (info.tokenizer_bos_token_id >= 0)
        tok->set_bos_token_id(info.tokenizer_bos_token_id);

    // CAP-03 SamplingCapabilities
    auto* sc = caps.mutable_sampling();
    sc->set_max_num_sequences(1);
    sc->mutable_temperature()->set_kind(pb::PARAM_DOMAIN_KIND_RANGE);
    sc->mutable_temperature()->set_min_value(0.0f);
    sc->mutable_temperature()->set_max_value(std::numeric_limits<float>::max());
    sc->mutable_temperature()->set_default_value(1.0f);

    sc->mutable_top_k()->set_kind(pb::PARAM_DOMAIN_KIND_RANGE);
    sc->mutable_top_k()->set_min_value(0);
    sc->mutable_top_k()->set_max_value(static_cast<uint32_t>(std::numeric_limits<int32_t>::max()));
    sc->mutable_top_k()->set_default_value(0);

    sc->mutable_top_p()->set_kind(pb::PARAM_DOMAIN_KIND_RANGE);
    sc->mutable_top_p()->set_min_value(0.0f);
    sc->mutable_top_p()->set_max_value(1.0f);
    sc->mutable_top_p()->set_min_exclusive(true);
    sc->mutable_top_p()->set_default_value(1.0f);

    sc->mutable_top_p_decay()->set_kind(pb::PARAM_DOMAIN_KIND_UNSUPPORTED);
    sc->mutable_top_p_min()->set_kind(pb::PARAM_DOMAIN_KIND_UNSUPPORTED);
    sc->mutable_top_p_reset_ids()->set_kind(pb::PARAM_DOMAIN_KIND_UNSUPPORTED);

    sc->mutable_min_p()->set_kind(pb::PARAM_DOMAIN_KIND_RANGE);
    sc->mutable_min_p()->set_min_value(0.0f);
    sc->mutable_min_p()->set_max_value(1.0f);
    sc->mutable_min_p()->set_default_value(0.0f);

    sc->mutable_seed()->set_kind(pb::PARAM_DOMAIN_KIND_ANY);
    sc->set_seed_scope(pb::SEED_SCOPE_BATCH_DEPENDENT);

    sc->mutable_repetition_penalty()->set_kind(pb::PARAM_DOMAIN_KIND_NO_EFFECT_ONLY);
    sc->mutable_repetition_penalty()->add_values(1.0f);
    sc->mutable_repetition_penalty()->set_default_value(1.0f);

    sc->mutable_presence_penalty()->set_kind(pb::PARAM_DOMAIN_KIND_NO_EFFECT_ONLY);
    sc->mutable_presence_penalty()->add_values(0.0f);
    sc->mutable_presence_penalty()->set_default_value(0.0f);

    sc->mutable_frequency_penalty()->set_kind(pb::PARAM_DOMAIN_KIND_NO_EFFECT_ONLY);
    sc->mutable_frequency_penalty()->add_values(0.0f);
    sc->mutable_frequency_penalty()->set_default_value(0.0f);

    sc->mutable_prompt_ignore_length()->set_kind(pb::PARAM_DOMAIN_KIND_UNSUPPORTED);
    sc->mutable_no_repeat_ngram_size()->set_kind(pb::PARAM_DOMAIN_KIND_UNSUPPORTED);
    sc->mutable_logit_bias()->set_supported(false);
    sc->mutable_logit_bias()->set_max_entries(0);

    // CAP-04 BeamCapabilities
    auto* bc = caps.mutable_beam();
    bc->set_max_beam_width(1);
    bc->mutable_beam_width()->set_kind(pb::PARAM_DOMAIN_KIND_VALUES);
    bc->mutable_beam_width()->add_values(1);
    bc->mutable_beam_width()->set_default_value(1);
    bc->set_width_array(false);
    bc->mutable_length_penalty()->set_kind(pb::PARAM_DOMAIN_KIND_UNSUPPORTED);
    bc->mutable_early_stopping()->set_kind(pb::PARAM_DOMAIN_KIND_UNSUPPORTED);
    bc->mutable_diversity_rate()->set_kind(pb::PARAM_DOMAIN_KIND_UNSUPPORTED);

    // CAP-05 StopCapabilities
    auto* st = caps.mutable_stop();
    st->mutable_min_tokens()->set_kind(pb::PARAM_DOMAIN_KIND_RANGE);
    st->mutable_min_tokens()->set_min_value(0);
    st->mutable_min_tokens()->set_default_value(0);
    st->set_max_sequences(kMaxStopSequences);
    st->set_max_sequence_len(kMaxStopSequenceLen);
    st->set_bad_sequences(false);

    // CAP-06 LogprobsCapabilities
    auto* lp = caps.mutable_logprobs();
    lp->set_rank(false);
    lp->mutable_prompt()->set_supported(false);
    if (info.supports_logprobs)
    {
        lp->set_max_top_k(kEngineMaxTopLogprobs);
        lp->add_modes(pb::LOGPROBS_MODE_RAW);
    }

    // CAP-07 OutputTensorCapabilities (none)
    caps.mutable_outputs();

    // CAP-08 MetricsCapabilities
    auto* met = caps.mutable_metrics();
    met->set_perf(true);
    met->set_time_breakdown(false);
    met->set_decoding_stats(true);
    met->set_forced_perf(false);
    met->set_iteration_stats(true);
    met->set_iteration_stats_max(kIterationStatsMax);
    met->set_request_stats(false);

    // CAP-09..13 (unsupported)
    caps.mutable_proc();
    caps.mutable_guided();
    caps.mutable_lora();
    caps.mutable_mm();
    caps.mutable_sched();

    // CAP-14 KvCapabilities
    auto* kv = caps.mutable_kv();
    kv->set_tokens_per_block(static_cast<uint32_t>(info.tokens_per_block));
    kv->set_total_blocks(static_cast<uint32_t>(info.total_pages * dp));
    kv->set_host_blocks(static_cast<uint32_t>(std::max(0, info.host_pages) * dp));
    kv->set_block_reuse(info.enable_block_reuse);
    kv->set_hash_algo(info.kv_hash_algo);
    kv->mutable_events()->set_mode(pb::KV_EVENTS_MODE_NONE);
    kv->set_cache_salt(false);
    kv->set_retention(false);
    kv->mutable_hints();

    // CAP-15 DisaggCapabilities (aggregated only)
    auto* dg = caps.mutable_disagg();
    dg->set_instance_id(info.instance_id);
    dg->add_phases(pb::PHASE_AGGREGATED);
    dg->set_supports_release(false);
    dg->set_max_beam_width(1);
    dg->set_max_num_sequences(1);
    dg->mutable_integrity()->set_scheme(pb::INTEGRITY_SCHEME_NONE);

    // CAP-16 ParallelCapabilities
    auto* par = caps.mutable_parallel();
    par->set_tp(static_cast<uint32_t>(tp));
    par->set_pp(1);
    par->set_cp(1);
    par->set_ep(static_cast<uint32_t>(ep));
    par->set_attention_dp_size(static_cast<uint32_t>(dp));
    par->set_attention_dp_enabled(info.enable_attention_dp || dp > 1);

    // CAP-17..20
    caps.mutable_tensor();
    caps.mutable_trace();
    caps.mutable_admin();
    caps.mutable_ext();

    // CAP-21 SpeculativeCapabilities
    auto* spec = caps.mutable_spec();
    if (info.mtp_num_draft_tokens > 0)
    {
        spec->set_mode(pb::SPECULATIVE_MODE_ONE_MODEL);
        spec->set_max_draft_len(static_cast<uint32_t>(info.mtp_num_draft_tokens));
    }
    else
    {
        spec->set_mode(pb::SPECULATIVE_MODE_NONE);
        spec->set_max_draft_len(0);
    }

    return caps;
}

pb::SessionLimits default_session_limits()
{
    pb::SessionLimits lim;
    lim.set_max_rows_per_frame(1024);
    lim.set_max_frame_bytes(16 * 1024 * 1024);
    lim.set_max_inflight_requests(4096);
    lim.set_max_submit_batch(512);
    lim.set_max_submit_bytes(32 * 1024 * 1024);
    lim.set_max_request_bytes(8 * 1024 * 1024);
    lim.set_max_inline_tensor_bytes(0);
    lim.set_progress_interval_frames(16);
    lim.set_merge_unconsumed_frames(8);
    lim.set_merge_unconsumed_bytes(4 * 1024 * 1024);
    lim.set_session_soft_unconsumed_bytes(32 * 1024 * 1024);
    lim.set_session_hard_unconsumed_bytes(64 * 1024 * 1024);
    lim.set_session_stall_timeout_ms(30000);
    lim.set_session_blob_quota_bytes(0);
    lim.set_progress_interval_ms(1000);
    return lim;
}

bool validate_request(pb::Request const& req, EngineStaticInfo const& info, pb::Capabilities const& caps,
    ValidatedRequest& out, RejectError& err)
{
    out = ValidatedRequest{};
    if (!req.has_handle())
    {
        return set_invalid(err, "handle", "request.handle is required");
    }
    out.handle = req.handle();
    if (req.request_id().size() > kMaxRequestIdBytes)
    {
        return set_invalid(err, "request_id", "request_id UTF-8 length exceeds 128 bytes");
    }

    // REQ-05 phase
    pb::Phase phase = req.phase();
    if (phase != pb::PHASE_AGGREGATED && phase != pb::PHASE_CONTEXT_ONLY && phase != pb::PHASE_GENERATION_ONLY)
    {
        return set_unsupported(err, "phase", "unknown phase enum value");
    }
    bool const is_disagg = (phase == pb::PHASE_CONTEXT_ONLY || phase == pb::PHASE_GENERATION_ONLY);
    bool const disagg_available = caps.has_disagg() && !caps.disagg().transfer_backend().empty();
    if (is_disagg && !disagg_available)
    {
        err.code = pb::ERROR_CODE_DISAGG_UNAVAILABLE;
        err.field = "phase";
        err.message = "engine has no KV cache transceiver configured for disaggregated requests";
        err.retry_scope = pb::RETRY_SCOPE_NONE;
        return false;
    }
    bool phase_ok = false;
    for (int p : caps.disagg().phases())
    {
        if (p == static_cast<int>(phase))
        {
            phase_ok = true;
            break;
        }
    }
    if (!phase_ok)
    {
        err.code = pb::ERROR_CODE_PHASE_NOT_SUPPORTED;
        err.field = "phase";
        err.message = "phase is not in declared phases";
        err.retry_scope = pb::RETRY_SCOPE_NONE;
        return false;
    }

    // REQ-70..73 disagg forbidden for AGGREGATED
    if (req.has_disagg())
    {
        auto const& d = req.disagg();
        if (d.has_request_id() || d.schedule_style() != pb::SCHEDULE_STYLE_UNSPECIFIED || d.has_handoff()
            || d.has_prefill_usage())
        {
            return set_invalid(err, "disagg", "disagg fields must not be set for PHASE_AGGREGATED");
        }
    }

    // REQ-03 prompt_tokens
    int const prompt_n = req.prompt_tokens_size();
    if (prompt_n == 0)
    {
        return set_invalid(err, "prompt_tokens", "prompt_tokens must not be empty");
    }
    if (prompt_n >= info.max_seq_len)
    {
        return set_context_too_long(err, "prompt length meets or exceeds max_seq_len");
    }
    if (!info.enable_chunked_prefill && prompt_n > info.max_num_tokens)
    {
        return set_context_too_long(err, "prompt exceeds max_num_tokens while chunked prefill is disabled");
    }
    out.prompt_len = static_cast<uint32_t>(prompt_n);
    out.prompt_tokens.resize(static_cast<size_t>(prompt_n));
    auto const* src_prompt = req.prompt_tokens().data();
    int* dst_prompt = out.prompt_tokens.data();
    int const vocab_lim = info.vocab_size;
    for (int i = 0; i < prompt_n; ++i)
    {
        int32_t const t = src_prompt[i];
        if (t < 0 || t >= vocab_lim)
        {
            return set_invalid(err, "prompt_tokens", "prompt_tokens contains token out of vocabulary range");
        }
        dst_prompt[i] = static_cast<int>(t);
    }

    // REQ-04, 06, 07, 10..17, 52..55, 60..68
    if (req.encoder_input_tokens_size() > 0)
    {
        return set_unsupported(err, "encoder_input_tokens", "encoder-decoder is not supported");
    }
    out.streaming = req.streaming();
    if (req.has_queue_age_us())
    {
        return set_unsupported(err, "queue_age_us", "queue_age_us is not supported");
    }
    if (req.has_mm())
    {
        auto const& mm = req.mm();
        if (mm.mode() != pb::MULTIMODAL_MODE_NONE || mm.media_size() > 0 || mm.items_size() > 0
            || mm.model_inputs_size() > 0 || mm.embeddings_size() > 0 || mm.has_item_metadata()
            || (mm.has_io_options() && (!mm.io_options().ext_namespace().empty() || mm.io_options().entries_size() > 0))
            || (mm.has_processor_options()
                && (!mm.processor_options().ext_namespace().empty() || mm.processor_options().entries_size() > 0)))
        {
            return set_unsupported(err, "mm", "multimodal inputs are not supported");
        }
    }
    if (req.logits_processors_size() > 0)
    {
        return set_unsupported(err, "logits_processors", "logits_processors is not supported");
    }
    if (req.has_guided() && req.guided().kind_case() != pb::GuidedDecoding::KIND_NOT_SET)
    {
        return set_unsupported(err, "guided", "guided decoding is not supported");
    }
    if (req.has_lora())
    {
        return set_unsupported(err, "lora", "LoRA adapters are not supported");
    }
    if (req.has_sched())
    {
        auto const& sc = req.sched();
        if (sc.has_priority())
            return set_unsupported(err, "sched.priority", "priority unsupported");
        if (sc.has_attention_dp_rank())
            return set_unsupported(err, "sched.attention_dp_rank", "attention_dp_rank unsupported");
        if (sc.has_attention_dp_relax())
            return set_unsupported(err, "sched.attention_dp_relax", "attention_dp_relax unsupported");
        if (sc.agent_hierarchy_size() > 0)
            return set_unsupported(err, "sched.agent_hierarchy", "agent_hierarchy unsupported");
        if (sc.has_subagent_affinity_id())
            return set_unsupported(err, "sched.subagent_affinity_id", "subagent_affinity_id unsupported");
        if (sc.has_conversation_id())
            return set_unsupported(err, "sched.conversation_id", "conversation_id unsupported");
    }
    if (req.has_kv())
    {
        auto const& kv = req.kv();
        if (kv.has_cache_salt())
            return set_unsupported(err, "kv.cache_salt", "cache_salt unsupported");
        if (kv.has_retention())
            return set_unsupported(err, "kv.retention", "retention unsupported");
        if (kv.has_hints())
            return set_unsupported(err, "kv.hints", "hints unsupported");
    }

    // REQ-20..35 sampling
    SamplingConfig& sp = out.sampling;
    if (req.has_sampling())
    {
        auto const& s = req.sampling();
        auto const& sc = caps.sampling();
        bool const use_beam_search = s.has_use_beam_search() && s.use_beam_search();
        if (s.num_sequences() > 1 && (s.beam_width() > 1 || use_beam_search))
        {
            return set_invalid(err, use_beam_search ? "sampling.use_beam_search" : "sampling.num_sequences",
                "sampling.num_sequences must be 1 when beam search is enabled");
        }
        if (use_beam_search)
        {
            return set_unsupported(err, "sampling.use_beam_search", "use_beam_search unsupported");
        }
        if (s.num_sequences() > 1)
        {
            return set_unsupported(err, "sampling.num_sequences", "num_sequences > 1 unsupported");
        }
        if (s.beam_width() > 1)
        {
            return set_unsupported(err, "sampling.beam_width", "beam_width > 1 unsupported");
        }
        if (s.has_num_return_beams())
        {
            if (s.num_return_beams() == 0)
            {
                return set_invalid(err, "sampling.num_return_beams", "num_return_beams must be >= 1");
            }
            if (s.num_return_beams() > 1)
            {
                return set_unsupported(err, "sampling.num_return_beams", "num_return_beams > 1 unsupported");
            }
        }
        if (s.beam_width_array_size() > 0)
        {
            return set_unsupported(err, "sampling.beam_width_array", "beam_width_array unsupported");
        }
        if (s.has_temperature())
        {
            float t = s.temperature();
            if (!std::isfinite(t) || t < 0.0f)
            {
                return set_invalid(err, "sampling.temperature", "temperature must be finite and >= 0");
            }
            if (!check_float_domain("sampling.temperature", t, sc.temperature(), err))
                return false;
            sp.temperature = (t > 0.0f && t < kMinSamplingTemperature) ? 0.0f : t;
        }
        if (s.has_top_k())
        {
            if (s.top_k() > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))
            {
                return set_invalid(err, "sampling.top_k", "top_k exceeds INT32_MAX");
            }
            sp.top_k = static_cast<int>(s.top_k());
        }
        if (s.has_top_p())
        {
            float p = s.top_p();
            if (!std::isfinite(p) || p <= 0.0f || p > 1.0f)
            {
                return set_invalid(err, "sampling.top_p", "top_p must be in (0, 1]");
            }
            if (!check_float_domain("sampling.top_p", p, sc.top_p(), err))
                return false;
            sp.top_p = p;
        }
        if (s.has_top_p_decay())
            return set_unsupported(err, "sampling.top_p_decay", "unsupported");
        if (s.has_top_p_min())
            return set_unsupported(err, "sampling.top_p_min", "unsupported");
        if (s.has_top_p_reset_ids())
            return set_unsupported(err, "sampling.top_p_reset_ids", "unsupported");
        if (s.has_min_p())
        {
            float mp = s.min_p();
            if (!std::isfinite(mp) || mp < 0.0f || mp > 1.0f)
            {
                return set_invalid(err, "sampling.min_p", "min_p must be in [0, 1]");
            }
            if (!check_float_domain("sampling.min_p", mp, sc.min_p(), err))
                return false;
            sp.min_p = mp;
        }
        if (s.has_seed())
        {
            sp.seed = static_cast<int64_t>(s.seed() % kInt64SeedSpace);
        }
        if (s.has_repetition_penalty())
        {
            if (!check_float_domain(
                    "sampling.repetition_penalty", s.repetition_penalty(), sc.repetition_penalty(), err))
                return false;
            sp.repetition_penalty = s.repetition_penalty();
        }
        if (s.has_presence_penalty())
        {
            if (!check_float_domain("sampling.presence_penalty", s.presence_penalty(), sc.presence_penalty(), err))
                return false;
            sp.presence_penalty = s.presence_penalty();
        }
        if (s.has_frequency_penalty())
        {
            if (!check_float_domain("sampling.frequency_penalty", s.frequency_penalty(), sc.frequency_penalty(), err))
                return false;
            sp.frequency_penalty = s.frequency_penalty();
        }
        if (s.has_prompt_ignore_length())
            return set_unsupported(err, "sampling.prompt_ignore_length", "unsupported");
        if (s.has_no_repeat_ngram_size())
            return set_unsupported(err, "sampling.no_repeat_ngram_size", "unsupported");
        if (s.has_length_penalty())
            return set_unsupported(err, "sampling.length_penalty", "unsupported");
        if (s.has_early_stopping())
            return set_unsupported(err, "sampling.early_stopping", "unsupported");
        if (s.has_beam_search_diversity_rate())
            return set_unsupported(err, "sampling.beam_search_diversity_rate", "unsupported");
        if (s.logit_bias_size() > 0)
            return set_unsupported(err, "sampling.logit_bias", "unsupported");
        if (s.logprobs_mode() != pb::LOGPROBS_MODE_UNSPECIFIED)
        {
            bool mode_ok = false;
            if (caps.has_logprobs())
            {
                for (int m : caps.logprobs().modes())
                {
                    if (m == static_cast<int>(s.logprobs_mode()))
                    {
                        mode_ok = true;
                        break;
                    }
                }
            }
            if (!mode_ok)
            {
                return set_unsupported(err, "sampling.logprobs_mode", "logprobs_mode not supported");
            }
        }
    }

    // REQ-40..46 stop
    if (!req.has_stop() || !req.stop().has_end_id())
    {
        return set_invalid(err, "stop.end_id", "stop.end_id is required");
    }
    auto const& st = req.stop();
    int end_id = static_cast<int>(st.end_id());
    if (end_id < 0 || end_id >= info.vocab_size)
    {
        return set_invalid(err, "stop.end_id", "stop.end_id out of vocabulary range");
    }
    if (st.has_pad_id())
    {
        int pad_id = static_cast<int>(st.pad_id());
        if (pad_id < 0 || pad_id >= info.vocab_size)
        {
            return set_invalid(err, "stop.pad_id", "stop.pad_id out of vocabulary range");
        }
    }
    uint32_t budget = static_cast<uint32_t>(info.max_seq_len - static_cast<int>(out.prompt_tokens.size()));
    if (st.has_max_tokens())
    {
        if (st.max_tokens() == 0)
        {
            return set_invalid(err, "stop.max_tokens", "stop.max_tokens must be >= 1");
        }
        if (st.max_tokens() > budget)
        {
            out.effective_max_tokens = budget;
            out.max_tokens_clamped = true;
        }
        else
        {
            out.effective_max_tokens = st.max_tokens();
        }
    }
    else
    {
        out.effective_max_tokens = budget;
    }
    out.end_id = end_id;
    out.ignore_eos = st.ignore_eos();
    if (st.has_min_tokens())
    {
        if (st.has_max_tokens() && st.min_tokens() > st.max_tokens())
        {
            return set_invalid(err, "stop.min_tokens", "stop.min_tokens exceeds stop.max_tokens");
        }
        out.min_tokens = static_cast<int>(std::min<uint32_t>(st.min_tokens(), budget));
    }
    if (st.bad_sequences_size() > 0)
    {
        return set_unsupported(err, "stop.bad_sequences", "bad_sequences is not supported");
    }
    if (static_cast<uint32_t>(st.sequences_size()) > kMaxStopSequences)
    {
        return set_invalid(err, "stop.sequences", "too many stop.sequences");
    }

    std::vector<int> engine_stop_ids;
    engine_stop_ids.reserve(static_cast<size_t>(st.sequences_size()) + (out.ignore_eos ? 0u : 1u));
    if (!out.ignore_eos)
    {
        engine_stop_ids.push_back(end_id);
    }
    if (st.sequences_size() > 0)
    {
        out.stop_sequences.reserve(static_cast<size_t>(st.sequences_size()));
    }
    for (int i = 0; i < st.sequences_size(); ++i)
    {
        auto const& seq = st.sequences(i);
        if (seq.tokens_size() == 0)
        {
            return set_invalid(err, "stop.sequences", "stop sequence must not be empty");
        }
        if (static_cast<uint32_t>(seq.tokens_size()) > kMaxStopSequenceLen)
        {
            return set_invalid(err, "stop.sequences", "stop sequence exceeds max_sequence_len");
        }
        std::vector<int> toks;
        toks.reserve(static_cast<size_t>(seq.tokens_size()));
        for (int32_t t : seq.tokens())
        {
            if (t < 0 || t >= info.vocab_size)
            {
                return set_invalid(err, "stop.sequences", "stop sequence token out of vocab range");
            }
            toks.push_back(static_cast<int>(t));
        }
        if (toks.size() == 1)
        {
            engine_stop_ids.push_back(toks[0]);
        }
        out.max_stop_seq_len = std::max(out.max_stop_seq_len, toks.size());
        out.stop_sequences.push_back(std::move(toks));
    }
    if (engine_stop_ids.size() > 1)
    {
        std::sort(engine_stop_ids.begin(), engine_stop_ids.end());
        engine_stop_ids.erase(std::unique(engine_stop_ids.begin(), engine_stop_ids.end()), engine_stop_ids.end());
    }
    if (out.min_tokens > 0 && static_cast<int>(engine_stop_ids.size()) > kMaxMinTokensBanIds)
    {
        return set_invalid(err, "stop.min_tokens", "too many masked stop token ids for min_tokens");
    }

    sp.max_tokens = static_cast<int>(out.effective_max_tokens);
    sp.ignore_eos = true; // Protocol-1 controls exact end_id + stop_sequences explicitly
    sp.stop_token_ids = std::move(engine_stop_ids);
    sp.min_tokens = out.min_tokens;

    // REQ-47..51, 56 output
    out.want_perf = caps.metrics().forced_perf();
    if (req.has_output())
    {
        auto const& o = req.output();
        if (o.has_logprobs())
        {
            if (!caps.has_logprobs() || !caps.logprobs().has_max_top_k())
            {
                return set_unsupported(err, "output.logprobs", "output.logprobs is unsupported");
            }
            if (o.logprobs() > caps.logprobs().max_top_k())
            {
                return set_invalid(err, "output.logprobs",
                    "output.logprobs exceeds max_top_k (" + std::to_string(caps.logprobs().max_top_k()) + ")");
            }
            out.want_logprobs = true;
            out.logprobs_top_k = static_cast<int>(o.logprobs());
            sp.logprobs = out.logprobs_top_k;
        }
        if (o.has_logprob_rank() && o.logprob_rank() && !caps.logprobs().rank())
        {
            return set_unsupported(err, "output.logprob_rank", "logprob_rank unsupported");
        }
        if (o.has_prompt_logprobs())
        {
            return set_unsupported(err, "output.prompt_logprobs", "prompt_logprobs unsupported");
        }
        if (o.has_prompt_logprob_rank() && o.prompt_logprob_rank() && !caps.logprobs().rank())
        {
            return set_unsupported(err, "output.prompt_logprob_rank", "prompt_logprob_rank unsupported");
        }
        if (o.has_tensors())
        {
            auto const& t = o.tensors();
            if (t.context_logits() || t.generation_logits() || t.encoder_output() || t.routed_experts()
                || t.additional_context_size() > 0 || t.additional_generation_size() > 0)
            {
                return set_unsupported(err, "output.tensors", "output tensors unsupported");
            }
        }
        if (o.has_metrics())
        {
            if (o.metrics().perf())
                out.want_perf = true;
            if (o.metrics().time_breakdown())
            {
                return set_unsupported(err, "output.metrics.time_breakdown", "time_breakdown unsupported");
            }
            if (o.metrics().decoding_stats())
                out.want_decoding_stats = true;
        }
        if (o.return_expanded_prompt())
        {
            return set_unsupported(err, "output.return_expanded_prompt", "return_expanded_prompt unsupported");
        }
    }
    return true;
}

namespace
{

template <typename RowVec, bool MoveExtras>
void encode_frame_rows_impl(pb::Frame& f, RowVec& rows)
{
    if (rows.empty())
    {
        return;
    }

    bool any_seq = false, any_stop = false, any_replace = false, any_cum_lp = false;
    bool any_dec_iter = false, any_cached = false, any_extra = false, any_lp = false;
    bool any_topk = false;
    size_t total_tokens = 0;
    size_t total_topk = 0;
    for (auto const& r : rows)
    {
        size_t const tn = r.token_count();
        total_tokens += tn;
        if (r.seq != 0)
            any_seq = true;
        if (r.stop_index != kNoStopIndex)
            any_stop = true;
        if (r.replace_from != kReplaceFromAppend)
            any_replace = true;
        if (r.decoding_iter != 0)
            any_dec_iter = true;
        if (r.cached_tokens != 0)
            any_cached = true;
        if (r.extra != nullptr)
            any_extra = true;
        if (r.logprobs != nullptr)
        {
            if (r.logprobs->cum_logprob.has_value())
                any_cum_lp = true;
            if (r.logprobs->has_token_logprobs && tn > 0)
            {
                any_lp = true;
                for (auto const& c : r.logprobs->topk)
                {
                    if (!c.empty())
                    {
                        any_topk = true;
                        total_topk += c.size();
                    }
                }
            }
        }
    }

    const size_t n = rows.size();
    std::string& handle_col = *f.mutable_handle();
    std::string& tok_off_col = *f.mutable_token_offsets();
    std::string& tok_col = *f.mutable_tokens();
    std::string& fin_col = *f.mutable_finish();
    std::string& flag_col = *f.mutable_row_flags();
    handle_col.resize(n * 8);
    tok_off_col.resize((n + 1) * 4);
    tok_col.resize(total_tokens * 4);
    fin_col.resize(n);
    flag_col.resize(n * 2);

    char* p_handle = handle_col.data();
    char* p_tok_off = tok_off_col.data();
    char* p_tok = tok_col.data();
    char* p_fin = fin_col.data();
    char* p_flag = flag_col.data();

    // Fast path for steady-state streaming decode frames (no optional columns present).
    if (!any_seq && !any_stop && !any_replace && !any_cum_lp && !any_dec_iter && !any_cached && !any_extra && !any_lp)
    {
        uint16_t const clear_opt_flags = static_cast<uint16_t>(
            ~(kRowFlagHasExtra | kRowFlagHasLogprobs | kRowFlagOmitFirstLogprob | kRowFlagHasCumLogprob));
        uint32_t tok_cursor = 0;
        put_le<uint32_t>(p_tok_off, 0);
        for (auto const& r : rows)
        {
            put_le<uint64_t>(p_handle, r.handle);
            *p_fin++ = static_cast<char>(r.finish);
            put_le<uint16_t>(p_flag, static_cast<uint16_t>(r.row_flags & clear_opt_flags));
            if (r.heap_tokens == nullptr)
            {
                uint32_t const r_tok_n = r.inline_token_count;
                if (r_tok_n == 1)
                {
                    put_le<int32_t>(p_tok, r.inline_tokens[0]);
                    ++tok_cursor;
                }
                else if (r_tok_n > 1)
                {
                    put_le_span<int32_t>(p_tok, r.inline_tokens, r_tok_n);
                    tok_cursor += r_tok_n;
                }
            }
            else
            {
                size_t const r_tok_n = r.heap_tokens->size();
                if (r_tok_n > 0)
                {
                    put_le_span<int32_t>(p_tok, r.heap_tokens->data(), r_tok_n);
                    tok_cursor += static_cast<uint32_t>(r_tok_n);
                }
            }
            put_le<uint32_t>(p_tok_off, tok_cursor);
        }
        return;
    }

    auto prep_opt = [](bool enabled, std::string* (pb::Frame::*mut)(), pb::Frame& frame, size_t bytes) -> char*
    {
        if (!enabled)
            return nullptr;
        std::string* s = (frame.*mut)();
        s->resize(bytes);
        return s->data();
    };

    char* p_seq = prep_opt(any_seq, &pb::Frame::mutable_seq, f, n * 4);
    char* p_stop = prep_opt(any_stop, &pb::Frame::mutable_stop_index, f, n * 4);
    char* p_rep = prep_opt(any_replace, &pb::Frame::mutable_replace_from, f, n * 4);
    char* p_cum = prep_opt(any_cum_lp, &pb::Frame::mutable_cum_logprob, f, n * 8);
    char* p_dec = prep_opt(any_dec_iter, &pb::Frame::mutable_decoding_iter, f, n * 4);
    char* p_cache = prep_opt(any_cached, &pb::Frame::mutable_cached_tokens, f, n * 4);
    char* p_ext_idx = prep_opt(any_extra, &pb::Frame::mutable_extra_index, f, n * 4);
    char* p_lp_samp = prep_opt(any_lp, &pb::Frame::mutable_lp_sampled, f, total_tokens * 4);
    char* p_lp_off = prep_opt(any_topk, &pb::Frame::mutable_lp_topk_offsets, f, (total_tokens + 1) * 4);
    char* p_lp_ids = prep_opt(any_topk, &pb::Frame::mutable_lp_topk_ids, f, total_topk * 4);
    char* p_lp_vals = prep_opt(any_topk, &pb::Frame::mutable_lp_topk_logprobs, f, total_topk * 4);

    uint32_t tok_cursor = 0;
    uint32_t topk_cursor = 0;
    put_le<uint32_t>(p_tok_off, 0);
    if (p_lp_off)
        put_le<uint32_t>(p_lp_off, 0);

    double const nan_d = std::numeric_limits<double>::quiet_NaN();
    float const nan_f = std::numeric_limits<float>::quiet_NaN();

    for (auto& r : rows)
    {
        size_t const r_tok_n = r.token_count();
        bool const row_has_lp = (r.logprobs != nullptr && r.logprobs->has_token_logprobs && r_tok_n > 0);
        bool const row_has_cum = (r.logprobs != nullptr && r.logprobs->cum_logprob.has_value());

        uint16_t flags = r.row_flags;
        if (r.extra != nullptr)
        {
            flags |= kRowFlagHasExtra;
        }
        else
        {
            flags &= static_cast<uint16_t>(~kRowFlagHasExtra);
        }
        if (row_has_lp)
        {
            flags |= kRowFlagHasLogprobs;
        }
        else
        {
            flags &= static_cast<uint16_t>(~(kRowFlagHasLogprobs | kRowFlagOmitFirstLogprob));
        }
        if (row_has_cum)
        {
            flags |= kRowFlagHasCumLogprob;
        }
        else
        {
            flags &= static_cast<uint16_t>(~kRowFlagHasCumLogprob);
        }

        put_le<uint64_t>(p_handle, r.handle);
        *p_fin++ = static_cast<char>(r.finish);
        put_le<uint16_t>(p_flag, flags);

        if (r_tok_n > 0)
        {
            put_le_span<int32_t>(p_tok, r.token_data(), r_tok_n);
            tok_cursor += static_cast<uint32_t>(r_tok_n);
        }
        put_le<uint32_t>(p_tok_off, tok_cursor);

        if (p_seq)
            put_le<uint32_t>(p_seq, r.seq);
        if (p_stop)
            put_le<int32_t>(p_stop, r.stop_index);
        if (p_rep)
            put_le<uint32_t>(p_rep, r.replace_from);
        if (p_cum)
        {
            double const clp = row_has_cum ? *r.logprobs->cum_logprob : nan_d;
            put_le<double>(p_cum, clp);
        }
        if (p_dec)
            put_le<uint32_t>(p_dec, r.decoding_iter);
        if (p_cache)
            put_le<uint32_t>(p_cache, r.cached_tokens);
        if (p_ext_idx)
        {
            if (r.extra != nullptr)
            {
                uint32_t const idx = static_cast<uint32_t>(f.extras_size());
                if constexpr (MoveExtras)
                {
                    *f.add_extras() = std::move(*r.extra);
                }
                else
                {
                    *f.add_extras() = *r.extra;
                }
                put_le<uint32_t>(p_ext_idx, idx);
            }
            else
            {
                put_le<uint32_t>(p_ext_idx, 0xFFFFFFFFu);
            }
        }

        if (p_lp_samp)
        {
            if (row_has_lp && r.logprobs->sampled.size() >= r_tok_n)
            {
                put_le_span<float>(p_lp_samp, r.logprobs->sampled.data(), r_tok_n);
            }
            else
            {
                for (size_t j = 0; j < r_tok_n; ++j)
                {
                    float sv = (row_has_lp && j < r.logprobs->sampled.size()) ? r.logprobs->sampled[j] : nan_f;
                    put_le<float>(p_lp_samp, sv);
                }
            }
            if (p_lp_off)
            {
                for (size_t j = 0; j < r_tok_n; ++j)
                {
                    if (row_has_lp && j < r.logprobs->topk.size())
                    {
                        for (auto const& [cid, clp] : r.logprobs->topk[j])
                        {
                            put_le<int32_t>(p_lp_ids, cid);
                            put_le<float>(p_lp_vals, clp);
                        }
                        topk_cursor += static_cast<uint32_t>(r.logprobs->topk[j].size());
                    }
                    put_le<uint32_t>(p_lp_off, topk_cursor);
                }
            }
        }
    }
}

} // namespace

void encode_frame_into(pb::Frame& f, uint64_t frame_seq, uint64_t iter_first, uint64_t iter_last, uint64_t emit_time_ns,
    std::vector<FrameRow>& rows, std::vector<pb::SubmitAck>& acks, std::vector<pb::IterationStats>& iter_stats)
{
    f.set_frame_seq(frame_seq);
    f.set_iter_first(iter_first);
    f.set_iter_last(iter_last);
    f.set_emit_time_ns(emit_time_ns);
    f.set_n_rows(static_cast<uint32_t>(rows.size()));

    for (auto& ack : acks)
        *f.add_acks() = std::move(ack);
    for (auto& st : iter_stats)
        *f.add_iteration_stats() = std::move(st);

    encode_frame_rows_impl<std::vector<FrameRow>, true>(f, rows);
}

pb::Frame encode_frame(uint64_t frame_seq, uint64_t iter_first, uint64_t iter_last, uint64_t emit_time_ns,
    std::vector<FrameRow> const& rows, std::vector<pb::SubmitAck> const& acks,
    std::vector<pb::IterationStats> const& iter_stats)
{
    pb::Frame f;
    f.set_frame_seq(frame_seq);
    f.set_iter_first(iter_first);
    f.set_iter_last(iter_last);
    f.set_emit_time_ns(emit_time_ns);
    f.set_n_rows(static_cast<uint32_t>(rows.size()));

    for (auto const& ack : acks)
        *f.add_acks() = ack;
    for (auto const& st : iter_stats)
        *f.add_iteration_stats() = st;

    encode_frame_rows_impl<std::vector<FrameRow> const, false>(f, rows);
    return f;
}

void merge_row_into(FrameRow& dst, FrameRow&& nxt)
{
    size_t const prev_tok_n = dst.token_count();
    size_t const nxt_tok_n = nxt.token_count();
    dst.append_tokens(nxt.token_data(), nxt_tok_n);
    dst.finish = nxt.finish;
    dst.row_flags = static_cast<uint16_t>(dst.row_flags | nxt.row_flags);
    dst.stop_index = nxt.stop_index;
    dst.replace_from = nxt.replace_from;
    dst.decoding_iter = std::max(dst.decoding_iter, nxt.decoding_iter);
    if (nxt.cached_tokens)
        dst.cached_tokens = nxt.cached_tokens;

    if (dst.logprobs != nullptr || nxt.logprobs != nullptr)
    {
        bool const dst_has_tok_lp = dst.has_token_logprobs();
        bool const nxt_has_tok_lp = nxt.has_token_logprobs();
        if (nxt.logprobs != nullptr && nxt.logprobs->cum_logprob.has_value())
        {
            dst.mutable_logprobs().cum_logprob = nxt.logprobs->cum_logprob;
        }
        if (dst_has_tok_lp || nxt_has_tok_lp)
        {
            RowLogprobs& dlp = dst.mutable_logprobs();
            float const nan_f = std::numeric_limits<float>::quiet_NaN();
            if (!dst_has_tok_lp)
            {
                dlp.has_token_logprobs = true;
                dlp.sampled.assign(prev_tok_n, nan_f);
                dlp.topk.resize(prev_tok_n);
            }
            if (nxt_has_tok_lp)
            {
                auto& nlp = *nxt.logprobs;
                dlp.sampled.insert(dlp.sampled.end(), nlp.sampled.begin(), nlp.sampled.end());
                dlp.topk.reserve(dlp.topk.size() + nlp.topk.size());
                for (auto& c : nlp.topk)
                    dlp.topk.push_back(std::move(c));
            }
            else
            {
                dlp.sampled.insert(dlp.sampled.end(), nxt_tok_n, nan_f);
                dlp.topk.resize(dlp.topk.size() + nxt_tok_n);
            }
        }
    }

    if (nxt.extra != nullptr)
    {
        if (dst.extra == nullptr)
        {
            dst.extra = std::move(nxt.extra);
        }
        else
        {
            if (!dst.extra->has_prompt_info() && nxt.extra->has_prompt_info())
            {
                *dst.extra->mutable_prompt_info() = std::move(*nxt.extra->mutable_prompt_info());
            }
            if (nxt.extra->has_final_info())
            {
                *dst.extra->mutable_final_info() = std::move(*nxt.extra->mutable_final_info());
            }
            if (nxt.extra->has_error())
            {
                *dst.extra->mutable_error() = std::move(*nxt.extra->mutable_error());
            }
        }
    }
}

FrameRow merge_rows_same_handle(FrameRow const& prev, FrameRow const& nxt)
{
    FrameRow out = prev;
    FrameRow nxt_copy = nxt;
    merge_row_into(out, std::move(nxt_copy));
    return out;
}

pb::IterationStats to_iteration_stats_pb(EngineStats const& st, EngineStaticInfo const& info, uint64_t wall_ms)
{
    pb::IterationStats msg;
    msg.set_iter(static_cast<uint64_t>(st.iter));
    msg.set_timestamp_ns(st.timestamp_us > 0 ? static_cast<uint64_t>(st.timestamp_us) * 1000ULL : mono_ns_now());
    msg.set_wall_time_unix_ms(wall_ms > 0 ? wall_ms : wall_ms_now());
    msg.set_iter_latency_ms(st.iter_latency_ms);
    msg.set_num_active_requests(static_cast<uint32_t>(std::max(0, st.num_active)));
    msg.set_num_queued_requests(static_cast<uint32_t>(std::max(0, st.num_waiting)));

    const uint32_t dp = static_cast<uint32_t>(std::max(1, info.dp_size));
    const uint32_t cluster_batch = static_cast<uint32_t>(info.max_batch_size) * dp;
    msg.set_max_num_active_requests(cluster_batch);
    msg.set_max_batch_size_static(cluster_batch);
    msg.set_max_batch_size_runtime(cluster_batch);
    msg.set_max_num_tokens_static(static_cast<uint32_t>(info.max_num_tokens));
    msg.set_max_num_tokens_runtime(static_cast<uint32_t>(info.max_num_tokens));

    auto* kv = msg.mutable_kv();
    uint32_t max_blk = static_cast<uint32_t>(std::max(0, st.total_pages));
    uint32_t free_blk = static_cast<uint32_t>(std::max(0, st.free_pages));
    kv->set_max_num_blocks(max_blk);
    kv->set_free_num_blocks(free_blk);
    kv->set_used_num_blocks(max_blk >= free_blk ? (max_blk - free_blk) : 0);
    kv->set_tokens_per_block(static_cast<uint32_t>(info.tokens_per_block));
    kv->set_alloc_new_blocks(clamp_i64_to_u32(st.alloc_new_pages));
    kv->set_reused_blocks(clamp_i64_to_u32(st.reused_pages));
    kv->set_missed_blocks(clamp_i64_to_u32(st.missed_pages));
    int64_t denom = st.reused_pages + st.missed_pages;
    kv->set_cache_hit_rate(denom > 0 ? static_cast<float>(st.reused_pages) / static_cast<float>(denom) : 0.0f);

    auto* ifb = msg.mutable_inflight_batching();
    ifb->set_num_scheduled_requests(static_cast<uint32_t>(std::max(0, st.num_active)));
    ifb->set_num_context_requests(static_cast<uint32_t>(std::max(0, st.num_ctx_requests)));
    ifb->set_num_gen_requests(static_cast<uint32_t>(std::max(0, st.num_gen_requests)));
    ifb->set_num_ctx_tokens(static_cast<uint32_t>(std::max(0, st.num_ctx_tokens)));

    if (st.num_draft_tokens > 0 || st.num_accepted_tokens > 0 || info.mtp_num_draft_tokens > 0)
    {
        auto* spec = msg.mutable_spec_decoding();
        spec->set_num_draft_tokens(static_cast<uint64_t>(std::max(0, st.num_draft_tokens)));
        spec->set_num_accepted_tokens(static_cast<uint64_t>(std::max(0, st.num_accepted_tokens)));
        uint32_t n_gen
            = static_cast<uint32_t>(std::max(1, st.num_gen_requests > 0 ? st.num_gen_requests : st.num_active));
        if (st.num_draft_tokens > 0)
        {
            spec->set_num_requests_with_draft_tokens(static_cast<uint32_t>(std::max(0, st.num_gen_requests)));
            spec->set_acceptance_length(1.0f + static_cast<float>(st.num_accepted_tokens) / static_cast<float>(n_gen));
        }
    }
    return msg;
}

} // namespace glm::serve_engine
