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

// Backlog coalescing rules (coalesce.h): equivalence (a coalesced message expanded back to
// one TokenInfo per message equals the token-by-token sequence), the events that break a run, and the token cap.

#include "tensorrt_llm/openengine_host/coalesce.h"
#include "tensorrt_llm/openengine_host/cliOptions.h"

#include <gtest/gtest.h>

#include <functional>
#include <random>
#include <vector>

namespace
{

using namespace tensorrt_llm::oehost;
namespace oe = openengine::v1;

oe::GenerateResponse tokenMsg(
    std::vector<std::uint32_t> const& ids, std::uint32_t index = 0, bool logprobs = false, std::string const& text = "")
{
    oe::GenerateResponse r;
    r.set_request_id("r1");
    r.mutable_token()->set_output_index(index);
    r.mutable_token()->set_text(text);
    for (auto const id : ids)
    {
        auto* info = r.mutable_token()->add_tokens();
        info->set_token_id(id);
        if (logprobs)
        {
            info->set_token("t" + std::to_string(id));
            info->set_logprob(-0.5 * id);
            info->set_rank(1);
            for (std::uint32_t c = 0; c < 3; ++c)
            {
                auto* cand = info->add_candidates();
                cand->set_token_id(id + c);
                cand->set_logprob(-0.5 * id - c);
                cand->set_rank(c + 1);
            }
        }
    }
    return r;
}

oe::GenerateResponse finishedMsg(std::uint32_t index = 0)
{
    oe::GenerateResponse r;
    r.set_request_id("r1");
    r.mutable_finished()->set_output_index(index);
    r.mutable_finished()->set_reason(oe::FINISH_REASON_LENGTH);
    r.mutable_usage()->set_prompt_tokens(2);
    return r;
}

//! The queue a stream would hold: each message folded into the tail when allowed (and `fold` says so).
std::vector<oe::GenerateResponse> coalesceAll(
    std::vector<oe::GenerateResponse> msgs, std::size_t cap, std::function<bool()> const& fold = [] { return true; })
{
    std::vector<oe::GenerateResponse> out;
    for (auto& m : msgs)
    {
        if (!out.empty() && canCoalesce(out.back(), m, cap) && fold())
        {
            coalesceInto(out.back(), m);
            EXPECT_EQ(m.ByteSizeLong(), 0U);
            continue;
        }
        out.push_back(std::move(m));
    }
    return out;
}

//! One message per TokenInfo (a message's text goes with its first token); other events unchanged.
std::vector<oe::GenerateResponse> expand(std::vector<oe::GenerateResponse> const& msgs)
{
    std::vector<oe::GenerateResponse> out;
    for (auto const& m : msgs)
    {
        if (!m.has_token())
        {
            out.push_back(m);
            continue;
        }
        for (int i = 0; i < m.token().tokens_size(); ++i)
        {
            oe::GenerateResponse r;
            r.set_request_id(m.request_id());
            r.mutable_token()->set_output_index(m.token().output_index());
            r.mutable_token()->set_text(i == 0 ? m.token().text() : "");
            *r.mutable_token()->add_tokens() = m.token().tokens(i);
            out.push_back(std::move(r));
        }
    }
    return out;
}

bool sameSequence(std::vector<oe::GenerateResponse> const& a, std::vector<oe::GenerateResponse> const& b)
{
    if (a.size() != b.size())
    {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        // DebugString, not MessageDifferencer: the latter does not compile with GCC under -fsanitize=undefined.
        if (a[i].DebugString() != b[i].DebugString())
        {
            return false;
        }
    }
    return true;
}

std::vector<oe::GenerateResponse> perToken(std::uint32_t n, bool logprobs, std::uint32_t index = 0)
{
    std::vector<oe::GenerateResponse> msgs;
    for (std::uint32_t i = 0; i < n; ++i)
    {
        msgs.push_back(tokenMsg({100 + i}, index, logprobs));
    }
    return msgs;
}

TEST(Coalesce, ExpandedEqualsTokenByToken)
{
    std::mt19937 rng(20261120);
    for (bool const logprobs : {false, true})
    {
        auto const original = perToken(40, logprobs);
        for (std::size_t const cap : {2U, 3U, 8U, 64U})
        {
            for (int trial = 0; trial < 8; ++trial)
            {
                std::bernoulli_distribution coin(trial == 0 ? 1.0 : 0.6);
                auto const merged = coalesceAll(original, cap, [&] { return coin(rng); });
                EXPECT_LT(merged.size(), original.size());
                EXPECT_TRUE(sameSequence(expand(merged), original)) << "cap " << cap << " trial " << trial;
                for (auto const& m : merged)
                {
                    EXPECT_LE(static_cast<std::size_t>(m.token().tokens_size()), cap);
                    EXPECT_FALSE(m.has_usage());
                }
            }
        }
    }
}

TEST(Coalesce, LogprobsAndCandidatesStayWithTheirToken)
{
    auto msgs = perToken(5, true);
    auto const merged = coalesceAll(msgs, 64);
    ASSERT_EQ(merged.size(), 1U);
    ASSERT_EQ(merged[0].token().tokens_size(), 5);
    for (int i = 0; i < 5; ++i)
    {
        auto const& info = merged[0].token().tokens(i);
        EXPECT_EQ(info.token_id(), 100U + i);
        EXPECT_EQ(info.token(), "t" + std::to_string(100 + i));
        EXPECT_DOUBLE_EQ(info.logprob(), -0.5 * (100 + i));
        ASSERT_EQ(info.candidates_size(), 3);
        EXPECT_EQ(info.candidates(2).token_id(), 102U + i);
    }
}

TEST(Coalesce, TextIsConcatenated)
{
    std::vector<oe::GenerateResponse> msgs{tokenMsg({1}, 0, false, "He"), tokenMsg({2}, 0, false, "llo"),
        tokenMsg({3}, 0, false, ""), tokenMsg({4}, 0, false, " world")};
    auto const merged = coalesceAll(msgs, 64);
    ASSERT_EQ(merged.size(), 1U);
    EXPECT_EQ(merged[0].token().text(), "Hello world");
}

TEST(Coalesce, BreaksOnOtherEvents)
{
    // finished: never absorbs a token and is never folded into one.
    EXPECT_FALSE(canCoalesce(tokenMsg({1}), finishedMsg(), 64));
    EXPECT_FALSE(canCoalesce(finishedMsg(), tokenMsg({1}), 64));
    // error and prompt.
    oe::GenerateResponse error;
    error.set_request_id("r1");
    error.mutable_error()->set_message("boom");
    EXPECT_FALSE(canCoalesce(tokenMsg({1}), error, 64));
    EXPECT_FALSE(canCoalesce(error, tokenMsg({1}), 64));
    oe::GenerateResponse prompt;
    prompt.set_request_id("r1");
    prompt.mutable_prompt()->add_tokens()->set_token_id(7);
    EXPECT_FALSE(canCoalesce(prompt, tokenMsg({1}), 64));
    EXPECT_FALSE(canCoalesce(tokenMsg({1}), prompt, 64));
    // another output, a missing output_index, usage on either side, another request.
    EXPECT_FALSE(canCoalesce(tokenMsg({1}, 0), tokenMsg({2}, 1), 64));
    auto noIndex = tokenMsg({2});
    noIndex.mutable_token()->clear_output_index();
    EXPECT_FALSE(canCoalesce(tokenMsg({1}), noIndex, 64));
    auto withUsage = tokenMsg({2});
    withUsage.mutable_usage()->set_prompt_tokens(1);
    EXPECT_FALSE(canCoalesce(tokenMsg({1}), withUsage, 64));
    EXPECT_FALSE(canCoalesce(withUsage, tokenMsg({1}), 64));
    auto other = tokenMsg({2});
    other.set_request_id("r2");
    EXPECT_FALSE(canCoalesce(tokenMsg({1}), other, 64));
    // Positive control: the same pair without the difference merges.
    EXPECT_TRUE(canCoalesce(tokenMsg({1}), tokenMsg({2}), 64));

    // A run is cut by the finished event: the tokens after it stay separate from those before.
    std::vector<oe::GenerateResponse> msgs{
        tokenMsg({1}), tokenMsg({2}), finishedMsg(), tokenMsg({3}, 1), tokenMsg({4}, 1), tokenMsg({5}, 0)};
    auto const merged = coalesceAll(msgs, 64);
    ASSERT_EQ(merged.size(), 4U);
    EXPECT_EQ(merged[0].token().tokens_size(), 2);
    EXPECT_TRUE(merged[1].has_finished());
    EXPECT_EQ(merged[2].token().output_index(), 1U);
    EXPECT_EQ(merged[2].token().tokens_size(), 2);
    EXPECT_EQ(merged[3].token().output_index(), 0U);
    EXPECT_TRUE(sameSequence(expand(merged), expand(msgs)));
}

TEST(Coalesce, Cap)
{
    // cap 1 never merges.
    EXPECT_EQ(coalesceAll(perToken(10, false), 1).size(), 10U);
    // cap 3: every message holds at most 3 tokens, and the cap is reached.
    auto const merged = coalesceAll(perToken(10, false), 3);
    ASSERT_EQ(merged.size(), 4U);
    EXPECT_EQ(merged[0].token().tokens_size(), 3);
    EXPECT_EQ(merged[3].token().tokens_size(), 1);
    // One event above the cap is kept whole, and nothing is folded into it.
    std::vector<oe::GenerateResponse> big{tokenMsg({1, 2, 3, 4, 5}), tokenMsg({6})};
    auto const kept = coalesceAll(big, 3);
    ASSERT_EQ(kept.size(), 2U);
    EXPECT_EQ(kept[0].token().tokens_size(), 5);
    EXPECT_EQ(kept[1].token().tokens_size(), 1);
}

TEST(CoalesceCli, DefaultsAndBounds)
{
    auto const d = parseCli({"--listen", "127.0.0.1:0"});
    EXPECT_TRUE(d.coalesceOnBacklog);
    EXPECT_EQ(d.coalesceMaxTokens, kDefaultCoalesceMaxTokens);
    EXPECT_EQ(kDefaultCoalesceMaxTokens, 64U);
    EXPECT_FALSE(parseCli({"--listen", "x:1", "--no-coalesce-on-backlog"}).coalesceOnBacklog);
    EXPECT_TRUE(parseCli({"--listen", "x:1", "--no-coalesce-on-backlog", "--coalesce-on-backlog"}).coalesceOnBacklog);
    EXPECT_EQ(parseCli({"--listen", "x:1", "--coalesce-max-tokens=3"}).coalesceMaxTokens, 3U);
    EXPECT_EQ(parseCli({"--listen", "x:1", "--coalesce-max-tokens", "65536"}).coalesceMaxTokens, 65536U);
    EXPECT_THROW(parseCli({"--listen", "x:1", "--coalesce-max-tokens", "0"}), CliError);
    EXPECT_THROW(parseCli({"--listen", "x:1", "--coalesce-max-tokens", "65537"}), CliError);
    EXPECT_THROW(parseCli({"--listen", "x:1", "--no-coalesce-on-backlog=1"}), CliError);
}

} // namespace
