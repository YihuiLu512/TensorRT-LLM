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

#include "tensorrt_llm/openengine_host/streamTable.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <set>
#include <thread>
#include <vector>

namespace
{

using namespace tensorrt_llm::oehost;

std::shared_ptr<StreamState> makeState(StreamTable& t, std::string requestId)
{
    FormatParams p;
    p.requestId = std::move(requestId);
    return std::make_shared<StreamState>(t.nextClientId(), std::move(p));
}

TEST(StreamTable, ClientIdNamespace)
{
    StreamTable t;
    auto const first = t.nextClientId();
    EXPECT_EQ(first >> kFrontendIdShift, kHostFrontendId);
    EXPECT_EQ(first & kClientCounterMask, 1U);
    EXPECT_EQ(namespaceClientId(1, kClientCounterMask + 5), namespaceClientId(1, 4)); // wraps inside the namespace
    EXPECT_EQ(namespaceClientId(1, 0), std::uint64_t{1} << 57);
}

TEST(StreamTable, RequestIdRegistry)
{
    StreamTable t;
    EXPECT_TRUE(t.reserveRequestId("a", 10));
    EXPECT_FALSE(t.reserveRequestId("a", 11));
    t.releaseRequestId("a", 11); // not the holder: no effect
    EXPECT_EQ(t.findRequestId("a").value_or(0), 10U);
    t.releaseRequestId("a", 10);
    EXPECT_FALSE(t.findRequestId("a").has_value());
    EXPECT_TRUE(t.reserveRequestId("a", 11));
    EXPECT_EQ(t.activeRequestIds(), 1U);
}

TEST(StreamTable, InsertFindRemove)
{
    StreamTable t(4);
    auto s = makeState(t, "x");
    EXPECT_TRUE(t.insert(s));
    EXPECT_FALSE(t.insert(s));
    EXPECT_EQ(t.find(s->clientId), s);
    EXPECT_EQ(t.size(), 1U);
    EXPECT_EQ(t.snapshot().size(), 1U);
    EXPECT_EQ(t.remove(s->clientId), s);
    EXPECT_EQ(t.remove(s->clientId), nullptr);
    EXPECT_EQ(t.find(s->clientId), nullptr);
    EXPECT_EQ(t.size(), 0U);
}

//! Many threads insert, look up and remove their own entries while others take snapshots and race on one shared
//! request id; ids stay unique, every lookup sees its own entry and the size returns to zero.
TEST(StreamTable, Concurrent)
{
    constexpr int kThreads = 16;
    constexpr int kPerThread = 5000;
    StreamTable t;
    std::atomic<int> sharedWins{0};
    std::atomic<int> lookupMisses{0};
    std::vector<std::vector<std::uint64_t>> ids(kThreads);
    std::vector<std::thread> threads;
    for (int k = 0; k < kThreads; ++k)
    {
        threads.emplace_back(
            [&, k]
            {
                for (int i = 0; i < kPerThread; ++i)
                {
                    auto s = makeState(t, "t" + std::to_string(k) + "-" + std::to_string(i));
                    ids[k].push_back(s->clientId);
                    EXPECT_TRUE(t.reserveRequestId(s->requestId, s->clientId));
                    EXPECT_TRUE(t.insert(s));
                    if (t.find(s->clientId) != s)
                    {
                        lookupMisses.fetch_add(1);
                    }
                    if (t.reserveRequestId("shared", s->clientId))
                    {
                        sharedWins.fetch_add(1);
                    }
                    if (i % 500 == 0)
                    {
                        (void) t.snapshot();
                    }
                    EXPECT_EQ(t.remove(s->clientId), s);
                    t.releaseRequestId(s->requestId, s->clientId);
                }
            });
    }
    for (auto& th : threads)
    {
        th.join();
    }
    std::set<std::uint64_t> all;
    for (auto const& v : ids)
    {
        all.insert(v.begin(), v.end());
    }
    EXPECT_EQ(all.size(), static_cast<std::size_t>(kThreads * kPerThread));
    EXPECT_EQ(lookupMisses.load(), 0);
    EXPECT_EQ(sharedWins.load(), 1); // never released, so exactly one reservation succeeds
    EXPECT_EQ(t.size(), 0U);
    EXPECT_EQ(t.activeRequestIds(), 1U);
}

} // namespace
