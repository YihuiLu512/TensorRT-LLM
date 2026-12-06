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

// CPU unit test of the min_tokens host helpers (csrc/min_tokens.h): which token
// ids are masked and on which sample rows. No CUDA needed:
//   g++ -std=c++17 -Wall -Wextra -Werror -I csrc tests/adaptor/test_min_tokens.cpp -o test_min_tokens
//   ./test_min_tokens
#include "min_tokens.h"

#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

using glm::append_min_tokens_bans;
using glm::min_tokens_ban_ids;

static int failures = 0;
#define EXPECT(c)                                                                                                      \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(c))                                                                                                      \
        {                                                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                                          \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

using V = std::vector<int>;
using Pairs = std::vector<std::pair<int, int>>;

static Pairs pairs(V const& flat)
{
    Pairs p;
    for (size_t i = 0; i + 1 < flat.size(); i += 2)
        p.emplace_back(flat[i], flat[i + 1]);
    return p;
}

static void test_ban_ids()
{
    const V eos = {154820, 154827, 154829};
    // nothing to mask without min_tokens
    EXPECT(min_tokens_ban_ids(0, false, {7}, eos, 154880).empty());
    EXPECT(min_tokens_ban_ids(-3, false, {7}, eos, 154880).empty());
    // EOS ids and stop ids, sorted and unique (a stop id that is also an EOS id once)
    EXPECT((min_tokens_ban_ids(4, false, {9, 154827, 3, 9}, eos, 154880) == V{3, 9, 154820, 154827, 154829}));
    // ignore_eos: EOS does not end the request, so it is not masked; stop ids still are
    EXPECT((min_tokens_ban_ids(4, true, {9, 3}, eos, 154880) == V{3, 9}));
    EXPECT(min_tokens_ban_ids(4, true, {}, eos, 154880).empty());
    // ids outside the vocabulary cannot be sampled: dropped
    EXPECT((min_tokens_ban_ids(4, false, {-1, 154880, 1 << 30, 5}, {154879, 154900}, 154880) == V{5, 154879}));
}

static void test_bans_rows()
{
    const V ids = {2, 9};
    V b;
    // no ids: nothing
    append_min_tokens_bans(b, 0, 1, 0, 5, {});
    EXPECT(b.empty());
    // a prefill's sample row (row 3) with nothing generated yet, min_tokens 1: its token (#1) is masked
    append_min_tokens_bans(b, 3, 1, 0, 1, ids);
    EXPECT((pairs(b) == Pairs{{3, 2}, {3, 9}}));
    // the next token (#2) may stop: ngen 1 == min_tokens
    b.clear();
    append_min_tokens_bans(b, 0, 1, 1, 1, ids);
    EXPECT(b.empty());
    // MTP: sample rows [4, 8) after 3 generated tokens, min_tokens 5: rows 4 (#4) and 5 (#5) are masked,
    // row 6 samples token #6 (a stop there leaves 5 tokens before it)
    b.clear();
    append_min_tokens_bans(b, 4, 4, 3, 5, ids);
    EXPECT((pairs(b) == Pairs{{4, 2}, {4, 9}, {5, 2}, {5, 9}}));
    // appends after the step's earlier sequences
    append_min_tokens_bans(b, 8, 1, 0, 2, V{7});
    EXPECT((pairs(b) == Pairs{{4, 2}, {4, 9}, {5, 2}, {5, 9}, {8, 7}}));
    // already past min_tokens: nothing
    b.clear();
    append_min_tokens_bans(b, 0, 4, 10, 5, ids);
    EXPECT(b.empty());
}

// The engine's stop rule (Engine::process_outputs: a stop token counts once ngen > min_tokens) with
// the masks: walking one token per step, a request can stop at the first token after min_tokens and
// never earlier, i.e. completion_tokens >= min_tokens with no stop token among the first min_tokens.
static void test_consistent_with_stop_rule()
{
    const V ids = {1};
    for (int min_tokens = 0; min_tokens <= 6; ++min_tokens)
        for (int ngen = 0; ngen <= 8; ++ngen)
        {
            V b;
            append_min_tokens_bans(b, 0, 1, ngen, min_tokens, ids);
            bool const masked = !b.empty();
            bool const stop_would_count = ngen + 1 > min_tokens; // the token sampled now is #(ngen + 1)
            EXPECT(masked == !stop_would_count);
        }
}

int main()
{
    test_ban_ids();
    test_bans_rows();
    test_consistent_with_stop_rule();
    if (failures)
    {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("OK test_min_tokens\n");
    return 0;
}
