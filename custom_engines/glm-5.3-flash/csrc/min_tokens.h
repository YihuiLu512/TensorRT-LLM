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

// min_tokens: until a request has generated min_tokens tokens, the tokens that would end it (its
// stop token ids, and EOS unless ignore_eos) get -inf logits before sampling (k::ban_logits), so
// every head mode draws another token instead (TRT-LLM / vLLM min_tokens). Steps with masks run
// eagerly (Engine::pad_for_graph). Host-only (no CUDA), so tests/test_min_tokens.cpp builds it on a
// CPU.
#pragma once

#include <algorithm>
#include <vector>

namespace glm {

// At most this many masked ids per request (Engine::add_request refuses more): every step before
// min_tokens uploads (sample rows x ids) pairs, and the HTTP server does not limit stop_token_ids
// (the OpenEngine server allows 64 stop conditions)
constexpr int kMaxMinTokensBanIds = 1024;

// The token ids masked before min_tokens: the stop token ids and, unless ignore_eos, the EOS ids,
// those within [0, vocab), sorted and unique. Empty when min_tokens <= 0 or no such id remains.
inline std::vector<int> min_tokens_ban_ids(int min_tokens, bool ignore_eos,
                                           const std::vector<int>& stop_token_ids,
                                           const std::vector<int>& eos_ids, int vocab) {
  std::vector<int> ids;
  if (min_tokens <= 0) return ids;
  auto add = [&](int t) {
    if (t >= 0 && t < vocab) ids.push_back(t);
  };
  for (int t : stop_token_ids) add(t);
  if (!ignore_eos)
    for (int t : eos_ids) add(t);
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  return ids;
}

// Appends the (sample row, token id) pairs of a sequence's sample rows [row, row + nrows) after
// ngen generated tokens to bans: row + q samples its (ngen + q + 1)-th token (with MTP, q > 0 are
// the rows after the fed drafts), masked while ngen + q < min_tokens -- the engine's stop check
// counts a stop token only once ngen > min_tokens, so the first unmasked row is the first one
// whose stop token ends the request.
inline void append_min_tokens_bans(std::vector<int>& bans, int row, int nrows, int ngen,
                                   int min_tokens, const std::vector<int>& ids) {
  if (ids.empty()) return;
  for (int q = 0; q < nrows && ngen + q < min_tokens; ++q)
    for (int t : ids) {
      bans.push_back(row + q);
      bans.push_back(t);
    }
}

}  // namespace glm
