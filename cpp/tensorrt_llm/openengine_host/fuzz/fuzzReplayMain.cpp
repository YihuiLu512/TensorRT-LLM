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

//! Corpus replay driver for fuzz targets built without libFuzzer: runs LLVMFuzzerTestOneInput once per file
//! (directories are walked recursively) and prints the number of inputs.
//!
//! With OEHOST_FUZZ_MUTATE_SECONDS=N it then keeps running the target for N seconds on random in-place mutations of
//! the replayed inputs (byte flips, random bytes, 8-byte edge values; the length is kept, so pickle framing mostly
//! survives and the mutations land inside payloads such as executor::Result bytes). Not coverage guided: it is the
//! random-mutation stand-in for libFuzzer where only GCC can build the target. OEHOST_FUZZ_SEED fixes the sequence.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(std::uint8_t const* data, std::size_t size);

namespace
{

std::vector<std::vector<std::uint8_t>> gInputs;

void runOne(std::filesystem::path const& p, std::size_t& count)
{
    std::ifstream in(p, std::ios::binary);
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    LLVMFuzzerTestOneInput(bytes.data(), bytes.size());
    gInputs.push_back(std::move(bytes));
    ++count;
}

void mutate(std::vector<std::uint8_t>& b, std::mt19937_64& rng)
{
    static constexpr std::uint64_t kEdges[] = {0, 1, 0x7f, 0xff, 0x7fffffffULL, 0x80000000ULL, 0xffffffffULL,
        std::uint64_t{1} << 40, std::uint64_t{1} << 60, ~std::uint64_t{0}};
    auto const edits = 1 + rng() % 8;
    for (std::size_t e = 0; e < edits && !b.empty(); ++e)
    {
        auto const at = rng() % b.size();
        switch (rng() % 4)
        {
        case 0: b[at] ^= static_cast<std::uint8_t>(1U << (rng() % 8)); break;
        case 1: b[at] = static_cast<std::uint8_t>(rng()); break;
        case 2:
        {
            auto const v = kEdges[rng() % std::size(kEdges)];
            std::memcpy(b.data() + at, &v, std::min<std::size_t>(sizeof(v), b.size() - at));
            break;
        }
        default: b[at] = static_cast<std::uint8_t>(rng() % 3); break; // 0, 1, 2: bool / flag bytes
        }
    }
}

} // namespace

int main(int argc, char** argv)
{
    std::size_t count = 0;
    for (int i = 1; i < argc; ++i)
    {
        std::filesystem::path const p(argv[i]);
        if (std::filesystem::is_directory(p))
        {
            for (auto const& e : std::filesystem::recursive_directory_iterator(p))
            {
                if (e.is_regular_file())
                {
                    runOne(e.path(), count);
                }
            }
        }
        else
        {
            runOne(p, count);
        }
    }
    std::printf("replayed %zu inputs\n", count);
    std::fflush(stdout);
    char const* seconds = std::getenv("OEHOST_FUZZ_MUTATE_SECONDS");
    if (seconds != nullptr && !gInputs.empty())
    {
        char const* seed = std::getenv("OEHOST_FUZZ_SEED");
        std::mt19937_64 rng(seed != nullptr ? std::strtoull(seed, nullptr, 10) : 1);
        auto const end = std::chrono::steady_clock::now() + std::chrono::seconds(std::strtoll(seconds, nullptr, 10));
        std::size_t runs = 0;
        while (std::chrono::steady_clock::now() < end)
        {
            for (int k = 0; k < 256; ++k, ++runs)
            {
                auto input = gInputs[rng() % gInputs.size()];
                mutate(input, rng);
                LLVMFuzzerTestOneInput(input.data(), input.size());
            }
        }
        std::printf("mutated runs %zu in %s s\n", runs, seconds);
    }
    return 0;
}
