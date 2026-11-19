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

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(std::uint8_t const* data, std::size_t size);

namespace
{

void runOne(std::filesystem::path const& p, std::size_t& count)
{
    std::ifstream in(p, std::ios::binary);
    std::vector<char> const bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    LLVMFuzzerTestOneInput(reinterpret_cast<std::uint8_t const*>(bytes.data()), bytes.size());
    ++count;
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
    return 0;
}
