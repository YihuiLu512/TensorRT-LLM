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

// Exit paths of trtllm-openengine-host (the process): an adapter whose start() fails while one of its threads still
// reports into the host (dyingStartAdapter.cpp). The host must exit with the adapter's status and stop the adapter
// before the objects its threads reach are destroyed (in the sanitizer build a use after scope aborts the process).

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

#ifndef OEH_TEST_HOST_BIN
#error "OEH_TEST_HOST_BIN must name the trtllm-openengine-host executable"
#endif
#ifndef OEH_TEST_DYING_START_ADAPTER
#error "OEH_TEST_DYING_START_ADAPTER must name the dying-start test adapter"
#endif

namespace
{

TEST(HostExit, AdapterThreadOutlivingAFailedStartFindsTheControlPlane)
{
    auto const log
        = std::filesystem::temp_directory_path() / ("oehost-host-exit-" + std::to_string(::getpid()) + ".log");
    std::string const command = std::string("'") + OEH_TEST_HOST_BIN + "' --listen 127.0.0.1:0 --adapter '"
        + OEH_TEST_DYING_START_ADAPTER + "' > '" + log.string() + "' 2>&1";
    int const raw = std::system(command.c_str());
    std::ifstream in(log);
    std::stringstream text;
    text << in.rdbuf();
    std::filesystem::remove(log);
    ASSERT_TRUE(WIFEXITED(raw)) << text.str();
    EXPECT_EQ(WEXITSTATUS(raw), 7) << text.str();
    EXPECT_EQ(text.str().find("AddressSanitizer"), std::string::npos) << text.str();
    EXPECT_NE(text.str().find("event=adapter_start_failed"), std::string::npos) << text.str();
}

} // namespace
