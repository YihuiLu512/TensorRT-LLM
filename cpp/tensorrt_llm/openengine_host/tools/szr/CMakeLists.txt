# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.

# trtllm-oehost-szr: the S-ZR replay stub of the E16 performance experiment (a
# rank0 stand-in that replays S-NX result frames to one frontend lane). Test
# tool only: built with -DOEHOST_BUILD_SZR=ON, never installed. Uses the pickle
# subset, the HMAC frame code and ZeroMQ; no gRPC, no libtensorrt_llm.

add_library(oehost_szr STATIC szrFrame.cpp szrPlan.cpp)
target_include_directories(oehost_szr PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(oehost_szr PUBLIC oehost_core oehost::json
                                        OpenSSL::Crypto)
oehost_target_options(oehost_szr)

add_executable(trtllm-oehost-szr szrMain.cpp)
target_link_libraries(trtllm-oehost-szr PRIVATE oehost_szr oehost::zmq
                                                Threads::Threads)
oehost_target_options(trtllm-oehost-szr)

if(OEHOST_BUILD_TESTS AND COMMAND add_tllm_gtest)
  add_tllm_gtest(
    oehostSzrTest
    OWNER
    openengine-host
    SOURCES
    szrTest.cpp
    LINK_LIBRARIES
    oehost_szr
    oehost_pickle
    LABELS
    "unit;openengine_host;host")
  if(OEHOST_SANITIZE_FLAGS)
    target_compile_options(oehostSzrTest PRIVATE ${OEHOST_SANITIZE_FLAGS})
    target_link_options(oehostSzrTest PRIVATE ${OEHOST_SANITIZE_FLAGS})
  endif()
endif()
