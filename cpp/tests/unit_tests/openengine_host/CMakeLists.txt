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

# Unit tests of trtllm-openengine-host (cpp/tensorrt_llm/openengine_host). Used
# by the in-tree build (BUILD_OPENENGINE_HOST=ON) and by the standalone build of
# that directory. The corpus tests read D1_CORPUS_DIR (written by
# tests/unittest/grpc/openengine/d1_corpus/gen_corpus.py) and skip without it.

if(NOT TARGET openengine-host-tests)
  add_custom_target(openengine-host-tests)
endif()

function(oehost_test name)
  add_tllm_gtest(
    ${name}
    OWNER
    openengine-host
    SOURCES
    ${ARGN}
    LINK_LIBRARIES
    oehost_core
    OpenSSL::Crypto
    LABELS
    "unit;openengine_host;host")
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  if(OEHOST_SANITIZE_FLAGS)
    target_compile_options(${name} PRIVATE ${OEHOST_SANITIZE_FLAGS})
    target_link_options(${name} PRIVATE ${OEHOST_SANITIZE_FLAGS})
  endif()
endfunction()

oehost_test(oehostPickleTest pickleTest.cpp)
oehost_test(oehostPickleCorpusTest pickleCorpusTest.cpp)
oehost_test(oehostHmacFrameTest hmacFrameTest.cpp)
oehost_test(oehostAttachTest attachTest.cpp)
