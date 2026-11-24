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

# Tests of the Generate data plane: they link the host library (gRPC, ZeroMQ,
# libtensorrt_llm for the Result codec).
if(TARGET oehost_host)
  function(oehost_host_test name)
    oehost_test(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE oehost_host)
    if(OEHOST_TRTLLM_RPATH)
      set_target_properties(${name} PROPERTIES BUILD_RPATH
                                               ${OEHOST_TRTLLM_RPATH})
    endif()
  endfunction()

  oehost_host_test(oehostResponseDecoderTest responseDecoderTest.cpp)
  oehost_host_test(oehostCoalesceTest coalesceTest.cpp)
  oehost_host_test(oehostFormatterTest formatterTest.cpp)
  oehost_host_test(oehostStreamTableTest streamTableTest.cpp)
  oehost_host_test(oehostGenerateReactorTest generateReactorTest.cpp)
  oehost_host_test(oehostControlTest controlTest.cpp)
  oehost_host_test(oehostDiagTest diagTest.cpp)
  oehost_host_test(oehostCapabilityPassthroughTest
                   capabilityPassthroughTest.cpp)
  oehost_host_test(oehostCoreRobustnessTest coreRobustnessTest.cpp)

  # Process-level exit paths of the host, with a test adapter whose start()
  # fails while one of its threads still reports into the host.
  if(TARGET trtllm-openengine-host)
    add_library(oehost_dying_start_adapter SHARED dyingStartAdapter.cpp)
    target_include_directories(oehost_dying_start_adapter
                               PRIVATE ${OEHOST_INCLUDE_ROOT})
    target_link_libraries(oehost_dying_start_adapter PRIVATE Threads::Threads)
    if(OEHOST_SANITIZE_FLAGS)
      target_compile_options(oehost_dying_start_adapter
                             PRIVATE ${OEHOST_SANITIZE_FLAGS})
      target_link_options(oehost_dying_start_adapter PRIVATE
                          ${OEHOST_SANITIZE_FLAGS})
    endif()
    oehost_test(oehostHostExitTest hostExitTest.cpp)
    add_dependencies(oehostHostExitTest oehost_dying_start_adapter
                     trtllm-openengine-host)
    target_compile_definitions(
      oehostHostExitTest
      PRIVATE
        OEH_TEST_HOST_BIN="$<TARGET_FILE:trtllm-openengine-host>"
        OEH_TEST_DYING_START_ADAPTER="$<TARGET_FILE:oehost_dying_start_adapter>"
    )
  endif()
endif()

# RequestBuilder tests and the request corpus driver (only when the
# request-direction sources are present, see ../../../tensorrt_llm/
# openengine_host/CMakeLists.txt).
if(TARGET oehost_request)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/requestBuilderTest.cpp)
    oehost_host_test(oehostRequestBuilderTest requestBuilderTest.cpp)
    target_link_libraries(oehostRequestBuilderTest PRIVATE oehost_request)
  endif()
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/requestCorpusTool.cpp)
    add_executable(oehostRequestCorpusTool requestCorpusTool.cpp)
    target_link_libraries(oehostRequestCorpusTool PRIVATE oehost_request)
    target_include_directories(oehostRequestCorpusTool
                               PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if(OEHOST_SANITIZE_FLAGS)
      target_compile_options(oehostRequestCorpusTool
                             PRIVATE ${OEHOST_SANITIZE_FLAGS})
    endif()
    if(OEHOST_TRTLLM_RPATH)
      set_target_properties(oehostRequestCorpusTool
                            PROPERTIES BUILD_RPATH ${OEHOST_TRTLLM_RPATH})
    endif()
  endif()
endif()

add_subdirectory(adapters)
