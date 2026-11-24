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

# Tests of the engine adapters (cpp/tensorrt_llm/openengine_host/adapters):
#
# * oehostNullAdapterTest: unit tests of the null adapter and of the exception
#   guards of oehost_adapter.hpp.
# * oehostAdapterConformanceTest: the adapter conformance suite (report 12
#   §3.7), adapter and core directions. It loads an adapter .so by path, so it
#   runs against any adapter: --adapter PATH --adapter-config JSON (see
#   conformance/conformanceMain.cpp). The defaults compiled in are this build's
#   null adapter, so plain ctest runs it against NullAdapter.

if(NOT TARGET openengine-host-tests)
  add_custom_target(openengine-host-tests)
endif()

function(oehost_adapter_test name)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "NO_GTEST_MAIN" "" "SOURCES;LIBS")
  set(_main)
  if(ARG_NO_GTEST_MAIN)
    set(_main NO_GTEST_MAIN)
  endif()
  add_tllm_gtest(
    ${name}
    OWNER
    openengine-host
    ${_main}
    SOURCES
    ${ARG_SOURCES}
    LINK_LIBRARIES
    ${ARG_LIBS}
    LABELS
    "unit;openengine_host;adapter")
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
                                             ${OEHOST_INCLUDE_ROOT})
  if(OEHOST_SANITIZE_FLAGS)
    target_compile_options(${name} PRIVATE ${OEHOST_SANITIZE_FLAGS})
    target_link_options(${name} PRIVATE ${OEHOST_SANITIZE_FLAGS})
  endif()
endfunction()

oehost_adapter_test(
  oehostNullAdapterTest
  SOURCES
  nullAdapterTest.cpp
  LIBS
  oehost_null_engine
  oehost::json
  ${CMAKE_DL_LIBS})
add_dependencies(oehostNullAdapterTest null_oeh_adapter)
target_compile_definitions(
  oehostNullAdapterTest
  PRIVATE OEH_NULL_ADAPTER_PATH="$<TARGET_FILE:null_oeh_adapter>")

oehost_adapter_test(
  oehostAdapterConformanceTest
  NO_GTEST_MAIN
  SOURCES
  conformance/conformanceMain.cpp
  conformance/adapterHarness.cpp
  conformance/adapterDirectionTest.cpp
  conformance/coreDirectionTest.cpp
  LIBS
  gtest
  oehost::json
  Threads::Threads
  ${CMAKE_DL_LIBS})
add_dependencies(oehostAdapterConformanceTest null_oeh_adapter)
# Default adapter: the null adapter of this build (its default configs are in
# conformance/conformanceMain.cpp).
target_compile_definitions(
  oehostAdapterConformanceTest
  PRIVATE OEH_CONFORMANCE_DEFAULT_ADAPTER="$<TARGET_FILE:null_oeh_adapter>")

# Negative controls: the null adapter with one deliberate defect per config,
# linked without a version script (conformance/run_negative_controls.sh).
add_library(broken_oeh_adapter SHARED conformance/brokenAdapter.cpp)
target_link_libraries(broken_oeh_adapter PRIVATE oehost_null_engine
                                                 oehost::json)
set_target_properties(broken_oeh_adapter PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                                                    ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(broken_oeh_adapter PRIVATE ${OEHOST_INCLUDE_ROOT})
if(OEHOST_SANITIZE_FLAGS)
  target_compile_options(broken_oeh_adapter PRIVATE ${OEHOST_SANITIZE_FLAGS})
  target_link_options(broken_oeh_adapter PRIVATE ${OEHOST_SANITIZE_FLAGS})
endif()
add_dependencies(oehostAdapterConformanceTest broken_oeh_adapter)

# The TRT-LLM adapter under the same suite (W30-REQUESTS R-4), with the "trtllm"
# fixture (conformance/trtllmFixture.cpp): a fake rank0 per session that decodes
# the adapter's request frames and replays the S-ZR response templates
# (tools/szr), the attach environment, and a fake launcher behind call_unary.
# Only in a tree that builds libtrtllm_oeh_adapter.so. Run it with
# --adapter-config '{"template":"<bundle dir>"[,"launcher_endpoint":"fake:1"]}'
# --fixture-config '{"templates":"<szr.templates.json>"}'.
if(TARGET trtllm_oeh_adapter AND TARGET oehost_core)
  set(_oehost_szr_dir
      ${CMAKE_CURRENT_SOURCE_DIR}/../../../../tensorrt_llm/openengine_host/tools/szr
  )
  oehost_adapter_test(
    oehostTrtllmAdapterConformanceTest
    NO_GTEST_MAIN
    SOURCES
    conformance/conformanceMain.cpp
    conformance/adapterHarness.cpp
    conformance/adapterDirectionTest.cpp
    conformance/coreDirectionTest.cpp
    conformance/trtllmFixture.cpp
    ${_oehost_szr_dir}/szrFrame.cpp
    LIBS
    gtest
    oehost_core
    oehost::zmq
    oehost::json
    OpenSSL::Crypto
    Threads::Threads
    ${CMAKE_DL_LIBS})
  target_include_directories(oehostTrtllmAdapterConformanceTest
                             PRIVATE ${_oehost_szr_dir})
  add_dependencies(oehostTrtllmAdapterConformanceTest trtllm_oeh_adapter)
  target_compile_definitions(
    oehostTrtllmAdapterConformanceTest
    PRIVATE OEH_CONFORMANCE_DEFAULT_ADAPTER="$<TARGET_FILE:trtllm_oeh_adapter>"
            OEH_CONFORMANCE_DEFAULT_FIXTURE="trtllm")
endif()
