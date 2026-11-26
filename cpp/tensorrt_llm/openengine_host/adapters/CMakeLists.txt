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

# Engine adapters of the OpenEngine engine host (C ABI of ../oehost_adapter.h).
# Two ways to build:
#
# * From ../CMakeLists.txt: add_subdirectory(adapters) after the libraries are
#   defined; the tests come from cpp/tests/unit_tests/openengine_host/adapters
#   (add_subdirectory(adapters) in that directory's CMakeLists.txt).
# * Standalone: use this directory as the CMake source dir. It needs neither
#   gRPC nor libtensorrt_llm: it builds the adapters, their unit tests and the
#   adapter conformance suite (googletest and nlohmann/json come from
#   3rdparty/fetch_content.json).

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.25)
  project(trtllm_oehost_adapters LANGUAGES CXX)
  set(OEHOST_STANDALONE ON)
  set(OEHOST_ADAPTERS_STANDALONE ON)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
  get_filename_component(OEHOST_REPO_ROOT
                         "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
  set(OEHOST_INCLUDE_ROOT "${OEHOST_REPO_ROOT}/cpp")
  option(OEHOST_BUILD_TESTS "Build the adapter tests and conformance suite" ON)
  set(OEHOST_BUILD_HOST OFF)
  set(OEHOST_SANITIZE
      ""
      CACHE STRING "Sanitizers of the adapter targets, e.g. address;undefined")
  include(FetchContent)
  include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/oehostDependencies.cmake)
  set(OEHOST_SANITIZE_FLAGS)
  if(OEHOST_SANITIZE)
    string(REPLACE ";" "," _oehost_san "${OEHOST_SANITIZE}")
    set(OEHOST_SANITIZE_FLAGS -fsanitize=${_oehost_san} -fno-omit-frame-pointer
                              -fno-sanitize-recover=all)
  endif()
  function(oehost_target_options target)
    target_compile_features(${target} PUBLIC cxx_std_20)
    if(OEHOST_SANITIZE_FLAGS)
      target_compile_options(${target} PRIVATE ${OEHOST_SANITIZE_FLAGS})
      target_link_options(${target} PUBLIC ${OEHOST_SANITIZE_FLAGS})
    endif()
  endfunction()
else()
  set(OEHOST_ADAPTERS_STANDALONE OFF)
endif()

if(NOT OEHOST_ADAPTERS_GIT_SHA)
  execute_process(
    COMMAND git -C ${OEHOST_REPO_ROOT} rev-parse --short=10 HEAD
    OUTPUT_VARIABLE OEHOST_ADAPTERS_GIT_SHA
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(NOT OEHOST_ADAPTERS_GIT_SHA)
    set(OEHOST_ADAPTERS_GIT_SHA unknown)
  endif()
endif()
set(OEHOST_ADAPTERS_VERSION "1.0+${OEHOST_ADAPTERS_GIT_SHA}")

add_subdirectory(null)

if(OEHOST_ADAPTERS_STANDALONE AND OEHOST_BUILD_TESTS)
  enable_testing()
  oehost_standalone_gtest_support()
  add_subdirectory(
    ${OEHOST_REPO_ROOT}/cpp/tests/unit_tests/openengine_host/adapters
    ${CMAKE_BINARY_DIR}/tests)
endif()
