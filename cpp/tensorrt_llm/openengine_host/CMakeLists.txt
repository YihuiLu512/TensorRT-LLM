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

# trtllm-openengine-host: C++ OpenEngine engine host that attaches to rank0 as a
# multi-frontend "classic" frontend. Two ways to build it:
#
# * In tree: configure cpp/ with -DBUILD_OPENENGINE_HOST=ON (default OFF; OFF
#   leaves the regular build untouched). Links the tensorrt_llm target.
# * Standalone: use this directory as the CMake source dir. It takes headers and
#   .proto files from the source tree and links an installed libtensorrt_llm.so
#   (OEHOST_TRTLLM_LIB), so the host builds without compiling TRT-LLM.
#
# gRPC / protobuf: find_package(gRPC CONFIG) first (pass -DCMAKE_PREFIX_PATH=
# <prebuilt prefix> in development); when not found, the "grpc" entry of
# 3rdparty/fetch_content.json is fetched and built (protobuf and abseil come
# from its submodules). OEHOST_BUILD_HOST=OFF builds only the dependency-free
# libraries and their tests.

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.25)
  project(trtllm_openengine_host LANGUAGES CXX)
  set(OEHOST_STANDALONE ON)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
  get_filename_component(OEHOST_REPO_ROOT
                         "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
  option(OEHOST_BUILD_TESTS "Build the openengine_host unit tests" ON)
else()
  set(OEHOST_STANDALONE OFF)
  set(OEHOST_REPO_ROOT "${TRT_LLM_ROOT_DIR}")
  set(OEHOST_BUILD_TESTS ${BUILD_TESTS})
endif()

option(OEHOST_BUILD_HOST
       "Build trtllm-openengine-host (needs gRPC, ZeroMQ, libtensorrt_llm)" ON)
option(OEHOST_BUILD_FUZZERS
       "Build fuzz targets (libFuzzer with Clang, corpus replay otherwise)" OFF)
set(OEHOST_SANITIZE
    ""
    CACHE
      STRING
      "Sanitizers for the openengine_host targets only, e.g. address;undefined")
set(OEHOST_TRTLLM_LIB
    "/usr/local/lib/python3.12/dist-packages/tensorrt_llm/libs/libtensorrt_llm.so"
    CACHE FILEPATH "Standalone build: installed libtensorrt_llm.so to link")

include(FetchContent)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/oehostDependencies.cmake)

# Sanitizer flags are scoped to the targets defined here and in the tests.
set(OEHOST_SANITIZE_FLAGS)
if(OEHOST_SANITIZE)
  string(REPLACE ";" "," _oehost_san "${OEHOST_SANITIZE}")
  set(OEHOST_SANITIZE_FLAGS -fsanitize=${_oehost_san} -fno-omit-frame-pointer
                            -fno-sanitize-recover=all)
endif()

function(oehost_target_options target)
  target_compile_features(${target} PUBLIC cxx_std_20)
  if(OEHOST_BUILD_FUZZERS AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Coverage feedback for libFuzzer from the libraries, not only the target.
    target_compile_options(${target} PRIVATE -fsanitize=fuzzer-no-link)
  endif()
  if(OEHOST_SANITIZE_FLAGS)
    target_compile_options(${target} PRIVATE ${OEHOST_SANITIZE_FLAGS})
    target_link_options(${target} PUBLIC ${OEHOST_SANITIZE_FLAGS})
  endif()
endfunction()

set(OEHOST_INCLUDE_ROOT "${OEHOST_REPO_ROOT}/cpp")

# Pickle subset: no dependencies.
add_library(oehost_pickle STATIC pickle/ast.cpp pickle/decoder.cpp
                                 pickle/encoder.cpp)
target_include_directories(oehost_pickle PUBLIC ${OEHOST_INCLUDE_ROOT})
set_target_properties(oehost_pickle PROPERTIES POSITION_INDEPENDENT_CODE ON)
oehost_target_options(oehost_pickle)

# IPC frame signing and attach configuration.
add_library(oehost_core STATIC hmacFrame.cpp attach.cpp)
target_link_libraries(oehost_core PUBLIC oehost_pickle OpenSSL::Crypto
                                         oehost::json)
set_target_properties(oehost_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
oehost_target_options(oehost_core)

if(OEHOST_BUILD_HOST)
  oehost_generate_protos(oehost_proto)
  oehost_target_options(oehost_proto)
  oehost_target_options(oehost_proto_msgs)

  # Engine host core: gRPC server, streams, formatting of engine events,
  # Control, self-report, adapter loading (oehost_adapter.h). No
  # libtensorrt_llm, no ZeroMQ.
  add_library(
    oehost_hostcore STATIC
    adapterLoader.cpp
    cliOptions.cpp
    coalesce.cpp
    coreCapability.cpp
    coreControl.cpp
    coreRuntime.cpp
    diag.cpp
    eventFormatter.cpp
    hostLog.cpp
    hostServiceTable.cpp
    hostServices.cpp
    segTime.cpp
    streamTable.cpp)
  target_link_libraries(
    oehost_hostcore PUBLIC oehost_core oehost_proto oehost::json
                           OpenSSL::Crypto Threads::Threads ${CMAKE_DL_LIBS})
  # diag.cpp reports the source tree's version (executor/version.h, header
  # only); the core does not link libtensorrt_llm.
  target_include_directories(
    oehost_hostcore SYSTEM
    PRIVATE $<TARGET_PROPERTY:oehost_trtllm,INTERFACE_INCLUDE_DIRECTORIES>)
  set_target_properties(oehost_hostcore PROPERTIES POSITION_INDEPENDENT_CODE ON)
  oehost_target_options(oehost_hostcore)
  # The generated proto headers (shared by oehost_proto and oehost_proto_msgs)
  # exist before any consumer compiles, whichever targets a build asks for.
  add_dependencies(oehost_hostcore oehost_proto oehost_proto_msgs)

  # The TRT-LLM adapter's sources. Built twice: into libtrtllm_oeh_adapter.so
  # (with adapterShim.cpp in place of the core's logging and injection) and, for
  # the unit tests and the in-process classes below, against the core.
  set(OEHOST_TRTLLM_ADAPTER_SOURCES
      capability.cpp
      formatter.cpp
      ipcChannel.cpp
      launcherControl.cpp
      responseDecoder.cpp
      resultCodec.cpp
      trtllmBridge.cpp
      trtllmDiag.cpp)
  add_library(oehost_trtllm_side STATIC ${OEHOST_TRTLLM_ADAPTER_SOURCES})
  target_link_libraries(
    oehost_trtllm_side PUBLIC oehost_hostcore oehost_core oehost_proto
                              oehost::zmq oehost::trtllm Threads::Threads)
  set_target_properties(oehost_trtllm_side PROPERTIES POSITION_INDEPENDENT_CODE
                                                      ON)
  add_dependencies(oehost_trtllm_side oehost_proto oehost_proto_msgs)
  oehost_target_options(oehost_trtllm_side)

  # The S3 classes (GenerateRuntime, ControlPlane) over the core and the TRT-LLM
  # adapter in one process: what the unit tests exercise.
  add_library(oehost_host STATIC control.cpp generateReactor.cpp)
  target_link_libraries(
    oehost_host
    PUBLIC oehost_hostcore
           oehost_trtllm_side
           oehost_core
           oehost_proto
           oehost::zmq
           oehost::trtllm
           Threads::Threads)
  set_target_properties(oehost_host PROPERTIES POSITION_INDEPENDENT_CODE ON)
  oehost_target_options(oehost_host)

  # RequestBuilder (request direction) sources.
  set(OEHOST_REQUEST_SOURCES)
  foreach(_src requestBuilder.cpp requestRules.cpp)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${_src})
      list(APPEND OEHOST_REQUEST_SOURCES ${_src})
    endif()
  endforeach()
  if(OEHOST_REQUEST_SOURCES)
    # The startup validation request set (D-04 step 4) is compiled into the
    # host, so the launcher does not have to ship it.
    set(OEHOST_STARTUP_REQUESTS
        "${OEHOST_REPO_ROOT}/tests/unittest/grpc/openengine/d1_corpus/w5_startup_requests.jsonl"
        CACHE FILEPATH "jsonl request set of the startup validation")
    file(READ "${OEHOST_STARTUP_REQUESTS}" OEHOST_STARTUP_REQUESTS_TEXT)
    set_property(
      DIRECTORY
      APPEND
      PROPERTY CMAKE_CONFIGURE_DEPENDS "${OEHOST_STARTUP_REQUESTS}")
    set(_oehost_startup_cpp
        ${CMAKE_CURRENT_BINARY_DIR}/gen/oehostStartupRequests.cpp)
    file(
      CONFIGURE
      OUTPUT
      ${_oehost_startup_cpp}
      CONTENT
      "// Generated from @OEHOST_STARTUP_REQUESTS@ by CMake; do not edit.\n\
namespace tensorrt_llm::oehost\n{\n\
extern char const* const kBuiltinStartupRequests;\n\
char const* const kBuiltinStartupRequests = R\"d1jsonl(@OEHOST_STARTUP_REQUESTS_TEXT@)d1jsonl\";\n\
} // namespace tensorrt_llm::oehost\n"
      @ONLY)
    list(APPEND OEHOST_REQUEST_SOURCES startupValidation.cpp
         ${_oehost_startup_cpp})
    add_library(oehost_request STATIC ${OEHOST_REQUEST_SOURCES})
    add_dependencies(oehost_request oehost_proto oehost_proto_msgs)
    target_link_libraries(oehost_request PUBLIC oehost_host)
    set_target_properties(oehost_request PROPERTIES POSITION_INDEPENDENT_CODE
                                                    ON)
    oehost_target_options(oehost_request)
  endif()
endif()

if(OEHOST_BUILD_HOST AND TARGET oehost_request)
  # libtrtllm_oeh_adapter.so: the TRT-LLM engine adapter, loaded by the host
  # with dlopen. It exports only oeh_adapter_create; protobuf, abseil and the
  # adapter's own code stay local to it (version script, -Bsymbolic), and it
  # does not link gRPC (the host's call_unary carries its launcher calls).
  add_library(
    trtllm_oeh_adapter SHARED
    ${OEHOST_TRTLLM_ADAPTER_SOURCES}
    adapterShim.cpp
    eventFormatter.cpp
    requestBuilder.cpp
    requestRules.cpp
    segTime.cpp
    startupValidation.cpp
    trtllmAdapter.cpp
    ${_oehost_startup_cpp})
  target_include_directories(
    trtllm_oeh_adapter
    PRIVATE ${OEHOST_INCLUDE_ROOT}
            $<TARGET_PROPERTY:${OEHOST_GRPCPP},INTERFACE_INCLUDE_DIRECTORIES>)
  target_link_libraries(
    trtllm_oeh_adapter PRIVATE oehost_core oehost_proto_msgs oehost::zmq
                               oehost::trtllm oehost::json Threads::Threads)
  set_target_properties(
    trtllm_oeh_adapter
    PROPERTIES OUTPUT_NAME trtllm_oeh_adapter LIBRARY_OUTPUT_DIRECTORY
                                              ${CMAKE_CURRENT_BINARY_DIR}
               CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
  target_link_options(
    trtllm_oeh_adapter PRIVATE
    -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/trtllmAdapter.map
    -Wl,-Bsymbolic -Wl,--exclude-libs,ALL -Wl,--no-undefined)
  oehost_target_options(trtllm_oeh_adapter)
  if(OEHOST_TRTLLM_RPATH)
    set_target_properties(trtllm_oeh_adapter PROPERTIES BUILD_RPATH
                                                        ${OEHOST_TRTLLM_RPATH})
  endif()

  add_dependencies(trtllm_oeh_adapter oehost_proto oehost_proto_msgs)

  add_executable(trtllm-openengine-host main.cpp)
  target_link_libraries(trtllm-openengine-host PRIVATE oehost_hostcore)
  add_dependencies(trtllm-openengine-host trtllm_oeh_adapter)
  oehost_target_options(trtllm-openengine-host)
  execute_process(
    COMMAND git -C ${OEHOST_REPO_ROOT} rev-parse --short=10 HEAD
    OUTPUT_VARIABLE _oehost_sha
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(NOT _oehost_sha)
    set(_oehost_sha unknown)
  endif()
  string(REPLACE ";" "," _oehost_san_info "${OEHOST_SANITIZE}")
  target_compile_definitions(
    trtllm-openengine-host PRIVATE OEHOST_GIT_SHA="${_oehost_sha}"
                                   OEHOST_SANITIZE_INFO="${_oehost_san_info}")
  target_compile_definitions(trtllm_oeh_adapter
                             PRIVATE OEHOST_GIT_SHA="${_oehost_sha}")
  if(OEHOST_TRTLLM_RPATH)
    set_target_properties(trtllm-openengine-host
                          PROPERTIES BUILD_RPATH ${OEHOST_TRTLLM_RPATH})
  endif()
  if(NOT OEHOST_STANDALONE)
    install(TARGETS trtllm-openengine-host RUNTIME DESTINATION bin)
    install(TARGETS trtllm_oeh_adapter LIBRARY DESTINATION bin)
  endif()
elseif(OEHOST_BUILD_HOST)
  message(WARNING "openengine_host: requestBuilder.cpp is missing; "
                  "trtllm-openengine-host is not built")
endif()

if(OEHOST_BUILD_FUZZERS)
  add_subdirectory(fuzz)
endif()

add_subdirectory(adapters)

if(OEHOST_STANDALONE AND OEHOST_BUILD_TESTS)
  enable_testing()
  oehost_standalone_gtest_support()
  add_subdirectory(${OEHOST_REPO_ROOT}/cpp/tests/unit_tests/openengine_host
                   ${CMAKE_BINARY_DIR}/tests)
endif()

# S-ZR replay stub of the E16 performance experiment (test tool, tools/szr/).
# Default OFF: the regular host build and its tests are unchanged.
option(OEHOST_BUILD_SZR
       "Build the S-ZR replay stub of the E16 experiment (test tool)" OFF)
if(OEHOST_BUILD_SZR AND OEHOST_BUILD_HOST)
  add_subdirectory(tools/szr)
endif()
