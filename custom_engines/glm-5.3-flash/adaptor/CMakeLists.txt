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
#
# Pure C++ gRPC Callback server for GLM-5.3-Flash (`glm5-serve-grpc`). Supports
# two standalone build modes (plus parent-target reuse if `glm5_core` exists):
# 1. Host-only CPU build (`-DGLM_SERVE_ENGINE_HOST_ONLY=ON`): builds
# `glm5-serve-grpc` (MockG1Engine only), `test_glm_serve_engine_cpp`, and
# `test_min_tokens` without CUDA or `glm5_core`. 2. Prebuilt static library
# (`-DGLM5_CORE_LIB=/path/to/libglm5_core.a`): links against `libglm5_core.a`
# built from `..` plus CUDA/NCCL libraries.

cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(glm5_serve_engine_grpc LANGUAGES CXX)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE
        Release
        CACHE STRING "Build type" FORCE)
  endif()
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

option(GLM_SERVE_ENGINE_HOST_ONLY
       "Build host-only without CUDA/glm5_core (MockG1Engine only)" OFF)
set(GLM5_CORE_LIB
    ""
    CACHE FILEPATH
          "Optional path to prebuilt libglm5_core.a for standalone linking")
set(GLM_ENGINE_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
    CACHE PATH "Path to GLM-5.3-Flash engine root directory")
get_filename_component(GLM_ENGINE_ROOT "${GLM_ENGINE_ROOT}" ABSOLUTE)

set(TEKIT_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/../../.."
    CACHE PATH "Path to TensorRT-LLM repository root")
get_filename_component(TEKIT_ROOT "${TEKIT_ROOT}" ABSOLUTE)

set(PROTO_ROOT
    "${TEKIT_ROOT}/contracts"
    CACHE PATH "Directory containing engine/v1/*.proto definitions")
get_filename_component(PROTO_ROOT "${PROTO_ROOT}" ABSOLUTE)

set(HEALTH_PROTO_DIR
    ""
    CACHE PATH "Directory containing grpc/health/v1/health.proto")

find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(absl CONFIG QUIET)
find_package(utf8_range CONFIG QUIET)
find_package(Protobuf CONFIG QUIET)
if(NOT Protobuf_FOUND)
  find_package(Protobuf REQUIRED)
endif()
find_package(gRPC CONFIG REQUIRED)

find_path(
  UTF8_RANGE_INCLUDE_DIR utf8_validity.h
  HINTS ${CMAKE_PREFIX_PATH}
  PATH_SUFFIXES include include/utf8_range)

if(NOT EXISTS "${PROTO_ROOT}/engine/v1/session.proto")
  message(
    FATAL_ERROR
      "PROTO_ROOT (${PROTO_ROOT}) does not contain engine/v1/session.proto")
endif()

if(NOT HEALTH_PROTO_DIR
   AND EXISTS
       "${TEKIT_ROOT}/tensorrt_llm/executor/native/proto/grpc/health/v1/health.proto"
)
  set(HEALTH_PROTO_DIR "${TEKIT_ROOT}/tensorrt_llm/executor/native/proto")
endif()
if(NOT HEALTH_PROTO_DIR)
  foreach(_prefix IN LISTS CMAKE_PREFIX_PATH)
    if(EXISTS "${_prefix}/share/d1-protos/grpc/health/v1/health.proto")
      set(HEALTH_PROTO_DIR "${_prefix}/share/d1-protos")
      break()
    endif()
  endforeach()
endif()
if(NOT HEALTH_PROTO_DIR OR NOT EXISTS
                           "${HEALTH_PROTO_DIR}/grpc/health/v1/health.proto")
  message(
    FATAL_ERROR
      "HEALTH_PROTO_DIR not set and grpc/health/v1/health.proto not found")
endif()

if(TARGET protobuf::protoc)
  set(PROTOC_BIN $<TARGET_FILE:protobuf::protoc>)
else()
  find_program(
    PROTOC_BIN protoc
    HINTS ${CMAKE_PREFIX_PATH}
    PATH_SUFFIXES bin REQUIRED)
endif()
set(PROTO_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_proto")
file(MAKE_DIRECTORY "${PROTO_GEN_DIR}")

set(SE_PROTOS
    "engine/v1/common.proto"
    "engine/v1/capabilities.proto"
    "engine/v1/disagg.proto"
    "engine/v1/stats.proto"
    "engine/v1/request.proto"
    "engine/v1/output.proto"
    "engine/v1/session.proto"
    "engine/v1/control.proto")

set(SE_PROTO_FILES "")
foreach(_rel IN LISTS SE_PROTOS)
  list(APPEND SE_PROTO_FILES "${PROTO_ROOT}/${_rel}")
endforeach()

set(PROTO_SRCS "")
foreach(_rel IN LISTS SE_PROTOS)
  string(REGEX REPLACE "\\.proto$" ".pb.cc" _cc "${_rel}")
  string(REGEX REPLACE "\\.proto$" ".pb.h" _hh "${_rel}")
  add_custom_command(
    OUTPUT "${PROTO_GEN_DIR}/${_cc}" "${PROTO_GEN_DIR}/${_hh}"
    COMMAND "${PROTOC_BIN}" -I "${PROTO_ROOT}" "--cpp_out=${PROTO_GEN_DIR}"
            "${PROTO_ROOT}/${_rel}"
    DEPENDS ${SE_PROTO_FILES}
    VERBATIM)
  list(APPEND PROTO_SRCS "${PROTO_GEN_DIR}/${_cc}")
endforeach()

add_custom_command(
  OUTPUT "${PROTO_GEN_DIR}/grpc/health/v1/health.pb.cc"
         "${PROTO_GEN_DIR}/grpc/health/v1/health.pb.h"
  COMMAND "${PROTOC_BIN}" -I "${HEALTH_PROTO_DIR}" "--cpp_out=${PROTO_GEN_DIR}"
          "${HEALTH_PROTO_DIR}/grpc/health/v1/health.proto"
  DEPENDS "${HEALTH_PROTO_DIR}/grpc/health/v1/health.proto"
  VERBATIM)
list(APPEND PROTO_SRCS "${PROTO_GEN_DIR}/grpc/health/v1/health.pb.cc")

add_library(glm_se_proto STATIC ${PROTO_SRCS})
target_include_directories(glm_se_proto PUBLIC "${PROTO_GEN_DIR}")
if(UTF8_RANGE_INCLUDE_DIR)
  target_include_directories(glm_se_proto PUBLIC "${UTF8_RANGE_INCLUDE_DIR}")
endif()
target_link_libraries(glm_se_proto PUBLIC protobuf::libprotobuf)
if(TARGET utf8_range::utf8_validity)
  target_link_libraries(glm_se_proto PUBLIC utf8_range::utf8_validity)
endif()

if(TARGET gRPC::grpc++_unsecure)
  set(GLM_GRPC_CPP_TARGET gRPC::grpc++_unsecure)
else()
  set(GLM_GRPC_CPP_TARGET gRPC::grpc++)
endif()

add_library(glm_se_lib STATIC "${CMAKE_CURRENT_SOURCE_DIR}/protocol.cpp"
                              "${CMAKE_CURRENT_SOURCE_DIR}/server.cpp")
target_include_directories(
  glm_se_lib PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}" "${GLM_ENGINE_ROOT}/csrc"
                    "${GLM_ENGINE_ROOT}/third_party" "${PROTO_GEN_DIR}")
# engine.h includes <nccl.h> and CUDA headers; add include dirs cleanly.
if(NOT GLM_SERVE_ENGINE_HOST_ONLY)
  find_package(CUDAToolkit REQUIRED)
  target_include_directories(glm_se_lib PUBLIC "${CUDAToolkit_INCLUDE_DIRS}")
  find_path(NCCL_INCLUDE_DIR nccl.h
            HINTS "${CUDAToolkit_INCLUDE_DIRS}" /usr/include /usr/local/include
                  /usr/local/cuda/include)
  if(NCCL_INCLUDE_DIR)
    target_include_directories(glm_se_lib PUBLIC "${NCCL_INCLUDE_DIR}")
  endif()
endif()
target_link_libraries(
  glm_se_lib PUBLIC glm_se_proto ${GLM_GRPC_CPP_TARGET} protobuf::libprotobuf
                    OpenSSL::Crypto Threads::Threads)

add_executable(glm5-serve-grpc "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")
target_link_libraries(glm5-serve-grpc PRIVATE glm_se_lib)

if(GLM_SERVE_ENGINE_HOST_ONLY)
  target_compile_definitions(glm_se_lib PUBLIC GLM_SERVE_ENGINE_HOST_ONLY=1)
  target_compile_definitions(glm5-serve-grpc
                             PRIVATE GLM_SERVE_ENGINE_HOST_ONLY=1)
elseif(TARGET glm5_core)
  target_link_libraries(glm5-serve-grpc PRIVATE glm5_core)
elseif(GLM5_CORE_LIB AND EXISTS "${GLM5_CORE_LIB}")
  find_library(NCCL_LIB nccl REQUIRED)
  target_link_libraries(
    glm5-serve-grpc PRIVATE "${GLM5_CORE_LIB}" CUDA::cudart CUDA::cublasLt
                            CUDA::cublas ${NCCL_LIB})
else()
  message(
    FATAL_ERROR
      "Need target glm5_core, GLM5_CORE_LIB, or GLM_SERVE_ENGINE_HOST_ONLY=ON")
endif()

# C++ host unit test binary using MockG1Engine (runs on CPU without GPU).
set(GLM_ADAPTOR_TESTS_DIR "${GLM_ENGINE_ROOT}/tests/adaptor")
if(EXISTS "${GLM_ADAPTOR_TESTS_DIR}/test_glm_serve_engine_cpp.cpp")
  add_executable(test_glm_serve_engine_cpp
                 "${GLM_ADAPTOR_TESTS_DIR}/test_glm_serve_engine_cpp.cpp")
  target_link_libraries(test_glm_serve_engine_cpp PRIVATE glm_se_lib)
  if(GLM_SERVE_ENGINE_HOST_ONLY)
    target_compile_definitions(test_glm_serve_engine_cpp
                               PRIVATE GLM_SERVE_ENGINE_HOST_ONLY=1)
  elseif(TARGET glm5_core)
    target_link_libraries(test_glm_serve_engine_cpp PRIVATE glm5_core)
  elseif(GLM5_CORE_LIB AND EXISTS "${GLM5_CORE_LIB}")
    target_link_libraries(
      test_glm_serve_engine_cpp PRIVATE "${GLM5_CORE_LIB}" CUDA::cudart
                                        CUDA::cublasLt CUDA::cublas ${NCCL_LIB})
  endif()
endif()

# Host-only C++ unit test for min_tokens helper functions.
if(EXISTS "${GLM_ADAPTOR_TESTS_DIR}/test_min_tokens.cpp")
  add_executable(test_min_tokens "${GLM_ADAPTOR_TESTS_DIR}/test_min_tokens.cpp")
  target_include_directories(test_min_tokens PRIVATE "${GLM_ENGINE_ROOT}/csrc")
endif()
