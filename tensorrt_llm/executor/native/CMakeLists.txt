# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0
#
# Standalone or in-tree CMake build for the rank-0 native C++ gRPC Callback
# server (`_serve_engine_native`) serving `trtllm.serve_engine.v1` (v1.1).

cmake_minimum_required(VERSION 3.24)
project(trtllm_serve_engine_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

# Locate nanobind via Python
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE NB_DIR
  RESULT_VARIABLE NB_RC)
if(NOT NB_RC EQUAL 0 OR NOT EXISTS "${NB_DIR}")
  message(
    FATAL_ERROR "nanobind CMake dir not found (python=${Python_EXECUTABLE})")
endif()
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

# Locate gRPC + Protobuf + Abseil (supports prebuilt static PIC prefix via
# CMAKE_PREFIX_PATH)
find_package(Protobuf CONFIG REQUIRED)
find_package(gRPC CONFIG REQUIRED)

get_filename_component(TRTLLM_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.."
                       ABSOLUTE)
set(PROTO_ROOT
    "${TRTLLM_REPO_ROOT}/tensorrt_llm/contracts/serve_engine/v1/proto")
set(HEALTH_PROTO_DIR
    ""
    CACHE PATH "Directory containing grpc/health/v1/health.proto")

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
      "HEALTH_PROTO_DIR not set and grpc/health/v1/health.proto not found in CMAKE_PREFIX_PATH"
  )
endif()

find_program(
  PROTOC_BIN protoc
  HINTS ${CMAKE_PREFIX_PATH}
  PATH_SUFFIXES bin REQUIRED)

set(PROTO_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_proto")
file(MAKE_DIRECTORY "${PROTO_GEN_DIR}")

set(SERVE_ENGINE_PROTOS
    "trtllm/serve_engine/v1/common.proto"
    "trtllm/serve_engine/v1/capabilities.proto"
    "trtllm/serve_engine/v1/disagg.proto"
    "trtllm/serve_engine/v1/stats.proto"
    "trtllm/serve_engine/v1/request.proto"
    "trtllm/serve_engine/v1/output.proto"
    "trtllm/serve_engine/v1/session.proto"
    "trtllm/serve_engine/v1/control.proto")

set(PROTO_SRCS "")
foreach(_rel IN LISTS SERVE_ENGINE_PROTOS)
  string(REGEX REPLACE "\\.proto$" ".pb.cc" _cc "${_rel}")
  string(REGEX REPLACE "\\.proto$" ".pb.h" _hh "${_rel}")
  add_custom_command(
    OUTPUT "${PROTO_GEN_DIR}/${_cc}" "${PROTO_GEN_DIR}/${_hh}"
    COMMAND "${PROTOC_BIN}" -I "${PROTO_ROOT}" "--cpp_out=${PROTO_GEN_DIR}"
            "${PROTO_ROOT}/${_rel}"
    DEPENDS "${PROTO_ROOT}/${_rel}"
    COMMENT "Generating C++ protobuf for ${_rel}"
    VERBATIM)
  list(APPEND PROTO_SRCS "${PROTO_GEN_DIR}/${_cc}")
endforeach()

add_custom_command(
  OUTPUT "${PROTO_GEN_DIR}/grpc/health/v1/health.pb.cc"
         "${PROTO_GEN_DIR}/grpc/health/v1/health.pb.h"
  COMMAND "${PROTOC_BIN}" -I "${HEALTH_PROTO_DIR}" "--cpp_out=${PROTO_GEN_DIR}"
          "${HEALTH_PROTO_DIR}/grpc/health/v1/health.proto"
  DEPENDS "${HEALTH_PROTO_DIR}/grpc/health/v1/health.proto"
  COMMENT "Generating C++ protobuf for grpc/health/v1/health.proto"
  VERBATIM)
list(APPEND PROTO_SRCS "${PROTO_GEN_DIR}/grpc/health/v1/health.pb.cc")

add_library(serve_engine_v1_proto STATIC ${PROTO_SRCS})
target_include_directories(serve_engine_v1_proto PUBLIC "${PROTO_GEN_DIR}")
target_link_libraries(serve_engine_v1_proto PUBLIC protobuf::libprotobuf)

nanobind_add_module(_serve_engine_native
                    "${CMAKE_CURRENT_SOURCE_DIR}/serveEngineService.cpp")
target_compile_definitions(
  _serve_engine_native PRIVATE TRTLLM_SERVE_ENGINE_NATIVE_STANDALONE_MODULE=1)
target_include_directories(
  _serve_engine_native PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${PROTO_GEN_DIR}")
target_link_libraries(
  _serve_engine_native
  PRIVATE serve_engine_v1_proto gRPC::grpc++_unsecure gRPC::grpc++
          protobuf::libprotobuf Threads::Threads)
