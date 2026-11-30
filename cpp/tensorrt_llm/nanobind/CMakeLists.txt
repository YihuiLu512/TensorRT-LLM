# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION &
# AFFILIATES. All rights reserved. SPDX-License-Identifier: Apache-2.0

set(TRTLLM_NB_MODULE bindings)
set(TRTLLM_NB_MODULE
    ${TRTLLM_NB_MODULE}
    PARENT_SCOPE)

set(SRCS
    batch_manager/algorithms.cpp
    batch_manager/bindings.cpp
    batch_manager/cacheTransceiver.cpp
    batch_manager/kvCacheConnector.cpp
    batch_manager/kvCacheManager.cpp
    batch_manager/kvCacheManagerV2Utils.cpp
    batch_manager/kvCacheManagerV2.cpp
    common/tllmExceptions.cpp
    executor/bindings.cpp
    executor/executorConfig.cpp
    executor/request.cpp
    kvCacheCompression/bindings.cpp
    process_group/bindings.cpp
    runtime/bindings.cpp
    runtime/hostfunc.cpp
    runtime/moeBindings.cpp
    suffixAutomaton/bindings.cpp
    testing/kvCacheManagerTestUtilBinding.cpp
    userbuffers/bindings.cpp
    thop/bindings.cpp
    visual_gen/coordinatorWatchdog.cpp
    bindings.cpp)

include_directories(${PROJECT_SOURCE_DIR}/include)

# KV Cache Manager V2 include directory (global, needed during compilation of
# SRCS) NOTE: PROJECT_SOURCE_DIR = cpp/ (build_wheel.py passes cpp/ as -S), so
# batch_manager is one level down and the vendored SHA-256 is at
# tensorrt_llm/common/sha256.
set(KV_CACHE_MANAGER_V2_INCLUDE
    ${PROJECT_SOURCE_DIR}/tensorrt_llm/batch_manager)
include_directories(${KV_CACHE_MANAGER_V2_INCLUDE}
                    ${PROJECT_SOURCE_DIR}/tensorrt_llm/common/sha256)

# NOSTRIP: Disable stripping for BOLT compatibility (requires --emit-relocs)
if(ENABLE_BOLT_COMPATIBLE)
  nanobind_add_module(${TRTLLM_NB_MODULE} NOSTRIP ${SRCS})
else()
  nanobind_add_module(${TRTLLM_NB_MODULE} ${SRCS})
endif()

# SHA-256 symbols are provided by tensorrt_llm_batch_manager_static (via the
# shared lib). Only add the include directory so headers resolve during
# compilation of kvCacheManagerV2.cpp.
target_include_directories(
  ${TRTLLM_NB_MODULE} PRIVATE ${PROJECT_SOURCE_DIR}/tensorrt_llm/common/sha256)
target_include_directories(${TRTLLM_NB_MODULE}
                           PRIVATE ${TRTLLM_FMHA_PARAMS_GENERATED_INCLUDE_DIR})
set_property(TARGET ${TRTLLM_NB_MODULE} PROPERTY POSITION_INDEPENDENT_CODE ON)

target_link_directories(${TRTLLM_NB_MODULE} PUBLIC
                        "${TORCH_INSTALL_PREFIX}/lib")

if(ENABLE_NVSHMEM)
  target_link_libraries(${TRTLLM_NB_MODULE} PUBLIC nvshmem::nvshmem_host
                                                   nvshmem::nvshmem_device)
endif()

target_link_libraries(
  ${TRTLLM_NB_MODULE}
  PUBLIC ${SHARED_TARGET}
         ${Python3_LIBRARIES}
         ${TORCH_LIBRARIES}
         Threads::Threads
         torch_python
         ${CUDA_DRV_LIB}
         th_common
         pg_utils)
target_compile_definitions(
  ${TRTLLM_NB_MODULE} PUBLIC TRTLLM_NB_MODULE=${TRTLLM_NB_MODULE}
                             PYBIND11_DETAILED_ERROR_MESSAGES=1)

if(NOT WIN32)
  set(TRTLLM_NB_MODULE_RPATH_LIST
      "$ORIGIN/libs" # TRTLLM libraries
      "$ORIGIN/../../.." # Shared libraries under $PREFIX/lib
      "$ORIGIN/../nvidia/nccl/lib" # NCCL libraries
  )
  set_target_properties(${TRTLLM_NB_MODULE}
                        PROPERTIES BUILD_RPATH "${TRTLLM_NB_MODULE_RPATH_LIST}")
  set_target_properties(
    ${TRTLLM_NB_MODULE} PROPERTIES LINK_FLAGS
                                   "${AS_NEEDED_FLAG} ${UNDEFINED_FLAG}")
endif()

# Build transfer_agent_binding when building bindings (if NIXL is enabled)
if(TARGET ${TRANSFER_AGENT_BINDING_TARGET})
  add_dependencies(${TRTLLM_NB_MODULE} ${TRANSFER_AGENT_BINDING_TARGET})
endif()

if(BUILD_SERVE_ENGINE_NATIVE)
  find_package(Protobuf CONFIG REQUIRED)
  find_package(gRPC CONFIG REQUIRED)
  get_filename_component(_TRTLLM_ROOT "${PROJECT_SOURCE_DIR}/.." ABSOLUTE)
  set(_SE_NATIVE_DIR "${_TRTLLM_ROOT}/tensorrt_llm/executor/native")
  set(_SE_PROTO_ROOT
      "${_TRTLLM_ROOT}/tensorrt_llm/contracts/serve_engine/v1/proto")
  set(_SE_PROTO_GEN "${CMAKE_CURRENT_BINARY_DIR}/serve_engine_native_proto")
  file(MAKE_DIRECTORY "${_SE_PROTO_GEN}")
  find_program(
    _SE_PROTOC protoc
    HINTS ${CMAKE_PREFIX_PATH}
    PATH_SUFFIXES bin REQUIRED)
  set(_SE_PROTOS
      "trtllm/serve_engine/v1/common.proto"
      "trtllm/serve_engine/v1/capabilities.proto"
      "trtllm/serve_engine/v1/disagg.proto"
      "trtllm/serve_engine/v1/stats.proto"
      "trtllm/serve_engine/v1/request.proto"
      "trtllm/serve_engine/v1/output.proto"
      "trtllm/serve_engine/v1/session.proto"
      "trtllm/serve_engine/v1/control.proto")
  set(_SE_PROTO_SRCS "")
  foreach(_rel IN LISTS _SE_PROTOS)
    string(REGEX REPLACE "\\.proto$" ".pb.cc" _cc "${_rel}")
    string(REGEX REPLACE "\\.proto$" ".pb.h" _hh "${_rel}")
    add_custom_command(
      OUTPUT "${_SE_PROTO_GEN}/${_cc}" "${_SE_PROTO_GEN}/${_hh}"
      COMMAND "${_SE_PROTOC}" -I "${_SE_PROTO_ROOT}"
              --cpp_out="${_SE_PROTO_GEN}" "${_SE_PROTO_ROOT}/${_rel}"
      DEPENDS "${_SE_PROTO_ROOT}/${_rel}"
      VERBATIM)
    list(APPEND _SE_PROTO_SRCS "${_SE_PROTO_GEN}/${_cc}")
  endforeach()
  set(_SE_HEALTH_DIR "${HEALTH_PROTO_DIR}")
  if(NOT _SE_HEALTH_DIR)
    foreach(_prefix IN LISTS CMAKE_PREFIX_PATH)
      if(EXISTS "${_prefix}/share/d1-protos/grpc/health/v1/health.proto")
        set(_SE_HEALTH_DIR "${_prefix}/share/d1-protos")
        break()
      endif()
    endforeach()
  endif()
  if(NOT _SE_HEALTH_DIR OR NOT EXISTS
                           "${_SE_HEALTH_DIR}/grpc/health/v1/health.proto")
    message(
      FATAL_ERROR
        "HEALTH_PROTO_DIR not set and grpc/health/v1/health.proto not found in CMAKE_PREFIX_PATH"
    )
  endif()
  add_custom_command(
    OUTPUT "${_SE_PROTO_GEN}/grpc/health/v1/health.pb.cc"
           "${_SE_PROTO_GEN}/grpc/health/v1/health.pb.h"
    COMMAND "${_SE_PROTOC}" -I "${_SE_HEALTH_DIR}" --cpp_out="${_SE_PROTO_GEN}"
            "${_SE_HEALTH_DIR}/grpc/health/v1/health.proto"
    DEPENDS "${_SE_HEALTH_DIR}/grpc/health/v1/health.proto"
    VERBATIM)
  list(APPEND _SE_PROTO_SRCS "${_SE_PROTO_GEN}/grpc/health/v1/health.pb.cc")
  target_sources(
    ${TRTLLM_NB_MODULE} PRIVATE "${_SE_NATIVE_DIR}/serveEngineService.cpp"
                                ${_SE_PROTO_SRCS})
  target_include_directories(${TRTLLM_NB_MODULE} PRIVATE "${_SE_NATIVE_DIR}"
                                                         "${_SE_PROTO_GEN}")
  target_compile_definitions(${TRTLLM_NB_MODULE}
                             PRIVATE TRTLLM_BUILD_SERVE_ENGINE_NATIVE=1)
  target_link_libraries(
    ${TRTLLM_NB_MODULE} PRIVATE gRPC::grpc++_unsecure gRPC::grpc++
                                protobuf::libprotobuf)
endif()
