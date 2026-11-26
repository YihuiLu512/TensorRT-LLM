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

# Dependencies of trtllm-openengine-host; included from ../CMakeLists.txt.

# Standalone builds declare the dependencies they need from
# 3rdparty/fetch_content.json (in-tree builds already declared every entry in
# 3rdparty/CMakeLists.txt), so both builds use the same pinned versions.
function(oehost_declare_dependency name)
  if(NOT OEHOST_STANDALONE)
    return()
  endif()
  file(READ "${OEHOST_REPO_ROOT}/3rdparty/fetch_content.json" _json)
  string(JSON _count LENGTH "${_json}" "dependencies")
  math(EXPR _last "${_count} - 1")
  foreach(_i RANGE ${_last})
    string(JSON _dep GET "${_json}" "dependencies" ${_i})
    string(JSON _name GET "${_dep}" "name")
    if(NOT _name STREQUAL name)
      continue()
    endif()
    string(JSON _repo GET "${_dep}" "git_repository")
    string(JSON _tag GET "${_dep}" "git_tag")
    set(_args GIT_REPOSITORY "${_repo}" GIT_TAG "${_tag}")
    string(
      JSON
      _shallow
      ERROR_VARIABLE
      _err
      GET
      "${_dep}"
      "git_shallow")
    if(_shallow)
      list(APPEND _args GIT_SHALLOW TRUE)
    endif()
    string(
      JSON
      _recurse
      ERROR_VARIABLE
      _err
      GET
      "${_dep}"
      "git_submodules_recurse")
    if(_recurse)
      list(APPEND _args GIT_SUBMODULES_RECURSE ON)
    endif()
    string(
      JSON
      _subdir
      ERROR_VARIABLE
      _err
      GET
      "${_dep}"
      "source_subdir")
    if(_subdir AND NOT _subdir MATCHES "NOTFOUND$")
      list(APPEND _args SOURCE_SUBDIR "${_subdir}")
    endif()
    FetchContent_Declare(${name} ${_args})
    return()
  endforeach()
  message(FATAL_ERROR "${name} is missing from 3rdparty/fetch_content.json")
endfunction()

find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)

# nlohmann/json (header only): TLLM_EXECUTOR_ATTACH_INFO and test manifests.
add_library(oehost_json INTERFACE)
add_library(oehost::json ALIAS oehost_json)
if(OEHOST_STANDALONE)
  oehost_declare_dependency(json)
  FetchContent_MakeAvailable(json)
  target_include_directories(oehost_json SYSTEM
                             INTERFACE ${json_SOURCE_DIR}/include)
else()
  target_include_directories(
    oehost_json SYSTEM INTERFACE ${CMAKE_BINARY_DIR}/_deps/json-src/include)
endif()

if(OEHOST_BUILD_HOST)

  # ZeroMQ (system libzmq) + cppzmq (header only, pinned in fetch_content.json).
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(OEHOST_LIBZMQ REQUIRED IMPORTED_TARGET libzmq)
  oehost_declare_dependency(cppzmq)
  FetchContent_MakeAvailable(cppzmq)
  add_library(oehost_zmq INTERFACE)
  add_library(oehost::zmq ALIAS oehost_zmq)
  target_include_directories(oehost_zmq SYSTEM INTERFACE ${cppzmq_SOURCE_DIR})
  target_link_libraries(oehost_zmq INTERFACE PkgConfig::OEHOST_LIBZMQ)

  # gRPC C++ and protobuf C++.
  set(OEHOST_HEALTH_PROTO_DIR
      ""
      CACHE PATH "Directory holding grpc/health/v1/health.proto")
  find_package(Protobuf CONFIG QUIET)
  find_package(gRPC CONFIG QUIET)
  if(gRPC_FOUND AND Protobuf_FOUND)
    message(STATUS "openengine_host: gRPC ${gRPC_VERSION} from ${gRPC_DIR}")
    set(OEHOST_GRPCPP gRPC::grpc++)
    set(OEHOST_PROTOBUF protobuf::libprotobuf)
    set(OEHOST_PROTOC protobuf::protoc)
    set(OEHOST_GRPC_PLUGIN gRPC::grpc_cpp_plugin)
    get_target_property(_pb_inc protobuf::libprotobuf
                        INTERFACE_INCLUDE_DIRECTORIES)
    list(GET _pb_inc 0 OEHOST_PROTOBUF_WKT_DIR)
    if(NOT OEHOST_HEALTH_PROTO_DIR)
      # d1_build_deps.sbatch installs health.proto under share/d1-protos.
      find_path(_oehost_health_dir grpc/health/v1/health.proto
                PATH_SUFFIXES share/d1-protos share/grpc/protos NO_CACHE)
      set(OEHOST_HEALTH_PROTO_DIR "${_oehost_health_dir}")
    endif()
  else()
    message(STATUS "openengine_host: building gRPC from fetch_content.json")
    oehost_declare_dependency(grpc)
    FetchContent_MakeAvailable(grpc)
    # Same configuration as the development prefix (build/d1_build_deps.sbatch).
    foreach(
      _opt IN
      ITEMS gRPC_BUILD_TESTS
            gRPC_INSTALL
            gRPC_BUILD_CSHARP_EXT
            gRPC_BUILD_GRPC_CSHARP_PLUGIN
            gRPC_BUILD_GRPC_NODE_PLUGIN
            gRPC_BUILD_GRPC_OBJECTIVE_C_PLUGIN
            gRPC_BUILD_GRPC_PHP_PLUGIN
            gRPC_BUILD_GRPC_PYTHON_PLUGIN
            gRPC_BUILD_GRPC_RUBY_PLUGIN
            protobuf_BUILD_TESTS
            protobuf_INSTALL
            ABSL_ENABLE_INSTALL
            utf8_range_ENABLE_INSTALL)
      set(${_opt}
          OFF
          CACHE BOOL "" FORCE)
    endforeach()
    set(ABSL_PROPAGATE_CXX_STD
        ON
        CACHE BOOL "" FORCE)
    foreach(_provider SSL ZLIB)
      set(gRPC_${_provider}_PROVIDER
          package
          CACHE STRING "" FORCE)
    endforeach()
    foreach(_provider PROTOBUF ABSL CARES RE2)
      set(gRPC_${_provider}_PROVIDER
          module
          CACHE STRING "" FORCE)
    endforeach()
    set(_oehost_pic ${CMAKE_POSITION_INDEPENDENT_CODE})
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    add_subdirectory(${grpc_SOURCE_DIR} ${grpc_BINARY_DIR} EXCLUDE_FROM_ALL
                     SYSTEM)
    set(CMAKE_POSITION_INDEPENDENT_CODE ${_oehost_pic})
    set(OEHOST_GRPCPP grpc++)
    set(OEHOST_PROTOBUF libprotobuf)
    set(OEHOST_PROTOC protoc)
    set(OEHOST_GRPC_PLUGIN grpc_cpp_plugin)
    set(OEHOST_PROTOBUF_WKT_DIR ${grpc_SOURCE_DIR}/third_party/protobuf/src)
    if(NOT OEHOST_HEALTH_PROTO_DIR)
      set(OEHOST_HEALTH_PROTO_DIR ${grpc_SOURCE_DIR}/src/proto)
    endif()
  endif()
  if(NOT EXISTS "${OEHOST_HEALTH_PROTO_DIR}/grpc/health/v1/health.proto")
    message(
      FATAL_ERROR
        "grpc/health/v1/health.proto not found; set OEHOST_HEALTH_PROTO_DIR")
  endif()

  # libtensorrt_llm, used only for executor::Serialization (Result codec).
  add_library(oehost_trtllm INTERFACE)
  add_library(oehost::trtllm ALIAS oehost_trtllm)
  if(OEHOST_STANDALONE)
    find_package(CUDAToolkit REQUIRED)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    if(NOT EXISTS "${OEHOST_TRTLLM_LIB}")
      message(
        FATAL_ERROR "OEHOST_TRTLLM_LIB=${OEHOST_TRTLLM_LIB} does not exist")
    endif()
    # executor/version.h is generated at configure time, never in the source
    # tree.
    execute_process(
      COMMAND ${Python3_EXECUTABLE} -B -c
              "import version; print(version.__version__)"
      WORKING_DIRECTORY ${OEHOST_REPO_ROOT}/tensorrt_llm
      OUTPUT_VARIABLE TRTLLM_VERSION
      OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    configure_file(${OEHOST_REPO_ROOT}/cpp/cmake/templates/version.h
                   ${CMAKE_BINARY_DIR}/gen/tensorrt_llm/executor/version.h)
    add_library(oehost_trtllm_prebuilt SHARED IMPORTED)
    set_target_properties(oehost_trtllm_prebuilt
                          PROPERTIES IMPORTED_LOCATION ${OEHOST_TRTLLM_LIB})
    target_include_directories(
      oehost_trtllm SYSTEM
      INTERFACE ${CMAKE_BINARY_DIR}/gen ${OEHOST_REPO_ROOT}/cpp/include
                ${OEHOST_REPO_ROOT}/cpp ${CUDAToolkit_INCLUDE_DIRS})
    # Same definitions as cpp/CMakeLists.txt for the headers in the include
    # closure.
    target_compile_definitions(
      oehost_trtllm
      INTERFACE TRTLLM_ABI_NAMESPACE=_v1
                TLLM_ENABLE_CUDA
                ENABLE_BF16
                ENABLE_FP8
                ENABLE_FP4
                ENABLE_MULTI_DEVICE=1
                OMPI_SKIP_MPICXX)
    # Inline CUDA checks in the headers call libcudart directly.
    target_link_libraries(oehost_trtllm INTERFACE oehost_trtllm_prebuilt
                                                  CUDA::cudart)
    get_filename_component(_oehost_trtllm_libdir ${OEHOST_TRTLLM_LIB} DIRECTORY)
    set(OEHOST_TRTLLM_RPATH ${_oehost_trtllm_libdir})
  else()
    target_link_libraries(oehost_trtllm INTERFACE ${SHARED_TARGET} CUDA::cudart)
    set(OEHOST_TRTLLM_RPATH "")
  endif()
endif() # OEHOST_BUILD_HOST

# C++ stubs from the same .proto files the Python package uses, plus
# grpc.health.v1.
function(oehost_generate_protos target)
  set(_root ${OEHOST_REPO_ROOT}/tensorrt_llm/grpc/openengine/proto)
  # The launcher's private service (trtllm.private.v1.CppHostSupport) imports
  # openengine/v1 from _root. Messages only: grpc_cpp_plugin does not escape the
  # C++ keyword in the package (namespace trtllm::private), so the host calls it
  # through a generic unary call (startupValidation.cpp).
  set(_private_root
      ${OEHOST_REPO_ROOT}/tensorrt_llm/grpc/openengine/private_proto)
  file(GLOB _protos CONFIGURE_DEPENDS ${_root}/openengine/v1/*.proto)
  file(GLOB _private_protos CONFIGURE_DEPENDS
       ${_private_root}/trtllm/private/v1/*.proto)
  set(_gen ${CMAKE_CURRENT_BINARY_DIR}/gen-proto)
  file(MAKE_DIRECTORY ${_gen})
  set(_srcs)
  foreach(_p ${_protos} ${_private_protos}
             ${OEHOST_HEALTH_PROTO_DIR}/grpc/health/v1/health.proto)
    if(_p MATCHES "^${_root}/")
      set(_base ${_root})
    elseif(_p MATCHES "^${_private_root}/")
      set(_base ${_private_root})
    else()
      set(_base ${OEHOST_HEALTH_PROTO_DIR})
    endif()
    file(RELATIVE_PATH _rel ${_base} ${_p})
    string(REGEX REPLACE "\\.proto$" "" _stem ${_rel})
    set(_outs ${_gen}/${_stem}.pb.cc ${_gen}/${_stem}.pb.h)
    set(_grpc_args
        --grpc_out=${_gen}
        --plugin=protoc-gen-grpc=$<TARGET_FILE:${OEHOST_GRPC_PLUGIN}>)
    if(_base STREQUAL _private_root)
      set(_grpc_args)
    else()
      list(APPEND _outs ${_gen}/${_stem}.grpc.pb.cc ${_gen}/${_stem}.grpc.pb.h)
    endif()
    add_custom_command(
      OUTPUT ${_outs}
      COMMAND
        $<TARGET_FILE:${OEHOST_PROTOC}> -I${_root} -I${_private_root}
        -I${OEHOST_HEALTH_PROTO_DIR} -I${OEHOST_PROTOBUF_WKT_DIR}
        --cpp_out=${_gen} ${_grpc_args} ${_rel}
      WORKING_DIRECTORY ${_base}
      DEPENDS ${_p} ${OEHOST_PROTOC} ${OEHOST_GRPC_PLUGIN}
      COMMENT "protoc ${_rel}")
    list(FILTER _outs INCLUDE REGEX "\\.cc$")
    list(APPEND _srcs ${_outs})
  endforeach()
  add_library(${target} STATIC ${_srcs})
  target_include_directories(${target} SYSTEM PUBLIC ${_gen})
  target_link_libraries(${target} PUBLIC ${OEHOST_GRPCPP} ${OEHOST_PROTOBUF})
  set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  # Messages only (no gRPC stubs, no gRPC library), for engine adapters: an
  # adapter shared object does not link gRPC (oehost_adapter.h).
  set(_msg_srcs ${_srcs})
  list(FILTER _msg_srcs EXCLUDE REGEX "\\.grpc\\.pb\\.cc$")
  add_library(${target}_msgs STATIC ${_msg_srcs})
  target_include_directories(${target}_msgs SYSTEM PUBLIC ${_gen})
  target_link_libraries(${target}_msgs PUBLIC ${OEHOST_PROTOBUF})
  set_target_properties(${target}_msgs PROPERTIES POSITION_INDEPENDENT_CODE ON)
endfunction()

# Standalone builds: googletest from fetch_content.json and an add_tllm_gtest
# with the same arguments as cpp/tests/CMakeLists.txt, so the test
# CMakeLists.txt serves both builds.
function(oehost_standalone_gtest_support)
  oehost_declare_dependency(googletest)
  set(INSTALL_GTEST
      OFF
      CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  include(GoogleTest)
  if(NOT TARGET google-tests)
    add_custom_target(google-tests)
  endif()
endfunction()

if(OEHOST_STANDALONE)
  function(add_tllm_gtest test_name)
    cmake_parse_arguments(
      PARSE_ARGV 1 ARG "FULL_STACK;NO_GTEST_MAIN" "TIMEOUT;OWNER;TEST_PREFIX"
      "SOURCES;LINK_LIBRARIES;LABELS")
    if(ARG_FULL_STACK)
      message(FATAL_ERROR "${test_name}: FULL_STACK needs the in-tree build")
    endif()
    add_executable(${test_name} ${ARG_SOURCES})
    target_link_libraries(${test_name} PRIVATE gmock ${ARG_LINK_LIBRARIES})
    if(NOT ARG_NO_GTEST_MAIN)
      target_link_libraries(${test_name} PRIVATE gtest_main)
    endif()
    target_compile_features(${test_name} PRIVATE cxx_std_20)
    set(_props)
    if(ARG_TIMEOUT)
      list(APPEND _props TIMEOUT "${ARG_TIMEOUT}")
    endif()
    gtest_discover_tests(${test_name} DISCOVERY_MODE PRE_TEST
                         PROPERTIES LABELS "${ARG_LABELS}" ${_props})
    add_dependencies(google-tests ${test_name})
    if(ARG_OWNER)
      if(NOT TARGET ${ARG_OWNER}-tests)
        add_custom_target(${ARG_OWNER}-tests)
      endif()
      add_dependencies(${ARG_OWNER}-tests ${test_name})
    endif()
  endfunction()
endif()
