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

# libnull_oeh_adapter.so: the null engine adapter (E18 S-IN schedule on the C
# ABI of oehost_adapter.h). No gRPC, no protobuf: it reads the two request
# fields it needs from the wire format (protoWire.h). oehost_null_engine is the
# same code as a static library for the unit tests.

add_library(oehost_null_engine STATIC protoWire.cpp nullEngine.cpp
                                      nullAdapter.cpp)
target_include_directories(oehost_null_engine PUBLIC ${OEHOST_INCLUDE_ROOT})
target_link_libraries(oehost_null_engine PUBLIC oehost::json Threads::Threads)
set_target_properties(
  oehost_null_engine
  PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden
             VISIBILITY_INLINES_HIDDEN ON)
target_compile_definitions(
  oehost_null_engine
  PRIVATE OEH_NULL_ADAPTER_VERSION="${OEHOST_ADAPTERS_VERSION}")
oehost_target_options(oehost_null_engine)

add_library(null_oeh_adapter SHARED nullAdapterExport.cpp)
target_link_libraries(null_oeh_adapter PRIVATE oehost_null_engine)
set_target_properties(
  null_oeh_adapter
  PROPERTIES OUTPUT_NAME null_oeh_adapter
             CXX_VISIBILITY_PRESET hidden
             VISIBILITY_INLINES_HIDDEN ON
             LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
             LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/null_oeh_adapter.map)
target_link_options(
  null_oeh_adapter PRIVATE
  -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/null_oeh_adapter.map
  -Wl,--exclude-libs,ALL)
if(NOT OEHOST_SANITIZE)
  target_link_options(null_oeh_adapter PRIVATE -Wl,-z,defs)
endif()
oehost_target_options(null_oeh_adapter)
if(NOT OEHOST_STANDALONE)
  # Next to trtllm-openengine-host, where the host looks for its adapters.
  install(TARGETS null_oeh_adapter LIBRARY DESTINATION bin)
endif()
