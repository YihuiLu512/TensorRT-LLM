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

# Fuzz targets (V-21). With Clang they are libFuzzer binaries (-fsanitize=fuzzer
# plus OEHOST_SANITIZE); with other compilers they link fuzzReplayMain.cpp,
# which runs the target once per file given on the command line (corpus replay,
# e.g. under ASan/UBSan with GCC).

function(oehost_fuzz_target name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE ${ARGN})
  oehost_target_options(${name})
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(${name} PRIVATE -fsanitize=fuzzer)
    target_link_options(${name} PRIVATE -fsanitize=fuzzer)
  else()
    target_sources(${name} PRIVATE fuzzReplayMain.cpp)
  endif()
endfunction()

oehost_fuzz_target(oehost_fuzz_pickle_decoder pickleDecoderFuzz.cpp
                   oehost_pickle)

# ResponseDecoder: with the host libraries the real executor::Result codec
# decodes LlmResult._result; without them a stub codec stands in (see the
# source).
if(TARGET oehost_host)
  oehost_fuzz_target(oehost_fuzz_response_decoder responseDecoderFuzz.cpp
                     oehost_host)
else()
  oehost_fuzz_target(oehost_fuzz_response_decoder responseDecoderFuzz.cpp
                     oehost_core)
  target_sources(oehost_fuzz_response_decoder
                 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../responseDecoder.cpp)
  target_compile_definitions(oehost_fuzz_response_decoder
                             PRIVATE OEHOST_FUZZ_STUB_RESULT_CODEC=1)
endif()
