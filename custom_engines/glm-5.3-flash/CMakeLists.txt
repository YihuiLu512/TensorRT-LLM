cmake_minimum_required(VERSION 3.26)
# the build machine's GPU: sm_100a (B200), or sm_103a when its first GPU is a GB300 (compute capability 10.3); no GPU:
# sm_100a. The kernels use arch-specific features (tcgen05, TMA multicast): a binary runs only on the architecture it was
# built for. -DCMAKE_CUDA_ARCHITECTURES=... overrides, and an existing build directory keeps its cached value.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 100a)
  execute_process(COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
                  OUTPUT_VARIABLE GLM_GPU_CC RESULT_VARIABLE GLM_GPU_CC_RC ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(GLM_GPU_CC_RC EQUAL 0 AND GLM_GPU_CC MATCHES "^10\\.3")
    set(CMAKE_CUDA_ARCHITECTURES 103a)
  endif()
endif()
message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
project(glm5_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr --expt-extended-lambda -lineinfo -Xptxas=-v,--warn-on-spills")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

find_package(CUDAToolkit REQUIRED)
find_library(NCCL_LIB nccl REQUIRED)

option(GLM_BUILD_PYBIND "Build optional _glm5 pybind11 module for engine unit tests" OFF)

set(GLM_CUTLASS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cutlass"
    CACHE PATH "Path to CUTLASS root directory (contains include/ and tools/util/include/)")

file(GLOB CORE_SRCS csrc/*.cpp csrc/kernels/*.cu csrc/kernels/*.cpp csrc/runtime/*.cpp)
list(FILTER CORE_SRCS EXCLUDE REGEX ".*bindings\\.cpp$")
add_library(glm5_core STATIC ${CORE_SRCS})
target_include_directories(glm5_core PUBLIC csrc third_party
                           "${GLM_CUTLASS_DIR}/include" "${GLM_CUTLASS_DIR}/tools/util/include")
target_link_libraries(glm5_core PUBLIC CUDA::cudart CUDA::cublasLt CUDA::cublas ${NCCL_LIB})
set_target_properties(glm5_core PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
# FlashMLA's vendored sparse prefill kernel (MIT, third_party/flashmla): its own include roots, this
# translation unit only
set_source_files_properties(csrc/kernels/fmla_fwd.cu csrc/kernels/fmla_union.cu PROPERTIES INCLUDE_DIRECTORIES
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashmla/csrc;${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashmla/csrc/kerutils/include")

if(GLM_BUILD_PYBIND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/bindings.cpp")
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
                  OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_glm5 csrc/bindings.cpp)
  target_link_libraries(_glm5 PRIVATE glm5_core)
  # GLM_LIB_OUT: where the module goes (diagnostic builds in another build tree use their own directory)
  set(GLM_LIB_OUT ${CMAKE_CURRENT_SOURCE_DIR}/python/glm5_serve CACHE PATH "output directory of the _glm5 module")
  set_target_properties(_glm5 PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${GLM_LIB_OUT})
endif()
