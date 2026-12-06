// Shared utilities for the GLM-5.3-Flash engine.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(expr)                                                                          \
  do {                                                                                            \
    cudaError_t _e = (expr);                                                                      \
    if (_e != cudaSuccess) {                                                                      \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(_e), __FILE__, __LINE__, \
              #expr);                                                                             \
      throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(_e));            \
    }                                                                                             \
  } while (0)

#define CHECK(cond, msg)                                                                 \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      fprintf(stderr, "Check failed %s at %s:%d: %s\n", #cond, __FILE__, __LINE__,       \
              std::string(msg).c_str());                                                 \
      throw std::runtime_error(std::string("Check failed: ") + #cond + ": " + (msg));   \
    }                                                                                    \
  } while (0)

namespace glm {

using bf16 = __nv_bfloat16;
using fp8 = __nv_fp8_e4m3;

__host__ __device__ inline int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }
__host__ __device__ inline int64_t round_up(int64_t a, int64_t b) { return cdiv(a, b) * b; }

enum class LogLevel { kError = 0, kWarn = 1, kInfo = 2, kDebug = 3 };
LogLevel log_level();
void set_log_level(LogLevel l);
void log_msg(LogLevel l, const char* fmt, ...) __attribute__((format(printf, 2, 3)));

#define LOG_INFO(...) ::glm::log_msg(::glm::LogLevel::kInfo, __VA_ARGS__)
#define LOG_WARN(...) ::glm::log_msg(::glm::LogLevel::kWarn, __VA_ARGS__)
#define LOG_ERROR(...) ::glm::log_msg(::glm::LogLevel::kError, __VA_ARGS__)
#define LOG_DEBUG(...) ::glm::log_msg(::glm::LogLevel::kDebug, __VA_ARGS__)

double now_sec();

}  // namespace glm
