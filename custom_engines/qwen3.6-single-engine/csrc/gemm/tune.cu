// Fill kernels for startup tactic autotuning: random finite MXFP8 / bf16 operands (launched by
// crates/q36k/src/tune.rs).
#include <cstdint>

namespace q36k::tune {
namespace {

__device__ __forceinline__ uint32_t hash32(uint64_t i, uint32_t seed) {
  uint64_t x = i * 0x9E3779B97F4A7C15ull ^ (uint64_t{seed} << 32 | seed);
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  return static_cast<uint32_t>(x);
}

[[maybe_unused]]
__global__ void fill_e4m3_kernel(uint32_t* p, int64_t words, uint32_t seed) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < words;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    p[i] = hash32(i, seed) & 0xBFBFBFBFu;  // exponent MSB clear: finite, |x| < 2
  }
}

[[maybe_unused]]
__global__ void fill_bf16_kernel(uint16_t* p, int64_t n, uint32_t seed) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float u = static_cast<float>(hash32(i, seed) >> 8) * (2.0f / 16777216.0f) - 1.0f;
    p[i] = static_cast<uint16_t>(__float_as_uint(u) >> 16);
  }
}

}  // namespace
}  // namespace q36k::tune
