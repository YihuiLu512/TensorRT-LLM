// Exhaustive bitwise test of q36k::sincosf_nofp64 (csrc/common/sincosf.cuh) against the toolkit's sincosf, on the GPU.
// Re-run it for every new CUDA toolkit (sincosf.cuh stops the build at a new major version).
//
//   nvcc -O3 -std=c++20 -gencode arch=compute_107a,code=sm_107a -I csrc -o test_sincosf csrc/tests/test_sincosf.cu
//   ./test_sincosf [max_pos]     (default 1,048,576; exit 0 and "T-SINCOS PASS" on success)
//
// Use the production device flags: no -use_fast_math, no -ftz (sincosf would not be libdevice's accurate path).
// Part 1: every fp32 bit pattern (2^32 inputs): sin and cos bits equal for every non-NaN input; NaN inputs must give
//   NaN results (their payload bits are counted, not required equal). Coverage: 2^32 compared inputs, 1,868,787,968
//   on the slow path (|x| >= 105,615, finite: 2 x (0x7F800000 - 0x47CE4780)).
// Part 2: the RoPE domain of the prep kernels: positions 0..max_pos x frequency lanes j = 0..31, x = (float)pos x
//   (1 / theta^(2j / 64)), theta 1e7: fp32 and the bf16 table entries equal. Coverage: 32 x (max_pos + 1) compared;
//   with max_pos >= 1,048,576 lanes 0-4 have slow-path inputs (thresholds ~105.6K, 174.8K, 289K, 479K, 792K).
// Part 3: time per call of both forms, for the record.
#include <cuda_bf16.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common/sincosf.cuh"

struct Res {
  unsigned long long n_cmp, n_diff, n_nan_bits, n_slow, n_bf16_diff;
  unsigned int first[16];
};

__device__ void count(unsigned long long* c, bool v) {
  const unsigned m = __ballot_sync(0xffffffffu, v);
  if ((threadIdx.x & 31) == 0 && m) atomicAdd(c, static_cast<unsigned long long>(__popc(m)));
}

__global__ void all_floats(Res* r, uint32_t base) {
  const uint32_t u = base + blockIdx.x * blockDim.x + threadIdx.x;
  const float x = __uint_as_float(u);
  float s0, c0, s1, c1;
  sincosf(x, &s0, &c0);
  q36k::sincosf_nofp64(x, &s1, &c1);
  const bool same = __float_as_uint(s0) == __float_as_uint(s1) && __float_as_uint(c0) == __float_as_uint(c1);
  const bool nan = isnan(x);
  bool bad = false;
  if (nan) {
    bad = !(isnan(s1) && isnan(c1));
  } else if (!same) {
    bad = true;
  }
  if (bad) {
    const unsigned long long k = atomicAdd(&r->n_diff, 1ull);
    if (k < 16) r->first[k] = u;
  }
  count(&r->n_nan_bits, nan && !same);
  count(&r->n_cmp, true);
  count(&r->n_slow, fabsf(x) >= 105615.0f && !isinf(x) && !nan);
}

__device__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__global__ void rope_domain(Res* r, unsigned long long* slow_lane, int max_pos) {
  const int pos = blockIdx.x * 8 + threadIdx.x / 32;
  const int j = threadIdx.x % 32;
  if (pos > max_pos) return;  // whole warps: pos is warp-uniform
  const float inv_freq = 1.0f / powf(1e7f, static_cast<float>(2 * j) / 64.0f);  // attn_prep / attn_rk
  const float x = static_cast<float>(pos) * inv_freq;
  float s0, c0, s1, c1;
  sincosf(x, &s0, &c0);
  q36k::sincosf_nofp64(x, &s1, &c1);
  if (__float_as_uint(s0) != __float_as_uint(s1) || __float_as_uint(c0) != __float_as_uint(c1)) {
    const unsigned long long k = atomicAdd(&r->n_diff, 1ull);
    if (k < 16) r->first[k] = static_cast<unsigned>(pos) * 32u + j;
  }
  if (__float_as_uint(bf16r(s0)) != __float_as_uint(bf16r(s1)) || __float_as_uint(bf16r(c0)) != __float_as_uint(bf16r(c1)))
    atomicAdd(&r->n_bf16_diff, 1ull);
  count(&r->n_cmp, true);
  if (fabsf(x) >= 105615.0f) atomicAdd(&slow_lane[j], 1ull);
}

template <bool kNew>
__global__ void bench(float* out, float x0, int iters) {
  float x = x0 + threadIdx.x, acc = 0.f;
  for (int i = 0; i < iters; ++i) {
    float s, c;
    if (kNew)
      q36k::sincosf_nofp64(x, &s, &c);
    else
      sincosf(x, &s, &c);
    acc += s + c;
    x += 1.0f;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

#define CK(e)                                                                         \
  do {                                                                                \
    cudaError_t err_ = (e);                                                           \
    if (err_ != cudaSuccess) {                                                        \
      printf("CUDA %s at line %d\nT-SINCOS FAIL\n", cudaGetErrorString(err_), __LINE__); \
      exit(2);                                                                        \
    }                                                                                 \
  } while (0)

int main(int argc, char** argv) {
  const int max_pos = argc > 1 ? atoi(argv[1]) : 1048576;
  Res* r;
  unsigned long long* sl;
  CK(cudaMallocManaged(&r, sizeof(Res)));
  CK(cudaMallocManaged(&sl, 32 * sizeof(unsigned long long)));
  memset(r, 0, sizeof(Res));
  memset(sl, 0, 32 * sizeof(unsigned long long));
  // Part 1: 2^32 inputs in 16 launches of 2^28.
  for (uint64_t b = 0; b < (1ull << 32); b += 1ull << 28) {
    all_floats<<<(1u << 28) / 256, 256>>>(r, static_cast<uint32_t>(b));
    CK(cudaGetLastError());
  }
  CK(cudaDeviceSynchronize());
  printf("all-floats: %llu inputs compared, %llu with |x| in [105615, inf) (slow path), %llu differ (non-NaN bits, or a "
         "NaN input without NaN results), %llu NaN inputs with other NaN bits\n",
         r->n_cmp, r->n_slow, r->n_diff, r->n_nan_bits);
  for (unsigned k = 0; k < r->n_diff && k < 16; ++k) printf("  differ x bits 0x%08x\n", r->first[k]);
  const bool ok1 = r->n_diff == 0 && r->n_cmp == (1ull << 32) && r->n_slow == 1868787968ull;
  printf("ALL-FLOATS %s\n", ok1 ? "BITWISE" : "FAIL");
  // Part 2.
  memset(r, 0, sizeof(Res));
  rope_domain<<<(max_pos + 8) / 8, 256>>>(r, sl, max_pos);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  const unsigned long long want = 32ull * (static_cast<unsigned long long>(max_pos) + 1);
  printf("rope-domain: positions 0..%d x 32 lanes: %llu compared (want %llu), %llu fp32 differ, %llu bf16 differ\n",
         max_pos, r->n_cmp, want, r->n_diff, r->n_bf16_diff);
  for (unsigned k = 0; k < r->n_diff && k < 16; ++k) printf("  differ pos %u lane %u\n", r->first[k] / 32, r->first[k] % 32);
  printf("  slow-path inputs per lane:");
  for (int j = 0; j < 32; ++j)
    if (sl[j]) printf(" lane %d: %llu", j, sl[j]);
  printf("\n");
  bool lanes = true;
  if (max_pos >= 1048576)
    for (int j = 0; j < 5; ++j) lanes = lanes && sl[j] > 0;
  const bool ok2 = r->n_diff == 0 && r->n_bf16_diff == 0 && r->n_cmp == want && lanes;
  printf("ROPE-DOMAIN %s\n", ok2 ? "BITWISE" : "FAIL");
  // Part 3.
  float* out;
  CK(cudaMalloc(&out, 1024 * 256 * sizeof(float)));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  for (float x0 : {1000.0f, 200000.0f}) {
    for (int v = 0; v < 2; ++v) {
      float best = 1e30f;
      for (int rep = 0; rep < 5; ++rep) {
        CK(cudaEventRecord(e0));
        if (v)
          bench<true><<<1024, 256>>>(out, x0, 1000);
        else
          bench<false><<<1024, 256>>>(out, x0, 1000);
        CK(cudaGetLastError());
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        if (ms < best) best = ms;
      }
      printf("bench x0 %.0f %s: %.3f ms (262,144 threads x 1,000 calls)\n", x0, v ? "sincosf_nofp64" : "sincosf", best);
    }
  }
  printf("T-SINCOS %s\n", ok1 && ok2 ? "PASS" : "FAIL");
  return ok1 && ok2 ? 0 : 1;
}
