// BF16 GEMM specialized for few rows (decode): D[M, N] = A[M, K] x W[N, K]^T.
#pragma once

#include "../common.h"

namespace glm {
namespace k {

struct Bf16SmallArgs {
  const bf16* A = nullptr;  // [M, lda]
  int lda = 0;
  const bf16* W = nullptr;  // [N, ldw]
  int ldw = 0;
  void* D = nullptr;        // [M, ldd] bf16, or fp32 with d_f32
  int ldd = 0;
  bool d_f32 = false;
  int M = 0, N = 0, K = 0;  // M <= 64, K % 64 == 0, any N
  int splits = 1;
  float* ws = nullptr;      // split-K: [splits, M, N] fp32 partials (no initialization needed)
  int* counters = nullptr;  // split-K: [m-tiles * n-tiles] ints, zero-initialized (kept zero)
};

constexpr int kBf16SmallMaxRows = 64;
// workspace floats / counters needed by bf16_small_gemm for these shapes
size_t bf16_small_ws_floats(int M, int N, int splits);
int bf16_small_counters(int M, int N);
int bf16_small_splits(int M, int N, int K, int sm_count);
void bf16_small_gemm(const Bf16SmallArgs& a, cudaStream_t st);

}  // namespace k
}  // namespace glm
