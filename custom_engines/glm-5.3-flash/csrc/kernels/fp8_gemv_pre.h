// FP8 block-scaled GEMV for few rows (decode) with the weights preloaded into shared memory
// before the PDL wait: D[M, N] = A[M, K] x W[N, K]^T, 1x128 activation scales, 128x128 weight
// scales (as fp8_small's dense form).
#pragma once

#include "../common.h"

namespace glm {
namespace k {

struct Fp8GemvPreArgs {
  const fp8* A = nullptr;     // [M, lda]
  int lda = 0;
  const float* sa = nullptr;  // [M, lds] activation scales (K / 128 per row)
  int lds = 0;
  const fp8* W = nullptr;     // [N, K]
  const float* sw = nullptr;  // [N / 128, K / 128]
  bf16* D = nullptr;          // [M, ldd]
  int ldd = 0;
  int M = 0, N = 0, K = 0;
  // let the next kernel launch only once this one's wait is over (else at its start)
  bool late_trigger = true;
};

constexpr int kFp8GemvPreMaxRows = 16;
// whether fp8_gemv_pre handles these shapes (M <= 16, K % 128 == 0, N % 128 == 0, the weights
// fit the shared memory of at most max_ctas CTAs)
bool fp8_gemv_pre_fits(int M, int N, int K, int max_ctas);
void fp8_gemv_pre(const Fp8GemvPreArgs& a, int max_ctas, cudaStream_t st);

}  // namespace k
}  // namespace glm
