// FP8 block-scaled GEMMs (CUTLASS SM100 blockwise kernels).
#pragma once

#include "../common.h"

namespace glm {
namespace k {

// D[M, N] bf16 (row stride ldd) = A[M, K] fp8 (scales sa: [M, K/128] token-major) x
// B[N, K]^T fp8 (scales sb: [N/128, K/128] row-major).
void fp8_gemm(const fp8* A, const float* sa, const fp8* B, const float* sb, bf16* D, int ldd,
              int M, int N, int K, void* workspace, size_t ws_bytes, cudaStream_t st);

}  // namespace k
}  // namespace glm
