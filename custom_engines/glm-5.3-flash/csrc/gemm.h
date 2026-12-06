// cuBLASLt GEMM wrappers. Row-major convention: C[M, N] = A[M, K] * B[N, K]^T
// (A = activations, B = weights stored [out, in]).
#pragma once

#include <cublasLt.h>

#include <map>
#include <tuple>
#include <vector>

#include "common.h"

namespace glm {

class Gemm {
 public:
  Gemm(size_t workspace_bytes = 64ull << 20);
  ~Gemm();
  // bf16 x bf16 -> bf16 or fp32. lda/ldb/ldc in elements (row strides). beta accumulates into C.
  void mm_bf16(const bf16* A, int lda, const bf16* B, int ldb, void* C, int ldc, bool c_f32, int M,
            int N, int K, cudaStream_t st, float beta = 0.f);
  // FP8 block-scaled: A fp8 [M, K] with 1x128 scales sa; B fp8 [N, K] with 128x128 scales sb
  // ([cdiv(N,128), cdiv(K,128)] row-major). C bf16 [M, N] (ldc).
  void mm_fp8_block(const fp8* A, const float* sa, const fp8* B, const float* sb, bf16* C, int ldc,
                 int M, int N, int K, cudaStream_t st);
  // Batched bf16: for b < batch: C_b[M, N] = A_b[M, K] * op(B_b) where B_b is [N, K] (b_trans
  // = true) or [K, N] (b_trans = false). Strides in elements.
  void mm_bf16_batched(const bf16* A, int lda, long long strideA, const bf16* B, int ldb,
                    long long strideB, bool b_trans, bf16* C, int ldc, long long strideC, int M,
                    int N, int K, int batch, cudaStream_t st);
  // Scale layout the mm_fp8_block path expects for the activations (true: [K/128, M]).
  static bool act_scale_mn_major();
  // Autotune of the bf16 algorithm (GLM_GEMM_TUNE, default on): while enabled, the first call of
  // a new bf16 shape with M <= GLM_GEMM_TUNE_MAX_M (default 128) times cuBLASLt's heuristic
  // candidates with the weights cold in L2 and keeps the fastest (the engine enables it for the
  // eager run before a decode graph capture; GLM_GEMM_TUNE_EAGER=1: every eager call)
  void set_tune(bool on) { tune_on_ = on; }

 private:
  struct Plan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo;
    bool ok = false;
    bool tuned = false;
    std::vector<cublasLtMatmulAlgo_t> cands;  // heuristic candidates, in heuristic order
  };
  void tune_bf16(Plan& p, const bf16* A, const bf16* B, void* C, float beta, int M, int N, int K,
                 cudaStream_t st);
  bool tune_on_ = false;
  using Key = std::tuple<int, int, int, int, int, int, int, int, long long, long long, int, int>;
  Plan& plan(const Key& key, int kind);
  cublasLtHandle_t lt_ = nullptr;
  void* ws_ = nullptr;
  size_t ws_bytes_ = 0;
  std::map<Key, Plan> plans_;
};

}  // namespace glm
