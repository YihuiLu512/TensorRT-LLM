// q36k-nvcc-flags: -I${CSRC}/third_party/flashinfer_moe/shim -I${CSRC}/third_party/flashinfer_moe/include -I${CUTLASS_DIR}/include -DCUTLASS_ENABLE_GDC_FOR_SM100=1 -DENABLE_BF16 -DENABLE_FP4 -DENABLE_FP8 -DTLLM_ENABLE_CUDA -DTLLM_GEN_EXPORT_FLASHINFER -DTLLM_GEN_EXPORT_INTERFACE '-DTLLM_GEN_GEMM_CUBIN_PATH="bmm"' -DTLLM_RUBIN_FEATURES -Dflashinfer=q36k_fimoe -Dtensorrt_llm=q36k_fimoe_trtllm
// Layout probe for crates/q36k/src/trtllm/bmm/params.rs (see abi_probe.h): the trtllm-gen batched GEMM KernelParams
// (KernelParamsDecl.h), passed by value to the fimoe/bmm cubins.
#include <cuda.h>
#include <cstdint>
#include "flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export/KernelParamsDecl.h"
#include "abi_probe.h"

int main() {
#define S(T, R) Q36K_ABI_STRUCT("crate::trtllm::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::trtllm::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::trtllm::" #R, N)
  using T = batchedGemm::KernelParams;
  S(T, bmm::KernelParams);
  F(T, bmm::KernelParams, tmaA);
  F(T, bmm::KernelParams, tmaB);
  F(T, bmm::KernelParams, tmaC);
  F(T, bmm::KernelParams, tmaSfA);
  F(T, bmm::KernelParams, tmaSfB);
  F(T, bmm::KernelParams, tmaSparsityInfoA);
  F(T, bmm::KernelParams, ptrA);
  F(T, bmm::KernelParams, strideInBytesA);
  F(T, bmm::KernelParams, ptrB);
  F(T, bmm::KernelParams, strideInBytesB);
  F(T, bmm::KernelParams, ptrC);
  F(T, bmm::KernelParams, permutedIdxToExpandedIdx);
  F(T, bmm::KernelParams, expertWeightsPtr);
  F(T, bmm::KernelParams, ptrScaleC);
  F(T, bmm::KernelParams, ptrScaleAct);
  F(T, bmm::KernelParams, ptrScaleGate);
  F(T, bmm::KernelParams, ptrClampLimit);
  F(T, bmm::KernelParams, ptrGatedActAlpha);
  F(T, bmm::KernelParams, ptrGatedActBeta);
  F(T, bmm::KernelParams, k);
  F(T, bmm::KernelParams, nm);
  F(T, bmm::KernelParams, tileStridePerBatch);
  F(T, bmm::KernelParams, ptrDqSfsC);
  F(T, bmm::KernelParams, ptrSfA);
  F(T, bmm::KernelParams, ptrSfB);
  F(T, bmm::KernelParams, ptrPerTokenSfA);
  F(T, bmm::KernelParams, ptrPerTokenSfB);
  F(T, bmm::KernelParams, ptrBias);
  F(T, bmm::KernelParams, ptrPermutedIdxToBiasRowIdx);
  F(T, bmm::KernelParams, ptrSfC);
  F(T, bmm::KernelParams, ptrRouteMap);
  F(T, bmm::KernelParams, numTokens);
  F(T, bmm::KernelParams, numBatches);
  F(T, bmm::KernelParams, ptrNumNonExitingCtas);
  F(T, bmm::KernelParams, ptrTotalNumPaddedTokens);
  F(T, bmm::KernelParams, ptrCtaIdxXyToBatchIdx);
  F(T, bmm::KernelParams, ptrCtaIdxXyToMnLimit);
  F(T, bmm::KernelParams, totalNumPaddedTokens);
  F(T, bmm::KernelParams, totalNumOutputPaddedTokens);
  F(T, bmm::KernelParams, ctaIdxXyToBatchIdx);
  F(T, bmm::KernelParams, ctaIdxXyToMnLimit);
  F(T, bmm::KernelParams, ctasInTokenDimPerBatch);
  F(T, bmm::KernelParams, batchStrideInCtas);
  F(T, bmm::KernelParams, rank);
  F(T, bmm::KernelParams, tpGrpSize);
  F(T, bmm::KernelParams, ptrMulticastCompletionBarUc);
  F(T, bmm::KernelParams, ptrMulticastCompletionBarMc);
  F(T, bmm::KernelParams, ptrPartialRowMax);
  F(T, bmm::KernelParams, ptrRowMaxCompletionBars);
  F(T, bmm::KernelParams, ptrDynamicTileCounter);
  return 0;
}
