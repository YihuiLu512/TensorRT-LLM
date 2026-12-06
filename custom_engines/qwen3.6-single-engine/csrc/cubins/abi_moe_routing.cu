// q36k-nvcc-flags: -I${CSRC}/third_party/flashinfer_moe/shim -I${CSRC}/third_party/flashinfer_moe/include -I${CUTLASS_DIR}/include -DCUTLASS_ENABLE_GDC_FOR_SM100=1 -DENABLE_BF16 -DENABLE_FP4 -DENABLE_FP8 -DTLLM_ENABLE_CUDA -DTLLM_GEN_EXPORT_FLASHINFER -DTLLM_GEN_EXPORT_INTERFACE '-DTLLM_GEN_GEMM_CUBIN_PATH="bmm"' -DTLLM_RUBIN_FEATURES -Dflashinfer=q36k_fimoe -Dtensorrt_llm=q36k_fimoe_trtllm -diag-suppress 1427 -Xcompiler -Wno-invalid-offsetof
// Layout probe for crates/q36k/src/moe/fimoe (see abi_probe.h): the by-value kernel parameter structs of the
// FlashInfer routing (routingCustom::KernelParams) and finalize (finalize::KernelParams) launches. Their layout does
// not depend on the template arguments; a few instances are probed against the same Rust struct.
#include <cuda_bf16.h>

#include "flashinfer/trtllm/fused_moe/DevKernel.h"
#include "flashinfer/trtllm/fused_moe/RoutingCustomPolicy.cuh"
#include "abi_probe.h"

#define S(T, R) Q36K_ABI_STRUCT("crate::moe::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::moe::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::moe::" #R, N)

namespace {
namespace r = moe::dev::routing;
using RBf16 = r::routingCustom::KernelParams<__nv_bfloat16, __nv_bfloat16, 128, 8,
                                             r::TopKExpertSelect<r::NoOpPreprocess, r::SoftmaxPostprocess>>;
using RF32 = r::routingCustom::KernelParams<float, float, 2048, 32,
                                            r::TopKExpertSelect<r::NoOpPreprocess, r::NoOpPostprocess>>;
using RMix = r::routingCustom::KernelParams<float, __nv_bfloat16, 512, 16,
                                            r::TopKExpertSelect<r::NoOpPreprocess, r::SoftmaxPostprocess>>;
namespace fin = moe::dev::finalize;
using FBf16 = fin::KernelParams<cutlass::bfloat16_t, cutlass::bfloat16_t, 4, false, true>;
using FE4m3 = fin::KernelParams<cutlass::float_e4m3_t, float, 1, true, false>;

template <typename T>
void routing() {
  S(T, fimoe::routing::KernelParams);
  F(T, fimoe::routing::KernelParams, mUsePdl);
  F(T, fimoe::routing::KernelParams, mIsPow2);
  F(T, fimoe::routing::KernelParams, mPtrExpertCounts);
  F(T, fimoe::routing::KernelParams, mPtrPermutedIdxSize);
  F(T, fimoe::routing::KernelParams, mPtrExpandedIdxToPermutedIdx);
  F(T, fimoe::routing::KernelParams, mPtrPermutedIdxToExpandedIdx);
  F(T, fimoe::routing::KernelParams, mPtrPermutedIdxToTokenIdx);
  F(T, fimoe::routing::KernelParams, mPtrCtaIdxXyToBatchIdx);
  F(T, fimoe::routing::KernelParams, mPtrCtaIdxXyToMnLimit);
  F(T, fimoe::routing::KernelParams, mPtrNumNonExitingCtas);
  F(T, fimoe::routing::KernelParams, mPtrTopKWeights);
  F(T, fimoe::routing::KernelParams, mPtrTopKIds);
  F(T, fimoe::routing::KernelParams, mPtrScores);
  F(T, fimoe::routing::KernelParams, mNumTokens);
  F(T, fimoe::routing::KernelParams, mNumExperts);
  F(T, fimoe::routing::KernelParams, mPaddingLog2);
  F(T, fimoe::routing::KernelParams, mTileTokensDim);
  F(T, fimoe::routing::KernelParams, mLocalExpertsStartIdx);
  F(T, fimoe::routing::KernelParams, mLocalExpertsStrideLog2);
  F(T, fimoe::routing::KernelParams, mNumLocalExperts);
  F(T, fimoe::routing::KernelParams, mNumFusedSharedExperts);
  F(T, fimoe::routing::KernelParams, mSharedExpertTokenOffset);
  F(T, fimoe::routing::KernelParams, mSharedExpertNumTokens);
  F(T, fimoe::routing::KernelParams, mTotalExpertsPerToken);
  F(T, fimoe::routing::KernelParams, mPtrRoutingReplayOut);
  F(T, fimoe::routing::KernelParams, mUseContiguousRouteWindows);
  F(T, fimoe::routing::KernelParams, mPtrNumTokensPerExpert);
  F(T, fimoe::routing::KernelParams, mPtrTopKPacked);
  F(T, fimoe::routing::KernelParams, mTopK);
  F(T, fimoe::routing::KernelParams, mExpertSelectParams);
}

template <typename T>
void finalize() {
  S(T, fimoe::finalize::KernelParams);
  F(T, fimoe::finalize::KernelParams, inPtr);
  F(T, fimoe::finalize::KernelParams, inPtr2);
  F(T, fimoe::finalize::KernelParams, expertWeightsPtr);
  F(T, fimoe::finalize::KernelParams, outPtr);
  F(T, fimoe::finalize::KernelParams, inDqSfsPtr);
  F(T, fimoe::finalize::KernelParams, outDqSfsPtr);
  F(T, fimoe::finalize::KernelParams, expandedIdxToPermutedIdx);
  F(T, fimoe::finalize::KernelParams, hiddenDim);
  F(T, fimoe::finalize::KernelParams, hiddenDimPadded);
  F(T, fimoe::finalize::KernelParams, numTokens);
  F(T, fimoe::finalize::KernelParams, numExperts);
  F(T, fimoe::finalize::KernelParams, topK);
  F(T, fimoe::finalize::KernelParams, totalNumPaddedTokens);
}
}  // namespace

int main() {
  routing<RBf16>();
  routing<RF32>();
  routing<RMix>();
  finalize<FBf16>();
  finalize<FE4m3>();
}
