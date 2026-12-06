// q36k-nvcc-flags: -I${CSRC}/third_party/flashinfer_moe/include -DTLLM_ENABLE_CUDA
// Layout probe for crates/q36k/src/trtllm/gemm/params.rs (see abi_probe.h): gemm::gemm::KernelParams, the by-value
// parameter of the trtllm-gen dense GEMM cubins (KernelParamsDecl.h as mxfp8_gemm.cu compiles it, TLLM_ENABLE_CUDA),
// and CUtensorMap (cuda.h) against crate::ffi::CUtensorMap. The Rust field names are snake_case (FA).
#include "flashinfer/trtllm/gemm/trtllmGen_gemm_export/KernelParamsDecl.h"
#include "abi_probe.h"

using KP = gemm::gemm::KernelParams;

int main() {
#define S(T, R) Q36K_ABI_STRUCT("crate::trtllm::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::trtllm::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::trtllm::" #R, N)
#define FA(T, R, f, rf) Q36K_ABI_FIELD_AS("crate::trtllm::" #R, T, f, #rf)
  S(CUtensorMap, crate::ffi::CUtensorMap);
  S(KP, gemm::KernelParams);
  FA(KP, gemm::KernelParams, tmaA, tma_a);
  FA(KP, gemm::KernelParams, tmaB, tma_b);
  FA(KP, gemm::KernelParams, tmaC, tma_c);
  FA(KP, gemm::KernelParams, tmaSfA, tma_sf_a);
  FA(KP, gemm::KernelParams, tmaSfB, tma_sf_b);
  FA(KP, gemm::KernelParams, tmaSparsityInfoA, tma_sparsity_info_a);
  FA(KP, gemm::KernelParams, ptrC, ptr_c);
  FA(KP, gemm::KernelParams, ptrSfA, ptr_sf_a);
  FA(KP, gemm::KernelParams, ptrSfB, ptr_sf_b);
  FA(KP, gemm::KernelParams, ptrBias, ptr_bias);
  FA(KP, gemm::KernelParams, ptrPerTokenSfA, ptr_per_token_sf_a);
  FA(KP, gemm::KernelParams, ptrPerTokenSfB, ptr_per_token_sf_b);
  FA(KP, gemm::KernelParams, ptrSfC, ptr_sf_c);
  FA(KP, gemm::KernelParams, ptrScaleC, ptr_scale_c);
  FA(KP, gemm::KernelParams, ptrScaleAct, ptr_scale_act);
  F(KP, gemm::KernelParams, m);
  F(KP, gemm::KernelParams, n);
  F(KP, gemm::KernelParams, k);
  F(KP, gemm::KernelParams, rank);
  FA(KP, gemm::KernelParams, tpGrpSize, tp_grp_size);
  FA(KP, gemm::KernelParams, multimemC, multimem_c);
  FA(KP, gemm::KernelParams, ptrTileBars, ptr_tile_bars);
  FA(KP, gemm::KernelParams, multimemTileBars, multimem_tile_bars);
  FA(KP, gemm::KernelParams, ptrCompletionBars, ptr_completion_bars);
  FA(KP, gemm::KernelParams, multimemCompletionBars, multimem_completion_bars);
  FA(KP, gemm::KernelParams, ptrSplitKCompletionBars, ptr_split_k_completion_bars);
  FA(KP, gemm::KernelParams, ptrPartialSumsForSplitK, ptr_partial_sums_for_split_k);
  FA(KP, gemm::KernelParams, ptrNumNonExitingCtas, ptr_num_non_exiting_ctas);
  return 0;
}
