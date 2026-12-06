#pragma once
// MXFP8 types shared by the gemm and moe areas (scale layouts follow the trtllm-gen conventions of FlashInfer 0.7.4,
// unchanged since 0.6.18.post1; crates/q36k/src/gemm/mxfp8.rs documents the operations).
#include <cuda_bf16.h>

#include <cstdint>

#include "../common/ptx.cuh"

namespace q36k::mxfp8 {

// Scale-factor layouts understood by the trtllm-gen kernels (trtllm::gen::SfLayout).
enum class SfLayout { Linear, R8c4, R128c4 };

// Routed-expert finalize inputs + shared-expert combine inputs of the fused MoE combine / add-RMSNorm / MXFP8 quant
// kernel (mxfp8_quant.cu), mirrored by crate::gemm::mxfp8::MoeCombineSrc.
struct MoeCombineSrc {
  const __nv_bfloat16* fc2;   // FC2 output rows [permuted, k] (row stride k)
  const int32_t* exp2perm;    // [m * (top_k + folded)] expanded -> permuted row (-1: skip)
  const __nv_bfloat16* expw;  // [m * (top_k + folded)] routing weights
  uint32_t top_k;             // routed experts per row
  // Shared-expert output [m, k]; nullptr: folded, the shared expert's output is the FC2 row of the row's last
  // expanded entry (top_k + 1 entries per row; its routing weight is not used).
  const __nv_bfloat16* shared;
  const __nv_bfloat16* x;       // MoE input [m, k] (shared_expert_gate input)
  const __nv_bfloat16* w_gate;  // shared_expert_gate weight [k]
};

}  // namespace q36k::mxfp8
