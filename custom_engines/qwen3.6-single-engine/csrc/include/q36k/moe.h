#pragma once
// Types and limits of the MoE kernels (csrc/moe, launched by crates/q36k/src/moe, which documents the routing, the
// expert weight formats and the fused-MoE forward).
//
// Batched-GEMM cubins, fused-MoE runner and routing kernels come from FlashInfer 0.7.4 (Apache-2.0); MXFP8 and MXFP4
// weight shuffle layouts follow CentML vLLM d48687fdee and FlashInfer (Apache-2.0). See csrc/third_party/README.md.
#include <stdint.h>

// Expert history of a layer (int32 [Q36K_MOE_HIST_INTS]: [0] = n, [1 .. n] = expert per routed-GEMM tile in tile
// order), written by forwards of T <= Q36K_MOE_HIST_MAX_T and read by the L2 prefetch of the layer's next forward.
#define Q36K_MOE_HIST_MAX_T 32
#define Q36K_MOE_HIST_INTS (1 + Q36K_MOE_HIST_MAX_T * 9)

// Autotuning shape, mirrored by crate::moe::ForwardTuneShape (layout checked by csrc/cubins/abi_moe.cu).
typedef struct {
  int64_t num_experts, top_k, hidden, inter;
  int64_t max_t;  // largest T the caller runs (1..32768; Rust field max_tokens)
  int32_t quant;  // crate::moe::Quant, the weight format
} q36k_moe_tune_shape;
