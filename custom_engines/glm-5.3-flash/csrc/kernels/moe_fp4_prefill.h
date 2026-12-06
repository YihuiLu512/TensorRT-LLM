// Fused NVFP4 MoE experts for prefill-sized steps (see moe_fp4_prefill.cu): the grouped-GEMM path's
// gate / up GEMM, SwiGLU + NVFP4 quantization and down GEMM in one persistent launch.
#pragma once

#include "../common.h"

namespace glm {
namespace k {

constexpr int kMoePfMaxGroups = 320;
constexpr int kMoePfMaxItems = 4096;
// counters (int): [0] work queue, [1] finished CTAs, then per work item (expert, 128-row chunk) the
// bitmask of its hidden-row feature blocks stored
constexpr int kMoePfCtrSize = 2 + kMoePfMaxItems;
constexpr int kMoePfTraceSlots = 16;
// hidden-row scale rows per work item (an item holds up to 208 rows)
constexpr int kMoePfHsRows = 256;

struct MoePrefillArgs {
  // moe_permute_rows' outputs: offsets [G + 1] (rows per group), pad [G + 1] (rows padded to 128
  // per group: group g's scales at xs + pad[g] * H / 16)
  const int* offsets = nullptr;
  const int* pad = nullptr;
  // the permuted NVFP4 token rows [x_rows, H / 2] and their scales (CUTLASS layout per group)
  const uint8_t* xq = nullptr;
  const uint8_t* xs = nullptr;
  int x_rows = 0;
  // NVFP4 w13 [G, 2 Il, H / 2] (gate / up interleaved by 64, kGu64), scales [G] x nvfp4_sf_bytes(2 Il,
  // H), alpha13 [G]; w2 [G, H, Il / 2], scales, alpha2 [G]
  const uint8_t* w13 = nullptr;
  const uint8_t* sf13 = nullptr;
  const float* alpha13 = nullptr;
  const uint8_t* w2 = nullptr;
  const uint8_t* sf2 = nullptr;
  const float* alpha2 = nullptr;
  // scratch: the hidden rows [h_rows, Il / 2] (grouped row order) and their scales, per work item
  // (an expert's rows, or a 128-row chunk of a larger expert) the CUTLASS scale layout of
  // [kMoePfHsRows, Il] rows: hsa [hs_items] x nvfp4_sf_bytes(kMoePfHsRows, Il)
  uint8_t* hq = nullptr;
  uint8_t* hsa = nullptr;
  int h_rows = 0;
  // an upper bound of the step's grouped rows (offsets[G]; 0: h_rows): the step has at most
  // moe_fp4_prefill_items(rows, G) work items, which the counters and hsa must hold
  int rows = 0;
  int hs_items = 0;
  bf16* y = nullptr;   // [rows, H] the experts' outputs per grouped row
  int* ctr = nullptr;  // [kMoePfCtrSize] zero-initialized; restored to zero by the kernel
  int H = 0, Il = 0, G = 0;
  float limit = 0.f;   // SwiGLU clamp
  float gs2 = 1.f;     // global scale of the hidden rows' NVFP4 quantization
  // diagnostics (tests): per CTA kMoePfTraceSlots globaltimer sums (ns): [0] span, [1] producer stage
  // waits, [2] producer hidden-row waits, [3] MMA operand waits, [4] MMA accumulator waits, [5] epilogue
  // R1 busy, [6] epilogue R2 busy, [7] epilogue waits for a full accumulator, [8] units, [9] row
  // producer stage waits, [10] MMA row-tile waits, [11] R1 first staging pass, [12] R1 SwiGLU passes,
  // [13] R1 publication (proxy fences, barrier, release)
  unsigned long long* trace = nullptr;
};

// the work items' upper bound for rows routed rows over G groups: ceil(rows / 128) + G
inline int moe_fp4_prefill_items(int rows, int G) { return (rows + 127) / 128 + G; }

// ctas: persistent CTAs (one per SM)
void moe_fp4_prefill(const MoePrefillArgs& a, int ctas, cudaStream_t st);

}  // namespace k
}  // namespace glm
