// Fused MoE experts for decode-sized steps (see moe_fused.cu).
#pragma once

#include "../common.h"

namespace glm {
namespace k {

struct MoeFusedArgs {
  // this rank's work items from moe_dispatch_small: active[i] = group | (m-tile << 16), count
  // *num_active; offsets [G + 1]: grouped rows per group; a_rows [rows]: token of each grouped row
  const int* active = nullptr;
  const int* num_active = nullptr;
  const int* offsets = nullptr;
  const int* a_rows = nullptr;
  const fp8* xq = nullptr;    // [tokens, H] FP8 activations
  const float* xs = nullptr;  // [tokens, H / 128] scales
  const fp8* w13 = nullptr;   // [G, 2 * Il, H] gate rows then up rows
  const float* s13 = nullptr; // [G, 2 * Il / 128, H / 128]
  const fp8* w2 = nullptr;    // [G, H, Il]
  const float* s2 = nullptr;  // [G, H / 128, Il / 128]
  fp8* hq = nullptr;          // [rows, Il] scratch: SwiGLU output, FP8
  float* hs = nullptr;        // [rows, Il / 128] its scales
  bf16* y = nullptr;          // [rows, H] expert outputs per grouped row
  int* ctr = nullptr;         // [2 + max items] zero-initialized; restored to zero by the kernel
  int H = 0, Il = 0;
  int G = 0;                  // groups (local routed experts + the shared expert): weight rows
  float limit = 0.f;          // SwiGLU clamp
};
constexpr int kMoeFusedMaxItems = 4096;

// mt_rows: rows per m-tile of the work items (8 or 16); ctas: persistent CTAs (one per SM)
void moe_fused_small(const MoeFusedArgs& a, int mt_rows, int ctas, cudaStream_t st);

}  // namespace k
}  // namespace glm
