// FP8 block-scaled GEMM specialized for few rows per group (decode-sized batches).
#pragma once

#include "../common.h"

namespace glm {
namespace k {

struct SmallGemmArgs {
  const fp8* A = nullptr;       // [rows, K]
  const float* sa = nullptr;    // [rows, K/128]
  const fp8* W = nullptr;       // [groups, N, K]
  const float* sw = nullptr;    // [groups, N/128, K/128]
  bf16* D = nullptr;            // [rows, ldd]
  int ldd = 0;
  const int* offsets = nullptr;     // [groups + 1] row offsets; null -> one group of M rows
  const int* a_rows = nullptr;      // optional gather: row r of A / sa is a_rows[r]
  // work items group | (m-tile << 16) (one m-tile each); null -> group blockIdx.y, all m-tiles
  const int* active = nullptr;
  const int* num_active = nullptr;  // device count of `active`; null -> all grid rows
  int M = 0, N = 0, K = 0;
  int splits = 1;
  bool deep = false;            // 6-stage ring (few CTAs per SM) instead of 3 (fp8_small_deep)
  // dense calls: request the first stages' weights before the PDL wait (set by fp8_small_gemm
  // from GLM_FP8_WPRE, default on)
  bool wpre = false;
  // split-K: [splits, M, N] fp32 partials (grouped calls: M >= offsets[groups]), 16-byte aligned,
  // zero-initialized, restored to zero. The last CTA of a tile sums them in split order, so the
  // result does not depend on which split finishes first.
  float* ws = nullptr;
  size_t ws_floats = 0;         // split-K: floats in ws (0: not checked)
  int* counters = nullptr;      // split-K: [groups_y * kFp8SmallMaxMTiles * N/128] ints, zero-initialized
};

// m-tiles per group: groups hold up to 32 x 16 rows (grouped) or 32 x 64 rows (dense)
constexpr int kFp8SmallMaxMTiles = 32;
// groups_y: grid rows (number of group slots); max_rows: upper bound of rows in any group.
// split-K counters: [groups_y * kFp8SmallMaxMTiles * N/128].
void fp8_small_gemm(const SmallGemmArgs& a, int groups_y, int max_rows, cudaStream_t st);
int fp8_small_splits(int N, int K, int groups, int sm_count);
// whether ~groups groups of N/128 tiles x splits leave few enough CTAs per SM for the deep ring
bool fp8_small_deep(int N, int splits, int groups, int sm_count);
// rows per m-tile used for these max_rows (grouped: per-expert groups)
int fp8_small_tile(int max_rows, bool grouped);

}  // namespace k
}  // namespace glm
