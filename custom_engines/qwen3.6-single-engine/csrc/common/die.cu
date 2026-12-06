// SM -> die latency probe kernel (launched by crates/q36k/src/die.rs; see include/q36k/die.h).
//
// Method from runs/die-local3 (dl3bw): on GR100 / VR200 a load from the other die's HBM takes ~1.3x to ~1.6x the
// cycles of a local one, identifying every SM's die including SMs outside any green-context locality partition.
//
// One block per SM (the shared-memory request keeps it at one), all resident at once on an idle device. The blocks
// probe in groups of kGroup SMs (a block of ticket t starts when every block of the earlier groups has finished),
// so the chains do not queue behind each other's misses: with all SMs probing at once the per-SM latencies were
// too noisy to separate the dies (far / near 1.0 .. 3.6 on w2u1g-lc-0228).
#include "q36k/die.h"

#include <cuda_runtime.h>

#include <cstdint>

#include "die.cuh"
#include "ptx.cuh"

namespace {

constexpr int kChain = 48;              // dependent loads per timed chain
constexpr int kReps = 5;                // chains per pool (odd: the median is one of them)
constexpr int kGroup = 8;               // SMs probing concurrently
constexpr int kLineBytes = 256;         // address granule of the random loads

__device__ __forceinline__ uint32_t ld_volatile(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

[[maybe_unused]]
__global__ void die_probe_kernel(const uint8_t* __restrict__ pool, uint64_t bytes_per_die, uint64_t line_mask,
                                 uint32_t* counters, uint8_t* __restrict__ sm_die, float* __restrict__ lat) {
  if (threadIdx.x != 0) return;
  const uint32_t sm = q36k::sm_id();
  const uint32_t ticket = atomicAdd(&counters[0], 1u);
  const uint32_t start = ticket / kGroup * kGroup;
  while (ld_volatile(&counters[1]) < start) __nanosleep(1000);
  long long cyc[2][kReps];
  uint32_t v = 0;
  for (int rep = -1; rep < kReps; ++rep) {  // rep -1: untimed warm-up (TLB) of both pools
    for (int k = 0; k < 2; ++k) {
      const int dom = (rep & 1) ? 1 - k : k;
      const uint8_t* const base = pool + static_cast<uint64_t>(dom) * bytes_per_die;
      const uint32_t seed = sm * 0x9E3779B1u + static_cast<uint32_t>(2 * rep + 2 + dom) * 0x85EBCA6Bu;
      // Both candidate lines of every step are dropped from L2 first, so each timed load goes to DRAM (L2 hits took
      // ~330 cycles from either die on w2u1g-lc-0228 and hid the difference). The counters at the end of the die-1
      // pool are outside the probed lines (line_mask covers the first half of each pool).
      uint32_t h = seed;
      for (int i = 0; i < kChain; ++i) {
        h = h * 1664525u + 1013904223u;
        const uint64_t line = static_cast<uint64_t>(h & ~1u) & line_mask;
        asm volatile("discard.global.L2 [%0], 128;" ::"l"(base + line * kLineBytes) : "memory");
        asm volatile("discard.global.L2 [%0], 128;" ::"l"(base + (line + 1) * kLineBytes) : "memory");
      }
      h = seed;
      long long t0, t1;
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0)::"memory");
      for (int i = 0; i < kChain; ++i) {
        h = h * 1664525u + 1013904223u;
        // The loaded value feeds the next address: every load waits for the previous one. Volatile loads cannot be
        // removed by ptxas (the chain's values are otherwise dead) and bypass L1.
        const uint64_t line = static_cast<uint64_t>((h & ~1u) | (v & 1u)) & line_mask;
        v = ld_volatile(reinterpret_cast<const uint32_t*>(base + line * kLineBytes));
      }
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1)::"memory");
      if (rep >= 0) cyc[dom][rep] = t1 - t0;
    }
  }
  __threadfence();
  atomicAdd(&counters[1], 1u);
  float med[2];
  for (int d = 0; d < 2; ++d) {  // median of kReps by selection
    for (int i = 0; i <= kReps / 2; ++i) {
      for (int j = i + 1; j < kReps; ++j) {
        if (cyc[d][j] < cyc[d][i]) {
          const long long t = cyc[d][i];
          cyc[d][i] = cyc[d][j];
          cyc[d][j] = t;
        }
      }
    }
    med[d] = static_cast<float>(cyc[d][kReps / 2]) / kChain;
  }
  if (sm >= Q36K_DIE_MAX_SMS) return;
  sm_die[sm] = med[1] < med[0] ? 1 : 0;
  if (lat) {
    lat[2 * sm] = med[0];
    lat[2 * sm + 1] = med[1];
  }
}

}  // namespace
