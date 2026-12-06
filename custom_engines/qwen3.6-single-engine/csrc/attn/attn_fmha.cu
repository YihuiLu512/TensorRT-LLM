// Device side of the paged FP8 attention for the full-attention layers (the trtllm-gen FMHA cubins and the Kernel
// Factory prefill kernels are foreign blobs; crates/q36k/src/attn/fmha.rs drives them): the workspace layout constants
// (checked against crates/q36k by abi_attn.cu), the cumulative-KV-length scan (launched by crates/q36k/src/attn.rs),
// and FlashInfer's LSE-from-(max, sum) kernel (lse.cuh, which the trtllm-gen runner launches for the split-KV LSE
// output).
#include "flashinfer/trtllm/fmha/lse.cuh"
#include "q36k/attn.h"

namespace {

// ---- Constants & workspace layout -----------------------------------------------------------------------------------
// Workspace layout: [split-KV semaphores (64 KiB) | cumulative KV lengths (64 KiB) | KF work list | scratch (>= 4 MiB)]
constexpr int kNumQHeads = Q36K_ATTN_NUM_Q_HEADS;
constexpr size_t kCounterBytes = 64 * 1024;  // 16384 uint32 semaphores, zeroed once
constexpr size_t kCounterSlots = kCounterBytes / sizeof(uint32_t);
constexpr size_t kCumKvOffset = kCounterBytes;
constexpr size_t kKfPlanOffset = 128 * 1024;
// KF work list (host staging has the same layout): plan rows | CTA bins | merge rows | merge bins.
constexpr int64_t kKfCapWork = 32768, kKfCapBins = 1024, kKfCapMrg = 32768, kKfCapMbin = 1024;
constexpr int64_t kKfPlanF = 12, kKfMrgF = 8;
constexpr size_t kKfPlanBytes = kKfCapWork * kKfPlanF * 4;
constexpr size_t kKfBinsOffset = kKfPlanBytes;
constexpr size_t kKfMrgOffset = kKfBinsOffset + kKfCapBins * 4;
constexpr size_t kKfMbinOffset = kKfMrgOffset + kKfCapMrg * kKfMrgF * 4;
constexpr size_t kKfStagingBytes = kKfMbinOffset + kKfCapMbin * 4;
constexpr size_t kScratchOffset = 4 * 1024 * 1024;
static_assert((Q36K_ATTN_MAX_SEQS + 1) * sizeof(int32_t) <= kKfPlanOffset - kCumKvOffset);
static_assert(kKfPlanOffset + kKfStagingBytes <= kScratchOffset);
static_assert(kKfPlanOffset + kKfStagingBytes <= Q36K_ATTN_DL_COUNTER_OFFSET &&
              Q36K_ATTN_DL_COUNTER_OFFSET + Q36K_ATTN_DL_COUNTER_BYTES <= kScratchOffset);
static_assert(kKfPlanOffset + kKfStagingBytes <= Q36K_ATTN_KV4_COUNTER_OFFSET &&
              Q36K_ATTN_KV4_COUNTER_OFFSET + Q36K_ATTN_KV4_COUNTER_BYTES <= Q36K_ATTN_DL_COUNTER_OFFSET);
static_assert(Q36K_ATTN_MAX_SEQS * kNumQHeads <= kCounterSlots);

[[maybe_unused]]
__global__ void cum_kv_lens_kernel(const int32_t* __restrict__ kv_lens, int32_t* __restrict__ cum, int num_seqs) {
  // One block of 1024 threads: inclusive scan of kv_lens, cum[0] = 0.
  __shared__ int32_t warp_sums[32];
  const int tid = threadIdx.x;
  int32_t v = tid < num_seqs ? kv_lens[tid] : 0;
  const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int32_t n = __shfl_up_sync(0xffffffffu, v, o);
    if (lane >= o) v += n;
  }
  if (lane == 31) warp_sums[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int32_t s = warp_sums[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int32_t n = __shfl_up_sync(0xffffffffu, s, o);
      if (lane >= o) s += n;
    }
    warp_sums[lane] = s;
  }
  __syncthreads();
  if (warp > 0) v += warp_sums[warp - 1];
  if (tid == 0) cum[0] = 0;
  if (tid < num_seqs) cum[tid + 1] = v;
}

}  // namespace
