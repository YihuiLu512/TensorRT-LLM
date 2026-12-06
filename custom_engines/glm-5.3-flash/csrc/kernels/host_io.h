// Step metadata in and sampled outputs out without one DMA per array: the host packs a step's small
// uploads into one pinned staging buffer, one DMA moves it to the device and one scatter kernel
// copies the pieces to their buffers; the step's tokens / MTP drafts / accepted counts are written
// by one kernel straight into mapped pinned host memory.
#pragma once

#include <cuda_runtime.h>

#include "sampling.h"

namespace glm {
namespace k {

// one piece of a packed upload: nwords 32-bit words from src + src_off to dst (a device address);
// pieces are at most kPackItemWords words
struct PackItem {
  unsigned long long dst;
  unsigned int src_off;
  unsigned int nwords;
};
constexpr int kPackItemWords = 1024;

// items and src in device memory; one CTA per item
void pack_scatter(const PackItem* items, int n, const unsigned char* src, cudaStream_t s);

// out (device pointer of mapped pinned host memory): [tokens S][drafts nd][accepted na]
void publish_outputs(const int* tokens, int S, const int* drafts, int nd, const int* accepted, int na,
                     int* out, cudaStream_t s);

// Overlapped decode steps (GLM_OVERLAP): after a CUDA-graph decode step, one kernel publishes its outputs (as
// publish_outputs) and turns them into the inputs of the next step of the same batch in place, so that step can be
// launched before the host has read them. Per sequence s < nseq (rows s * dt ..): a = accepted[s] (0 without MTP),
// ids = [tokens[row + a], drafts[s * ndraft ..]], positions += 1 + a, kda_replay = a, the sampled rows' RNG step
// += 1 + a (the host's num_computed / output / drafts / kda_replay after processing the step); plus the block-table
// entries (slot, block, page) the host allocated for the next step.
constexpr int kAdvMaxBt = 64;
struct StepAdvance {
  const int* tokens = nullptr;
  const int* drafts = nullptr;
  const int* accepted = nullptr;
  int S = 0, nd = 0, na = 0;  // published: [tokens S][drafts nd][accepted na]
  int* pub = nullptr;         // device pointer of mapped pinned host memory (null: not published)
  int nseq = 0;               // sequences to advance (0: publish only)
  int dt = 1;                 // tokens per sequence
  int ndraft = 0;             // drafts per sequence
  int* ids = nullptr;
  int* positions = nullptr;
  int* kda_replay = nullptr;
  SampleParams* sp = nullptr;
  int* block_tables = nullptr;
  int max_blocks = 0;
  int nbt = 0;
  int3 bt[kAdvMaxBt];
};
void step_advance(const StepAdvance& a, cudaStream_t s);

}  // namespace k
}  // namespace glm
