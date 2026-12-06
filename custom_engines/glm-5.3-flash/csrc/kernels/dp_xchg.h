// Attention-DP large-step exchanges over NVLink peer memory (one process, every rank's buffers
// mapped): the steps whose exchange rows exceed the Lamport path, typically one rank's prefill
// chunk (thousands of rows) beside the other ranks' decode rows.
//
// - all-gather of every rank's row segment to every rank (MoE dispatch, KDA-split input): a
//   segment of at least kXSplitRows rows is sent in parts to the other ranks, which forward their
//   part to the remaining ranks once it arrived, so the source's links carry the segment once and
//   every rank receives it at about the same time (NCCL's broadcast chain carries it once but
//   reaches the ranks in ring order); smaller segments go to every rank directly.
// - reduce of every rank's partial rows to the segment's owner (MoE combine, KDA-split output):
//   the other ranks each sum a part of a large segment over the ranks' partials (loads from every
//   rank at once) and store the sum into the owner's output, so the owner's inbound carries its
//   rows once instead of the 3x of a reduce to one rank; small segments are summed by their owner.
// When most ranks hold a large segment, every segment goes the direct way (pushed to every rank /
// summed by its owner): the relays would only add a phase.
// Measured with all four GPUs moving data at once (tests/bench_ce.cu, 4096 x 4096 bf16): reduce to
// one rank 86.9 us vs NCCL ring 158.4; stores to peers reach ~0.6 TB/s per GPU where loads of one
// source at a time reach ~0.33 and copy engines ~0.35-0.5.
#pragma once

#include "../common.h"

namespace glm {
namespace k {

constexpr int kXMax = 8;
constexpr int kXSplitRows = 256;  // segments relayed over the other ranks from this many rows ...
constexpr int kXSplitMax = 2;     // ... when at most this many segments are that large
constexpr int kXChunks = 1;  // chunks of a relayed all-gather part, each forwarded once complete
                             // (2 / 4 / 8 chunks: no faster, the forwarders' inbound is shared)
// arrival counters: [ag 1, ag 2, rs A, rs B][source], then [source][chunk] of relayed parts
constexpr int kXFlagWords = 4 * kXMax + kXMax * kXChunks;

// every rank's exchange buffers (peer pointers) and arrival counters (zeroed)
struct XPeers {
  uint32_t* flags[kXMax];
  uint8_t* dp_recv[kXMax];     // MoE dispatch rows
  bf16* moe_partial[kXMax];    // MoE combine partial rows
  bf16* out[kXMax];            // sublayer output rows (b.out)
  bf16* ks_x[kXMax];           // KDA-split input rows
  bf16* ks_out[kXMax];         // KDA-split partial output rows
};

// one exchange's row segments: rank r's segment has n[r] rows starting at row off[r] of the
// gathered / partial buffers (the same position on every rank)
struct XSeg {
  int n[kXMax] = {};
  int off[kXMax] = {};
  int dp = 0;
  // reduce: the caller rewrites the partials only after another exchange of every rank (whose
  // first wait orders it after every peer's loads of them): without relayed segments, the reduce
  // then returns once this rank's rows are summed, without waiting for the peers to finish
  bool reuse_after_xchg = false;
};

// all-gather: this rank's n[me] rows of row_bytes (a multiple of 16) at src to rows off[me].. of
// every rank's dst[r]. Returns (stream order) when every segment is in this rank's dst. Every
// rank calls it with the same seg and epoch (1, 2, ... per call); relay_epochs ([dp], zeroed once)
// counts the relays of each source's segments (updated here, the same way on every rank).
void x_allgather(const XPeers& peers, int me, const XSeg& seg, const void* src,
                 void* const* dst, size_t row_bytes, uint32_t epoch, uint32_t* relay_epochs,
                 cudaStream_t st);
// reduce: rows off[s] .. off[s] + n[s] of every rank's part[r] ([rows][H] bf16) summed (fp32, rank
// order, one rounding) into rows out_off[s].. of owner s's out[s]. Returns when this rank's rows
// are complete and every rank has finished reading this rank's partials.
void x_reduce(const XPeers& peers, int me, const XSeg& seg, bf16* const* part, bf16* const* out,
              const int* out_off, int H, uint32_t epoch, cudaStream_t st);

}  // namespace k
}  // namespace glm
