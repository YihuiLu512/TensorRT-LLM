// Attention DP, decode: the KDA in_proj sharded over the ranks by heads. Under attention DP every
// rank holds all 64 heads of every KDA layer and would stream the whole in_proj (24896 x 4096
// BF16, 204 MB) for its few decode rows; instead every rank multiplies the rows of all ranks
// (all-gathered first) by its head slice (the KDA prefill split's ks_ weights: q | k | v | beta of
// heads [h0, h0 + Hs) and the replicated f_a | g_a, 52.6 MB) and pushes each owner its rows'
// columns, into the owner's full-width projection rows (the tensor-parallel column layout).
//
// The pushes land in Lamport receive buffers (bf16 -0.0 sentinel, -0.0 sent as +0.0): the data is
// the synchronization. Three buffers rotate with a per-rank call epoch kept in device state (CUDA
// graph replays advance it); each call clears the previous call's rows of its own buffer, which
// no peer writes again before the call after next (every rank's next push follows an all-gather
// of every rank's rows, issued after this rank's call).
#pragma once

#include "../common.h"
#include "dp_comm.h"

namespace glm {
namespace k {

constexpr int kKpxRows = 32;  // decode rows per rank (8 sequences x 4 tokens)

// every rank's receive buffers: 3 x [kKpxRows][n_in] bf16
struct KpxPeers {
  bf16* recv[kDpMax] = {};
};
size_t kpx_recv_elems(int n_in);
void kpx_init(bf16* recv, int n_in, cudaStream_t st);  // the sentinel everywhere

// Geometry of a head-slice row (ks_ layout) and of the full projection row.
struct KpxGeom {
  int heads = 0;     // H: all heads (full row: 3 H D + H + 2 D columns)
  int head_dim = 0;  // D
  int hs = 0;        // heads of one slice (H / dp); a multiple of 8
  int n_in = 0;      // full row width
  int nin = 0;       // slice row width (3 hs D + hs + 2 D)
};

// The slice rows of every rank's rows (slice: [c.total()][g.nin], rank-major as the all-gather:
// rank q's row j at c.offset(q) + j) to their owners: q | k | v | beta columns to every owner,
// f_a | g_a only to this rank's own rows; then this rank's c.n[rank] rows, once every rank's
// columns arrived, into proj ([c.n[rank]][g.n_in]). state: kDpStateWords zeroed words.
void kpx_exchange(bf16* proj, const bf16* slice, const KpxGeom& g, const DpCounts& c,
                  const KpxPeers& peers, uint32_t* state, int rank, cudaStream_t st);

}  // namespace k
}  // namespace glm
