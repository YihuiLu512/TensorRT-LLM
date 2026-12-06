// Layout probe for crates/q36k/src/misc.rs and misc/norm.rs (see abi_probe.h).
#include "../misc/misc.cu"
#include "abi_probe.h"

int main() {
#define S(T, R) Q36K_ABI_STRUCT("crate::misc::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::misc::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::misc::" #R, N)
#define FA(T, R, f, rf) Q36K_ABI_FIELD_AS("crate::misc::" #R, T, f, #rf)
  S(q36k_gather, Gather);
  F(q36k_gather, Gather, out);
  F(q36k_gather, Gather, ld_out);
  FA(q36k_gather, Gather, in, input);
  F(q36k_gather, Gather, ld_in);
  F(q36k_gather, Gather, cols);
  S(q36k_copy, CopyRegion);
  F(q36k_copy, CopyRegion, dst);
  F(q36k_copy, CopyRegion, src);
  F(q36k_copy, CopyRegion, bytes);
  S(q36k_prefetch_region, PrefetchRegion);
  F(q36k_prefetch_region, PrefetchRegion, p);
  F(q36k_prefetch_region, PrefetchRegion, bytes);
  S(GatherArgs, GatherParams);
  F(GatherArgs, GatherParams, out);
  FA(GatherArgs, GatherParams, in, input);
  F(GatherArgs, GatherParams, ld_out);
  F(GatherArgs, GatherParams, ld_in);
  F(GatherArgs, GatherParams, cols);
  S(CopyArgs, CopyBatchParams);
  F(CopyArgs, CopyBatchParams, src);
  F(CopyArgs, CopyBatchParams, dst);
  F(CopyArgs, CopyBatchParams, n16);
  F(CopyArgs, CopyBatchParams, first);
  F(CopyArgs, CopyBatchParams, n);
  S(PrefetchArgs, PrefetchL2Params);
  F(PrefetchArgs, PrefetchL2Params, p);
  F(PrefetchArgs, PrefetchL2Params, bytes);
  F(PrefetchArgs, PrefetchL2Params, n);
  C(SILU_MUL_THREADS, kSiluThreads);
  C(COPY_BATCH_THREADS, kCopyThreads);
  C(COPY_PIECE_BYTES, kCopyPiece);
  C(PREFETCH_L2_THREADS, kPrefetchThreads);
  C(GATHER_ROWS_BATCH_MAX_GATHERS, Q36K_GATHER_BATCH_MAX);
  C(COPY_REGIONS_PER_LAUNCH, Q36K_COPY_BATCH_MAX);
  C(PREFETCH_L2_MAX_REGIONS, Q36K_PREFETCH_MAX);
  return 0;
}
