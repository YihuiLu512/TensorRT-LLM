// Layout probe for crates/q36k/src/gdn/prefill.rs (see abi_probe.h): kernel parameter structs of gdn_prefill.cu and
// its launch constants.
#include "../gdn/gdn_prefill.cu"
#include "abi_probe.h"

int main() {
  using namespace q36k::gdn;
#define S(T, R) Q36K_ABI_STRUCT("crate::gdn::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::gdn::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::gdn::" #R, N)
  S(FiMeta, prefill::FiMeta);
  F(FiMeta, prefill::FiMeta, ck);
  F(FiMeta, prefill::FiMeta, omap);
  F(FiMeta, prefill::FiMeta, bounds);
  F(FiMeta, prefill::FiMeta, sidx);
  S(CpMeta, prefill::CpMeta);
  F(CpMeta, prefill::CpMeta, m);
  F(CpMeta, prefill::CpMeta, pool);
  F(CpMeta, prefill::CpMeta, bA);
  F(CpMeta, prefill::CpMeta, sA);
  F(CpMeta, prefill::CpMeta, ckA);
  F(CpMeta, prefill::CpMeta, bC);
  F(CpMeta, prefill::CpMeta, sC);
  F(CpMeta, prefill::CpMeta, ckC);
  S(PrefillParams, prefill::PrefillParams);
  F(PrefillParams, prefill::PrefillParams, qkvz);
  F(PrefillParams, prefill::PrefillParams, ld_qkvz);
  F(PrefillParams, prefill::PrefillParams, ba);
  F(PrefillParams, prefill::PrefillParams, ld_ba);
  F(PrefillParams, prefill::PrefillParams, out);
  F(PrefillParams, prefill::PrefillParams, ld_out);
  F(PrefillParams, prefill::PrefillParams, par);
  F(PrefillParams, prefill::PrefillParams, st);
  F(PrefillParams, prefill::PrefillParams, ck);
  F(PrefillParams, prefill::PrefillParams, b);
  F(PrefillParams, prefill::PrefillParams, n_commit);
  F(PrefillParams, prefill::PrefillParams, n);
  F(PrefillParams, prefill::PrefillParams, row0);
  F(PrefillParams, prefill::PrefillParams, rows);
  F(PrefillParams, prefill::PrefillParams, fm);
  F(PrefillParams, prefill::PrefillParams, cp);
  F(PrefillParams, prefill::PrefillParams, wq);
  F(PrefillParams, prefill::PrefillParams, wk);
  F(PrefillParams, prefill::PrefillParams, wv);
  F(PrefillParams, prefill::PrefillParams, wg);
  F(PrefillParams, prefill::PrefillParams, wb);
  F(PrefillParams, prefill::PrefillParams, wa);
  F(PrefillParams, prefill::PrefillParams, cT);
  F(PrefillParams, prefill::PrefillParams, cA);
  F(PrefillParams, prefill::PrefillParams, cgc);
  F(PrefillParams, prefill::PrefillParams, cbeta);
  C(prefill::PREFILL_CONV_THREADS, kConvThreads);
  C(prefill::CONV_BLOCKS, kConvBlocks);
  C(prefill::CONV_MAX_TILE_LOG, kConvMaxTileLog);
  C(prefill::PREFILL_CONV_RING6_SMEM_BYTES, conv_smem_bytes<6>());
  C(prefill::PREFILL_CONV_RING12_SMEM_BYTES, conv_smem_bytes<12>());
  C(prefill::CHUNK_PREP_SMEM_BYTES, sizeof(PrepSmem));
  C(prefill::CHUNK_STATE_1_SMEM_BYTES, (sizeof(StateSmem<32, 1>)));
  C(prefill::CHUNK_STATE_2_SMEM_BYTES, (sizeof(StateSmem<32, 2>)));
  C(prefill::CP_COMBINE_SMEM_BYTES, kCpCombineSmem);
  C(prefill::CP_PREP_THREADS, kCpPrepThreads);
  C(prefill::CP_PREP_PARTS, kCpPrepParts);
  C(prefill::CP_ROWS, kCpRows);
  C(prefill::CP_SLOTS, kCpSlots);
  C(prefill::CP_POOL_STRIDE, kCpSlot);
  C(prefill::CP_MAX_SEG, kCpMaxSeg);
  C(prefill::FI_MAX_SEQS, kFiMaxSeqs);
  C(prefill::FI_GAP, kFiGap);
  C(prefill::CHUNK_ROWS, kC);
  return 0;
}
