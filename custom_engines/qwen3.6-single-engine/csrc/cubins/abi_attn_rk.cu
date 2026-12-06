// Layout probe for crates/q36k/src/attn/rk.rs (see abi_probe.h): the kernel parameter structs of the RubiKV write path
// (attn_rk.cu), its launch constants and the area's RubiKV constants (diagnostic counter indices, slab bytes).
#include "../attn/attn_rk.cu"
#include "abi_probe.h"

int main() {
#define S(T, R) Q36K_ABI_STRUCT("crate::attn::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::attn::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::attn::" #R, N)
  S(PrepRkParams, rk::PrepRkParams);
  F(PrepRkParams, rk::PrepRkParams, qkv);
  F(PrepRkParams, rk::PrepRkParams, q_w);
  F(PrepRkParams, rk::PrepRkParams, k_w);
  F(PrepRkParams, rk::PrepRkParams, positions);
  F(PrepRkParams, rk::PrepRkParams, cu);
  F(PrepRkParams, rk::PrepRkParams, num_seqs);
  F(PrepRkParams, rk::PrepRkParams, num_decode_seqs);
  F(PrepRkParams, rk::PrepRkParams, slots);
  F(PrepRkParams, rk::PrepRkParams, r);
  F(PrepRkParams, rk::PrepRkParams, rmu);
  F(PrepRkParams, rk::PrepRkParams, d8);
  F(PrepRkParams, rk::PrepRkParams, qpre);
  F(PrepRkParams, rk::PrepRkParams, page_table);
  F(PrepRkParams, rk::PrepRkParams, pt_stride);
  F(PrepRkParams, rk::PrepRkParams, cpages);
  F(PrepRkParams, rk::PrepRkParams, window);
  F(PrepRkParams, rk::PrepRkParams, sinks);
  F(PrepRkParams, rk::PrepRkParams, win_pt);
  F(PrepRkParams, rk::PrepRkParams, img);
  F(PrepRkParams, rk::PrepRkParams, img_pt);
  F(PrepRkParams, rk::PrepRkParams, img_stride);
  F(PrepRkParams, rk::PrepRkParams, first_img);
  F(PrepRkParams, rk::PrepRkParams, q_out);
  F(PrepRkParams, rk::PrepRkParams, num_tokens);
  F(PrepRkParams, rk::PrepRkParams, ntiles);
  F(PrepRkParams, rk::PrepRkParams, gemm_x);
  F(PrepRkParams, rk::PrepRkParams, counters);
  S(OutRkParams, rk::OutRkParams);
  F(OutRkParams, rk::OutRkParams, o);
  F(OutRkParams, rk::OutRkParams, gate);
  F(OutRkParams, rk::OutRkParams, ld_gate);
  F(OutRkParams, rk::OutRkParams, rvt);
  F(OutRkParams, rk::OutRkParams, mu_v);
  F(OutRkParams, rk::OutRkParams, xq);
  F(OutRkParams, rk::OutRkParams, xsf);
  F(OutRkParams, rk::OutRkParams, m);
  F(OutRkParams, rk::OutRkParams, ntiles);
  F(OutRkParams, rk::OutRkParams, pad_rows);
  F(OutRkParams, rk::OutRkParams, gemm_x);
  S(RkCommitParams, rk::CommitRkParams);
  F(RkCommitParams, rk::CommitRkParams, d);
  F(RkCommitParams, rk::CommitRkParams, d8);
  F(RkCommitParams, rk::CommitRkParams, cpages);
  F(RkCommitParams, rk::CommitRkParams, window);
  F(RkCommitParams, rk::CommitRkParams, sinks);
  F(RkCommitParams, rk::CommitRkParams, win_pt);
  F(RkCommitParams, rk::CommitRkParams, page_table);
  F(RkCommitParams, rk::CommitRkParams, pt_stride);
  F(RkCommitParams, rk::CommitRkParams, slots);
  F(RkCommitParams, rk::CommitRkParams, cu);
  F(RkCommitParams, rk::CommitRkParams, kv_lens);
  F(RkCommitParams, rk::CommitRkParams, num_seqs);
  F(RkCommitParams, rk::CommitRkParams, num_decode_seqs);
  F(RkCommitParams, rk::CommitRkParams, img);
  F(RkCommitParams, rk::CommitRkParams, img_pt);
  F(RkCommitParams, rk::CommitRkParams, img_stride);
  F(RkCommitParams, rk::CommitRkParams, snap);
  F(RkCommitParams, rk::CommitRkParams, num_snap);
  F(RkCommitParams, rk::CommitRkParams, snap_base);
  F(RkCommitParams, rk::CommitRkParams, snap_stride);
  F(RkCommitParams, rk::CommitRkParams, counters);
  C(rk::PREP_RK_THREADS, kThreads<false>);
  C(rk::PREP_RK_FUSED_THREADS, kPrepThreads<true>);
  C(rk::OUT_RK_THREADS, kThreads<true>);
  C(rk::RK_COMMIT_THREADS, kCommitThreads);
  C(rk::PREP_RK_SMEM_BYTES, kSmemPrep);
  C(rk::PREP_RK_FUSED_SMEM_BYTES, kSmemPrepF);
  C(rk::OUT_RK_SMEM_BYTES, kSmemOut);
  C(RK_COUNTERS, Q36K_ATTN_RUBIKV_COUNTERS);
  C(RK_CNT_K_SAT, Q36K_ATTN_RUBIKV_CNT_K_SAT);
  C(RK_CNT_V_SAT, Q36K_ATTN_RUBIKV_CNT_V_SAT);
  C(RK_CNT_Q_SAT, Q36K_ATTN_RUBIKV_CNT_Q_SAT);
  C(RK_CNT_QPRE_SAT, Q36K_ATTN_RUBIKV_CNT_QPRE_SAT);
  C(RK_CNT_DEMOTE_SAT, Q36K_ATTN_RUBIKV_CNT_DEMOTE_SAT);
  C(RK_SLAB_BYTES, kSlab);
  return 0;
}
