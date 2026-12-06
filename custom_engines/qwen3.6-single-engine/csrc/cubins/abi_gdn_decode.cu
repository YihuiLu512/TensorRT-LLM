// Layout probe for crates/q36k/src/gdn.rs and src/gdn/decode.rs (see abi_probe.h): the gdn.h structs, the kernel
// parameter structs and launch constants of gdn_decode.cu, and the area's fixed dimensions.
#include "../gdn/gdn_decode.cu"
#include "abi_probe.h"

int main() {
  using namespace q36k::gdn;
#define S(T, R) Q36K_ABI_STRUCT("crate::gdn::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::gdn::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::gdn::" #R, N)
  S(q36k_gdn_state, State);
  F(q36k_gdn_state, State, ssm);
  F(q36k_gdn_state, State, ssm_stride);
  F(q36k_gdn_state, State, conv);
  F(q36k_gdn_state, State, conv_stride);
  F(q36k_gdn_state, State, pend);
  F(q36k_gdn_state, State, pend_stride);
  S(q36k_gdn_ckpt, Ckpt);
  F(q36k_gdn_ckpt, Ckpt, ssm);
  F(q36k_gdn_ckpt, Ckpt, ssm_stride);
  F(q36k_gdn_ckpt, Ckpt, conv);
  F(q36k_gdn_ckpt, Ckpt, conv_stride);
  S(q36k_gdn_batch, Batch);
  F(q36k_gdn_batch, Batch, cu_seqlens);
  F(q36k_gdn_batch, Batch, positions);
  F(q36k_gdn_batch, Batch, slots);
  F(q36k_gdn_batch, Batch, ckpt_start);
  F(q36k_gdn_batch, Batch, ckpt_dst);
  S(q36k_gdn_mxfp8, Mxfp8);
  F(q36k_gdn_mxfp8, Mxfp8, xq);
  F(q36k_gdn_mxfp8, Mxfp8, xsf);
  F(q36k_gdn_mxfp8, Mxfp8, m);
  F(q36k_gdn_mxfp8, Mxfp8, n);
  S(DecodeParams, decode::DecodeParams);
  F(DecodeParams, decode::DecodeParams, qkvz);
  F(DecodeParams, decode::DecodeParams, ld_qkvz);
  F(DecodeParams, decode::DecodeParams, ba);
  F(DecodeParams, decode::DecodeParams, ld_ba);
  F(DecodeParams, decode::DecodeParams, xn);
  F(DecodeParams, decode::DecodeParams, ld_xn);
  F(DecodeParams, decode::DecodeParams, w_ba);
  F(DecodeParams, decode::DecodeParams, out);
  F(DecodeParams, decode::DecodeParams, ld_out);
  F(DecodeParams, decode::DecodeParams, xq);
  F(DecodeParams, decode::DecodeParams, xsf);
  F(DecodeParams, decode::DecodeParams, q_m);
  F(DecodeParams, decode::DecodeParams, par);
  F(DecodeParams, decode::DecodeParams, st);
  F(DecodeParams, decode::DecodeParams, ck);
  F(DecodeParams, decode::DecodeParams, b);
  F(DecodeParams, decode::DecodeParams, n_commit);
  F(DecodeParams, decode::DecodeParams, nseq);
  F(DecodeParams, decode::DecodeParams, max_q);
  F(DecodeParams, decode::DecodeParams, commit);
  F(DecodeParams, decode::DecodeParams, pdl);
  F(DecodeParams, decode::DecodeParams, fold);
  S(PfRegions, decode::PrefetchStateParams);
  F(PfRegions, decode::PrefetchStateParams, p);
  F(PfRegions, decode::PrefetchStateParams, bytes);
  C(decode::DECODE_THREADS, kNT);
  C(decode::MID_DECODE_THREADS, kMidNT);
  C(decode::MID3_DECODE_THREADS, kM3NT);
  C(decode::SMALL_DECODE_THREADS, kSmNT);
  C(decode::SMALL_DECODE_CLUSTER, kSmCl);
  C(decode::PF_SEQ_CHUNKS, kPfSeqChunks);
  C(decode::PF_CHUNK_BYTES, kPfChunk);
  C(decode::DECODE_5_6_SMEM_BYTES, (Lay<5, 6>::kSmBytes));
  C(decode::DECODE_6_6_SMEM_BYTES, (Lay<6, 6>::kSmBytes));
  C(decode::DECODE_7_7_SMEM_BYTES, (Lay<7, 7>::kSmBytes));
  C(decode::DECODE_1_7_SMEM_BYTES, (Lay<1, 7>::kSmBytes));
  C(decode::MID_DECODE_5_6_SMEM_BYTES, (MidLay<5, 6>::kSmBytes));
  C(decode::MID_DECODE_6_6_SMEM_BYTES, (MidLay<6, 6>::kSmBytes));
  C(decode::MID_DECODE_7_7_SMEM_BYTES, (MidLay<7, 7>::kSmBytes));
  C(decode::MID3_DECODE_5_6_SMEM_BYTES, (Mid3Lay<5, 6>::kSmBytes));
  C(decode::MID3_DECODE_6_6_SMEM_BYTES, (Mid3Lay<6, 6>::kSmBytes));
  C(NUM_K_HEADS, kHK);
  C(NUM_V_HEADS, kHV);
  C(HEAD_DIM, kD);
  C(CONV_DIM, kConvDim);
  C(BA_DIM, Q36K_GDN_BA_DIM);
  C(crate::HIDDEN, kBaK);
  C(CKPT_EVERY, kCkptEvery);
  C(CONV_ROWS, kConvRows);
  C(MAX_Q_LEN, kMaxQ);
  C(SSM_BYTES, Q36K_GDN_SSM_ELEMS * 2);
  C(CONV_BYTES, Q36K_GDN_CONV_ELEMS * 2);
  C(PEND_HEAD_BYTES, Q36K_GDN_PEND_HEAD_BYTES);
  C(PEND_BYTES, Q36K_GDN_PEND_BYTES);
  C(LAYER_PARAMS_BYTES, kParBytes);
  C(Z_COL, kZCol);
  return 0;
}
