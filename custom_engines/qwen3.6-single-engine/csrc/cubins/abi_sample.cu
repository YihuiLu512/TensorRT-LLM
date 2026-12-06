// Layout probe for crates/q36k/src/sample.rs and sample/select.rs (see abi_probe.h).
#include "../sample/sample.cu"
#include "abi_probe.h"

int main() {
#define S(T, R) Q36K_ABI_STRUCT("crate::sample::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::sample::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::sample::" #R, N)
  S(q36k_sample_state, State);
  F(q36k_sample_state, State, temperature);
  F(q36k_sample_state, State, top_k);
  F(q36k_sample_state, State, top_p);
  F(q36k_sample_state, State, presence_penalty);
  F(q36k_sample_state, State, repetition_penalty);
  F(q36k_sample_state, State, seed);
  F(q36k_sample_state, State, prompt_bits);
  F(q36k_sample_state, State, output_bits);
  F(q36k_sample_state, State, bits_stride);
  F(q36k_sample_state, State, num_slots);
  F(q36k_sample_state, State, vocab);
  S(q36k_sample_slot_params, SlotParams);
  F(q36k_sample_slot_params, SlotParams, temperature);
  F(q36k_sample_slot_params, SlotParams, top_k);
  F(q36k_sample_slot_params, SlotParams, top_p);
  F(q36k_sample_slot_params, SlotParams, presence_penalty);
  F(q36k_sample_slot_params, SlotParams, repetition_penalty);
  F(q36k_sample_slot_params, SlotParams, reserved);
  F(q36k_sample_slot_params, SlotParams, seed);
  S(q36k_sample_draft_q, DraftQ);
  F(q36k_sample_draft_q, DraftQ, n);
  F(q36k_sample_draft_q, DraftQ, id);
  F(q36k_sample_draft_q, DraftQ, logq);
  F(q36k_sample_draft_q, DraftQ, max_drafts);
  F(q36k_sample_draft_q, DraftQ, num_slots);
  // The parameter structs of the prep / select / pass / finalize kernels (crate::sample::select).
  S(RowInfo, select::RowInfo);
  F(RowInfo, select::RowInfo, thr);
  F(RowInfo, select::RowInfo, lse);
  F(RowInfo, select::RowInfo, rowmax);
  F(RowInfo, select::RowInfo, rowmax_u);
  F(RowInfo, select::RowInfo, token);
  F(RowInfo, select::RowInfo, nsurv);
  F(RowInfo, select::RowInfo, accept);
  F(RowInfo, select::RowInfo, mode);
  F(RowInfo, select::RowInfo, sample);
  F(RowInfo, select::RowInfo, nprop);
  F(RowInfo, select::RowInfo, qn);
  S(Args, select::SelectParams);
  F(Args, select::SelectParams, logits);
  F(Args, select::SelectParams, ld);
  F(Args, select::SelectParams, vocab);
  F(Args, select::SelectParams, num_reqs);
  F(Args, select::SelectParams, max_rows);
  F(Args, select::SelectParams, nch);
  F(Args, select::SelectParams, nsl);
  F(Args, select::SelectParams, nsub);
  F(Args, select::SelectParams, ngrp);
  F(Args, select::SelectParams, cu_rows);
  F(Args, select::SelectParams, req_seq);
  F(Args, select::SelectParams, slots);
  F(Args, select::SelectParams, kv_lens);
  F(Args, select::SelectParams, drafts);
  F(Args, select::SelectParams, ld_drafts);
  F(Args, select::SelectParams, ld_dstep);
  F(Args, select::SelectParams, draft_pass);
  F(Args, select::SelectParams, dq);
  F(Args, select::SelectParams, draft_out);
  F(Args, select::SelectParams, st);
  F(Args, select::SelectParams, wmax);
  F(Args, select::SelectParams, warg);
  F(Args, select::SelectParams, wsum);
  F(Args, select::SelectParams, submax);
  F(Args, select::SelectParams, gmax);
  F(Args, select::SelectParams, rinfo);
  F(Args, select::SelectParams, surv_val);
  F(Args, select::SelectParams, surv_id);
  F(Args, select::SelectParams, pval);
  F(Args, select::SelectParams, pid);
  F(Args, select::SelectParams, rsum);
  F(Args, select::SelectParams, prop);
  F(Args, select::SelectParams, work);
  F(Args, select::SelectParams, work_count);
  F(Args, select::SelectParams, gflag);
  F(Args, select::SelectParams, out_tokens);
  F(Args, select::SelectParams, ld_out);
  F(Args, select::SelectParams, num_out);
  F(Args, select::SelectParams, n_commit);
  C(MAX_ROWS_PER_REQ, Q36K_SAMPLE_MAX_ROWS_PER_REQ);
  C(FAST_TOP_K, Q36K_SAMPLE_FAST_TOP_K);
  C(EXACT_TOP_K, Q36K_SAMPLE_EXACT_TOP_K);
  C(DRAFT_TOP_K, Q36K_SAMPLE_DRAFT_TOP_K);
  C(DRAFT_SALT, Q36K_SAMPLE_DRAFT_SALT);
  C(MAX_VOCAB, kMaxVocab);
  C(SLICE_TOKENS, kSlice);
  C(ARGMAX_SLICE_THREADS, kPrepThreads);
  C(ARGMAX_MERGE_THREADS, kArgmaxMergeThreads);
  C(select::CHUNK_TOKENS, kChunk);
  C(select::SUB_TOKENS, kSub);
  C(select::GROUP_TOKENS, kGrp);
  C(select::MAX_PROPOSALS, kProp);
  C(select::PREP_THREADS, kPrepThreads);
  C(select::SELECT_THREADS, kSelThreads);
  C(select::SELECT_SMEM_BYTES, kSelDynSmem);
  C(select::PASS_THREADS, kPassThreads);
  C(select::PASS_PER_SM, kPassPerSM);
  C(select::FINALIZE_THREADS, kPrepThreads);
  return 0;
}
