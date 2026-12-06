// q36k-nvcc-flags: -I${CSRC}/third_party/flashinfer_fmha/include -Dflashinfer=q36k_fi_fmha -Dtensorrt_llm=q36k_fi_fmha_trtllm
// Layout probe for crates/q36k/src/attn.rs and src/attn/fmha.rs (see abi_probe.h): the trtllm-gen FMHA KernelParams
// (the by-value kernel parameter of the FMHA cubins), q36k_attn_prefill_plan (crate::attn::PrefillPlan), the area's
// fixed dimensions (include/q36k/attn.h) and the attn_fmha.cu workspace layout.
#include "../attn/attn_fmha.cu"
#include "flashinfer/trtllm/fmha/kernelParams.h"
#include "abi_probe.h"

int main() {
#define S(T, R) Q36K_ABI_STRUCT("crate::attn::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::attn::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::attn::" #R, N)
#define FA(T, R, f, rf) Q36K_ABI_FIELD_AS("crate::attn::" #R, T, f, #rf)
  S(KernelParams, fmha::KernelParams);
  F(KernelParams, fmha::KernelParams, tmaQ_);
  F(KernelParams, fmha::KernelParams, tmaK_);
  F(KernelParams, fmha::KernelParams, tmaKSlidingWindowKvPool_);
  F(KernelParams, fmha::KernelParams, tmaV_);
  F(KernelParams, fmha::KernelParams, tmaO_);
  F(KernelParams, fmha::KernelParams, tmaKSf_);
  F(KernelParams, fmha::KernelParams, tmaVSf_);
  F(KernelParams, fmha::KernelParams, logicalGridDimX);
  F(KernelParams, fmha::KernelParams, logicalGridDimY);
  F(KernelParams, fmha::KernelParams, logicalGridDimZ);
  F(KernelParams, fmha::KernelParams, ptrO);
  F(KernelParams, fmha::KernelParams, ptrSfO);
  F(KernelParams, fmha::KernelParams, ptrAttentionSinks);
  F(KernelParams, fmha::KernelParams, ptrCumSeqLensQ);
  F(KernelParams, fmha::KernelParams, ptrCumSeqLensKv);
  F(KernelParams, fmha::KernelParams, ptrCustomMask);
  F(KernelParams, fmha::KernelParams, ptrCustomMaskOffsets);
  F(KernelParams, fmha::KernelParams, ptrDebugO);
  F(KernelParams, fmha::KernelParams, ptrDsv4InvRopeCosSinCache);
  F(KernelParams, fmha::KernelParams, ptrDsv4OScale);
  F(KernelParams, fmha::KernelParams, ptrFirstSparseMaskOffsetsKv);
  F(KernelParams, fmha::KernelParams, ptrMultiCtasKvCounter);
  F(KernelParams, fmha::KernelParams, ptrOutputScale);
  F(KernelParams, fmha::KernelParams, ptrPageIdxKv);
  F(KernelParams, fmha::KernelParams, ptrPartialO);
  F(KernelParams, fmha::KernelParams, ptrPartialStats);
  F(KernelParams, fmha::KernelParams, ptrSageAttnSfsK);
  F(KernelParams, fmha::KernelParams, ptrSageAttnSfsP);
  F(KernelParams, fmha::KernelParams, ptrSageAttnSfsQ);
  F(KernelParams, fmha::KernelParams, ptrSageAttnSfsV);
  F(KernelParams, fmha::KernelParams, ptrScaleSoftmaxLog2);
  F(KernelParams, fmha::KernelParams, ptrScaleSfKv);
  F(KernelParams, fmha::KernelParams, ptrScaleSfO);
  F(KernelParams, fmha::KernelParams, ptrSeqLensKv);
  F(KernelParams, fmha::KernelParams, ptrSkipSoftmaxStats);
  F(KernelParams, fmha::KernelParams, ptrSoftmaxStats);
  F(KernelParams, fmha::KernelParams, ptrSparseMlaTopKLens);
  F(KernelParams, fmha::KernelParams, ptrVariableWindowTokenEnds);
  F(KernelParams, fmha::KernelParams, ptrVariableWindowTokenStarts);
  F(KernelParams, fmha::KernelParams, mLeftSlidingWindow);
  F(KernelParams, fmha::KernelParams, mRightSlidingWindow);
  F(KernelParams, fmha::KernelParams, mBatchSize);
  F(KernelParams, fmha::KernelParams, mChunkedAttentionSizeLog2);
  F(KernelParams, fmha::KernelParams, mDsv4ScaleBufM);
  F(KernelParams, fmha::KernelParams, mInflateMax);
  F(KernelParams, fmha::KernelParams, mLogNumEltsPerSageAttnBlkK);
  F(KernelParams, fmha::KernelParams, mLogNumEltsPerSageAttnBlkP);
  F(KernelParams, fmha::KernelParams, mLogNumEltsPerSageAttnBlkQ);
  F(KernelParams, fmha::KernelParams, mLogNumEltsPerSageAttnBlkV);
  F(KernelParams, fmha::KernelParams, mMaxSeqLenQ);
  F(KernelParams, fmha::KernelParams, mMaxSeqLenKv);
  F(KernelParams, fmha::KernelParams, mMaxNumCtasQ);
  F(KernelParams, fmha::KernelParams, mMaxNumCtasKv);
  F(KernelParams, fmha::KernelParams, mMaxNumPagesPerSeqKv);
  F(KernelParams, fmha::KernelParams, mNumHeadsKv);
  F(KernelParams, fmha::KernelParams, mNumHeadsQ);
  F(KernelParams, fmha::KernelParams, mNumHeadsQPerKv);
  F(KernelParams, fmha::KernelParams, mNumHeadsQPerKvDivisor);
  F(KernelParams, fmha::KernelParams, mNumHiddenEltsO);
  F(KernelParams, fmha::KernelParams, mNumPagesInMemPool);
  F(KernelParams, fmha::KernelParams, mNumTokensPerCtaQ);
  F(KernelParams, fmha::KernelParams, mNumTokensPerPageLog2);
  F(KernelParams, fmha::KernelParams, mReshapeFactorKv);
  F(KernelParams, fmha::KernelParams, mOutputScale);
  F(KernelParams, fmha::KernelParams, mScaleSoftmaxLog2);
  F(KernelParams, fmha::KernelParams, mScaleSfKv);
  F(KernelParams, fmha::KernelParams, mScaleSfO);
  F(KernelParams, fmha::KernelParams, mSkipSoftmaxThresholdScaleFactor);
  F(KernelParams, fmha::KernelParams, mSparseAttnTopK);
  F(KernelParams, fmha::KernelParams, mStartTokenIdxSfO);
  F(KernelParams, fmha::KernelParams, mSumOfSeqLensQ);
  F(KernelParams, fmha::KernelParams, mSumOfSeqLensKv);
  F(KernelParams, fmha::KernelParams, mUseBlockSparseAttention);
  F(KernelParams, fmha::KernelParams, mUsesSharedPagedKvIdx);
  S(FastModDivInt32, fmha::FastModDivInt32);
  S(q36k_attn_prefill_plan, PrefillPlan);
  FA(q36k_attn_prefill_plan, PrefillPlan, kernel, tactic);
  F(q36k_attn_prefill_plan, PrefillPlan, sm_count);
  F(q36k_attn_prefill_plan, PrefillPlan, first_row);
  F(q36k_attn_prefill_plan, PrefillPlan, num_seqs);
  FA(q36k_attn_prefill_plan, PrefillPlan, kf_variant, kf_tactic);
  FA(q36k_attn_prefill_plan, PrefillPlan, kf_nwork, kf_num_work_rows);
  FA(q36k_attn_prefill_plan, PrefillPlan, kf_nbins, kf_num_cta_bins);
  FA(q36k_attn_prefill_plan, PrefillPlan, kf_nmrg, kf_num_merge_rows);
  FA(q36k_attn_prefill_plan, PrefillPlan, kf_nmbin, kf_num_merge_bins);
  FA(q36k_attn_prefill_plan, PrefillPlan, kf_nslot, kf_num_slots);
  C(NUM_Q_HEADS, Q36K_ATTN_NUM_Q_HEADS);
  C(NUM_KV_HEADS, Q36K_ATTN_NUM_KV_HEADS);
  C(HEAD_DIM, Q36K_ATTN_HEAD_DIM);
  C(QKV_DIM, Q36K_ATTN_QKV_DIM);
  C(OUT_DIM, Q36K_ATTN_OUT_DIM);
  C(PAGE_TOKENS, Q36K_ATTN_PAGE_SIZE);
  C(KV4_HEAD_BYTES, Q36K_ATTN_KV4_HEAD_BYTES);
  C(V4PT_HEAD_BYTES, Q36K_ATTN_V4PT_HEAD_BYTES);
  C(V4PT_PAGE_BYTES, Q36K_ATTN_V4PT_PAGE_BYTES);
  C(K8_PAGE_BYTES, Q36K_ATTN_K8_PAGE_BYTES);
  C(RK_SLAB_BYTES, Q36K_ATTN_RK_SLAB_BYTES);
  C(RK_PAGE_BYTES, Q36K_ATTN_RK_PAGE_BYTES);
  C(RK_SINKS, Q36K_ATTN_RK_SINKS);
  C(RK_SINK_BYTES, Q36K_ATTN_RK_SINK_BYTES);
  C(MAX_SEQS, Q36K_ATTN_MAX_SEQS);
  C(DECODE_DL_MAX_Q_LEN, Q36K_ATTN_DL_MAX_Q_LEN);
  C(KV4_COUNTER_OFFSET, Q36K_ATTN_KV4_COUNTER_OFFSET);
  C(KV4_COUNTER_BYTES, Q36K_ATTN_KV4_COUNTER_BYTES);
  C(DL_COUNTER_OFFSET, Q36K_ATTN_DL_COUNTER_OFFSET);
  C(DL_COUNTER_BYTES, Q36K_ATTN_DL_COUNTER_BYTES);
  C(COUNTER_BYTES, kCounterBytes);
  C(CUM_KV_OFFSET, kCumKvOffset);
  C(KF_PLAN_OFFSET, kKfPlanOffset);
  C(kf::MAX_WORK_ROWS, kKfCapWork);
  C(kf::MAX_CTA_BINS, kKfCapBins);
  C(kf::MAX_MERGE_ROWS, kKfCapMrg);
  C(kf::MAX_MERGE_BINS, kKfCapMbin);
  C(kf::WORK_ROW_FIELDS, kKfPlanF);
  C(kf::MERGE_ROW_FIELDS, kKfMrgF);
  C(kf::CTA_BINS_OFFSET, kKfBinsOffset);
  C(kf::MERGE_ROWS_OFFSET, kKfMrgOffset);
  C(kf::MERGE_BINS_OFFSET, kKfMbinOffset);
  C(kf::STAGING_BYTES, kKfStagingBytes);
  C(SCRATCH_OFFSET, kScratchOffset);
  return 0;
}
