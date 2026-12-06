// Layout probe for crates/q36k/src/attn/dl.rs (see abi_probe.h): attn_dl_kernel's Params, the attn_dl.cu launch
// constants and the area / die constants its kernels name.
#include "../attn/attn_dl.cu"
#include "abi_probe.h"

int main() {
#define S(T, R) Q36K_ABI_STRUCT("crate::attn::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::attn::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::attn::" #R, N)
  S(Params, dl::Params);
  F(Params, dl::Params, out);
  F(Params, dl::Params, q);
  F(Params, dl::Params, page_table);
  F(Params, dl::Params, pt_stride);
  F(Params, dl::Params, kv_lens);
  F(Params, dl::Params, cu_q);
  F(Params, dl::Params, sm_die);
  F(Params, dl::Params, part);
  F(Params, dl::Params, ctr);
  F(Params, dl::Params, trace);
  F(Params, dl::Params, scale_log2);
  F(Params, dl::Params, num_seqs);
  F(Params, dl::Params, chunks_per_sm);
  F(Params, dl::Params, steal);
  F(Params, dl::Params, die_split);
  F(Params, dl::Params, rk_pages);
  F(Params, dl::Params, slots);
  F(Params, dl::Params, win_pt);
  C(dl::ATTN_DL_THREADS, kThreads);
  C(dl::ATTN_DL_V4_THREADS, kThreadsV4);
  C(dl::ATTN_DL_SMEM_BYTES, kSmBytes);
  C(dl::ATTN_DL_V4_SMEM_BYTES, kSmBytesV4);
  C(dl::SLOT_FLOATS, kSlotFloats);
  C(dl::TRACE_OFFSET, kTraceOffset);
  C(dl::WIDE_MIN, kWideMin);
  C(crate::die::MAX_SMS, Q36K_DIE_MAX_SMS);
  C(GROUP, kGroup);
  C(PAGE_TOKENS, kPageSize);
  C(DECODE_DL_MAX_Q_LEN, kMaxQ);
  C(SCRATCH_OFFSET, kScratchOffset);
  return 0;
}
