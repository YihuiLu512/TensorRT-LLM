// Layout probe for crates/q36k/src/attn/kv4.rs (see abi_probe.h): the attn_kv4.cu launch constants and the area
// constants its kernels name.
#include "../attn/attn_kv4.cu"
#include "abi_probe.h"

int main() {
#define S(T, R) Q36K_ABI_STRUCT("crate::attn::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::attn::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::attn::" #R, N)
  C(kv4::ATTN_KV4_DECODE_THREADS, kThreads);
  C(kv4::ATTN_KV4_DECODE_SMEM_BYTES, kSmBytes);
  C(kv4::ATTN_KV4_MERGE_THREADS, kMergeThreads);
  C(kv4::MERGE_STAGE, kMergeStage);
  C(kv4::PART_FLOATS, kPartFloats);
  C(kv4::UNIT_INFO_BYTES, kUnitInfoBytes);
  C(kv4::DECODE_KV4_MAX_SMS, kMaxSms);
  C(GROUP, kGroup);
  C(KV4_HEAD_BYTES, kHeadBytes);
  C(SCRATCH_OFFSET, kScratchOffset);
  return 0;
}
