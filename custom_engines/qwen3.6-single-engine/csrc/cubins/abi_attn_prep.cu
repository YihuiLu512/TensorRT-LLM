// Layout probe for crates/q36k/src/attn/prep.rs (see abi_probe.h): the attn_prep.cu launch constants and the area
// constants its kernels name.
#include "../attn/attn_prep.cu"
#include "abi_probe.h"

int main() {
#define S(T, R) Q36K_ABI_STRUCT("crate::attn::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::attn::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::attn::" #R, N)
  C(prep::ATTN_PREP_THREADS, kWarps * 32);
  C(prep::STAGE_SLOT_BYTES, kStageSlotBytes);
  C(prep::ATTN_IMAGE_K8V4_THREADS, kImgThreads);
  C(QKV_DIM, kQkvDim);
  C(PAGE_TOKENS, kPageSize);
  return 0;
}
