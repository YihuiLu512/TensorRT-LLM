// Layout probe for crates/q36k/src/gemm/skinny.rs (see abi_probe.h): skinny_gemm.cu Params and launch constants.
#include "../gemm/skinny_gemm.cu"
#include "abi_probe.h"

int main() {
#define S(T, R) Q36K_ABI_STRUCT("crate::gemm::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::gemm::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::gemm::" #R, N)
  S(Params, skinny::Params);
  F(Params, skinny::Params, y);
  F(Params, skinny::Params, ldy);
  F(Params, skinny::Params, x);
  F(Params, skinny::Params, ldx_bytes);
  F(Params, skinny::Params, w);
  F(Params, skinny::Params, w_row_bytes);
  F(Params, skinny::Params, m);
  F(Params, skinny::Params, splits);
  F(Params, skinny::Params, ks);
  F(Params, skinny::Params, pitch);
  F(Params, skinny::Params, off_x);
  F(Params, skinny::Params, off_t);
  C(BF16_SKINNY_N_ALIGN, kTileN);
  C(skinny::SKINNY_BF16_K_GROUPS, kKGroups);
  C(skinny::SKINNY_BF16_THREADS, kThreads);
  C(skinny::SKINNY_BF16_HDR_BYTES, kHdr);
  return 0;
}
