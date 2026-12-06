// Layout probe for crates/q36k/src/gemm/mxskinny.rs (see abi_probe.h): mxfp8_skinny.cu Params and launch constants.
#include "../gemm/mxfp8_skinny.cu"
#include "abi_probe.h"

int main() {
  using namespace q36k::mxskinny;
#define S(T, R) Q36K_ABI_STRUCT("crate::gemm::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::gemm::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::gemm::" #R, N)
  S(Params, mxskinny::Params);
  F(Params, mxskinny::Params, y);
  F(Params, mxskinny::Params, xq);
  F(Params, mxskinny::Params, xsf);
  F(Params, mxskinny::Params, wq);
  F(Params, mxskinny::Params, wsf);
  F(Params, mxskinny::Params, m);
  F(Params, mxskinny::Params, n);
  F(Params, mxskinny::Params, k);
  F(Params, mxskinny::Params, ks);
  F(Params, mxskinny::Params, nring);
  F(Params, mxskinny::Params, prefill);
  F(Params, mxskinny::Params, off_sw);
  F(Params, mxskinny::Params, off_xh);
  F(Params, mxskinny::Params, off_sxm);
  F(Params, mxskinny::Params, off_red);
  F(Params, mxskinny::Params, off_bar);
  C(mxskinny::SKINNY_MXFP8_WARPS, kWarps);
  C(mxskinny::SKINNY_MXFP8_THREADS, kThreads);
  C(mxskinny::SKINNY_MXFP8_ROWS, kRows);
  C(mxskinny::SKINNY_MXFP8_STAGE_K, kStageK);
  C(mxskinny::SKINNY_MXFP8_STAGE_BYTES, kStageBytes);
  C(mxskinny::SKINNY_MXFP8_PAIRS, kPairs);
  return 0;
}
