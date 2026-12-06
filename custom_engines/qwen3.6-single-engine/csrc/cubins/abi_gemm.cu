// Layout probe for crates/q36k/src/gemm/mxfp8.rs and mxfp8/combine.rs (see abi_probe.h): the kernel parameter structs
// of mxfp8_quant.cu, MoeCombineSrc (mxfp8.h), CbSmem (the ring combine kernel's dynamic shared memory) and the launch
// constants.
#include "../gemm/mxfp8_quant.cu"
#include "abi_probe.h"

int main() {
  using namespace q36k::mxfp8;
#define S(T, R) Q36K_ABI_STRUCT("crate::gemm::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::gemm::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::gemm::" #R, N)
  S(MoeCombineSrc, mxfp8::combine::MoeCombineSrc);
  F(MoeCombineSrc, mxfp8::combine::MoeCombineSrc, fc2);
  F(MoeCombineSrc, mxfp8::combine::MoeCombineSrc, exp2perm);
  F(MoeCombineSrc, mxfp8::combine::MoeCombineSrc, expw);
  F(MoeCombineSrc, mxfp8::combine::MoeCombineSrc, top_k);
  F(MoeCombineSrc, mxfp8::combine::MoeCombineSrc, shared);
  F(MoeCombineSrc, mxfp8::combine::MoeCombineSrc, x);
  F(MoeCombineSrc, mxfp8::combine::MoeCombineSrc, w_gate);
  S(Params, mxfp8::Params);
  F(Params, mxfp8::Params, x);
  F(Params, mxfp8::Params, ldx);
  F(Params, mxfp8::Params, x_batch);
  F(Params, mxfp8::Params, q);
  F(Params, mxfp8::Params, sf);
  F(Params, mxfp8::Params, sf_batch);
  F(Params, mxfp8::Params, rows);
  F(Params, mxfp8::Params, row_begin);
  F(Params, mxfp8::Params, num_rows);
  F(Params, mxfp8::Params, k);
  F(Params, mxfp8::Params, batches);
  F(Params, mxfp8::Params, pad_rows);
  S(ActParams, mxfp8::ActParams);
  F(ActParams, mxfp8::ActParams, q);
  F(ActParams, mxfp8::ActParams, sf);
  F(ActParams, mxfp8::ActParams, m);
  F(ActParams, mxfp8::ActParams, k);
  F(ActParams, mxfp8::ActParams, pad_rows);
  S(SrcBf16, mxfp8::SrcBf16);
  F(SrcBf16, mxfp8::SrcBf16, x);
  F(SrcBf16, mxfp8::SrcBf16, ld);
  S(SrcSiluMul, mxfp8::SrcSiluMul);
  F(SrcSiluMul, mxfp8::SrcSiluMul, x);
  F(SrcSiluMul, mxfp8::SrcSiluMul, ld);
  F(SrcSiluMul, mxfp8::SrcSiluMul, k);
  S(SrcAttnGate, mxfp8::SrcAttnGate);
  F(SrcAttnGate, mxfp8::SrcAttnGate, x);
  F(SrcAttnGate, mxfp8::SrcAttnGate, gate);
  F(SrcAttnGate, mxfp8::SrcAttnGate, ld);
  F(SrcAttnGate, mxfp8::SrcAttnGate, ld_gate);
  F(SrcAttnGate, mxfp8::SrcAttnGate, hd);
  S(NormParams, mxfp8::NormParams);
  F(NormParams, mxfp8::NormParams, q);
  F(NormParams, mxfp8::NormParams, sf);
  F(NormParams, mxfp8::NormParams, y);
  F(NormParams, mxfp8::NormParams, residual);
  F(NormParams, mxfp8::NormParams, x);
  F(NormParams, mxfp8::NormParams, w);
  F(NormParams, mxfp8::NormParams, eps);
  F(NormParams, mxfp8::NormParams, m);
  F(NormParams, mxfp8::NormParams, k);
  F(NormParams, mxfp8::NormParams, pad_rows);
  S(CombineParams, mxfp8::combine::CombineParams);
  F(CombineParams, mxfp8::combine::CombineParams, q);
  F(CombineParams, mxfp8::combine::CombineParams, sf);
  F(CombineParams, mxfp8::combine::CombineParams, y);
  F(CombineParams, mxfp8::combine::CombineParams, residual);
  F(CombineParams, mxfp8::combine::CombineParams, src);
  F(CombineParams, mxfp8::combine::CombineParams, w);
  F(CombineParams, mxfp8::combine::CombineParams, eps);
  F(CombineParams, mxfp8::combine::CombineParams, m);
  F(CombineParams, mxfp8::combine::CombineParams, k);
  F(CombineParams, mxfp8::combine::CombineParams, pad_rows);
  S(CbSmem, mxfp8::combine::CbSmem);
  F(CbSmem, mxfp8::combine::CbSmem, d);
  F(CbSmem, mxfp8::combine::CbSmem, pi);
  F(CbSmem, mxfp8::combine::CbSmem, wt);
  F(CbSmem, mxfp8::combine::CbSmem, red);
  C(mxfp8::ADD_RMSNORM_QUANT_RING_CTAS, kNormRingCtas);
  C(mxfp8::combine::CB_TOP_K, kCbTopK);
  C(mxfp8::combine::CB_STAGES, kCbStages);
  C(mxfp8::combine::CB_CTAS, kCbCtas);
  C(crate::HIDDEN, kCbK);
  C(mxfp8::combine::MOE_COMBINE_NORM_RING_THREADS, kCbThreads);
  C(mxfp8::combine::CB_MAX_ROWS, kCbMaxRows);
  C(mxfp8::combine::CB_MAX_STRIDE, kCbMaxStride);
  C(mxfp8::combine::CB_GATE_ROWS, kCbGateRows);
  return 0;
}
