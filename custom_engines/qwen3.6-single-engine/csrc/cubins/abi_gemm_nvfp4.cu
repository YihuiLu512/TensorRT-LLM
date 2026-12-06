// Layout probe for crates/q36k/src/gemm/nvfp4.rs (see abi_probe.h): nvfp4_head.cu Params and launch constants.
#include "../gemm/nvfp4_head.cu"
#include "abi_probe.h"

int main() {
#define S(T, R) Q36K_ABI_STRUCT("crate::gemm::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::gemm::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::gemm::" #R, N)
  S(Params, nvfp4::Params);
  F(Params, nvfp4::Params, y);
  F(Params, nvfp4::Params, ldy);
  F(Params, nvfp4::Params, x);
  F(Params, nvfp4::Params, ldx);
  F(Params, nvfp4::Params, wq);
  F(Params, nvfp4::Params, wsf);
  F(Params, nvfp4::Params, rs);
  F(Params, nvfp4::Params, m);
  F(Params, nvfp4::Params, nrb);
  F(Params, nvfp4::Params, kc);
  F(Params, nvfp4::Params, stages);
  C(NVFP4_HEAD_CHUNK_K, kChunkK);
  C(nvfp4::NVFP4_HEAD_CHUNK_BYTES, kChunkBytes);
  C(nvfp4::NVFP4_HEAD_CHUNK_SF_BYTES, kChunkSfBytes);
  C(nvfp4::NVFP4_HEAD_WARPS, kWarps);
  C(nvfp4::NVFP4_HEAD_THREADS, kThreads);
  return 0;
}
