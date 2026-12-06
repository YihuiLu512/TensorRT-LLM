// System-scope flag primitives of the sequence-parallel peer-memory collectives (sp_comm.cu and
// the boundary kernels in elementwise.cu that all-gather as they go).
#pragma once

#include <cstdint>

namespace glm {
namespace k {

__device__ __forceinline__ void sp_st_release_sys(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t sp_ld_acquire_sys(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void sp_red_release_sys_add(uint32_t* p, uint32_t v) {
  asm volatile("red.release.sys.global.add.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

}  // namespace k
}  // namespace glm
