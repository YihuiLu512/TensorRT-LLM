#pragma once
// Programmatic dependent launch (PDL) device helpers for q36k kernels (crates/q36k sets the launch attribute while
// q36k::pdl_enabled()).
//
// Contract of every q36k kernel launched with PDL:
//  - It writes nothing to global memory before pdl_wait(). Before pdl_wait() it reads only (each kernel documents
//    what it reads early):
//    a. weights, constants, step metadata uploaded before the step and per-slot state written by an earlier step;
//    b. data written in this step "two launches back": by a kernel that is not an immediate predecessor of this
//       launch (no graph edge / stream-order edge into this kernel comes from it) but an ancestor of one, at every
//       call site, and that no immediate predecessor writes. Such reads use L2 loads (ld.global.cg, __ldcg) or TMA,
//       never the L1 / non-coherent paths: the SM's L1 may still hold the line from an earlier kernel.
//  - Every CTA calls pdl_wait() before its first access to anything an immediate predecessor may write, and before it
//    exits (also CTAs with nothing to do): the predecessor's completion and memory flush are guaranteed only after
//    it, and this grid's completion must imply its predecessor's (a dependent waits only for this grid).
//  - pdl_trigger() comes after pdl_wait() in every CTA, so a dependent launched early still waits (in its own
//    pdl_wait) for this grid, which itself waited for its predecessor: completion stays transitive, and a
//    dependent's pre-wait part never overlaps a grid older than its immediate predecessor.
// Why (b) holds: kernel X starts only once every immediate predecessor P triggered (or completed). P triggers after
// its own wait, which returned only after all of P's predecessors had completed and flushed; a P launched without
// the attribute (full edge, also memcpy / event nodes) started only after they completed. So when X starts, every
// ancestor of X except its immediate predecessors has completed. This needs every kernel with a programmatic
// in-edge to wait in every CTA before triggering or exiting: true of the q36k kernels by this contract and checked
// in the SASS of the library kernels in the decode graphs (CuTe DSL GEMMs, trtllm-gen GEMM / MoE / FMHA cubins,
// tools/pdl: audit.sh, check_riders.py RIDERS). A kernel that only reads data written in this
// step and triggers before its wait (e.g. trtllm finalizeKernelSmallBatch) must not precede a kernel relying on (b).
// Named exceptions to "writes nothing before pdl_wait()" (each with the precondition its call sites must keep):
//  - DL chunk claim (attn_dl_kernel, RubiKV MX instantiations: attn::decode_dl_rk): before its wait the producer
//    claims its first chunk by an atomicAdd on the attention workspace's DL counters, and trace builds write the
//    CTA's trace slots. Those counters are touched only by attn_dl launches, and the last CTA of each launch resets
//    them. Precondition: no attn_dl launch (decode_dl / _rk / _e8 / _lb) on the same workspace is an immediate
//    predecessor of a decode_dl_rk launch; otherwise its claims and reset may still be in flight. Then the previous
//    attn_dl launch is an older ancestor, completed and flushed when this one starts (the argument for (b)). Serving
//    keeps it (one decode attention per layer, prep_rk before it); timing loops put a waiting kernel between launches.
// Without the launch attribute (PDL off) both instructions are no-ops (and every edge is a full one).

namespace q36k {

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// The common case: nothing to prefetch, so wait and let the next kernel launch at once.
__device__ __forceinline__ void pdl_wait_trigger() {
  pdl_wait();
  pdl_trigger();
}

}  // namespace q36k
