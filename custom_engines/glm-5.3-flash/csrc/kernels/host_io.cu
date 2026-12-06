#include "host_io.h"

#include "../common.h"

namespace glm {
namespace k {

namespace {

__global__ void __launch_bounds__(256) pack_scatter_kernel(const PackItem* __restrict__ items,
                                                           const unsigned char* __restrict__ src) {
  const PackItem it = items[blockIdx.x];
  const unsigned int* s = reinterpret_cast<const unsigned int*>(src + it.src_off);
  unsigned int* d = reinterpret_cast<unsigned int*>(it.dst);
  constexpr int kPer = kPackItemWords / 256;
  unsigned int v[kPer];
#pragma unroll
  for (int q = 0; q < kPer; ++q) {
    const unsigned int i = threadIdx.x + q * 256;
    if (i < it.nwords) v[q] = s[i];
  }
#pragma unroll
  for (int q = 0; q < kPer; ++q) {
    const unsigned int i = threadIdx.x + q * 256;
    if (i < it.nwords) d[i] = v[q];
  }
  // The step's kernels treat the uploads as complete before the step: some read them before their PDL wait.
  // A PDL launch after this kernel may start once every block has exited, so the stores must be visible by then
  // (a copy engine's upload was complete before any kernel of the step started).
  __threadfence();
}

__global__ void __launch_bounds__(256) publish_kernel(const int* __restrict__ tokens, int S,
                                                      const int* __restrict__ drafts, int nd,
                                                      const int* __restrict__ accepted, int na,
                                                      int* __restrict__ out) {
  for (int i = threadIdx.x; i < S; i += blockDim.x) out[i] = tokens[i];
  for (int i = threadIdx.x; i < nd; i += blockDim.x) out[S + i] = drafts[i];
  for (int i = threadIdx.x; i < na; i += blockDim.x) out[S + nd + i] = accepted[i];
}

// (every load issued before any store: the arrays do not alias, and the kernel sits between two steps)
__global__ void __launch_bounds__(256) step_advance_kernel(const StepAdvance a) {
  const int* __restrict__ tokens = a.tokens;
  const int* __restrict__ drafts = a.drafts;
  const int* __restrict__ accepted = a.accepted;
  int* __restrict__ ids = a.ids;
  int* __restrict__ positions = a.positions;
  int* __restrict__ kda_replay = a.kda_replay;
  SampleParams* __restrict__ sp = a.sp;
  const int tid = threadIdx.x, npub = a.pub ? a.S + a.nd + a.na : 0;
  // the next step's inputs of sequence s = tid (rows s * dt .. s * dt + dt - 1, dt <= 4)
  const bool adv = tid < a.nseq;
  const int row = tid * a.dt;
  int acc = 0, pos = 0, tok[4], dr[3];
  unsigned long long st[4];
  if (adv) {
    if (a.ndraft > 0) acc = accepted[tid];
    pos = positions[row];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (j < a.dt) {
        tok[j] = tokens[row + j];
        st[j] = sp[row + j].step;
      }
#pragma unroll
    for (int j = 0; j < 3; ++j)
      if (j < a.ndraft) dr[j] = drafts[tid * a.ndraft + j];
  }
  // this thread's first published value (the rest, if any, in the loop below)
  int pv = 0;
  if (tid < npub)
    pv = tid < a.S ? tokens[tid] : (tid < a.S + a.nd ? drafts[tid - a.S] : accepted[tid - a.S - a.nd]);
  if (adv) {
    acc = min(max(acc, 0), a.ndraft);
    int last = tok[0];
#pragma unroll
    for (int j = 1; j < 4; ++j)
      if (j == acc) last = tok[j];
    ids[row] = last;
#pragma unroll
    for (int j = 0; j < 3; ++j)
      if (j < a.ndraft) ids[row + 1 + j] = dr[j];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (j < a.dt) {
        positions[row + j] = pos + 1 + acc + j;
        sp[row + j].step = st[j] + (unsigned long long)(1 + acc);
      }
    kda_replay[tid] = acc;
  }
  for (int i = tid; i < a.nbt; i += blockDim.x)
    a.block_tables[(size_t)a.bt[i].x * a.max_blocks + a.bt[i].y] = a.bt[i].z;
  // (no fence: what follows in the stream is a CUDA-graph launch, which starts after this kernel completed)
  if (tid < npub) a.pub[tid] = pv;
  for (int i = tid + blockDim.x; i < npub; i += blockDim.x)
    a.pub[i] = i < a.S ? tokens[i] : (i < a.S + a.nd ? drafts[i - a.S] : accepted[i - a.S - a.nd]);
}

}  // namespace

void step_advance(const StepAdvance& a, cudaStream_t s) {
  CHECK(a.nseq == 0 || (a.nseq <= 256 && a.dt >= 1 && a.dt <= 4 && a.ndraft == a.dt - 1),
        "step_advance: at most 256 sequences of 1 + <= 3 drafts");
  step_advance_kernel<<<1, 256, 0, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

void pack_scatter(const PackItem* items, int n, const unsigned char* src, cudaStream_t s) {
  if (n <= 0) return;
  pack_scatter_kernel<<<n, 256, 0, s>>>(items, src);
  CUDA_CHECK(cudaGetLastError());
}

void publish_outputs(const int* tokens, int S, const int* drafts, int nd, const int* accepted, int na,
                     int* out, cudaStream_t s) {
  publish_kernel<<<1, 256, 0, s>>>(tokens, S, drafts, nd, accepted, na, out);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace k
}  // namespace glm
