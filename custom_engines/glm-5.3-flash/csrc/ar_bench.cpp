// Standalone timing of the custom all-reduce across tp GPUs of this process (tests / tuning).
#include <cuda_runtime.h>

#include <cstdlib>

#include <thread>
#include <vector>

#include "common.h"
#include "kernels/allreduce.h"

namespace glm {

// Returns the mean time per all-reduce (us) of n bf16 elements on GPUs 0..tp-1.
double allreduce_bench(int tp, size_t n, int iters) {
  const size_t max_elems = std::max<size_t>(n, 8);
  const size_t max_blocks = getenv("GLM_AR_MAX_BLOCKS") ? atoi(getenv("GLM_AR_MAX_BLOCKS")) : 64;
  k::ArPeers peers{};
  std::vector<uint32_t*> epochs(tp);
  std::vector<bf16*> data(tp);
  std::vector<cudaStream_t> streams(tp);
  for (int r = 0; r < tp; ++r) {
    CUDA_CHECK(cudaSetDevice(r));
    for (int p = 0; p < tp; ++p) {
      if (p == r) continue;
      cudaError_t e = cudaDeviceEnablePeerAccess(p, 0);
      if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
      else CUDA_CHECK(e);
    }
    CUDA_CHECK(cudaMalloc(&peers.buf[r], k::allreduce_buf_elems(tp, max_elems) * sizeof(bf16)));
    k::allreduce_lamport_init(peers.buf[r], tp, max_elems, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMalloc(&peers.flags[r], 4 * tp * max_blocks * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(peers.flags[r], 0, 4 * tp * max_blocks * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&epochs[r], (max_blocks + 4) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(epochs[r], 0, (max_blocks + 4) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&data[r], max_elems * sizeof(bf16)));
    CUDA_CHECK(cudaMemset(data[r], 0, max_elems * sizeof(bf16)));
    CUDA_CHECK(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
  }
  std::vector<double> us(tp);
  std::vector<std::thread> ts;
  for (int r = 0; r < tp; ++r)
    ts.emplace_back([&, r] {
      CUDA_CHECK(cudaSetDevice(r));
      auto run = [&] {
        k::custom_allreduce(data[r], n, peers, epochs[r], r, tp, max_elems, max_blocks,
                            streams[r]);
      };
      for (int i = 0; i < 10; ++i) run();
      // capture iters calls in a graph (as in the engine) and time a replay
      cudaGraph_t g;
      cudaGraphExec_t ge;
      CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
      for (int i = 0; i < iters; ++i) run();
      CUDA_CHECK(cudaStreamEndCapture(streams[r], &g));
      CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
      CUDA_CHECK(cudaGraphLaunch(ge, streams[r]));
      CUDA_CHECK(cudaStreamSynchronize(streams[r]));
      cudaEvent_t e0, e1;
      CUDA_CHECK(cudaEventCreate(&e0));
      CUDA_CHECK(cudaEventCreate(&e1));
      CUDA_CHECK(cudaEventRecord(e0, streams[r]));
      CUDA_CHECK(cudaGraphLaunch(ge, streams[r]));
      CUDA_CHECK(cudaEventRecord(e1, streams[r]));
      CUDA_CHECK(cudaEventSynchronize(e1));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
      us[r] = ms * 1e3 / iters;
      cudaGraphExecDestroy(ge);
      cudaGraphDestroy(g);
    });
  for (auto& t : ts) t.join();
  for (int r = 0; r < tp; ++r) {
    CUDA_CHECK(cudaSetDevice(r));
    cudaFree(peers.buf[r]);
    cudaFree(peers.flags[r]);
    cudaFree(epochs[r]);
    cudaFree(data[r]);
    cudaStreamDestroy(streams[r]);
  }
  double m = 0;
  for (double v : us) m = std::max(m, v);
  return m;
}

}  // namespace glm
