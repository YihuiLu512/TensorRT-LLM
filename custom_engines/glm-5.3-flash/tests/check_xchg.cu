// Bitwise checks of the peer-memory collectives on 4 GPUs (one process, one host thread per GPU,
// random rows): the sequence-parallel all-gather as stores (sp_ag_push) and as loads (sp_ag_pull),
// and the attention-DP exchanges x_allgather (relayed and direct segments) and x_reduce (against a
// host fp32 sum in rank order with one rounding). Many back-to-back calls of varying shapes, so the
// epochs and arrival counters advance as in the engine.
// Build (dev container): nvcc -O3 -std=c++20 -arch=sm_100a -Icsrc/kernels -o check_xchg tests/check_xchg.cu \
//   csrc/kernels/dp_xchg.cu csrc/kernels/sp_comm.cu
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "dp_xchg.h"
#include "sp_comm.h"

constexpr int G = 4;
using bf16 = __nv_bfloat16;

static uint16_t f2b(float f) {  // round to nearest even
  uint32_t u;
  memcpy(&u, &f, 4);
  u += 0x7fff + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
static float b2f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

int main() {
  const int H = 4096, Tmax = 4096 + 64, Rmax = G * Tmax;
  std::vector<bf16*> x(G), out(G), part(G);
  std::vector<cudaStream_t> st(G);
  glm::k::SpPeers sp{};
  glm::k::XPeers xp{};
  std::vector<uint32_t*> spstate(G);
  for (int g = 0; g < G; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    for (int d = 0; d < G; ++d)
      if (d != g) CUDA_CHECK(cudaDeviceEnablePeerAccess(d, 0));
    CUDA_CHECK(cudaMalloc(&x[g], (size_t)Rmax * H * 2));
    CUDA_CHECK(cudaMalloc(&out[g], (size_t)Rmax * H * 2));
    CUDA_CHECK(cudaMalloc(&part[g], (size_t)Rmax * H * 2));
    CUDA_CHECK(cudaMalloc(&sp.flags[g], glm::k::kSpFlagWords * 4));
    CUDA_CHECK(cudaMemset(sp.flags[g], 0, glm::k::kSpFlagWords * 4));
    CUDA_CHECK(cudaMalloc(&spstate[g], glm::k::kSpStateWords * 4));
    CUDA_CHECK(cudaMemset(spstate[g], 0, glm::k::kSpStateWords * 4));
    CUDA_CHECK(cudaMalloc(&xp.flags[g], glm::k::kXFlagWords * 4));
    CUDA_CHECK(cudaMemset(xp.flags[g], 0, glm::k::kXFlagWords * 4));
    CUDA_CHECK(cudaStreamCreateWithFlags(&st[g], cudaStreamNonBlocking));
    sp.x[g] = x[g];
    sp.out[g] = out[g];
  }
  std::mt19937 rng(1234);
  auto fill = [&](std::vector<uint16_t>& v) {
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& e : v) e = f2b(nd(rng));
  };
  int bad = 0, checks = 0;
  std::barrier<> hb(G);
  // ---- sequence-parallel all-gather: push, then pull, alternating per process is not allowed
  // (they share the epoch), so: push for every shape, then a fresh state per GPU for the pull
  for (int mode = 0; mode < 2; ++mode) {
    for (int g = 0; g < G; ++g) {
      CUDA_CHECK(cudaSetDevice(g));
      CUDA_CHECK(cudaMemset(sp.flags[g], 0, glm::k::kSpFlagWords * 4));
      CUDA_CHECK(cudaMemset(spstate[g], 0, glm::k::kSpStateWords * 4));
      CUDA_CHECK(cudaDeviceSynchronize());
    }
    for (int T : {4096, 4098, 2048, 4103, 3000, 4096}) {
      const int Tq = (T + G - 1) / G;
      std::vector<uint16_t> ref((size_t)T * H);
      fill(ref);
      std::vector<std::thread> th;
      for (int g = 0; g < G; ++g)
        th.emplace_back([&, g] {
          CUDA_CHECK(cudaSetDevice(g));
          CUDA_CHECK(cudaMemset(x[g], 0xff, (size_t)T * H * 2));
          const int r0 = std::min(T, g * Tq), r1 = std::min(T, r0 + Tq);
          CUDA_CHECK(cudaMemcpy(x[g] + (size_t)r0 * H, ref.data() + (size_t)r0 * H,
                                (size_t)(r1 - r0) * H * 2, cudaMemcpyHostToDevice));
          CUDA_CHECK(cudaDeviceSynchronize());
          hb.arrive_and_wait();
          for (int rep = 0; rep < 3; ++rep) {  // (the same rows again: epochs advance)
            if (mode == 0)
              glm::k::sp_ag_push(sp, G, g, Tq, T, H, spstate[g], st[g]);
            else
              glm::k::sp_ag_pull(sp, G, g, Tq, T, H, spstate[g], st[g]);
          }
          CUDA_CHECK(cudaStreamSynchronize(st[g]));
        });
      for (auto& t : th) t.join();
      for (int g = 0; g < G; ++g) {
        std::vector<uint16_t> got((size_t)T * H);
        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaMemcpy(got.data(), x[g], (size_t)T * H * 2, cudaMemcpyDeviceToHost));
        ++checks;
        if (memcmp(got.data(), ref.data(), got.size() * 2)) {
          ++bad;
          printf("BAD sp_ag_%s T=%d rank %d\n", mode == 0 ? "push" : "pull", T, g);
        }
      }
    }
    printf("sp_ag_%s: done\n", mode == 0 ? "push" : "pull");
  }
  // ---- attention-DP exchanges
  uint32_t ag_ep[G] = {}, rs_ep[G] = {}, rep[G][glm::k::kXMax] = {};
  const std::vector<std::vector<int>> shapes = {{4096, 20, 20, 20}, {20, 4096, 0, 5},  {4096, 4096, 3, 1},
                                                {4096, 4096, 4096, 4096}, {300, 2000, 4100, 17},
                                                {0, 0, 4096, 0},   {255, 256, 1, 4096}, {4096, 20, 20, 20},
                                                {1044, 1044, 1068, 1044}, {1044, 0, 1044, 1044},
                                                {1044, 1044, 1044, 1044}, {4096, 20, 20, 20}};
  for (int iter = 0; iter < 3; ++iter)
    for (const auto& n : shapes) {
      glm::k::XSeg seg;
      seg.dp = G;
      seg.reuse_after_xchg = iter != 1;  // (the next exchange follows: every rank waits on the host)
      int total = 0;
      for (int r = 0; r < G; ++r) {
        seg.n[r] = n[r];
        seg.off[r] = total;
        total += n[r];
      }
      // all-gather: rank r's segment = rows of a reference [total][H]; rows of 2384 bytes too
      for (size_t rb : {(size_t)H * 2, (size_t)2384}) {
        const size_t vr = rb / 2;  // bf16 per row
        std::vector<uint16_t> ref((size_t)total * vr);
        fill(ref);
        std::vector<std::thread> th;
        for (int g = 0; g < G; ++g)
          th.emplace_back([&, g] {
            CUDA_CHECK(cudaSetDevice(g));
            CUDA_CHECK(cudaMemset(out[g], 0xff, (size_t)total * rb));
            CUDA_CHECK(cudaMemcpy(x[g], ref.data() + (size_t)seg.off[g] * vr, (size_t)n[g] * rb,
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaDeviceSynchronize());
            hb.arrive_and_wait();
            void* dst[G];
            for (int r = 0; r < G; ++r) dst[r] = out[r];
            glm::k::x_allgather(xp, g, seg, x[g], dst, rb, ++ag_ep[g], rep[g], st[g]);
            CUDA_CHECK(cudaStreamSynchronize(st[g]));
          });
        for (auto& t : th) t.join();
        for (int g = 0; g < G; ++g) {
          std::vector<uint16_t> got((size_t)total * vr);
          CUDA_CHECK(cudaSetDevice(g));
          CUDA_CHECK(cudaMemcpy(got.data(), out[g], got.size() * 2, cudaMemcpyDeviceToHost));
          ++checks;
          if (memcmp(got.data(), ref.data(), got.size() * 2)) {
            ++bad;
            printf("BAD x_allgather n=[%d %d %d %d] rb=%zu rank %d\n", n[0], n[1], n[2], n[3], rb, g);
          }
        }
      }
      // reduce: every rank's partial [total][H]; owner s's rows to out[s] rows [5 + ...)
      std::vector<std::vector<uint16_t>> p(G, std::vector<uint16_t>((size_t)total * H));
      for (auto& v : p) fill(v);
      const int oo[G] = {5, 5, 5, 5};
      std::vector<std::thread> th;
      for (int g = 0; g < G; ++g)
        th.emplace_back([&, g] {
          CUDA_CHECK(cudaSetDevice(g));
          CUDA_CHECK(cudaMemcpy(part[g], p[g].data(), p[g].size() * 2, cudaMemcpyHostToDevice));
          CUDA_CHECK(cudaMemset(out[g], 0xff, (size_t)(5 + Tmax) * H * 2));
          CUDA_CHECK(cudaDeviceSynchronize());
          hb.arrive_and_wait();
          glm::k::x_reduce(xp, g, seg, part.data(), out.data(), oo, H, ++rs_ep[g], st[g]);
          CUDA_CHECK(cudaStreamSynchronize(st[g]));
        });
      for (auto& t : th) t.join();
      for (int s = 0; s < G; ++s) {
        if (n[s] == 0) continue;
        std::vector<uint16_t> got((size_t)n[s] * H);
        CUDA_CHECK(cudaSetDevice(s));
        CUDA_CHECK(cudaMemcpy(got.data(), out[s] + (size_t)5 * H, got.size() * 2, cudaMemcpyDeviceToHost));
        size_t diff = 0;
        for (size_t i = 0; i < got.size(); ++i) {
          float acc = 0.f;
          for (int r = 0; r < G; ++r) acc += b2f(p[r][(size_t)seg.off[s] * H + i]);
          diff += got[i] != f2b(acc);
        }
        ++checks;
        if (diff) {
          ++bad;
          printf("BAD x_reduce n=[%d %d %d %d] owner %d: %zu of %zu differ\n", n[0], n[1], n[2], n[3], s,
                 diff, got.size());
        }
      }
    }
  printf("%s: %d of %d checks bitwise equal\n", bad ? "FAIL" : "ALL OK", checks - bad, checks);
  return bad ? 1 : 0;
}
