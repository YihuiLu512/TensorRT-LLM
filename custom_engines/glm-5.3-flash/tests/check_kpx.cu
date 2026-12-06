// Bitwise check of the sharded KDA in_proj's exchanges (kda_shard.h) on 4 GPUs (one process, one host
// thread per GPU, random rows): per call every rank all-gathers its BF16 layer-input rows
// (dp_gather_lamport with BF16 rows, as kda_shard_in) and pushes its head-slice rows of all ranks'
// rows to their owners (kpx_exchange); the gathered rows must equal the sources (words of four
// 0x80 bytes, the gather's sentinel, arrive as 0) and every owner's projection rows the full-layout
// assembly of every rank's slice columns (q | k | v | beta from each rank's slice, f_a | g_a from
// the owner's; bf16 -0.0 arrives as +0.0). Many back-to-back calls of varying shapes advance the
// epochs and per-block state as in the engine.
// Build (dev container): nvcc -O3 -std=c++20 -gencode arch=compute_100a,code=sm_100a -Icsrc/kernels -o check_kpx \
//   tests/check_kpx.cu csrc/kernels/kda_shard.cu csrc/kernels/dp_comm.cu csrc/kernels/nvfp4.cu
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "dp_comm.h"
#include "kda_shard.h"

constexpr int G = 4;
using bf16 = __nv_bfloat16;

int main() {
  const int H = 4096, NH = 64, D = 128, HS = NH / G;
  glm::k::KpxGeom geo;
  geo.heads = NH;
  geo.head_dim = D;
  geo.hs = HS;
  geo.n_in = 3 * NH * D + NH + 2 * D;
  geo.nin = 3 * HS * D + HS + 2 * D;
  const int R = glm::k::kKpxRows, Mmax = G * R;
  const glm::k::DpRowFmt f = glm::k::dp_fmt_bf16(H);
  const size_t rb = glm::k::dp_row_bytes(f, 0);
  std::vector<cudaStream_t> st(G);
  std::vector<uint8_t*> gat(G);
  std::vector<bf16*> rs(G), recv(G), slice(G), proj(G), x(G), xg(G);
  std::vector<uint32_t*> gstate(G), kstate(G);
  glm::k::DpPeers dpeers{};
  glm::k::KpxPeers kpeers{};
  for (int g = 0; g < G; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    for (int d = 0; d < G; ++d)
      if (d != g) CUDA_CHECK(cudaDeviceEnablePeerAccess(d, 0));
    CUDA_CHECK(cudaStreamCreateWithFlags(&st[g], cudaStreamNonBlocking));
    CUDA_CHECK(cudaMalloc(&gat[g], glm::k::dp_gather_buf_bytes(rb)));
    CUDA_CHECK(cudaMalloc(&rs[g], glm::k::dp_rs_buf_elems(H) * 2));
    CUDA_CHECK(cudaMalloc(&gstate[g], 2 * glm::k::kDpStateWords * 4));
    CUDA_CHECK(cudaMemset(gstate[g], 0, 2 * glm::k::kDpStateWords * 4));
    glm::k::dp_lamport_init(gat[g], rs[g], H, rb, st[g]);
    dpeers.gather[g] = gat[g];
    dpeers.rs[g] = rs[g];
    CUDA_CHECK(cudaMalloc(&recv[g], glm::k::kpx_recv_elems(geo.n_in) * 2));
    glm::k::kpx_init(recv[g], geo.n_in, st[g]);
    kpeers.recv[g] = recv[g];
    CUDA_CHECK(cudaMalloc(&kstate[g], glm::k::kDpStateWords * 4));
    CUDA_CHECK(cudaMemset(kstate[g], 0, glm::k::kDpStateWords * 4));
    CUDA_CHECK(cudaMalloc(&slice[g], (size_t)Mmax * geo.nin * 2));
    CUDA_CHECK(cudaMalloc(&proj[g], (size_t)R * geo.n_in * 2));
    CUDA_CHECK(cudaMalloc(&x[g], (size_t)R * H * 2));
    CUDA_CHECK(cudaMalloc(&xg[g], (size_t)Mmax * H * 2));
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  dpeers.row_bytes_max = rb;
  std::mt19937 rng(1234);
  const std::vector<std::vector<int>> shapes = {
      {8, 8, 8, 8},     {4, 4, 4, 4},   {32, 32, 32, 32}, {16, 16, 16, 16}, {1, 1, 1, 1},
      {12, 12, 12, 12}, {3, 9, 1, 32},  {8, 8, 8, 8},     {20, 20, 20, 20}, {32, 1, 1, 1},
      {4, 4, 4, 4},     {28, 28, 28, 28}};
  int bad = 0, checks = 0;
  std::barrier<> hb(G);
  for (int iter = 0; iter < 4; ++iter)
    for (const auto& n : shapes) {
      glm::k::DpCounts c;
      c.dp = G;
      for (int r = 0; r < G; ++r) c.n[r] = n[r];
      const int total = c.total();
      // per rank: layer-input rows and slice rows of every gathered row (random bf16 incl. +-0,
      // -0.0 lanes and 0x80808080 words)
      std::vector<std::vector<uint16_t>> xh(G), sh(G);
      for (int g = 0; g < G; ++g) {
        xh[g].resize((size_t)n[g] * H);
        for (auto& e : xh[g]) e = (uint16_t)(rng() & 0xffff);
        for (int j = 0; j < n[g]; ++j) {
          xh[g][(size_t)j * H + 2] = 0x8080;
          xh[g][(size_t)j * H + 3] = 0x8080;  // a sentinel word of the gather
          xh[g][(size_t)j * H + 5] = 0x8000;
        }
        sh[g].resize((size_t)total * geo.nin);
        for (auto& e : sh[g]) e = (uint16_t)(rng() & 0xffff);
        for (int i = 0; i < total; ++i) sh[g][(size_t)i * geo.nin + 7] = 0x8000;
      }
      std::vector<std::vector<uint16_t>> xgo(G, std::vector<uint16_t>((size_t)total * H));
      std::vector<std::vector<uint16_t>> po(G);
      std::vector<std::thread> th;
      for (int g = 0; g < G; ++g)
        th.emplace_back([&, g] {
          CUDA_CHECK(cudaSetDevice(g));
          if (n[g] > 0)
            CUDA_CHECK(cudaMemcpy(x[g], xh[g].data(), xh[g].size() * 2, cudaMemcpyHostToDevice));
          CUDA_CHECK(cudaMemcpy(slice[g], sh[g].data(), sh[g].size() * 2, cudaMemcpyHostToDevice));
          CUDA_CHECK(cudaMemset(proj[g], 0xff, (size_t)R * geo.n_in * 2));
          CUDA_CHECK(cudaMemset(xg[g], 0xff, (size_t)Mmax * H * 2));
          CUDA_CHECK(cudaDeviceSynchronize());
          hb.arrive_and_wait();
          glm::k::dp_gather_lamport(xg[g], nullptr, nullptr, nullptr, x[g], nullptr, nullptr,
                                    nullptr, f, 0, c, dpeers, gstate[g], g, st[g]);
          glm::k::kpx_exchange(proj[g], slice[g], geo, c, kpeers, kstate[g], g, st[g]);
          CUDA_CHECK(cudaStreamSynchronize(st[g]));
          CUDA_CHECK(cudaGetLastError());
          CUDA_CHECK(cudaMemcpy(xgo[g].data(), xg[g], xgo[g].size() * 2, cudaMemcpyDeviceToHost));
          po[g].resize((size_t)n[g] * geo.n_in);
          if (n[g] > 0)
            CUDA_CHECK(cudaMemcpy(po[g].data(), proj[g], po[g].size() * 2, cudaMemcpyDeviceToHost));
        });
      for (auto& t : th) t.join();
      // gathered rows: rank q's row j at c.offset(q) + j, words 0x80808080 as 0
      for (int g = 0; g < G; ++g)
        for (int q = 0; q < G; ++q)
          for (int j = 0; j < n[q]; ++j) {
            const uint16_t* src = xh[q].data() + (size_t)j * H;
            const uint16_t* dst = xgo[g].data() + (size_t)(c.offset(q) + j) * H;
            for (int k = 0; k < H; k += 2) {
              uint16_t a = src[k], b = src[k + 1];
              if (a == 0x8080 && b == 0x8080) a = b = 0;
              ++checks;
              if (dst[k] != a || dst[k + 1] != b) {
                if (bad < 10)
                  printf("gather: rank %d row %d of %d col %d: %04x %04x vs %04x %04x\n", g, j, q, k,
                         dst[k], dst[k + 1], a, b);
                ++bad;
              }
            }
          }
      // projection rows of every owner
      const int HDF = NH * D, HDS = HS * D;
      for (int o = 0; o < G; ++o)
        for (int j = 0; j < n[o]; ++j) {
          const int i = c.offset(o) + j;
          std::vector<uint16_t> want(geo.n_in);
          for (int r = 0; r < G; ++r) {
            const uint16_t* s = sh[r].data() + (size_t)i * geo.nin;
            for (int part = 0; part < 3; ++part)
              for (int e = 0; e < HDS; ++e) want[part * HDF + r * HDS + e] = s[part * HDS + e];
            for (int e = 0; e < HS; ++e) want[3 * HDF + r * HS + e] = s[3 * HDS + e];
            if (r == o)
              for (int e = 0; e < 2 * D; ++e) want[3 * HDF + NH + e] = s[3 * HDS + HS + e];
          }
          for (auto& e : want)
            if (e == 0x8000) e = 0;
          const uint16_t* got = po[o].data() + (size_t)j * geo.n_in;
          for (int k = 0; k < geo.n_in; ++k) {
            ++checks;
            if (got[k] != want[k]) {
              if (bad < 20)
                printf("proj: owner %d row %d col %d: %04x vs %04x (shape %d %d %d %d)\n", o, j, k,
                       got[k], want[k], n[0], n[1], n[2], n[3]);
              ++bad;
            }
          }
        }
    }
  printf("%s: %d mismatches in %d checks\n", bad ? "KPX_FAIL" : "KPX_OK", bad, checks);
  return bad ? 1 : 0;
}
