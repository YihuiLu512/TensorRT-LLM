// Bitwise checks of the attention-DP Lamport exchanges (dp_gather_lamport / dp_combine_rs_lamport)
// on 4 GPUs (one process, one host thread per GPU, random rows): the v1 and v2 kernels run as two
// independent exchanges on the same inputs; their gathered rows must match each other and the
// sources, and their combined rows a host reference (each rank's FMA chain over the experts in slot
// order, rounded to bf16, then the ranks' partials summed in rank order with one rounding; in the
// second pass over the shapes plus rows of `add` with another rounding). Many back-to-back calls of
// varying shapes, so the epochs and per-block state advance as in the engine. The quantizing gather
// (dp_gather_lamport_nvfp4, from BF16 rows) runs as a third exchange against nvfp4_quant + the v2
// gather as a fourth, bitwise.
// Build (dev container): nvcc -O3 -std=c++20 -arch=sm_100a -Icsrc/kernels -o check_dp_lamport \
//   tests/check_dp_lamport.cu csrc/kernels/dp_comm.cu csrc/kernels/nvfp4.cu
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <barrier>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "dp_comm.h"
#include "nvfp4.h"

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

struct Exchange {  // one rank's buffers of one exchange instance
  uint8_t* gather;
  bf16* rs;
  uint32_t* state;  // [gather | combine]
};

int main() {
  const int H = 4096, K1 = 9, P = 4096;  // P: expert-output rows (pairs) per rank
  const float kGs = 0.0123f;              // global scale of the quantized rows
  const int Rmax = G * glm::k::kDpLamportTokens;
  const glm::k::DpRowFmt f = glm::k::dp_fmt_nvfp4(H);
  const size_t rb_max = glm::k::dp_row_bytes(f, K1);
  const size_t sf_src = glm::k::nvfp4_sf_bytes(glm::k::kDpLamportTokens, H);
  const size_t sf_g = glm::k::nvfp4_sf_bytes(Rmax, H);
  constexpr int NX = 4;  // v1, v2, quantizing gather, nvfp4_quant + v2 gather
  Exchange ex[NX][G];
  glm::k::DpPeers peers[NX];
  std::vector<cudaStream_t> st(G);
  // per rank inputs / outputs
  std::vector<uint8_t*> xq(G), xs(G);
  std::vector<int*> ids(G), pp(G);
  std::vector<float*> w(G), wg(G);
  std::vector<bf16*> y(G), add(G);
  uint8_t* xq_g[NX][G];
  uint8_t* xs_g[NX][G];
  int* ids_g[NX][G];
  float* w_g[NX][G];
  bf16* out[2][G];
  std::vector<bf16*> xb(G);  // BF16 rows of the quantizing gather
  std::vector<uint8_t*> xq4(G), xs4(G);  // and their nvfp4_quant
  for (int g = 0; g < G; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    for (int d = 0; d < G; ++d)
      if (d != g) CUDA_CHECK(cudaDeviceEnablePeerAccess(d, 0));
    CUDA_CHECK(cudaStreamCreateWithFlags(&st[g], cudaStreamNonBlocking));
    for (int v = 0; v < NX; ++v) {
      CUDA_CHECK(cudaMalloc(&ex[v][g].gather, glm::k::dp_gather_buf_bytes(rb_max)));
      CUDA_CHECK(cudaMalloc(&ex[v][g].rs, glm::k::dp_rs_buf_elems(H) * 2));
      CUDA_CHECK(cudaMalloc(&ex[v][g].state, 2 * glm::k::kDpStateWords * 4));
      CUDA_CHECK(cudaMemset(ex[v][g].state, 0, 2 * glm::k::kDpStateWords * 4));
      glm::k::dp_lamport_init(ex[v][g].gather, ex[v][g].rs, H, rb_max, st[g]);
      peers[v].gather[g] = ex[v][g].gather;
      peers[v].rs[g] = ex[v][g].rs;
      peers[v].row_bytes_max = rb_max;
      CUDA_CHECK(cudaMalloc(&xq_g[v][g], (size_t)Rmax * f.qb));
      CUDA_CHECK(cudaMalloc(&xs_g[v][g], sf_g));
      CUDA_CHECK(cudaMalloc(&ids_g[v][g], (size_t)Rmax * K1 * 4));
      CUDA_CHECK(cudaMalloc(&w_g[v][g], (size_t)Rmax * K1 * 4));
      if (v < 2) CUDA_CHECK(cudaMalloc(&out[v][g], (size_t)glm::k::kDpLamportTokens * H * 2));
    }
    CUDA_CHECK(cudaMalloc(&xb[g], (size_t)glm::k::kDpLamportTokens * H * 2));
    CUDA_CHECK(cudaMalloc(&xq4[g], (size_t)glm::k::kDpLamportTokens * f.qb));
    CUDA_CHECK(cudaMalloc(&xs4[g], sf_src));
    CUDA_CHECK(cudaMalloc(&xq[g], (size_t)glm::k::kDpLamportTokens * f.qb));
    CUDA_CHECK(cudaMalloc(&xs[g], sf_src));
    CUDA_CHECK(cudaMalloc(&ids[g], (size_t)glm::k::kDpLamportTokens * K1 * 4));
    CUDA_CHECK(cudaMalloc(&w[g], (size_t)glm::k::kDpLamportTokens * K1 * 4));
    CUDA_CHECK(cudaMalloc(&y[g], (size_t)P * H * 2));
    CUDA_CHECK(cudaMalloc(&add[g], (size_t)glm::k::kDpLamportTokens * H * 2));
    CUDA_CHECK(cudaMalloc(&pp[g], (size_t)Rmax * K1 * 4));
    CUDA_CHECK(cudaMalloc(&wg[g], (size_t)Rmax * K1 * 4));
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  std::mt19937 rng(4321);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> ud(0.f, 1.f);
  // expert outputs: fixed per rank
  std::vector<std::vector<uint16_t>> yh(G, std::vector<uint16_t>((size_t)P * H));
  std::vector<std::vector<uint16_t>> ah(G, std::vector<uint16_t>((size_t)glm::k::kDpLamportTokens * H));
  for (int g = 0; g < G; ++g) {
    for (auto& e : yh[g]) e = f2b(nd(rng));
    for (auto& e : ah[g]) e = f2b(nd(rng));
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaMemcpy(y[g], yh[g].data(), yh[g].size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(add[g], ah[g].data(), ah[g].size() * 2, cudaMemcpyHostToDevice));
  }
  const std::vector<std::vector<int>> shapes = {
      {5, 5, 4, 4},   {20, 20, 16, 16}, {0, 0, 0, 1},   {1024, 3, 0, 7},   {32, 32, 32, 32},
      {1, 1, 1, 1},   {64, 0, 64, 0},   {18, 18, 18, 18}, {300, 1024, 1024, 2}, {4, 4, 4, 4},
      {0, 0, 0, 0},   {17, 33, 9, 1}};
  int bad = 0, checks = 0;
  std::barrier<> hb(G);
  for (int iter = 0; iter < 3; ++iter)
    for (const auto& n : shapes) {
      const bool with_add = iter == 1;
      glm::k::DpCounts c;
      c.dp = G;
      for (int r = 0; r < G; ++r) c.n[r] = n[r];
      const int total = c.total();
      // gather inputs per rank (random bytes / scales, ids in [-1, 288), weights >= 0)
      std::vector<std::vector<uint8_t>> xqh(G), xsh(G);
      std::vector<std::vector<uint16_t>> xbh(G);
      std::vector<std::vector<int>> idh(G);
      std::vector<std::vector<float>> wh(G);
      for (int g = 0; g < G; ++g) {
        xqh[g].resize((size_t)n[g] * f.qb);
        for (auto& e : xqh[g]) e = (uint8_t)(rng() & 0xff);
        if (n[g] > 0) memset(xqh[g].data(), 0x80, 16);  // a sentinel word (sent as 0)
        xbh[g].resize((size_t)n[g] * H);
        for (auto& e : xbh[g]) e = f2b(nd(rng) * (rng() % 8 == 0 ? 0.f : 3.f));
        for (int j = 0; j < n[g]; ++j)  // a zero block, a -0 block, +0 / -0 pairs (a sentinel word)
          for (int k = 0; k < 48; ++k)
            xbh[g][(size_t)j * H + k] = k < 16 ? 0 : k < 32 ? 0x8000 : (k & 1) ? 0x8000 : 0;
        xsh[g].resize(sf_src);
        for (auto& e : xsh[g]) e = (uint8_t)(rng() & 0x7f);
        idh[g].resize((size_t)n[g] * K1);
        for (auto& e : idh[g]) e = (int)(rng() % 289) - 1;
        wh[g].resize((size_t)n[g] * K1);
        for (auto& e : wh[g]) e = ud(rng);
      }
      // combine inputs per rank: pair positions of the gathered rows (~1/4 on this rank)
      std::vector<std::vector<int>> pph(G, std::vector<int>((size_t)total * K1));
      std::vector<std::vector<float>> wgh(G, std::vector<float>((size_t)total * K1));
      for (int g = 0; g < G; ++g) {
        for (auto& e : pph[g]) e = (rng() % 4 == 0) ? (int)(rng() % P) : -1;
        for (auto& e : wgh[g]) e = ud(rng);
      }
      std::vector<std::thread> th;
      for (int g = 0; g < G; ++g)
        th.emplace_back([&, g] {
          CUDA_CHECK(cudaSetDevice(g));
          if (n[g] > 0) {
            CUDA_CHECK(cudaMemcpy(xb[g], xbh[g].data(), xbh[g].size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(xq[g], xqh[g].data(), xqh[g].size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ids[g], idh[g].data(), idh[g].size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(w[g], wh[g].data(), wh[g].size() * 4, cudaMemcpyHostToDevice));
          }
          CUDA_CHECK(cudaMemcpy(xs[g], xsh[g].data(), sf_src, cudaMemcpyHostToDevice));
          if (total > 0) {
            CUDA_CHECK(cudaMemcpy(pp[g], pph[g].data(), pph[g].size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(wg[g], wgh[g].data(), wgh[g].size() * 4, cudaMemcpyHostToDevice));
          }
          for (int v = 0; v < NX; ++v) {
            if (v < 2) CUDA_CHECK(cudaMemset(out[v][g], 0xff, (size_t)glm::k::kDpLamportTokens * H * 2));
            CUDA_CHECK(cudaMemset(xs_g[v][g], 0, sf_g));
          }
          CUDA_CHECK(cudaDeviceSynchronize());
          hb.arrive_and_wait();
          for (int v = 0; v < 2; ++v) {
            glm::k::dp_gather_lamport_v(v + 1, xq_g[v][g], xs_g[v][g], ids_g[v][g], w_g[v][g],
                                        xq[g], xs[g], ids[g], w[g], f, K1, c, peers[v], ex[v][g].state,
                                        g, st[g]);
            glm::k::dp_combine_rs_lamport_v(v + 1, out[v][g], y[g], wg[g], pp[g], K1, H, c, peers[v],
                                            ex[v][g].state + glm::k::kDpStateWords, g, st[g],
                                            with_add ? add[g] : nullptr);
          }
          glm::k::dp_gather_lamport_nvfp4(xq_g[2][g], xs_g[2][g], ids_g[2][g], w_g[2][g], xb[g], H,
                                          kGs, ids[g], w[g], H, K1, c, peers[2], ex[2][g].state, g,
                                          st[g]);
          glm::k::nvfp4_quant(xq4[g], xs4[g], xb[g], H, n[g], H, kGs, /*swz=*/true, st[g]);
          glm::k::dp_gather_lamport_v(2, xq_g[3][g], xs_g[3][g], ids_g[3][g], w_g[3][g], xq4[g],
                                      xs4[g], ids[g], w[g], f, K1, c, peers[3], ex[3][g].state, g,
                                      st[g]);
          CUDA_CHECK(cudaStreamSynchronize(st[g]));
          CUDA_CHECK(cudaGetLastError());
        });
      for (auto& t : th) t.join();
      // host reference of the combine: partial of rank r for gathered row i, then the owner's sum
      std::vector<uint16_t> part((size_t)G * total * H);
      for (int r = 0; r < G; ++r)
        for (int i = 0; i < total; ++i)
          for (int h = 0; h < H; ++h) {
            float acc = 0.f;
            for (int s = 0; s < K1; ++s) {
              const int p = pph[r][(size_t)i * K1 + s];
              if (p < 0) continue;
              acc = std::fmaf(wgh[r][(size_t)i * K1 + s], b2f(yh[r][(size_t)p * H + h]), acc);
            }
            uint16_t b = f2b(acc);
            if (b == 0x8000) b = 0;
            part[((size_t)r * total + i) * H + h] = b;
          }
      for (int g = 0; g < G; ++g) {
        CUDA_CHECK(cudaSetDevice(g));
        const int off = c.offset(g);
        std::vector<uint16_t> ref((size_t)n[g] * H);
        for (int j = 0; j < n[g]; ++j)
          for (int h = 0; h < H; ++h) {
            float acc = 0.f;
            for (int r = 0; r < G; ++r) acc += b2f(part[((size_t)r * total + off + j) * H + h]);
            if (with_add) acc = b2f(f2b(acc)) + b2f(ah[g][(size_t)j * H + h]);
            ref[(size_t)j * H + h] = f2b(acc);
          }
        std::vector<uint16_t> got((size_t)n[g] * H);
        for (int v = 0; v < 2; ++v) {
          CUDA_CHECK(cudaMemcpy(got.data(), out[v][g], got.size() * 2, cudaMemcpyDeviceToHost));
          ++checks;
          if (memcmp(got.data(), ref.data(), got.size() * 2)) {
            size_t k = 0;
            while (got[k] == ref[k]) ++k;
            ++bad;
            printf("BAD combine%s v%d iter %d shape {%d,%d,%d,%d} rank %d: first diff row %zu col %zu"
                   " got %04x ref %04x\n", with_add ? "+add" : "", v + 1, iter, n[0], n[1], n[2], n[3], g, k / H, k % H,
                   got[k], ref[k]);
          }
        }
        // gather: v1 == v2, xq rows / ids / weights == the sources (sentinel words sent as 0)
        std::vector<uint8_t> q1((size_t)total * f.qb), q2(q1.size()), s1(sf_g), s2(sf_g);
        std::vector<int> i1((size_t)total * K1), i2(i1.size());
        std::vector<float> w1((size_t)total * K1), w2(w1.size());
        CUDA_CHECK(cudaMemcpy(q1.data(), xq_g[0][g], q1.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(q2.data(), xq_g[1][g], q2.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s1.data(), xs_g[0][g], sf_g, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s2.data(), xs_g[1][g], sf_g, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(i1.data(), ids_g[0][g], i1.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(i2.data(), ids_g[1][g], i2.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(w1.data(), w_g[0][g], w1.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(w2.data(), w_g[1][g], w2.size() * 4, cudaMemcpyDeviceToHost));
        ++checks;
        bool ok = q1 == q2 && s1 == s2 && i1 == i2 && !memcmp(w1.data(), w2.data(), w1.size() * 4);
        for (int q = 0, i0 = 0; q < G && ok; i0 += n[q], ++q) {
          std::vector<uint8_t> src = xqh[q];
          for (size_t k = 0; k + 4 <= src.size(); k += 4) {
            uint32_t word;
            memcpy(&word, &src[k], 4);
            if (word == 0x80808080u) memset(&src[k], 0, 4);
          }
          ok = !memcmp(q2.data() + (size_t)i0 * f.qb, src.data(), src.size()) &&
               !memcmp(i2.data() + (size_t)i0 * K1, idh[q].data(), idh[q].size() * 4) &&
               !memcmp(w2.data() + (size_t)i0 * K1, wh[q].data(), wh[q].size() * 4);
          for (int j = 0; j < n[q] && ok; ++j)  // scale words: the CUTLASS layout on both sides
            for (int kb = 0; kb < H / 16; ++kb)
              if (s2[glm::k::nvfp4_sf_off(i0 + j, kb, H)] != xsh[q][glm::k::nvfp4_sf_off(j, kb, H)])
                ok = false;
        }
        {  // the quantizing gather against nvfp4_quant + the v2 gather
          std::vector<uint8_t> q3(q1.size()), q4(q1.size()), s3(sf_g), s4(sf_g);
          std::vector<int> i3(i1.size());
          std::vector<float> w3(w1.size());
          CUDA_CHECK(cudaMemcpy(q3.data(), xq_g[2][g], q3.size(), cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(q4.data(), xq_g[3][g], q4.size(), cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(s3.data(), xs_g[2][g], sf_g, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(s4.data(), xs_g[3][g], sf_g, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(i3.data(), ids_g[2][g], i3.size() * 4, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(w3.data(), w_g[2][g], w3.size() * 4, cudaMemcpyDeviceToHost));
          ++checks;
          if (q3 != q4 || s3 != s4 || i3 != i2 || memcmp(w3.data(), w2.data(), w3.size() * 4)) {
            ++bad;
            printf("BAD quantizing gather iter %d shape {%d,%d,%d,%d} rank %d (q %d s %d)\n", iter,
                   n[0], n[1], n[2], n[3], g, (int)(q3 != q4), (int)(s3 != s4));
          }
        }
        if (!ok) {
          ++bad;
          printf("BAD gather iter %d shape {%d,%d,%d,%d} rank %d\n", iter, n[0], n[1], n[2], n[3], g);
        }
      }
    }
  printf("dp Lamport exchanges: %d checks, %d bad\n", checks, bad);
  return bad ? 1 : 0;
}
