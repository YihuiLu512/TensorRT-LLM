// Bitwise test of the mHC boundary with the fused one-shot all-reduce across tp GPUs of this
// process (tests): fixed pseudo-random inputs per rank, a sequence of boundary calls (partial sums
// and MoE combines, with standalone all-reduces between them sharing the buffer rotation), every
// rank's outputs after every call returned as bytes for comparisons between builds.
#include <cuda_runtime.h>

#include <algorithm>
#include <numeric>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "common.h"
#include "kernels/allreduce.h"
#include "kernels/gemv_pre.h"
#include "kernels/kernels.h"
#include "kernels/moe.h"
#include "kernels/sampling.h"

namespace glm {

namespace {
struct Lcg {
  uint64_t s;
  float next() {  // uniform in [-1, 1)
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((s >> 40) & 0xffffff) / (float)(1 << 23) - 1.f;
  }
};
template <typename T>
T* upload(const std::vector<T>& v) {
  T* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, v.size() * sizeof(T)));
  CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}
std::vector<bf16> rand_bf16(Lcg& g, size_t n, float scale) {
  std::vector<bf16> v(n);
  for (auto& x : v) x = __float2bfloat16(g.next() * scale);
  return v;
}
}  // namespace

std::vector<uint8_t> mhc_ar_test(int tp, int T, int calls, uint64_t seed) {
  constexpr int H = 4096, hc = 4, mixes = (2 + hc) * hc, K1 = 9;
  const size_t max_elems = 64 * 4096;
  const int max_blocks = 64;
  k::ArPeers peers{};
  std::vector<uint32_t*> epochs(tp);
  std::vector<cudaStream_t> streams(tp);
  // inputs shared by every rank (the replicated mHC state), and per-rank partials / expert rows
  Lcg g{seed};
  const auto s0 = rand_bf16(g, (size_t)T * hc * H, 1.f);
  std::vector<float> post0(T * hc), comb0(T * hc * hc);
  for (auto& x : post0) x = 0.5f + 0.5f * g.next();
  for (auto& x : comb0) x = 0.25f + 0.2f * g.next();
  const auto fn = rand_bf16(g, (size_t)mixes * hc * H, 0.01f);
  std::vector<float> base(mixes), scale(3);
  for (auto& x : base) x = 0.1f * g.next();
  for (auto& x : scale) x = 1.f + 0.05f * g.next();
  const auto nw = rand_bf16(g, H, 1.f);
  const int R = T * K1;  // expert rows per rank (upper bound)
  std::vector<std::vector<bf16>> xp(tp), y(tp);
  std::vector<std::vector<int>> pos(tp);
  std::vector<float> w(T * K1);
  for (auto& x : w) x = 0.1f + 0.1f * g.next();
  // (GLM_MHC_TM_TEST=1: MoE tensor parallelism -- every pair on this rank, at shuffled rows -- and, where the boundary
  // takes them (k::mhc_moe_tm_ok, GLM_MHC_MOE_TM), its MoE combines from the same rows token-major (moe_tm): the
  // bytes of a run with GLM_MHC_MOE_TM=0 (pair positions) must be identical)
  static const bool tm_test = getenv("GLM_MHC_TM_TEST") && atoi(getenv("GLM_MHC_TM_TEST"));
  // (GLM_MHC_ET_TEST=m, c1r12pk: every MoE-combine call with k::mhc_set_et(m) -- the early-triggering kEt instances
  // where the boundary takes its kMp / kTm form; the bytes must equal those of m = 0; stderr "ET_USED n of N": the
  // calls that took one)
  static const int et_test = getenv("GLM_MHC_ET_TEST") ? atoi(getenv("GLM_MHC_ET_TEST")) : 0;
  std::vector<int> et_used(tp, 0);
  int stride = 7;
  while (std::gcd(stride, R) != 1) stride += 2;
  std::vector<std::vector<bf16>> ytm(tp);
  for (int r = 0; r < tp; ++r) {
    xp[r] = rand_bf16(g, (size_t)T * H, 0.5f);
    y[r] = rand_bf16(g, (size_t)R * H, 0.5f);
    pos[r].resize(T * K1);
    int next = 0;
    for (int i = 0; i < T * K1; ++i)  // about half of the pairs on this rank, at shuffled rows
      pos[r][i] = g.next() > 0.f ? (int)((next++ * 7) % R) : -1;
    if (tm_test) {
      ytm[r].resize((size_t)R * H);
      for (int i = 0; i < T * K1; ++i) {
        pos[r][i] = (int)(((size_t)i * stride) % R);
        std::copy(y[r].begin() + (size_t)pos[r][i] * H, y[r].begin() + (size_t)(pos[r][i] + 1) * H,
                  ytm[r].begin() + (size_t)i * H);
      }
    }
  }
  const bool tm_on = tm_test && k::mhc_moe_tm_ok(T, H, tp, K1);
  const size_t per_call = (size_t)T * hc * H * 2 + (size_t)T * H * 2 + (size_t)T * H +
                          (size_t)T * (H / 128) * 4 + (size_t)T * hc * 4 + (size_t)T * hc * hc * 4 +
                          (size_t)T * H * 2 * 2;  // streams, x_out, xq, xs, post, comb, AR'd data x 2
  std::vector<uint8_t> out((size_t)tp * calls * per_call);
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
    CUDA_CHECK(cudaMalloc(&peers.flags[r], 4 * tp * max_blocks * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(peers.flags[r], 0, 4 * tp * max_blocks * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&epochs[r], (max_blocks + 8) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(epochs[r], 0, (max_blocks + 8) * sizeof(uint32_t)));
    CUDA_CHECK(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  std::vector<std::thread> ts;
  for (int r = 0; r < tp; ++r)
    ts.emplace_back([&, r] {
      CUDA_CHECK(cudaSetDevice(r));
      cudaStream_t st = streams[r];
      bf16* d_s = upload(s0);
      float* d_post = upload(post0);
      float* d_comb = upload(comb0);
      bf16* d_fn = upload(fn);
      float* d_base = upload(base);
      float* d_scale = upload(scale);
      bf16* d_nw = upload(nw);
      bf16* d_xp = upload(xp[r]);
      bf16* d_y = upload(y[r]);
      bf16* d_ytm = tm_on ? upload(ytm[r]) : nullptr;
      float* d_w = upload(w);
      int* d_pos = upload(pos[r]);
      bf16* d_ar = upload(xp[r]);  // standalone all-reduce data
      bf16* d_moe = upload(xp[r]);  // standalone MoE-combine all-reduce output
      bf16 *d_x = nullptr;
      fp8* d_xq = nullptr;
      float* d_xs = nullptr;
      CUDA_CHECK(cudaMalloc(&d_x, (size_t)T * H * sizeof(bf16)));
      CUDA_CHECK(cudaMalloc(&d_xq, (size_t)T * H));
      CUDA_CHECK(cudaMalloc(&d_xs, (size_t)T * (H / 128) * sizeof(float)));
      std::vector<uint8_t*> dst;
      for (int c = 0; c < calls; ++c) {
        if (c % 3 == 2)  // a standalone all-reduce between boundaries (shared epoch state)
          CHECK(k::custom_allreduce(d_ar, (size_t)T * H, peers, epochs[r], r, tp, max_elems,
                                    max_blocks, st),
                "standalone all-reduce not taken");
        if (c % 4 == 3) {  // a standalone all-reduce of the MoE combine
          k::MoeCombineArgs cm;
          cm.y = d_y;
          cm.w = d_w;
          cm.pair_pos = d_pos;
          cm.K1 = K1;
          cm.hidden = H;
          if (!k::custom_allreduce_moe(d_moe, cm, (size_t)T * H, peers, epochs[r], r, tp,
                                       max_elems, max_blocks, st)) {
            // (two-shot sizes: the combine, then the all-reduce, as the engine)
            k::moe_combine(d_moe, d_y, d_w, d_pos, nullptr, T, K1, H, st);
            CHECK(k::custom_allreduce(d_moe, (size_t)T * H, peers, epochs[r], r, tp, max_elems,
                                      max_blocks, st),
                  "standalone all-reduce not taken");
          }
        }
        k::ArFuse ar;
        ar.peers = peers;
        ar.state = epochs[r] + max_blocks;
        ar.rank = r;
        ar.tp = tp;
        ar.max_elems = max_elems;
        if (c % 2 == 1) {
          ar.cm.y = d_y;
          ar.cm.w = d_w;
          ar.cm.pair_pos = d_pos;
          ar.cm.K1 = K1;
          ar.cm.hidden = H;
        }
        // (GLM_MHC_SK_TEST=1: the deferred Sinkhorn between the calls, the last call not deferring)
        static const bool sk_test = getenv("GLM_MHC_SK_TEST") && atoi(getenv("GLM_MHC_SK_TEST"));
        if (sk_test && k::mhc_sk_ok(T, H)) ar.sk = (c > 0 ? 2 : 0) | (c < calls - 1 ? 1 : 0);
        const bool tm = tm_on && c % 2 == 1 && (ar.sk & 2);  // (the kTm boundary: the same rows token-major)
        if (tm) ar.cm.y = d_ytm;
        if (c % 2 == 1) k::mhc_set_et(et_test);
        k::mhc_fused(d_s, d_xp, d_post, d_comb, d_x, d_xq, d_xs, d_fn, d_base, d_scale, d_nw,
                     nullptr, nullptr, T, H, hc, 1e-6f, 1e-6f, 20, 2.f, 1e-6f, st, &ar, nullptr, nullptr, 0.f, tm);
        if (c % 2 == 1) {
          et_used[r] += k::mhc_et_used() != 0;
          k::mhc_set_et(0);
        }
        uint8_t* o = out.data() + ((size_t)r * calls + c) * per_call;
        auto cp = [&](const void* src, size_t bytes) {
          CUDA_CHECK(cudaMemcpyAsync(o, src, bytes, cudaMemcpyDeviceToHost, st));
          o += bytes;
        };
        cp(d_s, (size_t)T * hc * H * 2);
        cp(d_x, (size_t)T * H * 2);
        cp(d_xq, (size_t)T * H);
        cp(d_xs, (size_t)T * (H / 128) * 4);
        cp(d_post, (size_t)T * hc * 4);
        cp(d_comb, (size_t)T * hc * hc * 4);
        cp(d_ar, (size_t)T * H * 2);
        cp(d_moe, (size_t)T * H * 2);
        CUDA_CHECK(cudaStreamSynchronize(st));
      }
      if (d_ytm) cudaFree(d_ytm);
      for (void* p : {(void*)d_s, (void*)d_post, (void*)d_comb, (void*)d_fn, (void*)d_base,
                      (void*)d_scale, (void*)d_nw, (void*)d_xp, (void*)d_y, (void*)d_w,
                      (void*)d_pos, (void*)d_ar, (void*)d_moe, (void*)d_x, (void*)d_xq,
                      (void*)d_xs})
        cudaFree(p);
    });
  for (auto& t : ts) t.join();
  if (et_test)
    fprintf(stderr, "ET_USED %d of %d\n", std::accumulate(et_used.begin(), et_used.end(), 0),
            tp * (calls / 2));
  for (int r = 0; r < tp; ++r) {
    CUDA_CHECK(cudaSetDevice(r));
    cudaFree(peers.buf[r]);
    cudaFree(peers.flags[r]);
    cudaFree(epochs[r]);
    cudaStreamDestroy(streams[r]);
  }
  return out;
}

// Bitwise test of the MTP layer's producer-pushed exchanges (k::mtp_lamport_norm) across 4 GPUs: a sequence of calls
// alternating (a) the column-parallel input projection (gemv_tma over the rank's quarter of the weight rows, pushed
// into every rank's buffer) + the gathering consumer, against the replicated gemv_tma + add_rmsnorm without a delta,
// and (b) the attention's o_proj (gemv_tma, or gemv_stream with prod = 1, pushing per-rank partial sums) + the summing
// consumer with the residual written, against the same GEMV unpushed + custom_allreduce + add_rmsnorm; a plain
// one-shot all-reduce and a fused mHC boundary between some of them share the buffer rotation. Every rank's residual,
// output and FP8 rows after every call are returned as bytes (compare a fused = 1 run with a fused = 0 run).
std::vector<uint8_t> mtp_ln_test(int T, int calls, uint64_t seed, int fused, int prod) {
  constexpr int tp = 4, H = 4096, hc = 4, Ke = 2048, Ko = 4096, Hc = H / tp;
  const size_t max_elems = 64 * 4096;
  const int max_blocks = 64, sms = 148;
  k::ArPeers peers{};
  std::vector<uint32_t*> epochs(tp);
  std::vector<cudaStream_t> streams(tp);
  Lcg g{seed};
  const auto s0 = rand_bf16(g, (size_t)T * hc * H, 1.f);
  std::vector<float> post0(T * hc), comb0(T * hc * hc);
  for (auto& x : post0) x = 0.5f + 0.5f * g.next();
  for (auto& x : comb0) x = 0.25f + 0.2f * g.next();
  const auto fn = rand_bf16(g, (size_t)(2 + hc) * hc * hc * H, 0.01f);
  std::vector<float> base((2 + hc) * hc), scale(3);
  for (auto& x : base) x = 0.1f * g.next();
  for (auto& x : scale) x = 1.f + 0.05f * g.next();
  const auto nw = rand_bf16(g, H, 1.f);
  const auto we = rand_bf16(g, (size_t)H * Ke, 0.05f);  // the input projection (replicated)
  const auto ae = rand_bf16(g, (size_t)T * Ke, 1.f);
  const auto resid0 = rand_bf16(g, (size_t)T * H, 2.f);
  constexpr int K1 = 9;
  const int R = T * K1;
  std::vector<std::vector<bf16>> wo(tp), ao(tp), xp(tp), y(tp);
  std::vector<std::vector<int>> pos(tp);
  std::vector<float> cw(T * K1);
  for (auto& x : cw) x = 0.1f + 0.1f * g.next();
  for (int r = 0; r < tp; ++r) {
    wo[r] = rand_bf16(g, (size_t)H * Ko, 0.03f);  // the o_proj's rank slices
    ao[r] = rand_bf16(g, (size_t)T * Ko, 1.f);
    xp[r] = rand_bf16(g, (size_t)T * H, 0.5f);
    y[r] = rand_bf16(g, (size_t)R * H, 0.5f);  // the MoE's expert rows (about half the pairs on this rank)
    pos[r].resize(T * K1);
    int next = 0;
    for (int i = 0; i < T * K1; ++i) pos[r][i] = g.next() > 0.f ? (int)((next++ * 7) % R) : -1;
  }
  // the pick (summing calls): B sequences of T / B rows (the last one takes the rest), sampled tokens matching the
  // fed ids for a pseudo-random prefix, forced acceptance on every other call
  const int B = std::max(1, T / 3);
  std::vector<int> row0(B), nrows(B), sampled(T), ids(T), sidx(T), posv(T), slot(T);
  for (int q = 0; q < B; ++q) {
    row0[q] = q * (T / B);
    nrows[q] = q == B - 1 ? T - row0[q] : T / B;
  }
  for (int i = 0; i < T; ++i) {
    sidx[i] = i;
    posv[i] = 1000 + 7 * i;
    slot[i] = i % 5;
    ids[i] = 50 + i;
    sampled[i] = g.next() > -0.3f ? 51 + i : 7;  // (row i's sample equals the next row's fed id, mostly)
  }
  // (the pick's bookkeeping, fused: by the summing consumer; unfused: mtp_accept + mtp_next's position step)
  constexpr int kSel = 512;
  std::vector<int> selv((size_t)T * kSel);
  for (auto& v : selv) v = (int)(g.next() * 100000.f);
  const size_t per_book = (size_t)B * (5 + kSel) * 4;
  const size_t per_pick = (size_t)B * H * 2 * 2 + (size_t)B * H + (size_t)B * (H / 128) * 4 + per_book;
  const size_t per_call = (size_t)T * H * 2 * 2 + (size_t)T * H + (size_t)T * (H / 128) * 4 + per_pick;
  std::vector<uint8_t> out((size_t)tp * calls * per_call);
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
    CUDA_CHECK(cudaMalloc(&peers.flags[r], 4 * tp * max_blocks * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(peers.flags[r], 0, 4 * tp * max_blocks * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&epochs[r], (max_blocks + 8) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(epochs[r], 0, (max_blocks + 8) * sizeof(uint32_t)));
    CUDA_CHECK(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  std::vector<std::thread> ts;
  for (int r = 0; r < tp; ++r)
    ts.emplace_back([&, r] {
      CUDA_CHECK(cudaSetDevice(r));
      cudaStream_t st = streams[r];
      bf16* d_s = upload(s0);
      float* d_post = upload(post0);
      float* d_comb = upload(comb0);
      bf16* d_fn = upload(fn);
      float* d_base = upload(base);
      float* d_scale = upload(scale);
      bf16* d_nw = upload(nw);
      bf16* d_we = upload(we);
      bf16* d_ae = upload(ae);
      bf16* d_wo = upload(wo[r]);
      bf16* d_ao = upload(ao[r]);
      bf16* d_xp = upload(xp[r]);
      bf16* d_resid = upload(resid0);
      bf16* d_y = upload(y[r]);
      int* d_pos = upload(pos[r]);
      float* d_cw = upload(cw);
      int* d_row0 = upload(row0);
      int* d_nrows = upload(nrows);
      int* d_sampled = upload(sampled);
      int* d_ids = upload(ids);
      int* d_sidx = upload(sidx);
      int* d_posv = upload(posv);
      int* d_slot = upload(slot);
      int* d_selv = upload(selv);
      int *d_acc = nullptr, *d_npos = nullptr, *d_nslot = nullptr, *d_seld = nullptr, *d_vis = nullptr;
      int *d_drafts = nullptr, *d_nids = nullptr;
      unsigned long long* d_keys = nullptr;
      CUDA_CHECK(cudaMalloc(&d_acc, B * sizeof(int)));
      CUDA_CHECK(cudaMalloc(&d_npos, 2 * B * sizeof(int)));
      CUDA_CHECK(cudaMalloc(&d_nslot, B * sizeof(int)));
      CUDA_CHECK(cudaMalloc(&d_seld, (size_t)B * kSel * sizeof(int)));
      CUDA_CHECK(cudaMalloc(&d_vis, B * sizeof(int)));
      CUDA_CHECK(cudaMalloc(&d_drafts, 3 * B * sizeof(int)));
      CUDA_CHECK(cudaMalloc(&d_nids, B * sizeof(int)));
      CUDA_CHECK(cudaMalloc(&d_keys, B * sizeof(unsigned long long)));
      CUDA_CHECK(cudaMemset(d_keys, 0, B * sizeof(unsigned long long)));
      bf16 *d_pxp = nullptr, *d_hp = nullptr;
      fp8* d_xqp = nullptr;
      float* d_xsp = nullptr;
      CUDA_CHECK(cudaMalloc(&d_pxp, (size_t)B * H * sizeof(bf16)));
      CUDA_CHECK(cudaMemset(d_pxp, 0, (size_t)B * H * sizeof(bf16)));
      CUDA_CHECK(cudaMalloc(&d_hp, (size_t)B * H * sizeof(bf16)));
      CUDA_CHECK(cudaMemset(d_hp, 0, (size_t)B * H * sizeof(bf16)));
      CUDA_CHECK(cudaMalloc(&d_xqp, (size_t)B * H));
      CUDA_CHECK(cudaMemset(d_xqp, 0, (size_t)B * H));
      CUDA_CHECK(cudaMalloc(&d_xsp, (size_t)B * (H / 128) * sizeof(float)));
      CUDA_CHECK(cudaMemset(d_xsp, 0, (size_t)B * (H / 128) * sizeof(float)));
      bf16 *d_data = nullptr, *d_out = nullptr, *d_x = nullptr;
      fp8* d_xq = nullptr;
      float* d_xs = nullptr;
      CUDA_CHECK(cudaMalloc(&d_data, (size_t)T * H * sizeof(bf16)));
      CUDA_CHECK(cudaMalloc(&d_out, (size_t)T * H * sizeof(bf16)));
      CUDA_CHECK(cudaMemset(d_out, 0, (size_t)T * H * sizeof(bf16)));
      CUDA_CHECK(cudaMalloc(&d_x, (size_t)T * H * sizeof(bf16)));
      CUDA_CHECK(cudaMalloc(&d_xq, (size_t)T * H));
      CUDA_CHECK(cudaMemset(d_xq, 0, (size_t)T * H));
      CUDA_CHECK(cudaMalloc(&d_xs, (size_t)T * (H / 128) * sizeof(float)));
      CUDA_CHECK(cudaMemset(d_xs, 0, (size_t)T * (H / 128) * sizeof(float)));
      auto push_args = [&](k::GemvPreArgs& a, int col0) {
        for (int q = 0; q < tp; ++q) a.push.buf[q] = peers.buf[q] + col0;
        a.push.state = epochs[r] + max_blocks;
        a.push.rank = r;
        a.push.max_elems = max_elems;
      };
      for (int c = 0; c < calls; ++c) {
        // 0 gather, 1 sum, 2 MoE combine (gemv_tma takes <= 8 rows, the pushing gemv_stream <= 16: MoE calls above)
        int kind = c % 3;
        if (T > 8 && kind == 0) kind = 2;
        if (T > 16 && kind == 1) kind = 2;
        const bool gather = kind == 0;
        const bool q8 = c % 4 == 1 && kind != 2;  // (FP8 quantization of the norm's output)
        fp8* xq = q8 ? d_xq : nullptr;
        float* xs = q8 ? d_xs : nullptr;
        k::GemvPreArgs a;
        a.late_trigger = true;
        if (gather) {  // the input projection: rows (output columns) [r Hc, (r + 1) Hc) here, all of them replicated
          a.A = d_ae;
          a.lda = Ke;
          a.ldw = Ke;
          a.ldd = H;
          a.M = T;
          a.K = Ke;
          if (fused) {
            a.W = d_we + (size_t)r * Hc * Ke;
            a.D = d_resid + (size_t)r * Hc;
            a.N = Hc;
            push_args(a, r * Hc);
            // (every other gather call: the deeper ring where it fits)
            if ((c / 3) % 2 == 1)
              k::gemv_tma(a, sms, st, 6);
            else
              k::gemv_tma(a, sms, st);
            k::mtp_lamport_norm(T, H, true, peers, epochs[r], r, tp, max_elems, max_blocks, d_resid, true, d_nw,
                                d_out, xq, xs, 1e-6f, c % 3 == 0, st);
          } else {
            a.W = d_we;
            a.D = d_resid;
            a.N = H;
            k::gemv_tma(a, sms, st);
            k::add_rmsnorm(d_resid, nullptr, nullptr, d_nw, d_out, xq, xs, T, H, 1e-6f, false, st);
          }
        } else if (kind == 2) {  // the MoE combine's all-reduce + the head norm (resid not written)
          k::MoeCombineArgs cm;
          cm.y = d_y;
          cm.w = d_cw;
          cm.pair_pos = d_pos;
          cm.K1 = K1;
          cm.hidden = H;
          if (fused) {
            k::mtp_lamport_combine_norm(T, H, cm, peers, epochs[r], r, tp, max_elems, max_blocks, d_resid, d_nw,
                                        d_out, 1e-6f, c % 2 == 0, st);
          } else {
            CHECK(k::custom_allreduce_moe(d_data, cm, (size_t)T * H, peers, epochs[r], r, tp, max_elems,
                                          max_blocks, st),
                  "standalone MoE all-reduce not taken");
            k::add_rmsnorm(d_resid, d_data, nullptr, d_nw, d_out, nullptr, nullptr, T, H, 1e-6f, false, st);
          }
        } else {  // the o_proj: every rank's partial sums of all columns
          a.A = d_ao;
          a.lda = Ko;
          a.W = d_wo;
          a.ldw = Ko;
          a.D = d_data;
          a.ldd = H;
          a.M = T;
          a.N = H;
          a.K = Ko;
          if (fused) push_args(a, 0);
          if (prod == 1 || T > 8)
            k::gemv_stream(a, sms - 32, st);
          else
            k::gemv_tma(a, 128, st);
          const float fa = (c / 3) % 2 == 0 ? 2.384f : -1.f;
          k::MtpPickArgs pk;
          pk.xp = d_pxp;
          pk.hp = d_hp;
          pk.xqp = xq ? d_xqp : nullptr;
          pk.xsp = xq ? d_xsp : nullptr;
          pk.force_accept = fa;
          pk.row0 = d_row0;
          pk.nrows = d_nrows;
          pk.sampled = d_sampled;
          pk.ids = d_ids;
          pk.sample_idx = d_sidx;
          pk.positions = d_posv;
          pk.token_slot = d_slot;
          pk.B = B;
          CUDA_CHECK(cudaMemsetAsync(d_acc, 0xff, B * sizeof(int), st));
          CUDA_CHECK(cudaMemsetAsync(d_npos, 0xff, 2 * B * sizeof(int), st));
          CUDA_CHECK(cudaMemsetAsync(d_nslot, 0xff, B * sizeof(int), st));
          CUDA_CHECK(cudaMemsetAsync(d_seld, 0xff, (size_t)B * kSel * sizeof(int), st));
          CUDA_CHECK(cudaMemsetAsync(d_vis, 0xff, B * sizeof(int), st));
          if (fused) {
            pk.accepted = d_acc;
            pk.next_pos = d_npos;
            pk.npos = 2;
            pk.next_slot = d_nslot;
            pk.sel_src = d_selv;
            pk.sel_dst = d_seld;
            pk.vis_dst = d_vis;
            pk.sel_n = kSel;
            pk.kpool = 4;
            k::mtp_lamport_norm(T, H, false, peers, epochs[r], r, tp, max_elems, max_blocks, d_resid, true, d_nw,
                                d_out, xq, xs, 1e-6f, c % 3 == 1, st, &pk);
          } else {
            k::mtp_accept(d_acc, d_drafts, 3, d_nids, d_npos, d_nslot, nullptr, d_keys, d_out, d_row0, d_nrows,
                          d_sampled, d_ids, d_sidx, d_posv, d_slot, B, H, st, fa, d_selv, d_seld, d_vis, kSel, 4,
                          nullptr, true);
            CUDA_CHECK(cudaMemcpyAsync(d_npos + B, d_npos, B * sizeof(int), cudaMemcpyDeviceToDevice, st));
            k::mtp_next(d_drafts, 3, 2, d_nids, d_npos + B, nullptr, d_keys, d_out, B, H, st);
            CHECK(k::custom_allreduce(d_data, (size_t)T * H, peers, epochs[r], r, tp, max_elems, max_blocks, st),
                  "standalone all-reduce not taken");
            k::add_rmsnorm(d_resid, d_data, nullptr, d_nw, d_out, xq, xs, T, H, 1e-6f, true, st);
            k::mtp_pick(d_pxp, d_hp, pk.xqp, pk.xsp, nullptr, d_out, d_resid, xq, xs, fa, d_row0, d_nrows, d_sampled,
                        d_ids, d_sidx, d_posv, d_slot, B, H, st);
          }
        }
        if (c % 4 == 3) {  // a plain all-reduce, then a fused boundary (the shared buffer rotation)
          CUDA_CHECK(cudaMemcpyAsync(d_data, xp[r].data(), (size_t)T * H * sizeof(bf16), cudaMemcpyHostToDevice,
                                     st));
          CHECK(k::custom_allreduce(d_data, (size_t)T * H, peers, epochs[r], r, tp, max_elems, max_blocks, st),
                "standalone all-reduce not taken");
          k::ArFuse ar;
          ar.peers = peers;
          ar.state = epochs[r] + max_blocks;
          ar.rank = r;
          ar.tp = tp;
          ar.max_elems = max_elems;
          k::mhc_fused(d_s, d_xp, d_post, d_comb, d_x, nullptr, nullptr, d_fn, d_base, d_scale, d_nw, nullptr,
                       nullptr, T, H, hc, 1e-6f, 1e-6f, 20, 2.f, 1e-6f, st, &ar);
        }
        uint8_t* o = out.data() + ((size_t)r * calls + c) * per_call;
        auto cp = [&](const void* src, size_t bytes) {
          CUDA_CHECK(cudaMemcpyAsync(o, src, bytes, cudaMemcpyDeviceToHost, st));
          o += bytes;
        };
        cp(d_resid, (size_t)T * H * 2);
        cp(d_out, (size_t)T * H * 2);
        cp(d_xq, (size_t)T * H);
        cp(d_xs, (size_t)T * (H / 128) * 4);
        cp(d_pxp, (size_t)B * H * 2);
        cp(d_hp, (size_t)B * H * 2);
        cp(d_xqp, (size_t)B * H);
        cp(d_xsp, (size_t)B * (H / 128) * 4);
        cp(d_acc, (size_t)B * 4);
        cp(d_npos, (size_t)2 * B * 4);
        cp(d_nslot, (size_t)B * 4);
        cp(d_vis, (size_t)B * 4);
        cp(d_seld, (size_t)B * kSel * 4);
        CUDA_CHECK(cudaStreamSynchronize(st));
      }
      for (void* p : {(void*)d_s, (void*)d_post, (void*)d_comb, (void*)d_fn, (void*)d_base, (void*)d_scale,
                      (void*)d_nw, (void*)d_we, (void*)d_ae, (void*)d_wo, (void*)d_ao, (void*)d_xp, (void*)d_resid,
                      (void*)d_data, (void*)d_out, (void*)d_x, (void*)d_xq, (void*)d_xs, (void*)d_y, (void*)d_pos,
                      (void*)d_cw, (void*)d_row0, (void*)d_nrows, (void*)d_sampled, (void*)d_ids, (void*)d_sidx,
                      (void*)d_posv, (void*)d_slot, (void*)d_pxp, (void*)d_hp, (void*)d_xqp, (void*)d_xsp,
                      (void*)d_selv, (void*)d_acc, (void*)d_npos, (void*)d_nslot, (void*)d_seld, (void*)d_vis,
                      (void*)d_drafts, (void*)d_nids, (void*)d_keys})
        cudaFree(p);
    });
  for (auto& t : ts) t.join();
  for (int r = 0; r < tp; ++r) {
    CUDA_CHECK(cudaSetDevice(r));
    cudaFree(peers.buf[r]);
    cudaFree(peers.flags[r]);
    cudaFree(epochs[r]);
    cudaStreamDestroy(streams[r]);
  }
  return out;
}

}  // namespace glm
