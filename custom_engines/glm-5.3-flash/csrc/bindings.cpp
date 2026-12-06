// Python bindings: the serving engine plus raw-pointer kernel hooks for unit tests.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "engine.h"
#include "gemm.h"
#include "kernels/allreduce.h"
#include "kernels/bf16_small.h"
#include "kernels/fmla.h"
#include "kernels/fp8_gemv_pre.h"
#include "kernels/gemv_pre.h"
#include "kernels/fp8_gemm.h"
#include "kernels/fp8_small.h"
#include "kernels/kda.h"
#include "kernels/kernels.h"
#include "kernels/mla.h"
#include "kernels/moe.h"
#include "kernels/moe_fp4.h"
#include "kernels/moe_fp4_prefill.h"
#include "kernels/moe_fused.h"
#include "kernels/nvfp4.h"
#include "kernels/sampling.h"

namespace py = pybind11;
using namespace glm;

using ptr = uintptr_t;
template <typename T>
static T* P(ptr p) {
  return reinterpret_cast<T*>(p);
}
static cudaStream_t S(ptr p) { return reinterpret_cast<cudaStream_t>(p); }

void bind_engine(py::module_& m);
namespace glm {
double allreduce_bench(int tp, size_t n, int iters);
std::vector<uint8_t> mhc_ar_test(int tp, int T, int calls, uint64_t seed);
std::vector<uint8_t> mtp_ln_test(int T, int calls, uint64_t seed, int fused, int prod);
}

PYBIND11_MODULE(_glm5, m) {
  m.doc() = "GLM-5.3-Flash C++/CUDA inference engine";
  auto o = m.def_submodule("ops", "raw kernel launchers for tests");
  o.def("embed_streams", [](ptr s, ptr e, ptr ids, int T, int hidden, int hc, ptr st) {
    k::embed_streams(P<bf16>(s), P<bf16>(e), P<int>(ids), T, hidden, hc, S(st));
  });
  o.def("rmsnorm", [](ptr out, int ldo, ptr x, int ldi, ptr w, int rows, int D, float eps,
                      ptr st) {
    k::rmsnorm(P<bf16>(out), ldo, P<bf16>(x), ldi, P<bf16>(w), rows, D, eps, S(st));
  });
  o.def("hc_head_norm", [](ptr out, ptr s, ptr w, int T, int hidden, int hc, float eps, ptr st) {
    k::hc_head_norm(P<bf16>(out), P<bf16>(s), P<bf16>(w), T, hidden, hc, eps, S(st));
  });
  o.def("quant_fp8_1x128", [](ptr q, ptr s, ptr x, int ld, int M, int K, bool mn, ptr st) {
    k::quant_fp8_1x128(P<fp8>(q), P<float>(s), P<bf16>(x), ld, M, K, mn, S(st));
  });
  o.def("swiglu_quant_fp8", [](ptr q, ptr s, ptr gu, int M, int I, float lim, bool mn, ptr st) {
    k::swiglu_quant_fp8(P<fp8>(q), P<float>(s), P<bf16>(gu), M, I, lim, mn, S(st));
  });
  o.def(
      "swiglu_bf16",
      [](ptr out, ptr gu, int M, int I, float lim, ptr st, bool gu64) {
        k::swiglu_bf16(P<bf16>(out), P<bf16>(gu), M, I, lim, S(st), nullptr, gu64);
      },
      py::arg("out"), py::arg("gu"), py::arg("M"), py::arg("I"), py::arg("lim"), py::arg("st"),
      py::arg("gu64") = false);
  o.def("mhc_pre_apply", [](ptr post, ptr comb, ptr x, ptr s, ptr mixes, ptr base, ptr scale,
                            ptr nw, int T, int hidden, int hc, float rms_eps, float hc_eps,
                            int iters, float post_mult, float norm_eps, ptr st, ptr xq, ptr xs,
                            ptr rs) {
    k::mhc_pre_apply(P<float>(post), P<float>(comb), P<bf16>(x), P<fp8>(xq), P<float>(xs),
                     P<bf16>(s), P<float>(mixes),
                     P<float>(base), P<float>(scale), P<bf16>(nw), T, hidden, hc, rms_eps,
                     hc_eps, iters, post_mult, norm_eps, S(st), P<float>(rs));
  }, py::arg("post"), py::arg("comb"), py::arg("x"), py::arg("s"), py::arg("mixes"),
     py::arg("base"), py::arg("scale"), py::arg("nw"), py::arg("T"), py::arg("hidden"),
     py::arg("hc"), py::arg("rms_eps"), py::arg("hc_eps"), py::arg("iters"),
     py::arg("post_mult"), py::arg("norm_eps"), py::arg("st"), py::arg("xq") = 0,
     py::arg("xs") = 0, py::arg("rs") = 0);
  o.def("mhc_fused", [](ptr s, ptr x_prev, ptr post, ptr comb, ptr x_out, ptr fn, ptr base,
                        ptr scale, ptr nw, ptr partial, ptr counter, int T, int hidden, int hc,
                        float rms_eps, float hc_eps, int iters, float post_mult, float norm_eps,
                        ptr st, ptr xq, ptr xs, ptr x4, ptr x4s, float q4_gs) {
    return k::mhc_fused(P<bf16>(s), P<bf16>(x_prev), P<float>(post), P<float>(comb),
                        P<bf16>(x_out), P<fp8>(xq), P<float>(xs), P<bf16>(fn), P<float>(base),
                        P<float>(scale), P<bf16>(nw), P<float>(partial), P<int>(counter), T,
                        hidden, hc, rms_eps, hc_eps, iters, post_mult, norm_eps, S(st), nullptr,
                        P<uint8_t>(x4), P<uint8_t>(x4s), q4_gs);
  }, py::arg("s"), py::arg("x_prev"), py::arg("post"), py::arg("comb"), py::arg("x_out"),
     py::arg("fn"), py::arg("base"), py::arg("scale"), py::arg("nw"), py::arg("partial"),
     py::arg("counter"), py::arg("T"), py::arg("hidden"), py::arg("hc"), py::arg("rms_eps"),
     py::arg("hc_eps"), py::arg("iters"), py::arg("post_mult"), py::arg("norm_eps"),
     py::arg("st"), py::arg("xq") = 0, py::arg("xs") = 0, py::arg("x4") = 0, py::arg("x4s") = 0,
     py::arg("q4_gs") = 0.f);
  o.def("mhc_stamps_read", [](ptr host, int max_rows) {
    return k::mhc_stamps_read(reinterpret_cast<unsigned*>(host), max_rows);
  });
  o.def("mhc_post", [](ptr s, ptr x, ptr post, ptr comb, int T, int hidden, int hc, ptr st) {
    k::mhc_post(P<bf16>(s), P<bf16>(x), P<float>(post), P<float>(comb), T, hidden, hc, S(st));
  });
  o.def("fp8_gemm", [](ptr A, ptr sa, ptr B, ptr sb, ptr D, int ldd, int M, int N, int K,
                       ptr ws, size_t ws_bytes, ptr st) {
    k::fp8_gemm(P<fp8>(A), P<float>(sa), P<fp8>(B), P<float>(sb), P<bf16>(D), ldd, M, N, K,
                P<void>(ws), ws_bytes, S(st));
  });
  // the full sampler (k::sample, no logprobs) over [shards][B][shard_vocab] fp32 logits; per-row temperature / top-p /
  // seed / step (top_k 0, min_p 0)
  o.def("sample", [](ptr tokens, ptr logits, int shards, int shard_vocab, int B, std::vector<float> temps,
                     std::vector<float> top_ps, std::vector<uint64_t> seeds, std::vector<uint64_t> steps, ptr st) {
    CHECK((int)temps.size() == B && top_ps.size() == temps.size() && seeds.size() == temps.size() &&
              steps.size() == temps.size(), "sample: one params row per row");
    std::vector<k::SampleParams> hp(B);
    for (int i = 0; i < B; ++i) {
      hp[i] = k::SampleParams{};
      hp[i].temperature = temps[i];
      hp[i].top_p = top_ps[i];
      hp[i].seed = seeds[i];
      hp[i].step = steps[i];
      hp[i].num_logprobs = -1;
    }
    k::SampleParams* dp = nullptr;
    CUDA_CHECK(cudaMalloc(&dp, B * sizeof(k::SampleParams)));
    CUDA_CHECK(cudaMemcpy(dp, hp.data(), B * sizeof(k::SampleParams), cudaMemcpyHostToDevice));
    k::sample(P<int>(tokens), nullptr, nullptr, P<float>(logits), shards, shard_vocab, B, dp, S(st), false);
    CUDA_CHECK(cudaStreamSynchronize(S(st)));
    CUDA_CHECK(cudaFree(dp));
  });
  // vocab-parallel argmax keys; temps non-empty: per-row plain temperature sampling params
  // (top_p 1, no top_k / min_p) with seeds / steps (the struct array is uploaded here)
  o.def("argmax_keys", [](ptr keys, ptr logits, int rows, int shard_vocab, int vocab_offset,
                          ptr st, std::vector<float> temps, std::vector<uint64_t> seeds,
                          std::vector<uint64_t> steps) {
    k::SampleParams* dp = nullptr;
    if (!temps.empty()) {
      CHECK((int)temps.size() == rows && seeds.size() == temps.size() &&
                steps.size() == temps.size(), "argmax_keys: one params row per row");
      std::vector<k::SampleParams> hp(rows);
      for (int i = 0; i < rows; ++i) {
        hp[i] = k::SampleParams{};
        hp[i].temperature = temps[i];
        hp[i].top_p = 1.f;
        hp[i].seed = seeds[i];
        hp[i].step = steps[i];
        hp[i].num_logprobs = -1;
      }
      CUDA_CHECK(cudaMalloc(&dp, rows * sizeof(k::SampleParams)));
      CUDA_CHECK(cudaMemcpy(dp, hp.data(), rows * sizeof(k::SampleParams), cudaMemcpyHostToDevice));
    }
    k::argmax_keys(P<unsigned long long>(keys), P<float>(logits), rows, shard_vocab, vocab_offset,
                   S(st), dp);
    if (dp) {
      CUDA_CHECK(cudaStreamSynchronize(S(st)));
      CUDA_CHECK(cudaFree(dp));
    }
  }, py::arg("keys"), py::arg("logits"), py::arg("rows"), py::arg("shard_vocab"),
     py::arg("vocab_offset"), py::arg("st"), py::arg("temps") = std::vector<float>{},
     py::arg("seeds") = std::vector<uint64_t>{}, py::arg("steps") = std::vector<uint64_t>{});
  o.def("moe_route", [](ptr ids, ptr w, ptr logits, ptr bias, int T, int E, int top_k,
                        float scale, ptr st, int shared_id, ptr tok_slot, int skip_slot) {
    k::moe_route(P<int>(ids), P<float>(w), P<float>(logits), P<float>(bias), T, E, top_k, scale,
                 S(st), shared_id, P<int>(tok_slot), skip_slot);
  }, py::arg("ids"), py::arg("w"), py::arg("logits"), py::arg("bias"), py::arg("T"), py::arg("E"),
     py::arg("top_k"), py::arg("scale"), py::arg("st"), py::arg("shared_id") = -1,
     py::arg("tok_slot") = 0, py::arg("skip_slot") = -1);
  o.def("moe_router_logits", [](ptr logits, ptr x, ptr W, int T, int E, int H, ptr st) {
    return k::moe_router_logits(P<float>(logits), P<bf16>(x), P<bf16>(W), T, E, H, S(st));
  });
  o.def("moe_router_mma_ks", [](ptr ks, ptr x, ptr W, ptr bias, int T, int E, int H, ptr st, int xb) {
    return k::moe_router_mma_ks(P<unsigned long long>(ks), P<bf16>(x), P<bf16>(W), P<float>(bias), T, E, H, S(st), xb);
  }, py::arg("ks"), py::arg("x"), py::arg("W"), py::arg("bias"), py::arg("T"), py::arg("E"), py::arg("H"), py::arg("st"),
        py::arg("xb") = -1);
  o.def("moe_router_mma_ks_rf", [](ptr ks, ptr xr, ptr W, ptr bias, int T, int E, int H, ptr st, int mode) {
    return k::moe_router_mma_ks_rf(P<unsigned long long>(ks), P<bf16>(xr), P<bf16>(W), P<float>(bias), T, E, H, S(st),
                                   mode);
  }, py::arg("ks"), py::arg("xr"), py::arg("W"), py::arg("bias"), py::arg("T"), py::arg("E"), py::arg("H"), py::arg("st"),
        py::arg("mode") = 1);
  o.def("moe_router_rf_init", [](ptr xr, size_t n, ptr st) { k::moe_router_rf_init(P<bf16>(xr), n, S(st)); });
  o.def("moe_fp4_route_ks_ok", [](int T, int H, int Il, int sh_inter, bool bf16) {
    return k::moe_fp4_route_ks_ok(T, H, Il, sh_inter, bf16);
  });
  o.def("moe_router_mma", [](ptr logits, ptr x, ptr W, int T, int E, int H, ptr st, int xb) {
    return k::moe_router_mma(P<float>(logits), P<bf16>(x), P<bf16>(W), T, E, H, S(st), xb);
  }, py::arg("logits"), py::arg("x"), py::arg("W"), py::arg("T"), py::arg("E"), py::arg("H"), py::arg("st"),
        py::arg("xb") = -1);
  o.def("moe_route_warp", [](ptr ids, ptr w, ptr logits, ptr bias, int T, int E, int top_k,
                             float scale, ptr st, int shared_id, ptr tok_slot, int skip_slot) {
    k::moe_route_warp(P<int>(ids), P<float>(w), P<float>(logits), P<float>(bias), T, E, top_k,
                      scale, S(st), shared_id, P<int>(tok_slot), skip_slot);
  }, py::arg("ids"), py::arg("w"), py::arg("logits"), py::arg("bias"), py::arg("T"), py::arg("E"),
     py::arg("top_k"), py::arg("scale"), py::arg("st"), py::arg("shared_id") = -1,
     py::arg("tok_slot") = 0, py::arg("skip_slot") = -1);
  o.def("moe_permute", [](ptr xp, ptr sp, ptr pos, ptr counts, ptr offsets, ptr x, ptr sx,
                          ptr ids, int T, int top_k, int E, int K, ptr st, ptr active,
                          ptr num_active, int ep, int ep_rank) {
    // E groups: E - 1 routed experts (split over ep ranks) + the shared expert (id E - 1)
    k::MoeGroupMap map{E - 1, ep_rank * ((E - 1) / ep), (E - 1) / ep, ep, ep_rank};
    k::moe_permute(P<fp8>(xp), P<float>(sp), P<int>(pos), P<int>(counts), P<int>(offsets),
                   P<fp8>(x), P<float>(sx), P<int>(ids), T, top_k, map, K, S(st),
                   P<int>(active), P<int>(num_active));
  }, py::arg("xp"), py::arg("sp"), py::arg("pos"), py::arg("counts"), py::arg("offsets"),
     py::arg("x"), py::arg("sx"), py::arg("ids"), py::arg("T"), py::arg("top_k"), py::arg("E"),
     py::arg("K"), py::arg("st"), py::arg("active") = 0, py::arg("num_active") = 0,
     py::arg("ep") = 1, py::arg("ep_rank") = 0);
  o.def("fp8_small_gemm", [](ptr A, ptr sa, ptr W, ptr sw, ptr D, int ldd, ptr offsets,
                             ptr active, ptr num_active, int M, int N, int K, int splits, ptr ws,
                             ptr counters, int groups_y, int max_rows, ptr st, ptr a_rows,
                             int deep) {
    k::SmallGemmArgs a;
    a.a_rows = P<int>(a_rows);
    a.deep = deep != 0;
    a.A = P<fp8>(A); a.sa = P<float>(sa); a.W = P<fp8>(W); a.sw = P<float>(sw);
    a.D = P<bf16>(D); a.ldd = ldd; a.offsets = P<int>(offsets); a.active = P<int>(active);
    a.num_active = P<int>(num_active); a.M = M; a.N = N; a.K = K; a.splits = splits;
    a.ws = P<float>(ws); a.counters = P<int>(counters);
    k::fp8_small_gemm(a, groups_y, max_rows, S(st));
  }, py::arg("A"), py::arg("sa"), py::arg("W"), py::arg("sw"), py::arg("D"), py::arg("ldd"),
     py::arg("offsets"), py::arg("active"), py::arg("num_active"), py::arg("M"), py::arg("N"),
     py::arg("K"), py::arg("splits"), py::arg("ws"), py::arg("counters"), py::arg("groups_y"),
     py::arg("max_rows"), py::arg("st"), py::arg("a_rows") = 0, py::arg("deep") = 0);
  o.def("moe_fused_small", [](ptr active, ptr num_active, ptr offsets, ptr a_rows, ptr xq, ptr xs,
                              ptr w13, ptr s13, ptr w2, ptr s2, ptr hq, ptr hs, ptr y, ptr ctr,
                              int H, int Il, float limit, int mt_rows, int ctas, ptr st, int G) {
    k::MoeFusedArgs a;
    a.active = P<int>(active); a.num_active = P<int>(num_active); a.offsets = P<int>(offsets);
    a.a_rows = P<int>(a_rows); a.xq = P<fp8>(xq); a.xs = P<float>(xs); a.w13 = P<fp8>(w13);
    a.s13 = P<float>(s13); a.w2 = P<fp8>(w2); a.s2 = P<float>(s2); a.hq = P<fp8>(hq);
    a.hs = P<float>(hs); a.y = P<bf16>(y); a.ctr = P<int>(ctr); a.H = H; a.Il = Il;
    a.limit = limit;
    a.G = G;
    k::moe_fused_small(a, mt_rows, ctas, S(st));
  }, py::arg("active"), py::arg("num_active"), py::arg("offsets"), py::arg("a_rows"), py::arg("xq"),
     py::arg("xs"), py::arg("w13"), py::arg("s13"), py::arg("w2"), py::arg("s2"), py::arg("hq"),
     py::arg("hs"), py::arg("y"), py::arg("ctr"), py::arg("H"), py::arg("Il"), py::arg("limit"),
     py::arg("mt_rows"), py::arg("ctas"), py::arg("st"), py::arg("G") = 0);
  o.def("moe_dispatch_small", [](ptr pos, ptr rsrc, ptr off, ptr act, ptr na, ptr ids, int T,
                                 int K1, int G, ptr st, int mt_rows, int ep, int ep_rank,
                                 int shared_dyn, ptr logits, ptr bias, float scale, ptr ids_out,
                                 ptr w_out, int shared_mode, int shared_rows) {
    // G groups: G - 1 routed experts (split over ep ranks) + the shared expert (id G - 1)
    k::MoeGroupMap map{G - 1, ep_rank * ((G - 1) / ep), (G - 1) / ep, ep, ep_rank};
    map.shared_dyn = shared_dyn;
    map.shared_mode = shared_mode;
    map.shared_rows = shared_rows;
    k::MoeRouteArgs ra{P<float>(logits), P<float>(bias), K1 - 1, scale, P<int>(ids_out),
                       P<float>(w_out)};
    k::moe_dispatch_small(P<int>(pos), P<int>(rsrc), P<int>(off), P<int>(act), P<int>(na),
                          P<int>(ids), T, K1, map, mt_rows, S(st), logits ? &ra : nullptr);
  }, py::arg("pos"), py::arg("rsrc"), py::arg("off"), py::arg("act"), py::arg("na"),
     py::arg("ids"), py::arg("T"), py::arg("K1"), py::arg("G"), py::arg("st"),
     py::arg("mt_rows") = 1 << 20, py::arg("ep") = 1, py::arg("ep_rank") = 0,
     py::arg("shared_dyn") = 0, py::arg("logits") = 0, py::arg("bias") = 0,
     py::arg("scale") = 1.f, py::arg("ids_out") = 0, py::arg("w_out") = 0,
     py::arg("shared_mode") = 0, py::arg("shared_rows") = 0);
  o.def("moe_combine", [](ptr out, ptr y, ptr w, ptr pos, ptr shared, int T, int top_k,
                          int hidden, ptr st) {
    k::moe_combine(P<bf16>(out), P<bf16>(y), P<float>(w), P<int>(pos), P<bf16>(shared), T,
                   top_k, hidden, S(st));
  });
  o.def("moe_gemm_umma", [](ptr A, int64_t a_rows, ptr sa, ptr W, ptr sw, ptr D, ptr offsets,
                            int G, int N, int K, ptr st) {
    return k::moe_gemm_umma(P<fp8>(A), a_rows, P<float>(sa), P<fp8>(W), P<float>(sw), P<bf16>(D),
                            P<int>(offsets), G, N, K, S(st));
  });
  // NVFP4
  o.def("nvfp4_sf_bytes", [](int rows, int K) { return k::nvfp4_sf_bytes(rows, K); });
  o.def("nvfp4_quant", [](ptr q, ptr sf, ptr x, int ldx, int M, int K, float gs, bool swz,
                          ptr st) {
    k::nvfp4_quant(P<uint8_t>(q), P<uint8_t>(sf), P<bf16>(x), ldx, M, K, gs, swz, S(st));
  });
  o.def("nvfp4_dequant", [](ptr out, ptr q, ptr sf, int M, int K, float gs, bool swz, ptr st) {
    k::nvfp4_dequant(P<float>(out), P<uint8_t>(q), P<uint8_t>(sf), M, K, gs, swz, S(st));
  });
  o.def("swiglu_quant_nvfp4", [](ptr q, ptr sf, ptr gu, int M, int I, float lim, float gs, ptr st,
                                 ptr offsets, ptr pad, int G, ptr m_dev, bool gu64) {
    k::swiglu_quant_nvfp4(P<uint8_t>(q), P<uint8_t>(sf), P<bf16>(gu), M, I, lim, gs, S(st),
                          P<int>(offsets), P<int>(pad), G, P<int>(m_dev), gu64);
  }, py::arg("q"), py::arg("sf"), py::arg("gu"), py::arg("M"), py::arg("I"), py::arg("lim"),
     py::arg("gs"), py::arg("st"), py::arg("offsets") = 0, py::arg("pad") = 0, py::arg("G") = 0,
     py::arg("m_dev") = 0, py::arg("gu64") = false);
  o.def("nvfp4_gemm", [](ptr A, ptr sfa, ptr B, ptr sfb, ptr D, int ldd, int M, int N, int K,
                         float alpha, ptr ws, size_t ws_bytes, ptr st) {
    k::nvfp4_gemm(P<uint8_t>(A), P<uint8_t>(sfa), P<uint8_t>(B), P<uint8_t>(sfb), P<bf16>(D),
                  ldd, M, N, K, alpha, P<void>(ws), ws_bytes, S(st));
  });
  o.def("moe_permute_rows", [](ptr xp, ptr sfp, ptr pos, ptr counts, ptr offsets, ptr pad, ptr x,
                               ptr sx, ptr ids, int T, int K1, int E, int n, int lo, int ep,
                               int ep_rank, int shared_mode, int shared_rows, int G, int K,
                               bool nvfp4, ptr st) {
    k::MoeGroupMap map;
    map.E = E;
    map.n = n;
    map.lo = lo;
    map.ep = ep;
    map.ep_rank = ep_rank;
    map.shared_mode = shared_mode;
    map.shared_rows = shared_rows;
    k::moe_permute_rows(P<uint8_t>(xp), P<uint8_t>(sfp), P<int>(pos), P<int>(counts),
                        P<int>(offsets), P<int>(pad), P<uint8_t>(x), P<uint8_t>(sx), P<int>(ids),
                        T, K1, map, G, K, nvfp4, S(st));
  });
  o.def("tma_bench", [](ptr base, int64_t rows, int64_t cols, int box_rows, int units, int stages,
                        int ctas, ptr out, ptr st) {
    k::tma_bench(P<uint8_t>(base), rows, cols, box_rows, units, stages, ctas,
                 P<unsigned long long>(out), S(st));
  });
  o.def("mma_bench", [](int N, int iters, int mode, int ctas, ptr out, ptr st) {
    k::mma_bench(N, iters, mode, ctas, P<unsigned long long>(out), S(st));
  });
  o.def("mma_bench2", [](int N, int iters, int mode, int ctas, ptr out, ptr st) {
    k::mma_bench2(N, iters, mode, ctas, P<unsigned long long>(out), S(st));
  });
  o.def("fp4_probe", [](ptr A, ptr sfa, ptr B, ptr sfb, ptr D, int N, int K, ptr st) {
    k::fp4_probe(P<uint8_t>(A), P<uint8_t>(sfa), P<uint8_t>(B), P<uint8_t>(sfb), P<float>(D), N,
                 K, S(st));
  });
  o.def("moe_fp4_dense",
        [](ptr xq, ptr xs, int x_rows, ptr w13, ptr sf13, ptr alpha, ptr w2, ptr sf2, ptr hq, ptr hsa,
           int h_rows, ptr y, ptr ctr, int H, int Il, float limit, float gs2, int T, ptr st, ptr trace) {
          k::MoeFp4Args a;
          a.xq = P<uint8_t>(xq);
          a.xs = P<uint8_t>(xs);
          a.x_rows = x_rows;
          a.w13 = P<uint8_t>(w13);
          a.sf13 = P<uint8_t>(sf13);
          a.alpha13 = P<float>(alpha);
          a.w2 = P<uint8_t>(w2);
          a.sf2 = P<uint8_t>(sf2);
          a.alpha2 = P<float>(alpha) + 1;
          a.hq = P<uint8_t>(hq);
          a.hsa = P<uint8_t>(hsa);
          a.h_rows = h_rows;
          a.y = P<bf16>(y);
          a.ctr = P<int>(ctr);
          a.H = H;
          a.Il = Il;
          a.G = 1;
          a.limit = limit;
          a.gs2 = gs2;
          a.trace = P<unsigned long long>(trace);
          k::moe_fp4_dense(a, T, S(st));
        },
        py::arg("xq"), py::arg("xs"), py::arg("x_rows"), py::arg("w13"), py::arg("sf13"), py::arg("alpha"),
        py::arg("w2"), py::arg("sf2"), py::arg("hq"), py::arg("hsa"), py::arg("h_rows"), py::arg("y"),
        py::arg("ctr"), py::arg("H"), py::arg("Il"), py::arg("limit"), py::arg("gs2"), py::arg("T"),
        py::arg("st"), py::arg("trace") = 0);
  o.def(
      "moe_fp4_fused",
      [](ptr active, ptr num_active, ptr offsets, ptr a_rows, ptr xq, ptr xs, int x_rows, ptr w13,
         ptr sf13, ptr a13, ptr w2, ptr sf2, ptr a2, ptr hq, ptr hsa, int h_rows, ptr y, ptr ctr,
         int H, int Il, int G, float limit, float gs2, int T, int ctas, ptr st, bool routed_bf16,
         int sh_inter, ptr sh_x, int sh_x_rows, int sh_T, ptr sh_gu, ptr sh_dn, ptr sh_h,
         int sh_h_rows, ptr sh_part, ptr sh_y, int sh_ldy, ptr trace, bool wide, int sh_pf,
         bool tab_early, ptr rt_logits, ptr rt_bias, int rt_E, int rt_topk, int rt_lo,
         float rt_scale, ptr rt_ids, ptr rt_w, ptr rt_pos, bool rt_ks) {
        k::MoeFp4Args a;
        a.rt_logits = P<float>(rt_logits);
        a.rt_ks = rt_ks;
        a.rt_bias = P<float>(rt_bias);
        a.rt_T = rt_logits ? T : 0;
        a.rt_E = rt_E;
        a.rt_topk = rt_topk;
        a.rt_lo = rt_lo;
        a.rt_scale = rt_scale;
        a.rt_ids = P<int>(rt_ids);
        a.rt_w = P<float>(rt_w);
        a.rt_pos = P<int>(rt_pos);
        a.active = P<int>(active);
        a.num_active = P<int>(num_active);
        a.offsets = P<int>(offsets);
        a.a_rows = P<int>(a_rows);
        a.routed_bf16 = routed_bf16;
        a.xq = P<uint8_t>(xq);
        a.xs = P<uint8_t>(xs);
        a.x_rows = x_rows;
        a.w13 = P<uint8_t>(w13);
        a.sf13 = P<uint8_t>(sf13);
        a.alpha13 = P<float>(a13);
        a.w2 = P<uint8_t>(w2);
        a.sf2 = P<uint8_t>(sf2);
        a.alpha2 = P<float>(a2);
        a.hq = P<uint8_t>(hq);
        a.hsa = P<uint8_t>(hsa);
        a.h_rows = h_rows;
        a.y = P<bf16>(y);
        a.sh_inter = sh_inter;
        a.sh_x = P<bf16>(sh_x);
        a.sh_x_rows = sh_x_rows;
        a.sh_T = sh_T;
        a.sh_gu = P<bf16>(sh_gu);
        a.sh_dn = P<bf16>(sh_dn);
        a.sh_h = P<bf16>(sh_h);
        a.sh_h_rows = sh_h_rows;
        a.sh_part = P<float>(sh_part);
        a.sh_y = P<bf16>(sh_y);
        a.sh_ldy = sh_ldy;
        a.sh_pf = sh_pf;
        a.tab_early = tab_early;
        a.trace = P<unsigned long long>(trace);
        a.ctr = P<int>(ctr);
        a.H = H;
        a.Il = Il;
        a.G = G;
        a.limit = limit;
        a.gs2 = gs2;
        if (wide)
          k::moe_fp4_wide(a, T, ctas, S(st));
        else
          k::moe_fp4_fused(a, T, ctas, S(st));
      },
      py::arg("active"), py::arg("num_active"), py::arg("offsets"), py::arg("a_rows"),
      py::arg("xq"), py::arg("xs"), py::arg("x_rows"), py::arg("w13"), py::arg("sf13"),
      py::arg("a13"), py::arg("w2"), py::arg("sf2"), py::arg("a2"), py::arg("hq"), py::arg("hsa"),
      py::arg("h_rows"), py::arg("y"), py::arg("ctr"), py::arg("H"), py::arg("Il"), py::arg("G"),
      py::arg("limit"), py::arg("gs2"), py::arg("T"), py::arg("ctas"), py::arg("st"),
      py::arg("bf16") = false, py::arg("sh_inter") = 0, py::arg("sh_x") = 0,
      py::arg("sh_x_rows") = 0, py::arg("sh_T") = 0, py::arg("sh_gu") = 0, py::arg("sh_dn") = 0,
      py::arg("sh_h") = 0, py::arg("sh_h_rows") = 0, py::arg("sh_part") = 0, py::arg("sh_y") = 0,
      py::arg("sh_ldy") = 0, py::arg("trace") = 0, py::arg("wide") = false,
      py::arg("sh_pf") = 0, py::arg("tab_early") = true,  // (the engine's defaults)
      py::arg("rt_logits") = 0, py::arg("rt_bias") = 0, py::arg("rt_E") = 0, py::arg("rt_topk") = 0,
      py::arg("rt_lo") = 0, py::arg("rt_scale") = 1.f, py::arg("rt_ids") = 0, py::arg("rt_w") = 0,
      py::arg("rt_pos") = 0, py::arg("rt_ks") = false);
  o.def(
      "moe_fp4_prefill",
      [](ptr offsets, ptr pad, ptr xq, ptr xs, int x_rows, ptr w13, ptr sf13, ptr a13, ptr w2,
         ptr sf2, ptr a2, ptr hq, ptr hsa, int h_rows, int hs_items, ptr y, ptr ctr, int H, int Il,
         int G, float limit, float gs2, int ctas, ptr st, ptr trace) {
        k::MoePrefillArgs a;
        a.trace = P<unsigned long long>(trace);
        a.offsets = P<int>(offsets);
        a.pad = P<int>(pad);
        a.xq = P<uint8_t>(xq);
        a.xs = P<uint8_t>(xs);
        a.x_rows = x_rows;
        a.w13 = P<uint8_t>(w13);
        a.sf13 = P<uint8_t>(sf13);
        a.alpha13 = P<float>(a13);
        a.w2 = P<uint8_t>(w2);
        a.sf2 = P<uint8_t>(sf2);
        a.alpha2 = P<float>(a2);
        a.hq = P<uint8_t>(hq);
        a.hsa = P<uint8_t>(hsa);
        a.h_rows = h_rows;
        a.hs_items = hs_items;
        a.y = P<bf16>(y);
        a.ctr = P<int>(ctr);
        a.H = H;
        a.Il = Il;
        a.G = G;
        a.limit = limit;
        a.gs2 = gs2;
        k::moe_fp4_prefill(a, ctas, S(st));
      },
      py::arg("offsets"), py::arg("pad"), py::arg("xq"), py::arg("xs"), py::arg("x_rows"), py::arg("w13"),
      py::arg("sf13"), py::arg("a13"), py::arg("w2"), py::arg("sf2"), py::arg("a2"), py::arg("hq"),
      py::arg("hsa"), py::arg("h_rows"), py::arg("hs_items"), py::arg("y"), py::arg("ctr"), py::arg("H"),
      py::arg("Il"), py::arg("G"), py::arg("limit"), py::arg("gs2"), py::arg("ctas"), py::arg("st"),
      py::arg("trace") = 0);
  o.attr("moe_pf_trace_slots") = k::kMoePfTraceSlots;
  o.attr("moe_pf_ctr_size") = k::kMoePfCtrSize;
  o.def("moe_fp4_prefill_items", [](int rows, int G) { return k::moe_fp4_prefill_items(rows, G); });
  o.attr("moe_fp4_trace_slots") = k::kMoeFp4TraceSlots;
  o.attr("moe_fp4_ctr_size") = k::kMoeFp4CtrAlloc;  // (the header and two counter buffers)
  o.attr("moe_fp4_ctr_hdr") = k::kMoeFp4CtrHdr;
  o.attr("moe_fp4_ctr_buf") = k::kMoeFp4CtrSize;
  o.def("add_rows_bf16", [](ptr out, ptr add, int T, int H, ptr st) {
    k::add_rows_bf16(P<bf16>(out), P<bf16>(add), T, H, S(st));
  });
  py::class_<k::Nvfp4GroupedGemm>(o, "Nvfp4GroupedGemm")
      .def(py::init<int, int, int, int>())
      .def("run", [](k::Nvfp4GroupedGemm& g, ptr A, ptr sfa, ptr W, ptr sfw, ptr alpha, ptr D,
                     ptr offsets, ptr pad, ptr st, int rows_hint) {
        g.run(P<uint8_t>(A), P<uint8_t>(sfa), P<uint8_t>(W), P<uint8_t>(sfw), P<float>(alpha),
              P<bf16>(D), P<int>(offsets), P<int>(pad), S(st), rows_hint);
      }, py::arg("A"), py::arg("sfa"), py::arg("W"), py::arg("sfw"), py::arg("alpha"), py::arg("D"),
         py::arg("offsets"), py::arg("pad"), py::arg("st"), py::arg("rows_hint") = -1);
  py::class_<k::Bf16GroupedGemm>(o, "Bf16GroupedGemm")
      .def(py::init<int, int, int, int>())
      .def("run", [](k::Bf16GroupedGemm& g, ptr A, ptr W, ptr D, ptr offsets, ptr st) {
        g.run(P<bf16>(A), P<bf16>(W), P<bf16>(D), P<int>(offsets), S(st));
      });
  py::class_<k::MoeGroupedGemm>(o, "MoeGroupedGemm")
      .def(py::init<int, int, int, int, int>())
      .def("run", [](k::MoeGroupedGemm& g, ptr A, ptr sa, ptr W, ptr sw, ptr D, ptr offsets,
                     ptr st, int tile_m) {
        g.run(P<fp8>(A), P<float>(sa), P<fp8>(W), P<float>(sw), P<bf16>(D), P<int>(offsets),
              S(st), tile_m);
      }, py::arg("A"), py::arg("sa"), py::arg("W"), py::arg("sw"), py::arg("D"),
         py::arg("offsets"), py::arg("st"), py::arg("tile_m") = 128);
  o.def("kda_conv", [](ptr out, ptr in, int ld_in, ptr w, ptr cs, ptr cu, ptr slots, ptr hs,
                       int B, int C, int W, ptr st, int T, int t_begin, int impl) {
    k::KdaSeqMeta m{P<int>(cu), P<int>(slots), P<int>(hs)};
    k::kda_conv(P<bf16>(out), P<bf16>(in), ld_in, P<bf16>(w), P<bf16>(cs), m, B, C, W, S(st), T,
                t_begin, impl);
  }, py::arg("out"), py::arg("in"), py::arg("ld_in"), py::arg("w"), py::arg("cs"), py::arg("cu"),
     py::arg("slots"), py::arg("hs"), py::arg("B"), py::arg("C"), py::arg("W"), py::arg("st"),
     py::arg("T"), py::arg("t_begin") = 0, py::arg("impl") = -1);
  o.def("kda_recurrent", [](ptr o_, ptr qkv, ptr beta, int ld_beta, ptr g1, ptr a_log,
                            ptr dt_bias, ptr state, ptr cu, ptr slots, ptr hs, int B, int H,
                            int D, float lb, ptr st) {
    k::KdaSeqMeta m{P<int>(cu), P<int>(slots), P<int>(hs)};
    k::kda_recurrent(P<bf16>(o_), P<bf16>(qkv), P<bf16>(beta), ld_beta, P<bf16>(g1),
                     P<float>(a_log), P<float>(dt_bias), P<float>(state), m, B, H, D, lb, S(st));
  });
  o.def("kda_chunk_scratch_floats", &k::kda_chunk_scratch_floats);
  o.def("kda_chunked", [](ptr o_, ptr qkv, ptr beta, int ld_beta, ptr g1, ptr a_log, ptr dt_bias,
                          ptr state, ptr cu, ptr slots, ptr hs, ptr chunks, ptr seq_chunks,
                          int num_chunks, ptr scratch, int B, int H, int D, float lb, ptr st,
                          int impl, ptr snaps, int n_snaps, int b_long) {
    k::KdaSeqMeta m{P<int>(cu), P<int>(slots), P<int>(hs)};
    k::kda_chunked(P<bf16>(o_), P<bf16>(qkv), P<bf16>(beta), ld_beta, P<bf16>(g1),
                   P<float>(a_log), P<float>(dt_bias), P<float>(state), m, P<int2>(chunks),
                   P<int>(seq_chunks), num_chunks, P<float>(scratch), B, H, D, lb, S(st),
                   P<k::KdaSnap>(snaps), n_snaps, impl, b_long);
  }, py::arg("o"), py::arg("qkv"), py::arg("beta"), py::arg("ld_beta"), py::arg("g1"),
     py::arg("a_log"), py::arg("dt_bias"), py::arg("state"), py::arg("cu"), py::arg("slots"),
     py::arg("hs"), py::arg("chunks"), py::arg("seq_chunks"), py::arg("num_chunks"),
     py::arg("scratch"), py::arg("B"), py::arg("H"), py::arg("D"), py::arg("lb"), py::arg("st"),
     py::arg("impl") = -1, py::arg("snaps") = 0, py::arg("n_snaps") = 0, py::arg("b_long") = 0);
  // float offset of the chunk initial states (prefix-reuse snapshots) in the scratch buffer
  o.def("kda_chunk_states_offset", [](int num_chunks, int H) {
    return (size_t)(k::kda_chunk_states(reinterpret_cast<const float*>(4096), num_chunks, H) -
                    reinterpret_cast<const float*>(4096));
  });
  o.def("bf16_small", [](ptr A, int lda, ptr W, int ldw, ptr D, int ldd, bool d_f32, int M, int N,
                         int K, int splits, ptr ws, ptr counters, ptr st) {
    k::Bf16SmallArgs a;
    a.A = P<bf16>(A);
    a.lda = lda;
    a.W = P<bf16>(W);
    a.ldw = ldw;
    a.D = P<void>(D);
    a.ldd = ldd;
    a.d_f32 = d_f32;
    a.M = M;
    a.N = N;
    a.K = K;
    a.splits = splits;
    a.ws = P<float>(ws);
    a.counters = P<int>(counters);
    k::bf16_small_gemm(a, S(st));
  });
  o.def("gemv_pre", [](ptr A, int lda, ptr W, int ldw, ptr D, int ldd, bool d_f32, int M, int N,
                       int K, int max_ctas, ptr st, int batch, long long sA, long long sW,
                       long long sD) {
    k::GemvPreArgs a;
    a.A = P<bf16>(A); a.lda = lda; a.W = P<bf16>(W); a.ldw = ldw; a.D = P<void>(D); a.ldd = ldd;
    a.d_f32 = d_f32; a.M = M; a.N = N; a.K = K;
    a.batch = batch; a.sA = sA; a.sW = sW; a.sD = sD;
    k::gemv_pre(a, max_ctas, S(st));
  }, py::arg("A"), py::arg("lda"), py::arg("W"), py::arg("ldw"), py::arg("D"), py::arg("ldd"),
     py::arg("d_f32"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("max_ctas"), py::arg("st"),
     py::arg("batch") = 1, py::arg("sA") = 0, py::arg("sW") = 0, py::arg("sD") = 0);
  o.def("gemv_pre_fits", [](int M, int N, int K, int max_ctas, int batch) {
    return k::gemv_pre_fits(M, N, K, max_ctas, batch);
  }, py::arg("M"), py::arg("N"), py::arg("K"), py::arg("max_ctas"), py::arg("batch") = 1);
  o.def("gemv_pre_lean", [](ptr A, int lda, ptr W, int ldw, ptr D, int ldd, int M, int N, int K, ptr st) {
    k::GemvPreArgs a;
    a.A = P<bf16>(A); a.lda = lda; a.W = P<bf16>(W); a.ldw = ldw; a.D = P<void>(D); a.ldd = ldd;
    a.M = M; a.N = N; a.K = K; a.late_trigger = true;
    k::gemv_pre_lean(a, S(st));
  });
  o.def("gemv_pre_lean_fits", &k::gemv_pre_lean_fits);
  o.def("gemv_stream", [](ptr A, int lda, ptr W, int ldw, ptr D, int ldd, bool d_f32, int M, int N,
                          int K, int max_ctas, ptr st) {
    k::GemvPreArgs a;
    a.A = P<bf16>(A); a.lda = lda; a.W = P<bf16>(W); a.ldw = ldw; a.D = P<void>(D); a.ldd = ldd;
    a.d_f32 = d_f32; a.M = M; a.N = N; a.K = K; a.late_trigger = true;
    k::gemv_stream(a, max_ctas, S(st));
  });
  o.def("gemv_stream_fits", [](int M, int N, int K, int max_ctas, int cap) {
    return k::gemv_stream_fits(M, N, K, max_ctas, cap);
  }, py::arg("M"), py::arg("N"), py::arg("K"), py::arg("max_ctas"), py::arg("cap") = 0);
  o.def("gemv_pipe", [](ptr A, int lda, ptr W, int ldw, ptr D, int ldd, bool d_f32, int M, int N,
                        int K, int max_ctas, ptr st) {
    k::GemvPreArgs a;
    a.A = P<bf16>(A); a.lda = lda; a.W = P<bf16>(W); a.ldw = ldw; a.D = P<void>(D); a.ldd = ldd;
    a.d_f32 = d_f32; a.M = M; a.N = N; a.K = K; a.late_trigger = true;
    k::gemv_pipe(a, max_ctas, S(st));
  });
  o.def("gemv_pipe_fits", &k::gemv_pipe_fits);
  o.def("gemv_pipe8", [](ptr A, int lda, ptr W, int ldw, ptr D, int ldd, bool d_f32, int M, int N,
                         int K, int max_ctas, ptr st) {
    k::GemvPreArgs a;
    a.A = P<bf16>(A); a.lda = lda; a.W = P<bf16>(W); a.ldw = ldw; a.D = P<void>(D); a.ldd = ldd;
    a.d_f32 = d_f32; a.M = M; a.N = N; a.K = K; a.late_trigger = true;
    k::gemv_pipe8(a, max_ctas, S(st));
  });
  o.def("gemv_pipe8_fits", &k::gemv_pipe8_fits);
  o.def("gemv_tma", [](ptr A, int lda, ptr W, int ldw, ptr D, int ldd, bool d_f32, int M, int N,
                       int K, int ctas, bool late, ptr st) {
    k::GemvPreArgs a;
    a.A = P<bf16>(A); a.lda = lda; a.W = P<bf16>(W); a.ldw = ldw; a.D = P<void>(D); a.ldd = ldd;
    a.d_f32 = d_f32; a.M = M; a.N = N; a.K = K; a.late_trigger = late;
    k::gemv_tma(a, ctas, S(st));
  });
  o.def("gemv_tma_fits", &k::gemv_tma_fits);
  // the pushed form (one process: bufs = the 4 "ranks'" Lamport buffers, state = the call state) with optional built
  // rows (mode 1: GemvEhArgs; A unused) or 8-row tiles (rt 8)
  o.def("gemv_tma_push", [](ptr A, int lda, ptr W, int ldw, ptr D, int ldd, int M, int N, int K, int ctas, int ns,
                            std::vector<uint64_t> bufs, ptr state, int rank, uint64_t max_elems, int mode, ptr keys,
                            ptr embed, ptr hid, ptr enorm, ptr hnorm, float eps, ptr st, int rt) {
    CHECK(bufs.size() == 4, "gemv_tma_push: 4 buffers");
    k::GemvPreArgs a;
    a.A = P<bf16>(A); a.lda = lda; a.W = P<bf16>(W); a.ldw = ldw; a.D = P<void>(D); a.ldd = ldd;
    a.M = M; a.N = N; a.K = K; a.late_trigger = true;
    for (int q = 0; q < 4; ++q) a.push.buf[q] = reinterpret_cast<bf16*>(bufs[q]);
    a.push.state = P<uint32_t>(state);
    a.push.rank = rank;
    a.push.max_elems = max_elems;
    k::GemvEhArgs e;
    e.mode = mode; e.keys = P<unsigned long long>(keys); e.embed = P<bf16>(embed); e.hid = P<bf16>(hid);
    e.enorm = P<bf16>(enorm); e.hnorm = P<bf16>(hnorm); e.eps = eps;
    k::gemv_tma(a, ctas, S(st), ns, mode ? &e : nullptr, rt);
  });
  // the pushed form with loaded rows and gemv_tma's pace argument (the o_proj's paced ring before the PDL wait)
  o.def("gemv_tma_push_pace", [](ptr A, int lda, ptr W, int ldw, ptr D, int ldd, int M, int N, int K, int ctas, int ns,
                                 std::vector<uint64_t> bufs, ptr state, int rank, uint64_t max_elems, int pace,
                                 ptr st) {
    CHECK(bufs.size() == 4, "gemv_tma_push_pace: 4 buffers");
    k::GemvPreArgs a;
    a.A = P<bf16>(A); a.lda = lda; a.W = P<bf16>(W); a.ldw = ldw; a.D = P<void>(D); a.ldd = ldd;
    a.M = M; a.N = N; a.K = K; a.late_trigger = true;
    for (int q = 0; q < 4; ++q) a.push.buf[q] = reinterpret_cast<bf16*>(bufs[q]);
    a.push.state = P<uint32_t>(state);
    a.push.rank = rank;
    a.push.max_elems = max_elems;
    k::gemv_tma(a, ctas, S(st), ns, nullptr, 16, pace);
  });
  o.def("gemv_tma_uneven", [](ptr A, int lda, ptr W, int ldw, ptr D, int ldd, bool d_f32, int M, int N,
                              int K, int ctas, int nl, int rl, bool late, ptr st, int pd, int rw) {
    k::GemvPreArgs a;
    a.A = P<bf16>(A); a.lda = lda; a.W = P<bf16>(W); a.ldw = ldw; a.D = P<void>(D); a.ldd = ldd;
    a.d_f32 = d_f32; a.M = M; a.N = N; a.K = K; a.late_trigger = late;
    k::gemv_tma_uneven(a, ctas, nl, rl, S(st), pd, rw);
  }, py::arg("A"), py::arg("lda"), py::arg("W"), py::arg("ldw"), py::arg("D"), py::arg("ldd"), py::arg("d_f32"),
     py::arg("M"), py::arg("N"), py::arg("K"), py::arg("ctas"), py::arg("nl"), py::arg("rl"), py::arg("late"),
     py::arg("st"), py::arg("pd") = 0, py::arg("rw") = 0);
  // the fused LM head (one rank: no cross-rank max); temps non-empty: per-row plain temperature params as argmax_keys
  o.def("head_keys", [](ptr A, int lda, ptr W, int ldw, ptr keys, int M, int N, int K, int vocab_offset, int ctas,
                        ptr st, std::vector<float> temps, std::vector<uint64_t> seeds, std::vector<uint64_t> steps,
                        ptr tokens, bool late, int tokens_ld, ptr ready) {
    static void* scratch[64] = {};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (!scratch[dev]) {
      CUDA_CHECK(cudaMalloc(&scratch[dev], k::head_keys_scratch_bytes()));
      CUDA_CHECK(cudaMemset(scratch[dev], 0, k::head_keys_scratch_bytes()));
    }
    k::SampleParams* dp = nullptr;
    if (!temps.empty()) {
      CHECK((int)temps.size() == M && seeds.size() == temps.size() && steps.size() == temps.size(),
            "head_keys: one params row per row");
      std::vector<k::SampleParams> hp(M);
      for (int i = 0; i < M; ++i) {
        hp[i] = k::SampleParams{};
        hp[i].temperature = temps[i];
        hp[i].top_p = 1.f;
        hp[i].seed = seeds[i];
        hp[i].step = steps[i];
        hp[i].num_logprobs = -1;
      }
      CUDA_CHECK(cudaMalloc(&dp, M * sizeof(k::SampleParams)));
      CUDA_CHECK(cudaMemcpy(dp, hp.data(), M * sizeof(k::SampleParams), cudaMemcpyHostToDevice));
    }
    k::HeadKeysArgs a;
    a.A = P<bf16>(A); a.lda = lda; a.W = P<bf16>(W); a.ldw = ldw; a.M = M; a.N = N; a.K = K;
    a.vocab_offset = vocab_offset; a.params = dp; a.keys = P<unsigned long long>(keys); a.tokens = P<int>(tokens);
    a.part = static_cast<unsigned long long*>(scratch[dev]);
    a.count = reinterpret_cast<unsigned int*>(static_cast<char*>(scratch[dev]) +
                                              (size_t)k::kHeadKeysMaxCtas * k::kHeadKeysMaxRows * 8);
    a.late_trigger = late;
    a.tokens_ld = tokens_ld;
    a.ready = P<unsigned>(ready);
    a.ready_target = ready ? (unsigned)M : 0u;
    k::head_keys(a, ctas, S(st));
    if (dp) {
      CUDA_CHECK(cudaStreamSynchronize(S(st)));
      CUDA_CHECK(cudaFree(dp));
    }
  }, py::arg("A"), py::arg("lda"), py::arg("W"), py::arg("ldw"), py::arg("keys"), py::arg("M"), py::arg("N"),
     py::arg("K"), py::arg("vocab_offset"), py::arg("ctas"), py::arg("stream"), py::arg("temps") = std::vector<float>{},
     py::arg("seeds") = std::vector<uint64_t>{}, py::arg("steps") = std::vector<uint64_t>{}, py::arg("tokens") = 0,
     py::arg("late") = true, py::arg("tokens_ld") = 1, py::arg("ready") = 0);
  o.def("head_keys_fits", &k::head_keys_fits);
  o.def("kda_stamps", &k::kda_stamps);
  o.def("kda_cta_stamps", &k::kda_cta_stamps);
  o.def("kpool_stamps", &k::kpool_stamps);
  o.def("set_kpool_pq", &k::set_kpool_pq);
  o.def("set_topk_long", &k::set_topk_long);
  o.def("mla_stamps", &k::mla_stamps);
  o.def("pdl_late_copy", [](ptr dst, ptr src, size_t bytes, unsigned spin_ns, ptr st, ptr count, unsigned add) {
    k::pdl_late_copy(P<void>(dst), P<void>(src), bytes, spin_ns, S(st), P<unsigned>(count), add);
  }, py::arg("dst"), py::arg("src"), py::arg("bytes"), py::arg("spin_ns"), py::arg("st"), py::arg("count") = 0,
     py::arg("add") = 0);
  o.def("qba_stamps", &k::qba_stamps);
  o.def("fp8_gemv_pre", [](ptr A, int lda, ptr sa, int lds, ptr W, ptr sw, ptr D, int ldd, int M,
                           int N, int K, int max_ctas, bool late, ptr st) {
    k::Fp8GemvPreArgs a;
    a.A = P<fp8>(A); a.lda = lda; a.sa = P<float>(sa); a.lds = lds; a.W = P<fp8>(W);
    a.sw = P<float>(sw); a.D = P<bf16>(D); a.ldd = ldd; a.M = M; a.N = N; a.K = K;
    a.late_trigger = late;
    k::fp8_gemv_pre(a, max_ctas, S(st));
  });
  o.def("fp8_gemv_pre_fits", &k::fp8_gemv_pre_fits);
  o.def("bf16_small_splits", &k::bf16_small_splits);
  o.def("fp8_small_splits", &k::fp8_small_splits);
  o.def("fp8_small_deep", &k::fp8_small_deep);
  o.def("kda_decode_fused", [](ptr out, ptr proj, int ld, ptr conv_w, ptr cs, ptr f_b, ptr g_b,
                               ptr a_log, ptr dt_bias, ptr o_norm, ptr state, ptr cu, ptr slots,
                               ptr hs, int B, int H, int D, float lb, float eps, ptr st,
                               int tokens_per_seq, ptr replay, ptr rec, ptr crec, int ndr,
                               ptr g1, ptr g2, ptr lpfg) {
    k::KdaSeqMeta m{P<int>(cu), P<int>(slots), P<int>(hs), P<int>(replay)};
    k::kda_decode_fused(P<bf16>(out), P<bf16>(proj), ld, P<bf16>(conv_w), P<bf16>(cs),
                        P<bf16>(f_b), P<bf16>(g_b), P<float>(a_log), P<float>(dt_bias),
                        P<bf16>(o_norm), P<float>(state), m, B, H, D, lb, eps, S(st),
                        tokens_per_seq, P<float>(rec), P<bf16>(crec), ndr, P<bf16>(g1), P<bf16>(g2), false,
                        P<bf16>(lpfg));
  }, py::arg("out"), py::arg("proj"), py::arg("ld"), py::arg("conv_w"), py::arg("cs"),
     py::arg("f_b"), py::arg("g_b"), py::arg("a_log"), py::arg("dt_bias"), py::arg("o_norm"),
     py::arg("state"), py::arg("cu"), py::arg("slots"), py::arg("hs"), py::arg("B"), py::arg("H"),
     py::arg("D"), py::arg("lb"), py::arg("eps"), py::arg("st"), py::arg("tokens_per_seq"),
     py::arg("replay"), py::arg("rec"), py::arg("crec"), py::arg("ndr"), py::arg("g1") = 0,
     py::arg("g2") = 0, py::arg("lpfg") = 0);
  o.def("kda_decode_lp_path", [](int B, int H, int D, int tokens_per_seq, int ld, ptr proj) {
    return k::kda_decode_lp_path(B, H, D, tokens_per_seq, ld, P<bf16>(proj), false, false);
  });
  o.def("mtp_eh_norm", [](ptr out, ptr embed, ptr ids, ptr src, ptr sampled, ptr pos, ptr hid,
                          ptr enorm, ptr hnorm, int T, int H, float eps, ptr st) {
    k::mtp_eh_norm(P<bf16>(out), P<bf16>(embed), P<int>(ids), P<int>(src), P<int>(sampled),
                   P<int>(pos), P<bf16>(hid), P<bf16>(enorm), P<bf16>(hnorm), T, H, eps, S(st));
  });
  // mtp_next with the next pass's input rows (eh_out non-null: mtp_eh_norm's rows written here)
  o.def("mtp_next", [](ptr drafts, int ndraft, int j, ptr next_ids, ptr next_pos, ptr next_hidden,
                       ptr keys, ptr g, int B, int H, ptr eh_out, ptr embed, ptr enorm, ptr hnorm,
                       float eps, ptr st) {
    k::MtpEhArgs eh;
    eh.out = P<bf16>(eh_out);
    eh.embed = P<bf16>(embed);
    eh.enorm = P<bf16>(enorm);
    eh.hnorm = P<bf16>(hnorm);
    eh.eps = eps;
    k::mtp_next(P<int>(drafts), ndraft, j, P<int>(next_ids), P<int>(next_pos),
                P<bf16>(next_hidden), P<unsigned long long>(keys), P<bf16>(g), B, H, S(st),
                eh_out ? &eh : nullptr);
  });
  o.def("add_rmsnorm", [](ptr resid, ptr delta, ptr rows, ptr w, ptr out, ptr xq, ptr xs, int n,
                          int H, float eps, bool write_resid, ptr st) {
    k::add_rmsnorm(P<bf16>(resid), P<bf16>(delta), P<int>(rows), P<bf16>(w), P<bf16>(out),
                   P<fp8>(xq), P<float>(xs), n, H, eps, write_resid, S(st));
  });
  o.def("kda_out_norm", [](ptr out, ptr o_, ptr g2, ptr w, int T, int H, int D, float eps,
                           ptr st) {
    k::kda_out_norm(P<bf16>(out), P<bf16>(o_), P<bf16>(g2), P<bf16>(w), T, H, D, eps, S(st));
  });
  o.def("mla_append", [](ptr lc, ptr kgs, ptr lat, ptr kgw, int ld, ptr knw, ptr knb, ptr ts,
                         ptr pos, ptr bt, int maxb, int T, ptr st) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb};
    k::mla_append(P<bf16>(lc), P<bf16>(kgs), P<bf16>(lat), P<float>(kgw), ld, P<bf16>(knw),
                  P<bf16>(knb), m, T, S(st));
  });
  o.def("mla_cache_update", [](ptr lc, ptr pc, ptr ring, ptr lat, ptr kgw, int ld, ptr knw,
                               ptr knb, ptr ape, ptr ts, ptr pos, ptr bt, int maxb, int T, ptr st,
                               int pre) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb, pre};
    return k::mla_cache_update(P<bf16>(lc), P<bf16>(pc), P<bf16>(ring), P<bf16>(lat),
                               P<float>(kgw), ld, P<bf16>(knw), P<bf16>(knb), P<bf16>(ape), m, T,
                               S(st));
  }, py::arg("lc"), py::arg("pc"), py::arg("ring"), py::arg("lat"), py::arg("kgw"), py::arg("ld"),
     py::arg("knw"), py::arg("knb"), py::arg("ape"), py::arg("ts"), py::arg("pos"), py::arg("bt"),
     py::arg("maxb"), py::arg("T"), py::arg("st"), py::arg("pre") = 0);
  o.def("mla_qba", [](ptr qr, int ldq, ptr wqb, ptr wkcT, ptr out, int ldo, int M, int H, ptr st, ptr done, ptr nq_wq,
                      ptr nq_xkv, ptr nq_wkv, ptr nq_kvc, ptr ts, ptr pos, ptr bt, int maxb, int pre, float eps) {
    k::QbaNorm nq;
    if (nq_wq) {
      nq.wq = P<bf16>(nq_wq);
      nq.x_kv = P<bf16>(nq_xkv);
      nq.wkv = P<bf16>(nq_wkv);
      nq.kv_cache = P<bf16>(nq_kvc);
      nq.cm = k::MlaTokMeta{P<int>(ts), P<int>(pos), P<int>(bt), maxb, pre};
      nq.eps = eps;
    }
    return k::mla_qba(P<bf16>(qr), ldq, P<bf16>(wqb), P<bf16>(wkcT), P<bf16>(out), ldo, M, H, S(st),
                      P<unsigned>(done), false, nq_wq ? &nq : nullptr);
  }, py::arg("qr"), py::arg("ldq"), py::arg("wqb"), py::arg("wkcT"), py::arg("out"), py::arg("ldo"), py::arg("M"),
     py::arg("H"), py::arg("st"), py::arg("done") = 0, py::arg("nq_wq") = 0, py::arg("nq_xkv") = 0,
     py::arg("nq_wkv") = 0, py::arg("nq_kvc") = 0, py::arg("ts") = 0, py::arg("pos") = 0, py::arg("bt") = 0,
     py::arg("maxb") = 0, py::arg("pre") = 0, py::arg("eps") = 1e-5f);
  o.def("mla_qkv_norm", [](ptr qo, int ldq, ptr qq, ptr qs, ptr kvo, int ldkv, ptr x, int ldx,
                           ptr wq, ptr wkv, int T, int Dq, int Dkv, float eps, ptr st, ptr kvc,
                           ptr ts, ptr pos, ptr bt, int maxb, int pre) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb, pre};
    k::mla_qkv_norm(P<bf16>(qo), ldq, P<fp8>(qq), P<float>(qs), P<bf16>(kvo), ldkv, P<bf16>(x),
                    ldx, P<bf16>(wq), P<bf16>(wkv), T, Dq, Dkv, eps, S(st), P<bf16>(kvc),
                    kvc ? &m : nullptr);
  }, py::arg("qo"), py::arg("ldq"), py::arg("qq"), py::arg("qs"), py::arg("kvo"), py::arg("ldkv"),
     py::arg("x"), py::arg("ldx"), py::arg("wq"), py::arg("wkv"), py::arg("T"), py::arg("Dq"),
     py::arg("Dkv"), py::arg("eps"), py::arg("st"), py::arg("kvc") = 0, py::arg("ts") = 0,
     py::arg("pos") = 0, py::arg("bt") = 0, py::arg("maxb") = 0, py::arg("pre") = 0);
  o.def("kg_ring_store", [](ptr ring, ptr kgs, ptr ts, ptr pos, ptr bt, int maxb, int T, ptr st) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb};
    k::kg_ring_store(P<bf16>(ring), P<bf16>(kgs), m, T, S(st));
  });
  o.def("kpool_update", [](ptr pc, ptr ring, ptr kgs, ptr ape, ptr ts, ptr pos, ptr bt, int maxb,
                           int T, ptr st) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb};
    k::kpool_update(P<bf16>(pc), P<bf16>(ring), P<bf16>(kgs), P<bf16>(ape), m, T, S(st));
  });
  o.def("kpool_topk", [](ptr sel, ptr scores, ptr ts, ptr pos, int T, int stride, ptr st, int pre) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), nullptr, 0, pre};
    k::kpool_topk(P<int>(sel), P<float>(scores), m, T, stride, S(st));
  }, py::arg("sel"), py::arg("scores"), py::arg("ts"), py::arg("pos"), py::arg("T"), py::arg("stride"),
     py::arg("st"), py::arg("pre") = 0);
  o.def("kpool_select", [](ptr sel, ptr scores, ptr qi, ptr w, int ldw, ptr ic, ptr ts, ptr pos,
                           ptr bt, int maxb, int T, int max_pools, int heads, ptr st, ptr tiles,
                           int ntiles, int64_t q_rows, int64_t pool_rows, int pre) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb, pre};
    if (ntiles > 0)
      k::kpool_select_tiled(P<int>(sel), P<float>(scores), P<bf16>(qi), P<float>(w), ldw,
                            P<bf16>(ic), m, P<int2>(tiles), ntiles, 0, T, max_pools, heads, S(st),
                            q_rows, pool_rows);
    else
      k::kpool_select(P<int>(sel), P<float>(scores), P<bf16>(qi), P<float>(w), ldw, P<bf16>(ic), m,
                      T, max_pools, heads, S(st));
  }, py::arg("sel"), py::arg("scores"), py::arg("qi"), py::arg("w"), py::arg("ldw"), py::arg("ic"),
     py::arg("ts"), py::arg("pos"), py::arg("bt"), py::arg("maxb"), py::arg("T"),
     py::arg("max_pools"), py::arg("heads"), py::arg("st"), py::arg("tiles") = 0,
     py::arg("ntiles") = 0, py::arg("q_rows") = 0, py::arg("pool_rows") = 0, py::arg("pre") = 0);
  o.def("sparse_mla_attn", [](ptr out, ptr q, ptr lc, ptr sel, ptr ts, ptr pos, ptr bt, int maxb,
                              int T, int H, float scale, ptr st, int nsplit, ptr ws, int pre) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb, pre};
    k::sparse_mla_attn(P<bf16>(out), P<bf16>(q), P<bf16>(lc), P<int>(sel), m, T, H, scale, S(st),
                       nsplit, P<float>(ws));
  }, py::arg("out"), py::arg("q"), py::arg("lc"), py::arg("sel"), py::arg("ts"), py::arg("pos"),
     py::arg("bt"), py::arg("maxb"), py::arg("T"), py::arg("H"), py::arg("scale"), py::arg("st"),
     py::arg("nsplit") = 1, py::arg("ws") = 0, py::arg("pre") = 0);
  o.def("sparse_mla_attn_cl", [](ptr out, ptr q, ptr lc, ptr sel, ptr ts, ptr pos, ptr bt, int maxb,
                                 int T, int H, float scale, ptr st, int nsplit, int pre, ptr vis, int prew) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb, pre};
    return k::sparse_mla_attn_cl(P<bf16>(out), P<bf16>(q), P<bf16>(lc), P<int>(sel), m, T, H, scale,
                                 S(st), nsplit, P<int>(vis), prew != 0);
  }, py::arg("out"), py::arg("q"), py::arg("lc"), py::arg("sel"), py::arg("ts"), py::arg("pos"),
     py::arg("bt"), py::arg("maxb"), py::arg("T"), py::arg("H"), py::arg("scale"), py::arg("st"),
     py::arg("nsplit"), py::arg("pre") = 0, py::arg("vis") = 0, py::arg("prew") = 0);
  o.def("sparse_mla_attn_sel", [](ptr out, ptr q, ptr lc, ptr sel, ptr ts, ptr pos, ptr bt, int maxb, int T, int H,
                                  float scale, ptr st, ptr scores, int stride, int max_pools, ptr cnt, int cnt_target,
                                  int pre, int race_ns) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb, pre};
    return k::sparse_mla_attn_sel(P<bf16>(out), P<bf16>(q), P<bf16>(lc), P<int>(sel), m, T, H, scale, S(st),
                                  P<float>(scores), stride, max_pools, P<unsigned>(cnt), cnt_target, nullptr,
                                  race_ns);
  }, py::arg("out"), py::arg("q"), py::arg("lc"), py::arg("sel"), py::arg("ts"), py::arg("pos"), py::arg("bt"),
     py::arg("maxb"), py::arg("T"), py::arg("H"), py::arg("scale"), py::arg("st"), py::arg("scores"),
     py::arg("stride"), py::arg("max_pools"), py::arg("cnt"), py::arg("cnt_target"), py::arg("pre") = 1,
     py::arg("race_ns") = 0);
  o.def("set_attn_tma", &k::set_attn_tma);
  // (tests: test_mtp_gn) the gathering form of mtp_lamport_norm and its GN fold into qkv_a, on rank `rank`'s buffers
  // (bufs: the 4 ranks' one-shot Lamport buffers; only the rank's own is read and cleared)
  o.def("mtp_lamport_gather", [](int T, int hidden, std::vector<ptr> bufs, ptr epochs, int rank, size_t max_elems,
                                 int max_blocks, ptr resid, ptr w, ptr out, float eps, ptr st) {
    k::ArPeers peers{};
    for (size_t i = 0; i < bufs.size() && i < (size_t)k::kMaxTp; ++i) peers.buf[i] = P<bf16>(bufs[i]);
    k::mtp_lamport_norm(T, hidden, true, peers, P<uint32_t>(epochs), rank, 4, max_elems, max_blocks, P<bf16>(resid),
                        true, P<bf16>(w), P<bf16>(out), nullptr, nullptr, eps, false, S(st));
  });
  // (tests: test_mtp_sr) the summing form (write_resid) and its SR fold into the tensor-core router
  o.def("mtp_lamport_sum", [](int T, int hidden, std::vector<ptr> bufs, ptr epochs, int rank, size_t max_elems,
                              int max_blocks, ptr resid, ptr w, ptr out, float eps, ptr st) {
    k::ArPeers peers{};
    for (size_t i = 0; i < bufs.size() && i < (size_t)k::kMaxTp; ++i) peers.buf[i] = P<bf16>(bufs[i]);
    k::mtp_lamport_norm(T, hidden, false, peers, P<uint32_t>(epochs), rank, 4, max_elems, max_blocks, P<bf16>(resid),
                        true, P<bf16>(w), P<bf16>(out), nullptr, nullptr, eps, false, S(st));
  });
  o.def("mtp_sr_router", [](ptr logits, ptr W, int T, int E, int H, std::vector<ptr> bufs, ptr state, int rank,
                            size_t max_elems, ptr resid, ptr w, ptr out, float eps, ptr st) {
    k::MtpGnArgs g;
    for (size_t i = 0; i < bufs.size() && i < (size_t)k::kMaxTp; ++i) g.peers.buf[i] = P<bf16>(bufs[i]);
    g.state = P<uint32_t>(state); g.rank = rank; g.max_elems = max_elems;
    g.resid = P<bf16>(resid); g.w = P<bf16>(w); g.out = P<bf16>(out); g.eps = eps;
    k::mtp_sr_router(P<float>(logits), P<bf16>(W), T, E, H, g, S(st));
  });
  o.def("mtp_sr_ok", &k::mtp_sr_ok);
  o.def("mtp_gn_qkv", [](ptr W, int ldw, ptr D, int ldd, int M, int N, int K, bool late, std::vector<ptr> bufs,
                         ptr state, int rank, size_t max_elems, ptr resid, ptr w, ptr out, float eps, ptr st) {
    k::GemvPreArgs a;
    a.W = P<bf16>(W); a.ldw = ldw; a.D = P<void>(D); a.ldd = ldd; a.M = M; a.N = N; a.K = K; a.late_trigger = late;
    k::MtpGnArgs g;
    for (size_t i = 0; i < bufs.size() && i < (size_t)k::kMaxTp; ++i) g.peers.buf[i] = P<bf16>(bufs[i]);
    g.state = P<uint32_t>(state); g.rank = rank; g.max_elems = max_elems;
    g.resid = P<bf16>(resid); g.w = P<bf16>(w); g.out = P<bf16>(out); g.eps = eps;
    k::mtp_gn_qkv(a, g, S(st));
  });
  o.def("set_attn_clw", &k::set_attn_clw);
  o.def("sparse_mla_tile_tokens", &k::sparse_mla_tile_tokens);
  o.def("allreduce_bench", &glm::allreduce_bench, py::call_guard<py::gil_scoped_release>());
  o.def("mhc_ar_test", [](int tp, int T, int calls, uint64_t seed) {
    std::vector<uint8_t> v;
    {
      py::gil_scoped_release rel;
      v = glm::mhc_ar_test(tp, T, calls, seed);
    }
    return py::bytes(reinterpret_cast<const char*>(v.data()), v.size());
  });
  o.def("mtp_ln_test", [](int T, int calls, uint64_t seed, int fused, int prod) {
    std::vector<uint8_t> v;
    {
      py::gil_scoped_release rel;
      v = glm::mtp_ln_test(T, calls, seed, fused, prod);
    }
    return py::bytes(reinterpret_cast<const char*>(v.data()), v.size());
  });
  o.def("sparse_mla_attn_tiled", [](ptr out, ptr q, ptr lc, ptr sel, ptr ts, ptr pos, ptr bt,
                                    int maxb, ptr tiles, int ntiles, int H, int max_pools,
                                    float scale, ptr st, int64_t q_rows, int64_t cache_rows,
                                    ptr ws, size_t ws_bytes) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb};
    k::sparse_mla_attn_tiled(P<bf16>(out), P<bf16>(q), P<bf16>(lc), P<int>(sel), m,
                             P<int2>(tiles), ntiles, H, max_pools, scale, S(st), q_rows,
                             cache_rows, P<void>(ws), ws_bytes);
  }, py::arg("out"), py::arg("q"), py::arg("lc"), py::arg("sel"), py::arg("ts"), py::arg("pos"),
     py::arg("bt"), py::arg("maxb"), py::arg("tiles"), py::arg("ntiles"), py::arg("H"),
     py::arg("max_pools"), py::arg("scale"), py::arg("st"), py::arg("q_rows") = 0,
     py::arg("cache_rows") = 0, py::arg("ws") = 0, py::arg("ws_bytes") = 0);
  o.def("sparse_mla_attn_fmla_split", [](ptr out, ptr q, ptr lc, ptr sel, ptr ts, ptr pos, ptr bt,
                                          int maxb, ptr tiles, int ntiles, int T, int H,
                                          int max_pools, float scale, ptr st, int64_t q_rows,
                                          int64_t cache_rows, ptr ws, size_t ws_bytes, ptr pws,
                                          size_t pblocks, int nsplit) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb};
    return k::sparse_mla_attn_fmla_split(P<bf16>(out), P<bf16>(q), q_rows, P<bf16>(lc), cache_rows,
                                         P<int>(sel), m, P<int2>(tiles), ntiles, T, H, max_pools,
                                         scale, P<void>(ws), ws_bytes, P<float>(pws), pblocks,
                                         nsplit, S(st));
  });
  o.def("sparse_mla_fmla_split_splits", &k::sparse_mla_fmla_split_splits);
  o.def("sparse_mla_union_dec", [](ptr ws, ptr sel, ptr ts, ptr pos, ptr bt, int maxb, ptr tiles,
                                   int ntiles, int H, int max_pools, ptr st) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb};
    k::sparse_mla_union_dec(P<void>(ws), P<int>(sel), m, P<int2>(tiles), ntiles, H, max_pools, S(st));
  });
  // FlashMLA sparse prefill path: row expansion, the raw kernel, the engine's wrapper
  o.def("mla_expand_rows", [](ptr idx, ptr len, ptr sel, ptr ts, ptr pos, ptr bt, int maxb, int T,
                              int width, ptr st) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb};
    k::mla_expand_rows(P<int>(idx), P<int>(len), P<int>(sel), m, T, width, S(st));
  });
  o.def("fmla_sparse_fwd", [](ptr out, ptr q, int sq_stride, int hq_stride, ptr kv, int64_t s_kv,
                              ptr idx, int width, ptr len, ptr mlog, ptr lse, int T, int h_q,
                              float scale, ptr st) {
    k::FmlaFwdArgs a;
    a.s_q = T;
    a.s_kv = (int)s_kv;
    a.h_q = h_q;
    a.topk = width;
    a.sm_scale = scale;
    a.q = P<void>(q);
    a.stride_q_s_q = sq_stride;
    a.stride_q_h_q = hq_stride;
    a.kv = P<void>(kv);
    a.stride_kv_s_kv = 512;
    a.indices = P<int>(idx);
    a.stride_indices_s_q = width;
    a.topk_length = P<int>(len);
    a.out = P<void>(out);
    a.max_logits = P<float>(mlog);
    a.lse = P<float>(lse);
    a.stream = S(st);
    k::fmla_sparse_fwd(a);
  });
  o.def("sparse_mla_attn_fmla", [](ptr out, ptr q, ptr lc, int64_t cache_rows, ptr sel, ptr ts,
                                   ptr pos, ptr bt, int maxb, int T, int H, float scale, ptr ws,
                                   size_t ws_bytes, ptr st) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb};
    return k::sparse_mla_attn_fmla(P<bf16>(out), P<bf16>(q), P<bf16>(lc), cache_rows, P<int>(sel),
                                   m, T, H, scale, P<void>(ws), ws_bytes, 148, S(st));
  });
  o.def("sparse_mla_attn_fmla_decode", [](ptr out, ptr q, ptr lc, int64_t cache_rows, ptr sel, ptr ts,
                                          ptr pos, ptr bt, int maxb, int T, int H, float scale,
                                          int nsplit, ptr partial_ws, size_t partial_blocks, ptr ws,
                                          size_t ws_bytes, ptr vis, int pre, ptr st) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb, pre};
    return k::sparse_mla_attn_fmla_decode(P<bf16>(out), P<bf16>(q), P<bf16>(lc), cache_rows,
                                          P<int>(sel), m, P<int>(vis), T, H, scale, nsplit,
                                          P<float>(partial_ws), partial_blocks, P<void>(ws), ws_bytes,
                                          S(st));
  }, py::arg("out"), py::arg("q"), py::arg("lc"), py::arg("cache_rows"), py::arg("sel"), py::arg("ts"),
     py::arg("pos"), py::arg("bt"), py::arg("maxb"), py::arg("T"), py::arg("H"), py::arg("scale"),
     py::arg("nsplit"), py::arg("partial_ws"), py::arg("partial_blocks"), py::arg("ws"),
     py::arg("ws_bytes"), py::arg("vis") = 0, py::arg("pre") = 0, py::arg("st") = 0);
  o.def("sparse_mla_fmla_dec_splits", &k::sparse_mla_fmla_dec_splits);
  o.def("sparse_mla_fmla_dec_ws_bytes", &k::sparse_mla_fmla_dec_ws_bytes);
  o.def("sparse_mla_attn_fmla_tiled", [](ptr out, ptr q, int64_t q_rows, ptr lc, int64_t cache_rows,
                                         ptr sel, ptr ts, ptr pos, ptr bt, int maxb, ptr tiles,
                                         int ntiles, int H, int max_pools, float scale, ptr ws,
                                         size_t ws_bytes, ptr st) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb};
    return k::sparse_mla_attn_fmla_tiled(P<bf16>(out), P<bf16>(q), q_rows, P<bf16>(lc), cache_rows,
                                         P<int>(sel), m, P<int2>(tiles), ntiles, H, max_pools, scale,
                                         P<void>(ws), ws_bytes, S(st));
  });
  o.def("sparse_mla_union", [](ptr ws, ptr sel, ptr ts, ptr pos, ptr bt, int maxb, ptr tiles,
                               int ntiles, int H, int max_pools, ptr st) {
    k::MlaTokMeta m{P<int>(ts), P<int>(pos), P<int>(bt), maxb};
    k::sparse_mla_union(P<void>(ws), P<int>(sel), m, P<int2>(tiles), ntiles, H, max_pools, S(st));
  });
  o.def("sparse_mla_fmla_ws_bytes", &k::sparse_mla_fmla_ws_bytes);
  o.attr("kFmlaRows") = k::kFmlaRows;
  py::class_<Gemm>(o, "Gemm")
      .def(py::init<size_t>(), py::arg("workspace_bytes") = 64ull << 20)
      .def("bf16",
           [](Gemm& g, ptr A, int lda, ptr B, int ldb, ptr C, int ldc, bool c_f32, int M, int N,
              int K, ptr st, float beta) {
             g.mm_bf16(P<bf16>(A), lda, P<bf16>(B), ldb, P<void>(C), ldc, c_f32, M, N, K, S(st),
                    beta);
           },
           py::arg("A"), py::arg("lda"), py::arg("B"), py::arg("ldb"), py::arg("C"),
           py::arg("ldc"), py::arg("c_f32"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("stream"), py::arg("beta") = 0.f)
      .def("fp8_block",
           [](Gemm& g, ptr A, ptr sa, ptr B, ptr sb, ptr C, int ldc, int M, int N, int K,
              ptr st) {
             g.mm_fp8_block(P<fp8>(A), P<float>(sa), P<fp8>(B), P<float>(sb), P<bf16>(C), ldc, M,
                         N, K, S(st));
           })
      .def("bf16_batched",
           [](Gemm& g, ptr A, int lda, long long sA, ptr B, int ldb, long long sB, bool bt,
              ptr C, int ldc, long long sC, int M, int N, int K, int batch, ptr st) {
             g.mm_bf16_batched(P<bf16>(A), lda, sA, P<bf16>(B), ldb, sB, bt, P<bf16>(C), ldc, sC,
                            M, N, K, batch, S(st));
           })
      .def_static("act_scale_mn_major", &Gemm::act_scale_mn_major);
  bind_engine(m);
}

namespace {
template <typename T>
T get_or(const py::dict& d, const char* key, T dflt) {
  if (d.contains(key) && !d[key].is_none()) return d[key].cast<T>();
  return dflt;
}
}  // namespace

void bind_engine(py::module_& m) {
  py::class_<Engine>(m, "Engine")
      .def(py::init([](const py::dict& c) {
        EngineConfig ec;
        ec.model_dir = c["model_dir"].cast<std::string>();
        ec.tp_size = get_or<int>(c, "tp_size", 1);
        ec.ep_size = get_or<int>(c, "ep_size", 0);
        ec.moe_tp_size = get_or<int>(c, "moe_tp_size", 0);
        ec.enable_attention_dp = get_or<bool>(c, "enable_attention_dp", false);
        ec.adp_balance = get_or<bool>(c, "adp_balance", false);
        ec.adp_batching_wait_iters = get_or<int>(c, "adp_batching_wait_iters", 10);
        ec.adp_timeout_iters = get_or<int>(c, "adp_timeout_iters", 50);
        ec.adp_conversation_affinity = get_or<bool>(c, "adp_conversation_affinity", false);
        ec.enable_block_reuse = get_or<bool>(c, "enable_block_reuse", false);
        ec.snapshot_interval = get_or<int>(c, "snapshot_interval", 0);
        ec.num_snapshots = get_or<int>(c, "num_snapshots", -1);
        ec.host_cache_size = get_or<int64_t>(c, "host_cache_size", 0);
        ec.max_batch_size = get_or<int>(c, "max_batch_size", 256);
        ec.max_num_tokens = get_or<int>(c, "max_num_tokens", 8192);
        ec.max_seq_len = get_or<int>(c, "max_seq_len", 0);
        ec.kv_cache_free_gpu_memory_fraction =
            get_or<float>(c, "kv_cache_free_gpu_memory_fraction", 0.9f);
        ec.enable_chunked_prefill = get_or<bool>(c, "enable_chunked_prefill", true);
        ec.devices = get_or<std::vector<int>>(c, "devices", {});
        ec.cuda_graph_max_batch_size = get_or<int>(c, "cuda_graph_max_batch_size", 128);
        ec.warmup = get_or<bool>(c, "warmup", true);
        ec.mtp_num_draft_tokens = get_or<int>(c, "mtp_num_draft_tokens", 0);
        const std::string lvl = get_or<std::string>(c, "log_level", "info");
        set_log_level(lvl == "debug" || lvl == "verbose" ? LogLevel::kDebug
                      : lvl == "warning"                 ? LogLevel::kWarn
                      : lvl == "error"                   ? LogLevel::kError
                                                         : LogLevel::kInfo);
        return std::make_unique<Engine>(ec);
      }))
      .def("start", &Engine::start, py::call_guard<py::gil_scoped_release>())
      .def("info",
           [](Engine& e) {
             py::dict d;
             d["max_seq_len"] = e.max_seq_len();
             d["max_batch_size"] = e.max_batch_size();
             d["max_num_tokens"] = e.max_num_tokens();
             d["vocab_size"] = e.model_config().vocab;
             d["eos_token_ids"] = e.model_config().eos_ids;
             d["tp_size"] = e.tp_size();
             d["dp_size"] = e.dp_size();
             d["moe_ep_size"] = e.moe_ep_size();
             d["moe_tp_size"] = e.moe_tp_size();
             d["enable_attention_dp"] = e.dp_size() > 1;
             d["enable_block_reuse"] = e.block_reuse();
             d["num_kda_snapshots"] = e.num_snapshots();
             d["mtp_num_draft_tokens"] = e.mtp_num_draft_tokens();
             d["kv_cache_tokens"] = (int64_t)e.total_pages() * k::kMlaBlock * e.dp_size();
             d["version"] = "0.1.0";
             return d;
           })
      .def("add_request",
           [](Engine& e, int64_t id, std::vector<int> prompt, const py::dict& p) {
             SamplingConfig sc;
             if (!p.contains("max_tokens") || p["max_tokens"].is_none())
               throw std::invalid_argument("max_tokens is required");
             sc.max_tokens = p["max_tokens"].cast<int>();
             sc.temperature = get_or<float>(p, "temperature", 1.f);
             sc.top_p = get_or<float>(p, "top_p", 1.f);
             sc.top_k = get_or<int>(p, "top_k", 0);
             sc.min_p = get_or<float>(p, "min_p", 0.f);
             sc.seed = get_or<int64_t>(p, "seed", -1);
             sc.repetition_penalty = get_or<float>(p, "repetition_penalty", 1.f);
             sc.presence_penalty = get_or<float>(p, "presence_penalty", 0.f);
             sc.frequency_penalty = get_or<float>(p, "frequency_penalty", 0.f);
             sc.stop_token_ids = get_or<std::vector<int>>(p, "stop_token_ids", {});
             sc.ignore_eos = get_or<bool>(p, "ignore_eos", false);
             sc.min_tokens = get_or<int>(p, "min_tokens", 0);
             sc.logprobs = get_or<int>(p, "logprobs", -1);
             e.add_request(id, std::move(prompt), std::move(sc));
           })
      .def("abort_request", &Engine::abort_request)
      .def("get_responses",
           [](Engine& e, int timeout_ms) {
             std::vector<Response> rs;
             {
               py::gil_scoped_release rel;
               rs = e.get_responses(timeout_ms);
             }
             py::list out;
             for (auto& r : rs) {
               py::dict d;
               d["request_id"] = r.request_id;
               d["token_ids"] = r.token_ids;
               if (r.logprobs.empty()) {
                 d["logprobs"] = py::none();
               } else {
                 py::list lps;
                 for (auto& per : r.logprobs) {
                   py::list one;
                   for (auto& [id, lp] : per) one.append(py::make_tuple(id, lp));
                   lps.append(one);
                 }
                 d["logprobs"] = lps;
               }
               d["finished"] = r.finished;
               d["finish_reason"] = r.finish_reason.empty() ? py::object(py::none())
                                                            : py::object(py::str(r.finish_reason));
               d["stop_token_id"] = r.stop_token_id >= 0 ? py::object(py::int_(r.stop_token_id))
                                                         : py::object(py::none());
               d["num_prompt_tokens"] = r.num_prompt_tokens;
               d["num_generated_tokens"] = r.num_generated_tokens;
               d["cached_tokens"] = r.num_cached_tokens;
               if (!r.error.empty()) d["error"] = r.error;
               out.append(d);
             }
             return out;
           })
      .def("stats",
           [](Engine& e) {
             py::list out;
             for (auto& s : e.drain_stats()) {
               py::dict d;
               d["iter"] = s.iter;
               d["num_active_requests"] = s.num_active;
               d["num_waiting_requests"] = s.num_waiting;
               d["num_ctx_tokens"] = s.num_ctx_tokens;
               d["num_gen_tokens"] = s.num_gen_tokens;
               d["iter_latency_ms"] = s.iter_latency_ms;
               d["free_kv_pages"] = s.free_pages;
               d["total_kv_pages"] = s.total_pages;
               d["tokens_per_page"] = k::kMlaBlock;
               d["num_draft_tokens"] = s.num_draft_tokens;
               d["num_accepted_draft_tokens"] = s.num_accepted_tokens;
               d["timestamp_us"] = s.timestamp_us;
               // trtllm /metrics sub-records (camel-cased by the server)
               py::dict kv;
               kv["max_num_blocks"] = s.total_pages;
               kv["free_num_blocks"] = s.free_pages;
               kv["used_num_blocks"] = s.total_pages - s.free_pages;
               kv["tokens_per_block"] = k::kMlaBlock;
               kv["alloc_total_blocks"] = s.alloc_new_pages + s.reused_pages;
               kv["alloc_new_blocks"] = s.alloc_new_pages;
               kv["reused_blocks"] = s.reused_pages;
               kv["missed_blocks"] = s.missed_pages;
               const int64_t looked = s.reused_pages + s.missed_pages;
               kv["cache_hit_rate"] = looked > 0 ? (double)s.reused_pages / looked : 0.0;
               d["kv_cache_stats"] = kv;
               // host tier traffic of the step (trtllm kvCacheIterationStats, summed over GPUs)
               py::dict kvi, w;
               w["iter_offload_blocks"] = s.iter_offload_blocks;
               w["iter_onboard_blocks"] = s.iter_onboard_blocks;
               w["iter_offload_bytes"] = s.iter_offload_bytes;
               w["iter_onboard_bytes"] = s.iter_onboard_bytes;
               kvi["0"] = w;
               d["kv_cache_iteration_stats"] = kvi;
               py::dict ifb;
               ifb["num_scheduled_requests"] = s.num_ctx_requests + s.num_gen_requests;
               ifb["num_context_requests"] = s.num_ctx_requests;
               ifb["num_gen_requests"] = s.num_gen_requests;
               ifb["num_ctx_tokens"] = s.num_ctx_tokens;
               d["inflight_batching_stats"] = ifb;
               d["sched_ms"] = s.sched_ms;
               d["post_ms"] = s.post_ms;
               if (!s.dp_ranks.empty()) {
                 py::list ranks;
                 for (const auto& r : s.dp_ranks) {
                   py::dict rd;
                   rd["gen_requests"] = r.gen_requests;
                   rd["ctx_tokens"] = r.ctx_tokens;
                   rd["ctx_requests"] = r.ctx_requests;
                   rd["graph_batch"] = r.graph_batch;
                   rd["tokens"] = r.tokens;
                   rd["gen_ctx_sum"] = r.gen_ctx_sum;
                   rd["gen_ctx_max"] = r.gen_ctx_max;
                   ranks.append(rd);
                 }
                 d["dp_ranks"] = ranks;
               }
               out.append(d);
             }
             return out;
           })
      .def("shutdown", &Engine::shutdown, py::call_guard<py::gil_scoped_release>());
}
