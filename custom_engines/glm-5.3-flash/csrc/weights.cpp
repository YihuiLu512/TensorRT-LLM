#include "weights.h"

#include <algorithm>
#include <cstring>

#include "kernels/kernels.h"
#include "kernels/nvfp4.h"

namespace glm {

namespace {
const std::string kPre = "model.language_model.";

inline float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// round to nearest even (the NVFP4 checkpoint's F32 KDA conv weights are bf16 values: exact)
inline uint16_t f32_to_bf16_bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;  // NaN
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
}  // namespace

WeightLoader::WeightLoader(const Checkpoint& ck, const ModelConfig& cfg, ParallelConfig pc,
                           int device, bool load_mtp, std::vector<void*>& allocs)
    : ck_(ck), cfg_(cfg), pc_(pc), device_(device), load_mtp_(load_mtp), allocs_(allocs) {
  CUDA_CHECK(cudaSetDevice(device_));
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  for (int i = 0; i < 2; ++i) {
    CUDA_CHECK(cudaMallocHost(&stage_[i], kStageBytes));
    CUDA_CHECK(cudaEventCreateWithFlags(&stage_ev_[i], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(stage_ev_[i], stream_));
  }
}

WeightLoader::~WeightLoader() {
  cudaStreamSynchronize(stream_);
  for (int i = 0; i < 2; ++i) {
    cudaFreeHost(stage_[i]);
    cudaEventDestroy(stage_ev_[i]);
  }
  cudaStreamDestroy(stream_);
}

template <typename T>
T* WeightLoader::alloc(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  allocs_.push_back(p);
  bytes_ += n * sizeof(T);
  return static_cast<T*>(p);
}

void WeightLoader::flush() { CUDA_CHECK(cudaStreamSynchronize(stream_)); }

void WeightLoader::upload(const std::string& name, void* dst, DType dst_dtype, int64_t r0,
                          int64_t r1, int64_t c0, int64_t c1) {
  const auto& ti = ck_.info(name);
  const int64_t rows = ti.dim0(), cols = ti.row_elems();
  if (r1 < 0) r1 = rows;
  if (c1 < 0) c1 = cols;
  CHECK(r0 >= 0 && r1 <= rows && r0 < r1 && c0 >= 0 && c1 <= cols && c0 < c1,
        "bad slice of " + name);
  const bool convert = dst_dtype != ti.dtype;
  CHECK(!convert || (ti.dtype == DType::kBF16 && dst_dtype == DType::kF32) ||
            (ti.dtype == DType::kF32 && dst_dtype == DType::kBF16),
        "unsupported conversion for " + name);
  const size_t esz = dtype_size(ti.dtype), osz = dtype_size(dst_dtype);
  const int64_t ncols = c1 - c0;
  const size_t row_out = ncols * osz;
  CHECK(row_out <= kStageBytes, "row too large " + name);
  const uint8_t* src = ck_.data(name);
  const int64_t rows_per_chunk = std::max<int64_t>(1, kStageBytes / row_out);
  for (int64_t r = r0; r < r1; r += rows_per_chunk) {
    const int64_t re = std::min(r1, r + rows_per_chunk);
    CUDA_CHECK(cudaEventSynchronize(stage_ev_[stage_idx_]));
    uint8_t* st = static_cast<uint8_t*>(stage_[stage_idx_]);
    if (!convert && c0 == 0 && c1 == cols) {
      memcpy(st, src + r * cols * esz, (re - r) * row_out);
    } else {
      for (int64_t i = r; i < re; ++i) {
        const uint8_t* srow = src + (i * cols + c0) * esz;
        uint8_t* drow = st + (i - r) * row_out;
        if (!convert) {
          memcpy(drow, srow, ncols * esz);
        } else if (ti.dtype == DType::kBF16) {
          const uint16_t* s16 = reinterpret_cast<const uint16_t*>(srow);
          float* d32 = reinterpret_cast<float*>(drow);
          for (int64_t j = 0; j < ncols; ++j) d32[j] = bf16_bits_to_f32(s16[j]);
        } else {
          const float* s32 = reinterpret_cast<const float*>(srow);
          uint16_t* d16 = reinterpret_cast<uint16_t*>(drow);
          for (int64_t j = 0; j < ncols; ++j) d16[j] = f32_to_bf16_bits(s32[j]);
        }
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(dst) + (r - r0) * row_out, st,
                               (re - r) * row_out, cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaEventRecord(stage_ev_[stage_idx_], stream_));
    stage_idx_ ^= 1;
  }
}

bf16* WeightLoader::load_bf16(const std::string& name) {
  const auto& ti = ck_.info(name);
  CHECK(ti.dtype == DType::kBF16, name + " is not bf16");
  bf16* p = alloc<bf16>(ti.numel());
  upload(name, p, DType::kBF16);
  return p;
}

float* WeightLoader::load_f32(const std::string& name) {
  const auto& ti = ck_.info(name);
  float* p = alloc<float>(ti.numel());
  upload(name, p, DType::kF32);
  return p;
}

void WeightLoader::load_fp8_rows(const std::string& prefix, fp8* w, float* s, int64_t r0,
                                 int64_t r1, int64_t c0, int64_t c1) {
  const auto& wi = ck_.info(prefix + ".weight");
  CHECK(wi.dtype == DType::kF8E4M3, prefix + " is not fp8");
  if (r1 < 0) r1 = wi.shape[0];
  if (c1 < 0) c1 = wi.shape[1];
  CHECK(r0 % 128 == 0 && c0 % 128 == 0, "fp8 slice must be block aligned: " + prefix);
  upload(prefix + ".weight", w, DType::kF8E4M3, r0, r1, c0, c1);
  upload(prefix + ".weight_scale_inv", s, DType::kF32, r0 / 128, cdiv(r1, 128), c0 / 128,
         cdiv(c1, 128));
}

Fp8W WeightLoader::load_fp8(const std::string& prefix, int64_t r0, int64_t r1, int64_t c0,
                            int64_t c1) {
  const auto& wi = ck_.info(prefix + ".weight");
  if (r1 < 0) r1 = wi.shape[0];
  if (c1 < 0) c1 = wi.shape[1];
  Fp8W out;
  out.n = r1 - r0;
  out.k = c1 - c0;
  out.w = alloc<fp8>((size_t)out.n * out.k);
  out.s = alloc<float>(cdiv(out.n, 128) * cdiv(out.k, 128));
  load_fp8_rows(prefix, out.w, out.s, r0, r1, c0, c1);
  return out;
}

float WeightLoader::load_scalar(const std::string& name) {
  const auto& ti = ck_.info(name);
  CHECK(ti.dtype == DType::kF32 && ti.numel() == 1, name + " is not an f32 scalar");
  float v;
  memcpy(&v, ck_.data(name), 4);
  return v;
}

WFmt WeightLoader::fmt_of(const std::string& prefix) const {
  const auto& ti = ck_.info(prefix + ".weight");
  if (ti.dtype == DType::kF8E4M3) return WFmt::kFp8;
  if (ti.dtype == DType::kU8) {
    CHECK(ck_.has(prefix + ".weight_scale") && ck_.has(prefix + ".weight_scale_2") &&
              ck_.has(prefix + ".input_scale"),
          prefix + ": packed weights without NVFP4 scales");
    return WFmt::kNvfp4;
  }
  CHECK(ti.dtype == DType::kBF16, prefix + ": unsupported weight dtype");
  return WFmt::kBf16;
}

std::pair<float, float> WeightLoader::load_fp4_rows(const std::string& prefix, uint8_t* w,
                                                    uint8_t* sf, int dst_row, int64_t r0,
                                                    int64_t r1, int64_t c0, int64_t c1) {
  const auto& wi = ck_.info(prefix + ".weight");
  CHECK(wi.dtype == DType::kU8, prefix + " is not NVFP4");
  if (r1 < 0) r1 = wi.shape[0];
  if (c1 < 0) c1 = wi.shape[1] * 2;
  const int64_t k = c1 - c0, nb = k / 16;
  CHECK(c0 % 64 == 0 && k % 64 == 0 && dst_row % 128 == 0, "nvfp4 slice alignment: " + prefix);
  upload(prefix + ".weight", w, DType::kU8, r0, r1, c0 / 2, c1 / 2);
  const auto& si = ck_.info(prefix + ".weight_scale");
  CHECK(si.dtype == DType::kF8E4M3 && si.shape.size() == 2 && si.shape[0] == wi.shape[0] &&
            si.shape[1] * 16 == wi.shape[1] * 2,
        "nvfp4 scale shape: " + prefix);
  const int64_t ld = si.shape[1], rows = r1 - r0;
  const uint8_t* src = ck_.data(prefix + ".weight_scale");
  std::vector<uint8_t> h(k::nvfp4_sf_bytes((int)rows, (int)k), 0);
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t b = 0; b < nb; ++b)
      h[k::nvfp4_sf_off((int)r, (int)b, (int)k)] = src[(r0 + r) * ld + c0 / 16 + b];
  flush();  // (the staging ring) then a synchronous copy of the swizzled scales
  CUDA_CHECK(cudaMemcpy(sf + k::nvfp4_sf_off(dst_row, 0, (int)k), h.data(), h.size(),
                        cudaMemcpyHostToDevice));
  return {load_scalar(prefix + ".weight_scale_2"), load_scalar(prefix + ".input_scale")};
}

std::pair<float, float> WeightLoader::load_fp4_il(const std::string& prefix, uint8_t* w,
                                                  uint8_t* sf_host, int il, int64_t r0,
                                                  int64_t r1) {
  const auto& wi = ck_.info(prefix + ".weight");
  CHECK(wi.dtype == DType::kU8, prefix + " is not NVFP4");
  const int64_t K = wi.shape[1] * 2, nb = K / 16, rows = r1 - r0;
  CHECK(rows % 64 == 0 && K % 64 == 0, "nvfp4 interleave alignment: " + prefix);
  for (int64_t c = 0; c < rows / 64; ++c)
    upload(prefix + ".weight", w + (size_t)(c * 128 + il) * (K / 2), DType::kU8, r0 + c * 64,
           r0 + c * 64 + 64);
  const auto& si = ck_.info(prefix + ".weight_scale");
  CHECK(si.dtype == DType::kF8E4M3 && si.shape[1] == nb, "nvfp4 scale shape: " + prefix);
  const uint8_t* src = ck_.data(prefix + ".weight_scale");
  for (int64_t i = 0; i < rows; ++i) {
    const int d = (int)((i / 64) * 128 + il + i % 64);
    for (int64_t b = 0; b < nb; ++b)
      sf_host[k::nvfp4_sf_off(d, (int)b, (int)K)] = src[(r0 + i) * nb + b];
  }
  return {load_scalar(prefix + ".weight_scale_2"), load_scalar(prefix + ".input_scale")};
}

void WeightLoader::upload_il(const std::string& name, bf16* w, int il, int64_t r0, int64_t r1) {
  const int64_t K = ck_.info(name).row_elems();
  CHECK((r1 - r0) % 64 == 0, "bf16 interleave alignment: " + name);
  for (int64_t c = 0; c < (r1 - r0) / 64; ++c)
    upload(name, w + (size_t)(c * 128 + il) * K, DType::kBF16, r0 + c * 64, r0 + c * 64 + 64);
}

HcW WeightLoader::load_hc(const std::string& prefix) {
  HcW h;
  h.fn = load_bf16(prefix + "_fn");
  h.base = load_f32(prefix + "_base");
  h.scale = load_f32(prefix + "_scale");
  return h;
}

KdaW WeightLoader::load_kda(const std::string& p) {
  const int tp = pc_.attn_tp(), r = pc_.attn_rank();
  const int H = cfg_.kda_heads, D = cfg_.kda_head_dim, W = cfg_.kda_conv;
  CHECK(H % tp == 0, "kda heads not divisible by tp");
  const int Hl = H / tp, HD = Hl * D, hidden = cfg_.hidden;
  KdaW k;
  k.in_proj.n = 3 * HD + Hl + 2 * D;
  k.in_proj.k = hidden;
  k.in_proj.w = alloc<bf16>((size_t)k.in_proj.n * hidden);
  bf16* dst = k.in_proj.w;
  upload(p + "q_proj.weight", dst, DType::kBF16, r * HD, (r + 1) * HD);
  dst += (size_t)HD * hidden;
  upload(p + "k_proj.weight", dst, DType::kBF16, r * HD, (r + 1) * HD);
  dst += (size_t)HD * hidden;
  upload(p + "v_proj.weight", dst, DType::kBF16, r * HD, (r + 1) * HD);
  dst += (size_t)HD * hidden;
  upload(p + "b_proj.weight", dst, DType::kBF16, r * Hl, (r + 1) * Hl);
  dst += (size_t)Hl * hidden;
  upload(p + "f_a_proj.weight", dst, DType::kBF16);
  dst += (size_t)D * hidden;
  upload(p + "g_a_proj.weight", dst, DType::kBF16);
  k.f_b = {alloc<bf16>((size_t)HD * D), HD, D};
  upload(p + "f_b_proj.weight", k.f_b.w, DType::kBF16, r * HD, (r + 1) * HD);
  k.g_b = {alloc<bf16>((size_t)HD * D), HD, D};
  upload(p + "g_b_proj.weight", k.g_b.w, DType::kBF16, r * HD, (r + 1) * HD);
  k.conv = alloc<bf16>((size_t)3 * HD * W);
  upload(p + "q_conv1d.weight", k.conv, DType::kBF16, r * HD, (r + 1) * HD);
  upload(p + "k_conv1d.weight", k.conv + (size_t)HD * W, DType::kBF16, r * HD, (r + 1) * HD);
  upload(p + "v_conv1d.weight", k.conv + (size_t)2 * HD * W, DType::kBF16, r * HD,
         (r + 1) * HD);
  k.a_log = alloc<float>(Hl);
  upload(p + "A_log", k.a_log, DType::kF32, r * Hl, (r + 1) * Hl);
  k.dt_bias = alloc<float>(HD);
  upload(p + "dt_bias", k.dt_bias, DType::kF32, r * HD, (r + 1) * HD);
  k.o_norm = load_bf16(p + "o_norm.weight");
  k.o_proj = {alloc<bf16>((size_t)hidden * HD), hidden, HD};
  upload(p + "o_proj.weight", k.o_proj.w, DType::kBF16, 0, -1, r * HD, (r + 1) * HD);
  return k;
}

MlaW WeightLoader::load_mla(const std::string& p) {
  const int tp = pc_.attn_tp(), r = pc_.attn_rank();
  const int H = cfg_.num_heads, hidden = cfg_.hidden;
  CHECK(H % tp == 0, "mla heads not divisible by tp");
  const int Hl = H / tp, nope = cfg_.qk_nope, vh = cfg_.v_head, lora = cfg_.kv_lora;
  MlaW m;
  // (GLM_MLA_TS, tensor parallelism: every head's absorb weights for the token-split prefill
  // attention, ~25 MB per MLA layer more per rank; the rank's own heads are a slice of them;
  // GLM_MLA_TS_QB: every head's q_b too, ~38 MB more, so the rank's rows need no q exchange)
  static const bool ts = [] {
    const char* e = getenv("GLM_MLA_TS");
    return !(e && e[0] == '0');
  }();
  static const bool ts_qb = [] {
    const char* e = getenv("GLM_MLA_TS_QB");
    return !(e && e[0] == '0');
  }();
  // (GLM_MLA_TS_OPROJ: every head's o_proj too, ~134 MB more per MLA layer: the rows' owner
  // applies it, so the sublayer's output needs neither the exchange back nor a reduce-scatter)
  static const bool ts_oproj = [] {
    const char* e = getenv("GLM_MLA_TS_OPROJ");
    return !(e && e[0] == '0');
  }();
  const bool all = ts && tp > 1;
  m.fmt = fmt_of(p + "q_a_proj");
  if (m.fmt == WFmt::kBf16) {  // (NVFP4 checkpoint: attention left unquantized)
    CHECK(fmt_of(p + "kv_a_proj_with_mqa") == WFmt::kBf16 && fmt_of(p + "q_b_proj") == WFmt::kBf16 &&
              fmt_of(p + "o_proj") == WFmt::kBf16,
          "mixed MLA projection formats: " + p);
    m.qkv_a16 = {alloc<bf16>((size_t)(cfg_.q_lora + lora) * hidden), cfg_.q_lora + lora, hidden};
    upload(p + "q_a_proj.weight", m.qkv_a16.w, DType::kBF16);
    upload(p + "kv_a_proj_with_mqa.weight", m.qkv_a16.w + (size_t)cfg_.q_lora * hidden,
           DType::kBF16);
    if (all && ts_qb) {
      m.q_b16_all = alloc<bf16>((size_t)H * nope * cfg_.q_lora);
      upload(p + "q_b_proj.weight", m.q_b16_all, DType::kBF16);
      m.q_b16 = {m.q_b16_all + (size_t)r * Hl * nope * cfg_.q_lora, Hl * nope, cfg_.q_lora};
    } else {
      m.q_b16 = {alloc<bf16>((size_t)Hl * nope * cfg_.q_lora), Hl * nope, cfg_.q_lora};
      upload(p + "q_b_proj.weight", m.q_b16.w, DType::kBF16, r * Hl * nope, (r + 1) * Hl * nope);
    }
    m.o_proj16 = {alloc<bf16>((size_t)hidden * Hl * vh), hidden, Hl * vh};
    upload(p + "o_proj.weight", m.o_proj16.w, DType::kBF16, 0, -1, r * Hl * vh, (r + 1) * Hl * vh);
    if (all && ts_qb && ts_oproj) {
      m.o_proj16_all = alloc<bf16>((size_t)hidden * H * vh);
      upload(p + "o_proj.weight", m.o_proj16_all, DType::kBF16);
    }
  } else {
    CHECK(m.fmt == WFmt::kFp8, "MLA projections: FP8 or BF16 expected: " + p);
    m.qkv_a.n = cfg_.q_lora + lora;
    m.qkv_a.k = hidden;
    m.qkv_a.w = alloc<fp8>((size_t)m.qkv_a.n * hidden);
    m.qkv_a.s = alloc<float>(cdiv(m.qkv_a.n, 128) * cdiv(hidden, 128));
    load_fp8_rows(p + "q_a_proj", m.qkv_a.w, m.qkv_a.s, 0, -1);
    load_fp8_rows(p + "kv_a_proj_with_mqa", m.qkv_a.w + (size_t)cfg_.q_lora * hidden,
                  m.qkv_a.s + (cfg_.q_lora / 128) * cdiv(hidden, 128), 0, -1);
    m.q_b = load_fp8(p + "q_b_proj", r * Hl * nope, (r + 1) * Hl * nope);
    m.o_proj = load_fp8(p + "o_proj", 0, -1, r * Hl * vh, (r + 1) * Hl * vh);
  }
  m.q_a_norm = load_bf16(p + "q_a_layernorm.weight");
  m.kv_a_norm = load_bf16(p + "kv_a_layernorm.weight");
  const int h0 = all ? 0 : r * Hl, nh = all ? H : Hl;
  bf16* kc = alloc<bf16>((size_t)nh * nope * lora);
  bf16* vc = alloc<bf16>((size_t)nh * vh * lora);
  for (int h = 0; h < nh; ++h) {
    const int64_t base = (int64_t)(h0 + h) * (nope + vh);
    upload(p + "kv_b_proj.weight", kc + (size_t)h * nope * lora, DType::kBF16, base, base + nope);
    upload(p + "kv_b_proj.weight", vc + (size_t)h * vh * lora, DType::kBF16, base + nope,
           base + nope + vh);
  }
  m.w_kc = all ? kc + (size_t)r * Hl * nope * lora : kc;
  m.w_vc = all ? vc + (size_t)r * Hl * vh * lora : vc;
  if (all) {
    m.w_kc_all = kc;
    m.w_vc_all = vc;
  }
  // this rank's heads of w_kc as [kv_lora rows][nope] per head: the decode absorb runs as a
  // head-batched GEMV (W rows = output columns), see ModelRunner::head_gemv
  m.w_kcT = alloc<bf16>((size_t)Hl * nope * lora);
  k::transpose_bf16(m.w_kcT, m.w_kc, nope, lora, Hl, stream_);
  const std::string ip = p + "indexer.";
  const int ihd = cfg_.idx_head_dim, ih = cfg_.idx_heads;
  m.idx_wq = {load_bf16(ip + "wq_b.weight"), ih * ihd, cfg_.q_lora};
  m.idx_kgw.n = 2 * ihd + ih;
  m.idx_kgw.k = hidden;
  m.idx_kgw.w = alloc<bf16>((size_t)m.idx_kgw.n * hidden);
  upload(ip + "wk.weight", m.idx_kgw.w, DType::kBF16);
  upload(ip + "index_kpool_compress_gate", m.idx_kgw.w + (size_t)ihd * hidden, DType::kBF16);
  upload(ip + "weights_proj.weight", m.idx_kgw.w + (size_t)2 * ihd * hidden, DType::kBF16);
  m.idx_kn_w = load_bf16(ip + "k_norm.weight");
  m.idx_kn_b = load_bf16(ip + "k_norm.bias");
  m.idx_ape = load_bf16(ip + "index_kpool_compress_ape");
  return m;
}

MlpW WeightLoader::load_mlp(const std::string& p, int inter) {
  // dense MLP layers follow the attention layout (replicated with attention DP)
  const int tp = pc_.attn_tp(), r = pc_.attn_rank(), hidden = cfg_.hidden;
  CHECK(inter % (tp * 128) == 0, "mlp intermediate not block-divisible by tp");
  const int Il = inter / tp;
  MlpW m;
  m.inter_local = Il;
  m.fmt = fmt_of(p + "gate_proj");
  if (m.fmt == WFmt::kNvfp4) {
    Fp4W& gu = m.gate_up4;
    gu.n = 2 * Il;
    gu.k = hidden;
    gu.w = alloc<uint8_t>((size_t)gu.n * hidden / 2);
    gu.sf = alloc<uint8_t>(k::nvfp4_sf_bytes(gu.n, hidden));
    // gate / up rows interleaved by 64 (a row permutation: the experts' w13 layout, so the fused
    // decode kernel takes the MLP as one expert; the GEMM path's SwiGLU reads the interleave)
    std::vector<uint8_t> hs(k::nvfp4_sf_bytes(gu.n, hidden), 0);
    const auto g = load_fp4_il(p + "gate_proj", gu.w, hs.data(), 0, r * Il, (r + 1) * Il);
    const auto u = load_fp4_il(p + "up_proj", gu.w, hs.data(), 64, r * Il, (r + 1) * Il);
    flush();
    CUDA_CHECK(cudaMemcpy(gu.sf, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    CHECK(g == u, "dense MLP gate / up NVFP4 global scales differ: " + p);
    gu.alpha = g.second * g.first;
    gu.gs = g.second;
    Fp4W& dn = m.down4;
    dn.n = hidden;
    dn.k = Il;
    dn.w = alloc<uint8_t>((size_t)hidden * Il / 2);
    dn.sf = alloc<uint8_t>(k::nvfp4_sf_bytes(hidden, Il));
    const auto d = load_fp4_rows(p + "down_proj", dn.w, dn.sf, 0, 0, -1, r * Il, (r + 1) * Il);
    dn.alpha = d.second * d.first;
    dn.gs = d.second;
    m.alpha4 = alloc<float>(2);
    const float al[2] = {gu.alpha, dn.alpha};
    CUDA_CHECK(cudaMemcpy(m.alpha4, al, sizeof(al), cudaMemcpyHostToDevice));
    return m;
  }
  CHECK(m.fmt == WFmt::kFp8, "dense MLP: FP8 or NVFP4 expected: " + p);
  m.gate_up.n = 2 * Il;
  m.gate_up.k = hidden;
  m.gate_up.w = alloc<fp8>((size_t)2 * Il * hidden);
  m.gate_up.s = alloc<float>((2 * Il / 128) * cdiv(hidden, 128));
  load_fp8_rows(p + "gate_proj", m.gate_up.w, m.gate_up.s, r * Il, (r + 1) * Il);
  load_fp8_rows(p + "up_proj", m.gate_up.w + (size_t)Il * hidden,
                m.gate_up.s + (Il / 128) * cdiv(hidden, 128), r * Il, (r + 1) * Il);
  m.down = load_fp8(p + "down_proj", 0, -1, r * Il, (r + 1) * Il);
  return m;
}

MoeW WeightLoader::load_moe(const std::string& p) {
  const int hidden = cfg_.hidden, E = cfg_.n_experts;
  const int mtp = pc_.moe_tp, r = pc_.moe_tp_rank(), ep = pc_.moe_ep;
  MoeW m;
  m.router = load_bf16(p + "gate.weight");
  m.bias = load_f32(p + "gate.e_score_correction_bias");
  CHECK(cfg_.n_shared == 1, "shared expert merge expects one shared expert");
  CHECK(E % ep == 0, "number of experts not divisible by moe_expert_parallel_size");
  const int I = cfg_.moe_inter;
  CHECK(I % (mtp * 128) == 0, "moe intermediate not block-divisible by moe_tensor_parallel_size");
  const int Il = I / mtp;
  m.inter_local = Il;
  m.num_experts = E;
  m.local.E = E;
  m.local.n = E / ep;
  m.local.lo = pc_.moe_ep_rank() * m.local.n;
  m.local.ep = ep;
  m.local.ep_rank = pc_.moe_ep_rank();
  m.fmt = fmt_of(p + "experts." + std::to_string(m.local.lo) + ".gate_proj");
  if (m.fmt != WFmt::kFp8) {
    if (m.fmt == WFmt::kNvfp4)
      load_moe_fp4(p, m, Il);
    else
      load_moe_bf16(p, m, Il);
    // the shared expert: BF16, split over the ranks with tensor parallelism
    CHECK(fmt_of(p + "shared_experts.gate_proj") == WFmt::kBf16,
          "separate shared expert must be BF16: " + p);
    const int atp = pc_.attn_tp(), ar = pc_.attn_rank();
    CHECK(I % (atp * 64) == 0, "shared expert intermediate not divisible");
    const int Ils = I / atp;
    m.sh_inter = Ils;
    // (gate / up rows interleaved by 64: the fused decode kernel's 128-row tiles)
    m.sh_gate_up = {alloc<bf16>((size_t)2 * Ils * hidden), 2 * Ils, hidden};
    upload_il(p + "shared_experts.gate_proj.weight", m.sh_gate_up.w, 0, ar * Ils, (ar + 1) * Ils);
    upload_il(p + "shared_experts.up_proj.weight", m.sh_gate_up.w, 64, ar * Ils, (ar + 1) * Ils);
    m.sh_down = {alloc<bf16>((size_t)hidden * Ils), hidden, Ils};
    upload(p + "shared_experts.down_proj.weight", m.sh_down.w, DType::kBF16, 0, -1, ar * Ils,
           (ar + 1) * Ils);
    return m;
  }
  const int G = m.local.n + 1;  // local routed experts + the shared expert
  const size_t w13_e = (size_t)2 * Il * hidden, s13_e = (size_t)(2 * Il / 128) * (hidden / 128);
  const size_t w2_e = (size_t)hidden * Il, s2_e = (size_t)(hidden / 128) * (Il / 128);
  m.w13 = alloc<fp8>(w13_e * G);
  m.s13 = alloc<float>(s13_e * G);
  m.w2 = alloc<fp8>(w2_e * G);
  m.s2 = alloc<float>(s2_e * G);
  for (int g = 0; g < G; ++g) {
    const std::string ep_name = g < m.local.n
                                    ? p + "experts." + std::to_string(m.local.lo + g) + "."
                                    : p + "shared_experts.";
    load_fp8_rows(ep_name + "gate_proj", m.w13 + g * w13_e, m.s13 + g * s13_e, r * Il,
                  (r + 1) * Il);
    load_fp8_rows(ep_name + "up_proj", m.w13 + g * w13_e + (size_t)Il * hidden,
                  m.s13 + g * s13_e + (Il / 128) * (hidden / 128), r * Il, (r + 1) * Il);
    load_fp8_rows(ep_name + "down_proj", m.w2 + g * w2_e, m.s2 + g * s2_e, 0, -1, r * Il,
                  (r + 1) * Il);
  }
  return m;
}

void WeightLoader::load_moe_fp4(const std::string& p, MoeW& m, int Il) {
  const int hidden = cfg_.hidden, n = m.local.n, r = pc_.moe_tp_rank();
  CHECK(Il % 128 == 0, "NVFP4 experts: intermediate per rank must be a multiple of 128");
  CHECK(k::kGu64 == 64, "w13 interleave");
  const size_t w13_e = (size_t)2 * Il * hidden / 2, s13_e = k::nvfp4_sf_bytes(2 * Il, hidden);
  const size_t w2_e = (size_t)hidden * Il / 2, s2_e = k::nvfp4_sf_bytes(hidden, Il);
  m.w13_4 = alloc<uint8_t>(w13_e * n);
  m.sf13 = alloc<uint8_t>(s13_e * n);
  m.w2_4 = alloc<uint8_t>(w2_e * n);
  m.sf2 = alloc<uint8_t>(s2_e * n);
  std::vector<float> a13(n), a2(n);
  std::vector<uint8_t> h13(s13_e);
  for (int g = 0; g < n; ++g) {
    const std::string e = p + "experts." + std::to_string(m.local.lo + g) + ".";
    // w13 with gate / up rows interleaved by 64: a 128-row tile = 64 features' gate and up rows
    std::fill(h13.begin(), h13.end(), 0);
    const auto gs = load_fp4_il(e + "gate_proj", m.w13_4 + g * w13_e, h13.data(), 0, r * Il,
                                (r + 1) * Il);
    const auto us = load_fp4_il(e + "up_proj", m.w13_4 + g * w13_e, h13.data(), 64, r * Il,
                                (r + 1) * Il);
    flush();
    CUDA_CHECK(cudaMemcpy(m.sf13 + g * s13_e, h13.data(), s13_e, cudaMemcpyHostToDevice));
    const auto ds = load_fp4_rows(e + "down_proj", m.w2_4 + g * w2_e, m.sf2 + g * s2_e, 0, 0, -1,
                                  r * Il, (r + 1) * Il);
    CHECK(gs == us, "expert gate / up NVFP4 global scales differ: " + e);
    if (g == 0) {
      m.gs13 = gs.second;
      m.gs2 = ds.second;
    }
    // the activations are quantized once for all experts: one input scale per layer
    CHECK(gs.second == m.gs13 && ds.second == m.gs2, "per-expert input scales differ: " + e);
    a13[g] = gs.second * gs.first;
    a2[g] = ds.second * ds.first;
  }
  m.alpha13 = alloc<float>(n);
  m.alpha2 = alloc<float>(n);
  CUDA_CHECK(cudaMemcpy(m.alpha13, a13.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(m.alpha2, a2.data(), n * sizeof(float), cudaMemcpyHostToDevice));
}

void WeightLoader::load_moe_bf16(const std::string& p, MoeW& m, int Il) {
  const int hidden = cfg_.hidden, n = m.local.n, r = pc_.moe_tp_rank();
  const size_t w13_e = (size_t)2 * Il * hidden, w2_e = (size_t)hidden * Il;
  m.w13_16 = alloc<bf16>(w13_e * n);
  m.w2_16 = alloc<bf16>(w2_e * n);
  for (int g = 0; g < n; ++g) {
    const std::string e = p + "experts." + std::to_string(m.local.lo + g) + ".";
    upload_il(e + "gate_proj.weight", m.w13_16 + g * w13_e, 0, r * Il, (r + 1) * Il);
    upload_il(e + "up_proj.weight", m.w13_16 + g * w13_e, 64, r * Il, (r + 1) * Il);
    upload(e + "down_proj.weight", m.w2_16 + g * w2_e, DType::kBF16, 0, -1, r * Il,
           (r + 1) * Il);
  }
}

ModelW WeightLoader::load() {
  CUDA_CHECK(cudaSetDevice(device_));
  ModelW mw;
  const int tp = pc_.attn_tp(), r = pc_.attn_rank();
  mw.embed = load_bf16(kPre + "embed_tokens.weight");
  mw.final_norm = load_bf16(kPre + "norm.weight");
  CHECK(cfg_.vocab % tp == 0, "vocab not divisible by tp");
  const int Vl = cfg_.vocab / tp;
  mw.lm_head = {alloc<bf16>((size_t)Vl * cfg_.hidden), Vl, cfg_.hidden};
  upload("lm_head.weight", mw.lm_head.w, DType::kBF16, (int64_t)r * Vl, (int64_t)(r + 1) * Vl);
  for (int i = 0; i < cfg_.num_layers; ++i) {
    const std::string p = kPre + "layers." + std::to_string(i) + ".";
    LayerW L;
    L.attn = cfg_.attn_types[i];
    L.moe = cfg_.moe_layer[i];
    L.hc_attn = load_hc(p + "hc_attn");
    L.hc_ffn = load_hc(p + "hc_ffn");
    L.in_norm = load_bf16(p + "input_layernorm.weight");
    L.post_norm = load_bf16(p + "post_attention_layernorm.weight");
    if (L.attn == AttnType::kKDA)
      L.kda = load_kda(p + "self_attn.");
    else
      L.mla = load_mla(p + "self_attn.");
    if (L.moe)
      L.moe_w = load_moe(p + "mlp.");
    else
      L.mlp = load_mlp(p + "mlp.", cfg_.inter);
    mw.layers.push_back(L);
    flush();
    LOG_DEBUG("rank %d loaded layer %d (%.1f GB)", pc_.rank, i, bytes_ / 1e9);
  }
  if (load_mtp_ && cfg_.num_mtp_layers > 0) {
    const std::string p = kPre + "layers." + std::to_string(cfg_.num_layers) + ".";
    MtpW& t = mw.mtp;
    t.present = true;
    t.enorm = load_bf16(p + "enorm.weight");
    t.hnorm = load_bf16(p + "hnorm.weight");
    t.eh_proj = {load_bf16(p + "eh_proj.weight"), cfg_.hidden, 2 * cfg_.hidden};
    t.in_norm = load_bf16(p + "input_layernorm.weight");
    t.post_norm = load_bf16(p + "post_attention_layernorm.weight");
    t.mla = load_mla(p + "self_attn.");
    if (mtp_moe_tp) {  // (every rank a 1 / tp slice of every expert instead of a quarter of the experts)
      const ParallelConfig keep = pc_;
      pc_.moe_tp = pc_.tp;
      pc_.moe_ep = 1;
      t.moe = load_moe(p + "mlp.");
      pc_ = keep;
    } else {
      t.moe = load_moe(p + "mlp.");
    }
    t.head_norm = load_bf16(p + "shared_head.norm.weight");
  }
  flush();
  return mw;
}

}  // namespace glm
