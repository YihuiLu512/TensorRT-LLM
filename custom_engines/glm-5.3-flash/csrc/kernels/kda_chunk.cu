// Chunked KDA prefill (gated delta rule with per-channel decay), chunk size 64.
//
// Per head, with S the [K, V] state, D_t = diag(exp(g_t)) and Gamma_t the in-chunk cumulative
// log decay (per channel):
//   S_t = (I - b_t k_t k_t^T) D_t S_{t-1} + b_t k_t v_t^T,    o_t = S_t^T q_t
// Inside a chunk starting from state S0:
//   U = (I + diag(b) L)^-1 diag(b) (V - Bk S0)      L[t,s] = sum_c k_s k_t e^{G_t - G_s} (s < t)
//                                                    Bk[t]  = k_t e^{G_t}
//   O = Qh S0 + M U                                  Qh[t]  = q_t e^{G_t}
//                                                    M[t,s] = sum_c q_t k_s e^{G_t - G_s} (s <= t)
//   S_end = diag(e^{G_C}) S0 + Kd^T U                Kd[s]  = k_s e^{G_C - G_s}
// Every exponent is a decay difference (<= 0), so nothing overflows. kda_chunk_prep computes
// W = T^-1 diag(b) Bk, U0 = T^-1 diag(b) V, Qh, Kd, M and e^{G_C} for all chunks in parallel;
// kda_chunk_scan walks each sequence's chunks with the state in registers:
//   U = U0 - W S;  O = Qh S + M U;  S = e^{G_C} * S + Kd^T U.
#include <algorithm>

#include "pdl.cuh"
#include "kda.h"
#include "reduce.cuh"

namespace glm {
namespace k {

namespace {
constexpr int kC = 64;    // chunk length
constexpr int kD = 128;   // head dim
constexpr int kThreads = 256;
constexpr int kPrepThreads = 1024;

constexpr int kDP = kD + 1;  // padded row stride: rows read with a per-lane row index
// Scratch block per (chunk, head), floats: W | U0 | Qh | Kd | M (kC x kC) | e^{G_C} (kD), then
// bf16 copies for the tensor-core state pass: W [kC][kD] and Kd^T [kD][kC].
constexpr size_t kBlkF32 = 4 * kC * kD + kC * kC + kD;
constexpr size_t kBlk = kBlkF32 + kC * kD;
struct PrepSmem {
  float q[kC][kDP];    // normalized, scaled q
  float k[kC][kDP];    // normalized k, later k * e^{G} (Bk)
  float v[kC][kDP];
  float G[kC][kDP];    // cumulative log decay
  float L[kC][kC + 1]; // L (strict lower) then the inverse T^-1
  float M[kC][kC + 1];
  float beta[kC];
};
}  // namespace

// grid (num_chunks, H). chunks[c] = {first token, number of tokens}.
__global__ void __launch_bounds__(kPrepThreads) kda_chunk_prep_kernel(
    const bf16* __restrict__ qkv, const bf16* __restrict__ beta_raw, int ld_beta,
    const bf16* __restrict__ g1, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const int2* __restrict__ chunks, float* __restrict__ scratch, int H, float lower_bound,
    float scale) {
  pdl_entry();
  extern __shared__ __align__(16) uint8_t smem_raw[];
  PrepSmem& sm = *reinterpret_cast<PrepSmem*>(smem_raw);
  const int c = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int2 ch = __ldcg(chunks + c);
  const int t0 = ch.x, n = ch.y;
  const int HD = H * kD;
  const float amp = expf(a_log[h]);
  // ---- load + gates
  for (int i = tid; i < kC * kD; i += kPrepThreads) {
    const int r = i / kD, cc = i % kD;
    float qv = 0.f, kv = 0.f, vv = 0.f, g = 0.f;
    if (r < n) {
      const size_t row = (size_t)(t0 + r) * 3 * HD + h * kD + cc;
      qv = __bfloat162float(qkv[row]);
      kv = __bfloat162float(qkv[row + HD]);
      vv = __bfloat162float(qkv[row + 2 * HD]);
      const float gr = __bfloat162float(g1[(size_t)(t0 + r) * HD + h * kD + cc]);
      g = lower_bound / (1.f + __expf(-amp * (gr + dt_bias[h * kD + cc])));
    }
    sm.q[r][cc] = qv;
    sm.k[r][cc] = kv;
    sm.v[r][cc] = vv;
    sm.G[r][cc] = g;
  }
  if (tid < kC)
    sm.beta[tid] = tid < n ? 1.f / (1.f + __expf(-__bfloat162float(
                                                   beta_raw[(size_t)(t0 + tid) * ld_beta + h])))
                           : 0.f;
  __syncthreads();
  // ---- l2-normalize q (scaled) and k per token: warp w handles tokens w, w + 8, ...
  for (int r = wid; r < kC; r += kPrepThreads / 32) {
    float qq = 0.f, kk = 0.f;
#pragma unroll
    for (int e = 0; e < kD / 32; ++e) {
      const float a = sm.q[r][lane + 32 * e], bb = sm.k[r][lane + 32 * e];
      qq += a * a;
      kk += bb * bb;
    }
    qq = warp_sum(qq);
    kk = warp_sum(kk);
    const float rq = scale / sqrtf(qq + 1e-6f), rk = 1.f / sqrtf(kk + 1e-6f);
#pragma unroll
    for (int e = 0; e < kD / 32; ++e) {
      sm.q[r][lane + 32 * e] *= rq;
      sm.k[r][lane + 32 * e] *= rk;
    }
  }
  // ---- cumulative log decay per channel
  if (tid < kD) {
    float acc = 0.f;
    for (int r = 0; r < kC; ++r) {
      acc += sm.G[r][tid];
      sm.G[r][tid] = acc;
    }
  }
  __syncthreads();
  // ---- L (s < t) and M (s <= t): threads walk the kC (kC + 1) / 2 lower-triangle pairs;
  //      the strict upper triangle is zero
  for (int i = tid; i < kC * kC; i += kPrepThreads) {
    const int t = i / kC, s = i % kC;
    if (s > t) {
      sm.L[t][s] = 0.f;
      sm.M[t][s] = 0.f;
    }
  }
  for (int i = tid; i < kC * (kC + 1) / 2; i += kPrepThreads) {
    int t = (int)((sqrtf(8.f * i + 1.f) - 1.f) * 0.5f);
    while (t * (t + 1) / 2 > i) --t;
    while ((t + 1) * (t + 2) / 2 <= i) ++t;
    const int s = i - t * (t + 1) / 2;
    float l = 0.f, m = 0.f;
#pragma unroll 8
    for (int cc = 0; cc < kD; ++cc) {
      const float e = __expf(sm.G[t][cc] - sm.G[s][cc]);
      const float ks = sm.k[s][cc] * e;
      l += ks * sm.k[t][cc];
      m += ks * sm.q[t][cc];
    }
    sm.L[t][s] = s < t ? l : 0.f;
    sm.M[t][s] = m;
  }
  __syncthreads();
  // ---- T^-1 = (I + diag(beta) L)^-1 by forward substitution, in place in L:
  //      X[t][s] = -beta_t * sum_{s <= r < t} L[t][r] X[r][s]  (s < t), X[t][t] = 1
  // Row t only reads rows r < t of X, which are final; columns are independent.
  for (int t = 0; t < kC; ++t) {
    float x = 0.f;
    const int s = tid;
    if (s < t) {
      for (int r = s; r < t; ++r) x += sm.L[t][r] * (r == s ? 1.f : sm.L[r][s]);
      x = -sm.beta[t] * x;
    }
    __syncthreads();
    if (s < t) sm.L[t][s] = x;
    __syncthreads();
  }
  // ---- outputs: W, U0 (via T^-1 diag(b)), Qh, Kd, e^{G_C}, M
  // Kd and Qh need the original k / q; write them first, then turn k into Bk = k e^{G}
  const int last0 = n > 0 ? n - 1 : 0;
  float* out = scratch + ((size_t)c * H + h) * kBlk;
  bf16* outW16 = reinterpret_cast<bf16*>(out + kBlkF32);
  bf16* outKdT16 = outW16 + kC * kD;
  for (int i = tid; i < kC * kD; i += kPrepThreads) {
    const int t = i / kD, cc = i % kD;
    out[2 * kC * kD + i] = sm.q[t][cc] * __expf(sm.G[t][cc]);
    const float kd = t < n ? sm.k[t][cc] * __expf(sm.G[last0][cc] - sm.G[t][cc]) : 0.f;
    out[3 * kC * kD + i] = kd;
    outKdT16[cc * kC + t] = __float2bfloat16(kd);
  }
  __syncthreads();
  for (int i = tid; i < kC * kD; i += kPrepThreads) {
    const int t = i / kD, cc = i % kD;
    sm.k[t][cc] *= __expf(sm.G[t][cc]);
  }
  __syncthreads();
  float* oW = out;
  float* oU = out + kC * kD;
  float* oM = out + 4 * kC * kD;
  float* oG = oM + kC * kC;
  const int last = last0;
  for (int i = tid; i < kC * kD; i += kPrepThreads) {
    const int t = i / kD, cc = i % kD;
    float w = 0.f, u = 0.f;
    for (int r = 0; r <= t; ++r) {
      const float x = (r == t ? 1.f : sm.L[t][r]) * sm.beta[r];
      w += x * sm.k[r][cc];  // Bk
      u += x * sm.v[r][cc];
    }
    oW[i] = w;
    oU[i] = u;
    outW16[i] = __float2bfloat16(w);
  }
  for (int i = tid; i < kC * kC; i += kPrepThreads) oM[i] = sm.M[i / kC][i % kC];
  if (tid < kD) oG[tid] = __expf(sm.G[last][tid]);
}

// ------------------------------------------------------------------ tensor-core pass
// The same three phases on the tensor cores, with a compact scratch block per (chunk, head):
// fp32 U0 | e^{G_C}, then bf16 W | Kd^T | Qh | M | U. After the blocks: fp32 initial states of the
// chunks that prefix-reuse snapshots need, then bf16 initial states of all chunks (output pass).
constexpr size_t kCEG = (size_t)kC * kD;           // fp32 offsets in the block
constexpr size_t kCB16 = kCEG + kD;                // start of the bf16 part
constexpr size_t kCKdT = (size_t)kC * kD;          // bf16 offsets from there
constexpr size_t kCQh = 2 * (size_t)kC * kD;
constexpr size_t kCM = 3 * (size_t)kC * kD;
constexpr size_t kCU = kCM + (size_t)kC * kC;
constexpr size_t kBlkC = kCB16 + (kCU + (size_t)kC * kD) / 2;

// Prep on the tensor cores (TF32 mma.sync, fp32 accumulation): grid (num_chunks, H), 8 warps,
// about 105 KB of shared memory (two CTAs per SM).
//  - L and M: row block a (16 rows) of the chunk uses its middle row m_a as the decay reference:
//      L[i][j] = sum_c (k_i e^{G_i - G_m}) (k_j e^{G_m - G_j}),  M likewise with q_i,
//    for every column j up to the block's end. Within the block |G_i - G_m| <= 8 * 5 (the gate's
//    lower bound), and for earlier columns e^{G_m - G_j} <= 1, so no factor overflows fp32 and
//    each product is the decayed term; the upper triangle of the diagonal block is discarded.
//  - T^-1 = (I + diag(b) L)^-1 by 16 x 16 blocks: forward substitution in the diagonal blocks,
//    then X_ab = -X_aa sum_{b <= c < a} diag(b_a) L_ac X_cb (fp32). T^-1 is kept in the lower
//    triangle of one array, L^T in its strict upper triangle.
//  - W = T^-1 diag(b) (k e^G), U0 = T^-1 diag(b) V on the tensor cores.
constexpr int kPT = 256;          // threads
constexpr int kSP = kD + 4;       // fp32 [token][channel] rows
constexpr int kHP = kD + 8;       // 16-bit [token][channel] rows
constexpr int kLP = kC + 4;       // T^-1 | L^T rows
constexpr int kYP = 17;

struct PrepTcSmem {
  float G[kC][kSP];    // cumulative log decay, later diag(b) k e^G (the B operand of W)
  __half q[kC][kHP];   // normalized q (scaled by 1 / sqrt(D) at the outputs)
  __half k[kC][kHP];   // normalized k
  float P[kC][kLP];    // T^-1 (lower triangle with its unit diagonal), L^T (strict upper)
  float Y[3][16][kYP];
  bf16 v[kC][kHP];
  float beta[kC];
};

__device__ __forceinline__ uint32_t to_tf32(float x) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(kPT, 2) kda_chunk_prep_tc_kernel(
    const bf16* __restrict__ qkv, const bf16* __restrict__ beta_raw, int ld_beta,
    const bf16* __restrict__ g1, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const int2* __restrict__ chunks, float* __restrict__ scratch, int H, float lower_bound,
    float scale) {
  pdl_entry();
  extern __shared__ __align__(16) uint8_t smem_raw[];
  PrepTcSmem& sm = *reinterpret_cast<PrepTcSmem*>(smem_raw);
  const int c = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int2 ch = __ldcg(chunks + c);
  const int t0 = ch.x, n = ch.y;
  const int HD = H * kD;
  const float amp = expf(a_log[h]);
  // ---- load q, k, v, gates (8 channels per thread; a half-warp holds one token's row)
#pragma unroll
  for (int jj = 0; jj < kC * kD / 8 / kPT; ++jj) {
    const int i = tid + kPT * jj, r = i >> 4, c8 = (i & 15) * 8;
    float qv[8], kv[8], gv[8];
    uint4 vv = make_uint4(0, 0, 0, 0);
    if (r < n) {
      const size_t row = (size_t)(t0 + r) * 3 * HD + h * kD + c8;
      const uint4 qu = *reinterpret_cast<const uint4*>(qkv + row);
      const uint4 ku = *reinterpret_cast<const uint4*>(qkv + row + HD);
      vv = *reinterpret_cast<const uint4*>(qkv + row + 2 * HD);
      const uint4 gu = *reinterpret_cast<const uint4*>(g1 + (size_t)(t0 + r) * HD + h * kD + c8);
      const bf16* qh = reinterpret_cast<const bf16*>(&qu);
      const bf16* kh = reinterpret_cast<const bf16*>(&ku);
      const bf16* gh = reinterpret_cast<const bf16*>(&gu);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        qv[e] = __bfloat162float(qh[e]);
        kv[e] = __bfloat162float(kh[e]);
        const float gr = __bfloat162float(gh[e]);
        gv[e] = lower_bound / (1.f + __expf(-amp * (gr + dt_bias[h * kD + c8 + e])));
      }
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) qv[e] = kv[e] = gv[e] = 0.f;
    }
    float qq = 0.f, kk = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      qq += qv[e] * qv[e];
      kk += kv[e] * kv[e];
    }
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
      qq += __shfl_xor_sync(0xffffffff, qq, o);
      kk += __shfl_xor_sync(0xffffffff, kk, o);
    }
    const float rq = 1.f / sqrtf(qq + 1e-6f), rk = 1.f / sqrtf(kk + 1e-6f);
    __half2 qh2[4], kh2[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      qh2[e] = __floats2half2_rn(qv[2 * e] * rq, qv[2 * e + 1] * rq);
      kh2[e] = __floats2half2_rn(kv[2 * e] * rk, kv[2 * e + 1] * rk);
    }
    *reinterpret_cast<uint4*>(&sm.q[r][c8]) = *reinterpret_cast<const uint4*>(qh2);
    *reinterpret_cast<uint4*>(&sm.k[r][c8]) = *reinterpret_cast<const uint4*>(kh2);
    *reinterpret_cast<float4*>(&sm.G[r][c8]) = make_float4(gv[0], gv[1], gv[2], gv[3]);
    *reinterpret_cast<float4*>(&sm.G[r][c8 + 4]) = make_float4(gv[4], gv[5], gv[6], gv[7]);
    *reinterpret_cast<uint4*>(&sm.v[r][c8]) = vv;
  }
  if (tid < kC)
    sm.beta[tid] = tid < n ? 1.f / (1.f + __expf(-__bfloat162float(
                                                   beta_raw[(size_t)(t0 + tid) * ld_beta + h])))
                           : 0.f;
  __syncthreads();
  // ---- cumulative log decay per channel: two halves of 32 rows, then the second half's offset
  {
    const int cc = tid & (kD - 1), r0 = (tid >> 7) * (kC / 2);
    float acc = 0.f;
    for (int r = r0; r < r0 + kC / 2; ++r) {
      acc += sm.G[r][cc];
      sm.G[r][cc] = acc;
    }
  }
  __syncthreads();
  if (tid >= kD) {
    const int cc = tid - kD;
    const float base = sm.G[kC / 2 - 1][cc];
    for (int r = kC / 2; r < kC; ++r) sm.G[r][cc] += base;
  }
  __syncthreads();
  float* blk = scratch + ((size_t)c * H + h) * kBlkC;
  bf16* blk16 = reinterpret_cast<bf16*>(blk + kCB16);
  // ---- L and M: warp w -> row block a = w / 2, n-tiles (8 columns) w % 2, w % 2 + 2, ... of the
  //      block's 2 (a + 1); reference row m = 16 a + 8. L^T goes to P's upper triangle, M
  //      (scaled, bf16) straight to the output with zeros past the block
  {
    const int a = warp >> 1, par = warp & 1, m = 16 * a + 8, ra = 16 * a + g;
    float accL[4][4], accM[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) accL[i][e] = accM[i][e] = 0.f;
#pragma unroll 2
    for (int ks = 0; ks < kD / 8; ++ks) {
      const int k0 = ks * 8;
      const float gm0 = sm.G[m][k0 + t], gm1 = sm.G[m][k0 + t + 4];
      const float e00 = __expf(sm.G[ra][k0 + t] - gm0), e10 = __expf(sm.G[ra + 8][k0 + t] - gm0);
      const float e01 = __expf(sm.G[ra][k0 + t + 4] - gm1);
      const float e11 = __expf(sm.G[ra + 8][k0 + t + 4] - gm1);
      const uint32_t ka[4] = {to_tf32(__half2float(sm.k[ra][k0 + t]) * e00),
                              to_tf32(__half2float(sm.k[ra + 8][k0 + t]) * e10),
                              to_tf32(__half2float(sm.k[ra][k0 + t + 4]) * e01),
                              to_tf32(__half2float(sm.k[ra + 8][k0 + t + 4]) * e11)};
      const uint32_t qa[4] = {to_tf32(__half2float(sm.q[ra][k0 + t]) * e00),
                              to_tf32(__half2float(sm.q[ra + 8][k0 + t]) * e10),
                              to_tf32(__half2float(sm.q[ra][k0 + t + 4]) * e01),
                              to_tf32(__half2float(sm.q[ra + 8][k0 + t + 4]) * e11)};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i > a) break;
        const int rb = (par + 2 * i) * 8 + g;
        const uint32_t b0 =
            to_tf32(__half2float(sm.k[rb][k0 + t]) * __expf(gm0 - sm.G[rb][k0 + t]));
        const uint32_t b1 =
            to_tf32(__half2float(sm.k[rb][k0 + t + 4]) * __expf(gm1 - sm.G[rb][k0 + t + 4]));
        mma_tf32(accL[i], ka, b0, b1);
        mma_tf32(accM[i], qa, b0, b1);
      }
    }
    bf16* oM = blk16 + kCM;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = (par + 2 * i) * 8 + 2 * t;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int row = ra + 8 * hf;
        float m0 = 0.f, m1 = 0.f;
        if (i <= a) {
          m0 = col <= row ? accM[i][2 * hf] * scale : 0.f;
          m1 = col + 1 <= row ? accM[i][2 * hf + 1] * scale : 0.f;
          if (col < row) sm.P[col][row] = accL[i][2 * hf];
          if (col + 1 < row) sm.P[col + 1][row] = accL[i][2 * hf + 1];
        }
        *reinterpret_cast<__nv_bfloat162*>(oM + row * kC + col) = __floats2bfloat162_rn(m0, m1);
      }
    }
  }
  __syncthreads();
  // ---- T^-1, diagonal blocks: warp a < 4 substitutes block a's rows (lane j: column j)
  if (warp < 4) {
    const int base = 16 * warp, j = lane & 15;
    if (lane < 16 && j == 0) sm.P[base][base] = 1.f;
    __syncwarp();
    for (int i = 1; i < 16; ++i) {
      float x = 0.f;
      if (lane < 16 && j < i) {
        for (int r = j; r < i; ++r) x += sm.P[base + r][base + i] * sm.P[base + r][base + j];
        x *= -sm.beta[base + i];
      }
      if (lane < 16 && j <= i) sm.P[base + i][base + j] = j < i ? x : 1.f;
      __syncwarp();
    }
  } else {
    // meanwhile (warps 4-7): Kd^T = (k e^{G_last - G})^T (written in its own order) and
    // e^{G_C}, then Qh = q e^G / sqrt(D), and G becomes diag(b) k e^G, the B operand of W
    const int last = n > 0 ? n - 1 : 0, tw = tid - 4 * 32;
    for (int i = tw; i < kC * kD; i += kPT - 4 * 32) {
      const int cc = i / kC, r = i % kC;
      const float kd =
          r < n ? __half2float(sm.k[r][cc]) * __expf(sm.G[last][cc] - sm.G[r][cc]) : 0.f;
      blk16[kCKdT + i] = __float2bfloat16(kd);
    }
    blk[kCEG + tw] = __expf(sm.G[last][tw]);
    asm volatile("bar.sync 1, %0;\n" ::"n"(kPT - 4 * 32));  // (G is read above, changed below)
    for (int i = tw; i < kC * kD / 2; i += kPT - 4 * 32) {
      const int r = (2 * i) / kD, cc = (2 * i) % kD;
      const float e0 = __expf(sm.G[r][cc]), e1 = __expf(sm.G[r][cc + 1]);
      *reinterpret_cast<__nv_bfloat162*>(blk16 + kCQh + 2 * i) = __floats2bfloat162_rn(
          __half2float(sm.q[r][cc]) * e0 * scale, __half2float(sm.q[r][cc + 1]) * e1 * scale);
      sm.G[r][cc] = sm.beta[r] * __half2float(sm.k[r][cc]) * e0;
      sm.G[r][cc + 1] = sm.beta[r] * __half2float(sm.k[r][cc + 1]) * e1;
    }
  }
  __syncthreads();
  // ---- T^-1, off-diagonal blocks by distance d = a - b
  for (int d = 1; d < 4; ++d) {
    const int np = 4 - d;
    for (int e = tid; e < np * 256; e += kPT) {
      const int p = e >> 8, i = (e >> 4) & 15, j = e & 15, a = d + p, b = p;
      float y = 0.f;
      for (int r = j; r < 16; ++r)  // c = b: X_bb is unit lower triangular
        y += sm.P[16 * b + r][16 * a + i] * sm.P[16 * b + r][16 * b + j];
      for (int cb = b + 1; cb < a; ++cb)
#pragma unroll
        for (int r = 0; r < 16; ++r)
          y += sm.P[16 * cb + r][16 * a + i] * sm.P[16 * cb + r][16 * b + j];
      sm.Y[p][i][j] = y * sm.beta[16 * a + i];
    }
    __syncthreads();
    for (int e = tid; e < np * 256; e += kPT) {
      const int p = e >> 8, i = (e >> 4) & 15, j = e & 15, a = d + p, b = p;
      float x = sm.Y[p][i][j];
      for (int r = 0; r < i; ++r) x += sm.P[16 * a + i][16 * a + r] * sm.Y[p][r][j];
      sm.P[16 * a + i][16 * b + j] = -x;
    }
    __syncthreads();
  }
  // ---- W = T^-1 (diag(b) k e^G), U0 = T^-1 diag(b) V: warp w -> rows [16 mt, + 16) with
  //      mt = w % 4, channels [64 nh, + 64) with nh = w / 4; T^-1 is lower triangular, so
  //      k-steps past the row block are skipped (and its upper triangle, L^T, is masked)
  {
    const int mt = warp & 3, nh = warp >> 2, rr = 16 * mt + g;
    float accW[8][4], accU[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) accW[j][e] = accU[j][e] = 0.f;
    for (int ks = 0; ks < 2 * mt + 2; ++ks) {
      const int k0 = ks * 8;
      const uint32_t xa[4] = {to_tf32(k0 + t <= rr ? sm.P[rr][k0 + t] : 0.f),
                              to_tf32(k0 + t <= rr + 8 ? sm.P[rr + 8][k0 + t] : 0.f),
                              to_tf32(k0 + t + 4 <= rr ? sm.P[rr][k0 + t + 4] : 0.f),
                              to_tf32(k0 + t + 4 <= rr + 8 ? sm.P[rr + 8][k0 + t + 4] : 0.f)};
      const float b0s = sm.beta[k0 + t], b1s = sm.beta[k0 + t + 4];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int cn = 64 * nh + 8 * j + g;
        mma_tf32(accW[j], xa, to_tf32(sm.G[k0 + t][cn]), to_tf32(sm.G[k0 + t + 4][cn]));
        mma_tf32(accU[j], xa, to_tf32(b0s * __bfloat162float(sm.v[k0 + t][cn])),
                 to_tf32(b1s * __bfloat162float(sm.v[k0 + t + 4][cn])));
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int row = rr + 8 * hf, col = 64 * nh + 8 * j + 2 * t;
        *reinterpret_cast<float2*>(blk + row * kD + col) =
            make_float2(accU[j][2 * hf], accU[j][2 * hf + 1]);
        *reinterpret_cast<__nv_bfloat162*>(blk16 + row * kD + col) =
            __floats2bfloat162_rn(accW[j][2 * hf], accW[j][2 * hf + 1]);
      }
  }
}

// Phase 2 (sequential per sequence): grid (B, H, kVG). The CTA owns state columns
// [vg*32, vg*32+32) (columns evolve independently); thread (rg, j) holds rows
// [rg*16, rg*16+16) of column vg*32 + j. Per chunk: save S (the chunk's initial state) for the
// output pass, U = U0 - W S (written back over U0), S = e^{G_C} S + Kd^T U. The next chunk's
// W / Kd / U0 are prefetched with cp.async while the current one is processed.
// Phase 3 (parallel over chunks): grid (chunks, H, kVG): O = Qh S_c + M U.
constexpr int kVG = 4;               // column groups per head
constexpr int kVC = kD / kVG;        // 32 columns per CTA
constexpr int kRG = kThreads / kVC;  // 8 row groups
constexpr int kRows = kD / kRG;      // 16 rows per thread
constexpr int kTG = 16;              // chunk rows per reduction round

struct StateSmem {
  float W[2][kC][kD];
  float Kd[2][kC][kD];
  float U[2][kC][kVC];
  float eG[2][kD];
  float part[kRG][kTG][kVC];
};

__device__ __forceinline__ void cp_async16f(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(
                   static_cast<uint32_t>(__cvta_generic_to_shared(dst))),
               "l"(src));
}

__global__ void __launch_bounds__(kThreads) kda_chunk_state_kernel(
    float* __restrict__ scratch, float* __restrict__ chunk_states,
    const int* __restrict__ seq_chunks, float* __restrict__ state, const KdaSeqMeta meta, int H) {
  pdl_entry();
  extern __shared__ __align__(16) uint8_t smem_raw[];
  StateSmem& sm = *reinterpret_cast<StateSmem*>(smem_raw);
  const int b = blockIdx.x, h = blockIdx.y, vg = blockIdx.z, tid = threadIdx.x;
  const int j = tid % kVC, rg = tid / kVC;
  const int v = vg * kVC + j;
  const int slot = meta.slots[b];
  const bool has_state = meta.has_state[b];
  float* S = state + ((size_t)slot * H + h) * kD * kD;
  float s[kRows];
#pragma unroll
  for (int kk = 0; kk < kRows; ++kk) s[kk] = has_state ? S[(rg * kRows + kk) * kD + v] : 0.f;
  const int c0 = __ldcg(seq_chunks + b), c1 = __ldcg(seq_chunks + b + 1);
  auto prefetch = [&](int c, int buf) {
    const float* src = scratch + ((size_t)c * H + h) * kBlk;  // W | U0 | Qh | Kd | M | eG
    for (int i = tid; i < kC * kD / 4; i += kThreads) {
      cp_async16f(&sm.W[buf][0][0] + 4 * i, src + 4 * i);
      cp_async16f(&sm.Kd[buf][0][0] + 4 * i, src + 3 * kC * kD + 4 * i);
    }
    for (int i = tid; i < kC * kVC / 4; i += kThreads) {
      const int t = i / (kVC / 4), q = i % (kVC / 4);
      cp_async16f(&sm.U[buf][t][4 * q], src + kC * kD + t * kD + vg * kVC + 4 * q);
    }
    for (int i = tid; i < kD / 4; i += kThreads)
      cp_async16f(&sm.eG[buf][4 * i], src + 4 * kC * kD + kC * kC + 4 * i);
    asm volatile("cp.async.commit_group;\n" ::);
  };
  if (c0 < c1) prefetch(c0, 0);
  for (int c = c0; c < c1; ++c) {
    const int buf = (c - c0) & 1;
    if (c + 1 < c1) {
      prefetch(c + 1, buf ^ 1);
      asm volatile("cp.async.wait_group 1;\n" ::);
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();
    // save the chunk's initial state for the output pass
    float* Sc = chunk_states + ((size_t)c * H + h) * kD * kD;
#pragma unroll
    for (int kk = 0; kk < kRows; ++kk) Sc[(rg * kRows + kk) * kD + v] = s[kk];
    // U = U0 - W S
    for (int t0 = 0; t0 < kC; t0 += kTG) {
      float acc[kTG];
#pragma unroll
      for (int q = 0; q < kTG; ++q) acc[q] = 0.f;
#pragma unroll
      for (int kk = 0; kk < kRows; ++kk) {
        const float sv = s[kk];
#pragma unroll
        for (int q = 0; q < kTG; ++q) acc[q] += sm.W[buf][t0 + q][rg * kRows + kk] * sv;
      }
#pragma unroll
      for (int q = 0; q < kTG; ++q) sm.part[rg][q][j] = acc[q];
      __syncthreads();
      for (int i = tid; i < kTG * kVC; i += kThreads) {
        const int q = i / kVC, jj = i % kVC;
        float sum = 0.f;
#pragma unroll
        for (int r = 0; r < kRG; ++r) sum += sm.part[r][q][jj];
        sm.U[buf][t0 + q][jj] -= sum;
      }
      __syncthreads();
    }
    // write U back over U0 (this CTA's columns) for the output pass
    float* Ug = scratch + ((size_t)c * H + h) * kBlk + kC * kD;
    for (int i = tid; i < kC * kVC; i += kThreads) {
      const int t = i / kVC, jj = i % kVC;
      Ug[t * kD + vg * kVC + jj] = sm.U[buf][t][jj];
    }
    // S = e^{G_C} S + Kd^T U
#pragma unroll
    for (int kk = 0; kk < kRows; ++kk) {
      const int row = rg * kRows + kk;
      float acc = sm.eG[buf][row] * s[kk];
#pragma unroll 8
      for (int t = 0; t < kC; ++t) acc += sm.Kd[buf][t][row] * sm.U[buf][t][j];
      s[kk] = acc;
    }
    __syncthreads();  // buffer `buf` is refilled by the prefetch two iterations later
  }
#pragma unroll
  for (int kk = 0; kk < kRows; ++kk) S[(rg * kRows + kk) * kD + v] = s[kk];
}

// Tensor-core state pass (bf16 MMA operands, fp32 accumulation and fp32 state, as in the
// reference FLA chunk kernels): grid (B, H, kVG2), 4 warps; the CTA owns 16 state columns.
// Per chunk: warp w computes U rows [16w, 16w + 16) = U0 - W S (K = 128), then state rows
// [32w, 32w + 32) of S = e^{G_C} * S + Kd^T U (K = 64). The state stays in the MMA accumulator
// registers; its bf16 transpose in shared memory is the B operand of the next chunk's U = W S.
constexpr int kVG2 = 8;
constexpr int kVC2 = kD / kVG2;  // 16 columns per CTA
constexpr int kTcThreads = 128;
constexpr int kWP = kD + 8;      // padded bf16 row stride (conflict-free ldmatrix)
constexpr int kKP = kC + 8;

struct StateTcSmem {
  bf16 W[2][kC][kWP];
  bf16 KdT[2][kD][kKP];
  float U0[2][kC][kVC2];
  float eG[2][kD];
  bf16 ST[kVC2][kWP];  // S^T (bf16): [column][state row]
  bf16 UT[kVC2][kKP];  // U^T (bf16): [column][chunk row]
};

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p)));
}
__device__ __forceinline__ void mma_bf16_16816(float* c, const uint32_t* a, uint32_t b0,
                                               uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(kTcThreads) kda_chunk_state_tc_kernel(
    float* __restrict__ scratch, float* __restrict__ chunk_states,
    const int* __restrict__ seq_chunks, float* __restrict__ state, const KdaSeqMeta meta, int H) {
  pdl_entry();
  extern __shared__ __align__(16) uint8_t smem_raw[];
  StateTcSmem& sm = *reinterpret_cast<StateTcSmem*>(smem_raw);
  const int b = blockIdx.x, h = blockIdx.y, vg = blockIdx.z, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int col0 = vg * kVC2;
  const int slot = meta.slots[b];
  const bool has_state = meta.has_state[b];
  float* S = state + ((size_t)slot * H + h) * kD * kD;
  // state fragment: s[mi][ni][e] = S[32w + 16mi + g + 8(e>=2)][col0 + 8ni + 2tq + (e&1)]
  float s[2][2][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int row = warp * 32 + mi * 16 + g + ((e >> 1) << 3);
        const int col = col0 + ni * 8 + 2 * tq + (e & 1);
        s[mi][ni][e] = has_state ? S[(size_t)row * kD + col] : 0.f;
      }
  auto write_st = [&]() {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int ni = 0; ni < 2; ++ni)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int row = warp * 32 + mi * 16 + g + ((e >> 1) << 3);
          const int col = ni * 8 + 2 * tq + (e & 1);
          sm.ST[col][row] = __float2bfloat16(s[mi][ni][e]);
        }
  };
  write_st();
  const int c0 = __ldcg(seq_chunks + b), c1 = __ldcg(seq_chunks + b + 1);
  auto prefetch = [&](int c, int buf) {
    const float* blk = scratch + ((size_t)c * H + h) * kBlk;
    const bf16* w16 = reinterpret_cast<const bf16*>(blk + kBlkF32);
    const bf16* kdt16 = w16 + kC * kD;
    for (int i = tid; i < kC * (kD / 8); i += kTcThreads) {  // W rows: 16 chunks of 16 B
      const int r = i / (kD / 8), q = i % (kD / 8);
      cp_async16f(&sm.W[buf][r][q * 8], w16 + (size_t)r * kD + q * 8);
    }
    for (int i = tid; i < kD * (kC / 8); i += kTcThreads) {  // Kd^T rows: 8 chunks
      const int r = i / (kC / 8), q = i % (kC / 8);
      cp_async16f(&sm.KdT[buf][r][q * 8], kdt16 + (size_t)r * kC + q * 8);
    }
    for (int i = tid; i < kC * (kVC2 / 4); i += kTcThreads) {
      const int t = i / (kVC2 / 4), q = i % (kVC2 / 4);
      cp_async16f(&sm.U0[buf][t][4 * q], blk + kC * kD + (size_t)t * kD + col0 + 4 * q);
    }
    for (int i = tid; i < kD / 4; i += kTcThreads)
      cp_async16f(&sm.eG[buf][4 * i], blk + 4 * kC * kD + kC * kC + 4 * i);
    asm volatile("cp.async.commit_group;\n" ::);
  };
  if (c0 < c1) prefetch(c0, 0);
  for (int c = c0; c < c1; ++c) {
    const int buf = (c - c0) & 1;
    if (c + 1 < c1) {
      prefetch(c + 1, buf ^ 1);
      asm volatile("cp.async.wait_group 1;\n" ::);
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();  // tiles of chunk c and the bf16 S^T are visible
    // save the chunk's initial state (fp32) for the output pass
    float* Sc = chunk_states + ((size_t)c * H + h) * kD * kD;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int ni = 0; ni < 2; ++ni)
#pragma unroll
        for (int e = 0; e < 4; e += 2) {
          const int row = warp * 32 + mi * 16 + g + ((e >> 1) << 3);
          const int col = col0 + ni * 8 + 2 * tq;
          *reinterpret_cast<float2*>(Sc + (size_t)row * kD + col) =
              make_float2(s[mi][ni][e], s[mi][ni][e + 1]);
        }
    // ---- U rows [16w, 16w + 16) = U0 - W S
    float u[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      uint32_t a[4], bb[4];
      ldsm4(a, &sm.W[buf][warp * 16 + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
      ldsm4(bb, &sm.ST[(lane & 7) + ((lane >> 4) << 3)][ks * 16 + ((lane >> 3) & 1) * 8]);
      mma_bf16_16816(u[0], a, bb[0], bb[1]);
      mma_bf16_16816(u[1], a, bb[2], bb[3]);
    }
    float* Ug = scratch + ((size_t)c * H + h) * kBlk + kC * kD;  // U over U0 (output pass)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
      for (int e = 0; e < 4; e += 2) {
        const int t = warp * 16 + g + ((e >> 1) << 3);
        const int n = ni * 8 + 2 * tq;
        const float v0 = sm.U0[buf][t][n] - u[ni][e];
        const float v1 = sm.U0[buf][t][n + 1] - u[ni][e + 1];
        *reinterpret_cast<float2*>(Ug + (size_t)t * kD + col0 + n) = make_float2(v0, v1);
        sm.UT[n][t] = __float2bfloat16(v0);
        sm.UT[n + 1][t] = __float2bfloat16(v1);
      }
    __syncthreads();  // U^T complete; every warp is done reading S^T
    // ---- state rows [32w, 32w + 32) = e^{G_C} * S + Kd^T U
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const float e0 = sm.eG[buf][warp * 32 + mi * 16 + g];
      const float e1 = sm.eG[buf][warp * 32 + mi * 16 + g + 8];
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        s[mi][ni][0] *= e0;
        s[mi][ni][1] *= e0;
        s[mi][ni][2] *= e1;
        s[mi][ni][3] *= e1;
      }
    }
#pragma unroll
    for (int ks = 0; ks < kC / 16; ++ks) {
      uint32_t bb[4];
      ldsm4(bb, &sm.UT[(lane & 7) + ((lane >> 4) << 3)][ks * 16 + ((lane >> 3) & 1) * 8]);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        uint32_t a[4];
        ldsm4(a, &sm.KdT[buf][warp * 32 + mi * 16 + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
        mma_bf16_16816(s[mi][0], a, bb[0], bb[1]);
        mma_bf16_16816(s[mi][1], a, bb[2], bb[3]);
      }
    }
    write_st();
    __syncthreads();  // S^T for the next chunk; buffer `buf` free for the prefetch after next
  }
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int row = warp * 32 + mi * 16 + g + ((e >> 1) << 3);
        const int col = col0 + ni * 8 + 2 * tq + (e & 1);
        S[(size_t)row * kD + col] = s[mi][ni][e];
      }
}

// Tensor-core state pass on the compact blocks: kda_chunk_state_tc_kernel with bf16 U written
// to the block and the chunk's initial state saved as bf16 for the output pass (and as fp32 for
// the chunks that prefix-reuse snapshots copy).
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p)));
}

// NS chunk tiles in flight: the loads of chunk c + NS - 1 are issued before chunk c runs (one
// chunk step is shorter than the latency of its 36 KB of loads, so with NS = 2 the walk waits on
// them every chunk)
template <int NS>
struct StateTcSmemN {
  bf16 W[NS][kC][kWP];
  bf16 KdT[NS][kD][kKP];
  float U0[NS][kC][kVC2];
  float eG[NS][kD];
  bf16 ST[kVC2][kWP];
  bf16 UT[kVC2][kKP];
};

template <int NS>
__global__ void __launch_bounds__(kTcThreads) kda_chunk_state_tc2_kernel(
    float* __restrict__ scratch, float* __restrict__ states32, bf16* __restrict__ states16,
    const int* __restrict__ seq_chunks, float* __restrict__ state, const KdaSeqMeta meta, int H,
    const KdaSnap* __restrict__ snaps, int n_snaps) {
  pdl_entry();
  extern __shared__ __align__(16) uint8_t smem_raw[];
  StateTcSmemN<NS>& sm = *reinterpret_cast<StateTcSmemN<NS>*>(smem_raw);
  const int b = blockIdx.x, h = blockIdx.y, vg = blockIdx.z, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int col0 = vg * kVC2;
  const int slot = meta.slots[b];
  const bool has_state = meta.has_state[b];
  float* S = state + ((size_t)slot * H + h) * kD * kD;
  // state fragment: s[mi][ni][e] = S[32w + 16mi + g + 8(e>=2)][col0 + 8ni + 2tq + (e&1)]
  float s[2][2][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int row = warp * 32 + mi * 16 + g + ((e >> 1) << 3);
        const int col = col0 + ni * 8 + 2 * tq + (e & 1);
        s[mi][ni][e] = has_state ? S[(size_t)row * kD + col] : 0.f;
      }
  auto write_st = [&]() {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int ni = 0; ni < 2; ++ni)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int row = warp * 32 + mi * 16 + g + ((e >> 1) << 3);
          const int col = ni * 8 + 2 * tq + (e & 1);
          sm.ST[col][row] = __float2bfloat16(s[mi][ni][e]);
        }
  };
  write_st();
  const int c0 = __ldcg(seq_chunks + b), c1 = __ldcg(seq_chunks + b + 1);
  auto prefetch = [&](int c, int buf) {
    const float* blk = scratch + ((size_t)c * H + h) * kBlkC;
    const bf16* w16 = reinterpret_cast<const bf16*>(blk + kCB16);
    const bf16* kdt16 = w16 + kCKdT;
    for (int i = tid; i < kC * (kD / 8); i += kTcThreads) {  // W rows: 16 chunks of 16 B
      const int r = i / (kD / 8), q = i % (kD / 8);
      cp_async16f(&sm.W[buf][r][q * 8], w16 + (size_t)r * kD + q * 8);
    }
    for (int i = tid; i < kD * (kC / 8); i += kTcThreads) {  // Kd^T rows: 8 chunks
      const int r = i / (kC / 8), q = i % (kC / 8);
      cp_async16f(&sm.KdT[buf][r][q * 8], kdt16 + (size_t)r * kC + q * 8);
    }
    for (int i = tid; i < kC * (kVC2 / 4); i += kTcThreads) {
      const int t = i / (kVC2 / 4), q = i % (kVC2 / 4);
      cp_async16f(&sm.U0[buf][t][4 * q], blk + (size_t)t * kD + col0 + 4 * q);
    }
    for (int i = tid; i < kD / 4; i += kTcThreads)
      cp_async16f(&sm.eG[buf][4 * i], blk + kCEG + 4 * i);
    asm volatile("cp.async.commit_group;\n" ::);
  };
  // one cp.async group per chunk (empty past the end): chunk c's group is complete once at most
  // NS - 1 later groups are pending
#pragma unroll
  for (int i = 0; i < NS - 1; ++i) {
    if (c0 + i < c1)
      prefetch(c0 + i, i);
    else
      asm volatile("cp.async.commit_group;\n" ::);
  }
  for (int c = c0; c < c1; ++c) {
    const int buf = (c - c0) % NS;
    if (c + NS - 1 < c1)
      prefetch(c + NS - 1, (c + NS - 1 - c0) % NS);
    else
      asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group %0;\n" ::"n"(NS - 1));
    __syncthreads();  // tiles of chunk c and the bf16 S^T are visible
    // the chunk's initial state: bf16 for the output pass, fp32 where a snapshot copies it
    bool snap = false;
    for (int i = 0; i < n_snaps; ++i) snap |= snaps[i].chunk == c;
    bf16* Sc16 = states16 + ((size_t)c * H + h) * kD * kD;
    float* Sc32 = states32 + ((size_t)c * H + h) * kD * kD;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int ni = 0; ni < 2; ++ni)
#pragma unroll
        for (int e = 0; e < 4; e += 2) {
          const int row = warp * 32 + mi * 16 + g + ((e >> 1) << 3);
          const int col = col0 + ni * 8 + 2 * tq;
          *reinterpret_cast<__nv_bfloat162*>(Sc16 + (size_t)row * kD + col) =
              __floats2bfloat162_rn(s[mi][ni][e], s[mi][ni][e + 1]);
          if (snap)
            *reinterpret_cast<float2*>(Sc32 + (size_t)row * kD + col) =
                make_float2(s[mi][ni][e], s[mi][ni][e + 1]);
        }
    // ---- U rows [16w, 16w + 16) = U0 - W S
    float u[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      uint32_t a[4], bb[4];
      ldsm4(a, &sm.W[buf][warp * 16 + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
      ldsm4(bb, &sm.ST[(lane & 7) + ((lane >> 4) << 3)][ks * 16 + ((lane >> 3) & 1) * 8]);
      mma_bf16_16816(u[0], a, bb[0], bb[1]);
      mma_bf16_16816(u[1], a, bb[2], bb[3]);
    }
    bf16* U16 = reinterpret_cast<bf16*>(scratch + ((size_t)c * H + h) * kBlkC + kCB16) + kCU;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
      for (int e = 0; e < 4; e += 2) {
        const int t = warp * 16 + g + ((e >> 1) << 3);
        const int n = ni * 8 + 2 * tq;
        const float v0 = sm.U0[buf][t][n] - u[ni][e];
        const float v1 = sm.U0[buf][t][n + 1] - u[ni][e + 1];
        *reinterpret_cast<__nv_bfloat162*>(U16 + (size_t)t * kD + col0 + n) =
            __floats2bfloat162_rn(v0, v1);
        sm.UT[n][t] = __float2bfloat16(v0);
        sm.UT[n + 1][t] = __float2bfloat16(v1);
      }
    __syncthreads();  // U^T complete; every warp is done reading S^T
    // ---- state rows [32w, 32w + 32) = e^{G_C} * S + Kd^T U
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const float e0 = sm.eG[buf][warp * 32 + mi * 16 + g];
      const float e1 = sm.eG[buf][warp * 32 + mi * 16 + g + 8];
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        s[mi][ni][0] *= e0;
        s[mi][ni][1] *= e0;
        s[mi][ni][2] *= e1;
        s[mi][ni][3] *= e1;
      }
    }
#pragma unroll
    for (int ks = 0; ks < kC / 16; ++ks) {
      uint32_t bb[4];
      ldsm4(bb, &sm.UT[(lane & 7) + ((lane >> 4) << 3)][ks * 16 + ((lane >> 3) & 1) * 8]);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        uint32_t a[4];
        ldsm4(a, &sm.KdT[buf][warp * 32 + mi * 16 + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
        mma_bf16_16816(s[mi][0], a, bb[0], bb[1]);
        mma_bf16_16816(s[mi][1], a, bb[2], bb[3]);
      }
    }
    write_st();
    __syncthreads();  // S^T for the next chunk; buffer `buf` free for the prefetch after next
  }
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int row = warp * 32 + mi * 16 + g + ((e >> 1) << 3);
        const int col = col0 + ni * 8 + 2 * tq + (e & 1);
        S[(size_t)row * kD + col] = s[mi][ni][e];
      }
}

// Tensor-core output pass: grid (num_chunks, H), 8 warps; O = Qh S_c + M U (bf16 operands, fp32
// accumulation). Warp w: rows [16 (w % 4), + 16), columns [64 (w / 4), + 64); M is lower
// triangular, so its k-steps stop at the row block.
constexpr int kOT = 256;

struct OutTcSmem {
  bf16 Qh[kC][kWP];
  bf16 S[kD][kWP];  // [state row k][column n]
  bf16 M[kC][kKP];
  bf16 U[kC][kWP];  // [chunk row s][column n]
};

__global__ void __launch_bounds__(kOT, 2) kda_chunk_out_tc_kernel(
    bf16* __restrict__ o, const float* __restrict__ scratch, const bf16* __restrict__ states16,
    const int2* __restrict__ chunks, int H) {
  pdl_entry();
  extern __shared__ __align__(16) uint8_t smem_raw[];
  OutTcSmem& sm = *reinterpret_cast<OutTcSmem*>(smem_raw);
  const int c = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int2 ch = __ldcg(chunks + c);
  const bf16* b16 = reinterpret_cast<const bf16*>(scratch + ((size_t)c * H + h) * kBlkC + kCB16);
  const bf16* Sc = states16 + ((size_t)c * H + h) * kD * kD;
  for (int i = tid; i < kC * (kD / 8); i += kOT) {
    const int r = i / (kD / 8), q = i % (kD / 8);
    cp_async16f(&sm.Qh[r][q * 8], b16 + kCQh + (size_t)r * kD + q * 8);
    cp_async16f(&sm.U[r][q * 8], b16 + kCU + (size_t)r * kD + q * 8);
  }
  for (int i = tid; i < kD * (kD / 8); i += kOT) {
    const int r = i / (kD / 8), q = i % (kD / 8);
    cp_async16f(&sm.S[r][q * 8], Sc + (size_t)r * kD + q * 8);
  }
  for (int i = tid; i < kC * (kC / 8); i += kOT) {
    const int r = i / (kC / 8), q = i % (kC / 8);
    cp_async16f(&sm.M[r][q * 8], b16 + kCM + (size_t)r * kC + q * 8);
  }
  asm volatile("cp.async.commit_group;\n" ::);
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();
  const int mt = warp & 3, n0 = 64 * (warp >> 2);
  float acc[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  // B fragments of a [k][n] tile through ldmatrix.trans: matrices (k 0-7 | 8-15) x (n 0-7 | 8-15)
  const int kr = (lane & 7) + (((lane >> 3) & 1) << 3), nc = (lane >> 4) << 3;
#pragma unroll
  for (int ks = 0; ks < kD / 16; ++ks) {  // Qh S_c
    uint32_t a[4];
    ldsm4(a, &sm.Qh[mt * 16 + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
    for (int jp = 0; jp < 4; ++jp) {
      uint32_t bb[4];
      ldsm4t(bb, &sm.S[ks * 16 + kr][n0 + 16 * jp + nc]);
      mma_bf16_16816(acc[2 * jp], a, bb[0], bb[1]);
      mma_bf16_16816(acc[2 * jp + 1], a, bb[2], bb[3]);
    }
  }
  for (int ks = 0; ks <= mt; ++ks) {  // + M U
    uint32_t a[4];
    ldsm4(a, &sm.M[mt * 16 + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
    for (int jp = 0; jp < 4; ++jp) {
      uint32_t bb[4];
      ldsm4t(bb, &sm.U[ks * 16 + kr][n0 + 16 * jp + nc]);
      mma_bf16_16816(acc[2 * jp], a, bb[0], bb[1]);
      mma_bf16_16816(acc[2 * jp + 1], a, bb[2], bb[3]);
    }
  }
  const size_t HD = (size_t)H * kD;
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int row = mt * 16 + g + 8 * hf, col = n0 + 8 * j + 2 * tq;
      if (row < ch.y)
        *reinterpret_cast<__nv_bfloat162*>(o + (size_t)(ch.x + row) * HD + h * kD + col) =
            __floats2bfloat162_rn(acc[j][2 * hf], acc[j][2 * hf + 1]);
    }
}

struct OutSmem {
  float Qh[kC][kD];
  float U[kC][kVC];
  float M[kC][kC];
  float part[kRG][kTG][kVC];
};

__global__ void __launch_bounds__(kThreads) kda_chunk_out_kernel(
    bf16* __restrict__ o, const float* __restrict__ scratch,
    const float* __restrict__ chunk_states, const int2* __restrict__ chunks, int H) {
  pdl_entry();
  extern __shared__ __align__(16) uint8_t smem_raw[];
  OutSmem& sm = *reinterpret_cast<OutSmem*>(smem_raw);
  const int c = blockIdx.x, h = blockIdx.y, vg = blockIdx.z, tid = threadIdx.x;
  const int j = tid % kVC, rg = tid / kVC;
  const int v = vg * kVC + j;
  const int HD = H * kD;
  const int2 ch = __ldcg(chunks + c);
  const float* src = scratch + ((size_t)c * H + h) * kBlk;
  for (int i = tid; i < kC * kD / 4; i += kThreads)
    reinterpret_cast<float4*>(&sm.Qh[0][0])[i] =
        reinterpret_cast<const float4*>(src + 2 * kC * kD)[i];
  for (int i = tid; i < kC * kVC; i += kThreads) {
    const int t = i / kVC, jj = i % kVC;
    sm.U[t][jj] = src[kC * kD + t * kD + vg * kVC + jj];
  }
  for (int i = tid; i < kC * kC / 4; i += kThreads)
    reinterpret_cast<float4*>(&sm.M[0][0])[i] = reinterpret_cast<const float4*>(src + 4 * kC * kD)[i];
  const float* Sc = chunk_states + ((size_t)c * H + h) * kD * kD;
  float s[kRows];
#pragma unroll
  for (int kk = 0; kk < kRows; ++kk) s[kk] = Sc[(rg * kRows + kk) * kD + v];
  __syncthreads();
  for (int t0 = 0; t0 < kC; t0 += kTG) {
    float acc[kTG];
#pragma unroll
    for (int q = 0; q < kTG; ++q) acc[q] = 0.f;
#pragma unroll
    for (int kk = 0; kk < kRows; ++kk) {
      const float sv = s[kk];
#pragma unroll
      for (int q = 0; q < kTG; ++q) acc[q] += sm.Qh[t0 + q][rg * kRows + kk] * sv;
    }
#pragma unroll
    for (int q = 0; q < kTG; ++q) sm.part[rg][q][j] = acc[q];
    __syncthreads();
    for (int i = tid; i < kTG * kVC; i += kThreads) {
      const int q = i / kVC, jj = i % kVC, t = t0 + q;
      float sum = 0.f;
#pragma unroll
      for (int r = 0; r < kRG; ++r) sum += sm.part[r][q][jj];
      for (int s2 = 0; s2 <= t; ++s2) sum += sm.M[t][s2] * sm.U[s2][jj];
      if (t < ch.y) o[(size_t)(ch.x + t) * HD + h * kD + vg * kVC + jj] = __float2bfloat16(sum);
    }
    __syncthreads();
  }
}

// v3 (kda_chunk_v3.cu): BF16 tensor-core prep + fused state / output scan
size_t kda_chunk3_block_floats();
void kda_chunked3(bf16* o, const bf16* qkv, const bf16* beta_raw, int ld_beta, const bf16* g1,
                  const float* a_log, const float* dt_bias, float* state, const KdaSeqMeta& meta,
                  const int2* chunks, const int* seq_chunks, int num_chunks, float* scratch, int B,
                  int H, float lower_bound, cudaStream_t st, const KdaSnap* snaps, int n_snaps,
                  bool prep_only, int b_long);

namespace {
// v3 unless GLM_KDA_V3=0 (then the tensor-core pass of this file, or the scalar one)
bool kda_v3() {
  static const bool on = [] {
    const char* e = getenv("GLM_KDA_V3");
    return !(e && e[0] == '0');
  }();
  return on;
}
// the tensor-core pass on compact blocks, unless GLM_KDA_TC=0 or the fp32 state pass is asked for
bool kda_tc() {
  static const bool on = [] {
    const char* e = getenv("GLM_KDA_TC");
    const char* f = getenv("GLM_KDA_STATE_FP32");
    return !(e && e[0] == '0') && !(f && f[0] == '1');
  }();
  return on;
}
}  // namespace

const float* kda_chunk_states(const float* scratch, int num_chunks, int H) {
  return scratch +
         (size_t)num_chunks * H * (kda_v3() ? kda_chunk3_block_floats() : kda_tc() ? kBlkC : kBlk);
}

size_t kda_chunk_scratch_floats(int num_chunks, int H) {
  // blocks, fp32 initial states (+ bf16 initial states for the tensor-core output pass); the
  // largest of the paths, so one buffer serves every impl
  const size_t old_tc = kBlkC + kD * kD + kD * kD / 2, old_sc = kBlk + kD * kD;
  const size_t v3 = kda_chunk3_block_floats() + kD * kD;
  // (+ the v3 prep / scan overlap's per-(chunk, head) ready flags and two counters, after the
  // v3 states)
  return (size_t)num_chunks * H * std::max(std::max(old_tc, old_sc), v3) + (size_t)num_chunks * H +
         64;
}

void kda_chunked(bf16* o, const bf16* qkv, const bf16* beta_raw, int ld_beta, const bf16* g1,
                 const float* a_log, const float* dt_bias, float* state, const KdaSeqMeta& meta,
                 const int2* chunks, const int* seq_chunks, int num_chunks, float* scratch, int B,
                 int H, int D, float lower_bound, cudaStream_t st, const KdaSnap* snaps,
                 int n_snaps, int impl, int b_long) {
  if (B == 0 || num_chunks == 0) return;
  CHECK(D == kD, "kda chunked specialized for head_dim 128");
  // impl: -1 default, 0 / 1 scalar / tensor-core prep only, 2 v3 prep only, 3 v3 forced,
  // 4 the tensor-core pass of this file forced
  if (impl == 2 || impl == 3 || (impl < 0 && kda_v3())) {
    kda_chunked3(o, qkv, beta_raw, ld_beta, g1, a_log, dt_bias, state, meta, chunks, seq_chunks,
                 num_chunks, scratch, B, H, lower_bound, st, snaps, n_snaps, impl == 2, b_long);
    return;
  }
  if (impl == 4) impl = -1;
  static bool configured[64] = {};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const int prep_smem = sizeof(PrepSmem);
  const int prep_tc_smem = sizeof(PrepTcSmem);
  const int state_smem = sizeof(StateSmem);
  const int state_tc_smem = sizeof(StateTcSmem);
  const int out_smem = sizeof(OutSmem);
  const int out_tc_smem = sizeof(OutTcSmem);
  if (!configured[dev]) {
    CUDA_CHECK(cudaFuncSetAttribute(kda_chunk_prep_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, prep_smem));
    CUDA_CHECK(cudaFuncSetAttribute(kda_chunk_prep_tc_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, prep_tc_smem));
    CUDA_CHECK(cudaFuncSetAttribute(kda_chunk_state_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, state_smem));
    CUDA_CHECK(cudaFuncSetAttribute(kda_chunk_state_tc_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, state_tc_smem));
    CUDA_CHECK(cudaFuncSetAttribute(kda_chunk_state_tc2_kernel<2>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)sizeof(StateTcSmemN<2>)));
    CUDA_CHECK(cudaFuncSetAttribute(kda_chunk_state_tc2_kernel<3>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)sizeof(StateTcSmemN<3>)));
    CUDA_CHECK(cudaFuncSetAttribute(kda_chunk_out_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, out_smem));
    CUDA_CHECK(cudaFuncSetAttribute(kda_chunk_out_tc_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, out_tc_smem));
    configured[dev] = true;
  }
  const float scale = rsqrtf((float)D);
  if (impl == 1 || (impl < 0 && kda_tc())) {
    launch_pdl(kda_chunk_prep_tc_kernel, dim3(num_chunks, H), dim3(kPT), prep_tc_smem, st, qkv,
               beta_raw, ld_beta, g1, a_log, dt_bias, chunks, scratch, H, lower_bound, scale);
  } else {
    launch_pdl(kda_chunk_prep_kernel, dim3(num_chunks, H), dim3(kPrepThreads), prep_smem, st,
               qkv, beta_raw, ld_beta, g1, a_log, dt_bias, chunks, scratch, H, lower_bound,
               scale);
  }
  if (impl >= 0) return;  // (prep only: the test compares the blocks)
  if (kda_tc()) {
    float* states32 = scratch + (size_t)num_chunks * H * kBlkC;
    bf16* states16 = reinterpret_cast<bf16*>(states32 + (size_t)num_chunks * H * kD * kD);
    static const int stages = [] {
      const char* e = getenv("GLM_KDA_STATE_STAGES");
      return e && atoi(e) == 2 ? 2 : 3;
    }();
    if (stages == 3)
      launch_pdl(kda_chunk_state_tc2_kernel<3>, dim3(B, H, kVG2), dim3(kTcThreads),
                 (int)sizeof(StateTcSmemN<3>), st, scratch, states32, states16, seq_chunks, state,
                 meta, H, snaps, n_snaps);
    else
      launch_pdl(kda_chunk_state_tc2_kernel<2>, dim3(B, H, kVG2), dim3(kTcThreads),
                 (int)sizeof(StateTcSmemN<2>), st, scratch, states32, states16, seq_chunks, state,
                 meta, H, snaps, n_snaps);
    launch_pdl(kda_chunk_out_tc_kernel, dim3(num_chunks, H), dim3(kOT), out_tc_smem, st, o,
               scratch, states16, chunks, H);
    return;
  }
  float* chunk_states = scratch + (size_t)num_chunks * H * kBlk;
  static const bool fp32_state = [] {
    const char* e = getenv("GLM_KDA_STATE_FP32");
    return e && e[0] == '1';
  }();
  if (fp32_state)
    launch_pdl(kda_chunk_state_kernel, dim3(B, H, kVG), dim3(kThreads), state_smem, st, scratch,
               chunk_states, seq_chunks, state, meta, H);
  else
    launch_pdl(kda_chunk_state_tc_kernel, dim3(B, H, kVG2), dim3(kTcThreads), state_tc_smem, st,
               scratch, chunk_states, seq_chunks, state, meta, H);
  launch_pdl(kda_chunk_out_kernel, dim3(num_chunks, H, kVG), dim3(kThreads), out_smem, st, o,
             scratch, chunk_states, chunks, H);
}

}  // namespace k
}  // namespace glm
