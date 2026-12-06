// GDN decode / verify (1..Q36K_GDN_MAX_Q = 7 tokens per sequence) with deferred commit, and the commit (launched by
// crates/q36k/src/gdn/decode.rs: q36k::gdn::{decode, decode_small, decode_mid, decode_mid3, commit, prefetch_state};
// see include/q36k/gdn.h). q36k::gdn::decode_small (a few sequences): "Small-batch decode kernel" below;
// q36k::gdn::decode_mid (one-wave batches, the persistent kernel's arithmetic by occupancy): "Mid-batch decode kernel";
// q36k::gdn::decode_mid3 (the same, three CTAs per SM): "Three-per-SM mid decode kernel".
//
// Adapted from CentML vLLM `d48687fdee` `vllm/model_executor/layers/mamba/ops/gdn_mtp_cuda.py` (`gwy::wy_kernel`,
// Apache-2.0: conv, token prep, WY recurrence form, swizzled BF16 state smem layout, 3/2-term BF16 split MMA,
// triangular solve, and gated-norm epilogue), restructured with a two-pass deferred-commit recurrence and 3-stage TMA
// state ring.
//
// One persistent kernel per call (decode and commit alike; commit also runs commit_conv_kernel), one 704-thread
// CTA per SM. Work unit = (sequence, k head); CTA b takes units b, b + G, b + 2 G, ... Per unit:
//  * input producer warp: the unit's inputs by bulk copies into input slot i % 2 (qkvz rows of the new tokens,
//    conv window rows (read offset n_commit - 1), ba rows, gate parameters, the pending records of the previous
//    verify step); with the in-kernel in_proj_ba (ba = NULL) the P1 group forms the ba rows from xn instead
//    (ba_unit; the CTA's first two units before the PDL wait);
//  * P1, by one group of 8 consumer warps (groups alternate units), everything per token in shared memory: causal
//    conv1d + SiLU of the new tokens ((channel group, token) pairs over the warps, lane = 4 channels, conv taps
//    loaded from global memory at the start of P1), q / k normalisation, window rows 0 .. T+1 rewritten to
//    [h1, h2, x_0 .. x_{T-1}] and the conv checkpoint (the CTA owns these channels: no cross-CTA race), decays and
//    betas, the pending records of the new tokens (keys once, in the record of v head 2 kh), the token table (bf16
//    hi / lo terms of the keys and queries, the B operand of C = S_0 [k | q]; rows 0 .. NT+T-1 only) and the value
//    rows into output slot i % 3;
//  * P2, by 4 prep warps: the Gram matrix by mma.sync over the table, a rho table (one product chain per lane)
//    and per v head the UT coefficients below (forward substitution in registers, a column per lane) into the
//    unit's two item blocks;
//  * state producer warp: S_0 of the items (sequence, v head 2 kh), (sequence, v head 2 kh + 1) by TMA with 128-B
//    swizzle into a 3-stage ring, after storing by TMA the committed state the consumers wrote into the recycled
//    stage;
//  * consumers (two groups of 8 warps, group g: v head 2 kh + g, 16 state rows per warp): only tensor-core passes
//    over the state: C = S_0 [k | q], the outputs, the committed state S_n (written back over S_0 in shared
//    memory) and a crossed checkpoint (direct stores); then the group's gated-norm (+ MXFP8) epilogue.
// P1 runs two units ahead of the state passes, P2 one to two; the state loads of the next stages overlap both.
// Instantiations (MQ, NP) by the call's bound max_q on the new tokens per sequence; NP bounds the pending counts n
// (gdn.h: n <= Q36K_GDN_PEND_BOUND(max_q)): (5, 6) for max_q <= 5 with a 16-column token table (n + 2 T <= 16), (6, 6)
// with 24 table columns (n + 2 T <= 18; the overflow columns as one packed tile, only when needed) and (7, 7) with 24
// (n + 2 T <= 21; the overflow columns as a hi and a lo tile). Commit: (1, Q36K_GDN_MAX_Q). See Lay<MQ, NP>.
#include <cooperative_groups.h>
#include <cuda.h>

#include <type_traits>

#include "../common/pdl.cuh"
#include "../gemm/mxfp8_device.cuh"
#include "gdn_common.cuh"

namespace q36k::gdn {
namespace {

namespace mx = q36k::mxfp8;

using q36k::bar_sync;
using q36k::bulk_load;
using q36k::evict_first_policy;
using q36k::mbar_arrive;
using q36k::mbar_expect_tx;
using q36k::mbar_init;
using q36k::mbar_wait;

// ---- Recurrence (UT transform, all per-row products on tensor cores) ------------------------------------------------
// Token list (NT = n + T <= NP + MQ): the n pending tokens of the previous verify step, then the T new tokens.
// With S_0 the stored state, d_t = exp(g_t), G_t = d_0 ... d_{t-1}, rho(s, t) = d_{s+1} ... d_t, c_t = S_0 k_t and
// u_t = beta_t (v_t - G_{t+1} c_t), the per-row recurrence delta_t = u_t - sum_{s<t} L[t][s] delta_s with
// L[t][s] = beta_t rho(s, t) (k_s . k_t) is delta = A u, A = (I + L)^-1, the same matrix for every state row:
//   o_t = S_t q_t = G_{t+1} S_0 q_t + sum_j u_j M[j][t],   M = A^T Qc,  Qc[s][t] = rho(s, t) (k_s . q_t), s <= t
//   S_m         = G_m S_0 + sum_{t<m} delta'_t k_t^T,      delta' = Ahat u,  Ahat[t][j] = rho(t, m - 1) A[t][j]
// (m = n: committed state; m = jb: a crossed checkpoint). A, M and Ahat depend on keys, queries and gates only and
// come from P2; per state row the consumers form u and run mma.sync m16n8k16 (fp32 accumulation; fp32 operands as
// bf16 hi + lo terms, hi*hi + hi*lo + lo*hi, ~2^-16 relative):
//   C      = S_0 [k_0 .. k_{NT-1} | q_n .. q_{NT-1} | 0]    A = S_0 rows (exact bf16), B = token table
//   W      = nb o C + beta o v  (= [u | S_0 q | 0])         nb, beta per table column
//   O      = W [M ; diag(G_{t+1})]
//   delta' = [u_hi | u_lo] [Ahat_hi^T ; Ahat_hi^T] + [u_hi | u_lo] [Ahat_lo^T ; 0]
//   S_m    = G_m S_0 + [d'_hi | d'_lo] [K_hi ; K_hi] + [d'_hi | d'_lo] [K_lo ; 0]   (K = token table rows 0..7)
// With 24 table columns C, W and the K dimension of O get a third 8-column tile (query columns only).
// Derived from CentML vLLM d48687fdee vllm/model_executor/layers/mamba/ops/gdn_mtp_cuda.py (`gwy::wy_kernel`,
// Apache-2.0: conv, token prep, gated-norm epilogue); recurrence restructured as above.
constexpr int kTP = kD + 8;  // token table row pitch (bf16): 272 B, 8 rows of an 8x8 matrix hit 8 bank groups
constexpr int kTabRow = kTP * 2;
constexpr int kBaK = 2048;  // in_proj_ba K (model hidden size)

// Item block (output slot, per (sequence, v head)): this header, then the blocks at Lay<MQ, NP>::kIt*.
struct ItemHdr {
  int active;  // decode: 1 <= T <= max_q; commit: n > 0
  int n, T, bos, jb, cdst, slot;
  float gn, gjb;  // G_n, G_jb
  int pad[7];
};
static_assert(sizeof(ItemHdr) == 64, "item header");

struct DecodeParams {
  const __nv_bfloat16* qkvz;  // [rows, ld_qkvz]
  int64_t ld_qkvz;
  const __nv_bfloat16* ba;  // ba rows (fold == 0)
  int64_t ld_ba;
  const __nv_bfloat16* xn;    // in_proj_ba input rows (fold != 0)
  int64_t ld_xn;
  const __nv_bfloat16* w_ba;  // [64][kBaK]
  __nv_bfloat16* out;  // bf16 output rows (nullptr: not written)
  int64_t ld_out;
  uint8_t* xq;  // MXFP8 output rows (e4m3 [*, 4096]) and scales (QL != 0)
  uint8_t* xsf;
  int64_t q_m;  // rows of the consuming GEMM (scale rows >= q_m are padding, zeroed)
  const uint8_t* par;
  q36k_gdn_state st;
  q36k_gdn_ckpt ck;
  q36k_gdn_batch b;
  const int32_t* n_commit;  // read only
  int nseq;
  int max_q;   // decode: sequences with 1 .. max_q tokens are processed (MQ >= max_q)
  int commit;  // 1: q36k::gdn::commit (no new tokens; b.positions is per sequence)
  int pdl;     // launched with PDL: the state producer starts the S_0 loads before the inputs exist
  int fold;    // in_proj_ba in the kernel (ba_unit) instead of copied ba rows
};

template <int NP>
__device__ __forceinline__ int clamp_n(int n) {
  return n < 0 ? 0 : (n > NP ? NP : n);
}

// MXFP8 of 4 consecutive values per lane (8 lanes = one 32-block), row `row`, columns col .. col + 3 (bf16
// rounded values; numerics of q36k::gemm::quant_mxfp8). All 32 lanes call it.
template <int QL>
__device__ __forceinline__ void quant4_store(const float (&v)[4], uint8_t* xq, uint8_t* xsf, int64_t row, int col) {
  constexpr mx::SfLayout kL = QL == 1 ? mx::SfLayout::R8c4 : mx::SfLayout::R128c4;
  float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  const uint32_t s = mx::float_to_ue8m0(amax * (1.0f / 448.0f));
  const float inv = mx::ue8m0_to_inv_scale(s);
  const __nv_fp8x2_storage_t lo =
      __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t hi =
      __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3);
  *reinterpret_cast<uint32_t*>(xq + row * kHV * kD + col) =
      static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  if ((threadIdx.x & 7) == 0) xsf[mx::sf_offset<kL>(row, col / 32, kHV * kD / 32)] = static_cast<uint8_t>(s);
}

// Zero the scale-buffer padding rows [q_m, round_up(q_m, 8 | 128)) (QL 1 | 2) with nthreads threads.
template <int QL>
__device__ __forceinline__ void zero_sf_pad(uint8_t* xsf, int64_t q_m, int tid, int nthreads) {
  constexpr mx::SfLayout kL = QL == 1 ? mx::SfLayout::R8c4 : mx::SfLayout::R128c4;
  constexpr int kKb = kHV * kD / 32;
  const int64_t pad = (QL == 1 ? (q_m + 7) / 8 * 8 : (q_m + 127) / 128 * 128) - q_m;
  for (int64_t i = tid; i < pad * kKb; i += nthreads) xsf[mx::sf_offset<kL>(q_m + i / kKb, i % kKb, kKb)] = 0;
}

// bf16 hi / lo terms of (x0, x1)
__device__ __forceinline__ void split2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
  hi = pack_bf2(x0, x1);
  lo = pack_bf2(x0 - bf_lo(hi), x1 - bf_hi(hi));
}
__device__ __forceinline__ void split1(float x, __nv_bfloat16& hi, __nv_bfloat16& lo) {
  hi = __float2bfloat16(x);
  lo = __float2bfloat16(x - __bfloat162float(hi));
}
// qkvz / conv-window column of channel group s of k head kh: 0 q, 1 k, 2 / 3 v of v heads 2 kh, 2 kh + 1
__device__ __forceinline__ int chan_off(int kh, int s) {
  return s < 2 ? (s * kHK + kh) * kD : (2 * kHK + 2 * kh + s - 2) * kD;
}
// ---- Fused decode kernel --------------------------------------------------------------------------------------------
// Work unit = (sequence, k head) = items (sequence, v head 2 kh) and (sequence, v head 2 kh + 1); CTA b takes
// units b, b + G, b + 2 G, ... (G = gridDim.x), both items of a unit in the same CTA.
constexpr int kGroups = 2;                  // consumer groups: group g takes v head 2 kh + g of every unit
constexpr int kCW = 8;                      // consumer warps per group, 16 state rows each
constexpr int kPW = 4;                      // prep warps (P2: Gram, rho, UT coefficients)
constexpr int kPrepW0 = 1 + kGroups * kCW;  // first prep warp (warp 0: state producer)
constexpr int kInWarp = kPrepW0 + kPW;      // input producer warp
constexpr int kNT = 32 * (kInWarp + 1);
constexpr int kUnitCh = 4 * kD;        // conv channels of a unit (q | k | v0 | v1)
constexpr int kBarPrep = 1 + kGroups;  // named barriers: 1 + g consumer group g, then the prep warps
constexpr int kStageBytes = 32768;     // S_0 stage (per item): two 128-B swizzled boxes of 64 columns
// S_0 ring (items): 3 stages. On GR100 (w2u1g-lc-0130, L2-cold states) as fast as or faster than 4 at every batch
// size (B = 128: -4%); 2 stages are slower (B = 16..64: +5..9%). Timings: experiment runs/gdn-q6, 2026-10-26.
constexpr int kStages = 3;
// Item j = 2 i + g (unit i, consumer group g) uses stage j % kStages, so with an odd kStages the two groups take
// turns on a stage. Its full barrier is therefore one per (group, stage): on a barrier shared by both groups each
// group would wait only on every other phase, and a parity wait cannot tell "my phase completed" from "the other
// group's previous phase has not completed yet" (it returns at once in the latter case, e.g. when that item's TMA
// load lands late, and the warps read a stage that is still being loaded; their stage-empty arrivals then count
// toward the wrong phase). With one barrier per group each waiter waits on every phase of its barrier in order.
// kStCycle: items between two uses of a stage by the same group (item j waits on phase j / kStCycle).
constexpr int kStCycle = kStages % kGroups == 0 ? kStages : kStages * kGroups;
constexpr int kOS = 3;       // unit output slots: unit i uses slot i % kOS (P1 runs two units ahead)
constexpr int kOP = kD + 8;  // o staging row pitch (bf16)
static_assert(kCW % 4 == 0, "P1: the conv channel group (q, k, v0, v1) of a consumer warp is wg % 4");
static_assert(kParDtb == kParNegA + kHV * 4 && kParNegA % 16 == 0, "gate params");

struct InHdr {  // unit input slot header
  int active, n, T, bos, jb, cdst, slot, pad;
};
struct UnitHdr {  // unit header (P1 -> P2)
  int active, n, T, bos, jb, cdst, slot, pad;
};

// Layouts of the instantiation for at most MQ new and NP pending tokens per sequence (NP <= kMaxQ: a call's pending
// counts are bounded by gdn.h's Q36K_GDN_PEND_BOUND(max_q)).
template <int MQ, int NP>
struct Lay {
  static constexpr int kMaxTok = NP + MQ;                    // value rows / token list (NT = n + T)
  static constexpr int kCols = NP + 2 * MQ <= 16 ? 16 : 24;  // token table columns: k of tokens 0 .. NT-1, q of the
                                                             // new tokens, zeros
  // 24 columns: the query columns 16 .. NC-1 (NC = NT + T) form one packed n8 tile [hi 16..19 | lo 16..19] when they
  // are at most 4, else a hi and a lo n8 tile (columns 16..23)
  static constexpr bool kPacked = NP + 2 * MQ <= 20;
  static_assert(MQ >= 1 && MQ <= kMaxQ && NP <= kMaxQ && NP <= 8 && NP + 2 * MQ <= kCols && kMaxTok <= 16,
                "token table");
  static constexpr int kTabBytes = 2 * kCols * kTabRow;  // hi rows [kCols], then lo rows; rows >= NT + T not
                                                         // written
  // Item block (output slot, per (sequence, v head)), byte offsets (ItemHdr at 0).
  static constexpr int kItNb = 64;                   // f32 [kCols] nb_j = -beta_j G_{j+1} (j < NT), 1 (q columns), 0
  static constexpr int kItBeta = kItNb + 4 * kCols;  // f32 [kCols] beta_j (j < NT), 0
  static constexpr int kItMb = kItBeta + 4 * kCols;  // bf16 [hi, lo][8 new token u][kCols table column j]:
                                                     // [M ; diag(G)][j][u]
  static constexpr int kItAb = kItMb + 2 * 8 * kCols * 2;  // bf16 [S_n, ckpt][hi, lo][8 t][16 k]: hi
                                                           // [Ahat_hi[t][0..7] | Ahat_hi[t][0..7]],
                                                           // lo [Ahat_lo[t][0..7] | 0]
  static constexpr int kItV = kItAb + 2 * 2 * 8 * 16 * 2;  // bf16 [NT][128] value rows (rows >= NT not written)
  static constexpr int kItemBytes = kItV + kMaxTok * kD * 2;
  // Unit input slot (input producer -> P1, bulk copies), byte offsets (InHdr at 0).
  static constexpr int kInX = 64;                        // bf16 [MQ][kUnitCh] new inputs (qkvz rows)
  static constexpr int kInW = kInX + MQ * kUnitCh * 2;   // bf16 [3][kUnitCh] old window rows c .. c + 2
  static constexpr int kInPK = kInW + 3 * kUnitCh * 2;   // f32 [NP][128] pending keys (rows < n)
  static constexpr int kInPV = kInPK + NP * kD * 4;      // bf16 [2][NP][128] pending values per v head (rows < n)
  static constexpr int kInPG = kInPV + 2 * NP * kD * 2;  // f32 [2][16] record bytes kPendDec .. + 64 per v head:
                                                         // exp(g) [0 .. n-1], beta [8 .. 7+n]
  static constexpr int kInBa = kInPG + 2 * 64;           // bf16 [MQ][64] ba rows
  static constexpr int kInGP = kInBa + MQ * Q36K_GDN_BA_DIM * 2;  // f32 [2][32] layer params -exp(A_log), dt_bias
  static constexpr int kInBytes = kInGP + 2 * kHV * 4;
  // Unit output slot (P1, P2 -> consumers): token table, then the item blocks of v heads 2 kh, 2 kh + 1.
  static constexpr int kOutBytes = kTabBytes + 2 * kItemBytes;
  // UT scratch of the prep warps. Per output slot: unit header, gates; single-buffered (P2 only): Gram, rho,
  // coefficient tables. Per consumer group: the ba_unit partials (p.fold).
  struct Scr {
    UnitHdr uh[kOS];
    float dec[kOS][2][kMaxTok], beta[kOS][2][kMaxTok];  // [output slot][h][t]
    float gram[16][kCols + 1];                          // k_s . (table column j), s < 16
    float rho[2][kMaxTok + 1][kMaxTok + 2];             // [h][s + 1][t + 1] = rho(s, t), s <= t
    float lc[2][kMaxTok][kMaxTok];                      // [h][t][s] = rho(s, t) kk[s][t], s < t
    float qc[2][kMaxTok][MQ];                           // [h][s][u] = rho(s, n + u) kq[s][u], s <= n + u
    float bared[kGroups][kCW][4][8];                    // [group][K slice (warp)][b / a row][token]
  };
  static constexpr int kSmIn = kStages * kStageBytes;
  static constexpr int kSmOut = kSmIn + 2 * kInBytes;
  static constexpr int kSmScr = kSmOut + kOS * kOutBytes;
  static constexpr int kSmOSt = kSmScr + (static_cast<int>(sizeof(Scr)) + 15) / 16 * 16;  // bf16 [groups][2][MQ][kOP]
  static constexpr int kSmBar = kSmOSt + kGroups * 2 * MQ * kOP * 2;
  // mbarriers: stage full [kGroups][kStages] (see kStCycle) / empty [kStages], input slot full / empty [2], P1 done /
  // output slot full / free [kOS]
  static constexpr int kBStFull = 0, kBStEmpty = 8 * kGroups * kStages, kBInFull = kBStEmpty + 8 * kStages;
  static constexpr int kBInEmpty = kBInFull + 16;
  static constexpr int kBP1 = kBInEmpty + 16, kBOutFull = kBP1 + 8 * kOS, kBFree = kBOutFull + 8 * kOS;
  static constexpr int kBGo = kBFree + 8 * kOS;  // the first units' input copies are issued (S_0 loads queue behind)
  static constexpr int kSmInfo = kSmBar + (kBGo + 8 + 15) / 16 * 16;  // int [kStages][4]: slot, v head, store S_n
  static constexpr int kSmZero = kSmInfo + kStages * 16;  // 256 zero bytes: ldmatrix rows of table / value rows not
                                                          // written
  static constexpr int kSmBytes = kSmZero + 256 + 1024;   // + alignment slack of the dynamic smem base
  static_assert(sizeof(InHdr) <= kInX && kInBytes % 16 == 0, "input slot");
  static_assert(kItMb % 16 == 0 && kItAb % 16 == 0 && kItV % 16 == 0 && kItemBytes % 16 == 0 && kTabBytes % 16 == 0,
                "item block");
  static_assert(kSmOut % 16 == 0 && kOutBytes % 16 == 0 && kSmScr % 16 == 0 && kSmBar % 8 == 0 && kSmZero % 16 == 0,
                "smem layout");
  static_assert(kSmBytes <= 227 * 1024, "smem budget");
};

__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar,
                                            uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, "
      "%3, %4}], [%5], %6;" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ void tma_store_3d(const CUtensorMap* tm, int c0, int c1, int c2, uint32_t src,
                                             uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%1, %2, %3}], [%4], %5;" ::"l"(
          reinterpret_cast<uint64_t>(tm)),
      "r"(c0), "r"(c1), "r"(c2), "r"(src), "l"(pol)
      : "memory");
}
// byte offset of 16-B chunk q (0..15) of state row r in a stage (TMA 128-B swizzle within each 64-column box)
__device__ __forceinline__ uint32_t st_off(int r, int q) {
  return static_cast<uint32_t>((q >> 3) * 16384 + r * 128 + (((q & 7) ^ (r & 7)) << 4));
}

// One update pass over the warp's 16 rows: S = gv S_0 + [d_hi | d_lo] [K_hi ; K_hi] + [d_hi | d_lo] [K_lo ; 0].
// a: S_0 A fragments (C-fragment layout of column tiles 2 kt, 2 kt + 1), ad: A fragment of [d'_hi | d'_lo], kaddr:
// this lane's ldmatrix row address of K for kt = 0 (table row lane & 7 of the hi / lo block, or the zero rows).
// kCkpt: 4-B stores to the head base `dst`; else bf16 S over S_0 in shared memory (stmatrix).
template <bool kCkpt>
__device__ __forceinline__ void state_pass(const uint32_t (&a)[8][4], const uint32_t (&ad)[4], float gv, uint32_t kaddr,
                                           uint32_t st0, int wg, int lane, __nv_bfloat16* dst) {
  const int arow = 16 * wg + (lane & 15);
  const int r0 = 16 * wg + (lane >> 2), c0 = 2 * (lane & 3);
#pragma unroll
  for (int kt = 0; kt < kD / 16; ++kt) {
    uint32_t kb[4];  // K_hi, K_lo of columns 16 kt .. +7, then of 16 kt + 8 .. +15
    ldsm_x4_t(kb, kaddr + kt * 32);
    uint32_t r[4];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      float cc[4] = {gv * bf_lo(a[kt][2 * hf]), gv * bf_hi(a[kt][2 * hf]), gv * bf_lo(a[kt][2 * hf + 1]),
                     gv * bf_hi(a[kt][2 * hf + 1])};
      mma16816(cc, ad, kb[2 * hf], kb[2 * hf]);
      mma16816(cc, ad, kb[2 * hf + 1], 0u);
      r[2 * hf] = pack_bf2(cc[0], cc[1]);
      r[2 * hf + 1] = pack_bf2(cc[2], cc[3]);
      if constexpr (kCkpt) {
        const int col = 16 * kt + 8 * hf + c0;
        *reinterpret_cast<uint32_t*>(dst + r0 * kD + col) = r[2 * hf];
        *reinterpret_cast<uint32_t*>(dst + (r0 + 8) * kD + col) = r[2 * hf + 1];
      }
    }
    if constexpr (!kCkpt) stsm_x4(st0 + st_off(arow, 2 * kt + (lane >> 4)), r[0], r[1], r[2], r[3]);
  }
}

// state_pass<false> with the S_0 A fragments re-read from the stage per k tile (the pass writes each tile only after
// reading it), two k tiles per iteration: the same arithmetic in ~220 fewer instructions, for the persistent kernel's
// hot loop at many units per CTA (runs/gdn-icache v4, runs/gdn-high-b).
__device__ __forceinline__ void state_pass_sn(const uint32_t (&ad)[4], float gv, uint32_t kaddr, uint32_t st0, int wg,
                                              int lane) {
  const int arow = 16 * wg + (lane & 15);
#pragma unroll 2
  for (int kt = 0; kt < kD / 16; ++kt) {
    uint32_t a[4], kb[4];
    ldsm_x4(a, st0 + st_off(arow, 2 * kt + (lane >> 4)));
    ldsm_x4_t(kb, kaddr + kt * 32);
    uint32_t r[4];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      float cc[4] = {gv * bf_lo(a[2 * hf]), gv * bf_hi(a[2 * hf]), gv * bf_lo(a[2 * hf + 1]),
                     gv * bf_hi(a[2 * hf + 1])};
      mma16816(cc, ad, kb[2 * hf], kb[2 * hf]);
      mma16816(cc, ad, kb[2 * hf + 1], 0u);
      r[2 * hf] = pack_bf2(cc[0], cc[1]);
      r[2 * hf + 1] = pack_bf2(cc[2], cc[3]);
    }
    stsm_x4(st0 + st_off(arow, 2 * kt + (lane >> 4)), r[0], r[1], r[2], r[3]);
  }
}

// delta' fragment of the warp's rows: au = A fragment of [u_hi | u_lo] (table columns 0..7), bm = item B block
__device__ __forceinline__ void delta_frag(const uint32_t (&au)[4], uint32_t bm, int lane, uint32_t (&ad)[4]) {
  const int m = lane >> 3;
  uint32_t b[4];
  ldsm_x4(b, bm + (m >> 1) * 256 + (lane & 7) * 32 + (m & 1) * 16);
  float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  mma16816(d, au, b[0], b[1]);
  mma16816(d, au, b[2], b[3]);
  split2(d[0], d[1], ad[0], ad[2]);
  split2(d[2], d[3], ad[1], ad[3]);
}

// in_proj_ba in a decode kernel (p.fold): partial b / a logits of k head kh's four w_ba rows (A row g < 4: weight row
// (g & 2 ? kHV : 0) + 2 kh + (g & 1), i.e. b, b, a, a of v heads 2 kh, 2 kh + 1) for the tokens bos .. bos + T - 1
// (B columns, T <= 8) over K split wg (of 8: K 256 wg .. 256 wg + 255), into red[wg][g][token]; the caller adds the 8
// splits in order. The arithmetic of q36k::gemm::bf16_skinny on in_proj_ba ([64, 2048]: K split 8, two warp K groups of
// 128 per split, mma.sync m16n8k16 with the same per-lane K permutation, partials added in the same order, one bf16
// rounding), so the result equals that GEMM's bitwise. w_ba is a weight; xn is read through L2 (a decode kernel reads
// it before its PDL wait: two launches back, common/pdl.cuh rule b). In two steps: the loads (w_ba rows need no step
// metadata, so a caller may issue them before its first dependent loads) and the mma.
__device__ __forceinline__ void ba_load_w(const DecodeParams& p, int kh, int wg, int lane, uint2 (&wv)[16]) {
  const int g = lane >> 2, tq = lane & 3;
  const int wrow = (g & 2 ? kHV : 0) + 2 * kh + (g & 1);  // weight row of A row g (g < 4)
  const __nv_bfloat16* const wa = p.w_ba + static_cast<int64_t>(wrow) * kBaK + 256 * wg + 4 * tq;
#pragma unroll
  for (int s = 0; s < 16; ++s) wv[s] = g < 4 ? __ldg(reinterpret_cast<const uint2*>(wa + 16 * s)) : make_uint2(0u, 0u);
}
__device__ __forceinline__ void ba_load_x(const DecodeParams& p, int bos, int T, int wg, int lane, uint2 (&xv)[16]) {
  const int g = lane >> 2, tq = lane & 3;
  const __nv_bfloat16* const xa = p.xn + static_cast<int64_t>(bos + g) * p.ld_xn + 256 * wg + 4 * tq;
#pragma unroll
  for (int s = 0; s < 16; ++s) xv[s] = g < T ? __ldcg(reinterpret_cast<const uint2*>(xa + 16 * s)) : make_uint2(0u, 0u);
}
__device__ __forceinline__ void ba_mma(const uint2 (&wv)[16], const uint2 (&xv)[16], int wg, int lane,
                                       float (&red)[8][4][8]) {
  const int g = lane >> 2, tq = lane & 3;
  float acc[2][4] = {};
#pragma unroll
  for (int kg = 0; kg < 2; ++kg) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const uint2 a = wv[8 * kg + s], b = xv[8 * kg + s];
      mma_bf16(acc[kg], a.x, 0u, a.y, 0u, b.x, b.y);
    }
  }
  if (g < 4) {
    red[wg][g][2 * tq] = acc[0][0] + acc[1][0];
    red[wg][g][2 * tq + 1] = acc[0][1] + acc[1][1];
  }
}
__device__ __forceinline__ void ba_partials(const DecodeParams& p, int kh, int bos, int T, int wg, int lane,
                                            float (&red)[8][4][8]) {
  uint2 wv[16], xv[16];
  ba_load_w(p, kh, wg, lane, wv);
  ba_load_x(p, bos, T, wg, lane, xv);
  ba_mma(wv, xv, wg, lane, red);
}

// Producer: unit i's input copies, one bulk copy per call (k < ncopies of the unit). Order: rows of 3 copies
// (q, k, v0 | v1 channels): new inputs (Tn rows), old window rows c .. c + 2 (if Tn > 0); then ba rows (unless
// p.fold: ba_unit writes them), gate parameters (if Tn > 0), pending keys, values of the two v heads, gates of the two
// v heads.
struct InCopy {
  const void* src;
  uint32_t dst, bytes;
};
template <int MQ, int NP>
__device__ __forceinline__ InCopy in_copy(const DecodeParams& p, int k, int kh, int Tn, int bos, int slot, int n) {
  using L = Lay<MQ, NP>;
  InCopy c;
  const int nrow = Tn > 0 ? Tn + 3 : 0;
  if (k < 3 * nrow) {
    const int r = k / 3, g = k % 3;
    const int off = g * kD;  // channel offset in the unit row (v0 | v1: 256 channels)
    const int colg = g == 0 ? kh * kD : (g == 1 ? (kHK + kh) * kD : (2 * kHK + 2 * kh) * kD);  // q, k, v0 | v1
    c.bytes = g == 2 ? 2 * kD * 2 : kD * 2;
    if (r < Tn) {
      c.src = p.qkvz + static_cast<int64_t>(bos + r) * p.ld_qkvz + colg;
      c.dst = L::kInX + (r * kUnitCh + off) * 2;
    } else {
      const int w = r - Tn;  // old window row c + w
      c.src = static_cast<const __nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride +
              ((n > 0 ? n - 1 : 0) + w) * kConvDim + colg;
      c.dst = L::kInW + (w * kUnitCh + off) * 2;
    }
    return c;
  }
  k -= 3 * nrow;
  const int nba = p.fold ? 0 : Tn;
  if (k < nba) {
    c.src = p.ba + static_cast<int64_t>(bos + k) * p.ld_ba;
    c.dst = L::kInBa + k * Q36K_GDN_BA_DIM * 2;
    c.bytes = Q36K_GDN_BA_DIM * 2;
    return c;
  }
  k -= nba;
  if (Tn > 0 && k == 0) {
    c.src = p.par + kParNegA;
    c.dst = L::kInGP;
    c.bytes = 2 * kHV * 4;
    return c;
  }
  k -= Tn > 0 ? 1 : 0;
  const uint8_t* const pend0 = static_cast<const uint8_t*>(p.st.pend) + static_cast<int64_t>(slot) * p.st.pend_stride +
                               static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES;
  if (k == 0) {
    c.src = pend0 + kPendK;
    c.dst = L::kInPK;
    c.bytes = n * kD * 4;
  } else if (k < 3) {
    c.src = pend0 + (k - 1) * Q36K_GDN_PEND_HEAD_BYTES + kPendV;
    c.dst = L::kInPV + (k - 1) * NP * kD * 2;
    c.bytes = n * kD * 2;
  } else {
    c.src = pend0 + (k - 3) * Q36K_GDN_PEND_HEAD_BYTES + kPendDec;
    c.dst = L::kInPG + (k - 3) * 64;
    c.bytes = 64;
  }
  return c;
}

// Warp roles (file header): warp 0 state producer; warps 1 .. 16 consumers (group (w - 1) / 8, P1 and state
// passes); warps 17 .. 20 prep (P2); warp 21 input producer. kSnC: the S_n pass by state_pass_sn.
template <int QL, int MQ, int NP, bool kSnC = false>
__global__ void __launch_bounds__(kNT, 1) decode_kernel(const __grid_constant__ CUtensorMap tm, const DecodeParams p) {
  using Ly = Lay<MQ, NP>;
  constexpr int kMaxTok = Ly::kMaxTok, kCols = Ly::kCols, kTabBytes = Ly::kTabBytes;
  constexpr int kItNb = Ly::kItNb, kItBeta = Ly::kItBeta, kItMb = Ly::kItMb, kItAb = Ly::kItAb, kItV = Ly::kItV;
  constexpr int kItemBytes = Ly::kItemBytes, kOutBytes = Ly::kOutBytes, kInBytes = Ly::kInBytes;
  constexpr int kInX = Ly::kInX, kInW = Ly::kInW, kInPK = Ly::kInPK, kInPV = Ly::kInPV, kInPG = Ly::kInPG;
  constexpr int kInBa = Ly::kInBa, kInGP = Ly::kInGP;
  constexpr int kSmIn = Ly::kSmIn, kSmOut = Ly::kSmOut, kSmScr = Ly::kSmScr, kSmOSt = Ly::kSmOSt;
  constexpr int kSmBar = Ly::kSmBar, kSmInfo = Ly::kSmInfo, kSmZero = Ly::kSmZero;
  constexpr int kBStFull = Ly::kBStFull, kBStEmpty = Ly::kBStEmpty, kBInFull = Ly::kBInFull;
  constexpr int kBInEmpty = Ly::kBInEmpty, kBP1 = Ly::kBP1, kBOutFull = Ly::kBOutFull, kBFree = Ly::kBFree;
  constexpr int kBGo = Ly::kBGo;
  extern __shared__ unsigned char smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sb = (raw + 1023u) & ~1023u;
  unsigned char* const sg = smem_raw + (sb - raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int G = gridDim.x, units = p.nseq * kHK;
  const int nu = static_cast<int>(blockIdx.x) < units ? (units - 1 - static_cast<int>(blockIdx.x)) / G + 1 : 0;
  const uint32_t bar = sb + kSmBar;
  if (tid == 0) {
    for (int s = 0; s < kStages; ++s) mbar_init(bar + kBStEmpty + 8 * s, kCW);
    for (int s = 0; s < kGroups * kStages; ++s) mbar_init(bar + kBStFull + 8 * s, 1);
    for (int b = 0; b < 2; ++b) {
      mbar_init(bar + kBInFull + 8 * b, 1);
      mbar_init(bar + kBInEmpty + 8 * b, kCW);
    }
    for (int b = 0; b < kOS; ++b) {
      mbar_init(bar + kBP1 + 8 * b, kCW);
      mbar_init(bar + kBOutFull + 8 * b, kPW);
      mbar_init(bar + kBFree + 8 * b, kGroups * kCW);
    }
    mbar_init(bar + kBGo, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid >= 32 && tid < 32 + 256 / 16) reinterpret_cast<uint4*>(sg + kSmZero)[tid - 32] = make_uint4(0, 0, 0, 0);
  __syncthreads();

  if (warp == 0 || warp == kInWarp) {
    // PDL: before griddepcontrol.wait only the state producer reads global memory: the unit metadata (batch
    // arrays and n_commit, written before the step) and S_0 (this layer's state of the slot, last written by an
    // earlier step); and with p.fold the consumer groups (ba_unit of units 0, 1). The input warp waits, then lets the
    // next kernel launch (it waits for this grid).
    if (warp == kInWarp) {
      q36k::pdl_wait();
      q36k::pdl_trigger();
    }
    // ---- Producers: warp 0 S_0 ring, warp kInWarp input slots (each fetches the unit metadata itself) ---------------
    const uint64_t pol = evict_first_policy();
    int* const info = reinterpret_cast<int*>(sg + kSmInfo);
    const auto store_stage = [&](int s) {  // lane 0 of warp 0: TMA store of the committed state in stage s
      if (info[4 * s + 2]) {
        const uint32_t st = sb + s * kStageBytes;
        tma_store_3d(&tm, 0, info[4 * s + 1] * kD, info[4 * s], st, pol);
        tma_store_3d(&tm, 64, info[4 * s + 1] * kD, info[4 * s], st + 16384, pol);
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    };
    int mslot = 0, mbos = 0, mT = 0, mn = 0, mjb = 0, mcdst = -1;
    const auto fetch_meta = [&](int i0) {  // units i0 .. i0 + 31, one per lane
      const int i = i0 + lane;
      if (i < nu) {
        const int seq = (static_cast<int>(blockIdx.x) + i * G) / kHK;
        mslot = p.b.slots[seq];
        int pos = 0;
        if (p.commit) {
          pos = p.b.positions[seq];
        } else {
          mbos = p.b.cu_seqlens[seq];
          mT = p.b.cu_seqlens[seq + 1] - mbos;
          if (mT >= 1 && mT <= p.max_q) pos = p.b.positions[mbos];
        }
        mn = clamp_n<NP>(p.n_commit[mslot]);
        mjb = crossed_boundary(pos, mn);
        mcdst = mjb > 0 ? ckpt_dst_of(p.b, seq) : -1;
      }
    };
    for (int i = 0; i < nu; ++i) {
      if ((i & 31) == 0) fetch_meta(i);
      const int ml = i & 31;
      const int slot = __shfl_sync(0xffffffffu, mslot, ml), bos = __shfl_sync(0xffffffffu, mbos, ml);
      const int T = __shfl_sync(0xffffffffu, mT, ml), n = __shfl_sync(0xffffffffu, mn, ml);
      const int jb = __shfl_sync(0xffffffffu, mjb, ml), cdst = __shfl_sync(0xffffffffu, mcdst, ml);
      const int kh = (static_cast<int>(blockIdx.x) + i * G) % kHK;
      const bool active = p.commit ? n > 0 : (T >= 1 && T <= p.max_q);
      const int Tn = active && !p.commit ? T : 0;
      if (warp == kInWarp) {
        // input slot i % 2: new inputs, old window rows c .. c + 2 (conv history), ba rows (unless p.fold), gate
        // parameters, pending records (rows < n)
        const int ib = i & 1;
        const uint32_t ins = sb + kSmIn + ib * kInBytes, inf = bar + kBInFull + 8 * ib;
        const int nrow = Tn > 0 ? Tn + 3 : 0;
        const int npend = active && n > 0 ? 5 : 0;
        const int nba = p.fold ? 0 : Tn;
        const int ncopy = 3 * nrow + nba + (Tn > 0 ? 1 : 0) + npend;
        const uint32_t bytes =
            nrow * kUnitCh * 2 + nba * Q36K_GDN_BA_DIM * 2 + (Tn > 0 ? 2 * kHV * 4 : 0) + (npend ? n * kD * 8 + 128 : 0);
        if (i >= 2) mbar_wait(bar + kBInEmpty + 8 * ib, ((i >> 1) - 1) & 1);
        if (lane == 0) {
          InHdr h;
          h.active = active;
          h.n = n;
          h.T = T;
          h.bos = bos;
          h.jb = jb;
          h.cdst = cdst;
          h.slot = slot;
          h.pad = 0;
          *reinterpret_cast<InHdr*>(sg + kSmIn + ib * kInBytes) = h;
          if (bytes) mbar_expect_tx(inf, bytes);
        }
        __syncwarp();
        for (int k = lane; k < ncopy; k += 32) {
          const InCopy cp = in_copy<MQ, NP>(p, k, kh, Tn, bos, slot, n);
          bulk_load(ins + cp.dst, cp.src, cp.bytes, inf, pol);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(inf);
        if (lane == 0 && i == (nu > 1 ? 1 : 0)) mbar_arrive(bar + kBGo);
        continue;
      }
      // S_0 of items 2 i, 2 i + 1, each into the stage of item j - kStages after storing the committed state the
      // consumers wrote there
      if (lane == 0) {
        if (i == 0 && !p.pdl) mbar_wait(bar + kBGo, 0);
        for (int e = 0; e < 2; ++e) {
          const int j = 2 * i + e, s = j % kStages, hv = 2 * kh + e;
          if (j >= kStages) {
            mbar_wait(bar + kBStEmpty + 8 * s, ((j / kStages) - 1) & 1);
            if (info[4 * s + 2]) {
              store_stage(s);
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
          }
          info[4 * s] = slot;
          info[4 * s + 1] = hv;
          info[4 * s + 2] = active && n > 0;
          const uint32_t st = sb + s * kStageBytes, full = bar + kBStFull + 8 * (e * kStages + s);  // group e
          if (active) {
            mbar_expect_tx(full, 32768);
            tma_load_3d(st, &tm, 0, hv * kD, slot, full, pol);
            tma_load_3d(st + 16384, &tm, 64, hv * kD, slot, full, pol);
          }
          mbar_arrive(full);
        }
      }
      __syncwarp();
    }
    if (warp == 0 && lane == 0) {
      for (int j = 2 * nu > kStages ? 2 * nu - kStages : 0; j < 2 * nu; ++j) {
        mbar_wait(bar + kBStEmpty + 8 * (j % kStages), (j / kStages) & 1);
        store_stage(j % kStages);
      }
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
    return;
  }

  typename Ly::Scr& sc = *reinterpret_cast<typename Ly::Scr*>(sg + kSmScr);
  if (warp >= kPrepW0) {
    // ---- Prep warps: P2 of unit i (Gram, rho, UT coefficients) once the consumers finished its P1 -------------------
    const int pt = tid - 32 * kPrepW0, pw = pt >> 5;
    q36k::pdl_wait();  // xsf may still be read by the predecessor (the GEMM consuming the previous xq / xsf)
    if constexpr (QL != 0) {
      if (blockIdx.x == 0) zero_sf_pad<QL>(p.xsf, p.q_m, pt, 32 * kPW);
    }
    for (int i = 0; i < nu; ++i) {
      const int ob = i % kOS;
      mbar_wait(bar + kBP1 + 8 * ob, (i / kOS) & 1);
      bar_sync(kBarPrep, 32 * kPW);  // every prep warp is done with unit i - 1 (single-buffered scratch)
      const UnitHdr uh = sc.uh[ob];
      unsigned char* const out = sg + kSmOut + ob * kOutBytes;
      __nv_bfloat16* const tab = reinterpret_cast<__nv_bfloat16*>(out);  // [hi, lo][kCols][kTP]
      unsigned char* const items = out + kTabBytes;
      if (!uh.active) {  // P1 wrote the inactive item headers
        __syncwarp();
        if (lane == 0) mbar_arrive(bar + kBOutFull + 8 * ob);
        continue;
      }
      const int n = uh.n, T = uh.T, NT = n + T, jb = uh.jb, cdst = uh.cdst;
      // Gram k_s . col_j by mma over column tile ct (columns 8 ct .. 8 ct + 7); rho(s, t) of v head 2 kh + h for
      // t = c - 1, s = t .. -1. 16 columns: warps 0, 1 Gram tiles 0, 1; warps 2, 3 rho of v head pw - 2. 24 columns:
      // warps 0..2 Gram tiles 0..2 (tile 2 only if NC > 16), warp 3 rho of both v heads (lane / 16).
      const auto gram_tile = [&](int ct) {
        const int g = lane >> 2, tq = lane & 3;
        const uint32_t ta = smem_u32(tab + (lane & 15) * kTP + 8 * (lane >> 4));
        const uint32_t tb = smem_u32(tab + ((lane >> 4) * kCols + 8 * ct + (lane & 7)) * kTP + 8 * ((lane >> 3) & 1));
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kt = 0; kt < kD / 16; ++kt) {
          uint32_t ah[4], al[4], b[4];
          ldsm_x4(ah, ta + kt * 32);
          ldsm_x4(al, ta + kCols * kTabRow + kt * 32);
          ldsm_x4(b, tb + kt * 32);  // hi (k 0..7, 8..15), lo (k 0..7, 8..15) of columns 8 ct ..
          mma16816(d, ah, b[0], b[1]);
          mma16816(d, ah, b[2], b[3]);
          mma16816(d, al, b[0], b[1]);
        }
        const int c0 = 8 * ct + 2 * tq;
        sc.gram[g][c0] = d[0];
        sc.gram[g][c0 + 1] = d[1];
        sc.gram[g + 8][c0] = d[2];
        sc.gram[g + 8][c0 + 1] = d[3];
      };
      const auto rho_col = [&](int h, int c) {
        if (c > NT) return;
        const int t = c - 1;
        const float* const dec = sc.dec[ob][h];
        float x = 1.0f;
        sc.rho[h][t + 1][t + 1] = 1.0f;
        for (int s = t - 1; s >= -1; --s) {
          x *= dec[s + 1];
          sc.rho[h][s + 1][t + 1] = x;
        }
      };
      if constexpr (kCols == 16) {
        if (pw < 2) {
          gram_tile(pw);
        } else {
          rho_col(pw - 2, lane);
        }
      } else {
        static_assert(kCols == 24 && kMaxTok < 16, "P2 warp split");
        if (pw < 3) {
          if (8 * pw < NT + T) gram_tile(pw);
        } else {
          rho_col(lane >> 4, lane & 15);
        }
      }
      bar_sync(kBarPrep, 32 * kPW);
      // coefficient tables of both v heads: lc[t][s] = rho(s, t) kk[s][t], qc[s][u] = rho(s, n + u) kq[s][u]
      constexpr int kLQ = kMaxTok * kMaxTok + kMaxTok * MQ;
      for (int e = pt; e < 2 * kLQ; e += 32 * kPW) {
        const int h = e / kLQ, f = e % kLQ;
        const float(&R)[kMaxTok + 1][kMaxTok + 2] = sc.rho[h];
        if (f < kMaxTok * kMaxTok) {
          const int t = f / kMaxTok, s = f % kMaxTok;
          if (s < t && t < NT) sc.lc[h][t][s] = R[s + 1][t + 1] * sc.gram[s][t];
        } else {
          const int s = (f - kMaxTok * kMaxTok) / MQ, u = (f - kMaxTok * kMaxTok) % MQ;
          if (u < T && s <= n + u) sc.qc[h][s][u] = R[s + 1][n + u + 1] * sc.gram[s][NT + u];
        }
      }
      bar_sync(kBarPrep, 32 * kPW);
      // warps 2 h, 2 h + 1: v head 2 kh + h; both solve for A, warp 2 h writes M, warp 2 h + 1 Ahat and the rest
      const int h = pw >> 1;
      const float(&R)[kMaxTok + 1][kMaxTok + 2] = sc.rho[h];
      const float* const beta = sc.beta[ob][h];
      unsigned char* const blk = items + h * kItemBytes;
      {
        // column j of A = (I + L)^-1 by forward substitution (L[t][s] = beta_t lc[t][s]) in registers; warp 2 h:
        // j = lane % 16, rows u = 4 (lane / 16) .. + 3 of [M ; diag(G)]; warp 2 h + 1: j = lane % 8, rows
        // t = 4 (lane / 16) .. + 3 of Ahat (lane bit 3: S_n / checkpoint)
        const bool mrole = (pw & 1) == 0;
        const int j = mrole ? lane & 15 : lane & 7, half = lane >> 4;
        float x[kMaxTok];
#pragma unroll
        for (int t = 0; t < kMaxTok; ++t) {
          float a = t == j ? 1.0f : 0.0f;
          if (t < NT) {
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < t; ++s) acc = fmaf(sc.lc[h][t][s], x[s], acc);
            a = fmaf(-beta[t], acc, a);
          }
          x[t] = a;
        }
        if (mrole) {  // M[j][u] = sum_s A[s][j] qc[s][u] (A[s][j] = 0 for s < j)
          __nv_bfloat16* const mb = reinterpret_cast<__nv_bfloat16*>(blk + kItMb);
#pragma unroll
          for (int uu = 0; uu < 4; ++uu) {
            const int u = 4 * half + uu;
            float m = 0.0f;
            if (u < T) {
              if (j < NT) {
#pragma unroll
                for (int s = 0; s < kMaxTok; ++s)
                  if (s <= n + u) m = fmaf(x[s], sc.qc[h][s][u], m);
              } else if (j == NT + u) {
                m = R[0][n + u + 1];
              }
            }
            split1(m, mb[u * kCols + j], mb[8 * kCols + u * kCols + j]);
          }
          if constexpr (kCols > 16) {  // columns 16 ..: only diag(G) entries (j = NT + u; NT <= kMaxTok < 16)
            for (int e = lane; e < 8 * (kCols - 16); e += 32) {
              const int u = e / (kCols - 16), jj = 16 + e % (kCols - 16);
              const float m = u < T && jj == NT + u ? R[0][n + u + 1] : 0.0f;
              split1(m, mb[u * kCols + jj], mb[8 * kCols + u * kCols + jj]);
            }
          }
        } else {
          const int which = (lane >> 3) & 1;  // Ahat of S_n (m = n) or, if a checkpoint is written, of S_jb
          if (which == 0 || cdst >= 0) {
            __nv_bfloat16* const ab = reinterpret_cast<__nv_bfloat16*>(blk + kItAb);
            const int m = which ? jb : n;
#pragma unroll
            for (int tt = 0; tt < 4; ++tt) {
              const int t = 4 * half + tt;
              const float xt = half ? x[4 + tt] : x[tt];  // x[t] without dynamic register indexing
              const float a = (t < m && j <= t) ? R[t + 1][m] * xt : 0.0f;
              __nv_bfloat16 hi, lo;
              split1(a, hi, lo);
              __nv_bfloat16* const o = ab + which * 256 + t * 16;  // [which][hi, lo][t][16]
              o[j] = hi;
              o[8 + j] = hi;
              o[128 + j] = lo;
              o[128 + 8 + j] = __float2bfloat16(0.0f);
            }
          }
          if (lane < kCols) {
            const int c = lane;
            reinterpret_cast<float*>(blk + kItNb)[c] = c < NT ? -beta[c] * R[0][c + 1] : (c < NT + T ? 1.0f : 0.0f);
            reinterpret_cast<float*>(blk + kItBeta)[c] = c < NT ? beta[c] : 0.0f;
            if (c < 16) {  // header words (the 7 pad words zero)
              const int hw[7] = {1, n, T, uh.bos, jb, cdst, uh.slot};
              uint32_t v = 0;
#pragma unroll
              for (int k = 0; k < 7; ++k) v = c == k ? static_cast<uint32_t>(hw[k]) : v;
              v = c == 7 ? __float_as_uint(R[0][n]) : (c == 8 ? __float_as_uint(R[0][jb]) : v);
              reinterpret_cast<uint32_t*>(blk)[c] = v;
            }
          }
        }
      }
      static_assert(offsetof(ItemHdr, gn) == 28 && offsetof(ItemHdr, gjb) == 32, "header words");
      __syncwarp();
      if (lane == 0) mbar_arrive(bar + kBOutFull + 8 * ob);
    }
    return;
  }

  // ---- Consumers (warps 1 .. 16): group i % 2 runs P1 of unit i + 2, then both groups the state passes of unit i ----
  // (group gi: v head 2 kh + gi, warp wg: state rows 16 wg .. 16 wg + 15) and the gated-norm epilogue
  const int cw = warp - 1, gi = cw / kCW, wg = cw % kCW, gt = 32 * wg + lane;
  constexpr int kGT = 32 * kCW;  // threads of a group
  // in_proj_ba in the kernel (p.fold): the b / a logits of unit i's two v heads for its new tokens (ba_partials), by
  // the group that runs the unit's P1 (warp wg: K split wg), into input slot i % 2 where the copied ba rows would land
  // (ba row layout). Units 0 and 1 run before the PDL wait: w_ba is a weight, the batch metadata is uploaded before
  // the step, and xn is two launches back (common/pdl.cuh rule b; L2 loads).
  const auto ba_unit = [&](int i) {
    const int u = static_cast<int>(blockIdx.x) + i * G, seq = u / kHK, kh = u % kHK;
    const int bos = p.b.cu_seqlens[seq], T = p.b.cu_seqlens[seq + 1] - bos;
    if (T < 1 || T > p.max_q) return;  // inactive unit (uniform over the group)
    float(&red)[kCW][4][8] = sc.bared[gi];
    ba_partials(p, kh, bos, T, wg, lane, red);
    bar_sync(1 + gi, kGT);
    if (gt < 4 * T) {
      const int r = gt & 3, t = gt >> 2;
      float v = red[0][r][t];
#pragma unroll
      for (int q = 1; q < kCW; ++q) v += red[q][r][t];
      __nv_bfloat16* const ba = reinterpret_cast<__nv_bfloat16*>(sg + kSmIn + (i & 1) * kInBytes + kInBa);
      ba[t * Q36K_GDN_BA_DIM + (r & 2 ? kHV : 0) + 2 * kh + (r & 1)] = __float2bfloat16(v);
    }
    bar_sync(1 + gi, kGT);  // b / a written (read by the gate threads of P1); red free
  };
  // P1 of unit i by one group (state-independent, inputs from input slot i % 2): conv + SiLU of the new tokens
  // ((channel group, token) pairs over the warps, lane = 4 channels), q / k normalisation, window rewrite, conv
  // checkpoint, gates, pending records of the new tokens (global stores), token table and value rows into output
  // slot i % kOS. With p.fold the caller runs ba_unit(i) first.
  const auto p1 = [&](int i) {
    const int kh = (static_cast<int>(blockIdx.x) + i * G) % kHK, ib = i & 1, ob = i % kOS;
    // conv taps 0..3 of the lane's 4 channels in channel group wg % 4, the only group this warp convolves (from
    // L1 / L2; issued before the wait)
    uint2 tw[4] = {};
    if (!p.commit) {
      const __nv_bfloat16* const tp =
          reinterpret_cast<const __nv_bfloat16*>(p.par + kParConvW) + chan_off(kh, wg & 3) + 4 * lane;
#pragma unroll
      for (int j = 0; j < 4; ++j) tw[j] = __ldg(reinterpret_cast<const uint2*>(tp + j * kConvDim));
    }
    mbar_wait(bar + kBInFull + 8 * ib, (i >> 1) & 1);
    const unsigned char* const in = sg + kSmIn + ib * kInBytes;
    const InHdr ih = *reinterpret_cast<const InHdr*>(in);
    unsigned char* const out = sg + kSmOut + ob * kOutBytes;
    __nv_bfloat16* const tab = reinterpret_cast<__nv_bfloat16*>(out);  // [hi, lo][kCols][kTP]
    unsigned char* const items = out + kTabBytes;
    const int T = p.commit ? 0 : ih.T;
    if (gt == 0) {
      UnitHdr u;
      u.active = ih.active;
      u.n = ih.n;
      u.T = T;
      u.bos = ih.bos;
      u.jb = ih.jb;
      u.cdst = ih.cdst;
      u.slot = ih.slot;
      u.pad = 0;
      sc.uh[ob] = u;
    }
    if (!ih.active) {
      if (!p.commit && ih.T > p.max_q) {  // oversize: zero outputs (and scales) of the two v heads
        for (int k = gt; k < ih.T * 2 * kD; k += kGT) {
          const int64_t r = ih.bos + k / (2 * kD);
          const int c = 2 * kh * kD + k % (2 * kD);
          if (p.out) p.out[r * p.ld_out + c] = __float2bfloat16(0.0f);
          if constexpr (QL != 0) p.xq[r * kHV * kD + c] = 0;
        }
        if constexpr (QL != 0) {
          constexpr mx::SfLayout kL = QL == 1 ? mx::SfLayout::R8c4 : mx::SfLayout::R128c4;
          for (int k = gt; k < ih.T * 8; k += kGT)
            p.xsf[mx::sf_offset<kL>(ih.bos + k / 8, 8 * kh + k % 8, kHV * kD / 32)] = 0;
        }
      }
      if (gt < 2) *reinterpret_cast<ItemHdr*>(items + gt * kItemBytes) = ItemHdr{};
    } else {
      const int n = ih.n, NT = n + T, jb = ih.jb, cdst = ih.cdst, slot = ih.slot;
      uint8_t* const pend0 = static_cast<uint8_t*>(p.st.pend) + static_cast<int64_t>(slot) * p.st.pend_stride +
                             static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES;
      if (!p.commit) {
        __nv_bfloat16* const win =
            static_cast<__nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride;
        if (cdst >= 0) {  // conv checkpoint: old window rows jb - 1 .. jb + 1, read before the rewrite below
          __nv_bfloat16* const ck =
              static_cast<__nv_bfloat16*>(p.ck.conv) + static_cast<int64_t>(cdst) * p.ck.conv_stride;
          for (int q = wg; q < 12; q += kCW) {
            const int o = (q >> 2) * kConvDim + chan_off(kh, q & 3) + 4 * lane;
            *reinterpret_cast<uint2*>(ck + o) = *reinterpret_cast<const uint2*>(win + (jb - 1) * kConvDim + o);
          }
          bar_sync(1 + gi, kGT);
        }
        for (int q = wg; q < 4 * T; q += kCW) {  // conv of token t, channel group g = wg % 4 (q, k, v0, v1)
          const int g = q & 3, t = q >> 2;
          const int co = (g * kD + 4 * lane) * 2;  // byte offset of the lane's channels in a unit row
          float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int si = t + j;  // conv input: old window rows c .. c + 2, then the new inputs
            const uint2 wv = tw[j];
            const uint2 xv = *reinterpret_cast<const uint2*>(
                in + (si < 3 ? kInW + si * kUnitCh * 2 : kInX + (si - 3) * kUnitCh * 2) + co);
            acc[0] = fmaf(bf_lo(wv.x), bf_lo(xv.x), acc[0]);
            acc[1] = fmaf(bf_hi(wv.x), bf_hi(xv.x), acc[1]);
            acc[2] = fmaf(bf_lo(wv.y), bf_lo(xv.y), acc[2]);
            acc[3] = fmaf(bf_hi(wv.y), bf_hi(xv.y), acc[3]);
          }
          const uint2 cr =
              make_uint2(pack_bf2(silu_f(acc[0]), silu_f(acc[1])), pack_bf2(silu_f(acc[2]), silu_f(acc[3])));
          if (g >= 2) {  // value row: new pending record and item value row n + t
            const int h = g - 2;
            *reinterpret_cast<uint2*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendV + t * kD * 2 + lane * 8) = cr;
            *reinterpret_cast<uint2*>(items + h * kItemBytes + kItV + (n + t) * kD * 2 + lane * 8) = cr;
          } else {  // q (scaled) / k: L2-normalised, table row (k: n + t, q: NT + t)
            const float val[4] = {bf_lo(cr.x), bf_hi(cr.x), bf_lo(cr.y), bf_hi(cr.y)};
            float ss = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) ss = fmaf(val[k], val[k], ss);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            const float s = g == 0 ? rsqrtf(ss + kEps) * kQScale : rsqrtf(ss + kEps);
            const float4 x = make_float4(val[0] * s, val[1] * s, val[2] * s, val[3] * s);
            uint2 hi, lo;
            split2(x.x, x.y, hi.x, lo.x);
            split2(x.z, x.w, hi.y, lo.y);
            const int row = g == 0 ? NT + t : n + t;
            *reinterpret_cast<uint2*>(tab + row * kTP + 4 * lane) = hi;
            *reinterpret_cast<uint2*>(tab + (kCols + row) * kTP + 4 * lane) = lo;
            if (g == 1) *reinterpret_cast<float4*>(pend0 + kPendK + t * kD * 4 + lane * 16) = x;
          }
        }
        // window rewrite: rows 0 .. T+1 <- old rows c + 1, c + 2, new inputs 0 .. T-1 (the CTA owns these channels:
        // no cross-CTA race)
        for (int q = wg; q < 4 * (T + 2); q += kCW) {
          const int g = q & 3, r = q >> 2;
          const unsigned char* const src =
              r < 2 ? in + kInW + (1 + r) * kUnitCh * 2 : in + kInX + (r - 2) * kUnitCh * 2;
          *reinterpret_cast<uint2*>(win + r * kConvDim + chan_off(kh, g) + 4 * lane) =
              *reinterpret_cast<const uint2*>(src + (g * kD + 4 * lane) * 2);
        }
      }
      // pending tokens: keys -> table rows 0 .. n-1, values -> item value rows 0 .. n-1
      for (int k = gt; k < n * 32; k += kGT) {
        const int t = k >> 5, l = k & 31;
        const float4 x = *reinterpret_cast<const float4*>(in + kInPK + (t * kD + 4 * l) * 4);
        uint2 hi, lo;
        split2(x.x, x.y, hi.x, lo.x);
        split2(x.z, x.w, hi.y, lo.y);
        *reinterpret_cast<uint2*>(tab + t * kTP + 4 * l) = hi;
        *reinterpret_cast<uint2*>(tab + (kCols + t) * kTP + 4 * l) = lo;
      }
      for (int k = gt; k < 2 * n * 16; k += kGT) {
        const int h = k / (n * 16), r = k % (n * 16);
        *reinterpret_cast<uint4*>(items + h * kItemBytes + kItV + r * 16) =
            *reinterpret_cast<const uint4*>(in + kInPV + h * NP * kD * 2 + r * 16);
      }
      // gates: pending ones from the records, new ones (warp 1) from ba; new ones into the pending records
      if (gt < 2 * kMaxTok) {
        const int h = gt / kMaxTok, t = gt % kMaxTok;
        if (t < n) {
          sc.dec[ob][h][t] = reinterpret_cast<const float*>(in + kInPG + h * 64)[t];
          sc.beta[ob][h][t] = reinterpret_cast<const float*>(in + kInPG + h * 64)[8 + t];
        }
      }
      if (gt >= 32 && gt < 32 + 2 * T) {
        const int u = (gt - 32) >> 1, h = gt & 1, hv = 2 * kh + h;
        const __nv_bfloat16* const bar_ = reinterpret_cast<const __nv_bfloat16*>(in + kInBa) + u * Q36K_GDN_BA_DIM;
        const float* const gp = reinterpret_cast<const float*>(in + kInGP);  // -exp(A_log) [32], dt_bias [32]
        const float gdec = expf(gp[hv] * softplus_f(bf2f(bar_[kHV + hv]) + gp[kHV + hv]));
        const float gbeta = sigmoid_f(bf2f(bar_[hv]));
        sc.dec[ob][h][n + u] = gdec;
        sc.beta[ob][h][n + u] = gbeta;
        reinterpret_cast<float*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendDec)[u] = gdec;
        reinterpret_cast<float*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendBeta)[u] = gbeta;
      }
    }
    __syncwarp();
    if (lane == 0) {  // input slot read; table, value rows, gates and unit header written
      mbar_arrive(bar + kBInEmpty + 8 * ib);
      mbar_arrive(bar + kBP1 + 8 * ob);
    }
  };

  const int g = lane >> 2, tq = lane & 3;
  float4 nw = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const int arow = 16 * wg + (lane & 15);
  const int btok = (lane & 7) + 8 * (lane >> 4), bcol = 8 * ((lane >> 3) & 1);
  const uint32_t zero = sb + kSmZero;  // table / value rows beyond the written ones read zeros
  __nv_bfloat16* const ost = reinterpret_cast<__nv_bfloat16*>(sg + kSmOSt) + gi * 2 * MQ * kOP;
  int ocnt = 0;
  // One call site each for ba_unit and p1 (the kernel's largest inlined blocks; every extra copy is instruction-cache
  // footprint). P1 schedule: i = -1: unit gi (units 0, 1; ba_unit before the PDL wait); i = 1, group 0: unit 2 (output
  // slot 2 not used yet); i >= 1, group i % 2: unit i + 2 once both groups are done with unit i - 1 (its output slot).
  for (int i = -1; i < nu; ++i) {
    const bool steady = i >= 1 && gi == (i & 1);
    const int pu = i < 0 ? gi : (steady ? i + 2 : (i == 1 ? 2 : nu));
    if (pu < nu) {
      if (steady) mbar_wait(bar + kBFree + 8 * (pu % kOS), ((i - 1) / kOS) & 1);
      if (p.fold) ba_unit(pu);
    }
    if (i < 0) {
      q36k::pdl_wait();  // consumers read qkvz rows and write xq / out
      if (!p.commit) nw = __ldg(reinterpret_cast<const float4*>(p.par + kParNormW) + lane);
    }
    if (pu < nu) p1(pu);
    if (i < 0) continue;
    const int j = 2 * i + gi, s = j % kStages, ob = i % kOS;
    const uint32_t st0 = sb + s * kStageBytes;
    const uint32_t ot = sb + kSmOut + ob * kOutBytes;      // token table
    const uint32_t oi = ot + kTabBytes + gi * kItemBytes;  // item block
    const unsigned char* const oip = sg + kSmOut + ob * kOutBytes + kTabBytes + gi * kItemBytes;
    mbar_wait(bar + kBOutFull + 8 * ob, (i / kOS) & 1);
    mbar_wait(bar + kBStFull + 8 * (gi * kStages + s), (j / kStCycle) & 1);
    const ItemHdr& h = *reinterpret_cast<const ItemHdr*>(oip);
    const int active = h.active, n = h.n, T = h.T;
    if (!active) {
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(bar + kBStEmpty + 8 * s);
        mbar_arrive(bar + kBFree + 8 * ob);
      }
      continue;
    }
    const int NT = n + T, NC = NT + T;  // value rows, table rows
    const int hv = 2 * ((static_cast<int>(blockIdx.x) + i * G) % kHK) + gi;
    uint2 zv = make_uint2(0, 0);  // z of token wg (epilogue), loaded early
    if (wg < T)
      zv = __ldg(reinterpret_cast<const uint2*>(p.qkvz + static_cast<int64_t>(h.bos + wg) * p.ld_qkvz + kZCol +
                                                hv * kD + 4 * lane));

    // C = S_0 [table] of the warp's rows: c0 (columns 0..7), c1 (8..15); hi and lo terms accumulate separately
    // (24 columns: columns 16..23 hold only queries; their tile is formed with O below, when NC > 16)
    uint32_t a[8][4];
    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool three = kCols > 16 && NC > 16;
    {
      float c0l[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c1l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const bool two = NC > 8;
      const uint32_t tbh = btok < NC ? ot + (btok * kTP + bcol) * 2 : zero + bcol * 2;
      const uint32_t tbl = btok < NC ? tbh + kCols * kTabRow : tbh;
#pragma unroll
      for (int kt = 0; kt < kD / 16; ++kt) {
        ldsm_x4(a[kt], st0 + st_off(arow, 2 * kt + (lane >> 4)));
        uint32_t bh[4], bl[4];
        ldsm_x4(bh, tbh + kt * 32);
        ldsm_x4(bl, tbl + kt * 32);
        mma16816(c0, a[kt], bh[0], bh[1]);
        mma16816(c0l, a[kt], bl[0], bl[1]);
        if (two) {
          mma16816(c1, a[kt], bh[2], bh[3]);
          mma16816(c1l, a[kt], bl[2], bl[3]);
        }
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        c0[e] += c0l[e];
        c1[e] += c1l[e];
      }
    }
    // W = nb o C + beta o v = [u | S_0 q | 0] as hi / lo A fragments
    uint32_t wh[4], wl[4];
    {
      // values [token][row] -> A fragment of V^T (rows 16 wg .., tokens 0..15) = C-fragment order of the W tiles
      const uint32_t va = btok < NT ? oi + kItV + (btok * kD + 16 * wg + bcol) * 2 : zero;
      uint32_t vf[4];
      ldsm_x4_t(vf, va);
      const float* const nbp = reinterpret_cast<const float*>(oip + kItNb);
      const float* const bep = reinterpret_cast<const float*>(oip + kItBeta);
      const float2 nb0 = *reinterpret_cast<const float2*>(nbp + 2 * tq);
      const float2 nb1 = *reinterpret_cast<const float2*>(nbp + 8 + 2 * tq);
      const float2 be0 = *reinterpret_cast<const float2*>(bep + 2 * tq);
      const float2 be1 = *reinterpret_cast<const float2*>(bep + 8 + 2 * tq);
      const float w[8] = {fmaf(nb0.x, c0[0], be0.x * bf_lo(vf[0])), fmaf(nb0.y, c0[1], be0.y * bf_hi(vf[0])),
                          fmaf(nb0.x, c0[2], be0.x * bf_lo(vf[1])), fmaf(nb0.y, c0[3], be0.y * bf_hi(vf[1])),
                          fmaf(nb1.x, c1[0], be1.x * bf_lo(vf[2])), fmaf(nb1.y, c1[1], be1.y * bf_hi(vf[2])),
                          fmaf(nb1.x, c1[2], be1.x * bf_lo(vf[3])), fmaf(nb1.y, c1[3], be1.y * bf_hi(vf[3]))};
#pragma unroll
      for (int q = 0; q < 4; ++q) split2(w[2 * q], w[2 * q + 1], wh[q], wl[q]);
    }
    if (T > 0) {  // O = W [M ; diag(G)] -> bf16 o staging [token][row]
      const int m = lane >> 3;
      uint32_t mb[4];
      ldsm_x4(mb, oi + kItMb + (m >> 1) * (16 * kCols) + (lane & 7) * (2 * kCols) + (m & 1) * 16);
      float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      mma16816(o4, wh, mb[0], mb[1]);
      mma16816(o4, wl, mb[0], mb[1]);
      mma16816(o4, wh, mb[2], mb[3]);
      if constexpr (kCols > 16) {
        if (three) {
          // table columns 16 .. NC-1 (queries only, beta 0) of C = S_0 [table], W = nb o C (lanes tq < kW2), then
          // the second k tile of O (k 8..15 zero). Packed (NC <= 20): one n8 tile [hi 16..19 | lo 16..19], hi + lo
          // summed by a shuffle (lanes tq 0, 1; k 4..15 of O zero); ldmatrix: lanes 0..15 k tile 2 kp, lanes 16..31
          // tile 2 kp + 1 (k 0..7 / 8..15 by bit 3). Else (NC <= 24): a hi and a lo n8 tile of columns 16..23
          // (ldmatrix: lanes 0..15 hi rows, lanes 16..31 lo rows).
          const int rr = lane & 7;
          float s2[4];
          if constexpr (Ly::kPacked) {
            const int coff = bcol + 16 * (lane >> 4);
            const uint32_t tb2 =
                16 + (rr & 3) < NC ? ot + (((rr < 4 ? 0 : kCols) + 16 + (rr & 3)) * kTP + coff) * 2 : zero + coff * 2;
            float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c2b[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // even / odd k tiles
#pragma unroll
            for (int kp = 0; kp < kD / 32; ++kp) {
              uint32_t b2[4];
              ldsm_x4(b2, tb2 + kp * 64);
              mma16816(c2, a[2 * kp], b2[0], b2[1]);
              mma16816(c2b, a[2 * kp + 1], b2[2], b2[3]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              c2[e] += c2b[e];
              s2[e] = c2[e] + __shfl_down_sync(0xffffffffu, c2[e], 2);
            }
          } else {
            const uint32_t tb2 =
                16 + rr < NC ? ot + (((lane >> 4) * kCols + 16 + rr) * kTP + bcol) * 2 : zero + bcol * 2;
            float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c2l[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // hi / lo terms
#pragma unroll
            for (int kt = 0; kt < kD / 16; ++kt) {
              uint32_t b2[4];
              ldsm_x4(b2, tb2 + kt * 32);
              mma16816(c2, a[kt], b2[0], b2[1]);
              mma16816(c2l, a[kt], b2[2], b2[3]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) s2[e] = c2[e] + c2l[e];
          }
          constexpr int kW2 = Ly::kPacked ? 2 : 4;
          uint32_t ah[4] = {0u, 0u, 0u, 0u}, al[4] = {0u, 0u, 0u, 0u};
          if (tq < kW2) {
            const float2 nb2 =
                *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(oip + kItNb) + 16 + 2 * tq);
            split2(nb2.x * s2[0], nb2.y * s2[1], ah[0], al[0]);
            split2(nb2.x * s2[2], nb2.y * s2[3], ah[1], al[1]);
          }
          uint32_t mb2[4];  // hi, hi, lo, lo of columns 16..23 (lanes 8..15 / 24..31 duplicate)
          ldsm_x4(mb2, oi + kItMb + (m >> 1) * (16 * kCols) + (lane & 7) * (2 * kCols) + 32);
          mma16816(o4, ah, mb2[0], 0u);
          mma16816(o4, al, mb2[0], 0u);
          mma16816(o4, ah, mb2[2], 0u);
        }
      }
      __nv_bfloat16* const obuf = ost + (ocnt & 1) * MQ * kOP;
      const int r0 = 16 * wg + g;
      if (2 * tq < T) {
        obuf[2 * tq * kOP + r0] = __float2bfloat16(o4[0]);
        obuf[2 * tq * kOP + r0 + 8] = __float2bfloat16(o4[2]);
      }
      if (2 * tq + 1 < T) {
        obuf[(2 * tq + 1) * kOP + r0] = __float2bfloat16(o4[1]);
        obuf[(2 * tq + 1) * kOP + r0 + 8] = __float2bfloat16(o4[3]);
      }
    }
    if (n > 0) {  // crossed checkpoint S_jb (direct stores), then S_n over S_0 in shared memory
      const uint32_t au[4] = {wh[0], wh[1], wl[0], wl[1]};
      const int m = lane >> 3, kr = lane & 7;  // K rows >= NC (commit: NC = n) read zeros
      const uint32_t kaddr = kr < NC ? ot + (((m & 1) * kCols + kr) * kTP + 8 * (m >> 1)) * 2 : zero + 8 * (m >> 1) * 2;
      const int cdst = h.cdst;
      if (cdst >= 0) {
        uint32_t ad[4];
        delta_frag(au, oi + kItAb + 512, lane, ad);
        __nv_bfloat16* const dst = static_cast<__nv_bfloat16*>(p.ck.ssm) +
                                   static_cast<int64_t>(cdst) * p.ck.ssm_stride + static_cast<int64_t>(hv) * kD * kD;
        state_pass<true>(a, ad, h.gjb, kaddr, st0, wg, lane, dst);
      }
      uint32_t ad[4];
      delta_frag(au, oi + kItAb, lane, ad);
      if constexpr (kSnC) {
        state_pass_sn(ad, h.gn, kaddr, st0, wg, lane);
      } else {
        state_pass<false>(a, ad, h.gn, kaddr, st0, wg, lane, nullptr);
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    const int bos = h.bos;
    __syncwarp();
    if (lane == 0) {  // stage consumed (S_n written for the producer's store), output slot read
      mbar_arrive(bar + kBStEmpty + 8 * s);
      mbar_arrive(bar + kBFree + 8 * ob);
    }

    if (T > 0) {  // gated RMSNorm epilogue: warp t, values 4 lane .. 4 lane + 3
      bar_sync(1 + gi, kCW * 32);
      if (wg < T) {
        const int t = wg;
        const uint2 ou = *reinterpret_cast<const uint2*>(ost + ((ocnt & 1) * MQ + t) * kOP + 4 * lane);
        const float ov[4] = {bf_lo(ou.x), bf_hi(ou.x), bf_lo(ou.y), bf_hi(ou.y)};
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) ss = fmaf(ov[k], ov[k], ss);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float rstd = rsqrtf(ss / static_cast<float>(kD) + kEps);
        const float ga[4] = {nw.x * silu_f(bf_lo(zv.x)), nw.y * silu_f(bf_hi(zv.x)), nw.z * silu_f(bf_lo(zv.y)),
                             nw.w * silu_f(bf_hi(zv.y))};
        const uint2 y = make_uint2(pack_bf2(ov[0] * rstd * ga[0], ov[1] * rstd * ga[1]),
                                   pack_bf2(ov[2] * rstd * ga[2], ov[3] * rstd * ga[3]));
        const int64_t row = bos + t;
        if (p.out) *reinterpret_cast<uint2*>(p.out + row * p.ld_out + hv * kD + 4 * lane) = y;
        if constexpr (QL != 0) {
          const float yv[4] = {bf_lo(y.x), bf_hi(y.x), bf_lo(y.y), bf_hi(y.y)};
          quant4_store<QL>(yv, p.xq, p.xsf, row, hv * kD + 4 * lane);
        }
      }
      ++ocnt;
    }
  }
}

// ---- Small-batch decode kernel (q36k::gdn::decode_small) ------------------------------------------------------------
// The latency form for a few sequences. One cluster of kSmCl = 8 CTAs per (sequence, k head) unit; CTA rank 4 h + r
// owns state rows 32 r .. 32 r + 31 of v head 2 kh + h in fp32 registers, in FlashInfer #6604's row-group layout
// (gdn_decode_bf16_state_rubin): a half warp holds a row pair, lane j = key columns 4 j .. + 3 and 64 + 4 j .. + 3 of
// both rows (two 16-B shared-memory loads per key / query and lane serve both rows), warp w rows 4 w .. 4 w + 3. Every
// per-row reduction (S k, S q) is a shuffle reduction inside the half warp: no CTA barrier per token, no partial sums
// through shared memory. Recurrent form in fp32 (no UT transform):
//  * before the PDL wait (reads only: per-slot state of earlier steps, weights, step metadata and, with p.fold, xn two
//    launches back), in two dependent rounds of loads (see the kernel): the CTA's state rows, all conv window rows of
//    its channels and the taps (cp.async into shared memory), the pending records, b / a (p.fold: ba_load_w / _x,
//    ba_mma), and the fold of the n pending tokens token by token in registers (S k by half-warp shuffles; delta =
//    beta (v - exp(g) S k), S = exp(g) S + delta k^T); S_n and a crossed checkpoint stay in registers. The CTA
//    arrives on the cluster barrier once its loads landed (its reads of the unit's window rows and pending records);
//  * after it: the new tokens' qkvz rows and conv (warp t < NQ: q / k of token t with their norms, lane = 4 channels;
//    warps NQ .. 7: the CTA's 32 value channels, kVT tokens each); the S_n / checkpoint stores; one CTA barrier; the
//    Gram of the new tokens (pairs over the warps, published by an mbarrier) and per row P_u = S_n k_u, Q_u = S_n q_u
//    (shuffle-reduced so that lanes 8 i .. 8 i + 7 hold their row's sums); per row (every lane, for its row: all
//    warps) the new tokens' outputs from scalars (see the comment there; S itself is not advanced); per token the
//    sums of squares of the bf16 outputs over each warp's 4 rows, pushed into the item's 4 CTAs (st.async, completing
//    on their part_bar mbarriers; after the cluster barrier wait, which orders every CTA's pre-wait reads before the
//    rewrite below) for the gated RMSNorm; the bf16 / MXFP8 outputs (warp t: token t, lane = row; a CTA's 32 rows are
//    one MXFP8 block); the window rewrite, conv checkpoint and new pending records, split over the cluster.
// Instantiations by NQ, the bound of the new and of the pending tokens per sequence: 6 (max_q <= 6) and 7.
constexpr int kSmSplit = 4;             // CTAs per item (state rows split)
constexpr int kSmRows = kD / kSmSplit;  // state rows per CTA
constexpr int kSmCl = 2 * kSmSplit;     // cluster = unit (both v heads)
constexpr int kSmNT = 8 * kSmRows;      // threads: half warp = row pair, 8 key columns of both rows per lane
static_assert(kSmRows == 32 && kSmNT / 32 == 8, "warps: 4 rows each");
// Gram pairs (s, t), s < t < 7, in the order p = t (t - 1) / 2 + s: s (t_side false) or t of pair p in bits 3 p ..
constexpr uint64_t small_pairs(bool t_side) {
  uint64_t v = 0;
  int pi = 0;
  for (int t = 1; t < 7; ++t) {
    for (int s = 0; s < t; ++s, ++pi) v |= static_cast<uint64_t>(t_side ? t : s) << (3 * pi);
  }
  return v;
}
// The CTA's conv channels in shared memory (window rows, taps): q channels of k head kh (128), its k channels (128),
// the value channels of its rows (32), as kWinChunks 16-byte chunks per row.
constexpr int kWinCh = 2 * kD + kSmRows;
constexpr int kWinChunks = kWinCh / 8;

template <int NQ>
struct SmallSm {
  static_assert(NQ >= 6 && NQ <= kMaxQ && NQ + 1 <= 8, "conv roles: q / k warps, at least one value warp");
  float k[2 * NQ][kD];       // normalised keys: the n pending tokens, then the new ones
  float q[NQ][kD];           // normalised, scaled queries of the new tokens
  float v[2 * NQ][kSmRows];  // values of the CTA's rows
  float dec[2 * NQ], beta[2 * NQ];
  alignas(16) float gk[NQ][8];  // new tokens: gk[t][s] = k_s . k_t (s < t), gq[t][s] = k_s . q_t (s <= t)
  alignas(16) float gq[NQ][8];
  float o[NQ][kSmRows];                           // bf16-rounded outputs of the CTA's rows
  alignas(16) float part[NQ][kSmSplit * 8];       // per token: sum of o^2 over the 4 rows of warp w of CTA r (8 r + w)
  float red[8][4][8];                             // ba_partials
  alignas(16) __nv_bfloat16 win[NQ + 2][kWinCh];  // the slot's conv window rows 0 .. NQ + 1 (old inputs; cp.async)
  __nv_bfloat16 taps[4][kWinCh];                  // conv taps
  alignas(8) uint64_t part_bar;                   // completes when the item's 4 CTAs' part rows landed (st.async)
  uint64_t gram_bar;                              // completes when the 8 warps' Gram entries are stored
};

// Global channel of the CTA's window channel 8 x (chunk x of a row).
__device__ __forceinline__ int win_ch(int x, int kh, int h, int qr) {
  return x < 16 ? chan_off(kh, 0) + 8 * x : x < 32 ? chan_off(kh, 1) + 8 * (x - 16) : chan_off(kh, 2 + h) + kSmRows * qr + 8 * (x - 32);
}
// Shared::cluster address of this CTA's shared-memory object p in CTA `rank` of the cluster.
__device__ __forceinline__ uint32_t cluster_addr(const void* p, int rank) {
  uint32_t a;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(q36k::smem_u32(p)), "r"(rank));
  return a;
}

__device__ __forceinline__ float ldcg_bf(const __nv_bfloat16* p) {
  return __bfloat162float(__ushort_as_bfloat16(__ldcg(reinterpret_cast<const unsigned short*>(p))));
}
__device__ __forceinline__ uint16_t bf_bits(float x) { return __bfloat16_as_ushort(__float2bfloat16(x)); }
// Causal conv of 4 channels (inputs e_0 .. e_3 = window rows / new inputs, taps w): fp32 FMAs in tap order, SiLU,
// bf16 (decode_kernel's P1 numerics).
__device__ __forceinline__ uint2 conv4(const uint2 (&w)[4], const uint2 (&e)[4]) {
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    acc[0] = fmaf(bf_lo(w[j].x), bf_lo(e[j].x), acc[0]);
    acc[1] = fmaf(bf_hi(w[j].x), bf_hi(e[j].x), acc[1]);
    acc[2] = fmaf(bf_lo(w[j].y), bf_lo(e[j].y), acc[2]);
    acc[3] = fmaf(bf_hi(w[j].y), bf_hi(e[j].y), acc[3]);
  }
  return make_uint2(pack_bf2(silu_f(acc[0]), silu_f(acc[1])), pack_bf2(silu_f(acc[2]), silu_f(acc[3])));
}
// b / a logits (bf16 values) -> exp(g), beta (decode_kernel's numerics)
__device__ __forceinline__ void gate_vals(float b, float a, float neg_a, float dtb, float& dec, float& beta) {
  dec = expf(neg_a * softplus_f(a + dtb));
  beta = sigmoid_f(b);
}
// The lane's 8 key columns 4 j .. 4 j + 3, 64 + 4 j .. + 3 of a shared key / query row p (half warp: 256 B, two
// wavefronts; both halves read the same addresses)
__device__ __forceinline__ void cols8(const float* p, int j, float (&x)[8]) {
  const float4 a = *reinterpret_cast<const float4*>(p + 4 * j), b = *reinterpret_cast<const float4*>(p + 64 + 4 * j);
  x[0] = a.x;
  x[1] = a.y;
  x[2] = a.z;
  x[3] = a.w;
  x[4] = b.x;
  x[5] = b.y;
  x[6] = b.z;
  x[7] = b.w;
}
// 8 consecutive floats (16-B aligned)
__device__ __forceinline__ void ld8(const float* p, float (&x)[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
  x[0] = a.x;
  x[1] = a.y;
  x[2] = a.z;
  x[3] = a.w;
  x[4] = b.x;
  x[5] = b.y;
  x[6] = b.z;
  x[7] = b.w;
}
// s . x over the lane's 8 key columns of a row
__device__ __forceinline__ float dot8(const float (&s)[8], const float (&x)[8]) {
  const float a = fmaf(s[3], x[3], fmaf(s[2], x[2], fmaf(s[1], x[1], s[0] * x[0])));
  const float b = fmaf(s[7], x[7], fmaf(s[6], x[6], fmaf(s[5], x[5], s[4] * x[4])));
  return a + b;
}
// a row's 8 columns as bf16: columns 4 j .. + 3 (o[0]), 64 + 4 j .. + 3 (o[1])
__device__ __forceinline__ void pack8(const float (&s)[8], uint2 (&o)[2]) {
#pragma unroll
  for (int i = 0; i < 2; ++i) o[i] = make_uint2(pack_bf2(s[4 * i], s[4 * i + 1]), pack_bf2(s[4 * i + 2], s[4 * i + 3]));
}

template <int QL, int NQ>
__global__ void __launch_bounds__(kSmNT, 2) small_decode_kernel(const DecodeParams p) {
  // value warps NQ .. 7, kVT tokens each (token vb .. vb + kVT - 1)
  constexpr int kVW = 8 - NQ, kVT = (NQ + kVW - 1) / kVW;
  __shared__ __align__(16) SmallSm<NQ> sm;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = static_cast<int>(blockIdx.x) % kSmCl, unit = static_cast<int>(blockIdx.x) / kSmCl;
  const int seq = unit / kHK, kh = unit % kHK, h = rank / kSmSplit, qr = rank % kSmSplit, hv = 2 * kh + h;
  // rows ra = 4 warp + lane / 16 and ra + 2 of the CTA's 32, key columns 4 jc .. + 3 and 64 + 4 jc .. + 3; per-row
  // scalar phases: lanes 8 i .. 8 i + 7 work for row rr (bit 3 of the lane picks ra or ra + 2)
  const int jc = lane & 15, ra = 4 * warp + (lane >> 4), rr = ra + 2 * ((lane >> 3) & 1);
  const uint32_t part_bar = q36k::smem_u32(&sm.part_bar), gram_bar = q36k::smem_u32(&sm.gram_bar);
  if (tid == 0) {
    q36k::mbar_init(part_bar, 1);
    q36k::mbar_init(gram_bar, kSmNT / 32);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // Before the PDL wait the global loads go out in two dependent rounds (each 0.6-1.4 us of L2 latency while the
  // qkvz GEMM streams its weights; in four rounds the CTAs reached the wait ~2 us after that GEMM ended,
  // runs/gdn-tail): (1) the step metadata, the conv taps (cp.async into shared memory) and the w_ba rows; (2) all that
  // needs only the slot / first row: n_commit, the state rows, all window rows and the pending records of the slot
  // (shared memory / registers; n selects what is used), xn.
  const int slot = p.b.slots[seq], bos = p.b.cu_seqlens[seq], T = p.b.cu_seqlens[seq + 1] - bos;
  const int cks = p.b.ckpt_start && p.b.ckpt_dst ? p.b.ckpt_start[seq] : -1;  // ckpt_dst_of in one load after n
  const __nv_bfloat16* const taps = reinterpret_cast<const __nv_bfloat16*>(p.par + kParConvW);
  for (int c = tid; c < 4 * kWinChunks; c += kSmNT) {
    const int j = c / kWinChunks, x = c % kWinChunks;
    cp_async16(&sm.taps[j][8 * x], taps + j * kConvDim + win_ch(x, kh, h, qr), true);
  }
  uint2 wv[16], xv[16];
  if (p.fold) ba_load_w(p, kh, warp, lane, wv);
  const float neg_a = reinterpret_cast<const float*>(p.par + kParNegA)[hv];
  const float dtb = reinterpret_cast<const float*>(p.par + kParDtb)[hv];
  const bool active = T >= 1 && T <= p.max_q;  // uniform over the cluster
  const int64_t srow = (static_cast<int64_t>(hv) * kD + kSmRows * qr + ra) * kD + 4 * jc;  // row ra in a state slot
  __nv_bfloat16* const ssm =
      static_cast<__nv_bfloat16*>(p.st.ssm) + static_cast<int64_t>(slot) * p.st.ssm_stride + srow;
  __nv_bfloat16* const win = static_cast<__nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride;
  uint8_t* const pend = static_cast<uint8_t*>(p.st.pend) + static_cast<int64_t>(slot) * p.st.pend_stride;
  uint8_t* const ph = pend + static_cast<int64_t>(hv) * Q36K_GDN_PEND_HEAD_BYTES;  // pending record of v head hv
  int ncm = 0, pos0 = 0;
  uint2 sraw[2][2] = {};  // [row ra / ra + 2][column half]
  float pv = 0.0f, pdec = 0.0f, pbeta = 0.0f, nw = 0.0f;
  if (active) {
    ncm = p.n_commit[slot];
    pos0 = p.b.positions[bos];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int i = 0; i < 2; ++i) sraw[r][i] = __ldcg(reinterpret_cast<const uint2*>(ssm + 2 * r * kD + 64 * i));
    }
    for (int c = tid; c < (NQ + 2) * kWinChunks; c += kSmNT) {
      const int r = c / kWinChunks, x = c % kWinChunks;
      cp_async16(&sm.win[r][8 * x], win + r * kConvDim + win_ch(x, kh, h, qr), true);
    }
    // pending records of every possible pending token: keys (record of v head 2 kh), the CTA's values and the gates
    // of v head hv
    if (tid < NQ * (kD / 4))
      cp_async16(&sm.k[0][4 * tid], pend + static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES + kPendK + 16 * tid,
                 true);
    if (tid < NQ * kSmRows)
      pv = ldcg_bf(reinterpret_cast<const __nv_bfloat16*>(ph + kPendV) + tid / kSmRows * kD + kSmRows * qr +
                   tid % kSmRows);
    if (tid < NQ) {
      pdec = __ldcg(reinterpret_cast<const float*>(ph + kPendDec) + tid);
      pbeta = __ldcg(reinterpret_cast<const float*>(ph + kPendBeta) + tid);
    }
    if (warp < T) nw = reinterpret_cast<const float*>(p.par + kParNormW)[kSmRows * qr + lane];
    if (p.fold) ba_load_x(p, bos, T, warp, lane, xv);
    // the gated norm's sums of squares: per token one float per warp of each of the item's 4 CTAs (st.async after
    // the wait)
    if (tid == 0) q36k::mbar_arrive_tx(part_bar, static_cast<uint32_t>(kSmSplit * 8 * T * 4));
  }
  int n = 0, jb = 0, cdst = -1;
  if (active) {
    n = clamp_n<NQ>(ncm);
    jb = crossed_boundary(pos0, n);
    cdst = jb > 0 && cks >= 0 ? p.b.ckpt_dst[cks] : -1;  // used after the wait
    if (tid < n * kSmRows) sm.v[tid / kSmRows][tid % kSmRows] = pv;
    if (tid < n) {
      sm.dec[tid] = pdec;
      sm.beta[tid] = pbeta;
    }
    if (p.fold) {  // b / a of v head hv for the new tokens (rows h, 2 + h of ba_partials)
      ba_mma(wv, xv, warp, lane, sm.red);
      __syncthreads();
      if (tid < T) {
        float b = sm.red[0][h][tid], a = sm.red[0][2 + h][tid];
#pragma unroll
        for (int q = 1; q < 8; ++q) {
          b += sm.red[q][h][tid];
          a += sm.red[q][2 + h][tid];
        }
        gate_vals(round_bf(b), round_bf(a), neg_a, dtb, sm.dec[n + tid], sm.beta[n + tid]);
      }
    }
  }
  cp_async_wait_all();
  __syncthreads();  // pending keys, values, gates, window rows, taps in shared memory
  // Cluster barrier phase: arrived here, after the CTA's last read of the slot's window rows and pending records
  // (rewritten by the cluster after the wait; the cp.async data has landed) and after the part_bar initialization
  // (fence.mbarrier_init); waited on after the wait, long complete by then. Relaxed: .release costs a MEMBAR.GPU
  // (~0.5 us here while the qkvz GEMM loads L2), and no global write of this CTA precedes it.
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int cr0 = n > 0 ? n - 1 : 0;  // old window rows cr0 .. cr0 + 2 = conv inputs e_0 .. e_2
  // conv roles: warp t < NQ: q / k channels 4 lane .. + 3 of token t; warps NQ + vb / kVT: value channel kSmRows qr +
  // lane of v head hv, tokens vb .. vb + kVT - 1. The CTA's share of the unit's window rewrite and conv
  // checkpoint: q (h = 0) or k (h = 1) channels 32 qr .. + 31 (lanes 8 qr .. + 7 of the q / k warps), its value
  // channels; of the new pending keys: channels 16 rank .. + 15. Shared-memory window / tap columns: q 4 lane, k 128 +
  // 4 lane, value 256 + lane.
  const int t = warp, vb = kVT * (warp - NQ);
  const int chq = chan_off(kh, 0) + 4 * lane, chk = chan_off(kh, 1) + 4 * lane;
  const int chv = chan_off(kh, 2 + h) + kSmRows * qr + lane;
  const bool qkduty = (lane >> 3) == qr;
  const int chd = h == 0 ? chq : chk;
  const int cq = 4 * lane, ck = kD + 4 * lane, cv = 2 * kD + lane, cd = h == 0 ? cq : ck;
  uint2 tq[4] = {}, tk[4] = {}, eq[4] = {}, ek[4] = {}, ckw[3] = {};
  float tv[4] = {}, ev[3 + kVT] = {}, ckv[3] = {};
  if (active) {
    if (warp < NQ) {
      if (t < T) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          tq[j] = *reinterpret_cast<const uint2*>(&sm.taps[j][cq]);
          tk[j] = *reinterpret_cast<const uint2*>(&sm.taps[j][ck]);
          if (t + j < 3) {
            eq[j] = *reinterpret_cast<const uint2*>(&sm.win[cr0 + t + j][cq]);
            ek[j] = *reinterpret_cast<const uint2*>(&sm.win[cr0 + t + j][ck]);
          }
        }
      }
      if (t == 0 && jb > 0 && qkduty) {
#pragma unroll
        for (int k = 0; k < 3; ++k) ckw[k] = *reinterpret_cast<const uint2*>(&sm.win[jb - 1 + k][cd]);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) tv[j] = bf2f(sm.taps[j][cv]);
      if (vb == 0) {
#pragma unroll
        for (int j = 0; j < 3; ++j) ev[j] = bf2f(sm.win[cr0 + j][cv]);
        if (jb > 0) {
#pragma unroll
          for (int k = 0; k < 3; ++k) ckv[k] = bf2f(sm.win[jb - 1 + k][cv]);
        }
      }
    }
  }
  // fold of the pending tokens: S_n (and S_jb of a crossed checkpoint) in registers until the wait; S k of both rows
  // by xor shuffles inside the half warp (each round pairs equal partial sums, so every lane gets the same sum)
  float s[2][8];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      s[r][4 * i] = bf_lo(sraw[r][i].x);
      s[r][4 * i + 1] = bf_hi(sraw[r][i].x);
      s[r][4 * i + 2] = bf_lo(sraw[r][i].y);
      s[r][4 * i + 3] = bf_hi(sraw[r][i].y);
    }
  }
  uint2 sj[2][2] = {};
  for (int u = 0; u < n; ++u) {
    float kr[8];
    cols8(sm.k[u], jc, kr);
    float d0 = dot8(s[0], kr), d1 = dot8(s[1], kr);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      d0 += __shfl_xor_sync(0xffffffffu, d0, off);
      d1 += __shfl_xor_sync(0xffffffffu, d1, off);
    }
    const float al = sm.dec[u], be = sm.beta[u];
    const float de0 = be * (sm.v[u][ra] - al * d0), de1 = be * (sm.v[u][ra + 2] - al * d1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s[0][i] = fmaf(de0, kr[i], al * s[0][i]);
      s[1][i] = fmaf(de1, kr[i], al * s[1][i]);
    }
    if (u + 1 == jb) {
      pack8(s[0], sj[0]);
      pack8(s[1], sj[1]);
    }
  }
  uint2 sn[2][2];
  pack8(s[0], sn[0]);
  pack8(s[1], sn[1]);
  q36k::pdl_wait();  // qkvz rows, ba rows (!p.fold); xq / xsf / out may still be read by the predecessor
  q36k::pdl_trigger();

  if constexpr (QL != 0) {
    if (blockIdx.x == 0) zero_sf_pad<QL>(p.xsf, p.q_m, tid, kSmNT);
  }
  constexpr mx::SfLayout kL = QL == 1 ? mx::SfLayout::R8c4 : mx::SfLayout::R128c4;
  const int col = hv * kD + kSmRows * qr;  // the CTA's output columns col .. col + 31 (one MXFP8 block)
  if (!active) {
    if (T > p.max_q) {  // oversize: zero outputs (and scales)
      for (int k = tid; k < T * kSmRows; k += kSmNT) {
        const int64_t r = bos + k / kSmRows;
        if (p.out) p.out[r * p.ld_out + col + k % kSmRows] = __float2bfloat16(0.0f);
        if constexpr (QL != 0) p.xq[r * kHV * kD + col + k % kSmRows] = 0;
      }
      if constexpr (QL != 0) {
        for (int k = tid; k < T; k += kSmNT) p.xsf[mx::sf_offset<kL>(bos + k, col / 32, kHV * kD / 32)] = 0;
      }
    }
    return;
  }
  // z of the gated norm, widened at its use (row min(warp, T - 1): in bounds for every warp, used by warps < T only):
  // a select or a predicated load made ptxas widen it right here, so each warp waited one L2 round trip before its conv
  // loads (runs/sass-pilot `zload`)
  const unsigned short zraw = __ldcg(reinterpret_cast<const unsigned short*>(
      p.qkvz + static_cast<int64_t>(bos + min(warp, T - 1)) * p.ld_qkvz + kZCol + col + lane));
  if (!p.fold && tid < T) {
    const __nv_bfloat16* const bar_ = p.ba + static_cast<int64_t>(bos + tid) * p.ld_ba;
    gate_vals(ldcg_bf(bar_ + hv), ldcg_bf(bar_ + kHV + hv), neg_a, dtb, sm.dec[n + tid], sm.beta[n + tid]);
  }
  float4 kx = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (warp < NQ) {
    if (t < T) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (t + j >= 3) {
          const __nv_bfloat16* const x = p.qkvz + static_cast<int64_t>(bos + t + j - 3) * p.ld_qkvz;
          eq[j] = __ldcg(reinterpret_cast<const uint2*>(x + chq));
          ek[j] = __ldcg(reinterpret_cast<const uint2*>(x + chk));
        }
      }
      const uint2 xq = conv4(tq, eq), xk = conv4(tk, ek);
      const float vq[4] = {bf_lo(xq.x), bf_hi(xq.x), bf_lo(xq.y), bf_hi(xq.y)};
      const float vk[4] = {bf_lo(xk.x), bf_hi(xk.x), bf_lo(xk.y), bf_hi(xk.y)};
      float ssq = 0.0f, ssk = 0.0f, sqk = 0.0f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        ssq = fmaf(vq[e], vq[e], ssq);
        ssk = fmaf(vk[e], vk[e], ssk);
        sqk = fmaf(vq[e], vk[e], sqk);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        ssq += __shfl_xor_sync(0xffffffffu, ssq, off);
        ssk += __shfl_xor_sync(0xffffffffu, ssk, off);
        sqk += __shfl_xor_sync(0xffffffffu, sqk, off);
      }
      const float fq = rsqrtf(ssq + kEps) * kQScale, fk = rsqrtf(ssk + kEps);
      kx = make_float4(vk[0] * fk, vk[1] * fk, vk[2] * fk, vk[3] * fk);
      *reinterpret_cast<float4*>(&sm.k[n + t][4 * lane]) = kx;
      *reinterpret_cast<float4*>(&sm.q[t][4 * lane]) = make_float4(vq[0] * fq, vq[1] * fq, vq[2] * fq, vq[3] * fq);
      if (lane == 0) sm.gq[t][t] = sqk * fk * fq;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 3 + kVT; ++j) {
      if (vb + j >= 3 && vb + j - 3 < T)
        ev[j] = ldcg_bf(p.qkvz + static_cast<int64_t>(bos + vb + j - 3) * p.ld_qkvz + chv);
    }
#pragma unroll
    for (int tt = 0; tt < kVT; ++tt) {
      if (vb + tt < T) {
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc = fmaf(tv[j], ev[tt + j], acc);
        sm.v[n + vb + tt][lane] = round_bf(silu_f(acc));
      }
    }
  }
  if (n > 0) {  // S_n over S_0, a crossed checkpoint
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int i = 0; i < 2; ++i) *reinterpret_cast<uint2*>(ssm + 2 * r * kD + 64 * i) = sn[r][i];
    }
  }
  if (cdst >= 0) {
    __nv_bfloat16* const ck =
        static_cast<__nv_bfloat16*>(p.ck.ssm) + static_cast<int64_t>(cdst) * p.ck.ssm_stride + srow;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int i = 0; i < 2; ++i) *reinterpret_cast<uint2*>(ck + 2 * r * kD + 64 * i) = sj[r][i];
    }
  }
  __syncthreads();  // keys, queries, values, gates of the new tokens
  // The new tokens from S_n (outputs only), per state row with scalars: with A = exp(g_0) .. exp(g_{u-1}) and w_s =
  // delta_s exp(g_{s+1}) .. exp(g_{u-1}), S_{u-1} = A S_n + sum_{s<u} w_s k_s^T, so S_{u-1} k_u = A P_u + sum w_s (k_s
  // . k_u), S_{u-1} q_u = A Q_u + sum w_s (k_s . q_u) with P_u = S_n k_u, Q_u = S_n q_u (one pass over the lane's
  // columns of its two rows, reduced in the half warp). Gram k_s . k_t, k_s . q_t (s < t < T; k_t . q_t from the
  // conv): 30 pairs over the warps, lane = 4 channels, published by gram_bar. Branch-free (the pair from a table,
  // every load in bounds, only results of real tokens / pairs are stored): dependent loop and branch stalls dominated
  // this phase (runs/gdn-tail ncu).
  {
    // pair p < kPairs -> (s, t), s < t < NQ: p = t (t - 1) / 2 + s; 3 bits each
    constexpr uint64_t kPairS = small_pairs(false), kPairT = small_pairs(true);
    constexpr int kPairs = NQ * (NQ - 1) / 2, kJ = (2 * kPairs + 7) / 8;
    float gp[kJ];
    int gs[kJ], gt[kJ];
#pragma unroll
    for (int j = 0; j < kJ; ++j) {
      const int pi = warp + 8 * j;  // pair: (pi % kPairs)-th (s, t), s < t; pi < kPairs: k_s . k_t, else k_s . q_t
      const int pp = pi % kPairs, sh = 3 * pp;
      const int ss = static_cast<int>((kPairS >> sh) & 7u), tt = static_cast<int>((kPairT >> sh) & 7u);
      gs[j] = ss;
      gt[j] = pi < 2 * kPairs && tt < T ? tt : -1;
      const float4 a = *reinterpret_cast<const float4*>(&sm.k[n + ss][4 * lane]);
      const float4 b = *reinterpret_cast<const float4*>(pi < kPairs ? &sm.k[n + tt][4 * lane] : &sm.q[tt][4 * lane]);
      gp[j] = fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x)));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
      for (int j = 0; j < kJ; ++j) gp[j] += __shfl_xor_sync(0xffffffffu, gp[j], off);
    }
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < kJ; ++j) {
        if (gt[j] >= 0) (warp + 8 * j < kPairs ? sm.gk : sm.gq)[gt[j]][gs[j]] = gp[j];
      }
      q36k::mbar_arrive(gram_bar);  // release: the stores above
    }
  }
  // P_u, Q_u of rows ra, ra + 2 (u >= T: in-bounds rows, results not used); then summed over the half warp so that
  // lanes with bit 3 clear hold row ra's sums and the others row ra + 2's (the xor-8 round exchanges the other row's
  // partials, xor 4 / 2 / 1 finish the sum: 12 + 3 * 2 NQ shuffles)
  float pq[2 * NQ];
  {
    float pa[2 * NQ], pb[2 * NQ];
#pragma unroll
    for (int u = 0; u < NQ; ++u) {
      float x[8];
      cols8(sm.k[n + u], jc, x);
      pa[2 * u] = dot8(s[0], x);
      pb[2 * u] = dot8(s[1], x);
      cols8(sm.q[u], jc, x);
      pa[2 * u + 1] = dot8(s[0], x);
      pb[2 * u + 1] = dot8(s[1], x);
    }
    const bool hi = (lane & 8) != 0;
#pragma unroll
    for (int i = 0; i < 2 * NQ; ++i) pq[i] = (hi ? pb[i] : pa[i]) + __shfl_xor_sync(0xffffffffu, hi ? pa[i] : pb[i], 8);
  }
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
#pragma unroll
    for (int i = 0; i < 2 * NQ; ++i) pq[i] += __shfl_xor_sync(0xffffffffu, pq[i], off);
  }
  q36k::mbar_wait(gram_bar, 0);  // acquire: every warp's Gram entries
  // per row rr (each lane; its 8-lane group computes the same values), branch-free over the tokens (u >= T: in-bounds
  // garbage, output 0)
  float o[NQ];
  {
    float w[NQ], A = 1.0f;
#pragma unroll
    for (int u = 0; u < NQ; ++u) {
      const int tok = n + u;
      float gku[8], gqu[8];  // Gram rows of token u (16-B aligned): one broadcast load per 4 entries
      ld8(sm.gk[u], gku);
      ld8(sm.gq[u], gqu);
      const float al = sm.dec[tok];
      float cu = A * pq[2 * u], eu = A * pq[2 * u + 1];
#pragma unroll
      for (int s2 = 0; s2 < u; ++s2) {
        cu = fmaf(w[s2], gku[s2], cu);
        eu = fmaf(w[s2], gqu[s2], eu);
      }
      const float de = sm.beta[tok] * (sm.v[tok][rr] - al * cu);
      o[u] = u < T ? round_bf(fmaf(al, eu, de * gqu[u])) : 0.0f;
#pragma unroll
      for (int s2 = 0; s2 < u; ++s2) w[s2] *= al;
      w[u] = de;
      A *= al;
    }
  }
  // lane 8 i + u of the row's group stores token u
  const int lu = lane & 7;
  {
    float ov = 0.0f;
#pragma unroll
    for (int u = 0; u < NQ; ++u) ov = lu == u ? o[u] : ov;
    if (lu < T) sm.o[lu][rr] = ov;
  }
  // gated RMSNorm: per token, the sum of o^2 over the warp's 4 rows goes to the item's 4 CTAs
#pragma unroll
  for (int u = 0; u < NQ; ++u) o[u] *= o[u];
#pragma unroll
  for (int off = 8; off < 32; off <<= 1) {
#pragma unroll
    for (int u = 0; u < NQ; ++u) o[u] += __shfl_xor_sync(0xffffffffu, o[u], off);
  }
  // every CTA of the cluster is past its reads of the window rows / pending records (rewritten below) and has
  // initialized its part_bar
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (lu < T) {  // lane 8 c + u: token u into part[u][8 qr + warp] of the item's CTA c, completing on its part_bar
    float ss = 0.0f;
#pragma unroll
    for (int u = 0; u < NQ; ++u) ss = lu == u ? o[u] : ss;
    const int dr = kSmSplit * h + (lane >> 3);
    const uint32_t dst = cluster_addr(&sm.part[lu][8 * qr + warp], dr), bar = cluster_addr(&sm.part_bar, dr);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(dst),
                 "r"(__float_as_uint(ss)), "r"(bar)
                 : "memory");
  }
  __syncthreads();  // sm.o
  if (warp < T) {  // the item's sums of squares of token `warp` landed
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra WAIT_%=;\n}" ::"r"(part_bar)
        : "memory");
    const float ov = sm.o[warp][lane];
    float pc[kSmSplit];  // per CTA of the item: its 8 warps' sums
#pragma unroll
    for (int c = 0; c < kSmSplit; ++c) {
      const float4 a = *reinterpret_cast<const float4*>(&sm.part[warp][8 * c]);
      const float4 b = *reinterpret_cast<const float4*>(&sm.part[warp][8 * c + 4]);
      pc[c] = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
    }
    const float ss = ((pc[0] + pc[1]) + pc[2]) + pc[3];
    const float rstd = rsqrtf(ss / static_cast<float>(kD) + kEps);
    const float y = round_bf(ov * rstd * (nw * silu_f(bf2f(__ushort_as_bfloat16(zraw)))));
    const int64_t row = bos + warp;
    if (p.out) p.out[row * p.ld_out + col + lane] = __float2bfloat16(y);
    if constexpr (QL != 0) {
      const float amax = q36k::warp_max(fabsf(y));
      const uint32_t sc = mx::float_to_ue8m0(amax * (1.0f / 448.0f));
      const float inv = mx::ue8m0_to_inv_scale(sc);
      p.xq[row * kHV * kD + col + lane] = __nv_cvt_float_to_fp8(y * inv, __NV_SATFINITE, __NV_E4M3);
      if (lane == 0) p.xsf[mx::sf_offset<kL>(row, col / 32, kHV * kD / 32)] = static_cast<uint8_t>(sc);
    }
  }
  // window rows 0 .. T+1 <- old rows cr0 + 1, cr0 + 2, new inputs 0 .. T-1; conv checkpoint <- old rows jb-1 .. jb+1;
  // pending records of the new tokens
  __nv_bfloat16* const ckc =
      cdst >= 0 ? static_cast<__nv_bfloat16*>(p.ck.conv) + static_cast<int64_t>(cdst) * p.ck.conv_stride : nullptr;
  if (warp < NQ) {
    if (t < T) {
      if (qkduty) {
        *reinterpret_cast<uint2*>(win + (t + 2) * kConvDim + chd) = h == 0 ? eq[3] : ek[3];
        if (t == 0) {
          *reinterpret_cast<uint2*>(win + chd) = h == 0 ? eq[1] : ek[1];
          *reinterpret_cast<uint2*>(win + kConvDim + chd) = h == 0 ? eq[2] : ek[2];
          if (ckc) {
#pragma unroll
            for (int k = 0; k < 3; ++k) *reinterpret_cast<uint2*>(ckc + k * kConvDim + chd) = ckw[k];
          }
        }
      }
      if ((lane >> 2) == rank)
        reinterpret_cast<float4*>(pend + static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES +
                                  kPendK)[t * 32 + lane] = kx;
    }
  } else {
    uint16_t* const wv = reinterpret_cast<uint16_t*>(win + chv);
    if (vb == 0) {
      wv[0] = bf_bits(ev[1]);
      wv[kConvDim] = bf_bits(ev[2]);
      if (ckc) {
#pragma unroll
        for (int k = 0; k < 3; ++k) reinterpret_cast<uint16_t*>(ckc + chv)[k * kConvDim] = bf_bits(ckv[k]);
      }
    }
#pragma unroll
    for (int tt = 0; tt < kVT; ++tt) {
      if (vb + tt < T) {
        wv[(vb + tt + 2) * kConvDim] = bf_bits(ev[3 + tt]);
        reinterpret_cast<uint16_t*>(ph + kPendV)[(vb + tt) * kD + kSmRows * qr + lane] =
            bf_bits(sm.v[n + vb + tt][lane]);
      }
    }
  }
  if (qr == 0 && tid < T) {
    reinterpret_cast<float*>(ph + kPendDec)[tid] = sm.dec[n + tid];
    reinterpret_cast<float*>(ph + kPendBeta)[tid] = sm.beta[n + tid];
  }
}

// ---- Mid-batch decode kernel (q36k::gdn::decode_mid) ----------------------------------------------------------------
// decode_kernel's arithmetic (bitwise the same outputs, states, windows, pending records and checkpoints), scheduled by
// occupancy instead of persistence: one 512-thread CTA per (sequence, k head) unit, two per SM (<= 64 registers,
// ~105 KB of shared memory), no rings: the SM interleaves the dependent load chain of one unit with another's compute.
//  * every thread: the unit metadata (slot, cu_seqlens, checkpoint start; then n_commit, position) in two dependent
//    rounds; thread 0 issues S_0 of both items by TMA as soon as the slot is known; before the PDL wait the old window
//    rows c .. c + 2, gate parameters and pending records, after it the new tokens' qkvz rows (and ba rows unless
//    p.fold), as 16-B cp.async chunks over all threads (~1 per thread each: per-lane bulk copies issue one lane at a
//    time); with p.fold the warps of group 1 form b / a (ba_partials) before the wait;
//  * P1 (decode_kernel's) over all 16 warps;
//  * P2 (decode_kernel's arithmetic) beside the C passes: warps 2, 3, 10 the Gram tiles and from them the coefficient
//    rows, warp 11 rho, then their C pass; warps 0, 1, 8, 9 their C pass first, then the solve of v head 2 kh + h on
//    warps 8 h, 8 h + 1;
//  * per group gi (v head 2 kh + gi; warp wg: state rows 16 wg .. + 15), once the group's item block is written: W, O,
//    delta', a crossed checkpoint and S_n (over S_0 in the stage; A fragments re-read from it, not kept in registers),
//    the gated-norm (+ MXFP8) epilogue, and the TMA store of S_n (warp wg 7, never an epilogue warp).
constexpr int kMidW = 16;
constexpr int kMidNT = 32 * kMidW;
// Named barriers with immediate ids: with a register id ptxas reserves all 16 barriers of the SM for the CTA, which
// leaves room for one CTA per SM. 1: P2 (the Gram / rho warps arrive, the 4 solve warps wait; 256 threads); 2 + gi:
// group gi (256 threads); 4: rho (the rho warp arrives, the 3 Gram warps wait; 128 threads).
__device__ __forceinline__ void mid_p2_arrive() { asm volatile("bar.arrive 1, 256;" ::: "memory"); }
__device__ __forceinline__ void mid_p2_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
__device__ __forceinline__ void mid_rho_arrive() { asm volatile("bar.arrive 4, 128;" ::: "memory"); }
__device__ __forceinline__ void mid_rho_sync() { asm volatile("bar.sync 4, 128;" ::: "memory"); }
__device__ __forceinline__ void mid_group_sync(int gi) {
  if (gi == 0) {
    asm volatile("bar.sync 2, 256;" ::: "memory");
  } else {
    asm volatile("bar.sync 3, 256;" ::: "memory");
  }
}
// element i of v (i a constant after unrolling)
__device__ __forceinline__ float f4_at(const float4& v, int i) {
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

// rho(s, t) = d_{s+1} ... d_t of one v head for t = c - 1 and s = t - 1 .. -1 into rho[s + 1][t + 1] (rho[t + 1][t + 1]
// = 1): decode_kernel's rho_col (one product chain from d_t down, the same order), with the gates (dec[0 .. kMaxTok -
// 1]) read first in one round of independent shared loads. decode_kernel keeps its loop: its prep warps are off the
// critical path, and the unrolled chain costs the B >= 98 instantiations spills (+0.5% at B = 128, runs/mid-p2).
template <int kMaxTok>
__device__ __forceinline__ void rho_chain(const float* dec, int c, float (&rho)[kMaxTok + 1][kMaxTok + 2]) {
  float dv[kMaxTok];
#pragma unroll
  for (int i = 0; i < kMaxTok; ++i) dv[i] = dec[i];
  const int t = c - 1;
  float x = 1.0f;
  rho[t + 1][t + 1] = 1.0f;
#pragma unroll
  for (int s = kMaxTok - 2; s >= -1; --s) {
    if (s < t) {
      x *= dv[s + 1];
      rho[s + 1][t + 1] = x;
    }
  }
}

template <int MQ, int NP>
struct MidLay {
  using L = Lay<MQ, NP>;
  static constexpr int kLP = (L::kMaxTok + 3) / 4 * 4;  // coefficient row pitch (float4 loads)
  struct Scr {  // P2 scratch (over the input slot once P1 is done)
    float rho[2][L::kMaxTok + 1][L::kMaxTok + 2];  // [h][s + 1][t + 1] = rho(s, t), s <= t
    alignas(16) float lc[2][L::kMaxTok][kLP];      // [h][t][s] = rho(s, t) kk[s][t], s < t < NT
    alignas(16) float qc[2][8][kLP];               // [h][u][s] = rho(s, n + u) kq[s][u] (s <= n + u, u < T)
  };
  static constexpr int kOut = 2 * kStageBytes;     // S_0 of v heads 2 kh, 2 kh + 1 at 0; output slot (table, items)
  static constexpr int kIn = kOut + L::kOutBytes;  // input slot (decode_kernel's layout); after P1: Scr, o staging
  static constexpr int kOSt = kIn + (static_cast<int>(sizeof(Scr)) + 15) / 16 * 16;  // bf16 [2][MQ][kOP]
  static constexpr int kGate = kIn + L::kInBytes;  // f32 exp(g) [2][kMaxTok], beta [2][kMaxTok]
  static constexpr int kZero = kGate + (16 * L::kMaxTok + 15) / 16 * 16;  // 256 zero bytes (ldmatrix padding rows)
  static constexpr int kBar = kZero + 256;  // mbarriers: S_0 of item 0 / 1 full
  static constexpr int kSmBytes = kBar + 16 + 1024;  // + alignment slack of the dynamic smem base
  static_assert(kOSt + 2 * MQ * kOP * 2 <= kGate, "P2 scratch and o staging inside the input slot");
  static_assert(8 * 4 * 8 * 4 <= L::kTabBytes, "ba partials inside the token table");
  static_assert(kSmBytes <= 112 * 1024, "two CTAs per SM");
};

// 16-B chunk c of the unit's inputs (decode_kernel's input slot layout; a unit row of 512 channels q | k | v0 | v1 is
// 64 chunks: chunk x at channel 8 x). Before the PDL wait (c < kMidPre + (n > 0 ? 64 n + 8 : 0)): old window rows
// c .. c + 2 (192), gate parameters (16), pending keys (32 n), values of the two v heads (2 x 16 n), gates of the two v
// heads (2 x 4). After it (c < 64 T, + 8 T unless p.fold): the new tokens' qkvz rows, ba rows.
constexpr int kMidPre = 3 * 64 + 16;
__device__ __forceinline__ int unit_ch(int kh, int x) {  // global channel of chunk x of a unit row
  return chan_off(kh, x >> 4) + 8 * (x & 15);
}
template <int MQ, int NP>
__device__ __forceinline__ void mid_chunk(const DecodeParams& p, unsigned char* in, bool post, int c, int kh, int bos,
                                          int T, int slot, int n) {
  using L = Lay<MQ, NP>;
  const void* src;
  int dst;
  if (post) {
    if (c < 64 * T) {
      src = p.qkvz + static_cast<int64_t>(bos + c / 64) * p.ld_qkvz + unit_ch(kh, c % 64);
      dst = L::kInX + (c / 64) * kUnitCh * 2 + (c % 64) * 16;
    } else {
      c -= 64 * T;
      src = p.ba + static_cast<int64_t>(bos + c / 8) * p.ld_ba + 8 * (c % 8);
      dst = L::kInBa + c * 16;
    }
  } else if (c < 192) {
    src = static_cast<const __nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride +
          ((n > 0 ? n - 1 : 0) + c / 64) * kConvDim + unit_ch(kh, c % 64);
    dst = L::kInW + (c / 64) * kUnitCh * 2 + (c % 64) * 16;
  } else if (c < kMidPre) {
    src = p.par + kParNegA + 16 * (c - 192);
    dst = L::kInGP + 16 * (c - 192);
  } else {
    c -= kMidPre;
    const uint8_t* const pend0 = static_cast<const uint8_t*>(p.st.pend) +
                                 static_cast<int64_t>(slot) * p.st.pend_stride +
                                 static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES;
    if (c < 32 * n) {
      src = pend0 + kPendK + 16 * c;
      dst = L::kInPK + 16 * c;
    } else if (c < 64 * n) {
      c -= 32 * n;
      const int h = c / (16 * n), k = c % (16 * n);
      src = pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendV + 16 * k;
      dst = L::kInPV + h * NP * kD * 2 + 16 * k;
    } else {
      c -= 64 * n;
      src = pend0 + (c / 4) * Q36K_GDN_PEND_HEAD_BYTES + kPendDec + 16 * (c % 4);
      dst = L::kInPG + (c / 4) * 64 + 16 * (c % 4);
    }
  }
  cp_async16(in + dst, src, true);
}

template <int QL, int MQ, int NP>
__global__ void __launch_bounds__(kMidNT, 2)
    mid_decode_kernel(const __grid_constant__ CUtensorMap tm, const DecodeParams p) {
  using Ly = Lay<MQ, NP>;
  using ML = MidLay<MQ, NP>;
  constexpr int kMaxTok = Ly::kMaxTok, kCols = Ly::kCols, kTabBytes = Ly::kTabBytes;
  constexpr int kItNb = Ly::kItNb, kItBeta = Ly::kItBeta, kItMb = Ly::kItMb, kItAb = Ly::kItAb, kItV = Ly::kItV;
  constexpr int kItemBytes = Ly::kItemBytes;
  constexpr int kInX = Ly::kInX, kInW = Ly::kInW, kInPK = Ly::kInPK, kInPV = Ly::kInPV, kInPG = Ly::kInPG;
  constexpr int kInBa = Ly::kInBa, kInGP = Ly::kInGP;
  extern __shared__ unsigned char smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sb = (raw + 1023u) & ~1023u;
  unsigned char* const sg = smem_raw + (sb - raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gi = warp >> 3, wg = warp & 7;
  const int seq = static_cast<int>(blockIdx.x) / kHK, kh = static_cast<int>(blockIdx.x) % kHK;
  const uint32_t bar = sb + ML::kBar;  // + 8 e: S_0 of item e full
  unsigned char* const in = sg + ML::kIn;
  unsigned char* const out = sg + ML::kOut;
  __nv_bfloat16* const tab = reinterpret_cast<__nv_bfloat16*>(out);  // [hi, lo][kCols][kTP]
  unsigned char* const items = out + kTabBytes;
  float(&gdec)[2][kMaxTok] = *reinterpret_cast<float(*)[2][kMaxTok]>(sg + ML::kGate);
  float(&gbeta)[2][kMaxTok] = *reinterpret_cast<float(*)[2][kMaxTok]>(sg + ML::kGate + 8 * kMaxTok);
  if (tid == 0) {
    for (int b = 0; b < 2; ++b) mbar_init(bar + 8 * b, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid >= 32 && tid < 32 + 256 / 16) reinterpret_cast<uint4*>(sg + ML::kZero)[tid - 32] = make_uint4(0, 0, 0, 0);
  __syncthreads();
  // Before the PDL wait only reads (common/pdl.cuh rule a): step metadata, the slot's state, window rows and pending
  // records (earlier steps), conv taps and gate parameters (weights).
  const int slot = p.b.slots[seq], bos = p.b.cu_seqlens[seq], T = p.b.cu_seqlens[seq + 1] - bos;
  const int cks = p.b.ckpt_start && p.b.ckpt_dst ? p.b.ckpt_start[seq] : -1;
  const bool active = T >= 1 && T <= p.max_q;
  if (active && tid == 0) {
    const uint64_t pol = evict_first_policy();
    for (int e = 0; e < 2; ++e) {
      const uint32_t full = bar + 8 * e, st = sb + e * kStageBytes;
      mbar_expect_tx(full, kStageBytes);
      tma_load_3d(st, &tm, 0, (2 * kh + e) * kD, slot, full, pol);
      tma_load_3d(st + 16384, &tm, 64, (2 * kh + e) * kD, slot, full, pol);
      mbar_arrive(full);
    }
  }
  // conv taps 0..3 of the lane's 4 channels in channel group warp % 4, the only group this warp convolves in P1
  uint2 tw[4];
  {
    const __nv_bfloat16* const tp =
        reinterpret_cast<const __nv_bfloat16*>(p.par + kParConvW) + chan_off(kh, warp & 3) + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) tw[j] = __ldg(reinterpret_cast<const uint2*>(tp + j * kConvDim));
  }
  int n = 0, jb = 0, cdst = -1;
  if (active) {
    n = clamp_n<NP>(p.n_commit[slot]);
    jb = crossed_boundary(p.b.positions[bos], n);
    if (jb > 0 && cks >= 0) cdst = p.b.ckpt_dst[cks];
    const int npre = kMidPre + (n > 0 ? 64 * n + 8 : 0);
    for (int c = tid; c < npre; c += kMidNT) mid_chunk<MQ, NP>(p, in, false, c, kh, bos, T, slot, n);
  }
  if (p.fold && gi == 1 && active) {
    // b / a of the unit's two v heads for its new tokens (decode_kernel's ba_unit) before the wait: w_ba is a weight,
    // the batch metadata is uploaded before the step, and xn is two launches back (common/pdl.cuh rule b; L2 loads).
    // The partials go through the token table (written in P1 only), the rows into the input slot's ba rows.
    float(&red)[kCW][4][8] = *reinterpret_cast<float(*)[kCW][4][8]>(out);
    ba_partials(p, kh, bos, T, wg, lane, red);
    mid_group_sync(1);
    const int gt = 32 * wg + lane;
    if (gt < 4 * T) {
      const int r = gt & 3, t = gt >> 2;
      float v = red[0][r][t];
#pragma unroll
      for (int q = 1; q < kCW; ++q) v += red[q][r][t];
      reinterpret_cast<__nv_bfloat16*>(in + kInBa)[t * Q36K_GDN_BA_DIM + (r & 2 ? kHV : 0) + 2 * kh + (r & 1)] =
          __float2bfloat16(v);
    }
  }
  q36k::pdl_wait();  // qkvz / ba rows; xq / xsf / out may still be read by the predecessor
  q36k::pdl_trigger();
  if constexpr (QL != 0) {
    if (blockIdx.x == 0) zero_sf_pad<QL>(p.xsf, p.q_m, tid, kMidNT);
  }
  if (active) {
    const int npost = p.fold ? 64 * T : 72 * T;
    for (int c = tid; c < npost; c += kMidNT) mid_chunk<MQ, NP>(p, in, true, c, kh, bos, T, slot, n);
  }
  cp_async_wait_all();
  __syncthreads();  // inputs (and with p.fold the b / a rows of group 1) in shared memory
  if (!active) {
    if (T > p.max_q) {  // oversize: zero outputs (and scales) of the two v heads
      for (int k = tid; k < T * 2 * kD; k += kMidNT) {
        const int64_t r = bos + k / (2 * kD);
        const int c = 2 * kh * kD + k % (2 * kD);
        if (p.out) p.out[r * p.ld_out + c] = __float2bfloat16(0.0f);
        if constexpr (QL != 0) p.xq[r * kHV * kD + c] = 0;
      }
      if constexpr (QL != 0) {
        constexpr mx::SfLayout kL = QL == 1 ? mx::SfLayout::R8c4 : mx::SfLayout::R128c4;
        for (int k = tid; k < T * 8; k += kMidNT)
          p.xsf[mx::sf_offset<kL>(bos + k / 8, 8 * kh + k % 8, kHV * kD / 32)] = 0;
      }
    }
    return;
  }
  const int NT = n + T, NC = NT + T;

  // ---- P1 (decode_kernel's p1 over 16 warps) ------------------------------------------------------------------------
  {
    uint8_t* const pend0 = static_cast<uint8_t*>(p.st.pend) + static_cast<int64_t>(slot) * p.st.pend_stride +
                           static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES;
    __nv_bfloat16* const win = static_cast<__nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride;
    if (cdst >= 0) {  // conv checkpoint: old window rows jb - 1 .. jb + 1, read before the rewrite below
      __nv_bfloat16* const ck = static_cast<__nv_bfloat16*>(p.ck.conv) + static_cast<int64_t>(cdst) * p.ck.conv_stride;
      if (warp < 12) {
        const int o = (warp >> 2) * kConvDim + chan_off(kh, warp & 3) + 4 * lane;
        *reinterpret_cast<uint2*>(ck + o) = *reinterpret_cast<const uint2*>(win + (jb - 1) * kConvDim + o);
      }
      __syncthreads();
    }
    {
      // conv of tokens t0 = warp / 4 and t0 + 4 (q = warp, warp + 16 of decode_kernel's (channel group, token)
      // pairs), channel group g = warp % 4 (q, k, v0, v1), interleaved: the second task (warps 0 .. 7) otherwise
      // doubles the P1 latency. A token >= T recomputes token t0 and is not stored.
      const int g = warp & 3, t0 = warp >> 2;
      const int co = (g * kD + 4 * lane) * 2;  // byte offset of the lane's channels in a unit row
      const int tk[2] = {t0, t0 + 4 < T ? t0 + 4 : t0};
      float acc[2][4] = {};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint2 wv = tw[j];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int si = tk[e] + j;  // conv input: old window rows c .. c + 2, then the new inputs
          const uint2 xv = *reinterpret_cast<const uint2*>(
              in + (si < 3 ? kInW + si * kUnitCh * 2 : kInX + (si - 3) * kUnitCh * 2) + co);
          acc[e][0] = fmaf(bf_lo(wv.x), bf_lo(xv.x), acc[e][0]);
          acc[e][1] = fmaf(bf_hi(wv.x), bf_hi(xv.x), acc[e][1]);
          acc[e][2] = fmaf(bf_lo(wv.y), bf_lo(xv.y), acc[e][2]);
          acc[e][3] = fmaf(bf_hi(wv.y), bf_hi(xv.y), acc[e][3]);
        }
      }
      uint2 cr[2];
#pragma unroll
      for (int e = 0; e < 2; ++e)
        cr[e] = make_uint2(pack_bf2(silu_f(acc[e][0]), silu_f(acc[e][1])),
                           pack_bf2(silu_f(acc[e][2]), silu_f(acc[e][3])));
      const bool st[2] = {t0 < T, t0 + 4 < T};
      if (g >= 2) {  // value rows: new pending records and item value rows n + t
        const int h = g - 2;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          if (st[e]) {
            *reinterpret_cast<uint2*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendV + tk[e] * kD * 2 + lane * 8) =
                cr[e];
            *reinterpret_cast<uint2*>(items + h * kItemBytes + kItV + (n + tk[e]) * kD * 2 + lane * 8) = cr[e];
          }
        }
      } else {  // q (scaled) / k: L2-normalised, table rows (k: n + t, q: NT + t)
        float val[2][4], ss[2] = {0.0f, 0.0f};
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          val[e][0] = bf_lo(cr[e].x);
          val[e][1] = bf_hi(cr[e].x);
          val[e][2] = bf_lo(cr[e].y);
          val[e][3] = bf_hi(cr[e].y);
#pragma unroll
          for (int k = 0; k < 4; ++k) ss[e] = fmaf(val[e][k], val[e][k], ss[e]);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
          for (int e = 0; e < 2; ++e) ss[e] += __shfl_xor_sync(0xffffffffu, ss[e], off);
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float s = g == 0 ? rsqrtf(ss[e] + kEps) * kQScale : rsqrtf(ss[e] + kEps);
          const float4 x = make_float4(val[e][0] * s, val[e][1] * s, val[e][2] * s, val[e][3] * s);
          uint2 hi, lo;
          split2(x.x, x.y, hi.x, lo.x);
          split2(x.z, x.w, hi.y, lo.y);
          if (st[e]) {
            const int row = g == 0 ? NT + tk[e] : n + tk[e];
            *reinterpret_cast<uint2*>(tab + row * kTP + 4 * lane) = hi;
            *reinterpret_cast<uint2*>(tab + (kCols + row) * kTP + 4 * lane) = lo;
            if (g == 1) *reinterpret_cast<float4*>(pend0 + kPendK + tk[e] * kD * 4 + lane * 16) = x;
          }
        }
      }
    }
    // window rewrite: rows 0 .. T+1 <- old rows c + 1, c + 2, new inputs 0 .. T-1 (the CTA owns these channels)
    for (int q = warp; q < 4 * (T + 2); q += kMidW) {
      const int g = q & 3, r = q >> 2;
      const unsigned char* const src = r < 2 ? in + kInW + (1 + r) * kUnitCh * 2 : in + kInX + (r - 2) * kUnitCh * 2;
      *reinterpret_cast<uint2*>(win + r * kConvDim + chan_off(kh, g) + 4 * lane) =
          *reinterpret_cast<const uint2*>(src + (g * kD + 4 * lane) * 2);
    }
    // pending tokens: keys -> table rows 0 .. n-1, values -> item value rows 0 .. n-1
    for (int k = tid; k < n * 32; k += kMidNT) {
      const int t = k >> 5, l = k & 31;
      const float4 x = *reinterpret_cast<const float4*>(in + kInPK + (t * kD + 4 * l) * 4);
      uint2 hi, lo;
      split2(x.x, x.y, hi.x, lo.x);
      split2(x.z, x.w, hi.y, lo.y);
      *reinterpret_cast<uint2*>(tab + t * kTP + 4 * l) = hi;
      *reinterpret_cast<uint2*>(tab + (kCols + t) * kTP + 4 * l) = lo;
    }
    for (int k = tid; k < 2 * n * 16; k += kMidNT) {
      const int h = k / (n * 16), r = k % (n * 16);
      *reinterpret_cast<uint4*>(items + h * kItemBytes + kItV + r * 16) =
          *reinterpret_cast<const uint4*>(in + kInPV + h * NP * kD * 2 + r * 16);
    }
    // gates: pending ones from the records, new ones from ba; new ones into the pending records
    if (tid < 2 * kMaxTok) {
      const int h = tid / kMaxTok, t = tid % kMaxTok;
      if (t < n) {
        gdec[h][t] = reinterpret_cast<const float*>(in + kInPG + h * 64)[t];
        gbeta[h][t] = reinterpret_cast<const float*>(in + kInPG + h * 64)[8 + t];
      }
    }
    if (tid >= 32 && tid < 32 + 2 * T) {
      const int u = (tid - 32) >> 1, h = tid & 1, hv = 2 * kh + h;
      const __nv_bfloat16* const bar_ = reinterpret_cast<const __nv_bfloat16*>(in + kInBa) + u * Q36K_GDN_BA_DIM;
      const float* const gp = reinterpret_cast<const float*>(in + kInGP);  // -exp(A_log) [32], dt_bias [32]
      const float dv = expf(gp[hv] * softplus_f(bf2f(bar_[kHV + hv]) + gp[kHV + hv]));
      const float bv = sigmoid_f(bf2f(bar_[hv]));
      gdec[h][n + u] = dv;
      gbeta[h][n + u] = bv;
      reinterpret_cast<float*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendDec)[u] = dv;
      reinterpret_cast<float*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendBeta)[u] = bv;
    }
  }
  __syncthreads();  // table, value rows, gates; the input slot is free (P2 scratch, o staging)

  const int g = lane >> 2, tq = lane & 3;
  const int arow = 16 * wg + (lane & 15);
  const int btok = (lane & 7) + 8 * (lane >> 4), bcol = 8 * ((lane >> 3) & 1);
  const uint32_t zero = sb + ML::kZero;  // table / value rows beyond the written ones read zeros
  const uint32_t st0 = sb + gi * kStageBytes;
  const uint32_t ot = sb + ML::kOut;                     // token table
  const uint32_t oi = ot + kTabBytes + gi * kItemBytes;  // item block of v head 2 kh + gi
  const unsigned char* const oip = items + gi * kItemBytes;
  // C = S_0 [table] of the warp's rows: c0 (columns 0..7), c1 (8..15); hi and lo terms accumulate separately (24
  // columns: columns 16..23 hold only queries; their tile is formed with O below, when NC > 16)
  float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const auto c_pass = [&]() {
    mbar_wait(bar + 8 * gi, 0);
    float c0l[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c1l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool two = NC > 8;
    const uint32_t tbh = btok < NC ? ot + (btok * kTP + bcol) * 2 : zero + bcol * 2;
    const uint32_t tbl = btok < NC ? tbh + kCols * kTabRow : tbh;
#pragma unroll
    for (int kt = 0; kt < kD / 16; ++kt) {
      uint32_t a[4], bh[4], bl[4];
      ldsm_x4(a, st0 + st_off(arow, 2 * kt + (lane >> 4)));
      ldsm_x4(bh, tbh + kt * 32);
      ldsm_x4(bl, tbl + kt * 32);
      mma16816(c0, a, bh[0], bh[1]);
      mma16816(c0l, a, bl[0], bl[1]);
      if (two) {
        mma16816(c1, a, bh[2], bh[3]);
        mma16816(c1l, a, bl[2], bl[3]);
      }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      c0[e] += c0l[e];
      c1[e] += c1l[e];
    }
  };

  // ---- P2 (decode_kernel's prep-warp arithmetic), off the C passes ------------------------------------------------
  // Warp 11 rho of both v heads; warps 2, 3, 10 the Gram tiles 0, 1, 2 (tile 2 only with 24 columns and NC > 16), and
  // from them (rho barrier) the coefficient rows of both v heads. Then these warps arrive at the P2 barrier and run
  // their C pass; warps 0, 1 / 8, 9 run their C pass meanwhile, then (P2 barrier) the solve of v head 2 kh + gi; the
  // other warps their C pass.
  typename ML::Scr& sc = *reinterpret_cast<typename ML::Scr*>(in);
  if (wg == 2 || wg == 3) {
    if (gi == 0 || wg == 2) {
      // Gram k_s . col_j by mma over column tile ct (columns 8 ct .. 8 ct + 7)
      const int ct = gi == 0 ? wg - 2 : 2;
      const bool tile = kCols == 16 ? ct < 2 : 8 * ct < NC;
      float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (tile) {
        const uint32_t ta = smem_u32(tab + (lane & 15) * kTP + 8 * (lane >> 4));
        const uint32_t tb = smem_u32(tab + ((lane >> 4) * kCols + 8 * ct + (lane & 7)) * kTP + 8 * ((lane >> 3) & 1));
#pragma unroll
        for (int kt = 0; kt < kD / 16; ++kt) {
          uint32_t ah[4], al[4], b[4];
          ldsm_x4(ah, ta + kt * 32);
          ldsm_x4(al, ta + kCols * kTabRow + kt * 32);
          ldsm_x4(b, tb + kt * 32);  // hi (k 0..7, 8..15), lo (k 0..7, 8..15) of columns 8 ct ..
          mma16816(d, ah, b[0], b[1]);
          mma16816(d, ah, b[2], b[3]);
          mma16816(d, al, b[0], b[1]);
        }
      }
      mid_rho_sync();
      if (tile) {
        // the lane's Gram entries (s, jj): rows g, g + 8, columns 8 ct + 2 tq, + 1 -> lc[h][jj][s] (s < jj < NT),
        // qc[h][u][s] (jj = NT + u < NC, s <= n + u = jj - T)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int s = g + 8 * (e >> 1), jj = 8 * ct + 2 * tq + (e & 1);
          if (jj < NT) {
            if (s < jj) {
              sc.lc[0][jj][s] = sc.rho[0][s + 1][jj + 1] * d[e];
              sc.lc[1][jj][s] = sc.rho[1][s + 1][jj + 1] * d[e];
            }
          } else if (jj < NC && s <= jj - T) {
            sc.qc[0][jj - NT][s] = sc.rho[0][s + 1][jj - T + 1] * d[e];
            sc.qc[1][jj - NT][s] = sc.rho[1][s + 1][jj - T + 1] * d[e];
          }
        }
      }
    } else {
      // rho(s, t) of v head 2 kh + h for t = c - 1 (h = lane / 16, c = lane % 16)
      static_assert(kMaxTok < 16, "rho: c = lane % 16 <= NT");
      const int h = lane >> 4, c = lane & 15;
      if (c <= NT) rho_chain<kMaxTok>(gdec[h], c, sc.rho[h]);
      mid_rho_arrive();
    }
    mid_p2_arrive();
    c_pass();
  } else {
    c_pass();
  }
  if (wg < 2) {
    mid_p2_sync();  // rho, coefficient rows
    // Warp 8 h (wg 0) writes M, warp 8 h + 1 Ahat and the rest of the item block of v head 2 kh + h, h = gi.
    const int h = gi;
    const float(&R)[kMaxTok + 1][kMaxTok + 2] = sc.rho[h];
    const float* const beta = gbeta[h];
    unsigned char* const blk = items + h * kItemBytes;
    {
      // column j of A = (I + L)^-1 by forward substitution (L[t][s] = beta_t lc[t][s]) in registers; wg 0:
      // j = lane % 16, rows u = 4 (lane / 16) .. + 3 of [M ; diag(G)]; wg 1: j = lane % 8, rows
      // t = 4 (lane / 16) .. + 3 of Ahat (lane bit 3: S_n / checkpoint). Rows t >= NT (whose x[t] is never read)
      // run on unwritten coefficient rows: no branch per row, so the row loads issue ahead of the chain.
      const bool mrole = wg == 0;
      const int j = mrole ? lane & 15 : lane & 7, half = lane >> 4;
      float x[kMaxTok];
#pragma unroll
      for (int t = 0; t < kMaxTok; ++t) {
        const float4* const lr = reinterpret_cast<const float4*>(sc.lc[h][t]);  // lc row t, s < t
        float4 l[ML::kLP / 4];
#pragma unroll
        for (int q = 0; q < (t + 3) / 4; ++q) l[q] = lr[q];
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < t; ++s) acc = fmaf(f4_at(l[s / 4], s % 4), x[s], acc);
        x[t] = fmaf(-beta[t], acc, t == j ? 1.0f : 0.0f);
      }
      if (mrole) {  // M[j][u] = sum_s A[s][j] qc[s][u] (A[s][j] = 0 for s < j)
        __nv_bfloat16* const mb = reinterpret_cast<__nv_bfloat16*>(blk + kItMb);
#pragma unroll
        for (int uu = 0; uu < 4; ++uu) {
          const int u = 4 * half + uu;
          const float4* const qr = reinterpret_cast<const float4*>(sc.qc[h][u]);  // qc row u, s <= n + u
          float4 q4[ML::kLP / 4];
#pragma unroll
          for (int q = 0; q < ML::kLP / 4; ++q) q4[q] = qr[q];
          float m = 0.0f;
#pragma unroll
          for (int s = 0; s < kMaxTok; ++s)
            if (s <= n + u) m = fmaf(x[s], f4_at(q4[s / 4], s % 4), m);
          if (u >= T || j >= NT) m = u < T && j == NT + u ? R[0][n + u + 1] : 0.0f;
          split1(m, mb[u * kCols + j], mb[8 * kCols + u * kCols + j]);
        }
        if constexpr (kCols > 16) {  // columns 16 ..: only diag(G) entries (j = NT + u; NT <= kMaxTok < 16)
          for (int e = lane; e < 8 * (kCols - 16); e += 32) {
            const int u = e / (kCols - 16), jj = 16 + e % (kCols - 16);
            const float m = u < T && jj == NT + u ? R[0][n + u + 1] : 0.0f;
            split1(m, mb[u * kCols + jj], mb[8 * kCols + u * kCols + jj]);
          }
        }
      } else {
        const int which = (lane >> 3) & 1;  // Ahat of S_n (m = n) or, if a checkpoint is written, of S_jb
        if (which == 0 || cdst >= 0) {
          __nv_bfloat16* const ab = reinterpret_cast<__nv_bfloat16*>(blk + kItAb);
          const int m = which ? jb : n;
#pragma unroll
          for (int tt = 0; tt < 4; ++tt) {
            const int t = 4 * half + tt;
            const float xt = half ? x[4 + tt] : x[tt];  // x[t] without dynamic register indexing
            const float a = (t < m && j <= t) ? R[t + 1][m] * xt : 0.0f;
            __nv_bfloat16 hi, lo;
            split1(a, hi, lo);
            __nv_bfloat16* const o = ab + which * 256 + t * 16;  // [which][hi, lo][t][16]
            o[j] = hi;
            o[8 + j] = hi;
            o[128 + j] = lo;
            o[128 + 8 + j] = __float2bfloat16(0.0f);
          }
        }
        if (lane < kCols) {
          const int c = lane;
          reinterpret_cast<float*>(blk + kItNb)[c] = c < NT ? -beta[c] * R[0][c + 1] : (c < NT + T ? 1.0f : 0.0f);
          reinterpret_cast<float*>(blk + kItBeta)[c] = c < NT ? beta[c] : 0.0f;
          if (c == 7) reinterpret_cast<float*>(blk)[7] = R[0][n];   // ItemHdr::gn
          if (c == 8) reinterpret_cast<float*>(blk)[8] = R[0][jb];  // ItemHdr::gjb
        }
      }
    }
  }
  mid_group_sync(gi);  // the group's item block

  // ---- State passes of item (unit, v head 2 kh + gi): decode_kernel's consumers ------------------------------------
  const int hv = 2 * kh + gi;
  uint2 zv = make_uint2(0, 0);  // z of token wg (epilogue), loaded early
  if (wg < T)
    zv = __ldg(reinterpret_cast<const uint2*>(p.qkvz + static_cast<int64_t>(bos + wg) * p.ld_qkvz + kZCol + hv * kD +
                                              4 * lane));
  const ItemHdr& ihd = *reinterpret_cast<const ItemHdr*>(oip);
  // W = nb o C + beta o v = [u | S_0 q | 0] as hi / lo A fragments
  uint32_t wh[4], wl[4];
  {
    // values [token][row] -> A fragment of V^T (rows 16 wg .., tokens 0..15) = C-fragment order of the W tiles
    const uint32_t va = btok < NT ? oi + kItV + (btok * kD + 16 * wg + bcol) * 2 : zero;
    uint32_t vf[4];
    ldsm_x4_t(vf, va);
    const float* const nbp = reinterpret_cast<const float*>(oip + kItNb);
    const float* const bep = reinterpret_cast<const float*>(oip + kItBeta);
    const float2 nb0 = *reinterpret_cast<const float2*>(nbp + 2 * tq);
    const float2 nb1 = *reinterpret_cast<const float2*>(nbp + 8 + 2 * tq);
    const float2 be0 = *reinterpret_cast<const float2*>(bep + 2 * tq);
    const float2 be1 = *reinterpret_cast<const float2*>(bep + 8 + 2 * tq);
    const float w[8] = {fmaf(nb0.x, c0[0], be0.x * bf_lo(vf[0])), fmaf(nb0.y, c0[1], be0.y * bf_hi(vf[0])),
                        fmaf(nb0.x, c0[2], be0.x * bf_lo(vf[1])), fmaf(nb0.y, c0[3], be0.y * bf_hi(vf[1])),
                        fmaf(nb1.x, c1[0], be1.x * bf_lo(vf[2])), fmaf(nb1.y, c1[1], be1.y * bf_hi(vf[2])),
                        fmaf(nb1.x, c1[2], be1.x * bf_lo(vf[3])), fmaf(nb1.y, c1[3], be1.y * bf_hi(vf[3]))};
#pragma unroll
    for (int q = 0; q < 4; ++q) split2(w[2 * q], w[2 * q + 1], wh[q], wl[q]);
  }
  __nv_bfloat16* const ost = reinterpret_cast<__nv_bfloat16*>(sg + ML::kOSt) + gi * MQ * kOP;
  {  // O = W [M ; diag(G)] -> bf16 o staging [token][row]
    const int m = lane >> 3;
    uint32_t mb[4];
    ldsm_x4(mb, oi + kItMb + (m >> 1) * (16 * kCols) + (lane & 7) * (2 * kCols) + (m & 1) * 16);
    float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mma16816(o4, wh, mb[0], mb[1]);
    mma16816(o4, wl, mb[0], mb[1]);
    mma16816(o4, wh, mb[2], mb[3]);
    if constexpr (kCols > 16) {
      if (NC > 16) {
        // decode_kernel's third column tile (packed, or a hi and a lo tile), S_0 A fragments re-read from the stage
        const int rr = lane & 7;
        float s2[4];
        if constexpr (Ly::kPacked) {
          const int coff = bcol + 16 * (lane >> 4);
          const uint32_t tb2 =
              16 + (rr & 3) < NC ? ot + (((rr < 4 ? 0 : kCols) + 16 + (rr & 3)) * kTP + coff) * 2 : zero + coff * 2;
          float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c2b[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // even / odd k tiles
#pragma unroll
          for (int kp = 0; kp < kD / 32; ++kp) {
            uint32_t b2[4], a0[4], a1[4];
            ldsm_x4(b2, tb2 + kp * 64);
            ldsm_x4(a0, st0 + st_off(arow, 4 * kp + (lane >> 4)));
            ldsm_x4(a1, st0 + st_off(arow, 4 * kp + 2 + (lane >> 4)));
            mma16816(c2, a0, b2[0], b2[1]);
            mma16816(c2b, a1, b2[2], b2[3]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            c2[e] += c2b[e];
            s2[e] = c2[e] + __shfl_down_sync(0xffffffffu, c2[e], 2);
          }
        } else {
          const uint32_t tb2 = 16 + rr < NC ? ot + (((lane >> 4) * kCols + 16 + rr) * kTP + bcol) * 2 : zero + bcol * 2;
          float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c2l[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // hi / lo terms
#pragma unroll
          for (int kt = 0; kt < kD / 16; ++kt) {
            uint32_t b2[4], a0[4];
            ldsm_x4(b2, tb2 + kt * 32);
            ldsm_x4(a0, st0 + st_off(arow, 2 * kt + (lane >> 4)));
            mma16816(c2, a0, b2[0], b2[1]);
            mma16816(c2l, a0, b2[2], b2[3]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) s2[e] = c2[e] + c2l[e];
        }
        constexpr int kW2 = Ly::kPacked ? 2 : 4;
        uint32_t ah[4] = {0u, 0u, 0u, 0u}, al[4] = {0u, 0u, 0u, 0u};
        if (tq < kW2) {
          const float2 nb2 =
              *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(oip + kItNb) + 16 + 2 * tq);
          split2(nb2.x * s2[0], nb2.y * s2[1], ah[0], al[0]);
          split2(nb2.x * s2[2], nb2.y * s2[3], ah[1], al[1]);
        }
        uint32_t mb2[4];  // hi, hi, lo, lo of columns 16..23 (lanes 8..15 / 24..31 duplicate)
        ldsm_x4(mb2, oi + kItMb + (m >> 1) * (16 * kCols) + (lane & 7) * (2 * kCols) + 32);
        mma16816(o4, ah, mb2[0], 0u);
        mma16816(o4, al, mb2[0], 0u);
        mma16816(o4, ah, mb2[2], 0u);
      }
    }
    const int r0 = 16 * wg + g;
    if (2 * tq < T) {
      ost[2 * tq * kOP + r0] = __float2bfloat16(o4[0]);
      ost[2 * tq * kOP + r0 + 8] = __float2bfloat16(o4[2]);
    }
    if (2 * tq + 1 < T) {
      ost[(2 * tq + 1) * kOP + r0] = __float2bfloat16(o4[1]);
      ost[(2 * tq + 1) * kOP + r0 + 8] = __float2bfloat16(o4[3]);
    }
  }
  if (n > 0) {  // crossed checkpoint S_jb (direct stores), then S_n over S_0 in shared memory
    const uint32_t au[4] = {wh[0], wh[1], wl[0], wl[1]};
    const int m = lane >> 3, kr = lane & 7;
    const uint32_t kaddr = kr < NC ? ot + (((m & 1) * kCols + kr) * kTP + 8 * (m >> 1)) * 2 : zero + 8 * (m >> 1) * 2;
    uint32_t a[8][4];  // S_0 A fragments of the warp's rows (both passes read them before the S_n pass writes)
#pragma unroll
    for (int kt = 0; kt < kD / 16; ++kt) ldsm_x4(a[kt], st0 + st_off(arow, 2 * kt + (lane >> 4)));
    if (cdst >= 0) {
      uint32_t ad[4];
      delta_frag(au, oi + kItAb + 512, lane, ad);
      __nv_bfloat16* const dst = static_cast<__nv_bfloat16*>(p.ck.ssm) + static_cast<int64_t>(cdst) * p.ck.ssm_stride +
                                 static_cast<int64_t>(hv) * kD * kD;
      state_pass<true>(a, ad, ihd.gjb, kaddr, st0, wg, lane, dst);
    }
    uint32_t ad[4];
    delta_frag(au, oi + kItAb, lane, ad);
    state_pass<false>(a, ad, ihd.gn, kaddr, st0, wg, lane, nullptr);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  mid_group_sync(gi);  // o staging and S_n of the group's rows written
  const bool storer = wg == kCW - 1 && lane == 0 && n > 0;  // wg 7: never an epilogue warp (T <= 6)
  if (storer) {
    const uint64_t pol = evict_first_policy();
    tma_store_3d(&tm, 0, hv * kD, slot, st0, pol);
    tma_store_3d(&tm, 64, hv * kD, slot, st0 + 16384, pol);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  }
  if (wg < T) {  // gated RMSNorm epilogue: warp t, values 4 lane .. 4 lane + 3
    const int t = wg;
    const float4 nw = __ldg(reinterpret_cast<const float4*>(p.par + kParNormW) + lane);
    const uint2 ou = *reinterpret_cast<const uint2*>(ost + t * kOP + 4 * lane);
    const float ov[4] = {bf_lo(ou.x), bf_hi(ou.x), bf_lo(ou.y), bf_hi(ou.y)};
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) ss = fmaf(ov[k], ov[k], ss);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float rstd = rsqrtf(ss / static_cast<float>(kD) + kEps);
    const float ga[4] = {nw.x * silu_f(bf_lo(zv.x)), nw.y * silu_f(bf_hi(zv.x)), nw.z * silu_f(bf_lo(zv.y)),
                         nw.w * silu_f(bf_hi(zv.y))};
    const uint2 y = make_uint2(pack_bf2(ov[0] * rstd * ga[0], ov[1] * rstd * ga[1]),
                               pack_bf2(ov[2] * rstd * ga[2], ov[3] * rstd * ga[3]));
    const int64_t row = bos + t;
    if (p.out) *reinterpret_cast<uint2*>(p.out + row * p.ld_out + hv * kD + 4 * lane) = y;
    if constexpr (QL != 0) {
      const float yv[4] = {bf_lo(y.x), bf_hi(y.x), bf_lo(y.y), bf_hi(y.y)};
      quant4_store<QL>(yv, p.xq, p.xsf, row, hv * kD + 4 * lane);
    }
  }
  if (storer) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");  // the stage stays valid until read
}

// ---- Three-per-SM mid decode kernel (q36k::gdn::decode_mid3) -------------------------------------------------------
// mid_decode_kernel's arithmetic (bitwise the same results) in a 256-thread CTA with ~72 KB of shared memory and <= 80
// registers per thread, so three units fit on an SM (one wave up to 3 SMs / 16 = 39 sequences on 212 SMs, where the
// mid kernel's 2 CTAs per SM need a second wave from 27). S_0 of v head 2 kh (item 0) comes by TMA into the one stage
// as in the mid kernel; S_0 of v head 2 kh + 1 (item 1) is register-resident: warp w loads rows 16 w .. 16 w + 15 by
// 16-B global loads (8 per lane) before the PDL wait and forms the mma A fragments by a 4 x 4 transpose within each
// lane quad, so its C, checkpoint and S_n passes use exactly the operands the stage's ldmatrix gives; its checkpoint
// and S_n go straight to global memory (16-B stores after the inverse transpose). Warp w takes rows 16 w .. of both
// items (item 1 first, so its 32 state registers are free before item 0's pass loads its A fragments). P1: conv
// (channel group w % 4, tokens w / 4, + 2, + 4 interleaved), the rest as the mid kernel's over 8 warps. P2: warps 2,
// 3, 4 the Gram tiles, warp 5 rho, then their C passes; warps 0, 1 (v head 2 kh) and 6, 7 (2 kh + 1) their C passes,
// then the solve. Epilogue: the 2 T (item, token) tasks over the 8 warps. p.fold: b / a by all 8 warps (K split =
// warp) before the wait, in two K-group rounds of loads. Instantiated for (MQ, NP) = (5, 6), (6, 6) (the (7, 7)
// layout does not fit three per SM).
constexpr int kM3W = 8;
constexpr int kM3NT = 32 * kM3W;
__device__ __forceinline__ void m3_p2_arrive() { asm volatile("bar.arrive 1, 256;" ::: "memory"); }
__device__ __forceinline__ void m3_p2_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
__device__ __forceinline__ void m3_rho_arrive() { asm volatile("bar.arrive 2, 128;" ::: "memory"); }
__device__ __forceinline__ void m3_rho_sync() { asm volatile("bar.sync 2, 128;" ::: "memory"); }

template <int MQ, int NP>
struct Mid3Lay {
  using L = Lay<MQ, NP>;
  using Scr = typename MidLay<MQ, NP>::Scr;
  static constexpr int kOut = kStageBytes;         // S_0 of v head 2 kh at 0; output slot (table, items)
  static constexpr int kIn = kOut + L::kOutBytes;  // input slot; after P1: Scr, o staging
  static constexpr int kOSt = kIn + (static_cast<int>(sizeof(Scr)) + 15) / 16 * 16;  // bf16 [2][MQ][kOP]
  static constexpr int kGate = kIn + L::kInBytes;  // f32 exp(g) [2][kMaxTok], beta [2][kMaxTok]
  static constexpr int kZero = kGate + (16 * L::kMaxTok + 15) / 16 * 16;  // 256 zero bytes
  static constexpr int kBar = kZero + 256;                                // mbarrier: S_0 of item 0 full
  static constexpr int kSmBytes = kBar + 16 + 1024;  // + alignment slack of the dynamic smem base
  static_assert(kOSt + 2 * MQ * kOP * 2 <= kGate, "P2 scratch and o staging inside the input slot");
  static_assert(8 * 4 * 8 * 4 <= L::kTabBytes, "ba partials inside the token table");
  static_assert(3 * (kSmBytes + 1024) <= 228 * 1024, "three CTAs per SM (1 KB reserved per CTA)");
};

// S_0 rows 16 w + g, 16 w + g + 8 (g = lane / 4) of a head (bf16 [128][128] at `head`): lane quad tq loads 16-B
// chunks 4 j + tq (j = 0..3) of both rows into the A-fragment slots m3_state_frag transposes in place.
__device__ __forceinline__ void m3_state_load(const __nv_bfloat16* head, int w, int lane, uint32_t (&a)[8][4]) {
  const int g = lane >> 2, tq = lane & 3;
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const __nv_bfloat16* const row = head + (16 * w + g + 8 * rh) * kD;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 v = __ldcs(reinterpret_cast<const uint4*>(row + 8 * (4 * j + tq)));
      a[2 * j][rh] = v.x;
      a[2 * j][2 + rh] = v.y;
      a[2 * j + 1][rh] = v.z;
      a[2 * j + 1][2 + rh] = v.w;
    }
  }
}
// 4 x 4 transpose of 32-bit words across the lanes tq = 0..3 of a quad (lane tq: row tq in, column tq out)
__device__ __forceinline__ void quad_t(uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3, int tq) {
  const bool b1 = tq & 2, b0 = tq & 1;
  {
    uint32_t s0 = b1 ? x0 : x2, s1 = b1 ? x1 : x3;
    s0 = __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 = __shfl_xor_sync(0xffffffffu, s1, 2);
    if (b1) {
      x0 = s0;
      x1 = s1;
    } else {
      x2 = s0;
      x3 = s1;
    }
  }
  {
    uint32_t s0 = b0 ? x0 : x1, s1 = b0 ? x2 : x3;
    s0 = __shfl_xor_sync(0xffffffffu, s0, 1);
    s1 = __shfl_xor_sync(0xffffffffu, s1, 1);
    if (b0) {
      x0 = s0;
      x2 = s1;
    } else {
      x1 = s0;
      x3 = s1;
    }
  }
}
// After m3_state_load: lane (g, tq) slot a[kt][e] holds word 8 kt + tq (+ 4 for e >= 2) of row g (+ 8 for odd e),
// i.e. ldmatrix's A fragment of k tile kt.
__device__ __forceinline__ void m3_state_frag(int lane, uint32_t (&a)[8][4]) {
  const int tq = lane & 3;
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
    for (int j = 0; j < 4; ++j) quad_t(a[2 * j][rh], a[2 * j][2 + rh], a[2 * j + 1][rh], a[2 * j + 1][2 + rh], tq);
  }
}
// state_pass<true> over register-resident S_0 A fragments (m3_state_frag): the same arithmetic; per k-tile pair the
// lane quad transposes its result words back (quad_t), so each lane stores 16-B chunk 4 j + tq of rows g, g + 8.
__device__ __forceinline__ void m3_state_pass(const uint32_t (&a)[8][4], const uint32_t (&ad)[4], float gv,
                                              uint32_t kaddr, int w, int lane, __nv_bfloat16* dst) {
  const int g = lane >> 2, tq = lane & 3;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t r[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int kt = 2 * j + kk;
      uint32_t kb[4];
      ldsm_x4_t(kb, kaddr + kt * 32);
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        float cc[4] = {gv * bf_lo(a[kt][2 * hf]), gv * bf_hi(a[kt][2 * hf]), gv * bf_lo(a[kt][2 * hf + 1]),
                       gv * bf_hi(a[kt][2 * hf + 1])};
        mma16816(cc, ad, kb[2 * hf], kb[2 * hf]);
        mma16816(cc, ad, kb[2 * hf + 1], 0u);
        r[kk][2 * hf] = pack_bf2(cc[0], cc[1]);
        r[kk][2 * hf + 1] = pack_bf2(cc[2], cc[3]);
      }
    }
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      quad_t(r[0][rh], r[0][2 + rh], r[1][rh], r[1][2 + rh], tq);
      *reinterpret_cast<uint4*>(dst + (16 * w + g + 8 * rh) * kD + 8 * (4 * j + tq)) =
          make_uint4(r[0][rh], r[0][2 + rh], r[1][rh], r[1][2 + rh]);
    }
  }
}
// ba_partials in two K-group rounds of loads (8 + 8 registers each instead of 16 + 16): the same mma sequence.
__device__ __forceinline__ void ba_partials_2r(const DecodeParams& p, int kh, int bos, int T, int wg, int lane,
                                               float (&red)[8][4][8]) {
  const int g = lane >> 2, tq = lane & 3;
  const int wrow = (g & 2 ? kHV : 0) + 2 * kh + (g & 1);
  const __nv_bfloat16* const wa = p.w_ba + static_cast<int64_t>(wrow) * kBaK + 256 * wg + 4 * tq;
  const __nv_bfloat16* const xa = p.xn + static_cast<int64_t>(bos + g) * p.ld_xn + 256 * wg + 4 * tq;
  float acc[2][4] = {};
#pragma unroll
  for (int kg = 0; kg < 2; ++kg) {
    uint2 wv[8], xv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      wv[s] = g < 4 ? __ldg(reinterpret_cast<const uint2*>(wa + 16 * (8 * kg + s))) : make_uint2(0u, 0u);
      xv[s] = g < T ? __ldcg(reinterpret_cast<const uint2*>(xa + 16 * (8 * kg + s))) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int s = 0; s < 8; ++s) mma_bf16(acc[kg], wv[s].x, 0u, wv[s].y, 0u, xv[s].x, xv[s].y);
  }
  if (g < 4) {
    red[wg][g][2 * tq] = acc[0][0] + acc[1][0];
    red[wg][g][2 * tq + 1] = acc[0][1] + acc[1][1];
  }
}

template <int QL, int MQ, int NP>
__global__ void __launch_bounds__(kM3NT, 3)
    mid3_decode_kernel(const __grid_constant__ CUtensorMap tm, const DecodeParams p) {
  using Ly = Lay<MQ, NP>;
  using ML = Mid3Lay<MQ, NP>;
  constexpr int kMaxTok = Ly::kMaxTok, kCols = Ly::kCols, kTabBytes = Ly::kTabBytes;
  constexpr int kItNb = Ly::kItNb, kItBeta = Ly::kItBeta, kItMb = Ly::kItMb, kItAb = Ly::kItAb, kItV = Ly::kItV;
  constexpr int kItemBytes = Ly::kItemBytes;
  constexpr int kInX = Ly::kInX, kInW = Ly::kInW, kInPK = Ly::kInPK, kInPV = Ly::kInPV, kInPG = Ly::kInPG;
  constexpr int kInBa = Ly::kInBa, kInGP = Ly::kInGP;
  static_assert(kCols == 16 || Ly::kPacked, "third column tile: packed form only");
  extern __shared__ unsigned char smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sb = (raw + 1023u) & ~1023u;
  unsigned char* const sg = smem_raw + (sb - raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int seq = static_cast<int>(blockIdx.x) / kHK, kh = static_cast<int>(blockIdx.x) % kHK;
  const uint32_t bar = sb + ML::kBar;
  unsigned char* const in = sg + ML::kIn;
  unsigned char* const out = sg + ML::kOut;
  __nv_bfloat16* const tab = reinterpret_cast<__nv_bfloat16*>(out);
  unsigned char* const items = out + kTabBytes;
  float(&gdec)[2][kMaxTok] = *reinterpret_cast<float(*)[2][kMaxTok]>(sg + ML::kGate);
  float(&gbeta)[2][kMaxTok] = *reinterpret_cast<float(*)[2][kMaxTok]>(sg + ML::kGate + 8 * kMaxTok);
  if (tid == 0) {
    mbar_init(bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid >= 32 && tid < 32 + 256 / 16) reinterpret_cast<uint4*>(sg + ML::kZero)[tid - 32] = make_uint4(0, 0, 0, 0);
  __syncthreads();
  const int slot = p.b.slots[seq], bos = p.b.cu_seqlens[seq], T = p.b.cu_seqlens[seq + 1] - bos;
  const int cks = p.b.ckpt_start && p.b.ckpt_dst ? p.b.ckpt_start[seq] : -1;
  const bool active = T >= 1 && T <= p.max_q;
  __nv_bfloat16* const head1 = static_cast<__nv_bfloat16*>(p.st.ssm) + static_cast<int64_t>(slot) * p.st.ssm_stride +
                               static_cast<int64_t>(2 * kh + 1) * kD * kD;
  uint32_t a1[8][4];  // S_0 A fragments of item 1, rows 16 warp ..
  if (active) {
    if (tid == 0) {
      const uint64_t pol = evict_first_policy();
      mbar_expect_tx(bar, kStageBytes);
      tma_load_3d(sb, &tm, 0, 2 * kh * kD, slot, bar, pol);
      tma_load_3d(sb + 16384, &tm, 64, 2 * kh * kD, slot, bar, pol);
      mbar_arrive(bar);
    }
    m3_state_load(head1, warp, lane, a1);
  }
  uint2 tw[4];
  {
    const __nv_bfloat16* const tp =
        reinterpret_cast<const __nv_bfloat16*>(p.par + kParConvW) + chan_off(kh, warp & 3) + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) tw[j] = __ldg(reinterpret_cast<const uint2*>(tp + j * kConvDim));
  }
  int n = 0, jb = 0, cdst = -1;
  if (active) {
    n = clamp_n<NP>(p.n_commit[slot]);
    jb = crossed_boundary(p.b.positions[bos], n);
    if (jb > 0 && cks >= 0) cdst = p.b.ckpt_dst[cks];
    const int npre = kMidPre + (n > 0 ? 64 * n + 8 : 0);
    for (int c = tid; c < npre; c += kM3NT) mid_chunk<MQ, NP>(p, in, false, c, kh, bos, T, slot, n);
  }
  if (p.fold && active) {  // b / a before the wait (decode_kernel's ba_unit; see mid_decode_kernel)
    float(&red)[kCW][4][8] = *reinterpret_cast<float(*)[kCW][4][8]>(out);
    ba_partials_2r(p, kh, bos, T, warp, lane, red);
    __syncthreads();
    if (tid < 4 * T) {
      const int r = tid & 3, t = tid >> 2;
      float v = red[0][r][t];
#pragma unroll
      for (int q = 1; q < kCW; ++q) v += red[q][r][t];
      reinterpret_cast<__nv_bfloat16*>(in + kInBa)[t * Q36K_GDN_BA_DIM + (r & 2 ? kHV : 0) + 2 * kh + (r & 1)] =
          __float2bfloat16(v);
    }
  }
  q36k::pdl_wait();
  q36k::pdl_trigger();
  if constexpr (QL != 0) {
    if (blockIdx.x == 0) zero_sf_pad<QL>(p.xsf, p.q_m, tid, kM3NT);
  }
  if (active) {
    const int npost = p.fold ? 64 * T : 72 * T;
    for (int c = tid; c < npost; c += kM3NT) mid_chunk<MQ, NP>(p, in, true, c, kh, bos, T, slot, n);
  }
  cp_async_wait_all();
  __syncthreads();
  if (!active) {
    if (T > p.max_q) {
      for (int k = tid; k < T * 2 * kD; k += kM3NT) {
        const int64_t r = bos + k / (2 * kD);
        const int c = 2 * kh * kD + k % (2 * kD);
        if (p.out) p.out[r * p.ld_out + c] = __float2bfloat16(0.0f);
        if constexpr (QL != 0) p.xq[r * kHV * kD + c] = 0;
      }
      if constexpr (QL != 0) {
        constexpr mx::SfLayout kL = QL == 1 ? mx::SfLayout::R8c4 : mx::SfLayout::R128c4;
        for (int k = tid; k < T * 8; k += kM3NT)
          p.xsf[mx::sf_offset<kL>(bos + k / 8, 8 * kh + k % 8, kHV * kD / 32)] = 0;
      }
    }
    return;
  }
  const int NT = n + T, NC = NT + T;

  // ---- P1 (mid_decode_kernel's over 8 warps) -----------------------------------------------------------------------
  {
    uint8_t* const pend0 = static_cast<uint8_t*>(p.st.pend) + static_cast<int64_t>(slot) * p.st.pend_stride +
                           static_cast<int64_t>(2 * kh) * Q36K_GDN_PEND_HEAD_BYTES;
    __nv_bfloat16* const win = static_cast<__nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride;
    if (cdst >= 0) {
      __nv_bfloat16* const ck = static_cast<__nv_bfloat16*>(p.ck.conv) + static_cast<int64_t>(cdst) * p.ck.conv_stride;
      for (int q = warp; q < 12; q += kM3W) {
        const int o = (q >> 2) * kConvDim + chan_off(kh, q & 3) + 4 * lane;
        *reinterpret_cast<uint2*>(ck + o) = *reinterpret_cast<const uint2*>(win + (jb - 1) * kConvDim + o);
      }
      __syncthreads();
    }
    // conv of tokens t0, t0 + 2, t0 + 4 (t0 = warp / 4; MQ <= 6), channel group g = warp % 4, interleaved; a token
    // >= T recomputes token t0 and is not stored
    static_assert(MQ <= 6, "P1: three tokens per warp");
    constexpr int kTk = 3;
    const int g = warp & 3, t0 = warp >> 2;
    const int co = (g * kD + 4 * lane) * 2;
    if (t0 < T) {
      int tk[kTk];
      bool st[kTk];
#pragma unroll
      for (int e = 0; e < kTk; ++e) {
        st[e] = t0 + 2 * e < T;
        tk[e] = st[e] ? t0 + 2 * e : t0;
      }
      float acc[kTk][4] = {};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint2 wv = tw[j];
#pragma unroll
        for (int e = 0; e < kTk; ++e) {
          const int si = tk[e] + j;
          const uint2 xv = *reinterpret_cast<const uint2*>(
              in + (si < 3 ? kInW + si * kUnitCh * 2 : kInX + (si - 3) * kUnitCh * 2) + co);
          acc[e][0] = fmaf(bf_lo(wv.x), bf_lo(xv.x), acc[e][0]);
          acc[e][1] = fmaf(bf_hi(wv.x), bf_hi(xv.x), acc[e][1]);
          acc[e][2] = fmaf(bf_lo(wv.y), bf_lo(xv.y), acc[e][2]);
          acc[e][3] = fmaf(bf_hi(wv.y), bf_hi(xv.y), acc[e][3]);
        }
      }
      uint2 cr[kTk];
#pragma unroll
      for (int e = 0; e < kTk; ++e)
        cr[e] = make_uint2(pack_bf2(silu_f(acc[e][0]), silu_f(acc[e][1])),
                           pack_bf2(silu_f(acc[e][2]), silu_f(acc[e][3])));
      if (g >= 2) {
        const int h = g - 2;
#pragma unroll
        for (int e = 0; e < kTk; ++e) {
          if (st[e]) {
            *reinterpret_cast<uint2*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendV + tk[e] * kD * 2 + lane * 8) =
                cr[e];
            *reinterpret_cast<uint2*>(items + h * kItemBytes + kItV + (n + tk[e]) * kD * 2 + lane * 8) = cr[e];
          }
        }
      } else {
        float val[kTk][4], ss[kTk] = {};
#pragma unroll
        for (int e = 0; e < kTk; ++e) {
          val[e][0] = bf_lo(cr[e].x);
          val[e][1] = bf_hi(cr[e].x);
          val[e][2] = bf_lo(cr[e].y);
          val[e][3] = bf_hi(cr[e].y);
#pragma unroll
          for (int k = 0; k < 4; ++k) ss[e] = fmaf(val[e][k], val[e][k], ss[e]);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
          for (int e = 0; e < kTk; ++e) ss[e] += __shfl_xor_sync(0xffffffffu, ss[e], off);
        }
#pragma unroll
        for (int e = 0; e < kTk; ++e) {
          const float s = g == 0 ? rsqrtf(ss[e] + kEps) * kQScale : rsqrtf(ss[e] + kEps);
          const float4 x = make_float4(val[e][0] * s, val[e][1] * s, val[e][2] * s, val[e][3] * s);
          uint2 hi, lo;
          split2(x.x, x.y, hi.x, lo.x);
          split2(x.z, x.w, hi.y, lo.y);
          if (st[e]) {
            const int row = g == 0 ? NT + tk[e] : n + tk[e];
            *reinterpret_cast<uint2*>(tab + row * kTP + 4 * lane) = hi;
            *reinterpret_cast<uint2*>(tab + (kCols + row) * kTP + 4 * lane) = lo;
            if (g == 1) *reinterpret_cast<float4*>(pend0 + kPendK + tk[e] * kD * 4 + lane * 16) = x;
          }
        }
      }
    }
    for (int q = warp; q < 4 * (T + 2); q += kM3W) {
      const int gg = q & 3, r = q >> 2;
      const unsigned char* const src = r < 2 ? in + kInW + (1 + r) * kUnitCh * 2 : in + kInX + (r - 2) * kUnitCh * 2;
      *reinterpret_cast<uint2*>(win + r * kConvDim + chan_off(kh, gg) + 4 * lane) =
          *reinterpret_cast<const uint2*>(src + (gg * kD + 4 * lane) * 2);
    }
    for (int k = tid; k < n * 32; k += kM3NT) {
      const int t = k >> 5, l = k & 31;
      const float4 x = *reinterpret_cast<const float4*>(in + kInPK + (t * kD + 4 * l) * 4);
      uint2 hi, lo;
      split2(x.x, x.y, hi.x, lo.x);
      split2(x.z, x.w, hi.y, lo.y);
      *reinterpret_cast<uint2*>(tab + t * kTP + 4 * l) = hi;
      *reinterpret_cast<uint2*>(tab + (kCols + t) * kTP + 4 * l) = lo;
    }
    for (int k = tid; k < 2 * n * 16; k += kM3NT) {
      const int h = k / (n * 16), r = k % (n * 16);
      *reinterpret_cast<uint4*>(items + h * kItemBytes + kItV + r * 16) =
          *reinterpret_cast<const uint4*>(in + kInPV + h * NP * kD * 2 + r * 16);
    }
    if (tid < 2 * kMaxTok) {
      const int h = tid / kMaxTok, t = tid % kMaxTok;
      if (t < n) {
        gdec[h][t] = reinterpret_cast<const float*>(in + kInPG + h * 64)[t];
        gbeta[h][t] = reinterpret_cast<const float*>(in + kInPG + h * 64)[8 + t];
      }
    }
    if (tid >= 32 && tid < 32 + 2 * T) {
      const int u = (tid - 32) >> 1, h = tid & 1, hv = 2 * kh + h;
      const __nv_bfloat16* const bar_ = reinterpret_cast<const __nv_bfloat16*>(in + kInBa) + u * Q36K_GDN_BA_DIM;
      const float* const gp = reinterpret_cast<const float*>(in + kInGP);
      const float dv = expf(gp[hv] * softplus_f(bf2f(bar_[kHV + hv]) + gp[kHV + hv]));
      const float bv = sigmoid_f(bf2f(bar_[hv]));
      gdec[h][n + u] = dv;
      gbeta[h][n + u] = bv;
      reinterpret_cast<float*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendDec)[u] = dv;
      reinterpret_cast<float*>(pend0 + h * Q36K_GDN_PEND_HEAD_BYTES + kPendBeta)[u] = bv;
    }
  }
  __syncthreads();  // table, value rows, gates; the input slot is free (P2 scratch, o staging)

  const int g = lane >> 2, tq = lane & 3;
  const int arow = 16 * warp + (lane & 15);
  const int btok = (lane & 7) + 8 * (lane >> 4), bcol = 8 * ((lane >> 3) & 1);
  const uint32_t zero = sb + ML::kZero;
  const uint32_t ot = sb + ML::kOut;
  // A fragment of k tile kt of item 0 (stage) / item 1 (registers)
  const auto a_st = [&](int kt, uint32_t(&a)[4]) { ldsm_x4(a, sb + st_off(arow, 2 * kt + (lane >> 4))); };
  const auto a_rg = [&](int kt, uint32_t(&a)[4]) {
#pragma unroll
    for (int e = 0; e < 4; ++e) a[e] = a1[kt][e];
  };
  // C = S_0 [table] of the warp's rows (mid_decode_kernel's c_pass)
  const auto c_pass = [&](const auto& afrag, float(&c0)[4], float(&c1)[4]) {
    float c0l[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c1l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool two = NC > 8;
    const uint32_t tbh = btok < NC ? ot + (btok * kTP + bcol) * 2 : zero + bcol * 2;
    const uint32_t tbl = btok < NC ? tbh + kCols * kTabRow : tbh;
#pragma unroll
    for (int kt = 0; kt < kD / 16; ++kt) {
      uint32_t a[4], bh[4], bl[4];
      afrag(kt, a);
      ldsm_x4(bh, tbh + kt * 32);
      ldsm_x4(bl, tbl + kt * 32);
      mma16816(c0, a, bh[0], bh[1]);
      mma16816(c0l, a, bl[0], bl[1]);
      if (two) {
        mma16816(c1, a, bh[2], bh[3]);
        mma16816(c1l, a, bl[2], bl[3]);
      }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      c0[e] += c0l[e];
      c1[e] += c1l[e];
    }
  };
  float c0[2][4] = {}, c1[2][4] = {};  // [item]
  const auto c_passes = [&]() {
    m3_state_frag(lane, a1);
    c_pass(a_rg, c0[1], c1[1]);
    mbar_wait(bar, 0);
    c_pass(a_st, c0[0], c1[0]);
  };

  // ---- P2 beside the C passes ---------------------------------------------------------------------------------------
  typename ML::Scr& sc = *reinterpret_cast<typename ML::Scr*>(in);
  if (warp >= 2 && warp <= 5) {
    if (warp < 5) {
      const int ct = warp - 2;
      const bool tile = kCols == 16 ? ct < 2 : 8 * ct < NC;
      float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (tile) {
        const uint32_t ta = smem_u32(tab + (lane & 15) * kTP + 8 * (lane >> 4));
        const uint32_t tb = smem_u32(tab + ((lane >> 4) * kCols + 8 * ct + (lane & 7)) * kTP + 8 * ((lane >> 3) & 1));
#pragma unroll
        for (int kt = 0; kt < kD / 16; ++kt) {
          uint32_t ah[4], al[4], b[4];
          ldsm_x4(ah, ta + kt * 32);
          ldsm_x4(al, ta + kCols * kTabRow + kt * 32);
          ldsm_x4(b, tb + kt * 32);
          mma16816(d, ah, b[0], b[1]);
          mma16816(d, ah, b[2], b[3]);
          mma16816(d, al, b[0], b[1]);
        }
      }
      m3_rho_sync();
      if (tile) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int s = g + 8 * (e >> 1), jj = 8 * ct + 2 * tq + (e & 1);
          if (jj < NT) {
            if (s < jj) {
              sc.lc[0][jj][s] = sc.rho[0][s + 1][jj + 1] * d[e];
              sc.lc[1][jj][s] = sc.rho[1][s + 1][jj + 1] * d[e];
            }
          } else if (jj < NC && s <= jj - T) {
            sc.qc[0][jj - NT][s] = sc.rho[0][s + 1][jj - T + 1] * d[e];
            sc.qc[1][jj - NT][s] = sc.rho[1][s + 1][jj - T + 1] * d[e];
          }
        }
      }
    } else {
      static_assert(kMaxTok < 16, "rho: c = lane % 16 <= NT");
      const int h = lane >> 4, c = lane & 15;
      if (c <= NT) rho_chain<kMaxTok>(gdec[h], c, sc.rho[h]);
      m3_rho_arrive();
    }
    m3_p2_arrive();
    c_passes();
  } else {
    c_passes();
    m3_p2_sync();
    // warps 0 / 6: M, warps 1 / 7: Ahat and the rest of the item block of v head 2 kh + h (h = warp >= 6)
    const int h = warp >= 6 ? 1 : 0;
    const float(&R)[kMaxTok + 1][kMaxTok + 2] = sc.rho[h];
    const float* const beta = gbeta[h];
    unsigned char* const blk = items + h * kItemBytes;
    const bool mrole = (warp & 1) == 0;
    const int j = mrole ? lane & 15 : lane & 7, half = lane >> 4;
    float x[kMaxTok];
#pragma unroll
    for (int t = 0; t < kMaxTok; ++t) {
      const float4* const lr = reinterpret_cast<const float4*>(sc.lc[h][t]);
      float4 l[MidLay<MQ, NP>::kLP / 4];
#pragma unroll
      for (int q = 0; q < (t + 3) / 4; ++q) l[q] = lr[q];
      float acc = 0.0f;
#pragma unroll
      for (int s = 0; s < t; ++s) acc = fmaf(f4_at(l[s / 4], s % 4), x[s], acc);
      x[t] = fmaf(-beta[t], acc, t == j ? 1.0f : 0.0f);
    }
    if (mrole) {
      __nv_bfloat16* const mb = reinterpret_cast<__nv_bfloat16*>(blk + kItMb);
#pragma unroll
      for (int uu = 0; uu < 4; ++uu) {
        const int u = 4 * half + uu;
        const float4* const qr = reinterpret_cast<const float4*>(sc.qc[h][u]);
        float4 q4[MidLay<MQ, NP>::kLP / 4];
#pragma unroll
        for (int q = 0; q < MidLay<MQ, NP>::kLP / 4; ++q) q4[q] = qr[q];
        float m = 0.0f;
#pragma unroll
        for (int s = 0; s < kMaxTok; ++s)
          if (s <= n + u) m = fmaf(x[s], f4_at(q4[s / 4], s % 4), m);
        if (u >= T || j >= NT) m = u < T && j == NT + u ? R[0][n + u + 1] : 0.0f;
        split1(m, mb[u * kCols + j], mb[8 * kCols + u * kCols + j]);
      }
      if constexpr (kCols > 16) {
        for (int e = lane; e < 8 * (kCols - 16); e += 32) {
          const int u = e / (kCols - 16), jj = 16 + e % (kCols - 16);
          const float m = u < T && jj == NT + u ? R[0][n + u + 1] : 0.0f;
          split1(m, mb[u * kCols + jj], mb[8 * kCols + u * kCols + jj]);
        }
      }
    } else {
      const int which = (lane >> 3) & 1;
      if (which == 0 || cdst >= 0) {
        __nv_bfloat16* const ab = reinterpret_cast<__nv_bfloat16*>(blk + kItAb);
        const int m = which ? jb : n;
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
          const int t = 4 * half + tt;
          const float xt = half ? x[4 + tt] : x[tt];
          const float a = (t < m && j <= t) ? R[t + 1][m] * xt : 0.0f;
          __nv_bfloat16 hi, lo;
          split1(a, hi, lo);
          __nv_bfloat16* const o = ab + which * 256 + t * 16;
          o[j] = hi;
          o[8 + j] = hi;
          o[128 + j] = lo;
          o[128 + 8 + j] = __float2bfloat16(0.0f);
        }
      }
      if (lane < kCols) {
        const int c = lane;
        reinterpret_cast<float*>(blk + kItNb)[c] = c < NT ? -beta[c] * R[0][c + 1] : (c < NT + T ? 1.0f : 0.0f);
        reinterpret_cast<float*>(blk + kItBeta)[c] = c < NT ? beta[c] : 0.0f;
        if (c == 7) reinterpret_cast<float*>(blk)[7] = R[0][n];
        if (c == 8) reinterpret_cast<float*>(blk)[8] = R[0][jb];
      }
    }
  }
  // z of the warp's epilogue tasks q = warp, warp + 8 (item q / T, token q % T), loaded before the passes
  uint2 zv[2] = {make_uint2(0, 0), make_uint2(0, 0)};
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int q = warp + kM3W * e;
    if (q < 2 * T) {
      const int h = q >= T, t = q - h * T;
      zv[e] = __ldg(reinterpret_cast<const uint2*>(p.qkvz + static_cast<int64_t>(bos + t) * p.ld_qkvz + kZCol +
                                                   (2 * kh + h) * kD + 4 * lane));
    }
  }
  __syncthreads();  // both item blocks

  // ---- State passes (mid_decode_kernel's per group), item 1 then item 0 ------------------------------------------
  __nv_bfloat16* const ost0 = reinterpret_cast<__nv_bfloat16*>(sg + ML::kOSt);
  const auto consume = [&](auto item) {
    constexpr int h = decltype(item)::value;
    const int hv = 2 * kh + h;
    const uint32_t oi = ot + kTabBytes + h * kItemBytes;
    const unsigned char* const oip = items + h * kItemBytes;
    const ItemHdr& ihd = *reinterpret_cast<const ItemHdr*>(oip);
    const auto afrag = [&](int kt, uint32_t(&a)[4]) {
      if constexpr (h == 1) {
        a_rg(kt, a);
      } else {
        a_st(kt, a);
      }
    };
    uint32_t wh[4], wl[4];
    {
      const uint32_t va = btok < NT ? oi + kItV + (btok * kD + 16 * warp + bcol) * 2 : zero;
      uint32_t vf[4];
      ldsm_x4_t(vf, va);
      const float* const nbp = reinterpret_cast<const float*>(oip + kItNb);
      const float* const bep = reinterpret_cast<const float*>(oip + kItBeta);
      const float2 nb0 = *reinterpret_cast<const float2*>(nbp + 2 * tq);
      const float2 nb1 = *reinterpret_cast<const float2*>(nbp + 8 + 2 * tq);
      const float2 be0 = *reinterpret_cast<const float2*>(bep + 2 * tq);
      const float2 be1 = *reinterpret_cast<const float2*>(bep + 8 + 2 * tq);
      const float(&cc0)[4] = c0[h];
      const float(&cc1)[4] = c1[h];
      const float w[8] = {fmaf(nb0.x, cc0[0], be0.x * bf_lo(vf[0])), fmaf(nb0.y, cc0[1], be0.y * bf_hi(vf[0])),
                          fmaf(nb0.x, cc0[2], be0.x * bf_lo(vf[1])), fmaf(nb0.y, cc0[3], be0.y * bf_hi(vf[1])),
                          fmaf(nb1.x, cc1[0], be1.x * bf_lo(vf[2])), fmaf(nb1.y, cc1[1], be1.y * bf_hi(vf[2])),
                          fmaf(nb1.x, cc1[2], be1.x * bf_lo(vf[3])), fmaf(nb1.y, cc1[3], be1.y * bf_hi(vf[3]))};
#pragma unroll
      for (int q = 0; q < 4; ++q) split2(w[2 * q], w[2 * q + 1], wh[q], wl[q]);
    }
    __nv_bfloat16* const ost = ost0 + h * MQ * kOP;
    {
      const int m = lane >> 3;
      uint32_t mb[4];
      ldsm_x4(mb, oi + kItMb + (m >> 1) * (16 * kCols) + (lane & 7) * (2 * kCols) + (m & 1) * 16);
      float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      mma16816(o4, wh, mb[0], mb[1]);
      mma16816(o4, wl, mb[0], mb[1]);
      mma16816(o4, wh, mb[2], mb[3]);
      if constexpr (kCols > 16) {
        if (NC > 16) {  // the packed third column tile (mid_decode_kernel's)
          const int rr = lane & 7;
          float s2[4];
          const int coff = bcol + 16 * (lane >> 4);
          const uint32_t tb2 =
              16 + (rr & 3) < NC ? ot + (((rr < 4 ? 0 : kCols) + 16 + (rr & 3)) * kTP + coff) * 2 : zero + coff * 2;
          float c2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c2b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
          for (int kp = 0; kp < kD / 32; ++kp) {
            uint32_t b2[4], a0[4], a1f[4];
            ldsm_x4(b2, tb2 + kp * 64);
            afrag(2 * kp, a0);
            afrag(2 * kp + 1, a1f);
            mma16816(c2, a0, b2[0], b2[1]);
            mma16816(c2b, a1f, b2[2], b2[3]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            c2[e] += c2b[e];
            s2[e] = c2[e] + __shfl_down_sync(0xffffffffu, c2[e], 2);
          }
          uint32_t ah[4] = {0u, 0u, 0u, 0u}, al[4] = {0u, 0u, 0u, 0u};
          if (tq < 2) {
            const float2 nb2 =
                *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(oip + kItNb) + 16 + 2 * tq);
            split2(nb2.x * s2[0], nb2.y * s2[1], ah[0], al[0]);
            split2(nb2.x * s2[2], nb2.y * s2[3], ah[1], al[1]);
          }
          uint32_t mb2[4];
          ldsm_x4(mb2, oi + kItMb + (m >> 1) * (16 * kCols) + (lane & 7) * (2 * kCols) + 32);
          mma16816(o4, ah, mb2[0], 0u);
          mma16816(o4, al, mb2[0], 0u);
          mma16816(o4, ah, mb2[2], 0u);
        }
      }
      const int r0 = 16 * warp + g;
      if (2 * tq < T) {
        ost[2 * tq * kOP + r0] = __float2bfloat16(o4[0]);
        ost[2 * tq * kOP + r0 + 8] = __float2bfloat16(o4[2]);
      }
      if (2 * tq + 1 < T) {
        ost[(2 * tq + 1) * kOP + r0] = __float2bfloat16(o4[1]);
        ost[(2 * tq + 1) * kOP + r0 + 8] = __float2bfloat16(o4[3]);
      }
    }
    if (n > 0) {
      const uint32_t au[4] = {wh[0], wh[1], wl[0], wl[1]};
      const int m = lane >> 3, kr = lane & 7;
      const uint32_t kaddr = kr < NC ? ot + (((m & 1) * kCols + kr) * kTP + 8 * (m >> 1)) * 2 : zero + 8 * (m >> 1) * 2;
      __nv_bfloat16* const ckd = cdst >= 0 ? static_cast<__nv_bfloat16*>(p.ck.ssm) +
                                                 static_cast<int64_t>(cdst) * p.ck.ssm_stride +
                                                 static_cast<int64_t>(hv) * kD * kD
                                           : nullptr;
      if constexpr (h == 1) {
        if (cdst >= 0) {
          uint32_t ad[4];
          delta_frag(au, oi + kItAb + 512, lane, ad);
          m3_state_pass(a1, ad, ihd.gjb, kaddr, warp, lane, ckd);
        }
        uint32_t ad[4];
        delta_frag(au, oi + kItAb, lane, ad);
        m3_state_pass(a1, ad, ihd.gn, kaddr, warp, lane, head1);
      } else {
        uint32_t a[8][4];
#pragma unroll
        for (int kt = 0; kt < kD / 16; ++kt) a_st(kt, a[kt]);
        if (cdst >= 0) {
          uint32_t ad[4];
          delta_frag(au, oi + kItAb + 512, lane, ad);
          state_pass<true>(a, ad, ihd.gjb, kaddr, sb, warp, lane, ckd);
        }
        uint32_t ad[4];
        delta_frag(au, oi + kItAb, lane, ad);
        state_pass<false>(a, ad, ihd.gn, kaddr, sb, warp, lane, nullptr);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      }
    }
  };
  consume(std::integral_constant<int, 1>{});
  consume(std::integral_constant<int, 0>{});
  __syncthreads();  // o staging and S_n of item 0 written
  const bool storer = warp == kM3W - 1 && lane == 0 && n > 0;
  if (storer) {
    const uint64_t pol = evict_first_policy();
    tma_store_3d(&tm, 0, 2 * kh * kD, slot, sb, pol);
    tma_store_3d(&tm, 64, 2 * kh * kD, slot, sb + 16384, pol);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  }
  const float4 nw = __ldg(reinterpret_cast<const float4*>(p.par + kParNormW) + lane);
#pragma unroll
  for (int e = 0; e < 2; ++e) {  // gated RMSNorm epilogue: task q = warp + 8 e
    const int q = warp + kM3W * e;
    if (q < 2 * T) {
      const int h = q >= T, t = q - h * T, hv = 2 * kh + h;
      const uint2 ou = *reinterpret_cast<const uint2*>(ost0 + (h * MQ + t) * kOP + 4 * lane);
      const float ov[4] = {bf_lo(ou.x), bf_hi(ou.x), bf_lo(ou.y), bf_hi(ou.y)};
      float ss = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) ss = fmaf(ov[k], ov[k], ss);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      const float rstd = rsqrtf(ss / static_cast<float>(kD) + kEps);
      const uint2 z = zv[e];
      const float ga[4] = {nw.x * silu_f(bf_lo(z.x)), nw.y * silu_f(bf_hi(z.x)), nw.z * silu_f(bf_lo(z.y)),
                           nw.w * silu_f(bf_hi(z.y))};
      const uint2 y = make_uint2(pack_bf2(ov[0] * rstd * ga[0], ov[1] * rstd * ga[1]),
                                 pack_bf2(ov[2] * rstd * ga[2], ov[3] * rstd * ga[3]));
      const int64_t row = bos + t;
      if (p.out) *reinterpret_cast<uint2*>(p.out + row * p.ld_out + hv * kD + 4 * lane) = y;
      if constexpr (QL != 0) {
        const float yv[4] = {bf_lo(y.x), bf_hi(y.x), bf_lo(y.y), bf_hi(y.y)};
        quant4_store<QL>(yv, p.xq, p.xsf, row, hv * kD + 4 * lane);
      }
    }
  }
  if (storer) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

// q36k::gdn::prefetch_state: L2 prefetch, 16 KB per cp.async.bulk.prefetch. Chunk c (lanes of all CTAs stride over
// them): per sequence i < n (kPfSeqChunks each) slot slots[i]'s ssm, conv window, pending records; then the regions
// of g (w_ba, params). Reads only slots.
constexpr int64_t kPfChunk = 16 << 10;
constexpr int kPfSsm = static_cast<int>((int64_t(Q36K_GDN_SSM_ELEMS) * 2 + kPfChunk - 1) / kPfChunk);
constexpr int kPfConv = static_cast<int>((int64_t(Q36K_GDN_CONV_ELEMS) * 2 + kPfChunk - 1) / kPfChunk);
constexpr int kPfPend = static_cast<int>((int64_t(Q36K_GDN_PEND_BYTES) + kPfChunk - 1) / kPfChunk);
constexpr int kPfSeqChunks = kPfSsm + kPfConv + kPfPend;
struct PfRegions {
  const char* p[2];
  int64_t bytes[2];
};

__device__ __forceinline__ void bulk_prefetch_l2(const char* base, int64_t total, int64_t k) {
  const int64_t off = k * kPfChunk;
  const uint32_t len = static_cast<uint32_t>(min(kPfChunk, total - off));
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(base + off), "r"(len) : "memory");
}

[[maybe_unused]]
__global__ void __launch_bounds__(32) prefetch_state_kernel(const q36k_gdn_state st, const int32_t* slots, int n,
                                                             const PfRegions g) {
  const int64_t nseq = static_cast<int64_t>(n) * kPfSeqChunks;
  const int64_t ng0 = div_up(g.bytes[0], kPfChunk), total = nseq + ng0 + div_up(g.bytes[1], kPfChunk);
  for (int64_t c = int64_t(blockIdx.x) * 32 + threadIdx.x; c < total; c += int64_t(gridDim.x) * 32) {
    if (c < nseq) {
      const int i = static_cast<int>(c / kPfSeqChunks), k = static_cast<int>(c % kPfSeqChunks);
      const int64_t slot = __ldg(slots + i);
      if (k < kPfSsm) {
        bulk_prefetch_l2(static_cast<const char*>(st.ssm) + slot * st.ssm_stride * 2, int64_t(Q36K_GDN_SSM_ELEMS) * 2,
                         k);
      } else if (k < kPfSsm + kPfConv) {
        bulk_prefetch_l2(static_cast<const char*>(st.conv) + slot * st.conv_stride * 2,
                         int64_t(Q36K_GDN_CONV_ELEMS) * 2, k - kPfSsm);
      } else {
        bulk_prefetch_l2(static_cast<const char*>(st.pend) + slot * st.pend_stride, Q36K_GDN_PEND_BYTES,
                         k - kPfSsm - kPfConv);
      }
    } else if (c < nseq + ng0) {
      bulk_prefetch_l2(g.p[0], g.bytes[0], c - nseq);
    } else {
      bulk_prefetch_l2(g.p[1], g.bytes[1], c - nseq - ng0);
    }
  }
}

// q36k::gdn::commit, conv part: grid (n, 8), thread = 8 channels. Rows n-1 .. n+1 -> 0 .. 2 (+ checkpoint: rows
// jb-1 .. jb+1, read before the move). In place in increasing row order: source row n-1+k >= k is read before any
// later write reaches it.
[[maybe_unused]]
__global__ void __launch_bounds__(128) commit_conv_kernel(const DecodeParams p) {
  q36k::pdl_wait();
  const int seq = blockIdx.x;
  const int slot = p.b.slots[seq];
  int n = p.n_commit[slot];
  n = n < 0 ? 0 : (n > kMaxQ ? kMaxQ : n);
  if (n == 0) return;
  const int ch = (blockIdx.y * 128 + threadIdx.x) * 8;
  __nv_bfloat16* win = static_cast<__nv_bfloat16*>(p.st.conv) + static_cast<int64_t>(slot) * p.st.conv_stride + ch;
  const int jb = crossed_boundary(p.b.positions[seq], n);
  if (jb > 0) {
    const int dst = ckpt_dst_of(p.b, seq);
    if (dst >= 0) {
      __nv_bfloat16* cp = static_cast<__nv_bfloat16*>(p.ck.conv) + static_cast<int64_t>(dst) * p.ck.conv_stride + ch;
#pragma unroll
      for (int k = 0; k < 3; ++k)
        *reinterpret_cast<uint4*>(cp + k * kConvDim) = *reinterpret_cast<const uint4*>(win + (jb - 1 + k) * kConvDim);
    }
  }
#pragma unroll
  for (int k = 0; k < 3; ++k)
    *reinterpret_cast<uint4*>(win + k * kConvDim) = *reinterpret_cast<const uint4*>(win + (n - 1 + k) * kConvDim);
}

// ---- Instantiations (the variants the launchers dispatch) -----------------------------------------------------------
// QL: scale layout of the MXFP8 epilogue (0: off, 1: R8c4, 2: R128c4). (MQ, NP) = (max_q, Q36K_GDN_PEND_BOUND(max_q)):
// (5, 6) for max_q <= 5, (6, 6), (7, 7); the commit pass runs decode_kernel<0, 1, kMaxQ>. kSnC: compact S_n pass
// (chosen by q36k::gdn's compact_sn). Small kernel: NQ = Q36K_GDN_PEND_BOUND(max_q), 6 or 7.
static_assert(kMaxQ == 7, "instantiations");
#define Q36K_GDN_DECODE(QL, MQ, NP)                                                                               \
  template __global__ void decode_kernel<QL, MQ, NP, false>(const __grid_constant__ CUtensorMap, const DecodeParams); \
  template __global__ void decode_kernel<QL, MQ, NP, true>(const __grid_constant__ CUtensorMap, const DecodeParams);  \
  template __global__ void mid_decode_kernel<QL, MQ, NP>(const __grid_constant__ CUtensorMap, const DecodeParams);
#define Q36K_GDN_DECODE3(QL, MQ, NP) \
  template __global__ void mid3_decode_kernel<QL, MQ, NP>(const __grid_constant__ CUtensorMap, const DecodeParams);
#define Q36K_GDN_DECODE_QL(QL)                                         \
  Q36K_GDN_DECODE(QL, 5, 6)                                            \
  Q36K_GDN_DECODE(QL, 6, 6)                                            \
  Q36K_GDN_DECODE(QL, 7, 7)                                            \
  Q36K_GDN_DECODE3(QL, 5, 6)                                           \
  Q36K_GDN_DECODE3(QL, 6, 6)                                           \
  template __global__ void small_decode_kernel<QL, 6>(const DecodeParams); \
  template __global__ void small_decode_kernel<QL, 7>(const DecodeParams);
Q36K_GDN_DECODE_QL(0)
Q36K_GDN_DECODE_QL(1)
Q36K_GDN_DECODE_QL(2)
#undef Q36K_GDN_DECODE_QL
#undef Q36K_GDN_DECODE
#undef Q36K_GDN_DECODE3
template __global__ void decode_kernel<0, 1, kMaxQ, false>(const __grid_constant__ CUtensorMap, const DecodeParams);

}  // namespace
}  // namespace q36k::gdn
