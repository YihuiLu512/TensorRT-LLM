// Draft-only attention over an NVFP4 KV cache (the MTP layer with --mtp-kv nvfp4): single-token queries (every MTP
// pass), 8 q heads per kv head, head dim 256, page 128 (launched by crates/q36k/src/attn/kv4.rs; see
// include/q36k/attn.h).
//
// New mma.sync decode attention and parallel split-KV merge for the MTP draft layer (the trtllm-gen QE4m3KvE2m1
// generation cubins run ~3x slower than FP8-KV kernels on GR100, runs/draft-precision/fi_probe.py).
//
// Layout: see Q36K_ATTN_KV4_* in q36k/attn.h. Per (page, kv head) one contiguous 36 KiB block, so a CTA streams whole
// head-pages into shared memory with one bulk copy each (5-stage mbarrier pipeline, one producer warp). The K rows and
// V pair rows store their 16-byte chunks XOR-swizzled, which makes the fragment loads below bank-conflict free.
//
// Math per 16-token tile and consumer warp (mma.sync m16n8k16, f16 in, fp32 accumulate):
//   S^T[16 tok x 8 heads] = K[16 x 256] Q^T          (A = K dequantized to f16, B = Q from e4m3)
//   P^T = exp2(S^T * scale * log2e - m)               (lazy max: rescale only when it grows by > 8)
//   O^T[256 x 8] += V^T[256 x 16] P^T[16 x 8]         (B = P^T via movmatrix.trans, A = V^T)
// Dequantization is exact in f16 (e2m1 x e4m3 has <= 5 significant bits, range [2^-10, 2688]); a V byte holds one
// channel of two tokens, i.e. directly an f16x2 A register of V^T after the cvt. K channels are relabelled per lane
// (the reduction order is free) so that every A fragment of QK^T comes from one byte (two adjacent channels) of a
// lane's own 32-byte slice of a token row.
// Work split (stream-K over pages, computed on the device from kv_lens, so CUDA-graph replays with other lengths stay
// balanced): the (sequence, kv head) units are laid end to end on a cost line (unit = its pages + kSegCost) and the
// persistent grid of one CTA per SM cuts it into equal ranges. A CTA's range covers whole units in the middle, which it
// writes as bf16 output directly, and at most a partial head and a partial tail of a unit split with its neighbours;
// those write an fp32 partial (O, max, sum), and the CTA that finishes a split unit last (per-unit arrival counter, no
// waiting on other CTAs) merges the unit's partials in a fixed order and writes its output.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

#include "../common/pdl.cuh"
#include "../common/ptx.cuh"
#include "q36k/attn.h"

namespace {

// ---- Constants & shared-memory layout -------------------------------------------------------------------------------

constexpr int kNumQHeads = Q36K_ATTN_NUM_Q_HEADS;
constexpr int kNumKvHeads = Q36K_ATTN_NUM_KV_HEADS;
constexpr int kGroup = kNumQHeads / kNumKvHeads;
constexpr int kHeadDim = Q36K_ATTN_HEAD_DIM;
constexpr int kPageSize = Q36K_ATTN_PAGE_SIZE;
constexpr int kHeadBytes = Q36K_ATTN_KV4_HEAD_BYTES;
constexpr int kKOff = 0, kVOff = kPageSize * kHeadDim / 2, kKsOff = 2 * kVOff,
              kVsOff = kKsOff + kPageSize * kHeadDim / 16;
static_assert(kVsOff + kPageSize * kHeadDim / 16 == kHeadBytes, "head block layout");
static_assert(kGroup == 8 && kHeadDim == 256 && kPageSize == 128, "fragment mapping assumes this geometry");

constexpr int kWarps = 8;  // consumer warps
// Each consumer warp takes kTilesPerWarp 16-token tiles of a page; with more than one the warps form
// kTilesPerWarp groups that take turns on pages. 2 (4 stages) measured the same as 1 (5 stages) on
// GR100 (runs/draft-precision).
constexpr int kTilesPerWarp = 1;
constexpr int kWarpsPerPage = kPageSize / (16 * kTilesPerWarp);
static_assert(kWarpsPerPage * kTilesPerWarp == kWarps, "consumer warps cover the 128-token page");
// Stage ring: a multiple of the group count, so each group cycles through its own stages and never
// waits on a stage whose barrier phase could alias a page two rounds back (a group skips the other
// group's pages and may run ahead of the producer).
constexpr int kStages = 5;
static_assert(kStages % kTilesPerWarp == 0, "stages per group");
constexpr int kThreads = (kWarps + 1) * 32;
// Cost of a segment (a unit's pages in one CTA) beyond its pages, in page times: Q fragments, the 8-warp combine, the
// output or partial and the merge share. Units are placed on the cost line as kSegCost + pages.
constexpr int kSegCost = 2;
constexpr float kScaleLog2 = 0.0625f * 1.4426950408889634f;  // 1/sqrt(256) * log2(e)
constexpr float kLazyMax = 8.0f;                             // P <= 2^8 between rescales

// Partial of a segment: O[8 heads][256] (unnormalized), m[8] (log2 units), l[8]. CTA i owns slots 2i (the segment its
// range starts inside a unit with) and 2i + 1 (the segment its range ends inside a unit with, starting at page 0).
constexpr int kPartFloats = kGroup * kHeadDim + 2 * kGroup;
// Workspace: the first 4 MiB of an attention workspace belong to the attention header (FP8 split-KV semaphores, KF work
// list, DL counters, our arrival counters at Q36K_ATTN_KV4_COUNTER_OFFSET); partials follow.
constexpr size_t kScratchOffset = 4u << 20;
static_assert(Q36K_ATTN_KV4_COUNTER_OFFSET + Q36K_ATTN_KV4_COUNTER_BYTES <= kScratchOffset, "counters in the header");
// Counters (int32): [0, 2 MAX_SEQS) per unit, then [kCtrGroups, + 2 kMaxSms) per merge group, indexed by the partial
// slot of the group's first segment. kMaxSms keeps a unit's segments <= 1024 (merge_groups).
constexpr int kMaxSms = 1023;
constexpr int kCtrGroups = 2 * Q36K_ATTN_MAX_SEQS;
static_assert(Q36K_ATTN_KV4_COUNTER_BYTES >= (kCtrGroups + 2 * kMaxSms) * 4, "counter space");

// Shared memory. The 8 warps' states of an item are combined in a tree (4 -> 2 -> 1 warps), so the
// exchange buffer holds 4 warps' O: per slot [head][g][32 channels], padded so that the float4
// accesses of a quarter-warp (g in {2p, 2p+1}, head 2j or 2j+1) hit 8 distinct bank groups.
constexpr int kMergeG = 36, kMergeHead = 292, kMergeSlot = 8 * kMergeHead;  // floats
static_assert(8 * kMergeG <= kMergeHead, "merge head block");
constexpr int kSmStage = 0;
constexpr int kSmMergeO = kStages * kHeadBytes;                      // [4][kMergeSlot] fp32
constexpr int kSmMergeMl = kSmMergeO + kWarps / 2 * kMergeSlot * 4;  // [4][head] float2
constexpr int kSmQ = kSmMergeMl + kWarps / 2 * kGroup * 8;           // u32 [16 k-steps][32 lanes][2] Q B-fragments
constexpr int kSmCum = kSmQ + 16 * 32 * 2 * 4;                       // int [MAX_SEQS + 1]
constexpr int kSmRed = kSmCum + (Q36K_ATTN_MAX_SEQS + 4) * 4;        // int [kWarps + 1] block scan
// Merge jobs of units this CTA arrived last at (at most 2: only the first and last segment of a range can be partial):
// int count, then (unit, n, first, group or -1) each, then a flag.
constexpr int kSmMList = kSmRed + (kWarps + 1) * 4;
constexpr int kSmSched = (kSmMList + 10 * 4 + 7) / 8 * 8;  // SchedPrm
constexpr int kSmBar = kSmSched + 32;                              // full[kStages], empty[kStages]
constexpr int kSmBytes = kSmBar + 2 * kStages * 8;
static_assert(kSmBytes <= 227 * 1024, "smem budget");

// ---- Device PTX & fragment helpers ----------------------------------------------------------------------------------

__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
__device__ __forceinline__ void sts64(uint32_t a, uint32_t x, uint32_t y) {
  asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(a), "r"(x), "r"(y) : "memory");
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t lds16(uint32_t a) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
  return v;
}
// 4 bytes of e2m1 pairs -> 4 f16x2 (low nibble -> low half).
__device__ __forceinline__ void e2m1x8_to_h2(uint32_t w, uint32_t (&o)[4]) {
  asm("{ .reg .b8 a, b, c, d;\n mov.b32 {a, b, c, d}, %4;\n"
      " cvt.rn.f16x2.e2m1x2 %0, a;\n cvt.rn.f16x2.e2m1x2 %1, b;\n"
      " cvt.rn.f16x2.e2m1x2 %2, c;\n cvt.rn.f16x2.e2m1x2 %3, d;}"
      : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3])
      : "r"(w));
}
// Low two bytes of e4m3 -> f16x2 (byte 0 -> low half).
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t w) {
  uint32_t o;
  asm("{ .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(o) : "r"(w));
  return o;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t movmatrix_t(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
// ---- Work item partitioning & tile MMA ------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t word(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// Cost line: s_cum[b] = sum over c < b of (pages_c + kSegCost) for b <= num_seqs, so unit u = 2 b + h ((sequence,
// kv head), sequence-major) starts at 2 s_cum[b] + h (pages_b + kSegCost) and the line is 2 s_cum[num_seqs] long. All
// threads of the block call this.
__device__ void build_cum(const int32_t* __restrict__ kv_lens, int num_seqs, int* s_cum, int* s_red) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr int kPer = (Q36K_ATTN_MAX_SEQS + kThreads - 1) / kThreads;
  int cost[kPer];
  int sum = 0;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int b = tid * kPer + i;
    cost[i] = b < num_seqs ? (max(__ldcg(kv_lens + b), 0) + kPageSize - 1) / kPageSize + kSegCost : 0;
    sum += cost[i];
  }
  // Block exclusive scan.
  int incl = sum;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += n;
  }
  if (lane == 31) s_red[warp] = incl;
  __syncthreads();
  int run = incl - sum;
  for (int w = 0; w < warp; ++w) run += s_red[w];
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int b = tid * kPer + i;
    if (b <= num_seqs) s_cum[b] = run;
    run += cost[i];
  }
  __syncthreads();
}

// Largest b with s_cum[b] <= x (s_cum strictly increasing, s_cum[0] = 0 <= x < s_cum[num_seqs]).
__device__ __forceinline__ int find_seq(const int* s_cum, int num_seqs, int64_t x) {
  int lo = 0, hi = num_seqs;  // s_cum[lo] <= x < s_cum[hi]
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (s_cum[mid] <= x)
      lo = mid;
    else
      hi = mid;
  }
  return lo;
}

// A CTA's pages [p0, p1) of the current unit (Sched::b(), head()); kv_len len. p0 == p1 only for a unit without KV
// (kv_len <= 0): zero output.
struct Seg {
  int p0, p1, len;
};

// CTA i of G takes the cost range [x_i, x_{i+1}), x_i = floor(i C / G), and of every unit u (start S, pages p) the pages
// whose positions S + kSegCost + page fall into it. G = min(grid, C), so the x_i strictly increase (a unit's segments
// are on consecutive CTAs); CTAs >= G stay idle. Every thread of a CTA walks the same sequence of segments. The
// CTA-uniform range lives in shared memory (the page loop runs at the register limit).
struct SchedPrm {
  int64_t x0, x1, C;
  int G, units;
};

// Thread 0, after build_cum (the caller synchronizes).
__device__ __forceinline__ void init_sched(SchedPrm* prm, const int* s_cum, int num_seqs) {
  const int64_t C = 2 * static_cast<int64_t>(s_cum[num_seqs]);
  const int G = static_cast<int>(min(static_cast<int64_t>(gridDim.x), C));
  const int64_t i = min(static_cast<int>(blockIdx.x), G);
  prm->x0 = i * C / G;
  prm->x1 = min(i + 1, static_cast<int64_t>(G)) * C / G;
  prm->C = C;
  prm->G = G;
  prm->units = 2 * num_seqs;
}

// Walks the CTA's segments; only the unit index stays in a register (the rest is recomputed from shared memory).
struct Sched {
  const volatile SchedPrm* prm;
  const int* s_cum;
  int u;  // unit after the current one

  __device__ __forceinline__ int pages(int b) const { return s_cum[b + 1] - s_cum[b] - kSegCost; }
  // Cost position of page 0 of unit v.
  __device__ __forceinline__ int64_t page0(int v) const {
    const int b = v >> 1;
    return 2 * static_cast<int64_t>(s_cum[b]) + (v & 1) * (pages(b) + kSegCost) + kSegCost;
  }
  __device__ __forceinline__ int b() const { return (u - 1) >> 1; }
  __device__ __forceinline__ int head() const { return (u - 1) & 1; }

  __device__ __forceinline__ Sched(const SchedPrm* p, const int* cum, int num_seqs) : prm(p), s_cum(cum) {
    const int64_t x0 = prm->x0;
    u = 2 * (x0 < prm->C ? find_seq(s_cum, num_seqs, x0 >> 1) : num_seqs);
  }

  __device__ __forceinline__ bool next(const int32_t* __restrict__ kv_lens, Seg& s) {
    const int64_t x0 = prm->x0, x1 = prm->x1;
    const int units = prm->units;
    for (; u < units; ++u) {
      const int b = u >> 1, p = pages(b);
      const int64_t a = page0(u);
      if (a - kSegCost >= x1) return false;
      if (p == 0) {
        if (a - kSegCost < x0) continue;  // the CTA whose range holds the unit's start writes its zero output
        s = Seg{0, 0, __ldg(kv_lens + b)};
        ++u;
        return true;
      }
      const int lo = static_cast<int>(min(max(x0 - a, int64_t{0}), static_cast<int64_t>(p)));
      const int hi = static_cast<int>(min(max(x1 - a, int64_t{0}), static_cast<int64_t>(p)));
      if (hi <= lo) continue;
      s = Seg{lo, hi, __ldg(kv_lens + b)};
      ++u;
      return true;
    }
    return false;
  }

  // Unit v (with pages) is split into n segments on CTAs first .. first + n - 1. CTA boundaries x_i strictly inside
  // the page positions (a, a + p) split it: x_i > a iff i >= ceil((a + 1) G / C), x_i < a + p iff
  // i < ceil((a + p) G / C).
  __device__ __forceinline__ void split_of(int v, int& n, int& first) const {
    const int p = pages(v >> 1);
    const int64_t a = page0(v), C = prm->C;
    const int G = prm->G;
    const int i_lo = static_cast<int>(((a + 1) * G + C - 1) / C);
    const int i_hi = static_cast<int>(((a + p) * G + C - 1) / C);
    n = i_hi - i_lo + 1;
    first = i_lo - 1;
  }
  // The current segment's unit.
  __device__ __forceinline__ void split(int& n, int& first) const { split_of(u - 1, n, first); }
};

// Partial slot of segment k of a unit whose first segment is on CTA `first`: segment 0 starts at page 0 and ends the
// first CTA's range (its slot 2i + 1), the others start their CTA's range (slot 2i).
__device__ __forceinline__ int64_t part_slot(int first, int k) {
  return k == 0 ? 2 * static_cast<int64_t>(first) + 1 : 2 * static_cast<int64_t>(first + k);
}

// Arrival at a merge counter: acq_rel at gpu scope (releases what this CTA wrote before, acquires the other arrivals'
// writes when it is the last). Returns the previous count.
__device__ __forceinline__ int arrive(int32_t* c) {
  int old;
  asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
  return old;
}

// Merge tree of a unit split into n segments (n <= grid + 1 <= kMaxSms + 1 <= 1024): up to kMergeFlat partials are
// merged in one step; beyond, segments form ng groups of T = max(8, ceil(n / 32)) consecutive segments (T, ng <= 32;
// 8 = merge_partials' loads in flight, one L2 round trip per group), the last arriver of a group merges it into a
// group partial (in the slot of its first segment), and the last group to finish merges the groups. A long sequence
// among short ones is split over up to ~half the SMs.
constexpr int kMergeFlat = 16;
__device__ __forceinline__ void merge_groups(int n, int& T, int& ng) {
  T = n <= kMergeFlat ? n : max(8, (n + 31) / 32);
  ng = (n + T - 1) / T;
}

// S^T of one 16-token tile of a stage: rows r0 and r0 + 8 (r0 & 7 == g), lane slice j of K (loaded by
// load_k), two
// independent accumulator chains (a single chain of 16 dependent MMAs would put ~16 MMA latencies
// on the critical path). Unscaled fp32 logits.
struct KTile {
  uint4 k0a, k0b, k1a, k1b;
  uint32_t ks0, ks1;
};
__device__ __forceinline__ KTile load_k(uint32_t base, int r0, int g, int j) {
  const int r1 = r0 + 8;
  const uint32_t ca = ((2 * j) ^ g) << 4, cb = ((2 * j + 1) ^ g) << 4;
  KTile t;
  t.k0a = lds128(base + kKOff + r0 * 128 + ca);
  t.k0b = lds128(base + kKOff + r0 * 128 + cb);
  t.k1a = lds128(base + kKOff + r1 * 128 + ca);
  t.k1b = lds128(base + kKOff + r1 * 128 + cb);
  t.ks0 = lds32(base + kKsOff + r0 * 16 + 4 * j);
  t.ks1 = lds32(base + kKsOff + r1 * 16 + 4 * j);
  return t;
}
// q: shared address of the lane's Q B-fragments of k-step 0 (kSmQ; k-step st at q + 256 st). The loads are volatile,
// so they stay in the page loop instead of being hoisted back into registers.
__device__ __forceinline__ void tile_qk(const KTile& kt, uint32_t q, float (&acc)[4]) {
  const uint4 k0a = kt.k0a, k0b = kt.k0b, k1a = kt.k1a, k1b = kt.k1b;
  const uint32_t ks0 = kt.ks0, ks1 = kt.ks1;
  uint32_t sc0[4], sc1[4];  // per channel block 4j + b: the scale in both halves
  {
    const uint32_t a = e4m3x2_to_h2(ks0), b = e4m3x2_to_h2(ks0 >> 16);
    const uint32_t c = e4m3x2_to_h2(ks1), d = e4m3x2_to_h2(ks1 >> 16);
    sc0[0] = prmt(a, a, 0x1010);
    sc0[1] = prmt(a, a, 0x3232);
    sc0[2] = prmt(b, b, 0x1010);
    sc0[3] = prmt(b, b, 0x3232);
    sc1[0] = prmt(c, c, 0x1010);
    sc1[1] = prmt(c, c, 0x3232);
    sc1[2] = prmt(d, d, 0x1010);
    sc1[3] = prmt(d, d, 0x3232);
  }
  float a2[2][4] = {};
#pragma unroll
  for (int w4 = 0; w4 < 8; ++w4) {  // 32-bit word of the lane's 32-byte slice: k-steps 2w4, 2w4+1
    uint32_t h0[4], h1[4];
    e2m1x8_to_h2(word(w4 < 4 ? k0a : k0b, w4 & 3), h0);
    e2m1x8_to_h2(word(w4 < 4 ? k1a : k1b, w4 & 3), h1);
    const uint32_t s0 = sc0[w4 >> 1], s1 = sc1[w4 >> 1];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int st = 2 * w4 + e;
      const uint2 b = lds64(q + st * 256);
      q36k::mma_f16(a2[e], hmul2(h0[2 * e], s0), hmul2(h1[2 * e], s1), hmul2(h0[2 * e + 1], s0),
                    hmul2(h1[2 * e + 1], s1), b.x, b.y);
    }
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) acc[e] = a2[0][e] + a2[1][e];
}

// O^T += V^T P^T for one 16-token tile (loaded by load_v): tokens 2j, 2j+1 (pair row pr0, pr0 & 3
// == j) and 2j+8, 2j+9 (pair row pr0 + 4), first token row t0r = 2 pr0, channels 32g .. 32g+31 (a V byte holds
// one channel of a token pair = one f16x2 A register). rel = valid tokens of the tile counted from
// its first token (< 16: the rest may hold any bytes, NaN scales included, and are zeroed).
struct VTile {
  uint4 va, vb, vc, vd;
  uint32_t x0, x1, x2, x3;
};
__device__ __forceinline__ VTile load_v(uint32_t base, int pr0, int g, int j) {
  const uint32_t hv = (j & 1) | ((j & 2) << 1);
  const uint32_t ca = ((2 * g) ^ hv) << 4, cb = ((2 * g + 1) ^ hv) << 4;
  VTile t;
  t.va = lds128(base + kVOff + pr0 * 256 + ca);
  t.vb = lds128(base + kVOff + pr0 * 256 + cb);
  t.vc = lds128(base + kVOff + (pr0 + 4) * 256 + ca);
  t.vd = lds128(base + kVOff + (pr0 + 4) * 256 + cb);
  const int t0r = 2 * pr0;
  t.x0 = lds16(base + kVsOff + t0r * 16 + 2 * g);
  t.x1 = lds16(base + kVsOff + (t0r + 1) * 16 + 2 * g);
  t.x2 = lds16(base + kVsOff + (t0r + 8) * 16 + 2 * g);
  t.x3 = lds16(base + kVsOff + (t0r + 9) * 16 + 2 * g);
  return t;
}
__device__ __forceinline__ void tile_pv(const VTile& vt, int j, int rel, uint32_t b01, uint32_t b23,
                                        float (&o)[16][4]) {
  const uint4 va = vt.va, vb = vt.vb, vc = vt.vc, vd = vt.vd;
  const uint32_t x0 = vt.x0, x1 = vt.x1, x2 = vt.x2, x3 = vt.x3;
  // Scale pairs (token 2j | 2j+1) and (2j+8 | 2j+9) of channel blocks 2g (m-tiles < 8), 2g+1.
  uint32_t pa01 = e4m3x2_to_h2(prmt(x0, x1, 0x0040));
  uint32_t pb01 = e4m3x2_to_h2(prmt(x0, x1, 0x0051));
  uint32_t pa23 = e4m3x2_to_h2(prmt(x2, x3, 0x0040));
  uint32_t pb23 = e4m3x2_to_h2(prmt(x2, x3, 0x0051));
  if (rel < 16) {
    const uint32_t m01 = (2 * j < rel ? 0x0000ffffu : 0u) | (2 * j + 1 < rel ? 0xffff0000u : 0u);
    const uint32_t m23 = (2 * j + 8 < rel ? 0x0000ffffu : 0u) | (2 * j + 9 < rel ? 0xffff0000u : 0u);
    pa01 &= m01;
    pb01 &= m01;
    pa23 &= m23;
    pb23 &= m23;
  }
#pragma unroll
  for (int w8 = 0; w8 < 8; ++w8) {  // word of the 32-byte slices: m-tiles 2 w8, 2 w8 + 1
    uint32_t y0[4], y2[4];
    e2m1x8_to_h2(word(w8 < 4 ? va : vb, w8 & 3), y0);
    e2m1x8_to_h2(word(w8 < 4 ? vc : vd, w8 & 3), y2);
    const uint32_t sa = w8 < 4 ? pa01 : pb01, sb = w8 < 4 ? pa23 : pb23;
#pragma unroll
    for (int e = 0; e < 2; ++e)
      q36k::mma_f16(o[2 * w8 + e], hmul2(y0[2 * e], sa), hmul2(y0[2 * e + 1], sa), hmul2(y2[2 * e], sb),
                    hmul2(y2[2 * e + 1], sb), b01, b23);
  }
}

// ---- Output, merge & decode kernel ----------------------------------------------------------------------------------

// Output row of unit u = 2 b + head: bf16 [8 heads][256] at the sequence's q row.
__device__ __forceinline__ __nv_bfloat16* out_unit(__nv_bfloat16* out, const int32_t* __restrict__ cu_seqlens_q, int u) {
  return out + static_cast<int64_t>(__ldg(cu_seqlens_q + (u >> 1))) * Q36K_ATTN_OUT_DIM + (u & 1) * kGroup * kHeadDim;
}

// Merge of partials k = kbeg + i kstep (i < cnt <= 32) of a unit by the 8 consumer warps of a CTA (warp w: q head w of
// the group, lane: channels 8 lane .. 8 lane + 7; lane i also holds partial i's max and sum). In order of i: M = max
// m_i (exact in any order), f_i = exp2(m_i - M) (0 for an empty warp state), L = sum f_i l_i (warp tree), acc =
// sum f_i o_i (sequential in i). Writes out = acc / L as bf16 to dout, or (dout null) the partial (acc, M, L) to dpart,
// which may be the first partial's own slot (each warp reads only its head's values, all before it writes them). The
// partials were written by other CTAs of this grid: L2 loads after the caller's acquire fence. The first kBatch
// partials' channels load together with the maxima (one L2 round trip for up to kBatch partials).
// (Not inlined: inlined at its three call sites it pushes the kernel past the 168-register limit of 9 warps.)
__device__ __noinline__ void merge_partials(const float* part, int first, int kbeg, int kstep, int cnt, float* dpart,
                                            __nv_bfloat16* dout, int warp, int lane) {
  constexpr int kBatch = 8;  // partials in flight per lane (more spills in the caller)
  const int h = warp, c = 8 * lane;
  auto at = [&](int i) { return part + part_slot(first, kbeg + i * kstep) * kPartFloats; };
  float m = -INFINITY, l = 0.f;
  if (lane < cnt) {
    const float* p = at(lane) + kGroup * kHeadDim;
    m = __ldcg(p + h);
    l = __ldcg(p + kGroup + h);
  }
  float4 v0[kBatch], v1[kBatch];
  auto load = [&](int t0) {
#pragma unroll
    for (int t = 0; t < kBatch; ++t) {
      if (t0 + t < cnt) {
        const float4* p = reinterpret_cast<const float4*>(at(t0 + t) + h * kHeadDim + c);
        v0[t] = __ldcg(p);
        v1[t] = __ldcg(p + 1);
      }
    }
  };
  load(0);
  const float M = q36k::warp_max(m);
  const float f = m == -INFINITY ? 0.f : exp2f(m - M);
  const float L = q36k::warp_sum(f * l);
  float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f), acc1 = acc0;
  for (int t0 = 0; t0 < cnt; t0 += kBatch) {
    if (t0 > 0) load(t0);
#pragma unroll
    for (int t = 0; t < kBatch; ++t) {
      const float ft = __shfl_sync(0xffffffffu, f, (t0 + t) & 31);
      if (t0 + t < cnt) {
        acc0.x += ft * v0[t].x;
        acc0.y += ft * v0[t].y;
        acc0.z += ft * v0[t].z;
        acc0.w += ft * v0[t].w;
        acc1.x += ft * v1[t].x;
        acc1.y += ft * v1[t].y;
        acc1.z += ft * v1[t].z;
        acc1.w += ft * v1[t].w;
      }
    }
  }
  if (dout == nullptr) {
    float4* d = reinterpret_cast<float4*>(dpart + h * kHeadDim + c);
    d[0] = acc0;
    d[1] = acc1;
    if (lane == 0) {
      dpart[kGroup * kHeadDim + h] = M;
      dpart[kGroup * kHeadDim + kGroup + h] = L;
    }
    return;
  }
  const float inv = L > 0.f ? 1.f / L : 0.f;
  const __nv_bfloat162 r0 = __floats2bfloat162_rn(acc0.x * inv, acc0.y * inv);
  const __nv_bfloat162 r1 = __floats2bfloat162_rn(acc0.z * inv, acc0.w * inv);
  const __nv_bfloat162 r2 = __floats2bfloat162_rn(acc1.x * inv, acc1.y * inv);
  const __nv_bfloat162 r3 = __floats2bfloat162_rn(acc1.z * inv, acc1.w * inv);
  uint4 v;
  v.x = *reinterpret_cast<const uint32_t*>(&r0);
  v.y = *reinterpret_cast<const uint32_t*>(&r1);
  v.z = *reinterpret_cast<const uint32_t*>(&r2);
  v.w = *reinterpret_cast<const uint32_t*>(&r3);
  *reinterpret_cast<uint4*>(dout + h * kHeadDim + c) = v;
}

[[maybe_unused]]
__global__ void __launch_bounds__(kThreads, 1)
    attn_kv4_decode_kernel(__nv_bfloat16* __restrict__ out, float* __restrict__ part, int32_t* __restrict__ ctr,
                           int32_t* __restrict__ unit_info, const uint8_t* __restrict__ q_fp8,
                           const uint8_t* __restrict__ kv, int64_t page_bytes,
                           const int32_t* __restrict__ page_table, int64_t page_table_stride,
                           const int32_t* __restrict__ kv_lens, const int32_t* __restrict__ cu_seqlens_q,
                           int num_seqs) {
  extern __shared__ __align__(128) uint8_t smem[];
  int* s_cum = reinterpret_cast<int*>(smem + kSmCum);
  int* s_red = reinterpret_cast<int*>(smem + kSmRed);
  const uint32_t bar_full = q36k::smem_u32(smem + kSmBar), bar_empty = bar_full + kStages * 8;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid == 0) {
    for (int s = 0; s < kStages; ++s) {
      q36k::mbar_init(bar_full + s * 8, 1);
      q36k::mbar_init(bar_empty + s * 8, kWarpsPerPage);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // PDL rider (common/pdl.cuh): the cost-line scan and the schedule read only kv_lens, step metadata written before
  // the step or by the MTP metadata kernel at least two launches back (L2 loads). The page table, Q and the KV the
  // preceding prep kernel wrote are read only after the wait.
  build_cum(kv_lens, num_seqs, s_cum, s_red);
  SchedPrm* s_sched = reinterpret_cast<SchedPrm*>(smem + kSmSched);
  volatile int* s_mlist = reinterpret_cast<int*>(smem + kSmMList);
  if (tid == 0) {
    init_sched(s_sched, s_cum, num_seqs);
    s_mlist[0] = 0;
  }
  __syncthreads();
  q36k::pdl_wait();
  q36k::pdl_trigger();
  // Merge-kernel mode (unit_info set, small batches): split units only write their partials; CTA 0 records every
  // unit's (first CTA, segment count) for attn_kv4_merge_kernel.
  if (unit_info != nullptr && blockIdx.x == 0) {
    const Sched s0(s_sched, s_cum, num_seqs);
    for (int v = tid; v < 2 * num_seqs; v += kThreads) {
      int n, first;
      s0.split_of(v, n, first);
      unit_info[2 * v] = first;
      unit_info[2 * v + 1] = s0.pages(v >> 1) > 0 ? n : 0;
    }
  }

  if (warp == kWarps) {  // producer
    if (lane == 0) {
      const uint64_t pol = q36k::evict_first_policy();
      uint32_t k = 0;
      Sched sc(s_sched, s_cum, num_seqs);
      Seg sg;
      while (sc.next(kv_lens, sg)) {
        const int32_t* pt = page_table + static_cast<int64_t>(sc.b()) * page_table_stride;
        for (int p = sg.p0; p < sg.p1; ++p, ++k) {
          const uint32_t s = k % kStages;
          q36k::mbar_wait(bar_empty + s * 8, ((k / kStages) & 1) ^ 1);
          q36k::mbar_arrive_tx(bar_full + s * 8, kHeadBytes);
          const uint8_t* src =
              kv + static_cast<int64_t>(__ldg(pt + p)) * page_bytes + static_cast<int64_t>(sc.head()) * kHeadBytes;
          q36k::bulk_load(q36k::smem_u32(smem + kSmStage + s * kHeadBytes), src, kHeadBytes, bar_full + s * 8, pol);
        }
      }
    }
    return;
  }

  const int g = lane >> 2, j = lane & 3;
  const int grp = warp / kWarpsPerPage, wq = warp % kWarpsPerPage;
  float* s_mo = reinterpret_cast<float*>(smem + kSmMergeO);
  float2* s_ml = reinterpret_cast<float2*>(smem + kSmMergeMl);
  uint32_t k = 0;
  Sched sc(s_sched, s_cum, num_seqs);
  Seg it;
  while (sc.next(kv_lens, it)) {
    if (it.p0 == it.p1) {  // no KV: zero output
      *reinterpret_cast<uint4*>(out_unit(out, cu_seqlens_q, sc.u - 1) + warp * kHeadDim + 8 * lane) =
          make_uint4(0, 0, 0, 0);
      continue;
    }
    // Q fragments: head g of the kv head's group, channels 64j + 4s + {0,1} (b0b1) and {2,3} (b2b3). They live in
    // shared memory (kSmQ), not in 32 registers per thread through the page loop: warp 0 stores them once per unit
    // for all consumer warps (the previous unit's readers are past the combine tree's barriers). Same output bits,
    // 1.5% faster at the C1024 MTP shape on VR200 (729 -> 718 us; experiment 20261118T095738Z-kv4-vs-fi9315).
    const uint32_t s_q = q36k::smem_u32(smem + kSmQ) + lane * 8;
    if (warp == 0) {
      const int row = __ldg(cu_seqlens_q + sc.b());
      const uint4* qp = reinterpret_cast<const uint4*>(
          q_fp8 + (static_cast<int64_t>(row) * kNumQHeads + sc.head() * kGroup + g) * kHeadDim + 64 * j);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint4 v = __ldg(qp + c);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const uint32_t w = word(v, e);
          sts64(s_q + (c * 4 + e) * 256, e4m3x2_to_h2(w), e4m3x2_to_h2(w >> 16));
        }
      }
    }
    q36k::bar_sync(1, kWarps * 32);
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;

    for (int p = it.p0; p < it.p1; ++p, ++k) {
      if (static_cast<int>(k % kTilesPerWarp) != grp) continue;  // the other group's page
      const uint32_t s = k % kStages;
      q36k::mbar_wait(bar_full + s * 8, (k / kStages) & 1);
      const int tok0 = p * kPageSize + 16 * kTilesPerWarp * wq;
      if (tok0 < it.len) {
        const uint32_t base = q36k::smem_u32(smem + kSmStage + s * kHeadBytes);
        const int rel = it.len - tok0;  // valid tokens from the warp's first token
        // ---- S^T = K Q^T, online softmax (log2 units, lazy rescale) over the warp's tiles.
        // (Releasing the stage right after loading the fragments, before the math, measured no faster:
        // the fragments then occupy registers through the softmax.)
        float sv[kTilesPerWarp][4];
#pragma unroll
        for (int t = 0; t < kTilesPerWarp; ++t) {
          float acc[4];
          tile_qk(load_k(base, 16 * (kTilesPerWarp * wq + t) + g, g, j), s_q, acc);
#pragma unroll
          for (int e = 0; e < 4; ++e) sv[t][e] = acc[e] * kScaleLog2;
          if (rel < 16 * kTilesPerWarp) {
            if (16 * t + g >= rel) sv[t][0] = sv[t][1] = -INFINITY;
            if (16 * t + g + 8 >= rel) sv[t][2] = sv[t][3] = -INFINITY;
          }
        }
        float t0 = -INFINITY, t1 = -INFINITY;
#pragma unroll
        for (int t = 0; t < kTilesPerWarp; ++t) {
          t0 = fmaxf(t0, fmaxf(sv[t][0], sv[t][2]));
          t1 = fmaxf(t1, fmaxf(sv[t][1], sv[t][3]));
        }
#pragma unroll
        for (int off = 4; off < 32; off <<= 1) {
          t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, off));
          t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, off));
        }
        if (__any_sync(0xffffffffu, t0 > m0 + kLazyMax || t1 > m1 + kLazyMax)) {
          const float n0 = fmaxf(m0, t0), n1 = fmaxf(m1, t1);
          const float c0 = m0 == -INFINITY ? 0.f : exp2f(m0 - n0);
          const float c1 = m1 == -INFINITY ? 0.f : exp2f(m1 - n1);
          l0 *= c0;
          l1 *= c1;
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            o[i][0] *= c0;
            o[i][2] *= c0;
            o[i][1] *= c1;
            o[i][3] *= c1;
          }
          m0 = n0;
          m1 = n1;
        }
        // ---- O^T += V^T P^T per tile.
#pragma unroll
        for (int t = 0; t < kTilesPerWarp; ++t) {
          const float p0 = exp2f(sv[t][0] - m0), p1 = exp2f(sv[t][1] - m1);
          const float p2 = exp2f(sv[t][2] - m0), p3 = exp2f(sv[t][3] - m1);
          l0 += p0 + p2;
          l1 += p1 + p3;
          const uint32_t b01 = movmatrix_t(pack_h2(p0, p1));  // (head g; tokens 2j, 2j+1)
          const uint32_t b23 = movmatrix_t(pack_h2(p2, p3));  // (head g; tokens 2j+8, 2j+9)
          tile_pv(load_v(base, 8 * (kTilesPerWarp * wq + t) + j, g, j), j, rel - 16 * t, b01, b23, o);
        }
      }
      __syncwarp();
      if (lane == 0) q36k::mbar_arrive(bar_empty + s * 8);
    }

    // ---- combine the 8 warps of this item in registers (tree 8 -> 4 -> 2 -> 1 through shared
    // memory), warp 0 writes the item's partial.
#pragma unroll
    for (int off = 4; off < 32; off <<= 1) {
      l0 += __shfl_xor_sync(0xffffffffu, l0, off);
      l1 += __shfl_xor_sync(0xffffffffu, l1, off);
    }
#pragma unroll
    for (int half = kWarps / 2; half >= 1; half >>= 1) {
      const int slot = warp & (half - 1);
      float* x0 = s_mo + slot * kMergeSlot + (2 * j) * kMergeHead + g * kMergeG;
      float* x1 = x0 + kMergeHead;
      if (warp >= half && warp < 2 * half) {
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
          *reinterpret_cast<float4*>(x0 + 2 * i) = make_float4(o[i][0], o[i][2], o[i + 1][0], o[i + 1][2]);
          *reinterpret_cast<float4*>(x1 + 2 * i) = make_float4(o[i][1], o[i][3], o[i + 1][1], o[i + 1][3]);
        }
        if (g == 0) {
          s_ml[slot * kGroup + 2 * j] = make_float2(m0, l0);
          s_ml[slot * kGroup + 2 * j + 1] = make_float2(m1, l1);
        }
      }
      q36k::bar_sync(1, kWarps * 32);
      if (warp < half) {
        const float2 p0 = s_ml[slot * kGroup + 2 * j], p1 = s_ml[slot * kGroup + 2 * j + 1];
        const float n0 = fmaxf(m0, p0.x), n1 = fmaxf(m1, p1.x);
        const float a0 = m0 == -INFINITY ? 0.f : exp2f(m0 - n0), b0 = p0.x == -INFINITY ? 0.f : exp2f(p0.x - n0);
        const float a1 = m1 == -INFINITY ? 0.f : exp2f(m1 - n1), b1 = p1.x == -INFINITY ? 0.f : exp2f(p1.x - n1);
        l0 = l0 * a0 + p0.y * b0;
        l1 = l1 * a1 + p1.y * b1;
        m0 = n0;
        m1 = n1;
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
          const float4 y0 = *reinterpret_cast<const float4*>(x0 + 2 * i);
          const float4 y1 = *reinterpret_cast<const float4*>(x1 + 2 * i);
          o[i][0] = o[i][0] * a0 + y0.x * b0;
          o[i][2] = o[i][2] * a0 + y0.y * b0;
          o[i + 1][0] = o[i + 1][0] * a0 + y0.z * b0;
          o[i + 1][2] = o[i + 1][2] * a0 + y0.w * b0;
          o[i][1] = o[i][1] * a1 + y1.x * b1;
          o[i][3] = o[i][3] * a1 + y1.y * b1;
          o[i + 1][1] = o[i + 1][1] * a1 + y1.z * b1;
          o[i + 1][3] = o[i + 1][3] * a1 + y1.w * b1;
        }
      }
      q36k::bar_sync(1, kWarps * 32);  // slots free for the next round / item
    }
    int n, first;
    sc.split(n, first);
    if (n == 1) {  // whole unit: normalize and write the output
      if (warp == 0) {
        const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f, inv1 = l1 > 0.f ? 1.f / l1 : 0.f;
        __nv_bfloat16* d0 = out_unit(out, cu_seqlens_q, sc.u - 1) + (2 * j) * kHeadDim + 32 * g;
        __nv_bfloat16* d1 = d0 + kHeadDim;
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
          const __nv_bfloat162 a = __floats2bfloat162_rn(o[i][0] * inv0, o[i][2] * inv0);
          const __nv_bfloat162 b = __floats2bfloat162_rn(o[i + 1][0] * inv0, o[i + 1][2] * inv0);
          const __nv_bfloat162 c = __floats2bfloat162_rn(o[i][1] * inv1, o[i][3] * inv1);
          const __nv_bfloat162 d = __floats2bfloat162_rn(o[i + 1][1] * inv1, o[i + 1][3] * inv1);
          *reinterpret_cast<uint2*>(d0 + 2 * i) =
              make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
          *reinterpret_cast<uint2*>(d1 + 2 * i) =
              make_uint2(*reinterpret_cast<const uint32_t*>(&c), *reinterpret_cast<const uint32_t*>(&d));
        }
      }
      continue;
    }
    // Split unit: write the partial and arrive (at the unit's counter, or with a merge tree at its group's). The last
    // to arrive merges after its CTA's own segments (registers are free then); counters go back to 0.
    if (warp == 0) {
      const int k = static_cast<int>(blockIdx.x) - first;
      float* pd = part + part_slot(first, k) * kPartFloats;
      float* d0 = pd + (2 * j) * kHeadDim + 32 * g;
      float* d1 = d0 + kHeadDim;
#pragma unroll
      for (int i = 0; i < 16; i += 2) {
        *reinterpret_cast<float4*>(d0 + 2 * i) = make_float4(o[i][0], o[i][2], o[i + 1][0], o[i + 1][2]);
        *reinterpret_cast<float4*>(d1 + 2 * i) = make_float4(o[i][1], o[i][3], o[i + 1][1], o[i + 1][3]);
      }
      if (g == 0) {
        pd[kGroup * kHeadDim + 2 * j] = m0;
        pd[kGroup * kHeadDim + 2 * j + 1] = m1;
        pd[kGroup * kHeadDim + kGroup + 2 * j] = l0;
        pd[kGroup * kHeadDim + kGroup + 2 * j + 1] = l1;
      }
      // One thread releases the warp's partial (the warp barrier orders the other lanes' stores before it) and, if
      // last, acquires the others' (the CTA barrier before the merges extends it to all warps).
      __syncwarp();
      if (lane == 0 && unit_info == nullptr) {
        int T, ng;
        merge_groups(n, T, ng);
        const int gi = ng == 1 ? -1 : k / T;
        int32_t* c = gi < 0 ? ctr + (sc.u - 1) : ctr + kCtrGroups + part_slot(first, gi * T);
        if (arrive(c) == (gi < 0 ? n : min(T, n - gi * T)) - 1) {
          *c = 0;
          const int e = s_mlist[0];
          s_mlist[1 + 4 * e] = sc.u - 1;
          s_mlist[2 + 4 * e] = n;
          s_mlist[3 + 4 * e] = first;
          s_mlist[4 + 4 * e] = gi;
          s_mlist[0] = e + 1;
        }
      }
    }
  }
  q36k::bar_sync(1, kWarps * 32);  // merge list complete
  const int merges = s_mlist[0];
  for (int e = 0; e < merges; ++e) {
    const int u = s_mlist[1 + 4 * e], n = s_mlist[2 + 4 * e], first = s_mlist[3 + 4 * e], gi = s_mlist[4 + 4 * e];
    __nv_bfloat16* dst = out_unit(out, cu_seqlens_q, u);
    if (gi < 0) {
      merge_partials(part, first, 0, 1, n, nullptr, dst, warp, lane);
      continue;
    }
    int T, ng;
    merge_groups(n, T, ng);
    merge_partials(part, first, gi * T, 1, min(T, n - gi * T), part + part_slot(first, gi * T) * kPartFloats, nullptr,
                   warp, lane);
    q36k::bar_sync(1, kWarps * 32);  // the group partial is written
    if (tid == 0) {
      int32_t* c = ctr + u;
      const bool last = arrive(c) == ng - 1;
      if (last) *c = 0;
      s_mlist[9] = last;
    }
    q36k::bar_sync(1, kWarps * 32);
    if (s_mlist[9]) merge_partials(part, first, 0, T, ng, nullptr, dst, warp, lane);
  }
}

// Merge kernel for small batches (q36k::attn::decode_kv4 with num_seqs <= kMergeKernelMaxSeqs): there one unit is split
// over up to ~half the SMs, and the in-kernel last-arriver merge (a serial chain of L2 round trips on one CTA) was
// slower than merging in parallel. CTA per (sequence, q head, group of kMergeCw<G> = 256 / G output channels); G
// (1..8) grows until the grid covers the SMs. Per output element, in segment order: M = max of the segments' maxima,
// f_i = exp2(m_i - M) (0 for an empty warp state), L += f_i l_i, acc += f_i o_i[c]. The (max, sum) pairs and f_i are
// staged in shared memory; the segments' channel slices stream through two shared-memory stages of kMergeStage floats
// loaded by the whole CTA while the kMergeCw / 32 fold warps fold the previous stage. Units the decode kernel wrote
// whole (unit_info n <= 1) are skipped.
constexpr int kMergeThreads = 256;
constexpr int kMergeStage = 4096;  // floats per stage buffer
template <int G>
constexpr int kMergeCw = kHeadDim / G;
template <int G>
__global__ void __launch_bounds__(kMergeThreads)
    attn_kv4_merge_kernel(__nv_bfloat16* __restrict__ out, const float* __restrict__ part,
                          const int32_t* __restrict__ unit_info, const int32_t* __restrict__ cu_seqlens_q,
                          int max_items) {
  constexpr int kCw = kMergeCw<G>;
  constexpr int kItems = kMergeStage / kCw;                // segments per stage
  constexpr int kPerThread = kMergeStage / kMergeThreads;  // loads per thread per stage
  static_assert(kCw % 32 == 0 && kMergeStage % kCw == 0 && kMergeStage % kMergeThreads == 0, "merge tiling");
  extern __shared__ __align__(16) float s_merge[];  // f[max_items], l[max_items], stage[2][kMergeStage]
  __shared__ float s_red[kMergeThreads / 32];
  const int b = blockIdx.x, kvh = blockIdx.y / kGroup, h = blockIdx.y % kGroup, c0 = blockIdx.z * kCw;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  q36k::pdl_wait();
  q36k::pdl_trigger();
  const int u = 2 * b + kvh, first = unit_info[2 * u], n = unit_info[2 * u + 1];
  if (n <= 1) return;
  float* const s_f = s_merge;
  float* const s_l = s_merge + max_items;
  float* const s_stage = s_merge + 2 * ((max_items + 1) / 2 * 2);
  auto item = [&](int i) { return part + part_slot(first, i) * kPartFloats; };
  float M = -INFINITY;
  for (int i = tid; i < n; i += kMergeThreads) {
    const float mi = item(i)[kGroup * kHeadDim + h];
    s_f[i] = mi;
    s_l[i] = item(i)[kGroup * kHeadDim + kGroup + h];
    M = fmaxf(M, mi);
  }
  M = q36k::warp_max(M);
  if (lane == 0) s_red[warp] = M;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kMergeThreads / 32; ++w) M = fmaxf(M, s_red[w]);
  for (int i = tid; i < n; i += kMergeThreads) {
    const float mi = s_f[i];
    s_f[i] = mi == -INFINITY ? 0.f : exp2f(mi - M);
  }
  // Stage loads: element e of a stage = segment e / kCw, channel c0 + e % kCw.
  float v[kPerThread];
  auto load = [&](int st) {
#pragma unroll
    for (int e2 = 0; e2 < kPerThread; ++e2) {
      const int e = tid + e2 * kMergeThreads, i = st * kItems + e / kCw;
      v[e2] = i < n ? item(i)[h * kHeadDim + c0 + e % kCw] : 0.f;
    }
  };
  auto store = [&](int st) {
    float* const dst = s_stage + (st & 1) * kMergeStage;
#pragma unroll
    for (int e2 = 0; e2 < kPerThread; ++e2) dst[tid + e2 * kMergeThreads] = v[e2];
  };
  const int stages = (n + kItems - 1) / kItems;
  load(0);
  store(0);
  __syncthreads();  // s_f complete, stage 0 stored
  float L = 0.f, acc = 0.f;
  const int cl = warp * 32 + lane;  // fold warps: channel c0 + cl
  for (int st = 0; st < stages; ++st) {
    if (st + 1 < stages) load(st + 1);
    if (cl < kCw) {
      const float* const src = s_stage + (st & 1) * kMergeStage + cl;
      const int ib = st * kItems, ie = min(kItems, n - ib);
      for (int i = 0; i < ie; ++i) {
        const float f = s_f[ib + i];
        L += f * s_l[ib + i];
        acc += f * src[i * kCw];
      }
    }
    if (st + 1 < stages) store(st + 1);
    __syncthreads();
  }
  if (cl < kCw) {
    const float inv = L > 0.f ? 1.f / L : 0.f;
    out[static_cast<int64_t>(__ldg(cu_seqlens_q + b)) * Q36K_ATTN_OUT_DIM + (kvh * kGroup + h) * kHeadDim + c0 + cl] =
        __float2bfloat16_rn(acc * inv);
  }
}

// Channel groups per q head (the launcher picks the smallest power of two <= 8 whose grid covers the SMs).
template __global__ void attn_kv4_merge_kernel<1>(__nv_bfloat16*, const float*, const int32_t*, const int32_t*, int);
template __global__ void attn_kv4_merge_kernel<2>(__nv_bfloat16*, const float*, const int32_t*, const int32_t*, int);
template __global__ void attn_kv4_merge_kernel<4>(__nv_bfloat16*, const float*, const int32_t*, const int32_t*, int);
template __global__ void attn_kv4_merge_kernel<8>(__nv_bfloat16*, const float*, const int32_t*, const int32_t*, int);

// Merge-kernel mode: (first CTA, segment count) per unit after the partials.
[[maybe_unused]] constexpr size_t kUnitInfoBytes = 2 * Q36K_ATTN_MAX_SEQS * 2 * sizeof(int32_t);

}  // namespace
