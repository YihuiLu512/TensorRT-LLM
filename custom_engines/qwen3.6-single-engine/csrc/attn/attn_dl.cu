// Die-aware paged FP8 decode / MTP-verify attention: persistent tcgen05 kernel (launched by
// crates/q36k/src/attn/dl.rs; see include/q36k/attn.h).
//
// Adapted from Kernel Factory decode candidate 34c2c89d (CuTe DSL, KF campaign
// 20261007T093546Z-kf-fast-kernel-team-brief/runs/kernels/decode, Apache-2.0) for the 10-warp tcgen05 (umma + tmem +
// mbarrier: 1 producer + 1 MMA + 8 softmax warps) tile pipeline, with a new die-aware persistent work queue and
// deferred merge list.
//
// Design:
//   * One persistent CTA per SM. Work is the page space of every (sequence, kv head) stream. On a dual-die GPU each
//     die has its own page space, cut into chunks of equal page count, about chunks_per_sm per SM of the die. Die
//     placement (where the engine allocated the KV): striped (die_split_page 0: page p of every sequence on die
//     p % 2, so every step's KV is balanced between the dies whatever the batch) or per sequence (die_split_page > 0:
//     the whole sequence on the die of its first page, pages >= die_split_page on die 1). A CTA takes chunks only from
//     its own SM's die queue (die from the probed %smid table, q36k/die.h), then (optionally) steals the other die's
//     remaining chunks. Without a die table there is one queue and one page space (interleaved memory).
//   * A chunk is cut at stream boundaries into segments. A segment that covers a whole stream writes the output;
//     otherwise it writes an fp32 partial (O, row max, row sum) to a slot of the workspace. The CTA finishing a
//     stream's last piece appends the stream to a global merge list (as up to 4 row parts when the launch has fewer
//     split streams than CTAs); CTAs whose chunk queues are exhausted take entries from that list and merge their
//     pieces in a fixed order (deterministic for given lengths and SM count), the pieces brought into the free stage
//     ring by bulk copies. Deferring the merges keeps every CTA's KV stream running and spreads the merges over all
//     CTAs at the end (merging inline let the CTA that happened to finish many streams' last pieces add a tail of 7-10
//     merges). With chunks_per_sm 1 most pieces end with their chunk, so the last merges follow the slowest CTA:
//     runs/attn-dl-tune measured per-SM streaming rates ~±2-4% apart within a die; finer tail chunks to balance them
//     cost more in segment switches and larger merges than they saved. A segment switch itself costs a CTA 2-5 us
//     (Q load, epilogue), so the split counts kSegPages virtual pages before every stream: CTAs whose chunks hold
//     many short streams get fewer pages.
//   * Warp roles: warp 8 = producer (chunk queue, segment ring, TMA of K and V halves of each (page, kv head) through
//     a 6-stage 32 KiB ring), warp 9 = MMA issuer, warps 0-7 = softmax / epilogue / merge.
//   * S = Q K^T: tcgen05 kind::f8f6f4 M=128 x N=128 tokens x K=256 (4 MMAs of K=64; 8 of K=32 off sm_107) into one of
//     two TMEM S buffers.
//     The 128 MMA rows hold up to 8 query tokens x 8 heads twice: lane 32 qd + 16 gq + 8 lo + i is query i of head
//     2 qd + gq, lo = 0 the "hi" copy and lo = 1 the "lo" copy of the same row. Hi lanes store P_hi = e4m3(x), lo
//     lanes P_lo = e4m3((x - P_hi) * 16), so O = O_hi + O_lo / 16 carries ~8 significant bits of P with FP8 V.
//     x = exp2(s * scale * log2e - m_ref + log2(448) - tau), m_ref a lazily raised row max (O rescaled only when
//     the max grows by more than tau).
//   * O += P V: A = P from TMEM (in place of the S buffer), B = V (MN-major SW128), M=128 x N=256 x K=128 tokens.
//   * Softmax warp w: TMEM lane quadrant qd = w % 4, token half hf = w / 4 of every page; the hi and lo lanes of a
//     row split the half's 64 tokens (32 each) and swap the other part of P through a shuffle.
//   * FP4-V variant (attn_dl_v4_kernel, --kv-dtype fp8_k8v4pt; q36k/attn.h Q36K_ATTN_V4PT_*): K from the FP8 pool as
//     above, V from the side pool (V^T e2m1 SW64 K-major + one fp32 scale per token), so a page streams 48.5 KiB
//     instead of 64. Three rings (see kV4K): per (page, kv head) the 512 B of scales (scale slot) and K (K slot), and
//     the 16 KiB of V^T (V slot) kV4VLag pages later: a K slot frees after QK, a scale slot once the softmax has read
//     the prepared scales, a V slot after P V, so no part of a page holds its buffer for the stages that do not use it
//     (one K / V slot pair per page held the page's K through softmax and P V: the ring then bounded the bytes in
//     flight). The V scale of token t is folded into P. Each softmax thread owns one 32-token block of its row. A
//     scale warp (warp 10) turns each page's scales in place into s' = s 2^-E (f16 pairs) and the UE8M0 word of
//     E = ceil(log2(max s)) per block; a softmax thread reads its block's 17 words at the end of the previous page
//     (shared-memory loads issued after S stall behind the tensor cores' operand reads). After S: the shift
//     k = floor(log2(448 / x_max)) of the thread's half-page tile goes into the exp2 offset, x' = x 2^k <= 448,
//     P' = e4m3(f16(x') s') (top of the e4m3 range: the small p of long contexts stay out of the subnormals), the
//     A scale factor (UE8M0) of the block is 2^(E - k) and the row sum adds x' 2^-k. P' is rounded once (no hi/lo
//     split); the hi and lo lanes of a row keep their own 32 tokens of the half (zeros in the other half), so
//     O = O_hi + O_lo and no P is exchanged.
//     O += P' V: tcgen05 kind::mxf8f6f4.block_scale, A = P' (TMEM), B = V^T e2m1 (packed: the K = 64 form of
//     sm_107a reads 4-bit operands packed; an MN-major e2m1 B, i.e. the [token][dim] order, is an illegal
//     instruction there), SFB = 1. P' has one TMEM buffer (P is stored once P V of the previous page is done) so
//     that the scale factors fit: SFA (row m of the MMA in lane quadrant m / 32, column m / 32 of the block pair's
//     4 columns: each softmax warp writes its own quadrant), SFB (8 columns of 1.0). sm_107a only
//     (runs/K8v4Attn/probe of the C384 push experiment).
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#ifndef Q36K_DL_WATCHDOG
#define Q36K_DL_WATCHDOG 0
#endif
#if Q36K_DL_WATCHDOG
#include <cstdio>
#endif

#include "../common/die.cuh"
#include "../common/pdl.cuh"
#include "../common/ptx.cuh"
#include "q36k/attn.h"
#include "q36k/die.h"

#ifndef Q36K_DL_SEG_PAGES
#define Q36K_DL_SEG_PAGES 3
#endif

namespace {

// ---- Constants & shared-memory layout -------------------------------------------------------------------------------

constexpr int kNumQHeads = Q36K_ATTN_NUM_Q_HEADS;
constexpr int kNumKvHeads = Q36K_ATTN_NUM_KV_HEADS;
constexpr int kGroup = kNumQHeads / kNumKvHeads;
constexpr int kHeadDim = Q36K_ATTN_HEAD_DIM;
constexpr int kPageSize = Q36K_ATTN_PAGE_SIZE;
constexpr int kMaxQ = Q36K_ATTN_DL_MAX_Q_LEN;
constexpr int kRows = kMaxQ * kGroup;  // partial rows per stream: r = i * 8 + head in group
static_assert(2 * kRows == 128, "hi/lo copies of every row fill the 128 MMA rows");

// FP4-V (kV4): warp kScaleWarp turns each page's V scales into the softmax's operands in place (see the scale warp
// below); 11 warps keep 3 warps per SM sub-partition (168 registers), as 10 do.
constexpr int kSmWarps = 8, kProdWarp = 8, kMmaWarp = 9, kScaleWarp = 10, kThreads = 320, kThreadsV4 = 352,
              kSmThreads = 256;
constexpr int kStageBytes = 32768;  // K or V of one (page, kv head): [2 x 128 B column chunk][128 tok][128 B]
constexpr int kStages = 6;
constexpr int kV4HeadBytes = Q36K_ATTN_V4PT_HEAD_BYTES;
constexpr int kV4VBytes = Q36K_ATTN_V4PT_SCALE_OFFSET;                  // V^T of one (page, kv head)
constexpr int kV4ScBytes = kV4HeadBytes - Q36K_ATTN_V4PT_SCALE_OFFSET;  // its fp32 scales
// FP4-V (kV4): three rings, so that each part of a page is held only as long as it is used: K slots (free once QK of
// the page is done), V^T slots (issued kV4VLag pages after the page's K, free once its P V is done) and scale slots
// (with the K, free once every softmax warp has read the prepared scales). Page g: K slot g % kV4K (barriers
// kBarFull / kBarEmpty + K slot), V slot g % kV4V (barriers + kV4K + V slot), scale slot g % kV4Sc. Harness, rhea
// (runs/K8v4Opt): lag 1 vs 0 -0.4..-0.8% per call, lag 2 = lag 0, lag 3 +3%; 5 K + 2 V slots +4%. The K and V^T
// slots fill the FP8 ring exactly; the scale slots, their barriers and the 11-warp scan scratch are in a tail after
// the shared layout of the other forms (kSmV4*), which therefore stays as without FP4-V.
constexpr int kV4K = 4, kV4V = 4, kV4Sc = 8, kV4VLag = 1;
constexpr int kV4VOff = kV4K * kStageBytes;
static_assert(kV4VBytes % 1024 == 0 && kV4ScBytes <= 512, "V4 slots");
static_assert(kV4VOff + kV4V * kV4VBytes <= kStages * kStageBytes, "V4 K / V^T slots in the stage ring");
// V(g) is issued with K(g + lag), whose slot frees after QK(g + lag - kV4K): a lag of kV4K or more deadlocks.
static_assert(kV4VLag >= 0 && kV4VLag < kV4K, "V lag");
// RubiKV (kRk): 9 stages of 21 KiB, so the ring holds ~189 KiB of compressed items in flight (one stage = the K or V
// part of a compressed page-head, 21,504 B; ring and sink items take four stages, one per 128 B column chunk). With the
// FP8 kernel's 6 x 32 KiB a compressed item filled 21 of 32 KiB: 126 KiB in flight, the stream latency-bound at
// 0.87-0.97x the FP8 kernel's time (runs/rk-attn).
constexpr int kStagesRk = 9, kStageBytesRk = Q36K_ATTN_RK_SLAB_VF;
constexpr int kMaxStages = kStagesRk;
constexpr int kCmpRows = Q36K_ATTN_RK_SLAB_VF / 256;  // compressed pool tensor map: a K / V part = 84 rows of 256 B
static_assert(kStagesRk * kStageBytesRk <= kStages * kStageBytes && kStageBytesRk % 1024 == 0, "RubiKV stages");
static_assert(kV4K + kV4V <= kMaxStages, "V4 stage barriers");
constexpr int kSegRing = 8;
constexpr int kSegPages = Q36K_DL_SEG_PAGES;                 // virtual pages per stream switch in the work split
#ifndef Q36K_DL_MIN_CHUNK
#define Q36K_DL_MIN_CHUNK 8
#endif
constexpr int kMinChunk = Q36K_DL_MIN_CHUNK;                 // pages (of one kv head) per chunk, at least
constexpr float kTau = 4.f;                                  // lazy rescale threshold (log2 units)
constexpr float kPOff = 8.807354922057604f - kTau;           // log2(448) - tau
// TMEM columns: S (one buffer, read out by the softmax warps right after QK lands), P (two 32-column e4m3 buffers;
// V4: one, then the PV scale factors: SFA [2 token halves][4 lane quadrants], SFB [8] = 1.0), Q (64 columns = the
// 256 B of each MMA row, the A operand of QK), O (256 fp32 columns).
constexpr uint32_t kTmemCols = 512, kTmemS = 0, kTmemP = 128, kTmemV4Sfa = 160, kTmemV4Sfb = 168, kTmemQ = 192,
                   kTmemO = 256;
// RubiKV (kRk, q36k_attn_decode_dl_rk): UE8M0 scale images of a compressed item (K E2M3 / E2M1, V E2M3 / E2M1, one
// 512 B tcgen05.cp image each) and the constant A scale 2^0 of the block-scaled MMAs, beyond O: 576 columns, allocated
// exclusive.
constexpr uint32_t kTmemColsRk = 576, kTmemKX = 512, kTmemKS = 516, kTmemVX = 520, kTmemVY = 524, kTmemSFA = 528;

// Partial slot: O fp32 [kRows][256], then m [kRows], l [kRows].
constexpr int kSlotFloats = kRows * kHeadDim + 2 * kRows;
constexpr int kColBlocks = 8;  // wide merge cut: column blocks of 32
#ifndef Q36K_DL_WIDE_MIN
#define Q36K_DL_WIDE_MIN 8
#endif
constexpr int kWideMin = Q36K_DL_WIDE_MIN;  // CTAs per split stream from which the merge cut is wide
// Workspace: counters in the attention workspace header, partials in its scratch.
constexpr size_t kCtrOffset = Q36K_ATTN_DL_COUNTER_OFFSET;
constexpr size_t kScratchOffset = 4u << 20;
constexpr size_t kTraceOffset = kCtrOffset + 32768;  // diagnostics: Q36K_DIE_MAX_SMS x kTraceSlots u64
constexpr int kTraceSlots = 26;
static_assert(kTraceOffset + Q36K_DIE_MAX_SMS * kTraceSlots * 8 <= kScratchOffset, "trace in the header");
static_assert(Q36K_ATTN_DL_COUNTER_BYTES <= 32768, "counters below the trace");
// Counters (u32 at kCtrOffset): [0] [1] die chunk queues, [2] exits, [3] merge list length, [4] merge list reads;
// [32, +2 MAX_SEQS) pieces finished per stream; [kCtrList, +2 MAX_SEQS) merge list ((2 b + h) << 8 | part, plus 1;
// 0 empty; at most 2 MAX_SEQS entries: a stream's parts never exceed its share of the CTAs, dl_merge_cut).
constexpr int kCtrList = 32 + 2 * Q36K_ATTN_MAX_SEQS;

// Shared memory (offsets from a 1024-byte aligned base).
constexpr int kSmStage = 0;                                    // kStages x 32 KiB
constexpr int kSmIncl = kSmStage + kStages * kStageBytes;      // int [2][MAX_SEQS]: per-die inclusive page sums
constexpr int kSmKv = kSmIncl + 2 * Q36K_ATTN_MAX_SEQS * 4;    // int [MAX_SEQS]: kv_len
constexpr int kSmQi = kSmKv + Q36K_ATTN_MAX_SEQS * 4;          // int [MAX_SEQS]: row0 | q_len << 28
constexpr int kSmCnt = kSmQi + Q36K_ATTN_MAX_SEQS * 4;         // uint16 [2][MAX_SEQS]: sequences before b in each die
constexpr int kSmMerge = kSmCnt + 2 * Q36K_ATTN_MAX_SEQS * 2;  // [kMergeRing][m, l of a piece]: merge staging
constexpr int kMergeRing = 8;                                  // pieces in flight per merge, at most
constexpr int kMlBytes = 2 * kRows * 4;                        // m [kRows], l [kRows] of a partial slot
constexpr int kSmMx = kSmMerge + kMergeRing * kMlBytes;        // float [2 buf][2 hf][128]: page max exchange
constexpr int kSmLp = kSmMx + 2048;                            // float [2 hf][128]: row sums
constexpr int kSmSeg = kSmLp + 1024;                           // Seg [kSegRing]
constexpr int kSmBar = kSmSeg + kSegRing * 64;                 // mbarriers
constexpr int kNumBars = 2 * kMaxStages + 2 + 2 + 3 + 2 * kSegRing + kMergeRing;
constexpr int kSmScal = kSmBar + kNumBars * 8;  // scalars
constexpr int kSmDie = kSmScal + 128;           // uint8 [256]: SM -> die table
constexpr int kSmEnd = kSmDie + Q36K_DIE_MAX_SMS;
constexpr int kSmBytes = kSmEnd + 1024;  // + alignment slack
static_assert(kSmBytes <= 227 * 1024, "smem budget");
// FP4-V tail: scale slots [kV4Sc][512 B], their barriers [3][kV4Sc], the scan scratch of 11 warps [11][2] (int).
constexpr int kSmV4Sc = (kSmEnd + 127) / 128 * 128;
constexpr int kSmV4Bar = kSmV4Sc + kV4Sc * 512;
constexpr int kSmV4Red = kSmV4Bar + 3 * kV4Sc * 8;
constexpr int kSmV4End = kSmV4Red + 128;
constexpr int kSmBytesV4 = kSmV4End + 1024;  // + alignment slack
static_assert(kSmBytesV4 <= 227 * 1024 && 2 * (kThreadsV4 / 32) * 4 <= 128, "smem budget (FP4-V)");
constexpr int kV4ScOff = kSmV4Sc - kSmStage;
// Barrier indices (bar(i) = kSmBar + 8 i; the FP4-V scale-slot barriers index into the tail).
constexpr int kBarFull = 0, kBarEmpty = kMaxStages, kBarSFull = 2 * kMaxStages, kBarSFree = kBarSFull + 1,
              kBarPFull = kBarSFree + 1, kBarODone = kBarPFull + 2, kBarOFinal = kBarODone + 1,
              kBarQFull = kBarOFinal + 1, kBarSegFull = kBarQFull + 1, kBarSegEmpty = kBarSegFull + kSegRing,
              kBarMerge = kBarSegEmpty + kSegRing,
              kBarScale = (kSmV4Bar - kSmBar) / 8,  // V4: [kV4Sc] scales of the page in scale slot i landed
              kBarScaleRdy = kBarScale + kV4Sc,     // V4: [kV4Sc] ... prepared by the scale warp (32 arrivals)
              kBarScaleFree = kBarScaleRdy + kV4Sc;  // V4: [kV4Sc] ... read by every softmax warp (8 arrivals)
static_assert(kBarMerge + kMergeRing <= kNumBars && (kSmV4Bar - kSmBar) % 8 == 0, "barriers");
// Scalars (int offsets in kSmScal): tmem base, total pages T[2], chunk size C[2], chunks R[2], slot base S[2],
// merge flag, split streams (merges of the launch), largest q_len of a split stream, scan scratch [20] (2 values x 10
// warps; the 4-value scan below reuses it twice; FP4-V: kSmV4Red, 11 warps).
constexpr int kScTmem = 0, kScT = 1, kScC = 3, kScR = 5, kScBase = 7, kScFlag = 9, kScNMerge = 10, kScQMax = 11,
              kScRed = 12;
static_assert(kScRed + 2 * (kThreads / 32) <= 32, "scalars");
// V4 scale slot (fp32 [128] as copied) after the scale warp: f16x2 s' of tokens (2j, 2j + 1) at word j (32-token
// block b: words [16 b, +16)), the block's SFA word at word 64 + b.
constexpr int kV4PrepSfa = 256;

// MMA K (e4m3 elements = bytes per row) of one kind::f8f6f4 MMA: 64 on sm_107 (instruction-descriptor bit 29), 32 on
// the sm_100 family (sm_103a: bit 29 reserved). Each K = 64 step of the issue loops below runs as two K = 32 MMAs
// there: A (TMEM) 8 columns further, K-major SW128 B (K) 32 bytes further inside its 128-byte swizzle row, MN-major
// SW128 B (V) 32 token rows = 4 swizzle atoms (4096 bytes) further.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 1070
constexpr int kMmaK = 64;
#else
constexpr int kMmaK = 32;
#endif
constexpr uint32_t kIdescK = kMmaK == 64 ? 1u << 29 : 0u;
// Instruction descriptors (kind::f8f6f4, e4m3 x e4m3 -> f32).
constexpr uint32_t kIdescQK = (1u << 4) | ((128u >> 3) << 17) | ((128u >> 4) << 24) | kIdescK;
constexpr uint32_t kIdescPV = (1u << 4) | (1u << 16) | ((256u >> 3) << 17) | ((128u >> 4) << 24) | kIdescK;
// V4 (kind::mxf8f6f4.block_scale, sm_107a): A e4m3 (TMEM, K-major), B e2m1 (5) K-major, UE8M0 scales (bit 23),
// N = 256, M = 128 (bit 27), K = 64 packed (bit 31); scale factor ids 0.
constexpr uint32_t kIdescPV4 = (5u << 10) | ((256u >> 3) << 17) | (1u << 23) | ((128u >> 4) << 24) | (1u << 31);

struct Seg {
  int b, h, p0, p1;  // stream (sequence b, kv head h), its pages pstride * j + poff for j in [p0, p1)
  int kv_len, q_len, row0;
  int slot;           // partial slot, -1: the segment is the whole stream
  int npieces;        // pieces of the stream (both dies)
  int pstride, poff;  // 2, die (die-local placement) or 1, 0
  int pad[5];
};
static_assert(sizeof(Seg) == 64, "segment ring entry");

// ---- Device PTX & tcgen05 helpers -----------------------------------------------------------------------------------

__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void tc_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar,
                                            uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst),
      "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ void tma_load_5d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, int c3,
                                            int c4, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;" ::"r"(dst),
      "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(bar), "l"(pol)
      : "memory");
}

// UMMA shared-memory descriptor: SW128, version 1 (sm_100 family).
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return static_cast<uint64_t>((addr & 0x3FFFFu) >> 4) | (static_cast<uint64_t>(lbo >> 4) << 16) |
         (static_cast<uint64_t>(sbo >> 4) << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ void umma_ts(uint32_t d, uint32_t a_tmem, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
      "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, p;\n}" ::"r"(d),
      "r"(a_tmem), "l"(b), "r"(idesc), "r"(acc)
      : "memory");
}
// V4: K-major SW64 descriptor (rows of 64 B: V^T e2m1 rows of 128 tokens; 8-row groups 512 B apart).
__device__ __forceinline__ uint64_t sdesc_sw64(uint32_t addr) {
  return static_cast<uint64_t>((addr & 0x3FFFFu) >> 4) | (static_cast<uint64_t>(16 >> 4) << 16) |
         (static_cast<uint64_t>(512 >> 4) << 32) | (1ull << 46) | (4ull << 61);
}
__device__ __forceinline__ void umma_ts_bs(uint32_t d, uint32_t a_tmem, uint64_t b, uint32_t idesc, uint32_t acc,
                                           uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], [%1], %2, %3, [%5], [%6], p;\n}" ::"r"(d),
      "r"(a_tmem), "l"(b), "r"(idesc), "r"(acc), "r"(sfa), "r"(sfb)
      : "memory");
}
__device__ __forceinline__ void umma_commit(uint32_t bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar) : "memory");
}
// UMMA shared-memory descriptor, no swizzle (canonical K-major: LBO = core-matrix step along K, SBO = 8-row step).
__device__ __forceinline__ uint64_t sdesc_ns(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return static_cast<uint64_t>((addr & 0x3FFFFu) >> 4) | (static_cast<uint64_t>(lbo >> 4) << 16) |
         (static_cast<uint64_t>(sbo >> 4) << 32) | (1ull << 46);
}
// kind::mxf8f6f4.block_scale.block32 instruction descriptor: A e4m3, B format bfmt (3 packed E2M3, 5 packed E2M1),
// K-major, N >> 3 at 17, UE8M0 scales (23), SFA in the 128-lane layout (26), M 128 (27), K 64 (31); scale ids sa (A,
// 29-30) / sb (B, 4-5): the MMA uses bytes id, id + 1 of its scale words for K 0-31 / 32-63 (Stanley Phoong's
// idesc_bs, kernel.py; slice 0a item 3).
__host__ __device__ constexpr uint32_t idesc_bs(uint32_t n, uint32_t sa, uint32_t sb, uint32_t bfmt) {
  return (sb << 4) | (bfmt << 10) | ((n >> 3) << 17) | (1u << 23) | (1u << 26) | (1u << 27) | (sa << 29) | (1u << 31);
}
// RubiKV MMA warp: tcgen05 ops issued by the converged warp, one lane chosen by elect.sync. Issued from `lane == 0`
// (the FP8 path's form), ptxas wraps every tcgen05 op in a one-iteration per-lane loop of ~45-52 clk (kb/rubin
// tcgen05-mma.md, "How ptxas lowers an elected issue"); a RubiKV item issues 16 such ops (4 scale copies, 8 MMAs, 4
// commits), which bounded the item rate below HBM's. One warp issues both Q K and P V: splitting them over two warps
// was ~5 % faster but its interleaved MMAs gave ~1 wrong output in 3,000 random launches (stress_attn_dl_rk.py), and
// a lock that keeps the two warps' MMAs apart made the kernel ~2.8x slower.
__device__ __forceinline__ void umma_ts_e(uint32_t d, uint32_t a_tmem, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n.reg .pred p, e;\nsetp.ne.b32 p, %4, 0;\nelect.sync _|e, 0xffffffff;\n"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, p;\n}" ::"r"(d),
      "r"(a_tmem), "l"(b), "r"(idesc), "r"(acc)
      : "memory");
}
// D (+)= (A 2^SFA)(B 2^SFB): A from TMEM, B from shared memory, UE8M0 scales in TMEM.
__device__ __forceinline__ void umma_bs_e(uint32_t d, uint32_t a_tmem, uint64_t b, uint32_t idesc, uint32_t sfa,
                                          uint32_t sfb, uint32_t acc) {
  asm volatile(
      "{\n.reg .pred p, e;\nsetp.ne.b32 p, %6, 0;\nelect.sync _|e, 0xffffffff;\n"
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.block32 [%0], [%1], %2, %3, [%4], [%5], p;\n}" ::"r"(d),
      "r"(a_tmem), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(acc)
      : "memory");
}
__device__ __forceinline__ void umma_commit_e(uint32_t bar) {
  asm volatile(
      "{\n.reg .pred e;\nelect.sync _|e, 0xffffffff;\n"
      "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n}" ::"r"(bar)
      : "memory");
}
// 32 rows x 16 B of shared memory -> TMEM lanes 32 q + row, columns taddr .. + 3, every lane quadrant q.
__device__ __forceinline__ void tmem_cp_img_e(uint32_t taddr, uint32_t saddr) {
  asm volatile(
      "{\n.reg .pred e;\nelect.sync _|e, 0xffffffff;\n@e tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n}" ::"r"(
          taddr),
      "l"(sdesc_ns(saddr, 128, 128))
      : "memory");
}

#define Q36K_R8(p, i)                                                                                         \
  "=r"(p[i]), "=r"(p[i + 1]), "=r"(p[i + 2]), "=r"(p[i + 3]), "=r"(p[i + 4]), "=r"(p[i + 5]), "=r"(p[i + 6]), \
      "=r"(p[i + 7])
#define Q36K_W8(p, i) \
  "r"(p[i]), "r"(p[i + 1]), "r"(p[i + 2]), "r"(p[i + 3]), "r"(p[i + 4]), "r"(p[i + 5]), "r"(p[i + 6]), "r"(p[i + 7])
#define Q36K_F8(p, i)                                                                                         \
  "=f"(p[i]), "=f"(p[i + 1]), "=f"(p[i + 2]), "=f"(p[i + 3]), "=f"(p[i + 4]), "=f"(p[i + 5]), "=f"(p[i + 6]), \
      "=f"(p[i + 7])

// 64 consecutive TMEM columns of this warp's 32 lanes (one lane per thread) and their maximum.
__device__ __forceinline__ void tmem_ld64_max(uint32_t taddr, float (&v)[64], float& mx) {
  asm volatile(
      "tcgen05.ld.red.sync.aligned.32x32b.x64.max.f32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, [%65];\n"
      "tcgen05.wait::ld.sync.aligned;"
      : Q36K_F8(v, 0), Q36K_F8(v, 8), Q36K_F8(v, 16), Q36K_F8(v, 24), Q36K_F8(v, 32), Q36K_F8(v, 40), Q36K_F8(v, 48),
        Q36K_F8(v, 56), "=f"(mx)
      : "r"(taddr)
      : "memory");
}
__device__ __forceinline__ void tmem_ld64(uint32_t taddr, uint32_t (&v)[64]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x64.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
      "tcgen05.wait::ld.sync.aligned;"
      : Q36K_R8(v, 0), Q36K_R8(v, 8), Q36K_R8(v, 16), Q36K_R8(v, 24), Q36K_R8(v, 32), Q36K_R8(v, 40), Q36K_R8(v, 48),
        Q36K_R8(v, 56)
      : "r"(taddr)
      : "memory");
}
__device__ __forceinline__ void tmem_st64(uint32_t taddr, const uint32_t (&v)[64]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x64.b32 [%0], "
      "{%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, "
      "%17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, "
      "%33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, "
      "%49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};" ::"r"(taddr),
      Q36K_W8(v, 0), Q36K_W8(v, 8), Q36K_W8(v, 16), Q36K_W8(v, 24), Q36K_W8(v, 32), Q36K_W8(v, 40), Q36K_W8(v, 48),
      Q36K_W8(v, 56)
      : "memory");
}
__device__ __forceinline__ void tmem_st32(uint32_t taddr, const uint32_t (&v)[32]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
      "{%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, "
      "%17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};" ::"r"(taddr),
      Q36K_W8(v, 0), Q36K_W8(v, 8), Q36K_W8(v, 16), Q36K_W8(v, 24)
      : "memory");
}
__device__ __forceinline__ void tmem_st16(uint32_t taddr, const uint32_t (&v)[16]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
      "{%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};" ::"r"(taddr),
      Q36K_W8(v, 0), Q36K_W8(v, 8)
      : "memory");
}
__device__ __forceinline__ void tmem_wait_st() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void tmem_st8(uint32_t taddr, uint32_t v) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %1, %1, %1, %1, %1, %1, %1};" ::"r"(taddr), "r"(v)
               : "memory");
}
__device__ __forceinline__ void tmem_st1(uint32_t taddr, uint32_t v) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" ::"r"(taddr), "r"(v) : "memory");
}
// 16x256b.x8: thread t gets lane base + t/4 (the hi copy) and lane base + 8 + t/4 (the lo copy) at columns
// 8k + 2(t%4) + {0, 1}, k < 8; returns hi + lo * lo_w in column order (lo_w: 1/16 for the hi/lo P split; 1 for the
// V4 rows holding disjoint token halves).
__device__ __forceinline__ void tmem_ld_hilo(uint32_t taddr, float (&o)[16], float lo_w) {
  uint32_t r[32];
  asm volatile(
      "tcgen05.ld.sync.aligned.16x256b.x8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
      "tcgen05.wait::ld.sync.aligned;"
      : Q36K_R8(r, 0), Q36K_R8(r, 8), Q36K_R8(r, 16), Q36K_R8(r, 24)
      : "r"(taddr)
      : "memory");
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    o[2 * k] = fmaf(__uint_as_float(r[4 * k + 2]), lo_w, __uint_as_float(r[4 * k]));
    o[2 * k + 1] = fmaf(__uint_as_float(r[4 * k + 3]), lo_w, __uint_as_float(r[4 * k + 1]));
  }
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// hi = e4m3(f16(x)), lo = e4m3((f16(x) - hi) * 16) for 4 values (a in the low byte); own/send = hi/lo on hi lanes.
__device__ __forceinline__ void pack_own_send(float a, float b, float c, float d, uint32_t sel_hi, uint32_t& own,
                                              uint32_t& send) {
  asm("{\n.reg .b32 xab, xcd, hab, hcd, k16, hiw, low;\n.reg .b16 eab, ecd, lab, lcd;\n.reg .pred p;\n"
      "mov.b32 k16, 0x4C004C00;\n"
      "cvt.rn.f16x2.f32 xab, %3, %2;\n"
      "cvt.rn.f16x2.f32 xcd, %5, %4;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 eab, xab;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 ecd, xcd;\n"
      "mov.b32 hiw, {eab, ecd};\n"
      "cvt.rn.f16x2.e4m3x2 hab, eab;\n"
      "cvt.rn.f16x2.e4m3x2 hcd, ecd;\n"
      "sub.rn.f16x2 xab, xab, hab;\n"
      "sub.rn.f16x2 xcd, xcd, hcd;\n"
      "mul.rn.f16x2 xab, xab, k16;\n"
      "mul.rn.f16x2 xcd, xcd, k16;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 lab, xab;\n"
      "cvt.rn.satfinite.e4m3x2.f16x2 lcd, xcd;\n"
      "mov.b32 low, {lab, lcd};\n"
      "setp.ne.u32 p, %6, 0;\n"
      "selp.b32 %0, hiw, low, p;\n"
      "selp.b32 %1, low, hiw, p;\n}"
      : "=r"(own), "=r"(send)
      : "f"(a), "f"(b), "f"(c), "f"(d), "r"(sel_hi));
}
// 16 bytes of shared memory as a float4 (ld.shared: a generic load of the scales cost ~400 cycles per page).
__device__ __forceinline__ float4 lds_f4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
  return v;
}
// V4: the block exponent of a block whose largest V scale is m >= 0: the smallest E with m <= 2^E, clamped to
// [-126, 126] (E = 0 for m = 0).
__device__ __forceinline__ int ue8m0_ceil_exp(float m) {
  const uint32_t b = __float_as_uint(m);
  const int e = static_cast<int>(b >> 23) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
  return m > 0.f ? min(max(e, -126), 126) : 0;
}

// ---- Die-aware decode kernel ----------------------------------------------------------------------------------------

struct Params {
  __nv_bfloat16* out;
  const uint8_t* q;
  const int32_t* page_table;
  int64_t pt_stride;
  const int32_t* kv_lens;
  const int32_t* cu_q;
  const uint8_t* sm_die;
  float* part;
  uint32_t* ctr;  // counters, see kCtrList
  // NULL, or per CTA [kTraceSlots] (globaltimer ns): 0 smid | die << 32, 1 start, 2 plan done, 3 producer done,
  // 4 end, 5 pages | segments << 32, 6 first K stage full, 7 merges, 8 softmax stream work done, 9 merge wait ns,
  // 10 merge ns, 11 first chunk claimed, 12 / 13 merge: first / last piece landed (ns, summed), 14 merged pieces,
  // 15 PDL wait done, 16 / 17 / 18 softmax warp 0: busy cycles / waiting cycles / pages, 19 clock64 cycles start to
  // end, 20-23 MMA warp waits (cycles): K stages full, S free, V stages full, P full, 24 / 25 MMA warp cycles issuing
  // QK / PV (16-25: clock64, builds with -DQ36K_DL_TRACE_SOFTMAX=1)
  uint64_t* trace;
  float scale_log2;  // softmax scale * log2(e)
  int num_seqs;
  int chunks_per_sm;
  int steal;
  int die_split;  // 0: striped placement (page p on die p % 2); > 0: per sequence, pages >= die_split on die 1
  // RubiKV (kRk): compressed pool [P][2][Q36K_ATTN_RK_SLAB_BYTES] (page_table: its page ids), slots[b] (sinks of
  // sequence b), win_pt: window page of block k of sequence b at win_pt[b * pt_stride + k]. FP4-V (kV4): v4, the side
  // pool (Q36K_ATTN_V4PT_*, same page ids as the FP8 pool), in rk_pages' place: one more field made the RubiKV forms'
  // code ~0.8% slower per launch (bench_attn_dl_rk.py; C384 push runs/MainRebase), which a union does not.
  union {
    const uint8_t* rk_pages;
    const uint8_t* v4;
  };
  const int32_t* slots;
  const int32_t* win_pt;
};

__device__ __forceinline__ uint64_t globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
// Debug watchdog (build with -DQ36K_DL_WATCHDOG=1): every pipeline mbarrier wait of the kernel gives up after 3 s,
// prints its role tag, barrier, parity and two state values (lane 0 of the warp), lets the other stuck warps report
// for 2 s more and traps. Off (default), DL_WAIT is q36k::mbar_wait and the kernels compile as without it.
#if Q36K_DL_WATCHDOG
__device__ __noinline__ void dl_wd_fire(uint32_t bar, uint32_t par, int tag, int a, int b) {
  if ((threadIdx.x & 31) == 0)
    printf("DLWD cta %d warp %d tag %d bar %u par %u a %d b %d\n", static_cast<int>(blockIdx.x),
           static_cast<int>(threadIdx.x >> 5), tag, bar, par, a, b);
  const uint64_t t0 = globaltimer();
  while (globaltimer() - t0 < 2000000000ull) {
  }
  __trap();
}
__device__ __noinline__ void dl_wd_wait(uint32_t bar, uint32_t par, int tag, int a, int b) {
  uint64_t t0 = 0;
  for (uint32_t n = 0;; ++n) {
    uint32_t ok;
    asm volatile(
        "{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
        : "=r"(ok)
        : "r"(bar), "r"(par)
        : "memory");
    if (ok) return;
    if ((n & 255) == 0) {
      const uint64_t t = globaltimer();
      if (t0 == 0)
        t0 = t;
      else if (t - t0 > 3000000000ull)
        dl_wd_fire(bar, par, tag, a, b);
    }
  }
}
#define DL_WAIT(bar_, par_, tag_, a_, b_) dl_wd_wait((bar_), (par_), (tag_), (a_), (b_))
#else
#define DL_WAIT(bar_, par_, tag_, a_, b_) q36k::mbar_wait((bar_), (par_))
#endif

// ---- RubiKV work items (kRk) ----------------------------------------------------------------------------------------
// A stream (sequence b, kv head h) whose first row this step is p0 = kv_len - q_len reads keys [0, 16) from the sinks,
// [16, ws) from compressed units and [ws, kv_len) from the FP8 window pages, ws = ws(p0) (q36k/attn.h). Its items, in
// the order of each die's list: S (the 16 sinks, if ws > 0; on die 1), then per block k of the die (block parity = die,
// as the compressed and window pages are placed): C (k < ws / 128: the compressed page, keys [128 k, +128), keys < 16
// masked on block 0), or, for k = ws / 128 when ws % 128 = 64, C-half (its unit 0, keys [128 k, +64)) then W (the
// window page, keys >= ws), else W (the window page of block k). Without a die table one list holds every block.
constexpr int kItemW = 0, kItemC = 1, kItemCHalf = 2, kItemS = 3;
constexpr int kRkWindowUnits = 16;  // FP8 window: the newest 16 units of 64 keys before the first row's unit
struct RkItem {
  int kind, k;     // kind, block (S: 0)
  int kmin, kmax;  // keys of the item that hold valid data (before the rows' causal limits)
};
__device__ __forceinline__ int rk_ws(int p0) {
  return 64 * max(0, (p0 + 1) / 64 - kRkWindowUnits);
}
// Items of a stream in die d's list (d < 0: the single list).
__device__ __forceinline__ int rk_items(int kv, int ql, int d) {
  if (kv <= 0 || ql <= 0) return 0;
  const int ws = rk_ws(kv - ql), nb = (kv + kPageSize - 1) / kPageSize, kc = ws / kPageSize;
  int n = d < 0 ? nb : d == 0 ? (nb + 1) >> 1 : nb >> 1;
  if ((ws & (kPageSize - 1)) && (d < 0 || (kc & 1) == d)) ++n;  // block kc: C-half + W
  if (ws > 0 && d != 0) ++n;                                     // S
  return n;
}
// Item j of a stream in die d's list: the per-stream terms once per segment (rk_seg), then per item a few compares
// (rk_sitem), without integer divisions per item in the MMA warp, the softmax threads and the producer (RubiKV attn_dl
// at C1024: the per-item form was ~84 M of the launch's 626 M warp instructions, ncu m1b).
struct RkSeg {
  int ws, kc, step, first;
  int ih;  // die-local index of the C-half item among the non-sink items (INT_MAX: none in this list)
  int s;   // 1: the sinks item is item 0 of the list
};
__device__ __forceinline__ RkSeg rk_seg(int kv, int ql, int d) {
  RkSeg r;
  r.ws = rk_ws(kv - ql);
  r.kc = r.ws / kPageSize;
  r.step = d < 0 ? 1 : 2;
  r.first = d < 0 ? 0 : d;
  r.s = r.ws > 0 && d != 0 ? 1 : 0;
  r.ih = (r.ws & (kPageSize - 1)) != 0 && (d < 0 || (r.kc & 1) == d) ? (r.kc - r.first) / r.step : INT_MAX;
  return r;
}
__device__ __forceinline__ RkItem rk_sitem(const RkSeg& r, int j) {
  if (j < r.s) return {kItemS, 0, 0, Q36K_ATTN_RK_SINKS - 1};
  const int jj = j - r.s;
  const int k = r.first + r.step * (jj > r.ih ? jj - 1 : jj);
  const int kind = jj == r.ih ? kItemCHalf : k < r.kc ? kItemC : kItemW;
  const int lo = kind == kItemW ? max(k * kPageSize, r.ws) : max(k * kPageSize, Q36K_ATTN_RK_SINKS);
  return {kind, k, lo, k * kPageSize + (kind == kItemCHalf ? kPageSize / 2 : kPageSize) - 1};
}

// Smallest b in [0, n) with incl[b] > x (incl non-decreasing, incl[n-1] > x).
__device__ __forceinline__ int find_seq(const int* incl, int n, int x) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (incl[mid] > x)
      hi = mid;
    else
      lo = mid + 1;
  }
  return lo;
}

// Stream (b, h) in die d's page space: start s0 and n pages; its pieces = chunks of die d it falls into; the partial
// slot of chunk k's piece of the stream.
// The page space counts kSegPages virtual pages before every stream (see the plan): a stream occupies
// [s0 - kSegPages, s0 + n), its pages at [s0, s0 + n).
__device__ __forceinline__ void dl_stream_in_die(const uint8_t* sm, int b, int h, int d, int& s0, int& n) {
  const int* const incl = reinterpret_cast<const int*>(sm + kSmIncl) + d * Q36K_ATTN_MAX_SEQS;
  const int excl = b > 0 ? incl[b - 1] : 0;
  const int half = (incl[b] - excl) >> 1;
  n = half > 0 ? half - kSegPages : 0;
  s0 = excl + h * half + kSegPages;
}
__device__ __forceinline__ int dl_pieces_in_die(const uint8_t* sm, int s0, int n, int d) {
  const int c = reinterpret_cast<const int*>(sm + kSmScal)[kScC + d];
  return n > 0 ? (s0 + n - 1) / c - s0 / c + 1 : 0;
}
__device__ __forceinline__ int dl_slot_of(const uint8_t* sm, int d, int k, int b, int h) {
  const int* const sc = reinterpret_cast<const int*>(sm + kSmScal);
  const uint16_t* const cnt = reinterpret_cast<const uint16_t*>(sm + kSmCnt);
  return sc[kScBase + d] + k + 2 * cnt[d * Q36K_ATTN_MAX_SEQS + b] + h;
}

struct MergeSeg {
  int b, h, q_len, row0, npieces;
  int part, nparts;  // rows [part, part + 1) x rows_per_part of the stream
  int cb;            // wide cut: columns [32 cb, +32)
};

// Merge cut per split stream (list entries = row parts x column blocks). When a launch has fewer split streams than
// CTAs, every stream's merge is cut so that the merges after the last pieces finish run on more CTAs, each with a
// fraction of the work (the result is the same per element within each kind of cut):
//   * up to 4 row ranges of at least 16 rows, full width (q_len 1-2 merges stay whole: their 8-16 rows are cheap,
//     more claims are not), merged by merge_stream;
//   * wide, from kWideMin CTAs per split stream (few decoders: every stream has tens of pieces, and a merge's cost is
//     its sequence of pieces, ~0.7 us each through the staged copies, not its bytes): kColBlocks column blocks of
//     32 x up to q_len row ranges, so that 8-48 CTAs share a stream's merge, merged by merge_stream_wide.
// qmax: largest q_len of the launch's split streams. Uniform over the grid (nsplit, qmax and the grid size are).
struct MergeCut {
  int rows, cols;
};
template <bool kFew>
__device__ __forceinline__ MergeCut dl_merge_cut(int nsplit, int qmax) {
  if (nsplit <= 0) return {1, 1};
  const int share = max(1, (static_cast<int>(gridDim.x) + nsplit / 2) / nsplit);
  if (kFew && share >= kWideMin)  // row parts of 4-32 rows (merge_stream_wide: one row per thread)
    return {max((kGroup * qmax + 31) / 32, min(kGroup * qmax / 4, share / kColBlocks)), kColBlocks};
  return {min(min(4, max(1, kGroup * qmax / 16)), share), 1};
}

// The pieces of stream (b, h) in merge order: die 0's in chunk order, then die 1's; piece k's partial slot.
struct PieceMap {
  int pkf[2], pcnt[2];
};
__device__ __forceinline__ PieceMap dl_piece_map(const uint8_t* sm, int b, int h) {
  const int* const s_sc = reinterpret_cast<const int*>(sm + kSmScal);
  PieceMap pm;
#pragma unroll
  for (int d = 0; d < 2; ++d) {
    int s0, n;
    dl_stream_in_die(sm, b, h, d, s0, n);
    pm.pcnt[d] = dl_pieces_in_die(sm, s0, n, d);
    pm.pkf[d] = n > 0 ? s0 / s_sc[kScC + d] : 0;
  }
  return pm;
}
__device__ __forceinline__ int dl_piece_slot(const uint8_t* sm, const PieceMap& pm, int b, int h, int k) {
  const int d = k < pm.pcnt[0] ? 0 : 1;
  return dl_slot_of(sm, d, pm.pkf[d] + (d ? k - pm.pcnt[0] : k), b, h);
}

// Merges all pieces of a stream (256 softmax threads; the CTA's own KV stream is done, so its stage ring is free) in
// piece order. Each piece's partial (O rows and m, l) comes into a ring slot of the stage buffer with two bulk
// copies, all slots in flight together, so a merge costs about one L2 round trip plus the transfer (per-thread loads
// cost one dependent round trip per (row group, 4 pieces), ~8 per merge under the load of the other CTAs' KV
// streams). Thread t owns columns 4 (t % 64) + [0, 4) of rows t / 64 + 4 i and folds the pieces in order with an
// online max (bitwise repeatable). Part p of P merges rows [p rp, (p + 1) rp) (rp a multiple of 4).
// mph: per ring slot mbarrier parities (kept across merges).
__device__ __forceinline__ void merge_stream(const Params& prm, uint8_t* sm, uint32_t sb, MergeSeg cur, int tid,
                                             uint32_t& mph, uint64_t* trace) {
  const uint64_t t0 = trace && tid == 0 ? globaltimer() : 0;
  const PieceMap pm = dl_piece_map(sm, cur.b, cur.h);
  const int nrow = kGroup * cur.q_len, np = cur.npieces;
  const int rp = (nrow / 4 + cur.nparts - 1) / cur.nparts * 4, r0 = cur.part * rp, r1 = min(nrow, r0 + rp);
  if (r0 >= r1) return;  // (uniform over the CTA)
  const uint32_t obytes = static_cast<uint32_t>(r1 - r0) * kHeadDim * 4;
  const int nb = min(kMergeRing, static_cast<int>(kStages * kStageBytes / obytes));  // q8: 3, q6: 4, q <= 3: 8
  auto issue = [&](int k) {  // one thread: piece k -> ring slot k % nb
    const int j = k % nb;
    const float* const src = prm.part + static_cast<int64_t>(dl_piece_slot(sm, pm, cur.b, cur.h, k)) * kSlotFloats;
    const uint32_t b = sb + kSmBar + 8 * (kBarMerge + j);
    q36k::mbar_arrive_tx(b, obytes + kMlBytes);
    q36k::bulk_load(sb + kSmStage + j * obytes, src + r0 * kHeadDim, obytes, b);
    q36k::bulk_load(sb + kSmMerge + j * kMlBytes, src + kRows * kHeadDim, kMlBytes, b);
  };
  if (tid == 0) {
    asm volatile("fence.proxy.async.global;" ::: "memory");  // partials stored by other CTAs' generic stores
    for (int k = 0; k < min(nb, np); ++k) issue(k);
  }
  constexpr int kJ = kRows / 4;  // rows per thread, at most
  const int c4 = tid & 63, rb = tid >> 6;
  float4 acc[kJ];
  float M[kJ], L[kJ];
#pragma unroll
  for (int i = 0; i < kJ; ++i) {
    acc[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    M[i] = -INFINITY;
    L[i] = 0.f;
  }
  for (int k = 0; k < np; ++k) {
    const int j = k % nb;
    DL_WAIT(sb + kSmBar + 8 * (kBarMerge + j), (mph >> j) & 1u, 70, k, j);
    mph ^= 1u << j;
    if (trace && tid == 0 && k == 0) trace[12] += globaltimer() - t0;
    if (trace && tid == 0 && k == np - 1) {
      trace[13] += globaltimer() - t0;
      trace[14] += np;
    }
    const float4* const so = reinterpret_cast<const float4*>(sm + kSmStage + j * obytes);
    const float* const sml = reinterpret_cast<const float*>(sm + kSmMerge + j * kMlBytes);
#pragma unroll
    for (int i = 0; i < kJ; ++i) {
      const int r = r0 + rb + 4 * i;
      if (r < r1) {
        const float m = sml[r];
        if (m != -INFINITY) {  // a piece whose keys are all past this row's causal limit adds nothing
          const float mn = fmaxf(M[i], m), a = ex2(M[i] - mn), w = ex2(m - mn);
          const float4 v = so[(r - r0) * (kHeadDim / 4) + c4];
          acc[i].x = fmaf(w, v.x, acc[i].x * a);
          acc[i].y = fmaf(w, v.y, acc[i].y * a);
          acc[i].z = fmaf(w, v.z, acc[i].z * a);
          acc[i].w = fmaf(w, v.w, acc[i].w * a);
          L[i] = fmaf(w, sml[kRows + r], L[i] * a);
          M[i] = mn;
        }
      }
    }
    if (k + nb < np) {
      q36k::bar_sync(5, kSmThreads);  // slot j read by every thread
      if (tid == 0) issue(k + nb);
    }
  }
#pragma unroll
  for (int i = 0; i < kJ; ++i) {
    const int r = r0 + rb + 4 * i;
    if (r < r1) {
      const float inv = L[i] > 0.f ? 1.f / L[i] : 0.f;
      __nv_bfloat162 v[2];
      v[0] = __floats2bfloat162_rn(acc[i].x * inv, acc[i].y * inv);
      v[1] = __floats2bfloat162_rn(acc[i].z * inv, acc[i].w * inv);
      __nv_bfloat16* const dst =
          prm.out +
          (static_cast<int64_t>(cur.row0 + r / kGroup) * kNumQHeads + cur.h * kGroup + r % kGroup) * kHeadDim + 4 * c4;
      *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(v);
    }
  }
  q36k::bar_sync(5, kSmThreads);  // ring free for the next merge
}

// Online-max fold of (m, l, o) into (M, L, acc); m = -inf adds nothing (a piece whose keys are all past the row's
// causal limit).
__device__ __forceinline__ void merge_fold(float& M, float& L, float4& acc, float m, float l, const float4& v) {
  if (m != -INFINITY) {
    const float mn = fmaxf(M, m), a = ex2(M - mn), w = ex2(m - mn);
    acc.x = fmaf(w, v.x, acc.x * a);
    acc.y = fmaf(w, v.y, acc.y * a);
    acc.z = fmaf(w, v.z, acc.z * a);
    acc.w = fmaf(w, v.w, acc.w * a);
    L = fmaf(w, l, L * a);
    M = mn;
  }
}

// Wide merge entry (few split streams): rows [r0, r1) x columns [32 cb, +32) of a stream (r1 - r0 <= 32, the cut),
// every piece read by per-thread L2 loads (the entry's part of a piece is 0.5-4 KB: staged copies cost ~0.7 us per
// piece, in sequence). The 256 threads form G groups of gsz = 256 / G threads, G = min(kWideGroups,
// 256 / (8 (r1 - r0))); group g folds pieces [g np / G, (g + 1) np / G) in order with kWideUnroll pieces' loads in
// flight, thread (g, t) owning columns 32 cb + 4 (t % 8) + [0, 4) of row r0 + t / 8; group 0 then folds the other
// groups' (m, l, O) in group order through shared memory (the free stage ring). Deterministic for given lengths and SM
// count; the fold order differs from merge_stream's, so the rows may differ from a full-width merge by rounding.
// kLean (RubiKV MX): piece k's slot is base_d + k (dl_slot_of's terms hoisted out of the piece loop: two shared loads
// per entry instead of per piece) and kWideUnrollLean pieces' loads are in flight per batch; the same slots, loads and
// fold order. At 1 to 8 decoders a group folds 1-2 pieces, and the 16-piece unrolled batch with per-piece slot math
// cost ~3 us cold per merge (bn3b stamps).
constexpr int kWideGroups = 8, kWideUnroll = 16, kWideUnrollLean = 4;
template <bool kLean>
__device__ __noinline__ void merge_stream_wide(const Params& prm, uint8_t* sm, MergeSeg cur, int tid,
                                                  uint64_t* trace) {
  const PieceMap pm = dl_piece_map(sm, cur.b, cur.h);
  const int nrow = kGroup * cur.q_len, np = cur.npieces;
  const int rp = (nrow / 4 + cur.nparts - 1) / cur.nparts * 4, r0 = cur.part * rp, r1 = min(nrow, r0 + rp);
  if (r0 >= r1) return;  // (uniform over the CTA)
  const int nr = r1 - r0, G = max(1, min(kWideGroups, kSmThreads / (8 * nr))), gsz = kSmThreads / G;
  const int g = tid / gsz, gt = tid % gsz, c4 = gt & 7, rstep = gsz / 8;
  const int k0 = g * np / G, k1 = (g + 1) * np / G;
  constexpr int kJ = 1;  // rows per thread (r1 - r0 <= 32)
  float4 acc[kJ];
  float M[kJ], L[kJ];
#pragma unroll
  for (int i = 0; i < kJ; ++i) {
    acc[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    M[i] = -INFINITY;
    L[i] = 0.f;
  }
  const int col = cur.cb * 32 + 4 * c4;
  int sb0 = 0, sb1 = 0;  // kLean: slot of piece k = (k < pm.pcnt[0] ? sb0 : sb1) + k (= dl_piece_slot)
  if constexpr (kLean) {
    const int* const sc = reinterpret_cast<const int*>(sm + kSmScal);
    const uint16_t* const cnt = reinterpret_cast<const uint16_t*>(sm + kSmCnt);
    sb0 = sc[kScBase] + pm.pkf[0] + 2 * cnt[cur.b] + cur.h;
    sb1 = sc[kScBase + 1] + pm.pkf[1] + 2 * cnt[Q36K_ATTN_MAX_SEQS + cur.b] + cur.h - pm.pcnt[0];
  }
  constexpr int kU = kLean ? kWideUnrollLean : kWideUnroll;
  for (int kb = k0; kb < k1; kb += kU) {
    float4 v[kU][kJ];
    float m[kU][kJ], l[kU][kJ];
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      const int k = kb + u;
      const int slot = !(k < k1) ? 0
                       : kLean   ? (k < pm.pcnt[0] ? sb0 : sb1) + k
                                 : dl_piece_slot(sm, pm, cur.b, cur.h, k);
      const float* const src = prm.part + static_cast<int64_t>(slot) * kSlotFloats;
#pragma unroll
      for (int i = 0; i < kJ; ++i) {
        const int r = r0 + gt / 8 + rstep * i;
        m[u][i] = -INFINITY;
        if (k < k1 && r < r1) {
          v[u][i] = __ldcg(reinterpret_cast<const float4*>(src + r * kHeadDim + col));
          m[u][i] = __ldcg(src + kRows * kHeadDim + r);
          l[u][i] = __ldcg(src + kRows * kHeadDim + kRows + r);
        }
      }
    }
#pragma unroll
    for (int u = 0; u < kU; ++u)
#pragma unroll
      for (int i = 0; i < kJ; ++i) merge_fold(M[i], L[i], acc[i], m[u][i], l[u][i], v[u][i]);
  }
  if (trace && tid == 0) trace[14] += np;
  // groups 1.. -> smem [g][row][32 + 2] (O columns, m, l); group 0 folds them in order and writes the rows
  float* const red = reinterpret_cast<float*>(sm + kSmStage);
  constexpr int kRedRow = 36;  // 32 O columns, m, l (+2: float4-aligned rows)
  if (g > 0) {
#pragma unroll
    for (int i = 0; i < kJ; ++i) {
      const int rr = gt / 8 + rstep * i;
      if (r0 + rr < r1) {
        float* const e = red + (g * nr + rr) * kRedRow;
        *reinterpret_cast<float4*>(e + 4 * c4) = acc[i];
        if (c4 == 0) {
          e[32] = M[i];
          e[33] = L[i];
        }
      }
    }
  }
  q36k::bar_sync(5, kSmThreads);
  if (g == 0) {
#pragma unroll
    for (int i = 0; i < kJ; ++i) {
      const int rr = gt / 8 + rstep * i, r = r0 + rr;
      if (r < r1) {
        for (int gg = 1; gg < G; ++gg) {
          const float* const e = red + (gg * nr + rr) * kRedRow;
          merge_fold(M[i], L[i], acc[i], e[32], e[33], *reinterpret_cast<const float4*>(e + 4 * c4));
        }
        const float inv = L[i] > 0.f ? 1.f / L[i] : 0.f;
        __nv_bfloat162 o[2];
        o[0] = __floats2bfloat162_rn(acc[i].x * inv, acc[i].y * inv);
        o[1] = __floats2bfloat162_rn(acc[i].z * inv, acc[i].w * inv);
        __nv_bfloat16* const dst =
            prm.out +
            (static_cast<int64_t>(cur.row0 + r / kGroup) * kNumQHeads + cur.h * kGroup + r % kGroup) * kHeadDim + col;
        *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(o);
      }
    }
  }
  q36k::bar_sync(5, kSmThreads);  // smem free for the next merge
}

// kFew: the few-decoder instantiation (wide merge cuts); the host launches it when the batch has few enough
// sequences for a wide cut to occur (`few` of dl.rs DecodeDlTactic). The other one compiles without merge_stream_wide:
// its registers made the many-decoder kernel spill (stack 216 B) and cost up to 11 % per launch (B 128 x 8K, q 6).
// kRk: RubiKV items (attn::decode_dl_rk): kv_map is the window page pool (today's FP8 page format), sink_map the
// sinks; in the FP8 kernel sink_map is unused.
// kV4: V from the FP4-V side pool (prm.v4) through block-scaled PV MMAs and the scale warp (see the header); FP8 K,
// many-decoder merges, sm_107a only.
template <bool kFew, bool kRk, bool kV4>
__global__ void __launch_bounds__(kV4 ? kThreadsV4 : kThreads, 1)
    attn_dl_kernel(const __grid_constant__ CUtensorMap kv_map, const __grid_constant__ CUtensorMap sink_map,
                   const __grid_constant__ CUtensorMap cmp_map, const Params prm) {
  static_assert(!(kV4 && (kFew || kRk)), "FP4-V: FP8 K pages, many-decoder merges");
  constexpr int kNThreads = kV4 ? kThreadsV4 : kThreads;
  if constexpr (kV4 && kMmaK != 64) {  // the packed e2m1 K = 64 MMA is sm_107a's
    asm volatile("trap;");
    return;
  }
  extern __shared__ uint8_t smem_raw[];
  // FP8 / FP4-V: 1024-byte aligned by an offset from the __shared__ array (not integer arithmetic on the generic
  // address), so that the compiler keeps the shared state space: lds / sts instead of generic loads for the row-max
  // exchange, row sums, segment ring and scalars. RubiKV keeps the generic form: with the offset form its launches
  // took ~2% longer (bench_attn_dl_rk.py c256 / c320, VR200; C384 push runs/MainRebase).
  uint8_t* const sm =
      kRk ? reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~static_cast<uintptr_t>(1023))
          : smem_raw + ((1024u - (q36k::smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = q36k::smem_u32(sm);
  int* const s_incl = reinterpret_cast<int*>(sm + kSmIncl);
  int* const s_kv = reinterpret_cast<int*>(sm + kSmKv);
  int* const s_qi = reinterpret_cast<int*>(sm + kSmQi);
  int* const s_sc = reinterpret_cast<int*>(sm + kSmScal);
  uint8_t* const s_die = sm + kSmDie;
  Seg* const s_seg = reinterpret_cast<Seg*>(sm + kSmSeg);
  auto bar = [&](int i) { return sb + kSmBar + 8 * i; };
  const int tid = threadIdx.x, warp = q36k::warp_idx_sync(), lane = tid & 31;  // warp-uniform role index
  const uint64_t t_start = prm.trace ? globaltimer() : 0;
  const long long c_start = prm.trace ? clock64() : 0;

  // ---- prologue before the PDL wait: barriers, TMEM, the die table (constant)
  if (warp == kProdWarp && lane == 0) {
    for (int s = 0; s < (kRk ? kStagesRk : kV4 ? kV4K + kV4V : kStages); ++s) {
      q36k::mbar_init(bar(kBarFull + s), 1);
      q36k::mbar_init(bar(kBarEmpty + s), 1);
    }
    q36k::mbar_init(bar(kBarSFull), 1);
    q36k::mbar_init(bar(kBarSFree), kSmWarps);
    for (int b = 0; b < 2; ++b) q36k::mbar_init(bar(kBarPFull + b), kSmWarps);
    q36k::mbar_init(bar(kBarODone), 1);
    q36k::mbar_init(bar(kBarOFinal), 1);
    q36k::mbar_init(bar(kBarQFull), kSmWarps);
    for (int s = 0; s < kSegRing; ++s) {
      q36k::mbar_init(bar(kBarSegFull + s), 1);
      q36k::mbar_init(bar(kBarSegEmpty + s), 1 + kSmWarps + (kV4 ? 1 : 0));
    }
    for (int j = 0; j < kMergeRing; ++j) q36k::mbar_init(bar(kBarMerge + j), 1);
    if constexpr (kV4)
      for (int j = 0; j < kV4Sc; ++j) {
        q36k::mbar_init(bar(kBarScale + j), 1);
        q36k::mbar_init(bar(kBarScaleRdy + j), 32);
        q36k::mbar_init(bar(kBarScaleFree + j), kSmWarps);
      }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(&kv_map) : "memory");
    if constexpr (kRk) {
      asm volatile("prefetch.tensormap [%0];" ::"l"(&sink_map) : "memory");
      asm volatile("prefetch.tensormap [%0];" ::"l"(&cmp_map) : "memory");
    }
  }
  if (warp == kMmaWarp) {
    if constexpr (kRk)
      asm volatile("tcgen05.alloc.exclusive.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(
                       sb + kSmScal + 4 * kScTmem),
                   "r"(kTmemColsRk)
                   : "memory");
    else
      asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(sb + kSmScal + 4 * kScTmem),
                   "r"(kTmemCols)
                   : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (tid < Q36K_DIE_MAX_SMS) s_die[tid] = prm.sm_die ? prm.sm_die[tid] : 0;
  const int my_die = q36k::die_of_sm(prm.sm_die);
  // The plan's step metadata (cu_seqlens, kv_lens, each sequence's first page) is read before the wait: PDL contract
  // a (csrc/common/pdl.cuh), the engine uploads it before the step (one H2D copy per step; runs/attn-dl-tune adds
  // this kernel as a rider to check_riders.py on the decode graphs). L2 loads: the metadata arenas alternate, so an
  // L1 line of the same address may be two steps old.
  const int B = prm.num_seqs;
  constexpr int kPer = (Q36K_ATTN_MAX_SEQS + kNThreads - 1) / kNThreads;
  int m_r0[kPer], m_r1[kPer], m_kv[kPer], m_pt[kPer];
#pragma unroll
  for (int e = 0; e < kPer; ++e) {
    const int b = tid * kPer + e;
    m_r0[e] = m_r1[e] = m_kv[e] = m_pt[e] = 0;
    if (b < B) {
      m_r0[e] = __ldcg(prm.cu_q + b);
      m_r1[e] = __ldcg(prm.cu_q + b + 1);
      m_kv[e] = __ldcg(prm.kv_lens + b);
      if (prm.die_split > 0) m_pt[e] = __ldcg(prm.page_table + static_cast<int64_t>(b) * prm.pt_stride);
    }
  }
  // RubiKV MX (kPre): the plan below, the first chunk claim and the leading compressed / sink stages of that chunk run
  // before the PDL wait, each role waits itself (the role dispatch, the producer's wait_once). Before its wait the
  // launch reads only step metadata (L2 loads) and compressed pages / sinks that earlier steps wrote (TMA), contract
  // (a) of common/pdl.cuh. Its writes before the wait are the chunk claim's atomicAdd on the attention workspace's DL
  // counters and, in trace builds, this CTA's trace slots: pdl.cuh's named exception "DL chunk claim", which needs
  // that no attn_dl launch on the same workspace is an immediate predecessor (its claims and its last CTA's counter
  // reset could still be in flight; attn::decode_dl_rk # Safety). At few decoders the plan (~1.5 us) and the first
  // stages' HBM latency (~2 us) sat between the wait and the first item (bench_lowb.py traces of the head, RKDEC-LOWB).
  constexpr bool kPre = kRk;
  uint64_t t_wait = 0;
  if constexpr (!kPre) {
    q36k::pdl_wait();
    t_wait = prm.trace ? globaltimer() : 0;
    q36k::pdl_trigger();
  }

  // ---- plan: per sequence pages, die and the per-die inclusive page sums (all threads)
  {
    // Per sequence: pages in die 0 / die 1 (x 2 kv heads) and whether it has any there; block scans of both.
    int a[4][kPer];
    int t[4] = {0, 0, 0, 0};
#pragma unroll
    for (int e = 0; e < kPer; ++e) {
      const int b = tid * kPer + e;
      int c[4] = {0, 0, 0, 0};
      if (b < B) {
        const int r0 = m_r0[e], ql = m_r1[e] - r0, kv = m_kv[e];
        const int np = (ql > 0 && kv > 0) ? (kv + kPageSize - 1) / kPageSize : 0;
        if constexpr (kRk) {
          // Items of each die (two kv heads); striped placement only.
          c[0] = 2 * rk_items(kv, ql, prm.sm_die ? 0 : -1);
          c[1] = prm.sm_die ? 2 * rk_items(kv, ql, 1) : 0;
        } else {
          // Pages of each die (two kv heads per page): striped, page p on die p % 2; per sequence, all pages on the
          // die of the first one; one die without a die table.
          const bool one = prm.die_split > 0 && np > 0;
          const int d1 = one && m_pt[e] >= prm.die_split;
          c[0] = !prm.sm_die ? 2 * np : one ? (d1 ? 0 : 2 * np) : 2 * ((np + 1) >> 1);
          c[1] = !prm.sm_die ? 0 : one ? (d1 ? 2 * np : 0) : 2 * (np >> 1);
        }
        c[2] = c[0] > 0;
        c[3] = c[1] > 0;
        // Each of the two streams of the sequence in a die starts with kSegPages virtual pages: chunks cut the
        // page space evenly with a stream switch (Q load, epilogue: 2-5 us, ~2-4 pages of streaming) counted as
        // pages, so CTAs whose chunks hold many short streams get fewer pages.
        c[0] += c[2] * 2 * kSegPages;
        c[1] += c[3] * 2 * kSegPages;
        s_kv[b] = kv;
        s_qi[b] = r0 | (ql << 28);
      }
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        a[v][e] = t[v];  // exclusive within the thread
        t[v] += c[v];
      }
    }
    int* const red = kV4 ? reinterpret_cast<int*>(sm + kSmV4Red) : s_sc + kScRed;  // [warps][2]
    int base[4];
#pragma unroll
    for (int v0 = 0; v0 < 4; v0 += 2) {  // block exclusive scan of the per-thread totals, two values at a time
      int x0 = t[v0], x1 = t[v0 + 1];
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y0 = __shfl_up_sync(0xffffffffu, x0, o), y1 = __shfl_up_sync(0xffffffffu, x1, o);
        if (lane >= o) {
          x0 += y0;
          x1 += y1;
        }
      }
      if (lane == 31) {
        red[2 * warp] = x0;
        red[2 * warp + 1] = x1;
      }
      __syncthreads();
      int b0 = x0 - t[v0], b1 = x1 - t[v0 + 1];
      for (int w = 0; w < warp; ++w) {
        b0 += red[2 * w];
        b1 += red[2 * w + 1];
      }
      base[v0] = b0;
      base[v0 + 1] = b1;
      __syncthreads();
    }
    uint16_t* const s_cnt = reinterpret_cast<uint16_t*>(sm + kSmCnt);
#pragma unroll
    for (int e = 0; e < kPer; ++e) {
      const int b = tid * kPer + e;
      if (b < B) {
        const int c0 = (e + 1 < kPer ? a[0][e + 1] : t[0]) - a[0][e],
                  c1 = (e + 1 < kPer ? a[1][e + 1] : t[1]) - a[1][e];
        s_incl[b] = base[0] + a[0][e] + c0;
        s_incl[Q36K_ATTN_MAX_SEQS + b] = base[1] + a[1][e] + c1;
        s_cnt[b] = static_cast<uint16_t>(base[2] + a[2][e]);
        s_cnt[Q36K_ATTN_MAX_SEQS + b] = static_cast<uint16_t>(base[3] + a[3][e]);
      }
    }
    if (tid == kNThreads - 1) {  // streams per die = 2 x sequences with pages there
      red[0] = base[2] + t[2];
      red[1] = base[3] + t[3];
    }
    __syncthreads();
    // SMs per die (all threads: one table entry each)
    uint32_t nsm;
    asm("mov.u32 %0, %%nsmid;" : "=r"(nsm));
    const bool on = prm.sm_die && tid < static_cast<int>(min(nsm, static_cast<uint32_t>(Q36K_DIE_MAX_SMS)));
    const int n_d1 = __syncthreads_count(on && s_die[tid] == 1);
    const int n_d0 = __syncthreads_count(on && s_die[tid] == 0);
    if (tid == 0) {
      int n[2] = {n_d0, n_d1};
      if (!prm.sm_die) n[0] = gridDim.x;
      // Partial slots of die d: chunk k's piece of stream i (i-th stream of the die) is slot base_d + k + i, unique
      // because a chunk's pieces are consecutive streams; per die at most R_d + streams_d slots.
      int sbase = 0;
      for (int d = 0; d < 2; ++d) {
        const int T = B > 0 ? s_incl[d * Q36K_ATTN_MAX_SEQS + B - 1] : 0;
        const int per = max(n[d], 1) * prm.chunks_per_sm;
        const int c = max(kMinChunk, (T + per - 1) / per);
        const int R = (T + c - 1) / c;
        s_sc[kScT + d] = T;
        s_sc[kScC + d] = c;
        s_sc[kScR + d] = R;
        s_sc[kScBase + d] = sbase;
        sbase += R + 2 * red[d];
      }
      s_sc[kScNMerge] = 0;
      s_sc[kScQMax] = 0;
    }
    // TMEM base: fence around the barrier that publishes it.
    tc_fence_before();
    __syncthreads();
    tc_fence_after();
  }
  // RubiKV MX: the TMEM base broadcast from lane 0, a value ptxas knows is warp-uniform (the same value; every thread is
  // here, converged after the barrier above). With the per-thread load, the MMA warp's descriptors were not provably
  // uniform and every elect.sync tcgen05 op got the divergence-safe lowering (see next_seg in the MMA warp).
  const uint32_t tmem = kRk ? static_cast<uint32_t>(__shfl_sync(0xffffffffu, s_sc[kScTmem], 0))
                            : static_cast<uint32_t>(s_sc[kScTmem]);
  // Stream (b, h) in die d's page space: start s0 and n pages; pieces = chunks of die d it falls into.
  auto stream_in_die = [&](int b, int h, int d, int& s0, int& n) { dl_stream_in_die(sm, b, h, d, s0, n); };
  auto pieces_in_die = [&](int s0, int n, int d) { return dl_pieces_in_die(sm, s0, n, d); };
  auto slot_of = [&](int d, int k, int b, int h) { return dl_slot_of(sm, d, k, b, h); };
  uint64_t* const trace = prm.trace ? prm.trace + kTraceSlots * blockIdx.x : nullptr;
  if (trace && tid == 0) {
    trace[0] = q36k::sm_id() | (static_cast<uint64_t>(my_die) << 32);
    trace[1] = t_start;
    trace[2] = globaltimer();
    trace[7] = 0;
    trace[15] = t_wait;
    trace[9] = 0;
    trace[10] = 0;
    trace[12] = 0;
    trace[13] = 0;
    trace[14] = 0;
  }

  // Role dispatch.
  if (warp == kProdWarp) {
    // ---- Producer warp ----------------------------------------------------------------------------------------------
    const uint64_t pol = q36k::evict_first_policy();
    bool own_done = false;
    auto fetch = [&]() -> int {  // (die << 24) | chunk, or -1; lane 0 result broadcast
      int r = -1;
      if (lane == 0) {
        if (!own_done) {
          const int k = static_cast<int>(atomicAdd(prm.ctr + my_die, 1u));
          if (k < s_sc[kScR + my_die])
            r = (my_die << 24) | k;
          else
            own_done = true;
        }
        if (r < 0 && own_done && prm.steal) {
          const int o = 1 - my_die;
          const int k = static_cast<int>(atomicAdd(prm.ctr + o, 1u));
          if (k < s_sc[kScR + o]) r = (o << 24) | k;
        }
      }
      return __shfl_sync(0xffffffffu, r, 0);
    };
    int seg_n = 0;  // segments pushed
    auto push = [&](const Seg& s) {
      const int i = seg_n % kSegRing;
      DL_WAIT(bar(kBarSegEmpty + i), ((seg_n / kSegRing) & 1) ^ 1, 10, seg_n, 0);
      if (lane == 0) {
        s_seg[i] = s;
        q36k::mbar_arrive(bar(kBarSegFull + i));
      }
      __syncwarp();
      ++seg_n;
    };
    int slot = 0, phase = 0;  // ring position of the next K/V half
    auto issue = [&](int h, int page, int c2) {
      DL_WAIT(bar(kBarEmpty + slot), phase ^ 1, 11, slot, phase);
      if (lane == 0) {
        q36k::mbar_arrive_tx(bar(kBarFull + slot), kStageBytes);
        tma_load_5d(sb + kSmStage + slot * kStageBytes, &kv_map, 0, 0, c2, h, page, bar(kBarFull + slot), pol);
      }
      __syncwarp();
      if (++slot == kStages) {
        slot = 0;
        phase ^= 1;
      }
    };
    // FP4-V: page gg's scales (scale ring: the scale warp prepares them for the softmax ahead of S) and K (K ring);
    // its V^T (V ring) is issued kV4VLag pages later, see the ring layout.
    auto issue_k4 = [&](int h, int page, int gg) {
      const int ss = gg % kV4Sc;
      q36k::mbar_wait(bar(kBarScaleFree + ss), ((gg / kV4Sc) & 1) ^ 1);
      if (lane == 0) {
        const uint8_t* const blk = prm.v4 + static_cast<int64_t>(page) * Q36K_ATTN_V4PT_PAGE_BYTES + h * kV4HeadBytes;
        q36k::mbar_arrive_tx(bar(kBarScale + ss), kV4ScBytes);
        q36k::bulk_load(sb + kSmStage + kV4ScOff + ss * 512, blk + Q36K_ATTN_V4PT_SCALE_OFFSET, kV4ScBytes,
                        bar(kBarScale + ss), pol);
      }
      const int i = gg % kV4K;
      q36k::mbar_wait(bar(kBarEmpty + i), ((gg / kV4K) & 1) ^ 1);
      if (lane == 0) {
        q36k::mbar_arrive_tx(bar(kBarFull + i), kStageBytes);
        tma_load_5d(sb + kSmStage + i * kStageBytes, &kv_map, 0, 0, 0, h, page, bar(kBarFull + i), pol);  // chunks 0, 1
      }
      __syncwarp();
    };
    auto issue_v4 = [&](int h, int page, int gg) {
      const int s = gg % kV4V, i = kV4K + s;
      q36k::mbar_wait(bar(kBarEmpty + i), ((gg / kV4V) & 1) ^ 1);
      if (lane == 0) {  // V^T of the side pool's (page, kv head) block
        q36k::mbar_arrive_tx(bar(kBarFull + i), kV4VBytes);
        q36k::bulk_load(sb + kSmStage + kV4VOff + s * kV4VBytes,
                        prm.v4 + static_cast<int64_t>(page) * Q36K_ATTN_V4PT_PAGE_BYTES + h * kV4HeadBytes, kV4VBytes,
                        bar(kBarFull + i), pol);
      }
      __syncwarp();
    };
    // FP4-V: the pages whose V^T is not issued yet (pages npages - kV4VLag + j, oldest first; registers, unrolled)
    constexpr int kLag = kV4 ? kV4VLag : 0;
    int pend_page[kLag > 0 ? kLag : 1], pend_h[kLag > 0 ? kLag : 1];
    // RubiKV: one stage of an item: a bulk copy (compressed K or V part) or a TMA box (one 128 B column chunk of a ring
    // page, 128 rows, or of the sinks, 16 rows).
    auto issue_stage = [&](auto&& load, uint32_t bytes) {
      DL_WAIT(bar(kBarEmpty + slot), phase ^ 1, 12, slot, phase);
      if (lane == 0) {
        q36k::mbar_arrive_tx(bar(kBarFull + slot), bytes);
        load(sb + kSmStage + slot * kStageBytesRk, bar(kBarFull + slot));
      }
      __syncwarp();
      if (++slot == kStagesRk) {
        slot = 0;
        phase ^= 1;
      }
    };
    // Stages of an item, in order: C / C-half: K part, V part; W / S: K0, K1, V0, V1 (column chunks).
    auto issue_item = [&](int h, int kind, int id) {
      if (kind == kItemC || kind == kItemCHalf) {  // compressed page id: K part, then V part of head h's slab
        // cmp_map: the pool as rows of 256 B, a part (K or V) = 84 rows (one TMA box)
        const int row = (id * kNumKvHeads + h) * (2 * kCmpRows);
        constexpr uint32_t kPart = Q36K_ATTN_RK_SLAB_VF;
        issue_stage([&](uint32_t dst, uint32_t br) { tma_load_2d(dst, &cmp_map, 0, row, br, pol); }, kPart);
        issue_stage([&](uint32_t dst, uint32_t br) { tma_load_2d(dst, &cmp_map, 0, row + kCmpRows, br, pol); }, kPart);
      } else {  // window page id (kv_map, 128 rows) or the sinks of slot id (sink_map, 16 rows)
        const CUtensorMap* const map = kind == kItemW ? &kv_map : &sink_map;
        const uint32_t rows = kind == kItemW ? kPageSize : Q36K_ATTN_RK_SINKS;
        for (int c2 = 0; c2 < 4; ++c2)
          issue_stage([&](uint32_t dst, uint32_t br) { tma_load_5d(dst, map, 0, 0, c2, h, id, br, pol); }, rows * 128);
      }
    };
    // The next chunk is claimed when kPrefetchPages pages of the current one remain to be issued (claiming it at the
    // start of the current chunk let the first CTAs hold two chunks each while late CTAs found the queue empty).
    constexpr int kPrefetchPages = 4;
    // RubiKV MX (kPre): this warp waits for the predecessor before its first window item (the window pages
    // hold this step's rows), at the end of its first chunk at the latest; compressed and sink stages before it are
    // issued before the wait. Step metadata by L2 loads (__ldcg) there: the SM's L1 may hold an older step's line.
    bool waited = !kPre;
    auto wait_once = [&]() {
      if (!waited) {
        q36k::pdl_wait_trigger();
        waited = true;
      }
    };
    auto ld_meta = [](const int32_t* p) { return kPre ? __ldcg(p) : __ldg(p); };
    int npages = 0;
    int next = fetch();
    if (trace && lane == 0) trace[11] = globaltimer();
    while (true) {
      const int chunk = next;
      if (chunk < 0) break;
      bool fetched = false;
      const int d = chunk >> 24, k = chunk & 0xFFFFFF;
      const int c = s_sc[kScC + d], T = s_sc[kScT + d];
      const int* const incl = s_incl + d * Q36K_ATTN_MAX_SEQS;
      const int x0 = k * c, x1 = min(x0 + c, T);
      if (x1 - x0 <= kPrefetchPages) {
        next = fetch();
        fetched = true;
      }
      for (int x = x0; x < x1;) {
        const int b = find_seq(incl, B, x);
        const int excl = b > 0 ? incl[b - 1] : 0;
        const int h = x - excl >= ((incl[b] - excl) >> 1) ? 1 : 0;
        int s0, n, so, no;
        stream_in_die(b, h, d, s0, n);
        stream_in_die(b, h, 1 - d, so, no);
        if (x1 <= s0) break;  // the rest of the chunk is the next stream's virtual pages
        x = max(x, s0);
        const int xe = min(x1, s0 + n);
        Seg sg;
        sg.b = b;
        sg.h = h;
        sg.p0 = x - s0;
        sg.p1 = xe - s0;
        sg.kv_len = s_kv[b];
        sg.q_len = static_cast<uint32_t>(s_qi[b]) >> 28;
        sg.row0 = s_qi[b] & 0x0FFFFFFF;
        sg.npieces = pieces_in_die(s0, n, d) + pieces_in_die(so, no, 1 - d);
        sg.slot = sg.npieces == 1 ? -1 : slot_of(d, k, b, h);
        const bool striped = prm.sm_die && prm.die_split == 0;
        sg.pstride = striped ? 2 : 1;
        sg.poff = striped ? d : 0;
        push(sg);
        // (L2 bulk prefetches of the pages 1..8 ahead of the TMA stream were 0.5-37% slower on w2u1g-lc-0228.)
        const int32_t* const pt = prm.page_table + static_cast<int64_t>(b) * prm.pt_stride;
        if constexpr (kRk) {
          // die-local item j -> (kind, page / window page / slot id), 32 items per round
          const int dd = sg.pstride == 2 ? sg.poff : -1, slot_b = ld_meta(prm.slots + b);
          // the per-stream terms of the item plan once per segment (rk_seg)
          const RkSeg prs = rk_seg(sg.kv_len, sg.q_len, dd);
          for (int pb = sg.p0; pb < sg.p1; pb += 32) {
            const int n = min(32, sg.p1 - pb);
            int kind = 0, id = 0;
            if (lane < n) {
              const RkItem it = rk_sitem(prs, pb + lane);
              kind = it.kind;
              if (kind == kItemC || kind == kItemCHalf) {
                id = ld_meta(pt + it.k);
              } else if (kind == kItemW) {
                id = ld_meta(prm.win_pt + static_cast<int64_t>(b) * prm.pt_stride + it.k);
              } else {
                id = slot_b;
              }
            }
            for (int t = 0; t < n; ++t) {
              const int kind_t = __shfl_sync(0xffffffffu, kind, t);
              if (kind_t == kItemW) wait_once();
              issue_item(h, kind_t, __shfl_sync(0xffffffffu, id, t));
              ++npages;
              if (!fetched && x1 - (s0 + pb + t) <= kPrefetchPages + 1) {
                next = fetch();
                fetched = true;
              }
            }
          }
        } else {
          for (int pb = sg.p0; pb < sg.p1; pb += 32) {
            const int n = min(32, sg.p1 - pb);
            const int id = lane < n ? __ldg(pt + sg.pstride * (pb + lane) + sg.poff) : 0;
            for (int t = 0; t < n; ++t) {
              const int page = __shfl_sync(0xffffffffu, id, t);
              if constexpr (kV4) {
                issue_k4(h, page, npages);
                if constexpr (kLag == 0) {
                  issue_v4(h, page, npages);
                } else {
                  if (npages >= kLag) issue_v4(pend_h[0], pend_page[0], npages - kLag);
#pragma unroll
                  for (int j = 0; j + 1 < kLag; ++j) {
                    pend_page[j] = pend_page[j + 1];
                    pend_h[j] = pend_h[j + 1];
                  }
                  pend_page[kLag - 1] = page;
                  pend_h[kLag - 1] = h;
                }
              } else {
                issue(h, page, 0);  // K: column chunks 0, 1 of the token row
                issue(h, page, 2);  // V: column chunks 2, 3
              }
              ++npages;
              if (!fetched && x1 - (s0 + pb + t) <= kPrefetchPages + 1) {  // (pb, t: die-local page index)
                next = fetch();
                fetched = true;
              }
            }
          }
        }
        x = xe;
      }
      if (!fetched) next = fetch();  // (a chunk ending in virtual pages)
      wait_once();
    }
    wait_once();  // (no chunk)
    if constexpr (kV4) {
#pragma unroll
      for (int j = 0; j < kLag; ++j)  // the last pages' V^T
        if (npages - kLag + j >= 0) issue_v4(pend_h[j], pend_page[j], npages - kLag + j);
    }
    Seg end{};
    end.b = -1;
    push(end);
    if (trace && lane == 0) {
      trace[3] = globaltimer();
      trace[5] = static_cast<uint64_t>(npages) | (static_cast<uint64_t>(seg_n - 1) << 32);
    }
  } else if (warp == kMmaWarp) {
    if constexpr (kPre) q36k::pdl_wait_trigger();
    // ---- MMA issuer warp (FP8: lane 0; RubiKV: the whole warp, every tcgen05 op under elect.sync) -------------------
    if (kRk || lane == 0) {
      int seg_n = 0, g = 0;
      uint32_t qph = 0;
#if Q36K_DL_TRACE_SOFTMAX
      long long mw[6] = {0, 0, 0, 0, 0, 0};
#define Q36K_MW(i, stmt)              \
  {                                   \
    const long long t_ = clock64();   \
    stmt;                             \
    mw[i] += clock64() - t_;          \
  }
#else
#define Q36K_MW(i, stmt) stmt
#endif
      auto next_seg = [&](Seg& sg) {
        const int i = seg_n % kSegRing;
        DL_WAIT(bar(kBarSegFull + i), (seg_n / kSegRing) & 1, 20, seg_n, g);
        sg = s_seg[i];
        if constexpr (kRk) {
          // RubiKV MX: the fields the issue loop uses, broadcast from lane 0 (the same values: every lane read the same
          // entry). Loaded per thread they are not provably warp-uniform, so neither are the item walk, the stage
          // parities and the descriptors, and ptxas gave every elect.sync tcgen05 op the divergence-safe lowering
          // (BRA.DIV, ELECT, VOTEU.ANY, R2UR per op, and an out-of-line copy of each op group: 18 of the warp's 38
          // UTCQMMA sites). Uniform, the loop runs in uniform registers with one UTC* instruction per op. Any further
          // Seg field this warp reads must be broadcast here too. The watchdog build (Q36K_DL_WATCHDOG: DL_WAIT is a
          // per-lane noinline call) loses the uniform form; only the production build is checked.
          sg.b = __shfl_sync(0xffffffffu, sg.b, 0);
          sg.p0 = __shfl_sync(0xffffffffu, sg.p0, 0);
          sg.p1 = __shfl_sync(0xffffffffu, sg.p1, 0);
          sg.kv_len = __shfl_sync(0xffffffffu, sg.kv_len, 0);
          sg.q_len = __shfl_sync(0xffffffffu, sg.q_len, 0);
          sg.pstride = __shfl_sync(0xffffffffu, sg.pstride, 0);
          sg.poff = __shfl_sync(0xffffffffu, sg.poff, 0);
        }
        if constexpr (kRk) __syncwarp();  // every lane has read the entry
        if (!kRk || lane == 0) q36k::mbar_arrive(bar(kBarSegEmpty + i));
        ++seg_n;
        if (sg.b < 0) return false;
        DL_WAIT(bar(kBarQFull), qph, 21, seg_n, g);
        qph ^= 1;
        return true;
      };
      if constexpr (kRk) {
        // RubiKV items over the stage ring; x counts stages in the producer's order.
        int u = 0;
        auto slot = [&](int x) { return x % kStagesRk; };  // stage slot / ring round of fill x (x >= 0)
        auto rnd = [&](int x) { return x / kStagesRk; };
        auto stage = [&](int x) { return sb + kSmStage + slot(x) * kStageBytesRk; };
        auto full = [&](int x) { DL_WAIT(bar(kBarFull + slot(x)), rnd(x) & 1, 22, x, g); };
        auto release = [&](int x) { umma_commit_e(bar(kBarEmpty + slot(x))); };
        constexpr uint32_t kIdescPV128 =
            (1u << 4) | (1u << 16) | ((128u >> 3) << 17) | ((128u >> 4) << 24) | (1u << 29);
        // PV of item gp, its V stages from uv.
        auto pv = [&](int gp, bool first, int kind, int uv) {
          const bool cmp = kind == kItemC || kind == kItemCHalf;
          Q36K_MW(2, full(uv); if (!cmp) full(uv + 1));
          Q36K_MW(3, DL_WAIT(bar(kBarPFull + (gp & 1)), (gp >> 1) & 1, 25, gp, uv));
          tc_fence_after();
#if Q36K_DL_TRACE_SOFTMAX
          const long long t_pv = clock64();
#endif
          const uint32_t pa = tmem + kTmemP + 32 * (gp & 1);
          if (cmp) {
            // V^T planes K-major (channel rows, tokens along K), per 64-token half: E2M3 channels 0-127 -> O 0-127,
            // E2M1 channels 128-255 -> O 128-255, B scales = the half's bytes 2 h, 2 h + 1 of the VX / VY images.
            constexpr uint32_t kVX = Q36K_ATTN_RK_SLAB_VX - Q36K_ATTN_RK_SLAB_VF,
                               kVC = Q36K_ATTN_RK_SLAB_VC - Q36K_ATTN_RK_SLAB_VF,
                               kVY = Q36K_ATTN_RK_SLAB_VY - Q36K_ATTN_RK_SLAB_VF;
            const uint32_t sV = stage(uv);
            tmem_cp_img_e(tmem + kTmemVX, sV + kVX);
            tmem_cp_img_e(tmem + kTmemVY, sV + kVY);
            const int nh = kind == kItemC ? 2 : 1;  // C-half: unit 0 only (unit 1's bytes may be stale)
            for (int h = 0; h < nh; ++h) {
              const uint32_t sbid = 2 * h, acc = (first && h == 0) ? 0u : 1u;
              umma_bs_e(tmem + kTmemO, pa + 16 * h, sdesc_ns(sV, 128, 768) + 24 * h, idesc_bs(128, 0, sbid, 3),
                        tmem + kTmemSFA, tmem + kTmemVX, acc);
              umma_bs_e(tmem + kTmemO + 128, pa + 16 * h, sdesc_ns(sV + kVC, 128, 512) + 16 * h,
                        idesc_bs(128, 0, sbid, 5), tmem + kTmemSFA, tmem + kTmemVY, acc);
            }
            release(uv);
          } else {
            // V MN-major, one 128-channel chunk per stage: N = 128 per chunk.
#pragma unroll
            for (int kb = 0; kb < 2; ++kb)
#pragma unroll
              for (int c = 0; c < 2; ++c)
                umma_ts_e(tmem + kTmemO + 128 * c, pa + 16 * kb, sdesc(stage(uv + c) + kb * 8192, 16384, 1024),
                          kIdescPV128, (first && kb == 0) ? 0u : 1u);
            release(uv);
            release(uv + 1);
          }
          umma_commit_e(bar(kBarODone));
#if Q36K_DL_TRACE_SOFTMAX
          mw[5] += clock64() - t_pv;
#endif
        };
        Seg sg;
        while (next_seg(sg)) {
          const int np = sg.p1 - sg.p0, dd = sg.pstride == 2 ? sg.poff : -1;
          int kind_prev = kItemW, uv_prev = 0;
          const RkSeg rs = rk_seg(sg.kv_len, sg.q_len, dd);  // the per-stream terms of the item plan, once per segment
          for (int j = 0; j < np; ++j, ++g) {
            const int kind = rk_sitem(rs, sg.p0 + j).kind;
            const bool cmp = kind == kItemC || kind == kItemCHalf;
            const int nk = cmp ? 1 : 2;
            Q36K_MW(0, full(u); if (!cmp) full(u + 1));
            if (trace && g == 0 && lane == 0) trace[6] = globaltimer();
            if (g > 0) Q36K_MW(1, DL_WAIT(bar(kBarSFree), (g - 1) & 1, 26, g, u));  // softmax holds S(g - 1) in registers
            tc_fence_after();
#if Q36K_DL_TRACE_SOFTMAX
            const long long t_qk = clock64();
#endif
            const uint32_t sK = stage(u);
            if (cmp) {
              // K planes: E2M3 dims 0-127 (48 B per row per K64, next MMA +384 B), E2M1 dims 128-255 (32 B, +256 B);
              // scale images copied in program order before the MMAs that read them (no waits, slice 0a item 5).
              constexpr uint32_t kKX = Q36K_ATTN_RK_SLAB_KX, kKC = Q36K_ATTN_RK_SLAB_KC, kKS = Q36K_ATTN_RK_SLAB_KS;
              tmem_cp_img_e(tmem + kTmemKX, sK + kKX);
              tmem_cp_img_e(tmem + kTmemKS, sK + kKS);
#pragma unroll
              for (int kb = 0; kb < 2; ++kb)
                umma_bs_e(tmem + kTmemS, tmem + kTmemQ + 16 * kb, sdesc_ns(sK, 128, 768) + 24 * kb,
                          idesc_bs(128, 2 * kb, 2 * kb, 3), tmem + kTmemSFA, tmem + kTmemKX, kb > 0 ? 1u : 0u);
#pragma unroll
              for (int kb = 0; kb < 2; ++kb)
                umma_bs_e(tmem + kTmemS, tmem + kTmemQ + 32 + 16 * kb, sdesc_ns(sK + kKC, 128, 512) + 16 * kb,
                          idesc_bs(128, 2 * kb, 2 * kb, 5), tmem + kTmemSFA, tmem + kTmemKS, 1u);
              release(u);
            } else {
#pragma unroll
              for (int kb = 0; kb < 4; ++kb)
                umma_ts_e(tmem + kTmemS, tmem + kTmemQ + 16 * kb, sdesc(stage(u + (kb >> 1)) + (kb & 1) * 64, 16, 1024),
                          kIdescQK, kb > 0 ? 1u : 0u);
              release(u);
              release(u + 1);
            }
            umma_commit_e(bar(kBarSFull));
#if Q36K_DL_TRACE_SOFTMAX
            mw[4] += clock64() - t_qk;
#endif
            if (j > 0) pv(g - 1, j == 1, kind_prev, uv_prev);
            kind_prev = kind;
            uv_prev = u + nk;
            u += 2 * nk;
          }
          pv(g - 1, np == 1, kind_prev, uv_prev);
          umma_commit_e(bar(kBarOFinal));
        }
      } else {
        // FP8: page g's K in stage 2g % 6, V in (2g + 1) % 6. FP4-V: K in K slot g % kV4K, V^T in V slot g % kV4V.
        auto pv = [&](int gp, bool first) {
          int s;
          uint32_t par, sV;
          if constexpr (kV4) {
            const int v = gp % kV4V;
            s = kV4K + v, par = (gp / kV4V) & 1, sV = sb + kSmStage + kV4VOff + v * kV4VBytes;
          } else {
            const int u = 2 * gp + 1;
            s = u % kStages, par = (u / kStages) & 1, sV = sb + kSmStage + s * kStageBytes;
          }
          Q36K_MW(2, q36k::mbar_wait(bar(kBarFull + s), par));
          Q36K_MW(3, q36k::mbar_wait(bar(kBarPFull + (gp & 1)), (gp >> 1) & 1));
          tc_fence_after();
          if constexpr (kV4) {
#pragma unroll
            for (int kb = 0; kb < 2; ++kb)  // K = 64 tokens: P' columns 16 kb, V^T bytes 32 kb of every 64 B row
              umma_ts_bs(tmem + kTmemO, tmem + kTmemP + 16 * kb, sdesc_sw64(sV + 32 * kb), kIdescPV4,
                         (first && kb == 0) ? 0u : 1u, tmem + kTmemV4Sfa + 4 * kb, tmem + kTmemV4Sfb);
          } else {
#pragma unroll
            for (int kb = 0; kb < 128 / kMmaK; ++kb)  // K: tokens, 128 B per V row
              umma_ts(tmem + kTmemO, tmem + kTmemP + 32 * (gp & 1) + kMmaK / 4 * kb,
                      sdesc(sV + kb * kMmaK * 128, 16384, 1024), kIdescPV, (first && kb == 0) ? 0u : 1u);
          }
          umma_commit(bar(kBarEmpty + s));
          umma_commit(bar(kBarODone));
        };
        Seg sg;
        while (next_seg(sg)) {
          const int np = sg.p1 - sg.p0;
          for (int j = 0; j < np; ++j, ++g) {
            int s;
            uint32_t par;
            if constexpr (kV4) {
              s = g % kV4K, par = (g / kV4K) & 1;
            } else {
              const int u = 2 * g;
              s = u % kStages, par = (u / kStages) & 1;
            }
            Q36K_MW(0, q36k::mbar_wait(bar(kBarFull + s), par));
            if (trace && g == 0) trace[6] = globaltimer();
            if (g > 0) Q36K_MW(1, q36k::mbar_wait(bar(kBarSFree), (g - 1) & 1));  // softmax holds S(g - 1) in registers
            tc_fence_after();
            const uint32_t sK = sb + kSmStage + s * kStageBytes;
#pragma unroll
            for (int kb = 0; kb < kHeadDim / kMmaK; ++kb) {  // K: head dims in two 128 B column chunks of 16 KiB
              const int kofs = kb * kMmaK;
              umma_ts(tmem + kTmemS, tmem + kTmemQ + kofs / 4, sdesc(sK + kofs / 128 * 16384 + kofs % 128, 16, 1024),
                      kIdescQK, kb > 0 ? 1u : 0u);
            }
            umma_commit(bar(kBarEmpty + s));
            umma_commit(bar(kBarSFull));
            if (j > 0) pv(g - 1, j == 1);
          }
          pv(g - 1, np == 1);
          umma_commit(bar(kBarOFinal));
        }
      }
#if Q36K_DL_TRACE_SOFTMAX
      if (trace && lane == 0)
        for (int i = 0; i < 6; ++i) trace[20 + i] = static_cast<uint64_t>(mw[i]);
#endif
#undef Q36K_MW
    }
    __syncwarp();
  } else if (kV4 && warp == kScaleWarp) {
    // ---- V4 scale warp: per page, in the softmax's order, the 128 V scales as copied (fp32, scale ring, with the K)
    // become, in place, s' = s 2^-E as f16 pairs and the UE8M0 word of E = ceil(log2(max s)) per 32-token block
    // (scales past kv_len in the stream's last page: 0), so the softmax threads read 17 words instead of converting
    // 32 scales each (16 threads of every (half, block) did the same work).
    if constexpr (kV4) {
      int seg_n = 0, g = 0;
      while (true) {
        const int i = seg_n % kSegRing;
        q36k::mbar_wait(bar(kBarSegFull + i), (seg_n / kSegRing) & 1);
        const Seg sg = s_seg[i];
        __syncwarp();
        if (lane == 0) q36k::mbar_arrive(bar(kBarSegEmpty + i));
        ++seg_n;
        if (sg.b < 0) break;
        const int np_stream = (sg.kv_len + kPageSize - 1) / kPageSize;
        for (int jj = 0; jj < sg.p1 - sg.p0; ++jj, ++g) {
          const int p = sg.pstride * (sg.p0 + jj) + sg.poff;
          const int ss = g % kV4Sc;
          q36k::mbar_wait(bar(kBarScale + ss), (g / kV4Sc) & 1);
          const uint32_t a = sb + kSmStage + kV4ScOff + ss * 512;
          float4 v = lds_f4(a + 16 * lane);  // tokens 4 lane + [0, 4)
          if (p == np_stream - 1) {
            const int t = p * kPageSize + 4 * lane;
            v.x = t < sg.kv_len ? v.x : 0.f;
            v.y = t + 1 < sg.kv_len ? v.y : 0.f;
            v.z = t + 2 < sg.kv_len ? v.z : 0.f;
            v.w = t + 3 < sg.kv_len ? v.w : 0.f;
          }
          float ms = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
          ms = fmaxf(ms, __shfl_xor_sync(0xffffffffu, ms, 1));
          ms = fmaxf(ms, __shfl_xor_sync(0xffffffffu, ms, 2));
          ms = fmaxf(ms, __shfl_xor_sync(0xffffffffu, ms, 4));
          const int e = ue8m0_ceil_exp(ms);
          const float mult = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
          uint32_t w0, w1;
          asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(w0) : "f"(v.x * mult), "f"(v.y * mult));
          asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(w1) : "f"(v.z * mult), "f"(v.w * mult));
          __syncwarp();  // every lane's scales read before the area is overwritten
          asm volatile("st.shared.v2.b32 [%0], {%1, %2};" ::"r"(a + 8 * lane), "r"(w0), "r"(w1) : "memory");
          if ((lane & 7) == 0)
            asm volatile("st.shared.b32 [%0], %1;" ::"r"(a + kV4PrepSfa + lane / 2),
                         "r"(static_cast<uint32_t>(127 + e) * 0x0101u)
                         : "memory");
          fence_proxy_async();  // the slot's next scales come by bulk copy (async proxy) after these generic stores
          q36k::mbar_arrive(bar(kBarScaleRdy + ss));
        }
      }
    }
  } else {
    if constexpr (kPre) {
      q36k::pdl_wait();
      if (trace && tid == 0) trace[15] = globaltimer();
      q36k::pdl_trigger();
    }
    // ---- Softmax / epilogue / merge warps ---------------------------------------------------------------------------
    {
      // Split streams (more than one piece), the merges of this launch: counted here, not in the plan, so the
      // producer starts ~2 us earlier (every use is in these warps, after the barrier).
      int nsplit = 0, qmax = 0;
      for (int b = tid; b < B; b += kSmThreads) {
        for (int h = 0; h < 2; ++h) {
          int np = 0;
          for (int d = 0; d < 2; ++d) {
            int s0, n;
            stream_in_die(b, h, d, s0, n);
            np += pieces_in_die(s0, n, d);
          }
          if (np > 1) {
            ++nsplit;
            qmax = max(qmax, static_cast<int>(static_cast<uint32_t>(s_qi[b]) >> 28));
          }
        }
      }
      if (nsplit) {
        atomicAdd(s_sc + kScNMerge, nsplit);
        atomicMax(s_sc + kScQMax, qmax);
      }
      q36k::bar_sync(5, kSmThreads);
    }
#if Q36K_DL_TRACE_SOFTMAX
    // Diagnostics (build with -DQ36K_DL_TRACE_SOFTMAX=1, run with Q36K_DL_TRACE=1; thread 0 = softmax warp 0): clock64
    // cycles from S-full observed to P-full arrive (softmax busy), from the previous P-full arrive (or the segment's
    // start) to S-full observed (waiting), pages. A compile-time switch: the live 64-bit counters in this loop cost
    // the default build up to 11 % per launch (register pressure).
    long long sx_busy = 0, sx_wait = 0, sx_pages = 0, sx_t = trace ? clock64() : 0;
#endif
    const int qd = warp & 3, hf = warp >> 2;
    const int tl = 32 * qd + lane;  // TMEM lane of this thread's S row
    const int i_row = lane & 7, lo = (lane >> 3) & 1, gq = lane >> 4, jh = 2 * qd + gq;
    const uint32_t sel_hi = lo ? 0u : 1u;
    float* const s_mx = reinterpret_cast<float*>(sm + kSmMx);
    float* const s_lp = reinterpret_cast<float*>(sm + kSmLp);
    if constexpr (kV4) {  // SFB of the PV MMAs: 8 columns of UE8M0 1.0 in every lane quadrant (V carries no scale)
      if (hf == 0) {
        tmem_st8(tmem + (static_cast<uint32_t>(32 * qd) << 16) + kTmemV4Sfb, 0x7F7F7F7Fu);
        tmem_wait_st();
      }
    }
    int seg_n = 0, g = 0, nseg = 0;
    int u_sm = 0;  // RubiKV: stages of the items before item g (the MMA warp's count)
    auto read_seg = [&]() {
      const int i = seg_n % kSegRing;
      DL_WAIT(bar(kBarSegFull + i), (seg_n / kSegRing) & 1, 30, seg_n, g);
      const Seg sg = s_seg[i];
      __syncwarp();
      if (lane == 0) q36k::mbar_arrive(bar(kBarSegEmpty + i));
      ++seg_n;
      return sg;
    };
    // Q of a segment into TMEM (the A operand of QK): this thread's MMA row (query i_row of head jh; the hi and the
    // lo copy alike), bytes [128 hf, +128) = columns kTmemQ + 32 hf + [0, 32). Padding rows (i_row >= q_len) are 0.
    auto q_src = [&](const Seg& sg) {
      const int qi = i_row < sg.q_len ? i_row : 0;
      return prm.q + (static_cast<int64_t>(sg.row0 + qi) * kNumQHeads + sg.h * kGroup + jh) * kHeadDim + 128 * hf;
    };
    auto load_q = [&](const Seg& sg) {
      const uint4* const src = reinterpret_cast<const uint4*>(q_src(sg));
      const bool ok = i_row < sg.q_len;
      uint32_t v[32];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const uint4 x = ok ? __ldg(src + c) : make_uint4(0, 0, 0, 0);
        v[4 * c] = x.x;
        v[4 * c + 1] = x.y;
        v[4 * c + 2] = x.z;
        v[4 * c + 3] = x.w;
      }
      const uint32_t lane_base = tmem + (static_cast<uint32_t>(32 * qd) << 16);
      tmem_st32(lane_base + kTmemQ + 32 * hf, v);
      if constexpr (kRk) {  // the block-scaled MMAs' A scale: 2^0 in every byte of this quadrant's lanes
        const uint32_t one = 0x7F7F7F7Fu;
        asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" ::"r"(lane_base + kTmemSFA), "r"(one)
                     : "memory");
      }
      tmem_wait_st();
      tc_fence_before();
      __syncwarp();
      if (lane == 0) q36k::mbar_arrive(bar(kBarQFull));
    };
    Seg cur = read_seg();
    if (cur.b >= 0) load_q(cur);
    while (cur.b >= 0) {
      const int np = cur.p1 - cur.p0;
      const int np_stream = (cur.kv_len + kPageSize - 1) / kPageSize;
      const bool live = i_row < cur.q_len;
      const int lim = min(cur.kv_len - cur.q_len + i_row, cur.kv_len - 1);  // last key this row sees
      // RubiKV: the segment's item plan (rk_sitem)
      const RkSeg rsg = kRk ? rk_seg(cur.kv_len, cur.q_len, cur.pstride == 2 ? cur.poff : -1) : RkSeg{};
      float m_ref = -INFINITY, l_sum = 0.f;
      Seg nxt;
      nxt.b = -1;
      // V4, before S of a page lands (at the end of the previous page: shared-memory loads issued after S stall
      // behind the tensor cores' operand reads): this thread's 32-token block b = 2 hf + lo as the scale warp left it,
      // s' = s 2^-E <= 1 as f16 pairs and the SFA word of E, so that P' = e4m3(x s') takes three conversion /
      // multiply ops per token pair after S.
      [[maybe_unused]] uint32_t v4_sfa = 0, v4_sp[16];
      auto v4_load = [&](int gg) {  // then frees the scale slot (8 warp arrivals)
        const int ss = gg % kV4Sc;
        q36k::mbar_wait(bar(kBarScaleRdy + ss), (gg / kV4Sc) & 1);
        const uint32_t a = sb + kSmStage + kV4ScOff + ss * 512, b = 2 * hf + lo;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float4 v = lds_f4(a + 64 * b + 16 * c);
          v4_sp[4 * c] = __float_as_uint(v.x);
          v4_sp[4 * c + 1] = __float_as_uint(v.y);
          v4_sp[4 * c + 2] = __float_as_uint(v.z);
          v4_sp[4 * c + 3] = __float_as_uint(v.w);
        }
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v4_sfa) : "r"(a + kV4PrepSfa + 4 * b));
        __syncwarp();
        if (lane == 0) q36k::mbar_arrive(bar(kBarScaleFree + ss));
      };
      if constexpr (kV4) v4_load(g);
      for (int jj = 0; jj < np; ++jj, ++g) {
        const int p = cur.pstride * (cur.p0 + jj) + cur.poff, buf = g & 1;
        // RubiKV item: its first key (base), the keys holding data [kmin, kmax]
        RkItem it{kItemW, p, 0, INT_MAX};
        if constexpr (kRk) it = rk_sitem(rsg, cur.p0 + jj);
        const bool last = jj == np - 1;
        const float sl2 = prm.scale_log2;
        DL_WAIT(bar(kBarSFull), g & 1, 32, g, u_sm);
#if Q36K_DL_TRACE_SOFTMAX
        long long sx_s = 0;
        if (trace && tid == 0) {
          sx_s = clock64();
          sx_wait += sx_s - sx_t;
        }
#endif
        float s[64], mx = 0.f;
        const uint32_t lane_base = tmem + (static_cast<uint32_t>(32 * qd) << 16);
        tc_fence_after();
        tmem_ld64_max(lane_base + kTmemS + hf * 64, s, mx);
        tc_fence_before();
        __syncwarp();
        if (lane == 0) q36k::mbar_arrive(bar(kBarSFree));  // QK of the next page may overwrite S
        if (last) {
          // S-full of the segment's last page: its QK MMAs are done, Q may be replaced once the softmax below is
          // done; bring the next segment's Q rows towards L2 meanwhile.
          nxt = read_seg();
          if (nxt.b >= 0) asm volatile("prefetch.global.L2 [%0];" ::"l"(q_src(nxt)));
        }
        const int tok0 = (kRk ? (it.kind == kItemS ? 0 : it.k) : p) * kPageSize + hf * 64;
        // own 32 tokens: hi lane [0, 32) of the half, lo lane [32, 64)
#pragma unroll
        for (int t = 0; t < 32; ++t) s[t] = lo ? s[32 + t] : s[t];
        if constexpr (kRk) {
          // masked keys (warp uniform test): outside [kmin, kmax] (sinks past 16, the first 16 of block 0, a
          // C-half's unit 1, a straddling ring page's keys below ws) or past the row's causal limit. A select, so
          // NaN S values of keys without data vanish.
          if (tok0 < it.kmin || tok0 + 63 > min(it.kmax, cur.kv_len - cur.q_len)) {
            const int tb = tok0 + 32 * lo, hi = min(it.kmax, lim);
            float m = -INFINITY;
#pragma unroll
            for (int t = 0; t < 32; ++t) {
              if (tb + t < it.kmin || tb + t > hi) s[t] = -INFINITY;
              m = fmaxf(m, s[t]);
            }
            mx = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
          }
        } else if (tok0 + 63 > cur.kv_len - cur.q_len) {  // tail page (warp uniform): mask, then the software max
          const int tb = tok0 + 32 * lo;
          float m = -INFINITY;
#pragma unroll
          for (int t = 0; t < 32; ++t) {
            if (tb + t > lim) s[t] = -INFINITY;
            m = fmaxf(m, s[t]);
          }
          mx = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
        }
        s_mx[(buf * 2 + hf) * 128 + tl] = mx;
        q36k::bar_sync(1 + qd, 64);
        const float m_blk = fmaxf(mx, s_mx[(buf * 2 + (1 - hf)) * 128 + tl]) * sl2;
        const bool need = m_blk > m_ref + kTau;
        float alpha = 1.f;
        if (need) {
          alpha = ex2(m_ref - m_blk);
          m_ref = m_blk;
        }
        l_sum *= alpha;
        if (jj > 0 && __any_sync(0xffffffffu, need && live)) {
          // rescale this warp's O columns [hf * 128, +128) once P V of the previous page is done
          DL_WAIT(bar(kBarODone), (g - 1) & 1, 33, g, u_sm);
          tc_fence_after();
#pragma unroll 1
          for (int cc = 0; cc < 2; ++cc) {
            const uint32_t ta = tmem + (static_cast<uint32_t>(32 * qd) << 16) + kTmemO + hf * 128 + cc * 64;
            uint32_t o[64];
            tmem_ld64(ta, o);
#pragma unroll
            for (int e = 0; e < 64; ++e) o[e] = __float_as_uint(__uint_as_float(o[e]) * alpha);
            tmem_st64(ta, o);
          }
          tmem_wait_st();
        }
        const float off = kPOff - (m_ref == -INFINITY ? 0.f : m_ref);
        uint32_t w[16];
        if constexpr (kV4) {
          // x 2^k <= 448 with k = floor(log2(448 / x_max)) >= 0 for this thread's half-page tile max (k = tau when
          // the tile max is m_ref): P' = e4m3(x 2^k s') sits at the top of the e4m3 range, not at 448 2^-tau, so
          // the small p of long contexts stay out of the subnormals; the A scale exponent is E - k and the row sum
          // takes x = (x 2^k) 2^-k.
          const float kf = fminf(floorf(8.807354922057604f - fmaf(mx, sl2, off)),
                                 fminf(64.f, static_cast<float>(static_cast<int>(v4_sfa & 0xffu) - 1)));
          const int k = kf > 0.f ? static_cast<int>(kf) : 0;
          v4_sfa -= static_cast<uint32_t>(k) * 0x0101u;
          const float offk = off + static_cast<float>(k);
          // P' = e4m3(x 2^k s') per pair: x 2^k to f16x2, times s' (f16x2), to e4m3x2 (both factors bounded).
          float l0 = 0.f, l1 = 0.f, l2 = 0.f, l3 = 0.f;
#pragma unroll
          for (int q8 = 0; q8 < 8; ++q8) {
            s[4 * q8] = ex2(fmaf(s[4 * q8], sl2, offk));
            s[4 * q8 + 1] = ex2(fmaf(s[4 * q8 + 1], sl2, offk));
            s[4 * q8 + 2] = ex2(fmaf(s[4 * q8 + 2], sl2, offk));
            s[4 * q8 + 3] = ex2(fmaf(s[4 * q8 + 3], sl2, offk));
            l0 += s[4 * q8];
            l1 += s[4 * q8 + 1];
            l2 += s[4 * q8 + 2];
            l3 += s[4 * q8 + 3];
          }
          l_sum = fmaf((l0 + l1) + (l2 + l3), __uint_as_float(static_cast<uint32_t>(127 - k) << 23), l_sum);
          // Once (no hi/lo split): the hi lane's row holds the half's tokens [0, 32), the lo lane's row tokens
          // [32, 64), zeros elsewhere, so O = O_hi + O_lo (each thread writes its own row only).
          uint32_t own[8];
#pragma unroll
          for (int q8 = 0; q8 < 8; ++q8) {
            asm("{\n.reg .b32 xa, xb;\n.reg .b16 ea, eb;\n"
                "cvt.rn.f16x2.f32 xa, %2, %1;\n"
                "cvt.rn.f16x2.f32 xb, %4, %3;\n"
                "mul.rn.f16x2 xa, xa, %5;\n"
                "mul.rn.f16x2 xb, xb, %6;\n"
                "cvt.rn.satfinite.e4m3x2.f16x2 ea, xa;\n"
                "cvt.rn.satfinite.e4m3x2.f16x2 eb, xb;\n"
                "mov.b32 %0, {ea, eb};\n}"
                : "=r"(own[q8])
                : "f"(s[4 * q8]), "f"(s[4 * q8 + 1]), "f"(s[4 * q8 + 2]), "f"(s[4 * q8 + 3]), "r"(v4_sp[2 * q8]),
                  "r"(v4_sp[2 * q8 + 1]));
          }
#pragma unroll
          for (int q8 = 0; q8 < 8; ++q8) {
            w[q8] = lo ? 0u : own[q8];
            w[8 + q8] = lo ? own[q8] : 0u;
          }
          // One P' buffer: P V of the previous page must be done (it reads P' and the scale factors).
          if (g > 0) {
            q36k::mbar_wait(bar(kBarODone), (g - 1) & 1);
            tc_fence_after();
          }
          tmem_st16(lane_base + kTmemP + hf * 16, w);
          // SFA of this row for the half's two blocks (bytes 0, 1: tokens [0, 32), [32, 64) of the half): the
          // thread's block exponent; the other block of the row is P' = 0.
          tmem_st1(lane_base + kTmemV4Sfa + 4 * hf + qd, v4_sfa);
          tmem_wait_st();
          // (V^T e2m1 has no NaN codes; the scale warp zeroed the scales past kv_len, so P' = 0 there.)
        } else {
          float l0 = 0.f, l1 = 0.f, l2 = 0.f, l3 = 0.f;
#pragma unroll
          for (int q8 = 0; q8 < 8; ++q8) {
            float x0, x1, x2, x3;
            x0 = ex2(fmaf(s[4 * q8], sl2, off));
            x1 = ex2(fmaf(s[4 * q8 + 1], sl2, off));
            x2 = ex2(fmaf(s[4 * q8 + 2], sl2, off));
            x3 = ex2(fmaf(s[4 * q8 + 3], sl2, off));
            l0 += x0;
            l1 += x1;
            l2 += x2;
            l3 += x3;
            uint32_t own, send;
            pack_own_send(x0, x1, x2, x3, sel_hi, own, send);
            const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 8);
            // hi lane: [own(0-31) | recv(32-63)] (P_hi); lo lane: [recv(0-31) | own(32-63)] (P_lo)
            w[q8] = lo ? recv : own;
            w[8 + q8] = lo ? own : recv;
          }
          l_sum += (l0 + l1) + (l2 + l3);
          tmem_st16(lane_base + kTmemP + 32 * buf + hf * 16, w);
          tmem_wait_st();
          // V rows without data whose P is 0 may hold NaN codes: zero them (the stream's last ring page: rows past
          // kv_len; the sinks: rows 16-127, stale bytes of earlier items). Compressed items: E2M3 / E2M1 have no NaN
          // codes and a C-half's stale unit 1 is never multiplied.
          int r0 = 0;
          if constexpr (kRk) {
            if (it.kind == kItemW && it.k == np_stream - 1) r0 = cur.kv_len & (kPageSize - 1);
            if (it.kind == kItemS) r0 = Q36K_ATTN_RK_SINKS;
          } else if (p == np_stream - 1) {
            r0 = cur.kv_len & (kPageSize - 1);
          }
          // the item's V stages: FP8 kernel: one stage of two 16 KiB chunks; RubiKV ring / sink items: one per chunk
          int uv = 2 * g + 1;
          if constexpr (kRk) {
            const int nk = it.kind == kItemC || it.kind == kItemCHalf ? 1 : 2;
            uv = u_sm + nk;
            u_sm += 2 * nk;
          }
          if (r0) {
            // zero the V rows [r0, 128) (whatever bytes they hold, P = 0 there)
            uint8_t* vc[2];
            if constexpr (kRk) {
              for (int c = 0; c < 2; ++c) {
                const int x = uv + c;
                DL_WAIT(bar(kBarFull + x % kStagesRk), (x / kStagesRk) & 1, 34, x, g);
                vc[c] = sm + kSmStage + (x % kStagesRk) * kStageBytesRk;
              }
            } else {
              const int vs = uv % kStages;
              q36k::mbar_wait(bar(kBarFull + vs), (uv / kStages) & 1);
              vc[0] = sm + kSmStage + vs * kStageBytes;
              vc[1] = vc[0] + 16384;
            }
            const int nz = 2 * (kPageSize - r0) * 8;
            for (int e = tid; e < nz; e += kSmThreads) {
              const int ch = e / ((kPageSize - r0) * 8), rem = e % ((kPageSize - r0) * 8);
              *reinterpret_cast<uint4*>(vc[ch] + (r0 + rem / 8) * 128 + (rem & 7) * 16) = make_uint4(0, 0, 0, 0);
            }
            fence_proxy_async();
          }
        }
        tc_fence_before();
        __syncwarp();
        if (lane == 0) q36k::mbar_arrive(bar(kBarPFull + buf));
#if Q36K_DL_TRACE_SOFTMAX
        if (trace && tid == 0) {
          sx_t = clock64();
          sx_busy += sx_t - sx_s;
          ++sx_pages;
        }
#endif
        if (last && nxt.b >= 0) load_q(nxt);
        if constexpr (kV4) {
          if (!last) v4_load(g + 1);
        }
      }

      // ---- epilogue: O = O_hi + O_lo / 16 (V4: O_hi + O_lo), normalized (whole stream) or as a partial
      s_lp[hf * 128 + tl] = l_sum;
      q36k::bar_sync(1 + qd, 64);
      DL_WAIT(bar(kBarOFinal), nseg & 1, 35, nseg, g);
      ++nseg;
      tc_fence_after();
      const int ei = lane >> 2, ec = 2 * (lane & 3);
      const bool split = cur.slot >= 0;
      float* const pslot = prm.part + static_cast<int64_t>(split ? cur.slot : 0) * kSlotFloats;
#pragma unroll
      for (int gg = 0; gg < 2; ++gg) {
        const int hl = 32 * qd + 16 * gg + ei;  // hi lane of row (query ei, head 2 qd + gg)
        const float ltot = (s_lp[hl] + s_lp[hl + 8]) + (s_lp[128 + hl] + s_lp[128 + hl + 8]);
        const float inv = ltot > 0.f ? 1.f / ltot : 0.f;
        const bool ok = ei < cur.q_len;
        const int hq = cur.h * kGroup + 2 * qd + gg;
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          float o[16];
          tmem_ld_hilo(tmem + (static_cast<uint32_t>(32 * qd + 16 * gg) << 16) + kTmemO + hf * 128 + cc * 64, o,
                       kV4 ? 1.f : 0.0625f);
          if (ok) {
            const int col0 = hf * 128 + cc * 64 + ec;
            if (split) {
              float* const dst = pslot + (ei * kGroup + 2 * qd + gg) * kHeadDim + col0;
#pragma unroll
              for (int k = 0; k < 8; ++k) *reinterpret_cast<float2*>(dst + 8 * k) = make_float2(o[2 * k], o[2 * k + 1]);
            } else {
              __nv_bfloat16* const dst =
                  prm.out + (static_cast<int64_t>(cur.row0 + ei) * kNumQHeads + hq) * kHeadDim + col0;
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                *reinterpret_cast<__nv_bfloat162*>(dst + 8 * k) =
                    __floats2bfloat162_rn(o[2 * k] * inv, o[2 * k + 1] * inv);
              }
            }
          }
        }
      }
      if (split) {
        if (hf == 0 && lo == 0 && live) {
          const float lt = (s_lp[tl] + s_lp[tl + 8]) + (s_lp[128 + tl] + s_lp[128 + tl + 8]);
          pslot[kRows * kHeadDim + i_row * kGroup + jh] = m_ref;
          pslot[kRows * kHeadDim + kRows + i_row * kGroup + jh] = lt;
        }
        __threadfence();
        q36k::bar_sync(5, kSmThreads);
        if (tid == 0) {
          uint32_t* const cnt = prm.ctr + 32 + 2 * cur.b + cur.h;
          const uint32_t old = atomicAdd(cnt, 1u);
          if (old == static_cast<uint32_t>(cur.npieces - 1)) {  // last piece: append the stream's merge parts
            *cnt = 0;                                           // self-reset for the next launch
            const MergeCut mc = dl_merge_cut<kFew>(s_sc[kScNMerge], s_sc[kScQMax]);
            const int np = mc.rows * mc.cols;
            const uint32_t i = atomicAdd(prm.ctr + 3, static_cast<uint32_t>(np));
            __threadfence();  // releases the stream's partials (every piece's writer fenced before its count)
            for (int p = 0; p < np; ++p) {  // relaxed after the fence: release stores cost ~0.4 us each (48: +15 us)
              asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(prm.ctr + kCtrList + i + p),
                           "r"(static_cast<uint32_t>(((2 * cur.b + cur.h) << 8) + p + 1))
                           : "memory");
            }
          }
        }
      }
      cur = nxt;
    }

    // ---- merges: take (stream, part) entries from the merge list until all of this launch's are claimed (a
    // claimed entry not yet appended is waited for: its stream's last piece is in flight on another CTA).
    const MergeCut mc = dl_merge_cut<kFew>(s_sc[kScNMerge], s_sc[kScQMax]);
    const int nparts = mc.rows * mc.cols, nmerge = s_sc[kScNMerge] * nparts;
    int* const s_flag = s_sc + kScFlag;
    if (trace && tid == 0) {
      trace[8] = globaltimer();
#if Q36K_DL_TRACE_SOFTMAX
      trace[16] = static_cast<uint64_t>(sx_busy);
      trace[17] = static_cast<uint64_t>(sx_wait);
      trace[18] = static_cast<uint64_t>(sx_pages);
#endif
    }
    uint64_t t_m = 0;
    uint32_t mph = 0;  // merge ring parities
    while (true) {
      if (tid == 0) {
        int v = -1;
        const uint32_t i = atomicAdd(prm.ctr + 4, 1u);
        if (i < static_cast<uint32_t>(nmerge)) {
          uint32_t* const e = prm.ctr + kCtrList + i;
          uint32_t x;
          const uint64_t t_w = trace ? globaltimer() : 0;
#if Q36K_DL_WATCHDOG
          uint64_t wd_n = 0;
#endif
          while (true) {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(x) : "l"(e) : "memory");
            if (x) break;
            __nanosleep(100);
#if Q36K_DL_WATCHDOG
            if (++wd_n == 30000000ull) dl_wd_fire(0, 0, 36, static_cast<int>(i), nmerge);
#endif
          }
          *e = 0;  // self-reset for the next launch
          v = static_cast<int>(x) - 1;
          if (trace) {
            t_m = globaltimer();
            trace[7] += 1;
            trace[9] += t_m - t_w;
          }
        }
        *s_flag = v;
      }
      q36k::bar_sync(5, kSmThreads);
      const int v = *s_flag;
      if (v < 0) break;
      const int b = v >> 9, h = (v >> 8) & 1, p = v & 255;
      int np = 0;
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        int s0, n;
        stream_in_die(b, h, d, s0, n);
        np += pieces_in_die(s0, n, d);
      }
      const MergeSeg ms{b, h, static_cast<int>(static_cast<uint32_t>(s_qi[b]) >> 28), s_qi[b] & 0x0FFFFFFF, np,
                        p / mc.cols, mc.rows, p % mc.cols};
      if constexpr (kFew) {
        if (mc.cols > 1)
          merge_stream_wide<kRk>(prm, sm, ms, tid, trace);  // (ends with a barrier: s_flag free)
        else
          merge_stream(prm, sm, sb, ms, tid, mph, trace);
      } else {
        merge_stream(prm, sm, sb, ms, tid, mph, trace);  // (ends with a barrier: s_flag free)
      }
      if (trace && tid == 0) trace[10] += globaltimer() - t_m;
    }
  }

  // ---- teardown
  tc_fence_before();
  __syncthreads();
  if (warp == kMmaWarp) {
    tc_fence_after();
    if constexpr (kRk)
      asm volatile("tcgen05.dealloc.exclusive.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "r"(kTmemColsRk)
                   : "memory");
    else
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "r"(kTmemCols) : "memory");
  }
  if (trace && tid == 0) {
    trace[4] = globaltimer();
    trace[19] = static_cast<uint64_t>(clock64() - c_start);
  }
  if (tid == 0) {
    // The last CTA out resets the chunk queues and the merge list counters for the next launch.
    __threadfence();
    if (atomicAdd(prm.ctr + 2, 1u) == gridDim.x - 1) {
      prm.ctr[0] = 0;
      prm.ctr[1] = 0;
      prm.ctr[2] = 0;
      prm.ctr[3] = 0;
      prm.ctr[4] = 0;
    }
  }
}

// ---- Instantiations (the variants crates/q36k/src/attn/dl.rs launches) ----------------------------------------------
// <false, false, false>: FP8 decode_dl (every batch size: the FP8 path keeps the full-width merges); <false, true,
// false> / <true, true, false>: decode_dl_rk, the few-decoder form for batches small enough for a wide merge cut
// (`few` of dl.rs DecodeDlTactic); <false, false, true>: decode_dl with the FP4-V side pool (--kv-dtype fp8_k8v4pt).
#define Q36K_ATTN_DL(FEW, RK, V4)                                                                                    \
  template __global__ void attn_dl_kernel<FEW, RK, V4>(const __grid_constant__ CUtensorMap,                        \
                                                       const __grid_constant__ CUtensorMap,                        \
                                                       const __grid_constant__ CUtensorMap, const Params);
Q36K_ATTN_DL(false, false, false)
Q36K_ATTN_DL(false, true, false)
Q36K_ATTN_DL(true, true, false)
Q36K_ATTN_DL(false, false, true)
#undef Q36K_ATTN_DL

}  // namespace
