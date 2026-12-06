// RubiKV write path (launched by crates/q36k/src/attn/rk.rs, which documents the operations; layouts in
// include/q36k/attn.h): prep_rk_kernel (QK-norm / RoPE, rotation on tensor cores, window codes, prescaled queries; FP8
// image assembly of the step's imaged sequences), out_rk_kernel (output de-rotation on tensor cores, output gate,
// MXFP8 quant for o_proj) and rk_commit_kernel (after out_rk: unit encoder, prefill window page / sinks copies).
//
// Rotations (tcgen05, cta_group::2): a rotation pair (cluster of 2 CTAs) owns one (side, kv head); CTA rank nb keeps
// rows e of [128 nb, +128) of the rotation (three exact bf16 parts, R = B0 + B1 + B2) in its TMEM as its half of the A
// operand of M256 kind::f16 MMAs. Tiles of 64 head rows (bf16, K-major SW128 shared memory) are the B operand, split
// by N: CTA nb stages rows [32 nb, +32) of the tile, so each head row is loaded and normalized once per pair. D[e][row]
// fp32 in each CTA's TMEM (its 128 dims x the tile's 64 rows). Per tile 48 MMAs M256 N64 K16 issued by the leader CTA,
// for k16 step ks = 0..15 the parts 0, 1, 2, from a zero accumulator: per output element the order of the former
// mma.sync m16n8k16 kernel, whose bits tcgen05 kind::f16 reproduces (same products, alignment window and RZ per K16
// instruction; kb/rubin tcgen05-mma.md "Legacy mma.sync HMMA has the same arithmetic"; cta_group::2 and the N split
// keep every element's bits: "kind::f16 BF16: cta_group::2 is bitwise to cta_group::1", kb/rubin nbit_0903.log).
// The QK-norm / RoPE arithmetic is attn_prep.cu's (attn_prep_kernel), the gate and MXFP8 arithmetic the gemm area's
// SrcAttnGate + quant8_store; numerics of the codes as Stanley Phoong's kv_emulation.py.
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "../common/pdl.cuh"
#include "../common/ptx.cuh"
#include "../common/sincosf.cuh"
#include "../gemm/mxfp8.h"
#include "../gemm/mxfp8_device.cuh"
#include "q36k/attn.h"
#include "rk_common.cuh"

namespace {

using namespace q36k::rk;
using q36k::mxfp8::SfLayout;

constexpr int kNumQHeads = Q36K_ATTN_NUM_Q_HEADS;
constexpr int kNumKvHeads = Q36K_ATTN_NUM_KV_HEADS;
constexpr int kGroup = kNumQHeads / kNumKvHeads;
constexpr int kHeadDim = Q36K_ATTN_HEAD_DIM;
constexpr int kRotHalf = Q36K_ATTN_ROTARY_DIM / 2;
constexpr int kPageSize = Q36K_ATTN_PAGE_SIZE;
constexpr int kQkvDim = Q36K_ATTN_QKV_DIM;
constexpr int kKOffset = kNumQHeads * 2 * kHeadDim;          // 8192
constexpr int kVOffset = kKOffset + kNumKvHeads * kHeadDim;  // 8704
constexpr float kEps = 1e-6f;
constexpr float kRopeTheta = 1e7f;

// Rotation CTAs: the epilogue warps (thread = TMEM lane = output dim; warp w: dims 32 (w % 4) + lane, epilogue group
// g = w / 4: tile columns [kEpiCols g, +kEpiCols); prep: 8 warps (2 groups of 32 columns), out: 16 warps (4 groups of
// 16 columns: the out epilogue is latency bound, so twice the warps), then the producers (prep: 8 warps, 4 of the
// CTA's 32 B rows each and the row metadata of 8 tile rows; out: 4 warps, 8 B rows and the gate rows of 16 tile rows
// each), then the MMA issuer (leader CTA; idle in the peer). prep_rk_fused adds image-assembly warps (kPrepThreads,
// below).
template <bool kOut>
constexpr int kEpiWarps = kOut ? 16 : 8;
template <bool kOut>
constexpr int kProdWarps = kOut ? 4 : 8;
template <bool kOut>
constexpr int kMmaWarp = kEpiWarps<kOut> + kProdWarps<kOut>;
template <bool kOut>
constexpr int kThreads = 32 * (kMmaWarp<kOut> + 1);
constexpr int kPrepRows = 32 / kProdWarps<false>;  // B rows per prep producer warp
// prep_rk_fused_kernel (ROTFUSE22; launches that assemble images): each rotation CTA also runs kAsmWarps
// image-assembly warps (group A) from the start, and its rotation warps assemble after the rotation (group B); the
// rotation's shared memory shrinks to make room for group A's slabs (B ring 6 -> 3 stages, staging 3 -> 2 buffers,
// RoPE tables 32 -> 12 tiles; RotSmem<.., true>). 24 warps: 80 registers (7 warps x 80 x 32 per SMSP would exceed its
// 16 Ki registers). Launches without assembly (decode-only, no images) run prep_rk_kernel, the rotation alone (the
// pre-fusion kernel's code).
constexpr int kAsmWarps = 7;
template <bool kFuse>
constexpr int kPrepThreads = kThreads<false> + (kFuse ? 32 * kAsmWarps : 0);
constexpr int kSlab = Q36K_ATTN_RK_SLAB_BYTES;
// Assembly group control (per group: full / empty mbarriers and a task record per slab buffer, up to 4 buffers) and
// tables (the imaged sequences' p0, kept rows, task prefix; the prefix scan's warp sums).
constexpr int kAsmCtl = 4 * (16 + 48);
constexpr int kAsmTabs = ((3 * Q36K_ATTN_MAX_SEQS + 1 + 32) * 4 + 15) / 16 * 16;
constexpr int kTileN = 64;                  // head rows per tile (MMA N of the pair)
constexpr int kHalfN = kTileN / 2;          // rows staged by each CTA of the pair
constexpr int kDims = 128;                  // output dims per CTA (its half of M 256, TMEM lanes)
constexpr int kParts = 3;
template <bool kOut, bool kFuse = false>
constexpr int kStages = kOut ? 4 : kFuse ? 3 : 6;  // B tile ring
constexpr int kAtomBytes = kHalfN * 128;    // one SW128 K atom (64 dims) of a CTA's half tile: [32 rows][128 B]
constexpr int kActBytes = 4 * kAtomBytes;   // 16 KB
constexpr int kGateBytes = kTileN * kDims * 2;
constexpr int kStPitch = kDims + 16;        // staged output bytes per row (prep)
constexpr int kStBytes = kTileN * kStPitch;
constexpr int kPairPitch = 2 * kDims;       // out: staged bytes per row pair (interleaved)
static_assert(kTileN / 2 * kPairPitch <= kStBytes, "out staging fits a buffer");
// prep K side: RoPE tables of the CTA's first kRopeTiles tiles, filled before griddepcontrol.wait (positions are step
// metadata): a CTA's 32 rows of a tile, [64 tile + 32 nb, +32), touch at most kRopeTok tokens (9 rows per token), table
// k of tile i = token (64 tile + 32 nb) / 9 + k, lane j: (bf16(cos), bf16(sin)) of pos * inv_freq(j). Later tiles (more
// than kRopeTiles per CTA: chunks above ~10k tokens, fused above ~3.8k) use per-warp tables computed per tile.
constexpr int kRopeTok = 5;
constexpr int kTmemCols = 512;              // A: parts at columns 128 p (2 bf16 per column); D: 2 x 64 columns
constexpr int kTmemAcc = kParts * kHeadDim / 2;
// kind::f16 instruction descriptor: D f32, A / B bf16, both K-major, N 64, M 256 (cta_group::2).
constexpr uint32_t kIdesc = (1u << 4) | (1u << 7) | (1u << 10) | ((kTileN >> 3) << 17) | ((2 * kDims >> 4) << 24);

// Row of a prep tile for the epilogue: destinations of k / v rows (window page, image, sinks), token (-1: padding row),
// class: 0..7 q head of the kv head, 8 k / v row with a destination, 9 without.
struct RowMeta {
  uint8_t* dst[3];
  int t;
  int cls;
};
static_assert(sizeof(RowMeta) == 32, "row metadata");

// Shared memory of a rotation CTA (offsets from a 1024-byte aligned base): fused prep: group A's two slab buffers
// first; the B tile ring (the CTA's 32 rows), out: the gate rows of each tile (64 rows x the CTA's 128 dims), prep: row
// metadata (2 buffers of 64 rows, written by the epilogue), per-warp RoPE tables, cu_seqlens and per-warp staging of
// the raw rows (kStgBufs x kPrepRows rows of 512 B); staged outputs (2 buffers), prep: the per-tile RoPE tables;
// mbarriers, the TMEM address; fused prep: group A's control and tables. rot_setup's 24 copied rotation pieces take
// [0, 96 KiB): the ring (unfused), slab A + the ring (fused). After the rotation, [kAct, kRotEnd) is group B's.
template <bool kOut, bool kFuse = false>
struct RotSmem {
  static constexpr int S = kStages<kOut, kFuse>;
  static constexpr int kStgBufs = kFuse ? 2 : 3;  // prep producer staging buffers (copies run kStgBufs - 1 tiles ahead)
  static constexpr int kRopeTiles = kFuse ? 12 : 32;
  static constexpr int kSlabA = 0;
  static constexpr int kAct = kFuse ? 2 * kSlab : 0;
  static constexpr int kGate = kAct + S * kActBytes;
  static constexpr int kMeta = kGate + (kOut ? S * kGateBytes : 0);
  static constexpr int kCs = kMeta + (kOut ? 0 : 2 * kTileN * static_cast<int>(sizeof(RowMeta)));
  static constexpr int kCu = kCs + (kOut ? 0 : kProdWarps<false> * 2 * 32 * 8);  // RoPE tables: warps x 2 tokens
  static constexpr int kStg = kCu + (kOut ? 0 : ((Q36K_ATTN_MAX_SEQS + 1) * 4 + 15) / 16 * 16);
  static constexpr int kSt = kStg + (kOut ? 0 : kProdWarps<false> * kStgBufs * kPrepRows * 2 * kHeadDim);
  static constexpr int kRope = kSt + 2 * kStBytes;
  static constexpr int kW = kRope + (kOut ? 0 : kRopeTiles * kRopeTok * 32 * 8);  // fused: q / k norm weights + 1
  static constexpr int kBar = kW + (kFuse ? 2 * kHeadDim * 4 : 0);  // full [S], empty [S], ready [S], acc full [2],
                                                                     // acc empty [2]
  static constexpr int kTmem = kBar + 8 * (3 * S + 4);  // the TMEM address, (fused) group B's flag (+ 4: -1 unset,
                                                         // -2 skip, 1 run; asm_group), then (prep, + 8) the row-copy
                                                         // barrier
  static constexpr int kTot = kTmem + 4;
  static constexpr int kRotEnd = kTmem + 16;
  static constexpr int kCtlA = kRotEnd;
  static constexpr int kTabA = kCtlA + kAsmCtl;
  static constexpr int kBytes = kFuse ? kTabA + kAsmTabs : kRotEnd;
  // Group B after the rotation: two slabs at kAct, then its control and tables.
  static constexpr int kCtlB = kAct + 2 * kSlab;
  static constexpr int kTabB = kCtlB + kAsmCtl;
  static_assert(!kFuse || kTabB + kAsmTabs <= kTmem, "group B fits the rotation region below the TMEM address");
  static_assert(kAct % 1024 == 0, "SW128 ring");
};
// mbarriers (offsets from RotSmem::kBar). full: the stage's B rows of both CTAs (leader's barrier; 2 x kProdWarps
// arrivals), empty: the stage's MMAs (multicast commit; out: and this CTA's epilogue, the stage's gate rows), ready
// (out only): this CTA's producers wrote the stage's gate rows, acc full: the accumulator's MMAs (multicast commit),
// acc empty: both CTAs' epilogues loaded the accumulator (leader's barrier; 2 x kEpiWarps arrivals).
template <bool kOut, bool kFuse = false>
struct Bars {
  static constexpr int S = kStages<kOut, kFuse>;
  uint32_t b;
  __device__ uint32_t full(int s) const { return b + 8 * s; }
  __device__ uint32_t empty(int s) const { return b + 8 * (S + s); }
  __device__ uint32_t ready(int s) const { return b + 8 * (2 * S + s); }
  __device__ uint32_t accf(int a) const { return b + 8 * (3 * S + a); }
  __device__ uint32_t acce(int a) const { return b + 8 * (3 * S + 2 + a); }
};

__device__ __forceinline__ void load8(const __nv_bfloat16* p, float (&v)[8]) {
  uint4 raw = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void unpack8(const uint4& raw, float (&v)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ uint4 to_bf16x8(const float (&v)[8]) {
  uint4 r;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
  return r;
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(q36k::smem_u32(dst)), "l"(src) : "memory");
}

// Sequence of row t: largest b with cu[b] <= t (cu non-decreasing, t < cu[num_seqs]; cu in shared memory).
__device__ __forceinline__ int find_seq(const int32_t* cu, int num_seqs, int t) {
  int lo = 0, hi = num_seqs - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (cu[mid] <= t)
      lo = mid;
    else
      hi = mid - 1;
  }
  return lo;
}

// ---- tcgen05 helpers (rotation CTAs) --------------------------------------------------------------------------------

__device__ __forceinline__ void tc_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
// UMMA shared-memory descriptor: SW128 K-major, version 1 (sm_100 family), 8-row groups 1024 B apart.
__device__ __forceinline__ uint64_t sdesc_sw128(uint32_t addr) {
  return static_cast<uint64_t>((addr & 0x3FFFFu) >> 4) | (static_cast<uint64_t>(16 >> 4) << 16) |
         (static_cast<uint64_t>(1024 >> 4) << 32) | (1ull << 46) | (2ull << 61);
}
// D (+)= A B over the pair (cta_group::2, M 256): A (bf16) from each CTA's TMEM, B (bf16) from each CTA's shared memory
// (N split), D fp32 in each CTA's TMEM. Leader CTA, issued by the converged MMA warp with one lane chosen by
// elect.sync: from a `lane == 0` branch ptxas wraps every tcgen05 op in a per-lane loop of ~45-52 clk, above the
// 32 clk of an N 64 MMA with A in TMEM (kb/rubin tcgen05-mma.md, "Measured: commita's issue form was the limit").
__device__ __forceinline__ void umma_f16_pair(uint32_t d, uint32_t a_tmem, uint64_t b, uint32_t acc) {
  asm volatile(
      "{\n.reg .pred p, e;\nsetp.ne.b32 p, %4, 0;\nelect.sync _|e, 0xffffffff;\n"
      "@e tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p;\n}" ::"r"(d),
      "r"(a_tmem), "l"(b), "r"(kIdesc), "r"(acc)
      : "memory");
}
// Arrive on the mbarrier at the same offset in both CTAs of the pair once the leader's MMAs so far are complete
// (converged warp, elected lane).
__device__ __forceinline__ void umma_commit_pair(uint32_t bar) {
  asm volatile(
      "{\n.reg .pred e;\nelect.sync _|e, 0xffffffff;\n"
      "@e tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n}" ::"r"(
          bar),
      "h"(static_cast<uint16_t>(3))
      : "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
// The leader CTA's (rank 0) copy of shared address `a` in the cluster window.
__device__ __forceinline__ uint32_t leader_addr(uint32_t a) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(r) : "r"(a));
  return r;
}
// Cross-CTA hand-offs of a pair (kb/rubin clusters-smem-dsmem.md "Publishing operands to a 2-CTA MMA", tmem.md "2-CTA
// remote arrives"; PTX tcgen05 cross-thread pattern): arrives and waits relaxed at cluster scope. `release.cluster`
// compiles to MEMBAR.ALL.GPU + ERRBAR per arrive, `acquire.cluster` waits to CCTL.IVALL.
// TMEM hand-off (the epilogue's accumulator back to the leader's MMAs, after tcgen05.wait::ld and the
// tcgen05.fence::before_thread_sync): a relaxed cluster-scope arrive on the leader's mbarrier.
__device__ __forceinline__ void mbar_arrive_leader(uint32_t cl_bar) {
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" ::"r"(cl_bar) : "memory");
}
// Shared-memory B rows to the leader's MMAs (after the writers' fence.proxy.async.shared::cta and a warp sync): the
// documented release of local shared memory, fence.release.sync_restrict::shared::cta.cluster (MEMBAR.ALL.CTA), then
// the relaxed cluster-scope arrive.
__device__ __forceinline__ void mbar_publish_leader(uint32_t cl_bar) {
  asm volatile(
      "fence.release.sync_restrict::shared::cta.cluster;\n"
      "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" ::"r"(cl_bar)
      : "memory");
}
// Wait on an mbarrier of this CTA that the peer arrives on (relaxed at cluster scope; the MMA issuer follows it with
// tcgen05.fence::after_thread_sync). For shared-memory operands the issuer adds acquire_smem_cluster.
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n}" ::"r"(bar),
      "r"(parity)
      : "memory");
}
// PTX's acquire of local shared memory after a relaxed cluster-scope wait (the B rows the leader's MMAs read; the
// tcgen05 fences do not order the MMA's async-proxy SMEM reads). kb/ask/rubin/20261116T161607Z-Q36-KVQ-ROTFUSE2-3c49.
__device__ __forceinline__ void acquire_smem_cluster() {
  asm volatile("fence.acquire.sync_restrict::shared::cluster.cluster;" ::: "memory");
}
__device__ __forceinline__ void tmem_st32(uint32_t taddr, const uint32_t (&v)[32]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
      "{%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, "
      "%17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};" ::"r"(taddr),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]),
      "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]), "r"(v[16]), "r"(v[17]), "r"(v[18]),
      "r"(v[19]), "r"(v[20]), "r"(v[21]), "r"(v[22]), "r"(v[23]), "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]),
      "r"(v[28]), "r"(v[29]), "r"(v[30]), "r"(v[31])
      : "memory");
}
// 32 consecutive TMEM columns of this warp's 32 lanes (one lane per thread).
__device__ __forceinline__ void tmem_ld32(uint32_t taddr, uint32_t (&v)[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
        "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]), "=r"(v[16]),
        "=r"(v[17]), "=r"(v[18]), "=r"(v[19]), "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]), "=r"(v[24]),
        "=r"(v[25]), "=r"(v[26]), "=r"(v[27]), "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31])
      : "r"(taddr)
      : "memory");
}
// 16 consecutive TMEM columns of this warp's 32 lanes.
__device__ __forceinline__ void tmem_ld16(uint32_t taddr, uint32_t (&v)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
        "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15])
      : "r"(taddr)
      : "memory");
}
__device__ __forceinline__ void tmem_wait_ld() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }

// Rotation rows into TMEM. A CTA's A operand is rows [nb * 128, +128) of the kv head's three rotation parts: 48 pieces
// P = 16 p + j (part p, bytes [32 j, +32) of each 512 B row) at TMEM columns 128 p + 8 j (columns 128 p + c hold dims
// 2c, 2c + 1; lane = row). The recipe stores each piece as a 4 KiB no-swizzle K-major core-matrix image (rot_piece,
// rot_img; layout in crates/q36k/src/attn/rk.rs RkLayer): a warp's 16 B per-lane row loads read 4 whole 128 B lines
// (row-major rows touched 32 lines per load, ~1 line lookup per clock: kb/rubin tmem.md "Filling TMEM from global
// memory", rload probe 12,990 -> 2,989 clk per CTA), and the copied pieces are byte copies of the image.
// - out_rk: all 48 by __ldg + tcgen05.st, warps 0-15 (a row per thread, warp w: lane quadrant w % 4, three rounds of
//   32 columns).
// - prep_rk: pieces [0, 24) by cp.async into [0, 96 KiB) of the CTA's shared memory (piece P at 4096 P: the B tile
//   ring; prep_rk_fused: group A's slabs and the ring) and one tcgen05.cp.cta_group::2.128x256b each, issued by the
//   leader's MMA warp for both CTAs (each from its own copy);
//   pieces [24, 48) by __ldg + tcgen05.st (warp w < 16: 6 pieces of lane quadrant w % 4), all loads issued at once
//   before the barriers.
//   Bench (row-major recipe), prep_rk: 8k chunk 66.7 -> 64.7 us, 700 tokens 19.4 -> 16.7. Measured, not kept: out_rk
//   the same way (24 copies: 8k 68.2 -> 68.5, 700 tokens 13.4 -> 13.4-13.9; the copies run in the tensor pipe ahead of
//   the first MMA, and out_rk's first tile is ready sooner than prep_rk's); 28 / 36 copies (more slots, no gain), 18 /
//   30 / 42 copies (stored pieces not a multiple of 16 warps: 66.6-68.0 us); start offsets rotated per pair (64.0 ->
//   67.9 us).
constexpr int kRotPieces = kParts * 16;
constexpr int kCpPieces = 24;  // copied pieces: [0, 96 KiB) (unfused: prep's B tile ring)
static_assert(kCpPieces * 4096 == kStages<false> * kActBytes, "the unfused ring holds the copied pieces");
static_assert(kCpPieces * 4096 <= RotSmem<false, true>::kGate, "slab A + the fused ring hold the copied pieces");
constexpr int kStPerWarp = 4 * (kRotPieces - kCpPieces) / 16;
static_assert(4 * (kRotPieces - kCpPieces) % 16 == 0, "stored pieces per warp");
static_assert(kHeadDim == 2 * kDims, "two 128-row halves per kv head");

// Piece j of half nb of kv head h of a part: 4 KiB at ((2 h + nb) 16 + j) 4096; in it row r's bytes [32 j + 16 s, +16)
// at rot_img(r, s) = (r / 8) 256 + 128 s + (r % 8) 16.
__device__ __forceinline__ const uint8_t* rot_piece(const void* part, int h, int nb, int j) {
  return static_cast<const uint8_t*>(part) + static_cast<int64_t>((2 * h + nb) * 16 + j) * 4096;
}
__device__ __forceinline__ int rot_img(int r, int s) { return ((r >> 3) << 8) + (s << 7) + ((r & 7) << 4); }

// UMMA shared-memory descriptor of a no-swizzle K-major image: 16 B core-matrix rows, K-adjacent core matrices 128 B
// apart (LBO), 8-row groups 256 B apart (SBO), version 1 (sm_100 family).
__device__ __forceinline__ uint64_t sdesc_plain(uint32_t addr) {
  return static_cast<uint64_t>((addr & 0x3FFFFu) >> 4) | (static_cast<uint64_t>(128 >> 4) << 16) |
         (static_cast<uint64_t>(256 >> 4) << 32) | (1ull << 46);
}
__device__ __forceinline__ void tmem_st8(uint32_t taddr, const uint4& a, const uint4& b) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" ::"r"(taddr),
               "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w)
               : "memory");
}

// Rotation pair setup (before griddepcontrol.wait: the recipe only). prep: the rotation-row loads first (above), then
// the caller's `pre` (prep_rk_body: its step metadata loads and RoPE setup, under those loads' latency). Then
// the mbarriers (visible to the peer before the joint TMEM allocation, kb/rubin tmem.md "run the cluster barrier before
// tcgen05.alloc.cta_group::2"), 512 TMEM columns per CTA (cta_group::2, permit relinquished). prep: a cluster barrier
// once both CTAs' copied rows landed (cp.async, then the async-proxy fence), the leader's copies (committed to the
// row-copy barrier of both CTAs; the producers wait for it before reusing the ring), then the stores. Last a cluster
// barrier so the leader's first MMA sees the peer's stored rows. Returns the TMEM base.
struct RotNoPre {
  __device__ void operator()() const {}
};
template <bool kOut, bool kFuse = false, int NT = kThreads<kOut>, class Pre = RotNoPre>
__device__ __forceinline__ uint32_t rot_setup(uint8_t* sm, const void* const (&parts)[kParts], int h, int nb,
                                              const Pre& pre = Pre{}) {
  using L = RotSmem<kOut, kFuse>;
  const int warp = q36k::warp_idx_sync(), lane = threadIdx.x & 31;  // warp-uniform role index
  const auto piece = [&](int P) { return rot_piece(parts[P >> 4], h, nb, P & 15); };
  uint4 st_v[kStPerWarp][2];
  if constexpr (!kOut) {
    // Stored pieces: warp w < 16 takes units w + 16 k, k < 6 (piece kCpPieces + unit / 4, lane quadrant w % 4).
    if (warp < 16) {
#pragma unroll
      for (int k = 0; k < kStPerWarp; ++k) {
        const uint8_t* src = piece(kCpPieces + (warp + 16 * k) / 4) + rot_img(32 * (warp & 3) + lane, 0);
        st_v[k][0] = __ldg(reinterpret_cast<const uint4*>(src));
        st_v[k][1] = __ldg(reinterpret_cast<const uint4*>(src + 128));
      }
    }
    // Copied pieces: the image as is (unit u = 256 P + w: bytes [16 w, +16) of piece P at 4096 P + 16 w).
    for (int u = threadIdx.x; u < kCpPieces * 256; u += NT) cp_async16(sm + 16 * u, piece(u >> 8) + 16 * (u & 255));
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  pre();
  const Bars<kOut, kFuse> bars{q36k::smem_u32(sm + L::kBar)};
  const uint32_t cp_bar = q36k::smem_u32(sm + L::kTmem + 8);
  if (threadIdx.x == 0) {
    for (int s = 0; s < L::S; ++s) {
      q36k::mbar_init(bars.full(s), 2 * kProdWarps<kOut>);
      q36k::mbar_init(bars.empty(s), kOut ? 1 + kEpiWarps<kOut> : 1);
      q36k::mbar_init(bars.ready(s), kProdWarps<kOut>);
    }
    for (int a = 0; a < 2; ++a) {
      q36k::mbar_init(bars.accf(a), 1);
      q36k::mbar_init(bars.acce(a), 2 * kEpiWarps<kOut>);
    }
    if constexpr (!kOut) q36k::mbar_init(cp_bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_sync();
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(
                     q36k::smem_u32(sm + L::kTmem)),
                 "r"(kTmemCols)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
  if constexpr (!kOut) {
    // The thread's cp.async groups landed, visible to the async proxy, in both CTAs.
    asm volatile("cp.async.wait_all;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    tc_fence_before();
    cluster_sync();
  } else {
    tc_fence_before();
    __syncthreads();
  }
  tc_fence_after();
  const uint32_t tmem = *reinterpret_cast<volatile uint32_t*>(sm + L::kTmem);
  if constexpr (!kOut) {
    if (nb == 0 && warp == kMmaWarp<kOut>) {
      for (int P = 0; P < kCpPieces; ++P)
        asm volatile(
            "{\n.reg .pred e;\nelect.sync _|e, 0xffffffff;\n@e tcgen05.cp.cta_group::2.128x256b [%0], %1;\n}" ::"r"(
                tmem + 128 * (P >> 4) + 8 * (P & 15)),
            "l"(sdesc_plain(q36k::smem_u32(sm + 4096 * P)))
            : "memory");
      umma_commit_pair(cp_bar);
    }
    if (warp < 16) {
#pragma unroll
      for (int k = 0; k < kStPerWarp; ++k) {
        const int P = kCpPieces + (warp + 16 * k) / 4;
        tmem_st8(tmem + (static_cast<uint32_t>(32 * (warp & 3)) << 16) + 128 * (P >> 4) + 8 * (P & 15), st_v[k][0],
                 st_v[k][1]);
      }
      asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }
  } else if (warp < 16) {
    const int q = warp & 3;
#pragma unroll
    for (int k = 0; k < kParts; ++k) {
      const int j = (warp >> 2) + 4 * k, p = j >> 2, c = j & 3;  // TMEM columns [32 c, +32) of part p
      const int off = rot_img(32 * q + lane, 0);
      uint32_t v[32];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(piece(16 * p + 4 * c + (i >> 1)) + off + 128 * (i & 1)));
        v[4 * i] = w.x;
        v[4 * i + 1] = w.y;
        v[4 * i + 2] = w.z;
        v[4 * i + 3] = w.w;
      }
      tmem_st32(tmem + (static_cast<uint32_t>(32 * q) << 16) + p * (kHeadDim / 2) + 32 * c, v);
    }
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  }
  tc_fence_before();
  cluster_sync();
  tc_fence_after();
  return tmem;
}

// End of a rotation pair: every MMA was consumed by both epilogues (and no arrive targets the peer any more); free the
// TMEM columns (cta_group::2 dealloc is joint). prep_rk_fused_kernel: group A's warps arrived on this cluster barrier
// phase right after rot_setup (they wait on it at their end); no other cluster barrier may sit between rot_setup and
// rot_teardown, and group A must not arrive twice.
__device__ __forceinline__ void rot_teardown(uint32_t tmem) {
  tc_fence_before();
  cluster_sync();
  tc_fence_after();
  if ((threadIdx.x >> 5) == 0)
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(tmem), "r"(kTmemCols) : "memory");
}

// MMA issuer (leader CTA, the whole MMA warp; tcgen05 ops from an elected lane): per tile i (stage s = i % S,
// accumulator i % 2) waits for both CTAs' rows and both epilogues' release of the accumulator, issues the 48 MMAs M256
// N64 K16; the multicast commits release the stage (MMA side) and hand the accumulator to both epilogues.
template <bool kOut, bool kFuse = false>
__device__ void rot_mma(Bars<kOut, kFuse> bars, uint32_t act, uint32_t tmem, int ntiles, int gx, int G) {
  constexpr int S = kStages<kOut, kFuse>;
  for (int tile = gx, i = 0; tile < ntiles; tile += G, ++i) {
    const int s = i % S, a = i & 1;
    mbar_wait_cluster(bars.full(s), (i / S) & 1);
    acquire_smem_cluster();
    mbar_wait_cluster(bars.acce(a), ((i >> 1) & 1) ^ 1);
    __syncwarp();
    tc_fence_after();
    const uint32_t d = tmem + kTmemAcc + a * kTileN;
    const uint32_t b0 = act + s * kActBytes;
#pragma unroll
    for (int ks = 0; ks < kHeadDim / 16; ++ks) {
      const uint64_t b = sdesc_sw128(b0 + (ks >> 2) * kAtomBytes + (ks & 3) * 32);
#pragma unroll
      for (int p = 0; p < kParts; ++p) umma_f16_pair(d, tmem + p * (kHeadDim / 2) + ks * 8, b, (ks | p) != 0);
    }
    umma_commit_pair(bars.empty(s));
    umma_commit_pair(bars.accf(a));
  }
}

// Whole-warp wait: the try_wait loop lets lanes leave at different polls (the compiler does not see the loop), so the
// warp reconverges before going on (otherwise the rest runs lane group by lane group, shuffles on the slow path).
__device__ __forceinline__ void warp_wait(uint32_t bar, uint32_t parity) {
  q36k::mbar_wait(bar, parity);
  __syncwarp();
}

// Byte offset of 16-byte chunk c (dims [8c, 8c + 8)) of row r (0..31) of a CTA's SW128 K-major half tile.
__device__ __forceinline__ int act_off(int r, int c) { return (c >> 3) * kAtomBytes + r * 128 + (((c & 7) ^ (r & 7)) << 4); }

// Tile columns (rows) per epilogue warp: prep 32, out 16.
template <bool kOut>
constexpr int kEpiCols = kTileN / (kEpiWarps<kOut> / 4);

// Epilogue warp of tile i: wait for its accumulator (out: and the stage's gate rows), load the warp's kEpiCols tile
// columns (rows kEpiCols g + .., g = warp / 4) of its 32 dims, then hand the accumulator back to the leader's MMAs.
template <bool kOut, bool kFuse = false>
__device__ __forceinline__ void rot_ld_acc(Bars<kOut, kFuse> bars, uint32_t tmem, int i,
                                           uint32_t (&z)[kEpiCols<kOut>]) {
  const int warp = threadIdx.x >> 5;
  warp_wait(bars.accf(i & 1), (i >> 1) & 1);
  tc_fence_after();
  if constexpr (kOut) warp_wait(bars.ready(i % kStages<kOut>), (i / kStages<kOut>) & 1);
  const uint32_t ta =
      tmem + (static_cast<uint32_t>(32 * (warp & 3)) << 16) + kTmemAcc + (i & 1) * kTileN + kEpiCols<kOut> * (warp >> 2);
  if constexpr (kEpiCols<kOut> == 32)
    tmem_ld32(ta, z);
  else
    tmem_ld16(ta, z);
  tmem_wait_ld();
  tc_fence_before();
  __syncwarp();
  if ((threadIdx.x & 31) == 0) mbar_arrive_leader(leader_addr(bars.acce(i & 1)));
}

// ---- Compressed slab helpers (q36k/attn.h layout) -------------------------------------------------------------------

constexpr int64_t kFp8Page = 2 * kPageSize * 2 * kHeadDim;  // FP8 page (image, window page): [2 h][128][512]
constexpr int kRow = 2 * kHeadDim;                     // FP8 bytes per token and kv head
constexpr int64_t kFp8Head = static_cast<int64_t>(kPageSize) * kRow;

// s_off[i] = sum of count(i') for i' < i, s_off[n] = the total (returned); n <= Q36K_ATTN_MAX_SEQS; every thread of a
// group of NT threads (thread tid; s_warp: NT / 32 ints; sync: the group's barrier) calls.
template <int NT, class F, class Sync>
__device__ int grp_prefix(int tid, int n, F count, int* s_off, int* s_warp, Sync sync) {
  constexpr int kPer = (Q36K_ATTN_MAX_SEQS + NT - 1) / NT;
  const int lane = tid & 31, warp = tid >> 5;
  int loc[kPer], sum = 0;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int b = tid * kPer + i;
    loc[i] = b < n ? count(b) : 0;
    sum += loc[i];
  }
  // Exclusive scan of the per-thread sums: warp scans, then the warp totals.
  int incl = sum;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  if (lane == 31) s_warp[warp] = incl;
  sync();
  int base = 0;
#pragma unroll
  for (int w = 0; w < NT / 32; ++w) base += w < warp ? s_warp[w] : 0;
  if (tid == NT - 1) s_off[n] = base + incl;
  int acc = base + incl - sum;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int b = tid * kPer + i;
    if (b < n) s_off[b] = acc;
    acc += loc[i];
  }
  sync();
  return s_off[n];
}
// The same over the whole CTA (NT threads), as the pre-fusion kernel's code (routed through grp_prefix, with tid =
// threadIdx.x, it changed prep_rk's and rk_commit's code generation).
template <int NT, class F>
__device__ int seq_prefix(int n, F count, int* s_off) {
  __shared__ int s_warp[NT / 32];
  constexpr int kPer = (Q36K_ATTN_MAX_SEQS + NT - 1) / NT;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int loc[kPer], sum = 0;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int b = threadIdx.x * kPer + i;
    loc[i] = b < n ? count(b) : 0;
    sum += loc[i];
  }
  // Exclusive scan of the per-thread sums: warp scans, then the warp totals.
  int incl = sum;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  if (lane == 31) s_warp[warp] = incl;
  __syncthreads();
  int base = 0;
#pragma unroll
  for (int w = 0; w < NT / 32; ++w) base += w < warp ? s_warp[w] : 0;
  if (threadIdx.x == NT - 1) s_off[n] = base + incl;
  int acc = base + incl - sum;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int b = threadIdx.x * kPer + i;
    if (b < n) s_off[b] = acc;
    acc += loc[i];
  }
  __syncthreads();
  return s_off[n];
}

// Largest i in [0, n) with s_off[i] <= x (x < s_off[n]).
__device__ __forceinline__ int seq_of(const int* s_off, int n, int x) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (s_off[mid] <= x)
      lo = mid;
    else
      hi = mid - 1;
  }
  return lo;
}

// 16-byte vector copy of `bytes` (multiple of 16, both 16 B aligned) by NT threads: thread tid of a group, or the CTA.
template <int NT>
__device__ __forceinline__ void cta_copy(uint8_t* dst, const uint8_t* src, int64_t bytes, int tid) {
  for (int64_t i = tid; i < bytes / 16; i += NT)
    reinterpret_cast<uint4*>(dst)[i] = __ldcg(reinterpret_cast<const uint4*>(src) + i);
}
template <int NT>
__device__ __forceinline__ void cta_copy(uint8_t* dst, const uint8_t* src, int64_t bytes) {
  for (int64_t i = threadIdx.x; i < bytes / 16; i += NT)
    reinterpret_cast<uint4*>(dst)[i] = __ldcg(reinterpret_cast<const uint4*>(src) + i);
}

// Image decode: the e4m3 byte of grid(code) * 2^(scale byte - 127), kv_emulation.py's demoted window code. The power
// of two is exact for every scale byte (s = 0: 2^-127, a subnormal; any value it scales rounds to e4m3 +-0 either
// way), so g * 2^(s - 127) == ldexpf(g, s - 127) and the cvt sees the same operand.
__device__ __forceinline__ float pow2_ue8(uint32_t s) { return s ? __uint_as_float(s << 23) : 0x1p-127f; }
// Four e4m3 bytes (byte i = value i): cvt.rn.satfinite pairs (e4m3_sat per value; the x2 form puts a in the upper byte).
__device__ __forceinline__ uint32_t e4m3x4(float v0, float v1, float v2, float v3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v1), "f"(v0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v3), "f"(v2));
  return static_cast<uint32_t>(lo) | static_cast<uint32_t>(hi) << 16;
}
// Word at byte `byte` (4-aligned) of row r of a canonical plane with kb bytes per row.
__device__ __forceinline__ uint32_t canon_word(const uint8_t* plane, int r, int byte, int kb) {
  return *reinterpret_cast<const uint32_t*>(plane + canon(r, byte, kb));
}
// Codes of 16 consecutive elements: 6-bit codes at bit 6 i of the 12 bytes w[0..2] (pack6), 4-bit at nibble i (pack4).
__device__ __forceinline__ uint32_t code6(const uint32_t (&w)[3], int i) {
  const uint64_t lo = w[0] | static_cast<uint64_t>(w[1]) << 32, hi = w[1] | static_cast<uint64_t>(w[2]) << 32;
  return static_cast<uint32_t>(i < 6 ? lo >> (6 * i) : hi >> (6 * i - 32)) & 63u;
}
__device__ __forceinline__ uint32_t code4(const uint32_t (&w)[2], int i) { return (w[i >> 3] >> (4 * (i & 7))) & 15u; }
#ifndef Q36K_RK_CVT_LO
#define Q36K_RK_CVT_LO 0u  // scale bytes the packed converts decode exactly (e22 on 0720, t_rkcvt.cu: every code x
                           // scale byte; 254 / 255 differ); others: float path
#define Q36K_RK_CVT_HI 253u
#endif
// Grid values of the codes (exact): the magnitude bits as the low exponent and top mantissa bits of an fp32 (exponent
// field 0: the subnormal m * 2^-129 / 2^-127, i.e. m / 8 or m / 2 after the scaling) times 2^126, sign bit moved;
// E2M3 field E > 0: (1 + m / 8) * 2^(E - 1), E2M1: (1 + m / 2) * 2^(E - 1).
__device__ __forceinline__ float e2m3_val(uint32_t c) {
  return __uint_as_float((c & 31u) << 20 | (c & 32u) << 26) * 0x1p126f;
}
__device__ __forceinline__ float e2m1_val(uint32_t c) { return __uint_as_float((c & 7u) << 22 | (c & 8u) << 28) * 0x1p126f; }

// ---- prep_rk_kernel ---------------------------------------------------------------------------------------------------

struct PrepRkParams {
  const __nv_bfloat16* qkv;
  const __nv_bfloat16* q_w;
  const __nv_bfloat16* k_w;
  const int32_t* positions;
  const int32_t* cu;
  int num_seqs, num_decode_seqs;
  const int32_t* slots;
  const void* r[2][kParts];  // [side 0: R_k, 1: R_v][part]
  const float* rmu[2];
  const float* d8[2];
  const float* qpre;
  const int32_t* page_table;
  int64_t pt_stride;
  // Compressed storage: compressed pages, window pages, sinks; FP8 images of the sequences >= first_img.
  const uint8_t* cpages;
  uint8_t* window;
  uint8_t* sinks;
  const int32_t* win_pt;     // window page of block k of sequence b: win_pt[b * pt_stride + k] (-1: none)
  uint8_t* img;
  const int32_t* img_pt;
  int64_t img_stride;
  const int32_t* img_keep;   // [num_seqs] kept image rows (RkScratch::keep; NULL: every image fresh)
  int first_img;             // num_seqs: no images
  uint8_t* q_out;
  int num_tokens;
  int ntiles[2];             // 64-row tiles of the K side (q + k rows) and the V side
  int gemm_x[2];             // rotation CTAs per grid row (h, nb) of each side; CTAs past them assemble images
  unsigned long long* counters;
};

// Packed decode (ROTFUSE16): cvt.rn.scaled::n2::ue8m0.bf16x2.{e2m3x2, e2m1x2} gives grid(code) * 2^(s - 127) in bf16,
// exactly (every grid value has <= 4 significant bits; bf16 has fp32's exponent range), and
// cvt.rn.satfinite.e4m3x2.bf16x2 rounds that same value as the float path's cvt does: the same byte. Element i of a
// pair takes byte i of the 16-bit scale (t_rkcvt.cu: pairs with scale bytes s, s ^ 1). Scale bytes outside [kCvtLo,
// kCvtHi] (board test b8/t_rkcvt.cu: every code x scale byte) take the float path.
constexpr uint32_t kCvtLo = Q36K_RK_CVT_LO, kCvtHi = Q36K_RK_CVT_HI;
__device__ __forceinline__ bool cvt_ok(uint32_t s) { return s - kCvtLo <= kCvtHi - kCvtLo; }
__device__ __forceinline__ bool cvt_ok2(uint32_t s2) { return cvt_ok(s2 & 0xFFu) && cvt_ok(s2 >> 8 & 0xFFu); }
// Four 6-bit codes (bits [6 i, + 6) of x, i < 4) to bytes i, bits 6-7 zero (x's bits above 23 are ignored). PTX makes
// zero top bits a precondition of the e2m3x2 converts (sm_107a's F2FP ignores them, e22, but that is undocumented), so
// the result is masked (ROTFUSE24-D1-REVIEW M1).
__device__ __forceinline__ uint32_t spread6(uint32_t x) {
  uint32_t y, r;  // bit select m ? b : a as one LOP3 each (C++ masks and ORs compiled to two)
  asm("lop3.b32 %0, %1, %2, 0xFFFF0000, 0xD8;" : "=r"(y) : "r"(x), "r"(x << 4));
  asm("lop3.b32 %0, %1, %2, 0xFF00FF00, 0xD8;" : "=r"(r) : "r"(y), "r"(y << 2));
  return r & 0x3F3F3F3Fu;
}
__device__ __forceinline__ void halves(uint32_t r, uint16_t& lo, uint16_t& hi) {
  asm("mov.b32 {%0, %1}, %2;" : "=h"(lo), "=h"(hi) : "r"(r));
}
// ROTFUSE21: a word of four e4m3 bytes from two code pairs, with no glue between the converts. Bytes 0-1: the 6-bit
// codes in bytes 0-1 of a0 scaled by the bytes of s0; bytes 2-3: a1 by s1. Per pair one F2FP to bf16x2 (a register's
// 16-bit halves are .H0 / .H1 sources) and one to e4m3x2; the second's MERGE_C packs the word.
__device__ __forceinline__ uint32_t cvt6w(uint16_t a0, uint16_t s0, uint16_t a1, uint16_t s1) {
  uint32_t o;
  asm("{.reg .b32 b0, b1; .reg .b16 e0, e1;\n\t"
      "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m3x2 b0, %1, %2;\n\t"
      "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m3x2 b1, %3, %4;\n\t"
      "cvt.rn.satfinite.e4m3x2.bf16x2 e0, b0;\n\t"
      "cvt.rn.satfinite.e4m3x2.bf16x2 e1, b1;\n\t"
      "mov.b32 %0, {e0, e1};}"
      : "=r"(o) : "h"(a0), "h"(s0), "h"(a1), "h"(s1));
  return o;
}
// 4-bit codes, two per byte (low nibble first). K: the 8 codes of w scaled by s -> o0 (codes 0-3), o1 (codes 4-7).
// The bytes of w are .B0-.B3 sources of the converts (a .b8 unpack; no shifts).
__device__ __forceinline__ void cvt4k(uint32_t w, uint16_t s, uint32_t& o0, uint32_t& o1) {
  asm("{.reg .b8 a0, a1, a2, a3; .reg .b32 b0, b1, b2, b3; .reg .b16 e0, e1, e2, e3;\n\t"
      "mov.b32 {a0, a1, a2, a3}, %2;\n\t"
      "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 b0, a0, %3;\n\t"
      "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 b1, a1, %3;\n\t"
      "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 b2, a2, %3;\n\t"
      "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 b3, a3, %3;\n\t"
      "cvt.rn.satfinite.e4m3x2.bf16x2 e0, b0;\n\t"
      "cvt.rn.satfinite.e4m3x2.bf16x2 e1, b1;\n\t"
      "cvt.rn.satfinite.e4m3x2.bf16x2 e2, b2;\n\t"
      "cvt.rn.satfinite.e4m3x2.bf16x2 e3, b3;\n\t"
      "mov.b32 %0, {e0, e1};\n\t"
      "mov.b32 %1, {e2, e3};}"
      : "=r"(o0), "=r"(o1) : "r"(w), "h"(s));
}
// V: byte k of ea / eb holds a channel pair's two codes of one token (low nibble: the lower channel), scaled by the
// bytes of sa / sb -> o[k] = the four channels' e4m3 bytes of that token.
__device__ __forceinline__ void cvt4v(uint32_t ea, uint16_t sa, uint32_t eb, uint16_t sb, uint32_t (&o)[4]) {
  asm("{.reg .b8 a0, a1, a2, a3, c0, c1, c2, c3; .reg .b32 b<8>; .reg .b16 e<8>;\n\t"
      "mov.b32 {a0, a1, a2, a3}, %4;\n\t"
      "mov.b32 {c0, c1, c2, c3}, %6;\n\t"
      "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 b0, a0, %5;\n\t"
      "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 b1, c0, %7;\n\t"
      "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 b2, a1, %5;\n\t"
      "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 b3, c1, %7;\n\t"
      "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 b4, a2, %5;\n\t"
      "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 b5, c2, %7;\n\t"
      "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 b6, a3, %5;\n\t"
      "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 b7, c3, %7;\n\t"
      "cvt.rn.satfinite.e4m3x2.bf16x2 e0, b0;\n\t"
      "cvt.rn.satfinite.e4m3x2.bf16x2 e1, b1;\n\t"
      "cvt.rn.satfinite.e4m3x2.bf16x2 e2, b2;\n\t"
      "cvt.rn.satfinite.e4m3x2.bf16x2 e3, b3;\n\t"
      "cvt.rn.satfinite.e4m3x2.bf16x2 e4, b4;\n\t"
      "cvt.rn.satfinite.e4m3x2.bf16x2 e5, b5;\n\t"
      "cvt.rn.satfinite.e4m3x2.bf16x2 e6, b6;\n\t"
      "cvt.rn.satfinite.e4m3x2.bf16x2 e7, b7;\n\t"
      "mov.b32 %0, {e0, e1};\n\t"
      "mov.b32 %1, {e2, e3};\n\t"
      "mov.b32 %2, {e4, e5};\n\t"
      "mov.b32 %3, {e6, e7};}"
      : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3])
      : "r"(ea), "h"(sa), "r"(eb), "h"(sb));
}

// Float path of one decode item (a scale byte outside [kCvtLo, kCvtHi]; the reference the packed paths match). kind
// 0 / 1: K E2M3 / E2M1 dims [64 b, +64) of row a; 2 / 3: V fp6 / fp4 channels [4 a, +4) x tokens [16 b, +16).
__device__ __noinline__ void decode_item_float(const uint8_t* slab, uint8_t* dst, int kind, int a, int b) {
  if (kind < 2) {
    const int t = a;
#pragma unroll 1
    for (int c = 4 * b; c < 4 * b + 4; ++c) {  // dims [16 c, +16) of the K half
      uint32_t o[4];
      if (kind == 0) {
        const uint8_t* pl = slab + Q36K_ATTN_RK_SLAB_KF;
        const uint32_t w[3] = {canon_word(pl, t, 12 * c, 96), canon_word(pl, t, 12 * c + 4, 96),
                               canon_word(pl, t, 12 * c + 8, 96)};
        const float sc = pow2_ue8(slab[Q36K_ATTN_RK_SLAB_KX + scale_img(t, c >> 1)]);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          o[j] = e4m3x4(e2m3_val(code6(w, 4 * j)) * sc, e2m3_val(code6(w, 4 * j + 1)) * sc,
                        e2m3_val(code6(w, 4 * j + 2)) * sc, e2m3_val(code6(w, 4 * j + 3)) * sc);
      } else {
        const uint8_t* pl = slab + Q36K_ATTN_RK_SLAB_KC;
        const uint32_t w[2] = {canon_word(pl, t, 8 * c, 64), canon_word(pl, t, 8 * c + 4, 64)};
        const float sc = pow2_ue8(slab[Q36K_ATTN_RK_SLAB_KS + scale_img(t, c >> 1)]);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          o[j] = e4m3x4(e2m1_val(code4(w, 4 * j)) * sc, e2m1_val(code4(w, 4 * j + 1)) * sc,
                        e2m1_val(code4(w, 4 * j + 2)) * sc, e2m1_val(code4(w, 4 * j + 3)) * sc);
      }
      *reinterpret_cast<uint4*>(dst + t * kRow + 128 * kind + 16 * c) = make_uint4(o[0], o[1], o[2], o[3]);
    }
    return;
  }
  const int q = a, g = b, fp4 = kind == 3;
  uint32_t w6[4][3], w4[4][2];
  float sc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int e = 4 * q + j;
    if (!fp4) {
      const uint8_t* pl = slab + Q36K_ATTN_RK_SLAB_VF;
#pragma unroll
      for (int x = 0; x < 3; ++x) w6[j][x] = canon_word(pl, e, 12 * g + 4 * x, 96);
      sc[j] = pow2_ue8(slab[Q36K_ATTN_RK_SLAB_VX + scale_img(e, g >> 1)]);
    } else {
      const uint8_t* pl = slab + Q36K_ATTN_RK_SLAB_VC;
#pragma unroll
      for (int x = 0; x < 2; ++x) w4[j][x] = canon_word(pl, e, 8 * g + 4 * x, 64);
      sc[j] = pow2_ue8(slab[Q36K_ATTN_RK_SLAB_VY + scale_img(e, g >> 1)]);
    }
  }
  uint8_t* out = dst + 16 * g * kRow + kHeadDim + 128 * fp4 + 4 * q;
#pragma unroll 1
  for (int i = 0; i < 16; ++i) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = (fp4 ? e2m1_val(code4(w4[j], i)) : e2m3_val(code6(w6[j], i))) * sc[j];
    *reinterpret_cast<uint32_t*>(out + i * kRow) = e4m3x4(v[0], v[1], v[2], v[3]);
  }
}

// 32 image bytes (one whole sector) from one lane: st.global.v8.b32 (STG.E.ENL2.256). A pair of 16 B stores per sector
// (STG.128) writes half sectors: into cold image lines L2 then reads the destination from HBM, and board-wide the
// stores cost ~1.4x (kb/rubin memory-hbm-l2.md "Store pattern"). Same bytes either way. p: global memory (the image
// scratch), 32 B aligned.
__device__ __forceinline__ void st_sector(uint8_t* p, const uint32_t* w) {
  asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" ::"l"(p), "r"(w[0]), "r"(w[1]), "r"(w[2]),
               "r"(w[3]), "r"(w[4]), "r"(w[5]), "r"(w[6]), "r"(w[7])
               : "memory");
}

// Decode items (ROTFUSE21), 64 values each. K: dims [64 hh, +64) of one row t (16 lanes walk 16 rows: the 16 B code
// chunks of 8 consecutive rows fill one 128 B core matrix, conflict-free; 3 / 2 LDS.128, one LDS.U16 of the two scale
// bytes, 2 whole-sector 32 B stores). Item i of the task's 2 nr: t = mx0 + (i & 15) + 16 (i >> 5), hh = (i >> 4) & 1.
__device__ __forceinline__ void decode_k6(const uint8_t* slab, uint8_t* dst, int mx0, int i) {
  const int t = mx0 + (i & 15) + 16 * (i >> 5), hh = i >> 4 & 1;
  const uint32_t s2 = *reinterpret_cast<const uint16_t*>(slab + Q36K_ATTN_RK_SLAB_KX + scale_img(t, 2 * hh));
  if (!cvt_ok2(s2)) return decode_item_float(slab, dst, 0, t, hh);
  const uint8_t* src = slab + Q36K_ATTN_RK_SLAB_KF + (t >> 3) * 768 + hh * 384 + (t & 7) * 16;  // canon(t, 48 hh, 96)
  uint32_t w[12];
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const uint4 u = *reinterpret_cast<const uint4*>(src + 128 * c);
    w[4 * c] = u.x, w[4 * c + 1] = u.y, w[4 * c + 2] = u.z, w[4 * c + 3] = u.w;
  }
  const uint16_t sl = __byte_perm(s2, 0, 0x0000), sh = __byte_perm(s2, 0, 0x1111);  // dims [0, 32) / [32, 64)
  uint32_t o[16];
#pragma unroll
  for (int m = 0; m < 4; ++m) {  // codes [16 m, +16): bits [96 m, +96) of the 48 code bytes
    const uint32_t x[4] = {w[3 * m], __funnelshift_r(w[3 * m], w[3 * m + 1], 24),
                           __funnelshift_r(w[3 * m + 1], w[3 * m + 2], 16), w[3 * m + 2] >> 8};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      uint16_t lo, hi;
      halves(spread6(x[r]), lo, hi);
      o[4 * m + r] = cvt6w(lo, m < 2 ? sl : sh, hi, m < 2 ? sl : sh);
    }
  }
  uint8_t* out = dst + t * kRow + 64 * hh;  // 32 B aligned: the image scratch is (rk.rs), offsets are 64 B multiples
  st_sector(out, o);
  st_sector(out + 32, o + 8);
}
__device__ __forceinline__ void decode_k4(const uint8_t* slab, uint8_t* dst, int mx0, int i) {
  const int t = mx0 + (i & 15) + 16 * (i >> 5), hh = i >> 4 & 1;
  const uint32_t s2 = *reinterpret_cast<const uint16_t*>(slab + Q36K_ATTN_RK_SLAB_KS + scale_img(t, 2 * hh));
  if (!cvt_ok2(s2)) return decode_item_float(slab, dst, 1, t, hh);
  const uint8_t* src = slab + Q36K_ATTN_RK_SLAB_KC + (t >> 3) * 512 + hh * 256 + (t & 7) * 16;  // canon(t, 32 hh, 64)
  const uint4 u0 = *reinterpret_cast<const uint4*>(src), u1 = *reinterpret_cast<const uint4*>(src + 128);
  const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
  const uint16_t sl = __byte_perm(s2, 0, 0x0000), sh = __byte_perm(s2, 0, 0x1111);
  uint32_t o[16];
#pragma unroll
  for (int j = 0; j < 8; ++j) cvt4k(w[j], j < 4 ? sl : sh, o[2 * j], o[2 * j + 1]);
  uint8_t* out = dst + t * kRow + 128 + 64 * hh;
  st_sector(out, o);
  st_sector(out + 32, o + 8);
}
// V: channels [4 q, +4) of one half (fp6 / fp4) x tokens [16 g, +16), stored as 16 rows of 4 B (32 B runs per warp
// store). Channel pairs share a convert (one scale byte per element), so the converts emit token-major bytes and no
// byte transpose is needed. Slot j holds channel 4 q + (j ^ x), x = (q >> 1) & 1: the lanes' code loads then hit 4 of
// the 8 rows of a canonical core matrix rather than 2 (2-way bank conflicts, was 4-way). Item v of the task's
// 128 ceil(ng / 4): lane l = v & 31, q = (l & 7) | ((v >> 5) & 3) << 3, g = mx0 / 16 + (l >> 3) + 4 (v >> 7) (< mx1 / 16).
template <bool kFp4>
__device__ __forceinline__ void decode_v(const uint8_t* slab, uint8_t* dst, int mx0, int ng, int v) {
  const int l = v & 31, q = (l & 7) | (v >> 5 & 3) << 3, gi = (l >> 3) + 4 * (v >> 7);
  if (gi >= ng) return;
  const int g = mx0 / 16 + gi, x = q >> 1 & 1;
  // Slot j's scale byte: scale_img(e, g >> 1) with e & 31 = 4 (q & 7) + (j ^ x), e >> 5 = q >> 3. Slot j's offsets
  // (scale and canonical row) are base + 16 (j ^ x) = (base + 16 x) + 16 j - (j & 1) 32 x.
  const uint8_t* sp = slab + (kFp4 ? Q36K_ATTN_RK_SLAB_VY : Q36K_ATTN_RK_SLAB_VX) + 64 * (q & 7) + 4 * (q >> 3) +
                      (g >> 1) + 16 * x;
  const uint32_t sb0 = sp[0], sb1 = sp[16 - 32 * x], sb2 = sp[32], sb3 = sp[48 - 32 * x];
  if (!(cvt_ok(sb0) && cvt_ok(sb1) && cvt_ok(sb2) && cvt_ok(sb3)))
    return decode_item_float(slab, dst, kFp4 ? 3 : 2, q, g);
  // Scale pairs in channel order: channel 4 q + 2 p in byte 0, 4 q + 2 p + 1 in byte 1.
  const uint32_t sel = x ? 0x0004u : 0x0040u;
  const uint16_t s01 = __byte_perm(sb0, sb1, sel), s23 = __byte_perm(sb2, sb3, sel);
  uint8_t* out = dst + 16 * g * kRow + kHeadDim + (kFp4 ? 128 : 0) + 4 * q;
  if constexpr (!kFp4) {
    const uint8_t* rp = slab + Q36K_ATTN_RK_SLAB_VF + ((q >> 1) * 768 + (q & 1) * 64 + 16 * x);
    int col[3];  // canon(e, 12 g + 4 y, 96) minus the row part
#pragma unroll
    for (int y = 0; y < 3; ++y) {
      const int k = 12 * g + 4 * y;
      col[y] = (k >> 4) * 128 + (k & 15);
    }
    uint32_t r[4][4];  // [slot][token quad k]: bytes = the slot's codes of tokens 4 k .. 4 k + 3
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint8_t* p = rp + 16 * j - (j & 1) * 32 * x;
      uint32_t w[3];
#pragma unroll
      for (int y = 0; y < 3; ++y) w[y] = *reinterpret_cast<const uint32_t*>(p + col[y]);
      r[j][0] = spread6(w[0]);
      r[j][1] = spread6(__funnelshift_r(w[0], w[1], 24));
      r[j][2] = spread6(__funnelshift_r(w[1], w[2], 16));
      r[j][3] = spread6(w[2] >> 8);
    }
    // Code pairs [lower channel, upper channel] of tokens 4 k, 4 k + 1 (sel_lo) and 4 k + 2, 4 k + 3 (sel_hi).
    const uint32_t sel_lo = x ? 0x1504u : 0x5140u, sel_hi = x ? 0x3726u : 0x7362u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      uint16_t a0, a1, b0, b1, c0, c1, d0, d1;
      halves(__byte_perm(r[0][k], r[1][k], sel_lo), a0, a1);
      halves(__byte_perm(r[0][k], r[1][k], sel_hi), b0, b1);
      halves(__byte_perm(r[2][k], r[3][k], sel_lo), c0, c1);
      halves(__byte_perm(r[2][k], r[3][k], sel_hi), d0, d1);
      *reinterpret_cast<uint32_t*>(out + (4 * k) * kRow) = cvt6w(a0, s01, c0, s23);
      *reinterpret_cast<uint32_t*>(out + (4 * k + 1) * kRow) = cvt6w(a1, s01, c1, s23);
      *reinterpret_cast<uint32_t*>(out + (4 * k + 2) * kRow) = cvt6w(b0, s01, d0, s23);
      *reinterpret_cast<uint32_t*>(out + (4 * k + 3) * kRow) = cvt6w(b1, s01, d1, s23);
    }
  } else {
    const uint8_t* rp = slab + Q36K_ATTN_RK_SLAB_VC + ((q >> 1) * 512 + (q & 1) * 64 + 16 * x);
    const int col = (g >> 1) * 128 + (g & 1) * 8;  // canon(e, 8 g, 64) minus the row part: 8 B inside one chunk
    uint2 w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) w[j] = *reinterpret_cast<const uint2*>(rp + 16 * j - (j & 1) * 32 * x + col);
    uint2 c[4];  // slots back to channel order (x swaps each pair's slots)
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      c[j] = x ? w[j + 1] : w[j];
      c[j + 1] = x ? w[j] : w[j + 1];
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {  // tokens [8 h, +8)
      const uint32_t a0 = h ? c[0].y : c[0].x, a1 = h ? c[1].y : c[1].x;
      const uint32_t a2 = h ? c[2].y : c[2].x, a3 = h ? c[3].y : c[3].x;
      // byte k: lower channel's code | upper channel's << 4, of token 8 h + 2 k (e) / 8 h + 2 k + 1 (o)
      const uint32_t e01 = (a0 & 0x0F0F0F0Fu) | (a1 << 4 & 0xF0F0F0F0u), o01 = (a0 >> 4 & 0x0F0F0F0Fu) | (a1 & 0xF0F0F0F0u);
      const uint32_t e23 = (a2 & 0x0F0F0F0Fu) | (a3 << 4 & 0xF0F0F0F0u), o23 = (a2 >> 4 & 0x0F0F0F0Fu) | (a3 & 0xF0F0F0F0u);
      uint32_t oe[4], oo[4];
      cvt4v(e01, s01, e23, s23, oe);
      cvt4v(o01, s01, o23, s23, oo);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        *reinterpret_cast<uint32_t*>(out + (8 * h + 2 * k) * kRow) = oe[k];
        *reinterpret_cast<uint32_t*>(out + (8 * h + 2 * k + 1) * kRow) = oo[k];
      }
    }
  }
}

// Decode rows [mx0, mx1) of a staged slab into the image rows at dst (row stride 512 B): one index space of 64-value
// items, V fp6 | K E2M3 | K E2M1 | V fp4, strided over the NT threads of a group (thread tid; a multiple of 32). For
// NT 512 / 544 a thread's items tid and tid + NT pair a heavier V fp6 / K E2M3 item with a lighter K E2M1 / V fp4
// one. Segment bounds are multiples of 32: a warp runs one kind per item.
// mx0 and mx1 must be multiples of 16 (the K index maps 16 rows per group; other bounds drop or misplace rows):
// callers pass kSink (16), block bounds (128), wstart(p) (a multiple of kUnit = 64) or a kept image's kw (a
// previous wstart).
template <int NT>
__device__ void decode_slab(const uint8_t* slab, uint8_t* dst, int mx0, int mx1, int tid) {
  static_assert(NT % 32 == 0, "whole warps");
  const int nr = mx1 - mx0, ng = nr / 16, nv = 128 * ((ng + 3) / 4), nk = 2 * nr;
  for (int it = tid; it < 2 * (nv + nk); it += NT) {
    if (it < nv)
      decode_v<false>(slab, dst, mx0, ng, it);
    else if (it < nv + nk)
      decode_k6(slab, dst, mx0, it - nv);
    else if (it < nv + 2 * nk)
      decode_k4(slab, dst, mx0, it - nv - nk);
    else
      decode_v<true>(slab, dst, mx0, ng, it - nv - 2 * nk);
  }
}

constexpr int kAsmBufs = 4;

// Image assembly (prep_rk_fused_kernel: launches that assemble images): tasks (imaged sequence b, block k <
// ceil(p0 / 128), kv head h) fill image rows [0, min(128, p0 - 128 k)) of block k: positions < 16 from the sinks and
// [16, ws) decoded from the compressed page when ws > 0, [ws, p0) from the block's window page. A kept image (kKeep,
// img_keep[b] = kw >= 0: rows [0, kw) hold their decoded keys and [kw, p0) the window rows, from the sequence's
// previous chunk in this layer) only decodes rows [kw, ws) (blocks kw / 128 ..). The tasks run in groups: an
// assembly-only CTA (all its warps), group A of a rotation CTA (its kAsmWarps extra warps, from the start) and group B
// (the rotation warps, after rot_teardown). A group's last warp fetches: it takes a task, reads its page ids, writes
// the task record of a free slab buffer and copies the 43 KB slab with one cp.async.bulk (complete_tx on the buffer's
// full barrier); the other warps decode the buffer's rows and copy the sink / window rows, then release the buffer
// (empty barrier, a warp each). The decode warps never wait for each other. The sequences' p0 / kw are read once per
// group (grp_prefix).
// Tasks: assembly-only CTAs and A groups start with one static task each (CTA x: task x; no claim on the start-up
// path), then every group claims from g_asm_ticket. A group A (slow: 6 decode warps beside the rotation) stops claiming
// once fewer than Q36K_RK_ASM_RESERVE tasks per CTA of the grid are unclaimed, so it holds no tail. The last of the
// launch's groups to finish claiming (A and B per rotation CTA, one per assembly-only CTA: gridDim.x + 2 x rotation
// pairs, counted on the device) resets both counters for the next launch, whose groups claim only after its PDL wait.
// The counters are module globals: at most one prep_rk_fused_kernel may run at a time per CUDA context. The engine
// guarantees it: prep_rk runs on its lane's main stream, and RubiKV storage formats refuse the prefill overlap lane and
// --mixed-attn-fork (q36-model executor.rs, Executor::new), the only second lanes (crate::attn::prep_rk # Safety).
constexpr int kAsmSmemF = 1024 + kAsmBufs * kSlab + kAsmCtl + kAsmTabs;  // assembly-only CTA (+ alignment slack)
constexpr int kBarB = 3, kBarA = 4, kBarAsm = 5;  // named barriers (1, 2: the prep epilogue halves)
#ifndef Q36K_RK_ASM_RESERVE
#define Q36K_RK_ASM_RESERVE 2
#endif
__device__ unsigned int g_asm_ticket, g_asm_done;
struct AsmRec {
  uint8_t* dst;          // the block's image rows
  const uint8_t* sink;   // sink rows [0, nsink) (nullptr: none)
  const uint8_t* win;    // window rows [r0, rows), from row r0 (nullptr: none)
  int mx0, mx1, nsink, r0, rows, end;
};
static_assert(sizeof(AsmRec) == 48 && kAsmBufs * (16 + sizeof(AsmRec)) <= kAsmCtl, "assembly control");

// A group's count of the launch's finished groups. Last-block pattern: the group's claims are ordered before its done
// count, and every group's claims before the last group's resets (relaxed RMWs to two addresses are not ordered for
// other threads without the fences).
__device__ __forceinline__ void asm_count_done(int ngroups) {
  __threadfence();
  if (atomicAdd(&g_asm_done, 1u) == static_cast<unsigned>(ngroups - 1)) {
    __threadfence();
    atomicExch(&g_asm_ticket, 0u);
    atomicExch(&g_asm_done, 0u);
  }
}

// Group of NT threads (thread tid; the last warp fetches), kBufs slab buffers at `slabs`, control `ctl`, tables `tabs`;
// first: its static first task (-1: none), nstatic: static tasks of the launch, ngroups: groups of the launch;
// ready_bar (nonzero): wait for it (parity 0) before the first slab copy. tot (rotation CTAs: a shared word, -1 before
// group A starts): group A decides there, after its prefix, whether its CTA's group B can ever claim. When the launch
// has no more tasks than static first tasks (total <= nstatic: every claim fails; e.g. kept images continued by their
// next chunk, a few blocks to decode), A counts B as done right away (off the critical path, beside the rotation) and
// stores -2; group B (kBar == kBarB) then returns at once after the rotation, without a barrier setup, prefix or global
// access. Otherwise A stores 1 and B runs as before. B makes no claim in the first case either way, so the same tasks
// run, by the same groups.
template <bool kKeep, int NT, int kBufs, int kBar, bool kSlow>
__device__ void asm_group(const PrepRkParams& p, int tid, uint8_t* slabs, uint8_t* ctl, int* tabs, int first,
                          int nstatic, int ngroups, uint32_t ready_bar, int* tot) {
  constexpr int kDec = NT - 32;  // decode threads
  const int n = p.num_seqs - p.first_img;
  if (n <= 0) return;  // uniform over the launch: no group claims, none counts
  if constexpr (kBar == kBarB) {
    const volatile int* const vt = tot;
    int t;
    while ((t = vt[0]) == -1) {
    }
    if (t == -2) return;
  }
  int* const s_p0 = tabs;
  int* const s_kw = tabs + Q36K_ATTN_MAX_SEQS;
  int* const s_off = tabs + 2 * Q36K_ATTN_MAX_SEQS;
  int* const s_warp = s_off + Q36K_ATTN_MAX_SEQS + 1;
  const uint32_t full0 = q36k::smem_u32(ctl), empty0 = full0 + 8 * kBufs;
  AsmRec* const rec = reinterpret_cast<AsmRec*>(ctl + 16 * kBufs);
  if (tid == kDec) {
    for (int b = 0; b < kBufs; ++b) {
      q36k::mbar_init(full0 + 8 * b, 1);
      q36k::mbar_init(empty0 + 8 * b, kDec / 32);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const int total = grp_prefix<NT>(tid, n, [&](int i) {
    const int p0 = __ldcg(p.positions + __ldcg(p.cu + p.first_img + i));
    s_p0[i] = p0;
    const int nb = (p0 + kPageSize - 1) / kPageSize;
    if constexpr (!kKeep) return 2 * nb;
    const int kw = p.img_keep ? __ldcg(p.img_keep + p.first_img + i) : -1;
    s_kw[i] = kw;
    if (kw < 0) return 2 * nb;
    return 2 * max((wstart(p0) + kPageSize - 1) / kPageSize - kw / kPageSize, 0);
  }, s_off, s_warp, [] { q36k::bar_sync(kBar, NT); });
  if constexpr (kBar == kBarA) {
    if (tid == 0) {
      if (total <= nstatic) asm_count_done(ngroups);  // group B's count (it cannot claim)
      *static_cast<volatile int*>(tot) = total <= nstatic ? -2 : 1;
    }
  }
  if (tid >= kDec) {
    if (tid > kDec) return;
    // Fetch thread. Claims a task only once a buffer is free for it.
    const int reserve = Q36K_RK_ASM_RESERVE * static_cast<int>(gridDim.x);
    auto claim = [&]() {
      if constexpr (kSlow) {
        if (nstatic + static_cast<int>(__ldcg(&g_asm_ticket)) + reserve >= total) return total;
      }
      const int t = nstatic + static_cast<int>(atomicAdd(&g_asm_ticket, 1u));
      return t < total ? t : total;
    };
    if (ready_bar) q36k::mbar_wait(ready_bar, 0);
    for (int j = 0;; ++j) {
      const int b = j % kBufs;
      if (j >= kBufs) q36k::mbar_wait(empty0 + 8 * b, ((j / kBufs) & 1) ^ 1);
      const int task = j == 0 && first >= 0 ? min(first, total) : claim();
      AsmRec& r = rec[b];
      if (task >= total) {
        r.end = 1;
        q36k::mbar_arrive(full0 + 8 * b);
        break;
      }
      const int i = seq_of(s_off, n, task), kw = kKeep ? s_kw[i] : -1, p0 = s_p0[i];
      const int bq = p.first_img + i, h = (task - s_off[i]) & 1, ws = wstart(p0);
      const int k = (kKeep ? max(kw, 0) / kPageSize : 0) + ((task - s_off[i]) >> 1);
      const int rows = min(kPageSize, p0 - k * kPageSize), r0 = max(ws - k * kPageSize, 0);
      int mx0 = k == 0 ? kSink : 0;
      if constexpr (kKeep) mx0 = max(mx0, kw - k * kPageSize);
      const int mx1 = min(r0, rows);
      const bool fresh = !kKeep || kw < 0, dec = mx1 > mx0, snk = fresh && ws > 0 && k == 0, win = fresh && rows > r0;
      // The task's page ids: compressed page (rows to decode), image page, slot (sinks), window page (window rows).
      const int page = dec ? __ldcg(p.page_table + bq * p.pt_stride + k) : 0;
      const int ipg = __ldcg(p.img_pt + bq * p.img_stride + k);
      const int slot = snk ? __ldcg(p.slots + bq) : 0;
      const int wpg = win ? __ldcg(p.win_pt + bq * p.pt_stride + k) : 0;
      r.dst = p.img + (static_cast<int64_t>(ipg) * kNumKvHeads + h) * kFp8Head;
      r.sink = snk ? p.sinks + (static_cast<int64_t>(slot) * kNumKvHeads + h) * kSink * kRow : nullptr;
      r.win = win ? p.window + (static_cast<int64_t>(wpg) * kNumKvHeads + h) * kFp8Head + r0 * kRow : nullptr;
      r.mx0 = mx0;
      r.mx1 = mx1;
      r.nsink = min(kSink, rows);
      r.r0 = r0;
      r.rows = rows;
      r.end = 0;
      if (dec) {
        q36k::mbar_arrive_tx(full0 + 8 * b, kSlab);
        q36k::bulk_load(q36k::smem_u32(slabs + b * kSlab),
                        p.cpages + static_cast<int64_t>(page) * Q36K_ATTN_RK_PAGE_BYTES + h * kSlab, kSlab,
                        full0 + 8 * b);
      } else {
        q36k::mbar_arrive(full0 + 8 * b);
      }
    }
    asm_count_done(ngroups);
    return;
  }
  const int lane = tid & 31;
  for (int j = 0;; ++j) {
    const int b = j % kBufs;
    warp_wait(full0 + 8 * b, (j / kBufs) & 1);
    // The record's fields are read where used (volatile), and the thread index is re-read per task (volatile asm):
    // held across decode_slab, the fields and decode_slab's per-thread address terms (hoisted out of the task loop)
    // spilled at 80 registers.
    const volatile AsmRec& r = rec[b];
    if (r.end) break;
    uint32_t tx;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tx));
    const int tt = static_cast<int>(tx) - (static_cast<int>(threadIdx.x) - tid);
    if (r.mx1 > r.mx0) decode_slab<kDec>(slabs + b * kSlab, r.dst, r.mx0, r.mx1, tt);
    if (const uint8_t* s = r.sink) cta_copy<kDec>(r.dst, s, r.nsink * kRow, tid);
    if (const uint8_t* w = r.win)
      cta_copy<kDec>(r.dst + r.r0 * kRow, w, static_cast<int64_t>(r.rows - r.r0) * kRow, tid);
    __syncwarp();
    if (lane == 0) q36k::mbar_arrive(empty0 + 8 * b);
  }
}

// Row m of a tile of side `side`: token t and kind (0..7: q head 8h + kind, 8: k, 9: v).
__device__ __forceinline__ void row_of(int side, int m, int& t, int& kind) {
  if (side == 0) {
    t = m / (kGroup + 1);
    kind = m % (kGroup + 1);
  } else {
    t = m;
    kind = kGroup + 1;
  }
}

// The producer's rows (landed: the caller waited for their group) to the MMA.
__device__ __forceinline__ void publish_rows() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // generic-proxy rows -> the MMA (async proxy)
  __syncwarp();
}

// RoPE tables of the tokens of a producer warp's kPrepRows rows (9 rows per token: at most 2; token t_first + k in
// table k), lane j: (bf16(cos), bf16(sin)) of pos * inv_freq(j), as the former kernel's per-tile tables
// (attn_prep_kernel's arithmetic). Row i's token and position are lane i's my_t / my_pos (-1: no row).
__device__ __noinline__ void rope_tables(float2* cs, int my_t, int my_pos, int m0, float inv_freq, int lane) {
  const int t_first = __shfl_sync(0xffffffffu, my_t, 0);
  __syncwarp();
#pragma unroll 1
  for (int k = 0; k < 2; ++k) {
    const int i = max((t_first + k) * (kGroup + 1) - m0, 0);  // first row of token t_first + k
    if (i >= kPrepRows || __shfl_sync(0xffffffffu, my_t, i) != t_first + k) break;
    float s, c;
    q36k::sincosf_nofp64(static_cast<float>(__shfl_sync(0xffffffffu, my_pos, i)) * inv_freq, &s, &c);
    cs[32 * k + lane] = make_float2(q36k::bf16_round(c), q36k::bf16_round(s));
  }
  __syncwarp();
}

// Metadata of row m of side `side` for the epilogue (the former kernel's s_t / s_dst): token (-1: past the rows), class;
// k / v rows of valid tokens get their window code destinations: decode rows their block's window page (+ the sinks
// below position 16), rows of imaged sequences their image. Offsets include this CTA's output half nb.
__device__ __forceinline__ RowMeta row_meta(const PrepRkParams& p, int side, int h, int nb, int m, int n_valid,
                                           const int32_t* s_cu) {
  const int nrows = side == 0 ? p.num_tokens * (kGroup + 1) : p.num_tokens;
  RowMeta rm{{nullptr, nullptr, nullptr}, -1, 0};
  if (m < nrows) {
    int t, kind;
    row_of(side, m, t, kind);
    rm.t = t;
    rm.cls = kind < kGroup ? kind : kGroup + 1;
    if (kind >= kGroup && t < n_valid) {
      const int b = find_seq(s_cu, p.num_seqs, t);
      const int pos = __ldcg(p.positions + t);
      const int64_t off = (h * kPageSize + pos % kPageSize) * kRow + (kind == kGroup ? 0 : kHeadDim) + nb * kDims;
      if (b < p.num_decode_seqs) {
        const int slot = __ldcg(p.slots + b);
        rm.dst[0] = p.window +
                    static_cast<int64_t>(__ldcg(p.win_pt + static_cast<int64_t>(b) * p.pt_stride + pos / kPageSize)) *
                        kFp8Page + off;
        if (pos < kSink)
          rm.dst[2] = p.sinks + ((static_cast<int64_t>(slot) * kNumKvHeads + h) * kSink + pos) * kRow +
                      (kind == kGroup ? 0 : kHeadDim) + nb * kDims;
      }
      if (b >= p.first_img)
        rm.dst[1] = p.img + __ldcg(p.img_pt + b * p.img_stride + pos / kPageSize) * kFp8Page + off;
      if (rm.dst[0] || rm.dst[1]) rm.cls = kGroup;
    }
  }
  return rm;
}

// A prep producer warp's share of tile `tile`, issued one tile ahead of its processing: copies of its kPrepRows B rows
// (rows 32 nb + kPrepRows pw + i of the tile, 512 B each) into its staging buffer (cp.async, one commit group; rows
// past the matrix zero), and in registers, lanes < kPrepRows, the token and position of B row i = lane (RoPE).
struct ProdMeta {
  int my_t, my_pos;
};
// kRoll (fused kernel): the rows one per iteration (rolled; e120: the producer's first tile is cold instruction fetch,
// so its code size is its latency), the same copies.
template <bool kRoll>
__device__ __forceinline__ void prep_issue(const PrepRkParams& p, ProdMeta& pm, uint8_t* stg, int side, int h, int nb,
                                           int tile, int pw, int lane) {
  const int nrows = side == 0 ? p.num_tokens * (kGroup + 1) : p.num_tokens;
  const int m0 = tile * kTileN + kHalfN * nb + kPrepRows * pw;
  auto row = [&](int i) {
    const int m = m0 + i;
    uint8_t* d = stg + i * 2 * kHeadDim + 16 * lane;
    if (m < nrows) {
      int t, kind;
      row_of(side, m, t, kind);
      const int col = kind < kGroup ? (h * kGroup + kind) * 2 * kHeadDim
                                    : (kind == kGroup ? kKOffset : kVOffset) + h * kHeadDim;
      cp_async16(d, p.qkv + static_cast<int64_t>(t) * kQkvDim + col + lane * 8);
    } else {
      *reinterpret_cast<uint4*>(d) = make_uint4(0, 0, 0, 0);
    }
  };
  if constexpr (kRoll) {
#pragma unroll 1
    for (int i = 0; i < kPrepRows; ++i) row(i);
  } else {
#pragma unroll
    for (int i = 0; i < kPrepRows; ++i) row(i);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  pm.my_t = -1;
  pm.my_pos = 0;
  if (lane < kPrepRows && m0 + lane < nrows) {
    int t, kind;
    row_of(side, m0 + lane, t, kind);
    pm.my_t = t;
    if (side == 0) pm.my_pos = __ldcg(p.positions + t);
  }
}

// Two values rounded to bf16 (RN) in one word (low half a): the bits of __float2bfloat16_rn of each.
__device__ __forceinline__ uint32_t bf16x2_rn(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float2 bf16x2_val(uint32_t w) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
}

// Producer warp pw of a prep rotation CTA, tile rows 32 nb + [kPrepRows pw, +kPrepRows) (landed in `stg`): QK-norm /
// RoPE of q and k rows as attn_prep_kernel (one warp per row, lane = 8 dims; RoPE tables `cs` of the row's token, token
// t at cs + 32 (t - t_base), as the former kernel's) in registers, one store per row into its SW128 slot of the stage (v
// rows as loaded; rows past the matrix zero). The normalized row is rounded to bf16 once into packed words (the former
// per-value bf16_round, then the exact pack); the RoPE partner (lane ^ 4) exchanges those words, and the RoPE lanes
// round their results straight into the packed row. w_q / w_k: the lane's 8 q / k norm weights + 1; kSmemW (fused
// kernel: in registers they spilled at its 80 registers): in shared memory, loaded per row (16 B aligned), else
// registers.
template <bool kSmemW>
__device__ void prep_store(const ProdMeta& pm, const uint8_t* stg, uint8_t* act, const float2* cs, int t_base, int side,
                           int nb, int tile, const float* w_q, const float* w_k, int pw, int lane) {
  const int r0 = kPrepRows * pw, m0 = tile * kTileN + kHalfN * nb + r0;
  auto raw = [&](int i) { return *reinterpret_cast<const uint4*>(stg + i * 2 * kHeadDim + 16 * lane); };
  if (side != 0) {
#pragma unroll
    for (int i = 0; i < kPrepRows; ++i) *reinterpret_cast<uint4*>(act + act_off(r0 + i, lane)) = raw(i);
    return;
  }
  if constexpr (kSmemW) {
    // Fused kernel: one row per iteration (rolled: e120, the producer's first tile is cold instruction fetch, ~3.6 us for
    // the four-row form at the 512-token step), each row's arithmetic as the four-row form below.
#pragma unroll 1
    for (int r = 0; r < kPrepRows; ++r) {
      const int tr = __shfl_sync(0xffffffffu, pm.my_t, r);
      float x[8];
      unpack8(raw(r), x);
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
#pragma unroll
      for (int o = 16; o >= 1; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);  // q36k::warp_sum order
      const bool is_q = (m0 + r) % (kGroup + 1) < kGroup;
      const float inv_rms = rsqrtf(ss / kHeadDim + kEps);
      const float4* wp = reinterpret_cast<const float4*>(is_q ? w_q : w_k);
      const float4 wa = wp[0], wb = wp[1];
      const float w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
      float y[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) y[e] = x[e] * inv_rms * w[e];  // w: norm weight + 1
      uint32_t pk[4], pp[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) pk[c] = bf16x2_rn(y[2 * c], y[2 * c + 1]);
#pragma unroll
      for (int c = 0; c < 4; ++c) pp[c] = __shfl_xor_sync(0xffffffffu, pk[c], 4);
      uint4 out = make_uint4(0, 0, 0, 0);  // padding row: zero
      if (tr >= 0) {
        if (lane < 8) {
          const bool first_half = lane < 4;
          const float2* cv = cs + 32 * (tr - t_base) + (lane & 3) * 8;
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const float2 xv = bf16x2_val(pk[c]), pv = bf16x2_val(pp[c]);
            const float2 c0 = cv[2 * c], c1 = cv[2 * c + 1];
            const float a = first_half ? xv.x * c0.x - pv.x * c0.y : xv.x * c0.x + pv.x * c0.y;
            const float b = first_half ? xv.y * c1.x - pv.y * c1.y : xv.y * c1.x + pv.y * c1.y;
            pk[c] = bf16x2_rn(a, b);
          }
        }
        out = make_uint4(pk[0], pk[1], pk[2], pk[3]);
      }
      *reinterpret_cast<uint4*>(act + act_off(r0 + r, lane)) = out;
    }
    return;
  }
  constexpr int R = kPrepRows;
  float x[R][8];
  int tr[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    tr[r] = __shfl_sync(0xffffffffu, pm.my_t, r);
    unpack8(raw(r), x[r]);
  }
  float ss[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    ss[r] = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss[r] += x[r][e] * x[r][e];
  }
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
#pragma unroll
    for (int r = 0; r < R; ++r) ss[r] += __shfl_xor_sync(0xffffffffu, ss[r], o);  // q36k::warp_sum order
  }
  uint32_t pk[R][4];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const bool is_q = (m0 + r) % (kGroup + 1) < kGroup;
    const float inv_rms = rsqrtf(ss[r] / kHeadDim + kEps);
    float y[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) y[e] = x[r][e] * inv_rms * (is_q ? w_q[e] : w_k[e]);  // w: norm weight + 1
#pragma unroll
    for (int c = 0; c < 4; ++c) pk[r][c] = bf16x2_rn(y[2 * c], y[2 * c + 1]);
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    uint32_t pp[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) pp[c] = __shfl_xor_sync(0xffffffffu, pk[r][c], 4);
    uint4 out = make_uint4(0, 0, 0, 0);  // padding row: zero
    if (tr[r] >= 0) {
      if (lane < 8) {
        const bool first_half = lane < 4;
        const float2* cv = cs + 32 * (tr[r] - t_base) + (lane & 3) * 8;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float2 xv = bf16x2_val(pk[r][c]), pv = bf16x2_val(pp[c]);
          const float2 c0 = cv[2 * c], c1 = cv[2 * c + 1];
          const float a = first_half ? xv.x * c0.x - pv.x * c0.y : xv.x * c0.x + pv.x * c0.y;
          const float b = first_half ? xv.y * c1.x - pv.y * c1.y : xv.y * c1.x + pv.y * c1.y;
          pk[r][c] = bf16x2_rn(a, b);
        }
      }
      out = make_uint4(pk[r][0], pk[r][1], pk[r][2], pk[r][3]);
    }
    *reinterpret_cast<uint4*>(act + act_off(r0 + r, lane)) = out;
  }
}

// Window codes of one epilogue warp's 32 tile columns (rows 32 half + jj) into the staged rows: q rows (qm) q'' =
// e4m3(e4m3(z) * D / d_k), k / v rows with a destination (km) c = e4m3((z - R mu) * d8), others 0. Saturation counts
// as the former kernel's per-value tests; they are rare, so the values' maxima are tracked and the exact counts taken
// only when a maximum exceeds the e4m3 range. Values go in pairs through the packed conversions (cvt e4m3x2 per pair of
// e4m3_sat, cvt f16x2.e4m3x2 for the pair's e4m3_value: per value the same rounding).
__device__ __forceinline__ uint32_t e4m3x2_sat(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float2 e4m3x2_val(uint32_t b) {
  uint32_t h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(static_cast<uint16_t>(b)));
  return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
template <int kSide>
__device__ __forceinline__ void prep_codes(uint32_t (&z)[32], uint32_t qm, uint32_t km, float c_rmu, float c_d8,
                                           float c_pre, uint8_t* st, int& n_q, int& n_qpre, int& n_kv) {
  float mz = 0.f, myq = 0.f, myk = 0.f;
#pragma unroll
  for (int jj = 0; jj < 32; jj += 2) {
    float zz[2], yk[2];
    bool isq[2], isk[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      zz[u] = __uint_as_float(z[jj + u]);
      isq[u] = (qm >> (jj + u)) & 1;
      isk[u] = (km >> (jj + u)) & 1;
      yk[u] = __fmul_rn(__fsub_rn(zz[u], c_rmu), c_d8);
    }
    const uint32_t kb = e4m3x2_sat(yk[0], yk[1]);
    uint32_t cb[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      cb[u] = isk[u] ? (kb >> (8 * u)) & 255u : 0u;
      myk = fmaxf(myk, isk[u] ? fabsf(yk[u]) : 0.f);
    }
    if constexpr (kSide == 0) {
      const float2 zq = e4m3x2_val(e4m3x2_sat(zz[0], zz[1]));
      const float yq[2] = {__fmul_rn(zq.x, c_pre), __fmul_rn(zq.y, c_pre)};
      const uint32_t qb = e4m3x2_sat(yq[0], yq[1]);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        cb[u] = isq[u] ? (qb >> (8 * u)) & 255u : cb[u];
        mz = fmaxf(mz, isq[u] ? fabsf(zz[u]) : 0.f);
        myq = fmaxf(myq, isq[u] ? fabsf(yq[u]) : 0.f);
      }
    }
    st[jj * kStPitch] = static_cast<uint8_t>(cb[0]);
    st[(jj + 1) * kStPitch] = static_cast<uint8_t>(cb[1]);
  }
  if (mz > kE4m3Max || myq > kE4m3Max || myk > kE4m3Max) {
    // Rolled (code footprint) over a rotating z (a dynamically indexed z would live in local memory on every tile).
#pragma unroll 1
    for (int jj = 0; jj < 32; ++jj) {
      const float zz = __uint_as_float(z[0]);
      if (qm & 1) {
        n_q += fabsf(zz) > kE4m3Max;
        n_qpre += fabsf(__fmul_rn(e4m3_value(e4m3_sat(zz)), c_pre)) > kE4m3Max;
      } else if (km & 1) {
        n_kv += fabsf(__fmul_rn(__fsub_rn(zz, c_rmu), c_d8)) > kE4m3Max;
      }
      qm >>= 1;
      km >>= 1;
#pragma unroll
      for (int k = 0; k < 31; ++k) z[k] = z[k + 1];
    }
  }
}

// Grid (clusters of 2): pair x / 2 < kv heads x gemm_x[0] = K-side rotation pair (kv head h = pair / gemm_x[0], tiles
// pair % gemm_x[0], + gemm_x[0], ...), then kv heads x gemm_x[1] V-side pairs alike. kKeep: img_keep may hold kept
// images. kFuse (prep_rk_fused_kernel: launches that assemble images): the rotation CTAs assemble too (groups A and B)
// and the CTAs after them are assembly-only groups (asm_group); prep_rk_kernel (launches without assembly) is the
// rotation alone.
template <bool kKeep, bool kFuse>
__device__ __forceinline__ void prep_rk_body(const PrepRkParams& p) {
  constexpr int NT = kPrepThreads<kFuse>;
  using L = RotSmem<false, kFuse>;
  constexpr int S = L::S;
  extern __shared__ __align__(128) uint8_t smem[];
  const int k_pairs = kNumKvHeads * p.gemm_x[0];
  const int gemm_pairs = k_pairs + kNumKvHeads * p.gemm_x[1];
  const int pair = blockIdx.x >> 1;
  // Fused: a static first task per A group and assembly-only CTA (CTA x: task x); the launch's groups: A and B per
  // rotation CTA, one per assembly-only CTA.
  [[maybe_unused]] const int nstatic = static_cast<int>(gridDim.x), ngroups = nstatic + 2 * gemm_pairs;
  if constexpr (kFuse) {
    if (pair >= gemm_pairs) {
      // PDL: the image pages are reused by every layer (the previous layer's attention reads them).
      q36k::pdl_wait();
      q36k::pdl_trigger();
      uint8_t* sm = smem + ((1024u - (q36k::smem_u32(smem) & 1023u)) & 1023u);  // 1024 B aligned
      asm_group<kKeep, NT, kAsmBufs, kBarAsm, false>(p, threadIdx.x, sm, sm + kAsmBufs * kSlab,
                                                     reinterpret_cast<int*>(sm + kAsmBufs * kSlab + kAsmCtl),
                                                     static_cast<int>(blockIdx.x), nstatic, ngroups, 0, nullptr);
      return;
    }
  }
  const int nb = static_cast<int>(cluster_rank());
  const int side = pair >= k_pairs;
  const int cp = pair - (side ? k_pairs : 0), G = p.gemm_x[side];
  const int h = cp / G, gx = cp % G;
  const int warp = q36k::warp_idx_sync(), lane = threadIdx.x & 31;  // warp-uniform role index
  const int ntiles = p.ntiles[side];
  uint8_t* sm = smem + ((1024u - (q36k::smem_u32(smem) & 1023u)) & 1023u);  // 1024 B aligned, still a shared pointer
  // PDL rider (common/pdl.cuh): before griddepcontrol.wait only the recipe (rotation rows, per-dim constants), the
  // norm weights and step metadata (positions, cu_seqlens, page tables, slots). After it the qkv rows; all stores after
  // it.
  // RKDEC-LOWB3 lt2d: all of it runs as rot_setup's `pre`, after the rotation-row loads are issued (the CTAs start
  // ~3 us before the qkv GEMM ends and the setup was exposed: lt2 stamps, loads issued 2.75 us after the CTA start,
  // 1.7 us of it this prologue). Positions and cu_seqlens may be written in this step two launches back (mtp_meta in
  // MTP graphs), so both are L2 loads (pdl.cuh (b)). Loops rolled: the unrolled form (lt2: +590 SASS) lost 3-6 us
  // per layer in P0 pairs, the kernel's layout cost (C1b).
  int32_t* s_cu = reinterpret_cast<int32_t*>(sm + L::kCu);
  // RoPE inverse frequency of lane j as attn_prep_kernel: 1 / theta^(2j / 64) in fp32 (the thread's j = lane: the
  // table fill strides by whole warps). Fused: computed after rot_setup and per use in the producer loop (live across
  // either it spilled at 80 registers).
  const auto inv_freq_of = [](int j) { return 1.0f / powf(kRopeTheta, static_cast<float>(2 * j) / (2 * kRotHalf)); };
  float inv_freq = 0.f;
  // Per-tile RoPE tables (K side, the CTA's first kRopeTiles tiles), entry idx = 32 k + lane j of the CTA's k-th
  // token: thread k < n_rope / 32 loads token k's position into s_pos[k] (the staged-output buffers, free until the
  // epilogue; issued before the cu_seqlens loads, stored after them), and after rot_setup each thread computes its
  // entries from it.
  const int n_rope = side == 0 ? min((ntiles - gx + G - 1) / G, L::kRopeTiles) * kRopeTok * 32 : 0;
  float2* tab = reinterpret_cast<float2*>(sm + L::kRope);
  int* s_pos = reinterpret_cast<int*>(sm + L::kSt);
  static_assert(L::kRopeTiles * kRopeTok * 4 <= 2 * kStBytes, "token positions fit the staged-output buffers");
  static_assert(L::kRopeTiles * kRopeTok <= NT, "one token position per thread");
  auto rope_tok = [&](int idx) { return ((gx + (idx >> 5) / kRopeTok * G) * kTileN + kHalfN * nb) / (kGroup + 1) +
                                        (idx >> 5) % kRopeTok; };
  const auto pre = [&] {
    const int k = threadIdx.x, t = rope_tok(32 * k);
    const bool has = k < n_rope / 32 && t < p.num_tokens;
    const int pos = has ? __ldcg(p.positions + t) : 0;
#pragma unroll 1
    for (int i = threadIdx.x; i <= p.num_seqs; i += NT) s_cu[i] = __ldcg(p.cu + i);  // published by rot_setup
    if (has) s_pos[k] = pos;                                                          // published by rot_setup
    if constexpr (!kFuse) inv_freq = inv_freq_of(lane);
  };
  const uint32_t tmem = rot_setup<false, kFuse, NT>(sm, p.r[side], h, nb, pre);
  if constexpr (kFuse) inv_freq = inv_freq_of(lane);
#pragma unroll 1
  for (int idx = threadIdx.x; idx < n_rope; idx += NT) {
    if (rope_tok(idx) < p.num_tokens) {
      const int pos = s_pos[idx >> 5];
      if (pos >= 0) {
        float s, c;
        q36k::sincosf_nofp64(static_cast<float>(pos) * inv_freq, &s, &c);
        tab[idx] = make_float2(q36k::bf16_round(c), q36k::bf16_round(s));
      } else {
        reinterpret_cast<int*>(tab)[2 * idx] = pos;  // (as the former copy of the position into the entry)
      }
    }
  }
  // Fused: the norm weights + 1 (q dims, then k dims) for the producers (prep_store<true>).
  float* s_wn = reinterpret_cast<float*>(sm + L::kW);
  if constexpr (kFuse) {
    for (int i = threadIdx.x; i < 2 * kHeadDim / 8; i += NT) {
      float w[8];
      load8((i < kHeadDim / 8 ? p.q_w : p.k_w) + (i % (kHeadDim / 8)) * 8, w);
#pragma unroll
      for (int e = 0; e < 8; ++e) s_wn[8 * i + e] = w[e] + 1.0f;
    }
  }
  if constexpr (kFuse) {
    if (threadIdx.x == 0) *reinterpret_cast<volatile int*>(sm + L::kTot) = -1;  // group B's flag: unset (asm_group)
  }
  __syncthreads();
  const Bars<false, kFuse> bars{q36k::smem_u32(sm + L::kBar)};
  if constexpr (kFuse) {
    if (warp > kMmaWarp<false>) {
      // Group A: the teardown's cluster barrier gets these warps' arrival now (they outlive the rotation; the wait at
      // their end returns at once once the rotation warps arrived), then assembly beside the rotation; slab A is free
      // once the leader's copies of rot_setup's rotation rows completed (the row-copy barrier).
      asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");
      q36k::pdl_wait();
      q36k::pdl_trigger();
      asm_group<kKeep, 32 * kAsmWarps, 2, kBarA, true>(
          p, threadIdx.x - kThreads<false>, sm + L::kSlabA, sm + L::kCtlA, reinterpret_cast<int*>(sm + L::kTabA),
          static_cast<int>(blockIdx.x), nstatic, ngroups, q36k::smem_u32(sm + L::kTmem + 8),
          reinterpret_cast<int*>(sm + L::kTot));
      asm volatile("barrier.cluster.wait;" ::: "memory");
      return;
    }
  }
  const int n_valid = p.num_seqs > 0 ? __ldcg(p.cu + p.num_seqs) : 0;
  if (warp < kEpiWarps<false>) {
    const int ew = warp & 3, half = warp >> 2;
    const int e = 32 * ew + lane;
    const int c = h * kHeadDim + nb * kDims + e;
    const float c_rmu = p.rmu[side][c], c_d8 = p.d8[side][c], c_pre = side == 0 ? p.qpre[c] : 0.f;
    q36k::pdl_wait();
    q36k::pdl_trigger();
    int n_q = 0, n_qpre = 0, n_kv = 0;  // saturation counts (added to the counters once)
    for (int tile = gx, i = 0; tile < ntiles; tile += G, ++i) {
      // Metadata of the half's rows (lane: row 32 half + lane) while the accumulator is computed; every warp of the
      // half derives the row classes itself, warp 0 of the half publishes the rows for the stores (two buffers, the
      // half's barrier below orders them).
      RowMeta* mt = reinterpret_cast<RowMeta*>(sm + L::kMeta) + (i & 1) * kTileN;
      const RowMeta mine = row_meta(p, side, h, nb, tile * kTileN + 32 * half + lane, n_valid, s_cu);
      if (ew == 0) mt[32 * half + lane] = mine;
      const uint32_t qm = __ballot_sync(0xffffffffu, mine.t >= 0 && mine.cls < kGroup);
      const uint32_t km = __ballot_sync(0xffffffffu, mine.t >= 0 && mine.cls == kGroup);
      uint32_t z[32];
      uint8_t* st = sm + L::kSt + (i & 1) * kStBytes;
      // Fused, tile 0 (E1): a dry pass of the window-code code first, while the accumulator is computed (the epilogue
      // waits ~8 us for it at 128-token steps), so the real pass finds its instructions cached (e79: its first pass
      // took ~4.4 us; e86: delaying group A did not shorten it). One copy of the code (the loop is not unrolled). The
      // dry pass has no q / k rows (qm = km = 0: every code 0, maxima 0, no saturation counts) and writes this
      // thread's bytes of the stage buffer, which the real pass overwrites.
#pragma unroll 1
      for (int pass = kFuse && i == 0 ? 0 : 1; pass < 2; ++pass) {
        const bool dry = pass == 0;
        if (dry) {
#pragma unroll
          for (int k = 0; k < 32; ++k) z[k] = 0;
        } else {
          rot_ld_acc<false, kFuse>(bars, tmem, i, z);
        }
        const uint32_t pq = dry ? 0u : qm, pk = dry ? 0u : km;
        if (side == 0)
          prep_codes<0>(z, pq, pk, c_rmu, c_d8, c_pre, st + 32 * half * kStPitch + e, n_q, n_qpre, n_kv);
        else
          prep_codes<1>(z, pq, pk, c_rmu, c_d8, c_pre, st + 32 * half * kStPitch + e, n_q, n_qpre, n_kv);
      }
      if (half)
        q36k::bar_sync(2, 128);
      else
        q36k::bar_sync(1, 128);
      // The warpgroup's rows [32 half, +32) out, 16 B per thread step: q rows to q_out, k / v rows to their window
      // code destinations.
#pragma unroll
      for (int q = 0; q < 32 * (kDims / 16) / 128; ++q) {
        const int ch = (threadIdx.x & 127) + 128 * q, j = 32 * half + ch / (kDims / 16), part = ch % (kDims / 16);
        const RowMeta& r = mt[j];
        if (r.t < 0) continue;
        const uint4 v = *reinterpret_cast<const uint4*>(st + j * kStPitch + 16 * part);
        if (r.cls < kGroup) {
          *reinterpret_cast<uint4*>(p.q_out + (static_cast<int64_t>(r.t) * kNumQHeads + h * kGroup + r.cls) * kHeadDim +
                                    nb * kDims + 16 * part) = v;
        } else {
#pragma unroll
          for (int d = 0; d < 3; ++d)
            if (r.dst[d]) *reinterpret_cast<uint4*>(r.dst[d] + 16 * part) = v;
        }
      }
      __syncwarp();
    }
    if (n_q) atomicAdd(p.counters + Q36K_ATTN_RUBIKV_CNT_Q_SAT, static_cast<unsigned long long>(n_q));
    if (n_qpre) atomicAdd(p.counters + Q36K_ATTN_RUBIKV_CNT_QPRE_SAT, static_cast<unsigned long long>(n_qpre));
    if (n_kv)
      atomicAdd(p.counters + (side ? Q36K_ATTN_RUBIKV_CNT_V_SAT : Q36K_ATTN_RUBIKV_CNT_K_SAT),
                static_cast<unsigned long long>(n_kv));
  } else if (warp < kEpiWarps<false> + kProdWarps<false>) {
    const int pw = warp - kEpiWarps<false>;
    float w_q[8], w_k[8];  // unfused: the norm's (w + 1), once, in registers
    if constexpr (!kFuse) {
      load8(p.q_w + lane * 8, w_q);
      load8(p.k_w + lane * 8, w_k);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        w_q[e] += 1.0f;
        w_k[e] += 1.0f;
      }
    }
    float2* cs = reinterpret_cast<float2*>(sm + L::kCs) + 2 * 32 * pw;  // tables of tiles past kRopeTiles
    const float2* tab = reinterpret_cast<const float2*>(sm + L::kRope);
    const uint32_t full0 = leader_addr(bars.full(0));
    q36k::pdl_wait();
    q36k::pdl_trigger();
    // Tiles i + 1 .. i + kAhead have their rows copied (staging buffer (i + k) % kStgBufs) and positions loaded while
    // tile i is processed. The stage is free once the MMAs that read it completed (the epilogue keeps no stage data in
    // prep).
    constexpr int kStgBufs = L::kStgBufs, kStgBuf = kPrepRows * 2 * kHeadDim, kAhead = kStgBufs - 1;
    uint8_t* stg = sm + L::kStg + pw * kStgBufs * kStgBuf;
    ProdMeta pm[kStgBufs];
#pragma unroll
    for (int k = 0; k < kAhead; ++k) {
      if (gx + k * G < ntiles)
        prep_issue<kFuse>(p, pm[k], stg + k * kStgBuf, side, h, nb, gx + k * G, pw, lane);
      else
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    // The ring held rot_setup's copied rotation rows: free once the leader's copies completed (every producer waits,
    // so no copy is in flight at the teardown's TMEM release either).
    warp_wait(q36k::smem_u32(sm + L::kTmem + 8), 0);
    for (int tile = gx, i = 0; tile < ntiles; tile += G, ++i) {
      const int s = i % S;
      if (tile + kAhead * G < ntiles)
        prep_issue<kFuse>(p, pm[kAhead], stg + ((i + kAhead) % kStgBufs) * kStgBuf, side, h, nb, tile + kAhead * G, pw,
                          lane);
      else
        asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group %0;" ::"n"(kAhead) : "memory");
      __syncwarp();
      warp_wait(bars.empty(s), ((i / S) & 1) ^ 1);
      // RoPE tables: the precomputed ones of the CTA's first kRopeTiles tiles, else this warp's tokens now.
      const float2* rcs = tab + i * kRopeTok * 32;
      int t_base = (tile * kTileN + kHalfN * nb) / (kGroup + 1);
      if (side == 0 && i >= L::kRopeTiles) {
        const int m0 = tile * kTileN + kHalfN * nb + kPrepRows * pw;
        rope_tables(cs, pm[0].my_t, pm[0].my_pos, m0, kFuse ? inv_freq_of(lane) : inv_freq, lane);
        rcs = cs;
        t_base = __shfl_sync(0xffffffffu, pm[0].my_t, 0);
      }
      uint8_t* act = sm + L::kAct + s * kActBytes;
      if constexpr (kFuse)
        prep_store<true>(pm[0], stg + (i % kStgBufs) * kStgBuf, act, rcs, t_base, side, nb, tile, s_wn + 8 * lane,
                         s_wn + kHeadDim + 8 * lane, pw, lane);
      else
        prep_store<false>(pm[0], stg + (i % kStgBufs) * kStgBuf, act, rcs, t_base, side, nb, tile, w_q, w_k, pw, lane);
      publish_rows();
      if (lane == 0) mbar_publish_leader(full0 + 8 * s);
#pragma unroll
      for (int k = 0; k < kAhead; ++k) pm[k] = pm[k + 1];
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
  } else if (warp == kMmaWarp<false> && nb == 0) {
    q36k::pdl_wait();
    q36k::pdl_trigger();
    rot_mma<false, kFuse>(bars, q36k::smem_u32(sm + L::kAct), tmem, ntiles, gx, G);
  }
  // Fused: group B's slabs reuse bytes the rotation accessed through the generic proxy; its fetch thread writes them by
  // cp.async.bulk (async proxy). Every rotation thread's proxy fence before the teardown's cluster barrier orders them.
  if constexpr (kFuse) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
  rot_teardown(tmem);
  if constexpr (kFuse) {
    // Group B: the rotation warps (the MMA warp fetches) on the rotation's shared memory, free after the teardown (both
    // CTAs' MMAs, copies and remote arrives done). The peer's idle MMA warp has not waited for the previous grid yet.
    q36k::pdl_wait();
    asm_group<kKeep, kThreads<false>, 2, kBarB, false>(p, threadIdx.x, sm + L::kAct, sm + L::kCtlB,
                                                       reinterpret_cast<int*>(sm + L::kTabB), -1, nstatic, ngroups, 0,
                                                       reinterpret_cast<int*>(sm + L::kTot));
  }
}

[[maybe_unused]]
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(kThreads<false>, 1) prep_rk_kernel(PrepRkParams p) {
  prep_rk_body<false, false>(p);
}
template <bool kKeep>
__global__ void __cluster_dims__(2, 1, 1)
    __launch_bounds__(kPrepThreads<true>, 1) prep_rk_fused_kernel(PrepRkParams p) {
  prep_rk_body<kKeep, true>(p);
}

// ---- out_rk_kernel -----------------------------------------------------------------------------------------------------

struct OutRkParams {
  const __nv_bfloat16* o;
  const __nv_bfloat16* gate;
  int64_t ld_gate;
  const void* rvt[kParts];
  const float* mu_v;
  uint8_t* xq;
  uint8_t* xsf;
  int m;
  int ntiles;
  uint32_t pad_rows;
  int gemm_x;                // rotation pairs per kv head
};

// ---- rk_commit_kernel ----------------------------------------------------------------------------------------------------

// The commit after out_rk (unit encoder + prefill window page / sinks copies, checkpoint sinks); num_seqs 0: none.
struct RkCommitParams {
  const float* d[2];         // storage scales d_k, d_v
  const float* d8[2];
  uint8_t* cpages;
  uint8_t* window;
  uint8_t* sinks;
  const int32_t* win_pt;     // window page table (rows and stride of page_table; -1: none)
  const int32_t* page_table;
  int64_t pt_stride;
  const int32_t* slots;
  const int32_t* cu;
  const int32_t* kv_lens;
  int num_seqs, num_decode_seqs;
  const uint8_t* img;
  const int32_t* img_pt;
  int64_t img_stride;
  const int32_t* snap;
  int num_snap;
  uint8_t* snap_base;
  int64_t snap_stride;
  unsigned long long* counters;
};

constexpr int kCommitThreads = 128;
constexpr int kCopySplit = 8;  // tasks per window page copy (16 KB each)

// kFp8Page / kCopySplit bytes (16 B aligned) by the CTA, every load issued before the stores (latency bound otherwise).
__device__ __forceinline__ void copy_chunk(uint8_t* dst, const uint8_t* src) {
  constexpr int kN = static_cast<int>(kFp8Page / kCopySplit / 16 / kCommitThreads);
  static_assert(kN * 16 * kCommitThreads * kCopySplit == kFp8Page, "copy chunk");
  uint4 v[kN];
#pragma unroll
  for (int i = 0; i < kN; ++i) v[i] = __ldcg(reinterpret_cast<const uint4*>(src) + threadIdx.x + i * kCommitThreads);
#pragma unroll
  for (int i = 0; i < kN; ++i) reinterpret_cast<uint4*>(dst)[threadIdx.x + i * kCommitThreads] = v[i];
}

// Largest t with q <= t implying |e4m3 range test value| fl(fl(q / d) d8) <= 448 (the DEMOTE_SAT test): 448 d / d8
// (1 - 2^-20) in fp32 (three roundings of relative 2^-24 each, then the test's two: still below 448 (1 - 2^-21)); -1
// (always test exactly) unless d, d8 and the ratio are normal and moderate, where those error bounds hold.
__device__ __forceinline__ float sat_bound(float d, float d8) {
  const float r = __fdiv_rn(__fmul_rn(448.f, d), d8);
  const bool ok = d >= 0x1p-100f && d <= 0x1p100f && d8 >= 0x1p-100f && d8 <= 0x1p100f && r >= 0x1p-100f && r <= 0x1p100f;
  return ok ? __fmul_rn(r, 1.f - 0x1p-20f) : -1.f;
}

// 16 / 24 bytes of codes at byte k = s (16 / 8 aligned) of row r of a canonical plane with kb bytes per row.
__device__ __forceinline__ void put16(uint8_t* plane, int r, int s, int kb, const uint32_t (&w)[4]) {
  *reinterpret_cast<uint4*>(plane + canon(r, s, kb)) = make_uint4(w[0], w[1], w[2], w[3]);
}
__device__ __forceinline__ void put24(uint8_t* plane, int r, int s, int kb, const uint32_t (&w)[6]) {
#pragma unroll
  for (int i = 0; i < 3; ++i)
    *reinterpret_cast<uint2*>(plane + canon(r, s + 8 * i, kb)) = make_uint2(w[2 * i], w[2 * i + 1]);
}

// Encode part `part` (0-7) of the unit at `src` (its 64 FP8 rows, row stride 512 B; kv head h, half hf of the slab at
// `dst`), one MX block per thread: parts 0-3 the K blocks of tokens [16 part, +16) (thread i: token 16 part + i % 16,
// dims [32 b, +32), b = i / 16; b < 4 E2M3), parts 4-7 the V blocks of channels [64 (part - 4), +64) (thread i: channel
// e = 64 (part - 4) + i % 64, tokens [32 tb, +32), tb = i / 64; e < 128 E2M3). Element j of a block is lane j of the
// former warp encoder (K: dim 32 b + j, V: token 32 tb + j), so every block is kv_emulation.py's demotion (zs = c /
// d8 * d, rk_mx): codes packed (pack6 / pack4 runs of the canonical planes), UE8M0 scale bytes 127 + E + log2(d8 /
// d) (the block's first channel; 0 for K, d8 == d). Only this half's bytes of the part are written. Per-channel
// constants come from EncTabs (filled once per CTA). n_sat: DEMOTE_SAT hits.
struct EncPart {
  int e, t, b, tb;
  bool vpart, fp6;
  float vd, bound;
  int sexp;
};

// The encoder's K constants of both kv heads (recipe values: rk_commit_kernel fills them before its PDL wait): 1 / d8
// and d as (k, k + 16) pairs of a block, the per-block saturation bounds (sat_bound, minimum over the block's channels)
// and scale exponents ilogb(d8) - ilogb(d) of the block's first channel. The same expressions as the former per-task
// table (which cost two CTA barriers per K task). V constants stay per task (one channel per thread): a V table
// (+8 KB of shared memory) measured slower (out + commit MX 8k: 68.2 -> 70.0 us).
struct EncTabs {
  float4 ktab[kNumKvHeads][kHeadDim / 2];
  float kthr[kNumKvHeads][kHeadDim / 32];
  int ksexp[kNumKvHeads][kHeadDim / 32];
};

// Fills `t` (all threads of the CTA; the caller synchronizes before use).
__device__ __forceinline__ void enc_tabs_fill(const RkCommitParams& p, EncTabs& t) {
  for (int i = threadIdx.x; i < kNumKvHeads * kHeadDim; i += kCommitThreads) {
    const int h = i / kHeadDim, k = i % kHeadDim;
    const float d = p.d[0][i], d8 = p.d8[0][i];
    const int j = k & 31, slot = 16 * (k >> 5) + (j & 15);
    float* e = reinterpret_cast<float*>(&t.ktab[h][slot]);
    e[j >> 4] = 1.f / d8;
    e[2 + (j >> 4)] = d;
    float th = sat_bound(d, d8);
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) th = fminf(th, __shfl_xor_sync(0xffffffffu, th, o));
    if (j == 0) {  // a warp's 32 channels are one block's
      t.kthr[h][k >> 5] = th;
      t.ksexp[h][k >> 5] = ilogbf(d8) - ilogbf(d);
    }
  }
}

// The task's element values x[j] = fl(fl(c / d8) d) (encode_part's indexing; pairs (k, k + 16) by packed multiplies,
// each lane rounded as FMUL).
__device__ __forceinline__ void enc_load(const RkCommitParams& p, const uint8_t* src, int h, int part,
                                         const EncTabs& tb, EncPart& q, float (&x)[32]) {
  const int i = threadIdx.x;
  q.vpart = part >= 4;
  float c[32];
  if (!q.vpart) {
    q.b = i >> 4;
    q.t = 16 * part + (i & 15);
    q.e = 32 * q.b;
    q.tb = 0;
    q.vd = 0.f;
    const uint4* row = reinterpret_cast<const uint4*>(src + q.t * kRow + 32 * q.b);
    const uint4 r0 = __ldcg(row), r1 = __ldcg(row + 1);
    const uint32_t wv[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
    for (int j = 0; j < 32; j += 2) {
      const float2 f = __half22float2(
          __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(wv[j >> 2] >> (8 * (j & 3))), __NV_E4M3)));
      c[j] = f.x;
      c[j + 1] = f.y;
    }
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float4 s = tb.ktab[h][16 * q.b + k];
      const float2 v = __fmul2_rn(__fmul2_rn(make_float2(c[k], c[k + 16]), make_float2(s.x, s.y)), make_float2(s.z, s.w));
      x[k] = v.x;
      x[k + 16] = v.y;
    }
    q.bound = tb.kthr[h][q.b];
    q.sexp = tb.ksexp[h][q.b];
    q.fp6 = q.b < 4;
  } else {
    q.e = 64 * (part - 4) + (i & 63);
    q.tb = i >> 6;
    q.b = 0;
    q.t = 0;
    const float vd8 = p.d8[1][h * kHeadDim + q.e];
    q.vd = p.d[1][h * kHeadDim + q.e];
    const float inv = 1.f / vd8;
    q.bound = sat_bound(q.vd, vd8);
    q.sexp = ilogbf(vd8) - ilogbf(q.vd);
    const uint8_t* col = src + (32 * q.tb) * kRow + kHeadDim + q.e;
    uint32_t cb[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) cb[j] = __ldcg(col + j * kRow);
#pragma unroll
    for (int j = 0; j < 32; j += 2) {
      const float2 f = __half22float2(
          __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(cb[j] | cb[j + 1] << 8), __NV_E4M3)));
      c[j] = f.x;
      c[j + 1] = f.y;
    }
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float2 v =
          __fmul2_rn(__fmul2_rn(make_float2(c[k], c[k + 16]), make_float2(inv, inv)), make_float2(q.vd, q.vd));
      x[k] = v.x;
      x[k + 16] = v.y;
    }
    q.fp6 = q.e < kHeadDim / 2;
  }
}

// Codes of g[0..32) and the block's scale byte, stored. kHw: g are x 2^-E (codes by the hardware narrowing, which
// rounds them to the grid exactly as grid()); else g are grid values (codes by e2m3_code_bits / e2m1_code_bits, the
// former encoder's code, for the rare path).
template <bool kHw>
__device__ __forceinline__ void enc_store(uint8_t* dst, int hf, const EncPart& q, int E, const float (&g)[32]);

// The rare paths of a block, out of line (no dynamic indexing of the hot path's arrays): mx_block() when the block is
// outside mx_block_fast's range (fast false: codes written here), or (fast true, E the fast path's exponent) only the
// exact DEMOTE_SAT count of the block's values q = g 2^E = mx_round(|x|) (the sign does not change |fl(fl(q / d) d8)|).
__device__ __noinline__ int enc_rare(const RkCommitParams& p, const uint8_t* src, uint8_t* dst, int h, int hf, int part,
                                     const EncTabs& tb, bool fast, int E) {
  EncPart q;
  float x[32];
  enc_load(p, src, h, part, tb, q, x);
  const int c0 = h * kHeadDim;
  const int mb = q.fp6 ? 3 : 1;
  float g[32];
  if (fast) {
    const float mq = (q.fp6 ? 7.5f : 6.f) * pow2i(E);
    const uint32_t cE = mx_cbits(static_cast<uint32_t>(E + 127), mb);
#pragma unroll
    for (int j = 0; j < 32; ++j)
      g[j] = mx_round(fabsf(x[j]), mx_cbits((__float_as_uint(x[j]) >> 23) & 0xFFu, mb), cE, mq);
  } else {
    E = mx_block(x, q.fp6, g);
    enc_store<false>(dst, hf, q, E, g);
#pragma unroll
    for (int j = 0; j < 32; ++j) g[j] = ldexpf(g[j], E);
  }
  int n_sat = 0;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float d = q.vpart ? q.vd : p.d[0][c0 + q.e + j], d8 = p.d8[q.vpart][c0 + q.e + (q.vpart ? 0 : j)];
    n_sat += fabsf(__fmul_rn(__fdiv_rn(g[j], d), d8)) > kE4m3Max;
  }
  return n_sat;
}

// 4 codes (bytes, low first) of a, b, c, d: the hardware narrowing with round to nearest even, saturation to the
// largest finite value and +0 for every zero result (.pzo). On every fp32 input with |v| <= 16 it equals
// e2m3_code_bits(grid(v, true)) / e2m1_code_bits(grid(v, false)) (exhaustive check, t_cvt.cu).
// `.pzo` is sm_107 only: other arches (sm_103a) compile a trap; their hosts refuse every RubiKV format (executor).
__device__ __forceinline__ uint32_t cvt_e2m3x4(float a, float b, float c, float d) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 1070
  uint32_t r;
  asm("{ .reg .b16 l, u;\n cvt.rn.satfinite.pzo.e2m3x2.f32 l, %2, %1;\n cvt.rn.satfinite.pzo.e2m3x2.f32 u, %4, %3;\n"
      " mov.b32 %0, {l, u}; }"
      : "=r"(r)
      : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
#else
  __trap();
  return 0;
#endif
}
// 8 E2M1 codes of v[0..8) as nibbles (v[n] at bits 4n). sm_107 only, as cvt_e2m3x4.
__device__ __forceinline__ uint32_t cvt_e2m1x8(const float* v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 1070
  uint32_t r;
  asm("{ .reg .b8 b0, b1, b2, b3;\n cvt.rn.satfinite.pzo.e2m1x2.f32 b0, %2, %1;\n"
      " cvt.rn.satfinite.pzo.e2m1x2.f32 b1, %4, %3;\n cvt.rn.satfinite.pzo.e2m1x2.f32 b2, %6, %5;\n"
      " cvt.rn.satfinite.pzo.e2m1x2.f32 b3, %8, %7;\n mov.b32 %0, {b0, b1, b2, b3}; }"
      : "=r"(r)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return r;
#else
  __trap();
  return 0;
#endif
}

template <bool kHw>
__device__ __forceinline__ void enc_store(uint8_t* dst, int hf, const EncPart& q, int E, const float (&g)[32]) {
  const uint8_t sb = static_cast<uint8_t>(127 + E + q.sexp);
  if (q.fp6) {
    uint32_t gr[8];  // 4 codes of 6 bits each (pack6)
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if constexpr (kHw) {
        const uint32_t w = cvt_e2m3x4(g[4 * k], g[4 * k + 1], g[4 * k + 2], g[4 * k + 3]);
        const uint32_t u = (w & 0x003F003Fu) | (w >> 2 & 0x0FC00FC0u);  // 12-bit pairs in each half
        gr[k] = (u & 0xFFFu) | (u >> 4 & 0xFFF000u);
      } else {
        gr[k] = e2m3_code_bits(g[4 * k]) | e2m3_code_bits(g[4 * k + 1]) << 6 | e2m3_code_bits(g[4 * k + 2]) << 12 |
                e2m3_code_bits(g[4 * k + 3]) << 18;
      }
    }
    const uint32_t w[6] = {gr[0] | gr[1] << 24, gr[1] >> 8 | gr[2] << 16, gr[2] >> 16 | gr[3] << 8,
                           gr[4] | gr[5] << 24, gr[5] >> 8 | gr[6] << 16, gr[6] >> 16 | gr[7] << 8};
    if (!q.vpart) {
      put24(dst + Q36K_ATTN_RK_SLAB_KF, kUnit * hf + q.t, 24 * q.b, 96, w);
      dst[Q36K_ATTN_RK_SLAB_KX + scale_img(kUnit * hf + q.t, q.b)] = sb;
    } else {
      put24(dst + Q36K_ATTN_RK_SLAB_VF, q.e, 48 * hf + 24 * q.tb, 96, w);
      dst[Q36K_ATTN_RK_SLAB_VX + scale_img(q.e, 2 * hf + q.tb)] = sb;
    }
  } else {
    uint32_t w[4];  // 8 codes of 4 bits each (pack4)
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if constexpr (kHw) {
        w[k] = cvt_e2m1x8(g + 8 * k);
      } else {
        w[k] = 0;
#pragma unroll
        for (int n = 0; n < 8; ++n) w[k] |= e2m1_code_bits(g[8 * k + n]) << (4 * n);
      }
    }
    if (!q.vpart) {
      put16(dst + Q36K_ATTN_RK_SLAB_KC, kUnit * hf + q.t, 16 * (q.b - 4), 64, w);
      dst[Q36K_ATTN_RK_SLAB_KS + scale_img(kUnit * hf + q.t, q.b - 4)] = sb;
    } else {
      put16(dst + Q36K_ATTN_RK_SLAB_VC, q.e - kHeadDim / 2, 32 * hf + 16 * q.tb, 64, w);
      dst[Q36K_ATTN_RK_SLAB_VY + scale_img(q.e - kHeadDim / 2, 2 * hf + q.tb)] = sb;
    }
  }
}

// encode_part: mx_block_fast()'s search with packed f32x2 arithmetic on element pairs (k, k + 16), every lane rounded
// as the scalar FADD / FMUL, and its tree sum in the same pairs (tree_sum32's adjacent-pair levels: (e_k, e_k+16) +
// (e_k+1, e_k+17) is level 1 for both halves, and so on; the last level adds the pair's lanes). Range check by integer
// min / max of the magnitudes' bits (a == 0 or biased exponent >= max(1, ex + 26), i.e. normal with ilog2n(a) >=
// ex - 101; NaN / inf give ex > 100). Candidate E + 1 skips the clamp min(r, mq): r <= 2^ex < mq. Codes by the
// hardware narrowing of x 2^-E (exact: |x| 2^-E is 0 or in [2^-99, 16]; cvt == grid + code there, t_cvt.cu). The
// DEMOTE_SAT pre-test uses the block maximum's q (rounding to the grid is monotone: max q = q of max |x|).
__device__ void encode_part(const RkCommitParams& p, const uint8_t* src, uint8_t* dst, int h, int hf, int part,
                            const EncTabs& tb, int& n_sat) {
  EncPart q;
  float x[32];
  enc_load(p, src, h, part, tb, q, x);
  uint32_t mx = 0u, mn = 0xFFFFFFFFu;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const uint32_t ab = __float_as_uint(x[j]) & 0x7FFFFFFFu;
    mx = max(mx, ab);
    mn = min(mn, ab - 1u);
  }
  const int ex = static_cast<int>(max(mx >> 23, 27u)) - 126;  // ilog2n(max(m, 2^-100)) + 1
  const bool fast = ex <= 100 && mn >= (static_cast<uint32_t>(max(1, ex + 26)) << 23) - 1u;
  if (!fast) {
    n_sat += enc_rare(p, src, dst, h, hf, part, tb, false, 0);
    return;
  }
  const int mb = q.fp6 ? 3 : 1;
  const float gmax = q.fp6 ? 7.5f : 6.f;
  uint32_t cj[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) cj[j] = mx_cbits((__float_as_uint(x[j]) >> 23) & 0xFFu, mb);
  float best_err = 0.f;
  int best_e = ex - 4;
#pragma unroll
  for (int de = -1; de <= 1; ++de) {
    const int E = ex - 3 + de;
    const float mq = gmax * pow2i(E);
    const uint32_t c0 = mx_cbits(static_cast<uint32_t>(E + 127), mb);
    float2 e2[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float a0 = fabsf(x[k]), a1 = fabsf(x[k + 16]);
      const float k0 = __uint_as_float(max(cj[k], c0)), k1 = __uint_as_float(max(cj[k + 16], c0));
      float2 r = __fadd2_rn(__fadd2_rn(make_float2(a0, a1), make_float2(k0, k1)), make_float2(-k0, -k1));
      if (de < 1) r = make_float2(fminf(r.x, mq), fminf(r.y, mq));
      const float2 df = __fadd2_rn(r, make_float2(-a0, -a1));
      e2[k] = __fmul2_rn(df, df);
    }
#pragma unroll
    for (int n = 8; n >= 1; n >>= 1) {
#pragma unroll
      for (int k = 0; k < n; ++k) e2[k] = __fadd2_rn(e2[2 * k], e2[2 * k + 1]);
    }
    const float s = __fadd_rn(e2[0].x, e2[0].y);
    if (de == -1 || s < best_err) {
      best_err = s;
      best_e = E;
    }
  }
  // DEMOTE_SAT: |fl(fl(q / d) d8)| > 448 per value, q = g 2^E; exactly only when the block's largest q passes the bound
  // (never in practice).
  const float qmax = mx_round(__uint_as_float(mx), mx_cbits(mx >> 23, mb),
                              mx_cbits(static_cast<uint32_t>(best_e + 127), mb), gmax * pow2i(best_e));
  if (!(qmax <= q.bound)) n_sat += enc_rare(p, src, dst, h, hf, part, tb, true, best_e);
  const float sc = pow2i(-best_e);
  float v[32];
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const float2 w = __fmul2_rn(make_float2(x[k], x[k + 16]), make_float2(sc, sc));
    v[k] = w.x;
    v[k + 16] = w.y;
  }
  enc_store<true>(dst, hf, q, best_e, v);
}

// A run v[i] = p[b0 + i], i < K, b0 < lim (entries with b0 + i >= lim unspecified), by aligned 16-byte loads (L2, .cg:
// the step metadata alternates between arenas, see attn_dl.cu) in two phases: run_load issues the loads, run_take
// selects the values, so two runs' loads go out together before either is used (RKDEC-E3 review m1). Block j is
// read as block min(j, jl), jl the last block holding a wanted element: every load is of a block with an in-bounds
// element, so none can fault, whatever p's alignment (the engine passes kv_lens at 4-byte offsets, executor.rs), and
// none is predicated (a branch around each load kept ptxas from hoisting the second run's loads). The shift m is
// warp-uniform when b0 steps by a multiple of 4.
template <int K>
struct Run {
  static constexpr int kB = (K + 3) / 4 + 1;  // 16-byte blocks the run can touch
  int4 x[kB];
  int m;
};
template <int K>
__device__ __forceinline__ void run_load(const int* p, int b0, int lim, Run<K>& r) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p + b0);
  r.m = static_cast<int>((a >> 2) & 3u);
  const int4* const q = reinterpret_cast<const int4*>(a & ~static_cast<uintptr_t>(15));
  const int jl = (min(K, lim - b0) - 1 + r.m) >> 2;
#pragma unroll
  for (int j = 0; j < Run<K>::kB; ++j) r.x[j] = __ldcg(q + min(j, jl));
}
template <int K>
__device__ __forceinline__ void run_take(const Run<K>& r, int (&v)[K]) {
  int w[4 * Run<K>::kB];
#pragma unroll
  for (int j = 0; j < Run<K>::kB; ++j) {
    w[4 * j] = r.x[j].x;
    w[4 * j + 1] = r.x[j].y;
    w[4 * j + 2] = r.x[j].z;
    w[4 * j + 3] = r.x[j].w;
  }
  const int m = r.m;
#pragma unroll
  for (int i = 0; i < K; ++i) v[i] = m == 0 ? w[i] : m == 1 ? w[i + 1] : m == 2 ? w[i + 2] : w[i + 3];
}

// Commit, launched after out_rk (PDL: waits for it, so for the attention that reads the window pages / image it writes,
// and for the image rows prep_rk wrote). Fixed grid (graphs); a CTA loops over tasks: per sequence b, the units u in
// [p0 / 64, L / 64) (their last row was written this step) x 2 kv heads x 8 parts (encode_part; rows from the window
// pages for decode sequences, else from the image), then for prefill chunks (b >= num_decode_seqs) the image blocks
// [p0 / 128, ceil(L / 128)) that have a window page into it and, when the chunk wrote positions < 16, the sinks; then
// per checkpoint save (b, L, ckpt) the sinks from the image into the checkpoint record. 4 CTAs per SM (128 registers):
// without the bound ptxas takes 255 and spills.
[[maybe_unused]]
__global__ void __launch_bounds__(kCommitThreads, 4) rk_commit_kernel(const __grid_constant__ RkCommitParams p) {
  __shared__ int s_off[Q36K_ATTN_MAX_SEQS + 1];
  __shared__ EncTabs s_tabs;
  enc_tabs_fill(p, s_tabs);  // recipe constants: before the wait (common/pdl.cuh)
  __syncthreads();
  q36k::pdl_wait();
  q36k::pdl_trigger();
  auto lens = [&](int b, int& p0, int& L) {
    L = __ldcg(p.kv_lens + b);
    p0 = L - (__ldcg(p.cu + b + 1) - __ldcg(p.cu + b));
  };
  auto n_enc = [&](int p0, int L) { return 16 * (L / kUnit - p0 / kUnit); };  // units x 2 h x 8 parts
  // Prefill chunks: kCopySplit tasks per image block (window page copy), one for the sinks when p0 < 16.
  auto n_copy = [&](int b, int p0, int L) {
    if (b < p.num_decode_seqs) return 0;
    return kCopySplit * ((L + kPageSize - 1) / kPageSize - p0 / kPageSize) + (p0 < kSink ? 1 : 0);
  };
  // The prefix's per-thread sequences b = kPer tid + i: their kv_lens and cu values by 16-byte loads (run_load: 3 + 4
  // requests per thread instead of 8 + 9 scalars), all issued before any count uses them. ncu r2 (P0 C1024) put 87 %
  // of the kernel's warp stall samples in this prefix, which every CTA of the graph-fixed grid runs, most of them for
  // no task: one sequence at a time behind the count's branch (8 dependent L2 round trips), then (E2, f504682, not
  // adopted) one burst of 17 loads per thread on the same few hot lines.
  constexpr int kPer = (Q36K_ATTN_MAX_SEQS + kCommitThreads - 1) / kCommitThreads;
  int pl_L[kPer], pl_cu[kPer + 1];
  {
    const int b0 = static_cast<int>(threadIdx.x) * kPer, n = p.num_seqs;
    if (b0 < n) {
      Run<kPer> rl;
      Run<kPer + 1> rc;
      run_load(p.kv_lens, b0, n, rl);
      run_load(p.cu, b0, n + 1, rc);
      run_take(rl, pl_L);
      run_take(rc, pl_cu);
    }
  }
  const int total_seq = seq_prefix<kCommitThreads>(p.num_seqs, [&](int b) {
    const int i = b - static_cast<int>(threadIdx.x) * kPer, L = pl_L[i], p0 = L - (pl_cu[i + 1] - pl_cu[i]);
    return n_enc(p0, L) + n_copy(b, p0, L);
  }, s_off);
  const int total = total_seq + p.num_snap;
  int n_sat = 0;
  for (int task = blockIdx.x; task < total; task += gridDim.x) {
    if (task < total_seq) {
      const int b = seq_of(s_off, p.num_seqs, task);
      int j = task - s_off[b], p0, L;
      lens(b, p0, L);
      const int nc = n_copy(b, p0, L);
      if (j >= nc) {
        j -= nc;
        const int u = p0 / kUnit + (j >> 4), k = u >> 1, h = (j >> 3) & 1, hf = u & 1;
        const uint8_t* src =
            (b < p.num_decode_seqs
                 ? p.window + static_cast<int64_t>(__ldcg(p.win_pt + static_cast<int64_t>(b) * p.pt_stride + k)) *
                                  kFp8Page
                 : p.img + static_cast<int64_t>(__ldcg(p.img_pt + b * p.img_stride + k)) * kFp8Page) +
            (h * kPageSize + hf * kUnit) * kRow;
        uint8_t* dst = p.cpages +
                       static_cast<int64_t>(__ldcg(p.page_table + b * p.pt_stride + k)) * Q36K_ATTN_RK_PAGE_BYTES +
                       h * kSlab;
        encode_part(p, src, dst, h, hf, j & 7, s_tabs, n_sat);
        continue;
      }
      const int nblk = (L + kPageSize - 1) / kPageSize - p0 / kPageSize;
      if (j < kCopySplit * nblk) {
        const int k = p0 / kPageSize + j / kCopySplit;
        const int64_t off = static_cast<int64_t>(j % kCopySplit) * (kFp8Page / kCopySplit);
        const int w = __ldcg(p.win_pt + static_cast<int64_t>(b) * p.pt_stride + k);
        if (w >= 0)
          copy_chunk(p.window + static_cast<int64_t>(w) * kFp8Page + off,
                     p.img + static_cast<int64_t>(__ldcg(p.img_pt + b * p.img_stride + k)) * kFp8Page + off);
      } else {
        const uint8_t* img0 = p.img + static_cast<int64_t>(__ldcg(p.img_pt + b * p.img_stride)) * kFp8Page;
        const int slot = __ldcg(p.slots + b);
        for (int h = 0; h < kNumKvHeads; ++h)
          cta_copy<kCommitThreads>(p.sinks + (static_cast<int64_t>(slot) * kNumKvHeads + h) * kSink * kRow,
                                   img0 + h * kFp8Head, kSink * kRow);
      }
    } else {
      const int si = task - total_seq;
      const int b = __ldcg(p.snap + 3 * si), c = __ldcg(p.snap + 3 * si + 2);
      uint8_t* base = p.snap_base + static_cast<int64_t>(c) * p.snap_stride;
      const uint8_t* img0 = p.img + static_cast<int64_t>(__ldcg(p.img_pt + b * p.img_stride)) * kFp8Page;
      for (int h = 0; h < kNumKvHeads; ++h)
        cta_copy<kCommitThreads>(base + h * kSink * kRow, img0 + h * kFp8Head, kSink * kRow);
    }
  }
  if (n_sat) atomicAdd(p.counters + Q36K_ATTN_RUBIKV_CNT_DEMOTE_SAT, static_cast<unsigned long long>(n_sat));
}

// bf16(x) as a float in one F2FP: cvt.rn.bf16x2 of the pair (x, 0) puts bf16(x) in the high half and bf16(0) = 0 in
// the low half, so the word is bf16(x) widened (q36k::bf16_round: F2F, then a shift).
__device__ __forceinline__ float bf16r(float x) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(x), "f"(0.f));
  return __uint_as_float(r);
}

// The gate's denominator 1 + __expf(-g): __expf is ex2.approx of g (-log2 e); the .ftz form flushes results below
// 2^-126, which leave 1 + e = 1 anyway (and saves the non-ftz form's range test and rescaling).
__device__ __forceinline__ float gate_den(float g) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(__fmul_rn(g, -1.4426950408889634f)));
  return 1.0f + e;
}

// The out gate's quotient for bf16 rounding: q = fl(a rcp.approx(s)) rounds to the same bf16 as the IEEE quotient
// fl(a / s) unless quot_bad(q): q within 8 of the bf16 rounding midpoint (low 16 bits in [0x7FF8, 0x8008]: rcp.approx
// is within ~1 ulp of 1 / s and the product adds 0.5 ulp, so q and fl(a / s) are a few ulps apart and no midpoint lies
// between them otherwise; a binade change lands at low bits ~0), |q| < 2^-126 (zeros, subnormals) or NaN. q = +-inf
// only for a = +-inf and finite s, where a / s is the same inf. For every bf16 a and every bf16 g, s = gate_den(g),
// !quot_bad implies the same bf16 as bf16(a / (1 + __expf(-g))) (all 2^32 pairs: t_gate3.cu). Callers
// redo the bad ones by IEEE division outside their unrolled loop: the division's own FCHK branch and slow-path call per
// value kept ptxas from overlapping the values' dependency chains.
__device__ __forceinline__ bool quot_bad(float q) {
  return (__float_as_uint(q) << 16) - 0x7FF80000u <= 0x100000u || !(fabsf(q) >= 0x1p-126f);
}
__device__ __forceinline__ float gate_quot(float a, float s) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(s));
  return __fmul_rn(a, r);
}

// Two rows' quotients q_k = gate_quot(bf16r(y_k + mu), gate_den(g_k)), k = 0, 1, with the adds and multiplies as
// packed f32x2 instructions (FADD2 / FMUL2: each lane rounds as the scalar add.rn / mul.rn): 4 instead of 8.
__device__ __forceinline__ void gate_quot2(float y0, float y1, float mu, float g0, float g1, float& q0, float& q1) {
  float a0, a1, e0, e1;
  asm("{\n.reg .b64 p, q;\nmov.b64 p, {%2, %3};\nmov.b64 q, {%4, %4};\nadd.rn.f32x2 p, p, q;\nmov.b64 {%0, %1}, p;\n}"
      : "=f"(a0), "=f"(a1)
      : "f"(y0), "f"(y1), "f"(mu));
  a0 = bf16r(a0);
  a1 = bf16r(a1);
  asm("{\n.reg .b64 p, q;\nmov.b64 p, {%2, %3};\nmov.b64 q, {%4, %4};\nmul.rn.f32x2 p, p, q;\nmov.b64 {%0, %1}, p;\n}"
      : "=f"(e0), "=f"(e1)
      : "f"(g0), "f"(g1), "f"(-1.4426950408889634f));
  asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(e0));
  asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(e1));
  asm("{\n.reg .b64 p, q;\nmov.b64 p, {%2, %3};\nmov.b64 q, {%4, %4};\nadd.rn.f32x2 p, p, q;\nmov.b64 {%0, %1}, p;\n}"
      : "=f"(e0), "=f"(e1)
      : "f"(e0), "f"(e1), "f"(1.0f));
  asm("rcp.approx.ftz.f32 %0, %0;" : "+f"(e0));
  asm("rcp.approx.ftz.f32 %0, %0;" : "+f"(e1));
  asm("{\n.reg .b64 p, q;\nmov.b64 p, {%2, %3};\nmov.b64 q, {%4, %5};\nmul.rn.f32x2 p, p, q;\nmov.b64 {%0, %1}, p;\n}"
      : "=f"(q0), "=f"(q1)
      : "f"(a0), "f"(a1), "f"(e0), "f"(e1));
}

// Producer warp pw (warps 16-19) of an out rotation CTA: copies for one tile into a stage, one commit group: the CTA's
// o rows 32 nb + [8 pw, +8) (bf16, SW128 B layout) and the gate values of tile rows [16 pw, +16) for the CTA's 128 dims.
// Row m = (token t, q head 8 h + g) = 8 t + g: the warp's o rows are the q heads of one token (o: that token's first
// row, dims [8 lane, +8)), its gate rows those of two tokens (g: the first token's row of q head 8 h + lane / 16, dims
// 128 nb + 8 (lane % 16), + the gate offset), so the caller moves both by 8 tokens per tile and the rows here are
// constant offsets. o_ok: the o rows' token is in the matrix (else zero rows); g_tok: tokens of the gate rows in it.
__device__ __forceinline__ void out_stage(uint8_t* act, __nv_bfloat16* gs, const __nv_bfloat16* o,
                                          const __nv_bfloat16* g, int64_t ld_gate, bool o_ok, int g_tok, int pw,
                                          int lane) {
  __nv_bfloat16* gd = gs + (16 * pw + (lane >> 4)) * kDims + (lane & 15) * 8;
#pragma unroll
  for (int k = 0; k < 8; ++k)  // rows 16 pw + 2k + lane / 16: token k / 4, q head 2 (k % 4) + lane / 16
    if (k / 4 < g_tok) cp_async16(gd + 2 * k * kDims, g + (k / 4) * ld_gate + (k % 4) * 4 * kHeadDim);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint8_t* d = act + act_off(8 * pw + i, lane);
    if (o_ok)
      cp_async16(d, o + i * kHeadDim);
    else
      *reinterpret_cast<uint4*>(d) = make_uint4(0, 0, 0, 0);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

// Grid (clusters of 2): pair x / 2 = de-rotation pair (kv head h = pair / gemm_x, tiles pair % gemm_x, + gemm_x, ...).
// The commit is rk_commit_kernel, launched after it.
template <SfLayout L>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(kThreads<true>, 1) out_rk_kernel(const __grid_constant__ OutRkParams p) {
  using SM = RotSmem<true>;
  constexpr int S = SM::S;
  extern __shared__ __align__(128) uint8_t smem[];
  const int gemm_ctas = 2 * kNumKvHeads * p.gemm_x;
  const int pair = blockIdx.x >> 1, nb = static_cast<int>(cluster_rank());
  const int h = pair / p.gemm_x, gx = pair % p.gemm_x;
  const int warp = q36k::warp_idx_sync(), lane = threadIdx.x & 31;  // warp-uniform role index
  constexpr int kOut = Q36K_ATTN_OUT_DIM;
  uint8_t* sm = smem + ((1024u - (q36k::smem_u32(smem) & 1023u)) & 1023u);  // 1024 B aligned, still a shared pointer
  // PDL rider: the recipe (rotation rows, mu_v) before griddepcontrol.wait; o, gate after it.
  const uint32_t tmem = rot_setup<true>(sm, p.rvt, h, nb);
  const Bars<true> bars{q36k::smem_u32(sm + SM::kBar)};
  if (warp < kEpiWarps<true>) {
    // Epilogue: out = bf16(y + mu_v), x = bf16(out / (1 + exp(-gate))), MXFP8 block = 32 dims = the warp's lanes.
    // Group grp = warp / 4 takes tile columns (rows) [16 grp, +16).
    constexpr int C = kEpiCols<true>;
    static_assert(C == 2 * kGroup && C * (kDims / 16) == 128, "a group's rows: 2 tokens; one 16 B output chunk each");
    const int ew = warp & 3, grp = warp >> 2;
    const int e = 32 * ew + lane;
    const float c_mu = p.mu_v[h * kHeadDim + nb * kDims + e];
    // Lane r < C: the scale of tile row C grp + r = (token 2 grp + r / 8 of the tile, q head 8 h + r % 8), block ew of
    // the CTA's dims.
    const int sf_tok = 2 * grp + lane / kGroup;
    const int sf_col = ((h * kGroup + lane % kGroup) * kHeadDim + nb * kDims) / 32 + ew;
    // Output chunk of the thread (t = 32 ew + lane of its group): the tile row pair 8 grp + t / 16 = rows jo, jo + 1
    // (one token, q heads jo % 8, + 1), dims [8 (t % 16), +8).
    const int jo = C * grp + 2 * (ew * 2 + lane / 16);
    const int out_tok = jo / kGroup;
    const int out_col = (h * kGroup + jo % kGroup) * kHeadDim + nb * kDims + 8 * (lane % 16);
    q36k::pdl_wait();
    q36k::pdl_trigger();
    for (int tile = gx, i = 0; tile < p.ntiles; tile += p.gemm_x, ++i) {
      uint32_t z[C];
      rot_ld_acc<true>(bars, tmem, i, z);
      // The group's gate rows (rows past the matrix hold stale bytes: their values are never stored, and each row's
      // scale and values depend on that row only).
      const __nv_bfloat16* gs =
          reinterpret_cast<const __nv_bfloat16*>(sm + SM::kGate + (i % S) * kGateBytes) + C * grp * kDims + e;
      const int t0 = tile * (kTileN / kGroup);  // the tile's first token
      {
        // x = out / (1 + exp(-g)) of the warp's C rows: all quotients first (branch-free, gate_quot), then the rare
        // inexact ones by IEEE division (one warp vote, then one warp-uniform test per row), then bf16 and the block
        // maxima.
        float v[C];
        bool bad = false;
        auto gate_in = [&](int jj, float& out, float& s) {
          out = bf16r(__fadd_rn(__uint_as_float(z[jj]), c_mu));
          s = gate_den(__bfloat162float(gs[jj * kDims]));
        };
        auto gate_g = [&](int jj) { return __bfloat162float(gs[jj * kDims]); };
#pragma unroll
        for (int jj = 0; jj < C; jj += 2) {
          gate_quot2(__uint_as_float(z[jj]), __uint_as_float(z[jj + 1]), c_mu, gate_g(jj), gate_g(jj + 1), v[jj],
                     v[jj + 1]);
          bad |= quot_bad(v[jj]) | quot_bad(v[jj + 1]);
        }
        if (__any_sync(0xffffffffu, bad)) [[unlikely]] {
          uint32_t redo = 0;  // bit jj: this lane's row jj needs the IEEE division
#pragma unroll
          for (int jj = 0; jj < C; ++jj) redo |= static_cast<uint32_t>(quot_bad(v[jj])) << jj;
          const uint32_t any = __reduce_or_sync(0xffffffffu, redo);
#pragma unroll
          for (int jj = 0; jj < C; ++jj) {
            if ((any >> jj) & 1u) {
              float out, s;
              gate_in(jj, out, s);
              if ((redo >> jj) & 1u) v[jj] = out / s;
            }
          }
        }
        uint32_t amax_mine = 0;  // lane r < C: |v| maximum (bits) of row C grp + r over the warp's 32 dims
#pragma unroll
        for (int jj = 0; jj < C; ++jj) {
          v[jj] = bf16r(v[jj]);
          // Block amax: max of |v| over the 32 dims, NaN ignored (redux .abs without .NaN, no subnormal flush; rubin
          // f429). All 32 NaN gives NaN where the former fmaxf chain gave 0: both give the scale 0 (float_to_ue8m0).
          float mx;
          asm("redux.sync.max.abs.f32 %0, %1, 0xffffffff;" : "=f"(mx) : "f"(v[jj]));
          if (lane == jj) amax_mine = __float_as_uint(mx);
        }
        // The stage's gate rows are read: release it (the MMA commit releases its B rows).
        __syncwarp();
        if (lane == 0) q36k::mbar_arrive(bars.empty(i % S));
        // Lane r < C: the UE8M0 scale of row C grp + r (stored for valid rows), its inverse broadcast per row.
        const uint32_t s = q36k::mxfp8::float_to_ue8m0(__uint_as_float(amax_mine) * (1.0f / 448.0f));
        const float inv = q36k::mxfp8::ue8m0_to_inv_scale(s);
        if (lane < C && t0 + sf_tok < p.m)
          p.xsf[q36k::mxfp8::sf_offset<L>(t0 + sf_tok, sf_col, kOut / 32)] = static_cast<uint8_t>(s);
        // Staged e4m3 bytes by row pairs: pair (jj, jj + 1) of the group at [8 grp + jj / 2][2 e] (row jj the low
        // byte), one paired convert and one 16-bit store per two values.
        uint8_t* st = sm + SM::kSt + (i & 1) * kStBytes;
#pragma unroll
        for (int jj = 0; jj < C; jj += 2)
          *reinterpret_cast<__nv_fp8x2_storage_t*>(st + (C * grp + jj) / 2 * kPairPitch + 2 * e) =
              __nv_cvt_float2_to_fp8x2(make_float2(v[jj] * __shfl_sync(0xffffffffu, inv, jj),
                                                   v[jj + 1] * __shfl_sync(0xffffffffu, inv, jj + 1)),
                                       __NV_SATFINITE, __NV_E4M3);
        switch (grp) {  // constant barrier ids (a run-time id reserves all 16)
          case 0: q36k::bar_sync(1, 128); break;
          case 1: q36k::bar_sync(2, 128); break;
          case 2: q36k::bar_sync(3, 128); break;
          default: q36k::bar_sync(4, 128); break;
        }
        // The group's C rows out: 16 B of a row pair per thread (consecutive threads read consecutive 16 B: no bank
        // conflicts), split into the two rows' 8 B (the even / odd bytes).
        if (t0 + out_tok < p.m) {
          const uint4 w = *reinterpret_cast<const uint4*>(st + jo / 2 * kPairPitch + 16 * (lane % 16));
          uint8_t* dst = p.xq + static_cast<int64_t>(t0 + out_tok) * kOut + out_col;
          *reinterpret_cast<uint2*>(dst) = make_uint2(__byte_perm(w.x, w.y, 0x6420), __byte_perm(w.z, w.w, 0x6420));
          *reinterpret_cast<uint2*>(dst + kHeadDim) =
              make_uint2(__byte_perm(w.x, w.y, 0x7531), __byte_perm(w.z, w.w, 0x7531));
        }
      }
    }
    // Pad rows of R8c4 / R128c4 scale buffers are 0 (gemm area zero_pad_sf).
    if constexpr (L != SfLayout::Linear) {
      constexpr uint32_t kb = kOut / 32, kbp = (kb + 3) / 4 * 4, ne = 32 * kEpiWarps<true>;
      const uint32_t cta = blockIdx.x, nct = gemm_ctas;
      for (uint32_t i = cta * ne + threadIdx.x; i < p.pad_rows * kbp; i += nct * ne)
        p.xsf[q36k::mxfp8::sf_offset<L>(p.m + i / kbp, i % kbp, kb)] = 0;
    }
  } else if (warp < kEpiWarps<true> + kProdWarps<true>) {
    const int pw = warp - kEpiWarps<true>;
    const uint32_t full0 = leader_addr(bars.full(0));
    // The warp's rows of tile 0 (out_stage): o token 4 nb + pw, gate tokens 2 pw, + 1; per tile + 8 tokens.
    constexpr int kTok = kTileN / kGroup;
    const __nv_bfloat16* o0 = p.o + ((4 * nb + pw) * kNumQHeads + h * kGroup) * kHeadDim + lane * 8;
    const __nv_bfloat16* g0 = p.gate + 2 * pw * p.ld_gate + (h * kGroup + (lane >> 4)) * 2 * kHeadDim + kHeadDim +
                              nb * kDims + (lane & 15) * 8;
    q36k::pdl_wait();
    q36k::pdl_trigger();
    // Copies run two tiles ahead (the stage of tile i + 2 is free once tile i + 2 - S is done); tile i is published
    // once its copy group (all but the newest) landed, and only then tile i + 2's copies are issued, so the first tile's
    // loads share the memory system with one tile's, not two.
    auto stage = [&](int tile, int i) {
      if (tile < p.ntiles) {
        warp_wait(bars.empty(i % S), ((i / S) & 1) ^ 1);
        const int t = tile * kTok;
        out_stage(sm + SM::kAct + (i % S) * kActBytes,
                  reinterpret_cast<__nv_bfloat16*>(sm + SM::kGate + (i % S) * kGateBytes),
                  o0 + static_cast<int64_t>(t) * kNumQHeads * kHeadDim, g0 + t * p.ld_gate, p.ld_gate,
                  t + 4 * nb + pw < p.m, p.m - t - 2 * pw, pw, lane);
      } else {
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
    stage(gx, 0);
    stage(gx + p.gemm_x, 1);
    for (int tile = gx, i = 0; tile < p.ntiles; tile += p.gemm_x, ++i) {
      const int s = i % S;
      asm volatile("cp.async.wait_group 1;" ::: "memory");
      publish_rows();
      if (lane == 0) {
        q36k::mbar_arrive(bars.ready(s));
        mbar_publish_leader(full0 + 8 * s);
      }
      stage(tile + 2 * p.gemm_x, i + 2);
    }
  } else if (warp == kMmaWarp<true> && nb == 0) {
    q36k::pdl_wait();
    q36k::pdl_trigger();
    rot_mma<true>(bars, q36k::smem_u32(sm + SM::kAct), tmem, p.ntiles, gx, p.gemm_x);
  }
  __syncwarp();
  rot_teardown(tmem);
}

// Dynamic shared memory: prep_rk the rotation CTA (+ 1024 B alignment slack); prep_rk_fused the larger of its rotation
// CTA (+ 1024 B) and its assembly-only CTA (kAsmSmemF); out_rk the rotation CTA.
[[maybe_unused]] constexpr int kSmemPrep = RotSmem<false>::kBytes + 1024;
[[maybe_unused]] constexpr int kSmemPrepF =
    RotSmem<false, true>::kBytes + 1024 > kAsmSmemF ? RotSmem<false, true>::kBytes + 1024 : kAsmSmemF;
[[maybe_unused]] constexpr int kSmemOut = RotSmem<true>::kBytes + 1024;

// prep_rk_fused: without / with kept images; out_rk: output-scale layouts of the o_proj GEMM's MXFP8 input
// (gemm::mxfp8_act_sf_layout).
template __global__ void prep_rk_fused_kernel<false>(PrepRkParams);
template __global__ void prep_rk_fused_kernel<true>(PrepRkParams);
template __global__ void out_rk_kernel<SfLayout::Linear>(const __grid_constant__ OutRkParams);
template __global__ void out_rk_kernel<SfLayout::R8c4>(const __grid_constant__ OutRkParams);
template __global__ void out_rk_kernel<SfLayout::R128c4>(const __grid_constant__ OutRkParams);

}  // namespace
