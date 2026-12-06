// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pre-attention op (QK norm + partial RoPE + FP8 Q + paged FP8 / NVFP4 KV write: [`prep`], [`prep_kv4`],
//! [`prep_rto`], single-store [`prep_k8v4`] with its prefill image [`image_k8v4`]), output gate ([`gate`]) and FP4
//! KV-cache simulation ([`kv_sim`]).
//!
//! Kernels: cubin `attn_prep` (`csrc/attn/attn_prep.cu`; the pre-attention op follows CentML vLLM d48687fdee
//! fused_qk_norm_rope.py).
use std::ffi::c_int;

use super::{PagedSeqs, HEAD_DIM, KV4_PAGE_BYTES, MAX_SEQS, NUM_KV_HEADS, NUM_Q_HEADS, OUT_DIM, PAGE_TOKENS};
use crate::common::{cuda, ensure};
use crate::cubins::k::attn_prep;
use crate::cubins::Kernel;
use crate::launch::{dim1, launch, Dim3, LaunchConfig, Launches};
use crate::{div_up, DevPtr, Error, Result, Stream};

// ---- Public types ---------------------------------------------------------------------------------------------------

/// Arguments of [`prep`], [`prep_kv4`] and [`prep_rto`].
#[derive(Clone, Copy, Debug)]
pub struct PrepArgs {
    pub q_fp8: DevPtr,
    pub kv_cache: Option<DevPtr>,
    pub qkv: DevPtr,
    pub q_norm_w: DevPtr,
    pub k_norm_w: DevPtr,
    pub positions: DevPtr,
    pub page_table: Option<DevPtr>,
    pub page_table_stride: i64,
    pub cu_seqlens_q: DevPtr,
    pub num_seqs: i64,
    pub num_tokens: i64,
}

/// The prefill image of the single store ([`prep_k8v4`], [`image_k8v4`]; q36k/attn.h Q36K_ATTN_K8_*): FP8 pages in the
/// `kv_cache` layout (area doc: Layouts) at `pages`, block p of batch sequence b >= `first_seq` in image page
/// `page_table[b * page_table_stride + p]` (the batch page table's rows and stride; rows below `first_seq` are never
/// read).
///
/// # Shapes
/// - `pages`: `[num_pages, PAGE_BYTES]` u8, 16-byte aligned
/// - `page_table`: `[num_seqs, page_table_stride]` i32 (the launch's `num_seqs` and `page_table_stride`), entries in
///   `0..num_pages`
/// - `first_seq` in `0..=num_seqs`
#[derive(Clone, Copy, Debug)]
pub struct K8v4Image {
    pub pages: DevPtr,
    pub num_pages: i64,
    pub page_table: DevPtr,
    pub first_seq: i64,
}

/// Arguments of [`image_k8v4`].
#[derive(Clone, Copy, Debug)]
pub struct ImageK8v4Args {
    pub image: K8v4Image,
    pub k_cache: DevPtr,
    pub v4_cache: DevPtr,
    pub num_pages: i64,
    pub seqs: PagedSeqs,
    pub num_seqs: i64,
    pub max_kv_len: i64,
}

/// FP4 KV-cache simulation formats ([`kv_sim`]; debug: q36-engine --kv-sim, quality experiments only). The FP8 cache
/// keeps its layout; values of the simulated parts are rounded to an FP4 grid, which e4m3 holds exactly for the
/// MXFP4 formats (a deployable FP4 cache with these scales would hold the same numbers). Elements e2m1(x / scale) RN
/// (ties to even), saturating at 6.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvSimFormat {
    /// e2m1 x 2^j, one power of two per 32 positions x 32 dims (positions [32i, 32i+32) of a sequence),
    /// 2^j = 2^(floor(log2 amax) - 2); amax over the block's positions written so far (an unfinished block is
    /// re-quantized from the originals, kept in `staging`, whenever it grows, as a staging buffer would do).
    Mxfp4TwoD = 1,
    /// The same scale rule per token and 32 dims.
    Mxfp4OneD = 2,
    /// e2m1 x e4m3(amax / 6) per token and 16 dims (no global scale), the product rounded to e4m3 (not exact).
    Nvfp4 = 3,
}

/// KV parts of [`prep_rto`] / [`kv_sim`] (as a bit mask: K = 1, V = 2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvParts {
    pub k: bool,
    pub v: bool,
}

impl KvParts {
    pub const NONE: KvParts = KvParts { k: false, v: false };
    pub const K: KvParts = KvParts { k: true, v: false };
    pub const V: KvParts = KvParts { k: false, v: true };
    pub const KV: KvParts = KvParts { k: true, v: true };

    /// The bit mask (K = 1, V = 2).
    pub const fn bits(self) -> i32 {
        self.k as i32 | (self.v as i32) << 1
    }
    /// The parts of a bit mask in 0..=3, else None.
    pub const fn from_bits(bits: i32) -> Option<KvParts> {
        if bits < 0 || bits > 3 {
            None
        } else {
            Some(KvParts {
                k: bits & 1 != 0,
                v: bits & 2 != 0,
            })
        }
    }
}

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// Threads of attn_prep_kernel: one warp per head row, NUM_Q_HEADS q rows, NUM_KV_HEADS k rows, NUM_KV_HEADS v rows
/// (device: `kWarps * 32`).
pub(crate) const ATTN_PREP_THREADS: u32 = ((NUM_Q_HEADS + 2 * NUM_KV_HEADS) * 32) as u32;
/// Threads of kv_sim_restore_kernel (host only).
const KV_SIM_RESTORE_THREADS: u32 = 256;
/// Threads of kv_sim_round_kernel (host only).
const KV_SIM_ROUND_THREADS: u32 = 256;
/// Threads of attn_gate_kernel (host only).
const ATTN_GATE_THREADS: u32 = 256;
/// MXFP4-2D positions per scale block; staging rows per (slot, kv head): the last two blocks.
const SIM_BLOCK: i64 = 32;
const STAGE_ROWS: i64 = 2 * SIM_BLOCK;
/// Bytes of one slot of the MXFP4-2D staging buffer (device: `kStageSlotBytes`).
pub(crate) const STAGE_SLOT_BYTES: usize = (NUM_KV_HEADS * STAGE_ROWS * 2 * HEAD_DIM) as usize;
/// Threads of attn_image_k8v4_kernel (device: `kImgThreads`).
pub(crate) const ATTN_IMAGE_K8V4_THREADS: u32 = 256;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// Tokens from which a launch packs 4 tokens per block: more loads in flight for large launches; small (decode)
/// launches keep one token per block to spread over the SMs. 512 rather than 2048: -0.4% on VR200 mixed steps of 31
/// decoders + 1700-token prefills, neutral at 256- and 800-token prefills.
const PREP_TPB4_MIN_TOKENS: i64 = 512;

/// One instantiation of attn_prep_kernel<TPB, KV4, RTO>.
#[derive(Debug)]
pub(crate) struct PrepTactic {
    /// Stable name (tests, Debug).
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    pub kernel: Kernel,
    pub threads: u32,
    /// Tokens per block (TPB).
    pub tokens_per_block: i64,
    /// NVFP4 KV write ([`prep_kv4`]).
    pub kv4: bool,
    /// KV parts written rounded to odd ([`prep_rto`]; [`KvParts::bits`]).
    pub rto: c_int,
}

/// The instantiations of [`prep`] (rto 0), [`prep_kv4`] and [`prep_rto`].
pub(crate) const PREP_TACTICS: &[PrepTactic] = &[
    PrepTactic {
        name: "fp8_tpb1",
        kernel: attn_prep::ATTN_PREP_KERNEL_1_FALSE_0,
        threads: ATTN_PREP_THREADS,
        tokens_per_block: 1,
        kv4: false,
        rto: 0,
    },
    PrepTactic {
        name: "fp8_tpb4",
        kernel: attn_prep::ATTN_PREP_KERNEL_4_FALSE_0,
        threads: ATTN_PREP_THREADS,
        tokens_per_block: 4,
        kv4: false,
        rto: 0,
    },
    PrepTactic {
        name: "kv4_tpb1",
        kernel: attn_prep::ATTN_PREP_KERNEL_1_TRUE_0,
        threads: ATTN_PREP_THREADS,
        tokens_per_block: 1,
        kv4: true,
        rto: 0,
    },
    PrepTactic {
        name: "kv4_tpb4",
        kernel: attn_prep::ATTN_PREP_KERNEL_4_TRUE_0,
        threads: ATTN_PREP_THREADS,
        tokens_per_block: 4,
        kv4: true,
        rto: 0,
    },
    PrepTactic {
        name: "rto_k_tpb1",
        kernel: attn_prep::ATTN_PREP_KERNEL_1_FALSE_1,
        threads: ATTN_PREP_THREADS,
        tokens_per_block: 1,
        kv4: false,
        rto: 1,
    },
    PrepTactic {
        name: "rto_k_tpb4",
        kernel: attn_prep::ATTN_PREP_KERNEL_4_FALSE_1,
        threads: ATTN_PREP_THREADS,
        tokens_per_block: 4,
        kv4: false,
        rto: 1,
    },
    PrepTactic {
        name: "rto_v_tpb1",
        kernel: attn_prep::ATTN_PREP_KERNEL_1_FALSE_2,
        threads: ATTN_PREP_THREADS,
        tokens_per_block: 1,
        kv4: false,
        rto: 2,
    },
    PrepTactic {
        name: "rto_v_tpb4",
        kernel: attn_prep::ATTN_PREP_KERNEL_4_FALSE_2,
        threads: ATTN_PREP_THREADS,
        tokens_per_block: 4,
        kv4: false,
        rto: 2,
    },
    PrepTactic {
        name: "rto_kv_tpb1",
        kernel: attn_prep::ATTN_PREP_KERNEL_1_FALSE_3,
        threads: ATTN_PREP_THREADS,
        tokens_per_block: 1,
        kv4: false,
        rto: 3,
    },
    PrepTactic {
        name: "rto_kv_tpb4",
        kernel: attn_prep::ATTN_PREP_KERNEL_4_FALSE_3,
        threads: ATTN_PREP_THREADS,
        tokens_per_block: 4,
        kv4: false,
        rto: 3,
    },
];

/// The instantiation for `num_tokens` rows of the KV write (kv4, rto); every (false, 0..=3) and (true, 0) has one.
fn select_prep(num_tokens: i64, kv4: bool, rto: c_int) -> &'static PrepTactic {
    let tpb = if num_tokens >= PREP_TPB4_MIN_TOKENS { 4 } else { 1 };
    PREP_TACTICS
        .iter()
        .find(|t| t.tokens_per_block == tpb && t.kv4 == kv4 && t.rto == rto)
        .unwrap_or_else(|| panic!("attn_prep_kernel<{tpb}, {kv4}, {rto}> is not instantiated"))
}

/// The instantiations of [`prep_k8v4`] (attn_prep_k8v4_kernel<TPB>; `kv4` false, `rto` 0).
pub(crate) const PREP_K8V4_TACTICS: &[PrepTactic] = &[
    PrepTactic {
        name: "k8v4_tpb1",
        kernel: attn_prep::ATTN_PREP_K8V4_KERNEL_1,
        threads: ATTN_PREP_THREADS,
        tokens_per_block: 1,
        kv4: false,
        rto: 0,
    },
    PrepTactic {
        name: "k8v4_tpb4",
        kernel: attn_prep::ATTN_PREP_K8V4_KERNEL_4,
        threads: ATTN_PREP_THREADS,
        tokens_per_block: 4,
        kv4: false,
        rto: 0,
    },
];

/// The instantiation of [`prep_k8v4`] for `num_tokens` rows (the token-per-block rule of [`select_prep`]).
fn select_prep_k8v4(num_tokens: i64) -> &'static PrepTactic {
    let tpb = if num_tokens >= PREP_TPB4_MIN_TOKENS { 4 } else { 1 };
    PREP_K8V4_TACTICS
        .iter()
        .find(|t| t.tokens_per_block == tpb)
        .expect("attn_prep_k8v4_kernel<1>, <4>")
}

/// `kernel` is one of the single-store kernels ([`prep_k8v4`], [`image_k8v4`]; `attn::kv_format_kernel`).
pub(crate) fn k8v4_kernel(kernel: Kernel) -> bool {
    kernel == attn_prep::ATTN_IMAGE_K8V4_KERNEL || PREP_K8V4_TACTICS.iter().any(|t| t.kernel == kernel)
}

/// One kv_sim_round_kernel<FMT> instantiation and what its format needs.
#[derive(Debug)]
pub(crate) struct KvSimTactic {
    /// Stable name (tests, Debug).
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    pub kernel: Kernel,
    pub threads: u32,
    pub format: KvSimFormat,
    /// kv_sim_restore_kernel first (re-quantizes unfinished blocks from the staging buffer).
    pub restore: bool,
}

/// The formats of [`kv_sim`].
pub(crate) const KV_SIM_TACTICS: &[KvSimTactic] = &[
    KvSimTactic {
        name: "mxfp4_2d",
        kernel: attn_prep::KV_SIM_ROUND_KERNEL_1,
        threads: KV_SIM_ROUND_THREADS,
        format: KvSimFormat::Mxfp4TwoD,
        restore: true,
    },
    KvSimTactic {
        name: "mxfp4_1d",
        kernel: attn_prep::KV_SIM_ROUND_KERNEL_2,
        threads: KV_SIM_ROUND_THREADS,
        format: KvSimFormat::Mxfp4OneD,
        restore: false,
    },
    KvSimTactic {
        name: "nvfp4",
        kernel: attn_prep::KV_SIM_ROUND_KERNEL_3,
        threads: KV_SIM_ROUND_THREADS,
        format: KvSimFormat::Nvfp4,
        restore: false,
    },
];

/// The instantiation of `format`.
fn select_kv_sim(format: KvSimFormat) -> &'static KvSimTactic {
    KV_SIM_TACTICS
        .iter()
        .find(|t| t.format == format)
        .expect("every KvSimFormat")
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Fused pre-attention op for every row t < num_tokens:
/// ```text
///   q, k = GemmaRMSNorm(q_h; q_norm_w), GemmaRMSNorm(k_j; k_norm_w)   (fp32, rounded to bf16)
///   q, k = NeoX RoPE on dims [0,64) with bf16 cos/sin of positions[t] * 1e7^(-i/32)  (bf16 result)
/// ```
/// q_fp8[t] = e4m3(q); for rows t < cu_seqlens_q[num_seqs]: K = e4m3(k), V = e4m3(v) are written to kv_cache at token
/// positions[t] of the row's sequence (page page_table[b][pos/128], slot pos%128). `q_norm_w`, `k_norm_w`: the
/// checkpoint's q_norm / k_norm weights (used as 1 + w). `page_table` / `kv_cache` may be None for num_seqs = 0.
/// `v4_cache` (`--kv-dtype fp8_k8v4pt`): V is also written to this FP4-V side pool (same page ids; layout and values
/// in q36k/attn.h Q36K_ATTN_V4PT_*: per (token, kv head) s = amax / 6, e2m1(v / s) RN), which
/// [`decode_dl`](super::decode_dl) reads with its `v4`.
///
/// # Shapes
/// - `q_fp8`: `[num_tokens, NUM_Q_HEADS, HEAD_DIM]` e4m3, 8-byte aligned
/// - `kv_cache`: `[*, PAGE_BYTES]` u8 (layout: area doc), 16-byte aligned, required when `num_seqs` >= 1
/// - `qkv`: `[num_tokens, QKV_DIM]` bf16, 16-byte aligned
/// - `q_norm_w`, `k_norm_w`: `[HEAD_DIM]` bf16, 16-byte aligned
/// - `positions`: `[num_tokens]` i32; `page_table`: `[num_seqs, page_table_stride]` i32, `page_table_stride` >= 1
///   (required when `num_seqs` >= 1); `cu_seqlens_q`: `[num_seqs + 1]` i32
/// - `num_seqs` in `0..=`[`MAX_SEQS`]; `num_tokens` in `0..=i32::MAX`
/// - `v4_cache`: `[*, V4PT_PAGE_BYTES]` u8, 16-byte aligned
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn prep(args: &PrepArgs, v4_cache: Option<DevPtr>, stream: Stream) -> Result<()> {
    const OP: &str = "attn::prep";
    prep_impl(OP, args, false, 0, 0, v4_cache, stream)
}

/// As [`prep`], with K and V (fp32 of the bf16 post-norm / RoPE k and the bf16 v) written to an NVFP4 kv_cache
/// (draft-only NVFP4 KV of the MTP layer, q36-engine --mtp-kv nvfp4; target layers keep FP8 KV).
///
/// Pool layout: page p at byte p * page_bytes, kv head j's block at + j * [`KV4_HEAD_BYTES`](super::KV4_HEAD_BYTES):
/// K rows [128 tokens][128 B] | V pair rows [64][256 B] | K scales [128][16 B] | V scales [128][16 B].
/// K row t: 256 e2m1 values of token t, element 2i in the low nibble of byte i; its 16-byte chunk c is stored at chunk
/// c ^ (t & 7). V pair row p: byte i = element i of token 2p (low nibble) and of token 2p+1 (high nibble); chunk c
/// stored at c ^ h(p & 3), h(x) = (x & 1) | (x & 2) << 1. (Both make the decode kernel's MMA fragment loads
/// bank-conflict free; a V byte is one f16x2 A register.) Scales: e4m3, scale byte i of token t covers its elements
/// [16i, 16i+16); value = e2m1 * scale (NVFP4 without a global scale: scale = e4m3(amax / 6) RN of the block,
/// elements e2m1(x / scale) RN saturating).
///
/// # Shapes
/// - `args`: as [`prep`], except `kv_cache`: `[*, page_bytes]` u8 (layout above), 16-byte aligned
/// - `page_bytes` >= [`KV4_PAGE_BYTES`] a multiple of 16
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn prep_kv4(args: &PrepArgs, page_bytes: usize, stream: Stream) -> Result<()> {
    const OP: &str = "attn::prep_kv4";
    prep_impl(OP, args, true, 0, page_bytes, None, stream)
}

/// As [`prep`], with the KV parts in `rto_parts` written as e4m3 rounded to odd (saturating), so that [`kv_sim`]'s
/// FP4 rounding of them equals rounding the bf16 values directly.
///
/// # Shapes
/// - `args`: as [`prep`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn prep_rto(args: &PrepArgs, rto_parts: KvParts, stream: Stream) -> Result<()> {
    const OP: &str = "attn::prep_rto";
    prep_impl(OP, args, false, rto_parts.bits(), 0, None, stream)
}

/// The operation [`prep`], [`prep_kv4`] (`kv4`, `page_bytes`) and [`prep_rto`] (`rto`) share.
///
/// # Safety
/// As [`prep`]: every device array is valid for its shapes in the current context, and `stream` is a valid stream of
/// that context.
unsafe fn prep_impl(
    op: &'static str,
    a: &PrepArgs,
    kv4: bool,
    rto: c_int,
    page_bytes: usize,
    v4_cache: Option<DevPtr>,
    stream: Stream,
) -> Result<()> {
    ensure!(
        (0..=MAX_SEQS).contains(&a.num_seqs)
            && (0..=i64::from(i32::MAX)).contains(&a.num_tokens)
            && (!kv4 || (page_bytes >= KV4_PAGE_BYTES && page_bytes.is_multiple_of(16))),
        Error::invalid_arg(
            op,
            format!(
                "num_seqs in 0..={MAX_SEQS}, num_tokens in 0..=i32::MAX, NVFP4: page_bytes >= {KV4_PAGE_BYTES} a \
                 multiple of 16"
            )
        )
    );
    if a.num_tokens == 0 {
        return Ok(());
    }
    ensure!(
        !a.qkv.is_null()
            && !a.q_norm_w.is_null()
            && !a.k_norm_w.is_null()
            && !a.positions.is_null()
            && !a.cu_seqlens_q.is_null()
            && !a.q_fp8.is_null()
            && (a.num_seqs == 0 || (a.page_table.is_some() && a.kv_cache.is_some() && a.page_table_stride > 0))
            && a.qkv.is_aligned(16)
            && a.q_norm_w.is_aligned(16)
            && a.k_norm_w.is_aligned(16)
            && a.q_fp8.is_aligned(8)
            && a.kv_cache.is_none_or(|p| p.is_aligned(16))
            && (v4_cache.is_none() || (!kv4 && v4_cache.is_some_and(|p| p.is_aligned(16)))),
        Error::invalid_arg(
            op,
            "qkv, q_norm_w, k_norm_w (16-byte aligned), positions, cu_seqlens_q and q_fp8 (8-byte aligned) non-null, \
             page_table, kv_cache (16-byte aligned) and page_table_stride > 0 for num_seqs > 0, v4_cache (16-byte \
             aligned) only with the FP8 cache"
        )
    );
    let tactic = select_prep(a.num_tokens, kv4, rto);
    let grid = div_up(a.num_tokens, tactic.tokens_per_block) as u32;
    let cfg = LaunchConfig::pdl(dim1(grid), dim1(tactic.threads), 0, stream);
    let (ns, nt, page_bytes) = (a.num_seqs as c_int, a.num_tokens as c_int, page_bytes as i64);
    let (pt, kv, v4) = (
        DevPtr::from(a.page_table),
        DevPtr::from(a.kv_cache),
        DevPtr::from(v4_cache),
    );
    let (qkv, q_norm_w, k_norm_w, positions, cu_seqlens_q, q_fp8) =
        (a.qkv, a.q_norm_w, a.k_norm_w, a.positions, a.cu_seqlens_q, a.q_fp8);
    let page_table_stride = a.page_table_stride;
    cuda(
        op,
        launch!(tactic.kernel, &cfg;
            qkv, q_norm_w, k_norm_w, positions, cu_seqlens_q, ns, pt, page_table_stride, kv, page_bytes, q_fp8, nt, v4),
    )
}

/// As [`prep`] for the single store (`--kv-dtype fp8_k8v4pt_single`, area doc: Layouts): `args.kv_cache` is the K pool
/// (`[*, K8_PAGE_BYTES]`: K = e4m3(k) of row t at page_table[b][pos/128], row pos%128, rows of HEAD_DIM bytes), V goes
/// only to the FP4-V side pool `v4_cache` (values as [`prep`]'s `v4_cache`). With `image`, the rows of sequences b >=
/// `image.first_seq` are also written as FP8 K | V rows (the bytes [`prep`] writes into kv_cache) into their image
/// pages.
///
/// # Shapes
/// - `args`: as [`prep`], except `kv_cache`: `[*, K8_PAGE_BYTES]` u8, 16-byte aligned
/// - `v4_cache`: `[*, V4PT_PAGE_BYTES]` u8, 16-byte aligned (same page ids as `kv_cache`)
/// - `image`: [`K8v4Image`] with `num_seqs` = `args.num_seqs`, `page_table_stride` = `args.page_table_stride`
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn prep_k8v4(args: &PrepArgs, v4_cache: DevPtr, image: Option<K8v4Image>, stream: Stream) -> Result<()> {
    const OP: &str = "attn::prep_k8v4";
    let a = args;
    ensure!(
        (0..=MAX_SEQS).contains(&a.num_seqs)
            && (0..=i64::from(i32::MAX)).contains(&a.num_tokens)
            && image.is_none_or(|i| (0..=a.num_seqs).contains(&i.first_seq)),
        Error::invalid_arg(
            OP,
            format!("num_seqs in 0..={MAX_SEQS}, num_tokens in 0..=i32::MAX, image.first_seq in 0..=num_seqs")
        )
    );
    if a.num_tokens == 0 {
        return Ok(());
    }
    ensure!(
        !a.qkv.is_null()
            && !a.q_norm_w.is_null()
            && !a.k_norm_w.is_null()
            && !a.positions.is_null()
            && !a.cu_seqlens_q.is_null()
            && !a.q_fp8.is_null()
            && (a.num_seqs == 0 || (a.page_table.is_some() && a.kv_cache.is_some() && a.page_table_stride > 0))
            && a.qkv.is_aligned(16)
            && a.q_norm_w.is_aligned(16)
            && a.k_norm_w.is_aligned(16)
            && a.q_fp8.is_aligned(8)
            && a.kv_cache.is_none_or(|p| p.is_aligned(16))
            && !v4_cache.is_null()
            && v4_cache.is_aligned(16)
            && image.is_none_or(|i| !i.pages.is_null() && !i.page_table.is_null() && i.pages.is_aligned(16)),
        Error::invalid_arg(
            OP,
            "qkv, q_norm_w, k_norm_w (16-byte aligned), positions, cu_seqlens_q and q_fp8 (8-byte aligned) non-null, \
             page_table, kv_cache (16-byte aligned) and page_table_stride > 0 for num_seqs > 0, v4_cache non-null \
             16-byte aligned, image pages (16-byte aligned) and page_table non-null"
        )
    );
    let tactic = select_prep_k8v4(a.num_tokens);
    let grid = div_up(a.num_tokens, tactic.tokens_per_block) as u32;
    let cfg = LaunchConfig::pdl(dim1(grid), dim1(tactic.threads), 0, stream);
    let (ns, nt) = (a.num_seqs as c_int, a.num_tokens as c_int);
    let (pt, kv) = (DevPtr::from(a.page_table), DevPtr::from(a.kv_cache));
    let (img, img_pt, first) = match image {
        Some(i) => (i.pages, i.page_table, i.first_seq as c_int),
        None => (DevPtr::NULL, DevPtr::NULL, 0),
    };
    let (qkv, q_norm_w, k_norm_w, positions, cu_seqlens_q, q_fp8) =
        (a.qkv, a.q_norm_w, a.k_norm_w, a.positions, a.cu_seqlens_q, a.q_fp8);
    let page_table_stride = a.page_table_stride;
    cuda(
        OP,
        launch!(tactic.kernel, &cfg;
            qkv, q_norm_w, k_norm_w, positions, cu_seqlens_q, ns, pt, page_table_stride, kv, q_fp8, nt, v4_cache,
            img, img_pt, first),
    )
}

/// Assembles the single store's prefill image (area doc: Layouts) of the keys before each prefill chunk: for every
/// sequence b in `image.first_seq..num_seqs` with p0 = kv_lens[b] - q_len_b > 0, image rows [0, p0) get K copied from
/// `k_cache` and V = e4m3_RN(fp32(e2m1) * s) (saturating) from the FP4-V side pool `v4_cache` (pool page
/// `seqs.page_table[b][p]`, image page `image.page_table[b][p]`), and rows [p0, 128 ceil(p0 / 128)) are zeroed. Launch it
/// before [`prep_k8v4`] writes the step's rows [p0, kv_len) into the same image (PDL: the image stores wait for the
/// predecessor; kv_lens, cu_seqlens_q and both page tables are read before, as step metadata).
///
/// # Shapes
/// - `image`: [`K8v4Image`] (`num_seqs`, `seqs.page_table_stride`)
/// - `k_cache`: `[num_pages, K8_PAGE_BYTES]` u8, 16-byte aligned; `v4_cache`: `[num_pages, V4PT_PAGE_BYTES]` u8, 16-byte
///   aligned; `num_pages` in `1..=i32::MAX`
/// - `seqs`: [`PagedSeqs`] (`seqs.cu_seqlens_q`: the batch's, absolute rows)
/// - `num_seqs` in `0..=`[`MAX_SEQS`]; `max_kv_len` >= every kv_lens[b] of the imaged sequences
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn image_k8v4(args: &ImageK8v4Args, stream: Stream) -> Result<()> {
    const OP: &str = "attn::image_k8v4";
    let a = args;
    ensure!(
        (0..=MAX_SEQS).contains(&a.num_seqs)
            && (0..=a.num_seqs).contains(&a.image.first_seq)
            && (1..=i64::from(i32::MAX)).contains(&a.num_pages)
            && a.max_kv_len >= 0,
        Error::invalid_arg(
            OP,
            format!("num_seqs in 0..={MAX_SEQS}, image.first_seq in 0..=num_seqs, num_pages in 1..=i32::MAX, max_kv_len >= 0")
        )
    );
    let num_imaged = a.num_seqs - a.image.first_seq;
    let max_pages = div_up(a.max_kv_len, PAGE_TOKENS);
    if num_imaged == 0 || max_pages == 0 {
        return Ok(());
    }
    a.seqs.check(OP)?;
    ensure!(
        !a.image.pages.is_null()
            && !a.image.page_table.is_null()
            && !a.k_cache.is_null()
            && !a.v4_cache.is_null()
            && a.image.pages.is_aligned(16)
            && a.k_cache.is_aligned(16)
            && a.v4_cache.is_aligned(16),
        Error::invalid_arg(OP, "image pages / page_table, k_cache and v4_cache non-null, 16-byte aligned")
    );
    let grid: Dim3 = [max_pages as u32, num_imaged as u32, NUM_KV_HEADS as u32];
    let cfg = LaunchConfig::pdl(grid, dim1(ATTN_IMAGE_K8V4_THREADS), 0, stream);
    let (img, img_pt, k_cache, v4_cache) = (a.image.pages, a.image.page_table, a.k_cache, a.v4_cache);
    let (pt, page_table_stride, kv_lens, cu_seqlens_q) =
        (a.seqs.page_table, a.seqs.page_table_stride, a.seqs.kv_lens, a.seqs.cu_seqlens_q);
    let first = a.image.first_seq as c_int;
    cuda(
        OP,
        launch!(attn_prep::ATTN_IMAGE_K8V4_KERNEL, &cfg;
            img, img_pt, k_cache, v4_cache, pt, page_table_stride, kv_lens, cu_seqlens_q, first),
    )
}

/// Bytes of one layer's [`KvSimFormat::Mxfp4TwoD`] staging buffer, for the shapes of [`kv_sim`] with `num_slots`
/// sequence slots (<= 0: none): [slot][kv head][64 positions][512 B] (originals of the last two 32-position blocks a
/// slot wrote). Contents need no initialization.
pub fn kv_sim_staging_bytes(num_slots: i64) -> usize {
    if num_slots > 0 {
        num_slots as usize * STAGE_SLOT_BYTES
    } else {
        0
    }
}

/// FP4-rounds the parts `parts` (not empty) of the KV the step wrote (rows < cu_seqlens_q[num_seqs], from
/// [`prep_rto`] with rto_parts = parts; batch arguments as [`prep`]), in place in kv_cache. Call after the layer's
/// attention launches (the step's own queries read its new KV in FP8, earlier KV FP4-rounded). Sequence b uses
/// staging slot slots[b] ([`KvSimFormat::Mxfp4TwoD`]: `staging` and `slots` required; otherwise unused, may be None):
/// a sequence whose first row starts inside a 32-position block must have written that block's earlier positions
/// through the same slot (the engine's resumes start at page boundaries). The rows of a sequence have consecutive
/// positions.
///
/// # Shapes
/// - `kv_cache`: `[*, PAGE_BYTES]` u8 (layout: area doc), 16-byte aligned
/// - `staging`: `[kv_sim_staging_bytes(num_slots)]` u8 for the slots used, 16-byte aligned
/// - `positions`: `[num_tokens]` i32; `page_table`: `[num_seqs, page_table_stride]` i32, `page_table_stride` >= 1;
///   `cu_seqlens_q`: `[num_seqs + 1]` i32; `slots`: `[num_seqs]` i32 (required with [`KvSimFormat::Mxfp4TwoD`], as
///   `staging`)
/// - `num_seqs` in `0..=`[`MAX_SEQS`]; `num_tokens` in `0..=i32::MAX`
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kv_sim(
    kv_cache: DevPtr,
    staging: Option<DevPtr>,
    positions: DevPtr,
    page_table: DevPtr,
    page_table_stride: i64,
    cu_seqlens_q: DevPtr,
    slots: Option<DevPtr>,
    num_seqs: i64,
    num_tokens: i64,
    format: KvSimFormat,
    parts: KvParts,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "attn::kv_sim";
    ensure!(
        (0..=MAX_SEQS).contains(&num_seqs) && (0..=i64::from(i32::MAX)).contains(&num_tokens) && parts != KvParts::NONE,
        Error::invalid_arg(
            OP,
            format!("num_seqs in 0..={MAX_SEQS}, num_tokens in 0..=i32::MAX, parts not empty")
        )
    );
    if num_tokens == 0 || num_seqs == 0 {
        return Ok(());
    }
    let tactic = select_kv_sim(format);
    ensure!(
        !kv_cache.is_null()
            && !positions.is_null()
            && !cu_seqlens_q.is_null()
            && !page_table.is_null()
            && page_table_stride > 0
            && (!tactic.restore || (staging.is_some() && slots.is_some()))
            && kv_cache.is_aligned(16)
            && staging.is_none_or(|p| p.is_aligned(16)),
        Error::invalid_arg(
            OP,
            "kv_cache (16-byte aligned), positions, cu_seqlens_q and page_table non-null, page_table_stride > 0, \
             Mxfp4TwoD: staging (16-byte aligned) and slots"
        )
    );
    let (stg, sl) = (DevPtr::from(staging), DevPtr::from(slots));
    let parts = parts.bits();
    let mut l = Launches::default();
    if tactic.restore {
        // No PDL: kv_sim_restore_kernel does not wait on griddepcontrol.
        let cfg = LaunchConfig::plain(dim1(num_seqs as u32), dim1(KV_SIM_RESTORE_THREADS), 0, stream);
        l.add(launch!(attn_prep::KV_SIM_RESTORE_KERNEL, &cfg;
            kv_cache, stg, sl, positions, cu_seqlens_q, page_table, page_table_stride, parts));
    }
    // No PDL: kv_sim_round_kernel does not wait on griddepcontrol.
    let cfg = LaunchConfig::plain(dim1(num_tokens as u32), dim1(tactic.threads), 0, stream);
    let ns = num_seqs as c_int;
    l.add(launch!(tactic.kernel, &cfg;
        kv_cache, stg, sl, positions, cu_seqlens_q, ns, page_table, page_table_stride, parts));
    l.result(OP)
}

/// Output gate, in place: out[t, h*256+d] = bf16(out * sigmoid(gate)), gate = qkv[t, h*512+256+d] (fp32 math), for
/// t < num_tokens.
///
/// # Shapes
/// - `out`: `[num_tokens, OUT_DIM]` bf16, 16-byte aligned (in place)
/// - `qkv`: `[num_tokens, QKV_DIM]` bf16, 16-byte aligned
/// - `num_tokens` >= 0
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn gate(out: DevPtr, qkv: DevPtr, num_tokens: i64, stream: Stream) -> Result<()> {
    const OP: &str = "attn::gate";
    ensure!(num_tokens >= 0, Error::invalid_arg(OP, "num_tokens >= 0"));
    if num_tokens == 0 {
        return Ok(());
    }
    ensure!(
        !out.is_null() && !qkv.is_null() && out.is_aligned(16) && qkv.is_aligned(16),
        Error::invalid_arg(OP, "out and qkv non-null 16-byte aligned")
    );
    // One thread per 8 output elements.
    let num_vecs = num_tokens * (OUT_DIM / 8);
    // No PDL: attn_gate_kernel does not wait on griddepcontrol.
    let cfg = LaunchConfig::plain(
        dim1(div_up(num_vecs, i64::from(ATTN_GATE_THREADS)) as u32),
        dim1(ATTN_GATE_THREADS),
        0,
        stream,
    );
    cuda(OP, launch!(attn_prep::ATTN_GATE_KERNEL, &cfg; out, qkv, num_vecs))
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The KV writes of [`prep`] (rto 0), [`prep_kv4`] (kv4) and [`prep_rto`] (KvParts bits).
    const WRITES: [(bool, c_int); 5] = [(false, 0), (false, 1), (false, 2), (false, 3), (true, 0)];
    const FORMATS: [KvSimFormat; 3] = [KvSimFormat::Mxfp4TwoD, KvSimFormat::Mxfp4OneD, KvSimFormat::Nvfp4];

    #[test]
    fn prep_tactics_names_unique() {
        for (i, t) in PREP_TACTICS.iter().enumerate() {
            assert!(PREP_TACTICS[..i].iter().all(|u| u.name != t.name), "{}", t.name);
        }
    }

    #[test]
    fn prep_tactics_covers_domain() {
        for (kv4, rto) in WRITES {
            for n in [0, 1, PREP_TPB4_MIN_TOKENS, i64::from(i32::MAX)] {
                let t = select_prep(n, kv4, rto);
                assert_eq!((t.kv4, t.rto), (kv4, rto));
            }
        }
        assert_eq!(KvParts::from_bits(3).map(KvParts::bits), Some(3));
    }

    #[test]
    fn prep_tactics_boundaries() {
        for (kv4, rto) in WRITES {
            assert_eq!(select_prep(1, kv4, rto).tokens_per_block, 1);
            assert_eq!(select_prep(PREP_TPB4_MIN_TOKENS - 1, kv4, rto).tokens_per_block, 1);
            assert_eq!(select_prep(PREP_TPB4_MIN_TOKENS, kv4, rto).tokens_per_block, 4);
            assert_eq!(select_prep(i64::from(i32::MAX), kv4, rto).tokens_per_block, 4);
        }
    }

    #[test]
    fn prep_tactics_reachable() {
        for t in PREP_TACTICS {
            let n = if t.tokens_per_block == 4 {
                PREP_TPB4_MIN_TOKENS
            } else {
                1
            };
            assert_eq!(select_prep(n, t.kv4, t.rto).name, t.name);
            assert!(!t.kv4 || t.rto == 0);
        }
    }

    #[test]
    fn prep_k8v4_tactics_reachable() {
        for (i, t) in PREP_K8V4_TACTICS.iter().enumerate() {
            assert!(PREP_K8V4_TACTICS[..i].iter().all(|u| u.name != t.name));
            assert!(PREP_TACTICS.iter().all(|u| u.name != t.name));
            let n = if t.tokens_per_block == 4 {
                PREP_TPB4_MIN_TOKENS
            } else {
                1
            };
            assert_eq!(select_prep_k8v4(n).name, t.name);
            assert!(k8v4_kernel(t.kernel));
        }
        assert_eq!(select_prep_k8v4(PREP_TPB4_MIN_TOKENS - 1).tokens_per_block, 1);
        assert!(PREP_TACTICS.iter().all(|t| !k8v4_kernel(t.kernel)));
    }

    #[test]
    fn kv_sim_tactics_names_unique() {
        for (i, t) in KV_SIM_TACTICS.iter().enumerate() {
            assert!(KV_SIM_TACTICS[..i].iter().all(|u| u.name != t.name), "{}", t.name);
        }
    }

    #[test]
    fn kv_sim_tactics_covers_domain() {
        for f in FORMATS {
            assert_eq!(select_kv_sim(f).format, f);
        }
    }

    #[test]
    fn kv_sim_tactics_boundaries() {
        // Only MXFP4-2D re-quantizes unfinished blocks first.
        for f in FORMATS {
            assert_eq!(select_kv_sim(f).restore, f == KvSimFormat::Mxfp4TwoD);
        }
    }

    #[test]
    fn kv_sim_tactics_reachable() {
        for t in KV_SIM_TACTICS {
            assert_eq!(select_kv_sim(t.format).name, t.name);
        }
    }
}
