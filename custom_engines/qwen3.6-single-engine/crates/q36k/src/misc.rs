// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Normalization, elementwise, embedding, gather, batched-copy and L2-prefetch operations on BF16 activations.
//!
//! Kernels:
//! - family `misc/norm.rs`: cubin `misc` (`csrc/misc/misc.cu`): [`embedding_rmsnorm`], [`rmsnorm`], [`add_rmsnorm`],
//!   [`shared_combine`], [`shared_combine_add_rmsnorm`], [`mtp_prep`]
//! - family `misc.rs`: cubin `misc` (`csrc/misc/misc.cu`): [`embedding`], [`silu_mul`], [`gather_rows`],
//!   [`gather_rows_batch`], [`copy_batch`], [`prefetch_l2`]
//!
//! Derived from CentML vLLM d48687fdee (Apache-2.0): the numerics of `misc/norm.rs` and of [`silu_mul`].
//!
//! Numerics: Gemma (1 + w) RMSNorm, fused residual-add RMSNorm, SiluAndMul, shared-expert combine and MTP pre-fc norm
//! follow CentML vLLM d48687fdee:
//! - GemmaNorm(x):      y = bf16( x32 * rsqrt(mean(x32^2) + eps) * (1 + w32) )
//! - GemmaNormAdd(x,r): s = x32 + r32; r = bf16(s); y = bf16( s * rsqrt(mean(s^2) + eps) * (1 + w32) )
//!
//! Reductions are fp32 in a fixed order that does not depend on the token count or the selected tactic
//! (deterministic, and a row gives the same bits whatever batch it is in).
//!
//! Layouts: activations are bf16 row-major; `ld_x` is the row stride of `x` in elements, a multiple of 8, `>= width`
//! (the row width); base pointers are 16-byte aligned; token ids and row indices are i32.
//!
//! Signatures: the row count (`num_tokens`, `num_rows`), then the row width (`hidden`, `inter`, `cols`).
//!
//! Graph capture: Every operation is CUDA-graph capturable; none allocates or synchronizes.

pub(crate) mod norm;

pub use norm::{
    add_rmsnorm, embedding_rmsnorm, mtp_prep, rmsnorm, shared_combine, shared_combine_add_rmsnorm, MtpPrepArgs,
    SharedCombineAddRmsnormArgs,
};

use crate::common::{cuda, ensure, ld_ok, ld_ok_msg};
use crate::cubins::k::misc;
use crate::cubins::Kernel;
use crate::launch::{dim1, launch, launch_struct, LaunchConfig, Launches};
use crate::{div_up, DevPtr, Error, Result, Stream};

// ---- Fixed dimensions and bounds ------------------------------------------------------------------------------------

/// Widest row of the normalization and combine operations (`hidden`), in elements (host only).
pub const MAX_HIDDEN: i64 = 8192;
/// Most gathers of one [`gather_rows_batch`] (device: `Q36K_GATHER_BATCH_MAX`).
pub const GATHER_ROWS_BATCH_MAX_GATHERS: usize = 4;
/// Regions per launch of [`copy_batch`] (a call takes any number of regions) (device: `Q36K_COPY_BATCH_MAX`).
pub const COPY_REGIONS_PER_LAUNCH: usize = 256;
/// Most regions of one [`prefetch_l2`] (device: `Q36K_PREFETCH_MAX`).
pub const PREFETCH_L2_MAX_REGIONS: usize = 4;

// ---- Public types ---------------------------------------------------------------------------------------------------

/// One gather of [`gather_rows_batch`]: `out[i, :cols] = input[idx[i], :cols]` (`ld_in`: the row stride of `input`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gather {
    pub out: DevPtr,
    pub ld_out: i64,
    pub input: DevPtr,
    pub ld_in: i64,
    pub cols: i64,
}

/// One region of [`copy_batch`]: `bytes` from `src` to `dst`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CopyRegion {
    pub dst: DevPtr,
    pub src: DevPtr,
    pub bytes: i64,
}

/// One region of [`prefetch_l2`]: `bytes` from `p`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefetchRegion {
    pub p: DevPtr,
    pub bytes: i64,
}

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// Gathers of one gather_kernel launch: gather j = blockIdx.y.
#[repr(C)]
pub(crate) struct GatherParams {
    pub out: [DevPtr; GATHER_ROWS_BATCH_MAX_GATHERS],
    pub input: [DevPtr; GATHER_ROWS_BATCH_MAX_GATHERS],
    pub ld_out: [i64; GATHER_ROWS_BATCH_MAX_GATHERS],
    pub ld_in: [i64; GATHER_ROWS_BATCH_MAX_GATHERS],
    pub cols: [i64; GATHER_ROWS_BATCH_MAX_GATHERS],
}

/// Regions of one copy_batch_kernel launch (7176 bytes: a large kernel parameter, > 4 KiB).
#[repr(C)]
pub(crate) struct CopyBatchParams {
    pub src: [DevPtr; COPY_REGIONS_PER_LAUNCH],
    pub dst: [DevPtr; COPY_REGIONS_PER_LAUNCH],
    pub n16: [i64; COPY_REGIONS_PER_LAUNCH],
    /// First CTA of each region; first[n] = grid.
    pub first: [i32; COPY_REGIONS_PER_LAUNCH + 1],
    pub n: i32,
}

/// Regions of one prefetch_l2_kernel launch.
#[repr(C)]
pub(crate) struct PrefetchL2Params {
    pub p: [DevPtr; PREFETCH_L2_MAX_REGIONS],
    pub bytes: [i64; PREFETCH_L2_MAX_REGIONS],
    pub n: i32,
}

/// silu_mul_kernel threads (device: `kSiluThreads`).
pub(crate) const SILU_MUL_THREADS: u32 = 256;
/// copy_batch_kernel threads (device: `kCopyThreads`).
pub(crate) const COPY_BATCH_THREADS: u32 = 256;
/// Bytes one copy_batch_kernel CTA moves: 64 KiB (device: `kCopyPiece`).
pub(crate) const COPY_PIECE_BYTES: usize = 64 << 10;
/// prefetch_l2_kernel threads (device: `kPrefetchThreads`).
pub(crate) const PREFETCH_L2_THREADS: u32 = 32;

/// Rows from which the row and gather operations take their large-batch tactic (host only).
const LARGE_ROWS: i64 = 1024;
/// Most CTAs of one copy_batch_kernel launch: the grid's x limit (host only).
const COPY_BATCH_MAX_CTAS: i64 = i32::MAX as i64;
/// Prefetch granule: a region's tail beyond a multiple of this is skipped (host only).
const PREFETCH_GRANULE_BYTES: usize = 16;
/// Prefetch bytes per prefetch_l2_kernel CTA (host only).
const PREFETCH_BYTES_PER_CTA: usize = 512 << 10;
/// Most CTAs of one prefetch_l2_kernel launch (host only).
const PREFETCH_L2_MAX_CTAS: i64 = 1024;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// One instantiation `Cfg<G, VPT, R>` of a row kernel (G threads per row holding VPT 16-byte vectors each, R rows per
/// CTA). The normalization kernels hold the whole row in registers, so G * VPT * 8 bounds the row width. Their
/// reduction order depends only on G * VPT, which both tactics of rows up to 2048 elements fix at 256 vectors, so the
/// small- and large-batch tactics give bitwise identical rows.
#[derive(Debug)]
struct RowTactic {
    /// Stable name, `cfg_<G>_<VPT>_<R>` as in the kernel key.
    #[cfg_attr(not(test), allow(dead_code))]
    name: &'static str,
    kernel: Kernel,
    /// Threads per CTA (G * R).
    threads: u32,
    /// Rows per CTA (R).
    rows_per_cta: i64,
    /// Selected only from this many rows on.
    min_rows: i64,
    /// Widest row (elements) it serves.
    max_width: i64,
}

impl RowTactic {
    /// A one-row-per-CTA normalization tactic `Cfg<G, VPT, 1>`.
    const fn norm(name: &'static str, kernel: Kernel, g: u32, vpt: i64, min_rows: i64) -> Self {
        RowTactic {
            name,
            kernel,
            threads: g,
            rows_per_cta: 1,
            min_rows,
            max_width: g as i64 * vpt * 8,
        }
    }
}

/// The first row of `tactics` that serves `num_rows` rows of `width` elements. Every table's last row serves every row
/// count up to its width, and the operations check `width` against it first.
fn first_row(tactics: &'static [RowTactic], num_rows: i64, width: i64) -> &'static RowTactic {
    tactics
        .iter()
        .find(|t| num_rows >= t.min_rows && width <= t.max_width)
        .expect("the last tactic serves every row count up to its width")
}

/// [`gather_rows`] and [`gather_rows_batch`]: the gather kernels loop over the row, so they take any width.
const GATHER_ROWS_TACTICS: &[RowTactic] = &[
    RowTactic {
        name: "cfg_32_8_2",
        kernel: misc::GATHER_KERNEL_CFG_32_8_2,
        threads: 64,
        rows_per_cta: 2,
        min_rows: LARGE_ROWS,
        max_width: i64::MAX,
    },
    RowTactic {
        name: "cfg_128_2_1",
        kernel: misc::GATHER_KERNEL_CFG_128_2_1,
        threads: 128,
        rows_per_cta: 1,
        min_rows: 0,
        max_width: i64::MAX,
    },
];

/// The tactic of [`gather_rows`] / [`gather_rows_batch`] for `num_rows` rows of at most `cols` columns.
fn select_gather_rows(num_rows: i64, cols: i64) -> &'static RowTactic {
    first_row(GATHER_ROWS_TACTICS, num_rows, cols)
}

// ---- Operations -----------------------------------------------------------------------------------------------------

fn aligned(ptrs: &[DevPtr]) -> bool {
    ptrs.iter().all(|p| p.is_aligned(16))
}

/// `ld` (the row stride named `name`) of rows `width` (named `width_name`) wide: [`ld_ok`] with multiple 8.
fn check_ld(op: &'static str, name: &str, ld: i64, width: i64, width_name: &str) -> Result<()> {
    ensure!(
        ld_ok(ld, width, 8),
        Error::invalid_arg(op, ld_ok_msg(name, width_name, 8))
    );
    Ok(())
}

/// Every pointer of `ptrs` (named `names`) 16-byte aligned.
fn check_aligned(op: &'static str, names: &str, ptrs: &[DevPtr]) -> Result<()> {
    ensure!(
        aligned(ptrs),
        Error::invalid_arg(op, format!("{names} 16-byte aligned"))
    );
    Ok(())
}

/// Embedding lookup: `out[t, :] = table[ids[t], :]` (ids in range).
///
/// # Shapes
/// - `out`: `[num_tokens, hidden]` bf16, row stride `ld_out` (a multiple of 8, `>= hidden`), 16-byte aligned
/// - `table`: `[vocab, hidden]` bf16, 16-byte aligned
/// - `ids`: `[num_tokens]` i32
/// - `num_tokens >= 0`; `hidden` a positive multiple of 8
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn embedding(
    out: DevPtr,
    ld_out: i64,
    table: DevPtr,
    ids: DevPtr,
    num_tokens: i64,
    hidden: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "misc::embedding";
    ensure!(
        num_tokens >= 0 && hidden > 0 && hidden % 8 == 0,
        Error::invalid_arg(OP, "num_tokens >= 0, hidden a positive multiple of 8")
    );
    if num_tokens == 0 {
        return Ok(());
    }
    check_ld(OP, "ld_out", ld_out, hidden, "hidden")?;
    check_aligned(OP, "out, table", &[out, table])?;
    let mut params: GatherParams = zeroed();
    params.out[0] = out;
    params.input[0] = table;
    params.ld_out[0] = ld_out;
    params.ld_in[0] = hidden;
    params.cols[0] = hidden;
    launch_gather(OP, params, 1, ids, num_tokens, hidden, stream)
}

/// `out[t, :inter] = bf16( bf16(silu(gate)) * up )` with `gate_up[t] = [gate (inter) | up (inter)]` (vLLM SiluAndMul:
/// silu rounded to bf16, the product rounded again).
///
/// # Shapes
/// - `out`: `[num_tokens, inter]` bf16, row stride `ld_out` (a multiple of 8, `>= inter`), 16-byte aligned
/// - `gate_up`: `[num_tokens, 2 * inter]` bf16, row stride `ld_gate_up` (a multiple of 8, `>= 2 * inter`), 16-byte
///   aligned
/// - `num_tokens >= 0`; `inter` a positive multiple of 8
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn silu_mul(
    out: DevPtr,
    ld_out: i64,
    gate_up: DevPtr,
    ld_gate_up: i64,
    num_tokens: i64,
    inter: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "misc::silu_mul";
    ensure!(
        num_tokens >= 0 && inter > 0 && inter % 8 == 0,
        Error::invalid_arg(OP, "num_tokens >= 0, inter a positive multiple of 8")
    );
    if num_tokens == 0 {
        return Ok(());
    }
    check_ld(OP, "ld_out", ld_out, inter, "inter")?;
    check_ld(OP, "ld_gate_up", ld_gate_up, 2 * inter, "2 * inter")?;
    check_aligned(OP, "out, gate_up", &[out, gate_up])?;
    let total_vec = num_tokens.wrapping_mul(inter / 8);
    let grid = dim1(div_up(total_vec, i64::from(SILU_MUL_THREADS)) as u32);
    let cfg = LaunchConfig::pdl(grid, dim1(SILU_MUL_THREADS), 0, stream);
    cuda(
        OP,
        launch!(misc::SILU_MUL_KERNEL, &cfg; out, ld_out, gate_up, ld_gate_up, inter, total_vec),
    )
}

/// Row gather: `out[i, :cols] = input[idx[i], :cols]` (idx in range).
///
/// # Shapes
/// - `out`: `[num_rows, cols]` bf16, row stride `ld_out` (a multiple of 8, `>= cols`), 16-byte aligned
/// - `input`: `[*, cols]` bf16, row stride `ld_input` (a multiple of 8, `>= cols`), 16-byte aligned
/// - `idx`: `[num_rows]` i32
/// - `num_rows >= 0`; `cols` a positive multiple of 8
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gather_rows(
    out: DevPtr,
    ld_out: i64,
    input: DevPtr,
    ld_input: i64,
    idx: DevPtr,
    num_rows: i64,
    cols: i64,
    stream: Stream,
) -> Result<()> {
    let g = Gather {
        out,
        ld_out,
        input,
        ld_in: ld_input,
        cols,
    };
    gather_rows_impl("misc::gather_rows", &[g], idx, num_rows, stream)
}

/// Up to [`GATHER_ROWS_BATCH_MAX_GATHERS`] gathers of the same rows in one launch: `out_j[i, :cols_j] =
/// in_j[idx[i], :cols_j]` for every gather j (each as [`gather_rows`]). No `out_j` may overlap any `in_j'` (the
/// gathers run concurrently).
///
/// # Shapes
/// - `gathers`: `1..=`[`GATHER_ROWS_BATCH_MAX_GATHERS`] entries; per entry `out` `[num_rows, cols]` bf16, row stride
///   `ld_out` (a multiple of 8, `>= cols`), 16-byte aligned; `input` `[*, cols]` bf16, row stride `ld_in` (a multiple
///   of 8, `>= cols`), 16-byte aligned; `cols` a positive multiple of 8
/// - `idx`: `[num_rows]` i32
/// - `num_rows >= 0`
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn gather_rows_batch(gathers: &[Gather], idx: DevPtr, num_rows: i64, stream: Stream) -> Result<()> {
    gather_rows_impl("misc::gather_rows_batch", gathers, idx, num_rows, stream)
}

/// [`gather_rows`] and [`gather_rows_batch`], reporting as `op`.
///
/// # Safety
/// As [`gather_rows_batch`]: every device array is valid for its shapes in the current context, and `stream` is a
/// valid stream of that context.
unsafe fn gather_rows_impl(
    op: &'static str,
    gathers: &[Gather],
    idx: DevPtr,
    num_rows: i64,
    stream: Stream,
) -> Result<()> {
    ensure!(
        (1..=GATHER_ROWS_BATCH_MAX_GATHERS).contains(&gathers.len())
            && num_rows >= 0
            && gathers.iter().all(|g| g.cols > 0 && g.cols % 8 == 0),
        Error::invalid_arg(
            op,
            format!("1..={GATHER_ROWS_BATCH_MAX_GATHERS} gathers, num_rows >= 0, cols a positive multiple of 8")
        )
    );
    if num_rows == 0 {
        return Ok(());
    }
    for g in gathers {
        check_ld(op, "ld_out", g.ld_out, g.cols, "cols")?;
        check_ld(op, "ld_in", g.ld_in, g.cols, "cols")?;
        check_aligned(op, "out, input", &[g.out, g.input])?;
    }
    let mut params: GatherParams = zeroed();
    for (j, g) in gathers.iter().enumerate() {
        params.out[j] = g.out;
        params.input[j] = g.input;
        params.ld_out[j] = g.ld_out;
        params.ld_in[j] = g.ld_in;
        params.cols[j] = g.cols;
    }
    let widest = gathers.iter().map(|g| g.cols).max().unwrap_or(0);
    launch_gather(op, params, gathers.len() as u32, idx, num_rows, widest, stream)
}

/// Device-to-device copies by SM kernels: `bytes` from `src` to `dst` per region, one launch per
/// [`COPY_REGIONS_PER_LAUNCH`] regions (passed by value). Destinations are disjoint from each other and from every
/// source. Faster than copy-engine memcpys for many MiB-sized regions (GDN checkpoint restores: ~1.8 us per 1 MiB
/// copy-engine copy).
///
/// # Shapes
/// - `copies`: any number of regions; per region `dst`, `src` `[bytes]` u8, 16-byte aligned (non-null unless
///   `bytes == 0`), `bytes` a non-negative multiple of 16
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn copy_batch(copies: &[CopyRegion], stream: Stream) -> Result<()> {
    const OP: &str = "misc::copy_batch";
    ensure!(
        copies.iter().all(|c| c.bytes >= 0 && c.bytes % 16 == 0),
        Error::invalid_arg(OP, "bytes a non-negative multiple of 16")
    );
    if copies.iter().all(|c| c.bytes == 0) {
        return Ok(());
    }
    ensure!(
        copies
            .iter()
            .all(|c| aligned(&[c.dst, c.src]) && (c.bytes == 0 || !(c.dst.is_null() || c.src.is_null()))),
        Error::invalid_arg(OP, "16-byte aligned non-null pointers")
    );
    // Plan every launch before the first one.
    let mut next = 0;
    while next < copies.len() {
        let mut params: CopyBatchParams = zeroed();
        let ctas = pack_copies(copies, &mut next, &mut params);
        ensure!(
            ctas <= COPY_BATCH_MAX_CTAS,
            Error::invalid_arg(OP, format!("more than {COPY_BATCH_MAX_CTAS} CTAs in one launch"))
        );
    }
    let mut l = Launches::default();
    let mut next = 0;
    while next < copies.len() {
        let mut params: CopyBatchParams = zeroed();
        let ctas = pack_copies(copies, &mut next, &mut params);
        if params.n == 0 {
            continue;
        }
        let cfg = LaunchConfig::pdl(dim1(ctas as u32), dim1(COPY_BATCH_THREADS), 0, stream);
        l.add(launch_struct(misc::COPY_BATCH_KERNEL, &cfg, &params));
    }
    l.result(OP)
}

/// L2 prefetch of up to [`PREFETCH_L2_MAX_REGIONS`] regions (cp.async.bulk.prefetch.L2: a cache hint; nothing is
/// written and no result depends on it), for a weight the next kernels read, issued from a side-stream branch that
/// overlaps a latency-bound kernel (e.g. out_proj during the GDN decode). Launched without PDL: it starts once its
/// stream predecessor completed. A region's tail beyond a multiple of 16 bytes is skipped.
///
/// # Shapes
/// - `regions`: `0..=`[`PREFETCH_L2_MAX_REGIONS`] entries; per region `p` `[bytes]` u8, 16-byte aligned (non-null
///   unless `bytes == 0`), `bytes >= 0`
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn prefetch_l2(regions: &[PrefetchRegion], stream: Stream) -> Result<()> {
    const OP: &str = "misc::prefetch_l2";
    ensure!(
        regions.len() <= PREFETCH_L2_MAX_REGIONS && regions.iter().all(|r| r.bytes >= 0),
        Error::invalid_arg(OP, format!("at most {PREFETCH_L2_MAX_REGIONS} regions, bytes >= 0"))
    );
    if regions.iter().all(|r| r.bytes == 0) {
        return Ok(());
    }
    ensure!(
        regions
            .iter()
            .all(|r| r.bytes == 0 || (!r.p.is_null() && r.p.is_aligned(16))),
        Error::invalid_arg(OP, "16-byte aligned non-null pointers")
    );
    let mut params: PrefetchL2Params = zeroed();
    let mut total: i64 = 0;
    for r in regions {
        let bytes = r.bytes / PREFETCH_GRANULE_BYTES as i64 * PREFETCH_GRANULE_BYTES as i64;
        if bytes == 0 {
            continue;
        }
        params.p[params.n as usize] = r.p;
        params.bytes[params.n as usize] = bytes;
        params.n += 1;
        total += bytes;
    }
    // Every region shorter than one granule: nothing to prefetch.
    if total == 0 {
        return Ok(());
    }
    let ctas = div_up(total, PREFETCH_BYTES_PER_CTA as i64).min(PREFETCH_L2_MAX_CTAS);
    // No PDL: prefetch_l2_kernel does not wait on griddepcontrol; as a plain launch it starts once its stream
    // predecessor completed.
    let cfg = LaunchConfig::plain(dim1(ctas as u32), dim1(PREFETCH_L2_THREADS), 0, stream);
    cuda(OP, launch_struct(misc::PREFETCH_L2_KERNEL, &cfg, &params))
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// All-zero parameter struct: a valid value (device pointers and integers); zeroing also keeps the padding and unused
/// entries deterministic in captured graphs.
fn zeroed<T>() -> T {
    unsafe { std::mem::zeroed() }
}

/// Launch the `num_gathers` gathers of `params` over `num_rows` rows (`widest`: the widest gather's columns).
///
/// # Safety
/// As [`gather_rows_batch`]: every device array is valid for its shapes in the current context, and `stream` is a
/// valid stream of that context.
unsafe fn launch_gather(
    op: &'static str,
    params: GatherParams,
    num_gathers: u32,
    idx: DevPtr,
    num_rows: i64,
    widest: i64,
    stream: Stream,
) -> Result<()> {
    let tactic = select_gather_rows(num_rows, widest);
    let grid = [div_up(num_rows, tactic.rows_per_cta) as u32, num_gathers, 1];
    let cfg = LaunchConfig::pdl(grid, dim1(tactic.threads), 0, stream);
    cuda(op, launch!(tactic.kernel, &cfg; params, idx, num_rows))
}

/// Pack the non-empty regions from `copies[*next..]` into `params`, up to [`COPY_REGIONS_PER_LAUNCH`] of them,
/// advancing `*next` past the regions taken (and the empty ones among them); returns the launch's CTA count (also in
/// `params.first[params.n]`).
fn pack_copies(copies: &[CopyRegion], next: &mut usize, params: &mut CopyBatchParams) -> i64 {
    let mut ctas: i64 = 0;
    while *next < copies.len() && (params.n as usize) < COPY_REGIONS_PER_LAUNCH {
        let c = &copies[*next];
        *next += 1;
        if c.bytes == 0 {
            continue;
        }
        let r = params.n as usize;
        params.src[r] = c.src;
        params.dst[r] = c.dst;
        params.n16[r] = c.bytes / 16;
        params.first[r] = ctas as i32;
        ctas += div_up(c.bytes, COPY_PIECE_BYTES as i64);
        params.n += 1;
    }
    params.first[params.n as usize] = ctas as i32;
    ctas
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const ROWS: [i64; 6] = [0, 1, LARGE_ROWS - 1, LARGE_ROWS, LARGE_ROWS + 1, 1 << 20];
    const COLS: [i64; 4] = [8, 2048, 8192, 1 << 20];

    #[test]
    fn gather_rows_tactics_names_unique() {
        for (i, t) in GATHER_ROWS_TACTICS.iter().enumerate() {
            assert!(GATHER_ROWS_TACTICS[..i].iter().all(|u| u.name != t.name), "{}", t.name);
        }
    }

    #[test]
    fn gather_rows_tactics_covers_domain() {
        for rows in ROWS {
            for cols in COLS {
                let t = select_gather_rows(rows, cols);
                assert!(rows >= t.min_rows && cols <= t.max_width, "{rows}x{cols}: {}", t.name);
            }
        }
    }

    #[test]
    fn gather_rows_tactics_boundaries() {
        let name = |rows, cols| select_gather_rows(rows, cols).name;
        assert_eq!(name(1, 8), "cfg_128_2_1");
        assert_eq!(name(LARGE_ROWS - 1, 1 << 20), "cfg_128_2_1");
        assert_eq!(name(LARGE_ROWS, 8), "cfg_32_8_2");
        assert_eq!(name(1 << 20, 1 << 20), "cfg_32_8_2");
        let threads = |rows| select_gather_rows(rows, 8).threads;
        assert_eq!((threads(1), threads(LARGE_ROWS)), (128, 64));
    }

    #[test]
    fn gather_rows_tactics_reachable() {
        for t in GATHER_ROWS_TACTICS {
            let hit = ROWS
                .iter()
                .any(|&rows| COLS.iter().any(|&cols| select_gather_rows(rows, cols).name == t.name));
            assert!(hit, "{} never selected", t.name);
        }
    }

    #[test]
    fn copy_packing_splits_at_the_region_limit_and_skips_empty_regions() {
        let region = |bytes| CopyRegion {
            dst: DevPtr::new(1 << 20),
            src: DevPtr::new(2 << 20),
            bytes,
        };
        let mut copies = vec![region(0)];
        copies.extend((0..COPY_REGIONS_PER_LAUNCH + 1).map(|_| region(COPY_PIECE_BYTES as i64 + 16)));
        let mut next = 0;
        let mut params: CopyBatchParams = zeroed();
        assert_eq!(
            pack_copies(&copies, &mut next, &mut params),
            2 * COPY_REGIONS_PER_LAUNCH as i64
        );
        assert_eq!(
            (next, params.n as usize),
            (COPY_REGIONS_PER_LAUNCH + 1, COPY_REGIONS_PER_LAUNCH)
        );
        assert_eq!(
            (params.first[1], params.n16[0]),
            (2, (COPY_PIECE_BYTES as i64 + 16) / 16)
        );
        let mut params: CopyBatchParams = zeroed();
        assert_eq!(pack_copies(&copies, &mut next, &mut params), 2);
        assert_eq!((next, params.n, params.first[1]), (copies.len(), 1, 2));
    }
}
