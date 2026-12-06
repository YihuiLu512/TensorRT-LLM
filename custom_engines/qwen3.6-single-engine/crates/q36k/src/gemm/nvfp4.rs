// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! NVFP4 small-M GEMM for the MTP draft lm_head ([`nvfp4_head`]) and its weight preparation
//! ([`prepare_nvfp4_head_rows`]).
//!
//! Kernels: cubin `gemm_nvfp4` (`csrc/gemm/nvfp4_head.cu`; q36k): `nvfp4_head_kernel<NT, S, C>` (one instantiation per
//! [`NVFP4_HEAD_TACTICS`] row) and `nvfp4_head_prep_kernel`.

use super::{
    push_max_smem, NVFP4_HEAD_CHUNK_K, NVFP4_HEAD_K_ALIGN, NVFP4_HEAD_MAX_M, NVFP4_HEAD_MAX_N, NVFP4_HEAD_N_ALIGN,
};
use crate::common::{cuda, ensure, ld_ok, ld_ok_msg, sm_count, Error, Result};
use crate::cubins::k::gemm_nvfp4;
use crate::cubins::{FuncAttr, Kernel};
use crate::launch::{dim1, launch, LaunchConfig};
use crate::{div_up, DevPtr, Stream};

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// nvfp4_head_kernel parameters (`__grid_constant__`, by value).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Params {
    pub y: DevPtr,
    pub ldy: i64,
    pub x: DevPtr,
    pub ldx: i64,
    pub wq: DevPtr,
    pub wsf: DevPtr,
    pub rs: DevPtr,
    pub m: i32,
    pub nrb: i32,
    pub kc: i32,
    pub stages: i32,
}

/// Weight bytes per chunk: 16 rows x 64 e2m1 (device: `kChunkBytes`).
pub(crate) const NVFP4_HEAD_CHUNK_BYTES: usize = 512;
/// Scale bytes per chunk: 16 rows x 4 e4m3 (device: `kChunkSfBytes`).
pub(crate) const NVFP4_HEAD_CHUNK_SF_BYTES: usize = 64;
/// nvfp4_head_kernel warps (device: `kWarps`).
pub(crate) const NVFP4_HEAD_WARPS: i64 = 16;
/// nvfp4_head_kernel threads (device: `kThreads`).
pub(crate) const NVFP4_HEAD_THREADS: u32 = 512;
/// Max dynamic shared memory of every tactic (also their function attribute, [`func_attrs`]) (host only).
pub(crate) const NVFP4_HEAD_MAX_SMEM_BYTES: u32 = 227 * 1024;
/// nvfp4_head_prep_kernel threads: one warp per row (host only: its `__launch_bounds__`).
pub(crate) const NVFP4_HEAD_PREP_THREADS: u32 = 256;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// Ring stages per warp: at least.
const MIN_STAGES: i32 = 2;

/// One instantiation of nvfp4_head_kernel.
pub(crate) struct Nvfp4HeadTactic {
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    pub kernel: Kernel,
    pub threads: u32,
    /// Token tiles of 8 rows (NT): ceil(m / 8).
    pub token_tiles: i64,
    /// K split (S): warps per row block.
    pub splits: i64,
    /// Chunks per ring stage (C).
    pub chunks: i64,
}

macro_rules! tactics {
    ($($nt:literal $s:literal $c:literal $kernel:ident),* $(,)?) => {
        &[$(Nvfp4HeadTactic {
            name: concat!("nvfp4_head_nt", $nt, "_s", $s, "_c", $c),
            kernel: gemm_nvfp4::$kernel,
            threads: NVFP4_HEAD_THREADS,
            token_tiles: $nt,
            splits: $s,
            chunks: $c,
        }),*]
    };
}

pub(crate) const NVFP4_HEAD_TACTICS: &[Nvfp4HeadTactic] = tactics![
    1 1 4 NVFP4_HEAD_KERNEL_1_1_4, 1 2 4 NVFP4_HEAD_KERNEL_1_2_4, 1 4 4 NVFP4_HEAD_KERNEL_1_4_4,
    1 1 8 NVFP4_HEAD_KERNEL_1_1_8, 1 2 8 NVFP4_HEAD_KERNEL_1_2_8, 1 4 8 NVFP4_HEAD_KERNEL_1_4_8,
    2 1 4 NVFP4_HEAD_KERNEL_2_1_4, 2 2 4 NVFP4_HEAD_KERNEL_2_2_4, 2 4 4 NVFP4_HEAD_KERNEL_2_4_4,
    2 1 8 NVFP4_HEAD_KERNEL_2_1_8, 2 2 8 NVFP4_HEAD_KERNEL_2_2_8, 2 4 8 NVFP4_HEAD_KERNEL_2_4_8,
    3 1 4 NVFP4_HEAD_KERNEL_3_1_4, 3 2 4 NVFP4_HEAD_KERNEL_3_2_4, 3 4 4 NVFP4_HEAD_KERNEL_3_4_4,
    3 1 8 NVFP4_HEAD_KERNEL_3_1_8, 3 2 8 NVFP4_HEAD_KERNEL_3_2_8, 3 4 8 NVFP4_HEAD_KERNEL_3_4_8,
    4 1 4 NVFP4_HEAD_KERNEL_4_1_4, 4 2 4 NVFP4_HEAD_KERNEL_4_2_4, 4 4 4 NVFP4_HEAD_KERNEL_4_4_4,
    4 1 8 NVFP4_HEAD_KERNEL_4_1_8, 4 2 8 NVFP4_HEAD_KERNEL_4_2_8, 4 4 8 NVFP4_HEAD_KERNEL_4_4_8,
];

// Shared memory: activations [NT][kc][2][32 lanes][16 B], the split-K partials [2][groups][S - 1][32][NT] float4, the
// rings [warps][stages][stage bytes], the ring mbarriers [warps][stages]. u32 (wrapping) arithmetic, as the kernel's.
const fn x_bytes(nt: i32, kc: i32) -> u32 {
    (nt as u32).wrapping_mul(kc as u32).wrapping_mul(2 * 32 * 16)
}
const fn red_bytes(nt: i32, s: i32) -> u32 {
    if s > 1 {
        2u32.wrapping_mul((NVFP4_HEAD_WARPS as i32 / s) as u32)
            .wrapping_mul((s - 1) as u32)
            .wrapping_mul(32)
            .wrapping_mul(nt as u32)
            .wrapping_mul(16)
    } else {
        0
    }
}
const fn ring_offset(nt: i32, s: i32, kc: i32) -> u32 {
    x_bytes(nt, kc).wrapping_add(red_bytes(nt, s))
}
const fn stage_bytes(c: i32) -> i32 {
    c * (NVFP4_HEAD_CHUNK_BYTES + NVFP4_HEAD_CHUNK_SF_BYTES) as i32
}
const fn smem_bytes(nt: i32, s: i32, kc: i32, c: i32, stages: i32) -> u32 {
    ring_offset(nt, s, kc).wrapping_add(
        (NVFP4_HEAD_WARPS as u32)
            .wrapping_mul(stages as u32)
            .wrapping_mul((stage_bytes(c) + 8) as u32),
    )
}

/// Launch plan: ring stages per warp and the dynamic shared memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Nvfp4HeadPlan {
    stages: i32,
    smem_bytes: u32,
}

/// The tactic and plan for (m, n, k) on `sms` SMs (grid = `sms` CTAs), or None if the f16 activations and
/// [`MIN_STAGES`] ring stages per warp do not fit in shared memory. Requires 1 <= m <= [`NVFP4_HEAD_MAX_M`],
/// n % [`NVFP4_HEAD_N_ALIGN`] == 0, k % [`NVFP4_HEAD_K_ALIGN`] == 0.
///
/// Stage size: 8 chunks when [`MIN_STAGES`] such stages per warp fit next to the activations, else 4. K split S: the
/// fewest rounds of row blocks per slice, min over S of ceil(num_row_blocks * S / warps) / S (ties: smaller S), among
/// the splits whose slices are whole stages; the ring then takes as many stages as fit.
fn select_nvfp4_head(m: i64, n: i64, k: i64, sms: i32) -> Option<(&'static Nvfp4HeadTactic, Nvfp4HeadPlan)> {
    let nt = div_up(m, 8) as i32;
    let num_row_blocks = n / NVFP4_HEAD_N_ALIGN;
    let kc = (k / NVFP4_HEAD_CHUNK_K) as i32;
    let warps = i64::from(sms) * NVFP4_HEAD_WARPS;
    for chunks in [8, 4] {
        let mut best: Option<(i32, f64)> = None;
        for s in [1, 2, 4] {
            if kc % (s * chunks) != 0 || smem_bytes(nt, s, kc, chunks, MIN_STAGES) > NVFP4_HEAD_MAX_SMEM_BYTES {
                continue;
            }
            let cost = div_up(num_row_blocks * i64::from(s), warps) as f64 / f64::from(s);
            if best.is_none_or(|(_, c)| cost < c) {
                best = Some((s, cost));
            }
        }
        let Some((s, _)) = best else {
            continue;
        };
        let stages = (i64::from(NVFP4_HEAD_MAX_SMEM_BYTES.wrapping_sub(ring_offset(nt, s, kc)))
            / (NVFP4_HEAD_WARPS * i64::from(stage_bytes(chunks) + 8))) as i32;
        let tactic = NVFP4_HEAD_TACTICS
            .iter()
            .find(|t| t.token_tiles == i64::from(nt) && t.splits == i64::from(s) && t.chunks == i64::from(chunks))?;
        let plan = Nvfp4HeadPlan {
            stages,
            smem_bytes: smem_bytes(nt, s, kc, chunks, stages),
        };
        return Some((tactic, plan));
    }
    None
}

/// The max dynamic shared memory of every tactic's kernel.
pub(super) fn func_attrs(out: &mut Vec<FuncAttr>) {
    for t in NVFP4_HEAD_TACTICS {
        push_max_smem(out, t.kernel, NVFP4_HEAD_MAX_SMEM_BYTES);
    }
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Bytes of the NVFP4 head's e2m1 weight elements of an `[n, k]` matrix (n k / 2), for the shapes of
/// [`prepare_nvfp4_head_rows`].
pub fn nvfp4_head_weight_bytes(n: i64, k: i64) -> usize {
    (n.wrapping_mul(k) / 2) as usize
}

/// Bytes of the NVFP4 head's e4m3 weight scales of an `[n, k]` matrix (one per 16 k elements: n k / 16), for the
/// shapes of [`prepare_nvfp4_head_rows`].
pub fn nvfp4_head_sf_bytes(n: i64, k: i64) -> usize {
    (n.wrapping_mul(k) / 16) as usize
}

/// NVFP4 head weights at load time (MTP draft lm_head, draft-only precision), prepared from bf16 rows `w_rows` = rows
/// `[row_begin, row_begin + num_rows)` of the n-row matrix (round to nearest), in kernel order (area doc: Layouts).
///
/// # Shapes
/// - `wq`: `[nvfp4_head_weight_bytes(n, k)]` u8 (e2m1 pairs)
/// - `wsf`: `[nvfp4_head_sf_bytes(n, k)]` e4m3 scale
/// - `row_scale`: `[n]` f32
/// - `w_rows`: `[num_rows, k]` bf16, contiguous, 16-byte aligned
/// - `n` a positive multiple of [`NVFP4_HEAD_N_ALIGN`]; `k` a positive multiple of [`NVFP4_HEAD_CHUNK_K`];
///   `row_begin >= 0`, `num_rows >= 0`, `row_begin + num_rows <= n`
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn prepare_nvfp4_head_rows(
    wq: DevPtr,
    wsf: DevPtr,
    row_scale: DevPtr,
    w_rows: DevPtr,
    n: i64,
    k: i64,
    row_begin: i64,
    num_rows: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "gemm::prepare_nvfp4_head_rows";
    ensure!(
        n >= NVFP4_HEAD_N_ALIGN
            && n % NVFP4_HEAD_N_ALIGN == 0
            && k >= NVFP4_HEAD_CHUNK_K
            && k % NVFP4_HEAD_CHUNK_K == 0
            && row_begin >= 0
            && num_rows >= 0
            && row_begin.wrapping_add(num_rows) <= n,
        Error::invalid_arg(
            OP,
            format!(
                "n >= {NVFP4_HEAD_N_ALIGN}, n % {NVFP4_HEAD_N_ALIGN} == 0; k >= {NVFP4_HEAD_CHUNK_K}, \
                 k % {NVFP4_HEAD_CHUNK_K} == 0; row_begin >= 0, num_rows >= 0, row_begin + num_rows <= n"
            )
        )
    );
    if num_rows == 0 {
        return Ok(());
    }
    ensure!(
        !wq.is_null() && !wsf.is_null() && !row_scale.is_null() && !w_rows.is_null() && w_rows.is_aligned(16),
        Error::invalid_arg(OP, "non-null wq, wsf, row_scale, w_rows; 16-byte aligned w_rows")
    );
    launch_prep(OP, wq, wsf, row_scale, w_rows, k, row_begin, num_rows, stream)
}

/// NVFP4 small-M GEMM `y = bf16(f16(x) (row_scale * W)^T)`: x converted to f16 with saturation, fp32 accumulation, one
/// bf16 rounding; deterministic; W from [`prepare_nvfp4_head_rows`]. Own memory-bound mma.sync kernel (persistent
/// grid, per-warp shared-memory rings of bulk-copied weight stages; PDL: one stage per warp is loaded before the wait).
///
/// # Shapes
/// - `y`: `[m, n]` bf16, row stride `ld_y` (`>= n`)
/// - `x`: `[m, k]` bf16, row stride `ld_x` (a multiple of 2, `>= k`), 4-byte aligned
/// - `wq`, `wsf`, `row_scale`: an `[n, k]` weight of [`prepare_nvfp4_head_rows`] (`wq`, `wsf` 16-byte aligned)
/// - `m` in `0..=`[`NVFP4_HEAD_MAX_M`]; `n` a positive multiple of [`NVFP4_HEAD_N_ALIGN`], `<= `[`NVFP4_HEAD_MAX_N`];
///   `k` a positive multiple of [`NVFP4_HEAD_K_ALIGN`]; [`Error::Unsupported`] where the f16 activations
///   (8 ceil(m / 8) rows x k) do not fit in shared memory next to two ring stages per warp (k <= 2048 at m = 32)
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn nvfp4_head(
    y: DevPtr,
    ld_y: i64,
    x: DevPtr,
    ld_x: i64,
    wq: DevPtr,
    wsf: DevPtr,
    row_scale: DevPtr,
    m: i64,
    n: i64,
    k: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "gemm::nvfp4_head";
    ensure!(
        (0..=NVFP4_HEAD_MAX_M).contains(&m)
            && n >= NVFP4_HEAD_N_ALIGN
            && n % NVFP4_HEAD_N_ALIGN == 0
            && n <= NVFP4_HEAD_MAX_N
            && k > 0
            && k % NVFP4_HEAD_K_ALIGN == 0,
        Error::invalid_arg(
            OP,
            format!(
                "m in 0..={NVFP4_HEAD_MAX_M}; n >= {NVFP4_HEAD_N_ALIGN}, n % {NVFP4_HEAD_N_ALIGN} == 0, \
                 n <= {NVFP4_HEAD_MAX_N}; k > 0, k % {NVFP4_HEAD_K_ALIGN} == 0"
            )
        )
    );
    if m == 0 {
        return Ok(());
    }
    ensure!(
        ld_ok(ld_x, k, 2) && ld_ok(ld_y, n, 1),
        Error::invalid_arg(
            OP,
            format!("{}; {}", ld_ok_msg("ld_x", "k", 2), ld_ok_msg("ld_y", "n", 1))
        )
    );
    ensure!(
        !y.is_null()
            && !x.is_null()
            && !wq.is_null()
            && !wsf.is_null()
            && !row_scale.is_null()
            && x.is_aligned(4)
            && wq.is_aligned(16)
            && wsf.is_aligned(16),
        Error::invalid_arg(
            OP,
            "non-null y, x, wq, wsf, row_scale; 4-byte aligned x, 16-byte aligned wq, wsf"
        )
    );
    let sms = sm_count().map_err(|r| Error::cuda(OP, r))?;
    let (tactic, plan) = select_nvfp4_head(m, n, k, sms).ok_or_else(|| {
        Error::unsupported(
            OP,
            "the f16 activations and two ring stages per warp exceed shared memory",
        )
    })?;
    let p = Params {
        y,
        ldy: ld_y,
        x,
        ldx: ld_x,
        wq,
        wsf,
        rs: row_scale,
        m: m as i32,
        nrb: (n / NVFP4_HEAD_N_ALIGN) as i32,
        kc: (k / NVFP4_HEAD_CHUNK_K) as i32,
        stages: plan.stages,
    };
    launch_head(OP, tactic, &plan, p, sms, stream)
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// Persistent grid of `sms` CTAs. Max dynamic shared memory is set at load ([`func_attrs`]).
///
/// # Safety
/// As [`nvfp4_head`]: every device array is valid for its shapes in the current context, and `stream` is a valid
/// stream of that context.
unsafe fn launch_head(
    op: &'static str,
    tactic: &Nvfp4HeadTactic,
    plan: &Nvfp4HeadPlan,
    p: Params,
    sms: i32,
    stream: Stream,
) -> Result<()> {
    let cfg = LaunchConfig::pdl(dim1(sms as u32), dim1(tactic.threads), plan.smem_bytes, stream);
    cuda(op, launch!(tactic.kernel, &cfg; p))
}

/// One CTA of [`NVFP4_HEAD_PREP_THREADS`] threads per 8 rows.
///
/// # Safety
/// As [`prepare_nvfp4_head_rows`]: every device array is valid for its shapes in the current context, and `stream` is
/// a valid stream of that context.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_prep(
    op: &'static str,
    wq: DevPtr,
    wsf: DevPtr,
    row_scale: DevPtr,
    w_rows: DevPtr,
    k: i64,
    row_begin: i64,
    num_rows: i64,
    stream: Stream,
) -> Result<()> {
    // No PDL: a load-time conversion; the kernel does not wait on griddepcontrol.
    let cfg = LaunchConfig::plain(
        dim1(div_up(num_rows, 8) as u32),
        dim1(NVFP4_HEAD_PREP_THREADS),
        0,
        stream,
    );
    cuda(
        op,
        launch!(gemm_nvfp4::NVFP4_HEAD_PREP_KERNEL, &cfg; wq, wsf, row_scale, w_rows, k, row_begin, num_rows),
    )
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const SMS: [i32; 4] = [148, 152, 208, 212];

    #[test]
    fn nvfp4_head_tactics_names_unique() {
        for (i, t) in NVFP4_HEAD_TACTICS.iter().enumerate() {
            assert!(NVFP4_HEAD_TACTICS[..i].iter().all(|u| u.name != t.name), "{}", t.name);
        }
    }

    #[test]
    fn nvfp4_head_tactics_covers_domain() {
        // One row per instantiation.
        for nt in 1..=4 {
            for s in [1, 2, 4] {
                for c in [4, 8] {
                    let n = NVFP4_HEAD_TACTICS
                        .iter()
                        .filter(|t| t.token_tiles == nt && t.splits == s && t.chunks == c)
                        .count();
                    assert_eq!(n, 1, "nt {nt} s {s} c {c}");
                }
            }
        }
        for sms in SMS {
            for m in 1..=NVFP4_HEAD_MAX_M {
                for k in [512, 1024, 2048] {
                    let (t, p) = select_nvfp4_head(m, 248320, k, sms).expect("draft lm_head shape");
                    assert_eq!(t.token_tiles, div_up(m, 8));
                    assert!(p.stages >= MIN_STAGES && p.smem_bytes <= NVFP4_HEAD_MAX_SMEM_BYTES);
                }
            }
        }
        // m = 32 activations at k 4096 do not fit next to two stages per warp.
        assert!(select_nvfp4_head(32, 248320, 4096, 212).is_none());
    }

    #[test]
    fn nvfp4_head_tactics_boundaries() {
        // Draft lm_head on 212 SMs, k 2048: 15520 row blocks over 3392 warps; S = 1 and S = 2 cost 5 rounds, S = 4
        // 4.75: S = 4 with 8-chunk stages.
        let (t, _) = select_nvfp4_head(4, 248320, 2048, 212).unwrap();
        assert_eq!((t.splits, t.chunks), (4, 8));
        // m = 32 at k 2048: 8-chunk stages no longer fit next to the activations, nor do S = 4's partials next to
        // 4-chunk ones; S = 1 wins the tie with S = 2.
        let (t, _) = select_nvfp4_head(32, 248320, 2048, 212).unwrap();
        assert_eq!((t.splits, t.chunks), (1, 4));
        // Token tiles change at multiples of 8 rows.
        for nt in 1..=4 {
            let m = 8 * nt;
            assert_eq!(select_nvfp4_head(m, 248320, 1024, 212).unwrap().0.token_tiles, nt);
            if nt < 4 {
                assert_eq!(
                    select_nvfp4_head(m + 1, 248320, 1024, 212).unwrap().0.token_tiles,
                    nt + 1
                );
            }
        }
    }

    #[test]
    fn nvfp4_head_tactics_reachable() {
        let mut reached = vec![false; NVFP4_HEAD_TACTICS.len()];
        for sms in [100, 132, 148, 152, 208, 212, 300] {
            for m in 1..=NVFP4_HEAD_MAX_M {
                for n in [16, 256, 1024, 4096, 65536, 248320, 1 << 22] {
                    for k in (1..=32).map(|i| i * NVFP4_HEAD_K_ALIGN) {
                        if let Some((t, _)) = select_nvfp4_head(m, n, k, sms) {
                            reached[NVFP4_HEAD_TACTICS.iter().position(|u| u.name == t.name).unwrap()] = true;
                        }
                    }
                }
            }
        }
        let never: Vec<&str> = NVFP4_HEAD_TACTICS
            .iter()
            .zip(reached)
            .filter(|(_, r)| !r)
            .map(|(t, _)| t.name)
            .collect();
        // Instantiated in the cubin but never selected: where their split and stage size divide k, the activations,
        // split-K partials and two ring stages per warp exceed shared memory, or another split costs fewer rounds.
        let unreachable = [
            "nvfp4_head_nt2_s4_c8",
            "nvfp4_head_nt3_s4_c8",
            "nvfp4_head_nt4_s4_c4",
            "nvfp4_head_nt4_s2_c8",
            "nvfp4_head_nt4_s4_c8",
        ];
        assert_eq!(never, unreachable);
    }
}
