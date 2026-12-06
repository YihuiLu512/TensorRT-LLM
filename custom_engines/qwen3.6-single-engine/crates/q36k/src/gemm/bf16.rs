// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! BF16 GEMM `y = bf16(x w^T)` ([`bf16`](fn@bf16)) and its tuning / testing hooks.
//!
//! Kernels: the CuTe DSL `bf16` set ([`crate::cute::bf16`]; `python/cutedsl/gemm/sm107_bf16`, CUTLASS v4.8.0's
//! persistent dense GEMM, BSD-3-Clause), one set per SM count.

use std::ffi::CStr;

use super::{BF16_ALIGN, BF16_MAX_DIM};
use crate::common::{ensure, ld_ok, ld_ok_msg, Error, Result};
use crate::cute::bf16::{self as cute_bf16, Bf16Args};
use crate::{round_up, DevPtr, Stream};

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// The shipped tactic of one [`Bf16Shipped`] row, by name.
#[derive(Debug)]
enum Bf16ShippedTactic {
    One(&'static str),
    /// Of `(tile_n, tactic)` (swap_ab tactics: the rows are the kernel's N mode) the one with the fewest padded rows
    /// ceil(m / tile_n) * tile_n, the first on ties.
    LeastPadding(&'static [(i64, &'static str)]),
}
use Bf16ShippedTactic::{LeastPadding, One};

impl Bf16ShippedTactic {
    fn name(&self, m: i64) -> &'static str {
        match self {
            One(t) => t,
            LeastPadding(c) => c.iter().min_by_key(|&&(tn, _)| round_up(m, tn)).unwrap().1,
        }
    }

    #[cfg(test)]
    fn names(&self) -> Vec<&'static str> {
        match self {
            One(t) => vec![t],
            LeastPadding(c) => c.iter().map(|&(_, t)| t).collect(),
        }
    }
}

/// One shipped table row: the tactic of (n, k) for m up to max_m.
struct Bf16Shipped {
    n: i64,
    k: i64,
    max_m: i64,
    tactic: Bf16ShippedTactic,
}

/// The shipped tactics of the engine's call sites (tactic id = index in the loaded set; every tactic serves every
/// valid shape). Rows of one (n, k) are in increasing max_m, the last one (max_m = `i64::MAX`) covering every larger
/// m; other shapes use the (n, k) with the nearest n. The ranges are the fastest tactic per range on a 212-SM VR200;
/// where two tactics are within ~4% there, the one also fast on a 208-SM GR100 is used. The router and mtp.fc use
/// split-K tactics where few output tiles would leave most SMs idle. in_proj_ba does not: the GDN gates it feeds are
/// sensitive enough to its rounding that a split-K summation order moved greedy outputs on the golden set, while the
/// non-split tactics reproduce cuBLASLt's bits there.
#[rustfmt::skip]
const BF16_SHIPPED: &[Bf16Shipped] = &[
    // lm_head (target, and the draft passes without an NVFP4 / MXFP8 draft head)
    Bf16Shipped { n: 248320, k: 2048, max_m: 32, tactic: One("cutedsl_sm107_bf16_t128x32_c2x1_1cta_swap1_rm") },
    Bf16Shipped { n: 248320, k: 2048, max_m: 256, tactic: One("cutedsl_sm107_bf16_t256x160_c2x1_2cta_swap0_rn") },
    Bf16Shipped {
        n: 248320,
        k: 2048,
        max_m: i64::MAX,
        tactic: LeastPadding(&[
            (256, "cutedsl_sm107_bf16_t256x256_c4x1_2cta_swap1_rn"),
            (224, "cutedsl_sm107_bf16_t256x224_c4x1_2cta_swap1_rn"),
            (192, "cutedsl_sm107_bf16_t256x192_c4x1_2cta_swap1_rn"),
            (160, "cutedsl_sm107_bf16_t256x160_c4x1_2cta_swap1_rn"),
        ]),
    },
    // MTP fc (above forward.rs MTP_FC_SKINNY_MAX_T rows)
    Bf16Shipped { n: 2048, k: 4096, max_m: 32, tactic: One("cutedsl_sm107_bf16_t64x32_c1x1_1cta_swap1_rm_k3_s8") },
    Bf16Shipped { n: 2048, k: 4096, max_m: 256, tactic: One("cutedsl_sm107_bf16_t128x96_c2x1_2cta_swap0_rm_k2_s8") },
    Bf16Shipped { n: 2048, k: 4096, max_m: 384, tactic: One("cutedsl_sm107_bf16_t128x64_c2x1_2cta_swap0_rm_s8") },
    Bf16Shipped { n: 2048, k: 4096, max_m: 512, tactic: One("cutedsl_sm107_bf16_t128x96_c2x1_2cta_swap0_rm_s8") },
    Bf16Shipped { n: 2048, k: 4096, max_m: 1024, tactic: One("cutedsl_sm107_bf16_t256x96_c2x1_2cta_swap0_rm_s8") },
    Bf16Shipped { n: 2048, k: 4096, max_m: 1408, tactic: One("cutedsl_sm107_bf16_t128x256_c2x1_2cta_swap0_rn") },
    Bf16Shipped { n: 2048, k: 4096, max_m: 14336, tactic: One("cutedsl_sm107_bf16_t256x160_c2x1_2cta_swap0_rn") },
    Bf16Shipped { n: 2048, k: 4096, max_m: i64::MAX, tactic: One("cutedsl_sm107_bf16_t256x256_c2x1_2cta_swap0_rn") },
    // MoE router logits (above moe::ROUTER_FUSED_MAX_TOKENS rows)
    Bf16Shipped { n: 256, k: 2048, max_m: 768, tactic: One("cutedsl_sm107_bf16_t64x32_c1x1_1cta_swap1_rm_k3_s8") },
    Bf16Shipped { n: 256, k: 2048, max_m: 3072, tactic: One("cutedsl_sm107_bf16_t128x64_c2x1_2cta_swap0_rm_s8") },
    Bf16Shipped { n: 256, k: 2048, max_m: 4096, tactic: One("cutedsl_sm107_bf16_t128x96_c2x1_2cta_swap0_rm_s8") },
    Bf16Shipped { n: 256, k: 2048, max_m: 5120, tactic: One("cutedsl_sm107_bf16_t128x128_c2x2_2cta_swap0_rn") },
    Bf16Shipped { n: 256, k: 2048, max_m: 8192, tactic: One("cutedsl_sm107_bf16_t256x96_c2x1_2cta_swap0_rm_s8") },
    Bf16Shipped { n: 256, k: 2048, max_m: i64::MAX, tactic: One("cutedsl_sm107_bf16_t128x256_c2x1_2cta_swap0_rn") },
    // GDN in_proj_ba (above forward.rs BA_SKINNY_MAX_T rows); non-split tactics only (see above)
    Bf16Shipped { n: 64, k: 2048, max_m: 14336, tactic: One("cutedsl_sm107_bf16_t128x64_c2x1_2cta_swap0_rm_s8") },
    Bf16Shipped { n: 64, k: 2048, max_m: i64::MAX, tactic: One("cutedsl_sm107_bf16_t128x64_c1x1_1cta_swap0_rm") },
];

/// The shipped (n, k) whose rows serve (n, k): itself, else the one with the nearest n (log scale; the first on ties).
fn shipped_nk(n: i64, k: i64) -> (i64, i64) {
    let row = BF16_SHIPPED.iter().find(|s| s.n == n && s.k == k).unwrap_or_else(|| {
        let d = |s: &Bf16Shipped| ((s.n as f64).ln() - (n as f64).ln()).abs();
        BF16_SHIPPED.iter().min_by(|a, b| d(a).total_cmp(&d(b))).unwrap()
    });
    (row.n, row.k)
}

/// The shipped row for (m, n, k): the first row of [`shipped_nk`]`(n, k)` with m <= max_m (its last row covers every
/// larger m, so every shape has one).
fn shipped_bf16_row(m: i64, n: i64, k: i64) -> Option<&'static Bf16Shipped> {
    let (n, k) = shipped_nk(n, k);
    let mut rows = BF16_SHIPPED.iter().filter(|s| s.n == n && s.k == k);
    rows.clone().find(|s| m <= s.max_m).or_else(|| rows.next_back())
}

/// The shipped tactic for (m, n, k) ([`shipped_bf16_row`]) in the loaded set (tactics loaded); None if the set lacks
/// it.
fn shipped_bf16(m: i64, n: i64, k: i64) -> Option<i32> {
    let name = shipped_bf16_row(m, n, k)?.tactic.name(m);
    cute_bf16::index(name).filter(|&i| i < cute_bf16::count())
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// BF16 GEMM `y = bf16(x w^T)`: bf16 in, fp32 accumulation, bf16 out (round to nearest even). The tactic depends on
/// (m, n, k) only (the shipped table). No workspace, allocation or synchronization; CUDA-graph capturable after
/// [`super::init`] (which loads the tactics; without it the first call loads them). [`Error::Unsupported`]: no CuTe
/// DSL set for this GPU's SM count, or the set lacks the shipped tactic.
///
/// # Shapes
/// - `y`: `[m, n]` bf16, row stride `ld_y` (a multiple of [`BF16_ALIGN`], `>= n`), 16-byte aligned
/// - `x`: `[m, k]` bf16, row stride `ld_x` (a multiple of [`BF16_ALIGN`], `>= k`), 16-byte aligned
/// - `w`: `[n, k]` bf16, contiguous, 16-byte aligned
/// - `m` in `0..=`[`BF16_MAX_DIM`]; `n`, `k` in `1..=`[`BF16_MAX_DIM`]; `k` a multiple of [`BF16_ALIGN`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn bf16(
    y: DevPtr,
    ld_y: i64,
    x: DevPtr,
    ld_x: i64,
    w: DevPtr,
    m: i64,
    n: i64,
    k: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "gemm::bf16";
    check_dims(OP, 0, m, n, k)?;
    if m == 0 {
        return Ok(());
    }
    check_arrays(OP, y, ld_y, x, ld_x, w, n, k)?;
    ensure_loaded(OP)?;
    let tactic =
        shipped_bf16(m, n, k).ok_or_else(|| Error::unsupported(OP, "the loaded set lacks the shipped tactic"))?;
    let args = Bf16Args {
        y,
        x,
        w,
        m,
        n,
        k,
        ld_x,
        ld_y,
    };
    cute_bf16::launch(OP, tactic, &args, stream)
}

/// Tuning / testing hook: the tactic ids [`bf16_with_tactic`] accepts for (m, n, k), m >= 1, for the shapes of
/// [`bf16`](fn@bf16): every loaded tactic (each serves every valid shape).
pub fn bf16_tactics(m: i64, n: i64, k: i64) -> Result<Vec<i32>> {
    const OP: &str = "gemm::bf16_tactics";
    check_dims(OP, 1, m, n, k)?;
    ensure_loaded(OP)?;
    Ok((0..cute_bf16::count()).collect())
}

/// Tuning / testing hook: the tactic [`bf16`](fn@bf16) runs for (m, n, k), m >= 1, for the shapes of
/// [`bf16`](fn@bf16); None if the loaded set lacks the shipped tactic.
pub fn bf16_default_tactic(m: i64, n: i64, k: i64) -> Result<Option<i32>> {
    const OP: &str = "gemm::bf16_default_tactic";
    check_dims(OP, 1, m, n, k)?;
    ensure_loaded(OP)?;
    Ok(shipped_bf16(m, n, k))
}

/// Tuning / testing hook: a tactic's name (None for an unknown id).
pub fn bf16_tactic_name(tactic: i32) -> Option<&'static CStr> {
    cute_bf16::name(tactic)
}

/// Tuning / testing hook: [`bf16`](fn@bf16) with tactic `tactic` (an id of [`bf16_tactics`]; [`Error::InvalidArg`]
/// for another id).
///
/// # Shapes
/// As [`bf16`](fn@bf16).
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn bf16_with_tactic(
    tactic: i32,
    y: DevPtr,
    ld_y: i64,
    x: DevPtr,
    ld_x: i64,
    w: DevPtr,
    m: i64,
    n: i64,
    k: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "gemm::bf16_with_tactic";
    check_dims(OP, 0, m, n, k)?;
    if m == 0 {
        return Ok(());
    }
    check_arrays(OP, y, ld_y, x, ld_x, w, n, k)?;
    ensure_loaded(OP)?;
    ensure!(
        (0..cute_bf16::count()).contains(&tactic),
        Error::invalid_arg(OP, "tactic: an id of bf16_tactics")
    );
    let args = Bf16Args {
        y,
        x,
        w,
        m,
        n,
        k,
        ld_x,
        ld_y,
    };
    cute_bf16::launch(OP, tactic, &args, stream)
}

/// The dimension scalars of every bf16 entry point: `m` in `min_m..=`[`BF16_MAX_DIM`] (0 for the operations, 1 for
/// the hooks: an empty GEMM has no tactic), `n`, `k` in `1..=`[`BF16_MAX_DIM`], `k` a multiple of [`BF16_ALIGN`].
fn check_dims(op: &'static str, min_m: i64, m: i64, n: i64, k: i64) -> Result<()> {
    let dim = |v: i64| (1..=BF16_MAX_DIM).contains(&v);
    ensure!(
        (min_m..=BF16_MAX_DIM).contains(&m) && dim(n) && dim(k) && k % BF16_ALIGN == 0,
        Error::invalid_arg(
            op,
            format!("m in {min_m}..={BF16_MAX_DIM}; n, k in 1..={BF16_MAX_DIM}; k % {BF16_ALIGN} == 0")
        )
    );
    Ok(())
}

/// The row strides and pointers of [`bf16`](fn@bf16) / [`bf16_with_tactic`].
#[allow(clippy::too_many_arguments)]
fn check_arrays(op: &'static str, y: DevPtr, ld_y: i64, x: DevPtr, ld_x: i64, w: DevPtr, n: i64, k: i64) -> Result<()> {
    ensure!(
        ld_ok(ld_x, k, BF16_ALIGN) && ld_ok(ld_y, n, BF16_ALIGN),
        Error::invalid_arg(
            op,
            format!(
                "{}; {}",
                ld_ok_msg("ld_x", "k", BF16_ALIGN),
                ld_ok_msg("ld_y", "n", BF16_ALIGN)
            )
        )
    );
    let aligned = |p: DevPtr| !p.is_null() && p.is_aligned(16);
    ensure!(
        aligned(y) && aligned(x) && aligned(w),
        Error::invalid_arg(op, "non-null 16-byte aligned y, x, w")
    );
    Ok(())
}

/// The tactics, loaded on first use: [`Error::Unsupported`] without a CuTe DSL set for this GPU's SM count.
fn ensure_loaded(op: &'static str) -> Result<()> {
    cute_bf16::load().result(op)?;
    ensure!(
        cute_bf16::count() > 0,
        Error::unsupported(op, "no CuTe DSL BF16 GEMM tactics for this GPU")
    );
    Ok(())
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The tactic name of the shipped row for (m, n, k).
    fn shipped_name(m: i64, n: i64, k: i64) -> &'static str {
        shipped_bf16_row(m, n, k).expect("every shape has a row").tactic.name(m)
    }

    #[test]
    fn bf16_shipped_keys_unique() {
        for (i, s) in BF16_SHIPPED.iter().enumerate() {
            assert!(
                BF16_SHIPPED[..i]
                    .iter()
                    .all(|p| (p.n, p.k, p.max_m) != (s.n, s.k, s.max_m)),
                "n {} k {} max_m {}",
                s.n,
                s.k,
                s.max_m
            );
        }
    }

    #[test]
    fn bf16_shipped_covers_domain() {
        for (i, s) in BF16_SHIPPED.iter().enumerate() {
            let earlier = BF16_SHIPPED[..i].iter().filter(|p| p.n == s.n && p.k == s.k);
            assert!(
                earlier.clone().all(|p| p.max_m < s.max_m),
                "n {} k {}: m bounds not increasing",
                s.n,
                s.k
            );
            let last = BF16_SHIPPED.iter().rfind(|p| p.n == s.n && p.k == s.k).unwrap();
            assert_eq!(last.max_m, i64::MAX, "n {} k {}: last range", s.n, s.k);
        }
        assert_eq!(shipped_nk(200_000, 1024), (248320, 2048));
        assert_eq!(shipped_nk(40, 512), (64, 2048));
        let names: Vec<&str> = (0..).map_while(cute_bf16::name).map(|s| s.to_str().unwrap()).collect();
        if names.is_empty() {
            eprintln!("skipped: the build has no CuTe DSL BF16 GEMM tactics");
            return;
        }
        for s in BF16_SHIPPED {
            for t in s.tactic.names() {
                assert!(names.contains(&t), "n {} k {}: {t} is not an exported tactic", s.n, s.k);
            }
        }
    }

    #[test]
    fn bf16_shipped_boundaries() {
        // Range boundaries pick what the table says.
        let mut lo = (0, 0, 1);
        for s in BF16_SHIPPED {
            if (lo.0, lo.1) != (s.n, s.k) {
                lo = (s.n, s.k, 1);
            }
            for m in [lo.2, s.max_m.min(1 << 20)] {
                assert_eq!(shipped_name(m, s.n, s.k), s.tactic.name(m), "n {} k {} m {m}", s.n, s.k);
            }
            lo.2 = s.max_m.saturating_add(1);
        }
        let lm = &BF16_SHIPPED[2].tactic;
        assert_eq!(lm.name(129), "cutedsl_sm107_bf16_t256x160_c4x1_2cta_swap1_rn");
        assert_eq!(lm.name(448), "cutedsl_sm107_bf16_t256x224_c4x1_2cta_swap1_rn");
        assert_eq!(lm.name(768), "cutedsl_sm107_bf16_t256x256_c4x1_2cta_swap1_rn");
        assert_eq!(lm.name(1152), "cutedsl_sm107_bf16_t256x192_c4x1_2cta_swap1_rn");
        assert_eq!(
            shipped_name(32, 248320, 2048),
            "cutedsl_sm107_bf16_t128x32_c2x1_1cta_swap1_rm"
        );
        assert_eq!(
            shipped_name(33, 248320, 2048),
            "cutedsl_sm107_bf16_t256x160_c2x1_2cta_swap0_rn"
        );
    }

    #[test]
    fn bf16_shipped_reachable() {
        // Every row is the first with m <= max_m at its own max_m.
        for (i, s) in BF16_SHIPPED.iter().enumerate() {
            let m = s.max_m.min(1 << 20);
            let first = BF16_SHIPPED
                .iter()
                .position(|p| p.n == s.n && p.k == s.k && m <= p.max_m);
            assert_eq!(first, Some(i), "n {} k {} max_m {}", s.n, s.k, s.max_m);
        }
    }
}
