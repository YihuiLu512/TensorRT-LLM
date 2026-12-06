// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Row normalization and shared-expert combine (GemmaNorm, GemmaNormAdd, the shared-expert combine and the MTP pre-fc
//! norm; numerics: the [`misc`](crate::misc) area doc); each operation selects its instantiation from its tactic table
//! by row count and width.
//!
//! Kernels: cubin `misc` (`csrc/misc/misc.cu`; numerics of CentML vLLM d48687fdee, Apache-2.0): the one-row-per-CTA
//! kernels `Cfg<G, VPT, 1>`.

use super::{check_aligned, check_ld, first_row, RowTactic, LARGE_ROWS, MAX_HIDDEN};
use crate::common::{cuda, ensure};
use crate::cubins::k::misc;
use crate::launch::{dim1, launch, LaunchConfig};
use crate::{div_up, DevPtr, Error, Result, Stream};

// ---- Public types ---------------------------------------------------------------------------------------------------

/// Arguments of [`shared_combine_add_rmsnorm`].
#[derive(Clone, Copy, Debug)]
pub struct SharedCombineAddRmsnormArgs {
    pub out: DevPtr,
    pub ld_out: i64,
    pub residual: DevPtr,
    pub ld_residual: i64,
    pub routed: DevPtr,
    pub ld_routed: i64,
    pub shared: DevPtr,
    pub ld_shared: i64,
    pub x: DevPtr,
    pub ld_x: i64,
    pub w_gate: DevPtr,
    pub w_norm: DevPtr,
    pub num_tokens: i64,
    pub hidden: i64,
    pub eps: f32,
}

/// Arguments of [`mtp_prep`].
#[derive(Clone, Copy, Debug)]
pub struct MtpPrepArgs {
    pub out: DevPtr,
    pub ld_out: i64,
    pub h: DevPtr,
    pub ld_h: i64,
    pub table: DevPtr,
    pub w_emb: DevPtr,
    pub w_hidden: DevPtr,
    pub ids: DevPtr,
    pub h_rows: Option<DevPtr>,
    pub num_tokens: i64,
    pub hidden: i64,
    pub eps: f32,
}

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// The four normalization tactics of one kernel (its `CFG_<G>_<VPT>_1` instantiations): the 64-thread row from
/// [`LARGE_ROWS`] rows of up to 2048 elements, else the narrowest that holds the row.
macro_rules! norm_tactics {
    ($g64:ident, $g128:ident, $g256v2:ident, $g256v4:ident) => {
        [
            RowTactic::norm("cfg_64_4_1", misc::$g64, 64, 4, LARGE_ROWS),
            RowTactic::norm("cfg_128_2_1", misc::$g128, 128, 2, 0),
            RowTactic::norm("cfg_256_2_1", misc::$g256v2, 256, 2, 0),
            RowTactic::norm("cfg_256_4_1", misc::$g256v4, 256, 4, 0),
        ]
    };
}

const EMBEDDING_RMSNORM_TACTICS: &[RowTactic] = &norm_tactics!(
    EMBEDDING_RMSNORM_KERNEL_CFG_64_4_1,
    EMBEDDING_RMSNORM_KERNEL_CFG_128_2_1,
    EMBEDDING_RMSNORM_KERNEL_CFG_256_2_1,
    EMBEDDING_RMSNORM_KERNEL_CFG_256_4_1
);
const RMSNORM_TACTICS: &[RowTactic] = &norm_tactics!(
    RMSNORM_KERNEL_CFG_64_4_1,
    RMSNORM_KERNEL_CFG_128_2_1,
    RMSNORM_KERNEL_CFG_256_2_1,
    RMSNORM_KERNEL_CFG_256_4_1
);
const ADD_RMSNORM_TACTICS: &[RowTactic] = &norm_tactics!(
    ADD_RMSNORM_KERNEL_CFG_64_4_1,
    ADD_RMSNORM_KERNEL_CFG_128_2_1,
    ADD_RMSNORM_KERNEL_CFG_256_2_1,
    ADD_RMSNORM_KERNEL_CFG_256_4_1
);
const SHARED_COMBINE_TACTICS: &[RowTactic] = &norm_tactics!(
    SHARED_COMBINE_KERNEL_CFG_64_4_1,
    SHARED_COMBINE_KERNEL_CFG_128_2_1,
    SHARED_COMBINE_KERNEL_CFG_256_2_1,
    SHARED_COMBINE_KERNEL_CFG_256_4_1
);
const SHARED_COMBINE_ADD_RMSNORM_TACTICS: &[RowTactic] = &norm_tactics!(
    SHARED_COMBINE_ADD_RMSNORM_KERNEL_CFG_64_4_1,
    SHARED_COMBINE_ADD_RMSNORM_KERNEL_CFG_128_2_1,
    SHARED_COMBINE_ADD_RMSNORM_KERNEL_CFG_256_2_1,
    SHARED_COMBINE_ADD_RMSNORM_KERNEL_CFG_256_4_1
);
/// mtp_prep (the launcher's `Layout<128, 128>`) keeps the 128-thread row at every row count; the bundle has no
/// 64-thread mtp_prep.
const MTP_PREP_TACTICS: &[RowTactic] = &[
    RowTactic::norm("cfg_128_2_1", misc::MTP_PREP_KERNEL_CFG_128_2_1, 128, 2, 0),
    RowTactic::norm("cfg_256_2_1", misc::MTP_PREP_KERNEL_CFG_256_2_1, 256, 2, 0),
    RowTactic::norm("cfg_256_4_1", misc::MTP_PREP_KERNEL_CFG_256_4_1, 256, 4, 0),
];

/// The tactic of [`embedding_rmsnorm`] for `num_tokens` rows of `hidden` elements (`hidden` checked first).
fn select_embedding_rmsnorm(num_tokens: i64, hidden: i64) -> &'static RowTactic {
    first_row(EMBEDDING_RMSNORM_TACTICS, num_tokens, hidden)
}

/// The tactic of [`rmsnorm`] for `num_tokens` rows of `hidden` elements (`hidden` checked first).
fn select_rmsnorm(num_tokens: i64, hidden: i64) -> &'static RowTactic {
    first_row(RMSNORM_TACTICS, num_tokens, hidden)
}

/// The tactic of [`add_rmsnorm`] for `num_tokens` rows of `hidden` elements (`hidden` checked first).
fn select_add_rmsnorm(num_tokens: i64, hidden: i64) -> &'static RowTactic {
    first_row(ADD_RMSNORM_TACTICS, num_tokens, hidden)
}

/// The tactic of [`shared_combine`] for `num_tokens` rows of `hidden` elements (`hidden` checked first).
fn select_shared_combine(num_tokens: i64, hidden: i64) -> &'static RowTactic {
    first_row(SHARED_COMBINE_TACTICS, num_tokens, hidden)
}

/// The tactic of [`shared_combine_add_rmsnorm`] for `num_tokens` rows of `hidden` elements (`hidden` checked first).
fn select_shared_combine_add_rmsnorm(num_tokens: i64, hidden: i64) -> &'static RowTactic {
    first_row(SHARED_COMBINE_ADD_RMSNORM_TACTICS, num_tokens, hidden)
}

/// The tactic of [`mtp_prep`] for `num_tokens` rows of `hidden` elements (`hidden` checked first).
fn select_mtp_prep(num_tokens: i64, hidden: i64) -> &'static RowTactic {
    first_row(MTP_PREP_TACTICS, num_tokens, hidden)
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// `hidden` of the normalization and combine operations: a multiple of 8 in `8..=MAX_HIDDEN`.
fn hidden_ok(hidden: i64) -> bool {
    hidden > 0 && hidden % 8 == 0 && hidden <= MAX_HIDDEN
}

fn bad_hidden(op: &'static str) -> Error {
    Error::invalid_arg(
        op,
        format!("num_tokens >= 0, hidden a multiple of 8 in 8..={MAX_HIDDEN}"),
    )
}

/// Layer-0 entry: `residual[t] = table[ids[t]]; out[t] = GemmaNorm(residual[t]; w)`.
///
/// # Shapes
/// - `out`: `[num_tokens, hidden]` bf16, row stride `ld_out` (a multiple of 8, `>= hidden`), 16-byte aligned
/// - `residual`: `[num_tokens, hidden]` bf16, row stride `ld_residual` (a multiple of 8, `>= hidden`), 16-byte aligned
/// - `table`: `[vocab, hidden]` bf16, 16-byte aligned
/// - `w`: `[hidden]` bf16, 16-byte aligned
/// - `ids`: `[num_tokens]` i32
/// - `num_tokens >= 0`; `hidden` a multiple of 8 in `8..=`[`MAX_HIDDEN`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn embedding_rmsnorm(
    out: DevPtr,
    ld_out: i64,
    residual: DevPtr,
    ld_residual: i64,
    table: DevPtr,
    w: DevPtr,
    ids: DevPtr,
    num_tokens: i64,
    hidden: i64,
    eps: f32,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "misc::embedding_rmsnorm";
    ensure!(num_tokens >= 0 && hidden_ok(hidden), bad_hidden(OP));
    if num_tokens == 0 {
        return Ok(());
    }
    check_ld(OP, "ld_out", ld_out, hidden, "hidden")?;
    check_ld(OP, "ld_residual", ld_residual, hidden, "hidden")?;
    check_aligned(OP, "out, residual, table, w", &[out, residual, table, w])?;
    let tactic = select_embedding_rmsnorm(num_tokens, hidden);
    let hidden_i32 = hidden as i32;
    let grid = dim1(div_up(num_tokens, tactic.rows_per_cta) as u32);
    let cfg = LaunchConfig::pdl(grid, dim1(tactic.threads), 0, stream);
    cuda(
        OP,
        launch!(
            tactic.kernel,
            &cfg;
            out, ld_out, residual, ld_residual, table, ids, w, num_tokens, hidden_i32, eps
        ),
    )
}

/// `out = GemmaNorm(x; w)`. In place (`out == x`, same row stride) allowed.
///
/// # Shapes
/// - `out`: `[num_tokens, hidden]` bf16, row stride `ld_out` (a multiple of 8, `>= hidden`), 16-byte aligned
/// - `x`: `[num_tokens, hidden]` bf16, row stride `ld_x` (a multiple of 8, `>= hidden`), 16-byte aligned
/// - `w`: `[hidden]` bf16, 16-byte aligned
/// - `num_tokens >= 0`; `hidden` a multiple of 8 in `8..=`[`MAX_HIDDEN`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn rmsnorm(
    out: DevPtr,
    ld_out: i64,
    x: DevPtr,
    ld_x: i64,
    w: DevPtr,
    num_tokens: i64,
    hidden: i64,
    eps: f32,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "misc::rmsnorm";
    ensure!(num_tokens >= 0 && hidden_ok(hidden), bad_hidden(OP));
    if num_tokens == 0 {
        return Ok(());
    }
    check_ld(OP, "ld_out", ld_out, hidden, "hidden")?;
    check_ld(OP, "ld_x", ld_x, hidden, "hidden")?;
    check_aligned(OP, "out, x, w", &[out, x, w])?;
    let tactic = select_rmsnorm(num_tokens, hidden);
    let hidden_i32 = hidden as i32;
    let grid = dim1(div_up(num_tokens, tactic.rows_per_cta) as u32);
    let cfg = LaunchConfig::pdl(grid, dim1(tactic.threads), 0, stream);
    cuda(
        OP,
        launch!(
            tactic.kernel,
            &cfg;
            out, ld_out, x, ld_x, w, num_tokens, hidden_i32, eps
        ),
    )
}

/// GemmaNormAdd: `residual` is updated in place to `bf16(x + residual)`; `out` is the norm of the fp32 sum. `out`
/// may alias `x` (same row stride).
///
/// # Shapes
/// - `out`: `[num_tokens, hidden]` bf16, row stride `ld_out` (a multiple of 8, `>= hidden`), 16-byte aligned
/// - `residual`: `[num_tokens, hidden]` bf16, row stride `ld_residual` (a multiple of 8, `>= hidden`), 16-byte aligned
/// - `x`: `[num_tokens, hidden]` bf16, row stride `ld_x` (a multiple of 8, `>= hidden`), 16-byte aligned
/// - `w`: `[hidden]` bf16, 16-byte aligned
/// - `num_tokens >= 0`; `hidden` a multiple of 8 in `8..=`[`MAX_HIDDEN`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn add_rmsnorm(
    out: DevPtr,
    ld_out: i64,
    residual: DevPtr,
    ld_residual: i64,
    x: DevPtr,
    ld_x: i64,
    w: DevPtr,
    num_tokens: i64,
    hidden: i64,
    eps: f32,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "misc::add_rmsnorm";
    ensure!(num_tokens >= 0 && hidden_ok(hidden), bad_hidden(OP));
    if num_tokens == 0 {
        return Ok(());
    }
    check_ld(OP, "ld_out", ld_out, hidden, "hidden")?;
    check_ld(OP, "ld_residual", ld_residual, hidden, "hidden")?;
    check_ld(OP, "ld_x", ld_x, hidden, "hidden")?;
    check_aligned(OP, "out, residual, x, w", &[out, residual, x, w])?;
    let tactic = select_add_rmsnorm(num_tokens, hidden);
    let hidden_i32 = hidden as i32;
    let grid = dim1(div_up(num_tokens, tactic.rows_per_cta) as u32);
    let cfg = LaunchConfig::pdl(grid, dim1(tactic.threads), 0, stream);
    cuda(
        OP,
        launch!(
            tactic.kernel,
            &cfg;
            out, ld_out, residual, ld_residual, x, ld_x, w, num_tokens, hidden_i32, eps
        ),
    )
}

/// Shared-expert combine: `g = bf16(dot(x[t], w_gate))` (the BF16 shared_expert_gate linear, fp32 accumulation),
/// `out[t] = bf16( routed[t] + sigmoid(g) * shared[t] )` (fp32 math, one rounding). `x` is the MoE input (the
/// post-attention-norm output), `w_gate` the shared_expert_gate weight. `out` may alias `routed`.
///
/// # Shapes
/// - `out`, `routed`, `shared`, `x`: `[num_tokens, hidden]` bf16, row strides `ld_out`, `ld_routed`, `ld_shared`,
///   `ld_x` (each a multiple of 8, `>= hidden`), 16-byte aligned
/// - `w_gate`: `[hidden]` bf16, 16-byte aligned
/// - `num_tokens >= 0`; `hidden` a multiple of 8 in `8..=`[`MAX_HIDDEN`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn shared_combine(
    out: DevPtr,
    ld_out: i64,
    routed: DevPtr,
    ld_routed: i64,
    shared: DevPtr,
    ld_shared: i64,
    x: DevPtr,
    ld_x: i64,
    w_gate: DevPtr,
    num_tokens: i64,
    hidden: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "misc::shared_combine";
    ensure!(num_tokens >= 0 && hidden_ok(hidden), bad_hidden(OP));
    if num_tokens == 0 {
        return Ok(());
    }
    check_ld(OP, "ld_out", ld_out, hidden, "hidden")?;
    check_ld(OP, "ld_routed", ld_routed, hidden, "hidden")?;
    check_ld(OP, "ld_shared", ld_shared, hidden, "hidden")?;
    check_ld(OP, "ld_x", ld_x, hidden, "hidden")?;
    check_aligned(OP, "out, routed, shared, x, w_gate", &[out, routed, shared, x, w_gate])?;
    let tactic = select_shared_combine(num_tokens, hidden);
    let hidden_i32 = hidden as i32;
    let grid = dim1(div_up(num_tokens, tactic.rows_per_cta) as u32);
    let cfg = LaunchConfig::pdl(grid, dim1(tactic.threads), 0, stream);
    cuda(
        OP,
        launch!(
            tactic.kernel,
            &cfg;
            out, ld_out, routed, ld_routed, shared, ld_shared, x, ld_x, w_gate, num_tokens, hidden_i32
        ),
    )
}

/// Shared-expert combine fused into the next GemmaNormAdd: `m = routed + sigmoid(g) * shared` (fp32, `g` as in
/// [`shared_combine`]); `s = m + residual; residual = bf16(s); out = bf16(norm(s) * (1 + w_norm))`. Matches the
/// inductor-fused vLLM graph (no intermediate bf16 rounding of `m`). `out` may alias `routed` or `x` (same row stride).
///
/// # Shapes
/// - `out`, `residual`, `routed`, `shared`, `x`: `[num_tokens, hidden]` bf16, row strides `ld_out`, `ld_residual`,
///   `ld_routed`, `ld_shared`, `ld_x` (each a multiple of 8, `>= hidden`), 16-byte aligned
/// - `w_gate`, `w_norm`: `[hidden]` bf16, 16-byte aligned
/// - `num_tokens >= 0`; `hidden` a multiple of 8 in `8..=`[`MAX_HIDDEN`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn shared_combine_add_rmsnorm(args: &SharedCombineAddRmsnormArgs, stream: Stream) -> Result<()> {
    const OP: &str = "misc::shared_combine_add_rmsnorm";
    let SharedCombineAddRmsnormArgs {
        out,
        ld_out,
        residual,
        ld_residual,
        routed,
        ld_routed,
        shared,
        ld_shared,
        x,
        ld_x,
        w_gate,
        w_norm,
        num_tokens,
        hidden,
        eps,
    } = *args;
    ensure!(num_tokens >= 0 && hidden_ok(hidden), bad_hidden(OP));
    if num_tokens == 0 {
        return Ok(());
    }
    check_ld(OP, "ld_out", ld_out, hidden, "hidden")?;
    check_ld(OP, "ld_residual", ld_residual, hidden, "hidden")?;
    check_ld(OP, "ld_routed", ld_routed, hidden, "hidden")?;
    check_ld(OP, "ld_shared", ld_shared, hidden, "hidden")?;
    check_ld(OP, "ld_x", ld_x, hidden, "hidden")?;
    check_aligned(
        OP,
        "out, residual, routed, shared, x, w_gate, w_norm",
        &[out, residual, routed, shared, x, w_gate, w_norm],
    )?;
    let tactic = select_shared_combine_add_rmsnorm(num_tokens, hidden);
    let hidden_i32 = hidden as i32;
    let grid = dim1(div_up(num_tokens, tactic.rows_per_cta) as u32);
    let cfg = LaunchConfig::pdl(grid, dim1(tactic.threads), 0, stream);
    cuda(
        OP,
        launch!(
            tactic.kernel,
            &cfg;
            out, ld_out, residual, ld_residual, routed, ld_routed, shared, ld_shared, x, ld_x, w_gate, w_norm,
            num_tokens, hidden_i32, eps
        ),
    )
}

/// MTP pre-fc input: `out[t, :hidden] = GemmaNorm(table[ids[t]]; w_emb)`, `out[t, hidden:2*hidden] =
/// GemmaNorm(h[r(t)]; w_hidden)` with `r(t) = h_rows[t]` (in range), or `t` without `h_rows` (the MTP rows' hidden
/// inputs are read in place instead of gathered by a separate launch).
///
/// # Shapes
/// - `out`: `[num_tokens, 2 * hidden]` bf16, row stride `ld_out` (a multiple of 8, `>= 2 * hidden`), 16-byte aligned
/// - `h`: `[*, hidden]` bf16, row stride `ld_h` (a multiple of 8, `>= hidden`), 16-byte aligned (`[num_tokens, hidden]`
///   without `h_rows`)
/// - `table`: `[vocab, hidden]` bf16, 16-byte aligned
/// - `w_emb`, `w_hidden`: `[hidden]` bf16, 16-byte aligned
/// - `ids`, `h_rows`: `[num_tokens]` i32
/// - `num_tokens >= 0`; `hidden` a multiple of 8 in `8..=`[`MAX_HIDDEN`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn mtp_prep(args: &MtpPrepArgs, stream: Stream) -> Result<()> {
    const OP: &str = "misc::mtp_prep";
    let MtpPrepArgs {
        out,
        ld_out,
        h,
        ld_h,
        table,
        w_emb,
        w_hidden,
        ids,
        h_rows,
        num_tokens,
        hidden,
        eps,
    } = *args;
    let h_rows = DevPtr::from(h_rows);
    ensure!(num_tokens >= 0 && hidden_ok(hidden), bad_hidden(OP));
    if num_tokens == 0 {
        return Ok(());
    }
    check_ld(OP, "ld_out", ld_out, 2 * hidden, "2 * hidden")?;
    check_ld(OP, "ld_h", ld_h, hidden, "hidden")?;
    check_aligned(OP, "out, table, h, w_emb, w_hidden", &[out, table, h, w_emb, w_hidden])?;
    let tactic = select_mtp_prep(num_tokens, hidden);
    let hidden_i32 = hidden as i32;
    let grid = dim1(div_up(num_tokens, tactic.rows_per_cta) as u32);
    let cfg = LaunchConfig::pdl(grid, dim1(tactic.threads), 0, stream);
    cuda(
        OP,
        launch!(
            tactic.kernel,
            &cfg;
            out, ld_out, table, ids, h, ld_h, h_rows, w_emb, w_hidden, num_tokens, hidden_i32, eps
        ),
    )
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    type Select = fn(i64, i64) -> &'static RowTactic;

    /// The six normalization tables (one per operation), with their selection functions.
    const TABLES: [(&str, &[RowTactic], Select); 6] = [
        ("embedding_rmsnorm", EMBEDDING_RMSNORM_TACTICS, select_embedding_rmsnorm),
        ("rmsnorm", RMSNORM_TACTICS, select_rmsnorm),
        ("add_rmsnorm", ADD_RMSNORM_TACTICS, select_add_rmsnorm),
        ("shared_combine", SHARED_COMBINE_TACTICS, select_shared_combine),
        (
            "shared_combine_add_rmsnorm",
            SHARED_COMBINE_ADD_RMSNORM_TACTICS,
            select_shared_combine_add_rmsnorm,
        ),
        ("mtp_prep", MTP_PREP_TACTICS, select_mtp_prep),
    ];
    const ROWS: [i64; 6] = [1, 2, LARGE_ROWS - 1, LARGE_ROWS, LARGE_ROWS + 1, 1 << 20];

    /// The dispatch the tables replaced: (G, VPT) of `Layout<small, large>` for `num_rows` rows of `nvec` vectors.
    fn legacy_cfg(mtp: bool, num_rows: i64, nvec: i64) -> (u32, i64) {
        let (small, large) = if mtp { ((128, 2), (128, 2)) } else { ((128, 2), (64, 4)) };
        if nvec <= 256 {
            if num_rows >= LARGE_ROWS {
                large
            } else {
                small
            }
        } else if nvec <= 512 {
            (256, 2)
        } else {
            (256, 4)
        }
    }

    #[test]
    fn norm_tactics_names_unique() {
        for (op, table, _) in TABLES {
            for (i, t) in table.iter().enumerate() {
                assert!(table[..i].iter().all(|u| u.name != t.name), "{op}: {}", t.name);
            }
        }
    }

    /// Every valid shape gets a tactic that serves it, the one the replaced `Layout` dispatch launched.
    #[test]
    fn norm_tactics_covers_domain() {
        for (op, _, select) in TABLES {
            for hidden in (8..=MAX_HIDDEN).step_by(8) {
                for rows in ROWS {
                    let t = select(rows, hidden);
                    assert!(
                        rows >= t.min_rows && hidden <= t.max_width,
                        "{op} {rows}x{hidden}: {}",
                        t.name
                    );
                    let (g, vpt) = legacy_cfg(op == "mtp_prep", rows, hidden / 8);
                    assert_eq!(t.name, format!("cfg_{g}_{vpt}_1"), "{op} {rows}x{hidden}");
                    assert_eq!((t.threads, t.rows_per_cta, t.max_width), (g, 1, i64::from(g) * vpt * 8));
                }
            }
        }
    }

    #[test]
    fn norm_tactics_boundaries() {
        let name = |rows, hidden| select_rmsnorm(rows, hidden).name;
        assert_eq!(name(LARGE_ROWS - 1, 2048), "cfg_128_2_1");
        assert_eq!(name(LARGE_ROWS, 2048), "cfg_64_4_1");
        assert_eq!(name(LARGE_ROWS, 2056), "cfg_256_2_1");
        assert_eq!(name(1, 4096), "cfg_256_2_1");
        assert_eq!(name(1, 4104), "cfg_256_4_1");
        assert_eq!(name(1, MAX_HIDDEN), "cfg_256_4_1");
        assert_eq!(select_mtp_prep(1 << 20, 2048).name, "cfg_128_2_1");
    }

    #[test]
    fn norm_tactics_reachable() {
        for (op, table, select) in TABLES {
            for t in table {
                let hit = (8..=MAX_HIDDEN)
                    .step_by(8)
                    .any(|hidden| ROWS.iter().any(|&rows| select(rows, hidden).name == t.name));
                assert!(hit, "{op}: {} never selected", t.name);
            }
        }
    }
}
