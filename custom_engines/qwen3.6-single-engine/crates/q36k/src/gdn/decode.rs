// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! GDN decode / verify ([`decode`] and its variants [`decode_small`], [`decode_mid`], [`decode_mid3`]),
//! [`prefetch_state`] and [`commit`].
//!
//! Kernels: cubin `gdn_decode` (`csrc/gdn/gdn_decode.cu`).

use super::{
    Batch, Ckpt, Mxfp8, QuantLayout, State, BA_DIM, CONV_DIM, DECODE_MID3_MAX_Q_LEN, DECODE_MID_MAX_SEQS,
    DECODE_SMALL_MAX_SEQS, HEAD_DIM, LAYER_PARAMS_BYTES, MAX_Q_LEN, MAX_SEQS, NUM_K_HEADS, NUM_V_HEADS,
};
use crate::common::{cuda, ensure, ld_ok, ld_ok_msg, sm_count};
use crate::cubins::k::gdn_decode;
use crate::cubins::{FuncAttr, Kernel};
use crate::ffi::*;
use crate::launch::{dim1, launch, launch_struct, LaunchAttr, LaunchConfig};
use crate::{div_up, DevPtr, Error, Result, Stream, HIDDEN};

// ---- Public types ---------------------------------------------------------------------------------------------------

/// Arguments of [`decode`], [`decode_small`], [`decode_mid`] and [`decode_mid3`] (shapes: [`decode`]).
#[derive(Clone, Copy, Debug)]
pub struct DecodeArgs {
    pub out: Option<DevPtr>,
    pub ld_out: i64,
    pub quant: Option<Mxfp8>,
    pub state: State,
    pub ckpt: Ckpt,
    pub qkvz: DevPtr,
    pub ld_qkvz: i64,
    pub ba: Option<DevPtr>,
    pub ld_ba: i64,
    pub xn: Option<DevPtr>,
    pub ld_xn: i64,
    pub w_ba: Option<DevPtr>,
    pub params: DevPtr,
    pub batch: Batch,
    pub num_commit: DevPtr,
    pub num_seqs: i64,
    pub max_q_len: i64,
}

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// Kernel parameters of decode_kernel / small / mid / mid3 / commit_conv (by value; 256 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DecodeParams {
    pub qkvz: DevPtr,
    pub ld_qkvz: i64,
    pub ba: DevPtr,
    pub ld_ba: i64,
    pub xn: DevPtr,
    pub ld_xn: i64,
    pub w_ba: DevPtr,
    pub out: DevPtr,
    pub ld_out: i64,
    pub xq: DevPtr,
    pub xsf: DevPtr,
    pub q_m: i64,
    pub par: DevPtr,
    pub st: State,
    pub ck: Ckpt,
    pub b: Batch,
    pub n_commit: DevPtr,
    pub nseq: i32,
    pub max_q: i32,
    pub commit: i32,
    pub pdl: i32,
    pub fold: i32,
}

impl DecodeParams {
    /// All-zero params, padding included.
    fn zeroed() -> Self {
        // SAFETY: device addresses / integers only; all-zero is a valid value.
        unsafe { std::mem::zeroed() }
    }
}

/// prefetch_state_kernel's two extra regions (w_ba, params).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PrefetchStateParams {
    pub p: [DevPtr; 2],
    pub bytes: [i64; 2],
}

/// decode_kernel threads: 22 warps (device: `kNT`).
pub(crate) const DECODE_THREADS: u32 = 704;
/// mid_decode_kernel threads (device: `kMidNT`).
pub(crate) const MID_DECODE_THREADS: u32 = 512;
/// mid3_decode_kernel threads (device: `kM3NT`).
pub(crate) const MID3_DECODE_THREADS: u32 = 256;
/// small_decode_kernel threads (device: `kSmNT`).
pub(crate) const SMALL_DECODE_THREADS: u32 = 256;
/// small_decode_kernel cluster size (device: `kSmCl`).
pub(crate) const SMALL_DECODE_CLUSTER: u32 = 8;
/// commit_conv_kernel threads (host only: the kernel's `__launch_bounds__(128)`).
const COMMIT_CONV_THREADS: u32 = 128;
/// prefetch_state_kernel threads (host only: the kernel's `__launch_bounds__(32)`).
const PREFETCH_STATE_THREADS: u32 = 32;
/// prefetch_state_kernel chunks per sequence (device: `kPfSeqChunks`).
pub(crate) const PF_SEQ_CHUNKS: i64 = 84;
/// prefetch_state_kernel chunk bytes (device: `kPfChunk`).
pub(crate) const PF_CHUNK_BYTES: usize = 16384;
/// Dynamic shared memory of decode_kernel<QL, 5, 6> (device: `Lay<5, 6>::kSmBytes`).
pub(crate) const DECODE_5_6_SMEM_BYTES: u32 = 195904;
/// ... of decode_kernel<QL, 6, 6> (device: `Lay<6, 6>::kSmBytes`).
pub(crate) const DECODE_6_6_SMEM_BYTES: u32 = 216896;
/// ... of decode_kernel<QL, 7, 7> (device: `Lay<7, 7>::kSmBytes`).
pub(crate) const DECODE_7_7_SMEM_BYTES: u32 = 226592;
/// ... of decode_kernel<QL, 1, 7> (device: `Lay<1, 7>::kSmBytes`).
pub(crate) const DECODE_1_7_SMEM_BYTES: u32 = 178272;
/// Dynamic shared memory of mid_decode_kernel<QL, 5, 6> (device: `MidLay<5, 6>::kSmBytes`).
pub(crate) const MID_DECODE_5_6_SMEM_BYTES: u32 = 100224;
/// ... of mid_decode_kernel<QL, 6, 6> (device: `MidLay<6, 6>::kSmBytes`).
pub(crate) const MID_DECODE_6_6_SMEM_BYTES: u32 = 106896;
/// ... of mid_decode_kernel<QL, 7, 7> (device: `MidLay<7, 7>::kSmBytes`).
pub(crate) const MID_DECODE_7_7_SMEM_BYTES: u32 = 110128;
/// Dynamic shared memory of mid3_decode_kernel<QL, 5, 6> (device: `Mid3Lay<5, 6>::kSmBytes`).
pub(crate) const MID3_DECODE_5_6_SMEM_BYTES: u32 = 67456;
/// ... of mid3_decode_kernel<QL, 6, 6> (device: `Mid3Lay<6, 6>::kSmBytes`).
pub(crate) const MID3_DECODE_6_6_SMEM_BYTES: u32 = 74128;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// A decode kernel family: one public operation each; grid and kernel parameters differ per family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeFamily {
    /// decode_kernel ([`decode`]): persistent grid min(units, SMs); parameters (state TMA map, params).
    Persistent,
    /// small_decode_kernel ([`decode_small`]): one cluster per unit; parameters (params).
    Small,
    /// mid_decode_kernel ([`decode_mid`]): one CTA per unit; parameters (state TMA map, params).
    Mid,
    /// mid3_decode_kernel ([`decode_mid3`]): one CTA per unit, three per SM; parameters (state TMA map, params).
    Mid3,
}

impl DecodeFamily {
    /// The error op string of the family's operation.
    const fn op(self) -> &'static str {
        match self {
            Self::Persistent => "gdn::decode",
            Self::Small => "gdn::decode_small",
            Self::Mid => "gdn::decode_mid",
            Self::Mid3 => "gdn::decode_mid3",
        }
    }
    /// Bound of `num_seqs`.
    const fn max_seqs(self) -> i64 {
        match self {
            Self::Persistent => MAX_SEQS,
            Self::Small => DECODE_SMALL_MAX_SEQS,
            Self::Mid | Self::Mid3 => DECODE_MID_MAX_SEQS,
        }
    }
    /// Bound of `max_q_len`: the largest `max_q_len` of the family's tactics.
    const fn max_q_len(self) -> i64 {
        match self {
            Self::Mid3 => DECODE_MID3_MAX_Q_LEN,
            _ => MAX_Q_LEN,
        }
    }
    /// The kernels take the state pool's TMA map.
    const fn state_map(self) -> bool {
        !matches!(self, Self::Small)
    }
}

/// One decode specialization: kernel template <QL, MQ, NP[, kSnC]> per output format (N of them) and its launch
/// geometry.
#[derive(Debug)]
struct DecodeTactic<const N: usize> {
    /// Stable name (tests).
    #[cfg_attr(not(test), allow(dead_code))]
    name: &'static str,
    /// Per output format, indexed by [`QuantLayout`] (QL).
    kernels: [Kernel; N],
    threads: u32,
    /// CTAs per cluster (1: no cluster launch attribute).
    cluster: u32,
    /// Dynamic shared memory (0: static only; else also its max-dynamic-smem function attribute).
    smem_bytes: u32,
    /// Function attribute: preferred shared-memory carveout 100%.
    full_carveout: bool,
    family: DecodeFamily,
    /// Largest `max_q_len` it serves (MQ; NQ of small_decode_kernel): it is selected for `max_q_len` above the
    /// previous row's of its family up to this.
    max_q_len: i64,
    /// The compact S_n pass (kSnC; persistent kernel only, by [`compact_sn`]).
    compact: bool,
}

/// The decode tactics of all families. Instantiations: (MQ, NP) = (5, 6) for max_q_len <= 5, (6, 6), (7, 7); small:
/// NQ = 6 for max_q_len <= 6, else 7; mid3: (5, 6), (6, 6).
const DECODE_TACTICS: &[DecodeTactic<3>] = &[
    DecodeTactic {
        name: "decode_mq5",
        kernels: [
            gdn_decode::Q36K_GDN_DECODE_KERNEL_0_5_6_FALSE,
            gdn_decode::Q36K_GDN_DECODE_KERNEL_1_5_6_FALSE,
            gdn_decode::Q36K_GDN_DECODE_KERNEL_2_5_6_FALSE,
        ],
        threads: DECODE_THREADS,
        cluster: 1,
        smem_bytes: DECODE_5_6_SMEM_BYTES,
        full_carveout: false,
        family: DecodeFamily::Persistent,
        max_q_len: 5,
        compact: false,
    },
    DecodeTactic {
        name: "decode_mq5_compact",
        kernels: [
            gdn_decode::Q36K_GDN_DECODE_KERNEL_0_5_6_TRUE,
            gdn_decode::Q36K_GDN_DECODE_KERNEL_1_5_6_TRUE,
            gdn_decode::Q36K_GDN_DECODE_KERNEL_2_5_6_TRUE,
        ],
        threads: DECODE_THREADS,
        cluster: 1,
        smem_bytes: DECODE_5_6_SMEM_BYTES,
        full_carveout: false,
        family: DecodeFamily::Persistent,
        max_q_len: 5,
        compact: true,
    },
    DecodeTactic {
        name: "decode_mq6",
        kernels: [
            gdn_decode::Q36K_GDN_DECODE_KERNEL_0_6_6_FALSE,
            gdn_decode::Q36K_GDN_DECODE_KERNEL_1_6_6_FALSE,
            gdn_decode::Q36K_GDN_DECODE_KERNEL_2_6_6_FALSE,
        ],
        threads: DECODE_THREADS,
        cluster: 1,
        smem_bytes: DECODE_6_6_SMEM_BYTES,
        full_carveout: false,
        family: DecodeFamily::Persistent,
        max_q_len: 6,
        compact: false,
    },
    DecodeTactic {
        name: "decode_mq6_compact",
        kernels: [
            gdn_decode::Q36K_GDN_DECODE_KERNEL_0_6_6_TRUE,
            gdn_decode::Q36K_GDN_DECODE_KERNEL_1_6_6_TRUE,
            gdn_decode::Q36K_GDN_DECODE_KERNEL_2_6_6_TRUE,
        ],
        threads: DECODE_THREADS,
        cluster: 1,
        smem_bytes: DECODE_6_6_SMEM_BYTES,
        full_carveout: false,
        family: DecodeFamily::Persistent,
        max_q_len: 6,
        compact: true,
    },
    DecodeTactic {
        name: "decode_mq7",
        kernels: [
            gdn_decode::Q36K_GDN_DECODE_KERNEL_0_7_7_FALSE,
            gdn_decode::Q36K_GDN_DECODE_KERNEL_1_7_7_FALSE,
            gdn_decode::Q36K_GDN_DECODE_KERNEL_2_7_7_FALSE,
        ],
        threads: DECODE_THREADS,
        cluster: 1,
        smem_bytes: DECODE_7_7_SMEM_BYTES,
        full_carveout: false,
        family: DecodeFamily::Persistent,
        max_q_len: 7,
        compact: false,
    },
    DecodeTactic {
        name: "decode_mq7_compact",
        kernels: [
            gdn_decode::Q36K_GDN_DECODE_KERNEL_0_7_7_TRUE,
            gdn_decode::Q36K_GDN_DECODE_KERNEL_1_7_7_TRUE,
            gdn_decode::Q36K_GDN_DECODE_KERNEL_2_7_7_TRUE,
        ],
        threads: DECODE_THREADS,
        cluster: 1,
        smem_bytes: DECODE_7_7_SMEM_BYTES,
        full_carveout: false,
        family: DecodeFamily::Persistent,
        max_q_len: 7,
        compact: true,
    },
    DecodeTactic {
        name: "small_nq6",
        kernels: [
            gdn_decode::Q36K_GDN_SMALL_DECODE_KERNEL_0_6,
            gdn_decode::Q36K_GDN_SMALL_DECODE_KERNEL_1_6,
            gdn_decode::Q36K_GDN_SMALL_DECODE_KERNEL_2_6,
        ],
        threads: SMALL_DECODE_THREADS,
        cluster: SMALL_DECODE_CLUSTER,
        smem_bytes: 0,
        full_carveout: false,
        family: DecodeFamily::Small,
        max_q_len: 6,
        compact: false,
    },
    DecodeTactic {
        name: "small_nq7",
        kernels: [
            gdn_decode::Q36K_GDN_SMALL_DECODE_KERNEL_0_7,
            gdn_decode::Q36K_GDN_SMALL_DECODE_KERNEL_1_7,
            gdn_decode::Q36K_GDN_SMALL_DECODE_KERNEL_2_7,
        ],
        threads: SMALL_DECODE_THREADS,
        cluster: SMALL_DECODE_CLUSTER,
        smem_bytes: 0,
        full_carveout: false,
        family: DecodeFamily::Small,
        max_q_len: 7,
        compact: false,
    },
    DecodeTactic {
        name: "mid_mq5",
        kernels: [
            gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_0_5_6,
            gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_1_5_6,
            gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_2_5_6,
        ],
        threads: MID_DECODE_THREADS,
        cluster: 1,
        smem_bytes: MID_DECODE_5_6_SMEM_BYTES,
        full_carveout: true,
        family: DecodeFamily::Mid,
        max_q_len: 5,
        compact: false,
    },
    DecodeTactic {
        name: "mid_mq6",
        kernels: [
            gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_0_6_6,
            gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_1_6_6,
            gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_2_6_6,
        ],
        threads: MID_DECODE_THREADS,
        cluster: 1,
        smem_bytes: MID_DECODE_6_6_SMEM_BYTES,
        full_carveout: true,
        family: DecodeFamily::Mid,
        max_q_len: 6,
        compact: false,
    },
    DecodeTactic {
        name: "mid_mq7",
        kernels: [
            gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_0_7_7,
            gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_1_7_7,
            gdn_decode::Q36K_GDN_MID_DECODE_KERNEL_2_7_7,
        ],
        threads: MID_DECODE_THREADS,
        cluster: 1,
        smem_bytes: MID_DECODE_7_7_SMEM_BYTES,
        full_carveout: true,
        family: DecodeFamily::Mid,
        max_q_len: 7,
        compact: false,
    },
    DecodeTactic {
        name: "mid3_mq5",
        kernels: [
            gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_0_5_6,
            gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_1_5_6,
            gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_2_5_6,
        ],
        threads: MID3_DECODE_THREADS,
        cluster: 1,
        smem_bytes: MID3_DECODE_5_6_SMEM_BYTES,
        full_carveout: true,
        family: DecodeFamily::Mid3,
        max_q_len: 5,
        compact: false,
    },
    DecodeTactic {
        name: "mid3_mq6",
        kernels: [
            gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_0_6_6,
            gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_1_6_6,
            gdn_decode::Q36K_GDN_MID3_DECODE_KERNEL_2_6_6,
        ],
        threads: MID3_DECODE_THREADS,
        cluster: 1,
        smem_bytes: MID3_DECODE_6_6_SMEM_BYTES,
        full_carveout: true,
        family: DecodeFamily::Mid3,
        max_q_len: 6,
        compact: false,
    },
];

/// The commit fold: decode_kernel<0, 1, kMaxQ, false> (pending counts up to [`MAX_Q_LEN`], no new tokens: the
/// 16-column token table), persistent grid; bf16 output format only.
const COMMIT_TACTIC: DecodeTactic<1> = DecodeTactic {
    name: "commit_fold",
    kernels: [gdn_decode::Q36K_GDN_DECODE_KERNEL_0_1_7_FALSE],
    threads: DECODE_THREADS,
    cluster: 1,
    smem_bytes: DECODE_1_7_SMEM_BYTES,
    full_carveout: false,
    family: DecodeFamily::Persistent,
    max_q_len: 1,
    compact: false,
};

/// Whether a persistent call over `num_seqs` sequences takes the compact S_n pass (kSnC): fewer instructions per
/// unit but a longer per-unit latency, so it pays once most CTAs run many units under load, and not while the call's
/// end is set by a short last round (few CTAs with one unit more than the rest, running it alone). With n =
/// ⌈16 num_seqs / G⌉ units on the busiest of the G CTAs and r = 16 num_seqs - (n - 1) G CTAs taking the n-th: compact
/// if n >= 12, or n >= 7 and r >= 22.5% of G. Measured on 212 SMs (T = 6, random pending counts): compact -5.2..+0.3%
/// per call where chosen, +0.6..+4.3% at the last-round starts it skips, +1..+4% below 80 sequences.
fn compact_sn(num_seqs: i64, sms: i32) -> bool {
    let units = num_seqs * NUM_K_HEADS;
    let g = i64::from(sms).min(units).max(1);
    let n = div_up(units, g);
    let r = units - (n - 1) * g;
    n >= 12 || (n >= 7 && 40 * r >= 9 * g)
}

/// The tactic of `family` for `max_q_len` (in 1..=family.max_q_len()): the first of the family that serves it, with
/// the compact S_n pass by [`compact_sn`] for the persistent family.
fn select_decode(family: DecodeFamily, num_seqs: i64, max_q_len: i64, sms: i32) -> &'static DecodeTactic<3> {
    let compact = family == DecodeFamily::Persistent && compact_sn(num_seqs, sms);
    DECODE_TACTICS
        .iter()
        .find(|t| t.family == family && t.compact == compact && max_q_len <= t.max_q_len)
        .expect("every validated max_q_len has a decode tactic")
}

/// Pushes the decode kernels' function attributes (max dynamic shared memory, carveout), from the tactic tables.
pub(super) fn func_attrs(out: &mut Vec<FuncAttr>) {
    let rows = DECODE_TACTICS
        .iter()
        .map(|t| (&t.kernels[..], t.smem_bytes, t.full_carveout));
    let commit = (
        &COMMIT_TACTIC.kernels[..],
        COMMIT_TACTIC.smem_bytes,
        COMMIT_TACTIC.full_carveout,
    );
    for (kernels, smem_bytes, full_carveout) in rows.chain([commit]) {
        for &kernel in kernels {
            if smem_bytes > 0 {
                out.push(FuncAttr::max_dynamic_smem(kernel, smem_bytes));
            }
            if full_carveout {
                out.push(FuncAttr::preferred_carveout(kernel, 100));
            }
        }
    }
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Decode / verify of `num_seqs` sequences of 1..max_q_len tokens each (per cu_seqlens; sequences with more tokens get
/// zero output and keep their state): folds each slot's num_commit[slot] pending tokens (checkpointing a crossed
/// boundary), runs conv + recurrence + gated norm for the new tokens, writes their out rows and / or their MXFP8 copy,
/// and stores the new tokens as pending. One persistent launch (one CTA per SM, per (sequence, key head) unit:
/// state-independent prep in shared memory, then the (slot, value head) states streamed through shared memory by
/// TMA). `slots[i]` must be a valid slot for every sequence (also empty / oversize ones: its state may be read).
///
/// `max_q_len` (fixed per CUDA graph) bounds the tokens per sequence of this batch; it selects the instantiation
/// (max_q_len <= 5: the 16-column token table; 6, 7: 24 columns, slower per call) and bounds the pending counts:
/// num_commit[slot] <= [`pend_bound`](super::pend_bound)(max_q_len) (e.g. 6 after a 6-token step before a call with
/// max_q_len 4; larger counts are clamped, which is wrong).
///
/// Gate inputs: either `ba` rows (`xn`, `w_ba` ignored), or `ba` None and the in_proj_ba inputs `xn` (the layer's
/// normed input, same row index as qkvz) and `w_ba` (rows [in_proj_b; in_proj_a]): the kernel forms b / a itself,
/// bitwise equal to the gemm area's skinny bf16 GEMM (ba, 64, xn, ld_xn, w_ba, rows, 64, 2048). It reads xn before
/// its PDL wait (common/pdl.cuh rule b): with PDL on, no immediate predecessor of this launch may write xn (in the
/// engine the qkvz GEMM comes in between); the first two units of each CTA get their b / a before the wait, later
/// ones (num_seqs * 16 > 2 * SMs) in their prep.
///
/// # Shapes
/// rows = cu_seqlens[num_seqs] (device):
/// - `out`: `[rows, NUM_V_HEADS * HEAD_DIM]` bf16, row stride `ld_out` (a multiple of 4, `>= NUM_V_HEADS * HEAD_DIM`),
///   8-byte aligned; may be None if `quant` is on
/// - `quant`: [`Mxfp8`] of `[quant.m, NUM_V_HEADS * HEAD_DIM]` (None: off)
/// - `state`, `ckpt`: pools covering every slot the batch names ([`State`], [`Ckpt`])
/// - `qkvz`: `[rows, CONV_DIM + NUM_V_HEADS * HEAD_DIM]` bf16, row stride `ld_qkvz` (a multiple of 8,
///   `>= CONV_DIM + NUM_V_HEADS * HEAD_DIM`), 16-byte aligned
/// - `ba`: `[rows, BA_DIM]` bf16, row stride `ld_ba` (a multiple of 8, `>= BA_DIM`), 16-byte aligned
/// - `xn` (with `ba` None): `[rows, HIDDEN]` bf16, row stride `ld_xn` (a multiple of 8, `>= HIDDEN`), 16-byte aligned
/// - `w_ba` (with `ba` None): `[BA_DIM, HIDDEN]` bf16, 16-byte aligned
/// - `params`: `[LAYER_PARAMS_BYTES]` u8 ([`prepare_layer`](super::prepare_layer))
/// - `batch`: cu_seqlens `[num_seqs + 1]`, positions `[rows]`, slots `[num_seqs]` i32 ([`Batch`])
/// - `num_commit`: `[slots]` i32, indexed by slot (read only)
/// - `num_seqs` in `0..=`[`MAX_SEQS`]; `max_q_len` in `1..=`[`MAX_Q_LEN`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn decode(args: &DecodeArgs, stream: Stream) -> Result<()> {
    decode_impl(DecodeFamily::Persistent, args, stream)
}

/// Same contract, arguments and results as [`decode`] up to rounding (f32 recurrent form instead of the UT transform:
/// outputs, states and pending keys differ in the last bits; conv windows, b / a, gates and pending values are bitwise
/// the same), for a few sequences. One 8-CTA cluster per (sequence, key head) unit, each CTA 32 state rows of one
/// value head; before its PDL wait it reads the state rows, conv window and pending records (with ba None also xn,
/// rule b as in [`decode`]), forms b / a and folds the pending tokens; after it only the new tokens' qkvz rows, their
/// conv, recurrence and gated norm remain. Faster than [`decode`] at 1-3 sequences alone; next to a qkvz GEMM that
/// holds 96 SMs, only at 1-2 (128 CTAs per sequence, two per SM).
///
/// # Shapes
/// As [`decode`], with `num_seqs` in `0..=`[`DECODE_SMALL_MAX_SEQS`].
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn decode_small(args: &DecodeArgs, stream: Stream) -> Result<()> {
    decode_impl(DecodeFamily::Small, args, stream)
}

/// Same contract, arguments and results as [`decode`], bitwise (its arithmetic, scheduled differently): one
/// 512-thread CTA per (sequence, key head) unit, two CTAs per SM, instead of the persistent grid; before its PDL wait
/// it reads the unit metadata, both state heads (TMA), the old window rows, gate parameters and pending records (with
/// ba None also xn, rule b as in [`decode`], for b / a). Faster than [`decode`] while its grid is one wave
/// (num_seqs <= 2 x SMs / 16, e.g. 26 sequences on 208 SMs); at max_q_len = 6 also in two waves up to ~48 sequences on
/// 212 SMs, the persistent kernel's fill being the larger cost there; slower beyond.
///
/// # Shapes
/// As [`decode`], with `num_seqs` in `0..=`[`DECODE_MID_MAX_SEQS`].
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn decode_mid(args: &DecodeArgs, stream: Stream) -> Result<()> {
    decode_impl(DecodeFamily::Mid, args, stream)
}

/// Same contract, arguments and results as [`decode_mid`] (bitwise): one 256-thread CTA per (sequence, key head)
/// unit with ~72 KB of shared memory and <= 80 registers per thread, three per SM, so the grid is one wave up to
/// 3 SMs / 16 sequences (39 on 212 SMs) instead of 2 SMs / 16. S_0 of the unit's first value head comes by TMA into
/// shared memory; that of the second is held in registers (16-byte loads before the PDL wait, written back by 16-byte
/// stores). Per CTA slower than decode_mid's: faster only where decode_mid needs a second wave (212 SMs, T = 6: 27-39
/// sequences).
///
/// # Shapes
/// As [`decode`], with `num_seqs` in `0..=`[`DECODE_MID_MAX_SEQS`] and `max_q_len` in `1..=`[`DECODE_MID3_MAX_Q_LEN`].
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn decode_mid3(args: &DecodeArgs, stream: Stream) -> Result<()> {
    decode_impl(DecodeFamily::Mid3, args, stream)
}

/// L2 prefetch (a cache hint: no result depends on it) of what a decode call over the same sequences reads from their
/// state: the ssm, conv window and pending records of slots[0 .. num_seqs), plus `w_ba` and the layer `params` when
/// given. Reads only slots (device). Small decode batches launch it on a side stream for the next GDN layer, so that
/// [`decode_small`]'s state loads before its PDL wait, which run while the qkvz GEMM streams its weights from HBM, hit
/// L2.
///
/// # Shapes
/// - `state`: pools covering every slot in `slots` ([`State`])
/// - `w_ba`: `[BA_DIM, HIDDEN]` bf16, 16-byte aligned (None: not prefetched)
/// - `params`: `[LAYER_PARAMS_BYTES]` u8, 16-byte aligned (None: not prefetched)
/// - `slots`: `[num_seqs]` i32
/// - `num_seqs` in `0..=`[`DECODE_SMALL_MAX_SEQS`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn prefetch_state(
    state: State,
    w_ba: Option<DevPtr>,
    params: Option<DevPtr>,
    slots: DevPtr,
    num_seqs: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "gdn::prefetch_state";
    ensure!(
        (0..=DECODE_SMALL_MAX_SEQS).contains(&num_seqs),
        Error::invalid_arg(OP, format!("num_seqs must be in 0..={DECODE_SMALL_MAX_SEQS}"))
    );
    if num_seqs > 0 {
        ensure!(!slots.is_null(), Error::invalid_arg(OP, "slots must be non-null"));
        state.check(OP, true)?;
    }
    let (w_ba, params) = (DevPtr::from(w_ba), DevPtr::from(params));
    ensure!(
        w_ba.is_aligned(16) && params.is_aligned(16),
        Error::invalid_arg(OP, "w_ba and params must be 16-byte aligned")
    );
    let w_ba_bytes = if w_ba.is_null() {
        0
    } else {
        (BA_DIM * HIDDEN * 2) as usize
    };
    let params_bytes = if params.is_null() { 0 } else { LAYER_PARAMS_BYTES };
    let chunks =
        num_seqs * PF_SEQ_CHUNKS + (w_ba_bytes.div_ceil(PF_CHUNK_BYTES) + params_bytes.div_ceil(PF_CHUNK_BYTES)) as i64;
    // Empty work: no slots and no regions.
    if chunks == 0 {
        return Ok(());
    }
    let g = PrefetchStateParams {
        p: [w_ba, params],
        bytes: [w_ba_bytes as i64, params_bytes as i64],
    };
    let grid = div_up(chunks, i64::from(PREFETCH_STATE_THREADS)) as u32;
    // No PDL: prefetch_state_kernel does not wait on griddepcontrol (it only reads slots).
    let cfg = LaunchConfig::plain(dim1(grid), dim1(PREFETCH_STATE_THREADS), 0, stream);
    let n = num_seqs as i32;
    cuda(
        OP,
        launch!(gdn_decode::Q36K_GDN_PREFETCH_STATE_KERNEL, &cfg; state, slots, n, g),
    )
}

/// Folds the pending tokens of `num_seqs` slots into canonical state (no-op for num_commit[slot] == 0). num_commit is
/// only read: set num_commit[slot] = 0 after the commit of the last layer. batch.positions[i] (per sequence i, NOT per
/// token) = absolute position of the first token after the committed ones (= sequence length); used for checkpoints of
/// crossed boundaries (batch.cu_seqlens is unused).
///
/// # Shapes
/// - `state`, `ckpt`: pools covering every slot the batch names ([`State`], [`Ckpt`])
/// - `batch`: positions `[num_seqs]`, slots `[num_seqs]` i32 ([`Batch`]; cu_seqlens unused)
/// - `num_commit`: `[slots]` i32, indexed by slot (read only)
/// - `num_seqs` in `0..=`[`MAX_SEQS`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn commit(
    state: State,
    ckpt: Ckpt,
    batch: Batch,
    num_commit: DevPtr,
    num_seqs: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "gdn::commit";
    ensure!(
        (0..=MAX_SEQS).contains(&num_seqs),
        Error::invalid_arg(OP, format!("num_seqs must be in 0..={MAX_SEQS}"))
    );
    if num_seqs == 0 {
        return Ok(());
    }
    batch.check(OP, false)?;
    ensure!(
        !num_commit.is_null(),
        Error::invalid_arg(OP, "num_commit must be non-null")
    );
    state.check(OP, true)?;
    ckpt.check(OP, &batch)?;
    let tm = state_map(OP, &state)?;
    let sms = sm_count().map_err(|r| Error::cuda(OP, r))?;
    let mut p = DecodeParams::zeroed();
    p.st = state;
    p.ck = ckpt;
    p.b = batch;
    p.n_commit = num_commit;
    p.commit = 1;
    p.nseq = num_seqs as i32;
    // p.pdl stays 0 (the fold launch still carries the PDL attribute).
    launch_decode(OP, &COMMIT_TACTIC, QuantLayout::Off, &p, Some(&tm), sms, stream)?;
    let grid = [num_seqs as u32, (CONV_DIM / 1024) as u32, 1];
    let cfg = LaunchConfig::pdl(grid, dim1(COMMIT_CONV_THREADS), 0, stream);
    cuda(OP, launch_struct(gdn_decode::Q36K_GDN_COMMIT_CONV_KERNEL, &cfg, &p))
}

/// The four decode operations: dimensions, empty work, pointers, then the family's tactic.
///
/// # Safety
/// As [`decode`]: every device array is valid for its shapes in the current context, and `stream` is a valid stream of
/// that context.
unsafe fn decode_impl(family: DecodeFamily, a: &DecodeArgs, stream: Stream) -> Result<()> {
    let op = family.op();
    let (max_seqs, max_q_len) = (family.max_seqs(), family.max_q_len());
    ensure!(
        (0..=max_seqs).contains(&a.num_seqs),
        Error::invalid_arg(op, format!("num_seqs must be in 0..={max_seqs}"))
    );
    ensure!(
        (1..=max_q_len).contains(&a.max_q_len),
        Error::invalid_arg(op, format!("max_q_len must be in 1..={max_q_len}"))
    );
    if a.num_seqs == 0 {
        return Ok(());
    }
    let ql = a.check(op)?;
    let tm = if family.state_map() {
        Some(state_map(op, &a.state)?)
    } else {
        None
    };
    // The SM count only for the persistent grid (and its compact choice).
    let sms = if family == DecodeFamily::Persistent {
        sm_count().map_err(|r| Error::cuda(op, r))?
    } else {
        0
    };
    let tactic = select_decode(family, a.num_seqs, a.max_q_len, sms);
    let p = a.params();
    launch_decode(op, tactic, ql, &p, tm.as_ref(), sms, stream)
}

impl DecodeArgs {
    /// Pointer, leading-dimension and alignment checks of a decode call with `num_seqs` >= 1; the output format.
    fn check(&self, op: &'static str) -> Result<QuantLayout> {
        let ql = Mxfp8::layout(self.quant, op)?;
        ensure!(
            !(DevPtr::from(self.out).is_null() && ql == QuantLayout::Off),
            Error::invalid_arg(op, "out must be given unless quant is on")
        );
        ensure!(
            !(self.qkvz.is_null() || self.params.is_null() || self.num_commit.is_null()),
            Error::invalid_arg(op, "qkvz, params and num_commit must be non-null")
        );
        self.batch.check(op, true)?;
        self.state.check(op, true)?;
        self.ckpt.check(op, &self.batch)?;
        ensure!(
            ld_ok(self.ld_qkvz, CONV_DIM + NUM_V_HEADS * HEAD_DIM, 8) && self.qkvz.is_aligned(16),
            Error::invalid_arg(
                op,
                format!(
                    "{}; qkvz 16-byte aligned",
                    ld_ok_msg("ld_qkvz", "CONV_DIM + NUM_V_HEADS * HEAD_DIM", 8)
                )
            )
        );
        let (ba, xn, w_ba) = (DevPtr::from(self.ba), DevPtr::from(self.xn), DevPtr::from(self.w_ba));
        if !ba.is_null() {
            ensure!(
                ld_ok(self.ld_ba, BA_DIM, 8) && ba.is_aligned(16),
                Error::invalid_arg(op, format!("{}; ba 16-byte aligned", ld_ok_msg("ld_ba", "BA_DIM", 8)))
            );
        } else {
            ensure!(
                !(xn.is_null() || w_ba.is_null())
                    && ld_ok(self.ld_xn, HIDDEN, 8)
                    && xn.is_aligned(16)
                    && w_ba.is_aligned(16),
                Error::invalid_arg(
                    op,
                    format!(
                        "without ba: xn and w_ba non-null and 16-byte aligned, {}",
                        ld_ok_msg("ld_xn", "HIDDEN", 8)
                    )
                )
            );
        }
        let out = DevPtr::from(self.out);
        ensure!(
            out.is_null() || (ld_ok(self.ld_out, NUM_V_HEADS * HEAD_DIM, 4) && out.is_aligned(8)),
            Error::invalid_arg(
                op,
                format!(
                    "{}; out 8-byte aligned",
                    ld_ok_msg("ld_out", "NUM_V_HEADS * HEAD_DIM", 4)
                )
            )
        );
        Ok(ql)
    }

    /// The kernel parameters of a checked call.
    fn params(&self) -> DecodeParams {
        let q = self.quant.unwrap_or_default();
        let ba = DevPtr::from(self.ba);
        let mut p = DecodeParams::zeroed();
        p.qkvz = self.qkvz;
        p.ld_qkvz = self.ld_qkvz;
        p.fold = i32::from(ba.is_null());
        p.ba = ba;
        p.ld_ba = self.ld_ba;
        p.xn = DevPtr::from(self.xn);
        p.ld_xn = self.ld_xn;
        p.w_ba = DevPtr::from(self.w_ba);
        p.out = DevPtr::from(self.out);
        p.ld_out = self.ld_out;
        p.xq = q.xq;
        p.xsf = q.xsf;
        p.q_m = q.m;
        p.par = self.params;
        p.st = self.state;
        p.ck = self.ckpt;
        p.b = self.batch;
        p.n_commit = self.num_commit;
        p.commit = 0;
        p.nseq = self.num_seqs as i32;
        p.max_q = self.max_q_len as i32;
        p.pdl = i32::from(crate::pdl_enabled());
        p
    }
}

/// TMA map of a state pool: [slot][value head * HEAD_DIM + row][column] bf16, boxes of HEAD_DIM rows x 64 columns,
/// 128-byte swizzle; 2^20 slots bound the slot extent. An invalid-argument error if the driver rejects it.
fn state_map(op: &'static str, s: &State) -> Result<CUtensorMap> {
    const SLOTS: u64 = 1 << 20;
    let dims: [u64; 3] = [HEAD_DIM as u64, (NUM_V_HEADS * HEAD_DIM) as u64, SLOTS];
    let strides: [u64; 2] = [(HEAD_DIM * 2) as u64, (s.ssm_stride as u64).wrapping_mul(2)];
    let bx: [u32; 3] = [64, HEAD_DIM as u32, 1];
    let es: [u32; 3] = [1, 1, 1];
    let mut tm = CUtensorMap::default();
    let r = unsafe {
        cuTensorMapEncodeTiled(
            &mut tm,
            CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
            3,
            s.ssm.as_ptr(),
            dims.as_ptr(),
            strides.as_ptr(),
            bx.as_ptr(),
            es.as_ptr(),
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    ensure!(
        r == CUDA_SUCCESS,
        Error::invalid_arg(op, "state.ssm / ssm_stride not encodable as a TMA map")
    );
    Ok(tm)
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// Launches `tactic`'s kernel for output format `ql` over p.nseq sequences (units = sequences x key heads), PDL;
/// grid by family: persistent min(units, `sms`), small one cluster per unit, mid / mid3 one CTA per unit. `tm`: the
/// state map, for the families that take it.
///
/// # Safety
/// As [`decode`]: every device array is valid for its shapes in the current context, and `stream` is a valid stream of
/// that context.
unsafe fn launch_decode<const N: usize>(
    op: &'static str,
    tactic: &DecodeTactic<N>,
    ql: QuantLayout,
    p: &DecodeParams,
    tm: Option<&CUtensorMap>,
    sms: i32,
    stream: Stream,
) -> Result<()> {
    let kernel = tactic.kernels[ql as usize];
    let units = i64::from(p.nseq) * NUM_K_HEADS;
    let grid = match tactic.family {
        DecodeFamily::Persistent => units.min(i64::from(sms)),
        DecodeFamily::Small => units * i64::from(tactic.cluster),
        DecodeFamily::Mid | DecodeFamily::Mid3 => units,
    };
    let mut cfg = LaunchConfig::pdl(dim1(grid as u32), dim1(tactic.threads), tactic.smem_bytes, stream);
    if tactic.cluster > 1 {
        cfg.add(LaunchAttr::ClusterDim([tactic.cluster, 1, 1]));
    }
    let r = match tm {
        Some(&tm) => {
            let p = *p;
            launch!(kernel, &cfg; tm, p)
        }
        None => launch_struct(kernel, &cfg, p),
    };
    cuda(op, r)
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_sn_212_sms() {
        let on: Vec<i64> = (1..=200).filter(|&b| compact_sn(b, 212)).collect();
        let want: Vec<i64> = (83..=92)
            .chain(96..=106)
            .chain(109..=119)
            .chain(123..=132)
            .chain(136..=200)
            .collect();
        assert_eq!(on, want);
    }

    const FAMILIES: [DecodeFamily; 4] = [
        DecodeFamily::Persistent,
        DecodeFamily::Small,
        DecodeFamily::Mid,
        DecodeFamily::Mid3,
    ];

    #[test]
    fn decode_tactics_names_unique() {
        let names: std::collections::BTreeSet<_> = DECODE_TACTICS
            .iter()
            .map(|t| t.name)
            .chain([COMMIT_TACTIC.name])
            .collect();
        assert_eq!(names.len(), DECODE_TACTICS.len() + 1);
    }

    #[test]
    fn decode_tactics_covers_domain() {
        for family in FAMILIES {
            // The bound is the family's largest instantiation.
            let top = DECODE_TACTICS
                .iter()
                .filter(|t| t.family == family)
                .map(|t| t.max_q_len)
                .max();
            assert_eq!(top, Some(family.max_q_len()), "{family:?}");
            for max_q_len in 1..=family.max_q_len() {
                for num_seqs in [1, 2, 26, 83, 92, 93, 200, 1 << 16] {
                    for sms in [0, 1, 132, 148, 212] {
                        let t = select_decode(family, num_seqs, max_q_len, sms);
                        assert_eq!(t.family, family);
                        assert!(max_q_len <= t.max_q_len);
                    }
                }
            }
        }
    }

    #[test]
    fn decode_tactics_boundaries() {
        let name = |f, n, q, s| select_decode(f, n, q, s).name;
        use DecodeFamily::*;
        assert_eq!(name(Persistent, 1, 1, 212), "decode_mq5");
        assert_eq!(name(Persistent, 1, 5, 212), "decode_mq5");
        assert_eq!(name(Persistent, 1, 6, 212), "decode_mq6");
        assert_eq!(name(Persistent, 1, 7, 212), "decode_mq7");
        assert_eq!(name(Persistent, 83, 5, 212), "decode_mq5_compact");
        assert_eq!(name(Persistent, 93, 7, 212), "decode_mq7");
        assert_eq!(name(Persistent, 96, 7, 212), "decode_mq7_compact");
        assert_eq!(name(Small, 1, 6, 0), "small_nq6");
        assert_eq!(name(Small, 1, 7, 0), "small_nq7");
        assert_eq!(name(Mid, 1, 5, 0), "mid_mq5");
        assert_eq!(name(Mid, 1, 6, 0), "mid_mq6");
        assert_eq!(name(Mid, 1, 7, 0), "mid_mq7");
        assert_eq!(name(Mid3, 1, 5, 0), "mid3_mq5");
        assert_eq!(name(Mid3, 1, 6, 0), "mid3_mq6");
    }

    #[test]
    fn decode_tactics_reachable() {
        for t in DECODE_TACTICS {
            // 200 sequences on 1 SM: compact; 1 sequence on 212 SMs: not.
            let (num_seqs, sms) = if t.compact { (200, 1) } else { (1, 212) };
            let reached = (1..=t.max_q_len).any(|q| select_decode(t.family, num_seqs, q, sms).name == t.name);
            assert!(reached, "{}", t.name);
        }
    }
}
