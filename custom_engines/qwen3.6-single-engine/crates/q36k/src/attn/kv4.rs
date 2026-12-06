// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Draft-only NVFP4 KV decode of the MTP layer ([`decode_kv4`]): a persistent decode kernel that splits the KV pages
//! evenly over the SMs, plus a PDL-launched merge kernel for small batches.
//!
//! Kernels: cubin `attn_kv4` (`csrc/attn/attn_kv4.cu`).
use std::ffi::c_int;

use super::{
    PagedSeqs, GROUP, HEAD_DIM, KV4_COUNTER_OFFSET, KV4_HEAD_BYTES, KV4_PAGE_BYTES, MAX_SEQS, NUM_KV_HEADS,
    SCRATCH_OFFSET,
};
use crate::common::{cuda, ensure, sm_count};
use crate::cubins::k::attn_kv4;
use crate::cubins::{FuncAttr, Kernel};
use crate::launch::{dim1, launch, LaunchConfig};
use crate::{DevPtr, Error, Result, Stream};

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

const WARPS: usize = 8;
const STAGES: usize = 5;
/// Threads of attn_kv4_decode_kernel: the consumer warps and a producer warp (device: `kThreads`).
pub(crate) const ATTN_KV4_DECODE_THREADS: u32 = ((WARPS + 1) * 32) as u32;
/// Partial of one (unit, split): O [GROUP][HEAD_DIM] then m, l [GROUP] (device: `kPartFloats`).
pub(crate) const PART_FLOATS: usize = (GROUP * HEAD_DIM + 2 * GROUP) as usize;
/// Most SMs of a [`decode_kv4`] device (merge-group counters in the workspace header) (device: `kMaxSms`).
pub(crate) const DECODE_KV4_MAX_SMS: i64 = 1023;
// Shared memory layout of the decode kernel.
const MERGE_HEAD: usize = 292;
const MERGE_SLOT: usize = 8 * MERGE_HEAD;
const SM_MERGE_O: usize = STAGES * KV4_HEAD_BYTES;
const SM_MERGE_ML: usize = SM_MERGE_O + WARPS / 2 * MERGE_SLOT * 4;
const SM_Q: usize = SM_MERGE_ML + WARPS / 2 * GROUP as usize * 8; // Q B-fragments of the current unit
const SM_CUM: usize = SM_Q + 16 * 32 * 2 * 4;
const SM_RED: usize = SM_CUM + (MAX_SEQS as usize + 4) * 4;
const SM_MLIST: usize = SM_RED + (WARPS + 1) * 4;
const SM_SCHED: usize = (SM_MLIST + 10 * 4).div_ceil(8) * 8;
const SM_BAR: usize = SM_SCHED + 32;
/// Dynamic shared memory of attn_kv4_decode_kernel (device: `kSmBytes`).
pub(crate) const ATTN_KV4_DECODE_SMEM_BYTES: u32 = (SM_BAR + 2 * STAGES * 8) as u32;
const _: () = assert!(ATTN_KV4_DECODE_SMEM_BYTES <= 227 * 1024);
/// Threads of attn_kv4_merge_kernel (device: `kMergeThreads`).
pub(crate) const ATTN_KV4_MERGE_THREADS: u32 = 256;
/// Floats per stage buffer of attn_kv4_merge_kernel (device: `kMergeStage`).
pub(crate) const MERGE_STAGE: usize = 4096;
/// Merge-kernel mode: (first CTA, segment count) per unit after the partials (device: `kUnitInfoBytes`).
pub(crate) const UNIT_INFO_BYTES: usize = 2 * MAX_SEQS as usize * 2 * 4;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// The kernels of one [`decode_kv4`] launch: the decode kernel (the same for every batch) and how the splits of a
/// (sequence, kv head) are merged.
#[derive(Debug)]
pub(crate) struct DecodeKv4Tactic {
    /// Stable name (tests, Debug).
    #[cfg_attr(not(test), allow(dead_code))]
    pub name: &'static str,
    /// attn_kv4_decode_kernel.
    pub kernel: Kernel,
    /// attn_kv4_merge_kernel<groups>, launched with PDL after the decode kernel; None: the decode kernel's CTA that
    /// finishes a split last merges it.
    pub merge: Option<Kernel>,
    pub threads: u32,
    /// Dynamic shared memory of `kernel`.
    pub smem_bytes: u32,
    /// Channel groups per q head of the merge grid [num_seqs, NUM_KV_HEADS * GROUP, groups].
    pub groups: i64,
}

/// Most sequences of a launch with a merge kernel (unit info in the workspace after the partials).
const MERGE_KERNEL_MAX_SEQS: i64 = 16;

/// [`decode_kv4`]'s merges, the merge kernels in increasing `groups`.
pub(crate) const DECODE_KV4_TACTICS: &[DecodeKv4Tactic] = &[
    DecodeKv4Tactic {
        name: "inline_merge",
        kernel: attn_kv4::ATTN_KV4_DECODE_KERNEL,
        merge: None,
        threads: ATTN_KV4_DECODE_THREADS,
        smem_bytes: ATTN_KV4_DECODE_SMEM_BYTES,
        groups: 0,
    },
    DecodeKv4Tactic {
        name: "merge_1",
        kernel: attn_kv4::ATTN_KV4_DECODE_KERNEL,
        merge: Some(attn_kv4::ATTN_KV4_MERGE_KERNEL_1),
        threads: ATTN_KV4_DECODE_THREADS,
        smem_bytes: ATTN_KV4_DECODE_SMEM_BYTES,
        groups: 1,
    },
    DecodeKv4Tactic {
        name: "merge_2",
        kernel: attn_kv4::ATTN_KV4_DECODE_KERNEL,
        merge: Some(attn_kv4::ATTN_KV4_MERGE_KERNEL_2),
        threads: ATTN_KV4_DECODE_THREADS,
        smem_bytes: ATTN_KV4_DECODE_SMEM_BYTES,
        groups: 2,
    },
    DecodeKv4Tactic {
        name: "merge_4",
        kernel: attn_kv4::ATTN_KV4_DECODE_KERNEL,
        merge: Some(attn_kv4::ATTN_KV4_MERGE_KERNEL_4),
        threads: ATTN_KV4_DECODE_THREADS,
        smem_bytes: ATTN_KV4_DECODE_SMEM_BYTES,
        groups: 4,
    },
    DecodeKv4Tactic {
        name: "merge_8",
        kernel: attn_kv4::ATTN_KV4_DECODE_KERNEL,
        merge: Some(attn_kv4::ATTN_KV4_MERGE_KERNEL_8),
        threads: ATTN_KV4_DECODE_THREADS,
        smem_bytes: ATTN_KV4_DECODE_SMEM_BYTES,
        groups: 8,
    },
];

/// The merge of `num_seqs` (>= 1) sequences on `sms` SMs: batches above [`MERGE_KERNEL_MAX_SEQS`] merge in the decode
/// kernel; smaller ones run the merge kernel with the fewest channel groups (a power of two, at most 8) whose grid
/// covers the SMs.
fn select_decode_kv4(num_seqs: i64, sms: i32) -> &'static DecodeKv4Tactic {
    let (inline, kernels) = DECODE_KV4_TACTICS.split_first().expect("tactics");
    if num_seqs > MERGE_KERNEL_MAX_SEQS {
        return inline;
    }
    kernels
        .iter()
        .find(|t| num_seqs * NUM_KV_HEADS * GROUP * t.groups >= i64::from(sms))
        .unwrap_or(&kernels[kernels.len() - 1])
}

/// Pushes the maximum dynamic shared memory of the [`DECODE_KV4_TACTICS`] decode kernel (the merge kernels' shared
/// memory stays below the default limit).
pub(super) fn func_attrs(out: &mut Vec<FuncAttr>) {
    for (i, t) in DECODE_KV4_TACTICS.iter().enumerate() {
        if DECODE_KV4_TACTICS[..i].iter().all(|u| u.kernel != t.kernel) {
            out.push(FuncAttr::max_dynamic_smem(t.kernel, t.smem_bytes));
        }
    }
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Workspace bytes for the shapes of [`decode_kv4`] on the current device: an attention workspace
/// ([`workspace_bytes`](super::workspace_bytes) / [`workspace_init`](super::workspace_init)) of at least this many
/// bytes (partials past its first 4 MiB, which the attention kernels use only within a launch). Independent of the
/// batch.
pub fn decode_kv4_workspace_bytes() -> usize {
    SCRATCH_OFFSET + partial_bytes(sm_count().unwrap_or(0)) + UNIT_INFO_BYTES
}

/// Decode with single-token queries (cu_seqlens_q[b+1] - cu_seqlens_q[b] = 1, rows cu_seqlens_q[b]) over an NVFP4
/// kv_cache (layout: [`prep_kv4`](super::prep_kv4)): row b attends to kv_lens[b] tokens (kv_lens[b] <= 0: zero
/// output), as [`decode`](super::decode) does over FP8 KV. A persistent grid splits the KV pages evenly over the SMs on
/// the device from kv_lens (graph replays with any lengths stay balanced); the CTA that finishes a split (sequence, kv
/// head) last merges it, or a merge kernel does (`DECODE_KV4_TACTICS`). No CTA waits on another (no co-residency
/// requirement). Bitwise reproducible for the same lengths and SM count. [`Error::Unsupported`] on a device with more
/// than 1023 SMs.
///
/// # Shapes
/// - `out`: `[*, OUT_DIM]` bf16, rows `cu_seqlens_q[b]`, 16-byte aligned
/// - `q_fp8`: `[*, NUM_Q_HEADS, HEAD_DIM]` e4m3, 16-byte aligned
/// - `kv_cache`: `[*, page_bytes]` u8 (layout: [`prep_kv4`](super::prep_kv4)), 16-byte aligned; `page_bytes` >=
///   [`KV4_PAGE_BYTES`] a multiple of 16
/// - `seqs`: [`PagedSeqs`]
/// - `num_seqs` in `0..=`[`MAX_SEQS`]
/// - `workspace`: `[workspace_bytes]` u8, 256-byte aligned, an initialized attention workspace, `workspace_bytes` >=
///   [`decode_kv4_workspace_bytes`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode_kv4(
    out: DevPtr,
    q_fp8: DevPtr,
    kv_cache: DevPtr,
    page_bytes: usize,
    seqs: PagedSeqs,
    num_seqs: i64,
    workspace: DevPtr,
    workspace_bytes: usize,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "attn::decode_kv4";
    ensure!(
        (0..=MAX_SEQS).contains(&num_seqs) && page_bytes >= KV4_PAGE_BYTES && page_bytes.is_multiple_of(16),
        Error::invalid_arg(
            OP,
            format!("num_seqs in 0..={MAX_SEQS}, page_bytes >= {KV4_PAGE_BYTES} a multiple of 16")
        )
    );
    if num_seqs == 0 {
        return Ok(());
    }
    seqs.check(OP)?;
    ensure!(
        !out.is_null()
            && !q_fp8.is_null()
            && !kv_cache.is_null()
            && !workspace.is_null()
            && kv_cache.is_aligned(16)
            && q_fp8.is_aligned(16)
            && out.is_aligned(16)
            && workspace.is_aligned(256),
        Error::invalid_arg(
            OP,
            "out, q_fp8, kv_cache (16-byte aligned) and workspace (256-byte aligned) non-null"
        )
    );
    let sms = sm_count().map_err(|r| Error::cuda(OP, r))?;
    ensure!(
        i64::from(sms) <= DECODE_KV4_MAX_SMS,
        Error::unsupported(OP, format!("{sms} SMs, at most {DECODE_KV4_MAX_SMS}"))
    );
    let need = SCRATCH_OFFSET + partial_bytes(sms) + UNIT_INFO_BYTES;
    ensure!(
        workspace_bytes >= need,
        Error::workspace(OP, format!("{need} bytes needed, {workspace_bytes} given"))
    );
    let tactic = select_decode_kv4(num_seqs, sms);
    let ctr = workspace.add(KV4_COUNTER_OFFSET);
    let part = workspace.add(SCRATCH_OFFSET);
    // With a merge kernel the decode kernel only writes partials and the unit info.
    let unit_info = if tactic.merge.is_some() {
        workspace.add(SCRATCH_OFFSET + partial_bytes(sms))
    } else {
        DevPtr::NULL
    };
    // Max dynamic shared memory: func_attrs, at load.
    let cfg = LaunchConfig::pdl(dim1(sms as u32), dim1(tactic.threads), tactic.smem_bytes, stream);
    let (page_bytes, ns) = (page_bytes as i64, num_seqs as c_int);
    let (page_table, page_table_stride, kv_lens, cu_seqlens_q) =
        (seqs.page_table, seqs.page_table_stride, seqs.kv_lens, seqs.cu_seqlens_q);
    cuda(
        OP,
        launch!(tactic.kernel, &cfg;
            out, part, ctr, unit_info, q_fp8, kv_cache, page_bytes, page_table, page_table_stride, kv_lens,
            cu_seqlens_q, ns),
    )?;
    let Some(merge) = tactic.merge else {
        return Ok(());
    };
    // A unit has at most sms + 1 segments.
    let max_items: c_int = sms + 1;
    let merge_smem = 4 * (2 * ((max_items as usize).div_ceil(2) * 2) + 2 * MERGE_STAGE);
    let cfg = LaunchConfig::pdl(
        [num_seqs as u32, (NUM_KV_HEADS * GROUP) as u32, tactic.groups as u32],
        dim1(ATTN_KV4_MERGE_THREADS),
        merge_smem as u32,
        stream,
    );
    cuda(OP, launch!(merge, &cfg; out, part, unit_info, cu_seqlens_q, max_items))
}

/// Bytes of the partials: two slots per CTA (one CTA per SM) whatever the batch.
fn partial_bytes(sms: i32) -> usize {
    (2 * sms as usize) * PART_FLOATS * 4
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_kv4_tactics_names_unique() {
        for (i, t) in DECODE_KV4_TACTICS.iter().enumerate() {
            assert!(DECODE_KV4_TACTICS[..i].iter().all(|u| u.name != t.name), "{}", t.name);
        }
    }

    #[test]
    fn decode_kv4_tactics_covers_domain() {
        // Every batch size on every SM count up to the bound has a tactic, with a merge kernel only up to 16
        // sequences and the merge grid covering the SMs where 8 groups can.
        for sms in [1, 148, 160, DECODE_KV4_MAX_SMS as i32] {
            for n in 1..=MAX_SEQS {
                let t = select_decode_kv4(n, sms);
                assert_eq!(t.merge.is_some(), n <= MERGE_KERNEL_MAX_SEQS);
                if t.merge.is_some() && t.groups < 8 {
                    assert!(n * NUM_KV_HEADS * GROUP * t.groups >= i64::from(sms));
                }
            }
        }
    }

    #[test]
    fn decode_kv4_tactics_boundaries() {
        // Above 16 sequences: the in-kernel merge.
        assert_eq!(select_decode_kv4(17, 148).name, "inline_merge");
        assert_eq!(select_decode_kv4(MAX_SEQS, 1).name, "inline_merge");
        // Fewest groups whose grid (num_seqs x 16 x groups) covers the SMs, at most 8.
        assert_eq!(select_decode_kv4(16, 148).name, "merge_1");
        assert_eq!(select_decode_kv4(10, 160).name, "merge_1");
        assert_eq!(select_decode_kv4(9, 160).name, "merge_2");
        assert_eq!(select_decode_kv4(3, 148).name, "merge_4");
        assert_eq!(select_decode_kv4(1, 148).name, "merge_8");
    }

    #[test]
    fn decode_kv4_tactics_reachable() {
        // Every entry is reachable and has the kernels its name says.
        for t in DECODE_KV4_TACTICS {
            assert!(
                (1..=MAX_SEQS).any(|n| select_decode_kv4(n, 148).name == t.name),
                "{}",
                t.name
            );
            assert_eq!(t.merge.is_some(), t.groups > 0);
            assert_eq!(t.kernel, attn_kv4::ATTN_KV4_DECODE_KERNEL);
        }
    }
}
