// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SM -> die latency probe of a dual-die GPU (two locality domains, each with half of the HBM). Die-aware kernels
//! take data placed in die-local memory and let each CTA process only the work whose data sits on its own SM's die;
//! the SM -> die map is not a fixed function of %smid across boards, so it is probed once at startup ([`probe`]) into
//! a small device table that kernels index with %smid.
//!
//! Kernels:
//! - family `die.rs`: cubin `die` (`csrc/common/die.cu`): [`probe`]
//!
//! Graph capture: Every operation is CUDA-graph capturable except [`probe`] (memsets and a launch, and it queries the
//! device's SM count; call it once at startup).

use crate::common::{cuda, ensure, sm_count};
use crate::cubins::k::die;
use crate::cubins::{kernels, FuncAttr};
use crate::ffi::cuMemsetD8Async;
use crate::launch::{dim1, launch, LaunchConfig};
use crate::{DevPtr, Error, Result, Stream};

// ---- Fixed dimensions and bounds ------------------------------------------------------------------------------------

/// Entries of an SM -> die table (indexed by %smid, which is < %nsmid <= this on every supported GPU) (device:
/// `Q36K_DIE_MAX_SMS`).
pub const MAX_SMS: i64 = 256;
/// Smallest pool per die for a reliable probe (random loads should miss L2) (host only).
pub const PROBE_MIN_BYTES: usize = 64 << 20;

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// Address granule of the probe's random loads (device: `kLineBytes`).
pub(crate) const LINE_BYTES: usize = 256;
/// die_probe_kernel threads (host only: only thread 0 probes).
const DIE_PROBE_THREADS: u32 = 32;
/// die_probe_kernel dynamic shared memory: enough to keep one block per SM (host only; set as the kernel's max at
/// load: [`func_attrs`]).
const DIE_PROBE_SMEM_BYTES: u32 = 160 * 1024;
/// Two counters at the end of the die-1 pool, zeroed before each pass (host only).
const COUNTER_BYTES: usize = 256;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// Pushes the function attributes of this area's kernels (applied once per kernel and device at load,
/// cubins::func_attrs): the probe's dynamic shared memory.
pub(crate) fn func_attrs(out: &mut Vec<FuncAttr>) {
    out.push(FuncAttr::max_dynamic_smem(die::DIE_PROBE_KERNEL, DIE_PROBE_SMEM_BYTES));
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Probe the die of every SM by load latency: one block per SM chases dependent random loads through the die-0 pool
/// `pool .. pool + die_pool_bytes` and the die-1 pool `pool + die_pool_bytes .. pool + 2 * die_pool_bytes` (one
/// die-local buffer split at its half); the SM's die is the pool with the lower median latency. SMs probe in small
/// groups one after another (~5 ms in total), all blocks resident at once: call it on an otherwise idle device.
/// Writes `sm_die[s]` = 0 / 1 for each probed SM s (0xFF for SM ids that do not exist) and, if given, `lat[s]` = the
/// mean load latency (SM cycles) per pool.
///
/// Stream ordered; not graph capturable (memsets + launch, and it queries the device's SM count). Call once at
/// startup. Unsupported on a device with more than [`MAX_SMS`] SMs.
///
/// # Shapes
/// - `sm_die`: `[MAX_SMS]` u8 ([`MAX_SMS`])
/// - `lat`: `[MAX_SMS, 2]` f32
/// - `pool`: `[2 * die_pool_bytes]` u8 (contents may be uninitialized; the last 256 bytes are overwritten)
/// - `die_pool_bytes >= `[`PROBE_MIN_BYTES`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
pub unsafe fn probe(
    sm_die: DevPtr,
    lat: Option<DevPtr>,
    pool: DevPtr,
    die_pool_bytes: usize,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "die::probe";
    let lat = DevPtr::from(lat);
    ensure!(
        die_pool_bytes >= PROBE_MIN_BYTES,
        Error::invalid_arg(OP, format!("die_pool_bytes >= {PROBE_MIN_BYTES}"))
    );
    ensure!(
        !pool.is_null() && !sm_die.is_null(),
        Error::invalid_arg(OP, "pool, sm_die required")
    );
    let sms = sm_count().map_err(|r| Error::cuda(OP, r))?;
    ensure!(
        i64::from(sms) <= MAX_SMS,
        Error::unsupported(OP, format!("more than {MAX_SMS} SMs"))
    );
    let mut lines: u64 = 1;
    while lines * 2 * LINE_BYTES as u64 <= die_pool_bytes as u64 {
        lines *= 2;
    }
    let counters = pool.add(2 * die_pool_bytes - COUNTER_BYTES);
    let s = stream.as_raw();
    let table_bytes = MAX_SMS as usize;
    // Load the cubins (which sets the kernel's dynamic shared memory limit) before the first memset.
    kernels().map_err(|r| Error::cuda(OP, r))?;
    cuda(OP, cuMemsetD8Async(sm_die.addr(), 0xFF, table_bytes, s))?;
    if !lat.is_null() {
        cuda(
            OP,
            cuMemsetD8Async(lat.addr(), 0, table_bytes * 2 * size_of::<f32>(), s),
        )?;
    }
    let die_pool_bytes = die_pool_bytes as u64;
    let line_mask = lines - 1;
    // No PDL: die_probe_kernel does not wait on griddepcontrol; it must start after the counter memset completed.
    let cfg = LaunchConfig::plain(dim1(sms as u32), dim1(DIE_PROBE_THREADS), DIE_PROBE_SMEM_BYTES, stream);
    // Two passes, the second one counts.
    for _ in 0..2 {
        cuda(OP, cuMemsetD8Async(counters.addr(), 0, COUNTER_BYTES, s))?;
        cuda(
            OP,
            launch!(die::DIE_PROBE_KERNEL, &cfg; pool, die_pool_bytes, line_mask, counters, sm_die, lat),
        )?;
    }
    Ok(())
}
