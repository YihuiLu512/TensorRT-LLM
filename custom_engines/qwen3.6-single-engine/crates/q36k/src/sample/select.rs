// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! MTP verification ([`verify`]) and draft sampling ([`draft`]), which share one `__grid_constant__` parameter struct
//! ([`SelectParams`]) and one workspace layout. Semantics: the [`sample`](crate::sample) area doc.
//!
//! Kernels: cubin `sample` (`csrc/sample/sample.cu`; semantics of CentML vLLM d48687fdee, Apache-2.0): the prep /
//! select / pass / finalize kernels.

use super::{
    aligned_bytes, bad_dims, cdiv, check_logits, check_workspace, vocab_ok, DraftQ, State, EXACT_TOP_K, MAX_BATCH,
    MAX_ROWS_PER_REQ, SLICE_TOKENS,
};
use crate::common::{ensure, sm_count};
use crate::cubins::k::sample;
use crate::cubins::FuncAttr;
use crate::launch::{dim1, launch_struct, LaunchConfig, Launches};
use crate::{DevPtr, Error, Result, Stream};

// ---- Public types ---------------------------------------------------------------------------------------------------

/// Arguments of [`verify`].
#[derive(Clone, Copy, Debug)]
pub struct VerifyArgs {
    pub out_tokens: DevPtr,
    pub ld_out_tokens: i64,
    pub num_out: DevPtr,
    pub slot_num_out: Option<DevPtr>,
    pub state: State,
    pub logits: DevPtr,
    pub ld_logits: i64,
    pub drafts: Option<DevPtr>,
    pub ld_drafts: i64,
    pub draft_q: Option<DraftQ>,
    pub cu_rows: DevPtr,
    pub req_seq: Option<DevPtr>,
    pub slots: DevPtr,
    pub kv_lens: DevPtr,
    pub num_reqs: i64,
    pub num_rows: i64,
    pub max_rows_per_req: i64,
    pub vocab: i64,
    pub workspace: DevPtr,
    pub workspace_bytes: usize,
}

/// Arguments of [`draft`].
#[derive(Clone, Copy, Debug)]
pub struct DraftArgs {
    pub out: DevPtr,
    pub draft_q: Option<DraftQ>,
    pub logits: DevPtr,
    pub ld_logits: i64,
    pub prev: Option<DevPtr>,
    pub ld_prev: i64,
    pub state: State,
    pub slots: DevPtr,
    pub positions: DevPtr,
    pub num_rows: i64,
    pub vocab: i64,
    pub draft_pass: i64,
    pub workspace: DevPtr,
    pub workspace_bytes: usize,
}

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// Per-row selection result (only its size enters the host code: workspace layout).
#[repr(C)]
pub(crate) struct RowInfo {
    pub thr: u64,
    pub lse: f32,
    pub rowmax: f32,
    pub rowmax_u: f32,
    pub token: i32,
    pub nsurv: i32,
    pub accept: i32,
    pub mode: i32,
    pub sample: i32,
    pub nprop: i32,
    pub qn: i32,
}

/// The one `__grid_constant__` parameter of prep / select / pass / finalize (400 bytes).
#[repr(C)]
pub(crate) struct SelectParams {
    pub logits: DevPtr,
    pub ld: i64,
    pub vocab: i32,
    pub num_reqs: i32,
    pub max_rows: i32,
    pub nch: i32,
    pub nsl: i32,
    pub nsub: i32,
    pub ngrp: i32,
    pub cu_rows: DevPtr,
    pub req_seq: DevPtr,
    pub slots: DevPtr,
    pub kv_lens: DevPtr,
    pub drafts: DevPtr,
    pub ld_drafts: i64,
    /// Stride between d_j and d_{j+1} of one sequence (verify: 1).
    pub ld_dstep: i64,
    /// >= 0: draft pass i; -1: verify.
    pub draft_pass: i32,
    pub dq: DraftQ,
    pub draft_out: DevPtr,
    pub st: State,
    pub wmax: DevPtr,
    pub warg: DevPtr,
    pub wsum: DevPtr,
    pub submax: DevPtr,
    pub gmax: DevPtr,
    /// RowInfo [rows]
    pub rinfo: DevPtr,
    pub surv_val: DevPtr,
    pub surv_id: DevPtr,
    pub pval: DevPtr,
    pub pid: DevPtr,
    pub rsum: DevPtr,
    pub prop: DevPtr,
    /// int2 [rows]
    pub work: DevPtr,
    pub work_count: DevPtr,
    pub gflag: DevPtr,
    pub out_tokens: DevPtr,
    pub ld_out: i64,
    pub num_out: DevPtr,
    pub n_commit: DevPtr,
}

/// Tokens per prep CTA and per pass item (device: `kChunk`).
pub(crate) const CHUNK_TOKENS: i64 = 8192;
/// Sub-block of the sub-block maxima (device: `kSub`).
pub(crate) const SUB_TOKENS: i64 = 32;
/// Group of the group maxima (device: `kGrp`).
pub(crate) const GROUP_TOKENS: i64 = 512;
/// Most top-p proposals per row and round (device: `kProp`).
pub(crate) const MAX_PROPOSALS: i64 = 8;
/// prep_kernel threads (device: `kPrepThreads`).
pub(crate) const PREP_THREADS: u32 = 256;
/// select_kernel threads (device: `kSelThreads`).
pub(crate) const SELECT_THREADS: u32 = 256;
/// select_kernel dynamic shared memory: uint64 cand[kCandCap], (uint32 cnt + u64 mass)[kBins], (float + int)[kMaxGrp]
/// (device: `kSelDynSmem`).
pub(crate) const SELECT_SMEM_BYTES: u32 = 49152;
/// pass_kernel threads (device: `kPassThreads`).
pub(crate) const PASS_THREADS: u32 = 256;
/// pass_kernel resident CTAs per SM (device: `kPassPerSM`).
pub(crate) const PASS_PER_SM: i64 = 4;
/// finalize_kernel threads (device: `kPrepThreads`).
pub(crate) const FINALIZE_THREADS: u32 = 256;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// Pushes the function attributes of this family's kernels: the dynamic shared memory opt-in of both select kernels.
pub(super) fn func_attrs(out: &mut Vec<FuncAttr>) {
    out.extend_from_slice(&[
        FuncAttr::max_dynamic_smem(sample::SELECT_KERNEL_FALSE, SELECT_SMEM_BYTES),
        FuncAttr::max_dynamic_smem(sample::SELECT_KERNEL_TRUE, SELECT_SMEM_BYTES),
    ]);
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Workspace bytes for the shapes of [`verify`] (0 for invalid sizes).
pub fn verify_workspace_bytes(num_reqs: i64, num_rows: i64, vocab: i64) -> usize {
    if num_reqs < 0 || num_rows < 0 || vocab <= 0 {
        return 0;
    }
    verify_layout(num_reqs, num_rows, vocab).total
}

/// Sample / verify. Sampling request r (`0 <= r < num_reqs`) owns logits rows `cu_rows[r]..cu_rows[r+1]` (in order,
/// n_r = 1 + #drafts <= max_rows_per_req; n_r == 0 allowed: nothing sampled). Its batch sequence is b = `req_seq[r]`
/// (r without `req_seq`), read from the step's batch arrays:
/// - `slots[b]`: sampling slot (< 0: padding, request skipped, num_out = 0, no state change)
/// - `kv_lens[b]`: KV length after this step; the rows are the last n_r tokens, pos_j = kv_lens[b] - n_r + j
/// - `drafts[b * ld_drafts + j]`, j < n_r - 1: draft d_{j+1} verified by row j (required if max_rows_per_req > 1)
/// - `draft_q` record (slots[b], j): the law of d_{j+1} (None: every draft one-hot)
///
/// Outputs: `out_tokens[r * ld_out_tokens + i]`, i < num_out[r] (accepted drafts then the sampled / bonus token);
/// `num_out[r]` = accepted + 1; `slot_num_out[slots[b]]` = num_out[r] if given (the GDN accept count, `num_commit` of
/// `crate::gdn::DecodeArgs`). Side effect: `state.output_bits` of each slot gains the committed tokens.
///
/// # Shapes
/// - `out_tokens`: `[num_reqs, max_rows_per_req]` i32, row stride `ld_out_tokens` (`>= max_rows_per_req`), non-null
/// - `num_out`: `[num_reqs]` i32, non-null; `slot_num_out`: `[state.num_slots]` i32
/// - `state`: `state.vocab == vocab`
/// - `logits`: `[num_rows, vocab]` bf16, row stride `ld_logits` (a multiple of 8, `>= vocab` when `num_rows > 1`),
///   16-byte aligned
/// - `drafts`: `[*, max_rows_per_req - 1]` i32, row stride `ld_drafts` (`>= max_rows_per_req - 1`), indexed by batch
///   sequence; required when `max_rows_per_req > 1`
/// - `draft_q`: a view from [`DraftQ::view`]
/// - `cu_rows`: `[num_reqs + 1]` i32, non-null; `req_seq`: `[num_reqs]` i32
/// - `slots`, `kv_lens`: `[*]` i32, non-null, indexed by batch sequence
/// - `workspace`: `[workspace_bytes]` u8, 256-byte aligned, at least [`verify_workspace_bytes`]
/// - `num_reqs` in `0..=`[`MAX_BATCH`]; `num_rows` in `0..=i32::MAX`; `max_rows_per_req` in
///   `1..=`[`MAX_ROWS_PER_REQ`]; `vocab` a multiple of 8 in `8..=`[`MAX_VOCAB`](super::MAX_VOCAB)
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
/// `state` and `draft_q` are views of live buffers of that context.
pub unsafe fn verify(args: &VerifyArgs, stream: Stream) -> Result<()> {
    const OP: &str = "sample::verify";
    let VerifyArgs {
        out_tokens,
        ld_out_tokens,
        num_out,
        slot_num_out,
        state,
        logits,
        ld_logits,
        drafts,
        ld_drafts,
        draft_q,
        cu_rows,
        req_seq,
        slots,
        kv_lens,
        num_reqs,
        num_rows,
        max_rows_per_req,
        vocab,
        workspace,
        workspace_bytes,
    } = *args;
    ensure!(
        (0..=MAX_BATCH).contains(&num_reqs) && (0..=i64::from(i32::MAX)).contains(&num_rows) && vocab_ok(vocab),
        bad_dims(OP, "num_reqs")
    );
    ensure!(
        (1..=MAX_ROWS_PER_REQ).contains(&max_rows_per_req),
        Error::invalid_arg(OP, format!("max_rows_per_req in 1..={MAX_ROWS_PER_REQ}"))
    );
    if num_reqs == 0 {
        return Ok(());
    }
    check_logits(OP, logits, ld_logits, num_rows, vocab)?;
    ensure!(
        !out_tokens.is_null() && !num_out.is_null() && !cu_rows.is_null() && !slots.is_null() && !kv_lens.is_null(),
        Error::invalid_arg(OP, "out_tokens, num_out, cu_rows, slots, kv_lens required")
    );
    ensure!(
        ld_out_tokens >= max_rows_per_req
            && (max_rows_per_req == 1 || drafts.is_some_and(|_| ld_drafts >= max_rows_per_req - 1))
            && state.vocab == vocab
            && draft_q.is_none_or(|q| q.is_valid()),
        Error::invalid_arg(
            OP,
            "ld_out_tokens >= max_rows_per_req, drafts with ld_drafts >= max_rows_per_req - 1, state.vocab, draft_q"
        )
    );
    check_workspace(
        OP,
        workspace,
        workspace_bytes,
        verify_layout(num_reqs, num_rows, vocab).total,
    )?;
    let mut params = make_params(
        logits,
        ld_logits,
        vocab,
        num_reqs,
        num_rows,
        slots,
        kv_lens,
        state,
        draft_q.unwrap_or_default(),
        workspace,
    );
    params.max_rows = max_rows_per_req as i32;
    params.cu_rows = cu_rows;
    params.req_seq = req_seq.into();
    params.drafts = drafts.into();
    params.ld_drafts = ld_drafts;
    params.out_tokens = out_tokens;
    params.ld_out = ld_out_tokens;
    params.num_out = num_out;
    params.n_commit = slot_num_out.into();
    let pass_ctas = if num_rows > 0 {
        pass_grid(OP, num_rows * i64::from(params.nch))?
    } else {
        0
    };
    let rows_per_req = max_rows_per_req as u32;
    let mut l = Launches::default();
    let cfg = LaunchConfig::pdl(
        [params.nch as u32, num_reqs as u32, rows_per_req],
        dim1(PREP_THREADS),
        0,
        stream,
    );
    l.add(launch_struct(sample::PREP_KERNEL, &cfg, &params));
    if num_rows > 0 {
        let cfg = LaunchConfig::pdl(
            [num_reqs as u32, rows_per_req, 1],
            dim1(SELECT_THREADS),
            SELECT_SMEM_BYTES,
            stream,
        );
        l.add(launch_struct(sample::SELECT_KERNEL_FALSE, &cfg, &params));
        let cfg = LaunchConfig::pdl(dim1(pass_ctas), dim1(PASS_THREADS), 0, stream);
        l.add(launch_struct(sample::PASS_KERNEL, &cfg, &params));
    }
    let cfg = LaunchConfig::pdl(dim1(num_reqs as u32), dim1(FINALIZE_THREADS), 0, stream);
    l.add(launch_struct(sample::FINALIZE_KERNEL, &cfg, &params));
    l.result(OP)
}

/// Workspace bytes for the shapes of [`draft`] (0 for invalid sizes); equals `verify_workspace_bytes(num_rows,
/// num_rows, vocab)`.
pub fn draft_workspace_bytes(num_rows: i64, vocab: i64) -> usize {
    if num_rows < 0 || vocab <= 0 {
        return 0;
    }
    verify_layout(num_rows, num_rows, vocab).total
}

/// One sampled MTP draft pass i = `draft_pass` (`0 <= i < draft_q.max_drafts`): row r < num_rows (sequence of slot
/// `slots[r]`, < 0: padding, `out[r] = 0`, no record) draws d_{i+1} = `out[r]` from its draft logits row and writes
/// the record (slots[r], i).
/// - `positions[r]`: pos_i, the position of the input token of the verify row that will check d_{i+1} (the noise key)
/// - `prev[j * ld_prev + r]`, j < i: d_{j+1} of this step (counted as output tokens for the penalties; required when
///   i > 0)
///
/// # Shapes
/// - `out`: `[num_rows]` i32, non-null
/// - `draft_q`: a view from [`DraftQ::view`]; `draft_pass < draft_q.max_drafts`
/// - `logits`: `[num_rows, vocab]` bf16 over the full vocabulary, row stride `ld_logits` (a multiple of 8, `>= vocab`
///   when `num_rows > 1`), 16-byte aligned
/// - `prev`: `[draft_pass, num_rows]` i32, row stride `ld_prev` (`>= num_rows`); required when `draft_pass > 0`
/// - `state`: `state.vocab == vocab`
/// - `slots`, `positions`: `[num_rows]` i32, non-null
/// - `workspace`: `[workspace_bytes]` u8, 256-byte aligned, at least [`draft_workspace_bytes`]
/// - `num_rows` in `0..=`[`MAX_BATCH`]; `vocab` a multiple of 8 in `8..=`[`MAX_VOCAB`](super::MAX_VOCAB);
///   `draft_pass` in `0..MAX_ROWS_PER_REQ - 1`
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
/// `state` and `draft_q` are views of live buffers of that context.
pub unsafe fn draft(args: &DraftArgs, stream: Stream) -> Result<()> {
    const OP: &str = "sample::draft";
    let DraftArgs {
        out,
        draft_q,
        logits,
        ld_logits,
        prev,
        ld_prev,
        state,
        slots,
        positions,
        num_rows,
        vocab,
        draft_pass,
        workspace,
        workspace_bytes,
    } = *args;
    ensure!(
        (0..=MAX_BATCH).contains(&num_rows) && vocab_ok(vocab),
        bad_dims(OP, "num_rows")
    );
    ensure!(
        (0..MAX_ROWS_PER_REQ - 1).contains(&draft_pass),
        Error::invalid_arg(OP, format!("draft_pass in 0..{}", MAX_ROWS_PER_REQ - 1))
    );
    if num_rows == 0 {
        return Ok(());
    }
    check_logits(OP, logits, ld_logits, num_rows, vocab)?;
    ensure!(
        !out.is_null() && !slots.is_null() && !positions.is_null(),
        Error::invalid_arg(OP, "out, slots, positions required")
    );
    ensure!(
        (draft_pass == 0 || prev.is_some_and(|_| ld_prev >= num_rows))
            && state.vocab == vocab
            && draft_q.is_none_or(|q| q.is_valid() && draft_pass < q.max_drafts),
        Error::invalid_arg(
            OP,
            "prev with ld_prev >= num_rows after pass 0, state.vocab, draft_q with draft_pass < draft_q.max_drafts"
        )
    );
    check_workspace(OP, workspace, workspace_bytes, draft_workspace_bytes(num_rows, vocab))?;
    let mut params = make_params(
        logits,
        ld_logits,
        vocab,
        num_rows,
        num_rows,
        slots,
        positions,
        state,
        draft_q.unwrap_or_default(),
        workspace,
    );
    params.draft_pass = draft_pass as i32;
    params.drafts = prev.into();
    params.ld_drafts = 1;
    params.ld_dstep = ld_prev;
    params.draft_out = out;
    let mut l = Launches::default();
    let cfg = LaunchConfig::pdl([params.nch as u32, num_rows as u32, 1], dim1(PREP_THREADS), 0, stream);
    l.add(launch_struct(sample::PREP_KERNEL, &cfg, &params));
    let cfg = LaunchConfig::pdl(dim1(num_rows as u32), dim1(SELECT_THREADS), SELECT_SMEM_BYTES, stream);
    l.add(launch_struct(sample::SELECT_KERNEL_TRUE, &cfg, &params));
    l.result(OP)
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// Byte offsets of the workspace arrays of verify / draft (each 256-byte aligned).
struct VerifyLayout {
    wmax: usize,
    warg: usize,
    wsum: usize,
    submax: usize,
    gmax: usize,
    rinfo: usize,
    surv_val: usize,
    surv_id: usize,
    pval: usize,
    pid: usize,
    rsum: usize,
    prop: usize,
    work: usize,
    work_count: usize,
    gflag: usize,
    total: usize,
}

fn verify_layout(num_reqs: i64, num_rows: i64, vocab: i64) -> VerifyLayout {
    let num_chunks = i64::from(cdiv(vocab, CHUNK_TOKENS));
    let num_slices = i64::from(cdiv(vocab, SLICE_TOKENS));
    let num_subs = i64::from(cdiv(vocab, SUB_TOKENS));
    let num_groups = i64::from(cdiv(vocab, GROUP_TOKENS));
    let mut o = 0usize;
    let mut take = |bytes: i64| {
        let at = o;
        o += aligned_bytes(bytes);
        at
    };
    let wmax = take(num_rows * num_slices * 4);
    let warg = take(num_rows * num_slices * 4);
    let wsum = take(num_rows * num_slices * 4);
    let submax = take(num_rows * num_subs * 4);
    let gmax = take(num_rows * num_groups * 4);
    let rinfo = take(num_rows * size_of::<RowInfo>() as i64);
    let surv_val = take(num_rows * EXACT_TOP_K * 4);
    let surv_id = take(num_rows * EXACT_TOP_K * 4);
    let pval = take(num_rows * num_chunks * 4);
    let pid = take(num_rows * num_chunks * 4);
    let rsum = take(num_rows * num_slices * (MAX_PROPOSALS + 1) * 4);
    let prop = take(num_rows * MAX_PROPOSALS * 8);
    let work = take(num_rows * 8);
    let work_count = take(4);
    let gflag = take(num_reqs * 4);
    VerifyLayout {
        wmax,
        warg,
        wsum,
        submax,
        gmax,
        rinfo,
        surv_val,
        surv_id,
        pval,
        pid,
        rsum,
        prop,
        work,
        work_count,
        gflag,
        total: o,
    }
}

/// Persistent pass grid: [`PASS_PER_SM`] CTAs per SM, at most one per item. Queries the SM count (cached per device
/// after the first call).
fn pass_grid(op: &'static str, items: i64) -> Result<u32> {
    let sms = sm_count().map_err(|r| Error::cuda(op, r))?;
    Ok(items.min(i64::from(sms) * PASS_PER_SM) as u32)
}

/// The parameters with the workspace views of verify_layout(num_reqs, num_rows, vocab); call fields left at defaults.
#[allow(clippy::too_many_arguments)]
fn make_params(
    logits: DevPtr,
    ld_logits: i64,
    vocab: i64,
    num_reqs: i64,
    num_rows: i64,
    slots: DevPtr,
    kv_lens: DevPtr,
    state: State,
    draft_q: DraftQ,
    workspace: DevPtr,
) -> SelectParams {
    let l = verify_layout(num_reqs, num_rows, vocab);
    // SelectParams p{}: all-zero (device pointers and integers), then the fields.
    let mut p: SelectParams = unsafe { std::mem::zeroed() };
    p.logits = logits;
    p.ld = ld_logits;
    p.vocab = vocab as i32;
    p.num_reqs = num_reqs as i32;
    p.max_rows = 1;
    p.nch = cdiv(vocab, CHUNK_TOKENS);
    p.nsl = cdiv(vocab, SLICE_TOKENS);
    p.nsub = cdiv(vocab, SUB_TOKENS);
    p.ngrp = cdiv(vocab, GROUP_TOKENS);
    p.slots = slots;
    p.kv_lens = kv_lens;
    p.ld_dstep = 1;
    p.draft_pass = -1;
    p.dq = draft_q;
    p.st = state;
    p.wmax = workspace.add(l.wmax);
    p.warg = workspace.add(l.warg);
    p.wsum = workspace.add(l.wsum);
    p.submax = workspace.add(l.submax);
    p.gmax = workspace.add(l.gmax);
    p.rinfo = workspace.add(l.rinfo);
    p.surv_val = workspace.add(l.surv_val);
    p.surv_id = workspace.add(l.surv_id);
    p.pval = workspace.add(l.pval);
    p.pid = workspace.add(l.pid);
    p.rsum = workspace.add(l.rsum);
    p.prop = workspace.add(l.prop);
    p.work = workspace.add(l.work);
    p.work_count = workspace.add(l.work_count);
    p.gflag = workspace.add(l.gflag);
    p
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_layout_is_aligned_ordered_and_sized() {
        for (num_reqs, num_rows, vocab) in [(1, 1, 8), (160, 800, 248_320), (5, 0, super::super::MAX_VOCAB)] {
            let l = verify_layout(num_reqs, num_rows, vocab);
            let offsets = [
                l.wmax,
                l.warg,
                l.wsum,
                l.submax,
                l.gmax,
                l.rinfo,
                l.surv_val,
                l.surv_id,
                l.pval,
                l.pid,
                l.rsum,
                l.prop,
                l.work,
                l.work_count,
                l.gflag,
                l.total,
            ];
            assert_eq!(offsets[0], 0);
            assert!(offsets.windows(2).all(|w| w[0] <= w[1] && w[1] % 256 == 0));
            assert_eq!(verify_workspace_bytes(num_reqs, num_rows, vocab), l.total);
        }
        assert_eq!(
            draft_workspace_bytes(37, 248_320),
            verify_workspace_bytes(37, 37, 248_320)
        );
        assert_eq!(verify_workspace_bytes(-1, 1, 8), 0);
        assert_eq!(draft_workspace_bytes(1, 0), 0);
    }

    #[test]
    fn params_layout_matches_the_workspace_layout() {
        let ws = DevPtr::new(1 << 30);
        let p = make_params(
            DevPtr::NULL,
            0,
            248_320,
            3,
            9,
            DevPtr::NULL,
            DevPtr::NULL,
            State::default(),
            DraftQ::default(),
            ws,
        );
        let l = verify_layout(3, 9, 248_320);
        assert_eq!(p.gflag.addr() - ws.addr(), l.gflag as u64);
        assert_eq!((p.nch, p.nsl, p.nsub, p.ngrp), (31, 243, 7760, 485));
        assert_eq!((p.draft_pass, p.ld_dstep, p.max_rows), (-1, 1, 1));
    }
}
