// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Single-pass little-endian columnar `Frame` encoder and in-place backlog row merger.
//!
//! Compact `FrameRow` (zero heap allocations in the steady-state 1..8 token decode path, covering
//! both non-speculative 1-token steps and MTP=5 up to 6-token steps), fast native-endian bulk copy
//! on little-endian CPUs (aarch64 / x86_64), and zero-branch steady-state fast path when no
//! optional columns are present.

use prost::Message;

use crate::pb;

pub const ROW_FLAG_FIRST_ROW: u16 = pb::RowFlag::FirstRow as u16;
pub const ROW_FLAG_SEQ_FINAL: u16 = pb::RowFlag::SeqFinal as u16;
pub const ROW_FLAG_REQUEST_DONE: u16 = pb::RowFlag::RequestDone as u16;
pub const ROW_FLAG_HAS_EXTRA: u16 = pb::RowFlag::HasExtra as u16;
pub const ROW_FLAG_HAS_LOGPROBS: u16 = pb::RowFlag::HasLogprobs as u16;
pub const ROW_FLAG_OMIT_FIRST_LOGPROB: u16 = pb::RowFlag::OmitFirstLogprob as u16;
pub const ROW_FLAG_HAS_CUM_LOGPROB: u16 = pb::RowFlag::HasCumLogprob as u16;

pub const NO_STOP_INDEX: i32 = -1;
pub const NO_REPLACE_FROM: u32 = 0xFFFF_FFFF;
pub const NO_EXTRA_INDEX: u32 = 0xFFFF_FFFF;

/// Number of tokens stored inline in `RowTokens` with zero heap allocation.
/// 8 tokens covers both single-token decode and MTP=5 (up to 6 tokens/step) plus small merges.
pub const INLINE_TOKENS_CAP: usize = 8;

/// Small-buffer token storage: zero heap allocation for `<= INLINE_TOKENS_CAP` tokens.
#[derive(Clone, Debug)]
pub enum RowTokens {
    Inline {
        buf: [i32; INLINE_TOKENS_CAP],
        len: u8,
    },
    Heap(Vec<i32>),
}

impl Default for RowTokens {
    #[inline]
    fn default() -> Self {
        Self::Inline {
            buf: [0; INLINE_TOKENS_CAP],
            len: 0,
        }
    }
}

impl RowTokens {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn from_one(tok: i32) -> Self {
        let mut buf = [0i32; INLINE_TOKENS_CAP];
        buf[0] = tok;
        Self::Inline { buf, len: 1 }
    }

    #[inline]
    pub fn from_slice(src: &[i32]) -> Self {
        if src.len() <= INLINE_TOKENS_CAP {
            let mut buf = [0i32; INLINE_TOKENS_CAP];
            buf[..src.len()].copy_from_slice(src);
            Self::Inline {
                buf,
                len: src.len() as u8,
            }
        } else {
            Self::Heap(src.to_vec())
        }
    }

    #[inline]
    pub fn from_u32_slice(src: &[u32]) -> Self {
        if src.len() <= INLINE_TOKENS_CAP {
            let mut buf = [0i32; INLINE_TOKENS_CAP];
            for (dst, &v) in buf.iter_mut().zip(src.iter()) {
                *dst = v as i32;
            }
            Self::Inline {
                buf,
                len: src.len() as u8,
            }
        } else {
            Self::Heap(src.iter().map(|&v| v as i32).collect())
        }
    }

    #[inline]
    pub fn from_vec(v: Vec<i32>) -> Self {
        if v.len() <= INLINE_TOKENS_CAP {
            Self::from_slice(&v)
        } else {
            Self::Heap(v)
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[i32] {
        match self {
            Self::Inline { buf, len } => &buf[..(*len as usize)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len as usize,
            Self::Heap(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn push(&mut self, tok: i32) {
        match self {
            Self::Inline { buf, len } => {
                let n = *len as usize;
                if n < INLINE_TOKENS_CAP {
                    buf[n] = tok;
                    *len = (n + 1) as u8;
                } else {
                    let mut v = Vec::with_capacity(INLINE_TOKENS_CAP * 2);
                    v.extend_from_slice(&buf[..INLINE_TOKENS_CAP]);
                    v.push(tok);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(tok),
        }
    }

    #[inline]
    pub fn extend_from_slice(&mut self, extra: &[i32]) {
        if extra.is_empty() {
            return;
        }
        match self {
            Self::Inline { buf, len } => {
                let n = *len as usize;
                let total = n + extra.len();
                if total <= INLINE_TOKENS_CAP {
                    buf[n..total].copy_from_slice(extra);
                    *len = total as u8;
                } else {
                    let mut v = Vec::with_capacity(total.next_power_of_two());
                    v.extend_from_slice(&buf[..n]);
                    v.extend_from_slice(extra);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.extend_from_slice(extra),
        }
    }
}

/// Compact row representation for `encode_frame`:
/// - `extra` is boxed (`Option<Box<pb::RowExtra>>`) so steady-state decode rows pay 8 bytes instead of
///   the full `pb::RowExtra` struct (~240+ bytes).
/// - `tokens` stores up to 8 tokens inline with zero heap allocation.
#[derive(Clone, Debug)]
pub struct FrameRow {
    pub handle: u64,
    pub tokens: RowTokens,
    pub extra: Option<Box<pb::RowExtra>>,
    pub stop_index: i32,
    pub decoding_iter: u32,
    pub cached_tokens: u32,
    pub seq: u32,
    pub replace_from: u32,
    pub cum_logprob: f64, // NaN when unset (avoids Option<f64> tag + padding)
    pub row_flags: u16,
    pub finish: u8,
    pub has_cum_logprob: bool,
}

impl FrameRow {
    #[inline]
    pub fn new(handle: u64) -> Self {
        Self {
            handle,
            tokens: RowTokens::new(),
            extra: None,
            stop_index: NO_STOP_INDEX,
            decoding_iter: 0,
            cached_tokens: 0,
            seq: 0,
            replace_from: NO_REPLACE_FROM,
            cum_logprob: f64::NAN,
            row_flags: 0,
            finish: pb::FinishReason::NotFinished as u8,
            has_cum_logprob: false,
        }
    }

    #[inline]
    pub fn with_tokens(handle: u64, tokens: RowTokens) -> Self {
        Self {
            handle,
            tokens,
            extra: None,
            stop_index: NO_STOP_INDEX,
            decoding_iter: 0,
            cached_tokens: 0,
            seq: 0,
            replace_from: NO_REPLACE_FROM,
            cum_logprob: f64::NAN,
            row_flags: 0,
            finish: pb::FinishReason::NotFinished as u8,
            has_cum_logprob: false,
        }
    }

    #[inline]
    pub fn set_cum_logprob(&mut self, lp: f64) {
        self.cum_logprob = lp;
        self.has_cum_logprob = true;
        self.row_flags |= ROW_FLAG_HAS_CUM_LOGPROB;
    }

    #[inline]
    pub fn estimated_bytes(&self) -> usize {
        let mut sz = 24 + self.tokens.len() * 4;
        if let Some(ex) = &self.extra {
            sz += ex.encoded_len() + 8;
        }
        sz
    }
}

/// In-place merge of a later row into an earlier row of the same `(handle, seq)` during backlog
/// coalescing, preserving `prompt_info` from `earlier` and `final_info`/`error`/`handoff` from `later`.
#[inline]
pub fn merge_row_into(earlier: &mut FrameRow, later: FrameRow) {
    earlier.tokens.extend_from_slice(later.tokens.as_slice());
    earlier.finish = later.finish;
    earlier.row_flags |= later.row_flags;
    if later.stop_index != NO_STOP_INDEX {
        earlier.stop_index = later.stop_index;
    }
    if later.has_cum_logprob {
        earlier.cum_logprob = later.cum_logprob;
        earlier.has_cum_logprob = true;
    }
    if later.decoding_iter != 0 {
        earlier.decoding_iter = later.decoding_iter;
    }
    if later.cached_tokens != 0 {
        earlier.cached_tokens = later.cached_tokens;
    }

    match (earlier.extra.as_mut(), later.extra) {
        (None, None) => {
            earlier.row_flags &= !ROW_FLAG_HAS_EXTRA;
        }
        (Some(_), None) => {
            earlier.row_flags |= ROW_FLAG_HAS_EXTRA;
        }
        (None, Some(ex)) => {
            earlier.extra = Some(ex);
            earlier.row_flags |= ROW_FLAG_HAS_EXTRA;
        }
        (Some(ex_a), Some(ex_b)) => {
            if ex_a.prompt_info.is_none() && ex_b.prompt_info.is_some() {
                ex_a.prompt_info = ex_b.prompt_info;
            }
            if ex_b.final_info.is_some() {
                ex_a.final_info = ex_b.final_info;
            }
            if ex_b.error.is_some() {
                ex_a.error = ex_b.error;
            }
            if ex_b.handoff.is_some() {
                ex_a.handoff = ex_b.handoff;
            }
            if ex_b.step_metrics.is_some() {
                ex_a.step_metrics = ex_b.step_metrics;
            }
            ex_a.tensors.extend(ex_b.tensors);
            earlier.row_flags |= ROW_FLAG_HAS_EXTRA;
        }
    }
}

/// Backwards-compatible owned wrapper around [`merge_row_into`].
#[inline]
pub fn merge_rows_same_handle(mut earlier: FrameRow, later: FrameRow) -> FrameRow {
    merge_row_into(&mut earlier, later);
    earlier
}

#[inline]
unsafe fn write_u64_le_at(ptr: *mut u8, val: u64) {
    let b = val.to_le_bytes();
    std::ptr::copy_nonoverlapping(b.as_ptr(), ptr, 8);
}

#[inline]
unsafe fn write_u32_le_at(ptr: *mut u8, val: u32) {
    let b = val.to_le_bytes();
    std::ptr::copy_nonoverlapping(b.as_ptr(), ptr, 4);
}

#[inline]
unsafe fn write_i32_le_at(ptr: *mut u8, val: i32) {
    let b = val.to_le_bytes();
    std::ptr::copy_nonoverlapping(b.as_ptr(), ptr, 4);
}

#[inline]
unsafe fn write_u16_le_at(ptr: *mut u8, val: u16) {
    let b = val.to_le_bytes();
    std::ptr::copy_nonoverlapping(b.as_ptr(), ptr, 2);
}

#[inline]
unsafe fn write_i32_slice_le_at(dst: *mut u8, src: &[i32]) {
    if src.is_empty() {
        return;
    }
    #[cfg(target_endian = "little")]
    {
        std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, dst, src.len() * 4);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (i, &v) in src.iter().enumerate() {
            write_i32_le_at(dst.add(i * 4), v);
        }
    }
}

/// Encodes rows + piggybacked acks + iteration stats into one little-endian columnar `Frame`,
/// draining `rows` in place so the caller can recycle its backing `Vec<FrameRow>` allocation.
pub fn encode_frame_reuse(
    frame_seq: u64,
    iter_first: u64,
    iter_last: u64,
    emit_time_ns: u64,
    rows: &mut Vec<FrameRow>,
    acks: Vec<pb::SubmitAck>,
    iteration_stats: Vec<pb::IterationStats>,
) -> pb::Frame {
    let n = rows.len();
    let mut frame = pb::Frame {
        frame_seq,
        iter_first,
        iter_last,
        emit_time_ns,
        n_rows: n as u32,
        acks,
        iteration_stats,
        ..Default::default()
    };

    if n == 0 {
        return frame;
    }

    let mut any_seq = false;
    let mut any_stop = false;
    let mut any_replace = false;
    let mut any_cum_lp = false;
    let mut any_dec_iter = false;
    let mut any_cached = false;
    let mut any_extra = false;
    let mut total_tokens = 0usize;

    // Check for uniform 1-token-per-row steady-state fast path (common non-speculative decode step)
    // vs variable-length steady-state (MTP speculative decode) vs general optional-columns path.
    let mut all_single_tok = true;
    for r in rows.iter() {
        let len = r.tokens.len();
        total_tokens += len;
        all_single_tok &= len == 1;
        any_seq |= r.seq != 0;
        any_stop |= r.stop_index != NO_STOP_INDEX;
        any_replace |= r.replace_from != NO_REPLACE_FROM;
        any_cum_lp |= r.has_cum_logprob;
        any_dec_iter |= r.decoding_iter != 0;
        any_cached |= r.cached_tokens != 0;
        any_extra |= r.extra.is_some();
    }

    // Allocate exact-sized column buffers once and write directly via raw pointers (no per-element
    // Vec capacity checks or zero-initialization).
    let mut handle_col: Vec<u8> = Vec::with_capacity(n * 8);
    let mut tok_off_col: Vec<u8> = Vec::with_capacity((n + 1) * 4);
    let mut tok_col: Vec<u8> = Vec::with_capacity(total_tokens * 4);
    let mut fin_col: Vec<u8> = Vec::with_capacity(n);
    let mut flag_col: Vec<u8> = Vec::with_capacity(n * 2);

    let has_any_optional =
        any_seq | any_stop | any_replace | any_cum_lp | any_dec_iter | any_cached | any_extra;

    if !has_any_optional {
        // Steady-state zero-branch fast path (common decode step: no extras, no optional columns).
        unsafe {
            let h_ptr = handle_col.as_mut_ptr();
            let off_ptr = tok_off_col.as_mut_ptr();
            let tok_ptr = tok_col.as_mut_ptr();
            let fin_ptr = fin_col.as_mut_ptr();
            let flg_ptr = flag_col.as_mut_ptr();

            write_u32_le_at(off_ptr, 0);
            if all_single_tok {
                for (i, r) in rows.iter().enumerate() {
                    write_u64_le_at(h_ptr.add(i * 8), r.handle);
                    *fin_ptr.add(i) = r.finish;
                    write_u16_le_at(flg_ptr.add(i * 2), r.row_flags & !ROW_FLAG_HAS_EXTRA);
                    let t0 = match &r.tokens {
                        RowTokens::Inline { buf, .. } => buf[0],
                        RowTokens::Heap(v) => v[0],
                    };
                    write_i32_le_at(tok_ptr.add(i * 4), t0);
                    write_u32_le_at(off_ptr.add((i + 1) * 4), (i + 1) as u32);
                }
                tok_col.set_len(n * 4);
            } else {
                let mut tok_cursor = 0usize;
                for (i, r) in rows.iter().enumerate() {
                    write_u64_le_at(h_ptr.add(i * 8), r.handle);
                    *fin_ptr.add(i) = r.finish;
                    write_u16_le_at(flg_ptr.add(i * 2), r.row_flags & !ROW_FLAG_HAS_EXTRA);

                    let ts = r.tokens.as_slice();
                    if ts.len() == 1 {
                        write_i32_le_at(tok_ptr.add(tok_cursor * 4), ts[0]);
                        tok_cursor += 1;
                    } else if !ts.is_empty() {
                        write_i32_slice_le_at(tok_ptr.add(tok_cursor * 4), ts);
                        tok_cursor += ts.len();
                    }
                    write_u32_le_at(off_ptr.add((i + 1) * 4), tok_cursor as u32);
                }
                tok_col.set_len(tok_cursor * 4);
            }

            handle_col.set_len(n * 8);
            tok_off_col.set_len((n + 1) * 4);
            fin_col.set_len(n);
            flag_col.set_len(n * 2);
        }
        rows.clear();

        frame.handle = handle_col;
        frame.token_offsets = tok_off_col;
        frame.tokens = tok_col;
        frame.finish = fin_col;
        frame.row_flags = flag_col;
        return frame;
    }

    // General path with one or more optional columns present.
    let mut seq_col: Vec<u8> = if any_seq { Vec::with_capacity(n * 4) } else { Vec::new() };
    let mut stop_col: Vec<u8> = if any_stop { Vec::with_capacity(n * 4) } else { Vec::new() };
    let mut rep_col: Vec<u8> = if any_replace { Vec::with_capacity(n * 4) } else { Vec::new() };
    let mut cum_col: Vec<u8> = if any_cum_lp { Vec::with_capacity(n * 8) } else { Vec::new() };
    let mut dec_col: Vec<u8> = if any_dec_iter { Vec::with_capacity(n * 4) } else { Vec::new() };
    let mut cache_col: Vec<u8> = if any_cached { Vec::with_capacity(n * 4) } else { Vec::new() };
    let mut ext_idx_col: Vec<u8> = if any_extra { Vec::with_capacity(n * 4) } else { Vec::new() };
    let mut extras: Vec<pb::RowExtra> = if any_extra { Vec::with_capacity(n.min(64)) } else { Vec::new() };

    unsafe {
        let h_ptr = handle_col.as_mut_ptr();
        let off_ptr = tok_off_col.as_mut_ptr();
        let tok_ptr = tok_col.as_mut_ptr();
        let fin_ptr = fin_col.as_mut_ptr();
        let flg_ptr = flag_col.as_mut_ptr();

        let seq_ptr = seq_col.as_mut_ptr();
        let stop_ptr = stop_col.as_mut_ptr();
        let rep_ptr = rep_col.as_mut_ptr();
        let cum_ptr = cum_col.as_mut_ptr();
        let dec_ptr = dec_col.as_mut_ptr();
        let cache_ptr = cache_col.as_mut_ptr();
        let ext_ptr = ext_idx_col.as_mut_ptr();

        write_u32_le_at(off_ptr, 0);
        let mut tok_cursor = 0usize;

        for (i, r) in rows.drain(..).enumerate() {
            let mut flags = r.row_flags;
            if r.extra.is_some() {
                flags |= ROW_FLAG_HAS_EXTRA;
            } else {
                flags &= !ROW_FLAG_HAS_EXTRA;
            }
            if r.has_cum_logprob {
                flags |= ROW_FLAG_HAS_CUM_LOGPROB;
            } else {
                flags &= !ROW_FLAG_HAS_CUM_LOGPROB;
            }

            write_u64_le_at(h_ptr.add(i * 8), r.handle);
            *fin_ptr.add(i) = r.finish;
            write_u16_le_at(flg_ptr.add(i * 2), flags);

            let ts = r.tokens.as_slice();
            if ts.len() == 1 {
                write_i32_le_at(tok_ptr.add(tok_cursor * 4), ts[0]);
                tok_cursor += 1;
            } else if !ts.is_empty() {
                write_i32_slice_le_at(tok_ptr.add(tok_cursor * 4), ts);
                tok_cursor += ts.len();
            }
            write_u32_le_at(off_ptr.add((i + 1) * 4), tok_cursor as u32);

            if any_seq {
                write_u32_le_at(seq_ptr.add(i * 4), r.seq);
            }
            if any_stop {
                write_i32_le_at(stop_ptr.add(i * 4), r.stop_index);
            }
            if any_replace {
                write_u32_le_at(rep_ptr.add(i * 4), r.replace_from);
            }
            if any_cum_lp {
                let v = if r.has_cum_logprob { r.cum_logprob } else { f64::NAN };
                write_u64_le_at(cum_ptr.add(i * 8), v.to_bits());
            }
            if any_dec_iter {
                write_u32_le_at(dec_ptr.add(i * 4), r.decoding_iter);
            }
            if any_cached {
                write_u32_le_at(cache_ptr.add(i * 4), r.cached_tokens);
            }
            if any_extra {
                if let Some(ex) = r.extra {
                    let idx = extras.len() as u32;
                    extras.push(*ex);
                    write_u32_le_at(ext_ptr.add(i * 4), idx);
                } else {
                    write_u32_le_at(ext_ptr.add(i * 4), NO_EXTRA_INDEX);
                }
            }
        }

        handle_col.set_len(n * 8);
        tok_off_col.set_len((n + 1) * 4);
        tok_col.set_len(tok_cursor * 4);
        fin_col.set_len(n);
        flag_col.set_len(n * 2);
        if any_seq {
            seq_col.set_len(n * 4);
        }
        if any_stop {
            stop_col.set_len(n * 4);
        }
        if any_replace {
            rep_col.set_len(n * 4);
        }
        if any_cum_lp {
            cum_col.set_len(n * 8);
        }
        if any_dec_iter {
            dec_col.set_len(n * 4);
        }
        if any_cached {
            cache_col.set_len(n * 4);
        }
        if any_extra {
            ext_idx_col.set_len(n * 4);
        }
    }

    frame.handle = handle_col;
    frame.seq = seq_col;
    frame.token_offsets = tok_off_col;
    frame.tokens = tok_col;
    frame.finish = fin_col;
    frame.row_flags = flag_col;
    frame.stop_index = stop_col;
    frame.replace_from = rep_col;
    frame.cum_logprob = cum_col;
    frame.decoding_iter = dec_col;
    frame.cached_tokens = cache_col;
    frame.extra_index = ext_idx_col;
    frame.extras = extras;
    frame
}

/// Encodes rows + piggybacked acks + iteration stats into one little-endian columnar `Frame`.
#[inline]
pub fn encode_frame(
    frame_seq: u64,
    iter_first: u64,
    iter_last: u64,
    emit_time_ns: u64,
    mut rows: Vec<FrameRow>,
    acks: Vec<pb::SubmitAck>,
    iteration_stats: Vec<pb::IterationStats>,
) -> pb::Frame {
    encode_frame_reuse(
        frame_seq,
        iter_first,
        iter_last,
        emit_time_ns,
        &mut rows,
        acks,
        iteration_stats,
    )
}
