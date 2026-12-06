// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Step activation workspace: fixed-capacity device buffers reused by every step (target and MTP forward).

use anyhow::Result;
use q36_cuda::{DevPtr, DeviceBuffer, Stream};
use q36k as qk;

use crate::config::*;

pub struct Workspace {
    _buf: DeviceBuffer,
    pub bytes: usize,
    /// Row capacity of every [rows, *] activation buffer.
    pub rows: usize,
    /// Max logit rows.
    pub logit_rows: usize,
    pub residual: DevPtr, // bf16 [rows, 2048]
    pub xn: DevPtr,       // bf16 [rows, 2048]   norm output (mixer input)
    pub xn2: DevPtr,      // bf16 [rows, 2048]   post-attention norm output (MoE input)
    pub h: DevPtr,        // bf16 [rows + max_seqs, 2048] mixer output; final hidden (+ appended rows for MTP)
    pub big: DevPtr,      // bf16 [rows, 12288]  qkvz / qkv / MTP pre-fc input [rows, 4096]
    pub ba: DevPtr,       // bf16 [rows, 64]
    pub mix: DevPtr,      // bf16 [rows, 4096]   GDN / attention output (out_proj / o_proj input)
    pub q8: DevPtr,       // e4m3 [rows, 16, 256] attention q
    pub xq: DevPtr,       // e4m3 [rows, 4096]   MXFP8 activations
    pub xsf: DevPtr,      // MXFP8 activation scales
    pub sh_gu: DevPtr,    // bf16 [rows, 1024]
    pub sh_out: DevPtr,   // bf16 [rows, 2048]
    pub hm: DevPtr,       // bf16 [rows, 2048]   MTP hidden input (gathered target hidden)
    pub hl: DevPtr,       // bf16 [logit_rows, 2048] gathered rows for lm_head
    pub logits: DevPtr,   // bf16 [logit_rows, VOCAB]
    pub gemm_ws: DevPtr,
    pub gemm_ws_bytes: usize,
    pub moe_ws: DevPtr,
    pub moe_ws_bytes: usize,
    pub gdn_ws: DevPtr,
    pub gdn_ws_bytes: usize,
    pub attn_ws: DevPtr,
    pub attn_ws_bytes: usize,
    /// Attention workspace of the `kf` prefill attention of mixed batches with `EngineConfig::mixed_attn_fork` (its own
    /// counters, work list and partials while the decode attention uses `attn_ws` concurrently on the `pf` stream;
    /// see `Fwd::attn`). 0 bytes without the fork.
    pub attn_pf_ws: DevPtr,
    pub attn_pf_ws_bytes: usize,
    pub sample_ws: DevPtr,
    pub sample_ws_bytes: usize,
}

impl Workspace {
    /// `attn_pf`: allocate `attn_pf_ws` (`EngineConfig::mixed_attn_fork`).
    pub fn new(
        rows: usize,
        max_seqs: usize,
        logit_rows: usize,
        max_model_len: usize,
        attn_pf: bool,
        s: &Stream,
    ) -> Result<Self> {
        let r = rows as i64;
        let gemm_shapes = [
            (GDN_QKVZ, HIDDEN),
            (HIDDEN, GDN_VALUE_DIM),
            (QKV_PROJ, HIDDEN),
            (HIDDEN, ATTN_OUT_IN),
            (2 * SHARED_INTER, HIDDEN),
            (HIDDEN, SHARED_INTER),
        ];
        let (gemm_ws_bytes, xsf_bytes, moe_ws_bytes, gdn_ws_bytes, attn_ws_bytes, attn_pf_ws_bytes, sample_ws_bytes) = {
            // MXFP8 lm_head (full vocabulary): draft passes (M <= max_seqs) and an MXFP8 / NVFP4 target lm_head
            // (M <= logit_rows) share the GEMM workspace, activations and scales.
            let (dv, dh, hm) = (VOCAB as i64, HIDDEN as i64, max_seqs.max(logit_rows) as i64);
            let g = gemm_shapes
                .iter()
                .map(|&(n, k)| qk::gemm::mxfp8_workspace_bytes(r, n as i64, k as i64))
                .collect::<qk::Result<Vec<_>>>()?
                .into_iter()
                .max()
                .unwrap()
                .max(qk::gemm::mxfp8_workspace_bytes(hm, dv, dh)?);
            let sf = gemm_shapes
                .iter()
                .map(|&(_, k)| qk::gemm::mxfp8_act_sf_max_bytes(r, k as i64))
                .max()
                .unwrap()
                .max(qk::gemm::mxfp8_act_sf_max_bytes(hm, dh));
            let moe = qk::moe::workspace_bytes(r, EXPERTS as i64, TOP_K as i64, HIDDEN as i64, EXPERT_INTER as i64)?;
            let gdn = qk::gdn::prefill_workspace_bytes(max_seqs as i64, r);
            // Also room for the NVFP4 draft attention (--mtp-kv nvfp4), which shares this workspace.
            let attn = qk::attn::workspace_bytes(max_seqs as i64, qk::attn::DECODE_MAX_Q_LEN, max_model_len as i64)
                .max(qk::attn::decode_kv4_workspace_bytes());
            // Prefill only: counters, the `kf` work list and the largest `kf` partials (any `kf` plan fits).
            let attn_pf = if attn_pf { qk::attn::workspace_bytes(1, 1, 1) } else { 0 };
            let lr = logit_rows as i64;
            let smp = qk::sample::verify_workspace_bytes(max_seqs as i64, lr, VOCAB as i64)
                .max(qk::sample::argmax_workspace_bytes(lr, VOCAB as i64))
                .max(qk::sample::draft_workspace_bytes(max_seqs as i64, VOCAB as i64));
            (g, sf, moe, gdn, attn, attn_pf, smp)
        };
        // The MXFP8 activations of the largest GEMM input: attention o_proj rows, or the target lm_head's rows.
        let xq_bytes = (rows * ATTN_OUT_IN).max(logit_rows * HIDDEN);
        let sizes = [
            rows * HIDDEN * 2,              // residual
            rows * HIDDEN * 2,              // xn
            rows * HIDDEN * 2,              // xn2
            (rows + max_seqs) * HIDDEN * 2, // h
            rows * GDN_QKVZ * 2,            // big
            rows * GDN_BA * 2,              // ba
            rows * GDN_VALUE_DIM * 2,       // mix
            rows * Q_HEADS * HEAD_DIM,      // q8
            xq_bytes,                       // xq
            xsf_bytes,                      // xsf
            rows * 2 * SHARED_INTER * 2,    // sh_gu
            rows * HIDDEN * 2,              // sh_out
            rows * HIDDEN * 2,              // hm
            logit_rows * HIDDEN * 2,        // hl
            logit_rows * VOCAB * 2,         // logits
            gemm_ws_bytes,
            moe_ws_bytes,
            gdn_ws_bytes,
            attn_ws_bytes,
            attn_pf_ws_bytes,
            sample_ws_bytes,
        ];
        let al = |b: usize| b.div_ceil(256) * 256;
        let bytes: usize = sizes.iter().map(|&b| al(b)).sum();
        let buf = DeviceBuffer::alloc(bytes)?;
        let mut ptrs = Vec::with_capacity(sizes.len());
        let mut off = 0;
        for &b in &sizes {
            ptrs.push(buf.ptr().add(off));
            off += al(b);
        }
        let p = |i: usize| ptrs[i];
        let ws = Self {
            bytes,
            rows,
            logit_rows,
            residual: p(0),
            xn: p(1),
            xn2: p(2),
            h: p(3),
            big: p(4),
            ba: p(5),
            mix: p(6),
            q8: p(7),
            xq: p(8),
            xsf: p(9),
            sh_gu: p(10),
            sh_out: p(11),
            hm: p(12),
            hl: p(13),
            logits: p(14),
            gemm_ws: p(15),
            gemm_ws_bytes,
            moe_ws: p(16),
            moe_ws_bytes,
            gdn_ws: p(17),
            gdn_ws_bytes,
            attn_ws: p(18),
            attn_ws_bytes,
            attn_pf_ws: p(19),
            attn_pf_ws_bytes,
            sample_ws: p(20),
            sample_ws_bytes,
            _buf: buf,
        };
        let st = qk::Stream::from_raw(s.raw());
        unsafe { qk::attn::workspace_init(qk::DevPtr::new(ws.attn_ws.0), ws.attn_ws_bytes, st)? };
        if ws.attn_pf_ws_bytes > 0 {
            unsafe { qk::attn::workspace_init(qk::DevPtr::new(ws.attn_pf_ws.0), ws.attn_pf_ws_bytes, st)? };
        }
        Ok(ws)
    }
}
