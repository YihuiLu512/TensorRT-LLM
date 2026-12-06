// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests of the batched GEMM export. `reference_dump` (GPU, ignored by default) prints, for every config and a sweep of
//! MoE shapes, isValidConfig / workspace size / launch grid / a hash of the KernelParams bytes, and the runner's
//! passing / sorted valid config lists, in a format comparable with a reference dump of the upstream runner
//! (Q36K_BMM_DUMP=<file>).
use std::ffi::c_void;
use std::fmt::Write as _;

use super::*;
use crate::trtllm::gen::Dtype;

#[test]
fn metainfo_parses() {
    match configs() {
        Ok(c) => {
            assert_eq!(c.len(), 334);
            assert!(c.iter().all(|c| crate::blobs::blob(&c.blob).is_some()));
        }
        Err(e) => eprintln!("skipped: {e}"),
    }
    assert_eq!(kernel_name(-1).to_bytes(), b"");
    assert_eq!(kernel_name(1 << 40).to_bytes(), b"");
}

fn max_ctas(t: i32, top_k: i32, e: i32, tile: i32) -> i32 {
    let mut rem = t * top_k;
    let mut mx = 0;
    let f = e.min(rem);
    mx += f;
    rem -= f;
    if rem > 0 {
        mx += rem / tile;
    }
    mx
}

fn fnv(b: &[u8]) -> u64 {
    let mut h = 1469598103934665603u64;
    for &x in b {
        h ^= u64::from(x);
        h = h.wrapping_mul(1099511628211);
    }
    h
}

fn shapes() -> Vec<(i32, i32, i32, i32, i32)> {
    let mut v = Vec::new();
    for fc in 1..=2 {
        for i in [128, 256, 384, 512, 640, 768, 1024] {
            for h in [256, 512, 1024, 2048, 3072, 4096] {
                for t in [1, 5, 64, 513, 4096, 32768] {
                    for e in [4, 32, 128, 512] {
                        v.push((fc, i, h, t, e));
                    }
                }
            }
        }
    }
    v
}

fn p<T>(x: u64) -> *mut T {
    x as usize as *mut T
}

#[test]
#[ignore = "needs a GPU and the fimoe/bmm blobs; writes Q36K_BMM_DUMP"]
fn reference_dump() {
    crate::cubins::ensure_context().unwrap();
    let cfgs = configs().unwrap();
    let mut out = String::new();
    let mut dumped = 0;
    for &(fc, i, h, t, e) in &shapes() {
        let (m, nn, k) = (t, if fc == 1 { 2 * i } else { h }, if fc == 1 { h } else { i });
        writeln!(out, "S fc{fc} I{i} H{h} T{t} E{e}").unwrap();
        for (ci, cfg) in cfgs.iter().enumerate() {
            let mut d = BatchedGemmData::default();
            let pd = &mut d.problem_dimensions;
            pd.num_batches = e;
            pd.num_tokens = t;
            pd.batch_m = false;
            pd.m = nn;
            pd.n = m;
            pd.k = k;
            pd.valid_m = nn;
            pd.valid_n = m;
            pd.valid_k = k;
            pd.max_num_ctas_in_token_dim = max_ctas(t, 8, e, cfg.options.tile_n);
            let ib = &mut d.input_buffers;
            ib.ptr_a = p(0x7f0000000000);
            ib.ptr_sf_a = p(0x7f0100000000);
            ib.ptr_b = p(0x7f0200000000);
            ib.ptr_sf_b = p(0x7f0300000000);
            ib.ptr_scale_c = p(0x7f0400000000);
            ib.ptr_scale_gate = p(0x7f0400000100);
            ib.ptr_scale_act = p(0x7f0400000100);
            ib.ptr_bias = p(0x7f0500000000);
            ib.ptr_gated_act_alpha = p(0x7f0600000000);
            ib.ptr_gated_act_beta = p(0x7f0600000200);
            ib.ptr_clamp_limit = p(0x7f0600000400);
            ib.ptr_route_map = p(0x7f0700000000);
            ib.ptr_total_num_padded_tokens = p(0x7f0800000000);
            ib.ptr_cta_idx_xy_to_batch_idx = p(0x7f0800001000);
            ib.ptr_cta_idx_xy_to_mn_limit = p(0x7f0800002000);
            ib.ptr_num_non_exiting_ctas = p(0x7f0800003000);
            d.output_buffers.ptr_c = p(0x7f0900000000);
            d.output_buffers.ptr_sf_c = p(0x7f0a00000000);
            if !is_valid_config(cfg, &d) {
                continue;
            }
            let opt = get_options_from_config_and_data(cfg, &d);
            write!(out, "V {ci} ws={}", get_workspace_size_in_bytes(cfg, &d)).unwrap();
            let pd = &d.problem_dimensions;
            let r = (|| -> Result<(), crate::trtllm::Error> {
                let (nb, _, _) = get_grid_dim(&opt, Some(pd.max_num_ctas_in_token_dim))?;
                let g = get_launch_grid(&opt, Some(pd.max_num_ctas_in_token_dim), 148)?;
                write!(out, " grid={},{},{}", g[0], g[1], g[2]).unwrap();
                let ib = &d.input_buffers;
                let nul: *const c_void = std::ptr::null();
                let kp = set_kernel_params(
                    &opt,
                    false,
                    &SetupArgs {
                        ptr_a: ib.ptr_a,
                        ptr_b: ib.ptr_b,
                        ptr_c: d.output_buffers.ptr_c,
                        d_sf_a: ib.ptr_sf_a,
                        d_sf_b: ib.ptr_sf_b,
                        ptr_per_token_sf_a: nul,
                        ptr_per_token_sf_b: nul,
                        ptr_sparsity_info_a: nul,
                        ptr_bias: ib.ptr_bias,
                        ptr_permuted_idx_to_bias_row_idx: nul.cast(),
                        d_sf_c: d.output_buffers.ptr_sf_c,
                        ptr_scale_c: ib.ptr_scale_c,
                        ptr_scale_act: ib.ptr_scale_act,
                        ptr_scale_gate: ib.ptr_scale_gate,
                        ptr_clamp_limit: ib.ptr_clamp_limit,
                        ptr_gated_act_alpha: ib.ptr_gated_act_alpha,
                        ptr_gated_act_beta: ib.ptr_gated_act_beta,
                        route_map: ib.ptr_route_map,
                        row_max: std::ptr::null_mut(),
                        row_max_bars: std::ptr::null_mut(),
                        rank: 0,
                        world_size: 1,
                        ptr_multicast_completion_bar_uc: std::ptr::null_mut(),
                        ptr_multicast_completion_bar_mc: std::ptr::null_mut(),
                        permuted_idx_to_expanded_idx: nul.cast(),
                        expert_weights_ptr: nul,
                        ptr_num_non_exiting_ctas: ib.ptr_num_non_exiting_ctas,
                        ptr_total_num_padded_tokens: ib.ptr_total_num_padded_tokens,
                        ptr_cta_idx_xy_to_batch_idx: ib.ptr_cta_idx_xy_to_batch_idx,
                        ptr_cta_idx_xy_to_mn_limit: ib.ptr_cta_idx_xy_to_mn_limit,
                        max_num_ctas: nb,
                        ptr_dynamic_tile_counter: std::ptr::null_mut(),
                    },
                )?;
                // No masking before hashing: the bytes upstream leaves indeterminate are zero here (and the reference
                // zeroes them before hashing).
                write!(out, " params={:016x}", fnv(kp.as_bytes())).unwrap();
                if dumped < 4 {
                    dumped += 1;
                    out += "\nHEX ";
                    for b in &kp.as_bytes()[..1024] {
                        write!(out, "{b:02x}").unwrap();
                    }
                }
                Ok(())
            })();
            if let Err(e) = r {
                write!(out, " E {e}").unwrap();
            }
            out += "\n";
        }
    }
    for fc in 1..=2 {
        for da in [Dtype::MxE4m3, Dtype::MxE2m1] {
            for tile in [8, 16, 32, 64, 128, 256] {
                let o = RunnerOptions {
                    dtype_a: da,
                    dtype_b: Dtype::MxE4m3,
                    dtype_c: if fc == 1 { Dtype::MxE4m3 } else { Dtype::Bfloat16 },
                    act_type: ActType::SwiGlu,
                    eltwise_act_type: EltwiseActType::None,
                    deep_seek_fp8: false,
                    fused_act: fc == 1,
                    route_act: fc == 1,
                    static_batch: false,
                    transpose_mma_output: true,
                    tile_size: tile,
                    epilogue_tile_m: 128,
                    use_shuffled_matrix: true,
                    weight_layout: MatrixLayout::MajorK,
                    bias_type: BiasType::None,
                    fused_bias_shuffle_mode: FusedBiasShuffleMode::None,
                    bias_dtype: if fc == 1 { Dtype::Bfloat16 } else { Dtype::Fp32 },
                    use_per_token_scaling: false,
                    per_token_sf_dtype: Dtype::Void,
                    use_per_channel_scaling: false,
                };
                writeln!(out, "R fc{fc} {} tile{tile}", da.to_str()).unwrap();
                let r = match BatchedGemmRunner::new(o) {
                    Ok(r) => r,
                    Err(e) => {
                        writeln!(out, "E {e}").unwrap();
                        continue;
                    }
                };
                out += "passing";
                for x in r.passing_config_indices() {
                    write!(out, " {x}").unwrap();
                }
                out += "\n";
                for &(sfc, i, h, t, e) in &shapes() {
                    if sfc != fc {
                        continue;
                    }
                    let (m, nn, k) = (t, if fc == 1 { 2 * i } else { h }, if fc == 1 { h } else { i });
                    let mc = max_ctas(t, 8, e, tile);
                    write!(out, "Q I{i} H{h} T{t} E{e}:").unwrap();
                    match r.get_valid_config_indices(m, nn, k, &[], t, e, mc) {
                        Ok(v) => {
                            for x in &v {
                                write!(out, " {x}").unwrap();
                            }
                            let ws = r
                                .get_workspace_size_in_bytes(m, nn, k, &[], t, e, mc, v[0] as i32)
                                .unwrap();
                            let def = r.get_default_valid_config_index(m, nn, k, &[], t, e, mc).unwrap();
                            let ok = r.is_valid_config_index(v[0] as i32, m, nn, k, &[], t, e, mc);
                            write!(out, " ws={ws} def={def} ok={}", i32::from(ok)).unwrap();
                        }
                        Err(e) => write!(out, " E {e}").unwrap(),
                    }
                    out += "\n";
                }
            }
        }
    }
    let path = std::env::var("Q36K_BMM_DUMP").unwrap_or_else(|_| "bmm_dump.txt".into());
    std::fs::write(&path, out).unwrap();
    eprintln!("wrote {path}");
}
