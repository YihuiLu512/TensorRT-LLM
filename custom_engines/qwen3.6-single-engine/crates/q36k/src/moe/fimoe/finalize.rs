// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from FlashInfer 0.7.4 csrc/fused_moe/trtllm_backend/trtllm_fused_moe_dev_kernel.cu and
// include/flashinfer/trtllm/fused_moe/DevKernel.h (https://github.com/flashinfer-ai/flashinfer, Copyright (c)
// 2022-2024, NVIDIA CORPORATION, Apache-2.0): translated from C++ to Rust and modified.

//! `moe::dev::finalize::run` (trtllm_fused_moe_dev_kernel.cu) with DevKernel.h's finalize::Data / KernelParams and the
//! LAUNCH_TOPK_EXPW / LAUNCH_EXPW / LAUNCH_FINALIZE_PDL / LAUNCH_PDL dispatch.
#![allow(non_snake_case)]
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{LazyLock, Mutex};

use super::{fi_error, fi_warn, kernel_by_key, launch_params, Site};
use crate::cubins::Kernel;
use crate::ffi::CUstream;
use crate::trtllm::gen::Dtype;
use crate::trtllm::Error;

const SRC: &str = "src/trtllm_fused_moe_dev_kernel.cu";

/// FINALIZE_THREADS_PER_BLOCK.
const FINALIZE_THREADS_PER_BLOCK: u32 = 256;
/// MaxTopK (finalizeKernelVecLoad).
const MAX_TOP_K: i32 = 64;
/// SMALL_BATCH_FINALIZE_THREADS.
const SMALL_BATCH_FINALIZE_THREADS: i32 = 256;
/// SMALL_BATCH_FINALIZE_MAX_LOADS.
const SMALL_BATCH_FINALIZE_MAX_LOADS: i32 = 4;
/// SMALL_BATCH_FINALIZE_MAX_TOPK_GROUPS.
const SMALL_BATCH_FINALIZE_MAX_TOPK_GROUPS: i32 = 16;

/// finalize::Data (DevKernel.h), with its default member initializers ([`Default`]; members without one are zero /
/// null here).
#[derive(Clone, Debug)]
pub(crate) struct Data {
    pub dtype_elt: Dtype,
    pub dtype_exp_w: Dtype,
    pub use_pdl: bool,
    pub use_deep_seek_fp8: bool,
    pub in_ptr: *mut c_void,
    pub in_ptr2: *mut c_void,
    pub out_ptr: *mut c_void,
    pub in_dq_sfs_ptr: *mut f32,
    pub out_dq_sfs_ptr: *mut f32,
    pub expert_weights_ptr: *mut c_void,
    pub expanded_idx_to_permuted_idx: *mut i32,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub top_k: i32,
    /// Final output row width of the MoE block.
    pub hidden_dim: i32,
    /// Hidden dimension output stride of FC2.
    pub hidden_dim_padded: i32,
    pub total_num_padded_tokens: *const i32,
}

impl Default for Data {
    fn default() -> Self {
        let null = std::ptr::null_mut();
        Data {
            dtype_elt: Dtype::Fp16,
            dtype_exp_w: Dtype::Bfloat16,
            use_pdl: false,
            use_deep_seek_fp8: false,
            in_ptr: null,
            in_ptr2: null,
            out_ptr: null,
            in_dq_sfs_ptr: std::ptr::null_mut(),
            out_dq_sfs_ptr: std::ptr::null_mut(),
            expert_weights_ptr: null,
            expanded_idx_to_permuted_idx: std::ptr::null_mut(),
            num_tokens: 0,
            num_experts: 0,
            top_k: 0,
            hidden_dim: 0,
            hidden_dim_padded: 0,
            total_num_padded_tokens: std::ptr::null(),
        }
    }
}

/// finalize::KernelParams<Type, TypeExpW, TopKUnrollFactor, UseSecondInput, UsePdl> (layout independent of the
/// template arguments). Bytes 76..80 are padding (zero).
#[repr(C)]
pub(crate) struct KernelParams {
    pub inPtr: *const c_void,
    pub inPtr2: *const c_void,
    pub expertWeightsPtr: *const c_void,
    pub outPtr: *mut c_void,
    pub inDqSfsPtr: *mut f32,
    pub outDqSfsPtr: *mut f32,
    pub expandedIdxToPermutedIdx: *mut i32,
    pub hiddenDim: i32,
    pub hiddenDimPadded: i32,
    pub numTokens: i32,
    pub numExperts: i32,
    pub topK: i32,
    pub totalNumPaddedTokens: *const i32,
}

impl KernelParams {
    /// setKernelParams.
    fn set(d: &Data) -> Self {
        KernelParams {
            inPtr: d.in_ptr,
            inPtr2: d.in_ptr2,
            expertWeightsPtr: d.expert_weights_ptr,
            outPtr: d.out_ptr,
            inDqSfsPtr: d.in_dq_sfs_ptr,
            outDqSfsPtr: d.out_dq_sfs_ptr,
            expandedIdxToPermutedIdx: d.expanded_idx_to_permuted_idx,
            hiddenDim: d.hidden_dim,
            hiddenDimPadded: d.hidden_dim_padded,
            numTokens: d.num_tokens,
            numExperts: d.num_experts,
            topK: d.top_k,
            totalNumPaddedTokens: d.total_num_padded_tokens,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Kind {
    Finalize,
    VecLoad,
    SmallBatch,
    DeepSeek,
}

/// One template instance: kernel, Type, TypeExpW, TopKUnrollFactor, UseSecondInput, UsePdl.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Inst(Kind, &'static str, &'static str, i32, bool, bool);

static CACHE: LazyLock<Mutex<HashMap<Inst, Option<Kernel>>>> = LazyLock::new(Default::default);

fn kernel(i: Inst) -> Result<Kernel, Error> {
    kernel_by_key(&CACHE, i, || {
        let name = match i.0 {
            Kind::Finalize => "finalizeKernel",
            Kind::VecLoad => "finalizeKernelVecLoad",
            Kind::SmallBatch => "finalizeKernelSmallBatch",
            Kind::DeepSeek => "finalizeDeepSeekKernel",
        };
        format!(
            "moe::dev::finalize::{name}<moe::dev::finalize::KernelParams<{}, {}, {}, {}, {}>>",
            i.1, i.2, i.3, i.4, i.5
        )
    })
}

/// LAUNCH_TOPK_EXPW_WITH(launch, ...) with launch = LAUNCH_FINALIZE_PDL (`single_input == false`) or
/// LAUNCH_FINALIZE_SINGLE_INPUT_PDL: TopKUnrollFactor from topK, then LAUNCH_EXPW's (Type, TypeExpW) pair, then the
/// UseSecondInput and UsePdl instance (LAUNCH_PDL, never cooperative).
fn launch_topk_expw(
    d: &Data,
    kind: Kind,
    single_input: bool,
    grid: [u32; 3],
    block: [u32; 3],
    stream: CUstream,
    site: Site,
) -> Result<(), Error> {
    let unroll = if d.top_k % 4 == 0 {
        4
    } else if d.top_k % 2 == 0 {
        2
    } else {
        1
    };
    use Dtype::*;
    let (ty, expw) = match (d.dtype_elt, d.dtype_exp_w) {
        (Fp16, Fp32) => ("cutlass::half_t", "float"),
        (E4m3, Fp32) => ("cutlass::float_e4m3_t", "float"),
        (Bfloat16, Fp32) => ("cutlass::bfloat16_t", "float"),
        (Fp16, Bfloat16) => ("cutlass::half_t", "cutlass::bfloat16_t"),
        (E4m3, Bfloat16) => ("cutlass::float_e4m3_t", "cutlass::bfloat16_t"),
        (Bfloat16, Bfloat16) => ("cutlass::bfloat16_t", "cutlass::bfloat16_t"),
        _ => {
            fi_warn(site.0, site.1, site.2, "Unsupported pair");
            return Ok(());
        }
    };
    let second = !single_input && !d.in_ptr2.is_null();
    let k = kernel(Inst(kind, ty, expw, unroll, second, d.use_pdl))?;
    let params = KernelParams::set(d);
    launch_params(k, grid, block, 0, stream, d.use_pdl, false, &params, site)
}

/// moe::dev::finalize::run.
pub(crate) fn run(data: &Data, stream: CUstream) -> Result<(), Error> {
    let f = "run";
    if data.use_deep_seek_fp8 {
        if !data.in_ptr2.is_null() {
            return Err(fi_error(
                f,
                SRC,
                1144,
                "DeepSeek FP8 finalize does not support a second input",
            ));
        }
        let num_threads = 128;
        let num_blocks_x = (data.hidden_dim - 1 + num_threads) / num_threads;
        // Capped at rather arbitrary 8192 to avoid gridDim exceeding 65535 specified by CUDA.
        let num_blocks_y = 8192.min(data.num_tokens);
        launch_topk_expw(
            data,
            Kind::DeepSeek,
            true,
            [num_blocks_x as u32, num_blocks_y as u32, 1],
            [num_threads as u32, 1, 1],
            stream,
            (f, SRC, 1152),
        )
    } else {
        let num_threads = 256;
        let num_blocks_x = (data.hidden_dim - 1 + num_threads) / num_threads;
        let num_blocks_y = 8192.min(data.num_tokens);

        let finalize_elems_per_vector = 128 / i64::from(data.dtype_elt.num_bits());
        let vector_width_aligned = i64::from(data.hidden_dim) % finalize_elems_per_vector == 0
            && i64::from(data.hidden_dim_padded) % finalize_elems_per_vector == 0;
        let use_small_batch = num_blocks_x * num_blocks_y < 1184
            && vector_width_aligned
            && data.top_k > SMALL_BATCH_FINALIZE_MAX_LOADS
            && data.top_k <= SMALL_BATCH_FINALIZE_MAX_TOPK_GROUPS * SMALL_BATCH_FINALIZE_MAX_LOADS;
        if use_small_batch {
            let mut k_split = 1;
            while k_split * SMALL_BATCH_FINALIZE_MAX_LOADS < data.top_k {
                k_split *= 2;
            }
            let vecs_per_block = SMALL_BATCH_FINALIZE_THREADS / k_split;
            let num_vecs = (i64::from(data.hidden_dim) / finalize_elems_per_vector) as i32;
            let grid = [
                data.num_tokens as u32,
                ((num_vecs + vecs_per_block - 1) / vecs_per_block) as u32,
                1,
            ];
            let block = [vecs_per_block as u32, k_split as u32, 1];
            launch_topk_expw(data, Kind::SmallBatch, false, grid, block, stream, (f, SRC, 1177))
        } else if num_blocks_x * num_blocks_y < 1184 || !vector_width_aligned {
            launch_topk_expw(
                data,
                Kind::Finalize,
                false,
                [num_blocks_x as u32, num_blocks_y as u32, 1],
                [num_threads as u32, 1, 1],
                stream,
                (f, SRC, 1185),
            )
        } else {
            if data.top_k > MAX_TOP_K {
                // FLASHINFER_CHECK streams the arguments: the "%d" stays literal and topK follows it.
                return Err(fi_error(
                    f,
                    SRC,
                    1188,
                    &format!(
                        "Finalize kernel with vectorized loading is not supported for this TopK value: %d{}",
                        data.top_k
                    ),
                ));
            }
            launch_topk_expw(
                data,
                Kind::VecLoad,
                false,
                [data.num_tokens as u32, 1, 1],
                [FINALIZE_THREADS_PER_BLOCK, 1, 1],
                stream,
                (f, SRC, 1192),
            )
        }
    }
}
