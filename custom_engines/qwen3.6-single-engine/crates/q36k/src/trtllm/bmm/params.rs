// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from trtllmGen_bmm_export/{KernelParamsDecl,KernelParams}.h, export headers distributed with FlashInfer
// 0.7.4's prebuilt cubins (flashinfer-cubin, batched-GEMM pack 8ee50456 batched_gemm-fdba669-16ba8ed,
// https://github.com/flashinfer-ai/flashinfer; Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0):
// translated from C++ to Rust and modified.

//! trtllmGen_bmm_export KernelParamsDecl.h (`KernelParams`) and
//! KernelParams.h (`KernelParamsSetup::setKernelParams` and its TMA shape helpers).
//!
//! Upstream default-initializes `KernelParams params;`: members without a default member initializer stay
//! indeterminate unless set. Here the struct starts as zero bytes; the members upstream may leave indeterminate are:
//! tmaA / tmaB / tmaC / tmaSfA / tmaSfB / tmaSparsityInfoA when their descriptor is not built, totalNumPaddedTokens
//! and totalNumOutputPaddedTokens on the dynamic-batch path, the ctaIdxXyToBatchIdx / ctaIdxXyToMnLimit entries not
//! written by the static-batch loop (all of them on the other paths), and the padding bytes.
#![allow(non_snake_case)]

use std::ffi::c_void;

use super::options::{BatchMode, BatchedGemmOptions, MatrixLayout, RouteImpl};
use crate::ffi::CUtensorMap;
use crate::trtllm::gen::{dtype_needs_padding, Dtype, SfLayout, TMA_DIM_MAX, XLARGE_N};
use crate::trtllm::tma::{build_nd_tma_descriptor, build_sf_tma_descriptor};
use crate::trtllm::Error;

/// KernelParams::MaxNumCtas.
pub const MAX_NUM_CTAS: usize = 2048;

/// batchedGemm::KernelParams (KernelParamsDecl.h); field names are the upstream ones.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KernelParams {
    pub tmaA: [CUtensorMap; 1],
    pub tmaB: [CUtensorMap; 1],
    pub tmaC: [CUtensorMap; 1],
    pub tmaSfA: [CUtensorMap; 1],
    pub tmaSfB: [CUtensorMap; 1],
    pub tmaSparsityInfoA: CUtensorMap,
    pub ptrA: *const c_void,
    pub strideInBytesA: u64,
    pub ptrB: *const c_void,
    pub strideInBytesB: u64,
    pub ptrC: *mut c_void,
    pub permutedIdxToExpandedIdx: *const i32,
    pub expertWeightsPtr: *const c_void,
    pub ptrScaleC: *const f32,
    pub ptrScaleAct: *const f32,
    pub ptrScaleGate: *const f32,
    pub ptrClampLimit: *const f32,
    pub ptrGatedActAlpha: *const f32,
    pub ptrGatedActBeta: *const f32,
    pub k: i32,
    pub nm: i32,
    pub tileStridePerBatch: i32,
    pub ptrDqSfsC: *mut f32,
    pub ptrSfA: *const c_void,
    pub ptrSfB: *const c_void,
    pub ptrPerTokenSfA: *const c_void,
    pub ptrPerTokenSfB: *const c_void,
    pub ptrBias: *const c_void,
    pub ptrPermutedIdxToBiasRowIdx: *const i32,
    pub ptrSfC: *mut c_void,
    pub ptrRouteMap: *const i32,
    pub numTokens: i32,
    pub numBatches: i32,
    pub ptrNumNonExitingCtas: *const i32,
    pub ptrTotalNumPaddedTokens: *const i32,
    pub ptrCtaIdxXyToBatchIdx: *const i32,
    pub ptrCtaIdxXyToMnLimit: *const i32,
    pub totalNumPaddedTokens: i32,
    pub totalNumOutputPaddedTokens: i32,
    pub ctaIdxXyToBatchIdx: [i32; MAX_NUM_CTAS],
    pub ctaIdxXyToMnLimit: [i32; MAX_NUM_CTAS],
    pub ctasInTokenDimPerBatch: i32,
    pub batchStrideInCtas: i32,
    pub rank: i32,
    pub tpGrpSize: i32,
    pub ptrMulticastCompletionBarUc: *mut u32,
    pub ptrMulticastCompletionBarMc: *mut u32,
    pub ptrPartialRowMax: *mut f32,
    pub ptrRowMaxCompletionBars: *mut u32,
    pub ptrDynamicTileCounter: *mut u32,
}

const _: () = assert!(std::mem::size_of::<KernelParams>() <= 32 * 1024);

impl KernelParams {
    /// All bytes zero (every pointer null, every number 0), on the heap (~17 KB).
    pub fn zeroed() -> Box<KernelParams> {
        let layout = std::alloc::Layout::new::<KernelParams>();
        // SAFETY: KernelParams is plain data (integers, raw pointers, byte arrays): all-zero is a valid value.
        unsafe {
            let p = std::alloc::alloc_zeroed(layout) as *mut KernelParams;
            if p.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(p)
        }
    }

    /// The raw bytes (what the kernel receives as its single parameter).
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: plain data; padding bytes are zero from `zeroed` and never written.
        unsafe { std::slice::from_raw_parts(self as *const Self as *const u8, std::mem::size_of::<Self>()) }
    }
}

/// KernelParamsSetup::MatrixType.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MatrixType {
    MatrixA,
    MatrixB,
    MatrixC,
}

fn use_tma_oob_opt_a(o: &BatchedGemmOptions) -> bool {
    o.batch_mode == BatchMode::BatchM && o.route_impl == RouteImpl::NoRoute && o.use_tma_oob_opt
}

fn use_tma_oob_opt_b(o: &BatchedGemmOptions) -> bool {
    o.batch_mode == BatchMode::BatchN && o.route_impl == RouteImpl::NoRoute && o.use_tma_oob_opt
}

fn use_tma_oob_opt_c(o: &BatchedGemmOptions) -> bool {
    o.use_tma_store && !o.use_c_multi_cast && o.use_tma_oob_opt
}

/// batchedGemm::ceilDiv (int).
#[inline]
fn ceil_div(m: i32, n: i32) -> i32 {
    (m + n - 1) / n
}

/// static_cast<uint64_t>(int).
#[inline]
fn u(x: i32) -> u64 {
    x as i64 as u64
}

/// makeTmaShapeStrideAbc.
#[allow(clippy::too_many_arguments)]
pub fn make_tma_shape_stride_abc(
    options: &BatchedGemmOptions,
    size_m: i32,
    size_n: i32,
    size_k: i32,
    tile_m: i32,
    tile_n: i32,
    tile_k: i32,
    matrix_type: MatrixType,
    valid_m: i32,
    valid_n: i32,
    valid_k: i32,
) -> (Vec<u64>, Vec<u64>, Vec<i32>) {
    let valid_m = if valid_m < 0 { size_m } else { valid_m };
    let valid_n = if valid_n < 0 { size_n } else { valid_n };
    let valid_k = if valid_k < 0 { size_k } else { valid_k };

    let is_weights = (matrix_type == MatrixType::MatrixA && options.transpose_mma_output)
        || (matrix_type == MatrixType::MatrixB && !options.transpose_mma_output);
    let use_tma_oob_opt = match matrix_type {
        MatrixType::MatrixA => use_tma_oob_opt_a(options),
        MatrixType::MatrixB => use_tma_oob_opt_b(options),
        MatrixType::MatrixC => use_tma_oob_opt_c(options),
    };

    let a_or_c = matrix_type == MatrixType::MatrixA || matrix_type == MatrixType::MatrixC;
    let is_c = matrix_type == MatrixType::MatrixC;
    let mut num_tokens = if a_or_c { size_m } else { size_n };
    let mut num_tokens_valid = if a_or_c { valid_m } else { valid_n };
    let mut cta_tile_num_tokens = if a_or_c { tile_m } else { tile_n };
    let mut tile_num_tokens = if is_c {
        options.epilogue_tile_m
    } else {
        cta_tile_num_tokens
    };
    let mut hidden_size = if is_c { size_n } else { size_k };
    let mut hidden_size_valid = if is_c { valid_n } else { valid_k };
    let mut cta_tile_hidden_size = if is_c { tile_n } else { tile_k };
    let mut tile_hidden_size = if is_c {
        options.epilogue_tile_n
    } else {
        cta_tile_hidden_size
    };

    if is_c && options.transpose_mma_output {
        std::mem::swap(&mut num_tokens, &mut hidden_size);
        std::mem::swap(&mut num_tokens_valid, &mut hidden_size_valid);
        std::mem::swap(&mut cta_tile_num_tokens, &mut cta_tile_hidden_size);
        std::mem::swap(&mut tile_num_tokens, &mut tile_hidden_size);
    }

    if options.fused_act && is_c {
        hidden_size /= 2;
        hidden_size_valid /= 2;
        tile_hidden_size /= 2;
        cta_tile_hidden_size /= 2;
    }
    let _ = cta_tile_hidden_size;

    let mut shape = vec![u(hidden_size_valid), u(num_tokens_valid)];
    if use_tma_oob_opt {
        shape = vec![u(hidden_size_valid), u(cta_tile_num_tokens), TMA_DIM_MAX, TMA_DIM_MAX];
    } else if is_weights {
        shape = vec![u(hidden_size_valid), u(num_tokens_valid), u(options.num_batches)];
    }

    let mut stride = vec![1u64, u(hidden_size)];
    if use_tma_oob_opt {
        stride = vec![1, u(hidden_size), XLARGE_N.wrapping_sub(u(hidden_size)), u(hidden_size)];
    } else if is_weights {
        stride = vec![1, u(hidden_size), u(hidden_size).wrapping_mul(u(num_tokens))];
    }

    let mut tile_shape = vec![tile_hidden_size, tile_num_tokens];

    if matrix_type != MatrixType::MatrixC {
        if matrix_type == MatrixType::MatrixB && tile_shape[1] > 1 && options.cluster_dim_x >= 2 {
            tile_shape[1] /= 2;
        }
        let layout = if matrix_type == MatrixType::MatrixA {
            options.layout_a
        } else {
            options.layout_b
        };
        if layout == MatrixLayout::MajorMn {
            shape.swap(0, 1);
            stride[1] = u(num_tokens);
            tile_shape.swap(0, 1);
        } else if layout == MatrixLayout::BlockMajorK {
            shape = vec![
                u(options.block_k),
                u(num_tokens),
                u(size_k / options.block_k),
                u(options.num_batches),
            ];
            stride = vec![
                1,
                u(options.block_k),
                u(num_tokens.wrapping_mul(options.block_k)),
                u(hidden_size.wrapping_mul(num_tokens)),
            ];
            let tile_block_k = options.block_k.min(tile_hidden_size);
            tile_shape = vec![tile_block_k, tile_num_tokens, tile_hidden_size / tile_block_k];
            if matrix_type == MatrixType::MatrixB && options.cluster_dim_x >= 2 {
                tile_shape[1] /= 2;
            }
        }
    }
    (shape, stride, tile_shape)
}

fn packed_strides(shape: &[u64]) -> Vec<u64> {
    let mut stride = vec![0u64; shape.len()];
    stride[0] = 1;
    for i in 1..shape.len() {
        stride[i] = shape[i - 1].wrapping_mul(stride[i - 1]);
    }
    stride
}

/// (shape, stride, tile shapes) of a scaling-factor TMA descriptor.
pub type SfShapes = (Vec<u64>, Vec<u64>, Vec<u32>);

/// makeTmaShapeStrideSfAb (std::runtime_error -> Err).
#[allow(clippy::too_many_arguments)]
pub fn make_tma_shape_stride_sf_ab(
    m: i32,
    n: i32,
    k: i32,
    matrix_type: MatrixType,
    tile_m: i32,
    tile_n: i32,
    tile_k: i32,
    layout: SfLayout,
    sf_reshape_factor: i32,
    num_elts_per_sf: i32,
) -> Result<SfShapes, Error> {
    let num_tokens = if matrix_type == MatrixType::MatrixA { m } else { n };
    let hidden_size = k;
    let num_tokens_per_tile = if matrix_type == MatrixType::MatrixA {
        tile_m
    } else {
        tile_n
    };
    let hidden_size_per_tile = tile_k;

    match layout {
        SfLayout::R128c4 => {
            let shape = vec![
                256,
                2,
                u(ceil_div(hidden_size, num_elts_per_sf * 4)),
                u(ceil_div(num_tokens, 128)),
            ];
            let stride = packed_strides(&shape);
            let tile_shapes = vec![
                256,
                2,
                ceil_div(hidden_size_per_tile, num_elts_per_sf * 4) as u32,
                ceil_div(num_tokens_per_tile, 128) as u32,
            ];
            Ok((shape, stride, tile_shapes))
        }
        SfLayout::R8c4 => {
            let r = sf_reshape_factor;
            if r > 0 && (r & (r - 1)) != 0 {
                return Err(Error::new(format!(
                    "mSfReshapeFactor must be positive and a power of 2. Found {r}"
                )));
            }
            let repeats = ceil_div(hidden_size_per_tile, num_elts_per_sf * 4).min(r);
            if ceil_div(hidden_size, num_elts_per_sf * 4) % repeats != 0 {
                return Err(Error::new(format!(
                    "SF hiddenSize K ({}) must be a multiple of repeats ({})",
                    ceil_div(hidden_size, num_elts_per_sf * 4),
                    repeats
                )));
            }
            let shape = vec![
                u(repeats * 32),
                u(ceil_div(hidden_size, num_elts_per_sf * 4 * repeats)),
                u(ceil_div(num_tokens, 8)),
            ];
            let stride = packed_strides(&shape);
            let tile_shapes = vec![
                (repeats * 32) as u32,
                ceil_div(hidden_size_per_tile, num_elts_per_sf * 4 * repeats) as u32,
                ceil_div(num_tokens_per_tile, 8) as u32,
            ];
            Ok((shape, stride, tile_shapes))
        }
        _ => Err(Error::new("Unsupported SF layout".into())),
    }
}

/// makeTmaShapeStrideSparsityInfoA.
pub fn make_tma_shape_stride_sparsity_info_a(options: &BatchedGemmOptions) -> (Vec<u64>, Vec<u64>, Vec<i32>) {
    let outer_dim = options.m;
    let inner_dim = options.sparsity_a.num_bytes_info(options.k as i64 as usize);
    let tile_outer_dim = options.tile_m;
    let tile_inner_dim = options.sparsity_a.num_bytes_info(options.tile_k as i64 as usize);
    let shape = vec![inner_dim as u64, u(outer_dim), u(options.num_batches)];
    let stride = packed_strides(&shape);
    let tile_shapes = vec![tile_inner_dim as i32, tile_outer_dim];
    (shape, stride, tile_shapes)
}

/// The pointer / scalar arguments of setKernelParams after `options` and `batchM`, in upstream order.
#[derive(Clone, Copy)]
pub struct SetupArgs {
    pub ptr_a: *const c_void,
    pub ptr_b: *const c_void,
    pub ptr_c: *mut c_void,
    pub d_sf_a: *const c_void,
    pub d_sf_b: *const c_void,
    pub ptr_per_token_sf_a: *const c_void,
    pub ptr_per_token_sf_b: *const c_void,
    pub ptr_sparsity_info_a: *const c_void,
    pub ptr_bias: *const c_void,
    pub ptr_permuted_idx_to_bias_row_idx: *const i32,
    pub d_sf_c: *mut c_void,
    pub ptr_scale_c: *const f32,
    pub ptr_scale_act: *const f32,
    pub ptr_scale_gate: *const f32,
    pub ptr_clamp_limit: *const f32,
    pub ptr_gated_act_alpha: *const f32,
    pub ptr_gated_act_beta: *const f32,
    pub route_map: *const i32,
    pub row_max: *mut f32,
    pub row_max_bars: *mut u32,
    pub rank: i32,
    pub world_size: i32,
    pub ptr_multicast_completion_bar_uc: *mut u32,
    pub ptr_multicast_completion_bar_mc: *mut u32,
    pub permuted_idx_to_expanded_idx: *const i32,
    pub expert_weights_ptr: *const c_void,
    pub ptr_num_non_exiting_ctas: *const i32,
    pub ptr_total_num_padded_tokens: *const i32,
    pub ptr_cta_idx_xy_to_batch_idx: *const i32,
    pub ptr_cta_idx_xy_to_mn_limit: *const i32,
    pub max_num_ctas: i32,
    pub ptr_dynamic_tile_counter: *mut u32,
}

/// KernelParamsSetup::setKernelParams (std::runtime_error and descriptor encode failures -> Err).
pub fn set_kernel_params(
    options: &BatchedGemmOptions,
    batch_m: bool,
    a: &SetupArgs,
) -> Result<Box<KernelParams>, Error> {
    let mut params = KernelParams::zeroed();

    params.ptrRouteMap = a.route_map;
    params.numTokens = options.num_tokens;

    params.ptrScaleC = a.ptr_scale_c;
    params.ptrScaleAct = a.ptr_scale_act;
    params.ptrScaleGate = a.ptr_scale_gate;
    params.ptrClampLimit = a.ptr_clamp_limit;
    params.ptrGatedActAlpha = a.ptr_gated_act_alpha;
    params.ptrGatedActBeta = a.ptr_gated_act_beta;
    params.ptrPermutedIdxToBiasRowIdx = a.ptr_permuted_idx_to_bias_row_idx;

    let mut cga_offset: i32 = 0;
    let is_sparse_a = i32::from(options.sparsity_a.is_sparse());

    if options.is_static_batch && !options.is_uniform_num_tokens_per_batch {
        params.totalNumPaddedTokens = 0;
        for b in 0..options.num_batches {
            let m = if batch_m {
                options.batched_m[b as usize]
            } else {
                options.m
            };
            let n = if batch_m {
                options.n
            } else {
                options.batched_n[b as usize]
            };
            if m == 0 || n == 0 {
                continue;
            }
            let cluster_dim_in_batch_dim = if batch_m {
                options.cluster_dim_x
            } else {
                options.cluster_dim_y
            };
            let cta_tile = if batch_m { options.tile_m } else { options.tile_n };
            let cga_tile = cta_tile * cluster_dim_in_batch_dim;
            let num_cgas = if batch_m {
                (m + cga_tile - 1) / cga_tile
            } else {
                (n + cga_tile - 1) / cga_tile
            };
            let mn = if batch_m { m } else { n };
            let tokens_per_tile = mn;
            if cga_offset + num_cgas > MAX_NUM_CTAS as i32 {
                return Err(Error::new("Too many routing entries".into()));
            }
            for cga in 0..num_cgas {
                params.ctaIdxXyToBatchIdx[(cga_offset + cga) as usize] = b;
                params.ctaIdxXyToMnLimit[(cga_offset + cga) as usize] =
                    ((cga_offset + cga + 1) * cga_tile).min(cga_offset * cga_tile + tokens_per_tile);
            }
            cga_offset += num_cgas;
            params.totalNumPaddedTokens += num_cgas * cga_tile;
        }
        params.totalNumOutputPaddedTokens = params.totalNumPaddedTokens;
    } else if options.is_static_batch && options.is_uniform_num_tokens_per_batch {
        let num_tokens = if batch_m {
            options.batched_m[0]
        } else {
            options.batched_n[0]
        };
        let tile_tokens_dim = if batch_m {
            options.tile_m * options.cluster_dim_x
        } else {
            options.tile_n * options.cluster_dim_y
        };
        params.batchStrideInCtas = (options.batch_stride_in_tokens + tile_tokens_dim - 1) / tile_tokens_dim;
        params.ctasInTokenDimPerBatch = (num_tokens + tile_tokens_dim - 1) / tile_tokens_dim;
        params.totalNumOutputPaddedTokens = params.ctasInTokenDimPerBatch * tile_tokens_dim * options.num_batches;
        if params.batchStrideInCtas == 0 {
            params.totalNumPaddedTokens = params.ctasInTokenDimPerBatch * tile_tokens_dim;
        } else {
            params.totalNumPaddedTokens = params.ctasInTokenDimPerBatch * tile_tokens_dim * options.num_batches;
        }
        cga_offset = a.max_num_ctas;
    } else {
        params.ptrTotalNumPaddedTokens = a.ptr_total_num_padded_tokens;
        params.ptrCtaIdxXyToBatchIdx = a.ptr_cta_idx_xy_to_batch_idx;
        params.ptrCtaIdxXyToMnLimit = a.ptr_cta_idx_xy_to_mn_limit;
        cga_offset = a.max_num_ctas;
    }

    if options.use_deep_seek_fp8 && options.dtype_c == Dtype::E4m3 {
        params.ptrDqSfsC = a.d_sf_c as *mut f32;
    }

    params.ptrA = a.ptr_a;
    params.ptrB = a.ptr_b;
    params.strideInBytesA = u(options.k * options.dtype_a.num_bits() / 8);
    params.strideInBytesB = u(options.k * options.dtype_b.num_bits() / 8);

    params.ptrSfA = a.d_sf_a;
    params.ptrSfB = a.d_sf_b;
    params.ptrSfC = a.d_sf_c;

    let do_pad_a = dtype_needs_padding(options.dtype_a, options.mma_kind, options.mma_k, is_sparse_a != 0);
    let do_pad_b = dtype_needs_padding(options.dtype_b, options.mma_kind, options.mma_k, is_sparse_a != 0);

    let cluster_dim_in_batch_dim = if batch_m {
        options.cluster_dim_x
    } else {
        options.cluster_dim_y
    };
    let padded_tokens_in_batch_dim =
        cga_offset * (if batch_m { options.tile_m } else { options.tile_n }) * cluster_dim_in_batch_dim;
    let route_sfs = || {
        options
            .route_sfs_impl
            .ok_or_else(|| Error::new("bad optional access".into()))
    };

    if !batch_m {
        if 0 != options.m % options.tile_m {
            return Err(Error::new("0 == mM %% tileM".into()));
        }
        params.tileStridePerBatch = options.m / options.tile_m;
        params.nm = options.m;
        let (shape_a, stride_a, tile_shape_a) = make_tma_shape_stride_abc(
            options,
            options.m,
            options.n,
            options.k >> is_sparse_a,
            options.tile_m,
            options.tile_n,
            options.tile_k >> is_sparse_a,
            MatrixType::MatrixA,
            options.valid_m,
            options.valid_n,
            options.valid_k >> is_sparse_a,
        );
        params.tmaA[0] = build_nd_tma_descriptor(
            options.dtype_a,
            &shape_a,
            &stride_a,
            &tile_shape_a,
            a.ptr_a as *mut c_void,
            do_pad_a,
            true,
        )?;

        let input_num_tokens = padded_tokens_in_batch_dim;
        if options.route_impl != RouteImpl::Ldgsts {
            let use_route_act = options.route_impl == RouteImpl::Tma;
            let (shape_b, stride_b, tile_shape_b) = make_tma_shape_stride_abc(
                options,
                options.m,
                if use_route_act {
                    options.num_tokens
                } else {
                    input_num_tokens
                },
                options.k,
                options.tile_m,
                if use_route_act { 1 } else { options.tile_n },
                options.tile_k,
                MatrixType::MatrixB,
                options.valid_m,
                if use_route_act {
                    options.num_tokens
                } else {
                    input_num_tokens
                },
                options.valid_k,
            );
            params.tmaB[0] = build_nd_tma_descriptor(
                options.dtype_b,
                &shape_b,
                &stride_b,
                &tile_shape_b,
                a.ptr_b as *mut c_void,
                do_pad_b,
                true,
            )?;
        }

        if matches!(
            options.dtype_a,
            Dtype::E2m1 | Dtype::MxE4m3 | Dtype::MxE2m1 | Dtype::MxInt4
        ) {
            let d_type_sf_a = if options.dtype_a == Dtype::E2m1 {
                Dtype::E4m3
            } else if options.dtype_a == Dtype::MxInt4 {
                Dtype::Bfloat16
            } else {
                Dtype::UE8m0
            };
            let num_elts_per_sf_a = options.sf_block_size_a;
            let (shape, stride, tiles) = make_tma_shape_stride_sf_ab(
                options.m * options.num_batches,
                options.n,
                options.k,
                MatrixType::MatrixA,
                options.tile_m,
                options.tile_n,
                options.tile_k,
                options.sf_layout_a,
                options.sf_reshape_factor,
                num_elts_per_sf_a,
            )?;
            params.tmaSfA[0] = build_sf_tma_descriptor(d_type_sf_a, &shape, &stride, &tiles, a.d_sf_a as *mut c_void)?;
        }

        if is_sparse_a != 0 {
            let (shape, stride, tiles) = make_tma_shape_stride_sparsity_info_a(options);
            params.tmaSparsityInfoA = build_nd_tma_descriptor(
                Dtype::UInt8,
                &shape,
                &stride,
                &tiles,
                a.ptr_sparsity_info_a as *mut c_void,
                false,
                true,
            )?;
        }

        if matches!(options.dtype_b, Dtype::E2m1 | Dtype::MxE4m3 | Dtype::MxE2m1) {
            let d_type_sf = if options.dtype_b == Dtype::E2m1 {
                Dtype::E4m3
            } else {
                Dtype::UE8m0
            };
            let num_elts_per_sf_b = options.sf_block_size_b;
            let sfs = route_sfs()?;
            if sfs == RouteImpl::Tma {
                let mut num_sfs_in_k = options.k / num_elts_per_sf_b;
                num_sfs_in_k = ceil_div(num_sfs_in_k, 16) * 16;
                let mut num_sfs_in_valid_k = options.valid_k / num_elts_per_sf_b;
                num_sfs_in_valid_k = ceil_div(num_sfs_in_valid_k, 16) * 16;
                let (shape, stride, tiles) = make_tma_shape_stride_abc(
                    options,
                    options.m,
                    options.num_tokens,
                    num_sfs_in_k,
                    options.tile_m,
                    1,
                    options.tile_k / num_elts_per_sf_b,
                    MatrixType::MatrixB,
                    options.valid_m,
                    options.num_tokens,
                    num_sfs_in_valid_k,
                );
                params.tmaSfB[0] =
                    build_nd_tma_descriptor(d_type_sf, &shape, &stride, &tiles, a.d_sf_b as *mut c_void, false, true)?;
            } else if sfs == RouteImpl::NoRoute {
                let input_num_tokens_sf_b = padded_tokens_in_batch_dim;
                let (shape, stride, tiles) = make_tma_shape_stride_sf_ab(
                    options.m,
                    input_num_tokens_sf_b,
                    options.k,
                    MatrixType::MatrixB,
                    options.tile_m,
                    options.tile_n,
                    options.tile_k,
                    options.sf_layout_b,
                    options.sf_reshape_factor,
                    num_elts_per_sf_b,
                )?;
                params.tmaSfB[0] =
                    build_sf_tma_descriptor(d_type_sf, &shape, &stride, &tiles, a.d_sf_b as *mut c_void)?;
            }
        }

        if options.use_tma_store && !options.use_c_multi_cast {
            let (shape, stride, tiles) = make_tma_shape_stride_abc(
                options,
                options.m,
                padded_tokens_in_batch_dim,
                options.k,
                options.tile_m,
                options.tile_n,
                options.tile_k,
                MatrixType::MatrixC,
                -1,
                -1,
                -1,
            );
            params.tmaC[0] = build_nd_tma_descriptor(options.dtype_c, &shape, &stride, &tiles, a.ptr_c, false, true)?;
        } else {
            params.ptrC = a.ptr_c;
        }
    } else {
        if 0 != options.n % options.tile_n {
            return Err(Error::new("0 == mN %% tileN".into()));
        }
        params.tileStridePerBatch = options.n / options.tile_n;
        params.nm = options.n;
        let (shape_b, stride_b, tile_shape_b) = make_tma_shape_stride_abc(
            options,
            options.m,
            options.n,
            options.k,
            options.tile_m,
            options.tile_n,
            options.tile_k,
            MatrixType::MatrixB,
            options.valid_m,
            options.valid_n,
            options.valid_k,
        );
        params.tmaB[0] = build_nd_tma_descriptor(
            options.dtype_b,
            &shape_b,
            &stride_b,
            &tile_shape_b,
            a.ptr_b as *mut c_void,
            do_pad_b,
            true,
        )?;

        if options.route_impl != RouteImpl::Ldgsts {
            let input_num_tokens = padded_tokens_in_batch_dim;
            let use_route_act = options.route_impl == RouteImpl::Tma;
            let (shape_a, stride_a, tile_shape_a) = make_tma_shape_stride_abc(
                options,
                if use_route_act {
                    options.num_tokens
                } else {
                    input_num_tokens
                },
                options.n,
                options.k,
                if use_route_act { 1 } else { options.tile_m },
                options.tile_n,
                options.tile_k,
                MatrixType::MatrixA,
                if use_route_act {
                    options.num_tokens
                } else {
                    input_num_tokens
                },
                options.valid_n,
                options.valid_k,
            );
            params.tmaA[0] = build_nd_tma_descriptor(
                options.dtype_a,
                &shape_a,
                &stride_a,
                &tile_shape_a,
                a.ptr_a as *mut c_void,
                do_pad_a,
                true,
            )?;
        }

        if matches!(options.dtype_a, Dtype::E2m1 | Dtype::MxE4m3 | Dtype::MxE2m1) {
            let d_type_sf = if options.dtype_a == Dtype::E2m1 {
                Dtype::E4m3
            } else {
                Dtype::UE8m0
            };
            let num_elts_per_sf_a = options.sf_block_size_a;
            let sfs = route_sfs()?;
            if sfs == RouteImpl::Tma {
                let mut num_sfs_in_k = options.k / num_elts_per_sf_a;
                num_sfs_in_k = ceil_div(num_sfs_in_k, 16) * 16;
                let mut num_sfs_in_valid_k = options.valid_k / num_elts_per_sf_a;
                num_sfs_in_valid_k = ceil_div(num_sfs_in_valid_k, 16) * 16;
                let (shape, stride, tiles) = make_tma_shape_stride_abc(
                    options,
                    options.num_tokens,
                    options.n,
                    num_sfs_in_k,
                    1,
                    options.tile_n,
                    options.tile_k / num_elts_per_sf_a,
                    MatrixType::MatrixA,
                    options.num_tokens,
                    options.valid_n,
                    num_sfs_in_valid_k,
                );
                params.tmaSfA[0] =
                    build_nd_tma_descriptor(d_type_sf, &shape, &stride, &tiles, a.d_sf_a as *mut c_void, false, true)?;
            } else if sfs == RouteImpl::NoRoute {
                let input_num_tokens_sf_a = padded_tokens_in_batch_dim;
                let (shape, stride, tiles) = make_tma_shape_stride_sf_ab(
                    input_num_tokens_sf_a,
                    options.n,
                    options.k,
                    MatrixType::MatrixA,
                    options.tile_m,
                    options.tile_n,
                    options.mma_tile_k,
                    options.sf_layout_a,
                    options.sf_reshape_factor,
                    num_elts_per_sf_a,
                )?;
                params.tmaSfA[0] =
                    build_sf_tma_descriptor(d_type_sf, &shape, &stride, &tiles, a.d_sf_a as *mut c_void)?;
            }
        }

        if matches!(options.dtype_b, Dtype::E2m1 | Dtype::MxE4m3 | Dtype::MxE2m1) {
            let d_type_sf = if options.dtype_b == Dtype::E2m1 {
                Dtype::E4m3
            } else {
                Dtype::UE8m0
            };
            let num_elts_per_sf_b = options.sf_block_size_b;
            let (shape, stride, tiles) = make_tma_shape_stride_sf_ab(
                options.m,
                options.n * options.num_batches,
                options.k,
                MatrixType::MatrixB,
                options.tile_m,
                options.tile_n,
                options.mma_tile_k,
                options.sf_layout_b,
                options.sf_reshape_factor,
                num_elts_per_sf_b,
            )?;
            params.tmaSfB[0] = build_sf_tma_descriptor(d_type_sf, &shape, &stride, &tiles, a.d_sf_b as *mut c_void)?;
        }

        if options.use_tma_store && !options.use_c_multi_cast {
            let (shape, stride, tiles) = make_tma_shape_stride_abc(
                options,
                padded_tokens_in_batch_dim,
                options.n,
                options.k,
                options.tile_m,
                options.tile_n,
                options.tile_k,
                MatrixType::MatrixC,
                -1,
                -1,
                -1,
            );
            params.tmaC[0] = build_nd_tma_descriptor(options.dtype_c, &shape, &stride, &tiles, a.ptr_c, false, true)?;
        } else {
            params.ptrC = a.ptr_c;
        }
    }

    params.k = options.k;
    params.numBatches = options.num_batches;

    params.rank = a.rank;
    params.tpGrpSize = a.world_size;

    params.ptrMulticastCompletionBarUc = a.ptr_multicast_completion_bar_uc;
    params.ptrMulticastCompletionBarMc = a.ptr_multicast_completion_bar_mc;

    params.ptrPartialRowMax = a.row_max;
    params.ptrRowMaxCompletionBars = a.row_max_bars;

    params.ptrNumNonExitingCtas = a.ptr_num_non_exiting_ctas;

    params.ptrPerTokenSfA = a.ptr_per_token_sf_a;
    params.ptrPerTokenSfB = a.ptr_per_token_sf_b;
    params.ptrBias = a.ptr_bias;

    params.permutedIdxToExpandedIdx = a.permuted_idx_to_expanded_idx;
    params.expertWeightsPtr = a.expert_weights_ptr;
    params.ptrDynamicTileCounter = a.ptr_dynamic_tile_counter;

    Ok(params)
}
