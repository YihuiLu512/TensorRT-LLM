// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from trtllmGen_gemm_export/{KernelParamsDecl,KernelParams}.h, export headers distributed with FlashInfer
// 0.7.4's prebuilt cubins (flashinfer-cubin, https://github.com/flashinfer-ai/flashinfer; Copyright (c)
// 1993-2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0): translated from C++ to Rust and modified.

//! KernelParamsDecl.h (`gemm::gemm::KernelParams`, the cubins' single by-value parameter) and KernelParams.h
//! (`KernelParamsSetup`: the TMA shapes / strides and setKernelParams).
use std::ffi::c_void;

use super::enums::AllReduceAlgo;
use super::enums::MatrixLayout;
use super::options::GemmOptions;
use crate::ffi::CUtensorMap;
use crate::trtllm::gen::{ceil_div, dtype_needs_padding, Dtype, SfLayout};
use crate::trtllm::tma::{build_nd_tma_descriptor, build_sf_tma_descriptor};
use crate::trtllm::Error;

/// gemm::gemm::KernelParams (TLLM_ENABLE_CUDA). 1024 bytes, 128-byte aligned (CUtensorMap members).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KernelParams {
    pub tma_a: CUtensorMap,
    pub tma_b: CUtensorMap,
    pub tma_c: CUtensorMap,
    pub tma_sf_a: CUtensorMap,
    pub tma_sf_b: CUtensorMap,
    pub tma_sparsity_info_a: CUtensorMap,
    pub ptr_c: *mut c_void,
    pub ptr_sf_a: *const c_void,
    pub ptr_sf_b: *const c_void,
    pub ptr_bias: *const c_void,
    pub ptr_per_token_sf_a: *const c_void,
    pub ptr_per_token_sf_b: *const c_void,
    pub ptr_sf_c: *mut c_void,
    pub ptr_scale_c: *const f32,
    pub ptr_scale_act: *const f32,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub rank: i32,
    pub tp_grp_size: i32,
    pub multimem_c: *mut c_void,
    pub ptr_tile_bars: *mut c_void,
    pub multimem_tile_bars: *mut c_void,
    pub ptr_completion_bars: *mut c_void,
    pub multimem_completion_bars: *mut c_void,
    pub ptr_split_k_completion_bars: *mut c_void,
    pub ptr_partial_sums_for_split_k: *mut c_void,
    pub ptr_num_non_exiting_ctas: *mut i32,
}

impl KernelParams {
    /// `KernelParams params;` leaves the members setKernelParams does not assign (tmaC without TMA store, tmaSfA / tmaSfB
    /// of non-block-scaled inputs, tmaSparsityInfoA of dense A, the padding) indeterminate; here they are zero. The
    /// kernels do not read them for those configurations.
    pub fn zeroed() -> Self {
        // SAFETY: all-zero bytes are a valid value of every member (null pointers, zero ints, zero tensor maps).
        unsafe { std::mem::zeroed() }
    }
}

/// KernelParams::MatrixType.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixType {
    MatrixA = 0,
    MatrixB = 1,
}

/// makeTmaShapeStrideAb: (shape, stride, tileShape).
pub fn make_tma_shape_stride_ab(o: &GemmOptions, matrix_type: MatrixType) -> (Vec<u64>, Vec<u64>, Vec<i32>) {
    // For sparse A, the k dimension in the TMA shapes is halved.
    let is_sparse = i32::from(matrix_type == MatrixType::MatrixA && o.sparsity_a.is_sparse());

    let size_m = o.m;
    let size_n = o.n;
    let size_k = o.k >> is_sparse;
    let tile_m = o.tile_m;
    let tile_n = o.tile_n;
    let tile_k = o.tile_k >> is_sparse;
    let valid_m = o.valid_m;
    let valid_n = o.valid_n;
    let valid_k = o.valid_k >> is_sparse;

    let is_a = matrix_type == MatrixType::MatrixA;
    let num_tokens = if is_a { size_m } else { size_n };
    let num_tokens_valid = if is_a { valid_m } else { valid_n };
    let tile_mn = if is_a { tile_m } else { tile_n };
    let hidden_size = size_k;
    let hidden_size_valid = valid_k;
    // static_cast<uint64_t>(int): sign-extending, as `as u64` on i32.
    let mut shape = vec![hidden_size_valid as u64, num_tokens_valid as u64];
    let mut stride = vec![1u64, hidden_size as u64];
    let mut tile_shape = vec![tile_k, tile_mn];
    // When using 2CTA MMA, we only need to load half of the tile in each CTA for B.
    if matrix_type == MatrixType::MatrixB && o.cluster_dim_x >= 2 {
        tile_shape[1] /= 2;
    }

    let layout = if is_a { o.layout_a } else { o.layout_b };
    if layout == MatrixLayout::MajorMn {
        shape.swap(0, 1);
        stride[1] = num_tokens as u64;
        tile_shape.swap(0, 1);
    } else if layout == MatrixLayout::BlockMajorK {
        shape = vec![o.block_k as u64, num_tokens as u64, (size_k / o.block_k) as u64];
        stride = vec![1, o.block_k as u64, num_tokens.wrapping_mul(o.block_k) as u64];

        // If blockK > tileK, then the inner most box size will be based on the tile.
        let tile_block_k = o.block_k.min(tile_k);
        tile_shape = vec![tile_block_k, tile_mn, tile_k / tile_block_k];
        if matrix_type == MatrixType::MatrixB && o.cluster_dim_x >= 2 {
            tile_shape[1] /= 2;
        }
    }

    (shape, stride, tile_shape)
}

/// makeTmaShapeStrideC: (shape, stride).
pub fn make_tma_shape_stride_c(o: &GemmOptions) -> (Vec<u64>, Vec<u64>) {
    let num_tokens = if o.transpose_mma_output { o.n } else { o.m };
    let hidden_size = if o.transpose_mma_output { o.m } else { o.n };
    (vec![hidden_size as u64, num_tokens as u64], vec![1, hidden_size as u64])
}

fn packed_strides(shape: &[u64]) -> Vec<u64> {
    let mut stride = vec![0u64; shape.len()];
    stride[0] = 1;
    for i in 1..shape.len() {
        stride[i] = shape[i - 1].wrapping_mul(stride[i - 1]);
    }
    stride
}

/// makeTmaShapeStrideSfAb: (shape, stride, tileShapes); Err = the std::runtime_error it throws.
pub fn make_tma_shape_stride_sf_ab(
    o: &GemmOptions,
    matrix_type: MatrixType,
    layout: SfLayout,
    num_elts_per_sf: i32,
) -> Result<(Vec<u64>, Vec<u64>, Vec<u32>), Error> {
    let is_a = matrix_type == MatrixType::MatrixA;
    let num_tokens = if is_a { o.m } else { o.n };
    let hidden_size = o.k;
    let num_tokens_per_tile = if is_a { o.tile_m } else { o.tile_n };
    let hidden_size_per_tile = o.mma_tile_k;

    match layout {
        SfLayout::R128c4 => {
            let shape = vec![
                256,
                2,
                ceil_div(hidden_size, num_elts_per_sf * 4) as u64,
                ceil_div(num_tokens, 128) as u64,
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
            let r = o.sf_reshape_factor;
            if r > 0 && (r & (r - 1)) != 0 {
                return Err(Error::new(format!(
                    "mSfReshapeFactor must be positive and a power of 2. Found {r}"
                )));
            }

            // Sanitize number of repeats so it doesn't exceed the dimension.
            let repeats = ceil_div(hidden_size_per_tile, num_elts_per_sf * 4).min(r);

            if ceil_div(hidden_size, num_elts_per_sf * 4) % repeats != 0 {
                return Err(Error::new(format!(
                    "SF hiddenSize K ({}) must be a multiple of repeats ({repeats})",
                    ceil_div(hidden_size, num_elts_per_sf * 4)
                )));
            }

            let shape = vec![
                (repeats * 32) as u64,
                ceil_div(hidden_size, num_elts_per_sf * 4 * repeats) as u64,
                ceil_div(num_tokens, 8) as u64,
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

/// makeTmaShapeStrideSparsityInfoA: (shape, stride, tileShapes).
pub fn make_tma_shape_stride_sparsity_info_a(o: &GemmOptions) -> (Vec<u64>, Vec<u64>, Vec<i32>) {
    let outer_dim = o.m;
    let inner_dim = o.sparsity_a.num_bytes_info(o.k as usize);
    let tile_outer_dim = o.tile_m;
    let tile_inner_dim = o.sparsity_a.num_bytes_info(o.tile_k as usize);
    let shape = vec![inner_dim as u64, outer_dim as u64];
    let stride = packed_strides(&shape);
    (shape, stride, vec![tile_inner_dim as i32, tile_outer_dim])
}

/// setKernelParams. Err = an exception thrown while building it (TMA encode failure, SF layout checks).
#[allow(clippy::too_many_arguments)]
pub fn set_kernel_params(
    o: &GemmOptions,
    ptr_a: *const c_void,
    ptr_sf_a: *const c_void,
    ptr_per_token_sf_a: *const c_void,
    ptr_b: *const c_void,
    ptr_sf_b: *const c_void,
    ptr_per_token_sf_b: *const c_void,
    ptr_sparsity_info_a: *const c_void,
    ptr_bias: *const c_void,
    ptr_c: *mut c_void,
    ptr_sf_c: *mut c_void,
    multimem_c: *mut c_void,
    ptr_scale_c: *mut f32,
    ptr_scale_act: *mut f32,
    ptr_partial_sums_for_split_k: *mut c_void,
    ptr_tile_bars: *mut c_void,
    multimem_tile_bars: *mut c_void,
    ptr_completion_bars: *mut c_void,
    multimem_completion_bars: *mut c_void,
    ptr_split_k_completion_bars: *mut c_void,
    ptr_num_non_exiting_ctas: *mut i32,
    rank: i32,
    tp_grp_size: i32,
) -> Result<KernelParams, Error> {
    let one_shot_ar = o.all_reduce_algo == AllReduceAlgo::OneShot;
    let two_shot_ar = o.all_reduce_algo == AllReduceAlgo::TwoShot;
    let multi_device = tp_grp_size > 1;

    let mut params = KernelParams::zeroed();

    let is_sparse_a = o.sparsity_a.is_sparse();
    let do_pad_a = dtype_needs_padding(o.dtype_a, o.mma_kind, o.mma_k, is_sparse_a);
    let do_pad_b = dtype_needs_padding(o.dtype_b, o.mma_kind, o.mma_k, is_sparse_a);

    let (shape_a, stride_a, tile_shape_a) = make_tma_shape_stride_ab(o, MatrixType::MatrixA);
    params.tma_a = build_nd_tma_descriptor(
        o.dtype_a,
        &shape_a,
        &stride_a,
        &tile_shape_a,
        ptr_a.cast_mut(),
        do_pad_a,
        true,
    )?;

    let (shape_b, stride_b, tile_shape_b) = make_tma_shape_stride_ab(o, MatrixType::MatrixB);
    params.tma_b = build_nd_tma_descriptor(
        o.dtype_b,
        &shape_b,
        &stride_b,
        &tile_shape_b,
        ptr_b.cast_mut(),
        do_pad_b,
        true,
    )?;

    if matches!(o.dtype_a, Dtype::E2m1 | Dtype::MxE2m1 | Dtype::MxE4m3 | Dtype::MxInt4) {
        let dtype_sf_a = match o.dtype_a {
            Dtype::E2m1 => Dtype::E4m3,
            Dtype::MxInt4 => Dtype::Bfloat16,
            _ => Dtype::UE8m0,
        };
        let (shape, stride, tile) =
            make_tma_shape_stride_sf_ab(o, MatrixType::MatrixA, o.sf_layout_a, o.sf_block_size_a)?;
        params.tma_sf_a = build_sf_tma_descriptor(dtype_sf_a, &shape, &stride, &tile, ptr_sf_a.cast_mut())?;
    }

    if matches!(o.dtype_b, Dtype::E2m1 | Dtype::MxE2m1 | Dtype::MxE4m3) {
        let dtype_sf_b = if o.dtype_b == Dtype::E2m1 {
            Dtype::E4m3
        } else {
            Dtype::UE8m0
        };
        let (shape, stride, tile) =
            make_tma_shape_stride_sf_ab(o, MatrixType::MatrixB, o.sf_layout_b, o.sf_block_size_b)?;
        params.tma_sf_b = build_sf_tma_descriptor(dtype_sf_b, &shape, &stride, &tile, ptr_sf_b.cast_mut())?;
    }

    if is_sparse_a {
        let (shape, stride, tile) = make_tma_shape_stride_sparsity_info_a(o);
        params.tma_sparsity_info_a = build_nd_tma_descriptor(
            Dtype::UInt8,
            &shape,
            &stride,
            &tile,
            ptr_sparsity_info_a.cast_mut(),
            false,
            true,
        )?;
    }

    if o.use_tma_store {
        let (shape_c, stride_c) = make_tma_shape_stride_c(o);

        // Swap M and N tiles for the M-major epilogue.
        let output_tile_m = if o.transpose_mma_output {
            o.epilogue_tile_n
        } else {
            o.epilogue_tile_m
        };
        let output_tile_n = if o.transpose_mma_output {
            o.epilogue_tile_m
        } else {
            o.epilogue_tile_n
        };

        let ptr_tma_c = if one_shot_ar && multi_device { multimem_c } else { ptr_c };
        let mut dtype_c = o.dtype_c;
        if two_shot_ar && multi_device {
            dtype_c = o.dtype_acc;
        }

        params.tma_c = build_nd_tma_descriptor(
            dtype_c,
            &shape_c,
            &stride_c,
            &[output_tile_n, output_tile_m],
            ptr_tma_c,
            false,
            true,
        )?;
    }

    params.ptr_sf_a = ptr_sf_a;
    params.ptr_sf_b = ptr_sf_b;
    params.ptr_per_token_sf_a = ptr_per_token_sf_a;
    params.ptr_per_token_sf_b = ptr_per_token_sf_b;
    params.ptr_bias = ptr_bias;
    params.ptr_c = ptr_c;
    params.ptr_scale_c = ptr_scale_c;
    params.ptr_scale_act = ptr_scale_act;
    params.ptr_sf_c = ptr_sf_c;

    params.m = o.m;
    params.n = o.n;
    params.k = o.k;

    params.rank = rank;
    params.tp_grp_size = tp_grp_size;

    params.multimem_c = multimem_c;
    params.ptr_partial_sums_for_split_k = ptr_partial_sums_for_split_k;
    params.ptr_tile_bars = ptr_tile_bars;
    params.multimem_tile_bars = multimem_tile_bars;
    params.ptr_completion_bars = ptr_completion_bars;
    params.multimem_completion_bars = multimem_completion_bars;

    params.ptr_split_k_completion_bars = ptr_split_k_completion_bars;
    params.ptr_num_non_exiting_ctas = ptr_num_non_exiting_ctas;
    Ok(params)
}
