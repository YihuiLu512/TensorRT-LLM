// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from TmaDescriptor.h of the trtllm-gen GEMM / batched-GEMM export headers distributed with FlashInfer
// 0.7.4's prebuilt cubins (flashinfer-cubin 0.7.4 packs 7b1fc253 gemm-b738138-25754e6 and 8ee50456
// batched_gemm-fdba669-16ba8ed, https://github.com/flashinfer-ai/flashinfer; Copyright (c) 1993-2026 NVIDIA
// CORPORATION & AFFILIATES, Apache-2.0): translated from C++ to Rust and modified.

//! TmaDescriptor.h (`buildNdTmaDescriptor`, `buildSfTmaDescriptor`) of the trtllm-gen GEMM / batched-GEMM exports
//! (the two copies are identical up to formatting). Upstream asserts (compiled out with NDEBUG) are not checked; an
//! unexpected dtype or fastest-dimension size falls through to cuTensorMapEncodeTiled. A failed encode returns the
//! upstream error text.
use std::ffi::{c_int, c_void, CStr};

use super::gen::Dtype;
use super::Error;
use crate::ffi::*;

fn error_string(r: CUresult) -> String {
    let mut s: *const std::ffi::c_char = std::ptr::null();
    unsafe { cuGetErrorString(r, &mut s) };
    if s.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    }
}

fn join<T: std::fmt::Display>(v: impl IntoIterator<Item = T>, lead: bool) -> String {
    let mut out = String::new();
    for x in v {
        if lead {
            out += &format!(" {x}");
        } else {
            out += &format!("{x} ");
        }
    }
    out
}

/// buildNdTmaDescriptor(dtype, shapes, strides, tileShapes, gmemAddr, doPad, doSwizzle).
///
/// `gmem` is only encoded, not dereferenced.
// `gmem` is only encoded into the descriptor (cuTensorMapEncodeTiled), never dereferenced.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn build_nd_tma_descriptor(
    dtype: Dtype,
    shapes: &[u64],
    strides: &[u64],
    tile_shapes: &[i32],
    gmem: *mut c_void,
    do_pad: bool,
    do_swizzle: bool,
) -> Result<CUtensorMap, Error> {
    let mut pad_multiplier = 1i32;
    let mut desc = CUtensorMap::default();
    let mut fmt = CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
    match dtype {
        Dtype::E4m3 | Dtype::MxE4m3 | Dtype::UE8m0 | Dtype::UInt8 => fmt = CU_TENSOR_MAP_DATA_TYPE_UINT8,
        Dtype::Fp16 => fmt = CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
        Dtype::Bfloat16 => fmt = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        Dtype::E2m1 => fmt = CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B,
        Dtype::MxE2m1 | Dtype::MxInt4 => {
            if do_pad {
                pad_multiplier = 2;
                fmt = CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B;
            } else {
                fmt = CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B;
            }
        }
        Dtype::Fp32 => fmt = CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        _ => eprintln!("buildNdTmaDescriptor: unexpected dtype {}", dtype.to_str()),
    }

    let mut swizzle = CU_TENSOR_MAP_SWIZZLE_NONE;
    let fastest_bytes = (tile_shapes[0] * dtype.num_bits() * pad_multiplier) / 8;
    if do_swizzle {
        if fastest_bytes % 128 == 0 {
            swizzle = CU_TENSOR_MAP_SWIZZLE_128B;
        } else if fastest_bytes % 64 == 0 {
            swizzle = CU_TENSOR_MAP_SWIZZLE_64B;
        } else if fastest_bytes % 32 == 0 {
            swizzle = CU_TENSOR_MAP_SWIZZLE_32B;
        } else if fastest_bytes % 16 == 0 && matches!(dtype, Dtype::UE8m0 | Dtype::E4m3 | Dtype::E2m1 | Dtype::UInt8) {
            swizzle = CU_TENSOR_MAP_SWIZZLE_NONE;
        } else {
            eprintln!("buildNdTmaDescriptor: unexpected fastestDimTileSizeBytes {fastest_bytes}");
        }
    }

    let dim = shapes.len();
    let bits = dtype.num_bits() as u64;
    let strides_bytes: Vec<u64> = (0..dim.saturating_sub(1))
        .map(|i| (strides[i + 1] * bits) / 8)
        .collect();

    let elts_per_u32 = 4 * 8 / (dtype.num_bits() * pad_multiplier);
    let elts_in_128b = elts_per_u32 * 32;
    let clamped = elts_in_128b.min(tile_shapes[0]);

    let mut box_dim = vec![1u32; dim];
    box_dim[0] = clamped as u32;
    for ii in 1..tile_shapes.len() {
        if tile_shapes[ii] > 256 {
            eprintln!("buildNdTmaDescriptor: boxDim too large {}", tile_shapes[ii]);
        } else {
            box_dim[ii] = tile_shapes[ii] as u32;
        }
    }
    let tile_strides = vec![1u32; dim];

    let r = unsafe {
        cuTensorMapEncodeTiled(
            &mut desc,
            fmt,
            dim as u32,
            gmem,
            shapes.as_ptr(),
            strides_bytes.as_ptr(),
            box_dim.as_ptr(),
            tile_strides.as_ptr(),
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    if r != CUDA_SUCCESS {
        let mut ss = format!("Error: Failed to initialize the TMA descriptor. {}\n", error_string(r));
        ss += &format!("tmaFormat: {} dim: {dim} gmem: {gmem:p}\n", fmt as c_int);
        ss += &format!("Shape: {}\n", join(shapes.iter(), false));
        ss += &format!("Stride: {}\n", join(strides_bytes.iter(), false));
        ss += &format!("tileShapes: {}\n", join(box_dim.iter(), false));
        ss += &format!("tileStrides: {}\n", join(tile_strides.iter(), false));
        ss += &format!("swizzleType: {swizzle}\n");
        ss += &format!("(in {}:{})\n", file!(), line!());
        return Err(Error::new(ss));
    }
    Ok(desc)
}

/// buildSfTmaDescriptor(dtype, shapes, strides, tileShapes, gmemAddr).
// `gmem` is only encoded into the descriptor (cuTensorMapEncodeTiled), never dereferenced.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn build_sf_tma_descriptor(
    dtype: Dtype,
    shapes: &[u64],
    strides: &[u64],
    tile_shapes: &[u32],
    gmem: *mut c_void,
) -> Result<CUtensorMap, Error> {
    let mut desc = CUtensorMap::default();
    // CUtensorMapDataType{} = 0 (UINT8) for an unexpected dtype.
    let mut fmt = CU_TENSOR_MAP_DATA_TYPE_UINT8;
    match dtype {
        Dtype::E4m3 | Dtype::UE8m0 => fmt = CU_TENSOR_MAP_DATA_TYPE_UINT8,
        Dtype::Bfloat16 => fmt = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        _ => eprintln!("buildSfTmaDescriptor: unexpected dtype {}", dtype.to_str()),
    }
    let swizzle = CU_TENSOR_MAP_SWIZZLE_NONE;
    let dim = shapes.len();
    let bits = dtype.num_bits() as u64;
    let strides_bytes: Vec<u64> = (0..dim.saturating_sub(1))
        .map(|i| (strides[i + 1] * bits) / 8)
        .collect();
    let tile_strides = vec![1u32; dim];
    let r = unsafe {
        cuTensorMapEncodeTiled(
            &mut desc,
            fmt,
            dim as u32,
            gmem,
            shapes.as_ptr(),
            strides_bytes.as_ptr(),
            tile_shapes.as_ptr(),
            tile_strides.as_ptr(),
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    if r != CUDA_SUCCESS {
        let mut ss = format!(
            "Error: Failed to initialize the TMA descriptor for SF. {}\n",
            error_string(r)
        );
        ss += &format!("tmaFormat: {} dim: {dim} gmem: {gmem:p}\n", fmt as c_int);
        // Shapes and byte strides print as uint32.
        ss += &format!("shape:{}\n", join(shapes.iter().map(|&s| s as u32), true));
        ss += &format!(
            "stridesInBytes:{}\n",
            join(strides_bytes.iter().map(|&s| s as u32), true)
        );
        ss += &format!("tileShapes:{}\n", join(tile_shapes.iter(), true));
        ss += &format!("tileStrides:{}\n", join(tile_strides.iter(), true));
        ss += &format!("swizzleType: {swizzle}\n");
        ss += &format!("(in {}:{})\n", file!(), line!());
        return Err(Error::new(ss));
    }
    Ok(desc)
}
