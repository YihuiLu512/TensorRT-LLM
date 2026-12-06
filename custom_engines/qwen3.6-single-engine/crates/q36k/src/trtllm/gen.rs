// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from the trtllm-gen GEMM / batched-GEMM export headers distributed with FlashInfer 0.7.4's prebuilt cubins
// (flashinfer-cubin 0.7.4 packs 7b1fc253 gemm-b738138-25754e6 and 8ee50456 batched_gemm-fdba669-16ba8ed,
// https://github.com/flashinfer-ai/flashinfer;
// trtllmGen_{gemm,bmm}_export/trtllm/gen/{DtypeDecl,MmaDecl,SfLayoutDecl,CudaArchDecl,SparsityDecl,CommonUtils}.h;
// Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0): translated from C++ to Rust and modified.

//! `trtllm::gen` declarations shared by the trtllm-gen GEMM / batched-GEMM host code: DtypeDecl.h, MmaDecl.h,
//! SfLayoutDecl.h, CudaArchDecl.h, SparsityDecl.h, CommonUtils.h. The gemm and bmm copies differ in formatting and
//! in one rule: the bmm copy's dtypeNeedsPadding (Rubin 2x MMA-K, mirrored here) has no gemm counterpart; the dense
//! GEMM's options checks only admit MMA-K 32 for MxFp8Fp6Fp4, so the rule returns the gemm copy's value there. Enum
//! values are the upstream ones, so metainfo JSON numbers map one to one.
#![allow(dead_code)]

use serde::{Deserialize, Deserializer};

/// Deserialize an upstream enum stored as its number in metainfo.json.
macro_rules! enum_from_json {
    ($t:ty, $repr:ty) => {
        impl<'de> Deserialize<'de> for $t {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let v = <$repr>::deserialize(d)?;
                <$t>::try_from(v).map_err(|_| serde::de::Error::custom(format!("bad {} {v}", stringify!($t))))
            }
        }
    };
}
#[allow(unused_imports)]
pub(crate) use enum_from_json;

/// Defines a fieldless enum with explicit values plus `TryFrom<repr>`.
macro_rules! cenum {
    ($(#[$m:meta])* $name:ident : $repr:ty { $($v:ident = $e:expr),* $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr($repr)]
        pub enum $name { $($v = $e),* }
        impl TryFrom<$repr> for $name {
            type Error = ();
            fn try_from(x: $repr) -> Result<Self, ()> {
                $(if x == $e { return Ok($name::$v); })*
                Err(())
            }
        }
        enum_from_json!($name, $repr);
    };
}
#[allow(unused_imports)]
pub(crate) use cenum;

const fn enc(block: u32, signed: u32, int: u32, bits: u32, uid: u32) -> u32 {
    (block << 24) | (signed << 20) | (int << 16) | (bits << 8) | uid
}

cenum!(
    /// tg::Dtype.
    Dtype: u32 {
        Bfloat16 = enc(0, 1, 0, 16, 0),
        Bool = enc(0, 0, 1, 1, 1),
        E2m1 = enc(1, 1, 0, 4, 2),
        E2m3 = enc(1, 1, 0, 6, 3),
        E3m2 = enc(1, 1, 0, 6, 4),
        E4m3 = enc(0, 1, 0, 8, 5),
        E5m2 = enc(0, 1, 0, 8, 6),
        Fp16 = enc(0, 1, 0, 16, 7),
        Fp32 = enc(0, 1, 0, 32, 8),
        Int8 = enc(0, 1, 1, 8, 9),
        Int32 = enc(0, 1, 1, 32, 10),
        Int64 = enc(0, 1, 1, 64, 11),
        MxE2m1 = enc(1, 1, 0, 4, 12),
        MxE4m3 = enc(1, 1, 0, 8, 13),
        MxInt4 = enc(1, 1, 1, 4, 14),
        UE8m0 = enc(0, 0, 0, 8, 15),
        UInt8 = enc(0, 0, 1, 8, 16),
        UInt16 = enc(0, 0, 1, 16, 17),
        UInt32 = enc(0, 0, 1, 32, 18),
        UInt64 = enc(0, 0, 1, 64, 19),
        UInt128 = enc(0, 0, 1, 128, 20),
        Void = enc(0, 1, 0, 0, 21),
    }
);

impl Dtype {
    /// dtypeGetNumBits.
    pub fn num_bits(self) -> i32 {
        ((self as u32 & (0xff << 8)) >> 8) as i32
    }
    /// dtypeIsBlockFmt.
    pub fn is_block_fmt(self) -> bool {
        (self as u32 & (0xff << 24)) >> 24 != 0
    }
    /// dtypeIsFloat.
    pub fn is_float(self) -> bool {
        self != Dtype::Void && (self as u32 & (1 << 16)) == 0
    }
    /// dtypeIsFp8.
    pub fn is_fp8(self) -> bool {
        self == Dtype::E4m3 || self == Dtype::E5m2
    }
    /// dtypeIsInt.
    pub fn is_int(self) -> bool {
        self != Dtype::Bool && (self as u32 & (1 << 16)) != 0
    }
    /// dtypeIsSigned.
    pub fn is_signed(self) -> bool {
        (self as u32 & (1 << 20)) != 0
    }
    /// dtypeToString.
    pub fn to_str(self) -> &'static str {
        match self {
            Dtype::Bfloat16 => "Bfloat16",
            Dtype::Bool => "Bool",
            Dtype::E2m1 => "E2m1",
            Dtype::E2m3 => "E2m3",
            Dtype::E3m2 => "E3m2",
            Dtype::E4m3 => "E4m3",
            Dtype::E5m2 => "E5m2",
            Dtype::Fp16 => "Fp16",
            Dtype::Fp32 => "Fp32",
            Dtype::Int8 => "Int8",
            Dtype::Int32 => "Int32",
            Dtype::Int64 => "Int64",
            Dtype::MxE4m3 => "MxE4m3",
            Dtype::MxE2m1 => "MxE2m1",
            Dtype::MxInt4 => "MxInt4",
            Dtype::UE8m0 => "UE8m0",
            Dtype::UInt8 => "UInt8",
            Dtype::UInt16 => "UInt16",
            Dtype::UInt32 => "UInt32",
            Dtype::UInt64 => "UInt64",
            Dtype::UInt128 => "UInt128",
            Dtype::Void => "Void",
        }
    }
    /// dtypeEltType.
    pub fn elt_type(self) -> Dtype {
        match self {
            Dtype::MxE2m1 => Dtype::E2m1,
            Dtype::MxE4m3 => Dtype::E4m3,
            d => d,
        }
    }
    /// dtypeNumEltsPerSf (-1 where upstream has assert(false), compiled out with NDEBUG).
    pub fn num_elts_per_sf(self, use_sparsity: bool) -> i32 {
        match self {
            Dtype::E2m1 => {
                if use_sparsity {
                    32
                } else {
                    16
                }
            }
            Dtype::MxE2m1 | Dtype::MxE4m3 | Dtype::MxInt4 => {
                if use_sparsity {
                    64
                } else {
                    32
                }
            }
            _ => -1,
        }
    }
    /// dtypeGetBlockSfType.
    pub fn block_sf_type(self) -> Dtype {
        match self {
            Dtype::E2m1 => Dtype::E4m3,
            Dtype::MxE2m1 | Dtype::MxE4m3 => Dtype::UE8m0,
            Dtype::MxInt4 => Dtype::Bfloat16,
            _ => Dtype::Void,
        }
    }
}

fn is_f8f6f4(d: Dtype) -> bool {
    matches!(d, Dtype::E4m3 | Dtype::E5m2 | Dtype::E2m3 | Dtype::E3m2 | Dtype::E2m1)
}

/// dtypeGetMmaKind.
pub fn dtype_get_mma_kind(a: Dtype, b: Dtype) -> MmaKind {
    let (ea, eb) = (a.elt_type(), b.elt_type());
    if (a == Dtype::Fp16 && b == Dtype::Fp16) || (a == Dtype::Bfloat16 && b == Dtype::Bfloat16) {
        return MmaKind::Fp16;
    }
    if matches!(a, Dtype::Int8 | Dtype::UInt8) && matches!(b, Dtype::Int8 | Dtype::UInt8) {
        return MmaKind::Int8;
    }
    if ea == Dtype::E2m1 && eb == Dtype::E2m1 {
        return MmaKind::MxFp4NvFp4;
    }
    if is_f8f6f4(a) && is_f8f6f4(b) {
        return MmaKind::Fp8Fp6Fp4;
    }
    if is_f8f6f4(ea) && is_f8f6f4(eb) {
        return MmaKind::MxFp8Fp6Fp4;
    }
    MmaKind::Tf32
}

/// dtypeNeedsPadding (bmm copy): MxE2m1 under MxFp8Fp6Fp4 is padded to 8 bits in shared memory, except in the SM107
/// 2x-MMA-K kernels (mmaK >= 64 dense / >= 128 sparse), which load it unpadded.
pub fn dtype_needs_padding(dtype: Dtype, mma_kind: MmaKind, mma_k: i32, is_sparse_a: bool) -> bool {
    let needs_padding = mma_kind == MmaKind::MxFp8Fp6Fp4 && dtype == Dtype::MxE2m1;
    let two_x_mma_k = (!is_sparse_a && mma_k >= 64) || (is_sparse_a && mma_k >= 128);
    needs_padding && !two_x_mma_k
}

cenum!(
    /// tg::MmaKind.
    MmaKind: u32 {
        Auto = 0,
        Fp16 = 1,
        Fp8Fp6Fp4 = 2,
        Int8 = 3,
        MxFp4NvFp4 = 4,
        MxFp8Fp6Fp4 = 5,
        Tf32 = 6,
    }
);

impl MmaKind {
    /// mmaKindIsBlockFmt.
    pub fn is_block_fmt(self) -> bool {
        self == MmaKind::MxFp8Fp6Fp4 || self == MmaKind::MxFp4NvFp4
    }
    /// mmaKindToString.
    pub fn to_str(self) -> &'static str {
        match self {
            MmaKind::Auto => "Auto",
            MmaKind::Fp16 => "Fp16",
            MmaKind::Fp8Fp6Fp4 => "Fp8Fp6Fp4",
            MmaKind::Int8 => "Int8",
            MmaKind::MxFp4NvFp4 => "MxFp4NvFp4",
            MmaKind::MxFp8Fp6Fp4 => "MxFp8Fp6Fp4",
            MmaKind::Tf32 => "Tf32",
        }
    }
}

/// getTmemColStridePerGroup.
pub fn get_tmem_col_stride_per_group(mma_mn: i32, mma_k: i32, _k_group_size: i32) -> i32 {
    let mut col_stride = 2 * ceil_div(mma_mn, 64);
    if mma_k == 96 {
        col_stride = col_stride.max(4);
    }
    col_stride
}

cenum!(
    /// tg::SfLayout.
    SfLayout: i32 {
        Linear = 0,
        R8c4 = 1,
        R8c16 = 2,
        R128c4 = 3,
    }
);

impl SfLayout {
    /// sfLayoutToString.
    pub fn to_str(self) -> &'static str {
        match self {
            SfLayout::Linear => "linear",
            SfLayout::R8c4 => "8x4",
            SfLayout::R8c16 => "8x16",
            SfLayout::R128c4 => "128x4",
        }
    }
    /// sfLayoutCanUseUtccp.
    pub fn can_use_utccp(self) -> bool {
        self == SfLayout::R128c4
    }
}

cenum!(
    /// tg::CudaArch.
    CudaArch: i32 {
        Sm90a = 0,
        Sm100a = 1,
        Sm100f = 2,
        Sm103a = 3,
        Sm107a = 4,
    }
);

impl CudaArch {
    pub fn is_hopper(self) -> bool {
        self == CudaArch::Sm90a
    }
    /// isArchRubin.
    pub fn is_rubin(self) -> bool {
        self == CudaArch::Sm107a
    }
    pub fn is_blackwell(self) -> bool {
        matches!(
            self,
            CudaArch::Sm107a | CudaArch::Sm100a | CudaArch::Sm100f | CudaArch::Sm103a
        )
    }
    pub fn is_blackwell_ultra(self) -> bool {
        self == CudaArch::Sm103a
    }
    /// cudaArchToString.
    pub fn to_str(self, full: bool) -> &'static str {
        match (self, full) {
            (CudaArch::Sm90a, true) => "90a",
            (CudaArch::Sm90a, false) => "90",
            (CudaArch::Sm100a, true) => "100a",
            (CudaArch::Sm100f, true) => "100f",
            (CudaArch::Sm100a | CudaArch::Sm100f, false) => "100",
            (CudaArch::Sm103a, true) => "103a",
            (CudaArch::Sm103a, false) => "103",
            (CudaArch::Sm107a, true) => "107a",
            (CudaArch::Sm107a, false) => "107",
        }
    }
}

cenum!(
    /// tg::Sparsity.
    Sparsity: i32 {
        Dense = 0,
        Any12 = 1,
        Any24 = 2,
        Pairwise48 = 3,
    }
);

impl Sparsity {
    pub fn is_sparse(self) -> bool {
        self != Sparsity::Dense
    }
    /// sparsityToString.
    pub fn to_str(self) -> &'static str {
        match self {
            Sparsity::Dense => "dense",
            Sparsity::Any12 => "1:2",
            Sparsity::Any24 => "2:4",
            Sparsity::Pairwise48 => "4:8",
        }
    }
    /// getSparsityChunkSize (Dense: 0, an assert(false) upstream).
    pub fn chunk_size(self) -> i32 {
        match self {
            Sparsity::Any12 => 2,
            Sparsity::Any24 => 4,
            Sparsity::Pairwise48 => 8,
            Sparsity::Dense => 0,
        }
    }
    /// getNumBytesSparsityInfo.
    pub fn num_bytes_info(self, num_elts: usize) -> usize {
        match self {
            Sparsity::Dense => 0,
            _ => num_elts / self.chunk_size() as usize * 4 / 8,
        }
    }
}

/// CommonUtils.h.
pub const TMA_DIM_MAX: u64 = 1 << 31;
pub const LARGE_N: u64 = 1 << 30;
pub const XLARGE_N: u64 = 1 << 35;

/// ceilDiv.
#[inline]
pub fn ceil_div<T>(m: T, n: T) -> T
where
    T: Copy + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Div<Output = T> + From<u8>,
{
    (m + n - T::from(1u8)) / n
}

/// roundUp.
#[inline]
pub fn round_up<T>(m: T, n: T) -> T
where
    T: Copy
        + std::ops::Add<Output = T>
        + std::ops::Sub<Output = T>
        + std::ops::Div<Output = T>
        + std::ops::Mul<Output = T>
        + From<u8>,
{
    ceil_div(m, n) * n
}
