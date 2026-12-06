// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from FlashInfer 0.7.4 (https://github.com/flashinfer-ai/flashinfer)
// include/flashinfer/trtllm/fmha/fmhaKernels.cuh and fmhaRunnerParams.h (Copyright (c) 2020-2026, NVIDIA CORPORATION)
// and include/flashinfer/trtllm/fmha/kernelParams.h (Copyright (c) 2011-2026, NVIDIA CORPORATION), Apache-2.0:
// translated from C++ to Rust and modified (only the code paths of the configuration below are kept). The
// KernelParams struct reproduces the kernels' parameter layout.

//! The trtllm-gen FMHA runner (from FlashInfer 0.7.4 fmhaKernels.cuh, kernelParams.h, fmhaRunnerParams.h;
//! Apache-2.0) for the one configuration q36k runs: E4M3 Q / K / V, BF16 output, paged KV (128 tokens per page, K and
//! V interleaved per token), 16 q heads, 2 kv heads, head dim 256, causal mask, no sliding window / chunked attention /
//! sparse MLA / SageAttention / BF16-Q transform / FP4 KV.
//!
//! It runs FlashInfer's runner code path for these parameters, step for step: kernel selection over the metainfo
//! table (blob fmha/metainfo.json, the 30 entries of flashInferMetaInfo.h) by the same 64-bit hash, the GQA
//! generation tile-size cost model, the CTA / cluster computation with its re-selection passes (up to 4) and the
//! clamp of more than 16 KV splits to a 16-CTA CGA reduction for one-token decode (FlashInfer #6267), the
//! KernelParams struct with its four TMA descriptors, the launch attributes (cluster dimension, cluster scheduling
//! policy, PDL), the non-portable cluster attribute for clusters above 8 CTAs and the cuOccupancyMaxActiveClusters
//! fallback from CGA to global-memory reduction. Branches taken only for other parameters (MLA, sparse MLA / MQA,
//! headDimV > 256, BF16 Q with FP8 KV, NVFP4 KV, sliding / chunked / variable-window masks, DSv4 RoPE-quant epilogue,
//! FP4 KV scale descriptors, packed / contiguous QKV layouts) are not implemented: with the constants above they are
//! never taken (each is noted where it would be).
//!
//! Not implemented because no shipped cubin reaches it (proof): the separate reduction kernel (runFmhaReduction runs
//! only when the launched kernel's mMultiCtasKvMode is GmemReductionWithSeparateKernel = 2; the 30 shipped entries
//! have 0, 1 or 3, checked when the table loads) and ComputeLSEFromMD (runs only for a non-null lsePtr, which q36k
//! never sets). Not implemented because it is opt-in upstream: the multi-wave KV split
//! (FLASHINFER_TRTLLM_GEN_MULTI_WAVE_KV_SPLIT=1, FlashInfer #6331); run() is FlashInfer's run() with it unset (one
//! tryRun(allowMultiWaveKvSplit = false), totalNumCtas = 0). q36k picks its own KV split through
//! mMultiProcessorCount (crate::attn::trtllm's decode_sm_count / select_prefill_fmha).
#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::{c_int, c_void, CStr, CString};

use serde::Deserialize;

use crate::ffi::*;
use crate::launch::{launch_raw, LaunchAttr, LaunchConfig};
use crate::trtllm::Error;

// ---- Constants (Data_type, kSM_*, enums of fmhaRunnerParams.h) ------------------------------------------------------

const DATA_TYPE_FP16: i32 = 0;
const DATA_TYPE_BF16: i32 = 1;
const DATA_TYPE_INT8: i32 = 3;
const DATA_TYPE_E4M3: i32 = 5;
const DATA_TYPE_E2M1: i32 = 7;

const K_SM_100: i32 = 100;
const K_SM_100F: i32 = 10100;
const K_SM_103: i32 = 103;
const K_SM_107: i32 = 107;

// QkvLayout
const PAGED_KV: i32 = 2;
// TrtllmGenAttentionMaskType
const MASK_CAUSAL: i32 = 1;
const MASK_SLIDING_OR_CHUNKED_CAUSAL: i32 = 2;
// FmhaKernelType
pub(crate) const KERNEL_CONTEXT: i32 = 0;
pub(crate) const KERNEL_GENERATION: i32 = 1;
const KERNEL_SWAPS_MMA_AB_FOR_GENERATION: i32 = 2;
const KERNEL_KEEPS_MMA_AB_FOR_GENERATION: i32 = 3;
// TileScheduler
pub(crate) const SCHEDULER_STATIC: i32 = 0;
pub(crate) const SCHEDULER_PERSISTENT: i32 = 1;
// MultiCtasKvMode
const MODE_DISABLED: i32 = 0;
const MODE_GMEM_REDUCTION: i32 = 1;
const MODE_GMEM_REDUCTION_WITH_SEPARATE_KERNEL: i32 = 2;
const MODE_CGA_SMEM_REDUCTION: i32 = 3;
// Bf16QFp8KvTransformMode
const BF16_Q_FULL: i32 = 0;
const BF16_Q_K_ONLY: i32 = 1;
const BF16_Q_SEPARATE_KV: i32 = 2;

const K_DYNAMIC_NUM_TOKENS_PER_PAGE_THRESHOLD: i32 = 128;
const K_DYNAMIC_NUM_TOKENS_PER_PAGE_KERNEL_KEY: i32 = 128;
const K_SMEM_OPT_IN_THRESHOLD: i32 = 48 * 1024;
const K_RUBIN_LEGACY_SMEM_CAP: i32 = 228 * 1024;
const K_STATIC_SMEM_RESERVE: i32 = 1024;
const K_MAX_KERNEL_SELECTION_PASSES: i32 = 4;
/// Max KV splits per CGA cluster, and the per-CTA KV length up to which clamping to it pays off (#6267).
const K_MAX_CGA_SMEM_REDUCTION_CTAS_PER_SEQ_KV: i32 = 16;
const K_MAX_SEQ_LEN_KV_PER_CTA_FOR_CGA_CLAMP: i32 = 4096;
/// cuda.h CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK (CUDA >= 13.4).
const CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK: c_int = 150;

/// The runner's dtypes (Q, K, V: E4M3; output: BF16).
const DTYPE_Q: i32 = DATA_TYPE_E4M3;
const DTYPE_K: i32 = DATA_TYPE_E4M3;
const DTYPE_V: i32 = DATA_TYPE_E4M3;
const DTYPE_OUT: i32 = DATA_TYPE_BF16;

// The fixed parameters q36k passes: the area's fixed dimensions (crate::attn), under the runner's names.
pub(crate) const HEAD_DIM: i32 = crate::attn::HEAD_DIM as i32;
pub(crate) const NUM_HEADS_Q: i32 = crate::attn::NUM_Q_HEADS as i32;
pub(crate) const NUM_HEADS_KV: i32 = crate::attn::NUM_KV_HEADS as i32;
pub(crate) const NUM_HEADS_Q_PER_KV: i32 = crate::attn::GROUP as i32;
pub(crate) const TOKENS_PER_PAGE: i32 = crate::attn::PAGE_TOKENS as i32;
const Q_STRIDE_TOKENS: i32 = NUM_HEADS_Q * HEAD_DIM;
const Q_STRIDE_HEADS: i32 = HEAD_DIM;
const KV_STRIDE_KEYS_VALUES: i32 = 2 * HEAD_DIM;
const KV_STRIDE_HEADS: i32 = TOKENS_PER_PAGE * 2 * HEAD_DIM;
const KV_STRIDE_BATCH: i32 = NUM_HEADS_KV * TOKENS_PER_PAGE * 2 * HEAD_DIM;

/// CUDA_VERSION of the cuda.h the crate was built against (gates the CUDA >= 13.4 attribute; build.rs fails without
/// cuda.h, except for Q36K_CHECK_ONLY builds, where it is 0).
fn cuda_version() -> i64 {
    env!("Q36K_CUDA_VERSION").parse().unwrap_or(0)
}

/// FLASHINFER_CHECK: an Err with the message (an [`Error`] without a driver code, or a `String` in the helpers).
macro_rules! check {
    ($cond:expr, $($msg:tt)*) => {
        if !($cond) {
            return Err(format!($($msg)*).into());
        }
    };
}

/// cuErrCheck: a failed driver call as an [`Error`] with its CUresult.
fn cu_check(r: CUresult, what: &str) -> Result<(), Error> {
    if r == CUDA_SUCCESS {
        return Ok(());
    }
    let mut msg: *const std::ffi::c_char = std::ptr::null();
    unsafe { cuGetErrorName(r, &mut msg) };
    let name = if msg.is_null() {
        "?".into()
    } else {
        unsafe { CStr::from_ptr(msg) }.to_string_lossy()
    };
    Err(Error::cuda(r, format!("CUDA driver error {name} at {what}")))
}

fn ceil_div(a: i32, b: i32) -> i32 {
    (a + b - 1) / b
}

fn size_in_bits(dtype: i32) -> Result<i32, String> {
    Ok(match dtype {
        2 | 4 => 32, // FP32, INT32
        DATA_TYPE_FP16 | DATA_TYPE_BF16 => 16,
        DATA_TYPE_INT8 | DATA_TYPE_E4M3 | 6 => 8, // E5M2 = 6
        DATA_TYPE_E2M1 => 4,
        _ => return Err("FMHA Data Type is not supported.".into()),
    })
}

// ---- Metainfo table (flashInferMetaInfo.h TllmGenFmhaKernelMetaInfo) -------------------------------------------------

/// One entry of the kernel table (the fields the runner reads; blob = its cubin).
#[derive(Deserialize, Clone, Debug)]
pub(crate) struct Meta {
    pub mDataTypeQ: i32,
    pub mDataTypeKv: i32,
    pub mDataTypeK: i32,
    pub mDataTypeV: i32,
    pub mDataTypeO: i32,
    pub mTileSizeQ: i32,
    pub mTileSizeKv: i32,
    pub mStepQ: i32,
    pub mStepKv: i32,
    pub mHeadDimPerCtaV: i32,
    pub mHeadDimQk: i32,
    pub mHeadDimV: i32,
    pub mSM: i32,
    pub mFuncName: String,
    pub mSharedMemBytes: i32,
    pub mThreadsPerCTA: i32,
    pub mQkvLayout: i32,
    pub mNumTokensPerPage: i32,
    pub mMaskType: i32,
    pub mKernelType: i32,
    pub mTileScheduler: i32,
    pub mMultiCtasKvMode: i32,
    pub mNumEltsPerSageAttnBlkQ: i32,
    pub mNumEltsPerSageAttnBlkK: i32,
    pub mNumEltsPerSageAttnBlkP: i32,
    pub mNumEltsPerSageAttnBlkV: i32,
    pub mGroupsHeadsQ: bool,
    pub mGroupsTokensHeadsQ: bool,
    pub mReuseSmemKForV: bool,
    pub m2CtaMma: bool,
    pub mSparseAttn: i32,
    pub mSkipsSoftmaxWhenPossible: bool,
    pub mFp16Softmax: bool,
    pub mUsesSpcompress: bool,
    pub mEnablesBf16QFp8KvKOnlyTransform: bool,
    pub mSeparateTransformedKv: bool,
    pub mFusesDsv4InvRopeFp8Quant: bool,
    pub mUsesDsv4Ue8m0ScaleO: bool,
    pub blob: String,
}

#[derive(Deserialize)]
struct MetaFile {
    entries: Vec<Meta>,
}

static METAS: std::sync::LazyLock<Result<Vec<Meta>, String>> = std::sync::LazyLock::new(|| {
    let f: MetaFile = crate::blobs::json("fmha/metainfo.json")?;
    for m in &f.entries {
        // The separate reduction kernel (fmhaReduction) is not implemented: no shipped entry selects it.
        check!(
            m.mMultiCtasKvMode != MODE_GMEM_REDUCTION_WITH_SEPARATE_KERNEL,
            "{}: GmemReductionWithSeparateKernel (fmhaReduction) is not supported",
            m.mFuncName
        );
    }
    Ok(f.entries)
});

// ---- Runner parameters (TllmGenFmhaRunnerParams: the fields q36k sets per launch) ------------------------------------

/// The per-launch fields of TllmGenFmhaRunnerParams; every other field is the constant noted at the top of this module
/// (zero).
#[derive(Clone, Copy)]
pub(crate) struct RunnerParams {
    pub kernel_type: i32,
    pub tile_scheduler: i32,
    pub multi_ctas_kv_mode: bool,
    pub q: *const c_void,
    pub k: *const c_void,
    pub v: *const c_void,
    pub o: *mut c_void,
    pub page_idx: *const i32,
    pub seq_lens_kv: *const i32,
    pub cum_seq_lens_q: *const i32,
    pub cum_seq_lens_kv: *const i32,
    pub multi_ctas_kv_counter: *mut i32,
    pub multi_ctas_kv_scratch: *mut c_void,
    pub batch_size: i32,
    pub max_seq_len_q: i32,
    pub max_seq_len_kv: i32,
    pub max_num_pages_per_seq_kv: i32,
    pub num_pages_in_mem_pool: i32,
    pub sum_of_seq_lens_q: i32,
    pub multi_processor_count: i32,
    pub scale_softmax_log2: f32,
    pub stream: CUstream,
    pub enable_pdl: bool,
}

/// TllmGenSelectKernelParams.
#[derive(Clone, Copy, Debug)]
struct Sel {
    kernel_type: i32,
    head_dim_per_cta_v: i32,
    multi_ctas_kv_mode: i32,
    force_gmem_reduction: bool,
    mask_type: i32,
    num_tokens_per_page: i32,
    dynamic_num_tokens_per_page: bool,
    reuse_smem_k_for_v: bool,
    select_new_kernel: bool,
    skips_softmax_when_possible: bool,
    use_fp16_softmax: bool,
    uses_spcompress: bool,
    tile_scheduler: i32,
    tile_size_q: i32,
    tile_size_kv: i32,
    uses_2cta_mma: bool,
    groups_tokens_heads_q: bool,
    bf16_q_fp8_kv_transform_mode: i32,
}

impl Sel {
    fn new(p: &RunnerParams) -> Self {
        Sel {
            kernel_type: p.kernel_type,
            head_dim_per_cta_v: HEAD_DIM,
            multi_ctas_kv_mode: if p.multi_ctas_kv_mode {
                MODE_GMEM_REDUCTION
            } else {
                MODE_DISABLED
            },
            force_gmem_reduction: false,
            mask_type: MASK_CAUSAL,
            num_tokens_per_page: TOKENS_PER_PAGE,
            dynamic_num_tokens_per_page: false,
            reuse_smem_k_for_v: false,
            select_new_kernel: false,
            skips_softmax_when_possible: false,
            use_fp16_softmax: false,
            uses_spcompress: false,
            tile_scheduler: p.tile_scheduler,
            tile_size_q: 128,
            tile_size_kv: 128,
            uses_2cta_mma: false,
            groups_tokens_heads_q: false,
            bf16_q_fp8_kv_transform_mode: BF16_Q_FULL,
        }
    }
}

/// CtaLaunchParams.
#[derive(Clone, Copy, Default, Debug)]
struct Cta {
    max_num_ctas_q: i32,
    max_num_ctas_kv: i32,
    num_ctas_x: i32,
    num_ctas_y: i32,
    num_ctas_z: i32,
    cluster_dim_x: i32,
}

// ---- KernelParams (kernelParams.h; the kernel's by-value parameter, ABI fixed by the cubins) -----------------------

/// cuda::fast_mod_div<int32_t> (libcu++): divisor, multiplier, add, shift.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct FastModDivInt32 {
    divisor: i32,
    multiplier: u32,
    add: u32,
    shift: i32,
}

impl FastModDivInt32 {
    /// The signed-type constructor: shift = ceil(log2 d) - 1, multiplier = ceil(2^(32 + shift) / d), add = 0.
    fn new(d: i32) -> Self {
        let ceil_ilog2 = if d <= 1 {
            0
        } else {
            32 - (d as u32 - 1).leading_zeros() as i32
        };
        let shift = ceil_ilog2 - 1;
        let k = 32 + shift;
        let pow2 = 1u64 << k;
        let (q, r) = (pow2 / d as u64, pow2 % d as u64);
        FastModDivInt32 {
            divisor: d,
            multiplier: (q + u64::from(r != 0)) as u32,
            add: 0,
            shift,
        }
    }
}

#[repr(C)]
pub(crate) struct KernelParams {
    pub tmaQ_: CUtensorMap,
    pub tmaK_: CUtensorMap,
    pub tmaKSlidingWindowKvPool_: CUtensorMap,
    pub tmaV_: CUtensorMap,
    pub tmaO_: CUtensorMap,
    pub tmaKSf_: CUtensorMap,
    pub tmaVSf_: CUtensorMap,
    pub logicalGridDimX: i32,
    pub logicalGridDimY: i32,
    pub logicalGridDimZ: i32,
    pub ptrO: *mut c_void,
    pub ptrSfO: *mut c_void,
    pub ptrAttentionSinks: *const f32,
    pub ptrCumSeqLensQ: *const i32,
    pub ptrCumSeqLensKv: *const i32,
    pub ptrCustomMask: *const u32,
    pub ptrCustomMaskOffsets: *const i64,
    pub ptrDebugO: *mut f32,
    pub ptrDsv4InvRopeCosSinCache: *const f32,
    pub ptrDsv4OScale: *mut f32,
    pub ptrFirstSparseMaskOffsetsKv: *const i32,
    pub ptrMultiCtasKvCounter: *mut i32,
    pub ptrOutputScale: *const f32,
    pub ptrPageIdxKv: *const i32,
    pub ptrPartialO: *mut c_void,
    pub ptrPartialStats: *mut [f32; 2],
    pub ptrSageAttnSfsK: *const f32,
    pub ptrSageAttnSfsP: *const f32,
    pub ptrSageAttnSfsQ: *const f32,
    pub ptrSageAttnSfsV: *const f32,
    pub ptrScaleSoftmaxLog2: *const f32,
    pub ptrScaleSfKv: *const f32,
    pub ptrScaleSfO: *const f32,
    pub ptrSeqLensKv: *const i32,
    pub ptrSkipSoftmaxStats: *mut i32,
    pub ptrSoftmaxStats: *mut [f32; 2],
    pub ptrSparseMlaTopKLens: *const i32,
    pub mLeftSlidingWindow: i32,
    pub mRightSlidingWindow: i32,
    pub ptrVariableWindowTokenStarts: *const i32,
    pub ptrVariableWindowTokenEnds: *const i32,
    pub mBatchSize: i32,
    pub mChunkedAttentionSizeLog2: i32,
    pub mDsv4ScaleBufM: i64,
    pub mInflateMax: f32,
    pub mLogNumEltsPerSageAttnBlkK: i32,
    pub mLogNumEltsPerSageAttnBlkP: i32,
    pub mLogNumEltsPerSageAttnBlkQ: i32,
    pub mLogNumEltsPerSageAttnBlkV: i32,
    pub mMaxSeqLenQ: i32,
    pub mMaxSeqLenKv: i32,
    pub mMaxNumCtasQ: i32,
    pub mMaxNumCtasKv: i32,
    pub mMaxNumPagesPerSeqKv: i32,
    pub mNumHeadsKv: i32,
    pub mNumHeadsQ: i32,
    pub mNumHeadsQPerKv: i32,
    pub mNumHeadsQPerKvDivisor: FastModDivInt32,
    pub mNumHiddenEltsO: i64,
    pub mNumPagesInMemPool: i32,
    pub mNumTokensPerCtaQ: i32,
    pub mNumTokensPerPageLog2: i32,
    pub mReshapeFactorKv: i32,
    pub mOutputScale: f32,
    pub mScaleSoftmaxLog2: f32,
    pub mScaleSfKv: f32,
    pub mScaleSfO: f32,
    pub mSkipSoftmaxThresholdScaleFactor: f32,
    pub mSparseAttnTopK: i32,
    pub mStartTokenIdxSfO: i32,
    pub mSumOfSeqLensQ: i32,
    pub mSumOfSeqLensKv: i32,
    pub mUseBlockSparseAttention: bool,
    pub mUsesSharedPagedKvIdx: bool,
}

/// buildNdTmaDescriptor: a tiled TMA descriptor (L2 promotion 128B, no OOB fill), swizzle from the leading tile
/// bytes.
fn build_nd_tma_descriptor(
    dtype: i32,
    shapes: &[u64],
    strides: &[u64],
    tile_shapes: &[u32],
    gmem: *const c_void,
    swizzled: bool,
    unpack4b: bool,
) -> Result<CUtensorMap, String> {
    let mut desc = CUtensorMap::default();
    let fmt = if dtype == DATA_TYPE_E2M1 {
        if unpack4b {
            CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B
        } else {
            CU_TENSOR_MAP_DATA_TYPE_UINT8
        }
    } else if dtype == DATA_TYPE_E4M3 || dtype == DATA_TYPE_INT8 {
        CU_TENSOR_MAP_DATA_TYPE_UINT8
    } else if dtype == DATA_TYPE_FP16 {
        CU_TENSOR_MAP_DATA_TYPE_FLOAT16
    } else if dtype == DATA_TYPE_BF16 {
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
    } else {
        return Err(format!("Unexpected dtype {dtype}"));
    };
    let bits = size_in_bits(dtype)?;
    let lead = tile_shapes[0] as i32 * bits / 8;
    let swizzle = if !swizzled {
        CU_TENSOR_MAP_SWIZZLE_NONE
    } else if fmt == CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B || lead % 128 == 0 {
        CU_TENSOR_MAP_SWIZZLE_128B
    } else if lead % 64 == 0 {
        CU_TENSOR_MAP_SWIZZLE_64B
    } else if lead % 32 == 0 {
        CU_TENSOR_MAP_SWIZZLE_32B
    } else {
        return Err(format!("Unexpected numBytesInLeadingDim {lead}"));
    };
    check!(
        (gmem as u64) & 0b1111 == 0,
        "Check failed: (reinterpret_cast<uint64_t>(gmemAddr) & 0b1111) == 0"
    );
    let dim = shapes.len();
    check!((2..=5).contains(&dim), "Check failed: (dim <= 5) && (dim >= 2)");
    for &s in shapes {
        check!(s >= 1, "Check failed: shapes[ii] >= (uint64_t(1))");
        check!(s <= 1u64 << 32, "Check failed: shapes[ii] <= (uint64_t(1) << 32)");
    }
    check!(
        strides.len() == dim,
        "Check failed: static_cast<int32_t>(strides.size()) == dim"
    );
    check!(strides[0] == 1, "Check failed: strides[0] == 1");
    let elt_bytes = bits.max(8) as u64 / 8;
    let mut strides_bytes = [0u64; 4];
    for ii in 0..dim - 1 {
        strides_bytes[ii] = strides[ii + 1] * elt_bytes;
    }
    let tile_strides = [1u32; 5];
    let r = unsafe {
        cuTensorMapEncodeTiled(
            &mut desc,
            fmt,
            dim as u32,
            gmem.cast_mut(),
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
        let mut s: *const std::ffi::c_char = std::ptr::null();
        unsafe { cuGetErrorString(r, &mut s) };
        let es = if s.is_null() {
            "?".into()
        } else {
            unsafe { CStr::from_ptr(s) }.to_string_lossy()
        };
        eprintln!("Error: Failed to initialize the TMA descriptor due to {es}");
        eprintln!("tmaFormat: {fmt} dim: {dim} gmem: {gmem:?}");
        eprintln!("Shape: {shapes:?}");
        eprintln!("Stride: {:?}", &strides_bytes[..dim - 1]);
        eprintln!("tileShapes: {tile_shapes:?}");
        eprintln!("swizzleType: {swizzle}");
        return Err("Check failed: false".into());
    }
    Ok(desc)
}

/// KernelParams::setKernelParams for this configuration (paged KV, E4M3 Q / K / V; the sparse-MLA, sliding-window
/// pool and FP4 scale descriptors stay zero: their branches are not taken).
fn set_kernel_params(
    p: &RunnerParams,
    m: &Meta,
    max_num_ctas_q: i32,
    max_num_ctas_kv: i32,
) -> Result<KernelParams, String> {
    // memset(&params, 0, sizeof(KernelParams)): every field, pointer and padding byte zero.
    let mut kp: KernelParams = unsafe { std::mem::zeroed() };
    let max_head_dim_kv = HEAD_DIM;
    // Paged KV: mNumPagesInMemPool (q36k passes num_pages > 0).
    kp.mNumPagesInMemPool = if p.num_pages_in_mem_pool == 0 {
        p.max_num_pages_per_seq_kv * 2 * p.batch_size
    } else {
        p.num_pages_in_mem_pool
    };
    let elts_in_128b_q = (128 * 8) / size_in_bits(m.mDataTypeQ)?;
    let clamped_head_dim_q = elts_in_128b_q.min(HEAD_DIM);

    // makeTmaShapeStrideQ.
    let (groups_heads_q, groups_tokens_heads_q, tile_size_q, tile_per_cta_q) =
        (m.mGroupsHeadsQ, m.mGroupsTokensHeadsQ, m.mTileSizeQ, m.mStepQ);
    let mut num_grouped_heads = 1;
    if groups_heads_q {
        num_grouped_heads = tile_size_q.min(NUM_HEADS_Q_PER_KV);
    }
    let mut num_heads = NUM_HEADS_Q;
    if groups_heads_q {
        num_heads /= num_grouped_heads;
    }
    check!(num_heads * num_grouped_heads == NUM_HEADS_Q, "internal error");
    let shape_q = [
        HEAD_DIM as u64,
        num_grouped_heads as u64,
        num_heads as u64,
        p.sum_of_seq_lens_q as u64,
    ];
    // qStrideTokens / qStrideHeads are set (non-zero).
    let stride_tokens = Q_STRIDE_TOKENS;
    let mut stride_heads = Q_STRIDE_HEADS;
    let stride_grouped_heads = Q_STRIDE_HEADS;
    if groups_heads_q {
        stride_heads *= num_grouped_heads;
    }
    let stride_q = [
        1u64,
        stride_grouped_heads as u64,
        stride_heads as u64,
        stride_tokens as u64,
    ];
    let mut tile_q = [clamped_head_dim_q as u32, 1, 1, tile_size_q as u32];
    let mut num_tokens_per_cta_q = tile_per_cta_q;
    let mut num_tokens_per_tile_q = tile_size_q;
    if groups_heads_q {
        if groups_tokens_heads_q {
            num_tokens_per_cta_q /= num_grouped_heads;
            num_tokens_per_tile_q /= num_grouped_heads;
        } else {
            num_grouped_heads = tile_per_cta_q;
            num_tokens_per_cta_q = 1;
            num_tokens_per_tile_q = 1;
        }
        tile_q = [
            clamped_head_dim_q as u32,
            num_grouped_heads as u32,
            1,
            num_tokens_per_tile_q as u32,
        ];
    }
    kp.tmaQ_ = build_nd_tma_descriptor(m.mDataTypeQ, &shape_q, &stride_q, &tile_q, p.q, true, false)?;

    // K / V: paged, same dtype as Q (no transform), so swizzled and no TMA box reshape (reshape factor 1).
    let num_keys_per_tile = TOKENS_PER_PAGE.min(m.mTileSizeKv);
    let elts_in_128b_kv = (128 * 8) / size_in_bits(m.mDataTypeK)?;
    let clamped_head_dim_kv = elts_in_128b_kv.min(max_head_dim_kv).min(128);
    let transforms_kv = m.mDataTypeK != m.mDataTypeQ;
    let is_swaps = m.mKernelType == KERNEL_SWAPS_MMA_AB_FOR_GENERATION;
    let store_transformed_kv_in_tmem =
        m.mDataTypeKv == DATA_TYPE_E2M1 && m.mDataTypeQ == DATA_TYPE_E4M3 && max_head_dim_kv >= 128 && is_swaps;
    let swizzle_kv = store_transformed_kv_in_tmem || !transforms_kv;
    // canReshapeTmaKv needs !swizzleKv; transformed or FP4 KV (the other branches) never occur here.
    check!(
        swizzle_kv && !store_transformed_kv_in_tmem && m.mDataTypeKv != DATA_TYPE_E2M1 && m.mDataTypeK == m.mDataTypeV,
        "{}: K/V transform / reshape / FP4 KV path not supported",
        m.mFuncName
    );
    let reshape = 1i32;
    kp.mReshapeFactorKv = reshape;
    // makeTmaShapeStrideKv: (headDim * r, numTokensPerPage / r, numHeadsKv, numPagesInMemPool).
    let shape_kv = [
        (max_head_dim_kv * reshape) as u64,
        (TOKENS_PER_PAGE / reshape) as u64,
        NUM_HEADS_KV as u64,
        kp.mNumPagesInMemPool as u64,
    ];
    let stride_kv = [
        1u64,
        (KV_STRIDE_KEYS_VALUES * reshape) as u64,
        KV_STRIDE_HEADS as u64,
        KV_STRIDE_BATCH as u64,
    ];
    let tile_kv = [
        (clamped_head_dim_kv * reshape) as u32,
        (num_keys_per_tile / reshape) as u32,
        1,
        1,
    ];
    kp.tmaK_ = build_nd_tma_descriptor(m.mDataTypeK, &shape_kv, &stride_kv, &tile_kv, p.k, swizzle_kv, false)?;
    kp.tmaV_ = build_nd_tma_descriptor(m.mDataTypeV, &shape_kv, &stride_kv, &tile_kv, p.v, swizzle_kv, false)?;

    // makeTmaShapeStrideO: (headDimV, numTokens, numHeadsKv, numHeadsQPerKv, 1), built with the Q dtype.
    let shape_o = [
        HEAD_DIM as u64,
        p.sum_of_seq_lens_q as u64,
        NUM_HEADS_KV as u64,
        NUM_HEADS_Q_PER_KV as u64,
        1,
    ];
    let stride_o = [
        1u64,
        (NUM_HEADS_Q * HEAD_DIM) as u64,
        HEAD_DIM as u64,
        (NUM_HEADS_KV * HEAD_DIM) as u64,
        0,
    ];
    let tile_o = [clamped_head_dim_q as u32, m.mTileSizeQ as u32, 1, 1, 1];
    kp.tmaO_ = build_nd_tma_descriptor(m.mDataTypeQ, &shape_o, &stride_o, &tile_o, p.o, true, false)?;

    kp.ptrCumSeqLensQ = p.cum_seq_lens_q;
    kp.ptrCumSeqLensKv = p.cum_seq_lens_kv;
    kp.ptrO = p.o;
    kp.ptrSeqLensKv = p.seq_lens_kv;
    // max(SMs, totalNumCtas) x stepQ; totalNumCtas is 0 without the multi-wave KV split.
    let partial_stats_buffer_size = i64::from(p.multi_processor_count * m.mStepQ);
    kp.ptrMultiCtasKvCounter = p.multi_ctas_kv_counter;
    kp.ptrPartialStats = p.multi_ctas_kv_scratch.cast();
    kp.ptrPartialO = kp
        .ptrPartialStats
        .wrapping_offset(partial_stats_buffer_size as isize)
        .cast();
    kp.ptrPageIdxKv = p.page_idx;
    kp.mScaleSfO = 1.0;
    // No window (FlashInfer's launcher passes window_left = window_right = -1: unbounded), no chunking
    // (mChunkedAttentionSize 0), not a sliding / chunked mask: mChunkedAttentionSizeLog2 stays 0.
    kp.mLeftSlidingWindow = -1;
    kp.mRightSlidingWindow = -1;
    check!(
        m.mMaskType != MASK_SLIDING_OR_CHUNKED_CAUSAL,
        "{}: sliding / chunked mask not supported",
        m.mFuncName
    );
    kp.mNumTokensPerPageLog2 = (TOKENS_PER_PAGE as f32).log2() as i32;
    kp.mMaxSeqLenQ = p.max_seq_len_q;
    kp.mMaxSeqLenKv = p.max_seq_len_kv;
    kp.mMaxNumCtasQ = max_num_ctas_q;
    kp.mMaxNumCtasKv = max_num_ctas_kv;
    kp.mMaxNumPagesPerSeqKv = p.max_num_pages_per_seq_kv;
    kp.mSumOfSeqLensQ = p.sum_of_seq_lens_q;
    kp.mSumOfSeqLensKv = 0;
    kp.mBatchSize = p.batch_size;
    kp.mNumHeadsQ = NUM_HEADS_Q;
    kp.mNumHeadsKv = NUM_HEADS_KV;
    kp.mNumHeadsQPerKv = NUM_HEADS_Q_PER_KV;
    kp.mNumHeadsQPerKvDivisor = FastModDivInt32::new(NUM_HEADS_Q_PER_KV);
    kp.mNumHiddenEltsO = i64::from(NUM_HEADS_Q * HEAD_DIM);
    kp.mNumTokensPerCtaQ = num_tokens_per_cta_q;
    kp.mOutputScale = 1.0;
    kp.mScaleSoftmaxLog2 = p.scale_softmax_log2;
    kp.mScaleSfKv = 1.0;
    kp.mUsesSharedPagedKvIdx = true;
    // run(): SageAttention overrides (null pointers; block sizes 0 -> log 0 for every shipped entry).
    for n in [
        m.mNumEltsPerSageAttnBlkQ,
        m.mNumEltsPerSageAttnBlkK,
        m.mNumEltsPerSageAttnBlkP,
        m.mNumEltsPerSageAttnBlkV,
    ] {
        check!(n == 0, "{}: SageAttention not supported", m.mFuncName);
    }
    Ok(kp)
}

// ---- Kernel selection (TllmGenFmhaKernel) ----------------------------------------------------------------------------

fn is_sm_compatible(gpu_sm: i32, kernel_sm: i32) -> bool {
    match gpu_sm {
        K_SM_103 => kernel_sm == K_SM_100F || kernel_sm == K_SM_103,
        K_SM_107 => kernel_sm == K_SM_100F || kernel_sm == K_SM_107,
        K_SM_100 => kernel_sm == K_SM_100F || kernel_sm == K_SM_100,
        _ => gpu_sm == kernel_sm,
    }
}

fn is_family_specific_sm_pair(a: i32, b: i32) -> bool {
    (a == K_SM_100F && (b == K_SM_100 || b == K_SM_103 || b == K_SM_107))
        || (b == K_SM_100F && (a == K_SM_100 || a == K_SM_103 || a == K_SM_107))
}

#[allow(clippy::too_many_arguments)]
fn hash_id(
    qkv_layout: i32,
    mask_type: i32,
    kernel_type: i32,
    scheduler: i32,
    multi_ctas_kv_mode: i32,
    head_dim_per_cta_v: i32,
    head_dim_qk: i32,
    head_dim_v: i32,
    tile_size_q: i32,
    tile_size_kv: i32,
    num_tokens_per_page: i32,
    dynamic_num_tokens_per_page: bool,
    reuse_smem_k_for_v: bool,
    uses_2cta_mma: bool,
    groups_tokens_heads_q: bool,
    sparse_mla_type: i32,
    skips_softmax: bool,
    bf16_q_fp8_kv_transform_mode: i32,
    uses_2q_sliding_window_kernel: bool,
    fp16_softmax: bool,
    uses_spcompress: bool,
    fuses_dsv4_inv_rope_fp8_quant: bool,
    uses_dsv4_ue8m0_scale_o: bool,
) -> Result<u64, String> {
    check!(
        (head_dim_per_cta_v >= 32)
            && (head_dim_qk >= 32)
            && (head_dim_v >= 32)
            && (head_dim_per_cta_v <= 1024)
            && (head_dim_qk <= 1024)
            && (head_dim_v <= 1024),
        "Expect (32 <= headDim <= 1024), got headDimPerCtaV={head_dim_per_cta_v}, headDimQk={head_dim_qk}, headDimV={head_dim_v}"
    );
    check!(
        num_tokens_per_page == 0 || (num_tokens_per_page & (num_tokens_per_page - 1)) == 0,
        "The numTokensPerPage must be 0 or power of 2."
    );
    check!(
        tile_size_q <= 128 && tile_size_kv <= 128,
        "The tileSizeQ and tileSizeKv must be <= 128."
    );
    check!(
        (tile_size_q & (tile_size_q - 1)) == 0 && (tile_size_kv & (tile_size_kv - 1)) == 0,
        "The tileSizeQ and tileSizeKv must be power of 2."
    );
    check!(
        tile_size_kv == 64 || tile_size_kv == 128,
        "The tileSizeKv must be 64 or 128."
    );
    check!(
        (0..=3).contains(&sparse_mla_type),
        "The sparse MLA type must fit in 2 bits."
    );
    check!(
        (0..=2).contains(&bf16_q_fp8_kv_transform_mode),
        "The BF16Q FP8KV transform mode must fit in 2 bits."
    );
    check!(
        !uses_dsv4_ue8m0_scale_o || fuses_dsv4_inv_rope_fp8_quant,
        "DSv4 UE8M0 output scales require the fused inverse-RoPE FP8 epilogue."
    );
    let ntpp_log2: u64 = if num_tokens_per_page == 0 {
        0
    } else {
        f64::from(num_tokens_per_page).log2() as u64
    };
    check!(
        (0..4).contains(&qkv_layout)
            && (0..8).contains(&mask_type)
            && (0..8).contains(&kernel_type)
            && (0..4).contains(&scheduler)
            && (0..4).contains(&multi_ctas_kv_mode)
            && (0..4).contains(&bf16_q_fp8_kv_transform_mode)
            && ntpp_log2 < 16,
        "Kernel attribute out of range for the hash key: qkvLayout={qkv_layout}, maskType={mask_type}, kernelType={kernel_type}, tileScheduler={scheduler}, multiCtasKvMode={multi_ctas_kv_mode}, bf16QFp8KvTransformMode={bf16_q_fp8_kv_transform_mode}, numTokensPerPage={num_tokens_per_page}"
    );
    let u = |v: i32| v as u64;
    let b = |v: bool| u64::from(v);
    Ok(u(qkv_layout)
        | (u(mask_type) << 2)
        | (u(kernel_type) << 5)
        | (u(scheduler) << 8)
        | (u(multi_ctas_kv_mode) << 10)
        | (u(head_dim_per_cta_v >> 3) << 12)
        | (u(head_dim_qk >> 3) << 20)
        | (u(head_dim_v >> 3) << 28)
        | (u(tile_size_kv >> 6) << 36)
        | (ntpp_log2 << 38)
        | ((f64::from(tile_size_q).log2() as u64) << 42)
        | (b(reuse_smem_k_for_v) << 45)
        | (b(uses_2cta_mma) << 46)
        | (u(sparse_mla_type) << 47)
        | (b(skips_softmax) << 49)
        | (b(dynamic_num_tokens_per_page) << 50)
        | (u(bf16_q_fp8_kv_transform_mode) << 51)
        | (b(groups_tokens_heads_q) << 53)
        | (b(uses_2q_sliding_window_kernel) << 54)
        | (b(fp16_softmax) << 55)
        | (b(uses_spcompress) << 56)
        | (b(fuses_dsv4_inv_rope_fp8_quant) << 57)
        | (b(uses_dsv4_ue8m0_scale_o) << 58))
}

fn bf16_q_fp8_kv_transform_mode(k_only: bool, separate: bool) -> Result<i32, String> {
    check!(
        !(k_only && separate),
        "BF16Q FP8KV transform mode cannot be both K-only and separate K/V."
    );
    Ok(if k_only {
        BF16_Q_K_ONLY
    } else if separate {
        BF16_Q_SEPARATE_KV
    } else {
        BF16_Q_FULL
    })
}

fn meta_hash(m: &Meta) -> Result<u64, String> {
    let is_2q_sliding =
        m.mKernelType == KERNEL_KEEPS_MMA_AB_FOR_GENERATION && m.mGroupsTokensHeadsQ && m.mStepQ == 2 * m.mTileSizeQ;
    let dynamic_ntpp = m.mNumTokensPerPage == K_DYNAMIC_NUM_TOKENS_PER_PAGE_KERNEL_KEY && !m.mFuncName.contains("P128");
    hash_id(
        m.mQkvLayout,
        m.mMaskType,
        m.mKernelType,
        m.mTileScheduler,
        m.mMultiCtasKvMode,
        m.mHeadDimPerCtaV,
        m.mHeadDimQk,
        m.mHeadDimV,
        m.mTileSizeQ,
        m.mTileSizeKv,
        m.mNumTokensPerPage,
        dynamic_ntpp,
        m.mReuseSmemKForV,
        m.m2CtaMma,
        m.mGroupsTokensHeadsQ,
        m.mSparseAttn,
        m.mSkipsSoftmaxWhenPossible,
        bf16_q_fp8_kv_transform_mode(m.mEnablesBf16QFp8KvKOnlyTransform, m.mSeparateTransformedKv)?,
        is_2q_sliding,
        m.mFp16Softmax,
        m.mUsesSpcompress,
        m.mFusesDsv4InvRopeFp8Quant,
        m.mUsesDsv4Ue8m0ScaleO,
    )
}

/// A loaded kernel of the table: its function in the device's context and its table index.
#[derive(Clone, Copy)]
struct KernelInfo {
    meta: usize,
    func: CUfunction,
}

/// TllmGenFmhaRunner(E4M3, E4M3, E4M3, BF16) of one device (getTllmFmhaKernels + preloadAllKernels).
pub(crate) struct Runner {
    sm: i32,
    metas: &'static [Meta],
    /// hash -> loaded kernel (every kernel of the table usable on this device; preloaded).
    functions: HashMap<u64, KernelInfo>,
}

// CUfunction handles of the device's context, immutable after construction.
unsafe impl Send for Runner {}
unsafe impl Sync for Runner {}

impl Runner {
    /// The runner of the current device (its context current): filters the table (loadKernels) and loads every
    /// kernel's cubin into the context with its function attributes (preloadAllKernels).
    pub(crate) fn new() -> Result<Runner, Error> {
        let metas: &'static [Meta] = METAS.as_ref().map_err(|e| e.clone())?;
        let mut dev: CUdevice = 0;
        // getSMVersion (cudaGetDevice + compute capability).
        cu_check(unsafe { cuCtxGetDevice(&mut dev) }, "cuCtxGetDevice")?;
        let (mut major, mut minor) = (0, 0);
        cu_check(
            unsafe { cuDeviceGetAttribute(&mut major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) },
            "cuDeviceGetAttribute",
        )?;
        cu_check(
            unsafe { cuDeviceGetAttribute(&mut minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) },
            "cuDeviceGetAttribute",
        )?;
        let sm = major * 10 + minor;
        check!(
            sm == K_SM_100 || sm == K_SM_103 || sm == K_SM_107,
            "Unsupported architecture"
        );
        // queryMaxDeviceSmemSize.
        let mut max_smem = 0;
        let attr = if cuda_version() >= 13040 && sm == K_SM_107 {
            CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK
        } else {
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
        };
        cu_check(
            unsafe { cuDeviceGetAttribute(&mut max_smem, attr, dev) },
            "cuDeviceGetAttribute",
        )?;
        let max_smem = max_smem as u32;
        // loadKernels.
        let mut map: HashMap<u64, usize> = HashMap::new();
        for (i, m) in metas.iter().enumerate() {
            if (m.mSharedMemBytes + K_STATIC_SMEM_RESERVE) as u32 > max_smem {
                continue;
            }
            if is_sm_compatible(sm, m.mSM)
                && m.mDataTypeQ == DTYPE_Q
                && m.mDataTypeK == DTYPE_K
                && m.mDataTypeV == DTYPE_V
                && m.mDataTypeO == DTYPE_OUT
                && m.mNumEltsPerSageAttnBlkQ == 0
                && m.mNumEltsPerSageAttnBlkK == 0
                && m.mNumEltsPerSageAttnBlkP == 0
                && m.mNumEltsPerSageAttnBlkV == 0
            {
                let h = meta_hash(m)?;
                if let Some(&j) = map.get(&h) {
                    let e = &metas[j];
                    check!(
                        is_family_specific_sm_pair(e.mSM, m.mSM),
                        "Hash conflicts exist between {} and {}.",
                        e.mFuncName,
                        m.mFuncName
                    );
                    if e.mSM == K_SM_100F {
                        map.insert(h, i);
                    }
                } else {
                    map.insert(h, i);
                }
            }
        }
        // preloadAllKernels: one module per kernel, loaded into the current context. On a failure the modules loaded
        // so far are unloaded (nothing is cached).
        let mut functions = HashMap::new();
        let mut modules: Vec<CUmodule> = Vec::new();
        let r = (|| -> Result<(), Error> {
            for (&h, &i) in &map {
                let m = &metas[i];
                let cubin =
                    crate::blobs::blob(&m.blob).ok_or_else(|| format!("No embedded cubin for {}", m.mFuncName))?;
                let mut module = std::ptr::null_mut();
                cu_check(
                    unsafe { cuModuleLoadData(&mut module, cubin.as_ptr().cast()) },
                    "cuModuleLoadData",
                )?;
                modules.push(module);
                let name = CString::new(m.mFuncName.as_str()).map_err(|e| e.to_string())?;
                let mut func = std::ptr::null_mut();
                cu_check(
                    unsafe { cuModuleGetFunction(&mut func, module, name.as_ptr()) },
                    "cuModuleGetFunction",
                )?;
                setup_kernel_smem(sm, func, m)?;
                functions.insert(h, KernelInfo { meta: i, func });
            }
            Ok(())
        })();
        if let Err(e) = r {
            for m in modules {
                unsafe { cuModuleUnload(m) };
            }
            return Err(e);
        }
        Ok(Runner { sm, metas, functions })
    }

    fn select_num_tokens_per_page(&self, s: &mut Sel) {
        // Paged KV, no sparse MLA, headDimQk == headDimV, 128 tokens per page >= the threshold: the dynamic key.
        const { assert!(TOKENS_PER_PAGE >= K_DYNAMIC_NUM_TOKENS_PER_PAGE_THRESHOLD) };
        s.dynamic_num_tokens_per_page = true;
        s.num_tokens_per_page = K_DYNAMIC_NUM_TOKENS_PER_PAGE_KERNEL_KEY;
    }

    fn hash_from(&self, s: &Sel) -> Result<u64, String> {
        hash_id(
            PAGED_KV,
            s.mask_type,
            s.kernel_type,
            s.tile_scheduler,
            s.multi_ctas_kv_mode,
            s.head_dim_per_cta_v,
            HEAD_DIM,
            HEAD_DIM,
            s.tile_size_q,
            s.tile_size_kv,
            s.num_tokens_per_page,
            s.dynamic_num_tokens_per_page,
            s.reuse_smem_k_for_v,
            s.uses_2cta_mma,
            s.groups_tokens_heads_q,
            0,
            s.skips_softmax_when_possible,
            s.bf16_q_fp8_kv_transform_mode,
            false,
            s.use_fp16_softmax,
            s.uses_spcompress,
            // mFusesDsv4InvRopeFp8Quant (and usesDsv4Ue8m0ScaleO = the same flag): no DSv4 epilogue.
            false,
            false,
        )
    }

    /// hasCgaSmemReductionKernel: the table has the selection's kernel with the CGA reduction.
    fn has_cga_smem_reduction_kernel(&self, s: &Sel) -> Result<bool, String> {
        let cga = Sel {
            multi_ctas_kv_mode: MODE_CGA_SMEM_REDUCTION,
            ..*s
        };
        Ok(self.functions.contains_key(&self.hash_from(&cga)?))
    }

    /// loadKernel: the preloaded kernel of the selection's hash.
    fn load_kernel(&self, s: &Sel) -> Result<(CUfunction, &'static Meta), String> {
        let h = self.hash_from(s)?;
        let Some(k) = self.functions.get(&h) else {
            return Err(format!(
                "Trtllm-gen kernels not found: qkvLayout={PAGED_KV}, maskType={}, kernelType={}, tileScheduler={}, multiCtasKvMode={}, headDimPerCtaV={}, headDimQk={HEAD_DIM}, headDimV={HEAD_DIM}, tileSizeQ={}, tileSizeKv={}, numTokensPerPage={}, dynamicNumTokensPerPage={}, reuseSmemKForV={}, uses2CtaMma={}, groupsTokensHeadsQ={}, sparseMlaType=0, skipsSoftmax={}, bf16QFp8KvTransformMode={}, fp16Softmax={}, usesSpcompress={}, fusesDsv4InvRopeFp8Quant=0, usesDsv4Ue8m0ScaleO=0",
                s.mask_type,
                s.kernel_type,
                s.tile_scheduler,
                s.multi_ctas_kv_mode,
                s.head_dim_per_cta_v,
                s.tile_size_q,
                s.tile_size_kv,
                s.num_tokens_per_page,
                u8::from(s.dynamic_num_tokens_per_page),
                u8::from(s.reuse_smem_k_for_v),
                u8::from(s.uses_2cta_mma),
                u8::from(s.groups_tokens_heads_q),
                u8::from(s.skips_softmax_when_possible),
                s.bf16_q_fp8_kv_transform_mode,
                u8::from(s.use_fp16_softmax),
                u8::from(s.uses_spcompress),
            ));
        };
        Ok((k.func, &self.metas[k.meta]))
    }

    /// computeCtaAndClusterConfig (not MLA: no 2-CTA MMA, no headDimV split; no sliding window).
    fn compute_cta(&self, p: &RunnerParams, m: &Meta, s: &mut Sel) -> Result<Cta, String> {
        s.select_new_kernel = false;
        let mut num_ctas_per_seq_q = (p.max_seq_len_q + m.mStepQ - 1) / m.mStepQ;
        if p.max_seq_len_q > 1 && p.kernel_type != KERNEL_CONTEXT {
            if !m.mGroupsTokensHeadsQ {
                num_ctas_per_seq_q = p.max_seq_len_q;
            } else {
                let num_tokens_per_cta_q = 1.max(m.mStepQ / NUM_HEADS_Q_PER_KV);
                num_ctas_per_seq_q = ceil_div(p.max_seq_len_q, num_tokens_per_cta_q);
            }
        }
        let num_heads_per_cta = if m.mGroupsHeadsQ {
            NUM_HEADS_Q_PER_KV.min(m.mStepQ)
        } else {
            1
        };
        let num_ctas_for_all_heads_q = NUM_HEADS_Q / num_heads_per_cta;
        check!(
            num_heads_per_cta * num_ctas_for_all_heads_q == NUM_HEADS_Q,
            "The numHeadsQ/numHeadsKv is not supported."
        );
        check!(
            m.mHeadDimV % s.head_dim_per_cta_v == 0,
            "The headDimPerCtaV is not supported."
        );
        let num_ctas_per_head_dim = m.mHeadDimV / s.head_dim_per_cta_v;
        let mut num_ctas_x = num_ctas_per_seq_q;
        let num_ctas_y = num_ctas_for_all_heads_q * num_ctas_per_head_dim;
        let num_ctas_z = p.batch_size;
        let mut num_ctas_per_seq_kv = 1;
        if s.multi_ctas_kv_mode != MODE_DISABLED {
            // No sparse MLA, causal mask (never sliding / chunked here): the window is maxSeqLenKv.
            let max_attention_window = p.max_seq_len_kv;
            let max_num_ctas_per_seq_kv = (max_attention_window + 2 * m.mStepKv - 1) / (2 * m.mStepKv);
            // The BF16-Q / FP8-KV separate-transform cap does not apply (E4M3 Q).
            let tuned = max_num_ctas_per_seq_kv;
            // One wave (the multi-wave rule is off: allowMultiWaveKvSplit = false).
            num_ctas_per_seq_kv = tuned.min(1.max(p.multi_processor_count / (num_ctas_x * num_ctas_y * num_ctas_z)));
            // Clamp >16 splits to 16 so small-batch long-KV decode keeps the CGA reduction (#6267): one-token decode
            // only (headDimV is 256), SwapsAb kernels, each CTA walking <= 4096 KV tokens, a CGA kernel present.
            if num_ctas_per_seq_kv > K_MAX_CGA_SMEM_REDUCTION_CTAS_PER_SEQ_KV
                && p.max_seq_len_q == 1
                && !s.force_gmem_reduction
                && s.kernel_type == KERNEL_SWAPS_MMA_AB_FOR_GENERATION
                && ceil_div(max_attention_window, K_MAX_CGA_SMEM_REDUCTION_CTAS_PER_SEQ_KV)
                    <= K_MAX_SEQ_LEN_KV_PER_CTA_FOR_CGA_CLAMP
                && (s.multi_ctas_kv_mode == MODE_CGA_SMEM_REDUCTION
                    || (s.multi_ctas_kv_mode == MODE_GMEM_REDUCTION && self.has_cga_smem_reduction_kernel(s)?))
            {
                num_ctas_per_seq_kv = K_MAX_CGA_SMEM_REDUCTION_CTAS_PER_SEQ_KV;
            }
            num_ctas_x *= num_ctas_per_seq_kv;
            if num_ctas_per_seq_kv <= 1 {
                s.multi_ctas_kv_mode = MODE_DISABLED;
                s.tile_scheduler = SCHEDULER_PERSISTENT;
                s.select_new_kernel = true;
            }
            // (The tileSizeKv-64 MLA branch does not apply.)
            if num_ctas_per_seq_kv > 1
                && num_ctas_per_seq_kv <= 16
                && s.kernel_type == KERNEL_SWAPS_MMA_AB_FOR_GENERATION
                && s.multi_ctas_kv_mode == MODE_GMEM_REDUCTION
                && !s.force_gmem_reduction
                && HEAD_DIM < 512
            {
                s.multi_ctas_kv_mode = MODE_CGA_SMEM_REDUCTION;
                s.select_new_kernel = true;
            }
        }
        let mut cluster_dim_x = if s.uses_2cta_mma { 2 } else { 1 };
        if s.multi_ctas_kv_mode == MODE_CGA_SMEM_REDUCTION {
            cluster_dim_x *= num_ctas_per_seq_kv;
        }
        Ok(Cta {
            max_num_ctas_q: num_ctas_per_seq_q,
            max_num_ctas_kv: num_ctas_per_seq_kv,
            num_ctas_x,
            num_ctas_y,
            num_ctas_z,
            cluster_dim_x,
        })
    }

    /// syncGqaGenerationTraitsForKernelHash (headDimV 256: the swapsMmaAb / full-V branch for every kernel type).
    fn sync_gqa_traits(&self, s: &mut Sel) {
        s.groups_tokens_heads_q = true;
        let enabled = s.multi_ctas_kv_mode != MODE_DISABLED;
        s.head_dim_per_cta_v = HEAD_DIM;
        if enabled && s.multi_ctas_kv_mode == MODE_GMEM_REDUCTION_WITH_SEPARATE_KERNEL {
            s.multi_ctas_kv_mode = MODE_GMEM_REDUCTION;
        }
    }

    /// selectTileSizeQForGqaGeneration: the kernel-timing model over tileSizeQ candidates (f32 arithmetic).
    fn select_tile_size_q(&self, p: &RunnerParams, s: &mut Sel) -> Result<(), String> {
        let mainloop = |t: i32| -> f32 {
            match t {
                128 => 2.2f64 as f32,
                64 => 1.68f64 as f32,
                32 => 1.48f64 as f32,
                16 => 1.2f64 as f32,
                _ => 1.0f64 as f32,
            }
        };
        let reduction = |t: i32| -> f32 {
            match t {
                128 => 1.32f64 as f32,
                64 => 1.2f64 as f32,
                32 => 1.08f64 as f32,
                16 => 1.03f64 as f32,
                _ => 1.0f64 as f32,
            }
        };
        // Not BF16-Q full transform: factor 1.
        let mainloop_factor = 1.0f32;
        let reduction_seq_len_factor = 128.0f32;
        let mut copy = *s;
        let (_, m) = self.load_kernel(&copy)?;
        let mut cta = self.compute_cta(p, m, &mut copy)?;
        if cta.num_ctas_x * cta.num_ctas_y * cta.num_ctas_z * 2 > p.multi_processor_count || copy.tile_size_q <= 8 {
            return Ok(());
        }
        let default_tile = copy.tile_size_q;
        let mut selected = copy.tile_size_q;
        let mut global = f32::MAX;
        for t in [128, 64, 32, 16, 8] {
            if t > default_tile || t < NUM_HEADS_Q_PER_KV {
                continue;
            }
            copy.tile_size_q = t;
            copy.kernel_type = if t >= 64 {
                KERNEL_KEEPS_MMA_AB_FOR_GENERATION
            } else {
                KERNEL_SWAPS_MMA_AB_FOR_GENERATION
            };
            self.sync_gqa_traits(&mut copy);
            let (_, m) = self.load_kernel(&copy)?;
            cta = self.compute_cta(p, m, &mut copy)?;
            let seq_len_per_cta_kv = ceil_div(ceil_div(p.max_seq_len_kv, m.mStepKv), cta.max_num_ctas_kv) * m.mStepKv;
            let mut time = mainloop_factor * mainloop(t) * seq_len_per_cta_kv as f32
                + reduction(t) * reduction_seq_len_factor * cta.max_num_ctas_kv as f32;
            let num_ctas = cta.num_ctas_x * cta.num_ctas_y * cta.num_ctas_z;
            let num_waves = ceil_div(num_ctas, p.multi_processor_count);
            time *= num_waves as f32;
            if time < global {
                global = time;
                selected = t;
            }
        }
        s.tile_size_q = selected;
        s.kernel_type = if selected >= 64 {
            KERNEL_KEEPS_MMA_AB_FOR_GENERATION
        } else {
            KERNEL_SWAPS_MMA_AB_FOR_GENERATION
        };
        self.sync_gqa_traits(s);
        Ok(())
    }

    /// selectGqGenerationKernel (Q and K both E4M3: tokens and heads grouped).
    fn select_gq_generation(&self, p: &RunnerParams, s: &mut Sel) -> Result<(), String> {
        s.groups_tokens_heads_q = true;
        let rows = NUM_HEADS_Q_PER_KV * p.max_seq_len_q;
        let (t, k) = if rows <= 8 {
            (8, KERNEL_SWAPS_MMA_AB_FOR_GENERATION)
        } else if rows <= 16 {
            (16, KERNEL_SWAPS_MMA_AB_FOR_GENERATION)
        } else if rows <= 32 {
            (32, KERNEL_SWAPS_MMA_AB_FOR_GENERATION)
        } else if rows <= 64 {
            (64, KERNEL_KEEPS_MMA_AB_FOR_GENERATION)
        } else {
            (128, KERNEL_KEEPS_MMA_AB_FOR_GENERATION)
        };
        s.tile_size_q = t;
        s.kernel_type = k;
        self.sync_gqa_traits(s);
        if p.max_seq_len_q > 1 {
            self.select_tile_size_q(p, s)?;
        }
        Ok(())
    }

    /// selectKernel (no MLA; headDimV 256; no sliding window or chunking).
    fn select_kernel(&self, p: &RunnerParams, s: &mut Sel) -> Result<(), String> {
        self.select_num_tokens_per_page(s);
        if p.kernel_type == KERNEL_GENERATION {
            self.select_gq_generation(p, s)?;
        }
        Ok(())
    }

    fn launch_config(&self, m: &Meta, cta: &Cta, p: &RunnerParams) -> LaunchConfig {
        let mut c = LaunchConfig::plain(
            [cta.num_ctas_x as u32, cta.num_ctas_y as u32, cta.num_ctas_z as u32],
            [m.mThreadsPerCTA as u32, 1, 1],
            m.mSharedMemBytes as u32,
            p.stream,
        );
        c.add(LaunchAttr::ClusterDim([cta.cluster_dim_x as u32, 1, 1]));
        c.add(LaunchAttr::ClusterSchedulingPolicy(if cta.cluster_dim_x > 1 {
            CU_CLUSTER_SCHEDULING_POLICY_SPREAD
        } else {
            CU_CLUSTER_SCHEDULING_POLICY_DEFAULT
        }));
        c.add(LaunchAttr::ProgrammaticStreamSerialization(p.enable_pdl));
        // appendOversizedSmemLaunchAttr.
        if cuda_version() >= 13040 && is_rubin_oversized(self.sm, m.mSharedMemBytes) {
            c.add(LaunchAttr::SharedMemoryMode(
                CU_SHARED_MEMORY_MODE_ALLOW_OVERSIZED_SHARED_MEMORY,
            ));
        }
        c
    }

    /// TllmGenFmhaKernel::run.
    pub(crate) fn run(&self, p: &RunnerParams) -> Result<(), Error> {
        let mut s = Sel::new(p);
        let mut cta = Cta::default();
        let mut func: CUfunction = std::ptr::null_mut();
        let mut meta: Option<&'static Meta> = None;
        for pass in 0..K_MAX_KERNEL_SELECTION_PASSES {
            self.select_kernel(p, &mut s)?;
            let (f, m) = self.load_kernel(&s)?;
            (func, meta) = (f, Some(m));
            cta = self.compute_cta(p, m, &mut s)?;
            if !s.select_new_kernel {
                break;
            }
            check!(
                pass + 1 < K_MAX_KERNEL_SELECTION_PASSES,
                "trtllm-gen kernel selection did not converge in {K_MAX_KERNEL_SELECTION_PASSES} passes."
            );
        }
        let mut m = meta.unwrap();
        let mut kp = set_kernel_params(p, m, cta.max_num_ctas_q, cta.max_num_ctas_kv)?;
        let mut cfg = self.launch_config(m, &cta, p);
        set_non_portable_cluster_if_needed(func, &cta)?;
        if s.multi_ctas_kv_mode == MODE_CGA_SMEM_REDUCTION {
            let mut max_active_clusters = 1;
            let cu = cfg.as_cu();
            cu_check(
                unsafe { cuOccupancyMaxActiveClusters(&mut max_active_clusters, func, &cu) },
                "cuOccupancyMaxActiveClusters",
            )?;
            if max_active_clusters * cta.cluster_dim_x < cta.num_ctas_x * cta.num_ctas_y * cta.num_ctas_z {
                s.force_gmem_reduction = true;
                s.multi_ctas_kv_mode = MODE_GMEM_REDUCTION;
                self.select_kernel(p, &mut s)?;
                let (f, mm) = self.load_kernel(&s)?;
                (func, m) = (f, mm);
                cta = self.compute_cta(p, m, &mut s)?;
                check!(
                    !s.select_new_kernel,
                    "trtllm-gen kernel selection did not converge after CgaSmemReduction fallback to GmemReduction."
                );
                kp = set_kernel_params(p, m, cta.max_num_ctas_q, cta.max_num_ctas_kv)?;
                cfg = self.launch_config(m, &cta, p);
                set_non_portable_cluster_if_needed(func, &cta)?;
            }
        }
        let mut params = [(&raw mut kp).cast::<c_void>()];
        cu_check(unsafe { launch_raw(func, &cfg, &mut params) }, "cuLaunchKernelEx")?;
        // runFmhaReduction returns unless m.mMultiCtasKvMode is GmemReductionWithSeparateKernel (excluded when the
        // table loads); ComputeLSEFromMD needs an lsePtr (never set).
        debug_assert!(m.mMultiCtasKvMode != MODE_GMEM_REDUCTION_WITH_SEPARATE_KERNEL);
        Ok(())
    }
}

fn is_rubin_oversized(sm: i32, smem: i32) -> bool {
    sm == K_SM_107 && (smem + K_STATIC_SMEM_RESERVE > K_RUBIN_LEGACY_SMEM_CAP)
}

/// setupKernelSmem.
fn setup_kernel_smem(sm: i32, func: CUfunction, m: &Meta) -> Result<(), Error> {
    if cuda_version() >= 13040 && is_rubin_oversized(sm, m.mSharedMemBytes) {
        return cu_check(
            unsafe {
                cuFuncSetAttribute(
                    func,
                    CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE,
                    CU_SHARED_MEMORY_MODE_ALLOW_OVERSIZED_SHARED_MEMORY,
                )
            },
            "cuFuncSetAttribute",
        );
    }
    if m.mSharedMemBytes >= K_SMEM_OPT_IN_THRESHOLD {
        cu_check(
            unsafe { cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, m.mSharedMemBytes) },
            "cuFuncSetAttribute",
        )?;
    }
    Ok(())
}

/// setNonPortableClusterIfNeeded: clusters above the portable 8 CTAs.
fn set_non_portable_cluster_if_needed(func: CUfunction, cta: &Cta) -> Result<(), Error> {
    if cta.cluster_dim_x > 8 {
        cu_check(
            unsafe { cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1) },
            "cuFuncSetAttribute",
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_mod_div_matches_libcudacxx() {
        // libcu++ signed constructor: d = 8 -> shift 2, multiplier ceil(2^34 / 8) = 2^31.
        let f = FastModDivInt32::new(8);
        assert_eq!((f.divisor, f.multiplier, f.add, f.shift), (8, 1 << 31, 0, 2));
        let f = FastModDivInt32::new(1);
        assert_eq!((f.divisor, f.multiplier, f.add, f.shift), (1, 1 << 31, 0, -1));
        let f = FastModDivInt32::new(3);
        assert_eq!((f.multiplier, f.shift), (((1u64 << 33) / 3 + 1) as u32, 1));
    }
}
