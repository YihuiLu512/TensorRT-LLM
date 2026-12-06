// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from trtllmGen_bmm_export/{Enums,BatchedGemmEnums,GemmOptions,GemmGatedActOptions,BatchedGemmOptions}.h,
// export headers distributed with FlashInfer 0.7.4's prebuilt cubins (flashinfer-cubin, batched-GEMM pack
// 8ee504560a86b6c72b8c941d3003e8fb1804b1b6/batched_gemm-fdba669-16ba8ed, https://github.com/flashinfer-ai/flashinfer;
// Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0): translated from C++ to Rust and modified (only
// the code paths this engine reaches).

//! trtllmGen_bmm_export: Enums.h, BatchedGemmEnums.h, GemmOptions.h, GemmGatedActOptions.h, BatchedGemmOptions.h.
//!
//! The checks are compiled with TLLM_GEN_EXPORT_INTERFACE: TLLM_CHECK_ERROR / TLLM_LOG_ERROR / TLLM_CHECK_WARNING /
//! TLLM_LOG_WARNING / TLLM_LOG_INFO all `return false` when they fire, so the code following an unconditional
//! TLLM_LOG_* (an `if (updateOptions) ... else return false` after a warning) is unreachable in this build and is not
//! repeated here. `mKernelTraits` (only written under updateOptions, never read by the export) is not mirrored.
use serde::{Deserialize, Deserializer};
use serde_json::Value;

use crate::trtllm::gen::{cenum, dtype_get_mma_kind, enum_from_json, CudaArch, Dtype, MmaKind, SfLayout, Sparsity};

cenum!(
    /// gemm::AllReduceAlgo.
    AllReduceAlgo: u32 { None = 0, OneShot = 1, TwoShot = 2 }
);
cenum!(
    /// gemm::MatrixLayout.
    MatrixLayout: i32 { MajorK = 0, MajorMn = 1, BlockMajorK = 2 }
);
cenum!(
    /// gemm::SplitK.
    SplitK: u32 { None = 0, Gmem = 1, Dsmem = 2 }
);
cenum!(
    /// gemm::BiasType.
    BiasType: u32 { None = 0, M = 1, N = 2, Mn = 3 }
);
cenum!(
    /// gemm::FusedBiasShuffleMode.
    FusedBiasShuffleMode: u32 { None = 0, Shuffle = 1, ReorderAndShuffle = 2 }
);
cenum!(
    /// gemm::EltwiseActType.
    EltwiseActType: i32 { None = 0, Gelu = 1, Relu2 = 2, Silu = 3 }
);
cenum!(
    /// gemm::TileScheduler.
    TileScheduler: i32 { Static = 0, Persistent = 1, StaticPersistent = 2, PersistentSm90 = 3 }
);
cenum!(
    /// gemm::SchedHostTask.
    SchedHostTask: i32 { SelfTask = 0, LoadA = 1, LoadB = 2, LoadSfA = 3, LoadSfB = 4 }
);
cenum!(
    /// gemm::CtaSwizzleType.
    CtaSwizzleType: u32 {
        RasterizeAlongM = 0, RasterizeAlongN = 1, ZigZagAlongM2 = 2, ZigZagAlongN2 = 3, ZigZagAlongM4 = 4,
        ZigZagAlongN4 = 5,
    }
);
cenum!(
    /// gemmGatedAct::GatedActType.
    GatedActType: i32 { SwiGlu = 0, GeGlu = 1, SiTuGlu = 2, None = 3, SwiGluStep = 4 }
);
cenum!(
    /// batchedGemm::RouteImpl.
    RouteImpl: i32 { NoRoute = 0, Ldgsts = 1, Tma = 2, LdgPlusSts = 3 }
);
cenum!(
    /// BatchedGemmOptions::BatchMode.
    BatchMode: i32 { BatchM = 0, BatchN = 1 }
);

/// isPersistentScheduler.
pub fn is_persistent_scheduler(s: TileScheduler) -> bool {
    matches!(
        s,
        TileScheduler::Persistent | TileScheduler::StaticPersistent | TileScheduler::PersistentSm90
    )
}

/// gemm::divUp.
#[inline]
pub fn div_up(a: i32, b: i32) -> i32 {
    (a + b - 1) / b
}

/// gemm::divUpMul.
#[inline]
pub fn div_up_mul(a: i32, b: i32) -> i32 {
    div_up(a, b) * b
}

/// getShuffleBlockSize.
pub fn get_shuffle_block_size(epilogue_tile_m: i32) -> i32 {
    let mut shuffle_block_size = 16;
    if epilogue_tile_m % 128 == 0 {
        shuffle_block_size = 32;
    }
    shuffle_block_size
}

/// A metainfo JSON value into a field (enums as numbers, bools as 0/1, std::optional as [v] / [] / null).
trait FromJson: Sized {
    fn from_json(v: &Value) -> Result<Self, String>;
}

impl FromJson for i32 {
    fn from_json(v: &Value) -> Result<Self, String> {
        v.as_i64()
            .and_then(|x| i32::try_from(x).ok())
            .ok_or_else(|| format!("not an int32: {v}"))
    }
}

impl FromJson for bool {
    fn from_json(v: &Value) -> Result<Self, String> {
        match v {
            Value::Bool(b) => Ok(*b),
            _ => v.as_i64().map(|x| x != 0).ok_or_else(|| format!("not a bool: {v}")),
        }
    }
}

impl FromJson for Vec<i32> {
    fn from_json(v: &Value) -> Result<Self, String> {
        v.as_array()
            .ok_or_else(|| format!("not an array: {v}"))?
            .iter()
            .map(i32::from_json)
            .collect()
    }
}

impl FromJson for Option<RouteImpl> {
    fn from_json(v: &Value) -> Result<Self, String> {
        match v {
            Value::Null => Ok(None),
            Value::Array(a) if a.is_empty() => Ok(None),
            Value::Array(a) if a.len() == 1 => Ok(Some(RouteImpl::from_json(&a[0])?)),
            _ => Err(format!("not an optional RouteImpl: {v}")),
        }
    }
}

macro_rules! enum_json {
    ($($t:ty),*) => {$(
        impl FromJson for $t {
            fn from_json(v: &Value) -> Result<Self, String> {
                <$t>::deserialize(v).map_err(|e| e.to_string())
            }
        }
    )*};
}
enum_json!(
    AllReduceAlgo,
    MatrixLayout,
    SplitK,
    BiasType,
    FusedBiasShuffleMode,
    EltwiseActType,
    TileScheduler,
    SchedHostTask,
    CtaSwizzleType,
    GatedActType,
    RouteImpl,
    BatchMode,
    Dtype,
    MmaKind,
    SfLayout,
    Sparsity
);

macro_rules! options_struct {
    ($($(#[$m:meta])* $f:ident : $t:ty = $json:literal, $def:expr;)*) => {
        /// BatchedGemmOptions (GemmOptions + GemmGatedActOptions + BatchedGemmOptions members, upstream defaults).
        #[derive(Clone, Debug, PartialEq)]
        pub struct BatchedGemmOptions {
            $($(#[$m])* pub $f: $t,)*
        }

        impl Default for BatchedGemmOptions {
            fn default() -> Self {
                BatchedGemmOptions { $($f: $def,)* }
            }
        }

        impl BatchedGemmOptions {
            /// JSON field names in declaration order (metainfo.json "mOptions" minus "mKernelTraits").
            pub const FIELDS: &'static [&'static str] = &[$($json),*];

            /// From a metainfo.json "mOptions" object: every member must be present, nothing else but mKernelTraits.
            pub fn from_json(v: &Value) -> Result<Self, String> {
                let obj = v.as_object().ok_or("mOptions is not an object")?;
                for k in obj.keys() {
                    if k != "mKernelTraits" && !Self::FIELDS.contains(&k.as_str()) {
                        return Err(format!("unknown option {k}"));
                    }
                }
                Ok(BatchedGemmOptions {
                    $($f: FromJson::from_json(obj.get($json).ok_or(concat!("missing option ", $json))?)
                        .map_err(|e| format!("{}: {e}", $json))?,)*
                })
            }
        }
    };
}

options_struct! {
    // GemmOptions
    all_reduce_algo: AllReduceAlgo = "mAllReduceAlgo", AllReduceAlgo::None;
    bias_dtype: Dtype = "mBiasDtype", Dtype::Fp32;
    bias_type: BiasType = "mBiasType", BiasType::None;
    block_k: i32 = "mBlockK", -1;
    clc_fast_drain: bool = "mClcFastDrain", true;
    cluster_dim_x: i32 = "mClusterDimX", 1;
    cluster_dim_y: i32 = "mClusterDimY", 1;
    cluster_dim_z: i32 = "mClusterDimZ", 1;
    cta_swizzle_type: CtaSwizzleType = "mCtaSwizzleType", CtaSwizzleType::RasterizeAlongM;
    dtype_acc: Dtype = "mDtypeAcc", Dtype::Fp32;
    dtype_a: Dtype = "mDtypeA", Dtype::Fp16;
    dtype_b: Dtype = "mDtypeB", Dtype::Void;
    dtype_c: Dtype = "mDtypeC", Dtype::Void;
    dtype_mma_a: Dtype = "mDtypeMmaA", Dtype::Void;
    dtype_mma_b: Dtype = "mDtypeMmaB", Dtype::Void;
    dtype_sf_c: Dtype = "mDtypeSfC", Dtype::Void;
    eltwise_act_type: EltwiseActType = "mEltwiseActType", EltwiseActType::None;
    enables_early_exit: bool = "mEnablesEarlyExit", false;
    enables_delayed_early_exit: bool = "mEnablesDelayedEarlyExit", false;
    epilogue_ldtm_dps: i32 = "mEpilogueLdtmDps", 16;
    epilogue_ldtm_bits: i32 = "mEpilogueLdtmBits", 256;
    epilogue_tile_m: i32 = "mEpilogueTileM", 128;
    epilogue_tile_n: i32 = "mEpilogueTileN", 32;
    fallback_cluster_dim_x: i32 = "mFallbackClusterDimX", 1;
    fallback_cluster_dim_y: i32 = "mFallbackClusterDimY", 1;
    fallback_cluster_dim_z: i32 = "mFallbackClusterDimZ", 1;
    fine_grained_consumer_a: bool = "mFineGrainedConsumerA", false;
    fine_grained_consumer_b: bool = "mFineGrainedConsumerB", false;
    fine_grained_force_valid: bool = "mFineGrainedForceValid", false;
    fine_grained_producer: bool = "mFineGrainedProducer", false;
    fused_bias_shuffle_mode: FusedBiasShuffleMode = "mFusedBiasShuffleMode", FusedBiasShuffleMode::None;
    fuse_load_sf_task: bool = "mFuseLoadSfTask", false;
    fuse_utccp_with_utcmma: bool = "mFuseUtccpWithUtcmma", false;
    grid_trigger_secondary_a: bool = "mGridTriggerSecondaryA", false;
    grid_trigger_secondary_b: bool = "mGridTriggerSecondaryB", false;
    grid_wait_for_primary_early_exit: bool = "mGridWaitForPrimaryEarlyExit", true;
    grid_wait_for_primary_a: bool = "mGridWaitForPrimaryA", true;
    grid_wait_for_primary_b: bool = "mGridWaitForPrimaryB", true;
    hoist_load_task_init: bool = "mHoistLoadTaskInit", true;
    hoist_mma_task_try_waits: bool = "mHoistMmaTaskTryWaits", false;
    k: i32 = "mK", 16 * 16;
    layout_a: MatrixLayout = "mLayoutA", MatrixLayout::MajorK;
    layout_b: MatrixLayout = "mLayoutB", MatrixLayout::MajorK;
    m: i32 = "mM", 128 * 2;
    mma_k: i32 = "mMmaK", 16;
    mma_kind: MmaKind = "mMmaKind", MmaKind::Auto;
    mma_m: i32 = "mMmaM", 64;
    mma_n: i32 = "mMmaN", 16;
    mma_tile_k: i32 = "mMmaTileK", 0;
    mock_all_reduce: bool = "mMockAllReduce", false;
    n: i32 = "mN", 64 * 4;
    num_epilogue_warps: i32 = "mNumEpilogueWarps", 4;
    num_regs_cast_a_warps: i32 = "mNumRegsCastAWarps", 0;
    num_regs_copy_sf_lds_sttm: i32 = "mNumRegsCopySfLdsSttm", 0;
    num_regs_copy_sparsity_info: i32 = "mNumRegsCopySparsityInfo", 0;
    num_regs_per_thread_epilogue_warp: i32 = "mNumRegsPerThreadEpilogueWarp", 0;
    num_regs_per_thread_non_epilogue_warp: i32 = "mNumRegsPerThreadNonEpilogueWarp", 0;
    num_slices_for_split_k: i32 = "mNumSlicesForSplitK", 1;
    num_stages_a: i32 = "mNumStagesA", 0;
    num_stages_b: i32 = "mNumStagesB", 0;
    num_stages_mma: i32 = "mNumStagesMma", 1;
    num_stages_mma_within_work_tile: i32 = "mNumStagesMmaWithinWorkTile", -1;
    num_stages_mma_across_work_tile: i32 = "mNumStagesMmaAcrossWorkTile", -1;
    num_stages_smem_sf_a: i32 = "mNumStagesSmemSfA", 0;
    num_stages_smem_sf_b: i32 = "mNumStagesSmemSfB", 0;
    num_stages_tmem_sf_a: i32 = "mNumStagesTmemSfA", 0;
    num_stages_tmem_sf_b: i32 = "mNumStagesTmemSfB", 0;
    num_stages_work_id: i32 = "mNumStagesWorkId", 3;
    output_debug_tensors: bool = "mOutputDebugTensors", false;
    patch_f2fp: bool = "mPatchF2fp", false;
    per_token_sf_dtype: Dtype = "mPerTokenSfDtype", Dtype::Void;
    sched_host_task: SchedHostTask = "mSchedHostTask", SchedHostTask::SelfTask;
    sf_block_size_a: i32 = "mSfBlockSizeA", -1;
    sf_block_size_b: i32 = "mSfBlockSizeB", -1;
    sf_block_size_c: i32 = "mSfBlockSizeC", -1;
    sf_layout_a: SfLayout = "mSfLayoutA", SfLayout::R128c4;
    sf_layout_b: SfLayout = "mSfLayoutB", SfLayout::R128c4;
    sf_layout_c: SfLayout = "mSfLayoutC", SfLayout::R128c4;
    sf_reshape_factor: i32 = "mSfReshapeFactor", 1;
    sparsity_a: Sparsity = "mSparsityA", Sparsity::Dense;
    split_k: SplitK = "mSplitK", SplitK::None;
    tile_k: i32 = "mTileK", 16;
    tile_m: i32 = "mTileM", 128;
    tile_n: i32 = "mTileN", 32;
    tile_scheduler: TileScheduler = "mTileScheduler", TileScheduler::Static;
    transpose_mma_output: bool = "mTransposeMmaOutput", false;
    use_customized_mma3x_nv_fp4: bool = "mUseCustomizedMma3xNvFp4", false;
    use_custom_mma_schedule: bool = "mUseCustomMmaSchedule", false;
    use_deep_seek_fp8: bool = "mUseDeepSeekFp8", false;
    use_flexible_cluster_dims: bool = "mUseFlexibleClusterDims", false;
    use_hoist_try_wait_for_custom_mma_schedule: bool = "mUseHoistTryWaitForCustomMmaSchedule", false;
    use_max_tmem_overlap: bool = "mUseMaxTmemOverlap", false;
    use_per_token_sf_a: bool = "mUsePerTokenSfA", false;
    use_per_token_sf_b: bool = "mUsePerTokenSfB", false;
    use_shuffled_matrix: bool = "mUseShuffledMatrix", false;
    use_tma_store: bool = "mUseTmaStore", true;
    use_two_tma_load_warps: bool = "mUseTwoTmaLoadWarps", false;
    use_two_mma_warps: bool = "mUseTwoMmaWarps", false;
    use_unroll_loop2x_for_mma: bool = "mUseUnrollLoop2xForMma", true;
    valid_m: i32 = "mValidM", -1;
    valid_n: i32 = "mValidN", -1;
    valid_k: i32 = "mValidK", -1;
    world_size: i32 = "mWorldSize", 1;
    // GemmGatedActOptions
    act_type: GatedActType = "mActType", GatedActType::SwiGlu;
    clamp_before_act: bool = "mClampBeforeAct", false;
    // BatchedGemmOptions
    batched_m: Vec<i32> = "mBatchedM", Vec::new();
    batched_n: Vec<i32> = "mBatchedN", Vec::new();
    batch_mode: BatchMode = "mBatchMode", BatchMode::BatchM;
    batch_stride_in_tokens: i32 = "mBatchStrideInTokens", -1;
    fused_act: bool = "mFusedAct", false;
    grid_wait_for_primary_routing: bool = "mGridWaitForPrimaryRouting", true;
    is_static_batch: bool = "mIsStaticBatch", true;
    is_uniform_num_tokens_per_batch: bool = "mIsUniformNumTokensPerBatch", false;
    /// No default member initializer upstream (indeterminate in a default-constructed object); 0 here.
    num_batches: i32 = "mNumBatches", 0;
    num_regs_per_thread_load_a: i32 = "mNumRegsPerThreadLoadA", 0;
    num_regs_per_thread_load_b: i32 = "mNumRegsPerThreadLoadB", 0;
    num_regs_per_thread_load_sf_a: i32 = "mNumRegsPerThreadLoadSfA", 0;
    num_regs_per_thread_load_sf_b: i32 = "mNumRegsPerThreadLoadSfB", 0;
    num_tokens: i32 = "mNumTokens", 32;
    num_warps_load_a: i32 = "mNumWarpsLoadA", 0;
    num_warps_load_b: i32 = "mNumWarpsLoadB", 0;
    num_warps_load_sf_a: i32 = "mNumWarpsLoadSfA", 0;
    num_warps_load_sf_b: i32 = "mNumWarpsLoadSfB", 0;
    route_impl: RouteImpl = "mRouteImpl", RouteImpl::NoRoute;
    route_sfs_impl: Option<RouteImpl> = "mRouteSfsImpl", None;
    prefetch_b: bool = "mPrefetchB", false;
    use_c_multi_cast: bool = "mUseCMultiCast", false;
    use_tma_oob_opt: bool = "mUseTmaOobOpt", false;
}

/// TLLM_CHECK_ERROR / TLLM_CHECK_WARNING in the export build: `return false` when `cond` does not hold.
macro_rules! check {
    ($cond:expr) => {
        if !($cond) {
            return false;
        }
    };
}

/// checkAndUpdateGemmOptions(options, cudaArch, tpGrpSize, updateOptions).
pub fn check_and_update_gemm_options(
    options: &mut BatchedGemmOptions,
    cuda_arch: CudaArch,
    tp_grp_size: i32,
    update_options: bool,
) -> bool {
    options.world_size = tp_grp_size;

    let is_blackwell = cuda_arch.is_blackwell();
    let is_rubin = cuda_arch == CudaArch::Sm107a;

    // If dtypeB is unspecified (Dtype::Void), assign to dtypeA.
    if options.dtype_b == Dtype::Void {
        if update_options {
            options.dtype_b = options.dtype_a;
        } else {
            return false;
        }
    }
    // If dtypeC is unspecified (Dtype::Void): TLLM_LOG_INFO.
    if options.dtype_c == Dtype::Void {
        return false;
    }

    if options.dtype_mma_a == Dtype::Void {
        if update_options {
            options.dtype_mma_a = options.dtype_a;
        } else {
            return false;
        }
    }
    if options.dtype_mma_b == Dtype::Void {
        if update_options {
            options.dtype_mma_b = options.dtype_b;
        } else {
            return false;
        }
    }

    // If validM/N/K is not specified, then assume the full range of the dimension is valid.
    if options.valid_m < 0 || options.valid_n < 0 || options.valid_k < 0 {
        if update_options {
            options.valid_m = if options.valid_m < 0 {
                options.m
            } else {
                options.valid_m
            };
            options.valid_n = if options.valid_n < 0 {
                options.n
            } else {
                options.valid_n
            };
            options.valid_k = if options.valid_k < 0 {
                options.k
            } else {
                options.valid_k
            };
        } else {
            return false;
        }
    }

    // It must not exceed the padded dimensions: TLLM_LOG_WARNING.
    if options.valid_m > options.m || options.valid_n > options.n || options.valid_k > options.k {
        return false;
    }

    // BlockMajorK layout does not support validM, validN, validK parameters
    if options.layout_a == MatrixLayout::BlockMajorK || options.layout_b == MatrixLayout::BlockMajorK {
        let has_valid_params = (options.valid_m != -1 && options.valid_m != options.m)
            || (options.valid_n != -1 && options.valid_n != options.n)
            || (options.valid_k != -1 && options.valid_k != options.k);
        check!(!has_valid_params);
    }

    // E2m1 x E4m3 JIT rejection: `#ifndef TLLM_GEN_EXPORT_INTERFACE`, compiled out of the export.

    // Check that the A cast is supported.
    check!(
        (options.dtype_a == options.dtype_mma_a)
            || ((options.dtype_a == Dtype::MxE2m1
                || options.dtype_a == Dtype::E2m1
                || options.dtype_a == Dtype::MxInt4)
                && options.dtype_mma_a == Dtype::Bfloat16)
            || (options.dtype_a == Dtype::E2m1 && options.dtype_mma_a == Dtype::E4m3)
    );

    // Check that the B cast is supported.
    check!(
        (options.dtype_b == options.dtype_mma_b)
            || (options.dtype_b == Dtype::E4m3 && options.dtype_mma_b == Dtype::MxE4m3)
    );

    if options.dtype_a != options.dtype_mma_a {
        check!(options.tile_m == 128);
    }

    if options.patch_f2fp {
        check!(options.dtype_a == Dtype::MxE2m1 && options.dtype_mma_a == Dtype::Bfloat16);
    }

    if !is_blackwell {
        check!(options.dtype_mma_a == options.dtype_mma_b);
    }

    // kind::f8f6f4
    if options.dtype_mma_a == Dtype::E4m3 || options.dtype_mma_a == Dtype::E2m1 {
        check!(options.dtype_mma_b == Dtype::E4m3 || options.dtype_mma_b == Dtype::E2m1);
    }

    // kind::mxf8f6f4
    if options.dtype_mma_a == Dtype::MxE4m3 || options.dtype_mma_a == Dtype::MxE2m1 {
        check!(options.dtype_mma_b == Dtype::MxE4m3 || options.dtype_mma_b == Dtype::MxE2m1);
    }
    if options.dtype_mma_b == Dtype::MxE4m3 || options.dtype_mma_b == Dtype::MxE2m1 {
        check!(options.dtype_mma_a == Dtype::MxE4m3 || options.dtype_mma_a == Dtype::MxE2m1);
    }

    // kind::f16
    if options.dtype_mma_a == Dtype::Fp16 || options.dtype_mma_a == Dtype::Bfloat16 {
        check!(options.dtype_mma_b == options.dtype_mma_a);
    }

    // When one of the inputs needs to be cast, we must use two load warps: TLLM_LOG_WARNING.
    if (options.dtype_mma_a != options.dtype_a || options.dtype_mma_b != options.dtype_b)
        && !options.use_two_tma_load_warps
    {
        return false;
    }

    if options.dtype_a != options.dtype_b {
        check!(options.use_two_tma_load_warps);
    }

    // Number of stages.
    {
        // If updateOptions is false, all the numStages parameters must be set.
        if !update_options
            && (options.num_stages_a == 0
                || options.num_stages_b == 0
                || options.num_stages_smem_sf_a == 0
                || options.num_stages_smem_sf_b == 0
                || options.num_stages_tmem_sf_a == 0
                || options.num_stages_tmem_sf_b == 0)
        {
            return false;
        }

        // Defaults for numStagesA/B (each branch is a TLLM_LOG_WARNING).
        if (options.num_stages_a == 0 && options.num_stages_b == 0)
            || options.num_stages_b == 0
            || options.num_stages_a == 0
        {
            return false;
        }

        // Defaults for numStagesSmemSfA/B (each branch is a TLLM_LOG_WARNING).
        if (options.num_stages_smem_sf_a == 0 && options.num_stages_smem_sf_b == 0)
            || options.num_stages_smem_sf_b == 0
            || options.num_stages_smem_sf_a == 0
        {
            return false;
        }

        // If fusedUtccpWithUtcmma is used, numStagesTmemSf for UTCCP-copyable layouts must be 1 (TLLM_LOG_WARNING).
        if options.fuse_utccp_with_utcmma {
            if options.sf_layout_a.can_use_utccp() && options.num_stages_tmem_sf_a != 1 {
                return false;
            }
            if options.sf_layout_b.can_use_utccp() && options.num_stages_tmem_sf_b != 1 {
                return false;
            }
        }

        // numStagesTmemSfA / B defaults (TLLM_LOG_WARNING).
        if options.num_stages_tmem_sf_a == 0 {
            return false;
        }
        if options.num_stages_tmem_sf_b == 0 {
            return false;
        }

        // Check that the numbers of stages are valid.
        if !options.use_two_tma_load_warps {
            check!(options.num_stages_a == options.num_stages_b);
        }
        if options.sf_layout_a.can_use_utccp() && options.sf_layout_b.can_use_utccp() {
            check!(options.num_stages_smem_sf_a == options.num_stages_smem_sf_b);
            check!(options.num_stages_tmem_sf_a == options.num_stages_tmem_sf_b);
        }
    }

    // Get the mma kind for the input types.
    if options.mma_kind == MmaKind::Auto {
        if update_options {
            options.mma_kind = dtype_get_mma_kind(options.dtype_mma_a, options.dtype_mma_b);
        } else {
            return false;
        }
    }

    // Check that the sparsity mode of A is supported, and compatible with the MMA kind.
    match options.sparsity_a {
        Sparsity::Dense => {}
        Sparsity::Any12 => return false,
        Sparsity::Any24 => {
            let is_supported_2_4 = options.mma_kind == MmaKind::Fp8Fp6Fp4 || options.mma_kind == MmaKind::MxFp8Fp6Fp4;
            check!(is_supported_2_4);
        }
        Sparsity::Pairwise48 => {
            check!(options.mma_kind == MmaKind::MxFp4NvFp4);
        }
    }

    let is_sparse_a = options.sparsity_a.is_sparse();

    if is_sparse_a {
        check!(is_blackwell);
        check!(options
            .sparsity_a
            .num_bytes_info(options.tile_k as usize)
            .is_multiple_of(16));
        check!(options.dtype_a == options.dtype_mma_a);
        check!(!options.use_deep_seek_fp8);
        // FineGrained + sparsity is not supported.
        check!(!options.fine_grained_consumer_a);
    }

    if options.mma_kind == MmaKind::Fp8Fp6Fp4 {
        let mut mma_k = if is_sparse_a { 64 } else { 32 };
        // SM107 supports 2x-mmaK for FP8.
        if options.mma_k == (if is_sparse_a { 128 } else { 64 }) {
            check!(is_rubin);
            check!(options.mma_m % 128 == 0);
            mma_k = if is_sparse_a { 128 } else { 64 };
        }
        if options.mma_k != mma_k {
            // TLLM_LOG_WARNING.
            return false;
        }
    }

    // Check LDTM shape.
    if is_blackwell {
        check!(
            (options.epilogue_ldtm_dps == 16 && options.epilogue_ldtm_bits == 256)
                || (options.epilogue_ldtm_dps == 32 && options.epilogue_ldtm_bits == 32)
        );
        if options.epilogue_tile_m == 64 {
            check!(options.epilogue_ldtm_dps == 16);
        }
        if options.transpose_mma_output {
            check!(options.epilogue_ldtm_dps == 16 && options.epilogue_ldtm_bits == 256);
        }
    } else {
        check!(options.epilogue_ldtm_dps == 16 && options.epilogue_ldtm_bits == 256);
    }

    // Constraints for NvFp4, MxFp8, and MxFp4.
    if (options.mma_kind == MmaKind::MxFp4NvFp4
        || options.mma_kind == MmaKind::MxFp8Fp6Fp4
        || options.dtype_c == Dtype::MxE4m3)
        && options.mma_m != 128
    {
        if options.cluster_dim_x == 1 {
            // TLLM_LOG_WARNING.
            return false;
        } else {
            check!(options.mma_m == 256 && options.tile_m == 128);
        }
    }
    if options.mma_tile_k == 0 {
        options.mma_tile_k = options.tile_k;
    } else if options.mma_tile_k != options.tile_k {
        check!(options.use_customized_mma3x_nv_fp4);
    }
    if options.mma_kind == MmaKind::MxFp4NvFp4 || options.mma_kind == MmaKind::MxFp8Fp6Fp4 {
        check!(is_blackwell);

        let mut mma_k = if is_sparse_a { 64 } else { 32 };
        if options.mma_kind == MmaKind::MxFp4NvFp4 {
            mma_k = if is_sparse_a { 128 } else { 64 };
            // SM107 supports 2x-mmaK for FP4.
            if options.mma_k == 128 && !is_sparse_a {
                check!(is_rubin);
                check!(options.tile_n == options.mma_n);
                mma_k = 128;
            }
            if options.mma_k == 96 && !is_sparse_a {
                mma_k = 96;
            }
        }
        // SM107 supports 2x-mmaK for MxFP8.
        if options.mma_kind == MmaKind::MxFp8Fp6Fp4 && options.mma_k == (if is_sparse_a { 128 } else { 64 }) {
            check!(is_rubin);
            mma_k = if is_sparse_a { 128 } else { 64 };
        }
        if options.mma_k != mma_k {
            // TLLM_LOG_WARNING.
            return false;
        }

        // The MMA N may only be smaller than 64 if it is equal to the tile N.
        check!(options.mma_n >= 64 || options.mma_n == options.tile_n);
    }

    if options.use_customized_mma3x_nv_fp4 {
        check!(options.mma_kind == MmaKind::MxFp4NvFp4);
        check!(options.mma_tile_k == 192);
        check!(options.mma_k == 96);
        check!(options.tile_k == 256);
        check!(options.use_max_tmem_overlap);
    }

    // SF block size for A (each fix-up is a TLLM_LOG_WARNING).
    if options.dtype_a == Dtype::E2m1 && options.dtype_b == Dtype::E4m3 {
        if !(options.sf_block_size_a == 16 || options.sf_block_size_a == 32) {
            return false;
        }
    } else if options.dtype_a == Dtype::E2m1 {
        if !((options.sf_block_size_a == 16 && !is_sparse_a) || (options.sf_block_size_a == 32 && is_sparse_a)) {
            return false;
        }
    } else if options.dtype_a == Dtype::MxE2m1 || options.dtype_a == Dtype::MxE4m3 || options.dtype_a == Dtype::MxInt4 {
        if !((options.sf_block_size_a == 32 && !is_sparse_a) || (options.sf_block_size_a == 64 && is_sparse_a)) {
            return false;
        }
    } else if options.sf_block_size_a > 0 {
        return false;
    }
    // SF block size for B.
    if options.dtype_b == Dtype::E2m1 {
        if !((options.sf_block_size_b == 16 && !is_sparse_a) || (options.sf_block_size_b == 32 && is_sparse_a)) {
            return false;
        }
    } else if options.dtype_b == Dtype::MxE2m1
        || options.dtype_b == Dtype::MxE4m3
        || (options.dtype_b == Dtype::E4m3 && options.dtype_mma_b == Dtype::MxE4m3)
    {
        if !((options.sf_block_size_b == 32 && !is_sparse_a) || (options.sf_block_size_b == 64 && is_sparse_a)) {
            return false;
        }
    } else if options.sf_block_size_b > 0 {
        return false;
    }
    // SF block size for C.
    if options.dtype_c == Dtype::E2m1 {
        if !(options.sf_block_size_c == 16 || options.sf_block_size_c == 32) {
            return false;
        }
    } else if options.dtype_c == Dtype::MxE2m1 || options.dtype_c == Dtype::MxE4m3 {
        if !(options.sf_block_size_c == 32 || options.sf_block_size_c == 64) {
            return false;
        }
    } else if options.sf_block_size_c > 0 {
        return false;
    }

    if options.dtype_a.is_block_fmt() {
        let sf_a_tile_k = 4;
        let num_elts_per_sf_a = options.sf_block_size_a;
        check!(options.tile_k % (sf_a_tile_k * num_elts_per_sf_a) == 0);
        let num_elts_per_sf_a_in_k = div_up(options.k, num_elts_per_sf_a);
        check!(num_elts_per_sf_a_in_k % sf_a_tile_k == 0);
    }
    if options.dtype_b.is_block_fmt() {
        check!(
            options.sf_layout_b == SfLayout::R128c4
                || options.sf_layout_b == SfLayout::R8c4
                || options.sf_layout_b == SfLayout::Linear
        );

        // TileN must be a multiple of the number of rows per SF tile.
        let num_sf_tile_rows_b = if options.sf_layout_b == SfLayout::R128c4 {
            128
        } else {
            8
        };
        check!(options.tile_n % num_sf_tile_rows_b == 0);

        let num_elts_per_sf_b = options.sf_block_size_b;
        check!(options.tile_k % (4 * num_elts_per_sf_b) == 0);
        let num_elts_per_sf_b_in_k = options.k / num_elts_per_sf_b;
        check!(num_elts_per_sf_b_in_k % 4 == 0);
    }

    let mut pad_multiplier_a = 1i32;
    let mut pad_multiplier_b = 1i32;
    if options.mma_kind == MmaKind::MxFp8Fp6Fp4 {
        if options.dtype_a == Dtype::MxE2m1 {
            pad_multiplier_a = 2;
        }
        if options.dtype_b == Dtype::MxE2m1 {
            pad_multiplier_b = 2;
        }
    }
    check!((pad_multiplier_a * options.dtype_a.num_bits() * options.k / 8) % 16 == 0);
    check!((pad_multiplier_b * options.dtype_b.num_bits() * options.k / 8) % 16 == 0);

    // Auto-deduce the dtype of the block scaling factors of C, or validate the user's choice.
    if options.dtype_c.is_block_fmt() {
        let default_dtype_sf_c = options.dtype_c.block_sf_type();
        if options.dtype_sf_c == Dtype::Void {
            if update_options {
                options.dtype_sf_c = default_dtype_sf_c;
            } else {
                return false;
            }
        } else {
            check!(
                options.dtype_sf_c == default_dtype_sf_c
                    || options.dtype_sf_c == Dtype::Fp32
                    || options.dtype_sf_c == Dtype::Bfloat16
            );
        }
    } else if options.dtype_sf_c != Dtype::Void {
        // TLLM_LOG_WARNING.
        return false;
    }

    if options.dtype_c.is_block_fmt() {
        check!(is_blackwell);

        check!(
            options.sf_layout_c == SfLayout::R128c4
                || options.sf_layout_c == SfLayout::R8c4
                || options.sf_layout_c == SfLayout::Linear
        );
        if !options.transpose_mma_output {
            check!(options.epilogue_tile_n % options.sf_block_size_c == 0);
        }
        if options.sf_layout_c != SfLayout::Linear {
            let num_sf_tile_rows_c = if options.sf_layout_c == SfLayout::R128c4 {
                128
            } else {
                8
            };
            let tile_token_dim = if options.transpose_mma_output {
                options.tile_n
            } else {
                options.tile_m
            };
            check!(tile_token_dim % num_sf_tile_rows_c == 0);
        }

        let num_elts_per_sf_c = options.sf_block_size_c;
        let hidden_dim = if options.transpose_mma_output {
            options.m
        } else {
            options.n
        };
        let hidden_granularity = 4 * num_elts_per_sf_c;
        check!(hidden_dim % hidden_granularity == 0);
        let valid_hidden_dim = if options.transpose_mma_output {
            options.valid_m
        } else {
            options.valid_n
        };
        check!(valid_hidden_dim % num_elts_per_sf_c == 0);
        check!(!options.transpose_mma_output || options.use_shuffled_matrix);
    }

    // Epilogue tile sizes (each fix-up is a TLLM_LOG_WARNING).
    if options.tile_m % options.epilogue_tile_m != 0 {
        return false;
    }
    if options.tile_n % options.epilogue_tile_n != 0 {
        return false;
    }
    if !is_blackwell && (options.epilogue_tile_m != options.tile_m || options.epilogue_tile_n != options.tile_n) {
        return false;
    }
    if options.mma_m == 128 && options.epilogue_tile_m != options.tile_m {
        return false;
    }

    check!(options.m > 0 && options.n > 0 && options.k > 0);
    check!(options.num_slices_for_split_k > 0);

    if options.use_shuffled_matrix {
        let shuffle_block_size = get_shuffle_block_size(options.epilogue_tile_m);
        check!(options.m % shuffle_block_size == 0 && options.valid_m % shuffle_block_size == 0);
    }

    check!(options.mma_m / (if options.cluster_dim_x > 1 { 2 } else { 1 }) <= options.epilogue_tile_m);

    if options.cluster_dim_x >= 2 {
        check!(options.mma_m == 256);
        check!(options.mma_n % 16 == 0);
    }

    check!(options.tile_m % options.epilogue_tile_m == 0 && options.tile_n % options.epilogue_tile_n == 0);
    check!(
        (options.cluster_dim_x == 1 || options.cluster_dim_x == 2 || options.cluster_dim_x == 4)
            && (options.cluster_dim_y == 1 || options.cluster_dim_y == 2 || options.cluster_dim_y == 4)
    );
    check!(options.cluster_dim_z == 1 || options.num_slices_for_split_k > 1);
    check!(options.tile_m <= 128);

    if options.cluster_dim_y > 1 {
        check!(options.cluster_dim_x >= 2);
    }

    if options.cluster_dim_x > 2 || options.cluster_dim_y > 1 {
        check!(options.use_two_tma_load_warps);
        check!(options.cluster_dim_z == 1);
    }

    if options.use_flexible_cluster_dims {
        check!(options.cluster_dim_x >= 2 && options.fallback_cluster_dim_x >= 2);
        check!(options.fallback_cluster_dim_x > 0);
        check!(options.fallback_cluster_dim_y > 0);
        check!(options.cluster_dim_x % options.fallback_cluster_dim_x == 0);
        check!(options.cluster_dim_y % options.fallback_cluster_dim_y == 0);
    }

    if options.use_deep_seek_fp8 {
        check!(options.k % (options.num_slices_for_split_k * options.tile_k) == 0);
    }

    // Check all-reduce options.
    if options.all_reduce_algo == AllReduceAlgo::OneShot {
        // std::set lookup.
        let dtype_supported = [
            Dtype::UInt32,
            Dtype::Int32,
            Dtype::UInt64,
            Dtype::Fp32,
            Dtype::Fp16,
            Dtype::Bfloat16,
        ];
        check!(dtype_supported.contains(&options.dtype_c));
    } else if options.all_reduce_algo == AllReduceAlgo::TwoShot {
        check!(options.dtype_c == options.dtype_acc);
    }
    if options.all_reduce_algo != AllReduceAlgo::None {
        check!(options.use_tma_store);
    }

    if update_options {
        if options.num_slices_for_split_k == 1 {
            options.split_k = SplitK::None;
        } else if options.num_slices_for_split_k > 1 && options.cluster_dim_z == 1 {
            options.split_k = SplitK::Gmem;
        } else {
            options.split_k = SplitK::Dsmem;
        }
    }
    if options.split_k == SplitK::Gmem {
        check!((options.m * options.n) % 4 == 0);
    }

    if options.num_slices_for_split_k > 1
        && (options.epilogue_tile_m != options.tile_m || options.epilogue_tile_n != options.tile_n)
        && !options.use_deep_seek_fp8
    {
        // TLLM_LOG_WARNING.
        return false;
    }
    if options.split_k == SplitK::Dsmem {
        check!(options.cluster_dim_z == options.num_slices_for_split_k);
    }

    if options.use_shuffled_matrix && !options.transpose_mma_output {
        check!(!options.use_deep_seek_fp8);
        check!(options.epilogue_ldtm_bits == 32);
        check!(options.epilogue_ldtm_dps == 32);
        check!(options.use_tma_store);
        let min_epilogue_tile_n = get_shuffle_block_size(options.epilogue_tile_m);
        check!(options.epilogue_tile_n >= min_epilogue_tile_n);
    }

    // Maps numStagesMma to (stagesWithinWorkTile, stagesAcrossWorkTile) if not already set.
    if options.num_stages_mma_within_work_tile == -1 && options.num_stages_mma_across_work_tile == -1 {
        if update_options {
            options.num_stages_mma_across_work_tile = 2.min(options.num_stages_mma);
            options.num_stages_mma_within_work_tile = options.num_stages_mma / options.num_stages_mma_across_work_tile;
        } else {
            return false;
        }
    } else if options.num_stages_mma_within_work_tile == -1 {
        if update_options {
            options.num_stages_mma_within_work_tile = options.num_stages_mma / options.num_stages_mma_across_work_tile;
        } else {
            return false;
        }
    } else if options.num_stages_mma_across_work_tile == -1 {
        if update_options {
            options.num_stages_mma_across_work_tile = options.num_stages_mma / options.num_stages_mma_within_work_tile;
        } else {
            return false;
        }
    }
    check!(
        options.num_stages_mma_within_work_tile * options.num_stages_mma_across_work_tile == options.num_stages_mma
            && options.num_stages_mma_across_work_tile <= 2
    );
    check!(is_blackwell || options.num_stages_mma == 1);
    if !options.use_deep_seek_fp8 {
        check!(options.num_stages_mma_within_work_tile == 1);
        if options.num_stages_mma > 1 {
            check!(is_persistent_scheduler(options.tile_scheduler));
        }
    }
    if options.use_deep_seek_fp8 {
        check!(options.cluster_dim_x == 1);
    }
    if options.use_deep_seek_fp8 {
        check!(options.dtype_a == Dtype::E4m3 && options.dtype_b == Dtype::E4m3);

        check!(is_blackwell);
        check!(options.all_reduce_algo == AllReduceAlgo::None);

        check!(options.tile_k == 128);
        check!(options.k % options.tile_k == 0);
        let hidden_dim_per_output_tile = if options.transpose_mma_output {
            options.tile_m
        } else {
            options.tile_n
        };
        let hidden_dim_per_epilogue_tile = if options.transpose_mma_output {
            options.epilogue_tile_m
        } else {
            options.epilogue_tile_n
        };
        let hidden_dim_per_mma = if options.transpose_mma_output {
            options.mma_m
        } else {
            options.mma_n
        };
        check!(options.num_stages_mma_within_work_tile > 1);

        check!(options.k % 128 == 0 && options.valid_k % 128 == 0);

        check!((hidden_dim_per_output_tile / 2) % hidden_dim_per_epilogue_tile == 0);
        check!((hidden_dim_per_output_tile / 2) % hidden_dim_per_mma == 0);
    }

    check!(options.num_epilogue_warps == 4 || options.num_epilogue_warps == 8);

    // Number of iterations in K dimension after padding.
    let padded_k = div_up_mul(options.k, options.tile_k * options.num_slices_for_split_k);
    let per_cta_k = padded_k / options.num_slices_for_split_k;
    let padding_for_k = padded_k - options.k;
    let clamped_and_padded_per_cta_k = div_up_mul(per_cta_k - padding_for_k, options.tile_k);
    if options.use_unroll_loop2x_for_mma {
        let not_supported =
            (per_cta_k % (options.tile_k * 2) != 0) || (clamped_and_padded_per_cta_k % (options.tile_k * 2) != 0);
        if not_supported {
            // TLLM_LOG_WARNING.
            return false;
        }
    }
    if options.num_slices_for_split_k > 1 {
        check!(per_cta_k * (options.num_slices_for_split_k - 1) < options.k);
    }

    if options.sched_host_task != SchedHostTask::SelfTask {
        check!(is_persistent_scheduler(options.tile_scheduler));
    }

    if !is_blackwell && options.tile_scheduler == TileScheduler::Persistent {
        // TLLM_LOG_WARNING.
        return false;
    }

    if is_blackwell
        && !options.use_custom_mma_schedule
        && !options.use_deep_seek_fp8
        && is_persistent_scheduler(options.tile_scheduler)
    {
        if update_options {
            options.use_custom_mma_schedule = true;
        } else {
            check!(false);
        }
    }

    if options.enables_delayed_early_exit && options.enables_early_exit {
        // TLLM_LOG_WARNING.
        return false;
    }

    check!(options.grid_wait_for_primary_a || !options.grid_trigger_secondary_a);
    check!(options.grid_wait_for_primary_b || !options.grid_trigger_secondary_b);

    if options.per_token_sf_dtype == Dtype::Void {
        if options.use_per_token_sf_a && options.use_per_token_sf_b {
            options.per_token_sf_dtype = Dtype::Fp32;
        } else {
            options.per_token_sf_dtype = Dtype::Bfloat16;
        }
    }
    if options.use_per_token_sf_a || options.use_per_token_sf_b {
        check!(!options.use_deep_seek_fp8);
        check!(is_blackwell);
        if options.use_per_token_sf_a && options.use_per_token_sf_b {
            check!(options.dtype_a == Dtype::E4m3 && options.dtype_b == Dtype::E4m3);
            check!(
                options.dtype_c == Dtype::Fp32
                    || options.dtype_c == Dtype::Bfloat16
                    || options.dtype_c == Dtype::Fp16
                    || options.dtype_c == Dtype::E4m3
                    || options.dtype_c == Dtype::E2m1
            );
        }
        check!(
            options.per_token_sf_dtype == Dtype::Fp32
                || options.per_token_sf_dtype == Dtype::Bfloat16
                || options.per_token_sf_dtype == Dtype::Fp16
        );
    }

    check!((options.layout_a == MatrixLayout::MajorK) || (options.layout_b == MatrixLayout::MajorK));

    if options.layout_a != MatrixLayout::MajorK || options.layout_b != MatrixLayout::MajorK {
        check!(is_blackwell);
        check!(options.split_k == SplitK::None);
    }
    if options.layout_a == MatrixLayout::MajorMn {
        check!(options.dtype_a.num_bits() >= 8);
    }
    if options.layout_b == MatrixLayout::MajorMn {
        check!(options.dtype_b.num_bits() >= 8);
    }

    if options.layout_a == MatrixLayout::BlockMajorK || options.layout_b == MatrixLayout::BlockMajorK {
        let is_block_a = options.layout_a == MatrixLayout::BlockMajorK;

        let pad_multiplier = if is_block_a { pad_multiplier_a } else { pad_multiplier_b };
        let elem_size_in_bits = if is_block_a {
            options.dtype_a.num_bits()
        } else {
            options.dtype_b.num_bits()
        };
        let elems_in_128b = 128 * 8 / elem_size_in_bits;

        let nz_tile_k = options.tile_k >> i32::from(is_block_a && is_sparse_a);
        let smem_slices_per_tile = pad_multiplier * nz_tile_k / elems_in_128b;

        if smem_slices_per_tile > 2 {
            if options.block_k != elems_in_128b / pad_multiplier {
                // TLLM_LOG_WARNING.
                return false;
            }
        } else if options.block_k != elems_in_128b && options.block_k != elems_in_128b / pad_multiplier {
            // TLLM_LOG_WARNING.
            return false;
        }

        if options.block_k > options.tile_k {
            check!(options.block_k % options.tile_k == 0);
        } else if options.block_k < options.tile_k {
            check!(options.tile_k % options.block_k == 0);
        }
    }

    if options.fused_bias_shuffle_mode != FusedBiasShuffleMode::None {
        check!(options.use_shuffled_matrix);
        check!(options.bias_type == BiasType::Mn);
    }

    if options.bias_type != BiasType::None {
        check!(!options.use_deep_seek_fp8 || options.bias_type == BiasType::Mn);
        check!(!(options.use_per_token_sf_a && options.use_per_token_sf_b));
    }

    check!(
        options.bias_dtype == Dtype::Fp32 || options.bias_dtype == Dtype::Bfloat16 || options.bias_dtype == Dtype::Fp16
    );

    if options.use_max_tmem_overlap {
        check!(options.use_tma_store);
        check!(options.num_slices_for_split_k == 1);
        check!(!options.use_deep_seek_fp8);
    }

    if options.num_epilogue_warps > 4 {
        check!(options.use_tma_store);
        check!(options.num_slices_for_split_k == 1);
        check!(!options.use_deep_seek_fp8);

        let num_epilogue_wrp_grps = options.num_epilogue_warps / 4;
        check!(options.tile_n % (options.epilogue_tile_n * num_epilogue_wrp_grps) == 0);
    }

    if options.fine_grained_consumer_a {
        check!(options.dtype_a == options.dtype_mma_a);
        check!(!options.use_deep_seek_fp8);
        check!(pad_multiplier_a == 1);
    }
    if options.fine_grained_consumer_b {
        check!(options.dtype_b == options.dtype_mma_b);
        check!(!options.use_deep_seek_fp8);
        check!(pad_multiplier_b == 1);
    }
    if options.fine_grained_consumer_a || options.fine_grained_consumer_b {
        check!(options.use_two_tma_load_warps);
        check!(!options.grid_wait_for_primary_early_exit);
        check!(options.cluster_dim_x == 1 && options.cluster_dim_y == 1);
    }
    if options.fine_grained_force_valid {
        check!(options.dtype_c != Dtype::Fp32);
        check!(!options.use_deep_seek_fp8);
    }
    if options.fine_grained_producer {
        check!(options.use_tma_store);
        check!(options.fine_grained_force_valid);
        check!(!options.grid_trigger_secondary_a);
        check!(!options.grid_trigger_secondary_b);
        check!(!options.use_deep_seek_fp8);
    }

    // updateOptions: `options.mKernelTraits = KernelTraits(...)` (not mirrored, see the module doc).
    true
}

/// checkAndUpdateGemmGatedActOptions(options, cudaArch, updateOptions).
pub fn check_and_update_gemm_gated_act_options(
    options: &mut BatchedGemmOptions,
    cuda_arch: CudaArch,
    update_options: bool,
) -> bool {
    let is_valid = check_and_update_gemm_options(options, cuda_arch, 1, update_options);
    if !is_valid {
        return false;
    }

    if options.act_type == GatedActType::None {
        check!(false);
    }

    let hidden_size = if options.transpose_mma_output {
        options.m
    } else {
        options.n
    };
    let hidden_epilogue_tile_size = if options.transpose_mma_output {
        options.epilogue_tile_m
    } else {
        options.epilogue_tile_n
    };
    check!(hidden_size % 2 == 0);
    check!(!(options.transpose_mma_output && !options.use_shuffled_matrix));
    if options.use_tma_store {
        check!(hidden_epilogue_tile_size * options.dtype_c.num_bits() / 8 % 32 == 0);
    }
    if options.dtype_c == Dtype::E2m1 || options.dtype_c == Dtype::MxE4m3 {
        let out_hidden_size = (if options.transpose_mma_output {
            options.m
        } else {
            options.n
        }) / 2;
        let hidden_granularity = 4 * options.sf_block_size_c;
        check!(out_hidden_size % hidden_granularity == 0);
    }
    let valid_hidden_size = if options.transpose_mma_output {
        options.valid_m
    } else {
        options.valid_n
    };
    if options.use_deep_seek_fp8 {
        check!(hidden_size % 256 == 0 && valid_hidden_size % 256 == 0);
    }
    if options.use_shuffled_matrix {
        let shuffle_block_size = get_shuffle_block_size(options.epilogue_tile_m);
        check!(hidden_size % (2 * shuffle_block_size) == 0 && valid_hidden_size % (2 * shuffle_block_size) == 0);
    }
    if options.num_slices_for_split_k > 1 {
        check!(options.split_k == SplitK::Dsmem);
    }
    true
}

/// checkAndUpdateBatchedGemmOptions(options, cudaArch, worldSize, updateOptions).
pub fn check_and_update_batched_gemm_options(
    options: &mut BatchedGemmOptions,
    cuda_arch: CudaArch,
    world_size: i32,
    update_options: bool,
) -> bool {
    if options.use_tma_oob_opt && !options.use_two_tma_load_warps {
        if update_options {
            options.use_tma_oob_opt = false;
        } else if !options.use_two_tma_load_warps {
            check!(false);
            return false;
        }
    }
    let is_valid = if options.fused_act {
        check!(!options.use_c_multi_cast);
        check_and_update_gemm_gated_act_options(options, cuda_arch, update_options)
    } else {
        check!(options.fused_bias_shuffle_mode != FusedBiasShuffleMode::ReorderAndShuffle);
        check_and_update_gemm_options(options, cuda_arch, world_size, update_options)
    };

    if options.use_c_multi_cast {
        let use_block_scaling_out = options.dtype_c.is_block_fmt();
        check!(!use_block_scaling_out);
    }

    let batch_m = options.batch_mode == BatchMode::BatchM;
    if options.prefetch_b {
        check!(batch_m);
    }

    if update_options {
        if batch_m {
            if options.batched_m.is_empty() {
                options.batched_m.push(128);
                options.batched_m.push(256);
            }
            options.num_batches = options.batched_m.len() as i32;
        } else {
            if options.batched_n.is_empty() {
                options.batched_n.push(128);
                options.batched_n.push(256);
            }
            options.num_batches = options.batched_n.len() as i32;
        }
    }

    if batch_m {
        check!(!options.sparsity_a.is_sparse());
        check!(options.n > 0 && options.k > 0);
        check!(options.n >= options.tile_n);
        check!(options.n % options.tile_n == 0);
        check!(!options.transpose_mma_output);
    } else {
        check!(options.m > 0 && options.k > 0);
        check!(options.m >= options.tile_m);
        check!(options.m % options.tile_m == 0);
        check!(options.transpose_mma_output);
    }

    if options.use_deep_seek_fp8 {
        if batch_m {
            check!(options.n % 128 == 0 && options.valid_n % 128 == 0);
        } else {
            check!(options.m % 128 == 0 && options.valid_m % 128 == 0);
        }
        check!(options.k % 128 == 0 && options.valid_k % 128 == 0);
        check!(options.dtype_c != Dtype::E2m1 && options.dtype_a == Dtype::E4m3 && options.dtype_b == Dtype::E4m3);
    }

    match options.route_sfs_impl {
        Some(sfs) if sfs != options.route_impl => {
            check!((sfs == RouteImpl::Ldgsts || sfs == RouteImpl::LdgPlusSts) && options.route_impl == RouteImpl::Tma);
        }
        Some(_) => {}
        None => {
            if update_options {
                options.route_sfs_impl = Some(options.route_impl);
            } else {
                // TLLM_LOG_ERROR.
                return false;
            }
        }
    }

    check!(options.route_impl != RouteImpl::LdgPlusSts);
    if options.route_sfs_impl == Some(RouteImpl::LdgPlusSts) {
        check!(options.tile_k <= 512 && options.tile_k >= 128);
    }

    if batch_m {
        if options.dtype_a == Dtype::MxE2m1 && options.mma_kind == MmaKind::MxFp8Fp6Fp4 {
            check!(options.route_impl == RouteImpl::NoRoute);
        }
    } else if options.dtype_b == Dtype::MxE2m1 && options.mma_kind == MmaKind::MxFp8Fp6Fp4 {
        check!(options.route_impl == RouteImpl::NoRoute);
    }

    if options.sched_host_task != SchedHostTask::SelfTask && options.route_impl != RouteImpl::NoRoute {
        let fuse_with_routing_task = (batch_m
            && (options.sched_host_task == SchedHostTask::LoadA || options.sched_host_task == SchedHostTask::LoadSfA))
            || (!batch_m
                && (options.sched_host_task == SchedHostTask::LoadB
                    || options.sched_host_task == SchedHostTask::LoadSfB));
        check!(!fuse_with_routing_task);
    }

    check!(options.use_tma_store);

    if batch_m {
        check!(options.layout_a == MatrixLayout::MajorK);
    } else {
        check!(options.layout_b == MatrixLayout::MajorK);
    }

    // From here on mRouteSfsImpl has a value (set above or returned false); `.value()` cannot throw.
    let route_sfs_impl = options.route_sfs_impl.expect("mRouteSfsImpl set above");

    if options.mma_kind.is_block_fmt() && !options.use_deep_seek_fp8 {
        if options.route_impl != RouteImpl::NoRoute {
            if batch_m {
                check!(options.sf_layout_a == SfLayout::Linear);
            } else {
                check!(options.sf_layout_b == SfLayout::Linear || !options.dtype_b.is_block_fmt());
            }
        }
        if route_sfs_impl == RouteImpl::Tma && options.mma_kind.is_block_fmt() {
            let num_elts_per_sf_route = if batch_m {
                options.sf_block_size_a
            } else {
                options.sf_block_size_b
            };
            check!(options.tile_k % (num_elts_per_sf_route * 16) == 0);
        }
        if !batch_m || options.route_impl == RouteImpl::NoRoute {
            let is_supported_sf_layout_a = options.sf_layout_a == SfLayout::R128c4;
            check!(is_supported_sf_layout_a);
        }
    }

    if options.bias_type != BiasType::None {
        check!(
            options.bias_type == BiasType::Mn
                || (options.bias_type == BiasType::N && options.batch_mode == BatchMode::BatchM)
                || (options.bias_type == BiasType::M && options.batch_mode == BatchMode::BatchN)
        );
    }

    if options.route_impl == RouteImpl::Ldgsts && route_sfs_impl == RouteImpl::LdgPlusSts {
        check!(options.k % options.tile_k == 0);
    }
    if route_sfs_impl == RouteImpl::Ldgsts || route_sfs_impl == RouteImpl::LdgPlusSts {
        check!(options.k % options.tile_k == 0);
    }

    if options.fine_grained_consumer_a || options.fine_grained_consumer_b {
        check!(options.route_impl == RouteImpl::NoRoute);
        check!(!batch_m);
    }
    if options.fine_grained_force_valid {
        check!(!options.use_tma_oob_opt);
    }

    if options.is_uniform_num_tokens_per_batch {
        let batched = if batch_m {
            &options.batched_m
        } else {
            &options.batched_n
        };
        if batched.is_empty() {
            return false;
        }
        let first_value = batched[0];
        let is_uniform_num_tokens_per_batch = batched.iter().all(|&v| v == first_value);
        let tile_tokens_dim = if batch_m { options.tile_m } else { options.tile_n };
        check!(is_uniform_num_tokens_per_batch);
        check!(options.batch_stride_in_tokens >= 0);
        check!(
            options.batch_stride_in_tokens == 0
                || options.batch_stride_in_tokens == div_up_mul(first_value, tile_tokens_dim)
        );
        check!(!options.use_deep_seek_fp8);
        check!(!options.use_per_token_sf_a && !options.use_per_token_sf_b);
        check!(options.bias_type == BiasType::None);
        check!(options.route_impl == RouteImpl::NoRoute);
        check!(!options.fused_act);
        check!(!options.dtype_a.is_block_fmt() && !options.dtype_b.is_block_fmt() && !options.dtype_c.is_block_fmt());
    } else if options.batch_stride_in_tokens >= 0 {
        // TLLM_LOG_WARNING.
        return false;
    }
    is_valid
}

/// metainfo "mSm" ("gemm::SmVersion::Sm107a") -> CudaArch.
pub(crate) fn parse_sm(s: &str) -> Result<CudaArch, String> {
    match s.rsplit("::").next() {
        Some("Sm90a") => Ok(CudaArch::Sm90a),
        Some("Sm100a") => Ok(CudaArch::Sm100a),
        Some("Sm100f") => Ok(CudaArch::Sm100f),
        Some("Sm103a") => Ok(CudaArch::Sm103a),
        Some("Sm107a") => Ok(CudaArch::Sm107a),
        _ => Err(format!("unknown mSm {s}")),
    }
}
