// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from trtllmGen_gemm_export/GemmOptions.h, an export header distributed with FlashInfer 0.7.4's
// prebuilt cubins (flashinfer-cubin, https://github.com/flashinfer-ai/flashinfer; Copyright (c) 1993-2026 NVIDIA
// CORPORATION & AFFILIATES, Apache-2.0): translated from C++ to Rust and modified (only the code paths this engine
// reaches).

//! GemmOptions.h of the trtllm-gen dense GEMM export, as configured here (TLLM_GEN_EXPORT_INTERFACE,
//! TLLM_GEN_EXPORT_FLASHINFER, TLLM_ENABLE_CUDA, NDEBUG, no TLLM_GEN_DEBUG):
//! - `GemmOptions` / `GemmConfig` (deserialized from metainfo.json, i.e. meta/gemm/flashinferMetaInfo.h);
//! - `checkAndUpdateGemmOptions`. In the export build `printArgs` prints nothing (only with TLLM_GEN_DEBUG), and
//!   TLLM_CHECK_ERROR / TLLM_CHECK_WARNING / TLLM_LOG_WARNING / TLLM_LOG_INFO / TLLM_LOG_ERROR all `return false`
//!   without output. So every upstream "log, then update" sequence returns false at the log, and the update
//!   statements after it are dead code; they are omitted (each such place is marked "TLLM_LOG_*: returns false");
//! - getShuffleBlockSize / getShuffleIndices, getDoesScale*, getKernelDoesScaleC;
//! - loadCubinData (cubins from crate::blobs).
use std::ffi::{c_void, CString};

use serde::de::Error as _;
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};

use super::enums::*;
use crate::ffi::*;
use crate::trtllm::gen::{dtype_get_mma_kind, CudaArch, Dtype, MmaKind, SfLayout, Sparsity};
use crate::trtllm::Error;

/// gemm::KernelTraits. Every metainfo entry holds the default-constructed value (`/* mKernelTraits */ {}`), and the
/// only code that reads or builds one is checkAndUpdateGemmOptions with updateOptions = true (KernelTraits.h), which
/// nothing here calls (isValidConfig passes false). So it is kept as an empty placeholder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelTraits;

/// A value of one GemmOptions member as metainfo.py writes it (numbers for enums and bools).
trait FromJson: Sized {
    fn from_json(v: &Value) -> Result<Self, String>;
}

impl FromJson for i32 {
    fn from_json(v: &Value) -> Result<Self, String> {
        v.as_i64()
            .and_then(|x| i32::try_from(x).ok())
            .ok_or_else(|| format!("not an int: {v}"))
    }
}

impl FromJson for bool {
    fn from_json(v: &Value) -> Result<Self, String> {
        match v {
            Value::Bool(b) => Ok(*b),
            Value::Number(n) => n.as_i64().map(|x| x != 0).ok_or_else(|| format!("not a bool: {v}")),
            _ => Err(format!("not a bool: {v}")),
        }
    }
}

impl FromJson for KernelTraits {
    fn from_json(v: &Value) -> Result<Self, String> {
        match v {
            Value::Array(a) if a.is_empty() => Ok(KernelTraits),
            Value::Object(o) if o.is_empty() => Ok(KernelTraits),
            _ => Err(format!("KernelTraits other than {{}}: {v}")),
        }
    }
}

macro_rules! from_json_enum {
    ($($t:ty),*) => {$(
        impl FromJson for $t {
            fn from_json(v: &Value) -> Result<Self, String> {
                <$t>::deserialize(v).map_err(|e| e.to_string())
            }
        }
    )*};
}
from_json_enum!(
    AllReduceAlgo,
    Dtype,
    BiasType,
    CtaSwizzleType,
    EltwiseActType,
    FusedBiasShuffleMode,
    MatrixLayout,
    MmaKind,
    SchedHostTask,
    SfLayout,
    Sparsity,
    SplitK,
    TileScheduler
);

/// Declares GemmOptions: every member of the upstream struct in declaration order, with its default member
/// initializer and its metainfo key. Deserialization requires exactly these keys (the upstream aggregate initializer
/// sets every member).
macro_rules! gemm_options {
    ($($(#[$doc:meta])* $f:ident: $t:ty = $d:expr, $key:literal;)*) => {
        /// gemm::GemmOptions (the export build has no virtual destructor, so it is a plain aggregate).
        #[derive(Clone, Debug, PartialEq)]
        pub struct GemmOptions {
            $($(#[$doc])* pub $f: $t,)*
        }

        impl Default for GemmOptions {
            fn default() -> Self {
                GemmOptions { $($f: $d,)* }
            }
        }

        impl<'de> Deserialize<'de> for GemmOptions {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let mut m = Map::<String, Value>::deserialize(d)?;
                let o = GemmOptions {
                    $($f: {
                        let v = m.remove($key).ok_or_else(|| D::Error::custom(concat!("missing ", $key)))?;
                        <$t as FromJson>::from_json(&v).map_err(|e| D::Error::custom(format!("{}: {e}", $key)))?
                    },)*
                };
                if let Some(k) = m.keys().next() {
                    return Err(D::Error::custom(format!("unknown GemmOptions member {k}")));
                }
                Ok(o)
            }
        }
    };
}

gemm_options! {
    /// The all-reduce algorithm.
    all_reduce_algo: AllReduceAlgo = AllReduceAlgo::None, "mAllReduceAlgo";
    /// The data type of bias in global memory.
    bias_dtype: Dtype = Dtype::Fp32, "mBiasDtype";
    /// The type of bias.
    bias_type: BiasType = BiasType::None, "mBiasType";
    /// Block size in the K dimension.
    block_k: i32 = -1, "mBlockK";
    /// CLC fast drain for early exit.
    clc_fast_drain: bool = true, "mClcFastDrain";
    cluster_dim_x: i32 = 1, "mClusterDimX";
    cluster_dim_y: i32 = 1, "mClusterDimY";
    cluster_dim_z: i32 = 1, "mClusterDimZ";
    cta_swizzle_type: CtaSwizzleType = CtaSwizzleType::RasterizeAlongM, "mCtaSwizzleType";
    dtype_acc: Dtype = Dtype::Fp32, "mDtypeAcc";
    dtype_a: Dtype = Dtype::Fp16, "mDtypeA";
    dtype_b: Dtype = Dtype::Void, "mDtypeB";
    dtype_c: Dtype = Dtype::Void, "mDtypeC";
    dtype_mma_a: Dtype = Dtype::Void, "mDtypeMmaA";
    dtype_mma_b: Dtype = Dtype::Void, "mDtypeMmaB";
    dtype_sf_c: Dtype = Dtype::Void, "mDtypeSfC";
    eltwise_act_type: EltwiseActType = EltwiseActType::None, "mEltwiseActType";
    enables_early_exit: bool = false, "mEnablesEarlyExit";
    enables_delayed_early_exit: bool = false, "mEnablesDelayedEarlyExit";
    epilogue_ldtm_dps: i32 = 16, "mEpilogueLdtmDps";
    epilogue_ldtm_bits: i32 = 256, "mEpilogueLdtmBits";
    epilogue_tile_m: i32 = 128, "mEpilogueTileM";
    epilogue_tile_n: i32 = 32, "mEpilogueTileN";
    fallback_cluster_dim_x: i32 = 1, "mFallbackClusterDimX";
    fallback_cluster_dim_y: i32 = 1, "mFallbackClusterDimY";
    fallback_cluster_dim_z: i32 = 1, "mFallbackClusterDimZ";
    fused_bias_shuffle_mode: FusedBiasShuffleMode = FusedBiasShuffleMode::None, "mFusedBiasShuffleMode";
    fuse_load_sf_task: bool = false, "mFuseLoadSfTask";
    fuse_utccp_with_utcmma: bool = false, "mFuseUtccpWithUtcmma";
    grid_trigger_secondary_a: bool = false, "mGridTriggerSecondaryA";
    grid_trigger_secondary_b: bool = false, "mGridTriggerSecondaryB";
    grid_wait_for_primary_early_exit: bool = true, "mGridWaitForPrimaryEarlyExit";
    grid_wait_for_primary_a: bool = true, "mGridWaitForPrimaryA";
    grid_wait_for_primary_b: bool = true, "mGridWaitForPrimaryB";
    hoist_load_task_init: bool = true, "mHoistLoadTaskInit";
    hoist_mma_task_try_waits: bool = false, "mHoistMmaTaskTryWaits";
    /// The K dimension of GEMM.
    k: i32 = 16 * 16, "mK";
    kernel_traits: KernelTraits = KernelTraits, "mKernelTraits";
    layout_a: MatrixLayout = MatrixLayout::MajorK, "mLayoutA";
    layout_b: MatrixLayout = MatrixLayout::MajorK, "mLayoutB";
    /// The M dimension of GEMM.
    m: i32 = 128 * 2, "mM";
    mma_k: i32 = 16, "mMmaK";
    mma_kind: MmaKind = MmaKind::Auto, "mMmaKind";
    mma_m: i32 = 64, "mMmaM";
    mma_n: i32 = 16, "mMmaN";
    mma_tile_k: i32 = 0, "mMmaTileK";
    mock_all_reduce: bool = false, "mMockAllReduce";
    /// The N dimension of GEMM.
    n: i32 = 64 * 4, "mN";
    num_epilogue_warps: i32 = 4, "mNumEpilogueWarps";
    num_regs_cast_a_warps: i32 = 0, "mNumRegsCastAWarps";
    num_regs_copy_sf_lds_sttm: i32 = 0, "mNumRegsCopySfLdsSttm";
    num_regs_copy_sparsity_info: i32 = 0, "mNumRegsCopySparsityInfo";
    num_regs_per_thread_epilogue_warp: i32 = 0, "mNumRegsPerThreadEpilogueWarp";
    num_regs_per_thread_non_epilogue_warp: i32 = 0, "mNumRegsPerThreadNonEpilogueWarp";
    num_slices_for_split_k: i32 = 1, "mNumSlicesForSplitK";
    num_stages_a: i32 = 0, "mNumStagesA";
    num_stages_b: i32 = 0, "mNumStagesB";
    num_stages_mma: i32 = 1, "mNumStagesMma";
    num_stages_mma_within_work_tile: i32 = -1, "mNumStagesMmaWithinWorkTile";
    num_stages_mma_across_work_tile: i32 = -1, "mNumStagesMmaAcrossWorkTile";
    num_stages_smem_sf_a: i32 = 0, "mNumStagesSmemSfA";
    num_stages_smem_sf_b: i32 = 0, "mNumStagesSmemSfB";
    num_stages_tmem_sf_a: i32 = 0, "mNumStagesTmemSfA";
    num_stages_tmem_sf_b: i32 = 0, "mNumStagesTmemSfB";
    num_stages_work_id: i32 = 3, "mNumStagesWorkId";
    output_debug_tensors: bool = false, "mOutputDebugTensors";
    patch_f2fp: bool = false, "mPatchF2fp";
    per_token_sf_dtype: Dtype = Dtype::Void, "mPerTokenSfDtype";
    sched_host_task: SchedHostTask = SchedHostTask::SelfTask, "mSchedHostTask";
    sf_block_size_a: i32 = -1, "mSfBlockSizeA";
    sf_block_size_b: i32 = -1, "mSfBlockSizeB";
    sf_block_size_c: i32 = -1, "mSfBlockSizeC";
    sf_layout_a: SfLayout = SfLayout::R128c4, "mSfLayoutA";
    sf_layout_b: SfLayout = SfLayout::R128c4, "mSfLayoutB";
    sf_layout_c: SfLayout = SfLayout::R128c4, "mSfLayoutC";
    sf_reshape_factor: i32 = 1, "mSfReshapeFactor";
    sparsity_a: Sparsity = Sparsity::Dense, "mSparsityA";
    split_k: SplitK = SplitK::None, "mSplitK";
    tile_k: i32 = 16, "mTileK";
    tile_m: i32 = 128, "mTileM";
    tile_n: i32 = 32, "mTileN";
    tile_scheduler: TileScheduler = TileScheduler::Static, "mTileScheduler";
    transpose_mma_output: bool = false, "mTransposeMmaOutput";
    use_customized_mma_3x_nv_fp4: bool = false, "mUseCustomizedMma3xNvFp4";
    use_custom_mma_schedule: bool = false, "mUseCustomMmaSchedule";
    use_deep_seek_fp8: bool = false, "mUseDeepSeekFp8";
    use_flexible_cluster_dims: bool = false, "mUseFlexibleClusterDims";
    use_hoist_try_wait_for_custom_mma_schedule: bool = false, "mUseHoistTryWaitForCustomMmaSchedule";
    use_max_tmem_overlap: bool = false, "mUseMaxTmemOverlap";
    use_per_token_sf_a: bool = false, "mUsePerTokenSfA";
    use_per_token_sf_b: bool = false, "mUsePerTokenSfB";
    use_shuffled_matrix: bool = false, "mUseShuffledMatrix";
    use_tma_store: bool = true, "mUseTmaStore";
    use_two_tma_load_warps: bool = false, "mUseTwoTmaLoadWarps";
    use_two_mma_warps: bool = false, "mUseTwoMmaWarps";
    use_unroll_loop_2x_for_mma: bool = true, "mUseUnrollLoop2xForMma";
    valid_m: i32 = -1, "mValidM";
    valid_n: i32 = -1, "mValidN";
    valid_k: i32 = -1, "mValidK";
    /// World size for all-reduce.
    world_size: i32 = 1, "mWorldSize";
}

/// gemm::GemmConfig of the export build: the members metainfo carries for a cubin entry. mData / mSize (null / 0:
/// FlashInfer loads cubins by name), mExecPath, mCudaRunner and mGenCfg (null: JIT-only) are not mirrored.
#[derive(Clone, Debug)]
pub struct GemmConfig {
    pub shared_mem_size: i32,
    pub function_name: CString,
    pub num_threads_per_cta: i32,
    pub hash: String,
    pub gen_cfg_json_str: String,
    pub instance_idx: i32,
    pub options: GemmOptions,
    pub sm: CudaArch,
    /// The crate::blobs name of the cubin (metainfo.py: `fimoe/gemm/<FunctionName, first letter upper-cased>.cubin`).
    pub blob: String,
}

/// mSm as metainfo.py writes it: the qualified enumerator, e.g. "gemm::SmVersion::Sm107a" (SmVersion = tg::CudaArch).
fn cuda_arch_from_str(s: &str) -> Option<CudaArch> {
    Some(match s.rsplit("::").next()? {
        "Sm90a" => CudaArch::Sm90a,
        "Sm100a" => CudaArch::Sm100a,
        "Sm100f" => CudaArch::Sm100f,
        "Sm103a" => CudaArch::Sm103a,
        "Sm107a" => CudaArch::Sm107a,
        _ => return None,
    })
}

impl<'de> Deserialize<'de> for GemmConfig {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Raw {
            #[serde(rename = "mData")]
            data: Option<Value>,
            #[serde(rename = "mSize")]
            size: u32,
            #[serde(rename = "mSharedMemSize")]
            shared_mem_size: u32,
            #[serde(rename = "mFunctionName")]
            function_name: String,
            #[serde(rename = "mNumThreadsPerCTA")]
            num_threads_per_cta: u32,
            #[serde(rename = "mHash")]
            hash: Option<String>,
            #[serde(rename = "mGenCfgJsonStr")]
            gen_cfg_json_str: String,
            #[serde(rename = "mInstanceIdx")]
            instance_idx: i32,
            #[serde(rename = "mOptions")]
            options: GemmOptions,
            #[serde(rename = "mSm")]
            sm: String,
            blob: String,
        }
        let r = Raw::deserialize(d)?;
        if r.data.is_some() || r.size != 0 {
            return Err(D::Error::custom(
                "GemmConfig with an embedded mData is not supported (FlashInfer export)",
            ));
        }
        Ok(GemmConfig {
            // uint32_t members; launchKernel takes the shared memory size as int32_t.
            shared_mem_size: r.shared_mem_size as i32,
            function_name: CString::new(r.function_name).map_err(D::Error::custom)?,
            num_threads_per_cta: r.num_threads_per_cta as i32,
            hash: r.hash.unwrap_or_default(),
            gen_cfg_json_str: r.gen_cfg_json_str,
            instance_idx: r.instance_idx,
            options: r.options,
            sm: cuda_arch_from_str(&r.sm).ok_or_else(|| D::Error::custom(format!("unknown mSm {}", r.sm)))?,
            blob: r.blob,
        })
    }
}

/// divUp.
#[inline]
pub fn div_up(a: i32, b: i32) -> i32 {
    a.wrapping_add(b).wrapping_sub(1) / b
}

/// divUpMul.
#[inline]
pub fn div_up_mul(a: i32, b: i32) -> i32 {
    div_up(a, b).wrapping_mul(b)
}

/// srcToDstBlk16RowMap.
pub const SRC_TO_DST_BLK16_ROW_MAP: [i32; 16] = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15];

/// srcToDstBlk32RowMap.
pub const SRC_TO_DST_BLK32_ROW_MAP: [i32; 32] = [
    0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27, 4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23,
    31,
];

/// getShuffleBlockSize.
pub fn get_shuffle_block_size(epilogue_tile_m: i32) -> i32 {
    if epilogue_tile_m % 128 == 0 {
        32
    } else {
        16
    }
}

/// getShuffleIndices.
pub fn get_shuffle_indices(epilogue_tile_m: i32) -> &'static [i32] {
    if get_shuffle_block_size(epilogue_tile_m) == 16 {
        &SRC_TO_DST_BLK16_ROW_MAP
    } else {
        &SRC_TO_DST_BLK32_ROW_MAP
    }
}

/// checkAndUpdateGemmOptions(options, cudaArch, tpGrpSize, updateOptions). See the module comment for the logging
/// macros (all of them return false in this build).
pub fn check_and_update_gemm_options(
    options: &mut GemmOptions,
    cuda_arch: CudaArch,
    tp_grp_size: i32,
    update_options: bool,
) -> bool {
    // TLLM_CHECK_ERROR / TLLM_CHECK_WARNING (printArgs is a no-op without TLLM_GEN_DEBUG).
    macro_rules! check {
        ($c:expr) => {
            if !($c) {
                return false;
            }
        };
    }
    // GEMM_UPDATE_OR_ERROR.
    macro_rules! update_or_error {
        ($o:expr, $v:expr) => {
            if update_options {
                $o = $v;
            } else {
                return false;
            }
        };
    }
    let o = options;
    o.world_size = tp_grp_size;

    let is_blackwell = cuda_arch.is_blackwell();

    // If dtypeB is unspecified (Dtype::Void), assign to dtypeA.
    if o.dtype_b == Dtype::Void {
        update_or_error!(o.dtype_b, o.dtype_a);
    }
    // If dtypeC is unspecified (Dtype::Void), assign to dtypeA.
    if o.dtype_c == Dtype::Void {
        // TLLM_LOG_INFO: returns false.
        return false;
    }

    // If not specified, used the input dtypes as MMA dtypes (no cast required).
    if o.dtype_mma_a == Dtype::Void {
        update_or_error!(o.dtype_mma_a, o.dtype_a);
    }
    if o.dtype_mma_b == Dtype::Void {
        update_or_error!(o.dtype_mma_b, o.dtype_b);
    }

    // If validM/N/K is not specified, then assume the full range of the dimension is valid.
    if o.valid_m < 0 || o.valid_n < 0 || o.valid_k < 0 {
        if update_options {
            o.valid_m = if o.valid_m < 0 { o.m } else { o.valid_m };
            o.valid_n = if o.valid_n < 0 { o.n } else { o.valid_n };
            o.valid_k = if o.valid_k < 0 { o.k } else { o.valid_k };
        } else {
            return false;
        }
    }

    // It must not exceed the padded dimensions.
    if o.valid_m > o.m || o.valid_n > o.n || o.valid_k > o.k {
        // TLLM_LOG_WARNING: returns false.
        return false;
    }

    // BlockMajorK layout does not support validM, validN, validK parameters.
    if o.layout_a == MatrixLayout::BlockMajorK || o.layout_b == MatrixLayout::BlockMajorK {
        let has_valid_params = (o.valid_m != -1 && o.valid_m != o.m)
            || (o.valid_n != -1 && o.valid_n != o.n)
            || (o.valid_k != -1 && o.valid_k != o.k);
        check!(!has_valid_params);
    }

    if o.dtype_a == Dtype::E2m1 && o.dtype_mma_a == Dtype::E4m3 {
        check!(false);
    }

    // Check that the A cast is supported.
    check!(
        (o.dtype_a == o.dtype_mma_a)
            || ((o.dtype_a == Dtype::MxE2m1 || o.dtype_a == Dtype::E2m1 || o.dtype_a == Dtype::MxInt4)
                && o.dtype_mma_a == Dtype::Bfloat16)
            || (o.dtype_a == Dtype::E2m1 && o.dtype_mma_a == Dtype::E4m3)
    );

    // Check that the B cast is supported.
    check!((o.dtype_b == o.dtype_mma_b) || (o.dtype_b == Dtype::E4m3 && o.dtype_mma_b == Dtype::MxE4m3));

    if o.dtype_a != o.dtype_mma_a {
        check!(o.tile_m == 128);
    }

    if o.patch_f2fp {
        check!(o.dtype_a == Dtype::MxE2m1 && o.dtype_mma_a == Dtype::Bfloat16);
    }
    o.patch_f2fp = false;

    if !is_blackwell {
        check!(o.dtype_mma_a == o.dtype_mma_b);
    }

    // kind::f8f6f4
    if o.dtype_mma_a == Dtype::E4m3 || o.dtype_mma_a == Dtype::E2m1 {
        check!(o.dtype_mma_b == Dtype::E4m3 || o.dtype_mma_b == Dtype::E2m1);
    }

    // kind::mxf8f6f4
    if o.dtype_mma_a == Dtype::MxE4m3 || o.dtype_mma_a == Dtype::MxE2m1 {
        check!(o.dtype_mma_b == Dtype::MxE4m3 || o.dtype_mma_b == Dtype::MxE2m1);
    }
    if o.dtype_mma_b == Dtype::MxE4m3 || o.dtype_mma_b == Dtype::MxE2m1 {
        check!(o.dtype_mma_a == Dtype::MxE4m3 || o.dtype_mma_a == Dtype::MxE2m1);
    }

    // kind::f16
    if o.dtype_mma_a == Dtype::Fp16 || o.dtype_mma_a == Dtype::Bfloat16 {
        check!(o.dtype_mma_b == o.dtype_mma_a);
    }

    // When one of the inputs needs to be cast, we must use two load warps.
    if (o.dtype_mma_a != o.dtype_a || o.dtype_mma_b != o.dtype_b) && !o.use_two_tma_load_warps {
        // TLLM_LOG_WARNING: returns false.
        return false;
    }

    if o.dtype_a != o.dtype_b {
        check!(o.use_two_tma_load_warps);
    }

    // Number of stages.
    {
        // If updateOptions is false, all the numStages parameters must be set (each TLLM_CHECK_WARNING and the
        // final return give false).
        if !update_options
            && (o.num_stages_a == 0
                || o.num_stages_b == 0
                || o.num_stages_smem_sf_a == 0
                || o.num_stages_smem_sf_b == 0
                || o.num_stages_tmem_sf_a == 0
                || o.num_stages_tmem_sf_b == 0)
        {
            return false;
        }

        // Defaults for unset numStagesA / B and numStagesSmemSfA / B: each branch logs (TLLM_LOG_WARNING: returns
        // false).
        if o.num_stages_a == 0 || o.num_stages_b == 0 {
            return false;
        }
        if o.num_stages_smem_sf_a == 0 || o.num_stages_smem_sf_b == 0 {
            return false;
        }

        if o.fuse_utccp_with_utcmma {
            if o.sf_layout_a.can_use_utccp() && o.num_stages_tmem_sf_a != 1 {
                // TLLM_LOG_WARNING: returns false.
                return false;
            }
            if o.sf_layout_b.can_use_utccp() && o.num_stages_tmem_sf_b != 1 {
                // TLLM_LOG_WARNING: returns false.
                return false;
            }
        }

        // numStagesTmemSfA / B not set: TLLM_LOG_WARNING returns false.
        if o.num_stages_tmem_sf_a == 0 {
            return false;
        }
        if o.num_stages_tmem_sf_b == 0 {
            return false;
        }

        if !o.use_two_tma_load_warps {
            check!(o.num_stages_a == o.num_stages_b);
        }
        if o.sf_layout_a.can_use_utccp() && o.sf_layout_b.can_use_utccp() {
            check!(o.num_stages_smem_sf_a == o.num_stages_smem_sf_b);
            check!(o.num_stages_tmem_sf_a == o.num_stages_tmem_sf_b);
        }
    }

    // Get the mma kind for the input types.
    if o.mma_kind == MmaKind::Auto {
        update_or_error!(o.mma_kind, dtype_get_mma_kind(o.dtype_mma_a, o.dtype_mma_b));
    }

    // Sparsity mode of A vs the MMA kind.
    match o.sparsity_a {
        Sparsity::Dense => {}
        // TLLM_LOG_ERROR: returns false.
        Sparsity::Any12 => return false,
        Sparsity::Any24 => {
            check!(o.mma_kind == MmaKind::Fp8Fp6Fp4 || o.mma_kind == MmaKind::MxFp8Fp6Fp4);
        }
        Sparsity::Pairwise48 => {
            check!(o.mma_kind == MmaKind::MxFp4NvFp4);
        }
    }

    let is_sparse_a = o.sparsity_a.is_sparse();

    if is_sparse_a {
        check!(is_blackwell);
        check!(o.sparsity_a.num_bytes_info(o.tile_k as usize) % 16 == 0);
        check!(o.dtype_a == o.dtype_mma_a);
        check!(!o.use_deep_seek_fp8);
    }

    if o.mma_kind == MmaKind::Fp8Fp6Fp4 {
        let mma_k = if is_sparse_a { 64 } else { 32 };
        if o.mma_k != mma_k {
            // TLLM_LOG_WARNING: returns false.
            return false;
        }
    }

    // Check LDTM shape.
    if is_blackwell {
        check!(
            (o.epilogue_ldtm_dps == 16 && o.epilogue_ldtm_bits == 256)
                || (o.epilogue_ldtm_dps == 32 && o.epilogue_ldtm_bits == 32)
        );
        if o.epilogue_tile_m == 64 {
            check!(o.epilogue_ldtm_dps == 16);
        }
        if o.transpose_mma_output {
            check!(o.epilogue_ldtm_dps == 16 && o.epilogue_ldtm_bits == 256);
        }
    } else {
        check!(o.epilogue_ldtm_dps == 16 && o.epilogue_ldtm_bits == 256);
    }

    // Constraints for NvFp4, MxFp8, and MxFp4.
    if (o.mma_kind == MmaKind::MxFp4NvFp4 || o.mma_kind == MmaKind::MxFp8Fp6Fp4 || o.dtype_c == Dtype::MxE4m3)
        && o.mma_m != 128
    {
        if o.cluster_dim_x == 1 {
            // TLLM_LOG_WARNING: returns false.
            return false;
        } else {
            check!(o.mma_m == 256 && o.tile_m == 128);
        }
    }
    if o.mma_tile_k == 0 {
        o.mma_tile_k = o.tile_k;
    } else if o.mma_tile_k != o.tile_k {
        check!(o.use_customized_mma_3x_nv_fp4);
    }
    if o.mma_kind == MmaKind::MxFp4NvFp4 || o.mma_kind == MmaKind::MxFp8Fp6Fp4 {
        check!(is_blackwell);

        let mut mma_k = if is_sparse_a { 64 } else { 32 };
        if o.mma_kind == MmaKind::MxFp4NvFp4 {
            mma_k = if is_sparse_a { 128 } else { 64 };
            if o.mma_k == 96 && !is_sparse_a {
                mma_k = 96;
            }
        }
        if o.mma_k != mma_k {
            // TLLM_LOG_WARNING: returns false.
            return false;
        }

        // The MMA N may only be smaller than 64 if it is equal to the tile N.
        check!(o.mma_n >= 64 || o.mma_n == o.tile_n);
    }

    if o.use_customized_mma_3x_nv_fp4 {
        check!(o.mma_kind == MmaKind::MxFp4NvFp4);
        check!(o.mma_tile_k == 192);
        check!(o.mma_k == 96);
        check!(o.tile_k == 256);
        check!(o.use_max_tmem_overlap);
    }

    // SF block size for A.
    if o.dtype_a == Dtype::E2m1 && o.dtype_b == Dtype::E4m3 {
        if !(o.sf_block_size_a == 16 || o.sf_block_size_a == 32) {
            // TLLM_LOG_WARNING: returns false.
            return false;
        }
    } else if o.dtype_a == Dtype::E2m1 {
        if !((o.sf_block_size_a == 16 && !is_sparse_a) || (o.sf_block_size_a == 32 && is_sparse_a)) {
            // TLLM_LOG_WARNING: returns false.
            return false;
        }
    } else if o.dtype_a == Dtype::MxE2m1 || o.dtype_a == Dtype::MxE4m3 || o.dtype_a == Dtype::MxInt4 {
        if !((o.sf_block_size_a == 32 && !is_sparse_a) || (o.sf_block_size_a == 64 && is_sparse_a)) {
            // TLLM_LOG_WARNING: returns false.
            return false;
        }
    } else if o.sf_block_size_a > 0 {
        // TLLM_LOG_WARNING: returns false.
        return false;
    }
    // SF block size for B.
    if o.dtype_b == Dtype::E2m1 {
        if !((o.sf_block_size_b == 16 && !is_sparse_a) || (o.sf_block_size_b == 32 && is_sparse_a)) {
            // TLLM_LOG_WARNING: returns false.
            return false;
        }
    } else if o.dtype_b == Dtype::MxE2m1
        || o.dtype_b == Dtype::MxE4m3
        || (o.dtype_b == Dtype::E4m3 && o.dtype_mma_b == Dtype::MxE4m3)
    {
        if !((o.sf_block_size_b == 32 && !is_sparse_a) || (o.sf_block_size_b == 64 && is_sparse_a)) {
            // TLLM_LOG_WARNING: returns false.
            return false;
        }
    } else if o.sf_block_size_b > 0 {
        // TLLM_LOG_WARNING: returns false.
        return false;
    }
    // SF block size for C.
    if o.dtype_c == Dtype::E2m1 {
        if !(o.sf_block_size_c == 16 || o.sf_block_size_c == 32) {
            // TLLM_LOG_WARNING: returns false.
            return false;
        }
    } else if o.dtype_c == Dtype::MxE2m1 || o.dtype_c == Dtype::MxE4m3 {
        if !(o.sf_block_size_c == 32 || o.sf_block_size_c == 64) {
            // TLLM_LOG_WARNING: returns false.
            return false;
        }
    } else if o.sf_block_size_c > 0 {
        // TLLM_LOG_WARNING: returns false.
        return false;
    }

    if o.dtype_a.is_block_fmt() {
        let sf_a_tile_k = 4;
        let num_elts_per_sf_a = o.sf_block_size_a;
        check!(o.tile_k % (sf_a_tile_k * num_elts_per_sf_a) == 0);
        let num_elts_per_sf_a_in_k = div_up(o.k, num_elts_per_sf_a);
        check!(num_elts_per_sf_a_in_k % sf_a_tile_k == 0);
    }
    if o.dtype_b.is_block_fmt() {
        check!(
            o.sf_layout_b == SfLayout::R128c4 || o.sf_layout_b == SfLayout::R8c4 || o.sf_layout_b == SfLayout::Linear
        );

        // TileN must be a multiple of the number of rows per SF tile.
        let num_sf_tile_rows_b = if o.sf_layout_b == SfLayout::R128c4 { 128 } else { 8 };
        check!(o.tile_n % num_sf_tile_rows_b == 0);

        let num_elts_per_sf_b = o.sf_block_size_b;
        check!(o.tile_k % (4 * num_elts_per_sf_b) == 0);
        let num_elts_per_sf_b_in_k = o.k / num_elts_per_sf_b;
        check!(num_elts_per_sf_b_in_k % 4 == 0);
    }

    let mut pad_multiplier_a = 1i32;
    let mut pad_multiplier_b = 1i32;
    if o.mma_kind == MmaKind::MxFp8Fp6Fp4 {
        if o.dtype_a == Dtype::MxE2m1 {
            pad_multiplier_a = 2;
        }
        if o.dtype_b == Dtype::MxE2m1 {
            pad_multiplier_b = 2;
        }
    }
    // int arithmetic (wraps for huge K).
    check!(pad_multiplier_a.wrapping_mul(o.dtype_a.num_bits()).wrapping_mul(o.k) / 8 % 16 == 0);
    check!(pad_multiplier_b.wrapping_mul(o.dtype_b.num_bits()).wrapping_mul(o.k) / 8 % 16 == 0);

    // Auto-deduce the dtype of the block scaling factors of C, or validate the user's choice.
    if o.dtype_c.is_block_fmt() {
        let default_dtype_sf_c = o.dtype_c.block_sf_type();
        if o.dtype_sf_c == Dtype::Void {
            update_or_error!(o.dtype_sf_c, default_dtype_sf_c);
        } else {
            check!(
                o.dtype_sf_c == default_dtype_sf_c || o.dtype_sf_c == Dtype::Fp32 || o.dtype_sf_c == Dtype::Bfloat16
            );
        }
    } else if o.dtype_sf_c != Dtype::Void {
        // TLLM_LOG_WARNING: returns false.
        return false;
    }

    if o.dtype_c.is_block_fmt() {
        check!(is_blackwell);
        check!(
            o.sf_layout_c == SfLayout::R128c4 || o.sf_layout_c == SfLayout::R8c4 || o.sf_layout_c == SfLayout::Linear
        );
        if !o.transpose_mma_output {
            check!(o.epilogue_tile_n % o.sf_block_size_c == 0);
        }
        if o.sf_layout_c != SfLayout::Linear {
            let num_sf_tile_rows_c = if o.sf_layout_c == SfLayout::R128c4 { 128 } else { 8 };
            let tile_token_dim = if o.transpose_mma_output { o.tile_n } else { o.tile_m };
            check!(tile_token_dim % num_sf_tile_rows_c == 0);
        }

        let num_elts_per_sf_c = o.sf_block_size_c;
        let hidden_dim = if o.transpose_mma_output { o.m } else { o.n };
        let hidden_granularity = 4 * num_elts_per_sf_c;
        check!(hidden_dim % hidden_granularity == 0);
        let valid_hidden_dim = if o.transpose_mma_output { o.valid_m } else { o.valid_n };
        check!(valid_hidden_dim % num_elts_per_sf_c == 0);
        check!(!o.transpose_mma_output || o.use_shuffled_matrix);
    }

    // Epilogue tile sizes that do not divide the output tile: TLLM_LOG_WARNING returns false.
    if o.tile_m % o.epilogue_tile_m != 0 {
        return false;
    }
    if o.tile_n % o.epilogue_tile_n != 0 {
        return false;
    }
    // On Hopper, epilogue tile sizes are the same as output tiles (TLLM_LOG_WARNING: returns false).
    if !is_blackwell && (o.epilogue_tile_m != o.tile_m || o.epilogue_tile_n != o.tile_n) {
        return false;
    }
    // Unsupported epilogue tile size (TLLM_LOG_WARNING: returns false).
    if o.mma_m == 128 && o.epilogue_tile_m != o.tile_m {
        return false;
    }

    check!(o.m > 0 && o.n > 0 && o.k > 0);
    check!(o.num_slices_for_split_k > 0);

    if o.use_shuffled_matrix {
        let shuffle_block_size = get_shuffle_block_size(o.epilogue_tile_m);
        check!(o.m % shuffle_block_size == 0 && o.valid_m % shuffle_block_size == 0);
    }

    check!(o.mma_m / (if o.cluster_dim_x > 1 { 2 } else { 1 }) <= o.epilogue_tile_m);

    if o.cluster_dim_x >= 2 {
        check!(o.mma_m == 256);
        check!(o.mma_n % 16 == 0);
    }

    check!(o.tile_m % o.epilogue_tile_m == 0 && o.tile_n % o.epilogue_tile_n == 0);
    check!(
        (o.cluster_dim_x == 1 || o.cluster_dim_x == 2 || o.cluster_dim_x == 4)
            && (o.cluster_dim_y == 1 || o.cluster_dim_y == 2 || o.cluster_dim_y == 4)
    );
    check!(o.cluster_dim_z == 1 || o.num_slices_for_split_k > 1);
    check!(o.tile_m <= 128);

    if o.cluster_dim_y > 1 {
        check!(o.cluster_dim_x >= 2);
    }

    if o.cluster_dim_x > 2 || o.cluster_dim_y > 1 {
        check!(o.use_two_tma_load_warps);
        check!(o.cluster_dim_z == 1);
    }

    if o.use_flexible_cluster_dims {
        check!(o.cluster_dim_x >= 2 && o.fallback_cluster_dim_x >= 2);
        check!(o.fallback_cluster_dim_x > 0);
        check!(o.fallback_cluster_dim_y > 0);
        check!(o.cluster_dim_x % o.fallback_cluster_dim_x == 0);
        check!(o.cluster_dim_y % o.fallback_cluster_dim_y == 0);
    }

    if o.use_deep_seek_fp8 {
        check!(o.k % o.num_slices_for_split_k.wrapping_mul(o.tile_k) == 0);
    }

    // Check all-reduce options.
    if o.all_reduce_algo == AllReduceAlgo::OneShot {
        check!(matches!(
            o.dtype_c,
            Dtype::UInt32 | Dtype::Int32 | Dtype::UInt64 | Dtype::Fp32 | Dtype::Fp16 | Dtype::Bfloat16
        ));
    } else if o.all_reduce_algo == AllReduceAlgo::TwoShot {
        check!(o.dtype_c == o.dtype_acc);
    }
    if o.all_reduce_algo != AllReduceAlgo::None {
        check!(o.use_tma_store);
    }

    if update_options {
        o.split_k = if o.num_slices_for_split_k == 1 {
            SplitK::None
        } else if o.num_slices_for_split_k > 1 && o.cluster_dim_z == 1 {
            SplitK::Gmem
        } else {
            SplitK::Dsmem
        };
    }
    // For GMEM-based split-K, we write 4 elements at once.
    if o.split_k == SplitK::Gmem {
        check!(o.m.wrapping_mul(o.n) % 4 == 0);
    }

    if o.num_slices_for_split_k > 1
        && (o.epilogue_tile_m != o.tile_m || o.epilogue_tile_n != o.tile_n)
        && !o.use_deep_seek_fp8
    {
        // TLLM_LOG_WARNING: returns false.
        return false;
    }
    if o.split_k == SplitK::Dsmem {
        check!(o.cluster_dim_z == o.num_slices_for_split_k);
    }

    if o.use_shuffled_matrix && !o.transpose_mma_output {
        check!(!o.use_deep_seek_fp8);
        check!(o.epilogue_ldtm_bits == 32);
        check!(o.epilogue_ldtm_dps == 32);
        check!(o.use_tma_store);
        let min_epilogue_tile_n = get_shuffle_block_size(o.epilogue_tile_m);
        check!(o.epilogue_tile_n >= min_epilogue_tile_n);
    }

    // Maps numStagesMma to (stagesWithinWorkTile, stagesAcrossWorkTile) if not already set.
    if o.num_stages_mma_within_work_tile == -1 && o.num_stages_mma_across_work_tile == -1 {
        if update_options {
            o.num_stages_mma_across_work_tile = 2.min(o.num_stages_mma);
            o.num_stages_mma_within_work_tile = o.num_stages_mma / o.num_stages_mma_across_work_tile;
        } else {
            return false;
        }
    } else if o.num_stages_mma_within_work_tile == -1 {
        update_or_error!(
            o.num_stages_mma_within_work_tile,
            o.num_stages_mma / o.num_stages_mma_across_work_tile
        );
    } else if o.num_stages_mma_across_work_tile == -1 {
        update_or_error!(
            o.num_stages_mma_across_work_tile,
            o.num_stages_mma / o.num_stages_mma_within_work_tile
        );
    }
    // Check mma stages.
    check!(
        o.num_stages_mma_within_work_tile
            .wrapping_mul(o.num_stages_mma_across_work_tile)
            == o.num_stages_mma
            && o.num_stages_mma_across_work_tile <= 2
    );
    check!(is_blackwell || o.num_stages_mma == 1);
    if !o.use_deep_seek_fp8 {
        check!(o.num_stages_mma_within_work_tile == 1);
        if o.num_stages_mma > 1 {
            check!(is_persistent_scheduler(o.tile_scheduler));
        }
    }
    if o.use_deep_seek_fp8 {
        check!(o.cluster_dim_x == 1);
    }
    if o.use_deep_seek_fp8 {
        check!(o.dtype_a == Dtype::E4m3 && o.dtype_b == Dtype::E4m3);
        check!(is_blackwell);
        check!(o.all_reduce_algo == AllReduceAlgo::None);
        check!(o.tile_k == 128);
        check!(o.k % o.tile_k == 0);
        let hidden_dim_per_output_tile = if o.transpose_mma_output { o.tile_m } else { o.tile_n };
        let hidden_dim_per_epilogue_tile = if o.transpose_mma_output {
            o.epilogue_tile_m
        } else {
            o.epilogue_tile_n
        };
        let hidden_dim_per_mma = if o.transpose_mma_output { o.mma_m } else { o.mma_n };
        check!(o.num_stages_mma_within_work_tile > 1);
        check!(o.k % 128 == 0 && o.valid_k % 128 == 0);
        check!((hidden_dim_per_output_tile / 2) % hidden_dim_per_epilogue_tile == 0);
        check!((hidden_dim_per_output_tile / 2) % hidden_dim_per_mma == 0);
    }

    check!(o.num_epilogue_warps == 4 || o.num_epilogue_warps == 8);

    // Number of iterations in K dimension after padding.
    let padded_k = div_up_mul(o.k, o.tile_k.wrapping_mul(o.num_slices_for_split_k));
    let per_cta_k = padded_k / o.num_slices_for_split_k;
    let padding_for_k = padded_k.wrapping_sub(o.k);
    let clamped_and_padded_per_cta_k = div_up_mul(per_cta_k.wrapping_sub(padding_for_k), o.tile_k);
    if o.use_unroll_loop_2x_for_mma {
        let not_supported = (per_cta_k % o.tile_k.wrapping_mul(2) != 0)
            || (clamped_and_padded_per_cta_k % o.tile_k.wrapping_mul(2) != 0);
        if not_supported {
            // TLLM_LOG_WARNING: returns false.
            return false;
        }
    }
    if o.num_slices_for_split_k > 1 {
        check!(per_cta_k.wrapping_mul(o.num_slices_for_split_k - 1) < o.k);
    }

    if o.sched_host_task != SchedHostTask::SelfTask {
        check!(is_persistent_scheduler(o.tile_scheduler));
    }

    if !is_blackwell && o.tile_scheduler == TileScheduler::Persistent {
        // TLLM_LOG_WARNING: returns false.
        return false;
    }

    if is_blackwell && !o.use_custom_mma_schedule && !o.use_deep_seek_fp8 && is_persistent_scheduler(o.tile_scheduler) {
        if update_options {
            o.use_custom_mma_schedule = true;
        } else {
            check!(false);
        }
    }

    if o.enables_delayed_early_exit && o.enables_early_exit {
        // TLLM_LOG_WARNING: returns false.
        return false;
    }

    check!(o.grid_wait_for_primary_a || !o.grid_trigger_secondary_a);
    check!(o.grid_wait_for_primary_b || !o.grid_trigger_secondary_b);

    if o.per_token_sf_dtype == Dtype::Void {
        o.per_token_sf_dtype = if o.use_per_token_sf_a && o.use_per_token_sf_b {
            Dtype::Fp32
        } else {
            Dtype::Bfloat16
        };
    }
    if o.use_per_token_sf_a || o.use_per_token_sf_b {
        check!(!o.use_deep_seek_fp8);
        check!(is_blackwell);
        if o.use_per_token_sf_a && o.use_per_token_sf_b {
            check!(o.dtype_a == Dtype::E4m3 && o.dtype_b == Dtype::E4m3);
            check!(matches!(
                o.dtype_c,
                Dtype::Fp32 | Dtype::Bfloat16 | Dtype::Fp16 | Dtype::E4m3 | Dtype::E2m1
            ));
        }
        check!(matches!(
            o.per_token_sf_dtype,
            Dtype::Fp32 | Dtype::Bfloat16 | Dtype::Fp16
        ));
    }

    check!(o.layout_a == MatrixLayout::MajorK || o.layout_b == MatrixLayout::MajorK);

    if o.layout_a != MatrixLayout::MajorK || o.layout_b != MatrixLayout::MajorK {
        check!(is_blackwell);
        check!(o.split_k == SplitK::None);
    }
    if o.layout_a == MatrixLayout::MajorMn {
        check!(o.dtype_a.num_bits() >= 8);
    }
    if o.layout_b == MatrixLayout::MajorMn {
        check!(o.dtype_b.num_bits() >= 8);
    }

    if o.layout_a == MatrixLayout::BlockMajorK || o.layout_b == MatrixLayout::BlockMajorK {
        let is_block_a = o.layout_a == MatrixLayout::BlockMajorK;
        let pad_multiplier = if is_block_a { pad_multiplier_a } else { pad_multiplier_b };
        let elem_size_in_bits = if is_block_a {
            o.dtype_a.num_bits()
        } else {
            o.dtype_b.num_bits()
        };
        let elems_in_128b = 128 * 8 / elem_size_in_bits;
        // Number of non-zero elements in the k dimension.
        let nz_tile_k = o.tile_k >> i32::from(is_block_a && is_sparse_a);
        // Number of 128B SMEM slices per tile.
        let smem_slices_per_tile = pad_multiplier * nz_tile_k / elems_in_128b;

        if smem_slices_per_tile > 2 {
            if o.block_k != elems_in_128b / pad_multiplier {
                // TLLM_LOG_WARNING: returns false.
                return false;
            }
        } else if o.block_k != elems_in_128b && o.block_k != elems_in_128b / pad_multiplier {
            // TLLM_LOG_WARNING: returns false.
            return false;
        }

        if o.block_k > o.tile_k {
            check!(o.block_k % o.tile_k == 0);
        } else if o.block_k < o.tile_k {
            check!(o.tile_k % o.block_k == 0);
        }
    }

    if uses_fused_bias_shuffle(o.fused_bias_shuffle_mode) {
        check!(o.use_shuffled_matrix);
        check!(is_bias_type_mn(o.bias_type));
    }

    if !is_bias_type_none(o.bias_type) {
        check!(!o.use_deep_seek_fp8 || is_bias_type_mn(o.bias_type));
        check!(!(o.use_per_token_sf_a && o.use_per_token_sf_b));
    }

    check!(matches!(o.bias_dtype, Dtype::Fp32 | Dtype::Bfloat16 | Dtype::Fp16));

    if o.use_max_tmem_overlap {
        check!(o.use_tma_store);
        check!(o.num_slices_for_split_k == 1);
        check!(!o.use_deep_seek_fp8);
    }

    if o.num_epilogue_warps > 4 {
        check!(o.use_tma_store);
        check!(o.num_slices_for_split_k == 1);
        check!(!o.use_deep_seek_fp8);
        let num_epilogue_wrp_grps = o.num_epilogue_warps / 4;
        check!(o.tile_n % o.epilogue_tile_n.wrapping_mul(num_epilogue_wrp_grps) == 0);
    }

    if update_options {
        // options.mKernelTraits = KernelTraits(...): with updateOptions = true every reachable path returned false
        // above unless all options were already complete; the KernelTraits computation (KernelTraits.h) itself is
        // omitted (see [`KernelTraits`]), as no caller passes updateOptions = true.
        o.kernel_traits = KernelTraits;
    }

    true
}

/// getDoesScaleC.
pub fn get_does_scale_c(dtype_c: Dtype) -> bool {
    dtype_c == Dtype::E4m3 || dtype_c == Dtype::E2m1
}

/// getDoesScaleAb.
pub fn get_does_scale_ab(dtype_a: Dtype, dtype_b: Dtype, use_deep_seek_fp8: bool, use_meta_fp8: bool) -> bool {
    dtype_a == Dtype::E2m1
        || dtype_b == Dtype::E2m1
        || ((dtype_a == Dtype::E4m3 || dtype_b == Dtype::E4m3) && !use_deep_seek_fp8 && !use_meta_fp8)
}

/// getDoesScaleAct.
pub fn get_does_scale_act(
    dtype_a: Dtype,
    dtype_b: Dtype,
    use_deep_seek_fp8: bool,
    use_meta_fp8: bool,
    eltwise_act_type: EltwiseActType,
) -> bool {
    let is_linear_act = eltwise_act_type == EltwiseActType::None;
    !is_linear_act && get_does_scale_ab(dtype_a, dtype_b, use_deep_seek_fp8, use_meta_fp8)
}

/// getKernelDoesScaleC.
pub fn get_kernel_does_scale_c(
    dtype_a: Dtype,
    dtype_b: Dtype,
    dtype_c: Dtype,
    use_deep_seek_fp8: bool,
    use_meta_fp8: bool,
) -> bool {
    get_does_scale_c(dtype_c) || get_does_scale_ab(dtype_a, dtype_b, use_deep_seek_fp8, use_meta_fp8)
}

/// The cubin path of a config: TLLM_GEN_GEMM_CUBIN_PATH ("gemm") + "/" + the
/// function name with its first character upper-cased (std::toupper) + ".cubin".
fn cubin_path(c: &GemmConfig) -> String {
    let mut name = c.function_name.to_bytes().to_vec();
    if let Some(b) = name.first_mut() {
        *b = b.to_ascii_uppercase();
    }
    format!("gemm/{}.cubin", String::from_utf8_lossy(&name))
}

/// loadCubinData(module, config) of the FlashInfer export: cuModuleLoadData on the config's embedded cubin blob
/// `config.blob` (the file `gemm/<Name>.cubin`). A missing blob is an Err naming that cubin.
///
/// # Safety
/// Calls the driver in the current context.
pub unsafe fn load_cubin_data(module: &mut CUmodule, c: &GemmConfig) -> Result<CUresult, Error> {
    let Some(data) = crate::blobs::blob(&c.blob) else {
        return Err(Error::new(format!(
            "Error in function 'getCubin': cubin not embedded: {}",
            cubin_path(c)
        )));
    };
    Ok(cuModuleLoadData(module, data.as_ptr().cast::<c_void>()))
}
