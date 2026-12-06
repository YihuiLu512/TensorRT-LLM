// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// ENTRY0 is entry 0 of the metainfo.json of the trtllm-gen GEMM cubin pack gemm-b738138-25754e6 that FlashInfer
// 0.7.4 uses (flashinfer-cubin, https://github.com/flashinfer-ai/flashinfer; Copyright (c) 1993-2026 NVIDIA
// CORPORATION & AFFILIATES, Apache-2.0).

//! Host-only tests of the dense GEMM export, plus `ab_dump` (ignored; GPU, see its comment), which writes the Rust
//! side of a validity comparison against a reference implementation.
use super::*;
use crate::trtllm::gen::{CudaArch, Dtype, MmaKind, SfLayout};

/// Entry 0 of fimoe/gemm/metainfo.json (`mOptions` as metainfo.py writes it).
const ENTRY0: &str = r#"{"mData": null, "mSize": 0, "mSharedMemSize": 133904,
"mFunctionName": "gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x8x128_s7_et128x8_m128x8x32_c1x1x1_rM_TN_transOut_schedS_sm107a",
"mNumThreadsPerCTA": 512, "mHash": "5cbb8edf293dfdaed3b6497d10bc2f0d947e9fb683a3ba8bda380b2157134d17",
"mGenCfgJsonStr": "", "mExecPath": null, "mCudaRunner": null, "mGenCfg": null, "mInstanceIdx": 0,
"mOptions": {"mAllReduceAlgo": 0, "mBiasDtype": 1056776, "mBiasType": 0, "mBlockK": -1, "mClcFastDrain": 1,
"mClusterDimX": 1, "mClusterDimY": 1, "mClusterDimZ": 1, "mCtaSwizzleType": 0, "mDtypeAcc": 1056776,
"mDtypeA": 17827853, "mDtypeB": 17827853, "mDtypeC": 1052672, "mDtypeMmaA": 17827853, "mDtypeMmaB": 17827853,
"mDtypeSfC": 1048597, "mEltwiseActType": 0, "mEnablesEarlyExit": 0, "mEnablesDelayedEarlyExit": 0,
"mEpilogueLdtmDps": 16, "mEpilogueLdtmBits": 256, "mEpilogueTileM": 128, "mEpilogueTileN": 8,
"mFallbackClusterDimX": 1, "mFallbackClusterDimY": 1, "mFallbackClusterDimZ": 1, "mFusedBiasShuffleMode": 0,
"mFuseLoadSfTask": 0, "mFuseUtccpWithUtcmma": 0, "mGridTriggerSecondaryA": 0, "mGridTriggerSecondaryB": 0,
"mGridWaitForPrimaryEarlyExit": 1, "mGridWaitForPrimaryA": 1, "mGridWaitForPrimaryB": 1, "mHoistLoadTaskInit": 1,
"mHoistMmaTaskTryWaits": 0, "mK": 128, "mKernelTraits": [], "mLayoutA": 0, "mLayoutB": 0, "mM": 256, "mMmaK": 32,
"mMmaKind": 5, "mMmaM": 128, "mMmaN": 8, "mMmaTileK": 128, "mMockAllReduce": 0, "mN": 256, "mNumEpilogueWarps": 4,
"mNumRegsCastAWarps": 0, "mNumRegsCopySfLdsSttm": 0, "mNumRegsCopySparsityInfo": 0,
"mNumRegsPerThreadEpilogueWarp": 0, "mNumRegsPerThreadNonEpilogueWarp": 0, "mNumSlicesForSplitK": 1,
"mNumStagesA": 7, "mNumStagesB": 7, "mNumStagesMma": 1, "mNumStagesMmaWithinWorkTile": 1,
"mNumStagesMmaAcrossWorkTile": 1, "mNumStagesSmemSfA": 7, "mNumStagesSmemSfB": 7, "mNumStagesTmemSfA": 7,
"mNumStagesTmemSfB": 7, "mNumStagesWorkId": 3, "mOutputDebugTensors": 0, "mPatchF2fp": 0,
"mPerTokenSfDtype": 1052672, "mSchedHostTask": 0, "mSfBlockSizeA": 32, "mSfBlockSizeB": 32, "mSfBlockSizeC": -1,
"mSfLayoutA": 3, "mSfLayoutB": 1, "mSfLayoutC": 3, "mSfReshapeFactor": 1, "mSparsityA": 0, "mSplitK": 0,
"mTileK": 128, "mTileM": 128, "mTileN": 8, "mTileScheduler": 0, "mTransposeMmaOutput": 1,
"mUseCustomizedMma3xNvFp4": 0, "mUseCustomMmaSchedule": 1, "mUseDeepSeekFp8": 0, "mUseFlexibleClusterDims": 0,
"mUseHoistTryWaitForCustomMmaSchedule": 0, "mUseMaxTmemOverlap": 0, "mUsePerTokenSfA": 0, "mUsePerTokenSfB": 0,
"mUseShuffledMatrix": 1, "mUseTmaStore": 1, "mUseTwoTmaLoadWarps": 1, "mUseTwoMmaWarps": 0,
"mUseUnrollLoop2xForMma": 0, "mValidM": 256, "mValidN": 256, "mValidK": 128, "mWorldSize": 1},
"mSm": "gemm::SmVersion::Sm107a",
"blob": "fimoe/gemm/Gemm_Bfloat16_MxE4m3MxE4m3_Fp32_Ab32_Bb32_t128x8x128_s7_et128x8_m128x8x32_c1x1x1_rM_TN_transOut_schedS_sm107a.cubin"}"#;

fn entry0() -> GemmConfig {
    serde_json::from_str(ENTRY0).unwrap()
}

/// The dense GEMM's GemmData: transposeMmaOutput, MMA M = weight rows (n), MMA N = tokens (m).
fn make_data(m: i64, n: i64, k: i64) -> GemmData {
    let mut d = GemmData::default();
    d.problem.m = n as i32;
    d.problem.n = m as i32;
    d.problem.k = k as i32;
    d.problem.valid_m = d.problem.m;
    d.problem.valid_n = d.problem.n;
    d.problem.valid_k = d.problem.k;
    d.problem.rank = 0;
    d.problem.world_size = 1;
    d
}

#[test]
fn deserialize_entry() {
    let c = entry0();
    assert_eq!(c.shared_mem_size, 133904);
    assert_eq!(c.num_threads_per_cta, 512);
    assert_eq!(c.sm, CudaArch::Sm107a);
    let o = &c.options;
    assert_eq!(o.dtype_a, Dtype::MxE4m3);
    assert_eq!(o.dtype_c, Dtype::Bfloat16);
    assert_eq!(o.dtype_sf_c, Dtype::Void);
    assert_eq!(o.mma_kind, MmaKind::MxFp8Fp6Fp4);
    assert_eq!(o.sf_layout_b, SfLayout::R8c4);
    assert_eq!((o.tile_m, o.tile_n, o.tile_k), (128, 8, 128));
    assert!(o.transpose_mma_output && o.use_shuffled_matrix && !o.use_unroll_loop_2x_for_mma);
    assert_eq!(o.split_k, SplitK::None);
    // A member missing or unknown is an error.
    let missing = ENTRY0.replace("\"mWorldSize\": 1", "\"mWorldSizeX\": 1");
    assert!(serde_json::from_str::<GemmConfig>(&missing).is_err());
}

#[test]
fn validity() {
    let c = entry0();
    let ok = |m, n, k| is_valid_config(&c, &make_data(m, n, k)).unwrap();
    // The shipped shapes.
    for (n, k) in [
        (12288, 2048),
        (2048, 4096),
        (2048, 512),
        (248320, 2048),
        (9216, 2048),
        (1024, 2048),
    ] {
        for m in [1, 8, 129, 32768] {
            assert!(ok(m, n, k), "{m} {n} {k}");
        }
    }
    // K / 32 SF columns not a multiple of 4.
    assert!(!ok(8, 2048, 96));
    // M (= weight rows) not a multiple of the shuffle block size (32 for epilogueTileM 128).
    assert!(!ok(8, 2064, 2048));
    // Zero tokens: M, N, K must be > 0.
    assert!(!ok(0, 2048, 2048));
    // Not on a non-Blackwell arch: dtypes differ? (mma kinds) -> Hopper rejects block scaling.
    let mut h = c.clone();
    h.sm = CudaArch::Sm90a;
    assert!(!is_valid_config(&h, &make_data(8, 2048, 2048)).unwrap());
    // usesFusedBiasReorder short-circuits.
    let mut r = c.clone();
    r.options.fused_bias_shuffle_mode = FusedBiasShuffleMode::ReorderAndShuffle;
    assert!(!is_valid_config(&r, &make_data(8, 2048, 2048)).unwrap());
    // Unroll 2x: K / tileK must be even.
    let mut u = c.clone();
    u.options.use_unroll_loop_2x_for_mma = true;
    assert!(is_valid_config(&u, &make_data(8, 2048, 2048)).unwrap());
    assert!(!is_valid_config(&u, &make_data(8, 2048, 384)).unwrap());
}

#[test]
fn grid_and_workspace() {
    assert_eq!(grid_size(2048, 1, 128, 8, 1, 1, 1), (16, 1, 1));
    assert_eq!(grid_size(2048, 129, 128, 16, 2, 1, 3), (16, 9, 3));
    // Cluster X rounds the tile count up to its multiple.
    assert_eq!(grid_size(384, 64, 128, 64, 2, 1, 1), (4, 1, 1));
    assert_eq!(fixed_grid_size(2, 1, 1, 148), (148, 1, 1));
    assert_eq!(fixed_grid_size(2, 1, 3, 148), (48, 1, 3));

    let mut c = entry0();
    // No GMEM split-K: no workspace.
    assert!(workspace_sizes_in_bytes(&c, &make_data(4096, 2048, 4096)).is_empty());
    assert_eq!(workspace_size_in_bytes(&c, &make_data(4096, 2048, 4096)), 0);
    // GMEM split-K, 2 slices, tile 128 x 8: M = 2048 -> 16 tiles, N = 20 tokens -> 3 tiles.
    c.options.split_k = SplitK::Gmem;
    c.options.num_slices_for_split_k = 2;
    let d = make_data(20, 2048, 4096);
    let parts = 2 * 16 * 3 * 128 * 8 * 4;
    assert_eq!(workspace_sizes_in_bytes(&c, &d), vec![parts, 1024]);
    assert_eq!(workspace_size_in_bytes(&c, &d), parts + 1024 + 1023);
    // The int accumulation: 2 slices * 16 tiles * 32768 tiles * 128 * 8 * 4 bytes = 4 GiB: the int element count
    // (2^30) times 32 bits overflows to 0 bytes, so only the barriers count (16 * 32768 * 4 bytes).
    let d = make_data(8 * 32768, 2048, 4096);
    assert_eq!(workspace_sizes_in_bytes(&c, &d), vec![0, 16 * 32768 * 4]);
    assert_eq!(workspace_size_in_bytes(&c, &d), 16 * 32768 * 4 + 1023);
}

#[test]
fn tma_shapes() {
    let c = entry0();
    let o = options_from_config_and_data(&c, &make_data(20, 2048, 4096));
    let (s, st, t) = params::make_tma_shape_stride_ab(&o, params::MatrixType::MatrixA);
    assert_eq!((s, st, t), (vec![4096, 2048], vec![1, 4096], vec![128, 128]));
    let (s, st, t) = params::make_tma_shape_stride_ab(&o, params::MatrixType::MatrixB);
    assert_eq!((s, st, t), (vec![4096, 20], vec![1, 4096], vec![128, 8]));
    let (s, st) = params::make_tma_shape_stride_c(&o);
    assert_eq!((s, st), (vec![2048, 20], vec![1, 2048]));
    let (s, st, t) =
        params::make_tma_shape_stride_sf_ab(&o, params::MatrixType::MatrixA, SfLayout::R128c4, 32).unwrap();
    assert_eq!(
        (s, st, t),
        (vec![256, 2, 32, 16], vec![1, 256, 512, 16384], vec![256, 2, 1, 1])
    );
    let (s, st, t) = params::make_tma_shape_stride_sf_ab(&o, params::MatrixType::MatrixB, SfLayout::R8c4, 32).unwrap();
    assert_eq!((s, st, t), (vec![32, 32, 3], vec![1, 32, 1024], vec![32, 1, 1]));
    let mut bad = o.clone();
    bad.sf_reshape_factor = 3;
    assert_eq!(
        params::make_tma_shape_stride_sf_ab(&bad, params::MatrixType::MatrixB, SfLayout::R8c4, 32)
            .unwrap_err()
            .what,
        "mSfReshapeFactor must be positive and a power of 2. Found 3"
    );
    assert_eq!(
        params::make_tma_shape_stride_sf_ab(&o, params::MatrixType::MatrixB, SfLayout::Linear, 32)
            .unwrap_err()
            .what,
        "Unsupported SF layout"
    );
}

#[test]
fn kernel_params_layout() {
    assert_eq!(std::mem::size_of::<KernelParams>(), 1024);
    assert_eq!(std::mem::align_of::<KernelParams>(), 128);
    assert_eq!(std::mem::offset_of!(KernelParams, ptr_c), 768);
    assert_eq!(std::mem::offset_of!(KernelParams, m), 840);
    assert_eq!(std::mem::offset_of!(KernelParams, multimem_c), 864);
    assert_eq!(std::mem::offset_of!(KernelParams, ptr_num_non_exiting_ctas), 920);
}

/// With the foreign blobs collected: the 31 dense GEMM kernels in list order, each with its cubin.
#[test]
fn config_table() {
    if crate::blobs::blob("fimoe/gemm/metainfo.json").is_none() {
        eprintln!("fimoe/gemm/metainfo.json not collected, skipped");
        return;
    }
    let cs = configs().unwrap();
    assert_eq!(cs.len(), 31);
    let first = cs[0].function_name.to_str().unwrap();
    // sm_103a bundles ship the `_sm100f` twins of the sm_107a kernels.
    let (sfx, sm) = if crate::BUNDLE_SM == 107 {
        ("_sm107a", CudaArch::Sm107a)
    } else {
        ("_sm100f", CudaArch::Sm100f)
    };
    assert!(crate::trtllm::twin_names(
        first.as_bytes(),
        entry0().function_name.to_bytes()
    ));
    for c in cs {
        let name = c.function_name.to_str().unwrap();
        assert!(
            name.starts_with("gemm_Bfloat16_MxE4m3MxE4m3_Fp32_") && name.ends_with(sfx),
            "{name}"
        );
        assert_eq!(c.blob, format!("fimoe/gemm/G{}.cubin", &name[1..]));
        assert!(crate::blobs::blob(&c.blob).is_some());
        assert_eq!(c.sm, sm);
        assert_eq!(c.num_threads_per_cta, 512);
    }
    assert_eq!(
        cs.iter().filter(|c| c.options.sf_layout_b == SfLayout::R8c4).count()
            + cs.iter().filter(|c| c.options.sf_layout_b == SfLayout::R128c4).count(),
        31
    );
}

/// The shapes of the validity A/B (the reference side prints the same shapes in the same order).
pub(super) const VALID_N: [i64; 10] = [128, 256, 384, 640, 1024, 2048, 2064, 9216, 12288, 248320];
pub(super) const VALID_K: [i64; 11] = [96, 128, 256, 384, 512, 768, 1024, 1536, 2048, 4096, 100];
pub(super) const VALID_M: [i64; 15] = [0, 1, 3, 8, 16, 64, 128, 129, 256, 512, 1024, 4096, 32768, 65536, 200000];

/// Validity A/B, Rust side (host only). `Q36K_TRTLLM_AB_OUT=<dir> cargo test --release -p q36k
/// trtllm::gemm::tests::ab_dump -- --ignored --exact` writes <dir>/valid-rust.txt: isValidConfig and
/// getWorkspaceSizeInBytes per config and shape, also with the config forced to GMEM split-K. (A launch A/B drives
/// `_q36k.gemm.mxfp8_with_tactic` (crates/q36k-py) from a reference program.)
#[test]
#[ignore]
fn ab_dump() {
    use std::fmt::Write as _;
    let Ok(dir) = std::env::var("Q36K_TRTLLM_AB_OUT") else {
        eprintln!("Q36K_TRTLLM_AB_OUT not set, skipped");
        return;
    };
    // Q36K_TRTLLM_METAINFO=<metainfo.json>: the table from a file (host-only valid table without embedded blobs).
    let owned: Vec<GemmConfig>;
    let cs: &[GemmConfig] = match std::env::var("Q36K_TRTLLM_METAINFO") {
        Ok(p) => {
            owned = serde_json::from_slice::<Meta>(&std::fs::read(p).unwrap())
                .unwrap()
                .entries;
            &owned
        }
        Err(_) => configs().unwrap(),
    };
    let mut v = String::new();
    for &n in &VALID_N {
        for &k in &VALID_K {
            for &m in &VALID_M {
                for (i, c) in cs.iter().enumerate() {
                    let d = make_data(m, n, k);
                    let mut g = c.clone();
                    g.options.split_k = SplitK::Gmem;
                    g.options.cluster_dim_z = 1;
                    writeln!(
                        v,
                        "V {i} {n} {k} {m} {} {} {}",
                        u8::from(is_valid_config(c, &d).unwrap()),
                        workspace_size_in_bytes(c, &d),
                        workspace_size_in_bytes(&g, &d)
                    )
                    .unwrap();
                }
            }
        }
    }
    std::fs::write(format!("{dir}/valid-rust.txt"), v).unwrap();
}
