// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from trtllmGen_gemm_export/Enums.h, an export header distributed with FlashInfer 0.7.4's prebuilt
// cubins (flashinfer-cubin, https://github.com/flashinfer-ai/flashinfer; Copyright (c) 1993-2026 NVIDIA CORPORATION &
// AFFILIATES, Apache-2.0): translated from C++ to Rust.

//! Enums.h of the trtllm-gen dense GEMM export (`gemm::gemm` enums and their predicates). Values are the upstream
//! ones, so metainfo.json numbers map one to one.
use crate::trtllm::gen::{cenum, enum_from_json};
use serde::{Deserialize, Deserializer};

cenum!(
    /// gemm::AllReduceAlgo.
    AllReduceAlgo: u32 {
        None = 0,
        OneShot = 1,
        TwoShot = 2,
    }
);

cenum!(
    /// gemm::MatrixLayout.
    MatrixLayout: i32 {
        MajorK = 0,
        MajorMn = 1,
        BlockMajorK = 2,
    }
);

cenum!(
    /// gemm::SplitK.
    SplitK: u32 {
        None = 0,
        Gmem = 1,
        Dsmem = 2,
    }
);

cenum!(
    /// gemm::BiasType.
    BiasType: u32 {
        None = 0,
        M = 1,
        N = 2,
        Mn = 3,
    }
);

cenum!(
    /// gemm::FusedBiasShuffleMode.
    FusedBiasShuffleMode: u32 {
        None = 0,
        Shuffle = 1,
        ReorderAndShuffle = 2,
    }
);

cenum!(
    /// gemm::EltwiseActType.
    EltwiseActType: i32 {
        None = 0,
        Gelu = 1,
        Relu2 = 2,
        Silu = 3,
    }
);

cenum!(
    /// gemm::TileScheduler.
    TileScheduler: i32 {
        Static = 0,
        Persistent = 1,
        StaticPersistent = 2,
        PersistentSm90 = 3,
    }
);

cenum!(
    /// gemm::SchedHostTask.
    SchedHostTask: i32 {
        SelfTask = 0,
        LoadA = 1,
        LoadB = 2,
        LoadSfA = 3,
        LoadSfB = 4,
    }
);

cenum!(
    /// gemm::CtaSwizzleType.
    CtaSwizzleType: u32 {
        RasterizeAlongM = 0,
        RasterizeAlongN = 1,
        ZigZagAlongM2 = 2,
        ZigZagAlongN2 = 3,
        ZigZagAlongM4 = 4,
        ZigZagAlongN4 = 5,
    }
);

/// doesSplitKUseGmem.
pub fn does_split_k_use_gmem(mode: SplitK) -> bool {
    mode == SplitK::Gmem
}

/// doesSplitKUseDsmem.
pub fn does_split_k_use_dsmem(mode: SplitK) -> bool {
    mode == SplitK::Dsmem
}

/// isBiasTypeNone.
pub fn is_bias_type_none(t: BiasType) -> bool {
    t == BiasType::None
}

/// isBiasTypeN.
pub fn is_bias_type_n(t: BiasType) -> bool {
    t == BiasType::N
}

/// isBiasTypeM.
pub fn is_bias_type_m(t: BiasType) -> bool {
    t == BiasType::M
}

/// isBiasTypeMn.
pub fn is_bias_type_mn(t: BiasType) -> bool {
    t == BiasType::Mn
}

/// usesFusedBiasShuffle.
pub fn uses_fused_bias_shuffle(mode: FusedBiasShuffleMode) -> bool {
    mode != FusedBiasShuffleMode::None
}

/// usesFusedBiasReorder.
pub fn uses_fused_bias_reorder(mode: FusedBiasShuffleMode) -> bool {
    mode == FusedBiasShuffleMode::ReorderAndShuffle
}

/// isPersistentScheduler.
pub fn is_persistent_scheduler(s: TileScheduler) -> bool {
    matches!(
        s,
        TileScheduler::Persistent | TileScheduler::StaticPersistent | TileScheduler::PersistentSm90
    )
}

/// supportsCleanEarlyExit.
pub fn supports_clean_early_exit(swizzle: CtaSwizzleType, batch_m: bool, _scheduler: TileScheduler) -> bool {
    if batch_m {
        swizzle == CtaSwizzleType::RasterizeAlongN
    } else {
        swizzle == CtaSwizzleType::RasterizeAlongM
    }
}
