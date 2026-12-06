// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Derived from FlashInfer 0.7.4 (https://github.com/flashinfer-ai/flashinfer)
// csrc/fused_moe/trtllm_backend/{trtllm_fused_moe_routing_runner.cu,trtllm_fused_moe_routing_custom.cuh,
// trtllm_fused_moe_routing_common.cu} and include/flashinfer/trtllm/fused_moe/{RoutingCustomPolicy.cuh,
// RoutingDevKernel.h,RoutingKernel.h} (Copyright (c) 2022-2026, NVIDIA CORPORATION, Apache-2.0): translated from C++
// to Rust and modified (only the routing methods this engine uses).

//! FlashInfer routing: `Routing::Runner::run` (trtllm_fused_moe_routing_runner.cu) for the routingCustom methods q36k
//! reaches (Renormalize / RenormalizeNaive: PreProc None + PostProc Softmax), `routingCustom::run` and its launchers
//! (trtllm_fused_moe_routing_custom.cuh), `runPostTopKPipeline` (trtllm_fused_moe_routing_common.cu), the dispatch of
//! RoutingCustomPolicy.cuh (PolicyTraits tiers, dispatchTierPairs, LAUNCH_ROUTING_CUSTOM(_NO_POLICY)) and
//! RoutingDevKernel.h (LAUNCH_ROUTING_WITH_POLICIES, LAUNCH_PDL_ROUTING).
//!
//! The policy pair is fixed: Runner::run maps Renormalize / RenormalizeNaive to (None, Softmax) and
//! runPostTopKPipeline sets (None, Softmax) too, so dispatchRoutingPolicy always yields NoOpPreprocess +
//! SoftmaxPostprocess; the utility kernels (init / histogram / offsets / coop) use NoOpPreprocess + NoOpPostprocess.
//! The other routing methods are not supported (their kernels' KernelParams carry policy parameters): run() returns an
//! error for them.
#![allow(non_snake_case)]
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{LazyLock, Mutex, OnceLock};

use super::{
    fi_error, fi_warn, get_multi_processor_count, get_sm_version, icheck_error, kernel_by_key, launch_params,
    static_once, Site,
};
use crate::cubins::Kernel;
use crate::ffi::CUstream;
use crate::trtllm::gen::Dtype;
use crate::trtllm::Error;

const RUNNER: &str = "src/trtllm_fused_moe_routing_runner.cu";
const CUSTOM: &str = "src/trtllm_fused_moe_routing_custom.cuh";
const COMMON: &str = "src/trtllm_fused_moe_routing_common.cu";
const POLICY: &str = "include/flashinfer/trtllm/fused_moe/RoutingCustomPolicy.cuh";
const ROUTING_KERNEL: &str = "include/flashinfer/trtllm/fused_moe/RoutingKernel.cuh";

// RoutingKernel.cuh
const WARP_SIZE: i32 = 32;
const NUM_BLOCKS_PER_CLUSTER: i32 = 8;
const NUM_ELTS_PER_OFFSET_TILE_PER_THREAD: i32 = 8;
const DEFAULT_RESERVED_SMS_FOR_OVERLAPPING: i64 = 8;
const RESERVED_SMS_FOR_OVERLAPPING_ENV: &str = "FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS";

// RoutingCustomPolicy.cuh (routingCustom)
const NUM_EXPERTS_128: i32 = 128;
const NUM_EXPERTS_160: i32 = 160;
const NUM_EXPERTS_256: i32 = 256;
const NUM_EXPERTS_384: i32 = 384;
const NUM_EXPERTS_512: i32 = 512;
const NUM_EXPERTS_576: i32 = 576;
const NUM_EXPERTS_896: i32 = 896;
const NUM_EXPERTS_1024: i32 = 1024;
const MAX_SUPPORTED_EXPERTS: i32 = 2048;
const NUM_TOP_8: i32 = 8;
const NUM_TOP_16: i32 = 16;
const MAX_SUPPORTED_TOP_EXPERTS: i32 = 32;
const NUM_THREADS: i32 = 1024;
const NUM_WARPS: i32 = NUM_THREADS / WARP_SIZE;
const MAX_NUM_TOKENS_SINGLE_CLUSTER: i32 = NUM_BLOCKS_PER_CLUSTER * NUM_THREADS;
const MAX_NUM_TOKENS_SINGLE_CLUSTER_SCORES: i32 = NUM_BLOCKS_PER_CLUSTER * NUM_WARPS;
const BLOCK_KERNEL_MAX_NUM_TOKENS: i32 = 4;
const DYN_BLOCK_KERNEL_MAX_NUM_TOKENS: i32 = 16;
const DYN_BLOCK_KERNEL_MAX_NUM_EXPERTS: i32 = 512;

// trtllm_fused_moe_routing_custom.cuh
const CLUSTER_BLOCK_DIM_256: i32 = NUM_EXPERTS_256;
const CLUSTER_BLOCK_DIM_512: i32 = NUM_EXPERTS_512;
const CLUSTER_BLOCK_DIM_1024: i32 = NUM_THREADS;
const MAX_NUM_TOKENS_CLUSTER_SCORES_256: i32 = NUM_BLOCKS_PER_CLUSTER * (CLUSTER_BLOCK_DIM_256 / WARP_SIZE);
const MAX_NUM_TOKENS_CLUSTER_SCORES_512: i32 = NUM_BLOCKS_PER_CLUSTER * (CLUSTER_BLOCK_DIM_512 / WARP_SIZE);
const BLOCK_SCORES_KERNEL_BLOCK_DIM: i32 = 256; // kBlockScoresKernelBlockDim
const HISTOGRAM_SCORES_BLOCK_DIM: i32 = NUM_EXPERTS_256;

/// topk::isInHighExpertLaneOwnedTopKRange (RoutingKernelTopK.cuh).
fn is_in_high_expert_lane_owned_topk_range(num_experts: i32, num_top_experts: i32) -> bool {
    (512..=1024).contains(&num_experts) && (9..=16).contains(&num_top_experts)
}

/// PolicyTraits<NoOpPreprocess, SoftmaxPostprocess>::Pairs.
const SOFTMAX_TIERS: &[(i32, i32)] = &[
    (128, 4),
    (128, 8),
    (160, 8),
    (256, 8),
    (256, 16),
    (512, 8),
    (512, 16),
    (512, 22),
    (512, 32),
    (576, 8),
    (768, 32),
    (896, 16),
    (1024, 32),
    (2048, 32),
];

/// HistogramScoresPolicyTraits<NoOpPreprocess, SoftmaxPostprocess>::Pairs.
const HISTOGRAM_SCORES_SOFTMAX_TIERS: &[(i32, i32)] = &[
    (128, 4),
    (128, 8),
    (160, 8),
    (256, 8),
    (256, 16),
    (512, 8),
    (512, 16),
    (512, 22),
    (512, 32),
    (576, 8),
    (768, 32),
    (1024, 32),
    (1536, 32),
    (2048, 32),
];

const POLICY_NAME: &str = "NoOpPreprocess+SoftmaxPostprocess";

/// RoutingMethodType (runner.h).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i64)]
#[allow(dead_code)] // runner.h values; q36k passes RenormalizeNaive
pub(crate) enum RoutingMethodType {
    Default = 0,
    Renormalize = 1,
    DeepSeekV3 = 2,
    Llama4 = 3,
    RenormalizeNaive = 4,
    TopK = 5,
    SigmoidRenorm = 6,
    MiniMax2 = 7,
    Sigmoid = 8,
    TopKSigmoid = 9,
    Unspecified = 10,
}

impl RoutingMethodType {
    /// serializeMoeRoutingMethodType.
    fn serialize(self) -> &'static str {
        use RoutingMethodType::*;
        match self {
            Default => "Default",
            Renormalize => "Renormalize",
            DeepSeekV3 => "DeepSeekV3",
            Llama4 => "Llama4",
            RenormalizeNaive => "RenormalizeNaive",
            TopK => "TopK",
            SigmoidRenorm => "SigmoidRenorm",
            MiniMax2 => "MiniMax2",
            Sigmoid => "Sigmoid",
            TopKSigmoid => "TopKSigmoid",
            Unspecified => "InvalidRountingMethod",
        }
    }
}

/// The arguments of Routing::Runner::run plus the runner's mTileTokensDim (Runner(tileTokensDim)).
#[allow(dead_code)] // every Runner::run parameter, read or not
pub(crate) struct RunArgs {
    pub tile_tokens_dim: i32,
    pub routing_logits: *mut c_void,
    pub routing_bias: *mut c_void,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub num_fused_shared_expert: i32,
    pub n_group: i32,
    pub topk_group: i32,
    pub local_expert_offset: i32,
    pub local_num_experts: i32,
    pub routed_scaling_factor: f32,
    pub routing_expert_indexes: *mut i32,
    pub expert_count_histogram: *mut i32,
    pub permuted_idx_size: *mut i32,
    pub expanded_idx_to_permuted_idx: *mut i32,
    pub permuted_idx_to_expanded_idx: *mut i32,
    pub permuted_idx_to_token_idx: *mut i32,
    pub expert_ids: *mut i32,
    pub expert_weights: *mut c_void,
    /// Unused by the routingCustom methods (Runner::run never stores it in the routing Data).
    pub num_tokens_per_expert: *mut i32,
    pub cta_idx_xy_to_batch_idx: *mut i32,
    pub cta_idx_xy_to_mn_limit: *mut i32,
    pub num_non_exiting_ctas: *mut i32,
    pub dtype_elt: Dtype,
    pub dtype_bias: Dtype,
    pub use_routing_scales_on_input: bool,
    pub use_deep_seek_fp8: bool,
    pub routing_method_type: RoutingMethodType,
    pub stream: CUstream,
    pub dtype_logits: Dtype,
    pub norm_topk_prob: bool,
    pub routing_replay_out: *mut i16,
    pub enable_pdl: bool,
}

/// The routingCustom::Data fields Runner::run sets for (None, Softmax); the other DataBase / routingCustom::Data
/// members keep their defaults (mUseContiguousRouteWindows false, fused-shared-expert fields 0,
/// mPtrNumTokensPerExpert null) and are written as such into KernelParams.
#[derive(Clone, Copy)]
struct Data {
    use_pdl: bool,
    ptr_expert_counts: *mut i32,
    ptr_permuted_idx_size: *mut i32,
    ptr_expanded_idx_to_permuted_idx: *mut i32,
    ptr_permuted_idx_to_expanded_idx: *mut i32,
    ptr_permuted_idx_to_token_idx: *mut i32,
    ptr_topk_weights: *mut c_void,
    ptr_topk_ids: *mut i32,
    ptr_topk_packed: *mut c_void,
    ptr_scores: *const c_void,
    ptr_cta_idx_xy_to_batch_idx: *mut i32,
    ptr_cta_idx_xy_to_mn_limit: *mut i32,
    ptr_num_non_exiting_ctas: *mut i32,
    num_tokens: i32,
    num_experts: i32,
    top_k: i32,
    tile_tokens_dim: i32,
    padding_log2: i32,
    local_experts_start_idx: i32,
    local_experts_stride_log2: i32,
    num_local_experts: i32,
    ptr_routing_replay_out: *mut i16,
    dtype_output: Dtype,
    dtype_input: Dtype,
}

/// routingCustom::KernelParams<InputT, OutputT, MaxNumExperts, MaxNumTopExperts, TopKExpertSelect<Pre, Post>> for
/// the policy pairs with empty Params (layout independent of the template arguments). Zero here: padding 2..8,
/// 140..144, 153..160, 182..184 and mExpertSelectParams (180..182, two empty structs).
#[repr(C)]
pub(crate) struct KernelParams {
    pub mUsePdl: bool,
    pub mIsPow2: bool,
    pub mPtrExpertCounts: *mut i32,
    pub mPtrPermutedIdxSize: *mut i32,
    pub mPtrExpandedIdxToPermutedIdx: *mut i32,
    pub mPtrPermutedIdxToExpandedIdx: *mut i32,
    pub mPtrPermutedIdxToTokenIdx: *mut i32,
    pub mPtrCtaIdxXyToBatchIdx: *mut i32,
    pub mPtrCtaIdxXyToMnLimit: *mut i32,
    pub mPtrNumNonExitingCtas: *mut i32,
    pub mPtrTopKWeights: *mut c_void,
    pub mPtrTopKIds: *mut i32,
    pub mPtrScores: *const c_void,
    pub mNumTokens: i32,
    pub mNumExperts: i32,
    pub mPaddingLog2: i32,
    pub mTileTokensDim: i32,
    pub mLocalExpertsStartIdx: i32,
    pub mLocalExpertsStrideLog2: i32,
    pub mNumLocalExperts: i32,
    pub mNumFusedSharedExperts: i32,
    pub mSharedExpertTokenOffset: i32,
    pub mSharedExpertNumTokens: i32,
    pub mTotalExpertsPerToken: i32,
    pub mPtrRoutingReplayOut: *mut i16,
    pub mUseContiguousRouteWindows: bool,
    pub mPtrNumTokensPerExpert: *mut i32,
    pub mPtrTopKPacked: *mut c_void,
    pub mTopK: i32,
    pub mExpertSelectParams: [u8; 2],
}

impl KernelParams {
    /// setKernelParams (setBaseParams + mPtrTopKPacked + mTopK; empty policy Params).
    fn set(d: &Data) -> Self {
        KernelParams {
            mUsePdl: d.use_pdl,
            mIsPow2: d.padding_log2 > 0,
            mPtrExpertCounts: d.ptr_expert_counts,
            mPtrPermutedIdxSize: d.ptr_permuted_idx_size,
            mPtrExpandedIdxToPermutedIdx: d.ptr_expanded_idx_to_permuted_idx,
            mPtrPermutedIdxToExpandedIdx: d.ptr_permuted_idx_to_expanded_idx,
            mPtrPermutedIdxToTokenIdx: d.ptr_permuted_idx_to_token_idx,
            mPtrCtaIdxXyToBatchIdx: d.ptr_cta_idx_xy_to_batch_idx,
            mPtrCtaIdxXyToMnLimit: d.ptr_cta_idx_xy_to_mn_limit,
            mPtrNumNonExitingCtas: d.ptr_num_non_exiting_ctas,
            mPtrTopKWeights: d.ptr_topk_weights,
            mPtrTopKIds: d.ptr_topk_ids,
            mPtrScores: d.ptr_scores,
            mNumTokens: d.num_tokens,
            mNumExperts: d.num_experts,
            mPaddingLog2: d.padding_log2,
            mTileTokensDim: d.tile_tokens_dim,
            mLocalExpertsStartIdx: d.local_experts_start_idx,
            mLocalExpertsStrideLog2: d.local_experts_stride_log2,
            mNumLocalExperts: d.num_local_experts,
            mNumFusedSharedExperts: 0,
            mSharedExpertTokenOffset: 0,
            mSharedExpertNumTokens: 0,
            mTotalExpertsPerToken: 0,
            mPtrRoutingReplayOut: d.ptr_routing_replay_out,
            mUseContiguousRouteWindows: false,
            mPtrNumTokensPerExpert: std::ptr::null_mut(),
            mPtrTopKPacked: d.ptr_topk_packed,
            mTopK: d.top_k,
            mExpertSelectParams: [0; 2],
        }
    }
}

// ---- kernel instances ----------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Kind {
    Block,
    DynBlock,
    /// routingIndicesClusterKernel<KernelParams, ClusterBlockDim>.
    Cluster(i32),
    HistogramScores,
    BlockScores,
    Coop,
    InitExpertCounts,
    Histogram,
    Offsets,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Policy {
    NoOpSoftmax,
    NoOpNoOp,
}

/// Kernel, InputT, OutputT, MaxNumExperts, MaxNumTopExperts, policy pair.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Inst(Kind, &'static str, &'static str, i32, i32, Policy);

static CACHE: LazyLock<Mutex<HashMap<Inst, Option<Kernel>>>> = LazyLock::new(Default::default);

fn kernel(i: Inst) -> Result<Kernel, Error> {
    kernel_by_key(&CACHE, i, || {
        let post = match i.5 {
            Policy::NoOpSoftmax => "SoftmaxPostprocess",
            Policy::NoOpNoOp => "NoOpPostprocess",
        };
        let kp = format!(
            "moe::dev::routing::routingCustom::KernelParams<{}, {}, {}, {}, moe::dev::routing::TopKExpertSelect<\
             moe::dev::routing::NoOpPreprocess, moe::dev::routing::{post}>>",
            i.1, i.2, i.3, i.4
        );
        let (ns, name) = match i.0 {
            Kind::Block => ("routingCustom::", "routingIndicesBlockKernel"),
            Kind::DynBlock => ("routingCustom::", "routingIndicesDynBlockKernel"),
            Kind::Cluster(cbd) => {
                return format!("moe::dev::routing::routingCustom::routingIndicesClusterKernel<{kp}, {cbd}>")
            }
            Kind::HistogramScores => ("routingCustom::", "routingIndicesHistogramScoresKernel"),
            Kind::BlockScores => ("routingCustom::", "routingIndicesBlockScoresKernel"),
            Kind::Coop => ("", "routingIndicesCoopKernel"),
            Kind::InitExpertCounts => ("", "routingInitExpertCounts"),
            Kind::Histogram => ("", "routingIndicesHistogramKernel"),
            Kind::Offsets => ("", "routingIndicesOffsetsKernel"),
        };
        format!("moe::dev::routing::{ns}{name}<{kp}>")
    })
}

/// LAUNCH_ROUTING_WITH_POLICIES -> LAUNCH_PDL_ROUTING: (InputT, OutputT) from mDtypeOutput / mDtypeInput, then the
/// launch with attributes {PSS = mUsePdl, cooperative = coop}.
#[allow(clippy::too_many_arguments)]
fn launch_with_policies(
    d: &Data,
    coop: bool,
    kind: Kind,
    num_blocks: i32,
    num_threads: i32,
    smem: i32,
    stream: CUstream,
    policy: Policy,
    e: i32,
    k: i32,
    site: Site,
) -> Result<(), Error> {
    let (input, output) = if d.dtype_output == Dtype::Fp32 {
        ("float", "float")
    } else if d.dtype_output == Dtype::Bfloat16 && d.dtype_input == Dtype::Fp32 {
        ("float", "__nv_bfloat16")
    } else if d.dtype_output == Dtype::Bfloat16 {
        ("__nv_bfloat16", "__nv_bfloat16")
    } else {
        fi_warn(site.0, site.1, site.2, "Unsupported dtypeOutput");
        return Ok(());
    };
    let kern = kernel(Inst(kind, input, output, e, k, policy))?;
    let params = KernelParams::set(d);
    launch_params(
        kern,
        [num_blocks as u32, 1, 1],
        [num_threads as u32, 1, 1],
        smem,
        stream,
        d.use_pdl,
        coop,
        &params,
        site,
    )
}

/// routingCustom::getMaxNumExperts.
fn get_max_num_experts(num_experts: i32) -> i32 {
    for t in [
        NUM_EXPERTS_128,
        NUM_EXPERTS_160,
        NUM_EXPERTS_256,
        NUM_EXPERTS_384,
        NUM_EXPERTS_512,
        NUM_EXPERTS_576,
        NUM_EXPERTS_896,
        NUM_EXPERTS_1024,
        MAX_SUPPORTED_EXPERTS,
    ] {
        if num_experts <= t {
            return t;
        }
    }
    fi_warn("getMaxNumExperts", POLICY, 768, "Unsupported numExperts");
    0
}

/// dispatchTierPairs: the first tier with numExperts <= E and topK <= K.
fn dispatch_tier(tiers: &[(i32, i32)], d: &Data) -> Option<(i32, i32)> {
    tiers.iter().copied().find(|&(e, k)| d.num_experts <= e && d.top_k <= k)
}

/// queryDispatchedMaxExperts.
fn query_dispatched_max_experts(d: &Data) -> i32 {
    let result = get_max_num_experts(d.num_experts);
    dispatch_tier(SOFTMAX_TIERS, d).map_or(result, |(e, _)| e)
}

/// queryPolicyHasCompiledTier.
fn query_policy_has_compiled_tier(d: &Data) -> bool {
    dispatch_tier(SOFTMAX_TIERS, d).is_some()
}

/// The "No compiled tier covers numExperts=%d topK=%d for policy %s. Add a Tier<%d, %d> ..." warning of
/// LAUNCH_ROUTING_CUSTOM_WITH_CONFIG (FLASHINFER_WARN streams the arguments after the literal format).
fn warn_no_tier(d: &Data, site: Site) {
    let m = get_max_num_experts(d.num_experts);
    fi_warn(
        site.0,
        site.1,
        site.2,
        &format!(
            "No compiled tier covers numExperts=%d topK=%d for policy %s. Add a Tier<%d, %d> to the corresponding \
             PolicyTraits in RoutingCustomPolicy.cuh.{}{}{}{}{}",
            d.num_experts, d.top_k, POLICY_NAME, m, d.top_k
        ),
    );
}

/// LAUNCH_ROUTING_CUSTOM (DefaultRoutingLaunchConfig: blockDim = max(numThreads, min(tier E, 1024))).
fn launch_routing_custom(
    d: &Data,
    kind: Kind,
    num_blocks: i32,
    num_threads: i32,
    smem: i32,
    stream: CUstream,
    site: Site,
) -> Result<(), Error> {
    match dispatch_tier(SOFTMAX_TIERS, d) {
        Some((e, k)) => {
            let threads = num_threads.max(e.min(1024));
            launch_with_policies(
                d,
                false,
                kind,
                num_blocks,
                threads,
                smem,
                stream,
                Policy::NoOpSoftmax,
                e,
                k,
                site,
            )
        }
        None => {
            warn_no_tier(d, site);
            Ok(())
        }
    }
}

/// LAUNCH_ROUTING_CUSTOM_NO_POLICY: NoOp/NoOp, NumTop8Experts, expert tier from numExperts.
fn launch_no_policy(
    d: &Data,
    kind: Kind,
    num_blocks: i32,
    num_threads: i32,
    stream: CUstream,
    site: Site,
) -> Result<(), Error> {
    for t in [
        NUM_EXPERTS_128,
        NUM_EXPERTS_160,
        NUM_EXPERTS_256,
        NUM_EXPERTS_384,
        NUM_EXPERTS_512,
        NUM_EXPERTS_576,
        NUM_EXPERTS_896,
        NUM_EXPERTS_1024,
        MAX_SUPPORTED_EXPERTS,
    ] {
        if d.num_experts <= t {
            return launch_with_policies(
                d,
                false,
                kind,
                num_blocks,
                num_threads,
                0,
                stream,
                Policy::NoOpNoOp,
                t,
                NUM_TOP_8,
                site,
            );
        }
    }
    fi_warn(site.0, site.1, site.2, "Unsupported numExperts");
    Ok(())
}

// ---- launchers (trtllm_fused_moe_routing_custom.cuh) ---------------------------------------------------------------

fn launch_block_kernel(d: &Data, stream: CUstream) -> Result<bool, Error> {
    let num_threads_block = 1024.min(query_dispatched_max_experts(d));
    launch_routing_custom(
        d,
        Kind::Block,
        1,
        num_threads_block,
        0,
        stream,
        ("launchBlockKernel", CUSTOM, 328),
    )?;
    Ok(query_policy_has_compiled_tier(d))
}

fn launch_dyn_block_kernel(d: &Data, _num_threads_hist: u32, stream: CUstream) -> Result<bool, Error> {
    let max_experts = query_dispatched_max_experts(d);
    let num_slots = d.num_tokens * max_experts;
    let smem = num_slots + num_slots * 2 + 128 + 2 * (max_experts / WARP_SIZE) * 4;
    let threads = (d.num_tokens * WARP_SIZE).max(max_experts).min(1024);
    launch_routing_custom(
        d,
        Kind::DynBlock,
        1,
        threads,
        smem,
        stream,
        ("launchDynBlockKernel", CUSTOM, 667),
    )?;
    Ok(query_policy_has_compiled_tier(d))
}

/// FilterClusterTiers<ClusterBlockDim>::IsValid.
fn cluster_tier_valid(cbd: i32, e: i32, k: i32) -> bool {
    e <= cbd
        || e % cbd == 0
        || (is_in_high_expert_lane_owned_topk_range(e, k) && ((e + cbd - 1) / cbd * cbd - e) <= 4 * WARP_SIZE)
}

/// launchClusterKernelForPolicy<ClusterBlockDim, NoOpPreprocess, SoftmaxPostprocess> -> launchClusterKernelForTier ->
/// launchClusterKernelInstance (grid NumBlocksPerCluster, block ClusterBlockDim, no dynamic smem; the cluster shape
/// is the kernel's __cluster_dims__).
fn launch_cluster_kernel_for_policy(d: &Data, cbd: i32, stream: CUstream) -> Result<bool, Error> {
    let tier = SOFTMAX_TIERS
        .iter()
        .copied()
        .filter(|&(e, k)| cluster_tier_valid(cbd, e, k))
        .find(|&(e, k)| d.num_experts <= e && d.top_k <= k);
    let Some((e, k)) = tier else {
        fi_warn(
            "launchClusterKernelForPolicy",
            CUSTOM,
            857,
            &format!("No tier covers numExperts=%d topK=%d{}{}", d.num_experts, d.top_k),
        );
        return Ok(false);
    };
    let site = ("launchClusterKernelInstance", CUSTOM, 823);
    let (input, output) = if d.dtype_output == Dtype::Fp32 {
        ("float", "float")
    } else if d.dtype_output == Dtype::Bfloat16 && d.dtype_input == Dtype::Fp32 {
        ("float", "__nv_bfloat16")
    } else if d.dtype_output == Dtype::Bfloat16 {
        ("__nv_bfloat16", "__nv_bfloat16")
    } else {
        fi_warn("launchClusterKernelForTier", CUSTOM, 842, "Unsupported dtypeOutput");
        return Ok(true);
    };
    let kern = kernel(Inst(Kind::Cluster(cbd), input, output, e, k, Policy::NoOpSoftmax))?;
    let params = KernelParams::set(d);
    launch_params(
        kern,
        [NUM_BLOCKS_PER_CLUSTER as u32, 1, 1],
        [cbd as u32, 1, 1],
        0,
        stream,
        d.use_pdl,
        false,
        &params,
        site,
    )?;
    Ok(true)
}

fn launch_cluster_kernel_block_dim_1024(d: &Data, stream: CUstream) -> Result<bool, Error> {
    // (Pre, Post) is always (None, Softmax) here: useNoOpSoftmaxScores == (mPtrScores != nullptr).
    if !d.ptr_scores.is_null() {
        return launch_cluster_kernel_for_policy(d, CLUSTER_BLOCK_DIM_1024, stream);
    }
    launch_routing_custom(
        d,
        Kind::Cluster(NUM_THREADS),
        NUM_BLOCKS_PER_CLUSTER,
        NUM_THREADS,
        0,
        stream,
        ("launchClusterKernelBlockDim1024", CUSTOM, 893),
    )?;
    Ok(query_policy_has_compiled_tier(d))
}

fn launch_cluster_kernel(d: &Data, stream: CUstream) -> Result<bool, Error> {
    let use_wide_permutation_cluster = d.ptr_scores.is_null()
        && is_in_high_expert_lane_owned_topk_range(d.num_experts, d.top_k)
        && d.num_tokens >= 32
        && d.num_tokens <= 64;
    if use_wide_permutation_cluster {
        return launch_cluster_kernel_for_policy(d, CLUSTER_BLOCK_DIM_512, stream);
    }
    if d.num_tokens <= MAX_NUM_TOKENS_CLUSTER_SCORES_256 {
        return launch_cluster_kernel_for_policy(d, CLUSTER_BLOCK_DIM_256, stream);
    }
    if d.num_tokens <= MAX_NUM_TOKENS_CLUSTER_SCORES_512 {
        return launch_cluster_kernel_for_policy(d, CLUSTER_BLOCK_DIM_512, stream);
    }
    launch_cluster_kernel_block_dim_1024(d, stream)
}

/// HistogramScoresLaunchConfig<E, K>: (blockDim, gridDim).
fn histogram_scores_launch_config(d: &Data, e: i32, num_blocks: i32) -> (i32, i32) {
    let default_block_dim = e.min(1024);
    if default_block_dim > HISTOGRAM_SCORES_BLOCK_DIM {
        let block_dim = HISTOGRAM_SCORES_BLOCK_DIM;
        let num_warps_block = block_dim / WARP_SIZE;
        let max_block_scale = (default_block_dim + block_dim - 1) / block_dim;
        let token_blocks = (d.num_tokens + num_warps_block - 1) / num_warps_block;
        let scaled_max_blocks = num_blocks * max_block_scale;
        let selected = token_blocks.min(scaled_max_blocks);
        (block_dim, if selected > 0 { selected } else { 1 })
    } else {
        (default_block_dim, num_blocks)
    }
}

fn launch_histogram_scores_kernel(
    d: &Data,
    max_num_blocks: u32,
    _num_threads_hist: u32,
    stream: CUstream,
) -> Result<bool, Error> {
    let Some((e, k)) = dispatch_tier(HISTOGRAM_SCORES_SOFTMAX_TIERS, d) else {
        fi_warn(
            "operator()",
            CUSTOM,
            1099,
            &format!(
                "No tier covers numExperts=%d topK=%d for policy %s in launchHistogramScoresKernel{}{}{}",
                d.num_experts, d.top_k, POLICY_NAME
            ),
        );
        return Ok(false);
    };
    let (threads, blocks) = histogram_scores_launch_config(d, e, max_num_blocks as i32);
    launch_with_policies(
        d,
        false,
        Kind::HistogramScores,
        blocks,
        threads,
        0,
        stream,
        Policy::NoOpSoftmax,
        e,
        k,
        ("operator()", CUSTOM, 1091),
    )?;
    Ok(true)
}

fn launch_block_scores_kernel(d: &Data, stream: CUstream) -> Result<bool, Error> {
    let Some((e, k)) = dispatch_tier(SOFTMAX_TIERS, d) else {
        fi_warn(
            "operator()",
            CUSTOM,
            1407,
            &format!(
                "No compiled tier covers numExperts=%d topK=%d for policy %s in launchBlockScoresKernel.{}{}{}",
                d.num_experts, d.top_k, POLICY_NAME
            ),
        );
        return Ok(false);
    };
    launch_with_policies(
        d,
        false,
        Kind::BlockScores,
        d.num_tokens,
        BLOCK_SCORES_KERNEL_BLOCK_DIM,
        0,
        stream,
        Policy::NoOpSoftmax,
        e,
        k,
        ("operator()", CUSTOM, 1400),
    )?;
    Ok(true)
}

fn launch_coop_kernel(d: &Data, num_blocks_coop: i32, num_threads_hist: u32, stream: CUstream) -> Result<(), Error> {
    let site = ("launchCoopKernel", CUSTOM, 1453);
    let coop = |e: i32, k: i32| {
        launch_with_policies(
            d,
            true,
            Kind::Coop,
            num_blocks_coop,
            num_threads_hist as i32,
            0,
            stream,
            Policy::NoOpNoOp,
            e,
            k,
            site,
        )
    };
    // launchCoopKernelTier<NumExpertsTier> (both 896 and 1024 are in the high-expert lane-owned range with K=16).
    let tier = |e: i32| {
        let expanded_idx_size = i64::from(d.num_tokens) * i64::from(d.top_k);
        let bounded_capacity = 4 * i64::from(num_blocks_coop) * i64::from(num_threads_hist);
        let use_bounded_state = d.top_k > NUM_TOP_8 && d.top_k <= NUM_TOP_16 && expanded_idx_size <= bounded_capacity;
        coop(e, if use_bounded_state { NUM_TOP_16 } else { NUM_TOP_8 })
    };
    if d.num_experts <= NUM_EXPERTS_128 {
        coop(NUM_EXPERTS_128, NUM_TOP_8)
    } else if d.num_experts <= NUM_EXPERTS_160 {
        coop(NUM_EXPERTS_160, NUM_TOP_8)
    } else if d.num_experts <= NUM_EXPERTS_256 {
        coop(NUM_EXPERTS_256, NUM_TOP_8)
    } else if d.num_experts <= NUM_EXPERTS_384 {
        coop(NUM_EXPERTS_384, NUM_TOP_8)
    } else if d.num_experts <= NUM_EXPERTS_512 {
        coop(NUM_EXPERTS_512, NUM_TOP_8)
    } else if d.num_experts <= NUM_EXPERTS_576 {
        coop(NUM_EXPERTS_576, NUM_TOP_8)
    } else if d.num_experts <= NUM_EXPERTS_896 {
        tier(NUM_EXPERTS_896)
    } else if d.num_experts <= NUM_EXPERTS_1024 {
        tier(NUM_EXPERTS_1024)
    } else {
        Err(fi_error(
            "check",
            CUSTOM,
            1481,
            &format!(
                "NotImplementedError: Coop kernel does not support numExperts > {NUM_EXPERTS_1024}, got {}",
                d.num_experts
            ),
        ))
    }
}

fn launch_init_expert_counts(d: &Data, num_threads_hist: u32, stream: CUstream) -> Result<(), Error> {
    let nth = num_threads_hist as i32;
    launch_no_policy(
        d,
        Kind::InitExpertCounts,
        (2 * d.num_experts - 1) / nth + 1,
        nth,
        stream,
        ("launchInitExpertCounts", CUSTOM, 1497),
    )
}

fn launch_histogram_kernel(d: &Data, num_blocks: i32, num_threads_hist: u32, stream: CUstream) -> Result<(), Error> {
    launch_no_policy(
        d,
        Kind::Histogram,
        num_blocks,
        num_threads_hist as i32,
        stream,
        ("launchHistogramKernel", CUSTOM, 1505),
    )
}

fn launch_offsets_kernel(d: &Data, num_blocks: i32, num_threads_hist: u32, stream: CUstream) -> Result<(), Error> {
    launch_no_policy(
        d,
        Kind::Offsets,
        num_blocks,
        num_threads_hist as i32,
        stream,
        ("launchOffsetsKernel", CUSTOM, 1513),
    )
}

// ---- cooperative launch SM counts (RoutingKernel.cuh) --------------------------------------------------------------

/// getReservedSMsForOverlappingConfig's static: (reservedSms, isSet).
static RESERVED_SMS: OnceLock<(i64, bool)> = OnceLock::new();

/// strtol(env, &end, 10) with the check end != env && *end == '\0': the value if the whole string parses.
fn strtol_full(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let neg = i < b.len() && b[i] == b'-';
    if i < b.len() && (b[i] == b'-' || b[i] == b'+') {
        i += 1;
    }
    let start = i;
    let mut v: i64 = 0;
    let mut overflow = false;
    while i < b.len() && b[i].is_ascii_digit() {
        let dgt = i64::from(b[i] - b'0');
        match v
            .checked_mul(10)
            .and_then(|x| if neg { x.checked_sub(dgt) } else { x.checked_add(dgt) })
        {
            Some(x) => v = x,
            None => overflow = true,
        }
        i += 1;
    }
    if i == start || i != b.len() {
        return None;
    }
    Some(if overflow {
        if neg {
            i64::MIN
        } else {
            i64::MAX
        }
    } else {
        v
    })
}

/// getCoopLaunchSMCounts(smCount).moeSms.
fn coop_launch_moe_sms(sm_count: i32) -> Result<i32, Error> {
    let (reserved, is_set) = static_once(&RESERVED_SMS, || {
        match std::env::var_os(RESERVED_SMS_FOR_OVERLAPPING_ENV) {
            None => Ok((DEFAULT_RESERVED_SMS_FOR_OVERLAPPING, false)),
            Some(raw) => {
                let s = raw.to_string_lossy();
                strtol_full(&s).map(|v| (v, true)).ok_or_else(|| {
                    fi_error(
                        "operator()",
                        ROUTING_KERNEL,
                        79,
                        &format!("{RESERVED_SMS_FOR_OVERLAPPING_ENV} must be an integer, got {s}"),
                    )
                })
            }
        }
    })?;
    let source = if is_set {
        RESERVED_SMS_FOR_OVERLAPPING_ENV
    } else {
        "default reserved SM count"
    };
    if !(reserved >= 0 && reserved < i64::from(sm_count)) {
        return Err(fi_error(
            "getCoopLaunchSMCounts",
            ROUTING_KERNEL,
            92,
            &format!("{source} must satisfy 0 <= value < SM count ({sm_count}), got {reserved}"),
        ));
    }
    Ok(sm_count - reserved as i32)
}

// ---- runPostTopKPipeline (trtllm_fused_moe_routing_common.cu) ------------------------------------------------------

static POST_SM_MAJOR: OnceLock<i32> = OnceLock::new();
static POST_SM_COUNT: OnceLock<i32> = OnceLock::new();

fn run_post_topk_pipeline(data: &Data, stream: CUstream) -> Result<(), Error> {
    let f = "runPostTopKPipeline";
    let mut custom = *data;
    custom.dtype_input = data.dtype_output;
    // mPreprocessType = None, mPostprocessType = Softmax (the fixed policy of this module).

    let num_threads_hist = 1024u32.min(get_max_num_experts(data.num_experts) as u32);
    let sm_major = static_once(&POST_SM_MAJOR, get_sm_version)? / 10;
    let use_static_block = data.num_tokens <= BLOCK_KERNEL_MAX_NUM_TOKENS;
    let dispatched_max_experts = query_dispatched_max_experts(&custom);
    let use_dyn_block = !use_static_block
        && data.num_tokens <= DYN_BLOCK_KERNEL_MAX_NUM_TOKENS
        && dispatched_max_experts <= DYN_BLOCK_KERNEL_MAX_NUM_EXPERTS;
    let use_single_cluster = sm_major >= 9 && data.num_tokens <= MAX_NUM_TOKENS_SINGLE_CLUSTER;

    let tier_msg = |path: &str, traits: &str| {
        format!(
            "runPostTopKPipeline: no compiled tier covers numExperts={} topK={} for the post-topK permutation \
             ({path}). Add a matching Tier<E, K> {traits} in RoutingCustomPolicy.cuh.",
            data.num_experts, data.top_k
        )
    };
    if use_dyn_block {
        if !launch_dyn_block_kernel(&custom, num_threads_hist, stream)? {
            return Err(fi_error(
                f,
                COMMON,
                93,
                &tier_msg("dyn-block path", "to PolicyTraits<NoOpPreprocess, SoftmaxPostprocess>"),
            ));
        }
    } else if use_static_block {
        if !launch_block_kernel(&custom, stream)? {
            return Err(fi_error(
                f,
                COMMON,
                100,
                &tier_msg(
                    "static-block path",
                    "to PolicyTraits<NoOpPreprocess, SoftmaxPostprocess>",
                ),
            ));
        }
    } else if use_single_cluster {
        if !launch_cluster_kernel(&custom, stream)? {
            return Err(fi_error(
                f,
                COMMON,
                107,
                &tier_msg(
                    "single-cluster path",
                    "to (Cluster)PolicyTraits<NoOpPreprocess, SoftmaxPostprocess>",
                ),
            ));
        }
    } else {
        let can_use_coop = sm_major >= 9
            && data.num_experts <= 1024
            && !data.ptr_permuted_idx_size.is_null()
            && !data.ptr_expert_counts.is_null();
        let mut use_coop = false;
        let mut num_blocks_coop = 0;
        if can_use_coop {
            let sm_count = static_once(&POST_SM_COUNT, get_multi_processor_count)?;
            num_blocks_coop = coop_launch_moe_sms(sm_count)?;
            let max_tokens_coop = (num_blocks_coop * num_threads_hist as i32 * 64) / data.top_k;
            use_coop = data.num_tokens <= max_tokens_coop;
        }
        if use_coop {
            // logCoopLaunchSMCounts: FLASHINFER_LOG_INFO is a no-op in q36k's shim.
            launch_init_expert_counts(&custom, num_threads_hist, stream)?;
            launch_coop_kernel(&custom, num_blocks_coop, num_threads_hist, stream)?;
        } else {
            if data.ptr_expert_counts.is_null() {
                return Err(fi_error(
                    f,
                    COMMON,
                    146,
                    "When #tokens is large, `mPtrExpertCounts` is a required input.",
                ));
            }
            launch_init_expert_counts(&custom, num_threads_hist, stream)?;
            let nth = num_threads_hist as i32;
            let expanded_idx_size = data.num_tokens * data.top_k;
            let histogram_elts_per_block = 8 * nth;
            let offset_elts_per_block = NUM_ELTS_PER_OFFSET_TILE_PER_THREAD * nth;
            let max_num_blocks = 1024;
            let num_blocks_histogram =
                ((expanded_idx_size + histogram_elts_per_block - 1) / histogram_elts_per_block).min(max_num_blocks);
            let num_blocks_offsets =
                ((expanded_idx_size + offset_elts_per_block - 1) / offset_elts_per_block).min(max_num_blocks);
            launch_histogram_kernel(&custom, num_blocks_histogram, num_threads_hist, stream)?;
            launch_offsets_kernel(&custom, num_blocks_offsets, num_threads_hist, stream)?;
        }
    }
    Ok(())
}

// ---- routingCustom::run --------------------------------------------------------------------------------------------

static RUN_SM_MAJOR: OnceLock<i32> = OnceLock::new();
static RUN_SM_COUNT: OnceLock<i32> = OnceLock::new();

#[derive(Clone, Copy, PartialEq, Eq)]
enum ForceMode {
    Auto,
    On,
    Off,
}

/// FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN, read once per process.
static FORCE_MODE: LazyLock<ForceMode> =
    LazyLock::new(|| match std::env::var_os("FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN") {
        None => ForceMode::Auto,
        Some(v) => match v.as_encoded_bytes() {
            b"1" | b"on" | b"ON" => ForceMode::On,
            b"0" | b"off" | b"OFF" => ForceMode::Off,
            _ => ForceMode::Auto,
        },
    });

fn run_custom(data: &Data, stream: CUstream) -> Result<(), Error> {
    let f = "run";
    if data.ptr_topk_packed.is_null() && data.ptr_scores.is_null() && data.ptr_topk_ids.is_null() {
        return Err(icheck_error(
            CUSTOM,
            1526,
            "data.mPtrTopKPacked != nullptr || data.mPtrScores != nullptr || data.mPtrTopKIds != nullptr",
            "Routing kernel requires at least one input parameter",
        ));
    }
    if data.top_k > data.num_experts {
        return Err(icheck_error(
            CUSTOM,
            1529,
            "(data.mTopK) <= (data.mNumExperts)",
            &format!(
                "Routing kernel expects topK ({}) to be <= numExperts ({}).",
                data.top_k, data.num_experts
            ),
        ));
    }

    if !data.ptr_topk_ids.is_null() || (!data.ptr_topk_packed.is_null() && data.ptr_scores.is_null()) {
        if !data.ptr_topk_ids.is_null() && data.ptr_topk_weights.is_null() {
            return Err(icheck_error(
                CUSTOM,
                1540,
                "data.mPtrTopKWeights != nullptr",
                "When mPtrTopKIds is provided, mPtrTopKWeights must also be provided for custom routing.",
            ));
        }
        return run_post_topk_pipeline(data, stream);
    }

    if data.ptr_scores.is_null() {
        return Err(icheck_error(
            CUSTOM,
            1549,
            "data.mPtrScores != nullptr",
            "Expected mPtrScores to be non-null at this point.",
        ));
    }
    if data.ptr_permuted_idx_size.is_null()
        || data.ptr_cta_idx_xy_to_batch_idx.is_null()
        || data.ptr_cta_idx_xy_to_mn_limit.is_null()
        || data.ptr_num_non_exiting_ctas.is_null()
    {
        return Err(icheck_error(
            CUSTOM,
            1551,
            "data.mPtrPermutedIdxSize != nullptr && data.mPtrCtaIdxXyToBatchIdx != nullptr && \
             data.mPtrCtaIdxXyToMnLimit != nullptr && data.mPtrNumNonExitingCtas != nullptr",
            "Custom routing kernel expects permuted idx and grouped Gemm launch config buffers",
        ));
    }
    if data.top_k > MAX_SUPPORTED_TOP_EXPERTS {
        return Err(icheck_error(
            CUSTOM,
            1554,
            "(data.mTopK) <= (static_cast<int32_t>(MaxSupportedTopExperts))",
            &format!(
                "Routing kernel expects topK experts <= {MAX_SUPPORTED_TOP_EXPERTS}, got {}",
                data.top_k
            ),
        ));
    }
    if data.num_experts > MAX_SUPPORTED_EXPERTS {
        return Err(icheck_error(
            CUSTOM,
            1557,
            "(data.mNumExperts) <= (static_cast<int32_t>(MaxSupportedExperts))",
            &format!(
                "Routing kernel expects #experts {} to be no more than {MAX_SUPPORTED_EXPERTS}.",
                data.num_experts
            ),
        ));
    }

    let sm_major = static_once(&RUN_SM_MAJOR, get_sm_version)? / 10;
    let dispatched_max_experts = query_dispatched_max_experts(data);
    // PolicyPairSupportsBlockPerToken<NoOpPreprocess, SoftmaxPostprocess>.
    let policy_supports_block_per_token = true;
    // mPreprocessType is None: the split static boundary needs a preprocess.
    let preprocess_is_none = true;

    let use_split_static_boundary = sm_major >= 9
        && data.num_tokens == BLOCK_KERNEL_MAX_NUM_TOKENS
        && data.num_experts > DYN_BLOCK_KERNEL_MAX_NUM_EXPERTS
        && is_in_high_expert_lane_owned_topk_range(data.num_experts, data.top_k)
        && policy_supports_block_per_token
        && !preprocess_is_none;
    let use_static_block = data.num_tokens <= BLOCK_KERNEL_MAX_NUM_TOKENS && !use_split_static_boundary;
    let use_dyn_block = !use_static_block
        && data.num_tokens <= DYN_BLOCK_KERNEL_MAX_NUM_TOKENS
        && dispatched_max_experts <= DYN_BLOCK_KERNEL_MAX_NUM_EXPERTS;
    let use_single_block = use_static_block || use_dyn_block;
    let use_single_cluster = sm_major >= 9 && data.num_tokens <= MAX_NUM_TOKENS_SINGLE_CLUSTER_SCORES;

    let force_mode = *FORCE_MODE;
    // (forceMode == kOn && !policySupportsBlockPerToken) cannot happen: the pair supports block-per-token.

    let split_beats_fused_cluster = if data.num_experts < NUM_EXPERTS_160 {
        data.top_k >= 8 && data.num_tokens * data.top_k >= 1536
    } else {
        // mPreprocessType is not SigmoidBias.
        data.num_tokens > 64
            || (data.num_experts >= 512 && data.top_k >= 10 && data.top_k <= 16 && data.num_tokens >= 32)
    };
    let mut use_split_topk_path =
        use_single_cluster && !use_single_block && policy_supports_block_per_token && split_beats_fused_cluster;
    if force_mode == ForceMode::On && use_single_cluster && !use_single_block && policy_supports_block_per_token {
        use_split_topk_path = true;
    } else if force_mode == ForceMode::Off {
        use_split_topk_path = false;
    }
    if !use_single_cluster && !use_single_block {
        if data.ptr_topk_packed.is_null() {
            return Err(icheck_error(
                CUSTOM,
                1672,
                "data.mPtrTopKPacked != nullptr",
                "When #tokens is large, `mPtrTopKPacked` is a required input.",
            ));
        }
        if data.ptr_expert_counts.is_null() {
            return Err(icheck_error(
                CUSTOM,
                1674,
                "data.mPtrExpertCounts != nullptr",
                "When #tokens is large, `mPtrExpertCounts` is a required input.",
            ));
        }
    } else if use_split_topk_path && data.ptr_topk_packed.is_null() {
        return Err(icheck_error(
            CUSTOM,
            1683,
            "data.mPtrTopKPacked != nullptr",
            "The block-per-token split path requires `mPtrTopKPacked` to be non-null (BlockScoresKernel writes the \
             topK result into it).",
        ));
    }

    let num_threads_hist = 1024u32.min(get_max_num_experts(data.num_experts) as u32);
    let mut mutable_data = *data;

    let tier_msg = |path: &str, traits: &str| {
        format!(
            "routingCustom::run: no compiled tier covers numExperts={} topK={} for the active routing policy ({path}; \
             see preceding warning). Add a matching Tier<E, K> to {traits} in RoutingCustomPolicy.cuh.",
            data.num_experts, data.top_k
        )
    };

    if use_split_topk_path {
        if !launch_block_scores_kernel(&mutable_data, stream)? {
            return Err(fi_error(
                f,
                CUSTOM,
                1708,
                &tier_msg("block-per-token split path", "PolicyTraits"),
            ));
        }
        mutable_data.ptr_scores = std::ptr::null();
        return run_post_topk_pipeline(&mutable_data, stream);
    }

    if use_dyn_block {
        if !launch_dyn_block_kernel(&mutable_data, num_threads_hist, stream)? {
            return Err(fi_error(f, CUSTOM, 1727, &tier_msg("dyn-block path", "PolicyTraits")));
        }
    } else if use_static_block {
        if !launch_block_kernel(&mutable_data, stream)? {
            return Err(fi_error(
                f,
                CUSTOM,
                1734,
                &tier_msg("static-block path", "PolicyTraits"),
            ));
        }
    } else if use_single_cluster {
        if !launch_cluster_kernel(&mutable_data, stream)? {
            return Err(fi_error(
                f,
                CUSTOM,
                1741,
                &tier_msg("single-cluster path", "(Cluster)PolicyTraits"),
            ));
        }
    } else {
        let max_num_blocks: u32 = 1024;
        let mut use_block_scores_for_topk = policy_supports_block_per_token
            && ((data.num_experts >= NUM_EXPERTS_1024)
                || (data.num_experts >= NUM_EXPERTS_256 && data.num_tokens <= 1024));
        if force_mode == ForceMode::On && policy_supports_block_per_token {
            use_block_scores_for_topk = true;
        } else if force_mode == ForceMode::Off {
            use_block_scores_for_topk = false;
        }
        let launched = if use_block_scores_for_topk {
            launch_block_scores_kernel(&mutable_data, stream)?
        } else {
            launch_histogram_scores_kernel(&mutable_data, max_num_blocks, num_threads_hist, stream)?
        };
        if !launched {
            return Err(fi_error(
                f,
                CUSTOM,
                1789,
                &format!(
                    "routingCustom::run: no compiled score-to-topK tier covers numExperts={} topK={} for the active \
                     routing policy (large-batch path; see preceding warning). Add a matching Tier<E, K> to \
                     (Histogram)PolicyTraits in RoutingCustomPolicy.cuh.",
                    data.num_experts, data.top_k
                ),
            ));
        }

        let can_use_coop = sm_major >= 9 && data.num_experts <= 1024 && !data.ptr_permuted_idx_size.is_null();
        let mut use_coop = false;
        let mut num_blocks_coop = 0;
        if can_use_coop {
            let sm_count = static_once(&RUN_SM_COUNT, get_multi_processor_count)?;
            num_blocks_coop = coop_launch_moe_sms(sm_count)?;
            let max_tokens_coop = (num_blocks_coop * num_threads_hist as i32 * 64) / data.top_k;
            use_coop = data.num_tokens <= max_tokens_coop;
        }
        if use_coop {
            launch_coop_kernel(&mutable_data, num_blocks_coop, num_threads_hist, stream)?;
        } else {
            let expanded_idx_size = (data.num_tokens * data.top_k) as u32;
            let histogram_elts_per_block = 8 * num_threads_hist;
            let offset_elts_per_block = NUM_ELTS_PER_OFFSET_TILE_PER_THREAD as u32 * num_threads_hist;
            let num_blocks_histogram =
                ((expanded_idx_size + histogram_elts_per_block - 1) / histogram_elts_per_block).min(max_num_blocks);
            let num_blocks_offsets =
                ((expanded_idx_size + offset_elts_per_block - 1) / offset_elts_per_block).min(max_num_blocks);
            launch_histogram_kernel(&mutable_data, num_blocks_histogram as i32, num_threads_hist, stream)?;
            launch_offsets_kernel(&mutable_data, num_blocks_offsets as i32, num_threads_hist, stream)?;
        }
    }
    Ok(())
}

// ---- Routing::Runner::run ------------------------------------------------------------------------------------------

/// computeLog2: log2(val) if val is a power of two, else -1.
fn compute_log2(val: i32) -> i32 {
    let mut n = val;
    let mut out = 0;
    loop {
        n >>= 1;
        if n == 0 {
            break;
        }
        out += 1;
    }
    if 1i32.wrapping_shl(out as u32) != val {
        out = -1;
    }
    out
}

/// Routing::Runner(tileTokensDim).run(...). Only the routingCustom methods Renormalize and RenormalizeNaive are
/// supported; DeepSeekV3 / Llama4 / unknown methods fail with FlashInfer's errors, the other routingCustom methods (and
/// the DeepSeekV3 no-groups / MiniMax2 paths) return an error instead of routing.
pub(crate) fn run(a: &RunArgs) -> Result<(), Error> {
    use RoutingMethodType as M;
    let f = "run";
    let m = a.routing_method_type;
    match m {
        M::DeepSeekV3 if a.n_group <= 1 => Err(unsupported_method(m)),
        M::MiniMax2 => Err(unsupported_method(m)),
        M::DeepSeekV3 => Err(fi_error(
            f,
            RUNNER,
            161,
            "grouped DeepSeekV3 routing is not vendored in q36k",
        )),
        M::Llama4 => Err(fi_error(f, RUNNER, 164, "Llama4 routing is not vendored in q36k")),
        M::Renormalize | M::RenormalizeNaive => {
            if a.num_fused_shared_expert != 0 {
                return Err(fi_error(
                    f,
                    RUNNER,
                    174,
                    "routingCustom method does not support fusing shared expert",
                ));
            }
            let d = Data {
                dtype_output: Dtype::Bfloat16,
                dtype_input: a.dtype_logits,
                use_pdl: a.enable_pdl,
                ptr_scores: if a.expert_ids.is_null() {
                    a.routing_logits
                } else {
                    std::ptr::null()
                },
                ptr_topk_ids: a.expert_ids,
                ptr_topk_packed: a.routing_expert_indexes.cast(),
                ptr_expert_counts: a.expert_count_histogram,
                ptr_permuted_idx_size: a.permuted_idx_size,
                ptr_expanded_idx_to_permuted_idx: a.expanded_idx_to_permuted_idx,
                ptr_permuted_idx_to_expanded_idx: a.permuted_idx_to_expanded_idx,
                ptr_permuted_idx_to_token_idx: a.permuted_idx_to_token_idx,
                ptr_topk_weights: a.expert_weights,
                ptr_cta_idx_xy_to_batch_idx: a.cta_idx_xy_to_batch_idx,
                ptr_cta_idx_xy_to_mn_limit: a.cta_idx_xy_to_mn_limit,
                ptr_num_non_exiting_ctas: a.num_non_exiting_ctas,
                num_tokens: a.num_tokens,
                num_experts: a.num_experts,
                top_k: a.top_k,
                padding_log2: compute_log2(a.tile_tokens_dim),
                tile_tokens_dim: a.tile_tokens_dim,
                local_experts_start_idx: a.local_expert_offset,
                local_experts_stride_log2: 0,
                num_local_experts: a.local_num_experts,
                ptr_routing_replay_out: a.routing_replay_out,
            };
            run_custom(&d, a.stream)
        }
        M::Default | M::TopK | M::SigmoidRenorm | M::Sigmoid | M::TopKSigmoid => Err(unsupported_method(m)),
        M::Unspecified => Err(fi_error(
            f,
            RUNNER,
            258,
            &format!("Unimplemented routing method {} of enum {}", m.serialize(), m as i64),
        )),
    }
}

fn unsupported_method(m: RoutingMethodType) -> Error {
    Error::new(format!(
        "q36k: routing method {} is not supported (only Renormalize / RenormalizeNaive)",
        m.serialize()
    ))
}
