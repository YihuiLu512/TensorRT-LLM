// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The CUDA driver API (cuda.h, CUDA 13; no bindgen) for every area of q36k. Driver only: q36k does not link the CUDA
//! runtime; a `cudaStream_t` is the same handle as a `CUstream`, a `cudaEvent_t` the same as a `CUevent`.
//!
//! Symbol names are the ones cuda.h maps the API names to without per-thread default streams (legacy stream 0):
//! e.g. `cuMemcpyHtoDAsync` -> `cuMemcpyHtoDAsync_v2`, `cuStreamBeginCapture` -> `cuStreamBeginCapture_v2`.
#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUlibrary = *mut c_void;
pub type CUkernel = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphNode = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUdeviceptr = u64;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_INVALID_VALUE: CUresult = 1;
pub const CUDA_ERROR_INVALID_IMAGE: CUresult = 200;
pub const CUDA_ERROR_INVALID_CONTEXT: CUresult = 201;
/// cudaErrorInvalidResourceHandle's driver equivalent.
pub const CUDA_ERROR_INVALID_HANDLE: CUresult = 400;
pub const CUDA_ERROR_NOT_FOUND: CUresult = 500;
pub const CUDA_ERROR_UNKNOWN: CUresult = 999;

// ---- Device attributes (CUdevice_attribute) ----
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
pub const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: c_int = 13;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: c_int = 39;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: c_int = 81;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;

// ---- Function attributes (CUfunction_attribute): cuFuncGet/SetAttribute, cuKernelGet/SetAttribute ----
pub const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
pub const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
pub const CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES: c_int = 2;
pub const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
pub const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
pub const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: c_int = 9;
pub const CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET: c_int = 10;
pub const CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH: c_int = 11;
pub const CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT: c_int = 12;
pub const CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH: c_int = 13;
pub const CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED: c_int = 14;
pub const CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE: c_int = 15;
pub const CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE: c_int = 17;
pub const CU_SHAREDMEM_CARVEOUT_DEFAULT: c_int = -1;
pub const CU_SHAREDMEM_CARVEOUT_MAX_SHARED: c_int = 100;
pub const CU_SHAREDMEM_CARVEOUT_MAX_L1: c_int = 0;

// ---- Launch attributes (CUlaunchAttributeID) and their values ----
pub const CU_LAUNCH_ATTRIBUTE_IGNORE: c_int = 0;
pub const CU_LAUNCH_ATTRIBUTE_COOPERATIVE: c_int = 2;
pub const CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION: c_int = 4;
pub const CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE: c_int = 5;
pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: c_int = 6;
pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_EVENT: c_int = 7;
pub const CU_LAUNCH_ATTRIBUTE_PRIORITY: c_int = 8;
pub const CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION: c_int = 11;
pub const CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT: c_int = 12;
pub const CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: c_int = 14;
pub const CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE: c_int = 18;
pub const CU_CLUSTER_SCHEDULING_POLICY_DEFAULT: c_int = 0;
pub const CU_CLUSTER_SCHEDULING_POLICY_SPREAD: c_int = 1;
pub const CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING: c_int = 2;
pub const CU_SHARED_MEMORY_MODE_DEFAULT: c_int = 0;
pub const CU_SHARED_MEMORY_MODE_REQUIRE_PORTABLE: c_int = 1;
pub const CU_SHARED_MEMORY_MODE_ALLOW_NON_PORTABLE: c_int = 2;
pub const CU_SHARED_MEMORY_MODE_ALLOW_OVERSIZED_SHARED_MEMORY: c_int = 3;
pub const CU_SHARED_MEMORY_MODE_PREFER_OVERSIZED_SHARED_MEMORY: c_int = 4;

// ---- Streams, events, capture, graphs, pointers ----
pub const CU_STREAM_DEFAULT: c_uint = 0;
pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_EVENT_DEFAULT: c_uint = 0;
pub const CU_EVENT_BLOCKING_SYNC: c_uint = 1;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub const CU_EVENT_RECORD_DEFAULT: c_uint = 0;
pub const CU_EVENT_RECORD_EXTERNAL: c_uint = 1;
pub const CU_STREAM_CAPTURE_STATUS_NONE: c_int = 0;
pub const CU_STREAM_CAPTURE_STATUS_ACTIVE: c_int = 1;
pub const CU_STREAM_CAPTURE_STATUS_INVALIDATED: c_int = 2;
pub const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;
pub const CU_GRAPH_NODE_TYPE_KERNEL: c_int = 0;
pub const CU_POINTER_ATTRIBUTE_CONTEXT: c_int = 1;
pub const CU_POINTER_ATTRIBUTE_MEMORY_TYPE: c_int = 2;
pub const CU_POINTER_ATTRIBUTE_DEVICE_POINTER: c_int = 3;
pub const CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL: c_int = 9;
pub const CU_MEMORYTYPE_HOST: c_int = 1;
pub const CU_MEMORYTYPE_DEVICE: c_int = 2;

// ---- Tensor maps (TMA descriptors) ----
pub const CU_TENSOR_MAP_NUM_QWORDS: usize = 16;

/// CUtensorMap: 128 opaque bytes, 128-byte aligned (cuda.h `alignas(128)`). Kernel parameter structs embed it.
#[repr(C, align(128))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CUtensorMap {
    pub opaque: [u64; CU_TENSOR_MAP_NUM_QWORDS],
}
impl Default for CUtensorMap {
    fn default() -> Self {
        CUtensorMap {
            opaque: [0; CU_TENSOR_MAP_NUM_QWORDS],
        }
    }
}

// CUtensorMapDataType
pub const CU_TENSOR_MAP_DATA_TYPE_UINT8: c_int = 0;
pub const CU_TENSOR_MAP_DATA_TYPE_UINT16: c_int = 1;
pub const CU_TENSOR_MAP_DATA_TYPE_UINT32: c_int = 2;
pub const CU_TENSOR_MAP_DATA_TYPE_INT32: c_int = 3;
pub const CU_TENSOR_MAP_DATA_TYPE_UINT64: c_int = 4;
pub const CU_TENSOR_MAP_DATA_TYPE_INT64: c_int = 5;
pub const CU_TENSOR_MAP_DATA_TYPE_FLOAT16: c_int = 6;
pub const CU_TENSOR_MAP_DATA_TYPE_FLOAT32: c_int = 7;
pub const CU_TENSOR_MAP_DATA_TYPE_FLOAT64: c_int = 8;
pub const CU_TENSOR_MAP_DATA_TYPE_BFLOAT16: c_int = 9;
pub const CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ: c_int = 10;
pub const CU_TENSOR_MAP_DATA_TYPE_TFLOAT32: c_int = 11;
pub const CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ: c_int = 12;
pub const CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B: c_int = 13;
pub const CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B: c_int = 14;
pub const CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B: c_int = 15;
// CUtensorMapInterleave
pub const CU_TENSOR_MAP_INTERLEAVE_NONE: c_int = 0;
pub const CU_TENSOR_MAP_INTERLEAVE_16B: c_int = 1;
pub const CU_TENSOR_MAP_INTERLEAVE_32B: c_int = 2;
// CUtensorMapSwizzle
pub const CU_TENSOR_MAP_SWIZZLE_NONE: c_int = 0;
pub const CU_TENSOR_MAP_SWIZZLE_32B: c_int = 1;
pub const CU_TENSOR_MAP_SWIZZLE_64B: c_int = 2;
pub const CU_TENSOR_MAP_SWIZZLE_128B: c_int = 3;
pub const CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B: c_int = 4;
pub const CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B_FLIP_8B: c_int = 5;
pub const CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B: c_int = 6;
// CUtensorMapL2promotion
pub const CU_TENSOR_MAP_L2_PROMOTION_NONE: c_int = 0;
pub const CU_TENSOR_MAP_L2_PROMOTION_L2_64B: c_int = 1;
pub const CU_TENSOR_MAP_L2_PROMOTION_L2_128B: c_int = 2;
pub const CU_TENSOR_MAP_L2_PROMOTION_L2_256B: c_int = 3;
// CUtensorMapFloatOOBfill
pub const CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE: c_int = 0;
pub const CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA: c_int = 1;

// ---- Launch configuration ----

/// `extra` keys of cuLaunchKernel(Ex): pass all parameters as one packed buffer (kernelParams NULL).
pub const CU_LAUNCH_PARAM_END: *mut c_void = std::ptr::null_mut();
pub const CU_LAUNCH_PARAM_BUFFER_POINTER: *mut c_void = std::ptr::without_provenance_mut(1);
pub const CU_LAUNCH_PARAM_BUFFER_SIZE: *mut c_void = std::ptr::without_provenance_mut(2);

/// The programmaticEvent / launchCompletionEvent members of CUlaunchAttributeValue.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUlaunchEventValue {
    pub event: CUevent,
    pub flags: c_int,
    /// programmaticEvent.triggerAtBlockStart (unused for the launch completion event).
    pub trigger_at_block_start: c_int,
}

/// CUlaunchAttributeValue: a 64-byte union; the members q36k uses.
#[repr(C)]
#[derive(Clone, Copy)]
pub union CUlaunchAttributeValue {
    pub pad: [u8; 64],
    /// cooperative, programmaticStreamSerializationAllowed, clusterSchedulingPolicyPreference, priority,
    /// sharedMemoryMode
    pub int_: c_int,
    /// sharedMemCarveout
    pub uint_: c_uint,
    /// clusterDim, preferredClusterDim: x, y, z
    pub dim: [c_uint; 3],
    pub event: CUlaunchEventValue,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUlaunchAttribute {
    pub id: c_int,
    pub pad: [u8; 4],
    pub value: CUlaunchAttributeValue,
}

#[repr(C)]
pub struct CUlaunchConfig {
    pub gridDimX: c_uint,
    pub gridDimY: c_uint,
    pub gridDimZ: c_uint,
    pub blockDimX: c_uint,
    pub blockDimY: c_uint,
    pub blockDimZ: c_uint,
    pub sharedMemBytes: c_uint,
    pub hStream: CUstream,
    pub attrs: *mut CUlaunchAttribute,
    pub numAttrs: c_uint,
}

/// CUDA_KERNEL_NODE_PARAMS_v2 (cuGraphKernelNodeGetParams_v2).
#[repr(C)]
pub struct CUDA_KERNEL_NODE_PARAMS_v2 {
    pub func: CUfunction,
    pub gridDimX: c_uint,
    pub gridDimY: c_uint,
    pub gridDimZ: c_uint,
    pub blockDimX: c_uint,
    pub blockDimY: c_uint,
    pub blockDimZ: c_uint,
    pub sharedMemBytes: c_uint,
    pub kernelParams: *mut *mut c_void,
    pub extra: *mut *mut c_void,
    pub kern: CUkernel,
    pub ctx: CUcontext,
}

const _: () = assert!(size_of::<CUlaunchAttributeValue>() == 64 && align_of::<CUlaunchAttributeValue>() == 8);
const _: () = assert!(size_of::<CUlaunchAttribute>() == 72);
const _: () = assert!(std::mem::offset_of!(CUlaunchConfig, hStream) == 32 && size_of::<CUlaunchConfig>() == 56);
const _: () = assert!(size_of::<CUtensorMap>() == 128 && align_of::<CUtensorMap>() == 128);
const _: () = assert!(size_of::<CUDA_KERNEL_NODE_PARAMS_v2>() == 72);

#[link(name = "cuda")]
extern "C" {
    // Initialization, errors, versions
    pub fn cuInit(flags: c_uint) -> CUresult;
    pub fn cuDriverGetVersion(version: *mut c_int) -> CUresult;
    pub fn cuGetErrorName(e: CUresult, s: *mut *const c_char) -> CUresult;
    pub fn cuGetErrorString(e: CUresult, s: *mut *const c_char) -> CUresult;

    // Devices and contexts
    pub fn cuDeviceGetCount(n: *mut c_int) -> CUresult;
    pub fn cuDeviceGet(d: *mut CUdevice, ordinal: c_int) -> CUresult;
    pub fn cuDeviceGetName(name: *mut c_char, len: c_int, d: CUdevice) -> CUresult;
    pub fn cuDeviceGetAttribute(v: *mut c_int, attr: c_int, d: CUdevice) -> CUresult;
    pub fn cuDevicePrimaryCtxRetain(ctx: *mut CUcontext, d: CUdevice) -> CUresult;
    pub fn cuCtxGetCurrent(ctx: *mut CUcontext) -> CUresult;
    pub fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
    pub fn cuCtxGetDevice(d: *mut CUdevice) -> CUresult;
    pub fn cuCtxGetId(ctx: CUcontext, id: *mut u64) -> CUresult;
    pub fn cuCtxSynchronize() -> CUresult;
    pub fn cuCtxGetStreamPriorityRange(least: *mut c_int, greatest: *mut c_int) -> CUresult;

    // Libraries, kernels, modules, functions
    pub fn cuLibraryLoadData(
        lib: *mut CUlibrary,
        code: *const c_void,
        jit_options: *mut c_int,
        jit_values: *mut *mut c_void,
        num_jit: c_uint,
        lib_options: *mut c_int,
        lib_values: *mut *mut c_void,
        num_lib: c_uint,
    ) -> CUresult;
    pub fn cuLibraryUnload(lib: CUlibrary) -> CUresult;
    pub fn cuLibraryGetKernel(k: *mut CUkernel, lib: CUlibrary, name: *const c_char) -> CUresult;
    pub fn cuLibraryGetModule(m: *mut CUmodule, lib: CUlibrary) -> CUresult;
    pub fn cuKernelGetFunction(f: *mut CUfunction, k: CUkernel) -> CUresult;
    pub fn cuKernelGetAttribute(v: *mut c_int, attr: c_int, k: CUkernel, d: CUdevice) -> CUresult;
    pub fn cuKernelSetAttribute(attr: c_int, value: c_int, k: CUkernel, d: CUdevice) -> CUresult;
    pub fn cuKernelGetName(name: *mut *const c_char, k: CUkernel) -> CUresult;
    pub fn cuKernelGetParamInfo(k: CUkernel, index: usize, offset: *mut usize, size: *mut usize) -> CUresult;
    pub fn cuModuleLoadData(m: *mut CUmodule, image: *const c_void) -> CUresult;
    pub fn cuModuleUnload(m: CUmodule) -> CUresult;
    pub fn cuModuleGetFunction(f: *mut CUfunction, m: CUmodule, name: *const c_char) -> CUresult;
    #[link_name = "cuModuleGetGlobal_v2"]
    pub fn cuModuleGetGlobal(p: *mut CUdeviceptr, bytes: *mut usize, m: CUmodule, name: *const c_char) -> CUresult;
    pub fn cuFuncGetAttribute(v: *mut c_int, attr: c_int, f: CUfunction) -> CUresult;
    pub fn cuFuncSetAttribute(f: CUfunction, attr: c_int, value: c_int) -> CUresult;
    pub fn cuFuncGetName(name: *mut *const c_char, f: CUfunction) -> CUresult;
    pub fn cuFuncLoad(f: CUfunction) -> CUresult;
    pub fn cuFuncGetParamInfo(f: CUfunction, index: usize, offset: *mut usize, size: *mut usize) -> CUresult;
    pub fn cuFuncIsLoaded(state: *mut c_int, f: CUfunction) -> CUresult;

    // Launches and occupancy (CUkernel handles are accepted where a CUfunction is taken)
    pub fn cuLaunchKernelEx(
        config: *const CUlaunchConfig,
        f: CUfunction,
        params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult;
    #[allow(clippy::too_many_arguments)]
    pub fn cuLaunchKernel(
        f: CUfunction,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        bx: c_uint,
        by: c_uint,
        bz: c_uint,
        smem: c_uint,
        s: CUstream,
        params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult;
    pub fn cuOccupancyMaxActiveBlocksPerMultiprocessor(
        blocks: *mut c_int,
        f: CUfunction,
        block_size: c_int,
        dyn_smem: usize,
    ) -> CUresult;
    pub fn cuOccupancyMaxActiveClusters(clusters: *mut c_int, f: CUfunction, config: *const CUlaunchConfig)
        -> CUresult;
    pub fn cuOccupancyMaxPotentialClusterSize(
        size: *mut c_int,
        f: CUfunction,
        config: *const CUlaunchConfig,
    ) -> CUresult;

    // Tensor maps
    #[allow(clippy::too_many_arguments)]
    pub fn cuTensorMapEncodeTiled(
        map: *mut CUtensorMap,
        dtype: c_int,
        rank: u32,
        global_address: *mut c_void,
        global_dim: *const u64,
        global_strides: *const u64,
        box_dim: *const u32,
        element_strides: *const u32,
        interleave: c_int,
        swizzle: c_int,
        l2_promotion: c_int,
        oob_fill: c_int,
    ) -> CUresult;

    // Memory
    #[link_name = "cuMemAlloc_v2"]
    pub fn cuMemAlloc(p: *mut CUdeviceptr, bytes: usize) -> CUresult;
    #[link_name = "cuMemFree_v2"]
    pub fn cuMemFree(p: CUdeviceptr) -> CUresult;
    #[link_name = "cuMemAllocHost_v2"]
    pub fn cuMemAllocHost(p: *mut *mut c_void, bytes: usize) -> CUresult;
    pub fn cuMemFreeHost(p: *mut c_void) -> CUresult;
    #[link_name = "cuMemGetInfo_v2"]
    pub fn cuMemGetInfo(free: *mut usize, total: *mut usize) -> CUresult;
    #[link_name = "cuMemcpyHtoD_v2"]
    pub fn cuMemcpyHtoD(dst: CUdeviceptr, src: *const c_void, bytes: usize) -> CUresult;
    #[link_name = "cuMemcpyDtoH_v2"]
    pub fn cuMemcpyDtoH(dst: *mut c_void, src: CUdeviceptr, bytes: usize) -> CUresult;
    #[link_name = "cuMemcpyHtoDAsync_v2"]
    pub fn cuMemcpyHtoDAsync(dst: CUdeviceptr, src: *const c_void, bytes: usize, s: CUstream) -> CUresult;
    #[link_name = "cuMemcpyDtoHAsync_v2"]
    pub fn cuMemcpyDtoHAsync(dst: *mut c_void, src: CUdeviceptr, bytes: usize, s: CUstream) -> CUresult;
    #[link_name = "cuMemcpyDtoDAsync_v2"]
    pub fn cuMemcpyDtoDAsync(dst: CUdeviceptr, src: CUdeviceptr, bytes: usize, s: CUstream) -> CUresult;
    /// Unified addressing: any direction (cudaMemcpyAsync with cudaMemcpyDefault).
    pub fn cuMemcpyAsync(dst: CUdeviceptr, src: CUdeviceptr, bytes: usize, s: CUstream) -> CUresult;
    pub fn cuMemsetD8Async(dst: CUdeviceptr, value: u8, n: usize, s: CUstream) -> CUresult;
    pub fn cuMemsetD32Async(dst: CUdeviceptr, value: c_uint, n: usize, s: CUstream) -> CUresult;
    pub fn cuPointerGetAttribute(data: *mut c_void, attr: c_int, p: CUdeviceptr) -> CUresult;

    // Streams and events
    pub fn cuStreamCreate(s: *mut CUstream, flags: c_uint) -> CUresult;
    pub fn cuStreamCreateWithPriority(s: *mut CUstream, flags: c_uint, priority: c_int) -> CUresult;
    #[link_name = "cuStreamDestroy_v2"]
    pub fn cuStreamDestroy(s: CUstream) -> CUresult;
    pub fn cuStreamSynchronize(s: CUstream) -> CUresult;
    pub fn cuStreamGetPriority(s: CUstream, priority: *mut c_int) -> CUresult;
    pub fn cuStreamGetCtx(s: CUstream, ctx: *mut CUcontext) -> CUresult;
    pub fn cuStreamWaitEvent(s: CUstream, e: CUevent, flags: c_uint) -> CUresult;
    pub fn cuStreamIsCapturing(s: CUstream, status: *mut c_int) -> CUresult;
    #[link_name = "cuStreamBeginCapture_v2"]
    pub fn cuStreamBeginCapture(s: CUstream, mode: c_int) -> CUresult;
    pub fn cuStreamEndCapture(s: CUstream, g: *mut CUgraph) -> CUresult;
    pub fn cuEventCreate(e: *mut CUevent, flags: c_uint) -> CUresult;
    #[link_name = "cuEventDestroy_v2"]
    pub fn cuEventDestroy(e: CUevent) -> CUresult;
    pub fn cuEventRecord(e: CUevent, s: CUstream) -> CUresult;
    pub fn cuEventRecordWithFlags(e: CUevent, s: CUstream, flags: c_uint) -> CUresult;
    pub fn cuEventSynchronize(e: CUevent) -> CUresult;
    #[link_name = "cuEventElapsedTime_v2"]
    pub fn cuEventElapsedTime(ms: *mut f32, start: CUevent, end: CUevent) -> CUresult;

    // Graphs
    pub fn cuGraphGetNodes(g: CUgraph, nodes: *mut CUgraphNode, num: *mut usize) -> CUresult;
    pub fn cuGraphNodeGetType(n: CUgraphNode, t: *mut c_int) -> CUresult;
    #[link_name = "cuGraphKernelNodeGetParams_v2"]
    pub fn cuGraphKernelNodeGetParams(n: CUgraphNode, p: *mut CUDA_KERNEL_NODE_PARAMS_v2) -> CUresult;
    pub fn cuGraphInstantiateWithFlags(exec: *mut CUgraphExec, g: CUgraph, flags: u64) -> CUresult;
    pub fn cuGraphLaunch(exec: CUgraphExec, s: CUstream) -> CUresult;
    pub fn cuGraphExecDestroy(exec: CUgraphExec) -> CUresult;
    pub fn cuGraphDestroy(g: CUgraph) -> CUresult;
}
