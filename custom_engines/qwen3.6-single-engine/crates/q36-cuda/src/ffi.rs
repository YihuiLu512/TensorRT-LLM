// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hand-written declarations of the CUDA runtime (libcudart) and driver (libcuda) entry points the engine uses.
//! Signatures follow CUDA 13.4 `cuda_runtime_api.h` / `cuda.h`. Opaque handles are raw pointers.
#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void};

pub type cudaError_t = c_int;
pub type cudaStream_t = *mut c_void;
pub type cudaEvent_t = *mut c_void;
pub type cudaGraph_t = *mut c_void;
pub type cudaGraphExec_t = *mut c_void;
pub type cudaGraphNode_t = *mut c_void;

pub const cudaSuccess: cudaError_t = 0;
pub const cudaErrorNotReady: cudaError_t = 600;

// cudaMemcpyKind
pub const cudaMemcpyHostToDevice: c_int = 1;
pub const cudaMemcpyDeviceToHost: c_int = 2;
pub const cudaMemcpyDeviceToDevice: c_int = 3;
pub const cudaMemcpyDefault: c_int = 4;

pub const cudaStreamNonBlocking: c_uint = 1;
pub const cudaEventDefault: c_uint = 0;
pub const cudaEventDisableTiming: c_uint = 2;
// cudaEventRecordWithFlags flags
pub const cudaEventRecordExternal: c_uint = 1;
pub const cudaHostAllocPortable: c_uint = 1;
pub const cudaHostRegisterPortable: c_uint = 1;
pub const cudaHostRegisterReadOnly: c_uint = 8;
pub const cudaMemcpySrcAccessOrderStream: c_int = 1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct cudaMemLocation {
    pub type_: c_int,
    pub id: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct cudaMemcpyAttributes {
    pub src_access_order: c_int,
    pub src_loc_hint: cudaMemLocation,
    pub dst_loc_hint: cudaMemLocation,
    pub flags: c_uint,
}

// cudaStreamCaptureMode
pub const cudaStreamCaptureModeGlobal: c_int = 0;
pub const cudaStreamCaptureModeThreadLocal: c_int = 1;
pub const cudaStreamCaptureModeRelaxed: c_int = 2;

// cudaDeviceAttr
pub const cudaDevAttrL2CacheSize: c_int = 38;
pub const cudaDevAttrMultiProcessorCount: c_int = 16;
pub const cudaDevAttrComputeCapabilityMajor: c_int = 75;
pub const cudaDevAttrComputeCapabilityMinor: c_int = 76;
pub const cudaDevAttrMaxSharedMemoryPerBlockOptin: c_int = 97;

#[repr(C)]
pub struct cudaGraphExecUpdateResultInfo {
    pub result: c_int,
    pub errorNode: cudaGraphNode_t,
    pub errorFromNode: cudaGraphNode_t,
}

// CUDA runtime: libcudart_static.a, linked by build.rs.
extern "C" {
    pub fn cudaGetErrorString(e: cudaError_t) -> *const c_char;
    pub fn cudaGetErrorName(e: cudaError_t) -> *const c_char;
    pub fn cudaGetLastError() -> cudaError_t;
    pub fn cudaSetDevice(dev: c_int) -> cudaError_t;
    pub fn cudaGetDeviceCount(n: *mut c_int) -> cudaError_t;
    pub fn cudaDeviceGetAttribute(v: *mut c_int, attr: c_int, dev: c_int) -> cudaError_t;
    pub fn cudaDeviceSynchronize() -> cudaError_t;
    pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> cudaError_t;
    pub fn cudaRuntimeGetVersion(v: *mut c_int) -> cudaError_t;
    pub fn cudaDriverGetVersion(v: *mut c_int) -> cudaError_t;

    pub fn cudaMalloc(p: *mut *mut c_void, bytes: usize) -> cudaError_t;
    pub fn cudaFree(p: *mut c_void) -> cudaError_t;
    pub fn cudaHostAlloc(p: *mut *mut c_void, bytes: usize, flags: c_uint) -> cudaError_t;
    pub fn cudaFreeHost(p: *mut c_void) -> cudaError_t;
    pub fn cudaHostRegister(p: *mut c_void, bytes: usize, flags: c_uint) -> cudaError_t;
    pub fn cudaHostUnregister(p: *mut c_void) -> cudaError_t;
    pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: c_int) -> cudaError_t;
    pub fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, bytes: usize, kind: c_int, s: cudaStream_t)
        -> cudaError_t;
    /// CUDA 13 signature (12.8 had an extra `failIdx`).
    pub fn cudaMemcpyBatchAsync(
        dsts: *const *mut c_void,
        srcs: *const *const c_void,
        sizes: *const usize,
        count: usize,
        attrs: *mut cudaMemcpyAttributes,
        attrs_idxs: *mut usize,
        num_attrs: usize,
        s: cudaStream_t,
    ) -> cudaError_t;
    pub fn cudaMemsetAsync(dst: *mut c_void, value: c_int, bytes: usize, s: cudaStream_t) -> cudaError_t;

    pub fn cudaStreamCreateWithFlags(s: *mut cudaStream_t, flags: c_uint) -> cudaError_t;
    pub fn cudaStreamCreateWithPriority(s: *mut cudaStream_t, flags: c_uint, priority: c_int) -> cudaError_t;
    pub fn cudaDeviceGetStreamPriorityRange(least: *mut c_int, greatest: *mut c_int) -> cudaError_t;
    pub fn cudaStreamDestroy(s: cudaStream_t) -> cudaError_t;
    pub fn cudaStreamSynchronize(s: cudaStream_t) -> cudaError_t;
    pub fn cudaStreamWaitEvent(s: cudaStream_t, e: cudaEvent_t, flags: c_uint) -> cudaError_t;
    pub fn cudaStreamBeginCapture(s: cudaStream_t, mode: c_int) -> cudaError_t;
    pub fn cudaStreamEndCapture(s: cudaStream_t, g: *mut cudaGraph_t) -> cudaError_t;

    pub fn cudaEventCreateWithFlags(e: *mut cudaEvent_t, flags: c_uint) -> cudaError_t;
    pub fn cudaEventDestroy(e: cudaEvent_t) -> cudaError_t;
    pub fn cudaEventRecord(e: cudaEvent_t, s: cudaStream_t) -> cudaError_t;
    pub fn cudaEventRecordWithFlags(e: cudaEvent_t, s: cudaStream_t, flags: c_uint) -> cudaError_t;
    pub fn cudaEventSynchronize(e: cudaEvent_t) -> cudaError_t;
    pub fn cudaEventQuery(e: cudaEvent_t) -> cudaError_t;
    pub fn cudaEventElapsedTime(ms: *mut f32, start: cudaEvent_t, end: cudaEvent_t) -> cudaError_t;

    pub fn cudaGraphInstantiate(exec: *mut cudaGraphExec_t, g: cudaGraph_t, flags: c_ulonglong) -> cudaError_t;
    pub fn cudaGraphExecUpdate(exec: cudaGraphExec_t, g: cudaGraph_t, info: *mut cudaGraphExecUpdateResultInfo)
        -> cudaError_t;
    pub fn cudaGraphLaunch(exec: cudaGraphExec_t, s: cudaStream_t) -> cudaError_t;
    pub fn cudaGraphDestroy(g: cudaGraph_t) -> cudaError_t;
    pub fn cudaGraphExecDestroy(exec: cudaGraphExec_t) -> cudaError_t;
    pub fn cudaGraphUpload(exec: cudaGraphExec_t, s: cudaStream_t) -> cudaError_t;
}

// ---- driver API (module loading for AOT cubins; locality domains: die-localized VMM memory) ----
pub type CUresult = c_int;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUdevice = c_int;
pub type CUgraph = *mut c_void;
pub type CUgraphNode = *mut c_void;
pub type CUkernel = *mut c_void;
pub type CUdeviceptr = u64;
pub type CUmemGenericAllocationHandle = u64;

pub const CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT: c_int = 149;
pub const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
pub const CU_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
pub const CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN: c_int = 6;
pub const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = 3;
pub const CU_MEM_ALLOC_GRANULARITY_RECOMMENDED: c_int = 1;
pub const CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL: c_int = 22;

/// `CUmemLocation`: `id` is the union; for CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN its bytes are
/// {deviceId, localityDomainId} (cuda.h 13.4).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CUmemLocation {
    pub ty: c_int,
    pub id: c_int,
}

/// `CUmemAllocationProp`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUmemAllocationProp {
    pub ty: c_int,
    pub requested_handle_types: c_int,
    pub location: CUmemLocation,
    pub win32_handle_meta_data: *mut c_void,
    pub compression_type: u8,
    pub gpu_direct_rdma_capable: u8,
    pub usage: u16,
    pub reserved: [u8; 4],
}
const _: () = assert!(std::mem::size_of::<CUmemAllocationProp>() == 32);

/// `CUmemAccessDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUmemAccessDesc {
    pub location: CUmemLocation,
    pub flags: c_int,
}

// CUgraphNodeType
pub const CU_GRAPH_NODE_TYPE_KERNEL: c_int = 0;
// CUgraphDependencyType
pub const CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC: u8 = 1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CUgraphEdgeData {
    pub from_port: u8,
    pub to_port: u8,
    pub type_: u8,
    pub reserved: [u8; 5],
}

#[repr(C)]
pub struct CUDA_KERNEL_NODE_PARAMS_v2 {
    pub func: CUfunction,
    pub grid: [c_uint; 3],
    pub block: [c_uint; 3],
    pub shared_mem_bytes: c_uint,
    pub kernel_params: *mut *mut c_void,
    pub extra: *mut *mut c_void,
    pub kern: CUkernel,
    pub ctx: *mut c_void,
}

#[link(name = "cuda")]
extern "C" {
    pub fn cuInit(flags: c_uint) -> CUresult;
    pub fn cuGetErrorString(e: CUresult, s: *mut *const c_char) -> CUresult;
    pub fn cuDeviceGet(d: *mut CUdevice, ordinal: c_int) -> CUresult;
    pub fn cuDeviceGetName(name: *mut c_char, len: c_int, d: CUdevice) -> CUresult;
    pub fn cuDeviceGetAttribute(v: *mut c_int, attr: c_int, d: CUdevice) -> CUresult;
    pub fn cuMemGetAllocationGranularity(
        g: *mut usize,
        prop: *const CUmemAllocationProp,
        option: c_int,
    ) -> CUresult;
    pub fn cuMemCreate(
        h: *mut CUmemGenericAllocationHandle,
        bytes: usize,
        prop: *const CUmemAllocationProp,
        flags: u64,
    ) -> CUresult;
    pub fn cuMemRelease(h: CUmemGenericAllocationHandle) -> CUresult;
    pub fn cuMemAddressReserve(p: *mut CUdeviceptr, bytes: usize, align: usize, addr: CUdeviceptr, flags: u64)
        -> CUresult;
    pub fn cuMemAddressFree(p: CUdeviceptr, bytes: usize) -> CUresult;
    pub fn cuMemMap(p: CUdeviceptr, bytes: usize, offset: usize, h: CUmemGenericAllocationHandle, flags: u64)
        -> CUresult;
    pub fn cuMemUnmap(p: CUdeviceptr, bytes: usize) -> CUresult;
    pub fn cuMemSetAccess(p: CUdeviceptr, bytes: usize, desc: *const CUmemAccessDesc, count: usize) -> CUresult;
    pub fn cuPointerGetAttribute(data: *mut c_void, attr: c_int, p: CUdeviceptr) -> CUresult;
    pub fn cuModuleLoadData(m: *mut CUmodule, image: *const c_void) -> CUresult;
    pub fn cuModuleUnload(m: CUmodule) -> CUresult;
    pub fn cuModuleGetFunction(f: *mut CUfunction, m: CUmodule, name: *const c_char) -> CUresult;
    pub fn cuLaunchKernel(
        f: CUfunction,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        bx: c_uint,
        by: c_uint,
        bz: c_uint,
        smem: c_uint,
        stream: cudaStream_t,
        params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult;
    // Graph introspection (PDL audit of captured graphs).
    pub fn cuGraphGetNodes(g: CUgraph, nodes: *mut CUgraphNode, num: *mut usize) -> CUresult;
    pub fn cuGraphGetEdges_v2(
        g: CUgraph,
        from: *mut CUgraphNode,
        to: *mut CUgraphNode,
        data: *mut CUgraphEdgeData,
        num: *mut usize,
    ) -> CUresult;
    pub fn cuGraphNodeGetType(n: CUgraphNode, t: *mut c_int) -> CUresult;
    pub fn cuGraphKernelNodeGetParams_v2(n: CUgraphNode, p: *mut CUDA_KERNEL_NODE_PARAMS_v2) -> CUresult;
    pub fn cuFuncGetName(name: *mut *const c_char, f: CUfunction) -> CUresult;
    pub fn cuKernelGetName(name: *mut *const c_char, k: CUkernel) -> CUresult;
}
