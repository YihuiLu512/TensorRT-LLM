// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Safe wrappers over the CUDA runtime/driver FFI in [`ffi`]: device info, streams, events, device and pinned host
//! buffers, async copies, CUDA graphs, cubin modules and die-localized memory (locality domains of dual-die GPUs).
//! Everything is single-device (device 0 unless set).

pub mod ffi;

use std::ffi::{c_void, CStr, CString};
use std::ptr::null_mut;

#[derive(Debug, thiserror::Error)]
pub enum CudaError {
    #[error("{call}: CUDA error {code} ({name}: {msg})")]
    Runtime { call: &'static str, code: i32, name: String, msg: String },
    #[error("{call}: CUDA driver error {code} ({msg})")]
    Driver { call: &'static str, code: i32, msg: String },
    #[error("{0}")]
    Other(String),
}
pub type Result<T, E = CudaError> = std::result::Result<T, E>;

fn cstr(p: *const std::ffi::c_char) -> String {
    if p.is_null() {
        return "?".into();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// Map a runtime status to `Result`.
pub fn check(code: ffi::cudaError_t, call: &'static str) -> Result<()> {
    if code == ffi::cudaSuccess {
        return Ok(());
    }
    let (name, msg) = unsafe { (cstr(ffi::cudaGetErrorName(code)), cstr(ffi::cudaGetErrorString(code))) };
    Err(CudaError::Runtime { call, code, name, msg })
}

fn check_drv(code: ffi::CUresult, call: &'static str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let mut s = std::ptr::null();
    unsafe { ffi::cuGetErrorString(code, &mut s) };
    Err(CudaError::Driver { call, code, msg: cstr(s) })
}

macro_rules! rt {
    ($call:ident ( $($arg:expr),* $(,)? )) => {
        check(unsafe { ffi::$call($($arg),*) }, stringify!($call))
    };
}

// ------------------------------------------------------------------------------------------------
// Device

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub sms: i32,
    pub cc: (i32, i32),
    pub l2_bytes: i32,
    pub smem_optin: i32,
    pub mem_free: usize,
    pub mem_total: usize,
    pub runtime_version: i32,
    pub driver_version: i32,
}

/// Select `ordinal`, create the primary context and return its properties.
pub fn init_device(ordinal: i32) -> Result<DeviceInfo> {
    rt!(cudaSetDevice(ordinal))?;
    rt!(cudaFree(null_mut()))?; // force context creation
    check_drv(unsafe { ffi::cuInit(0) }, "cuInit")?;
    let attr = |a| -> Result<i32> {
        let mut v = 0;
        rt!(cudaDeviceGetAttribute(&mut v, a, ordinal))?;
        Ok(v)
    };
    let mut dev = 0;
    check_drv(unsafe { ffi::cuDeviceGet(&mut dev, ordinal) }, "cuDeviceGet")?;
    let mut name = [0 as std::ffi::c_char; 256];
    check_drv(unsafe { ffi::cuDeviceGetName(name.as_mut_ptr(), 256, dev) }, "cuDeviceGetName")?;
    let (mem_free, mem_total) = mem_info()?;
    let (mut rv, mut dv) = (0, 0);
    rt!(cudaRuntimeGetVersion(&mut rv))?;
    rt!(cudaDriverGetVersion(&mut dv))?;
    Ok(DeviceInfo {
        ordinal,
        name: cstr(name.as_ptr()),
        sms: attr(ffi::cudaDevAttrMultiProcessorCount)?,
        cc: (attr(ffi::cudaDevAttrComputeCapabilityMajor)?, attr(ffi::cudaDevAttrComputeCapabilityMinor)?),
        l2_bytes: attr(ffi::cudaDevAttrL2CacheSize)?,
        smem_optin: attr(ffi::cudaDevAttrMaxSharedMemoryPerBlockOptin)?,
        mem_free,
        mem_total,
        runtime_version: rv,
        driver_version: dv,
    })
}

/// (free, total) device memory in bytes.
pub fn mem_info() -> Result<(usize, usize)> {
    let (mut f, mut t) = (0usize, 0usize);
    rt!(cudaMemGetInfo(&mut f, &mut t))?;
    Ok((f, t))
}

pub fn device_synchronize() -> Result<()> {
    rt!(cudaDeviceSynchronize())
}

/// Returns and clears the sticky-or-last runtime error.
pub fn last_error() -> Result<()> {
    rt!(cudaGetLastError())
}

// ------------------------------------------------------------------------------------------------
// Memory

/// Owned device allocation (cudaMalloc). Contents uninitialized.
pub struct DeviceBuffer {
    ptr: *mut c_void,
    bytes: usize,
}
unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let mut ptr = null_mut();
        if bytes > 0 {
            rt!(cudaMalloc(&mut ptr, bytes))?;
        }
        Ok(Self { ptr, bytes })
    }
    pub fn ptr(&self) -> DevPtr {
        DevPtr(self.ptr as u64)
    }
    pub fn len(&self) -> usize {
        self.bytes
    }
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
}
impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::cudaFree(self.ptr) };
        }
    }
}

/// Raw device address (no ownership). Arithmetic in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DevPtr(pub u64);
impl DevPtr {
    pub const NULL: DevPtr = DevPtr(0);
    pub fn add(self, bytes: usize) -> DevPtr {
        DevPtr(self.0 + bytes as u64)
    }
    pub fn as_ptr<T>(self) -> *mut T {
        self.0 as *mut T
    }
    pub fn is_null(self) -> bool {
        self.0 == 0
    }
}

// ------------------------------------------------------------------------------------------------
// Locality domains (the two dies of a dual-die GPU such as Rubin)

/// Number of locality domains of device `ordinal` (1 on single-die GPUs and drivers without the attribute).
pub fn locality_domains(ordinal: i32) -> Result<i32> {
    let mut dev = 0;
    check_drv(unsafe { ffi::cuDeviceGet(&mut dev, ordinal) }, "cuDeviceGet")?;
    let mut n = 0;
    let r = unsafe { ffi::cuDeviceGetAttribute(&mut n, ffi::CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT, dev) };
    Ok(if r == 0 { n.max(1) } else { 1 })
}

fn localized_prop(ordinal: i32, domain: u8) -> ffi::CUmemAllocationProp {
    ffi::CUmemAllocationProp {
        ty: ffi::CU_MEM_ALLOCATION_TYPE_PINNED,
        requested_handle_types: 0,
        location: ffi::CUmemLocation {
            ty: ffi::CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN,
            id: i32::from_le_bytes([ordinal as u8, domain, 0, 0]),
        },
        win32_handle_meta_data: null_mut(),
        compression_type: 0,
        gpu_direct_rdma_capable: 0,
        usage: 0,
        reserved: [0; 4],
    }
}

/// Device memory in one virtual address range whose pieces are backed by the memory of given locality domains
/// (`cuMemCreate` with CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN, mapped back to back). Contents uninitialized.
/// Plain cudaMalloc memory interleaves both dies in 4 KiB chunks; a kernel that reads only the pieces of its own
/// SM's die avoids the die-to-die link.
pub struct LocalizedBuffer {
    va: u64,
    bytes: usize,
    /// (offset, bytes) of the mapped pieces.
    mapped: Vec<(usize, usize)>,
}
unsafe impl Send for LocalizedBuffer {}
unsafe impl Sync for LocalizedBuffer {}

impl LocalizedBuffer {
    /// Size unit of every piece (the recommended VMM granularity).
    pub fn granularity(ordinal: i32) -> Result<usize> {
        let prop = localized_prop(ordinal, 0);
        let mut g = 0usize;
        check_drv(
            unsafe { ffi::cuMemGetAllocationGranularity(&mut g, &prop, ffi::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) },
            "cuMemGetAllocationGranularity",
        )?;
        Ok(g)
    }

    /// `pieces`: (bytes, locality domain) in address order; every size a multiple of [`Self::granularity`]
    /// (zero-sized pieces are skipped).
    pub fn alloc(ordinal: i32, pieces: &[(usize, u8)]) -> Result<Self> {
        let g = Self::granularity(ordinal)?;
        let bytes: usize = pieces.iter().map(|p| p.0).sum();
        if bytes == 0 || pieces.iter().any(|p| p.0 % g != 0) {
            return Err(CudaError::Other(format!("localized pieces must be multiples of {g} bytes, total > 0")));
        }
        let mut va = 0u64;
        check_drv(unsafe { ffi::cuMemAddressReserve(&mut va, bytes, g, 0, 0) }, "cuMemAddressReserve")?;
        // From here on Drop unmaps what was mapped and frees the reservation.
        let mut buf = Self { va, bytes, mapped: Vec::with_capacity(pieces.len()) };
        let mut off = 0usize;
        for &(n, dom) in pieces {
            if n == 0 {
                continue;
            }
            let prop = localized_prop(ordinal, dom);
            let mut h = 0u64;
            check_drv(unsafe { ffi::cuMemCreate(&mut h, n, &prop, 0) }, "cuMemCreate(locality domain)")?;
            let r = unsafe { ffi::cuMemMap(va + off as u64, n, 0, h, 0) };
            unsafe { ffi::cuMemRelease(h) }; // the mapping keeps the memory alive
            check_drv(r, "cuMemMap")?;
            buf.mapped.push((off, n));
            off += n;
        }
        let access = ffi::CUmemAccessDesc {
            location: ffi::CUmemLocation { ty: ffi::CU_MEM_LOCATION_TYPE_DEVICE, id: ordinal },
            flags: ffi::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        check_drv(unsafe { ffi::cuMemSetAccess(va, bytes, &access, 1) }, "cuMemSetAccess")?;
        Ok(buf)
    }

    /// `bytes` with `[0, split_at)` on die 0 and `[split_at, bytes)` on die 1 (both multiples of the granularity).
    pub fn split(ordinal: i32, bytes: usize, split_at: usize) -> Result<Self> {
        if split_at > bytes {
            return Err(CudaError::Other(format!("localized split {split_at} beyond {bytes} bytes")));
        }
        Self::alloc(ordinal, &[(split_at, 0), (bytes - split_at, 1)])
    }

    pub fn ptr(&self) -> DevPtr {
        DevPtr(self.va)
    }
    pub fn len(&self) -> usize {
        self.bytes
    }
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
}
impl Drop for LocalizedBuffer {
    fn drop(&mut self) {
        for &(off, n) in &self.mapped {
            unsafe { ffi::cuMemUnmap(self.va + off as u64, n) };
        }
        unsafe { ffi::cuMemAddressFree(self.va, self.bytes) };
    }
}

/// Locality domain backing device address `p` (-1: not localized, e.g. cudaMalloc memory).
pub fn locality_domain_of(p: DevPtr) -> Result<i32> {
    let mut ord: i32 = -2;
    check_drv(
        unsafe {
            ffi::cuPointerGetAttribute(
                &mut ord as *mut i32 as *mut c_void,
                ffi::CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL,
                p.0,
            )
        },
        "cuPointerGetAttribute(LOCALITY_DOMAIN_ORDINAL)",
    )?;
    Ok(ord)
}

/// Copies collected for one [`Stream::copy_batch`] call (device / pinned host pointers, UVA).
#[derive(Default)]
pub struct CopyBatch {
    dst: Vec<*mut c_void>,
    src: Vec<*const c_void>,
    size: Vec<usize>,
}

impl CopyBatch {
    pub fn push(&mut self, dst: *mut u8, src: *const u8, bytes: usize) {
        self.dst.push(dst as *mut c_void);
        self.src.push(src as *const c_void);
        self.size.push(bytes);
    }
    pub fn len(&self) -> usize {
        self.size.len()
    }
    pub fn is_empty(&self) -> bool {
        self.size.is_empty()
    }
}

/// Owned page-locked host allocation (cudaHostAlloc, portable).
pub struct PinnedBuffer {
    ptr: *mut c_void,
    bytes: usize,
}
unsafe impl Send for PinnedBuffer {}
unsafe impl Sync for PinnedBuffer {}

impl PinnedBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let mut ptr = null_mut();
        if bytes > 0 {
            rt!(cudaHostAlloc(&mut ptr, bytes, ffi::cudaHostAllocPortable))?;
        }
        Ok(Self { ptr, bytes })
    }
    pub fn len(&self) -> usize {
        self.bytes
    }
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr as *mut u8
    }
    pub fn as_slice<T: Copy>(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.bytes / std::mem::size_of::<T>()) }
    }
    pub fn as_mut_slice<T: Copy>(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.bytes / std::mem::size_of::<T>()) }
    }
}
impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::cudaFreeHost(self.ptr) };
        }
    }
}

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

/// Owned page-locked host allocation that keeps the CUDA driver free while its pages are made: anonymous memory
/// populated by the kernel (mmap MAP_POPULATE, no CUDA lock held), then page-locked with cudaHostRegister
/// (portable). cudaHostAlloc zeroes and pins under the driver lock, so every CUDA call of another thread waits for
/// the whole allocation.
pub struct RegisteredHostBuffer {
    ptr: *mut c_void,
    bytes: usize,
}
unsafe impl Send for RegisteredHostBuffer {}
unsafe impl Sync for RegisteredHostBuffer {}

impl RegisteredHostBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        const PROT_READ_WRITE: i32 = 0x1 | 0x2;
        const MAP_PRIVATE_ANONYMOUS_POPULATE: i32 = 0x02 | 0x20 | 0x8000;
        if bytes == 0 {
            return Ok(Self { ptr: null_mut(), bytes });
        }
        let ptr = unsafe { mmap(null_mut(), bytes, PROT_READ_WRITE, MAP_PRIVATE_ANONYMOUS_POPULATE, -1, 0) };
        if ptr as isize == -1 {
            return Err(CudaError::Other(format!("mmap of {bytes} bytes: {}", std::io::Error::last_os_error())));
        }
        if let Err(e) = rt!(cudaHostRegister(ptr, bytes, ffi::cudaHostRegisterPortable)) {
            unsafe { munmap(ptr, bytes) };
            return Err(e);
        }
        Ok(Self { ptr, bytes })
    }
    pub fn len(&self) -> usize {
        self.bytes
    }
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr as *mut u8
    }
}
impl Drop for RegisteredHostBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                ffi::cudaHostUnregister(self.ptr);
                munmap(self.ptr, self.bytes);
            }
        }
    }
}

/// Page-lock an existing host range (e.g. a staging slice) for async copies; unregisters on drop.
pub struct HostRegistration {
    ptr: *mut c_void,
}
unsafe impl Send for HostRegistration {}
impl HostRegistration {
    /// # Safety
    /// `ptr..ptr+bytes` must stay valid for the lifetime of the registration.
    pub unsafe fn new(ptr: *mut u8, bytes: usize, read_only: bool) -> Result<Self> {
        let flags = ffi::cudaHostRegisterPortable | if read_only { ffi::cudaHostRegisterReadOnly } else { 0 };
        rt!(cudaHostRegister(ptr as *mut c_void, bytes, flags))?;
        Ok(Self { ptr: ptr as *mut c_void })
    }
}
impl Drop for HostRegistration {
    fn drop(&mut self) {
        unsafe { ffi::cudaHostUnregister(self.ptr) };
    }
}

// ------------------------------------------------------------------------------------------------
// Streams and events

pub struct Stream {
    raw: ffi::cudaStream_t,
}
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    /// Non-blocking stream (no implicit sync with the legacy default stream).
    pub fn new() -> Result<Self> {
        let mut raw = null_mut();
        rt!(cudaStreamCreateWithFlags(&mut raw, ffi::cudaStreamNonBlocking))?;
        Ok(Self { raw })
    }
    /// Non-blocking stream with the device's greatest scheduling priority (its CTAs are dispatched ahead of
    /// pending CTAs of normal-priority streams).
    pub fn new_high_priority() -> Result<Self> {
        let (mut least, mut greatest) = (0, 0);
        rt!(cudaDeviceGetStreamPriorityRange(&mut least, &mut greatest))?;
        let mut raw = null_mut();
        rt!(cudaStreamCreateWithPriority(&mut raw, ffi::cudaStreamNonBlocking, greatest))?;
        Ok(Self { raw })
    }
    /// Non-blocking stream `below` scheduling-priority levels under the device's greatest one, but always above the
    /// least (default) priority when the device has more than one level.
    pub fn new_below_greatest(below: i32) -> Result<Self> {
        let (mut least, mut greatest) = (0, 0);
        rt!(cudaDeviceGetStreamPriorityRange(&mut least, &mut greatest))?;
        let p = (greatest + below).min(least - 1).max(greatest);
        let mut raw = null_mut();
        rt!(cudaStreamCreateWithPriority(&mut raw, ffi::cudaStreamNonBlocking, p))?;
        Ok(Self { raw })
    }
    pub fn raw(&self) -> ffi::cudaStream_t {
        self.raw
    }
    pub fn synchronize(&self) -> Result<()> {
        rt!(cudaStreamSynchronize(self.raw))
    }
    pub fn wait_event(&self, e: &Event) -> Result<()> {
        rt!(cudaStreamWaitEvent(self.raw, e.raw, 0))
    }

    /// # Safety
    /// `dst` must be a valid device range of `bytes`; `src` valid host memory until the stream reaches the copy
    /// (pinned for true async behaviour).
    pub unsafe fn h2d(&self, dst: DevPtr, src: *const u8, bytes: usize) -> Result<()> {
        rt!(cudaMemcpyAsync(dst.as_ptr(), src as *const c_void, bytes, ffi::cudaMemcpyHostToDevice, self.raw))
    }
    /// # Safety
    /// See [`Stream::h2d`].
    pub unsafe fn d2h(&self, dst: *mut u8, src: DevPtr, bytes: usize) -> Result<()> {
        rt!(cudaMemcpyAsync(dst as *mut c_void, src.as_ptr(), bytes, ffi::cudaMemcpyDeviceToHost, self.raw))
    }
    /// # Safety
    /// Both ranges must be valid device memory.
    pub unsafe fn d2d(&self, dst: DevPtr, src: DevPtr, bytes: usize) -> Result<()> {
        rt!(cudaMemcpyAsync(dst.as_ptr(), src.as_ptr(), bytes, ffi::cudaMemcpyDeviceToDevice, self.raw))
    }
    /// Enqueue the copies of `b` as one `cudaMemcpyBatchAsync` (stream-ordered sources; no order among the copies
    /// of the batch) and clear it.
    ///
    /// # Safety
    /// Every range must be valid device or pinned host memory until the stream reaches the copies.
    pub unsafe fn copy_batch(&self, b: &mut CopyBatch) -> Result<()> {
        if b.size.is_empty() {
            return Ok(());
        }
        let mut attr = ffi::cudaMemcpyAttributes {
            src_access_order: ffi::cudaMemcpySrcAccessOrderStream,
            ..Default::default()
        };
        let mut idx = 0usize;
        let r = rt!(cudaMemcpyBatchAsync(
            b.dst.as_ptr(),
            b.src.as_ptr(),
            b.size.as_ptr(),
            b.size.len(),
            &mut attr,
            &mut idx,
            1,
            self.raw
        ));
        b.dst.clear();
        b.src.clear();
        b.size.clear();
        r
    }
    /// # Safety
    /// `dst` must be a valid device range.
    pub unsafe fn memset(&self, dst: DevPtr, value: u8, bytes: usize) -> Result<()> {
        rt!(cudaMemsetAsync(dst.as_ptr(), value as i32, bytes, self.raw))
    }

    /// Start capturing work issued to this stream (thread-local mode).
    pub fn begin_capture(&self) -> Result<()> {
        rt!(cudaStreamBeginCapture(self.raw, ffi::cudaStreamCaptureModeThreadLocal))
    }
    pub fn end_capture(&self) -> Result<Graph> {
        let mut g = null_mut();
        rt!(cudaStreamEndCapture(self.raw, &mut g))?;
        Ok(Graph { raw: g })
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { ffi::cudaStreamDestroy(self.raw) };
    }
}

pub struct Event {
    raw: ffi::cudaEvent_t,
}
unsafe impl Send for Event {}
unsafe impl Sync for Event {}

impl Event {
    pub fn new(timing: bool) -> Result<Self> {
        let mut raw = null_mut();
        let flags = if timing { ffi::cudaEventDefault } else { ffi::cudaEventDisableTiming };
        rt!(cudaEventCreateWithFlags(&mut raw, flags))?;
        Ok(Self { raw })
    }
    pub fn raw(&self) -> ffi::cudaEvent_t {
        self.raw
    }
    pub fn record(&self, s: &Stream) -> Result<()> {
        rt!(cudaEventRecord(self.raw, s.raw))
    }
    /// Record that stays an event-record node when `s` is being captured (the host can then query / wait for this
    /// point of a graph launch); outside a capture the same as [`Event::record`].
    pub fn record_external(&self, s: &Stream) -> Result<()> {
        rt!(cudaEventRecordWithFlags(self.raw, s.raw, ffi::cudaEventRecordExternal))
    }
    pub fn synchronize(&self) -> Result<()> {
        rt!(cudaEventSynchronize(self.raw))
    }
    pub fn is_done(&self) -> Result<bool> {
        match unsafe { ffi::cudaEventQuery(self.raw) } {
            ffi::cudaSuccess => Ok(true),
            ffi::cudaErrorNotReady => Ok(false),
            e => check(e, "cudaEventQuery").map(|_| false),
        }
    }
    /// Milliseconds from `start` to `self` (both recorded with timing enabled).
    pub fn elapsed_ms(&self, start: &Event) -> Result<f32> {
        let mut ms = 0f32;
        rt!(cudaEventElapsedTime(&mut ms, start.raw, self.raw))?;
        Ok(ms)
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        unsafe { ffi::cudaEventDestroy(self.raw) };
    }
}

// ------------------------------------------------------------------------------------------------
// CUDA graphs

pub struct Graph {
    raw: ffi::cudaGraph_t,
}
unsafe impl Send for Graph {}
impl Graph {
    pub fn instantiate(&self) -> Result<GraphExec> {
        let mut raw = null_mut();
        rt!(cudaGraphInstantiate(&mut raw, self.raw, 0))?;
        Ok(GraphExec { raw })
    }

    /// Programmatic-dependent-launch audit of the captured graph: one line per node in capture order,
    /// `#<i> P<p> F<f> O<o> <kernel> <- <pred>...` for kernels (incoming edges split into programmatic edges from
    /// kernels `P`, full edges from kernels `F` and edges from other nodes `O`: memcpy, memset, event, empty) and
    /// `#<i> node<type> <- <pred>...` for other nodes; each predecessor is `<j>p` (programmatic), `<j>f` (full, from a
    /// kernel) or `<j>o` (from a non-kernel node). The full DAG lets a checker prove which inputs are complete when
    /// a kernel starts (the PDL contract of the q36k kernels).
    pub fn pdl_audit(&self) -> Result<PdlAudit> {
        let drv = check_drv;
        let mut n = 0usize;
        drv(unsafe { ffi::cuGraphGetNodes(self.raw, null_mut(), &mut n) }, "cuGraphGetNodes")?;
        let mut nodes = vec![null_mut(); n];
        drv(unsafe { ffi::cuGraphGetNodes(self.raw, nodes.as_mut_ptr(), &mut n) }, "cuGraphGetNodes")?;
        let mut ne = 0usize;
        drv(unsafe { ffi::cuGraphGetEdges_v2(self.raw, null_mut(), null_mut(), null_mut(), &mut ne) }, "cuGraphGetEdges")?;
        let (mut from, mut to) = (vec![null_mut(); ne], vec![null_mut(); ne]);
        let mut data = vec![ffi::CUgraphEdgeData::default(); ne];
        drv(
            unsafe { ffi::cuGraphGetEdges_v2(self.raw, from.as_mut_ptr(), to.as_mut_ptr(), data.as_mut_ptr(), &mut ne) },
            "cuGraphGetEdges",
        )?;
        let index: std::collections::HashMap<_, _> = nodes.iter().enumerate().map(|(i, &p)| (p as usize, i)).collect();
        let mut kind = vec![0; n];
        for (i, &nd) in nodes.iter().enumerate() {
            drv(unsafe { ffi::cuGraphNodeGetType(nd, &mut kind[i]) }, "cuGraphNodeGetType")?;
        }
        let is_kernel = |i: usize| kind[i] == ffi::CU_GRAPH_NODE_TYPE_KERNEL;
        let mut a = PdlAudit::default();
        let mut inc = vec![(0usize, 0usize, 0usize); n];
        let mut preds: Vec<Vec<String>> = vec![Vec::new(); n];
        for e in 0..ne {
            let (f, t) = (index[&(from[e] as usize)], index[&(to[e] as usize)]);
            let c = &mut inc[t];
            if !is_kernel(f) {
                c.2 += 1;
                preds[t].push(format!("{f}o"));
            } else if data[e].type_ == ffi::CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC {
                c.0 += 1;
                preds[t].push(format!("{f}p"));
            } else {
                c.1 += 1;
                preds[t].push(format!("{f}f"));
            }
        }
        for i in 0..n {
            let src = preds[i].join(" ");
            if !is_kernel(i) {
                a.lines.push(format!("#{i} node{} <- {src}", kind[i]));
                continue;
            }
            let mut p: ffi::CUDA_KERNEL_NODE_PARAMS_v2 = unsafe { std::mem::zeroed() };
            drv(unsafe { ffi::cuGraphKernelNodeGetParams_v2(nodes[i], &mut p) }, "cuGraphKernelNodeGetParams")?;
            let mut name = std::ptr::null();
            let r = if !p.func.is_null() {
                unsafe { ffi::cuFuncGetName(&mut name, p.func) }
            } else {
                unsafe { ffi::cuKernelGetName(&mut name, p.kern) }
            };
            let name = if r == 0 { cstr(name) } else { "?".into() };
            let (pe, fe, oe) = inc[i];
            a.kernels += 1;
            a.programmatic += pe;
            a.full += fe;
            a.lines.push(format!("#{i} P{pe} F{fe} O{oe} {name} <- {src}"));
        }
        Ok(a)
    }
}

/// Result of [`Graph::pdl_audit`].
#[derive(Debug, Default)]
pub struct PdlAudit {
    pub kernels: usize,
    /// Kernel -> kernel edges of programmatic type / of full-completion type.
    pub programmatic: usize,
    pub full: usize,
    pub lines: Vec<String>,
}
impl Drop for Graph {
    fn drop(&mut self) {
        unsafe { ffi::cudaGraphDestroy(self.raw) };
    }
}

pub struct GraphExec {
    raw: ffi::cudaGraphExec_t,
}
unsafe impl Send for GraphExec {}
impl GraphExec {
    pub fn launch(&self, s: &Stream) -> Result<()> {
        rt!(cudaGraphLaunch(self.raw, s.raw))
    }
    pub fn upload(&self, s: &Stream) -> Result<()> {
        rt!(cudaGraphUpload(self.raw, s.raw))
    }
    /// Update kernel parameters in place from a topologically identical graph. Returns false if the update was
    /// rejected (caller re-instantiates).
    pub fn update(&self, g: &Graph) -> Result<bool> {
        let mut info = ffi::cudaGraphExecUpdateResultInfo { result: 0, errorNode: null_mut(), errorFromNode: null_mut() };
        let code = unsafe { ffi::cudaGraphExecUpdate(self.raw, g.raw, &mut info) };
        if code == ffi::cudaSuccess {
            return Ok(true);
        }
        unsafe { ffi::cudaGetLastError() };
        Ok(false)
    }
}
impl Drop for GraphExec {
    fn drop(&mut self) {
        unsafe { ffi::cudaGraphExecDestroy(self.raw) };
    }
}

// ------------------------------------------------------------------------------------------------
// Modules (AOT cubins, e.g. CuTe DSL exports)

pub struct Module {
    raw: ffi::CUmodule,
}
unsafe impl Send for Module {}
unsafe impl Sync for Module {}

#[derive(Clone, Copy)]
pub struct Function {
    raw: ffi::CUfunction,
}
unsafe impl Send for Function {}
unsafe impl Sync for Function {}

impl Module {
    /// Load a cubin/fatbin image (copied by the driver).
    pub fn load(image: &[u8]) -> Result<Self> {
        let mut raw = null_mut();
        check_drv(unsafe { ffi::cuModuleLoadData(&mut raw, image.as_ptr() as *const c_void) }, "cuModuleLoadData")?;
        Ok(Self { raw })
    }
    pub fn function(&self, name: &str) -> Result<Function> {
        let c = CString::new(name).map_err(|e| CudaError::Other(e.to_string()))?;
        let mut raw = null_mut();
        check_drv(unsafe { ffi::cuModuleGetFunction(&mut raw, self.raw, c.as_ptr()) }, "cuModuleGetFunction")?;
        Ok(Function { raw })
    }
}
impl Drop for Module {
    fn drop(&mut self) {
        unsafe { ffi::cuModuleUnload(self.raw) };
    }
}

impl Function {
    /// # Safety
    /// `params` must match the kernel signature (pointers to each argument value).
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        s: &Stream,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        check_drv(
            ffi::cuLaunchKernel(
                self.raw,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                smem,
                s.raw,
                params.as_mut_ptr(),
                null_mut(),
            ),
            "cuLaunchKernel",
        )
    }
}
