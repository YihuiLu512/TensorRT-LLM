// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The types every area shares ([`Error`], [`Result`], [`DevPtr`], [`Stream`]), the device helpers (current device, SM
//! count, per-device state, poison-tolerant locks), the PDL switch and kernel preload.
use std::borrow::Cow;
use std::ffi::{c_char, c_void, CStr};
use std::fmt;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::ffi::{
    cuCtxGetDevice, cuDeviceGetAttribute, cuGetErrorName, CUdevice, CUresult, CUstream, CUDA_ERROR_INVALID_VALUE,
    CUDA_SUCCESS, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
};

// ---- Errors ---------------------------------------------------------------------------------------------------------

/// Why an operation failed. One variant per failure class; `op` names the failing operation (`"<area>::<fn>"`), the
/// other fields say what went wrong. [`Error::status`] is the class as an integer status code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// An argument outside the operation's contract (shape, leading dimension, alignment, missing pointer, ...).
    InvalidArg { op: &'static str, what: Cow<'static, str> },
    /// A valid request for which no kernel or configuration exists.
    Unsupported { op: &'static str, what: Cow<'static, str> },
    /// A CUDA driver call or kernel launch failed (`code`: its `CUresult`).
    Cuda { op: &'static str, code: CUresult },
    /// The workspace is missing, too small or misaligned.
    Workspace { op: &'static str, what: Cow<'static, str> },
}

/// `Result` with [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    pub fn invalid_arg(op: &'static str, what: impl Into<Cow<'static, str>>) -> Self {
        Error::InvalidArg { op, what: what.into() }
    }
    pub fn unsupported(op: &'static str, what: impl Into<Cow<'static, str>>) -> Self {
        Error::Unsupported { op, what: what.into() }
    }
    pub fn cuda(op: &'static str, code: CUresult) -> Self {
        Error::Cuda { op, code }
    }
    pub fn workspace(op: &'static str, what: impl Into<Cow<'static, str>>) -> Self {
        Error::Workspace { op, what: what.into() }
    }

    /// The failing operation (`"<area>::<fn>"`).
    pub fn op(&self) -> &'static str {
        match self {
            Error::InvalidArg { op, .. }
            | Error::Unsupported { op, .. }
            | Error::Cuda { op, .. }
            | Error::Workspace { op, .. } => op,
        }
    }

    /// The integer status code of the class: 1 invalid argument, 2 unsupported, 3 CUDA error, 4 workspace (0 is
    /// success). For C and Python bindings.
    pub fn status(&self) -> i32 {
        match self {
            Error::InvalidArg { .. } => 1,
            Error::Unsupported { .. } => 2,
            Error::Cuda { .. } => 3,
            Error::Workspace { .. } => 4,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let detail = |f: &mut fmt::Formatter<'_>, class: &str, what: &str| {
            if what.is_empty() {
                write!(f, "{}: {class}", self.op())
            } else {
                write!(f, "{}: {class}: {what}", self.op())
            }
        };
        match self {
            Error::InvalidArg { what, .. } => detail(f, "invalid argument", what),
            Error::Unsupported { what, .. } => detail(f, "unsupported shape or configuration", what),
            Error::Workspace { what, .. } => detail(f, "workspace too small", what),
            Error::Cuda { op, code } => {
                let mut name: *const c_char = std::ptr::null();
                // SAFETY: cuGetErrorName only writes a pointer to a static string (or leaves it NULL).
                let named = unsafe { cuGetErrorName(*code, &mut name) } == CUDA_SUCCESS && !name.is_null();
                if named {
                    // SAFETY: a NUL-terminated static string of the driver.
                    let name = unsafe { CStr::from_ptr(name) }.to_string_lossy();
                    write!(f, "{op}: CUDA error {code} ({name})")
                } else {
                    write!(f, "{op}: CUDA error {code}")
                }
            }
        }
    }
}

impl std::error::Error for Error {}

/// `ensure!(cond, error)`: return `Err(error)` unless `cond` holds (a NaN comparison does not hold: `!(x > 0.0)` is
/// the intended rejection, hence the lint allowance).
macro_rules! ensure {
    ($cond:expr, $err:expr $(,)?) => {
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !($cond) {
            return Err($err);
        }
    };
}
pub(crate) use ensure;

/// `Ok(())` for CUDA_SUCCESS, else [`Error::Cuda`] of `op`.
pub(crate) fn cuda(op: &'static str, r: CUresult) -> Result<()> {
    if r == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::cuda(op, r))
    }
}

/// Row stride `ld` of a row-major array `width` elements wide: at least `width`, a multiple of `multiple` elements.
pub(crate) fn ld_ok(ld: i64, width: i64, multiple: i64) -> bool {
    ld >= width && ld % multiple == 0
}

/// The message of a failed [`ld_ok`] for the stride named `ld` of an array `width` wide.
pub(crate) fn ld_ok_msg(ld: &str, width: &str, multiple: i64) -> String {
    if multiple == 1 {
        format!("{ld} >= {width}")
    } else {
        format!("{ld} >= {width}, {ld} % {multiple} == 0")
    }
}

// ---- Device queries and per-device state ----------------------------------------------------------------------------

/// Make a context current on the calling thread if none is (the primary context of device 0, as the CUDA runtime
/// does; [`cubins::ensure_context`](crate::cubins::ensure_context)); a failure is `op`'s [`Error::Cuda`].
pub(crate) fn context(op: &'static str) -> Result<()> {
    crate::cubins::ensure_context().map_err(|r| Error::cuda(op, r))
}

/// The current device (cudaGetDevice): the current context's device, after making the primary context of device 0
/// current if no context is (as the CUDA runtime does). Err: the failing driver call's CUresult.
pub(crate) fn current_device() -> Result<CUdevice, CUresult> {
    crate::cubins::ensure_context()?;
    let mut dev: CUdevice = 0;
    // SAFETY: out-pointer.
    match unsafe { cuCtxGetDevice(&mut dev) } {
        CUDA_SUCCESS => Ok(dev),
        r => Err(r),
    }
}

/// Devices (ordinals below this) whose SM count [`sm_count`] caches.
const SM_COUNT_CACHED_DEVICES: usize = 64;

/// The SM count of the [`current_device`] (cudaDevAttrMultiProcessorCount), cached per device after its first
/// successful query. Err: the failing driver call's CUresult; CUDA_ERROR_INVALID_VALUE if the query returns no SMs.
pub(crate) fn sm_count() -> Result<i32, CUresult> {
    static SMS: [AtomicI32; SM_COUNT_CACHED_DEVICES] = [const { AtomicI32::new(0) }; SM_COUNT_CACHED_DEVICES];
    let dev = current_device()?;
    let cached = usize::try_from(dev).ok().and_then(|d| SMS.get(d));
    if let Some(n) = cached.map(|c| c.load(Ordering::Relaxed)).filter(|&n| n > 0) {
        return Ok(n);
    }
    let mut n = 0;
    // SAFETY: out-pointer.
    let r = unsafe { cuDeviceGetAttribute(&mut n, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) };
    if r != CUDA_SUCCESS {
        return Err(r);
    }
    if n <= 0 {
        return Err(CUDA_ERROR_INVALID_VALUE);
    }
    if let Some(c) = cached {
        c.store(n, Ordering::Relaxed);
    }
    Ok(n)
}

/// Lock `m`, recovering the guard of a poisoned mutex (a panic while it was held leaves state that is still
/// consistent for every user in this crate: caches and load results).
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One lazily initialised value per device (indexed by the CUdevice ordinal), shared as an `Arc`.
pub(crate) struct PerDevice<T> {
    slots: Mutex<Vec<Option<Arc<T>>>>,
}

impl<T> PerDevice<T> {
    pub(crate) const fn new() -> Self {
        PerDevice {
            slots: Mutex::new(Vec::new()),
        }
    }

    /// Device `dev`'s value, if it was initialised.
    pub(crate) fn get(&self, dev: CUdevice) -> Option<Arc<T>> {
        lock(&self.slots).get(dev as usize).cloned().flatten()
    }

    /// Device `dev`'s value; `init` makes it on the first call for the device. `init` runs under the lock (concurrent
    /// first callers wait for it); when it fails, the slot stays empty and the next call runs it again.
    pub(crate) fn get_or_try_init<E>(&self, dev: CUdevice, init: impl FnOnce() -> Result<T, E>) -> Result<Arc<T>, E> {
        let mut slots = lock(&self.slots);
        let dev = dev as usize;
        if dev >= slots.len() {
            slots.resize(dev + 1, None);
        }
        if let Some(v) = &slots[dev] {
            return Ok(v.clone());
        }
        let v = Arc::new(init()?);
        slots[dev] = Some(v.clone());
        Ok(v)
    }

    /// [`get_or_try_init`](Self::get_or_try_init) with an infallible `init`.
    pub(crate) fn get_or_init(&self, dev: CUdevice, init: impl FnOnce() -> T) -> Arc<T> {
        match self.get_or_try_init(dev, || Ok::<T, std::convert::Infallible>(init())) {
            Ok(v) => v,
        }
    }
}

// ---- Device pointers and streams ------------------------------------------------------------------------------------

/// A device address (`CUdeviceptr`; any memory the kernels can address). No ownership, no element type: arithmetic
/// is in bytes. May be null; operations reject a null pointer where they need memory.
#[repr(transparent)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DevPtr(u64);

impl DevPtr {
    pub const NULL: DevPtr = DevPtr(0);

    pub const fn new(addr: u64) -> Self {
        DevPtr(addr)
    }
    pub const fn addr(self) -> u64 {
        self.0
    }
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }
    /// `self + bytes` (wrapping, as pointer arithmetic on the address).
    pub const fn add(self, bytes: usize) -> Self {
        DevPtr(self.0.wrapping_add(bytes as u64))
    }
    /// The address is a multiple of `align` (a power of two).
    pub const fn is_aligned(self, align: usize) -> bool {
        self.0 & (align as u64 - 1) == 0
    }
    /// None for null.
    pub const fn non_null(self) -> Option<Self> {
        if self.is_null() {
            None
        } else {
            Some(self)
        }
    }
    /// The address as a raw pointer (for driver calls).
    pub const fn as_ptr<T>(self) -> *mut T {
        self.0 as usize as *mut T
    }
}

impl fmt::Debug for DevPtr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DevPtr({:#x})", self.0)
    }
}
impl From<u64> for DevPtr {
    fn from(addr: u64) -> Self {
        DevPtr(addr)
    }
}
impl From<DevPtr> for u64 {
    fn from(p: DevPtr) -> Self {
        p.0
    }
}
impl<T> From<*mut T> for DevPtr {
    fn from(p: *mut T) -> Self {
        DevPtr(p as usize as u64)
    }
}
impl<T> From<*const T> for DevPtr {
    fn from(p: *const T) -> Self {
        DevPtr(p as usize as u64)
    }
}
/// None -> null.
impl From<Option<DevPtr>> for DevPtr {
    fn from(p: Option<DevPtr>) -> Self {
        p.unwrap_or(DevPtr::NULL)
    }
}

/// A CUDA stream handle (`CUstream`, the same handle as a runtime `cudaStream_t`); no ownership. [`Stream::NULL`] is
/// the legacy default stream.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Stream(CUstream);

// A stream handle is an opaque driver object, usable from any thread.
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    pub const NULL: Stream = Stream(std::ptr::null_mut());

    pub const fn from_raw(raw: *mut c_void) -> Self {
        Stream(raw)
    }
    pub const fn as_raw(self) -> *mut c_void {
        self.0
    }
}

impl Default for Stream {
    fn default() -> Self {
        Stream::NULL
    }
}
impl From<*mut c_void> for Stream {
    fn from(raw: *mut c_void) -> Self {
        Stream(raw)
    }
}
impl From<Stream> for *mut c_void {
    fn from(s: Stream) -> Self {
        s.0
    }
}

// ---- PDL switch -----------------------------------------------------------------------------------------------------

/// -1: not read yet; else 0 / 1.
static PDL: AtomicI32 = AtomicI32::new(-1);

/// Programmatic dependent launch (PDL): every launch that supports it (own kernels, trtllm-gen GEMM / MoE / FMHA
/// runners, CuTe DSL GEMMs) sets the programmatic-stream-serialization attribute while this is on. On unless the
/// environment variable `Q36K_PDL=0` (read at the first call); [`set_pdl`] overrides it. Launches captured into a
/// CUDA graph keep the setting of their capture.
pub fn pdl_enabled() -> bool {
    let v = PDL.load(Ordering::Relaxed);
    if v >= 0 {
        return v != 0;
    }
    let v = if std::env::var_os("Q36K_PDL").is_some_and(|e| e == "0") {
        0
    } else {
        1
    };
    match PDL.compare_exchange(-1, v, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => v != 0,
        Err(cur) => cur != 0,
    }
}

/// Turn PDL on or off for every later launch (see [`pdl_enabled`]).
pub fn set_pdl(enabled: bool) {
    PDL.store(i32::from(enabled), Ordering::Relaxed);
}

// ---- Preload --------------------------------------------------------------------------------------------------------

/// Check that the current device (made current as the CUDA runtime would) runs this build's kernels: its compute
/// capability equals [`BUNDLE_SM`](crate::BUNDLE_SM), else unsupported. Call before any area init.
pub fn check_device() -> Result<()> {
    const OP: &str = "check_device";
    let sm = crate::cubins::device_sm().map_err(|r| Error::cuda(OP, r))?;
    let b = crate::BUNDLE_SM;
    if sm != b {
        return Err(Error::unsupported(
            OP,
            format!(
                "this build's kernels are sm_{} (compute capability {}.{}); the GPU is {}.{}",
                crate::cubins::BUNDLE_ARCH,
                b / 10,
                b % 10,
                sm / 10,
                sm % 10
            ),
        ));
    }
    Ok(())
}

/// Load the kernels of the embedded cubins into the current context now (CUDA loads modules lazily, on a kernel's
/// first launch), so that no module load happens inside a CUDA-graph capture. For engine start; idempotent. Returns
/// the number of kernels loaded. Not graph capturable. The trtllm-gen and CuTe DSL modules are loaded by the area init
/// functions (attn, gdn, gemm, moe). Fails as [`check_device`] does on a device of another compute capability.
///
/// `kv_formats`: also load the kernels of the RubiKV KV format ([`attn::kv_format_kernel`](crate::attn)) and read
/// attn::rk's resident clusters (no launch or capture queries them then). An FP8 KV engine passes false: those kernels'
/// code would move every later device allocation, and with that layout the FP8 1-decoder step ran 40 us (1.8 %) slower
/// (RKWO-PROD-FP8LAT). Their launches still work (they load on first use, outside graph capture).
pub fn preload_kernels(kv_formats: bool) -> Result<usize> {
    check_device()?;
    let n = crate::cubins::preload(kv_formats).map_err(|r| Error::cuda("preload_kernels", r))?;
    if kv_formats {
        crate::attn::rk::prime()?;
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_status_and_display() {
        let e = Error::invalid_arg("misc::rmsnorm", "hidden");
        assert_eq!((e.status(), e.op()), (1, "misc::rmsnorm"));
        assert_eq!(e.to_string(), "misc::rmsnorm: invalid argument: hidden");
        assert_eq!(Error::unsupported("x::y", "").status(), 2);
        assert_eq!(Error::cuda("x::y", 700).status(), 3);
        assert_eq!(Error::workspace("x::y", "").to_string(), "x::y: workspace too small");
    }

    #[test]
    fn devptr() {
        let p = DevPtr::new(0x1000);
        assert_eq!(p.add(16).addr(), 0x1010);
        assert!(p.is_aligned(256) && !p.add(8).is_aligned(16));
        assert_eq!(DevPtr::NULL.non_null(), None);
        assert_eq!(DevPtr::from(None), DevPtr::NULL);
        assert_eq!(size_of::<DevPtr>(), size_of::<*mut c_void>());
    }
}
