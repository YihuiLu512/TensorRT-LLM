// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The embedded cubins and their kernels.
//!
//! build.rs embeds every cubin of the bundle and generates `KERNELS` (one entry per kernel, in
//! crates/q36k/kernels/*.tsv order) plus a `k::<cubin>::<KEY>` id per kernel. On first use, [`kernels`] checks that
//! every kernel's parameter sizes in the cubins equal the ones its launches pass (kernels/*.tsv; build.rs checks the
//! same at build time), loads every cubin with `cuLibraryLoadData` (context-independent), resolves every kernel by its
//! mangled name with `cuLibraryGetKernel`, and applies the per-kernel function attributes of every area ([`FuncAttr`];
//! each area module has a `pub(crate) fn func_attrs(out: &mut Vec<FuncAttr>)` that pushes its own, listed in
//! `AREA_FUNC_ATTRS`) on the current device, once per process; a kernel whose attributes fail returns that error from
//! its launches, the others are unaffected. The non-FP8 KV formats' kernels
//! ([`crate::attn::kv_format_kernel`]) get their attributes on first use instead (a launch, [`function`], or
//! [`preload`] with them): setting an attribute can load the kernel's code into device memory. Launches pass the
//! `CUkernel` itself to `cuLaunchKernelEx`, which loads it into the current context if it is not there yet;
//! [`preload`] (behind [`preload_kernels`](crate::preload_kernels)) loads them into the current context up front (FP8
//! KV engines: all but the non-FP8 KV formats' kernels), so that no module load happens on a first launch inside a
//! CUDA-graph capture.
use std::ffi::{c_int, CStr};
use std::sync::{LazyLock, Mutex, OnceLock};

use crate::ffi::*;

/// A kernel of the embedded cubins (index into `KERNELS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kernel(pub(crate) usize);

pub(crate) struct KernelDesc {
    pub cubin: usize,
    /// Stable name: demangled, without "(anonymous namespace)::" and parameters (the bundle's manifest.tsv).
    pub key: &'static str,
    /// Symbol in the cubin.
    pub name: &'static CStr,
    /// Parameter sizes in bytes by ordinal in the cubin (EIATTR_KPARAM_INFO); empty with Q36K_CHECK_ONLY.
    pub params: &'static [u16],
    /// Parameter sizes the crate's launches pass (kernels/*.tsv); `launch!` arguments are checked against them in
    /// debug builds, and they against `params` at build time and at load.
    pub launch: &'static [u16],
}

#[repr(C, align(256))]
struct Aligned<B: ?Sized>(B);

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

/// The kernel bundle's single target arch (build.rs: the bundle's ARCH), e.g. "103a".
pub const BUNDLE_ARCH: &str = env!("Q36K_BUNDLE_ARCH");

/// The compute capability the embedded kernels run on, as major * 10 + minor: 107 (sm_107a) or 103 (sm_103a).
pub const BUNDLE_SM: i32 = {
    let b = BUNDLE_ARCH.as_bytes();
    assert!(b.len() == 4 && b[3] == b'a', "Q36K_BUNDLE_ARCH: <3 digits>a");
    (b[0] - b'0') as i32 * 100 + (b[1] - b'0') as i32 * 10 + (b[2] - b'0') as i32
};

/// `Ok(())` for CUDA_SUCCESS, else `Err(r)`.
fn ck(r: CUresult) -> Result<(), CUresult> {
    if r == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(r)
    }
}

/// Compute capability (major * 10 + minor) of the current device (made current as the CUDA runtime would).
pub(crate) fn device_sm() -> Result<i32, CUresult> {
    let dev = crate::common::current_device()?;
    let (mut major, mut minor) = (0, 0);
    unsafe {
        ck(cuDeviceGetAttribute(
            &mut major,
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            dev,
        ))?;
        ck(cuDeviceGetAttribute(
            &mut minor,
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            dev,
        ))?;
    }
    Ok(major * 10 + minor)
}

/// Value of a function attribute: a constant, or a per-device value resolved when the attribute is applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FuncValue {
    Const(c_int),
    /// The device's CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN (e.g. 232448 on GR100 and GB300): CuTe DSL
    /// kernels set their max dynamic shared memory to it.
    DeviceSmemOptin,
}

impl FuncValue {
    fn resolve(self, dev: CUdevice) -> Result<c_int, CUresult> {
        match self {
            FuncValue::Const(v) => Ok(v),
            FuncValue::DeviceSmemOptin => {
                let mut v = 0;
                ck(unsafe {
                    cuDeviceGetAttribute(&mut v, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev)
                })?;
                Ok(v)
            }
        }
    }
}

/// A function attribute set once per kernel when the cubins load, on the current device. `attr` is a driver
/// CU_FUNC_ATTRIBUTE_* value (they differ from the runtime's cudaFuncAttribute* numbering: e.g. shared memory mode is
/// 17 here, 16 in the runtime).
#[derive(Clone, Copy, Debug)]
pub struct FuncAttr {
    pub kernel: Kernel,
    pub attr: c_int,
    pub value: FuncValue,
}

impl FuncAttr {
    pub const fn new(kernel: Kernel, attr: c_int, value: FuncValue) -> Self {
        FuncAttr { kernel, attr, value }
    }
    /// cudaFuncAttributeMaxDynamicSharedMemorySize: opt in to more than 48 KiB of dynamic shared memory.
    pub const fn max_dynamic_smem(kernel: Kernel, bytes: u32) -> Self {
        Self::new(
            kernel,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            FuncValue::Const(bytes as c_int),
        )
    }
    /// Max dynamic shared memory = the device's opt-in limit.
    pub const fn max_dynamic_smem_optin(kernel: Kernel) -> Self {
        Self::new(
            kernel,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            FuncValue::DeviceSmemOptin,
        )
    }
    /// cudaFuncAttributePreferredSharedMemoryCarveout (percent, or CU_SHAREDMEM_CARVEOUT_*).
    pub const fn preferred_carveout(kernel: Kernel, percent: c_int) -> Self {
        Self::new(
            kernel,
            CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            FuncValue::Const(percent),
        )
    }
    /// cudaFuncAttributeNonPortableClusterSizeAllowed = 1 (clusters larger than 8 CTAs).
    pub const fn non_portable_cluster_size(kernel: Kernel) -> Self {
        Self::new(
            kernel,
            CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
            FuncValue::Const(1),
        )
    }
    /// CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE (CU_CLUSTER_SCHEDULING_POLICY_*).
    pub const fn cluster_scheduling_policy(kernel: Kernel, policy: c_int) -> Self {
        Self::new(
            kernel,
            CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,
            FuncValue::Const(policy),
        )
    }
    /// CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE (CU_SHARED_MEMORY_MODE_*, e.g. ALLOW_OVERSIZED_SHARED_MEMORY).
    pub const fn shared_memory_mode(kernel: Kernel, mode: c_int) -> Self {
        Self::new(kernel, CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE, FuncValue::Const(mode))
    }
}

/// Set function attributes (driver CU_FUNC_ATTRIBUTE_*, applied in order) of any `CUkernel` on every device: the
/// registry path for kernels of foreign cubins / blobs loaded with `cuLibraryLoadData` (e.g. CuTe DSL exports:
/// shared memory mode = oversized, max dynamic smem = [`FuncValue::DeviceSmemOptin`], non-portable cluster size).
/// Not during stream capture.
///
/// # Safety
/// `kern` a valid kernel handle.
pub unsafe fn set_kernel_attrs(kern: CUkernel, attrs: &[(c_int, FuncValue)]) -> Result<(), CUresult> {
    let mut ndev = 0;
    unsafe {
        ck(cuInit(0))?;
        ck(cuDeviceGetCount(&mut ndev))?;
        for ord in 0..ndev {
            let mut dev = 0;
            ck(cuDeviceGet(&mut dev, ord))?;
            for &(attr, value) in attrs {
                ck(cuKernelSetAttribute(attr, value.resolve(dev)?, kern, dev))?;
            }
        }
    }
    Ok(())
}

/// The `func_attrs` of every area, applied in this order at load (a new area module with function attributes adds
/// itself here once).
const AREA_FUNC_ATTRS: &[fn(&mut Vec<FuncAttr>)] = &[
    crate::die::func_attrs,
    crate::sample::func_attrs,
    crate::attn::func_attrs,
    crate::gdn::func_attrs,
    crate::gemm::func_attrs,
    crate::moe::func_attrs,
];

/// The function attributes of every area, in application order.
fn area_func_attrs() -> Vec<FuncAttr> {
    let mut attrs = Vec::new();
    for f in AREA_FUNC_ATTRS {
        f(&mut attrs);
    }
    attrs
}

pub(crate) struct Loaded {
    pub kernels: [CUkernel; NUM_KERNELS],
    /// Per kernel: CUDA_SUCCESS, or the error of applying its function attributes (its launches return it).
    attr_err: [CUresult; NUM_KERNELS],
    /// The kernels of the non-FP8 KV formats ([`crate::attn::kv_format_kernel`]). Their attributes are applied on
    /// first use ([`Loaded::attr_err`]), not at load: setting them can load their code into device memory, and an FP8 KV
    /// engine that never uses them must keep main's device memory layout (see `preload`).
    kv_format: [bool; NUM_KERNELS],
    kv_attr_err: OnceLock<[CUresult; NUM_KERNELS]>,
}

impl Loaded {
    /// CUDA_SUCCESS, or the error of applying kernel `k`'s function attributes; applies the non-FP8 KV formats'
    /// attributes on the first call for one of their kernels.
    pub(crate) fn attr_err(&self, k: usize) -> CUresult {
        if self.kv_format[k] {
            self.kv_attrs()[k]
        } else {
            self.attr_err[k]
        }
    }

    /// The non-FP8 KV formats' attribute status per kernel; applies their attributes on the first call.
    pub(crate) fn kv_attrs(&self) -> &[CUresult; NUM_KERNELS] {
        self.kv_attr_err
            .get_or_init(|| apply_attrs(&self.kernels, |k| self.kv_format[k]))
    }
}
// CUkernel / CUlibrary handles are context-independent and immutable once resolved.
unsafe impl Send for Loaded {}
unsafe impl Sync for Loaded {}

static LOADED: LazyLock<Result<Loaded, CUresult>> = LazyLock::new(load);

fn load() -> Result<Loaded, CUresult> {
    if CUBINS.iter().any(|(_, image)| image.is_empty()) {
        eprintln!("q36k: built with Q36K_CHECK_ONLY=1: no kernels embedded");
        return Err(CUDA_ERROR_INVALID_IMAGE);
    }
    if let Some(d) = KERNELS.iter().find(|d| d.params != d.launch) {
        eprintln!(
            "q36k: kernel {} takes parameters of {:?} bytes in the cubins, launched with {:?}: kernel bundle of \
             another version",
            d.key, d.params, d.launch
        );
        return Err(CUDA_ERROR_INVALID_VALUE);
    }
    unsafe {
        ck(cuInit(0))?;
        let mut libs = [std::ptr::null_mut(); NUM_CUBINS];
        for (lib, (_, image)) in libs.iter_mut().zip(CUBINS.iter()) {
            let (n, z) = (std::ptr::null_mut(), std::ptr::null_mut());
            ck(cuLibraryLoadData(lib, image.as_ptr().cast(), n, z, 0, n, z, 0))?;
        }
        // The libraries stay loaded for the life of the process.
        let mut kernels = [std::ptr::null_mut(); NUM_KERNELS];
        for (kern, d) in kernels.iter_mut().zip(KERNELS.iter()) {
            ck(cuLibraryGetKernel(kern, libs[d.cubin], d.name.as_ptr()))?;
        }
        let kv_format: [bool; NUM_KERNELS] = std::array::from_fn(|k| crate::attn::kv_format_kernel(Kernel(k)));
        let attr_err = apply_attrs(&kernels, |k| !kv_format[k]);
        Ok(Loaded {
            kernels,
            attr_err,
            kv_format,
            kv_attr_err: OnceLock::new(),
        })
    }
}

/// Apply the area function attributes ([`area_func_attrs`]) of the kernels `select` picks, on the current device (the
/// runtime's: device 0 if the thread has no context yet); returns each kernel's status (a kernel's attributes stop at
/// its first failure).
fn apply_attrs(kernels: &[CUkernel; NUM_KERNELS], select: impl Fn(usize) -> bool) -> [CUresult; NUM_KERNELS] {
    let dev = crate::common::current_device();
    let mut attr_err = [CUDA_SUCCESS; NUM_KERNELS];
    for a in area_func_attrs() {
        let e = &mut attr_err[a.kernel.0];
        if !select(a.kernel.0) || *e != CUDA_SUCCESS {
            continue;
        }
        let r = dev.and_then(|dev| {
            ck(unsafe { cuKernelSetAttribute(a.attr, a.value.resolve(dev)?, kernels[a.kernel.0], dev) })
        });
        if let Err(r) = r {
            *e = r;
        }
    }
    attr_err
}

/// The loaded kernels; the first call loads the cubins. Err: the CUresult of the failed load (sticky).
pub(crate) fn kernels() -> Result<&'static Loaded, CUresult> {
    LOADED.as_ref().map_err(|&e| e)
}

/// The `CUkernel` of kernel `k` (context-independent; loads the cubins on first use). Launch with `launch!`; this is
/// for queries such as `cuKernelGetAttribute`.
pub fn handle(k: Kernel) -> Result<CUkernel, CUresult> {
    kernels().map(|l| l.kernels[k.0])
}

/// The `CUfunction` of kernel `k` in the current context (loads it there), for CUfunction-only queries such as
/// `cuOccupancyMaxActiveBlocksPerMultiprocessor` / `cuOccupancyMaxActiveClusters`.
pub fn function(k: Kernel) -> Result<CUfunction, CUresult> {
    ensure_context()?;
    let l = kernels()?;
    l.attr_err(k.0); // its attributes first (occupancy queries depend on them); a launch reports their error
    let kern = l.kernels[k.0];
    let mut f = std::ptr::null_mut();
    ck(unsafe { cuKernelGetFunction(&mut f, kern) }).map(|()| f)
}

/// Make a context current on the calling thread if none is: the primary context of device 0, as the CUDA runtime
/// does on a thread that made no runtime call yet (its current device defaults to 0).
pub fn ensure_context() -> Result<(), CUresult> {
    unsafe {
        let mut ctx = std::ptr::null_mut();
        let r = cuCtxGetCurrent(&mut ctx);
        if r == CUDA_SUCCESS && !ctx.is_null() {
            return Ok(());
        }
        ck(cuInit(0))?;
        let mut dev = 0;
        ck(cuDeviceGet(&mut dev, 0))?;
        ck(cuDevicePrimaryCtxRetain(&mut ctx, dev))?;
        ck(cuCtxSetCurrent(ctx))
    }
}

/// Load the kernels into the current context now (cuKernelGetFunction + cuFuncLoad): every kernel, or with
/// `kv_formats` false all but those of the non-FP8 KV formats ([`crate::attn::kv_format_kernel`]). Idempotent;
/// returns the number of kernels loaded.
pub(crate) fn preload(kv_formats: bool) -> Result<usize, CUresult> {
    static MU: Mutex<()> = Mutex::new(());
    let _g = crate::common::lock(&MU);
    ensure_context()?;
    let l = kernels()?;
    if kv_formats {
        l.kv_attrs();
    }
    let mut n = 0;
    for (i, &kern) in l.kernels.iter().enumerate() {
        if !kv_formats && crate::attn::kv_format_kernel(Kernel(i)) {
            continue;
        }
        let mut f = std::ptr::null_mut();
        unsafe {
            ck(cuKernelGetFunction(&mut f, kern))?;
            ck(cuFuncLoad(f))?;
        }
        n += 1;
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_table_is_consistent() {
        assert_eq!(KERNELS.len(), NUM_KERNELS);
        for (i, d) in KERNELS.iter().enumerate() {
            assert!(d.cubin < NUM_CUBINS, "{i}");
            assert!(!d.key.is_empty());
        }
        assert_eq!(KERNELS[k::die::DIE_PROBE_KERNEL.0].key, "die_probe_kernel");
    }

    /// The kernels of the non-default KV layouts default FP8 engines leave unloaded: every cubin the list names exists,
    /// and the FP8 die-aware decode kernel is not among them, the FP4-V one is.
    #[test]
    fn kv_format_kernels() {
        assert!(!crate::attn::kv_format_kernel(
            k::attn_dl::ATTN_DL_KERNEL_FALSE_FALSE_FALSE
        ));
        assert!(crate::attn::kv_format_kernel(
            k::attn_dl::ATTN_DL_KERNEL_FALSE_FALSE_TRUE
        ));
        for c in crate::attn::KV_FORMAT_CUBINS {
            assert!(CUBINS.iter().any(|(n, _)| *n == c), "no cubin {c}");
        }
        let n = (0..NUM_KERNELS)
            .filter(|&i| crate::attn::kv_format_kernel(Kernel(i)))
            .count();
        assert!(n > crate::attn::KV_FORMAT_CUBINS.len(), "{n} kernels");
    }
}
